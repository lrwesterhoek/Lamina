#include "explore_canvas.h"

#include <cstdlib>

#include <iostream>

#include <chrono>

#include <QFontMetricsF>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPainter>
#include <QPolygonF>
#include <QPainterPathStroker>
#include <QWheelEvent>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <omp.h>

#include "../analysis/explore_view.h"
#include "quiver.h"
#include "stroke_fill.h"
#include "vector_arrows.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {
constexpr double kContourAlpha = 0.7;                   // contours.ALPHA: the layer laid over the map
constexpr size_t kStrokeLater = 30000;                   // contour points: more are stroked again by a thread
constexpr double kMarginLeft = 54, kMarginBottom = 34, kMarginTop = 6, kMarginRight = 10;

QString num_text(double v, const std::vector<double>& ticks) { return QString::fromStdString(ex::tick_text(v, ticks)); }
}  // namespace

// ------------------------------------------------------------------------------------------------ MapCanvas
// Strokes the contour layer for another canvas size or view, off the screen's thread: only the last one asked for
struct MapCanvas::Stroker {
    struct Job {
        std::vector<ContourLayer> layers;
        ContourKey key;
        uint64_t lines = 0;                  // of which contour lines (set_contours)
    };
    explicit Stroker(MapCanvas* c) : canvas(c), thread([this] { loop(); }) {}
    ~Stroker() {
        {
            std::lock_guard<std::mutex> l(m);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }
    // (a layer already on its way is not asked for again)
    void ask(const std::vector<ContourLayer>& layers, const ContourKey& key) {
        std::lock_guard<std::mutex> l(m);
        if (asked && *asked == std::make_pair(lines, key)) return;
        asked = std::make_pair(lines, key);
        next = Job{layers, key, lines};
        cv.notify_all();
    }
    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [this] { return stop || next; });
                if (stop) return;
                j = std::move(*next);
                next.reset();
            }
            const QImage img = stroke_contours(j.layers, j.key);
            std::lock_guard<std::mutex> l(m);
            if (stop) return;
            QMetaObject::invokeMethod(
                canvas,
                [this, img, key = j.key, of = j.lines] {
                    if (of != lines) return;                    // (other lines by now)
                    {
                        std::lock_guard<std::mutex> l(m);
                        if (asked && *asked == std::make_pair(of, key)) asked.reset();
                    }
                    if (canvas->contour_layer_.isNull() || !(canvas->contour_key_ == canvas->stroke_key())) {
                        canvas->contour_layer_ = img, canvas->contour_key_ = key;
                        canvas->update();
                    }
                },
                Qt::QueuedConnection);
        }
    }
    MapCanvas* canvas;
    uint64_t lines = 0;                      // (the screen's thread alone) counts the contour lines set
    std::mutex m;
    std::condition_variable cv;
    std::optional<Job> next;
    std::optional<std::pair<uint64_t, ContourKey>> asked;
    bool stop = false;
    std::thread thread;                      // (last: it uses all the others)
};

MapCanvas::~MapCanvas() = default;

MapCanvas::MapCanvas(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(320, 260);
    setAttribute(Qt::WA_OpaquePaintEvent, false);
}

void MapCanvas::set_image(std::vector<uint8_t> rgb, int w, int h, const Axes& axes, bool keep_view, bool any_size) {
    const bool same_size = w == w_ && h == h_;
    rgb_ = std::move(rgb);
    w_ = w, h_ = h;
    image_ = QImage(rgb_.data(), w, h, 3 * w, QImage::Format_RGB888);
    scaled_ = QImage();
    contour_layer_ = QImage();
    axes_ = axes;
    message_.clear();
    if (!keep_view || (!same_size && !any_size)) view_ = {0, 0, 1, 1};
    update();
}

void MapCanvas::set_overlay_frame(std::optional<QRectF> frame, int w, int h) {
    overlay_frame_ = frame;
    ow_ = w, oh_ = h;
    update();
}

QRectF MapCanvas::ofull(const QRectF& t) const {
    const QRectF f = full(t);
    if (!overlay_frame_ || w_ <= 0 || h_ <= 0) return f;
    const double sx = f.width() / w_, sy = f.height() / h_;
    const QRectF& r = *overlay_frame_;
    return QRectF(f.left() + r.x() * sx, f.top() + r.y() * sy, r.width() * sx, r.height() * sy);
}

int MapCanvas::ow() const { return overlay_frame_ && ow_ > 0 ? ow_ : w_; }

void MapCanvas::clear(const QString& message) {
    rgb_.clear();
    w_ = h_ = 0;
    image_ = scaled_ = contour_layer_ = QImage();
    contours_.clear();
    labels_.clear();
    arrows_.reset();
    panel_vectors_.clear();
    vectors_ = nullptr;
    arrow_pic_ = QImage();
    voids_.reset();
    void_mark_.reset();
    crit_.reset();
    flow_.reset();
    panel_labels_.clear();
    link_rects_.clear(), link_lines_.clear(), drag_tiles_.clear();
    overlay_frame_.reset();
    message_ = message;
    view_ = {0, 0, 1, 1};
    band_from_.reset();
    update();
}

void MapCanvas::set_contours(std::vector<ContourLayer> layers, std::vector<ContourLabel> labels) {
    contours_ = std::move(layers);
    labels_ = std::move(labels);
    contour_layer_ = QImage();
    contour_points_ = 0;
    for (const auto& c : contours_) contour_points_ += size_t(c.path.elementCount());
    if (stroker_) stroker_->lines++;
    update();
}

void MapCanvas::set_arrows(std::optional<ArrowLayer> arrows, const CanvasPrep& prep) {
    arrows_ = std::move(arrows);
    panel_vectors_.clear();
    vectors_ = nullptr;
    arrow_pic_ = prep.arrows, arrow_key_ = prep.arrows_key;
    update();
}

void MapCanvas::set_panel_vectors(std::vector<ArrowLayer> panels, const CanvasPrep& prep) {
    set_arrows(std::nullopt, prep);
    panel_vectors_ = std::move(panels);
}

void MapCanvas::set_vectors(std::function<ArrowLayer(const std::array<double, 4>&)> of, ArrowLayer made,
                            const std::array<double, 4>& view, const CanvasPrep& prep) {
    set_arrows(std::move(made), prep);
    vectors_ = std::move(of), vectors_view_ = view;
}

void MapCanvas::follow_vectors() {
    if (!vectors_ || vectors_view_ == view_) return;
    arrows_ = vectors_(view_);
    vectors_view_ = view_;
    arrow_pic_ = QImage();
}

CanvasLayout canvas_layout(const CanvasGeom& g, int w, int h, double aspect) {
    CanvasLayout L;
    const QRectF area(kMarginLeft, kMarginTop, std::max(10.0, g.size.width() - kMarginLeft - kMarginRight),
                      std::max(10.0, g.size.height() - kMarginTop - kMarginBottom));
    if (w <= 0 || h <= 0) {
        L.t = area;
        L.px = QSize(std::max(1, int(area.width() * g.dpr)), std::max(1, int(area.height() * g.dpr)));
        return L;
    }
    const auto& v = g.view;
    const int x0 = int(std::floor(v[0] * w)), y0 = int(std::floor(v[1] * h));
    const int x1 = int(std::ceil(v[2] * w)), y1 = int(std::ceil(v[3] * h));
    const QRect s(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
    const double sh = s.height() * (aspect > 0 ? aspect : 1.0);      // rectangular cells drawn as such
    const double scale = std::min(area.width() / s.width(), area.height() / sh);
    const double tw = s.width() * scale, th = sh * scale;
    const QRectF t(area.left() + (area.width() - tw) / 2, area.top() + (area.height() - th) / 2, tw, th);
    const double sx = t.width() / s.width(), sy = t.height() / s.height();
    L.t = t;
    L.src = s;
    L.f = QRectF(t.left() - s.left() * sx, t.top() - s.top() * sy, w * sx, h * sy);
    L.px = QSize(std::max(1, int(t.width() * g.dpr)), std::max(1, int(t.height() * g.dpr)));
    return L;
}

CanvasGeom MapCanvas::geom() const {
    CanvasGeom g;
    g.size = size();
    g.dpr = devicePixelRatioF();
    g.pt = logicalDpiY() / 72.0;
    g.view = view_;
    return g;
}

int MapCanvas::fit_height() const {
    CanvasGeom g = geom();
    g.size.setHeight(1 << 20);
    const QRectF t = canvas_layout(g, w_, h_, axes_.aspect).t;
    return std::max(minimumHeight(), int(std::ceil(t.height() + kMarginTop + kMarginBottom)));
}

QRect MapCanvas::source() const { return canvas_layout(geom(), w_, h_, axes_.aspect).src; }

QRectF MapCanvas::target() const { return canvas_layout(geom(), w_, h_, axes_.aspect).t; }

QRectF MapCanvas::full(const QRectF& t) const {
    const QRect s = source();
    const double sx = t.width() / s.width(), sy = t.height() / s.height();
    return QRectF(t.left() - s.left() * sx, t.top() - s.top() * sy, w_ * sx, h_ * sy);
}

QSize MapCanvas::target_pixels() const { return canvas_layout(geom(), w_, h_, axes_.aspect).px; }

std::optional<QPoint> MapCanvas::pixel(const QPointF& pos) const {
    if (w_ <= 0) return std::nullopt;
    const QRectF t = target();
    if (!t.contains(pos)) return std::nullopt;
    const QRectF f = full(t);
    const int x = int(std::floor((pos.x() - f.left()) / f.width() * w_));
    const int y = int(std::floor((pos.y() - f.top()) / f.height() * h_));
    if (x < 0 || y < 0 || x >= w_ || y >= h_) return std::nullopt;
    return QPoint(x, y);
}

QImage shrink_shown(const uint8_t* rgb, int w, int h, const QRect& src, QSize size) {
    if (!(src.width() > size.width() || src.height() > size.height())) return QImage();
    if (src.left() < 0 || src.top() < 0 || src.right() >= w || src.bottom() >= h) return QImage();
    const int tw = std::min(src.width(), size.width()), th = std::min(src.height(), size.height());
    const auto small = ex::area_downscale(rgb, int64_t(3) * w, src.left(), src.top(), src.width(), src.height(), tw, th);
    QImage out(tw, th, QImage::Format_RGB888);
    for (int y = 0; y < th; y++) std::copy_n(small.begin() + std::ptrdiff_t(size_t(y) * 3 * size_t(tw)), size_t(3 * tw), out.scanLine(y));
    return out;
}

// the shown part at 'size' device pixels: shrunk by area when it is larger (no moire), else the cells as they are
const QImage& MapCanvas::scaled_image(const QRect& src, QSize size) {
    if (scaled_src_ == src && scaled_size_ == size && !scaled_.isNull()) return scaled_;
    scaled_src_ = src, scaled_size_ = size;
    if (src.width() > size.width() || src.height() > size.height())
        scaled_ = shrink_shown(rgb_.data(), w_, h_, src, size);
    else
        scaled_ = image_.copy(src);
    return scaled_;
}

void MapCanvas::set_prepared(const CanvasPrep& prep) {
    if (!prep.scaled.isNull()) {
        scaled_ = prep.scaled;
        scaled_src_ = prep.src, scaled_size_ = prep.size;
    }
    if (!prep.contours.isNull()) {
        contour_layer_ = prep.contours;
        contour_key_ = prep.key;
    }
    update();
}

void MapCanvas::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), palette().window());
    if (w_ <= 0) {
        p.setPen(palette().color(QPalette::PlaceholderText));
        p.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap, message_);
        return;
    }
    const QRectF t = target();
    const QRect src = source();
    const QImage& img = scaled_image(src, target_pixels());
    // shrunk by area already, or cells enlarged: drawn without filtering (a cell is a square of one colour)
    p.setRenderHint(QPainter::SmoothPixmapTransform, img.width() < src.width());
    p.drawImage(t, img);
    if (on_target) on_target(t);
    p.save();
    p.setClipRect(t);
    // LAMINA_PAINT_TIMES=1: each layer's ms on stderr (where a repaint's time goes)
    static const bool timed = [] {
        const char* e = std::getenv("LAMINA_PAINT_TIMES");
        return e && *e && std::string(e) != "0";
    }();
    using clk = std::chrono::steady_clock;
    clk::time_point t0 = clk::now();
    std::string times;
    auto lap = [&](const char* what) {
        if (!timed) return;
        const clk::time_point t1 = clk::now();
        times += std::string(" ") + what + " " + std::to_string(std::chrono::duration<double, std::milli>(t1 - t0).count());
        t0 = t1;
    };
    lap("image");
    draw_contours(p, t);
    lap("contours");
    draw_arrows(p, t);
    lap("arrows");
    draw_flow(p, t);
    lap("flow");
    draw_voids(p, t);
    lap("voids");
    draw_critical(p, t);
    lap("critical");
    draw_arrow_key(p, t);                         // (over the flow lines and the voids)
    draw_void_mark(p, t);
    draw_links(p, t);
    draw_panel_labels(p, t);
    p.restore();
    if (timed) std::cerr << "paint ms:" << times << std::endl;
    if (!axes_.none) draw_axes(p, t);
    if (const auto br = band_from_ && band_to_ ? band_rect(*band_to_) : std::nullopt) {   // the rectangle being dragged
        const QRectF b = *br;
        p.save();
        p.setBrush(QColor(255, 255, 255, 40));
        p.setPen(QPen(QColor(0, 0, 0, 160), 3));
        p.drawRect(b);
        p.setPen(QPen(Qt::white, 1, Qt::DashLine));
        p.drawRect(b);
        p.restore();
    }
}

void MapCanvas::set_voids(std::optional<VoidLayer> voids) {
    voids_ = std::move(voids);
    update();
}

// the void outlines white over a dark edge (dashed: the other radius), the centres a dot on their own layer and a ring
// elsewhere, the field's extrema amber (explore_canvas.py _draw_circles, _draw_marks, _draw_extrema)
void MapCanvas::draw_voids(QPainter& p, const QRectF& t) {
    if (!voids_) return;
    const QRectF f = ofull(t);
    const double s = f.width() / ow();
    auto at = [&](double x, double y) { return QPointF(f.left() + x * s, f.top() + y * s); };
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor edge(0, 0, 0, 170), amber(255, 196, 0);
    auto ring = [&](const VoidLayer::Ring& o, const std::array<QPen, 2>& pens) {
        p.save();
        p.translate(at(o.x, o.y));
        if (o.angle != 0) p.rotate(o.angle);
        for (const QPen& pen : pens) {
            p.setPen(pen);
            p.drawEllipse(QPointF(0, 0), o.rx * s, o.ry * s);
        }
        p.restore();
    };
    // a grid panel's outline stays inside its tile
    auto clip = [&](const QRectF& c) {
        if (!c.isNull()) p.setClipRect(QRectF(at(c.left(), c.top()), QSizeF(c.width() * s, c.height() * s)),
                                       Qt::IntersectClip);
    };
    for (const auto& o : voids_->outlines) {
        const Qt::PenStyle st = o.dashed ? Qt::DashLine : Qt::SolidLine;
        p.save();
        clip(o.clip);
        ring(o, {QPen(edge, 2.6, st), QPen(QColor(Qt::white), 1.2, st)});
        p.restore();
    }
    for (const auto& m : voids_->marks) {
        const QPointF c = at(m.x, m.y);
        p.save();
        clip(m.clip);
        p.setPen(QPen(edge, 1.0));
        p.setBrush(m.own ? QBrush(Qt::white) : QBrush(Qt::NoBrush));
        p.drawEllipse(c, 3.2, 3.2);
        if (!m.own) {
            p.setPen(QPen(QColor(Qt::white), 1.4));
            p.drawEllipse(c, 2.4, 2.4);
        }
        p.restore();
    }
    p.setBrush(Qt::NoBrush);
    for (const auto& o : voids_->regions) ring(o, {QPen(edge, 2.4, Qt::DotLine), QPen(amber, 1.2, Qt::DotLine)});
    for (const auto& m : voids_->points) {
        const QPointF c = at(m.x, m.y);
        const double r = m.own ? 4.5 : 3.0;
        for (const QPen& pen : {QPen(edge, m.own ? 3.0 : 2.4), QPen(amber, m.own ? 1.6 : 1.0)}) {
            p.setPen(pen);
            p.drawLine(QPointF(c.x() - r, c.y()), QPointF(c.x() + r, c.y()));
            p.drawLine(QPointF(c.x(), c.y() - r), QPointF(c.x(), c.y() + r));
        }
    }
    p.restore();
}

void MapCanvas::set_critical(std::optional<CritLayer> crit) {
    crit_ = std::move(crit);
    update();
}

// a marker per kind in its colour over a dark edge, large and thick on the slice's own layer (explore_critical.draw_crit)
namespace {
bool same_layer(const FlowLayer& a, const FlowLayer& b) {
    if (a.groups.size() != b.groups.size() || a.heads != b.heads || a.dots != b.dots || a.key_label != b.key_label ||
        a.key_lo != b.key_lo || a.key_hi != b.key_hi || a.key_lut != b.key_lut)
        return false;
    for (size_t i = 0; i < a.groups.size(); i++) {
        const auto &x = a.groups[i], &y = b.groups[i];
        if (x.alpha != y.alpha || x.colour != y.colour || x.segs != y.segs) return false;
    }
    return true;
}
}  // namespace

void MapCanvas::set_flow(std::optional<FlowLayer> flow, bool own) {
    // the same lines again (the slice moved: the last lines stay on screen while their own are made): the picture
    // already stroked is kept (65,536 particle paths take seconds to stroke)
    if (flow && flow_ && own == flow_own_ && same_layer(*flow, *flow_)) return;
    flow_ = std::move(flow);
    flow_own_ = own;
    flow_gen_++;
    update();
}

// explore_canvas._draw_flow: each piece white (or its colour) over a dark edge at its own opacity (a path line fades
// in towards its later end, a streakline out towards its oldest matter), clipped to the map; arrowheads a fixed size
// on screen; a streakline's seed a dot; the colour's key in the top-right corner.
void MapCanvas::draw_flow(QPainter& p, const QRectF& t) {
    if (!flow_) return;
    const QRectF f = flow_own_ ? full(t) : ofull(t);
    const qreal dpr = devicePixelRatioF();
    const QSize px(int(std::ceil(width() * dpr)), int(std::ceil(height() * dpr)));
    if (flow_pic_gen_ != flow_gen_ || flow_pic_t_ != t || flow_pic_f_ != f || flow_pic_.size() != px ||
        flow_pic_.devicePixelRatio() != dpr) {
        flow_pic_ = QImage(px, QImage::Format_ARGB32_Premultiplied);
        flow_pic_.setDevicePixelRatio(dpr);
        flow_pic_.fill(Qt::transparent);
        // in horizontal bands side by side (each its own picture and painter, the lines that cross it only): the
        // stroking is most of the time, and it is split between the cores
        const int bands = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 8u));
        const int band_px = (px.height() + bands - 1) / bands;
        std::vector<QImage> part(static_cast<size_t>(bands));
        const QFont font = p.font();
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < bands; b++) {
            const int y0 = b * band_px, h = std::min(band_px, px.height() - y0);
            if (h <= 0) continue;
            QImage img(px.width(), h, QImage::Format_ARGB32_Premultiplied);
            img.setDevicePixelRatio(dpr);
            img.fill(Qt::transparent);
            QPainter q(&img);
            q.setFont(font);
            const QRectF band(0, y0 / dpr, width(), h / dpr);
            q.translate(0, -y0 / dpr);
            q.setClipRect(t.intersected(band));
            draw_flow_now(q, t, band);
            q.end();
            part[size_t(b)] = std::move(img);
        }
        QPainter q(&flow_pic_);
        q.setCompositionMode(QPainter::CompositionMode_Source);
        for (int b = 0; b < bands; b++)
            if (!part[size_t(b)].isNull()) q.drawImage(QPointF(0, b * band_px / dpr), part[size_t(b)]);
        q.end();
        flow_pic_gen_ = flow_gen_, flow_pic_t_ = t, flow_pic_f_ = f;
    }
    p.drawImage(QPointF(0, 0), flow_pic_);
}

void MapCanvas::draw_flow_now(QPainter& p, const QRectF& t, const QRectF& band) {
    const FlowLayer& fl = *flow_;
    const QRectF f = flow_own_ ? full(t) : ofull(t);
    auto at = [&](double fx, double fy) { return QPointF(f.left() + fx * f.width(), f.top() + fy * f.height()); };
    p.save();
    p.setClipRect(t, Qt::IntersectClip);
    p.setRenderHint(QPainter::Antialiasing, true);
    // a group's pieces that follow on from each other (one line's, in order) stroked as one polyline: a cap at its
    // two ends only, not at every piece (the stroker's round caps were most of the time); pieces wholly off the
    // map (a zoomed view) left out
    const QRectF keep = t.intersected(band).adjusted(-4, -4, 4, 4);
    std::vector<QPolygonF> runs;
    for (const auto& g : fl.groups) {
        runs.clear();
        bool joined = false;
        for (const QLineF& q : g.segs) {
            const QPointF a = at(q.x1(), q.y1()), b = at(q.x2(), q.y2());
            if (std::max(a.x(), b.x()) < keep.left() || std::min(a.x(), b.x()) > keep.right() ||
                std::max(a.y(), b.y()) < keep.top() || std::min(a.y(), b.y()) > keep.bottom()) {
                joined = false;
                continue;
            }
            if (joined && !runs.empty() && runs.back().back() == a) {
                // a point closer than half a pixel to the last kept one replaces it (the line's own end stays)
                QPolygonF& r = runs.back();
                if (r.size() >= 2 && std::abs(a.x() - r[r.size() - 2].x()) + std::abs(a.y() - r[r.size() - 2].y()) < 0.5)
                    r.back() = b;
                else
                    r.append(b);
            } else {
                runs.emplace_back(QPolygonF{a, b});
            }
            joined = true;
        }
        const bool white = g.colour == QColor(Qt::white);     // a coloured line a little wider: its hue must read
        p.setPen(QPen(QColor(0, 0, 0, int(std::lround(150 * g.alpha))), white ? 2.4 : 3.2, Qt::SolidLine,
                      Qt::RoundCap, Qt::BevelJoin));
        for (const QPolygonF& r : runs) p.drawPolyline(r);
        QColor c = g.colour;
        c.setAlpha(int(std::lround(255 * g.alpha)));
        p.setPen(QPen(c, white ? 1.1 : 1.8, Qt::SolidLine, Qt::RoundCap, Qt::BevelJoin));
        for (const QPolygonF& r : runs) p.drawPolyline(r);
    }
    std::vector<QLineF> heads;
    for (const auto& [fx, fy, dx, dy, flen] : fl.heads) {
        const double ex = dx * f.width(), ey = dy * f.height(), n = std::hypot(ex, ey);
        if (n <= 0) continue;
        const double ux = ex / n, uy = ey / n;
        const QPointF p1 = at(fx, fy);
        const double h = std::min(6.0, 0.4 * flen * f.width());      // a short line's head no bigger than the line
        heads.emplace_back(p1, p1 - QPointF(h * (0.87 * ux - 0.5 * uy), h * (0.87 * uy + 0.5 * ux)));
        heads.emplace_back(p1, p1 - QPointF(h * (0.87 * ux + 0.5 * uy), h * (0.87 * uy - 0.5 * ux)));
    }
    if (!heads.empty()) {
        p.setPen(QPen(QColor(0, 0, 0, 170), 2.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(heads.data(), int(heads.size()));
        p.setPen(QPen(QColor("white"), 1.2, Qt::SolidLine, Qt::RoundCap));
        p.drawLines(heads.data(), int(heads.size()));
    }
    if (!fl.dots.empty()) {
        p.setPen(QPen(QColor(0, 0, 0, 170), 0.8));
        p.setBrush(QColor("white"));
        for (const QPointF& d : fl.dots) p.drawEllipse(at(d.x(), d.y()), 2.2, 2.2);
    }
    if (!fl.key_label.isEmpty()) {                 // the colour's key: a ramp, its ends, what it is
        const QFontMetricsF fm(p.font());
        const double rw = 90, bw = std::max(rw + fm.horizontalAdvance(fl.key_lo) + fm.horizontalAdvance(fl.key_hi) + 28,
                                            fm.horizontalAdvance(fl.key_label) + 16);
        const double bh = 2 * fm.height() + 16;
        const QRectF box(t.right() - bw - 6, t.top() + 6, bw, bh);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(0, 0, 0, 120));
        p.drawRoundedRect(box, 4, 4);
        QImage ramp(256, 1, QImage::Format_RGB888);
        for (int i = 0; i < 256; i++)
            ramp.setPixelColor(i, 0, QColor(fl.key_lut[size_t(3 * i)], fl.key_lut[size_t(3 * i + 1)],
                                            fl.key_lut[size_t(3 * i + 2)]));
        const double y0 = box.top() + 6;
        const double xl = box.left() + 8 + fm.horizontalAdvance(fl.key_lo) + 6;
        p.drawImage(QRectF(xl, y0 + 2, rw, fm.height() - 4), ramp);
        p.setPen(Qt::white);
        p.drawText(QRectF(box.left() + 8, y0, xl - box.left() - 14, fm.height()), Qt::AlignRight | Qt::AlignVCenter,
                   fl.key_lo);
        p.drawText(QRectF(xl + rw + 6, y0, fm.horizontalAdvance(fl.key_hi) + 2, fm.height()),
                   Qt::AlignLeft | Qt::AlignVCenter, fl.key_hi);
        p.drawText(QRectF(box.left(), y0 + fm.height() + 2, box.width(), fm.height()), Qt::AlignCenter, fl.key_label);
    }
    p.restore();
}

void MapCanvas::set_panel_labels(std::vector<PanelLabel> labels) {
    panel_labels_ = std::move(labels);
    update();
}

void MapCanvas::set_links(std::vector<std::array<double, 4>> rects, std::vector<std::array<double, 4>> lines,
                          std::vector<std::array<int, 4>> tiles) {
    link_rects_ = std::move(rects);
    link_lines_ = std::move(lines);
    drag_tiles_ = std::move(tiles);
    update();
}

// explore_canvas._draw_links: the nested zoom's squares and lines, black on a white edge (seen over a dark map)
void MapCanvas::draw_links(QPainter& p, const QRectF& t) {
    if (link_rects_.empty() && link_lines_.empty()) return;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    for (const QPen& pen : {QPen(QColor(255, 255, 255, 215), 3.4), QPen(QColor(Qt::black), 1.5)}) {
        p.setPen(pen);
        for (const auto& r : link_rects_)
            p.drawRect(QRectF(f.left() + r[0] * s, f.top() + r[1] * s, (r[2] - r[0]) * s, (r[3] - r[1]) * s));
        for (const auto& l : link_lines_)
            p.drawLine(QPointF(f.left() + l[0] * s, f.top() + l[1] * s), QPointF(f.left() + l[2] * s, f.top() + l[3] * s));
    }
    p.restore();
}

// the rectangle dragged out from the press to 'pos', inside the picture; on the nested zoom's panels a square inside
// the panel the drag started on (none when it started on none of them: explore_canvas._drag_rect)
std::optional<QRectF> MapCanvas::band_rect(const QPointF& pos) const {
    if (!band_from_) return std::nullopt;
    const QRectF t = target();
    if (drag_tiles_.empty()) return QRectF(*band_from_, pos).normalized().intersected(t);
    const QRectF f = full(t);
    const double s = f.width() / w_;
    std::optional<QRectF> box;
    for (const auto& tl : drag_tiles_) {
        const QRectF b(f.left() + tl[0] * s, f.top() + tl[1] * s, tl[2] * s, tl[3] * s);
        if (b.contains(*band_from_)) {
            box = b.intersected(t);
            break;
        }
    }
    if (!box) return std::nullopt;
    const QPointF a = *band_from_;
    const double dx = pos.x() - a.x(), dy = pos.y() - a.y();
    const double room_x = dx >= 0 ? box->right() - a.x() : a.x() - box->left();
    const double room_y = dy >= 0 ? box->bottom() - a.y() : a.y() - box->top();
    const double side = std::max(0.0, std::min({std::max(std::abs(dx), std::abs(dy)), room_x, room_y}));
    const QPointF end(a.x() + (dx >= 0 ? side : -side), a.y() + (dy >= 0 ? side : -side));
    return QRectF(a, end).normalized();
}

void MapCanvas::set_void_mark(std::optional<VoidMark> mark) {
    if (mark == void_mark_) return;                          // (thousands of outlines take a while to draw)
    void_mark_ = std::move(mark);
    update();
}

QImage MapCanvas::picture() {
    no_mark_ = true;
    const QImage img = grab().toImage();
    no_mark_ = false;
    return img;
}

// the chosen void's outlines once more, thicker, and its number: in the middle, above or below a small outline, and always
// in view
void MapCanvas::draw_void_mark(QPainter& p, const QRectF& t) {
    if (!void_mark_ || !voids_ || no_mark_) return;
    const QRectF f = ofull(t);
    const double s = f.width() / ow();
    auto at = [&](double x, double y) { return QPointF(f.left() + x * s, f.top() + y * s); };
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    QFont font = p.font();
    font.setBold(true);
    if (font.pointSizeF() > 0) font.setPointSizeF(font.pointSizeF() * 1.25);
    const QFontMetricsF fm(font);
    const double tw = fm.horizontalAdvance(void_mark_->text), th = fm.capHeight();
    const QColor edge(0, 0, 0, 190);
    auto number = [&](QPointF c) {
        const double dx = tw / 2 + 5, dy = th / 2 + 5;
        c.setX(std::clamp(c.x(), t.left() + dx, std::max(t.left() + dx, t.right() - dx)));
        c.setY(std::clamp(c.y(), t.top() + dy, std::max(t.top() + dy, t.bottom() - dy)));
        QPainterPath path;
        path.addText(c.x() - tw / 2, c.y() + th / 2, font, void_mark_->text);
        p.strokePath(path, QPen(edge, 3.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.fillPath(path, Qt::white);
    };
    const bool solid = std::any_of(void_mark_->outlines.begin(), void_mark_->outlines.end(), [](const auto& o) { return !o.dashed; });
    for (const auto& o : void_mark_->outlines) {
        const Qt::PenStyle st = o.dashed ? Qt::DashLine : Qt::SolidLine;
        const QPointF c = at(o.x, o.y);
        p.save();
        p.translate(c);
        p.rotate(o.angle);
        p.setBrush(Qt::NoBrush);
        for (const QPen& pen : {QPen(edge, o.dashed ? 3.6 : 5.4, st), QPen(QColor(Qt::white), o.dashed ? 2.0 : 3.4, st)}) {
            p.setPen(pen);
            p.drawEllipse(QPointF(0, 0), o.rx * s, o.ry * s);
        }
        p.restore();
        if (o.dashed && solid) continue;                     // (its number stands in the other outline)
        const double a = o.angle * M_PI / 180.0, rx = o.rx * s, ry = o.ry * s;
        const double hx = std::hypot(rx * std::cos(a), ry * std::sin(a)), hy = std::hypot(rx * std::sin(a), ry * std::cos(a));
        if (!QRectF(c.x() - hx, c.y() - hy, 2 * hx, 2 * hy).intersects(t)) continue;
        const bool small = std::min(rx, ry) < std::max(tw, 2 * th);
        const bool dot = std::any_of(void_mark_->marks.begin(), void_mark_->marks.end(),
                                     [&](const auto& m) { return QLineF(at(m.x, m.y), c).length() < th + 6; });
        const double beside = hy + th / 2 + 6, room = c.y() - beside - th / 2 - 5 - t.top();
        number(small ? QPointF(c.x(), c.y() + (room < 0 ? beside : -beside)) : dot ? QPointF(c.x(), c.y() - th / 2 - 8) : c);
    }
    if (void_mark_->outlines.empty())
        for (const auto& m : void_mark_->marks) {
            const QPointF c = at(m.x, m.y);
            if (t.contains(c)) number(QPointF(c.x(), c.y() - th / 2 - 8));
        }
    p.restore();
}

// explore_canvas: a panel's label, white on a dark box at its tile's corner (several lines: what differs), no wider than
// the tile
void MapCanvas::draw_panel_labels(QPainter& p, const QRectF& t) {
    if (panel_labels_.empty()) return;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    p.save();
    const QFontMetricsF fm(p.font());
    for (const auto& l : panel_labels_) {
        const QRectF tile(f.left() + l.x * s, f.top() + l.y * s, l.w * s, l.h * s);
        QStringList lines = l.text.split('\n');
        double w = 0;
        for (auto& ln : lines) {
            if (l.w > 0) ln = fm.elidedText(ln, Qt::ElideRight, std::max(0.0, tile.width() - 22));
            w = std::max(w, fm.horizontalAdvance(ln));
        }
        const QRectF box(tile.left() + 6, tile.top() + 6, w + 10, fm.height() * lines.size() + 6);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(0, 0, 0, 165));
        p.drawRoundedRect(box, 3, 3);
        p.setPen(Qt::white);
        p.drawText(box.adjusted(5, 3, -5, -3), Qt::AlignLeft | Qt::AlignTop, lines.join('\n'));
        if (!l.cmap.empty()) draw_panel_bar(p, l, tile, box.bottom());
    }
    p.restore();
}

// a panel's own colour bar with its numbers, on a dark box as its label is ('under': the label's lower edge; none in a
// tile without the room)
void MapCanvas::draw_panel_bar(QPainter& p, const PanelLabel& l, const QRectF& tile, double under) const {
    p.save();
    QFont small = p.font();
    if (small.pointSizeF() > 0) small.setPointSizeF(0.85 * small.pointSizeF());
    p.setFont(small);
    const QFontMetricsF fm(small);
    std::vector<std::pair<double, std::string>> ticks;
    double names = 0;
    if (const ex::NamedColours* named = ex::named_colours(l.cmap)) {
        for (size_t k = 0; k < named->names.size(); k++) {
            if (double(k) < l.lo || double(k) > l.hi) continue;
            ticks.emplace_back(double(k), named->names[k]);
            names = std::max(names, fm.horizontalAdvance(QString::fromStdString(named->names[k])) + 8);
        }
        names *= double(ticks.size());
    } else {
        ticks = ex::colorbar_ticks(l.lo, l.hi, l.log, 3);
    }
    const double room = tile.width() - 12 - 16, bw = std::min(room, std::max(names, std::clamp(0.45 * tile.width(), 90.0, 180.0)));
    const double unit = l.unit.isEmpty() ? 0 : fm.horizontalAdvance(l.unit) + 6;
    const bool say = bw + unit <= room;
    const double height = 5 + 8 + 4 + fm.height() + 2;
    const QRectF box(tile.left() + 6, tile.bottom() - 6 - height, bw + (say ? unit : 0) + 16, height);
    if (bw < 60 || box.top() < under + 4) {
        p.restore();
        return;
    }
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 165));
    p.drawRoundedRect(box, 3, 3);
    const QRectF bar(box.left() + 8, box.top() + 5, bw, 8);
    const auto lut = ex::lut_over(l.cmap, l.lo, l.hi);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut[size_t(3 * i)], lut[size_t(3 * i + 1)], lut[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, names == 0);
    p.drawImage(bar, strip);
    p.setPen(Qt::white);
    p.setBrush(Qt::NoBrush);
    p.drawRect(bar);
    if (say) p.drawText(QPointF(bar.right() + 6, bar.center().y() + 0.5 * fm.ascent() - 1), l.unit);
    double last_right = -1e9;
    for (const auto& [v, text] : ticks) {
        if (!(l.hi > l.lo)) break;
        const double x = bar.left() + (v - l.lo) / (l.hi - l.lo) * bar.width();
        p.drawLine(QPointF(x, bar.bottom()), QPointF(x, bar.bottom() + 3));
        const QString t = QString::fromStdString(text);
        const double tw = fm.horizontalAdvance(t), left = std::clamp(x - tw / 2, box.left() + 3, box.right() - 3 - tw);
        if (left < last_right + 6) continue;
        p.drawText(QPointF(left, bar.bottom() + 4 + fm.ascent()), t);
        last_right = left + tw;
    }
    p.restore();
}

void MapCanvas::draw_critical(QPainter& p, const QRectF& t) {
    if (!crit_) return;
    const QRectF f = ofull(t);
    const double s = f.width() / ow();
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor dark(0, 0, 0, 170);
    for (const auto& c : crit_->points) {
        const double cx = f.left() + c.x * s, cy = f.top() + c.y * s, r = c.own ? 5.0 : 3.2;
        const auto& k = kCritColour[size_t(c.kind)];
        for (const QPen& pen : {QPen(dark, c.own ? 3.2 : 2.4), QPen(QColor(k[0], k[1], k[2]), c.own ? 1.8 : 1.0)}) {
            p.setPen(pen);
            if (c.kind == 0) {
                p.drawEllipse(QPointF(cx, cy), r, r);
            } else if (c.kind == 3) {
                p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy));
                p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r));
            } else if (c.kind == 1) {
                const double q = 0.8 * r;
                p.drawLine(QPointF(cx - q, cy - q), QPointF(cx + q, cy + q));
                p.drawLine(QPointF(cx - q, cy + q), QPointF(cx + q, cy - q));
            } else {
                const QPointF tri[3] = {QPointF(cx, cy - r), QPointF(cx + 0.87 * r, cy + 0.5 * r),
                                        QPointF(cx - 0.87 * r, cy + 0.5 * r)};
                p.drawPolygon(tri, 3);
            }
        }
    }
    p.restore();
}

ContourKey MapCanvas::stroke_key() const {
    const double r = devicePixelRatioF();
    ContourKey key;
    key.dev = QSize(int(width() * r), int(height() * r));
    key.dpr = r, key.pt = logicalDpiY() / 72.0;
    key.t = target(), key.f = full(key.t), key.w = w_, key.h = h_;
    return key;
}

void MapCanvas::finish_strokes() {
    if (contours_.empty() || w_ <= 0) return;
    const ContourKey key = stroke_key();
    if (!contour_layer_.isNull() && contour_key_ == key) return;
    contour_layer_ = stroke_contours(contours_, key);
    contour_key_ = key;
    update();
}

void MapCanvas::draw_contours(QPainter& p, const QRectF& t) {
    if (contours_.empty() && labels_.empty()) return;
    const QRectF f = full(t);
    QTransform tr;
    tr.translate(f.left(), f.top());
    tr.scale(f.width() / w_, f.height() / h_);
    // stroked opaque on a layer, laid over the map at contours.ALPHA (a translucent pen would darken every joint); the
    // layer is kept while the canvas's size and view hold (a map worker may have made it already)
    if (!contours_.empty()) {
        const ContourKey key = stroke_key();
        const bool stale = contour_layer_.isNull() || !(contour_key_ == key);
        const bool later = stale && contour_points_ > kStrokeLater && !std::getenv("LAMINA_NO_STROKE_THREAD");
        if (later) {
            if (!stroker_) stroker_ = std::make_unique<Stroker>(this);
            stroker_->ask(contours_, key);
        } else if (stale) {
            contour_layer_ = stroke_contours(contours_, key);
            contour_key_ = key;
        }
        if (!contour_layer_.isNull()) {
            p.save();
            p.setOpacity(kContourAlpha);
            if (later) {                     // the layer as it was, moved with the picture until its own is there
                const QRectF& o = contour_key_.f;
                p.setRenderHint(QPainter::SmoothPixmapTransform, true);
                p.translate(key.f.left(), key.f.top());
                p.scale(key.f.width() / std::max(1e-9, o.width()), key.f.height() / std::max(1e-9, o.height()));
                p.translate(-o.left(), -o.top());
            }
            p.drawImage(QPointF(0, 0), contour_layer_);
            p.restore();
        }
    }
    if (labels_.empty()) return;
    QFont font = p.font();
    font.setPointSizeF(std::max(7.0, font.pointSizeF() - 2));
    p.setFont(font);
    const QFontMetricsF fm(font);
    p.setRenderHint(QPainter::Antialiasing, true);
    std::vector<QPolygonF> taken;       // (choice 25: a label that would overlap one drawn already is left out)
    for (const auto& l : labels_) {
        const QPointF at = tr.map(QPointF(l.x, l.y));
        if (!t.contains(at)) continue;
        const QRectF box(-fm.horizontalAdvance(l.text) / 2 - 2, -fm.height() / 2, fm.horizontalAdvance(l.text) + 4,
                         fm.height());
        QTransform place;
        place.translate(at.x(), at.y());
        place.rotate(l.angle);
        const QPolygonF area = place.map(QPolygonF(box));
        if (std::any_of(taken.begin(), taken.end(), [&](const QPolygonF& q) { return q.intersects(area); })) continue;
        taken.push_back(area);
        p.save();
        p.translate(at);
        p.rotate(l.angle);
        QPainterPath path;
        path.addText(box.left() + 2, box.top() + fm.ascent(), font, l.text);
        const bool dark = qGray(l.colour.rgb()) < 128;
        p.setPen(QPen(dark ? QColor(255, 255, 255, 200) : QColor(0, 0, 0, 200), 2.5));
        p.setBrush(Qt::NoBrush);
        p.drawPath(path);
        p.fillPath(path, l.colour);
        p.restore();
    }
}

namespace {
void add_arrow(std::vector<QLineF>& lines, double x0, double y0, double ex, double ey) {
    const double n = std::hypot(ex, ey);
    if (n < 0.5) return;
    const double x1 = x0 + ex, y1 = y0 + ey, head = std::min(0.35 * n, 6.0), ux = ex / n, uy = ey / n;
    lines.emplace_back(x0, y0, x1, y1);
    lines.emplace_back(x1, y1, x1 - head * (0.87 * ux - 0.5 * uy), y1 - head * (0.87 * uy + 0.5 * ux));
    lines.emplace_back(x1, y1, x1 - head * (0.87 * ux + 0.5 * uy), y1 - head * (0.87 * uy - 0.5 * ux));
}
std::array<QPen, 2> arrow_pens() {               // the dark edges first
    return {QPen(QColor(0, 0, 0, 170), 2.6, Qt::SolidLine, Qt::RoundCap), QPen(QColor("white"), 1.2, Qt::SolidLine, Qt::RoundCap)};
}
double arrow_unit(const ArrowLayer& a, const QRectF& f, int w, int h) {      // one unit of dx, dy on screen
    return a.length * a.spacing * std::min(f.width() / w, f.height() / h);
}
}  // namespace

QPolygonF painted_arrow(const ArrowLayer& a, size_t k, const QPointF& at, double sx) {
    const double unit = a.length * a.spacing * sx, shaft = std::max(1e-9, kVectorShaft * a.spacing * sx);
    const double ex = a.dx[k] * unit, ey = a.dy[k] * unit;
    return placed(arrow_poly(std::hypot(ex, ey) / shaft, 3, 5, 4.5, "middle"), at, ex, ey, shaft);
}

namespace {
// maps' vectors: filled, in bands side by side
QImage fill_arrows(const ArrowLayer* of, size_t count, const ContourKey& key) {
    const double sx = key.f.width() / key.w, sy = key.f.height() / key.h;
    QImage pic = clear_layer(key.dev);
    std::vector<std::vector<QPolygonF>> shapes(count);
    std::vector<QRectF> clips(count, key.t);
    for (size_t i = 0; i < count; i++) {
        const ArrowLayer& a = of[i];
        const size_t n = a.x.size();
        shapes[i].resize(n);
        if (!a.clip.isNull())
            clips[i] = key.t.intersected(QRectF(key.f.left() + a.clip.x() * sx, key.f.top() + a.clip.y() * sy, a.clip.width() * sx,
                                                a.clip.height() * sy));
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; k++)
            shapes[i][k] = painted_arrow(a, k, {key.f.left() + a.x[k] * sx, key.f.top() + a.y[k] * sy}, sx);
    }
    const int bands = std::max(1, std::min(omp_get_max_threads(), pic.height() / 64));
    uchar* const bits = pic.bits();
    const qsizetype line = pic.bytesPerLine();
#pragma omp parallel for schedule(static)
    for (int b = 0; b < bands; b++) {
        const int y0 = int(int64_t(pic.height()) * b / bands), y1 = int(int64_t(pic.height()) * (b + 1) / bands);
        QImage part(bits + y0 * line, pic.width(), y1 - y0, line, pic.format());
        const QRectF shown(0, y0 / key.dpr, pic.width() / key.dpr, (y1 - y0) / key.dpr);
        QPainter p(&part);
        p.setTransform(QTransform(key.dpr, 0, 0, key.dpr, 0, -y0));
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        for (size_t i = 0; i < count; i++) {
            if (!clips[i].intersects(shown)) continue;
            p.setClipRect(clips[i]);
            for (size_t k = 0; k < shapes[i].size(); k++) {
                const QRectF box = shapes[i][k].boundingRect();
                if (box.bottom() < shown.top() - 1 || box.top() > shown.bottom() + 1) continue;
                p.setBrush(QColor(of[i].colours[k]));
                p.drawPolygon(shapes[i][k]);
            }
        }
    }
    pic.setDevicePixelRatio(key.dpr);
    return pic;
}
}  // namespace

QImage stroke_arrows(const std::vector<ArrowLayer>& painted, const ContourKey& key) {
    return fill_arrows(painted.data(), painted.size(), key);
}

QImage stroke_arrows(const ArrowLayer& a, const ContourKey& key) {
    if (a.painted) return fill_arrows(&a, 1, key);
    const double sx = key.f.width() / key.w, sy = key.f.height() / key.h, unit = arrow_unit(a, key.f, key.w, key.h);
    std::vector<QLineF> lines;
    for (size_t k = 0; k < a.x.size(); k++) {
        const double ex = a.dx[k] * unit, ey = a.dy[k] * unit;
        add_arrow(lines, key.f.left() + a.x[k] * sx - ex / 2, key.f.top() + a.y[k] * sy - ey / 2, ex, ey);     // centred on the block
    }
    QImage pic = clear_layer(key.dev);
    QTransform to_device;
    to_device.scale(key.dpr, key.dpr);
    // (as QPainter::drawLines strokes them: 16 lines to an outline)
    std::vector<StrokeSet> sets;
    for (const QPen& pen : arrow_pens())
        for (size_t k = 0; k < lines.size(); k++) {
            if (k % 16 == 0) sets.emplace_back().pen = pen;
            sets.back().pts.push_back(lines[k].p1());
            sets.back().pts.push_back(lines[k].p2());
            sets.back().end_line();
        }
    if (std::all_of(sets.begin(), sets.end(), [&](const StrokeSet& q) { return fills_strokes(pic, to_device, q.pen); })) {
        fill_strokes(pic, to_device, painter_clip(to_device, key.t), sets);
        pic.setDevicePixelRatio(key.dpr);
    } else {
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        q.setRenderHint(QPainter::Antialiasing, true);
        for (const QPen& pen : arrow_pens()) q.setPen(pen), q.drawLines(lines.data(), int(lines.size()));
    }
    return pic;
}

void MapCanvas::draw_arrows(QPainter& p, const QRectF& t) {
    follow_vectors();
    if (panel_vectors_.empty() && (!arrows_ || arrows_->x.empty())) return;
    p.setRenderHint(QPainter::Antialiasing, true);
    // on a layer of their own, kept until the map or its place changes: a repaint does not stroke them again
    const ContourKey key = stroke_key();
    if (arrow_pic_.isNull() || !(arrow_key_ == key)) arrow_pic_ = arrows_ ? stroke_arrows(*arrows_, key) : stroke_arrows(panel_vectors_, key), arrow_key_ = key;
    p.drawImage(QPointF(0, 0), arrow_pic_);
}

// the arrows' key: a round speed's arrow and its value, in the lower-right corner
void MapCanvas::draw_arrow_key(QPainter& p, const QRectF& t) {
    if (!arrows_ || arrows_->x.empty()) return;
    const ArrowLayer& a = *arrows_;
    if (!(a.key_speed > 0 && a.key_length > 0)) return;
    p.setRenderHint(QPainter::Antialiasing, true);
    const double len = a.key_length * arrow_unit(a, full(t), w_, h_);
    const QString text = QString::number(a.key_speed, 'g', 6) + " " + a.unit;
    const QFontMetricsF fm(p.font());
    const double bw = std::max(len, fm.horizontalAdvance(text)) + 16, bh = fm.height() + 18;
    const QRectF box(t.right() - bw - 6, t.bottom() - bh - 6, bw, bh);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 120));
    p.drawRoundedRect(box, 4, 4);
    std::vector<QLineF> lines;
    add_arrow(lines, box.center().x() - len / 2, box.top() + 8, len, 0);
    for (const QPen& pen : arrow_pens()) p.setPen(pen), p.drawLines(lines.data(), int(lines.size()));
    p.setPen(Qt::white);
    p.drawText(QRectF(box.left(), box.top() + 12, box.width(), fm.height() + 4), Qt::AlignCenter, text);
}

void MapCanvas::draw_axes(QPainter& p, const QRectF& t) {
    const QRect s = source();
    // the units of the part shown: x left to right, y bottom to top
    const double ax0 = axes_.x0 + (axes_.x1 - axes_.x0) * double(s.left()) / w_;
    const double ax1 = axes_.x0 + (axes_.x1 - axes_.x0) * double(s.left() + s.width()) / w_;
    const double ay1 = axes_.y1 - (axes_.y1 - axes_.y0) * double(s.top()) / h_;
    const double ay0 = axes_.y1 - (axes_.y1 - axes_.y0) * double(s.top() + s.height()) / h_;
    p.setRenderHint(QPainter::Antialiasing, false);
    const QColor ink = palette().color(QPalette::WindowText);
    p.setPen(ink);
    p.setBrush(Qt::NoBrush);
    p.drawRect(t);
    const QFontMetricsF fm(p.font());
    const auto xt = ex::nice_ticks(ax0, ax1, 6), yt = ex::nice_ticks(ay0, ay1, 6);
    double last_right = -1e9;
    for (double v : xt) {
        const double x = t.left() + (v - ax0) / (ax1 - ax0) * t.width();
        p.drawLine(QPointF(x, t.bottom()), QPointF(x, t.bottom() + 4));
        const QString text = num_text(v, xt);
        const double tw = fm.horizontalAdvance(text);
        if (x - tw / 2 > last_right + 6) {             // a label that would collide is dropped
            p.drawText(QPointF(x - tw / 2, t.bottom() + 5 + fm.ascent()), text);
            last_right = x + tw / 2;
        }
    }
    double last_top = 1e9;
    for (double v : yt) {
        const double y = t.bottom() - (v - ay0) / (ay1 - ay0) * t.height();
        p.drawLine(QPointF(t.left() - 4, y), QPointF(t.left(), y));
        const QString text = num_text(v, yt);
        if (y + fm.height() / 2 < last_top - 2) {
            p.drawText(QPointF(t.left() - 6 - fm.horizontalAdvance(text), y + fm.ascent() / 2 - 1), text);
            last_top = y - fm.height() / 2;
        }
    }
    const QString unit = axes_.unit.isEmpty() ? QString() : " [" + axes_.unit + "]";
    p.drawText(QRectF(t.left(), t.bottom() + 4 + fm.height(), t.width(), fm.height() + 2), Qt::AlignHCenter,
               axes_.x_name + unit);
    p.save();
    p.translate(t.left() - kMarginLeft + 12, t.center().y());   // (beside its numbers, also where the picture is centred)
    p.rotate(-90);
    p.drawText(QRectF(-t.height() / 2, -fm.height(), t.height(), fm.height() + 2), Qt::AlignHCenter,
               axes_.y_name + unit);
    p.restore();
    // a scale bar of a round length in the lower-left corner
    const double span = ax1 - ax0;
    const double len = ex::nice_length(span, 0.2);
    if (len > 0 && !axes_.unit.isEmpty()) {
        const double px = len / span * t.width();
        const QPointF a(t.left() + 12, t.bottom() - 14), b(a.x() + px, a.y());
        const bool on_white = arrows_ && arrows_->painted;
        const QColor bar = on_white ? Qt::black : Qt::white, halo = on_white ? QColor(255, 255, 255, 230) : QColor(0, 0, 0, 170);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(QPen(halo, on_white ? 7.0 : 4.5, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        p.setPen(QPen(bar, 2.0, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(a, b);
        const QString text = QString::fromStdString(ex::tick_text(len, {len})) + " " + axes_.unit;
        QPainterPath path;
        path.addText(a.x(), a.y() - 6, p.font(), text);
        p.setPen(QPen(halo, on_white ? 5.0 : 2.5));
        p.drawPath(path);
        p.fillPath(path, bar);
    }
}

void MapCanvas::resizeEvent(QResizeEvent*) { scaled_ = QImage(); }

void MapCanvas::set_view(std::array<double, 4> v) {
    const double w = std::clamp(v[2] - v[0], w_ > 0 ? std::min(1.0, double(kMinViewPx) / w_) : 0.01, 1.0);
    const double h = std::clamp(v[3] - v[1], h_ > 0 ? std::min(1.0, double(kMinViewPx) / h_) : 0.01, 1.0);
    // (a narrower one is shown in the middle)
    const double x0 = std::clamp(v[0] - (w - (v[2] - v[0])) / 2, 0.0, 1.0 - w);
    const double y0 = std::clamp(v[1] - (h - (v[3] - v[1])) / 2, 0.0, 1.0 - h);
    view_ = {x0, y0, x0 + w, y0 + h};
    if (std::min(w, h) > 1.0 - 1e-6) view_ = {0, 0, 1, 1};     // (zoomed in and out again: all but 1)
    scaled_ = QImage();
    update();
    if (on_view_changed) on_view_changed();
}

void MapCanvas::zoom_by(double factor, std::optional<QPointF> about) {
    if (w_ <= 0 || factor <= 0) return;
    const QRectF t = target();
    const QPointF c = about.value_or(t.center());
    const QRectF f = full(t);
    const double fx = std::clamp((c.x() - f.left()) / f.width(), 0.0, 1.0);
    const double fy = std::clamp((c.y() - f.top()) / f.height(), 0.0, 1.0);
    const double w = (view_[2] - view_[0]) / factor, h = (view_[3] - view_[1]) / factor;
    // the point under 'about' stays put
    const double ox = fx - (fx - view_[0]) / factor, oy = fy - (fy - view_[1]) / factor;
    set_view({ox, oy, ox + w, oy + h});
}

void MapCanvas::reset_view() { set_view({0, 0, 1, 1}); }

void MapCanvas::zoom_to(double x0, double y0, double x1, double y1) {
    if (w_ <= 0) return;
    const double ax = std::min(x0, x1) / w_, bx = std::max(x0, x1) / w_;
    const double ay = std::min(y0, y1) / h_, by = std::max(y0, y1) / h_;
    set_view({ax, ay, bx, by});
}

bool two_finger_scroll(const QWheelEvent& e) {      // (macOS gives a mouse's wheel pixels too, but no phase)
    return !e.pixelDelta().isNull() && !(e.modifiers() & Qt::ControlModifier) &&
           (e.phase() != Qt::NoScrollPhase || e.deviceType() == QInputDevice::DeviceType::TouchPad);
}

void MapCanvas::wheelEvent(QWheelEvent* e) {
    const QPoint px = e->pixelDelta(), ang = e->angleDelta();
    if (two_finger_scroll(*e)) {
        const QRectF f = full(target());
        const double dx = -px.x() / f.width(), dy = -px.y() / f.height();
        set_view({view_[0] + dx, view_[1] + dy, view_[2] + dx, view_[3] + dy});
    } else if (ang.y() != 0) {
        zoom_by(std::pow(1.25, ang.y() / 120.0), e->position());
    }
    e->accept();
}

bool MapCanvas::event(QEvent* e) {
    if (e->type() == QEvent::NativeGesture) {
        auto* g = static_cast<QNativeGestureEvent*>(e);
        if (g->gestureType() == Qt::ZoomNativeGesture) {
            zoom_by(1.0 + g->value(), g->position());
            return true;
        }
    }
    return QWidget::event(e);
}

void MapCanvas::mousePressEvent(QMouseEvent* e) {
    if (e->button() == Qt::MiddleButton) {           // a middle-button drag moves the magnified picture
        pan_from_ = e->position();
        drag_view_ = view_;
        return;
    }
    if (e->button() != Qt::LeftButton) return;
    drag_from_ = e->position();
    drag_view_ = view_;
    if (on_rect && w_ > 0 && target().contains(e->position())) band_from_ = e->position();
}

void MapCanvas::mouseMoveEvent(QMouseEvent* e) {
    if (pan_from_ && (e->buttons() & Qt::MiddleButton)) {
        const QRectF f = full(target());
        const double dx = -(e->position().x() - pan_from_->x()) / f.width();
        const double dy = -(e->position().y() - pan_from_->y()) / f.height();
        set_view({drag_view_[0] + dx, drag_view_[1] + dy, drag_view_[2] + dx, drag_view_[3] + dy});
    } else if (band_from_ && (e->buttons() & Qt::LeftButton)) {
        band_to_ = e->position();
        update();
    } else if (drag_from_ && (e->buttons() & Qt::LeftButton) && view_ != std::array<double, 4>{0, 0, 1, 1}) {
        const QRectF f = full(target());
        const double dx = -(e->position().x() - drag_from_->x()) / f.width();
        const double dy = -(e->position().y() - drag_from_->y()) / f.height();
        set_view({drag_view_[0] + dx, drag_view_[1] + dy, drag_view_[2] + dx, drag_view_[3] + dy});
    }
    if (on_hover) {
        const auto px = pixel(e->position());
        on_hover(px ? px->x() : -1, px ? px->y() : -1);
    }
}

void MapCanvas::mouseReleaseEvent(QMouseEvent* e) {
    if (e->button() == Qt::MiddleButton) {
        pan_from_.reset();
        return;
    }
    if (band_from_) {                                // a rectangle: the zoom's (in image pixels, inside the picture)
        const QPointF a = *band_from_, b = e->position();
        const auto br = band_rect(b);
        band_from_.reset(), band_to_.reset();
        update();
        if ((b - a).manhattanLength() >= 4 && w_ > 0 && br) {
            const QRectF t = target(), f = full(t);
            const QRectF r = *br;
            auto ix = [&](double x) { return std::clamp((x - f.left()) / f.width() * w_, 0.0, double(w_)); };
            auto iy = [&](double y) { return std::clamp((y - f.top()) / f.height() * h_, 0.0, double(h_)); };
            drag_from_.reset();
            if (r.width() > 0 && r.height() > 0) on_rect(ix(r.left()), iy(r.top()), ix(r.right()), iy(r.bottom()));
            return;
        }
    }
    if (drag_from_ && (e->position() - *drag_from_).manhattanLength() < 4) {
        if (const auto px = pixel(e->position())) {
            if (on_click) on_click(px->x(), px->y());
            if (on_click_at) {
                const QRectF f = full(target());
                on_click_at((e->position().x() - f.left()) / f.width() * w_,
                            (e->position().y() - f.top()) / f.height() * h_);
            }
        }
    }
    drag_from_.reset();
}

void MapCanvas::mouseDoubleClickEvent(QMouseEvent*) {
    if (on_double) on_double();
    else reset_view();
}

void MapCanvas::leaveEvent(QEvent*) {
    if (on_hover) on_hover(-1, -1);
}

// ------------------------------------------------------------------------------------------------ ColorBar
ColorBar::ColorBar(QWidget* parent) : QWidget(parent) { setMinimumHeight(54); }

void ColorBar::set(const std::string& cmap, double lo, double hi, const QString& label, bool log, int64_t nodata_cells,
                   std::vector<std::pair<double, QColor>> level_marks) {
    lut_ = ex::lut_over(cmap, lo, hi);
    const ex::NamedColours* named = ex::named_colours(cmap);
    names_ = named ? named->names : std::vector<std::string>{};
    lo_ = lo, hi_ = hi;
    label_ = label;
    log_ = log;
    nodata_ = nodata_cells;
    marks_ = std::move(level_marks);
    shown_ = true;
    update();
}

void ColorBar::set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log) {
    set("", lo, hi, label, log, 0);
    lut_ = lut;
}

void ColorBar::set_span(double left, double right) {
    if (left == span_l_ && right == span_r_) return;
    span_l_ = left, span_r_ = right;
    update();
}

void ColorBar::clear() {
    shown_ = false;
    update();
}

void ColorBar::paintEvent(QPaintEvent*) {
    if (!shown_) return;
    QPainter p(this);
    const QFontMetricsF fm(p.font());
    const double key_w = nodata_ > 0 ? fm.horizontalAdvance("no value") + 26 : 0;
    const bool span = span_l_ < span_r_ && span_l_ >= 0 && span_r_ <= width();
    const double l = span ? span_l_ : kMarginLeft, r = span ? span_r_ : width() - kMarginRight;
    const QRectF bar(l, 4, std::max(40.0, r - l - key_w), 14);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut_[size_t(3 * i)], lut_[size_t(3 * i + 1)], lut_[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, names_.empty());
    p.drawImage(bar, strip);
    const QColor ink = palette().color(QPalette::WindowText);
    // the contour levels drawn, marked across the bar
    for (const auto& [v, c] : marks_) {
        if (!(v >= lo_ && v <= hi_) || hi_ <= lo_) continue;
        const double x = bar.left() + (v - lo_) / (hi_ - lo_) * bar.width();
        p.setPen(QPen(c, 1.2));
        p.drawLine(QPointF(x, bar.top()), QPointF(x, bar.bottom()));
    }
    p.setPen(ink);
    p.drawRect(bar);
    // round ticks (whole decades, 10^k, on a log map), labels that would collide dropped; the names of the values
    double last_right = -1e9;
    std::vector<std::pair<double, std::string>> ticks;
    for (size_t k = 0; k < names_.size(); k++)
        if (double(k) >= lo_ && double(k) <= hi_) ticks.emplace_back(double(k), names_[k]);
    if (names_.empty()) ticks = ex::colorbar_ticks(lo_, hi_, log_, 6);
    if (hi_ > lo_)
        for (const auto& [v, text] : ticks) {
            const double x = bar.left() + (v - lo_) / (hi_ - lo_) * bar.width();
            p.drawLine(QPointF(x, bar.bottom()), QPointF(x, bar.bottom() + 4));
            const QString t = QString::fromStdString(text);
            const double tw = fm.horizontalAdvance(t);
            if (x - tw / 2 > last_right + 6) {
                p.drawText(QPointF(x - tw / 2, bar.bottom() + 5 + fm.ascent()), t);
                last_right = x + tw / 2;
            }
        }
    if (label_on_)
        p.drawText(QRectF(bar.left(), bar.bottom() + 5 + fm.height(), bar.width(), fm.height() + 2), Qt::AlignHCenter, label_);
    if (nodata_ > 0) {             // the "no value" grey: NaN, or a log map's cells <= 0
        const QRectF sw(bar.right() + 12, bar.top(), 14, bar.height());
        const auto g = ex::kNoDataRgb;
        p.fillRect(sw, QColor(g[0], g[1], g[2]));
        p.drawRect(sw);
        p.drawText(QPointF(sw.left() - 4, bar.bottom() + 5 + fm.ascent()), "no value");
    }
}

// ------------------------------------------------------------------------------------------------ contour strokes
// The contour layer (MapCanvas::draw_contours): per level one QPainter::drawPath of its lines, stroked opaque and
// antialiased. Qt fills a stroke as one outline, and an outline of many thousand lines crossing the whole picture costs
// it seconds (its rasterizer sorts the cells of every pixel row, and a row of a crowded map holds thousands), so the
// layer is drawn in tiles of the picture instead, on several threads, with the same pixels:
//  - a tile is clipped to itself; a line that never comes near it adds nothing to its pixels, so only the lines whose
//    stroke can reach the tile are drawn there (all of them in one path per level, as before);
//  - a solid line is cut to the runs of its segments that come within reach of the tile (each run ends at a point well
//    outside it, so the outline inside the tile is the same); a dashed line is drawn whole (its dashes start at its
//    beginning);
//  - the levels are drawn in their order in every tile, so where lines of two levels meet they lie as before.
namespace {

struct StrokeLine {
    std::vector<QPointF> pts;           // logical canvas pixels (tr.map of the level's path: the same numbers)
    bool closed = false;                 // its last point is its first (the stroker joins them)
    double x0 = 0, x1 = 0, y0 = 0, y1 = 0;   // its bounding box in device pixels
};

struct StrokeLevel {
    QPen pen;
    bool dashed = false;
    double reach = 0;                    // device pixels a stroke reaches past its line: half its width and a margin
    std::vector<StrokeLine> lines;
};

}  // namespace

ContourKey contour_key(const CanvasGeom& g, int w, int h, double aspect) {
    const CanvasLayout L = canvas_layout(g, w, h, aspect);
    ContourKey k;
    k.dev = QSize(int(g.size.width() * g.dpr), int(g.size.height() * g.dpr));
    k.dpr = g.dpr, k.pt = g.pt;
    k.t = L.t, k.f = L.f, k.w = w, k.h = h;
    return k;
}

QImage clear_layer(QSize size) {
    // (filled by one thread: calloc's untouched pages, first written by the threads that stroke, cost more than this)
    QImage layer(size, QImage::Format_ARGB32_Premultiplied);
    layer.fill(Qt::transparent);
    return layer;
}

QImage stroke_contours(const std::vector<ContourLayer>& layers, const ContourKey& key, int threads, const QRect& part) {
    // the same pixels from the outlines' cells (stroke_fill.h): no walk of a tile's lines per pool of cells
    static const bool qt_only = std::getenv("LAMINA_QT_STROKES") != nullptr;      // (checks: the tiles below)
    if (!qt_only && !layers.empty() && !key.dev.isEmpty()) {
        const QRect of = part.isNull() ? QRect(QPoint(0, 0), key.dev) : part & QRect(QPoint(0, 0), key.dev);
        QImage layer = clear_layer(of.size());
        QTransform to_canvas, to_device;
        to_canvas.translate(key.f.left(), key.f.top());
        to_canvas.scale(key.f.width() / std::max(1, key.w), key.f.height() / std::max(1, key.h));
        to_device.scale(key.dpr, key.dpr);
        std::vector<StrokeSet> sets(layers.size());
        bool all = true;
#pragma omp parallel for schedule(dynamic, 1) reduction(&& : all)
        for (size_t k = 0; k < layers.size(); k++) {
            const ContourLayer& c = layers[k];
            StrokeSet& s = sets[k];
            s.pen = QPen(c.colour, std::max(0.6, c.width_pt * key.pt), c.dashed ? Qt::DashLine : Qt::SolidLine,
                         Qt::RoundCap, Qt::RoundJoin);
            all = all && fills_strokes(layer, to_device, s.pen);
            s.pts.reserve(size_t(c.path.elementCount()));
            for (int i = 0; i < c.path.elementCount(); i++) {
                const QPainterPath::Element e = c.path.elementAt(i);
                if (e.isMoveTo()) s.end_line();
                s.pts.push_back(to_canvas.map(QPointF(e.x, e.y)));
            }
            s.end_line();
        }
        if (all) {
            fill_strokes(layer, to_device, painter_clip(to_device, key.t), sets, threads, of.topLeft());
            layer.setDevicePixelRatio(key.dpr);
            return layer;
        }
    }
    if (!part.isNull()) return stroke_contours(layers, key, threads).copy(part & QRect(QPoint(0, 0), key.dev));
    const QSize size = key.dev;
    const double dpr = key.dpr, pt = key.pt;
    const QRectF clip = key.t;
    QTransform tr;
    tr.translate(key.f.left(), key.f.top());
    tr.scale(key.f.width() / std::max(1, key.w), key.f.height() / std::max(1, key.h));
    int tile = 128;
    QImage layer(size, QImage::Format_ARGB32_Premultiplied);
    layer.setDevicePixelRatio(dpr);
    layer.fill(Qt::transparent);
    if (layers.empty() || size.isEmpty()) return layer;
    std::vector<StrokeLevel> levels;
    for (const auto& c : layers) {
        StrokeLevel L;
        L.pen = QPen(c.colour, std::max(0.6, c.width_pt * pt), c.dashed ? Qt::DashLine : Qt::SolidLine, Qt::RoundCap,
                     Qt::RoundJoin);
        L.dashed = c.dashed;
        L.reach = 0.5 * L.pen.widthF() * dpr + 3.0;
        const QPainterPath p = tr.map(c.path);
        StrokeLine cur;
        auto flush = [&] {
            if (cur.pts.empty()) return;
            cur.closed = cur.pts.size() > 2 && cur.pts.front() == cur.pts.back();
            double x0 = cur.pts[0].x(), x1 = x0, y0 = cur.pts[0].y(), y1 = y0;
            for (const QPointF& q : cur.pts) {
                x0 = std::min(x0, q.x()), x1 = std::max(x1, q.x());
                y0 = std::min(y0, q.y()), y1 = std::max(y1, q.y());
            }
            cur.x0 = x0 * dpr, cur.x1 = x1 * dpr, cur.y0 = y0 * dpr, cur.y1 = y1 * dpr;
            L.lines.push_back(std::move(cur));
            cur = StrokeLine{};
        };
        for (int i = 0; i < p.elementCount(); i++) {
            const QPainterPath::Element e = p.elementAt(i);
            if (e.isMoveTo()) flush();
            cur.pts.emplace_back(e.x, e.y);
        }
        flush();
        levels.push_back(std::move(L));
    }
    tile = std::max(16, tile);
    const int tw = (size.width() + tile - 1) / tile, th = (size.height() + tile - 1) / tile;
    std::atomic<int> next{0};
    uchar* bits = layer.bits();                  // (detached once here: the threads' pictures share these bytes)
    const qsizetype bpl = layer.bytesPerLine();
    auto work = [&] {
        // a thread takes one tile at a time (a row at a time left the crowded rows to a few threads: the Mac's
        // scroll bench, 187 -> 152 ms), each tile a painter on its own picture over the shared bytes
        for (int idx; (idx = next++) < tw * th;) {
            const int row = idx / tw, col = idx % tw;
            const QRect dev(col * tile, row * tile, tile, tile);
            const QRect part = dev.intersected(QRect(QPoint(0, 0), size));
            QImage view(bits, size.width(), size.height(), bpl, QImage::Format_ARGB32_Premultiplied);
            view.setDevicePixelRatio(dpr);
            QPainter q(&view);
            q.setRenderHint(QPainter::Antialiasing, true);
            q.setClipRect(clip);
            q.setClipRect(QRectF(part.x() / dpr, part.y() / dpr, part.width() / dpr, part.height() / dpr),
                          Qt::IntersectClip);
            for (const StrokeLevel& L : levels) {
                // the device pixels a stroke may touch to change one of the tile's
                const double nx0 = part.left() - L.reach, nx1 = part.left() + part.width() + L.reach;
                const double ny0 = part.top() - L.reach, ny1 = part.top() + part.height() + L.reach;
                auto near = [&](double x0, double x1, double y0, double y1) {
                    return x1 >= nx0 && x0 <= nx1 && y1 >= ny0 && y0 <= ny1;
                };
                QPainterPath path;
                for (const StrokeLine& ln : L.lines) {
                    if (!near(ln.x0, ln.x1, ln.y0, ln.y1)) continue;
                    const size_t n = ln.pts.size();
                    auto seg_near = [&](size_t i) {        // segment i: points i, i + 1
                        const QPointF& a = ln.pts[i];
                        const QPointF& b = ln.pts[i + 1];
                        return near(std::min(a.x(), b.x()) * dpr, std::max(a.x(), b.x()) * dpr,
                                    std::min(a.y(), b.y()) * dpr, std::max(a.y(), b.y()) * dpr);
                    };
                    bool whole = L.dashed || n < 3;
                    if (!whole) {
                        whole = true;
                        for (size_t i = 0; i + 1 < n && whole; i++) whole = seg_near(i);
                    }
                    if (whole) {
                        path.moveTo(ln.pts[0]);
                        for (size_t i = 1; i < n; i++) path.lineTo(ln.pts[i]);
                        continue;
                    }
                    // the runs of segments within reach; a closed line starts after a segment out of reach, so that no
                    // run is cut at its first point
                    size_t start = 0;
                    if (ln.closed)
                        while (seg_near(start)) start++;
                    const size_t segs = n - 1;
                    bool open = false;
                    for (size_t s = 0; s < segs; s++) {
                        const size_t i = ln.closed ? (start + s) % segs : s;
                        if (!seg_near(i)) {
                            open = false;
                            continue;
                        }
                        if (!open) path.moveTo(ln.pts[i]);
                        path.lineTo(ln.pts[i + 1]);
                        open = true;
                    }
                }
                if (path.isEmpty()) continue;
                // a pen of its own: a QPen's private part is shared by its copies and fills its dash pattern on
                // first use, unguarded, so threads drawing with copies of one dashed pen raced on it
                q.setPen(QPen(L.pen.color(), L.pen.widthF(), L.pen.style(), Qt::RoundCap, Qt::RoundJoin));
                q.setBrush(Qt::NoBrush);
                q.drawPath(path);
            }
        }
    };
    if (threads <= 0) threads = int(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    threads = std::min(threads, tw * th);   // (a tile each: capped at the rows, a crowded row kept a few threads busy)
    if (threads <= 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        for (int i = 0; i < threads; i++) pool.emplace_back(work);
        for (auto& t : pool) t.join();
    }
    return layer;
}

}  // namespace lamina::app
