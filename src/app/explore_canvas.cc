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
#include <utility>

#include <omp.h>

#include "../analysis/explore_view.h"
#include "overlay_style.h"
#include "quiver.h"
#include "stroke_fill.h"
#include "vector_arrows.h"

namespace lamina::app {

namespace ex = lamina::explore;

namespace {
constexpr double kContourAlpha = 0.7;                   // contours.ALPHA: the layer laid over the map
// made in the paint event up to these sizes (some ms), by a thread beyond them
constexpr size_t kLinePointsNow = 8000;                  // contour points
constexpr size_t kArrowsNow = 300;
constexpr size_t kFlowPiecesNow = 1500;
constexpr size_t kOverNow = 1500;                        // pieces of the lines and dots of set_marks
constexpr double kShrinkNow = 1.6e6;                     // picture pixels shrunk to the screen's
constexpr double kMarksNow = 6;                          // voids and critical points: ms, about, for those in view
constexpr double kMarkMs = 0.02, kRingMs = 0.005;        // ... of a mark, of an outline per device pixel of its radius
constexpr auto kLateAfter = std::chrono::milliseconds(80);       // flow lines for a view passed by are given up after this
constexpr double kMarginLeft = 54, kMarginBottom = 34, kMarginTop = 6, kMarginRight = 10, kMarginNoAxis = 6;

QString num_text(double v, const std::vector<double>& ticks) { return QString::fromStdString(ex::tick_text(v, ticks)); }
}  // namespace

// ------------------------------------------------------------------------------------------------ MapCanvas
// Makes the layers for another content, size or view off the screen's thread: only for the last one asked for
struct MapCanvas::Maker {
    struct Job {
        Contents in;
        CanvasPlace at;
        Layers with;                         // the layers that the canvas has already
        Kinds need{};
    };
    explicit Maker(MapCanvas* c) : canvas(c), thread([this] { loop(); }) {}
    ~Maker() {
        {
            std::lock_guard<std::mutex> l(m);
            stop = newer = true;
        }
        cv.notify_all();
        thread.join();
    }
    // (what is on its way already is not asked for again)
    void ask(const Contents& in, const CanvasPlace& at, const Layers& with, const Kinds& need) {
        std::lock_guard<std::mutex> l(m);
        if (asked && asked->first == in.no && asked->second == at) return;
        asked = std::make_pair(in.no, at);
        next = Job{in, at, with, need};
        newer = true;
        cv.notify_all();
    }
    void loop() {
        Layers had;                          // what the job before made (the next may have asked for it too)
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                if (!next) had = Layers{};
                cv.wait(l, [this] { return stop || next; });
                if (stop) return;
                j = std::move(*next);
                next.reset();
                newer = false;
            }
            for (int i = 0; i < kKinds && !newer; i++) {
                const Kind k = Kind(i);
                if (!j.need[size_t(k)]) continue;
                if (fits(k, had, j.in, j.at)) copy(k, had, j.with);
                else {
                    const auto from = std::chrono::steady_clock::now();
                    make(k, j.in, j.at, j.with, [&] { return newer && std::chrono::steady_clock::now() - from > kLateAfter; });
                    if (!fits(k, j.with, j.in, j.at)) break;           // (given up)
                }
                copy(k, j.with, had);
                std::lock_guard<std::mutex> l(m);
                if (stop) return;
                QMetaObject::invokeMethod(canvas, [this, k, in = j.in, at = j.at, made = j.with] { canvas->take(k, in, at, made); },
                                          Qt::QueuedConnection);
            }
            std::lock_guard<std::mutex> l(m);
            if (!stop && !next)
                QMetaObject::invokeMethod(canvas, [this, no = j.in.no, at = j.at] {
                    std::lock_guard<std::mutex> l(m);
                    if (asked && asked->first == no && asked->second == at) asked.reset();
                }, Qt::QueuedConnection);
        }
    }
    MapCanvas* canvas;
    std::mutex m;
    std::condition_variable cv;
    std::optional<Job> next;
    std::optional<std::pair<uint64_t, CanvasPlace>> asked;             // until the canvas has its last layer
    std::atomic<bool> newer{false};          // another job waits, or none is to be made any more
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
    set_image(std::make_shared<const std::vector<uint8_t>>(std::move(rgb)), w, h, axes, keep_view, any_size);
}

void MapCanvas::set_image(std::shared_ptr<const std::vector<uint8_t>> rgb, int w, int h, const Axes& axes, bool keep_view,
                          bool any_size) {
    const bool same_size = w == w_ && h == h_;
    in_.rgb = std::move(rgb);
    in_.w = w_ = w, in_.h = h_ = h;
    full_side_ = 0;
    changed_content(in_.image_no);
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
    const uint64_t no = in_.no + 1;
    in_ = Contents{};
    in_.image_no = in_.lines_no = in_.arrows_no = in_.flow_no = in_.over_no = in_.marks_no = in_.no = no;
    made_ = Layers{};
    w_ = h_ = 0;
    void_mark_.reset();
    panel_labels_.clear();
    link_rects_.clear(), link_lines_.clear(), drag_tiles_.clear();
    overlay_frame_.reset();
    message_ = message;
    view_ = {0, 0, 1, 1};
    band_from_.reset();
    update();
}

void MapCanvas::set_contours(std::vector<ContourLayer> layers, std::vector<ContourLabel> labels) {
    in_.line_points = 0;
    for (const auto& c : layers) in_.line_points += size_t(c.path.elementCount());
    in_.lines = std::make_shared<const std::vector<ContourLayer>>(std::move(layers));
    in_.labels = std::make_shared<const std::vector<ContourLabel>>(std::move(labels));
    changed_content(in_.lines_no);
    made_.lines = Layer{};
    update();
}

void MapCanvas::set_arrows(std::optional<ArrowLayer> arrows, const CanvasPrep& prep) {
    in_.arrows = arrows ? std::make_shared<const ArrowLayer>(std::move(*arrows)) : nullptr;
    in_.panel_arrows = nullptr;
    in_.vectors = nullptr;
    changed_content(in_.arrows_no);
    made_.arrows = Layer{prep.arrows, prep.arrows_key, in_.arrows_no};
    update();
}

void MapCanvas::set_panel_vectors(std::vector<ArrowLayer> panels, const CanvasPrep& prep) {
    set_arrows(std::nullopt, prep);
    if (!panels.empty()) in_.panel_arrows = std::make_shared<const std::vector<ArrowLayer>>(std::move(panels));
}

void MapCanvas::set_vectors(std::function<ArrowLayer(const std::array<double, 4>&)> of, ArrowLayer made,
                            const std::array<double, 4>& view, const CanvasPrep& prep) {
    set_arrows(std::move(made), prep);
    in_.vectors = std::move(of), in_.vectors_view = view;
}

void MapCanvas::follow_vectors() {
    if (!in_.vectors || in_.vectors_view == view_) return;
    in_.arrows = std::make_shared<const ArrowLayer>(in_.vectors(view_));
    in_.vectors_view = view_;
}

CanvasLayout canvas_layout(const CanvasGeom& g, int w, int h, double aspect) {
    CanvasLayout L;
    const QRectF area(kMarginLeft, kMarginTop, std::max(10.0, g.size.width() - kMarginLeft - kMarginRight),
                      std::max(10.0, g.size.height() - kMarginTop - g.bottom));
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
    g.bottom = x_axis_ ? kMarginBottom : kMarginNoAxis;
    return g;
}

int MapCanvas::fit_height() const {
    CanvasGeom g = geom();
    g.size.setHeight(1 << 20);
    const QRectF t = canvas_layout(g, w_, h_, axes_.aspect).t;
    return std::max(minimumHeight(), int(std::ceil(t.height() + kMarginTop + g.bottom)));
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

void MapCanvas::set_prepared(const CanvasPrep& prep) {
    if (!prep.scaled.isNull()) made_.shrunk = prep.scaled, made_.src = prep.src, made_.px = prep.size, made_.shrunk_of = in_.image_no;
    if (!prep.contours.isNull()) made_.lines = Layer{prep.contours, prep.key, in_.lines_no};
    update();
}

CanvasPlace MapCanvas::place() const {
    const CanvasLayout L = canvas_layout(geom(), w_, h_, axes_.aspect);
    CanvasPlace at;
    at.key = contour_key(geom(), w_, h_, axes_.aspect);
    at.src = L.src, at.px = L.px;
    at.over = ofull(L.t), at.ow = ow();
    at.view = view_;
    at.font = font();
    at.window = palette().color(QPalette::Window);
    return at;
}

namespace {
QImage canvas_picture(const ContourKey& key, QImage::Format format) {
    QImage pic(key.dev, format);
    pic.setDevicePixelRatio(key.dpr);
    const int dpm = int(std::lround(key.pt * 72 / 0.0254));
    pic.setDotsPerMeterX(dpm), pic.setDotsPerMeterY(dpm);
    return pic;
}

// a layer at (f, the place its whole picture has now): as it is where it was made for that, else moved and stretched there
void lay_at(QPainter& p, const QImage& pic, const ContourKey& made, const QRectF& f, bool exact) {
    if (pic.isNull()) return;
    if (exact) {
        p.drawImage(QPointF(0, 0), pic);
        return;
    }
    const QRectF& o = made.f;
    const double sx = f.width() / std::max(1e-9, o.width()), sy = f.height() / std::max(1e-9, o.height());
    const QPointF to(f.left() - o.left() * sx, f.top() - o.top() * sy);
    p.save();
    if (std::abs(sx - 1) * pic.width() < 0.1 && std::abs(sy - 1) * pic.height() < 0.1) {      // (a drag: whole pixels, no filter)
        p.drawImage(QPointF(std::round(to.x() * made.dpr) / made.dpr, std::round(to.y() * made.dpr) / made.dpr), pic);
    } else {
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.translate(to);
        p.scale(sx, sy);
        p.drawImage(QPointF(0, 0), pic);
    }
    p.restore();
}

// the void outlines white over a dark edge (dashed: the other radius), the centres a dot on their own layer and a ring
// elsewhere, the field's extrema amber (explore_canvas.py _draw_circles, _draw_marks, _draw_extrema). 'f': where the
// overlays' whole picture lies, 's' its pixels' size; what lies outside t wholly is left out
void paint_voids(QPainter& p, const VoidLayer& voids, const QRectF& t, const QRectF& f, double s) {
    auto at = [&](double x, double y) { return QPointF(f.left() + x * s, f.top() + y * s); };
    auto off = [&](const QPointF& c, double r) {
        return c.x() + r < t.left() || c.x() - r > t.right() || c.y() + r < t.top() || c.y() - r > t.bottom();
    };
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor edge(0, 0, 0, 170), amber = look::amber();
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
    for (const auto& o : voids.outlines) {
        if (off(at(o.x, o.y), std::max(o.rx, o.ry) * s + 4)) continue;
        const Qt::PenStyle st = o.dashed ? look::kScreenDash : Qt::SolidLine;
        p.save();
        clip(o.clip);
        ring(o, {QPen(o.dark ? QColor(255, 255, 255, 170) : edge, 1.4 + 1.2 * o.width, st), QPen(QColor(o.dark ? Qt::black : Qt::white), 1.2 * o.width, st)});
        p.restore();
    }
    for (const auto& m : voids.marks) {
        const QPointF c = at(m.x, m.y);
        if (off(c, 8)) continue;
        p.save();
        clip(m.clip);
        p.setPen(QPen(edge, 1.0));
        p.setBrush(m.own ? QBrush(Qt::white) : QBrush(Qt::NoBrush));
        p.drawEllipse(c, look::kCentrePx, look::kCentrePx);
        if (!m.own) {
            p.setPen(QPen(QColor(Qt::white), 1.4));
            p.drawEllipse(c, 2.4, 2.4);
        }
        p.restore();
    }
    p.setBrush(Qt::NoBrush);
    for (const auto& o : voids.regions)
        if (!off(at(o.x, o.y), std::max(o.rx, o.ry) * s + 4)) ring(o, {QPen(edge, 2.4, look::kScreenDots), QPen(amber, 1.2, look::kScreenDots)});
    for (const auto& m : voids.points) {
        const QPointF c = at(m.x, m.y);
        if (off(c, 8)) continue;
        const double r = look::kExtremumPx.of(m.own);
        for (const QPen& pen : {QPen(edge, m.own ? 3.0 : 2.4), QPen(amber, m.own ? 1.6 : 1.0)}) {
            p.setPen(pen);
            p.drawLine(QPointF(c.x() - r, c.y()), QPointF(c.x() + r, c.y()));
            p.drawLine(QPointF(c.x(), c.y() - r), QPointF(c.x(), c.y() + r));
        }
    }
    p.restore();
}

// a marker per kind in its colour over a dark edge, large and thick on the slice's own layer (explore_critical.draw_crit)
void paint_critical(QPainter& p, const CritLayer& crit, const QRectF& t, const QRectF& f, double s) {
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    const QColor dark(0, 0, 0, 170);
    for (const auto& c : crit.points) {
        const double cx = f.left() + c.x * s, cy = f.top() + c.y * s, r = look::kCriticalPx.of(c.own);
        if (cx + 8 < t.left() || cx - 8 > t.right() || cy + 8 < t.top() || cy - 8 > t.bottom()) continue;
        const char marker = look::kCritical[size_t(c.kind)].marker;
        for (const QPen& pen : {QPen(dark, c.own ? 3.2 : 2.4), QPen(look::critical(c.kind), c.own ? 1.8 : 1.0)}) {
            p.setPen(pen);
            if (marker == 'o') {
                p.drawEllipse(QPointF(cx, cy), r, r);
            } else if (marker == '+') {
                p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy));
                p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r));
            } else if (marker == 'x') {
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

// explore_canvas._draw_flow: each piece white (or its colour) over a dark edge at its own opacity (a path line fades
// in towards its later end, a streakline out towards its oldest matter), clipped to the map; arrowheads a fixed size
// on screen; a streakline's seed a dot. The lines that cross 'band' only; false: given up ('late')
bool paint_flow(QPainter& p, const FlowLayer& fl, const QRectF& t, const QRectF& f, const QRectF& band, const std::function<bool()>& late) {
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
        if (late()) {
            p.restore();
            return false;
        }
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
        p.setPen(QPen(QColor(0, 0, 0, int(std::lround(150 * g.alpha))), white ? 1.1 * fl.width + 1.3 : 1.8 * fl.width + 1.4, Qt::SolidLine,
                      Qt::RoundCap, Qt::BevelJoin));
        auto stroke = [&] {
            for (size_t i = 0; i < runs.size(); i++) {
                if (i % 256 == 255 && late()) return;
                p.drawPolyline(runs[i]);
            }
        };
        stroke();
        QColor c = g.colour;
        c.setAlpha(int(std::lround(255 * g.alpha)));
        p.setPen(QPen(c, (white ? 1.1 : 1.8) * fl.width, Qt::SolidLine, Qt::RoundCap, Qt::BevelJoin));
        stroke();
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
    p.restore();
    return true;
}

// the colour's key in the map's top-right corner: a ramp, its ends, what it is
void paint_flow_key(QPainter& p, const FlowLayer& fl, const QRectF& t) {
    if (fl.key_label.isEmpty()) return;
    p.save();
    p.setClipRect(t, Qt::IntersectClip);
    p.setRenderHint(QPainter::Antialiasing, true);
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
    p.restore();
}

// the lines and dots of set_marks ('f': where the picture that their fractions are of lies); false: given up ('late')
bool paint_over(QPainter& p, const MarkLayer& m, const QRectF& t, const QRectF& f, double pt, const std::function<bool()>& late) {
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    const QRectF keep = t.adjusted(-8, -8, 8, 8);
    auto at = [&](const QPointF& q) { return QPointF(f.left() + q.x() * f.width(), f.top() + q.y() * f.height()); };
    for (const bool edge : {true, false})
        for (const auto& l : m.lines) {
            if (edge && !l.edge) continue;
            QPen pen(edge ? QColor(0, 0, 0, 150) : l.colour, (l.width_pt + (edge ? 1.0 : 0.0)) * pt, Qt::SolidLine,
                     l.dashed ? Qt::FlatCap : Qt::RoundCap, Qt::RoundJoin);
            if (l.dashed) pen.setDashPattern(look::dashes(look::kDash, l.width_pt, l.width_pt + (edge ? 1.0 : 0.0)));
            p.setPen(pen);
            p.setBrush(Qt::NoBrush);
            QPolygonF run;
            const auto stroke = [&] {
                if (run.size() > 1 && run.boundingRect().adjusted(-1, -1, 1, 1).intersects(keep)) p.drawPolyline(run);
                run.clear();
            };
            for (size_t k = 0; k < l.segs.size(); k++) {
                if (k % 1024 == 1023 && late()) {
                    p.restore();
                    return false;
                }
                const QLineF& s = l.segs[k];
                const QPointF a = at(s.p1()), b = at(s.p2());
                if (run.isEmpty() || run.back() != a) stroke(), run << a;
                run << b;
            }
            stroke();
        }
    for (const auto& d : m.dots)
        for (const QPointF& q : d.at) {
            const QPointF c = at(q);
            if (!keep.contains(c)) continue;
            const double r = 0.5 * d.size_pt * pt;
            if (d.shape == 'o') {
                p.setPen(QPen(Qt::white, 0.9 * pt));
                p.setBrush(d.colour);
                p.drawEllipse(c, r, r);
                continue;
            }
            p.setBrush(Qt::NoBrush);
            for (const QPen& pen : {QPen(QColor(0, 0, 0, 170), 2.4 * pt, Qt::SolidLine, Qt::RoundCap), QPen(d.colour, 1.3 * pt, Qt::SolidLine, Qt::RoundCap)}) {
                p.setPen(pen);
                p.drawLine(c - QPointF(r, r), c + QPointF(r, r));
                p.drawLine(c - QPointF(r, -r), c + QPointF(r, -r));
            }
        }
    p.restore();
    return true;
}

// the numbers on the contour lines
void paint_labels(QPainter& p, const std::vector<ContourLabel>& labels, const QRectF& t, const QTransform& tr) {
    QFont font = p.font();
    font.setPointSizeF(std::max(7.0, font.pointSizeF() - 2));
    p.setFont(font);
    const QFontMetricsF fm(font);
    p.setRenderHint(QPainter::Antialiasing, true);
    std::vector<QPolygonF> taken;       // (choice 25: a label that would overlap one drawn already is left out)
    for (const auto& l : labels) {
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
}  // namespace

namespace {
// where lines of the part 'of' of the plane lie on a frame 'to' that spans the part 'in'
QRectF flow_place(const std::array<double, 4>& of, const std::array<double, 4>& in, const QRectF& to) {
    if (of == in || !(in[2] > in[0] && in[3] > in[1])) return to;
    const double kx = to.width() / (in[2] - in[0]), ky = to.height() / (in[3] - in[1]);
    return QRectF(to.left() + (of[0] - in[0]) * kx, to.top() + (of[1] - in[1]) * ky, (of[2] - of[0]) * kx, (of[3] - of[1]) * ky);
}
}  // namespace

bool MapCanvas::fits(Kind k, const Layers& L, const Contents& in, const CanvasPlace& at) {
    auto as_is = [&](const Layer& l, uint64_t no, const QRectF& f) {
        ContourKey key = at.key;
        key.f = f;
        return l.of == no && !l.pic.isNull() && l.key == key;
    };
    switch (k) {
    case kShrunk: return L.shrunk_of == in.image_no && !L.shrunk.isNull() && L.src == at.src && L.px == at.px;
    case kLines: return as_is(L.lines, in.lines_no, at.key.f);
    case kArrows: return as_is(L.arrows, in.arrows_no, at.key.f);
    case kFlow:
        return in.flow && as_is(L.flow, in.flow_no, flow_place(in.flow->part, in.flow_in, in.flow_own ? at.key.f : at.over));
    case kOver: return as_is(L.over, in.over_no, at.key.f) && L.over_at == at.over;
    case kMarks: return as_is(L.marks, in.marks_no, at.over);
    case kWhole: return L.whole_of == in.no && !L.whole.isNull() && L.whole_at == at;
    default: return true;
    }
}

void MapCanvas::copy(Kind k, const Layers& from, Layers& to) {
    switch (k) {
    case kShrunk: to.shrunk = from.shrunk, to.src = from.src, to.px = from.px, to.shrunk_of = from.shrunk_of; break;
    case kLines: to.lines = from.lines; break;
    case kArrows: to.arrows = from.arrows; break;
    case kFlow: to.flow = from.flow, to.flow_lines = from.flow_lines, to.flow_part = from.flow_part; break;
    case kOver: to.over = from.over, to.over_at = from.over_at, to.over_on = from.over_on; break;
    case kMarks: to.marks = from.marks; break;
    case kWhole: to.whole = from.whole, to.whole_at = from.whole_at, to.whole_of = from.whole_of; break;
    default: break;
    }
}

bool MapCanvas::many_marks(const CanvasPlace& at) const {
    static const bool here = std::getenv("LAMINA_NO_STROKE_THREAD") != nullptr;
    // (a fraction of a pixel: a layer would be drawn between the screen's pixels)
    if (here || at.key.dpr != std::floor(at.key.dpr)) return false;
    size_t all = in_.crit ? in_.crit->points.size() : 0;
    if (in_.voids) all += in_.voids->outlines.size() + in_.voids->marks.size() + in_.voids->regions.size() + in_.voids->points.size();
    if (all == 0) return false;
    const double s = at.over.width() / at.ow;
    const QRectF t = at.key.t.translated(-at.over.topLeft());
    double ms = 0;
    auto count = [&](double x, double y, double r, double takes) {
        if ((x + r) * s >= t.left() && (x - r) * s <= t.right() && (y + r) * s >= t.top() && (y - r) * s <= t.bottom()) ms += takes;
    };
    if (in_.voids) {
        for (const auto* of : {&in_.voids->outlines, &in_.voids->regions})
            for (const auto& o : *of) {
                const double r = std::max(o.rx, o.ry);
                count(o.x, o.y, r, kMarkMs + kRingMs * r * s * at.key.dpr * (o.dashed || of == &in_.voids->regions ? 2 : 1));
            }
        for (const auto* of : {&in_.voids->marks, &in_.voids->points})
            for (const auto& m : *of) count(m.x, m.y, 0, kMarkMs);
    }
    if (in_.crit)
        for (const auto& c : in_.crit->points) count(c.x, c.y, 0, kMarkMs);
    return ms > kMarksNow;
}

MapCanvas::Kinds MapCanvas::missing(const CanvasPlace& at) const {
    Kinds need{};
    if (w_ <= 0) return need;
    need[kShrunk] = true;
    need[kLines] = !in_.lines->empty();
    need[kArrows] = in_.any_arrows();
    need[kFlow] = in_.flow != nullptr;
    need[kOver] = !in_.over->empty();
    need[kMarks] = need[kWhole] = many_marks(at);
    for (int k = 0; k < kKinds; k++) need[size_t(k)] = need[size_t(k)] && !fits(Kind(k), made_, in_, at);
    return need;
}

void MapCanvas::make(Kind k, Contents& in, const CanvasPlace& at, Layers& out, const std::function<bool()>& late) {
    const ContourKey& key = at.key;
    switch (k) {
    case kShrunk:          // shrunk by area where it is larger than the screen's part (no moire), else the cells as they are
        out.shrunk = shrink_shown(in.rgb->data(), in.w, in.h, at.src, at.px);
        if (out.shrunk.isNull()) out.shrunk = QImage(in.rgb->data(), in.w, in.h, 3 * in.w, QImage::Format_RGB888).copy(at.src);
        out.src = at.src, out.px = at.px, out.shrunk_of = in.image_no;
        break;
    case kLines: out.lines = Layer{stroke_contours(*in.lines, key), key, in.lines_no}; break;
    case kArrows:
        if (in.vectors && in.vectors_view != at.view) {
            in.arrows = std::make_shared<const ArrowLayer>(in.vectors(at.view));
            in.vectors_view = at.view;
        }
        out.arrows = Layer{in.panel_arrows ? stroke_arrows(*in.panel_arrows, key) : stroke_arrows(*in.arrows, key), key, in.arrows_no};
        break;
    case kFlow: {
        ContourKey own = key;
        own.f = flow_place(in.flow->part, in.flow_in, in.flow_own ? key.f : at.over);
        const double width = key.dev.width() / key.dpr;
        // in horizontal bands side by side (each its own picture and painter, the lines that cross it only): the
        // stroking is most of the time, and it is split between the cores
        const int bands = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 8u));
        const int band_px = (key.dev.height() + bands - 1) / bands;
        const FlowLayer& flow = *in.flow;
        std::vector<QImage> part(static_cast<size_t>(bands));
        std::atomic<bool> all{true};
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < bands; b++) {
            const int y0 = b * band_px, h = std::min(band_px, key.dev.height() - y0);
            if (h <= 0 || !all) continue;
            QImage img(key.dev.width(), h, QImage::Format_ARGB32_Premultiplied);
            img.setDevicePixelRatio(key.dpr);
            img.fill(Qt::transparent);
            QPainter q(&img);
            const QRectF band(0, y0 / key.dpr, width, h / key.dpr);
            q.translate(0, -y0 / key.dpr);
            q.setClipRect(key.t.intersected(band));
            if (!paint_flow(q, flow, key.t, own.f, band, late)) all = false;
            q.end();
            part[size_t(b)] = std::move(img);
        }
        if (!all) return;
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        {
            QPainter q(&pic);
            q.setCompositionMode(QPainter::CompositionMode_Source);
            for (int b = 0; b < bands; b++)
                if (!part[size_t(b)].isNull()) q.drawImage(QPointF(0, b * band_px / key.dpr), part[size_t(b)]);
        }
        out.flow_lines = Layer{pic, own, in.flow_no};
        out.flow_part = flow.part;
        if (!flow.key_label.isEmpty()) {
            QPainter q(&pic);
            q.setFont(at.font);
            paint_flow_key(q, flow, key.t);
        }
        out.flow = Layer{std::move(pic), own, in.flow_no};
        break;
    }
    case kOver: {
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        const bool all = std::all_of(in.over->begin(), in.over->end(), [&](const MarkLayer& m) {
            return paint_over(q, m, key.t, m.own ? key.f : at.over, key.pt, late);
        });
        q.end();
        if (all) out.over = Layer{pic, key, in.over_no}, out.over_at = at.over, out.over_on = in.image_no;
        break;
    }
    case kMarks: {
        ContourKey own = key;
        own.f = at.over;
        QImage pic = clear_layer(key.dev);
        pic.setDevicePixelRatio(key.dpr);
        QPainter q(&pic);
        q.setClipRect(key.t);
        const double s = at.over.width() / at.ow;
        if (in.voids) paint_voids(q, *in.voids, key.t, at.over, s);
        if (in.crit) paint_critical(q, *in.crit, key.t, at.over, s);
        q.end();
        out.marks = Layer{pic, own, in.marks_no};
        break;
    }
    case kWhole: {
        QImage pic = canvas_picture(key, QImage::Format_RGB32);
        pic.fill(at.window);
        QPainter q(&pic);
        q.setFont(at.font);
        lay(q, in, at, out, true);
        q.end();
        out.whole = pic, out.whole_at = at, out.whole_of = in.no;
        break;
    }
    default: break;
    }
}

void MapCanvas::take(Kind k, const Contents& in, const CanvasPlace& at, const Layers& made) {
    const bool same = k == kShrunk  ? in.image_no == in_.image_no
                      : k == kLines ? in.lines_no == in_.lines_no
                      : k == kArrows ? in.arrows_no == in_.arrows_no
                      : k == kFlow   ? in.flow_no == in_.flow_no
                      : k == kOver   ? in.over_no == in_.over_no ||
                                           (in.over_no > made_.over.of && in.image_no == in_.image_no && !in_.over->empty())
                      : k == kMarks  ? in.marks_no == in_.marks_no
                                     : in.no == in_.no;
    const CanvasPlace now = place();
    if (!same || fits(k, made_, in_, now) || (k == kWhole && !(at == now))) return;
    copy(k, made, made_);
    if (k == kArrows && in_.vectors && in.vectors_view == view_) in_.arrows = in.arrows, in_.vectors_view = view_;
    update();
}

// the picture and its layers in their order, each as it is where it was made for this place, else moved and stretched
// there; 'marks': the voids and critical points painted one by one, else as their layer
void MapCanvas::lay(QPainter& p, const Contents& in, const CanvasPlace& at, const Layers& L, bool marks,
                    const std::function<void(const char*)>& lap) {
    const QRectF &t = at.key.t, &f = at.key.f;
    auto done = [&](const char* what) {
        if (lap) lap(what);
    };
    if (fits(kShrunk, L, in, at)) {
        // shrunk by area already, or cells enlarged: drawn without filtering (a cell is a square of one colour)
        p.setRenderHint(QPainter::SmoothPixmapTransform, L.shrunk.width() < at.src.width());
        p.drawImage(t, L.shrunk);
        p.setClipRect(t);
    } else {
        // (its cells where the last shrunk one does not reach)
        const double sx = f.width() / in.w, sy = f.height() / in.h;
        const bool last = L.shrunk_of == in.image_no && !L.shrunk.isNull();
        const QRectF had = last ? QRectF(f.left() + L.src.left() * sx, f.top() + L.src.top() * sy, L.src.width() * sx, L.src.height() * sy)
                                : QRectF();
        const QRect whole = had.toAlignedRect().adjusted(1, 1, -1, -1);
        p.setClipRect(t);
        p.save();
        if (last) p.setClipRegion(QRegion(t.toAlignedRect()) - QRegion(whole), Qt::IntersectClip);
        p.setRenderHint(QPainter::SmoothPixmapTransform, false);
        p.drawImage(t, QImage(in.rgb->data(), in.w, in.h, 3 * in.w, QImage::Format_RGB888), at.src);
        p.restore();
        if (last) {
            p.setRenderHint(QPainter::SmoothPixmapTransform, true);
            p.drawImage(had, L.shrunk);
        }
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
    }
    done("image");
    // stroked opaque on a layer, laid over the map at contours.ALPHA (a translucent pen would darken every joint)
    if (!in.lines->empty() && L.lines.of == in.lines_no) {
        p.save();
        p.setOpacity(kContourAlpha);
        lay_at(p, L.lines.pic, L.lines.key, f, fits(kLines, L, in, at));
        p.restore();
    }
    if (!in.labels->empty()) {
        QTransform tr;
        tr.translate(f.left(), f.top());
        tr.scale(f.width() / in.w, f.height() / in.h);
        paint_labels(p, *in.labels, t, tr);
    }
    paint_after(p, in, at);
    done("contours");
    if (in.any_arrows() && L.arrows.of == in.arrows_no) lay_at(p, L.arrows.pic, L.arrows.key, f, fits(kArrows, L, in, at));
    done("arrows");
    if (in.flow) {
        if (fits(kFlow, L, in, at)) {
            p.drawImage(QPointF(0, 0), L.flow.pic);
        } else if (!L.flow_lines.pic.isNull()) {
            // the lines before these stay until these are stroked: where they lie in the part shown now
            lay_at(p, L.flow_lines.pic, L.flow_lines.key, flow_place(L.flow_part, in.flow_in, in.flow_own ? f : at.over), false);
            paint_flow_key(p, *in.flow, t);
        }
    }
    done("flow");
    if (L.over.of == in.over_no || (L.over_on == in.image_no && !in.over->empty())) lay_at(p, L.over.pic, L.over.key, f, fits(kOver, L, in, at));
    done("over");
    if (marks) {
        const double s = at.over.width() / at.ow;
        if (in.voids) paint_voids(p, *in.voids, t, at.over, s);
        done("voids");
        if (in.crit) paint_critical(p, *in.crit, t, at.over, s);
        done("critical");
    } else if (L.marks.of == in.marks_no) {
        lay_at(p, L.marks.pic, L.marks.key, at.over, fits(kMarks, L, in, at));
        done("marks");
    }
}

// the painter as lay() leaves it to what is drawn over the layers
void MapCanvas::paint_after(QPainter& p, const Contents& in, const CanvasPlace& at) {
    p.setFont(at.font);
    if (!in.labels->empty() || in.any_arrows()) p.setRenderHint(QPainter::Antialiasing, true);
}

void MapCanvas::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), palette().window());
    if (w_ <= 0) {
        p.setPen(palette().color(QPalette::PlaceholderText));
        p.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap, message_);
        return;
    }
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
    const CanvasPlace at = place();
    const QRectF t = at.key.t;
    Kinds need = missing(at);
    const Kinds now = quick(at);
    for (int k = 0; k < kKinds; k++)
        if (need[size_t(k)] && now[size_t(k)]) {
            make(Kind(k), in_, at, made_, [] { return false; });
            need[size_t(k)] = false;
        }
    if (any(need)) ask(at, need);
    if (made_.over.of == in_.over_no) made_.over_on = in_.image_no;
    lap("made");
    p.save();
    const bool many = many_marks(at);
    if (many && !need[kWhole]) {
        p.setRenderHint(QPainter::SmoothPixmapTransform, made_.shrunk.width() < at.src.width());
        p.drawImage(QPointF(0, 0), made_.whole);
        p.setClipRect(t);
        paint_after(p, in_, at);
        lap("whole");
    } else {
        lay(p, in_, at, made_, !many, lap);
    }
    if (on_target) on_target(t);
    draw_arrow_key(p, t);                         // (over the flow lines and the voids)
    draw_mark_key(p, t);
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

// the layers that a paint makes itself, some ms each; the others are the thread's
MapCanvas::Kinds MapCanvas::quick(const CanvasPlace& at) const {
    Kinds now{};
    static const bool here = std::getenv("LAMINA_NO_STROKE_THREAD") != nullptr;
    if (here) now.fill(true);
    if (here) return now;
    // (a picture just set is shrunk here, unless its maker did it already: no other of it is there to show)
    const bool shrinks = at.src.width() > at.px.width() || at.src.height() > at.px.height();
    now[kShrunk] = !shrinks || made_.shrunk_of != in_.image_no || double(at.src.width()) * at.src.height() <= kShrinkNow;
    now[kLines] = in_.line_points <= kLinePointsNow;
    now[kArrows] = !in_.panel_arrows && in_.arrows && in_.arrows->x.size() <= kArrowsNow && (!in_.vectors || in_.vectors_view == at.view);
    now[kFlow] = in_.flow_pieces <= kFlowPiecesNow;
    now[kOver] = in_.over_pieces <= kOverNow;
    return now;
}

bool MapCanvas::any(const Kinds& of) { return std::any_of(of.begin(), of.end(), [](bool b) { return b; }); }

void MapCanvas::ask(const CanvasPlace& at, const Kinds& need) {
    if (!maker_) maker_ = std::make_unique<Maker>(this);
    maker_->ask(in_, at, made_, need);
}

bool MapCanvas::strokes_coming() {
    if (w_ <= 0) return false;
    const CanvasPlace at = place();
    const Kinds need = missing(at), now = quick(at);
    Kinds wait = need;
    for (size_t k = 0; k < kKinds; k++) wait[k] = need[k] && !now[k];
    if (!need[kWhole]) wait[kMarks] = false;                 // (all is on the screen)
    if (!any(wait)) return false;
    ask(at, need);                                           // (a paint to come may not have yet)
    return true;
}

void MapCanvas::finish_strokes() {
    if (w_ <= 0) return;
    const CanvasPlace at = place();
    Kinds need = missing(at);
    need[kMarks] = false;                                    // (only for a view that moves)
    for (int k = 0; k < kKinds; k++)
        if (need[size_t(k)]) make(Kind(k), in_, at, made_, [] { return false; });
    if (any(need)) update();
}

namespace {
template <class T>
bool same_content(const std::shared_ptr<const T>& a, const std::optional<T>& b) {
    return b ? a && *a == *b : !a;
}
}  // namespace

void MapCanvas::set_voids(std::optional<VoidLayer> voids) {
    if (same_content(in_.voids, voids)) return;
    in_.voids = voids ? std::make_shared<const VoidLayer>(std::move(*voids)) : nullptr;
    changed_content(in_.marks_no);
    update();
}

void MapCanvas::set_critical(std::optional<CritLayer> crit) {
    if (same_content(in_.crit, crit)) return;
    in_.crit = crit ? std::make_shared<const CritLayer>(std::move(*crit)) : nullptr;
    changed_content(in_.marks_no);
    update();
}

void MapCanvas::set_flow(std::shared_ptr<const FlowLayer> flow, bool own, const std::array<double, 4>& part) {
    // the same lines again (the slice moved: the last lines stay on screen while their own are made): the picture
    // already stroked is kept (65,536 particle paths take seconds to stroke)
    if (flow == in_.flow && own == in_.flow_own && part == in_.flow_in) return;
    if (!flow || own != in_.flow_own) made_.flow = made_.flow_lines = Layer{};
    in_.flow = std::move(flow);
    in_.flow_own = own, in_.flow_in = part;
    flow_there_.reset();
    in_.flow_pieces = 0;
    if (in_.flow)
        for (const auto& g : in_.flow->groups) in_.flow_pieces += g.segs.size();
    changed_content(in_.flow_no);
    update();
}

std::shared_ptr<const FlowLayer> MapCanvas::flow_layer() const {
    if (!in_.flow || in_.flow->part == in_.flow_in) return in_.flow;
    if (!flow_there_) {
        const QRectF f = flow_place(in_.flow->part, in_.flow_in, QRectF(0, 0, 1, 1));
        auto at = [&](const QPointF& p) { return QPointF(f.left() + p.x() * f.width(), f.top() + p.y() * f.height()); };
        auto moved = std::make_shared<FlowLayer>(*in_.flow);
        for (auto& g : moved->groups)
            for (QLineF& q : g.segs) q = QLineF(at(q.p1()), at(q.p2()));
        for (auto& [x, y, dx, dy, length] : moved->heads) {
            const QPointF p = at({x, y});
            x = p.x(), y = p.y(), dx *= f.width(), dy *= f.height(), length *= f.width();
        }
        for (QPointF& d : moved->dots) d = at(d);
        moved->part = in_.flow_in;
        flow_there_ = std::move(moved);
    }
    return flow_there_;
}

void MapCanvas::set_marks(std::vector<MarkLayer> marks) {
    if (marks == *in_.over) return;
    in_.over_pieces = 0;
    for (const MarkLayer& m : marks) {
        for (const auto& l : m.lines) in_.over_pieces += l.segs.size();
        for (const auto& d : m.dots) in_.over_pieces += d.at.size();
    }
    if (marks.empty()) made_.over = Layer{};
    in_.over = std::make_shared<const std::vector<MarkLayer>>(std::move(marks));
    changed_content(in_.over_no);
    update();
}

// what the marks' colours are, in the picture's top-right corner, under the flow lines' key
void MapCanvas::draw_mark_key(QPainter& p, const QRectF& t) {
    std::vector<MarkLayer::Key> key;
    for (const auto& m : *in_.over) key.insert(key.end(), m.key.begin(), m.key.end());
    if (key.empty()) return;
    const QFontMetricsF fm(p.font());
    const double pt = logicalDpiY() / 72.0, line = fm.height() + 2;
    double w = 0, half = 8;                       // (a line's half length; one to scale has its own)
    for (const auto& k : key) w = std::max(w, fm.horizontalAdvance(k.text)), half = std::max(half, 0.5 * k.length * full(t).width());
    w += 2 * (half - 8);
    const double top = t.top() + 6 + (in_.flow && !in_.flow->key_label.isEmpty() ? 2 * fm.height() + 22 : 0);
    const QRectF box(t.right() - w - 42, top, w + 36, line * double(key.size()) + 8);
    if (box.left() < t.left() || box.bottom() > t.bottom()) return;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(box, 4, 4);
    for (size_t j = 0; j < key.size(); j++) {
        const double y = box.top() + 4 + line * (double(j) + 0.5);
        const QPointF c(box.left() + 7 + half, y);
        const double r = 2.5 * pt, h = key[j].length > 0 ? 0.5 * key[j].length * full(t).width() : 8;
        if (key[j].shape == 'o') {
            p.setPen(QPen(Qt::white, 0.9 * pt));
            p.setBrush(key[j].colour);
            p.drawEllipse(c, r, r);
        } else {
            p.setPen(QPen(key[j].colour, 1.8 * pt, Qt::SolidLine, Qt::RoundCap));
            p.setBrush(Qt::NoBrush);
            p.drawLine(c - QPointF(h, 0), c + QPointF(h, 0));
        }
        p.setPen(Qt::white);
        p.drawText(QRectF(box.left() + 14 + 2 * half, y - 0.5 * line, w + 4, line), Qt::AlignLeft | Qt::AlignVCenter, key[j].text);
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
    finish_strokes();
    no_mark_ = true;
    const QImage img = grab().toImage();
    no_mark_ = false;
    return img;
}

// the chosen void's outlines once more, thicker, and its number: in the middle, above or below a small outline, and always
// in view
void MapCanvas::draw_void_mark(QPainter& p, const QRectF& t) {
    if (!void_mark_ || !in_.voids || no_mark_) return;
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
    // (dark where the others are, and still the thickest)
    const bool dark = std::any_of(in_.voids->outlines.begin(), in_.voids->outlines.end(), [](const auto& o) { return o.dark; });
    const QColor edge = dark ? QColor(255, 255, 255, 210) : QColor(0, 0, 0, 190), ink = dark ? Qt::black : Qt::white;
    const double thick = dark ? 4.6 : 3.4;
    auto number = [&](QPointF c) {
        const double dx = tw / 2 + 5, dy = th / 2 + 5;
        c.setX(std::clamp(c.x(), t.left() + dx, std::max(t.left() + dx, t.right() - dx)));
        c.setY(std::clamp(c.y(), t.top() + dy, std::max(t.top() + dy, t.bottom() - dy)));
        QPainterPath path;
        path.addText(c.x() - tw / 2, c.y() + th / 2, font, void_mark_->text);
        p.strokePath(path, QPen(edge, 3.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.fillPath(path, ink);
    };
    const bool solid = std::any_of(void_mark_->outlines.begin(), void_mark_->outlines.end(), [](const auto& o) { return !o.dashed; });
    for (const auto& o : void_mark_->outlines) {
        const Qt::PenStyle st = o.dashed ? look::kScreenDash : Qt::SolidLine;
        const QPointF c = at(o.x, o.y);
        p.save();
        p.translate(c);
        p.rotate(o.angle);
        p.setBrush(Qt::NoBrush);
        for (const QPen& pen : {QPen(edge, o.dashed ? 3.6 : thick + 2, st), QPen(ink, o.dashed ? 2.0 : thick, st)}) {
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

constexpr double kSmallLabel = 0.85;       // of the font: a panel's bar's numbers, and its label where the tile is narrow

// explore_canvas: a panel's label, white on a dark box at its tile's corner (several lines: what differs), no wider than
// the tile: in smaller letters, then a long line broken once at a space, and what is still too long cut
void MapCanvas::draw_panel_labels(QPainter& p, const QRectF& t) {
    if (panel_labels_.empty()) return;
    const QRectF f = full(t);
    const double s = f.width() / w_;
    p.save();
    const QFont usual = p.font();
    for (const auto& l : panel_labels_) {
        const QRectF tile(f.left() + l.x * s, f.top() + l.y * s, l.w * s, l.h * s);
        QStringList lines = l.text.split('\n');
        const double room = std::max(0.0, tile.width() - 22);
        double w = 0;
        for (const auto& ln : lines) w = std::max(w, QFontMetricsF(usual).horizontalAdvance(ln));
        QFont font = usual;
        if (l.w > 0 && w > room && font.pointSizeF() > 0) font.setPointSizeF(std::max(kSmallLabel, 0.99 * room / w) * font.pointSizeF());
        p.setFont(font);
        const QFontMetricsF fm(font);
        if (l.w > 0) {
            QStringList broken;
            for (const auto& ln : lines) {
                qsizetype at = -1;
                if (fm.horizontalAdvance(ln) > room)
                    for (qsizetype k = ln.indexOf(' '); k > 0 && fm.horizontalAdvance(ln.left(k)) <= room; k = ln.indexOf(' ', k + 1)) at = k;
                if (at > 0) broken << ln.left(at);
                broken << ln.mid(at + 1);
            }
            if (fm.height() * broken.size() < 0.4 * tile.height()) lines = broken;
            for (auto& ln : lines) ln = fm.elidedText(ln, Qt::ElideRight, room);
        }
        w = 0;
        for (const auto& ln : lines) w = std::max(w, fm.horizontalAdvance(ln));
        const QRectF box(tile.left() + 6, tile.top() + 6, w + 10, fm.height() * lines.size() + 6);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(0, 0, 0, 165));
        p.drawRoundedRect(box, 3, 3);
        p.setPen(Qt::white);
        p.drawText(box.adjusted(5, 3, -5, -3), Qt::AlignLeft | Qt::AlignTop, lines.join('\n'));
        p.setFont(usual);
        if (!l.cmap.empty()) draw_panel_bar(p, l, tile, box.bottom());
    }
    p.restore();
}

std::vector<std::pair<double, std::string>> PanelLabel::ticks() const {
    std::vector<std::pair<double, std::string>> t;
    if (const ex::NamedColours* named = ex::named_colours(cmap)) {
        for (size_t k = 0; k < named->names.size(); k++)
            if (double(k) >= lo && double(k) <= hi) t.emplace_back(double(k), named->names[k]);
        return t;
    }
    t = ex::band_ticks(cmap, lo, hi, log);
    return t.empty() ? ex::colorbar_ticks(lo, hi, log, 3) : t;
}

// a panel's own colour bar with its numbers, on a dark box as its label is ('under': the label's lower edge; none in a
// tile without the room)
void MapCanvas::draw_panel_bar(QPainter& p, const PanelLabel& l, const QRectF& tile, double under) const {
    p.save();
    QFont small = p.font();
    if (small.pointSizeF() > 0) small.setPointSizeF(kSmallLabel * small.pointSizeF());
    p.setFont(small);
    const QFontMetricsF fm(small);
    const auto ticks = l.ticks();
    const auto* named = ex::named_colours(l.cmap);
    double names = 0;
    if (named) {
        for (const auto& [_, name] : ticks) names = std::max(names, fm.horizontalAdvance(QString::fromStdString(name)) + 8);
        names *= double(ticks.size());
    }
    // (a flat colour for each count of streams: each its number)
    const bool bands = !ex::band_ticks(l.cmap, l.lo, l.hi, l.log).empty();
    double least = names;
    if (bands) least = double(ticks.size()) * (0.5 * (fm.horizontalAdvance("9") + fm.horizontalAdvance(QString::fromStdString(ticks.back().second))) + 7);
    const double room = tile.width() - 12 - 16, bw = std::min(room, std::max(least, std::clamp(0.45 * tile.width(), 90.0, 180.0)));
    if (names > room) {                      // the names do not fit side by side: one under the other
        const double line = fm.height() + 1, wide = names / double(ticks.size()) - 8, tall = line * double(ticks.size()) + 6;
        const QRectF box(tile.left() + 6, tile.bottom() - 6 - tall, std::min(wide + 34, tile.width() - 12), tall);
        if (box.top() >= under + 4) {
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(0, 0, 0, 165));
            p.drawRoundedRect(box, 3, 3);
            for (size_t k = 0; k < ticks.size(); k++) {
                const auto& c = named->rgb[size_t(ticks[k].first)];
                const double top = box.top() + 3 + line * double(k);
                p.setPen(Qt::white);
                p.setBrush(QColor(c[0], c[1], c[2]));
                p.drawRect(QRectF(box.left() + 7, top + 0.5 * line - 4.5, 12, 9));
                p.drawText(QPointF(box.left() + 26, top + fm.ascent()), fm.elidedText(QString::fromStdString(ticks[k].second), Qt::ElideMiddle, box.width() - 32));
            }
        }
        p.restore();
        return;
    }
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
    p.setRenderHint(QPainter::SmoothPixmapTransform, names == 0 && !bands);
    p.drawImage(bar, strip);
    p.setPen(Qt::white);
    p.setBrush(Qt::NoBrush);
    p.drawRect(bar);
    if (say) p.drawText(QPointF(bar.right() + 6, bar.center().y() + 0.5 * fm.ascent() - 1), l.unit);
    double last_right = -1e9;
    size_t left_over = ticks.size();
    for (const auto& [v, text] : ticks) {
        if (!(l.hi > l.lo)) break;
        const double x = bar.left() + (v - l.lo) / (l.hi - l.lo) * bar.width();
        p.drawLine(QPointF(x, bar.bottom()), QPointF(x, bar.bottom() + 3));
        if (left_over--; bands && least > bw && left_over % 2) continue;       // (no room for all: every other one, the last among them)
        const QString t = QString::fromStdString(text);
        const double tw = fm.horizontalAdvance(t), left = std::clamp(x - tw / 2, box.left() + 3, box.right() - 3 - tw);
        if (left < last_right + 6) continue;
        p.drawText(QPointF(left, bar.bottom() + 4 + fm.ascent()), t);
        last_right = left + tw;
    }
    p.restore();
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

// the arrows' key: a round speed's arrow and its value, in the lower-right corner
void MapCanvas::draw_arrow_key(QPainter& p, const QRectF& t) {
    if (!in_.arrows || in_.arrows->x.empty()) return;
    const ArrowLayer& a = *in_.arrows;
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
        if (!x_axis_) continue;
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
    if (x_axis_)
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
        const bool on_white = axes_.light || (in_.arrows && in_.arrows->painted);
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

void MapCanvas::set_view(std::array<double, 4> v) {
    const double w = std::clamp(v[2] - v[0], w_ > 0 ? std::min(1.0, double(kMinViewPx) / std::max(w_, full_side_)) : 0.01, 1.0);
    const double h = std::clamp(v[3] - v[1], h_ > 0 ? std::min(1.0, double(kMinViewPx) / std::max(h_, full_side_)) : 0.01, 1.0);
    // (a narrower one is shown in the middle)
    const double x0 = std::clamp(v[0] - (w - (v[2] - v[0])) / 2, 0.0, 1.0 - w);
    const double y0 = std::clamp(v[1] - (h - (v[3] - v[1])) / 2, 0.0, 1.0 - h);
    view_ = {x0, y0, x0 + w, y0 + h};
    if (std::min(w, h) > 1.0 - 1e-6) view_ = {0, 0, 1, 1};     // (zoomed in and out again: all but 1)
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

void MapCanvas::show_x_axis(bool on) {
    if (on == x_axis_) return;
    x_axis_ = on;
    update();
}

void MapCanvas::set_line(std::optional<double> y) {
    line_ = y;
    if (y) return;
    line_held_ = line_moved_ = false;
    if (std::exchange(line_cursor_, false)) unsetCursor();
}

bool MapCanvas::line_near(const QPointF& pos) const {
    if (!line_ || w_ <= 0) return false;
    const QRectF t = target(), f = full(t);
    return t.contains(pos) && std::fabs(f.top() + *line_ * f.height() - pos.y()) <= 5;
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
    line_held_ = on_line && line_near(e->position()), line_moved_ = false;
    if (line_held_) return;
    if (on_rect && w_ > 0 && target().contains(e->position())) band_from_ = e->position();
}

void MapCanvas::mouseMoveEvent(QMouseEvent* e) {
    if (line_held_ && drag_from_ && (e->buttons() & Qt::LeftButton)) {
        const QRectF t = target(), f = full(t);
        const double y = std::clamp(e->position().y(), t.top(), t.bottom());
        if (!line_moved_ && std::fabs(y - drag_from_->y()) < 2) return;
        line_moved_ = true;
        on_line((y - f.top()) / f.height(), false);
        return;
    }
    if (const bool on = on_line && !e->buttons() && line_near(e->position()); on != line_cursor_) {
        line_cursor_ = on;
        if (on) setCursor(Qt::SizeVerCursor);
        else unsetCursor();
    }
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
    if (std::exchange(line_held_, false) && std::exchange(line_moved_, false)) {
        drag_from_.reset();
        if (line_) on_line(*line_, true);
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
    bands_ = ex::band_ticks(cmap, lo, hi, log);
    light_.reset();
    lo_ = lo, hi_ = hi;
    label_ = label;
    log_ = log;
    nodata_ = nodata_cells;
    marks_ = std::move(level_marks);
    ticks_.clear();
    shown_ = true;
    update();
}

void ColorBar::set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log,
                   std::vector<std::pair<double, std::string>> ticks) {
    set("", lo, hi, label, log, 0);
    lut_ = lut, ticks_ = std::move(ticks);
}

void ColorBar::set_light(double lo, double hi, double floor, bool full) {
    light_ = {lo, hi, floor};
    if (full) lut_ = ex::full_bright(lut_);
    update();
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
    const double light_w = light_ ? std::clamp(0.2 * (r - l), 70.0, 160.0) : 0;
    const QRectF bar(l, 4, std::max(40.0, r - l - key_w - (light_ ? light_w + 30 : 0)), 14);
    QImage strip(256, 1, QImage::Format_RGB888);
    for (int i = 0; i < 256; i++) strip.setPixelColor(i, 0, QColor(lut_[size_t(3 * i)], lut_[size_t(3 * i + 1)], lut_[size_t(3 * i + 2)]));
    p.setRenderHint(QPainter::SmoothPixmapTransform, names_.empty() && bands_.empty());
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
    const auto ticks_at = [&](const QRectF& b, double lo, double hi, const std::vector<std::pair<double, std::string>>& ticks) {
        double last_right = -1e9;
        if (!(hi > lo)) return;
        for (const auto& [v, text] : ticks) {
            const double x = b.left() + (v - lo) / (hi - lo) * b.width();
            p.drawLine(QPointF(x, b.bottom()), QPointF(x, b.bottom() + 4));
            const QString t = QString::fromStdString(text);
            const double tw = fm.horizontalAdvance(t);
            const double left = std::clamp(x - tw / 2, 0.0, std::max(0.0, width() - tw));        // (a label at the bar's end: whole)
            if (left > last_right + 6) {
                p.drawText(QPointF(left, b.bottom() + 5 + fm.ascent()), t);
                last_right = left + tw;
            }
        }
    };
    std::vector<std::pair<double, std::string>> ticks = bands_;
    for (size_t k = 0; k < names_.size(); k++)
        if (double(k) >= lo_ && double(k) <= hi_) ticks.emplace_back(double(k), names_[k]);
    if (names_.empty() && bands_.empty()) ticks = ticks_.empty() ? ex::colorbar_ticks(lo_, hi_, log_, 6) : ticks_;
    ticks_at(bar, lo_, hi_, ticks);
    if (label_on_)
        p.drawText(QRectF(bar.left(), bar.bottom() + 5 + fm.height(), bar.width(), fm.height() + 2), Qt::AlignHCenter | Qt::TextDontClip, label_);
    if (light_) {                  // the brightness: a grey as dark as the density makes the colours
        const QRectF b(bar.right() + 30, bar.top(), light_w, bar.height());
        const auto [lo, hi, floor] = *light_;
        for (int i = 0; i < 256; i++) {
            const int g = int(std::lround(255 * ex::lightness(std::pow(10.0, lo + (i + 0.5) / 256 * (hi - lo)), lo, hi, floor)));
            strip.setPixelColor(i, 0, QColor(g, g, g));
        }
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.drawImage(b, strip);
        p.drawRect(b);
        ticks_at(b, lo, hi, ex::light_ticks(lo, hi));
        if (label_on_)
            p.drawText(QRectF(b.left(), b.bottom() + 5 + fm.height(), b.width(), fm.height() + 2), Qt::AlignHCenter | Qt::TextDontClip,
                       QString::fromStdString(ex::field_label_base("density")));
    }
    if (nodata_ > 0) {             // the "no value" grey: NaN, or a log map's cells <= 0
        const QRectF sw(bar.right() + 12 + (light_ ? light_w + 30 : 0), bar.top(), 14, bar.height());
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
            s.pen = QPen(c.colour, std::max(0.6, c.width_pt * key.pt), c.dashed ? look::kScreenDash : Qt::SolidLine,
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
        L.pen = QPen(c.colour, std::max(0.6, c.width_pt * pt), c.dashed ? look::kScreenDash : Qt::SolidLine, Qt::RoundCap,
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
