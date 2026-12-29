#include "explore_canvas.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QEvent>
#include <QImage>
#include <QInputDevice>
#include <QLineF>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPalette>
#include <QPen>
#include <QPoint>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QSize>
#include <QString>
#include <QWheelEvent>
#include <QWidget>

#include "../analysis/explore/explore_view.h"
#include "explore_canvas_paint.h"
#include "explore_canvas_strokes.h"
#include "../env_knobs.h"

namespace lamina::app {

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

QRectF MapCanvas::target() const { return canvas_layout(geom(), w_, h_, axes_.aspect).t; }

QRectF MapCanvas::full(const QRectF& t) const {
    const double w = t.width() / (view_[2] - view_[0]), h = t.height() / (view_[3] - view_[1]);
    return QRectF(t.left() - view_[0] * w, t.top() - view_[1] * h, w, h);
}

QSize MapCanvas::target_pixels() const { return device_size(target(), devicePixelRatioF()); }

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

void MapCanvas::set_prepared(const CanvasPrep& prep) {
    if (!prep.scaled.isNull()) made_.shrunk = prep.scaled, made_.src = prep.src, made_.px = prep.size, made_.shrunk_of = in_.image_no;
    if (!prep.contours.isNull()) made_.lines = Layer{prep.contours, prep.key, in_.lines_no};
    update();
}

CanvasPlace MapCanvas::place() const {
    const CanvasLayout L = canvas_layout(geom(), w_, h_, axes_.aspect);
    CanvasPlace at;
    at.key = contour_key(geom(), w_, h_, axes_.aspect);
    at.src = L.src, at.on = L.on, at.px = L.px;
    at.over = ofull(L.t), at.ow = ow();
    at.view = view_;
    at.font = font();
    at.window = palette().color(QPalette::Window);
    return at;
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
    static const bool timed = Env::flag("LAMINA_PAINT_TIMES");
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
    // (the keys over the flow lines and the voids, and on the window itself: letters on a picture of the thread differ)
    if (in_.flow && !made_.flow.pic.isNull()) paint_flow_key(p, *in_.flow, t);
    draw_arrow_key(p, t);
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
    if (!flow || own != in_.flow_own) made_.flow = Layer{};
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

// the rectangle dragged out from the press to 'pos', inside the picture; on the nested zoom's panels a square inside
// the panel the drag started on (none when it started on none of them)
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

std::array<double, 2> MapCanvas::view_sides(double w, double h) const {
    const auto least = [this](int px) { return px > 0 ? std::min(1.0, double(kMinViewPx) / std::max(px, full_side_)) : 0.01; };
    return {std::clamp(w, least(w_), 1.0), std::clamp(h, least(h_), 1.0)};
}

void MapCanvas::set_view(std::array<double, 4> v) {
    const auto [w, h] = view_sides(v[2] - v[0], v[3] - v[1]);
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
    const QRectF t = target(), f = full(t);
    const QPointF c = about.value_or(t.center());
    const double fx = std::clamp((c.x() - f.left()) / f.width(), 0.0, 1.0);
    const double fy = std::clamp((c.y() - f.top()) / f.height(), 0.0, 1.0);
    // the part shown then, and its place on the canvas: another one than now where only one of its sides can still change
    const auto [w, h] = view_sides((view_[2] - view_[0]) / factor, (view_[3] - view_[1]) / factor);
    CanvasGeom g = geom();
    g.view = {0, 0, w, h};
    const QRectF then = canvas_layout(g, w_, h_, axes_.aspect).t;
    const double x0 = fx - std::clamp((c.x() - then.left()) / then.width(), 0.0, 1.0) * w;
    const double y0 = fy - std::clamp((c.y() - then.top()) / then.height(), 0.0, 1.0) * h;
    set_view({x0, y0, x0 + w, y0 + h});
}

void MapCanvas::zoom_at(double factor, const QPointF& pointer) {
    if (w_ > 0 && target().contains(pointer)) zoom_by(factor, pointer);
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

// (Qt hands a gesture to the widget under the pointer with its place in the WINDOW, unlike a mouse's events: only its place
// on the screen can be used)
std::optional<Pinch> pinch(const QEvent& e, const QWidget& on) {
    if (e.type() != QEvent::NativeGesture) return std::nullopt;
    const auto& g = static_cast<const QNativeGestureEvent&>(e);
    if (g.gestureType() != Qt::ZoomNativeGesture) return std::nullopt;
    return Pinch{1.0 + g.value(), on.mapFromGlobal(g.globalPosition())};
}

void MapCanvas::wheelEvent(QWheelEvent* e) {
    const QPoint px = e->pixelDelta(), ang = e->angleDelta();
    if (two_finger_scroll(*e)) {
        const QRectF f = full(target());
        const double dx = -px.x() / f.width(), dy = -px.y() / f.height();
        set_view({view_[0] + dx, view_[1] + dy, view_[2] + dx, view_[3] + dy});
    } else if (ang.y() != 0) {
        zoom_at(std::pow(1.25, ang.y() / 120.0), e->position());
    }
    e->accept();
}

bool MapCanvas::event(QEvent* e) {
    if (const auto p = pinch(*e, *this)) {
        zoom_at(p->factor, p->at);
        e->accept();
        return true;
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

}  // namespace lamina::app
