// The Explore tab's 3D view (view3d_ui.h).
#include "view3d_ui.h"

#include <QFontMetrics>
#include <QMouseEvent>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <tuple>

#include "../analysis/explore/explore_view.h"
#include "explore_canvas.h"
#include "explore_void_draw.h"
#include "quiet_work.h"
#include "text.h"

namespace lamina::app {

namespace vol = explore::vol;

namespace {
const QColor kAxis[3] = {QColor(235, 95, 85), QColor(110, 205, 105), QColor(95, 150, 245)};
constexpr double kSharpCellPx = 3.0;         // the settled picture: no finer than this many device pixels a cell
constexpr double kSharpSavePx = 4500;        // a saved preset: drawn at up to twice its pixels, no larger than this
constexpr double kFarthest = 4;              // zooming out ends with the box this many times smaller than fitted: large enough to point at
}  // namespace

bool Transfer3D::operator==(const Transfer3D& o) const {
    if (lo != o.lo || hi != o.hi || opacity != o.opacity || cmap != o.cmap || symmetric != o.symmetric ||
        gamma != o.gamma || shade != o.shade || colours != o.colours || shells.size() != o.shells.size())
        return false;
    for (size_t i = 0; i < shells.size(); i++) {
        const auto &a = shells[i], &b = o.shells[i];
        if (a.value != b.value || a.r != b.r || a.g != b.g || a.b != b.b || a.opacity != b.opacity || a.half != b.half)
            return false;
    }
    return true;
}

View3D::View3D() {
    setMouseTracking(true);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    setMinimumSize(240, 240);
    settle_.setSingleShot(true);
    settle_.setInterval(180);
    QObject::connect(&settle_, &QTimer::timeout, this, [this] {
        fast_ = false;
        moved();
    });
    anim_.setInterval(16);
    QObject::connect(&anim_, &QTimer::timeout, this, [this] {
        anim_t_ = std::min(1.0, anim_t_ + 16.0 / std::max(1.0, double(anim_.property("ms").toInt())));
        const double f = anim_t_;
        for (int a = 0; a < 3; a++) cam.target[size_t(a)] = anim_t0_[size_t(a)] + f * (anim_t1_[size_t(a)] - anim_t0_[size_t(a)]);
        cam.scale = anim_s0_ * std::pow(anim_s1_ / anim_s0_, f);
        fast_ = f < 1.0;
        if (f >= 1.0) anim_.stop();
        moved();
    });
}

View3D::~View3D() {
    if (painter_) painter_->left();
}

// ---------------------------------------------------------------------------------------------------- the scene
void View3D::set_volume(std::shared_ptr<const vol::Prepared> p, const v3::V3& lo, const v3::V3& hi) {
    if (p && p == prep_ && has_window_ && lo == lo_ && hi == hi_) return;
    const bool gone = prep_ && !p;
    prep_ = std::move(p);
    if (gone && painter_) painter_->drop();                  // (what it and the GPU hold of it)
    if (!prep_) {
        set_shapes(nullptr);
        frame_ = {}, asked_.clear();
    }
    lo_ = lo, hi_ = hi, has_window_ = true;
    make_table();                            // the levels' values are the new cube's
    update();
}

void View3D::set_transfer(const Transfer3D& t) {
    if (tf_ && *tf_ == t) return;
    tf_ = t;
    make_table();
    // a slider dragged: the turning frames until it rests (a settled frame costs more)
    if (prep_ && painter_ && painter_->how().ready == prep_->key) interacting();
    else update();
}

void View3D::set_surfaces(std::shared_ptr<const vol::Surfaces> s) {
    const std::string a = surfaces_ ? surfaces_->key : "", b = s ? s->key : "";
    if (a == b && bool(surfaces_) == bool(s)) return;
    surfaces_ = std::move(s);
    tf_serial_++;
    update();
}

void View3D::set_shapes(std::shared_ptr<const explore::scene::Scene> s) {
    if (s == shapes_) return;
    shapes_ = std::move(s);
    tf_serial_++;
    update();
}

void View3D::make_table() {
    if (!tf_) return;
    tf_serial_++;
    const auto& t = *tf_;
    std::vector<std::array<uint8_t, 3>> colours = t.colours;
    if (colours.size() != 256) {
        const auto lut = explore::lut_over(t.cmap, t.lo, t.hi);
        colours.resize(256);
        for (int i = 0; i < 256; i++) colours[size_t(i)] = {lut[size_t(3 * i)], lut[size_t(3 * i + 1)], lut[size_t(3 * i + 2)]};
    }
    std::vector<double> levels = prep_ ? prep_->levels : std::vector<double>(vol::kLevels, 0.0);
    table_ = std::make_shared<const vol::MarchTable>(
        vol::march_table(levels, t.lo, t.hi, t.opacity, colours, t.symmetric, t.gamma, t.shells));
}

void View3D::set_scene(std::array<std::shared_ptr<Plane3D>, 3> planes, const v3::V3& lo, const v3::V3& hi) {
    planes_ = std::move(planes);
    marks_serial_++;
    lo_ = lo, hi_ = hi, has_window_ = true;
    update();
}

void View3D::set_voids(std::optional<Voids3D> v) {
    voids_ = v ? std::make_shared<const Voids3D>(std::move(*v)) : nullptr;
    marks_serial_++;
    update();
}

void View3D::set_perspective(bool on) {
    cam.perspective = on;
    fit();
}

void View3D::sized() {
    cam.width = std::max(width(), 1), cam.height = std::max(height(), 1);
    if (has_window_) cam.bounds = std::pair<v3::V3, v3::V3>{lo_, hi_};
    else cam.bounds.reset();
}

void View3D::fit() {
    if (has_window_) fit(lo_, hi_);
    else update();
}

void View3D::fit(const v3::V3& lo, const v3::V3& hi) {
    sized();
    cam.fit(lo, hi);
    update();
}

void View3D::reset_view() {
    cam.yaw = v3::kDefaultYaw, cam.pitch = v3::kDefaultPitch;
    fit();
}

void View3D::fly_to(const v3::V3& lo, const v3::V3& hi, int ms) {
    sized();
    v3::Camera goal = cam;
    goal.fit(lo, hi);
    anim_.stop();
    if (ms <= 0 || !isVisible()) {
        cam.target = goal.target, cam.scale = goal.scale;
        update();
        return;
    }
    anim_t0_ = cam.target, anim_t1_ = goal.target, anim_s0_ = cam.scale, anim_s1_ = goal.scale, anim_t_ = 0;
    anim_.setProperty("ms", ms);
    anim_.start();
}

std::optional<std::pair<int, QPointF>> View3D::plane_at(double x, double y) const {
    for (const auto& d : frame_.placed.planes) {
        bool ok = false;
        const QTransform inv = d.T.inverted(&ok);
        if (!ok) continue;
        const double w = inv.m13() * x + inv.m23() * y + inv.m33();
        if (w <= 0.0) continue;                  // this line of sight meets the plane behind the eye
        const QPointF p((inv.m11() * x + inv.m21() * y + inv.m31()) / w, (inv.m12() * x + inv.m22() * y + inv.m32()) / w);
        const Plane3D& pl = *frame_.look.planes[size_t(d.axis)];
        if (d.rect.contains(p) && p.x() >= 0 && p.x() < pl.vw && p.y() >= 0 && p.y() < pl.vh) return std::pair{d.axis, p};
    }
    return std::nullopt;
}

std::optional<int> View3D::void_at(double x, double y) const {
    if (frame_.look.volume) return v3::outline_at(frame_.placed.outlines, x, y);
    const auto& of = frame_.look.voids;
    const auto at = of ? plane_at(x, y) : std::nullopt;
    if (!at || !of->cuts[size_t(at->first)]) return std::nullopt;
    for (const VoidShape& s : of->cuts[size_t(at->first)]->shapes)
        if (s.area.contains(at->second)) return int(s.k);
    return std::nullopt;
}

std::optional<View3D::PlanePoint> View3D::point_at(double x, double y) const {
    const auto at = plane_at(x, y);
    if (!at) return std::nullopt;
    const Plane3D& pl = *frame_.look.planes[size_t(at->first)];
    const int col = int(at->second.x()), row = int(at->second.y());
    const auto r = v3::rest_axes(at->first);
    PlanePoint out;
    out.axis = at->first;
    out.xyz[size_t(at->first)] = pl.pos;
    out.xyz[size_t(r[0])] = pl.lo2[0] + (col + 0.5) / pl.vw * (pl.hi2[0] - pl.lo2[0]);
    out.xyz[size_t(r[1])] = pl.hi2[1] - (row + 0.5) / pl.vh * (pl.hi2[1] - pl.lo2[1]);
    out.value = pl.values[size_t(col) * size_t(pl.vh) + size_t(pl.vh - 1 - row)];
    return out;
}

std::string View3D::drawn_by() const {
    const auto h = painter_ ? painter_->how() : Painter3D::How{};
    if (!h.known) return "";
    return h.why.empty() ? "GPU (" + h.gpu + ")" : "CPU (" + h.why + ")";
}

std::string View3D::gpu_note() const { return painter_ ? painter_->how().why : ""; }

int64_t View3D::drop() {
    const int64_t n = painter_ ? painter_->how().bytes : 0;
    if (painter_) painter_->drop();
    if (!settled()) asked_.clear(), update();                // (the picture asked for went with it)
    return n;
}

int64_t View3D::gpu_bytes() const { return painter_ ? painter_->how().bytes : 0; }

void View3D::warm(bool presets) { painter().warm(presets); }

std::function<QImage()> View3D::picture_of(double k) {
    const int w = std::max(width(), 1), h = std::max(height(), 1);
    QImage img(int(std::lround(w * k)), int(std::lround(h * k)), QImage::Format_ARGB32_Premultiplied);
    img.setDevicePixelRatio(k);
    img.setDotsPerMeterY(int(std::lround(logicalDpiY() / 0.0254)));      // (its letters are the widget's)
    img.setDotsPerMeterX(int(std::lround(logicalDpiX() / 0.0254)));
    img.fill(kBack3D);
    if (!there()) {
        render(&img);
        return [img] { return img; };
    }
    sized();
    fast_ = false;
    const double keep = std::exchange(save_ratio, 0.0), screen = sharp_ratio();
    save_ratio = k;
    const Ask3D a = asked();
    const Texts t = texts();
    save_ratio = keep;
    std::shared_ptr<Painter3D> by;
    if (a.prep) {
        painter().prepare();
        by = painter_;
    }
    return [img, a, t, by, font = this->font(), kw = int(std::lround(cam.width * screen)), kh = int(std::lround(cam.height * screen))]() mutable {
        const QImage volume = by ? by->picture_now(a, kw, kh) : QImage();
        QPainter p(&img);
        p.setFont(font);
        t.draw(p, a.look.cam, draw3d(p, a.look, volume));
        p.end();
        return img;
    };
}

// -------------------------------------------------------------------------------------------- the pictures asked for
bool View3D::there() const {
    if (!has_window_) return false;
    if (style == "volume") return prep_ && tf_;
    return std::any_of(planes_.begin(), planes_.end(), [](const auto& x) { return bool(x); });
}

double View3D::ratio() const {
    if (save_ratio > 0) return save_ratio;
    return std::max(1.0, devicePixelRatioF());
}

double View3D::sharp_ratio() const {
    const double r = ratio();
    if (shapes_ && save_ratio > 0) return r * std::clamp(kSharpSavePx / (r * double(std::max({cam.width, cam.height, 1}))), 1.0, 2.0);
    if (shapes_) return r < 1.5 ? 2 * r : r;     // the shapes' edges: two picture pixels a screen pixel, at least
    if (!prep_ || save_ratio > 0) return r;
    double cell = 1e300;
    for (int a = 0; a < 3; a++) cell = std::min(cell, (hi_[size_t(a)] - lo_[size_t(a)]) / double(prep_->shape[size_t(a)]));
    cell *= cam.scale;
    return std::min(r, std::max(1.0, kSharpCellPx / std::max(cell, 1e-9)));
}

// what the volume's picture depends on ...
std::string View3D::view_key() const {
    char b[512];
    std::snprintf(b, sizeof b, "%.3f|%p|%d|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%d|%d|%d", devicePixelRatioF(),
                  static_cast<const void*>(style == "volume" ? prep_.get() : nullptr), tf_serial_, cam.yaw, cam.pitch, cam.scale,
                  cam.target[0], cam.target[1], cam.target[2], cam.width, cam.height, cam.perspective ? 1 : 0);
    return b;
}

// ... and what is drawn with it. (A void the mouse is over is drawn over the volume's picture, by the window's thread:
// see paintEvent)
std::string View3D::marks_key() const {
    char b[128];
    std::snprintf(b, sizeof b, "%d|%d|%d|%.4g|%s", marks_serial_, selected.value_or(-1), focus ? 1 : 0, plane_opacity, style.c_str());
    return b;
}

Look3D View3D::look() const {
    Look3D s;
    s.cam = cam;
    s.volume = style == "volume";
    s.fast = fast_;
    s.lo = lo_, s.hi = hi_;
    if (!s.volume)
        for (size_t a = 0; a < 3; a++) s.planes[a] = planes_[a];
    s.plane_opacity = plane_opacity;
    s.ratio = ratio();
    if (save_ratio > 0) s.line = std::max(1.0, save_ratio / std::max(1.0, devicePixelRatioF()));
    s.voids = voids_;
    s.selected = selected;
    if (s.volume && save_ratio > 0) s.hovered = hover_row;
    s.focus = focus;
    return s;
}

Ask3D View3D::asked() const {
    Ask3D a;
    a.look = look();
    a.view = view_key(), a.marks = marks_key();
    if (!a.look.volume) return a;
    a.prep = prep_, a.table = table_, a.surfaces = surfaces_, a.shapes = shapes_;
    a.shade = tf_->shade;
    a.sharp = sharp_ratio();
    a.cpu_sharp = shapes_ || save_ratio > 0 ? std::max(1.0, devicePixelRatioF()) : a.sharp;
    return a;
}

Painter3D& View3D::painter() {
    if (!painter_)
        painter_ = std::make_shared<Painter3D>(this, [this](Frame3D f) { drawn(std::move(f)); },
                                               [this] { if (on_drawn_by) on_drawn_by(); });
    return *painter_;
}

// the view as it stands asked for, unless it was
void View3D::ask() {
    sized();
    const std::string key = view_key() + (fast_ ? "|fast|" : "|") + marks_key();
    if (key == asked_) return;
    asked_ = key;
    painter().ask(asked());
}

void View3D::drawn(Frame3D f) {
    if (!there() || f.look.volume != (style == "volume") || f.prep != (f.look.volume ? prep_.get() : nullptr)) return;
    if (f.settled && f.look.volume) last_volume_ms_ = f.ms;
    frame_ = std::move(f);
    update();
}

bool View3D::settled() const {
    return there() && !fast_ && frame_.settled && frame_.view == view_key() && frame_.marks == marks_key();
}

// ------------------------------------------------------------------------------------------------------ painting
void View3D::paintEvent(QPaintEvent*) {
    QPainter p(this);
    const bool any = there();
    if (any) ask();
    else frame_ = {}, asked_.clear();
    if (frame_.img.isNull()) {
        p.fillRect(rect(), kBack3D);
        p.setPen(QColor("gray"));
        p.drawText(rect().adjusted(20, 20, -20, -20), Qt::AlignCenter | Qt::TextWordWrap, message);
        return;
    }
    // the last picture, of the view it was drawn for (the view's size another since: about its middle)
    const auto& c = frame_.look.cam;
    const QPointF off((width() - c.width) / 2.0, (height() - c.height) / 2.0);
    if (!off.isNull()) p.fillRect(rect(), kBack3D);
    p.drawImage(off, frame_.img);
    p.save();
    p.translate(off);
    if (style == "volume") {                     // the void the mouse is over, and one just picked, over the picture as it is
        std::vector<int> over;
        if (hover_row) over.push_back(*hover_row);
        if (selected && selected != frame_.look.selected) over.push_back(*selected);
        if (!over.empty()) {
            Look3D s = frame_.look;
            s.selected = selected, s.hovered = hover_row;
            draw3d_voids(p, s, over);
        }
    }
    p.restore();
    texts().draw(p, c, frame_.placed);
}

View3D::Texts View3D::texts() const {
    Texts t;
    t.w = width(), t.h = height();
    t.volume = style == "volume", t.has_window = has_window_;
    t.selected = selected, t.voids = voids_, t.key = shell_key;
    t.unit = unit, t.lo = lo_, t.hi = hi_, t.line = look().line;
    return t;
}

void View3D::Texts::draw(QPainter& p, const v3::Camera& c, const Placed3D& at) const {
    label(p, at);
    triad(p, c);
    scale(p, c);
    if (volume) shells(p);
    if (!voids || voids->keys.empty()) return;
    VoidLayer about;
    about.keys = voids->keys;
    paint_void_keys(p, about, QRectF(0, 0, w, h), {}, 0);
}

void View3D::Texts::shells(QPainter& p) const {
    if (!key || key->items.empty()) return;
    const QFontMetrics fm(p.font());
    const double h = fm.height(), dot = 0.62 * fm.height();
    std::vector<double> widths;
    double total = 0;
    for (const auto& [c, t] : key->items) {
        widths.push_back(dot + 4 + fm.horizontalAdvance(t));
        total += widths.back();
    }
    const double bw = 10 + fm.horizontalAdvance(key->head) + total + 10 * double(widths.size()) + 6;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(QRectF(8.0, 8.0, bw, h + 8), 3, 3);
    double x = 14.0;
    const double y = 12.0;
    p.setPen(QColor(225, 225, 230));
    p.drawText(QRectF(x, y, fm.horizontalAdvance(key->head) + 2, h), Qt::AlignLeft | Qt::AlignVCenter, lamina::app::drawn(key->head));
    x += fm.horizontalAdvance(key->head) + 10;
    for (size_t i = 0; i < key->items.size(); i++) {
        const auto& [colour, text] = key->items[i];
        p.setPen(pen3d(colour, 2.0 * line));
        p.setBrush(Qt::NoBrush);
        p.drawEllipse(QRectF(x, y + (h - dot) / 2, dot, dot));
        p.setPen(colour);
        p.drawText(QRectF(x + dot + 4, y, widths[i], h), Qt::AlignLeft | Qt::AlignVCenter, text);
        x += widths[i] + 10;
    }
    p.restore();
}

void View3D::Texts::label(QPainter& p, const Placed3D& at) const {
    if (!selected || !voids) return;
    const auto hit = std::find_if(at.outlines.begin(), at.outlines.end(), [&](const v3::Outline& o) { return o.row == *selected; });
    if (hit == at.outlines.end()) return;
    const double r = std::max(std::hypot(hit->u[0], hit->u[1]), std::hypot(hit->v[0], hit->v[1]));
    const auto& rows = voids->rows;
    const size_t k = size_t(std::find(rows.begin(), rows.end(), hit->row) - rows.begin());
    if (k >= voids->labels.size()) return;
    const QString text = QString::fromStdString(voids->labels[k]);
    const QFontMetrics fm(p.font());
    const double tw = fm.horizontalAdvance(text) + 10, th = fm.height() + 4;
    const double bx = std::min(std::max(4.0, hit->cx + 0.71 * r + 4), this->w - tw - 4);
    const double by = std::min(std::max(4.0, hit->cy - 0.71 * r - th - 2), this->h - th - 4);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(QRectF(bx, by, tw, th), 3, 3);
    p.setPen(kSelected3D);
    p.drawText(QRectF(bx + 5, by + 2, tw, th), Qt::AlignLeft | Qt::AlignTop, text);
}

void View3D::Texts::triad(QPainter& p, const v3::Camera& c) const {
    const auto R = c.R();
    const double ox = 36.0, oy = this->h - 36.0, L = 24.0;
    p.setRenderHint(QPainter::Antialiasing, true);
    std::vector<std::tuple<double, int, double, double>> ends;
    for (int a = 0; a < 3; a++) ends.emplace_back(R[2][size_t(a)], a, ox + L * R[0][size_t(a)], oy - L * R[1][size_t(a)]);
    std::sort(ends.begin(), ends.end());     // the axis pointing away first
    for (const auto& [t, a, ex, ey] : ends) {
        p.setPen(QPen(kAxis[a], 2.0));
        p.drawLine(QPointF(ox, oy), QPointF(ex, ey));
        p.drawText(QRectF(ex + (ex - ox) * 0.25 - 6, ey + (ey - oy) * 0.25 - 8, 12, 16), Qt::AlignCenter, QString("xyz"[a]));
    }
}

void View3D::Texts::scale(QPainter& p, const v3::Camera& c) const {
    const double span = this->w / c.scale;
    const double length = explore::nice_length(span);
    const double px = length * c.scale;
    if (!(8 <= px && px <= this->w - 40)) return;
    const QFontMetrics fm(p.font());
    QString label = QString("%1 %2").arg(length).arg(unit);
    if (c.perspective) {
        const auto eye = c.eye();
        bool inside = has_window;
        for (int a = 0; a < 3; a++) inside = inside && eye[size_t(a)] >= lo[size_t(a)] && eye[size_t(a)] <= hi[size_t(a)];
        if (inside) {
            label += QString(" at %1 %2 ahead").arg(c.distance(), 0, 'g', 3).arg(unit);
        } else {
            label += " at the centre";
        }
    }
    const double lw = std::max(px, double(fm.horizontalAdvance(label)));
    const double bx = this->w - 14 - lw, by = this->h - 14;
    p.setPen(QPen(QColor("white"), 3, Qt::SolidLine, Qt::FlatCap));
    p.drawLine(QPointF(bx, by), QPointF(bx + px, by));
    p.setPen(QColor("white"));
    p.drawText(QRectF(bx, by - fm.height() - 4, lw + 2, fm.height()), Qt::AlignLeft | Qt::AlignBottom, label);
}

// -------------------------------------------------------------------------------------------------------- mouse
void View3D::mousePressEvent(QMouseEvent* e) {
    press_ = last_ = e->position();
    moved_ = false;
}

void View3D::mouseMoveEvent(QMouseEvent* e) {
    const QPointF pos = e->position();
    const auto buttons = e->buttons() & (Qt::LeftButton | Qt::RightButton | Qt::MiddleButton);
    if (!press_ || !buttons) {
        if (on_hover) on_hover(pos.x(), pos.y());
        return;
    }
    if (!moved_ && (pos - *press_).manhattanLength() < 4) return;
    moved_ = true;
    const QPointF d = pos - *last_;
    last_ = pos;
    if ((buttons & (Qt::RightButton | Qt::MiddleButton)) || (e->modifiers() & Qt::ShiftModifier)) cam.pan(d.x(), d.y());
    else cam.turn(d.x(), d.y());
    interacting();
}

void View3D::mouseReleaseEvent(QMouseEvent* e) {
    if (press_ && !moved_ && e->button() == Qt::LeftButton && on_click) on_click(e->position().x(), e->position().y());
    press_.reset();
}

void View3D::mouseDoubleClickEvent(QMouseEvent* e) {
    if (e->button() == Qt::LeftButton && on_double) on_double(e->position().x(), e->position().y());
}

void View3D::wheelEvent(QWheelEvent* e) {            // (the map's gestures)
    const double steps = e->angleDelta().y() / 120.0;
    if (two_finger_scroll(*e)) {
        sized();
        cam.pan(e->pixelDelta().x(), e->pixelDelta().y());
        interacting();
    } else if (steps != 0) {
        zoom_at(std::pow(2.0, steps / 4.0), e->position());
    }
    e->accept();
}

void View3D::zoom_at(double factor, const QPointF& pointer) {
    sized();
    if (factor <= 0 || !cam.on_bounds(pointer.x(), pointer.y())) return;
    if (factor < 1 && has_window_) {
        v3::Camera fitted = cam;
        fitted.fit(lo_, hi_);
        factor = std::max(factor, std::min(1.0, fitted.scale / kFarthest / cam.scale));
    }
    if (factor == 1) return;
    cam.zoom(factor, pointer.x(), pointer.y());
    interacting();
}

bool View3D::event(QEvent* e) {
    if (const auto p = pinch(*e, *this)) {
        zoom_at(p->factor, p->at);
        e->accept();
        return true;
    }
    return QWidget::event(e);
}

void View3D::leaveEvent(QEvent*) {
    if (on_hover) on_hover(-1.0, -1.0);
}

void View3D::resizeEvent(QResizeEvent* e) {
    QWidget::resizeEvent(e);
    if (prep_ && painter_ && painter_->how().ready == prep_->key) interacting();
}

// the view is another: its picture asked for, and shown once it is drawn (what lies over it moves with it)
void View3D::moved() {
    if (there() && isVisible()) ask();
    else update();
}

void View3D::interacting() {
    QuietWork::app().touched();
    fast_ = true;
    settle_.start();
    moved();
}

}  // namespace lamina::app
