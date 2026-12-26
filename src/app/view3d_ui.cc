// The Explore tab's 3D view (view3d_ui.h; explore_3d.py's View3D).
#include "view3d_ui.h"

#include <QFontMetrics>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPainterPath>
#include <QPolygonF>
#include <QWheelEvent>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <sstream>
#include <thread>

#include "../analysis/explore_view.h"
#include "explore_canvas.h"
#include "volume_rhi.h"

namespace lamina::app {

namespace vol = explore::vol;
namespace scene = explore::scene;

namespace {
const QColor kBg(26, 27, 31);                // the 3D view's background: white outlines read on it
const std::array<float, 3> kBack{26 / 255.f, 27 / 255.f, 31 / 255.f};       // the same, for a preset's fog
const QColor kSelected(255, 196, 64);
const QColor kHovered(120, 220, 255);
const QColor kEdge(12, 12, 14);              // the dark edge under an outline: it reads over a bright plane
const QColor kDim(120, 122, 128);            // a close-up's neighbours
const QColor kQuiet(165, 190, 205);          // the voids over the volume: a thin, cool line apart from its colours
const QColor kAxis[3] = {QColor(235, 95, 85), QColor(110, 205, 105), QColor(95, 150, 245)};
constexpr double kFastScale = 0.5;           // while turning: a picture this size of the widget (adapted on the GPU)
constexpr double kSharpCellPx = 3.0;         // the settled picture: no finer than this many device pixels a cell
constexpr double kTurnBudgetMs = 20.0;       // the GPU: a turning frame's drawing, at most
constexpr double kSharpSavePx = 4500;        // a saved preset: drawn at up to twice its pixels, no larger than this
constexpr double kSharpBudgetMs = 250.0;     // the GPU: a preset's settled picture at twice the screen's pixels, at most
constexpr size_t kCrowdVoids = 40;           // more voids (not a close-up): faint fills and dots
constexpr int kQuickLayers = 4;              // the CPU's turning picture of a preset: its surfaces per pixel
constexpr double kCrowdDotPx = 1.8;
constexpr double kCrowdTuned = 250;
int crowd_fill(const std::string& style) { return style == "volume" ? 8 : 20; }
int crowd_line(const std::string& style) { return style == "volume" ? 90 : 0; }

QPen pen(const QColor& c, double w, Qt::PenStyle s = Qt::SolidLine) {
    QPen p(c, w, s);
    p.setCosmetic(true);
    return p;
}
QColor with_alpha(const QColor& c, int a) { return QColor(c.red(), c.green(), c.blue(), std::clamp(a, 0, 255)); }
QTransform ellipse_t(const v3::Ellipse& e) { return QTransform(e.u[0], e.u[1], e.v[0], e.v[1], e.x[0], e.x[1]); }
const QRectF kUnit(-1.0, -1.0, 2.0, 2.0);
v3::V3 column(const v3::M3& M, int i) { return {M[0][size_t(i)], M[1][size_t(i)], M[2][size_t(i)]}; }

// a segment's part inside the rectangle (Liang-Barsky), none when it misses
std::optional<std::array<v3::V2, 2>> clip(const std::array<v3::V2, 2>& s, double x0, double y0, double x1, double y1) {
    double t0 = 0, t1 = 1;
    const double dx = s[1][0] - s[0][0], dy = s[1][1] - s[0][1];
    const double p[4] = {-dx, dx, -dy, dy}, q[4] = {s[0][0] - x0, x1 - s[0][0], s[0][1] - y0, y1 - s[0][1]};
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0) {
            if (q[i] < 0) return std::nullopt;
            continue;
        }
        const double r = q[i] / p[i];
        if (p[i] < 0) t0 = std::max(t0, r);
        else t1 = std::min(t1, r);
        if (t0 > t1) return std::nullopt;
    }
    return std::array<v3::V2, 2>{v3::V2{s[0][0] + t0 * dx, s[0][1] + t0 * dy}, v3::V2{s[0][0] + t1 * dx, s[0][1] + t1 * dy}};
}

QImage to_image(const std::vector<float>& px, int w, int h) {
    QImage img(w, h, QImage::Format_RGBA8888_Premultiplied);
    for (int y = 0; y < h; y++) {
        uchar* row = img.scanLine(y);
        const float* s = &px[size_t(y) * size_t(w) * 4];
        for (int i = 0; i < w * 4; i++) row[i] = uchar(std::lround(std::clamp(s[i], 0.0f, 1.0f) * 255.0f));
    }
    return img;
}

bool has_zero(const std::vector<uint8_t>& q) { return std::find(q.begin(), q.end(), uint8_t(0)) != q.end(); }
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

// the CPU's settled picture, drawn on a thread (latest only)
struct View3D::Job {
    std::string key;
    vol::Progress progress;
    std::thread thread;
    std::atomic<bool> done{false};
    QImage result;
    double ms = 0;
    ~Job() {
        progress.cancel = true;
        if (thread.joinable()) thread.join();
    }
};

// every void on the screen at once: outline, sections, the R_eff spheres
struct View3D::Screen {
    std::vector<v3::Ellipse> outline;
    std::array<std::vector<std::pair<v3::V2, v3::V2>>, 3> axes;     // orthographic sections (u, v) about the centre
    std::array<std::vector<v3::Arc>, 3> arcs;                         // perspective sections
    std::vector<v3::Ellipse> reff;
    bool persp = false;
};

View3D::View3D() {
    setMouseTracking(true);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    setMinimumSize(240, 240);
    settle_.setSingleShot(true);
    settle_.setInterval(180);
    QObject::connect(&settle_, &QTimer::timeout, this, [this] {
        fast_ = false;
        update();
    });
    upload_.setInterval(10);
    QObject::connect(&upload_, &QTimer::timeout, this, [this] { upload_tick(); });
    anim_.setInterval(16);
    QObject::connect(&anim_, &QTimer::timeout, this, [this] {
        anim_t_ = std::min(1.0, anim_t_ + 16.0 / std::max(1.0, double(anim_.property("ms").toInt())));
        const double f = anim_t_;
        for (int a = 0; a < 3; a++) cam.target[size_t(a)] = anim_t0_[size_t(a)] + f * (anim_t1_[size_t(a)] - anim_t0_[size_t(a)]);
        cam.scale = anim_s0_ * std::pow(anim_s1_ / anim_s0_, f);
        fast_ = f < 1.0;
        if (f >= 1.0) anim_.stop();
        update();
    });
}

View3D::~View3D() { stop_job(); }

// ---------------------------------------------------------------------------------------------------- the scene
void View3D::set_volume(std::shared_ptr<const vol::Prepared> p, const v3::V3& lo, const v3::V3& hi) {
    if (p != prep_) {
        if (VolumeGpu* g = VolumeGpu::get(); g && prep_ && g->key() == prep_->key) g->forget();
        upload_.stop();
        quick_occ_.reset(), fine_occ_.reset();
        occ_of_ = nullptr;
    }
    prep_ = std::move(p);
    if (!prep_) set_shapes(nullptr);
    gpu_pic_ = QImage(), quick_pic_ = QImage(), sharp_pic_ = QImage();
    gpu_key_.clear(), quick_key_.clear(), sharp_key_.clear();
    stop_job();
    lo_ = lo, hi_ = hi, has_window_ = true;
    make_table();                            // the levels' values are the new cube's
    update();
}

void View3D::set_transfer(const Transfer3D& t) {
    if (tf_ && *tf_ == t) return;
    tf_ = t;
    make_table();
    // a slider dragged: the turning frames until it rests (a settled frame costs more)
    if (VolumeGpu* g = VolumeGpu::get(); g && prep_ && g->ready(prep_->key)) interacting();
    else update();
}

void View3D::set_surfaces(std::shared_ptr<const vol::Surfaces> s) {
    const std::string a = surfaces_ ? surfaces_->key : "", b = s ? s->key : "";
    if (a == b && bool(surfaces_) == bool(s)) return;
    surfaces_ = std::move(s);
    tf_serial_++;
    if (VolumeGpu* g = VolumeGpu::get()) g->set_surfaces(surfaces_ ? *surfaces_ : vol::Surfaces{});
    update();
}

void View3D::set_shapes(std::shared_ptr<const explore::scene::Scene> s) {
    if (s == shapes_) return;
    shapes_ = std::move(s);
    timed_ = nullptr;
    tf_serial_++;
    if (VolumeGpu* g = VolumeGpu::get()) g->set_scene(shapes_);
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
    table_ = vol::march_table(levels, t.lo, t.hi, t.opacity, colours, t.symmetric, t.gamma, t.shells);
    if (VolumeGpu* g = VolumeGpu::get()) g->set_table(table_);
}

void View3D::set_scene(std::array<std::shared_ptr<Plane3D>, 3> planes, const v3::V3& lo, const v3::V3& hi) {
    planes_ = std::move(planes);
    lo_ = lo, hi_ = hi, has_window_ = true;
    update();
}

void View3D::set_voids(std::optional<Voids3D> v) {
    voids_ = std::move(v);
    update();
}

void View3D::set_perspective(bool on) {
    cam.perspective = on;
    fit();
}

bool View3D::crowded() const { return voids_ && !focus && voids_->rows.size() > kCrowdVoids; }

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

std::optional<int> View3D::sphere_at(double x, double y) const { return v3::outline_at(outlines_, x, y); }

std::optional<View3D::PlanePoint> View3D::point_at(double x, double y) const {
    for (const auto& d : drawn_) {
        bool ok = false;
        const QTransform inv = d.T.inverted(&ok);
        if (!ok) continue;
        const double w = inv.m13() * x + inv.m23() * y + inv.m33();
        if (w <= 0.0) continue;                  // this line of sight meets the plane behind the eye
        const QPointF p((inv.m11() * x + inv.m21() * y + inv.m31()) / w, (inv.m12() * x + inv.m22() * y + inv.m32()) / w);
        if (!d.rect.contains(p)) continue;
        const Plane3D& pl = *planes_[size_t(d.axis)];
        const int col = int(std::floor(p.x())), row = int(std::floor(p.y()));
        if (col < 0 || col >= pl.vw || row < 0 || row >= pl.vh) continue;
        const auto r = v3::rest_axes(d.axis);
        PlanePoint out;
        out.axis = d.axis;
        out.xyz[size_t(d.axis)] = pl.pos;
        out.xyz[size_t(r[0])] = pl.lo2[0] + (col + 0.5) / pl.vw * (pl.hi2[0] - pl.lo2[0]);
        out.xyz[size_t(r[1])] = pl.hi2[1] - (row + 0.5) / pl.vh * (pl.hi2[1] - pl.lo2[1]);
        out.value = pl.values[size_t(col) * size_t(pl.vh) + size_t(pl.vh - 1 - row)];
        return out;
    }
    return std::nullopt;
}

std::string View3D::drawn_by() const {
    VolumeGpu* g = VolumeGpu::get();
    if (g && gpu_note_.empty()) return "GPU (" + g->backend() + ", " + g->device() + ")";
    return "CPU (" + (gpu_note_.empty() ? VolumeGpu::why_not() : gpu_note_) + ")";
}

bool View3D::volume_settled() const {
    if (!prep_ || !tf_ || fast_) return false;
    const std::string key = view_key();
    return gpu_key_ == "gpu|full|" + key || sharp_key_ == "sharp|" + key;
}

int64_t View3D::gpu_bytes() const {
    VolumeGpu* g = VolumeGpu::get();
    return g && prep_ && g->key() == prep_->key ? g->held_bytes() : 0;
}

QImage View3D::render_at(double k) {
    const int w = std::max(width(), 1), h = std::max(height(), 1);
    QImage img(int(std::lround(w * k)), int(std::lround(h * k)), QImage::Format_ARGB32_Premultiplied);
    img.setDevicePixelRatio(k);
    img.fill(kBg);
    const double keep = save_ratio, ms = last_volume_ms_;
    save_ratio = k;
    fast_ = false;
    // the screen's picture put aside: a saved one is drawn at its own size
    QImage pic = std::exchange(gpu_pic_, QImage());
    std::string key = std::exchange(gpu_key_, std::string());
    render(&img);
    save_ratio = keep;
    gpu_pic_ = std::move(pic), gpu_key_ = std::move(key), last_volume_ms_ = ms;
    if (VolumeGpu* g = shapes_ ? VolumeGpu::get() : nullptr)
        g->shrink_scene(int(std::lround(cam.width * sharp_ratio())), int(std::lround(cam.height * sharp_ratio())));
    return img;
}

// -------------------------------------------------------------------------------------------- the volume picture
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

std::string View3D::view_key() const {
    char b[512];
    std::snprintf(b, sizeof b, "%.3f|%p|%d|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%d|%d|%d", devicePixelRatioF(), static_cast<const void*>(prep_.get()),
                  tf_serial_, cam.yaw, cam.pitch, cam.scale, cam.target[0], cam.target[1], cam.target[2], cam.width,
                  cam.height, cam.perspective ? 1 : 0);
    return b;
}

void View3D::gpu_failed(const std::string& why) {
    std::fprintf(stderr, "3D view: the GPU stopped drawing the volume (%s); the CPU draws it\n", why.c_str());
    VolumeGpu::give_up(why);
    gpu_note_ = why;
    upload_.stop();
    gpu_pic_ = QImage();
    gpu_key_.clear();
    update();
}

// the processor draws instead: why goes to the log, once
void View3D::cpu_draws(const std::string& why) {
    if (!gpu_note_.empty()) return;
    std::fprintf(stderr, "3D view: the CPU draws the volume (%s)\n", why.c_str());
    gpu_note_ = why;
}

void View3D::upload_tick() {
    VolumeGpu* g = VolumeGpu::get();
    if (!g || !prep_ || g->key() != prep_->key) {
        upload_.stop();
        return;
    }
    try {
        const bool before = g->ready(prep_->key), before_half = g->ready(prep_->key, true);
        if (g->upload_step(0.03)) upload_.stop();
        if (g->ready(prep_->key) != before || g->ready(prep_->key, true) != before_half) {
            gpu_key_.clear();
            update();
        }
    } catch (const std::exception& e) {
        gpu_failed(e.what());
    }
}

// the GPU's picture as the view stands; null with pending = true while its cube goes up, null alone: the CPU draws
QImage View3D::gpu_picture(bool& pending) {
    pending = false;
    VolumeGpu* g = VolumeGpu::get();
    if (!g || !prep_) {
        if (!g) cpu_draws(VolumeGpu::why_not());
        return {};
    }
    if (!g->fits(prep_->shape)) {
        cpu_draws("the volume is larger than the GPU's " + std::to_string(g->max_side()) + "³ textures");
        return {};
    }
    if (shapes_ && shapes_ == not_on_gpu_.first) {
        gpu_note_ = not_on_gpu_.second;
        return {};
    }
    gpu_note_.clear();
    try {
        if (!g->ready(prep_->key)) {
            if (g->key() != prep_->key) {
                stop_job();
                g->set_table(table_);
                g->set_surfaces(surfaces_ ? *surfaces_ : vol::Surfaces{});
                g->set_scene(shapes_);
                g->begin_upload(prep_);
            }
            if (!upload_.isActive()) upload_.start();        // (started again by every paint, it would never fire)
            if (save_ratio <= 0) {
                pending = true;
                return {};
            }
            while (!g->upload_step(0.2)) std::this_thread::sleep_for(std::chrono::milliseconds(2));      // a file: not without it
            upload_.stop();
            update();                            // (the screen's own picture is still to be drawn)
        }
        const bool half = fast_ && g->ready(prep_->key, true);
        const double ratio_of_screen = std::max(1.0, devicePixelRatioF());
        double scale = fast_ ? std::min(turn_scale_, ratio()) : sharp_ratio();
        const bool try_sharp = shapes_ && !fast_ && !sharp_fits_ && save_ratio <= 0 && scale > ratio();
        if (try_sharp) scale = ratio();        // a preset: sharper than the screen only where that is quick
        char sc[32];
        std::snprintf(sc, sizeof sc, "%.3f", scale);
        const std::string key = std::string("gpu|") + (fast_ ? "turn" : "full") + (half ? "half|" : "|") +
                                (fast_ ? std::string(sc) + "|" : "") + view_key();
        if (gpu_key_ == key && !gpu_pic_.isNull()) return gpu_pic_;
        auto draw = [&](double k) {
            const int w = std::max(1, int(std::lround(cam.width * k))), h = std::max(1, int(std::lround(cam.height * k)));
            return shapes_ ? g->render_scene(cam, lo_, hi_, w, h, half, tf_->shade, false, kBack, fast_)
                           : g->render(cam, lo_, hi_, w, h, half, tf_->shade, false);
        };
        while (true) {
            try {
                gpu_pic_ = draw(scale);
                break;
            } catch (const PresetFailed& e) {    // no room for a picture this large, or not at all
                if (scale > ratio_of_screen) scale = std::max(ratio_of_screen, scale / 2);
                else {
                    not_on_gpu_ = {shapes_, e.what()};
                    gpu_note_ = e.what();
                    return {};
                }
            }
        }
        if (try_sharp && timed_ != shapes_.get()) {          // (a scene's first frame also makes the shaders and sends the shapes)
            gpu_pic_ = draw(scale);
            timed_ = shapes_.get();
        }
        if (try_sharp && g->last_ms() * std::pow(sharp_ratio() / scale, 2) < kSharpBudgetMs) {
            try {
                gpu_pic_ = draw(sharp_ratio());
                sharp_fits_ = true;
            } catch (const PresetFailed&) {      // (no room: the one above)
            }
        }
        if (shapes_ && !fast_ && save_ratio <= 0 && g->last_ms() > 1.5 * kSharpBudgetMs) sharp_fits_ = false;
        gpu_key_ = fast_ ? key : "gpu|full|" + view_key();
        if (fast_) {                           // the turning frames kept within the budget
            last_turn_ms_ = g->last_ms();
            if (last_turn_ms_ > kTurnBudgetMs * 1.2) turn_scale_ = std::max(0.25, turn_scale_ * 0.8);
            else if (last_turn_ms_ < kTurnBudgetMs * 0.5) turn_scale_ = std::min(ratio(), turn_scale_ * 1.15);
        } else {
            last_volume_ms_ = g->last_ms();
            if (on_volume_drawn && save_ratio <= 0) QTimer::singleShot(0, this, [this] { if (on_volume_drawn) on_volume_drawn(); });
        }
        return gpu_pic_;
    } catch (const std::exception& e) {
        gpu_failed(e.what());
        return {};
    }
}

// the coarse cube (at most volume3d's kCoarseMax a side) on a picture kFastScale of the widget: while turning, and
// until the settled picture is there
QImage View3D::quick_picture() {
    if (!prep_ || !tf_) return {};
    const std::string key = "quick|" + view_key();
    if (quick_key_ == key && !quick_pic_.isNull()) return quick_pic_;
    const bool coarse = prep_->coarse != nullptr;
    const auto& q = coarse ? *prep_->coarse : *prep_->q;
    const auto shape = coarse ? prep_->coarse_shape : prep_->shape;
    if (!quick_occ_ || occ_of_ != prep_.get()) {
        std::array<int64_t, 3> nb{};
        quick_occ_ = std::make_shared<std::vector<uint8_t>>(vol::occupancy(q.data(), shape, nb));
        occ_of_ = prep_.get();
    }
    const int w = std::max(1, int(std::lround(cam.width * kFastScale))), h = std::max(1, int(std::lround(cam.height * kFastScale)));
    const auto p = vol::march_params(cam, lo_, hi_, shape, w, h, table_, has_zero(q), tf_->shade, false, surfaces_.get());
    const auto* region = surfaces_ && !surfaces_->region.empty() ? &surfaces_->region : nullptr;
    quick_pic_ = to_image(shapes_ ? scene::draw_cpu(*shapes_, {q.data(), quick_occ_.get(), &table_}, p,
                                                    scene::view_of(cam, *shapes_, w, h, kBack), w, h, true, kQuickLayers)
                                  : vol::raymarch_cpu(q.data(), *quick_occ_, table_, p, w, h, nullptr, region),
                          w, h);
    quick_key_ = key;
    return quick_pic_;
}

void View3D::stop_job() { job_.reset(); }

void View3D::start_job(const std::string& key, double r) {
    stop_job();
    auto job = std::make_shared<Job>();
    job->key = key;
    const int w = std::max(1, int(std::lround(cam.width * r))), h = std::max(1, int(std::lround(cam.height * r)));
    auto prep = prep_;
    auto table = table_;
    const auto p = vol::march_params(cam, lo_, hi_, prep->shape, w, h, table, prep->counts.size() && prep->counts[0] > 0,
                                     tf_->shade, false, surfaces_.get());
    auto occ = fine_occ_;
    auto surfaces = surfaces_;
    auto shapes = shapes_;
    const auto view = shapes ? scene::view_of(cam, *shapes, w, h, kBack) : scene::View{};
    Job* raw = job.get();
    job->thread = std::thread([this, raw, prep, table, p, w, h, occ, surfaces, shapes, view]() mutable {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            if (!occ) {
                std::array<int64_t, 3> nb{};
                occ = std::make_shared<std::vector<uint8_t>>(vol::occupancy(prep->q->data(), prep->shape, nb));
            }
            const auto* region = surfaces && !surfaces->region.empty() ? &surfaces->region : nullptr;
            auto px = shapes ? scene::draw_cpu(*shapes, {prep->q->data(), occ.get(), &table}, p, view, w, h, false, 0, &raw->progress)
                             : vol::raymarch_cpu(prep->q->data(), *occ, table, p, w, h, &raw->progress, region);
            raw->result = to_image(px, w, h);
            raw->ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            raw->done = true;
            QMetaObject::invokeMethod(this, [this, raw, occ, prep] {
                if (job_.get() != raw) return;
                if (prep == prep_) fine_occ_ = occ;
                sharp_pic_ = raw->result;
                sharp_key_ = raw->key;
                last_volume_ms_ = raw->ms;
                update();
                if (on_volume_drawn) on_volume_drawn();
            }, Qt::QueuedConnection);
        } catch (const std::exception&) {
        }
    });
    job_ = job;
}

void View3D::draw_volume(QPainter& p) {
    if (!prep_ || !tf_) return;
    QImage img;
    bool pending = false;
    img = gpu_picture(pending);
    if (img.isNull() && !pending && !fast_) {    // the CPU: its settled picture, drawn on a thread
        const std::string key = "sharp|" + view_key();
        if (sharp_key_ == key && !sharp_pic_.isNull()) img = sharp_pic_;
        else {
            if (!job_ || job_->key != key) start_job(key, shapes_ || save_ratio > 0 ? std::max(1.0, devicePixelRatioF()) : sharp_ratio());
            if (save_ratio > 0) {                // a file: the settled picture, not the quick one
                if (job_->thread.joinable()) job_->thread.join();
                if (job_->done) img = job_->result;
            }
        }
    }
    if (img.isNull()) img = quick_picture();
    if (img.isNull()) return;
    p.save();
    p.setRenderHint(QPainter::SmoothPixmapTransform, true);
    p.drawImage(QRectF(0.0, 0.0, double(cam.width), double(cam.height)), img);
    p.restore();
}

// ------------------------------------------------------------------------------------------------------ painting
void View3D::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), kBg);
    outlines_.clear(), drawn_.clear();
    const bool volume = style == "volume";
    const bool empty_planes = std::none_of(planes_.begin(), planes_.end(), [](const auto& x) { return bool(x); });
    if (!has_window_ || (volume ? (!prep_ || !tf_) : empty_planes)) {
        p.setPen(QColor("gray"));
        p.drawText(rect().adjusted(20, 20, -20, -20), Qt::AlignCenter | Qt::TextWordWrap, message);
        return;
    }
    sized();
    const auto corners = v3::box_corners(lo_, hi_);
    const auto hidden = v3::hidden_edges(cam, lo_, hi_);
    draw_edges(p, corners, hidden, true);
    Screen sc;
    sc.persp = cam.perspective;
    if (voids_) {
        const auto& v = *voids_;
        const size_t n = v.centres.size();
        sc.outline.resize(n);
        for (size_t k = 0; k < n; k++) sc.outline[k] = v3::outline_ellipse(cam, v.centres[k], v.M[k]);
        for (int s = 0; s < 3; s++) {
            const auto [i, j] = v3::kSections[size_t(s)];
            for (size_t k = 0; k < n; k++) {
                if (cam.perspective) sc.arcs[size_t(s)].push_back(v3::section_arc(cam, v.centres[k], column(v.M[k], i), column(v.M[k], j)));
                else sc.axes[size_t(s)].push_back(v3::section_axes(cam, column(v.M[k], i), column(v.M[k], j)));
            }
        }
        if (v.r_eff) {
            sc.reff.resize(n);
            for (size_t k = 0; k < n; k++) {
                const double r = std::isfinite((*v.r_eff)[k]) ? (*v.r_eff)[k] : 0.0;
                sc.reff[k] = v3::outline_ellipse(cam, v.centres[k], v3::sphere_matrix(r));
            }
        }
        for (size_t k = 0; k < n; k++)
            if (sc.outline[k].ok())
                outlines_.push_back({sc.outline[k].x[0], sc.outline[k].x[1], sc.outline[k].u, sc.outline[k].v, v.rows[k]});
    }
    if (volume) {
        draw_volume(p);
        if (voids_ && !voids_->centres.empty()) {    // over the volume, the farthest first
            std::vector<std::pair<double, size_t>> order;
            for (size_t k = 0; k < voids_->centres.size(); k++) {
                double d = cam.project(voids_->centres[k]).second;
                order.push_back({std::isnan(d) ? -1e300 : -d, k});
            }
            std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& [d, k] : order) draw_void(p, k, sc);
        }
    } else {
        v3::V3 pos;
        std::array<bool, 3> shown{};
        for (int a = 0; a < 3; a++) {
            shown[size_t(a)] = bool(planes_[size_t(a)]);
            pos[size_t(a)] = shown[size_t(a)] ? planes_[size_t(a)]->pos : -1e300;
        }
        const auto quads = v3::plane_quads(lo_, hi_, pos, shown);
        const std::vector<v3::V3> centres = voids_ ? voids_->centres : std::vector<v3::V3>{};
        const auto order = v3::paint_order(quads, centres, cam, pos, lo_, hi_);
        std::array<QTransform, 3> T;
        std::array<std::vector<Cut3D>, 3> cuts;
        for (int a = 0; a < 3; a++) {
            const auto& pl = planes_[size_t(a)];
            if (!pl) continue;
            const v3::T9 t9 = v3::texture_transform(a, pl->pos, pl->lo2, pl->hi2, pl->img.width(), pl->img.height(), cam);
            T[size_t(a)] = QTransform(t9[0], t9[1], t9[2], t9[3], t9[4], t9[5], t9[6], t9[7], t9[8]);
            if (voids_ && !fast_) {                  // where the voids cut this plane
                const auto& v = *voids_;
                std::vector<v3::M3> spheres;
                if (v.r_eff)
                    for (double r : *v.r_eff) spheres.push_back(v3::sphere_matrix(std::isfinite(r) ? r : 0.0));
                for (int dashed = 0; dashed < 2; dashed++) {
                    if (dashed && !v.r_eff) continue;
                    const auto cs = v3::plane_cuts(v.centres, dashed ? spheres : v.M, v.box, a, pl->pos, pl->lo2, pl->hi2,
                                                   pl->img.width(), pl->img.height(), v.periodic);
                    std::vector<std::optional<v3::Ellipse>> scr(cs.size());
                    if (cam.perspective) scr = v3::cut_images(t9, cs);
                    for (size_t i = 0; i < cs.size(); i++) {
                        Cut3D c{cs[i], dashed == 1, scr[i]};
                        c.c.row = v.rows[size_t(cs[i].row)];    // the arrays' index -> the catalogue's row
                        cuts[size_t(a)].push_back(c);
                    }
                }
            }
        }
        for (const auto& o : order) {
            if (!o.sphere) draw_quad(p, quads[size_t(o.index)], T, cuts);
            else draw_void(p, size_t(o.index), sc);
        }
        std::reverse(drawn_.begin(), drawn_.end());     // front first, for point_at
    }
    draw_edges(p, corners, hidden, false);
    if (!volume) draw_xray(p, sc);
    draw_label(p);
    draw_triad(p);
    draw_scale(p);
    if (volume) draw_shell_key(p);
}

void View3D::draw_quad(QPainter& p, const v3::Quad& q, const std::array<QTransform, 3>& Ts,
                       const std::array<std::vector<Cut3D>, 3>& cuts) {
    const int a = q.axis;
    const Plane3D& pl = *planes_[size_t(a)];
    const auto tr = v3::texture_rect(q, pl.lo2, pl.hi2, pl.img.width(), pl.img.height());
    const QRectF rect(tr[0], tr[1], tr[2], tr[3]);
    const QTransform& T = Ts[size_t(a)];
    p.save();
    p.setTransform(T);
    p.setRenderHint(QPainter::Antialiasing, false);   // no seam where the quads of one plane meet
    // smooth when shrinking a big plane; crisp cells when a small grid is blown up (the map's rule)
    const double grow = std::max(std::hypot(T.m11(), T.m12()), std::hypot(T.m21(), T.m22()));
    p.setRenderHint(QPainter::SmoothPixmapTransform, !fast_ && grow < 1.0);
    p.setOpacity(plane_opacity);
    p.drawImage(rect, pl.img, rect);
    if (!pl.lines.empty() && !fast_) draw_lines(p, pl, rect, T);
    p.setOpacity(1.0);
    std::vector<const Cut3D*> inside, crossing;
    for (const auto& c : cuts[size_t(a)]) {
        const double hx = std::hypot(c.c.L[0][0], c.c.L[0][1]), hy = std::hypot(c.c.L[1][0], c.c.L[1][1]);
        const QRectF box(c.c.x - hx, c.c.y - hy, 2 * hx, 2 * hy);
        if (rect.contains(box)) inside.push_back(&c);
        else if (rect.intersects(box)) crossing.push_back(&c);
    }
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    std::optional<QPainterPath> quad;
    for (int g = 0; g < 2; g++) {
        const auto& group = g == 0 ? inside : crossing;
        const bool clip = g == 1;
        if (group.empty()) continue;
        if (cam.perspective) {
            if (clip && !quad) {                 // the quad's outline on the screen (cut in front of the eye first)
                quad = QPainterPath();
                const v3::T9 t9{T.m11(), T.m12(), T.m13(), T.m21(), T.m22(), T.m23(), T.m31(), T.m32(), T.m33()};
                const auto outline = v3::screen_polygon(t9, {rect.x(), rect.y(), rect.width(), rect.height()}, cam.width, cam.height);
                if (!outline.empty()) {
                    QPolygonF poly;
                    for (const auto& pt : outline) poly << QPointF(pt[0], pt[1]);
                    quad->addPolygon(poly);
                    quad->closeSubpath();
                }
            }
            if (clip && quad->isEmpty()) continue;
            p.setTransform(QTransform());
            if (clip) p.setClipPath(*quad);
            else p.setClipping(false);
        } else {
            p.setTransform(T);
            if (clip) p.setClipRect(rect);
            else p.setClipping(false);
        }
        for (const Cut3D* c : group) {
            if (c->screen) {
                if (!c->screen->ok()) continue;
                p.setTransform(ellipse_t(*c->screen));
            } else {
                p.setTransform(QTransform(c->c.L[0][0], c->c.L[1][0], c->c.L[0][1], c->c.L[1][1], c->c.x, c->c.y) * T);
            }
            const auto st = c->dashed ? Qt::DashLine : Qt::SolidLine;
            const int row = c->c.row;
            const bool dim = focus && row != selected.value_or(-1) && row != hover_row.value_or(-1);
            if (dim) {
                p.setPen(pen(kDim, 1.0, st));
                p.drawEllipse(kUnit);
            } else {
                p.setPen(pen(kEdge, 2.2, st));
                p.drawEllipse(kUnit);
                p.setPen(pen(selected && row == *selected ? kSelected : QColor("white"), 1.1, st));
                p.drawEllipse(kUnit);
            }
        }
    }
    p.restore();
    drawn_.push_back({a, T, rect});
}

void View3D::draw_lines(QPainter& p, const Plane3D& pl, const QRectF& rect, const QTransform& T) {
    // texture pixels -> the screen (T: a homography in perspective); a piece behind the eye or far off screen dropped
    const double m13 = T.m13(), m23 = T.m23(), m33 = T.m33();
    double wmax = 0;
    for (double x : {rect.left(), rect.right()})
        for (double y : {rect.top(), rect.bottom()}) wmax = std::max(wmax, std::abs(m13 * x + m23 * y + m33));
    const double near = 1e-6 * wmax;
    auto screen = [&](const v3::V2& a, QPointF& out) {
        const double w = m13 * a[0] + m23 * a[1] + m33;
        if (!(w > near)) return false;
        const double X = (T.m11() * a[0] + T.m21() * a[1] + T.m31()) / w, Y = (T.m12() * a[0] + T.m22() * a[1] + T.m32()) / w;
        out = {X, Y};
        return X >= -cam.width && X <= 2.0 * cam.width && Y >= -cam.height && Y <= 2.0 * cam.height;
    };
    const double dpr = ratio();
    std::vector<std::pair<double, double>> shifts{{0.0, 0.0}};
    if (dpr >= 1.5) shifts = {{0.0, 0.0}, {1.0 / dpr, 0.0}, {0.0, 1.0 / dpr}};
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    for (const auto& L : pl.lines) {
        QPainterPath path;
        for (const auto& line : L.polylines) {
            bool open = false;                       // the path's pen is at the last piece's end
            v3::V2 last{0, 0};
            for (size_t k = 0; k + 1 < line.size(); k++) {
                const auto c = clip({line[k], line[k + 1]}, rect.left(), rect.top(), rect.right(), rect.bottom());
                QPointF a, b;
                if (!c || !screen((*c)[0], a) || !screen((*c)[1], b)) {
                    open = false;
                    continue;
                }
                if (!open || (*c)[0] != last) path.moveTo(a);
                path.lineTo(b);
                open = true;
                last = (*c)[1];
            }
        }
        if (path.isEmpty()) continue;
        p.setPen(pen(L.colour, L.width, L.dashed ? Qt::DashLine : Qt::SolidLine));
        for (const auto& [dx, dy] : shifts) {
            p.setTransform(QTransform::fromTranslate(dx, dy));
            p.drawPath(path);
        }
    }
    p.restore();
}

void View3D::draw_shell_key(QPainter& p) {
    if (!shell_key || shell_key->items.empty()) return;
    const QFontMetrics fm(p.font());
    const double h = fm.height(), dot = 0.62 * fm.height();
    std::vector<double> widths;
    double total = 0;
    for (const auto& [c, t] : shell_key->items) {
        widths.push_back(dot + 4 + fm.horizontalAdvance(t));
        total += widths.back();
    }
    const double bw = 10 + fm.horizontalAdvance(shell_key->head) + total + 10 * double(widths.size()) + 6;
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(QRectF(8.0, 8.0, bw, h + 8), 3, 3);
    double x = 14.0;
    const double y = 12.0;
    p.setPen(QColor(225, 225, 230));
    p.drawText(QRectF(x, y, fm.horizontalAdvance(shell_key->head) + 2, h), Qt::AlignLeft | Qt::AlignVCenter, shell_key->head);
    x += fm.horizontalAdvance(shell_key->head) + 10;
    for (size_t i = 0; i < shell_key->items.size(); i++) {
        const auto& [colour, text] = shell_key->items[i];
        p.setPen(pen(colour, 2.0));
        p.setBrush(Qt::NoBrush);
        p.drawEllipse(QRectF(x, y + (h - dot) / 2, dot, dot));
        p.setPen(colour);
        p.drawText(QRectF(x + dot + 4, y, widths[i], h), Qt::AlignLeft | Qt::AlignVCenter, text);
        x += widths[i] + 10;
    }
    p.restore();
}

void View3D::draw_sections(QPainter& p, size_t k, const Screen& s, const QColor& colour, std::vector<int> which,
                           int near_alpha, int far_alpha) {
    const auto& v = *voids_;
    p.save();
    if (s.persp) {
        for (int w : which) {
            const v3::Arc& a = s.arcs[size_t(w)][k];
            if (!a.e.ok() || !std::isfinite(a.start) || !std::isfinite(a.span)) continue;
            p.setTransform(ellipse_t(a.e));
            const double sg = a.span > 0 ? 1.0 : a.span < 0 ? -1.0 : 0.0;
            const double far = sg * (2 * M_PI - std::abs(a.span));
            // Qt's angles turn the other way in its y-down frame: the angle s is -s degrees in drawArc
            const std::array<std::tuple<double, double, int>, 2> parts{{{a.start + a.span, far, far_alpha}, {a.start, a.span, near_alpha}}};
            for (const auto& [a0, sp, alpha] : parts) {
                p.setPen(pen(with_alpha(colour, alpha), 1.0));
                p.drawArc(kUnit, int(std::lround(-a0 * 180.0 / M_PI * 16)), int(std::lround(-sp * 180.0 / M_PI * 16)));
            }
        }
    } else {
        const double x = s.outline[k].x[0], y = s.outline[k].x[1];
        for (int w : which) {
            const auto& [u, ww] = s.axes[size_t(w)][k];
            p.setTransform(QTransform(u[0], u[1], ww[0], ww[1], x, y));
            p.setPen(pen(with_alpha(colour, far_alpha), 1.0));
            p.drawArc(kUnit, 0, 180 * 16);
            p.setPen(pen(with_alpha(colour, near_alpha), 1.0));
            p.drawArc(kUnit, 0, -180 * 16);
        }
    }
    (void)v;
    p.restore();
}

void View3D::draw_void(QPainter& p, size_t k, const Screen& s) {
    const auto& v = *voids_;
    const v3::Ellipse& e = s.outline[k];
    const double x = e.x[0], y = e.x[1];
    const auto &u = e.u, &w = e.v;
    const int row = v.rows[k];
    const double hx = std::hypot(u[0], w[0]), hy = std::hypot(u[1], w[1]);
    if (!(std::isfinite(hx) && std::isfinite(hy) && hx > 0) || x + hx < 0 || y + hy < 0 || x - hx > width() || y - hy > height())
        return;
    const bool sel = selected && row == *selected, hov = hover_row && row == *hover_row;
    const bool dim = focus && !(sel || hov);
    const bool quiet = style == "volume" && !(sel || hov || dim);
    const QColor colour = sel ? kSelected : hov ? kHovered : dim ? kDim : quiet ? kQuiet : QColor("white");
    p.setRenderHint(QPainter::Antialiasing, true);
    if (crowded() && !(sel || hov)) {            // many voids: a faint fill and its centre's dot
        p.save();
        p.setPen(Qt::NoPen);
        p.setTransform(ellipse_t(e));
        const double fade = std::min(1.0, kCrowdTuned / std::max<double>(double(v.rows.size()), 1));
        p.setBrush(with_alpha(colour, std::max(2, int(std::lround(crowd_fill(style) * fade)))));
        p.drawEllipse(kUnit);
        int line = int(std::lround(crowd_line(style) * fade));
        line = crowd_line(style) ? std::max(line, 30) : 0;
        if (line) {
            p.setBrush(Qt::NoBrush);
            p.setPen(pen(with_alpha(colour, line), 1.0));
            p.drawEllipse(kUnit);
            p.setPen(Qt::NoPen);
        }
        p.setTransform(QTransform());
        p.setBrush(with_alpha(colour, 200));
        p.drawEllipse(QPointF(x, y), kCrowdDotPx, kCrowdDotPx);
        p.restore();
        return;
    }
    p.save();
    p.setTransform(ellipse_t(e));
    if (dim || quiet) {
        p.setBrush(Qt::NoBrush);
        p.setPen(pen(colour, 1.0));
        p.drawEllipse(kUnit);
        p.restore();
        if (quiet) draw_reff(p, k, s, colour);
        return;
    }
    if (sel || hov) {
        p.setPen(Qt::NoPen);
        const int alpha = style != "volume" ? (sel ? 60 : 45) : (sel ? 24 : 18);
        p.setBrush(with_alpha(colour, alpha));
        p.drawEllipse(kUnit);
    }
    p.setBrush(Qt::NoBrush);
    if (!fast_) {
        p.setPen(pen(kEdge, 3.0));
        p.drawEllipse(kUnit);
    }
    p.setPen(pen(colour, sel ? 2.0 : 1.3));
    p.drawEllipse(kUnit);
    p.restore();
    if (std::min(std::hypot(u[0], u[1]), std::hypot(w[0], w[1])) >= 6 && !fast_)
        draw_sections(p, k, s, colour, sel ? std::vector<int>{0, 1, 2} : std::vector<int>{0});
    draw_reff(p, k, s, colour);
}

void View3D::draw_reff(QPainter& p, size_t k, const Screen& s, const QColor& colour) {
    if (s.reff.empty()) return;
    const double r = (*voids_->r_eff)[k];
    const v3::Ellipse& e = s.reff[k];
    if (!(std::isfinite(r) && r > 0 && e.ok())) return;
    p.save();
    p.setTransform(ellipse_t(e));
    p.setBrush(Qt::NoBrush);
    p.setPen(pen(colour, 1.0, Qt::DashLine));
    p.drawEllipse(kUnit);
    p.restore();
}

void View3D::draw_xray(QPainter& p, const Screen& s) {
    if (!voids_ || !selected) return;
    const auto& rows = voids_->rows;
    const auto it = std::find(rows.begin(), rows.end(), *selected);
    if (it == rows.end()) return;
    const size_t k = size_t(it - rows.begin());
    const v3::Ellipse& e = s.outline[k];
    if (!e.ok()) return;
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    if (std::min(std::hypot(e.u[0], e.u[1]), std::hypot(e.v[0], e.v[1])) >= 6 && !fast_)
        draw_sections(p, k, s, kSelected, {0, 1, 2}, 150, 50);
    p.save();
    p.setTransform(ellipse_t(e));
    p.setPen(pen(kSelected, 1.2, Qt::DashLine));
    p.drawEllipse(kUnit);
    p.restore();
}

void View3D::draw_edges(QPainter& p, const std::array<v3::V3, 8>& corners, const std::set<int>& hidden, bool behind) {
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(behind ? pen(QColor(200, 200, 200, 110), 1.0, Qt::DashLine) : pen(QColor(220, 220, 220), 1.2));
    const auto edges = v3::box_edges();
    for (size_t i = 0; i < edges.size(); i++) {
        if (bool(hidden.count(int(i))) != behind) continue;
        if (auto ends = v3::segment_on_screen(cam, corners[size_t(edges[i].first)], corners[size_t(edges[i].second)]))
            p.drawLine(QPointF(ends->first[0], ends->first[1]), QPointF(ends->second[0], ends->second[1]));
    }
}

void View3D::draw_label(QPainter& p) {
    if (!selected || !voids_) return;
    const auto hit = std::find_if(outlines_.begin(), outlines_.end(), [&](const v3::Outline& o) { return o.row == *selected; });
    if (hit == outlines_.end()) return;
    const double r = std::max(std::hypot(hit->u[0], hit->u[1]), std::hypot(hit->v[0], hit->v[1]));
    const auto& rows = voids_->rows;
    const size_t k = size_t(std::find(rows.begin(), rows.end(), hit->row) - rows.begin());
    if (k >= voids_->labels.size()) return;
    const QString text = QString::fromStdString(voids_->labels[k]);
    const QFontMetrics fm(p.font());
    const double tw = fm.horizontalAdvance(text) + 10, th = fm.height() + 4;
    const double bx = std::min(std::max(4.0, hit->cx + 0.71 * r + 4), width() - tw - 4);
    const double by = std::min(std::max(4.0, hit->cy - 0.71 * r - th - 2), height() - th - 4);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawRoundedRect(QRectF(bx, by, tw, th), 3, 3);
    p.setPen(kSelected);
    p.drawText(QRectF(bx + 5, by + 2, tw, th), Qt::AlignLeft | Qt::AlignTop, text);
}

void View3D::draw_triad(QPainter& p) {
    const auto R = cam.R();
    const double ox = 36.0, oy = height() - 36.0, L = 24.0;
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

void View3D::draw_scale(QPainter& p) {
    const double span = width() / cam.scale;
    const double length = explore::nice_length(span);
    const double px = length * cam.scale;
    if (!(8 <= px && px <= width() - 40)) return;
    const QFontMetrics fm(p.font());
    QString label = QString("%1 %2").arg(length).arg(unit);
    if (cam.perspective) {
        const auto eye = cam.eye();
        bool inside = has_window_;
        for (int a = 0; a < 3; a++) inside = inside && eye[size_t(a)] >= lo_[size_t(a)] && eye[size_t(a)] <= hi_[size_t(a)];
        if (inside) {
            label += QString(" at %1 %2 ahead").arg(cam.distance(), 0, 'g', 3).arg(unit);
        } else {
            label += " at the centre";
        }
    }
    const double lw = std::max(px, double(fm.horizontalAdvance(label)));
    const double bx = width() - 14 - lw, by = height() - 14;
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
        sized();
        cam.zoom(std::pow(2.0, steps / 4.0), e->position().x(), e->position().y());
        interacting();
    }
    e->accept();
}

bool View3D::event(QEvent* e) {
    if (e->type() == QEvent::NativeGesture) {
        auto* g = static_cast<QNativeGestureEvent*>(e);
        if (g->gestureType() == Qt::ZoomNativeGesture) {
            if (const double factor = 1.0 + g->value(); factor > 0) {
                sized();
                cam.zoom(factor, g->position().x(), g->position().y());
                interacting();
            }
            return true;
        }
    }
    return QWidget::event(e);
}

void View3D::leaveEvent(QEvent*) {
    if (on_hover) on_hover(-1.0, -1.0);
}

void View3D::resizeEvent(QResizeEvent* e) {
    QWidget::resizeEvent(e);
    if (VolumeGpu* g = VolumeGpu::get(); g && prep_ && g->ready(prep_->key)) interacting();
}

void View3D::interacting() {
    fast_ = true;
    settle_.start();
    update();
}

}  // namespace lamina::app
