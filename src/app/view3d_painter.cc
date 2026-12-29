// The thread that draws the 3D view's pictures (view3d_painter.h).
#include "view3d_painter.h"

#include <QMetaObject>
#include <QObject>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

#include "metal_pool.h"
#include "volume_rhi.h"

namespace lamina::app {

namespace vol = explore::vol;
namespace scene = explore::scene;

namespace {
constexpr double kFastScale = 0.5;           // a turning picture on the CPU, and the GPU's first: this size of the widget
constexpr double kTurnBudgetMs = 20.0;       // the GPU: a turning frame's drawing, at most
constexpr double kSharpBudgetMs = 250.0;     // the GPU: a preset's settled picture at twice the screen's pixels, at most
constexpr double kUploadS = 0.03;            // the GPU: a volume on its way there, at a time
constexpr int kQuickLayers = 4;              // the CPU's turning picture of a preset: its surfaces per pixel
constexpr auto kWait = std::chrono::milliseconds(3);           // for the volume's blocks, made on another thread

// a preset's fog: the background
std::array<float, 3> back() { return {float(kBack3D.red()) / 255.f, float(kBack3D.green()) / 255.f, float(kBack3D.blue()) / 255.f}; }

QImage to_image(const std::vector<float>& px, int w, int h) {
    QImage img(w, h, QImage::Format_RGBA8888_Premultiplied);
    for (int y = 0; y < h; y++) {
        uchar* row = img.scanLine(y);
        const float* s = &px[size_t(y) * size_t(w) * 4];
        for (int i = 0; i < w * 4; i++) row[i] = uchar(std::lround(std::clamp(s[i], 0.0f, 1.0f) * 255.0f));
    }
    return img;
}

int pixels(int side, double k) { return std::max(1, int(std::lround(side * k))); }

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return 1e3 * std::chrono::duration<double>(Clock::now() - t).count(); }
}  // namespace

struct Painter3D::Now {                      // a picture waited for
    Ask3D ask;
    int keep_w = 0, keep_h = 0;
    QImage img;
    bool done = false;
};

struct Painter3D::Impl {
    using Asked = std::shared_ptr<const Ask3D>;
    QObject* to;
    std::function<void(Frame3D)> on_frame;
    std::function<void()> on_changed;

    mutable std::mutex m;
    std::condition_variable cv, now_cv;
    Asked ask;                               // the newest
    bool todo = false;                       // ... still to be drawn
    Now* now = nullptr;
    bool quit = false, dropped = false, warm = false, warm_presets = false;
    std::optional<Frame3D> out;              // drawn, not taken yet
    How said;
    vol::Progress running;                   // its cancel: the settled picture under way is of a view gone by
    std::thread thread;

    // ---- the thread's own from here
    struct Raw {                             // the volume's last picture
        std::string view;
        bool fast = false, settled = false, cpu = false;
        int level = 0;                       // 0 none, 1 the coarse cube's, 2 the half cube's, 3 the picture asked for
        QImage img;
        double ms = 0;
    } raw;
    bool uploading = false;
    double turn_scale = 0.5;
    std::string note;                        // why the CPU draws
    const vol::MarchTable* table_sent = nullptr;
    std::shared_ptr<const vol::MarchTable> table_kept;
    std::shared_ptr<const vol::Surfaces> surfaces_sent;
    std::shared_ptr<const scene::Scene> shapes_sent;
    bool sent = false;
    std::pair<std::shared_ptr<const scene::Scene>, std::string> not_on_gpu;       // shapes the GPU could not draw, and why
    const void* timed = nullptr;             // the shapes whose frames are timed (not the first)
    bool sharp_fits = false;                 // a preset's settled picture is quick at twice the screen's pixels
    std::weak_ptr<const vol::Prepared> blocks_of;            // the volume that these are of
    std::shared_ptr<const std::vector<uint8_t>> quick_blocks, fine_blocks;
    bool quick_masked = false;

    template <class F>
    void post(F f) {
        std::lock_guard<std::mutex> l(m);
        if (to) QMetaObject::invokeMethod(to, std::move(f), Qt::QueuedConnection);
    }

    // ------------------------------------------------------------------------------------------- what is told
    void tell(VolumeGpu* g, const std::string& ready = "") {
        How h;
        h.known = true;
        if (g) h.gpu = g->backend() + ", " + g->device(), h.bytes = g->held_bytes();
        h.why = note.empty() && !g ? VolumeGpu::why_not() : note;
        h.ready = ready;
        bool changed;
        {
            std::lock_guard<std::mutex> l(m);
            changed = !said.known || h.gpu != said.gpu || h.why != said.why;
            said = h;
        }
        if (changed) post([this] { on_changed(); });
    }

    // the view with 'img' in it, of the newest marks asked for on this view
    Asked deliver(const Asked& a, const QImage& img, bool settled, double ms) {
        Asked n = a;
        {
            std::lock_guard<std::mutex> l(m);
            if (ask && ask->view == a->view && ask->look.fast == a->look.fast) n = ask;
        }
        Frame3D f;
        f.look = n->look;
        const auto& cam = f.look.cam;
        f.img = QImage(pixels(cam.width, f.look.ratio), pixels(cam.height, f.look.ratio), QImage::Format_RGB32);
        f.img.setDevicePixelRatio(f.look.ratio);
        f.img.fill(kBack3D);
        {
            QPainter p(&f.img);
            f.placed = draw3d(p, f.look, img);
        }
        f.view = n->view, f.marks = n->marks, f.prep = n->prep.get();
        f.settled = settled, f.ms = ms;
        bool first;
        {
            std::lock_guard<std::mutex> l(m);
            first = !out;
            out = std::move(f);
        }
        if (first)
            post([this] {
                std::optional<Frame3D> got;
                {
                    std::lock_guard<std::mutex> l(m);
                    got.swap(out);
                }
                if (got) on_frame(std::move(*got));
            });
        return n;
    }
    void ended(const Asked& a) {             // a, or the ask whose marks it was delivered with, is drawn
        std::lock_guard<std::mutex> l(m);
        if (ask == a) todo = false;
    }
    void keep(const Ask3D& a, int level, QImage img, double ms, bool cpu) {
        raw = Raw{a.view, a.look.fast, level == 3 && !a.look.fast, cpu, level, std::move(img), ms};
    }

    // -------------------------------------------------------------------------------------------------- the CPU
    void blocks_for(const Ask3D& a) {
        if (blocks_of.lock() == a.prep) return;
        quick_blocks.reset(), fine_blocks.reset();
        blocks_of = a.prep;
    }
    // the coarse cube (at most volume3d's kCoarseMax a side) on a picture kFastScale of the widget
    QImage quick(const Ask3D& a) {
        blocks_for(a);
        const auto& prep = *a.prep;
        const bool coarse = prep.coarse != nullptr;
        const auto& q = coarse ? *prep.coarse : *prep.q;
        const auto shape = coarse ? prep.coarse_shape : prep.shape;
        if (!quick_blocks) {
            std::array<int64_t, 3> nb{};
            quick_blocks = std::make_shared<std::vector<uint8_t>>(vol::occupancy(q.data(), shape, nb));
            quick_masked = std::find(q.begin(), q.end(), uint8_t(0)) != q.end();
        }
        const auto& s = a.look;
        const int w = pixels(s.cam.width, kFastScale), h = pixels(s.cam.height, kFastScale);
        const auto p = vol::march_params(s.cam, s.lo, s.hi, shape, w, h, *a.table, quick_masked, a.shade, false, a.surfaces.get());
        const auto* region = a.surfaces && !a.surfaces->region.empty() ? &a.surfaces->region : nullptr;
        return to_image(a.shapes ? scene::draw_cpu(*a.shapes, {q.data(), quick_blocks.get(), a.table.get()}, p,
                                                   scene::view_of(s.cam, *a.shapes, w, h, back()), w, h, true, kQuickLayers)
                                 : vol::raymarch_cpu(q.data(), *quick_blocks, *a.table, p, w, h, nullptr, region),
                        w, h);
    }
    // the cube itself, k picture pixels per widget pixel
    QImage fine(const Ask3D& a, double k, vol::Progress* progress) {
        blocks_for(a);
        const auto& prep = *a.prep;
        const auto& s = a.look;
        const int w = pixels(s.cam.width, k), h = pixels(s.cam.height, k);
        const auto p = vol::march_params(s.cam, s.lo, s.hi, prep.shape, w, h, *a.table, !prep.counts.empty() && prep.counts[0] > 0,
                                         a.shade, false, a.surfaces.get());
        if (!fine_blocks) {
            std::array<int64_t, 3> nb{};
            fine_blocks = std::make_shared<std::vector<uint8_t>>(vol::occupancy(prep.q->data(), prep.shape, nb));
        }
        const auto* region = a.surfaces && !a.surfaces->region.empty() ? &a.surfaces->region : nullptr;
        return to_image(a.shapes ? scene::draw_cpu(*a.shapes, {prep.q->data(), fine_blocks.get(), a.table.get()}, p,
                                                   scene::view_of(s.cam, *a.shapes, w, h, back()), w, h, false, 0, progress)
                                 : vol::raymarch_cpu(prep.q->data(), *fine_blocks, *a.table, p, w, h, progress, region),
                        w, h);
    }

    // -------------------------------------------------------------------------------------------------- the GPU
    // the processor draws instead: why goes to the log, once
    void cpu_draws(const std::string& why) {
        if (note.empty()) std::fprintf(stderr, "3D view: the CPU draws the volume (%s)\n", why.c_str());
        note = why;
    }
    void gpu_failed(const std::string& why) {
        std::fprintf(stderr, "3D view: the GPU stopped drawing the volume (%s); the CPU draws it\n", why.c_str());
        VolumeGpu::give_up(why);
        note = why;
        sent = uploading = false;
        raw = {};
        tell(nullptr);
    }
    // the GPU where it can draw this ask, its volume on it or on its way there; null: the CPU draws
    VolumeGpu* gpu_for(const Ask3D& a) {
        VolumeGpu* g = VolumeGpu::get();
        if (!g) {
            cpu_draws(VolumeGpu::why_not());
        } else if (!g->fits(a.prep->shape)) {
            cpu_draws("the volume is larger than the GPU's " + std::to_string(g->max_side()) + "³ textures");
            g = nullptr;
        } else if (a.shapes && a.shapes == not_on_gpu.first) {
            note = not_on_gpu.second;
            g = nullptr;
        } else {
            note.clear();
            send(*g, a);
        }
        if (!g || !said.known || said.why != note) tell(VolumeGpu::get());
        return g;
    }
    void send(VolumeGpu& g, const Ask3D& a) {
        if (!sent || table_sent != a.table.get()) g.set_table(*a.table), table_kept = a.table, table_sent = a.table.get();
        if (!sent || surfaces_sent != a.surfaces) g.set_surfaces(a.surfaces ? *a.surfaces : vol::Surfaces{}), surfaces_sent = a.surfaces;
        if (!sent || shapes_sent != a.shapes) {
            g.set_scene(a.shapes);
            shapes_sent = a.shapes;
            timed = nullptr;
        }
        sent = true;
        if (g.key() != a.prep->key) {
            g.begin_upload(a.prep);
            uploading = true;
        }
    }
    void load(VolumeGpu& g, bool saving = false) {
        const auto t0 = Clock::now();
        uploading = !g.upload_step(kUploadS);
        tell(&g, g.ready(g.key()) ? g.key() : "");
        if (uploading && ms_since(t0) < 1.0) {           // (its blocks and its half are still being made)
            std::unique_lock<std::mutex> l(m);
            cv.wait_for(l, kWait, [&] { return quit || (now && !saving); });
        }
    }

    // the GPU's picture; 'stop': given up (Cancelled) once raised. Null: the shapes are not for this GPU, 'note' says why
    // 'first': shown the picture there is before it is made sharper
    QImage gpu_picture(VolumeGpu& g, const Ask3D& a, bool saving, const std::atomic<bool>* stop, double& ms,
                       const std::function<void(const QImage&)>& first = nullptr) {
        const auto& s = a.look;
        const bool fast = s.fast, half = fast && g.ready(a.prep->key, true);
        const double screen = s.ratio;
        double scale = fast ? std::min(turn_scale, screen) : a.sharp;
        const bool try_sharp = a.shapes && !fast && !sharp_fits && !saving && scale > screen;
        if (try_sharp) scale = screen;       // a preset: sharper than the screen only where that is quick
        auto draw = [&](double k, const std::atomic<bool>* until) {
            const int w = pixels(s.cam.width, k), h = pixels(s.cam.height, k);
            return a.shapes ? g.render_scene(s.cam, s.lo, s.hi, w, h, half, a.shade, false, back(), fast, 0, until)
                            : g.render(s.cam, s.lo, s.hi, w, h, half, a.shade, false, until);
        };
        QImage img;
        while (true) {
            try {
                img = draw(scale, stop);
                break;
            } catch (const PresetFailed& e) {            // no room for a picture this large, or not at all
                const double least = saving ? a.cpu_sharp : screen;
                if (scale > least) scale = std::max(least, scale / 2);
                else {
                    not_on_gpu = {a.shapes, e.what()};
                    note = e.what();
                    tell(&g);
                    return {};
                }
            }
        }
        if (try_sharp && first) first(img);
        if (try_sharp && timed != a.shapes.get()) {      // (a scene's first frame also makes the shaders and sends the shapes)
            img = draw(scale, stop);
            timed = a.shapes.get();
        }
        if (try_sharp && g.last_ms() * std::pow(a.sharp / scale, 2) < kSharpBudgetMs) {
            try {
                img = draw(a.sharp, stop);
                sharp_fits = true;
            } catch (const PresetFailed&) {              // (no room: the one above)
            }
        }
        if (a.shapes && !fast && !saving && g.last_ms() > 1.5 * kSharpBudgetMs) sharp_fits = false;
        ms = g.last_ms();
        if (fast) {                                      // the turning frames kept within the budget
            if (ms > kTurnBudgetMs * 1.2) turn_scale = std::max(0.25, turn_scale * 0.8);
            else if (ms < kTurnBudgetMs * 0.5) turn_scale = std::min(screen, turn_scale * 1.15);
        }
        return img;
    }

    // ------------------------------------------------------------------------------------------------- the asks
    // one step toward the picture of 'a': a coarse one first where the whole takes a while
    void step(const Asked& a) {
        const bool fast = a->look.fast;
        if (!a->prep) {                                  // the planes, drawn as they are
            ended(deliver(a, QImage(), true, 0));
            return;
        }
        if (raw.view != a->view || raw.fast != fast) raw.level = 0;
        if (raw.level == 3) {                            // the same picture, other marks over it
            ended(deliver(a, raw.img, raw.settled, raw.ms));
            return;
        }
        auto show = [&](int level, QImage img, double ms, bool cpu) {
            keep(*a, level, std::move(img), ms, cpu);
            const Asked n = deliver(a, raw.img, raw.settled, ms);
            if (level == 3) ended(n);
        };
        if (VolumeGpu* g = gpu_for(*a)) {
            try {
                if (g->ready(a->prep->key)) {
                    double ms = 0;
                    const QImage img = gpu_picture(*g, *a, false, fast ? nullptr : &running.cancel, ms,
                                                   [&](const QImage& i) { show(2, i, g->last_ms(), false); });
                    if (!img.isNull()) show(3, img, ms, false);
                    return;                              // (null: the CPU, at the next step)
                }
                const bool half = g->ready(a->prep->key, true);
                if (raw.level < (half ? 2 : 1)) {
                    const auto t0 = Clock::now();
                    if (half && !a->shapes) {
                        const auto& s = a->look;
                        const double k = fast ? std::min(turn_scale, s.ratio) : s.ratio;
                        show(fast ? 3 : 2, g->render(s.cam, s.lo, s.hi, pixels(s.cam.width, k), pixels(s.cam.height, k), true, a->shade,
                                                     false), ms_since(t0), false);
                    } else if (raw.level < 1 && !a->shapes) {        // (shapes take the CPU seconds, the GPU has them in a moment)
                        show(fast ? 3 : 1, quick(*a), ms_since(t0), true);
                    }
                }
                load(*g);
            } catch (const lamina::Cancelled&) {
            } catch (const std::exception& e) {
                gpu_failed(e.what());
            }
            return;
        }
        const auto t0 = Clock::now();
        if (fast || raw.level < 1) {
            show(fast ? 3 : 1, quick(*a), ms_since(t0), true);
            return;
        }
        try {
            QImage img = fine(*a, a->cpu_sharp, &running);
            show(3, std::move(img), ms_since(t0), true);
        } catch (const lamina::Cancelled&) {
        }
    }

    // a file's picture: the settled one, whatever it takes
    QImage saved(const Now& n) {
        const Ask3D& a = n.ask;
        if (VolumeGpu* g = gpu_for(a)) {
            try {
                while (!g->ready(a.prep->key)) load(*g, true);
                double ms = 0;
                const QImage img = gpu_picture(*g, a, true, nullptr, ms);
                if (a.shapes) g->shrink_scene(n.keep_w, n.keep_h);
                if (!img.isNull()) return img;
            } catch (const std::exception& e) {
                gpu_failed(e.what());
            }
        }
        if (raw.cpu && raw.settled && raw.view == a.view) return raw.img;
        return fine(a, a.cpu_sharp, nullptr);
    }

    void loop() {
        while (true) {
            Asked a;
            Now* n = nullptr;
            bool drop = false, shaders = false, presets = false;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [this] { return quit || now || dropped || todo || uploading || warm || warm_presets; });
                if (quit) break;
                running.cancel = false;
                if (dropped) dropped = false, drop = true;
                else if (now) n = now;
                else if (todo) a = ask;
                else if (!uploading) shaders = std::exchange(warm, false), presets = !shaders;
            }
            const MetalPool pool;
            try {
                if (drop) {
                    raw = {}, uploading = false;
                    blocks_of.reset(), quick_blocks.reset(), fine_blocks.reset();
                    not_on_gpu = {};
                    if (sent)
                        if (VolumeGpu* g = VolumeGpu::get()) {
                            g->forget();
                            g->set_scene(nullptr), shapes_sent.reset();
                            tell(g);
                        }
                } else if (n) {
                    QImage img;
                    try {
                        img = saved(*n);
                    } catch (const std::exception&) {
                    }
                    {
                        std::lock_guard<std::mutex> l(m);
                        n->img = img, n->done = true, now = nullptr;
                    }
                    now_cv.notify_all();
                } else if (a) {
                    step(a);
                } else if (shaders) {
                    VolumeGpu* g = VolumeGpu::get();
                    if (!g) cpu_draws(VolumeGpu::why_not());
                    tell(g);
                } else if (presets) {
                    VolumeGpu* g = VolumeGpu::get();
                    if (!g || !g->warm_scene()) {
                        std::lock_guard<std::mutex> l(m);
                        warm_presets = false;
                    }
                } else if (VolumeGpu* g = VolumeGpu::get(); g && uploading) {
                    try {
                        load(*g);
                    } catch (const std::exception& e) {
                        gpu_failed(e.what());
                    }
                } else {
                    uploading = false;
                }
            } catch (const std::exception& e) {          // (no memory for a picture: this one is left out)
                std::fprintf(stderr, "3D view: a picture was not drawn (%s)\n", e.what());
                if (a) ended(a);
                if (presets) {                           // (its shaders do not build here)
                    std::lock_guard<std::mutex> l(m);
                    warm_presets = false;
                }
            }
        }
        const MetalPool pool;
        VolumeGpu::let_go();
    }
};

Painter3D::Painter3D(QObject* to, std::function<void(Frame3D)> frame, std::function<void()> changed) : d(std::make_unique<Impl>()) {
    d->to = to, d->on_frame = std::move(frame), d->on_changed = std::move(changed);
    d->thread = std::thread([this] { d->loop(); });
}

Painter3D::~Painter3D() {
    {
        std::lock_guard<std::mutex> l(d->m);
        d->quit = true;
        d->running.cancel = true;
    }
    d->cv.notify_all();
    d->thread.join();
}

// what the GPU needs of the window's thread, before the first volume (the planes need no GPU)
void Painter3D::prepare() {
    if (!std::exchange(prepared_, true)) VolumeGpu::prepare();
}

void Painter3D::ask(Ask3D a) {
    if (a.prep) prepare();
    {
        std::lock_guard<std::mutex> l(d->m);
        if (!d->ask || d->ask->view != a.view || d->ask->look.fast != a.look.fast) d->running.cancel = true;
        d->ask = std::make_shared<const Ask3D>(std::move(a));
        d->todo = true;
    }
    d->cv.notify_all();
}

QImage Painter3D::picture_now(Ask3D a, int keep_w, int keep_h) {
    Now n{std::move(a), keep_w, keep_h, {}, false};
    std::unique_lock<std::mutex> l(d->m);
    d->now_cv.wait(l, [&] { return !d->now; });      // (another file's)
    d->running.cancel = true;                // (what it was drawing is begun again after this)
    d->now = &n;
    d->cv.notify_all();
    d->now_cv.wait(l, [&] { return n.done; });
    return n.img;
}

void Painter3D::left() {
    std::lock_guard<std::mutex> l(d->m);
    d->to = nullptr;
}

void Painter3D::warm(bool presets) {
    prepare();
    {
        std::lock_guard<std::mutex> l(d->m);
        if (!d->said.known) d->warm = true;
        if (presets) d->warm_presets = true;
    }
    d->cv.notify_all();
}

void Painter3D::drop() {
    {
        std::lock_guard<std::mutex> l(d->m);
        d->ask.reset();
        d->todo = false;
        d->out.reset();
        d->dropped = true;
        d->running.cancel = true;
    }
    d->cv.notify_all();
}

Painter3D::How Painter3D::how() const {
    std::lock_guard<std::mutex> l(d->m);
    return d->said;
}

}  // namespace lamina::app
