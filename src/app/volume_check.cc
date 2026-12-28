// lamina-app --volume-check: the GPU's ray-march against the CPU's reference (volume_rhi.h)
#include <QImage>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>

#include "../analysis/presets3d.h"
#include "../analysis/util.h"
#include "volume_rhi.h"

namespace lamina::app {

namespace {
namespace json = boost::json;
namespace vol = explore::vol;

double num(const json::value& v) {
    if (v.is_string()) {                     // the tests' NaN / infinities
        const std::string s(v.as_string());
        return s == "nan" ? NAN : s == "-inf" ? -INFINITY : s == "inf" ? INFINITY : std::stod(s);
    }
    return v.is_double() ? v.as_double() : v.is_int64() ? double(v.as_int64()) : double(v.as_uint64());
}
view3d::V3 vec3(const json::value& v) {
    const auto& a = v.as_array();
    return {num(a[0]), num(a[1]), num(a[2])};
}
view3d::Camera camera(const json::object& c) {
    view3d::Camera cam;
    if (const auto* t = c.if_contains("target")) cam.target = vec3(*t);
    if (const auto* t = c.if_contains("scale")) cam.scale = num(*t);
    if (const auto* t = c.if_contains("yaw")) cam.yaw = num(*t);
    if (const auto* t = c.if_contains("pitch")) cam.pitch = num(*t);
    if (const auto* t = c.if_contains("width")) cam.width = int(num(*t));
    if (const auto* t = c.if_contains("height")) cam.height = int(num(*t));
    if (const auto* t = c.if_contains("perspective")) cam.perspective = t->as_bool();
    return cam;
}
bool flag(const json::object& o, const char* k) {
    const json::value* v = o.if_contains(k);
    return v && v->is_bool() && v->as_bool();
}
double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// drawn in strips the picture is 'whole' byte for byte, also after one that was given up
template <class Draw>
bool same_in_strips(const QImage& whole, Draw&& draw) {
    std::atomic<bool> stop{false};
    const bool same = draw(&stop) == whole;
    stop = true;
    try {
        draw(&stop);
    } catch (const vol::Cancelled&) {
    }
    stop = false;
    return same && draw(&stop) == whole;
}

json::object one_cube(VolumeGpu& gpu, const json::object& c, int index) {
    std::array<int64_t, 3> shape{};
    for (int k = 0; k < 3; k++) shape[size_t(k)] = int64_t(num(c.at("shape").as_array()[size_t(k)]));
    auto q = std::make_shared<std::vector<uint8_t>>(size_t(shape[0] * shape[1] * shape[2]));
    {
        const std::string path(c.at("q").as_string());
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(q->data()), std::streamsize(q->size()));
        if (!f) throw std::runtime_error("cannot read " + path);
    }
    auto p = std::make_shared<vol::Prepared>();
    p->q = q;
    p->shape = shape;
    for (const auto& v : c.at("levels").as_array()) p->levels.push_back(num(v));
    p->qrange = {p->levels.size() > 1 ? p->levels[1] : 0.0, p->levels.empty() ? 1.0 : p->levels.back()};
    p->counts.assign(vol::kLevels, 0);
    for (uint8_t l : *q) p->counts[l]++;
    p->log = flag(c, "log");
    p->key = "check " + std::to_string(index);
    std::vector<std::array<uint8_t, 3>> cols;
    for (const auto& e : c.at("colours").as_array())
        cols.push_back({uint8_t(num(e.as_array()[0])), uint8_t(num(e.as_array()[1])), uint8_t(num(e.as_array()[2]))});
    const auto table = vol::march_table(p->levels, num(c.at("range").as_array()[0]), num(c.at("range").as_array()[1]),
                                        num(c.at("opacity")), cols, flag(c, "symmetric"));
    gpu.set_table(table);
    // choice 49-50: {"surfaces": [{level, rgb, alpha}], "region": {blocks: [0/1 ...], nb, f}}
    vol::Surfaces sf;
    sf.full_shape = shape;
    if (const auto* sv = c.if_contains("surfaces"))
        for (const auto& e : sv->as_array()) {
            const auto& o = e.as_object();
            vol::Surface S;
            S.level = float(num(o.at("level")));
            for (int k = 0; k < 3; k++) S.rgb[k] = float(num(o.at("rgb").as_array()[size_t(k)]));
            S.alpha = float(num(o.at("alpha")));
            sf.list.push_back(S);
        }
    if (const auto* rv = c.if_contains("region")) {
        const auto& o = rv->as_object();
        for (const auto& b : o.at("blocks").as_array()) sf.region.push_back(uint8_t(num(b) != 0));
        for (int k = 0; k < 3; k++) sf.region_nb[size_t(k)] = int64_t(num(o.at("nb").as_array()[size_t(k)]));
        sf.region_f = num(o.at("f"));
    }
    gpu.set_surfaces(sf);
    const auto t0 = std::chrono::steady_clock::now();
    gpu.begin_upload(p);
    while (!gpu.upload_step(0.05)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    json::object out{{"upload_s", seconds_since(t0)}, {"held", gpu.held_bytes()}};
    const auto lo = vec3(c.at("lo")), hi = vec3(c.at("hi"));
    json::array views;
    for (const auto& vv : c.at("views").as_array()) {
        const auto& v = vv.as_object();
        const auto cam = camera(v.at("cam").as_object());
        const int w = int(num(v.at("width"))), h = int(num(v.at("height")));
        const bool half = flag(v, "half");
        const QImage img = gpu.render(cam, lo, hi, w, h, half, flag(v, "shade"), flag(v, "jitter"));
        const double gpu_ms = gpu.last_ms();
        const auto mp = gpu.last_params();
        const bool strips = flag(v, "strips");
        const bool same = strips && same_in_strips(img, [&](const std::atomic<bool>* stop) {
            return gpu.render(cam, lo, hi, w, h, half, flag(v, "shade"), flag(v, "jitter"), stop);
        });
        const auto t1 = std::chrono::steady_clock::now();
        const auto ref = vol::raymarch_cpu(gpu.levels_of(half && gpu.ready(p->key, true))->data(),
                                           *gpu.blocks_of(half && gpu.ready(p->key, true)), table, mp, w, h, nullptr,
                                           &sf.region);
        const double cpu_ms = 1e3 * seconds_since(t1);
        double most = 0, sum = 0, gpu_alpha = 0, cpu_alpha = 0;
        int64_t over2 = 0, over24 = 0;
        for (int y = 0; y < h; y++) {
            const uchar* row = img.constScanLine(y);
            for (int x = 0; x < w; x++)
                for (int k = 0; k < 4; k++) {
                    const double g = row[4 * x + k], r = 255.0 * ref[(size_t(y) * size_t(w) + size_t(x)) * 4 + size_t(k)];
                    const double dd = std::abs(g - r);
                    most = std::max(most, dd), sum += dd;
                    over2 += dd > 2.0, over24 += dd > 24.0;
                    if (k == 3) gpu_alpha += g / 255.0, cpu_alpha += r / 255.0;
                }
        }
        const double n = double(w) * h * 4;
        json::object o{{"gpu_ms", gpu_ms}, {"cpu_ms", cpu_ms}, {"max", most}, {"mean", sum / n},
                       {"over2", double(over2) / n}, {"over24", double(over24) / n}, {"gpu_alpha", gpu_alpha / (double(w) * h)},
                       {"cpu_alpha", cpu_alpha / (double(w) * h)}, {"step", mp.step}, {"k", mp.k},
                       {"shape", json::array{mp.shape[0], mp.shape[1], mp.shape[2]}}, {"masked", mp.masked},
                       {"clear", json::array{mp.c0, mp.c1}}};
        if (strips) o["strips_same"] = same;
        if (mp.debug) {                          // LAMINA_MARCH_DEBUG: where the two marches' counts differ
            int64_t det_less = 0, det_more = 0, drop_less = 0, drop_more = 0, smp_diff = 0;
            json::array ex;
            for (int y = 0; y < h; y++) {
                const uchar* row = img.constScanLine(y);
                for (int x = 0; x < w; x++) {
                    int G[3], C[3];
                    for (int k = 0; k < 3; k++)
                        G[k] = row[4 * x + k],
                        C[k] = int(std::lround(255.0 * ref[(size_t(y) * size_t(w) + size_t(x)) * 4 + size_t(k)]));
                    det_less += G[0] < C[0], det_more += G[0] > C[0], drop_less += G[1] < C[1], drop_more += G[1] > C[1];
                    smp_diff += G[2] != C[2];
                    if ((G[0] != C[0] || G[1] != C[1]) && ex.size() < 16)
                        ex.push_back(json::array{x, y, G[0], G[1], G[2], C[0], C[1], C[2]});
                }
            }
            o["debug"] = json::object{{"det_less", det_less}, {"det_more", det_more}, {"drop_less", drop_less},
                                      {"drop_more", drop_more}, {"samples_differ", smp_diff},
                                      {"examples_x_y_gpu3_cpu3", ex}};
        }
        if (const auto* path = v.if_contains("out"); path && path->is_string()) {
            const std::string s(path->as_string());
            std::ofstream f(s, std::ios::binary);
            for (int y = 0; y < h; y++) f.write(reinterpret_cast<const char*>(img.constScanLine(y)), std::streamsize(w) * 4);
            std::ofstream g(s + ".cpu", std::ios::binary);
            g.write(reinterpret_cast<const char*>(ref.data()), std::streamsize(ref.size() * 4));
        }
        views.push_back(o);
    }
    out["views"] = views;
    return out;
}
// a preset (presets3d.h) on the GPU against draw_cpu: request_of's numbers and {root, output, cam, cam_before, fit, width, height,
// back, quick, half, layers, out}
json::object one_scene(VolumeGpu& gpu, const json::object& r) {
    namespace ps = explore::presets;
    namespace scene = explore::scene;
    std::shared_ptr<const explore::OutputSet> o;
    for (const auto& [title, p] : explore::find_outputs(std::string(r.at("root").as_string()), {}))
        if (p->root == std::string(r.at("output").as_string())) o = p;
    if (!o) throw std::runtime_error("no such output");
    const auto q = ps::request_of(r, o);
    const auto b = ps::build(q);
    const auto& p = *b->volume;
    auto cam = camera(r.at("cam").as_object());
    const bool finds = ps::find(q.id)->finds;    // (its own window)
    if (r.contains("fit")) cam.fit(finds ? p.lo : q.lo, finds ? p.hi : q.hi, num(r.at("fit")));
    const int w = int(num(r.at("width"))), h = int(num(r.at("height"))), layers = r.contains("layers") ? int(num(r.at("layers"))) : 14;
    std::array<float, 3> back{0, 0, 0};
    for (size_t k = 0; k < 3 && r.contains("back"); k++) back[k] = float(num(r.at("back").as_array()[k]));
    const auto table = vol::march_table(p.levels, b->look.lo, b->look.hi, b->look.opacity, b->look.colours, false, b->look.gamma);
    gpu.set_table(table);
    gpu.set_scene(b->scene);
    if (gpu.key() != p.key || !gpu.ready(p.key)) {
        gpu.begin_upload(b->volume);
        while (!gpu.upload_step(0.05)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const bool half = flag(r, "half") && gpu.ready(p.key, true), quick = flag(r, "quick");
    if (r.contains("cam_before"))                // (another camera first: every pass has to take the new one)
        gpu.render_scene(camera(r.at("cam_before").as_object()), p.lo, p.hi, w, h, half, b->look.shade, false, back, quick, layers);
    QImage img = gpu.render_scene(cam, p.lo, p.hi, w, h, half, b->look.shade, flag(r, "jitter"), back, quick, layers);
    const double first_ms = gpu.last_ms();
    // (a smaller one between, as while the view turns: the pictures change size and back)
    gpu.render_scene(cam, p.lo, p.hi, std::max(1, w / 2), std::max(1, h / 2), gpu.ready(p.key, true), b->look.shade, false, back, true);
    const double turn_ms = gpu.last_ms();
    img = gpu.render_scene(cam, p.lo, p.hi, w, h, half, b->look.shade, flag(r, "jitter"), back, quick, layers);
    const double gpu_ms = gpu.last_ms();
    const bool same = same_in_strips(img, [&](const std::atomic<bool>* stop) {
        return gpu.render_scene(cam, p.lo, p.hi, w, h, half, b->look.shade, flag(r, "jitter"), back, quick, layers, stop);
    });
    const auto t1 = std::chrono::steady_clock::now();
    const auto ref = scene::draw_cpu(*b->scene, {gpu.levels_of(half)->data(), gpu.blocks_of(half), &table}, gpu.last_params(),
                                     scene::view_of(cam, *b->scene, w, h, back), w, h, quick, layers);
    const double cpu_ms = 1e3 * seconds_since(t1);
    double most = 0, sum = 0;
    int64_t over2 = 0, over24 = 0;
    for (int y = 0; y < h; y++) {
        const uchar* row = img.constScanLine(y);
        for (int x = 0; x < w * 4; x++) {
            const double d = std::abs(double(row[x]) - 255.0 * double(ref[size_t(y) * size_t(w) * 4 + size_t(x)]));
            most = std::max(most, d), sum += d, over2 += d > 2.0, over24 += d > 24.0;
        }
    }
    const double n = double(w) * h * 4;
    if (r.contains("out")) {
        const std::string to(r.at("out").as_string());
        std::ofstream f(to, std::ios::binary), g(to + ".cpu", std::ios::binary);
        for (int y = 0; y < h; y++) f.write(reinterpret_cast<const char*>(img.constScanLine(y)), std::streamsize(w) * 4);
        g.write(reinterpret_cast<const char*>(ref.data()), std::streamsize(ref.size() * 4));
    }
    return {{"id", q.id}, {"gpu_ms", gpu_ms}, {"first_ms", first_ms}, {"turn_ms", turn_ms}, {"cpu_ms", cpu_ms}, {"max", most}, {"mean", sum / n},
            {"over2", double(over2) / n}, {"over24", double(over24) / n}, {"strips_same", same}};
}
}  // namespace

int volume_check(const std::string& path) {
    std::ifstream f(path);
    const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    const json::value req = parse_json(text);
    VolumeGpu* gpu = VolumeGpu::get();
    json::object out;
    if (!gpu) {
        out["gpu"] = nullptr;
        out["why"] = VolumeGpu::why_not();
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    out["gpu"] = gpu->backend();
    out["device"] = gpu->device();
    out["max_side"] = gpu->max_side();
    json::array cubes;
    int i = 0;
    const auto* list = req.as_object().if_contains("cubes");
    for (const auto& c : list ? list->as_array() : json::array{}) {
        try {
            cubes.push_back(one_cube(*gpu, c.as_object(), i++));
        } catch (const std::exception& e) {
            cubes.push_back(json::object{{"error", e.what()}});
        }
    }
    out["cubes"] = cubes;
    if (const auto* v = req.as_object().if_contains("scenes")) {
        json::array scenes;
        for (const auto& r : v->as_array()) {
            try {
                scenes.push_back(one_scene(*gpu, r.as_object()));
            } catch (const std::exception& e) {
                scenes.push_back(json::object{{"error", e.what()}});
            }
        }
        out["scenes"] = scenes;
    }
    std::cout << py_json_dumps(out) << std::endl;
    VolumeGpu::shut();
    return 0;
}

}  // namespace lamina::app
