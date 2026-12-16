// lamina-app --volume-check: the GPU's ray-march against the CPU's reference (volume_rhi.h)
#include <QImage>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>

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
    for (const auto& c : req.as_object().at("cubes").as_array()) {
        try {
            cubes.push_back(one_cube(*gpu, c.as_object(), i++));
        } catch (const std::exception& e) {
            cubes.push_back(json::object{{"error", e.what()}});
        }
    }
    out["cubes"] = cubes;
    std::cout << py_json_dumps(out) << std::endl;
    VolumeGpu::shut();
    return 0;
}

}  // namespace lamina::app
