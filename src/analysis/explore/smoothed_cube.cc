// A field smoothed in 3D: see smoothed_cube.h.
#include "smoothed_cube.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <optional>
#include <set>

#include "../base/free_later.h"
#include "half_smooth.h"
#include "../base/line_filter.h"
#include "../base/line_sums.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../base/util.h"
#include "../../env_knobs.h"
#include "field_values.h"
#include "gauss3d.h"

namespace lamina::explore {

using namespace grids;

std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const auto derived = o.derived_fields();
    const bool is_derived =
        std::any_of(derived.begin(), derived.end(), [&](const auto& p) { return p.first == name; });
    if (!o.has(name) && !is_derived) return "no map shown";
    if (o.dim != 3) return "2D grid";
    if (hires) return "hi-res slice";
    if (name == "caustic" && fold_exact(o)) return "fold map";
    if (is_class_field(name)) return "class map";
    if (!o.equal_sides()) return "the box is not a cube";
    if (is_derived || (gradient == "mean-field" && o.gradient_family(name, gradient) == "mean" &&
                       o.is_ps() && !o.face_gradient()))
        return "mean-field map";
    return "";
}

namespace {
// is a Gaussian of sigma cells made through half the cells a side (LAMINA_HALF_SMOOTH=0: never)
bool half_smooths(const OutputSet& o, double sigma) {
    return Env::flag("LAMINA_HALF_SMOOTH", true) && HalfSmoothed::fits(o.n, sigma);
}
}  // namespace

double smooth3d_need(const OutputSet& o, const std::string& name, double sigma) {
    const FieldFile* f = o.file(name);
    if (!f) return 0.0;
    if (half_smooths(o, sigma)) {                 // (and a layer of the file on each thread)
        const double layer = cube_kept(f->path) || (f->ncomp == 1 && o.bytes == 4) ? 0.0 : double(o.n) * double(o.n) * f->ncomp * o.bytes;
        return HalfSmoothed::need(o.n, omp_get_max_threads()) + omp_get_max_threads() * layer + 2 * kSmooth3dChunk;
    }
    const double cells = double(o.n) * double(o.n) * double(o.n);
    const double raw = cube_kept(f->path) ? 0.0 : cells * f->ncomp * o.bytes;
    const double values = (f->ncomp > 1 || is_curl_field(name) || o.bytes > 4) ? 8.0 * cells : 0.0;
    return raw + values + 4.0 * cells + 2 * kSmooth3dChunk;
}

std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires, double sigma,
                         int cubes) {
    const std::string why = smooth3d_kind(o, name, gradient, hires);
    if (!why.empty()) return why;
    const double one = half_smooths(o, sigma) ? double(HalfSmoothed::kept_bytes(o.n)) : 4.0 * double(o.n) * double(o.n) * double(o.n);
    if (cubes * one > double(budget_now()))
        return caches().capped ? "not enough memory while a job runs" : "the cube is larger than the memory Explore may use";
    const double need = smooth3d_need(o, name, sigma) + (cubes - 1) * one;
    if (need > 0) {
        const double free_b = available_memory_bytes();
        if (free_b > 0 && need / gb::kMemory > free_b / gb::kMemory - kSmooth3dHeadroomGB)
            return "needs " + gb::memory(need) + ", " + gb::memory(std::max(0.0, free_b - kSmooth3dHeadroomGB * gb::kMemory)) +
                   " is free for it";
    }
    return "";
}

namespace {
std::optional<SmoothKey> smooth_key(const OutputSet& o, const std::string& name, const std::string& component,
                                    double sigma) {
    const FieldFile* f = o.file(name);
    if (!f) return std::nullopt;
    const auto k = cube_key(f->path);
    if (!k) return std::nullopt;
    return SmoothKey{*k, name, component, py_round(sigma, 6), py_round(o.velocity_factor(name), 12)};
}
}  // namespace
bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma) {
    const auto key = smooth_key(o, name, component, sigma);
    if (!key) return false;
    const CachesLock l;
    return std::any_of(caches().smooth.begin(), caches().smooth.end(), [&](const auto& e) { return e.first == *key; });
}

namespace {
// the smoothed cube through half the cells a side, an x-layer at a time from the grid in memory or its file (never the
// whole grid beside it); null when a cell is no finite number
std::shared_ptr<const HalfSmoothed> half_smoothed(const OutputSet& o, const std::string& name, const std::string& component,
                                                  double sigma, const FieldFile& f) {
    const int64_t n = o.n, values = n * n * f.ncomp, bytes = values * o.bytes;
    const Bytes kept = kept_cube(f.path);
    std::optional<ReadFd> file;
    if (!kept) file.emplace(f.path);
    const bool plain = f.ncomp == 1 && !is_curl_field(name);
    auto half = HalfSmoothed::make(n, sigma, o.wraps(), plain ? o.velocity_factor(name) : 1.0,
                                   [&](int64_t i, std::vector<float>& own, std::vector<char>& raw) -> const float* {
        const char* src = kept ? kept->data() + i * bytes : nullptr;
        if (plain && o.bytes == 4) {
            if (src) return reinterpret_cast<const float*>(src);
            own.resize(size_t(n * n));
            file->read(reinterpret_cast<char*>(own.data()), bytes, i * bytes);
            return own.data();
        }
        if (!src) {
            raw.resize(size_t(bytes));
            file->read(raw.data(), bytes, i * bytes);
            src = raw.data();
        }
        own.resize(size_t(n * n));
        if (plain) {
            for (int64_t k = 0; k < n * n; k++) own[size_t(k)] = float(value_at(src, k, o.bytes));
            return own.data();
        }
        const int64_t chunk = int64_t(1) << 15;
        for (int64_t s = 0; s < n * n; s += chunk) {        // a vector's or tensor's component: the map's values first
            const int64_t k = std::min(chunk, n * n - s);
            std::vector<double> part(size_t(k * f.ncomp));
            for (int64_t q = 0; q < k * f.ncomp; q++) part[size_t(q)] = value_at(src, s * f.ncomp + q, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t q = 0; q < k; q++) own[size_t(s + q)] = float(vals[size_t(q)]);
        }
        return own.data();
    });
    check_lost(f.path, kept);
    return half;
}

// ... or every cell of it: the whole grid in memory
std::vector<float> full_smoothed(const OutputSet& o, const std::string& name, const std::string& component, double sigma,
                                 const FieldFile& f) {
    const int64_t n = o.n, cells = n * n * n, nbytes = cells * f.ncomp * o.bytes;
    Bytes raw = cached_cube(f.path, nbytes, std::nullopt);
    if (!raw) raw = std::make_shared<const CubeBytes>(read_bytes(f.path, 0, nbytes));
    std::vector<float> cube(static_cast<size_t>(cells));
    // (the whole-grid conversions on every core, a plane or a chunk each: 1.5-3.5 s of a velocity's first 3D-smoothed
    // 1024^3 map on one thread before; each value is made as before, so the same cube)
    float* const dst = cube.data();
    const char* const src = raw->data();
    if (f.ncomp == 1 && !is_curl_field(name)) {
        const int64_t per = n * n;
        parallel_for(n, 4, [&](int64_t p) {
            for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] = float(value_at(src, i, o.bytes));
        });
        gauss3d(cube, n, n, n, sigma, o.wraps());
        const double factor = o.velocity_factor(name);
        if (factor != 1.0) {
            const float ff = float(factor);
            parallel_for(n, 4, [&](int64_t p) {
                for (int64_t i = p * per; i < (p + 1) * per; i++) dst[i] *= ff;
            });
        }
    } else {                                // a vector's or tensor's component: the map's values first, in chunks
        const int64_t chunk = int64_t(1) << 15;      // (each thread's own arrays: in its cache, not in smooth3d_need's count)
        parallel_for((cells + chunk - 1) / chunk, 1, [&](int64_t c) {
            const int64_t s = c * chunk, k = std::min(chunk, cells - s);
            std::vector<double> part(size_t(k * f.ncomp));
            for (int64_t i = 0; i < k * f.ncomp; i++) part[size_t(i)] = value_at(src, s * f.ncomp + i, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t i = 0; i < k; i++) dst[s + i] = float(vals[size_t(i)]);
        });
        raw.reset();
        gauss3d(cube, n, n, n, sigma, o.wraps());
    }
    return cube;
}

}  // namespace

Smooth grids::smoothed3d(const OutputSet& o, const std::string& name, const std::string& component, double sigma) {
    const FieldFile* f = o.file(name);
    const auto key = smooth_key(o, name, component, sigma);
    if (!f || !key) throw std::runtime_error(unread(f ? f->path : name));
    {
        const CachesLock l;
        for (auto it = caches().smooth.begin(); it != caches().smooth.end(); ++it)
            if (it->first == *key) {
                caches().smooth.splice(caches().smooth.end(), caches().smooth, it);
                return caches().smooth.back().second;
            }
    }
    read_copy(o, *f);
    auto out = std::make_shared<Smooth3d>();
    out->n = o.n;
    if (half_smooths(o, sigma)) out->half = half_smoothed(o, name, component, sigma, *f), out->none = !out->half;
    else out->full = full_smoothed(o, name, component, sigma, *f);
    const int64_t bytes = int64_t(out->size() * sizeof(float));
    const CachesLock l;
    caches().smooth.remove_if([&](const auto& e) {
        return e.first.file.path == key->file.path && !(e.first.file == key->file) && (caches().let_go.push_back(e.second), true);
    });
    if (bytes <= budget_now()) {
        make_room_locked(bytes);
        caches().smooth.emplace_back(*key, out);
    }
    return out;
}

int64_t drop_smoothed3d(const OutputSet* keep) {
    std::set<std::string> files;
    if (keep)
        for (const auto& f : keep->files)
            if (auto k = cube_key(f.path)) files.insert(k->path);
    const CachesLock l;
    int64_t freed = 0;
    std::vector<std::shared_ptr<const void>> gone;
    for (auto it = caches().smooth.begin(); it != caches().smooth.end();)
        if (!files.count(it->first.file.path)) {
            freed += int64_t(it->second->size() * sizeof(float));
            gone.push_back(it->second);
            it = caches().smooth.erase(it);
        } else {
            ++it;
        }
    free_later(gone);
    return freed;
}

}  // namespace lamina::explore
