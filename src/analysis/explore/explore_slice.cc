// One plane of a run's grids as the Explore map shows it: see explore_slice.h.
#include "explore_slice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "../base/cancel.h"
#include "cube_cache.h"
#include "derivative_planes.h"
#include "field_values.h"
#include "../grids/fieldset.h"
#include "grid_planes.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "smoothed_cube.h"
#include "../base/util.h"
#include "whole_loads.h"

namespace lamina::explore {

using namespace grids;

std::vector<std::string> shown_components(const OutputSet& o, const std::string& name) {
    const FieldFile* f = name == "caustic_class" ? o.file(name) : nullptr;
    if (!f) return components(name, o.ncomp(name), o.dim);
    static std::mutex m;
    static std::map<std::string, int64_t> known;         // the flags of a file as it is now
    const std::string key = file_identity(f->path).value_or("");
    std::lock_guard<std::mutex> l(m);
    auto it = known.find(key);
    if (it == known.end()) {
        int64_t flags = 0;
        try {            // (asked for on the window's thread: a stretch in the box's middle, read once for a file, remembered)
            flags = std::llround(remembered_value(f->path, "class-flags", [&]() -> std::optional<double> {
                const int64_t plane = o.n * o.n * f->ncomp, planes = o.dim == 2 ? 1 : o.n, m = std::min<int64_t>(plane, 1 << 20);
                if (const auto now = cube_key(f->path)) check_size(f->path, *now, planes * plane * o.bytes);
                const std::vector<char> b = read_bytes(f->path, (planes / 2 * plane + (plane - m) / 2) * o.bytes, m * o.bytes);
                int64_t all = 0;
                for (int64_t i = 0; i < m; i++)
                    if (const double v = value_at(b.data(), i, o.bytes); std::isfinite(v)) all |= std::llround(v);
                return double(all);
            }, false).value_or(0));
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {                // (the map says so)
        }
        it = known.emplace(key, flags).first;
    }
    std::vector<std::string> out{"class"};
    if (it->second & 64) out.push_back("umbilic");
    if (it->second & 128) out.push_back("cusp");
    if (it->second & 256) out.push_back("swallowtail");
    return out;
}

std::vector<std::string> map_components(const OutputSet& o, const std::string& name) {
    auto out = shown_components(o, name);
    if (shows_vectors(name, o.ncomp(name), o.dim)) out.insert(out.begin(), kVectors);
    return out;
}

namespace {
std::vector<double> fold_plane(const OutputSet& o, int axis, int64_t index) {
    auto get = [&](const char* nm) -> std::optional<std::vector<double>> {
        const FieldFile* f = o.file(nm);
        if (!f) return std::nullopt;
        return raw_plane(o, *f, axis, index);
    };
    const auto mask = get("caustic_class"), streams = get("streams"), hidden = get("hidden_streams");
    const size_t cells = size_t(o.n * o.n);
    std::vector<double> out(cells, 0.0);
    const float tol = 1e-3f;                    // dtfelib.names.STREAM_TOL, compared in float32
#pragma omp parallel for schedule(static) if (cells >= 65536)
    for (size_t i = 0; i < cells; i++) {
        bool f = (float((*streams)[i]) - 1.0f) > tol;
        if (hidden) f = f || (int32_t(std::nearbyint(float((*hidden)[i]))) & 1) != 0;
        if (mask) f = f || ((int64_t((*mask)[i]) & 3) == 3);
        out[i] = f ? 1.0 : 0.0;
    }
    return out;
}


// plane 'index' normal to 'axis' of n^3 values, times 'factor'
void plane_of_cube(const float* v, int64_t n, int axis, int64_t index, double factor, std::vector<double>& out) {
    if (axis < 0 || axis > 2 || index < 0 || index >= n)
        throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
    out.resize(size_t(n * n));
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t a = 0; a < n; a++) {
        double* to = out.data() + a * n;
        if (axis == 2) {
            const float* from = v + a * n * n + index;
            for (int64_t b = 0; b < n; b++) to[b] = double(from[b * n]) * factor;
        } else {
            const float* from = v + (axis == 0 ? index * n + a : a * n + index) * n;
            for (int64_t b = 0; b < n; b++) to[b] = double(from[b]) * factor;
        }
    }
}

// The map's values of float32 cells as a grid file holds them, a plane's row at a time: component_values' numbers, with
// no plane of doubles made first
struct CellRule {
    int64_t n = 0;
    int ncomp = 1, at = 0;                       // the values a cell, the one shown
    bool norm = false, magnitude = false;        // ... or the length of all of them, the shear tensor's magnitude
    double factor = 1.0;
    // nullopt: values that component_values makes in another way (a curl, a trace, the parts of a class, doubles)
    static std::optional<CellRule> of(const OutputSet& o, const std::string& name, const std::string& component, int ncomp) {
        if (o.dim != 3 || o.bytes != 4 || is_curl_field(name) || is_class_part(component)) return std::nullopt;
        CellRule c;
        c.n = o.n;
        c.ncomp = ncomp;
        if (ncomp > 1) {
            const ComponentRule rule = component_rule(name, ncomp, 3, component);
            if (rule.kind == ComponentRule::Kind::trace) return std::nullopt;
            c.norm = rule.kind == ComponentRule::Kind::norm;
            c.magnitude = rule.kind == ComponentRule::Kind::magnitude;
            c.at = rule.at;
        }
        c.factor = o.velocity_factor(name);
        return c;
    }
    // the n cells from 'p' on, 'step' values from one to the next
    void row(const float* p, int64_t step, double* out) const {
        const double f = factor;
        if (norm) {
            for (int64_t c = 0; c < n; c++, p += step) {
                double acc = 0.0;
                for (int q = 0; q < ncomp; q++) acc += double(p[q]) * double(p[q]);
                out[c] = std::sqrt(acc) * f;
            }
        } else if (magnitude) {
            for (int64_t c = 0; c < n; c++, p += step) out[c] = shear_magnitude(p, ncomp) * f;
        } else if (step == 1) {
            for (int64_t c = 0; c < n; c++) out[c] = double(p[c]) * f;
        } else {
            for (int64_t c = 0; c < n; c++) out[c] = double(p[c * step + at]) * f;
        }
    }
    void row(const PlaneCells& c, int64_t r, double* out) const {
        row(reinterpret_cast<const float*>(c.at + r * c.row), c.step / int64_t(sizeof(float)), out);
    }
};
// ... of a grid kept in memory: the averages over many planes need no plane of doubles each
struct CellValues {
    Bytes cube;                                  // a grid as stored,
    std::shared_ptr<const CompCube> comp;        // ... or the map's own values
    const float* v = nullptr;
    CellRule rule;
    // row r of the plane 'index' normal to 'axis'
    void row(int axis, int64_t index, int64_t r, double* out) const {
        const int64_t n = rule.n;
        const int64_t cell = axis == 0 ? (index * n + r) * n : axis == 1 ? (r * n + index) * n : r * n * n + index;
        rule.row(v + cell * rule.ncomp, (axis == 2 ? n : 1) * rule.ncomp, out);
    }
};
// (a field stored in float32 whose grid is kept)
std::optional<CellValues> plain_values(const OutputSet& o, const std::string& name, const std::string& component,
                                       const std::string& gradient) {
    if (o.dim != 3 || o.bytes != 4 || name == "caustic" || o.from_velocity(name, gradient)) return std::nullopt;
    const FieldFile* f = o.file(name);
    if (!f || !cube_kept(f->path)) return std::nullopt;
    const auto rule = CellRule::of(o, name, component, f->ncomp);
    if (!rule) return std::nullopt;
    CellValues c;
    c.rule = *rule;
    c.cube = cached_cube(f->path, o.n * o.n * o.n * f->ncomp * o.bytes, std::nullopt);
    if (!c.cube) return std::nullopt;
    c.v = reinterpret_cast<const float*>(c.cube->data());
    return c;
}

// the map's values of a plane of a grid file
std::vector<double> values_of(const OutputSet& o, const std::string& name, const std::string& component, const FieldFile& f,
                              const PlaneCells& c) {
    const int64_t n = o.n;
    const auto rule = CellRule::of(o, name, component, f.ncomp);
    if (!rule) {
        auto out = component_values(o, name, plane_values(c, n, f.ncomp, o.bytes), n * n, component);
        check_lost(f.path, c.cube);
        return out;
    }
    std::vector<double> out(static_cast<size_t>(n * n));
    const GivenUp given_up;
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t r = 0; r < n; r++)
        if (!given_up()) rule->row(c, r, out.data() + r * n);        // (a z-plane of a mapped grid touches every page of it)
    given_up.check();
    check_lost(f.path, c.cube);
    return out;
}

Plane make_slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                 const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const int64_t n = o.n;
    Plane p = make_plane(n, n);
    if (name == "caustic" && fold_exact(o)) {
        p.v = fold_plane(o, axis, index);
        return p;
    }
    if (o.dim == 3 && !o.from_velocity(name, gradient)) {
        // the map's values loaded whole (full_load_plan's 'component'): a z-plane waits for such a load that runs
        if (const auto cc = component_cube(o, name, component, axis == 2)) {
            plane_of_cube(cc->data(), n, axis, index, 1.0, p.v);
            return p;
        }
    }
    if (o.dim == 3 && index >= 0 && index < n && o.computes_mean_field(name, gradient))
        if (const auto dc = derived_values(o, name, component)) {
            plane_of_cube(dc->data(), n, axis, index, o.velocity_factor(name), p.v);
            return p;
        }
    if (const auto f = source_file(o, name, gradient)) {
        p.v = o.dim == 3 ? values_of(o, name, component, *f, plane_cells(o, *f, axis, {index})[0])
                         : component_values(o, name, raw_plane(o, *f, axis, index), n * n, component);
        return p;
    }
    if (o.computes_mean_field(name, gradient) && within_planes(name, component, axis) && !gradient_kept(o, axis, index))
        return std::move(planes_within(o, name, component, axis, {index})[0]);
    const auto gp = gradient_planes(o, {PlaneAt{axis, index, false}})[0];      // (shared, not copied: 9 n^2 doubles)
    p.v = component_values(o, name, mean_values(o, name, *gp), n * n, component);
    return p;
}

}  // namespace

std::array<Plane, 2> grids::two_slices(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                const std::array<std::string, 2>& components, const std::string& gradient) {
    const int64_t n = o.n;
    const auto key = recent_key(o, name, index, gradient);
    std::array<Plane, 2> out{make_plane(0, 0), make_plane(0, 0)};
    Doubles kept[2];
    if (key)
        for (int j : {0, 1}) kept[j] = recent_plane(*key, name, components[size_t(j)], axis, index);
    std::optional<FieldFile> file;
    PlaneCells cells;                               // of a 3D grid file, else
    std::vector<double> src;                        // ... the values a cell as doubles
    if (!kept[0] || !kept[1]) {
        file = source_file(o, name, gradient);
        if (file && o.dim == 3) cells = plane_cells(o, *file, axis, {index})[0];
        else if (file) src = raw_plane(o, *file, axis, index);
        else src = mean_values(o, name, *gradient_planes(o, {PlaneAt{axis, index, false}})[0]);
    }
    for (int j : {0, 1}) {
        Plane& p = out[size_t(j)];
        const std::string& component = components[size_t(j)];
        p.n0 = p.n1 = n;
        p.v = kept[j]    ? *kept[j]
              : cells.at ? values_of(o, name, component, *file, cells)
                         : component_values(o, name, src, n * n, component);
        if (key && !kept[j]) keep_recent(*key, name, components[size_t(j)], axis, index, p.v);
    }
    return out;
}

Plane slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
            const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const auto key = recent_key(o, name, index, gradient);
    if (!key) return make_slice(o, name, axis, index_in, component, gradient);
    if (const auto v = recent_plane(*key, name, component, axis, index)) {
        Plane p = make_plane(o.n, o.n);
        p.v = *v;
        return p;
    }
    Plane p = make_slice(o, name, axis, index_in, component, gradient);
    keep_recent(*key, name, component, axis, index, p.v);
    return p;
}

namespace {
// slices() of a stored 3D grid, read many at a time; a range's planes are kept nowhere, so that they never push the
// planes shown lately out ('also' is one of those). false: not such a grid, or its values are in memory whole
bool stored_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                   const std::string& component, const std::string& gradient, bool range,
                   std::optional<std::pair<int, int64_t>> also, std::vector<Plane>& out) {
    if (o.dim != 3 || (name == "caustic" && fold_exact(o)) || (o.from_velocity(name, gradient) && !written_mean_field(o, name)))
        return false;
    if (!o.from_velocity(name, gradient) && component_cube(o, name, component, axis == 2)) return false;
    const auto f = source_file(o, name, gradient);
    std::vector<int64_t> want = indices;
    if (also && also->first == axis) want.push_back(also->second);
    out.assign(indices.size(), Plane{});
    std::vector<size_t> missing;
    std::vector<std::optional<CubeKey>> keys;           // (the files as they were before the read)
    for (size_t k = 0; k < want.size(); k++) {
        const auto key = recent_key(o, name, want[k], gradient);
        const auto v = key ? recent_plane(*key, name, component, axis, want[k]) : nullptr;
        if (!v) missing.push_back(k), keys.push_back(key);
        else if (k < indices.size()) out[k] = make_plane(0, 0), out[k].n0 = out[k].n1 = o.n, out[k].v = *v;
    }
    const size_t group = planes_at_once(o, *f);
    for (size_t b = 0; b < missing.size(); b += group) {
        std::vector<int64_t> part;
        for (size_t k = b; k < std::min(missing.size(), b + group); k++) part.push_back(want[missing[k]]);
        const auto cells = plane_cells(o, *f, axis, part);
        for (size_t k = 0; k < part.size(); k++) {
            const size_t at = missing[b + k];
            Plane p = make_plane(0, 0);
            p.n0 = p.n1 = o.n;
            p.v = values_of(o, name, component, *f, cells[k]);
            if (const auto& key = keys[b + k]; key && (!range || at >= indices.size()))
                keep_recent(*key, name, component, axis, part[k], p.v);
            if (at < indices.size()) out[at] = std::move(p);
        }
    }
    if (also && also->first != axis) (void)slice(o, name, also->first, also->second, component, gradient);
    return true;
}
}  // namespace

std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component, const std::string& gradient, bool range,
                          std::optional<std::pair<int, int64_t>> also) {
    std::vector<Plane> out;
    const bool batch = (indices.size() > 1 || also) && o.dim == 3 && o.box && o.from_velocity(name, gradient) &&
                       o.file("velocity") && !written_mean_field(o, name);
    // (a mean-field derivative's planes off its cube, when it is kept)
    if (!batch || derived_values(o, name, component)) {
        if (indices.size() + (also ? 1 : 0) < 2 || !stored_planes(o, name, axis, indices, component, gradient, range, also, out))
            for (int64_t i : indices) out.push_back(slice(o, name, axis, i, component, gradient));
        return out;
    }
    if (within_planes(name, component, axis) && (!also || within_planes(name, component, also->first)) &&
        std::any_of(indices.begin(), indices.end(), [&](int64_t i) { return !gradient_kept(o, axis, i); }))
        return planes_within(o, name, component, axis, indices);
    // a mean-field derivative: the planes' gradients a pass over the velocity grid at a time, as many as a quarter of
    // the cube budget holds while the pass sums them (6 values a point)
    const int64_t n = o.n, per = 6 * 8 * n * n;
    const size_t group = size_t(std::clamp<int64_t>(budget_now() / 4 / std::max<int64_t>(1, per), 1, 32));
    for (size_t b = 0; b < indices.size(); b += group) {
        const std::vector<int64_t> part(indices.begin() + b, indices.begin() + std::min(indices.size(), b + group));
        std::vector<PlaneAt> at;
        for (int64_t i : part) at.push_back(PlaneAt{axis, i, range});
        if (b == 0 && also) at.push_back(PlaneAt{also->first, also->second, false});    // (kept as a map's plane)
        auto g = gradient_planes(o, at);
        for (size_t q = 0; q < part.size(); q++) {
            stop_if_cancelled();
            Plane p = make_plane(n, n);
            p.v = component_values(o, name, mean_values(o, name, *g[q]), n * n, component);
            g[q].reset();
            out.push_back(std::move(p));
        }
    }
    return out;
}

Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient, double smooth_sigma, bool smooth3d, std::optional<bool> wrap) {
    if (smooth3d && smooth_sigma > 0 && smooth3d_kind(o, name, gradient).empty()) {
        if (!smoothed3d_kept(o, name, component, smooth_sigma)) {
            const std::string why = smooth3d_why(o, name, gradient, false, smooth_sigma);
            if (!why.empty())
                throw Smooth3DRefused("Not smoothed in 3D: " + why + ". Untick 3D.");
        }
        const int64_t n = o.n;
        if (axis < 0 || axis > 2 || index < 0 || index >= n)
            throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
        const Smooth cube = smoothed3d(o, name, component, smooth_sigma);
        Plane p = make_plane(n, n);
        if (cube->none) std::fill(p.v.begin(), p.v.end(), std::numeric_limits<double>::quiet_NaN());
        else if (cube->half) cube->half->plane(axis, index, p.v);
        else plane_of_cube(cube->full.data(), n, axis, index, 1.0, p.v);
        return p;
    }
    Plane p = slice(o, name, axis, index, component, gradient);
    smooth(p, smooth_sigma, wrap.value_or(o.wraps()));
    return p;
}

std::string average_why_not(const std::string& name) {
    if (name == "caustic" || name == "caustic_class" || name == "hidden_streams" || is_class_field(name))
        return "one plane only";
    return "";
}

bool mass_weighted(const OutputSet& o, const std::string& name) { return !weight_of(o, name).empty(); }

namespace {

// ... of any field, kept in memory in one form or another (slice()'s order of choice). 'wait': for a load of the map's
// values that runs, as a z-plane does
std::optional<CellValues> cell_values(const OutputSet& o, const std::string& name, const std::string& component,
                                      const std::string& gradient, bool wait) {
    if (o.dim != 3 || o.bytes != 4 || name == "caustic") return std::nullopt;
    CellValues c;
    c.rule.n = o.n;
    if (o.from_velocity(name, gradient)) {
        if (!o.computes_mean_field(name, gradient)) return std::nullopt;
        c.comp = derived_values(o, name, component);
        c.rule.factor = o.velocity_factor(name);
    } else {
        c.comp = component_cube(o, name, component, wait);
        if (!c.comp) return plain_values(o, name, component, gradient);
    }
    if (!c.comp) return std::nullopt;
    c.v = c.comp->data();
    return c;
}

// a stored float32 grid that is not in memory, whose planes a slab reads many at a time; nullopt: another kind of field
struct SlabCells {
    FieldFile f;
    CellRule rule;
    static std::optional<SlabCells> of(const OutputSet& o, const std::string& name, const std::string& component,
                                       const std::string& gradient) {
        if (o.dim != 3 || name == "caustic" || (o.from_velocity(name, gradient) && !written_mean_field(o, name))) return std::nullopt;
        const auto f = source_file(o, name, gradient);
        const auto rule = CellRule::of(o, name, component, f->ncomp);
        return rule ? std::make_optional(SlabCells{*f, *rule}) : std::nullopt;
    }
};

std::string part_of(const OutputSet& o, const std::string& name, const std::string& component, int q) {
    return o.ncomp(name) > 1 ? std::string(1, "xyz"[q]) : component;
}

}  // namespace

// (Every block's cells are added in the order of the planes,
// their rows and their columns, whatever the threads)
Plane grids::volume_average(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                            const std::string& component, const std::string& gradient) {
    const int64_t n = o.n, m = n / f;
    Plane out = make_plane(m, m);
    const GivenUp given_up;
    // 'planes' planes added: row r of the t-th
    auto add = [&](int64_t planes, const auto& row_of) {
#pragma omp parallel if (planes * n * n >= 65536)
        {
            std::vector<double> buf(static_cast<size_t>(n));
#pragma omp for schedule(static)
            for (int64_t b = 0; b < m; b++) {
                double* to = out.v.data() + b * m;
                for (int64_t t = 0; t < planes && !given_up(); t++)
                    for (int64_t r = b * f; r < b * f + f; r++) {
                        const double* p = row_of(t, r, buf.data());
                        if (f == 1) {
                            for (int64_t c = 0; c < n; c++) to[c] += p[c];
                        } else {
                            for (int64_t c = 0; c < m; c++) {
                                double s = to[c];
                                for (int64_t q = 0; q < f; q++) s += p[c * f + q];
                                to[c] = s;
                            }
                        }
                    }
            }
        }
        given_up.check();
    };
    auto plane_at = [&](int64_t t) { return ((i0 + t) % n + n) % n; };
    if (const auto v = cell_values(o, name, component, gradient, axis == 2)) {
        add(k, [&](int64_t t, int64_t r, double* buf) {
            v->row(axis, plane_at(t), r, buf);
            return static_cast<const double*>(buf);
        });
        if (v->cube) check_lost(o.file(name)->path, v->cube);
    } else if (const auto slab = SlabCells::of(o, name, component, gradient)) {
        const int64_t group = int64_t(planes_at_once(o, slab->f));
        for (int64_t t0 = 0; t0 < k; t0 += group) {
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + group); t++) part.push_back(plane_at(t));
            const auto cells = plane_cells(o, slab->f, axis, part);
            add(int64_t(part.size()), [&](int64_t t, int64_t r, double* buf) {
                slab->rule.row(cells[size_t(t)], r, buf);
                return static_cast<const double*>(buf);
            });
            check_lost(slab->f.path, cells.back().cube);        // (the first ones may come from a window)
        }
    } else {
        for (int64_t t0 = 0; t0 < k; t0 += 16) {        // (a mean-field derivative's planes: 16 to a pass)
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + 16); t++) part.push_back(plane_at(t));
            const auto planes = slices(o, name, axis, part, component, gradient);
            add(int64_t(planes.size()), [&](int64_t t, int64_t r, double*) { return planes[size_t(t)].v.data() + r * n; });
        }
    }
    const double cells = double(k * f * f);
    for (double& v : out.v) v /= cells;
    return out;
}

MassSums grids::mass_sums(const OutputSet& o, const std::string& name, const std::string& component, int axis, int64_t i0, int64_t k,
                          int64_t f, const std::vector<int>& wanted) {
    const int64_t n = o.n, m = n / f;
    const std::string by = weight_of(o, name);
    MassSums s;
    s.W.assign(size_t(m * m), 0.0);
    for (int q : wanted) s.M[q].assign(size_t(m * m), 0.0);
    // the t-th plane's rows of the density and the field's components: off the grids in memory, else its planes
    std::optional<CellValues> grid[4];
    if (o.dim == 3) grid[0] = cell_values(o, by, "value", "stored", axis == 2);
    bool here = o.dim == 3;                             // (the field: every component wanted of it)
    for (int q : wanted) here = here && (grid[q + 1] = cell_values(o, name, part_of(o, name, component, q), "stored", axis == 2));
    const GivenUp given_up;
    auto add = [&](int64_t planes, const auto& row_of) {
#pragma omp parallel if (planes * n * n >= 65536)
        {
            std::vector<double> buf(static_cast<size_t>(4 * n));
#pragma omp for schedule(static)
            for (int64_t b = 0; b < m; b++)
                for (int64_t t = 0; t < planes && !given_up(); t++)
                    for (int64_t r = b * f; r < b * f + f; r++) {
                        const double* rho = row_of(0, t, r, buf.data());
                        double* const w = buf.data() + 3 * n;           // (after the rows read: no negative mass)
                        for (int64_t c = 0; c < n; c++) w[c] = std::isfinite(rho[c]) && rho[c] > 0 ? rho[c] : 0.0;
                        for (int q : wanted) {
                            const double* vq = row_of(q + 1, t, r, buf.data() + n);
                            double* to = s.M[q].data() + b * m;
                            for (int64_t c = 0; c < m; c++)
                                for (int64_t e = c * f; e < c * f + f; e++) to[c] += w[e] * vq[e];
                        }
                        double* to = s.W.data() + b * m;
                        for (int64_t c = 0; c < m; c++)
                            for (int64_t e = c * f; e < c * f + f; e++) to[c] += w[e];
                    }
        }
        given_up.check();
    };
    auto plane_at = [&](int64_t t) { return ((i0 + t) % n + n) % n; };
    std::optional<SlabCells> slab[4];                   // (the field's file read once for all its components)
    bool rows = o.dim == 3 && (grid[0] || (slab[0] = SlabCells::of(o, by, "value", "stored")));
    for (int q : wanted) rows = rows && (here || (slab[q + 1] = SlabCells::of(o, name, part_of(o, name, component, q), "stored")));
    if (rows) {
        const std::string path[2] = {o.file(by)->path, o.file(name)->path};
        const int64_t group = grid[0] && here ? k : int64_t(planes_at_once(o, *o.file(name)));
        for (int64_t t0 = 0; t0 < k; t0 += group) {
            std::vector<int64_t> part;
            for (int64_t t = t0; t < std::min(k, t0 + group); t++) part.push_back(plane_at(t));
            std::vector<PlaneCells> cells[2];
            if (!grid[0]) cells[0] = plane_cells(o, slab[0]->f, axis, part);
            if (!here) cells[1] = plane_cells(o, slab[wanted[0] + 1]->f, axis, part);
            add(int64_t(part.size()), [&](int which, int64_t t, int64_t r, double* buf) {
                const auto& c = cells[which > 0];
                if (c.empty()) grid[which]->row(axis, part[size_t(t)], r, buf);
                else slab[which]->rule.row(c[size_t(t)], r, buf);
                return static_cast<const double*>(buf);
            });
            for (int s : {0, 1})
                if (!cells[s].empty()) check_lost(path[s], cells[s].back().cube);
        }
        if (grid[0] && grid[0]->cube) check_lost(path[0], grid[0]->cube);
        for (int q : wanted)
            if (here && grid[q + 1]->cube) check_lost(path[1], grid[q + 1]->cube);
        return s;
    }
    for (int64_t t = 0; t < k; t++) {
        Plane p[4];
        p[0] = slice(o, by, axis, plane_at(t), "value");
        for (int q : wanted) p[q + 1] = slice(o, name, axis, plane_at(t), part_of(o, name, component, q));
        add(1, [&](int which, int64_t, int64_t r, double*) { return p[which].v.data() + r * n; });
    }
    return s;
}

Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient, std::optional<bool> wrap_in) {
    const int64_t n = o.n;
    if (o.dim == 2) k = 1, axis = 2, i0 = 0;
    k = std::max<int64_t>(1, std::min(k, n));
    f = std::max<int64_t>(1, f);
    if (n % f) throw std::runtime_error("a " + std::to_string(f) + "-cell block does not divide " + std::to_string(n));
    if (k > 1 || f > 1) {
        const std::string why = average_why_not(name);
        if (!why.empty()) throw std::runtime_error("not averaged: " + why);
    }
    if (!wrap_in.value_or(o.wraps())) i0 = std::min(std::max<int64_t>(0, i0), n - k);
    const bool vector = o.ncomp(name) > 1;
    const bool mass = mass_weighted(o, name) &&
                      (!vector || component == "norm" || component == "x" || component == "y" || component == "z");
    if (!mass) return volume_average(o, name, axis, i0, k, f, component, gradient);
    const int64_t m = n / f;
    std::vector<int> wanted{0, 1, 2};
    if (!vector) wanted = {0};
    else if (o.dim == 2) wanted = {0, 1};
    else if (component != "norm") wanted = {component[0] - 'x'};
    const MassSums sums = mass_sums(o, name, component, axis, i0, k, f, wanted);
    const std::vector<double>& W = sums.W;
    std::vector<double> plain[3];               // a block without mass: its plain mean
    if (std::any_of(W.begin(), W.end(), [](double w) { return !(w > 0); }))
        for (int q : wanted)
            plain[q] = volume_average(o, name, axis, i0, k, f, part_of(o, name, component, q), gradient).v;
    Plane out = make_plane(m, m);
    for (size_t b = 0; b < out.v.size(); b++) {
        double v[3] = {0, 0, 0};
        for (int q : wanted) v[q] = W[b] > 0 ? sums.M[q][b] / W[b] : plain[q][b];
        out.v[b] = !vector ? v[0] : component == "norm" ? std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) : v[component[0] - 'x'];
    }
    return out;
}

Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient, std::optional<bool> wrap) {
    if (thickness <= 1 || o.dim == 2) return slice(o, name, axis, index, component, gradient);
    return averaged_plane(o, name, axis, index - (thickness - 1) / 2, thickness, 1, component, gradient, wrap);
}

std::vector<Plane> slab_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                               int64_t thickness, const std::string& component, const std::string& gradient) {
    const PlanesPassing passing;
    prefetch_derived(o, name, component, gradient);     // (a mean-field derivative's values in one go, when they fit)
    std::vector<Plane> out;
    for (int64_t i : indices) out.push_back(slab_plane(o, name, axis, i, thickness, component, gradient));
    return out;
}

Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient, int64_t thickness,
                    std::optional<bool> wrap) {
    if (coarse_n <= 0 || fine.n % coarse_n)
        throw std::runtime_error(std::to_string(coarse_n) + " cells do not divide the " + std::to_string(fine.n) +
                                 "-cell grid");
    const int64_t f = fine.n / coarse_n;
    if (f == 1) return slab_plane(fine, name, axis, index, thickness, component, gradient, wrap);
    const int64_t k = std::max<int64_t>(1, thickness);
    return averaged_plane(fine, name, axis, (index - (k - 1) / 2) * f, k * f, f, component, gradient, wrap);
}

std::pair<Plane, Plane> matched_planes(const OutputSet& a, const OutputSet& b, int64_t coarse_n, const std::string& name, int axis,
                                       int64_t index, const std::string& component, const std::string& gradient,
                                       int64_t thickness, std::optional<bool> wrap) {
    std::pair<Plane, Plane> out{make_plane(0, 0), make_plane(0, 0)};
    auto make = [&](const OutputSet& o) { return matched_plane(o, coarse_n, name, axis, index, component, gradient, thickness, wrap); };
    // the second one's on a thread with this one's marks: a map's (or work ahead of the user's), given up with it
    const auto* const flag = cancel_flag();
    const Marks& me = marks();
    const bool reads = me.foreground > 0, computes = me.computing > 0, behind = me.background > 0, urgent = me.urgent > 0,
               passing = me.passing;
    std::exception_ptr err;
    std::thread second([&] {
        try {
            const CancelScope scope(flag);
            const auto ahead = behind ? std::make_unique<BackgroundWork>() : nullptr;
            const auto wanted = urgent ? std::make_unique<UrgentWork>() : nullptr;
            const auto reading = reads ? std::make_unique<ForegroundRead>() : nullptr;
            const auto computing = computes ? std::make_unique<ForegroundCompute>() : nullptr;
            const auto pass_by = passing ? std::make_unique<PlanesPassing>() : nullptr;
            out.second = make(b);
        } catch (...) {
            err = std::current_exception();
        }
    });
    try {
        out.first = make(a);
    } catch (...) {
        const ForegroundRead::Pause pause;
        second.join();
        throw;
    }
    {
        const ForegroundRead::Pause pause;              // (a load the second one waits for goes on)
        second.join();
    }
    if (err) std::rethrow_exception(err);
    return out;
}

bool comparable_across(const OutputSet& a, const OutputSet& b, const std::string& name) {
    if (a.root == b.root || a.dim != b.dim || !a.n || !b.n) return false;
    if (std::max(a.n, b.n) % std::min(a.n, b.n)) return false;
    if (a.field_key(name) != b.field_key(name)) return false;
    if (a.box.has_value() != b.box.has_value()) return false;
    const auto la = a.lo(), lb = b.lo(), na = a.length(), nb = b.length();
    for (size_t i = 0; i < la.size(); i++)
        if (std::fabs(la[i] - lb[i]) > 1e-8 + 1e-5 * std::fabs(lb[i]) || std::fabs(na[i] - nb[i]) > 1e-8 + 1e-5 * std::fabs(nb[i]))
            return false;
    const auto fa = a.field_names(), fb = b.field_names();
    if (std::find(fa.begin(), fa.end(), name) == fa.end() || std::find(fb.begin(), fb.end(), name) == fb.end())
        return false;
    return a.ncomp(name) == b.ncomp(name);
}

std::vector<int64_t> range_planes(int64_t n, int planes) {
    std::vector<int64_t> out;
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(n, planes));
    for (int64_t j = 0; j < k; j++) {
        const int64_t i = std::min(n - 1, int64_t((double(j) + 0.5) * double(n) / double(k)));
        if (out.empty() || out.back() != i) out.push_back(i);
    }
    return out;
}

std::pair<double, double> cube_range(const OutputSet& o, const std::string& name, const std::string& component,
                                     const std::string& gradient, bool log, double clip_lo, double clip_hi,
                                     bool symmetric, bool nodata, int planes) {
    std::vector<double> all;
    if (o.dim == 2) {
        all = slice(o, name, 2, 0, component, gradient).v;
    } else {
        const auto made = slices(o, name, 0, range_planes(o.n, planes), component, gradient, true);
        all.reserve(made.size() * size_t(o.n * o.n));
        for (const Plane& p : made) {
            stop_if_cancelled();
            all.insert(all.end(), p.v.begin(), p.v.end());
        }
    }
    return value_range(all, log, clip_lo, clip_hi, symmetric, nodata);
}

std::vector<std::string> source_files(const OutputSet& o, const std::string& name, const std::string& gradient) {
    std::vector<std::string> names;
    if (name == "caustic" && fold_exact(o)) {
        names = {"caustic_class", "streams", "hidden_streams"};
    } else if (o.from_velocity(name, gradient)) {
        if (const std::string written = o.written_mean_field(name); !written.empty()) return {written};
        names = {"velocity"};
    } else {
        names = {name};
    }
    std::vector<std::string> out;
    for (const auto& nm : names)
        if (const FieldFile* f = o.file(nm)) out.push_back(f->path);
    return out;
}

}  // namespace lamina::explore
