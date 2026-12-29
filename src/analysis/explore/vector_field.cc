// A vector field in a slice's plane: see vector_field.h.
#include "vector_field.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "explore_slice.h"
#include "../grids/fieldset.h"
#include "../base/npstats.h"
#include "smoothed_cube.h"

namespace lamina::explore {

using namespace grids;

namespace {
// is the field a vector with a component along every axis?
bool has_vectors(const OutputSet& o, const std::string& name, const std::string& gradient) {
    const FieldFile* ff = o.file(name);
    return o.from_velocity(name, gradient) ? o.ncomp(name) == o.dim : ff && ff->ncomp == o.dim;
}

// the axes in a slice's plane, its rows' first
std::array<int, 2> plane_axes(const OutputSet& o, int axis) {
    std::array<int, 2> rest{0, 1};
    if (o.dim == 3)
        for (int a = 0, r = 0; a < 3; a++)
            if (a != axis) rest[size_t(r++)] = a;
    return rest;
}

// two components of a vector field on a slice (or averaged over a slab), smoothed
struct TwoComponents {
    Plane u, v;                     // times the weights when there are any
    // the weights: the density (the velocity's mass), smoothed with the momentum so the ratio stays a velocity
    std::optional<Plane> rho;
    std::vector<double> ru, rv;     // the velocity itself, for a block without mass
};
TwoComponents two_components(const OutputSet& o, const std::string& name, int axis, int64_t index, double smooth_sigma,
                             const std::string& gradient, const ArrowOptions& opt, const std::array<int, 2>& axes) {
    const int64_t n = o.n;
    const bool wrap = opt.wrap.value_or(o.wraps());
    const bool mass = opt.mass && mass_weighted(o, name);
    const std::array<std::string, 2> along{std::string(1, "xyz"[axes[0]]), std::string(1, "xyz"[axes[1]])};
    // the slab's planes (slab_plane's)
    const int64_t thick = o.dim == 2 ? 1 : std::clamp<int64_t>(opt.thickness, 1, n);
    int64_t first = index - (thick - 1) / 2;
    if (thick > 1 && !wrap) first = std::clamp<int64_t>(first, 0, n - thick);
    TwoComponents out{make_plane(n, n), make_plane(n, n), std::nullopt, {}, {}};
    Plane &u = out.u, &v = out.v;
    std::optional<Plane>& rho = out.rho;
    std::vector<double>&ru = out.ru, &rv = out.rv;
    if (thick > 1 && !mass) {
        u = slab_plane(o, name, axis, index, thick, along[0], gradient, wrap);
        v = slab_plane(o, name, axis, index, thick, along[1], gradient, wrap);
    } else if (thick > 1) {
        MassSums s = mass_sums(o, name, "", axis, first, thick, 1, {axes[0], axes[1]});
        // the velocity itself: the momentum over the mass, without mass the plain mean
        const bool empty = std::any_of(s.W.begin(), s.W.end(), [](double w) { return !(w > 0); });
        for (int j : {0, 1}) {
            std::vector<double>& plain = j ? rv : ru;
            if (empty) plain = volume_average(o, name, axis, first, thick, 1, along[j], gradient).v;
            else plain.assign(s.W.size(), 0.0);
            const std::vector<double>& m = s.M[axes[size_t(j)]];
            for (size_t k = 0; k < plain.size(); k++)
                if (s.W[k] > 0) plain[k] = m[k] / s.W[k];
        }
        rho = make_plane(n, n);
        rho->v = std::move(s.W), u.v = std::move(s.M[axes[0]]), v.v = std::move(s.M[axes[1]]);
    } else {
        auto two = two_slices(o, name, axis, index, along, gradient);
        u = std::move(two[0]), v = std::move(two[1]);
    }
    if (mass && thick <= 1) {
        const int64_t cells = n * n;
        rho = slice(o, "density", axis, index);
        ru = u.v, rv = v.v;
        double *const m = rho->v.data(), *const a0 = u.v.data(), *const a1 = v.v.data();
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t k = 0; k < cells; k++) {
            const double w = std::isfinite(m[k]) ? std::max(m[k], 0.0) : 0.0;
            m[k] = w;
            a0[k] *= w;
            a1[k] *= w;
        }
    }
    if (smooth_sigma > 0) {
        smooth(u, smooth_sigma, wrap);
        smooth(v, smooth_sigma, wrap);
        if (rho) smooth(*rho, smooth_sigma, wrap);
    }
    return out;
}
}  // namespace

std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                                  int per_side, double smooth_sigma, const std::string& gradient,
                                  const ArrowOptions& opt) {
    if (!has_vectors(o, name, gradient)) return std::nullopt;
    const std::array<int, 2> rest = plane_axes(o, axis);
    const int64_t index = index_in ? *index_in : o.n / 2;
    const int64_t n = o.n;
    const TwoComponents two = two_components(o, name, axis, index, smooth_sigma, gradient, opt, rest);
    const Plane &u = two.u, &v = two.v;
    const std::optional<Plane>& rho = two.rho;
    const std::vector<double>&ru = two.ru, &rv = two.rv;
    const int64_t n0 = n, n1 = n;
    const int64_t step = std::max<int64_t>(1, int64_t(std::nearbyint(double(std::max(n0, n1)) / per_side)));
    const int64_t m0 = n0 / step * step, m1 = n1 / step * step;
    if (m0 == 0 || m1 == 0) return std::nullopt;
    Arrows a;
    a.rows = m0 / step;
    a.cols = m1 / step;
    a.weighting = rho ? "mass" : "volume";
    a.u.assign(size_t(a.rows * a.cols), 0.0);
    a.v.assign(size_t(a.rows * a.cols), 0.0);
    const double inv = 1.0 / double(step * step);
#pragma omp parallel for collapse(2) schedule(static) if (n * n >= 65536)
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double su = 0, sv = 0, sm = 0;
            for (int64_t p = 0; p < step; p++)
                for (int64_t q = 0; q < step; q++) {
                    const size_t c = size_t((i * step + p) * n1 + j * step + q);
                    su += u.v[c];
                    sv += v.v[c];
                    if (rho) sm += rho->v[c];
                }
            double bu = su * inv, bv = sv * inv;
            if (rho) {
                if (sm > 0) {
                    bu = su / sm, bv = sv / sm;
                } else {        // no mass in the block: the plain mean of the velocity
                    bu = bv = 0;
                    for (int64_t p = 0; p < step; p++)
                        for (int64_t q = 0; q < step; q++) {
                            const size_t c = size_t((i * step + p) * n1 + j * step + q);
                            bu += ru[c] * inv;
                            bv += rv[c] * inv;
                        }
                }
            }
            const auto own = !opt.motion_at ? std::optional(opt.motion) : opt.motion_at((double(i) + 0.5) * double(step), (double(j) + 0.5) * double(step));
            a.u[size_t(i * a.cols + j)] = own ? bu - (*own)[size_t(rest[0])] : NAN;
            a.v[size_t(i * a.cols + j)] = own ? bv - (*own)[size_t(rest[1])] : NAN;
        }
    for (int64_t i = 0; i < a.rows; i++) a.c0.push_back((double(i) + 0.5) * double(step));
    for (int64_t j = 0; j < a.cols; j++) a.c1.push_back((double(j) + 0.5) * double(step));
    double vmax = 0.0;
    std::vector<double> speeds;
    for (size_t k = 0; k < a.u.size(); k++) {
        const double sp = std::sqrt(a.u[k] * a.u[k] + a.v[k] * a.v[k]);
        if (std::isfinite(sp)) speeds.push_back(sp);
        vmax = std::max(vmax, sp);
    }
    double ref = vmax;
    if (opt.p95 && !speeds.empty()) ref = np_percentiles(speeds, {kArrowPercentile})[0];
    const double scale = ref > 0 ? 1.0 / ref : 0.0;
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double du = a.u[size_t(i * a.cols + j)] * scale, dv = -a.v[size_t(i * a.cols + j)] * scale;
            if (opt.motion_at && !(std::isfinite(du) && std::isfinite(dv))) continue;
            if (opt.p95) {
                const double len = std::hypot(du, dv);
                if (len > kArrowCap) {
                    du *= kArrowCap / len;
                    dv *= kArrowCap / len;
                    a.capped++;
                }
            }
            a.x.push_back(a.c0[size_t(i)]);
            a.y.push_back(double(n1) - a.c1[size_t(j)]);
            a.dx.push_back(du);
            a.dy.push_back(dv);
        }
    a.spacing = double(step);
    a.vmax = vmax;
    a.ref = ref;
    if (ref > 0 && std::isfinite(ref)) {
        const double mag = std::pow(10.0, std::floor(std::log10(ref)));
        double key = mag;
        for (double m : {2.0, 5.0, 10.0})
            if (m * mag <= ref * (1 + 1e-12)) key = m * mag;
        a.key_speed = key;
        a.key_length = key / ref;
    }
    a.axes[0] = rest[0];
    a.axes[1] = rest[1];
    return a;
}

// ------------------------------------------------------------------------------------------------ a map of vectors
Plane VectorField::speed() const {
    Plane p = make_plane(n0, n1);
    const int64_t cells = n0 * n1;
#pragma omp parallel for schedule(static) if (cells >= 65536)
    for (int64_t i = 0; i < cells; i++) {
        const double a = u[size_t(i)], b = v[size_t(i)];
        p.v[size_t(i)] = std::sqrt(a * a + b * b);
    }
    return p;
}

VectorField vector_field(const Plane& u, const Plane& v, const Plane* weights) {
    VectorField f;
    f.n0 = u.n0, f.n1 = u.n1;
    const int64_t cells = f.n0 * f.n1;
    if (v.n0 != f.n0 || v.n1 != f.n1 || (weights && (weights->n0 != f.n0 || weights->n1 != f.n1)))
        throw std::runtime_error("the components' planes differ in size");
    f.u.resize(size_t(cells)), f.v.resize(size_t(cells));
    if (weights) f.w.resize(size_t(cells));
#pragma omp parallel for schedule(static) if (cells >= 65536)
    for (int64_t i = 0; i < cells; i++) {
        f.u[size_t(i)] = float(u.v[size_t(i)]);
        f.v[size_t(i)] = float(v.v[size_t(i)]);
        if (weights) {
            const double w = weights->v[size_t(i)];
            f.w[size_t(i)] = std::isfinite(w) && w > 0 ? float(w) : 0.0f;
        }
    }
    return f;
}

std::optional<VectorField> vector_field(const OutputSet& o, const std::string& name, int axis, int64_t index, double sigma,
                                        const std::string& gradient, int64_t thickness,
                                        std::optional<std::array<int, 2>> along, bool smooth3d) {
    if (!has_vectors(o, name, gradient)) return std::nullopt;
    ArrowOptions opt;
    opt.thickness = thickness;
    const auto axes = along.value_or(plane_axes(o, axis));
    const std::string first(1, "xyz"[axes[0]]), second(1, "xyz"[axes[1]]);
    smooth3d = smooth3d && sigma > 0 && thickness <= 1 && smooth3d_kind(o, name, gradient).empty();
    if (thickness <= 1 && (smooth3d || !(sigma > 0))) {       // one plane, of the grid or of its cubes smoothed in 3D
        Plane u = make_plane(0, 0), v = u;
        if (smooth3d) {
            u = map_plane(o, name, axis, index, first, gradient, sigma, true);
            v = map_plane(o, name, axis, index, second, gradient, sigma, true);
        } else {
            auto two = two_slices(o, name, axis, index, {first, second}, gradient);
            u = std::move(two[0]), v = std::move(two[1]);
        }
        if (!mass_weighted(o, name)) return vector_field(u, v);
        const Plane rho = slice(o, "density", axis, index);
        return vector_field(u, v, &rho);
    }
    TwoComponents two = two_components(o, name, axis, index, sigma, gradient, opt, axes);
    if (two.rho) {                          // the momentum over the mass
        const int64_t cells = o.n * o.n;
        double *const u = two.u.v.data(), *const v = two.v.v.data();
        const double *const m = two.rho->v.data(), *const u0 = two.ru.data(), *const v0 = two.rv.data();
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) {
            const bool some = m[i] > 0;
            u[i] = some ? u[i] / m[i] : u0[i];
            v[i] = some ? v[i] / m[i] : v0[i];
        }
    }
    return vector_field(two.u, two.v, two.rho ? &*two.rho : nullptr);
}

VectorBlocks vector_blocks(const VectorField& f, int64_t s0, int64_t s1, const std::array<int64_t, 4>& part) {
    VectorBlocks b;
    b.s0 = s0 = std::max<int64_t>(1, s0), b.s1 = s1 = std::max<int64_t>(1, s1);
    // a last block of at least half its cells counts too
    auto count = [](int64_t n, int64_t s) { return std::max<int64_t>(1, (n + s / 2) / s); };
    const int64_t all0 = count(f.n0, s0), all1 = count(f.n1, s1);
    const int64_t i0 = std::clamp<int64_t>(part[0] / s0, 0, all0), i1 = std::clamp<int64_t>((part[1] + s0 - 1) / s0, i0, all0);
    const int64_t j0 = std::clamp<int64_t>(part[2] / s1, 0, all1), j1 = std::clamp<int64_t>((part[3] + s1 - 1) / s1, j0, all1);
    const int64_t rows = i1 - i0, cols = j1 - j0;
    std::vector<std::array<double, 4>> at(static_cast<size_t>(rows * cols));
#pragma omp parallel for schedule(static) if (rows * cols * s0 * s1 >= 65536)
    for (int64_t k = 0; k < rows * cols; k++) {
        const int64_t r0 = (i0 + k / cols) * s0, r1 = std::min(f.n0, r0 + s0);
        const int64_t c0 = (j0 + k % cols) * s1, c1 = std::min(f.n1, c0 + s1);
        double su = 0, sv = 0, sw = 0, pu = 0, pv = 0;
        int64_t cells = 0;
        for (int64_t r = r0; r < r1; r++)
            for (int64_t c = c0; c < c1; c++) {
                const size_t i = size_t(r * f.n1 + c);
                const double u = f.u[i], v = f.v[i];
                if (!std::isfinite(u) || !std::isfinite(v)) continue;
                const double w = f.w.empty() ? 1.0 : double(f.w[i]);
                su += w * u, sv += w * v, sw += w, pu += u, pv += v, cells++;
            }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        at[size_t(k)] = {0.5 * double(r0 + r1), 0.5 * double(c0 + c1),
                         !cells ? nan : sw > 0 ? su / sw : pu / double(cells),
                         !cells ? nan : sw > 0 ? sv / sw : pv / double(cells)};
    }
    for (const auto& [r, c, u, v] : at) {
        if (!std::isfinite(u) || !std::isfinite(v)) continue;
        b.r.push_back(r), b.c.push_back(c), b.u.push_back(u), b.v.push_back(v);
        b.speed.push_back(std::sqrt(u * u + v * v));
    }
    return b;
}

int64_t vector_step(int64_t n, double shown, int per_side) {
    const double base = std::max(1.0, std::nearbyint(double(n) / std::max(1, per_side)));
    // two steps for every halving of the part shown, so that the arrows stay in place while the view zooms between
    const double halvings = shown > 0 && shown < 1 ? 0.5 * std::floor(2.0 * std::log2(1.0 / shown) + 0.5) : 0.0;
    return std::max<int64_t>(1, int64_t(std::ceil(base / std::exp2(halvings) - 0.25)));
}

}  // namespace lamina::explore
