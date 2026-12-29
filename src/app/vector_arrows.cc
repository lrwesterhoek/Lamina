#include "vector_arrows.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../analysis/explore/explore_view.h"

namespace lamina::app {
namespace ex = lamina::explore;

ex::VectorBlocks blocks_shown(const ex::VectorField& f, const VectorView& v, int per_side, bool around) {
    const double n0 = double(f.n0), n1 = double(f.n1), aspect = v.aspect > 0 ? v.aspect : 1.0;
    // the longer side of the whole and of the part shown, in cells of the rows
    const double whole = std::max(n0, n1 * aspect);
    const double part = std::max((v.view[2] - v.view[0]) * n0, (v.view[3] - v.view[1]) * n1 * aspect);
    const int64_t s0 = ex::vector_step(std::llround(whole), part / whole, per_side);
    const int64_t s1 = std::max<int64_t>(1, std::llround(double(s0) / aspect));
    const int64_t m0 = around ? 2 * s0 : 0, m1 = around ? 2 * s1 : 0;
    const auto first = [](double x, int64_t m) { return std::max<int64_t>(0, int64_t(std::floor(x + 1e-6)) - m); };
    const auto last = [](double x, int64_t n, int64_t m) { return std::min<int64_t>(n, int64_t(std::ceil(x - 1e-6)) + m); };
    // (the picture's y runs down, the plane's columns upward)
    return ex::vector_blocks(f, s0, s1, {first(v.view[0] * n0, m0), last(v.view[2] * n0, f.n0, m0),
                                         first((1.0 - v.view[3]) * n1, m1), last((1.0 - v.view[1]) * n1, f.n1, m1)});
}

ex::VectorField hires_vectors(ex::Plane u, ex::Plane v, std::optional<ex::Plane> density, const std::function<void(ex::Plane&)>& smooth) {
    if (density && density->v.size() != u.v.size()) density.reset();
    if (!smooth) return ex::vector_field(u, v, density ? &*density : nullptr);
    if (density)
        for (size_t k = 0; k < u.v.size(); k++) {
            double& w = density->v[k];
            w = std::isfinite(w) && w > 0 ? w : 0.0;
            u.v[k] *= w, v.v[k] *= w;
        }
    smooth(u), smooth(v);
    if (density) {
        smooth(*density);
        for (size_t k = 0; k < u.v.size(); k++) {
            const double w = density->v[k] > 0 ? 1.0 / density->v[k] : 0.0;
            u.v[k] *= w, v.v[k] *= w;
        }
    }
    return ex::vector_field(u, v, density ? &*density : nullptr);
}

std::pair<double, double> speed_range(const ex::VectorField& f, const VectorView& v, bool log, double clip) {
    return ex::value_range(blocks_shown(f, v, ex::kVectorsPerSide).speed, log, clip, 100.0 - clip);
}

ArrowLayer vector_layer(const ex::VectorField& f, const VectorView& v, const VectorLook& look) {
    const ex::VectorBlocks b = blocks_shown(f, v, look.per_side, true);
    ArrowLayer a;
    a.painted = true;
    a.spacing = double(b.s0);
    a.length = 1.0;
    const size_t n = b.speed.size();
    // the fastest on top
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) { return b.speed[i] < b.speed[j]; });
    std::vector<double> speeds(n);
    for (size_t k = 0; k < n; k++) speeds[k] = b.speed[order[k]];
    const auto c = ex::colorize(speeds, look.cmap, look.log, 0.0, 100.0, false, std::pair{look.lo, look.hi}, false);
    const double top = look.log ? std::pow(10.0, look.hi) : look.hi, unit = top > 0 ? kVectorLength / top : 0.0;
    a.x.reserve(n), a.y.reserve(n), a.dx.reserve(n), a.dy.reserve(n), a.colours.reserve(n);
    for (size_t k = 0; k < n; k++) {
        const size_t i = order[k];
        const double len = b.speed[i] * unit, s = len > kVectorLength ? unit * kVectorLength / len : unit;
        a.x.push_back(b.r[i]);
        a.y.push_back(double(f.n1) - b.c[i]);
        a.dx.push_back(b.u[i] * s);
        a.dy.push_back(-b.v[i] * s);
        a.colours.push_back(qRgb(c.rgb[3 * k], c.rgb[3 * k + 1], c.rgb[3 * k + 2]));
    }
    return a;
}

}  // namespace lamina::app
