// The statistics of a set of voids or halos that the tools' tables share: bins, medians and 16/84% bands of the finite
// values, bootstrap resamples drawn as numpy draws them.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "npstats.h"

namespace lamina {

// at least 'at_least' values, each above the one before
inline bool increasing(const std::vector<double>& v, size_t at_least) {
    return v.size() >= at_least && std::adjacent_find(v.begin(), v.end(), [](double a, double b) { return !(b > a); }) == v.end();
}

// the bin of x where each edge starts one and the last is open: -1 below the first edge and for NaN
inline int64_t open_bin(const std::vector<double>& edges, double x) {
    return x >= edges[0] ? int64_t(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin()) - 1 : -1;
}

// the halo tables' mass bins when none are given: from 1, 10 and 100 times the least halo's mass
inline std::vector<double> mass_decades(int64_t min_particles, double particle_mass) {
    std::vector<double> edges;
    for (double f : {1.0, 10.0, 100.0}) edges.push_back(f * double(min_particles) * particle_mass);
    return edges;
}

// the n + 1 edges of n equal bins from lo to hi
inline std::vector<double> even_edges(double lo, double hi, int n) {
    std::vector<double> e(size_t(n) + 1);
    for (int i = 0; i <= n; i++) e[size_t(i)] = lo + (hi - lo) * double(i) / double(n);
    e.back() = hi;
    return e;
}

// the finite values a[i * stride + col] of the rows i, and their median (NaN without any)
template <class T>
std::vector<double> finite_at(const std::vector<T>& a, const std::vector<size_t>& rows, size_t stride = 1, size_t col = 0) {
    std::vector<double> v;
    v.reserve(rows.size());
    for (size_t i : rows)
        if (const double x = double(a[i * stride + col]); std::isfinite(x)) v.push_back(x);
    return v;
}
template <class T>
double finite_median(const std::vector<T>& a, const std::vector<size_t>& rows, size_t stride = 1, size_t col = 0) {
    std::vector<double> v = finite_at(a, rows, stride, col);
    return np_median(v);
}

// the 16th and 84th percentile of the finite values (NaN with fewer than two)
inline std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {NAN, NAN};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

// f(resample) of n_boot resamples of a set, each as many members drawn with replacement: numpy's integers(0, n, (n_boot, n))
// from 'rng'. f may reorder the resample it is given and runs on several threads at once. An empty set has no resamples.
template <class T, class F>
auto bootstrap(const std::vector<T>& set, int64_t n_boot, NumpyRng& rng, const F& f) {
    std::vector<std::decay_t<decltype(f(std::declval<std::vector<T>&>()))>> out(set.empty() ? 0 : size_t(n_boot));
    constexpr size_t kAtOnce = 64;       // resamples drawn at a time (200 of a million halos are 1.6 GB of draws)
    const size_t n = set.size();
    std::vector<int64_t> draws;
    for (size_t from = 0; from < out.size(); from += kAtOnce) {
        const size_t to = std::min(out.size(), from + kAtOnce);
        draws.clear();
        rng.below(int64_t(n), int64_t((to - from) * n), draws);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t b = from; b < to; b++) {
            std::vector<T> pick(n);
            for (size_t k = 0; k < n; k++) pick[k] = set[size_t(draws[(b - from) * n + k])];
            out[b] = f(pick);
        }
    }
    return out;
}

// to[0 .. 2]: get(whole) and the band of get(resample) over the resamples of a bootstrap
template <class R, class G>
void put_with_band(double* to, const R& whole, const std::vector<R>& resamples, const G& get) {
    std::vector<double> v;
    v.reserve(resamples.size());
    for (const R& r : resamples) v.push_back(get(r));
    const std::array<double, 2> b = band(std::move(v));
    to[0] = get(whole);
    to[1] = b[0];
    to[2] = b[1];
}

}  // namespace lamina
