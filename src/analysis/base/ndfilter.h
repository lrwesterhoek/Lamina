// Separable filters that give the same numbers as scipy.ndimage: gaussian_filter1d (truncate 4) and minimum_filter1d,
// axis 0 first, each line stored back in the grid's type after each axis, as scipy does. The smoothing works its lines in
// double, as scipy does; the extremum filters in the grid's own type (a minimum or maximum is one of the values: exact).
// Periodic grids use scipy's 'wrap' extension, regions of a box its 'reflect' one.
#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <array>
#include <vector>

#include "grid.h"
#include "numpy_ops.h"

namespace lamina {

enum class Edge { wrap, reflect };

// The index a line of length n reads for position i (any integer) under the extension mode.
inline int64_t extend_index(int64_t i, int64_t n, Edge e) {
    if (i >= 0 && i < n) return i;
    if (e == Edge::wrap) return py_mod(i, n);
    int64_t m = py_mod(i, 2 * n);
    return m < n ? m : 2 * n - 1 - m;
}

// scipy's _gaussian_kernel1d(sigma, 0, int(4 sigma + 0.5)): exp(-0.5 / sigma^2 x^2) over its pairwise sum.
inline std::vector<double> gaussian_weights(double sigma, double truncate = 4.0) {
    int64_t lw = int64_t(truncate * sigma + 0.5);
    double c = -0.5 / (sigma * sigma);
    std::vector<double> w(size_t(2 * lw + 1));
    for (int64_t x = -lw; x <= lw; x++) w[size_t(x + lw)] = std::exp(c * double(x * x));
    double s = pairwise_sum(w.data(), int64_t(w.size()));
    for (auto& v : w) v = v / s;
    return w;
}

// Whether scipy's symmetric correlation loop was compiled with a fused multiply-add on this platform: the macOS arm64
// wheels are (clang contracts acc + pair * w there; measured with scipy 1.17 on an M1: the fused steps match its
// float64 smoothing in every value, the plain ones differ by up to 3 ulp), the x86-64 Linux ones are not. Set once
// before smoothing to change it.
inline bool& scipy_fma() {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    static bool f = true;
#else
    static bool f = false;
#endif
    return f;
}

namespace detail {

// One output of scipy's symmetric correlation (NI_Correlate1D): x[0] w0, then (x[-j] + x[j]) w_j from the outermost in.
template <bool FMA>
inline double corr_sym(const double* x, int64_t stride, const double* w, int64_t s1) {
    double acc = x[0] * w[s1];
    for (int64_t j = s1; j >= 1; j--) {
        double pair = x[-j * stride] + x[j * stride];
        if constexpr (FMA) acc = std::fma(pair, w[s1 - j], acc);
        else acc = acc + pair * w[s1 - j];
    }
    return acc;
}

// corr_sym for 'len' outputs at once, each a row of 'lane' values ('lane' 1: the outputs of one line): y[i] from the
// rows x[i - s1 .. i + s1] (row stride 'lane'). Every value takes corr_sym's steps in corr_sym's order; the loops only
// run over many values side by side, so the sums are the same to the last bit.
template <bool FMA>
inline void corr_sym_rows(const double* x, int64_t lane, int64_t len, const double* w, int64_t s1, double* y) {
    const double w0 = w[s1];
    if (lane == 1) {
        for (int64_t i = 0; i < len; i++) y[i] = x[i] * w0;
        for (int64_t j = s1; j >= 1; j--) {
            const double wj = w[s1 - j];
            const double* lo = x - j;
            const double* hi = x + j;
            for (int64_t i = 0; i < len; i++) {
                const double pair = lo[i] + hi[i];
                if constexpr (FMA) y[i] = std::fma(pair, wj, y[i]);
                else y[i] = y[i] + pair * wj;
            }
        }
        return;
    }
    for (int64_t i = 0; i < len; i++) {
        const double* c = x + i * lane;
        double* out = y + i * lane;
        for (int64_t k = 0; k < lane; k++) out[k] = c[k] * w0;
        for (int64_t j = s1; j >= 1; j--) {
            const double wj = w[s1 - j];
            const double* lo = c - j * lane;
            const double* hi = c + j * lane;
            for (int64_t k = 0; k < lane; k++) {
                const double pair = lo[k] + hi[k];
                if constexpr (FMA) out[k] = std::fma(pair, wj, out[k]);
                else out[k] = out[k] + pair * wj;
            }
        }
    }
}

// Filter every line of 'g' along 'axis' in place. op(x, lane, len, y) fills y[i * lane + k] (i < len, k < lane) from
// x, where x[i * lane + k] is position i of line k and positions -ext_lo .. len + ext_hi - 1 are readable (the edge
// extension). Along the fastest axis each line is its own bundle (lane 1); along a slower axis a bundle is all the
// lines through one row of the fastest axis, so a pass reads whole rows.
// B: the type the lines are worked in (double: scipy's; the extremum filters keep the grid's own, which is exact).
template <class B = double, class T, class Op>
void along_axis(Grid<T>& g, int axis, int64_t ext_lo, int64_t ext_hi, Edge edge, Op op) {
    int64_t n0 = g.n0, n1 = g.n1, n2 = g.n2;
    if (n2 == 1 && axis < 2) {          // a plane (n2 1): rows n0 x n1 taken as 1 x n0 x n1, so a pass along its rows
        n2 = n1, n1 = n0, n0 = 1;       // reads whole rows side by side, not a column a value at a time (the same
        axis += 1;                      // sums: only the order the lines are visited in changes)
    }
    if (axis == 2) {
        const int64_t len = n2;
#pragma omp parallel
        {
            std::vector<B> buf(size_t(len + ext_lo + ext_hi)), out{};
            out.resize(static_cast<size_t>(len));
#pragma omp for schedule(static)
            for (int64_t r = 0; r < n0 * n1; r++) {
                T* line = &g.v[size_t(r * n2)];
                for (int64_t i = -ext_lo; i < len + ext_hi; i++) buf[size_t(i + ext_lo)] = B(line[extend_index(i, len, edge)]);
                op(buf.data() + ext_lo, int64_t(1), len, out.data());
                for (int64_t i = 0; i < len; i++) line[i] = T(out[size_t(i)]);
            }
        }
        return;
    }
    const int64_t len = axis == 0 ? n0 : n1;
    const int64_t outer = axis == 0 ? n1 : n0;           // the other slow axis
    // bundle width: a part of a row of the fastest axis, so there are bundles for every thread, and narrow enough for a
    // bundle's line buffers (in and out) to stay in a core's cache (~1 MiB): 256 values at most, 16 at least (a 512^3
    // smoothing of 10 cells takes 64: 1.4x faster than 256 on a 2 MiB-L2 Xeon, the same sums)
    const int64_t fit = int64_t(1 << 20) / (int64_t(sizeof(B)) * 2 * (len + ext_lo + ext_hi));
    int64_t kLane = 16;
    while (kLane < 256 && 2 * kLane <= fit) kLane *= 2;
    const int64_t width = std::min<int64_t>(n2, kLane), parts = (n2 + width - 1) / width;
#pragma omp parallel
    {
        std::vector<B> buf(size_t((len + ext_lo + ext_hi) * width)), out{};
        out.resize(size_t(len * width));
#pragma omp for schedule(static)
        for (int64_t op_i = 0; op_i < outer * parts; op_i++) {
            const int64_t o = op_i / parts, k0 = (op_i % parts) * width, lane = std::min(width, n2 - k0);
            auto at = [&](int64_t i) -> T* {
                return (axis == 0 ? &g.v[size_t((i * n1 + o) * n2)] : &g.v[size_t((o * n1 + i) * n2)]) + k0;
            };
            for (int64_t i = -ext_lo; i < len + ext_hi; i++) {
                const T* row = at(extend_index(i, len, edge));
                B* b = &buf[size_t((i + ext_lo) * lane)];
                for (int64_t k = 0; k < lane; k++) b[k] = B(row[k]);
            }
            op(buf.data() + ext_lo * lane, lane, len, out.data());
            for (int64_t i = 0; i < len; i++) {
                T* row = at(i);
                const B* b = &out[size_t(i * lane)];
                for (int64_t k = 0; k < lane; k++) row[k] = T(b[k]);
            }
        }
    }
}

}  // namespace detail

// scipy.ndimage.gaussian_filter(g, sigma, mode) in place over the grid's own axes (2 for a 2D grid).
template <class T>
void gaussian_filter(Grid<T>& g, double sigma, Edge edge) {
    if (!(sigma > 0)) return;
    const std::vector<double> w = gaussian_weights(sigma);
    const int64_t s1 = int64_t(w.size()) / 2;
    const bool fma = scipy_fma();
    for (int axis = 0; axis < g.dim; axis++) {
        if (g.extent(axis) < 1) continue;
        detail::along_axis(g, axis, s1, s1, edge, [&](const double* x, int64_t lane, int64_t len, double* y) {
            if (fma) detail::corr_sym_rows<true>(x, lane, len, w.data(), s1, y);
            else detail::corr_sym_rows<false>(x, lane, len, w.data(), s1, y);
        });
    }
}

// ... with a sigma of its own along each axis (a plane of rectangular cells smoothed by one length); 0: not along it
template <class T>
void gaussian_filter_axes(Grid<T>& g, const std::array<double, 3>& sigma, Edge edge) {
    const bool fma = scipy_fma();
    for (int axis = 0; axis < g.dim; axis++) {
        if (g.extent(axis) < 1 || !(sigma[size_t(axis)] > 0)) continue;
        const std::vector<double> w = gaussian_weights(sigma[size_t(axis)]);
        const int64_t s1 = int64_t(w.size()) / 2;
        detail::along_axis(g, axis, s1, s1, edge, [&](const double* x, int64_t lane, int64_t len, double* y) {
            if (fma) detail::corr_sym_rows<true>(x, lane, len, w.data(), s1, y);
            else detail::corr_sym_rows<false>(x, lane, len, w.data(), s1, y);
        });
    }
}

// The minimum (or maximum) over a box of 'size' cells a side, in place: separable 1D passes (van Herk / Gil-Werman),
// the lines of a bundle side by side.
template <class T>
void box_extremum_filter(Grid<T>& g, int size, Edge edge, bool maximum = false) {
    if (size <= 1) return;
    const int64_t lo = size / 2, hi = size - 1 - lo;
    auto pass = [&](auto max_tag) {
        constexpr bool kMax = decltype(max_tag)::value;
        auto better = [](T a, T b) { return kMax ? (a > b ? a : b) : (a < b ? a : b); };
        for (int axis = 0; axis < g.dim; axis++) {
            detail::along_axis<T>(g, axis, lo, hi, edge, [&](const T* x, int64_t lane, int64_t len, T* y) {
                // window of output i: x[i - lo .. i + hi]; prefix and suffix extrema over blocks of 'size'
                const int64_t total = len + lo + hi;
                thread_local std::vector<T> pre, suf;
                pre.resize(static_cast<size_t>(total * lane));
                suf.resize(static_cast<size_t>(total * lane));
                const T* base = x - lo * lane;
                for (int64_t s = 0; s < total; s += size) {
                    const int64_t e = std::min(total, s + size);
                    T* p = &pre[size_t(s * lane)];
                    for (int64_t k = 0; k < lane; k++) p[k] = base[s * lane + k];
                    for (int64_t t = s + 1; t < e; t++) {
                        const T* prev = &pre[size_t((t - 1) * lane)];
                        const T* b = base + t * lane;
                        T* cur = &pre[size_t(t * lane)];
                        for (int64_t k = 0; k < lane; k++) cur[k] = better(prev[k], b[k]);
                    }
                    T* q = &suf[size_t((e - 1) * lane)];
                    for (int64_t k = 0; k < lane; k++) q[k] = base[(e - 1) * lane + k];
                    for (int64_t t = e - 2; t >= s; t--) {
                        const T* next = &suf[size_t((t + 1) * lane)];
                        const T* b = base + t * lane;
                        T* cur = &suf[size_t(t * lane)];
                        for (int64_t k = 0; k < lane; k++) cur[k] = better(next[k], b[k]);
                    }
                }
                for (int64_t i = 0; i < len; i++) {
                    const int64_t a = i, b = i + size - 1;   // window in 'base' indices
                    const T* sa = &suf[size_t(a * lane)];
                    T* out = y + i * lane;
                    if (b < total) {
                        const T* pb = &pre[size_t(b * lane)];
                        for (int64_t k = 0; k < lane; k++) out[k] = better(sa[k], pb[k]);
                    } else {
                        for (int64_t k = 0; k < lane; k++) out[k] = sa[k];
                    }
                }
            });
        }
    };
    if (maximum) pass(std::true_type{});
    else pass(std::false_type{});
}

}  // namespace lamina
