// Separable filters that give the same numbers as scipy.ndimage: gaussian_filter1d (truncate 4) and minimum_filter1d,
// axis 0 first, every line computed in double and stored back in the grid's type after each axis, as scipy does.
// Periodic grids use scipy's 'wrap' extension, regions of a box its 'reflect' one.
#pragma once
#include <algorithm>
#include <cmath>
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

// Whether scipy's symmetric correlation loop was compiled with a fused multiply-add on this platform (macOS arm64
// wheels: see tests); set once before smoothing.
inline bool& scipy_fma() {
    static bool f = false;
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

// Filter every line of 'g' along 'axis' in place. The lines are taken in bundles along the fastest axis, so a strided
// pass reads whole rows; each output value is the same arithmetic as scipy's.
template <class T, class Op>
void along_axis(Grid<T>& g, int axis, int64_t ext_lo, int64_t ext_hi, Edge edge, Op op) {
    const int64_t n0 = g.n0, n1 = g.n1, n2 = g.n2;
    if (axis == 2) {
        const int64_t len = n2;
#pragma omp parallel
        {
            std::vector<double> buf(size_t(len + ext_lo + ext_hi)), out{};
            out.resize(static_cast<size_t>(len));
#pragma omp for schedule(static)
            for (int64_t r = 0; r < n0 * n1; r++) {
                T* line = &g.v[size_t(r * n2)];
                for (int64_t i = -ext_lo; i < len + ext_hi; i++) buf[size_t(i + ext_lo)] = double(line[extend_index(i, len, edge)]);
                op(buf.data() + ext_lo, 1, len, out.data(), 1);
                for (int64_t i = 0; i < len; i++) line[i] = T(out[size_t(i)]);
            }
        }
        return;
    }
    const int64_t len = axis == 0 ? n0 : n1;
    const int64_t outer = axis == 0 ? n1 : n0;           // the other slow axis
    const int64_t lane = n2;                             // bundle width: a whole row of the fastest axis
#pragma omp parallel
    {
        std::vector<double> buf(size_t((len + ext_lo + ext_hi) * lane)), out{};
        out.resize(size_t(len * lane));
#pragma omp for schedule(static)
        for (int64_t o = 0; o < outer; o++) {
            auto at = [&](int64_t i) -> T* {
                return axis == 0 ? &g.v[size_t((i * n1 + o) * n2)] : &g.v[size_t((o * n1 + i) * n2)];
            };
            for (int64_t i = -ext_lo; i < len + ext_hi; i++) {
                const T* row = at(extend_index(i, len, edge));
                double* b = &buf[size_t((i + ext_lo) * lane)];
                for (int64_t k = 0; k < lane; k++) b[k] = double(row[k]);
            }
            for (int64_t k = 0; k < lane; k++) op(buf.data() + ext_lo * lane + k, lane, len, out.data() + k, lane);
            for (int64_t i = 0; i < len; i++) {
                T* row = at(i);
                const double* b = &out[size_t(i * lane)];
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
        detail::along_axis(g, axis, s1, s1, edge,
                           [&](const double* x, int64_t sx, int64_t len, double* y, int64_t sy) {
                               if (fma)
                                   for (int64_t i = 0; i < len; i++) y[i * sy] = detail::corr_sym<true>(x + i * sx, sx, w.data(), s1);
                               else
                                   for (int64_t i = 0; i < len; i++) y[i * sy] = detail::corr_sym<false>(x + i * sx, sx, w.data(), s1);
                           });
    }
}

// The minimum (or maximum) over a box of 'size' cells a side, in place: separable 1D passes (van Herk / Gil-Werman).
template <class T>
void box_extremum_filter(Grid<T>& g, int size, Edge edge, bool maximum = false) {
    if (size <= 1) return;
    const int64_t lo = size / 2, hi = size - 1 - lo;
    for (int axis = 0; axis < g.dim; axis++) {
        detail::along_axis(g, axis, lo, hi, edge, [&](const double* x, int64_t sx, int64_t len, double* y, int64_t sy) {
            // window of output i: x[i - lo .. i + hi]
            const int64_t total = len + lo + hi;
            thread_local std::vector<double> pre, suf;
            pre.resize(static_cast<size_t>(total));
            suf.resize(static_cast<size_t>(total));
            const double* base = x - lo * sx;
            auto better = [maximum](double a, double b) { return maximum ? (a > b ? a : b) : (a < b ? a : b); };
            for (int64_t s = 0; s < total; s += size) {
                int64_t e = std::min(total, s + size);
                pre[size_t(s)] = base[s * sx];
                for (int64_t t = s + 1; t < e; t++) pre[size_t(t)] = better(pre[size_t(t - 1)], base[t * sx]);
                suf[size_t(e - 1)] = base[(e - 1) * sx];
                for (int64_t t = e - 2; t >= s; t--) suf[size_t(t)] = better(suf[size_t(t + 1)], base[t * sx]);
            }
            for (int64_t i = 0; i < len; i++) {
                int64_t a = i, b = i + size - 1;   // window in 'base' indices
                y[i * sy] = (b < total) ? better(suf[size_t(a)], pre[size_t(b)]) : suf[size_t(a)];
            }
        });
    }
}

}  // namespace lamina
