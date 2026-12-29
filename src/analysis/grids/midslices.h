// The three middle slices of a periodic grid, smoothed or not, from the slabs around them only: what scipy's
// gaussian_filter (mode 'wrap', truncate 4) of the whole cube gives on those slices, each 1D pass stored in the grid's
// precision. Shared by 'lamina shear' and 'lamina slices'.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include <omp.h>

#include "../base/grid.h"
#include "../base/ndfilter.h"

namespace lamina {
namespace midslices {

inline int64_t radius_of(double sigma) { return sigma > 0 ? int64_t(4.0 * sigma + 0.5) : 0; }

inline int64_t wrap(int64_t i, int64_t n) { return ((i % n) + n) % n; }

// The slabs around the middle slices that one component's smoothing needs (offsets -r .. r from p = n // 2, wrapped;
// repeats where 2 r + 1 > n): b0 (2r+1, n, n) the planes i = p + o, b1 (n, 2r+1, n) the rows j = p + o, b2 (n, n,
// 2r+1) the columns k = p + o.
template <class T>
struct Slabs {
    int64_t n = 0, r = 0, m = 0, p = 0;
    std::vector<T> b0, b1, b2;
    Slabs(int64_t n_, int64_t r_) : n(n_), r(r_), m(2 * r_ + 1), p(n_ / 2) {
        b0.resize(size_t(m * n * n));
        b1.resize(size_t(n * m * n));
        b2.resize(size_t(n * n * m));
    }
    // plane i of the component (n x n values, scaled), into the slabs
    void take_plane(int64_t i, const T* plane) {
        for (int64_t o = 0; o < m; o++)
            if (wrap(p - r + o, n) == i) std::copy(plane, plane + n * n, &b0[size_t(o * n * n)]);
        for (int64_t o = 0; o < m; o++) {
            const int64_t j = wrap(p - r + o, n);
            std::copy(plane + j * n, plane + (j + 1) * n, &b1[size_t((i * m + o) * n)]);
        }
        for (int64_t j = 0; j < n; j++)
            for (int64_t o = 0; o < m; o++) b2[size_t((i * n + j) * m + o)] = plane[j * n + wrap(p - r + o, n)];
    }
};

// One gaussian pass's output at the centre of 2 s1 + 1 values x[-s1 .. s1] (stride apart), as scipy's
// correlate1d gives it, stored in T.
template <class T>
T centre(const T* x, int64_t stride, const std::vector<double>& w, int64_t s1) {
    double buf[1024];
    std::vector<double> big;
    double* b = buf;
    if (2 * s1 + 1 > 1024) {
        big.resize(size_t(2 * s1 + 1));
        b = big.data();
    }
    for (int64_t o = -s1; o <= s1; o++) b[o + s1] = double(x[o * stride]);
    const double v = scipy_fma() ? detail::corr_sym<true>(b + s1, 1, w.data(), s1)
                                 : detail::corr_sym<false>(b + s1, 1, w.data(), s1);
    return T(v);
}

template <class T>
void gaussian_pass(Grid<T>& g, int axis, const std::vector<double>& w) {
    const int64_t s1 = int64_t(w.size()) / 2;
    const bool fma = scipy_fma();
    detail::along_axis(g, axis, s1, s1, Edge::wrap, [&](const double* x, int64_t lane, int64_t len, double* y) {
        if (fma) detail::corr_sym_rows<true>(x, lane, len, w.data(), s1, y);
        else detail::corr_sym_rows<false>(x, lane, len, w.data(), s1, y);
    });
}

// The three middle slices of one component smoothed at sigma (scipy's gaussian_filter, mode 'wrap'), from its slabs:
// out[d] is the n x n slice normal to axis d, row-major over the other two axes.
template <class T>
std::array<std::vector<T>, 3> smoothed_slices(const Slabs<T>& s, double sigma) {
    const int64_t n = s.n, m = s.m, r = s.r;
    std::array<std::vector<T>, 3> out;
    if (!(sigma > 0)) {                                   // no smoothing: the field as it is
        out[0].assign(s.b0.begin() + r * n * n, s.b0.begin() + (r + 1) * n * n);
        out[1].resize(size_t(n * n));
        out[2].resize(size_t(n * n));
        for (int64_t i = 0; i < n; i++)
            for (int64_t k = 0; k < n; k++) out[1][size_t(i * n + k)] = s.b1[size_t((i * m + r) * n + k)];
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) out[2][size_t(i * n + j)] = s.b2[size_t((i * n + j) * m + r)];
        return out;
    }
    const std::vector<double> w = gaussian_weights(sigma);
    const int64_t s1 = int64_t(w.size()) / 2;             // <= r
    // slice normal to axis 0: the axis-0 pass at i = p, then axes 1 and 2 within the slice
    {
        Grid<T> g(3, 1, n, n);
#pragma omp parallel for schedule(static)
        for (int64_t jk = 0; jk < n * n; jk++) g.v[size_t(jk)] = centre(&s.b0[size_t(r * n * n + jk)], n * n, w, s1);
        gaussian_pass(g, 1, w);
        gaussian_pass(g, 2, w);
        out[0] = std::move(g.v);
    }
    // normal to axis 1: the axis-0 pass over the rows j = p - s1 .. p + s1, the axis-1 pass at j = p, then axis 2
    {
        const int64_t mm = 2 * s1 + 1;
        Grid<T> g(3, n, mm, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t q = 0; q < mm; q++)
                std::copy(&s.b1[size_t((i * m + r - s1 + q) * n)], &s.b1[size_t((i * m + r - s1 + q) * n)] + n,
                          &g.v[size_t((i * mm + q) * n)]);
        gaussian_pass(g, 0, w);
        Grid<T> pl(3, n, 1, n);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++)
            for (int64_t k = 0; k < n; k++) pl(i, 0, k) = centre(&g.v[size_t((i * mm + s1) * n + k)], n, w, s1);
        gaussian_pass(pl, 2, w);
        out[1] = std::move(pl.v);
    }
    // normal to axis 2: the axis-0 and axis-1 passes over the columns k = p - s1 .. p + s1, the axis-2 pass at k = p
    {
        const int64_t mm = 2 * s1 + 1;
        Grid<T> g(3, n, n, mm);
        for (int64_t ij = 0; ij < n * n; ij++)
            std::copy(&s.b2[size_t(ij * m + r - s1)], &s.b2[size_t(ij * m + r - s1)] + mm, &g.v[size_t(ij * mm)]);
        gaussian_pass(g, 0, w);
        gaussian_pass(g, 1, w);
        out[2].resize(size_t(n * n));
#pragma omp parallel for schedule(static)
        for (int64_t ij = 0; ij < n * n; ij++) out[2][size_t(ij)] = centre(&g.v[size_t(ij * mm + s1)], 1, w, s1);
    }
    return out;
}

}  // namespace midslices
}  // namespace lamina
