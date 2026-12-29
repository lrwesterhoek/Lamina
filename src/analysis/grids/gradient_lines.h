// The spectral gradient of a periodic (n, n, n, 3) velocity grid, line by line: d v_a / d x_b needs the transforms along
// axis b alone (those along the other two axes and back cancel), so each derivative is a filter of the grid's lines along
// b (line_filter.h) with the wave numbers of meanfield_fft.h, the Nyquist mode zeroed. Half the transforms of the
// three-dimensional way, and nothing but the derivatives along x has to be held for the whole box.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "../base/line_filter.h"
#include "meanfield_fft.h"

namespace lamina::mfdetail {

// R: the grid's precision. The lines are transformed in double, the values rounded to R once.
template <class R>
class GradientLines {
public:
    using Filter = LineFilter<double>;
    static constexpr int64_t P = Filter::P;
    GradientLines(int64_t n, double box) : n_(n), d_(n, wavenumbers(n, box, true), true) {}

    // each thread's own buffers
    struct Work {
        AlignedArray<double> x, work;
        std::vector<R> block;
        explicit Work(const GradientLines& g) : x(g.d_.buffer()), work(g.d_.buffer()), block(size_t(g.n_ * kBlock)) {}
    };

    // 'v' (the whole grid, components side by side) becomes its derivative along x
    void along_x(R* v) const {
        const int64_t layer = n_ * n_ * 3, blocks = (layer + kBlock - 1) / kBlock;
#pragma omp parallel
        {
            Work w(*this);
#pragma omp for schedule(static)
            for (int64_t b = 0; b < blocks; b++) {
                const int64_t q0 = b * kBlock, m = std::min(kBlock, layer - q0);
                for (int64_t i = 0; i < n_; i++) std::copy_n(v + i * layer + q0, m, w.block.data() + i * kBlock);
                lines(w.block.data(), kBlock, m, w.block.data(), kBlock, w);
                for (int64_t i = 0; i < n_; i++) std::copy_n(w.block.data() + i * kBlock, m, v + i * layer + q0);
            }
        }
    }
    // the derivative along y of an x-layer (n, n, 3)
    void along_y(const R* v, R* out, Work& w) const { lines(v, n_ * 3, n_ * 3, out, n_ * 3, w); }
    // along z, of the rows j0 .. j1 of an x-layer: out[(j - j0) n + l][a]
    void along_z(const R* v, int64_t j0, int64_t j1, R* out, Work& w) const {
        double* const x = w.x.data();
        for (int a = 0; a < 3; a++)
            for (int64_t j = j0; j < j1; j += P) {
                const int64_t m = std::min(P, j1 - j);
                for (int64_t l = 0; l < n_; l++) {
                    double* const to = x + P * l;
                    const R* const from = v + (j * n_ + l) * 3 + a;
                    for (int64_t q = 0; q < m; q++) to[q] = double(from[q * n_ * 3]);
                    for (int64_t q = m; q < P; q++) to[q] = 0.0;
                }
                const double* const r = d_.apply(x, w.work.data());
                for (int64_t q = 0; q < m; q++) {
                    R* const to = out + (j - j0 + q) * n_ * 3 + a;
                    for (int64_t l = 0; l < n_; l++) to[l * 3] = R(r[P * l + q]);
                }
            }
    }

    // One output component, sum coef d v_a / d x_b over 'terms' (summed in double, in their order, at most one of them
    // along x), of the whole velocity grid 'v' into 'out' (n^3). Once 'cancel' is set the rest is left out
    void component(const R* v, const std::vector<Term>& terms, R* out, const std::atomic<bool>* cancel = nullptr) const {
        const int64_t layer = n_ * n_;
        for (const Term& t : terms)
            if (t.b == 0) x_component(v, t.a, out, cancel);
#pragma omp parallel
        {
            Work w(*this);
            std::vector<R> plane(static_cast<size_t>(layer)), d(static_cast<size_t>(layer));
            std::vector<double> sum(static_cast<size_t>(layer));
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < n_; i++) {
                if (cancel && cancel->load(std::memory_order_relaxed)) continue;
                std::fill(sum.begin(), sum.end(), 0.0);
                for (const Term& t : terms) {
                    const R* from = out + i * layer;
                    if (t.b != 0) {
                        R* const p = plane.data();
                        const R* const g = v + i * layer * 3 + t.a;
                        for (int64_t c = 0; c < layer; c++) p[c] = g[c * 3];
                        if (t.b == 1) {
                            lines(p, n_, n_, d.data(), n_, w);
                        } else {
                            for (int64_t j = 0; j < n_; j += P) {
                                const int64_t m = std::min(P, n_ - j);
                                lines_in<P>(p + j * n_, n_, n_, m, w.x.data());
                                lines_out<P>(d_.apply(w.x.data(), w.work.data()), n_, m, d.data() + j * n_, n_);
                            }
                        }
                        from = d.data();
                    }
                    for (int64_t c = 0; c < layer; c++) sum[size_t(c)] += t.coef * double(from[c]);
                }
                R* const to = out + i * layer;
                for (int64_t c = 0; c < layer; c++) to[c] = R(sum[size_t(c)]);
            }
        }
    }

private:
    static constexpr int64_t kBlock = 256;   // values copied together from each layer: a multiple of P
    static_assert(kBlock % P == 0);
    int64_t n_;
    Filter d_;

    // d v_a / dx of the whole grid
    void x_component(const R* v, int a, R* out, const std::atomic<bool>* cancel) const {
        const int64_t layer = n_ * n_, blocks = (n_ + kBlock - 1) / kBlock;
#pragma omp parallel
        {
            Work w(*this);
#pragma omp for collapse(2) schedule(static)
            for (int64_t j = 0; j < n_; j++)
                for (int64_t b = 0; b < blocks; b++) {
                    if (cancel && cancel->load(std::memory_order_relaxed)) continue;
                    const int64_t at = j * n_ + b * kBlock, m = std::min(kBlock, n_ - b * kBlock);
                    for (int64_t i = 0; i < n_; i++) {
                        const R* const from = v + (i * layer + at) * 3 + a;
                        R* const to = w.block.data() + i * kBlock;
                        for (int64_t l = 0; l < m; l++) to[l] = from[l * 3];
                    }
                    lines(w.block.data(), kBlock, m, w.block.data(), kBlock, w);
                    for (int64_t i = 0; i < n_; i++) std::copy_n(w.block.data() + i * kBlock, m, out + i * layer + at);
                }
        }
    }

    // 'count' lines side by side: value j of line q at from[j stride + q]
    void lines(const R* from, int64_t stride, int64_t count, R* to, int64_t to_stride, Work& w) const {
        double* const x = w.x.data();
        for (int64_t q = 0; q < count; q += P) {
            const int64_t m = std::min(P, count - q);
            for (int64_t j = 0; j < n_; j++) {
                const R* const f = from + j * stride + q;
                double* const t = x + P * j;
                if (m == P) {
                    for (int64_t l = 0; l < P; l++) t[l] = double(f[l]);
                } else {
                    for (int64_t l = 0; l < P; l++) t[l] = l < m ? double(f[l]) : 0.0;
                }
            }
            const double* const r = d_.apply(x, w.work.data());
            for (int64_t j = 0; j < n_; j++) {
                const double* const f = r + P * j;
                R* const t = to + j * to_stride + q;
                for (int64_t l = 0; l < m; l++) t[l] = R(f[l]);
            }
        }
    }
};

}  // namespace lamina::mfdetail
