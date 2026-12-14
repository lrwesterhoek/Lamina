// Fourier-space operations on a periodic grid with FFTW: second derivatives sampled at chosen cells, and the potential
// of a density contrast. Spectrum (float) is the Python pipeline's float32 transform: the wave numbers numpy's
// 2 pi fftfreq(n, d) rounded to float32, every product formed in float32. SpectrumD transforms the same float32 grid
// in double precision. A 2D grid (n0, n1, 1) is transformed over its two axes.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "grid.h"

namespace lamina {

using Cell = std::array<int64_t, 3>;

// Threads FFTW may use; call once before the first transform.
void fftw_threads(int n);

// The real-to-complex transform of one grid, kept while quantities are derived from it. Memory: the spectrum and
// one work copy, each about half the grid's cells as complex R (sizeof(R) bytes per cell each).
template <class R>
class SpectrumT {
public:
    // 'd' is the length the wave numbers are measured in (1: per cell).
    explicit SpectrumT(const Grid<float>& g, double d = 1.0);
    ~SpectrumT();
    SpectrumT(const SpectrumT&) = delete;
    SpectrumT& operator=(const SpectrumT&) = delete;

    // d^2 f / dx_a dx_b at each of 'cells' (axes a, b < dim): the inverse transform of -(k_a k_b) F.
    std::vector<double> second_derivative_at(int a, int b, const std::vector<Cell>& cells);

    // The inverse transform of factor(k0, k1, k2) F over the whole grid (k2 = 0 in 2D), rounded to float32; 'factor'
    // gives the multiplier of each mode in R, and (complex) F times it is formed in R (float32 as numpy does).
    template <class Factor>
    Grid<float> filtered(Factor factor);

    // Measure the wave numbers in units of 'd' from now on (the spectrum itself is unchanged).
    void set_spacing(double d);

    int dim() const { return dim_; }

private:
    int64_t mode(int64_t i, int64_t j, int64_t l) const { return (i * nmid_ + j) * h_ + l; }
    R real_at(int64_t i, int64_t j, int64_t l) const { return work_[size_t((i * nmid_ + j) * 2 * h_ + l)]; }
    void inverse();                      // work_ := c2r(work_) / N, in place
    // (axis-0 index, middle index, last index) of a cell (the middle one is 0 in 2D)
    std::array<int64_t, 3> split(const Cell& c) const { return dim_ == 3 ? c : Cell{c[0], 0, c[1]}; }

    int dim_;
    int64_t n0_, nmid_, nlast_, h_;      // h_ = nlast_/2 + 1 modes along the last axis
    int64_t ncells_;
    std::vector<R> spec_, work_;         // interleaved complex; work_ is also the padded real array of the c2r
    std::array<std::vector<R>, 3> kv_;   // per transformed axis (axis 0, middle, last)
    void* plan_ = nullptr;               // the in-place c2r of work_
};

using Spectrum = SpectrumT<float>;
using SpectrumD = SpectrumT<double>;

// The potential of the density contrast 'delta' of a periodic box of side box_mpc: nabla^2 phi = 4 pi G rho_bar delta
// with G = 1 and the k = 0 mode zero (pipeline.potential_from_delta).
Grid<float> potential_from_delta(const Grid<float>& delta, double box_mpc, double rho_bar);
// The same from a spectrum already taken of the contrast (its wave numbers are reset to per Mpc).
template <class R>
Grid<float> potential(SpectrumT<R>& s, double cell_mpc, double rho_bar);

template <class R>
template <class Factor>
Grid<float> SpectrumT<R>::filtered(Factor factor) {
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < h_; l++) {
                const R f = dim_ == 3 ? factor(kv_[0][size_t(i)], kv_[1][size_t(j)], kv_[2][size_t(l)])
                                      : factor(kv_[0][size_t(i)], kv_[2][size_t(l)], R(0));
                const size_t m = size_t(mode(i, j, l));
                work_[2 * m] = spec_[2 * m] * f;
                work_[2 * m + 1] = spec_[2 * m + 1] * f;
            }
    inverse();
    Grid<float> out(dim_, n0_, dim_ == 3 ? nmid_ : nlast_, dim_ == 3 ? nlast_ : 1);
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < nlast_; l++) {
                if (dim_ == 3) out(i, j, l) = float(real_at(i, j, l));
                else out(i, l, 0) = float(real_at(i, 0, l));
            }
    return out;
}

}  // namespace lamina
