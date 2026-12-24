// Fourier-space operations on a periodic grid with FFTW: second derivatives sampled at chosen cells, and the potential
// of a density contrast. Spectrum (float) is the Python pipeline's float32 transform: the wave numbers numpy's
// 2 pi fftfreq(n, d) rounded to float32, every product formed in float32. SpectrumD transforms the same float32 grid
// in double precision. A 2D grid (n0, n1, 1) is transformed over its two axes.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "grid.h"

namespace lamina {

using Cell = std::array<int64_t, 3>;

// Threads FFTW may use; call once before the first transform.
void fftw_threads(int n);
// 'make' (which plans FFTW transforms) run with the planner at one thread, then back at fftw_threads' count: plans run
// side by side on threads of their own (each a plane's transform), not each on many
void plan_one_threaded(const std::function<void()>& make);
// for a program that plans transforms on several of its threads: FFTW's planner made to take them one at a time; call
// once before the first transform
void fftw_shared();
// plans made while this lives run on n threads, then again on fftw_threads' count
class PlannerThreads {
public:
    explicit PlannerThreads(int n);
    ~PlannerThreads();
    PlannerThreads(const PlannerThreads&) = delete;
    PlannerThreads& operator=(const PlannerThreads&) = delete;

private:
    int was_;
};

// The real-to-complex transform of one grid, kept while quantities are derived from it. Memory: the spectrum, about
// half the grid's cells as complex R (sizeof(R) bytes per cell), and from the first whole-grid inverse transform on
// (second_derivative_at, first_derivative, filtered) one work copy of the same size. hessian_at and
// filtered(factor, true) need no work copy.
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

    // All six second derivatives of a 3D grid at each of 'cells' (00, 01, 02, 11, 12, 22; 6 per cell): what the
    // inverse transforms of -(k_a k_b) F give there (FFTW's c2r: Re of the sum over the half spectrum, the last axis's
    // modes other than 0 and n/2 counted twice), evaluated only at those cells: the inverse transform along the middle
    // axis of F, k_1 F and k_1^2 F slab by slab, then per cell the sums over the first and last axes. About one inverse
    // transform's work and no second grid-sized array, where the six full transforms take six; the same values to
    // rounding (the sums are added in another order). Deterministic: no sum depends on the number of threads.
    std::vector<double> hessian_at(const std::vector<Cell>& cells);

    // d f / dx_a over the whole grid, rounded to float32: the inverse transform of (i k_a) F (pipeline's gradient:
    // the product (0 + i k)(re + i im) = (-k im, k re), formed in R).
    Grid<float> first_derivative(int a);

    // The inverse transform of factor(k0, k1, k2) F over the whole grid (k2 = 0 in 2D), rounded to float32; 'factor'
    // gives the multiplier of each mode in R, and (complex) F times it is formed in R (float32 as numpy does).
    // last: transform the spectrum itself, in place, instead of a work copy (the same values; the spectrum is used
    // up, and any later call throws std::logic_error).
    template <class Factor>
    Grid<float> filtered(Factor factor, bool last = false);
    // The same with the multiplier of each mode given by its indices: factor_at(i, j, l) for mode (i, j, l) of the
    // transform (axis 0, the middle axis (0 in 2D), the last axis's 0 .. n/2).
    template <class FactorAt>
    Grid<float> filtered_at(FactorAt factor_at, bool last = false);

    // Multiply every mode by factor(k0, k1, k2) (as for filtered), in place: what is derived from here on is of the
    // filtered grid, without a transform there and back.
    template <class Factor>
    void apply(Factor factor);

    // The spectrum as it is, interleaved, mode (i, j, l) at 2 ((i n1 + j) (n/2 + 1) + l), and an axis's wave numbers
    const R* modes() const {
        need_spectrum();
        return spec_.data();
    }
    const std::vector<R>& wave_numbers_of(int axis) const { return kv_[size_t(axis)]; }

    // Measure the wave numbers in units of 'd' from now on (the spectrum itself is unchanged).
    void set_spacing(double d);

    int dim() const { return dim_; }

private:
    int64_t mode(int64_t i, int64_t j, int64_t l) const { return (i * nmid_ + j) * h_ + l; }
    R real_at(const std::vector<R>& a, int64_t i, int64_t j, int64_t l) const {
        return a[size_t((i * nmid_ + j) * 2 * h_ + l)];
    }
    R real_at(int64_t i, int64_t j, int64_t l) const { return real_at(work_, i, j, l); }
    void need_spectrum() const;          // throws once filtered(..., true) has used the spectrum up
    void need_work();                    // allocates work_ and plans its c2r, the first time
    R inverse();                         // work_ := c2r(work_), in place; returns the 1 / N it still needs
    R inverse_spectrum();                // spec_ := c2r(spec_), in place (the spectrum is used up); the same 1 / N
    // (axis-0 index, middle index, last index) of a cell (the middle one is 0 in 2D)
    std::array<int64_t, 3> split(const Cell& c) const { return dim_ == 3 ? c : Cell{c[0], 0, c[1]}; }

    int dim_;
    int64_t n0_, nmid_, nlast_, h_;      // h_ = nlast_/2 + 1 modes along the last axis
    int64_t ncells_;
    std::vector<R> spec_, work_;         // interleaved complex; work_ is also the padded real array of the c2r
    std::array<std::vector<R>, 3> kv_;   // per transformed axis (axis 0, middle, last)
    void* plan_ = nullptr;               // the in-place c2r of work_ (made with work_)
    bool used_up_ = false;               // filtered(..., true) transformed the spectrum itself
};

using Spectrum = SpectrumT<float>;
using SpectrumD = SpectrumT<double>;

// scipy's gaussian_filter of a periodic 3D grid (truncate 4, mode 'wrap') at sigma cells, as one product in Fourier space:
// the grid's transform (double) times, per axis, the DFT of the very kernel scipy samples (gaussian_weights, wrapped on
// the axis), the inverse rounded once to float32. The same cyclic convolution; only the rounding differs (scipy stores
// each axis's pass in float32, ~1e-7 of the values): it is the double-precision smoothing rounded to float32 in nearly
// every cell. Two double transforms against 3 (8 sigma + 1) products a cell: faster only for wide kernels (4 cloud cores,
// 512^3: 3.3 s against the passes' 4.1 s at sigma 20 cells, 2.7 against 1.9 at 10). Memory: the spectrum, ~8 bytes a
// cell, beside the grid while it is transformed, then beside the smoothed grid (the grid's own memory goes in between).
// sigma <= 0: unchanged.
// wide: also g smoothed over wide_sigma cells, from the same transform (its own call's values; a second array of the
// spectrum's size while both are made).
void gaussian_filter_fourier(Grid<float>& g, double sigma, double wide_sigma = 0, Grid<float>* wide = nullptr);

// The potential of the density contrast 'delta' of a periodic box of side box_mpc: nabla^2 phi = 4 pi G rho_bar delta
// with G = 1 and the k = 0 mode zero (pipeline.potential_from_delta).
Grid<float> potential_from_delta(const Grid<float>& delta, double box_mpc, double rho_bar);
// The same from a spectrum already taken of the contrast (its wave numbers are reset to per Mpc). last: the
// spectrum's final use (filtered(..., true): no work copy).
template <class R>
Grid<float> potential(SpectrumT<R>& s, double cell_mpc, double rho_bar, bool last = false);

template <class R>
template <class Factor>
Grid<float> SpectrumT<R>::filtered(Factor factor, bool last) {
    return filtered_at([&](int64_t i, int64_t j, int64_t l) {
        return dim_ == 3 ? factor(kv_[0][size_t(i)], kv_[1][size_t(j)], kv_[2][size_t(l)])
                         : factor(kv_[0][size_t(i)], kv_[2][size_t(l)], R(0));
    }, last);
}

template <class R>
template <class Factor>
void SpectrumT<R>::apply(Factor factor) {
    need_spectrum();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < h_; l++) {
                const R f = dim_ == 3 ? factor(kv_[0][size_t(i)], kv_[1][size_t(j)], kv_[2][size_t(l)])
                                      : factor(kv_[0][size_t(i)], kv_[2][size_t(l)], R(0));
                const size_t m = size_t(mode(i, j, l));
                spec_[2 * m] *= f;
                spec_[2 * m + 1] *= f;
            }
}

template <class R>
template <class FactorAt>
Grid<float> SpectrumT<R>::filtered_at(FactorAt factor_at, bool last) {
    need_spectrum();
    if (!last) need_work();
    std::vector<R>& dst = last ? spec_ : work_;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < h_; l++) {
                const R f = factor_at(i, j, l);
                const size_t m = size_t(mode(i, j, l));
                dst[2 * m] = spec_[2 * m] * f;
                dst[2 * m + 1] = spec_[2 * m + 1] * f;
            }
    const R scale = last ? inverse_spectrum() : inverse();
    Grid<float> out(dim_, n0_, dim_ == 3 ? nmid_ : nlast_, dim_ == 3 ? nlast_ : 1);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < nlast_; l++) {
                if (dim_ == 3) out(i, j, l) = float(real_at(dst, i, j, l) * scale);
                else out(i, l, 0) = float(real_at(dst, i, 0, l) * scale);
            }
    if (last) std::vector<R>().swap(spec_);
    return out;
}

}  // namespace lamina
