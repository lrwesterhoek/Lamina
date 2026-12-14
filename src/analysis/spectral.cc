#include "spectral.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <fftw3.h>

namespace lamina {

namespace {

// numpy's fftfreq(n, d) (signed for a full axis, the first n/2 + 1 for rfftfreq), times 2 pi, rounded to R.
template <class R>
std::vector<R> wave_numbers(int64_t n, double d, bool half) {
    const int64_t count = half ? n / 2 + 1 : n;
    const double val = 1.0 / (double(n) * d);
    const int64_t npos = (n - 1) / 2 + 1;
    std::vector<R> k(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; i++) {
        const int64_t m = half ? i : (i < npos ? i : i - n);
        k[size_t(i)] = R(2.0 * M_PI * (double(m) * val));
    }
    return k;
}

// FFTW's single and double precision interfaces under one name
template <class R>
struct Fftw;

template <>
struct Fftw<float> {
    static void* r2c(int dim, int* dims, float* in, float* out) {
        return fftwf_plan_dft_r2c(dim, dims, in, reinterpret_cast<fftwf_complex*>(out), FFTW_ESTIMATE);
    }
    static void* c2r(int dim, int* dims, float* inout) {
        return fftwf_plan_dft_c2r(dim, dims, reinterpret_cast<fftwf_complex*>(inout), inout, FFTW_ESTIMATE);
    }
    static void execute(void* p) { fftwf_execute(static_cast<fftwf_plan>(p)); }
    static void destroy(void* p) { fftwf_destroy_plan(static_cast<fftwf_plan>(p)); }
};

template <>
struct Fftw<double> {
    static void* r2c(int dim, int* dims, double* in, double* out) {
        return fftw_plan_dft_r2c(dim, dims, in, reinterpret_cast<fftw_complex*>(out), FFTW_ESTIMATE);
    }
    static void* c2r(int dim, int* dims, double* inout) {
        return fftw_plan_dft_c2r(dim, dims, reinterpret_cast<fftw_complex*>(inout), inout, FFTW_ESTIMATE);
    }
    static void execute(void* p) { fftw_execute(static_cast<fftw_plan>(p)); }
    static void destroy(void* p) { fftw_destroy_plan(static_cast<fftw_plan>(p)); }
};

}  // namespace

void fftw_threads(int n) {
    static bool done = false;
    if (!done) {
        fftwf_init_threads();
        fftw_init_threads();
        done = true;
    }
    fftwf_plan_with_nthreads(n > 0 ? n : 1);
    fftw_plan_with_nthreads(n > 0 ? n : 1);
}

template <class R>
SpectrumT<R>::SpectrumT(const Grid<float>& g, double d) : dim_(g.dim) {
    if (dim_ == 3) {
        n0_ = g.n0, nmid_ = g.n1, nlast_ = g.n2;
    } else {
        n0_ = g.n0, nmid_ = 1, nlast_ = g.n1;
    }
    h_ = nlast_ / 2 + 1;
    ncells_ = n0_ * nmid_ * nlast_;
    const size_t nm = size_t(n0_ * nmid_ * h_);
    set_spacing(d);

    int dims3[3] = {int(n0_), int(nmid_), int(nlast_)};
    int dims2[2] = {int(n0_), int(nlast_)};
    int* dims = dim_ == 3 ? dims3 : dims2;
    work_.assign(2 * nm, R(0));
    if constexpr (std::is_same_v<R, float>) {
        // out of place from the grid itself (the float32 transform the Python catalogues are checked against)
        spec_.assign(2 * nm, R(0));
        void* fwd = Fftw<R>::r2c(dim_, dims, const_cast<float*>(g.v.data()), spec_.data());
        if (!fwd) throw std::runtime_error("FFTW could not plan the forward transform");
        Fftw<R>::execute(fwd);
        Fftw<R>::destroy(fwd);
    } else {
        // in place in the work array (the grid in double, its last axis padded to 2 h), then kept as the spectrum:
        // no third array of the grid's size
        const int64_t row = 2 * h_;
        for (int64_t i = 0; i < n0_; i++)
            for (int64_t j = 0; j < nmid_; j++)
                for (int64_t l = 0; l < nlast_; l++)
                    work_[size_t((i * nmid_ + j) * row + l)] =
                        R(dim_ == 3 ? g(i, j, l) : g(i, l, 0));
        void* fwd = Fftw<R>::r2c(dim_, dims, work_.data(), work_.data());
        if (!fwd) throw std::runtime_error("FFTW could not plan the forward transform");
        Fftw<R>::execute(fwd);
        Fftw<R>::destroy(fwd);
        spec_ = work_;
    }
    void* inv = Fftw<R>::c2r(dim_, dims, work_.data());
    if (!inv) throw std::runtime_error("FFTW could not plan the inverse transform");
    plan_ = inv;
}

template <class R>
void SpectrumT<R>::set_spacing(double d) {
    kv_[0] = wave_numbers<R>(n0_, d, false);
    kv_[1] = dim_ == 3 ? wave_numbers<R>(nmid_, d, false) : std::vector<R>{R(0)};
    kv_[2] = wave_numbers<R>(nlast_, d, true);
}

template <class R>
SpectrumT<R>::~SpectrumT() {
    if (plan_) Fftw<R>::destroy(plan_);
}

template <class R>
void SpectrumT<R>::inverse() {
    Fftw<R>::execute(plan_);
    const R scale = R(1.0 / double(ncells_));
    for (auto& v : work_) v *= scale;
}

template <class R>
std::vector<double> SpectrumT<R>::second_derivative_at(int a, int b, const std::vector<Cell>& cells) {
    // the transformed axes are (0, middle, last); in 2D the grid's axis 1 is the last
    auto slot = [this](int axis) { return dim_ == 3 ? axis : (axis == 0 ? 0 : 2); };
    const int sa = slot(a), sb = slot(b);
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < h_; l++) {
                const int64_t idx[3] = {i, j, l};
                const R ka = kv_[size_t(sa)][size_t(idx[sa])], kb = kv_[size_t(sb)][size_t(idx[sb])];
                const R f = -(ka * kb);
                const size_t m = size_t(mode(i, j, l));
                work_[2 * m] = spec_[2 * m] * f;
                work_[2 * m + 1] = spec_[2 * m + 1] * f;
            }
    inverse();
    std::vector<double> out(cells.size());
    for (size_t c = 0; c < cells.size(); c++) {
        const auto s = split(cells[c]);
        out[c] = double(real_at(s[0], s[1], s[2]));
    }
    return out;
}

template <class R>
Grid<float> potential(SpectrumT<R>& s, double cell_mpc, double rho_bar) {
    s.set_spacing(cell_mpc);
    const R c = R(-4.0 * M_PI * 1.0 * rho_bar);
    return s.filtered([c](R k0, R k1, R k2) {
        const R k2sum = k0 * k0 + k1 * k1 + k2 * k2;
        return k2sum == R(0) ? R(0) : c / k2sum;
    });
}

Grid<float> potential_from_delta(const Grid<float>& delta, double box_mpc, double rho_bar) {
    Spectrum s(delta);
    return potential(s, box_mpc / double(delta.n0), rho_bar);
}

template class SpectrumT<float>;
template class SpectrumT<double>;
template Grid<float> potential<float>(SpectrumT<float>&, double, double);
template Grid<float> potential<double>(SpectrumT<double>&, double, double);

}  // namespace lamina
