#include "spectral.h"
#include "../base/ndfilter.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <fftw3.h>
#include <omp.h>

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

int planner_threads = 1;   // what fftw_threads last set

}  // namespace

static bool g_threads_done = false;   // fftw_threads ran (the planners' thread count set)

void fftw_threads(int n) {
    bool& done = g_threads_done;
    if (!done) {
        fftwf_init_threads();
        fftw_init_threads();
        done = true;
    }
    planner_threads = n > 0 ? n : 1;
    fftwf_plan_with_nthreads(planner_threads);
    fftw_plan_with_nthreads(planner_threads);
}

void plan_one_threaded(const std::function<void()>& make) {
    if (g_threads_done) fftw_plan_with_nthreads(1);
    make();
    if (g_threads_done) fftw_plan_with_nthreads(planner_threads);
}

void fftw_shared() {
    fftw_threads(planner_threads);
    fftwf_make_planner_thread_safe();
    fftw_make_planner_thread_safe();
}

PlannerThreads::PlannerThreads(int n) : was_(planner_threads) { fftw_threads(n); }
PlannerThreads::~PlannerThreads() { fftw_threads(was_); }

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
    spec_.assign(2 * nm, R(0));
    if constexpr (std::is_same_v<R, float>) {
        // out of place from the grid itself (the float32 transform the catalogues are checked against)
        void* fwd = Fftw<R>::r2c(dim_, dims, const_cast<float*>(g.v.data()), spec_.data());
        if (!fwd) throw std::runtime_error("FFTW could not plan the forward transform");
        Fftw<R>::execute(fwd);
        Fftw<R>::destroy(fwd);
    } else {
        // in place (the grid in double, its last axis padded to 2 h): no second array of the grid's size
        const int64_t row = 2 * h_;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n0_; i++)
            for (int64_t j = 0; j < nmid_; j++)
                for (int64_t l = 0; l < nlast_; l++)
                    spec_[size_t((i * nmid_ + j) * row + l)] = R(dim_ == 3 ? g(i, j, l) : g(i, l, 0));
        void* fwd = Fftw<R>::r2c(dim_, dims, spec_.data(), spec_.data());
        if (!fwd) throw std::runtime_error("FFTW could not plan the forward transform");
        Fftw<R>::execute(fwd);
        Fftw<R>::destroy(fwd);
    }
}

template <class R>
void SpectrumT<R>::need_spectrum() const {
    if (used_up_) throw std::logic_error("the spectrum was used up by filtered(..., true)");
}

template <class R>
void SpectrumT<R>::need_work() {
    if (plan_) return;
    work_.assign(spec_.size(), R(0));
    int dims3[3] = {int(n0_), int(nmid_), int(nlast_)};
    int dims2[2] = {int(n0_), int(nlast_)};
    void* inv = Fftw<R>::c2r(dim_, dim_ == 3 ? dims3 : dims2, work_.data());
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
R SpectrumT<R>::inverse() {
    Fftw<R>::execute(plan_);
    return R(1.0 / double(ncells_));
}

template <class R>
R SpectrumT<R>::inverse_spectrum() {
    // FFTW_ESTIMATE leaves the array alone while planning
    int dims3[3] = {int(n0_), int(nmid_), int(nlast_)};
    int dims2[2] = {int(n0_), int(nlast_)};
    void* inv = Fftw<R>::c2r(dim_, dim_ == 3 ? dims3 : dims2, spec_.data());
    if (!inv) throw std::runtime_error("FFTW could not plan the inverse transform");
    used_up_ = true;
    Fftw<R>::execute(inv);
    Fftw<R>::destroy(inv);
    return R(1.0 / double(ncells_));
}

template <class R>
std::vector<double> SpectrumT<R>::second_derivative_at(int a, int b, const std::vector<Cell>& cells) {
    // the transformed axes are (0, middle, last); in 2D the grid's axis 1 is the last
    auto slot = [this](int axis) { return dim_ == 3 ? axis : (axis == 0 ? 0 : 2); };
    const int sa = slot(a), sb = slot(b);
    need_spectrum();
    need_work();
#pragma omp parallel for schedule(static)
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
    const R scale = inverse();
    // scaled where it is read: the same product as scaling the whole array first
    std::vector<double> out(cells.size());
    for (size_t c = 0; c < cells.size(); c++) {
        const auto s = split(cells[c]);
        out[c] = double(real_at(s[0], s[1], s[2]) * scale);
    }
    return out;
}

template <class R>
std::vector<double> SpectrumT<R>::hessian_at(const std::vector<Cell>& cells) {
    if (dim_ != 3) throw std::invalid_argument("hessian_at takes a 3D grid");
    need_spectrum();
    using C = std::complex<double>;
    const size_t nc = cells.size();
    std::vector<double> out(nc * 6, 0.0);
    if (!nc) return out;
    const int64_t N0 = n0_, N1 = nmid_, N2 = nlast_, H = h_;
    // e^{2 pi i k x / n} for every k and x of an axis (the exponent reduced modulo n in integers first)
    auto phases = [](int64_t n, int64_t nk, int64_t nx) {
        std::vector<C> t(size_t(nk * nx));
        for (int64_t k = 0; k < nk; k++)
            for (int64_t x = 0; x < nx; x++) {
                const double a = 2.0 * M_PI * double((k * x) % n) / double(n);
                t[size_t(x * nk + k)] = C(std::cos(a), std::sin(a));
            }
        return t;
    };
    const std::vector<C> e0 = phases(N0, N0, N0);   // [x0][k0]
    std::vector<C> e2 = phases(N2, H, N2);          // [x2][k2], times the c2r's weight: 2 but for k2 = 0 and n/2
    for (int64_t x = 0; x < N2; x++)
        for (int64_t k = 0; k < H; k++)
            if (!(k == 0 || (N2 % 2 == 0 && k == N2 / 2))) e2[size_t(x * H + k)] *= 2.0;
    // the middle axis's inverse transform of one slab's h columns (n1 points each, stride h), single-threaded: the
    // slabs run in parallel
    const int threads = std::max(1, omp_get_max_threads());
    const int64_t block = std::min<int64_t>(N0, 2 * threads);
    const size_t slab = size_t(N1 * H);
    fftw_complex* buf = fftw_alloc_complex(size_t(block) * 3 * slab);
    if (!buf) throw std::bad_alloc();
    struct Free {
        fftw_complex* p;
        ~Free() { fftw_free(p); }
    } free_buf{buf};
    fftw_plan_with_nthreads(1);
    int n1 = int(N1);
    fftw_plan plan = fftw_plan_many_dft(1, &n1, int(H), buf, nullptr, int(H), 1, buf, nullptr, int(H), 1,
                                        FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_plan_with_nthreads(planner_threads);
    if (!plan) throw std::runtime_error("FFTW could not plan the middle axis's transform");
    struct Plan {
        fftw_plan p;
        ~Plan() { fftw_destroy_plan(p); }
    } plan_guard{plan};
    std::vector<double> acc(nc * 6, 0.0);
    for (int64_t k0lo = 0; k0lo < N0; k0lo += block) {
        const int64_t nb = std::min(block, N0 - k0lo);
        // Y_j(x1, k2) = sum_k1 k1^j F(k0, k1, k2) e^{+2 pi i k1 x1 / n1}, j = 0, 1, 2
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t b = 0; b < nb; b++) {
            const int64_t k0 = k0lo + b;
            fftw_complex* y = buf + size_t(b) * 3 * slab;
            for (int64_t k1 = 0; k1 < N1; k1++) {
                const double k = double(kv_[1][size_t(k1)]);
                for (int64_t l = 0; l < H; l++) {
                    const size_t m = size_t(mode(k0, k1, l)), at = size_t(k1 * H + l);
                    const double re = double(spec_[2 * m]), im = double(spec_[2 * m + 1]);
                    y[at][0] = re, y[at][1] = im;
                    y[slab + at][0] = re * k, y[slab + at][1] = im * k;
                    y[2 * slab + at][0] = re * (k * k), y[2 * slab + at][1] = im * (k * k);
                }
            }
            for (int j = 0; j < 3; j++) fftw_execute_dft(plan, y + size_t(j) * slab, y + size_t(j) * slab);
        }
        // per cell, the slabs in increasing k0: the sums over the last axis, then the first axis's factor
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t c = 0; c < nc; c++) {
            const int64_t x0 = cells[c][0], x1 = cells[c][1], x2 = cells[c][2];
            const C* p2 = &e2[size_t(x2 * H)];
            double* a = &acc[c * 6];
            for (int64_t b = 0; b < nb; b++) {
                const int64_t k0 = k0lo + b;
                const fftw_complex* y = buf + size_t(b) * 3 * slab + size_t(x1 * H);
                const C p0 = e0[size_t(x0 * N0 + k0)];
                double s0 = 0, s0k = 0, s0kk = 0, s1 = 0, s1k = 0, s2 = 0;
                for (int64_t l = 0; l < H; l++) {
                    const C e = p0 * p2[l];
                    const double k = double(kv_[2][size_t(l)]);
                    const double r0 = y[l][0] * e.real() - y[l][1] * e.imag();
                    const double r1 = y[slab + size_t(l)][0] * e.real() - y[slab + size_t(l)][1] * e.imag();
                    const double r2 = y[2 * slab + size_t(l)][0] * e.real() - y[2 * slab + size_t(l)][1] * e.imag();
                    s0 += r0;
                    s0k += k * r0;
                    s0kk += (k * k) * r0;
                    s1 += r1;
                    s1k += k * r1;
                    s2 += r2;
                }
                const double k = double(kv_[0][size_t(k0)]);
                a[0] -= (k * k) * s0;   // -(k0 k0) F
                a[1] -= k * s1;         // -(k0 k1) F
                a[2] -= k * s0k;        // -(k0 k2) F
                a[3] -= s2;             // -(k1 k1) F
                a[4] -= s1k;            // -(k1 k2) F
                a[5] -= s0kk;           // -(k2 k2) F
            }
        }
    }
    const double scale = 1.0 / double(ncells_);
    for (size_t i = 0; i < nc * 6; i++) out[i] = acc[i] * scale;
    return out;
}

template <class R>
Grid<float> SpectrumT<R>::first_derivative(int a) {
    const int sa = dim_ == 3 ? a : (a == 0 ? 0 : 2);
    need_spectrum();
    need_work();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < h_; l++) {
                const int64_t idx[3] = {i, j, l};
                const R k = kv_[size_t(sa)][size_t(idx[sa])];
                const size_t m = size_t(mode(i, j, l));
                const R re = spec_[2 * m], im = spec_[2 * m + 1];
                work_[2 * m] = -(k * im);
                work_[2 * m + 1] = k * re;
            }
    const R scale = inverse();
    Grid<float> out(dim_, n0_, dim_ == 3 ? nmid_ : nlast_, dim_ == 3 ? nlast_ : 1);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0_; i++)
        for (int64_t j = 0; j < nmid_; j++)
            for (int64_t l = 0; l < nlast_; l++) {
                if (dim_ == 3) out(i, j, l) = float(real_at(i, j, l) * scale);
                else out(i, l, 0) = float(real_at(i, 0, l) * scale);
            }
    return out;
}

template <class R>
Grid<float> potential(SpectrumT<R>& s, double cell_mpc, double rho_bar, bool last) {
    s.set_spacing(cell_mpc);
    const R c = R(-4.0 * M_PI * 1.0 * rho_bar);
    return s.filtered(
        [c](R k0, R k1, R k2) {
            const R k2sum = k0 * k0 + k1 * k1 + k2 * k2;
            return k2sum == R(0) ? R(0) : c / k2sum;
        },
        last);
}

Grid<float> potential_from_delta(const Grid<float>& delta, double box_mpc, double rho_bar) {
    Spectrum s(delta);
    return potential(s, box_mpc / double(delta.n0), rho_bar);
}

template class SpectrumT<float>;
template class SpectrumT<double>;

void gaussian_filter_fourier(Grid<float>& g, double sigma, double wide_sigma, Grid<float>* wide) {
    if (g.dim != 3) throw std::invalid_argument("gaussian_filter_fourier takes a 3D grid");
    if (wide && (!(sigma > 1e-15) || !(wide_sigma > 1e-15))) {
        *wide = g;
        gaussian_filter_fourier(*wide, wide_sigma);
        wide = nullptr;
    }
    if (!(sigma > 1e-15)) return;                         // (scipy smooths no axis whose sigma is below 1e-15)
    // the kernel's DFT on an axis of n cells at frequency index m: sum_t w_t cos(2 pi m t / n), t = -r .. r (the weights
    // are symmetric, so it is real), each phase reduced exactly (m t mod n) before the cosine
    auto transfer = [](const std::vector<double>& w, int64_t n, int64_t count) {
        const int64_t r = int64_t(w.size()) / 2;
        std::vector<double> h(static_cast<size_t>(count));
#pragma omp parallel for schedule(static)
        for (int64_t m = 0; m < count; m++) {
            double s = w[size_t(r)];
            for (int64_t t = 1; t <= r; t++) {
                const int64_t q = (m * t) % n;
                s += (w[size_t(r + t)] + w[size_t(r - t)]) * std::cos(2.0 * M_PI * double(q) / double(n));
            }
            h[size_t(m)] = s;
        }
        return h;
    };
    SpectrumD spec(g);
    const int64_t n0 = g.n0, n1 = g.n1, n2 = g.n2;
    g.release();                                          // the spectrum holds it now
    auto smoothed = [&](double over, bool last) {
        const std::vector<double> w = gaussian_weights(over);
        const std::vector<double> h0 = transfer(w, n0, n0), h1 = transfer(w, n1, n1), h2 = transfer(w, n2, n2 / 2 + 1);
        return spec.filtered_at([&](int64_t i, int64_t j, int64_t l) { return (h0[size_t(i)] * h1[size_t(j)]) * h2[size_t(l)]; },
                                last);
    };
    g = smoothed(sigma, !wide);
    if (wide) *wide = smoothed(wide_sigma, true);
    if (g.n0 != n0 || g.n1 != n1 || g.n2 != n2) throw std::logic_error("gaussian_filter_fourier: the grid's shape changed");
}
template Grid<float> potential<float>(SpectrumT<float>&, double, double, bool);
template Grid<float> potential<double>(SpectrumT<double>&, double, double, bool);

}  // namespace lamina
