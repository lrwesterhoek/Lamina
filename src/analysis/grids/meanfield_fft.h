// The FFT pieces 'lamina meanfield' (tool_meanfield_write.cc) and the mean field in memory (tool_meanfield.cc)
// share: FFTW in the grid's precision on padded in-place arrays, numpy's wave numbers, the gradient's combinations.
#pragma once
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <fftw3.h>

namespace lamina::mfdetail {

inline constexpr size_t kSlabBytes = size_t(256) << 20;   // the interleaving's and the velocity read's slabs

struct Term {
    int a, b;          // g_ab = d v_a / d x_b
    double coef;
};
// The output components of a name as linear combinations of g_ab, in the binary's component order
// (dtfelib.fields._velgrad_terms).
inline std::vector<std::vector<Term>> velgrad_terms(const std::string& name) {
    if (name == "divergence") return {{{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}}};
    if (name == "gradient") {           // g_ab in the binary's order (a the velocity component, b the axis)
        std::vector<std::vector<Term>> g;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) g.push_back({{a, b, 1.0}});
        return g;
    }
    if (name == "vorticity") {          // (g_ij - g_ji)/2 over (x,y) (x,z) (y,z)
        std::vector<std::vector<Term>> w;
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++) w.push_back({{i, j, 0.5}, {j, i, -0.5}});
        return w;
    }
    std::vector<std::vector<Term>> out;   // shear: g_ii - div/3, then (g_ij + g_ji)/2
    for (int i = 0; i < 2; i++)
        for (int j = i; j < 3; j++) {
            if (i == j) {
                std::vector<Term> t;
                for (int d = 0; d < 3; d++) t.push_back({d, d, d == i ? 2.0 / 3.0 : -1.0 / 3.0});
                out.push_back(t);
            } else {
                out.push_back({{i, j, 0.5}, {j, i, 0.5}});
            }
        }
    return out;
}

// numpy's fftfreq(n, 1/n) (half: rfftfreq) times 2 pi / box, the Nyquist mode zeroed (dtfelib.fields._wavenumbers).
inline std::vector<double> wavenumbers(int64_t n, double box, bool half) {
    const double d = 1.0 / double(n), val = 1.0 / (double(n) * d);
    std::vector<int64_t> m;
    if (half) {
        for (int64_t i = 0; i < n / 2 + 1; i++) m.push_back(i);
    } else {
        const int64_t big = (n - 1) / 2 + 1;
        for (int64_t i = 0; i < big; i++) m.push_back(i);
        for (int64_t i = -(n / 2); i < 0; i++) m.push_back(i);
    }
    std::vector<double> k(m.size());
    const double two_pi_box = (2.0 * M_PI) / box;
    for (size_t i = 0; i < m.size(); i++) {
        const double mi = double(m[i]) * val;
        k[i] = two_pi_box * mi;
        if (n % 2 == 0 && std::fabs(mi) == double(n / 2)) k[i] = 0.0;
    }
    return k;
}

// The in-place transform's dims: real rows padded to 2 (n/2 + 1), the complex modes (n, n, n/2 + 1); 64-bit sizes.
template <class IoDim>
void padded_dims(size_t n, bool r2c, IoDim d[3]) {
    const ptrdiff_t h = ptrdiff_t(n / 2 + 1), nn = ptrdiff_t(n);
    const ptrdiff_t rs[3] = {nn * 2 * h, 2 * h, 1}, cs[3] = {nn * h, h, 1};
    for (int i = 0; i < 3; i++) {
        d[i].n = nn;
        d[i].is = r2c ? rs[i] : cs[i];
        d[i].os = r2c ? cs[i] : rs[i];
    }
}

// FFTW in precision R: in-place plans of a padded array.
template <class R>
struct FFT;
template <>
struct FFT<float> {
    using plan = fftwf_plan;
    static void* alloc(size_t bytes) { return fftwf_malloc(bytes); }
    static void free(void* p) { fftwf_free(p); }
    static plan r2c(size_t n, float* in) {
        fftwf_iodim64 d[3];
        padded_dims(n, true, d);
        return fftwf_plan_guru64_dft_r2c(3, d, 0, nullptr, in, reinterpret_cast<fftwf_complex*>(in), FFTW_ESTIMATE);
    }
    static plan c2r(size_t n, float* in) {
        fftwf_iodim64 d[3];
        padded_dims(n, false, d);
        return fftwf_plan_guru64_dft_c2r(3, d, 0, nullptr, reinterpret_cast<fftwf_complex*>(in), in, FFTW_ESTIMATE);
    }
    static void execute(plan p) { fftwf_execute(p); }
    static void destroy(plan p) { fftwf_destroy_plan(p); }
};
template <>
struct FFT<double> {
    using plan = fftw_plan;
    static void* alloc(size_t bytes) { return fftw_malloc(bytes); }
    static void free(void* p) { fftw_free(p); }
    static plan r2c(size_t n, double* in) {
        fftw_iodim64 d[3];
        padded_dims(n, true, d);
        return fftw_plan_guru64_dft_r2c(3, d, 0, nullptr, in, reinterpret_cast<fftw_complex*>(in), FFTW_ESTIMATE);
    }
    static plan c2r(size_t n, double* in) {
        fftw_iodim64 d[3];
        padded_dims(n, false, d);
        return fftw_plan_guru64_dft_c2r(3, d, 0, nullptr, reinterpret_cast<fftw_complex*>(in), in, FFTW_ESTIMATE);
    }
    static void execute(plan p) { fftw_execute(p); }
    static void destroy(plan p) { fftw_destroy_plan(p); }
};

// A padded in-place r2c / c2r array of n^3 reals (rows of 2 (n/2 + 1)).
template <class R>
struct Padded {
    size_t n, h, count;
    R* p = nullptr;
    explicit Padded(size_t n_) : n(n_), h(n_ / 2 + 1), count(n_ * n_ * 2 * (n_ / 2 + 1)) {
        p = static_cast<R*>(FFT<R>::alloc(count * sizeof(R)));
        if (!p) throw std::bad_alloc();
    }
    ~Padded() { FFT<R>::free(p); }
    Padded(const Padded&) = delete;
    Padded& operator=(const Padded&) = delete;
    R& real(size_t i, size_t j, size_t l) { return p[(i * n + j) * 2 * h + l]; }
};

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline void write_all(FILE* f, const void* data, size_t bytes, const std::string& path) {
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) throw std::runtime_error("cannot write " + path + " (disk full?)");
}

}  // namespace lamina::mfdetail
