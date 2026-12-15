// lamina meanfield: the mean-field velocity divergence and shear of PS-DTFE outputs, written once for the whole grid,
// so the launcher's Explore (and dtfelib's FieldSet.mean_field) read them as any grid instead of computing them plane
// by plane from the velocity.
//
// Each argument is an output '<snapshot dir>/<prefix>'. Beside its '<prefix>.a_vel' it writes '<prefix>.a_velDivMean'
// (N^3) and '<prefix>.a_velShearMean' (N^3 x 5): the spectral gradient of the velocity grid on the periodic box (raw
// u-units per Mpc, the binary's component order; dtfelib.fields.mean_field_components), then
// '<prefix>.meanfield.json', which vouches for them while the velocity grid stays as it is. An output whose grids are up
// to date is skipped (--force writes them again); standard DTFE and a face-gradient PS run store the mean field
// themselves and are skipped.
//
// The transforms are FFTW's in the grid's own precision (float32 grids: float32, as numpy/scipy take them), the wave
// numbers numpy's 2 pi fftfreq(n, 1/n) / box with the Nyquist mode zeroed and every spectral product formed in that
// precision, so the grids equal the Python tool's to the FFT's rounding. Memory: the three velocity spectra and one
// work spectrum, about 4 cubes of the grid (17 GB at 1024^3), checked against what is free first; the shear's five
// components wait in --stage-dir (default: the system's temporary folder) until they are interleaved into the file.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <fftw3.h>
#include <unistd.h>
#include <omp.h>

#include "meanfield.h"
#include "cli.h"
#include "fieldset.h"
#include "spectral.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr size_t kSlabBytes = size_t(256) << 20;   // the interleaving's and the velocity read's slabs

struct Term {
    int a, b;          // g_ab = d v_a / d x_b
    double coef;
};
// The output components of a name as linear combinations of g_ab, in the binary's component order
// (dtfelib.fields._velgrad_terms).
std::vector<std::vector<Term>> velgrad_terms(const std::string& name) {
    if (name == "divergence") return {{{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}}};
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
std::vector<double> wavenumbers(int64_t n, double box, bool half) {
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

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void write_all(FILE* f, const void* data, size_t bytes, const std::string& path) {
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) throw std::runtime_error("cannot write " + path + " (disk full?)");
}

// The (n,n,n) component files 'parts' as one (n,n,n,k) grid in 'out', a slab of x-layers at a time.
template <class R>
void interleave(const std::vector<std::string>& parts, const std::string& out, size_t n) {
    const size_t k = parts.size();
    const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * k * sizeof(R)));
    std::vector<FILE*> srcs;
    for (const auto& p : parts) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + p);
        srcs.push_back(f);
    }
    FILE* fo = std::fopen(out.c_str(), "wb");
    if (!fo) throw std::runtime_error("cannot write " + out);
    std::vector<R> comp, slab;
    for (size_t s = 0; s < n; s += step) {
        const size_t m = std::min(step, n - s), cells = m * n * n;
        slab.resize(cells * k);
        comp.resize(cells);
        for (size_t c = 0; c < k; c++) {
            if (std::fread(comp.data(), sizeof(R), cells, srcs[c]) != cells)
                throw std::runtime_error("cannot read " + parts[c]);
            for (size_t i = 0; i < cells; i++) slab[i * k + c] = comp[i];
        }
        write_all(fo, slab.data(), slab.size() * sizeof(R), out);
    }
    for (FILE* f : srcs) std::fclose(f);
    std::fflush(fo);
    full_flush(fo);
    if (std::fclose(fo) != 0) throw std::runtime_error("cannot write " + out);
}

// The memory of the transforms: the three velocity spectra and the work spectrum, plus a slab buffer.
double peak_bytes(size_t n, size_t item) {
    return 4.0 * double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(item) + 2.0 * double(kSlabBytes);
}

template <class R>
std::string write_grids(const std::string& root, const std::string& vel_path, size_t n, double box,
                        const std::string& stage_dir) {
    const double t0 = now_s();
    const auto paths = mean_field_paths(vel_path);
    std::error_code ec;
    fs::remove(mean_field_stamp_path(vel_path), ec);   // nothing old stays trusted while this writes
    std::map<std::string, std::string> partial;
    for (const auto& [nm, p] : paths) partial[nm] = p + ".partial";

    // the three velocity components, read in slabs straight into their padded transform arrays
    std::vector<std::unique_ptr<Padded<R>>> spec;
    for (int a = 0; a < 3; a++) spec.push_back(std::make_unique<Padded<R>>(n));
    {
        FILE* f = std::fopen(vel_path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + vel_path);
        const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
        std::vector<R> slab;
        for (size_t s = 0; s < n; s += step) {
            const size_t m = std::min(step, n - s);
            slab.resize(m * n * n * 3);
            if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
                std::fclose(f);
                throw std::runtime_error("cannot read " + vel_path + " (shorter than " + std::to_string(n) + "^3 x 3)");
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(m); i++)
                for (size_t j = 0; j < n; j++)
                    for (size_t l = 0; l < n; l++) {
                        const R* v = slab.data() + ((size_t(i) * n + j) * n + l) * 3;
                        for (int a = 0; a < 3; a++) spec[size_t(a)]->real(s + size_t(i), j, l) = v[a];
                    }
        }
        std::fclose(f);
    }
    for (auto& sp : spec) {
        auto plan = FFT<R>::r2c(n, sp->p);
        FFT<R>::execute(plan);
        FFT<R>::destroy(plan);
    }
    // i k per axis in R, as numpy's (1j * k).astype(complex): the imaginary part rounded to R
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);

    Padded<R> acc(n);
    auto c2r = FFT<R>::c2r(n, acc.p);
    const size_t h = n / 2 + 1;
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    const std::string stage = fs::path(stage_dir).string();
    const std::string tmp = (fs::path(stage) / ("meanfield_" + std::to_string(getpid()) + "_" +
                                                 std::to_string(int64_t(t0 * 1000) % 100000000))).string();
    fs::create_directories(tmp);
    std::map<std::string, std::vector<std::string>> parts;
    std::vector<R> row(n);
    try {
        for (const std::string nm : {"divergence", "shear"}) {
            const auto terms = velgrad_terms(nm);
            for (size_t c = 0; c < terms.size(); c++) {
                std::memset(acc.p, 0, acc.count * sizeof(R));
                for (const auto& t : terms[c]) {
                    // tmp = spec_a * (i k_b coef) in R: (0, k) * (coef, 0) = (0, fl(k coef)); then (sr, si) * (0, kc)
                    const R coef = R(t.coef);
                    const R* sp = spec[size_t(t.a)]->p;
#pragma omp parallel for schedule(static)
                    for (int64_t i = 0; i < int64_t(n); i++)
                        for (size_t j = 0; j < n; j++)
                            for (size_t l = 0; l < h; l++) {
                                const R kb = t.b == 0 ? ik_full[size_t(i)] : t.b == 1 ? ik_full[j] : ik_half[l];
                                const R kc = kb * coef;
                                const size_t m = (size_t(i) * n + j) * h + l;
                                const R sr = sp[2 * m], si = sp[2 * m + 1];
                                acc.p[2 * m] += R(0) - si * kc;
                                acc.p[2 * m + 1] += sr * kc;
                            }
                }
                FFT<R>::execute(c2r);
                const bool one = terms.size() == 1;
                const std::string out = one ? partial[nm] : tmp + "/" + nm + "." + std::to_string(c);
                FILE* f = std::fopen(out.c_str(), "wb");
                if (!f) throw std::runtime_error("cannot write " + out);
                for (size_t i = 0; i < n; i++)
                    for (size_t j = 0; j < n; j++) {
                        for (size_t l = 0; l < n; l++) row[l] = acc.real(i, j, l) * inv;
                        write_all(f, row.data(), n * sizeof(R), out);
                    }
                std::fflush(f);
                if (one) full_flush(f);
                if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + out);
                if (!one) parts[nm].push_back(out);
                char b[64];
                std::snprintf(b, sizeof b, "%.0f", now_s() - t0);
                std::cout << "  " << nm << (one ? "" : " [" + std::to_string(c) + "]") << ": " << b << " s" << std::endl;
            }
        }
        FFT<R>::destroy(c2r);
        spec.clear();
        for (const auto& [nm, ps] : parts)
            if (!ps.empty()) interleave<R>(ps, partial[nm], n);
    } catch (...) {
        fs::remove_all(tmp, ec);
        throw;
    }
    fs::remove_all(tmp, ec);
    for (const auto& [nm, p] : paths) fs::rename(partial[nm], p);
    write_mean_field_stamp(vel_path, box, {"divergence", "shear"});   // last: the grids are complete
    double written = 0;
    std::string names;
    for (const auto& [nm, p] : paths) {
        written += double(fs::file_size(p));
        names += (names.empty() ? "" : ", ") + fs::path(p).filename().string();
    }
    char b[128];
    std::snprintf(b, sizeof b, " (%.1f GB) in %.0f s", written / 1e9, now_s() - t0);
    return root + ": wrote " + names + b;
}

template <class R>
std::vector<double> divergence_in_memory(const std::string& vel_path, size_t n, double box) {
    Padded<R> acc(n), comp(n);
    std::memset(acc.p, 0, acc.count * sizeof(R));
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);
    const size_t h = n / 2 + 1;
    auto r2c = FFT<R>::r2c(n, comp.p);
    for (int a = 0; a < 3; a++) {
        // component a, read in slabs into its padded array
        FILE* f = std::fopen(vel_path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + vel_path);
        const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
        std::vector<R> slab;
        for (size_t s = 0; s < n; s += step) {
            const size_t m = std::min(step, n - s);
            slab.resize(m * n * n * 3);
            if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
                std::fclose(f);
                throw std::runtime_error("cannot read " + vel_path + " (shorter than " + std::to_string(n) + "^3 x 3)");
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(m); i++)
                for (size_t j = 0; j < n; j++)
                    for (size_t l = 0; l < n; l++) comp.real(s + size_t(i), j, l) = slab[((size_t(i) * n + j) * n + l) * 3 + size_t(a)];
        }
        std::fclose(f);
        FFT<R>::execute(r2c);
        // the term g_aa (coefficient 1): acc += spec_a * (i k_a), as write_grids forms it
        const R coef = R(1.0);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n); i++)
            for (size_t j = 0; j < n; j++)
                for (size_t l = 0; l < h; l++) {
                    const R kb = a == 0 ? ik_full[size_t(i)] : a == 1 ? ik_full[j] : ik_half[l];
                    const R kc = kb * coef;
                    const size_t mm = (size_t(i) * n + j) * h + l;
                    const R sr = comp.p[2 * mm], si = comp.p[2 * mm + 1];
                    acc.p[2 * mm] += R(0) - si * kc;
                    acc.p[2 * mm + 1] += sr * kc;
                }
    }
    FFT<R>::destroy(r2c);
    auto c2r = FFT<R>::c2r(n, acc.p);
    FFT<R>::execute(c2r);
    FFT<R>::destroy(c2r);
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    std::vector<double> out(n * n * n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < n; l++) out[(size_t(i) * n + j) * n + l] = double(R(acc.real(size_t(i), j, l) * inv));
    return out;
}

// Velocity component a of the (n, n, n, 3) grid file, read in slabs into the padded array 'comp'.
template <class R>
void read_component(const std::string& vel_path, size_t n, int a, Padded<R>& comp) {
    FILE* f = std::fopen(vel_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + vel_path);
    const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
    std::vector<R> slab;
    for (size_t s = 0; s < n; s += step) {
        const size_t m = std::min(step, n - s);
        slab.resize(m * n * n * 3);
        if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
            std::fclose(f);
            throw std::runtime_error("cannot read " + vel_path + " (shorter than " + std::to_string(n) + "^3 x 3)");
        }
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(m); i++)
            for (size_t j = 0; j < n; j++)
                for (size_t l = 0; l < n; l++)
                    comp.real(s + size_t(i), j, l) = slab[((size_t(i) * n + j) * n + l) * 3 + size_t(a)];
    }
    std::fclose(f);
}

// The spectrum of velocity component a in 'buf' (the in-place r2c transform).
template <class R>
void spectrum_of(const std::string& vel_path, size_t n, int a, Padded<R>& buf) {
    read_component(vel_path, n, a, buf);
    auto plan = FFT<R>::r2c(n, buf.p);
    FFT<R>::execute(plan);
    FFT<R>::destroy(plan);
}

// acc += spec * (i k_b coef), each product in R as numpy forms spec * (ik[b] * coef) in complex64 / complex128
template <class R>
void add_term(Padded<R>& acc, const Padded<R>& spec, const std::vector<R>& ik_full, const std::vector<R>& ik_half,
              int b, double coef) {
    const size_t n = acc.n, h = acc.h;
    const R c = R(coef);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < h; l++) {
                const R kb = b == 0 ? ik_full[size_t(i)] : b == 1 ? ik_full[j] : ik_half[l];
                const R kc = kb * c;
                const size_t mm = (size_t(i) * n + j) * h + l;
                const R sr = spec.p[2 * mm], si = spec.p[2 * mm + 1];
                acc.p[2 * mm] += R(0) - si * kc;
                acc.p[2 * mm + 1] += sr * kc;
            }
}

// The inverse transform of 'acc' (destroyed), normalised, into 'out' (n^3 in R)
template <class R>
void inverse_into(Padded<R>& acc, std::vector<R>& out) {
    const size_t n = acc.n;
    auto c2r = FFT<R>::c2r(n, acc.p);
    FFT<R>::execute(c2r);
    FFT<R>::destroy(c2r);
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    out.resize(n * n * n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < n; l++) out[(size_t(i) * n + j) * n + l] = R(acc.real(size_t(i), j, l) * inv);
}

// How many eigenvalues of the symmetric matrix exceed th (fields.symmetric_eigenvalues3, then classify_web's count in
// the grid's precision R; the order of the eigenvalues does not matter to a count)
template <class R>
int web_count(double a00, double a01, double a02, double a11, double a12, double a22, double th) {
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double q = (a00 + a11 + a22) / 3.0;
    const double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
    const double p = std::sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1) / 6.0);
    double e[3];
    if (p < 1.0e-15) {
        e[0] = a00, e[1] = a11, e[2] = a22;
    } else {
        const double inv_p = 1.0 / p;
        const double B00 = b00 * inv_p, B01 = a01 * inv_p, B02 = a02 * inv_p, B11 = b11 * inv_p, B12 = a12 * inv_p,
                     B22 = b22 * inv_p;
        const double det =
            B00 * (B11 * B22 - B12 * B12) - B01 * (B01 * B22 - B12 * B02) + B02 * (B01 * B12 - B11 * B02);
        const double phi = std::acos(std::min(1.0, std::max(-1.0, det / 2.0))) / 3.0;
        e[0] = q + 2.0 * p * std::cos(phi);
        e[2] = q + 2.0 * p * std::cos(phi + 2.0 * M_PI / 3.0);
        e[1] = 3.0 * q - e[0] - e[2];
    }
    const R t = R(th);
    return int(R(e[0]) > t) + int(R(e[1]) > t) + int(R(e[2]) > t);
}

template <class R>
std::vector<float> vweb_in_memory(const std::string& vel_path, size_t n, double box, double scale_factor,
                                  double hubble_h, double lambda_th) {
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);
    // g + g^T over (0,0) (0,1) (0,2) (1,1) (1,2) (2,2): the diagonal 2 g_aa, the rest g_ab + g_ba (_velgrad_terms'
    // order of the two terms); two velocity spectra at a time, the first made twice (a triangle of pairs)
    std::vector<std::vector<R>> t(6);
    {
        Padded<R> s_a(n), s_b(n), acc(n);
        auto job = [&](int c, std::initializer_list<std::tuple<const Padded<R>*, int, double>> terms) {
            std::memset(acc.p, 0, acc.count * sizeof(R));
            for (const auto& [sp, b, coef] : terms) add_term(acc, *sp, ik_full, ik_half, b, coef);
            inverse_into(acc, t[size_t(c)]);
        };
        spectrum_of(vel_path, n, 0, s_a);                                  // s_a = v0
        spectrum_of(vel_path, n, 1, s_b);                                  // s_b = v1
        job(0, {{&s_a, 0, 2.0}});
        job(1, {{&s_a, 1, 1.0}, {&s_b, 0, 1.0}});
        job(3, {{&s_b, 1, 2.0}});
        spectrum_of(vel_path, n, 2, s_a);                                  // s_a = v2
        job(4, {{&s_b, 2, 1.0}, {&s_a, 1, 1.0}});
        job(5, {{&s_a, 2, 2.0}});
        spectrum_of(vel_path, n, 0, s_b);                                  // s_b = v0 again
        job(2, {{&s_b, 2, 1.0}, {&s_a, 0, 1.0}});
    }
    const double sqrt_a = scale_factor > 0 ? std::sqrt(scale_factor) : 1.0;
    const double h0 = hubble_h > 0 ? 100.0 * hubble_h : 1.0;
    const double norm = -sqrt_a / (2.0 * h0);
    const size_t cells = n * n * n;
    std::vector<float> lab(cells);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(cells); i++) {
        const size_t c = size_t(i);
        lab[c] = float(web_count<R>(norm * double(t[0][c]), norm * double(t[1][c]), norm * double(t[2][c]),
                                    norm * double(t[3][c]), norm * double(t[4][c]), norm * double(t[5][c]), lambda_th));
    }
    return lab;
}

template <class R>
void components_in_memory(const std::string& vel_path, size_t n, double box, const std::string& name,
                          const std::function<void(int, const void*)>& sink) {
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);
    std::unique_ptr<Padded<R>> spec[3];
    Padded<R> acc(n);
    std::vector<R> out;
    const auto terms = velgrad_terms(name);
    for (size_t c = 0; c < terms.size(); c++) {
        std::memset(acc.p, 0, acc.count * sizeof(R));
        for (const Term& t : terms[c]) {
            if (!spec[t.a]) {
                spec[t.a] = std::make_unique<Padded<R>>(n);
                spectrum_of(vel_path, n, t.a, *spec[t.a]);
            }
            add_term(acc, *spec[t.a], ik_full, ik_half, t.b, t.coef);
        }
        inverse_into(acc, out);
        sink(int(c), out.data());
    }
}

}  // namespace

void mean_field_components(const std::string& vel_path, int64_t n, double box_mpc, int bytes, const std::string& name,
                           const std::function<void(int, const void*)>& sink) {
    const double cube = double(n) * double(n) * double(n);
    const double need = 4.0 * double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(bytes) + cube * double(bytes) +
                        double(kSlabBytes);
    const double avail = available_memory_bytes();
    if (avail > 0 && need > avail) {
        char b[256];
        std::snprintf(b, sizeof b, "the mean-field %s of a %lld^3 grid needs about %.1f GB of memory and %.1f GB is "
                      "available", name.c_str(), static_cast<long long>(n), need / 1e9, avail / 1e9);
        throw std::runtime_error(b);
    }
    if (bytes == 8) return components_in_memory<double>(vel_path, size_t(n), box_mpc, name, sink);
    components_in_memory<float>(vel_path, size_t(n), box_mpc, name, sink);
}

double mean_field_vweb_bytes(int64_t n, int bytes) {
    const double cube = double(n) * double(n) * double(n);
    return 6.0 * cube * double(bytes) + 3.0 * double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(bytes) +
           4.0 * cube + double(kSlabBytes);
}

std::vector<float> mean_field_vweb(const std::string& vel_path, int64_t n, double box_mpc, int bytes, double scale_factor,
                                   double hubble_h, double lambda_th) {
    const double need = mean_field_vweb_bytes(n, bytes), avail = available_memory_bytes();
    if (avail > 0 && need > avail) {
        char b[256];
        std::snprintf(b, sizeof b, "the mean-field V-web of a %lld^3 grid needs about %.1f GB of memory and %.1f GB is "
                      "available", static_cast<long long>(n), need / 1e9, avail / 1e9);
        throw std::runtime_error(b);
    }
    if (bytes == 8) return vweb_in_memory<double>(vel_path, size_t(n), box_mpc, scale_factor, hubble_h, lambda_th);
    return vweb_in_memory<float>(vel_path, size_t(n), box_mpc, scale_factor, hubble_h, lambda_th);
}

std::vector<double> mean_field_divergence(const std::string& vel_path, int64_t n, double box_mpc, int bytes) {
    if (bytes == 8) return divergence_in_memory<double>(vel_path, size_t(n), box_mpc);
    return divergence_in_memory<float>(vel_path, size_t(n), box_mpc);
}

namespace {

// One output's grids (or why not); one line of what was done. Throws (exit 1) when memory or disk do not suffice.
std::string write_output(const std::string& root_in, const std::string& stage_dir, bool force) {
    const std::string root = py_path(root_in);
    if (output_estimator(root) != "ps") return root + ": standard DTFE stores the mean field itself: nothing to do";
    const fs::path rp(root);
    FieldSet fset(rp.parent_path().empty() ? "." : rp.parent_path().string(), "ps", true, rp.filename().string());
    if (fset.face_gradient()) return root + ": this run stored the mean field itself (the face gradient): nothing to do";
    if (!fset.has("velocity")) return root + ": no velocity grid";
    const std::string vel = fset.field_path("velocity");
    const size_t n = size_t(fset.grid_n());
    const int item = fset.dtype_bytes("velocity");
    const double box = fset.meta.box_mpc;
    if (!force) {
        const auto have = mean_field_files(vel, box);
        if (have.count("divergence") && have.count("shear")) return root + ": up to date";
    }
    const double cube = double(n) * double(n) * double(n) * item;
    const double peak = peak_bytes(n, size_t(item));
    double avail = available_memory_bytes();
    if (avail <= 0) avail = physical_memory_bytes();
    char b[256];
    if (peak > avail) {
        std::snprintf(b, sizeof b, ": needs about %.1f GB of memory and %.1f GB is available (close the launcher's "
                      "Explore, or other programs)", peak / 1e9, avail / 1e9);
        throw std::runtime_error(root + b);
    }
    const std::string stage = stage_dir.empty() ? fs::temp_directory_path().string() : stage_dir;
    const double staged = 5.0 * cube;
    if (disk_free_bytes(stage) < staged + 1e9) {
        std::snprintf(b, sizeof b, " needs %.1f GB free (--stage-dir)", staged / 1e9);
        throw std::runtime_error(root + ": the stage folder " + stage + b);
    }
    const double written = 6.0 * cube;
    const std::string dir = fs::path(vel).parent_path().string();
    if (disk_free_bytes(dir) < written + 1e9) {
        std::snprintf(b, sizeof b, " needs %.1f GB free", written / 1e9);
        throw std::runtime_error(root + ": " + dir + b);
    }
    return item == 8 ? write_grids<double>(root, vel, n, box, stage) : write_grids<float>(root, vel, n, box, stage);
}

}  // namespace

int run_meanfield(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::string stage_dir;
    bool force = false;
    po::options_description opts(
        "lamina meanfield <output>... [options]\n\n"
        "The mean-field velocity divergence and shear of PS-DTFE outputs, written once for the whole grid beside each "
        "output's velocity grid ('<prefix>.a_velDivMean', '<prefix>.a_velShearMean', '<prefix>.meanfield.json'). Each "
        "output is '<snapshot dir>/<prefix>', e.g. .../snapdir_099/ps_output1024.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("stage-dir", po::value(&stage_dir), "where the shear's components wait (default: the temporary folder)")
        ("force", po::bool_switch(&force), "write grids that are up to date again");
    po::options_description hidden;
    hidden.add_options()("outputs", po::value(&outputs)->multitoken());
    po::positional_options_description pos;
    pos.add("outputs", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("meanfield", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || outputs.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    fftw_threads(omp_get_max_threads());
    for (const auto& root : outputs) {
        try {
            std::cout << write_output(root, stage_dir, force) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            return 1;
        }
    }
    return 0;
}

}  // namespace lamina
