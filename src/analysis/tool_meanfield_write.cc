// lamina meanfield: the mean-field velocity derivatives of PS-DTFE outputs, each field written once for the whole grid
// as its own file, so the launcher's Explore and the analysis tools read them as any grid and never compute them from
// the velocity. A PS-DTFE run writes them after its grids (MEAN_FIELD_GRIDS=1, the default); this command writes them
// for older outputs.
//
// Each argument is an output '<snapshot dir>/<prefix>'. Beside its '<prefix>.a_vel' it writes, in the velocity grid's
// precision (every grid of an output has one precision), '<prefix>.a_velDivMean' (N^3), '.a_velShearMean' (N^3 x 5),
// '.a_velVortMean' (N^3 x 3: (g_ij - g_ji)/2 over xy, xz, yz) and '.a_velGradMean' (N^3 x 9: g_ab = dv_a/dx_b): the
// spectral gradient of the velocity grid on the periodic box (raw u-units per Mpc, the binary's component order;
// dtfelib.fields._velgrad_terms), then the "meanfield" section of '<prefix>.manifest.json', which vouches for them
// while the velocity grid stays as it is. Only the fields not written yet are written (--force: all again); standard DTFE stores the mean field
// itself and is skipped, and a face-gradient PS run gets only the fields its FIELDS left out (it writes the mean
// flow's own '.a_velDiv' ... from the tessellation).
//
// The transforms are FFTW's in the grid's own precision, the wave numbers numpy's 2 pi fftfreq(n, 1/n) / box with the
// Nyquist mode zeroed and every spectral product formed in that precision; each g_ab is transformed back on its own
// and staged in --stage-dir (9 cubes; default: the system's temporary folder), then one pass sums each field's
// combination in double and stores it in the grid's precision, so the grids equal the Python tool's to the FFT's
// rounding. Memory: the three velocity spectra and one work spectrum, about 4 cubes of the grid (17 GB at 1024^3),
// checked against what is free first.
//
// --extra writes the optional fields beside them (MEAN_FIELD_EXTRA; none by default; any output, standard DTFE too):
// the Q-criterion and the helicity from the same staged gradient (and the velocity), the Helmholtz split from the
// velocity's spectra, and from the density contrast delta = rho / <rho> - 1 the potential, tidal tensor, acceleration,
// linear-theory velocity and density gradient (the snapshot's cosmology; spectral products in double, the inverse
// Laplacian with the true wave numbers, the odd operators' i k with the Nyquist mode zeroed) and the momentum, cell by
// cell. One output at a time: its components staged, then interleaved. The stamp records the density grid too, and
// vouches for the density's extras only while it is unchanged (fieldset.h extra_fields).
//
// Each quantity from its best source: where the output holds the run's own gradient of the mean flow ('.a_velGrad'
// of standard DTFE, or of a face-gradient PS run: exact cell averages from the tessellation), the gradient family
// (a default the run left out, the Q-criterion, the helicity) is made from it cell by cell, with nothing transformed
// or staged; the record names that grid and vouches for those fields only while it is unchanged, and a field of the
// family made before from the spectral derivative is made again from it.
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
#include "../posix_compat.h"
#include <omp.h>

#include "meanfield_fft.h"
#include "cli.h"
#include "fieldset.h"
#include "spectral.h"
#include "theory.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace fs = std::filesystem;

using namespace mfdetail;

namespace {

// The mean-field fields 'lamina meanfield' writes, each its own grid: (name, components) (fieldset.h
// mean_field_defaults). The pipeline writes them after each PS-DTFE run (MEAN_FIELD_GRIDS), so Explore and the
// analysis read them and never compute them.
const std::vector<std::pair<std::string, int>>& written_fields() { return mean_field_defaults(); }

// The cosmology the density's extras need: a, H0 and H(z) in km/s/Mpc, Omega_m, f = Omega_m(z)^0.55.
struct MeanFieldCosmo {
    double a, h0, omega_m, h_z, f;
};

// The density grid a stamp records: 'den' when one of 'names' was made from it (else '').
std::string stamp_density(const std::vector<std::string>& names, const std::string& den) {
    for (const auto& nm : names)
        if (const ExtraField* f = extra_field(nm); f && f->density) return den;
    return "";
}

// The staging folder of one output's pass: '<stage>/meanfield_<pid>_<time>', removed when done or on an error.
struct Stage {
    std::string dir;
    explicit Stage(const std::string& stage) {
        dir = (fs::path(stage) / ("meanfield_" + std::to_string(getpid()) + "_" +
                                  std::to_string(int64_t(now_s() * 1000) % 100000000))).generic_string();
        fs::create_directories(dir);
    }
    ~Stage() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// Writes one cube of the transform array 'acc' (after its c2r) times 'scale' as n^3 values of R to 'out'.
template <class R>
void write_cube(Padded<R>& acc, R scale, const std::string& out) {
    const size_t n = acc.n;
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + out);
    std::vector<R> row(n);
    try {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                for (size_t l = 0; l < n; l++) row[l] = acc.real(i, j, l) * scale;
                write_all(f, row.data(), n * sizeof(R), out);
            }
    } catch (...) {
        std::fclose(f);
        throw;
    }
    if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + out);
}

// Interleaves k staged cubes (n^3 values of R each) into the (n, n, n, k) grid file 'out', a slab of x-layers at a
// time; the staged cubes are removed after.
template <class R>
void interleave(const std::vector<std::string>& cubes, size_t n, const std::string& out) {
    const size_t k = cubes.size();
    std::vector<FILE*> src;
    auto close_all = [&] {
        for (FILE* f : src) std::fclose(f);
        src.clear();
    };
    FILE* o = std::fopen(out.c_str(), "wb");
    if (!o) throw std::runtime_error("cannot write " + out);
    try {
        for (const auto& p : cubes) {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot read " + p);
            src.push_back(f);
        }
        const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * k * sizeof(R)));
        std::vector<std::vector<R>> c(k);
        std::vector<R> slab;
        for (size_t s = 0; s < n; s += step) {
            const size_t m = std::min(step, n - s), cells = m * n * n;
            for (size_t q = 0; q < k; q++) {
                c[q].resize(cells);
                if (std::fread(c[q].data(), sizeof(R), cells, src[q]) != cells)
                    throw std::runtime_error("cannot read " + cubes[q]);
            }
            slab.resize(cells * k);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(cells); i++)
                for (size_t q = 0; q < k; q++) slab[size_t(i) * k + q] = c[q][size_t(i)];
            write_all(o, slab.data(), slab.size() * sizeof(R), out);
        }
    } catch (...) {
        close_all();
        std::fclose(o);
        throw;
    }
    close_all();
    std::fflush(o);
    full_flush(o);
    if (std::fclose(o) != 0) throw std::runtime_error("cannot write " + out);
    std::error_code ec;
    for (const auto& p : cubes) fs::remove(p, ec);
}

// Reads an (n, n, n, k) grid file of R in slabs into k padded transform arrays (k = 1 or 3); returns each
// component's mean (in double).
template <class R>
std::vector<double> read_into(const std::string& path, size_t n, std::vector<std::unique_ptr<Padded<R>>>& dst) {
    const size_t k = dst.size();
    std::vector<double> sum(k, 0.0);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * k * sizeof(R)));
    std::vector<R> slab;
    for (size_t s = 0; s < n; s += step) {
        const size_t m = std::min(step, n - s);
        slab.resize(m * n * n * k);
        if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
            std::fclose(f);
            throw std::runtime_error("cannot read " + path + " (shorter than " + std::to_string(n) + "^3 x " +
                                     std::to_string(k) + ")");
        }
        for (size_t a = 0; a < k; a++) {
            double part = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : part)
            for (int64_t i = 0; i < int64_t(m); i++)
                for (size_t j = 0; j < n; j++)
                    for (size_t l = 0; l < n; l++) {
                        const R v = slab[((size_t(i) * n + j) * n + l) * k + a];
                        dst[a]->real(s + size_t(i), j, l) = v;
                        part += double(v);
                    }
            sum[a] += part;
        }
    }
    std::fclose(f);
    for (auto& x : sum) x /= double(n) * double(n) * double(n);
    return sum;
}

// The velocity-gradient family: the default four, the Q-criterion and the helicity. The nine g_ab = d v_a / d x_b:
// the run's own gradient grid 'run_grad' when the output holds one (run_gradient_grid; N^3 x 9, the same order), else
// each transformed back on its own and staged; then one pass over them (and, for the helicity, the velocity) writes
// every field, summed in double, stored in R. Writes '<path>.partial' for each name.
template <class R>
void write_gradient_family(const std::string& vel_path, const std::string& run_grad, size_t n, double box,
                           const std::string& tmp, const std::vector<std::string>& names,
                           const std::map<std::string, std::string>& partial, double t0) {
    std::vector<std::string> gpath(9);
    if (run_grad.empty()) {
        // the three velocity components, read in slabs straight into their padded transform arrays
        std::vector<std::unique_ptr<Padded<R>>> spec;
        for (int a = 0; a < 3; a++) spec.push_back(std::make_unique<Padded<R>>(n));
        read_into<R>(vel_path, n, spec);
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
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                const R* sp = spec[size_t(a)]->p;
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(n); i++)
                    for (size_t j = 0; j < n; j++)
                        for (size_t l = 0; l < h; l++) {
                            // spec_a * i k_b in R: (sr, si) * (0, k) = (-si k, sr k)
                            const R kb = b == 0 ? ik_full[size_t(i)] : b == 1 ? ik_full[j] : ik_half[l];
                            const size_t m = (size_t(i) * n + j) * h + l;
                            const R sr = sp[2 * m], si = sp[2 * m + 1];
                            acc.p[2 * m] = R(0) - si * kb;
                            acc.p[2 * m + 1] = sr * kb;
                        }
                FFT<R>::execute(c2r);
                const std::string out = tmp + "/g" + std::to_string(a) + std::to_string(b);
                write_cube(acc, inv, out);
                gpath[size_t(a * 3 + b)] = out;
                char t[64];
                std::snprintf(t, sizeof t, "%.0f", now_s() - t0);
                std::cout << "  d v_" << "xyz"[a] << " / d " << "xyz"[b] << ": " << t << " s" << std::endl;
            }
        FFT<R>::destroy(c2r);
        spec.clear();
    }

    // the fields from the staged g (or the run's gradient grid), a slab of x-layers at a time
    enum Kind { kLinear, kQ, kHelicity };
    struct Out {
        std::string name;
        Kind kind = kLinear;
        std::vector<std::vector<std::tuple<int, int, double>>> terms;
        size_t k = 1;
        FILE* f = nullptr;
    };
    std::vector<Out> outs;
    bool need_v = false;
    auto close_outs = [&] {
        for (auto& q : outs)
            if (q.f) std::fclose(q.f), q.f = nullptr;
    };
    for (const auto& nm : names) {
        Out o;
        o.name = nm;
        if (nm == "qcriterion") {
            o.kind = kQ;
        } else if (nm == "helicity") {
            o.kind = kHelicity;
            need_v = true;
        } else {
            for (const auto& comp : velgrad_terms(nm)) {
                std::vector<std::tuple<int, int, double>> c;
                for (const auto& t : comp) c.emplace_back(t.a, t.b, t.coef);
                o.terms.push_back(c);
            }
            o.k = o.terms.size();
        }
        o.f = std::fopen(partial.at(nm).c_str(), "wb");
        if (!o.f) {
            close_outs();
            throw std::runtime_error("cannot write " + partial.at(nm));
        }
        outs.push_back(std::move(o));
    }
    std::vector<FILE*> src;
    auto close_src = [&] {
        for (FILE* f : src) std::fclose(f);
        src.clear();
    };
    const size_t vsrc = run_grad.empty() ? 9 : 1;   // the velocity's place in src
    try {
        if (run_grad.empty()) {
            for (const auto& p : gpath) {
                FILE* f = std::fopen(p.c_str(), "rb");
                if (!f) throw std::runtime_error("cannot read " + p);
                src.push_back(f);
            }
        } else {
            FILE* f = std::fopen(run_grad.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot read " + run_grad);
            src.push_back(f);
        }
        if (need_v) {
            FILE* f = std::fopen(vel_path.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot read " + vel_path);
            src.push_back(f);
        }
        const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * (run_grad.empty() ? 12 : 21) * sizeof(R)));
        std::vector<std::vector<R>> g(9);
        std::vector<R> v, slab, packed;
        for (size_t s = 0; s < n; s += step) {
            const size_t m = std::min(step, n - s), cells = m * n * n;
            for (size_t c = 0; c < 9; c++) g[c].resize(cells);
            if (run_grad.empty()) {
                for (size_t c = 0; c < 9; c++)
                    if (std::fread(g[c].data(), sizeof(R), cells, src[c]) != cells)
                        throw std::runtime_error("cannot read " + gpath[c]);
            } else {   // the run's grid: nine components side by side in each cell
                packed.resize(cells * 9);
                if (std::fread(packed.data(), sizeof(R), cells * 9, src[0]) != cells * 9)
                    throw std::runtime_error("cannot read " + run_grad);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(cells); i++)
                    for (size_t c = 0; c < 9; c++) g[c][size_t(i)] = packed[size_t(i) * 9 + c];
            }
            if (need_v) {
                v.resize(cells * 3);
                if (std::fread(v.data(), sizeof(R), cells * 3, src[vsrc]) != cells * 3)
                    throw std::runtime_error("cannot read " + vel_path);
            }
            for (auto& o : outs) {
                const size_t k = o.k;
                slab.resize(cells * k);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(cells); i++) {
                    const size_t ci = size_t(i);
                    if (o.kind == kQ) {         // Q = (|Omega|^2 - |S|^2) / 2 = -tr(g g) / 2
                        double q = 0.0;
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) q += double(g[size_t(a * 3 + b)][ci]) * double(g[size_t(b * 3 + a)][ci]);
                        slab[ci] = R(-0.5 * q);
                    } else if (o.kind == kHelicity) {   // v . curl v, curl v = (g_zy - g_yz, g_xz - g_zx, g_yx - g_xy)
                        auto G = [&](int a, int b) { return double(g[size_t(a * 3 + b)][ci]); };
                        const double wx = G(2, 1) - G(1, 2), wy = G(0, 2) - G(2, 0), wz = G(1, 0) - G(0, 1);
                        slab[ci] = R(double(v[ci * 3]) * wx + double(v[ci * 3 + 1]) * wy + double(v[ci * 3 + 2]) * wz);
                    } else {
                        for (size_t c = 0; c < k; c++) {
                            double val = 0.0;
                            for (const auto& [a, b, coef] : o.terms[c]) val += coef * double(g[size_t(a * 3 + b)][ci]);
                            slab[ci * k + c] = R(val);
                        }
                    }
                }
                write_all(o.f, slab.data(), slab.size() * sizeof(R), partial.at(o.name));
            }
        }
    } catch (...) {
        close_src();
        close_outs();
        throw;
    }
    close_src();
    for (auto& o : outs) {
        std::fflush(o.f);
        full_flush(o.f);
        const int rc = std::fclose(o.f);
        o.f = nullptr;
        if (rc != 0) throw std::runtime_error("cannot write " + partial.at(o.name));
    }
    std::error_code ec;
    for (const auto& p : gpath)
        if (!p.empty()) fs::remove(p, ec);
}

// The wave numbers of one mode: kz (the Nyquist mode zeroed, numpy's: for the odd operators i k) and the true ones
// (the Nyquist mode kept, for k^2 and the tidal tensor's diagonal).
struct Waves {
    std::vector<double> zf, zh, tf, th;    // zeroed / true, full axis and half axis
    Waves(size_t n, double box) {
        zf = wavenumbers(int64_t(n), box, false);
        zh = wavenumbers(int64_t(n), box, true);
        tf = zf;
        th = zh;
        if (n % 2 == 0) {
            const double kn = M_PI * double(n) / box;     // the Nyquist mode: -n/2 in fftfreq, +n/2 in rfftfreq
            tf[n / 2] = -kn;
            th[n / 2] = kn;
        }
    }
};

// One output of the spectral extras: its k components, each the inverse transform of 'fill(c, acc)' (which sets
// every complex mode of acc, unnormalised) times 1/N^3, staged and interleaved into 'partial'.
template <class R>
void write_spectral(Padded<R>& acc, typename FFT<R>::plan c2r, int k, const std::string& tmp,
                    const std::string& name, const std::string& partial,
                    const std::function<void(int, Padded<R>&)>& fill, double t0) {
    const size_t n = acc.n;
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    std::vector<std::string> cubes;
    for (int c = 0; c < k; c++) {
        fill(c, acc);
        FFT<R>::execute(c2r);
        const std::string out = k == 1 ? partial : tmp + "/" + name + std::to_string(c);
        write_cube(acc, inv, out);
        cubes.push_back(out);
        char t[64];
        std::snprintf(t, sizeof t, "%.0f", now_s() - t0);
        std::cout << "  " << name << (k > 1 ? " " + std::to_string(c + 1) + "/" + std::to_string(k) : "") << ": " << t
                  << " s" << std::endl;
    }
    if (k > 1) interleave<R>(cubes, n, partial);
}

// The Helmholtz parts of the velocity: curl-free k (k . V) / k^2 (its k = 0 mode 0) and rotational V minus it (the
// box mean kept), V the velocity's spectrum.
template <class R>
void write_helmholtz(const std::string& vel_path, size_t n, double box, const std::string& tmp,
                     const std::vector<std::string>& names, const std::map<std::string, std::string>& partial,
                     double t0) {
    std::vector<std::unique_ptr<Padded<R>>> spec;
    for (int a = 0; a < 3; a++) spec.push_back(std::make_unique<Padded<R>>(n));
    read_into<R>(vel_path, n, spec);
    for (auto& sp : spec) {
        auto plan = FFT<R>::r2c(n, sp->p);
        FFT<R>::execute(plan);
        FFT<R>::destroy(plan);
    }
    const Waves w(n, box);
    const size_t h = n / 2 + 1;
    Padded<R> acc(n);
    auto c2r = FFT<R>::c2r(n, acc.p);
    try {
        for (const auto& nm : names) {
            const bool rot = nm == "velocity_rotational";
            write_spectral<R>(acc, c2r, 3, tmp, nm, partial.at(nm), [&](int c, Padded<R>& out) {
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(n); i++)
                    for (size_t j = 0; j < n; j++)
                        for (size_t l = 0; l < h; l++) {
                            const size_t m = (size_t(i) * n + j) * h + l;
                            const double kz[3] = {w.zf[size_t(i)], w.zf[j], w.zh[l]};
                            const double k2 = kz[0] * kz[0] + kz[1] * kz[1] + kz[2] * kz[2];
                            double dr = 0.0, di = 0.0;        // k . V
                            for (int a = 0; a < 3; a++) {
                                dr += kz[a] * double(spec[size_t(a)]->p[2 * m]);
                                di += kz[a] * double(spec[size_t(a)]->p[2 * m + 1]);
                            }
                            const double s = k2 > 0 ? kz[c] / k2 : 0.0;
                            double re = s * dr, im = s * di;
                            if (rot) {
                                re = double(spec[size_t(c)]->p[2 * m]) - re;
                                im = double(spec[size_t(c)]->p[2 * m + 1]) - im;
                            }
                            out.p[2 * m] = R(re);
                            out.p[2 * m + 1] = R(im);
                        }
            }, t0);
        }
    } catch (...) {
        FFT<R>::destroy(c2r);
        throw;
    }
    FFT<R>::destroy(c2r);
}

// The density's extras from D, the spectrum of delta = rho / <rho> - 1 (its k = 0 mode 0), psi = -D / k^2 (nabla^2
// psi = delta): the potential phi = C psi, C = 3/2 Omega_m H0^2 / a ((km/s)^2); the tidal tensor d_i d_j psi
// (= k_i k_j D / k^2; xx xy xz yy yz zz, its trace delta); the acceleration -grad phi = -C i k psi; the linear-theory
// velocity -a H f grad psi; the density gradient i k D. The momentum rho / <rho> v is made cell by cell.
template <class R>
void write_density_extras(const std::string& den_path, const std::string& vel_path, size_t n, double box,
                          const MeanFieldCosmo& cosmo, const std::string& tmp, const std::vector<std::string>& names,
                          const std::map<std::string, std::string>& partial, double t0) {
    std::vector<std::unique_ptr<Padded<R>>> dv;
    dv.push_back(std::make_unique<Padded<R>>(n));
    const double mean = read_into<R>(den_path, n, dv).at(0);
    if (!(mean > 0) || !std::isfinite(mean)) throw std::runtime_error(den_path + ": the density's mean is not positive");
    const bool spectral = std::any_of(names.begin(), names.end(), [](const std::string& s) { return s != "momentum"; });
    if (std::find(names.begin(), names.end(), "momentum") != names.end()) {
        // momentum = rho / <rho> v, a slab of x-layers at a time from the velocity file and the density array
        const std::string out = partial.at("momentum");
        FILE* fv = std::fopen(vel_path.c_str(), "rb");
        if (!fv) throw std::runtime_error("cannot read " + vel_path);
        FILE* fo = std::fopen(out.c_str(), "wb");
        if (!fo) {
            std::fclose(fv);
            throw std::runtime_error("cannot write " + out);
        }
        try {
            const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
            std::vector<R> v;
            const double im = 1.0 / mean;
            for (size_t s = 0; s < n; s += step) {
                const size_t m = std::min(step, n - s);
                v.resize(m * n * n * 3);
                if (std::fread(v.data(), sizeof(R), v.size(), fv) != v.size())
                    throw std::runtime_error("cannot read " + vel_path);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(m); i++)
                    for (size_t j = 0; j < n; j++)
                        for (size_t l = 0; l < n; l++) {
                            const double r = double(dv[0]->real(s + size_t(i), j, l)) * im;
                            R* p = v.data() + ((size_t(i) * n + j) * n + l) * 3;
                            for (int a = 0; a < 3; a++) p[a] = R(r * double(p[a]));
                        }
                write_all(fo, v.data(), v.size() * sizeof(R), out);
            }
        } catch (...) {
            std::fclose(fv);
            std::fclose(fo);
            throw;
        }
        std::fclose(fv);
        std::fflush(fo);
        full_flush(fo);
        if (std::fclose(fo) != 0) throw std::runtime_error("cannot write " + out);
        std::cout << "  momentum: " << int(now_s() - t0) << " s" << std::endl;
    }
    if (!spectral) return;
    Padded<R>& d = *dv[0];
    {
        auto plan = FFT<R>::r2c(n, d.p);
        FFT<R>::execute(plan);
        FFT<R>::destroy(plan);
    }
    // D of delta: rho / <rho> (the k = 0 mode 0, so the -1 drops out)
    const size_t h = n / 2 + 1;
    {
        const R s = R(1.0 / mean);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n * n * h * 2); i++) d.p[i] *= s;
        d.p[0] = d.p[1] = R(0);
    }
    const Waves w(n, box);
    Padded<R> acc(n);
    auto c2r = FFT<R>::c2r(n, acc.p);
    // every mode: re, im of mult(k) * D, mult = (a + i b) built from the zeroed (kz) and true (kt) wave numbers
    auto each = [&](Padded<R>& out, auto mult) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n); i++)
            for (size_t j = 0; j < n; j++)
                for (size_t l = 0; l < h; l++) {
                    const size_t m = (size_t(i) * n + j) * h + l;
                    const double kz[3] = {w.zf[size_t(i)], w.zf[j], w.zh[l]};
                    const double kt[3] = {w.tf[size_t(i)], w.tf[j], w.th[l]};
                    const double k2 = kt[0] * kt[0] + kt[1] * kt[1] + kt[2] * kt[2];
                    const auto [a, b] = k2 > 0 ? mult(kz, kt, k2) : std::pair<double, double>{0.0, 0.0};
                    const double dr = double(d.p[2 * m]), di = double(d.p[2 * m + 1]);
                    out.p[2 * m] = R(a * dr - b * di);
                    out.p[2 * m + 1] = R(a * di + b * dr);
                }
    };
    const double C = 1.5 * cosmo.omega_m * cosmo.h0 * cosmo.h0 / cosmo.a;
    const double vlin = cosmo.a * cosmo.h_z * cosmo.f;
    static const int kSym[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    try {
        for (const auto& nm : names) {
            if (nm == "momentum") continue;
            const std::string& out = partial.at(nm);
            if (nm == "potential") {          // C psi = -C D / k^2
                write_spectral<R>(acc, c2r, 1, tmp, nm, out, [&](int, Padded<R>& o) {
                    each(o, [&](const double*, const double*, double k2) { return std::pair<double, double>{-C / k2, 0.0}; });
                }, t0);
            } else if (nm == "tidal") {       // k_i k_j D / k^2 (the diagonal with the true k: trace delta)
                write_spectral<R>(acc, c2r, 6, tmp, nm, out, [&](int c, Padded<R>& o) {
                    const int a = kSym[c][0], b = kSym[c][1];
                    each(o, [&](const double* kz, const double* kt, double k2) {
                        return std::pair<double, double>{(a == b ? kt[a] * kt[a] : kz[a] * kz[b]) / k2, 0.0};
                    });
                }, t0);
            } else if (nm == "acceleration") {   // -grad (C psi) = -i k C psi = i k C D / k^2
                write_spectral<R>(acc, c2r, 3, tmp, nm, out, [&](int c, Padded<R>& o) {
                    each(o, [&](const double* kz, const double*, double k2) { return std::pair<double, double>{0.0, C * kz[c] / k2}; });
                }, t0);
            } else if (nm == "velocity_linear") {   // -a H f grad psi = i a H f k D / k^2
                write_spectral<R>(acc, c2r, 3, tmp, nm, out, [&](int c, Padded<R>& o) {
                    each(o, [&](const double* kz, const double*, double k2) { return std::pair<double, double>{0.0, vlin * kz[c] / k2}; });
                }, t0);
            } else if (nm == "density_gradient") {   // i k D
                write_spectral<R>(acc, c2r, 3, tmp, nm, out, [&](int c, Padded<R>& o) {
                    each(o, [&](const double* kz, const double*, double) { return std::pair<double, double>{0.0, kz[c]}; });
                }, t0);
            }
        }
    } catch (...) {
        FFT<R>::destroy(c2r);
        throw;
    }
    FFT<R>::destroy(c2r);
}

}  // namespace

namespace {

// The fields of the gradient pass (write_gradient_family): the default four, the Q-criterion and the helicity.
bool gradient_family(const std::string& nm) {
    if (nm == "qcriterion" || nm == "helicity") return true;
    for (const auto& [f, _] : mean_field_defaults())
        if (f == nm) return true;
    return false;
}

// The run's own grid of the mean flow's velocity gradient, '<prefix>.a_velGrad' in the velocity's precision, when the
// output holds one: standard DTFE's (the cell average of the interpolant's gradient, constant in each tetrahedron) or
// a face-gradient PS run's (the exact cell average of the mean flow's gradient, from the tessellation's faces); ''
// otherwise (a PS run without the face gradient stores the streams' average there, not the mean flow's). The gradient
// family is then made from it cell by cell: the linear ones (divergence, shear, vorticity) are its exact cell
// averages, and nothing is transformed or staged.
std::string run_gradient_grid(const FieldSet& fset, const std::string& est, int item) {
    try {
        if (!fset.has("gradient") || (est == "ps" && !fset.face_gradient())) return "";
        if (fset.dtype_bytes("gradient") != item) return "";
        return fset.field_path("gradient");
    } catch (const std::exception&) {   // (not an N^3 x 9 grid)
        return "";
    }
}

// One output's grids (or why not); one line of what was done. Throws (exit 1) when memory or disk do not suffice.
// 'extras': the optional fields wanted (extra_fields' names); 'defaults': the default four for a PS-DTFE run.
std::string write_output(const std::string& root_in, const std::string& stage_dir, bool force, bool defaults,
                         const std::vector<std::string>& extras) {
    const std::string root = py_path(root_in);
    const std::string est = output_estimator(root);
    const fs::path rp(root);
    FieldSet fset(rp.parent_path().empty() ? "." : rp.parent_path().generic_string(), est, true, rp.filename().generic_string());
    // the default four: a PS-DTFE run that stored the stream average; standard DTFE stores the mean field itself, and
    // so does a face-gradient run, for the fields its FIELDS asked: only those it did not write are made here (an
    // output from before FIELDS asked for the vorticity and gradient), so Explore never computes one
    std::string skip;
    std::vector<std::string> run_wrote;
    if (defaults) {
        if (est != "ps") {
            skip = "standard DTFE stores the mean field itself";
        } else if (fset.face_gradient()) {
            for (const auto& [nm, _] : written_fields())
                if (fset.has(nm)) run_wrote.push_back(nm);
            if (run_wrote.size() == written_fields().size())
                skip = "this run stored the mean field itself (the face gradient)";
        }
    }
    const bool want_defaults = defaults && skip.empty();
    if (!want_defaults && extras.empty()) return root + ": " + (skip.empty() ? "no fields asked for" : skip) + ": nothing to do";
    if (!fset.has("velocity")) return root + ": no velocity grid";
    const std::string vel = fset.field_path("velocity");
    const size_t n = size_t(fset.grid_n());
    const int item = fset.dtype_bytes("velocity");
    const double box = fset.meta.box_mpc;
    if (!(box > 0)) return root + ": the box is not known (no snapshot header beside it)";
    // (the extras the run wrote itself, exact, stay even with --force: run_exact_extras)
    const auto run_extras = run_exact_extras(vel);
    bool need_den = false;
    for (const auto& x : extras)
        if (extra_field(x) && extra_field(x)->density && !run_extras.count(x)) need_den = true;
    std::string den = fset.has("density") ? fset.field_path("density") : "";   // kept extras may come from it too
    if (need_den) {
        if (!fset.has("density")) return root + ": no density grid (the potential, tidal tensor, acceleration, linear "
                                                 "velocity, density gradient and momentum are made from it)";
        den = fset.field_path("density");
        if (fset.dtype_bytes("density") != item)
            return root + ": the density and velocity grids differ in precision";
    }
    const std::string run_grad = run_gradient_grid(fset, est, item);
    // the fields not written yet (--force: all); those written for this velocity grid stay, except the gradient
    // family's made from the spectral derivative of the velocity while the run's own gradient grid is there now
    auto have = force ? run_extras : mean_field_files(vel, box);
    const auto record = mean_field_record(vel);
    const std::vector<std::string> made_from_grad = record ? mean_field_from_gradient(*record) : std::vector<std::string>{};
    auto listed_in = [](const std::vector<std::string>& v, const std::string& s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };
    std::vector<std::string> remade;
    if (!run_grad.empty())
        for (auto it = have.begin(); it != have.end();) {
            const std::string& nm = it->first;
            const bool wanted = listed_in(extras, nm) ||
                                (want_defaults && !listed_in(run_wrote, nm) &&
                                 std::any_of(mean_field_defaults().begin(), mean_field_defaults().end(),
                                             [&](const auto& d) { return d.first == nm; }));
            if (wanted && gradient_family(nm) && !listed_in(made_from_grad, nm)) {
                remade.push_back(nm);
                it = have.erase(it);
            } else {
                ++it;
            }
        }
    const MeanFieldWork work = mean_field_work(want_defaults, run_wrote, extras, have, !run_grad.empty());
    const std::vector<std::string>&grad_names = work.grad_names, &helm_names = work.helm_names,
                                  &den_names = work.den_names;
    const int comps = work.comps;
    std::vector<std::string> kept;   // (the meanfield record's: not the run's own extras, which its run record vouches for)
    for (const auto& [nm, _] : have)
        if (!run_extras.count(nm)) kept.push_back(nm);
    if (!run_wrote.empty() && skip.empty()) {   // the face gradient's own, kept as the run wrote them
        std::string l;
        for (const auto& nm : run_wrote) l += (l.empty() ? "" : ", ") + nm;
        skip = "the run's face gradient wrote " + l;
    }
    {
        std::vector<std::string> own;   // the extras the run deposited itself (exact): kept as it wrote them
        for (const auto& x : extras)
            if (run_extras.count(x)) own.push_back(x);
        std::string l;
        for (size_t i = 0; i < own.size(); i++) l += (i == 0 ? "" : i + 1 == own.size() ? " and " : ", ") + own[i];
        if (!own.empty()) skip += std::string(skip.empty() ? "" : "; ") + "the run deposited " + l + " itself (exact)";
    }
    if (grad_names.empty() && helm_names.empty() && den_names.empty())
        return root + ": up to date" + (skip.empty() ? "" : " (" + skip + ")");

    // memory: the gradient pass (unless it reads the run's gradient grid) and the Helmholtz split hold the three
    // velocity spectra and a work spectrum, the density's extras the density spectrum and a work spectrum
    const double cube = double(n) * double(n) * double(n) * item;
    const double padded = double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(item);
    const bool velocity_spectra = (!grad_names.empty() && run_grad.empty()) || !helm_names.empty();
    const double peak = (velocity_spectra ? 4.0 : den_names.empty() ? 0.0 : 2.0) * padded + 2.0 * double(kSlabBytes);
    double avail = available_memory_bytes();
    if (avail <= 0) avail = physical_memory_bytes();
    char b[256];
    if (peak > avail) {
        std::snprintf(b, sizeof b, ": needs about %.1f GB of memory and %.1f GB is available (close the launcher's "
                      "Explore, or other programs)", peak / 1e9, avail / 1e9);
        throw std::runtime_error(root + b);
    }
    // the stage: the nine g_ab of the gradient pass, else one output's components (mean_field_work)
    const int staged_cubes = work.staged_cubes;
    const std::string stage = stage_dir.empty() ? fs::temp_directory_path().generic_string() : stage_dir;
    const double staged = double(staged_cubes) * cube;
    if (staged > 0 && disk_free_bytes(stage) < staged + 1e9) {
        std::snprintf(b, sizeof b, " needs %.1f GB free (--stage-dir)", staged / 1e9);
        throw std::runtime_error(root + ": the stage folder " + stage + b);
    }
    const double written = double(comps) * cube;
    const std::string dir = fs::path(vel).parent_path().generic_string();
    if (disk_free_bytes(dir) < written + 1e9) {
        std::snprintf(b, sizeof b, " needs %.1f GB free", written / 1e9);
        throw std::runtime_error(root + ": " + dir + b);
    }
    MeanFieldCosmo cosmo{};
    if (!den_names.empty()) {
        // the snapshot's cosmology; H(z) and f = Omega_m(z)^0.55 as void_stats' cosmology_at
        const theory::Cosmo c = theory::snapshot_cosmology(root);
        const double z = fset.meta.redshift;
        cosmo = {1.0 / (1.0 + z), 100.0 * c.h, c.omega_m, 100.0 * c.h * std::sqrt(theory::e2_of_z(z, c)),
                 std::pow(theory::omega_m_of_z(z, c), 0.55)};
    }

    const double t0 = now_s();
    const auto paths = mean_field_paths(vel);
    const std::vector<std::string> names = work.names();
    std::map<std::string, std::string> partial;
    for (const auto& nm : names) partial[nm] = paths.at(nm) + ".partial";
    // the fields the record says were made from the run's gradient grid: those kept that were, and the gradient
    // family made now when it came from that grid
    auto from_gradient = [&](const std::vector<std::string>& of, bool made_now) {
        std::vector<std::string> out;
        for (const auto& nm : of)
            if (listed_in(made_from_grad, nm) || (made_now && !run_grad.empty() && listed_in(grad_names, nm)))
                out.push_back(nm);
        return out;
    };
    std::string grad_file = run_grad;
    if (grad_file.empty() && record)
        if (const auto* g = record->if_contains("gradient"); g && g->is_object() && g->as_object().contains("name"))
            grad_file = (fs::path(vel).parent_path() / json_str(g->as_object().at("name"))).generic_string();
    std::error_code ec;
    clear_mean_field_stamp(vel);   // nothing old stays trusted while this writes
    try {
        Stage tmp(stage);
        if (!grad_names.empty())
            item == 8 ? write_gradient_family<double>(vel, run_grad, n, box, tmp.dir, grad_names, partial, t0)
                      : write_gradient_family<float>(vel, run_grad, n, box, tmp.dir, grad_names, partial, t0);
        if (!helm_names.empty())
            item == 8 ? write_helmholtz<double>(vel, n, box, tmp.dir, helm_names, partial, t0)
                      : write_helmholtz<float>(vel, n, box, tmp.dir, helm_names, partial, t0);
        if (!den_names.empty())
            item == 8 ? write_density_extras<double>(den, vel, n, box, cosmo, tmp.dir, den_names, partial, t0)
                      : write_density_extras<float>(den, vel, n, box, cosmo, tmp.dir, den_names, partial, t0);
        for (const auto& nm : names) put_in_place(partial[nm], paths.at(nm));
    } catch (...) {
        for (const auto& [nm, p] : partial) fs::remove(p, ec);
        if (!kept.empty())
            write_mean_field_stamp(vel, box, kept, stamp_density(kept, den), grad_file, from_gradient(kept, false));
        throw;
    }
    std::vector<std::string> stamped;                     // the defaults' then the extras' order: the new and those kept
    auto listed = [&](const std::string& nm) {
        return std::find(names.begin(), names.end(), nm) != names.end() ||
               std::find(kept.begin(), kept.end(), nm) != kept.end();
    };
    for (const auto& [nm, _] : written_fields())
        if (listed(nm)) stamped.push_back(nm);
    for (const auto& f : extra_fields())
        if (listed(f.name)) stamped.push_back(f.name);
    // last: the grids are complete
    write_mean_field_stamp(vel, box, stamped, stamp_density(stamped, den), grad_file, from_gradient(stamped, true));
    double total = 0;
    std::string list;
    for (const auto& nm : names) {
        total += double(fs::file_size(paths.at(nm)));
        list += (list.empty() ? "" : ", ") + fs::path(paths.at(nm)).filename().generic_string();
    }
    std::snprintf(b, sizeof b, " (%.1f GB) in %.0f s", total / 1e9, now_s() - t0);
    std::string from;
    if (!run_grad.empty() && !grad_names.empty()) {
        from = "the gradient family from the run's own " + fs::path(run_grad).filename().generic_string();
        if (!remade.empty()) {
            std::string l;
            for (const auto& nm : remade) l += (l.empty() ? "" : ", ") + nm;
            from += "; made again from it: " + l;
        }
    }
    std::string notes = skip;
    if (!from.empty()) notes += (notes.empty() ? "" : "; ") + from;
    return root + ": wrote " + list + b + (notes.empty() ? "" : " (" + notes + ")");
}

}  // namespace

int run_meanfield(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::string stage_dir, extra;
    bool force = false, no_defaults = false;
    po::options_description opts(
        "lamina meanfield <output>... [options]\n\n"
        "The mean-field velocity divergence, shear, vorticity and gradient of PS-DTFE outputs, each written once for "
        "the whole grid in the velocity grid's precision beside it ('<prefix>.a_velDivMean', '.a_velShearMean', "
        "'.a_velVortMean', '.a_velGradMean', then their record in '<prefix>.manifest.json'); a PS-DTFE run writes them itself "
        "(MEAN_FIELD_GRIDS). With --extra also the optional fields (any output, standard DTFE too; MEAN_FIELD_EXTRA): "
        "potential ('.a_phi', (km/s)^2), qcriterion ('.a_velQ'), helicity ('.a_velHelicity'), helmholtz (the "
        "velocity's curl-free and rotational parts '.a_velCurlFree', '.a_velRot'), tidal ('.a_tidal', xx xy xz yy yz "
        "zz), acceleration ('.a_accel', -grad phi), velocity_linear ('.a_velLin', -a H f grad nabla^-2 delta, km/s), "
        "momentum ('.a_momentum', rho/rho_bar v) and density_gradient ('.a_denGrad', 1/Mpc). The gradient's fields "
        "(the four, qcriterion, helicity) come from the run's own '.a_velGrad' where the output holds one of the mean "
        "flow (standard DTFE, a face-gradient PS run), else from the velocity's spectral derivative. The momentum and the "
        "density gradient a run deposited itself (exact cell averages: 'momentum_a', 'densityGradient_a', which lamina "
        "run adds for MEAN_FIELD_EXTRA where the deposit is exact and on the CPU) are kept as it wrote them. Each output is "
        "'<snapshot dir>/<prefix>', e.g. .../snapdir_099/ps_output1024.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("extra", po::value(&extra), "the optional fields to write too, space- or comma-separated (or all)")
        ("no-defaults", po::bool_switch(&no_defaults), "write only the --extra fields, not the default four")
        ("stage-dir", po::value(&stage_dir), "where the velocity derivatives and components wait while the fields "
                                              "are written (default: the temporary folder)")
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
    std::vector<std::string> extras;
    try {
        extras = extra_fields_of(extra);
    } catch (const std::exception& e) {
        std::cerr << "lamina meanfield: " << e.what() << std::endl;
        return 2;
    }
    fftw_threads(omp_get_max_threads());
    for (const auto& root : outputs) {
        try {
            std::cout << write_output(root, stage_dir, force, !no_defaults, extras) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            return 1;
        }
    }
    return 0;
}

}  // namespace lamina
