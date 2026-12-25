// lamina meanfield: the mean-field velocity derivatives of PS-DTFE outputs, each field written once for the whole grid
// as its own file, so the launcher's Explore and the analysis tools read them as any grid and never compute them from
// the velocity. A PS-DTFE run writes them after its grids, those its FIELDS name (MEAN_FIELD_GRIDS=1, the default); this command writes them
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
// The derivatives are filters of the grid's lines (gradient_lines.h) in double, the wave numbers numpy's
// 2 pi fftfreq(n, 1/n) / box with the Nyquist mode zeroed: the Python tool's three-dimensional transforms to their
// rounding. Those along x are held in memory (3 cubes of the grid, 13 GB at 1024^3, checked against what is free
// first); then an x-layer at a time each field's combination is summed in double, stored in the grid's precision and
// written, on every thread, nothing staged.
//
// --extra writes the optional fields beside them (MEAN_FIELD_EXTRA; none by default; any output, standard DTFE too):
// the Q-criterion and the helicity from the same gradient (and the velocity), the Helmholtz split from the
// velocity's spectra, and from the density contrast delta = rho / <rho> - 1 the potential, tidal tensor, acceleration,
// linear-theory velocity and density gradient (the snapshot's cosmology; spectral products in double, the inverse
// Laplacian with the true wave numbers, the odd operators' i k with the Nyquist mode zeroed) and the momentum, cell by
// cell. One output at a time by three-dimensional transforms (FFTW's, in the grid's precision): its components staged
// in --stage-dir (default: the system's temporary folder), then interleaved. The stamp records the density grid too, and
// vouches for the density's extras only while it is unchanged (fieldset.h extra_fields); it also has the factor each of those
// that hang on the cosmology was made with (cosmo_factors), and one with another factor now is written again.
//
// Each quantity from its best source: where the output holds the run's own gradient of the mean flow ('.a_velGrad'
// of standard DTFE, or of a face-gradient PS run: exact cell averages from the tessellation), the gradient family
// (a default the run left out, the Q-criterion, the helicity) is made from it cell by cell, with nothing transformed; the record names that grid and vouches for those fields only while it is unchanged, and a field of the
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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <fftw3.h>
#include "../posix_compat.h"
#include <omp.h>

#include "meanfield_fft.h"
#include "cli.h"
#include "fieldset.h"
#include "gradient_lines.h"
#include "grid_file.h"
#include "spectral.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "../gb_units.h"

namespace lamina {

namespace fs = std::filesystem;

using namespace mfdetail;

namespace {

// The mean-field fields 'lamina meanfield' writes, each its own grid: (name, components) (fieldset.h
// mean_field_defaults). The pipeline writes them after each PS-DTFE run (MEAN_FIELD_GRIDS), so Explore and the
// analysis read them and never compute them.
const std::vector<std::pair<std::string, int>>& written_fields() { return mean_field_defaults(); }

// The factors of the density's extras that hang on the snapshot's cosmology: 3/2 Omega_m H0^2 / a of the potential and the
// acceleration, a H f of the linear-theory velocity (H in km/s/Mpc, f = dlnD / dlna).
using CosmoFactors = std::map<std::string, double>;
CosmoFactors cosmo_factors(const theory::Cosmo& c, double z) {
    const double a = 1.0 / (1.0 + z), h0 = 100.0 * c.h, poisson = 1.5 * c.omega_m * h0 * h0 / a;
    return {{"potential", poisson}, {"acceleration", poisson},
            {"velocity_linear", a * h0 * std::sqrt(theory::e2_of_z(z, c)) * theory::growth_rate(z, c)}};
}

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
    GridFile f(out, true);
    ForEach each;
#pragma omp parallel
    {
        std::vector<R> layer(n * n);
        each.run(int64_t(n), [&](int64_t i) {
            for (size_t j = 0; j < n; j++) {
                const R* const from = &acc.real(size_t(i), j, 0);
                R* const to = layer.data() + j * n;
                for (size_t l = 0; l < n; l++) to[l] = from[l] * scale;
            }
            f.write(layer.data(), n * n * sizeof(R), size_t(i) * n * n * sizeof(R));
        });
    }
    each.check();
    f.close();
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

// The velocity-gradient family: the default four, the Q-criterion and the helicity, from the nine g_ab = d v_a / d x_b:
// the run's own gradient grid 'run_grad' when the output holds one (run_gradient_grid; N^3 x 9, the same order), else
// the velocity's spectral derivatives (gradient_lines.h): those along x of the whole box first, held in memory, then an
// x-layer at a time those along y and z. A few rows of a layer at a time every field is summed in double, stored in R
// and written to its place in '<path>.partial', nothing staged.
template <class R>
void write_gradient_family(const std::string& vel_path, const std::string& run_grad, size_t n, double box,
                           const std::vector<std::string>& names, const std::map<std::string, std::string>& partial,
                           double t0) {
    enum Kind { kLinear, kQ, kHelicity };
    struct Out {
        Kind kind = kLinear;
        std::vector<std::vector<Term>> terms;
        size_t k = 1;
        GridFile file;
    };
    std::vector<Out> outs;
    bool need_v = false;
    for (const auto& nm : names) {
        const Kind kind = nm == "qcriterion" ? kQ : nm == "helicity" ? kHelicity : kLinear;
        need_v = need_v || kind == kHelicity;
        auto terms = kind == kLinear ? velgrad_terms(nm) : std::vector<std::vector<Term>>{};
        const size_t k = kind == kLinear ? terms.size() : 1;
        outs.push_back({kind, std::move(terms), k, GridFile(partial.at(nm), true)});
    }
    const bool spectral = run_grad.empty();
    if (spectral) need_v = true;
    const GridFile grad = spectral ? GridFile() : GridFile(run_grad, false);
    const GridFile vel = need_v ? GridFile(vel_path, false) : GridFile();
    const size_t layer = n * n * 3;                    // the velocity's values in an x-layer
    const GradientLines<R> lines{int64_t(n), box};
    auto said = [&](const std::string& what) {
        char t[64];
        std::snprintf(t, sizeof t, ": %.0f s", now_s() - t0);
        std::cout << "  " << what << t << std::endl;
    };
    AlignedArray<R> dx;
    if (spectral) {
        dx = AlignedArray<R>(n * layer);
        ForEach each;
#pragma omp parallel
        each.run(int64_t(n), [&](int64_t i) { vel.read(dx.data() + size_t(i) * layer, layer * sizeof(R), size_t(i) * layer * sizeof(R)); });
        each.check();
        lines.along_x(dx.data());
        said("the derivatives along x");
    }

    constexpr size_t kRows = 32;                       // of a layer at a time (a multiple of the lines of a transform)
    static_assert(kRows % size_t(GradientLines<R>::P) == 0);
    ForEach each;
#pragma omp parallel
    {
        typename GradientLines<R>::Work work(lines);
        std::vector<R> v(need_v ? layer : 0), dy(spectral ? layer : 0), dz(spectral ? kRows * n * 3 : 0),
            packed(spectral ? 0 : kRows * n * 9);
        std::vector<double> g(9 * n), sum(n);          // one row's g_ab, one after another
        std::vector<std::vector<R>> made;
        for (const auto& o : outs) made.emplace_back(kRows * n * o.k);
        each.run(int64_t(n), [&](int64_t layer_i) {
            const size_t i = size_t(layer_i);
            if (need_v) vel.read(v.data(), layer * sizeof(R), i * layer * sizeof(R));
            if (spectral) lines.along_y(v.data(), dy.data(), work);
            for (size_t j0 = 0; j0 < n; j0 += kRows) {
                const size_t rows = std::min(kRows, n - j0), row0 = (i * n + j0) * n;
                if (spectral)
                    lines.along_z(v.data(), int64_t(j0), int64_t(j0 + rows), dz.data(), work);
                else
                    grad.read(packed.data(), rows * n * 9 * sizeof(R), row0 * 9 * sizeof(R));
                for (size_t q = 0; q < rows; q++) {
                    const size_t j = j0 + q;
                    if (spectral) {
                        const R *const gx = dx.data() + i * layer + j * n * 3, *const gy = dy.data() + j * n * 3,
                                *const gz = dz.data() + q * n * 3;
                        for (size_t a = 0; a < 3; a++) {
                            double *const g0 = g.data() + a * 3 * n, *const g1 = g0 + n, *const g2 = g1 + n;
                            for (size_t l = 0; l < n; l++) {
                                g0[l] = double(gx[l * 3 + a]);
                                g1[l] = double(gy[l * 3 + a]);
                                g2[l] = double(gz[l * 3 + a]);
                            }
                        }
                    } else {
                        const R* const p = packed.data() + q * n * 9;
                        for (size_t c = 0; c < 9; c++)
                            for (size_t l = 0; l < n; l++) g[c * n + l] = double(p[l * 9 + c]);
                    }
                    const double* const s = sum.data();
                    auto G = [&](int a, int b) { return g.data() + size_t(a * 3 + b) * n; };
                    for (size_t f = 0; f < outs.size(); f++) {
                        const Out& o = outs[f];
                        R* const to = made[f].data() + q * n * o.k;
                        if (o.kind == kQ) {                 // Q = (|Omega|^2 - |S|^2) / 2 = -tr(g g) / 2
                            std::fill(sum.begin(), sum.end(), 0.0);
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    const double *const p = G(a, b), *const t = G(b, a);
                                    for (size_t l = 0; l < n; l++) sum[l] += p[l] * t[l];
                                }
                            for (size_t l = 0; l < n; l++) to[l] = R(-0.5 * s[l]);
                        } else if (o.kind == kHelicity) {   // v . curl v, curl v = (g_zy - g_yz, g_xz - g_zx, g_yx - g_xy)
                            const double *const zy = G(2, 1), *const yz = G(1, 2), *const xz = G(0, 2),
                                         *const zx = G(2, 0), *const yx = G(1, 0), *const xy = G(0, 1);
                            const R* const u = v.data() + j * n * 3;
                            for (size_t l = 0; l < n; l++)
                                to[l] = R(double(u[l * 3]) * (zy[l] - yz[l]) + double(u[l * 3 + 1]) * (xz[l] - zx[l]) +
                                          double(u[l * 3 + 2]) * (yx[l] - xy[l]));
                        } else {
                            for (size_t c = 0; c < o.k; c++) {
                                std::fill(sum.begin(), sum.end(), 0.0);
                                for (const Term& t : o.terms[c]) {
                                    const double* const p = G(t.a, t.b);
                                    const double coef = t.coef;
                                    for (size_t l = 0; l < n; l++) sum[l] += coef * p[l];
                                }
                                for (size_t l = 0; l < n; l++) to[l * o.k + c] = R(s[l]);
                            }
                        }
                    }
                }
                for (size_t f = 0; f < outs.size(); f++)
                    outs[f].file.write(made[f].data(), rows * n * outs[f].k * sizeof(R), row0 * outs[f].k * sizeof(R));
            }
        });
    }
    each.check();
    said("the fields");
    for (auto& o : outs) o.file.finish();
    said("on the disk");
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
                          const CosmoFactors& factors, const std::string& tmp, const std::vector<std::string>& names,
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
    const double C = factors.at("potential"), vlin = factors.at("velocity_linear");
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
// averages, and nothing is transformed.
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
// 'wanted': those of the default four, for a PS-DTFE run; 'extras': the optional fields wanted (extra_fields' names).
std::string write_output(const std::string& root_in, const std::string& stage_dir, bool force, const std::vector<std::string>& wanted,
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
    if (!wanted.empty()) {
        if (est != "ps") {
            skip = "standard DTFE stores the mean field itself";
        } else if (fset.face_gradient()) {
            for (const auto& nm : wanted)
                if (fset.has(nm)) run_wrote.push_back(nm);
            if (run_wrote.size() == wanted.size())
                skip = "this run stored the mean field itself (the face gradient)";
        }
    }
    const std::vector<std::string> now = skip.empty() ? wanted : std::vector<std::string>{};
    if (now.empty() && extras.empty()) return root + ": " + (skip.empty() ? "no fields asked for" : skip) + ": nothing to do";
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
                                (listed_in(now, nm) && !listed_in(run_wrote, nm));
            if (wanted && gradient_family(nm) && !listed_in(made_from_grad, nm)) {
                remade.push_back(nm);
                it = have.erase(it);
            } else {
                ++it;
            }
        }
    // nor those made with another cosmology or growth rate (a velocity_linear without its factor: from before it was recorded)
    CosmoFactors factors;
    if (need_den) factors = cosmo_factors(theory::snapshot_cosmology(root), fset.meta.redshift);
    CosmoFactors made_with = record ? mean_field_factors(*record) : CosmoFactors{};
    std::string other_cosmology;
    for (const auto& [nm, factor] : factors) {
        if (!listed_in(extras, nm) || !have.count(nm)) continue;
        const auto was = made_with.find(nm);
        if (was == made_with.end() ? nm == "velocity_linear" : std::fabs(was->second - factor) > 1e-9 * std::fabs(factor)) {
            other_cosmology += (other_cosmology.empty() ? "" : ", ") + nm;
            have.erase(nm);
        }
    }
    const MeanFieldWork work = mean_field_work(now, run_wrote, extras, have);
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

    // memory: the gradient pass holds the three derivatives along x (unless it reads the run's gradient grid) and each
    // thread's two layers, the Helmholtz split the three velocity spectra and a work spectrum, the density's extras the
    // density spectrum and a work spectrum
    const double cube = double(n) * double(n) * double(n) * item;
    const double padded = double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(item);
    const double lines = grad_names.empty() ? 0.0
                         : (run_grad.empty() ? 3.0 * cube : 0.0) + 6.0 * cube / double(n) * omp_get_max_threads();
    const double peak = std::max(lines, (!helm_names.empty() ? 4.0 : den_names.empty() ? 0.0 : 2.0) * padded) +
                        2.0 * double(kSlabBytes);
    double avail = available_memory_bytes();
    if (avail <= 0) avail = physical_memory_bytes();
    char b[256];
    if (peak > avail) {
        std::snprintf(b, sizeof b, ": needs about %.1f GB of memory and %.1f GB is available (close Lamina's "
                      "Explore, or other programs)", peak / gb::kMemory, avail / gb::kMemory);
        throw std::runtime_error(root + b);
    }
    // the stage: one output's components (mean_field_work)
    const int staged_cubes = work.staged_cubes;
    const std::string stage = stage_dir.empty() ? fs::temp_directory_path().generic_string() : stage_dir;
    const double staged = double(staged_cubes) * cube;
    if (staged > 0 && disk_free_bytes(stage) < staged + 1e9) {
        throw std::runtime_error(root + ": the stage folder " + stage + " needs " + gb::disk(staged) + " free (--stage-dir)");
    }
    const double written = double(comps) * cube;
    const std::string dir = fs::path(vel).parent_path().generic_string();
    if (disk_free_bytes(dir) < written + 1e9) {
        throw std::runtime_error(root + ": " + dir + " needs " + gb::disk(written) + " free");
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
        std::unique_ptr<Stage> tmp;
        if (staged_cubes > 0) tmp = std::make_unique<Stage>(stage);
        const std::string tmp_dir = tmp ? tmp->dir : "";
        if (!grad_names.empty())
            item == 8 ? write_gradient_family<double>(vel, run_grad, n, box, grad_names, partial, t0)
                      : write_gradient_family<float>(vel, run_grad, n, box, grad_names, partial, t0);
        if (!helm_names.empty())
            item == 8 ? write_helmholtz<double>(vel, n, box, tmp_dir, helm_names, partial, t0)
                      : write_helmholtz<float>(vel, n, box, tmp_dir, helm_names, partial, t0);
        if (!den_names.empty())
            item == 8 ? write_density_extras<double>(den, vel, n, box, factors, tmp_dir, den_names, partial, t0)
                      : write_density_extras<float>(den, vel, n, box, factors, tmp_dir, den_names, partial, t0);
        for (const auto& nm : names) put_in_place(partial[nm], paths.at(nm));
    } catch (...) {
        for (const auto& [nm, p] : partial) fs::remove(p, ec);
        if (!kept.empty())
            write_mean_field_stamp(vel, box, kept, stamp_density(kept, den), grad_file, from_gradient(kept, false), made_with);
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
    for (const auto& nm : den_names)
        if (factors.count(nm)) made_with[nm] = factors.at(nm);
    write_mean_field_stamp(vel, box, stamped, stamp_density(stamped, den), grad_file, from_gradient(stamped, true), made_with);
    double total = 0;
    std::string list;
    for (const auto& nm : names) {
        total += double(fs::file_size(paths.at(nm)));
        list += (list.empty() ? "" : ", ") + fs::path(paths.at(nm)).filename().generic_string();
    }
    std::snprintf(b, sizeof b, " (%s) in %.0f s", gb::disk(total).c_str(), now_s() - t0);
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
    if (!other_cosmology.empty()) from += (from.empty() ? "" : "; ") + ("made again for the cosmology and growth rate: " + other_cosmology);
    if (!from.empty()) notes += (notes.empty() ? "" : "; ") + from;
    return root + ": wrote " + list + b + (notes.empty() ? "" : " (" + notes + ")");
}

}  // namespace

int run_meanfield(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::string stage_dir, extra, fields;
    bool force = false, no_defaults = false;
    po::options_description opts(
        "lamina meanfield <output>... [options]\n\n"
        "The divergence, shear, vorticity and gradient of a PS-DTFE output's mean velocity, written beside its grids. With "
        "--extra also the potential, qcriterion, helicity, helmholtz, tidal, acceleration, velocity_linear, momentum and "
        "density_gradient fields, of standard DTFE too. <output> is '<folder>/<prefix>'.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("extra", po::value(&extra), "the optional fields to write too, space- or comma-separated (or all)")
        ("fields", po::value(&fields), "write only these of the default four, space- or comma-separated")
        ("no-defaults", po::bool_switch(&no_defaults), "write only the --extra fields, not the default four")
        ("stage-dir", po::value(&stage_dir), "where a field waits while it is written (default: the temporary folder)")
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
    std::vector<std::string> extras, wanted = mean_field_wanted();
    try {
        extras = extra_fields_of(extra);
        if (vm.count("fields")) {
            std::replace(fields.begin(), fields.end(), ',', ' ');
            std::istringstream in(fields);
            std::vector<std::string> names;
            for (std::string f; in >> f;) names.push_back(f);
            wanted = mean_field_wanted(names);
            for (const auto& f : names)
                if (mean_field_wanted({f}).empty()) throw std::runtime_error("unknown field '" + f + "' (divergence, shear, vorticity, gradient)");
        }
        if (no_defaults) wanted.clear();
    } catch (const std::exception& e) {
        std::cerr << "lamina meanfield: " << e.what() << std::endl;
        return 2;
    }
    fftw_threads(omp_get_max_threads());
    for (const auto& root : outputs) {
        try {
            std::cout << write_output(root, stage_dir, force, wanted, extras) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            return 1;
        }
    }
    return 0;
}

}  // namespace lamina
