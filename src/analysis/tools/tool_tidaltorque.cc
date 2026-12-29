// lamina tidal-torque: tidal-torque theory tested halo by halo, as Porciani, Dekel & Hoffman (2002, MNRAS 332, 325;
// their method 1) test it. Each halo of one output (its FoF group's dark matter particles, or its central subhalo's) is
// traced back to the initial conditions by its ParticleIDs: its Lagrangian patch. There the patch's centre of mass, its
// inertia tensor I_ab = <dq_a dq_b> and its actual angular momentum j_IC from the initial velocities (exact linear
// theory: what the Zel'dovich initial conditions give the patch). The tidal tensor T_ab = d_a d_b phi (nabla^2 phi =
// delta, the initial contrast) smoothed with a top-hat of the Lagrangian radius R_L ((4 pi / 3) rho_bar R_L^3 = M, times
// --smooth-factor) at the patch's centre gives the prediction of the second-order expansion,
//     j_TTT,a = -a^2 H f eps_abc T_cd I_db,
// against j_IC (the expansion and the smoothing: Porciani et al. find |j_TTT| / |j_IC| 0.95 on average, median 0.83)
// and both against the halo's spin at the output (the nonlinear evolution: a mean angle of about 50 degrees). The
// contrast comes from the initial velocities (delta = -div v / (a H f): the potential linear theory moves the particles
// with, which a glass's sampling noise does not touch) or from the particles' density. Per halo also the time to
// which linear growth (j proportional to a^2 dD/dt) must run to reach the final amplitude, from j_IC and from j_TTT
// (Porciani et al.: about t0 / 3), and the alignment of the inertia tensor's axes with the tidal tensor's (their paper
// II). Over --scale-scan factors of R_L the same comparisons show which smoothing predicts best. Stacked per mass bin
// (and over all) with bootstrap bands; the cosines' distributions besides. One HDF5 table (-o); plot_tidal_torque.py
// draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <fftw3.h>
#include <omp.h>

#include "../base/cli.h"
#include "../grids/figstats.h"
#include "../base/grid.h"
#include "../halos/groupcat.h"
#include "../base/h5util.h"
#include "../halos/halo_env.h"
#include "../halos/halocat.h"
#include "../base/npstats.h"
#include "../runs/run_layout.h"
#include "../base/sample_stats.h"
#include "../grids/shells.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.141592653589793;
constexpr double kLevelRatio = 1.25;             // successive smoothing radii (T interpolated linearly in ln R between)
constexpr int kMaxLevels = 48;
constexpr int64_t kBlockRows = int64_t(1) << 23; // rows a read takes at a time (8M)

// ------------------------------------------------------------------ linear growth (Lambda CDM without radiation, with
// curvature: expansion.h's growth has none, and theory.h's is of numpy's sums)
struct Linear {
    theory::Cosmo c;
    double e(double a) const {
        const double ok = 1.0 - c.omega_m - c.omega_l;
        return std::sqrt(c.omega_m / (a * a * a) + ok / (a * a) + c.omega_l);
    }
    double hubble(double a) const { return 100.0 * c.h * e(a); }   // km/s/Mpc
    // I(a) = int_0^a da' / (a' E)^3 in a' = a s^2 (a smooth integrand), Simpson on 4000 intervals
    double growth_integral(double a) const {
        const int n = 4000;
        double sum = 0;
        for (int i = 0; i <= n; i++) {
            const double s = double(i) / n;
            double v = 0;
            if (s > 0) {
                const double ap = a * s * s;
                v = 2.0 * a * s / std::pow(ap * e(ap), 3.0);
            }
            sum += v * (i == 0 || i == n ? 1.0 : (i % 2 ? 4.0 : 2.0));
        }
        return sum / (3.0 * n);
    }
    double growth(double a, double integral) const { return 2.5 * c.omega_m * e(a) * integral; }   // D -> a early on
    // f = dln D / dln a = dln E / dln a + 1 / (a^2 E^3 I)
    double rate(double a) const { return rate(a, growth_integral(a)); }
    double rate(double a, double integral) const {
        const double ok = 1.0 - c.omega_m - c.omega_l, e2 = e(a) * e(a);
        const double dlne = -(3.0 * c.omega_m / (a * a * a) + 2.0 * ok / (a * a)) / (2.0 * e2);
        return dlne + 1.0 / (a * a * std::pow(e(a), 3.0) * integral);
    }
    double age(double a) const { return theory::age_gyr(a, c); }   // Gyr
    // a^2 dD/dt = a^2 H f D (km/s/Mpc): what the linear angular momentum grows with
    double torque_growth(double a) const {
        const double integral = growth_integral(a);
        return a * a * hubble(a) * rate(a, integral) * growth(a, integral);
    }
};

// The scale factor where a growing table g (on ln a) reaches 'target' (linear in ln a between nodes); NaN outside.
double invert_table(const std::vector<double>& lna, const std::vector<double>& g, double target) {
    if (!std::isfinite(target) || g.empty() || target < g.front() || target > g.back()) return kNan;
    const size_t k = size_t(std::upper_bound(g.begin(), g.end(), target) - g.begin());
    if (k == 0) return std::exp(lna.front());
    if (k >= g.size()) return std::exp(lna.back());
    const double t = (target - g[k - 1]) / (g[k] - g[k - 1]);
    return std::exp(lna[k - 1] + t * (lna[k] - lna[k - 1]));
}

// the largest n <= x whose only prime factors are 2, 3, 5 and 7 (FFTW's fast sizes)
int64_t smooth_size_below(int64_t x) {
    for (int64_t n = std::max<int64_t>(x, 1); n > 1; n--) {
        int64_t m = n;
        for (int64_t p : {2, 3, 5, 7})
            while (m % p == 0) m /= p;
        if (m == 1) return n;
    }
    return 1;
}

// (its last bits are not theory::tophat_w's, whose tables have a power for x^3 and no series)
double tophat(double x) {
    if (x < 1e-3) return 1.0 - x * x / 10.0;
    return 3.0 * (std::sin(x) - x * std::cos(x)) / (x * x * x);
}

// The tensor k_a k_b / k^2 W(k R) F (00, 01, 02, 11, 12, 22; W the top-hat's transform) of an n^3 grid's spectrum F at
// the given cells, 6 float32 a cell: the inverse transform along the first axis of F W / k^2 times 1, k_0 and k_0^2, for
// the planes that hold a cell, then these planes' transforms one by one (each in a thread's cache). Six whole
// transforms give the same, in twice the time and more.
std::vector<float> smoothed_tidal_at(const SpectrumD& s, int64_t n, double R, const std::vector<Cell>& cells) {
    const int64_t h = n / 2 + 1;
    const double* F = s.modes();
    const std::vector<double>&k0 = s.wave_numbers_of(0), &k1 = s.wave_numbers_of(1), &k2 = s.wave_numbers_of(2);
    std::vector<std::vector<size_t>> in(static_cast<size_t>(n));
    for (size_t c = 0; c < cells.size(); c++) in[size_t(cells[c][0])].push_back(c);
    std::vector<int64_t> planes;
    for (int64_t i = 0; i < n; i++)
        if (!in[size_t(i)].empty()) planes.push_back(i);
    const int64_t np = int64_t(planes.size());
    std::unique_ptr<double[]> A[3];
    for (auto& a : A) a.reset(new double[size_t(2 * np * n * h)]);
    std::vector<float> out(6 * cells.size());
    const double scale = 1.0 / double(n * n * n);
    struct Free {
        void operator()(double* p) const { fftw_free(p); }
    };
    auto plane_buffer = [&] { return std::unique_ptr<double, Free>(fftw_alloc_real(size_t(2 * n * h))); };
    fftw_plan along = nullptr, flat = nullptr;
    plan_one_threaded([&] {
        const auto b = plane_buffer();
        fftw_complex* c = reinterpret_cast<fftw_complex*>(b.get());
        const int len = int(n);
        along = fftw_plan_many_dft(1, &len, int(h), c, nullptr, int(h), 1, c, nullptr, int(h), 1, FFTW_BACKWARD, FFTW_ESTIMATE);
        flat = fftw_plan_dft_c2r_2d(len, len, c, b.get(), FFTW_ESTIMATE);
    });
    if (!along || !flat) throw std::runtime_error("FFTW could not plan the planes' transforms");
#pragma omp parallel
    {
        const auto buf = plane_buffer();
        double* b = buf.get();
        std::vector<double> w(size_t(h * h));
#pragma omp for schedule(dynamic, 1)
        for (int64_t half = 0; half < h; half++) {        // k_1 and -k_1 have the same filter, and so have k_0 and -k_0
            for (int64_t i = 0; i < h; i++)
                for (int64_t l = 0; l < h; l++) {
                    const double x = k0[size_t(i)], y = k1[size_t(half)], z = k2[size_t(l)], q = x * x + y * y + z * z;
                    w[size_t(i * h + l)] = q > 0 ? tophat(std::sqrt(q) * R) / q : 0.0;
                }
            for (const int64_t j : {half, n - half}) {
                if (j == n || (j != half && j < h)) continue;       // (0 and n / 2 are their own opposites)
                for (int c = 0; c < 3; c++) {
                    for (int64_t i = 0; i < n; i++) {
                        const double x = k0[size_t(i)], kc = c == 0 ? 1.0 : c == 1 ? x : x * x;
                        const double *f = F + 2 * ((i * n + j) * h), *wi = &w[size_t((i < h ? i : n - i) * h)];
                        double* to = b + 2 * i * h;
                        for (int64_t l = 0; l < h; l++) {
                            const double v = wi[l] * kc;
                            to[2 * l] = f[2 * l] * v;
                            to[2 * l + 1] = f[2 * l + 1] * v;
                        }
                    }
                    fftw_execute_dft(along, reinterpret_cast<fftw_complex*>(b), reinterpret_cast<fftw_complex*>(b));
                    for (int64_t p = 0; p < np; p++)
                        std::copy_n(b + 2 * planes[size_t(p)] * h, 2 * h, &A[c][size_t(2 * (p * n + j) * h)]);
                }
            }
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t p = 0; p < np; p++)
            for (int c = 0; c < 6; c++) {
                const double* a = &A[c == 0 ? 2 : c < 3 ? 1 : 0][size_t(2 * p * n * h)];
                for (int64_t j = 0; j < n; j++)
                    for (int64_t l = 0; l < h; l++) {
                        const double y = k1[size_t(j)], z = k2[size_t(l)];
                        const double v = c == 0 ? 1.0 : c == 1 ? y : c == 2 ? z : c == 3 ? y * y : c == 4 ? y * z : z * z;
                        const int64_t m = 2 * (j * h + l);
                        b[m] = a[m] * v;
                        b[m + 1] = a[m + 1] * v;
                    }
                fftw_execute_dft_c2r(flat, reinterpret_cast<fftw_complex*>(b), b);
                for (const size_t q : in[size_t(planes[size_t(p)])])
                    out[6 * q + size_t(c)] = float(b[cells[q][1] * 2 * h + cells[q][2]] * scale);
            }
    }
    fftw_destroy_plan(along);
    fftw_destroy_plan(flat);
    return out;
}

// A grid for sample_periodic that takes down the cells it reads, or gives them one component of
// the values found since.
struct AskedCells {
    int dim = 3;
    int64_t n = 0;
    std::vector<Cell>* asked = nullptr;
    const float* values = nullptr;           // 6 a cell
    int64_t extent(int) const { return n; }
    double operator()(int64_t x, int64_t y, int64_t z) const {
        if (!asked) return double(values[6 * read++]);
        asked->push_back({x, y, z});
        return 0.0;
    }
    mutable size_t read = 0;
};

double norm3(const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double cos3(const double* v, const double* w) {
    const double a = norm3(v), b = norm3(w);
    if (!(a > 0) || !(b > 0)) return kNan;
    return std::clamp((v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) / (a * b), -1.0, 1.0);
}

// j_a = -k eps_abc (T I)_cb with T and I symmetric (00, 01, 02, 11, 12, 22)
void ttt_spin(const double* t6, const double* i6, double k, double* j) {
    const double T[3][3] = {{t6[0], t6[1], t6[2]}, {t6[1], t6[3], t6[4]}, {t6[2], t6[4], t6[5]}};
    const double I[3][3] = {{i6[0], i6[1], i6[2]}, {i6[1], i6[3], i6[4]}, {i6[2], i6[4], i6[5]}};
    double M[3][3];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) M[a][b] = T[a][0] * I[0][b] + T[a][1] * I[1][b] + T[a][2] * I[2][b];
    // -eps_abc M_cb: a = 0 -> -(M_21 - M_12)
    j[0] = k * (M[1][2] - M[2][1]);
    j[1] = k * (M[2][0] - M[0][2]);
    j[2] = k * (M[0][1] - M[1][0]);
}

// The specific angular momentum of a particle set about its centre of mass: a * sum (x - x_cm) x (v - v_cm) / n with x
// comoving Mpc (unwrapped about the first particle) and v = u sqrt(a) (u as the snapshot stores it); also the centre
// (wrapped into the box), the second moments <dx_a dx_b> (00, 01, 02, 11, 12, 22) and the largest |dx| component.
struct PatchMoments {
    double centre[3] = {kNan, kNan, kNan}, j[3] = {kNan, kNan, kNan}, inertia[6] = {kNan, kNan, kNan, kNan, kNan, kNan};
    double rms = kNan, extent = kNan;
};
template <class P, class V>
PatchMoments patch_moments(const P* x, const V* u, int64_t n, double to_mpc, double box, double a) {
    PatchMoments m;
    if (n < 1) return m;
    const double ref[3] = {double(x[0]) * to_mpc, double(x[1]) * to_mpc, double(x[2]) * to_mpc};
    double s[3] = {0, 0, 0}, su[3] = {0, 0, 0};
    for (int64_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++) {
            s[c] += min_image(double(x[3 * i + c]) * to_mpc - ref[c], box);
            su[c] += double(u[3 * i + c]);
        }
    double mean[3], umean[3];
    for (int c = 0; c < 3; c++) {
        mean[c] = s[c] / double(n);
        umean[c] = su[c] / double(n);
        double w = std::fmod(ref[c] + mean[c], box);
        if (w < 0) w += box;
        m.centre[c] = w;
    }
    double jj[3] = {0, 0, 0}, q[6] = {0, 0, 0, 0, 0, 0}, ext = 0;
    for (int64_t i = 0; i < n; i++) {
        double d[3], v[3];
        for (int c = 0; c < 3; c++) {
            d[c] = min_image(double(x[3 * i + c]) * to_mpc - ref[c], box) - mean[c];
            v[c] = double(u[3 * i + c]) - umean[c];
            ext = std::max(ext, std::fabs(d[c]));
        }
        jj[0] += d[1] * v[2] - d[2] * v[1];
        jj[1] += d[2] * v[0] - d[0] * v[2];
        jj[2] += d[0] * v[1] - d[1] * v[0];
        q[0] += d[0] * d[0];
        q[1] += d[0] * d[1];
        q[2] += d[0] * d[2];
        q[3] += d[1] * d[1];
        q[4] += d[1] * d[2];
        q[5] += d[2] * d[2];
    }
    const double vfac = a * std::sqrt(a) / double(n);
    for (int c = 0; c < 3; c++) m.j[c] = jj[c] * vfac;
    for (int c = 0; c < 6; c++) m.inertia[c] = q[c] / double(n);
    m.rms = std::sqrt((q[0] + q[3] + q[5]) / double(n));
    m.extent = ext;
    return m;
}

// the mean angle in degrees of the finite cosines
double mean_angle(const std::vector<double>& cs, const std::vector<size_t>& idx) {
    double s = 0;
    int64_t n = 0;
    for (size_t i : idx)
        if (std::isfinite(cs[i])) {
            s += std::acos(cs[i]) * 180.0 / kPi;
            n++;
        }
    return n ? s / double(n) : kNan;
}

// The statistics of one set of halos (repeats allowed, as a bootstrap draws them).
constexpr int kStats = 9;
const char* const kStatNames[kStats] = {"cos_ttt_ic", "ratio_ttt_ic", "cos_ttt_final", "cos_ic_final",
                                        "angle_ttt_ic", "angle_ttt_final", "angle_ic_final", "t_lin_ic", "t_lin_ttt"};
struct HaloValues {
    const std::vector<double>*cos_ti, *ratio_ti, *cos_tf, *cos_if, *t_ic, *t_ttt;
};
std::array<double, kStats> stats_of(const HaloValues& h, const std::vector<size_t>& idx) {
    return {finite_median(*h.cos_ti, idx), finite_median(*h.ratio_ti, idx), finite_median(*h.cos_tf, idx),
            finite_median(*h.cos_if, idx), mean_angle(*h.cos_ti, idx),   mean_angle(*h.cos_tf, idx),
            mean_angle(*h.cos_if, idx),    finite_median(*h.t_ic, idx),  finite_median(*h.t_ttt, idx)};
}

// ParticleID -> slot (the particle's place among the halos' members): a dense table over the IDs' range when it is
// not much wider than the members, else a sorted list.
class IdLookup {
public:
    explicit IdLookup(const std::vector<uint64_t>& ids) {
        if (ids.empty()) return;
        const auto mm = std::minmax_element(ids.begin(), ids.end());
        lo_ = *mm.first;
        const uint64_t range = *mm.second - lo_ + 1;
        const uint64_t cap = std::max<uint64_t>(uint64_t(4) * ids.size(), uint64_t(1) << 26);
        if (range <= cap && ids.size() < (uint64_t(1) << 31)) {
            dense_.assign(size_t(range), -1);
            for (size_t s = 0; s < ids.size(); s++) {
                int32_t& t = dense_[size_t(ids[s] - lo_)];
                if (t >= 0) throw std::runtime_error("ParticleID " + std::to_string(ids[s]) + " is in two halos (or twice in one)");
                t = int32_t(s);
            }
        } else {
            sorted_.resize(ids.size());
            for (size_t s = 0; s < ids.size(); s++) sorted_[s] = {ids[s], int64_t(s)};
            std::sort(sorted_.begin(), sorted_.end());
            for (size_t s = 1; s < sorted_.size(); s++)
                if (sorted_[s].first == sorted_[s - 1].first)
                    throw std::runtime_error("ParticleID " + std::to_string(sorted_[s].first) + " is in two halos (or twice in one)");
        }
    }
    int64_t operator()(uint64_t id) const {
        if (!dense_.empty()) {
            if (id < lo_ || id - lo_ >= dense_.size()) return -1;
            return dense_[size_t(id - lo_)];
        }
        const auto it = std::lower_bound(sorted_.begin(), sorted_.end(), std::make_pair(id, std::numeric_limits<int64_t>::min()));
        return it != sorted_.end() && it->first == id ? it->second : -1;
    }
    std::string kind() const { return dense_.empty() ? "sorted" : "dense"; }

private:
    uint64_t lo_ = 0;
    std::vector<int32_t> dense_;
    std::vector<std::pair<uint64_t, int64_t>> sorted_;
};

// what a person asks for
struct Options {
    std::string path, out, ics, members = "groups", mass, tidal_from = "velocity", estimator;
    double smooth_factor = 1.0;
    int64_t min_particles = 300, grid = 0;
    int n_boot = 200, min_count = 10, threads = 0, cos_bins = 20;
    uint64_t seed = 0;
    std::vector<double> mass_edges, scan{0.5, 0.71, 1.0, 1.41, 2.0};
    bool by_velocity() const { return tidal_from == "velocity"; }
    // the smoothing radii in Lagrangian radii: the main one, then the scan's
    std::vector<double> factors() const {
        std::vector<double> f{smooth_factor};
        f.insert(f.end(), scan.begin(), scan.end());
        return f;
    }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina tidal-torque <output> -o <table.h5> [options]\n\n"
        "Tidal-torque theory halo by halo (Porciani, Dekel & Hoffman 2002): each halo traced back to the initial conditions, "
        "the spin predicted there against its spin there and at the output, stacked per mass bin. <output> is a grid set's "
        "root ('<folder>/<prefix>'), its density file or a snapshot folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", with_default(o.out), "the table to write (HDF5)")
        ("ics", with_default(o.ics), "the initial conditions (default: the simulation's combined_ics.hdf5, else its ics.hdf5)")
        ("halos", choice_of(o.members, {"groups", "centrals"}), "groups (default: all particles of each FoF group) or centrals "
                                                                "(the bound ones)")
        ("mass", choice_of(o.mass, {"fof", "m200c", "m200m", "subhalo"}),
         "the mass bins': fof (default for groups), m200c, m200m or subhalo (default for centrals)")
        ("min-particles", with_default(o.min_particles), "the least particles a halo has (default 300)")
        ("mass-edges", with_default(o.mass_edges), "lower edges of the mass bins in Msun, the last open (default: 1, 10, 100 x "
                                                   "--min-particles)")
        ("tidal-from", choice_of(o.tidal_from, {"velocity", "density"}),
         "the initial density from velocity (default: -div v) or density (the particles)")
        ("grid", with_default(o.grid), "cells per side of the initial fields (default 0: by the particles, at most 512)")
        ("smooth-factor", with_default(o.smooth_factor), "the top-hat's radius in Lagrangian radii (default 1, as Porciani et "
                                                         "al.)")
        ("scale-scan", with_default(o.scan), "the same at these factors of R_L (default 0.5 0.71 1 1.41 2)")
        ("cos-bins", with_default(o.cos_bins), "bins of the cosine distributions over -1..1 (default 20)")
        ("n-boot", with_default(o.n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", with_default(o.seed), "the bootstrap's random seed (default 0)")
        ("min-count", with_default(o.min_count), "halos a mass bin needs for its statistics (default 10)")
        ("threads", with_default(o.threads), "threads (default: all cores)");
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina tidal-torque --help')";
    if (o.members == "groups" && o.mass == "subhalo") return "--mass subhalo goes with --halos centrals";
    if (o.min_particles < 10) return "--min-particles must be at least 10";
    if (o.grid != 0 && (o.grid < 8 || o.grid > 4096)) return "--grid must be 0 (auto) or 8 to 4096";
    if (!(o.smooth_factor > 0)) return "--smooth-factor must be positive";
    for (double f : o.scan)
        if (!(f > 0)) return "--scale-scan takes positive factors";
    if (o.cos_bins < 2 || o.n_boot < 1 || o.min_count < 1) return "--cos-bins must be at least 2, --n-boot and --min-count at least 1";
    if (!o.mass_edges.empty() && (!increasing(o.mass_edges, 1) || !(o.mass_edges[0] > 0)))
        return "--mass-edges takes increasing positive masses in Msun";
    return "";
}

// the snapshot and the simulation's initial conditions
struct Place {
    fs::path snapdir, sim_root;
    std::string snap_s, ic_file;
    int64_t snap = -1;
};

Place place_of(const Options& o) {
    Place pl;
    fs::path p = fs::absolute(fs::path(o.path)).lexically_normal();
    std::error_code ec;
    pl.snapdir = fs::is_directory(p, ec) ? p : p.parent_path();
    const std::string dn = pl.snapdir.filename().generic_string();
    if (dn.rfind("snapdir_", 0) != 0 || dn.size() <= 8 ||
        !std::all_of(dn.begin() + 8, dn.end(), [](char c) { return c >= '0' && c <= '9'; }))
        throw Refused(o.path + ": not in a snapdir_NNN folder of a simulation");
    pl.snap_s = dn.substr(8);
    pl.snap = std::stoll(pl.snap_s);
    pl.sim_root = pl.snapdir.parent_path();
    pl.ic_file = o.ics.empty() ? runs::ics_file(pl.sim_root.generic_string()) : o.ics;
    if (pl.ic_file.empty() || !fs::is_regular_file(pl.ic_file, ec))
        throw Refused("no initial conditions " + (o.ics.empty() ? "in " + pl.sim_root.generic_string() +
                      " (combined_ics.hdf5: download_snapshots.sh -i, then lamina merge --ics; or give --ics)" : o.ics));
    return pl;
}

// the halos with enough particles, and where these lie in the snapshot
struct Halos {
    HaloSet hs;
    double redshift = 0;
    int64_t no_central = 0;                                  // groups with enough particles but no subhalo
    std::vector<size_t> kept;                                // rows of hs
    std::vector<std::pair<int64_t, int64_t>> range;          // first particle and number
    std::vector<int64_t> base;                               // a halo's first slot among all members (one more at the end)
    std::vector<double> mass_edges;
    size_t size() const { return kept.size(); }
    int64_t members() const { return base.back(); }
    double a() const { return 1.0 / (1.0 + redshift); }
};

Halos read_catalogue(const Options& o, const Place& pl) {
    Halos h;
    HaloSet& hs = h.hs;
    HaloRequest hr;
    hr.source = "catalogue";
    hr.kind = o.members;
    hr.mass = o.mass;
    hr.want_subfind = true;
    try {
        hs = read_halos(pl.sim_root, pl.snap, hr);
    } catch (const std::exception& e) {
        throw Refused("snapshot " + pl.snap_s + ": " + e.what());
    }
    h.redshift = groupcat_header(pl.sim_root, pl.snap).redshift;
    std::vector<size_t> cand;
    for (size_t i = 0; i < hs.size(); i++) {
        if (hs.n_particles[i] < o.min_particles) continue;
        if (hs.subfind[i] < 0) {
            h.no_central++;
            continue;
        }
        cand.push_back(i);
    }
    if (cand.empty()) throw Refused("snapshot " + pl.snap_s + ": no halo with " + std::to_string(o.min_particles) + " particles");
    std::vector<int64_t> subs(cand.size());
    for (size_t q = 0; q < cand.size(); q++) subs[q] = hs.subfind[cand[q]];
    std::vector<std::pair<int64_t, int64_t>> group_ranges;
    const std::vector<std::pair<int64_t, int64_t>> sub_ranges = subhalo_particle_ranges(pl.sim_root, pl.snap, subs, &group_ranges);
    for (size_t q = 0; q < cand.size(); q++) {
        const auto r = o.members == "groups" ? group_ranges[q] : sub_ranges[q];
        if (r.second < o.min_particles) continue;
        h.kept.push_back(cand[q]);
        h.range.push_back(r);
    }
    h.mass_edges = mass_edges_of(hs, o.mass_edges, o.min_particles);
    h.base.assign(h.size() + 1, 0);
    for (size_t q = 0; q < h.size(); q++) h.base[q + 1] = h.base[q] + h.range[q].second;
    return h;
}

// The halos' spins at the output, and the members' IDs in slot order: halos read in offset order, consecutive ones in
// one read.
std::vector<PatchMoments> final_spins(const Place& pl, const Halos& h, std::vector<uint64_t>& ids) {
    const size_t nh = h.size();
    const auto& range = h.range;
    std::vector<size_t> order(nh);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return range[x].first < range[y].first; });
    ids.resize(size_t(h.members()));
    std::vector<PatchMoments> fin(nh);
    SnapshotParticles sp(pl.snapdir, pl.snap);
    const double to_mpc = 1.0 / (h.hs.hubble * 1000.0);     // coordinates() gives ckpc/h
    size_t at = 0;
    while (at < nh) {
        size_t end = at + 1;
        const int64_t lo = range[order[at]].first;
        int64_t hi = lo + range[order[at]].second;
        while (end < nh && range[order[end]].first + range[order[end]].second - lo <= kBlockRows) {
            hi = std::max(hi, range[order[end]].first + range[order[end]].second);
            end++;
        }
        const std::vector<double> x = sp.coordinates(lo, hi - lo, std::numeric_limits<int64_t>::max());
        const std::vector<float> u = sp.velocities(lo, hi - lo);
        const std::vector<uint64_t> id = sp.ids(lo, hi - lo);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = at; k < end; k++) {
            const size_t q = order[k];
            const int64_t o = range[q].first - lo, n = range[q].second;
            fin[q] = patch_moments(&x[size_t(3 * o)], &u[size_t(3 * o)], n, to_mpc, h.hs.box_mpc, h.a());
            std::copy(id.begin() + o, id.begin() + o + n, ids.begin() + h.base[q]);
        }
        at = end;
    }
    return fin;
}

// the initial conditions' file
struct InitialFile {
    h5::Id file, pos, vel, id;
    std::string path;
    int64_t n = 0;               // particles
    double a = kNan;             // scale factor
    double to_mpc = 0;
};

InitialFile open_initial(const std::string& path, const Halos& h) {
    InitialFile ic;
    ic.path = path;
    ic.file = h5::open_file(path);
    const h5::Id ich = h5::open_group(ic.file, "Header");
    const double ic_h = h5::snapshot_value(ic.file, "HubbleParam").value_or(h.hs.hubble);
    const bool hfree = h5::has_attr(ich, "HFreeUnits");
    ic.to_mpc = (hfree ? 1.0 : 1.0 / ic_h) / 1000.0;
    const double ic_box = h5::attr_doubles(ich, "BoxSize").at(0) * ic.to_mpc;
    if (std::fabs(ic_box - h.hs.box_mpc) > 1e-4 * h.hs.box_mpc)
        throw Refused("the initial conditions' box (" + fmt_g(ic_box) + " Mpc) is not the halos' (" + fmt_g(h.hs.box_mpc) + " Mpc)");
    if (h5::has_attr(ich, "Time")) ic.a = h5::attr_doubles(ich, "Time").at(0);
    if (!(ic.a > 0 && ic.a < 1))
        ic.a = h5::has_attr(ich, "Redshift") ? 1.0 / (1.0 + h5::attr_doubles(ich, "Redshift").at(0)) : kNan;
    if (!(ic.a > 0 && ic.a < h.a())) throw Refused(path + ": no initial time before the output's (Header Time / Redshift)");
    ic.pos = h5::open_dataset(ic.file, "PartType1/Coordinates");
    ic.vel = h5::open_dataset(ic.file, "PartType1/Velocities");
    ic.id = h5::open_dataset(ic.file, "PartType1/ParticleIDs");
    ic.n = int64_t(h5::shape_of(ic.id).rows());
    if (int64_t(h5::shape_of(ic.pos).rows()) != ic.n || int64_t(h5::shape_of(ic.vel).rows()) != ic.n)
        throw std::runtime_error(path + ": PartType1's Coordinates, Velocities and ParticleIDs differ in length");
    return ic;
}

// some rows of the initial conditions
struct InitialRows {
    std::vector<uint64_t> id;
    std::vector<double> x;
    std::vector<float> u;
    int64_t size() const { return int64_t(id.size()); }
};

InitialRows read_rows_at(const InitialFile& ic, int64_t lo) {
    InitialRows r;
    const int64_t n = std::min(kBlockRows, ic.n - lo);
    r.id.resize(size_t(n));
    r.x.resize(size_t(3 * n));
    r.u.resize(size_t(3 * n));
    h5::read_rows(ic.id, hsize_t(lo), hsize_t(n), H5T_NATIVE_UINT64, r.id.data());
    h5::read_rows(ic.pos, hsize_t(lo), hsize_t(n), H5T_NATIVE_DOUBLE, r.x.data());
    h5::read_rows(ic.vel, hsize_t(lo), hsize_t(n), H5T_NATIVE_FLOAT, r.u.data());
    return r;
}

// The initial mass (and momentum) on a grid, and the halos' members there: positions in Mpc and the velocities as
// stored, by slot.
struct Initial {
    int64_t ng = 0;
    double cell = 0;                               // Mpc
    std::vector<float> mass;
    std::vector<std::vector<float>> momentum;      // three components, where the contrast is of the velocities
    std::vector<float> x, u;
    std::vector<uint8_t> matched;                  // slots found
    int64_t duplicates = 0;
};

// The rows' cells and weights for the cloud in cell (c0, w), and the halos' members among them.
void take_rows(const InitialRows& rows, double to_mpc, double box, const IdLookup& lookup, Initial& in, std::vector<int32_t>& c0,
               std::vector<float>& w) {
    const int64_t n = rows.size(), ng = in.ng;
    const double cell = in.cell;
    const std::vector<uint64_t>& id = rows.id;
    const std::vector<double>& x = rows.x;
    const std::vector<float>& u = rows.u;
    int64_t dup = 0;
    c0.resize(size_t(3 * n));
    w.resize(size_t(3 * n));
#pragma omp parallel for schedule(static) reduction(+ : dup)
    for (int64_t i = 0; i < n; i++) {
        double f[3];
        for (int a = 0; a < 3; a++) {
            double v = std::fmod(x[size_t(3 * i + a)] * to_mpc, box);
            if (v < 0) v += box;
            if (v >= box) v = 0;
            f[a] = v;
            const double g = v / cell - 0.5;          // cell centres at (i + 1/2) cells
            const double fl = std::floor(g);
            c0[size_t(3 * i + a)] = int32_t(((int64_t(fl) % ng) + ng) % ng);
            w[size_t(3 * i + a)] = float(g - fl);
        }
        const int64_t s = lookup(id[size_t(i)]);
        if (s >= 0) {
            if (in.matched[size_t(s)]) {
                dup++;
                continue;
            }
            in.matched[size_t(s)] = 1;
            for (int a = 0; a < 3; a++) {
                in.x[size_t(3 * s + a)] = float(f[a]);
                in.u[size_t(3 * s + a)] = u[size_t(3 * i + a)];
            }
        }
    }
    in.duplicates += dup;
}

// Cloud in cell, each thread the cells of its own slabs in particle order: the same sums at any thread count.
void deposit_rows(const std::vector<int32_t>& c0, const std::vector<float>& w, const std::vector<float>& u, int nt, Initial& in) {
    const int64_t n = int64_t(c0.size()) / 3, ng = in.ng;
    const bool by_velocity = !in.momentum.empty();
    std::vector<float>& gm = in.mass;
    std::vector<std::vector<float>>& gp = in.momentum;
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), nth = omp_get_num_threads();
        const int64_t s0 = ng * t / nth, s1 = ng * (t + 1) / nth;
        for (int64_t i = 0; i < n; i++) {
            const int64_t ix = c0[size_t(3 * i)];
            const int64_t ix1 = (ix + 1) % ng;
            const bool own0 = ix >= s0 && ix < s1, own1 = ix1 >= s0 && ix1 < s1;
            if (!own0 && !own1) continue;
            const int64_t iy = c0[size_t(3 * i + 1)], iz = c0[size_t(3 * i + 2)];
            const float wx = w[size_t(3 * i)], wy = w[size_t(3 * i + 1)], wz = w[size_t(3 * i + 2)];
            float vel[3] = {0, 0, 0};
            if (by_velocity)
                for (int a = 0; a < 3; a++) vel[a] = u[size_t(3 * i + a)];
            for (int bx = 0; bx < 2; bx++) {
                if (!(bx ? own1 : own0)) continue;
                const int64_t cx = bx ? ix1 : ix;
                const float fx = bx ? wx : 1.0f - wx;
                for (int by = 0; by < 2; by++) {
                    const int64_t cy = by ? (iy + 1) % ng : iy;
                    const float fy = by ? wy : 1.0f - wy;
                    for (int bz = 0; bz < 2; bz++) {
                        const int64_t cz = bz ? (iz + 1) % ng : iz;
                        const float wgt = fx * fy * (bz ? wz : 1.0f - wz);
                        const size_t c = size_t((cx * ng + cy) * ng + cz);
                        gm[c] += wgt;
                        if (by_velocity)
                            for (int a = 0; a < 3; a++) gp[size_t(a)][c] += wgt * vel[a];
                    }
                }
            }
        }
    }
}

Initial read_initial(const InitialFile& ic, bool by_velocity, int64_t ng, double box, int64_t members, const IdLookup& lookup) {
    Initial in;
    in.ng = ng;
    in.cell = box / double(ng);
    const size_t ncell = size_t(ng * ng * ng);
    in.mass.assign(ncell, 0.0f);
    in.momentum.assign(by_velocity ? 3 : 0, std::vector<float>(ncell, 0.0f));
    in.x.resize(size_t(3 * members));
    in.u.resize(size_t(3 * members));
    in.matched.assign(size_t(members), 0);
    const int nt = omp_get_max_threads();
    auto read = [&, nt](int64_t lo) {
        omp_set_num_threads(nt);          // (a thread of its own takes every core else)
        return read_rows_at(ic, lo);
    };
    // the next rows are read while these are worked on
    std::future<InitialRows> next = std::async(std::launch::async, read, int64_t(0));
    std::vector<int32_t> c0;
    std::vector<float> w;
    for (int64_t lo = 0; lo < ic.n; lo += kBlockRows) {
        const InitialRows rows = next.get();
        if (lo + kBlockRows < ic.n) next = std::async(std::launch::async, read, lo + kBlockRows);
        take_rows(rows, ic.to_mpc, box, lookup, in, c0, w);
        deposit_rows(c0, w, rows.u, nt, in);
    }
    return in;
}

// the halos' Lagrangian patches
struct Patches {
    std::vector<PatchMoments> at;
    std::vector<double> r_lag;                     // Mpc
    std::vector<int64_t> missing;                  // members not in the initial conditions
    std::vector<uint8_t> usable;                   // complete, and no wider than the box takes
    int64_t n_missing = 0, n_incomplete = 0, n_wide = 0;
};

// the members not found; a file of another simulation is refused
void count_missing(const Halos& h, const std::vector<uint8_t>& matched, const std::string& ic_file, Patches& pa) {
    const size_t nh = h.size();
    pa.missing.assign(nh, 0);
    int64_t n_missing = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : n_missing)
    for (size_t q = 0; q < nh; q++) {
        int64_t none = 0;
        for (int64_t s = h.base[q]; s < h.base[q + 1]; s++) none += !matched[size_t(s)];
        pa.missing[q] = none;
        n_missing += none;
    }
    if (n_missing * 2 > h.members())
        throw Refused(std::to_string(n_missing) + " of the halos' " + std::to_string(h.members()) + " particles are not in " + ic_file +
                      ": its ParticleIDs are not the snapshot's (another simulation?)");
    pa.n_missing = n_missing;
}

void measure_patches(const Halos& h, const Initial& in, int64_t n_ic, double a_ic, Patches& pa) {
    const size_t nh = h.size();
    const double box = h.hs.box_mpc;
    pa.at.resize(nh);
    pa.r_lag.resize(nh);
    pa.usable.assign(nh, 0);
    int64_t n_incomplete = 0, n_wide = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : n_incomplete, n_wide)
    for (size_t q = 0; q < nh; q++) {
        const int64_t n = h.range[q].second;
        pa.r_lag[q] = box * std::cbrt(3.0 * double(n) / (4.0 * kPi * double(n_ic)));
        if (pa.missing[q]) {
            n_incomplete++;
            continue;
        }
        pa.at[q] = patch_moments(&in.x[size_t(3 * h.base[q])], &in.u[size_t(3 * h.base[q])], n, 1.0, box, a_ic);
        if (pa.at[q].extent > 0.45 * box) {
            n_wide++;
            continue;
        }
        pa.usable[q] = 1;
    }
    pa.n_incomplete = n_incomplete;
    pa.n_wide = n_wide;
}

// The initial density contrast: of the particles, or -div v / (a H f) (scale = -1 / (a H f)) of their velocities. The
// deposits are given back.
Grid<float> initial_contrast(Initial& in, int64_t n_ic, double a_ic, double scale) {
    const int64_t ng = in.ng;
    const size_t ncell = in.mass.size();
    std::vector<float>& gm = in.mass;
    std::vector<std::vector<float>>& gp = in.momentum;
    Grid<float> delta(3, ng, ng, ng);
    if (!gp.empty()) {
        const float vf = float(std::sqrt(a_ic));
        std::vector<float> theta(ncell, 0.0f);
        for (int a = 0; a < 3; a++) {
            Grid<float> va(3, ng, ng, ng);
#pragma omp parallel for schedule(static)
            for (size_t c = 0; c < ncell; c++) va.v[c] = gm[c] > 0 ? gp[size_t(a)][c] / gm[c] * vf : 0.0f;
            std::vector<float>().swap(gp[size_t(a)]);
            SpectrumD s(va, in.cell);
            va.release();
            const Grid<float> d = s.first_derivative(a);
#pragma omp parallel for schedule(static)
            for (size_t c = 0; c < ncell; c++) theta[c] += d.v[c];
        }
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < ncell; c++) delta.v[c] = float(double(theta[c]) * scale);
    } else {
        const double mean = double(n_ic) / double(ncell);
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < ncell; c++) delta.v[c] = float(double(gm[c]) / mean - 1.0);
    }
    std::vector<float>().swap(gm);
    return delta;
}

// The radii the tensor is smoothed at, evenly in ln R, and per (halo, factor) the one below and the weight of the one
// above (linear in ln R).
struct Levels {
    std::vector<double> r;                         // Mpc
    double ratio = kLevelRatio;
    std::vector<int32_t> below;                    // -1: a halo without a usable patch
    std::vector<double> above;
};

Levels levels_of(const Patches& pa, const std::vector<double>& factors) {
    const size_t nh = pa.at.size(), nf = factors.size();
    Levels lv;
    double rmin = std::numeric_limits<double>::infinity(), rmax = 0;
    for (size_t q = 0; q < nh; q++)
        if (pa.usable[q])
            for (double f : factors) {
                rmin = std::min(rmin, f * pa.r_lag[q]);
                rmax = std::max(rmax, f * pa.r_lag[q]);
            }
    if (rmax > 0) {
        int nl = 1 + int(std::ceil(std::log(rmax / rmin) / std::log(lv.ratio) - 1e-12));
        if (nl > kMaxLevels) {
            nl = kMaxLevels;
            lv.ratio = std::pow(rmax / rmin, 1.0 / double(nl - 1));
        }
        for (int j = 0; j < nl; j++) lv.r.push_back(rmin * std::pow(lv.ratio, double(j)));
        if (nl == 1) lv.r.push_back(rmin * lv.ratio);
    }
    lv.below.assign(nh * nf, -1);
    lv.above.assign(nh * nf, 0.0);
    for (size_t q = 0; q < nh; q++)
        if (pa.usable[q])
            for (size_t k = 0; k < nf; k++) {
                const double r = factors[k] * pa.r_lag[q];
                double x = std::log(r / rmin) / std::log(lv.ratio);
                int32_t j = int32_t(std::floor(x));
                j = std::clamp<int32_t>(j, 0, int32_t(lv.r.size()) - 2);
                lv.below[q * nf + k] = j;
                lv.above[q * nf + k] = std::clamp(x - double(j), 0.0, 1.0);
            }
    return lv;
}

// The initial tidal tensor at the patches' centres (00, 01, 02, 11, 12, 22 per halo and factor).
std::vector<double> tidal_at_patches(const SpectrumD& s, int64_t ng, double box, const Patches& pa, const Levels& lv, size_t nf) {
    const size_t nh = pa.at.size();
    std::vector<double> tid(nh * nf * 6, 0.0);
    for (size_t j = 0; j < lv.r.size(); j++) {
        std::vector<std::pair<size_t, double>> use;     // (halo * nf + factor, weight of this level)
        for (size_t t = 0; t < nh * nf; t++) {
            if (lv.below[t] < 0) continue;
            if (size_t(lv.below[t]) == j && lv.above[t] < 1.0) use.push_back({t, 1.0 - lv.above[t]});
            if (size_t(lv.below[t]) + 1 == j && lv.above[t] > 0.0) use.push_back({t, lv.above[t]});
        }
        if (use.empty()) continue;
        auto place = [&](size_t u, double* f) {
            for (int a = 0; a < 3; a++) f[a] = pa.at[use[u].first / nf].centre[a] / box;
        };
        // the cells the samples read, the tensor there, then the samples
        std::vector<Cell> cells;
        std::vector<size_t> from;
        AskedCells grid_at;
        grid_at.n = ng;
        grid_at.asked = &cells;
        for (size_t u = 0; u < use.size(); u++) {
            double f[3];
            place(u, f);
            from.push_back(cells.size());
            sample_periodic(grid_at, f);
        }
        const std::vector<float> T = smoothed_tidal_at(s, ng, lv.r[j], cells);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(use.size()); i++) {
            const size_t u = size_t(i), t = use[u].first;
            double f[3];
            place(u, f);
            for (size_t c = 0; c < 6; c++) {
                AskedCells found;
                found.n = ng;
                found.values = &T[6 * from[u] + c];
                tid[t * 6 + c] += use[u].second * sample_periodic(found, f);
            }
        }
    }
    return tid;
}

// What the linear angular momentum has grown by since the initial conditions, over ln a (as far as it grows).
struct GrowthTable {
    std::vector<double> lna, ratio;
};

GrowthTable growth_table(const Linear& lin, double a_ic) {
    GrowthTable g_of;
    const double l0 = std::log(a_ic), l1 = std::log(2.0);
    const int n = 1200;
    const double g_ic = lin.torque_growth(a_ic);
    std::vector<double> all(size_t(n) + 1);
#pragma omp parallel for schedule(static)
    for (int i = 0; i <= n; i++) all[size_t(i)] = lin.torque_growth(std::exp(l0 + (l1 - l0) * double(i) / n)) / g_ic;
    for (int i = 0; i <= n; i++) {
        const double l = l0 + (l1 - l0) * double(i) / n, g = all[size_t(i)];
        if (!g_of.ratio.empty() && !(g > g_of.ratio.back())) break;     // grows no more: the table ends
        g_of.lna.push_back(l);
        g_of.ratio.push_back(g);
    }
    return g_of;
}

// The predictions and the comparisons per halo (NaN: no usable patch); scan_* per factor of the scan too.
struct Compared {
    std::vector<double> j_ttt, j_scan;                                 // 3 each
    std::vector<double> cos_ti, ratio_ti, cos_tf, cos_if, ratio_fi;    // t the prediction, i the initial spin, f the final
    std::vector<double> a_lin_ic, t_lin_ic, a_lin_ttt, t_lin_ttt;
    std::vector<double> axes;                                          // 9: the patch's axes on the tensor's
    std::vector<double> scan_ti, scan_tf, scan_ratio;
};

Compared compare_spins(const Linear& lin, const GrowthTable& growth, double k_ttt, double t_snap, const Patches& pa,
                       const std::vector<PatchMoments>& fin, const std::vector<double>& tid, size_t nf) {
    const size_t nh = pa.at.size(), ns = nf - 1;
    Compared c;
    for (auto* v : {&c.cos_ti, &c.ratio_ti, &c.cos_tf, &c.cos_if, &c.ratio_fi, &c.a_lin_ic, &c.t_lin_ic, &c.a_lin_ttt, &c.t_lin_ttt})
        v->assign(nh, kNan);
    for (auto* v : {&c.scan_ti, &c.scan_tf, &c.scan_ratio}) v->assign(nh * ns, kNan);
    c.j_ttt.assign(nh * 3, kNan);
    c.j_scan.assign(nh * ns * 3, kNan);
    c.axes.assign(nh * 9, kNan);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t q = 0; q < nh; q++) {
        if (!pa.usable[q]) continue;
        const double* jic = pa.at[q].j;
        const double* jf = fin[q].j;
        double jt[3];
        ttt_spin(&tid[(q * nf) * 6], pa.at[q].inertia, k_ttt, jt);
        for (int a = 0; a < 3; a++) c.j_ttt[q * 3 + size_t(a)] = jt[a];
        c.cos_ti[q] = cos3(jt, jic);
        c.cos_tf[q] = cos3(jt, jf);
        c.cos_if[q] = cos3(jic, jf);
        const double nic = norm3(jic), nt = norm3(jt), nfin = norm3(jf);
        if (nic > 0) {
            c.ratio_ti[q] = nt / nic;
            c.ratio_fi[q] = nfin / nic;
            c.a_lin_ic[q] = invert_table(growth.lna, growth.ratio, nfin / nic);
            if (std::isfinite(c.a_lin_ic[q])) c.t_lin_ic[q] = lin.age(c.a_lin_ic[q]) / t_snap;
        }
        if (nt > 0) {
            c.a_lin_ttt[q] = invert_table(growth.lna, growth.ratio, nfin / nt);
            if (std::isfinite(c.a_lin_ttt[q])) c.t_lin_ttt[q] = lin.age(c.a_lin_ttt[q]) / t_snap;
        }
        for (size_t k = 1; k < nf; k++) {
            double js[3];
            ttt_spin(&tid[(q * nf + k) * 6], pa.at[q].inertia, k_ttt, js);
            const size_t at = q * ns + (k - 1);
            for (int a = 0; a < 3; a++) c.j_scan[at * 3 + size_t(a)] = js[a];
            c.scan_ti[at] = cos3(js, jic);
            c.scan_tf[at] = cos3(js, jf);
            if (nic > 0) c.scan_ratio[at] = norm3(js) / nic;
        }
        // the inertia tensor's axes (major first) against the tidal tensor's (e_1: the fastest collapse first)
        double evi[3], veci[3][3], evt[3], vect[3][3];
        sym3_eigen(pa.at[q].inertia, evi, veci);
        sym3_eigen(&tid[(q * nf) * 6], evt, vect);
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) c.axes[q * 9 + size_t(a * 3 + b)] = std::fabs(abs_cos(veci[a], vect[b]));
    }
    return c;
}

// the medians and distributions per mass bin, all halos last
struct Stacks {
    std::vector<double> cos_edges, ratio_edges = even_edges(-1.5, 1.5, 30), t_edges = even_edges(0.0, 1.5, 30);
    std::vector<int64_t> bin, count;               // a halo's bin; a bin's halos
    std::vector<double> stat, hist_cos, hist_ratio, hist_t, scan_stat, axes_med;
    size_t rows() const { return count.size(); }
};

// One row of the stacks from its halos.
void stack_row(const Options& o, const Compared& c, const std::vector<double>& log_ratio, const std::vector<size_t>& mem, size_t row,
               NumpyRng& rng, Stacks& st) {
    const HaloValues hv{&c.cos_ti, &c.ratio_ti, &c.cos_tf, &c.cos_if, &c.t_lin_ic, &c.t_lin_ttt};
    const size_t ns = o.scan.size(), ncb = size_t(o.cos_bins), nrb = st.ratio_edges.size() - 1, ntb = st.t_edges.size() - 1;
    // the statistics, then the scan's median cos(TTT, IC), cos(TTT, final) and ratio per factor
    const auto stats = [&](const std::vector<size_t>& idx) {
        const std::array<double, kStats> medians = stats_of(hv, idx);
        std::vector<double> v(medians.begin(), medians.end());
        for (size_t k = 0; k < ns; k++)
            for (const std::vector<double>* x : {&c.scan_ti, &c.scan_tf, &c.scan_ratio}) v.push_back(finite_median(*x, idx, ns, k));
        return v;
    };
    const std::vector<double> full = stats(mem);
    const std::vector<std::vector<double>> boots = bootstrap(mem, o.n_boot, rng, stats);
    for (size_t s = 0; s < full.size(); s++)
        put_with_band(s < kStats ? &st.stat[(row * kStats + s) * 3] : &st.scan_stat[(row * ns * 3 + s - kStats) * 3], full, boots,
                      [s](const std::vector<double>& v) { return v[s]; });
    const std::vector<double>* pairs[3] = {&c.cos_ti, &c.cos_tf, &c.cos_if};
    for (int pr = 0; pr < 3; pr++) {
        const std::vector<double> h = figstats::histogram_share(finite_at(*pairs[pr], mem), st.cos_edges);
        std::copy(h.begin(), h.end(), st.hist_cos.begin() + long((row * 3 + size_t(pr)) * ncb));
    }
    const std::vector<double> h = figstats::histogram_share(finite_at(log_ratio, mem), st.ratio_edges);
    std::copy(h.begin(), h.end(), st.hist_ratio.begin() + long(row * nrb));
    const std::vector<double> h1 = figstats::histogram_share(finite_at(c.t_lin_ic, mem), st.t_edges),
                              h2 = figstats::histogram_share(finite_at(c.t_lin_ttt, mem), st.t_edges);
    std::copy(h1.begin(), h1.end(), st.hist_t.begin() + long(row * 2 * ntb));
    std::copy(h2.begin(), h2.end(), st.hist_t.begin() + long((row * 2 + 1) * ntb));
    for (size_t e = 0; e < 9; e++) st.axes_med[row * 9 + e] = finite_median(c.axes, mem, 9, e);
}

Stacks stack(const Options& o, const Halos& h, const Patches& pa, const Compared& c) {
    const size_t nh = h.size(), nmb = h.mass_edges.size(), rows = nmb + 1;
    Stacks st;
    st.cos_edges = even_edges(-1.0, 1.0, o.cos_bins);
    st.bin.resize(nh);
    for (size_t q = 0; q < nh; q++) st.bin[q] = open_bin(h.mass_edges, h.hs.mass_msun[h.kept[q]]);
    std::vector<double> lratio(nh, kNan);
    for (size_t q = 0; q < nh; q++)
        if (c.ratio_ti[q] > 0) lratio[q] = std::log10(c.ratio_ti[q]);
    st.count.assign(rows, 0);
    st.stat.assign(rows * kStats * 3, kNan);
    st.hist_cos.assign(rows * 3 * size_t(o.cos_bins), kNan);
    st.hist_ratio.assign(rows * (st.ratio_edges.size() - 1), kNan);
    st.hist_t.assign(rows * 2 * (st.t_edges.size() - 1), kNan);
    st.scan_stat.assign(rows * o.scan.size() * 3 * 3, kNan);
    st.axes_med.assign(rows * 9, kNan);
    NumpyRng rng(o.seed);
    for (size_t row = 0; row < rows; row++) {
        std::vector<size_t> mem;
        for (size_t q = 0; q < nh; q++)
            if (pa.usable[q] && (row == nmb || st.bin[q] == int64_t(row))) mem.push_back(q);
        st.count[row] = int64_t(mem.size());
        if (st.count[row] >= o.min_count) stack_row(o, c, lratio, mem, row, rng, st);
    }
    return st;
}

// everything the table is written from
struct Result {
    Place place;
    Halos halos;
    theory::Cosmo cosmo;
    std::string id_lookup;
    int64_t n_ic = 0, duplicates = 0, grid_n = 0, empty_cells = 0;
    double a_ic = 0, h_ic = 0, f_ic = 0, t_snap = 0;                   // (hubble_ic in km/s/Mpc, t_snap in Gyr)
    std::vector<PatchMoments> fin;
    Patches patches;
    Levels levels;
    std::vector<double> tid;
    GrowthTable growth;
    Compared compared;
    Stacks stacks;
};

void write_header(TableWriter& tw, const Options& o, const Result& r) {
    const Halos& h = r.halos;
    const Patches& pa = r.patches;
    tw.attr("format", "lamina-tidal-torque-1");
    tw.attr("output", o.path);
    tw.attr("snapdir", r.place.snapdir.generic_string());
    tw.attr("sim", r.place.sim_root.filename().generic_string());
    tw.attr("snap", r.place.snap);
    tw.attr("redshift", h.redshift);
    tw.attr("ics", r.place.ic_file);
    tw.attr("a_ic", r.a_ic);
    tw.attr("z_ic", 1.0 / r.a_ic - 1.0);
    tw.attr("hubble_ic", r.h_ic);
    tw.attr("growth_rate_ic", r.f_ic);
    tw.attr("age_gyr", r.t_snap);
    tw.attr("box_mpc", h.hs.box_mpc);
    tw.attr("hubble", h.hs.hubble);
    theory::write_cosmology(tw, r.cosmo, "snapshot");
    tw.attr("halos", o.members);
    tw.attr("mass", h.hs.mass);
    tw.attr("halo_origin", h.hs.origin);
    tw.attr("particle_mass_msun", h.hs.particle_mass_msun);
    tw.attr("min_particles", o.min_particles);
    tw.attr("n_halos_read", int64_t(h.hs.size()));
    tw.attr("n_halos", int64_t(h.size()));
    tw.attr("n_usable", int64_t(std::count(pa.usable.begin(), pa.usable.end(), uint8_t(1))));
    tw.attr("groups_without_central", h.no_central);
    tw.attr("n_particles", h.members());
    tw.attr("n_ic_particles", r.n_ic);
    tw.attr("n_missing_particles", pa.n_missing);
    tw.attr("n_duplicate_ids", r.duplicates);
    tw.attr("n_incomplete", pa.n_incomplete);
    tw.attr("n_wide_patch", pa.n_wide);
    tw.attr("id_lookup", r.id_lookup);
    tw.attr("tidal_from", o.tidal_from);
    tw.attr("grid_n", r.grid_n);
    tw.attr("empty_cells", r.empty_cells);
    tw.attr("smooth_factor", o.smooth_factor);
    tw.attr("level_ratio", r.levels.ratio);
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.f64("mass_edges", h.mass_edges);
    tw.f64("scan_factors", o.scan);
    tw.f64("smooth_levels_mpc", r.levels.r);
    tw.f64("cos_edges", r.stacks.cos_edges);
    tw.f64("log_ratio_edges", r.stacks.ratio_edges);
    tw.f64("t_lin_edges", r.stacks.t_edges);
    tw.strings("stat_names", std::vector<std::string>(kStatNames, kStatNames + kStats));
    tw.f64("growth_lna", r.growth.lna);
    tw.f64("growth_ratio", r.growth.ratio);
}

void write_halos(TableWriter& tw, const Options& o, const Result& r) {
    const Halos& h = r.halos;
    const Patches& pa = r.patches;
    const size_t nh = h.size(), ns = o.scan.size(), nf = ns + 1;
    std::vector<double> hmass(nh);
    std::vector<int64_t> hid(nh), hsub(nh), hn(nh), off(nh);
    std::vector<double> fpos(nh * 3), lpos(nh * 3), jf(nh * 3), jic(nh * 3), inert(nh * 6), lrms(nh), frms(nh),
        tmain(nh * 6), tscan(nh * ns * 6);
    for (size_t q = 0; q < nh; q++) {
        hmass[q] = h.hs.mass_msun[h.kept[q]];
        hid[q] = h.hs.id[h.kept[q]];
        hsub[q] = h.hs.subfind[h.kept[q]];
        hn[q] = h.range[q].second;
        off[q] = h.range[q].first;
        lrms[q] = pa.at[q].rms;
        frms[q] = r.fin[q].rms;
        for (int a = 0; a < 3; a++) {
            fpos[q * 3 + size_t(a)] = r.fin[q].centre[a];
            lpos[q * 3 + size_t(a)] = pa.at[q].centre[a];
            jf[q * 3 + size_t(a)] = r.fin[q].j[a];
            jic[q * 3 + size_t(a)] = pa.at[q].j[a];
        }
        for (int c = 0; c < 6; c++) {
            inert[q * 6 + size_t(c)] = pa.at[q].inertia[c];
            tmain[q * 6 + size_t(c)] = pa.usable[q] ? r.tid[(q * nf) * 6 + size_t(c)] : kNan;
            for (size_t k = 0; k < ns; k++)
                tscan[(q * ns + k) * 6 + size_t(c)] = pa.usable[q] ? r.tid[(q * nf + k + 1) * 6 + size_t(c)] : kNan;
        }
    }
    tw.i64("halo_id", hid);
    tw.i64("halo_subfind", hsub);
    tw.i64("halo_n_particles", hn);
    tw.i64("halo_offset", off);
    tw.f64("halo_mass_msun", hmass);
    tw.i64("halo_missing", pa.missing);
    tw.u8("halo_usable", pa.usable);
    tw.i64("halo_mass_bin", r.stacks.bin);
    tw.f64("final_pos_mpc", fpos, {hsize_t(nh), 3});
    tw.f64("final_rms_mpc", frms);
    tw.f64("lag_pos_mpc", lpos, {hsize_t(nh), 3});
    tw.f64("lag_rms_mpc", lrms);
    tw.f64("r_lag_mpc", pa.r_lag);
    tw.f64("inertia", inert, {hsize_t(nh), 6});
    tw.f64("tidal", tmain, {hsize_t(nh), 6});
    tw.f64("tidal_scan", tscan, {hsize_t(nh), hsize_t(ns), 6});
    tw.f64("j_final", jf, {hsize_t(nh), 3});
    tw.f64("j_ic", jic, {hsize_t(nh), 3});
    const Compared& c = r.compared;
    tw.f64("j_ttt", c.j_ttt, {hsize_t(nh), 3});
    tw.f64("j_ttt_scan", c.j_scan, {hsize_t(nh), hsize_t(ns), 3});
    tw.f64("cos_ttt_ic", c.cos_ti);
    tw.f64("ratio_ttt_ic", c.ratio_ti);
    tw.f64("cos_ttt_final", c.cos_tf);
    tw.f64("cos_ic_final", c.cos_if);
    tw.f64("ratio_final_ic", c.ratio_fi);
    tw.f64("a_lin_ic", c.a_lin_ic);
    tw.f64("t_lin_ic", c.t_lin_ic);
    tw.f64("a_lin_ttt", c.a_lin_ttt);
    tw.f64("t_lin_ttt", c.t_lin_ttt);
    tw.f64("axes_cos", c.axes, {hsize_t(nh), 3, 3});
    tw.f64("scan_cos_ttt_ic", c.scan_ti, {hsize_t(nh), hsize_t(ns)});
    tw.f64("scan_cos_ttt_final", c.scan_tf, {hsize_t(nh), hsize_t(ns)});
    tw.f64("scan_ratio_ttt_ic", c.scan_ratio, {hsize_t(nh), hsize_t(ns)});
}

void write_stacks(TableWriter& tw, const Options& o, const Stacks& st) {
    const hsize_t rows = st.rows(), ns = o.scan.size();
    tw.i64("count", st.count);
    tw.f64("stat", st.stat, {rows, hsize_t(kStats), 3});
    tw.f64("scan_stat", st.scan_stat, {rows, ns, 3, 3});
    tw.f64("hist_cos", st.hist_cos, {rows, 3, hsize_t(o.cos_bins)});
    tw.f64("hist_log_ratio", st.hist_ratio, {rows, hsize_t(st.ratio_edges.size() - 1)});
    tw.f64("hist_t_lin", st.hist_t, {rows, 2, hsize_t(st.t_edges.size() - 1)});
    tw.f64("axes_cos_median", st.axes_med, {rows, 3, 3});
}

// the last line: all halos' medians
void say_result(const Options& o, const Result& r) {
    const Stacks& st = r.stacks;
    const size_t all = st.rows() - 1;
    const auto middle = [&](size_t s) { return fmt_g(st.stat[(all * kStats + s) * 3], 3); };
    say("lamina tidal-torque: " + std::to_string(st.count[all]) + " halos: TTT vs initial spin median cos " + middle(0) +
        ", |j_TTT|/|j_IC| median " + middle(1) + "; mean angle TTT vs final " + middle(5) + " deg, initial vs final " + middle(6) +
        " deg; linear growth to t/t_snap " + middle(8) + " (TTT), " + middle(7) + " (initial)" +
        (r.patches.n_incomplete ? "; " + std::to_string(r.patches.n_incomplete) + " halos with particles missing from the ICs left out"
                                : std::string()) + " -> " + o.out);
}

void measure_and_write(const Options& o) {
    StageClock clock;
    Result r;
    r.place = place_of(o);
    r.halos = read_catalogue(o, r.place);
    const Halos& h = r.halos;
    say("lamina tidal-torque: snapshot " + r.place.snap_s + " (z = " + fmt_g(h.redshift, 4) + "): " + std::to_string(h.size()) + " " +
        o.members + " with at least " + std::to_string(o.min_particles) + " particles, " + std::to_string(h.members()) + " particles" +
        (h.no_central ? " (" + std::to_string(h.no_central) + " groups without a central left out)" : std::string()));
    clock.mark("catalogue");
    std::vector<uint64_t> ids;
    r.fin = final_spins(r.place, h, ids);
    clock.mark("members read");
    const IdLookup lookup(ids);
    std::vector<uint64_t>().swap(ids);
    r.id_lookup = lookup.kind();

    InitialFile ic = open_initial(r.place.ic_file, h);
    r.n_ic = ic.n;
    r.a_ic = ic.a;
    r.grid_n = o.grid > 0 ? o.grid : std::min<int64_t>(512, smooth_size_below(int64_t(std::floor(std::cbrt(double(ic.n)) + 1e-6))));
    say("lamina tidal-torque: " + std::to_string(ic.n) + " particles in " + ic.path + " (z = " + fmt_g(1.0 / ic.a - 1.0, 4) +
        "), IDs by " + r.id_lookup + " table; initial " + o.tidal_from + " on " + std::to_string(r.grid_n) + "^3 cells");
    Initial in = read_initial(ic, o.by_velocity(), r.grid_n, h.hs.box_mpc, h.members(), lookup);
    r.duplicates = in.duplicates;
    clock.mark("initial conditions");
    ic = InitialFile();
    count_missing(h, in.matched, r.place.ic_file, r.patches);

    r.cosmo = theory::snapshot_cosmology(r.place.snapdir.generic_string());
    if (!r.cosmo.lambda())
        throw Refused("this snapshot's dark energy is not a cosmological constant; the growth here is for Lambda only");
    const Linear lin{r.cosmo};
    r.h_ic = lin.hubble(r.a_ic);
    r.f_ic = lin.rate(r.a_ic);
    measure_patches(h, in, r.n_ic, r.a_ic, r.patches);
    std::vector<float>().swap(in.x);
    std::vector<float>().swap(in.u);
    clock.mark("patches");
    if (o.by_velocity()) r.empty_cells = std::count_if(in.mass.begin(), in.mass.end(), [](float m) { return !(m > 0); });
    Grid<float> delta = initial_contrast(in, r.n_ic, r.a_ic, -1.0 / (r.a_ic * r.h_ic * r.f_ic));
    clock.mark("contrast");
    const std::vector<double> factors = o.factors();
    r.levels = levels_of(r.patches, factors);
    {
        const SpectrumD s(delta, in.cell);
        delta.release();
        r.tid = tidal_at_patches(s, r.grid_n, h.hs.box_mpc, r.patches, r.levels, factors.size());
    }
    clock.mark("tidal tensor");
    r.t_snap = lin.age(h.a());
    r.growth = growth_table(lin, r.a_ic);
    r.compared = compare_spins(lin, r.growth, r.a_ic * r.a_ic * r.h_ic * r.f_ic, r.t_snap, r.patches, r.fin, r.tid, factors.size());
    r.stacks = stack(o, h, r.patches, r.compared);
    clock.mark("comparisons");

    TableWriter tw(o.out);
    write_header(tw, o, r);
    write_halos(tw, o, r);
    write_stacks(tw, o, r.stacks);
    tw.close();
    say_result(o, r);
}

}  // namespace

int run_tidal_torque(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path))("estimator", po::value(&o.estimator));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("tidal-torque", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (o.mass.empty()) o.mass = o.members == "groups" ? "fof" : "subhalo";
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina tidal-torque: " + why);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina tidal-torque: ") + e.what());
        return 1;
    } catch (const std::exception& e) {
        say("lamina tidal-torque: " + o.path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
