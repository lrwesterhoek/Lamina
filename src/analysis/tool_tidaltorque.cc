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

#include "cli.h"
#include "grid.h"
#include "groupcat.h"
#include "h5util.h"
#include "halo_env.h"
#include "halocat.h"
#include "npstats.h"
#include "shells.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.141592653589793;
constexpr double kLevelRatio = 1.25;             // successive smoothing radii (T interpolated linearly in ln R between)
constexpr int kMaxLevels = 48;
constexpr int64_t kBlockRows = int64_t(1) << 23; // rows a read takes at a time (8M)

// ------------------------------------------------------------------ linear growth (Lambda CDM without radiation)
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

// 16/84% of the finite values (NaN when fewer than two)
std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {kNan, kNan};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

double finite_median(const std::vector<double>& all, const std::vector<size_t>& idx) {
    std::vector<double> v;
    v.reserve(idx.size());
    for (size_t i : idx)
        if (std::isfinite(all[i])) v.push_back(all[i]);
    return v.empty() ? kNan : np_median(v);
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

// a normalised histogram (density) of the finite values of 'v' over idx in 'edges'
std::vector<double> histogram(const std::vector<double>& v, const std::vector<size_t>& idx, const std::vector<double>& edges) {
    const size_t nb = edges.size() - 1;
    std::vector<double> h(nb, 0.0);
    int64_t n = 0;
    for (size_t i : idx) {
        const double x = v[i];
        if (!std::isfinite(x)) continue;
        n++;
        if (x < edges.front() || x > edges.back()) continue;
        size_t b = size_t(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin());
        b = b == 0 ? 0 : std::min(b - 1, nb - 1);
        h[b] += 1.0;
    }
    if (n)
        for (size_t b = 0; b < nb; b++) h[b] /= double(n) * (edges[b + 1] - edges[b]);
    return h;
}

std::vector<double> linspace(double lo, double hi, int n) {
    std::vector<double> e(size_t(n) + 1);
    for (int i = 0; i <= n; i++) e[size_t(i)] = lo + (hi - lo) * double(i) / double(n);
    e.back() = hi;
    return e;
}

// The initial-conditions file of a simulation folder: combined_ics.hdf5 (h-free, lamina merge --ics) beside the
// snapshots or under ics/, else the raw TNG file (ics.hdf5 / snap_ics.hdf5).
std::string find_ic_file(const fs::path& sim_root) {
    std::error_code ec;
    for (const fs::path& p : {sim_root / "combined_ics.hdf5", sim_root / "ics" / "combined_ics.hdf5", sim_root / "ics.hdf5",
                              sim_root / "snap_ics.hdf5", sim_root / "ics" / "ics.hdf5"})
        if (fs::is_regular_file(p, ec)) return p.generic_string();
    return "";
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

}  // namespace

int run_tidal_torque(int argc, char** argv) {
    std::string path, out, ics, members = "groups", mass, tidal_from = "velocity", estimator;
    double smooth_factor = 1.0;
    int64_t min_particles = 300, grid = 0;
    int n_boot = 200, min_count = 10, threads = 0, cos_bins = 20;
    uint64_t seed = 0;
    std::vector<double> mass_edges, scan{0.5, 0.71, 1.0, 1.41, 2.0};
    po::options_description opts(
        "lamina tidal-torque <output> -o <table.h5> [options]\n\n"
        "Tidal-torque theory tested halo by halo (Porciani, Dekel & Hoffman 2002, their method 1): each halo's particles "
        "traced back to the initial conditions by ParticleID; there the Lagrangian patch's inertia tensor, its actual "
        "angular momentum j_IC and the tidal tensor smoothed with a top-hat of the Lagrangian radius at its centre, "
        "which predict j_TTT = -a^2 H f eps T I. j_TTT against j_IC (the expansion and the smoothing) and both against "
        "the halo's spin at the output (the nonlinear evolution); the time linear growth must run to reach the final "
        "amplitude; the inertia tensor's axes against the tidal tensor's; the comparisons over a scan of smoothing "
        "radii. Stacked per mass bin with bootstrap bands. <output> is a snapshot folder (snapdir_NNN of a "
        "simulation), its grid set's root or a file in it; the group catalogue, the snapshot's ParticleIDs and "
        "Velocities and the initial conditions are read.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("ics", po::value(&ics), "the initial conditions (default: the simulation's combined_ics.hdf5, also under ics/, else its ics.hdf5)")
        ("halos", po::value(&members), "groups (default: every dark matter particle of each FoF group, as Porciani et al.) or centrals (each group's central subhalo, its bound particles)")
        ("mass", po::value(&mass), "the halo mass of the mass bins: fof (default for groups), m200c, m200m, or subhalo (default for centrals); the Lagrangian radius always takes the particles' own mass")
        ("min-particles", po::value(&min_particles), "halos with fewer particles are left out (default 300: below that the spin's direction is mostly noise)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the halo-mass bins in Msun, the last bin open (default: 1, 10 and 100 times the --min-particles mass)")
        ("tidal-from", po::value(&tidal_from), "the initial contrast the tidal tensor comes from: velocity (default: -div v / (a H f), free of the glass's sampling noise) or density (the particles' own, cloud in cell)")
        ("grid", po::value(&grid), "cells per side of the initial fields (default 0: the largest fast FFT size up to the particles' cube root, at most 512)")
        ("smooth-factor", po::value(&smooth_factor), "the top-hat's radius in Lagrangian radii (default 1, as Porciani et al.)")
        ("scale-scan", po::value(&scan)->multitoken(), "the same comparisons at these factors of R_L too (default 0.5 0.71 1 1.41 2)")
        ("cos-bins", po::value(&cos_bins), "bins of the cosine distributions over -1..1 (default 20)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&min_count), "halos a mass bin needs for its statistics (default 10)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path))("estimator", po::value(&estimator));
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
    auto refuse = [](const std::string& why) {
        say("lamina tidal-torque: " + why);
        return 2;
    };
    if (path.empty() || out.empty()) return refuse("give the output and -o <table.h5> ('lamina tidal-torque --help')");
    if (members != "groups" && members != "centrals") return refuse("--halos must be groups or centrals");
    if (mass.empty()) mass = members == "groups" ? "fof" : "subhalo";
    if (mass != "fof" && mass != "m200c" && mass != "m200m" && mass != "subhalo")
        return refuse("--mass must be fof, m200c, m200m or subhalo");
    if (members == "groups" && mass == "subhalo") return refuse("--mass subhalo goes with --halos centrals");
    if (tidal_from != "velocity" && tidal_from != "density") return refuse("--tidal-from must be velocity or density");
    if (min_particles < 10) return refuse("--min-particles must be at least 10");
    if (grid != 0 && (grid < 8 || grid > 4096)) return refuse("--grid must be 0 (auto) or 8 to 4096");
    if (!(smooth_factor > 0)) return refuse("--smooth-factor must be positive");
    for (double f : scan)
        if (!(f > 0)) return refuse("--scale-scan takes positive factors");
    if (cos_bins < 2 || n_boot < 1 || min_count < 1) return refuse("--cos-bins must be at least 2, --n-boot and --min-count at least 1");
    for (size_t i = 0; i < mass_edges.size(); i++)
        if (!(mass_edges[i] > 0) || (i && !(mass_edges[i] > mass_edges[i - 1])))
            return refuse("--mass-edges takes increasing positive masses in Msun");
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        StageClock clock;
        // ---- the snapshot, its halos and their particles
        fs::path p = fs::absolute(fs::path(path)).lexically_normal();
        std::error_code ec;
        const fs::path snapdir = fs::is_directory(p, ec) ? p : p.parent_path();
        const std::string dn = snapdir.filename().generic_string();
        if (dn.rfind("snapdir_", 0) != 0 || dn.size() <= 8 ||
            !std::all_of(dn.begin() + 8, dn.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            say("lamina tidal-torque: " + path + ": not in a snapdir_NNN folder of a simulation");
            return 1;
        }
        const int64_t snap = std::stoll(dn.substr(8));
        const fs::path sim_root = snapdir.parent_path();
        const std::string ic_file = ics.empty() ? find_ic_file(sim_root) : ics;
        if (ic_file.empty() || !fs::is_regular_file(ic_file, ec)) {
            say("lamina tidal-torque: no initial conditions " + (ics.empty() ? "in " + sim_root.generic_string() +
                " (combined_ics.hdf5: download_snapshots.sh -i, then lamina merge --ics; or give --ics)" : ics));
            return 1;
        }
        HaloRequest hr;
        hr.source = "catalogue";
        hr.kind = members;
        hr.mass = mass;
        hr.want_subfind = true;
        HaloSet hs;
        try {
            hs = read_halos(sim_root, snap, hr);
        } catch (const std::exception& e) {
            say("lamina tidal-torque: snapshot " + dn.substr(8) + ": " + e.what());
            return 1;
        }
        const GroupcatHeader gh = groupcat_header(sim_root, snap);
        const double box = hs.box_mpc, hub = hs.hubble, z0 = gh.redshift, a0 = 1.0 / (1.0 + z0);
        const double mp = hs.particle_mass_msun;
        std::vector<size_t> cand;
        int64_t no_central = 0;
        for (size_t i = 0; i < hs.size(); i++) {
            if (hs.n_particles[i] < min_particles) continue;
            if (hs.subfind[i] < 0) {
                no_central++;
                continue;
            }
            cand.push_back(i);
        }
        if (cand.empty()) {
            say("lamina tidal-torque: snapshot " + dn.substr(8) + ": no halo with " + std::to_string(min_particles) + " particles");
            return 1;
        }
        std::vector<int64_t> subs(cand.size());
        for (size_t q = 0; q < cand.size(); q++) subs[q] = hs.subfind[cand[q]];
        std::vector<std::pair<int64_t, int64_t>> group_ranges;
        const std::vector<std::pair<int64_t, int64_t>> sub_ranges = subhalo_particle_ranges(sim_root, snap, subs, &group_ranges);
        std::vector<size_t> kept;
        std::vector<std::pair<int64_t, int64_t>> range;
        for (size_t q = 0; q < cand.size(); q++) {
            const auto r = members == "groups" ? group_ranges[q] : sub_ranges[q];
            if (r.second < min_particles) continue;
            kept.push_back(cand[q]);
            range.push_back(r);
        }
        const size_t nh = kept.size();
        if (mass_edges.empty()) {
            if (!(mp > 0)) {
                say("lamina tidal-torque: no particle mass to set the mass bins from; give --mass-edges");
                return 1;
            }
            for (double f : {1.0, 10.0, 100.0}) mass_edges.push_back(f * double(min_particles) * mp);
        }
        std::vector<int64_t> base(nh + 1, 0);
        for (size_t q = 0; q < nh; q++) base[q + 1] = base[q] + range[q].second;
        const int64_t nsel = base[nh];
        say("lamina tidal-torque: snapshot " + dn.substr(8) + " (z = " + fmt_g(z0, 4) + "): " + std::to_string(nh) + " " +
            members + " with at least " + std::to_string(min_particles) + " particles, " + std::to_string(nsel) +
            " particles" + (no_central ? " (" + std::to_string(no_central) + " groups without a central left out)" : std::string()));

        clock.mark("catalogue");
        // the final spins, and the members' IDs: halos read in offset order, consecutive ones in one read
        std::vector<size_t> order(nh);
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return range[x].first < range[y].first; });
        std::vector<uint64_t> ids(static_cast<size_t>(nsel));
        std::vector<PatchMoments> fin(nh);
        {
            SnapshotParticles sp(snapdir, snap);
            const double to_mpc = 1.0 / (hub * 1000.0);     // coordinates() gives ckpc/h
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
                    fin[q] = patch_moments(&x[size_t(3 * o)], &u[size_t(3 * o)], n, to_mpc, box, a0);
                    std::copy(id.begin() + o, id.begin() + o + n, ids.begin() + base[q]);
                }
                at = end;
            }
        }
        clock.mark("members read");
        const IdLookup lookup(ids);
        std::vector<uint64_t>().swap(ids);

        // ---- the initial conditions: the members' positions and velocities, the initial fields
        h5::Id icf = h5::open_file(ic_file);
        const h5::Id ich = h5::open_group(icf, "Header");
        const double ic_h = h5::has_attr(ich, "HubbleParam") ? h5::attr_doubles(ich, "HubbleParam").at(0) : hub;
        const bool hfree = h5::has_attr(ich, "HFreeUnits");
        const double ic_to_mpc = (hfree ? 1.0 : 1.0 / ic_h) / 1000.0;
        const double ic_box = h5::attr_doubles(ich, "BoxSize").at(0) * ic_to_mpc;
        if (std::fabs(ic_box - box) > 1e-4 * box) {
            say("lamina tidal-torque: the initial conditions' box (" + fmt_g(ic_box) + " Mpc) is not the halos' (" + fmt_g(box) + " Mpc)");
            return 1;
        }
        double a_ic = h5::has_attr(ich, "Time") ? h5::attr_doubles(ich, "Time").at(0) : kNan;
        if (!(a_ic > 0 && a_ic < 1))
            a_ic = h5::has_attr(ich, "Redshift") ? 1.0 / (1.0 + h5::attr_doubles(ich, "Redshift").at(0)) : kNan;
        if (!(a_ic > 0 && a_ic < a0)) {
            say("lamina tidal-torque: " + ic_file + ": no initial time before the output's (Header Time / Redshift)");
            return 1;
        }
        const h5::Id dpos = h5::open_dataset(icf, "PartType1/Coordinates"), dvel = h5::open_dataset(icf, "PartType1/Velocities"),
                     did = h5::open_dataset(icf, "PartType1/ParticleIDs");
        const int64_t n_ic = int64_t(h5::shape_of(did).rows());
        if (int64_t(h5::shape_of(dpos).rows()) != n_ic || int64_t(h5::shape_of(dvel).rows()) != n_ic)
            throw std::runtime_error(ic_file + ": PartType1's Coordinates, Velocities and ParticleIDs differ in length");
        const int64_t ng = grid > 0 ? grid : std::min<int64_t>(512, smooth_size_below(int64_t(std::floor(std::cbrt(double(n_ic)) + 1e-6))));
        const double cell = box / double(ng);
        const bool by_velocity = tidal_from == "velocity";
        const size_t ncell = size_t(ng * ng * ng);
        std::vector<float> gm(ncell, 0.0f);
        std::vector<std::vector<float>> gp(by_velocity ? 3 : 0, std::vector<float>(ncell, 0.0f));
        std::vector<float> lag_x(size_t(3 * nsel)), lag_u(size_t(3 * nsel));
        std::vector<uint8_t> matched(static_cast<size_t>(nsel), 0);
        int64_t dup = 0;
        say("lamina tidal-torque: " + std::to_string(n_ic) + " particles in " + ic_file + " (z = " + fmt_g(1.0 / a_ic - 1.0, 4) +
            "), IDs by " + lookup.kind() + " table; initial " + tidal_from + " on " + std::to_string(ng) + "^3 cells");
        {
            const int nt = omp_get_max_threads();
            struct Rows {
                std::vector<uint64_t> id;
                std::vector<double> x;
                std::vector<float> u;
            };
            auto read = [&, nt](int64_t lo) {
                omp_set_num_threads(nt);          // (a thread of its own takes every core else)
                Rows r;
                const int64_t n = std::min(kBlockRows, n_ic - lo);
                r.id.resize(size_t(n));
                r.x.resize(size_t(3 * n));
                r.u.resize(size_t(3 * n));
                h5::read_rows(did, hsize_t(lo), hsize_t(n), H5T_NATIVE_UINT64, r.id.data());
                h5::read_rows(dpos, hsize_t(lo), hsize_t(n), H5T_NATIVE_DOUBLE, r.x.data());
                h5::read_rows(dvel, hsize_t(lo), hsize_t(n), H5T_NATIVE_FLOAT, r.u.data());
                return r;
            };
            // the next rows are read while these are worked on
            std::future<Rows> next = std::async(std::launch::async, read, int64_t(0));
            std::vector<int32_t> c0;
            std::vector<float> w;
            for (int64_t lo = 0; lo < n_ic; lo += kBlockRows) {
                const int64_t n = std::min(kBlockRows, n_ic - lo);
                const Rows rows = next.get();
                if (lo + n < n_ic) next = std::async(std::launch::async, read, lo + n);
                const std::vector<uint64_t>& id = rows.id;
                const std::vector<double>& x = rows.x;
                const std::vector<float>& u = rows.u;
                c0.resize(size_t(3 * n));
                w.resize(size_t(3 * n));
#pragma omp parallel for schedule(static) reduction(+ : dup)
                for (int64_t i = 0; i < n; i++) {
                    double f[3];
                    for (int a = 0; a < 3; a++) {
                        double v = std::fmod(x[size_t(3 * i + a)] * ic_to_mpc, box);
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
                        if (matched[size_t(s)]) {
                            dup++;
                            continue;
                        }
                        matched[size_t(s)] = 1;
                        for (int a = 0; a < 3; a++) {
                            lag_x[size_t(3 * s + a)] = float(f[a]);
                            lag_u[size_t(3 * s + a)] = u[size_t(3 * i + a)];
                        }
                    }
                }
                // cloud in cell, each thread the cells of its own slabs in particle order: the same sums at any
                // thread count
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
        }
        clock.mark("initial conditions");
        icf.close();
        // the halos with every member found
        std::vector<int64_t> missing(nh, 0);
        int64_t n_missing = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : n_missing)
        for (size_t q = 0; q < nh; q++) {
            int64_t none = 0;
            for (int64_t s = base[q]; s < base[q + 1]; s++) none += !matched[size_t(s)];
            missing[q] = none;
            n_missing += none;
        }
        if (n_missing * 2 > nsel) {
            say("lamina tidal-torque: " + std::to_string(n_missing) + " of the halos' " + std::to_string(nsel) +
                " particles are not in " + ic_file + ": its ParticleIDs are not the snapshot's (another simulation?)");
            return 1;
        }

        // ---- the Lagrangian patches
        const theory::Cosmo cosmo = theory::snapshot_cosmology(snapdir.generic_string());
        if (!cosmo.lambda()) {
            say("lamina tidal-torque: this snapshot's dark energy is not a cosmological constant; the growth here is for "
                "Lambda only");
            return 1;
        }
        const Linear lin{cosmo};
        const double h_ic = lin.hubble(a_ic), f_ic = lin.rate(a_ic);
        const double k_ttt = a_ic * a_ic * h_ic * f_ic;
        std::vector<PatchMoments> lag(nh);
        std::vector<double> r_lag(nh);
        std::vector<uint8_t> usable(nh, 0);
        int64_t n_incomplete = 0, n_wide = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : n_incomplete, n_wide)
        for (size_t q = 0; q < nh; q++) {
            const int64_t n = range[q].second;
            r_lag[q] = box * std::cbrt(3.0 * double(n) / (4.0 * kPi * double(n_ic)));
            if (missing[q]) {
                n_incomplete++;
                continue;
            }
            lag[q] = patch_moments(&lag_x[size_t(3 * base[q])], &lag_u[size_t(3 * base[q])], n, 1.0, box, a_ic);
            if (lag[q].extent > 0.45 * box) {
                n_wide++;
                continue;
            }
            usable[q] = 1;
        }
        std::vector<float>().swap(lag_x);
        std::vector<float>().swap(lag_u);

        clock.mark("patches");
        // ---- the initial contrast and its tidal tensor at each patch's centre, top-hat smoothed
        int64_t empty_cells = 0;
        Grid<float> delta(3, ng, ng, ng);
        if (by_velocity) {
            for (size_t c = 0; c < ncell; c++)
                if (!(gm[c] > 0)) empty_cells++;
            const float vf = float(std::sqrt(a_ic));
            std::vector<float> theta(ncell, 0.0f);
            for (int a = 0; a < 3; a++) {
                Grid<float> va(3, ng, ng, ng);
#pragma omp parallel for schedule(static)
                for (size_t c = 0; c < ncell; c++) va.v[c] = gm[c] > 0 ? gp[size_t(a)][c] / gm[c] * vf : 0.0f;
                std::vector<float>().swap(gp[size_t(a)]);
                SpectrumD s(va, cell);
                va.release();
                const Grid<float> d = s.first_derivative(a);
#pragma omp parallel for schedule(static)
                for (size_t c = 0; c < ncell; c++) theta[c] += d.v[c];
            }
            const double scale = -1.0 / (a_ic * h_ic * f_ic);
#pragma omp parallel for schedule(static)
            for (size_t c = 0; c < ncell; c++) delta.v[c] = float(double(theta[c]) * scale);
        } else {
            const double mean = double(n_ic) / double(ncell);
#pragma omp parallel for schedule(static)
            for (size_t c = 0; c < ncell; c++) delta.v[c] = float(double(gm[c]) / mean - 1.0);
        }
        std::vector<float>().swap(gm);
        clock.mark("contrast");
        std::vector<double> factors{smooth_factor};
        factors.insert(factors.end(), scan.begin(), scan.end());
        const size_t nf = factors.size();
        double rmin = std::numeric_limits<double>::infinity(), rmax = 0;
        for (size_t q = 0; q < nh; q++)
            if (usable[q])
                for (double f : factors) {
                    rmin = std::min(rmin, f * r_lag[q]);
                    rmax = std::max(rmax, f * r_lag[q]);
                }
        std::vector<double> levels;
        double ratio = kLevelRatio;
        if (rmax > 0) {
            int nl = 1 + int(std::ceil(std::log(rmax / rmin) / std::log(ratio) - 1e-12));
            if (nl > kMaxLevels) {
                nl = kMaxLevels;
                ratio = std::pow(rmax / rmin, 1.0 / double(nl - 1));
            }
            for (int j = 0; j < nl; j++) levels.push_back(rmin * std::pow(ratio, double(j)));
            if (nl == 1) levels.push_back(rmin * ratio);
        }
        const size_t nlev = levels.size();
        // per (halo, factor): the level below and the weight of the one above (linear in ln R)
        std::vector<int32_t> lev(nh * nf, -1);
        std::vector<double> lw(nh * nf, 0.0);
        for (size_t q = 0; q < nh; q++)
            if (usable[q])
                for (size_t k = 0; k < nf; k++) {
                    const double r = factors[k] * r_lag[q];
                    double x = std::log(r / rmin) / std::log(ratio);
                    int32_t j = int32_t(std::floor(x));
                    j = std::clamp<int32_t>(j, 0, int32_t(nlev) - 2);
                    lev[q * nf + k] = j;
                    lw[q * nf + k] = std::clamp(x - double(j), 0.0, 1.0);
                }
        std::vector<double> tid(nh * nf * 6, 0.0);
        {
            SpectrumD s(delta, cell);
            delta.release();
            for (size_t j = 0; j < nlev; j++) {
                std::vector<std::pair<size_t, double>> use;     // (halo * nf + factor, weight of this level)
                for (size_t t = 0; t < nh * nf; t++) {
                    if (lev[t] < 0) continue;
                    if (size_t(lev[t]) == j && lw[t] < 1.0) use.push_back({t, 1.0 - lw[t]});
                    if (size_t(lev[t]) + 1 == j && lw[t] > 0.0) use.push_back({t, lw[t]});
                }
                if (use.empty()) continue;
                auto place = [&](size_t u, double* f) {
                    for (int a = 0; a < 3; a++) f[a] = lag[use[u].first / nf].centre[a] / box;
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
                const std::vector<float> T = smoothed_tidal_at(s, ng, levels[j], cells);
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
        }

        clock.mark("tidal tensor");
        // ---- per halo: the predictions and the comparisons
        const double t_snap = lin.age(a0);
        std::vector<double> lna_tab, g_tab, age_tab;
        {
            const double l0 = std::log(a_ic), l1 = std::log(2.0);
            const int n = 1200;
            const double g_ic = lin.torque_growth(a_ic);
            std::vector<double> all(size_t(n) + 1);
#pragma omp parallel for schedule(static)
            for (int i = 0; i <= n; i++) all[size_t(i)] = lin.torque_growth(std::exp(l0 + (l1 - l0) * double(i) / n)) / g_ic;
            for (int i = 0; i <= n; i++) {
                const double l = l0 + (l1 - l0) * double(i) / n, g = all[size_t(i)];
                if (!g_tab.empty() && !(g > g_tab.back())) break;     // grows no more: the table ends
                lna_tab.push_back(l);
                g_tab.push_back(g);
            }
        }
        std::vector<double> j_ttt(nh * 3, kNan), j_ttt_scan(nh * (nf - 1) * 3, kNan);
        std::vector<double> cos_ti(nh, kNan), ratio_ti(nh, kNan), cos_tf(nh, kNan), cos_if(nh, kNan), ratio_fi(nh, kNan),
            a_lin_ic(nh, kNan), t_lin_ic(nh, kNan), a_lin_ttt(nh, kNan), t_lin_ttt(nh, kNan), axes(nh * 9, kNan),
            scan_ti(nh * (nf - 1), kNan), scan_tf(nh * (nf - 1), kNan), scan_ratio(nh * (nf - 1), kNan);
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t q = 0; q < nh; q++) {
            if (!usable[q]) continue;
            const double* jic = lag[q].j;
            const double* jf = fin[q].j;
            double jt[3];
            ttt_spin(&tid[(q * nf) * 6], lag[q].inertia, k_ttt, jt);
            for (int a = 0; a < 3; a++) j_ttt[q * 3 + size_t(a)] = jt[a];
            cos_ti[q] = cos3(jt, jic);
            cos_tf[q] = cos3(jt, jf);
            cos_if[q] = cos3(jic, jf);
            const double nic = norm3(jic), nt = norm3(jt), nfin = norm3(jf);
            if (nic > 0) {
                ratio_ti[q] = nt / nic;
                ratio_fi[q] = nfin / nic;
                a_lin_ic[q] = invert_table(lna_tab, g_tab, nfin / nic);
                if (std::isfinite(a_lin_ic[q])) t_lin_ic[q] = lin.age(a_lin_ic[q]) / t_snap;
            }
            if (nt > 0) {
                a_lin_ttt[q] = invert_table(lna_tab, g_tab, nfin / nt);
                if (std::isfinite(a_lin_ttt[q])) t_lin_ttt[q] = lin.age(a_lin_ttt[q]) / t_snap;
            }
            for (size_t k = 1; k < nf; k++) {
                double js[3];
                ttt_spin(&tid[(q * nf + k) * 6], lag[q].inertia, k_ttt, js);
                const size_t o = q * (nf - 1) + (k - 1);
                for (int a = 0; a < 3; a++) j_ttt_scan[o * 3 + size_t(a)] = js[a];
                scan_ti[o] = cos3(js, jic);
                scan_tf[o] = cos3(js, jf);
                if (nic > 0) scan_ratio[o] = norm3(js) / nic;
            }
            // the inertia tensor's axes (major first) against the tidal tensor's (e_1: the fastest collapse first)
            double evi[3], veci[3][3], evt[3], vect[3][3];
            sym3_eigen(lag[q].inertia, evi, veci);
            sym3_eigen(&tid[(q * nf) * 6], evt, vect);
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) axes[q * 9 + size_t(a * 3 + b)] = std::fabs(abs_cos(veci[a], vect[b]));
        }

        // ---- the stacks: mass bins and all
        std::vector<double> hmass(nh);
        for (size_t q = 0; q < nh; q++) hmass[q] = hs.mass_msun[kept[q]];
        const size_t nmb = mass_edges.size(), NM = nmb + 1;
        std::vector<int64_t> mbin(nh, -1);
        for (size_t q = 0; q < nh; q++)
            if (hmass[q] >= mass_edges[0])
                mbin[q] = int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), hmass[q]) - mass_edges.begin()) - 1;
        const HaloValues hv{&cos_ti, &ratio_ti, &cos_tf, &cos_if, &t_lin_ic, &t_lin_ttt};
        const std::vector<double> cos_edges = linspace(-1.0, 1.0, cos_bins);
        const std::vector<double> ratio_edges = linspace(-1.5, 1.5, 30), t_edges = linspace(0.0, 1.5, 30);
        std::vector<double> lratio(nh, kNan);
        for (size_t q = 0; q < nh; q++)
            if (ratio_ti[q] > 0) lratio[q] = std::log10(ratio_ti[q]);
        const size_t ncb = size_t(cos_bins), nrb = ratio_edges.size() - 1, ntb = t_edges.size() - 1, ns = nf - 1;
        std::vector<int64_t> count(NM, 0);
        std::vector<double> stat(NM * kStats * 3, kNan), hist_cos(NM * 3 * ncb, kNan), hist_ratio(NM * nrb, kNan),
            hist_t(NM * 2 * ntb, kNan), scan_stat(NM * ns * 3 * 3, kNan), axes_med(NM * 9, kNan);
        NumpyRng rng(seed);
        for (size_t row = 0; row < NM; row++) {
            std::vector<size_t> mem;
            for (size_t q = 0; q < nh; q++)
                if (usable[q] && (row == nmb || mbin[q] == int64_t(row))) mem.push_back(q);
            count[row] = int64_t(mem.size());
            if (int64_t(mem.size()) < min_count) continue;
            const int64_t n = int64_t(mem.size());
            std::vector<int64_t> draws;
            rng.below(n, int64_t(n_boot) * n, draws);
            const std::array<double, kStats> full = stats_of(hv, mem);
            std::vector<std::array<double, kStats>> boots(static_cast<size_t>(n_boot));
            std::vector<std::array<double, 9>> sboots(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
            for (int b = 0; b < n_boot; b++) {
                std::vector<size_t> pick(static_cast<size_t>(n));
                for (int64_t k = 0; k < n; k++) pick[size_t(k)] = mem[size_t(draws[size_t(int64_t(b) * n + k)])];
                boots[size_t(b)] = stats_of(hv, pick);
            }
            for (int s = 0; s < kStats; s++) {
                std::vector<double> v(static_cast<size_t>(n_boot));
                for (int b = 0; b < n_boot; b++) v[size_t(b)] = boots[size_t(b)][size_t(s)];
                const auto bd = band(v);
                stat[(row * kStats + size_t(s)) * 3] = full[size_t(s)];
                stat[(row * kStats + size_t(s)) * 3 + 1] = bd[0];
                stat[(row * kStats + size_t(s)) * 3 + 2] = bd[1];
            }
            // the scan: median cos(TTT, IC), cos(TTT, final), ratio per factor, bootstrap bands from the same draws
            for (size_t k = 0; k < ns; k++) {
                std::vector<double> c1(nh, kNan), c2(nh, kNan), c3(nh, kNan);
                for (size_t q : mem) {
                    c1[q] = scan_ti[q * ns + k];
                    c2[q] = scan_tf[q * ns + k];
                    c3[q] = scan_ratio[q * ns + k];
                }
                const std::vector<double>* cs[3] = {&c1, &c2, &c3};
                for (int w = 0; w < 3; w++) {
                    std::vector<double> v(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
                    for (int b = 0; b < n_boot; b++) {
                        std::vector<size_t> pick(static_cast<size_t>(n));
                        for (int64_t kk = 0; kk < n; kk++) pick[size_t(kk)] = mem[size_t(draws[size_t(int64_t(b) * n + kk)])];
                        v[size_t(b)] = finite_median(*cs[w], pick);
                    }
                    const auto bd = band(v);
                    const size_t o = ((row * ns + k) * 3 + size_t(w)) * 3;
                    scan_stat[o] = finite_median(*cs[w], mem);
                    scan_stat[o + 1] = bd[0];
                    scan_stat[o + 2] = bd[1];
                }
            }
            const std::vector<double>* pairs[3] = {&cos_ti, &cos_tf, &cos_if};
            for (int pr = 0; pr < 3; pr++) {
                const std::vector<double> h = histogram(*pairs[pr], mem, cos_edges);
                std::copy(h.begin(), h.end(), hist_cos.begin() + long((row * 3 + size_t(pr)) * ncb));
            }
            {
                const std::vector<double> h = histogram(lratio, mem, ratio_edges);
                std::copy(h.begin(), h.end(), hist_ratio.begin() + long(row * nrb));
                const std::vector<double> h1 = histogram(t_lin_ic, mem, t_edges), h2 = histogram(t_lin_ttt, mem, t_edges);
                std::copy(h1.begin(), h1.end(), hist_t.begin() + long(row * 2 * ntb));
                std::copy(h2.begin(), h2.end(), hist_t.begin() + long((row * 2 + 1) * ntb));
            }
            for (int e = 0; e < 9; e++) {
                std::vector<double> v;
                for (size_t q : mem)
                    if (std::isfinite(axes[q * 9 + size_t(e)])) v.push_back(axes[q * 9 + size_t(e)]);
                if (!v.empty()) axes_med[row * 9 + size_t(e)] = np_median(v);
            }
        }

        clock.mark("comparisons");
        // ---- the table
        TableWriter tw(out);
        tw.attr("format", "lamina-tidal-torque-1");
        tw.attr("output", path);
        tw.attr("snapdir", snapdir.generic_string());
        tw.attr("sim", sim_root.filename().generic_string());
        tw.attr("snap", snap);
        tw.attr("redshift", z0);
        tw.attr("ics", ic_file);
        tw.attr("a_ic", a_ic);
        tw.attr("z_ic", 1.0 / a_ic - 1.0);
        tw.attr("hubble_ic", h_ic);
        tw.attr("growth_rate_ic", f_ic);
        tw.attr("age_gyr", t_snap);
        tw.attr("box_mpc", box);
        tw.attr("hubble", hub);
        theory::write_cosmology(tw, cosmo, "snapshot");
        tw.attr("halos", members);
        tw.attr("mass", hs.mass);
        tw.attr("halo_origin", hs.origin);
        tw.attr("particle_mass_msun", mp);
        tw.attr("min_particles", min_particles);
        tw.attr("n_halos_read", int64_t(hs.size()));
        tw.attr("n_halos", int64_t(nh));
        tw.attr("n_usable", int64_t(std::count(usable.begin(), usable.end(), uint8_t(1))));
        tw.attr("groups_without_central", no_central);
        tw.attr("n_particles", nsel);
        tw.attr("n_ic_particles", n_ic);
        tw.attr("n_missing_particles", n_missing);
        tw.attr("n_duplicate_ids", dup);
        tw.attr("n_incomplete", n_incomplete);
        tw.attr("n_wide_patch", n_wide);
        tw.attr("id_lookup", lookup.kind());
        tw.attr("tidal_from", tidal_from);
        tw.attr("grid_n", ng);
        tw.attr("empty_cells", empty_cells);
        tw.attr("smooth_factor", smooth_factor);
        tw.attr("level_ratio", ratio);
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.f64("mass_edges", mass_edges);
        tw.f64("scan_factors", scan);
        tw.f64("smooth_levels_mpc", levels);
        tw.f64("cos_edges", cos_edges);
        tw.f64("log_ratio_edges", ratio_edges);
        tw.f64("t_lin_edges", t_edges);
        tw.strings("stat_names", std::vector<std::string>(kStatNames, kStatNames + kStats));
        tw.f64("growth_lna", lna_tab);
        tw.f64("growth_ratio", g_tab);
        // per halo
        std::vector<int64_t> hid(nh), hsub(nh), hn(nh), off(nh);
        std::vector<double> fpos(nh * 3), lpos(nh * 3), jf(nh * 3), jic(nh * 3), inert(nh * 6), lrms(nh), frms(nh),
            tmain(nh * 6), tscan(nh * ns * 6);
        for (size_t q = 0; q < nh; q++) {
            hid[q] = hs.id[kept[q]];
            hsub[q] = hs.subfind[kept[q]];
            hn[q] = range[q].second;
            off[q] = range[q].first;
            lrms[q] = lag[q].rms;
            frms[q] = fin[q].rms;
            for (int a = 0; a < 3; a++) {
                fpos[q * 3 + size_t(a)] = fin[q].centre[a];
                lpos[q * 3 + size_t(a)] = lag[q].centre[a];
                jf[q * 3 + size_t(a)] = fin[q].j[a];
                jic[q * 3 + size_t(a)] = lag[q].j[a];
            }
            for (int c = 0; c < 6; c++) {
                inert[q * 6 + size_t(c)] = lag[q].inertia[c];
                tmain[q * 6 + size_t(c)] = usable[q] ? tid[(q * nf) * 6 + size_t(c)] : kNan;
                for (size_t k = 0; k < ns; k++)
                    tscan[(q * ns + k) * 6 + size_t(c)] = usable[q] ? tid[(q * nf + k + 1) * 6 + size_t(c)] : kNan;
            }
        }
        tw.i64("halo_id", hid);
        tw.i64("halo_subfind", hsub);
        tw.i64("halo_n_particles", hn);
        tw.i64("halo_offset", off);
        tw.f64("halo_mass_msun", hmass);
        tw.i64("halo_missing", missing);
        tw.u8("halo_usable", usable);
        tw.i64("halo_mass_bin", mbin);
        tw.f64("final_pos_mpc", fpos, {hsize_t(nh), 3});
        tw.f64("final_rms_mpc", frms);
        tw.f64("lag_pos_mpc", lpos, {hsize_t(nh), 3});
        tw.f64("lag_rms_mpc", lrms);
        tw.f64("r_lag_mpc", r_lag);
        tw.f64("inertia", inert, {hsize_t(nh), 6});
        tw.f64("tidal", tmain, {hsize_t(nh), 6});
        tw.f64("tidal_scan", tscan, {hsize_t(nh), hsize_t(ns), 6});
        tw.f64("j_final", jf, {hsize_t(nh), 3});
        tw.f64("j_ic", jic, {hsize_t(nh), 3});
        tw.f64("j_ttt", j_ttt, {hsize_t(nh), 3});
        tw.f64("j_ttt_scan", j_ttt_scan, {hsize_t(nh), hsize_t(ns), 3});
        tw.f64("cos_ttt_ic", cos_ti);
        tw.f64("ratio_ttt_ic", ratio_ti);
        tw.f64("cos_ttt_final", cos_tf);
        tw.f64("cos_ic_final", cos_if);
        tw.f64("ratio_final_ic", ratio_fi);
        tw.f64("a_lin_ic", a_lin_ic);
        tw.f64("t_lin_ic", t_lin_ic);
        tw.f64("a_lin_ttt", a_lin_ttt);
        tw.f64("t_lin_ttt", t_lin_ttt);
        tw.f64("axes_cos", axes, {hsize_t(nh), 3, 3});
        tw.f64("scan_cos_ttt_ic", scan_ti, {hsize_t(nh), hsize_t(ns)});
        tw.f64("scan_cos_ttt_final", scan_tf, {hsize_t(nh), hsize_t(ns)});
        tw.f64("scan_ratio_ttt_ic", scan_ratio, {hsize_t(nh), hsize_t(ns)});
        // the stacks
        tw.i64("count", count);
        tw.f64("stat", stat, {hsize_t(NM), hsize_t(kStats), 3});
        tw.f64("scan_stat", scan_stat, {hsize_t(NM), hsize_t(ns), 3, 3});
        tw.f64("hist_cos", hist_cos, {hsize_t(NM), 3, hsize_t(ncb)});
        tw.f64("hist_log_ratio", hist_ratio, {hsize_t(NM), hsize_t(nrb)});
        tw.f64("hist_t_lin", hist_t, {hsize_t(NM), 2, hsize_t(ntb)});
        tw.f64("axes_cos_median", axes_med, {hsize_t(NM), 3, 3});
        tw.close();
        const size_t all = nmb;
        say("lamina tidal-torque: " + std::to_string(count[all]) + " halos: TTT vs initial spin median cos " +
            fmt_g(stat[(all * kStats + 0) * 3], 3) + ", |j_TTT|/|j_IC| median " + fmt_g(stat[(all * kStats + 1) * 3], 3) +
            "; mean angle TTT vs final " + fmt_g(stat[(all * kStats + 5) * 3], 3) + " deg, initial vs final " +
            fmt_g(stat[(all * kStats + 6) * 3], 3) + " deg; linear growth to t/t_snap " + fmt_g(stat[(all * kStats + 8) * 3], 3) +
            " (TTT), " + fmt_g(stat[(all * kStats + 7) * 3], 3) + " (initial)" +
            (n_incomplete ? "; " + std::to_string(n_incomplete) + " halos with particles missing from the ICs left out" : std::string()) +
            " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina tidal-torque: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
