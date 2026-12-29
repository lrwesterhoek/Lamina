// lamina spectrum: the density power spectrum of one output against theory, with the Python the script
// plot_pk_compare used (dtfelib.spectra.power_spectrum) as the reference for the raw estimate: P(k) = V / N^6
// |delta_k|^2 of the contrast delta = rho / rho_bar - 1 (the grid's precision, then float32, transformed in float32 as
// scipy.fft does), averaged over each |k| bin with every stored half-cube mode standing for its conjugate too (k = 0
// left out); 'n_bins' logarithmic bins from k_f / 2 to k_Ny, or k_f-wide linear ones (0). The sums are taken plane by
// plane of the modes and added in their order, the same on any number of threads; the transform is FFTW's, in place (the raw P
// agrees with scipy's to float32 rounding).
//
// The cell window: a cell-averaged grid (the a_ grids) is the density convolved with the cell, a cube of side h, so each
// mode carries W(k)^2 = prod_i sinc^2(k_i h / 2) (sinc x = sin x / x): 0.81 at k_Ny / 2 along an axis. P divides it out
// mode by mode before the bin average (P_raw keeps the undivided estimate; --no-window makes P the raw one). Point
// values (--raw grids) have no window. Aliasing (power above k_Ny folded back) is not undone: P above k_Ny / 2 carries
// it.
//
// Theory, in the snapshot's cosmology (theory::snapshot_cosmology): linear (Eisenstein & Hu 1998 without wiggles,
// sigma_8, the exact growth: theory.cc) and
// nonlinear (Halofit, Takahashi et al. 2012) at the bins' mean k and averaged over each bin's modes (the theory at each
// mode's |k|, weighted as the modes are: what a binned measurement of the theory spectrum gives), and on the figure's
// curve and a wide k range. Each bin's 68% interval of a Gaussian field's P (chi-square with the bin's mode count) and
// the 95% band of P / P_true. One HDF5 table.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/math/distributions/chi_squared.hpp>
#include <fftw3.h>
#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-spectrum-2";
const double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

void say(const std::string& s) { std::cerr << s << std::endl; }

// np.fft.fftfreq(n, d) (rfft: the non-negative half), times 2 pi as the Python takes it
std::vector<double> wave_numbers(int64_t n, double d, bool half) {
    const double val = 1.0 / (double(n) * d);
    const int64_t m = half ? n / 2 + 1 : n;
    const int64_t pos = (n - 1) / 2 + 1;
    std::vector<double> k(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; i++) {
        const int64_t f = half || i < pos ? i : i - n;
        k[size_t(i)] = (2.0 * kPi) * (double(f) * val);
    }
    return k;
}

struct Spectrum1D {
    std::vector<double> k, P, P_raw, modes, edges;
    std::vector<double> th_lin, th_nl;            // the theory averaged over each bin's modes (when asked)
    double k_f = 0, k_ny = 0;
};

inline double sinc2(double x) {
    if (x == 0.0) return 1.0;
    const double s = std::sin(x) / x;
    return s * s;
}

// The values a row of n cells takes in a grid that is transformed in place
int64_t padded_row(int64_t n) { return 2 * (n / 2 + 1); }

// spectra.power_spectrum of the float32 contrast 'g' (rows of padded_row(n); its transform afterwards) in a periodic box of
// 'box' Mpc; P divided by the cell window when 'window'; 'theory' (when given) maps |k|^2 / k_f^2 = i^2 + j^2 + l^2 to the
// linear and the nonlinear spectrum there, averaged per bin over the modes
Spectrum1D power_spectrum(std::vector<float>& g, int64_t n, double box, int nbins, bool window,
                          const std::function<void(const std::vector<double>&, std::vector<double>&,
                                                   std::vector<double>&)>* theory_at) {
    Spectrum1D s;
    const double vol = std::pow(box, 3.0);
    s.k_f = 2.0 * kPi / box;
    s.k_ny = kPi * double(n) / box;
    const double kmax = s.k_ny;
    const int64_t h = n / 2 + 1;
    {
        fftwf_plan p = fftwf_plan_dft_r2c_3d(int(n), int(n), int(n), g.data(), reinterpret_cast<fftwf_complex*>(g.data()), FFTW_ESTIMATE);
        if (!p) throw std::runtime_error("FFTW could not plan the transform");
        fftwf_execute(p);
        fftwf_destroy_plan(p);
    }
    if (nbins <= 0) {
        const int64_t m = int64_t(std::ceil(kmax / s.k_f));
        for (int64_t i = 0; i <= m; i++) s.edges.push_back(s.k_f * (double(i) + 0.5));
    } else {
        s.edges = theory::geomspace(s.k_f * 0.5, kmax, nbins + 1);
    }
    const size_t nb = s.edges.size() - 1;
    const std::vector<double> kx = wave_numbers(n, box / double(n), false), kz = wave_numbers(n, box / double(n), true);
    // the window per axis, sinc^2(k h / 2), and each index's frequency f (k = f k_f)
    const double cell = box / double(n);
    std::vector<double> wx(size_t(n), 1.0), wz(size_t(h), 1.0);
    std::vector<int64_t> fx(static_cast<size_t>(n)), fz(static_cast<size_t>(h));
    for (int64_t i = 0; i < n; i++) {
        fx[size_t(i)] = i < (n - 1) / 2 + 1 ? i : i - n;
        if (window) wx[size_t(i)] = sinc2(0.5 * kx[size_t(i)] * cell);
    }
    for (int64_t l = 0; l < h; l++) {
        fz[size_t(l)] = l;
        if (window) wz[size_t(l)] = sinc2(0.5 * kz[size_t(l)] * cell);
    }
    // the theory at every |k|^2 / k_f^2 a mode can have
    std::vector<double> tl, tn;
    if (theory_at) {
        const int64_t mmax = 3 * (n / 2) * (n / 2) + 3;
        std::vector<double> kk(size_t(mmax + 1));
        for (int64_t m = 0; m <= mmax; m++) kk[size_t(m)] = s.k_f * std::sqrt(double(m));
        kk[0] = s.k_f;                                     // k = 0 is never binned
        (*theory_at)(kk, tl, tn);
    }
    std::vector<double> w(size_t(h), 2.0);
    w[0] = 1.0;
    if (n % 2 == 0) w[size_t(h - 1)] = 1.0;
    const double norm = vol / std::pow(double(n), 6.0);
    // every mode in the bin searchsorted(edges, k, 'right') - 1 (np.digitize), the sums per plane of them
    enum { kModes, kK, kRaw, kP, kLinear, kNonlinear, kSums };
    using Sums = std::array<double, kSums>;
    std::vector<Sums> plane(size_t(n) * nb, Sums{});
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            const double kij = kx[size_t(i)] * kx[size_t(i)] + kx[size_t(j)] * kx[size_t(j)];
            const double wij = wx[size_t(i)] * wx[size_t(j)];
            const int64_t mij = fx[size_t(i)] * fx[size_t(i)] + fx[size_t(j)] * fx[size_t(j)];
            const float* const row = g.data() + 2 * (i * n + j) * h;
            for (int64_t l = 0; l < h; l++) {
                const double kmag = std::sqrt(kij + kz[size_t(l)] * kz[size_t(l)]);
                const int64_t b =
                    int64_t(std::upper_bound(s.edges.begin(), s.edges.end(), kmag) - s.edges.begin()) - 1;
                if (b < 0 || b >= int64_t(nb)) continue;
                const double wt = (i == 0 && j == 0 && l == 0) ? 0.0 : w[size_t(l)];
                const double re = double(row[2 * l]), im = double(row[2 * l + 1]);
                const double p = (re * re + im * im) * norm;
                Sums& at = plane[size_t(i) * nb + size_t(b)];
                at[kModes] += wt;
                at[kK] += wt * kmag;
                at[kRaw] += wt * p;
                at[kP] += wt * (p / (wij * wz[size_t(l)]));
                if (theory_at) {
                    const size_t m = size_t(mij + fz[size_t(l)] * fz[size_t(l)]);
                    at[kLinear] += wt * tl[m];
                    at[kNonlinear] += wt * tn[m];
                }
            }
        }
    for (size_t b = 0; b < nb; b++) {
        Sums sum{};
        for (size_t i = 0; i < size_t(n); i++)
            for (size_t q = 0; q < kSums; q++) sum[q] += plane[i * nb + b][q];
        const auto mean = [&](int q) { return sum[kModes] > 0 ? sum[size_t(q)] / sum[kModes] : kNaN; };
        s.modes.push_back(sum[kModes]);
        s.k.push_back(mean(kK));
        s.P.push_back(mean(kP));
        s.P_raw.push_back(mean(kRaw));
        if (theory_at) s.th_lin.push_back(mean(kLinear)), s.th_nl.push_back(mean(kNonlinear));
    }
    return s;
}

// the theory at the finite entries of k (NaN elsewhere)
std::vector<double> at_finite(const std::vector<double>& k,
                              const std::function<std::vector<double>(const std::vector<double>&)>& f) {
    std::vector<double> kk, out(k.size(), kNaN);
    for (double x : k)
        if (std::isfinite(x)) kk.push_back(x);
    const std::vector<double> v = f(kk);
    size_t j = 0;
    for (size_t b = 0; b < k.size(); b++)
        if (std::isfinite(k[b])) out[b] = v[j++];
    return out;
}

}  // namespace

int run_spectrum(int argc, char** argv) {
    std::string snapdir, out, method = "auto", prefix;
    int nbins = 40, threads = 0;
    bool raw = false, no_window = false, no_mode_theory = false;
    po::options_description opts(
        "lamina spectrum <snapshot dir> -o <table.h5> [options]\n\n"
        "The density power spectrum of one output with its scatter, beside linear theory and Halofit (Takahashi et al. 2012) "
        "in the snapshot's cosmology.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("estimator", po::value(&method), "auto (default), ps or dtfe")
        ("prefix", po::value(&prefix), "the grids' prefix (default: the estimator's)")
        ("raw", po::bool_switch(&raw), "the unaveraged grids (point values: no cell window)")
        ("n-bins", po::value(&nbins), "logarithmic k bins (default 40; 0: linear bins of width k_f)")
        ("no-window", po::bool_switch(&no_window), "P as measured: the cell window not divided out (P = P_raw)")
        ("no-mode-theory", po::bool_switch(&no_mode_theory),
         "skip the theory averaged over each bin's modes (P_linear_modes, P_halofit_modes: NaN)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&snapdir));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("spectrum", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (snapdir.empty() || out.empty())
        return say("lamina spectrum: give the snapshot folder and -o <table.h5> ('lamina spectrum --help')"), 2;
    if (nbins < 0) return say("lamina spectrum: --n-bins is 0 or more"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        const FieldSet fs(snapdir, method, !raw, prefix);
        const int64_t n = fs.grid_n();
        const double box = fs.meta.box_mpc, z = fs.meta.redshift;
        const int bytes = fs.dtype_bytes("density");
        blocks_or_refuse({"the power spectrum needs", n, bytes == 4 ? 4. : 12.}, free_memory_room());      // (the transform is in place)
        std::string cosmo_source;
        const theory::Cosmo c = theory::snapshot_cosmology(fs.root(), &cosmo_source);
        const bool window = !raw && !no_window;          // a cell average carries the cell's window; a point value none
        // delta = density(units='mean') - 1 in the grid's precision, then float32 (power_spectrum's astype)
        // (a float32 grid read as float32 and shifted in place: no double copy beside it)
        const int64_t row = padded_row(n);
        std::vector<float> g;
        if (bytes == 4) {
            g = fs.density_mean_as<float>(row);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(g.size()); i++) g[size_t(i)] = g[size_t(i)] - 1.0f;
        } else {
            const std::vector<double> rho = fs.density_mean();
            large_zeros(g, n * n * row);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n * n; i++)
                for (int64_t l = 0; l < n; l++) g[size_t(i * row + l)] = float(rho[size_t(i * n + l)] - 1.0);
        }
        const std::function<void(const std::vector<double>&, std::vector<double>&, std::vector<double>&)> th =
            [&](const std::vector<double>& k, std::vector<double>& lin, std::vector<double>& nl) {
                lin = theory::linear_pk(k, z, c);
                nl = theory::halofit_pk(k, z, c);
            };
        Spectrum1D s = power_spectrum(g, n, box, nbins, window, no_mode_theory ? nullptr : &th);
        const size_t nb = s.k.size();
        const std::vector<double> plin = at_finite(s.k, [&](const std::vector<double>& k) { return theory::linear_pk(k, z, c); });
        const std::vector<double> pnl = at_finite(s.k, [&](const std::vector<double>& k) { return theory::halofit_pk(k, z, c); });
        if (s.th_lin.empty()) s.th_lin.assign(nb, kNaN), s.th_nl.assign(nb, kNaN);
        std::vector<double> lo68(nb, kNaN), hi68(nb, kNaN), lo95(nb, kNaN), hi95(nb, kNaN);
        for (size_t b = 0; b < nb; b++) {
            const double m = s.modes[b];
            if (!(m > 0)) continue;
            // chi2_interval: P M / chi2.ppf(0.84 | 0.16, M); the Gaussian band chi2.ppf(0.025 | 0.975, M) / M
            // Boost's quantile: scipy's chi2.ppf to the last digit or two; GSL's gsl_cdf_chisq_Pinv gives up (NaN, an
            // abort) on the lower tail near 1e5-1e6 modes, the counts a 1024^3 grid's outer bins hold
            const boost::math::chi_squared chi(m);
            lo68[b] = s.P[b] * m / boost::math::quantile(chi, 0.84);
            hi68[b] = s.P[b] * m / boost::math::quantile(chi, 0.16);
            lo95[b] = boost::math::quantile(chi, 0.025) / m;
            hi95[b] = boost::math::quantile(chi, 0.975) / m;
        }
        const std::vector<double> curve_k = theory::geomspace(s.k_f * 0.5, s.k_ny * 1.5, 300);
        const std::vector<double> wide_k = theory::geomspace(1e-3, 10.0, 400);
        const theory::HalofitScale hs = theory::halofit_scale(z, c);
        say("lamina spectrum: " + fs.root() + ": " + std::to_string(n) + "^3 cells, " + std::to_string(nb) + " k bins" +
            (window ? ", cell window divided out" : "") + "; cosmology: " + cosmo_source);
        TableWriter t(out);
        t.f64("k", s.k);
        t.f64("P", s.P);
        t.f64("P_raw", s.P_raw);
        t.f64("modes", s.modes);
        t.f64("edges", s.edges);
        t.f64("P_linear", plin);
        t.f64("P_halofit", pnl);
        t.f64("P_linear_modes", s.th_lin);
        t.f64("P_halofit_modes", s.th_nl);
        t.f64("P_lo68", lo68);
        t.f64("P_hi68", hi68);
        t.f64("band_lo95", lo95);
        t.f64("band_hi95", hi95);
        t.f64("curve_k", curve_k);
        t.f64("curve_P", theory::linear_pk(curve_k, z, c));
        t.f64("curve_P_halofit", theory::halofit_pk(curve_k, z, c));
        t.f64("wide_k", wide_k);
        t.f64("wide_P", theory::linear_pk(wide_k, z, c));
        t.f64("wide_P_halofit", theory::halofit_pk(wide_k, z, c));
        t.attr("format", kFormat);
        t.attr("snapdir", snapdir);
        t.attr("method", fs.method);
        t.attr("prefix", fs.prefix);
        t.attr("averaged", int64_t(!raw));
        t.attr("window", window ? "cell" : "none");
        t.attr("n_grid", n);
        t.attr("grid_bytes", int64_t(bytes));
        t.attr("box_mpc", box);
        t.attr("redshift", z);
        t.attr("k_f", s.k_f);
        t.attr("k_nyquist", s.k_ny);
        t.attr("n_bins", int64_t(nbins));
        t.attr("growth", theory::growth(z, c));
        theory::write_cosmology(t, c, cosmo_source);
        t.attr("halofit_linear", int64_t(hs.linear));
        t.attr("halofit_k_sigma", hs.k_sigma);
        t.attr("halofit_n_eff", hs.n_eff);
        t.attr("halofit_curvature", hs.curvature);
        t.close();
    } catch (const std::exception& e) {
        say(std::string("lamina spectrum: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
