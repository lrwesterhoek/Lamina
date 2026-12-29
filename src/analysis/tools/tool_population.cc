// lamina population: the void population of one output and its size function, as plot_void_population.py draws
// them (the abundance and size-function arrays, the ratio to the model), against the linear-theory size function
// (theory.h). Its --fixed-r sample (the raw -0.8 radii of the distinct voids, optionally about re-centred centres) is
// what --fixed-r-combine compares across the catalogues of one output at several smoothings: the common complete
// radius range, n(>R) and dn/dlnR with Poisson and sub-cube bootstrap errors, the ratio to the model and the paired
// bootstrap test of the smoothings (fixed_r_statistics). One HDF5 table (-o) each; the script only draws.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <gsl/gsl_cdf.h>
#include <gsl/gsl_eigen.h>
#include <omp.h>

#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../grids/abundance.h"
#include "../base/npstats.h"
#include "../base/sample_stats.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;

void say(const std::string& s) { std::cerr << s << std::endl; }

const std::vector<double> kPct{16, 50, 84};
constexpr double kRatioHalfWidth = 0.25;
// fixed R (plot_void_population.FIXED_R_*)
constexpr double kFixedMinSigma = 3.0, kFixedMinWidth = 1.15, kConsistent = 2.0;
constexpr int kFixedMinCount = 5, kFixedBins = 6, kFixedRadii = 24;

std::vector<double> pick(const std::vector<double>& v, const std::vector<uint8_t>& sel) {
    std::vector<double> o;
    for (size_t i = 0; i < v.size(); i++)
        if (sel[i]) o.push_back(v[i]);
    return o;
}

// np.percentile of the finite values at 16/50/84 (NaN x 3 when none)
std::vector<double> pct_of(const std::vector<double>& x) { return np_nanpercentiles(x, kPct); }

// Measured / model of the voids within exp(+-half) of r0, the model averaged over that window; (ratio, its Poisson
// error, the count)
std::array<double, 3> ratio_at(const std::vector<double>& rv, double box, double r0, double z, const std::string& model,
                               const theory::Cosmo& cosmo) {
    if (!(std::isfinite(r0) && r0 > 0 && std::isfinite(z))) return {NAN, NAN, 0};
    const double h = kRatioHalfWidth;
    int64_t n = 0;
    for (double x : rv)
        if (std::isfinite(x) && x >= r0 * std::exp(-h) && x < r0 * std::exp(h)) n++;
    std::vector<double> grid = np_linspace(-h, h, 41);
    for (double& g : grid) g = r0 * std::exp(g);
    const std::vector<double> th = theory::void_size_function(grid, z, model, cosmo);
    const double thm = np_mean(th.data(), int64_t(th.size()));
    const double v = std::pow(box, 3.0) * 2.0 * h;
    return {double(n) / v / thm, std::sqrt(double(std::max<int64_t>(n, 1))) / v / thm, double(n)};
}

// numpy's std over axis 0 of a (rows, cols) array: the column sums accumulated row by row
std::vector<double> std_axis0(const std::vector<double>& a, size_t rows, size_t cols) {
    std::vector<double> mean(cols, 0.0), ss(cols, 0.0);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) mean[c] += a[r * cols + c];
    for (double& m : mean) m = m / double(rows);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) {
            const double d = a[r * cols + c] - mean[c];
            ss[c] += d * d;
        }
    for (double& s : ss) s = std::sqrt(s / double(rows));
    return ss;
}

// The box cut into nsub^3 sub-cubes, nsub^3 of them drawn with replacement per draw (numpy's default_rng(seed)); per
// draw the bin counts, the counts above each radius and in [edges[0], edges[-1])
struct BootCounts {
    std::vector<double> hist, cum, tot;    // (nboot, nbins), (nboot, nradii), (nboot)
};
BootCounts bootstrap_counts(const std::vector<double>& r, const std::vector<double>& pos, double box,
                            const std::vector<double>& edges, const std::vector<double>& radii, int nsub, int nboot,
                            uint64_t seed) {
    const size_t ncube = size_t(nsub) * nsub * nsub, nb = edges.size() - 1, nr = radii.size();
    std::vector<double> hist(ncube * nb, 0.0), cum(ncube * nr, 0.0), tot(ncube, 0.0);
    for (size_t i = 0; i < r.size(); i++) {
        int64_t ijk[3];
        for (int a = 0; a < 3; a++) {
            const double f = std::floor(np_mod(pos[i * 3 + a], box) / box * nsub);
            ijk[a] = std::clamp<int64_t>(int64_t(f), 0, nsub - 1);
        }
        const size_t c = size_t((ijk[0] * nsub + ijk[1]) * nsub + ijk[2]);
        const double x = r[i];
        if (x < edges.back()) {
            const std::vector<int64_t> h = figstats::histogram({x}, edges);
            for (size_t j = 0; j < nb; j++) hist[c * nb + j] += double(h[j]);
        }
        for (size_t j = 0; j < nr; j++) cum[c * nr + j] += x > radii[j];
        tot[c] += x >= edges.front() && x < edges.back();
    }
    NumpyRng rng(seed);
    std::vector<int64_t> draws;
    rng.below(int64_t(ncube), int64_t(nboot) * int64_t(ncube), draws);
    BootCounts b;
    b.hist.assign(size_t(nboot) * nb, 0.0);
    b.cum.assign(size_t(nboot) * nr, 0.0);
    b.tot.assign(size_t(nboot), 0.0);
    std::vector<double> mult(ncube);
    for (size_t d = 0; d < size_t(nboot); d++) {
        std::fill(mult.begin(), mult.end(), 0.0);
        for (size_t t = 0; t < ncube; t++) mult[size_t(draws[d * ncube + t])] += 1.0;
        for (size_t c = 0; c < ncube; c++) {          // integer sums: exact in any order (numpy's mult @ hist)
            if (mult[c] == 0.0) continue;
            for (size_t j = 0; j < nb; j++) b.hist[d * nb + j] += mult[c] * hist[c * nb + j];
            for (size_t j = 0; j < nr; j++) b.cum[d * nr + j] += mult[c] * cum[c * nr + j];
            b.tot[d] += mult[c] * tot[c];
        }
    }
    return b;
}

// (chi^2 for n - 1 dof, the largest pairwise difference in sigma) of the ratios against their paired bootstrap draws
// (n, nboot)
std::array<double, 2> paired_difference_test(const std::vector<double>& rat, const std::vector<double>& boot, size_t nboot) {
    const size_t n = rat.size();
    if (n < 2) return {0.0, 0.0};
    double amax = 0;
    for (double v : rat) amax = std::max(amax, std::fabs(v));
    const double tol = 1e-9 * std::max(amax, 1e-300);
    auto sig = [&](double d, double var) {
        return std::fabs(d) <= tol ? 0.0 : (var > tol * tol ? std::fabs(d) / std::sqrt(var) : INFINITY);
    };
    const size_t m = n - 1;
    std::vector<double> d(m), db(m * nboot), mean(m);
    for (size_t k = 0; k < m; k++) {
        d[k] = rat[k + 1] - rat[0];
        for (size_t t = 0; t < nboot; t++) db[k * nboot + t] = boot[(k + 1) * nboot + t] - boot[t];
        mean[k] = np_mean(db.data() + k * nboot, int64_t(nboot));
    }
    // np.cov(db): rows are the variables, ddof 1
    gsl_matrix* cov = gsl_matrix_alloc(m, m);
    for (size_t a = 0; a < m; a++)
        for (size_t b2 = 0; b2 < m; b2++) {
            double s = 0;
            for (size_t t = 0; t < nboot; t++) s += (db[a * nboot + t] - mean[a]) * (db[b2 * nboot + t] - mean[b2]);
            gsl_matrix_set(cov, a, b2, s * (1.0 / double(nboot - 1)));     // np.cov: c *= 1 / (N - 1)
        }
    gsl_vector* lam = gsl_vector_alloc(m);
    gsl_matrix* vec = gsl_matrix_alloc(m, m);
    gsl_eigen_symmv_workspace* w = gsl_eigen_symmv_alloc(m);
    gsl_eigen_symmv(cov, lam, vec, w);
    gsl_eigen_symmv_free(w);
    double chi2 = 0.0;
    for (size_t e = 0; e < m; e++) {
        double pr = 0;
        for (size_t a = 0; a < m; a++) pr += gsl_matrix_get(vec, a, e) * d[a];
        const double s = sig(pr, gsl_vector_get(lam, e));
        chi2 = std::isfinite(s) ? chi2 + s * s : INFINITY;
        if (!std::isfinite(chi2)) break;
    }
    gsl_matrix_free(cov);
    gsl_matrix_free(vec);
    gsl_vector_free(lam);
    double pair = 0.0;
    for (size_t k = 0; k < n; k++)
        for (size_t j = 0; j < k; j++) {
            std::vector<double> diff(nboot);
            for (size_t t = 0; t < nboot; t++) diff[t] = boot[k * nboot + t] - boot[j * nboot + t];
            pair = std::max(pair, sig(rat[k] - rat[j], np_var(diff, 1)));
        }
    return {chi2, pair};
}

// one output's fixed-R sample, read back from its table
struct FixedSample {
    std::string file;
    double sigma_mpc = NAN, box_mpc = NAN, redshift = NAN;
    theory::Cosmo cosmo;                         // the snapshot header's, as the table records it
    std::string cosmo_source = "planck2015";
    std::vector<double> r, pos;
    int64_t n_resolved = 0, n_never_below = 0, n_capped = 0;
};

FixedSample read_fixed(const std::string& path) {
    const TableReader t(path);
    if (!t.has("fixed_r_r_mpc"))
        throw std::runtime_error(path + ": not a lamina population table with a --fixed-r sample");
    FixedSample s;
    s.file = path;
    s.sigma_mpc = t.attr_f64("sigma_mpc");
    s.box_mpc = t.attr_f64("box_mpc");
    s.redshift = t.attr_f64("redshift");
    s.cosmo = theory::read_cosmology(t, &s.cosmo_source);
    s.r = t.f64("fixed_r_r_mpc");
    s.pos = t.f64("fixed_r_pos_mpc");
    s.n_resolved = t.attr_i64("fixed_r_n_resolved");
    s.n_never_below = t.attr_i64("fixed_r_n_never_below");
    s.n_capped = t.attr_i64("fixed_r_n_capped");
    return s;
}

// The radii every sample is complete over, from 'lo' to the smallest radius with kFixedMinCount voids at or above
// it; NaN when there are none
std::array<double, 2> common_range(const std::vector<FixedSample>& have, double lo) {
    double top = INFINITY;
    for (const auto& h : have) {
        std::vector<double> r;
        for (double x : h.r)
            if (std::isfinite(x)) r.push_back(x);
        std::sort(r.begin(), r.end());
        top = std::min(top, r.size() >= size_t(kFixedMinCount) ? r[r.size() - kFixedMinCount] : -INFINITY);
    }
    const double hi = std::min(top, 0.45 * have[0].box_mpc);
    if (hi < kFixedMinWidth * lo) return {NAN, NAN};
    return {lo, hi};
}

// the bins and radii the samples are compared in, with the model's size function there
struct FixedBins {
    double lo = 0, hi = 0, box = 0, vol = 0;             // Mpc, Mpc^3
    std::vector<double> edges, radii, mid, dln;
    std::vector<double> th_bin, th_cum;
    double th_tot = 0;
};

FixedBins fixed_bins(double lo, double hi, const FixedSample& first, const std::string& model) {
    FixedBins b;
    b.lo = lo;
    b.hi = hi;
    b.box = first.box_mpc;
    b.vol = std::pow(b.box, 3.0);
    b.edges = theory::geomspace(lo, hi, kFixedBins + 1);
    b.radii = theory::geomspace(lo, hi, kFixedRadii);
    for (size_t i = 0; i + 1 < b.edges.size(); i++) {
        b.mid.push_back(std::sqrt(b.edges[i + 1] * b.edges[i]));
        b.dln.push_back(std::log(b.edges[i + 1] / b.edges[i]));
    }
    b.th_bin = theory::void_dn_dlnr_binned(b.edges, first.redshift, model, 21, first.cosmo);
    b.th_cum = theory::void_cumulative(b.radii, first.redshift, model, first.cosmo);
    b.th_tot = theory::void_number_between(lo, hi, first.redshift, model, 81, first.cosmo);
    return b;
}

// the k samples in those bins
struct Compared {
    std::map<std::string, std::vector<double>> per2;     // (k, bins) or (k, radii)
    std::map<std::string, std::vector<double>> per1;     // (k)
    std::vector<int64_t> count_cum, count_bin, n_total, n_distinct, n_resolved, n_never, n_capped;
    std::vector<double> boot_ratio;                      // (k, nboot)
};

Compared compare(const std::vector<FixedSample>& have, const FixedBins& b, int nsub, int nboot, uint64_t seed) {
    Compared c;
    const size_t nb = b.mid.size(), nr = b.radii.size();
    for (const auto& h : have) {
        const Abundance ac = void_abundance(h.r, b.box, b.radii);
        std::vector<double> below;
        for (double x : h.r)
            if (x < b.hi) below.push_back(x);
        const Abundance ad = void_dn_dlnr(below, b.box, b.edges);
        const BootCounts bs = bootstrap_counts(h.r, h.pos, b.box, b.edges, b.radii, nsub, nboot, seed);
        int64_t nt = 0;
        for (double x : h.r) nt += x >= b.lo && x < b.hi;
        const std::vector<double> sd_cum = std_axis0(bs.cum, size_t(nboot), nr), sd_hist = std_axis0(bs.hist, size_t(nboot), nb);
        const double sd_tot = np_std(bs.tot, 0);
        for (size_t j = 0; j < nr; j++) {
            c.per2["n_cum"].push_back(ac.n[j]);
            c.per2["n_cum_err"].push_back(ac.err[j]);
            c.per2["n_cum_boot"].push_back(sd_cum[j] / b.vol);
            c.count_cum.push_back(ac.count[j]);
        }
        for (size_t j = 0; j < nb; j++) {
            const double boot = sd_hist[j] / (b.vol * b.dln[j]);
            c.per2["dn_dlnr"].push_back(ad.n[j]);
            c.per2["dn_dlnr_err"].push_back(ad.err[j]);
            c.per2["dn_dlnr_boot"].push_back(boot);
            c.per2["ratio_bin"].push_back(ad.n[j] / b.th_bin[j]);
            c.per2["ratio_bin_err"].push_back(ad.err[j] / b.th_bin[j]);
            c.per2["ratio_bin_boot"].push_back(boot / b.th_bin[j]);
            c.count_bin.push_back(ad.count[j]);
        }
        const double expect = b.vol * b.th_tot;
        c.per1["n_expected"].push_back(expect);
        c.per1["ratio"].push_back(double(nt) / expect);
        c.per1["ratio_err"].push_back(std::sqrt(double(std::max<int64_t>(nt, 1))) / expect);
        c.per1["ratio_boot"].push_back(sd_tot / expect);
        c.n_total.push_back(nt);
        c.n_distinct.push_back(int64_t(h.r.size()));
        c.n_resolved.push_back(h.n_resolved);
        c.n_never.push_back(h.n_never_below);
        c.n_capped.push_back(h.n_capped);
        for (double t : bs.tot) c.boot_ratio.push_back(t / expect);
    }
    return c;
}

void write_compared(TableWriter& tw, const FixedBins& b, const Compared& c, int nboot) {
    const hsize_t k = c.n_total.size();
    tw.f64("edges_mpc", b.edges);
    tw.f64("mid_mpc", b.mid);
    tw.f64("radii_mpc", b.radii);
    tw.f64("theory_dn_dlnr", b.th_bin);
    tw.f64("theory_n_cum", b.th_cum);
    tw.attr("theory_total", b.th_tot);
    for (const auto& [name, v] : c.per2) tw.f64(name, v, {k, hsize_t(v.size()) / k});
    tw.i64("count_cum", c.count_cum, {k, hsize_t(b.radii.size())});
    tw.i64("count_bin", c.count_bin, {k, hsize_t(b.mid.size())});
    for (const auto& [name, v] : c.per1) tw.f64(name, v);
    tw.i64("n_total", c.n_total);
    tw.i64("n_distinct", c.n_distinct);
    tw.i64("n_resolved", c.n_resolved);
    tw.i64("n_never_below", c.n_never);
    tw.i64("n_capped", c.n_capped);
    tw.f64("boot_ratio", c.boot_ratio, {k, hsize_t(nboot)});
}

// do the samples' ratios to the model agree with each other and with 1? returns their mean
double write_agreement(TableWriter& tw, const Compared& c, int nboot) {
    const std::vector<double>& rat = c.per1.at("ratio");
    const size_t k = rat.size();
    std::vector<double> errs, terms;
    for (size_t i = 0; i < k; i++) errs.push_back(std::max(c.per1.at("ratio_err")[i], c.per1.at("ratio_boot")[i]));
    const double rmean = np_mean(rat.data(), int64_t(k));
    bool consistent = true;
    for (size_t i = 0; i < k; i++) {
        const double e = std::max(errs[i], 1e-300);
        terms.push_back((rat[i] - rmean) * (rat[i] - rmean) / (e * e));
        consistent = consistent && std::fabs(rat[i] - 1.0) <= kConsistent * errs[i];
    }
    const double chi2_95 = k > 1 ? gsl_cdf_chisq_Pinv(0.95, double(k - 1)) : INFINITY;
    const std::array<double, 2> paired = paired_difference_test(rat, c.boot_ratio, size_t(nboot));
    tw.attr("ratio_mean", rmean);
    tw.attr("ratio_scatter", k > 1 ? np_std(rat, 0) : 0.0);
    tw.attr("ratio_err_typical", np_median(errs));
    tw.attr("consistent", consistent);
    tw.attr("chi2", pairwise_sum<double>(terms.data(), int64_t(k)));
    tw.attr("chi2_95", chi2_95);
    tw.attr("paired_chi2", paired[0]);
    tw.attr("paired_max_sigma", paired[1]);
    tw.attr("converged", paired[0] <= chi2_95);
    tw.attr("too_few", *std::min_element(c.n_total.begin(), c.n_total.end()) < kFixedMinCount);
    return rmean;
}

int combine(const std::vector<std::string>& files, const std::string& out, const std::vector<double>& r_range,
            const std::string& model, int nsub, int nboot, uint64_t seed) {
    std::vector<FixedSample> have;
    for (const auto& f : files) have.push_back(read_fixed(f));
    const double box = have[0].box_mpc, z = have[0].redshift;
    std::vector<double> sig;
    for (const auto& h : have) {
        if (std::fabs(h.box_mpc - box) > 1e-9 * box)
            return say("lamina population: --fixed-r-combine takes the tables of ONE output (box " + fmt_g(box) + " vs " +
                       fmt_g(h.box_mpc) + " Mpc in " + h.file + ")"), 2;
        sig.push_back(h.sigma_mpc);
    }
    double smax = 0;
    for (const double s : sig) smax = std::max(smax, s);
    const double lo0 = r_range.empty() ? kFixedMinSigma * smax : r_range[0];
    auto [lo, hi] = r_range.empty() ? common_range(have, lo0) : std::array<double, 2>{r_range[0], r_range[1]};
    if (!(std::isfinite(lo) && std::isfinite(hi) && hi > lo)) lo = hi = NAN;
    std::vector<int64_t> above;
    for (const auto& h : have) above.push_back(std::count_if(h.r.begin(), h.r.end(), [&](double x) { return x >= lo0; }));

    TableWriter tw(out);
    tw.attr("format", "lamina-void-population-fixed-r-1");
    tw.attr_strings("tables", files);
    tw.attr("model", model);
    tw.attr("redshift", z);
    theory::write_cosmology(tw, have[0].cosmo, have[0].cosmo_source);
    tw.attr("box_mpc", box);
    tw.attr("r_lo", lo);
    tw.attr("r_hi", hi);
    tw.attr("lo0", lo0);
    tw.attr("nsub", int64_t(nsub));
    tw.attr("nboot", int64_t(nboot));
    tw.attr("seed", int64_t(seed));
    tw.attr("min_sigma", kFixedMinSigma);
    tw.attr("min_count", int64_t(kFixedMinCount));
    tw.attr("min_width", kFixedMinWidth);
    tw.attr("given_range", !r_range.empty());
    tw.f64("sigma_mpc", sig);
    tw.i64("n_above_lo", above);
    const bool empty = !std::isfinite(lo) || !std::isfinite(z);
    tw.attr("empty", empty);
    if (empty) {
        tw.close();
        say("lamina population: no common complete range" + std::string(std::isfinite(z) ? "" : " (no redshift)") + " -> " + out);
        return 0;
    }
    const FixedBins bins = fixed_bins(lo, hi, have[0], model);
    const Compared c = compare(have, bins, nsub, nboot, seed);
    write_compared(tw, bins, c, nboot);
    const double rmean = write_agreement(tw, c, nboot);
    tw.close();
    say("lamina population: fixed R " + fmt_g(lo, 4) + "-" + fmt_g(hi, 4) + " Mpc over " + std::to_string(have.size()) +
        " catalogues, measured/" + model + " " + fmt_g(rmean, 3) + " -> " + out);
    return 0;
}

// (median, lo, hi) of the finite values with the 16-84% interval of the median over n_boot resamples
// (np.random.default_rng(seed).integers(0, n, size=(n_boot, n)) rows); NaNs for none.
std::vector<double> median_ci(const std::vector<double>& v, int64_t n_boot, uint64_t seed) {
    std::vector<double> x;
    for (double a : v)
        if (std::isfinite(a)) x.push_back(a);
    if (x.empty()) return {NAN, NAN, NAN};
    NumpyRng rng(seed);
    std::vector<double> meds = bootstrap(x, std::max<int64_t>(n_boot, 1), rng, np_median);
    const std::vector<double> q = np_percentiles(meds, {16.0, 84.0});
    return {np_median(x), q[0], q[1]};
}

// what a person asks for
struct Options {
    std::string path, out, estimator, size_rv = "delta08", model = "vdn", distinct = "catalogue";
    double box_mpc = 0;
    bool keep_overlaps = false, fixed_r = false, recentre = false;
    int threads = 0, nsub = 3, nboot = 500;
    int64_t seed = 20261011, shape_boot = 0, shape_seed = 0;
    bool grf = false;
    double grf_z = NAN;
    bool grf_z_given = false;                    // else the snapshot header's
    std::vector<std::string> combine_files;
    std::vector<double> r_range;
    CatalogueOptions cat;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina population <output> -o <table.h5> [options]\n"
        "lamina population --fixed-r-combine <table.h5>... -o <table.h5> [--range LO HI]\n\n"
        "The voids of one output counted and measured: samples, sizes, shapes, n(>R), dn/dlnR and a model of the size "
        "function. --fixed-r adds the raw -0.8 radii; --fixed-r-combine compares those of several smoothings.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("size-rv", po::value(&o.size_rv), "the size function's radius: delta08 (default), crossing, ridge or delta08raw")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "count every resolved void with a radius, not only the distinct ones")
        ("shape-boot", po::value(&o.shape_boot), "also the medians of e and p, from this many bootstrap resamples")
        ("shape-seed", po::value(&o.shape_seed), "with --shape-boot: e's random seed (p's is one more; default 0)")
        ("grf", po::bool_switch(&o.grf), "also what a Gaussian random field gives for e and p")
        ("grf-redshift", po::value(&o.grf_z), "with --grf: the redshift of sigma_0 (default: the snapshot header's)")
        ("model", po::value(&o.model), "the size function's model: vdn (default) or svdw")
        ("fixed-r", po::bool_switch(&o.fixed_r), "also the fixed-R sample: raw -0.8 radii and centres of the distinct voids")
        ("recentre", po::bool_switch(&o.recentre), "fixed R: centres at the raw density's minimum near each void")
        ("distinct", po::value(&o.distinct), "fixed R: catalogue (default, the deepest void of a region) or raw (the largest "
                                             "sphere)")
        ("fixed-r-combine", po::value(&o.combine_files)->multitoken(), "TABLES: compare the --fixed-r samples of one output at "
                                                                       "several smoothings")
        ("range", po::value(&o.r_range)->multitoken(), "LO HI: --fixed-r-combine's radii in Mpc (default: the common complete "
                                                       "range)")
        ("nsub", po::value(&o.nsub), "with --fixed-r-combine: the bootstrap's sub-cubes per side (default 3)")
        ("n-boot", po::value(&o.nboot), "with --fixed-r-combine: bootstrap draws (default 500)")
        ("seed", po::value(&o.seed), "with --fixed-r-combine: the bootstrap's random seed (default 20261011)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.out.empty() || o.path.empty() == o.combine_files.empty())
        return "give the output (or --fixed-r-combine TABLES) and -o <table.h5> ('lamina population --help')";
    if (o.model != "vdn" && o.model != "svdw") return "--model must be vdn or svdw";
    if (o.size_rv != "delta08" && o.size_rv != "crossing" && o.size_rv != "ridge" && o.size_rv != "delta08raw")
        return "--size-rv must be delta08, crossing, ridge or delta08raw";
    if (o.distinct != "catalogue" && o.distinct != "raw") return "--distinct must be catalogue or raw";
    if (!o.r_range.empty() && (o.r_range.size() != 2 || !(o.r_range[1] > o.r_range[0]) || !(o.r_range[0] > 0)))
        return "--range takes two increasing positive numbers, LO HI in Mpc";
    if (o.nsub < 1 || o.nboot < 2) return "--nsub must be positive and --n-boot at least 2";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (!o.r_range.empty() && o.combine_files.empty()) return "--range goes with --fixed-r-combine";
    return "";
}

int64_t count(const std::vector<uint8_t>& m) {
    int64_t c = 0;
    for (const uint8_t x : m) c += x;
    return c;
}

// the voids of one output with their samples
struct Population {
    OutputInput in;
    CatalogueResult cr;
    double cell = 0, box = 0, sig = 0;           // Mpc; sig: the smoothing, at least a cell
    std::string cosmo_source;
    theory::Cosmo cosmo;
    std::vector<double> e, p, delta, r_eff, r_v, raw_mpc;      // of every void
    std::vector<uint8_t> valid, resolved, deep;
    VoidSample counted;                          // the distinct voids with an R_v
};

Population load(const Options& o) {
    Population v;
    v.in = find_output(o.path, o.ov);
    if (v.in.dim != 3 || !v.in.frame.periodic) throw Refused(v.in.root + ": the population needs a periodic 3D box");
    v.cr = catalogue_for(v.in, o.cat, "lamina population", say);
    const VoidCatalogue& cat = v.cr.cat;
    const size_t nv = cat.size();
    if (o.fixed_r && cat.raw_r_cells.empty())
        throw Refused(v.cr.file + " has no raw radii (built with --no-raw): no fixed-R sample");
    v.cell = cat.frame.cell_mpc;
    v.box = cat.frame.box_mpc();
    v.sig = std::max(cat.settings.sigma_cells, 1.0) * v.cell;
    v.cosmo = theory::snapshot_cosmology(v.in.root, &v.cosmo_source);
    for (std::vector<double>* x : {&v.e, &v.p, &v.delta}) x->resize(nv);
    for (std::vector<uint8_t>* x : {&v.valid, &v.resolved, &v.deep}) x->resize(nv);
    for (size_t i = 0; i < nv; i++) {
        v.e[i] = cat.bbks[i][0];
        v.p[i] = cat.bbks[i][1];
        v.delta[i] = double(cat.delta_values[i]);
        v.valid[i] = std::isfinite(v.e[i]) && std::isfinite(v.p[i]) && v.e[i] >= 0 && std::fabs(v.p[i]) <= v.e[i];
        v.resolved[i] = cat.well_resolved[i];
        v.deep[i] = v.resolved[i] && cat.deep[i];
    }
    v.r_eff = r_eff_mpc_of(cat);
    v.r_v = r_v_mpc_of(cat, "crossing");
    v.counted = void_sample(cat, v.r_v, false, o.keep_overlaps);
    v.raw_mpc.assign(nv, NAN);
    if (!cat.raw_r_cells.empty())
        for (size_t i = 0; i < nv; i++) v.raw_mpc[i] = cat.raw_r_cells[i] * v.cell;
    return v;
}

// the radius the size function counts by, and the counted voids that have it
struct SizeRadius {
    std::string definition;
    std::vector<double> r, sample;               // of every void; of the distinct ones that have one
    int64_t n_defined = 0, n_never_below = 0, n_capped = 0;
};

SizeRadius size_radius(const Options& o, const Population& v) {
    SizeRadius s;
    const VoidCatalogue& cat = v.cr.cat;
    const std::string& want = o.size_rv;
    if (want == "delta08raw" && !cat.raw_r_cells.empty()) {
        s.r = v.raw_mpc;
        s.definition = want;
    } else if ((want == "delta08" && !cat.r_v_delta08_cells.empty()) || (want == "ridge" && !cat.r_v_ridge_cells.empty())) {
        s.r = r_v_mpc_of(cat, want);
        s.definition = want;
    } else {
        s.r = v.r_v;
        s.definition = "crossing";
    }
    s.sample = void_sample(cat, s.r, false, o.keep_overlaps).r;
    for (const int64_t row : v.counted.rows) {
        const size_t i = size_t(row);
        s.n_defined += std::isfinite(s.r[i]);
        if (s.definition != "delta08raw") continue;
        s.n_never_below += cat.raw_never_below[i];
        s.n_capped += cat.raw_capped[i];
    }
    return s;
}

using Centres = std::vector<std::array<double, 3>>;            // in cells

// raw_sphere_distinct: the largest sphere first, none overlapping one already kept (periodic)
std::vector<uint8_t> raw_sphere_distinct(const std::vector<uint8_t>& resolved, const std::vector<double>& r, const Centres& centres,
                                         double cell, double n) {
    const size_t nv = r.size();
    std::vector<uint8_t> sel(nv, 0);
    std::vector<size_t> rows;
    std::vector<double> rc(nv);
    for (size_t i = 0; i < nv; i++) {
        rc[i] = r[i] / cell;
        if (resolved[i] && std::isfinite(rc[i])) rows.push_back(i);
    }
    std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t b2) { return -rc[a] < -rc[b2]; });
    std::vector<size_t> kept;
    for (size_t i : rows) {
        bool hit = false;
        for (size_t j : kept) {
            double ss = 0;
            for (int a = 0; a < 3; a++) {
                double d = centres[i][size_t(a)] - centres[j][size_t(a)];
                d -= n * std::nearbyint(d / n);
                ss += d * d;
            }
            if (ss < (rc[j] + rc[i]) * (rc[j] + rc[i])) {
                hit = true;
                break;
            }
        }
        if (hit) continue;
        sel[i] = 1;
        kept.push_back(i);
    }
    return sel;
}

// The distinct voids of the catalogue; two minima re-centred onto one raw minimum count once, the deeper kept, and the
// others are counted in 'n_dup'.
std::vector<uint8_t> catalogue_distinct(const Population& v, const std::vector<double>& r, bool recentre, int64_t& n_dup) {
    const VoidCatalogue& cat = v.cr.cat;
    std::vector<uint8_t> sel(r.size(), 0);
    std::vector<int64_t> rows = void_sample(cat, r, false, false).rows;
    if (recentre)
        std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) { return v.delta[size_t(a)] < v.delta[size_t(b)]; });
    std::set<Cell> seen;
    for (int64_t i : rows) {
        if (recentre && !seen.insert(cat.rc_coords[size_t(i)]).second) n_dup++;
        else sel[size_t(i)] = 1;
    }
    return sel;
}

// the fixed-R sample (plot_void_population.fixed_r_samples): raw -0.8 radii of the distinct voids
struct FixedR {
    std::vector<double> r, pos;                  // Mpc, (n) and (n, 3)
    std::vector<double> offset_cells, offset_sigma, r0;        // re-centred: how far, and the radius without
    int64_t n_never_below = 0, n_capped = 0, n_dup = 0;        // of the resolved voids
};

FixedR fixed_r_sample(const Options& o, const Population& v) {
    FixedR f;
    const VoidCatalogue& cat = v.cr.cat;
    const size_t nv = cat.size();
    std::vector<double> r(nv);
    Centres centres(nv);
    for (size_t i = 0; i < nv; i++) {
        r[i] = o.recentre ? cat.rc_r_cells[i] * v.cell : v.raw_mpc[i];
        const Cell& c = o.recentre ? cat.rc_coords[i] : cat.coords[i];
        centres[i] = {double(c[0]), double(c[1]), double(c[2])};
    }
    const std::vector<uint8_t> sel = o.distinct == "raw" ? raw_sphere_distinct(v.resolved, r, centres, v.cell, double(cat.frame.n))
                                                         : catalogue_distinct(v, r, o.recentre, f.n_dup);
    for (size_t i = 0; i < nv; i++) {
        if (!sel[i]) continue;
        f.r.push_back(r[i]);
        for (int a = 0; a < 3; a++) f.pos.push_back((centres[i][size_t(a)] + 0.5) * v.cell);
        if (o.recentre) {
            f.offset_cells.push_back(cat.rc_offset_cells[i]);
            f.offset_sigma.push_back(cat.rc_offset_cells[i] * v.cell / v.sig);
            f.r0.push_back(v.raw_mpc[i]);
        }
    }
    for (size_t i = 0; i < nv; i++)
        if (v.resolved[i]) {
            f.n_never_below += o.recentre ? cat.rc_never_below[i] : cat.raw_never_below[i];
            f.n_capped += o.recentre ? cat.rc_capped[i] : cat.raw_capped[i];
        }
    return f;
}

void write_source(TableWriter& tw, const Options& o, const Population& v, const SizeRadius& sf) {
    const VoidCatalogue& cat = v.cr.cat;
    const size_t nv = cat.size();
    const int64_t n_counted = int64_t(v.counted.rows.size());
    const int64_t n_rv_all = std::count_if(v.r_v.begin(), v.r_v.end(), [](double x) { return std::isfinite(x); });
    tw.attr("format", "lamina-void-population-1");
    tw.attr("output", v.in.root);
    tw.attr("catalogue", v.cr.file);
    tw.attr("rules", rules_name(o.cat));
    tw.attr("gate", void_gate(o.cat));
    tw.attr("distinct", !o.keep_overlaps);
    tw.attr("sigma_mpc", v.sig);
    tw.attr("sigma_cells", cat.settings.sigma_cells);
    tw.attr("footprint_cells", int64_t(cat.settings.footprint));
    tw.attr("cell_mpc", v.cell);
    tw.attr("box_mpc", v.box);
    tw.attr("n_grid", cat.frame.n);
    tw.attr("catalogue_coarsen", int64_t(v.cr.k));
    tw.attr("redshift", v.in.redshift);
    theory::write_cosmology(tw, v.cosmo, v.cosmo_source);
    tw.attr("method", v.in.method);
    tw.attr("prefix", v.in.prefix);
    tw.attr("snap", v.in.snap);
    tw.attr("deep_threshold", cat.settings.deep_threshold);
    tw.attr("min_axis_mpc", cat.settings.min_axis_cells * v.cell);
    tw.attr("max_axis_mpc", std::min(cat.settings.max_axis_sigma * v.sig, cat.settings.max_axis_box_frac * v.box));
    tw.attr("max_axis_ratio", cat.settings.max_axis_ratio);
    tw.attr("model", o.model);
    tw.attr("size_rv", o.size_rv);
    tw.attr("rv_sf_definition", sf.definition);
    tw.attr("n_total", int64_t(nv));
    tw.attr("n_bbks", count(v.valid));
    tw.attr("n_resolved", count(v.resolved));
    tw.attr("n_deep", count(v.deep));
    tw.attr("n_counted", n_counted);
    tw.attr("n_no_rv", v.counted.n_no_radius);
    tw.attr("n_overlapping", v.counted.n_overlapping);
    tw.attr("n_rv_all", n_rv_all);
    // the figures' densities per Mpc^3 (Poisson error of the distinct count) and the resolved fraction
    const double vol = std::pow(v.box, 3.0);          // Python's box ** 3
    const int64_t nt = int64_t(nv), nr = count(v.resolved);
    tw.attr("resolved_fraction", double(nr) / double(std::max<int64_t>(nt, 1)));
    tw.attr("counted_per_mpc3", double(n_counted) / vol);
    tw.attr("counted_per_mpc3_err", std::sqrt(double(n_counted)) / vol);
    tw.attr("total_per_mpc3", double(nt) / vol);
    tw.attr("rv_all_per_mpc3", double(n_rv_all) / vol);
    tw.attr("n_sf", int64_t(sf.sample.size()));
    tw.attr("frac_sf_defined", n_counted ? double(sf.n_defined) / double(n_counted) : NAN);
    tw.attr("n_sf_never_below", sf.n_never_below);
    tw.attr("n_sf_capped", sf.n_capped);
}

// the samples the distribution and abundance figures draw, with their percentiles
void write_samples(TableWriter& tw, const Population& v, const SizeRadius& sf) {
    const size_t nv = v.delta.size();
    std::vector<uint8_t> reff_ok(nv);
    for (size_t i = 0; i < nv; i++) reff_ok[i] = v.resolved[i] && std::isfinite(v.r_eff[i]);
    std::vector<double> delta_counted;
    for (const int64_t row : v.counted.rows) delta_counted.push_back(v.delta[size_t(row)]);
    tw.f64("r_eff_pct", pct_of(pick(v.r_eff, v.resolved)));
    tw.f64("r_v_pct", pct_of(v.counted.r));
    tw.f64("e_pct", pct_of(pick(v.e, v.valid)));
    tw.f64("p_pct", pct_of(pick(v.p, v.valid)));
    tw.f64("delta_pct", pct_of(v.delta));
    tw.f64("r_eff", pick(v.r_eff, reff_ok));
    tw.f64("delta_resolved", pick(v.delta, reff_ok));
    tw.f64("r_v", v.counted.r);
    tw.f64("delta_counted", delta_counted);
    tw.f64("e", pick(v.e, v.valid));
    tw.f64("p", pick(v.p, v.valid));
    tw.f64("delta_valid", pick(v.delta, v.valid));
    tw.f64("r_v_sf", sf.sample);
    tw.f64("delta", v.delta);
}

// The Gaussian-field shape parameters: nu = -delta_min / sigma_0(z) of the BBKS-valid minima, gamma of the linear
// spectrum smoothed with the catalogue's sigma; NaN without a redshift
void write_grf_shapes(TableWriter& tw, const Population& v, double zg) {
    const double sig_mpc = v.cr.cat.settings.sigma_cells * v.cell;
    const double gamma = theory::bbks_gamma(sig_mpc, v.cosmo)[0];
    std::vector<double> nan3{NAN, NAN, NAN}, ge = nan3, gp = nan3, pdf_x, pdf_e;
    if (std::isfinite(zg)) {
        const double s0 = theory::spectral_moments(sig_mpc, zg, v.cosmo)[0];
        std::vector<double> nu = pick(v.delta, v.valid);
        for (double& x : nu) x = -x / s0;
        const theory::ShapePercentiles q = theory::minima_shape_percentiles({16, 50, 84}, &nu, gamma);
        ge = q.e, gp = q.p;
        const theory::ShapePdf pdf = theory::minima_shape_pdf(&nu, gamma);
        pdf_x = pdf.e, pdf_e = pdf.pdf_e;
    }
    tw.f64("grf_heights_e_pct", ge);              // (over all minima: grf_e_pct, grf_p_pct, below)
    tw.f64("grf_heights_p_pct", gp);
    tw.f64("grf_pdf_e_x", pdf_x);
    tw.f64("grf_pdf_e", pdf_e);
    tw.attr("grf_gamma", gamma);
    tw.attr("grf_redshift", zg);
    tw.attr("grf_sigma_mpc", sig_mpc);
}

// n(>R_v) and dn/dlnR_v of the distinct voids (the abundance figure) and of the size function's radius
void write_abundances(TableWriter& tw, const std::vector<double>& counted, const std::vector<double>& sf, double box,
                      const std::vector<double>& radii, const std::vector<double>& edges) {
    tw.f64("radii_mpc", radii);
    tw.f64("edges_mpc", edges);
    for (const auto& [pre, sample] : {std::pair<std::string, const std::vector<double>*>{"abundance", &counted}, {"sf", &sf}}) {
        const Abundance ac = void_abundance(*sample, box, radii), ad = void_dn_dlnr(*sample, box, edges);
        tw.f64(pre + "_n_cum", ac.n);
        tw.f64(pre + "_n_cum_err", ac.err);
        tw.i64(pre + "_count_cum", ac.count);
        tw.f64(pre + "_dn_dlnr", ad.n);
        tw.f64(pre + "_dn_dlnr_err", ad.err);
        tw.i64(pre + "_count_bin", ad.count);
    }
}

// the model's size function beside the measured one
void write_theory(TableWriter& tw, const Population& v, const std::string& model, const std::vector<double>& sample,
                  const std::vector<double>& radii, const std::vector<double>& edges) {
    const double z = v.in.redshift;
    const std::vector<double> fine = theory::geomspace(0.3 * v.sig, 30.0 * v.sig, 200);
    tw.f64("sf_theory_r_mpc", fine);
    tw.f64("sf_theory_dn_dlnr", theory::void_size_function(fine, z, model, v.cosmo));
    tw.f64("sf_theory_n_cum", theory::void_cumulative(radii, z, model, v.cosmo));
    const std::vector<double> th_mid = theory::void_dn_dlnr_binned(edges, z, model, 21, v.cosmo);
    const Abundance ad = void_dn_dlnr(sample, v.box, edges);
    std::vector<double> rr, re;
    for (size_t i = 0; i < th_mid.size(); i++) {
        rr.push_back(ad.n[i] / th_mid[i]);
        re.push_back(ad.err[i] / th_mid[i]);
    }
    tw.f64("sf_theory_dn_dlnr_binned", th_mid);
    tw.f64("sf_ratio_bin", rr);
    tw.f64("sf_ratio_bin_err", re);
}

// the re-centring in numbers: median offset (np.median: NaN if any is), median R/R0 over the finite ratios, the share whose
// radius grew, how many had no R0
void write_recentring(TableWriter& tw, const FixedR& f, double cell, double sig) {
    tw.f64("fixed_r_rc_offset_cells", f.offset_cells);
    tw.f64("fixed_r_rc_offset_sigma", f.offset_sigma);
    tw.f64("fixed_r_rc_r0_mpc", f.r0);
    auto median_all = [](std::vector<double> v) {
        for (double x : v)
            if (std::isnan(x)) return double(NAN);
        return v.empty() ? double(NAN) : np_median(v);
    };
    const double off_med = median_all(f.offset_cells);
    std::vector<double> ratio;
    int64_t grown = 0, no_r0 = 0;
    for (size_t i = 0; i < f.r.size(); i++) {
        const double q = f.r[i] / f.r0[i];
        if (!std::isnan(q)) ratio.push_back(q);
        grown += std::isfinite(f.r0[i]) && f.r[i] > f.r0[i] * (1 + 1e-9);
        no_r0 += !std::isfinite(f.r0[i]);
    }
    tw.attr("fixed_r_rc_offset_median_cells", off_med);
    tw.attr("fixed_r_rc_offset_median_sigma", off_med * cell / sig);
    tw.attr("fixed_r_rc_r_over_r0_median", ratio.empty() ? double(NAN) : np_median(ratio));
    tw.attr("fixed_r_rc_grown_fraction", f.r.empty() ? double(NAN) : double(grown) / double(f.r.size()));
    tw.attr("fixed_r_rc_no_r0", no_r0);
}

void write_fixed_r(TableWriter& tw, const Options& o, const Population& v) {
    const FixedR f = fixed_r_sample(o, v);
    tw.f64("fixed_r_r_mpc", f.r);
    tw.f64("fixed_r_pos_mpc", f.pos, {hsize_t(f.r.size()), 3});
    tw.attr("fixed_r_n_resolved", count(v.resolved));
    tw.attr("fixed_r_n_never_below", f.n_never_below);
    tw.attr("fixed_r_n_capped", f.n_capped);
    tw.attr("fixed_r_recentre", o.recentre);
    tw.attr("fixed_r_distinct", o.distinct);
    if (o.recentre && o.distinct != "raw") tw.attr("fixed_r_n_dup", f.n_dup);
    if (o.recentre) write_recentring(tw, f, v.cell, v.sig);
}

void measure_and_write(const Options& o) {
    const Population v = load(o);
    const SizeRadius sf = size_radius(o, v);
    std::vector<double> sizes = sf.sample;
    const double med = sizes.empty() ? NAN : np_median(sizes), z = v.in.redshift;
    const std::array<double, 3> at_median = ratio_at(sf.sample, v.box, med, z, o.model, v.cosmo);

    TableWriter tw(o.out);
    write_source(tw, o, v, sf);
    write_samples(tw, v, sf);
    if (o.shape_boot > 0) {
        const std::vector<double> es = pick(v.e, v.valid), ps = pick(v.p, v.valid);
        tw.f64("e_med", median_ci(es, o.shape_boot, uint64_t(o.shape_seed)));
        tw.f64("p_med", median_ci(ps, o.shape_boot, uint64_t(o.shape_seed) + 1));
        tw.attr("shape_boot", o.shape_boot);
        tw.attr("shape_seed", o.shape_seed);
    }
    if (o.grf) write_grf_shapes(tw, v, o.grf_z_given ? o.grf_z : z);
    const std::vector<double> radii = theory::geomspace(0.3 * v.sig, 30.0 * v.sig, 40);
    const std::vector<double> edges = theory::geomspace(0.3 * v.sig, 30.0 * v.sig, 16);
    write_abundances(tw, v.counted.r, sf.sample, v.box, radii, edges);
    tw.attr("sf_median_rv_mpc", med);
    tw.attr("sf_ratio_at_median", at_median[0]);
    tw.attr("sf_ratio_at_median_err", at_median[1]);
    tw.attr("sf_ratio_count", int64_t(at_median[2]));
    tw.attr("sf_ratio_half_width", kRatioHalfWidth);
    if (std::isfinite(z)) write_theory(tw, v, o.model, sf.sample, radii, edges);
    // all the minima of a Gaussian random field (the evolution figure's reference lines)
    const theory::ShapePercentiles grf = theory::minima_shape_percentiles();
    tw.f64("grf_e_pct", grf.e);
    tw.f64("grf_p_pct", grf.p);
    if (o.fixed_r) write_fixed_r(tw, o, v);
    tw.close();
    say("lamina population: " + std::to_string(v.delta.size()) + " minima, " + std::to_string(count(v.resolved)) + " resolved, " +
        std::to_string(v.counted.rows.size()) + " distinct with an R_v; size function (" + sf.definition + ") " +
        std::to_string(sf.sample.size()) + " voids, measured/" + o.model + " " + fmt_g(at_median[0], 3) + " at the median " +
        fmt_g(med, 3) + " Mpc -> " + o.out);
}

}  // namespace

int run_population(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("population", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina population: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    o.grf_z_given = vm.count("grf-redshift");
    try {
        if (!o.combine_files.empty()) return combine(o.combine_files, o.out, o.r_range, o.model, o.nsub, o.nboot, uint64_t(o.seed));
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina population: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
