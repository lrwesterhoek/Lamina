// lamina population: the void population of one output and its size function, as plot_void_population.py measured
// them (snapshot_stats, the abundance and size-function arrays, ratio_at), against the linear-theory size function
// (theory.h). Its --fixed-r sample (the raw -0.8 radii of the distinct voids, optionally about re-centred centres) is
// what --fixed-r-combine compares across the catalogues of one output at several smoothings: the common complete
// radius range, n(>R) and dn/dlnR with Poisson and sub-cube bootstrap errors, the ratio to the model and the paired
// bootstrap test of the smoothings (fixed_r_statistics). One HDF5 table (-o) each; the script only draws.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <gsl/gsl_cdf.h>
#include <gsl/gsl_eigen.h>
#include <omp.h>

#include "cli.h"
#include "grid_input.h"
#include "abundance.h"
#include "npstats.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string gfmt(double v, int digits = 6) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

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

// np.percentile of the finite values of x[sel] at 16/50/84 (NaN x 3 when none)
std::vector<double> pct_of(const std::vector<double>& x, const std::vector<uint8_t>& sel) {
    std::vector<double> v;
    for (size_t i = 0; i < x.size(); i++)
        if (sel[i] && std::isfinite(x[i])) v.push_back(x[i]);
    if (v.empty()) return {NAN, NAN, NAN};
    return np_percentiles(v, kPct);
}

// plot_void_population.ratio_at: measured / model of the voids within exp(+-half) of r0, the model averaged over that
// window; (ratio, its Poisson error, the count)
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

// plot_void_population.bootstrap_counts: the box cut into nsub^3 sub-cubes, nsub^3 of them drawn with replacement per
// draw (numpy's default_rng(seed)); per draw the bin counts, the counts above each radius and in [edges[0], edges[-1])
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
            const std::vector<int64_t> h = abundance_histogram({x}, edges);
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

// plot_void_population.paired_difference_test: (chi^2 for n - 1 dof, the largest pairwise difference in sigma) of the
// ratios against their paired bootstrap draws (n, nboot)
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

int combine(const std::vector<std::string>& files, const std::string& out, const std::vector<double>& r_range,
            const std::string& model, int nsub, int nboot, uint64_t seed) {
    std::vector<FixedSample> have;
    for (const auto& f : files) have.push_back(read_fixed(f));
    const size_t k = have.size();
    const double b = have[0].box_mpc, z = have[0].redshift;
    for (const auto& h : have)
        if (std::fabs(h.box_mpc - b) > 1e-9 * b)
            return say("lamina population: --fixed-r-combine takes the tables of ONE output (box " + gfmt(b) + " vs " +
                       gfmt(h.box_mpc) + " Mpc in " + h.file + ")"), 2;
    const double vol = std::pow(b, 3.0);
    double smax = 0;
    for (const auto& h : have) smax = std::max(smax, h.sigma_mpc);
    // fixed_r_range: from MIN_SIGMA x the largest sigma to the smallest radius with MIN_COUNT voids at or above it
    double lo, hi;
    if (!r_range.empty()) {
        lo = r_range[0];
        hi = r_range[1];
    } else {
        lo = kFixedMinSigma * smax;
        double top = INFINITY;
        for (const auto& h : have) {
            std::vector<double> r;
            for (double x : h.r)
                if (std::isfinite(x)) r.push_back(x);
            std::sort(r.begin(), r.end());
            top = std::min(top, r.size() >= size_t(kFixedMinCount) ? r[r.size() - kFixedMinCount] : -INFINITY);
        }
        hi = std::min(top, 0.45 * b);
        if (hi < kFixedMinWidth * lo) lo = hi = NAN;
    }
    if (!(std::isfinite(lo) && std::isfinite(hi) && hi > lo)) lo = hi = NAN;
    const double lo0 = r_range.empty() ? kFixedMinSigma * smax : r_range[0];
    TableWriter tw(out);
    tw.attr("format", "lamina-void-population-fixed-r-1");
    tw.attr_strings("tables", files);
    tw.attr("model", model);
    tw.attr("redshift", z);
    theory::write_cosmology(tw, have[0].cosmo, have[0].cosmo_source);
    tw.attr("box_mpc", b);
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
    std::vector<double> sig;
    std::vector<int64_t> above;
    for (const auto& h : have) {
        sig.push_back(h.sigma_mpc);
        int64_t c = 0;
        for (double x : h.r) c += x >= lo0;
        above.push_back(c);
    }
    tw.f64("sigma_mpc", sig);
    tw.i64("n_above_lo", above);
    const bool empty = !std::isfinite(lo) || !std::isfinite(z);
    tw.attr("empty", empty);
    if (empty) {
        tw.close();
        say("lamina population: no common complete range" + std::string(std::isfinite(z) ? "" : " (no redshift)") + " -> " + out);
        return 0;
    }
    const std::vector<double> edges = theory::geomspace(lo, hi, kFixedBins + 1);
    const std::vector<double> radii = theory::geomspace(lo, hi, kFixedRadii);
    std::vector<double> mid, dln;
    for (size_t i = 0; i + 1 < edges.size(); i++) {
        mid.push_back(std::sqrt(edges[i + 1] * edges[i]));
        dln.push_back(std::log(edges[i + 1] / edges[i]));
    }
    const theory::Cosmo& cosmo = have[0].cosmo;
    const std::vector<double> th_bin = theory::void_dn_dlnr_binned(edges, z, model, 21, cosmo);
    const std::vector<double> th_cum = theory::void_cumulative(radii, z, model, cosmo);
    const double th_tot = theory::void_number_between(lo, hi, z, model, 81, cosmo);
    const size_t nb = mid.size(), nr = radii.size();
    std::map<std::string, std::vector<double>> per2;     // (k, nb) or (k, nr)
    std::map<std::string, std::vector<double>> per1;     // (k)
    std::vector<int64_t> count_cum, count_bin, n_total, n_distinct, n_resolved, n_never, n_capped;
    std::vector<double> boot_ratio;                      // (k, nboot)
    for (const auto& h : have) {
        const Abundance ac = void_abundance(h.r, b, radii);
        std::vector<double> below;
        for (double x : h.r)
            if (x < hi) below.push_back(x);
        const Abundance ad = void_dn_dlnr(below, b, edges);
        const BootCounts bs = bootstrap_counts(h.r, h.pos, b, edges, radii, nsub, nboot, seed);
        int64_t nt = 0;
        for (double x : h.r) nt += x >= lo && x < hi;
        const std::vector<double> sd_cum = std_axis0(bs.cum, size_t(nboot), nr), sd_hist = std_axis0(bs.hist, size_t(nboot), nb);
        const double sd_tot = np_std(bs.tot, 0);
        for (size_t j = 0; j < nr; j++) {
            per2["n_cum"].push_back(ac.n[j]);
            per2["n_cum_err"].push_back(ac.err[j]);
            per2["n_cum_boot"].push_back(sd_cum[j] / vol);
            count_cum.push_back(ac.count[j]);
        }
        for (size_t j = 0; j < nb; j++) {
            const double boot = sd_hist[j] / (vol * dln[j]);
            per2["dn_dlnr"].push_back(ad.n[j]);
            per2["dn_dlnr_err"].push_back(ad.err[j]);
            per2["dn_dlnr_boot"].push_back(boot);
            per2["ratio_bin"].push_back(ad.n[j] / th_bin[j]);
            per2["ratio_bin_err"].push_back(ad.err[j] / th_bin[j]);
            per2["ratio_bin_boot"].push_back(boot / th_bin[j]);
            count_bin.push_back(ad.count[j]);
        }
        const double expect = vol * th_tot;
        per1["n_expected"].push_back(expect);
        per1["ratio"].push_back(double(nt) / expect);
        per1["ratio_err"].push_back(std::sqrt(double(std::max<int64_t>(nt, 1))) / expect);
        per1["ratio_boot"].push_back(sd_tot / expect);
        n_total.push_back(nt);
        n_distinct.push_back(int64_t(h.r.size()));
        n_resolved.push_back(h.n_resolved);
        n_never.push_back(h.n_never_below);
        n_capped.push_back(h.n_capped);
        for (double t : bs.tot) boot_ratio.push_back(t / expect);
    }
    const std::vector<double>& rat = per1["ratio"];
    std::vector<double> errs;
    for (size_t i = 0; i < k; i++) errs.push_back(std::max(per1["ratio_err"][i], per1["ratio_boot"][i]));
    const double rmean = np_mean(rat.data(), int64_t(k));
    double chi2 = 0;
    bool consistent = true;
    {
        std::vector<double> terms;
        for (size_t i = 0; i < k; i++) {
            const double e = std::max(errs[i], 1e-300);
            terms.push_back((rat[i] - rmean) * (rat[i] - rmean) / (e * e));
            consistent = consistent && std::fabs(rat[i] - 1.0) <= kConsistent * errs[i];
        }
        chi2 = pairwise_sum<double>(terms.data(), int64_t(k));
    }
    std::vector<double> ecopy = errs;
    const double chi2_95 = k > 1 ? gsl_cdf_chisq_Pinv(0.95, double(k - 1)) : INFINITY;
    const std::array<double, 2> paired = paired_difference_test(rat, boot_ratio, size_t(nboot));
    int64_t nmin = n_total.empty() ? 0 : *std::min_element(n_total.begin(), n_total.end());
    tw.f64("edges_mpc", edges);
    tw.f64("mid_mpc", mid);
    tw.f64("radii_mpc", radii);
    tw.f64("theory_dn_dlnr", th_bin);
    tw.f64("theory_n_cum", th_cum);
    tw.attr("theory_total", th_tot);
    for (const auto& [name, v] : per2) tw.f64(name, v, {hsize_t(k), hsize_t(v.size() / k)});
    tw.i64("count_cum", count_cum, {hsize_t(k), hsize_t(nr)});
    tw.i64("count_bin", count_bin, {hsize_t(k), hsize_t(nb)});
    for (const auto& [name, v] : per1) tw.f64(name, v);
    tw.i64("n_total", n_total);
    tw.i64("n_distinct", n_distinct);
    tw.i64("n_resolved", n_resolved);
    tw.i64("n_never_below", n_never);
    tw.i64("n_capped", n_capped);
    tw.f64("boot_ratio", boot_ratio, {hsize_t(k), hsize_t(nboot)});
    tw.attr("ratio_mean", rmean);
    tw.attr("ratio_scatter", k > 1 ? np_std(rat, 0) : 0.0);
    tw.attr("ratio_err_typical", np_median(ecopy));
    tw.attr("consistent", consistent);
    tw.attr("chi2", chi2);
    tw.attr("chi2_95", chi2_95);
    tw.attr("paired_chi2", paired[0]);
    tw.attr("paired_max_sigma", paired[1]);
    tw.attr("converged", paired[0] <= chi2_95);
    tw.attr("too_few", nmin < kFixedMinCount);
    tw.close();
    say("lamina population: fixed R " + gfmt(lo, 4) + "-" + gfmt(hi, 4) + " Mpc over " + std::to_string(k) +
        " catalogues, measured/" + model + " " + gfmt(rmean, 3) + " -> " + out);
    return 0;
}

// plot_void_crossbox.median_ci: (median, lo, hi) of the finite values with the 16-84% interval of the median over
// n_boot resamples (np.random.default_rng(seed).integers(0, n, size=(n_boot, n)) rows); NaNs for none.
std::vector<double> median_ci(const std::vector<double>& v, int64_t n_boot, uint64_t seed) {
    std::vector<double> x;
    for (double a : v)
        if (std::isfinite(a)) x.push_back(a);
    if (x.empty()) return {NAN, NAN, NAN};
    const int64_t n = int64_t(x.size()), rows = std::max<int64_t>(n_boot, 1);
    NumpyRng rng(seed);
    std::vector<int64_t> idx;
    idx.reserve(size_t(n));
    std::vector<double> meds(static_cast<size_t>(rows)), row(static_cast<size_t>(n));
    for (int64_t b = 0; b < rows; b++) {
        idx.clear();
        rng.below(n, n, idx);
        for (int64_t i = 0; i < n; i++) row[size_t(i)] = x[size_t(idx[size_t(i)])];
        meds[size_t(b)] = np_median(row);
    }
    const std::vector<double> band = np_percentiles(meds, {16.0, 84.0});
    std::vector<double> xs = x;
    return {np_median(xs), band[0], band[1]};
}

}  // namespace

int run_population(int argc, char** argv) {
    std::string path, out, estimator, size_rv = "delta08", model = "vdn", distinct = "catalogue";
    double box_mpc = 0;
    bool keep_overlaps = false, fixed_r = false, recentre = false;
    int threads = 0, nsub = 3, nboot = 500;
    int64_t seed = 20261011, shape_boot = 0, shape_seed = 0;
    bool grf = false;
    double grf_z = NAN;
    std::vector<std::string> combine_files;
    std::vector<double> r_range;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina population <output> -o <table.h5> [options]\n"
        "lamina population --fixed-r-combine <table.h5>... -o <table.h5> [--range LO HI]\n\n"
        "The void population of one output: the counts of the catalogue's samples (all minima, BBKS-valid, "
        "well-resolved, deep, distinct with an R_v), the 16/50/84% of R_eff, R_v, e, p and the central contrast, n(>R) "
        "and dn/dlnR of the distinct voids' R_v and of the size function's radius with Poisson errors, and the "
        "linear-theory size function (Vdn or SvdW) with the measured/model ratio at the median radius. --fixed-r adds "
        "the raw -0.8 radii of the distinct voids (the size function at fixed R); --fixed-r-combine compares those "
        "samples of one output at several smoothings: the common complete range, n(>R) and dn/dlnR with Poisson and "
        "sub-cube bootstrap errors against the model, and the paired bootstrap test of the smoothings.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("size-rv", po::value(&size_rv), "the size function's radius: delta08 (default; crossing when the catalogue lacks it), crossing, ridge or delta08raw (the raw density's -0.8 radius)")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "count every resolved void with a radius, not only the distinct ones")
        ("shape-boot", po::value(&shape_boot), "also the medians of e and p with their 16-84% bootstrap interval over this many resamples (e_med, p_med)")
        ("shape-seed", po::value(&shape_seed), "with --shape-boot: e's random seed (p's is one more; default 0)")
        ("grf", po::bool_switch(&grf), "also the Gaussian-random-field expectation of the e, p percentiles at the minima's own heights and e's pdf there (the smoothing's gamma)")
        ("grf-redshift", po::value(&grf_z), "with --grf: the redshift of sigma_0 (default: the snapshot header's)")
        ("model", po::value(&model), "the size function model: vdn (default, Jennings, Li & Hu 2013) or svdw (Sheth & van de Weygaert 2004)")
        ("fixed-r", po::bool_switch(&fixed_r), "also the fixed-R sample: the raw -0.8 radii and centres of the distinct voids (with --gate none: the ungated ones)")
        ("recentre", po::bool_switch(&recentre), "fixed R: about the re-centred centres (the raw density's minimum near each void)")
        ("distinct", po::value(&distinct), "fixed R: catalogue (default; the deepest smoothed minimum of a region first) or raw (the largest raw -0.8 sphere first, none overlapping a kept one)")
        ("fixed-r-combine", po::value(&combine_files)->multitoken(), "TABLES: compare the --fixed-r samples of one output at several smoothings (no grids read)")
        ("range", po::value(&r_range)->multitoken(), "LO HI: with --fixed-r-combine, the radius range in Mpc instead of the common complete one")
        ("nsub", po::value(&nsub), "with --fixed-r-combine: the bootstrap's sub-cubes per side (default 3)")
        ("n-boot", po::value(&nboot), "with --fixed-r-combine: bootstrap draws (default 500)")
        ("seed", po::value(&seed), "with --fixed-r-combine: the bootstrap's random seed (default 20261011)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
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
    if (out.empty() || path.empty() == combine_files.empty()) {
        say("lamina population: give the output (or --fixed-r-combine TABLES) and -o <table.h5> ('lamina population --help')");
        return 2;
    }
    if (model != "vdn" && model != "svdw") return say("lamina population: --model must be vdn or svdw"), 2;
    if (size_rv != "delta08" && size_rv != "crossing" && size_rv != "ridge" && size_rv != "delta08raw")
        return say("lamina population: --size-rv must be delta08, crossing, ridge or delta08raw"), 2;
    if (distinct != "catalogue" && distinct != "raw") return say("lamina population: --distinct must be catalogue or raw"), 2;
    if (!r_range.empty() && (r_range.size() != 2 || !(r_range[1] > r_range[0]) || !(r_range[0] > 0)))
        return say("lamina population: --range takes two increasing positive numbers, LO HI in Mpc"), 2;
    if (nsub < 1 || nboot < 2) return say("lamina population: --nsub must be positive and --n-boot at least 2"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina population: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        if (!combine_files.empty()) {
            return combine(combine_files, out, r_range, model, nsub, nboot, uint64_t(seed));
        }
        if (!r_range.empty()) return say("lamina population: --range goes with --fixed-r-combine"), 2;
        if (box_mpc > 0) ov.box_mpc = box_mpc;
        ov.estimator = estimator;
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic) {
            say("lamina population: " + in.root + ": the population needs a periodic 3D box");
            return 1;
        }
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina population", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina population: ") + e.what());
            return 1;
        }
        const VoidCatalogue& cat = cr.cat;
        const size_t nv = cat.size();
        const double cell = cat.frame.cell_mpc, box = cat.frame.box_mpc();
        const double sig = std::max(cat.settings.sigma_cells, 1.0) * cell;
        const double z = in.redshift;
        std::string cosmo_source;
        const theory::Cosmo cosmo = theory::snapshot_cosmology(in.root, &cosmo_source);
        // the samples (plot_void_population.snapshot_stats)
        std::vector<double> e(nv), p(nv), delta(nv);
        std::vector<uint8_t> valid(nv), resolved(nv), deep(nv), all(nv, 1);
        for (size_t i = 0; i < nv; i++) {
            e[i] = cat.bbks[i][0];
            p[i] = cat.bbks[i][1];
            delta[i] = double(cat.delta_values[i]);
            valid[i] = std::isfinite(e[i]) && std::isfinite(p[i]) && e[i] >= 0 && std::fabs(p[i]) <= e[i];
            resolved[i] = cat.well_resolved[i];
            deep[i] = resolved[i] && cat.deep[i];
        }
        const std::vector<double> r_eff = r_eff_mpc_of(cat), r_v = r_v_mpc_of(cat, "crossing");
        std::vector<uint8_t> with_rv(nv);
        for (size_t i = 0; i < nv; i++) with_rv[i] = resolved[i] && std::isfinite(r_v[i]);
        const std::vector<uint8_t> counted = keep_overlaps ? with_rv : distinct_mask(cat, with_rv);
        const bool has_raw = !cat.raw_r_cells.empty();
        std::vector<double> raw_mpc(nv, NAN);
        if (has_raw)
            for (size_t i = 0; i < nv; i++) raw_mpc[i] = cat.raw_r_cells[i] * cell;
        std::string sf_def;
        std::vector<double> r_sf;
        std::vector<uint8_t> sf_sel;
        if (size_rv == "crossing" || (size_rv == "delta08raw" && !has_raw)) {
            r_sf = r_v;
            sf_def = "crossing";
            sf_sel = counted;
        } else {
            if (size_rv == "delta08raw") {
                r_sf = raw_mpc;
                sf_def = "delta08raw";
            } else if ((size_rv == "delta08" && !cat.r_v_delta08_cells.empty()) ||
                       (size_rv == "ridge" && !cat.r_v_ridge_cells.empty())) {
                r_sf = r_v_mpc_of(cat, size_rv);
                sf_def = size_rv;
            } else {
                r_sf = r_v;
                sf_def = "crossing";
            }
            std::vector<uint8_t> with_sf(nv);
            for (size_t i = 0; i < nv; i++) with_sf[i] = resolved[i] && std::isfinite(r_sf[i]);
            sf_sel = keep_overlaps ? with_sf : distinct_mask(cat, with_sf);
        }
        int64_t n_counted = 0, n_with = 0, n_no_rv = 0, n_rv_all = 0, n_sf = 0, n_def = 0, n_never = 0, n_cap = 0;
        for (size_t i = 0; i < nv; i++) {
            n_counted += counted[i];
            n_with += with_rv[i];
            n_no_rv += resolved[i] && !std::isfinite(r_v[i]);
            n_rv_all += std::isfinite(r_v[i]);
            n_sf += sf_sel[i];
            if (counted[i]) {
                n_def += std::isfinite(r_sf[i]);
                if (sf_def == "delta08raw") {
                    n_never += cat.raw_never_below[i];
                    n_cap += cat.raw_capped[i];
                }
            }
        }
        auto count = [](const std::vector<uint8_t>& m) { int64_t c = 0; for (auto x : m) c += x; return c; };
        std::vector<uint8_t> reff_ok(nv);
        for (size_t i = 0; i < nv; i++) reff_ok[i] = resolved[i] && std::isfinite(r_eff[i]);
        const std::vector<double> rv_sf = pick(r_sf, sf_sel), rv_counted = pick(r_v, counted);

        TableWriter tw(out);
        tw.attr("format", "lamina-void-population-1");
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("gate", o.gate);
        tw.attr("distinct", !keep_overlaps);
        tw.attr("sigma_mpc", sig);
        tw.attr("sigma_cells", cat.settings.sigma_cells);
        tw.attr("footprint_cells", int64_t(cat.settings.footprint));
        tw.attr("cell_mpc", cell);
        tw.attr("box_mpc", box);
        tw.attr("n_grid", cat.frame.n);
        tw.attr("catalogue_coarsen", int64_t(cr.k));
        tw.attr("redshift", z);
        theory::write_cosmology(tw, cosmo, cosmo_source);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("snap", in.snap);
        tw.attr("deep_threshold", cat.settings.deep_threshold);
        tw.attr("min_axis_mpc", cat.settings.min_axis_cells * cell);
        tw.attr("max_axis_mpc", std::min(cat.settings.max_axis_sigma * sig, cat.settings.max_axis_box_frac * box));
        tw.attr("max_axis_ratio", cat.settings.max_axis_ratio);
        tw.attr("model", model);
        tw.attr("size_rv", size_rv);
        tw.attr("rv_sf_definition", sf_def);
        tw.attr("n_total", int64_t(nv));
        tw.attr("n_bbks", count(valid));
        tw.attr("n_resolved", count(resolved));
        tw.attr("n_deep", count(deep));
        tw.attr("n_counted", n_counted);
        tw.attr("n_no_rv", n_no_rv);
        tw.attr("n_overlapping", n_with - n_counted);
        tw.attr("n_rv_all", n_rv_all);
        {   // the figures' densities per Mpc^3 (Poisson error of the distinct count) and the resolved fraction
            const double vol = std::pow(box, 3.0);          // Python's box ** 3
            const int64_t nt = int64_t(nv), nr = count(resolved);
            tw.attr("resolved_fraction", double(nr) / double(std::max<int64_t>(nt, 1)));
            tw.attr("counted_per_mpc3", double(n_counted) / vol);
            tw.attr("counted_per_mpc3_err", std::sqrt(double(n_counted)) / vol);
            tw.attr("total_per_mpc3", double(nt) / vol);
            tw.attr("rv_all_per_mpc3", double(n_rv_all) / vol);
        }
        tw.attr("n_sf", n_sf);
        tw.attr("frac_sf_defined", n_counted ? double(n_def) / double(n_counted) : NAN);
        tw.attr("n_sf_never_below", n_never);
        tw.attr("n_sf_capped", n_cap);
        tw.f64("r_eff_pct", pct_of(r_eff, resolved));
        tw.f64("r_v_pct", pct_of(r_v, counted));
        tw.f64("e_pct", pct_of(e, valid));
        tw.f64("p_pct", pct_of(p, valid));
        tw.f64("delta_pct", pct_of(delta, all));
        // the samples the distribution and abundance figures draw
        tw.f64("r_eff", pick(r_eff, reff_ok));
        tw.f64("delta_resolved", pick(delta, reff_ok));
        tw.f64("r_v", rv_counted);
        tw.f64("delta_counted", pick(delta, counted));
        tw.f64("e", pick(e, valid));
        tw.f64("p", pick(p, valid));
        tw.f64("delta_valid", pick(delta, valid));
        tw.f64("r_v_sf", rv_sf);
        tw.f64("delta", delta);
        if (shape_boot > 0) {
            const std::vector<double> es = pick(e, valid), ps = pick(p, valid);
            tw.f64("e_med", median_ci(es, shape_boot, uint64_t(shape_seed)));
            tw.f64("p_med", median_ci(ps, shape_boot, uint64_t(shape_seed) + 1));
            tw.attr("shape_boot", shape_boot);
            tw.attr("shape_seed", shape_seed);
        }
        if (grf) {
            // plot_void_crossbox.grf_shapes: nu = -delta_min / sigma_0(z) of the BBKS-valid minima, gamma of the
            // linear spectrum smoothed with the catalogue's sigma; NaN without a redshift
            const double sig_mpc = cat.settings.sigma_cells * cell, zg = vm.count("grf-redshift") ? grf_z : z;
            const double gamma = theory::bbks_gamma(sig_mpc, cosmo)[0];
            std::vector<double> nan3{NAN, NAN, NAN}, ge = nan3, gp = nan3, pdf_x, pdf_e;
            if (std::isfinite(zg)) {
                const double s0 = theory::spectral_moments(sig_mpc, zg, cosmo)[0];
                std::vector<double> nu = pick(delta, valid);
                for (double& v : nu) v = -v / s0;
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
        const std::vector<double> radii = theory::geomspace(0.3 * sig, 30.0 * sig, 40);
        const std::vector<double> edges = theory::geomspace(0.3 * sig, 30.0 * sig, 16);
        tw.f64("radii_mpc", radii);
        tw.f64("edges_mpc", edges);
        for (const auto& [pre, sample] : {std::pair<std::string, const std::vector<double>*>{"abundance", &rv_counted},
                                          {"sf", &rv_sf}}) {
            const Abundance ac = void_abundance(*sample, box, radii), ad = void_dn_dlnr(*sample, box, edges);
            tw.f64(pre + "_n_cum", ac.n);
            tw.f64(pre + "_n_cum_err", ac.err);
            tw.i64(pre + "_count_cum", ac.count);
            tw.f64(pre + "_dn_dlnr", ad.n);
            tw.f64(pre + "_dn_dlnr_err", ad.err);
            tw.i64(pre + "_count_bin", ad.count);
        }
        std::vector<double> tmp = rv_sf;
        const double med = tmp.empty() ? NAN : np_median(tmp);
        const std::array<double, 3> ra = ratio_at(rv_sf, box, med, z, model, cosmo);
        tw.attr("sf_median_rv_mpc", med);
        tw.attr("sf_ratio_at_median", ra[0]);
        tw.attr("sf_ratio_at_median_err", ra[1]);
        tw.attr("sf_ratio_count", int64_t(ra[2]));
        tw.attr("sf_ratio_half_width", kRatioHalfWidth);
        if (std::isfinite(z)) {
            const std::vector<double> fine = theory::geomspace(0.3 * sig, 30.0 * sig, 200);
            tw.f64("sf_theory_r_mpc", fine);
            tw.f64("sf_theory_dn_dlnr", theory::void_size_function(fine, z, model, cosmo));
            tw.f64("sf_theory_n_cum", theory::void_cumulative(radii, z, model, cosmo));
            const std::vector<double> th_mid = theory::void_dn_dlnr_binned(edges, z, model, 21, cosmo);
            const Abundance ad = void_dn_dlnr(rv_sf, box, edges);
            std::vector<double> rr, re;
            for (size_t i = 0; i < th_mid.size(); i++) {
                rr.push_back(ad.n[i] / th_mid[i]);
                re.push_back(ad.err[i] / th_mid[i]);
            }
            tw.f64("sf_theory_dn_dlnr_binned", th_mid);
            tw.f64("sf_ratio_bin", rr);
            tw.f64("sf_ratio_bin_err", re);
        }
        // all the minima of a Gaussian random field (the evolution figure's reference lines)
        const theory::ShapePercentiles grf = theory::minima_shape_percentiles();
        tw.f64("grf_e_pct", grf.e);
        tw.f64("grf_p_pct", grf.p);
        // the fixed-R sample (plot_void_population.fixed_r_samples)
        if (fixed_r) {
            if (!has_raw) {
                say("lamina population: " + cr.file + " has no raw radii (built with --no-raw): no fixed-R sample");
                return 1;
            }
            std::vector<double> r(nv), r0(nv);
            std::vector<std::array<double, 3>> centres(nv);
            for (size_t i = 0; i < nv; i++) {
                r0[i] = raw_mpc[i];
                r[i] = recentre ? cat.rc_r_cells[i] * cell : raw_mpc[i];
                const Cell& c = recentre ? cat.rc_coords[i] : cat.coords[i];
                centres[i] = {double(c[0]), double(c[1]), double(c[2])};
            }
            std::vector<uint8_t> sel(nv, 0);
            int64_t n_dup = 0;
            if (distinct == "raw") {
                // raw_sphere_distinct: the largest sphere first, none overlapping one already kept (periodic)
                std::vector<size_t> rows;
                std::vector<double> rc(nv);
                for (size_t i = 0; i < nv; i++) {
                    rc[i] = r[i] / cell;
                    if (resolved[i] && std::isfinite(rc[i])) rows.push_back(i);
                }
                std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t b2) { return -rc[a] < -rc[b2]; });
                const double n = double(cat.frame.n);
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
            } else {
                std::vector<uint8_t> s0(nv);
                for (size_t i = 0; i < nv; i++) s0[i] = resolved[i] && std::isfinite(r[i]);
                sel = distinct_mask(cat, s0);
                if (recentre) {
                    // _drop_same_centre: two minima re-centred onto one raw minimum count once (the deeper kept)
                    std::vector<size_t> rows;
                    for (size_t i = 0; i < nv; i++)
                        if (sel[i]) rows.push_back(i);
                    std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t b2) { return delta[a] < delta[b2]; });
                    std::set<std::array<int64_t, 3>> seen;
                    for (size_t i : rows) {
                        const Cell& c = cat.rc_coords[i];
                        if (!seen.insert({c[0], c[1], c[2]}).second) {
                            sel[i] = 0;
                            n_dup++;
                        }
                    }
                }
            }
            std::vector<double> rs, ps, off, offs, r0s;
            for (size_t i = 0; i < nv; i++) {
                if (!sel[i]) continue;
                rs.push_back(r[i]);
                for (int a = 0; a < 3; a++) ps.push_back((centres[i][size_t(a)] + 0.5) * cell);
                if (recentre) {
                    off.push_back(cat.rc_offset_cells[i]);
                    offs.push_back(cat.rc_offset_cells[i] * cell / sig);
                    r0s.push_back(r0[i]);
                }
            }
            int64_t nb_ = 0, nc_ = 0;
            for (size_t i = 0; i < nv; i++)
                if (resolved[i]) {
                    nb_ += recentre ? cat.rc_never_below[i] : cat.raw_never_below[i];
                    nc_ += recentre ? cat.rc_capped[i] : cat.raw_capped[i];
                }
            tw.f64("fixed_r_r_mpc", rs);
            tw.f64("fixed_r_pos_mpc", ps, {hsize_t(rs.size()), 3});
            tw.attr("fixed_r_n_resolved", count(resolved));
            tw.attr("fixed_r_n_never_below", nb_);
            tw.attr("fixed_r_n_capped", nc_);
            tw.attr("fixed_r_recentre", recentre);
            tw.attr("fixed_r_distinct", distinct);
            if (recentre && distinct != "raw") tw.attr("fixed_r_n_dup", n_dup);
            if (recentre) {
                tw.f64("fixed_r_rc_offset_cells", off);
                tw.f64("fixed_r_rc_offset_sigma", offs);
                tw.f64("fixed_r_rc_r0_mpc", r0s);
                // the log line's summary of the re-centring: median offset (np.median: NaN if any is), median R/R0
                // over the finite ratios, the share whose radius grew, how many had no R0
                auto median_all = [](std::vector<double> v) {
                    for (double x : v)
                        if (std::isnan(x)) return double(NAN);
                    return v.empty() ? double(NAN) : np_median(v);
                };
                const double off_med = median_all(off);
                std::vector<double> ratio;
                int64_t grown = 0, no_r0 = 0;
                for (size_t i = 0; i < rs.size(); i++) {
                    const double q = rs[i] / r0s[i];
                    if (!std::isnan(q)) ratio.push_back(q);
                    grown += std::isfinite(r0s[i]) && rs[i] > r0s[i] * (1 + 1e-9);
                    no_r0 += !std::isfinite(r0s[i]);
                }
                tw.attr("fixed_r_rc_offset_median_cells", off_med);
                tw.attr("fixed_r_rc_offset_median_sigma", off_med * cell / sig);
                tw.attr("fixed_r_rc_r_over_r0_median", ratio.empty() ? double(NAN) : np_median(ratio));
                tw.attr("fixed_r_rc_grown_fraction", rs.empty() ? double(NAN) : double(grown) / double(rs.size()));
                tw.attr("fixed_r_rc_no_r0", no_r0);
            }
        }
        tw.close();
        say("lamina population: " + std::to_string(nv) + " minima, " + std::to_string(count(resolved)) + " resolved, " +
            std::to_string(n_counted) + " distinct with an R_v; size function (" + sf_def + ") " + std::to_string(n_sf) +
            " voids, measured/" + model + " " + gfmt(ra[0], 3) + " at the median " + gfmt(med, 3) + " Mpc -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina population: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
