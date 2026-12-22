// lamina shapes: the shapes of one output's void catalogue as the shape figures show them (plot_contour_filter,
// plot_shape_filter, plot_smoothing_comparison took them with numpy and scipy before; those scripts now only draw).
// Per void its axis ratios b/a, c/a, BBKS e, p and triaxiality T; which are valid (finite and physical: 0 <= c/a <=
// b/a <= 1; e >= 0, |p| <= e); their means, spreads and standard errors; the prolate and oblate fractions by p (BBKS:
// prolate p < -0.05) and by T (prolate T > 2/3, oblate T < 1/3) with binomial errors; the central contrast's range;
// the e and p histograms; scipy's Gaussian KDE (Scott's bandwidth) of (b/a, c/a) on the square's lower triangle, of
// (e, p) on BBKS's wedge and of b/a, c/a alone, with the levels whose contours enclose 95, 68 and 50% of the voids;
// and BBKS's joint (e, p) pdf of all Gaussian-field minima with the levels enclosing the same fractions of its mass.
// One HDF5 table.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "figstats.h"
#include "grid_input.h"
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

const std::vector<double> kFractions{0.95, 0.68, 0.5};    // the contours enclose these fractions (outermost first)
constexpr double kProlateCut = 0.05;                       // theory.PROLATE_CUT
constexpr double kTProlate = 2.0 / 3.0, kTOblate = 1.0 / 3.0;
constexpr int kKdeAxis = 200, kKdeE = 200, kKdeP = 400, kKde1d = 400;

struct Stat {
    double mean = NAN, std = NAN, sem = NAN;
};

Stat stat_of(const std::vector<double>& v) {
    const figstats::Moments m = figstats::finite_moments(v);
    Stat s;
    if (m.n == 0) return s;
    s.mean = m.mean;
    s.std = m.std;
    s.sem = m.std / std::sqrt(double(m.n));
    return s;
}

void put(TableWriter& tw, const std::string& name, const Stat& s) {
    tw.attr("mean_" + name, s.mean);
    tw.attr("std_" + name, s.std);
    tw.attr("sem_" + name, s.sem);
}

// the percentage of v below lo and above hi among the finite v, with their binomial standard errors (NaN when none)
std::array<double, 4> fractions(const std::vector<double>& v, double lo, double hi, bool strict_lo = true) {
    int64_t n = 0, a = 0, b = 0;
    for (double x : v) {
        if (!std::isfinite(x)) continue;
        n++;
        a += strict_lo ? x < lo : x <= lo;
        b += x > hi;
    }
    if (!n) return {NAN, NAN, NAN, NAN};
    const double fa = 100.0 * double(a) / double(n), fb = 100.0 * double(b) / double(n);
    auto se = [n](double f) { return 100.0 * std::sqrt(f / 100.0 * (1.0 - f / 100.0) / double(n)); };
    return {fa, fb, se(fa), se(fb)};
}

}  // namespace

int run_shapes(int argc, char** argv) {
    std::string path, out, estimator;
    double box_mpc = 0;
    int threads = 0;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina shapes <output> -o <table.h5> [options]\n\n"
        "The shapes of the output's void catalogue (built or reused as 'lamina voids' would): per void b/a, c/a, BBKS e, "
        "p and the triaxiality T with which are valid; their means, spreads and errors; the prolate and oblate "
        "fractions by p and by T; the e and p histograms; Gaussian KDEs of (b/a, c/a), (e, p), b/a and c/a with the "
        "levels enclosing 95, 68 and 50% of the voids; BBKS's joint (e, p) pdf of Gaussian-field minima with its "
        "levels. The numbers plot_contour_filter, plot_shape_filter and plot_smoothing_comparison draw.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("shapes", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty() || path.empty()) {
        say("lamina shapes: give the output and -o <table.h5> ('lamina shapes --help')");
        return 2;
    }
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina shapes: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        if (box_mpc > 0) ov.box_mpc = box_mpc;
        ov.estimator = estimator;
        const OutputInput in = find_output(path, ov);
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina shapes", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina shapes: ") + e.what());
            return 1;
        }
        const VoidCatalogue& cat = cr.cat;
        const size_t nv = cat.size();
        const double cell = cat.frame.cell_mpc;
        std::vector<double> ba(nv), ca(nv), e(nv), p(nv), T(nv, NAN), delta(nv);
        std::vector<uint8_t> axis_ok(nv), bbks_ok(nv);
        std::vector<double> ba_v, ca_v, e_v, p_v, t_v;
        for (size_t i = 0; i < nv; i++) {
            ba[i] = cat.axis_ratios[i][0];
            ca[i] = cat.axis_ratios[i][1];
            e[i] = cat.bbks[i][0];
            p[i] = cat.bbks[i][1];
            delta[i] = double(cat.delta_values[i]);
            axis_ok[i] = std::isfinite(ba[i]) && std::isfinite(ca[i]) && ba[i] >= 0 && ba[i] <= 1 && ca[i] >= 0 &&
                         ca[i] <= 1 && ca[i] <= ba[i];
            bbks_ok[i] = std::isfinite(e[i]) && std::isfinite(p[i]) && e[i] >= 0 && p[i] >= -e[i] && p[i] <= e[i];
            const double den = 1.0 - ca[i] * ca[i];
            if (std::isfinite(ba[i]) && std::isfinite(ca[i]) && den > 0) T[i] = (1.0 - ba[i] * ba[i]) / den;
            if (axis_ok[i]) {
                ba_v.push_back(ba[i]);
                ca_v.push_back(ca[i]);
                t_v.push_back(T[i]);
            }
            if (bbks_ok[i]) {
                e_v.push_back(e[i]);
                p_v.push_back(p[i]);
            }
        }
        TableWriter tw(out);
        tw.attr("format", "lamina-shapes-1");
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("sim", cr.src.sim);
        tw.attr("snap", cr.src.snap);
        tw.attr("method", cr.src.method);
        tw.attr("prefix", cr.src.prefix);
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("gate", void_gate(o));
        tw.attr("criterion", cat.settings.criterion);
        tw.attr("redshift", in.redshift);
        tw.attr("box_mpc", cat.frame.box_mpc());
        tw.attr("cell_mpc", cell);
        tw.attr("n_grid", cat.frame.n);
        tw.attr("sigma_cells", cat.settings.sigma_cells);
        tw.attr("sigma_mpc", std::max(cat.settings.sigma_cells, 1.0) * cell);
        tw.attr("footprint", int64_t(cat.settings.footprint));
        tw.attr("catalogue_coarsen", int64_t(cr.k));
        tw.attr("prolate_cut", kProlateCut);
        tw.attr("t_prolate", kTProlate);
        tw.attr("t_oblate", kTOblate);
        tw.f64("contour_fractions", kFractions);
        tw.attr("n_voids", int64_t(nv));
        tw.attr("n_axis", int64_t(ba_v.size()));
        tw.attr("n_bbks", int64_t(e_v.size()));
        put(tw, "ba", stat_of(ba_v));
        put(tw, "ca", stat_of(ca_v));
        put(tw, "e", stat_of(e_v));
        put(tw, "p", stat_of(p_v));
        put(tw, "T", stat_of(t_v));
        const auto fp = fractions(p_v, -kProlateCut, kProlateCut);
        tw.attr("prolate_p", fp[0]);
        tw.attr("oblate_p", fp[1]);
        tw.attr("prolate_p_err", fp[2]);
        tw.attr("oblate_p_err", fp[3]);
        {   // T: prolate above 2/3, oblate below 1/3
            std::vector<double> neg(t_v.size());
            for (size_t i = 0; i < t_v.size(); i++) neg[i] = -t_v[i];
            const auto pr = fractions(t_v, -INFINITY, kTProlate), ob = fractions(neg, -INFINITY, -kTOblate);
            tw.attr("prolate_T", pr[1]);
            tw.attr("oblate_T", ob[1]);
            tw.attr("prolate_T_err", pr[3]);
            tw.attr("oblate_T_err", ob[3]);
        }
        {
            const figstats::Moments m = figstats::finite_moments(delta);
            double lo = NAN, hi = NAN;
            for (double v : delta)
                if (std::isfinite(v)) lo = std::isnan(lo) ? v : std::min(lo, v), hi = std::isnan(hi) ? v : std::max(hi, v);
            tw.attr("mean_delta", m.mean);
            tw.attr("std_delta", m.std);
            tw.attr("min_delta", lo);
            tw.attr("max_delta", hi);
        }
        double e_max = e_v.empty() ? NAN : *std::max_element(e_v.begin(), e_v.end());
        tw.attr("e_max", e_max);
        // the voids
        tw.f64("ba", ba);
        tw.f64("ca", ca);
        tw.f64("e", e);
        tw.f64("p", p);
        tw.f64("T", T);
        tw.f64("delta", delta);
        tw.u8("axis_valid", axis_ok);
        tw.u8("bbks_valid", bbks_ok);
        // the histograms (plot_shape_filter: 22 bins over e in [0, 0.55] and p in [-0.55, 0.55])
        const std::vector<double> e_edges = np_linspace(0.0, 0.55, 23), p_edges = np_linspace(-0.55, 0.55, 23);
        tw.f64("e_hist_edges", e_edges);
        tw.i64("e_hist", figstats::histogram(e_v, e_edges));
        tw.f64("p_hist_edges", p_edges);
        tw.i64("p_hist", figstats::histogram(p_v, p_edges));
        // the KDEs: (b/a, c/a) on the triangle c/a <= b/a of the unit square, Z[iy, ix] at (x[ix], y[iy])
        auto kde2 = [&](const std::string& name, const std::vector<double>& xs, const std::vector<double>& ys,
                        const std::vector<double>& gx, const std::vector<double>& gy, auto inside) {
            tw.f64(name + "_x", gx);
            tw.f64(name + "_y", gy);
            std::vector<double> Z(gx.size() * gy.size(), NAN), lv(kFractions.size(), NAN), mean{NAN, NAN};
            if (xs.size() >= 3) {
                figstats::Kde k({xs, ys});
                if (k.ok()) {
                    std::vector<std::vector<double>> pts(2);
                    std::vector<size_t> at;
                    for (size_t iy = 0; iy < gy.size(); iy++)
                        for (size_t ix = 0; ix < gx.size(); ix++)
                            if (inside(gx[ix], gy[iy])) {
                                pts[0].push_back(gx[ix]);
                                pts[1].push_back(gy[iy]);
                                at.push_back(iy * gx.size() + ix);
                            }
                    const std::vector<double> v = k(pts);
                    for (size_t t = 0; t < at.size(); t++) Z[at[t]] = v[t];
                    lv = figstats::sample_hdr_levels(k.at_samples(), kFractions);
                }
                mean = {np_mean(xs.data(), int64_t(xs.size())), np_mean(ys.data(), int64_t(ys.size()))};
            }
            tw.f64(name, Z, {hsize_t(gy.size()), hsize_t(gx.size())});
            tw.f64(name + "_levels", lv);
            tw.f64(name + "_mean", mean);
        };
        const std::vector<double> g01 = np_linspace(0.0, 1.0, kKdeAxis);
        kde2("kde_axis", ba_v, ca_v, g01, g01, [](double x, double y) { return y <= x; });
        // (e, p) on BBKS's wedge |p| <= e, over e up to 1.1 x max(0.5, the largest e)
        const double em = 1.1 * std::max(0.5, std::isfinite(e_max) ? e_max : 0.5);
        kde2("kde_bbks", e_v, p_v, np_linspace(0.0, em, kKdeE), np_linspace(-em, em, kKdeP),
             [](double x, double y) { return y >= -x && y <= x; });
        // b/a and c/a alone, on [0, 1]
        const std::vector<double> x1 = np_linspace(0.0, 1.0, kKde1d);
        tw.f64("kde1_x", x1);
        for (const auto& [name, vals] : {std::pair{std::string("kde1_ba"), &ba_v}, std::pair{std::string("kde1_ca"), &ca_v}}) {
            std::vector<double> y(x1.size(), NAN);
            if (vals->size() >= 2) {
                figstats::Kde k({*vals});
                if (k.ok()) y = k({x1});
            }
            tw.f64(name, y);
        }
        // BBKS: the (e, p) of all minima of a Gaussian random field, spectrum-independent
        const theory::ShapeJointPdf th = theory::minima_shape_joint_pdf();
        tw.f64("theory_e", th.e);
        tw.f64("theory_p", th.p);
        tw.f64("theory_pdf", th.pdf, {hsize_t(th.e.size()), hsize_t(th.p.size())});
        tw.f64("theory_levels", figstats::grid_hdr_levels(th.pdf, kFractions));
        tw.close();
        say("lamina shapes: " + std::to_string(nv) + " voids (" + std::to_string(ba_v.size()) + " with axis ratios, " +
            std::to_string(e_v.size()) + " with e, p) -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina shapes: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
