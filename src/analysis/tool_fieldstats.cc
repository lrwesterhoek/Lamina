// lamina fieldstats: the numbers the field figure scripts drew from 'lamina fields' and took with numpy and scipy
// before (plot_PDF_CDF, plot_eigenvalues, plot_tidal_correlation; those scripts now only draw):
//   * the critical points' heights nu = (delta - mean) / std per kind (minima, the two kinds of saddle, maxima; float32
//     as the scripts had them): their counts, number densities and shares, the Morse sum, mean / std / median, the
//     200-bin pdf over [-4, 4] with a least-squares Gaussian fit and its curve, the cdf (counting every point, also
//     those below -4, which the old script's cdf left out), the standard normal cdf, and the number density above a
//     threshold;
//   * the 0.5, 50 and 99.5 percentiles of the Hessian's eigenvalues on the three middle slices and of their size;
//   * with --sections, the deep voids on the three middle slices (plot_ellipses_contour_3D): their centres near each
//     slice and where Explore's drawn ellipsoids cut it (the old script drew an ellipse from the two largest Hessian
//     eigenvalues' in-plane eigenvector parts, which is no section of the void);
//   * with --tidal, the alignment of the voids' major and minor axes with the tidal field's stretching and strongest
//     compression axes: |cos theta| per void, its histogram (20 bins, density), mean and spread, and the band of the
//     mean under random pairings (numpy's default_rng(seed).permutation, as the script drew them).
// One HDF5 table. The fields table is built or reused as 'lamina fields' does.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <omp.h>

#include <boost/json.hpp>

#include "catalogue_io.h"
#include "cli.h"
#include "explore_voids.h"
#include "fields_table.h"
#include "figstats.h"
#include "grid_input.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-fieldstats-1";
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void say(const std::string& s) { std::cerr << s << std::endl; }

// np.mean / np.std / np.median of a float32 array, in float32 as numpy takes them (pairwise float32 sums, each divided
// by the count and rounded to float32; the median the float32 mean of the two middle values)
struct F32Stats {
    double mean = kNaN, std = kNaN, median = kNaN;
};

F32Stats f32_stats(const std::vector<float>& v) {
    F32Stats s;
    const int64_t n = int64_t(v.size());
    if (!n) return s;
    const float m = float(double(pairwise_sum<float, float>(v.data(), n)) / double(n));
    std::vector<float> d(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        const float x = v[i] - m;
        d[i] = x * x;
    }
    const float var = float(double(pairwise_sum<float, float>(d.data(), n)) / double(n));
    std::vector<float> w = v;
    const size_t h = w.size() / 2;
    std::nth_element(w.begin(), w.begin() + std::ptrdiff_t(h), w.end());
    float med = w[h];
    if (w.size() % 2 == 0) {
        const float lo = *std::max_element(w.begin(), w.begin() + std::ptrdiff_t(h));
        med = float(double(lo + med) / 2.0);
    }
    s.mean = double(m);
    s.std = double(std::sqrt(var));
    s.median = double(med);
    return s;
}

std::vector<double> to_f64(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

// the unit column 'col' of a 3x3 matrix stored [row * 3 + col]
std::array<double, 3> column(const double* m, int col) {
    std::array<double, 3> c{m[col], m[3 + col], m[6 + col]};
    return c;
}

std::array<double, 3> unit(std::array<double, 3> v) {
    const double nr = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (double& x : v) x /= nr;
    return v;
}

double absdot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return std::fabs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}

}  // namespace

int run_fieldstats(int argc, char** argv) {
    FieldsRequest r;
    std::string out;
    int threads = 0, permutations = 1000, tolerance = 5;
    bool sections = false;
    int64_t seed = 42;
    std::vector<double> band{2.5, 97.5};
    po::options_description opts(
        "lamina fieldstats <output> -o <table.h5> [options]\n\n"
        "The statistics the field figures draw from 'lamina fields' (built or reused as that command does): the "
        "critical points' heights nu per kind (counts, densities, Morse sum, mean / std / median, pdf with a Gaussian "
        "fit, cdf, number density above a threshold), the percentiles of the Hessian's eigenvalues on the middle "
        "slices and, with --tidal, the voids' alignment with the tidal axes and its band under random pairings.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("seed", po::value(&seed), "--tidal: the random pairings' seed (numpy default_rng; default 42)")
        ("permutations", po::value(&permutations), "--tidal: the random pairings (default 1000)")
        ("band", po::value(&band)->multitoken(), "--tidal: the null band's percentiles (default 2.5 97.5)")
        ("sections", po::bool_switch(&sections), "also the deep voids on the three middle slices: their centres within "
         "--tolerance cells and where Explore's ellipsoids cut each slice")
        ("tolerance", po::value(&tolerance), "--sections: the deep voids marked lie within this many cells of the slice "
         "(default 5)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_fields_options(opts, r);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&r.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("fieldstats", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty() || r.path.empty()) return say("lamina fieldstats: give the output and -o <table.h5>"), 2;
    if (const std::string why = fields_request_problem(r); !why.empty()) return say("lamina fieldstats: " + why), 2;
    if (band.size() != 2 || !(band[0] >= 0 && band[0] <= band[1] && band[1] <= 100))
        return say("lamina fieldstats: --band takes two percentiles, low then high"), 2;
    if (permutations < 1) return say("lamina fieldstats: --permutations must be at least 1"), 2;
    if (tolerance < 0) return say("lamina fieldstats: --tolerance must not be negative"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        const std::string fields_file = fields_table(r);
        InputOverrides ov = r.ov;
        if (r.box_mpc > 0) ov.box_mpc = r.box_mpc;
        ov.estimator = r.estimator;
        const OutputInput in = find_output(r.path, ov);
        const TableReader ft(fields_file);
        const double box = ft.attr_f64("box_mpc"), volume = std::pow(box, 3.0);   // Python's box**3
        const float mean32 = float(ft.attr_f64("field_mean")), std32 = float(ft.attr_f64("field_std"));
        TableWriter tw(out);
        tw.attr("format", kFormat);
        tw.attr("fields", fields_file);
        for (const char* a : {"sim", "snap", "method", "prefix"}) tw.attr(a, ft.attr_str(a));
        tw.attr("grids", std::filesystem::path(in.root).filename().generic_string());    // 'ps_output': the grid set's name
        tw.attr("redshift", in.redshift);
        tw.attr("box_mpc", box);
        tw.attr("volume_mpc3", volume);
        tw.attr("n_grid", ft.attr_i64("n_grid"));
        tw.attr("cell_mpc", ft.attr_f64("cell_mpc"));
        tw.attr("sigma_cells", ft.attr_f64("sigma_cells"));
        tw.attr("sigma_mpc", ft.attr_f64("sigma_mpc"));
        tw.attr("footprint", ft.attr_i64("footprint"));
        tw.attr("gradient_threshold", ft.attr_f64("gradient_threshold"));
        tw.attr("field_mean", ft.attr_f64("field_mean"));
        tw.attr("field_std", ft.attr_f64("field_std"));

        // the critical points' heights, float32 as the script took them: (float32(delta) - mean) / std
        const std::vector<std::pair<std::string, std::string>> kinds{
            {"minima", "minima"}, {"saddle1", "saddle1"}, {"saddle2", "saddle2"}, {"maxima", "maxima"}};
        const std::vector<double> edges = np_linspace(-4.0, 4.0, 201), fine = np_linspace(-4.0, 4.0, 400),
                                  thresholds = np_linspace(-4.0, 4.0, 100);
        std::vector<double> centres(200);
        for (size_t i = 0; i < 200; i++) centres[i] = 0.5 * (edges[i] + edges[i + 1]);
        tw.f64("pdf_edges", edges);
        tw.f64("pdf_centres", centres);
        tw.f64("fine_x", fine);
        tw.f64("threshold_x", thresholds);
        {
            std::vector<double> ncdf(fine.size());
            for (size_t i = 0; i < fine.size(); i++) ncdf[i] = 0.5 * std::erfc(-fine[i] / std::sqrt(2.0));
            tw.f64("normal_cdf", ncdf);
        }
        std::vector<int64_t> counts;
        std::vector<double> total_density(thresholds.size(), 0.0);
        for (const auto& [name, src] : kinds) {
            const std::vector<double> vals = ft.f64(src + "_values");
            std::vector<float> nu(vals.size());
            for (size_t i = 0; i < vals.size(); i++) nu[i] = (float(vals[i]) - mean32) / std32;
            const std::vector<double> nu64 = to_f64(nu);
            const int64_t n = int64_t(nu.size());
            counts.push_back(n);
            tw.attr("n_" + name, n);
            tw.attr("density_" + name, double(n) / volume);
            const F32Stats st = f32_stats(nu);
            tw.attr("nu_mean_" + name, st.mean);
            tw.attr("nu_std_" + name, st.std);
            tw.attr("nu_median_" + name, st.median);
            // pdf: np.histogram(density=True) over [-4, 4] (zero where nothing falls in), Gaussian fit from the peak
            const std::vector<int64_t> h = figstats::histogram(nu64, edges);
            std::vector<double> pdf(200, 0.0);
            if (n) {
                pdf = figstats::histogram_density(h, edges);
                for (double& v : pdf)
                    if (!std::isfinite(v)) v = 0.0;
            }
            const figstats::GaussFit g = figstats::fit_gaussian(centres, pdf);
            tw.f64("pdf_" + name, pdf);
            tw.f64("fit_" + name, {g.a, g.mu, g.sigma});
            tw.attr("fit_ok_" + name, g.ok);
            std::vector<double> curve(fine.size());
            for (size_t i = 0; i < fine.size(); i++) {
                const double dx = fine[i] - g.mu;
                curve[i] = g.a * std::exp(-dx * dx / (2.0 * g.sigma * g.sigma));
            }
            tw.f64("fit_curve_" + name, curve);
            // cdf at the right edges: every point at or below, those under -4 included
            int64_t below = 0;
            for (double v : nu64) below += v < edges.front();
            std::vector<double> cdf(200, 0.0);
            int64_t run = below;
            for (size_t i = 0; i < 200; i++) {
                run += h[i];
                cdf[i] = n ? double(run) / double(n) : 0.0;
            }
            tw.f64("cdf_" + name, cdf);
            // the number density above each threshold
            std::vector<double> sorted = nu64;
            std::sort(sorted.begin(), sorted.end());
            std::vector<double> nd(thresholds.size());
            for (size_t i = 0; i < thresholds.size(); i++) {
                const auto above = sorted.end() - std::upper_bound(sorted.begin(), sorted.end(), thresholds[i]);
                nd[i] = double(above) / volume;
                total_density[i] += nd[i];
            }
            tw.f64("number_density_" + name, nd);
        }
        tw.f64("number_density_total", total_density);
        const int64_t total = counts[0] + counts[1] + counts[2] + counts[3];
        tw.attr("n_total", total);
        tw.attr("density_total", double(total) / volume);
        for (size_t k = 0; k < kinds.size(); k++)
            tw.attr("percent_" + kinds[k].first, total ? 100.0 * double(counts[k]) / double(total) : 0.0);
        const int64_t chi = counts[0] - counts[1] + counts[2] - counts[3];
        tw.attr("chi", chi);
        tw.attr("chi_fraction", total ? std::fabs(double(chi)) / double(total) : kNaN);

        // the Hessian's eigenvalues on the three middle slices (float32, as the script had them): rows lambda1..3,
        // columns the 0.5, 50 and 99.5 percentiles and the 99.5 percentile of |lambda|
        {
            std::vector<double> st;
            for (int l = 1; l <= 3; l++) {
                std::vector<double> v, a;
                for (int d = 0; d < 3; d++)
                    for (double x : ft.f64("eig" + std::to_string(d) + "_lambda" + std::to_string(l))) {
                        const float f = float(x);
                        if (std::isfinite(f)) v.push_back(double(f)), a.push_back(double(std::fabs(f)));
                    }
                std::vector<double> q{kNaN, kNaN, kNaN};
                double qa = kNaN;
                if (!v.empty()) {
                    q = np_percentiles(v, {0.5, 50.0, 99.5});
                    qa = np_percentile(a, 99.5);
                }
                st.insert(st.end(), {q[0], q[1], q[2], qa});
            }
            tw.f64("eigen_percentiles", st, {3, 4});
        }

        // the catalogue (as lamina fields --tidal took it)
        CatalogueResult cr;
        if (r.tidal || sections) {
            CatalogueOptions co = r.o;
            co.no_raw = co.no_extrema = false;
            co.out.clear();
            co.force = false;
            cr = catalogue_for(in, co, "lamina fieldstats, catalogue", say);
        }
        // the deep voids on the middle slices (plot_ellipses_contour_3D): the centres within 'tolerance' cells of each
        // slice, and the sections of Explore's drawn ellipsoids (its ellipsoid sample) by the slice's plane, with their
        // periodic copies, in the slice's Mpc frame (y up; the angle counter-clockwise, in degrees)
        if (sections) {
            const VoidCatalogue& cat = cr.cat;
            const explore::VoidCatalogue ec =
                explore::read_catalogue(boost::json::parse(outlines_json(cat, cr.src, cr.extrema, 0.0)).as_object());
            const int64_t n = ft.attr_i64("n_grid"), mid = n / 2;
            const double cell = ec.cell, L = ec.box;
            std::vector<double> lo(3, 0.0);
            for (size_t a = 0; a < 3 && a < ec.lo.size(); a++) lo[a] = std::isfinite(ec.lo[a]) ? ec.lo[a] : 0.0;
            std::vector<int64_t> rows;
            int64_t n_deep = 0;
            for (size_t k = 0; k < ec.size(); k++) {
                if (ec.shown_ell[k]) rows.push_back(int64_t(k));
                n_deep += ec.deep[k];
            }
            const explore::VoidSet vs = explore::void_set(ec, rows, "ellipsoid", false);
            std::vector<double> centres, extent;
            for (int a = 0; a < 3; a++)
                for (int64_t i = 0; i < n; i++) centres.push_back(lo[size_t(a)] + (double(i) + 0.5) * cell);
            tw.f64("cell_centres_mpc", centres, {3, hsize_t(n)});
            for (int d = 0; d < 3; d++) {
                const std::array<int, 2> rest = explore::rest_axes(d);
                const std::array<double, 2> wlo{lo[size_t(rest[0])], lo[size_t(rest[1])]},
                                            whi{wlo[0] + L, wlo[1] + L};
                extent.insert(extent.end(), {wlo[0], whi[0], wlo[1], whi[1]});
                const double pos = lo[size_t(d)] + (double(mid) + 0.5) * cell;
                std::vector<double> marks, ell;
                std::vector<int64_t> mark_rows, ell_rows;
                for (size_t k = 0; k < ec.size(); k++) {
                    if (!ec.deep[k]) continue;
                    int64_t off = cat.coords[k][size_t(d)] - mid;
                    if (ec.periodic) off -= n * int64_t(std::llround(double(off) / double(n)));
                    if (std::llabs(off) > tolerance) continue;
                    marks.push_back(ec.centres[k][size_t(rest[0])]);
                    marks.push_back(ec.centres[k][size_t(rest[1])]);
                    mark_rows.push_back(int64_t(k));
                }
                const explore::Overlay ov = explore::void_overlay_mpc(&vs, d, pos, rest, wlo, whi, 0.0, ec.periodic);
                for (const auto& e : ov.ellipses) {
                    ell.insert(ell.end(), {e.x, e.y, 2.0 * e.rx, 2.0 * e.ry, e.angle});
                    ell_rows.push_back(e.k);
                }
                const std::string sd = std::to_string(d);
                tw.f64("marks" + sd, marks, {hsize_t(mark_rows.size()), 2});
                tw.i64("mark_rows" + sd, mark_rows);
                tw.f64("ellipses" + sd, ell, {hsize_t(ell_rows.size()), 5});
                tw.i64("ellipse_rows" + sd, ell_rows);
                tw.attr("slice_mpc" + sd, pos);
            }
            tw.f64("slice_extent_mpc", extent, {3, 4});
            tw.attr("slice_index", mid);
            tw.attr("tolerance_cells", int64_t(tolerance));
            tw.attr("n_catalogue", int64_t(ec.size()));
            tw.attr("n_deep", n_deep);
            tw.attr("n_ellipsoids", int64_t(rows.size()));
        }
        // the voids' axes against the tidal frame
        if (r.tidal) {
            if (!ft.has("tidal_eigenvectors")) throw std::runtime_error(fields_file + " holds no tidal frame");
            const VoidCatalogue& cat = cr.cat;
            const size_t n = cat.size();
            const std::vector<int64_t> tc = ft.i64("tidal_coords");
            bool same = tc.size() == 3 * n;
            for (size_t i = 0; same && i < n; i++)
                for (int a = 0; a < 3; a++) same = same && tc[i * 3 + size_t(a)] == cat.coords[i][size_t(a)];
            if (!same) throw std::runtime_error("the tidal frame was measured at other voids than the catalogue's");
            const std::vector<double> tv = ft.f64("tidal_eigenvectors");
            std::vector<std::array<double, 3>> major(n), minor(n), t1(n), t3(n);
            for (size_t i = 0; i < n; i++) {
                const auto& ev = cat.eigenvalues[i];
                int imaj = 0, imin = 0;
                for (int a = 1; a < 3; a++) {
                    if (std::fabs(ev[size_t(a)]) < std::fabs(ev[size_t(imaj)])) imaj = a;
                    if (std::fabs(ev[size_t(a)]) > std::fabs(ev[size_t(imin)])) imin = a;
                }
                major[i] = unit(column(cat.eigenvectors[i].data(), imaj));
                minor[i] = unit(column(cat.eigenvectors[i].data(), imin));
                t1[i] = column(&tv[i * 9], 2);     // the largest eigenvalue: the strongest compression
                t3[i] = column(&tv[i * 9], 0);     // the smallest: the stretching axis
            }
            // the random pairings: void axes shuffled against the tidal axes (rng.permutation(n), 'permutations' times)
            std::vector<std::vector<int64_t>> perms;
            if (n) {
                NumpyRng rng(static_cast<uint64_t>(seed));
                perms.reserve(size_t(permutations));
                for (int b = 0; b < permutations; b++) perms.push_back(rng.permutation(int64_t(n)));
            }
            tw.attr("n_voids", int64_t(n));
            tw.attr("seed", seed);
            tw.attr("permutations", int64_t(permutations));
            tw.attr("band_lo", band[0]);
            tw.attr("band_hi", band[1]);
            const std::vector<double> cos_edges = np_linspace(0.0, 1.0, 21);
            tw.f64("cos_edges", cos_edges);
            for (const auto& [combo, axes, tid] : {std::tuple{std::string("major_t3"), &major, &t3},
                                                  std::tuple{std::string("minor_t1"), &minor, &t1}}) {
                std::vector<double> cs(n);
                for (size_t i = 0; i < n; i++) cs[i] = std::min(1.0, absdot((*axes)[i], (*tid)[i]));
                tw.f64("cos_" + combo, cs);
                const double mean = n ? np_mean(cs.data(), int64_t(n)) : kNaN;
                const double sd = n ? np_std(cs, 0) : kNaN;
                std::vector<double> hist(20, kNaN);
                if (n) hist = figstats::histogram_density(figstats::histogram(cs, cos_edges), cos_edges);
                tw.f64("cos_hist_" + combo, hist);
                double lo = kNaN, hi = kNaN;
                if (n) {
                    std::vector<double> null_means(perms.size());
                    // clang cannot capture a structured binding in an OpenMP region: plain copies of the pointers
                    const auto* const axes_v = axes;
                    const auto* const tid_v = tid;
#pragma omp parallel for schedule(static)
                    for (size_t b = 0; b < perms.size(); b++) {
                        std::vector<double> pc(n);
                        for (size_t i = 0; i < n; i++) pc[i] = absdot((*axes_v)[size_t(perms[b][i])], (*tid_v)[i]);
                        null_means[b] = np_mean(pc.data(), int64_t(n));
                    }
                    const std::vector<double> q = np_percentiles(null_means, band);
                    lo = q[0], hi = q[1];
                }
                tw.attr("mean_" + combo, mean);
                tw.attr("std_" + combo, sd);
                tw.attr("null_lo_" + combo, lo);
                tw.attr("null_hi_" + combo, hi);
                tw.attr("significant_" + combo, bool(n && !(lo <= mean && mean <= hi)));
            }
        }
        tw.close();
        say("lamina fieldstats: " + std::to_string(total) + " critical points" +
            (sections ? ", the deep voids on the middle slices" : "") +
            (r.tidal ? ", the alignment of the voids with the tidal axes" : "") + " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina fieldstats: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
