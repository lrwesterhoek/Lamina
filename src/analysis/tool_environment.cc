// lamina environment: void-in-void versus void-in-cloud for one output (classify.classify_voids + the per-snapshot
// summary of plot_void_environment.py). Each distinct well-resolved void with an R_v is measured by every criterion
// whose grid the output has: the mean radial velocity of its 2-3 R_v shell (velocity), the smoothed density contrast
// within 3 R_v (density_smoothed) and the raw one within 'factor' R_v (density_raw); --criterion sets the type.
// With --centres the voids are given instead (one 'fx fy fz r_v_mpc [match_mpc]' line each, as the tracked voids are:
// plot_void_environment.classify_tracks) and measured by --criterion alone (and the raw density); a line whose R_v is
// not a number takes the crossing R_v of the catalogue's void nearest its centre when that lies within match_mpc (or
// --match-frac of the box for a line without one: voids.match_catalog_void), so the catalogue is built only then. One HDF5 table (-o) holds the per-void measures and the summary.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <map>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "grid_input.h"
#include "ndfilter.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

void say(const std::string& s) { std::cerr << s << std::endl; }

// a number of a --centres line; 'nan' (Python's repr) and anything unreadable are NaN
double parse_number(const std::string& t) {
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    return end && *end == '\0' && end != t.c_str() ? v : NAN;
}

// the per-void quantities summarised per type (plot_void_environment.QUANTITIES)
const char* const kQuantities[] = {"r_v_mpc", "delta_c", "delta_enclosed", "delta_smoothed_enclosed", "v_shell_norm",
                                   "e", "p", "c_over_a"};
// the measure each criterion thresholds (plot_void_environment.DECIDING)
std::string deciding(const std::string& c) {
    return c == "velocity" ? "v_shell_norm" : c == "density_smoothed" ? "delta_smoothed_enclosed" : "delta_enclosed";
}

}  // namespace

int run_environment(int argc, char** argv) {
    std::string path, out, estimator, criterion = "velocity", definition = "crossing", centres_file;
    double box_mpc = 0, factor = kEnvFactor, match_frac = NAN;
    int n_boot = 1000, threads = 0;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina environment <output> -o <table.h5> [options]\n\n"
        "Void-in-void versus void-in-cloud: each distinct well-resolved void of the output's catalogue measured by "
        "every criterion its grids allow (the mean radial velocity of the 2-3 R_v shell, the smoothed density contrast "
        "within 3 R_v, the raw one within --factor R_v), typed by --criterion, with the void-in-cloud fraction and its "
        "bootstrap band, the criteria's agreement and each type's sizes, depths and shapes.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("criterion", po::value(&criterion), "what makes a void void-in-cloud: velocity (default), density-smoothed or density-raw")
        ("factor", po::value(&factor), "the raw density criterion's radius in R_v (default 2)")
        ("definition", po::value(&definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "every resolved void with a radius, not only the distinct ones")
        ("centres", po::value(&centres_file), "measure these voids instead: a text file of 'fx fy fz r_v_mpc [match_mpc]' lines (box fractions, Mpc); an R_v of nan takes the R_v of the catalogue's void nearest the centre, if within match_mpc")
        ("match-frac", po::value(&match_frac), "with --centres: the match distance, as a fraction of the box, of a line without match_mpc (default: no match)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples of the void-in-cloud fraction (default 1000)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("environment", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty() || out.empty()) {
        say("lamina environment: give the output and -o <table.h5> ('lamina environment --help')");
        return 2;
    }
    for (auto& ch : criterion)
        if (ch == '-') ch = '_';
    if (criterion != "velocity" && criterion != "density_smoothed" && criterion != "density_raw")
        return say("lamina environment: --criterion must be velocity, density-smoothed or density-raw"), 2;
    if (definition != "crossing" && definition != "delta08" && definition != "ridge")
        return say("lamina environment: --definition must be crossing, delta08 or ridge"), 2;
    if (!(factor > 0)) return say("lamina environment: --factor must be positive"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina environment: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic) {
            say("lamina environment: " + in.root + ": the environment needs a periodic 3D box");
            return 1;
        }
        // the voids: the catalogue's sample, or the centres given
        std::vector<std::array<double, 3>> centres;
        std::vector<double> r_v, match;
        std::vector<int64_t> rows;
        CatalogueResult cr;
        const bool given = !centres_file.empty();
        double sigma_mpc = 0;
        if (given) {
            std::ifstream f(centres_file);
            if (!f) throw std::runtime_error("cannot read " + centres_file);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ls(line);
                std::array<double, 3> c{};
                double r = NAN, m = NAN;
                if (!(ls >> c[0] >> c[1] >> c[2])) continue;
                std::string tok;
                if (ls >> tok) r = parse_number(tok);
                if (ls >> tok) m = parse_number(tok);
                centres.push_back(c);
                r_v.push_back(r);
                match.push_back(m);
                rows.push_back(int64_t(rows.size()));
            }
            sigma_mpc = o.smooth_cells > 0 ? o.smooth_cells * in.frame.cell_mpc
                      : o.smooth_mpc > 0 ? o.smooth_mpc : 10.0 * (in.full_box_mpc / 512.0);
            // a centre without an R_v: the catalogue's nearest void (voids.match_catalog_void), its crossing R_v
            bool need = false;
            for (size_t i = 0; i < r_v.size(); i++) need |= !std::isfinite(r_v[i]) && (std::isfinite(match[i]) || std::isfinite(match_frac));
            if (need) {
                try {
                    cr = catalogue_for(in, o, "lamina environment", say);
                } catch (const CatalogueRefused& e) {
                    say(std::string("lamina environment: ") + e.what());
                    return 1;
                }
                sigma_mpc = cr.sigma_mpc;
                const VoidCatalogue& cat = cr.cat;
                const std::vector<double> rv_cat = r_v_mpc_of(cat, "crossing");
                const double box = cat.frame.cell_mpc * double(cat.frame.n);
                for (size_t i = 0; i < r_v.size(); i++) {
                    const double within = std::isfinite(match[i]) ? match[i] / box : match_frac;
                    if (std::isfinite(r_v[i]) || !std::isfinite(within) || cat.size() == 0) continue;
                    double best = INFINITY;
                    size_t j = 0;
                    for (size_t q = 0; q < cat.size(); q++) {
                        double ss = 0;
                        for (int a = 0; a < 3; a++) {
                            double d = (double(cat.coords[q][size_t(a)]) + 0.5) / double(cat.frame.n) - centres[i][size_t(a)];
                            d -= std::nearbyint(d);
                            ss += d * d;
                        }
                        const double dist = std::sqrt(ss);
                        if (dist < best) best = dist, j = q;
                    }
                    if (best <= within) r_v[i] = rv_cat[j];
                }
            }
        } else {
            try {
                cr = catalogue_for(in, o, "lamina environment", say);
            } catch (const CatalogueRefused& e) {
                say(std::string("lamina environment: ") + e.what());
                return 1;
            }
            sigma_mpc = cr.sigma_mpc;
            const VoidCatalogue& cat = cr.cat;
            const std::vector<double> rv_all = r_v_mpc_of(cat, definition);
            std::vector<uint8_t> sel(cat.size());
            for (size_t i = 0; i < cat.size(); i++) sel[i] = cat.well_resolved[i] && std::isfinite(rv_all[i]);
            if (!keep_overlaps) sel = distinct_mask(cat, sel);
            for (size_t i = 0; i < cat.size(); i++)
                if (sel[i]) {
                    rows.push_back(int64_t(i));
                    std::array<double, 3> c{};
                    for (int a = 0; a < 3; a++) c[size_t(a)] = (double(cat.coords[i][size_t(a)]) + 0.5) / double(cat.frame.n);
                    centres.push_back(c);
                    r_v.push_back(rv_all[i]);
                }
        }
        // the grids: raw density, 1 + the smoothed contrast, the velocity, at the finest block size that fits
        // given centres: only --criterion's grid besides the raw density (classify_tracks)
        const bool has_vel = !in.field_path("velocity").empty() && (!given || criterion == "velocity");
        const bool use_smoothed = !given || criterion == "density_smoothed";
        if (criterion == "velocity" && !has_vel) {
            say("lamina environment: no velocity grid for " + in.root + ": the velocity criterion needs one "
                "(choose --criterion density-smoothed or density-raw)");
            return 1;
        }
        const int kp = blocks_that_fit(in, o, 4.0 + (use_smoothed ? 4.0 : 0.0) + (has_vel ? 12.0 : 0.0));
        if (!kp) {
            say("lamina environment: " + in.root + ": the grids do not fit in 60% of the RAM; give --memory-gb");
            return 1;
        }
        const double cell = in.frame.cell_mpc * kp;
        Grid<float> density = read_density(in, kp);
        Grid<float> smoothed;
        if (use_smoothed) {
            smoothed = density;
            density_contrast_inplace(smoothed);
            gaussian_filter(smoothed, sigma_cells_at(in, o, sigma_mpc, kp), Edge::wrap);
            for (auto& v : smoothed.v) v = v + 1.0f;
        }
        VecGrid velocity = has_vel ? read_velocity(in, kp) : VecGrid{};
        std::string cosmo_source;
        const theory::Cosmo cosmo = theory::snapshot_cosmology(in.root, &cosmo_source);
        const Environment env = measure_environment(density, centres, r_v, cell, factor, velocity.n ? &velocity : nullptr,
                                                    use_smoothed ? &smoothed : nullptr, in.redshift, criterion, cosmo);
        velocity.release();
        // the rows the criterion keeps (classify_catalog), with the catalogue's shapes
        std::vector<size_t> k;
        for (size_t i = 0; i < env.kept.size(); i++)
            if (env.kept[i]) k.push_back(i);
        auto pick = [&](const std::vector<double>& v) {
            std::vector<double> o2;
            for (size_t i : k) o2.push_back(v[i]);
            return o2;
        };
        auto pick8 = [&](const std::vector<uint8_t>& v) {
            std::vector<uint8_t> o2;
            for (size_t i : k) o2.push_back(v[i]);
            return o2;
        };
        std::map<std::string, std::vector<double>> q;
        q["delta_enclosed"] = pick(env.delta_enclosed);
        q["delta_smoothed_enclosed"] = pick(env.delta_smoothed_enclosed);
        q["v_shell_kms"] = pick(env.v_shell_kms);
        q["v_shell_norm"] = pick(env.v_shell_norm);
        q["r_v_mpc"] = pick(r_v);
        std::vector<int64_t> index;
        std::vector<double> centre_frac, profile, enclosed;
        const size_t nb = env.bins.size();
        for (size_t i : k) {
            index.push_back(rows[i]);
            centre_frac.insert(centre_frac.end(), centres[i].begin(), centres[i].end());
            profile.insert(profile.end(), env.profile.begin() + long(i * nb), env.profile.begin() + long((i + 1) * nb));
            const std::vector<double> e = enclosed_contrast(env.bins, env.profile.data() + i * nb);
            enclosed.insert(enclosed.end(), e.begin(), e.end());
        }
        for (const char* key : {"delta_c", "e", "p", "b_over_a", "c_over_a", "r_eff_mpc"}) q[key].assign(k.size(), NAN);
        if (!given) {
            const VoidCatalogue& cat = cr.cat;
            for (size_t t = 0; t < k.size(); t++) {
                const size_t row = size_t(index[t]);
                q["delta_c"][t] = double(cat.delta_values[row]);
                q["e"][t] = cat.bbks[row][0];
                q["p"][t] = cat.bbks[row][1];
                q["b_over_a"][t] = cat.axis_ratios[row][0];
                q["c_over_a"][t] = cat.axis_ratios[row][1];
                q["r_eff_mpc"][t] = double(cat.r_eff_mpc[row]);
            }
        }
        const std::vector<uint8_t> vic = pick8(env.vic);
        std::map<std::string, std::vector<uint8_t>> vics{{"velocity", pick8(env.vic_velocity)},
                                                         {"density_smoothed", pick8(env.vic_density_smoothed)},
                                                         {"density_raw", pick8(env.vic_density_raw)}};
        // the summary (plot_void_environment.snapshot_summary)
        const std::array<double, 3> f = vic_fraction(vic, n_boot, seed);
        int64_t n_s = 0;
        for (auto v : vic) n_s += v;
        auto measured = [&](const std::string& c) {
            return std::find(env.measured.begin(), env.measured.end(), c) != env.measured.end();
        };
        TableWriter tw(out);
        tw.attr("format", "lamina-void-environment-1");
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("centres", centres_file);
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("criterion", criterion);
        tw.attr("factor", factor);
        tw.attr("definition", definition);
        tw.attr("distinct", !keep_overlaps);
        tw.attr("sigma_mpc", sigma_mpc);
        tw.attr("cell_mpc", given ? in.frame.cell_mpc : cr.cat.frame.cell_mpc);
        tw.attr("box_mpc", in.full_box_mpc);
        tw.attr("n_grid", given ? in.n : cr.cat.frame.n);
        tw.attr("grid_coarsen", int64_t(kp));
        tw.attr("redshift", in.redshift);
        theory::write_cosmology(tw, cosmo, cosmo_source);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("n_sample", int64_t(rows.size()));
        tw.attr("dropped", env.dropped);
        tw.attr_strings("measured", env.measured);
        tw.f64("shell", {env.shell[0], env.shell[1]});
        tw.f64("bins", env.bins);
        tw.i64("index", index);
        for (const auto& [key, v] : q) tw.f64(key, v);
        tw.u8("vic", vic);
        for (const auto& [c, v] : vics) tw.u8("vic_" + c, v);
        tw.f64("center_frac", centre_frac, {hsize_t(k.size()), 3});
        tw.f64("profile", profile, {hsize_t(k.size()), hsize_t(nb)});
        tw.f64("profile_enclosed", enclosed, {hsize_t(k.size()), hsize_t(nb)});      // Delta(<r) of each profile
        // the figure's mean profile of each type (np.nanmean over the type's voids, bin by bin: rows summed in order)
        for (const char* t : {"R", "S"}) {
            for (const auto& [name, rows] : {std::pair<std::string, const std::vector<double>*>{"profile", &profile},
                                             {"profile_enclosed", &enclosed}}) {
                std::vector<double> sum(nb, 0.0), cnt(nb, 0.0);
                int64_t members = 0;
                for (size_t i = 0; i < vic.size(); i++) {
                    if ((t[0] == 'S') != bool(vic[i])) continue;
                    members++;
                    for (size_t b = 0; b < nb; b++) {
                        const double x = (*rows)[i * nb + b];
                        if (!std::isnan(x)) sum[b] += x, cnt[b] += 1.0;
                    }
                }
                for (size_t b = 0; b < nb; b++) sum[b] = cnt[b] > 0 ? sum[b] / cnt[b] : NAN;
                if (members) tw.f64(name + "_mean_" + t, sum);
            }
        }
        if (given) tw.f64("given_r_v_mpc", r_v);                // every line's R_v, the catalogue's where it was matched
        tw.attr("n", int64_t(vic.size()));
        tw.attr("n_S", n_s);
        tw.attr("n_R", int64_t(vic.size()) - n_s);
        tw.attr("f_vic", f[0]);
        tw.attr("f_vic_lo", f[1]);
        tw.attr("f_vic_hi", f[2]);
        tw.attr("n_boot", int64_t(n_boot));
        std::map<std::string, std::vector<uint8_t>> finite;
        for (const char* c : kEnvCriteria) {
            const std::string cs = c;
            const std::vector<double>& m = q[deciding(cs)];
            std::vector<uint8_t> ok(m.size());
            int64_t cnt = 0, hit = 0;
            for (size_t i = 0; i < m.size(); i++) {
                ok[i] = measured(cs) && std::isfinite(m[i]);
                if (ok[i]) {
                    cnt++;
                    hit += vics[cs][i];
                }
            }
            tw.attr("f_vic_" + cs, cnt ? double(hit) / double(cnt) : NAN);
            tw.attr("n_" + cs, cnt);
            // classify.agreement's finite test: the velocity by its km/s
            const std::vector<double>& fm = cs == "velocity" ? q["v_shell_kms"] : m;
            finite[cs].resize(fm.size());
            for (size_t i = 0; i < fm.size(); i++) finite[cs][i] = std::isfinite(fm[i]);
        }
        for (size_t a = 0; a < kEnvCriteria.size(); a++)
            for (size_t b = a + 1; b < kEnvCriteria.size(); b++) {
                const std::string ca = kEnvCriteria[a], cb = kEnvCriteria[b];
                double frac = NAN;
                int64_t nb2 = 0;
                if (measured(ca) && measured(cb)) {
                    int64_t same = 0;
                    for (size_t i = 0; i < vic.size(); i++)
                        if (finite[ca][i] && finite[cb][i]) {
                            nb2++;
                            same += vics[ca][i] == vics[cb][i];
                        }
                    frac = nb2 ? double(same) / double(nb2) : NAN;
                }
                tw.attr("agree_" + ca + "__" + cb, frac);
                tw.attr("agree_" + ca + "__" + cb + "_n", nb2);
            }
        for (const char* key : kQuantities)
            for (const char* t : {"R", "S"}) {
                std::vector<double> x;
                for (size_t i = 0; i < vic.size(); i++)
                    if ((t[0] == 'S') == bool(vic[i]) && std::isfinite(q[key][i])) x.push_back(q[key][i]);
                tw.f64(std::string(key) + "_" + t + "_pct", np_percentiles(x, {16.0, 50.0, 84.0}));
            }
        tw.close();
        say("lamina environment: " + std::to_string(vic.size()) + " voids, " + std::to_string(n_s) + " void-in-cloud, " +
            std::to_string(int64_t(vic.size()) - n_s) + " void-in-void: f_vic = " + fmt_g(f[0], 4) + " [" + fmt_g(f[1], 4) +
            ", " + fmt_g(f[2], 4) + "] by " + criterion + (env.dropped ? " (" + std::to_string(env.dropped) + " beyond the wrap rule)" : "") +
            " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina environment: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
