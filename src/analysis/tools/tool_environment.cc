// lamina environment: void-in-void versus void-in-cloud for one output, each void and the summary that
// plot_void_environment.py draws. Each distinct well-resolved void with an R_v is measured by every criterion
// whose grid the output has: the mean radial velocity of its 2-3 R_v shell (velocity), the smoothed density contrast
// within 3 R_v (density_smoothed) and the raw one within 'factor' R_v (density_raw); --criterion sets the type.
// With --centres the voids are given instead (one 'fx fy fz r_v_mpc [match_mpc]' line each, as the tracked voids are:
// plot_void_environment.classify_tracks) and measured by --criterion alone (and the raw density); a line whose R_v is
// not a number takes the crossing R_v of the catalogue's void nearest its centre when that lies within match_mpc (or
// --match-frac of the box for a line without one), so the catalogue is built only then. One HDF5 table (-o) holds the
// per-void measures and the summary.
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

#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../grids/smooth3d.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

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

// what a person asks for
struct Options {
    std::string path, out, estimator, criterion = "velocity", definition = "crossing", centres_file;
    double box_mpc = 0, factor = kEnvFactor, match_frac = NAN;
    int n_boot = 1000, threads = 0;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    CatalogueOptions cat;
    InputOverrides ov;
    bool given() const { return !centres_file.empty(); }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina environment <output> -o <table.h5> [options]\n\n"
        "Void-in-void against void-in-cloud: each distinct well-resolved void typed by its surroundings (--criterion), with "
        "the fraction of each type, their sizes, depths and shapes, and how far the criteria agree.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("criterion", po::value(&o.criterion), "what makes a void void-in-cloud: velocity (default), density-smoothed or density-raw")
        ("factor", po::value(&o.factor), "the raw density criterion's radius in R_v (default 2)")
        ("definition", po::value(&o.definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "every resolved void with a radius, not only the distinct ones")
        ("centres", po::value(&o.centres_file), "measure these voids instead: a file of 'fx fy fz r_v_mpc [match_mpc]' lines; r_v "
                                                "nan: the nearest catalogue void's")
        ("match-frac", po::value(&o.match_frac), "with --centres: match_mpc for lines without one, as a fraction of the box")
        ("n-boot", po::value(&o.n_boot), "bootstrap resamples of the void-in-cloud fraction (default 1000)")
        ("seed", po::value(&o.seed), "the bootstrap's random seed (default 0)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina environment --help')";
    if (o.criterion != "velocity" && o.criterion != "density_smoothed" && o.criterion != "density_raw")
        return "--criterion must be velocity, density-smoothed or density-raw";
    if (o.definition != "crossing" && o.definition != "delta08" && o.definition != "ridge")
        return "--definition must be crossing, delta08 or ridge";
    if (!(o.factor > 0)) return "--factor must be positive";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    return "";
}

// the voids measured: the catalogue's distinct ones, or the centres given
struct Sample {
    std::vector<std::array<double, 3>> centres;  // fractions of the box
    std::vector<double> r_v;                     // Mpc
    std::vector<int64_t> rows;                   // in the catalogue, or in the file
    CatalogueResult cr;                          // empty where only given centres are measured
    double sigma_mpc = 0;
};

// one 'fx fy fz r_v_mpc [match_mpc]' line each, the last number into 'match'
void read_centres(const std::string& file, Sample& s, std::vector<double>& match) {
    std::ifstream f(file);
    if (!f) throw std::runtime_error("cannot read " + file);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::array<double, 3> c{};
        double r = NAN, m = NAN;
        if (!(ls >> c[0] >> c[1] >> c[2])) continue;
        std::string tok;
        if (ls >> tok) r = parse_number(tok);
        if (ls >> tok) m = parse_number(tok);
        s.centres.push_back(c);
        s.r_v.push_back(r);
        match.push_back(m);
        s.rows.push_back(int64_t(s.rows.size()));
    }
}

// A centre without an R_v takes the crossing R_v of the catalogue's void nearest it, where that lies within match_mpc.
void match_catalogue(const VoidCatalogue& cat, const std::vector<double>& match, double match_frac, Sample& s) {
    const std::vector<double> rv_cat = r_v_mpc_of(cat, "crossing");
    const double box = cat.frame.cell_mpc * double(cat.frame.n);
    for (size_t i = 0; i < s.r_v.size(); i++) {
        const double within = std::isfinite(match[i]) ? match[i] / box : match_frac;
        if (std::isfinite(s.r_v[i]) || !std::isfinite(within) || cat.size() == 0) continue;
        double best = INFINITY;
        size_t j = 0;
        for (size_t q = 0; q < cat.size(); q++) {
            double ss = 0;
            for (int a = 0; a < 3; a++) {
                double d = (double(cat.coords[q][size_t(a)]) + 0.5) / double(cat.frame.n) - s.centres[i][size_t(a)];
                d -= std::nearbyint(d);
                ss += d * d;
            }
            const double dist = std::sqrt(ss);
            if (dist < best) best = dist, j = q;
        }
        if (best <= within) s.r_v[i] = rv_cat[j];
    }
}

Sample sample_of(const Options& o, const OutputInput& in) {
    Sample s;
    std::vector<double> match;
    bool need = !o.given();                      // the catalogue
    if (o.given()) {
        read_centres(o.centres_file, s, match);
        s.sigma_mpc = o.cat.smooth_cells > 0 ? o.cat.smooth_cells * in.frame.cell_mpc
                    : o.cat.smooth_mpc > 0   ? o.cat.smooth_mpc
                                             : 10.0 * (in.full_box_mpc / 512.0);
        for (size_t i = 0; i < s.r_v.size(); i++)
            need |= !std::isfinite(s.r_v[i]) && (std::isfinite(match[i]) || std::isfinite(o.match_frac));
    }
    if (!need) return s;
    s.cr = catalogue_for(in, o.cat, "lamina environment", say);
    s.sigma_mpc = s.cr.sigma_mpc;
    const VoidCatalogue& cat = s.cr.cat;
    if (o.given()) {
        match_catalogue(cat, match, o.match_frac, s);
        return s;
    }
    VoidSample voids = void_sample(cat, r_v_mpc_of(cat, o.definition), false, o.keep_overlaps);
    s.rows = std::move(voids.rows);
    s.r_v = std::move(voids.r);
    for (int64_t i : s.rows) {
        std::array<double, 3> c{};
        for (int a = 0; a < 3; a++) c[size_t(a)] = (double(cat.coords[size_t(i)][size_t(a)]) + 0.5) / double(cat.frame.n);
        s.centres.push_back(c);
    }
    return s;
}

struct Measured {
    int kp = 1;                                  // the grids were read in averages over kp^3 cells
    std::string cosmo_source;
    theory::Cosmo cosmo;
    Environment env;
};

// The grids: raw density, 1 + the smoothed contrast, the velocity, at the finest block size that fits; for given centres
// only --criterion's grid besides the raw density (classify_tracks).
Measured measure(const Options& o, const OutputInput& in, const Sample& s) {
    Measured m;
    const bool has_vel = !in.field_path("velocity").empty() && (!o.given() || o.criterion == "velocity");
    const bool use_smoothed = !o.given() || o.criterion == "density_smoothed";
    if (o.criterion == "velocity" && !has_vel)
        throw Refused("no velocity grid for " + in.root + ": the velocity criterion needs one "
                      "(choose --criterion density-smoothed or density-raw)");
    m.kp = blocks_that_fit(in, o.cat, 4.0 + (use_smoothed ? 4.0 : 0.0) + (has_vel ? 12.0 : 0.0));
    if (!m.kp) throw Refused(in.root + ": the grids do not fit in " + plan_room_text(o.cat) + ": give a larger --memory-gb");
    const double cell = in.frame.cell_mpc * m.kp;
    Grid<float> density = read_density(in, m.kp);
    Grid<float> smoothed;
    if (use_smoothed) {
        smoothed = density;
        density_contrast_inplace(smoothed);
        gaussian_smooth(smoothed, sigma_cells_at(in, o.cat, s.sigma_mpc, m.kp), Edge::wrap);
        for (auto& v : smoothed.v) v = v + 1.0f;
    }
    VecGrid velocity = has_vel ? read_velocity(in, m.kp) : VecGrid{};
    m.cosmo = theory::snapshot_cosmology(in.root, &m.cosmo_source);
    m.env = measure_environment(density, s.centres, s.r_v, cell, o.factor, velocity.n ? &velocity : nullptr,
                                use_smoothed ? &smoothed : nullptr, in.redshift, o.criterion, m.cosmo);
    return m;
}

// the voids the criterion keeps, with the catalogue's shapes
struct Kept {
    std::vector<int64_t> index;                  // their rows
    std::vector<double> centre_frac, profile, enclosed;        // (voids, 3), (voids, bins) twice
    std::map<std::string, std::vector<double>> q;
    std::vector<uint8_t> vic;                    // 1: void-in-cloud, by --criterion
    std::map<std::string, std::vector<uint8_t>> vics;          // by each
};

Kept keep(const Environment& env, const Sample& s, bool given) {
    Kept out;
    std::vector<size_t> k;
    for (size_t i = 0; i < env.kept.size(); i++)
        if (env.kept[i]) k.push_back(i);
    const auto pick = [&](const auto& v) {
        std::decay_t<decltype(v)> kept;
        for (size_t i : k) kept.push_back(v[i]);
        return kept;
    };
    out.q["delta_enclosed"] = pick(env.delta_enclosed);
    out.q["delta_smoothed_enclosed"] = pick(env.delta_smoothed_enclosed);
    out.q["v_shell_kms"] = pick(env.v_shell_kms);
    out.q["v_shell_norm"] = pick(env.v_shell_norm);
    out.q["r_v_mpc"] = pick(s.r_v);
    const size_t nb = env.bins.size();
    for (size_t i : k) {
        out.index.push_back(s.rows[i]);
        out.centre_frac.insert(out.centre_frac.end(), s.centres[i].begin(), s.centres[i].end());
        out.profile.insert(out.profile.end(), env.profile.begin() + long(i * nb), env.profile.begin() + long((i + 1) * nb));
        const std::vector<double> e = enclosed_contrast(env.bins, env.profile.data() + i * nb);
        out.enclosed.insert(out.enclosed.end(), e.begin(), e.end());
    }
    for (const char* key : {"delta_c", "e", "p", "b_over_a", "c_over_a", "r_eff_mpc"}) out.q[key].assign(k.size(), NAN);
    if (!given) {
        const VoidCatalogue& cat = s.cr.cat;
        for (size_t t = 0; t < k.size(); t++) {
            const size_t row = size_t(out.index[t]);
            out.q["delta_c"][t] = double(cat.delta_values[row]);
            out.q["e"][t] = cat.bbks[row][0];
            out.q["p"][t] = cat.bbks[row][1];
            out.q["b_over_a"][t] = cat.axis_ratios[row][0];
            out.q["c_over_a"][t] = cat.axis_ratios[row][1];
            out.q["r_eff_mpc"][t] = double(cat.r_eff_mpc[row]);
        }
    }
    out.vic = pick(env.vic);
    out.vics = {{"velocity", pick(env.vic_velocity)},
                {"density_smoothed", pick(env.vic_density_smoothed)},
                {"density_raw", pick(env.vic_density_raw)}};
    return out;
}

void write_source(TableWriter& tw, const Options& o, const OutputInput& in, const Sample& s, const Measured& m) {
    tw.attr("format", "lamina-void-environment-1");
    tw.attr("output", in.root);
    tw.attr("catalogue", s.cr.file);
    tw.attr("centres", o.centres_file);
    tw.attr("rules", rules_name(o.cat));
    tw.attr("criterion", o.criterion);
    tw.attr("factor", o.factor);
    tw.attr("definition", o.definition);
    tw.attr("distinct", !o.keep_overlaps);
    tw.attr("sigma_mpc", s.sigma_mpc);
    tw.attr("cell_mpc", o.given() ? in.frame.cell_mpc : s.cr.cat.frame.cell_mpc);
    tw.attr("box_mpc", in.full_box_mpc);
    tw.attr("n_grid", o.given() ? in.n : s.cr.cat.frame.n);
    tw.attr("grid_coarsen", int64_t(m.kp));
    tw.attr("redshift", in.redshift);
    theory::write_cosmology(tw, m.cosmo, m.cosmo_source);
    tw.attr("method", in.method);
    tw.attr("prefix", in.prefix);
    tw.attr("n_sample", int64_t(s.rows.size()));
    tw.attr("dropped", m.env.dropped);
    tw.attr_strings("measured", m.env.measured);
    tw.f64("shell", {m.env.shell[0], m.env.shell[1]});
    tw.f64("bins", m.env.bins);
}

// the mean profile of each type (np.nanmean over the type's voids, bin by bin: rows summed in order)
void write_mean_profiles(TableWriter& tw, const Kept& v, size_t nb) {
    for (const char* t : {"R", "S"}) {
        for (const auto& [name, rows] : {std::pair<std::string, const std::vector<double>*>{"profile", &v.profile},
                                         {"profile_enclosed", &v.enclosed}}) {
            std::vector<double> sum(nb, 0.0), cnt(nb, 0.0);
            int64_t members = 0;
            for (size_t i = 0; i < v.vic.size(); i++) {
                if ((t[0] == 'S') != bool(v.vic[i])) continue;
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
}

// each criterion's void-in-cloud fraction, and how often two of them agree
void write_criteria(TableWriter& tw, const std::vector<std::string>& there, const Kept& v) {
    const auto measured = [&](const std::string& c) { return std::find(there.begin(), there.end(), c) != there.end(); };
    std::map<std::string, std::vector<uint8_t>> finite;
    for (const char* c : kEnvCriteria) {
        const std::string cs = c;
        const std::vector<double>& m = v.q.at(deciding(cs));
        std::vector<uint8_t> ok(m.size());
        int64_t cnt = 0, hit = 0;
        for (size_t i = 0; i < m.size(); i++) {
            ok[i] = measured(cs) && std::isfinite(m[i]);
            if (ok[i]) {
                cnt++;
                hit += v.vics.at(cs)[i];
            }
        }
        tw.attr("f_vic_" + cs, cnt ? double(hit) / double(cnt) : NAN);
        tw.attr("n_" + cs, cnt);
        // two criteria are compared over the voids where both measures are finite: the velocity by its km/s
        const std::vector<double>& fm = cs == "velocity" ? v.q.at("v_shell_kms") : m;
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
                for (size_t i = 0; i < v.vic.size(); i++)
                    if (finite[ca][i] && finite[cb][i]) {
                        nb2++;
                        same += v.vics.at(ca)[i] == v.vics.at(cb)[i];
                    }
                frac = nb2 ? double(same) / double(nb2) : NAN;
            }
            tw.attr("agree_" + ca + "__" + cb, frac);
            tw.attr("agree_" + ca + "__" + cb + "_n", nb2);
        }
}

// the sizes, depths and shapes of each type
void write_quantities(TableWriter& tw, const Kept& v) {
    for (const char* key : kQuantities)
        for (const char* t : {"R", "S"}) {
            const std::vector<double>& all = v.q.at(key);
            std::vector<double> x;
            for (size_t i = 0; i < v.vic.size(); i++)
                if ((t[0] == 'S') == bool(v.vic[i]) && std::isfinite(all[i])) x.push_back(all[i]);
            tw.f64(std::string(key) + "_" + t + "_pct", np_percentiles(x, {16.0, 50.0, 84.0}));
        }
}

void measure_and_write(const Options& o) {
    const OutputInput in = find_output(o.path, o.ov);
    if (in.dim != 3 || !in.frame.periodic) throw Refused(in.root + ": the environment needs a periodic 3D box");
    const Sample s = sample_of(o, in);
    const Measured m = measure(o, in, s);
    const Kept v = keep(m.env, s, o.given());
    // the summary
    const std::array<double, 3> f = vic_fraction(v.vic, o.n_boot, o.seed);
    const int64_t n = int64_t(v.vic.size()), n_s = std::count(v.vic.begin(), v.vic.end(), uint8_t(1));

    TableWriter tw(o.out);
    write_source(tw, o, in, s, m);
    const hsize_t nk = v.vic.size(), nb = m.env.bins.size();
    tw.i64("index", v.index);
    for (const auto& [key, x] : v.q) tw.f64(key, x);
    tw.u8("vic", v.vic);
    for (const auto& [c, x] : v.vics) tw.u8("vic_" + c, x);
    tw.f64("center_frac", v.centre_frac, {nk, 3});
    tw.f64("profile", v.profile, {nk, nb});
    tw.f64("profile_enclosed", v.enclosed, {nk, nb});        // Delta(<r) of each profile
    write_mean_profiles(tw, v, nb);
    if (o.given()) tw.f64("given_r_v_mpc", s.r_v);           // every line's R_v, the catalogue's where it was matched
    tw.attr("n", n);
    tw.attr("n_S", n_s);
    tw.attr("n_R", n - n_s);
    tw.attr("f_vic", f[0]);
    tw.attr("f_vic_lo", f[1]);
    tw.attr("f_vic_hi", f[2]);
    tw.attr("n_boot", int64_t(o.n_boot));
    write_criteria(tw, m.env.measured, v);
    write_quantities(tw, v);
    tw.close();
    say("lamina environment: " + std::to_string(n) + " voids, " + std::to_string(n_s) + " void-in-cloud, " + std::to_string(n - n_s) +
        " void-in-void: f_vic = " + fmt_g(f[0], 4) + " [" + fmt_g(f[1], 4) + ", " + fmt_g(f[2], 4) + "] by " + o.criterion +
        (m.env.dropped ? " (" + std::to_string(m.env.dropped) + " too large for the box)" : "") + " -> " + o.out);
}

}  // namespace

int run_environment(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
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
    std::replace(o.criterion.begin(), o.criterion.end(), '-', '_');
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina environment: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina environment: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina environment: " + o.path + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
