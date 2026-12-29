// lamina critical: the critical points of one field of an output, smoothed: minima, 1-saddles, 2-saddles and maxima
// (critical.h: the 'morse' rule by default, the thesis's with --method thesis), with each point's position, value,
// nu = (value - mean) / std, the Hessian's eigenvalues, its persistence (morse) and whether it is also the extremum of its
// footprint box (the void catalogue's rule). One JSON line on stdout (Explore reads it), kept in --cache-dir.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#include "../../env_knobs.h"
#include "../base/cli.h"
#include "../voids/critical.h"
#include "../grids/grid_input.h"
#include "../base/ndfilter.h"
#include "../runs/run_times.h"
#include "../grids/smooth3d.h"
#include "../grids/spectral.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/voids.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr const char* kFormat = "lamina-critical-9";   // 7: persistence partners first; 8: strong in the cut's units; 9: partner radius 0.1 sigma, matched copy
// the fields that have critical points worth drawing: smooth scalars (not counts, flags or vectors)
constexpr const char* kFields[] = {"density", "potential", "divergence", "dispersion", "mass_flux_divergence", "scalar"};

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string json_quote(const std::string& s) { return py_json_dumps(json::value(s)); }

void num(std::string& o, double v, int digits = 7) {
    if (!std::isfinite(v)) {
        o += "null";
        return;
    }
    char b[40];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    o += b;
}

}  // namespace

int run_critical(int argc, char** argv) {
    std::string path, field = "density", grid, method = "morse", estimator, cache_dir;
    double smooth_mpc = 0, smooth_cells = 0, box_mpc = 0, grad_threshold = 0.1;
    int footprint = 0, threads = 0;
    bool python = false, no_persistence = false, force = false, status = false;
    po::options_description opts(
        "lamina critical <output> [options]\n\n"
        "The minima, saddles and maxima of one field, smoothed with a Gaussian. morse (the default) finds all of them, so on a "
        "periodic box N_min - N_1s + N_2s - N_max = 0, and ranks them by persistence; --method thesis is the thesis's rule. "
        "One line of JSON on stdout.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("field", po::value(&field), "density (the contrast), potential, divergence, dispersion, mass_flux_divergence "
                                     "or scalar (default density)")
        ("grid", po::value(&grid), "the grid file of the field, when it is not the output's own")
        ("method", po::value(&method), "morse (default) or thesis")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in Mpc (default: 10 cells of a 512^3 grid of the box)")
        ("smooth-cells", po::value(&smooth_cells), "the Gaussian's sigma in cells of this grid")
        ("footprint", po::value(&footprint), "the box of the extrema rule (cells; default: the void catalogue's)")
        ("gradient-threshold", po::value(&grad_threshold), "thesis: a saddle's gradient, as a fraction of the largest")
        ("python", po::bool_switch(&python), "thesis: float32 spectral derivatives, as the Python pipeline")
        ("no-persistence", po::bool_switch(&no_persistence), "morse: skip the persistence")
        ("estimator", po::value(&estimator), "ps | dtfe for a snapshot folder (default: PS-DTFE when present)")
        ("box", po::value(&box_mpc), "a cubic box of this many Mpc, when the output does not say")
        ("cache-dir", po::value(&cache_dir), "keep the result here and reuse it while it matches")
        ("force", po::bool_switch(&force), "find them again even when a kept result matches")
        ("status", po::bool_switch(&status), "find nothing: print as JSON whether a kept result matches")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("critical", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty()) return say("lamina critical: give the output ('lamina critical --help')"), 2;
    if (smooth_mpc > 0 && smooth_cells > 0) return say("lamina critical: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (method != "morse" && method != "thesis") return say("lamina critical: --method is morse or thesis"), 2;
    bool known = false;
    for (const char* f : kFields) known = known || field == f;
    if (!known) return say("lamina critical: --field must be one of density, potential, divergence, dispersion, "
                           "mass_flux_divergence, scalar"), 2;
    if (!grid.empty() && field == "density") return say("lamina critical: --grid is not for the density"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    InputOverrides ov;
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3) return say("lamina critical: " + in.root + ": critical points need a 3D output"), 1;
        const bool periodic = in.frame.periodic;
        if (!grid.empty() && !fs::is_regular_file(grid)) return say("lamina critical: cannot read " + grid), 1;
        const bool from_density = field == "density" || (field == "potential" && grid.empty());
        if (field == "potential" && from_density && !periodic)
            return say("lamina critical: the potential needs a periodic box, not a region"), 1;
        const std::string src = !grid.empty() ? grid : field == "potential" ? in.density_path : in.field_path(field);
        if (src.empty()) return say("lamina critical: this output has no " + field + " grid"), 1;
        const double cell = in.frame.cell_mpc;
        const double sigma_mpc = smooth_cells > 0 ? smooth_cells * cell
                               : smooth_mpc > 0 ? smooth_mpc : 10.0 * (in.full_box_mpc / 512.0);
        const double sigma = sigma_mpc / cell;
        const int fp = footprint > 0 ? footprint : footprint_for(sigma);
        // the JSON printed: "eig_mpc2" is in 1/Mpc^2 for the density's contrast alone, so another field's says its unit
        auto print = [&](std::string text) {
            if (field != "density")
                if (const size_t at = text.find(",\"points\":{"); at != std::string::npos)
                    text.insert(at, ",\"eig_unit\":\"unit of value per Mpc^2\"");
            std::cout << text << std::flush;
        };
        // a kept result
        const FileStamp st = file_stamp(src);
        std::ostringstream id;
        id << kFormat << "|" << src << "|" << st.size << "|" << st.mtime_ns << "|" << field << "|" << method << "|"
           << fmt_g(sigma, 10) << "|" << fp << "|" << fmt_g(grad_threshold, 10) << "|" << python << "|" << no_persistence
           << "|" << periodic << "|" << fmt_g(cell, 12) << "|" << fmt_g(in.frame.lo_mpc[0], 12) << ","
           << fmt_g(in.frame.lo_mpc[1], 12) << "," << fmt_g(in.frame.lo_mpc[2], 12);
        fs::path keep;
        if (!cache_dir.empty()) {
            char hx[20];
            std::snprintf(hx, sizeof hx, "%016zx", std::hash<std::string>{}(id.str()));
            keep = fs::path(cache_dir) / "critical" / (std::string(hx) + ".json");
            if (!force && fs::is_regular_file(keep)) {
                const std::string text = read_text(keep.generic_string());
                if (text.find("\"id\":" + json_quote(id.str())) != std::string::npos) {
                    if (status) return std::cout << "{\"state\":\"cached\"}" << std::endl, 0;
                    say("lamina critical: " + keep.generic_string() + " (kept)");
                    print(text);
                    return 0;
                }
            }
        }
        if (status) return std::cout << "{\"state\":\"absent\"}" << std::endl, 0;
        if (method == "morse" && in.n > critical::kMaxGrid)
            return say("lamina critical: grids over " + std::to_string(critical::kMaxGrid) + "³ are not supported"), 1;
        say("lamina critical: " + in.root + ": " + field + ", " + std::to_string(in.n) + "^3 cells, sigma " +
            fmt_g(sigma, 4) + " cells = " + fmt_g(sigma_mpc, 4) + " Mpc, " + method);
        StageClock clock;
        // progress lines for the app ('lamina critical: progress 0.42 smooth'): each step's share of the whole,
        // measured on 512^3 grids, the steps done so far summed
        const std::vector<std::pair<std::string, double>> share = {
            {"read", 0.28}, {"smooth", 0.45}, {"classify", 0.13}, {"polish", 0.01}, {"minima pairs", 0.01},
            {"maxima pairs", 0.01}, {"boxes", 0.02}, {"split", 0.05}, {"write", 0.04}};
        const auto t_start = std::chrono::steady_clock::now();
        auto progress = [&](const char* step) {
            double f = 0;
            for (const auto& [name, w] : share) {
                f += w;
                if (name == step) break;
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            char b[120];
            std::snprintf(b, sizeof b, "lamina critical: progress %.3f %s (%.1f s)", std::min(1.0, f), step, secs);
            say(b);
        };
        Grid<float> g;
        if (from_density) {
            g = read_density(in, 1);
            progress("read");
            const float rho_mean = density_contrast_inplace(g);
            gaussian_smooth(g, sigma, periodic ? Edge::wrap : Edge::reflect);
            if (field == "potential") {
                SpectrumD spec(g);
                g.release();
                g = potential(spec, cell, double(rho_mean), true);
            }
        } else {
            g = read_field(in, field, 1, grid);
            if (g.n0 == 0) return say("lamina critical: this output has no " + field + " grid"), 1;
            progress("read");
            gaussian_smooth(g, sigma, periodic ? Edge::wrap : Edge::reflect);
        }
        clock.mark("smooth");
        progress("smooth");
        critical::Options co;
        co.method = method;
        co.footprint = fp;
        co.gradient_threshold = grad_threshold;
        co.periodic = periodic;
        co.python_precision = python;
        co.persistence = !no_persistence;
        co.log_persistence = field == "density";   // (the Explore cut's units, as the JSON's "persistence")
        co.smooth_cells = sigma;
        if (method == "morse") co.step = progress;
        const critical::Result r = critical::find(g, co);
        clock.mark("critical points");
        // the field's range, for the persistence of the global extrema
        float lo = g.v.empty() ? 0.f : g.v[0], hi = lo;
#pragma omp parallel for reduction(min : lo) reduction(max : hi) schedule(static)
        for (int64_t i = 0; i < g.size(); i++) {
            lo = std::min(lo, g.v[size_t(i)]);
            hi = std::max(hi, g.v[size_t(i)]);
        }
        const double sd = r.std > 0 ? r.std : 1.0;
        const bool log_units = field == "density";
        std::string o = "{\"format\":\"";
        o += kFormat;
        o += "\",\"id\":" + json_quote(id.str());
        o += ",\"field\":" + json_quote(field) + ",\"method\":" + json_quote(method);
        o += ",\"grid\":" + json_quote(src) + ",\"n_grid\":" + std::to_string(in.n) + ",\"cell_mpc\":";
        num(o, cell, 17);
        o += ",\"box_mpc\":";
        num(o, cell * double(in.n), 17);
        o += ",\"lo_mpc\":[";
        for (int a = 0; a < 3; a++) {
            if (a) o += ',';
            num(o, in.frame.lo_mpc[size_t(a)], 17);
        }
        o += "],\"periodic\":";
        o += periodic ? "true" : "false";
        o += ",\"sigma_mpc\":";
        num(o, sigma_mpc, 10);
        o += ",\"sigma_cells\":";
        num(o, sigma, 10);
        o += ",\"footprint\":" + std::to_string(fp) + ",\"mean\":";
        num(o, r.mean, 10);
        o += ",\"std\":";
        num(o, r.std, 10);
        o += ",\"euler\":" + std::to_string(r.euler()) + ",\"persistence\":";
        o += method == "morse" && !no_persistence ? "true" : "false";
        o += ",\"persistence_unit\":";
        o += log_units ? "\"ln(1+delta)\"" : "\"nu\"";
        o += ",\"points\":{";
        const double inv_c2 = 1.0 / (cell * cell);
        for (int t = 0; t < 4; t++) {
            const auto& ps = r.points[size_t(t)];
            if (t) o += ',';
            o += '"';
            o += critical::kKindNames[t];
            o += "\":{\"count\":" + std::to_string(ps.size());
            o += ",\"pos_mpc\":[";
            for (size_t i = 0; i < ps.size(); i++)
                for (int a = 0; a < 3; a++) {
                    if (i || a) o += ',';
                    double x = ps[i].pos[size_t(a)] + 0.5;
                    if (periodic) x = std::fmod(x, double(in.n));
                    num(o, in.frame.lo_mpc[size_t(a)] + x * cell);
                }
            o += "],\"value\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                num(o, ps[i].value);
            }
            o += "],\"nu\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                num(o, (ps[i].value - r.mean) / sd, 6);
            }
            o += "],\"eig_mpc2\":[";
            for (size_t i = 0; i < ps.size(); i++)
                for (int a = 0; a < 3; a++) {
                    if (i || a) o += ',';
                    num(o, ps[i].eig[size_t(a)] * inv_c2, 6);
                }
            o += "],\"persistence_nu\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                const double p = ps[i].persistence;
                num(o, std::isinf(p) ? (double(hi) - double(lo)) / sd : p / sd, 6);
            }
            // the persistence the Explore cut uses: for the density in ln(1 + delta) (a ratio of densities: a void's
            // depth below its rim, which nu units squeeze to under 0.4 because delta >= -1), else in nu
            o += "],\"persistence\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                // the pair's ends in grid values (the point's own value is carried to its sub-cell position)
                const auto& c = ps[i].cell;
                const double p = ps[i].persistence, v = double(g.v[size_t(g.idx(c[0], c[1], c[2]))]);
                if (!log_units) {
                    num(o, std::isinf(p) ? (double(hi) - double(lo)) / sd : p / sd, 6);
                    continue;
                }
                double a = 0.0, b = 0.0;                     // the pair's upper and lower values
                if (std::isinf(p)) {
                    a = hi;
                    b = lo;
                } else if (t == 0 || t == 2) {               // a minimum (upper = its saddle), a 2-saddle (upper = its maximum)
                    a = v + p;
                    b = v;
                } else {                                     // a 1-saddle (lower = its minimum), a maximum (lower = its saddle)
                    a = v;
                    b = v - p;
                }
                num(o, a > -1.0 && b > -1.0 ? std::log1p(a) - std::log1p(b) : std::nan(""), 6);
            }
            o += "],\"box_extremum\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                o += ps[i].box_extremum ? '1' : '0';
            }
            o += "],\"split\":[";
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) o += ',';
                o += ps[i].split ? '1' : '0';
            }
            o += "]}";
        }
        o += "}}\n";
        if (!keep.empty()) {
            fs::create_directories(keep.parent_path());
            const fs::path tmp = keep.generic_string() + ".part";
            {
                std::ofstream f(tmp, std::ios::binary);
                f << o;
            }
            put_in_place(tmp.string(), keep.string());
        }
        progress("write");
        print(o);
        if (method == "morse" && !::Env::flag("LAMINA_BACKGROUND")) {
            auto t = times::smoothed_search("critical points", in.n, sigma, field);
            t.what = in.sim, t.engine = "CPU", t.peak_gb = times::own_peak_gb();
            t.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            times::record(t);
        }
        say("lamina critical: " + std::to_string(r.points[0].size()) + " minima, " + std::to_string(r.points[1].size()) +
            " 1-saddles, " + std::to_string(r.points[2].size()) + " 2-saddles, " + std::to_string(r.points[3].size()) +
            " maxima (Euler sum " + std::to_string(r.euler()) + ")");
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina critical: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
