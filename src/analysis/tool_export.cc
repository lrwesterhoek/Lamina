// lamina export: one output's void catalogue as a table for other programs, CSV and HDF5, one row per void with the
// units and descriptions of its columns and the settings the catalogue was built with (analyze.py export). The columns
// are those dtfelib/catalog.py's export wrote (same names, order and units, its values from lamina's catalogue: the
// rules it was built with set the semi-axes' and the ridge's descriptions), then the region edge flag and the raw
// density's -0.8 radii about the minimum and about the re-centred centre.
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "grid_input.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
namespace po = boost::program_options;

void say(const std::string& s) { std::cerr << s << std::endl; }

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// One column: its name, unit, description and values (kind: 'f' float64, 'i' int64, 'b' 0/1).
struct Column {
    std::string name, unit, description;
    char kind = 'f';
    std::vector<double> f;
    std::vector<int64_t> i;
    std::vector<uint8_t> b;
};

// One provenance entry: a string, a float or an integer (h5py's str, float, int attributes).
struct Prov {
    std::string key;
    char kind;            // 's', 'f', 'i'
    std::string s;
    double f = 0;
    int64_t i = 0;
};

std::string fmt_g9(double v) {
    if (!std::isfinite(v)) return "nan";
    char b[40];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

std::string prov_text(const Prov& p) {
    if (p.kind == 's') return p.s;
    if (p.kind == 'i') return std::to_string(p.i);
    return py_float_repr(p.f);
}

std::string utc_now() {
    char when[40];
    const std::time_t now = std::time(nullptr);
    std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%S+00:00", std::gmtime(&now));
    return when;
}

std::vector<Column> columns_of(const VoidCatalogue& cat) {
    const size_t n = cat.size();
    const VoidSettings& s = cat.settings;
    const double cell = cat.frame.cell_mpc;
    const auto& lo = cat.frame.lo_mpc;
    std::vector<Column> cols;
    auto add_f = [&](const std::string& name, const std::string& unit, const std::string& desc, std::vector<double> v) {
        Column c{name, unit, desc, 'f', std::move(v), {}, {}};
        cols.push_back(std::move(c));
    };
    auto add_i = [&](const std::string& name, const std::string& unit, const std::string& desc, std::vector<int64_t> v) {
        Column c{name, unit, desc, 'i', {}, std::move(v), {}};
        cols.push_back(std::move(c));
    };
    auto add_b = [&](const std::string& name, const std::string& desc, std::vector<uint8_t> v) {
        Column c{name, "0/1", desc, 'b', {}, {}, std::move(v)};
        cols.push_back(std::move(c));
    };
    auto per = [&](auto fn) {
        std::vector<double> v(n);
        for (size_t r = 0; r < n; r++) v[r] = fn(r);
        return v;
    };
    std::vector<double> nanfit(n);
    std::vector<uint8_t> resolved(n);
    for (size_t r = 0; r < n; r++) {
        resolved[r] = cat.well_resolved[r] ? 1 : 0;
        nanfit[r] = resolved[r] ? 1.0 : kNaN;
    }
    std::vector<int64_t> id(n);
    for (size_t r = 0; r < n; r++) id[r] = int64_t(r);
    add_i("id", "", "row index in lamina's catalogue (the file named catalogue_file in the header)", id);
    const char* axis_name[3] = {"ix", "iy", "iz"};
    for (int a = 0; a < 3; a++) {
        std::vector<int64_t> v(n);
        for (size_t r = 0; r < n; r++) v[r] = cat.coords[r][size_t(a)];
        add_i(axis_name[a], "cell", a == 0 ? "grid cell of the minimum of the smoothed delta, axis 0" : std::string("grid cell, axis ") + char('0' + a), v);
    }
    // the cell CENTRES ((i + 0.5) x cell from the grid's lower corner): where R_v, the profiles, the tracking and the
    // outlines centre every void
    auto centre = [&](const std::vector<Cell>& c, int a) {
        return per([&](size_t r) { return lo[size_t(a)] + (double(c[r][size_t(a)]) + 0.5) * cell; });
    };
    add_f("x_mpc", "Mpc", "position of the cell's CENTRE, axis 0 (the grid's lower corner + (cell index + 0.5) x cell size, where the profiles, R_v and the outlines put the void; comoving, h-free)", centre(cat.coords, 0));
    add_f("y_mpc", "Mpc", "position, axis 1", centre(cat.coords, 1));
    add_f("z_mpc", "Mpc", "position, axis 2", centre(cat.coords, 2));
    add_f("delta_c", "", "central density contrast of the SMOOTHED field at the minimum", per([&](size_t r) { return double(cat.delta_values[r]); }));
    const double cell2 = cell * cell;
    add_f("lambda1", "Mpc^-2", "Hessian eigenvalue of the smoothed delta, smallest (ascending; the catalogue holds cell^-2, divided by cell_mpc^2 here)", per([&](size_t r) { return cat.eigenvalues[r][0] / cell2; }));
    add_f("lambda2", "Mpc^-2", "Hessian eigenvalue, middle", per([&](size_t r) { return cat.eigenvalues[r][1] / cell2; }));
    add_f("lambda3", "Mpc^-2", "Hessian eigenvalue, largest", per([&](size_t r) { return cat.eigenvalues[r][2] / cell2; }));
    add_f("e_bbks", "", "BBKS ellipticity (lambda3 - lambda1) / (2 tr); NaN when tr <= 0", per([&](size_t r) { return cat.bbks[r][0]; }));
    add_f("p_bbks", "", "BBKS prolateness (lambda1 - 2 lambda2 + lambda3) / (2 tr); NaN when tr <= 0", per([&](size_t r) { return cat.bbks[r][1]; }));
    add_f("b_over_a", "", "axis ratio b/a from 1/sqrt(lambda); NaN when lambda1 <= 0 or the ratios are not ordered", per([&](size_t r) { return cat.axis_ratios[r][0]; }));
    add_f("c_over_a", "", "axis ratio c/a from 1/sqrt(lambda)", per([&](size_t r) { return cat.axis_ratios[r][1]; }));
    const std::string gate_axes = s.gate_rule == "size" ? "the semi-axes a_mpc, b_mpc, c_mpc" : "the curvature axes 2 cell / sqrt(|lambda|)";
    add_b("well_resolved", "ellipsoid fit within the resolution cuts (cut_* in the header, on " + gate_axes + ")" +
                               (s.underdense_only ? " at a minimum below the mean (delta_c < 0)" : "") +
                               "; the fit columns are NaN otherwise", resolved);
    std::vector<uint8_t> deep(n);
    for (size_t r = 0; r < n; r++) deep[r] = cat.deep[r] ? 1 : 0;
    add_b("deep", "central delta below deep_void_threshold (in the header)", deep);
    const std::string size_desc =
        s.size_rule == "half_depth" ? "cell sqrt(|delta_c| / |lambda|), where the fitted quadratic delta_c + lambda x^2 / 2 reaches delta_c / 2"
        : s.size_rule == "zero_crossing" ? "cell sqrt(2 |delta_c| / |lambda|), where the fitted quadratic delta_c + lambda x^2 / 2 reaches 0"
                                         : "2 cell / sqrt(|lambda|)";
    add_f("a_mpc", "Mpc", "ellipsoid semi-axis " + size_desc + ", largest (a >= b >= c: sorted by |lambda|)", per([&](size_t r) { return double(cat.semi_axes[r][0]) * nanfit[r]; }));
    add_f("b_mpc", "Mpc", "ellipsoid semi-axis, middle", per([&](size_t r) { return double(cat.semi_axes[r][1]) * nanfit[r]; }));
    add_f("c_mpc", "Mpc", "ellipsoid semi-axis, smallest", per([&](size_t r) { return double(cat.semi_axes[r][2]) * nanfit[r]; }));
    const std::vector<double> r_eff = r_eff_mpc_of(cat), r_v = r_v_mpc_of(cat, "crossing");
    add_f("r_eff_mpc", "Mpc", "effective radius (a b c)^(1/3)", per([&](size_t r) { return resolved[r] ? r_eff[r] : kNaN; }));
    add_f("r_v_mpc", "Mpc", "MEASURED void radius: where the spherically averaged smoothed delta around the minimum first rises to 0 (NaN without a crossing within r_v_max_sigma sigma / half the box)", r_v);
    add_f("r_v_delta08_mpc", "Mpc", "radius where the ENCLOSED smoothed density contrast Delta(<R) first reaches -0.8 going outward (r_v_delta08 in the header; NaN when the minimum is not below it or it is not reached within the search range)", r_v_mpc_of(cat, "delta08"));
    add_f("r_v_ridge_mpc", "Mpc",
          s.ridge_rule == "global"
              ? "radius of the maximum of the spherically averaged smoothed delta (the compensation ridge) within the R_v search range (NaN when the maximum is the outermost shell)"
              : "radius of the first maximum of the spherically averaged smoothed delta beyond R_v (the compensation ridge; NaN without one within the R_v search range)",
          r_v_mpc_of(cat, "ridge"));
    const bool measured = s.distinct_rule == "measured";
    if (measured) add_f("r_half_mpc", "Mpc", "where the spherically averaged smoothed delta around the minimum first rises to half its value there", per([&](size_t r) { return cat.r_half_cells[r] * cell; }));
    std::vector<uint8_t> with_rv(n);
    for (size_t r = 0; r < n; r++) with_rv[r] = resolved[r] && std::isfinite(r_v[r]);
    add_b("distinct", "well resolved, with an R_v, and no deeper well-resolved void holds its centre inside the sphere of " + std::string(measured ? "min(R_eff, r_half)" : "min(R_v, R_eff)") + " that void claims (deepest first; a void without R_v claims its R_eff but is never flagged): the profile / abundance sample", distinct_mask(cat, with_rv));
    add_f("ellipticity_fit", "", "1 - c/a of the ellipsoid fit", per([&](size_t r) { return double(cat.ellipticity[r]) * nanfit[r]; }));
    add_f("prolateness_fit", "", "(a^2 - b^2) / (a^2 - c^2) of the ellipsoid fit", per([&](size_t r) { return double(cat.prolateness[r]) * nanfit[r]; }));
    const char* comp = "xyz";
    for (int a = 0; a < 3; a++)
        add_f(std::string("major_") + comp[a], "", a == 0 ? "unit vector of the major axis (a), component 0" : std::string("major axis, component ") + char('0' + a),
              per([&](size_t r) { return double(cat.orientations[r][size_t(a * 3 + 0)]) * nanfit[r]; }));
    for (int a = 0; a < 3; a++)
        add_f(std::string("minor_") + comp[a], "", a == 0 ? "unit vector of the minor axis (c), component 0" : std::string("minor axis, component ") + char('0' + a),
              per([&](size_t r) { return double(cat.orientations[r][size_t(a * 3 + 2)]) * nanfit[r]; }));
    // lamina's own: the region edge and the raw density's radii
    std::vector<uint8_t> edge(n);
    for (size_t r = 0; r < n; r++) edge[r] = cat.edge[r] ? 1 : 0;
    add_b("edge", "a region's minimum within 2 sigma of its face (its shells leave the grid; always 0 on a periodic box)", edge);
    auto raw_of = [&](const std::vector<double>& cells) {
        return per([&](size_t r) { return r < cells.size() ? cells[r] * cell : kNaN; });
    };
    add_f("r_v_raw08_mpc", "Mpc", "radius where the ENCLOSED contrast of the RAW (unsmoothed) density about the minimum's cell centre, below raw_level there, first rises back to it going outward; measured for the well-resolved voids (NaN otherwise, when it never falls below the level or is still below it at the reach, raw_reach_frac of the box)", raw_of(cat.raw_r_cells));
    add_f("r_v_raw08rc_mpc", "Mpc", "the same radius about the re-centred centre (xrc_mpc, yrc_mpc, zrc_mpc)", raw_of(cat.rc_r_cells));
    const bool rc_on = s.raw && s.recentre && cat.rc_coords.size() == n;
    auto rc_centre = [&](int a) {
        return per([&](size_t r) {
            return rc_on && r < cat.raw_measured.size() && cat.raw_measured[r]
                       ? lo[size_t(a)] + (double(cat.rc_coords[r][size_t(a)]) + 0.5) * cell : kNaN;
        });
    };
    add_f("xrc_mpc", "Mpc", "the re-centred centre, axis 0: the cell centre where the search for the raw density's minimum near the void's minimum (on the raw density smoothed over rc_smooth_cells, within rc_search_frac of the radius) ended; NaN where not measured", rc_centre(0));
    add_f("yrc_mpc", "Mpc", "the re-centred centre, axis 1", rc_centre(1));
    add_f("zrc_mpc", "Mpc", "the re-centred centre, axis 2", rc_centre(2));
    return cols;
}

std::vector<Prov> provenance(const OutputInput& in, const CatalogueResult& cr, const CatalogueOptions& o,
                             double box_override) {
    const VoidCatalogue& cat = cr.cat;
    const VoidSettings& s = cat.settings;
    const double cell = cat.frame.cell_mpc, box = cat.frame.box_mpc();
    const double sigma_mpc = std::max(s.sigma_cells, 1.0) * cell;
    std::vector<Prov> p;
    auto str = [&](const std::string& k, const std::string& v) { p.push_back({k, 's', v, 0, 0}); };
    auto num = [&](const std::string& k, double v) { p.push_back({k, 'f', "", v, 0}); };
    auto ent = [&](const std::string& k, int64_t v) { p.push_back({k, 'i', "", 0, v}); };
    str("catalogue", "lamina void catalogue: minima of the smoothed density contrast (lamina voids)");
    str("format", "lamina-void-export-1");
    str("sim", in.sim);
    str("snapshot", in.snap);
    num("redshift", in.redshift);
    str("method", in.method);
    str("prefix", fs::path(in.root).filename().generic_string());
    str("grid", in.density_path);
    str("catalogue_file", cr.file);
    num("box_mpc", box);
    str("box_source", box_override > 0 ? "option" : in.box_known ? "header" : "cells");
    ent("grid_n", cat.frame.n);
    num("cell_mpc", cell);
    ent("coarsen", cr.k);
    ent("periodic", cat.frame.periodic ? 1 : 0);
    num("sigma_cells", s.sigma_cells);
    num("sigma_mpc", s.sigma_cells * cell);
    ent("footprint_cells", s.footprint);
    str("criterion", s.criterion);
    str("rules", rules_name(o));
    str("size_rule", s.size_rule);
    str("gate_rule", s.gate_rule);
    str("ridge_rule", s.ridge_rule);
    str("hessian", s.hessian);
    if (s.smoothing != "real") str("smoothing", s.smoothing);
    if (s.window_rule != "cells") str("window_rule", s.window_rule);
    if (s.distinct_rule != "fit") str("distinct_rule", s.distinct_rule);
    ent("underdense_only", s.underdense_only ? 1 : 0);
    num("deep_void_threshold", s.deep_threshold);
    num("cut_min_axis_mpc", s.min_axis_cells * cell);
    num("cut_max_axis_mpc", std::min(s.max_axis_sigma * sigma_mpc, s.max_axis_box_frac * box));
    num("cut_max_axis_ratio", s.max_axis_ratio);
    num("cut_min_axis_cells", s.min_axis_cells);
    num("cut_max_axis_sigma", s.max_axis_sigma);
    num("cut_max_axis_box_frac", s.max_axis_box_frac);
    str("void_gate", void_gate(o));
    num("r_v_step_sigma", s.rv_step_sigma);
    num("r_v_max_sigma", s.rv_max_sigma);
    ent("r_v_dirs", s.rv_dirs);
    ent("r_v_algorithm", s.rv_algorithm);
    num("r_v_delta08", s.rv_delta08);
    ent("raw_measured", s.raw ? 1 : 0);
    num("raw_level", s.raw_level);
    num("raw_step_cells", s.raw_step_cells);
    num("raw_reach_frac", s.raw_reach_frac);
    ent("raw_dirs", s.raw_dirs);
    ent("recentre", s.recentre ? 1 : 0);
    num("rc_smooth_cells", s.rc_smooth_cells);
    num("rc_search_frac", s.rc_search_frac);
    ent("rc_iter", s.rc_iter);
    ent("n_voids", int64_t(cat.size()));
    str("created", utc_now());
    return p;
}

// '# key: value' per provenance entry, '# name [unit]: description' per column, the header row, the rows (0/1, ints,
// floats to 9 significant digits, 'nan' for a value that is not finite): pandas.read_csv(path, comment='#').
std::string csv_text(const std::vector<Prov>& prov, const std::vector<Column>& cols, size_t n) {
    std::string t;
    for (const Prov& p : prov) t += "# " + p.key + ": " + prov_text(p) + "\n";
    for (const Column& c : cols) t += "# " + c.name + (c.unit.empty() ? "" : " [" + c.unit + "]") + ": " + c.description + "\n";
    for (size_t k = 0; k < cols.size(); k++) t += (k ? "," : "") + cols[k].name;
    t += "\n";
    for (size_t r = 0; r < n; r++) {
        for (size_t k = 0; k < cols.size(); k++) {
            const Column& c = cols[k];
            if (k) t += ',';
            t += c.kind == 'b' ? (c.b[r] ? "1" : "0") : c.kind == 'i' ? std::to_string(c.i[r]) : fmt_g9(c.f[r]);
        }
        t += "\n";
    }
    return t;
}

// root attributes = the provenance and 'columns' (the names in order); group 'voids' with one dataset per column
// (0/1 as int8), each with 'unit' and 'description'
void write_h5(const std::string& path, const std::vector<Prov>& prov, const std::vector<Column>& cols) {
    TableWriter tw(path);
    for (const Prov& p : prov) {
        if (p.kind == 's') tw.attr(p.key, p.s);
        else if (p.kind == 'i') tw.attr(p.key, p.i);
        else tw.attr(p.key, p.f);
    }
    std::vector<std::string> names;
    for (const Column& c : cols) names.push_back(c.name);
    tw.attr_strings("columns", names);
    tw.group("voids");
    for (const Column& c : cols) {
        const std::string ds = "voids/" + c.name;
        if (c.kind == 'b') tw.i8(ds, std::vector<int8_t>(c.b.begin(), c.b.end()));
        else if (c.kind == 'i') tw.i64(ds, c.i);
        else tw.f64(ds, c.f);
        tw.object_attr(ds, "unit", c.unit);
        tw.object_attr(ds, "description", c.description);
    }
    tw.close();
}

std::string default_stem(const OutputInput& in) {
    if (in.sim.empty() || in.snap.empty()) return "voids_" + fs::path(in.root).filename().generic_string();
    char z[40];
    if (std::isfinite(in.redshift)) std::snprintf(z, sizeof z, "%.2f", in.redshift);
    else std::snprintf(z, sizeof z, "unknown");
    return "voids_" + in.sim + "_" + in.method + "_" + in.snap + (in.prefix.empty() ? "" : "_" + in.prefix) + "_z" + z;
}

}  // namespace

int run_export(int argc, char** argv) {
    std::string path, out, stem, format = "both", estimator;
    double box_mpc = 0;
    int threads = 0;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina export <output> -o <folder> [options]\n\n"
        "The void catalogue as a table for other programs: <stem>.csv and <stem>.h5, one row per void, with each column's unit "
        "and description and the catalogue's settings. In pandas: read_csv(path, comment='#').\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the folder to write into (made when missing)")
        ("stem", po::value(&stem), "the files' name without suffix (default voids_<sim>_<method>_<snapshot>[_<prefix>]_z<redshift>)")
        ("format", po::value(&format), "csv, hdf5 or both (default)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("export", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty() || out.empty()) return say("lamina export: give the output and -o <folder> ('lamina export --help')"), 2;
    if (format != "csv" && format != "hdf5" && format != "both") return say("lamina export: --format must be csv, hdf5 or both"), 2;
    if (stem.find('/') != std::string::npos) return say("lamina export: --stem is a file name, without a folder"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina export: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        if (box_mpc > 0) ov.box_mpc = box_mpc;
        ov.estimator = estimator;
        const OutputInput in = find_output(path, ov);
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina export", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina export: ") + e.what());
            return 1;
        }
        const std::vector<Column> cols = columns_of(cr.cat);
        const std::vector<Prov> prov = provenance(in, cr, o, box_mpc);
        if (stem.empty()) stem = default_stem(in);
        fs::create_directories(out);
        std::vector<std::string> written;
        if (format != "hdf5") {
            const std::string p = (fs::path(out) / (stem + ".csv")).generic_string();
            write_text_atomic(p, csv_text(prov, cols, cr.cat.size()));
            written.push_back(p);
        }
        if (format != "csv") {
            const std::string p = (fs::path(out) / (stem + ".h5")).generic_string();
            write_h5(p, prov, cols);
            written.push_back(p);
        }
        std::string list;
        for (size_t k = 0; k < written.size(); k++) list += (k ? ", " : "") + written[k];
        say("lamina export: " + std::to_string(cr.cat.size()) + " voids -> " + list);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina export: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
