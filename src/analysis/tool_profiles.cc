// lamina profiles: void-centred stacked profiles of one output (profiles.void_profiles + stack + fit_stack, the numbers
// of plot_void_profiles.py). Around each distinct well-resolved void of the catalogue, the spherical shell means of
// rho/rho_bar, of the radial velocity and of the single-stream fraction at r / R (R = R_v, or R_eff with --radius
// r_eff), stacked in bins of R with 16/84% bootstrap bands; the Hamaus, Sutter & Wandelt (2014) fit of each bin (in
// r / R_v) and the linear-theory v_r of each bin's stacked density. One HDF5 table (-o) holds it all; the figure is
// drawn from it. --overlay adds the stack of one R bin in the voids' own Hubble flow with its linear theory, v_r / v_lin
// and the interior single-stream fractions (plot_void_profile_evolution.evolution); --restack TABLE re-derives the
// stacks, fits and overlay from the per-void profiles an earlier run saved, without the grids; --reuse TABLE does so by
// itself where that table was measured from these very grids with these settings, and measures again where not.
// --fields measures further grids of the output on the same shells: each one's mean and median there, stacked as the mean over
// the voids of the means and the median over the voids of the medians. The median does not depend on the scale, linear or
// log, and a void whose shell is 0 (gas without metals, say) counts in it, where a mean of logarithms would lose the void.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

#include "../field_table.h"
#include "cli.h"
#include "fieldset.h"
#include "grid_input.h"
#include "npstats.h"
#include "pairwise_omp.h"
#include "proc.h"
#include "runlog.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

void say(const std::string& s) { std::cerr << s << std::endl; }

constexpr int kHswCurvePoints = 200;

// Whether --fields takes a grid: one number a cell that can be averaged, in the units it is stored in; and the dispersion,
// whose factor a is applied. Not what is measured anyway, nor the classes.
bool takes(const fieldtable::Row& r) {
    const std::string name = r.name;
    if (r.group == fieldtable::kMean || name == "density" || name == "streams" || name == "fold_class" || name == "nexus_class") return false;
    return name == "dispersion" || name == "potential" || (r.ncomp == 1 && r.velocity_exp < 0 && (fieldtable::same(r.coarse, "mean") || fieldtable::same(r.coarse, "gas-mass")));
}
const fieldtable::Row* taken(const std::string& name) {
    for (const auto& r : fieldtable::kRows)
        if (name == r.name && takes(r)) return &r;
    return nullptr;
}

// Such a grid; the dispersion in (km/s)^2, its float32 factor as FieldSet's
Grid<float> read_taken(const OutputInput& in, const std::string& name, int k) {
    Grid<float> g = read_field(in, name, k);
    if (const double e = taken(name)->velocity_exp; e >= 0) {
        if (!std::isfinite(in.redshift)) throw std::runtime_error(in.field_path(name) + ": no redshift in the snapshot header for its km/s");
        const float fac = float(std::pow(1.0 / (1.0 + in.redshift), e));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < g.size(); i++) g.v[size_t(i)] *= fac;
    }
    return g;
}

// The per-void profiles and what the stacks need of the output (measured from the grids, or read back with --restack).
struct Measured {
    Profiles prof;
    std::vector<int64_t> index;                  // catalogue rows
    std::vector<double> r, r_v, r_eff, delta_c;
    std::vector<double> interior_x, interior;    // (rows, x)
    double single_box = NAN, sigma_mpc = NAN, box_mpc = NAN, redshift = NAN;
    theory::Cosmo cosmo;                         // the snapshot header's (Planck 2015 where it has none)
    std::string cosmo_source = "planck2015";
    std::string radius;
    std::vector<double> default_edges;
    std::vector<FieldProfile> fields;            // of --fields
};

// the words of a list with commas, each once
std::vector<std::string> names_of(std::string list) {
    std::replace(list.begin(), list.end(), ',', ' ');
    std::vector<std::string> out;
    for (const std::string& w : runlog::py_split(list))
        if (std::find(out.begin(), out.end(), w) == out.end()) out.push_back(w);
    return out;
}

Measured read_back(const std::string& path) {
    const TableReader t(path);
    Measured m;
    std::vector<hsize_t> dims;
    m.prof.bins = t.f64("bins");
    const size_t nb = m.prof.bins.size();
    m.prof.density = t.f64("profile_density", &dims);
    const size_t rows = dims.empty() ? 0 : size_t(dims[0]);
    if (t.has("profile_v_r")) m.prof.v_r = t.f64("profile_v_r");
    if (t.has("profile_single")) m.prof.single = t.f64("profile_single");
    if (m.prof.density.size() != rows * nb) throw std::runtime_error(path + ": profile_density does not match its bins");
    m.prof.index.resize(rows);
    for (size_t i = 0; i < rows; i++) m.prof.index[i] = int64_t(i);
    m.prof.dropped = t.attr_i64("dropped");
    m.prof.m = int(t.attr_i64("points"));
    m.index = t.i64("index");
    m.r = t.f64("r_mpc");
    m.r_v = t.f64("r_v_mpc");
    m.r_eff = t.f64("r_eff_mpc");
    m.delta_c = t.f64("delta_c");
    if (t.has("single_interior")) {
        m.interior_x = t.f64("interior_x");
        m.interior = t.f64("single_interior");
    }
    m.single_box = t.attr_f64("single_box");
    m.sigma_mpc = t.attr_f64("sigma_mpc");
    m.box_mpc = t.attr_f64("box_mpc");
    m.redshift = t.attr_f64("redshift");
    m.cosmo = theory::read_cosmology(t, &m.cosmo_source);
    m.radius = t.attr_str("radius");
    m.default_edges = t.f64("default_edges");
    if (m.r.size() != rows || m.index.size() != rows) throw std::runtime_error(path + ": its per-void columns differ in length");
    if (h5::has_attr(t.id(), "fields"))
        for (const std::string& name : names_of(t.attr_str("fields"))) {
            FieldProfile f{name, t.f64("profile_" + name), t.f64("profile_" + name + "_median")};
            if (f.mean.size() != rows * nb || f.median.size() != rows * nb) throw std::runtime_error(path + ": profile_" + name + " does not match its bins");
            m.fields.push_back(std::move(f));
        }
    return m;
}

// plot_void_profile_evolution._boot_mean: the mean and the 16/84% of n_boot bootstrap means (numpy's draws from 'rng')
std::array<double, 3> boot_mean(std::vector<double> v, int n_boot, NumpyRng& rng) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.empty()) return {NAN, NAN, NAN};
    const int64_t n = int64_t(v.size());
    const double mean = np_mean(v.data(), n);
    if (n < 2) return {mean, NAN, NAN};
    std::vector<int64_t> draws;
    rng.below(n, int64_t(n_boot) * n, draws);
    std::vector<double> means(static_cast<size_t>(n_boot)), row(static_cast<size_t>(n));
    for (int b = 0; b < n_boot; b++) {
        for (int64_t k = 0; k < n; k++) row[size_t(k)] = v[size_t(draws[size_t(b * n + k)])];
        means[size_t(b)] = np_mean(row.data(), n);
    }
    const std::vector<double> q = np_percentiles(means, {16.0, 84.0});
    return {mean, q[0], q[1]};
}

// The overlay (plot_void_profile_evolution.evolution): the voids with R in [lo, hi) stacked with each void's v_r in its
// own Hubble flow at R (a H R), the linear theory -(1/3) f x Delta(<x) of the stacked density, v_r / v_lin at fixed x
// and the mean interior single-stream fractions with their bootstrap bands.
struct Overlay {
    Stack st;
    std::vector<double> v_lin, ratio_x{0.5, 1.0}, ratio, interior;
    bool fitted = false;
};

Overlay overlay_of(const Measured& m, double lo, double hi, int n_boot, int min_count) {
    Overlay o;
    const size_t nb = m.prof.bins.size(), rows = m.prof.rows();
    const Cosmology c = cosmology_at(m.redshift, m.cosmo);
    const double ah = c.a * c.h_z;
    Profiles p = m.prof;
    if (!p.v_r.empty())
        for (size_t t = 0; t < rows; t++)
            for (size_t j = 0; j < nb; j++) p.v_r[t * nb + j] = m.prof.v_r[t * nb + j] / (ah * m.r[t]);
    o.st = stack_profiles(p, m.r, {lo, hi}, n_boot, 0, min_count);
    o.v_lin.assign(nb, NAN);
    o.ratio.assign(o.ratio_x.size() * 3, NAN);
    if (o.st.count[0] >= min_count) {
        o.fitted = true;
        const std::vector<double> v = linear_v_r(m.prof.bins, o.st.density.mean.data(), 1.0, m.redshift, m.cosmo);
        for (size_t j = 0; j < nb; j++) o.v_lin[j] = v[j] / ah;
        if (o.st.has_v_r)
            for (size_t k = 0; k < o.ratio_x.size(); k++) {
                const double vl = np_interp({o.ratio_x[k]}, m.prof.bins, o.v_lin)[0];
                const std::vector<double>* parts[3] = {&o.st.v_r.mean, &o.st.v_r.lo, &o.st.v_r.hi};
                for (int q = 0; q < 3; q++)
                    o.ratio[k * 3 + size_t(q)] = np_interp({o.ratio_x[k]}, m.prof.bins, *parts[q])[0] / vl;
            }
    }
    if (!m.interior.empty()) {
        const size_t nx = m.interior_x.size();
        o.interior.assign(nx * 3, NAN);
        std::vector<size_t> sel;
        for (size_t t = 0; t < rows; t++)
            if (m.r[t] >= lo && m.r[t] < hi) sel.push_back(t);
        if (int64_t(sel.size()) >= min_count) {
            NumpyRng rng(0);
            for (size_t j = 0; j < nx; j++) {
                std::vector<double> v;
                for (size_t t : sel) v.push_back(m.interior[t * nx + j]);
                const auto b = boot_mean(v, n_boot, rng);
                std::copy(b.begin(), b.end(), o.interior.begin() + long(j * 3));
            }
        }
    }
    return o;
}

// What the per-void profiles depend on, for --reuse: this program, the grid files read (size and time of the last change,
// taken before they are read), the frame and the header's values, the options of the catalogue and of the shells. '' where
// that cannot be told: a stack of slices, a file without a stamp or one changed under two seconds ago (some disks keep whole
// seconds: another change within the same one would go unseen).
struct Origin {
    std::string text;
    int64_t newest_ns = 0;        // the last change of any grid file
};
Origin origin_of(const OutputInput& in, const CatalogueOptions& o, const std::string& measured, const std::vector<std::string>& fields) {
    Origin g;
    if (in.kind != "grids") return g;
    std::string t = "1;" + measured;
    auto num = [&](const char* name, double v) {
        char b[64];
        std::snprintf(b, sizeof b, ";%s=%.17g", name, v);
        t += b;
    };
    auto file = [&](const std::string& path) {
        const FileStamp st = file_stamp(path);
        t += ";" + path + ":" + std::to_string(st.size) + ":" + std::to_string(st.mtime_ns);
        return st;
    };
    if (!file(self_exe_path()).ok()) return g;
    const int64_t now = int64_t(std::time(nullptr)) * 1'000'000'000;
    std::vector<std::string> grids{"density", "velocity", "streams", "hidden_streams"};
    grids.insert(grids.end(), fields.begin(), fields.end());
    for (const std::string& field : grids) {
        const std::string path = in.field_path(field);
        t += ";" + field;
        if (path.empty()) continue;
        const FileStamp st = file(path);
        if (!st.ok() || st.mtime_ns > now - 2'000'000'000) return g;
        g.newest_ns = std::max(g.newest_ns, st.mtime_ns);
    }
    num("n", double(in.n)), num("bytes", in.bytes), num("cell", in.frame.cell_mpc), num("box", in.full_box_mpc);
    for (double lo : in.frame.lo_mpc) num("lo", lo);
    num("box_known", in.box_known), num("rho_bar", in.rho_bar), num("z", in.redshift);
    t += ";" + in.sim + ";" + in.snap + ";" + in.method + ";" + in.prefix;
    std::string source;
    const theory::Cosmo c = theory::snapshot_cosmology(in.root, &source);
    num("h", c.h), num("Om", c.omega_m), num("OL", c.omega_l), num("Ob", c.omega_b), num("s8", c.sigma8), num("ns", c.n_s);
    num("w0", c.de.w0), num("wa", c.de.wa), num("curvature", c.curvature);
    t += ";" + source;
    num("smooth_mpc", o.smooth_mpc), num("smooth_cells", o.smooth_cells), num("footprint", o.footprint);
    num("coarsen", o.coarsen), num("python", o.python);
    t += ";" + void_gate(o) + ";" + o.smoothing + (o.sparse ? ";sparse" : "");
    g.text = t;
    return g;
}
std::string stamp_text(const std::string& path) {
    const FileStamp st = file_stamp(path);
    return st.ok() ? std::to_string(st.size) + ":" + std::to_string(st.mtime_ns) : "";
}
// '': the table's per-void profiles are what measuring now would give; else why not
std::string not_current(const std::string& path, const Origin& now, int coarsen) {
    if (now.text.empty()) return "the grids cannot be told from others";
    const FileStamp own = file_stamp(path);
    if (!own.ok()) return "there is no such table";
    const TableReader t(path);
    if (!h5::has_attr(t.id(), "made_from") || t.attr_str("format") != "lamina-void-profiles-1") return "it does not say what it was made from";
    if (t.attr_str("made_from") != now.text) return "it was made from other grids, with other settings or by another program";
    if (own.mtime_ns <= now.newest_ns) return "it is older than the grids";
    if (t.attr_i64("profile_coarsen") != 1 || t.attr_i64("catalogue_coarsen") != std::max(1, coarsen))
        return "it was measured on block averages for want of memory";
    const std::string stamp = stamp_text(t.attr_str("catalogue"));
    if (stamp.empty() || stamp != t.attr_str("catalogue_stamp")) return "its void catalogue is gone or was built again";
    return "";
}

}  // namespace

int run_profiles(int argc, char** argv) {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing";
    double box_mpc = 0;
    int points = 400, n_boot = 200, min_count = 5, threads = 0;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> edges, overlay;
    std::string restack, reuse, fields_text;
    CatalogueOptions o;
    InputOverrides ov;
    std::string known;
    for (const auto& r : fieldtable::kRows)
        if (takes(r)) known += (known.empty() ? "" : ", ") + std::string(r.name);
    po::options_description opts(
        "lamina profiles <output> -o <table.h5> [options]\n\n"
        "The density, radial velocity and single-stream fraction around the voids, stacked in bins of their radius, with HSW "
        "(2014) fits and linear theory. <output> is a grid set's root ('<folder>/<prefix>'), its density file or a snapshot "
        "folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("sample", po::value(&sample), "resolved (default) or deep (also below the deep-void threshold)")
        ("radius", po::value(&radius), "r_v (default, the measured radius) or r_eff (the ellipsoid's)")
        ("definition", po::value(&definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "stack every void of the sample, not only the distinct ones")
        ("edges", po::value(&edges)->multitoken(), "radius bin edges in Mpc (default: a few smoothing lengths)")
        ("points", po::value(&points), "points per shell (default 400)")
        ("fields", po::value(&fields_text), "further grids of the output to measure, with commas between them (another name lists them)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples for the bands (default 200)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&min_count), "voids a radius bin needs to be stacked (default 5)")
        ("overlay", po::value(&overlay)->multitoken(), "LO HI: also the stack of the voids of LO to HI Mpc in their own Hubble "
                                                       "flow, with linear theory")
        ("restack", po::value(&restack), "TABLE: make the stacks and fits again from an earlier table's profiles")
        ("reuse", po::value(&reuse), "TABLE: take from this earlier table the profiles measured from the same grids with the same settings")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("profiles", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if ((path.empty() == restack.empty()) || out.empty()) {
        say("lamina profiles: give the output (or --restack TABLE) and -o <table.h5> ('lamina profiles --help')");
        return 2;
    }
    if (!overlay.empty() && (overlay.size() != 2 || !(overlay[1] > overlay[0])))
        return say("lamina profiles: --overlay takes two increasing numbers, LO HI in Mpc"), 2;
    if (sample != "resolved" && sample != "deep") return say("lamina profiles: --sample must be resolved or deep"), 2;
    if (radius != "r_v" && radius != "r_eff") return say("lamina profiles: --radius must be r_v or r_eff"), 2;
    if (definition != "crossing" && definition != "delta08" && definition != "ridge")
        return say("lamina profiles: --definition must be crossing, delta08 or ridge"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina profiles: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (points < 1 || n_boot < 1 || min_count < 0) return say("lamina profiles: --points and --n-boot must be positive"), 2;
    if (!edges.empty()) {
        bool rising = edges.size() >= 2;
        for (size_t i = 0; rising && i + 1 < edges.size(); i++) rising = edges[i + 1] > edges[i];
        if (!rising) return say("lamina profiles: --edges must be at least two increasing numbers"), 2;
    }
    const std::vector<std::string> fields = names_of(fields_text);
    for (const std::string& name : fields)
        if (!taken(name)) return say("lamina profiles: --fields cannot take '" + name + "', only " + known), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    try {
        Measured m;
        OutputInput in;
        CatalogueResult cr;
        int kp = 1;
        int64_t n_grid = 0, n_no_radius = 0, n_overlapping = 0;
        Origin origin;
        std::string kept;                  // the earlier table whose profiles are taken
        if (!restack.empty()) {
            if (!reuse.empty()) return say("lamina profiles: give --restack or --reuse, not both"), 2;
            if (vm.count("radius") || vm.count("sample") || vm.count("definition") || keep_overlaps || vm.count("points") || vm.count("fields"))
                return say("lamina profiles: --restack keeps the earlier table's voids and shells: no --radius, --sample, "
                           "--definition, --keep-overlaps, --points or --fields"), 2;
            bool other = o.python || o.sparse;
            for (const char* k : {"smooth-mpc", "smooth-cells", "footprint", "coarsen", "smoothing", "gate", "box-mpc"}) other = other || vm.count(k);
            if (other)
                return say("lamina profiles: --restack keeps the earlier table's catalogue: no --smooth-mpc, --smooth-cells, --footprint, "
                           "--coarsen, --smoothing, --gate, --sparse, --box-mpc or --python"), 2;
            m = read_back(restack);
            radius = m.radius;
            kept = restack;
        } else {
        in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic) {
            say("lamina profiles: " + in.root + ": the profiles need a periodic 3D box");
            return 1;
        }
        origin = origin_of(in, o, sample + ";" + radius + ";" + definition + ";" + (keep_overlaps ? "all" : "distinct") + ";" +
                                      std::to_string(points), fields);
        if (!reuse.empty()) {
            std::string why;
            try {
                why = not_current(reuse, origin, o.coarsen);
                if (why.empty()) m = read_back(reuse), kept = reuse;
            } catch (const std::exception& e) {
                why = e.what(), m = Measured{}, kept.clear();
            }
            say("lamina profiles: " + reuse + (why.empty() ? " was measured from these grids with these settings: its profiles are taken"
                                                           : ": measured again (" + why + ")"));
        }
        }
        if (kept.empty()) {
        try {
            cr = catalogue_for(in, o, "lamina profiles", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina profiles: ") + e.what());
            return 1;
        }
        const VoidCatalogue& cat = cr.cat;
        const size_t nv = cat.size();
        const int64_t n_cat = cat.frame.n;
        // the sample (profiles.void_profiles)
        std::vector<uint8_t> sel(nv);
        for (size_t i = 0; i < nv; i++) sel[i] = cat.well_resolved[i] && (sample != "deep" || cat.deep[i]);
        const std::vector<double> r_v_all = r_v_mpc_of(cat, radius == "r_v" ? definition : "crossing");
        const std::vector<double> r_eff_all = r_eff_mpc_of(cat);
        const std::vector<double>& r_all = radius == "r_v" ? r_v_all : r_eff_all;
        int64_t n_sample = 0, n_with = 0;
        for (size_t i = 0; i < nv; i++) {
            n_sample += sel[i];
            sel[i] = sel[i] && std::isfinite(r_all[i]);
            n_with += sel[i];
        }
        if (!keep_overlaps) sel = distinct_mask(cat, sel);
        std::vector<int64_t> rows;
        for (size_t i = 0; i < nv; i++)
            if (sel[i]) rows.push_back(int64_t(i));
        n_no_radius = n_sample - n_with;
        n_overlapping = n_with - int64_t(rows.size());
        // the grids, at the finest block size whose density, velocity and single-stream fraction fit in memory
        const bool has_vel = !in.field_path("velocity").empty(), has_single = !in.field_path("streams").empty();
        const double bytes = 4.0 + (has_vel ? 12.0 : 0.0) + (has_single ? 4.0 : 0.0);
        kp = blocks_that_fit(in, o, bytes);
        if (!kp) {
            say("lamina profiles: " + in.root + ": the profile grids do not fit in " + plan_room_text(o) + ": give a larger --memory-gb");
            return 1;
        }
        const double cell = in.frame.cell_mpc * kp;
        StageClock clock;
        Grid<float> density = read_density(in, kp);
        VecGrid velocity = has_vel ? read_velocity(in, kp) : VecGrid{};
        Grid<float> single = has_single ? read_single_fraction(in, kp) : Grid<float>{};
        n_grid = density.n0;
        clock.mark("read");
        // centres and radii in cells of the profile grid (an R_eff stays float32 as numpy divides it)
        std::vector<std::array<double, 3>> centres(rows.size());
        std::vector<double> r_mpc(rows.size()), r_cells(rows.size());
        for (size_t t = 0; t < rows.size(); t++) {
            const Cell& c = cat.coords[size_t(rows[t])];
            for (int a = 0; a < 3; a++) centres[t][size_t(a)] = (double(c[size_t(a)]) + 0.5) / double(n_cat);
            r_mpc[t] = r_all[size_t(rows[t])];
            r_cells[t] = radius == "r_eff" ? double(float(r_mpc[t]) / float(cell)) : r_mpc[t] / cell;
        }
        const std::vector<double> bins = default_shell_bins();
        ProfileGrids pg;
        pg.density = &density;
        if (velocity.n) pg.velocity = &velocity;
        if (single.size()) pg.single = &single;
        m.prof = profile_grids(pg, centres, r_cells, bins, points);
        clock.mark("shells");
        const Profiles& prof = m.prof;
        const size_t np_ = prof.rows();
        m.index.resize(np_);
        m.r.resize(np_);
        m.r_v.resize(np_);
        m.r_eff.resize(np_);
        m.delta_c.resize(np_);
        for (size_t t = 0; t < np_; t++) {
            const size_t local = size_t(prof.index[t]);
            const size_t row = size_t(rows[local]);
            m.index[t] = int64_t(row);
            m.r[t] = r_mpc[local];
            m.r_v[t] = r_v_all[row];
            m.r_eff[t] = r_eff_all[row];
            m.delta_c[t] = double(cat.delta_values[row]);
        }
        // the single-stream fraction inside 0.5 and 1 R, and of the whole box
        if (single.size()) {
            m.interior_x = {0.5, 1.0};
            std::vector<Cell> cc(np_);
            std::vector<double> rc(np_);
            for (size_t t = 0; t < np_; t++) {
                const size_t local = size_t(prof.index[t]);
                for (int a = 0; a < 3; a++)
                    cc[t][size_t(a)] = int64_t(std::floor(centres[local][size_t(a)] * double(n_grid)));
                rc[t] = r_cells[local];
            }
            m.interior = interior_single_fraction(single, cc, rc, m.interior_x);
            double s = 0;                         // (fractions of kp^3: exact in any order)
#pragma omp parallel for reduction(+ : s) schedule(static)
            for (int64_t i = 0; i < single.size(); i++) s += double(single.v[size_t(i)]);
            m.single_box = s / double(single.v.size());
        }
        clock.mark("interior");
        velocity.release();
        density.release();
        single.release();
        for (const std::string& name : fields) {
            if (in.field_path(name).empty()) {
                say("lamina profiles: " + in.root + ": no " + name + " grid, left out");
                continue;
            }
            if (taken(name)->group == fieldtable::kExtra && !mean_field_files(in.field_path("velocity"), 0).count(name)) {
                say("lamina profiles: " + in.root + ": the " + name + " grid is not of these grids ('lamina meanfield --extra " + name +
                    "' makes it), left out");
                continue;
            }
            const Grid<float> g = read_taken(in, name, kp);
            FieldProfile f = profile_field(g, centres, r_cells, prof);
            f.name = name;
            f.box = pairwise_parallel<double>([&](int64_t i) { return double(g.v[size_t(i)]); }, g.size()) / double(g.size());
            m.fields.push_back(std::move(f));
        }
        clock.mark("fields");
        m.sigma_mpc = cr.sigma_mpc;
        m.box_mpc = in.full_box_mpc;
        m.redshift = in.redshift;
        m.cosmo = theory::snapshot_cosmology(in.root, &m.cosmo_source);
        m.radius = radius;
        m.default_edges = default_edges_mpc(cr.sigma_mpc, in.full_box_mpc, radius);
        }
        const Profiles& prof = m.prof;
        const std::vector<double>& bins = prof.bins;
        const size_t np_ = prof.rows(), nb = bins.size();
        const std::vector<double>& r_loc = m.r;
        // the stack, the fits and linear theory
        const std::vector<double>& default_edges = m.default_edges;
        if (edges.empty()) edges = default_edges;
        const Stack st = stack_profiles(prof, r_loc, edges, n_boot, seed, min_count);
        const size_t nbin = edges.size() - 1;
        std::vector<HswFit> fits;
        if (radius == "r_v") fits = fit_stack(prof, r_loc, edges, min_count);
        std::vector<double> v_lin(nbin * nb, NAN);
        if (st.has_v_r && std::isfinite(m.redshift))
            for (size_t i = 0; i < nbin; i++) {
                if (st.count[i] < min_count) continue;
                std::vector<double> rs;
                for (double v : r_loc)
                    if (v >= edges[i] && v < edges[i + 1]) rs.push_back(v);
                const std::vector<double> v = linear_v_r(bins, &st.density.mean[i * nb], np_mean(rs.data(), int64_t(rs.size())), m.redshift, m.cosmo);
                std::copy(v.begin(), v.end(), v_lin.begin() + long(i * nb));
            }
        // the table
        Overlay ov_st;
        if (!overlay.empty()) ov_st = overlay_of(m, overlay[0], overlay[1], n_boot, min_count);
        TableWriter tw(out);
        if (!kept.empty()) {
            const TableReader src(kept);
            tw.copy_attrs_from(src.id(), {"overlay_count", "restacked_from"});   // (of the earlier table's own stacks)
            if (!restack.empty()) tw.attr("restacked_from", restack);
            theory::write_cosmology(tw, m.cosmo, m.cosmo_source);
        } else {
        const VoidCatalogue& cat = cr.cat;
        tw.attr("format", "lamina-void-profiles-1");
        tw.attr("output", in.root);
        tw.attr("made_from", origin.text);         // (--reuse)
        tw.attr("catalogue", cr.file);
        tw.attr("catalogue_stamp", stamp_text(cr.file));
        tw.attr("rules", rules_name(o));
        tw.attr("sample", sample);
        tw.attr("radius", radius);
        tw.attr("definition", definition);
        tw.attr("distinct", !keep_overlaps);
        tw.attr("sigma_mpc", cr.sigma_mpc);
        tw.attr("sigma_cells", cat.settings.sigma_cells);
        tw.attr("footprint_cells", int64_t(cat.settings.footprint));
        tw.attr("cell_mpc", cat.frame.cell_mpc);
        tw.attr("box_mpc", in.full_box_mpc);
        tw.attr("n_grid", cat.frame.n);
        tw.attr("catalogue_coarsen", int64_t(cr.k));
        tw.attr("profile_grid_n", n_grid);
        tw.attr("profile_coarsen", int64_t(kp));
        tw.attr("redshift", in.redshift);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("points", int64_t(points));
        tw.attr("dropped", prof.dropped);
        tw.attr("n_no_radius", n_no_radius);
        tw.attr("n_overlapping", n_overlapping);
        tw.attr("single_box", m.single_box);
        theory::write_cosmology(tw, m.cosmo, m.cosmo_source);
        if (!fields.empty()) {                     // what is there of --fields, and how it is drawn
            std::string there;
            for (const FieldProfile& f : m.fields) {
                const fieldtable::Row& row = *taken(f.name);
                there += (there.empty() ? "" : ",") + f.name;
                tw.attr(f.name + "_label", row.label);
                tw.attr(f.name + "_unit", row.unit);
                tw.attr(f.name + "_log", row.log);
                tw.attr(f.name + "_box", f.box);
            }
            tw.attr("fields", there);
        }
        }
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.f64("bins", bins);
        tw.f64("edges", edges);
        tw.f64("default_edges", default_edges);
        tw.i64("count", st.count);
        tw.i64("index", m.index);
        tw.f64("r_mpc", r_loc);
        tw.f64("r_v_mpc", m.r_v);
        tw.f64("r_eff_mpc", m.r_eff);
        tw.f64("delta_c", m.delta_c);
        const std::vector<hsize_t> stack_dims{hsize_t(nbin), hsize_t(nb)}, row_dims{hsize_t(np_), hsize_t(nb)};
        auto put = [&](const std::string& k, const StackedField& f, const std::vector<double>& per_void) {
            tw.f64(k + "_mean", f.mean, stack_dims);
            tw.f64(k + "_lo", f.lo, stack_dims);
            tw.f64(k + "_hi", f.hi, stack_dims);
            tw.f64("profile_" + k, per_void, row_dims);
        };
        put("density", st.density, prof.density);
        if (st.has_v_r) {
            put("v_r", st.v_r, prof.v_r);
            tw.f64("v_r_linear", v_lin, stack_dims);
        }
        if (st.has_single) {
            put("single", st.single, prof.single);
            tw.f64("interior_x", m.interior_x);
            tw.f64("single_interior", m.interior, {hsize_t(np_), hsize_t(m.interior_x.size())});
            {   // the log line's mean over the voids at each interior radius (np.nanmean of a column)
                const size_t nx = m.interior_x.size();
                std::vector<double> mean(nx, NAN);
                for (size_t j = 0; j < nx; j++) {
                    std::vector<double> col;
                    for (size_t i = 0; i < size_t(np_); i++) {
                        const double x = m.interior[i * nx + j];
                        col.push_back(std::isnan(x) ? 0.0 : x);
                    }
                    int64_t cnt = 0;
                    for (size_t i = 0; i < size_t(np_); i++) cnt += !std::isnan(m.interior[i * nx + j]);
                    if (cnt) mean[j] = pairwise_sum<double>(col.data(), int64_t(col.size())) / double(cnt);
                }
                tw.f64("single_interior_mean", mean);
            }
        }
        for (const FieldProfile& f : m.fields) {
            // (each stacked by itself: the bootstrap draws of the fields above are the same without it)
            Profiles alone;
            alone.bins = bins;
            alone.index = prof.index;
            alone.density = f.mean;
            put(f.name, stack_profiles(alone, r_loc, edges, n_boot, seed, min_count).density, f.mean);
            alone.density = f.median;
            const StackedField mid = stack_profiles(alone, r_loc, edges, n_boot, seed, min_count, true).density;
            tw.f64(f.name + "_median", mid.mean, stack_dims);
            tw.f64(f.name + "_median_lo", mid.lo, stack_dims);
            tw.f64(f.name + "_median_hi", mid.hi, stack_dims);
            tw.f64("profile_" + f.name + "_median", f.median, row_dims);
        }
        if (!overlay.empty()) {
            const Stack& os = ov_st.st;
            tw.f64("overlay_edges", overlay);
            tw.attr("overlay_count", os.count[0]);
            auto put_o = [&](const std::string& k, const StackedField& f) {
                tw.f64("overlay_" + k + "_mean", f.mean);
                tw.f64("overlay_" + k + "_lo", f.lo);
                tw.f64("overlay_" + k + "_hi", f.hi);
            };
            put_o("density", os.density);
            if (os.has_v_r) {
                put_o("v_r", os.v_r);                 // in units of a H R of each void
                tw.f64("overlay_v_lin", ov_st.v_lin);
                tw.f64("overlay_ratio_x", ov_st.ratio_x);
                tw.f64("overlay_ratio", ov_st.ratio, {hsize_t(ov_st.ratio_x.size()), 3});   // mean, lo, hi
            }
            if (os.has_single) put_o("single", os.single);
            if (!ov_st.interior.empty())
                tw.f64("overlay_interior", ov_st.interior, {hsize_t(m.interior_x.size()), 3});
        }
        if (!fits.empty()) {
            std::vector<double> par, err, chi, mr, curve;
            std::vector<uint8_t> ok, con, bound;
            std::vector<int64_t> nsh;
            const std::vector<double> xs = np_linspace(bins.front(), bins.back(), kHswCurvePoints);
            for (const auto& f : fits) {
                par.insert(par.end(), f.params.begin(), f.params.end());
                err.insert(err.end(), f.errors.begin(), f.errors.end());
                chi.push_back(f.chi2_dof);
                mr.push_back(f.mean_r_mpc);
                ok.push_back(f.ok);
                con.push_back(f.constrained);
                for (const char* k : kHswParams)
                    bound.push_back(std::find(f.at_bound.begin(), f.at_bound.end(), std::string(k)) != f.at_bound.end());
                nsh.push_back(f.n_shells);
                for (double x : xs) curve.push_back(f.ok ? 1.0 + hsw_delta(x, f.params) : NAN);
            }
            tw.f64("hsw_params", par, {hsize_t(nbin), 4});
            tw.f64("hsw_errors", err, {hsize_t(nbin), 4});
            tw.f64("hsw_chi2_dof", chi);
            tw.f64("hsw_mean_r_mpc", mr);
            tw.u8("hsw_ok", ok);
            tw.u8("hsw_constrained", con);
            tw.u8("hsw_at_bound", bound, {hsize_t(nbin), 4});         // a parameter within its tolerance of a bound
            tw.i64("hsw_n_shells", nsh);
            tw.strings("hsw_param_names", {kHswParams.begin(), kHswParams.end()});
            tw.f64("hsw_curve_x", xs);
            tw.f64("hsw_curve", curve, {hsize_t(nbin), hsize_t(kHswCurvePoints)});
        }
        tw.close();
        std::string counts;
        for (size_t i = 0; i < nbin; i++)
            counts += (i ? ", " : "") + fmt_g(edges[i], 3) + "-" + fmt_g(edges[i + 1], 3) + " Mpc: " + std::to_string(st.count[i]);
        if (!kept.empty()) {
            say("lamina profiles: " + std::to_string(np_) + " voids restacked from " + kept + "; per " + radius +
                " bin: " + counts + (overlay.empty() ? "" : ", overlay: " + std::to_string(ov_st.st.count[0])) + " -> " + out);
            return 0;
        }
        say("lamina profiles: " + std::to_string(np_) + " " + (keep_overlaps ? "" : "distinct ") + sample +
            " voids profiled in r/" + radius + " (" + std::to_string(n_no_radius) + " without that radius, " +
            std::to_string(n_overlapping) + " overlapping a deeper one, " + std::to_string(prof.dropped) +
            " too large for the box); per " + radius + " bin: " + counts + " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina profiles: " + (restack.empty() ? path : restack) + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
