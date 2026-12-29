// lamina profiles: void-centred stacked profiles of one output, the numbers that plot_void_profiles.py draws. Around
// each distinct well-resolved void of the catalogue, the spherical shell means of rho/rho_bar, of the radial velocity
// and of the single-stream fraction at r / R (R = R_v, or R_eff with --radius r_eff), stacked in bins of R with 16/84%
// bootstrap bands; the Hamaus, Sutter & Wandelt (2014) fit of each bin (in
// r / R_v) and the linear-theory v_r of each bin's stacked density. One HDF5 table (-o) holds it all; the figure is
// drawn from it. --overlay adds the stack of one R bin in the voids' own Hubble flow with its linear theory, v_r / v_lin
// and the interior single-stream fractions (for plot_void_profile_evolution); --restack TABLE re-derives the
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

#include "../../field_table.h"
#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../grids/grid_input.h"
#include "../base/npstats.h"
#include "../base/pairwise_omp.h"
#include "../base/proc.h"
#include "../runs/runlog.h"
#include "../base/sample_stats.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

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

// The mean and the 16/84% of n_boot bootstrap means (numpy's draws from 'rng')
std::array<double, 3> boot_mean(std::vector<double> v, int n_boot, NumpyRng& rng) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.empty()) return {NAN, NAN, NAN};
    const int64_t n = int64_t(v.size());
    const double mean = np_mean(v.data(), n);
    if (n < 2) return {mean, NAN, NAN};
    std::vector<double> means = bootstrap(v, n_boot, rng, [n](const std::vector<double>& pick) { return np_mean(pick.data(), n); });
    const std::vector<double> q = np_percentiles(means, {16.0, 84.0});
    return {mean, q[0], q[1]};
}

// The overlay: the voids with R in [lo, hi) stacked with each void's v_r in its own Hubble flow at R (a H R), the
// linear theory -(1/3) f x Delta(<x) of the stacked density, v_r / v_lin at fixed x and the mean interior single-stream
// fractions with their bootstrap bands.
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

// what a person asks for
struct Options {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing";
    double box_mpc = 0;
    int points = 400, n_boot = 200, min_count = 5, threads = 0;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> edges, overlay;
    std::string restack, reuse, fields_text;
    CatalogueOptions cat;
    InputOverrides ov;
    std::vector<std::string> fields() const { return names_of(fields_text); }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina profiles <output> -o <table.h5> [options]\n\n"
        "The density, radial velocity and single-stream fraction around the voids, stacked in bins of their radius, with HSW "
        "(2014) fits and linear theory. <output> is a grid set's root ('<folder>/<prefix>'), its density file or a snapshot "
        "folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("sample", po::value(&o.sample), "resolved (default) or deep (also below the deep-void threshold)")
        ("radius", po::value(&o.radius), "r_v (default, the measured radius) or r_eff (the ellipsoid's)")
        ("definition", po::value(&o.definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "stack every void of the sample, not only the distinct ones")
        ("edges", po::value(&o.edges)->multitoken(), "radius bin edges in Mpc (default: a few smoothing lengths)")
        ("points", po::value(&o.points), "points per shell (default 400)")
        ("fields", po::value(&o.fields_text), "further grids of the output to measure, with commas between them (another name lists them)")
        ("n-boot", po::value(&o.n_boot), "bootstrap resamples for the bands (default 200)")
        ("seed", po::value(&o.seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&o.min_count), "voids a radius bin needs to be stacked (default 5)")
        ("overlay", po::value(&o.overlay)->multitoken(), "LO HI: also the stack of the voids of LO to HI Mpc in their own Hubble "
                                                         "flow, with linear theory")
        ("restack", po::value(&o.restack), "TABLE: make the stacks and fits again from an earlier table's profiles")
        ("reuse", po::value(&o.reuse), "TABLE: take from this earlier table the profiles measured from the same grids with the same settings")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// what --restack cannot go with: the earlier table's voids, shells and catalogue are kept
std::string restack_problem(const Options& o, const po::variables_map& vm) {
    if (!o.reuse.empty()) return "give --restack or --reuse, not both";
    if (vm.count("radius") || vm.count("sample") || vm.count("definition") || o.keep_overlaps || vm.count("points") || vm.count("fields"))
        return "--restack keeps the earlier table's voids and shells: no --radius, --sample, --definition, --keep-overlaps, --points or "
               "--fields";
    bool other = o.cat.python || o.cat.sparse;
    for (const char* k : {"smooth-mpc", "smooth-cells", "footprint", "coarsen", "smoothing", "gate", "box-mpc"}) other = other || vm.count(k);
    if (other)
        return "--restack keeps the earlier table's catalogue: no --smooth-mpc, --smooth-cells, --footprint, --coarsen, --smoothing, --gate, "
               "--sparse, --box-mpc or --python";
    return "";
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o, const po::variables_map& vm) {
    if ((o.path.empty() == o.restack.empty()) || o.out.empty())
        return "give the output (or --restack TABLE) and -o <table.h5> ('lamina profiles --help')";
    if (!o.overlay.empty() && (o.overlay.size() != 2 || !(o.overlay[1] > o.overlay[0])))
        return "--overlay takes two increasing numbers, LO HI in Mpc";
    if (o.sample != "resolved" && o.sample != "deep") return "--sample must be resolved or deep";
    if (o.radius != "r_v" && o.radius != "r_eff") return "--radius must be r_v or r_eff";
    if (o.definition != "crossing" && o.definition != "delta08" && o.definition != "ridge")
        return "--definition must be crossing, delta08 or ridge";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (o.points < 1 || o.n_boot < 1 || o.min_count < 0) return "--points and --n-boot must be positive";
    if (!o.edges.empty() && !increasing(o.edges, 2)) return "--edges must be at least two increasing numbers";
    std::string known;
    for (const auto& r : fieldtable::kRows)
        if (takes(r)) known += (known.empty() ? "" : ", ") + std::string(r.name);
    for (const std::string& name : o.fields())
        if (!taken(name)) return "--fields cannot take '" + name + "', only " + known;
    return o.restack.empty() ? "" : restack_problem(o, vm);
}

// where the per-void profiles come from: an earlier table ('kept'), or the grids and the catalogue of this output
struct Source {
    std::string kept;
    OutputInput in;
    CatalogueResult cr;
    Origin origin;
    int kp = 1;                                  // the grids were read in averages over kp^3 cells
    int64_t n_grid = 0, n_no_radius = 0, n_overlapping = 0;
};

// The earlier table's profiles where they are what measuring now would give; what was done is said.
Measured take_earlier(const Options& o, Source& src) {
    Measured m;
    const std::string& reuse = o.reuse;
    std::string why;
    try {
        why = not_current(reuse, src.origin, o.cat.coarsen);
        if (why.empty()) m = read_back(reuse), src.kept = reuse;
    } catch (const std::exception& e) {
        why = e.what(), m = Measured{}, src.kept.clear();
    }
    say("lamina profiles: " + reuse + (why.empty() ? " was measured from these grids with these settings: its profiles are taken"
                                                   : ": measured again (" + why + ")"));
    return m;
}

// where the shells are measured: the voids' centres in fractions of the box, their radii in cells of the profile grid
struct Places {
    std::vector<std::array<double, 3>> centres;
    std::vector<double> r_cells;
};

// The single-stream fraction inside 0.5 and 1 R, and of the whole box.
void measure_interior(Measured& m, const Grid<float>& single, const Places& at) {
    const size_t rows = m.prof.rows();
    m.interior_x = {0.5, 1.0};
    std::vector<Cell> cc(rows);
    std::vector<double> rc(rows);
    for (size_t t = 0; t < rows; t++) {
        const size_t local = size_t(m.prof.index[t]);
        for (int a = 0; a < 3; a++) cc[t][size_t(a)] = int64_t(std::floor(at.centres[local][size_t(a)] * double(single.n0)));
        rc[t] = at.r_cells[local];
    }
    m.interior = interior_single_fraction(single, cc, rc, m.interior_x);
    double s = 0;                         // (fractions of kp^3: exact in any order)
#pragma omp parallel for reduction(+ : s) schedule(static)
    for (int64_t i = 0; i < single.size(); i++) s += double(single.v[size_t(i)]);
    m.single_box = s / double(single.v.size());
}

// The grids of --fields in the same shells.
void measure_fields(const Options& o, const Source& src, const Places& at, Measured& m) {
    const OutputInput& in = src.in;
    for (const std::string& name : o.fields()) {
        if (in.field_path(name).empty()) {
            say("lamina profiles: " + in.root + ": no " + name + " grid, left out");
            continue;
        }
        if (taken(name)->group == fieldtable::kExtra && !mean_field_files(in.field_path("velocity"), 0).count(name)) {
            say("lamina profiles: " + in.root + ": the " + name + " grid is not of these grids ('lamina meanfield --extra " + name +
                "' makes it), left out");
            continue;
        }
        const Grid<float> g = read_taken(in, name, src.kp);
        FieldProfile f = profile_field(g, at.centres, at.r_cells, m.prof);
        f.name = name;
        f.box = pairwise_parallel<double>([&](int64_t i) { return double(g.v[size_t(i)]); }, g.size()) / double(g.size());
        m.fields.push_back(std::move(f));
    }
}

// The catalogue's voids measured from the grids, at the finest block size whose density, velocity and single-stream fraction
// fit in memory.
Measured measure(const Options& o, Source& src) {
    Measured m;
    const OutputInput& in = src.in;
    src.cr = catalogue_for(in, o.cat, "lamina profiles", say);
    const VoidCatalogue& cat = src.cr.cat;
    const std::vector<double> r_v_all = r_v_mpc_of(cat, o.radius == "r_v" ? o.definition : "crossing"), r_eff_all = r_eff_mpc_of(cat);
    const VoidSample voids = void_sample(cat, o.radius == "r_v" ? r_v_all : r_eff_all, o.sample == "deep", o.keep_overlaps);
    src.n_no_radius = voids.n_no_radius;
    src.n_overlapping = voids.n_overlapping;
    const bool has_vel = !in.field_path("velocity").empty(), has_single = !in.field_path("streams").empty();
    src.kp = blocks_that_fit(in, o.cat, 4.0 + (has_vel ? 12.0 : 0.0) + (has_single ? 4.0 : 0.0));
    if (!src.kp)
        throw Refused(in.root + ": the profile grids do not fit in " + plan_room_text(o.cat) + ": give a larger --memory-gb");
    const double cell = in.frame.cell_mpc * src.kp;
    StageClock clock;
    Grid<float> density = read_density(in, src.kp);
    VecGrid velocity = has_vel ? read_velocity(in, src.kp) : VecGrid{};
    Grid<float> single = has_single ? read_single_fraction(in, src.kp) : Grid<float>{};
    src.n_grid = density.n0;
    clock.mark("read");
    Places at;
    for (size_t t = 0; t < voids.rows.size(); t++) {
        const Cell& c = cat.coords[size_t(voids.rows[t])];
        std::array<double, 3> p;
        for (size_t a = 0; a < 3; a++) p[a] = (double(c[a]) + 0.5) / double(cat.frame.n);
        at.centres.push_back(p);
        // (an R_eff stays float32 as numpy divides it)
        at.r_cells.push_back(o.radius == "r_eff" ? double(float(voids.r[t]) / float(cell)) : voids.r[t] / cell);
    }
    ProfileGrids pg;
    pg.density = &density;
    if (velocity.n) pg.velocity = &velocity;
    if (single.size()) pg.single = &single;
    m.prof = profile_grids(pg, at.centres, at.r_cells, default_shell_bins(), o.points);
    clock.mark("shells");
    for (const int64_t local : m.prof.index) {
        const size_t row = size_t(voids.rows[size_t(local)]);
        m.index.push_back(int64_t(row));
        m.r.push_back(voids.r[size_t(local)]);
        m.r_v.push_back(r_v_all[row]);
        m.r_eff.push_back(r_eff_all[row]);
        m.delta_c.push_back(double(cat.delta_values[row]));
    }
    if (single.size()) measure_interior(m, single, at);
    clock.mark("interior");
    velocity.release();
    density.release();
    single.release();
    measure_fields(o, src, at, m);
    clock.mark("fields");
    m.sigma_mpc = src.cr.sigma_mpc;
    m.box_mpc = in.full_box_mpc;
    m.redshift = in.redshift;
    m.cosmo = theory::snapshot_cosmology(in.root, &m.cosmo_source);
    m.radius = o.radius;
    m.default_edges = default_edges_mpc(m.sigma_mpc, m.box_mpc, m.radius);
    return m;
}

// the per-void profiles, whichever way
Measured profiles_of(const Options& o, Source& src) {
    if (!o.restack.empty()) {
        src.kept = o.restack;
        return read_back(o.restack);
    }
    src.in = find_output(o.path, o.ov);
    if (src.in.dim != 3 || !src.in.frame.periodic) throw Refused(src.in.root + ": the profiles need a periodic 3D box");
    src.origin = origin_of(src.in, o.cat, o.sample + ";" + o.radius + ";" + o.definition + ";" + (o.keep_overlaps ? "all" : "distinct") + ";" +
                                              std::to_string(o.points), o.fields());
    if (!o.reuse.empty()) {
        Measured m = take_earlier(o, src);
        if (!src.kept.empty()) return m;
    }
    return measure(o, src);
}

// linear theory's v_r of each bin's stacked density, NaN where it has too few voids
std::vector<double> linear_of(const Measured& m, const Stack& st, const std::vector<double>& edges, int min_count) {
    const size_t nb = m.prof.bins.size(), nbin = edges.size() - 1;
    std::vector<double> v_lin(nbin * nb, NAN);
    if (!st.has_v_r || !std::isfinite(m.redshift)) return v_lin;
    for (size_t i = 0; i < nbin; i++) {
        if (st.count[i] < min_count) continue;
        std::vector<double> rs;
        for (double v : m.r)
            if (v >= edges[i] && v < edges[i + 1]) rs.push_back(v);
        const std::vector<double> v = linear_v_r(m.prof.bins, &st.density.mean[i * nb], np_mean(rs.data(), int64_t(rs.size())), m.redshift, m.cosmo);
        std::copy(v.begin(), v.end(), v_lin.begin() + long(i * nb));
    }
    return v_lin;
}

void write_source(TableWriter& tw, const Options& o, const Source& src, const Measured& m) {
    if (!src.kept.empty()) {
        const TableReader earlier(src.kept);
        tw.copy_attrs_from(earlier.id(), {"overlay_count", "restacked_from"});   // (of the earlier table's own stacks)
        if (!o.restack.empty()) tw.attr("restacked_from", o.restack);
        theory::write_cosmology(tw, m.cosmo, m.cosmo_source);
        return;
    }
    const VoidCatalogue& cat = src.cr.cat;
    tw.attr("format", "lamina-void-profiles-1");
    tw.attr("output", src.in.root);
    tw.attr("made_from", src.origin.text);         // (--reuse)
    tw.attr("catalogue", src.cr.file);
    tw.attr("catalogue_stamp", stamp_text(src.cr.file));
    tw.attr("rules", rules_name(o.cat));
    tw.attr("sample", o.sample);
    tw.attr("radius", o.radius);
    tw.attr("definition", o.definition);
    tw.attr("distinct", !o.keep_overlaps);
    tw.attr("sigma_mpc", src.cr.sigma_mpc);
    tw.attr("sigma_cells", cat.settings.sigma_cells);
    tw.attr("footprint_cells", int64_t(cat.settings.footprint));
    tw.attr("cell_mpc", cat.frame.cell_mpc);
    tw.attr("box_mpc", src.in.full_box_mpc);
    tw.attr("n_grid", cat.frame.n);
    tw.attr("catalogue_coarsen", int64_t(src.cr.k));
    tw.attr("profile_grid_n", src.n_grid);
    tw.attr("profile_coarsen", int64_t(src.kp));
    tw.attr("redshift", src.in.redshift);
    tw.attr("method", src.in.method);
    tw.attr("prefix", src.in.prefix);
    tw.attr("points", int64_t(o.points));
    tw.attr("dropped", m.prof.dropped);
    tw.attr("n_no_radius", src.n_no_radius);
    tw.attr("n_overlapping", src.n_overlapping);
    tw.attr("single_box", m.single_box);
    theory::write_cosmology(tw, m.cosmo, m.cosmo_source);
    if (o.fields().empty()) return;
    std::string there;                             // what is there of --fields, and how it is drawn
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

// one kind of profile: the stacks (bins, shells) and the voids' own (voids, shells)
void write_stacked(TableWriter& tw, const std::string& k, const StackedField& f, const std::vector<double>& per_void, hsize_t nb) {
    tw.f64(k + "_mean", f.mean, {f.mean.size() / nb, nb});
    tw.f64(k + "_lo", f.lo, {f.lo.size() / nb, nb});
    tw.f64(k + "_hi", f.hi, {f.hi.size() / nb, nb});
    tw.f64("profile_" + k, per_void, {per_void.size() / nb, nb});
}

void write_interior(TableWriter& tw, const Measured& m) {
    const size_t rows = m.prof.rows(), nx = m.interior_x.size();
    tw.f64("interior_x", m.interior_x);
    tw.f64("single_interior", m.interior, {hsize_t(rows), hsize_t(nx)});
    // the log line's mean over the voids at each interior radius (np.nanmean of a column)
    std::vector<double> mean(nx, NAN);
    for (size_t j = 0; j < nx; j++) {
        std::vector<double> col;
        for (size_t i = 0; i < size_t(rows); i++) {
            const double x = m.interior[i * nx + j];
            col.push_back(std::isnan(x) ? 0.0 : x);
        }
        int64_t cnt = 0;
        for (size_t i = 0; i < size_t(rows); i++) cnt += !std::isnan(m.interior[i * nx + j]);
        if (cnt) mean[j] = pairwise_sum<double>(col.data(), int64_t(col.size())) / double(cnt);
    }
    tw.f64("single_interior_mean", mean);
}

void write_profiles(TableWriter& tw, const Options& o, const Measured& m, const Stack& st, const std::vector<double>& edges) {
    const Profiles& prof = m.prof;
    const hsize_t nb = prof.bins.size();
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.f64("bins", prof.bins);
    tw.f64("edges", edges);
    tw.f64("default_edges", m.default_edges);
    tw.i64("count", st.count);
    tw.i64("index", m.index);
    tw.f64("r_mpc", m.r);
    tw.f64("r_v_mpc", m.r_v);
    tw.f64("r_eff_mpc", m.r_eff);
    tw.f64("delta_c", m.delta_c);
    write_stacked(tw, "density", st.density, prof.density, nb);
    if (st.has_v_r) {
        write_stacked(tw, "v_r", st.v_r, prof.v_r, nb);
        tw.f64("v_r_linear", linear_of(m, st, edges, o.min_count), {hsize_t(edges.size() - 1), nb});
    }
    if (st.has_single) {
        write_stacked(tw, "single", st.single, prof.single, nb);
        write_interior(tw, m);
    }
}

// The grids of --fields, each stacked by itself: the bootstrap draws of the others are the same without it.
void write_fields(TableWriter& tw, const Options& o, const Measured& m, const std::vector<double>& edges) {
    const hsize_t nb = m.prof.bins.size(), nbin = edges.size() - 1;
    for (const FieldProfile& f : m.fields) {
        Profiles alone;
        alone.bins = m.prof.bins;
        alone.index = m.prof.index;
        alone.density = f.mean;
        write_stacked(tw, f.name, stack_profiles(alone, m.r, edges, o.n_boot, o.seed, o.min_count).density, f.mean, nb);
        alone.density = f.median;
        const StackedField mid = stack_profiles(alone, m.r, edges, o.n_boot, o.seed, o.min_count, true).density;
        tw.f64(f.name + "_median", mid.mean, {nbin, nb});
        tw.f64(f.name + "_median_lo", mid.lo, {nbin, nb});
        tw.f64(f.name + "_median_hi", mid.hi, {nbin, nb});
        tw.f64("profile_" + f.name + "_median", f.median, {hsize_t(m.prof.rows()), nb});
    }
}

void write_overlay(TableWriter& tw, const std::vector<double>& range, const Overlay& ov, size_t n_interior) {
    const Stack& os = ov.st;
    tw.f64("overlay_edges", range);
    tw.attr("overlay_count", os.count[0]);
    auto put_o = [&](const std::string& k, const StackedField& f) {
        tw.f64("overlay_" + k + "_mean", f.mean);
        tw.f64("overlay_" + k + "_lo", f.lo);
        tw.f64("overlay_" + k + "_hi", f.hi);
    };
    put_o("density", os.density);
    if (os.has_v_r) {
        put_o("v_r", os.v_r);                 // in units of a H R of each void
        tw.f64("overlay_v_lin", ov.v_lin);
        tw.f64("overlay_ratio_x", ov.ratio_x);
        tw.f64("overlay_ratio", ov.ratio, {hsize_t(ov.ratio_x.size()), 3});   // mean, lo, hi
    }
    if (os.has_single) put_o("single", os.single);
    if (!ov.interior.empty()) tw.f64("overlay_interior", ov.interior, {hsize_t(n_interior), 3});
}

// the HSW fits of the bins
void write_fits(TableWriter& tw, const std::vector<HswFit>& fits, const std::vector<double>& bins) {
    const size_t nbin = fits.size();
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

void measure_and_write(const Options& o) {
    Source src;
    const Measured m = profiles_of(o, src);
    const std::vector<double>& edges = o.edges.empty() ? m.default_edges : o.edges;
    const Stack st = stack_profiles(m.prof, m.r, edges, o.n_boot, o.seed, o.min_count);
    std::vector<HswFit> fits;
    if (m.radius == "r_v") fits = fit_stack(m.prof, m.r, edges, o.min_count);
    Overlay ov;
    if (!o.overlay.empty()) ov = overlay_of(m, o.overlay[0], o.overlay[1], o.n_boot, o.min_count);

    TableWriter tw(o.out);
    write_source(tw, o, src, m);
    write_profiles(tw, o, m, st, edges);
    write_fields(tw, o, m, edges);
    if (!o.overlay.empty()) write_overlay(tw, o.overlay, ov, m.interior_x.size());
    if (!fits.empty()) write_fits(tw, fits, m.prof.bins);
    tw.close();
    std::string counts;
    for (size_t i = 0; i + 1 < edges.size(); i++)
        counts += (i ? ", " : "") + fmt_g(edges[i], 3) + "-" + fmt_g(edges[i + 1], 3) + " Mpc: " + std::to_string(st.count[i]);
    const std::string voids = std::to_string(m.prof.rows()) + " ";
    if (!src.kept.empty())
        say("lamina profiles: " + voids + "voids restacked from " + src.kept + "; per " + m.radius + " bin: " + counts +
            (o.overlay.empty() ? "" : ", overlay: " + std::to_string(ov.st.count[0])) + " -> " + o.out);
    else
        say("lamina profiles: " + voids + (o.keep_overlaps ? "" : "distinct ") + o.sample + " voids profiled in r/" + m.radius + " (" +
            std::to_string(src.n_no_radius) + " without that radius, " + std::to_string(src.n_overlapping) +
            " overlapping a deeper one, " + std::to_string(m.prof.dropped) + " too large for the box); per " + m.radius + " bin: " + counts +
            " -> " + o.out);
}

}  // namespace

int run_profiles(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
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
    if (const std::string why = problem_of(o, vm); !why.empty()) return say("lamina profiles: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina profiles: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina profiles: " + (o.restack.empty() ? o.path : o.restack) + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
