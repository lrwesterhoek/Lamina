// lamina track: the numbers plot_void_tracking.py drew -- the deepest voids of the last output followed back in time,
// and read from the void catalogue of every earlier output: size (R_v, the ellipsoid fit's semi-axes and R_eff), BBKS
// shape (e, p), the fit's ellipticity and prolateness, central contrast and the major axis' alignment with the first.
//
// Two ways to follow a void (as the script's --link):
//   trees      along merger-tree tracers (dtfelib/voids.py): the tree subhalos within --sel-factor x the void's
//              largest semi-axis are walked back along their SubLink main branches; between consecutive tree
//              snapshots the centre moves by the median minimum-image displacement of the tracers present at both
//              (frozen where fewer than --min-tracers reach); at each output the catalogue void nearest that centre
//              within --match-factor x R_eff is the void.
//   particles  by its member particles (dtfelib/lagrangian.py; the links of 'lamina fate', run here and cached): at
//              each earlier output the void is the followed void that gave its successor most of its members.
// Both links track the same voids: the --n-voids deepest of the reference's distinct, deep, well-resolved voids with
// an R_v (lamina fate's followed voids that are deep). The Python script's trees link took the deepest of all deep,
// well-resolved voids instead, so it could track a void that sits inside a deeper one or has no R_v.
// The catalogues are lamina's (the outputs' own, as 'lamina voids' finds or builds them); the size of a void at an
// output comes from the same fit as the catalogue's, without its resolution gate (well_resolved records the gate).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "../posix_compat.h"
#include "spectral.h"
#include "cli.h"
#include "groupcat.h"
#include "h5util.h"
#include "npstats.h"
#include "sublink.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string f(const char* format, double v) {
    char b[64];
    std::snprintf(b, sizeof b, format, v);
    return b;
}

int64_t snap_number(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; })) return -1;
    return std::stoll(s);
}

// np.mod(x, 1.0) (voids.wrap_frac) and x - np.rint(x) (voids.min_image)
double wrap1(double a) {
    double m = std::fmod(a, 1.0);
    if (m != 0) {
        if (m < 0) m += 1.0;
    } else {
        m = 0.0;
    }
    return m;
}
double min_image(double d) { return d - std::nearbyint(d); }

double norm3(const std::array<double, 3>& d) { return std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]); }

const std::vector<std::string> kTrackKeys = {"r_v", "r_eff", "e",    "p", "ell", "prol", "delta_min",
                                             "axis_cos", "a", "b", "c", "match_dist_mpc"};

// One tracked void, snapshots descending (plot_void_tracking.new_track).
struct Track {
    int k = 0;
    std::vector<int64_t> snap;
    std::vector<double> redshift, n_tracers, link_frac;
    std::vector<uint8_t> tree_identity, well_resolved;
    std::vector<int64_t> catalog_row;
    std::map<std::string, std::vector<double>> q;
    double r_eff0 = std::nan("");
    std::array<double, 3> center0{};
    int64_t index0 = -1;
};

Track new_track(const std::vector<int64_t>& snaps, const std::map<int64_t, double>& ztab) {
    Track t;
    t.snap = snaps;
    const size_t n = snaps.size();
    for (const std::string& k : kTrackKeys) t.q[k].assign(n, std::nan(""));
    for (int64_t s : snaps) {
        const auto it = ztab.find(s);
        t.redshift.push_back(it == ztab.end() ? std::nan("") : it->second);
    }
    t.n_tracers.assign(n, 0.0);
    t.catalog_row.assign(n, -1);
    t.tree_identity.assign(n, 0);
    t.well_resolved.assign(n, 0);
    return t;
}

// fields.unit_cos(v, w): |v.w| / (|v| |w|) with w float32 (a catalogue orientation), NaN for a zero length
double unit_cos(const std::array<double, 3>& v, const std::array<float, 3>& w) {
    const float nw = std::sqrt((w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]);
    const double n = norm3(v) * double(nw);
    if (!(n > 0)) return std::nan("");
    const double dot = (v[0] * double(w[0]) + v[1] * double(w[1])) + v[2] * double(w[2]);
    return std::fabs(dot / n);
}

// plot_void_tracking.read_void: catalogue row j into snapshot i of the track. The fit is the catalogue's own
// (pipeline.ellipsoid_fit_one under the Python rules: semi-axes 2 cell / sqrt|lambda|; lamina's default half depth:
// cell sqrt(|delta| / |lambda|)), ordered a >= b >= c, ell = 1 - c/a, prol = (a^2-b^2)/(a^2-c^2), without the gate:
// a shallow early void past the size cut still has a size (well_resolved records the gate)
void read_void(Track& t, size_t i, const VoidCatalogue& cat, size_t j, const std::array<float, 3>& ref_axis) {
    t.catalog_row[i] = int64_t(j);
    t.well_resolved[i] = cat.well_resolved[j] ? 1 : 0;
    t.q["e"][i] = cat.bbks[j][0];
    t.q["p"][i] = cat.bbks[j][1];
    t.q["delta_min"][i] = double(cat.delta_values[j]);
    t.q["r_v"][i] = cat.r_v_cells[j] * cat.frame.cell_mpc;
    const std::array<double, 3>& ev = cat.eigenvalues[j];
    for (double x : ev)
        if (std::fabs(x) < 1e-10) return;
    std::array<double, 3> ab;
    for (int a = 0; a < 3; a++) ab[size_t(a)] = std::fabs(ev[size_t(a)]) + 1e-12;
    std::array<int, 3> order{0, 1, 2};
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return ab[size_t(x)] < ab[size_t(y)]; });
    const std::string& rule = cat.settings.size_rule;
    const double depth_factor = rule == "half_depth" ? 1.0 : rule == "zero_crossing" ? 2.0 : 0.0;
    const double depth = depth_factor * std::fabs(double(cat.delta_values[j]));
    const double cell = cat.frame.cell_mpc, two_cell = 2.0 * cell;
    auto axis = [&](int k) {
        const double e = ab[size_t(order[size_t(k)])];
        return depth_factor > 0 ? cell * std::sqrt(depth / e) : two_cell / std::sqrt(e);
    };
    const double a = axis(0), b = axis(1), c = axis(2);
    t.q["a"][i] = a;
    t.q["b"][i] = b;
    t.q["c"][i] = c;
    t.q["r_eff"][i] = std::pow(a * b * c, 1.0 / 3.0);
    t.q["ell"][i] = 1.0 - c / a;
    t.q["prol"][i] = (a * a - c * c) > 1e-12 ? (a * a - b * b) / (a * a - c * c) : 0.0;
    std::array<double, 3> major;
    for (int r = 0; r < 3; r++) major[size_t(r)] = cat.eigenvectors[j][size_t(r * 3 + order[0])];
    t.q["axis_cos"][i] = unit_cos(major, ref_axis);
}

std::array<float, 3> major_axis(const VoidCatalogue& cat, size_t i) {   // orientations[i][:, 0]
    return {cat.orientations[i][0], cat.orientations[i][3], cat.orientations[i][6]};
}

// float(np.prod(semi_axes) ** (1/3)) of a float32 row: float32 product and power
double r_eff_of(const VoidCatalogue& cat, size_t i) {
    const std::array<float, 3>& s = cat.semi_axes[i];
    return double(std::pow((s[0] * s[1]) * s[2], float(1.0 / 3.0)));
}

std::array<double, 3> centre_frac(const VoidCatalogue& cat, size_t i) {
    std::array<double, 3> c;
    for (int a = 0; a < 3; a++) c[size_t(a)] = (double(cat.coords[i][size_t(a)]) + 0.5) / double(cat.frame.n);
    return c;
}

// voids.match_catalog_void: the catalogue void nearest 'centre' (periodic); -1 beyond max_dist_frac
std::pair<int64_t, double> match_catalog_void(const VoidCatalogue& cat, const std::array<double, 3>& centre,
                                              double max_dist_frac) {
    int64_t best = -1;
    double bd = std::nan("");
    for (size_t i = 0; i < cat.size(); i++) {
        const std::array<double, 3> c = centre_frac(cat, i);
        std::array<double, 3> d;
        for (int a = 0; a < 3; a++) d[size_t(a)] = min_image(c[size_t(a)] - centre[size_t(a)]);
        const double dist = norm3(d);
        if (best < 0 || dist < bd || (std::isnan(bd) && !std::isnan(dist))) {
            if (best < 0 || !(dist >= bd)) {
                best = int64_t(i);
                bd = dist;
            }
        }
    }
    if (best < 0) return {-1, std::nan("")};
    return {bd <= max_dist_frac ? best : -1, bd};
}

// ------------------------------------------------------------------ the outputs
struct Out {
    OutputInput in;
    int64_t snap = -1;
    VoidCatalogue cat;
    std::string catalogue;
};

std::string label(const Out& o) { return o.in.snap.empty() ? o.in.root : o.in.snap; }

// lagrangian.main_progenitor: per descendant, the progenitor that gave it most members (the first such in the link's
// order on a tie) and that share of its members
struct Back {
    std::vector<int64_t> prog;
    std::vector<double> frac;
};
Back main_progenitor(const std::vector<int64_t>& prog, const std::vector<int64_t>& desc,
                     const std::vector<int64_t>& count, const std::vector<int64_t>& n_desc_members) {
    const size_t kb = n_desc_members.size();
    Back b;
    b.prog.assign(kb, -1);
    b.frac.assign(kb, 0.0);
    std::vector<int64_t> best(kb, -1);
    for (size_t e = 0; e < count.size(); e++) {
        const size_t d = size_t(desc[e]);
        if (best[d] < 0 || count[e] > count[size_t(best[d])]) best[d] = int64_t(e);
    }
    for (size_t d = 0; d < kb; d++) {
        if (best[d] < 0) continue;
        const size_t e = size_t(best[d]);
        b.prog[d] = prog[e];
        const double nm = double(n_desc_members[d]);
        b.frac[d] = nm > 0 ? double(count[e]) / std::max(nm, 1.0) : 0.0;
    }
    return b;
}

// the followed voids of lagrangian.void_sample (lamina fate's): distinct, well resolved, with a crossing R_v
std::vector<int64_t> followed_rows(const VoidCatalogue& cat) {
    const std::vector<double> rv = r_v_mpc_of(cat, "crossing");
    std::vector<uint8_t> sel(cat.size());
    for (size_t i = 0; i < sel.size(); i++) sel[i] = cat.well_resolved[i] && std::isfinite(rv[i]);
    const std::vector<uint8_t> keep = distinct_mask(cat, sel);
    std::vector<int64_t> rows;
    for (size_t i = 0; i < keep.size(); i++)
        if (keep[i]) rows.push_back(int64_t(i));
    return rows;
}

// the voids both links track: the deepest 'n' of the followed voids that are deep
std::vector<int64_t> tracked_rows(const VoidCatalogue& cat, size_t n, size_t* n_sample = nullptr);

// the rows of 'pick' ordered by their central contrast (np.argsort's order)
std::vector<int64_t> deepest(const VoidCatalogue& cat, std::vector<int64_t> pick, size_t n) {
    std::stable_sort(pick.begin(), pick.end(), [&](int64_t x, int64_t y) {
        return cat.delta_values[size_t(x)] < cat.delta_values[size_t(y)];
    });
    if (pick.size() > n) pick.resize(n);
    return pick;
}

std::vector<int64_t> tracked_rows(const VoidCatalogue& cat, size_t n, size_t* n_sample) {
    std::vector<int64_t> rows;
    for (int64_t r : followed_rows(cat))
        if (cat.deep[size_t(r)]) rows.push_back(r);
    if (n_sample) *n_sample = rows.size();
    return deepest(cat, rows, n);
}

std::string say_snaps(const std::vector<int64_t>& v) {
    std::string s;
    for (int64_t x : v) s += (s.empty() ? "" : ", ") + std::to_string(x);
    return "[" + s + "]";
}

}  // namespace

int run_track(int argc, char** argv) {
    std::vector<std::string> paths;
    std::string out, link = "trees", estimator, trees_dir, link_cache;
    double box_mpc = 0, sel_factor = 1.5, match_factor = 0.75, min_mass = 0.0;
    int n_voids = 5, max_tracers = 200, min_tracers = 3, threads = 0;
    int64_t chunk = 8'000'000;
    bool exclusive = false, relink = false, no_cache = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina track <output> [<output> ...] -o <table.h5> [options]\n\n"
        "Follow the deepest voids of the last output back in time and read them from the void catalogue of every "
        "output (snapshot folders or grid roots of one simulation, in time order; the last is the reference): R_v, the "
        "ellipsoid fit's semi-axes, R_eff, ellipticity and prolateness, BBKS e and p, the central contrast and the major "
        "axis' alignment with the reference's. The tracked voids are the deepest of the distinct, deep, well-resolved "
        "voids with an R_v, for either link. --link trees follows them along the merger-tree subhalos around them "
        "(SubLink main branches; the centre moves by their median displacement); --link particles by their member "
        "particles ('lamina fate's links, cached: each earlier void is the one that gave its successor most of its "
        "members). One HDF5 table: the tracks and the 16/50/84 percentile "
        "bands over them.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("link", po::value(&link), "trees (default): along merger-tree tracers; particles: by member particles")
        ("n-voids", po::value(&n_voids), "voids to track, the deepest first (default 5)")
        ("sel-factor", po::value(&sel_factor), "trees: tracers within this x the void's largest semi-axis (default 1.5)")
        ("match-factor", po::value(&match_factor),
         "trees: the catalogue void nearest the centre, within this x the reference R_eff (default 0.75)")
        ("min-mass", po::value(&min_mass), "trees: tracer subhalos of at least this SubhaloMass [1e10 Msun/h] (default 0)")
        ("max-tracers", po::value(&max_tracers), "trees: at most this many tracers per void, nearest first (default 200)")
        ("min-tracers", po::value(&min_tracers), "trees: freeze the centre where fewer branches reach (default 3)")
        ("trees", po::value(&trees_dir),
         "trees: the SubLink folder (default: 'Merger Trees/' or 'postprocessing/trees/SubLink/' of the simulation)")
        ("exclusive", po::bool_switch(&exclusive), "particles: a particle belongs to one void only (lamina fate --exclusive)")
        ("link-cache", po::value(&link_cache), "particles: where the links are cached (lamina fate's)")
        ("relink", po::bool_switch(&relink), "particles: make every link from the particles")
        ("no-link-cache", po::bool_switch(&no_cache), "particles: neither read nor write cached links")
        ("chunk", po::value(&chunk), "particles: particles read at a time (default 8000000)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("paths", po::value(&paths)->multitoken());
    po::positional_options_description pos;
    pos.add("paths", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    po::parsed_options parsed(&all);
    try {
        parsed = po::command_line_parser(argc, argv).options(all).positional(pos).style(kCliStyle).run();
        po::store(parsed, vm);
        po::notify(vm);
    } catch (const std::exception& e) {
        std::cerr << "lamina track: error: " << e.what() << std::endl;
        return 2;
    }
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty() || paths.empty()) {
        say("lamina track: give the outputs in time order (the last the reference) and -o <table.h5> "
            "('lamina track --help')");
        return 2;
    }
    if (link != "trees" && link != "particles") return say("lamina track: --link is trees or particles"), 2;
    if (exclusive && link != "particles")
        return say("lamina track: --exclusive goes with --link particles (the merger-tree tracers have no member "
                   "particles)"), 2;
    if (n_voids < 1 || max_tracers < 1 || min_tracers < 1 || sel_factor <= 0 || match_factor <= 0)
        return say("lamina track: --n-voids, --max-tracers, --min-tracers, --sel-factor and --match-factor must be "
                   "positive"), 2;
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return say("lamina track: give --smooth-mpc or --smooth-cells, not both"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());          // the catalogues it builds: their smoothing and Hessian FFTs threaded
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    h5::quiet();

    // the outputs and their catalogues; one refused is left out (said), the reference must have one
    std::vector<Out> outs;
    std::vector<std::string> left_out;
    for (size_t i = 0; i < paths.size(); i++) {
        const bool is_ref = i + 1 == paths.size();
        Out x;
        try {
            x.in = find_output(paths[i], ov);
        } catch (const std::exception& e) {
            say(std::string("lamina track: ") + e.what());
            return 1;
        }
        if (x.in.kind != "grids" || x.in.dim != 3 || !x.in.frame.periodic) {
            say("lamina track: " + x.in.root + ": tracking needs a periodic 3D box of grids");
            return 1;
        }
        const fs::path dir = fs::path(x.in.root).parent_path();
        if (x.in.snap.empty() && dir.filename().generic_string().rfind("snapdir_", 0) == 0) x.in.snap = dir.filename().generic_string().substr(8);
        x.snap = snap_number(x.in.snap);
        if (x.snap < 0) {
            say("lamina track: " + x.in.root + ": no snapshot number (a snapdir_NNN folder of a simulation)");
            return 1;
        }
        if (!outs.empty() && x.snap <= outs.back().snap) {
            say("lamina track: the outputs must come in time order (snapshot " + outs.back().in.snap + " before " +
                x.in.snap + ")");
            return 2;
        }
        try {
            CatalogueResult cr = catalogue_for(x.in, o, "lamina track", say);
            x.cat = std::move(cr.cat);
            x.catalogue = cr.file;
        } catch (const CatalogueRefused& e) {
            say("lamina track: snapshot " + label(x) + ": REFUSED: " + e.what());
            if (is_ref) return 1;
            left_out.push_back(label(x));
            continue;
        }
        outs.push_back(std::move(x));
    }
    const Out& ref = outs.back();
    const fs::path snapdir = fs::path(ref.in.root).parent_path();
    const fs::path sim_root = snapdir.parent_path();
    const std::map<int64_t, double> ztab = redshift_table(sim_root);
    const VoidCatalogue& cat0 = ref.cat;
    const double box = cat0.frame.box_mpc();

    std::vector<Track> tracks;
    std::string tree_dir_used;
    double box_h = std::nan("");
    int64_t n_pool = -1;
    size_t n_sample = 0;                                  // the distinct, deep, well-resolved voids with an R_v
    std::vector<int64_t> linked;

    if (link == "trees") {
        const std::vector<int64_t> picked = tracked_rows(cat0, size_t(n_voids), &n_sample);
        if (picked.empty()) {
            say("lamina track: no distinct, deep, well-resolved voids with an R_v in the catalogue of snapshot " +
                label(ref));
            return 1;
        }
        say("lamina track: snapshot " + label(ref) + ": " + std::to_string(cat0.size()) + " voids, " +
            std::to_string(n_sample) + " distinct, deep and well resolved with an R_v; tracking the " +
            std::to_string(picked.size()) + " deepest");
        try {
            tree_dir_used = trees_dir.empty() ? SubLinkTrees::find_dir(sim_root.generic_string()) : trees_dir;
            box_h = box_ckpc_h(sim_root, snapdir, ref.snap);
        } catch (const std::exception& e) {
            say(std::string("lamina track: ") + e.what());
            return 1;
        }
        std::unique_ptr<SubLinkTrees> tsp;
        SubLinkTrees::Pool pool;
        try {
            tsp = std::make_unique<SubLinkTrees>(tree_dir_used);
            pool = tsp->positions_at(ref.snap, min_mass);
        } catch (const std::exception& e) {
            say(std::string("lamina track: ") + e.what() + " (" + tree_dir_used + ")");
            return 1;
        }
        const SubLinkTrees& ts = *tsp;
        n_pool = int64_t(pool.subfind_id.size());
        std::vector<std::array<double, 3>> pool_frac(pool.pos_ckpc_h.size());
        for (size_t i = 0; i < pool_frac.size(); i++)
            for (int a = 0; a < 3; a++) pool_frac[i][size_t(a)] = wrap1(pool.pos_ckpc_h[i][size_t(a)] / box_h);
        say("lamina track: tracer pool: " + std::to_string(n_pool) + " tree subhalos at snapshot " + label(ref));
        std::map<int64_t, const Out*> catalogs;
        for (const Out& x : outs) catalogs[x.snap] = &x;
        {
            std::vector<int64_t> cs;
            for (const auto& [s, _x] : catalogs) cs.push_back(s);
            say("lamina track: void catalogues at " + std::to_string(cs.size()) + " snapshots: " + say_snaps(cs));
        }
        // each void's tracers (voids.select_tracers), then their tree nodes in one pass over the trees
        std::vector<std::vector<size_t>> sel(picked.size());
        std::vector<int64_t> raw;
        for (size_t k = 0; k < picked.size(); k++) {
            const size_t i0 = size_t(picked[k]);
            const std::array<double, 3> c0 = centre_frac(cat0, i0);
            const std::array<float, 3>& semi = cat0.semi_axes[i0];
            const float smax = std::max(std::max(semi[0], semi[1]), semi[2]);
            const float r_sel = float(float(sel_factor) * smax) / float(box);   // float32, as numpy computed it
            std::vector<std::pair<double, size_t>> d;
            for (size_t p = 0; p < pool_frac.size(); p++) {
                std::array<double, 3> dd;
                for (int a = 0; a < 3; a++) dd[size_t(a)] = min_image(pool_frac[p][size_t(a)] - c0[size_t(a)]);
                const double dist = norm3(dd);
                if (dist <= double(r_sel)) d.emplace_back(dist, p);
            }
            std::stable_sort(d.begin(), d.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            if (d.size() > size_t(max_tracers)) d.resize(size_t(max_tracers));
            for (const auto& e : d) sel[k].push_back(e.second);
            const double r_eff0 = r_eff_of(cat0, i0);
            say("lamina track: void " + std::to_string(k) + ": centre frac (" + f("%.3f", c0[0]) + ", " +
                f("%.3f", c0[1]) + ", " + f("%.3f", c0[2]) + "), delta_min " + f("%.2f", cat0.delta_values[i0]) +
                ", R_v " + f("%.2f", cat0.r_v_cells[i0] * cat0.frame.cell_mpc) + " Mpc, R_eff " + f("%.2f", r_eff0) +
                " Mpc, e " + f("%.3f", cat0.bbks[i0][0]) + ", p " + f("%+.3f", cat0.bbks[i0][1]) + ": " +
                std::to_string(sel[k].size()) + " tracers within " + f("%.1f", double(r_sel) * box) + " Mpc");
            if (sel[k].size() >= size_t(min_tracers))
                for (size_t p : sel[k]) raw.push_back(ref.snap * kSubLinkRawFactor + pool.subfind_id[p]);
        }
        const auto nodes = ts.find(raw);
        for (size_t k = 0; k < picked.size(); k++) {
            const size_t i0 = size_t(picked[k]);
            if (sel[k].size() < size_t(min_tracers)) {
                say("lamina track:   void " + std::to_string(k) + ": too few tracers; skipped (raise --sel-factor or "
                    "lower --min-mass)");
                continue;
            }
            const std::array<double, 3> c0 = centre_frac(cat0, i0);
            const double r_eff0 = r_eff_of(cat0, i0);
            const std::array<float, 3> ref_axis = major_axis(cat0, i0);
            // voids.tracer_branches: {snap: fractional position} along each tracer's main branch
            std::vector<std::map<int64_t, std::array<double, 3>>> branches;
            std::set<int64_t> seen;
            for (size_t p : sel[k]) {
                const int64_t sid = pool.subfind_id[p];
                const auto it = nodes.find(ref.snap * kSubLinkRawFactor + sid);
                if (it == nodes.end() || !seen.insert(sid).second) continue;
                const SubLinkTrees::Branch b = ts.main_branch(it->second);
                std::map<int64_t, std::array<double, 3>> m;
                for (size_t q = 0; q < b.snap.size(); q++) {
                    std::array<double, 3> x;
                    for (int a = 0; a < 3; a++) x[size_t(a)] = wrap1(b.pos[q][size_t(a)] / box_h);
                    m[b.snap[q]] = x;
                }
                branches.push_back(std::move(m));
            }
            // voids.track_center: back from the reference, the median minimum-image displacement of the tracers
            // present at both snapshots
            std::set<int64_t, std::greater<int64_t>> tsnaps;
            for (const auto& b : branches)
                for (const auto& [s, _x] : b)
                    if (s <= ref.snap) tsnaps.insert(s);
            std::map<int64_t, std::array<double, 3>> centers{{ref.snap, c0}};
            int64_t prev = ref.snap;
            for (int64_t s : tsnaps) {
                if (s == ref.snap) continue;
                std::array<std::vector<double>, 3> dx;
                for (const auto& b : branches) {
                    const auto ip = b.find(prev), is = b.find(s);
                    if (ip == b.end() || is == b.end()) continue;
                    for (int a = 0; a < 3; a++)
                        dx[size_t(a)].push_back(min_image(is->second[size_t(a)] - ip->second[size_t(a)]));
                }
                if (dx[0].size() < size_t(min_tracers)) break;
                std::array<double, 3> c;
                for (int a = 0; a < 3; a++) c[size_t(a)] = wrap1(centers[prev][size_t(a)] + np_median(dx[size_t(a)]));
                centers[s] = c;
                prev = s;
            }
            const int64_t earliest = centers.begin()->first;
            std::set<int64_t, std::greater<int64_t>> all;
            for (const auto& [s, _x] : catalogs) all.insert(s);
            for (const auto& [s, _x] : centers) all.insert(s);
            Track t = new_track(std::vector<int64_t>(all.begin(), all.end()), ztab);
            t.k = int(k);
            t.r_eff0 = r_eff0;
            t.center0 = c0;
            t.index0 = int64_t(i0);
            for (size_t i = 0; i < t.snap.size(); i++) {
                const int64_t s = t.snap[i];
                if (centers.count(s)) {
                    int64_t n = 0;
                    for (const auto& b : branches) n += b.count(s) ? 1 : 0;
                    t.n_tracers[i] = double(n);
                }
                t.tree_identity[i] = s >= earliest ? 1 : 0;
            }
            say("lamina track:   " + std::to_string(branches.size()) + " branches walked; tree-tracked centre over "
                "snapshots " + std::to_string(earliest) + ".." + std::to_string(centers.rbegin()->first) +
                "; frozen identity below " + std::to_string(earliest));
            const double match_frac = match_factor * r_eff0 / box;
            std::vector<int64_t> missed;
            int got = 0;
            double zlo = std::nan(""), zhi = std::nan("");
            for (size_t i = 0; i < t.snap.size(); i++) {
                const auto ic = catalogs.find(t.snap[i]);
                if (ic == catalogs.end()) continue;
                const auto cc = centers.find(t.snap[i]);
                const std::array<double, 3>& centre = cc != centers.end() ? cc->second : centers.at(earliest);
                const auto [j, dist] = match_catalog_void(ic->second->cat, centre, match_frac);
                if (j < 0) {
                    missed.push_back(t.snap[i]);
                    continue;
                }
                t.q["match_dist_mpc"][i] = dist * box;
                read_void(t, i, ic->second->cat, size_t(j), ref_axis);
                if (std::isfinite(t.q["e"][i])) {
                    got++;
                    const double z = t.redshift[i];
                    if (!std::isnan(z)) {
                        zlo = std::isnan(zlo) ? z : std::min(zlo, z);
                        zhi = std::isnan(zhi) ? z : std::max(zhi, z);
                    }
                }
            }
            say("lamina track:   matched to catalogue voids at " + std::to_string(got) + "/" +
                std::to_string(catalogs.size()) + " snapshots (z = " + f("%.2f", zhi) + " .. " + f("%.2f", zlo) + ")" +
                (missed.empty() ? std::string() : "; none within " + fmt_g(match_factor) + " R_eff at snapshots " +
                                                      say_snaps(missed)));
            tracks.push_back(std::move(t));
        }
    } else {
        // the links: 'lamina fate' over the outputs that have a merged particle file (the others are left out there)
        auto combined_of = [](const Out& x) {
            const fs::path dir = fs::path(x.in.root).parent_path();
            return dir / ("combined_" + x.in.snap + ".hdf5");
        };
        std::error_code ec;
        if (!fs::is_regular_file(combined_of(ref), ec)) {
            say("lamina track: no merged particle file " + combined_of(ref).generic_string() + " at the reference snapshot " +
                label(ref) + " ('lamina merge' makes it)");
            return 1;
        }
        size_t with_particles = 0;
        for (const Out& x : outs) with_particles += fs::is_regular_file(combined_of(x), ec) ? 1 : 0;
        std::vector<const Out*> vs;                       // the linked outputs, in time order
        std::vector<std::vector<int64_t>> rows;           // their followed voids
        std::vector<Back> back;                           // back[i]: vs[i + 1] -> vs[i]
        if (with_particles >= 2) {
            const fs::path tmp = fs::temp_directory_path() /
                                 ("lamina-track-" + std::to_string(::getpid()) + "-" + std::to_string(std::rand()));
            fs::create_directories(tmp);
            const std::string table = (tmp / "fate.h5").generic_string();
            std::vector<std::string> args{"fate"};
            for (const Out& x : outs) args.push_back(x.in.root);
            args.insert(args.end(), {"-o", table});
            for (const auto& opt : parsed.options) {
                static const std::set<std::string> own = {"out",          "link",        "n-voids",     "sel-factor",
                                                          "match-factor", "min-mass",    "max-tracers", "min-tracers",
                                                          "trees",        "help",        "paths"};
                if (opt.position_key >= 0 || own.count(opt.string_key)) continue;
                for (const std::string& tok : opt.original_tokens) args.push_back(tok);
            }
            std::vector<char*> av;
            for (std::string& a : args) av.push_back(a.data());
            av.push_back(nullptr);
            const int rc = run_fate(int(args.size()), av.data());
            if (rc != 0) {
                fs::remove_all(tmp, ec);
                return rc;
            }
            try {
                const TableReader t(table);
                const int64_t ns = t.attr_i64("n_snaps");
                for (int64_t j = 0; j < ns; j++) {
                    const std::string root = t.attr_str("snap" + std::to_string(j) + "_output");
                    const auto it = std::find_if(outs.begin(), outs.end(), [&](const Out& x) { return x.in.root == root; });
                    if (it == outs.end()) throw std::runtime_error("lamina fate linked an output not given: " + root);
                    vs.push_back(&*it);
                    rows.push_back(t.i64("snap" + std::to_string(j) + "_rows"));
                    if (rows.back() != followed_rows(it->cat))
                        throw std::runtime_error("lamina fate followed other voids than the catalogue's at " + root);
                }
                for (int64_t i = 0; i + 1 < ns; i++) {
                    const std::string pre = "int" + std::to_string(i) + "_link_";
                    const int64_t nds = t.attr_i64(pre + "n_desc_sample");
                    const std::vector<int64_t> nd = t.i64(pre + "n_desc_members");
                    const int64_t nf = nds < 0 ? int64_t(nd.size()) : std::min<int64_t>(nds, int64_t(nd.size()));
                    if (nf < int64_t(rows[size_t(i + 1)].size()))
                        throw std::runtime_error("the link to snapshot " + label(*vs[size_t(i + 1)]) +
                                                 ": its descendants are not that snapshot's followed voids");
                    back.push_back(main_progenitor(t.i64(pre + "prog"), t.i64(pre + "desc"), t.i64(pre + "count"), nd));
                }
            } catch (const std::exception& e) {
                fs::remove_all(tmp, ec);
                say(std::string("lamina track: ") + e.what());
                return 1;
            }
            fs::remove_all(tmp, ec);
            if (vs.empty() || vs.back() != &ref) {
                say("lamina track: lamina fate left the reference snapshot " + label(ref) + " out");
                return 1;
            }
        } else {
            vs.push_back(&ref);
            rows.push_back(followed_rows(ref.cat));
        }
        for (const Out* x : vs) linked.push_back(x->snap);
        const std::vector<int64_t>& rrows = rows.back();
        // the tracked voids (tracked_rows, as the trees link) by their place q in the followed voids
        const std::vector<int64_t> picked = tracked_rows(cat0, size_t(n_voids), &n_sample);
        std::vector<int64_t> q0s;
        for (int64_t r : picked) {
            const auto at = std::lower_bound(rrows.begin(), rrows.end(), r);
            if (at == rrows.end() || *at != r) throw std::logic_error("a tracked void is not among the followed voids");
            q0s.push_back(int64_t(at - rrows.begin()));
        }
        say("lamina track: snapshot " + label(ref) + ": " + std::to_string(rrows.size()) + " distinct resolved voids, " +
            std::to_string(n_sample) + " of them deep; following the " + std::to_string(q0s.size()) +
            " deepest by their particles over snapshots " + say_snaps(linked));
        std::vector<int64_t> snaps_desc(linked.rbegin(), linked.rend());
        for (size_t k = 0; k < q0s.size(); k++) {
            const size_t i0 = size_t(rrows[size_t(q0s[k])]);
            Track t = new_track(snaps_desc, ztab);
            t.k = int(k);
            t.r_eff0 = r_eff_of(cat0, i0);
            t.center0 = centre_frac(cat0, i0);
            t.index0 = int64_t(i0);
            t.link_frac.assign(snaps_desc.size(), std::nan(""));
            const std::array<float, 3> ref_axis = major_axis(cat0, i0);
            int64_t q = q0s[k];
            const size_t nv = vs.size();
            for (size_t i = 0; i < nv; i++) {                    // i = 0: the reference snapshot
                if (q < 0) break;
                if (i > 0) {
                    const Back& bk = back[nv - 1 - i];
                    const double share = bk.frac[size_t(q)];
                    q = bk.prog[size_t(q)];
                    if (q < 0) break;
                    t.link_frac[i] = share;
                }
                const Out& v = *vs[nv - 1 - i];
                const int64_t j = rows[nv - 1 - i][size_t(q)];
                t.tree_identity[i] = 1;
                read_void(t, i, v.cat, size_t(j), ref_axis);
            }
            int64_t reached = t.snap[0];
            for (size_t i = 0; i < t.snap.size(); i++)
                if (t.catalog_row[i] >= 0) reached = std::min(reached, t.snap[i]);
            say("lamina track: void " + std::to_string(k) + ": row " + std::to_string(i0) + ", delta_min " +
                f("%.2f", cat0.delta_values[i0]) + ", R_v " + f("%.2f", t.q["r_v"][0]) +
                " Mpc: followed by its particles back to snapshot " + std::to_string(reached));
            tracks.push_back(std::move(t));
        }
    }

    // the bands over the tracks (plot_void_tracking.summary_bands): per snapshot the 16/50/84 percentiles where at
    // least half the voids (and 3) have the quantity
    std::set<int64_t, std::greater<int64_t>> bs;
    for (const Track& t : tracks) bs.insert(t.snap.begin(), t.snap.end());
    const std::vector<int64_t> band_snaps(bs.begin(), bs.end());
    std::vector<double> band_x(band_snaps.size(), std::nan(""));
    for (const Track& t : tracks)
        for (size_t i = 0; i < t.snap.size(); i++) {
            const size_t c = size_t(std::find(band_snaps.begin(), band_snaps.end(), t.snap[i]) - band_snaps.begin());
            band_x[c] = 1.0 + t.redshift[i];
        }

    TableWriter tw(out);
    tw.attr("format", "lamina-void-track-1");
    tw.attr("link", link);
    tw.attr("ref_snap", ref.snap);
    tw.attr("sim", ref.in.sim);
    tw.attr("method", ref.in.method);
    tw.attr("prefix", ref.in.prefix);
    tw.attr("n_voids", int64_t(n_voids));
    tw.attr("n_tracks", int64_t(tracks.size()));
    tw.attr("sample", "distinct, deep, well-resolved voids with an R_v, the deepest first");
    tw.attr("n_sample", int64_t(n_sample));
    tw.attr("rules", o.python ? "python" : "default");
    tw.attr("gate", void_gate(o));
    tw.attr("size_rule", cat0.settings.size_rule);
    tw.attr("catalogue", ref.catalogue);
    tw.attr("box_mpc", box);
    tw.attr("n_grid", cat0.frame.n);
    tw.attr("sigma_cells", cat0.settings.sigma_cells);
    tw.attr_strings("left_out", left_out);
    if (link == "trees") {
        tw.attr("sel_factor", sel_factor);
        tw.attr("match_factor", match_factor);
        tw.attr("min_mass", min_mass);
        tw.attr("max_tracers", int64_t(max_tracers));
        tw.attr("min_tracers", int64_t(min_tracers));
        tw.attr("tree_dir", tree_dir_used);
        tw.attr("box_ckpc_h", box_h);
        tw.attr("n_pool", n_pool);
    } else {
        tw.attr("exclusive", exclusive);
        tw.i64("linked_snaps", linked);
    }
    std::vector<int64_t> cs;
    std::vector<std::string> cf;
    for (const Out& x : outs) {
        cs.push_back(x.snap);
        cf.push_back(x.catalogue);
    }
    tw.i64("catalogue_snaps", cs);
    tw.strings("catalogue_files", cf);
    std::vector<int64_t> zs;
    std::vector<double> zz;
    for (const auto& [s, z] : ztab) {
        zs.push_back(s);
        zz.push_back(z);
    }
    tw.i64("ztab_snaps", zs);
    tw.f64("ztab_redshift", zz);
    for (size_t w = 0; w < tracks.size(); w++) {
        const Track& t = tracks[w];
        const std::string pre = "track" + std::to_string(w) + "_";
        tw.attr(pre + "k", int64_t(t.k));
        tw.attr(pre + "r_eff0", t.r_eff0);
        tw.attr(pre + "catalog_index0", t.index0);
        tw.f64(pre + "center0_frac", std::vector<double>(t.center0.begin(), t.center0.end()));
        tw.i64(pre + "snap", t.snap);
        tw.f64(pre + "redshift", t.redshift);
        tw.f64(pre + "n_tracers", t.n_tracers);
        tw.u8(pre + "tree_identity", t.tree_identity);
        tw.u8(pre + "well_resolved", t.well_resolved);
        for (const std::string& k : kTrackKeys) tw.f64(pre + k, t.q.at(k));
        tw.i64(pre + "catalog_row", t.catalog_row);
        if (link == "particles") tw.f64(pre + "link_frac", t.link_frac);
    }
    tw.i64("band_snaps", band_snaps);
    tw.f64("band_x", band_x);
    for (const std::string key : {"r_v", "r_eff", "e", "p"}) {
        std::vector<double> pct(3 * band_snaps.size(), std::nan(""));
        for (size_t c = 0; c < band_snaps.size(); c++) {
            std::vector<double> v;
            for (const Track& t : tracks)
                for (size_t i = 0; i < t.snap.size(); i++)
                    if (t.snap[i] == band_snaps[c] && std::isfinite(t.q.at(key)[i])) v.push_back(t.q.at(key)[i]);
            if (v.size() >= std::max<size_t>(3, tracks.size() / 2)) {
                const std::vector<double> p = np_percentiles(v, {16.0, 50.0, 84.0});
                for (size_t r = 0; r < 3; r++) pct[r * band_snaps.size() + c] = p[r];
            }
        }
        tw.f64("band_" + key, pct, {3, hsize_t(band_snaps.size())});
    }
    tw.close();
    say("lamina track: " + std::to_string(tracks.size()) + " voids tracked -> " + out);
    return 0;
}

}  // namespace lamina
