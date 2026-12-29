// lamina track: the numbers plot_void_tracking.py draws -- the deepest voids of the last output followed back in time,
// and read from the void catalogue of every earlier output: size (R_v, the ellipsoid fit's semi-axes and R_eff), BBKS
// shape (e, p), the fit's ellipticity and prolateness, central contrast and the major axis' alignment with the first.
//
// Two ways to follow a void (as the script's --link):
//   trees      along merger-tree tracers: the tree subhalos within --sel-factor x the void's largest semi-axis are
//              walked back along their SubLink main branches; between consecutive tree snapshots the centre moves by
//              the median minimum-image displacement of the tracers present at both (frozen where fewer than
//              --min-tracers reach); at each output the catalogue void nearest that centre within --match-factor x
//              R_eff is the void.
//   particles  by its member particles (the links of 'lamina fate', run here and cached): at each earlier output the
//              void is the followed void that gave its successor most of its members.
// Both links track the same voids: the --n-voids deepest of the reference's distinct, deep, well-resolved voids with
// an R_v (lamina fate's followed voids that are deep), so that none sits inside a deeper void.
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

#include "../../posix_compat.h"
#include "../grids/spectral.h"
#include "../base/cli.h"
#include "../halos/groupcat.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../halos/sublink.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string f(const char* format, double v) {
    char b[64];
    std::snprintf(b, sizeof b, format, v);
    return b;
}

// np.mod(x, 1.0), and x - np.rint(x) in min_image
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

// One tracked void, snapshots descending.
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

// |v.w| / (|v| |w|) with w float32 (a catalogue orientation), NaN for a zero length
double unit_cos(const std::array<double, 3>& v, const std::array<float, 3>& w) {
    const float nw = std::sqrt((w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]);
    const double n = norm3(v) * double(nw);
    if (!(n > 0)) return std::nan("");
    const double dot = (v[0] * double(w[0]) + v[1] * double(w[1])) + v[2] * double(w[2]);
    return std::fabs(dot / n);
}

// Catalogue row j into snapshot i of the track. The fit is the catalogue's own (under --python's rules: semi-axes 2
// cell / sqrt|lambda|; lamina's default half depth: cell sqrt(|delta| / |lambda|)), ordered a >= b >= c, ell = 1 - c/a,
// prol = (a^2-b^2)/(a^2-c^2), without the gate: a shallow early void past the size cut still has a size (well_resolved
// records the gate)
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

// The catalogue void nearest 'centre' (periodic); -1 beyond max_dist_frac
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

// Per descendant, the progenitor that gave it most members (the first such in the link's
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

// the voids both links track: the deepest 'n' of the followed voids (distinct_rows, as lamina fate) that are deep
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
    for (int64_t r : distinct_rows(cat))
        if (cat.deep[size_t(r)]) rows.push_back(r);
    if (n_sample) *n_sample = rows.size();
    return deepest(cat, rows, n);
}

std::string say_snaps(const std::vector<int64_t>& v) {
    std::string s;
    for (int64_t x : v) s += (s.empty() ? "" : ", ") + std::to_string(x);
    return "[" + s + "]";
}

// what a person asks for
struct Options {
    std::vector<std::string> paths;
    std::string out, link = "trees", estimator, trees_dir, link_cache;
    double box_mpc = 0, sel_factor = 1.5, match_factor = 0.75, min_mass = 0.0;
    int n_voids = 5, max_tracers = 200, min_tracers = 3, threads = 0;
    int64_t chunk = 8'000'000;
    bool exclusive = false, relink = false, no_cache = false;
    CatalogueOptions cat;
    InputOverrides ov;
    std::vector<std::string> for_fate;           // the options that 'lamina fate' takes too, as they were given
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina track <output> [<output> ...] -o <table.h5> [options]\n\n"
        "The deepest voids of the last output followed back through the others: size, shape, depth and alignment at each. "
        "--link trees follows the subhalos around them, --link particles their particles. The outputs are in time order.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("link", po::value(&o.link), "trees (default): along merger-tree tracers; particles: by member particles")
        ("n-voids", po::value(&o.n_voids), "voids to track, the deepest first (default 5)")
        ("sel-factor", po::value(&o.sel_factor), "trees: tracers within this x the void's largest semi-axis (default 1.5)")
        ("match-factor", po::value(&o.match_factor), "trees: match the nearest void within this many reference R_eff (default "
                                                     "0.75)")
        ("min-mass", po::value(&o.min_mass), "trees: tracer subhalos of at least this SubhaloMass [1e10 Msun/h] (default 0)")
        ("max-tracers", po::value(&o.max_tracers), "trees: at most this many tracers per void, nearest first (default 200)")
        ("min-tracers", po::value(&o.min_tracers), "trees: freeze the centre where fewer branches reach (default 3)")
        ("trees", po::value(&o.trees_dir),
         "trees: the SubLink folder (default: 'Merger Trees/' or 'postprocessing/trees/SubLink/' of the simulation)")
        ("exclusive", po::bool_switch(&o.exclusive), "particles: a particle belongs to one void only (lamina fate --exclusive)")
        ("link-cache", po::value(&o.link_cache), "particles: where the links are cached (lamina fate's)")
        ("relink", po::bool_switch(&o.relink), "particles: make every link from the particles")
        ("no-link-cache", po::bool_switch(&o.no_cache), "particles: neither read nor write cached links")
        ("chunk", po::value(&o.chunk), "particles: particles read at a time (default 8000000)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.out.empty() || o.paths.empty())
        return "give the outputs in time order (the last the reference) and -o <table.h5> ('lamina track --help')";
    if (o.cat.sparse) return "no --sparse: it follows the voids of 'lamina fate', found in the simulation's own density";
    if (o.link != "trees" && o.link != "particles") return "--link is trees or particles";
    if (o.exclusive && o.link != "particles")
        return "--exclusive goes with --link particles (the merger-tree tracers have no member particles)";
    if (o.n_voids < 1 || o.max_tracers < 1 || o.min_tracers < 1 || o.sel_factor <= 0 || o.match_factor <= 0)
        return "--n-voids, --max-tracers, --min-tracers, --sel-factor and --match-factor must be positive";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    return "";
}

// an end with an exit code of its own ("": the words were said)
struct Stop {
    int code;
    std::string why;
};

// The outputs and their catalogues in time order, the last the reference; one whose catalogue is refused is left out
// (said), the reference must have one.
struct Outputs {
    std::vector<Out> outs;
    std::vector<std::string> left_out;
    std::map<int64_t, double> ztab;
    const Out& ref() const { return outs.back(); }
    const VoidCatalogue& cat0() const { return ref().cat; }
    double box() const { return cat0().frame.box_mpc(); }
    fs::path snapdir() const { return fs::path(ref().in.root).parent_path(); }
    fs::path sim_root() const { return snapdir().parent_path(); }
};

Out find_one(const std::string& path, const InputOverrides& ov) {
    Out x;
    try {
        x.in = find_output(path, ov);
    } catch (const std::exception& e) {
        throw Refused(e.what());
    }
    if (x.in.kind != "grids" || x.in.dim != 3 || !x.in.frame.periodic)
        throw Refused(x.in.root + ": tracking needs a periodic 3D box of grids");
    const fs::path dir = fs::path(x.in.root).parent_path();
    if (x.in.snap.empty() && dir.filename().generic_string().rfind("snapdir_", 0) == 0) x.in.snap = dir.filename().generic_string().substr(8);
    x.snap = snap_number(x.in.snap);
    if (x.snap < 0) throw Refused(x.in.root + ": no snapshot number (a snapdir_NNN folder of a simulation)");
    return x;
}

Outputs read_outputs(const Options& o) {
    Outputs all;
    std::vector<Out>& outs = all.outs;
    for (size_t i = 0; i < o.paths.size(); i++) {
        Out x = find_one(o.paths[i], o.ov);
        if (!outs.empty() && x.snap <= outs.back().snap)
            throw Stop{2, "the outputs must come in time order (snapshot " + outs.back().in.snap + " before " + x.in.snap + ")"};
        try {
            CatalogueResult cr = catalogue_for(x.in, o.cat, "lamina track", say);
            x.cat = std::move(cr.cat);
            x.catalogue = cr.file;
        } catch (const CatalogueRefused& e) {
            const std::string why = "snapshot " + label(x) + ": REFUSED: " + e.what();
            if (i + 1 == o.paths.size()) throw Refused(why);
            say("lamina track: " + why);
            all.left_out.push_back(label(x));
            continue;
        }
        outs.push_back(std::move(x));
    }
    all.ztab = redshift_table(all.sim_root());
    return all;
}

// the tracks of either link, and what the link came from
struct Tracked {
    std::vector<Track> tracks;
    size_t n_sample = 0;                         // the distinct, deep, well-resolved voids with an R_v
    std::string tree_dir;
    double box_h = std::nan("");                 // ckpc/h
    int64_t n_pool = -1;
    std::vector<int64_t> linked;                 // the snapshots linked by particles
};

using Point = std::array<double, 3>;             // in boxes
using Branch = std::map<int64_t, Point>;         // positions by snapshot

// the merger trees and the subhalos in them at the reference snapshot
struct TreePool {
    std::unique_ptr<SubLinkTrees> trees;
    SubLinkTrees::Pool pool;
    std::vector<Point> at;
    std::string dir;
    double box_h = 0;                            // ckpc/h
};

TreePool open_trees(const Options& o, const Outputs& all) {
    TreePool t;
    const Out& ref = all.ref();
    try {
        t.dir = o.trees_dir.empty() ? SubLinkTrees::find_dir(all.sim_root().generic_string()) : o.trees_dir;
        t.box_h = box_ckpc_h(all.sim_root(), all.snapdir(), ref.snap);
    } catch (const std::exception& e) {
        throw Refused(e.what());
    }
    try {
        t.trees = std::make_unique<SubLinkTrees>(t.dir);
        t.pool = t.trees->positions_at(ref.snap, o.min_mass);
    } catch (const std::exception& e) {
        throw Refused(std::string(e.what()) + " (" + t.dir + ")");
    }
    t.at.resize(t.pool.pos_ckpc_h.size());
    for (size_t i = 0; i < t.at.size(); i++)
        for (int a = 0; a < 3; a++) t.at[i][size_t(a)] = wrap1(t.pool.pos_ckpc_h[i][size_t(a)] / t.box_h);
    say("lamina track: tracer pool: " + std::to_string(t.pool.subfind_id.size()) + " tree subhalos at snapshot " + label(ref));
    return t;
}

// The k-th void's tracers: the subhalos near it, the nearest first.
std::vector<size_t> select_tracers(const Options& o, const VoidCatalogue& cat0, const std::vector<Point>& pool, size_t k, size_t i0) {
    const double box = cat0.frame.box_mpc();
    const std::array<double, 3> c0 = centre_frac(cat0, i0);
    const std::array<float, 3>& semi = cat0.semi_axes[i0];
    const float smax = std::max(std::max(semi[0], semi[1]), semi[2]);
    const float r_sel = float(float(o.sel_factor) * smax) / float(box);   // float32, as numpy computed it
    std::vector<std::pair<double, size_t>> d;
    for (size_t p = 0; p < pool.size(); p++) {
        std::array<double, 3> dd;
        for (int a = 0; a < 3; a++) dd[size_t(a)] = min_image(pool[p][size_t(a)] - c0[size_t(a)]);
        const double dist = norm3(dd);
        if (dist <= double(r_sel)) d.emplace_back(dist, p);
    }
    std::stable_sort(d.begin(), d.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    if (d.size() > size_t(o.max_tracers)) d.resize(size_t(o.max_tracers));
    std::vector<size_t> sel;
    for (const auto& e : d) sel.push_back(e.second);
    say("lamina track: void " + std::to_string(k) + ": centre frac (" + f("%.3f", c0[0]) + ", " + f("%.3f", c0[1]) + ", " +
        f("%.3f", c0[2]) + "), delta_min " + f("%.2f", cat0.delta_values[i0]) + ", R_v " +
        f("%.2f", cat0.r_v_cells[i0] * cat0.frame.cell_mpc) + " Mpc, R_eff " + f("%.2f", r_eff_of(cat0, i0)) + " Mpc, e " +
        f("%.3f", cat0.bbks[i0][0]) + ", p " + f("%+.3f", cat0.bbks[i0][1]) + ": " + std::to_string(sel.size()) +
        " tracers within " + f("%.1f", double(r_sel) * box) + " Mpc");
    return sel;
}

// The position along each tracer's main branch
template <class Nodes>
std::vector<Branch> tracer_branches(const TreePool& t, const Nodes& nodes, const std::vector<size_t>& sel, int64_t ref_snap) {
    std::vector<Branch> branches;
    std::set<int64_t> seen;
    for (size_t p : sel) {
        const int64_t sid = t.pool.subfind_id[p];
        const auto it = nodes.find(ref_snap * kSubLinkRawFactor + sid);
        if (it == nodes.end() || !seen.insert(sid).second) continue;
        const SubLinkTrees::Branch b = t.trees->main_branch(it->second);
        Branch m;
        for (size_t q = 0; q < b.snap.size(); q++) {
            Point x;
            for (int a = 0; a < 3; a++) x[size_t(a)] = wrap1(b.pos[q][size_t(a)] / t.box_h);
            m[b.snap[q]] = x;
        }
        branches.push_back(std::move(m));
    }
    return branches;
}

// The void's centre back from the reference (centre c0), the median minimum-image displacement of the tracers present
// at both snapshots
Branch track_center(const std::vector<Branch>& branches, int64_t ref_snap, const Point& c0, size_t min_tracers) {
    std::set<int64_t, std::greater<int64_t>> tsnaps;
    for (const auto& b : branches)
        for (const auto& [s, _x] : b)
            if (s < ref_snap) tsnaps.insert(s);
    Branch centers{{ref_snap, c0}};
    int64_t prev = ref_snap;
    for (int64_t s : tsnaps) {
        std::array<std::vector<double>, 3> dx;
        for (const auto& b : branches) {
            const auto ip = b.find(prev), is = b.find(s);
            if (ip == b.end() || is == b.end()) continue;
            for (int a = 0; a < 3; a++)
                dx[size_t(a)].push_back(min_image(is->second[size_t(a)] - ip->second[size_t(a)]));
        }
        if (dx[0].size() < min_tracers) break;
        Point c;
        for (int a = 0; a < 3; a++) c[size_t(a)] = wrap1(centers[prev][size_t(a)] + np_median(dx[size_t(a)]));
        centers[s] = c;
        prev = s;
    }
    return centers;
}

using Catalogues = std::map<int64_t, const Out*>;

// The catalogue's void nearest to the tracked centre at each snapshot that has a catalogue; before the first one that
// the tracers reach the centre stays where it was there.
void match_catalogues(Track& t, const Catalogues& catalogs, const Branch& centers, double match_factor, double box,
                      const std::array<float, 3>& ref_axis) {
    const Point& frozen = centers.begin()->second;
    const double match_frac = match_factor * t.r_eff0 / box;
    std::vector<int64_t> missed;
    int got = 0;
    double zlo = std::nan(""), zhi = std::nan("");
    for (size_t i = 0; i < t.snap.size(); i++) {
        const auto ic = catalogs.find(t.snap[i]);
        if (ic == catalogs.end()) continue;
        const auto cc = centers.find(t.snap[i]);
        const Point& centre = cc != centers.end() ? cc->second : frozen;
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
}

template <class Nodes>
Track track_by_branches(const Options& o, const Outputs& all, const Catalogues& catalogs, const TreePool& tp, const Nodes& nodes,
                        const std::vector<size_t>& sel, size_t k, size_t i0) {
    const VoidCatalogue& cat0 = all.cat0();
    const int64_t ref_snap = all.ref().snap;
    const std::vector<Branch> branches = tracer_branches(tp, nodes, sel, ref_snap);
    const Branch centers = track_center(branches, ref_snap, centre_frac(cat0, i0), size_t(o.min_tracers));
    const int64_t earliest = centers.begin()->first;
    std::set<int64_t, std::greater<int64_t>> snaps;
    for (const auto& [s, _x] : catalogs) snaps.insert(s);
    for (const auto& [s, _x] : centers) snaps.insert(s);
    Track t = new_track(std::vector<int64_t>(snaps.begin(), snaps.end()), all.ztab);
    t.k = int(k);
    t.r_eff0 = r_eff_of(cat0, i0);
    t.center0 = centre_frac(cat0, i0);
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
    match_catalogues(t, catalogs, centers, o.match_factor, all.box(), major_axis(cat0, i0));
    return t;
}

Tracked track_by_trees(const Options& o, const Outputs& all) {
    Tracked r;
    const Out& ref = all.ref();
    const std::vector<int64_t> picked = tracked_rows(all.cat0(), size_t(o.n_voids), &r.n_sample);
    if (picked.empty())
        throw Refused("no distinct, deep, well-resolved voids with an R_v in the catalogue of snapshot " + label(ref));
    say("lamina track: snapshot " + label(ref) + ": " + std::to_string(all.cat0().size()) + " voids, " + std::to_string(r.n_sample) +
        " distinct, deep and well resolved with an R_v; tracking the " + std::to_string(picked.size()) + " deepest");
    const TreePool tp = open_trees(o, all);
    r.tree_dir = tp.dir;
    r.box_h = tp.box_h;
    r.n_pool = int64_t(tp.pool.subfind_id.size());
    Catalogues catalogs;
    std::vector<int64_t> cs;
    for (const Out& x : all.outs) {
        catalogs[x.snap] = &x;
        cs.push_back(x.snap);
    }
    say("lamina track: void catalogues at " + std::to_string(cs.size()) + " snapshots: " + say_snaps(cs));
    // each void's tracers, then their tree nodes in one pass over the trees
    std::vector<std::vector<size_t>> sel;
    std::vector<int64_t> raw;
    for (size_t k = 0; k < picked.size(); k++) {
        sel.push_back(select_tracers(o, all.cat0(), tp.at, k, size_t(picked[k])));
        if (sel[k].size() >= size_t(o.min_tracers))
            for (size_t p : sel[k]) raw.push_back(ref.snap * kSubLinkRawFactor + tp.pool.subfind_id[p]);
    }
    const auto nodes = tp.trees->find(raw);
    for (size_t k = 0; k < picked.size(); k++) {
        if (sel[k].size() < size_t(o.min_tracers)) {
            say("lamina track:   void " + std::to_string(k) + ": too few tracers; skipped (raise --sel-factor or "
                "lower --min-mass)");
            continue;
        }
        r.tracks.push_back(track_by_branches(o, all, catalogs, tp, nodes, sel[k], k, size_t(picked[k])));
    }
    return r;
}

// The outputs linked by their particles, in time order.
struct Links {
    std::vector<const Out*> outs;
    std::vector<std::vector<int64_t>> rows;      // their followed voids
    std::vector<Back> back;                      // back[i]: outs[i + 1] -> outs[i]
};

// a folder of this run's own, gone with it
struct TempFolder {
    fs::path path = fs::temp_directory_path() / ("lamina-track-" + std::to_string(::getpid()) + "-" + std::to_string(std::rand()));
    TempFolder() { fs::create_directories(path); }
    ~TempFolder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

Links read_links(const std::string& table, const std::vector<Out>& outs) {
    Links l;
    const TableReader t(table);
    const int64_t ns = t.attr_i64("n_snaps");
    for (int64_t j = 0; j < ns; j++) {
        const std::string root = t.attr_str("snap" + std::to_string(j) + "_output");
        const auto it = std::find_if(outs.begin(), outs.end(), [&](const Out& x) { return x.in.root == root; });
        if (it == outs.end()) throw std::runtime_error("lamina fate linked an output not given: " + root);
        l.outs.push_back(&*it);
        l.rows.push_back(t.i64("snap" + std::to_string(j) + "_rows"));
        if (l.rows.back() != distinct_rows(it->cat))
            throw std::runtime_error("lamina fate followed other voids than the catalogue's at " + root);
    }
    for (int64_t i = 0; i + 1 < ns; i++) {
        const std::string pre = "int" + std::to_string(i) + "_link_";
        const int64_t nds = t.attr_i64(pre + "n_desc_sample");
        const std::vector<int64_t> nd = t.i64(pre + "n_desc_members");
        const int64_t nf = nds < 0 ? int64_t(nd.size()) : std::min<int64_t>(nds, int64_t(nd.size()));
        if (nf < int64_t(l.rows[size_t(i + 1)].size()))
            throw std::runtime_error("the link to snapshot " + label(*l.outs[size_t(i + 1)]) +
                                     ": its descendants are not that snapshot's followed voids");
        l.back.push_back(main_progenitor(t.i64(pre + "prog"), t.i64(pre + "desc"), t.i64(pre + "count"), nd));
    }
    return l;
}

// the links: 'lamina fate' over the outputs that have a merged particle file (the others are left out there)
Links link_by_particles(const Options& o, const Outputs& all) {
    const Out& ref = all.ref();
    std::error_code ec;
    auto combined_of = [](const Out& x) {
        const fs::path dir = fs::path(x.in.root).parent_path();
        return dir / ("combined_" + x.in.snap + ".hdf5");
    };
    if (!fs::is_regular_file(combined_of(ref), ec))
        throw Refused("no merged particle file " + combined_of(ref).generic_string() + " at the reference snapshot " + label(ref) +
                      " ('lamina merge' makes it)");
    size_t with_particles = 0;
    for (const Out& x : all.outs) with_particles += fs::is_regular_file(combined_of(x), ec) ? 1 : 0;
    if (with_particles < 2) return {{&ref}, {distinct_rows(ref.cat)}, {}};
    const TempFolder tmp;
    const std::string table = (tmp.path / "fate.h5").generic_string();
    std::vector<std::string> args{"fate"};
    for (const Out& x : all.outs) args.push_back(x.in.root);
    args.insert(args.end(), {"-o", table});
    args.insert(args.end(), o.for_fate.begin(), o.for_fate.end());
    std::vector<char*> av;
    for (std::string& a : args) av.push_back(a.data());
    av.push_back(nullptr);
    const int rc = run_fate(int(args.size()), av.data());
    if (rc != 0) throw Stop{rc, ""};
    Links l;
    try {
        l = read_links(table, all.outs);
    } catch (const std::exception& e) {
        throw Refused(e.what());
    }
    if (l.outs.empty() || l.outs.back() != &ref) throw Refused("lamina fate left the reference snapshot " + label(ref) + " out");
    return l;
}

// The void at place q of the reference's followed voids, back along the links for as long as they hold.
Track track_by_links(const Outputs& all, const Links& l, const std::vector<int64_t>& snaps, size_t k, int64_t q) {
    const VoidCatalogue& cat0 = all.cat0();
    const size_t i0 = size_t(l.rows.back()[size_t(q)]), nv = l.outs.size();
    Track t = new_track(snaps, all.ztab);
    t.k = int(k);
    t.r_eff0 = r_eff_of(cat0, i0);
    t.center0 = centre_frac(cat0, i0);
    t.index0 = int64_t(i0);
    t.link_frac.assign(snaps.size(), std::nan(""));
    const std::array<float, 3> ref_axis = major_axis(cat0, i0);
    for (size_t i = 0; i < nv; i++) {                    // i = 0: the reference snapshot
        if (q < 0) break;
        if (i > 0) {
            const Back& bk = l.back[nv - 1 - i];
            const double share = bk.frac[size_t(q)];
            q = bk.prog[size_t(q)];
            if (q < 0) break;
            t.link_frac[i] = share;
        }
        const Out& v = *l.outs[nv - 1 - i];
        const int64_t j = l.rows[nv - 1 - i][size_t(q)];
        t.tree_identity[i] = 1;
        read_void(t, i, v.cat, size_t(j), ref_axis);
    }
    int64_t reached = t.snap[0];
    for (size_t i = 0; i < t.snap.size(); i++)
        if (t.catalog_row[i] >= 0) reached = std::min(reached, t.snap[i]);
    say("lamina track: void " + std::to_string(k) + ": row " + std::to_string(i0) + ", delta_min " +
        f("%.2f", cat0.delta_values[i0]) + ", R_v " + f("%.2f", t.q["r_v"][0]) +
        " Mpc: followed by its particles back to snapshot " + std::to_string(reached));
    return t;
}

Tracked track_by_particles(const Options& o, const Outputs& all) {
    Tracked r;
    const Links l = link_by_particles(o, all);
    for (const Out* x : l.outs) r.linked.push_back(x->snap);
    const std::vector<int64_t>& rrows = l.rows.back();
    // the tracked voids (tracked_rows, as the trees link) by their place q in the followed voids
    const std::vector<int64_t> picked = tracked_rows(all.cat0(), size_t(o.n_voids), &r.n_sample);
    std::vector<int64_t> q0s;
    for (int64_t row : picked) {
        const auto at = std::lower_bound(rrows.begin(), rrows.end(), row);
        if (at == rrows.end() || *at != row) throw std::logic_error("a tracked void is not among the followed voids");
        q0s.push_back(int64_t(at - rrows.begin()));
    }
    say("lamina track: snapshot " + label(all.ref()) + ": " + std::to_string(rrows.size()) + " distinct resolved voids, " +
        std::to_string(r.n_sample) + " of them deep; following the " + std::to_string(q0s.size()) +
        " deepest by their particles over snapshots " + say_snaps(r.linked));
    const std::vector<int64_t> snaps_desc(r.linked.rbegin(), r.linked.rend());
    for (size_t k = 0; k < q0s.size(); k++) r.tracks.push_back(track_by_links(all, l, snaps_desc, k, q0s[k]));
    return r;
}

void write_header(TableWriter& tw, const Options& o, const Outputs& all, const Tracked& r) {
    const Out& ref = all.ref();
    const VoidCatalogue& cat0 = ref.cat;
    tw.attr("format", "lamina-void-track-1");
    tw.attr("link", o.link);
    tw.attr("ref_snap", ref.snap);
    tw.attr("sim", ref.in.sim);
    tw.attr("method", ref.in.method);
    tw.attr("prefix", ref.in.prefix);
    tw.attr("n_voids", int64_t(o.n_voids));
    tw.attr("n_tracks", int64_t(r.tracks.size()));
    tw.attr("sample", "distinct, deep, well-resolved voids with an R_v, the deepest first");
    tw.attr("n_sample", int64_t(r.n_sample));
    tw.attr("rules", o.cat.python ? "python" : "default");
    tw.attr("gate", void_gate(o.cat));
    tw.attr("size_rule", cat0.settings.size_rule);
    tw.attr("catalogue", ref.catalogue);
    tw.attr("box_mpc", all.box());
    tw.attr("n_grid", cat0.frame.n);
    tw.attr("sigma_cells", cat0.settings.sigma_cells);
    tw.attr_strings("left_out", all.left_out);
    if (o.link == "trees") {
        tw.attr("sel_factor", o.sel_factor);
        tw.attr("match_factor", o.match_factor);
        tw.attr("min_mass", o.min_mass);
        tw.attr("max_tracers", int64_t(o.max_tracers));
        tw.attr("min_tracers", int64_t(o.min_tracers));
        tw.attr("tree_dir", r.tree_dir);
        tw.attr("box_ckpc_h", r.box_h);
        tw.attr("n_pool", r.n_pool);
    } else {
        tw.attr("exclusive", o.exclusive);
        tw.i64("linked_snaps", r.linked);
    }
    std::vector<int64_t> cs;
    std::vector<std::string> cf;
    for (const Out& x : all.outs) {
        cs.push_back(x.snap);
        cf.push_back(x.catalogue);
    }
    tw.i64("catalogue_snaps", cs);
    tw.strings("catalogue_files", cf);
    std::vector<int64_t> zs;
    std::vector<double> zz;
    for (const auto& [s, z] : all.ztab) {
        zs.push_back(s);
        zz.push_back(z);
    }
    tw.i64("ztab_snaps", zs);
    tw.f64("ztab_redshift", zz);
}

void write_tracks(TableWriter& tw, const std::vector<Track>& tracks, bool by_particles) {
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
        if (by_particles) tw.f64(pre + "link_frac", t.link_frac);
    }
}

// The bands over the tracks: per snapshot the 16/50/84 percentiles where at least half the voids (and 3) have the
// quantity.
void write_bands(TableWriter& tw, const std::vector<Track>& tracks) {
    std::set<int64_t, std::greater<int64_t>> bs;
    for (const Track& t : tracks) bs.insert(t.snap.begin(), t.snap.end());
    const std::vector<int64_t> band_snaps(bs.begin(), bs.end());
    std::vector<double> band_x(band_snaps.size(), std::nan(""));
    for (const Track& t : tracks)
        for (size_t i = 0; i < t.snap.size(); i++) {
            const size_t c = size_t(std::find(band_snaps.begin(), band_snaps.end(), t.snap[i]) - band_snaps.begin());
            band_x[c] = 1.0 + t.redshift[i];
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
}

void measure_and_write(const Options& o) {
    const Outputs all = read_outputs(o);
    const Tracked r = o.link == "trees" ? track_by_trees(o, all) : track_by_particles(o, all);
    TableWriter tw(o.out);
    write_header(tw, o, all, r);
    write_tracks(tw, r.tracks, o.link == "particles");
    write_bands(tw, r.tracks);
    tw.close();
    say("lamina track: " + std::to_string(r.tracks.size()) + " voids tracked -> " + o.out);
}

// the options as they were given, but for the outputs and those that 'lamina fate' does not take
std::vector<std::string> given_for_fate(const po::parsed_options& parsed) {
    static const std::set<std::string> own = {"out",         "link",        "n-voids", "sel-factor", "match-factor", "min-mass",
                                              "max-tracers", "min-tracers", "trees",   "help",       "paths"};
    std::vector<std::string> args;
    for (const auto& opt : parsed.options)
        if (opt.position_key < 0 && !own.count(opt.string_key))
            args.insert(args.end(), opt.original_tokens.begin(), opt.original_tokens.end());
    return args;
}

}  // namespace

int run_track(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("paths", po::value(&o.paths)->multitoken());
    po::positional_options_description pos;
    pos.add("paths", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    try {
        const po::parsed_options parsed = po::command_line_parser(argc, argv).options(all).positional(pos).style(kCliStyle).run();
        po::store(parsed, vm);
        po::notify(vm);
        o.for_fate = given_for_fate(parsed);
    } catch (const std::exception& e) {
        std::cerr << "lamina track: error: " << e.what() << std::endl;
        return 2;
    }
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina track: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());          // the catalogues it builds: their smoothing and Hessian FFTs threaded
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        return say(std::string("lamina track: ") + e.what()), 1;
    } catch (const Stop& s) {
        if (!s.why.empty()) say("lamina track: " + s.why);
        return s.code;
    }
}

}  // namespace lamina
