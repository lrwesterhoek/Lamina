// lamina basins: what a snapshot's voids become (or were), by the matter in their cores. Every cell of the smoothed
// density flows down to a minimum, which cuts the box into basins, one a void (the watershed of Platen, van de Weygaert &
// Jones 2007, at a fixed smoothing length and without their depth cut). A void is followed by its core, the particles
// near its minimum: the basin that holds most of them in another snapshot is the void's heir there. Where the cores of
// several voids share an heir, the one that gives it the most matter lives on and the others have merged into it.
//
// 'lamina fate' follows the matter within R_v, the radius out to which a void is underdense on average. Late voids have
// such radii of several times their spacing (their spheres overlap many times over), so two voids can share a
// descendant without ever meeting; the basins do not overlap.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

#include <omp.h>

#include "../voids/basin_cells.h"
#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../grids/region_map.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_tables.h"
#include "../voids/voids.h"
#include "../voids/watershed.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const std::vector<std::string> kClasses{"grows", "shrinks", "merged", "crushed", "none"};
enum : int8_t { kGrows = 0, kShrinks = 1, kMerged = 2, kCrushed = 3, kNone = 4 };
constexpr int64_t kMinCore = 10;   // fewer particles in a core: no volume from their second moments
constexpr double kSurroundings = 3.;   // a void's surroundings: the contrast smoothed over this many of its smoothing lengths

// ------------------------------------------------------------------ one snapshot
struct Snap {
    OutputInput in;
    std::string particles;                       // its file
    double a = 0;
};

struct Particles {
    h5::Id file, pos, ids;
    double box = 0;
    int64_t n = 0;
    explicit Particles(const std::string& path) {
        file = h5::open_file(path);
        const h5::Id hdr = h5::open_group(file, "Header");
        box = h5::attr_doubles(hdr, "BoxSize").at(0);
        pos = h5::open_dataset(file, "PartType1/Coordinates");
        ids = h5::open_dataset(file, "PartType1/ParticleIDs");
        n = int64_t(h5::shape_of(ids).rows());
        if (int64_t(h5::shape_of(pos).rows()) != n || !(box > 0)) throw std::runtime_error(path + ": not a particle file");
    }
};

double scale_factor(const std::string& combined, double z) {
    return h5::header_value(h5::open_file(combined), "Time").value_or(1. / (1. + z));
}

double det3(const std::array<double, 6>& t) {   // xx yy zz xy xz yz
    return t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
}

// ------------------------------------------------------------------ the shares the figures show
// The voids in bins of equal number of one property: the bin edges, each void's bin, and per bin the median and the count
struct Bins {
    std::vector<double> edges, median;
    std::vector<int64_t> of, count;
    size_t size() const { return count.size(); }
};
Bins equal_bins(const std::vector<double>& x) {
    Bins b;
    const size_t n = x.size(), nb = size_t(std::clamp<int64_t>(int64_t(n) / 20, 1, n > 1500 ? 8 : 6));
    std::vector<double> q, sorted = x;
    for (size_t i = 0; i <= nb; i++) q.push_back(100. * double(i) / double(nb));
    b.edges = np_percentiles(sorted, q);
    std::vector<std::vector<double>> in(nb);
    for (double v : x) {
        const int64_t k = int64_t(std::upper_bound(b.edges.begin(), b.edges.end(), v) - b.edges.begin()) - 1;
        b.of.push_back(std::clamp<int64_t>(k, 0, int64_t(nb) - 1));
        in[size_t(b.of.back())].push_back(v);
    }
    for (std::vector<double>& v : in) {
        b.count.push_back(int64_t(v.size()));
        b.median.push_back(v.empty() ? std::nan("") : np_median(v));
    }
    return b;
}
// '<name>': of the voids in each bin the shares that merged, collapsed, and either of the two; '<name>_err' their
// binomial errors, at least that of half a void. 'own': the snapshot the voids are of, where the shares are 0 without one
void write_shares(TableWriter& tw, const std::string& name, const std::vector<int64_t>& cls, const std::vector<int64_t>& bin,
                  size_t nb, bool own) {
    std::vector<double> share, err, n(nb, 0.), hit(3 * nb, 0.);
    for (size_t i = 0; i < cls.size(); i++) {
        const size_t b = size_t(bin[i]);
        n[b]++;
        for (size_t k = 0; k < 3; k++) hit[3 * b + k] += k == 2 ? cls[i] == kMerged || cls[i] == kCrushed : cls[i] == int64_t(kMerged + k);
    }
    for (size_t j = 0; j < hit.size(); j++) {
        const double m = n[j / 3], p = m > 0 ? hit[j] / m : std::nan("");
        share.push_back(p);
        err.push_back(!(m > 0) ? std::nan("") : own ? 0. : std::sqrt(std::max(p * (1. - p), 0.25 / m) / m));
    }
    tw.f64(name, share, {hsize_t(nb), 3});
    tw.f64(name + "_err", err, {hsize_t(nb), 3});
}

// what a person asks for
struct Options {
    std::vector<std::string> paths;
    std::string out, estimator, ref_snap;
    double smooth_mpc = 0, core = 1., box_mpc = 0;
    int64_t chunk = 8'000'000, most_cells = 0;
    bool copies = false, no_map = false;
    int threads = 0;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina basins <output> <output> [<output> ...] -o <table.h5> [--ref-snap SNAP] [options]\n\n"
        "What the voids of one snapshot become in the others: each grows, shrinks, merges into another or collapses, followed "
        "by the particles in its core. The voids are the density's basins, which do not overlap (unlike 'lamina fate''s "
        "spheres). Each output lies beside its combined_NNN.hdf5, or its .gui.json names the snapshot it was made from.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("ref-snap", po::value(&o.ref_snap), "SNAP: the snapshot whose voids are followed (default: the first output)")
        ("smooth-mpc", po::value(&o.smooth_mpc), "the smoothing length in Mpc (default: the void catalogue's)")
        ("core", po::value(&o.core), "the core's radius in smoothing lengths (default 1)")
        ("estimator", po::value(&o.estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&o.box_mpc), "the box side in Mpc, when the output does not say it")
        ("cells", po::value(&o.most_cells), "also the voids' basins and the smoothed contrast, on a grid of at most this many cells a side")
        ("chunk", po::value(&o.chunk), "particles read at a time (default 8000000)")
        ("copies", po::bool_switch(&o.copies), "read the densities off their coarse copies where those are enough (the numbers change by "
                                                "their rounding)")
        ("no-map", po::bool_switch(&o.no_map), "leave out the slabs for the maps (a table for Explore)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o, const po::variables_map& vm) {
    if (o.out.empty() || o.paths.size() < 2) return "give two or more outputs and -o <table.h5> ('lamina basins --help')";
    if (vm.count("cells") && o.most_cells < 8) return "--cells must be 8 or more";
    if (o.chunk < 1) return "--chunk must be positive";
    if (!(o.core > 0)) return "--core must be positive";
    if (vm.count("smooth-mpc") && !(o.smooth_mpc > 0)) return "--smooth-mpc must be positive";
    return "";
}

double frac(double u) {
    const double w = u - std::floor(u);
    return w >= 1. ? 0. : w;
}

// the snapshots, the one whose voids are followed and the latest, and what all share
struct Snaps {
    std::vector<Snap> all;
    size_t ref = 0, last = 0;
    double box = 0, sigma = 0;                     // Mpc
    std::array<double, 3> corner{};
    const Snap& reference() const { return all[ref]; }
    // a particle's place in fractions of its box, from the grids' corner (not at 0 where a run was given '--box')
    void place(const double* x, double wide, double u[3]) const {
        for (size_t d = 0; d < 3; d++) u[d] = frac(x[d] / wide - corner[d] / box);
    }
};

Snaps read_snaps(const Options& o) {
    Snaps r;
    std::vector<Snap>& snaps = r.all;
    InputOverrides ov;
    ov.estimator = o.estimator;
    if (o.box_mpc > 0) ov.box_mpc = o.box_mpc;
    for (const std::string& p : o.paths) {
        Snap s;
        s.in = find_output(p, ov);
        if (s.in.kind != "grids" || s.in.dim != 3 || !s.in.frame.periodic)
            throw std::runtime_error(s.in.root + ": the basins need a periodic 3D box of grids");
        const fs::path dir = fs::path(s.in.root).parent_path();
        const std::string name = dir.filename().generic_string();
        if (s.in.snap.empty() && name.rfind("snapdir_", 0) == 0) s.in.snap = name.substr(8);
        s.particles = explore::tables::particles_file(s.in.density_path);
        if (s.particles.empty())
            throw std::runtime_error(s.in.root + ": no particle file combined_" + s.in.snap + ".hdf5 beside it ('lamina merge' makes it), nor the one its .gui.json names");
        s.a = scale_factor(s.particles, s.in.redshift);
        snaps.push_back(std::move(s));
    }
    r.ref = o.ref_snap.empty() ? 0 : snaps.size();
    for (size_t i = 0; i < snaps.size() && !o.ref_snap.empty(); i++)
        if (snaps[i].in.snap == o.ref_snap) r.ref = i;
    if (r.ref == snaps.size()) throw std::runtime_error("--ref-snap " + o.ref_snap + " is none of the outputs");
    r.last = r.ref;
    for (size_t s = 0; s < snaps.size(); s++)
        if (snaps[s].a > snaps[r.last].a) r.last = s;
    r.box = r.reference().in.frame.box_mpc();
    r.sigma = o.smooth_mpc > 0 ? o.smooth_mpc : 10. * r.box / 512.;
    r.corner = r.reference().in.frame.lo_mpc;
    return r;
}

// The smoothed contrast's basins, on blocks of cells that keep at least 8 of them (else the grid's own cells) in a
// smoothing length. around: also the contrast smoothed over kSurroundings of those lengths, at the minima. r08: the
// radius (Mpc) about each minimum out to which the matter inside, not smoothed, is under a fifth of the mean density, as
// the void catalogue's (NaN: never so empty).
Basins basins_of(const Snaps& sn, const Snap& s, bool copies, std::vector<double>& r08, std::vector<double>* around = nullptr) {
    bool same = std::fabs(s.in.frame.box_mpc() / sn.box - 1.) <= 1e-5;
    for (size_t d = 0; d < 3; d++) same = same && std::fabs(s.in.frame.lo_mpc[d] - sn.corner[d]) <= 1e-5 * sn.box;
    if (!same)
        throw std::runtime_error(s.in.root + ": another box than " + sn.reference().in.root + "'s");
    int k = 1;
    while (s.in.n % (2 * k) == 0 && sn.sigma / (s.in.frame.cell_mpc * 2 * k) >= 8.) k *= 2;
    Grid<float> g = read_density(s.in, k, copies);
    density_contrast_inplace(g);
    Frame fr = s.in.frame;
    fr.n = g.n0, fr.cell_mpc *= k;
    Grid<float> wide, raw = g;
    gaussian_filter_fourier(g, sn.sigma / fr.cell_mpc, kSurroundings * sn.sigma / fr.cell_mpc, around ? &wide : nullptr);
    Basins b = find_basins(std::move(g));
    if (around)
        for (int64_t c : b.cell) around->push_back(double(wide.v[size_t(c)]));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < raw.v.size(); i++) raw.v[i] += 1.f;
    std::vector<Cell> at;
    for (int64_t c : b.cell) at.push_back({c / (b.n * b.n), (c / b.n) % b.n, c % b.n});
    r08 = raw_radii(raw, at, fr, VoidSettings()).r_cells;
    for (double& x : r08) x *= fr.cell_mpc;
    return b;
}

using Centres = std::vector<std::array<double, 3>>;

// the minima in fractions of the box
Centres centres_of(const Basins& r) {
    const int64_t n0 = r.n;
    Centres centre;
    for (const int64_t c : r.cell)
        centre.push_back({(double(c / (n0 * n0)) + 0.5) / double(n0), (double((c / n0) % n0) + 0.5) / double(n0),
                          (double(c % n0) + 0.5) / double(n0)});
    return centre;
}

size_t cell_at(const double* u, int64_t n) {
    int64_t c = 0;
    for (int d = 0; d < 3; d++) c = c * n + std::min(n - 1, int64_t(u[d] * double(n)));
    return size_t(c);
}

// The first and second moments of a core about its void's minimum, box units: sums in fixed point, the same whatever the
// threads and the order.
constexpr double kFix = 1099511627776.;   // 2^40
void add_moments(const double* u, const std::array<double, 3>& about, int64_t* sum) {
    double e[3];
    for (int d = 0; d < 3; d++) {
        e[d] = u[d] - about[size_t(d)];
        e[d] -= std::nearbyint(e[d]);
    }
    const double q[9] = {e[0], e[1], e[2], e[0] * e[0], e[1] * e[1], e[2] * e[2], e[0] * e[1], e[0] * e[2], e[1] * e[2]};
    for (int k = 0; k < 9; k++) sum[k] += std::llround(q[k] * kFix);
}

std::vector<int64_t> total(const std::vector<std::vector<int64_t>>& sums, size_t nv) {
    std::vector<int64_t> all(nv * 9, 0);
    for (const std::vector<int64_t>& sum : sums)
        for (size_t k = 0; k < sum.size(); k++) all[k] += sum[k];
    return all;
}

// The basin of every particle at the reference snapshot, by ID, and whether it is in the core.
constexpr uint32_t kCore = 1u << 31, kNobody = kCore - 1;
struct Matter {
    std::vector<uint32_t> who;                     // of ID id0 + i
    uint64_t id0 = 0, id_min = 0, id_max = 0;
    int64_t np = 0, n_ids = 0;                     // particles, and the IDs among them
    std::vector<int64_t> n_core, n_matter;         // per void
    std::vector<int64_t> moments;                  // of the cores: nine sums a void
    uint32_t of(uint64_t id) const { return id < id_min || id > id_max ? kNobody : who[size_t(id - id0)]; }
};

// the particles read at a time
struct Rows {
    std::vector<uint64_t> ids;
    std::vector<double> x;
    explicit Rows(int64_t chunk) : ids(static_cast<size_t>(chunk)), x(static_cast<size_t>(3 * chunk)) {}
    int64_t chunk() const { return int64_t(ids.size()); }
};

// One pass over the reference snapshot's particles; false: an ID that the table 'who' has no place for.
bool follow(const Snaps& sn, const Particles& p, const Basins& r, const Centres& centre, double r_core, Rows& rows, Matter& mt) {
    const size_t nv = r.size();
    const int64_t np = p.n, chunk = rows.chunk(), n0 = r.n;
    const std::vector<uint64_t>& ids = rows.ids;
    const std::vector<double>& x = rows.x;
    std::vector<std::vector<int64_t>> sums(static_cast<size_t>(omp_get_max_threads()));
    mt.id_min = std::numeric_limits<uint64_t>::max(), mt.id_max = 0;
    for (int64_t lo = 0; lo < np; lo += chunk) {
        const int64_t m = std::min(chunk, np - lo);
        h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, rows.ids.data());
        uint64_t least = mt.id_min, most = mt.id_max;
#pragma omp parallel for schedule(static) reduction(min : least) reduction(max : most)
        for (int64_t i = 0; i < m; i++) least = std::min(least, ids[size_t(i)]), most = std::max(most, ids[size_t(i)]);
        mt.id_min = least, mt.id_max = most;
        if (mt.id_min < mt.id0 || mt.id_max - mt.id0 >= mt.who.size()) return false;
        h5::read_rows(p.pos, hsize_t(lo), hsize_t(m), H5T_NATIVE_DOUBLE, rows.x.data());
#pragma omp parallel
        {
            std::vector<int64_t>& sum = sums[size_t(omp_get_thread_num())];
            if (sum.empty()) sum.assign(size_t(nv) * 9, 0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < m; i++) {
                double u[3], r2 = 0;
                sn.place(&x[size_t(3 * i)], p.box, u);
                const uint32_t v = uint32_t(r.label[cell_at(u, n0)]);
                for (int d = 0; d < 3; d++) {
                    double e = u[d] - centre[v][size_t(d)];
                    e -= std::nearbyint(e);
                    r2 += e * e;
                }
                const bool in_core = r2 <= r_core * r_core;
                mt.who[size_t(ids[size_t(i)] - mt.id0)] = v | (in_core ? kCore : 0u);
                if (in_core) add_moments(u, centre[v], &sum[size_t(v) * 9]);
            }
        }
    }
    mt.moments = total(sums, nv);
    return true;
}

Matter follow_reference(const Options& o, const Snaps& sn, const Basins& r, const Centres& centre, Rows& rows) {
    Matter mt;
    const std::string& file = sn.reference().particles;
    const double r_core = o.core * sn.sigma / sn.box;
    const Particles p(file);
    const int64_t np = p.n, chunk = rows.chunk();
    mt.np = np;
    // most snapshots' IDs run from 1 to the number of particles, and one pass over the file will do; where they
    // do not, a pass over the IDs alone gives their range first
    mt.who.assign(size_t(np) + 1, kNobody);
    if (!follow(sn, p, r, centre, r_core, rows, mt)) {
        mt.id_min = std::numeric_limits<uint64_t>::max(), mt.id_max = 0;
        for (int64_t lo = 0; lo < np; lo += chunk) {
            const int64_t m = std::min(chunk, np - lo);
            h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, rows.ids.data());
            for (int64_t i = 0; i < m; i++) {
                mt.id_min = std::min(mt.id_min, rows.ids[size_t(i)]);
                mt.id_max = std::max(mt.id_max, rows.ids[size_t(i)]);
            }
        }
        if (mt.id_max - mt.id_min >= 4 * uint64_t(np) + 1'000'000)
            throw std::runtime_error(file + ": the particle IDs run from " + std::to_string(mt.id_min) + " to " +
                                     std::to_string(mt.id_max) + " for " + std::to_string(np) + " particles: too sparse to follow");
        mt.id0 = mt.id_min;
        mt.who = std::vector<uint32_t>();
        mt.who.assign(size_t(mt.id_max - mt.id_min + 1), kNobody);
        if (!follow(sn, p, r, centre, r_core, rows, mt))
            throw std::runtime_error(file + ": the particle IDs changed while they were read");
    }
    mt.n_core.assign(r.size(), 0);
    mt.n_matter.assign(r.size(), 0);
    for (uint32_t w : mt.who)
        if (w != kNobody) {
            mt.n_ids++;
            mt.n_matter[w & ~kCore]++;
            if (w & kCore) mt.n_core[w & ~kCore]++;
        }
    return mt;
}

// the reference snapshot's basins and their voids: size, place, way out
struct Voids {
    Basins b;
    Centres centre;
    std::vector<double> around, r08;               // the contrast around each, Mpc
    std::vector<double> volume, radius, pos;       // Mpc^3, Mpc
    std::vector<size_t> rows;                      // the basins whose minimum is underdense: the rest are no voids
    size_t size() const { return b.size(); }
};

Voids voids_of(const Snaps& sn, bool copies) {
    Voids v;
    v.b = basins_of(sn, sn.reference(), copies, v.r08, &v.around);
    v.centre = centres_of(v.b);
    const double cell_vol = std::pow(sn.box / double(v.b.n), 3.);
    for (size_t i = 0; i < v.size(); i++) {
        v.volume.push_back(double(v.b.cells[i]) * cell_vol);
        v.radius.push_back(std::cbrt(3. * v.volume.back() / (4. * std::numbers::pi)));
        for (double c : v.centre[i]) v.pos.push_back(c * sn.box);
        if (v.b.delta[i] < 0.f) v.rows.push_back(i);
    }
    return v;
}

void write_header(TableWriter& tw, const Options& o, const Snaps& sn, int64_t np) {
    const Snap& ref = sn.reference();
    tw.attr("format", "lamina-void-basins-1");
    tw.attr_strings("classes", kClasses);
    tw.attr("sim", ref.in.sim);
    tw.attr("ref_snap", ref.in.snap);
    tw.attr("ref", int64_t(sn.ref));
    tw.attr("box_mpc", sn.box);
    tw.attr("sigma_mpc", sn.sigma);
    tw.attr("core", o.core);
    tw.attr("n_particles", np);
    std::vector<std::string> labels;
    std::vector<double> as, zs, ages;
    const theory::Cosmo cosmo = theory::snapshot_cosmology(ref.particles);
    for (const Snap& s : sn.all) {
        labels.push_back(s.in.snap);
        as.push_back(s.a);
        zs.push_back(1. / s.a - 1.);
        ages.push_back(theory::age_gyr(s.a, cosmo));
    }
    tw.strings("snaps", labels);
    tw.f64("a", as);
    tw.f64("redshift", zs);
    tw.f64("age_gyr", ages);
}

// The voids' way out: the lowest pass to a deeper void (watershed.h), and how much denser than the centre that is, as a
// share of the centre's density (returned).
std::vector<double> write_walls(TableWriter& tw, const Basins& r) {
    std::vector<double> wall, wall_height;
    const BasinTree t = join_basins(r);
    double highest = 0.;
    for (size_t v = 0; v < size_t(r.size()); v++) {
        const double centre_density = std::max(1. + double(r.delta[v]), 1e-6);
        wall.push_back(t.pass[v] < 0 ? std::nan("") : double(r.field.v[size_t(t.pass[v])]));
        wall_height.push_back(t.pass[v] < 0 ? -1. : std::max((1. + wall.back()) / centre_density - 1., 0.));
        highest = std::max(highest, wall_height.back());
    }
    for (double& x : wall_height)      // the deepest void of the box has none: it counts with the highest
        if (x < 0) x = highest;
    tw.f64("wall", wall);
    tw.f64("wall_height", wall_height);
    tw.i64("wall_parent", std::vector<int64_t>(t.parent.begin(), t.parent.end()));   // the deeper void it leads to (-1: none)
    tw.i64("wall_across", std::vector<int64_t>(t.across.begin(), t.across.end()));   // the basin right behind it
    return wall_height;
}

void write_voids(TableWriter& tw, const Voids& v, const Matter& mt) {
    tw.f64("volume_mpc3", v.volume);
    tw.f64("radius_mpc", v.radius);          // of the sphere of the same volume
    tw.f64("pos_mpc", v.pos, {hsize_t(v.size()), 3});
    tw.f64("delta", std::vector<double>(v.b.delta.begin(), v.b.delta.end()));
    tw.i64("n_core", mt.n_core);
    tw.i64("n_particles_in", mt.n_matter);
}

// The voids binned by size, by their surroundings (Sheth & van de Weygaert 2004: a void in an overdense region is squeezed
// out of existence, one in an underdense region merges) and by the height of their walls.
struct Census {
    Bins by_size, by_around, by_wall;
};

Census write_census(TableWriter& tw, const Voids& v, double sigma) {
    tw.f64("surroundings", v.around);
    const std::vector<double> wall_height = write_walls(tw, v.b);
    tw.attr("surroundings_mpc", kSurroundings * sigma);
    auto binned = [&](const std::vector<double>& x) {
        std::vector<double> y;
        for (size_t i : v.rows) y.push_back(x[i]);
        return y.empty() ? Bins{} : equal_bins(y);
    };
    const Census c{binned(v.radius), binned(v.around), binned(wall_height)};
    tw.attr("n_voids", int64_t(v.rows.size()));
    for (const auto& [name, b] : {std::pair{"size", &c.by_size}, std::pair{"surroundings", &c.by_around}, std::pair{"wall", &c.by_wall}}) {
        tw.f64(std::string(name) + "_bin_edges", b->edges);
        tw.f64(std::string(name) + "_bin_median", b->median);
        tw.i64(std::string(name) + "_bin_count", b->count);
    }
    return c;
}

// The voids' matter in the basins of snapshot s: per pair void * basins + basin the particles of the cores and of all of
// it, and the cores' moments.
struct Shared {
    PairCounts cores, matter;
    std::vector<int64_t> moments;
};

Shared share_matter(const Snaps& sn, size_t s, const Voids& voids, const Basins& b, const Matter& mt, Rows& rows) {
    const uint64_t nb = b.size(), nv = voids.size();
    const size_t nt = size_t(omp_get_max_threads());
    std::vector<PairCounts> cores(nt), matter(nt);
    const Particles p(sn.all[s].particles);
    Shared out;
    // the reference snapshot's own matter is all in its own basins, and its moments are known, when every particle has an ID
    // of its own; where two share one, that one is followed twice as in any other snapshot
    if (s == sn.ref && mt.n_ids == mt.np) {
        for (uint64_t v = 0; v < nv; v++) {
            if (mt.n_matter[v] > 0) out.matter.add(v * nb + v, mt.n_matter[v]);
            if (mt.n_core[v] > 0) out.cores.add(v * nb + v, mt.n_core[v]);
        }
        out.moments = mt.moments;
        return out;
    }
    std::vector<std::vector<int64_t>> sums(nt);
    const std::vector<uint64_t>& ids = rows.ids;
    const std::vector<double>& x = rows.x;
    int64_t lost = 0;
    for (int64_t lo = 0; lo < p.n; lo += rows.chunk()) {
        const int64_t m = std::min(rows.chunk(), p.n - lo);
        h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, rows.ids.data());
        h5::read_rows(p.pos, hsize_t(lo), hsize_t(m), H5T_NATIVE_DOUBLE, rows.x.data());
#pragma omp parallel reduction(+ : lost)
        {
            const size_t t = size_t(omp_get_thread_num());
            std::vector<int64_t>& sum = sums[t];
            if (sum.empty()) sum.assign(size_t(nv) * 9, 0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < m; i++) {
                const uint32_t w = mt.of(ids[size_t(i)]);
                if (w == kNobody) {
                    lost++;
                    continue;
                }
                const uint64_t v = w & ~kCore;
                double u[3];
                sn.place(&x[size_t(3 * i)], p.box, u);
                const uint64_t l = uint64_t(b.label[cell_at(u, b.n)]);
                matter[t].add(v * nb + l, 1);
                if (!(w & kCore)) continue;
                cores[t].add(v * nb + l, 1);
                add_moments(u, voids.centre[v], &sum[size_t(v) * 9]);
            }
        }
    }
    if (lost > 0)
        say("lamina basins:   snapshot " + sn.all[s].in.snap + ": " + std::to_string(lost) + " particles are not in snapshot " +
            sn.reference().in.snap);
    out.moments = total(sums, nv);
    out.cores = std::move(cores[0]);
    out.matter = std::move(matter[0]);
    for (size_t t = 1; t < nt; t++) {
        cores[t].each([&](uint64_t k, int64_t c) { out.cores.add(k, c); });
        matter[t].each([&](uint64_t k, int64_t c) { out.matter.add(k, c); });
        cores[t] = PairCounts(), matter[t] = PairCounts();
    }
    return out;
}

// What the voids have become in one snapshot, per void.
struct Fates {
    std::vector<int64_t> cls, heir, into;          // heir: the basin with most of the core; into: the void that lives on there
    std::vector<double> ratio, core_volume, there, shift, share, kept, core_pos;
};

// The heir of each void (the lower basin on a tie), and the void that lives on in each basin: of those whose heir it is,
// the one that gave it most matter. held, given: the particles of the core and of all the matter in the heir.
void find_heirs(const Shared& sh, uint64_t nb, Fates& f, std::vector<int64_t>& held, std::vector<int64_t>& given) {
    const int64_t nv = int64_t(f.heir.size());
    sh.cores.each([&](uint64_t k, int64_t c) {
        const size_t v = size_t(k / nb);
        const int64_t l = int64_t(k % nb);
        if (c > held[v] || (c == held[v] && l < f.heir[v])) held[v] = c, f.heir[v] = l;
    });
    sh.matter.each([&](uint64_t k, int64_t c) {
        const size_t v = size_t(k / nb);
        if (f.heir[v] == int64_t(k % nb)) given[v] = c;
    });
    std::vector<int64_t> main(size_t(nb), -1);   // the void that lives on in each basin
    for (int64_t v = 0; v < nv; v++) {
        if (f.heir[size_t(v)] < 0) continue;
        int64_t& w = main[size_t(f.heir[size_t(v)])];
        if (w < 0 || given[size_t(v)] > given[size_t(w)]) w = v;
    }
    for (int64_t v = 0; v < nv; v++)
        if (f.heir[size_t(v)] >= 0) f.into[size_t(v)] = main[size_t(f.heir[size_t(v)])];
}

// det_ref: the determinants of the cores' second moments at the reference snapshot, which every later volume is against:
// written with that snapshot, which comes first.
Fates fates_of(const Snaps& sn, size_t s, const Voids& voids, const Basins& b, const Matter& mt, const Shared& sh,
               std::vector<double>& det_ref) {
    const size_t nv = voids.size();
    Fates f;
    f.cls.assign(nv, kNone);
    f.heir.assign(nv, -1);
    f.into.assign(nv, -1);
    for (auto* v : {&f.ratio, &f.core_volume, &f.there, &f.shift, &f.share, &f.kept}) v->assign(nv, std::nan(""));
    f.core_pos.assign(3 * nv, std::nan(""));
    std::vector<int64_t> held(nv, 0), given(nv, 0);
    find_heirs(sh, b.size(), f, held, given);
    const bool is_ref = s == sn.ref, later = sn.all[s].a > sn.reference().a;
    const double vol_b = std::pow(sn.box / double(b.n), 3.);
    for (size_t v = 0; v < size_t(nv); v++) {
        if (f.heir[v] < 0) continue;     // no particle in its core
        const double c = double(mt.n_core[v]);
        std::array<double, 9> q;
        for (size_t k = 0; k < 9; k++) q[k] = double(sh.moments[v * 9 + k]) / kFix / c;
        const double det = det3({q[3] - q[0] * q[0], q[4] - q[1] * q[1], q[5] - q[2] * q[2], q[6] - q[0] * q[1],
                                 q[7] - q[0] * q[2], q[8] - q[1] * q[2]});
        if (is_ref) det_ref[v] = det;
        if (mt.n_core[v] >= kMinCore && det_ref[v] > 0) f.core_volume[v] = std::sqrt(std::max(det, 0.) / det_ref[v]);
        double at[3];
        for (int d = 0; d < 3; d++) f.core_pos[3 * v + size_t(d)] = sn.box * (at[d] = frac(voids.centre[v][size_t(d)] + q[size_t(d)]));
        f.there[v] = double(b.field.v[cell_at(at, b.n)]);
        f.shift[v] = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) * sn.box;
        f.share[v] = double(held[v]) / c;
        f.kept[v] = double(given[v]) / double(mt.n_matter[v]);
        f.ratio[v] = double(b.cells[size_t(f.heir[v])]) * vol_b / voids.volume[v];
        const bool lives = f.into[v] == int64_t(v);
        f.cls[v] = later && (f.core_volume[v] < 1. || f.there[v] >= 0.) ? kCrushed : !lives ? kMerged : f.ratio[v] >= 1. ? kGrows : kShrinks;
        if (is_ref) f.cls[v] = voids.b.delta[v] >= 0.f ? kCrushed : kGrows;
    }
    return f;
}

void write_fates(TableWriter& tw, const std::string& pre, const Fates& f, const Basins& b, const std::vector<double>& r08, double box) {
    const uint64_t nb = b.size();
    const double vol_b = std::pow(box / double(b.n), 3.);
    tw.i64(pre + "cls", f.cls);
    tw.i64(pre + "heir", f.heir);
    tw.i64(pre + "lives_in", f.into);        // the reference void that lives on in the heir (itself: it lives on)
    tw.f64(pre + "volume_ratio", f.ratio);   // the heir's comoving volume over the void's own
    tw.f64(pre + "core_volume", f.core_volume);   // NaN: fewer than kMinCore particles
    tw.f64(pre + "core_share", f.share);     // of the core, in the heir
    tw.f64(pre + "matter_share", f.kept);    // of the void's matter, in the heir
    tw.f64(pre + "core_delta", f.there);
    tw.f64(pre + "core_shift_mpc", f.shift);
    tw.f64(pre + "core_pos_mpc", f.core_pos, {hsize_t(f.cls.size()), 3});   // its mean place, wrapped into the box
    std::vector<double> bpos, bvol;
    for (size_t l = 0; l < nb; l++) {
        const int64_t c = b.cell[l];
        for (int64_t q : {c / (b.n * b.n), (c / b.n) % b.n, c % b.n}) bpos.push_back((double(q) + 0.5) / double(b.n) * box);
        bvol.push_back(double(b.cells[l]) * vol_b);
    }
    tw.f64(pre + "basin_pos_mpc", bpos, {hsize_t(nb), 3});
    tw.f64(pre + "basin_volume_mpc3", bvol);
    tw.f64(pre + "basin_delta", std::vector<double>(b.delta.begin(), b.delta.end()));
    tw.f64(pre + "basin_r08_mpc", r08);
}

// The census of the voids that were underdense at the reference snapshot.
void write_counts(TableWriter& tw, const std::string& pre, const Snaps& sn, size_t s, const Voids& voids, const Census& census,
                  const Fates& f, double t1) {
    const bool is_ref = s == sn.ref;
    std::vector<int64_t> cls, counts(kClasses.size(), 0);
    std::vector<double> cv;
    for (size_t v : voids.rows) {
        cls.push_back(f.cls[v]);
        counts[size_t(f.cls[v])]++;
        if (std::isfinite(f.core_volume[v])) cv.push_back(f.core_volume[v]);
    }
    if (!voids.rows.empty()) {
        write_shares(tw, pre + "share", cls, std::vector<int64_t>(cls.size(), 0), 1, is_ref);
        write_shares(tw, pre + "share_by_size", cls, census.by_size.of, census.by_size.size(), is_ref);
        write_shares(tw, pre + "share_by_surroundings", cls, census.by_around.of, census.by_around.size(), is_ref);
        write_shares(tw, pre + "share_by_wall", cls, census.by_wall.of, census.by_wall.size(), is_ref);
    }
    tw.i64(pre + "class_counts", counts);
    const double median = cv.empty() ? std::nan("") : np_median(cv);
    tw.attr(pre + "core_volume_median", median);
    if (is_ref) return;
    std::string line;
    for (size_t c = 0; c < kClasses.size(); c++)
        if (c < 4 || counts[c]) line += "  " + kClasses[c] + " " + std::to_string(counts[c]);
    say("lamina basins: " + sn.reference().in.snap + " -> " + sn.all[s].in.snap + " (a = " + fmt_g(sn.all[s].a, 4) + "): " +
        std::to_string(voids.rows.size()) + " voids:" + line + ";  core volume x " + fmt_g(median, 4) + "  (" +
        fmt_g(omp_get_wtime() - t1, 3) + " s)");
}

// Every snapshot, the reference first; the classes at the latest one are returned.
std::vector<int64_t> write_snapshots(TableWriter& tw, const Options& o, const Snaps& sn, const Voids& voids, const Census& census,
                                     const Matter& mt, Rows& rows) {
    std::vector<double> det_ref(voids.size(), 0.);
    std::vector<size_t> order{sn.ref};
    for (size_t i = 0; i < sn.all.size(); i++)
        if (i != sn.ref) order.push_back(i);
    std::vector<int64_t> cls_last;
    for (size_t s : order) {
        const double t1 = omp_get_wtime();
        Basins other;
        std::vector<double> r08;
        if (s != sn.ref) other = basins_of(sn, sn.all[s], o.copies, r08);
        const Basins& b = s == sn.ref ? voids.b : other;
        const Fates f = fates_of(sn, s, voids, b, mt, share_matter(sn, s, voids, b, mt, rows), det_ref);
        const std::string pre = "snap" + std::to_string(s) + "_";
        write_fates(tw, pre, f, b, s == sn.ref ? voids.r08 : r08, sn.box);
        write_counts(tw, pre, sn, s, voids, census, f, t1);
        if (s == sn.last) cls_last = f.cls;
    }
    return cls_last;
}

// The same slab across the first axis at every snapshot, two smoothing lengths deep, where most of the voids that are gone
// at the last one (cls_last) had their minimum; and the basins in its middle plane at the reference snapshot.
void write_maps(TableWriter& tw, const Snaps& sn, const Voids& voids, const std::vector<int64_t>& cls_last) {
    const std::vector<Snap>& snaps = sn.all;
    const Basins& r = voids.b;
    const double box = sn.box, sigma = sn.sigma;
    const int64_t n0 = r.n;
    const double depth = std::min(2. * sigma, box);
    double at = 0.5 * depth;
    int64_t most = -1;
    for (double x0 = 0.5 * depth; x0 < box; x0 += 0.5 * depth) {
        int64_t k = 0;
        for (size_t v : voids.rows) {
            const double d = voids.pos[3 * v] - x0;
            k += std::fabs(d - box * std::nearbyint(d / box)) < 0.5 * depth && (sn.last == sn.ref || cls_last[v] == kMerged || cls_last[v] == kCrushed);
        }
        if (k > most) most = k, at = x0;
    }
    tw.attr("map_position_mpc", at);
    tw.attr("map_depth_mpc", depth);
    for (size_t s = 0; s < snaps.size(); s++) {
        const int64_t m = snaps[s].in.n, i0 = int64_t(std::floor((at - 0.5 * depth) / box * double(m)));
        const int64_t planes = std::max<int64_t>(1, std::llround(depth / box * double(m)));
        tw.f32("snap" + std::to_string(s) + "_map", read_density_slab(snaps[s].in, i0, i0 + planes), {hsize_t(m), hsize_t(m)});
    }
    const int64_t mid = std::min(n0 - 1, int64_t(at / box * double(n0)));
    std::vector<int64_t> plane(size_t(n0 * n0));
    for (int64_t c = 0; c < n0 * n0; c++) plane[size_t(c)] = r.label[size_t(mid * n0 * n0 + c)];
    tw.i64("map_basin", clean_region_map(std::move(plane), n0, disc_cells(sigma, box, n0)), {hsize_t(n0), hsize_t(n0)});
}

void measure_and_write(const Options& o) {
    const Snaps sn = read_snaps(o);
    const Snap& ref = sn.reference();
    const double t0 = omp_get_wtime();
    const Voids voids = voids_of(sn, o.copies);
    say("lamina basins: snapshot " + ref.in.snap + " (a = " + fmt_g(ref.a, 4) + "): " + std::to_string(voids.size()) + " basins at " +
        fmt_g(sn.sigma, 4) + " Mpc smoothing on " + std::to_string(voids.b.n) + "^3 cells");
    Rows rows(o.chunk);
    const Matter mt = follow_reference(o, sn, voids.b, voids.centre, rows);
    TableWriter tw(o.out);
    write_header(tw, o, sn, mt.np);
    write_voids(tw, voids, mt);
    const Census census = write_census(tw, voids, sn.sigma);
    const std::vector<int64_t> cls_last = write_snapshots(tw, o, sn, voids, census, mt, rows);
    if (!o.no_map) write_maps(tw, sn, voids, cls_last);
    if (o.most_cells) write_cells(tw, voids.b, o.most_cells);
    tw.close();
    say("lamina basins: -> " + o.out + " (" + fmt_g(omp_get_wtime() - t0, 3) + " s)");
}

}  // namespace

int run_basins(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("paths", po::value(&o.paths)->multitoken());
    po::positional_options_description pos;
    pos.add("paths", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("basins", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o, vm); !why.empty()) return say("lamina basins: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina basins: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
