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
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

#include <omp.h>

#include "basin_cells.h"
#include "cli.h"
#include "grid_input.h"
#include "h5util.h"
#include "npstats.h"
#include "region_map.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "voids.h"
#include "watershed.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string gfmt(double v, int digits = 4) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

const std::vector<std::string> kClasses{"grows", "shrinks", "merged", "crushed", "none"};
enum : int8_t { kGrows = 0, kShrinks = 1, kMerged = 2, kCrushed = 3, kNone = 4 };
constexpr int64_t kMinCore = 10;   // fewer particles in a core: no volume from their second moments
constexpr double kSurroundings = 3.;   // a void's surroundings: the contrast smoothed over this many of its smoothing lengths

// ------------------------------------------------------------------ one snapshot
struct Snap {
    OutputInput in;
    std::string combined;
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
    const h5::Id f = h5::open_file(combined);
    if (const auto s = h5::swift_header_value(f, "Time")) return *s;
    const h5::Id hdr = h5::open_group(f, "Header");
    if (h5::has_attr(hdr, "Time")) return h5::attr_doubles(hdr, "Time").at(0);
    return 1. / (1. + z);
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

}  // namespace

int run_basins(int argc, char** argv) {
    std::vector<std::string> paths;
    std::string out, estimator, ref_snap;
    double smooth_mpc = 0, core = 1., box_mpc = 0;
    int64_t chunk = 8'000'000, most_cells = 0;
    bool copies = false, no_map = false;
    int threads = 0;
    po::options_description opts(
        "lamina basins <output> <output> [<output> ...] -o <table.h5> [--ref-snap SNAP] [options]\n\n"
        "What the voids of one snapshot become in the others: each grows, shrinks, merges into another or collapses, followed "
        "by the particles in its core. The voids are the density's basins, which do not overlap (unlike 'lamina fate''s "
        "spheres). Each output lies beside its combined_NNN.hdf5.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("ref-snap", po::value(&ref_snap), "SNAP: the snapshot whose voids are followed (default: the first output)")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in Mpc (default: the void catalogue's)")
        ("core", po::value(&core), "the core's radius in smoothing lengths (default 1)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("cells", po::value(&most_cells), "also the voids' basins and the smoothed contrast, on a grid of at most this many cells a side")
        ("chunk", po::value(&chunk), "particles read at a time (default 8000000)")
        ("copies", po::bool_switch(&copies), "read the densities off their coarse copies where those are enough (the numbers change by their rounding)")
        ("no-map", po::bool_switch(&no_map), "leave out the slabs for the maps (a table for Explore)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("paths", po::value(&paths)->multitoken());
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
    if (out.empty() || paths.size() < 2)
        return say("lamina basins: give two or more outputs and -o <table.h5> ('lamina basins --help')"), 2;
    if (vm.count("cells") && most_cells < 8) return say("lamina basins: --cells must be 8 or more"), 2;
    if (chunk < 1) return say("lamina basins: --chunk must be positive"), 2;
    if (!(core > 0)) return say("lamina basins: --core must be positive"), 2;
    if (vm.count("smooth-mpc") && !(smooth_mpc > 0)) return say("lamina basins: --smooth-mpc must be positive"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    const int nt = omp_get_max_threads();
    h5::quiet();
    try {
        InputOverrides ov;
        ov.estimator = estimator;
        if (box_mpc > 0) ov.box_mpc = box_mpc;
        std::vector<Snap> snaps;
        for (const std::string& p : paths) {
            Snap s;
            s.in = find_output(p, ov);
            if (s.in.kind != "grids" || s.in.dim != 3 || !s.in.frame.periodic)
                throw std::runtime_error(s.in.root + ": the basins need a periodic 3D box of grids");
            const fs::path dir = fs::path(s.in.root).parent_path();
            const std::string name = dir.filename().generic_string();
            if (s.in.snap.empty() && name.rfind("snapdir_", 0) == 0) s.in.snap = name.substr(8);
            s.combined = (dir / ("combined_" + s.in.snap + ".hdf5")).generic_string();
            if (!fs::is_regular_file(s.combined))
                throw std::runtime_error(s.in.root + ": no merged particle file " + s.combined + " ('lamina merge' makes it)");
            s.a = scale_factor(s.combined, s.in.redshift);
            snaps.push_back(std::move(s));
        }
        size_t ref = ref_snap.empty() ? 0 : snaps.size();
        for (size_t i = 0; i < snaps.size() && !ref_snap.empty(); i++)
            if (snaps[i].in.snap == ref_snap) ref = i;
        if (ref == snaps.size()) throw std::runtime_error("--ref-snap " + ref_snap + " is none of the outputs");
        const double box = snaps[ref].in.frame.box_mpc();
        const double sigma = smooth_mpc > 0 ? smooth_mpc : 10. * box / 512.;
        const std::array<double, 3> corner = snaps[ref].in.frame.lo_mpc;
        const auto frac = [](double u) {
            const double w = u - std::floor(u);
            return w >= 1. ? 0. : w;
        };
        // a particle's place in fractions of its box, from the grids' corner (not at 0 where a run was given '--box')
        const auto place = [&](const double* x, double wide, double u[3]) {
            for (size_t d = 0; d < 3; d++) u[d] = frac(x[d] / wide - corner[d] / box);
        };

        // the smoothed contrast's basins, on blocks of cells that keep at least 8 of them (else the grid's own cells)
        // in a smoothing length. around: also the contrast smoothed over kSurroundings of those lengths, at the minima.
        // r08: the radius (Mpc) about each minimum out to which the matter inside, not smoothed, is under a fifth of the
        // mean density, as the void catalogue's (NaN: never so empty)
        auto basins_of = [&](const Snap& s, std::vector<double>& r08, std::vector<double>* around = nullptr) {
            bool same = std::fabs(s.in.frame.box_mpc() / box - 1.) <= 1e-5;
            for (size_t d = 0; d < 3; d++) same = same && std::fabs(s.in.frame.lo_mpc[d] - corner[d]) <= 1e-5 * box;
            if (!same)
                throw std::runtime_error(s.in.root + ": another box than " + snaps[ref].in.root + "'s");
            int k = 1;
            while (s.in.n % (2 * k) == 0 && sigma / (s.in.frame.cell_mpc * 2 * k) >= 8.) k *= 2;
            Grid<float> g = read_density(s.in, k, copies);
            density_contrast_inplace(g);
            Frame fr = s.in.frame;
            fr.n = g.n0, fr.cell_mpc *= k;
            Grid<float> wide, raw = g;
            gaussian_filter_fourier(g, sigma / fr.cell_mpc, kSurroundings * sigma / fr.cell_mpc, around ? &wide : nullptr);
            Basins b = find_basins(std::move(g));
            if (around)
                for (int64_t c : b.cell) around->push_back(double(wide.v[size_t(c)]));
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < raw.v.size(); i++) raw.v[i] += 1.f;
            std::vector<Cell> at;
            for (int64_t c : b.cell) at.push_back({c / (b.n * b.n), (c / b.n) % b.n, c % b.n});
            VoidSettings about;        // (the catalogue's 256 directions a shell are 3% off for one void in three, 8% for a few)
            about.raw_dirs = 4096;
            r08 = raw_radii(raw, at, fr, about).r_cells;
            for (double& x : r08) x *= fr.cell_mpc;
            return b;
        };
        const double t0 = omp_get_wtime();
        std::vector<double> around, r08_ref;   // how dense each void's surroundings are
        const Basins r = basins_of(snaps[ref], r08_ref, &around);
        const int64_t nv = int64_t(r.size()), n0 = r.n;
        std::vector<std::array<double, 3>> centre(static_cast<size_t>(nv));
        for (int64_t v = 0; v < nv; v++) {
            const int64_t c = r.cell[size_t(v)];
            centre[size_t(v)] = {(double(c / (n0 * n0)) + 0.5) / double(n0), (double((c / n0) % n0) + 0.5) / double(n0),
                                 (double(c % n0) + 0.5) / double(n0)};
        }
        const double r_core = core * sigma / box;
        say("lamina basins: snapshot " + snaps[ref].in.snap + " (a = " + gfmt(snaps[ref].a) + "): " + std::to_string(nv) +
            " basins at " + gfmt(sigma) + " Mpc smoothing on " + std::to_string(n0) + "^3 cells");

        // the basin of every particle at the reference snapshot, by ID, and whether it is in the core
        std::vector<uint32_t> who;             // of ID id0 + i
        constexpr uint32_t kCore = 1u << 31, kNobody = kCore - 1;
        uint64_t id_min = std::numeric_limits<uint64_t>::max(), id_max = 0;
        std::vector<uint64_t> ids(static_cast<size_t>(chunk));
        std::vector<double> x(static_cast<size_t>(3 * chunk));
        auto cell_at = [](const double* u, int64_t n) {
            int64_t c = 0;
            for (int d = 0; d < 3; d++) c = c * n + std::min(n - 1, int64_t(u[d] * double(n)));
            return size_t(c);
        };
        // the first and second moments of a core about its void's minimum, box units: sums in fixed point, the same whatever
        // the threads and the order
        constexpr double kFix = 1099511627776.;   // 2^40
        auto add_moments = [](const double* u, const std::array<double, 3>& about, int64_t* sum) {
            double e[3];
            for (int d = 0; d < 3; d++) {
                e[d] = u[d] - about[size_t(d)];
                e[d] -= std::nearbyint(e[d]);
            }
            const double q[9] = {e[0], e[1], e[2], e[0] * e[0], e[1] * e[1], e[2] * e[2], e[0] * e[1], e[0] * e[2], e[1] * e[2]};
            for (int k = 0; k < 9; k++) sum[k] += std::llround(q[k] * kFix);
        };
        auto total = [&](std::vector<std::vector<int64_t>>& sums) {
            std::vector<int64_t> all(size_t(nv) * 9, 0);
            for (const std::vector<int64_t>& sum : sums)
                for (size_t k = 0; k < sum.size(); k++) all[k] += sum[k];
            sums.clear();
            return all;
        };
        std::vector<int64_t> n_core(size_t(nv), 0), n_matter(size_t(nv), 0), ref_sums;
        uint64_t id0 = 0;
        int64_t np = 0, n_ids = 0;
        {
            const Particles p(snaps[ref].combined);
            np = p.n;
            // false: an ID the table 'who' has no place for
            auto follow = [&] {
                std::vector<std::vector<int64_t>> sums(static_cast<size_t>(nt));
                id_min = std::numeric_limits<uint64_t>::max(), id_max = 0;
                for (int64_t lo = 0; lo < np; lo += chunk) {
                    const int64_t m = std::min(chunk, np - lo);
                    h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, ids.data());
                    uint64_t least = id_min, most = id_max;
#pragma omp parallel for schedule(static) reduction(min : least) reduction(max : most)
                    for (int64_t i = 0; i < m; i++) least = std::min(least, ids[size_t(i)]), most = std::max(most, ids[size_t(i)]);
                    id_min = least, id_max = most;
                    if (id_min < id0 || id_max - id0 >= who.size()) return false;
                    h5::read_rows(p.pos, hsize_t(lo), hsize_t(m), H5T_NATIVE_DOUBLE, x.data());
#pragma omp parallel
                    {
                        std::vector<int64_t>& sum = sums[size_t(omp_get_thread_num())];
                        if (sum.empty()) sum.assign(size_t(nv) * 9, 0);
#pragma omp for schedule(static)
                        for (int64_t i = 0; i < m; i++) {
                            double u[3], r2 = 0;
                            place(&x[size_t(3 * i)], p.box, u);
                            const uint32_t v = uint32_t(r.label[cell_at(u, n0)]);
                            for (int d = 0; d < 3; d++) {
                                double e = u[d] - centre[v][size_t(d)];
                                e -= std::nearbyint(e);
                                r2 += e * e;
                            }
                            const bool in_core = r2 <= r_core * r_core;
                            who[size_t(ids[size_t(i)] - id0)] = v | (in_core ? kCore : 0u);
                            if (in_core) add_moments(u, centre[v], &sum[size_t(v) * 9]);
                        }
                    }
                }
                ref_sums = total(sums);
                return true;
            };
            // most snapshots' IDs run from 1 to the number of particles, and one pass over the file will do; where they
            // do not, a pass over the IDs alone gives their range first
            who.assign(size_t(np) + 1, kNobody);
            if (!follow()) {
                id_min = std::numeric_limits<uint64_t>::max(), id_max = 0;
                for (int64_t lo = 0; lo < np; lo += chunk) {
                    const int64_t m = std::min(chunk, np - lo);
                    h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, ids.data());
                    for (int64_t i = 0; i < m; i++) id_min = std::min(id_min, ids[size_t(i)]), id_max = std::max(id_max, ids[size_t(i)]);
                }
                if (id_max - id_min >= 4 * uint64_t(np) + 1'000'000)
                    throw std::runtime_error(snaps[ref].combined + ": the particle IDs run from " + std::to_string(id_min) + " to " +
                                             std::to_string(id_max) + " for " + std::to_string(np) + " particles: too sparse to follow");
                id0 = id_min;
                who = std::vector<uint32_t>();
                who.assign(size_t(id_max - id_min + 1), kNobody);
                if (!follow()) throw std::runtime_error(snaps[ref].combined + ": the particle IDs changed while they were read");
            }
            for (uint32_t w : who)
                if (w != kNobody) {
                    n_ids++;
                    n_matter[w & ~kCore]++;
                    if (w & kCore) n_core[w & ~kCore]++;
                }
        }

        TableWriter tw(out);
        tw.attr("format", "lamina-void-basins-1");
        tw.attr_strings("classes", kClasses);
        tw.attr("sim", snaps[ref].in.sim);
        tw.attr("ref_snap", snaps[ref].in.snap);
        tw.attr("ref", int64_t(ref));
        tw.attr("box_mpc", box);
        tw.attr("sigma_mpc", sigma);
        tw.attr("core", core);
        tw.attr("n_particles", np);
        std::vector<std::string> labels;
        std::vector<double> as, zs;
        std::vector<int64_t> n_basins, counts;
        for (const Snap& s : snaps) labels.push_back(s.in.snap), as.push_back(s.a), zs.push_back(1. / s.a - 1.);
        tw.strings("snaps", labels);
        tw.f64("a", as);
        tw.f64("redshift", zs);
        const double cell_vol = std::pow(box / double(n0), 3.);
        const theory::Cosmo cosmo = theory::snapshot_cosmology(snaps[ref].combined);
        std::vector<double> ages, volume, pos_mpc, radius;
        for (double a : as) ages.push_back(theory::age_gyr(a, cosmo));
        tw.f64("age_gyr", ages);
        for (int64_t v = 0; v < nv; v++) {
            volume.push_back(double(r.cells[size_t(v)]) * cell_vol);
            radius.push_back(std::cbrt(3. * volume.back() / (4. * std::numbers::pi)));
            for (double c : centre[size_t(v)]) pos_mpc.push_back(c * box);
        }
        tw.f64("volume_mpc3", volume);
        tw.f64("radius_mpc", radius);          // of the sphere of the same volume
        tw.f64("pos_mpc", pos_mpc, {hsize_t(nv), 3});
        tw.f64("delta", std::vector<double>(r.delta.begin(), r.delta.end()));
        tw.i64("n_core", n_core);
        tw.i64("n_particles_in", n_matter);

        // the voids' surroundings (Sheth & van de Weygaert 2004: a void in an overdense region is squeezed out of
        // existence, one in an underdense region merges), and the voids binned by size and by that
        tw.f64("surroundings", around);
        // the void's way out: its lowest pass to a deeper void (watershed.h), and how much denser than the centre that is, as a
        // share of the centre's density
        std::vector<double> wall, wall_height;
        {
            const BasinTree t = join_basins(r);
            double highest = 0.;
            for (size_t v = 0; v < size_t(nv); v++) {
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
        }
        tw.attr("surroundings_mpc", kSurroundings * sigma);
        std::vector<size_t> voids;             // the basins whose minimum is underdense: the rest are no voids
        for (size_t v = 0; v < size_t(nv); v++)
            if (r.delta[v] < 0.f) voids.push_back(v);
        auto of_voids = [&](const std::vector<double>& x) {
            std::vector<double> y;
            for (size_t v : voids) y.push_back(x[v]);
            return y;
        };
        auto binned = [&](const std::vector<double>& x) { return voids.empty() ? Bins{} : equal_bins(of_voids(x)); };
        const Bins by_size = binned(radius), by_around = binned(around), by_wall = binned(wall_height);
        tw.attr("n_voids", int64_t(voids.size()));
        for (const auto& [name, b] : {std::pair{"size", &by_size}, std::pair{"surroundings", &by_around}, std::pair{"wall", &by_wall}}) {
            tw.f64(std::string(name) + "_bin_edges", b->edges);
            tw.f64(std::string(name) + "_bin_median", b->median);
            tw.i64(std::string(name) + "_bin_count", b->count);
        }

        // the cores' second moments at the reference snapshot come first: every later volume is against them
        std::vector<double> det_ref(size_t(nv), 0.);
        std::vector<size_t> order{ref};
        for (size_t i = 0; i < snaps.size(); i++)
            if (i != ref) order.push_back(i);
        size_t last = ref;                     // the latest snapshot: its lost voids choose the slab of the maps
        for (size_t s = 0; s < snaps.size(); s++)
            if (snaps[s].a > snaps[last].a) last = s;
        std::vector<int64_t> cls_last(size_t(nv), kNone);
        for (size_t s : order) {
            const double t1 = omp_get_wtime();
            Basins other;
            std::vector<double> r08;
            if (s != ref) other = basins_of(snaps[s], r08);
            const Basins& b = s == ref ? r : other;
            const uint64_t nb = b.size();
            std::vector<PairCounts> cores(static_cast<size_t>(nt)), matter(static_cast<size_t>(nt));
            std::vector<std::vector<int64_t>> sums(static_cast<size_t>(nt));
            const Particles p(snaps[s].combined);
            // the reference snapshot's own matter is all in its own basins, and its moments are known, when every particle
            // has an ID of its own; where two share one, that one is followed twice as in any other snapshot
            const bool known = s == ref && n_ids == np;
            if (known)
                for (uint64_t v = 0; v < uint64_t(nv); v++) {
                    if (n_matter[v] > 0) matter[0].add(v * nb + v, n_matter[v]);
                    if (n_core[v] > 0) cores[0].add(v * nb + v, n_core[v]);
                }
            int64_t lost = 0;
            for (int64_t lo = 0; lo < p.n && !known; lo += chunk) {
                const int64_t m = std::min(chunk, p.n - lo);
                h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, ids.data());
                h5::read_rows(p.pos, hsize_t(lo), hsize_t(m), H5T_NATIVE_DOUBLE, x.data());
#pragma omp parallel reduction(+ : lost)
                {
                    const size_t t = size_t(omp_get_thread_num());
                    std::vector<int64_t>& sum = sums[t];
                    if (sum.empty()) sum.assign(size_t(nv) * 9, 0);
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < m; i++) {
                        const uint64_t id = ids[size_t(i)];
                        const uint32_t w = id < id_min || id > id_max ? kNobody : who[size_t(id - id0)];
                        if (w == kNobody) {
                            lost++;
                            continue;
                        }
                        const uint64_t v = w & ~kCore;
                        double u[3];
                        place(&x[size_t(3 * i)], p.box, u);
                        const uint64_t l = uint64_t(b.label[cell_at(u, b.n)]);
                        matter[t].add(v * nb + l, 1);
                        if (!(w & kCore)) continue;
                        cores[t].add(v * nb + l, 1);
                        add_moments(u, centre[v], &sum[size_t(v) * 9]);
                    }
                }
            }
            if (lost > 0)
                say("lamina basins:   snapshot " + snaps[s].in.snap + ": " + std::to_string(lost) + " particles are not in snapshot " +
                    snaps[ref].in.snap);
            const std::vector<int64_t> moments = known ? std::move(ref_sums) : total(sums);
            for (size_t t = 1; t < size_t(nt); t++) {
                cores[t].each([&](uint64_t k, int64_t c) { cores[0].add(k, c); });
                matter[t].each([&](uint64_t k, int64_t c) { matter[0].add(k, c); });
                cores[t] = PairCounts(), matter[t] = PairCounts();
            }
            // the heir: the basin with most of the core (the lower one on a tie)
            std::vector<int64_t> heir(size_t(nv), -1), held(size_t(nv), 0), given(size_t(nv), 0);
            cores[0].each([&](uint64_t k, int64_t c) {
                const size_t v = size_t(k / nb);
                const int64_t l = int64_t(k % nb);
                if (c > held[v] || (c == held[v] && l < heir[v])) held[v] = c, heir[v] = l;
            });
            matter[0].each([&](uint64_t k, int64_t c) {
                const size_t v = size_t(k / nb);
                if (heir[v] == int64_t(k % nb)) given[v] = c;
            });
            std::vector<int64_t> main(size_t(nb), -1);   // the void that lives on in each basin
            for (int64_t v = 0; v < nv; v++) {
                if (heir[size_t(v)] < 0) continue;
                int64_t& w = main[size_t(heir[size_t(v)])];
                if (w < 0 || given[size_t(v)] > given[size_t(w)]) w = v;
            }
            const double vol_b = std::pow(box / double(b.n), 3.);
            const bool later = snaps[s].a > snaps[ref].a;
            std::vector<double> ratio(size_t(nv), std::nan("")), core_volume(ratio), there(ratio), shift(ratio), share(ratio), kept(ratio);
            std::vector<double> core_pos(3 * size_t(nv), std::nan(""));
            std::vector<int64_t> cls(size_t(nv), kNone), into(size_t(nv), -1);
            for (size_t v = 0; v < size_t(nv); v++) {
                if (heir[v] < 0) continue;     // no particle in its core
                const double c = double(n_core[v]);
                std::array<double, 9> q;
                for (size_t k = 0; k < 9; k++) q[k] = double(moments[v * 9 + k]) / kFix / c;
                const double det = det3({q[3] - q[0] * q[0], q[4] - q[1] * q[1], q[5] - q[2] * q[2], q[6] - q[0] * q[1],
                                         q[7] - q[0] * q[2], q[8] - q[1] * q[2]});
                if (s == ref) det_ref[v] = det;
                if (n_core[v] >= kMinCore && det_ref[v] > 0) core_volume[v] = std::sqrt(std::max(det, 0.) / det_ref[v]);
                double at[3];
                for (int d = 0; d < 3; d++) core_pos[3 * v + size_t(d)] = box * (at[d] = frac(centre[v][size_t(d)] + q[size_t(d)]));
                there[v] = double(b.field.v[cell_at(at, b.n)]);
                shift[v] = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) * box;
                share[v] = double(held[v]) / c;
                kept[v] = double(given[v]) / double(n_matter[v]);
                into[v] = main[size_t(heir[v])];
                ratio[v] = double(b.cells[size_t(heir[v])]) * vol_b / volume[v];
                const bool lives = into[v] == int64_t(v);
                cls[v] = later && (core_volume[v] < 1. || there[v] >= 0.) ? kCrushed : !lives ? kMerged : ratio[v] >= 1. ? kGrows : kShrinks;
                if (s == ref) cls[v] = r.delta[v] >= 0.f ? kCrushed : kGrows;
            }
            const std::string pre = "snap" + std::to_string(s) + "_";
            tw.i64(pre + "cls", cls);
            tw.i64(pre + "heir", heir);
            tw.i64(pre + "lives_in", into);        // the reference void that lives on in the heir (itself: it lives on)
            tw.f64(pre + "volume_ratio", ratio);   // the heir's comoving volume over the void's own
            tw.f64(pre + "core_volume", core_volume);   // NaN: fewer than kMinCore particles
            tw.f64(pre + "core_share", share);     // of the core, in the heir
            tw.f64(pre + "matter_share", kept);    // of the void's matter, in the heir
            tw.f64(pre + "core_delta", there);
            tw.f64(pre + "core_shift_mpc", shift);
            tw.f64(pre + "core_pos_mpc", core_pos, {hsize_t(nv), 3});   // its mean place, wrapped into the box
            std::vector<double> bpos, bvol;
            for (size_t l = 0; l < nb; l++) {
                const int64_t c = b.cell[l];
                for (int64_t q : {c / (b.n * b.n), (c / b.n) % b.n, c % b.n}) bpos.push_back((double(q) + 0.5) / double(b.n) * box);
                bvol.push_back(double(b.cells[l]) * vol_b);
            }
            tw.f64(pre + "basin_pos_mpc", bpos, {hsize_t(nb), 3});
            tw.f64(pre + "basin_volume_mpc3", bvol);
            tw.f64(pre + "basin_delta", std::vector<double>(b.delta.begin(), b.delta.end()));
            tw.f64(pre + "basin_r08_mpc", s == ref ? r08_ref : r08);
            // the census: only the voids that were underdense at the reference snapshot
            if (s == last) cls_last = cls;
            if (!voids.empty()) {
                std::vector<int64_t> c;
                for (size_t v : voids) c.push_back(cls[v]);
                write_shares(tw, pre + "share", c, std::vector<int64_t>(c.size(), 0), 1, s == ref);
                write_shares(tw, pre + "share_by_size", c, by_size.of, by_size.size(), s == ref);
                write_shares(tw, pre + "share_by_surroundings", c, by_around.of, by_around.size(), s == ref);
                write_shares(tw, pre + "share_by_wall", c, by_wall.of, by_wall.size(), s == ref);
            }
            std::vector<int64_t> cc(kClasses.size(), 0);
            std::vector<double> cv;
            for (size_t v = 0; v < size_t(nv); v++)
                if (r.delta[v] < 0.f) {
                    cc[size_t(cls[v])]++;
                    if (std::isfinite(core_volume[v])) cv.push_back(core_volume[v]);
                }
            tw.i64(pre + "class_counts", cc);
            tw.attr(pre + "core_volume_median", cv.empty() ? std::nan("") : np_median(cv));
            std::string line;
            for (size_t c = 0; c < kClasses.size(); c++)
                if (c < 4 || cc[c]) line += "  " + kClasses[c] + " " + std::to_string(cc[c]);
            if (s != ref)
                say("lamina basins: " + snaps[ref].in.snap + " -> " + snaps[s].in.snap + " (a = " + gfmt(snaps[s].a) + "): " +
                    std::to_string(std::accumulate(cc.begin(), cc.end(), int64_t(0))) + " voids:" + line + ";  core volume x " +
                    gfmt(cv.empty() ? std::nan("") : np_median(cv)) + "  (" + gfmt(omp_get_wtime() - t1, 3) + " s)");
        }
        // the same slab across the first axis at every snapshot, two smoothing lengths deep, where most of the voids that
        // are gone at the last one had their minimum; and the basins in its middle plane at the reference snapshot
        if (!no_map) {
            const double depth = std::min(2. * sigma, box);
            double at = 0.5 * depth;
            int64_t most = -1;
            for (double x0 = 0.5 * depth; x0 < box; x0 += 0.5 * depth) {
                int64_t k = 0;
                for (size_t v : voids) {
                    const double d = pos_mpc[3 * v] - x0;
                    k += std::fabs(d - box * std::nearbyint(d / box)) < 0.5 * depth && (last == ref || cls_last[v] == kMerged || cls_last[v] == kCrushed);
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
        if (most_cells) write_cells(tw, r, most_cells);
        tw.close();
        say("lamina basins: -> " + out + " (" + gfmt(omp_get_wtime() - t0, 3) + " s)");
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina basins: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
