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

// ------------------------------------------------------------------ the basins of one snapshot
struct Basins {
    int64_t n = 0;                       // cells per axis
    std::vector<int32_t> label;          // of every cell
    std::vector<int64_t> cell;           // the minimum of each basin (flat, ascending)
    std::vector<float> delta;            // the smoothed contrast there
    std::vector<int64_t> cells;          // cells of each basin
    Grid<float> field;                   // the smoothed contrast
    size_t size() const { return cell.size(); }
};

// every cell points to the lowest of its 26 neighbours when that lies lower (the lower index on a tie), else to itself;
// the pointers followed to the end give the basins
Basins find_basins(Grid<float>&& d) {
    Basins b;
    const int64_t n = b.n = d.n0;
    std::vector<int64_t> to(d.v.size());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = 0; k < n; k++) {
                int64_t best = d.idx(i, j, k);
                float low = d.v[size_t(best)];
                bool self = true;
                for (int di = -1; di <= 1; di++) {
                    const int64_t ii = i + di < 0 ? n - 1 : i + di == n ? 0 : i + di;
                    for (int dj = -1; dj <= 1; dj++) {
                        const int64_t jj = j + dj < 0 ? n - 1 : j + dj == n ? 0 : j + dj;
                        for (int dk = -1; dk <= 1; dk++) {
                            const int64_t kk = k + dk < 0 ? n - 1 : k + dk == n ? 0 : k + dk;
                            const int64_t c = d.idx(ii, jj, kk);
                            const float v = d.v[size_t(c)];
                            // on a plateau the lower index: the pointers never close a loop
                            if (v < low || (v == low && c < best)) low = v, best = c, self = false;
                        }
                    }
                }
                to[size_t(d.idx(i, j, k))] = self ? d.idx(i, j, k) : best;
            }
    for (bool moved = true; moved;) {
        moved = false;
        std::vector<int64_t> next(to.size());
#pragma omp parallel for schedule(static) reduction(|| : moved)
        for (int64_t c = 0; c < int64_t(to.size()); c++) {
            next[size_t(c)] = to[size_t(to[size_t(c)])];
            moved = moved || next[size_t(c)] != to[size_t(c)];
        }
        to.swap(next);
    }
    b.label.assign(to.size(), -1);
    for (int64_t c = 0; c < int64_t(to.size()); c++)
        if (to[size_t(c)] == c) {
            b.label[size_t(c)] = int32_t(b.cell.size());
            b.cell.push_back(c);
            b.delta.push_back(d.v[size_t(c)]);
        }
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < int64_t(to.size()); c++)
        if (to[size_t(c)] != c) b.label[size_t(c)] = b.label[size_t(to[size_t(c)])];
    b.cells.assign(b.cell.size(), 0);
    for (int32_t l : b.label) b.cells[size_t(l)]++;
    b.field = std::move(d);
    return b;
}

// ------------------------------------------------------------------ counts of (void, basin) pairs, sparse
class PairCounts {
public:
    PairCounts() : key_(1024, kEmpty), val_(1024, 0) {}
    void add(uint64_t key, int64_t n = 1) {
        size_t at = find(key);
        if (key_[at] == kEmpty) {
            if (2 * (used_ + 1) > key_.size()) {
                grow();
                at = find(key);
            }
            key_[at] = key;
            used_++;
        }
        val_[at] += n;
    }
    template <class F>
    void each(F f) const {
        for (size_t i = 0; i < key_.size(); i++)
            if (key_[i] != kEmpty) f(key_[i], val_[i]);
    }

private:
    static constexpr uint64_t kEmpty = std::numeric_limits<uint64_t>::max();
    size_t find(uint64_t key) const {
        const size_t mask = key_.size() - 1;
        size_t at = size_t((key * 0x9E3779B97F4A7C15ull) >> 20) & mask;
        while (key_[at] != kEmpty && key_[at] != key) at = (at + 1) & mask;
        return at;
    }
    void grow() {
        PairCounts big;
        big.key_.assign(2 * key_.size(), kEmpty);
        big.val_.assign(2 * key_.size(), 0);
        each([&](uint64_t k, int64_t v) {
            const size_t at = big.find(k);
            big.key_[at] = k, big.val_[at] = v;
        });
        key_.swap(big.key_);
        val_.swap(big.val_);
    }
    std::vector<uint64_t> key_;
    std::vector<int64_t> val_;
    size_t used_ = 0;
};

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
// '<name>': of the voids in each bin the shares that merged, were crushed, and either of the two; '<name>_err' their
// binomial errors (for a share next to 0 or 1, at least that of half a void)
void write_shares(TableWriter& tw, const std::string& name, const std::vector<int64_t>& cls, const std::vector<int64_t>& bin, size_t nb) {
    std::vector<double> share, err, n(nb, 0.), hit(3 * nb, 0.);
    for (size_t i = 0; i < cls.size(); i++) {
        const size_t b = size_t(bin[i]);
        n[b]++;
        for (size_t k = 0; k < 3; k++) hit[3 * b + k] += k == 2 ? cls[i] == kMerged || cls[i] == kCrushed : cls[i] == int64_t(kMerged + k);
    }
    for (size_t j = 0; j < hit.size(); j++) {
        const double m = n[j / 3], p = m > 0 ? hit[j] / m : std::nan("");
        share.push_back(p);
        err.push_back(m > 0 ? std::sqrt(std::max(p * (1. - p), p > 0 ? 0.25 / m : 0.) / m) : std::nan(""));
    }
    tw.f64(name, share, {hsize_t(nb), 3});
    tw.f64(name + "_err", err, {hsize_t(nb), 3});
}

}  // namespace

int run_basins(int argc, char** argv) {
    std::vector<std::string> paths;
    std::string out, estimator, ref_snap;
    double smooth_mpc = 0, core = 1., box_mpc = 0;
    int64_t chunk = 8'000'000;
    int threads = 0;
    po::options_description opts(
        "lamina basins <output> <output> [<output> ...] -o <table.h5> [--ref-snap SNAP] [options]\n\n"
        "What the voids of one snapshot become in the others, earlier or later (the outputs: snapshot folders or grid roots "
        "of one simulation, each beside its merged particle file combined_NNN.hdf5). Every cell of the smoothed density "
        "flows down to a minimum, so the box is cut into basins, one a void. A void is followed by the particles in its "
        "core, near the minimum: the basin holding most of them is its heir. Of the voids that share an heir, the one that "
        "gives it the most matter lives on: it GROWS or SHRINKS (its heir's comoving volume against its own), the others "
        "have MERGED into it. In a later snapshot a void is CRUSHED where its core's matter fills less comoving "
        "volume than before, or its core has come to an overdense place. The basins do not overlap, unlike the spheres of 'lamina fate'. "
        "The table also has the shares of the voids that merged or were crushed (all, by size and by the density around them) "
        "and the density of one slab at every snapshot, for the figures (plot_void_basins.py).\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("ref-snap", po::value(&ref_snap), "SNAP: the snapshot whose voids are followed (default: the first output)")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in comoving Mpc (default: 10 cells of a 512^3 grid of "
                                               "the box, the void catalogue's)")
        ("core", po::value(&core), "the core's radius in smoothing lengths (default 1)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("chunk", po::value(&chunk), "particles read at a time (default 8000000)")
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

        // the smoothed contrast's basins, on blocks of cells that keep at least 8 of them (else the grid's own cells)
        // in a smoothing length
        auto basins_of = [&](const Snap& s) {
            if (std::fabs(s.in.frame.box_mpc() / box - 1.) > 1e-5)
                throw std::runtime_error(s.in.root + ": another box than " + snaps[ref].in.root + "'s");
            int k = 1;
            while (s.in.n % (2 * k) == 0 && sigma / (s.in.frame.cell_mpc * 2 * k) >= 8.) k *= 2;
            Grid<float> g = read_density(s.in, k);
            density_contrast_inplace(g);
            Frame fr = s.in.frame;
            fr.n = g.n0, fr.cell_mpc *= k;
            smooth_catalogue_field(g, sigma / fr.cell_mpc, fr, "fourier");
            return find_basins(std::move(g));
        };
        const double t0 = omp_get_wtime();
        const Basins r = basins_of(snaps[ref]);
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
        std::vector<uint32_t> who;
        constexpr uint32_t kCore = 1u << 31, kNobody = kCore - 1;
        uint64_t id_min = std::numeric_limits<uint64_t>::max(), id_max = 0;
        std::vector<uint64_t> ids(static_cast<size_t>(chunk));
        std::vector<double> x(static_cast<size_t>(3 * chunk));
        auto frac = [](double p, double b) {
            const double u = p / b, w = u - std::floor(u);
            return w >= 1. ? 0. : w;
        };
        auto cell_at = [](const double* u, int64_t n) {
            int64_t c = 0;
            for (int d = 0; d < 3; d++) c = c * n + std::min(n - 1, int64_t(u[d] * double(n)));
            return size_t(c);
        };
        std::vector<int64_t> n_core(size_t(nv), 0), n_matter(size_t(nv), 0);
        int64_t np = 0;
        {
            const Particles p(snaps[ref].combined);
            np = p.n;
            for (int64_t lo = 0; lo < np; lo += chunk) {
                const int64_t m = std::min(chunk, np - lo);
                h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, ids.data());
                for (int64_t i = 0; i < m; i++) id_min = std::min(id_min, ids[size_t(i)]), id_max = std::max(id_max, ids[size_t(i)]);
            }
            if (id_max - id_min >= 4 * uint64_t(np) + 1'000'000)
                throw std::runtime_error(snaps[ref].combined + ": the particle IDs run from " + std::to_string(id_min) + " to " +
                                         std::to_string(id_max) + " for " + std::to_string(np) + " particles: too sparse to follow");
            who.assign(size_t(id_max - id_min + 1), kNobody);
            for (int64_t lo = 0; lo < np; lo += chunk) {
                const int64_t m = std::min(chunk, np - lo);
                h5::read_rows(p.ids, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, ids.data());
                h5::read_rows(p.pos, hsize_t(lo), hsize_t(m), H5T_NATIVE_DOUBLE, x.data());
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < m; i++) {
                    double u[3], r2 = 0;
                    for (int d = 0; d < 3; d++) u[d] = frac(x[size_t(3 * i + d)], p.box);
                    const uint32_t v = uint32_t(r.label[cell_at(u, n0)]);
                    for (int d = 0; d < 3; d++) {
                        double e = u[d] - centre[v][size_t(d)];
                        e -= std::nearbyint(e);
                        r2 += e * e;
                    }
                    who[size_t(ids[size_t(i)] - id_min)] = v | (r2 <= r_core * r_core ? kCore : 0u);
                }
            }
            for (uint32_t w : who)
                if (w != kNobody) {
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

        // how dense each void's surroundings are (Sheth & van de Weygaert 2004: a void in an overdense region is
        // squeezed out of existence, one in an underdense region merges), and the voids binned by size and by that
        std::vector<double> around(static_cast<size_t>(nv));
        {
            Grid<float> g = read_density(snaps[ref].in, int(snaps[ref].in.n / n0));
            density_contrast_inplace(g);
            Frame fr = snaps[ref].in.frame;
            fr.cell_mpc *= double(fr.n) / double(n0), fr.n = n0;
            smooth_catalogue_field(g, kSurroundings * sigma / fr.cell_mpc, fr, "fourier");
            for (size_t v = 0; v < size_t(nv); v++) around[v] = double(g.v[size_t(r.cell[v])]);
        }
        tw.f64("surroundings", around);
        tw.attr("surroundings_mpc", kSurroundings * sigma);
        std::vector<size_t> voids;             // the basins whose minimum is underdense: the rest are no voids
        for (size_t v = 0; v < size_t(nv); v++)
            if (r.delta[v] < 0.f) voids.push_back(v);
        auto of_voids = [&](const std::vector<double>& x) {
            std::vector<double> y;
            for (size_t v : voids) y.push_back(x[v]);
            return y;
        };
        const Bins by_size = voids.empty() ? Bins{} : equal_bins(of_voids(radius)), by_around = voids.empty() ? Bins{} : equal_bins(of_voids(around));
        tw.attr("n_voids", int64_t(voids.size()));
        for (const auto& [name, b] : {std::pair{"size", &by_size}, std::pair{"surroundings", &by_around}}) {
            tw.f64(std::string(name) + "_bin_edges", b->edges);
            tw.f64(std::string(name) + "_bin_median", b->median);
            tw.i64(std::string(name) + "_bin_count", b->count);
        }

        // the cores' second moments at the reference snapshot come first: every later volume is against them
        std::vector<double> det_ref(size_t(nv), 0.);
        std::vector<size_t> order{ref};
        for (size_t i = 0; i < snaps.size(); i++)
            if (i != ref) order.push_back(i);
        constexpr double kFix = 1099511627776.;   // 2^40: sums in fixed point, the same whatever the threads
        size_t last = ref;                     // the latest snapshot: its lost voids choose the slab of the maps
        for (size_t s = 0; s < snaps.size(); s++)
            if (snaps[s].a > snaps[last].a) last = s;
        std::vector<int64_t> cls_last(size_t(nv), kNone);
        for (size_t s : order) {
            const double t1 = omp_get_wtime();
            Basins other;
            if (s != ref) other = basins_of(snaps[s]);
            const Basins& b = s == ref ? r : other;
            const uint64_t nb = b.size();
            std::vector<PairCounts> cores(static_cast<size_t>(nt)), matter(static_cast<size_t>(nt));
            std::vector<std::vector<int64_t>> sums(static_cast<size_t>(nt));
            const Particles p(snaps[s].combined);
            int64_t lost = 0;
            for (int64_t lo = 0; lo < p.n; lo += chunk) {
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
                        const uint32_t w = id < id_min || id > id_max ? kNobody : who[size_t(id - id_min)];
                        if (w == kNobody) {
                            lost++;
                            continue;
                        }
                        const uint64_t v = w & ~kCore;
                        double u[3];
                        for (int d = 0; d < 3; d++) u[d] = frac(x[size_t(3 * i + d)], p.box);
                        const uint64_t l = uint64_t(b.label[cell_at(u, b.n)]);
                        matter[t].add(v * nb + l);
                        if (!(w & kCore)) continue;
                        cores[t].add(v * nb + l);
                        double e[3];
                        for (int d = 0; d < 3; d++) {
                            e[d] = u[d] - centre[v][size_t(d)];
                            e[d] -= std::nearbyint(e[d]);
                        }
                        const double q[9] = {e[0], e[1], e[2], e[0] * e[0], e[1] * e[1], e[2] * e[2], e[0] * e[1], e[0] * e[2], e[1] * e[2]};
                        for (int k = 0; k < 9; k++) sum[size_t(v) * 9 + size_t(k)] += std::llround(q[k] * kFix);
                    }
                }
            }
            if (lost > 0)
                say("lamina basins:   snapshot " + snaps[s].in.snap + ": " + std::to_string(lost) + " particles are not in snapshot " +
                    snaps[ref].in.snap);
            for (size_t t = 1; t < size_t(nt); t++) {
                cores[t].each([&](uint64_t k, int64_t c) { cores[0].add(k, c); });
                matter[t].each([&](uint64_t k, int64_t c) { matter[0].add(k, c); });
                if (sums[0].empty()) sums[0].assign(size_t(nv) * 9, 0);
                for (size_t k = 0; k < sums[t].size(); k++) sums[0][k] += sums[t][k];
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
            std::vector<int64_t> cls(size_t(nv), kNone), into(size_t(nv), -1);
            for (size_t v = 0; v < size_t(nv); v++) {
                if (heir[v] < 0) continue;     // no particle in its core
                const double c = double(n_core[v]);
                std::array<double, 9> q;
                for (size_t k = 0; k < 9; k++) q[k] = double(sums[0][v * 9 + k]) / kFix / c;
                const double det = det3({q[3] - q[0] * q[0], q[4] - q[1] * q[1], q[5] - q[2] * q[2], q[6] - q[0] * q[1],
                                         q[7] - q[0] * q[2], q[8] - q[1] * q[2]});
                if (s == ref) det_ref[v] = det;
                if (n_core[v] >= kMinCore && det_ref[v] > 0) core_volume[v] = std::sqrt(std::max(det, 0.) / det_ref[v]);
                double at[3];
                for (int d = 0; d < 3; d++) at[d] = frac(centre[v][size_t(d)] + q[size_t(d)], 1.);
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
            std::vector<double> bpos, bvol;
            for (size_t l = 0; l < nb; l++) {
                const int64_t c = b.cell[l];
                for (int64_t q : {c / (b.n * b.n), (c / b.n) % b.n, c % b.n}) bpos.push_back((double(q) + 0.5) / double(b.n) * box);
                bvol.push_back(double(b.cells[l]) * vol_b);
            }
            tw.f64(pre + "basin_pos_mpc", bpos, {hsize_t(nb), 3});
            tw.f64(pre + "basin_volume_mpc3", bvol);
            tw.f64(pre + "basin_delta", std::vector<double>(b.delta.begin(), b.delta.end()));
            // the census: only the voids that were underdense at the reference snapshot
            if (s == last) cls_last = cls;
            if (!voids.empty()) {
                std::vector<int64_t> c;
                for (size_t v : voids) c.push_back(cls[v]);
                write_shares(tw, pre + "share", c, std::vector<int64_t>(c.size(), 0), 1);
                write_shares(tw, pre + "share_by_size", c, by_size.of, by_size.size());
                write_shares(tw, pre + "share_by_surroundings", c, by_around.of, by_around.size());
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
        {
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
        tw.close();
        say("lamina basins: -> " + out + " (" + gfmt(omp_get_wtime() - t0, 3) + " s)");
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina basins: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
