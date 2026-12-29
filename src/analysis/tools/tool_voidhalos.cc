// lamina void-halos: the halos in and around the voids of one output. Around each distinct well-resolved void of the
// catalogue: the number of halos in spherical shells of r / R per halo-mass bin against the box's mean number (the
// halo number profile), the mean matter density in the same shells from the density grid, and from the two the halo
// bias around voids, per shell and as one linear fit delta_h = b delta_m (Pollina et al. 2017); stacked per void-size
// bin with 16/84% bootstrap bands over the voids. Besides: a census per void (halos within a few R, the most massive
// one, the nearest halo above given masses) with the same counts in random spheres of the same radii, the halo mass
// function inside the voids against the whole box, and each halo's nearest void in units of its radius, which the
// later halo analyses reuse. The halos come from the group catalogue or, where a snapshot has none, from the merger
// trees; a threshold in particles keeps them resolved. One HDF5 table (-o); plot_void_halos.py draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../halos/halo_env.h"
#include "../halos/halocat.h"
#include "../base/npstats.h"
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

constexpr double kPi = 3.14159265358979323846;

// The stacked profiles of one set of voids (repeats allowed, as a bootstrap draws them).
struct StackValues {
    std::vector<double> halo;     // (NM, nx): sum of counts / sum of the box-mean expectation
    std::vector<double> matter;   // (nx): sum of cell densities / cells
    std::vector<double> bias;     // (NM, nx): delta_h / delta_m where |delta_m| >= bias_min_delta
    std::vector<double> fit;      // (NM): sum delta_h delta_m / sum delta_m^2 over the shells up to fit_x
};

struct Shells {
    size_t nx = 0, nm = 0;                       // nm = mass bins + 1 (all)
    std::vector<int64_t> counts;                 // (nv, nx, nm)
    std::vector<double> expected;                // (nv, nx, nm)
    std::vector<double> msum;                    // (nv, nx)
    std::vector<int64_t> mcells;                 // (nv, nx)
    std::vector<double> x_edges, x_mid;
    double bias_min_delta = 0.1, fit_x = 3.0;
};

StackValues stack_of(const Shells& s, const std::vector<size_t>& voids) {
    const size_t nx = s.nx, nm = s.nm;
    std::vector<double> num(nm * nx, 0.0), den(nm * nx, 0.0), ms(nx, 0.0);
    std::vector<int64_t> mc(nx, 0);
    for (size_t v : voids)
        for (size_t j = 0; j < nx; j++) {
            ms[j] += s.msum[v * nx + j];
            mc[j] += s.mcells[v * nx + j];
            for (size_t m = 0; m < nm; m++) {
                num[m * nx + j] += double(s.counts[(v * nx + j) * nm + m]);
                den[m * nx + j] += s.expected[(v * nx + j) * nm + m];
            }
        }
    StackValues o;
    o.halo.assign(nm * nx, NAN);
    o.matter.assign(nx, NAN);
    o.bias.assign(nm * nx, NAN);
    o.fit.assign(nm, NAN);
    for (size_t j = 0; j < nx; j++)
        if (mc[j] > 0) o.matter[j] = ms[j] / double(mc[j]);
    for (size_t m = 0; m < nm; m++) {
        double sxy = 0, sxx = 0;
        for (size_t j = 0; j < nx; j++) {
            if (den[m * nx + j] > 0) o.halo[m * nx + j] = num[m * nx + j] / den[m * nx + j];
            const double dh = o.halo[m * nx + j] - 1.0, dm = o.matter[j] - 1.0;
            if (!std::isfinite(dh) || !std::isfinite(dm)) continue;
            if (std::fabs(dm) >= s.bias_min_delta) o.bias[m * nx + j] = dh / dm;
            if (s.x_mid[j] <= s.fit_x) {
                sxy += dh * dm;
                sxx += dm * dm;
            }
        }
        if (sxx > 0) o.fit[m] = sxy / sxx;
    }
    return o;
}

// what a person asks for
struct Options {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing", hmf_radius = "crossing";
    double box_mpc = 0, x_max = 3.0, hmf_x = 0.5, fit_x = 0, bias_min_delta = 0.1;
    int x_bins = 30, n_boot = 200, min_count = 5, threads = 0, randoms = 10, hmf_per_dex = 5;
    int64_t min_particles = 100;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> edges, mass_edges, census{0.5, 1.0, 2.0}, massive{1e13, 1e14};
    HaloRequest hr;
    CatalogueOptions cat;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina void-halos <output> -o <table.h5> [options]\n\n"
        "Halos in and around the voids: their number and bias in shells around the voids, stacked per void size, a census of "
        "each void beside random spheres, the mass function inside voids, and each halo's nearest void. <output> is a grid "
        "set's root ('<folder>/<prefix>'), its density file or a snapshot folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", with_default(o.out), "the table to write (HDF5)")
        ("halo-source", choice_of(o.hr.source, {"auto", "catalogue", "trees"}),
         "auto (default), catalogue (the group catalogue) or trees (the merger trees)")
        ("halos", choice_of(o.hr.kind, {"groups", "centrals", "subhalos"}),
         "groups (default: FoF groups), centrals (each group's central subhalo) or subhalos (all)")
        ("mass", choice_of(o.hr.mass, {"m200c", "m200m", "fof", "subhalo"}),
         "m200c (default for groups), m200m, fof or subhalo (default for centrals and subhalos)")
        ("min-particles", with_default(o.min_particles), "the least particles a halo has (default 100)")
        ("mass-edges", with_default(o.mass_edges), "lower edges of the mass bins in Msun, the last open (default: 1, 10, 100 x "
                                                   "--min-particles)")
        ("trees-dir", with_default(o.hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("x-max", with_default(o.x_max), "the outermost shell radius in units of R (default 3)")
        ("x-bins", with_default(o.x_bins), "shells between 0 and --x-max (default 30)")
        ("census", with_default(o.census), "radii in R of the per-void census (default 0.5 1 2)")
        ("randoms", with_default(o.randoms), "random spheres per void for the census (default 10; 0: none)")
        ("massive", with_default(o.massive), "halo masses in Msun whose nearest halo each void records (default 1e13 1e14)")
        ("hmf-x", with_default(o.hmf_x), "the mass function counts halos within this many --hmf-radius (default 0.5)")
        ("hmf-radius", choice_of(o.hmf_radius, {"delta08", "crossing", "ridge", "r_eff"}),
         "crossing (default: R_v), delta08 (where the mean density inside is 0.2), ridge or r_eff")
        ("hmf-per-dex", with_default(o.hmf_per_dex), "mass-function bins per decade (default 5)")
        ("fit-x", with_default(o.fit_x), "the linear bias fit takes the shells up to this many R (default: --x-max)")
        ("bias-min-delta", with_default(o.bias_min_delta), "the per-shell bias where |delta_m| is at least this (default 0.1)")
        ("sample", choice_of(o.sample, {"resolved", "deep"}), "resolved (default) or deep (also below the deep-void threshold)")
        ("radius", choice_of(o.radius, {"r_v", "r_eff"}), "the shells' and bins' radius: r_v (default) or r_eff")
        ("definition", choice_of(o.definition, {"crossing", "delta08", "ridge"}),
         "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "every void of the sample, not only the distinct ones")
        ("edges", with_default(o.edges), "void-size bin edges in Mpc (default: a few smoothing lengths)")
        ("n-boot", with_default(o.n_boot), "bootstrap resamples over the voids (default 200)")
        ("seed", with_default(o.seed), "the random seed of the bootstrap and the random spheres (default 0)")
        ("min-count", with_default(o.min_count), "voids a size bin needs to be stacked (default 5)")
        ("threads", with_default(o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina void-halos --help')";
    if (const std::string p = halo_request_problem(o.hr); !p.empty()) return p;
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (!(o.x_max > 0) || o.x_bins < 1) return "--x-max must be positive and --x-bins at least 1";
    if (!increasing(o.census, 1) || !(o.census[0] > 0)) return "--census takes increasing positive radii";
    if (!(o.hmf_x > 0) || o.hmf_per_dex < 1) return "--hmf-x must be positive and --hmf-per-dex at least 1";
    if (o.min_particles < 1 || o.randoms < 0 || o.n_boot < 1 || o.min_count < 1)
        return "--min-particles, --n-boot and --min-count must be at least 1, --randoms at least 0";
    if (!o.mass_edges.empty() && (!increasing(o.mass_edges, 1) || !(o.mass_edges[0] > 0)))
        return "--mass-edges takes increasing positive masses in Msun";
    for (double m : o.massive)
        if (!(m > 0)) return "--massive takes positive masses in Msun";
    if (!o.edges.empty() && !increasing(o.edges, 2)) return "--edges must be at least two increasing numbers";
    return "";
}

// the halos with enough particles, by mass bin
struct Halos {
    HaloSet hs;
    std::vector<size_t> kept;                    // rows of hs
    std::vector<double> mass_edges;
    std::vector<int64_t> bin;                    // of each row of hs; -1: not kept, or below the first
    std::vector<int64_t> n_box;                  // kept halos per bin, all of them last
    std::vector<double> nbar;                    // the same per Mpc^3
    size_t rows() const { return n_box.size(); }
};

Halos read_halos_of(const Options& o, const SnapshotOf& so, double box) {
    Halos h;
    h.hs = halos_at(so, o.hr, box);
    const HaloSet& hs = h.hs;
    h.mass_edges = mass_edges_of(hs, o.mass_edges, o.min_particles);
    const size_t nmb = h.mass_edges.size();
    h.bin.assign(hs.size(), -1);
    h.n_box.assign(nmb + 1, 0);
    for (size_t i = 0; i < hs.size(); i++) {
        if (hs.n_particles[i] < o.min_particles) continue;
        h.kept.push_back(i);
        h.bin[i] = open_bin(h.mass_edges, hs.mass_msun[i]);
        if (h.bin[i] >= 0) h.n_box[size_t(h.bin[i])]++;
        h.n_box[nmb]++;
    }
    for (int64_t n : h.n_box) h.nbar.push_back(double(n) / (box * box * box));
    say("lamina void-halos: snapshot " + so.snap_s + ": " + std::to_string(h.kept.size()) + " of " + std::to_string(hs.size()) + " " +
        hs.kind + " (" + hs.source + ") with at least " + std::to_string(o.min_particles) + " particles (" +
        fmt_g(double(o.min_particles) * hs.particle_mass_msun, 3) + " Msun)");
    return h;
}

// the voids as spheres of the shells' radius, and of the mass function's
struct Voids {
    CatalogueResult cr;
    VoidSpheres vs, hmf;                         // hmf's r is NaN where a void has none, or one too large for the box
    std::vector<double> r_v, r_eff;              // Mpc, of the catalogue's rows
    double x_out = 0;                            // the radii reach this many R
    int64_t n_hmf_radius = 0;
    size_t size() const { return vs.rows.size(); }
};

Voids read_voids(const Options& o, const OutputInput& in, double box) {
    Voids v;
    v.cr = catalogue_for(in, o.cat, "lamina void-halos", say);
    const VoidCatalogue& cat = v.cr.cat;
    v.x_out = std::max({o.x_max, o.census.back(), o.hmf_x});
    v.vs = void_spheres(cat, box, o.sample, o.radius, o.definition, o.keep_overlaps, v.x_out);
    if (v.size() == 0)
        throw Refused("no void of the sample is left (" + std::to_string(v.vs.n_sample) + " in the sample, " +
                      std::to_string(v.vs.n_wrap) + " larger than the box allows at " + fmt_g(v.x_out) + " R)");
    v.hmf = v.vs;
    v.r_v = r_v_mpc_of(cat, o.radius == "r_v" ? o.definition : "crossing");
    v.r_eff = r_eff_mpc_of(cat);
    const std::vector<double> all = o.hmf_radius == "r_eff" ? v.r_eff : r_v_mpc_of(cat, o.hmf_radius);
    for (size_t t = 0; t < v.size(); t++) {
        const double rh = all[v.vs.rows[t]];
        v.hmf.r[t] = std::isfinite(rh) && o.hmf_x * rh <= 0.5 * box ? rh : NAN;
        v.n_hmf_radius += std::isfinite(v.hmf.r[t]);
    }
    return v;
}

Shells empty_shells(const Options& o, size_t nv, size_t nm) {
    Shells s;
    s.nx = size_t(o.x_bins);
    s.nm = nm;
    s.bias_min_delta = o.bias_min_delta;
    s.fit_x = o.fit_x;
    s.x_edges.resize(s.nx + 1);
    for (size_t j = 0; j <= s.nx; j++) s.x_edges[j] = o.x_max * double(j) / double(s.nx);
    for (size_t j = 0; j < s.nx; j++) s.x_mid.push_back(0.5 * (s.x_edges[j] + s.x_edges[j + 1]));
    s.counts.assign(nv * s.nx * nm, 0);
    s.expected.assign(nv * s.nx * nm, 0.0);
    s.msum.assign(nv * s.nx, 0.0);
    s.mcells.assign(nv * s.nx, 0);
    return s;
}

// the halos within some radii of each void, of the same spheres elsewhere, and the most massive one
struct Census {
    std::vector<int64_t> counts, random;         // (voids, radii, bins), (voids, spheres, radii, bins)
    std::vector<double> expected;                // (voids, radii, bins)
    std::vector<double> max_mass, max_mass_x;
    std::vector<int64_t> max_mass_id;
    std::vector<double> nearest;                 // (voids, --massive): in R
};

// The halos in each void's shells and census spheres.
void count_halos(const Options& o, const Halos& h, const HaloCellList& cl, const VoidSpheres& vs, Shells& s, Census& c) {
    const size_t nv = vs.rows.size(), NM = s.nm, nmb = NM - 1, ncx = o.census.size();
    c.counts.assign(nv * ncx * NM, 0);
    c.expected.assign(nv * ncx * NM, 0.0);
    c.max_mass.assign(nv, NAN);
    c.max_mass_x.assign(nv, NAN);
    c.max_mass_id.assign(nv, -1);
    const std::vector<double>&R = vs.r, &census = o.census;
    const double x_max = o.x_max;
    const double x_q = std::max(x_max, census.back());
#pragma omp parallel for schedule(dynamic, 4)
    for (size_t v = 0; v < nv; v++) {
        for (size_t j = 0; j < s.nx; j++) {
            const double vol = 4.0 / 3.0 * kPi * std::pow(R[v], 3) * (std::pow(s.x_edges[j + 1], 3) - std::pow(s.x_edges[j], 3));
            for (size_t m = 0; m < NM; m++) s.expected[(v * s.nx + j) * NM + m] = h.nbar[m] * vol;
        }
        for (size_t k = 0; k < ncx; k++) {
            const double vol = 4.0 / 3.0 * kPi * std::pow(census[k] * R[v], 3);
            for (size_t m = 0; m < NM; m++) c.expected[(v * ncx + k) * NM + m] = h.nbar[m] * vol;
        }
        cl.within(vs.centre[v], x_q * R[v], [&](size_t i, double d) {
            const double x = d / R[v];
            const int64_t mb = h.bin[i];
            if (x < x_max) {
                const size_t j = std::min(s.nx - 1, size_t(x / x_max * double(s.nx)));
                if (mb >= 0) s.counts[(v * s.nx + j) * NM + size_t(mb)]++;
                s.counts[(v * s.nx + j) * NM + nmb]++;
            }
            for (size_t k = 0; k < ncx; k++)
                if (x < census[k]) {
                    if (mb >= 0) c.counts[(v * ncx + k) * NM + size_t(mb)]++;
                    c.counts[(v * ncx + k) * NM + nmb]++;
                }
            const double mm = h.hs.mass_msun[i];
            if (x < census.back() && (std::isnan(c.max_mass[v]) || mm > c.max_mass[v] || (mm == c.max_mass[v] && x < c.max_mass_x[v]))) {
                c.max_mass[v] = mm;
                c.max_mass_x[v] = x;
                c.max_mass_id[v] = h.hs.id[i];
            }
        });
    }
}

// The same census of spheres of the voids' radii at uniform random centres.
std::vector<int64_t> count_random(const Options& o, const Halos& h, const HaloCellList& cl, const std::vector<double>& R, double box) {
    const size_t randoms = size_t(o.randoms), ncx = o.census.size(), NM = h.rows();
    std::vector<int64_t> counts(R.size() * randoms * ncx * NM, 0);
    NumpyRng rng(o.seed + 1);
    std::vector<std::array<double, 3>> rc(R.size() * randoms);
    for (auto& c : rc)
        for (double& x : c) x = rng.next_double() * box;
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t q = 0; q < rc.size(); q++) {
        const size_t v = q / randoms;
        cl.within(rc[q], o.census.back() * R[v], [&](size_t i, double d) {
            const double x = d / R[v];
            for (size_t c = 0; c < ncx; c++)
                if (x < o.census[c]) {
                    if (h.bin[i] >= 0) counts[(q * ncx + c) * NM + size_t(h.bin[i])]++;
                    counts[(q * ncx + c) * NM + NM - 1]++;
                }
        });
    }
    return counts;
}

// each void's nearest halo above each of the --massive masses, in R (NaN: there is none)
std::vector<double> nearest_massive(const std::vector<double>& massive, const Halos& h, const VoidSpheres& vs, double box) {
    const size_t nv = vs.rows.size(), nthr = massive.size();
    const auto& centre = vs.centre;
    std::vector<double> at(nv * nthr, NAN);
    for (size_t t = 0; t < nthr; t++) {
        std::vector<size_t> big;
        for (size_t i : h.kept)
            if (h.hs.mass_msun[i] >= massive[t]) big.push_back(i);
#pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nv; v++) {
            double best = INFINITY;
            for (size_t i : big) {
                const double dx = min_image(h.hs.pos_mpc[i][0] - centre[v][0], box), dy = min_image(h.hs.pos_mpc[i][1] - centre[v][1], box),
                             dz = min_image(h.hs.pos_mpc[i][2] - centre[v][2], box);
                best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            if (std::isfinite(best)) at[v * nthr + t] = best / vs.r[v];
        }
    }
    return at;
}

// Each kept halo's nearest void (its row in the catalogue) in units of its radius, and the distance in units of the mass
// function's radius (the voids without one left out).
struct NearestVoid {
    std::vector<int64_t> row;
    std::vector<double> x, x_hmf;
};

NearestVoid nearest_void_of(const Halos& h, const Voids& v, double box) {
    NearestVoid n;
    std::vector<std::array<double, 3>> at;
    for (size_t i : h.kept) at.push_back(h.hs.pos_mpc[i]);
    nearest_voids(v.vs, at, box, n.row, n.x);
    for (int64_t& r : n.row)
        if (r >= 0) r = int64_t(v.vs.rows[size_t(r)]);
    std::vector<int64_t> unused;
    nearest_voids(v.hmf, at, box, unused, n.x_hmf);
    return n;
}

// The matter in one void's shells, and the cells within --hmf-x of its radius marked.
void scan_void(const Options& o, const Grid<float>& density, double cell, const Voids& voids, size_t v, Shells& s,
               std::vector<uint8_t>& inside) {
    const int64_t ng = density.n0;
    const std::array<double, 3>& c = voids.vs.centre[v];
    const double Rv = voids.vs.r[v], Rh = voids.hmf.r[v], x_max = o.x_max;
    const double rc = std::max(voids.x_out * Rv, std::isfinite(Rh) ? o.hmf_x * Rh : 0.0) / cell;
    double cg[3];
    int64_t lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        cg[a] = c[size_t(a)] / cell;
        lo[a] = int64_t(std::floor(cg[a] - rc - 0.5));
        hi[a] = int64_t(std::ceil(cg[a] + rc));
    }
    auto wrapi = [&](int64_t i) { return ((i % ng) + ng) % ng; };
    const double reach2 = rc * cell * rc * cell * (1.0 + 1e-9);
    std::vector<double> dist, sum(s.nx + 1, 0.0);
    std::vector<int32_t> shell;
    std::vector<int64_t> num(s.nx + 1, 0);
    for (int64_t i = lo[0]; i <= hi[0]; i++) {
        const double di = (double(i) + 0.5 - cg[0]) * cell;
        const int64_t wi = wrapi(i);
        for (int64_t j = lo[1]; j <= hi[1]; j++) {
            const double dj = (double(j) + 0.5 - cg[1]) * cell;
            const int64_t wj = wrapi(j);
            const double left = reach2 - di * di - dj * dj;      // the cells of the row within reach
            if (left < 0) continue;
            const double half = std::sqrt(left) / cell + 1e-6;
            const int64_t k0 = std::max(lo[2], int64_t(std::ceil(cg[2] - 0.5 - half))),
                          k1 = std::min(hi[2], int64_t(std::floor(cg[2] - 0.5 + half)));
            const int64_t nk = k1 - k0 + 1;
            if (nk <= 0) continue;
            // each cell's distance and shell (the last one: beyond x_max), then the sums in the row's order
            if (dist.size() < size_t(nk)) dist.resize(size_t(nk)), shell.resize(size_t(nk));
            const double ij2 = di * di + dj * dj, first = cg[2];
            const int32_t out = int32_t(s.nx);
            double* ds = dist.data();
            int32_t* sh = shell.data();
#pragma omp simd
            for (int64_t t = 0; t < nk; t++) {
                const double dk = (double(int32_t(t + k0)) + 0.5 - first) * cell;
                const double d = std::sqrt(ij2 + dk * dk), x = d / Rv;
                const int32_t at = int32_t(std::min(x, x_max) / x_max * double(out));
                ds[t] = d;
                sh[t] = x < x_max ? std::min(out - 1, at) : out;
            }
            const int64_t row = density.idx(wi, wj, 0);
            int64_t z = wrapi(k0);
            for (int64_t t = 0; t < nk; t++) {
                sum[size_t(sh[t])] += double(density.v[size_t(row + z)]);
                num[size_t(sh[t])]++;
                z = z + 1 == ng ? 0 : z + 1;
            }
            if (!std::isfinite(Rh)) continue;
            const double within = o.hmf_x * Rh;
            z = wrapi(k0);
            for (int64_t t = 0; t < nk; t++) {
                if (ds[t] < within) {
#pragma omp atomic write
                    inside[size_t(row + z)] = 1;
                }
                z = z + 1 == ng ? 0 : z + 1;
            }
        }
    }
    for (size_t sh = 0; sh < s.nx; sh++) {
        s.msum[v * s.nx + sh] = sum[sh];
        s.mcells[v * s.nx + sh] = num[sh];
    }
}

// the density grid's part: the averages it was read in, its cells per side, the voids' union
struct Matter {
    int blocks = 0;
    int64_t n = 0, union_cells = 0;
    double union_volume = 0;                     // Mpc^3
};

// The matter in the voids' shells, and their union within --hmf-x of the mass function's radius.
Matter measure_matter(const Options& o, const OutputInput& in, const Voids& v, double box, Shells& s) {
    Matter m;
    m.blocks = blocks_that_fit(in, o.cat, 5.0);
    if (!m.blocks)
        throw Refused(in.root + ": the density grid does not fit in " + plan_room_text(o.cat) + ": give a larger --memory-gb");
    const Grid<float> density = read_density(in, m.blocks);
    m.n = density.n0;
    const double cell = box / double(m.n);
    std::vector<uint8_t> inside(size_t(density.size()), 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t t = 0; t < v.size(); t++) scan_void(o, density, cell, v, t, s, inside);
    for (uint8_t b : inside) m.union_cells += b;
    m.union_volume = double(m.union_cells) * cell * cell * cell;
    return m;
}

// the halo mass function inside the voids' union against the box
struct MassFunction {
    std::vector<double> edges;                   // log10 of Msun
    std::vector<int64_t> box, in_voids;
};

MassFunction mass_function(const Options& o, const Halos& h, const std::vector<double>& x_hmf) {
    MassFunction f;
    const HaloSet& hs = h.hs;
    // (a mass below one particle's, which some catalogues give a group's M200c, is no resolved mass: left out with the zeros)
    const double least = hs.particle_mass_msun > 0 ? hs.particle_mass_msun : 0.0;
    auto mass_ok = [&](double m) { return m > 0 && m >= least; };
    double lo_m = INFINITY, hi_m = 0;
    for (size_t i : h.kept)
        if (mass_ok(hs.mass_msun[i])) {
            lo_m = std::min(lo_m, hs.mass_msun[i]);
            hi_m = std::max(hi_m, hs.mass_msun[i]);
        }
    if (!(hi_m > 0)) return f;
    const double d = 1.0 / double(o.hmf_per_dex);
    const double a = std::floor(std::log10(lo_m) / d) * d, b = (std::floor(std::log10(hi_m) / d) + 1) * d;
    const int64_t nb = std::max<int64_t>(1, int64_t(std::llround((b - a) / d)));
    for (int64_t q = 0; q <= nb; q++) f.edges.push_back(a + double(q) * d);
    f.box.assign(size_t(nb), 0);
    f.in_voids.assign(size_t(nb), 0);
    for (size_t q = 0; q < h.kept.size(); q++) {
        const double m = hs.mass_msun[h.kept[q]];
        if (!mass_ok(m)) continue;
        const int64_t bin = std::clamp<int64_t>(int64_t(std::floor((std::log10(m) - a) / d)), 0, nb - 1);
        f.box[size_t(bin)]++;
        if (x_hmf[q] < o.hmf_x) f.in_voids[size_t(bin)]++;
    }
    return f;
}

// the shells stacked per void-size bin and over all voids (last), with bootstrap bands over the voids
struct Stacks {
    std::vector<double> edges, default_edges;    // Mpc
    std::vector<int64_t> count, bin;             // voids of a row; a void's bin
    std::vector<double> halo, matter, bias, fit; // [value, lo, hi]
};

Stacks stack(const Options& o, const Shells& s, const std::vector<double>& R, double sigma_mpc, double box) {
    Stacks st;
    st.default_edges = default_edges_mpc(sigma_mpc, box, o.radius);
    st.edges = o.edges.empty() ? st.default_edges : o.edges;
    const size_t nsize = st.edges.size() - 1, nrow = nsize + 1, nv = R.size(), nx = s.nx, NM = s.nm;
    st.bin.assign(nv, -1);
    std::vector<std::vector<size_t>> members(nrow);
    for (size_t v = 0; v < nv; v++) {
        for (size_t b = 0; b < nsize; b++)
            if (R[v] >= st.edges[b] && R[v] < st.edges[b + 1]) {
                st.bin[v] = int64_t(b);
                members[b].push_back(v);
            }
        members[nsize].push_back(v);
    }
    for (const auto& m : members) st.count.push_back(int64_t(m.size()));
    st.halo.assign(nrow * NM * nx * 3, NAN);
    st.matter.assign(nrow * nx * 3, NAN);
    st.bias.assign(nrow * NM * nx * 3, NAN);
    st.fit.assign(nrow * NM * 3, NAN);
    NumpyRng rng(o.seed);
    for (size_t b = 0; b < nrow; b++) {
        const std::vector<size_t>& mem = members[b];
        if (int64_t(mem.size()) < o.min_count) continue;
        const StackValues full = stack_of(s, mem);
        const std::vector<StackValues> boots = bootstrap(mem, o.n_boot, rng, [&](const std::vector<size_t>& pick) { return stack_of(s, pick); });
        auto put = [&](std::vector<double>& to, size_t at, auto get) { put_with_band(&to[at * 3], full, boots, get); };
        for (size_t j = 0; j < nx; j++) {
            put(st.matter, b * nx + j, [&](const StackValues& sv) { return sv.matter[j]; });
            for (size_t m = 0; m < NM; m++) {
                put(st.halo, (b * NM + m) * nx + j, [&](const StackValues& sv) { return sv.halo[m * nx + j]; });
                put(st.bias, (b * NM + m) * nx + j, [&](const StackValues& sv) { return sv.bias[m * nx + j]; });
            }
        }
        for (size_t m = 0; m < NM; m++) put(st.fit, b * NM + m, [&](const StackValues& sv) { return sv.fit[m]; });
    }
    return st;
}

// everything the table is written from
struct Result {
    OutputInput in;
    SnapshotOf so;
    double box = 0;                              // Mpc
    Halos halos;
    Voids voids;
    Shells shells;
    Census census;
    NearestVoid nearest;
    Matter matter;
    MassFunction hmf;
    Stacks stacks;
};

void write_header(TableWriter& tw, const Options& o, const Result& r) {
    const HaloSet& hs = r.halos.hs;
    const VoidSpheres& vs = r.voids.vs;
    tw.attr("format", "lamina-void-halos-1");
    tw.attr("output", r.in.root);
    tw.attr("catalogue", r.voids.cr.file);
    tw.attr("rules", rules_name(o.cat));
    tw.attr("sample", o.sample);
    tw.attr("radius", o.radius);
    tw.attr("definition", o.definition);
    tw.attr("distinct", !o.keep_overlaps);
    tw.attr("sigma_mpc", r.voids.cr.sigma_mpc);
    tw.attr("box_mpc", r.box);
    tw.attr("redshift", r.in.redshift);
    tw.attr("method", r.in.method);
    tw.attr("prefix", r.in.prefix);
    tw.attr("snap", r.so.snap);
    tw.attr("sim", r.in.sim.empty() ? r.so.sim_root.filename().generic_string() : r.in.sim);
    tw.attr("halo_source", hs.source);
    tw.attr("halo_origin", hs.origin);
    tw.attr("halos", hs.kind);
    tw.attr("mass", hs.mass);
    tw.attr("hubble", hs.hubble);
    tw.attr("particle_mass_msun", hs.particle_mass_msun);
    tw.attr("min_particles", o.min_particles);
    tw.attr("n_halos_read", int64_t(hs.size()));
    tw.attr("n_halos", int64_t(r.halos.kept.size()));
    tw.attr("groups_without_central", hs.n_groups_without_central);
    tw.attr("n_sample", vs.n_sample);
    tw.attr("n_no_radius", vs.n_no_radius);
    tw.attr("n_overlapping", vs.n_overlapping);
    tw.attr("n_wrap", vs.n_wrap);
    tw.attr("n_voids", int64_t(r.voids.size()));
    tw.attr("x_max", o.x_max);
    tw.attr("fit_x", r.shells.fit_x);
    tw.attr("bias_min_delta", o.bias_min_delta);
    tw.attr("hmf_x", o.hmf_x);
    tw.attr("hmf_radius", o.hmf_radius);
    tw.attr("n_hmf_radius", r.voids.n_hmf_radius);
    tw.attr("union_volume_mpc3", r.matter.union_volume);
    tw.attr("box_volume_mpc3", r.box * r.box * r.box);
    tw.attr("density_grid_n", r.matter.n);
    tw.attr("density_coarsen", int64_t(r.matter.blocks));
    tw.attr("randoms", int64_t(o.randoms));
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.f64("x_edges", r.shells.x_edges);
    tw.f64("x_mid", r.shells.x_mid);
    tw.f64("mass_edges", r.halos.mass_edges);
    tw.i64("box_count", r.halos.n_box);
    tw.f64("nbar_mpc3", r.halos.nbar);
    tw.f64("edges", r.stacks.edges);
    tw.f64("default_edges", r.stacks.default_edges);
    tw.i64("size_count", r.stacks.count);
}

void write_voids(TableWriter& tw, const Options& o, const Result& r) {
    const std::vector<size_t>& rows = r.voids.vs.rows;
    const Shells& s = r.shells;
    const Census& c = r.census;
    const hsize_t nv = rows.size(), nx = s.nx, NM = s.nm, ncx = o.census.size();
    std::vector<int64_t> vidx(rows.begin(), rows.end());
    std::vector<double> rv(nv), re(nv), dc(nv), cen(nv * 3);
    for (size_t v = 0; v < nv; v++) {
        rv[v] = r.voids.r_v[rows[v]];
        re[v] = r.voids.r_eff[rows[v]];
        dc[v] = double(r.voids.cr.cat.delta_values[rows[v]]);
        for (int a = 0; a < 3; a++) cen[v * 3 + size_t(a)] = r.voids.vs.centre[v][size_t(a)];
    }
    tw.i64("index", vidx);
    tw.f64("r_mpc", r.voids.vs.r);
    tw.f64("r_v_mpc", rv);
    tw.f64("r_eff_mpc", re);
    tw.f64("r_hmf_mpc", r.voids.hmf.r);                     // the mass function's radius (NaN: none, or too large)
    tw.f64("delta_c", dc);
    tw.f64("centre_mpc", cen, {hsize_t(nv), 3});
    tw.i64("size_bin", r.stacks.bin);
    tw.i64("shell_counts", s.counts, {nv, nx, NM});
    tw.f64("shell_expected", s.expected, {nv, nx, NM});
    tw.f64("shell_matter_sum", s.msum, {nv, nx});
    tw.i64("shell_matter_cells", s.mcells, {nv, nx});
    tw.f64("census_x", o.census);
    tw.i64("census_counts", c.counts, {nv, ncx, NM});
    tw.f64("census_expected", c.expected, {nv, ncx, NM});
    if (o.randoms > 0) tw.i64("random_counts", c.random, {nv, hsize_t(o.randoms), ncx, NM});
    tw.f64("max_mass_msun", c.max_mass);
    tw.f64("max_mass_x", c.max_mass_x);
    tw.i64("max_mass_id", c.max_mass_id);
    tw.f64("massive_msun", o.massive);
    tw.f64("nearest_massive_x", c.nearest, {nv, hsize_t(o.massive.size())});
}

// The figures' legend shares: spheres with no halo (voids, random spheres) per census radius and mass bin, and voids
// whose nearest halo above each --massive mass lies within 2 R.
void write_shares(TableWriter& tw, const Options& o, const Census& c, size_t nv, size_t NM) {
    const size_t ncx = o.census.size(), nthr = o.massive.size(), nq = nv * size_t(o.randoms);
    // the share of n spheres whose count in a radius and bin is 0
    auto empty_share = [&](const std::vector<int64_t>& counts, size_t n) {
        std::vector<double> share(ncx * NM);
        for (size_t k = 0; k < ncx * NM; k++) {
            size_t none = 0;
            for (size_t q = 0; q < n; q++) none += counts[q * ncx * NM + k] == 0;
            share[k] = double(none) / double(n);
        }
        return share;
    };
    std::vector<double> within2(nthr);
    for (size_t k = 0; k < nthr; k++) {
        size_t w = 0;
        for (size_t v = 0; v < nv; v++) w += c.nearest[v * nthr + k] <= 2.0;
        within2[k] = double(w) / double(nv);
    }
    tw.f64("census_empty_fraction", empty_share(c.counts, nv), {hsize_t(ncx), hsize_t(NM)});
    if (o.randoms > 0) tw.f64("random_empty_fraction", empty_share(c.random, nq), {hsize_t(ncx), hsize_t(NM)});
    tw.f64("nearest_massive_within2", within2);
}

void write_stacks(TableWriter& tw, const Stacks& st, const MassFunction& f, size_t nx, size_t NM) {
    const hsize_t nrow = st.count.size();
    // the stacks: (size bins + all, mass bins + all, shells, [value, lo, hi])
    tw.f64("stack_halo", st.halo, {hsize_t(nrow), hsize_t(NM), hsize_t(nx), 3});
    tw.f64("stack_matter", st.matter, {hsize_t(nrow), hsize_t(nx), 3});
    tw.f64("stack_bias", st.bias, {hsize_t(nrow), hsize_t(NM), hsize_t(nx), 3});
    tw.f64("stack_bias_fit", st.fit, {hsize_t(nrow), hsize_t(NM), 3});
    // the mass function
    tw.f64("hmf_log10_edges", f.edges);
    tw.i64("hmf_box_count", f.box);
    tw.i64("hmf_void_count", f.in_voids);
}

void write_halos(TableWriter& tw, const Halos& h, const NearestVoid& n) {
    const HaloSet& hs = h.hs;
    std::vector<int64_t> hid, hn;
    std::vector<double> hm;
    std::vector<float> hp;
    for (size_t i : h.kept) {
        hid.push_back(hs.id[i]);
        hn.push_back(hs.n_particles[i]);
        hm.push_back(hs.mass_msun[i]);
        for (double x : hs.pos_mpc[i]) hp.push_back(float(x));
    }
    tw.i64("halo_id", hid);
    tw.i64("halo_n_particles", hn);
    tw.f64("halo_mass_msun", hm);
    tw.f32("halo_pos_mpc", hp, {hsize_t(h.kept.size()), 3});
    tw.i64("halo_void", n.row);
    tw.f64("halo_x", n.x);
    tw.f64("halo_x_hmf", n.x_hmf);
}

void measure_and_write(const Options& o) {
    StageClock clock;
    Result r;
    r.in = find_output(o.path, o.ov);
    if (r.in.kind != "grids" || r.in.dim != 3 || !r.in.frame.periodic)
        throw Refused(r.in.root + ": the halos need a periodic 3D box of grids");
    r.so = snapshot_of(r.in);
    r.box = r.in.full_box_mpc;
    r.halos = read_halos_of(o, r.so, r.box);
    clock.mark("halos");
    r.voids = read_voids(o, r.in, r.box);
    clock.mark("voids");
    const Halos& h = r.halos;
    const VoidSpheres& vs = r.voids.vs;
    r.shells = empty_shells(o, r.voids.size(), h.rows());
    const int64_t nc = std::clamp<int64_t>(int64_t(std::cbrt(double(std::max<size_t>(h.kept.size(), 1)) / 2.0)), 1, 256);
    const HaloCellList cl(h.hs.pos_mpc, h.kept, r.box, nc);
    count_halos(o, h, cl, vs, r.shells, r.census);
    if (o.randoms > 0) r.census.random = count_random(o, h, cl, vs.r, r.box);
    r.census.nearest = nearest_massive(o.massive, h, vs, r.box);
    r.nearest = nearest_void_of(h, r.voids, r.box);
    clock.mark("halos in shells");
    r.matter = measure_matter(o, r.in, r.voids, r.box, r.shells);
    clock.mark("matter in shells");
    r.hmf = mass_function(o, h, r.nearest.x_hmf);
    r.stacks = stack(o, r.shells, vs.r, r.voids.cr.sigma_mpc, r.box);
    clock.mark("stacks");

    TableWriter tw(o.out);
    write_header(tw, o, r);
    write_voids(tw, o, r);
    write_shares(tw, o, r.census, r.voids.size(), h.rows());
    write_stacks(tw, r.stacks, r.hmf, r.shells.nx, h.rows());
    write_halos(tw, h, r.nearest);
    tw.close();
    int64_t in_hmf = 0;
    for (int64_t c : r.hmf.in_voids) in_hmf += c;
    say("lamina void-halos: " + std::to_string(r.voids.size()) + " " + (o.keep_overlaps ? "" : "distinct ") + o.sample + " voids (" +
        std::to_string(vs.n_no_radius) + " without that radius, " + std::to_string(vs.n_overlapping) + " overlapping a deeper one, " +
        std::to_string(vs.n_wrap) + " too large for the box at " + fmt_g(r.voids.x_out) + " R); " + std::to_string(in_hmf) +
        " halos within " + fmt_g(o.hmf_x) + " R_" + o.hmf_radius + " of a void (" +
        fmt_g(100.0 * r.matter.union_volume / (r.box * r.box * r.box), 3) + "% of the volume) -> " + o.out);
}

}  // namespace

int run_void_halos(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("void-halos", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina void-halos: " + why);
        return 2;
    }
    if (o.fit_x <= 0) o.fit_x = o.x_max;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina void-halos: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina void-halos: " + o.path + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
