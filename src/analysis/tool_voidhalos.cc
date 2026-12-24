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
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "grid_input.h"
#include "halocat.h"
#include "npstats.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

constexpr double kPi = 3.14159265358979323846;

int64_t snap_number(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; })) return -1;
    return std::stoll(s);
}

// periodic minimum-image offset
inline double mi(double d, double box) { return d - box * std::nearbyint(d / box); }

// The points of a periodic cubic box binned into nc^3 cells, for the points within a radius of a centre.
class CellList {
public:
    CellList(const std::vector<std::array<double, 3>>& p, const std::vector<size_t>& use, double box, int64_t nc)
        : p_(p), box_(box), nc_(std::max<int64_t>(1, nc)), cs_(box / double(std::max<int64_t>(1, nc))) {
        const size_t ncell = size_t(nc_ * nc_ * nc_);
        start_.assign(ncell + 1, 0);
        std::vector<size_t> cell(use.size());
        for (size_t q = 0; q < use.size(); q++) {
            cell[q] = cell_of(p_[use[q]]);
            start_[cell[q] + 1]++;
        }
        for (size_t c = 0; c < ncell; c++) start_[c + 1] += start_[c];
        items_.resize(use.size());
        std::vector<size_t> fill(start_.begin(), start_.end() - 1);
        for (size_t q = 0; q < use.size(); q++) items_[fill[cell[q]]++] = use[q];
    }
    // f(point index, distance) for every point within r of c (minimum image)
    template <class F>
    void within(const std::array<double, 3>& c, double r, F&& f) const {
        const int64_t span = int64_t(std::ceil(r / cs_));
        const double r2 = r * r;
        auto visit = [&](size_t cellidx) {
            for (size_t t = start_[cellidx]; t < start_[cellidx + 1]; t++) {
                const size_t i = items_[t];
                const double dx = mi(p_[i][0] - c[0], box_), dy = mi(p_[i][1] - c[1], box_), dz = mi(p_[i][2] - c[2], box_);
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < r2) f(i, std::sqrt(d2));
            }
        };
        if (2 * span + 1 >= nc_) {
            for (size_t cellidx = 0; cellidx + 1 < start_.size(); cellidx++) visit(cellidx);
            return;
        }
        int64_t c0[3];
        for (int a = 0; a < 3; a++) c0[a] = int64_t(std::floor(c[size_t(a)] / cs_));
        for (int64_t i = -span; i <= span; i++)
            for (int64_t j = -span; j <= span; j++)
                for (int64_t k = -span; k <= span; k++) {
                    const int64_t a = wrap(c0[0] + i), b = wrap(c0[1] + j), d = wrap(c0[2] + k);
                    visit(size_t((a * nc_ + b) * nc_ + d));
                }
    }

private:
    int64_t wrap(int64_t i) const { return ((i % nc_) + nc_) % nc_; }
    size_t cell_of(const std::array<double, 3>& x) const {
        int64_t c[3];
        for (int a = 0; a < 3; a++) c[a] = std::clamp<int64_t>(int64_t(std::floor(x[size_t(a)] / cs_)), 0, nc_ - 1);
        return size_t((c[0] * nc_ + c[1]) * nc_ + c[2]);
    }
    const std::vector<std::array<double, 3>>& p_;
    double box_;
    int64_t nc_;
    double cs_;
    std::vector<size_t> start_, items_;
};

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
    std::vector<double> x_mid;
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

// 16/84% of the finite values (NaN when fewer than two)
std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {NAN, NAN};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

bool increasing(const std::vector<double>& v, size_t at_least) {
    if (v.size() < at_least) return false;
    for (size_t i = 0; i + 1 < v.size(); i++)
        if (!(v[i + 1] > v[i])) return false;
    return true;
}

}  // namespace

int run_void_halos(int argc, char** argv) {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing", hmf_radius = "crossing";
    double box_mpc = 0, x_max = 3.0, hmf_x = 0.5, fit_x = -1.0, bias_min_delta = 0.1;
    int x_bins = 30, n_boot = 200, min_count = 5, threads = 0, randoms = 10, hmf_per_dex = 5;
    int64_t min_particles = 100;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> edges, mass_edges, census{0.5, 1.0, 2.0}, massive{1e13, 1e14};
    HaloRequest hr;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina void-halos <output> -o <table.h5> [options]\n\n"
        "Halos in and around the voids of one output: around each distinct well-resolved void, the halo number in "
        "shells of r / R per mass bin against the box mean, the matter density in the same shells and the halo bias "
        "delta_h / delta_m (per shell and fitted), stacked per void-size bin with bootstrap bands; a per-void census "
        "beside random spheres of the same radii; the halo mass function inside the voids against the box; each "
        "halo's nearest void. The halos come from the snapshot's group catalogue or the merger trees. <output> is a "
        "snapshot folder (snapdir_NNN of a simulation), its grid set's root or its density file; the void catalogue "
        "is reused or built (lamina voids).\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("halo-source", po::value(&hr.source), "auto (default: the group catalogue when the snapshot has one, else the merger trees), catalogue or trees")
        ("halos", po::value(&hr.kind), "groups (default: FoF groups), centrals (each group's central subhalo) or subhalos (all)")
        ("mass", po::value(&hr.mass), "the halo mass: m200c (default for groups), m200m, fof, or subhalo (default for centrals and subhalos)")
        ("min-particles", po::value(&min_particles), "halos with fewer particles are left out (default 100; the group's length for groups, the subhalo's otherwise)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the halo-mass bins in Msun, the last bin open (default: 1, 10 and 100 times the --min-particles mass)")
        ("trees-dir", po::value(&hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("x-max", po::value(&x_max), "the outermost shell radius in units of R (default 3)")
        ("x-bins", po::value(&x_bins), "shells between 0 and --x-max (default 30)")
        ("census", po::value(&census)->multitoken(), "radii in units of R of the per-void census (default 0.5 1 2)")
        ("randoms", po::value(&randoms), "random spheres per void for the census's null (default 10; 0 = none)")
        ("massive", po::value(&massive)->multitoken(), "halo masses in Msun whose nearest member each void records (default 1e13 1e14)")
        ("hmf-x", po::value(&hmf_x), "the mass function counts the halos within this many --hmf-radius of a void (default 0.5: in TNG100-3 at z = 0 those spheres hold about half the mean halo density, 1% of the halos in 2% of the volume; within 1 the spheres reach the walls, 14% of the halos in 16% of the volume)")
        ("hmf-radius", po::value(&hmf_radius), "the void radius the mass function's spheres are in: crossing (default: R_v, where the mean density inside reaches the cosmic mean), delta08 (where it reaches 0.2 of it: the deep interior, a few voids only and few halos in it), ridge or r_eff")
        ("hmf-per-dex", po::value(&hmf_per_dex), "mass-function bins per decade (default 5)")
        ("fit-x", po::value(&fit_x), "the linear bias fit uses the shells up to this many R (default: --x-max)")
        ("bias-min-delta", po::value(&bias_min_delta), "the per-shell bias where |delta_m| is at least this (default 0.1)")
        ("sample", po::value(&sample), "resolved (default): the well-resolved voids; deep: those also deeper than the deep-void threshold")
        ("radius", po::value(&radius), "the radius the shells and size bins are in: r_v (default) or r_eff")
        ("definition", po::value(&definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "every void of the sample, not only the distinct ones")
        ("edges", po::value(&edges)->multitoken(), "void-size bin edges in Mpc (default as lamina profiles: in smoothing lengths, R_v 0, 2.5, 3.5, 5, and the wrap cap)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples over the voids (default 200)")
        ("seed", po::value(&seed), "the random seed of the bootstrap and the random spheres (default 0)")
        ("min-count", po::value(&min_count), "voids a size bin needs to be stacked (default 5)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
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
    auto refuse = [](const std::string& why) {
        say("lamina void-halos: " + why);
        return 2;
    };
    if (path.empty() || out.empty()) return refuse("give the output and -o <table.h5> ('lamina void-halos --help')");
    if (const std::string p = halo_request_problem(hr); !p.empty()) return refuse(p);
    if (sample != "resolved" && sample != "deep") return refuse("--sample must be resolved or deep");
    if (radius != "r_v" && radius != "r_eff") return refuse("--radius must be r_v or r_eff");
    if (definition != "crossing" && definition != "delta08" && definition != "ridge")
        return refuse("--definition must be crossing, delta08 or ridge");
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return refuse("give --smooth-mpc or --smooth-cells, not both");
    if (!(x_max > 0) || x_bins < 1) return refuse("--x-max must be positive and --x-bins at least 1");
    if (!increasing(census, 1) || !(census[0] > 0)) return refuse("--census takes increasing positive radii");
    if (!(hmf_x > 0) || hmf_per_dex < 1) return refuse("--hmf-x must be positive and --hmf-per-dex at least 1");
    if (hmf_radius != "delta08" && hmf_radius != "crossing" && hmf_radius != "ridge" && hmf_radius != "r_eff")
        return refuse("--hmf-radius must be delta08, crossing, ridge or r_eff");
    if (min_particles < 1 || randoms < 0 || n_boot < 1 || min_count < 1)
        return refuse("--min-particles, --n-boot and --min-count must be at least 1, --randoms at least 0");
    if (!mass_edges.empty() && (!increasing(mass_edges, 1) || !(mass_edges[0] > 0)))
        return refuse("--mass-edges takes increasing positive masses in Msun");
    for (double m : massive)
        if (!(m > 0)) return refuse("--massive takes positive masses in Msun");
    if (!edges.empty() && !increasing(edges, 2)) return refuse("--edges must be at least two increasing numbers");
    if (fit_x <= 0) fit_x = x_max;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    h5::quiet();
    try {
        StageClock clock;
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic) {
            say("lamina void-halos: " + in.root + ": the halos need a periodic 3D box of grids");
            return 1;
        }
        const fs::path snapdir = fs::path(in.root).parent_path();
        std::string snap_s = in.snap;
        if (snap_s.empty() && snapdir.filename().generic_string().rfind("snapdir_", 0) == 0) snap_s = snapdir.filename().generic_string().substr(8);
        const int64_t snap = snap_number(snap_s);
        if (snap < 0) {
            say("lamina void-halos: " + in.root + ": no snapshot number (a snapdir_NNN folder of a simulation)");
            return 1;
        }
        const fs::path sim_root = snapdir.parent_path();
        // the halos
        HaloSet hs;
        try {
            hs = read_halos(sim_root, snap, hr);
        } catch (const std::exception& e) {
            say(std::string("lamina void-halos: snapshot ") + snap_s + ": " + e.what());
            return 1;
        }
        const double box = in.full_box_mpc;
        if (std::fabs(hs.box_mpc - box) > 1e-4 * box) {
            say("lamina void-halos: the halos' box (" + fmt_g(hs.box_mpc) + " Mpc) is not the grids' (" + fmt_g(box) + " Mpc)");
            return 1;
        }
        std::vector<size_t> kept;
        for (size_t i = 0; i < hs.size(); i++)
            if (hs.n_particles[i] >= min_particles) kept.push_back(i);
        const double mp = hs.particle_mass_msun;
        if (mass_edges.empty()) {
            if (!(mp > 0)) {
                say("lamina void-halos: no particle mass to set the mass bins from; give --mass-edges");
                return 1;
            }
            for (double f : {1.0, 10.0, 100.0}) mass_edges.push_back(f * double(min_particles) * mp);
        }
        const size_t nmb = mass_edges.size(), NM = nmb + 1;      // the last row: every kept halo
        auto mass_bin = [&](double m) -> int64_t {
            if (!(m >= mass_edges[0])) return -1;
            return int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), m) - mass_edges.begin()) - 1;
        };
        std::vector<int64_t> mbin(hs.size(), -1);
        std::vector<int64_t> n_box(NM, 0);
        for (size_t i : kept) {
            mbin[i] = mass_bin(hs.mass_msun[i]);
            if (mbin[i] >= 0) n_box[size_t(mbin[i])]++;
            n_box[nmb]++;
        }
        const double v_box = box * box * box;
        std::vector<double> nbar(NM);
        for (size_t m = 0; m < NM; m++) nbar[m] = double(n_box[m]) / v_box;
        say("lamina void-halos: snapshot " + snap_s + ": " + std::to_string(kept.size()) + " of " +
            std::to_string(hs.size()) + " " + hs.kind + " (" + hs.source + ") with at least " +
            std::to_string(min_particles) + " particles (" + fmt_g(double(min_particles) * mp, 3) + " Msun)");

        clock.mark("halos");
        // the voids
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina void-halos", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina void-halos: ") + e.what());
            return 1;
        }
        const VoidCatalogue& cat = cr.cat;
        const size_t ncat = cat.size();
        const int64_t n_cat = cat.frame.n;
        std::vector<uint8_t> sel(ncat);
        for (size_t i = 0; i < ncat; i++) sel[i] = cat.well_resolved[i] && (sample != "deep" || cat.deep[i]);
        const std::vector<double> r_v_all = r_v_mpc_of(cat, radius == "r_v" ? definition : "crossing");
        const std::vector<double> r_eff_all = r_eff_mpc_of(cat);
        const std::vector<double>& r_all = radius == "r_v" ? r_v_all : r_eff_all;
        int64_t n_sample = 0, n_with = 0;
        for (size_t i = 0; i < ncat; i++) {
            n_sample += sel[i];
            sel[i] = sel[i] && std::isfinite(r_all[i]) && r_all[i] > 0;
            n_with += sel[i];
        }
        if (!keep_overlaps) sel = distinct_mask(cat, sel);
        const double x_out = std::max({x_max, census.back(), hmf_x});
        std::vector<size_t> rows;
        int64_t n_overlapping = 0, n_wrap = 0;
        {
            int64_t n_sel = 0;
            for (size_t i = 0; i < ncat; i++)
                if (sel[i]) {
                    n_sel++;
                    if (x_out * r_all[i] > 0.5 * box) n_wrap++;
                    else rows.push_back(i);
                }
            n_overlapping = n_with - n_sel;
        }
        const size_t nv = rows.size();
        if (nv == 0) {
            say("lamina void-halos: no void of the sample is left (" + std::to_string(n_sample) + " in the sample, " +
                std::to_string(n_wrap) + " larger than the box allows at " + fmt_g(x_out) + " R)");
            return 1;
        }
        std::vector<std::array<double, 3>> centre(nv);
        std::vector<double> R(nv), RH(nv);              // RH: the mass function's radius (NaN: the void has none)
        const std::vector<double> rh_all = hmf_radius == "r_eff" ? r_eff_all : r_v_mpc_of(cat, hmf_radius);
        int64_t n_hmf_radius = 0;
        for (size_t t = 0; t < nv; t++) {
            const Cell& c = cat.coords[rows[t]];
            for (int a = 0; a < 3; a++) centre[t][size_t(a)] = (double(c[size_t(a)]) + 0.5) / double(n_cat) * box;
            R[t] = r_all[rows[t]];
            const double rh = rh_all[rows[t]];
            RH[t] = std::isfinite(rh) && rh > 0 && hmf_x * rh <= 0.5 * box ? rh : NAN;
            n_hmf_radius += std::isfinite(RH[t]);
        }

        clock.mark("voids");
        // the shells
        Shells s;
        s.nx = size_t(x_bins);
        s.nm = NM;
        s.bias_min_delta = bias_min_delta;
        s.fit_x = fit_x;
        std::vector<double> x_edges(s.nx + 1);
        for (size_t j = 0; j <= s.nx; j++) x_edges[j] = x_max * double(j) / double(s.nx);
        for (size_t j = 0; j < s.nx; j++) s.x_mid.push_back(0.5 * (x_edges[j] + x_edges[j + 1]));
        s.counts.assign(nv * s.nx * NM, 0);
        s.expected.assign(nv * s.nx * NM, 0.0);
        s.msum.assign(nv * s.nx, 0.0);
        s.mcells.assign(nv * s.nx, 0);
        const size_t ncx = census.size(), nthr = massive.size();
        std::vector<int64_t> census_counts(nv * ncx * NM, 0);
        std::vector<double> census_expected(nv * ncx * NM, 0.0), max_mass(nv, NAN), max_mass_x(nv, NAN);
        std::vector<int64_t> max_mass_id(nv, -1);
        const int64_t nc = std::clamp<int64_t>(int64_t(std::cbrt(double(std::max<size_t>(kept.size(), 1)) / 2.0)), 1, 256);
        const CellList cl(hs.pos_mpc, kept, box, nc);
        const double x_q = std::max(x_max, census.back());
#pragma omp parallel for schedule(dynamic, 4)
        for (size_t v = 0; v < nv; v++) {
            for (size_t j = 0; j < s.nx; j++) {
                const double vol = 4.0 / 3.0 * kPi * std::pow(R[v], 3) * (std::pow(x_edges[j + 1], 3) - std::pow(x_edges[j], 3));
                for (size_t m = 0; m < NM; m++) s.expected[(v * s.nx + j) * NM + m] = nbar[m] * vol;
            }
            for (size_t c = 0; c < ncx; c++) {
                const double vol = 4.0 / 3.0 * kPi * std::pow(census[c] * R[v], 3);
                for (size_t m = 0; m < NM; m++) census_expected[(v * ncx + c) * NM + m] = nbar[m] * vol;
            }
            cl.within(centre[v], x_q * R[v], [&](size_t i, double d) {
                const double x = d / R[v];
                const int64_t mb = mbin[i];
                if (x < x_max) {
                    const size_t j = std::min(s.nx - 1, size_t(x / x_max * double(s.nx)));
                    if (mb >= 0) s.counts[(v * s.nx + j) * NM + size_t(mb)]++;
                    s.counts[(v * s.nx + j) * NM + nmb]++;
                }
                for (size_t c = 0; c < ncx; c++)
                    if (x < census[c]) {
                        if (mb >= 0) census_counts[(v * ncx + c) * NM + size_t(mb)]++;
                        census_counts[(v * ncx + c) * NM + nmb]++;
                    }
                const double mm = hs.mass_msun[i];
                if (x < census.back() && (std::isnan(max_mass[v]) || mm > max_mass[v] || (mm == max_mass[v] && x < max_mass_x[v]))) {
                    max_mass[v] = mm;
                    max_mass_x[v] = x;
                    max_mass_id[v] = hs.id[i];
                }
            });
        }
        // the random spheres: the same radii at uniform random centres
        std::vector<int64_t> random_counts(nv * size_t(randoms) * ncx * NM, 0);
        if (randoms > 0) {
            NumpyRng rng(seed + 1);
            std::vector<std::array<double, 3>> rc(nv * size_t(randoms));
            for (auto& c : rc)
                for (double& x : c) x = rng.next_double() * box;
#pragma omp parallel for schedule(dynamic, 16)
            for (size_t q = 0; q < rc.size(); q++) {
                const size_t v = q / size_t(randoms);
                cl.within(rc[q], census.back() * R[v], [&](size_t i, double d) {
                    const double x = d / R[v];
                    for (size_t c = 0; c < ncx; c++)
                        if (x < census[c]) {
                            if (mbin[i] >= 0) random_counts[(q * ncx + c) * NM + size_t(mbin[i])]++;
                            random_counts[(q * ncx + c) * NM + nmb]++;
                        }
                });
            }
        }
        // the nearest halo above each of the --massive masses
        std::vector<double> nearest_massive(nv * nthr, NAN);
        for (size_t t = 0; t < nthr; t++) {
            std::vector<size_t> big;
            for (size_t i : kept)
                if (hs.mass_msun[i] >= massive[t]) big.push_back(i);
#pragma omp parallel for schedule(static)
            for (size_t v = 0; v < nv; v++) {
                double best = INFINITY;
                for (size_t i : big) {
                    const double dx = mi(hs.pos_mpc[i][0] - centre[v][0], box), dy = mi(hs.pos_mpc[i][1] - centre[v][1], box),
                                 dz = mi(hs.pos_mpc[i][2] - centre[v][2], box);
                    best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz));
                }
                if (std::isfinite(best)) nearest_massive[v * nthr + t] = best / R[v];
            }
        }
        // each kept halo's nearest void in units of its radius
        std::vector<int64_t> halo_void(kept.size(), -1);
        std::vector<double> halo_x(kept.size(), NAN);
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < kept.size(); q++) {
            const auto& p = hs.pos_mpc[kept[q]];
            double best = INFINITY;
            int64_t at = -1;
            for (size_t v = 0; v < nv; v++) {
                const double dx = mi(p[0] - centre[v][0], box), dy = mi(p[1] - centre[v][1], box), dz = mi(p[2] - centre[v][2], box);
                const double x = std::sqrt(dx * dx + dy * dy + dz * dz) / R[v];
                if (x < best) {
                    best = x;
                    at = int64_t(v);
                }
            }
            if (at >= 0) {
                halo_void[q] = int64_t(rows[size_t(at)]);
                halo_x[q] = best;
            }
        }
        // and in units of the mass function's radius (the voids without one left out)
        std::vector<double> halo_xh(kept.size(), NAN);
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < kept.size(); q++) {
            const auto& p = hs.pos_mpc[kept[q]];
            double best = INFINITY;
            for (size_t v = 0; v < nv; v++) {
                if (!std::isfinite(RH[v])) continue;
                const double dx = mi(p[0] - centre[v][0], box), dy = mi(p[1] - centre[v][1], box), dz = mi(p[2] - centre[v][2], box);
                best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz) / RH[v]);
            }
            if (std::isfinite(best)) halo_xh[q] = best;
        }

        clock.mark("halos in shells");
        // the matter in the same shells, and the voids' union within --hmf-x R, from the density grid
        const int kp = blocks_that_fit(in, o, 5.0);
        if (!kp) {
            say("lamina void-halos: " + in.root + ": the density grid does not fit in 60% of the RAM; give --memory-gb");
            return 1;
        }
        int64_t ng = 0, union_cells = 0;
        double cell = 0;
        {
            const Grid<float> density = read_density(in, kp);
            ng = density.n0;
            cell = box / double(ng);
            std::vector<uint8_t> inside(size_t(density.size()), 0);
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t v = 0; v < nv; v++) {
                const double rc = std::max(x_out * R[v], std::isfinite(RH[v]) ? hmf_x * RH[v] : 0.0) / cell;
                double cg[3];
                int64_t lo[3], hi[3];
                for (int a = 0; a < 3; a++) {
                    cg[a] = centre[v][size_t(a)] / cell;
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
                        const double ij2 = di * di + dj * dj, Rv = R[v], first = cg[2];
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
                        if (!std::isfinite(RH[v])) continue;
                        const double within = hmf_x * RH[v];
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
            for (uint8_t b : inside) union_cells += b;
        }
        clock.mark("matter in shells");
        const double union_volume = double(union_cells) * cell * cell * cell;

        // the halo mass function inside the voids' union against the box (a mass below one particle's, which some
        // catalogues give a group's M200c, is no resolved mass: left out with the zeros)
        const double hmf_m_min = mp > 0 ? mp : 0.0;
        auto hmf_mass_ok = [&](double m) { return m > 0 && m >= hmf_m_min; };
        double lo_m = INFINITY, hi_m = 0;
        for (size_t i : kept)
            if (hmf_mass_ok(hs.mass_msun[i])) {
                lo_m = std::min(lo_m, hs.mass_msun[i]);
                hi_m = std::max(hi_m, hs.mass_msun[i]);
            }
        std::vector<double> hmf_edges;
        std::vector<int64_t> hmf_box, hmf_void;
        if (hi_m > 0) {
            const double d = 1.0 / double(hmf_per_dex);
            const double a = std::floor(std::log10(lo_m) / d) * d, b = (std::floor(std::log10(hi_m) / d) + 1) * d;
            const int64_t nb = std::max<int64_t>(1, int64_t(std::llround((b - a) / d)));
            for (int64_t q = 0; q <= nb; q++) hmf_edges.push_back(a + double(q) * d);
            hmf_box.assign(size_t(nb), 0);
            hmf_void.assign(size_t(nb), 0);
            for (size_t q = 0; q < kept.size(); q++) {
                const double m = hs.mass_msun[kept[q]];
                if (!hmf_mass_ok(m)) continue;
                const int64_t bin = std::clamp<int64_t>(int64_t(std::floor((std::log10(m) - a) / d)), 0, nb - 1);
                hmf_box[size_t(bin)]++;
                if (halo_xh[q] < hmf_x) hmf_void[size_t(bin)]++;
            }
        }

        // the stacks per void-size bin (and over all voids), with bootstrap bands over the voids
        const std::vector<double> default_edges = default_edges_mpc(cr.sigma_mpc, box, radius);
        if (edges.empty()) edges = default_edges;
        const size_t nsize = edges.size() - 1, nrow = nsize + 1;
        std::vector<int64_t> size_count(nrow, 0);
        std::vector<int64_t> size_bin(nv, -1);
        std::vector<std::vector<size_t>> members(nrow);
        for (size_t v = 0; v < nv; v++) {
            for (size_t b = 0; b < nsize; b++)
                if (R[v] >= edges[b] && R[v] < edges[b + 1]) {
                    size_bin[v] = int64_t(b);
                    members[b].push_back(v);
                }
            members[nsize].push_back(v);
        }
        for (size_t b = 0; b < nrow; b++) size_count[b] = int64_t(members[b].size());
        const size_t nx = s.nx;
        std::vector<double> st_halo(nrow * NM * nx * 3, NAN), st_matter(nrow * nx * 3, NAN), st_bias(nrow * NM * nx * 3, NAN),
            st_fit(nrow * NM * 3, NAN);
        NumpyRng rng(seed);
        for (size_t b = 0; b < nrow; b++) {
            const std::vector<size_t>& mem = members[b];
            if (int64_t(mem.size()) < min_count) continue;
            const StackValues full = stack_of(s, mem);
            const int64_t n = int64_t(mem.size());
            std::vector<int64_t> draws;
            rng.below(n, int64_t(n_boot) * n, draws);
            std::vector<StackValues> boots(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 1)
            for (int q = 0; q < n_boot; q++) {
                std::vector<size_t> pick(static_cast<size_t>(n));
                for (int64_t k = 0; k < n; k++) pick[size_t(k)] = mem[size_t(draws[size_t(int64_t(q) * n + k)])];
                boots[size_t(q)] = stack_of(s, pick);
            }
            auto put = [&](std::vector<double>& dst, size_t at, double value, auto get) {
                std::vector<double> v(static_cast<size_t>(n_boot));
                for (int q = 0; q < n_boot; q++) v[size_t(q)] = get(boots[size_t(q)]);
                const auto bnd = band(v);
                dst[at * 3] = value;
                dst[at * 3 + 1] = bnd[0];
                dst[at * 3 + 2] = bnd[1];
            };
            for (size_t j = 0; j < nx; j++) {
                put(st_matter, b * nx + j, full.matter[j], [&](const StackValues& sv) { return sv.matter[j]; });
                for (size_t m = 0; m < NM; m++) {
                    put(st_halo, (b * NM + m) * nx + j, full.halo[m * nx + j], [&](const StackValues& sv) { return sv.halo[m * nx + j]; });
                    put(st_bias, (b * NM + m) * nx + j, full.bias[m * nx + j], [&](const StackValues& sv) { return sv.bias[m * nx + j]; });
                }
            }
            for (size_t m = 0; m < NM; m++) put(st_fit, b * NM + m, full.fit[m], [&](const StackValues& sv) { return sv.fit[m]; });
        }

        clock.mark("stacks");
        // the table
        TableWriter tw(out);
        tw.attr("format", "lamina-void-halos-1");
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("sample", sample);
        tw.attr("radius", radius);
        tw.attr("definition", definition);
        tw.attr("distinct", !keep_overlaps);
        tw.attr("sigma_mpc", cr.sigma_mpc);
        tw.attr("box_mpc", box);
        tw.attr("redshift", in.redshift);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("snap", snap);
        tw.attr("sim", in.sim.empty() ? sim_root.filename().generic_string() : in.sim);
        tw.attr("halo_source", hs.source);
        tw.attr("halo_origin", hs.origin);
        tw.attr("halos", hs.kind);
        tw.attr("mass", hs.mass);
        tw.attr("hubble", hs.hubble);
        tw.attr("particle_mass_msun", mp);
        tw.attr("min_particles", min_particles);
        tw.attr("n_halos_read", int64_t(hs.size()));
        tw.attr("n_halos", int64_t(kept.size()));
        tw.attr("groups_without_central", hs.n_groups_without_central);
        tw.attr("n_sample", n_sample);
        tw.attr("n_no_radius", n_sample - n_with);
        tw.attr("n_overlapping", n_overlapping);
        tw.attr("n_wrap", n_wrap);
        tw.attr("n_voids", int64_t(nv));
        tw.attr("x_max", x_max);
        tw.attr("fit_x", fit_x);
        tw.attr("bias_min_delta", bias_min_delta);
        tw.attr("hmf_x", hmf_x);
        tw.attr("hmf_radius", hmf_radius);
        tw.attr("n_hmf_radius", n_hmf_radius);
        tw.attr("union_volume_mpc3", union_volume);
        tw.attr("box_volume_mpc3", v_box);
        tw.attr("density_grid_n", ng);
        tw.attr("density_coarsen", int64_t(kp));
        tw.attr("randoms", int64_t(randoms));
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.f64("x_edges", x_edges);
        tw.f64("x_mid", s.x_mid);
        tw.f64("mass_edges", mass_edges);
        tw.i64("box_count", n_box);
        tw.f64("nbar_mpc3", nbar);
        tw.f64("edges", edges);
        tw.f64("default_edges", default_edges);
        tw.i64("size_count", size_count);
        // per void
        std::vector<int64_t> vidx(rows.begin(), rows.end());
        std::vector<double> rv(nv), re(nv), dc(nv), cen(nv * 3);
        for (size_t v = 0; v < nv; v++) {
            rv[v] = r_v_all[rows[v]];
            re[v] = r_eff_all[rows[v]];
            dc[v] = double(cat.delta_values[rows[v]]);
            for (int a = 0; a < 3; a++) cen[v * 3 + size_t(a)] = centre[v][size_t(a)];
        }
        tw.i64("index", vidx);
        tw.f64("r_mpc", R);
        tw.f64("r_v_mpc", rv);
        tw.f64("r_eff_mpc", re);
        tw.f64("r_hmf_mpc", RH);                     // the mass function's radius (NaN: none, or too large)
        tw.f64("delta_c", dc);
        tw.f64("centre_mpc", cen, {hsize_t(nv), 3});
        tw.i64("size_bin", size_bin);
        tw.i64("shell_counts", s.counts, {hsize_t(nv), hsize_t(nx), hsize_t(NM)});
        tw.f64("shell_expected", s.expected, {hsize_t(nv), hsize_t(nx), hsize_t(NM)});
        tw.f64("shell_matter_sum", s.msum, {hsize_t(nv), hsize_t(nx)});
        tw.i64("shell_matter_cells", s.mcells, {hsize_t(nv), hsize_t(nx)});
        tw.f64("census_x", census);
        tw.i64("census_counts", census_counts, {hsize_t(nv), hsize_t(ncx), hsize_t(NM)});
        tw.f64("census_expected", census_expected, {hsize_t(nv), hsize_t(ncx), hsize_t(NM)});
        if (randoms > 0)
            tw.i64("random_counts", random_counts, {hsize_t(nv), hsize_t(randoms), hsize_t(ncx), hsize_t(NM)});
        tw.f64("max_mass_msun", max_mass);
        tw.f64("max_mass_x", max_mass_x);
        tw.i64("max_mass_id", max_mass_id);
        tw.f64("massive_msun", massive);
        tw.f64("nearest_massive_x", nearest_massive, {hsize_t(nv), hsize_t(nthr)});
        // the figures' legend shares: spheres with no halo (voids, random spheres) per census radius and mass bin, and
        // voids whose nearest halo above each --massive mass lies within 2 R (NaN without voids)
        {
            const double nan = std::nan("");
            std::vector<double> empty(ncx * NM, nan), rempty(ncx * NM, nan), within2(nthr, nan);
            for (size_t c = 0; c < ncx && nv > 0; c++)
                for (size_t m = 0; m < NM; m++) {
                    size_t e = 0;
                    for (size_t v = 0; v < nv; v++) e += census_counts[(v * ncx + c) * NM + m] == 0;
                    empty[c * NM + m] = double(e) / double(nv);
                    if (randoms > 0) {
                        size_t r = 0;
                        for (size_t q = 0; q < nv * size_t(randoms); q++) r += random_counts[(q * ncx + c) * NM + m] == 0;
                        rempty[c * NM + m] = double(r) / double(nv * size_t(randoms));
                    }
                }
            for (size_t k = 0; k < nthr && nv > 0; k++) {
                size_t w = 0;
                for (size_t v = 0; v < nv; v++) w += nearest_massive[v * nthr + k] <= 2.0;
                within2[k] = double(w) / double(nv);
            }
            tw.f64("census_empty_fraction", empty, {hsize_t(ncx), hsize_t(NM)});
            if (randoms > 0) tw.f64("random_empty_fraction", rempty, {hsize_t(ncx), hsize_t(NM)});
            tw.f64("nearest_massive_within2", within2);
        }
        // the stacks: (size bins + all, mass bins + all, shells, [value, lo, hi])
        tw.f64("stack_halo", st_halo, {hsize_t(nrow), hsize_t(NM), hsize_t(nx), 3});
        tw.f64("stack_matter", st_matter, {hsize_t(nrow), hsize_t(nx), 3});
        tw.f64("stack_bias", st_bias, {hsize_t(nrow), hsize_t(NM), hsize_t(nx), 3});
        tw.f64("stack_bias_fit", st_fit, {hsize_t(nrow), hsize_t(NM), 3});
        // the mass function
        tw.f64("hmf_log10_edges", hmf_edges);
        tw.i64("hmf_box_count", hmf_box);
        tw.i64("hmf_void_count", hmf_void);
        // per halo
        std::vector<int64_t> hid, hn;
        std::vector<double> hm;
        std::vector<float> hp;
        for (size_t i : kept) {
            hid.push_back(hs.id[i]);
            hn.push_back(hs.n_particles[i]);
            hm.push_back(hs.mass_msun[i]);
            for (double x : hs.pos_mpc[i]) hp.push_back(float(x));
        }
        tw.i64("halo_id", hid);
        tw.i64("halo_n_particles", hn);
        tw.f64("halo_mass_msun", hm);
        tw.f32("halo_pos_mpc", hp, {hsize_t(kept.size()), 3});
        tw.i64("halo_void", halo_void);
        tw.f64("halo_x", halo_x);
        tw.f64("halo_x_hmf", halo_xh);
        tw.close();
        int64_t in_hmf = 0;
        for (int64_t c : hmf_void) in_hmf += c;
        say("lamina void-halos: " + std::to_string(nv) + " " + (keep_overlaps ? "" : "distinct ") + sample + " voids (" +
            std::to_string(n_sample - n_with) + " without that radius, " + std::to_string(n_overlapping) +
            " overlapping a deeper one, " + std::to_string(n_wrap) + " too large for the box at " + fmt_g(x_out) +
            " R); " + std::to_string(in_hmf) + " halos within " + fmt_g(hmf_x) + " R_" + hmf_radius + " of a void (" +
            fmt_g(100.0 * union_volume / v_box, 3) + "% of the volume) -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina void-halos: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
