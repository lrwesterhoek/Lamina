// lamina halo-assembly: how the halos of one output were assembled, against where they sit now: distance to the
// nearest void in units of its radius (r / R_v) and the cosmic-web class at the halo. Per halo, from its SubLink main
// branch: the formation redshift z_f (the branch's mass first falls below --formation-fraction of today's, interpolated
// in ln a), the accretion rate Gamma = d ln M / d ln a over the last --accretion-dlna (Diemer & Kravtsov 2014's
// z = 0.5 -> 0 for the default ln 1.5), the major and minor mergers since --merger-z (maxpast ratios as lamina halos)
// and the redshift of the last major merger. The web class is the tidal one (Hahn et al. 2007: the eigenvalues of the
// smoothed contrast's tidal tensor above --lambda-th; 0 void .. 3 knot) or the collapse class of a --ps-caustics run.
// Because all of these depend strongly on mass, each halo's z_f and Gamma are also ranked among the halos of nearly
// the same mass (--rank-dex wide bins) and its major mergers compared with the mean at its mass: an environment
// effect at fixed mass (assembly bias) shows as a median rank away from 0.5 or a merger ratio away from 1. Stacked
// per mass bin (and over all) in bins of r / R_v and per web class, with bootstrap 16/84% bands over the halos; the
// median mass history M(z) / M0 per bin besides. One HDF5 table (-o); plot_halo_assembly.py draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid_input.h"
#include "groupcat.h"
#include "halo_branches.h"
#include "halo_env.h"
#include "halocat.h"
#include "npstats.h"
#include "spectral.h"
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

const double kNan = std::numeric_limits<double>::quiet_NaN();

bool increasing(const std::vector<double>& v, size_t at_least) {
    if (v.size() < at_least) return false;
    for (size_t i = 0; i + 1 < v.size(); i++)
        if (!(v[i + 1] > v[i])) return false;
    return true;
}

// the median of the finite values (NaN without any)
double finite_median(const std::vector<double>& all, const std::vector<size_t>& idx) {
    std::vector<double> v;
    v.reserve(idx.size());
    for (size_t i : idx)
        if (std::isfinite(all[i])) v.push_back(all[i]);
    if (v.empty()) return kNan;
    return np_median(v);
}

// 16/84% of the finite values (NaN when fewer than two)
std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {kNan, kNan};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

// the within-bin rank (0..1, ties averaged, (rank + 0.5) / n) of each finite value among the halos of its mass bin
std::vector<double> ranks_at_fixed_mass(const std::vector<double>& value, const std::vector<int64_t>& narrow) {
    std::vector<double> out(value.size(), kNan);
    std::map<int64_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < value.size(); i++)
        if (narrow[i] != std::numeric_limits<int64_t>::min() && std::isfinite(value[i])) groups[narrow[i]].push_back(i);
    for (auto& [bin, idx] : groups) {
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return value[a] < value[b] || (value[a] == value[b] && a < b); });
        const double n = double(idx.size());
        for (size_t s = 0; s < idx.size();) {
            size_t e = s;
            while (e + 1 < idx.size() && value[idx[e + 1]] == value[idx[s]]) e++;
            const double r = (0.5 * double(s + e) + 0.5) / n;
            for (size_t t = s; t <= e; t++) out[idx[t]] = r;
            s = e + 1;
        }
    }
    return out;
}

// The statistics of one set of halos (repeats allowed, as a bootstrap draws them).
constexpr int kStats = 6;
const char* const kStatNames[kStats] = {"z_form", "gamma", "major_merger_rate", "rank_z_form", "rank_gamma",
                                        "major_merger_ratio"};
struct HaloValues {
    const std::vector<double>* zf;
    const std::vector<double>* gamma;
    const std::vector<double>* nmajor;
    const std::vector<double>* exposure;
    const std::vector<double>* rank_zf;
    const std::vector<double>* rank_gamma;
    const std::vector<double>* expected;
};
std::array<double, kStats> stats_of(const HaloValues& h, const std::vector<size_t>& idx) {
    std::array<double, kStats> s;
    s[0] = finite_median(*h.zf, idx);
    s[1] = finite_median(*h.gamma, idx);
    double nm = 0, ex = 0, xp = 0;
    for (size_t i : idx)
        if ((*h.exposure)[i] > 0) {
            nm += (*h.nmajor)[i];
            ex += (*h.exposure)[i];
            xp += (*h.expected)[i];
        }
    s[2] = ex > 0 ? nm / ex : kNan;
    s[3] = finite_median(*h.rank_zf, idx);
    s[4] = finite_median(*h.rank_gamma, idx);
    s[5] = xp > 0 ? nm / xp : kNan;
    return s;
}

}  // namespace

int run_halo_assembly(int argc, char** argv) {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing", web = "tidal";
    double box_mpc = 0, formation_fraction = 0.5, accretion_dlna = std::log(1.5), major_ratio = 0.25, minor_ratio = 0.1,
           merger_z = 2.0, web_smooth_mpc = 3.0, lambda_th = 0.0, rank_dex = 0.2;
    int n_boot = 200, min_count = 10, threads = 0;
    int64_t min_particles = 100;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> mass_edges, x_edges{0, 0.5, 1, 1.5, 2, 3, 5};
    HaloRequest hr;
    hr.kind = "centrals";
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina halo-assembly <output> -o <table.h5> [options]\n\n"
        "How the halos of one output were assembled against where they sit: per halo from its SubLink main branch the "
        "formation redshift, the accretion rate Gamma = dlnM/dlna, the major and minor mergers since --merger-z and "
        "the last major merger; per halo the nearest void's distance in its radius (r / R_v) and the web class at the "
        "halo (tidal, or a --ps-caustics run's collapse class). The same at fixed mass: z_f and Gamma ranked among "
        "halos of nearly the same mass, the major mergers against the mean at that mass. Stacked per mass bin in bins "
        "of r / R_v and per web class with bootstrap bands, and the median mass history per bin. <output> is a "
        "snapshot folder (snapdir_NNN of a simulation), its grid set's root or its density file; the void catalogue "
        "is reused or built (lamina voids); the merger trees are the simulation's.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("halo-source", po::value(&hr.source), "where the halos of the snapshot come from: auto (default: the group catalogue when the snapshot has one, else the merger trees), catalogue or trees")
        ("halos", po::value(&hr.kind), "centrals (default: each FoF group's central subhalo), groups (the same branches, the groups' masses and lengths) or subhalos (all, satellites too)")
        ("mass", po::value(&hr.mass), "the halo mass: m200c (default for centrals and groups), m200m, fof, or subhalo (default for subhalos)")
        ("min-particles", po::value(&min_particles), "halos with fewer particles are left out (default 100)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the halo-mass bins in Msun, the last bin open (default: 1, 10 and 100 times the --min-particles mass)")
        ("trees-dir", po::value(&hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("formation-fraction", po::value(&formation_fraction), "z_f is where the main branch's mass first falls below this fraction of today's (default 0.5)")
        ("accretion-dlna", po::value(&accretion_dlna), "Gamma = dlnM/dlna over this step in ln a back from the snapshot (default ln 1.5 = 0.405: z = 0.5 -> 0)")
        ("major-ratio", po::value(&major_ratio), "a merger is major from this secondary/main mass ratio on (default 0.25)")
        ("minor-ratio", po::value(&minor_ratio), "and minor from this ratio up to the major one (default 0.1)")
        ("merger-z", po::value(&merger_z), "mergers are counted back to this redshift (default 2)")
        ("web", po::value(&web), "the web class at each halo: tidal (default: the tidal tensor of the smoothed density), caustic (the collapse class of a --ps-caustics run's caustic_class grid) or none")
        ("web-smooth-mpc", po::value(&web_smooth_mpc), "the tidal web's Gaussian smoothing in Mpc (default 3, about Hahn et al. 2007's 2.1 Mpc/h)")
        ("lambda-th", po::value(&lambda_th), "the tidal web's eigenvalue threshold (default 0)")
        ("x-edges", po::value(&x_edges)->multitoken(), "edges of the r / R_v bins, the last bin open (default 0 0.5 1 1.5 2 3 5)")
        ("rank-dex", po::value(&rank_dex), "width in dex of the mass bins the fixed-mass ranks are taken in (default 0.2)")
        ("sample", po::value(&sample), "resolved (default): the well-resolved voids; deep: those also deeper than the deep-void threshold")
        ("radius", po::value(&radius), "the void radius r / R is in: r_v (default) or r_eff")
        ("definition", po::value(&definition), "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "every void of the sample, not only the distinct ones")
        ("n-boot", po::value(&n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&min_count), "halos a bin needs for its statistics (default 10)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("halo-assembly", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    auto refuse = [](const std::string& why) {
        say("lamina halo-assembly: " + why);
        return 2;
    };
    if (path.empty() || out.empty()) return refuse("give the output and -o <table.h5> ('lamina halo-assembly --help')");
    if (hr.mass.empty() && hr.kind == "centrals") hr.mass = "m200c";
    if (const std::string p = halo_request_problem(hr); !p.empty()) return refuse(p);
    if (sample != "resolved" && sample != "deep") return refuse("--sample must be resolved or deep");
    if (radius != "r_v" && radius != "r_eff") return refuse("--radius must be r_v or r_eff");
    if (definition != "crossing" && definition != "delta08" && definition != "ridge")
        return refuse("--definition must be crossing, delta08 or ridge");
    if (web != "tidal" && web != "caustic" && web != "none") return refuse("--web must be tidal, caustic or none");
    if (o.smooth_mpc > 0 && o.smooth_cells > 0) return refuse("give --smooth-mpc or --smooth-cells, not both");
    if (!(formation_fraction > 0 && formation_fraction < 1)) return refuse("--formation-fraction must lie between 0 and 1");
    if (!(accretion_dlna > 0)) return refuse("--accretion-dlna must be positive");
    if (!(minor_ratio > 0) || !(major_ratio >= minor_ratio)) return refuse("--minor-ratio must be positive and at most --major-ratio");
    if (!(web_smooth_mpc >= 0) || !(rank_dex > 0)) return refuse("--web-smooth-mpc must be at least 0 and --rank-dex positive");
    if (!increasing(x_edges, 1) || !(x_edges[0] >= 0)) return refuse("--x-edges takes increasing radii from 0 on");
    if (min_particles < 1 || n_boot < 1 || min_count < 1) return refuse("--min-particles, --n-boot and --min-count must be at least 1");
    if (!mass_edges.empty() && (!increasing(mass_edges, 1) || !(mass_edges[0] > 0)))
        return refuse("--mass-edges takes increasing positive masses in Msun");
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator;
    hr.want_subfind = true;
    h5::quiet();
    try {
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic) {
            say("lamina halo-assembly: " + in.root + ": the halos need a periodic 3D box of grids");
            return 1;
        }
        const SnapshotOf so = snapshot_of(in, "lamina halo-assembly");
        HaloSet hs;
        try {
            hs = read_halos(so.sim_root, so.snap, hr);
        } catch (const std::exception& e) {
            say("lamina halo-assembly: snapshot " + so.snap_s + ": " + e.what());
            return 1;
        }
        const double box = in.full_box_mpc;
        if (std::fabs(hs.box_mpc - box) > 1e-4 * box) {
            say("lamina halo-assembly: the halos' box (" + fmt_g(hs.box_mpc) + " Mpc) is not the grids' (" + fmt_g(box) + " Mpc)");
            return 1;
        }
        std::vector<size_t> kept;
        int64_t no_central = 0;
        for (size_t i = 0; i < hs.size(); i++) {
            if (hs.n_particles[i] < min_particles) continue;
            if (hs.subfind[i] < 0) {
                no_central++;
                continue;
            }
            kept.push_back(i);
        }
        const size_t nh = kept.size();
        const double mp = hs.particle_mass_msun;
        if (mass_edges.empty()) {
            if (!(mp > 0)) {
                say("lamina halo-assembly: no particle mass to set the mass bins from; give --mass-edges");
                return 1;
            }
            for (double f : {1.0, 10.0, 100.0}) mass_edges.push_back(f * double(min_particles) * mp);
        }
        say("lamina halo-assembly: snapshot " + so.snap_s + ": " + std::to_string(nh) + " of " + std::to_string(hs.size()) +
            " " + hs.kind + " (" + hs.source + ") with at least " + std::to_string(min_particles) + " particles" +
            (no_central ? " (" + std::to_string(no_central) + " groups without a central left out)" : std::string()));
        if (nh == 0) {
            say("lamina halo-assembly: no halo is left");
            return 1;
        }
        std::vector<std::array<double, 3>> hpos(nh);
        std::vector<double> hmass(nh);
        std::vector<int64_t> hsub(nh);
        for (size_t q = 0; q < nh; q++) {
            hpos[q] = hs.pos_mpc[kept[q]];
            hmass[q] = hs.mass_msun[kept[q]];
            hsub[q] = hs.subfind[kept[q]];
        }

        // the branches
        const std::string tree_dir = hr.trees_dir.empty() ? SubLinkTrees::find_dir(so.sim_root.generic_string()) : hr.trees_dir;
        const SubLinkTrees trees(tree_dir);
        const std::map<int64_t, double> ztab = redshift_table(so.sim_root);
        double z0 = in.redshift;
        if (!std::isfinite(z0)) {
            const auto it = ztab.find(so.snap);
            if (it == ztab.end()) {
                say("lamina halo-assembly: no redshift of snapshot " + so.snap_s);
                return 1;
            }
            z0 = it->second;
        }
        if (!(merger_z > z0)) {
            say("lamina halo-assembly: --merger-z (" + fmt_g(merger_z) + ") must lie beyond the snapshot's redshift (" + fmt_g(z0, 4) + ")");
            return 1;
        }
        const BranchSet br = walk_branches(trees, so.snap, hsub, minor_ratio);
        auto z_of = [&](int64_t s) {
            if (s == so.snap) return z0;
            const auto it = ztab.find(s);
            return it != ztab.end() ? it->second : kNan;
        };
        const double lna0 = -std::log1p(z0);
        std::vector<double> zf(nh, kNan), gamma(nh, kNan), nmajor(nh, kNan), nminor(nh, kNan), zlast(nh, kNan),
            exposure(nh, 0.0);
        std::vector<uint8_t> censored(nh, 0), found(nh, 0);
        std::vector<int64_t> blen(nh, 0);
        std::set<int64_t> snapset;
        for (size_t q = 0; q < nh; q++)
            for (int64_t s : br.snap[q]) snapset.insert(s);
        const std::vector<int64_t> snaps(snapset.rbegin(), snapset.rend());   // late to early
        const size_t ns = snaps.size();
        std::vector<double> snap_z(ns);
        for (size_t k = 0; k < ns; k++) snap_z[k] = z_of(snaps[k]);
        std::vector<float> mah(nh * ns, NAN);
        int64_t no_redshift = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : no_redshift)
        for (size_t q = 0; q < nh; q++) {
            if (!br.found[q]) continue;
            found[q] = 1;
            const auto& s = br.snap[q];
            const auto& m = br.mass[q];
            const size_t L = s.size();
            blen[q] = int64_t(L);
            std::vector<double> lna(L);
            bool ok = true;
            for (size_t k = 0; k < L; k++) {
                const double z = z_of(s[k]);
                ok = ok && std::isfinite(z);
                lna[k] = -std::log1p(z);
            }
            if (!ok) {
                no_redshift++;
                continue;
            }
            const double m0 = m[0];
            // formation: the first snapshot back where M < f M0, interpolated in ln a with the one after it
            if (m0 > 0) {
                const double target = formation_fraction * m0;
                size_t k = 1;
                while (k < L && !(m[k] < target)) k++;
                if (k < L) {
                    const double t = (m[k - 1] - target) / (m[k - 1] - m[k]);
                    zf[q] = std::expm1(-(lna[k - 1] + t * (lna[k] - lna[k - 1])));
                } else {
                    censored[q] = 1;                   // a lower limit: the branch ends first
                    zf[q] = std::expm1(-lna[L - 1]);
                }
                // accretion over the last accretion_dlna in ln a (log mass interpolated in ln a)
                gamma[q] = accretion_rate(lna, m, lna0, accretion_dlna);
                // the mass history on the common snapshots: interpolated in ln a inside the branch, 0 before it
                size_t at = 0;
                for (size_t c = 0; c < ns; c++) {
                    if (snaps[c] > s[0]) continue;
                    const double zl = -std::log1p(snap_z[c]);
                    while (at + 1 < L && lna[at + 1] >= zl) at++;
                    double v;
                    if (snaps[c] < s[L - 1]) v = 0.0;
                    else if (lna[at] == zl || at + 1 >= L) v = m[at] / m0;
                    else {
                        const double t = (lna[at] - zl) / (lna[at] - lna[at + 1]);
                        v = (m[at] + t * (m[at + 1] - m[at])) / m0;
                    }
                    mah[q * ns + c] = float(v);
                }
            }
            // mergers back to merger_z
            double z_end = std::expm1(-lna[L - 1]);
            exposure[q] = std::max(0.0, std::min(merger_z, z_end) - z0);
            double na = 0, ni = 0;
            const double z_cut = merger_z + 1e-9 * (1.0 + merger_z);   // a snapshot at merger_z (its z read back from ln a)
            for (const BranchMerger& e : br.mergers[q]) {
                const double z = z_of(e.snap);
                if (!(z <= z_cut)) continue;
                if (e.ratio >= major_ratio) {
                    na++;
                    if (!(zlast[q] <= z)) zlast[q] = z;
                } else {
                    ni++;
                }
            }
            nmajor[q] = na;
            nminor[q] = ni;
        }
        int64_t n_found = 0, n_censored = 0;
        for (size_t q = 0; q < nh; q++) {
            n_found += found[q];
            n_censored += censored[q];
        }
        say("lamina halo-assembly: " + std::to_string(n_found) + " of " + std::to_string(nh) + " halos in the trees (" +
            tree_dir + "); " + std::to_string(n_censored) + " branches end before the formation mass (z_f a lower limit)" +
            (no_redshift ? "; " + std::to_string(no_redshift) + " without redshifts" : std::string()));

        // the voids and each halo's nearest one
        CatalogueResult cr;
        try {
            cr = catalogue_for(in, o, "lamina halo-assembly", say);
        } catch (const CatalogueRefused& e) {
            say(std::string("lamina halo-assembly: ") + e.what());
            return 1;
        }
        // the nearest-void distance needs no room around a void (the minimum image holds to half the box): only voids
        // wider than half the box are left out
        const VoidSpheres vs = void_spheres(cr.cat, box, sample, radius, definition, keep_overlaps, 1.0);
        std::vector<int64_t> near_idx;
        std::vector<double> near_x;
        nearest_voids(vs, hpos, box, near_idx, near_x);
        std::vector<int64_t> halo_void(nh, -1);
        for (size_t q = 0; q < nh; q++)
            if (near_idx[q] >= 0) halo_void[q] = int64_t(vs.rows[size_t(near_idx[q])]);
        // the underdense interiors: the same voids' spheres of R_v where the mean density inside reaches 0.2 of the
        // cosmic mean (delta08); r < R there is inside a void, where r < R_v (crossing) also takes in the walls
        std::vector<int64_t> interior_idx;
        std::vector<double> interior_x;
        nearest_voids(void_spheres(cr.cat, box, sample, "r_v", "delta08", keep_overlaps, 1.0), hpos, box, interior_idx,
                      interior_x);
        say("lamina halo-assembly: " + std::to_string(vs.rows.size()) + " voids (" + sample + ", " +
            (keep_overlaps ? "all" : "distinct") + (vs.n_wrap ? ", " + std::to_string(vs.n_wrap) + " wider than half the box" : std::string()) + ")");

        // the web class at each halo
        std::vector<int8_t> wclass(nh, -1);
        std::vector<double> tidal_ev;
        int64_t web_coarsen = 0, web_grid = 0;
        if (web == "tidal") {
            const int kp = blocks_that_fit(in, o, 24.0);
            if (!kp) {
                say("lamina halo-assembly: " + in.root + ": the tidal web does not fit in 60% of the RAM; give --memory-gb or --web none");
                return 1;
            }
            Grid<float> den = read_density(in, kp);
            web_coarsen = kp;
            web_grid = den.n0;
            const TidalFrame tf = tidal_at(den, box, web_smooth_mpc, hpos);
            tidal_ev = tf.ev;
            for (size_t q = 0; q < nh; q++) wclass[q] = int8_t(web_class(&tf.ev[q * 3], lambda_th));
        } else if (web == "caustic") {
            const fs::path root(in.root);
            const FieldSet fset(root.parent_path().generic_string(), in.method.empty() ? estimator : in.method, true,
                                root.filename().generic_string() + ".");
            if (!fset.has("caustic_class")) {
                say("lamina halo-assembly: no caustic_class grid in " + fset.snapdir + " (a --ps-caustics run writes one); use --web tidal");
                return 1;
            }
            const int64_t n = fset.grid_n();
            web_grid = n;
            web_coarsen = 1;
            const std::vector<float> cc = fset.load_as<float>("caustic_class");
            for (size_t q = 0; q < nh; q++) {
                int64_t c[3];
                for (int a = 0; a < 3; a++) {
                    double f = std::fmod(hpos[q][size_t(a)] / box, 1.0);
                    if (f < 0) f += 1.0;
                    c[a] = std::min<int64_t>(n - 1, int64_t(f * double(n)));
                }
                const double x = std::nearbyint(double(cc[size_t((c[0] * n + c[1]) * n + c[2])]));
                const int64_t bits = std::isfinite(x) && std::fabs(x) < 2147483648.0 ? int64_t(x) : 0;
                int k = 0;                                // none and k = 0: void; k = 1 sheet, 2 line, 3 node
                for (int j = 1; j < 4; j++)
                    if (bits & (int64_t(1) << (2 + j))) k = j;
                wclass[q] = int8_t(k);
            }
        }

        // mass bins, and the narrow ones of the fixed-mass ranks
        const size_t nmb = mass_edges.size(), NM = nmb + 1;
        std::vector<int64_t> mbin(nh, -1), narrow(nh, std::numeric_limits<int64_t>::min());
        for (size_t q = 0; q < nh; q++) {
            const double m = hmass[q];
            if (m >= mass_edges[0])
                mbin[q] = int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), m) - mass_edges.begin()) - 1;
            if (m > 0) narrow[q] = int64_t(std::floor(std::log10(m) / rank_dex));
        }
        const std::vector<double> rank_zf = ranks_at_fixed_mass(zf, narrow), rank_gamma = ranks_at_fixed_mass(gamma, narrow);
        std::vector<double> expected(nh, kNan);
        {
            std::map<int64_t, std::pair<double, double>> rate;   // narrow bin -> (mergers, exposure)
            for (size_t q = 0; q < nh; q++)
                if (narrow[q] != std::numeric_limits<int64_t>::min() && exposure[q] > 0 && std::isfinite(nmajor[q])) {
                    rate[narrow[q]].first += nmajor[q];
                    rate[narrow[q]].second += exposure[q];
                }
            for (size_t q = 0; q < nh; q++) {
                const auto it = rate.find(narrow[q]);
                if (it != rate.end() && it->second.second > 0 && exposure[q] > 0)
                    expected[q] = it->second.first / it->second.second * exposure[q];
            }
        }

        // the stacks: (mass bins + all) x (r / R_v bins | web classes), with bootstrap bands over the halos
        const size_t nx = x_edges.size();       // [e_0, e_1) .. [e_last, inf)
        std::vector<int64_t> xbin(nh, -1);
        for (size_t q = 0; q < nh; q++) {
            const double x = near_x[q];
            if (!(x >= x_edges[0])) continue;
            xbin[q] = int64_t(std::upper_bound(x_edges.begin(), x_edges.end(), x) - x_edges.begin()) - 1;
        }
        const HaloValues hv{&zf, &gamma, &nmajor, &exposure, &rank_zf, &rank_gamma, &expected};
        auto members = [&](size_t row, const std::vector<int64_t>& group, size_t g) {
            std::vector<size_t> m;
            for (size_t q = 0; q < nh; q++)
                if (found[q] && group[q] == int64_t(g) && (row == nmb || mbin[q] == int64_t(row))) m.push_back(q);
            return m;
        };
        std::vector<int64_t> wgroup(nh);
        for (size_t q = 0; q < nh; q++) wgroup[q] = wclass[q];
        const size_t nw = web == "none" ? 0 : 4;
        std::vector<int64_t> count_x(NM * nx, 0), count_w(NM * 4, 0);
        std::vector<double> stat_x(NM * nx * kStats * 3, kNan), stat_w(NM * 4 * kStats * 3, kNan);
        std::vector<float> mah_x(NM * nx * ns, NAN), mah_w(NM * 4 * ns, NAN), mah_all(NM * ns, NAN);
        NumpyRng rng(seed);
        auto stack = [&](const std::vector<size_t>& mem, double* dst) {
            const std::array<double, kStats> full = stats_of(hv, mem);
            const int64_t n = int64_t(mem.size());
            std::vector<int64_t> draws;
            rng.below(n, int64_t(n_boot) * n, draws);
            std::vector<std::array<double, kStats>> boots(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
            for (int b = 0; b < n_boot; b++) {
                std::vector<size_t> pick(static_cast<size_t>(n));
                for (int64_t k = 0; k < n; k++) pick[size_t(k)] = mem[size_t(draws[size_t(int64_t(b) * n + k)])];
                boots[size_t(b)] = stats_of(hv, pick);
            }
            for (int s = 0; s < kStats; s++) {
                std::vector<double> v(static_cast<size_t>(n_boot));
                for (int b = 0; b < n_boot; b++) v[size_t(b)] = boots[size_t(b)][size_t(s)];
                const auto bd = band(v);
                dst[s * 3] = full[size_t(s)];
                dst[s * 3 + 1] = bd[0];
                dst[s * 3 + 2] = bd[1];
            }
        };
        auto history = [&](const std::vector<size_t>& mem, float* dst) {
            for (size_t c = 0; c < ns; c++) {
                std::vector<double> v;
                for (size_t q : mem)
                    if (std::isfinite(mah[q * ns + c])) v.push_back(double(mah[q * ns + c]));
                if (int64_t(v.size()) >= min_count) dst[c] = float(np_median(v));
            }
        };
        for (size_t row = 0; row < NM; row++) {
            for (size_t g = 0; g < nx; g++) {
                const std::vector<size_t> mem = members(row, xbin, g);
                count_x[row * nx + g] = int64_t(mem.size());
                if (int64_t(mem.size()) < min_count) continue;
                stack(mem, &stat_x[(row * nx + g) * kStats * 3]);
                history(mem, &mah_x[(row * nx + g) * ns]);
            }
            for (size_t g = 0; g < nw; g++) {
                const std::vector<size_t> mem = members(row, wgroup, g);
                count_w[row * 4 + g] = int64_t(mem.size());
                if (int64_t(mem.size()) < min_count) continue;
                stack(mem, &stat_w[(row * 4 + g) * kStats * 3]);
                history(mem, &mah_w[(row * 4 + g) * ns]);
            }
            std::vector<size_t> mem;
            for (size_t q = 0; q < nh; q++)
                if (found[q] && (row == nmb || mbin[q] == int64_t(row))) mem.push_back(q);
            if (int64_t(mem.size()) >= min_count) history(mem, &mah_all[row * ns]);
        }

        // the table
        TableWriter tw(out);
        tw.attr("format", "lamina-halo-assembly-1");
        tw.attr("output", in.root);
        tw.attr("catalogue", cr.file);
        tw.attr("rules", o.python ? "python" : "default");
        tw.attr("sample", sample);
        tw.attr("radius", radius);
        tw.attr("definition", definition);
        tw.attr("distinct", !keep_overlaps);
        tw.attr("sigma_mpc", cr.sigma_mpc);
        tw.attr("box_mpc", box);
        tw.attr("redshift", z0);
        tw.attr("method", in.method);
        tw.attr("prefix", in.prefix);
        tw.attr("snap", so.snap);
        tw.attr("sim", in.sim.empty() ? so.sim_root.filename().generic_string() : in.sim);
        tw.attr("halo_source", hs.source);
        tw.attr("halo_origin", hs.origin);
        tw.attr("tree_dir", tree_dir);
        tw.attr("halos", hs.kind);
        tw.attr("mass", hs.mass);
        tw.attr("hubble", hs.hubble);
        tw.attr("particle_mass_msun", mp);
        tw.attr("min_particles", min_particles);
        tw.attr("n_halos_read", int64_t(hs.size()));
        tw.attr("n_halos", int64_t(nh));
        tw.attr("n_in_trees", n_found);
        tw.attr("n_censored", n_censored);
        tw.attr("groups_without_central", no_central);
        tw.attr("n_voids", int64_t(vs.rows.size()));
        tw.attr("n_void_sample", vs.n_sample);
        tw.attr("n_void_wrap", vs.n_wrap);
        tw.attr("formation_fraction", formation_fraction);
        tw.attr("accretion_dlna", accretion_dlna);
        tw.attr("major_ratio", major_ratio);
        tw.attr("minor_ratio", minor_ratio);
        tw.attr("merger_z", merger_z);
        tw.attr("web", web);
        tw.attr("web_smooth_mpc", web_smooth_mpc);
        tw.attr("lambda_th", lambda_th);
        tw.attr("web_grid_n", web_grid);
        tw.attr("web_coarsen", web_coarsen);
        tw.attr("rank_dex", rank_dex);
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.f64("x_edges", x_edges);
        tw.f64("mass_edges", mass_edges);
        tw.strings("stat_names", std::vector<std::string>(kStatNames, kStatNames + kStats));
        tw.strings("web_names", std::vector<std::string>(kWebNames, kWebNames + 4));
        tw.i64("mah_snaps", snaps);
        tw.f64("mah_redshift", snap_z);
        // per halo
        std::vector<int64_t> hid(nh), hn(nh), nmaj(nh), nmin(nh);
        std::vector<float> hp(nh * 3);
        for (size_t q = 0; q < nh; q++) {
            hid[q] = hs.id[kept[q]];
            hn[q] = hs.n_particles[kept[q]];
            nmaj[q] = std::isfinite(nmajor[q]) ? int64_t(nmajor[q]) : -1;
            nmin[q] = std::isfinite(nminor[q]) ? int64_t(nminor[q]) : -1;
            for (int a = 0; a < 3; a++) hp[q * 3 + size_t(a)] = float(hpos[q][size_t(a)]);
        }
        tw.i64("halo_id", hid);
        tw.i64("halo_subfind", hsub);
        tw.i64("halo_n_particles", hn);
        tw.f64("halo_mass_msun", hmass);
        tw.f32("halo_pos_mpc", hp, {hsize_t(nh), 3});
        tw.u8("halo_in_trees", found);
        tw.i64("branch_length", blen);
        tw.f64("z_form", zf);
        tw.u8("z_form_censored", censored);
        tw.f64("gamma", gamma);
        tw.i64("n_major", nmaj);
        tw.i64("n_minor", nmin);
        tw.f64("z_last_major", zlast);
        tw.f64("merger_exposure_dz", exposure);
        tw.f64("expected_major", expected);
        tw.f64("rank_z_form", rank_zf);
        tw.f64("rank_gamma", rank_gamma);
        tw.i64("halo_void", halo_void);
        tw.f64("halo_x", near_x);
        tw.f64("halo_x_interior", interior_x);
        tw.i8("web_class", wclass);
        if (!tidal_ev.empty()) tw.f64("tidal_eigenvalues", tidal_ev, {hsize_t(nh), 3});
        tw.f32("mass_history", mah, {hsize_t(nh), hsize_t(ns)});
        // the stacks
        tw.i64("count_x", count_x, {hsize_t(NM), hsize_t(nx)});
        tw.f64("stat_x", stat_x, {hsize_t(NM), hsize_t(nx), hsize_t(kStats), 3});
        tw.f32("mah_x", mah_x, {hsize_t(NM), hsize_t(nx), hsize_t(ns)});
        tw.f32("mah_all", mah_all, {hsize_t(NM), hsize_t(ns)});
        if (nw) {
            tw.i64("count_web", count_w, {hsize_t(NM), 4});
            tw.f64("stat_web", stat_w, {hsize_t(NM), 4, hsize_t(kStats), 3});
            tw.f32("mah_web", mah_w, {hsize_t(NM), 4, hsize_t(ns)});
        }
        tw.close();
        int64_t inside = 0, near = 0;
        for (double x : interior_x) inside += x < 1.0;
        for (double x : near_x) near += x < 1.0;
        say("lamina halo-assembly: " + std::to_string(nh) + " halos, " + std::to_string(inside) +
            " inside a void's underdense interior (r < R_v at mean density 0.2), " + std::to_string(near) + " within R_v (" +
            definition + "); web " + web + " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina halo-assembly: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
