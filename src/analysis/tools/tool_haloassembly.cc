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

#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../grids/grid_input.h"
#include "../halos/groupcat.h"
#include "../halos/halo_branches.h"
#include "../halos/halo_env.h"
#include "../halos/halocat.h"
#include "../base/npstats.h"
#include "../base/sample_stats.h"
#include "../grids/spectral.h"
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

const double kNan = std::numeric_limits<double>::quiet_NaN();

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

// what a person asks for
struct Options {
    std::string path, out, estimator, sample = "resolved", radius = "r_v", definition = "crossing", web = "tidal";
    double box_mpc = 0, formation_fraction = 0.5, accretion_dlna = std::log(1.5), major_ratio = 0.25, minor_ratio = 0.1,
           merger_z = 2.0, web_smooth_mpc = 3.0, lambda_th = 0.0, rank_dex = 0.2;
    int n_boot = 200, min_count = 10, threads = 0;
    int64_t min_particles = 100;
    uint64_t seed = 0;
    bool keep_overlaps = false;
    std::vector<double> mass_edges, x_edges{0, 0.5, 1, 1.5, 2, 3, 5};
    HaloRequest hr;
    CatalogueOptions cat;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina halo-assembly <output> -o <table.h5> [options]\n\n"
        "When the halos formed, how fast they grow and how they merged, against where they sit: the distance to the nearest "
        "void and the web class, also at fixed mass, stacked per mass bin. <output> is a grid set's root "
        "('<folder>/<prefix>'), its density file or a snapshot folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", with_default(o.out), "the table to write (HDF5)")
        ("halo-source", choice_of(o.hr.source, {"auto", "catalogue", "trees"}),
         "auto (default), catalogue (the group catalogue) or trees (the merger trees)")
        ("halos", choice_of(o.hr.kind, {"groups", "centrals", "subhalos"}),
         "centrals (default), groups or subhalos (satellites too)")
        ("mass", choice_of(o.hr.mass, {"m200c", "m200m", "fof", "subhalo"}),
         "m200c (default for centrals and groups), m200m, fof or subhalo (default for subhalos)")
        ("min-particles", with_default(o.min_particles), "halos with fewer particles are left out (default 100)")
        ("mass-edges", with_default(o.mass_edges), "lower edges of the mass bins in Msun, the last open (default: 1, 10, 100 x "
                                                   "--min-particles)")
        ("trees-dir", with_default(o.hr.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("formation-fraction", with_default(o.formation_fraction), "z_f: the main branch first falls below this fraction of "
                                                                   "today's mass (default 0.5)")
        ("accretion-dlna", with_default(o.accretion_dlna), "Gamma = dlnM/dlna over this step back in ln a (default 0.405: from "
                                                           "z = 0.5)")
        ("major-ratio", with_default(o.major_ratio), "a merger is major from this secondary/main mass ratio on (default 0.25)")
        ("minor-ratio", with_default(o.minor_ratio), "and minor from this ratio up to the major one (default 0.1)")
        ("merger-z", with_default(o.merger_z), "mergers are counted back to this redshift (default 2)")
        ("web", choice_of(o.web, {"tidal", "caustic", "none"}), "the web class: tidal (default), caustic (needs a "
                                                                "--ps-caustics run) or none")
        ("web-smooth-mpc", with_default(o.web_smooth_mpc), "the tidal web's smoothing in Mpc (default 3)")
        ("lambda-th", with_default(o.lambda_th), "the tidal web's eigenvalue threshold (default 0)")
        ("x-edges", with_default(o.x_edges), "edges of the r / R_v bins, the last open (default 0 0.5 1 1.5 2 3 5)")
        ("rank-dex", with_default(o.rank_dex), "width in dex of the mass bins of the fixed-mass ranks (default 0.2)")
        ("sample", choice_of(o.sample, {"resolved", "deep"}), "resolved (default) or deep (also below the deep-void threshold)")
        ("radius", choice_of(o.radius, {"r_v", "r_eff"}), "the void radius r / R is in: r_v (default) or r_eff")
        ("definition", choice_of(o.definition, {"crossing", "delta08", "ridge"}),
         "which R_v: crossing (default), delta08 or ridge")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "every void of the sample, not only the distinct ones")
        ("n-boot", with_default(o.n_boot), "bootstrap resamples over the halos (default 200)")
        ("seed", with_default(o.seed), "the bootstrap's random seed (default 0)")
        ("min-count", with_default(o.min_count), "halos a bin needs for its statistics (default 10)")
        ("threads", with_default(o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina halo-assembly --help')";
    if (const std::string p = halo_request_problem(o.hr); !p.empty()) return p;
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (!(o.formation_fraction > 0 && o.formation_fraction < 1)) return "--formation-fraction must lie between 0 and 1";
    if (!(o.accretion_dlna > 0)) return "--accretion-dlna must be positive";
    if (!(o.minor_ratio > 0) || !(o.major_ratio >= o.minor_ratio)) return "--minor-ratio must be positive and at most --major-ratio";
    if (!(o.web_smooth_mpc >= 0) || !(o.rank_dex > 0)) return "--web-smooth-mpc must be at least 0 and --rank-dex positive";
    if (!increasing(o.x_edges, 1) || !(o.x_edges[0] >= 0)) return "--x-edges takes increasing radii from 0 on";
    if (o.min_particles < 1 || o.n_boot < 1 || o.min_count < 1) return "--min-particles, --n-boot and --min-count must be at least 1";
    if (!o.mass_edges.empty() && (!increasing(o.mass_edges, 1) || !(o.mass_edges[0] > 0)))
        return "--mass-edges takes increasing positive masses in Msun";
    return "";
}

// the halos with enough particles
struct Halos {
    HaloSet hs;
    std::vector<size_t> kept;                              // rows of hs
    std::vector<std::array<double, 3>> pos;                // Mpc
    std::vector<double> mass, mass_edges;                  // Msun
    std::vector<int64_t> sub;                              // subhalo rows
    int64_t no_central = 0;
    size_t size() const { return kept.size(); }
};

Halos read_halos_of(const Options& o, const SnapshotOf& so, double box) {
    Halos h;
    h.hs = halos_at(so, o.hr, box);
    const HaloSet& hs = h.hs;
    for (size_t i = 0; i < hs.size(); i++) {
        if (hs.n_particles[i] < o.min_particles) continue;
        if (hs.subfind[i] < 0) {
            h.no_central++;
            continue;
        }
        h.kept.push_back(i);
    }
    h.mass_edges = mass_edges_of(hs, o.mass_edges, o.min_particles);
    say("lamina halo-assembly: snapshot " + so.snap_s + ": " + std::to_string(h.size()) + " of " + std::to_string(hs.size()) + " " +
        hs.kind + " (" + hs.source + ") with at least " + std::to_string(o.min_particles) + " particles" +
        (h.no_central ? " (" + std::to_string(h.no_central) + " groups without a central left out)" : std::string()));
    if (h.size() == 0) throw Refused("no halo is left");
    for (size_t i : h.kept) {
        h.pos.push_back(hs.pos_mpc[i]);
        h.mass.push_back(hs.mass_msun[i]);
        h.sub.push_back(hs.subfind[i]);
    }
    return h;
}

// the redshifts of the simulation's snapshots, the output's own from its grids where they say it
struct Times {
    std::map<int64_t, double> table;
    int64_t snap = -1;
    double z0 = 0;
    double z_of(int64_t s) const {
        if (s == snap) return z0;
        const auto it = table.find(s);
        return it != table.end() ? it->second : kNan;
    }
};

Times times_of(const OutputInput& in, const SnapshotOf& so) {
    Times t;
    t.table = redshift_table(so.sim_root);
    t.snap = so.snap;
    t.z0 = in.redshift;
    if (!std::isfinite(t.z0)) {
        const auto it = t.table.find(so.snap);
        if (it == t.table.end()) throw Refused("no redshift of snapshot " + so.snap_s);
        t.z0 = it->second;
    }
    return t;
}

// what the halos' main branches say
struct Assembly {
    std::vector<double> zf, gamma, nmajor, nminor, zlast, exposure;    // zlast: of the last major merger; exposure in dz
    std::vector<uint8_t> censored, found;                              // zf a lower limit; in the trees
    std::vector<int64_t> length;
    std::vector<int64_t> snaps;                                        // late to early
    std::vector<double> snap_z;
    std::vector<float> mah;                                            // (halos, snaps): M / M0
};

// Formation, accretion and the mass history of halo q, from its branch's masses m at the snapshots s (lna of their ln a).
void measure_growth(const Options& o, const std::vector<int64_t>& s, const std::vector<double>& m, const std::vector<double>& lna,
                    double lna0, size_t q, Assembly& as) {
    const size_t L = s.size(), ns = as.snaps.size();
    const double m0 = m[0];
    // formation: the first snapshot back where M < f M0, interpolated in ln a with the one after it
    const double target = o.formation_fraction * m0;
    size_t k = 1;
    while (k < L && !(m[k] < target)) k++;
    if (k < L) {
        const double t = (m[k - 1] - target) / (m[k - 1] - m[k]);
        as.zf[q] = std::expm1(-(lna[k - 1] + t * (lna[k] - lna[k - 1])));
    } else {
        as.censored[q] = 1;                   // a lower limit: the branch ends first
        as.zf[q] = std::expm1(-lna[L - 1]);
    }
    // accretion over the last accretion_dlna in ln a (log mass interpolated in ln a)
    as.gamma[q] = accretion_rate(lna, m, lna0, o.accretion_dlna);
    // the mass history on the common snapshots: interpolated in ln a inside the branch, 0 before it
    size_t at = 0;
    for (size_t c = 0; c < ns; c++) {
        if (as.snaps[c] > s[0]) continue;
        const double zl = -std::log1p(as.snap_z[c]);
        while (at + 1 < L && lna[at + 1] >= zl) at++;
        double v;
        if (as.snaps[c] < s[L - 1]) v = 0.0;
        else if (lna[at] == zl || at + 1 >= L) v = m[at] / m0;
        else {
            const double t = (lna[at] - zl) / (lna[at] - lna[at + 1]);
            v = (m[at] + t * (m[at + 1] - m[at])) / m0;
        }
        as.mah[q * ns + c] = float(v);
    }
}

// The mergers of halo q back to --merger-z.
void count_mergers(const Options& o, const std::vector<BranchMerger>& mergers, const Times& times, double z_end, size_t q, Assembly& as) {
    as.exposure[q] = std::max(0.0, std::min(o.merger_z, z_end) - times.z0);
    double na = 0, ni = 0;
    const double z_cut = o.merger_z + 1e-9 * (1.0 + o.merger_z);   // a snapshot at merger_z (its z read back from ln a)
    for (const BranchMerger& e : mergers) {
        const double z = times.z_of(e.snap);
        if (!(z <= z_cut)) continue;
        if (e.ratio >= o.major_ratio) {
            na++;
            if (!(as.zlast[q] <= z)) as.zlast[q] = z;
        } else {
            ni++;
        }
    }
    as.nmajor[q] = na;
    as.nminor[q] = ni;
}

int64_t set_flags(const std::vector<uint8_t>& f) { return int64_t(std::count(f.begin(), f.end(), uint8_t(1))); }

Assembly measure_assembly(const Options& o, const BranchSet& br, const Times& times, const std::string& tree_dir) {
    const size_t nh = br.found.size();
    Assembly as;
    for (auto* v : {&as.zf, &as.gamma, &as.nmajor, &as.nminor, &as.zlast}) v->assign(nh, kNan);
    as.exposure.assign(nh, 0.0);
    as.censored.assign(nh, 0);
    as.found.assign(nh, 0);
    as.length.assign(nh, 0);
    std::set<int64_t> snapset;
    for (size_t q = 0; q < nh; q++)
        for (int64_t s : br.snap[q]) snapset.insert(s);
    as.snaps.assign(snapset.rbegin(), snapset.rend());
    for (int64_t s : as.snaps) as.snap_z.push_back(times.z_of(s));
    as.mah.assign(nh * as.snaps.size(), NAN);
    const double lna0 = -std::log1p(times.z0);
    int64_t no_redshift = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : no_redshift)
    for (size_t q = 0; q < nh; q++) {
        if (!br.found[q]) continue;
        as.found[q] = 1;
        const auto& s = br.snap[q];
        const auto& m = br.mass[q];
        const size_t L = s.size();
        as.length[q] = int64_t(L);
        std::vector<double> lna(L);
        bool ok = true;
        for (size_t k = 0; k < L; k++) {
            const double z = times.z_of(s[k]);
            ok = ok && std::isfinite(z);
            lna[k] = -std::log1p(z);
        }
        if (!ok) {
            no_redshift++;
            continue;
        }
        if (m[0] > 0) measure_growth(o, s, m, lna, lna0, q, as);
        count_mergers(o, br.mergers[q], times, std::expm1(-lna[L - 1]), q, as);
    }
    say("lamina halo-assembly: " + std::to_string(set_flags(as.found)) + " of " + std::to_string(nh) + " halos in the trees (" + tree_dir +
        "); " + std::to_string(set_flags(as.censored)) + " branches end before the formation mass (z_f a lower limit)" +
        (no_redshift ? "; " + std::to_string(no_redshift) + " without redshifts" : std::string()));
    return as;
}

// the voids and each halo's nearest one
struct Voids {
    CatalogueResult cr;
    VoidSpheres vs;
    std::vector<int64_t> nearest;                          // the catalogue's row
    std::vector<double> x, x_interior;                     // r / R, and to the underdense interiors
};

Voids nearest_void_of(const Options& o, const OutputInput& in, double box, const std::vector<std::array<double, 3>>& hpos) {
    Voids v;
    v.cr = catalogue_for(in, o.cat, "lamina halo-assembly", say);
    // the nearest-void distance needs no room around a void (the minimum image holds to half the box): only voids
    // wider than half the box are left out
    v.vs = void_spheres(v.cr.cat, box, o.sample, o.radius, o.definition, o.keep_overlaps, 1.0);
    nearest_voids(v.vs, hpos, box, v.nearest, v.x);
    for (int64_t& r : v.nearest)
        if (r >= 0) r = int64_t(v.vs.rows[size_t(r)]);
    // the underdense interiors: the same voids' spheres of R_v where the mean density inside reaches 0.2 of the
    // cosmic mean (delta08); r < R there is inside a void, where r < R_v (crossing) also takes in the walls
    std::vector<int64_t> unused;
    nearest_voids(void_spheres(v.cr.cat, box, o.sample, "r_v", "delta08", o.keep_overlaps, 1.0), hpos, box, unused, v.x_interior);
    say("lamina halo-assembly: " + std::to_string(v.vs.rows.size()) + " voids (" + o.sample + ", " + (o.keep_overlaps ? "all" : "distinct") +
        (v.vs.n_wrap ? ", " + std::to_string(v.vs.n_wrap) + " wider than half the box" : std::string()) + ")");
    return v;
}

// the web class at each halo (-1: not asked for)
struct Web {
    std::vector<int8_t> cls;
    std::vector<double> eigenvalues;                       // of the tidal tensor
    int64_t grid = 0, coarsen = 0;
};

Web tidal_web(const Options& o, const OutputInput& in, double box, const std::vector<std::array<double, 3>>& hpos) {
    Web w;
    const int kp = blocks_that_fit(in, o.cat, 24.0);
    if (!kp)
        throw Refused(in.root + ": the tidal web does not fit in " + plan_room_text(o.cat) + ": give a larger --memory-gb or --web none");
    w.coarsen = kp;
    w.grid = in.n / kp;
    w.eigenvalues = density_environment(in, kp, box, {}, o.web_smooth_mpc, hpos).tidal.ev;
    for (size_t q = 0; q < hpos.size(); q++) w.cls.push_back(int8_t(web_class(&w.eigenvalues[q * 3], o.lambda_th)));
    return w;
}

Web caustic_web(const Options& o, const OutputInput& in, double box, const std::vector<std::array<double, 3>>& hpos) {
    Web w;
    const size_t nh = hpos.size();
    const fs::path root(in.root);
    const FieldSet fset(root.parent_path().generic_string(), in.method.empty() ? o.estimator : in.method, true,
                        root.filename().generic_string() + ".");
    if (!fset.has("caustic_class"))
        throw Refused("no caustic_class grid in " + fset.snapdir + " (a --ps-caustics run writes one); use --web tidal");
    const int64_t n = fset.grid_n();
    w.grid = n;
    w.coarsen = 1;
    w.cls.resize(nh);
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
        w.cls[q] = int8_t(k);
    }
    return w;
}

// the mass bins, and the ranks and expected mergers among halos of one narrow mass bin
struct MassRanks {
    std::vector<int64_t> bin;
    std::vector<double> zf, gamma, expected;               // expected: major mergers of the narrow bin's rate
};

MassRanks rank_by_mass(const Options& o, const Halos& h, const Assembly& as) {
    MassRanks r;
    const size_t nh = h.size();
    r.bin.resize(nh);
    std::vector<int64_t> narrow(nh, std::numeric_limits<int64_t>::min());
    for (size_t q = 0; q < nh; q++) {
        const double m = h.mass[q];
        r.bin[q] = open_bin(h.mass_edges, m);
        if (m > 0) narrow[q] = int64_t(std::floor(std::log10(m) / o.rank_dex));
    }
    r.zf = ranks_at_fixed_mass(as.zf, narrow);
    r.gamma = ranks_at_fixed_mass(as.gamma, narrow);
    r.expected.assign(nh, kNan);
    std::map<int64_t, std::pair<double, double>> rate;   // narrow bin -> (mergers, exposure)
    for (size_t q = 0; q < nh; q++)
        if (narrow[q] != std::numeric_limits<int64_t>::min() && as.exposure[q] > 0 && std::isfinite(as.nmajor[q])) {
            rate[narrow[q]].first += as.nmajor[q];
            rate[narrow[q]].second += as.exposure[q];
        }
    for (size_t q = 0; q < nh; q++) {
        const auto it = rate.find(narrow[q]);
        if (it != rate.end() && it->second.second > 0 && as.exposure[q] > 0)
            r.expected[q] = it->second.first / it->second.second * as.exposure[q];
    }
    return r;
}

// The stacks: (mass bins + all) x (r / R bins | web classes), with bootstrap bands over the halos.
struct Stacks {
    size_t rows = 0, nx = 0, ns = 0, nw = 0;               // nw = 0: no web
    std::vector<int64_t> count_x, count_w;
    std::vector<double> stat_x, stat_w;
    std::vector<float> mah_x, mah_w, mah_all;              // the median mass histories
};

// the median mass history of some halos where enough have one
void median_history(const Assembly& as, const std::vector<size_t>& mem, int min_count, float* dst) {
    const size_t ns = as.snaps.size();
    for (size_t c = 0; c < ns; c++) {
        std::vector<double> v;
        for (size_t q : mem)
            if (std::isfinite(as.mah[q * ns + c])) v.push_back(double(as.mah[q * ns + c]));
        if (int64_t(v.size()) >= min_count) dst[c] = float(np_median(v));
    }
}

Stacks stack(const Options& o, const Assembly& as, const MassRanks& ranks, const std::vector<double>& near_x,
             const std::vector<int8_t>& wclass, size_t nmb) {
    const size_t nh = as.found.size(), nx = o.x_edges.size(), ns = as.snaps.size(), NM = nmb + 1;    // [e_0, e_1) .. [e_last, inf)
    Stacks st{NM, nx, ns, o.web == "none" ? size_t(0) : size_t(4), {}, {}, {}, {}, {}, {}, {}};
    std::vector<int64_t> xbin(nh);
    for (size_t q = 0; q < nh; q++) xbin[q] = open_bin(o.x_edges, near_x[q]);
    const std::vector<int64_t> wgroup(wclass.begin(), wclass.end());
    const HaloValues hv{&as.zf, &as.gamma, &as.nmajor, &as.exposure, &ranks.zf, &ranks.gamma, &ranks.expected};
    st.count_x.assign(NM * nx, 0);
    st.count_w.assign(NM * 4, 0);
    st.stat_x.assign(NM * nx * kStats * 3, kNan);
    st.stat_w.assign(NM * 4 * kStats * 3, kNan);
    st.mah_x.assign(NM * nx * ns, NAN);
    st.mah_w.assign(NM * 4 * ns, NAN);
    st.mah_all.assign(NM * ns, NAN);
    NumpyRng rng(o.seed);
    // the halos of a mass row (the last: all) that lie in group g, their statistics and history
    auto stack_group = [&](size_t row, const std::vector<int64_t>& group, size_t g, int64_t& count, double* stat, float* mah) {
        std::vector<size_t> mem;
        for (size_t q = 0; q < nh; q++)
            if (as.found[q] && group[q] == int64_t(g) && (row == nmb || ranks.bin[q] == int64_t(row))) mem.push_back(q);
        count = int64_t(mem.size());
        if (count < o.min_count) return;
        const auto stats = [&](const std::vector<size_t>& idx) { return stats_of(hv, idx); };
        const std::array<double, kStats> full = stats(mem);
        const std::vector<std::array<double, kStats>> boots = bootstrap(mem, o.n_boot, rng, stats);
        for (size_t s = 0; s < kStats; s++)
            put_with_band(stat + s * 3, full, boots, [&](const std::array<double, kStats>& v) { return v[s]; });
        median_history(as, mem, o.min_count, mah);
    };
    for (size_t row = 0; row < NM; row++) {
        for (size_t g = 0; g < nx; g++)
            stack_group(row, xbin, g, st.count_x[row * nx + g], &st.stat_x[(row * nx + g) * kStats * 3], &st.mah_x[(row * nx + g) * ns]);
        for (size_t g = 0; g < st.nw; g++)
            stack_group(row, wgroup, g, st.count_w[row * 4 + g], &st.stat_w[(row * 4 + g) * kStats * 3], &st.mah_w[(row * 4 + g) * ns]);
        std::vector<size_t> mem;
        for (size_t q = 0; q < nh; q++)
            if (as.found[q] && (row == nmb || ranks.bin[q] == int64_t(row))) mem.push_back(q);
        if (int64_t(mem.size()) >= o.min_count) median_history(as, mem, o.min_count, &st.mah_all[row * ns]);
    }
    return st;
}

// everything the table is written from
struct Result {
    OutputInput in;
    SnapshotOf so;
    double box = 0;                                        // Mpc
    std::string tree_dir;
    Times times;
    Halos halos;
    Assembly assembly;
    Voids voids;
    Web web;
    MassRanks ranks;
    Stacks stacks;
};

void write_header(TableWriter& tw, const Options& o, const Result& r) {
    const HaloSet& hs = r.halos.hs;
    tw.attr("format", "lamina-halo-assembly-1");
    tw.attr("output", r.in.root);
    tw.attr("catalogue", r.voids.cr.file);
    tw.attr("rules", rules_name(o.cat));
    tw.attr("sample", o.sample);
    tw.attr("radius", o.radius);
    tw.attr("definition", o.definition);
    tw.attr("distinct", !o.keep_overlaps);
    tw.attr("sigma_mpc", r.voids.cr.sigma_mpc);
    tw.attr("box_mpc", r.box);
    tw.attr("redshift", r.times.z0);
    tw.attr("method", r.in.method);
    tw.attr("prefix", r.in.prefix);
    tw.attr("snap", r.so.snap);
    tw.attr("sim", r.in.sim.empty() ? r.so.sim_root.filename().generic_string() : r.in.sim);
    tw.attr("halo_source", hs.source);
    tw.attr("halo_origin", hs.origin);
    tw.attr("tree_dir", r.tree_dir);
    tw.attr("halos", hs.kind);
    tw.attr("mass", hs.mass);
    tw.attr("hubble", hs.hubble);
    tw.attr("particle_mass_msun", hs.particle_mass_msun);
    tw.attr("min_particles", o.min_particles);
    tw.attr("n_halos_read", int64_t(hs.size()));
    tw.attr("n_halos", int64_t(r.halos.size()));
    tw.attr("n_in_trees", set_flags(r.assembly.found));
    tw.attr("n_censored", set_flags(r.assembly.censored));
    tw.attr("groups_without_central", r.halos.no_central);
    tw.attr("n_voids", int64_t(r.voids.vs.rows.size()));
    tw.attr("n_void_sample", r.voids.vs.n_sample);
    tw.attr("n_void_wrap", r.voids.vs.n_wrap);
    tw.attr("formation_fraction", o.formation_fraction);
    tw.attr("accretion_dlna", o.accretion_dlna);
    tw.attr("major_ratio", o.major_ratio);
    tw.attr("minor_ratio", o.minor_ratio);
    tw.attr("merger_z", o.merger_z);
    tw.attr("web", o.web);
    tw.attr("web_smooth_mpc", o.web_smooth_mpc);
    tw.attr("lambda_th", o.lambda_th);
    tw.attr("web_grid_n", r.web.grid);
    tw.attr("web_coarsen", r.web.coarsen);
    tw.attr("rank_dex", o.rank_dex);
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.f64("x_edges", o.x_edges);
    tw.f64("mass_edges", r.halos.mass_edges);
    tw.strings("stat_names", std::vector<std::string>(kStatNames, kStatNames + kStats));
    tw.strings("web_names", std::vector<std::string>(kWebNames, kWebNames + 4));
    tw.i64("mah_snaps", r.assembly.snaps);
    tw.f64("mah_redshift", r.assembly.snap_z);
}

void write_halos(TableWriter& tw, const Result& r) {
    const Halos& h = r.halos;
    const Assembly& as = r.assembly;
    const size_t nh = h.size(), ns = as.snaps.size();
    std::vector<int64_t> hid(nh), hn(nh), nmaj(nh), nmin(nh);
    std::vector<float> hp(nh * 3);
    for (size_t q = 0; q < nh; q++) {
        hid[q] = h.hs.id[h.kept[q]];
        hn[q] = h.hs.n_particles[h.kept[q]];
        nmaj[q] = std::isfinite(as.nmajor[q]) ? int64_t(as.nmajor[q]) : -1;
        nmin[q] = std::isfinite(as.nminor[q]) ? int64_t(as.nminor[q]) : -1;
        for (int a = 0; a < 3; a++) hp[q * 3 + size_t(a)] = float(h.pos[q][size_t(a)]);
    }
    tw.i64("halo_id", hid);
    tw.i64("halo_subfind", h.sub);
    tw.i64("halo_n_particles", hn);
    tw.f64("halo_mass_msun", h.mass);
    tw.f32("halo_pos_mpc", hp, {hsize_t(nh), 3});
    tw.u8("halo_in_trees", as.found);
    tw.i64("branch_length", as.length);
    tw.f64("z_form", as.zf);
    tw.u8("z_form_censored", as.censored);
    tw.f64("gamma", as.gamma);
    tw.i64("n_major", nmaj);
    tw.i64("n_minor", nmin);
    tw.f64("z_last_major", as.zlast);
    tw.f64("merger_exposure_dz", as.exposure);
    tw.f64("expected_major", r.ranks.expected);
    tw.f64("rank_z_form", r.ranks.zf);
    tw.f64("rank_gamma", r.ranks.gamma);
    tw.i64("halo_void", r.voids.nearest);
    tw.f64("halo_x", r.voids.x);
    tw.f64("halo_x_interior", r.voids.x_interior);
    tw.i8("web_class", r.web.cls);
    if (!r.web.eigenvalues.empty()) tw.f64("tidal_eigenvalues", r.web.eigenvalues, {hsize_t(nh), 3});
    tw.f32("mass_history", as.mah, {hsize_t(nh), hsize_t(ns)});
}

void write_stacks(TableWriter& tw, const Stacks& st) {
    const hsize_t NM = st.rows, nx = st.nx, ns = st.ns;
    tw.i64("count_x", st.count_x, {NM, nx});
    tw.f64("stat_x", st.stat_x, {NM, nx, hsize_t(kStats), 3});
    tw.f32("mah_x", st.mah_x, {NM, nx, ns});
    tw.f32("mah_all", st.mah_all, {NM, ns});
    if (st.nw) {
        tw.i64("count_web", st.count_w, {NM, 4});
        tw.f64("stat_web", st.stat_w, {NM, 4, hsize_t(kStats), 3});
        tw.f32("mah_web", st.mah_w, {NM, 4, ns});
    }
}

void measure_and_write(const Options& o) {
    Result r;
    r.in = find_output(o.path, o.ov);
    const OutputInput& in = r.in;
    if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic) throw Refused(in.root + ": the halos need a periodic 3D box of grids");
    r.so = snapshot_of(in);
    r.box = in.full_box_mpc;
    r.halos = read_halos_of(o, r.so, r.box);
    r.tree_dir = o.hr.trees_dir.empty() ? SubLinkTrees::find_dir(r.so.sim_root.generic_string()) : o.hr.trees_dir;
    const SubLinkTrees trees(r.tree_dir);
    r.times = times_of(in, r.so);
    if (!(o.merger_z > r.times.z0))
        throw Refused("--merger-z (" + fmt_g(o.merger_z) + ") must lie beyond the snapshot's redshift (" + fmt_g(r.times.z0, 4) + ")");
    r.assembly = measure_assembly(o, walk_branches(trees, r.so.snap, r.halos.sub, o.minor_ratio), r.times, r.tree_dir);
    r.voids = nearest_void_of(o, in, r.box, r.halos.pos);
    if (o.web == "tidal") r.web = tidal_web(o, in, r.box, r.halos.pos);
    else if (o.web == "caustic") r.web = caustic_web(o, in, r.box, r.halos.pos);
    else r.web.cls.assign(r.halos.size(), -1);
    r.ranks = rank_by_mass(o, r.halos, r.assembly);
    r.stacks = stack(o, r.assembly, r.ranks, r.voids.x, r.web.cls, r.halos.mass_edges.size());

    TableWriter tw(o.out);
    write_header(tw, o, r);
    write_halos(tw, r);
    write_stacks(tw, r.stacks);
    tw.close();
    auto below_one = [](const std::vector<double>& x) { return std::count_if(x.begin(), x.end(), [](double v) { return v < 1.0; }); };
    say("lamina halo-assembly: " + std::to_string(r.halos.size()) + " halos, " + std::to_string(below_one(r.voids.x_interior)) +
        " inside a void's underdense interior (r < R_v at mean density 0.2), " + std::to_string(below_one(r.voids.x)) + " within R_v (" +
        o.definition + "); web " + o.web + " -> " + o.out);
}

}  // namespace

int run_halo_assembly(int argc, char** argv) {
    Options o;
    o.hr.kind = "centrals";
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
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
    if (o.hr.mass.empty() && o.hr.kind == "centrals") o.hr.mass = "m200c";
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina halo-assembly: " + why);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    o.hr.want_subfind = true;
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina halo-assembly: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina halo-assembly: " + o.path + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
