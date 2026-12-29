// lamina satellites: the orbits of the satellites of the halos of one output, from the SubLink merger trees. Every
// subhalo of a host's FoF group, and every distinct halo less massive than a host within --x-max of its R200, is
// followed back along its main branch beside the host's main branch, snapshot by snapshot: its distance in units of
// the host's R200 (x = r / R200) and its radial velocity in units of V200 (the physical relative velocity, the Hubble
// flow included). From that orbit:
//   - first infall: where x first falls through 1 (linear in time between the two snapshots about it); censored when
//     the branch starts inside;
//   - pericentres and apocentres: the local minima (inside R200, after infall) and maxima (after the first pericentre)
//     of the physical distance, each refined by the parabola through it and its two neighbours;
//   - the class today: infalling (never inside), first approach (inside, no pericentre yet), orbiting (inside after a
//     pericentre) or backsplash (outside again after having been inside; Gill et al. 2005, Diemer 2021);
//   - mass loss since the peak (SubhaloMass and Vmax), and pre-processing (a satellite of another group before it fell
//     in; Wetzel et al. 2013);
//   - at infall the mass ratio (the satellite's peak mass before infall over the host's M200) and the orbit's
//     circularity eta and energy radius r_c / R200 in the host's isothermal potential (V_c = V200), which give the
//     merging time of Boylan-Kolchin, Ma & Quataert (2008, eq. 6):
//         tau / tau_dyn = 0.216 (M_h/M_s)^1.3 / ln(1 + M_h/M_s) exp(1.9 eta) (r_c / R200)^1.0,  tau_dyn = R200 / V200;
//   - the satellites that merged into each host's main branch (its secondary progenitors) the same way, with their
//     measured time from infall to merger against that prediction; and, censoring-aware, the fraction merged by now
//     against the fraction the prediction has merged by now, among all satellites that fell in;
//   - with a density grid (--web), the infall direction against the tidal axes at the host (Libeskind et al. 2014:
//     satellites fall in along e_3, the filament's axis).
// Stacked per host-mass bin and over all hosts, with bootstrap bands over hosts (a host's satellites together): the
// fractions that have been inside and that have passed a pericentre against x today, the mass loss against the time
// since infall, the first pericentres, the first apocentres' percentiles (Diemer 2017's splashback radius from
// apocentres, beside lamina phase-halos' density R_sp), the merged fractions and merging times per mass-ratio bin, the
// time since infall per class, the pre-processed fraction, the infall alignment, the phase-space diagram (counts per
// class and the median time since infall per cell; Oman et al. 2013) and example orbits. One HDF5 table (-o);
// plot_satellites.py draws it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <omp.h>

#include "../base/cli.h"
#include "../grids/figstats.h"
#include "../grids/grid_input.h"
#include "../halos/groupcat.h"
#include "../base/h5util.h"
#include "../halos/halo_env.h"
#include "../base/npstats.h"
#include "../base/sample_stats.h"
#include "../grids/spectral.h"
#include "../halos/sublink.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../../gb_units.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kG = 4.30091727e-9;            // Mpc (km/s)^2 / Msun
// Boylan-Kolchin, Ma & Quataert (2008, MNRAS 383, 93), eq. 6
constexpr double kBkA = 0.216, kBkB = 1.3, kBkC = 1.9, kBkD = 1.0;
constexpr int kClasses = 4;
const char* const kClassNames[kClasses] = {"infalling", "first approach", "orbiting", "backsplash"};
constexpr int kPsX = 30, kPsV = 30;             // the phase-space diagram's cells
constexpr double kPsVmax = 3.0;                 // its v_r / V200 range: -3 .. 3
constexpr int kPeriHist = 20, kNPeriBins = 7, kCosBins = 10;
constexpr int64_t kPsMinCell = 3;               // satellites a cell needs for its median time since infall
const double kApoPercentiles[3] = {50.0, 75.0, 87.0};

// One node of a branch, in raw TNG units (ckpc/h, 1e10 Msun/h, km/s).
struct Pt {
    int32_t snap = -1;
    int64_t sid = -1, first = -1;        // SubhaloID, FirstSubhaloInFOFGroupID
    double pos[3] = {0, 0, 0};
    float vel[3] = {0, 0, 0};
    float mass = 0, vmax = 0;
    float m200 = NAN, r200 = NAN;        // its group's, where it is the group's central
};
using Track = std::vector<Pt>;           // latest first

struct HostTrack {
    Track pts;
    std::vector<int32_t> at;             // snapshot -> index into pts, -1 where the branch has none
};

struct SnapTimes {
    std::vector<double> z, a, t, hub;    // per snapshot, NaN where unknown
    bool ok(int64_t s) const { return s >= 0 && size_t(s) < t.size() && std::isfinite(t[size_t(s)]); }
};

struct Ctx {
    const SnapTimes* st = nullptr;
    double box = 0, to_mpc = 0, to_msun = 0, t_snap = 0;
};

// The quantities of one orbit about its host.
struct Orbit {
    int64_t n_points = 0;
    uint8_t ever_inside = 0, censored = 0;
    int8_t cls = -1, preprocessed = -1;
    int64_t n_peri = 0;
    double x_now = kNan, vr_now = kNan, r_now = kNan;
    double t_inf = kNan, z_inf = kNan, t_peri1 = kNan, x_peri1 = kNan, t_apo1 = kNan, x_apo1 = kNan;
    double mu = kNan, m_sat_inf = kNan, m_host_inf = kNan, eta = kNan, xc = kNan, tau_dyn = kNan, tau_bk = kNan;
    double dir[3] = {kNan, kNan, kNan};
    double m_peak = kNan, m_now = kNan, vmax_peak = kNan, vmax_now = kNan;
};

// the parabola through three points: its vertex, clamped to [t0, t2]
void vertex(const double t[3], const double r[3], double& tv, double& rv) {
    const double d0 = (t[0] - t[1]) * (t[0] - t[2]), d1 = (t[1] - t[0]) * (t[1] - t[2]), d2 = (t[2] - t[0]) * (t[2] - t[1]);
    const double A = r[0] / d0 + r[1] / d1 + r[2] / d2;
    const double B = -(r[0] * (t[1] + t[2]) / d0 + r[1] * (t[0] + t[2]) / d1 + r[2] * (t[0] + t[1]) / d2);
    tv = A != 0 ? -B / (2.0 * A) : t[1];
    tv = std::clamp(tv, t[0], t[2]);
    rv = r[0] * (tv - t[1]) * (tv - t[2]) / d0 + r[1] * (tv - t[0]) * (tv - t[2]) / d1 +
         r[2] * (tv - t[0]) * (tv - t[1]) / d2;
}

double lerp(double u, double v, double w) { return u + w * (v - u); }

// A satellite against its host at one snapshot.
struct OrbitPoint {
    double t, a, dx[3], rc, rp, Rp, x, v[3], vr, V, Mh, msat;
    int64_t sfirst, ssid, hfirst;
    int32_t snap;
};

// ... at the snapshots both have (with a known time), in time order.
std::vector<OrbitPoint> orbit_points(const Track& sat, const HostTrack& host, const Ctx& c) {
    std::vector<OrbitPoint> q;
    q.reserve(sat.size());
    const SnapTimes& st = *c.st;
    for (auto it = sat.rbegin(); it != sat.rend(); ++it) {
        const int64_t s = it->snap;
        if (!st.ok(s) || size_t(s) >= host.at.size() || host.at[size_t(s)] < 0) continue;
        const Pt& h = host.pts[size_t(host.at[size_t(s)])];
        OrbitPoint e;
        e.snap = int32_t(s);
        e.t = st.t[size_t(s)];
        e.a = st.a[size_t(s)];
        double r2 = 0;
        for (int k = 0; k < 3; k++) {
            e.dx[k] = min_image((it->pos[k] - h.pos[k]) * c.to_mpc, c.box);
            r2 += e.dx[k] * e.dx[k];
        }
        e.rc = std::sqrt(r2);
        e.rp = e.a * e.rc;
        const double Rc = double(h.r200) * c.to_mpc;           // NaN where the host is not its group's central
        e.Rp = Rc > 0 ? e.a * Rc : kNan;
        e.x = Rc > 0 ? e.rc / Rc : kNan;
        const double hub = st.hub[size_t(s)];
        double vr = 0;
        for (int k = 0; k < 3; k++) {
            e.v[k] = double(it->vel[k]) - double(h.vel[k]) + hub * e.a * e.dx[k];
            vr += e.v[k] * e.dx[k];
        }
        e.vr = e.rc > 0 ? vr / e.rc : 0.0;
        e.Mh = double(h.m200) * c.to_msun;
        e.V = e.Mh > 0 && e.Rp > 0 ? std::sqrt(kG * e.Mh / e.Rp) : kNan;
        e.msat = double(it->mass) * c.to_msun;
        e.sfirst = it->first;
        e.ssid = it->sid;
        e.hfirst = h.first;
        q.push_back(e);
    }
    return q;
}

// The crossing of R200 between the points p and p_in: the state there, the orbit's parameters and the merging time after
// Boylan-Kolchin et al. (2008).
void infall_of(const std::vector<OrbitPoint>& q, size_t p, size_t p_in, Orbit& o) {
    const OrbitPoint& A = q[p];
    const OrbitPoint& B = q[p_in];
    const double w = (A.x - 1.0) / (A.x - B.x);
    o.t_inf = lerp(A.t, B.t, w);
    o.z_inf = 1.0 / lerp(A.a, B.a, w) - 1.0;
    double r[3], v[3], rr = 0, vv = 0;
    for (int k = 0; k < 3; k++) {
        r[k] = lerp(A.a * A.dx[k], B.a * B.dx[k], w);
        v[k] = lerp(A.v[k], B.v[k], w);
        rr += r[k] * r[k];
        vv += v[k] * v[k];
    }
    const double rn = std::sqrt(rr);
    if (rn > 0)
        for (int k = 0; k < 3; k++) o.dir[k] = r[k] / rn;
    const double V = lerp(A.V, B.V, w), R = lerp(A.Rp, B.Rp, w);
    o.m_host_inf = lerp(A.Mh, B.Mh, w);
    double ms = -1;
    for (size_t k = 0; k <= p; k++) ms = std::max(ms, q[k].msat);
    o.m_sat_inf = ms > 0 ? ms : kNan;
    if (o.m_host_inf > 0 && ms > 0) o.mu = ms / o.m_host_inf;
    if (V > 0 && R > 0 && rn > 0) {
        o.xc = rn / R * std::exp(vv / (2.0 * V * V) - 0.5);
        const double jx = r[1] * v[2] - r[2] * v[1], jy = r[2] * v[0] - r[0] * v[2], jz = r[0] * v[1] - r[1] * v[0];
        const double j = std::sqrt(jx * jx + jy * jy + jz * jz);
        o.eta = std::min(1.0, j / (o.xc * R * V));
        o.tau_dyn = R / V * kGyrPerMpcKms;
        if (o.mu > 0) {
            const double qm = 1.0 / o.mu;
            o.tau_bk = o.tau_dyn * kBkA * std::pow(qm, kBkB) / std::log1p(qm) * std::exp(kBkC * o.eta) *
                       std::pow(o.xc, kBkD);
        }
    }
    // pre-processing: before infall a satellite of a group other than the host's
    o.preprocessed = 0;
    for (size_t k = 0; k <= p; k++)
        if (q[k].sfirst != q[k].ssid && q[k].sfirst != q[k].hfirst) o.preprocessed = 1;
}

// The pericentres (inside R200, from the first point inside on) and the first apocentre after the first one.
void turning_points(const std::vector<OrbitPoint>& q, size_t first_in, Orbit& o) {
    const size_t K = q.size();
    int64_t k_peri1 = -1;
    auto radius_at = [&](size_t k, double tv) {      // R200 (physical) at time tv about point k, linear in time
        const size_t j = tv <= q[k].t ? k - 1 : k + 1;
        const double w = (tv - q[k].t) / (q[j].t - q[k].t);
        return lerp(q[k].Rp, q[j].Rp, w);
    };
    for (size_t k = std::max<size_t>(1, first_in); k + 1 < K; k++) {
        if (!(std::isfinite(q[k].x) && q[k].x < 1.0)) continue;
        if (!(q[k].rp < q[k - 1].rp && q[k].rp <= q[k + 1].rp)) continue;
        const double tt[3] = {q[k - 1].t, q[k].t, q[k + 1].t}, rr[3] = {q[k - 1].rp, q[k].rp, q[k + 1].rp};
        double tv, rv;
        vertex(tt, rr, tv, rv);
        rv = std::max(rv, 0.0);
        o.n_peri++;
        if (k_peri1 < 0) {
            k_peri1 = int64_t(k);
            o.t_peri1 = tv;
            o.x_peri1 = rv / radius_at(k, tv);
        }
    }
    if (k_peri1 < 0) return;
    for (size_t k = size_t(k_peri1) + 1; k + 1 < K; k++) {
        if (!(q[k].rp > q[k - 1].rp && q[k].rp >= q[k + 1].rp)) continue;
        const double tt[3] = {q[k - 1].t, q[k].t, q[k + 1].t}, rr[3] = {q[k - 1].rp, q[k].rp, q[k + 1].rp};
        double tv, rv;
        vertex(tt, rr, tv, rv);
        o.t_apo1 = tv;
        o.x_apo1 = rv / radius_at(k, tv);
        break;
    }
}

// The orbit of 'sat' about 'host' at the snapshots both have (with a known time). xs: (snapshot, x) along it.
Orbit orbit_of(const Track& sat, const HostTrack& host, const Ctx& c, std::vector<std::pair<int32_t, double>>* xs = nullptr) {
    Orbit o;
    if (sat.empty()) return o;
    o.m_now = double(sat.front().mass) * c.to_msun;
    o.vmax_now = sat.front().vmax;
    double mp = -1, vp = -1;
    for (const Pt& p : sat) {
        mp = std::max(mp, double(p.mass));
        if (std::isfinite(p.vmax)) vp = std::max(vp, double(p.vmax));
    }
    o.m_peak = mp * c.to_msun;
    o.vmax_peak = vp >= 0 ? vp : kNan;
    const std::vector<OrbitPoint> q = orbit_points(sat, host, c);
    if (xs)
        for (const OrbitPoint& e : q) xs->push_back({e.snap, e.x});
    const size_t K = q.size();
    o.n_points = int64_t(K);
    if (K == 0) return o;
    // first infall
    int64_t first_in = -1;                       // the first point inside, after the crossing
    int64_t p = -1;
    for (size_t k = 0; k < K; k++) {
        if (!std::isfinite(q[k].x)) continue;
        if (q[k].x <= 1.0) o.ever_inside = 1;
        if (p < 0) {
            if (q[k].x <= 1.0) {
                o.censored = 1;
                first_in = int64_t(k);
                break;
            }
            p = int64_t(k);
            continue;
        }
        if (q[size_t(p)].x > 1.0 && q[k].x <= 1.0) {
            first_in = int64_t(k);
            break;
        }
        p = int64_t(k);
    }
    for (size_t k = 0; k < K && !o.ever_inside; k++)
        if (std::isfinite(q[k].x) && q[k].x <= 1.0) o.ever_inside = 1;
    if (first_in >= 0 && !o.censored) infall_of(q, size_t(p), size_t(first_in), o);
    if (first_in >= 0) turning_points(q, size_t(first_in), o);
    const OrbitPoint& L = q.back();
    o.x_now = L.x;
    o.vr_now = L.V > 0 ? L.vr / L.V : kNan;
    o.r_now = L.rp;
    if (!o.ever_inside) o.cls = 0;
    else if (std::isfinite(L.x) && L.x <= 1.0) o.cls = int8_t(o.n_peri >= 1 ? 2 : 1);
    else o.cls = 3;
    return o;
}

// the bin of x in closed-open bins [e_i, e_i+1), the last one closed; -1 outside
int64_t bin_of(const std::vector<double>& e, double x) {
    if (!std::isfinite(x) || x < e.front() || x > e.back()) return -1;
    const int64_t b = int64_t(std::upper_bound(e.begin(), e.end(), x) - e.begin()) - 1;
    return std::min<int64_t>(b, int64_t(e.size()) - 2);
}

// what a person asks for
struct Options {
    std::string path, out, radius = "m200m", select = "peak", web = "auto", estimator, trees_dir;
    double x_max = 3.0, web_smooth_mpc = 3.0, splash_mu_max = 0.03, memory_gb = 0;
    int64_t host_min_particles = 1000, min_particles = 100;
    int n_boot = 200, min_count = 10, threads = 0, n_examples = 8;
    uint64_t seed = 0;
    bool no_merged = false;
    std::vector<double> mass_edges, x_edges{0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3},
        t_edges{0, 1, 2, 3, 4, 6, 8, 10, 14}, mu_edges{0.003, 0.01, 0.03, 0.1, 0.3, 1};
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina satellites <output> -o <table.h5> [options]\n\n"
        "The orbits of the satellites around the halos of one output, from the merger trees: infall, pericentres, mass loss, "
        "backsplash and merging times, stacked per host mass; with a density grid also the infall directions. <output> is a "
        "grid set's root ('<folder>/<prefix>'), its density file or a snapshot folder.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", with_default(o.out), "the table to write (HDF5)")
        ("radius", choice_of(o.radius, {"m200m", "m200c"}), "the host radius and mass: m200m (default: R200m, M200m) or m200c")
        ("host-min-particles", with_default(o.host_min_particles), "hosts: FoF centrals of at least this many particles "
                                                                   "(default 1000)")
        ("min-particles", with_default(o.min_particles), "satellites of at least this many particles (default 100; see --select)")
        ("select", choice_of(o.select, {"peak", "now"}), "cut the satellites on their peak mass (default) or their mass now")
        ("x-max", with_default(o.x_max), "satellites too: halos within this many R200 of a more massive host (default 3)")
        ("no-merged", po::bool_switch(&o.no_merged), "leave out the satellites that merged into the hosts (their secondary "
                                                     "progenitors)")
        ("mass-edges", with_default(o.mass_edges), "lower edges of the host-mass bins in Msun, the last open (default: 1, 10, "
                                                   "100 x --host-min-particles)")
        ("x-edges", with_default(o.x_edges), "edges of the r / R200 bins (default 0 0.25 0.5 0.75 1 1.25 1.5 2 2.5 3)")
        ("t-edges", with_default(o.t_edges), "edges of the time-since-infall bins in Gyr (default 0 1 2 3 4 6 8 10 14)")
        ("mu-edges", with_default(o.mu_edges), "edges of the infall mass-ratio bins (default 0.003 0.01 0.03 0.1 0.3 1)")
        ("splash-mu-max", with_default(o.splash_mu_max), "first apocentres of satellites below this infall mass ratio (default "
                                                         "0.03)")
        ("web", choice_of(o.web, {"auto", "tidal", "none"}), "infall directions against the tidal axes: auto (default: with a "
                                                             "density grid), tidal or none")
        ("web-smooth-mpc", with_default(o.web_smooth_mpc), "the tidal tensor's Gaussian smoothing in Mpc (default 3)")
        ("estimator", with_default(o.estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("memory-gb", with_default(o.memory_gb), "the memory the tidal tensor may use (default: 60% of the RAM)")
        ("trees-dir", with_default(o.trees_dir), "the merger-tree folder (default: the simulation's)")
        ("n-examples", with_default(o.n_examples), "example orbits about the most massive host (default 8)")
        ("n-boot", with_default(o.n_boot), "bootstrap resamples over the hosts (default 200)")
        ("seed", with_default(o.seed), "the bootstrap's random seed (default 0)")
        ("min-count", with_default(o.min_count), "satellites a statistic needs (default 10)")
        ("threads", with_default(o.threads), "threads (default: all cores)");
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina satellites --help')";
    if (o.host_min_particles < 1 || o.min_particles < 1) return "--host-min-particles and --min-particles must be at least 1";
    if (!(o.x_max >= 1.0)) return "--x-max must be at least 1";
    if (!(o.web_smooth_mpc >= 0)) return "--web-smooth-mpc must be at least 0";
    if (!(o.splash_mu_max > 0)) return "--splash-mu-max must be positive";
    if (!increasing(o.x_edges, 2) || !(o.x_edges[0] >= 0)) return "--x-edges takes increasing radii from 0 on";
    if (!increasing(o.t_edges, 2) || !(o.t_edges[0] >= 0)) return "--t-edges takes increasing times from 0 on";
    if (!increasing(o.mu_edges, 2) || !(o.mu_edges[0] > 0)) return "--mu-edges takes increasing positive mass ratios";
    if (!o.mass_edges.empty() && (!increasing(o.mass_edges, 1) || !(o.mass_edges[0] > 0)))
        return "--mass-edges takes increasing positive masses in Msun";
    if (o.n_boot < 1 || o.min_count < 1 || o.n_examples < 0) return "--n-boot and --min-count must be at least 1, --n-examples at least 0";
    return "";
}

// the snapshot, the times of those before it, and its grids where there are any
struct Snapshot {
    OutputInput in;
    bool use_web = false;
    fs::path snapdir, sim_root;
    int64_t snap = -1;
    std::string snap_s;
    theory::Cosmo cosmo;
    double box = 0, z0 = 0;                        // Mpc
    SnapTimes st;
    std::string mcol, rcol;                        // the trees' columns of the hosts' M200 and R200
    double t_snap() const { return st.t[size_t(snap)]; }
    Ctx units() const { return Ctx{&st, box, 1.0 / cosmo.h / 1000.0, 1e10 / cosmo.h, t_snap()}; }
};

Snapshot read_snapshot(const Options& o) {
    Snapshot sn;
    // a grid output (the tidal web can be had) or a snapshot folder
    InputOverrides ov;
    ov.estimator = o.estimator;
    bool have_grids = false;
    std::string grid_problem;
    try {
        sn.in = find_output(o.path, ov);
        have_grids = sn.in.kind == "grids" && sn.in.dim == 3 && sn.in.frame.periodic;
        if (!have_grids) grid_problem = sn.in.root + ": not a periodic 3D box of grids";
    } catch (const std::exception& e) {
        grid_problem = e.what();
    }
    if (have_grids) {
        const SnapshotOf so = snapshot_of(sn.in);
        sn.snapdir = so.snapdir;
        sn.sim_root = so.sim_root;
        sn.snap = so.snap;
    } else {
        std::error_code ec;
        const fs::path p(o.path);
        sn.snapdir = fs::is_directory(p, ec) ? p : p.parent_path();
        const std::string dn = sn.snapdir.filename().generic_string();
        if (dn.rfind("snapdir_", 0) != 0 || dn.size() <= 8 ||
            !std::all_of(dn.begin() + 8, dn.end(), [](char ch) { return ch >= '0' && ch <= '9'; }))
            throw Refused(o.path + ": not in a snapdir_NNN folder of a simulation");
        sn.sim_root = sn.snapdir.parent_path();
        sn.snap = std::stoll(dn.substr(8));
    }
    if (o.web == "tidal" && !have_grids) throw Refused("--web tidal needs a density grid (" + grid_problem + ")");
    sn.use_web = o.web == "tidal" || (o.web == "auto" && have_grids);
    char sb[16];
    std::snprintf(sb, sizeof sb, "%03lld", (long long)sn.snap);
    sn.snap_s = sb;
    sn.cosmo = theory::snapshot_cosmology(sn.snapdir.generic_string());
    sn.box = box_ckpc_h(sn.sim_root, sn.snapdir, sn.snap) / sn.cosmo.h / 1000.0;
    const std::map<int64_t, double> ztab = redshift_table(sn.sim_root);
    if (!ztab.count(sn.snap))
        throw Refused("no redshift of snapshot " + sn.snap_s + " (no snapshot or catalogue headers in " + sn.sim_root.generic_string() + ")");
    sn.st.z.assign(size_t(sn.snap) + 1, kNan);
    sn.st.a = sn.st.t = sn.st.hub = sn.st.z;
    for (const auto& [s, z] : ztab) {
        if (s < 0 || s > sn.snap) continue;
        sn.st.z[size_t(s)] = z;
        sn.st.a[size_t(s)] = 1.0 / (1.0 + z);
        sn.st.t[size_t(s)] = theory::age_gyr(sn.st.a[size_t(s)], sn.cosmo);
        sn.st.hub[size_t(s)] = theory::hubble_of_a(sn.st.a[size_t(s)], sn.cosmo);
    }
    sn.z0 = ztab.at(sn.snap);
    sn.mcol = o.radius == "m200m" ? "Group_M_Mean200" : "Group_M_Crit200";
    sn.rcol = o.radius == "m200m" ? "Group_R_Mean200" : "Group_R_Crit200";
    return sn;
}

// the snapshot's subhalos in the trees, and the mean particle mass (the trees' units, Msun)
struct Subhalos {
    SubLinkTrees::SnapColumns sc;
    double mp_raw = 0, mp = 0;
    size_t size() const { return size_t(sc.n); }
    const std::vector<double>& operator[](const std::string& column) const { return sc.v.at(column); }
};

Subhalos read_subhalos(const Snapshot& sn, const SubLinkTrees& trees) {
    Subhalos h;
    h.sc = trees.columns_at(sn.snap, {"SubhaloID", "SubfindID", "FirstSubhaloInFOFGroupID", "SubhaloMass", "SubhaloLen", "SubhaloPos",
                                      sn.mcol, sn.rcol});
    const auto& c_mass = h["SubhaloMass"];
    const auto& c_len = h["SubhaloLen"];
    double sum_m = 0, sum_n = 0;
    for (int64_t i = 0; i < h.sc.n; i++)
        if (c_len[size_t(i)] > 0) {
            sum_m += c_mass[size_t(i)];
            sum_n += c_len[size_t(i)];
        }
    if (!(sum_n > 0)) throw Refused("no subhalo of snapshot " + sn.snap_s + " has particles in the trees");
    h.mp_raw = sum_m / sum_n;
    h.mp = h.mp_raw * sn.units().to_msun;
    return h;
}

// ---- the hosts and their satellites at the snapshot
struct Hosts {
    std::vector<size_t> row;                       // among the subhalos
    std::unordered_map<int64_t, size_t> of_sid;    // SubhaloID -> host
    std::vector<std::array<double, 3>> pos;        // Mpc
    std::vector<double> mass, r200, mass_edges;    // Msun, Mpc
    std::vector<int64_t> subfind, bin;             // bin: of mass_edges, -1 below the first
    double rmax = 0;
    size_t size() const { return row.size(); }
};

std::array<double, 3> position_of(const std::vector<double>& c_pos, size_t u, double to_mpc, double box) {
    std::array<double, 3> p;
    for (int a = 0; a < 3; a++) {
        const double x = std::fmod(c_pos[3 * u + size_t(a)] * to_mpc, box);
        p[size_t(a)] = x < 0 ? x + box : (x >= box ? 0.0 : x);
    }
    return p;
}

Hosts find_hosts(const Options& o, const Snapshot& sn, const Subhalos& subs) {
    const Ctx ctx = sn.units();
    const auto& c_sid = subs["SubhaloID"];
    const auto& c_first = subs["FirstSubhaloInFOFGroupID"];
    const auto& c_m200 = subs[sn.mcol];
    const auto& c_r200 = subs[sn.rcol];
    Hosts h;
    for (size_t u = 0; u < subs.size(); u++) {
        if (c_sid[u] != c_first[u] || !(c_r200[u] > 0)) continue;
        if (!(c_m200[u] >= double(o.host_min_particles) * subs.mp_raw)) continue;
        h.of_sid[int64_t(c_sid[u])] = h.row.size();
        h.row.push_back(u);
    }
    if (!h.size())
        throw Refused("snapshot " + sn.snap_s + ": no FoF central has an M200 of " + std::to_string(o.host_min_particles) + " particles (" +
                      fmt_g(double(o.host_min_particles) * subs.mp, 3) + " Msun)");
    h.mass_edges = o.mass_edges.empty() ? mass_decades(o.host_min_particles, subs.mp) : o.mass_edges;
    for (size_t u : h.row) {
        h.pos.push_back(position_of(subs["SubhaloPos"], u, ctx.to_mpc, sn.box));
        h.mass.push_back(c_m200[u] * ctx.to_msun);
        h.r200.push_back(c_r200[u] * ctx.to_mpc);
        h.subfind.push_back(int64_t(subs["SubfindID"][u]));
        h.bin.push_back(open_bin(h.mass_edges, h.mass.back()));
        h.rmax = std::max(h.rmax, h.r200.back());
    }
    return h;
}

// the candidates: FoF members of a host, and distinct halos less massive than a host near it
struct Candidates {
    std::vector<size_t> row;                       // among the subhalos
    std::vector<size_t> host;
    std::vector<uint8_t> member;                   // of the host's FoF group
    size_t size() const { return row.size(); }
};

Candidates find_candidates(const Options& o, const Snapshot& sn, const Subhalos& subs, const Hosts& h) {
    const Ctx ctx = sn.units();
    const auto& c_sid = subs["SubhaloID"];
    const auto& c_first = subs["FirstSubhaloInFOFGroupID"];
    const auto& c_mass = subs["SubhaloMass"];
    const auto& c_pos = subs["SubhaloPos"];
    const auto& c_m200 = subs[sn.mcol];
    const int64_t n = subs.sc.n;
    std::vector<int64_t> cand_host(size_t(n), -1);
    std::vector<size_t> all_h(h.size());
    std::iota(all_h.begin(), all_h.end(), 0);
    const int64_t nc = std::max<int64_t>(1, std::min<int64_t>(256, int64_t(sn.box / std::max(o.x_max * h.rmax, 1e-9))));
    const HaloCellList cl(h.pos, all_h, sn.box, nc);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t i = 0; i < n; i++) {
        const size_t u = size_t(i);
        if (c_sid[u] != c_first[u]) {
            const auto it = h.of_sid.find(int64_t(c_first[u]));
            if (it != h.of_sid.end()) cand_host[u] = int64_t(it->second);
            continue;
        }
        const double m_own = c_m200[u] > 0 ? c_m200[u] * ctx.to_msun : c_mass[u] * ctx.to_msun;
        const std::array<double, 3> p = position_of(c_pos, u, ctx.to_mpc, sn.box);
        double best = o.x_max;
        int64_t bh = -1;
        cl.within(p, o.x_max * h.rmax, [&](size_t k, double d) {
            if (h.row[k] == u || !(h.mass[k] > m_own)) return;
            const double x = d / h.r200[k];
            if (x < best || (x == best && int64_t(k) < bh)) {
                best = x;
                bh = int64_t(k);
            }
        });
        cand_host[u] = bh;
    }
    Candidates c;
    int64_t n_members = 0;
    for (size_t u = 0; u < cand_host.size(); u++) {
        if (cand_host[u] < 0) continue;
        c.row.push_back(u);
        c.host.push_back(size_t(cand_host[u]));
        c.member.push_back(c_sid[u] != c_first[u]);
        n_members += c.member.back();
    }
    say("lamina satellites: snapshot " + sn.snap_s + " (z = " + fmt_g(sn.z0, 4) + "): " + std::to_string(h.size()) + " hosts with M200" +
        (o.radius == "m200m" ? "m" : "c") + " >= " + fmt_g(double(o.host_min_particles) * subs.mp, 3) + " Msun; " +
        std::to_string(c.size()) + " candidate satellites (" + std::to_string(n_members) + " FoF members, " +
        std::to_string(int64_t(c.size()) - n_members) + " distinct halos within " + fmt_g(o.x_max) + " R200)");
    return c;
}

// ---- the branches
struct Merged {                                    // a satellite that merged into its host
    size_t host;
    int32_t snap_merge;
    Track track;
};

struct Branches {
    std::vector<HostTrack> host;                   // of each host
    std::vector<uint8_t> host_found;               // (0: not in the trees)
    std::vector<Track> cand;                       // of each candidate kept (--min-particles), else empty
    std::vector<uint8_t> cand_kept;
    std::vector<Merged> merged;
};

// one chunk of the trees, read whole
struct Chunk {
    Chunk(const SubLinkTrees& trees, int chunk, const std::string& mcol, const std::string& rcol)
        : chunk(chunk), rows(trees.chunk_rows(chunk)),
          R(trees.read_rows(chunk, 0, rows, {"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum",
                                             "FirstSubhaloInFOFGroupID", "SubhaloMass", "SubhaloPos", "SubhaloVel",
                                             "SubhaloVmax", mcol, rcol})),
          sid(R.at("SubhaloID").i), fprog(R.at("FirstProgenitorID").i), nprog(R.at("NextProgenitorID").i),
          snapn(R.at("SnapNum").i), first(R.at("FirstSubhaloInFOFGroupID").i), mass(R.at("SubhaloMass").f),
          tpos(R.at("SubhaloPos").f), tvel(R.at("SubhaloVel").f), tvmax(R.at("SubhaloVmax").f), tm200(R.at(mcol).f),
          tr200(R.at(rcol).f), peak(size_t(rows)) {
        // (progenitors come after their descendant)
        for (int64_t r = rows - 1; r >= 0; r--) {
            peak[size_t(r)] = mass[size_t(r)];
            const int64_t p = fprog[size_t(r)];
            if (p == -1) continue;
            const int64_t pr = prog_row(r, p);
            if (pr <= r || pr >= rows)
                throw std::runtime_error("a SubLink main-progenitor link leaves its tree (chunk " + std::to_string(chunk) +
                                         ", row " + std::to_string(r) + ")");
            peak[size_t(r)] = std::max(peak[size_t(r)], peak[size_t(pr)]);
        }
    }
    Chunk(const Chunk&) = delete;                  // (it refers to its own columns)

    // the main branch from a row on
    Track walk(int64_t row) const {
        Track t;
        for (int64_t r = row, hop = 0;; hop++) {
            if (r < 0 || r >= rows || hop > rows)
                throw std::runtime_error("a SubLink main branch leaves its tree (chunk " + std::to_string(chunk) + ")");
            t.push_back(point(r));
            const int64_t p = fprog[size_t(r)];
            if (p == -1) break;
            r = prog_row(r, p);
        }
        return t;
    }

    // the secondary progenitors of a branch of at least min_mass at their peak: the satellites that merged into it
    std::vector<Merged> merged_into(size_t host, int64_t row, double min_mass) const {
        std::vector<Merged> out;
        for (int64_t r = row, hop = 0;; hop++) {
            const int64_t p = fprog[size_t(r)];
            if (p == -1 || hop > rows) break;
            const int64_t pr = prog_row(r, p);
            for (int64_t s = nprog[size_t(pr)], n = 0; s != -1; n++) {
                const int64_t srow = prog_row(r, s);
                if (srow <= r || srow >= rows || n > rows)
                    throw std::runtime_error("a SubLink next-progenitor link leaves its tree (chunk " + std::to_string(chunk) + ")");
                if (peak[size_t(srow)] >= min_mass) out.push_back(Merged{host, int32_t(snapn[size_t(r)]), walk(srow)});
                s = nprog[size_t(srow)];
            }
            r = pr;
        }
        return out;
    }

    double mass_of(int64_t row, bool at_peak) const { return at_peak ? peak[size_t(row)] : mass[size_t(row)]; }
    int64_t prog_row(int64_t r, int64_t id) const { return r + (id - sid[size_t(r)]); }
    Pt point(int64_t r) const {
        Pt p;
        const size_t u = size_t(r);
        p.snap = int32_t(snapn[u]);
        p.sid = sid[u];
        p.first = first[u];
        for (int a = 0; a < 3; a++) {
            p.pos[a] = tpos[3 * u + size_t(a)];
            p.vel[a] = float(tvel[3 * u + size_t(a)]);
        }
        p.mass = float(mass[u]);
        p.vmax = float(tvmax[u]);
        if (first[u] == sid[u] && tm200[u] > 0 && tr200[u] > 0) {
            p.m200 = float(tm200[u]);
            p.r200 = float(tr200[u]);
        }
        return p;
    }
    int chunk;
    int64_t rows;
    SubLinkTrees::Rows R;
    const std::vector<int64_t>&sid, &fprog, &nprog, &snapn, &first;
    const std::vector<double>&mass, &tpos, &tvel, &tvmax, &tm200, &tr200;
    std::vector<double> peak;                      // the largest mass along each row's main branch
};

Branches read_branches(const Options& o, const Snapshot& sn, const SubLinkTrees& trees, const Subhalos& subs, const Hosts& h,
                       const Candidates& c) {
    const auto& c_subf = subs["SubfindID"];
    const int64_t snap = sn.snap;
    const size_t nh = h.size();
    std::vector<int64_t> raw;
    for (size_t k = 0; k < nh; k++) raw.push_back(snap * kSubLinkRawFactor + h.subfind[k]);
    for (size_t u : c.row) raw.push_back(snap * kSubLinkRawFactor + int64_t(c_subf[u]));
    const auto nodes = trees.find(raw);
    std::map<int, std::vector<std::pair<int64_t, int64_t>>> by_chunk;   // chunk -> (row, who: host k or -1 - cand)
    for (size_t k = 0; k < nh; k++) {
        const auto it = nodes.find(snap * kSubLinkRawFactor + h.subfind[k]);
        if (it != nodes.end()) by_chunk[it->second.chunk].push_back({it->second.row, int64_t(k)});
    }
    for (size_t j = 0; j < c.row.size(); j++) {
        const auto it = nodes.find(snap * kSubLinkRawFactor + int64_t(c_subf[c.row[j]]));
        if (it != nodes.end()) by_chunk[it->second.chunk].push_back({it->second.row, -1 - int64_t(j)});
    }
    Branches b;
    b.host.resize(nh);
    b.host_found.assign(nh, 0);
    b.cand.resize(c.size());
    b.cand_kept.assign(c.size(), 0);
    const double min_mass_raw = double(o.min_particles) * subs.mp_raw;
    for (const auto& entry : by_chunk) {      // no structured binding: clang cannot capture one in OpenMP
        const auto& list = entry.second;
        const int64_t rows = trees.chunk_rows(entry.first);
        say("lamina satellites: reading " + std::to_string(rows) + " tree rows of chunk " + std::to_string(entry.first) +
            " (about " + gb::disk(double(rows) * 128.0) + ")");
        const Chunk chunk(trees, entry.first, sn.mcol, sn.rcol);
        std::vector<std::vector<Merged>> found_merged(list.size());
        std::vector<std::string> errors(list.size());
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t t = 0; t < list.size(); t++) {
            try {
                const int64_t row = list[t].first, who = list[t].second;
                if (who >= 0) {
                    const size_t k = size_t(who);
                    HostTrack& H = b.host[k];
                    H.pts = chunk.walk(row);
                    H.at.assign(size_t(snap) + 1, -1);
                    for (size_t i = 0; i < H.pts.size(); i++) {
                        const int32_t s = H.pts[i].snap;
                        if (s >= 0 && s <= snap && H.at[size_t(s)] < 0) H.at[size_t(s)] = int32_t(i);
                    }
                    b.host_found[k] = 1;
                    if (!o.no_merged) found_merged[t] = chunk.merged_into(k, row, min_mass_raw);
                } else if (chunk.mass_of(row, o.select == "peak") >= min_mass_raw) {
                    const size_t j = size_t(-1 - who);
                    b.cand[j] = chunk.walk(row);
                    b.cand_kept[j] = 1;
                }
            } catch (const std::exception& e) {
                errors[t] = e.what();
            }
        }
        for (const std::string& e : errors)
            if (!e.empty()) throw std::runtime_error(e);
        for (auto& v : found_merged)
            for (auto& m : v) b.merged.push_back(std::move(m));
    }
    return b;
}

// the surviving satellites, as candidates: kept, their host's branch found
std::vector<size_t> survivors(const Options& o, const Candidates& c, const Branches& b) {
    std::vector<size_t> sat;
    for (size_t j = 0; j < c.size(); j++)
        if (b.cand_kept[j] && b.host_found[c.host[j]]) sat.push_back(j);
    const int64_t missing = std::count(b.host_found.begin(), b.host_found.end(), 0);
    say("lamina satellites: " + std::to_string(sat.size()) + " satellites with at least " + std::to_string(o.min_particles) +
        " particles " + (o.select == "peak" ? "at their peak" : "now") + ", " + std::to_string(b.merged.size()) + " merged into the hosts" +
        (missing ? "; " + std::to_string(missing) + " hosts not in the trees" : std::string()));
    if (sat.empty() && b.merged.empty()) throw Refused("no satellite is left");
    return sat;
}

// ---- the web at the hosts
struct Web {
    std::vector<double> ev, evec;                  // per host (3) and (3, 3), NaN without
    int64_t coarsen = 0, grid = 0;
    // |cos| of a satellite's infall direction with an axis at its host
    double cos_axis(const Orbit& o, size_t host, int axis) const {
        if (!std::isfinite(o.dir[0])) return kNan;
        const double* e = &evec[(host * 3 + size_t(axis)) * 3];
        if (!std::isfinite(e[0])) return kNan;
        return std::fabs(o.dir[0] * e[0] + o.dir[1] * e[1] + o.dir[2] * e[2]);
    }
};

Web web_at(const Options& o, const Snapshot& sn, const Hosts& h) {
    Web w;
    w.ev.assign(h.size() * 3, kNan);
    w.evec.assign(h.size() * 9, kNan);
    if (!sn.use_web) return w;
    const OutputInput& in = sn.in;
    if (std::fabs(in.full_box_mpc - sn.box) > 1e-4 * sn.box)
        throw Refused("the grids' box (" + fmt_g(in.full_box_mpc) + " Mpc) is not the trees' (" + fmt_g(sn.box) + " Mpc)");
    CatalogueOptions co;
    co.memory_gb = o.memory_gb;
    const int kp = blocks_that_fit(in, co, 24.0);
    if (!kp)
        throw Refused(in.root + ": the tidal tensor does not fit in " + plan_room_text(co) + ": give a larger --memory-gb or --web none");
    w.coarsen = kp;
    w.grid = in.n / kp;
    TidalFrame tf = density_environment(in, kp, sn.box, {}, o.web_smooth_mpc, h.pos).tidal;
    w.ev = std::move(tf.ev);
    w.evec = std::move(tf.evec);
    return w;
}

// ---- per satellite: its orbit's numbers, as the table has them
struct OrbitColumns {
    std::vector<int64_t> host, n_points, n_peri;
    std::vector<uint8_t> ever, censored, predicted;        // predicted: merged by now (Boylan-Kolchin et al. 2008)
    std::vector<int8_t> pre;
    std::vector<double> m_peak, z_inf, t_inf, x_peri, x_apo, mu, m_sat_inf, m_host_inf, eta, xc, tau_dyn, tau_bk, cos_e1, cos_e3;
    size_t size() const { return host.size(); }
    void add(const Orbit& o, size_t h, const Web& web, double t_snap) {
        host.push_back(int64_t(h));
        n_points.push_back(o.n_points);
        n_peri.push_back(o.n_peri);
        ever.push_back(o.ever_inside);
        censored.push_back(o.censored);
        predicted.push_back(std::isfinite(o.tau_bk) && o.t_inf + o.tau_bk <= t_snap ? 1 : 0);
        pre.push_back(o.preprocessed);
        m_peak.push_back(o.m_peak);
        z_inf.push_back(o.z_inf);
        t_inf.push_back(o.t_inf);
        x_peri.push_back(o.x_peri1);
        x_apo.push_back(o.x_apo1);
        mu.push_back(o.mu);
        m_sat_inf.push_back(o.m_sat_inf);
        m_host_inf.push_back(o.m_host_inf);
        eta.push_back(o.eta);
        xc.push_back(o.xc);
        tau_dyn.push_back(o.tau_dyn);
        tau_bk.push_back(o.tau_bk);
        cos_e1.push_back(web.cos_axis(o, h, 0));
        cos_e3.push_back(web.cos_axis(o, h, 2));
    }
};

struct Survivors : OrbitColumns {
    std::vector<int64_t> subfind;
    std::vector<uint8_t> member;
    std::vector<int8_t> cls;
    std::vector<double> x, vr, r, m_now, m_ratio, v_ratio, t_since, t_peri, t_apo, dir;
};

struct MergedSats : OrbitColumns {
    std::vector<int64_t> sid, snap_last, snap_merge;
    std::vector<double> t_merge, tau_merge;                // tau_merge: from infall on
};

Survivors survivor_numbers(const Snapshot& sn, const Subhalos& subs, const Candidates& c, const Branches& b, const std::vector<size_t>& sat,
                           const Web& web) {
    const Ctx ctx = sn.units();
    std::vector<Orbit> orbits(sat.size());
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < sat.size(); i++) orbits[i] = orbit_of(b.cand[sat[i]], b.host[c.host[sat[i]]], ctx);
    Survivors v;
    for (size_t i = 0; i < sat.size(); i++) {
        const Orbit& o = orbits[i];
        v.add(o, c.host[sat[i]], web, ctx.t_snap);
        v.subfind.push_back(int64_t(subs["SubfindID"][c.row[sat[i]]]));
        v.member.push_back(c.member[sat[i]]);
        v.cls.push_back(o.cls);
        v.x.push_back(o.x_now);
        v.vr.push_back(o.vr_now);
        v.r.push_back(o.r_now);
        v.m_now.push_back(o.m_now);
        v.m_ratio.push_back(o.m_peak > 0 ? o.m_now / o.m_peak : kNan);
        v.v_ratio.push_back(o.vmax_peak > 0 ? o.vmax_now / o.vmax_peak : kNan);
        v.t_since.push_back(std::isfinite(o.t_inf) ? ctx.t_snap - o.t_inf : kNan);
        v.t_peri.push_back(o.t_peri1);
        v.t_apo.push_back(o.t_apo1);
        v.dir.insert(v.dir.end(), o.dir, o.dir + 3);
    }
    return v;
}

MergedSats merged_numbers(const Snapshot& sn, const Branches& b, const Web& web) {
    const Ctx ctx = sn.units();
    std::vector<Orbit> orbits(b.merged.size());
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < b.merged.size(); i++) orbits[i] = orbit_of(b.merged[i].track, b.host[b.merged[i].host], ctx);
    MergedSats m;
    for (size_t i = 0; i < b.merged.size(); i++) {
        const Merged& M = b.merged[i];
        const Orbit& o = orbits[i];
        m.add(o, M.host, web, ctx.t_snap);
        m.sid.push_back(M.track.front().sid);
        m.snap_last.push_back(M.track.front().snap);
        m.snap_merge.push_back(M.snap_merge);
        m.t_merge.push_back(sn.st.ok(M.snap_merge) ? sn.st.t[size_t(M.snap_merge)] : kNan);
        m.tau_merge.push_back(std::isfinite(o.t_inf) ? m.t_merge.back() - o.t_inf : kNan);
    }
    return m;
}

// The layout of one row's statistics vector.
struct Layout {
    size_t nx, nt, nmu;
    size_t ever() const { return 0; }
    size_t peri() const { return nx; }
    size_t mloss() const { return 2 * nx; }
    size_t vloss() const { return 2 * nx + nt; }
    size_t xperi() const { return 2 * nx + 2 * nt; }
    size_t apo() const { return xperi() + 1; }                 // 3 percentiles
    size_t fmerged() const { return apo() + 3; }
    size_t fpred() const { return fmerged() + nmu; }
    size_t tau() const { return fpred() + nmu; }
    size_t tsince() const { return tau() + nmu; }               // classes 1, 2, 3
    size_t pre() const { return tsince() + 3; }
    size_t cosv() const { return pre() + 1; }                   // e_1, e_3
    size_t size() const { return cosv() + 2; }
};

// The statistics of a set of satellites (repeats allowed, as a bootstrap over hosts draws them): values and, beside,
// how many satellites each one rests on.
void row_stats(const Survivors& v, const MergedSats& m, const Layout& L, const Options& o, const std::vector<size_t>& S,
               const std::vector<size_t>& M, std::vector<double>& val, std::vector<double>& cnt) {
    val.assign(L.size(), kNan);
    cnt.assign(L.size(), 0.0);
    std::vector<double> n_x(L.nx, 0), n_ever(L.nx, 0), n_peri(L.nx, 0);
    std::vector<std::vector<double>> ml(L.nt), vl(L.nt), taus(L.nmu);
    std::vector<double> n_mu(L.nmu, 0), n_merged(L.nmu, 0), n_pred(L.nmu, 0);
    std::vector<double> xp, apo, ts[3], c1, c3;
    double n_pre = 0, n_pre_known = 0;
    for (size_t i : S) {
        const int64_t bx = bin_of(o.x_edges, v.x[i]);
        if (bx >= 0) {
            n_x[size_t(bx)] += 1;
            n_ever[size_t(bx)] += v.ever[i];
            n_peri[size_t(bx)] += v.n_peri[i] >= 1 ? 1 : 0;
        }
        const double tsn = v.t_since[i];
        const int64_t bt = bin_of(o.t_edges, tsn);
        if (bt >= 0) {
            if (std::isfinite(v.m_ratio[i])) ml[size_t(bt)].push_back(v.m_ratio[i]);
            if (std::isfinite(v.v_ratio[i])) vl[size_t(bt)].push_back(v.v_ratio[i]);
        }
        if (std::isfinite(v.x_peri[i])) xp.push_back(v.x_peri[i]);
        const double mu = v.mu[i];
        if (std::isfinite(v.x_apo[i]) && mu < o.splash_mu_max) apo.push_back(v.x_apo[i]);
        if (std::isfinite(v.t_inf[i]) && std::isfinite(v.tau_bk[i])) {
            const int64_t bm = bin_of(o.mu_edges, mu);
            if (bm >= 0) {
                n_mu[size_t(bm)] += 1;
                n_pred[size_t(bm)] += v.predicted[i];
            }
        }
        const int8_t cl = v.cls[i];
        if (cl >= 1 && std::isfinite(tsn)) ts[cl - 1].push_back(tsn);
        if (v.pre[i] >= 0) {
            n_pre_known += 1;
            n_pre += v.pre[i];
        }
        if (std::isfinite(v.cos_e1[i])) c1.push_back(v.cos_e1[i]);
        if (std::isfinite(v.cos_e3[i])) c3.push_back(v.cos_e3[i]);
    }
    for (size_t i : M) {
        const double mu = m.mu[i];
        if (std::isfinite(m.x_apo[i]) && mu < o.splash_mu_max) apo.push_back(m.x_apo[i]);
        if (std::isfinite(m.t_inf[i]) && std::isfinite(m.tau_bk[i])) {
            const int64_t bm = bin_of(o.mu_edges, mu);
            if (bm >= 0) {
                n_mu[size_t(bm)] += 1;
                n_merged[size_t(bm)] += 1;
                n_pred[size_t(bm)] += m.predicted[i];
                const double tm = m.tau_merge[i];
                if (tm > 0) taus[size_t(bm)].push_back(std::log10(tm / m.tau_bk[i]));
            }
        }
        if (std::isfinite(m.cos_e1[i])) c1.push_back(m.cos_e1[i]);
        if (std::isfinite(m.cos_e3[i])) c3.push_back(m.cos_e3[i]);
    }
    for (size_t b = 0; b < L.nx; b++) {
        cnt[L.ever() + b] = cnt[L.peri() + b] = n_x[b];
        if (n_x[b] > 0) {
            val[L.ever() + b] = n_ever[b] / n_x[b];
            val[L.peri() + b] = n_peri[b] / n_x[b];
        }
    }
    for (size_t b = 0; b < L.nt; b++) {
        cnt[L.mloss() + b] = double(ml[b].size());
        cnt[L.vloss() + b] = double(vl[b].size());
        val[L.mloss() + b] = np_median(ml[b]);
        val[L.vloss() + b] = np_median(vl[b]);
    }
    cnt[L.xperi()] = double(xp.size());
    val[L.xperi()] = np_median(xp);
    for (int k = 0; k < 3; k++) cnt[L.apo() + size_t(k)] = double(apo.size());
    if (!apo.empty()) {
        const std::vector<double> pc = np_percentiles(apo, {kApoPercentiles[0], kApoPercentiles[1], kApoPercentiles[2]});
        for (int k = 0; k < 3; k++) val[L.apo() + size_t(k)] = pc[size_t(k)];
    }
    for (size_t b = 0; b < L.nmu; b++) {
        cnt[L.fmerged() + b] = cnt[L.fpred() + b] = n_mu[b];
        if (n_mu[b] > 0) {
            val[L.fmerged() + b] = n_merged[b] / n_mu[b];
            val[L.fpred() + b] = n_pred[b] / n_mu[b];
        }
        cnt[L.tau() + b] = double(taus[b].size());
        val[L.tau() + b] = np_median(taus[b]);
    }
    for (int k = 0; k < 3; k++) {
        cnt[L.tsince() + size_t(k)] = double(ts[k].size());
        val[L.tsince() + size_t(k)] = np_median(ts[k]);
    }
    cnt[L.pre()] = n_pre_known;
    if (n_pre_known > 0) val[L.pre()] = n_pre / n_pre_known;
    cnt[L.cosv()] = double(c1.size());
    cnt[L.cosv() + 1] = double(c3.size());
    val[L.cosv()] = np_median(c1);
    val[L.cosv() + 1] = np_median(c3);
}

// ---- the stacks: a row per host-mass bin and one of all hosts
struct Stacks {
    Layout L;
    size_t rows = 0;
    std::vector<int64_t> hosts, sats, merged, by_class, n_peri, ps_count;
    std::vector<double> stat, stat_n, hist_xperi, hist_cos, ps_tsince;
};
const std::vector<double> kPeriEdges = even_edges(0.0, 1.0, kPeriHist), kCosEdges = even_edges(0.0, 1.0, kCosBins);

// the distributions of a row's first pericentres and infall directions
void row_histograms(const Survivors& v, const MergedSats& m, const std::vector<size_t>& S, const std::vector<size_t>& M, size_t row,
                    Stacks& k) {
    std::vector<double> xp, c1, c3;
    for (size_t i : S) {
        xp.push_back(v.x_peri[i]);
        c1.push_back(v.cos_e1[i]);
        c3.push_back(v.cos_e3[i]);
    }
    for (size_t i : M) {
        c1.push_back(m.cos_e1[i]);
        c3.push_back(m.cos_e3[i]);
    }
    const auto hx = figstats::histogram_share(xp, kPeriEdges), h1 = figstats::histogram_share(c1, kCosEdges),
               h3 = figstats::histogram_share(c3, kCosEdges);
    std::copy(hx.begin(), hx.end(), k.hist_xperi.begin() + long(row * kPeriHist));
    std::copy(h1.begin(), h1.end(), k.hist_cos.begin() + long(row * 2 * kCosBins));
    std::copy(h3.begin(), h3.end(), k.hist_cos.begin() + long((row * 2 + 1) * kCosBins));
}

// the phase-space diagram: a row's satellites per class and cell, and the median time since their infall
void row_phase_space(const Survivors& v, const std::vector<size_t>& S, double x_max, size_t row, Stacks& k) {
    std::vector<std::vector<double>> cell(size_t(kPsX * kPsV));
    for (size_t i : S) {
        if (!std::isfinite(v.x[i]) || !std::isfinite(v.vr[i]) || v.cls[i] < 0) continue;
        if (v.x[i] < 0 || v.x[i] >= x_max || v.vr[i] < -kPsVmax || v.vr[i] >= kPsVmax) continue;
        const int64_t ix = std::min<int64_t>(kPsX - 1, int64_t(v.x[i] / x_max * kPsX));
        const int64_t iv = std::min<int64_t>(kPsV - 1, int64_t((v.vr[i] + kPsVmax) / (2.0 * kPsVmax) * kPsV));
        k.ps_count[((row * kClasses + size_t(v.cls[i])) * kPsX + size_t(ix)) * kPsV + size_t(iv)]++;
        if (std::isfinite(v.t_since[i])) cell[size_t(ix * kPsV + iv)].push_back(v.t_since[i]);
    }
    for (size_t c = 0; c < cell.size(); c++)
        if (int64_t(cell[c].size()) >= kPsMinCell) k.ps_tsince[row * kPsX * kPsV + c] = np_median(cell[c]);
}

Stacks stack_hosts(const Options& o, const Hosts& h, const std::vector<uint8_t>& host_found, const Survivors& v, const MergedSats& m) {
    std::vector<std::vector<size_t>> host_sats(h.size()), host_merged(h.size());
    for (size_t i = 0; i < v.size(); i++) host_sats[size_t(v.host[i])].push_back(i);
    for (size_t i = 0; i < m.size(); i++) host_merged[size_t(m.host[i])].push_back(i);
    auto satellites_of = [&](const std::vector<size_t>& hosts, std::vector<size_t>& surviving, std::vector<size_t>& merged) {
        for (size_t k : hosts) {
            surviving.insert(surviving.end(), host_sats[k].begin(), host_sats[k].end());
            merged.insert(merged.end(), host_merged[k].begin(), host_merged[k].end());
        }
    };
    Stacks k;
    k.L = Layout{o.x_edges.size() - 1, o.t_edges.size() - 1, o.mu_edges.size() - 1};
    k.rows = h.mass_edges.size() + 1;
    const size_t NM = k.rows, NS = k.L.size();
    for (auto* a : {&k.hosts, &k.sats, &k.merged}) a->assign(NM, 0);
    k.by_class.assign(NM * kClasses, 0);
    k.n_peri.assign(NM * kNPeriBins, 0);
    k.ps_count.assign(NM * kClasses * kPsX * kPsV, 0);
    k.stat.assign(NM * NS * 3, kNan);
    k.stat_n.assign(NM * NS, 0.0);
    k.hist_xperi.assign(NM * kPeriHist, kNan);
    k.hist_cos.assign(NM * 2 * kCosBins, kNan);
    k.ps_tsince.assign(NM * kPsX * kPsV, kNan);
    NumpyRng rng(o.seed);
    for (size_t row = 0; row < NM; row++) {
        std::vector<size_t> hs;
        for (size_t q = 0; q < h.size(); q++)
            if (host_found[q] && (row + 1 == NM || h.bin[q] == int64_t(row))) hs.push_back(q);
        k.hosts[row] = int64_t(hs.size());
        std::vector<size_t> S, M;
        satellites_of(hs, S, M);
        k.sats[row] = int64_t(S.size());
        k.merged[row] = int64_t(M.size());
        for (size_t i : S) {
            if (v.cls[i] >= 0) k.by_class[row * kClasses + size_t(v.cls[i])]++;
            k.n_peri[row * kNPeriBins + size_t(std::min<int64_t>(v.n_peri[i], kNPeriBins - 1))]++;
        }
        if (hs.empty()) continue;
        std::vector<double> full, fcnt;
        row_stats(v, m, k.L, o, S, M, full, fcnt);
        const std::vector<std::vector<double>> boots = bootstrap(hs, o.n_boot, rng, [&](const std::vector<size_t>& hosts) {
            std::vector<size_t> bs, bm;
            satellites_of(hosts, bs, bm);
            std::vector<double> val, cnt;
            row_stats(v, m, k.L, o, bs, bm, val, cnt);
            return val;
        });
        for (size_t j = 0; j < NS; j++) {
            k.stat_n[row * NS + j] = fcnt[j];
            if (fcnt[j] >= double(o.min_count))
                put_with_band(&k.stat[(row * NS + j) * 3], full, boots, [j](const std::vector<double>& s) { return s[j]; });
        }
        row_histograms(v, m, S, M, row, k);
        row_phase_space(v, S, o.x_max, row, k);
    }
    return k;
}

// ---- example orbits about the most massive host with satellites
struct Examples {
    int64_t host = -1;
    std::vector<int64_t> snaps, sat;               // the snapshots with a known time; the satellites
    std::vector<double> x;                         // (satellites, snapshots): r / R200
};

Examples example_orbits(const Options& o, const Snapshot& sn, const Hosts& h, const Branches& b, const std::vector<size_t>& sat,
                        const Survivors& v) {
    Examples ex;
    std::vector<uint8_t> has_sats(h.size(), 0);
    for (int64_t k : v.host) has_sats[size_t(k)] = 1;
    for (size_t k = 0; k < h.size(); k++)
        if (has_sats[k] && (ex.host < 0 || h.mass[k] > h.mass[size_t(ex.host)])) ex.host = int64_t(k);
    for (int64_t s = 0; s <= sn.snap; s++)
        if (sn.st.ok(s)) ex.snaps.push_back(s);
    if (ex.host < 0 || o.n_examples <= 0) return ex;
    std::vector<size_t> cands;
    for (size_t i = 0; i < v.size(); i++)
        if (v.host[i] == ex.host && v.n_points[i] >= 3) cands.push_back(i);
    const size_t nst = ex.snaps.size();
    const Ctx ctx = sn.units();
    std::stable_sort(cands.begin(), cands.end(), [&](size_t i, size_t j) { return v.m_peak[i] > v.m_peak[j]; });
    if (cands.size() > size_t(o.n_examples)) cands.resize(size_t(o.n_examples));
    std::vector<int64_t> col_of(size_t(sn.snap) + 1, -1);
    for (size_t c = 0; c < nst; c++) col_of[size_t(ex.snaps[c])] = int64_t(c);
    ex.x.assign(cands.size() * nst, kNan);
    for (size_t e = 0; e < cands.size(); e++) {
        std::vector<std::pair<int32_t, double>> xs;
        orbit_of(b.cand[sat[cands[e]]], b.host[size_t(ex.host)], ctx, &xs);
        for (const auto& [s, x] : xs)
            if (col_of[size_t(s)] >= 0) ex.x[e * nst + size_t(col_of[size_t(s)])] = x;
        ex.sat.push_back(int64_t(cands[e]));
    }
    return ex;
}

// ---- the table
void write_head(TableWriter& tw, const Options& o, const Snapshot& sn, const std::string& trees_dir, const Subhalos& subs, const Hosts& h,
                const Candidates& c, const Branches& b, const Web& w, size_t n_sats, const std::vector<int64_t>& snaps) {
    tw.attr("format", "lamina-satellites-1");
    tw.attr("output", o.path);
    tw.attr("snapdir", sn.snapdir.generic_string());
    tw.attr("sim", sn.sim_root.filename().generic_string());
    tw.attr("snap", sn.snap);
    tw.attr("redshift", sn.z0);
    tw.attr("age_gyr", sn.t_snap());
    tw.attr("box_mpc", sn.box);
    tw.attr("hubble", sn.cosmo.h);
    theory::write_cosmology(tw, sn.cosmo, "snapshot");
    tw.attr("trees", trees_dir);
    tw.attr("radius", o.radius);
    tw.attr("select", o.select);
    tw.attr("particle_mass_msun", subs.mp);
    tw.attr("host_min_particles", o.host_min_particles);
    tw.attr("min_particles", o.min_particles);
    tw.attr("x_max", o.x_max);
    tw.attr("merged", int64_t(!o.no_merged));
    tw.attr("splash_mu_max", o.splash_mu_max);
    tw.attr("web", sn.use_web ? "tidal" : "none");
    tw.attr("web_smooth_mpc", o.web_smooth_mpc);
    tw.attr("web_grid", w.grid);
    tw.attr("web_coarsen", w.coarsen);
    tw.attr("n_hosts", int64_t(h.size()));
    tw.attr("n_hosts_missing", int64_t(std::count(b.host_found.begin(), b.host_found.end(), 0)));
    tw.attr("n_candidates", int64_t(c.size()));
    tw.attr("n_satellites", int64_t(n_sats));
    tw.attr("n_merged", int64_t(b.merged.size()));
    tw.attr("n_boot", int64_t(o.n_boot));
    tw.attr("seed", int64_t(o.seed));
    tw.attr("min_count", int64_t(o.min_count));
    tw.attr("bk08", "tau/tau_dyn = 0.216 (Mh/Ms)^1.3 / ln(1+Mh/Ms) exp(1.9 eta) (r_c/R200)^1.0, tau_dyn = R200/V200");
    tw.f64("mass_edges", h.mass_edges);
    tw.f64("x_edges", o.x_edges);
    tw.f64("t_edges", o.t_edges);
    tw.f64("mu_edges", o.mu_edges);
    tw.f64("peri_edges", kPeriEdges);
    tw.f64("cos_edges", kCosEdges);
    tw.f64("apo_percentiles", std::vector<double>(kApoPercentiles, kApoPercentiles + 3));
    tw.strings("class_names", std::vector<std::string>(kClassNames, kClassNames + kClasses));
    tw.i64("snaps", snaps);
    std::vector<double> zt, tt;
    for (int64_t s : snaps) {
        zt.push_back(sn.st.z[size_t(s)]);
        tt.push_back(sn.st.t[size_t(s)]);
    }
    tw.f64("snap_redshift", zt);
    tw.f64("snap_t_gyr", tt);
}

void write_hosts(TableWriter& tw, const Hosts& h, const std::vector<uint8_t>& found, const Survivors& v, const MergedSats& m, const Web* web) {
    const size_t nh = h.size();
    std::vector<int64_t> n_sats(nh, 0), n_merged(nh, 0);
    for (int64_t k : v.host) n_sats[size_t(k)]++;
    for (int64_t k : m.host) n_merged[size_t(k)]++;
    std::vector<double> hp;
    for (const auto& p : h.pos) hp.insert(hp.end(), p.begin(), p.end());
    tw.i64("host_subfind", h.subfind);
    tw.f64("host_pos_mpc", hp, {hsize_t(nh), 3});
    tw.f64("host_mass_msun", h.mass);
    tw.f64("host_r200_mpc", h.r200);
    tw.i64("host_mass_bin", h.bin);
    tw.u8("host_in_trees", found);
    tw.i64("host_n_satellites", n_sats);
    tw.i64("host_n_merged", n_merged);
    if (web) {
        tw.f64("host_tidal_ev", web->ev, {hsize_t(nh), 3});
        tw.f64("host_tidal_evec", web->evec, {hsize_t(nh), 3, 3});
    }
}

void write_survivors(TableWriter& tw, const Survivors& v) {
    tw.i64("sat_subfind", v.subfind);
    tw.i64("sat_host", v.host);
    tw.u8("sat_member", v.member);
    tw.i64("sat_n_points", v.n_points);
    tw.i8("sat_class", v.cls);
    tw.f64("sat_x", v.x);
    tw.f64("sat_vr", v.vr);
    tw.f64("sat_r_mpc", v.r);
    tw.f64("sat_mass_msun", v.m_now);
    tw.f64("sat_peak_mass_msun", v.m_peak);
    tw.f64("sat_mass_ratio", v.m_ratio);
    tw.f64("sat_vmax_ratio", v.v_ratio);
    tw.u8("sat_ever_inside", v.ever);
    tw.u8("sat_censored", v.censored);
    tw.f64("sat_z_infall", v.z_inf);
    tw.f64("sat_t_infall_gyr", v.t_inf);
    tw.f64("sat_t_since_infall_gyr", v.t_since);
    tw.i64("sat_n_peri", v.n_peri);
    tw.f64("sat_t_peri1_gyr", v.t_peri);
    tw.f64("sat_x_peri1", v.x_peri);
    tw.f64("sat_t_apo1_gyr", v.t_apo);
    tw.f64("sat_x_apo1", v.x_apo);
    tw.f64("sat_mu_infall", v.mu);
    tw.f64("sat_mass_infall_msun", v.m_sat_inf);
    tw.f64("sat_host_mass_infall_msun", v.m_host_inf);
    tw.f64("sat_eta", v.eta);
    tw.f64("sat_xc", v.xc);
    tw.f64("sat_tau_dyn_gyr", v.tau_dyn);
    tw.f64("sat_tau_bk08_gyr", v.tau_bk);
    tw.u8("sat_merged_predicted", v.predicted);
    tw.i8("sat_preprocessed", v.pre);
    tw.f64("sat_infall_dir", v.dir, {hsize_t(v.size()), 3});
    tw.f64("sat_cos_e1", v.cos_e1);
    tw.f64("sat_cos_e3", v.cos_e3);
}

void write_merged(TableWriter& tw, const MergedSats& m) {
    tw.i64("mrg_subhalo_id", m.sid);
    tw.i64("mrg_snap_last", m.snap_last);
    tw.i64("mrg_snap_merge", m.snap_merge);
    tw.i64("mrg_host", m.host);
    tw.i64("mrg_n_points", m.n_points);
    tw.u8("mrg_ever_inside", m.ever);
    tw.u8("mrg_censored", m.censored);
    tw.f64("mrg_z_infall", m.z_inf);
    tw.f64("mrg_t_infall_gyr", m.t_inf);
    tw.f64("mrg_t_merge_gyr", m.t_merge);
    tw.f64("mrg_tau_merge_gyr", m.tau_merge);
    tw.i64("mrg_n_peri", m.n_peri);
    tw.f64("mrg_x_peri1", m.x_peri);
    tw.f64("mrg_x_apo1", m.x_apo);
    tw.f64("mrg_mu_infall", m.mu);
    tw.f64("mrg_mass_infall_msun", m.m_sat_inf);
    tw.f64("mrg_host_mass_infall_msun", m.m_host_inf);
    tw.f64("mrg_peak_mass_msun", m.m_peak);
    tw.f64("mrg_eta", m.eta);
    tw.f64("mrg_xc", m.xc);
    tw.f64("mrg_tau_dyn_gyr", m.tau_dyn);
    tw.f64("mrg_tau_bk08_gyr", m.tau_bk);
    tw.u8("mrg_merged_predicted", m.predicted);
    tw.i8("mrg_preprocessed", m.pre);
    tw.f64("mrg_cos_e1", m.cos_e1);
    tw.f64("mrg_cos_e3", m.cos_e3);
}

void write_stacks(TableWriter& tw, const Stacks& k, double x_max) {
    const Layout& L = k.L;
    const hsize_t NM = k.rows;
    const std::vector<std::string> stat_names{"ever_inside", "peri_passed", "mass_ratio", "vmax_ratio", "x_peri1",
                                              "x_apo1_pct", "merged", "merged_predicted", "log_tau_ratio",
                                              "t_since_infall", "preprocessed", "cos_infall"};
    tw.strings("stat_names", stat_names);
    const std::vector<int64_t> offs{int64_t(L.ever()),    int64_t(L.peri()),   int64_t(L.mloss()), int64_t(L.vloss()),
                                    int64_t(L.xperi()),   int64_t(L.apo()),    int64_t(L.fmerged()), int64_t(L.fpred()),
                                    int64_t(L.tau()),     int64_t(L.tsince()), int64_t(L.pre()),   int64_t(L.cosv()),
                                    int64_t(L.size())};
    tw.i64("stat_offsets", offs);
    tw.i64("count_hosts", k.hosts);
    tw.i64("count_satellites", k.sats);
    tw.i64("count_merged", k.merged);
    tw.i64("count_class", k.by_class, {hsize_t(NM), hsize_t(kClasses)});
    tw.i64("count_n_peri", k.n_peri, {hsize_t(NM), hsize_t(kNPeriBins)});
    tw.f64("stat", k.stat, {hsize_t(NM), hsize_t(L.size()), 3});
    tw.f64("stat_n", k.stat_n, {hsize_t(NM), hsize_t(L.size())});
    tw.f64("hist_x_peri1", k.hist_xperi, {hsize_t(NM), hsize_t(kPeriHist)});
    tw.f64("hist_cos_infall", k.hist_cos, {hsize_t(NM), 2, hsize_t(kCosBins)});
    tw.attr("ps_x_max", x_max);
    tw.attr("ps_vr_max", kPsVmax);
    tw.i64("ps_count", k.ps_count, {hsize_t(NM), hsize_t(kClasses), hsize_t(kPsX), hsize_t(kPsV)});
    tw.f64("ps_t_since_infall", k.ps_tsince, {hsize_t(NM), hsize_t(kPsX), hsize_t(kPsV)});
}

void measure_and_write(const Options& o) {
    const Snapshot sn = read_snapshot(o);
    const std::string trees_dir = o.trees_dir.empty() ? SubLinkTrees::find_dir(sn.sim_root.generic_string()) : o.trees_dir;
    const SubLinkTrees trees(trees_dir);
    const Subhalos subs = read_subhalos(sn, trees);
    const Hosts h = find_hosts(o, sn, subs);
    const Candidates c = find_candidates(o, sn, subs, h);
    const Branches b = read_branches(o, sn, trees, subs, h, c);
    const std::vector<size_t> sat = survivors(o, c, b);
    const Web web = web_at(o, sn, h);
    const Survivors v = survivor_numbers(sn, subs, c, b, sat, web);
    const MergedSats m = merged_numbers(sn, b, web);
    const Stacks k = stack_hosts(o, h, b.host_found, v, m);
    const Examples ex = example_orbits(o, sn, h, b, sat, v);
    TableWriter tw(o.out);
    write_head(tw, o, sn, trees_dir, subs, h, c, b, web, sat.size(), ex.snaps);
    write_hosts(tw, h, b.host_found, v, m, sn.use_web ? &web : nullptr);
    write_survivors(tw, v);
    write_merged(tw, m);
    write_stacks(tw, k, o.x_max);
    tw.attr("example_host", ex.host);
    tw.i64("example_sat", ex.sat);
    tw.f64("example_x", ex.x, {hsize_t(ex.sat.size()), hsize_t(ex.snaps.size())});
    tw.close();
    const Layout& L = k.L;
    const size_t a = k.rows - 1;
    auto cls_n = [&](int cls) { return std::to_string(k.by_class[a * kClasses + size_t(cls)]); };
    auto sv_at = [&](size_t j) { return fmt_g(k.stat[(a * L.size() + j) * 3], 3); };
    say("lamina satellites: " + std::to_string(k.sats[a]) + " satellites of " + std::to_string(k.hosts[a]) +
        " hosts: " + cls_n(0) + " infalling, " + cls_n(1) + " on first approach, " + cls_n(2) + " orbiting, " + cls_n(3) +
        " backsplash; first pericentre median " + sv_at(L.xperi()) + " R200, first apocentres (mu < " +
        fmt_g(o.splash_mu_max) + ") 50/75/87% " + sv_at(L.apo()) + "/" + sv_at(L.apo() + 1) + "/" + sv_at(L.apo() + 2) +
        " R200; " + std::to_string(k.merged[a]) + " merged; pre-processed " + sv_at(L.pre()) + " -> " + o.out);
}

}  // namespace

int run_satellites(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden, all;
    hidden.add_options()("path", po::value(&o.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("satellites", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina satellites: " + why);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const Refused& e) {
        say(std::string("lamina satellites: ") + e.what());
    } catch (const std::exception& e) {
        say("lamina satellites: " + o.path + ": " + e.what());
    }
    return 1;
}

}  // namespace lamina
