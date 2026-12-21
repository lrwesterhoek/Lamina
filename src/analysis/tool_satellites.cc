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

#include "cli.h"
#include "grid_input.h"
#include "groupcat.h"
#include "h5util.h"
#include "halo_env.h"
#include "npstats.h"
#include "spectral.h"
#include "sublink.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

const double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kG = 4.30091727e-9;            // Mpc (km/s)^2 / Msun
constexpr double kGyrPerMpcKms = 977.792221;    // Mpc / (km/s) in Gyr
// Boylan-Kolchin, Ma & Quataert (2008, MNRAS 383, 93), eq. 6
constexpr double kBkA = 0.216, kBkB = 1.3, kBkC = 1.9, kBkD = 1.0;
constexpr int kClasses = 4;
const char* const kClassNames[kClasses] = {"infalling", "first approach", "orbiting", "backsplash"};
constexpr int kPsX = 30, kPsV = 30;             // the phase-space diagram's cells
constexpr double kPsVmax = 3.0;                 // its v_r / V200 range: -3 .. 3
constexpr int kPeriHist = 20, kNPeriBins = 7, kCosBins = 10;
constexpr int64_t kPsMinCell = 3;               // satellites a cell needs for its median time since infall
const double kApoPercentiles[3] = {50.0, 75.0, 87.0};

bool increasing(const std::vector<double>& v, size_t at_least) {
    if (v.size() < at_least) return false;
    for (size_t i = 1; i < v.size(); i++)
        if (!(v[i] > v[i - 1])) return false;
    return true;
}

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
    struct Q {
        double t, a, dx[3], rc, rp, Rp, x, v[3], vr, V, Mh, msat;
        int64_t sfirst, ssid, hfirst;
        int32_t snap;
    };
    std::vector<Q> q;
    q.reserve(sat.size());
    const SnapTimes& st = *c.st;
    for (auto it = sat.rbegin(); it != sat.rend(); ++it) {
        const int64_t s = it->snap;
        if (!st.ok(s) || size_t(s) >= host.at.size() || host.at[size_t(s)] < 0) continue;
        const Pt& h = host.pts[size_t(host.at[size_t(s)])];
        Q e;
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
        if (xs) xs->push_back({e.snap, e.x});
    }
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
    if (first_in >= 0 && !o.censored) {
        const Q& A = q[size_t(p)];
        const Q& B = q[size_t(first_in)];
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
        for (size_t k = 0; k <= size_t(p); k++) ms = std::max(ms, q[k].msat);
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
        for (size_t k = 0; k <= size_t(p); k++)
            if (q[k].sfirst != q[k].ssid && q[k].sfirst != q[k].hfirst) o.preprocessed = 1;
    }
    // pericentres (inside R200, from the first point inside on) and the first apocentre after the first one
    int64_t k_peri1 = -1;
    auto radius_at = [&](size_t k, double tv) {      // R200 (physical) at time tv about point k, linear in time
        const size_t j = tv <= q[k].t ? k - 1 : k + 1;
        const double w = (tv - q[k].t) / (q[j].t - q[k].t);
        return lerp(q[k].Rp, q[j].Rp, w);
    };
    if (first_in >= 0) {
        for (size_t k = std::max<size_t>(1, size_t(first_in)); k + 1 < K; k++) {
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
        if (k_peri1 >= 0)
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
    const Q& L = q.back();
    o.x_now = L.x;
    o.vr_now = L.V > 0 ? L.vr / L.V : kNan;
    o.r_now = L.rp;
    if (!o.ever_inside) o.cls = 0;
    else if (std::isfinite(L.x) && L.x <= 1.0) o.cls = int8_t(o.n_peri >= 1 ? 2 : 1);
    else o.cls = 3;
    return o;
}

// 16/84% of the finite values (NaN when fewer than two)
std::array<double, 2> band(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.size() < 2) return {kNan, kNan};
    const std::vector<double> q = np_percentiles(v, {16.0, 84.0});
    return {q[0], q[1]};
}

double median_of(std::vector<double>& v) { return v.empty() ? kNan : np_median(v); }

// a normalised histogram (density) of the finite values in 'edges'
std::vector<double> histogram(const std::vector<double>& v, const std::vector<double>& edges) {
    const size_t nb = edges.size() - 1;
    std::vector<double> h(nb, 0.0);
    int64_t n = 0;
    for (double x : v) {
        if (!std::isfinite(x)) continue;
        n++;
        if (x < edges.front() || x > edges.back()) continue;
        size_t b = size_t(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin());
        b = b == 0 ? 0 : std::min(b - 1, nb - 1);
        h[b] += 1.0;
    }
    if (n)
        for (size_t b = 0; b < nb; b++) h[b] /= double(n) * (edges[b + 1] - edges[b]);
    return h;
}

std::vector<double> linspace(double lo, double hi, int n) {
    std::vector<double> e(size_t(n) + 1);
    for (int i = 0; i <= n; i++) e[size_t(i)] = lo + (hi - lo) * double(i) / double(n);
    e.back() = hi;
    return e;
}

// the bin of x in closed-open bins [e_i, e_i+1), the last one closed; -1 outside
int64_t bin_of(const std::vector<double>& e, double x) {
    if (!std::isfinite(x) || x < e.front() || x > e.back()) return -1;
    const int64_t b = int64_t(std::upper_bound(e.begin(), e.end(), x) - e.begin()) - 1;
    return std::min<int64_t>(b, int64_t(e.size()) - 2);
}

// The per-satellite values the stacks read: the surviving satellites (s) and the merged ones (m).
struct SatValues {
    const std::vector<double>*x_now, *t_since, *m_ratio, *v_ratio, *x_peri1, *x_apo1, *mu, *tau_bk, *t_inf, *cos_e1,
        *cos_e3;
    const std::vector<int64_t>* n_peri;
    const std::vector<uint8_t>*ever, *pred;
    const std::vector<int8_t>*cls, *pre;
    const std::vector<double>*m_x_apo1, *m_mu, *m_tau_bk, *m_t_inf, *m_tau_meas, *m_cos_e1, *m_cos_e3;
    const std::vector<uint8_t>* m_pred;
};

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

struct StatParams {
    std::vector<double> x_edges, t_edges, mu_edges;
    double splash_mu_max = 0.03;
};

// The statistics of a set of satellites (repeats allowed, as a bootstrap over hosts draws them): values and, beside,
// how many satellites each one rests on.
void row_stats(const SatValues& v, const Layout& L, const StatParams& P, const std::vector<size_t>& S,
               const std::vector<size_t>& M, std::vector<double>& val, std::vector<double>& cnt) {
    val.assign(L.size(), kNan);
    cnt.assign(L.size(), 0.0);
    std::vector<double> n_x(L.nx, 0), n_ever(L.nx, 0), n_peri(L.nx, 0);
    std::vector<std::vector<double>> ml(L.nt), vl(L.nt), taus(L.nmu);
    std::vector<double> n_mu(L.nmu, 0), n_merged(L.nmu, 0), n_pred(L.nmu, 0);
    std::vector<double> xp, apo, ts[3], c1, c3;
    double n_pre = 0, n_pre_known = 0;
    for (size_t i : S) {
        const int64_t bx = bin_of(P.x_edges, (*v.x_now)[i]);
        if (bx >= 0) {
            n_x[size_t(bx)] += 1;
            n_ever[size_t(bx)] += (*v.ever)[i];
            n_peri[size_t(bx)] += (*v.n_peri)[i] >= 1 ? 1 : 0;
        }
        const double tsn = (*v.t_since)[i];
        const int64_t bt = bin_of(P.t_edges, tsn);
        if (bt >= 0) {
            if (std::isfinite((*v.m_ratio)[i])) ml[size_t(bt)].push_back((*v.m_ratio)[i]);
            if (std::isfinite((*v.v_ratio)[i])) vl[size_t(bt)].push_back((*v.v_ratio)[i]);
        }
        if (std::isfinite((*v.x_peri1)[i])) xp.push_back((*v.x_peri1)[i]);
        const double mu = (*v.mu)[i];
        if (std::isfinite((*v.x_apo1)[i]) && mu < P.splash_mu_max) apo.push_back((*v.x_apo1)[i]);
        if (std::isfinite((*v.t_inf)[i]) && std::isfinite((*v.tau_bk)[i])) {
            const int64_t bm = bin_of(P.mu_edges, mu);
            if (bm >= 0) {
                n_mu[size_t(bm)] += 1;
                n_pred[size_t(bm)] += (*v.pred)[i];
            }
        }
        const int8_t cl = (*v.cls)[i];
        if (cl >= 1 && std::isfinite(tsn)) ts[cl - 1].push_back(tsn);
        if ((*v.pre)[i] >= 0) {
            n_pre_known += 1;
            n_pre += (*v.pre)[i];
        }
        if (std::isfinite((*v.cos_e1)[i])) c1.push_back((*v.cos_e1)[i]);
        if (std::isfinite((*v.cos_e3)[i])) c3.push_back((*v.cos_e3)[i]);
    }
    for (size_t i : M) {
        const double mu = (*v.m_mu)[i];
        if (std::isfinite((*v.m_x_apo1)[i]) && mu < P.splash_mu_max) apo.push_back((*v.m_x_apo1)[i]);
        if (std::isfinite((*v.m_t_inf)[i]) && std::isfinite((*v.m_tau_bk)[i])) {
            const int64_t bm = bin_of(P.mu_edges, mu);
            if (bm >= 0) {
                n_mu[size_t(bm)] += 1;
                n_merged[size_t(bm)] += 1;
                n_pred[size_t(bm)] += (*v.m_pred)[i];
                const double tm = (*v.m_tau_meas)[i];
                if (tm > 0) taus[size_t(bm)].push_back(std::log10(tm / (*v.m_tau_bk)[i]));
            }
        }
        if (std::isfinite((*v.m_cos_e1)[i])) c1.push_back((*v.m_cos_e1)[i]);
        if (std::isfinite((*v.m_cos_e3)[i])) c3.push_back((*v.m_cos_e3)[i]);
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
        val[L.mloss() + b] = median_of(ml[b]);
        val[L.vloss() + b] = median_of(vl[b]);
    }
    cnt[L.xperi()] = double(xp.size());
    val[L.xperi()] = median_of(xp);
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
        val[L.tau() + b] = median_of(taus[b]);
    }
    for (int k = 0; k < 3; k++) {
        cnt[L.tsince() + size_t(k)] = double(ts[k].size());
        val[L.tsince() + size_t(k)] = median_of(ts[k]);
    }
    cnt[L.pre()] = n_pre_known;
    if (n_pre_known > 0) val[L.pre()] = n_pre / n_pre_known;
    cnt[L.cosv()] = double(c1.size());
    cnt[L.cosv() + 1] = double(c3.size());
    val[L.cosv()] = median_of(c1);
    val[L.cosv() + 1] = median_of(c3);
}

}  // namespace

int run_satellites(int argc, char** argv) {
    std::string path, out, radius = "m200m", select = "peak", web = "auto", estimator, trees_dir;
    double x_max = 3.0, web_smooth_mpc = 3.0, splash_mu_max = 0.03, memory_gb = 0;
    int64_t host_min_particles = 1000, min_particles = 100;
    int n_boot = 200, min_count = 10, threads = 0, n_examples = 8;
    uint64_t seed = 0;
    bool no_merged = false;
    std::vector<double> mass_edges, x_edges{0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3},
        t_edges{0, 1, 2, 3, 4, 6, 8, 10, 14}, mu_edges{0.003, 0.01, 0.03, 0.1, 0.3, 1};
    po::options_description opts(
        "lamina satellites <output> -o <table.h5> [options]\n\n"
        "The orbits of the satellites of the halos of one output from the SubLink merger trees: each FoF member and "
        "each smaller distinct halo within --x-max R200 of a host followed back beside the host's main branch: first "
        "infall through R200, pericentres and apocentres, the class today (infalling, first approach, orbiting, "
        "backsplash), the mass loss since the peak, pre-processing, and at infall the mass ratio and the orbit's "
        "circularity and energy, which give the merging time of Boylan-Kolchin et al. (2008); the satellites that "
        "merged into each host the same way, their measured merging times against that prediction. With a density "
        "grid, the infall directions against the tidal axes at the host. Stacked per host-mass bin with bootstrap "
        "bands over hosts. <output> is a snapshot folder (snapdir_NNN of a simulation), its grid set's root or its "
        "density file; the merger trees are the simulation's.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("radius", po::value(&radius), "the host radius and mass: m200m (default: R200m, M200m) or m200c")
        ("host-min-particles", po::value(&host_min_particles), "hosts: FoF centrals whose M200 is at least this many particles (default 1000)")
        ("min-particles", po::value(&min_particles), "satellites: at least this many particles (default 100), at the peak of their main branch or now (--select)")
        ("select", po::value(&select), "the satellites' particle cut on their peak mass (default: the stripped ones stay in) or their mass now")
        ("x-max", po::value(&x_max), "distinct halos within this many R200 of a more massive host are its satellites too (default 3; FoF members always are)")
        ("no-merged", po::bool_switch(&no_merged), "leave out the satellites that merged into the hosts (their secondary progenitors)")
        ("mass-edges", po::value(&mass_edges)->multitoken(), "lower edges of the host-mass bins (M200) in Msun, the last bin open (default: 1, 10 and 100 times the --host-min-particles mass)")
        ("x-edges", po::value(&x_edges)->multitoken(), "edges of the r / R200 bins of the fractions today (default 0 0.25 0.5 0.75 1 1.25 1.5 2 2.5 3)")
        ("t-edges", po::value(&t_edges)->multitoken(), "edges of the time-since-infall bins in Gyr (default 0 1 2 3 4 6 8 10 14)")
        ("mu-edges", po::value(&mu_edges)->multitoken(), "edges of the infall mass-ratio bins (default 0.003 0.01 0.03 0.1 0.3 1)")
        ("splash-mu-max", po::value(&splash_mu_max), "the first apocentres' percentiles take satellites below this infall mass ratio (default 0.03: little dynamical friction)")
        ("web", po::value(&web), "the infall directions against the tidal axes at the host: auto (default: when the output has a density grid), tidal or none")
        ("web-smooth-mpc", po::value(&web_smooth_mpc), "the tidal tensor's Gaussian smoothing in Mpc (default 3)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("memory-gb", po::value(&memory_gb), "the memory the tidal tensor may use (default: 60% of the RAM)")
        ("trees-dir", po::value(&trees_dir), "the merger-tree folder (default: the simulation's)")
        ("n-examples", po::value(&n_examples), "example orbits about the most massive host (default 8)")
        ("n-boot", po::value(&n_boot), "bootstrap resamples over the hosts (default 200)")
        ("seed", po::value(&seed), "the bootstrap's random seed (default 0)")
        ("min-count", po::value(&min_count), "satellites a statistic needs (default 10)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("satellites", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    auto refuse = [](const std::string& why) {
        say("lamina satellites: " + why);
        return 2;
    };
    if (path.empty() || out.empty()) return refuse("give the output and -o <table.h5> ('lamina satellites --help')");
    if (radius != "m200m" && radius != "m200c") return refuse("--radius must be m200m or m200c");
    if (select != "peak" && select != "now") return refuse("--select must be peak or now");
    if (web != "auto" && web != "tidal" && web != "none") return refuse("--web must be auto, tidal or none");
    if (host_min_particles < 1 || min_particles < 1) return refuse("--host-min-particles and --min-particles must be at least 1");
    if (!(x_max >= 1.0)) return refuse("--x-max must be at least 1");
    if (!(web_smooth_mpc >= 0)) return refuse("--web-smooth-mpc must be at least 0");
    if (!(splash_mu_max > 0)) return refuse("--splash-mu-max must be positive");
    if (!increasing(x_edges, 2) || !(x_edges[0] >= 0)) return refuse("--x-edges takes increasing radii from 0 on");
    if (!increasing(t_edges, 2) || !(t_edges[0] >= 0)) return refuse("--t-edges takes increasing times from 0 on");
    if (!increasing(mu_edges, 2) || !(mu_edges[0] > 0)) return refuse("--mu-edges takes increasing positive mass ratios");
    if (!mass_edges.empty() && (!increasing(mass_edges, 1) || !(mass_edges[0] > 0)))
        return refuse("--mass-edges takes increasing positive masses in Msun");
    if (n_boot < 1 || min_count < 1 || n_examples < 0) return refuse("--n-boot and --min-count must be at least 1, --n-examples at least 0");
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        // the snapshot: a grid output (the tidal web can be had) or a snapshot folder
        InputOverrides ov;
        ov.estimator = estimator;
        OutputInput in;
        bool have_grids = false;
        std::string grid_problem;
        try {
            in = find_output(path, ov);
            have_grids = in.kind == "grids" && in.dim == 3 && in.frame.periodic;
            if (!have_grids) grid_problem = in.root + ": not a periodic 3D box of grids";
        } catch (const std::exception& e) {
            grid_problem = e.what();
        }
        fs::path snapdir, sim_root;
        int64_t snap = -1;
        if (have_grids) {
            const SnapshotOf so = snapshot_of(in, "lamina satellites");
            snapdir = so.snapdir;
            sim_root = so.sim_root;
            snap = so.snap;
        } else {
            std::error_code ec;
            const fs::path p(path);
            snapdir = fs::is_directory(p, ec) ? p : p.parent_path();
            const std::string dn = snapdir.filename().generic_string();
            if (dn.rfind("snapdir_", 0) != 0 || dn.size() <= 8 ||
                !std::all_of(dn.begin() + 8, dn.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
                say("lamina satellites: " + path + ": not in a snapdir_NNN folder of a simulation");
                return 1;
            }
            sim_root = snapdir.parent_path();
            snap = std::stoll(dn.substr(8));
        }
        if (web == "tidal" && !have_grids) {
            say("lamina satellites: --web tidal needs a density grid (" + grid_problem + ")");
            return 1;
        }
        const bool use_web = web == "tidal" || (web == "auto" && have_grids);
        char sb[16];
        std::snprintf(sb, sizeof sb, "%03lld", (long long)snap);
        const std::string snap_s = sb;
        const theory::Cosmo cosmo = theory::snapshot_cosmology(snapdir.generic_string());
        const double h = cosmo.h;
        const double box = box_ckpc_h(sim_root, snapdir, snap) / h / 1000.0;
        const std::map<int64_t, double> ztab = redshift_table(sim_root);
        if (!ztab.count(snap)) {
            say("lamina satellites: no redshift of snapshot " + snap_s + " (no snapshot or catalogue headers in " +
                sim_root.generic_string() + ")");
            return 1;
        }
        SnapTimes st;
        st.z.assign(size_t(snap) + 1, kNan);
        st.a = st.t = st.hub = st.z;
        for (const auto& [s, z] : ztab) {
            if (s < 0 || s > snap) continue;
            st.z[size_t(s)] = z;
            st.a[size_t(s)] = 1.0 / (1.0 + z);
            st.t[size_t(s)] = theory::age_gyr(st.a[size_t(s)], cosmo);
            st.hub[size_t(s)] = theory::hubble_of_a(st.a[size_t(s)], cosmo);
        }
        const double z0 = ztab.at(snap), t_snap = st.t[size_t(snap)];
        Ctx ctx;
        ctx.st = &st;
        ctx.box = box;
        ctx.to_mpc = 1.0 / h / 1000.0;
        ctx.to_msun = 1e10 / h;
        ctx.t_snap = t_snap;
        const std::string mcol = radius == "m200m" ? "Group_M_Mean200" : "Group_M_Crit200";
        const std::string rcol = radius == "m200m" ? "Group_R_Mean200" : "Group_R_Crit200";

        // ---- the hosts and their satellites at the snapshot
        const std::string tdir = trees_dir.empty() ? SubLinkTrees::find_dir(sim_root.generic_string()) : trees_dir;
        const SubLinkTrees trees(tdir);
        const SubLinkTrees::SnapColumns sc = trees.columns_at(
            snap, {"SubhaloID", "SubfindID", "FirstSubhaloInFOFGroupID", "SubhaloMass", "SubhaloLen", "SubhaloPos", mcol, rcol});
        const auto& c_sid = sc.v.at("SubhaloID");
        const auto& c_subf = sc.v.at("SubfindID");
        const auto& c_first = sc.v.at("FirstSubhaloInFOFGroupID");
        const auto& c_mass = sc.v.at("SubhaloMass");
        const auto& c_len = sc.v.at("SubhaloLen");
        const auto& c_pos = sc.v.at("SubhaloPos");
        const auto& c_m200 = sc.v.at(mcol);
        const auto& c_r200 = sc.v.at(rcol);
        double sum_m = 0, sum_n = 0;
        for (int64_t i = 0; i < sc.n; i++)
            if (c_len[size_t(i)] > 0) {
                sum_m += c_mass[size_t(i)];
                sum_n += c_len[size_t(i)];
            }
        if (!(sum_n > 0)) {
            say("lamina satellites: no subhalo of snapshot " + snap_s + " has particles in the trees");
            return 1;
        }
        const double mp_raw = sum_m / sum_n, mp = mp_raw * ctx.to_msun;
        std::vector<size_t> host_row;                     // rows of sc
        std::unordered_map<int64_t, size_t> host_of_sid;  // SubhaloID -> host index
        for (int64_t i = 0; i < sc.n; i++) {
            const size_t u = size_t(i);
            if (c_sid[u] != c_first[u] || !(c_r200[u] > 0)) continue;
            if (!(c_m200[u] >= double(host_min_particles) * mp_raw)) continue;
            host_of_sid[int64_t(c_sid[u])] = host_row.size();
            host_row.push_back(u);
        }
        const size_t nh = host_row.size();
        if (nh == 0) {
            say("lamina satellites: snapshot " + snap_s + ": no FoF central has an M200 of " + std::to_string(host_min_particles) +
                " particles (" + fmt_g(double(host_min_particles) * mp, 3) + " Msun)");
            return 1;
        }
        std::vector<std::array<double, 3>> hpos(nh);
        std::vector<double> hmass(nh), hrad(nh);
        std::vector<int64_t> hsubf(nh);
        double rmax = 0;
        for (size_t k = 0; k < nh; k++) {
            const size_t u = host_row[k];
            for (int a = 0; a < 3; a++) {
                double x = std::fmod(c_pos[3 * u + size_t(a)] * ctx.to_mpc, box);
                hpos[k][size_t(a)] = x < 0 ? x + box : (x >= box ? 0.0 : x);
            }
            hmass[k] = c_m200[u] * ctx.to_msun;
            hrad[k] = c_r200[u] * ctx.to_mpc;
            hsubf[k] = int64_t(c_subf[u]);
            rmax = std::max(rmax, hrad[k]);
        }
        // the candidates: FoF members of a host, and distinct halos less massive than a host near it
        std::vector<int64_t> cand_host(size_t(sc.n), -1);
        std::vector<uint8_t> cand_member(size_t(sc.n), 0);
        {
            std::vector<size_t> all_h(nh);
            std::iota(all_h.begin(), all_h.end(), 0);
            const int64_t nc = std::max<int64_t>(1, std::min<int64_t>(256, int64_t(box / std::max(x_max * rmax, 1e-9))));
            const HaloCellList cl(hpos, all_h, box, nc);
#pragma omp parallel for schedule(dynamic, 1024)
            for (int64_t i = 0; i < sc.n; i++) {
                const size_t u = size_t(i);
                if (c_sid[u] != c_first[u]) {
                    const auto it = host_of_sid.find(int64_t(c_first[u]));
                    if (it != host_of_sid.end()) {
                        cand_host[u] = int64_t(it->second);
                        cand_member[u] = 1;
                    }
                    continue;
                }
                const double m_own = c_m200[u] > 0 ? c_m200[u] * ctx.to_msun : c_mass[u] * ctx.to_msun;
                std::array<double, 3> p;
                for (int a = 0; a < 3; a++) {
                    double x = std::fmod(c_pos[3 * u + size_t(a)] * ctx.to_mpc, box);
                    p[size_t(a)] = x < 0 ? x + box : (x >= box ? 0.0 : x);
                }
                double best = x_max;
                int64_t bh = -1;
                cl.within(p, x_max * rmax, [&](size_t k, double d) {
                    if (host_row[k] == u || !(hmass[k] > m_own)) return;
                    const double x = d / hrad[k];
                    if (x < best || (x == best && int64_t(k) < bh)) {
                        best = x;
                        bh = int64_t(k);
                    }
                });
                cand_host[u] = bh;
            }
        }
        std::vector<size_t> cand;
        for (int64_t i = 0; i < sc.n; i++)
            if (cand_host[size_t(i)] >= 0) cand.push_back(size_t(i));
        const int64_t n_members = std::count_if(cand.begin(), cand.end(), [&](size_t u) { return cand_member[u] != 0; });
        say("lamina satellites: snapshot " + snap_s + " (z = " + fmt_g(z0, 4) + "): " + std::to_string(nh) + " hosts with M200" +
            (radius == "m200m" ? "m" : "c") + " >= " + fmt_g(double(host_min_particles) * mp, 3) + " Msun; " +
            std::to_string(cand.size()) + " candidate satellites (" + std::to_string(n_members) + " FoF members, " +
            std::to_string(int64_t(cand.size()) - n_members) + " distinct halos within " + fmt_g(x_max) + " R200)");

        // ---- the branches: each chunk read whole once
        std::vector<int64_t> raw;
        for (size_t k = 0; k < nh; k++) raw.push_back(snap * kSubLinkRawFactor + hsubf[k]);
        for (size_t u : cand) raw.push_back(snap * kSubLinkRawFactor + int64_t(c_subf[u]));
        const auto nodes = trees.find(raw);
        std::map<int, std::vector<std::pair<int64_t, int64_t>>> by_chunk;   // chunk -> (row, who: host k or -1 - cand)
        for (size_t k = 0; k < nh; k++) {
            const auto it = nodes.find(snap * kSubLinkRawFactor + hsubf[k]);
            if (it != nodes.end()) by_chunk[it->second.chunk].push_back({it->second.row, int64_t(k)});
        }
        for (size_t j = 0; j < cand.size(); j++) {
            const auto it = nodes.find(snap * kSubLinkRawFactor + int64_t(c_subf[cand[j]]));
            if (it != nodes.end()) by_chunk[it->second.chunk].push_back({it->second.row, -1 - int64_t(j)});
        }
        std::vector<HostTrack> htrack(nh);
        std::vector<uint8_t> host_found(nh, 0);
        std::vector<Track> stracks(cand.size());
        std::vector<uint8_t> cand_kept(cand.size(), 0);
        struct Merged {
            size_t host;
            int32_t snap_merge;
            Track track;
        };
        std::vector<Merged> merged;
        const double min_mass_raw = double(min_particles) * mp_raw;
        const std::vector<std::string> cols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum",
                                            "FirstSubhaloInFOFGroupID", "SubhaloMass", "SubhaloPos", "SubhaloVel",
                                            "SubhaloVmax", mcol, rcol};
        for (const auto& entry : by_chunk) {      // no structured binding: clang cannot capture one in OpenMP
            const int chunk = entry.first;
            const auto& list = entry.second;
            const int64_t rows = trees.chunk_rows(chunk);
            say("lamina satellites: reading " + std::to_string(rows) + " tree rows of chunk " + std::to_string(chunk) +
                " (about " + fmt_g(double(rows) * 128.0 / 1e9, 2) + " GB)");
            const SubLinkTrees::Rows R = trees.read_rows(chunk, 0, rows, cols);
            const auto& sid = R.at("SubhaloID").i;
            const auto& fprog = R.at("FirstProgenitorID").i;
            const auto& nprog = R.at("NextProgenitorID").i;
            const auto& snapn = R.at("SnapNum").i;
            const auto& first = R.at("FirstSubhaloInFOFGroupID").i;
            const auto& mass = R.at("SubhaloMass").f;
            const auto& tpos = R.at("SubhaloPos").f;
            const auto& tvel = R.at("SubhaloVel").f;
            const auto& tvmax = R.at("SubhaloVmax").f;
            const auto& tm200 = R.at(mcol).f;
            const auto& tr200 = R.at(rcol).f;
            auto prog_row = [&](int64_t r, int64_t id) { return r + (id - sid[size_t(r)]); };
            // the largest SubhaloMass along each row's main branch (progenitors come after their descendant)
            std::vector<double> peak(static_cast<size_t>(rows));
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
            auto point = [&](int64_t r) {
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
            };
            auto walk = [&](int64_t row) {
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
            };
            std::vector<std::vector<Merged>> found_merged(list.size());
            std::vector<std::string> errors(list.size());
#pragma omp parallel for schedule(dynamic, 16)
            for (size_t t = 0; t < list.size(); t++) {
                try {
                    const int64_t row = list[t].first, who = list[t].second;
                    if (who >= 0) {
                        const size_t k = size_t(who);
                        HostTrack& H = htrack[k];
                        H.pts = walk(row);
                        H.at.assign(size_t(snap) + 1, -1);
                        for (size_t i = 0; i < H.pts.size(); i++) {
                            const int32_t s = H.pts[i].snap;
                            if (s >= 0 && s <= snap && H.at[size_t(s)] < 0) H.at[size_t(s)] = int32_t(i);
                        }
                        host_found[k] = 1;
                        if (no_merged) continue;
                        // its secondary progenitors along the main branch: the satellites that merged into it
                        for (int64_t r = row, hop = 0;; hop++) {
                            const int64_t p = fprog[size_t(r)];
                            if (p == -1 || hop > rows) break;
                            const int64_t pr = prog_row(r, p);
                            for (int64_t s = nprog[size_t(pr)], n = 0; s != -1; n++) {
                                const int64_t srow = prog_row(r, s);
                                if (srow <= r || srow >= rows || n > rows)
                                    throw std::runtime_error("a SubLink next-progenitor link leaves its tree (chunk " +
                                                             std::to_string(chunk) + ")");
                                if (peak[size_t(srow)] >= min_mass_raw)
                                    found_merged[t].push_back(Merged{k, int32_t(snapn[size_t(r)]), walk(srow)});
                                s = nprog[size_t(srow)];
                            }
                            r = pr;
                        }
                    } else {
                        const size_t j = size_t(-1 - who);
                        const bool keep = select == "peak" ? peak[size_t(row)] >= min_mass_raw : mass[size_t(row)] >= min_mass_raw;
                        if (!keep) continue;
                        stracks[j] = walk(row);
                        cand_kept[j] = 1;
                    }
                } catch (const std::exception& e) {
                    errors[t] = e.what();
                }
            }
            for (const std::string& e : errors)
                if (!e.empty()) throw std::runtime_error(e);
            for (auto& v : found_merged)
                for (auto& m : v) merged.push_back(std::move(m));
        }
        // the surviving satellites: kept, their host's branch found
        std::vector<size_t> sat;                          // indices into cand
        for (size_t j = 0; j < cand.size(); j++)
            if (cand_kept[j] && host_found[size_t(cand_host[cand[j]])]) sat.push_back(j);
        const size_t ns = sat.size(), nm = merged.size();
        int64_t hosts_missing = 0;
        for (size_t k = 0; k < nh; k++) hosts_missing += host_found[k] ? 0 : 1;
        say("lamina satellites: " + std::to_string(ns) + " satellites with at least " + std::to_string(min_particles) +
            " particles " + (select == "peak" ? "at their peak" : "now") + ", " + std::to_string(nm) + " merged into the hosts" +
            (hosts_missing ? "; " + std::to_string(hosts_missing) + " hosts not in the trees" : std::string()));
        if (ns == 0 && nm == 0) {
            say("lamina satellites: no satellite is left");
            return 1;
        }

        // ---- the orbits
        std::vector<Orbit> so(ns), mo(nm);
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 0; i < ns; i++) so[i] = orbit_of(stracks[sat[i]], htrack[size_t(cand_host[cand[sat[i]]])], ctx);
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 0; i < nm; i++) mo[i] = orbit_of(merged[i].track, htrack[merged[i].host], ctx);

        // ---- the web at the hosts
        std::vector<double> host_ev(nh * 3, kNan), host_evec(nh * 9, kNan);
        int64_t web_coarsen = 0, web_grid = 0;
        if (use_web) {
            if (std::fabs(in.full_box_mpc - box) > 1e-4 * box) {
                say("lamina satellites: the grids' box (" + fmt_g(in.full_box_mpc) + " Mpc) is not the trees' (" + fmt_g(box) + " Mpc)");
                return 1;
            }
            CatalogueOptions co;
            co.memory_gb = memory_gb;
            const int kp = blocks_that_fit(in, co, 24.0);
            if (!kp) {
                say("lamina satellites: " + in.root + ": the tidal tensor does not fit in 60% of the RAM; give --memory-gb or --web none");
                return 1;
            }
            Grid<float> den = read_density(in, kp);
            web_coarsen = kp;
            web_grid = den.n0;
            const TidalFrame tf = tidal_at(den, box, web_smooth_mpc, hpos);
            host_ev = tf.ev;
            host_evec = tf.evec;
        }
        auto cos_axis = [&](const Orbit& o, size_t host, int axis) {
            if (!use_web || !std::isfinite(o.dir[0])) return kNan;
            const double* e = &host_evec[(host * 3 + size_t(axis)) * 3];
            if (!std::isfinite(e[0])) return kNan;
            return std::fabs(o.dir[0] * e[0] + o.dir[1] * e[1] + o.dir[2] * e[2]);
        };

        // ---- per satellite
        std::vector<int64_t> s_subf(ns), s_host(ns), s_npts(ns), s_nperi(ns);
        std::vector<uint8_t> s_member(ns), s_ever(ns), s_cens(ns), s_pred(ns);
        std::vector<int8_t> s_cls(ns), s_pre(ns);
        std::vector<double> s_x(ns), s_vr(ns), s_r(ns), s_mnow(ns), s_mpeak(ns), s_mratio(ns, kNan), s_vratio(ns, kNan),
            s_zinf(ns), s_tinf(ns), s_tsince(ns, kNan), s_tperi(ns), s_xperi(ns), s_tapo(ns), s_xapo(ns), s_mu(ns),
            s_msi(ns), s_mhi(ns), s_eta(ns), s_xc(ns), s_tdyn(ns), s_tbk(ns), s_dir(ns * 3), s_c1(ns), s_c3(ns);
        std::vector<std::vector<size_t>> host_sats(nh), host_merged(nh);
        for (size_t i = 0; i < ns; i++) {
            const size_t u = cand[sat[i]];
            const Orbit& o = so[i];
            const size_t k = size_t(cand_host[u]);
            host_sats[k].push_back(i);
            s_subf[i] = int64_t(c_subf[u]);
            s_host[i] = int64_t(k);
            s_member[i] = cand_member[u];
            s_npts[i] = o.n_points;
            s_nperi[i] = o.n_peri;
            s_ever[i] = o.ever_inside;
            s_cens[i] = o.censored;
            s_cls[i] = o.cls;
            s_pre[i] = o.preprocessed;
            s_x[i] = o.x_now;
            s_vr[i] = o.vr_now;
            s_r[i] = o.r_now;
            s_mnow[i] = o.m_now;
            s_mpeak[i] = o.m_peak;
            if (o.m_peak > 0) s_mratio[i] = o.m_now / o.m_peak;
            if (o.vmax_peak > 0) s_vratio[i] = o.vmax_now / o.vmax_peak;
            s_zinf[i] = o.z_inf;
            s_tinf[i] = o.t_inf;
            if (std::isfinite(o.t_inf)) s_tsince[i] = t_snap - o.t_inf;
            s_tperi[i] = o.t_peri1;
            s_xperi[i] = o.x_peri1;
            s_tapo[i] = o.t_apo1;
            s_xapo[i] = o.x_apo1;
            s_mu[i] = o.mu;
            s_msi[i] = o.m_sat_inf;
            s_mhi[i] = o.m_host_inf;
            s_eta[i] = o.eta;
            s_xc[i] = o.xc;
            s_tdyn[i] = o.tau_dyn;
            s_tbk[i] = o.tau_bk;
            s_pred[i] = std::isfinite(o.tau_bk) && o.t_inf + o.tau_bk <= t_snap ? 1 : 0;
            for (int a = 0; a < 3; a++) s_dir[i * 3 + size_t(a)] = o.dir[a];
            s_c1[i] = cos_axis(o, k, 0);
            s_c3[i] = cos_axis(o, k, 2);
        }
        std::vector<int64_t> m_sid(nm), m_snap_last(nm), m_snap_merge(nm), m_host(nm), m_npts(nm), m_nperi(nm);
        std::vector<uint8_t> m_ever(nm), m_cens(nm), m_pred(nm);
        std::vector<int8_t> m_pre(nm);
        std::vector<double> m_zinf(nm), m_tinf(nm), m_tmerge(nm), m_taum(nm, kNan), m_xperi(nm), m_xapo(nm), m_mu(nm),
            m_msi(nm), m_mhi(nm), m_mpeak(nm), m_eta(nm), m_xc(nm), m_tdyn(nm), m_tbk(nm), m_c1(nm), m_c3(nm);
        for (size_t i = 0; i < nm; i++) {
            const Orbit& o = mo[i];
            const Merged& M = merged[i];
            host_merged[M.host].push_back(i);
            m_sid[i] = M.track.front().sid;
            m_snap_last[i] = M.track.front().snap;
            m_snap_merge[i] = M.snap_merge;
            m_host[i] = int64_t(M.host);
            m_npts[i] = o.n_points;
            m_nperi[i] = o.n_peri;
            m_ever[i] = o.ever_inside;
            m_cens[i] = o.censored;
            m_pre[i] = o.preprocessed;
            m_zinf[i] = o.z_inf;
            m_tinf[i] = o.t_inf;
            m_tmerge[i] = st.ok(M.snap_merge) ? st.t[size_t(M.snap_merge)] : kNan;
            if (std::isfinite(o.t_inf)) m_taum[i] = m_tmerge[i] - o.t_inf;
            m_xperi[i] = o.x_peri1;
            m_xapo[i] = o.x_apo1;
            m_mu[i] = o.mu;
            m_msi[i] = o.m_sat_inf;
            m_mhi[i] = o.m_host_inf;
            m_mpeak[i] = o.m_peak;
            m_eta[i] = o.eta;
            m_xc[i] = o.xc;
            m_tdyn[i] = o.tau_dyn;
            m_tbk[i] = o.tau_bk;
            m_pred[i] = std::isfinite(o.tau_bk) && o.t_inf + o.tau_bk <= t_snap ? 1 : 0;
            m_c1[i] = cos_axis(o, M.host, 0);
            m_c3[i] = cos_axis(o, M.host, 2);
        }

        // ---- the stacks: host-mass bins and all
        if (mass_edges.empty())
            for (double f : {1.0, 10.0, 100.0}) mass_edges.push_back(f * double(host_min_particles) * mp);
        const size_t nmb = mass_edges.size(), NM = nmb + 1;
        std::vector<int64_t> hbin(nh, -1);
        for (size_t k = 0; k < nh; k++)
            if (hmass[k] >= mass_edges[0])
                hbin[k] = int64_t(std::upper_bound(mass_edges.begin(), mass_edges.end(), hmass[k]) - mass_edges.begin()) - 1;
        const StatParams P{x_edges, t_edges, mu_edges, splash_mu_max};
        const Layout L{x_edges.size() - 1, t_edges.size() - 1, mu_edges.size() - 1};
        const SatValues sv{&s_x,   &s_tsince, &s_mratio, &s_vratio, &s_xperi, &s_xapo, &s_mu,   &s_tbk,  &s_tinf,
                           &s_c1,  &s_c3,     &s_nperi,  &s_ever,   &s_pred,  &s_cls,  &s_pre,  &m_xapo, &m_mu,
                           &m_tbk, &m_tinf,   &m_taum,   &m_c1,     &m_c3,    &m_pred};
        const size_t NS = L.size();
        std::vector<int64_t> count_hosts(NM, 0), count_sats(NM, 0), count_merged(NM, 0), count_class(NM * kClasses, 0),
            count_nperi(NM * kNPeriBins, 0), ps_count(NM * kClasses * kPsX * kPsV, 0);
        std::vector<double> stat(NM * NS * 3, kNan), stat_n(NM * NS, 0.0), hist_xperi(NM * kPeriHist, kNan),
            hist_cos(NM * 2 * kCosBins, kNan), ps_tsince(NM * kPsX * kPsV, kNan);
        const std::vector<double> peri_edges = linspace(0.0, 1.0, kPeriHist), cos_edges = linspace(0.0, 1.0, kCosBins);
        NumpyRng rng(seed);
        for (size_t row = 0; row < NM; row++) {
            std::vector<size_t> hs;
            for (size_t k = 0; k < nh; k++)
                if (host_found[k] && (row == nmb || hbin[k] == int64_t(row))) hs.push_back(k);
            count_hosts[row] = int64_t(hs.size());
            std::vector<size_t> S, M;
            for (size_t k : hs) {
                S.insert(S.end(), host_sats[k].begin(), host_sats[k].end());
                M.insert(M.end(), host_merged[k].begin(), host_merged[k].end());
            }
            count_sats[row] = int64_t(S.size());
            count_merged[row] = int64_t(M.size());
            for (size_t i : S) {
                if (s_cls[i] >= 0) count_class[row * kClasses + size_t(s_cls[i])]++;
                count_nperi[row * kNPeriBins + size_t(std::min<int64_t>(s_nperi[i], kNPeriBins - 1))]++;
            }
            if (hs.empty()) continue;
            std::vector<double> full, fcnt;
            row_stats(sv, L, P, S, M, full, fcnt);
            const int64_t n = int64_t(hs.size());
            std::vector<int64_t> draws;
            rng.below(n, int64_t(n_boot) * n, draws);
            std::vector<std::vector<double>> boots(static_cast<size_t>(n_boot));
#pragma omp parallel for schedule(dynamic, 4)
            for (int b = 0; b < n_boot; b++) {
                std::vector<size_t> bs, bm;
                for (int64_t q = 0; q < n; q++) {
                    const size_t k = hs[size_t(draws[size_t(int64_t(b) * n + q)])];
                    bs.insert(bs.end(), host_sats[k].begin(), host_sats[k].end());
                    bm.insert(bm.end(), host_merged[k].begin(), host_merged[k].end());
                }
                std::vector<double> c;
                row_stats(sv, L, P, bs, bm, boots[size_t(b)], c);
            }
            for (size_t j = 0; j < NS; j++) {
                stat_n[row * NS + j] = fcnt[j];
                if (fcnt[j] < double(min_count)) continue;
                std::vector<double> v(static_cast<size_t>(n_boot));
                for (int b = 0; b < n_boot; b++) v[size_t(b)] = boots[size_t(b)][j];
                const auto bd = band(v);
                stat[(row * NS + j) * 3] = full[j];
                stat[(row * NS + j) * 3 + 1] = bd[0];
                stat[(row * NS + j) * 3 + 2] = bd[1];
            }
            // the distributions (all of the row's satellites)
            std::vector<double> xp, c1, c3;
            for (size_t i : S) {
                xp.push_back(s_xperi[i]);
                c1.push_back(s_c1[i]);
                c3.push_back(s_c3[i]);
            }
            for (size_t i : M) {
                c1.push_back(m_c1[i]);
                c3.push_back(m_c3[i]);
            }
            const auto hx = histogram(xp, peri_edges), h1 = histogram(c1, cos_edges), h3 = histogram(c3, cos_edges);
            std::copy(hx.begin(), hx.end(), hist_xperi.begin() + long(row * kPeriHist));
            std::copy(h1.begin(), h1.end(), hist_cos.begin() + long(row * 2 * kCosBins));
            std::copy(h3.begin(), h3.end(), hist_cos.begin() + long((row * 2 + 1) * kCosBins));
            // the phase-space diagram
            std::vector<std::vector<double>> cell(size_t(kPsX * kPsV));
            for (size_t i : S) {
                if (!std::isfinite(s_x[i]) || !std::isfinite(s_vr[i]) || s_cls[i] < 0) continue;
                if (s_x[i] < 0 || s_x[i] >= x_max || s_vr[i] < -kPsVmax || s_vr[i] >= kPsVmax) continue;
                const int64_t ix = std::min<int64_t>(kPsX - 1, int64_t(s_x[i] / x_max * kPsX));
                const int64_t iv = std::min<int64_t>(kPsV - 1, int64_t((s_vr[i] + kPsVmax) / (2.0 * kPsVmax) * kPsV));
                ps_count[((row * kClasses + size_t(s_cls[i])) * kPsX + size_t(ix)) * kPsV + size_t(iv)]++;
                if (std::isfinite(s_tsince[i])) cell[size_t(ix * kPsV + iv)].push_back(s_tsince[i]);
            }
            for (size_t c = 0; c < cell.size(); c++)
                if (int64_t(cell[c].size()) >= kPsMinCell) ps_tsince[row * kPsX * kPsV + c] = np_median(cell[c]);
        }

        // ---- example orbits about the most massive host with satellites
        std::vector<int64_t> ex_sat;
        int64_t ex_host = -1;
        for (size_t k = 0; k < nh; k++)
            if (!host_sats[k].empty() && (ex_host < 0 || hmass[k] > hmass[size_t(ex_host)])) ex_host = int64_t(k);
        std::vector<int64_t> snaps_t;
        for (int64_t s = 0; s <= snap; s++)
            if (st.ok(s)) snaps_t.push_back(s);
        const size_t nst = snaps_t.size();
        std::vector<double> ex_x;
        if (ex_host >= 0 && n_examples > 0) {
            std::vector<size_t> cands = host_sats[size_t(ex_host)];
            cands.erase(std::remove_if(cands.begin(), cands.end(), [&](size_t i) { return s_npts[i] < 3; }), cands.end());
            std::stable_sort(cands.begin(), cands.end(), [&](size_t a, size_t b) { return s_mpeak[a] > s_mpeak[b]; });
            if (cands.size() > size_t(n_examples)) cands.resize(size_t(n_examples));
            std::vector<int64_t> col_of(size_t(snap) + 1, -1);
            for (size_t c = 0; c < nst; c++) col_of[size_t(snaps_t[c])] = int64_t(c);
            ex_x.assign(cands.size() * nst, kNan);
            for (size_t e = 0; e < cands.size(); e++) {
                std::vector<std::pair<int32_t, double>> xs;
                orbit_of(stracks[sat[cands[e]]], htrack[size_t(ex_host)], ctx, &xs);
                for (const auto& [s, x] : xs)
                    if (col_of[size_t(s)] >= 0) ex_x[e * nst + size_t(col_of[size_t(s)])] = x;
                ex_sat.push_back(int64_t(cands[e]));
            }
        }

        // ---- the table
        TableWriter tw(out);
        tw.attr("format", "lamina-satellites-1");
        tw.attr("output", path);
        tw.attr("snapdir", snapdir.generic_string());
        tw.attr("sim", sim_root.filename().generic_string());
        tw.attr("snap", snap);
        tw.attr("redshift", z0);
        tw.attr("age_gyr", t_snap);
        tw.attr("box_mpc", box);
        tw.attr("hubble", h);
        theory::write_cosmology(tw, cosmo, "snapshot");
        tw.attr("trees", tdir);
        tw.attr("radius", radius);
        tw.attr("select", select);
        tw.attr("particle_mass_msun", mp);
        tw.attr("host_min_particles", host_min_particles);
        tw.attr("min_particles", min_particles);
        tw.attr("x_max", x_max);
        tw.attr("merged", int64_t(!no_merged));
        tw.attr("splash_mu_max", splash_mu_max);
        tw.attr("web", use_web ? "tidal" : "none");
        tw.attr("web_smooth_mpc", web_smooth_mpc);
        tw.attr("web_grid", web_grid);
        tw.attr("web_coarsen", web_coarsen);
        tw.attr("n_hosts", int64_t(nh));
        tw.attr("n_hosts_missing", hosts_missing);
        tw.attr("n_candidates", int64_t(cand.size()));
        tw.attr("n_satellites", int64_t(ns));
        tw.attr("n_merged", int64_t(nm));
        tw.attr("n_boot", int64_t(n_boot));
        tw.attr("seed", int64_t(seed));
        tw.attr("min_count", int64_t(min_count));
        tw.attr("bk08", "tau/tau_dyn = 0.216 (Mh/Ms)^1.3 / ln(1+Mh/Ms) exp(1.9 eta) (r_c/R200)^1.0, tau_dyn = R200/V200");
        tw.f64("mass_edges", mass_edges);
        tw.f64("x_edges", x_edges);
        tw.f64("t_edges", t_edges);
        tw.f64("mu_edges", mu_edges);
        tw.f64("peri_edges", peri_edges);
        tw.f64("cos_edges", cos_edges);
        tw.f64("apo_percentiles", std::vector<double>(kApoPercentiles, kApoPercentiles + 3));
        tw.strings("class_names", std::vector<std::string>(kClassNames, kClassNames + kClasses));
        tw.i64("snaps", snaps_t);
        {
            std::vector<double> zt, tt;
            for (int64_t s : snaps_t) {
                zt.push_back(st.z[size_t(s)]);
                tt.push_back(st.t[size_t(s)]);
            }
            tw.f64("snap_redshift", zt);
            tw.f64("snap_t_gyr", tt);
        }
        // hosts
        std::vector<int64_t> h_nsat(nh), h_nmrg(nh);
        std::vector<uint8_t> h_found(host_found);
        std::vector<double> hp(nh * 3);
        for (size_t k = 0; k < nh; k++) {
            h_nsat[k] = int64_t(host_sats[k].size());
            h_nmrg[k] = int64_t(host_merged[k].size());
            for (int a = 0; a < 3; a++) hp[k * 3 + size_t(a)] = hpos[k][size_t(a)];
        }
        tw.i64("host_subfind", hsubf);
        tw.f64("host_pos_mpc", hp, {hsize_t(nh), 3});
        tw.f64("host_mass_msun", hmass);
        tw.f64("host_r200_mpc", hrad);
        tw.i64("host_mass_bin", hbin);
        tw.u8("host_in_trees", h_found);
        tw.i64("host_n_satellites", h_nsat);
        tw.i64("host_n_merged", h_nmrg);
        if (use_web) {
            tw.f64("host_tidal_ev", host_ev, {hsize_t(nh), 3});
            tw.f64("host_tidal_evec", host_evec, {hsize_t(nh), 3, 3});
        }
        // surviving satellites
        tw.i64("sat_subfind", s_subf);
        tw.i64("sat_host", s_host);
        tw.u8("sat_member", s_member);
        tw.i64("sat_n_points", s_npts);
        tw.i8("sat_class", s_cls);
        tw.f64("sat_x", s_x);
        tw.f64("sat_vr", s_vr);
        tw.f64("sat_r_mpc", s_r);
        tw.f64("sat_mass_msun", s_mnow);
        tw.f64("sat_peak_mass_msun", s_mpeak);
        tw.f64("sat_mass_ratio", s_mratio);
        tw.f64("sat_vmax_ratio", s_vratio);
        tw.u8("sat_ever_inside", s_ever);
        tw.u8("sat_censored", s_cens);
        tw.f64("sat_z_infall", s_zinf);
        tw.f64("sat_t_infall_gyr", s_tinf);
        tw.f64("sat_t_since_infall_gyr", s_tsince);
        tw.i64("sat_n_peri", s_nperi);
        tw.f64("sat_t_peri1_gyr", s_tperi);
        tw.f64("sat_x_peri1", s_xperi);
        tw.f64("sat_t_apo1_gyr", s_tapo);
        tw.f64("sat_x_apo1", s_xapo);
        tw.f64("sat_mu_infall", s_mu);
        tw.f64("sat_mass_infall_msun", s_msi);
        tw.f64("sat_host_mass_infall_msun", s_mhi);
        tw.f64("sat_eta", s_eta);
        tw.f64("sat_xc", s_xc);
        tw.f64("sat_tau_dyn_gyr", s_tdyn);
        tw.f64("sat_tau_bk08_gyr", s_tbk);
        tw.u8("sat_merged_predicted", s_pred);
        tw.i8("sat_preprocessed", s_pre);
        tw.f64("sat_infall_dir", s_dir, {hsize_t(ns), 3});
        tw.f64("sat_cos_e1", s_c1);
        tw.f64("sat_cos_e3", s_c3);
        // merged satellites
        tw.i64("mrg_subhalo_id", m_sid);
        tw.i64("mrg_snap_last", m_snap_last);
        tw.i64("mrg_snap_merge", m_snap_merge);
        tw.i64("mrg_host", m_host);
        tw.i64("mrg_n_points", m_npts);
        tw.u8("mrg_ever_inside", m_ever);
        tw.u8("mrg_censored", m_cens);
        tw.f64("mrg_z_infall", m_zinf);
        tw.f64("mrg_t_infall_gyr", m_tinf);
        tw.f64("mrg_t_merge_gyr", m_tmerge);
        tw.f64("mrg_tau_merge_gyr", m_taum);
        tw.i64("mrg_n_peri", m_nperi);
        tw.f64("mrg_x_peri1", m_xperi);
        tw.f64("mrg_x_apo1", m_xapo);
        tw.f64("mrg_mu_infall", m_mu);
        tw.f64("mrg_mass_infall_msun", m_msi);
        tw.f64("mrg_host_mass_infall_msun", m_mhi);
        tw.f64("mrg_peak_mass_msun", m_mpeak);
        tw.f64("mrg_eta", m_eta);
        tw.f64("mrg_xc", m_xc);
        tw.f64("mrg_tau_dyn_gyr", m_tdyn);
        tw.f64("mrg_tau_bk08_gyr", m_tbk);
        tw.u8("mrg_merged_predicted", m_pred);
        tw.i8("mrg_preprocessed", m_pre);
        tw.f64("mrg_cos_e1", m_c1);
        tw.f64("mrg_cos_e3", m_c3);
        // the stacks
        const std::vector<std::string> stat_names{"ever_inside", "peri_passed", "mass_ratio", "vmax_ratio", "x_peri1",
                                                  "x_apo1_pct", "merged", "merged_predicted", "log_tau_ratio",
                                                  "t_since_infall", "preprocessed", "cos_infall"};
        tw.strings("stat_names", stat_names);
        const std::vector<int64_t> offs{int64_t(L.ever()),    int64_t(L.peri()),   int64_t(L.mloss()), int64_t(L.vloss()),
                                        int64_t(L.xperi()),   int64_t(L.apo()),    int64_t(L.fmerged()), int64_t(L.fpred()),
                                        int64_t(L.tau()),     int64_t(L.tsince()), int64_t(L.pre()),   int64_t(L.cosv()),
                                        int64_t(L.size())};
        tw.i64("stat_offsets", offs);
        tw.i64("count_hosts", count_hosts);
        tw.i64("count_satellites", count_sats);
        tw.i64("count_merged", count_merged);
        tw.i64("count_class", count_class, {hsize_t(NM), hsize_t(kClasses)});
        tw.i64("count_n_peri", count_nperi, {hsize_t(NM), hsize_t(kNPeriBins)});
        tw.f64("stat", stat, {hsize_t(NM), hsize_t(NS), 3});
        tw.f64("stat_n", stat_n, {hsize_t(NM), hsize_t(NS)});
        tw.f64("hist_x_peri1", hist_xperi, {hsize_t(NM), hsize_t(kPeriHist)});
        tw.f64("hist_cos_infall", hist_cos, {hsize_t(NM), 2, hsize_t(kCosBins)});
        tw.attr("ps_x_max", x_max);
        tw.attr("ps_vr_max", kPsVmax);
        tw.i64("ps_count", ps_count, {hsize_t(NM), hsize_t(kClasses), hsize_t(kPsX), hsize_t(kPsV)});
        tw.f64("ps_t_since_infall", ps_tsince, {hsize_t(NM), hsize_t(kPsX), hsize_t(kPsV)});
        tw.attr("example_host", ex_host);
        tw.i64("example_sat", ex_sat);
        tw.f64("example_x", ex_x, {hsize_t(ex_sat.size()), hsize_t(nst)});
        tw.close();
        const size_t a = nmb;
        auto cls_n = [&](int c) { return std::to_string(count_class[a * kClasses + size_t(c)]); };
        auto sv_at = [&](size_t j) { return fmt_g(stat[(a * NS + j) * 3], 3); };
        say("lamina satellites: " + std::to_string(count_sats[a]) + " satellites of " + std::to_string(count_hosts[a]) +
            " hosts: " + cls_n(0) + " infalling, " + cls_n(1) + " on first approach, " + cls_n(2) + " orbiting, " + cls_n(3) +
            " backsplash; first pericentre median " + sv_at(L.xperi()) + " R200, first apocentres (mu < " +
            fmt_g(splash_mu_max) + ") 50/75/87% " + sv_at(L.apo()) + "/" + sv_at(L.apo() + 1) + "/" + sv_at(L.apo() + 2) +
            " R200; " + std::to_string(count_merged[a]) + " merged; pre-processed " + sv_at(L.pre()) + " -> " + out);
        return 0;
    } catch (const std::exception& e) {
        say("lamina satellites: " + path + ": " + e.what());
        return 1;
    }
}

}  // namespace lamina
