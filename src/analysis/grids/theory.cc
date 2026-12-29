#include "theory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>

#include "fieldset.h"
#include "grid_input.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../runs/run_layout.h"
#include "../base/table_io.h"
#include "../base/util.h"

namespace lamina::theory {

double tophat_w(double x) { return x > 1e-6 ? 3.0 * (std::sin(x) - x * std::cos(x)) / std::pow(x, 3.0) : 1.0; }

namespace {

constexpr double kPi = M_PI;

double sq(double x) { return x * x; }

// np.trapz(y, x): (diff(x) * (y[1:] + y[:-1]) / 2.0).sum() with numpy's pairwise sum.
double trapz(const double* y, const double* x, size_t n) {
    if (n < 2) return 0.0;
    std::vector<double> t(n - 1);
    for (size_t i = 0; i + 1 < n; i++) t[i] = ((x[i + 1] - x[i]) * (y[i + 1] + y[i])) / 2.0;
    return pairwise_sum<double>(t.data(), int64_t(t.size()));
}

double sum(const std::vector<double>& v) { return pairwise_sum<double>(v.data(), int64_t(v.size())); }

// (matter, Lambda and curvature: Cosmo::lambda)
double e_of_a(double a, double om, double ol) { return std::sqrt(om / std::pow(a, 3.0) + ol + (1.0 - om - ol) / sq(a)); }

// The growth factor before it is normalised: H(a) integral_0^a da' / (a' H(a'))^3 on 4000 points.
double growth_raw(double a, const Cosmo& c) {
    const std::vector<double> x = np_linspace(1e-8, a, 4000);
    std::vector<double> f(x.size());
    for (size_t i = 0; i < x.size(); i++) f[i] = 1.0 / std::pow(x[i] * e_of_a(x[i], c.omega_m, c.omega_l), 3.0);
    return e_of_a(a, c.omega_m, c.omega_l) * trapz(f.data(), x.data(), x.size());
}

// The sigma_8 normalisation: sigma8^2 over the variance of the unnormalised k^n_s T^2 in top-hat spheres of R = 8/h.
double linear_amplitude(const Cosmo& c) {
    const std::vector<double> k = geomspace(1e-5, 1e3, 20000);
    const double r = 8.0 / c.h;
    std::vector<double> integ(k.size()), lk(k.size());
    for (size_t i = 0; i < k.size(); i++) {
        const double t = transfer(k[i], c);
        const double pk = std::pow(k[i], c.n_s) * sq(t);
        integ[i] = pk * sq(tophat_w(k[i] * r)) * std::pow(k[i], 3.0) / (2.0 * sq(kPi));
        lk[i] = std::log(k[i]);
    }
    const double s = std::sqrt(trapz(integ.data(), lk.data(), k.size()));
    return sq(c.sigma8 / s);
}

struct Pk0 {
    std::vector<double> k, log_k, pk;
};

bool same_cosmo(const Cosmo& a, const Cosmo& b) {
    return a.h == b.h && a.omega_m == b.omega_m && a.omega_l == b.omega_l && a.omega_b == b.omega_b &&
           a.sigma8 == b.sigma8 && a.n_s == b.n_s && a.de.w0 == b.de.w0 && a.de.wa == b.de.wa && a.curvature == b.curvature;
}

// P_lin(k, z = 0) on 6000 points from 1e-5 to 1e3 / Mpc, kept per cosmology (a deque: a
// table handed out stays where it is when another cosmology's is added)
const Pk0& pk0(const Cosmo& c) {
    static std::mutex mu;
    static std::deque<std::pair<Cosmo, Pk0>> cache;
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache)
        if (same_cosmo(e.first, c)) return e.second;
    Pk0 p;
    p.k = geomspace(1e-5, 1e3, 6000);
    const double a = linear_amplitude(c);
    const double d0 = growth(0.0, c);
    p.pk.resize(p.k.size());
    p.log_k.resize(p.k.size());
    for (size_t i = 0; i < p.k.size(); i++) {
        p.pk[i] = a * std::pow(p.k[i], c.n_s) * sq(transfer(p.k[i], c)) * sq(d0);
        p.log_k[i] = std::log(p.k[i]);
    }
    cache.emplace_back(c, std::move(p));
    return cache.back().second;
}

// a snapshot file (no id: it is not there, or cannot be read) and its values
h5::Id opened(const std::string& file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec)) return {};
    try {
        h5::quiet();
        return h5::open_file(file);
    } catch (const h5::Error&) {
        return {};
    }
}
std::optional<double> stored(const h5::Id& file, const char* name) { return file.ok() ? h5::snapshot_value(file, name) : std::nullopt; }

}  // namespace

std::optional<RunCosmology> run_cosmology(const std::string& path) {
    const std::string folder = runs::marked_folder(path);
    for (const char* marker : {"zoom.json", "dmo.json", "twin.json"}) {
        const auto file = folder.empty() ? std::nullopt : read_json_file(folder + "/" + marker);
        const json::value* v = file && file->is_object() ? file->as_object().if_contains("cosmology") : nullptr;
        if (!v || !v->is_object() || !v->as_object().contains("Omega_m")) continue;
        Cosmo c;
        auto take = [&](const char* name, double& to) {
            if (const json::value* x = v->as_object().if_contains(name); x && x->is_number()) to = x->to_number<double>();
        };
        take("Omega_m", c.omega_m), take("Omega_L", c.omega_l), take("h", c.h), take("Omega_b", c.omega_b), take("n_s", c.n_s);
        take("sigma_8", c.sigma8), take("sigma_8_run", c.sigma8);     // (of its initial conditions, and its own)
        take("w0", c.de.w0), take("wa", c.de.wa);
        c.curvature = c.omega_l != 0.0;
        return RunCosmology{c, marker};
    }
    return std::nullopt;
}

FoundCosmo find_cosmology(const std::function<std::optional<double>(const char*)>& value, const std::optional<RunCosmology>& run) {
    FoundCosmo f;
    Cosmo& c = f.c;
    if (run) c = run->c;
    auto get = [&](const char* name) {
        const auto v = value ? value(name) : std::nullopt;
        return v && std::isfinite(*v) ? v : std::nullopt;
    };
    const auto om = get("Omega0"), ol = get("OmegaLambda"), h = get("HubbleParam");
    const bool om_ok = om && *om > 0.0 && *om <= 1.5, h_ok = h && *h > 0.1 && *h < 2.0, ol_ok = ol && *ol <= 2.0 && (*ol > 0.0 || (*ol == 0.0 && om_ok));     // (none, and no matter either: a header left empty)
    if (om_ok) c.omega_m = *om;
    if (ol_ok) c.omega_l = *ol;
    else if (om_ok && !run) c.omega_l = 1.0 - c.omega_m;       // flat
    if (h_ok) c.h = *h;
    if (const auto w0 = get("DarkEnergyW0")) c.de.w0 = *w0, c.de.wa = get("DarkEnergyWa").value_or(0.0);
    if (const auto ok = get("OmegaCurvature"); ok && *ok == 0.0) c.curvature = false;
    if (const auto ob = get("OmegaBaryon"); ob && *ob > 0.005 && *ob < c.omega_m) c.omega_b = *ob;
    if (const auto ns = get("SpectralIndex"); ns && *ns > 0.5 && *ns < 1.5) c.n_s = *ns;
    if (const auto s8 = get("Sigma8"); s8 && *s8 > 0.0 && *s8 < 5.0) c.sigma8 = *s8;
    f.no_omega = !run && !om_ok, f.no_h = !run && !h_ok;
    const std::string rest = run ? run->marker : "planck2015";
    const int found = int(om_ok) + int(ol_ok) + int(h_ok);
    f.source = found == 3 ? "header" : found == 0 ? rest : "header+" + rest;
    return f;
}

Cosmo snapshot_cosmology(const std::string& path, std::string* source) {
    namespace fs = std::filesystem;
    std::string file;
    std::error_code ec;
    if (fs::is_regular_file(path, ec) && (H5Fis_hdf5(path.c_str()) > 0 || h5::binary_header_value(path, "Omega0"))) file = path;
    else {
        // a snapshot folder holds its combined_*.hdf5; a grid root '<folder>/<prefix>' and a stack folder sit in one
        if (fs::is_directory(path, ec)) file = first_combined_in(path);
        if (file.empty()) {
            const fs::path parent = fs::path(path).parent_path();
            file = first_combined_in(parent.empty() ? std::string(".") : parent.generic_string());
        }
        if (file.empty()) {
            OutputInput grids;
            grids.root = path;
            if (const auto there = snapshot_files(grids); !there.empty()) file = there.front();
        }
    }
    const std::string& at = file.empty() ? path : file;
    const h5::Id snapshot = opened(file);
    const FoundCosmo f = find_cosmology([&](const char* name) {
        const auto binary = h5::binary_header_value(file, name);
        return binary ? binary : stored(snapshot, name);
    }, run_cosmology(at));
    if (const std::string missing = f.missing(); !missing.empty()) {
        static std::mutex mu;
        static std::set<std::string> told;
        std::lock_guard<std::mutex> lock(mu);
        if (told.insert(at).second) std::cerr << "no " << missing << " found with " << at << ": Planck 2015's taken" << std::endl;
    }
    if (source) *source = f.source;
    return f.c;
}

Cosmo dmo_cosmology(const std::string& file, const std::string& ics) {
    const h5::Id snapshot = opened(file), start = opened(ics);
    const FoundCosmo f = find_cosmology([&](const char* name) {
        const auto v = stored(snapshot, name);
        return v ? v : stored(start, name);
    }, run_cosmology(file));
    if (f.no_omega || f.no_h) throw std::runtime_error(file + ": no " + (f.no_omega ? "Omega0" : "HubbleParam") + " in its header");
    return f.c;
}

void write_cosmology(TableWriter& t, const Cosmo& c, const std::string& source) {
    t.attr("omega_m", c.omega_m);
    t.attr("omega_lambda", c.omega_l);
    t.attr("hubble_h", c.h);
    t.attr("omega_b", c.omega_b);
    t.attr("sigma8", c.sigma8);
    t.attr("n_s", c.n_s);
    if (!c.de.lambda()) {
        t.attr("dark_energy_w0", c.de.w0);
        t.attr("dark_energy_wa", c.de.wa);
    }
    if (!c.curvature) t.attr("omega_curvature", 0.0);
    t.attr("cosmology", source);
}

Cosmo read_cosmology(const TableReader& t, std::string* source) {
    Cosmo c;
    auto take = [&](const char* name, double& v) {
        if (h5::has_attr(t.id(), name)) v = t.attr_f64(name);
    };
    take("omega_m", c.omega_m);
    take("omega_lambda", c.omega_l);
    take("hubble_h", c.h);
    take("omega_b", c.omega_b);
    take("sigma8", c.sigma8);
    take("n_s", c.n_s);
    take("dark_energy_w0", c.de.w0);
    take("dark_energy_wa", c.de.wa);
    c.curvature = !h5::has_attr(t.id(), "omega_curvature");
    if (source) *source = h5::has_attr(t.id(), "cosmology") ? t.attr_str("cosmology") : std::string("planck2015");
    return c;
}

double e2_of_z(double z, const Cosmo& c) {
    const double de = c.de.lambda() ? c.omega_l : c.omega_l * dark_energy_density(1.0 / (1.0 + z), c.de);
    return c.omega_m * std::pow(1.0 + z, 3.0) + c.omega_k() * std::pow(1.0 + z, 2.0) + de;
}

double omega_m_of_z(double z, const Cosmo& c) { return c.omega_m * std::pow(1.0 + z, 3.0) / e2_of_z(z, c); }

double omega_l_of_z(double z, const Cosmo& c) {
    const double de = c.de.lambda() ? c.omega_l : c.omega_l * dark_energy_density(1.0 / (1.0 + z), c.de);
    return de / e2_of_z(z, c);
}

double hubble_of_a(double a, const Cosmo& c) { return 100.0 * c.h * std::sqrt(e2_of_z(1.0 / a - 1.0, c)); }

double age_gyr(double a, const Cosmo& c) {
    const int n = 4000;
    double sum = 0;
    for (int i = 1; i <= n; i++) {
        const double s = double(i) / n;
        sum += 2.0 / (s * hubble_of_a(a * s * s, c)) * (i == n ? 1.0 : (i % 2 ? 4.0 : 2.0));
    }
    return sum / (3.0 * n) * kGyrPerMpcKms;
}

std::vector<double> geomspace(double lo, double hi, int num) {
    std::vector<double> y = np_linspace(std::log10(lo), std::log10(hi), num);
    // numpy's 10 ** v is libm's pow; a constant base lets clang (Apple's) call __exp10 instead, an ulp off at times
    static volatile double ten = 10.0;
    const double base = ten;
    for (double& v : y) v = std::pow(base, v);
    if (num > 0) y.front() = lo;
    if (num > 1) y.back() = hi;
    return y;
}

double growth(double z, const Cosmo& c) {
    if (!c.lambda())   // (a DMO run's: no curvature beside the dark energy)
        return growth_d(1.0 / (1.0 + z), c.omega_m, c.omega_l, c.de) / growth_d(1.0, c.omega_m, c.omega_l, c.de);
    return growth_raw(1.0 / (1.0 + z), c) / growth_raw(1.0, c);
}

double growth_rate(double z, const Cosmo& c) {
    const double a = 1.0 / (1.0 + z), om = c.omega_m, ol = c.omega_l;
    if (!c.lambda()) return growth_gp(a, om, ol, c.de) / (sq(a) * expansion_e(a, om, ol, c.de) * growth_d(a, om, ol, c.de));
    // D = E I, I the integral of growth_raw: dlnE/dlna + (a / (a E)^3) / I
    const double e2 = sq(e_of_a(a, om, ol));
    return (1.0 / (sq(a) * growth_raw(a, c)) - 1.5 * om / std::pow(a, 3.0) - (1.0 - om - ol) / sq(a)) / e2;
}

double transfer(double k, const Cosmo& c) {
    const double om = c.omega_m, ob = c.omega_b, h = c.h;
    const double omh2 = om * h * h, obh2 = ob * h * h;
    const double theta = 2.7255 / 2.7;
    const double kh = k / h;
    const double s = 44.5 * std::log(9.83 / omh2) / std::sqrt(1.0 + 10.0 * std::pow(obh2, 0.75));
    const double alpha = 1.0 - 0.328 * std::log(431.0 * omh2) * ob / om + 0.38 * std::log(22.3 * omh2) * sq(ob / om);
    const double gamma_eff = om * h * (alpha + (1.0 - alpha) / (1.0 + std::pow(0.43 * k * s, 4.0)));
    const double q = kh * sq(theta) / gamma_eff;
    const double l0 = std::log(2.0 * M_E + 1.8 * q);
    const double c0 = 14.2 + 731.0 / (1.0 + 62.5 * q);
    return l0 / (l0 + c0 * q * q);
}

std::vector<double> linear_pk(const std::vector<double>& k, double z, const Cosmo& c) {
    // linear_amplitude(c) * k ** n_s * transfer(k) ** 2 * growth(z) ** 2, left to right
    const double a = linear_amplitude(c), d = growth(z, c);
    std::vector<double> out(k.size());
    for (size_t i = 0; i < k.size(); i++) out[i] = a * std::pow(k[i], c.n_s) * sq(transfer(k[i], c)) * sq(d);
    return out;
}

std::vector<double> sigma_tophat(const std::vector<double>& r_mpc, double z, const Cosmo& c) {
    const Pk0& p = pk0(c);
    const double d = growth(z, c);
    const size_t nk = p.k.size();
    std::vector<double> out(r_mpc.size());
#pragma omp parallel for schedule(static) if (r_mpc.size() > 8)
    for (size_t i = 0; i < r_mpc.size(); i++) {
        std::vector<double> integ(nk);
        for (size_t j = 0; j < nk; j++)
            integ[j] = p.pk[j] * sq(tophat_w(r_mpc[i] * p.k[j])) * std::pow(p.k[j], 3.0) / (2.0 * sq(kPi));
        out[i] = std::sqrt(trapz(integ.data(), p.log_k.data(), nk)) * d;
    }
    return out;
}

namespace {

// The Gaussian-filtered moments of the linear Delta^2(k, z) at R: I_j = int Delta^2 y^j exp(-y) dln k, y = (k R)^2
// (j = 0, 1, 2), trapezoids over the z = 0 table times D(z)^2.
std::array<double, 3> gauss_moments(const Pk0& p, double d2, double r) {
    const size_t nk = p.k.size();
    std::array<double, 3> out{0, 0, 0};
    double prev[3] = {0, 0, 0};
    for (size_t i = 0; i < nk; i++) {
        const double k = p.k[i];
        const double y = sq(k * r);
        const double base = d2 * p.pk[i] * k * k * k / (2.0 * sq(kPi)) * std::exp(-y);
        const double cur[3] = {base, base * y, base * y * y};
        if (i > 0) {
            const double dl = p.log_k[i] - p.log_k[i - 1];
            for (int j = 0; j < 3; j++) out[size_t(j)] += 0.5 * dl * (cur[j] + prev[j]);
        }
        for (int j = 0; j < 3; j++) prev[j] = cur[j];
    }
    return out;
}

}  // namespace

HalofitScale halofit_scale(double z, const Cosmo& c) {
    const Pk0& p = pk0(c);
    const double d = growth(z, c), d2 = d * d;
    HalofitScale h;
    h.omega_m_z = omega_m_of_z(z, c);
    h.omega_l_z = omega_l_of_z(z, c);
    // sigma^2(R) falls with R: bisection in ln R for sigma = 1 between 0.01 Mpc and 10^3.5 Mpc
    double lo = std::log(1e-2), hi = std::log(std::pow(10.0, 3.5));
    if (gauss_moments(p, d2, std::exp(lo))[0] < 1.0) {
        h.linear = true;
        return h;
    }
    if (gauss_moments(p, d2, std::exp(hi))[0] > 1.0) throw std::runtime_error("halofit: sigma > 1 on every scale");
    for (int it = 0; it < 200 && hi - lo > 1e-12; it++) {
        const double mid = 0.5 * (lo + hi);
        if (gauss_moments(p, d2, std::exp(mid))[0] > 1.0) lo = mid;
        else hi = mid;
    }
    const double r = std::exp(0.5 * (lo + hi));
    const std::array<double, 3> m = gauss_moments(p, d2, r);
    // d ln sigma^2 / d ln R = -2 I1 / I0; d^2 ln sigma^2 / d ln R^2 = (4 I2 - 4 I1) / I0 - 4 I1^2 / I0^2
    h.k_sigma = 1.0 / r;
    h.n_eff = -3.0 + 2.0 * m[1] / m[0];
    h.curvature = (4.0 * m[1] - 4.0 * m[2]) / m[0] + 4.0 * sq(m[1] / m[0]);
    return h;
}

std::vector<double> halofit_pk(const std::vector<double>& k, double z, const Cosmo& c) {
    const std::vector<double> pl = linear_pk(k, z, c);
    const HalofitScale s = halofit_scale(z, c);
    if (s.linear) return pl;
    const double n = s.n_eff, C = s.curvature;
    // Takahashi et al. (2012) eqs. A6-A13 with w = -1 (the 1 + w terms vanish)
    const double an = std::pow(10.0, 1.5222 + 2.8553 * n + 2.3706 * n * n + 0.9903 * n * n * n + 0.2250 * n * n * n * n -
                                         0.6038 * C);
    const double bn = std::pow(10.0, -0.5642 + 0.5864 * n + 0.5716 * n * n - 1.5474 * C);
    const double cn = std::pow(10.0, 0.3698 + 2.0404 * n + 0.8161 * n * n + 0.5869 * C);
    const double gamma = 0.1971 - 0.0843 * n + 0.8460 * C;
    const double alpha = std::fabs(6.0835 + 1.3373 * n - 0.1959 * n * n - 5.5274 * C);
    const double beta = 2.0379 - 0.7354 * n + 0.3157 * n * n + 1.2490 * n * n * n + 0.3980 * n * n * n * n - 0.1682 * C;
    const double mu = 0.0, nu = std::pow(10.0, 5.2105 + 3.6902 * n);
    // f1, f2, f3 of Omega_m(z): CAMB's halofit, the flat (b) and open (a) forms weighted by Omega_L / (1 - Omega_m)
    double f1 = 1.0, f2 = 1.0, f3 = 1.0;
    const double om = s.omega_m_z, ov = s.omega_l_z;
    if (std::fabs(1.0 - om) > 0.01) {
        const double frac = ov / (1.0 - om);
        f1 = frac * std::pow(om, -0.0307) + (1.0 - frac) * std::pow(om, -0.0732);
        f2 = frac * std::pow(om, -0.0585) + (1.0 - frac) * std::pow(om, -0.1423);
        f3 = frac * std::pow(om, 0.0743) + (1.0 - frac) * std::pow(om, 0.0725);
    }
    std::vector<double> out(k.size());
    for (size_t i = 0; i < k.size(); i++) {
        if (!(k[i] > 0)) {
            out[i] = pl[i];
            continue;
        }
        const double k3 = k[i] * k[i] * k[i] / (2.0 * sq(kPi));
        const double dl = pl[i] * k3;                    // Delta^2_L
        const double y = k[i] / s.k_sigma;
        const double fy = y / 4.0 + y * y / 8.0;
        const double dq = dl * std::pow(1.0 + dl, beta) / (1.0 + alpha * dl) * std::exp(-fy);
        const double dh1 = an * std::pow(y, 3.0 * f1) / (1.0 + bn * std::pow(y, f2) + std::pow(f3 * cn * y, 3.0 - gamma));
        const double dh = dh1 / (1.0 + mu / y + nu / (y * y));
        out[i] = (dq + dh) / k3;
    }
    return out;
}

std::vector<double> svdw_multiplicity(const std::vector<double>& s, double delta_v, double delta_c) {
    const double dv = std::fabs(delta_v);
    const size_t n = s.size();
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = std::sqrt(2.0 / kPi) * (dv / s[i]) * std::exp(-0.5 * sq(dv / s[i]));
    if (std::isfinite(delta_c)) {
        const double dd = dv / (delta_c + dv);
        std::vector<double> x(n);
        double xmin = INFINITY;
        bool any = false;
        for (size_t i = 0; i < n; i++) {
            x[i] = dd * s[i] / dv;
            if (x[i] >= 0.1) {
                any = true;
                xmin = std::min(xmin, x[i]);
            }
        }
        if (any) {
            const int64_t jmax = int64_t(std::ceil(12.0 / (kPi * xmin))) + 2;
            std::vector<double> terms(static_cast<size_t>(jmax));
            for (size_t i = 0; i < n; i++) {
                if (!(x[i] >= 0.1)) continue;
                for (int64_t jj = 0; jj < jmax; jj++) {
                    const double j = double(jj + 1);
                    terms[size_t(jj)] = std::exp(-0.5 * sq(j * kPi * x[i])) * j * kPi * sq(x[i]) * std::sin(j * kPi * dd);
                }
                out[i] = 2.0 * pairwise_sum<double>(terms.data(), jmax);
            }
        }
    }
    for (double& v : out) v = std::max(v, 0.0);
    return out;
}

std::vector<double> void_size_function(const std::vector<double>& r, double z, const std::string& model, const Cosmo& c) {
    if (model != "vdn" && model != "svdw") throw std::invalid_argument("model must be 'vdn' or 'svdw', got '" + model + "'");
    const double ratio = std::pow(1.0 + kDeltaVNonlinear, -1.0 / 3.0);
    const double eps = 1e-3;
    const size_t n = r.size();
    std::vector<double> r_l(n), rp(n), rm(n);
    for (size_t i = 0; i < n; i++) {
        r_l[i] = r[i] / ratio;
        rp[i] = r_l[i] * std::exp(eps);
        rm[i] = r_l[i] * std::exp(-eps);
    }
    const std::vector<double> s = sigma_tophat(r_l, z, c), sp = sigma_tophat(rp, z, c), sm = sigma_tophat(rm, z, c);
    const std::vector<double> f = svdw_multiplicity(s);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) {
        const double dlninv = -(std::log(sp[i]) - std::log(sm[i])) / (2.0 * eps);
        const double vol = 4.0 / 3.0 * kPi * std::pow(model == "vdn" ? r[i] : r_l[i], 3.0);
        out[i] = f[i] / vol * dlninv;
    }
    return out;
}

std::vector<double> void_dn_dlnr_binned(const std::vector<double>& e, double z, const std::string& model, int n,
                                        const Cosmo& c) {
    std::vector<double> out;
    for (size_t i = 0; i + 1 < e.size(); i++) {
        const std::vector<double> v = void_size_function(geomspace(e[i], e[i + 1], n), z, model, c);
        out.push_back(sum(v) / double(v.size()));
    }
    return out;
}

double void_number_between(double lo, double hi, double z, const std::string& model, int n, const Cosmo& c) {
    if (!(std::isfinite(lo) && std::isfinite(hi) && 0 < lo && lo < hi)) return 0.0;
    const std::vector<double> g = geomspace(lo, hi, n);
    const std::vector<double> v = void_size_function(g, z, model, c);
    std::vector<double> lg(g.size());
    for (size_t i = 0; i < g.size(); i++) lg[i] = std::log(g[i]);
    return trapz(v.data(), lg.data(), g.size());
}

std::vector<double> void_cumulative(const std::vector<double>& r, double z, const std::string& model, const Cosmo& c) {
    const double rmin = *std::min_element(r.begin(), r.end()), rmax = *std::max_element(r.begin(), r.end());
    const std::vector<double> grid = geomspace(rmin, 100.0 * rmax, 1200);
    const std::vector<double> dn = void_size_function(grid, z, model, c);
    const size_t n = grid.size();
    std::vector<double> lg(n), tail(n, 0.0);
    for (size_t i = 0; i < n; i++) lg[i] = std::log(grid[i]);
    double acc = 0.0;                         // np.cumsum(seg[::-1])[::-1]: summed from the far end
    for (size_t i = n - 1; i-- > 0;) {
        acc += 0.5 * (dn[i + 1] + dn[i]) * (lg[i + 1] - lg[i]);
        tail[i] = acc;
    }
    std::vector<double> lr(r.size());
    for (size_t i = 0; i < r.size(); i++) lr[i] = std::log(r[i]);
    return np_interp(lr, lg, tail);
}

namespace {

double bbks_f(double x) {
    const double a = std::sqrt(2.5);
    return (std::pow(x, 3.0) - 3.0 * x) / 2.0 * (std::erf(a * x) + std::erf(a * x / 2.0)) +
           std::sqrt(2.0 / (5.0 * kPi)) * ((31.0 * x * x / 4.0 + 1.6) * std::exp(-5.0 * x * x / 8.0) +
                                           (x * x / 2.0 - 1.6) * std::exp(-2.5 * x * x));
}

std::vector<double> quantiles(const std::vector<double>& grid, const std::vector<double>& pdf, const std::vector<double>& pct) {
    const double step = grid[1] - grid[0];
    std::vector<double> cdf(pdf.size() + 1, 0.0), edges(grid.size() + 1);
    double acc = 0.0;
    for (size_t i = 0; i < pdf.size(); i++) cdf[i + 1] = (acc += pdf[i]);
    for (double& v : cdf) v = v / acc;
    edges[0] = grid[0] - step / 2;
    for (size_t i = 0; i < grid.size(); i++) edges[i + 1] = grid[i] + step / 2;
    std::vector<double> q(pct.size());
    for (size_t i = 0; i < pct.size(); i++) q[i] = pct[i] / 100.0;
    return np_interp(q, cdf, edges);
}

}  // namespace

namespace {

// The (e, p) cell centres and BBKS's eigenvalue weight on its domain; q = 3 e^2 + p^2
struct EpGrid {
    int n = 0;
    std::vector<double> e, p, w, q;
    double da = 0;
};

EpGrid ep_grid(int n) {
    EpGrid g;
    g.n = n;
    const size_t ne = size_t(n), np_ = size_t(2 * n);
    g.e.resize(ne);
    g.p.resize(np_);
    for (size_t i = 0; i < ne; i++) g.e[i] = (double(i) + 0.5) * (0.5 / n);
    for (size_t j = 0; j < np_; j++) g.p[j] = -0.5 + (double(j) + 0.5) * (0.5 / n);
    g.w.resize(ne * np_);
    g.q.resize(ne * np_);
    for (size_t i = 0; i < ne; i++)
        for (size_t j = 0; j < np_; j++) {
            const double E = g.e[i], P = g.p[j];
            const bool dom = P <= E && (E <= 0.25 ? P >= -E : P >= 3.0 * E - 1.0);
            const double v = dom ? E * (E * E - P * P) * (1.0 - 2.0 * P) * (sq(1.0 + P) - 9.0 * E * E) : 0.0;
            g.w[i * np_ + j] = std::max(v, 0.0);
            g.q[i * np_ + j] = 3.0 * E * E + P * P;
        }
    g.da = sq(0.5 / n);
    return g;
}

// The curvature grid of the mixtures
const std::vector<double>& curvature_grid() {
    static const std::vector<double> X = np_linspace(0.02, 8.0, 400);
    return X;
}

// Per x of curvature_grid() the e- and p-marginals of P(e, p | x) on ep_grid(241), each normalised (made once)
struct Marginals {
    EpGrid g;
    std::vector<double> me, mp;     // (X, ne), (X, np)
};

const Marginals& marginals() {
    static std::once_flag once;
    static Marginals m;
    std::call_once(once, [] {
        m.g = ep_grid(241);
        const std::vector<double>& X = curvature_grid();
        const size_t ne = m.g.e.size(), np_ = m.g.p.size();
        m.me.assign(X.size() * ne, 0.0);
        m.mp.assign(X.size() * np_, 0.0);
#pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < X.size(); k++) {
            const double c = -2.5 * X[k] * X[k];
            std::vector<double> j(ne * np_);
            for (size_t t = 0; t < j.size(); t++) j[t] = m.g.w[t] * std::exp(c * m.g.q[t]);
            const double tot = pairwise_sum<double>(j.data(), int64_t(j.size()));
            if (!(tot > 0)) continue;
            std::vector<double> col(np_, 0.0);
            for (size_t i = 0; i < ne; i++) {
                m.me[k * ne + i] = pairwise_sum<double>(j.data() + i * np_, int64_t(np_)) / tot;
                for (size_t t = 0; t < np_; t++) col[t] += j[i * np_ + t];
            }
            for (size_t t = 0; t < np_; t++) m.mp[k * np_ + t] = col[t] / tot;
        }
    });
    return m;
}

bool all_finite(const std::vector<double>& v) {
    for (double x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

}  // namespace

std::vector<double> peak_curvature_pdf(const std::vector<double>* nu, double gamma) {
    const std::vector<double>& X = curvature_grid();
    std::vector<double> f(X.size());
    for (size_t k = 0; k < X.size(); k++) f[k] = std::max(bbks_f(X[k]), 0.0);
    std::vector<double> w(X.size(), 0.0);
    if (!nu) {
        for (size_t k = 0; k < X.size(); k++) w[k] = f[k] * std::exp(-0.5 * sq(X[k]));
    } else {
        std::vector<double> nus;
        for (double v : *nu)
            if (std::isfinite(v)) nus.push_back(v);
        if (nus.empty()) return std::vector<double>(X.size(), std::numeric_limits<double>::quiet_NaN());
        const double g = gamma;
        std::vector<double> rows(nus.size() * X.size());
        for (size_t r = 0; r < nus.size(); r++) {
            double* row = rows.data() + r * X.size();
            for (size_t k = 0; k < X.size(); k++) row[k] = f[k] * std::exp(-0.5 * sq(X[k] - g * nus[r]) / (1.0 - g * g));
            const double s = std::max(pairwise_sum<double>(row, int64_t(X.size())), 1e-300);
            for (size_t k = 0; k < X.size(); k++) row[k] /= s;
        }
        for (size_t k = 0; k < X.size(); k++)       // rows.mean(axis=0)
            w[k] = pairwise_sum<double>(rows.data() + k, int64_t(nus.size()), int64_t(X.size())) / double(nus.size());
    }
    const double ws = pairwise_sum<double>(w.data(), int64_t(w.size()));
    for (double& v : w) v /= ws;
    return w;
}

ShapePercentiles minima_shape_percentiles(const std::vector<double>& pct, const std::vector<double>* nu, double gamma) {
    const Marginals& m = marginals();
    const std::vector<double> wx = peak_curvature_pdf(nu, gamma);
    ShapePercentiles out;
    if (!all_finite(wx)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        out.e.assign(pct.size(), nan);
        out.p.assign(pct.size(), nan);
        out.e_mean = out.p_mean = nan;
        return out;
    }
    const size_t ne = m.g.e.size(), np_ = m.g.p.size();
    std::vector<double> pe(ne, 0.0), pp(np_, 0.0);
    for (size_t k = 0; k < wx.size(); k++) {
        for (size_t i = 0; i < ne; i++) pe[i] += wx[k] * m.me[k * ne + i];
        for (size_t t = 0; t < np_; t++) pp[t] += wx[k] * m.mp[k * np_ + t];
    }
    out.e = quantiles(m.g.e, pe, pct);
    out.p = quantiles(m.g.p, pp, pct);
    std::vector<double> ep(ne), pq(np_);
    for (size_t i = 0; i < ne; i++) ep[i] = m.g.e[i] * pe[i];
    for (size_t t = 0; t < np_; t++) pq[t] = m.g.p[t] * pp[t];
    out.e_mean = sum(ep) / sum(pe);
    out.p_mean = sum(pq) / sum(pp);
    return out;
}

ShapePercentiles minima_shape_percentiles(const std::vector<double>& pct) { return minima_shape_percentiles(pct, nullptr, 0.5); }

ShapePdf minima_shape_pdf(const std::vector<double>* nu, double gamma) {
    const Marginals& m = marginals();
    const std::vector<double> wx = peak_curvature_pdf(nu, gamma);
    const size_t ne = m.g.e.size(), np_ = m.g.p.size();
    ShapePdf out;
    out.e = m.g.e;
    out.p = m.g.p;
    out.pdf_e.assign(ne, 0.0);
    out.pdf_p.assign(np_, 0.0);
    for (size_t k = 0; k < wx.size(); k++) {
        for (size_t i = 0; i < ne; i++) out.pdf_e[i] += wx[k] * m.me[k * ne + i];
        for (size_t t = 0; t < np_; t++) out.pdf_p[t] += wx[k] * m.mp[k * np_ + t];
    }
    const double de = m.g.e[1] - m.g.e[0], dp = m.g.p[1] - m.g.p[0];
    for (double& v : out.pdf_e) v /= de;
    for (double& v : out.pdf_p) v /= dp;
    return out;
}

ShapeJointPdf minima_shape_joint_pdf(const std::vector<double>* nu, double gamma, int n) {
    const EpGrid g = ep_grid(n);
    const std::vector<double>& X = curvature_grid();
    const std::vector<double> wx = peak_curvature_pdf(nu, gamma);
    ShapeJointPdf out;
    out.e = g.e;
    out.p = g.p;
    out.pdf.assign(g.w.size(), 0.0);
    if (!all_finite(wx)) {
        std::fill(out.pdf.begin(), out.pdf.end(), std::numeric_limits<double>::quiet_NaN());
        return out;
    }
    std::vector<double> j(g.w.size());
    for (size_t k = 0; k < X.size(); k++) {
        if (!(wx[k] > 0)) continue;
        const double c = -2.5 * X[k] * X[k];
        for (size_t t = 0; t < j.size(); t++) j[t] = g.w[t] * std::exp(c * g.q[t]);
        const double tot = pairwise_sum<double>(j.data(), int64_t(j.size()));
        if (!(tot > 0)) continue;
        for (size_t t = 0; t < j.size(); t++) out.pdf[t] += wx[k] * j[t] / tot;
    }
    for (double& v : out.pdf) v /= g.da;
    return out;
}

std::array<double, 3> spectral_moments(double sigma_g_mpc, double z, const Cosmo& c) {
    const Pk0& p = pk0(c);
    const size_t nk = p.k.size();
    std::vector<double> base(nk), integ(nk);
    for (size_t i = 0; i < nk; i++)
        base[i] = p.pk[i] * std::exp(-sq(p.k[i] * sigma_g_mpc)) * std::pow(p.k[i], 3.0) / (2.0 * kPi * kPi);
    const double d = growth(z, c);
    std::array<double, 3> out{};
    for (int j = 0; j < 3; j++) {
        for (size_t i = 0; i < nk; i++) integ[i] = base[i] * std::pow(p.k[i], double(2 * j));
        out[size_t(j)] = std::sqrt(trapz(integ.data(), p.log_k.data(), nk)) * d;
    }
    return out;
}

std::array<double, 2> bbks_gamma(double sigma_g_mpc, const Cosmo& c) {
    const std::array<double, 3> s = spectral_moments(sigma_g_mpc, 0.0, c);
    return {s[1] * s[1] / (s[0] * s[2]), std::sqrt(3.0) * s[1] / s[2]};
}

}  // namespace lamina::theory
