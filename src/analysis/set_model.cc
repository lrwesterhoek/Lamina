#include "set_model.h"

#include <cmath>

#include "util.h"

namespace lamina {

namespace {
constexpr double kLambda = 0.6911;             // (lamina twin's: TNG's, Planck 2015)
}

double SetModel::omega_l() const { return !dark_energy ? 0. : omega_m == kTwinOmegaM ? kLambda : 1. - omega_m; }

bool SetModel::operator==(const SetModel& o) const {
    auto near = [](double a, double b) { return std::abs(a - b) < 1e-5; };         // (a twin.json has six digits)
    const double ol = omega_l();
    return near(omega_m, o.omega_m) && near(sigma_8, o.sigma_8) && near(ol, o.omega_l()) && (ol < 1e-5 || (near(de.w0, o.de.w0) && near(de.wa, o.de.wa)));
}

std::string SetModel::words(const SetModel& other) const {
    std::string s;
    auto add = [&](const std::string& w) { s += (s.empty() ? "" : ", ") + w; };
    if (omega_m != other.omega_m) add("Omega_m = " + fmt_g(omega_m, 6));
    if (sigma_8 != other.sigma_8) add("sigma_8 = " + fmt_g(sigma_8, 6));
    if (!dark_energy) {
        if (other.dark_energy) add("no dark energy");
    } else if (!other.dark_energy && de.lambda()) {
        add("dark energy");
    } else if (!other.dark_energy || de.w0 != other.de.w0 || de.wa != other.de.wa) {
        add("w0 = " + fmt_g(de.w0, 6) + (de.wa != 0. || other.de.wa != 0. ? ", wa = " + fmt_g(de.wa, 6) : ""));
    }
    return s;
}

std::vector<std::string> SetModel::twin_options() const {
    std::vector<std::string> a;
    if (omega_m != kTwinOmegaM) a.push_back("--omega-m=" + fmt_g(omega_m, 9));
    if (sigma_8 != kTwinSigma8) a.push_back("--sigma-8=" + fmt_g(sigma_8, 9));
    if (!dark_energy) a.push_back("--no-dark-energy");
    else if (!de.lambda()) a.insert(a.end(), {"--w0=" + fmt_g(de.w0, 9), "--wa=" + fmt_g(de.wa, 9)});
    return a;
}

json::object SetModel::to_json() const {
    json::object c;
    if (omega_m != kTwinOmegaM) c["Omega_m"] = omega_m;
    if (sigma_8 != kTwinSigma8) c["sigma_8"] = sigma_8;
    if (!dark_energy || !de.lambda()) c["Omega_L"] = omega_l(), c["w0"] = de.w0, c["wa"] = de.wa;
    return c;
}

SetModel SetModel::from(const json::object* c) {
    SetModel m;
    auto num = [&](const char* k, double none) {
        const json::value* v = c ? c->if_contains(k) : nullptr;
        return v && v->is_number() ? v->to_number<double>() : none;
    };
    m.omega_m = num("Omega_m", kTwinOmegaM), m.sigma_8 = num("sigma_8", kTwinSigma8);
    m.dark_energy = num("Omega_L", 1.) > 0.;
    if (m.dark_energy) m.de.w0 = num("w0", -1.), m.de.wa = num("wa", 0.);
    return m;
}

double SetModel::growth(double z) const {
    return sigma_8 * growth_d(1. / (1. + z), omega_m, omega_l(), de) / growth_d(1., omega_m, 1. - omega_m);
}

std::optional<double> SetModel::redshift_of_growth(double g) const {
    double early = 200., late = -0.9899;       // (lamina twin's range of outputs)
    if (!(growth(early) < g) || !(growth(late) > g)) return std::nullopt;
    double lo = std::log1p(late), hi = std::log1p(early);
    for (int i = 0; i < 60; ++i) {
        const double mid = 0.5 * (lo + hi);
        (growth(std::expm1(mid)) > g ? lo : hi) = mid;
    }
    const double z = std::round(std::expm1(0.5 * (lo + hi)) * 1e6) / 1e6;
    return z == 0. ? 0. : z;                   // (no -0)
}

}  // namespace lamina
