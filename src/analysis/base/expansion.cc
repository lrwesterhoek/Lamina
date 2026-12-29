#include "expansion.h"

#include <cmath>
#include <utility>

namespace lamina {

namespace {

// I(a) = int_0^a da' / (a' E(a'))^3 with Lambda, in u = a'^(5/2) (the integrand ~ a'^(3/2) at small a'), Simpson's
// rule; the part past a = 1 in ln a' (steps in u would leave the integrand's peak near a' = 1 to a few points once a is
// large)
double growth_integral(double a, double om, double ol) {
    const int n = 4000;   // even
    if (a > 1.) {
        const double h = std::log(a) / n;
        double s = 0.;
        for (int i = 0; i <= n; ++i) {
            const double x = std::exp(i * h), ae = x * expansion_e(x, om, ol);
            s += x / (ae * ae * ae) * (i == 0 || i == n ? 1. : (i % 2 ? 4. : 2.));
        }
        return growth_integral(1., om, ol) + s * h / 3.;
    }
    const double umax = std::pow(a, 2.5);
    double s = 0.;
    for (int i = 0; i <= n; ++i) {
        const double u = umax * i / n;
        double f;
        if (i == 0) f = 0.4 * std::pow(om, -1.5);   // the limit of (1 / (a E)^3) da/du at a -> 0
        else {
            const double x = std::pow(u, 0.4);
            const double ae = x * expansion_e(x, om, ol);
            f = 1. / (ae * ae * ae) * 0.4 * std::pow(u, -0.6);
        }
        s += f * (i == 0 || i == n ? 1. : (i % 2 ? 4. : 2.));
    }
    return s * umax / n / 3.;
}

// The integral solution D = 2.5 om E I(a) holds for matter + Lambda only. Anything else: the growth equation itself, dD/dlna = g_p / (a^2 E), dg_p/dlna = 1.5 om D / (a E), from
// matter domination (D = a, g_p = a^1.5 sqrt(om)) with fourth-order Runge-Kutta steps in ln a.
std::pair<double, double> growth_ode(double a, double om, double ol, const DarkEnergy& de) {
    const double a_start = 1e-6;
    const int n = 4000;
    double x = std::log(a_start), d = a_start, g = std::pow(a_start, 1.5) * std::sqrt(om);
    const double h = (std::log(a) - x) / n;
    auto slope = [&](double lna, double dd, double gg) {
        const double s = std::exp(lna), e = expansion_e(s, om, ol, de);
        return std::pair<double, double>(gg / (s * s * e), 1.5 * om * dd / (s * e));
    };
    for (int i = 0; i < n; ++i, x += h) {
        const auto k1 = slope(x, d, g);
        const auto k2 = slope(x + 0.5 * h, d + 0.5 * h * k1.first, g + 0.5 * h * k1.second);
        const auto k3 = slope(x + 0.5 * h, d + 0.5 * h * k2.first, g + 0.5 * h * k2.second);
        const auto k4 = slope(x + h, d + h * k3.first, g + h * k3.second);
        d += h / 6. * (k1.first + 2. * k2.first + 2. * k3.first + k4.first);
        g += h / 6. * (k1.second + 2. * k2.second + 2. * k3.second + k4.second);
    }
    return {d, g};
}

bool use_integral(double ol, const DarkEnergy& de) { return ol > 0. && de.lambda(); }

}  // namespace

double dark_energy_density(double a, const DarkEnergy& de) {
    if (de.lambda()) return 1.;
    return std::pow(a, -3. * (1. + de.w0 + de.wa)) * std::exp(-3. * de.wa * (1. - a));
}

double expansion_e(double a, double om, double ol, const DarkEnergy& de) {
    if (de.lambda()) return std::sqrt(om / (a * a * a) + ol);
    return std::sqrt(om / (a * a * a) + ol * dark_energy_density(a, de));
}

double growth_d(double a, double om, double ol, const DarkEnergy& de) {
    if (!use_integral(ol, de)) return growth_ode(a, om, ol, de).first;
    return 2.5 * om * expansion_e(a, om, ol) * growth_integral(a, om, ol);
}

double growth_gp(double a, double om, double ol, const DarkEnergy& de) {
    if (!use_integral(ol, de)) return growth_ode(a, om, ol, de).second;
    const double e = expansion_e(a, om, ol), ae = a * e;
    const double de_da = -1.5 * om / (a * a * a * a) / e;
    const double dd = 2.5 * om * (de_da * growth_integral(a, om, ol) + e / (ae * ae * ae));
    return a * a * a * e * dd;
}

double lambda_a_of_growth(double d, double om) {
    double lo = 1e-4, hi = 1e3;
    if (d <= growth_d(lo, om, 1. - om)) return d;   // matter domination: D = a
    if (d >= growth_d(hi, om, 1. - om)) return 0.;
    for (int i = 0; i < 60 && hi / lo > 1. + 1e-10; ++i) {
        const double mid = std::sqrt(lo * hi);
        (growth_d(mid, om, 1. - om) < d ? lo : hi) = mid;
    }
    return std::sqrt(lo * hi);
}

}  // namespace lamina
