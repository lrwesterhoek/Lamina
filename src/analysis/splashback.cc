#include "splashback.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lamina {

namespace {

const double kNan = std::nan("");

// the coefficients of the derivative at the window's centre: row 1 of (A^T A)^-1 A^T, A_ki = (k - m)^i
std::vector<double> savgol_coeffs(int window, int order) {
    const int m = window / 2, p = order + 1;
    std::vector<double> ata(size_t(p * p), 0.0);
    for (int i = 0; i < p; i++)
        for (int j = 0; j < p; j++)
            for (int k = -m; k <= m; k++) ata[size_t(i * p + j)] += std::pow(double(k), i + j);
    // invert by Gauss-Jordan with partial pivoting
    std::vector<double> inv(size_t(p * p), 0.0);
    for (int i = 0; i < p; i++) inv[size_t(i * p + i)] = 1.0;
    for (int c = 0; c < p; c++) {
        int piv = c;
        for (int r = c + 1; r < p; r++)
            if (std::fabs(ata[size_t(r * p + c)]) > std::fabs(ata[size_t(piv * p + c)])) piv = r;
        for (int j = 0; j < p; j++) {
            std::swap(ata[size_t(c * p + j)], ata[size_t(piv * p + j)]);
            std::swap(inv[size_t(c * p + j)], inv[size_t(piv * p + j)]);
        }
        const double d = ata[size_t(c * p + c)];
        for (int j = 0; j < p; j++) {
            ata[size_t(c * p + j)] /= d;
            inv[size_t(c * p + j)] /= d;
        }
        for (int r = 0; r < p; r++) {
            if (r == c) continue;
            const double f = ata[size_t(r * p + c)];
            for (int j = 0; j < p; j++) {
                ata[size_t(r * p + j)] -= f * ata[size_t(c * p + j)];
                inv[size_t(r * p + j)] -= f * inv[size_t(c * p + j)];
            }
        }
    }
    std::vector<double> w(static_cast<size_t>(window), 0.0);
    for (int k = -m; k <= m; k++)
        for (int j = 0; j < p; j++) w[size_t(k + m)] += inv[size_t(1 * p + j)] * std::pow(double(k), j);
    return w;
}

}  // namespace

std::vector<double> savgol_derivative(const std::vector<double>& y, double dx, int window, int order) {
    if (window < 3 || window % 2 == 0 || order < 1 || order >= window)
        throw std::invalid_argument("the Savitzky-Golay window must be odd and at least 3, the order from 1 to window - 1");
    const std::vector<double> w = savgol_coeffs(window, order);
    const int m = window / 2;
    const int n = int(y.size());
    std::vector<double> out(y.size(), kNan);
    for (int i = m; i + m < n; i++) {
        double s = 0;
        bool ok = true;
        for (int k = -m; k <= m && ok; k++) {
            const double v = y[size_t(i + k)];
            ok = std::isfinite(v);
            s += w[size_t(k + m)] * v;
        }
        if (ok) out[size_t(i)] = s / dx;
    }
    return out;
}

Steepest steepest_point(const std::vector<double>& lnx, const std::vector<double>& slope, double x_min) {
    Steepest best{kNan, kNan};
    const size_t n = std::min(lnx.size(), slope.size());
    const double ln_min = std::log(x_min);
    // the deepest local minimum beyond x_min (a point at the range's edge is none: its own neighbour is missing)
    size_t at = n;
    for (size_t j = 1; j + 1 < n; j++) {
        if (!(lnx[j] >= ln_min) || !std::isfinite(slope[j]) || !std::isfinite(slope[j - 1]) || !std::isfinite(slope[j + 1]))
            continue;
        if (!(slope[j] <= slope[j - 1] && slope[j] <= slope[j + 1])) continue;
        if (at == n || slope[j] < slope[at]) at = j;
    }
    if (at == n) return best;
    // a profile still steeper at the outer end of its finite range has its steepest point beyond the range
    for (size_t j = n; j-- > at + 1;)
        if (lnx[j] >= ln_min && std::isfinite(slope[j])) {
            if (slope[j] < slope[at]) return best;
            break;
        }
    const double a = slope[at - 1], b = slope[at], c = slope[at + 1];
    const double den = a - 2 * b + c;
    double d = den > 0 ? 0.5 * (a - c) / den : 0.0;
    d = std::fmax(-0.5, std::fmin(0.5, d));
    const double h = lnx[at + 1] - lnx[at];
    best.x = std::exp(lnx[at] + d * h);
    best.slope = b - 0.25 * (a - c) * d;
    return best;
}

double cosmic_time_gyr(double a, const theory::Cosmo& c) {
    // t = (1 / H0) int_0^a da' / (a' E(a')) = (1 / H0) int ln a' from -inf: Simpson on ln a from a = 1e-8
    if (!(a > 0)) return 0.0;
    const double hubble_time = 977.792221 / (100.0 * c.h);   // Gyr
    const int n = 4000;
    const double lo = std::log(1e-8), hi = std::log(a), h = (hi - lo) / n;
    auto f = [&](double lna) {
        const double z = std::exp(-lna) - 1.0;
        return 1.0 / std::sqrt(theory::e2_of_z(z, c));
    };
    double s = f(lo) + f(hi);
    for (int i = 1; i < n; i++) s += (i % 2 ? 4.0 : 2.0) * f(lo + i * h);
    // the time before a = 1e-8 (matter only there): (2/3) a^(3/2) / sqrt(Omega_m)
    const double early = 2.0 / 3.0 * std::pow(1e-8, 1.5) / std::sqrt(c.omega_m);
    return hubble_time * (s * h / 3.0 + early);
}

double crossing_time_gyr(double z, const theory::Cosmo& c) {
    const double hubble_time = 977.792221 / (100.0 * c.h * std::sqrt(theory::e2_of_z(z, c)));
    return std::pow(2.0, 1.5) * hubble_time / std::sqrt(200.0 * theory::omega_m_of_z(z, c));
}

double dlna_crossing(double z0, const theory::Cosmo& c) {
    const double a0 = 1.0 / (1.0 + z0);
    const double t_target = cosmic_time_gyr(a0, c) - crossing_time_gyr(z0, c);
    if (!(t_target > 0)) return kNan;
    double lo = std::log(1e-8), hi = std::log(a0);
    for (int it = 0; it < 200 && hi - lo > 1e-12; it++) {
        const double mid = 0.5 * (lo + hi);
        if (cosmic_time_gyr(std::exp(mid), c) < t_target) lo = mid;
        else hi = mid;
    }
    return std::log(a0) - 0.5 * (lo + hi);
}

std::vector<double> peak_heights(const std::vector<double>& m200m_msun, double z, const theory::Cosmo& c) {
    constexpr double kDeltaCollapse = 1.68647;
    const double rho_m0 = c.omega_m * 2.77536627e11 * c.h * c.h;   // Msun / Mpc^3
    std::vector<double> r(m200m_msun.size(), 1.0);
    std::vector<size_t> ok;
    for (size_t i = 0; i < r.size(); i++)
        if (m200m_msun[i] > 0) {
            r[i] = std::cbrt(3.0 * m200m_msun[i] / (4.0 * M_PI * rho_m0));
            ok.push_back(i);
        }
    std::vector<double> rr;
    for (size_t i : ok) rr.push_back(r[i]);
    const std::vector<double> sig = rr.empty() ? std::vector<double>{} : theory::sigma_tophat(rr, z, c);
    std::vector<double> nu(m200m_msun.size(), kNan);
    for (size_t k = 0; k < ok.size(); k++) nu[ok[k]] = kDeltaCollapse / sig[k];
    return nu;
}

double more15_rsp_r200m(double gamma, double omega_m_z, bool mean) {
    return mean ? 0.58 * (1 + 0.63 * omega_m_z) * (1 + 1.08 * std::exp(-gamma / 2.26))
                : 0.54 * (1 + 0.53 * omega_m_z) * (1 + 1.36 * std::exp(-gamma / 3.04));
}

double diemer20_rsp_r200m(double gamma, double nu, double om, const std::string& definition) {
    // Colossus 1.4 halo/splashback.py: mdp['diemer20']['RspR200m'] and modelDiemerRspMsp
    struct P {
        double a0, b0, b_om, b_nu, c0, c_om, c_nu, c_om2, c_nu2, a0_p, b0_p, b_om_p, b_om_p2, b_nu_p, c_om_p, c_om_p2,
            c_om2_p, c_om2_p2, c_nu_p, c_nu2_p;
    };
    static const P mean{0.659745, 0.556171, 0.114053, 0.069775, -0.850819, 18.446356, -0.333245, -10.059591, 0.047432,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static const P perc{0.307107, 0.250844, 0.152731, 0.195627, -1.221448, 17.537448, 0.0, -10.315817, -0.018938,
                        0.642779, 0.507395, 0.0, 0.0, -0.212788, 0.002358, 9.711469, -0.000550, 10.762591, -0.473487,
                        0.094019};
    double p = -1.0;
    const P* q = &mean;
    if (definition != "mean") {
        if (definition.size() != 3 || definition[0] != 'p')
            throw std::invalid_argument("the Diemer 2020 definition is mean or pNN, got '" + definition + "'");
        p = std::stod(definition.substr(1)) / 100.0;
        q = &perc;
    }
    const double A = q->a0 + p * q->a0_p;
    const double B0 = q->b0 + p * q->b0_p, B_om = q->b_om + q->b_om_p * std::exp(p * q->b_om_p2), B_nu = q->b_nu + p * q->b_nu_p;
    const double C_om = q->c_om + q->c_om_p * std::exp(p * q->c_om_p2), C_om2 = q->c_om2 + q->c_om2_p * std::exp(p * q->c_om2_p2);
    const double C_nu = q->c_nu + p * q->c_nu_p, C_nu2 = q->c_nu2 + p * q->c_nu2_p;
    const double B = (B0 + B_om * om) * (1.0 + B_nu * nu);
    double C = (q->c0 + C_om * om + C_om2 * om * om) * (1.0 + C_nu * nu + C_nu2 * nu * nu);
    if (C < 1e-4) C = 1e-4;
    return A + B * std::exp(-gamma / C);
}


// ------------------------------------------------------------------------------------------------ Diemer & Kravtsov
namespace {
constexpr double kOuterCap = 1000.0;
// The fit's parameters: ln of each but s_e (index 7), with bounds there.
constexpr std::array<double, 8> kLo{-4.6, -4.6, -1.2, -3.5, 0.0, -0.7, -6.9, 0.1};
constexpr std::array<double, 8> kHi{18.4, 0.7, 1.61, -0.5, 3.0, 3.4, 4.6, 6.0};
std::array<double, 8> to_t(const DK14& p) {
    std::array<double, 8> t;
    for (int i = 0; i < 8; i++) t[size_t(i)] = i == 7 ? p.v[7] : std::log(p.v[size_t(i)]);
    return t;
}
DK14 from_t(const std::array<double, 8>& t) {
    DK14 p;
    for (int i = 0; i < 8; i++) p.v[size_t(i)] = i == 7 ? t[7] : std::exp(t[size_t(i)]);
    return p;
}
double clampi(double v, int i) { return std::min(kHi[size_t(i)], std::max(kLo[size_t(i)], v)); }
// Solves the n x n system a x = b (a overwritten) by Gaussian elimination with partial pivoting; false when singular.
bool solve(std::vector<double>& a, std::vector<double>& b, int n) {
    for (int c = 0; c < n; c++) {
        int piv = c;
        for (int r = c + 1; r < n; r++)
            if (std::fabs(a[size_t(r * n + c)]) > std::fabs(a[size_t(piv * n + c)])) piv = r;
        if (!(std::fabs(a[size_t(piv * n + c)]) > 1e-300)) return false;
        if (piv != c) {
            for (int k = 0; k < n; k++) std::swap(a[size_t(c * n + k)], a[size_t(piv * n + k)]);
            std::swap(b[size_t(c)], b[size_t(piv)]);
        }
        for (int r = c + 1; r < n; r++) {
            const double f = a[size_t(r * n + c)] / a[size_t(c * n + c)];
            for (int k = c; k < n; k++) a[size_t(r * n + k)] -= f * a[size_t(c * n + k)];
            b[size_t(r)] -= f * b[size_t(c)];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double s = b[size_t(r)];
        for (int k = r + 1; k < n; k++) s -= a[size_t(r * n + k)] * b[size_t(k)];
        b[size_t(r)] = s / a[size_t(r * n + r)];
    }
    return true;
}
}  // namespace

// the three factors with a power of the radius, and the profile from them
static double dk14_inner(double x, const DK14& p) { return std::exp(-2.0 / p.v[3] * (std::pow(x / p.v[1], p.v[3]) - 1.0)); }
static double dk14_trans(double x, const DK14& p) { return std::pow(1.0 + std::pow(x / p.v[2], p.v[4]), -p.v[5] / p.v[4]); }
static double dk14_outer(double x, const DK14& p) { return std::pow(x / 5.0, -p.v[7]); }
static double dk14_rho_of(const DK14& p, double e, double trans, double o) {
    const double inner = p.v[0] * e, T = p.v[6] * o;
    return inner * trans + 1.0 + 1.0 / (1.0 / T + 1.0 / kOuterCap);
}
double dk14_rho(double x, const DK14& p) { return dk14_rho_of(p, dk14_inner(x, p), dk14_trans(x, p), dk14_outer(x, p)); }

double dk14_slope(double x, const DK14& p) {
    const auto& v = p.v;
    const double inner = v[0] * std::exp(-2.0 / v[3] * (std::pow(x / v[1], v[3]) - 1.0));
    const double u = std::pow(x / v[2], v[4]);
    const double trans = std::pow(1.0 + u, -v[5] / v[4]);
    const double T = v[6] * std::pow(x / 5.0, -v[7]);
    const double C = 1.0 / (1.0 / T + 1.0 / kOuterCap);
    const double rho = inner * trans + 1.0 + C;
    const double d_inner = inner * trans * (-2.0 * std::pow(x / v[1], v[3]) - v[5] * u / (1.0 + u));
    const double d_outer = -v[7] * C * C / T;            // dC / d ln x, T falling as x^-s_e
    return (d_inner + d_outer) / rho;
}

double dk14_alpha(double nu) { return 0.155 + 0.0095 * nu * nu; }

DK14Fit dk14_fit(const std::vector<double>& lnx, const std::vector<double>& lnrho, const std::vector<double>& sigma,
                 const DK14& start, const std::array<bool, 8>& fixed, const std::vector<double>& x_t_starts) {
    DK14Fit best;
    std::vector<double> X, Y, W;
    for (size_t j = 0; j < std::min({lnx.size(), lnrho.size(), sigma.size()}); j++)
        if (std::isfinite(lnrho[j]) && std::isfinite(sigma[j]) && sigma[j] > 0) {
            X.push_back(std::exp(lnx[j]));
            Y.push_back(lnrho[j]);
            W.push_back(1.0 / sigma[j]);
        }
    std::vector<int> fr;
    for (int i = 0; i < 8; i++)
        if (!fixed[size_t(i)]) fr.push_back(i);
    const int m = int(X.size()), nf = int(fr.size());
    best.n = m;
    best.n_free = nf;
    best.p = start;
    best.chi2 = std::numeric_limits<double>::quiet_NaN();
    if (m < nf + 3 || nf == 0) return best;
    auto make = [&](const std::array<double, 8>& t) {      // the fixed parameters exactly as given
        DK14 p = from_t(t);
        for (int i = 0; i < 8; i++)
            if (fixed[size_t(i)]) p.v[size_t(i)] = start.v[size_t(i)];
        return p;
    };
    // the residuals at t, and the three factors at each radius; 'known' has them for a point that differs from t in
    // parameter 'moved' alone, so that only the factor it enters is worked out again
    struct Factors {
        std::vector<double> inner, trans, outer;
    };
    const size_t radii = size_t(m);
    auto sized = [&] { return Factors{std::vector<double>(radii), std::vector<double>(radii), std::vector<double>(radii)}; };
    auto residuals = [&](const std::array<double, 8>& t, std::vector<double>& r, Factors& f, const Factors* known, int moved) {
        const DK14 p = make(t);
        double c = 0;
        for (int j = 0; j < m; j++) {
            const size_t i = size_t(j);
            f.inner[i] = !known || moved == 1 || moved == 3 ? dk14_inner(X[i], p) : known->inner[i];
            f.trans[i] = !known || moved == 2 || moved == 4 || moved == 5 ? dk14_trans(X[i], p) : known->trans[i];
            f.outer[i] = !known || moved == 7 ? dk14_outer(X[i], p) : known->outer[i];
            const double v = (std::log(dk14_rho_of(p, f.inner[i], f.trans[i], f.outer[i])) - Y[i]) * W[i];
            r[size_t(j)] = v;
            c += v * v;
        }
        return std::isfinite(c) ? c : std::numeric_limits<double>::infinity();
    };
    std::vector<std::array<double, 8>> starts;
    {
        std::array<double, 8> t0 = to_t(start);
        for (int i = 0; i < 8; i++) t0[size_t(i)] = clampi(t0[size_t(i)], i);
        if (x_t_starts.empty()) starts.push_back(t0);
        for (double xt : x_t_starts) {
            std::array<double, 8> t = t0;
            if (!fixed[2]) t[2] = clampi(std::log(xt), 2);
            starts.push_back(t);
        }
    }
    double best_cost = std::numeric_limits<double>::infinity();
    const size_t um = static_cast<size_t>(m), un = static_cast<size_t>(nf);
    std::vector<double> r(um), rp(um), rm(um), J(um * un), A(un * un), g(un);
    Factors here = sized(), there = sized();        // at t, at the point tried
    for (auto t : starts) {
        double cost = residuals(t, r, here, nullptr, -1), lambda = 1e-3;
        for (int it = 0; it < 300 && std::isfinite(cost); it++) {
            for (int a = 0; a < nf; a++) {            // the Jacobian by central differences
                const int i = fr[size_t(a)];
                const double h = 1e-6 * std::max(1.0, std::fabs(t[size_t(i)]));
                auto tp = t, tm = t;
                tp[size_t(i)] += h;
                tm[size_t(i)] -= h;
                residuals(tp, rp, there, &here, i);
                residuals(tm, rm, there, &here, i);
                for (int j = 0; j < m; j++) J[size_t(j * nf + a)] = (rp[size_t(j)] - rm[size_t(j)]) / (2 * h);
            }
            for (int a = 0; a < nf; a++) {
                double s = 0;
                for (int j = 0; j < m; j++) s += J[size_t(j * nf + a)] * r[size_t(j)];
                g[size_t(a)] = -s;
                for (int b = 0; b <= a; b++) {
                    double q = 0;
                    for (int j = 0; j < m; j++) q += J[size_t(j * nf + a)] * J[size_t(j * nf + b)];
                    A[size_t(a * nf + b)] = A[size_t(b * nf + a)] = q;
                }
            }
            bool stepped = false;
            for (int tries = 0; tries < 12 && !stepped; tries++) {
                std::vector<double> M(A), d(g);
                for (int a = 0; a < nf; a++) M[size_t(a * nf + a)] *= 1.0 + lambda;
                for (int a = 0; a < nf; a++) M[size_t(a * nf + a)] += 1e-12;
                if (!solve(M, d, nf)) {
                    lambda *= 10;
                    continue;
                }
                auto tn = t;
                for (int a = 0; a < nf; a++) {
                    const int i = fr[size_t(a)];
                    tn[size_t(i)] = clampi(t[size_t(i)] + d[size_t(a)], i);
                }
                const double cn = residuals(tn, rp, there, nullptr, -1);
                if (cn < cost) {
                    const double rel = (cost - cn) / std::max(cost, 1e-300);
                    t = tn;
                    cost = cn;
                    r = rp;
                    std::swap(here, there);
                    lambda = std::max(lambda / 3.0, 1e-9);
                    stepped = true;
                    if (rel < 1e-12) it = 1 << 20;   // converged
                } else {
                    lambda *= 4.0;
                }
            }
            if (!stepped) break;
        }
        if (cost < best_cost) {
            best_cost = cost;
            best.p = make(t);
        }
    }
    if (std::isfinite(best_cost)) {
        best.chi2 = best_cost / double(std::max(1, m - nf));
        best.ok = true;
        const std::array<double, 8> t = to_t(best.p);
        for (int i = 0; i < 3; i++)
            if (!fixed[size_t(i)] && (t[size_t(i)] <= kLo[size_t(i)] + 1e-6 || t[size_t(i)] >= kHi[size_t(i)] - 1e-6))
                best.pinned = true;
    }
    return best;
}

Steepest dk14_steepest(const DK14& p, double x_lo, double x_hi, double x_min) {
    Steepest out{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    const double a = std::log(std::max(x_lo, x_min)), b = std::log(x_hi);
    if (!(b > a)) return out;
    const int n = kDK14Grid;
    const double h = (b - a) / double(n - 1);
    int at = 0;
    double sm = std::numeric_limits<double>::infinity();
    std::vector<double> s(static_cast<size_t>(n));
    for (int k = 0; k < n; k++) {
        s[size_t(k)] = dk14_slope(std::exp(a + k * h), p);
        if (s[size_t(k)] < sm) {
            sm = s[size_t(k)];
            at = k;
        }
    }
    if (at == 0 || at == n - 1 || !std::isfinite(sm)) return out;
    const double sa = s[size_t(at - 1)], sb = s[size_t(at)], sc = s[size_t(at + 1)];
    const double den = sa - 2 * sb + sc;
    double d = den > 0 ? 0.5 * (sa - sc) / den : 0.0;
    d = std::fmax(-0.5, std::fmin(0.5, d));
    const double x = std::exp(a + (at + d) * h);
    const double u = std::pow(x / p.v[2], p.v[4]);
    if (!(p.v[5] * u / (1.0 + u) >= kDK14TruncSlope)) return out;   // not the truncation's steepening
    out.x = x;
    out.slope = sb - 0.25 * (sa - sc) * d;
    return out;
}

}  // namespace lamina
