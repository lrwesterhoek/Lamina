// The splashback measures lamina phase-halos uses: the logarithmic slope of a radial profile by a Savitzky-Golay
// filter and its steepest point (More, Diemer & Kravtsov 2015: 4th order over 15 log bins of the median profile), the
// accretion rate over one crossing time (Diemer 2017's Gamma_dyn) with the cosmic time it needs, the peak height of
// M200m, and the splashback radius the fits of More et al. (2015, eq. 5) and Diemer (2020, the SPARTA model as
// Colossus 1.4 evaluates it) give.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "../grids/theory.h"

namespace lamina {

// d y / d x at every point of y (uniform spacing dx) by a least-squares polynomial of 'order' over 'window' points
// centred there (scipy.signal.savgol_coeffs(window, order, deriv=1, delta=dx, use="dot")); NaN where the window
// leaves the array or holds a NaN. window odd, order < window.
std::vector<double> savgol_derivative(const std::vector<double>& y, double dx, int window, int order);

// The steepest point of a slope profile s(ln x) on a uniform ln x grid: the deepest local minimum (a slope at most its
// two finite neighbours') among the points with x >= x_min, refined by the parabola through it and them. NaN (both)
// when there is none, or when the outermost finite slope is steeper still (the steepest point lies beyond the range;
// a slope still falling at the range's edge, say).
struct Steepest {
    double x, slope;
};
Steepest steepest_point(const std::vector<double>& lnx, const std::vector<double>& slope, double x_min);

// Cosmic time at scale factor a (Gyr) for a flat universe of matter and Lambda.
double cosmic_time_gyr(double a, const theory::Cosmo& c);
// The crossing time of a halo of 200 times the mean matter density at redshift z, 2 R200m / V200m = 2^1.5 / (H(z)
// sqrt(200 Omega_m(z))) (Gyr): Diemer 2017's dynamical time.
double crossing_time_gyr(double z, const theory::Cosmo& c);
// ln a0 - ln a at the time one crossing time before redshift z0: the interval Gamma_dyn spans.
double dlna_crossing(double z0, const theory::Cosmo& c);

// The peak height nu = delta_c / sigma(R_L, z) of each M200m (Msun, h-free), R_L = (3 M / (4 pi rho_m0))^(1/3) and
// delta_c = 1.68647 (Colossus' collapse overdensity); NaN for a mass that is not positive.
std::vector<double> peak_heights(const std::vector<double>& m200m_msun, double z, const theory::Cosmo& c);

// More et al. 2015 eq. 5 (median) and the text's mean fit: R_sp / R200m against Gamma.
double more15_rsp_r200m(double gamma, double omega_m_z, bool mean = false);
// Diemer 2020's fit for R_sp / R200m against Gamma_dyn and nu200m: 'definition' "mean" (of the particles' apocentres)
// or "pNN" (their NN-th percentile, e.g. p75).
double diemer20_rsp_r200m(double gamma, double nu200m, double omega_m_z, const std::string& definition);

// The Diemer & Kravtsov (2014, arXiv 1401.1216, eqs. 3-4) density profile in units of the mean matter density, against
// x = r / R200: an Einasto inner profile cut by a transition term, plus the outer term about the mean,
//   rho_s exp(-(2/alpha) ((x/x_s)^alpha - 1)) [1 + (x/x_t)^beta]^(-gamma/beta) + 1 + T (x),
//   T = b_e (x/5)^(-s_e) capped smoothly at 1000 (1/T' = 1/T + 1/1000, as Colossus' outer power-law term).
// The order of 'v': rho_s, x_s, x_t, alpha, beta, gamma, b_e, s_e.
struct DK14 {
    std::array<double, 8> v;
};
double dk14_rho(double x, const DK14& p);
double dk14_slope(double x, const DK14& p);          // d ln rho / d ln x, analytic
// alpha of the Einasto part from the peak height, Gao et al. 2008 as Diemer & Kravtsov's eq. 5: 0.155 + 0.0095 nu^2.
double dk14_alpha(double nu);

// A weighted least-squares fit of ln rho (Levenberg-Marquardt in ln of every parameter but s_e, within wide bounds) to
// the finite points of 'lnrho' at 'lnx' with errors 'sigma' (in ln rho). The parameters with 'fixed' keep their values
// in 'start'; every start of 'x_t_starts' (x_t, and the rest from 'start') is tried and the best kept (none: 'start'
// alone). chi2 is the reduced chi-square; ok is false with fewer points than free parameters + 3. pinned: rho_s, x_s or
// x_t (free) ended at a bound (rho_s 0.01-1e8, x_s 0.01-2, x_t 0.3-5): the halo part of the model fits nothing (the
// outer term alone took the profile), so its steepest point is no splashback radius.
struct DK14Fit {
    DK14 p{};
    double chi2 = 0;
    int n = 0, n_free = 0;
    bool ok = false, pinned = false;
};
DK14Fit dk14_fit(const std::vector<double>& lnx, const std::vector<double>& lnrho, const std::vector<double>& sigma,
                 const DK14& start, const std::array<bool, 8>& fixed, const std::vector<double>& x_t_starts);
// The model's steepest slope between x_lo and x_hi, beyond x_min: the minimum of dk14_slope on kDK14Grid points
// uniform in ln x from max(x_lo, x_min) to x_hi, refined by the parabola through it and its neighbours; NaN (both)
// when the minimum is the first or last point (the steepening lies outside), and NaN when the truncation term adds
// less than kDK14TruncSlope to the slope there (gamma (x/x_t)^beta / (1 + (x/x_t)^beta)): then the minimum is where the
// inner profile meets the outer term, not a splashback steepening (TNG's slowest-accreting stacks: 0.01, against 1 to 3
// in every other stack).
constexpr int kDK14Grid = 4000;
constexpr double kDK14TruncSlope = 0.25;
Steepest dk14_steepest(const DK14& p, double x_lo, double x_hi, double x_min);

}  // namespace lamina
