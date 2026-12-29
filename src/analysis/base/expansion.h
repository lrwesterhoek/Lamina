// The background of lamina dmo's particle-mesh runs (dmo_pm.h): the expansion rate E(a) = H(a) / H0 of a universe with
// matter and dark energy, and the linear growth of its matter density. Dark energy is the cosmological constant unless
// told otherwise: its equation of state is w(a) = w0 + wa (1 - a) (Chevallier & Polarski 2001, Linder 2003), smooth
// (no clustering of its own). omega_l = 0 leaves it out, with no curvature in its place: E^2 = omega_m / a^3, an
// Einstein-de Sitter universe with the same matter, whose H at a = 1 is sqrt(omega_m) H0.
#pragma once

namespace lamina {

struct DarkEnergy {
    double w0 = -1., wa = 0.;
    bool lambda() const { return w0 == -1. && wa == 0.; }
};

// rho_DE(a) / rho_DE(1)
double dark_energy_density(double a, const DarkEnergy& de);
double expansion_e(double a, double om, double ol, const DarkEnergy& de = {});
// the linear growth factor D(a) (D -> a early), and g_p = a^3 E dD/da, the momentum of the Zel'dovich motion per D
double growth_d(double a, double om, double ol, const DarkEnergy& de = {});
double growth_gp(double a, double om, double ol, const DarkEnergy& de = {});
// the scale factor at which matter + Lambda (om, 1 - om) has grown to D = 'd'; 0 when it never does (D stays below
// its limit as Lambda takes over)
double lambda_a_of_growth(double d, double om);

}  // namespace lamina
