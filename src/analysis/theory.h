// Linear-theory expectations for the void statistics, as dtfelib.theory and dtfelib.spectra compute them: the growth
// factor, the Eisenstein & Hu (1998) no-wiggle spectrum normalised to sigma_8, sigma(R) in top-hat spheres, the void
// size function (Sheth & van de Weygaert 2004; the volume-conserving 'vdn' count of Jennings, Li & Hu 2013 is the
// default) and the shapes of the minima of a Gaussian random field (Bardeen, Bond, Kaiser & Szalay 1986). h-free
// units (Mpc, Mpc^-3). The same grids and sums as numpy; libm's pow, exp and erf where numpy may use other ones, so
// the numbers agree to about 1e-13.
#pragma once
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "constants.h"
#include "expansion.h"

namespace lamina {
class TableWriter;
class TableReader;
}

namespace lamina::theory {

// IllustrisTNG (Planck 2015).
struct Cosmo {
    double h = kTngH, omega_m = kTngOmegaM, omega_l = kTngOmegaL, omega_b = kTngOmegaB, sigma8 = kTngSigma8, n_s = kTngNs;
    DarkEnergy de;              // a twin's other dark energy (lamina twin --w0, --wa): omega_l is then its density
    bool curvature = true;      // the rest 1 - Omega_m - Omega_Lambda is curvature; false: nothing (--no-dark-energy)
    double omega_k() const { return curvature ? 1.0 - omega_m - omega_l : 0.0; }
    bool lambda() const { return de.lambda() && curvature; }   // matter, a cosmological constant and curvature
};

// A run's cosmology as its zoom.json or twin.json has it ('path': a file or folder of the run), and which of the two
struct RunCosmology {
    Cosmo c;
    std::string marker;
};
std::optional<RunCosmology> run_cosmology(const std::string& path);

// A snapshot's cosmology and where Omega_m, Omega_Lambda and h came from: "header" (the snapshot itself, wherever its code
// keeps them: h5util.h), "twin.json" or "zoom.json" (its run's), "planck2015", or "header+" one of these
struct FoundCosmo {
    Cosmo c;
    std::string source;
    bool no_omega = false, no_h = false;      // neither the snapshot nor its run gives Omega_m, h: Planck 2015's
    std::string missing() const { return !no_omega ? no_h ? "HubbleParam" : "" : no_h ? "cosmology" : "Omega0"; }
};
// The one rule for every reader: 'value' gives the snapshot's values by Gadget's names (h5::snapshot_value, or what Explore
// remembers of them; {}: no snapshot). Each of Omega0, OmegaLambda and HubbleParam that is missing or out of range is the
// run's, else Planck 2015's (an OmegaLambda missing beside a good Omega0, without a run: 1 - Omega0, flat). The dark
// energy's equation of state, OmegaCurvature = 0 (none for a universe without dark energy), OmegaBaryon (0 in a dark matter
// run means nothing), Sigma8 and SpectralIndex (a Quijote box's: lamina quijote) are the snapshot's too where it has them.
FoundCosmo find_cosmology(const std::function<std::optional<double>(const char*)>& value, const std::optional<RunCosmology>& run);

// The cosmology of the snapshot at 'path' (a snapshot folder, a grid root '<folder>/<prefix>', or a snapshot file): of the
// merged combined_*.hdf5 in the folder, else of the snapshot the grids were made from ('<root>.gui.json'), with a line on
// the terminal where Planck 2015's had to be taken. 'source': FoundCosmo's.
Cosmo snapshot_cosmology(const std::string& path, std::string* source = nullptr);
// That of a lattice twin's snapshot, which has to be known: what the file lacks is its initial conditions' ('ics', there or
// not), then its twin.json's or zoom.json's. Throws std::runtime_error where none of them has Omega_m or h.
Cosmo twin_cosmology(const std::string& file, const std::string& ics);
// A table's attributes that record the cosmology (omega_m, omega_lambda, hubble_h, omega_b, sigma8, n_s and
// 'cosmology', the source), and the cosmology read back from them (Planck 2015's for each one missing: a table written
// before they were recorded).
void write_cosmology(TableWriter& t, const Cosmo& c, const std::string& source);
Cosmo read_cosmology(const TableReader& t, std::string* source = nullptr);
// E(z)^2 = H(z)^2 / H0^2, Omega_m(z) and Omega_Lambda(z) (radiation left out; curvature Cosmo::omega_k).
double e2_of_z(double z, const Cosmo& c);
double omega_m_of_z(double z, const Cosmo& c);
double omega_l_of_z(double z, const Cosmo& c);
// H(a) in km/s/Mpc and the age of the universe at a in Gyr (int_0^a da' / (a' H), Simpson on 4000 intervals in
// a' = a s^2, where the integrand is smooth; radiation left out).
double hubble_of_a(double a, const Cosmo& c);
double age_gyr(double a, const Cosmo& c);

constexpr double kDeltaVLinear = -2.71;      // SvdW's linear shell-crossing threshold
constexpr double kDeltaVNonlinear = -0.8;    // the nonlinear contrast of a void at shell crossing

// np.geomspace(lo, hi, num): 10 ** np.linspace(log10 lo, log10 hi), the end points exactly lo and hi.
std::vector<double> geomspace(double lo, double hi, int num);

// spectra.growth_factor: D(z) with D(0) = 1.
double growth(double z, const Cosmo& c = {});
// f(z) = dlnD / dlna of that growth.
double growth_rate(double z, const Cosmo& c = {});
// spectra.transfer_eh98: T(k), k in 1/Mpc.
double transfer(double k_mpc, const Cosmo& c = {});
// spectra.linear_pk: the linear-theory P(k, z) [Mpc^3] at each k [1/Mpc], A k^n_s T(k)^2 D(z)^2 with A from sigma_8.
std::vector<double> linear_pk(const std::vector<double>& k_mpc, double z, const Cosmo& c = {});
// the spherical top-hat's window W(x) = 3 (sin x - x cos x) / x^3 (1 at x <= 1e-6)
double tophat_w(double x);
// sigma(R, z) of the linear density in top-hat spheres of radius R [Mpc] (theory.sigma_tophat).
std::vector<double> sigma_tophat(const std::vector<double>& r_mpc, double z, const Cosmo& c = {});

// Halofit (Takahashi et al. 2012; its w = -1 form, also for a twin's other dark energy): the nonlinear P(k, z) [Mpc^3] at each k [1/Mpc], from the linear spectrum
// linear_pk gives (EH98 without wiggles, sigma_8). The linear spectrum's Gaussian-filtered variance sets the nonlinear
// scale k_sigma (sigma(1 / k_sigma) = 1), the effective index n_eff and the curvature C (integrals in ln k over the
// z = 0 table sigma_tophat uses, trapezoids; k_sigma by bisection in ln R). Omega_m(z) and Omega_Lambda(z) enter the
// fit's f1, f2, f3 as in CAMB's halofit (their flat and open forms, weighted by Omega_Lambda / (1 - Omega_m)). Where
// sigma < 1 down to R = 0.01 Mpc the field is linear at every scale the fit knows: the linear P (linear = true).
struct HalofitScale {
    double k_sigma = 0, n_eff = 0, curvature = 0, omega_m_z = 0, omega_l_z = 0;
    bool linear = false;
};
HalofitScale halofit_scale(double z, const Cosmo& c = {});
std::vector<double> halofit_pk(const std::vector<double>& k_mpc, double z, const Cosmo& c = {});

// The two-barrier first-crossing distribution in ln(1/sigma) (theory.svdw_multiplicity).
std::vector<double> svdw_multiplicity(const std::vector<double>& sigma, double delta_v = kDeltaVLinear,
                                      double delta_c = kDeltaC);
// dn/dlnR [Mpc^-3] of voids of nonlinear radius R at z: model "vdn" or "svdw" (theory.void_size_function).
std::vector<double> void_size_function(const std::vector<double>& r_mpc, double z, const std::string& model = "vdn",
                                       const Cosmo& c = {});
// dn/dlnR averaged in ln R over each bin (n points a bin; theory.void_dn_dlnr_binned).
std::vector<double> void_dn_dlnr_binned(const std::vector<double>& edges_mpc, double z, const std::string& model = "vdn",
                                        int n = 21, const Cosmo& c = {});
// The number density of voids with lo <= R < hi: dn/dlnR integrated in ln R (theory.void_number_between).
double void_number_between(double lo_mpc, double hi_mpc, double z, const std::string& model = "vdn", int n = 81,
                           const Cosmo& c = {});
// n(>R) [Mpc^-3] at each radius (theory.void_cumulative, out to 100 x the largest).
std::vector<double> void_cumulative(const std::vector<double>& r_mpc, double z, const std::string& model = "vdn",
                                    const Cosmo& c = {});

// The 16/50/84% (or 'pct') of the BBKS ellipticity e and prolateness p of ALL the minima of a Gaussian random field
// (theory.minima_shape_percentiles(None)): the same for every spectrum.
struct ShapePercentiles {
    std::vector<double> e, p;
    double e_mean = 0, p_mean = 0;
};
ShapePercentiles minima_shape_percentiles(const std::vector<double>& pct = {16, 50, 84});
// The same conditioned on the minima's heights nu (= -delta_min / sigma_0 each, the sample's own mixture) with the
// spectrum's gamma (theory.minima_shape_percentiles(nu, gamma)); nu null: all minima.
ShapePercentiles minima_shape_percentiles(const std::vector<double>& pct, const std::vector<double>* nu, double gamma);
// theory.peak_curvature_pdf on the curvature grid (400 points from 0.02 to 8), normalised; nu null: all peaks.
std::vector<double> peak_curvature_pdf(const std::vector<double>* nu, double gamma);
// theory.minima_shape_pdf: the densities of e and of p of the minima (integral 1 on their grids, 241 and 482 points).
struct ShapePdf {
    std::vector<double> e, pdf_e, p, pdf_p;
};
ShapePdf minima_shape_pdf(const std::vector<double>* nu = nullptr, double gamma = 0.5);
// theory.minima_shape_joint_pdf: the joint density of (e, p) on n x 2n cell centres, pdf[i * 2n + j] at (e[i], p[j]),
// zero outside BBKS's domain (integral 1).
struct ShapeJointPdf {
    std::vector<double> e, p, pdf;
};
ShapeJointPdf minima_shape_joint_pdf(const std::vector<double>* nu = nullptr, double gamma = 0.5, int n = 121);
// theory.spectral_moments: (sigma_0, sigma_1, sigma_2) of the linear field smoothed with a Gaussian of sigma_g [Mpc].
std::array<double, 3> spectral_moments(double sigma_g_mpc, double z = 0.0, const Cosmo& c = {});
// theory.bbks_gamma: (gamma, R_*) of the Gaussian-smoothed linear spectrum.
std::array<double, 2> bbks_gamma(double sigma_g_mpc, const Cosmo& c = {});

}  // namespace lamina::theory
