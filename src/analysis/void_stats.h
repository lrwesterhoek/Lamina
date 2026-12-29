// What the void analysis measures around each void of a catalogue (R3): spherical shell profiles of the density, the
// radial velocity and the single-stream fraction, stacked in bins of the void radius with bootstrap bands, the
// Hamaus, Sutter & Wandelt (2014) fit of a stack, the linear-theory radial velocity, and the void-in-void /
// void-in-cloud environment. A port of dtfelib/profiles.py and dtfelib/classify.py, with numpy's arithmetic order
// (and numpy's random numbers for the bootstrap), so the numbers are the Python analysis's.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "grid.h"
#include "npstats.h"
#include "theory.h"
#include "voids.h"

namespace lamina {

// The grids a profile samples: density in rho/rho_bar, optional velocity (km/s) and single-stream fraction.
struct ProfileGrids {
    const Grid<float>* density = nullptr;
    const VecGrid* velocity = nullptr;
    const Grid<float>* single = nullptr;
};

// profiles.DEFAULT_BINS: r / R of the shells (np.round(np.linspace(0.1, 3.0, 30), 4)).
std::vector<double> default_shell_bins();

// profiles.default_edges_mpc: the radius bin edges (Mpc) for a stack, DEFAULT_EDGES_SIGMA x sigma closed at L / 6.
std::vector<double> default_edges_mpc(double sigma_mpc, double box_mpc, const std::string& radius);

// One row per profiled void (profiles.profile_grids): 'index' into the centres given; the shell means, (rows, bins)
// row-major ('v_r' / 'single' empty without their grid). Voids whose outer shell reaches past half the box are dropped.
struct Profiles {
    std::vector<double> bins;
    std::vector<int64_t> index;
    int64_t dropped = 0;
    int m = 0;
    std::vector<double> density, v_r, single;
    size_t rows() const { return index.size(); }
};
Profiles profile_grids(const ProfileGrids& g, const std::vector<std::array<double, 3>>& centres_frac,
                       const std::vector<double>& radius_cells, const std::vector<double>& bins, int m);

// Another grid around the voids that 'at' has, on the same points: the mean and the median of each shell, (rows, bins).
struct FieldProfile {
    std::string name;
    std::vector<double> mean, median;
    double box = NAN;                            // the grid's own mean
};
FieldProfile profile_field(const Grid<float>& g, const std::vector<std::array<double, 3>>& centres_frac,
                           const std::vector<double>& radius_cells, const Profiles& at);

// profiles.interior_single_fraction: per void the fraction of the cells within x R of its cell centre that are
// single-stream; (rows, xs) row-major, NaN without a finite positive radius. 'single' holds 1 / 0 per cell.
std::vector<double> interior_single_fraction(const Grid<float>& single, const std::vector<Cell>& coords,
                                             const std::vector<double>& radius_cells, const std::vector<double>& xs);

// The stack of the profiles in bins of their radius 'r' (profiles.stack): count per bin, and per field the mean and
// the 16/84% band of bootstrap means (numpy's default_rng(seed)); bins below min_count stay NaN. 'median': the median over
// the voids in place of the mean, and of each resample.
struct StackedField {
    std::vector<double> mean, lo, hi;            // (nbin, nb)
};
struct Stack {
    std::vector<double> edges, bins;
    std::vector<int64_t> count;
    int n_boot = 0, min_count = 0;
    bool has_density = false, has_v_r = false, has_single = false;
    StackedField density, v_r, single;
};
Stack stack_profiles(const Profiles& p, const std::vector<double>& r, const std::vector<double>& edges, int n_boot,
                     uint64_t seed, int min_count, bool median = false);

// profiles.stack_scatter: per bin the mean and std / sqrt(n) (ddof 1) of a field (rows, nb), NaN below
// max(min_count, 2) voids.
void stack_scatter(const std::vector<double>& field, size_t nb, const std::vector<double>& r,
                   const std::vector<double>& edges, int min_count, std::vector<double>& mean, std::vector<double>& err);

// profiles.fit_hsw: the HSW profile fitted to a stacked rho/rho_bar (mean, error per shell at x = bins).
struct HswFit {
    std::array<double, 4> params{NAN, NAN, NAN, NAN}, errors{NAN, NAN, NAN, NAN};   // delta_c, r_s, alpha, beta
    double chi2_dof = NAN;
    int n_shells = 0;
    bool ok = false, constrained = false;
    std::vector<std::string> at_bound;
    std::array<double, 2> edges{};
    int64_t count = 0;
    double mean_r_mpc = NAN;
};
extern const std::array<const char*, 4> kHswParams;
extern const std::array<double, 4> kHswLo, kHswHi;
double hsw_delta(double x, const std::array<double, 4>& p);
HswFit fit_hsw(const std::vector<double>& bins, const double* mean, const double* err, double x_lo = 0.0,
               double x_hi = INFINITY);
// profiles.fit_stack: fit_hsw per radius bin of the density profiles.
std::vector<HswFit> fit_stack(const Profiles& p, const std::vector<double>& r, const std::vector<double>& edges,
                              int min_count);

// a, H(z) km/s/Mpc, Omega_m(z) and f = dlnD / dlna (theory::growth_rate) of the cosmology 'c' (the snapshot's,
// theory::snapshot_cosmology; Planck 2015, TNG's, by default).
struct Cosmology {
    double a, h_z, omega_m_z, f_growth;
};
Cosmology cosmology_at(double z, const theory::Cosmo& c = {});

// Delta(< x) of one profile of rho/rho_bar at every shell (classify.enclosed_contrast; profiles.linear_v_r's integral).
std::vector<double> enclosed_contrast(const std::vector<double>& bins, const double* density);
// profiles.linear_v_r: linear-theory v_r (km/s, positive = outflow) at the shells of a stacked density profile.
std::vector<double> linear_v_r(const std::vector<double>& bins, const double* density_mean, double r_mpc, double z,
                               const theory::Cosmo& c = {});

// The void-in-void (R) / void-in-cloud (S) environment of each void (classify.measure_grid): every criterion that has
// its grid, and the type by 'criterion'. Per void: NaN where not measured.
struct Environment {
    std::vector<double> bins;                    // the raw density shells, in R_v
    std::vector<double> delta_enclosed, delta_smoothed_enclosed, v_shell_kms, v_shell_norm;
    std::vector<uint8_t> kept, vic, vic_velocity, vic_density_smoothed, vic_density_raw;
    std::vector<double> profile;                 // (n, bins) raw density shell means
    std::array<double, 2> shell{};
    std::vector<std::string> measured;
    std::string criterion;
    int64_t dropped = 0;
};
extern const std::array<const char*, 3> kEnvCriteria;
constexpr double kEnvFactor = 2.0;
Environment measure_environment(const Grid<float>& density, const std::vector<std::array<double, 3>>& centres_frac,
                                const std::vector<double>& r_v_mpc, double cell_mpc, double factor,
                                const VecGrid* velocity, const Grid<float>* density_smoothed, double redshift,
                                const std::string& criterion, const theory::Cosmo& cosmo = {});
// classify.vic_fraction: the fraction and the 16/84% of n_boot bootstrap fractions (numpy's default_rng(seed)).
std::array<double, 3> vic_fraction(const std::vector<uint8_t>& vic, int n_boot, uint64_t seed);

// The voids an analysis takes from a catalogue: the well-resolved ones (with 'deep' those below the deep-void threshold)
// that have a radius 'r' (Mpc, a value a row: r_v_mpc_of, r_eff_mpc_of; NaN: none), of them the distinct ones unless
// keep_overlaps (which are distinct is settled among all well-resolved voids with an R_eff: distinct_resolved).
struct VoidSample {
    std::vector<int64_t> rows;                   // of the catalogue, ascending
    std::vector<double> r;                       // their radii
    int64_t n_sample = 0, n_no_radius = 0, n_overlapping = 0;    // well resolved (and deep); of these without a radius, not distinct
};
VoidSample void_sample(const VoidCatalogue& cat, const std::vector<double>& r, bool deep, bool keep_overlaps);
// The rows of void_sample's distinct voids by the crossing R_v, deep or not, as the catalogue keeps them.
std::vector<int64_t> distinct_rows(const VoidCatalogue& cat);
// R_v in Mpc per row under a definition ("crossing", "delta08", "ridge").
std::vector<double> r_v_mpc_of(const VoidCatalogue& cat, const std::string& definition);
// R_eff in Mpc per row (float32 as catalog.r_eff_mpc, NaN where not resolved).
std::vector<double> r_eff_mpc_of(const VoidCatalogue& cat);

}  // namespace lamina
