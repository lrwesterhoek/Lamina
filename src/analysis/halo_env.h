// What the halo analyses share (lamina void-halos, halo-assembly, phase-halos, halos): the snapshot of an output, the
// halos within a radius of a point (a periodic cell list), the distinct voids of a catalogue as spheres and each
// point's nearest void in units of its radius, and the environment from a density grid at given points: the density
// smoothed with a Gaussian and the tidal tensor (the Hessian of the potential of the smoothed contrast) with its
// eigen-frame and web class (Hahn et al. 2007: the number of eigenvalues above a threshold).
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "grid.h"
#include "grid_input.h"
#include "voids.h"

namespace lamina {

// periodic minimum-image offset
inline double min_image(double d, double box) { return d - box * std::nearbyint(d / box); }

// The snapshot an output belongs to: its snapdir_NNN folder, the simulation folder above it and the number. Throws
// std::runtime_error naming what is missing ('who' starts the message).
struct SnapshotOf {
    std::filesystem::path snapdir, sim_root;
    int64_t snap = -1;
    std::string snap_s;
};
SnapshotOf snapshot_of(const OutputInput& in, const std::string& who);

// The points of a periodic cubic box binned into nc^3 cells, for the points within a radius of a centre.
class HaloCellList {
public:
    HaloCellList(const std::vector<std::array<double, 3>>& p, const std::vector<size_t>& use, double box, int64_t nc);
    // f(point index, distance) for every point within r of c (minimum image)
    template <class F>
    void within(const std::array<double, 3>& c, double r, F&& f) const {
        const int64_t span = int64_t(std::ceil(r / cs_));
        const double r2 = r * r;
        auto visit = [&](size_t cellidx) {
            for (size_t t = start_[cellidx]; t < start_[cellidx + 1]; t++) {
                const size_t i = items_[t];
                const double dx = min_image(p_[i][0] - c[0], box_), dy = min_image(p_[i][1] - c[1], box_),
                             dz = min_image(p_[i][2] - c[2], box_);
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < r2) f(i, std::sqrt(d2));
            }
        };
        if (2 * span + 1 >= nc_) {
            for (size_t cellidx = 0; cellidx + 1 < start_.size(); cellidx++) visit(cellidx);
            return;
        }
        int64_t c0[3];
        for (int a = 0; a < 3; a++) c0[a] = int64_t(std::floor(c[size_t(a)] / cs_));
        for (int64_t i = -span; i <= span; i++)
            for (int64_t j = -span; j <= span; j++)
                for (int64_t k = -span; k <= span; k++) {
                    const int64_t a = wrap(c0[0] + i), b = wrap(c0[1] + j), d = wrap(c0[2] + k);
                    visit(size_t((a * nc_ + b) * nc_ + d));
                }
    }

private:
    int64_t wrap(int64_t i) const { return ((i % nc_) + nc_) % nc_; }
    size_t cell_of(const std::array<double, 3>& x) const;
    const std::vector<std::array<double, 3>>& p_;
    double box_;
    int64_t nc_;
    double cs_;
    std::vector<size_t> start_, items_;
};

// The voids of a catalogue as spheres: the well-resolved ones (also deep with sample "deep") with a radius, the
// distinct ones unless keep_overlaps, less those wider than half the box at x_out radii. Centres in Mpc.
struct VoidSpheres {
    std::vector<size_t> rows;                        // catalogue rows
    std::vector<std::array<double, 3>> centre;
    std::vector<double> r;                           // by 'radius' (r_v of 'definition', or r_eff), Mpc
    int64_t n_sample = 0, n_no_radius = 0, n_overlapping = 0, n_wrap = 0;
};
VoidSpheres void_spheres(const VoidCatalogue& cat, double box, const std::string& sample, const std::string& radius,
                         const std::string& definition, bool keep_overlaps, double x_out);

// Each point's nearest void in units of the void's radius (min over the voids of distance / R): its index into
// v.rows (-1 without voids) and that ratio (NaN without voids).
void nearest_voids(const VoidSpheres& v, const std::vector<std::array<double, 3>>& pos, double box,
                   std::vector<int64_t>& index, std::vector<double>& x);

// The density contrast's tidal tensor at points: T_ab = d_a d_b phi with nabla^2 phi = delta, delta the contrast of
// 'density' (rho / rho_bar) smoothed by a Gaussian of smooth_mpc (0: unsmoothed), at the cell holding each point (box
// fractions from Mpc; a periodic box of side box_mpc). Eigenvalues descending (lambda_1 >= lambda_2 >= lambda_3: e_1 the
// direction of fastest collapse, e_3 of slowest, a filament's axis), trace = the smoothed contrast. 'density' is used
// up (its memory goes to the transforms). Memory: two double spectra of the grid in turn and one float32 potential.
struct TidalFrame {
    std::vector<double> ev;      // (n, 3)
    std::vector<double> evec;    // (n, 3, 3): evec[(i * 3 + k) * 3 + a] = component a of eigenvector k (unit)
};
TidalFrame tidal_at(Grid<float>& density, double box_mpc, double smooth_mpc,
                    const std::vector<std::array<double, 3>>& pos_mpc);

// The web class of a tidal eigenvalue triple: the number of eigenvalues above lambda_th (0 void, 1 sheet, 2 filament,
// 3 knot); -1 for a NaN triple.
int web_class(const double* ev3, double lambda_th);
extern const char* const kWebNames[4];

// The density smoothed by a Gaussian of smooth_mpc (scipy's gaussian_filter, periodic, in Fourier space), trilinear at
// each point (Mpc). 'density' is smoothed in place.
std::vector<double> smoothed_density_at(Grid<float>& density, double box_mpc, double smooth_mpc,
                                        const std::vector<std::array<double, 3>>& pos_mpc);

// The eigen-decomposition of a symmetric 3x3 matrix given as (00, 01, 02, 11, 12, 22): eigenvalues descending, unit
// eigenvectors (vec[k] = eigenvector k) with the sign that makes the largest component positive.
void sym3_eigen(const double* h6, double ev[3], double vec[3][3]);

// |cos| of the angle between two vectors (NaN when either has no length).
double abs_cos(const double* v, const double* w);

// The shape of a particle set by the iterative inertia (shape) tensor (Allgood et al. 2006; Zemp et al. 2011): start
// with the sphere of radius r0 about the centre, sum w x_a x_b over the particles in the region (r_ell^2 = x'^2 + y'^2 /
// q^2 + z'^2 / s^2 in the last frame), take q = sqrt(lambda_2 / lambda_1), s = sqrt(lambda_3 / lambda_1) and the
// eigenvectors as the new ellipsoid, until q and s change by less than 'tol' of themselves (at most max_iter passes).
// The region: the whole ellipsoid (enclosed), its volume kept that of the sphere (keep_volume: major semi-axis r0 / (q
// s)^(1/3)) or its major semi-axis kept at r0; or (shell) the ellipsoidal shell r0 10^(-shell_dex/2) <= r_ell < r0
// 10^(shell_dex/2), its major semi-axis kept: the local shape at r0, which Zemp et al. recommend (the enclosed shape
// mixes in every smaller radius). The weight: 1 (unweighted, Zemp et al.'s choice: the reduced tensor's 1 / r_ell^2
// makes shapes rounder) or a^2 / r_ell^2 (reduced, Allgood et al.). xyz: (n, 3) positions in the units of box and r0,
// periodic about 'centre'. NaN shape when fewer than min_particles fall inside. Sums in fixed blocks: the same at any
// thread count.
struct IterShape {
    double q = std::nan(""), s = std::nan(""), triaxiality = std::nan(""), major = std::nan("");   // major semi-axis
    double axes[3][3] = {{std::nan(""), std::nan(""), std::nan("")}, {std::nan(""), std::nan(""), std::nan("")},
                         {std::nan(""), std::nan(""), std::nan("")}};   // rows: major, intermediate, minor (unit)
    int64_t n_used = 0;
    int iterations = 0;
    bool converged = false;
};
struct ShapeSpec {
    bool shell = false, reduced = true, keep_volume = false;
    double shell_dex = 0.1, tol = 1e-3;
    int max_iter = 100;
    int64_t min_particles = 50;
};
IterShape iterative_shape(const std::vector<double>& xyz, const double centre[3], double box, double r0, const ShapeSpec& spec);
// the enclosed reduced tensor (Allgood et al. 2006)
inline IterShape iterative_shape(const std::vector<double>& xyz, const double centre[3], double box, double r0,
                                 bool keep_volume, double tol = 1e-3, int max_iter = 100, int64_t min_particles = 50) {
    ShapeSpec sp;
    sp.keep_volume = keep_volume;
    sp.tol = tol;
    sp.max_iter = max_iter;
    sp.min_particles = min_particles;
    return iterative_shape(xyz, centre, box, r0, sp);
}

// Power et al. (2003, eq. 20) convergence radius of a halo's particles: the largest radius r where kappa(r) = (sqrt(200)
// / 8) N / ln N (rho_bar(r) / rho_crit)^(-1/2) = sqrt(N N200) / (8 ln N) (r / R200)^(3/2) is below 1 (the two-body
// relaxation time there shorter than the age; N = N(<r), N200 = N(<R200) of these particles, 'weight' particles each).
// xyz as for iterative_shape; NaN without R200 or particles.
double power_convergence_radius(const std::vector<double>& xyz, const double centre[3], double box, double r200,
                                double weight = 1.0);

}  // namespace lamina
