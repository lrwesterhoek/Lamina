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

#include "../base/grid.h"
#include "../grids/grid_input.h"
#include "halocat.h"
#include "../voids/voids.h"

namespace lamina {

// periodic minimum-image offset
inline double min_image(double d, double box) { return d - box * std::nearbyint(d / box); }

// The snapshot an output belongs to: its snapdir_NNN folder, the simulation folder above it and the number. Throws
// std::runtime_error naming what is missing.
struct SnapshotOf {
    std::filesystem::path snapdir, sim_root;
    int64_t snap = -1;
    std::string snap_s;
};
SnapshotOf snapshot_of(const OutputInput& in);
// The snapshot's halos, in the grids' box (Mpc); throws Refused with the reason.
HaloSet halos_at(const SnapshotOf& so, const HaloRequest& r, double box);
// The lower edges of the halo tables' mass bins (Msun): the given ones, else mass_decades of the halos' particles.
std::vector<double> mass_edges_of(const HaloSet& hs, const std::vector<double>& given, int64_t min_particles);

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

// An output's density at points, in blocks of k^3 cells (read_density), 'smooth' and 'tidal' in one pass over the grid
// (point_env.h: a plane a thread in memory, not the grid):
//   smooth[r][point]: rho / rho_bar smoothed by a Gaussian of smooth_mpc[r] (scipy's gaussian_filter, periodic; 0: as it
//     is), trilinear at the point;
//   tidal (tidal_mpc > 0): the contrast's tidal tensor T_ab = d_a d_b phi with nabla^2 phi = delta, delta smoothed by a
//     Gaussian of tidal_mpc, at the cell holding each point. Eigenvalues descending (lambda_1 >= lambda_2 >= lambda_3: e_1
//     the direction of fastest collapse, e_3 of slowest, a filament's axis), trace = the smoothed contrast.
// Positions in Mpc in the periodic box of side box_mpc.
struct TidalFrame {
    std::vector<double> ev;      // (n, 3)
    std::vector<double> evec;    // (n, 3, 3): evec[(i * 3 + k) * 3 + a] = component a of eigenvector k (unit)
};
struct DensityEnvironment {
    std::vector<std::vector<double>> smooth;
    TidalFrame tidal;
};
DensityEnvironment density_environment(const OutputInput& in, int k, double box_mpc, const std::vector<double>& smooth_mpc,
                                       double tidal_mpc, const std::vector<std::array<double, 3>>& pos_mpc);

// The web class of a tidal eigenvalue triple: the number of eigenvalues above lambda_th (0 void, 1 sheet, 2 filament,
// 3 knot); -1 for a NaN triple.
int web_class(const double* ev3, double lambda_th);
extern const char* const kWebNames[4];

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
// makes shapes rounder) or a^2 / r_ell^2 (reduced, Allgood et al.). NaN shape when fewer than min_particles fall inside.
// The sums are those of 64 blocks of the particles, each in the particles' order, then of the blocks: here eight blocks
// side by side, without the particles that cannot fall inside (a particle's r_ell lies between |x| and |x| / s). One
// thread: a caller has many shapes to share out.
struct HaloOffsets {
    std::vector<double> d;       // (n, 3): the particles' offsets from the halo's centre, nearest image
    std::vector<double> r2;      // (n): |d|^2
    size_t size() const { return r2.size(); }
};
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
IterShape iterative_shape(const HaloOffsets& p, double r0, const ShapeSpec& spec);

// Power et al. (2003, eq. 20) convergence radius of a halo's particles: the largest radius r where kappa(r) = (sqrt(200)
// / 8) N / ln N (rho_bar(r) / rho_crit)^(-1/2) = sqrt(N N200) / (8 ln N) (r / R200)^(3/2) is below 1 (the two-body
// relaxation time there shorter than the age; N = N(<r), N200 = N(<R200) of these particles, 'weight' particles each).
// NaN without R200 or particles.
double power_convergence_radius(const HaloOffsets& p, double r200, double weight = 1.0);

}  // namespace lamina
