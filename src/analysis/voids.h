// The void catalogue of one density grid: the local minima of the Gaussian-smoothed density contrast kept by an
// eigenvalue criterion on the Hessian there, their shapes and ellipsoid fits, the three radii measured on the smoothed
// contrast (crossing, delta08, ridge), the raw-density delta08 radius about the minimum and about a re-centred centre,
// and the distinct voids. A port of the Python pipeline (dtfelib.pipeline.build_void_catalog, void_radius.py,
// raw_radius.py); on a periodic 3D grid the same cells and, platform rounding aside, the same numbers.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "grid.h"
#include "spectral.h"
#include "util.h"

namespace lamina {

// Every setting a catalogue depends on; the defaults are the production ones (dtfelib/config.py, void_radius.py,
// raw_radius.py).
struct VoidSettings {
    double sigma_cells = 10.0;        // Gaussian smoothing of the contrast, in cells
    // how a periodic 3D grid is smoothed: "real" in three float32 passes as scipy's gaussian_filter (Python's; a grid
    // with edges always), "fourier" as one product in Fourier space (gaussian_filter_fourier: the same kernel, the result
    // rounded once: the double-precision smoothing's float32 in nearly every cell, where the passes match it in ~3 of 4)
    std::string smoothing = "real";
    int footprint = 11;               // the minima finder's box, in cells (odd)
    // what a minimum has to be the least of: "cells" that box, whose size against the smoothing length steps with the cell
    // size (5 to 3 cells at 3.64 cells of smoothing: 7% more minima of dark matter, 11% of halos); "sigma" window_half() each
    // way (the other fields' extrema keep the box)
    std::string window_rule = "cells";
    std::string criterion = "trace";  // "trace": sum of the Hessian eigenvalues > 0; "positive": all > 0; "none"
    double deep_threshold = -0.1;     // 'deep': the smoothed contrast at the minimum below this
    // the ellipsoid fit's resolution gate (config.ELLIPSOID_CUT_RULES); the two max_axis_* limits are infinite under the
    // default gate, "none" (void_source.h)
    double min_axis_cells = 1.0, max_axis_sigma = 10.0, max_axis_box_frac = 0.5, max_axis_ratio = 10.0;
    // the ellipsoid's semi-axes, from the fitted quadratic delta + lambda x^2 / 2: "half_depth" where it reaches
    // delta / 2, sqrt(|delta| / lambda) (as Explore draws them); "zero_crossing" where it reaches 0, sqrt(2 |delta| /
    // lambda); "curvature" 2 / sqrt(lambda), whatever the depth (Python)
    std::string size_rule = "half_depth";
    // which semi-axes the resolution gate above tests: "curvature" 2 / sqrt(lambda), a check that the fitted minimum
    // is resolved (Python, whatever size_rule draws); "size" the semi-axes size_rule gives
    std::string gate_rule = "curvature";
    // well resolved only where the smoothed contrast at the minimum is below 0 (Python: any minimum)
    bool underdense_only = true;
    // the Hessian's Fourier transforms (periodic grids) and the potential: "double", or "float" as Python's float32
    // (its rounding moves shallow minima's eigenvalues by up to ~10%, well-resolved ones' by ~2%, at z = 0)
    std::string hessian = "double";
    // R_v on the smoothed contrast (void_radius.py)
    double rv_step_sigma = 0.2, rv_max_sigma = 24.0, rv_delta08 = -0.8;
    int rv_dirs = 128, rv_algorithm = 2;
    // the ridge radius: "first_after_crossing" the first maximum of the shell profile beyond R_v (the compensation
    // wall); "global" the largest shell mean out to the search reach (Python; picks up farther structures and
    // shell-sampling noise at large radii)
    std::string ridge_rule = "first_after_crossing";
    // the sphere a void claims in 'distinct': "fit" min(R_v, R_eff); "measured" also at most where the shell mean itself
    // has risen to half the depth (half_reach). R_eff is where the quadratic fitted at the minimum would: of an almost
    // empty, flat region (sparse tracers) that lies far outside it, over many other voids
    std::string distinct_rule = "fit";
    // the raw-density delta08 (raw_radius.py), measured for the well-resolved voids
    bool raw = true;
    double raw_step_cells = 0.5, raw_reach_frac = 0.45, raw_level = -0.8;
    // 2: the enclosed mean of every cell of the sphere (ball_mean.h). 1: from shells sampled in raw_dirs directions, raw_block
    // shells at a time (Python): on a 256^3 grid 1 % off for voids of 5 Mpc, 6 % for the largest, 15 % and more for a few
    int raw_dirs = 256, raw_block = 24, raw_algorithm = 2;
    bool recentre = true;
    double rc_smooth_cells = 1.0, rc_search_frac = 0.5;
    int rc_iter = 8, rc_algorithm = 1;
};

// The Python pipeline's rules (curvature sizes, overdense minima kept, global-maximum ridge), to rebuild its
// catalogues exactly.
VoidSettings python_settings();
// Whether s follows the Python pipeline's rules.
bool python_rules(const VoidSettings& s);

// config.footprint_for: the odd number of cells nearest 1.1 sigma, at least 3.
int footprint_for(double sigma_cells);
// The "sigma" window's reach in cells: half a smoothing length (at 10 cells the box of 11), at least the next cell.
inline double window_half(double sigma_cells) { return std::max(1.0, 0.5 * sigma_cells); }

// The grid the catalogue is found on: cubic cells of cell_mpc, the region's lower corner at lo_mpc.
struct Frame {
    int dim = 3;
    int64_t n = 0;
    double cell_mpc = 1.0;
    std::array<double, 3> lo_mpc{0, 0, 0};
    bool periodic = true;
    double box_mpc() const { return cell_mpc * double(n); }
};

struct VoidCatalogue {
    Frame frame;
    VoidSettings settings;
    double density_mean = 1.0;                       // the grid's mean (rho/rho_bar), float32 as numpy's
    std::vector<Cell> coords;                        // minima cells (C order of the grid)
    std::vector<std::array<double, 3>> eigenvalues;  // ascending (2 used in 2D)
    std::vector<std::array<double, 9>> eigenvectors; // columns: [row * 3 + col]
    std::vector<std::array<double, 2>> axis_ratios, bbks;   // b/a, c/a; the BBKS e, p (NaN where undefined)
    std::vector<float> delta_values;
    std::vector<uint8_t> deep, well_resolved, edge;  // edge: a region's minimum within 2 sigma of its face
    std::vector<std::array<float, 3>> semi_axes;     // Mpc, a >= b >= c (0 where not resolved)
    std::vector<std::array<float, 9>> orientations;  // the eigenvectors in the order of the semi-axes
    std::vector<float> ellipticity, prolateness;
    std::vector<std::array<float, 3>> positions_mpc; // coords x cell (float32, as the pipeline's)
    std::vector<double> r_v_cells, r_v_delta08_cells, r_v_ridge_cells;
    // raw-density delta08 (rows where raw_measured)
    std::vector<uint8_t> raw_measured, raw_never_below, raw_capped;
    std::vector<double> raw_r_cells, raw_min_enclosed;
    std::vector<uint8_t> rc_never_below, rc_capped;
    std::vector<double> rc_r_cells, rc_min_enclosed, rc_offset_cells;
    std::vector<int8_t> rc_rule;
    std::vector<Cell> rc_coords;
    std::vector<double> r_half_cells;                // where the shell mean has risen to half the depth (NaN: not within the shells)
    std::vector<uint8_t> distinct;                   // among well-resolved voids with an R_v (void_outlines)
    std::vector<float> r_eff_mpc;                    // (a b c)^(1/3), NaN where not resolved
    double reach_cells = 0.0;                        // how far the R_v search looked (r_v_reach_cells)
    // of a build by the "fit" rule: the voids not distinct for lying in a claimed sphere beyond half_reach of its void,
    // and the void that takes most of them: how many, its claimed radius in cells
    int64_t n_far_claimed = 0, n_far_most = 0;
    double far_most_cells = 0.0;

    size_t size() const { return coords.size(); }
};

// The extrema of one field: cells, the field's value there, and a radius where the kind has one (cells).
struct Extrema {
    std::string field, kind;          // e.g. "potential", "maxima"
    std::vector<Cell> coords;
    std::vector<float> values;
    std::vector<float> radius_cells;  // empty where the kind has no radius
};

// The minima cells of 'field' over a box of 'footprint' cells (field == its box minimum), in C order.
std::vector<Cell> local_extrema(const Grid<float>& field, int footprint, bool periodic, bool maxima);

// The minima cells of 'field' over the cube that reaches 'half' cells each way, a real number >= 1 (C order): the cells of
// the cube, and its faces with the field linear between the cells.
std::vector<Cell> window_minima(const Grid<float>& field, double half, bool periodic);

// Eigenvalues (ascending) and eigenvectors (columns, each signed so its largest component is positive) of symmetric
// row-major 3x3 matrices of 'dim' rows; one per thread (it holds a workspace).
class SymmetricEigen {
public:
    explicit SymmetricEigen(int dim);
    ~SymmetricEigen();
    SymmetricEigen(const SymmetricEigen&) = delete;
    SymmetricEigen& operator=(const SymmetricEigen&) = delete;
    void solve(const double* h, std::array<double, 3>& ev, std::array<double, 9>& evec);

private:
    void* impl_;
};

// (rho - mean) / mean in place, float32 as calculate_density_contrast; returns the mean (float32).
float density_contrast_inplace(Grid<float>& rho);
// The catalogue's Gaussian smoothing of 'g' (in place) at sigma cells: on a periodic 3D frame with smoothing "fourier"
// gaussian_filter_fourier, else scipy's gaussian_filter (mode 'wrap' on a periodic frame, 'reflect' on one with edges).
void smooth_catalogue_field(Grid<float>& g, double sigma, const Frame& fr, const std::string& smoothing);

// The full catalogue of a density grid in rho/rho_bar units (float32). 'rho' is consumed: on return it holds the
// smoothed contrast. 'reload' gives the raw density again for the raw radii (the grid is not kept meanwhile);
// an empty function skips them.
// potential_maxima (periodic 3D only): also the maxima of the potential of the smoothed contrast
// (pipeline.phi_maxima), from the same transform as the Hessian.
VoidCatalogue build_void_catalogue(Grid<float>& rho, const Frame& frame, const VoidSettings& s,
                                   const std::function<Grid<float>()>& reload, Extrema* potential_maxima = nullptr);
// That build's peak memory in bytes, on a periodic grid of n^3 cells at sigma cells. It is reached at the potential's
// maxima, where a cell takes 20: the raw density 4, the smoothed contrast 4, the potential 4 and the contrast's transform
// 8 (with the modes the smoothing leaves only, down to 1, unless two cells of a maximum are too close to call). Over 40 n
// minima (hessian_at_cells; there are up to 0.008 n^3 / sigma^3) the Hessian's work copy, 8, is there too. Measured at
// 256^3 and 384^3: 20.1 a cell, 28.2 with the many minima.
inline double void_build_bytes(double n, double sigma_cells) {
    const double s = std::max(sigma_cells, 0.5);
    return (0.008 * n * n > 40.0 * s * s * s ? 28.0 : 20.0) * n * n * n;
}
// The memory a build plans its block size with: 60% of the machine's RAM (not what happens to be free now: the block
// size, and so the catalogue, would then depend on what else the machine holds at the time; the same output gave 1024^3
// or 512^3 voids from one run to the next). kVoidPlanPerCell bytes a cell have to fit in it with kVoidPlanSpare left
// over; fixed numbers, above what a build takes, so that an output keeps its catalogue.
constexpr double kVoidPlanPerCell = 29.0, kVoidPlanSpare = 4e9;
inline double void_plan_bytes() {
    if (const char* f = std::getenv("LAMINA_FREE_GB"); f && *f) return available_memory_bytes();   // (tests)
    const double ram = physical_memory_bytes();
    return ram > 0 ? 0.6 * ram : available_memory_bytes();
}

// Pieces of the build, exposed for tests ------------------------------------------------------------------------

// The R_v search's reach in cells: min(rv_max_sigma sigma, n/2 - sigma) with sigma floored at a cell.
double r_v_reach_cells(const VoidSettings& s, int64_t n);

// void_radii_cells: crossing, delta08 and ridge radii (cells) per minimum on the smoothed contrast.
void void_radii(const Grid<float>& delta_s, const Frame& frame, const VoidSettings& s, VoidCatalogue& cat);

struct RawRadii {
    std::vector<double> r_cells, min_enclosed;
    std::vector<uint8_t> never_below, capped;
};
// raw_radii_cells: the enclosed raw_level radius about each cell on the raw rho/rho_bar.
RawRadii raw_radii(const Grid<float>& rho, const std::vector<Cell>& cells, const Frame& frame,
                   const VoidSettings& s);
// The same from sums over the grid that are kept from call to call (raw_algorithm 2).
class BallMean;
RawRadii raw_radii(BallMean& balls, const std::vector<Cell>& cells, const Frame& frame, const VoidSettings& s);

// distinct_voids: deepest first, a centre inside the sphere a kept void claims (its radius in cells; NaN: neither claims
// nor counts) is not distinct. One flag per void; by: the void whose sphere holds each one that is not (-1: none).
std::vector<uint8_t> distinct_voids(const std::vector<Cell>& coords, const std::vector<float>& delta,
                                    const std::vector<double>& claimed_cells, const Frame& frame, std::vector<int64_t>* by = nullptr);
// How far void i lies below half its depth, as measured: r_half_cells, else (a void near a region's edge, a shell mean that
// stays low) the last shell it has, at least the minimum's own window.
double half_reach(const VoidCatalogue& cat, size_t i);
// distinct_voids over every well-resolved void of a catalogue with an R_eff, each claiming what the settings' distinct_rule says.
// claimed: that radius (cells; NaN for the others).
std::vector<uint8_t> distinct_resolved(const VoidCatalogue& cat, std::vector<int64_t>* by = nullptr, std::vector<double>* claimed = nullptr);

}  // namespace lamina
