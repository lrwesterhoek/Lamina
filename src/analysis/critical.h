// The critical points of a smoothed scalar field: minima, 1-saddles, 2-saddles and maxima (the number of negative
// eigenvalues of the Hessian there: 0, 1, 2, 3), each with its position, value and the Hessian's eigenvalues.
//   morse:  one rule for all four, from piecewise-linear Morse theory on the grid's Freudenthal triangulation (each
//           point joined to 14 neighbours): a point with no lower neighbour is a minimum, with no higher one a maximum;
//           otherwise its lower neighbours' components on its link, less one, are 1-saddles and its upper ones', less
//           one, 2-saddles. Ties are broken by the index, so every point is decided and on a periodic box
//           N_min - N_1s + N_2s - N_max = 0 holds exactly (the Euler characteristic of the 3-torus). The position is
//           then polished by one Newton step on the gradient (finite differences), the value carried there.
//   thesis: the thesis's rule (dtfelib.critical.find_critical_points): minima and maxima are the cells equal to their
//           footprint box's extremum; saddles are cells whose |gradient| (spectral) is below a fraction of the largest
//           and smallest in their footprint box, typed by the spectral Hessian's negative eigenvalues there.
// Persistence (morse): the grid's cells taken in order of value and joined into basins (14 neighbours, union-find, the
// elder rule): a basin born at a minimum dies at the cell where it first touches an older (deeper) one, its persistence
// the difference; the same from the top for maxima. Births are exactly the minima (maxima) and merges exactly the
// 1-saddles (2-saddles) of the rule above, so the pairs are exact. 1-saddles paired with 2-saddles (loops) stay NaN.
#pragma once
#include <algorithm>
#include <array>
#include <functional>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "grid.h"
#include "voids.h"

namespace lamina::critical {

constexpr const char* kKindNames[4] = {"minima", "saddle1", "saddle2", "maxima"};

struct Point {
    std::array<double, 3> pos{};      // grid index units (cell centres at integers), wrapped into [0, n) when periodic
    Cell cell{};                      // the grid point nearest pos
    double value = 0;                 // the field there
    std::array<double, 3> eig{};      // the Hessian's eigenvalues, ascending, per cell^2
    bool box_extremum = false;        // minima / maxima: also the extremum of its footprint box (the void rule)
    // morse with persistence: how far (in the field's units) this point's basin (minima) or peak (maxima) reaches before
    // it merges into an older one over a saddle; for a saddle, the persistence of the pair it closes. +inf: the
    // global minimum / maximum; NaN: not paired (or not computed). merge_value: the field at the saddle it merges over.
    double persistence = std::numeric_limits<double>::quiet_NaN();
    double merge_value = std::numeric_limits<double>::quiet_NaN();
    // morse with persistence, minima / maxima: the 1-saddle / 2-saddle (its place in the Result's list) of the cell that
    // closes this point's persistence pair, -1 when none (internal: mark_split's first step)
    int64_t partner = -1;
    // morse: one of the points the grid's triangulation makes of a single place (Explore hides them unless asked; the
    // rule is mark_split's in critical.cc). The counts keep them all (the Euler sum).
    bool split = false;
};

struct Options {
    std::string method = "morse";     // "morse" | "thesis"
    int footprint = 11;               // thesis: the box; morse: the box of the box_extremum flag
    double gradient_threshold = 0.1;  // thesis: a saddle's |gradient| as a fraction of the largest
    bool periodic = true;
    bool python_precision = false;    // thesis: float32 spectral derivatives (as numpy), else double
    bool persistence = true;          // morse: rank minima/1-saddles and maxima/2-saddles by persistence
    bool log_persistence = false;     // morse: a strong extremum (never split) by ln(1 + v) persistence (the density)
    double smooth_cells = 0;          // morse: the Gaussian smoothing applied, in cells (the partner radius grows with it)
    // called as each step ends (morse: "classify", "polish", "minima pairs", "maxima pairs", "boxes", "split")
    std::function<void(const char*)> step;
};

struct Result {
    std::array<std::vector<Point>, 4> points;   // by kind (kKindNames)
    double mean = 0, std = 0;                     // of the field over the grid (np.mean / np.std of float32)
    int64_t euler() const {
        return int64_t(points[0].size()) - int64_t(points[1].size()) + int64_t(points[2].size()) -
               int64_t(points[3].size());
    }
};

// The largest cubic grid the morse rule takes (fewer than 2^31 points)
constexpr int64_t kMaxGrid = 1290;

// The critical points of the (already smoothed) 3D grid 'f'.
Result find(const Grid<float>& f, const Options& o);

// The peak memory in bytes of 'lamina critical' (morse) on a grid of n^3 cells at sigma cells: the grid 4 a cell, smoothed
// in place; the potential's transform another 8; and 340 a point found (the Point and its numbers in the JSON) at
// 0.155 / (0.2 + sigma^3) points a cell, those of white noise, which has the most. Measured at 256^3 and 384^3: white
// noise at sigma 1, 2 and 4 takes 43, 10 and 5.0 a cell (this says 48, 10 and 4.8), a cosmic density at sigma 2 to 15
// 7.3 to 4.1; the potential 12.0.
inline double find_bytes(double n, double sigma_cells, bool potential) {
    const double s = std::max(sigma_cells, 0.0);
    return (potential ? 12.0 : 4.0 + 53.0 / (0.2 + s * s * s)) * n * n * n;
}

// np.mean / np.std of a float32 grid (float32 pairwise sums, as numpy).
void mean_std(const Grid<float>& g, double& mean, double& std_dev);

}  // namespace lamina::critical
