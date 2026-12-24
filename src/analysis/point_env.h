// A density grid's environment at a few cells, in one pass over its planes: the density smoothed by Gaussians and the
// tidal tensor. The numbers are those of the transforms of the whole grid (gaussian_filter_fourier; the Hessian of the
// potential of the smoothed contrast), but only what the cells need is computed, in double:
//   * a smoothed value is the sum over the kernel's box about the cell (scipy's weights, truncated at 4 sigma), an axis
//     at a time: the transform's value to rounding, stored as the same float32;
//   * the tidal tensor's filter exp(-k^2 sigma^2 / 2) leaves nothing beyond k sigma = 9.1 (1e-18 of the amplitude), so
//     only the modes below it are transformed: three sums over cosines and sines, folded, then summed at the cells.
// Every sum has one order, whatever the number of threads.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "grid.h"
#include "spectral.h"

namespace lamina {

// A cubic periodic grid by its planes along the first axis: plane(i, buf) gives the n x n values of plane i, in 'buf'
// (n x n values long) or elsewhere. Every plane is asked for, by several threads at once.
struct GridPlanes {
    int64_t n = 0;
    std::function<const float*(int64_t i, float* buf)> plane;
};
GridPlanes planes_of(const Grid<float>& g);        // a grid in memory, which must outlive it

// smooth[r][q]: the density smoothed by a Gaussian of smooth_mpc[r] (0: as stored) in smooth_cells[q], the box of side
// box_mpc. tidal (tidal_mpc > 0, one that tidal_modes_fit() takes): the six components (00, 01, 02, 11, 12, 22) of
// d_a d_b phi, nabla^2 phi = the contrast smoothed by tidal_mpc, in tidal_cells[q]: tidal[6 q + c].
struct CellEnvironment {
    std::vector<std::vector<float>> smooth;
    std::vector<double> tidal;
};
CellEnvironment environment_at(const GridPlanes& g, double box_mpc, const std::vector<double>& smooth_mpc,
                               const std::vector<Cell>& smooth_cells, double tidal_mpc, const std::vector<Cell>& tidal_cells);

// Whether the tidal filter of this radius ends before the grid's Nyquist mode, with its modes within 2 GB: else the
// whole grid's transform is the way (density_environment).
bool tidal_modes_fit(int64_t n, double box_mpc, double tidal_mpc);

}  // namespace lamina
