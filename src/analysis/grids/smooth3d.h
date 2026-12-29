// The Gaussian smoothing of a whole 3D grid, fast: value for value what ndfilter.h's gaussian_filter gives (scipy's
// passes, each rounded to float32), by Fourier transforms of the lines where the kernel is wide.
#pragma once
#include "../base/grid.h"
#include "../base/ndfilter.h"

namespace lamina {

// gaussian_filter(g, sigma, edge), the same bits at any number of threads. A 2D grid goes to gaussian_filter itself.
void gaussian_smooth(Grid<float>& g, double sigma, Edge edge);

// How many cells' last bit the transforms left open in gaussian_smooth's last call, worked by the direct sum (tests).
int64_t gaussian_smooth_direct_cells();

}  // namespace lamina
