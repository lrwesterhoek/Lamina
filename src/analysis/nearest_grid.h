// The particle nearest to each cell of a grid (periodic): what a cell takes over from the particles where every particle has a
// label, as the halo it is in (lamina anti-halos) or how the matter there has folded (lamina fold-class).
#pragma once
#include <cstdint>
#include <vector>

namespace lamina {

// The point that samples a grid cell: at random inside it, from the cell's number alone. Cell centres would lie halfway
// between the particles of a lattice that has hardly moved, where every such tie falls to the void that expands.
void sample_point(int64_t c, int64_t g, double step, double* p);

// The grid of labels: for one point in every cell of a g^3 grid the group of the particle nearest to it. x: (n, 3) positions
// in [0, box)
std::vector<int32_t> nearest_label_grid(const std::vector<float>& x, double box, const std::vector<int32_t>& label, int64_t g);

}  // namespace lamina
