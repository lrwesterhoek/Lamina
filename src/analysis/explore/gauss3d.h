// A Gaussian over a whole cube of values, in place: its own sums over the neighbours where it is a few cells wide, else
// by Fourier transforms of the cube's lines.
#pragma once
#include <cstdint>
#include <vector>

namespace lamina::explore {

// a Gaussian of sigma cells over an n0 x n1 x n2 float32 cube, in place, one axis at a time: periodic,
// or with 'wrap' false mirrored at the faces (each line transformed with its mirror image, as scipy's 'reflect')
void gauss3d(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap = true);
inline void gauss3d(std::vector<float>& cube, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap = true) {
    gauss3d(cube.data(), n0, n1, n2, sigma, wrap);
}
// ... of a cube that is a Gaussian's samples itself (half_smooth.h): narrow ones as sums too (from half a cell on), as a
// narrow kernel's spectrum is cut off at the grid's and would leave ripples around a cluster
void gauss3d_corners(float* v, int64_t n, double sigma, bool wrap);

}  // namespace lamina::explore
