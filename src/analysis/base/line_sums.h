// Weighted sums of the lines of a float32 grid, in double precision: a plane of a spectral derivative is one such sum
// of every line through it (derivative_planes.cc). Many weights at once, in blocks a core's cache holds, with fused
// multiply-adds: the memory sets the speed for a plane or two, the arithmetic beyond.
#pragma once
#include <cstdint>

namespace lamina {

// out[k][t] += sum over r of w[k][r] v[r stride + t], for t < count and k < sums; r in order, each sum by itself: a sum
// comes out the same whichever others are asked for with it, and in however many calls its rows are given
void add_line_sums(const float* v, int64_t stride, int64_t rows, int64_t count, const double* const* w,
                   double* const* out, int sums);

// out[j ostride + t] = w[0] rows[j + R][t] + sum over m = 1 .. R of w[m] (rows[j + R - m][t] + rows[j + R + m][t]), for
// j < n and t < count: 'count' lines side by side, filtered by a kernel of R cells a side. In single precision, the
// smallest weights (the last) first: for values of one sign a cell keeps its digits whatever its neighbours hold
void gauss_rows(const float* const* rows, const float* w, int R, int64_t n, int64_t count, float* out, int64_t ostride);

// out[t] = sum over m = R - 1 .. 0 of w[m] (lo[m][t] + hi[m][t]), for t < count: a kernel around the middle between two cells
void pair_rows(const float* const* lo, const float* const* hi, const float* w, int R, int64_t count, float* out);

// out[k][c] = sum over l of w[k][l] v[3 l + c], for c < 3 and k < sums (each by itself, as above)
void dot_line_sums(const float* v, int64_t n, const double* const* w, double* const* out, int sums);

}  // namespace lamina
