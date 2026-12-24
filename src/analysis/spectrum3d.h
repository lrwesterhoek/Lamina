// Fourier operations on a periodic 3D float32 grid, in double precision with our own line transforms (batch_fft.h):
// what spectral.h's SpectrumD gives with FFTW, to rounding, in less time and memory.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "grid.h"
#include "line_filter.h"
#include "spectral.h"

namespace lamina {

// The transform of one grid, kept while grids are derived from it: 16 bytes for each mode of the half spectrum, ~8 a
// cell with all of them.
class Fourier3D {
public:
    // keep: only the modes up to this part of the Nyquist wave number along each axis (1: all). A field smoothed over
    // many cells has nothing beyond, and the transforms of the slower axes then have few lines.
    explicit Fourier3D(const Grid<float>& g, double keep = 1.0);

    // A factor for the modes of one row of the last axis: fills f[0 .. count) for the modes (i0, i1, i2 + q), i0 and i1
    // indices of the full axes (n - i: the negative wave numbers), i2 + q <= n2 / 2
    using RowFactor = std::function<void(int64_t i0, int64_t i1, int64_t i2, int64_t count, double* f)>;
    // out[c] := the inverse transform of factor F, rounded to float32 (n0 n1 n2 values; the 1 / N included).
    // imaginary: of i factor F. last: the spectrum's final use (no second array of its size).
    void inverse(const RowFactor& factor, float* out, bool imaginary = false, bool last = false);

    // The same transform's values at some cells only, in double, in any order of the cells. reach: without the modes of an
    // index beyond it along any axis (their factor is not asked for).
    std::vector<double> at_cells(const RowFactor& factor, const std::vector<Cell>& cells, int64_t reach = kEveryMode);
    static constexpr int64_t kEveryMode = std::numeric_limits<int64_t>::max();
    // The mean square of the grid by the modes that hold it (Parseval): [m] those whose largest index along an axis is m.
    // The same at any number of threads.
    std::vector<double> square_by_reach();
    // hessian_at_points() for many cells: six inverse transforms, however many.
    std::vector<double> hessian_at(const std::vector<Cell>& cells);
    // out := a derivative along an axis (SpectrumD::first_derivative)
    void slope(int axis, float* out);

    // the root mean square, over the grid, of the part of it in the modes left out (Parseval; to ~1e-8 of the grid's own)
    double left_out() const { return left_out_; }
    // the smallest wave number of a mode left out, per cell
    double first_left_out() const { return first_left_out_; }

private:
    // the inverse transform's rows as they come, on every thread: rows(i, j0, have, r), the value at (i, j0 + l, k) in
    // r[P k + l]. need(i, j0, have): whether any of the rows (i, j0 .. j0 + have - 1) is wanted; the others are not made.
    // reach: at_cells's
    template <class Need, class Rows>
    void rows_of(const RowFactor& factor, bool imaginary, bool last, int64_t reach, const Need& need, const Rows& rows);
    double* row(double* a, int64_t i, int64_t q) const { return a + (i * int64_t(k1_.size()) + q) * 2 * h_; }

    int64_t n0_, n1_, n2_, h_, reach0_;     // h_: modes kept along the last axis
    std::vector<int64_t> k1_;               // the modes kept along the middle axis, their index there
    BatchFftD f0_, f1_, f2_;
    AlignedArray<double> spec_, work_;      // [i][q][h real parts, h imaginary parts]
    double left_out_ = 0, first_left_out_ = 0;
};

// The potential of the contrast 'delta' (potential() of spectral.h), n^3 values into 'out'. sigma: the Gaussian
// smoothing 'delta' had, in cells; the modes beyond it are then left out, which moves the values by about the rounding of
// the largest (a float32's last digit or two). 0: every mode, potential()'s own float32 values. Returns the root mean
// square of what was left out.
double potential_of_smoothed(const Grid<float>& delta, double sigma, double cell_mpc, double rho_bar, float* out);
// The same from the contrast's transform (n0 n1 n2 its size). last: the transform's final use.
double potential_of(Fourier3D& spec, int64_t n0, int64_t n1, int64_t n2, double cell_mpc, double rho_bar, float* out, bool last);

// SpectrumD(f).hessian_at(cells), all six second derivatives (00, 01, 02, 11, 12, 22) per cell, without a transform: the
// spectral derivative of a grid is a sum over the lines and planes through the cell. n0 (n1 + n2) + n1 n2 products a
// cell and one pass over the grid.
std::vector<double> hessian_at_points(const Grid<float>& f, const std::vector<Cell>& cells);
// Whichever is less work, those sums or the six transforms (about 40 n cells' sums). spec: where given, left with the
// grid's transform when that was made.
std::vector<double> hessian_at_cells(const Grid<float>& f, const std::vector<Cell>& cells, std::unique_ptr<Fourier3D>* spec = nullptr);

// Fourier3D(f).slope(axis, out) without a transform of the grid: a filter of its lines along the axis.
void slope_of(const Grid<float>& f, int axis, float* out);
// SpectrumD(f).hessian_at on the three middle layers (index n / 2 of axis 0, 1, 2 in turn), every cell of each in the
// order of the other two axes: one pass over the grid, then transforms of planes.
std::vector<double> hessian_on_middle_layers(const Grid<float>& f);

}  // namespace lamina
