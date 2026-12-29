// A vector field in a slice's plane: arrows of its means over blocks, and the map of vectors.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "explore_data.h"
#include "explore_view.h"

namespace lamina::explore {

// Arrows of a vector field on a plane in IMAGE coordinates: each block's
// velocity is its momentum over its mass (sum rho v / sum rho, with the density grid beside it; else the plain mean),
// and the lengths are scaled to the 95th percentile of the blocks' speeds (that speed is one block spacing long),
// capped at kArrowCap spacings, with a key: a round speed and its length, in the field's unit.
inline constexpr double kArrowPercentile = 95.0, kArrowCap = 1.5;
struct ArrowOptions {
    bool mass = true;                  // false: the plain block mean
    bool p95 = true;                   // false: scaled to the largest block speed
    std::optional<bool> wrap;          // the smoothing's edges (default: OutputSet::wraps)
    int64_t thickness = 1;             // the mean over slab_plane's planes, by mass for a velocity
    std::array<double, 3> motion{0, 0, 0};       // taken off the vectors, in the field's unit (a void's own)
    // ... another at every place (the plane's rows and columns, cells); nothing: no arrow there
    std::function<std::optional<std::array<double, 3>>(double, double)> motion_at;
};
struct Arrows {
    std::vector<double> x, y, dx, dy;          // block centres (image cells from the top-left), scaled vectors
    int64_t rows = 0, cols = 0;                // blocks along the plane's rows and columns
    std::vector<double> u, v, c0, c1;          // the block means (plane frame) and the block centres
    double spacing = 0, vmax = 0;
    int axes[2] = {0, 1};
    std::string weighting = "volume";          // "mass" | "volume"
    double ref = 0;                            // the speed drawn one spacing long (vmax with p95 off)
    double key_speed = 0, key_length = 0;      // the key: a round speed <= ref and its length in spacings
    int64_t capped = 0;                        // arrows shortened to kArrowCap spacings
};
std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis = 2,
                                  std::optional<int64_t> index = std::nullopt, int per_side = 32, double smooth = 0.0,
                                  const std::string& gradient = "stored", const ArrowOptions& opt = {});

// ---- a map of vectors: a vector field's part in the slice's plane, drawn as arrows in the colours of their speed
struct VectorField {
    int64_t n0 = 0, n1 = 0;
    std::vector<float> u, v;               // the components along the plane's rows' axis and its columns', a cell
    std::vector<float> w;                  // what a mean over cells weighs them with (a velocity: the density; or empty)
    Plane speed() const;                   // their length in every cell
};
VectorField vector_field(const Plane& u, const Plane& v, const Plane* weights = nullptr);
// ... of a grid's slice, or its mean over 'thickness' planes, smoothed by 'sigma' cells (in 3D: each component's cube, as
// map_plane's); 'along': other axes' components than those in the plane; nullopt: no vector field
std::optional<VectorField> vector_field(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                        double sigma = 0.0, const std::string& gradient = "stored", int64_t thickness = 1,
                                        std::optional<std::array<int, 2>> along = std::nullopt, bool smooth3d = false);
struct VectorBlocks {                      // its means over blocks of s0 x s1 cells
    int64_t s0 = 1, s1 = 1;
    std::vector<double> r, c;              // the blocks' centres (rows, columns; cells)
    std::vector<double> u, v, speed;
};
// the blocks that the plane's part (first row, last row + 1, first column, last column + 1) touches; a block without a
// finite value is left out
VectorBlocks vector_blocks(const VectorField& f, int64_t s0, int64_t s1, const std::array<int64_t, 4>& part);
// cells a block along a side of n cells of which the fraction 'shown' is on screen: about 'per_side' arrows across it
inline constexpr int kVectorsPerSide = 64;
int64_t vector_step(int64_t n, double shown = 1.0, int per_side = kVectorsPerSide);

}  // namespace lamina::explore
