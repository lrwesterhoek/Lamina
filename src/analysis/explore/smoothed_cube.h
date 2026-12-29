// A field smoothed in 3D over the whole cube, as the void catalogue smooths it.
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cube_cache.h"
#include "explore_data.h"

namespace lamina::explore {

constexpr double kSmooth3dChunk = 32e6;
constexpr double kSmooth3dHeadroomGB = 4.0;
std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                          bool hires = false);   // '' when the map is a slice of a stored 3D grid, else why not
std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                         bool hires = false, double sigma = 0,     // ... and the memory: '' when it can be smoothed in 3D
                         int cubes = 1);                           // (2: the two components of a map of vectors)
// peak bytes beyond the grid's own copy in memory; 'sigma' the width in cells (0: the most of any width)
double smooth3d_need(const OutputSet& o, const std::string& name, double sigma = 0);
bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma);
int64_t drop_smoothed3d(const OutputSet* keep = nullptr);   // those of other outputs' files with 'keep'; bytes freed
// map_plane will not smooth this cube in 3D: what() is the sentence the view shows
struct Smooth3DRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace grids {
// the whole cube of a field's component in the map's units, smoothed in 3D, kept within the budget
Smooth smoothed3d(const OutputSet& o, const std::string& name, const std::string& component, double sigma);
}  // namespace grids

}  // namespace lamina::explore
