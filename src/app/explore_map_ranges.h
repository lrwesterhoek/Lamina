// The colour ranges of the Explore tab's maps: of the whole cube, kept between sessions, of a slice, of a part; what finding one takes, and
// when a map is drawn in colours for now until its range is there.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/explore_view.h"
#include "explore_map_request.h"

namespace lamina::app {

// what the whole cube's range of a map is kept by: its files as they are now, its field and look, a smoothing of 'sigma' cells
std::string range_key(const MapRequest& q, double sigma);

// ... at the map's own smoothing
std::string range_key(const MapRequest& q);

// the whole cube's range of the same map at the nearest other smoothing already found (a smoothing change's colours
// while its own range is found)
std::optional<std::pair<double, double>> nearest_cube_range(const MapRequest& q);

// the whole cube's range of a map's field when it was found already (a coarse preview takes the full map's colours)
std::optional<std::pair<double, double>> kept_cube_range(const MapRequest& q);

// the two components of a map of vectors
std::array<std::string, 2> vector_parts(int dim, int axis);

// the planes that a whole-cube range is found from, whatever its scale, clip and smoothing are
std::string range_planes_of(const MapRequest& q);

// the colour range of a map's field over the whole cube, kept or found here; 'also' (axis, index): a mean-field derivative's map plane found in the same pass over the velocity grid (kept for
// the map_plane after it)
std::pair<double, double> whole_cube_range(const MapRequest& q, double sigma,
                                           std::optional<std::pair<int, int64_t>> also = std::nullopt);

// the density's own map, whose whole cube's range the brightness of the map 'q' goes by, from dark to light (of a slab too
// thick to average at once: of its single planes)
MapRequest light_map(const MapRequest& q);

// what finding the whole cube's range of a map takes now (whole_cube_range): the planes it reads, unless they are kept
explore::MapCost range_cost(const MapRequest& q);

// what a map made now takes, all of it: its plane or slab (of a comparison both outputs') and its colours' range
explore::MapCost whole_cost(const MapRequest& q);

// no range could be found of the density that the brightness of 'q' goes by: not looked for again
void no_light(const MapRequest& q);

// the map whose range the brightness of 'q' takes (nullopt: no brightness, or its range is known): the density as the map
// has it, or not smoothed in 3D where there was no room for that cube (light_of)
std::optional<MapRequest> light_wanted(const MapRequest& q);

bool provisional_first(const MapRequest& q, std::optional<std::pair<double, double>>* colours = nullptr);

// what of the ranges found is kept in memory: whether this map's is there, and the bytes of their planes (fewer while a job runs)
bool range_known(const MapRequest& q, double sigma);

int64_t range_planes_held();
int64_t drop_range_planes();
void cap_range_planes(bool on);

// the range of the grid map's own plane (a zoom of it takes the map's colours)
std::pair<double, double> slice_range(const MapRequest& q, double sigma);

// the range of the part 'v' of a picture (fractions from its top left)
std::pair<double, double> part_range(const explore::Plane& p, const std::array<double, 4>& v, bool log, double clip, bool symmetric);

}  // namespace lamina::app
