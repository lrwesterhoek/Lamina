// A map of the Explore tab in words: its field, its place, its title, the label of its colour bar; and where it lies in the box.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "../analysis/explore/explore_data.h"
#include "explore_map.h"

namespace lamina::app {

// the on-screen colour bar of a log map shows rho/rho-bar values on a log axis, so its label says 'log scale' (a saved
// figure's bar shows log10 values under 'log10 ...', the contour labels match it)
std::string screen_bar_label(const std::string& bar, bool log);

// a place along an axis: 'z = 55.52 Mpc'
std::string at_text(int axis, double at, const char* unit);

// a slab of k of the m cells along an axis around the grid's cell 'index': 'x = 16.41–18.05 Mpc'
std::string slab_text(const explore::OutputSet& o, int64_t m, int axis, int64_t index, int64_t k);

// the family of the map's derivatives. A zoom: a phase-space output's the stream average,
// but the mean field in an exact zoom of an output that stored it
std::string map_family(const MapResult& r);

// the map's field label and its colour bar's (as drawn() sets them)
std::pair<std::string, std::string> map_labels(const MapResult& r);

// the cells a map's slab counts in: a comparison's are the coarser grid's
int64_t slab_grid(const MapResult& r);

// ... and how many it takes: a zoom's as it was computed
int64_t slab_cells(const MapResult& r);

// the centre of the grid's cell that a 3D map's slice (or its slice 'index') is, along its axis (a comparison's: the
// coarser grid's cell)
double slice_centre(const MapResult& r, std::optional<int64_t> index = {});

// the slice's place as the title says it ('z = 55.52 Mpc'; a hi-res plane's own; a slab's range; '' in 2D)
std::string map_where(const MapResult& r);

// a map's title, the same on screen (html: what it shows in bold) and on a saved figure
std::string map_title(const MapResult& r, bool html);

// the part of its plane a map shows, rows then columns: a zoom's region, a hi-res plane's own extent, else the whole box
struct MapExtent {
    std::array<int, 2> rest{0, 1};
    std::array<double, 2> corner{0, 0}, length{1, 1};
    std::array<double, 4> ext() const { return {corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]}; }
};

MapExtent box_extent(const MapResult& r);
MapExtent map_extent(const MapResult& r);

}  // namespace lamina::app
