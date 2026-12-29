// The mean-field velocity derivatives (divergence, shear, vorticity, gradient) on planes and for every cell, from the
// velocity grid.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cube_cache.h"
#include "explore_data.h"
#include "explore_view.h"

namespace lamina::explore {

// g[..., a, b] = dv_a / dx_b on a plane (rows x cols x 3 x 3, raw u-units per Mpc), found
// spectrally with the Nyquist mode zeroed, in one pass over the velocity grid
std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index);
// the mean-field 'name' from such a gradient, rounded to the grid's precision as the cube's would be:
// its components last
std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes);
// several planes along one axis in one pass (kept as mean_field_gradient_plane keeps them)
std::vector<std::vector<double>> mean_field_gradient_planes(const OutputSet& o, int axis, const std::vector<int64_t>& indices);
// The mean-field velocity gradient of these planes along 'axis' found ahead (in as few passes over the velocity grid
// as the cube budget allows) and kept for the slice() / map_plane() of a mean-field derivative that follows; no-op
// without a velocity grid in a 3D box
void prefetch_mean_field(const OutputSet& o, int axis, const std::vector<int64_t>& indices);
// A mean-field derivative's values for every cell, made ahead from the velocity grid in memory (derived_cube.h) and
// kept in the cube cache's budget: every plane, range and average of its map is then read off them. False: they do not
// fit, or 'go_on' (asked now and then) stopped it; the planes are then found one by one
bool prefetch_derived(const OutputSet& o, const std::string& name, const std::string& component,
                      const std::string& gradient = "stored", const std::function<bool()>& go_on = {});
bool derived_kept(const OutputSet& o, const std::string& name, const std::string& component,
                  const std::string& gradient = "stored");      // they are kept

// ---- for the parts that read grids
namespace grids {

using RawDoubles = std::vector<double, UninitAlloc<double>>;       // (a plane's gradient is 75 MB at 1024^2)
using Gradient = std::shared_ptr<const RawDoubles>;
// a plane normal to 'axis' at 'index'; 'range' a colour range's (kept apart from a map's planes)
struct PlaneAt {
    int axis = 0;
    int64_t index = 0;
    bool range = false;
    bool operator==(const PlaneAt& o) const { return axis == o.axis && index == o.index; }
};
// mean_field_gradient_plane for several planes: the kept ones as kept (either store), the rest found in one pass and
// kept, each in its store: a map's planes within the largest of kMfPlaneBytes, two planes and a quarter of the cube
// budget (room for the planes made ahead while scrolling), the colour range's while all of a pass's fit a quarter of the
// cube budget (else none: a range that cannot be kept whole would need its pass again anyway)
std::vector<Gradient> gradient_planes(const OutputSet& o, const std::vector<PlaneAt>& at);
// the velocity's gradient on this plane is kept (gradient_planes): any derivative's plane is a few ms from it
bool gradient_kept(const OutputSet& o, int axis, int64_t index);
// a mean-field derivative's values on a plane from its velocity gradient there
std::vector<double> mean_values(const OutputSet& o, const std::string& name, const RawDoubles& g);
// the grid 'lamina meanfield' wrote of a mean-field derivative, when it did
std::optional<FieldFile> written_mean_field(const OutputSet& o, const std::string& name);
// the grid file whose cells a map shows: the field as stored, or the mean-field derivative as written; none for one
// found from the velocity
std::optional<FieldFile> source_file(const OutputSet& o, const std::string& name, const std::string& gradient);
// how many planes of a grid file are read at a time: 256 MB of them, and 16 at most
size_t planes_at_once(const OutputSet& o, const FieldFile& f);
// is the shown component of a mean-field derivative made of derivatives within the planes normal to 'axis' alone (the
// vorticity along their normal, a component of the gradient)? Those planes need the velocity on them, no pass over it
bool within_planes(const std::string& name, const std::string& component, int axis);
// ... the map's values on them
std::vector<Plane> planes_within(const OutputSet& o, const std::string& name, const std::string& component, int axis,
                                 const std::vector<int64_t>& indices);
// The derivative's cube when it is kept (a map does not wait for one: its planes take a pass over the velocity grid of
// about the memory's speed). 'make': made now when it fits beside the grids kept, for work ahead of the user, whose
// planes to come are then read off it; null when it does not fit, was stopped or another thread is making it
std::shared_ptr<const CompCube> derived_values(const OutputSet& o, const std::string& name, const std::string& component,
                                               bool make = false, const std::function<bool()>& go_on = {});
// the cube cache's (under its lock): the kept gradients' bytes; let go of all of them
int64_t gradient_bytes_locked();
void drop_gradients_locked();

}  // namespace grids

}  // namespace lamina::explore
