// One plane of a run's grids as the Explore map shows it (no Qt): the
// component of a stored grid's plane in peculiar km/s, the exact fold flag, a mean-field velocity derivative, the 2D and 3D
// smoothing, the means over cells and the whole cube's colour range.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "explore_data.h"
#include "explore_view.h"

namespace lamina::explore {

// what the Component menu offers for a field: components(), a caustic class's parts with the flags the middle x-plane has
std::vector<std::string> shown_components(const OutputSet& o, const std::string& name);
// ... of a map: a vector field's vectors first
std::vector<std::string> map_components(const OutputSet& o, const std::string& name);
// One plane of a field as the map shows it: rows = the first remaining axis (a 2D grid: the whole grid, rows = x)
Plane slice(const OutputSet& o, const std::string& name, int axis = 2, std::optional<int64_t> index = std::nullopt,
            const std::string& component = "norm", const std::string& gradient = "stored");
// slice() of each of 'indices' along one axis; a mean-field derivative's planes found in one pass over the velocity
// grid (as many at a time as a quarter of the cube budget holds), with the numbers slice() gives. 'range': the planes
// of a colour range (kept apart from a map's); 'also' (axis, index): a map's plane found in the first pass too and
// kept for the map_plane that follows (a mean-field derivative's map and its range read the velocity grid once)
std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component = "norm", const std::string& gradient = "stored",
                          bool range = false, std::optional<std::pair<int, int64_t>> also = std::nullopt);
// ... smoothed in 2D, or with 'smooth3d' the plane of the cube smoothed in 3D; the smoothing wraps
// at the edges of a whole periodic box (OutputSet::wraps) and mirrors elsewhere; 'wrap' overrides that
Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient = "stored", double smooth = 0.0, bool smooth3d = false,
                std::optional<bool> wrap = std::nullopt);
// ---- planes averaged over cells (slab maps, compare across resolutions)
// whether a map can be averaged over cells: not a class map or a set of flags (the fold and caustic flags, the
// hidden-streams bit); '' when it can, else why not
std::string average_why_not(const std::string& name);
// a mean over cells of 'name' is the matter's: weighted by the density beside it (a velocity, also PS-DTFE's density-weighted one)
bool mass_weighted(const OutputSet& o, const std::string& name);
// The mean over planes i0 .. i0+k-1 along 'axis' (wrapped on a periodic box; elsewhere the window moved inside it)
// and over f x f blocks in the plane: rows and columns n / f. A velocity (its components and norm) is averaged by
// mass where the density grid is beside it (sum rho v / sum rho, the norm of that mean); everything else by volume.
Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient = "stored",
                     std::optional<bool> wrap = std::nullopt);
// a slab map: 'thickness' cells centred on the plane 'index' (thickness 1: slice())
Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient = "stored",
                 std::optional<bool> wrap = std::nullopt);
// ... at each of 'indices', for a colour range: the planes read for them are not kept among the maps' own
std::vector<Plane> slab_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                               int64_t thickness, const std::string& component, const std::string& gradient = "stored");
// The plane of a finer output averaged onto a coarser one's cells: the coarse cell 'index' along 'axis' covers the
// fine planes index*f .. index*f+f-1 (f = o.n / coarse_n, a whole number); a slab: 'thickness' coarse cells, slab_plane's
Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient = "stored", int64_t thickness = 1,
                    std::optional<bool> wrap = std::nullopt);
// ... of two outputs that are compared, read and averaged at the same time (matched_plane of each)
std::pair<Plane, Plane> matched_planes(const OutputSet& a, const OutputSet& b, int64_t coarse_n, const std::string& name, int axis,
                                       int64_t index, const std::string& component, const std::string& gradient = "stored",
                                       int64_t thickness = 1, std::optional<bool> wrap = std::nullopt);
// two outputs whose maps can be differenced once the finer is averaged onto the coarser: the same box (corners), the
// same field and components, one grid size a whole multiple of the other (equal sizes too)
bool comparable_across(const OutputSet& a, const OutputSet& b, const std::string& name);
// The colour range of a field over the whole cube (the same colours on every slice): the range of
// 'planes' x-planes spread evenly through it (a 2D grid: its plane), as value_range takes it
std::pair<double, double> cube_range(const OutputSet& o, const std::string& name, const std::string& component,
                                     const std::string& gradient, bool log, double clip_lo = 1.0,
                                     double clip_hi = 99.0, bool symmetric = false, bool nodata = true,
                                     int planes = 16);
std::vector<int64_t> range_planes(int64_t n, int planes);   // the planes it reads

// the files a map of 'name' reads
std::vector<std::string> source_files(const OutputSet& o, const std::string& name, const std::string& gradient = "stored");

// ---- for vector_field.cc
namespace grids {
// two components of one slice, off one reading of it
std::array<Plane, 2> two_slices(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                const std::array<std::string, 2>& components, const std::string& gradient);
// planes i0 .. i0+k-1 (mod n) and f x f blocks, by volume
Plane volume_average(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient);
// the mass W of averaged_plane's blocks (k planes from i0 on, f x f cells) and the sums M of mass times the field: of a vector
// the components wanted, of one value a cell M[0]
struct MassSums {
    std::vector<double> W, M[3];
};
MassSums mass_sums(const OutputSet& o, const std::string& name, const std::string& component, int axis, int64_t i0, int64_t k,
                   int64_t f, const std::vector<int>& wanted);
}  // namespace grids

}  // namespace lamina::explore
