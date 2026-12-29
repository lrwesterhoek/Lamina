// Explore's hi-res slices and slice stacks: the planes the "Hi-res slice" menu shows in place of the grid's slice.
//  - a point-evaluated plane: the '<root>.pts_*' outputs of a '--sample-points' run on a 'lamina plane' plane and its
//    JSON sidecar;
//  - a slice stack ('lamina stack': pointstack.h): a 3D grid of nu x nv x slices, shown along any axis -- its slices
//    along its own axis, a cut across them along the two others.
// A cut keeps its true cell shape (the canvas draws rectangular cells), the plane a run used is the one its record names, a
// sampling slab of several planes is averaged, and a plane wider than the screen limit is block-averaged with its partial edge
// blocks kept.
// Every plane is in the grid's orientation: rows along the first remaining axis (x before y before z).
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <stdexcept>

#include "explore_data.h"
#include "explore_view.h"
#include "../grids/pointstack.h"

namespace lamina::explore {

inline constexpr const char* kStackPrefix = "stack:";     // the menu's data of a stack: prefix + its folder
inline constexpr int64_t kHiresMaxSide = 4096;            // a wider plane is shown block-averaged to this many pixels
inline constexpr int64_t kStackPreviewSide = 1024;        // a stack plane's quick preview while it is made
inline constexpr int64_t kSlowColumn = int64_t(2) << 30;  // a cut at fixed u reading more without a column copy: refused
struct NoColumnCopy : std::runtime_error {                // ... with this
    using std::runtime_error::runtime_error;
};

// Where a hi-res plane lies and what it is (the sidecar's keys Explore reads: geometry, read-out, title, file names)
struct HiresGeom {
    int axis = 2;                         // the plane's normal
    std::array<int, 2> rest{0, 1};        // the plane's rows, columns axes (grid order)
    std::array<double, 2> e0{0, 1}, e1{0, 1};   // its extents along rest[0], rest[1] (Mpc)
    int64_t n0 = 0, n1 = 0;               // its cells before any block averaging
    double center = 0;                    // its place along 'axis' (Mpc)
    int factor = 1;                       // shown factor x factor-averaged
    // a point-evaluated plane
    std::string sidecar;
    int64_t planes = 1, supersample = 1;
    double thickness = 0;
    bool slab = false;                    // the mean over the sampling planes rather than the central one
    bool stale = false;                   // its points file is newer than the run's values
    // a stack's plane
    std::string stack;                    // "point" | "exact" ('': a point-evaluated plane)
    std::string stack_axis;
    int64_t slice = 0, slices = 0;        // its cell along 'axis', the stack's cells along it
    int64_t nu = 0, nv = 0;               // the title's sizes (the slice's (u, v), a cut's rows, cols)
    double spacing = 0;                   // the stack's slice spacing
    bool cut = false;                     // across the stack's slices
    std::array<double, 3> cell{0, 0, 0}; // a cut's cell sides: rows, columns, along 'axis' (Mpc)
    // the canvas's cell shape: a cell's height (along rest[1]) over its width (along rest[0]) on screen
    double aspect() const;
};

struct HiresPlane {
    Plane plane;                          // n0 x n1 in the grid's orientation (NaN: a stack's unwritten slices)
    HiresGeom geom;
};

// ---- point-evaluated planes
struct PtsEntry {
    std::string label, sidecar;
    bool named = false;                   // the plane the run's record names
    bool stale = false;
};
// the output's '<root>.pts_den' planes: the one the run's record names when it does (its points file newer than the values:
// stale); for a run without a record every sidecar whose geometry matches the file's size
std::vector<PtsEntry> find_pts_planes(const OutputSet& o);
std::optional<std::string> pts_points_file(const OutputSet& o);   // the run's '--sample-points' file
// The map's quantity on a point-evaluated plane: the dispersion as its trace sigma^2, the caustic as the fold flag, the
// velocity as a component or its norm; 'central': the middle sampling plane only, else a slab's mean over its planes
HiresPlane pts_plane(const OutputSet& o, const std::string& sidecar, const std::string& field,
                     const std::string& component, bool central = false, int64_t max_side = kHiresMaxSide);
std::vector<std::string> pts_fields(const OutputSet& o, const std::string& sidecar);   // Explore fields it holds
int64_t pts_planes_held();     // the bytes of the last planes read (in cubes_held)
int64_t drop_pts_planes();     // let go of them (drop_cubes does it); the bytes freed

// ---- slice stacks
bool is_stack(const std::string& data);
std::shared_ptr<const PointStack> open_stack(const std::string& data);   // kept while its sidecar is unchanged
std::string stack_kind(const PointStack& st);                 // 'exact stack' | 'point stack'
std::string stack_field_of(const std::string& field);         // Explore field -> the stack's ('' none)
std::vector<std::string> stack_explore_fields(const PointStack& st);
std::vector<std::string> stack_files(const std::string& data, const std::string& field);   // what a plane is read from
// the output's snapshot folders: its own, then the same snapshot's under each root (<root>/<family>/<sim>/snapdir_NNN
// or <root>/<sim>/snapdir_NNN)
std::vector<std::string> snapshot_dirs(const OutputSet& o, const std::vector<std::string>& roots = {});
// (label, menu data) of the stacks of a 3D output's snapshot
std::vector<std::pair<std::string, std::string>> stack_entries(const OutputSet& o,
                                                               const std::vector<std::string>& roots = {});
int stack_axis_of(const std::string& data);
int64_t stack_cells(const std::string& data, int axis);
double stack_position(const std::string& data, int64_t k, int axis);
int64_t stack_index_at(const std::string& data, double pos, int axis);
int64_t stack_grid_index(const OutputSet& o, const std::string& data, int64_t k, int axis);
int64_t stack_index_for(const OutputSet& o, const std::string& data, int64_t index, int axis);
double stack_fraction(const std::string& data, int64_t k, int axis);
HiresGeom stack_geom(const PointStack& st, int64_t k, int axis);
// A stack's plane k along 'axis': the map's quantity, a cut's unwritten slices NaN; throws with a sentence for the user when it
// cannot be made (an unwritten slice, a field it lacks, a slow column read)
HiresPlane stack_plane(const std::string& data, int64_t k, const std::string& field, const std::string& component,
                       int axis, int64_t max_side = kHiresMaxSide);
// a colour range for a stack's field (when the grid has no such field): its percentiles over up to 16
// written slices spread through it, each block-averaged to at most 512 pixels a side
std::optional<std::pair<double, double>> stack_range(const std::string& data, const std::string& field,
                                                     const std::string& component, bool log, double clip,
                                                     bool symmetric);

// ---- texts
// the title's place of a stack's plane or a hi-res slice: 'exact stack: z = 37.52 Mpc (slice 348 of 1024), ...'
std::string hires_where(const HiresGeom& g);
std::string hires_stem(const HiresGeom& g);      // its piece of a saved map's file name

}  // namespace lamina::explore
