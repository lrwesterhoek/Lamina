// What a figure grid or a nested zoom is asked for by: its panels, each an output, a field and how it is drawn, and the
// slice they share; and an output's run and a value in words.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_view.h"
#include "explore_void_draw.h"
#include "../analysis/explore/vector_field.h"
#include "explore_canvas_strokes.h"

namespace lamina::app {

using GridColours = std::optional<std::pair<double, double>>;

struct GridHires {                     // a panel on the map's slice stack: its menu data and cell along the axis
    std::string data;
    int64_t k = 0;
};
// a nested zoom square's evaluation of one panel's field: its plane (n0 x n1, rows along the first plane axis), the
// region it covers (Mpc and fractions of the box) and how it was made
struct GridEvaluated {
    mutable std::vector<double> plane;
    mutable std::shared_ptr<const explore::VectorField> vectors;     // (a panel of vectors: them, 'plane' their length)
    // both taken out of the square's values by the first that asks for them (found(), on the thread that draws)
    mutable std::function<void(const GridEvaluated&)> take;
    mutable std::once_flag taken;
    const GridEvaluated& found() const {
        std::call_once(taken, [this] { std::exchange(take, nullptr)(*this); });
        return *this;
    }
    int64_t n0 = 0, n1 = 0;
    std::array<double, 4> ext{0, 1, 0, 1};
    explore::Square region{0, 1, 0, 1};
    std::string kind;                  // 'point' | 'exact'
};
struct GridZoom {                      // the request's nested zoom
    std::vector<int> order;            // step k's cell
    std::vector<std::optional<explore::Square>> rel;   // step k's square of the panel before (nullopt: middle third)
    std::string kind = "view";         // view (magnified), point, exact
    int res = 4096;
    std::vector<explore::Square> regions;              // evaluated kinds: every step's region (fractions of the box)
};

// A panel with a place of its own: a square about a point, which may reach over a periodic box's edge
struct GridPlace {
    std::array<double, 3> centre{0, 0, 0};             // Mpc, in the box; along the slice's axis the slice's place
    double half = 0;                                   // half its side (Mpc); its cells are whole ones, the point in the middle one
    std::array<double, 3> frame{0, 0, 0};              // taken off a panel's vectors: the velocity they are seen from (their unit)
    int axis = -1;                                     // of its own slice (-1: the request's)
};
struct GridLevel {                                     // the line where another field has this value
    std::string field;
    double value = 0, width_pt = 0.6;
    std::array<double, 3> colour{1, 1, 1};
};

struct GridPanelSpec {
    std::shared_ptr<const explore::OutputSet> out;
    std::string field, component, cmap;
    bool vectors = false;                              // as arrows (vector_arrows.h; 'component': their length)
    bool log = false;
    double clip = 0;
    std::optional<GridHires> hires;                    // the map's slice stack (the map's own output, a field it holds)
    std::shared_ptr<const VoidLook> voids;             // its own catalogue's voids as drawn (null: none)
    std::shared_ptr<const GridEvaluated> evaluated;    // a nested zoom square's evaluation
    bool zoom_wait = false;                            // ... on its way
    int64_t thickness = 1;                             // the slab averaged along the axis, in its cells
    GridColours fixed;                                 // its colours' fixed range
    std::string name;                                  // what a preset calls it, before its label ('': nothing)
    std::optional<GridPlace> place;                    // (none: the request's)
    std::optional<GridLevel> level;                    // a line on it
    std::string title;                                 // ('': what the panels differ in)
    // the difference of 'out' from this output (log10 of the ratio, both smoothed by at least 'least_mpc'; of the number of
    // streams, in which of the two matter has folded), and the key its colours share with others' (none: by its output and field)
    std::shared_ptr<const explore::OutputSet> versus;
    double least_mpc = 0;
    std::string key;
    std::optional<double> smooth;                      // Mpc, in 3D (none: as the request's)
    std::optional<bool> lines;                         // contour lines (none: as the request's)
    std::shared_ptr<const explore::shapes::Shapes> ground;       // the density as this void table has it, smoothed
    std::string shows() const { return vectors ? explore::kVectors : component; }      // as the Component menu names it
    void streams_look() { cmap = "streams", log = false, fixed = explore::kStreamRange; }     // a flat colour for each count
};
struct GridRequest {
    uint64_t serial = 0;
    std::vector<std::optional<GridPanelSpec>> panels;
    int rows = 1, cols = 2, axis = 0, detail = 0;
    double position = 0, rel = 0.5;     // the map's slice: its place along the axis (Mpc), and as a fraction
    double smooth_mpc = 0;
    bool smooth3d = false, shared = true, merged = false, contours = false;
    std::string gradient = "stored", position_text;
    int64_t max_tile = 1024;
    bool enlarge = true;                // a small grid's tiles enlarged to >= 256 pixels (not in a full-resolution save: kFullVectorTile)
    std::optional<GridZoom> zoom;       // the nested zoom (panels in step order)
    std::optional<explore::Square> part;                // the figure grid: the part of the slice every panel shows
                                        // (fractions of the box; none: the whole slice)
    std::optional<double> at;           // the stack plane's place along the axis (Mpc) when the map shows a stack
    CanvasGeom geom;                    // the canvas it is for (empty: none, a saved figure)
    std::array<uint8_t, 3> ground{255, 255, 255};        // what is between the panels (a dark window's colour in one)
    // whole-cube colours: the range a panel's output has on the map (its plane's cell along the axis; true: that plane
    // found in the same pass), nullopt where there is none. Unset: the colours are the shown values'
    std::function<GridColours(const GridRequest&, const GridPanelSpec&, int64_t, bool)> cube_range;
    std::function<GridColours(const GridRequest&, const GridPanelSpec&)> cube_kept;    // ... when it is known already
    // the coarse copy that a panel is shown from while its plane (its cell along the axis) is read, when that takes long
    std::function<std::shared_ptr<const explore::OutputSet>(const GridRequest&, const GridPanelSpec&, int64_t)> coarse;
    // ... and the bytes that its plane and colours take from files now (nullopt: a pass over a whole grid)
    std::function<std::optional<int64_t>(const GridRequest&, const GridPanelSpec&, int64_t)> reads;
    // the map's place, for the slices beside it: its output, its cell along the axis, its slice stack's
    std::shared_ptr<const explore::OutputSet> current;
    int64_t index = 0, stack_k = 0;
    std::string stack;
    std::string title;                  // over the picture and the saved figure ('': the layout, the slice)
    std::function<void(GridRequest&)> prepare;           // the worker's first step: what the panels show that takes a file to know
    std::string stem;                   // the saved figure's file name says this of it ('': the layout, the slice)
    bool after_first = false;           // ... after its first panel's output (several outputs or fields), and the slice
    int axis_of(const GridPanelSpec& p) const { return p.place && p.place->axis >= 0 ? p.place->axis : axis; }
    double smoothing(const GridPanelSpec& p) const { return p.smooth.value_or(smooth_mpc); }
    bool in_3d(const GridPanelSpec& p) const { return p.smooth || smooth3d; }
    bool lined(const GridPanelSpec& p) const { return p.lines.value_or(contours); }
};

// the line under the picture: the place along its two axes, the cell ('': none) and the value there
std::string readout_text(char x, double at_x, char y, double at_y, bool box, const std::string& cell, const std::string& value);
std::string folder_name(const explore::OutputSet& o);
std::string run_name(const explore::OutputSet& o);       // its simulation's, else its folder's
std::string run_label(const explore::OutputSet& o);      // ... with the redshift: "TNG100-1-Dark · z = 0.00"
std::string value_text(double v, const std::string& field, const std::string& component, int dim, bool log);
// the cell of a panel's grid holding the map's place, or its relative place when the place lies outside
// that panel's box
int64_t grid_index(const explore::OutputSet& o, int axis, double position, double rel);
std::string when(const explore::OutputSet& o);           // its redshift, else what its title says after the run

}  // namespace lamina::app
