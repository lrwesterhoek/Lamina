// The picture of a figure grid or a nested zoom: its panels coloured on one range per quantity and put side by side, with
// their labels, contour lines, arrows, voids and the zoom's squares; and what a saved figure draws of each.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_voids.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_grid_planes.h"
#include "explore_grid_request.h"

namespace lamina::app {

struct GridPanelInfo {                  // per panel shown (tests, the readout)
    std::string root, field, component;
    int64_t index = 0, n = 0;
    double lo = 0, hi = 1;
    bool log = false;
    bool hires = false;                 // on the map's slice stack
    int64_t thickness = 1;              // its slab's cells
    int64_t n0 = 0, n1 = 0;             // its plane's cells (after a zoom's crop)
    int voids = 0;                      // outlines drawn (circles, ellipses, dashed)
    int step = -1;                      // a nested zoom's step
    std::string zoom_shown;             // point, exact, magnified, pending ('' the plain crop)
    std::string stand_in;               // its plane is still being read: 'coarse' (its coarse copy's shown), 'before' (the
                                        // plane its cell showed before); '' its own
    bool range_waits = false;                   // its cube's range is still being read: drawn in its slice's
    std::optional<explore::Square> region;            // the part shown (fractions of the box; the figure grid's none: all)
    std::optional<std::array<int64_t, 4>> cells;      // ... its crop of the panel's plane (none: evaluated or sampled)
    std::optional<GridPlace> place;     // its own place, its cells then counted on over a periodic box's edge
    int level_lines = 0;                // the pieces of its line of another field
    std::string versus;                 // a difference panel's other output
};
struct GridSavePanel {                 // what a saved figure draws of one panel (explore_save)
    std::shared_ptr<const std::vector<double>> plane;   // as drawn: n0 x n1, rows along the first plane axis
    std::vector<double> values() const; // [iy, ix] from the bottom, n1 x n0
    int64_t n0 = 0, n1 = 0, n = 0;
    double lo = 0, hi = 1;
    bool log = false, box = false;
    int dim = 3;
    std::string cmap, title, label, quantity, bar_label, bar_label_merged;
    std::array<double, 4> ext{0, 1, 0, 1};          // the panel's extent (Mpc, cells without a box)
    std::array<double, 2> corner{0, 0}, length{1, 1};
    std::array<double, 2> origin{0, 0};             // the place of 'ext''s 0 (a panel with a place: its axes count from it)
    std::array<std::string, 2> names{"x", "y"};
    std::optional<double> hubble;
    size_t contours_begin = 0, contours_end = 0;    // its contour layers in GridResult::contours
    int vectors = -1;                               // its arrows in GridResult::vectors
    std::optional<explore::Overlay> voids;          // its voids in the panel's own pixels (1 per Mpc of the extent)
    double void_line = 1;                           // ... their lines (GridPanelSpec's)
    bool void_dark = false;
    int step = -1;                                  // a nested zoom's step
    std::string zoom_shown;
    explore::Square region{0, 1, 0, 1};
    std::vector<double> levels;                     // their levels (the bar's units; NaN: another field's)
    std::vector<ContourLabel> labels;               // their labels (picture pixels; only the saved figure draws them)
    int x0 = 0, y0 = 0;                             // its tile's top-left corner in the picture
    // the plane it is a part of: its cells and extent along both axes (none: a square evaluated), its cell along the axis
    std::array<int64_t, 2> of_n{0, 0};
    std::array<double, 4> of_ext{0, 1, 0, 1};
    int64_t index = 0;
    bool hires = false;                             // ... a slice stack's
    std::string strokes_key;                        // what its contour layers are made from
};
struct GridResult {
    GridRequest req;
    std::vector<uint8_t> rgb;
    int w = 0, h = 0, tile = 0, tile_h = 0, gap = 0, shown = 0;    // (a tile is tile x tile_h pixels)
    std::vector<PanelLabel> labels;
    std::vector<std::optional<GridPanelInfo>> panels;
    // one quantity in every panel (and one range), or a key that several share: its colour bar
    bool bar = false;
    std::string bar_cmap, bar_label, bar_key;
    double bar_lo = 0, bar_hi = 1;
    bool bar_log = false;
    int64_t bar_nodata = 0;
    std::vector<ContourLayer> contours;
    std::vector<ArrowLayer> vectors;                // the panels of vectors' arrows, each clipped to its tile
    std::vector<std::optional<GridSavePanel>> save;   // per panel, for a saved picture
    std::string save_title;                         // the saved figure's title
    VoidLayer voids;                                // every panel's voids over the picture, each clipped to its tile
    std::optional<explore::ZoomLinks> links;        // the nested zoom's squares and lines (and the tiles: drags)
    std::vector<explore::ZoomPair> pairs;           // ... the squares per pair of panels (the saved figure)
    std::string error;
    bool lines_pending = false;                     // shown while its contour lines are made, or its colours found
    CanvasPrep prep;                                // what the canvas shows, made by the worker for its size
    int traced = 0, stroked = 0;                    // the panels whose contour lines were followed, drawn anew (tests)
};
constexpr int64_t kFullVectorTile = 1024;      // a full-resolution save with panels of vectors, or with places of their own: its tiles at least this wide
// the grid's picture (runs on a worker thread; throws on a file that cannot be read)
// 'before_lines' gets the picture without its contour lines when some panel's are to be made
// (raised 'newer': left without them, lines_pending)
GridResult make_grid(const GridRequest& q, const std::function<void(const GridResult&)>& before_lines = {},
                     const std::atomic<bool>* newer = nullptr);
// the picture of these panels ('found': one per panel of the request)
GridResult draw_grid(const GridRequest& q, const std::vector<FoundPanel>& found,
                     const std::function<void(const GridResult&)>& before_lines, const std::atomic<bool>* newer);

}  // namespace lamina::app
