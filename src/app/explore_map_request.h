// What a map of the Explore tab is asked for by (MapRequest), when two requests are the same, and the files its values come from.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_flow.h"
#include "explore_canvas_strokes.h"
#include "explore_zoom_ui.h"

namespace lamina::app {

struct MapRequest {
    uint64_t serial = 0;
    std::shared_ptr<const explore::OutputSet> out, other;      // other: the difference map's B
    std::string field, component, gradient = "stored", cmap = "viridis", compare_mode = "diff", range_mode = "cube";
    int axis = 0;
    int64_t index = 0, thickness = 1;
    double smooth_mpc = 0, clip = 0.0;
    bool smooth3d = false, log = false, symmetric = false, arrows = false, contours = false;
    bool vectors = false;                                 // the vectors in the slice's plane as arrows ('component': their length)
    bool light = false;                                   // the colours as bright as the density is high (MapLight)
    bool light_now = false;                               // ... from dark to light by a range at hand (provisional_first)
    std::optional<explore::flow::Frame> frame;                 // the void whose own motion is taken off the arrows' velocity
    explore::flow::Spheres voids;                         // ... or each of these its own, with arrows inside them alone
    std::optional<std::pair<double, double>> fixed;       // a fixed range in the bar's units
    int detail = explore::contours::kDetail;
    int64_t target = 1024;                                // the map's larger side on screen (device pixels)
    std::array<double, 4> view{0, 0, 1, 1};               // the canvas's view zoom (fractions of the picture)
    std::shared_ptr<const ZoomShot> zoom;                 // a zoom's region in place of the slice (explore_zoom_ui)
    std::array<double, 4> range_view{0, 0, 1, 1};         // range_mode 'zoom': the part of the picture it is of
    std::string hires;                                    // a hi-res plane's sidecar or a stack ('stack:' + folder)
    int64_t stack_index = -1;                             // ... the stack's cell along the axis ('index': the grid's)
    bool hires_central = false;                           // ... a slab file's middle plane only
    int64_t written = -1;                                 // ... the stack's slices written when asked (a cut changes)
    CanvasGeom geom;                                      // the canvas when asked: the picture is shrunk and the
                                                          // contours stroked for it here (empty: not)
    bool preview = false;                                 // a stack plane's quick preview (stack_preview)
    int64_t max_side = 0;                                 // ... block-averaged to this many pixels (0: kHiresMaxSide)
    std::optional<std::pair<double, double>> preview_range;   // ... the last stack map's colours
    bool late = false;                                    // (still not there after a moment: its coarse copy whatever was expected)
    std::shared_ptr<const explore::OutputSet> preview_of, preview_other;     // a grid map's coarse preview: the output(s) of the
                                                          // map it stands in for
    int64_t preview_index = 0, preview_thickness = 1;     // ... and that map's own plane and thickness (its cells)
    bool operator==(const MapRequest&) const = default;
};

// the two axes in a slice across this one
std::array<int, 2> rest_of(int axis);

// the slice of a cube smoothed in 3D (a width of 0 smooths nothing)
bool smoothed_cube(const MapRequest& q);

// what a map shows of its field, as the Component menu names it
std::string shown_as(const MapRequest& q);

// the files a map is read from (a mean over cells of some is weighted by the mass in them), as they are now ('' when one cannot
// be read)
std::string files_key(const MapRequest& q);

// what a map takes, as explore::quick_output asks for it
explore::MapAsk map_ask(const MapRequest& q);

// ... for its brightness
explore::MapAsk light_ask(const MapRequest& q);

// The identity of a map. Every field of a request tells it from others but those that a comparison or key below sets aside by
// name, so a field added to MapRequest counts by itself.
// Two requests for the same picture, contour lines aside (on/off, their detail): the map is made once
bool same_picture(const MapRequest& a, const MapRequest& b);

// ... with the same contour lines
bool same_drawing(const MapRequest& a, const MapRequest& b);

// ... the part of it shown and the canvas's size aside (the view zoomed or moved)
bool same_map(const MapRequest& a, const MapRequest& b);

// ... its colours, their brightness, range and arrows aside too: the two maps are made from one plane of values. (Not a single hi-res
// plane: whether its points file changed since is looked at each time)
bool same_plane(const MapRequest& a, const MapRequest& b);

// a request as text, for the keys of the maps kept: all its fields
std::string request_key(const MapRequest& q);

// the files a map's values come from, as they are now (a hi-res plane, a zoom: '', known by their own)
std::string sources_of(const MapRequest& q);

// the density files a map's brightness comes from, as they are now (a hi-res plane's, a zoom's: as sources_of)
std::string light_files(const MapRequest& q);

// a picture's frame: the view zoom's fractions carry over within it
std::string pic_key(const MapRequest& q);

}  // namespace lamina::app
