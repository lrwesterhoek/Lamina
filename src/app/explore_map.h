// A map of the Explore tab: its values, its picture and its contour lines, made from a MapRequest on any thread.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QImage>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/vector_field.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_map_request.h"
#include "explore_zoom_ui.h"

namespace lamina::app {

constexpr int64_t kStackPreviewSide = 1024;

// the density that a map's colours take their brightness from (light_of)
struct MapLight {
    explore::Plane rho;                      // on the map's own cells
    double lo = 0, hi = 1;              // log10 of it: the darkest, the brightest
    std::string from;                   // its files, as they were then
    bool for_now = false;               // from dark to light by a range at hand: the whole cube's is being found (provisional_first)
    double at(size_t k, double floor) const { return explore::lightness(rho.v[k], lo, hi, floor); }
};

// a map in three parts: its values, which it keeps in other colours (map_recoloured); its picture, which it keeps with other
// contour lines or in another part of the view (map_again); and what is made for one request. What is large in the first two
// never changes once it is made, and the maps made from one another share it
struct MapValues {
    std::shared_ptr<const explore::Plane> plane;             // n0 x n1 (rows: the first remaining axis)
    std::shared_ptr<const explore::VectorField> vectors;     // a map of vectors: them ('plane': their length)
    std::shared_ptr<const MapLight> light;      // (kept with the tick off too: on again costs no plane)
    bool compared = false;
    double cell = 1;                    // the plane's cell side (Mpc, or cells without a box): its rows'
    double cell1 = 0;                   // ... its columns' (0: as the rows')
    std::string shown_field;            // the field drawn (a zoom without the field asked for: density)
    std::optional<explore::HiresGeom> hires; // a hi-res plane's geometry (its own frame, cells, title)
    std::string read_from;              // the grid files the plane was read from, as they were then (sources_of)
    std::string note;                   // said under the map (a refusal's reason, a slab's)
};

struct MapPicture : MapValues {
    std::shared_ptr<const std::vector<uint8_t>> rgb;    // the picture: plane.T[::-1]
    int w = 0, h = 0;
    double lo = 0, hi = 1;
    int64_t nodata = 0;
    bool cube_range = false;
    std::string range_note;             // where the colours come from when not the plane's own
    bool for_now = false;               // in its own colours because the smoothed cube was gone: not kept
    bool log_scale = false, sym = false;    // the colour scale the contour levels follow
    double light_floor() const { return sym ? explore::kLightFloorSigned : explore::kLightFloor; }    // (the brightness of an empty cell)
};

struct MapResult : MapPicture {
    MapRequest req;
    bool lit() const { return req.light && light; }
    // drawn first with this plane's own colours while the whole cube's range (a pass over the velocity grid) is found
    // in the background (provisional_first); the map is drawn again once it is known
    bool provisional = false;
    std::string arrows_from;            // the files its arrows were read from (arrow_sources)
    std::optional<explore::Arrows> arrows;
    std::atomic<bool> arrows_pending{false};            // still to come: their planes take a long read (ArrowWorker)
    ArrowLayer vector_arrows;                           // a map of vectors: the arrows of the part shown
    std::optional<explore::contours::MapLines> lines;
    std::vector<ContourLayer> layers;   // the contour lines: per level a path in image pixels, its colour, width, dash
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;       // the levels on the colour bar
    CanvasPrep prep;                    // the picture shrunk and the contours stroked for the canvas asking
    // the contour lines asked for but still being traced (the map is drawn first: MapWorker); add_contours fills them
    std::atomic<bool> contours_pending{false};
};

// a map's contour lines, made apart from it (trace_contours) and put into it on the screen's thread (apply)
struct ContourPart {
    std::optional<explore::contours::MapLines> lines;
    std::vector<ContourLayer> layers;
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;
    QImage stroked;
    ContourKey key;
    bool coarse = false;                // a quick first look (kQuickSide): the lines at the screen's detail still come
    void apply(MapResult& r) {
        r.lines = std::move(lines);
        r.layers = std::move(layers);
        r.labels = std::move(labels);
        r.marks = std::move(marks);
        if (!stroked.isNull()) r.prep.key = key, r.prep.contours = std::move(stroked);
        if (!coarse) r.contours_pending = false;
    }
};

// a map's lines first traced on at most this many blocks a side when that is
// at most a quarter of the cells the screen's detail traces: shown within a few tens of ms, the full lines after
constexpr int64_t kQuickSide = 256;

bool quick_lines_first(const MapResult& r, const MapRequest& q);
bool light_current(const MapResult& o, const MapRequest& q);

// the map 'o' can be drawn again as 'q' off the values it was made from (map_redone)
bool redoable(const MapResult& o, const MapRequest& q);

// a map made before for the same map (same_map), its contour lines left out: the request's own lines are traced
// afresh (contours switched on, another part shown) or none drawn (off) without making the map again. Reads only what
// the screen's thread never changes in a shown map (ContourPart::apply writes the lines, the stroked layer)
std::shared_ptr<MapResult> map_again(const MapResult& o, const MapRequest& q);

// the map of a request; with_contours false: its contour lines left out (add_contours makes them afterwards);
// null: 'halt' was raised meanwhile (a plane made ahead that nobody will ask for any more)
std::shared_ptr<MapResult> make_map(const MapRequest& q, bool with_contours = true,
                                    const std::atomic<bool>* halt = nullptr);

// a class is drawn in its own colours: no other, no log scale, range or smoothing (a comparison's range stays)
template <class Request>
void class_look(Request& q, bool compared) {
    if (explore::stream_bands(q.field, q.cmap, q.log) && !compared) q.fixed = explore::kStreamRange;       // (one colour for each count)
    const std::string cmap = explore::class_cmap(q.field, q.component, q.out->dim);
    if (cmap.empty()) return;
    q.cmap = cmap, q.log = q.symmetric = q.contours = q.smooth3d = false, q.smooth_mpc = 0;
    if (!compared) q.fixed = explore::named_colours(cmap)->range();
}

// it shows classes or flags, each with its name
bool names_shown(const MapResult& r);

// the colour map a map is drawn in
std::string map_colours(const MapResult& r);

// a map that is light where it is empty (greys): what is drawn over it is dark over a light edge
bool light_ground(const MapResult& r);

// The contour lines of a map made by make_map: traced, as image-pixel paths, their labels and colour-bar marks, and
// stroked for the canvas (nullopt: a cancel raised meanwhile, a newer map asked for). Reads the map only.
std::optional<ContourPart> trace_contours(const MapResult& r, const MapRequest& q, const std::atomic<bool>* cancel = nullptr,
                                          int64_t max_side = 0);

// a map made from one drawn before off the same plane (same_plane): as it was with its own lines, or in its colours
// (null: 'halt' was raised meanwhile)
std::shared_ptr<MapResult> map_redone(const MapResult& o, const MapRequest& q, bool with_contours = true,
                                      const std::atomic<bool>* halt = nullptr);

// part(address, bytes) for each part of a map that others may share with it
template <class F>
void shared_parts(const MapPicture& r, F&& part) {
    part(r.plane.get(), int64_t(r.plane->v.size() * 8));
    part(r.rgb.get(), int64_t(r.rgb->size()));
    if (r.vectors) part(r.vectors.get(), int64_t(r.vectors->u.size() + r.vectors->v.size() + r.vectors->w.size()) * 4);
    if (r.light) part(r.light.get(), int64_t(r.light->rho.v.size() * 8));
}

// the bytes a map holds: of its own, and with what it may share
int64_t own_bytes(const MapResult& r);

int64_t bytes_of(const MapResult& r);

// a map's colours, for a zoom of it (provisional ones are no range's)
ZoomColours colours_of(const MapResult& r);

std::string pic_key(const MapResult& r);

}  // namespace lamina::app
