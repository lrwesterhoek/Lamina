// How a catalogue's voids are drawn on a flat map: each in its own shape, as its whole basin or as an ellipsoid; one colour
// or shaded by a property; with arrows along the axes of their shape or of how their matter moves. The same on the
// screen, on a figure grid's panels and in a saved figure.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <QPainter>
#include <QRectF>
#include <QTransform>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/void_shapes.h"
#include "explore_layers.h"
#include "slice_geom.h"

namespace lamina::app {

// what the voids of a catalogue look like
struct VoidLook {
    // out to half its depth; wall to wall; fitted around its centre (fitted_scale)
    enum class As { shape, basin, ellipsoid };
    enum class Arrows { none, axes, flow };            // its shape's axes; how its matter moves along the axes of that
    using By = explore::shapes::By;
    std::shared_ptr<const explore::VoidCatalogue> cat;
    std::shared_ptr<const explore::shapes::Shapes> shapes;                 // (null: not there,
    bool coming = false;                                                   // ... yet: nothing but the centres is drawn)
    std::shared_ptr<const std::vector<explore::Mat3>> flow;                // of every void, km/s/Mpc (null: not there)
    std::vector<int64_t> rows;                         // the voids drawn
    As as = As::shape;
    Arrows arrows = Arrows::none;
    By by = By::none;
    std::optional<int64_t> chosen;                     // drawn as the void chosen
    // found from these (prepare): each void's size (Mpc) and value, the shading's colours, how long an arrow is (Mpc per km/s)
    std::vector<double> radius, value;
    explore::shapes::Scale scale;
    double per_speed = 0;
    std::vector<double> fitted;                        // fitted_scale
    void prepare();
    explore::Mat3 fit(int64_t k) const;                // its ellipsoid as drawn: DrawnEllipsoids::M, and the half axes
    explore::Vec3 semi(int64_t k) const;
};
// What a void's ellipsoid is drawn times: the fit gives its axis ratios and directions, the void's own shape its volume (the
// fits reach far into each other). 1 where the shapes cannot be had: as large as the fit
std::vector<double> fitted_scale(const explore::VoidCatalogue& c, const explore::shapes::Shapes* s);
// a void's size as it is drawn: the radius of a sphere of its volume, in Mpc (NaN: none); what that is called
std::vector<double> void_sizes(const explore::VoidCatalogue& c, const explore::shapes::Shapes* s, VoidLook::As as);
std::string size_name(const VoidLook& v);
// the voids that can be drawn as v.as says, of every size
std::vector<bool> drawable(const VoidLook& v);
// the size from which on a slice cuts so many of them, about (infinite: there are none)
double least_size(const VoidLook& v, double cut);

// a few voids alone, the first of them chosen: their own shapes ('only': a row each), or where those are not known (null)
// spheres of their radii about their centres
struct LoneVoid {
    explore::Vec3 centre{0, 0, 0};
    double radius = 0, delta = 0;
};
std::shared_ptr<const VoidLook> lone_voids(const explore::OutputSet& o, const std::vector<LoneVoid>& voids, std::shared_ptr<const explore::shapes::Shapes> only);
std::shared_ptr<const VoidLook> lone_void(const explore::OutputSet& o, const explore::Vec3& centre, double radius, double delta,
                                          std::shared_ptr<const explore::shapes::Shapes> only);
// the voids of a table's shapes (each a row of its own), all of them
std::shared_ptr<const VoidLook> table_voids(const explore::OutputSet& o, std::shared_ptr<const explore::shapes::Shapes> all);

// what a map shows of them
struct VoidsOnMap {
    VoidLayer layer;
    std::vector<explore::shapes::Piece> pieces;
    std::vector<explore::Ellipse> ellipses;
    std::vector<explore::Mark> marks;                  // the centres on the map's own layer
    std::optional<int64_t> at(double x, double y, double reach) const;       // the void there; else the centre within reach
    std::vector<int64_t> rows() const;                 // the voids in it
    bool empty() const { return layer.shapes.empty() && marks.empty(); }
};
// 'light': the map is light where it is empty. In the picture's pixels (g.n0 x g.n1)
VoidsOnMap voids_on(const VoidLook& v, const SliceGeom& g, bool light);
// what the shading is
VoidLayer::Key shade_key(const VoidLook& v);
// the looks of a figure's panels on one scale: the same colours and arrows mean the same in all of them
void one_scale(std::vector<std::shared_ptr<const VoidLook>*> looks);
// ... as the void chosen, over the others
VoidLayer chosen_void(const VoidLayer& of, int64_t k);
// a tile's of a larger picture, clipped to it
void add_tile(VoidLayer& to, VoidLayer tile, const QRectF& at);

// ---- painting
struct VoidPaint {
    QTransform to;                                     // picture pixels to the painter's units
    QRectF seen;                                       // the part of the painter's plane that shows
    double unit = 1;                                   // a line's width: a pixel of the screen, a point of a figure
    bool bands = true;                                 // darker towards their edges (not in an SVG, which cannot clip)
};
// their tints, which lie under the contour and flow lines; then their edges and arrows, over them
void paint_void_tints(QPainter& p, const VoidLayer& v, const VoidPaint& at);
void paint_void_edges(QPainter& p, const VoidLayer& v, const VoidPaint& at);
void paint_void_lines(QPainter& p, const VoidLayer& v, const VoidPaint& at);         // their edges alone, one thin line each
void paint_void_shapes(QPainter& p, const VoidLayer& v, const VoidPaint& at);      // all of it
// what their shading and arrows mean, in the top-right corner of the map t ('top' below its top edge) or of its tiles
void paint_void_keys(QPainter& p, const VoidLayer& v, const QRectF& t, const QTransform& to, double top);
// the arrow of a key where a picture pixel is 'scale' units and what shows is so wide: a round speed's (a shorter one where it is
// magnified), its length and its words
std::pair<double, QString> key_arrow(const VoidLayer::Key& k, double scale, double width);
// an arrow with dark or light edges, 'unit' as above
void paint_void_arrow(QPainter& p, const QPointF& from, const QPointF& to, bool both, bool light, double unit);

// ---- in a saved figure's description: places through 'to'
boost::json::object void_layer_json(const VoidLayer& v, const QTransform& to);
VoidLayer void_layer_of(const boost::json::object& j);

}  // namespace lamina::app
