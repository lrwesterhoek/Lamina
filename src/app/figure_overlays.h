// What a saved figure draws over its map: contour lines, arrows, flow lines, voids, critical points, marks and their keys.
#pragma once

#include <functional>
#include <utility>
#include <vector>

#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPointF>
#include <QRect>
#include <QRectF>

#include <boost/json.hpp>

#include "figure_io.h"
#include "figure_panel.h"
#include "overlay_style.h"
#include "stroke_fill.h"

namespace lamina::app::save::drawing {

// what the panel draws over its map, laid out once in points and drawn by parts: in bands side by side (raster), or
// whole (vector). Each layer draws what crosses 'clip'.
// a part of the drawing: painted by a painter; a layer of nothing but strokes also gives them whole ('ppt': device pixels
// a point), for a picture (fill_strokes: the same pixels, all of the lines at once)
struct Layer {
    std::function<void(QPainter&, const QRectF&)> draw;
    std::function<std::vector<StrokeSet>(double ppt)> strokes;
    Layer() = default;
    template <class Draw>
    Layer(Draw d) : draw(std::move(d)) {}
    template <class Draw, class Strokes>
    Layer(Draw d, Strokes s) : draw(std::move(d)), strokes(std::move(s)) {}
    void operator()(QPainter& g, const QRectF& clip) const { draw(g, clip); }
};

struct Scene {
    std::vector<Layer> layers;
    std::vector<Layer> flow_lines;            // (the flow lines' edges and colours: a picture in a PDF)
    size_t flow_at = 0;                       // where the flow lines go among 'layers'
    size_t vectors = 0;                       // how many of the first ones are a map of vectors
    bool see_through = false;                 // flow lines among them (else only the arrows: opaque, vectors in a PDF)
    void draw(QPainter& g, const QRectF& clip, bool with_flow = true) const {
        for (size_t i = 0; i <= layers.size(); i++) {
            if (i == flow_at && with_flow)
                for (const auto& l : flow_lines) l(g, clip);
            if (i < layers.size()) layers[i](g, clip);
        }
    }
    // a map of vectors is a map: 'l' (its axes' frame) goes over it
    void over_vectors(Layer l) {
        if (!vectors) return;
        layers.insert(layers.begin() + std::ptrdiff_t(vectors), std::move(l));
        flow_at++;
    }
    // the layers in the order 'draw' paints them
    std::vector<const Layer*> order(bool with_flow) const {
        std::vector<const Layer*> o;
        for (size_t i = 0; i <= layers.size(); i++) {
            if (i == flow_at && with_flow)
                for (const auto& l : flow_lines) o.push_back(&l);
            if (i < layers.size()) o.push_back(&layers[i]);
        }
        return o;
    }
};

struct OverlayOpts {
    bool arrows = true, voids = true, critical = true, serif = false;
    double size = 6.0;                        // contour labels and keys, points
    double flow_w = 0.5;                      // the Flow line width option
    double flow_k = 1.0;                      // the map's side over the standard figure's
    double key_k = 1.0;                       // the words of the flow lines' key: at full resolution they grow with its box
};

// The overlays in points: 'm' maps the axes' unit (um applied to the data frame) to points; 'axes' the
// axes' rectangle (the keys' place)
Scene overlay_scene(const boost::json::object* ov, const UnitMap& um, const DMap& m, const QRectF& axes, const OverlayOpts& o);

// a void's centre: a dot on the map's own layer, a ring elsewhere; 'k': painter's units a point
void mark_centre(QPainter& g, const QPointF& at, const QPainterPath& o, bool own, double k);

// the overlays as a picture of the axes' device pixels: drawn in horizontal bands side by side (each band paints what
// crosses it, clipped to its rows), then put together. 'ppt' = device pixels per point, 'origin' = the device pixel
// of point (0, 0)
QImage overlay_picture(const Scene& sc, const QRectF& axes, double ppt, const QPointF& origin, QRect& where,
                       bool with_flow = true, bool flow_only = false);

}  // namespace lamina::app::save::drawing
