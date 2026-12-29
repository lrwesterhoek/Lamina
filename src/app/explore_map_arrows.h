// The arrows over a map of the Explore tab, and those of a map of vectors.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/vector_field.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_map.h"
#include "explore_map_request.h"
#include "vector_arrows.h"

namespace lamina::app {

// what a map's arrows are of: the vector field shown, else the velocity ('': neither)
std::string arrows_of(const explore::OutputSet& o, const std::string& field);

// the arrows of the last maps, by their files, plane and smoothing
using MadeArrows = std::shared_ptr<const std::optional<explore::Arrows>>;

// the files that a map's arrows over a field come from, as they are now ('': none are drawn)
std::string arrow_sources(const MapRequest& q);

// a map's arrows, kept or made here. Not made (nullopt) without 'wait' where their planes take a long read that the
// map's own did not
std::optional<MadeArrows> arrows_for(const MapRequest& q, bool wait);

ArrowLayer arrow_layer(const explore::Arrows& s, const MapRequest& q);

// ... stroked for the canvas that the map 'r' was asked for
CanvasPrep arrows_drawn(const explore::Arrows& a, const MapResult& r, const MapRequest& q);

VectorView vector_view(const MapResult& r, const std::array<double, 4>& view);

// the arrows of a map of vectors for the part 'view' of it
std::function<ArrowLayer(const std::array<double, 4>&)> vectors_of(const MapResult& r);

void take_arrows(MapResult& r, const MapRequest& q);

}  // namespace lamina::app
