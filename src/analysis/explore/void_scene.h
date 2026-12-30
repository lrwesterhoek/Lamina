// The voids that the 3D view's presets (presets3d.h) draw in their own shapes (void_shapes.h): which ones, their colours, and
// the arrows of how they expand.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "presets3d.h"
#include "void_shapes.h"

namespace lamina::explore::presets {

// of the request's catalogue, read from its table
std::shared_ptr<const shapes::Shapes> own_shapes(const Request& q);
// the largest of them, at most this many, the largest first; the void chosen (its row) before them
std::vector<int64_t> largest_shapes(const Request& q, const shapes::Shapes& s, size_t most);
// ... as places of the picture and in its note
void name_voids(const Request& q, const shapes::Shapes& s, const std::vector<int64_t>& rows, Built& r);
// these voids seen at their rims
void add_glass(scene::Builder& b, const Request& q, const shapes::Shapes& s, const std::vector<int64_t>& rows, const std::array<uint8_t, 3>& colour,
               double opacity, vol::Progress* progress);
// The shapes of the presets 'bodies', 'depths', 'around' and 'stretch', with their key and colour bar
void add_voids(scene::Builder& b, const Request& q, Built& r, vol::Progress* progress);

}  // namespace lamina::explore::presets
