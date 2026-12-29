// A map of vectors (explore::VectorField) as the canvas and the saved figures draw it: an arrow a block of cells, in the
// colours of its speed, on white.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/vector_field.h"
#include "explore_layers.h"

namespace lamina::app {

// the arrow of a speed at the upper end of the colour range is this many blocks long, and none is longer
inline constexpr double kVectorLength = 3.2;
// a shaft's width in blocks
inline constexpr double kVectorShaft = 0.19;
inline constexpr explore::contours::Rgba kLinesOnWhite{0.25, 0.25, 0.25, explore::contours::kAlpha};      // contour lines

struct VectorLook {
    std::string cmap = "viridis";
    double lo = 0, hi = 1;                 // the colour range in the bar's units (log10 on a log scale)
    bool log = false;
    int per_side = explore::kVectorsPerSide;
};
// a plane as it lies on the picture: 'aspect' its columns' cell side over its rows'
struct VectorView {
    double aspect = 1.0;
    std::array<double, 4> view{0, 0, 1, 1};     // the part shown, fractions of the picture from its top left
};
// the blocks of the part shown ('around': and those an arrow of which can reach into it)
explore::VectorBlocks blocks_shown(const explore::VectorField& f, const VectorView& v, int per_side, bool around = false);
// the vectors of a hi-res slice from the planes of its two components, weighed with its density where it holds one;
// 'smooth' smooths a plane (their momentum and mass; empty: not smoothed)
explore::VectorField hires_vectors(explore::Plane u, explore::Plane v, std::optional<explore::Plane> density,
                                   const std::function<void(explore::Plane&)>& smooth = {});
// the colour range of the arrows of the part shown, 'clip' percent of them left out at each end
std::pair<double, double> speed_range(const explore::VectorField& f, const VectorView& v, bool log, double clip);
ArrowLayer vector_layer(const explore::VectorField& f, const VectorView& v, const VectorLook& look);

}  // namespace lamina::app
