// Places worth looking at between and around voids, for Explore's zoom presets: the walls between the voids of a tree
// (void_tables.h), the lowest first, and the squares of a nested zoom from the whole slice down to the fold at the edge of
// a wall inside a void. No Qt.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include "explore_data.h"
#include "explore_nested.h"
#include "../voids/void_tables.h"

namespace lamina::explore::targets {

using Vec = std::array<double, 3>;

// ---- the walls between voids
struct Wall {
    int64_t row = 0, other = 0;           // the tree's rows: the void whose way to a deeper one this wall is, and the one behind it
    Vec from{}, at{}, to{};               // Mpc from the box's corner: that void's centre, the wall, the other's centre: the
                                          // copies of the centres nearest the wall (outside the box across its edges)
    double ratio = 0;                     // the wall's density over that of the void's centre
    double apart = 0;                     // Mpc between the centres
    int axis = 0;                         // the slice through the wall that holds the two centres best
    double angle = 0;                     // degrees between it and the line of centres
};
// The walls that stand out from the particles' noise at both voids, of voids at least half as deep as the median one, where
// those two meet (not one that had become part of the first): those a slice within 45 degrees of the pair shows whole, not
// across the box's edge, with the wall a smoothing length or more from both centres and each centre well inside its void's
// part of the slice. 'corner': the box's first corner in the table's coordinates. The lowest 'ratio' first
std::vector<Wall> walls(const tables::Tree& t, const Vec& corner);
// the tree's void with its centre there (Mpc, in the table's coordinates): the nearest within half a smoothing length
std::optional<int64_t> row_at(const tables::Tree& t, const Vec& centre);
// the part of the slice around both centres and the wall (fractions; whole box at most)
Square window(const Wall& w, double box);

// ---- a fold in a void
struct Fold {
    int axis = 0;
    int64_t index = 0;                    // the slice through the void's centre
    std::array<Square, 3> squares{};      // of that slice: around the void, around its largest folded wall, around the wall's edge
    std::array<double, 2> wall{}, edge{}; // where the wall is widest, and the densest place at its edge (Mpc from the corner, the slice's axes)
    int64_t cells = 0;                    // the wall's cells in the circle
};
// a cell of a wall: folded, with fewer streams than a filament or halo
inline constexpr double kWallStreams[2] = {2, 7};
// On the slices through 'centre' (Mpc from the corner) across each axis: the largest connected patch of wall cells inside
// the circle of 'radius', the best of the three. 'spacing': Mpc between the particles, the last square at least 10 wide.
// Reads the density and the streams of three planes. nullopt: no wall there, or 'stop' was raised
std::optional<Fold> find_fold(const std::shared_ptr<const OutputSet>& o, const Vec& centre, double radius, double spacing, const std::atomic<bool>& stop);

}  // namespace lamina::explore::targets
