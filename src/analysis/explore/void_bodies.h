// The voids of a kept table (void_tables.h) or of a catalogue (void_shapes.h) as closed bodies, for the 3D view's presets: surfaces
// of the smoothed contrast, each void's within its own basin, whole where it crosses the box's faces. Places are the output's own, in Mpc
// ('corner': its box's low corner), a body's all at one image: beyond the faces where it reaches past them.
#pragma once
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "scene3d.h"
#include "void_shapes.h"
#include "../voids/void_tables.h"

namespace lamina::explore::bodies {

using view3d::V3;

struct Body {
    int64_t row = -1;                            // in the table
    std::vector<double> x;                       // corners, normals and triangles, as scene::Builder::surface takes them
    std::vector<float> normal;
    std::vector<uint32_t> tri;
};
inline constexpr int kColours = 6;
inline constexpr int64_t kLeastCells = 8;        // of the table's grid (or its blocks) inside: a smaller one is no body

// ---- each void alone
// The level of each void's surface: a fifth of the way up from its centre to its walls' mean (of log(1 + delta) along its
// border), at most the mean density; NaN: no void. (Its lowest wall would not do: that of most voids that merge lies a few
// thousandths above their centre, and next to nothing of them below it)
std::vector<double> levels(const tables::Fates& f);
// Of every void with a level, in the table's order: the part of its basin below it. 'cell': the coarsest side (Mpc) of the
// blocks the table's cells may be joined in
std::vector<Body> alone(const tables::Fates& f, const V3& corner, const std::vector<double>& level, double cell, vol::Progress* progress = nullptr);

// ---- a catalogue's voids, each out to its own edge (shapes::Edge::half)
// Of these rows, in their order. 'centre': every void's, in the output's own places; 'cell' as above
std::vector<Body> own_shapes(const shapes::Shapes& s, const std::vector<V3>& centre, const std::vector<int64_t>& rows, double cell,
                             vol::Progress* progress = nullptr);
// The lowest pass between every two voids whose basins meet
struct Border {
    int64_t a = -1, b = -1;                      // rows, a < b
    double delta = 0;                            // the contrast there
    V3 at{0, 0, 0};                              // the output's own place
    int64_t faces = 0;                           // of the table's cells between them
};
std::vector<Border> borders(const shapes::Shapes& s);
// For each of these rows 0 .. kColours - 1, no two neighbours the same where that can be
std::vector<int> colours(const std::vector<int64_t>& rows, const std::vector<Border>& all);

// ---- a void with the voids inside it
// The basins that join over the lowest walls into one void, as many as leave at most 'most' voids inside it that stand out
// from the particles' noise. The others count as part of the void behind their wall. Every basin is in one such group
struct Group {
    std::vector<int64_t> rows;                   // its basins
    std::vector<std::array<double, 3>> at;       // their centres, at the images that join them to the first's
    std::vector<int32_t> part;                   // which of 'voids' each counts as
    std::vector<int64_t> voids;                  // the deepest, then those inside it that stand out, the largest first
    double level = 0, edge = 0;                  // the contrasts that the voids and what is around them are drawn up to: nine
                                                 // tenths and a third of that of the lowest wall around them all
    V3 lo{0, 0, 0}, hi{0, 0, 0};                 // where its basins are below 'edge'
};
Group group_at(const tables::Tree& t, const V3& corner, const V3& place, int most);     // of the basin this place is in
// of these places the one in the group with the most voids inside (past a dozen: the roundest), and that group
std::pair<int64_t, Group> fullest_group(const tables::Tree& t, const V3& corner, const std::vector<V3>& places, int most);
struct Opened {
    Body outer;                                  // around them all
    std::vector<Body> voids;                     // neighbours touch, none overlap
    std::vector<int> colour;                     // of each, 0 .. kColours - 1: no two neighbours the same
    struct Wall {                                // the lowest point of the wall to the void behind it
        V3 at;
        double ratio;                            // its density over the void's centre's
    };
    std::vector<Wall> walls;
};
Opened open(const tables::Tree& t, const V3& corner, const Group& g, vol::Progress* progress = nullptr);

}  // namespace lamina::explore::bodies
