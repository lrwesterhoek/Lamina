// The voids of a catalogue in the shape they have in the density they were found in, and what a plane cuts of them. A
// void's own shape is the basin around its centre ('lamina void-tree') out to where the smoothed contrast is half its
// centre's, the depth its ellipsoid is drawn at. A basin that is no void of the catalogue's counts to the void behind its
// lowest wall. No Qt.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "explore_voids.h"
#include "../voids/void_tables.h"

namespace lamina::explore::flow {
class FlowGrid;
}

namespace lamina::explore::shapes {

enum class Edge { half, wall };                  // out to half its centre's depth; the whole basin, wall to wall

struct Shapes {
    std::shared_ptr<const tables::Cells> cells;  // the basins' grid
    Vec3 lo{0, 0, 0};                            // the box's corner (Mpc)
    double box = 0, sigma = 0;
    std::vector<int32_t> of;                     // of every basin: the void it counts to (-1: none)
    // of every void of the catalogue; NaN where it has no shape
    std::vector<double> level;                   // the contrast at its edge
    std::vector<double> radius, whole;           // Mpc, of the sphere of the same volume: out to that edge, and of the basin
    std::vector<double> wall;                    // the density of the lowest wall around it over its centre's
    std::vector<double> around;                  // the mean contrast within three radii of its centre
    std::vector<double> round;                   // its shortest axis over its longest, from its second moments
    std::vector<Vec3> centre;                    // Mpc, in the box: of a table's basins (a catalogue has its own)
    size_t size() const { return level.size(); }
    bool has(int64_t k) const { return k >= 0 && size_t(k) < level.size() && level[size_t(k)] == level[size_t(k)]; }
    int64_t bytes() const;
};
// of the catalogue's distinct voids. Null when 'stop' was raised
std::shared_ptr<const Shapes> shapes(const VoidCatalogue& c, std::shared_ptr<const tables::Tree> t, const std::atomic<bool>* stop = nullptr);
// of a table's basins (void_tables.h), each a void of its own, a row each; of a tree those that stand out: a shallow basin
// counts to the one behind its lowest wall. 'lo': the box's corner
std::shared_ptr<const Shapes> shapes(std::shared_ptr<const tables::Fates> t, const Vec3& lo);
std::shared_ptr<const Shapes> shapes(std::shared_ptr<const tables::Tree> t, const Vec3& lo);
// the void that a place (Mpc) counts to (-1: none); that void alone, as row 0
int64_t at(const Shapes& s, const Vec3& place);
std::shared_ptr<const Shapes> only(const Shapes& s, int64_t k);
// these basins of a tree alone, however shallow, the first as row 0 (their level and wall; the rest is not measured)
std::shared_ptr<const Shapes> only(std::shared_ptr<const tables::Tree> t, const Vec3& lo, const std::vector<int64_t>& basins);

// How each void's matter moves: the symmetric gradient of the velocity (km/s/Mpc, row major; NaN: no shape), averaged over
// the void out to its edge
std::vector<Mat3> stretching(const Shapes& s, const flow::FlowGrid& g);
// of a symmetric matrix: the eigenvalues, the smallest first, and their directions as rows
std::pair<Vec3, Mat3> principal(const Mat3& m);

// the smoothed density (its mean 1) they were found in, on the plane at a place (Mpc) across an axis: n x n cells of the box,
// [i n + j] with i along the first of the other two axes
std::vector<double> density_plane(const Shapes& s, int axis, double position, int64_t n);

// ---- what a plane cuts
using P2 = std::array<double, 2>;                // picture pixels, y down
struct Loop {
    static constexpr int64_t kFree = -1, kOutside = -2;
    std::vector<P2> at;                          // closed
    // what lies over the edge from each point to the next: another void drawn (its row), none, or the picture's own side
    std::vector<int64_t> with;
};
struct Piece {
    int64_t k = 0;                               // the void
    std::vector<Loop> loops;                     // filled by the odd-even rule; past the picture's sides where it reaches them
    P2 low{0, 0};                                // the emptiest place of it
    double area = 0;                             // Mpc^2
};
// The parts of the 'drawn' voids in the plane across 'axis' at 'position' (Mpc), over a picture of n0 x n1 pixels from lo to
// hi along the axes 'rest'. Parts smaller than the smoothing are left out, except of 'keep'
std::vector<Piece> cut(const Shapes& s, Edge edge, const std::vector<bool>& drawn, int axis, double position, std::array<int, 2> rest,
                       std::array<double, 2> lo, std::array<double, 2> hi, double n0, double n1, int64_t keep = -1);
bool inside(const Piece& p, double x, double y);

// ---- what a void is coloured by
enum class By { none, depth, size, wall, around, round, flow };
// a value for every void of the catalogue (NaN: none); 'ellipsoids': size and roundness are those of the ellipsoid
std::vector<double> values(const VoidCatalogue& c, const Shapes* s, const std::vector<Mat3>* flow, By by, bool ellipsoids, Edge edge);
struct Scale {
    double lo = 0, hi = 1;
    std::string cmap, label;                     // the colour map; the quantity with its unit
    bool any = false;                            // a value went into it (else the ends mean nothing)
};
Scale scale(By by, const std::vector<double>& values, const std::vector<int64_t>& rows);
std::array<uint8_t, 3> colour(const Scale& s, double value);

}  // namespace lamina::explore::shapes
