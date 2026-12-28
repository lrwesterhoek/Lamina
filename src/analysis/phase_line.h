// A line straight through a wall of a void and every stream along it, for Explore's "Wall in phase space"
// (app/phase_chart.h): where the wall is crossed as square as possible, from the grid of the number of streams; the
// points along the line at which the tessellation is asked for its streams, closer together where the sheet folds; the
// stretches with three or more streams. In the velocity along the line against the place on it the sheet is one curve:
// it rises through the void and turns back twice in a wall, and the places where it turns are the folds.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "explore_data.h"
#include "volume3d.h"

namespace lamina {
struct PointFields;
}

namespace lamina::explore::phase {

struct Wall {                              // where a line crosses a wall
    int along = 0;                         // the line's axis, the picture's horizontal one: x, or y on a slice across x
    int axis = 2;                          // the slice's
    std::array<double, 3> at{};            // the middle of the wall on the line (Mpc, in the box)
    double thick = 0;                      // the folded stretch of the line (Mpc)
    std::array<double, 3> normal{};        // the wall's there
    double angle = 90;                     // between the line and the wall (degrees; 90: straight through)
    double width = 0;                      // of the picture (Mpc): the wall, and the void on its one side
};
// a wall of the void at 'centre' (Mpc) of this radius: folded cells (three streams or more) from the window's 'streams'
// grid, averaged to at most kWallCells a side; nullopt where no line crosses one well enough
inline constexpr int kWallCells = 200;
std::optional<Wall> find_wall(const std::shared_ptr<const OutputSet>& o, const std::array<double, 3>& centre, double radius,
                              vol::Progress* progress = nullptr);
// the picture around the wall, inside the box: its ends along the line and across it (Mpc)
struct Window {
    std::array<double, 2> x{}, y{};
};
inline constexpr double kWindowAspect = 0.5;    // its height over its width
Window window_of(const OutputSet& o, const Wall& w);

// the mean distance between the particles (Mpc) of a snapshot (0: not known)
double particle_spacing(const OutputSet& o, const std::string& snapshot);

// the streams at points along a line, in the order of their places
class Line {
public:
    Line() = default;
    Line(int along, double x0, double x1) : along_(along), x0_(x0), x1_(x1) {}
    std::vector<double> first(int n) const;                     // n places, evenly spaced
    // the answer at these places ('from': the answer's first point that is one of them)
    void add(const std::vector<double>& x, const PointFields& f, size_t from = 0);
    // where to ask next: between two points with another number of streams (a fold lies there) and where a stream's
    // velocity jumps by more than 'share' of the whole range; at most 'most'
    std::vector<double> next(double share, size_t most) const;
    size_t points() const { return p_.size(); }
    size_t streams() const { return streams_; }                // of all points together
    double x0() const { return x0_; }
    double x1() const { return x1_; }
    std::vector<std::array<double, 2>> folded() const;         // the stretches of three streams or more
    struct Dots {                          // a dot for every stream of every point, the densest last (on top)
        std::vector<double> x, v, density;     // Mpc, km/s along the line (less 'motion'), over the mean density
    };
    Dots dots(double motion) const;
    std::vector<std::pair<double, int>> counts() const;        // (place, streams)

private:
    struct Point {
        double x = 0;
        std::vector<std::array<double, 2>> s;                  // velocity, density: by velocity
    };
    int along_ = 0;
    double x0_ = 0, x1_ = 1;
    std::vector<Point> p_;
    size_t streams_ = 0;
};
// points of a regular lattice in the ball around the void's centre, whose mean velocity is taken as the void's own (the
// 3D presets' definition: within half its radius); x y z each, in the box
std::vector<double> ball_points(const OutputSet& o, const std::array<double, 3>& centre, double radius);
// the mean of the mass-weighted velocity at the answer's points from .. from + n
std::array<double, 3> mean_velocity(const PointFields& f, size_t from, size_t n);

// the colours' range of the streams' densities (log10): whole halves that hold all but a hundredth at each end
std::pair<double, double> density_range(const std::vector<double>& density);

}  // namespace lamina::explore::phase
