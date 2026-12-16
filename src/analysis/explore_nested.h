// The figure grid's nested zoom (tests/reference/gui/explore_grid.py zoom_* and grid_zoom_links, reviewed with Luuk; ported as
// the launcher does it): the panels in step order (snake), each step a square of the panel before it, snapped to whole
// cells of its own grid, and the squares and lines that join a panel to the one that magnifies it. Pure geometry, no
// Qt: the grid's picture (src/app/explore_grid_ui) and `lamina explore nested` (the parity test) use it.
// A region or a square is (u0, u1, v0, v1): fractions along the slice's horizontal and vertical axes, v upward.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lamina::explore {

using Square = std::array<double, 4>;                 // u0, u1, v0, v1 (fractions; v upward)
using Cells = std::array<int64_t, 4>;                 // i0, i1, j0, j1 of a plane (rows i along u, columns j along v)

inline constexpr double kZoomGap = 0.22;              // the gap between two panels on screen, as a fraction of a panel
inline constexpr double kZoomGapAxes = 0.34;          // ... in a saved figure with axes (room for tick labels)
inline constexpr int kZoomMinCells = 4;               // a square spans at least this many cells of its panel's grid
inline constexpr Square kZoomDefault{1.0 / 3, 2.0 / 3, 1.0 / 3, 2.0 / 3};   // not chosen: the middle third
inline constexpr Square kZoomFull{0.0, 1.0, 0.0, 1.0};
inline constexpr double kGzKeepBytes = 1.5e9;         // evaluated squares not shown kept up to this much

// the steps' cells in reading order: the first row left to right, the next right to left, ... (2 x 2: clockwise)
std::vector<int> zoom_order(int rows, int cols);
// a dragged rectangle (fractions of a panel) as the square on its centre with its longer side, moved inside the panel
Square zoom_square(double a0, double a1, double b0, double b1);
// a step's region: 'rel' (a square of the panel before) inside 'parent' (that panel's region, fractions of the box),
// snapped to whole cells of the step's plane 'shape' (n0 x n1): at least kZoomMinCells across, square on a square
// grid, inside the parent. Without a shape (an empty panel) the region alone.
struct ZoomStep {
    Square region;
    std::optional<Cells> cells;
};
ZoomStep zoom_region(const Square& parent, const Square& rel, std::optional<std::array<int64_t, 2>> shape = std::nullopt);
// the plane's values at res x res points spread over 'region', nearest cell (a square shown magnified until its
// evaluation arrives); plane n0 x n1 (rows along u), the result res x res the same way
std::vector<double> sample_region(const std::vector<double>& plane, int64_t n0, int64_t n1, const Square& region,
                                  int res);
// the squares as fractions of the box step by step (an evaluated square is the region dragged): the first the whole
// slice, each next one its 'rel' (nullopt: the middle third) of the one before
std::vector<Square> zoom_regions(const std::vector<std::optional<Square>>& rels);
// the gap between two tiles of the picture of tile size T
int grid_gap(bool zoom, bool merged, int T);

struct ZoomPair {
    int a = 0, b = 0;                                 // the cell of the panel before, of the panel that shows it
    Square sq{};                                      // the square as fractions of the panel before (y upward)
    std::string side;                                 // where b sits from a: right, left, below, above
};
// 'regions': per CELL (reading order) the panel's region, nullopt for an empty panel
std::vector<ZoomPair> zoom_pairs(const std::vector<int>& order, int cols, const std::vector<std::optional<Square>>& regions);
// the two lines from a square to the panel that shows it, the outer corners joined: ((x, y) on the square's panel,
// (x, y) on the next one), fractions, y upward
std::array<std::array<std::array<double, 2>, 2>, 2> zoom_lines(const Square& sq, const std::string& side);

struct ZoomLinks {                                    // in the picture's pixels, y down
    std::vector<std::array<double, 4>> rects;         // x0, y0, x1, y1
    std::vector<std::array<double, 4>> lines;         // xa, ya, xb, yb
    std::vector<std::array<int, 4>> tiles;            // x0, y0, T, T of the panels shown (a drag stays inside one)
    int T = 0, gap = 0;
};
ZoomLinks grid_zoom_links(const std::vector<int>& order, int cols, int T, int gap,
                          const std::vector<std::optional<Square>>& regions);
// the label's magnification and how the square is shown ('\n×9 · exact'); 'numbered': the screen's (pending says
// 'evaluating…')
std::string zoom_label_tail(const Square& region, const std::string& shown, bool numbered);

}  // namespace lamina::explore
