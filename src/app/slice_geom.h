// Where the map shown lies in the box.
#pragma once
#include <array>
#include <optional>
#include <string>

namespace lamina::app {

// where the shown map lies: the plane's axis and position along it (Mpc), its two axes, their extent (Mpc), the
// picture's size (image pixels), half the slab along the normal, the field, and how the map is smoothed
struct SliceGeom {
    int axis = 0;
    double position = 0;
    std::array<int, 2> rest{1, 2};
    std::array<double, 2> lo{0, 0}, hi{1, 1};
    double n0 = 1, n1 = 1, half = 0.5;
    std::string field, family;       // the map's field and its derivatives' family ('mean', 'stream' or '')
    double smooth_mpc = 0;
    bool smooth3d = false, compared = false;
    std::optional<std::array<std::array<double, 2>, 2>> seen;      // the part on screen (Mpc, lowest and highest), where it is known
};

}  // namespace lamina::app
