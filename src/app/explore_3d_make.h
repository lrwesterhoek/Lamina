// What the 3D page asks for and what it is given: the three planes read, a volume made or kept from before, the coarse look shown
// until the volume is there.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "explore_3d_ui.h"
#include "view3d_draw.h"

namespace lamina::app {

inline const char* const kAxes[3] = {"x", "y", "z"};

// one plane's values as they were read: coloured again without reading
struct RawPlane3D {
    std::string key;                     // what they are
    std::vector<double> vals;            // (w, h): vals[c * h + j]
    int64_t w = 0, h = 0, s = 1;         // ... one cell in s
};

using RawPlanes3D = std::array<std::shared_ptr<const RawPlane3D>, 3>;

struct Request3D {
    Ctx3D c;
    std::string style;
    int detail = explore::vol::kDefaultDetail, want = explore::vol::kDefaultDetail;
    std::string note;
    std::string asked, stored_why;       // the map's derivative; why the volume is of the stored one instead
    view3d::V3 lo{}, hi{};
    std::array<int64_t, 3> index{};
    std::array<bool, 3> shown{true, true, true};
    std::string vkey;                    // names the volume, or the planes with their colours
    std::string values_key;              // the planes' values, but for their places
    RawPlanes3D had;                     // ... those shown before
    explore::presets::Request preset;    // (id '': the map's field)
    std::optional<std::pair<int64_t, std::string>> closed;       // the void closed up on, of which catalogue
    std::vector<int> first_levels;       // the coarse copies a first look may come from, and what the volume must have to
    double first_from = 0;               // read (bytes) for one
};

struct Result3D {
    Request3D req;
    bool first = false;                          // shown until the volume asked for is there: the field from its coarse copy, or
                                                 // a preset without its shapes
    std::shared_ptr<const explore::presets::Built> built;        // a preset's
    std::shared_ptr<const explore::vol::Prepared> prep;
    std::array<std::shared_ptr<Plane3D>, 3> planes;
    RawPlanes3D raw;
    view3d::V3 lo{}, hi{};
    std::pair<double, double> vrange{0, 1};
    int64_t nodata = 0;
    std::optional<std::vector<double>> marks_of;          // the planes' contour levels (the bar's marks)
    std::vector<std::array<double, 3>> mark_rgb;
};

// the 3D view's planes: the map's slices (smoothed as the map), cut to the window, strided, coloured on
// one range (the map's fixed range, else the clip percentiles of all three)
std::shared_ptr<Result3D> read_planes(const Request3D& q);

std::shared_ptr<Result3D> volume_result(const Request3D& q, std::shared_ptr<const explore::vol::Prepared> p);
std::shared_ptr<Result3D> preset_result(const Request3D& q, std::shared_ptr<const explore::presets::Built> b);
bool fitted(const Request3D& q);
std::shared_ptr<const explore::vol::Prepared> kept_volume(const Request3D& q);

// The volume to show until q's is made, where that reads a lot: a kept one of another detail, else one of a coarse copy
// (at the menu's lowest detail). Null: none, or q's own is soon there
std::shared_ptr<const explore::vol::Prepared> first_volume(const Request3D& q, explore::vol::Progress* progress);

}  // namespace lamina::app
