// Explore's presets for the map that are about its voids (explore_presets_ui.h): each void in its own shape, over the
// density smoothed as they were found in it. They have a menu of their own under the presets': the whole slice, or one void.
#include "explore_presets_ui.h"

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <utility>

#include <QComboBox>
#include <QSpinBox>

#include "../analysis/base/json_get.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/presets3d.h"
#include "explore_answers.h"
#include "explore_canvas.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
constexpr double kFlowReach = 2.0;               // the flow out of one void: this many radii from its centre to the picture's edges
constexpr int kFlowLines = 24;                   // ... the lines along a side of it
constexpr int kSliceLines = 56;                  // ... of the whole slice
constexpr double kSliceVoids = 24;               // the voids a slice cuts, about: the largest

// the slice and the part of it shown before the flow out of a void, and the slice it was shown in
struct Before {
    std::function<void(bool)> back;              // puts them back; with false the part alone
    bool placed = false;
};

// the void here that the one kept in 'was' is, of another snapshot or the last session
std::optional<int64_t> same_void(const ex::VoidCatalogue& c, const json::value* was) {
    if (!was || !was->is_object()) return std::nullopt;
    const json::array& at = was->as_object().at("at").as_array();
    return ex::presets::void_at(c, {at[0].to_number<double>(), at[1].to_number<double>(), at[2].to_number<double>()}, jget::num(was->as_object(), "box", c.box));
}

std::string no_voids_why(const ex::OutputSet& o) {
    if (o.dim != 3) return "needs a 3D output";
    if (!o.box) return "needs the box's size";
    return o.has("density") ? ex::voids_applicable(&o) : "needs the density";
}
}  // namespace

json::object voids_drawn(const char* shape, const char* shade, const char* arrows) {
    return {{"~void_shape", shape}, {"~void_shade", shade}, {"~void_arrows", arrows}, {"~void_rmin", 0.0}, {"~void_rmax", 0.0}, {"~void_depth", 0.0}, {"~voids", true}};
}

json::object joined(json::object to, const json::object& more) {
    for (const auto& [k, v] : more) to[k] = v;
    return to;
}

// the void the preset on is about (nullopt: the whole slice), chosen on the map too
MapPresets::OneVoid MapPresets::one_void() {
    OneVoid is;
    const auto cat = c_.voids_->shown_catalogue();
    is.whole = std::exchange(whole_slice_, false), is.was = preset_on_->set.contains("void");
    is.asked = std::exchange(asked_void_, false);
    if (cat && !is.whole) is.row = c_.voids_->picked_row() ? c_.voids_->picked_row() : same_void(*cat, preset_on_->set.if_contains("void"));
    if (!is.row) {
        preset_on_->set.erase("void");
        return is;
    }
    if (c_.voids_->picked_row() != is.row) c_.voids_->pick_row(*is.row), is.asked = true;
    if (preset_on_->axis >= 0 && preset_on_->axis != c_.axis_->currentIndex()) is.asked = true;       // (the axis turned: through it again)
    const auto& at = cat->centres[size_t(*is.row)];
    preset_on_->set["void"] = json::object{{"at", json::array{at[0], at[1], at[2]}}, {"box", cat->box}};
    return is;
}

void MapPresets::add_void_presets(std::vector<ViewPreset>& to) {
    // ---- the voids of a slice, drawn in one way
    const auto drawn = [&](const char* id, const char* name, const char* shape, const char* shade, const char* arrows) {
        ViewPreset p;
        p.id = id, p.name = name, p.menu = "map", p.voids = p.one_void = p.whole = p.ground = true;
        const bool flow = std::string(shade) == "flow" || std::string(arrows) == "expansion";
        p.needs = flow ? std::vector<std::string>{"density", "velocity"} : std::vector<std::string>{"density"};
        p.why = [this, flow]() -> std::string {
            const std::string why = no_voids_why(*c_.current_);
            return why.empty() && flow && !c_.current_->has("velocity") ? "needs the velocity" : why;
        };
        p.settings = [this, shape, shade, arrows] {
            // (the walls of basins are no contour lines)
            return joined(joined(void_ground(c_.voids_->sigma()), voids_drawn(shape, shade, arrows)), {{"~contours", std::string(shape) != "basin"}, {"~index", c_.grid_index()}});
        };
        p.place = [this]() -> ViewPreset::Placed {
            const auto look = c_.voids_->look();
            if (look && look->rows.empty() && !look->coming) return "no voids here";
            if (const OneVoid is = one_void(); is.row && is.asked) c_.answers_->void_centre();     // (one clicked on the map is in this slice)
            c_.voids_redraw();
            return "";
        };
        to.push_back(std::move(p));
    };
    drawn("voids", "Voids", "shape", "none", "none");
    drawn("void_basins", "Basins of voids", "basin", "none", "none");
    drawn("void_depths", "Depth of voids", "shape", "depth", "none");
    drawn("void_surroundings", "Surroundings of voids", "shape", "around", "none");
    drawn("void_expansion", "Expansion of voids", "shape", "flow", "expansion");

    // ---- the flow out of them, or of one
    auto before = std::make_shared<Before>();
    ViewPreset p;
    p.id = "void_flow", p.name = "Flow out of voids", p.menu = "map";
    p.voids = p.one_void = p.whole = p.ground = true;
    p.needs = {"density", "velocity"};
    p.why = [this]() -> std::string {
        const ex::OutputSet& o = *c_.current_;
        return o.dim != 3 ? "needs a 3D output" : !o.box ? "needs the box's size" : !o.has("velocity") ? "needs the velocity" : !o.has("density") ? "needs the density" : "";
    };
    p.settings = [this, before] {
        *before = {.back = c_.steps_->slice_kept()};
        const bool one = c_.voids_->picked_row().has_value();
        json::object ground = void_ground(c_.voids_->sigma());
        ground.erase("field");                      // (on another field by hand: the lines stay. Before its colours)
        return joined(joined(joined({{"hires", 0}, {"compare", 0}, {"~field", "density"}}, ground), voids_drawn("shape", "none", "none")),
                      {{"~contours", false}, {"flow_mode", "stream"}, {"~flow_colour", "speed"}, {"~flow_spread", "area"}, {"~flow_count", one ? kFlowLines : kSliceLines},
                       {"frame", one ? "void" : "voids"}});
    };
    p.place = [this, before]() -> ViewPreset::Placed {
        const OneVoid is = one_void();
        const auto frame = [this](const char* of, int lines) {
            c_.set_value(c_.frame_, of);
            preset_on_->set["frame"] = c_.value_of(c_.frame_);
            preset_again("flow_count", lines);
        };
        if (!before->back) before->back = c_.steps_->slice_kept();           // (it was on when the last session ended)
        const auto look = c_.voids_->look();
        const bool coming = look && look->coming;
        if (!is.row) {
            const double least = look && !coming ? least_size(*look, kSliceVoids) : 0;
            if (!std::isfinite(least)) return "no voids here";
            preset_again("void_rmin", least);
            frame("voids", kSliceLines);
            if (is.whole || is.was) {
                c_.steps_->map_whole();
                before->placed = true;
            }
            c_.voids_redraw();
            return {"", coming};
        }
        preset_again("void_rmin", 0.0);
        frame("void", kFlowLines);
        const size_t row = size_t(*is.row);
        const auto cat = c_.voids_->shown_catalogue();
        const double its = look && look->radius[row] > 0 ? look->radius[row] : ex::presets::void_radius(*cat, *is.row);
        std::array<double, 3> from = cat->centres[row], to = from;
        for (size_t a = 0; a < 3; a++) from[a] -= kFlowReach * its, to[a] += kFlowReach * its;
        if (coming) return {"", true};
        if (c_.stack_coming()) {                    // (its frame is its plane's)
            place_when_drawn_ = true;
            return {"", true};
        }
        c_.answers_->void_window(from, to);
        before->placed = true;
        preset_on_->axis_set = c_.keep_axis_, preset_on_->as_set["axis"] = c_.axis_->currentIndex();      // (turned by hand: it goes along, and back)
        preset_on_->turned = preset_on_->squares_over = false;
        c_.voids_redraw();
        return "";
    };
    p.leave = [this, before] {
        const Before was = std::exchange(*before, {});
        if (was.placed && preset_back_ && c_.current_) was.back(preset_slice_);
    };
    to.push_back(std::move(p));
}

}  // namespace lamina::app
