// Explore's presets for the map (explore_presets_ui.h): two fields in one map (the colour one, the brightness the density's)
// and the flow out of the voids of a slice, or of one.
#include "explore_presets_ui.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <utility>

#include <QComboBox>
#include <QSpinBox>

#include "../analysis/base/json_get.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/presets3d.h"
#include "explore_answers.h"
#include "explore_canvas.h"
#include "explore_layers.h"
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

std::string without(const ex::OutputSet& o, const char* field, const char* why) {
    if (o.dim != 3) return "needs a 3D output";
    if (!o.box) return "needs the box's size";
    const auto names = o.field_names();
    const auto has = [&](const char* f) { return std::find(names.begin(), names.end(), f) != names.end(); };
    return !has(field) ? why : !has("density") ? "needs the density" : "";
}

// the slice and the part of it shown before the flow out of a void, and the slice it was shown in
struct Before {
    std::function<void(bool)> back;              // puts them back; with false the part alone
    bool placed = false;
};

// a smoothing of one of the grid's cells, in Mpc as the box for it takes it
double one_cell(const ex::OutputSet& o) { return std::max(0.01, std::round(100 * o.length()[0] / double(o.n)) / 100); }

// the void here that the one kept in 'was' is, of another snapshot or the last session
std::optional<int64_t> same_void(const ex::VoidCatalogue& c, const json::value* was) {
    if (!was || !was->is_object()) return std::nullopt;
    const json::array& at = was->as_object().at("at").as_array();
    return ex::presets::void_at(c, {at[0].to_number<double>(), at[1].to_number<double>(), at[2].to_number<double>()}, jget::num(was->as_object(), "box", c.box));
}

// a sphere's circle in this slice, as the figure grid's pages draw their void on white: in fractions of the picture, on the
// periodic sides too
std::optional<MarkLayer> sphere_mark(const ex::OutputSet& o, const SliceGeom& g, const std::array<double, 3>& centre, double r) {
    const auto box = o.length();
    const auto away = [&](double d, int a) { return o.wraps() ? d - box[size_t(a)] * std::round(d / box[size_t(a)]) : d; };
    const double off = away(g.position - centre[size_t(g.axis)], g.axis);
    if (!(std::fabs(off) < r)) return std::nullopt;
    const double rho = std::sqrt(r * r - off * off), w = g.hi[0] - g.lo[0], h = g.hi[1] - g.lo[1];
    MarkLayer::Lines ring{.colour = Qt::black, .width_pt = 1.8, .dashed = false, .edge = false, .segs = {}};
    constexpr int kParts = 180;
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++) {
            if ((i || j) && !o.wraps()) continue;
            const double x = centre[size_t(g.rest[0])] + i * box[size_t(g.rest[0])], y = centre[size_t(g.rest[1])] + j * box[size_t(g.rest[1])];
            if (x + rho < g.lo[0] || x - rho > g.hi[0] || y + rho < g.lo[1] || y - rho > g.hi[1]) continue;
            const auto at = [&](int k) {
                const double t = 2 * std::numbers::pi * (k % kParts) / kParts;
                return QPointF((x + rho * std::cos(t) - g.lo[0]) / w, 1 - (y + rho * std::sin(t) - g.lo[1]) / h);
            };
            for (int k = 0; k < kParts; k++) ring.segs.push_back({at(k), at(k + 1)});
        }
    MarkLayer m;
    m.lines.push_back(std::move(ring));
    return m;
}
}  // namespace

bool MapPresets::cosmology_read(bool place) {
    if (c_.current_->root == cosmology_of_ || ex::cosmology_known(*c_.current_)) return true;
    preset_read([o = std::shared_ptr<const ex::OutputSet>(c_.current_)] { (void)ex::cosmology(*o); }, [this, root = c_.current_->root, place] {
        cosmology_of_ = root;
        if (place) preset_place();
    });
    return false;
}

// the top of a divergence's colours: what a void tends to as it empties
std::string MapPresets::divergence_reach() {
    const bool known = cosmology_read(true);
    const lamina::LastAnswers last;
    return std::to_string(std::lround(known ? emptied_divergence(*c_.current_).value_or(60) : 60));
}

void MapPresets::add_map_presets(std::vector<ViewPreset>& all) {
    all.push_back({
        .id = "expansion",
        .name = "Expanding and collapsing",
        .menu = "map",
        .needs = {"velocity", "density"},
        .why = [this] { return without(*c_.current_, "divergence", "needs the divergence"); },
        .settings = [this] {
            // (one cell's smoothing takes the noise out of the walls and haloes)
            const std::string top = divergence_reach();
            return json::object{{"compare", ""}, {"field", "divergence"}, {"~ps_gradient", "mean-field"}, {"light", true}, {"~cmap", "RdBu_r"},
                                {"~log", false}, {"~range_mode", "fixed"}, {"~vmin", "-" + top}, {"~vmax", top},
                                {"~smooth", one_cell(*c_.current_)}};
        },
        .place = [this]() -> ViewPreset::Placed {        // another redshift: its own reach, unless another was typed
            const std::string top = divergence_reach();
            for (const auto& [key, text] : {std::pair{"vmin", "-" + top}, {"vmax", top}})
                preset_again(key, json::value(text));
            return "";
        },
        .leave = {},
    });
    all.push_back({
        .id = "density_streams",
        .name = "Density and streams",
        .menu = "map",
        .needs = {"streams", "density"},
        .why = [this] { return without(*c_.current_, "streams", "needs PS-DTFE's streams"); },
        .settings = [] {
            return json::object{{"compare", ""}, {"field", "streams"}, {"light", true}, {"~cmap", "streams"}, {"~log", false}, {"~smooth", 0.0}};
        },
        .place = {},
        .leave = {},
    });
    auto before = std::make_shared<Before>();
    all.push_back({
        .id = "void_flow",
        .name = "Flow out of voids",
        .menu = "map",
        .voids = true,
        .one_void = true,
        .needs = {"density", "velocity"},
        .why = [this] { return without(*c_.current_, "velocity", "needs the velocity"); },
        .settings = [this, before] {
            *before = {.back = c_.steps_->slice_kept()};
            const bool one = c_.voids_->picked_row().has_value();
            return json::object{{"compare", ""}, {"~field", "density"}, {"~cmap", "gray_r"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.1},
                                {"~smooth", one_cell(*c_.current_)}, {"~voids", !one}, {"flow_mode", "stream"},
                                {"~flow_colour", "speed"}, {"~flow_spread", "area"}, {"~flow_count", one ? kFlowLines : kSliceLines},
                                {"frame", one ? "void" : "voids"}};
        },
        .place = [this, before]() -> ViewPreset::Placed {
            const auto cat = c_.voids_->shown_catalogue();
            const bool whole = std::exchange(whole_slice_, false), one = preset_on_->set.contains("void");
            const auto row = !cat || whole ? std::nullopt : c_.voids_->picked_row() ? c_.voids_->picked_row() : same_void(*cat, preset_on_->set.if_contains("void"));
            const double r = row ? ex::presets::void_radius(*cat, *row) : 0;
            const auto frame = [this](const char* of, int lines) {
                c_.set_value(c_.frame_, of);
                preset_on_->set["frame"] = c_.value_of(c_.frame_);
                preset_again("flow_count", lines);
            };
            if (!before->back) before->back = c_.steps_->slice_kept();           // (it was on when the last session ended)
            if (!(r > 0)) {
                c_.mark_sources_.erase("void_flow");
                preset_on_->set.erase("void");
                const double least = cat ? ex::presets::least_radius(*cat, kSliceVoids) : 0;
                if (!std::isfinite(least)) return "no voids here";
                preset_also("void_shape", "largest");
                preset_also("void_rmin", least);
                preset_also("void_rmax", 0.0);
                preset_also("void_depth", 0.0);
                preset_again("voids", true);
                frame("voids", kSliceLines);
                if (whole || one) {
                    c_.steps_->map_whole();
                    before->placed = true;
                }
                c_.voids_redraw();
                return "";
            }
            if (c_.voids_->picked_row() != row) c_.voids_->pick_row(*row);
            const auto& at = cat->centres[size_t(*row)];
            preset_on_->set["void"] = json::object{{"at", json::array{at[0], at[1], at[2]}}, {"box", cat->box}};
            preset_again("voids", false);
            frame("void", kFlowLines);
            c_.mark_sources_["void_flow"] = [this](const SliceGeom& g) -> std::optional<MarkLayer> {
                const auto voids = c_.voids_->shown_catalogue();
                const auto k = voids ? c_.voids_->picked_row() : std::nullopt;
                const double radius = k ? ex::presets::void_radius(*voids, *k) : 0;
                if (!c_.current_ || !(radius > 0)) return std::nullopt;
                return sphere_mark(*c_.current_, g, voids->centres[size_t(*k)], radius);
            };
            std::array<double, 3> from = cat->centres[size_t(*row)], to = from;
            for (size_t a = 0; a < 3; a++) from[a] -= kFlowReach * r, to[a] += kFlowReach * r;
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
        },
        .leave = [this, before] {
            c_.mark_sources_.erase("void_flow");
            const Before was = std::exchange(*before, {});
            if (was.placed && preset_back_ && c_.current_) was.back(preset_slice_);
        },
    });
}

}  // namespace lamina::app
