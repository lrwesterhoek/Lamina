// Explore's presets for the map (explore_presets_ui.h) of two fields: the colour is one, the brightness the density's.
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
std::string without(const ex::OutputSet& o, const char* field, const char* why) {
    if (o.dim != 3) return "needs a 3D output";
    if (!o.box) return "needs the box's size";
    const auto names = o.field_names();
    const auto has = [&](const char* f) { return std::find(names.begin(), names.end(), f) != names.end(); };
    return !has(field) ? why : !has("density") ? "needs the density" : "";
}

// a smoothing of one of the grid's cells, in Mpc as the box for it takes it
double one_cell(const ex::OutputSet& o) { return std::max(0.01, std::round(100 * o.length()[0] / double(o.n)) / 100); }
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
}

}  // namespace lamina::app
