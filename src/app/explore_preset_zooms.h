// What the presets of the zooms share (explore_presets_ui.h): what was there before one, the walls between voids
// (explore_preset_zooms.cc), the nested zooms and the close-ups (explore_preset_close_ups.cc).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <QComboBox>
#include <QFormLayout>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/void_shapes.h"
#include "../analysis/explore/void_targets.h"
#include "../analysis/voids/void_tables.h"
#include "explore_grid_ui.h"
#include "explore_layers.h"
#include "explore_presets_ui.h"
#include "explore_tab.h"
#include "explore_tables.h"
#include "explore_void_basins.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "text.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;
namespace tg = lamina::explore::targets;

inline constexpr const char* kWalls = "lowest_wall";
inline constexpr const char* kIntoWall = "into_wall";
inline constexpr const char* kFold = "box_void_wall_fold";
inline constexpr const char* kClose = "void_close";
inline constexpr const char* kInto = "into_void";
inline constexpr const char* kCluster = "into_cluster";
inline constexpr const char* kStreams = "cluster_streams";
inline constexpr double kPast = 1.3;             // of a void's own radius: out to the walls around it
inline constexpr int kPanelSide = 1600;          // point values along a side of a nested zoom's panels: no screen shows more
inline constexpr int kCoreSide = 800;            // ... where the last one is a cluster's core: thousands of streams at every point

inline std::string number(const char* form, double v) {
    char b[64];
    std::snprintf(b, sizeof b, form, v);
    return b;
}

// why this output has no such picture ('': it has), as the menu says it
inline std::string box_why(const ex::OutputSet& o) {
    return o.dim != 3 ? "needs a 3D output" : !o.has("density") ? "needs the density" : !o.box ? "needs the box's size"
         : !o.wraps() ? "needs a whole periodic box" : !ex::voids_applicable(&o).empty() ? "needs a cubic box" : "";
}

struct MapPresets::ZoomPresets {
    explicit ZoomPresets(ExploreControls& c) : x(c) {}
    ~ZoomPresets() {
        stop = true;
        if (thread.joinable()) thread.join();
    }
    ExploreControls& x;
    bool on(const char* id) const { return x.presets_->preset_on_ && x.presets_->preset_on_->id == id; }

    // ---- the slice, the map's zoom and the nested zoom as they stood before the preset, and as it set them
    struct Before {
        std::shared_ptr<const ex::OutputSet> out;
        std::function<void(bool)> slice;             // puts it and the map's zoom back
        std::optional<GridPanel::NestedLook> nested;
    };
    std::optional<Before> before;
    GridPanel::NestedLook opening;               // the nested zoom before a preset opened it
    int axis = -1, index = -1;                   // where it set the slice, on a grid of n cells a side
    int64_t n = 1;
    std::set<int> known;                         // the map's zoom steps (their ids) that were there before it, or are its own
    void take_before(bool for_nested) {
        before = Before{x.current_, x.steps_->slice_kept(), for_nested ? std::optional(opening) : std::nullopt};
        axis = index = -1;
        known.clear();
        for (const ZoomStep& s : x.zoom_->steps()) known.insert(s.id);
    }
    void put_back();
    void slice(int on_axis, int64_t at) {
        axis = on_axis, index = int(at), n = x.current_->n;
        if (x.axis_->currentIndex() != axis) x.axis_->setCurrentIndex(axis);
        if (x.index_->value() != index) x.index_->setValue(index);
    }

    // ---- the walls between voids: on the map, or as a nested zoom
    bool on_walls() const { return on(kWalls) || on(kIntoWall); }
    struct Read {
        std::string file, error;
        std::shared_ptr<const ex::tables::Tree> tree;    // (nor an error: on its way)
    };
    Read read;                                   // the voids' table
    std::string table;                           // its file, once 'walls' are of it ('': none)
    std::shared_ptr<const VoidLook> pair;        // the two voids of the wall gone to
    std::shared_ptr<const ex::OutputSet> of;
    std::vector<tg::Wall> walls;
    size_t at = 0;
    std::optional<int64_t> picked;               // the void that was chosen when it last went to a wall
    QWidget* row = nullptr;
    QLabel* count = nullptr;
    QPushButton *previous = nullptr, *next = nullptr;
    void forget_walls() { read = {}, table.clear(), of.reset(), walls.clear(), pair.reset(), at = 0, picked.reset(); }
    const tg::Wall* wall() const {
        return on_walls() && of && of == x.current_ && at < walls.size() ? &walls[at] : nullptr;
    }
    // ... where the slice shows it: across its axis, between the two centres
    const tg::Wall* wall_on(int slice_axis, double position, double half) const {
        const tg::Wall* w = wall();
        if (!w || slice_axis != w->axis) return nullptr;
        const size_t a = size_t(w->axis);
        const double lo = of->lo()[a];
        const auto [first, last] = std::minmax({w->from[a], w->at[a], w->to[a]});
        return position > lo + first - half * 1.001 && position < lo + last + half * 1.001 ? w : nullptr;
    }
    // the row under the menu: the walls' buttons, or what is being made ('': nothing)
    void say(const std::string& making = "") {
        const tg::Wall* w = wall();
        row->setVisible(w || !making.empty());
        previous->setVisible(w), next->setVisible(w);
        count->setText(w ? QString("%1 of %2").arg(at + 1).arg(walls.size()) : qs(making));
        if (w) previous->setEnabled(at > 0), next->setEnabled(at + 1 < walls.size());
    }
    double sigma() const { return x.voids_->sigma(); }
    VoidTables::Asked asked() const { return x.tables_->tree(x.current_, sigma(), ex::tables::kCells); }
    void read_table(const std::string& file);
    ViewPreset::Placed place_wall();
    void go(size_t k);
    void dress_wall(GridRequest& q) const;
    void again();
    std::optional<MarkLayer> marks(const SliceGeom& g) const;

    // ---- the fold in a void
    struct Found {
        std::string key;
        std::optional<tg::Fold> fold;            // (none: no wall there)
        std::string why;
    };
    std::list<Found> found;                      // the last ones, the newest first
    std::thread thread;
    std::atomic<bool> stop{false};
    std::string finding;                         // the one the thread looks for ('': none)
    std::optional<int64_t> void_shown;
    std::shared_ptr<const ex::OutputSet> void_of;            // ... of this output
    std::string void_key;                        // ... and its catalogue
    std::map<int, ex::Square> squares;           // as placed: the panels that show others have no name
    VoidBasins::Have have;                       // the voids' own shapes, when it was last placed
    // how large a void is taken to be: to a little past its own shape's edge, where its walls are
    double reach(const ex::VoidCatalogue& c, int64_t row) const { return have.shapes && have.shapes->has(row) ? kPast * have.shapes->radius[size_t(row)] : c.r_v[size_t(row)]; }
    std::vector<int64_t> voids_of(const ex::VoidCatalogue& c) const;
    ViewPreset::Placed place_fold();
    // a nested zoom's panels: the whole slice, then these squares of it, each inside the one before; the fields they show,
    // their names (of squares moved by hand: none)
    ex::Square around(const std::array<double, 3>& place, double half);
    void nest(const std::vector<ex::Square>& at, const std::vector<const char*>& fields, std::vector<std::string> names);
    std::vector<std::string> names;
    void name_panels(GridRequest& q) const;
    void find(const std::string& key, const std::array<double, 3>& centre, double radius);
    void show_fold(const tg::Fold* fold, const ex::VoidCatalogue& c, int64_t row);
    void dress(GridRequest& q) const;
    bool is_shown(const std::shared_ptr<const ex::OutputSet>& o) const { return void_of && o->root == void_of->root; }

    // ---- close up: one void on the map, and nested zooms into a void and into a cluster (explore_preset_close_ups.cc)
    json::object zoomed(const char* cmap, int side = kPanelSide) const;
    std::string near;                            // what is shown: the void or cluster, of what, on which axis ('': nothing yet)
    bool values = false;                         // ... its values at full detail were asked for
    std::optional<int64_t> void_at(const ex::VoidCatalogue& c);        // the void it is about, once its shape is there ('coming')
    std::string coming;
    ViewPreset::Placed place_close();
    ViewPreset::Placed place_into();
    void dress_into(GridRequest& q) const;
    // the clusters of an output, the heaviest first, and the one shown: its density, or the streams there
    bool on_cluster() const { return on(kCluster) || on(kStreams); }
    struct Clusters {
        std::string root, error;
        std::vector<ex::presets::Cluster> list;
        std::shared_ptr<ex::vol::Progress> reading;          // (null: read)
    };
    Clusters clusters;
    size_t cluster = 0;
    QFormLayout* form = nullptr;
    QComboBox* cluster_box = nullptr;            // under the Preset menu
    void list_clusters();
    ViewPreset::Placed place_cluster();
    void dress_cluster(GridRequest& q) const;
};

}  // namespace lamina::app
