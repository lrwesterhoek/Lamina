// What the Explore tab's views keep for their next pictures, and what they let go of for a job or when the memory runs short.
#include "../analysis/explore/cache_memory.h"
#include "explore_tab.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>

#include <QTimer>

#include "../analysis/explore/cube_cache.h"
#include "../analysis/explore/explore_flow.h"
#include "../analysis/base/free_later.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/slice_marks.h"
#include "../analysis/base/util.h"
#include "../analysis/voids/void_tables.h"
#include "../analysis/explore/volume3d.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_caches.h"
#include "explore_critical_ui.h"
#include "explore_grid_ui.h"
#include "explore_map_ahead.h"
#include "explore_map_ranges.h"
#include "explore_marks_ui.h"
#include "explore_presets_ui.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "quiet_work.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

// What the views keep for their next pictures. The order is that of limit(): the quickest to make again first
void KeptCaches::register_caches() {
    using Bytes = std::function<int64_t()>;
    const auto whole = [](Bytes drop) { return [drop = std::move(drop)](bool) { return drop(); }; };
    kept_ = {
        {"maps ahead", [this] { return c_.ahead_->planes().held(); }, [this](bool all) {
             if (!all) return c_.ahead_->planes().pressure(false);
             c_.ahead_->planes().stop();
             return c_.ahead_->planes().clear();
         }},
        {"maps", [this] { return c_.ahead_->kept_maps()->held(); }, whole([this] { return c_.ahead_->kept_maps()->clear(); })},
        {"figure grid", grid_memo_held, whole(drop_grid_memo)},
        {"colour ranges", range_planes_held, whole(drop_range_planes)},
        {"void tables", ex::tables::held, whole(ex::tables::drop)},
        {"3D view", [this] { return c_.v3d_->held(); }, whole([this] { return c_.v3d_->let_go(); })},
        {"volumes", ex::vol::volumes_held, whole(ex::vol::drop_volumes)},
        {"3D presets", ex::presets::held, whole(ex::presets::drop)},
        {"flow lines", ex::flow::flow_grids_held, whole(ex::flow::drop_flow_grids)},
        {"tides", ex::marks::tides_held, whole(ex::marks::drop_tides)},
        {"grids", ex::cubes_held, [](bool all) { return all ? ex::drop_cubes() : ex::trim_cubes(); }},
        {"voids", [this] { return c_.voids_->held(); }, whole([this] { return c_.voids_->let_go(); })},
        {"critical points", [this] { return c_.crit_->held(); }, whole([this] { return c_.crit_->let_go(); })},
        // (the zooms and nested squares not shown; 'all': the values of Back's steps too, but the last)
        {"zooms", [this] { return int64_t(c_.zoom_->held_bytes() + c_.grid_->zoom_held()); },
         [this](bool all) {
             const double any = std::numeric_limits<double>::infinity();
             return int64_t(c_.zoom_->let_go(any, all ? 1 : SIZE_MAX) + c_.grid_->zoom_let_go(any));
         }, true},
    };
}

int64_t KeptCaches::bytes() const {
    int64_t n = 0;
    for (const KeptCache& c : kept_) n += c.bytes();
    return n;
}

json::object KeptCaches::dump() const {
    json::object d;
    for (const KeptCache& c : kept_) d[c.name] = c.bytes();
    return d;
}

// (each cache has a limit of its own; those together would let a long session of slices, flow lines and zooms of large grids
// fill the memory)
int64_t KeptCaches::limit() {
    const double most = kKeptShare * physical_memory_bytes();
    const auto over = [&] { return double(bytes()) > most; };
    c_.ahead_->planes().leave_room(most - double(bytes() - c_.ahead_->planes().held()));      // (else they would be made, let go of and made again)
    if (!over()) return 0;
    int64_t freed = 0;
    for (const bool all : {false, true})
        for (const KeptCache& c : kept_)
            if (over()) freed += c.let_go(all);
    give_memory_back();
    return freed;
}

// (every cache hands over what it lets go of, free_later.h: the run starts once that is free, RunPanel::start)
int64_t KeptCaches::job_started(bool heavy) {
    QuietWork::app().hold(true);                    // (nothing is made ahead beside a run)
    // the caps first: a reader or 3D worker that finishes in between stores nothing uncapped
    ex::vol::cap_volumes(true);
    cap_range_planes(true);
    cap_grid_memo(true);
    c_.ahead_->kept_maps()->cap(true);
    c_.voids_->stop_ahead(), c_.crit_->stop_ahead();
    ex::cap_cubes(true);
    c_.marks_->forget();
    c_.server_->drop_ahead();
    int64_t freed = 0;
    for (const KeptCache& c : kept_)
        if (heavy || !c.of_a_run) freed += c.let_go(!c.of_a_run);
    if (heavy) c_.voids_->stop_search();
    if (heavy) {
        c_.marks_->stop();
        if (c_.tables_->busy()) c_.tables_->stop_for_job(), c_.v3d_->tables_stopped();
        QTimer::singleShot(0, &c_, [this] {        // (a preset that waits for one of them says so)
            c_.presets_->preset_waited();
        });
    }
    c_.ahead_->forget_preloads();
    give_memory_back();
    return freed;
}

void KeptCaches::job_ended() {
    c_.stacks_->copies_made();
    QuietWork::app().hold(false);
    c_.ahead_->overlays_soon(2000);
    ex::cap_cubes(false);
    ex::vol::cap_volumes(false);
    c_.ahead_->kept_maps()->cap(false);
    cap_range_planes(false);
    cap_grid_memo(false);
    // the output's grids loaded ahead again, now that they fit (nothing else would start it before the next map)
    QTimer::singleShot(0, &c_, [this] {
        if (c_.ahead_->loads_idle()) c_.ahead_->preload_next();
    });
}

int64_t KeptCaches::memory_pressure(bool critical) {
    QuietWork::app().clear();
    c_.voids_->stop_ahead(true), c_.crit_->stop_ahead(true);         // (up to 20 bytes a cell each, asked for by nobody)
    c_.server_->drop_ahead();
    if (critical) c_.marks_->forget();
    int64_t freed = critical ? c_.ahead_->planes().pressure(true) : 0;         // (... and at first only the nearest planes are made again)
    for (const KeptCache& c : kept_) freed += c.let_go(critical);
    give_memory_back();
    return freed;
}

}  // namespace lamina::app
