// The Explore tab at rest: the maps that one more click is likely to ask for, the overlays and the whole grids, made ahead.
#include "explore_tab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QSpinBox>

#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/cube_cache.h"
#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/base/util.h"
#include "../analysis/explore/whole_loads.h"
#include "../analysis/explore/work_turns.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_canvas_strokes.h"
#include "explore_colours.h"
#include "explore_critical_ui.h"
#include "explore_full_load.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_ahead.h"
#include "explore_map_arrows.h"
#include "explore_map_coarse.h"
#include "explore_map_ranges.h"
#include "explore_map_request.h"
#include "explore_map_workers.h"
#include "explore_outputs.h"
#include "explore_previews.h"
#include "explore_voids_ui.h"
#include "quiet_work.h"
#include "text.h"
#include "wrap_row.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;
namespace json = boost::json;

MapsAhead::MapsAhead(ExploreControls& controls) : c_(controls) {}
MapsAhead::~MapsAhead() = default;

void MapsAhead::build(WrapRow* row) {
    load_note_ = new QLabel;
    load_note_->setStyleSheet("color: gray");
    load_note_->setVisible(false);
    row->addWidget(load_note_);
    kept_maps_ = std::make_shared<KeptMaps>();
    const int workers = int(Env::integer("LAMINA_STACK_WORKERS", 3));
    planes_ = std::make_unique<StackAhead>(workers > 0 ? workers : 3, kept_maps_);
    auto* load_tick = new QTimer(&c_);
    load_tick->setInterval(500);
    QObject::connect(load_tick, &QTimer::timeout, &c_, [this] { load_note(); });
    loader_ = std::make_unique<FullLoader>(&c_, [this, load_tick] {
        load_note();
        if (loader_ && loader_->running()) load_tick->start();
        else load_tick->stop();
        if (loader_ && loader_->idle())   // (after the call: preload_next starts a load, which calls back)
            QTimer::singleShot(0, &c_, [this] {
                preload_next();
                if (loader_ && loader_->idle()) look_ahead();      // (planes that were a long read may be short ones now)
                // nothing more to load: the overlays' search ahead, which waited for the loads, may go now (its
                // timer ran out during them and nothing else would start it again)
                if (overlays_ahead_ && loader_ && loader_->idle() && !overlays_ahead_->isActive())
                    overlays_ahead_->start(2000);
            });
    });
    // the voids and the critical points of the map shown found ahead once the view has settled, and
    // once the quiet thread has made what the maps themselves may need next
    overlays_ahead_ = new QTimer(&c_);
    overlays_ahead_->setSingleShot(true);
    overlays_ahead_->setInterval(2000);
    QObject::connect(overlays_ahead_, &QTimer::timeout, &c_, [this] {
        if (Env::flag("LAMINA_NO_QUIET_WORK")) {
            overlays_ahead();
            return;
        }
        QuietWork::app().want("overlays", {{"search", [self = QPointer<ExploreControls>(&c_)](const std::atomic<bool>&) {
            if (auto* app = QCoreApplication::instance())
                QMetaObject::invokeMethod(app, [self] { if (self) self->ahead_->overlays_ahead(); }, Qt::QueuedConnection);
        }}}, 9);
    });
}

// the whole cube's range of a map shown in colours for now, found on a thread of its own and at full speed: the map is
// drawn again once it is known (provisional_found). LAMINA_NO_RANGE_AHEAD=1: none
void MapsAhead::range_wanted(const MapRequest& q) {
    if (Env::flag("LAMINA_NO_RANGE_AHEAD")) return;
    if (!range_now_)
        range_now_ = std::make_unique<RangeWorker>(&c_, [this](const MapRequest& of, bool ok) {
            // (another map's range not found: this one's is still coming)
            if (ok || !c_.shown_ || range_key(c_.shown_->req) == range_key(of)) provisional_found(ok);
        });
    range_now_->want({q, q.out->smooth_cells(q.smooth_mpc)});
}

// the map of 'q' in another field, as the Field menu would show it: its component, look and range
std::optional<MapRequest> MapsAhead::in_field(const MapRequest& q, const std::string& name, const std::string* component) const {
    const ex::OutputSet& o = *q.out;
    MapRequest g = q;
    g.field = name;
    const std::vector<std::string> all = ex::map_components(o, name);
    std::string keep = component ? *component : ss(c_.component_kept_.isEmpty() ? c_.component_->currentData().toString() : c_.component_kept_);
    const int at = component ? 0 : c_.component_at(all, name, &keep);
    const std::string c = component ? *component : all.empty() ? "" : all[size_t(std::max(0, at))];
    const bool compared = bool(q.other);
    g.vectors = c == ex::kVectors && !compared;
    g.component = c == ex::kVectors ? "norm" : c;
    g.gradient = o.is_ps() && ex::is_gradient_field(name) ? ss(c_.ps_gradient_->currentData().toString()) : std::string("stored");
    if (compared) g.gradient = o.shared_gradient(*q.other, name, g.gradient);
    g.symmetric = o.diverging(name, g.component);
    GridPanelSpec look;                             // (as a panel of the figure grid takes its field's own look)
    look.out = q.out, look.field = name, look.component = g.component, look.vectors = c == ex::kVectors;
    c_.colours_->panel_look(look);
    g.cmap = look.cmap, g.log = look.log, g.clip = look.clip;
    g.fixed = compared ? q.fixed : look.fixed;
    if (g.fixed && !compared) g.range_mode = c_.colours_->auto_range(), g.range_view = {0, 0, 1, 1};
    if (!ex::average_why_not(name).empty()) g.thickness = 1;
    g.arrows = c_.vectors_->isChecked() && !compared && !g.vectors && !arrows_of(o, name).empty();
    g.contours = c_.contours_->isChecked() && ct::why_not(name, g.cmap, compared).empty();
    g.light = c_.colours_->lit(o, name, compared || c == ex::kVectors);
    const std::string of = g.arrows ? arrows_of(o, name) : "";
    if (of == "velocity" || of == "velocity_rho") g.frame = c_.void_frame(), g.voids = c_.void_frames();
    class_look(g, compared);
    return g;
}

// one more click away from the map 'q', the likeliest first. A guess that turns out otherwise costs nothing but its making:
// a map is taken only for its very own request
std::vector<MapRequest> MapsAhead::next_maps(const MapRequest& q) const {
    std::vector<MapRequest> next;
    if (!q.out || q.zoom || !q.hires.empty() || q.preview || q.preview_of || q.out->dim != 3) return next;
    const ex::OutputSet& o = *q.out;
    const bool cube3 = smoothed_cube(q);            // (its cube is in memory: other slices of it cost nothing)
    // the next slices where no window of them is kept (StackAhead::grid)
    if (!StackAhead::grid(q))
        for (const int by : {slice_step_, -slice_step_})
            if (q.index + by >= 0 && q.index + by < o.n) next.push_back(q), next.back().index += by;
    for (int a = 0; a < 3; a++)
        if (a != q.axis) {
            next.push_back(q);
            MapRequest& g = next.back();
            g.axis = a;
            if (g.range_mode == "zoom") g.range_mode = c_.colours_->auto_range(), g.range_view = {0, 0, 1, 1};
        }
    if (cube3) return next;
    // the other fields, those beside this one in the menu first
    std::vector<std::string> names;
    const int here = c_.field_->currentIndex();
    for (int by = 1; by < c_.field_->count(); by++)
        for (const int i : {here + by, here - by})
            if (i >= 0 && i < c_.field_->count()) names.push_back(ss(c_.field_->itemData(i).toString()));
    const auto add = [&](std::optional<MapRequest> g) {
        if (g) next.push_back(std::move(*g));
    };
    for (size_t i = 0; i < names.size() && i < 2; i++) add(in_field(q, names[i], nullptr));
    // a step of Redshift: the same map at its place there
    if (!q.other)
        for (const auto& to : c_.outputs_->near_outputs()) {
            const auto has = to->field_names();
            if (to->dim != 3 || std::find(has.begin(), has.end(), q.field) == has.end()) continue;
            MapRequest g = q;
            g.out = to;
            g.index = c_.keep_frac_ >= 0 ? std::min<int64_t>(to->n - 1, int64_t(c_.keep_frac_ * double(to->n))) : to->n / 2;
            if (c_.slab_mpc_ && to->box)
                g.thickness = std::clamp<int64_t>(std::llround(*c_.slab_mpc_ / to->cell(q.axis)), 1, c_.thickness_->maximum());
            if (to->n != o.n) g.view = g.geom.view = {0, 0, 1, 1};
            if (const auto f = in_field(g, q.field, nullptr)) next.push_back(*f);
        }
    for (size_t i = 2; i < names.size(); i++) add(in_field(q, names[i], nullptr));
    // the field's other components (a tensor's first few)
    const std::vector<std::string> all = ex::map_components(o, q.field);
    for (size_t i = 0; i < all.size() && i < 5; i++)
        if (all[i] != shown_as(q)) add(in_field(q, q.field, &all[i]));
    // the smoothing a step either side
    const double step = c_.smooth_->singleStep() * (o.box ? 1.0 : c_.cell_mpc(o));
    if (c_.smooth_->isEnabled())
        for (const double mpc : {q.smooth_mpc + step, q.smooth_mpc - step}) {
            if (mpc < -1e-12 || mpc > c_.smooth_->maximum() * (o.box ? 1.0 : c_.cell_mpc(o)) + 1e-9) continue;
            next.push_back(q);
            next.back().smooth_mpc = std::max(0.0, mpc);
        }
    if (!q.contours && ct::why_not(q.field, q.cmap, bool(q.other)).empty()) next.push_back(q), next.back().contours = true;
    return next;
}

// ... made on the quiet thread once the view rests, each only while all it reads is short (else its coarse copy read, which
// is shown first)
void MapsAhead::look_ahead() {
    const lamina::OneLook once;
    static constexpr int64_t kMostRead = int64_t(7e8), kQuickRead = int64_t(5e7);   // bytes: a map; one that is there at once
    static constexpr std::chrono::milliseconds kRestStepping{2000};
    std::vector<QuietWork::Job> jobs;
    if (c_.shown_ && !c_.shown_->provisional && c_.drawn_serial_ == c_.serial_ && !c_.previews_->previewing() && !c_.grid_->shown() && !c_.v3d_->shown()) {
        const bool ranges = !Env::flag("LAMINA_NO_RANGE_AHEAD"), maps = !Env::flag("LAMINA_NO_GRID_AHEAD") && !Env::flag("LAMINA_NO_KEPT_MAPS");
        MapRequest q = c_.shown_->req;
        q.serial = 0;
        const std::vector<MapRequest> next = next_maps(q);
        // first the coarse copies that a far slice of this field, and the fields computed from the velocity, are shown from
        // while they are made (coarse_map), where that takes long
        const auto copy_of = [&](const MapRequest& g) {
            jobs.push_back({"copy|" + g.out->root + "|" + g.field + "|" + g.gradient, [g](const std::atomic<bool>&) {
                ex::MapAsk far_ask = map_ask(g);
                far_ask.axis = 2, far_ask.index = (g.index + g.out->n / 2) % g.out->n;
                const ex::MapCost far = ex::map_cost(*g.out, far_ask);
                if (far.pass || far.read > kQuickRead) ex::warm_preview(g.out, g.field, g.component, g.gradient, preview_levels());
            }});
        };
        if (maps && !next.empty()) {
            copy_of(q);
            const auto computed = std::find_if(next.begin(), next.end(), [&](const MapRequest& g) {
                return g.out == q.out && g.field != q.field && g.out->computes_mean_field(g.field, g.gradient);
            });
            if (computed != next.end()) copy_of(*computed);
        }
        for (const MapRequest& g : next) {
            // another field of this output that is computed from the velocity: first the whole cube's range of it, a pass
            // over that grid which every later map of the field gains from (it goes on beside the maps asked for, which go
            // first). Of a slab it would take a pass for every 16 planes of each slab
            if (ranges && g.out == q.out && g.field != q.field && !g.other && g.thickness == 1 && g.range_mode == "cube" && !g.fixed &&
                g.out->computes_mean_field(g.field, g.gradient))
                jobs.push_back({"range|" + range_planes_of(g), [g](const std::atomic<bool>&) {
                    if (range_cost(g).pass) whole_cube_range(g, g.out->smooth_cells(g.smooth_mpc), std::make_pair(g.axis, g.index));
                }, true});
            if (!maps) continue;
            jobs.push_back({StackAhead::family(g) + std::to_string(g.index), [kept = kept_maps_, g](const std::atomic<bool>& stop) {
                if (kept->has(g)) return;
                const ex::MapCost cost = whole_cost(g);
                if (cost.pass || cost.read > kMostRead) {
                    ex::warm_preview(g.out, g.field, g.component, g.gradient, preview_levels());
                    return;
                }
                const auto from = kept->values(g);
                const auto r = from ? map_redone(*from, g, true, &stop) : make_map(g, true, &stop);
                if (r && !stop) kept->put(r);
            }});
        }
    }
    // (slices stepped through one by one: the next of them is likelier than another field, and those are StackAhead's)
    if (c_.shown_ && !(ahead_of_ && same_plane(c_.shown_->req, *ahead_of_))) {
        stepped_ = ahead_of_ && StackAhead::scroll_key(c_.shown_->req) == StackAhead::scroll_key(*ahead_of_);
        ahead_of_ = std::make_shared<const MapRequest>(c_.shown_->req);
    }
    QuietWork::app().want("map", std::move(jobs), 0, stepped_ ? kRestStepping : QuietWork::kRest);
}

// the overlays likely asked for next, one search at a time, the critical points first (the quicker search: the Mac's 5 s
// against the 1024^3 voids' 66 s, so the first tick is ready soonest; each search's end comes back here for the next): those
// not ticked for the map shown, those ticked for the next output of the Redshift menu and the smoothings beside the map's.
// Only while the view has settled, no map is coming and no grid loads. The searches themselves wait for no DTFE run and
// enough free memory (VoidsPanel::ahead, CritPanel::ahead)
void MapsAhead::overlays_ahead() {
    if (!c_.shown_ || c_.drawn_serial_ != c_.serial_ || c_.provisional_ || c_.render_pending_ || c_.lines_stale_ || c_.previews_->previewing() || c_.grid_->shown() ||
        c_.v3d_->shown() || (loader_ && !loader_->idle()))
        return;
    c_.v3d_->look_ahead();
    if (c_.voids_->searching() || c_.crit_->searching()) return;
    const auto near = c_.outputs_->near_outputs();
    const std::shared_ptr<const ex::OutputSet> next = near.empty() ? nullptr : near.front();
    if (c_.voids_->running() && c_.voids_->ahead(next)) return;         // (it goes on)
    const double step = c_.shown_->req.smooth_mpc > 0 && c_.shown_->req.smooth_mpc == c_.smoothing() ? c_.smooth_->singleStep() : 0;
    if (!c_.crit_->ahead(next, step)) c_.voids_->ahead(next);
}

// the whole cube's range of the map shown in its own colours for now (provisional) found: the map drawn again in it
// (nothing newer asked for: that one takes the range itself); not found: the map keeps its own colours
void MapsAhead::provisional_found(bool ok) {
    if (!c_.provisional_ || !c_.shown_ || !c_.shown_->provisional) return;
    if (!ok) {
        c_.provisional_ = false;
        return;
    }
    // (another map's range: this one's, or its brightness's, is still coming)
    if (const MapRequest& q = c_.shown_->req; (q.range_mode == "cube" && !q.fixed && !kept_cube_range(q)) || light_wanted(q)) return;
    if (c_.drawn_serial_ == c_.serial_ && !c_.render_pending_ && !c_.lines_stale_) c_.render();
}

// the output's other grids loaded ahead, one at a time while nothing else loads, in its fields' order: each only while
// it fits the room left in the cube budget (a preload never pushes a kept grid out); LAMINA_NO_PRELOAD=1: none
void MapsAhead::preload_next() {
    const lamina::OneLook once;
    if (!loader_ || !c_.current_ || c_.current_->dim != 3) return;
    loader_->stop_preload(c_.current_->root);
    if (!loader_->idle() || Env::flag("LAMINA_NO_PRELOAD")) return;
    const int64_t n = c_.current_->n;
    for (const auto& f : c_.current_->files) {
        std::optional<ex::FullLoadPlan> plan;
        try {
            const auto comps = ex::components(f.name, c_.current_->ncomp(f.name), c_.current_->dim);
            plan = ex::full_load_plan(c_.current_, f.name, comps.empty() ? std::string("norm") : comps.front());
        } catch (const std::exception&) {
            plan.reset();
        }
        if (!plan || loader_->preloaded(plan->key)) continue;
        // a slow disk (a USB disk such as the T7): only the velocity grid the derived fields read whole; the others are
        // read when a map asks (the Mac's T7: ~34 GB, ~40 s of reads ahead otherwise, in the way of the maps' own)
        if (plan->slow_disk && !plan->feeds_derived) continue;
        const int64_t keeps = plan->kind == "cube" ? plan->bytes : n * n * n * 4;
        if (keeps > ex::cube_room()) continue;
        loader_->preload(std::move(*plan));
        return;
    }
}

void MapsAhead::maybe_load_full(const MapRequest& q) {
    std::optional<ex::FullLoadPlan> plan;
    if (q.hires.empty() && !q.other && q.out) {
        try {
            plan = ex::full_load_plan(q.out, q.field, q.component, q.gradient);
            if (plan && q.vectors && plan->kind == "component") plan.reset();       // (it takes two of them)
        } catch (const std::exception&) {
            plan.reset();
        }
    }
    loader_->want(std::move(plan));
}

void MapsAhead::load_note() {
    const FullLoader::Job* job = loader_ ? loader_->running() : nullptr;
    if (!job) {
        load_note_->setText("");
        load_note_->setVisible(false);
        return;
    }
    const int64_t done = job->progress->done.load(), total = job->progress->total.load();
    const int64_t all = total > 0 ? total : std::max<int64_t>(1, job->plan.bytes);
    const int axis = c_.axis_->currentIndex();
    std::string other;
    for (int i = 0; i < 3; i++)
        if (i != axis) other += std::string(other.empty() ? "" : " and ") + "xyz"[i];
    char b[160];
    const int pct = int(std::min<int64_t>(100, 100 * done / all));
    if (job->preload) std::snprintf(b, sizeof b, "%s loading ahead: %d%%", job->plan.label.c_str(), pct);
    else if (job->plan.for_derived) std::snprintf(b, sizeof b, "velocity grid loading: %d%%", pct);
    else std::snprintf(b, sizeof b, "%s planes loading: %d%%", other.c_str(), pct);
    load_note_->setText(b);
    load_note_->setVisible(true);
}

void MapsAhead::dump(json::object& d) const {
    const FullLoader::Job* j = loader_ ? loader_->running() : nullptr;
    auto load_of = [&](const FullLoader::Job& job) {
        return json::object{{"kind", job.plan.kind}, {"key", job.plan.key}, {"bytes", job.plan.bytes},
                            {"done", job.progress->done.load()}, {"note", ss(load_note_->text())},
                            {"waiting", loader_->waiting() != nullptr}};
    };
    d["full_load"] = j && !j->preload ? json::value(load_of(*j)) : json::value(nullptr);     // (the map's own)
    d["preload"] = j && j->preload ? json::value(load_of(*j)) : json::value(nullptr);       // (another grid's, ahead)
    d["full_load_error"] = loader_ ? loader_->last_error : std::string();
}

void MapsAhead::neighbours_ahead(const MapResult& r) {
    if (ex::is_stack(r.req.hires) && r.req.stack_index >= 0) return;
    // a plane of the grid itself: its neighbours made ahead (the window moves with it; another field, colours or
    // axis starts a new one)
    // (a map in its own colours for now: not until it is drawn in the cube's, which the planes ahead take; beside a run
    // only where the next one takes little)
    const auto light = [&] {
        MapRequest next = r.req;
        next.index = next.index + 1 < next.out->n ? next.index + 1 : std::max<int64_t>(0, next.index - 1);
        try {
            const ex::MapCost cost = whole_cost(next);
            return !cost.pass && cost.read < int64_t(256e6);
        } catch (const std::exception&) {
            return false;
        }
    };
    if (StackAhead::grid(r.req) && !c_.v3d_->shown() && !r.provisional && !Env::flag("LAMINA_NO_GRID_AHEAD") &&
        (!ex::cubes_capped() || light()))
        planes_->want(r.req);
}

bool MapsAhead::loads_idle() const { return loader_ && loader_->idle(); }

void MapsAhead::forget_preloads() { loader_->forget_preloads(); }

// (the range still looked for is the one of the map 'q' now)
void MapsAhead::range_turns_to(const MapRequest& q) {
    if (range_now_) range_now_->turn_to(q);
}

void MapsAhead::overlays_soon(int ms) { overlays_ahead_->start(ms); }

void MapsAhead::end_loads() { loader_.reset(); }

}  // namespace lamina::app
