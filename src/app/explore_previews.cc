// The first look at a map that takes a while: a stack's plane block-averaged, a grid's coarse copy, a zoom at few points.
#include "explore_tab.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <QChar>
#include <QSpinBox>
#include <QString>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_zoom.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_canvas.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_colours.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_ahead.h"
#include "explore_map_coarse.h"
#include "explore_map_request.h"
#include "explore_map_titles.h"
#include "explore_map_workers.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_voids_ui.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

MapPreviews::MapPreviews(ExploreControls& controls) : c_(controls) {}
MapPreviews::~MapPreviews() = default;

void MapPreviews::build() {
    preview_worker_ = std::make_unique<MapWorker>(
        &c_, [this](std::shared_ptr<MapResult> r, uint64_t serial) { preview_drawn(std::move(r), serial); },
        [](std::string, bool, uint64_t) {},         // (the full map's own making says what is wrong, if anything is)
        nullptr, nullptr, nullptr, [this](MapRequest& q) {
            if (q.preview || q.preview_of || q.zoom) return true;
            if (q.late && coarse_for_ == q.serial) return false;            // (made already)
            std::optional<MapRequest> p;
            if (q.late) {                       // (the first asking still waited here: judged as that one)
                MapRequest first = q;
                first.late = false;
                p = coarse_map(first);
            }
            if (!p) p = coarse_map(q);
            if (p) coarse_for_ = q.serial, q = std::move(*p);
            return p.has_value();
        });
    late_look_ = new QTimer(&c_);
    late_look_->setSingleShot(true), late_look_->setTimerType(Qt::PreciseTimer);
    late_look_->setInterval(kLateLookMs);
    QObject::connect(late_look_, &QTimer::timeout, &c_, [this] {
        auto q = std::exchange(late_for_, nullptr);
        if (!q || q->serial != c_.serial_ || c_.drawn_serial_ >= q->serial || coarse_for_ == q->serial || c_.grid_->shown() || c_.v3d_->shown() || c_.zoom_->shown())
            return;
        if (c_.shown_ && same_plane(*q, c_.shown_->req)) return;          // (its values are on screen: only its colours or arrows are awaited)
        q->late = true;
        preview_worker_->submit(std::move(*q));
    });
}

// whether a stack picture of 'q' (a quick preview, or 'full') goes on screen while the slices are scrolled: only if it
// is no farther from the plane asked for last than the one shown (a full one replaces the same plane's preview)
bool MapPreviews::stack_draws(const MapRequest& q, bool full) const {
    const std::string key = StackAhead::scroll_key(q);
    const int64_t j = q.stack_index;
    if (!stack_want_ || stack_want_->key != key) return full && !previewing_;   // not the stack scrolled now
    if (!stack_drawn_ || stack_drawn_->key != key) return true;
    const int64_t t = stack_want_->k, s = stack_drawn_->k;
    if (std::llabs(j - t) != std::llabs(s - t)) return std::llabs(j - t) < std::llabs(s - t);
    return j == s && full && !stack_drawn_->full;
}

// a stack's plane asked for: the read-ahead window moves to it at once, and when it is not made yet a quick
// block-averaged picture of it is made by the preview worker while the full one is
void MapPreviews::stack_preview(const MapRequest& q) {
    c_.ahead_->planes().want(q);
    if (q.zoom || q.other || c_.grid_->shown() || c_.v3d_->shown()) return;
    stack_want_ = StackShown{StackAhead::scroll_key(q), q.stack_index, false};
    if (c_.ahead_->planes().ready(q)) return;
    MapRequest p = q;
    p.preview = true;
    p.max_side = kStackPreviewSide;
    p.arrows = p.contours = false;
    if (stack_range_ && std::get<0>(*stack_range_) == StackAhead::range_key(q))
        p.preview_range = std::pair<double, double>{std::get<1>(*stack_range_), std::get<2>(*stack_range_)};
    preview_worker_->submit(p);
}

// a grid map that takes a moment is shown from its coarse copy meanwhile (coarse_map: asked and made by the preview worker,
// no arrows over it or contours, the full map's colours when its range is known already). One that was expected to be there
// soon and is not (a disk busy with something else) is asked for again a moment later
void MapPreviews::grid_preview(const MapRequest& q) {
    late_look_->stop(), late_for_.reset();
    if (!q.out || q.out->dim != 3 || !q.hires.empty() || q.zoom || c_.grid_->shown() || c_.v3d_->shown() || c_.zoom_->shown()) return;
    if (c_.ahead_->kept_maps()->has(q) || (StackAhead::grid(q) && c_.ahead_->planes().ready(q))) return;
    preview_worker_->submit(q);
    late_for_ = std::make_shared<MapRequest>(q);
    late_look_->start();
}

// a grid map's coarse preview in: drawn while the map it stands in for is still being read (and nothing newer took the
// view meanwhile); the picture only: the readout, Save and zoom wait for the full plane
void MapPreviews::grid_preview_drawn(std::shared_ptr<MapResult> r) {
    const MapRequest& q = r->req;
    if (q.serial != c_.serial_ || c_.drawn_serial_ >= q.serial || c_.grid_->shown() || c_.v3d_->shown() || c_.zoom_->shown()) return;
    const ex::OutputSet& o = *q.preview_of;
    const ex::OutputSet& c = *q.out;
    MapRequest full = q;
    full.out = q.preview_of, full.other = q.preview_other;
    full.index = q.preview_index, full.thickness = q.preview_thickness;
    MapRequest of = full;
    of.preview_of.reset(), of.preview_other.reset(), of.preview_index = 0, of.preview_thickness = 1;
    if (q.late && c_.shown_ && same_plane(of, c_.shown_->req)) return;        // (its values came meanwhile)
    MapResult whole;                             // (the map it stands in for)
    whole.req = full;
    whole.shown_field = r->shown_field, whole.compared = r->compared;
    const std::string pk = pic_key(full);
    const bool keep = pk == c_.pic_key_ && (c_.shown_ || previewing_);
    previewing_ = true, preview_serial_ = q.serial, preview_map_ = std::make_shared<const MapRequest>(std::move(of));
    if (!c_.first_look_) c_.first_look_ = std::chrono::steady_clock::now();
    coarse_n_ = c.n;
    stack_drawn_.reset();
    c_.shown_.reset(), look_.reset();
    int rest[2] = {0, 1};
    for (int a = 0, k = 0; a < 3; a++)
        if (a != q.axis) rest[k++] = a;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[rest[0]]));
    axes.y_name = QString(QChar("xyz"[rest[1]]));
    if (c.box) {
        const auto lo = c.lo(), len = c.length();
        axes.unit = "Mpc";
        axes.x0 = lo[size_t(rest[0])], axes.x1 = lo[size_t(rest[0])] + len[size_t(rest[0])];
        axes.y0 = lo[size_t(rest[1])], axes.y1 = lo[size_t(rest[1])] + len[size_t(rest[1])];
    } else {
        axes.unit = "cells";
        axes.x0 = 0, axes.x1 = double(o.n), axes.y0 = 0, axes.y1 = double(o.n);
    }
    axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    axes.light = light_ground(*r);
    c_.view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep, true);
    c_.view_->canvas->stands_for(int(o.n));
    c_.pic_key_ = pk, c_.pic_w_ = r->w, c_.pic_h_ = r->h;
    c_.steps_->carry_step(whole, keep);
    c_.view_->canvas->set_contours({}, {});
    c_.view_->canvas->set_prepared(r->prep);
    c_.show_arrows(*r);
    c_.view_->canvas->set_overlay_frame(std::nullopt);
    c_.view_->canvas->set_voids(std::nullopt);
    c_.view_->canvas->set_critical(std::nullopt);
    c_.view_->canvas->set_flow(nullptr);
    c_.presets_->marks_redraw(std::nullopt);
    c_.count_contours({});
    c_.show_bar(*r);
    c_.view_->title->setText(qs(map_title(whole, true) + " · <i>coarse preview</i>"));
    c_.view_->readout->setText(" ");
}

// a stack's quick preview in: the picture and where it is; values, Save and zoom wait for the full plane
void MapPreviews::preview_drawn(std::shared_ptr<MapResult> r, uint64_t) {
    if (r->req.zoom) return zoom_look_drawn(std::move(r));
    if (r->req.preview_of) {
        grid_preview_drawn(std::move(r));
        return;
    }
    if (c_.grid_->shown() || c_.v3d_->shown() || c_.zoom_->shown() || !r->hires) return;
    if (!stack_draws(r->req, false)) return;     // scrolling fast: the slider has moved on meanwhile
    const std::string pk = pic_key(*r);
    const bool keep = pk == c_.pic_key_ && (c_.shown_ || previewing_);
    previewing_ = true, preview_serial_ = r->req.serial, preview_map_.reset();
    coarse_n_ = 0;
    stack_drawn_ = StackShown{StackAhead::scroll_key(r->req), r->req.stack_index, false};
    c_.shown_.reset(), look_.reset();
    const auto& g = *r->hires;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[g.rest[0]]));
    axes.y_name = QString(QChar("xyz"[g.rest[1]]));
    axes.unit = "Mpc";
    axes.x0 = g.e0[0], axes.x1 = g.e0[1], axes.y0 = g.e1[0], axes.y1 = g.e1[1];
    axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    axes.light = light_ground(*r);
    c_.view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep, true);
    c_.pic_key_ = pk, c_.pic_w_ = r->w, c_.pic_h_ = r->h;
    c_.view_->canvas->set_contours({}, {});
    c_.view_->canvas->set_prepared(r->prep);
    c_.show_arrows(*r);
    c_.view_->canvas->set_overlay_frame(std::nullopt);
    c_.view_->canvas->set_voids(std::nullopt);
    c_.view_->canvas->set_critical(std::nullopt);
    c_.view_->canvas->set_flow(nullptr);
    c_.presets_->marks_redraw(std::nullopt);
    c_.count_contours({});
    c_.show_bar(*r);
    c_.view_->title->setText(qs(map_title(*r, true) + " · <i>coarse preview</i>"));
    c_.view_->readout->setText(" ");
}

// The first pixels of a point zoom as a picture of its region, in the colours the zoom will have
void MapPreviews::zoom_look(std::shared_ptr<const ZoomShot> z) {
    if (c_.presets_->phase_on()) return;                   // (its line lies on the slice until the zoom is there)
    const auto on = pointed_at();
    if (!on || !on->req.out || on->req.out->root != z->out->root || c_.grid_->shown() || c_.v3d_->shown() || !c_.zoom_->fits(*z) ||
        (z->out->dim == 3 && z->region.index != c_.index_->value()))
        return;
    MapRequest q = on->req;
    q.serial = c_.serial_;
    q.out = z->out, q.zoom = z;
    q.index = z->region.index;
    q.other.reset(), q.hires.clear();
    q.stack_index = -1;
    q.arrows = q.contours = q.preview = false;
    q.preview_of.reset(), q.preview_range.reset();
    const std::string mode = c_.colours_->range_mode(true);
    q.range_mode = mode == "fixed" ? c_.colours_->auto_range() : mode;
    q.view = q.range_view = {0, 0, 1, 1};
    q.geom = c_.view_->canvas->geom();
    q.geom.view = {0, 0, 1, 1};
    late_look_->stop();
    preview_worker_->submit(q);
}

// ... on screen while its zoom goes on: no values and no Save until that is there; a click and a drag find their place
void MapPreviews::zoom_look_drawn(std::shared_ptr<MapResult> r) {
    const ZoomShot& z = *r->req.zoom;
    if (c_.presets_->phase_on() || !c_.zoom_->running() || r->req.serial != c_.serial_ || c_.grid_->shown() || c_.v3d_->shown()) return;
    previewing_ = true, preview_serial_ = r->req.serial, preview_map_.reset();
    if (!c_.first_look_) c_.first_look_ = std::chrono::steady_clock::now();
    coarse_n_ = std::max(r->w, r->h);
    stack_drawn_.reset();
    c_.shown_.reset();
    look_ = r;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[z.region.rest[0]])), axes.y_name = QString(QChar("xyz"[z.region.rest[1]]));
    axes.unit = "Mpc";
    axes.x0 = z.region.a0[0], axes.x1 = z.region.a0[1], axes.y0 = z.region.a1[0], axes.y1 = z.region.a1[1];
    axes.aspect = 1.0;
    c_.view_->canvas->set_image(r->rgb, r->w, r->h, axes, false);
    c_.pic_key_ = pic_key(*r), c_.pic_w_ = r->w, c_.pic_h_ = r->h;
    c_.view_->canvas->set_contours({}, {});
    c_.view_->canvas->set_prepared(r->prep);
    c_.show_arrows(*r);
    c_.view_->canvas->set_overlay_frame(std::nullopt);
    c_.view_->canvas->set_voids(std::nullopt);
    c_.view_->canvas->set_critical(std::nullopt);
    c_.view_->canvas->set_flow(nullptr);
    c_.presets_->marks_redraw(std::nullopt);
    c_.count_contours({});
    c_.show_bar(*r);
    c_.view_->title->setText(qs(map_title(*r, true) + " · <i>coarse preview</i>"));
    c_.view_->readout->setText(" ");
}

json::object MapPreviews::dump() const {
    json::object d{{"previewing", previewing_}, {"asked", stack_want_ ? stack_want_->k : -1}};
    d["coarse"] = previewing_ ? coarse_n_ : 0;     // a grid map's coarse preview on screen: the copy's cells a side
    d["drawn"] = stack_drawn_ ? json::value(stack_drawn_->k) : json::value(nullptr);
    d["full"] = stack_drawn_ && stack_drawn_->full;
    return d;
}

// a quick picture of the map asked for, where the map itself takes longer
void MapPreviews::preview(const MapRequest& q) {
    stack_want_.reset();
    if (ex::is_stack(q.hires) && q.stack_index >= 0) stack_preview(q);
    else grid_preview(q);
}

// whether the full map 'r', while a newer one is asked for, may not take the picture's place: the preview of a newer plane
// (or one nearer it) stays
bool MapPreviews::preview_stays(const MapResult& r, uint64_t serial) const {
    if (ex::is_stack(r.req.hires) && r.req.stack_index >= 0) return !stack_draws(r.req, true);
    return previewing_ && serial < preview_serial_ && !(preview_map_ && same_plane(r.req, *preview_map_));
}

// the full map 'r' takes the picture's place; true: a preview's
bool MapPreviews::full_drawn(const MapResult& r) {
    if (ex::is_stack(r.req.hires) && r.req.stack_index >= 0) {
        stack_drawn_ = StackShown{StackAhead::scroll_key(r.req), r.req.stack_index, true};
        stack_range_ = std::make_tuple(StackAhead::range_key(r.req), r.lo, r.hi);
    } else {
        stack_drawn_.reset();
    }
    look_.reset();
    return std::exchange(previewing_, false);
}

std::shared_ptr<MapResult> MapPreviews::pointed_at() const { return c_.shown_ ? c_.shown_ : previewing_ ? look_ : nullptr; }

}  // namespace lamina::app
