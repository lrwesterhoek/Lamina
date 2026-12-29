// What stands under the Explore tab's map: the readout under the mouse, the streams at a point clicked, read from the
// tessellation, and the void chosen with its slice and its close-up.
#include "explore_tab.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QSpinBox>
#include <QString>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_server.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/base/grid.h"
#include "../analysis/grids/query_client.h"
#include "explore_3d_ui.h"
#include "explore_answer_ui.h"
#include "explore_answers.h"
#include "explore_canvas.h"
#include "explore_critical_ui.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_request.h"
#include "explore_map_titles.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_voids_ui.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

void MapAnswers::hover(int x, int y) {
    hover_x_ = x, hover_y_ = y;
    if (c_.grid_->shown()) {
        const std::string t = c_.grid_->readout(x, y);
        c_.view_->readout->setText(t.empty() ? " " : qs(t));
        return;
    }
    const int64_t n1 = c_.shown_ ? c_.shown_->plane->n1 : 0;
    if (!c_.shown_ || x < 0 || y < 0 || x >= c_.shown_->plane->n0 || y >= n1) {
        c_.view_->readout->setText(" ");
        return;
    }
    const auto& r = *c_.shown_;
    const int64_t i = x, j = n1 - 1 - y;
    const double v = r.plane->v[size_t(i * n1 + j)];
    const ex::OutputSet& o = *r.req.out;
    int rest[2] = {0, 1};
    if (o.dim == 3)
        for (int a = 0, k = 0; a < 3; a++)
            if (a != r.req.axis) rest[k++] = a;
    double lo0 = o.box ? o.lo()[size_t(rest[0])] : 0.0, lo1 = o.box ? o.lo()[size_t(rest[1])] : 0.0;
    if (r.req.zoom) lo0 = r.req.zoom->region.a0[0], lo1 = r.req.zoom->region.a1[0];
    const double cell1 = r.cell1 > 0 ? r.cell1 : r.cell;
    if (r.hires) lo0 = r.hires->e0[0], lo1 = r.hires->e1[0], rest[0] = r.hires->rest[0], rest[1] = r.hires->rest[1];
    char b[256];
    const bool named = names_shown(r);
    std::string cell;
    if (r.hires) {
        std::snprintf(b, sizeof b, "%s (%lld, %lld)", r.hires->stack.empty() ? "hi-res pixel" : "stack cell", (long long)i, (long long)j);
        cell = b;
    } else if (r.plane->n0 == o.n && n1 == o.n && !r.req.zoom) {  // the output's own cells (not a coarser map, nor a zoom)
        int64_t ijk[3] = {i, j, 0};
        if (o.dim == 3) ijk[r.req.axis] = r.req.index, ijk[rest[0]] = i, ijk[rest[1]] = j;
        std::snprintf(b, sizeof b, "cell (%lld, %lld%s", (long long)ijk[0], (long long)ijk[1],
                      o.dim == 3 ? (", " + std::to_string(ijk[2]) + ")").c_str() : ")");
        cell = b;
    }
    std::string t = readout_text("xyz"[rest[0]], lo0 + (double(i) + 0.5) * r.cell, "xyz"[rest[1]], lo1 + (double(j) + 0.5) * cell1,
                                 bool(o.box), cell, value_text(v, named ? r.req.field : "", named ? r.req.component : "", o.dim, r.log_scale));
    if (r.lit()) t += "   density " + value_text(r.light->rho.v[size_t(i * n1 + j)], "density", "", o.dim, false);
    // the void and the critical point under the mouse (image pixel centres, as the overlays are drawn)
    const auto mp = c_.to_map_px(x + 0.5, y + 0.5);
    for (const std::string& extra : {c_.voids_->hover_text(mp[0], mp[1]), c_.crit_->hover_text(mp[0], mp[1])})
        if (!extra.empty()) t += "      " + extra;
    c_.view_->readout->setText(qs(t));
}

// the readout of another picture where the mouse is; 'off_too': emptied where it is off it
void MapAnswers::hover_again(bool off_too) {
    if (hover_x_ >= 0 || off_too) hover(hover_x_, hover_y_);
}

void MapAnswers::server_click(int x, int y, bool in_void) {
    const auto on = c_.previews_->pointed_at();
    const int64_t n1 = on ? on->plane->n1 : 0;
    if (!on || c_.grid_->shown() || x < 0 || y < 0 || x >= on->plane->n0 || y >= n1) return;
    const auto& r = *on;
    const auto o = r.req.out;
    if (!o->box) return;                            // (no position in Mpc to ask about)
    const auto region = !need_ ? nullptr : need_->at.empty() ? need_->then : need_->region;       // (it waits on)
    if (in_void && !c_.server_->has(o.get())) {        // (the void alone is meant: no tessellation is asked for)
        drop_answer();
        if (region) need_ = Need{o, "", region, nullptr}, say_need();
        return;
    }
    const int64_t i = x, j = n1 - 1 - y;
    const double v = r.plane->v[size_t(i * n1 + j)];
    int rest[2] = {0, 1};
    if (o->dim == 3)
        for (int a = 0, k = 0; a < 3; a++)
            if (a != r.req.axis) rest[k++] = a;
    double lo0 = o->lo()[size_t(rest[0])], lo1 = o->lo()[size_t(rest[1])];
    if (r.req.zoom) lo0 = r.req.zoom->region.a0[0], lo1 = r.req.zoom->region.a1[0];
    if (r.hires) lo0 = r.hires->e0[0], lo1 = r.hires->e1[0], rest[0] = r.hires->rest[0], rest[1] = r.hires->rest[1];
    const double cell1 = r.cell1 > 0 ? r.cell1 : r.cell;
    std::vector<double> pt(size_t(o->dim));
    if (o->dim == 3) {
        pt[size_t(r.req.axis)] = r.hires ? r.hires->center      // the hi-res plane's own position
                                         : slice_centre(r);
        pt[size_t(rest[0])] = lo0 + (double(i) + 0.5) * r.cell;
        pt[size_t(rest[1])] = lo1 + (double(j) + 0.5) * cell1;
    } else {
        pt[0] = lo0 + (double(i) + 0.5) * r.cell, pt[1] = lo1 + (double(j) + 0.5) * cell1;
    }
    std::string what;
    if (r.hires) {
        what = std::string(r.hires->stack.empty() ? "hi-res pixel" : "stack cell") + " (" + std::to_string(i) + ", " +
               std::to_string(j) + ")";
    } else if (r.req.zoom) {
        what = std::string(r.req.zoom->exact ? "zoom cell" : "zoom pixel") + " (" + std::to_string(i) + ", " + std::to_string(j) + ")";
    } else {
        int64_t ijk[3] = {i, j, 0};
        if (o->dim == 3) ijk[r.req.axis] = r.req.index * slab_grid(r) / o->n, ijk[rest[0]] = i, ijk[rest[1]] = j;
        what = "cell (" + std::to_string(ijk[0]) + ", " + std::to_string(ijk[1]) +
               (o->dim == 3 ? ", " + std::to_string(ijk[2]) : std::string()) + ")";
    }
    const std::string val = names_shown(r) ? ex::class_words(v, r.req.field, r.req.component, o->dim) : QString::number(v, 'g', 5).toStdString();
    asked_++;
    need_ = Need{o, on == c_.shown_ ? "<b>" + what + "</b>: " + val + ". " : "<b>zoom</b>. ", [this, pt] {
        answering_ = true;
        const uint64_t asked = ++asked_;
        c_.view_->under->say("Reading the streams…");
        c_.server_->query(pt, [this, pt, asked](std::shared_ptr<PointFields> f) {
            if (asked == asked_) answered(pt, f);
        });
    }, region};
    meet_need();
}

void MapAnswers::meet_need() {
    if (!need_) return;
    need_->failed.clear();
    if (c_.server_->running_for(need_->out.get())) {
        const auto then = need_->then, region = std::exchange(need_->region, nullptr);
        if (need_->at.empty()) drop_answer();        // (a zoom says how it goes itself)
        then();
        if (region) region();
        return;
    }
    say_need();
    if (!c_.server_->load_then(need_->out, [] {}, [this] { c_.server_->open_group(); }) && c_.server_->phase() != "starting") c_.server_->open_group();
    else say_need();                     // (server_->started, when it is loaded: here again)
}

void MapAnswers::say_need() {
    if (!need_) return;
    const ex::OutputSet& o = *need_->out;
    const auto r = c_.server_->remedy(o);
    const bool streams = !need_->at.empty();
    std::string line;
    if (c_.server_->phase() == "starting") {
        line = c_.server_->has(&o) ? c_.server_->state_text() : "Loading…";
        line[0] = char(std::tolower(static_cast<unsigned char>(line[0])));
        line = "Tessellation: " + line;
    } else if (!r.missing.empty()) {
        line = (streams ? "No streams here: " : "No point values: ") + r.missing + " not found";
    } else {
        line = std::string(streams ? "The streams here need" : "Point values need") + " the tessellation";
    }
    if (!need_->failed.empty() && c_.server_->phase() != "starting") c_.view_->under->say(qs("⚠ " + need_->failed), qs(r.button));
    else c_.view_->under->say(qs(need_->at + line), qs(r.button));
}

// the answer under the map belongs to the output and the plane it was asked on: at another place it goes
void MapAnswers::answer_at(const std::string& place) {
    if (place == answer_place_) return;
    answer_place_ = place;
    drop_answer();
    if (place == "3d" || place == "grid") c_.view_->under->fold();
    show_void();
}

void MapAnswers::drop_answer() {
    asked_++;
    answering_ = false;
    need_.reset();
    c_.view_->under->drop_streams();
}

void MapAnswers::answered(std::vector<double> x, std::shared_ptr<PointFields> f) {
    answering_ = false;
    need_.reset();
    const ex::ClickAnswer a = ex::click_answer(x, *f);
    const bool other_cells = c_.current_ && !ex::lattice_elements(*c_.current_).empty();
    c_.view_->under->show_streams(qs(a.title + (other_cells ? " · from Delaunay cells" : "")), a.rows);
}

// ... what asked for the tessellation is done 'then', with it, on the output shown
void MapAnswers::need_loaded(std::function<void()> then) { need_ = Need{c_.current_, "", std::move(then), nullptr}; }

// a region of point values no longer waits for it (a clicked point does)
void MapAnswers::drop_need() {
    if (need_ && need_->at.empty()) drop_answer();
}

// what waited, taken from the line under the map while its files change
std::optional<MapAnswers::Need> MapAnswers::take_need() {
    auto need = std::exchange(need_, std::nullopt);
    drop_answer();
    return need;
}

// the files of a tessellation were looked for
void MapAnswers::need_looked() {
    if (!need_ || c_.server_->running_for(need_->out.get())) return;       // (loaded: its answer is on the way)
    if (need_->failed.empty() && c_.server_->phase() != "starting" && c_.server_->came_at_hand()) meet_need();
    else say_need();                          // (what it lacks may be another file, or nothing any more)
}

void MapAnswers::need_failed(const std::string& why) {
    auto need = take_need();
    if (!need) return c_.view_->under->say(qs("⚠ " + why), QString());
    need->failed = why;
    need_ = std::move(need);
    say_need();
}

// the axis of the slices to go through; one hi-res plane is left for the grid's slices along its own
int MapAnswers::slices_axis() {
    if (c_.stacks_->shown().empty() && !c_.stacks_->chosen().empty()) {
        const int axis = c_.shown_ ? c_.shown_->req.axis : c_.plane_at_ ? c_.plane_at_->first : c_.axis_->currentIndex();      // (none: a figure grid was left)
        c_.stacks_->off();
        c_.axis_->setCurrentIndex(axis);
    }
    return c_.axis_->currentIndex();
}

void MapAnswers::void_centre() {
    const auto centre = c_.voids_->picked_centre();
    if (!centre || !c_.current_ || c_.current_->dim != 3) return;
    const int axis = slices_axis();
    const double mpc = (*centre)[size_t(axis)];
    if (!c_.stacks_->shown().empty()) {
        c_.index_->setValue(int(ex::stack_index_at(c_.stacks_->shown(), mpc, axis)));
        return;
    }
    const double cell = c_.current_->length()[size_t(axis)] / double(c_.current_->n);
    int64_t i = int64_t(std::floor((mpc - c_.current_->lo()[size_t(axis)]) / cell)) % c_.current_->n;
    if (i < 0) i += c_.current_->n;
    c_.index_->setValue(int(i));
}

void MapAnswers::void_window(const std::array<double, 3>& from, const std::array<double, 3>& to) {
    const bool stack = !c_.stacks_->shown().empty() && c_.shown_ && c_.shown_->hires, plane = c_.stacks_->shown().empty() && !c_.stacks_->chosen().empty();
    const auto rest = ex::rest_axes(slices_axis());
    std::array<double, 2> lo, len;                   // the frame of the picture the slice is shown in (Mpc)
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(rest[j]);
        lo[j] = c_.current_->lo()[a], len[j] = c_.current_->length()[a];
        if (!stack) continue;
        const auto& e = j ? c_.shown_->hires->e1 : c_.shown_->hires->e0;
        lo[j] = e[0], len[j] = e[1] - e[0];
    }
    std::array<double, 4> view;                      // moved into the picture where the void lies at its edge
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(rest[j]);
        const double w = std::min(1.0, (to[a] - from[a]) / len[j]);
        const double at = std::clamp((from[a] - lo[j]) / len[j], 0.0, 1.0 - w);
        if (j == 0) view[0] = at, view[2] = at + w;
        else view[1] = 1.0 - at - w, view[3] = 1.0 - at;
    }
    c_.steps_->drop_kept_zoom();
    if (std::min(view[2] - view[0], view[3] - view[1]) > 0.95) {     // (a void about as large as its box)
        if (c_.zoom_->at() > 0) c_.steps_->go_step(0);
        else c_.view_->canvas->reset_view();
        void_centre();
        return;
    }
    int k = c_.zoom_->at();                             // a step of its own, after the last evaluated one
    while (k > 0 && !c_.zoom_->steps()[size_t(k - 1)].shot) k--;
    c_.zoom_->set_at(k);
    c_.zoom_->add_step(view, nullptr);
    if (plane) {                                     // (another picture: magnified once it is drawn)
        c_.steps_->carry_view(view);
        c_.steps_->sync_line();
    } else c_.steps_->show_step();
    void_centre();
}

void MapAnswers::void_close_up() {
    const auto row = c_.voids_->picked_row();
    if (!row || !c_.current_ || !(c_.shown_ || c_.previews_->coarse_shown())) return;
    if (c_.v3d_->shown()) {
        c_.v3d_->close_up(row);
        return;
    }
    if (const auto window = c_.v3d_->around(*row)) void_window(window->first, window->second);
}

void MapAnswers::show_void() {
    const bool grid = c_.grid_->shown();
    c_.view_->canvas->set_void_mark(c_.shown_ && !grid && !c_.v3d_->shown() ? c_.voids_->mark() : std::nullopt);
    std::string line = grid ? "" : c_.voids_->line();
    // (the circle of 'Flow out of voids' has its own radius)
    if (const auto cat = c_.voids_->shown_catalogue(); !line.empty() && !c_.v3d_->shown() && c_.mark_sources_.count("void_flow") && cat) {
        const int64_t k = *c_.voids_->picked_row();
        line = ex::void_line(*cat, k, {{ex::presets::radius_name(*cat, k), ex::presets::void_radius(*cat, k)}});
    }
    const std::string wall = grid || c_.v3d_->shown() ? "" : c_.presets_->wall_line();
    c_.view_->under->set_void(qs(line + (line.empty() || wall.empty() ? "" : " · ") + wall), !line.empty() || wall.empty());
}

}  // namespace lamina::app
