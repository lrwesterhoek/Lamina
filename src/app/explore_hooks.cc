// What the parts of the Explore tab tell one another: each panel's callbacks, set when the tab is made.
#include "explore_tab.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QMetaObject>
#include <QPointer>
#include <QRadioButton>
#include <QSettings>
#include <QSpinBox>
#include <QString>
#include <QTabWidget>
#include <QTimer>
#include <QWidget>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/explore/smoothed_cube.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_answer_ui.h"
#include "explore_answers.h"
#include "explore_caches.h"
#include "explore_canvas.h"
#include "explore_canvas_strokes.h"
#include "explore_colour_bar.h"
#include "explore_colours.h"
#include "explore_critical_ui.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_ahead.h"
#include "explore_map_coarse.h"
#include "explore_map_workers.h"
#include "explore_marks_ui.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_saving.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "off_window.h"
#include "text.h"
#include "view_line.h"
#include "widgets.h"

namespace lamina::app {

namespace ex = lamina::explore;

ExploreControls::ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                                 std::function<std::vector<std::string>()> custom_dirs, QSettings* settings,
                                 QWidget* parent)
    : QWidget(parent), view_(view), data_root_(std::move(data_root)), settings_(settings),
      outputs_(std::make_unique<OutputMenus>(*this, std::move(custom_dirs))), colours_(std::make_unique<MapColours>(*this)),
      stacks_(std::make_unique<StackMenu>(*this)), steps_(std::make_unique<ZoomSteps>(*this)),
      answers_(std::make_unique<MapAnswers>(*this)), presets_(std::make_unique<MapPresets>(*this)),
      saver_(std::make_unique<ExploreSaver>(*this)), caches_(std::make_unique<KeptCaches>(*this)),
      ahead_(std::make_unique<MapsAhead>(*this)), previews_(std::make_unique<MapPreviews>(*this)) {
    build();
    steps_->build();
    previews_->build();
    caches_->register_caches();
    // fields fill their row on every platform (macOS's style keeps them at their size hint, so a long snapshot name or
    // a wide combo pushed the row's buttons past the column's edge)
    fit_forms(this);
    // a combo's width is its column's, never its longest entry's (an output's long name or the PS derivatives' choice
    // made the column 700 px wide and the map small); the list it opens still shows every entry whole
    for (QComboBox* cb : findChildren<QComboBox*>()) {
        cb->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        cb->setMinimumContentsLength(10);
        QEvent style(QEvent::StyleChange);   // (the minimum size it worked out already forgotten: only this resets it)
        QApplication::sendEvent(cb, &style);
    }
    saver_->save_tips();
    worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r, uint64_t serial) { drawn(std::move(r), serial); },
        [this](std::string why, bool no_columns, uint64_t s) { failed(why, no_columns, s); }, &ahead_->planes(),
        [this](std::shared_ptr<MapResult> r, uint64_t serial) { lines_drawn(std::move(r), serial); }, ahead_->kept_maps());
    arrow_worker_ = std::make_unique<ArrowWorker>(back_to(this), ArrowWorker::make, [this](const std::shared_ptr<MapResult>& r, ArrowsMade& made) {
        if (!r->arrows_pending) return;
        if (made.arrows) r->arrows = *made.arrows;
        r->prep.arrows = made.prep.arrows, r->prep.arrows_key = made.prep.arrows_key;
        r->arrows_pending = false;
        arrows_late_++;
        if (r == shown_ && !grid_->shown() && !v3d_->shown()) show_arrows(*r);
    });
    wire_view();
    wire_zoom();
    wire_server();
    wire_voids();
    wire_volume();
    wire_grid();
    wire_marks();
}

// the map: the mouse on it, the line of views and steps over it, what stands under it
void ExploreControls::wire_view() {
    view_->canvas->on_hover = [this](int x, int y) { answers_->hover(x, y); };
    view_->canvas->on_click_at = [this](double x, double y) {
        if (grid_->shown()) {                        // (its panels are not the map the outlines are of)
            presets_->fold_click(x, y);
            return;
        }
        const auto m = to_map_px(x, y);
        const bool in_void = shown_ && voids_->click(m[0], m[1]);       // (no outlines are on a coarse picture)
        answers_->server_click(int(std::floor(x)), int(std::floor(y)), in_void);
    };
    view_->canvas->on_rect = [this](double x0, double y0, double x1, double y1) {
        if (grid_->shown()) {                        // the nested zoom: the next panel shows the square
            if (grid_->zoom_on()) grid_->zoom_drag(x0, y0, x1, y1);
            return;
        }
        steps_->dragged(x0, y0, x1, y1);
    };
    view_->under->on_go = [this] { answers_->void_centre(); };
    view_->under->on_close_up = [this] { answers_->void_close_up(); };
    view_->line->on_view = [this](Picture p) { steps_->show_picture(p); };
    view_->line->on_step = [this](int k) { steps_->go_step(k); };
    view_->line->widget("view_3d")->setToolTip(View3DPanel::tip());
    view_->line->on_cancel = [this] {
        if (zoom_->run()) zoom_->cancel();
        else grid_->zoom_cancel();
    };
    lines_timer_ = new QTimer(this);
    lines_timer_->setSingleShot(true);
    connect(lines_timer_, &QTimer::timeout, this, [this] {
        if (lines_stale_) render();
    });
    view_->canvas->on_double = [this] {
        if (steps_->picture() != Picture::map) view_->canvas->reset_view();
        else if (zoom_->at() > 0) steps_->go_step(zoom_->at() - 1);
    };
    seen_timer_ = new QTimer(this);
    seen_timer_->setSingleShot(true);
    connect(seen_timer_, &QTimer::timeout, this, [this] { voids_redraw(); });
    view_->canvas->on_view_changed = [this] {
        steps_->view_moved();
        colours_->range_follow();
        presets_->phase_follow();
        if (contours_->isChecked()) lines_again();
        if (flow_->mode() == "stream" && (void_frame() || !void_frames().empty())) seen_timer_->start(150);
        if (marks_of_ && marks_->follows_view()) presets_->marks_redraw(*marks_of_);
    };
}

// the Zoom page
void ExploreControls::wire_zoom() {
    zoom_->changed = [this] {
        steps_->zoom_new();
        sync_controls();
        render();
        grid_->zoom_next();                          // a nested zoom's exact square waiting for the map's zoom
    };
    zoom_->wanting = [this](std::function<void()> again) {
        answers_->drop_answer();
        answers_->need_loaded(std::move(again));
        answers_->say_need();
    };
    zoom_->run_changed = zoom_->changed_steps = grid_->run_changed = [this] { steps_->sync_line(); };
    zoom_->on_evaluate = [this] { steps_->evaluate(); };
    zoom_->fits = [this](const ZoomShot& z) {
        return current_ && stacks_->chosen().empty() && z.out->dim == current_->dim && same_box(*z.out, *current_) &&
               (current_->dim == 2 || z.region.axis == axis_->currentIndex());
    };
    zoom_->first_look = [this](std::shared_ptr<const ZoomShot> z) { previews_->zoom_look(std::move(z)); };
    zoom_->on_choice = [this] {
        if (zoom_->kind() != "point") answers_->drop_need();     // (it waited for the tessellation)
        if (steps_->picture() == Picture::nested) sync_controls();
        grid_->zoom_choice();
        steps_->sync_line();
    };
    connect(pages_, &QTabWidget::currentChanged, this, [this] { zoom_->head_for(); });
    zoom_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    zoom_->nested_held = [this] { return grid_->zoom_held(); };
    zoom_->nested_let_go = [this](double bytes) { grid_->zoom_let_go(bytes); };
}

// the tessellation: loaded for a click's streams and for the zooms, and what waits for it
void ExploreControls::wire_server() {
    view_->under->on_button = [this] {
        server_->press([this] {
            if (server_->phase() == "starting") answers_->say_need();
        });
    };
    server_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    server_->on_load_start = [this] { zoom_->drop_point_memo(); };
    server_->progressed = [this] {
        answers_->say_need();
    };
    server_->started = [this] {
        steps_->carry_zoom(true);                 // a zoom window kept from another output: evaluated here now
        presets_->phase_follow();
        answers_->meet_need();
    };
    server_->looked = [this] {                    // (what a preset lacks: a file of the tessellation's)
        if (const auto* p = presets_->preset(); p && p->id == "wall_phase_space" && !presets_->preset_why(*p).empty())
            presets_->end_preset(true);
        presets_->list_presets();
        answers_->need_looked();
    };
    server_->stopped = [this] {
        presets_->phase_failed();
        auto need = answers_->take_need();
        view_->under->fold();
        if (need) answers_->need_again(std::move(*need)), answers_->say_need();       // (its build was cancelled: the button again)
        zoom_->load_ended();
        grid_->zoom_load_ended();
    };
    server_->files_changed = [this] {
        auto need = answers_->take_need();
        zoom_->cancel();
        zoom_->forget_values();
        zoom_->show(nullptr, "Another file was chosen: evaluate the zoom again");
        if (grid_->shown() && grid_->zoom_on()) grid_->refresh();
        v3d_->sync();                     // (a preset may need the initial conditions)
        v3d_->follow();
        presets_->phase_failed(true);
        marks_->files_changed();
        outputs_->look_files(true);
        presets_->preset_output(false);
        if (need) answers_->need_again(std::move(*need)), answers_->meet_need();
        presets_->phase_follow();
    };
    server_->not_started = [this] { answers_->say_need(); };
    server_->failed = [this](const std::string& why) {   // (a point zoom's own failure goes to its own line)
        presets_->phase_failed();
        answers_->need_failed(why);
        zoom_->load_ended();
        grid_->zoom_load_ended();
    };
}

// the voids and the critical points
void ExploreControls::wire_voids() {
    voids_->picked = [this] {
        answers_->show_void();
        presets_->list_voids();
        frame_sync();
        if ((shown_ || previews_->map_preview()) && frame_->currentData().toString() == "void") schedule_render(0);
        if (const auto* p = presets_->preset(); p && !presets_->preset_applying() && voids_->picked_row() && (p->voids || p->follows)) presets_->preset_place();
    };
    voids_->changed = [this] {
        ahead_->overlays_soon(2000);
        voids_redraw();
        if ((shown_ || previews_->map_preview()) && vectors_->isChecked() && frame_->currentData().toString() == "voids") schedule_render(0);
        if (presets_->preset_waiting()) presets_->preset_place();
        else presets_->preset_soon();
        say_waits();
        presets_->list_voids();
        v3d_->voids_changed();
        if (grid_->shown()) grid_->refresh();        // each panel's own voids (a catalogue arrived, or another look)
    };
    tables_->listen([this] {
        voids_redraw();
        presets_->preset_waited();
        v3d_->voids_changed();
        if (grid_->shown()) grid_->refresh();
    });
    voids_->basins().table = [this](const std::shared_ptr<const ex::OutputSet>& o, double sigma, int cells) { return tables_->tree(o, sigma, cells); };
    voids_->basins().again = [this] { tables_->again(); };
    voids_->basins().forget = [this](const std::string& file) { tables_->forget(file); };
    voids_->map_coming = [this] { return !v3d_->shown() && !grid_->shown(); };
    crit_->changed = [this] {
        voids_redraw();
        ahead_->overlays_soon(2000);
    };
    // (a search asked for has the machine to itself)
    voids_->asked = [this] { crit_->stop_ahead(); };
    crit_->asked = [this] { voids_->stop_ahead(); };
    crit_->ahead_done = [this] { ahead_->overlays_soon(500); };
    voids_->ahead_done = [this] { ahead_->overlays_soon(500); };
    voids_->density_state = [this](double sigma) -> std::optional<std::string> {
        if (!current_ || !current_->box) return std::nullopt;
        if (v3d_->volume()) return "not in a volume";
        // (the box holds hundredths of a Mpc)
        const bool near = !zoom_->shown() &&
                          std::fabs(smooth_->value() - sigma) <= std::max(0.05 * cell_mpc(*current_), 0.005) + 1e-9;
        if (near && ss(field_->currentData().toString()) == "density" && compare_->currentIndex() <= 0 && stacks_->chosen().empty() &&
            smooth3d_->isEnabled() && smooth3d_->isChecked())
            return std::nullopt;
        return ex::smooth3d_why(*current_, "density", gradient(), false, sigma / cell_mpc(*current_));
    };
    voids_->show_density = [this](double sigma) {
        if (zoom_->shown() && zoom_->step()) {   // (its values are not smoothed: its window, magnified)
            zoom_->add_step(std::array<double, 4>(zoom_->step()->at), nullptr);
            steps_->show_step();
        }
        compare_->setCurrentIndex(0);
        stacks_->wait_off();
        stacks_->off();
        thickness_->setValue(1);
        field_->setCurrentIndex(field_->findData("density"));
        smooth_->setValue(sigma);
        smooth_in_3d(true);
    };
}

// the 3D view
void ExploreControls::wire_volume() {
    v3d_->preview_levels = preview_levels(), v3d_->preview_from = preview_min_bytes();
    v3d_->context = [this]() -> std::optional<Ctx3D> {
        if (!current_ || field_->count() == 0) return std::nullopt;
        Ctx3D c;
        c.out = current_;
        c.field = ss(field_->currentData().toString());
        c.component = component_name();
        c.gradient = gradient();
        const auto look = colours_->look_now();
        c.cmap = look.cmap, c.log = look.log, c.clip = look.clip;
        c.symmetric = current_->diverging(c.field, c.component);
        c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
        c.contours = contours_->isEnabled() && contours_->isChecked();
        c.contour_detail = detail_->value();
        c.scalar_dataset = current_->scalar_dataset();
        c.smooth_mpc = smoothing();
        c.axis = current_->dim == 2 ? 2 : axis_->currentIndex();
        c.index = grid_index();
        c.fixed = colours_->fixed_range("").use(c.log);
        c.label = current_->field_label(c.field, current_->gradient_family(c.field, c.gradient));
        class_look(c, false);
        return c;
    };
    v3d_->near = [this] {
        std::vector<Ctx3D> all;
        const auto now = v3d_->context();
        if (!now) return all;
        const std::string kept = now->component;
        auto add = [&](const std::shared_ptr<const ex::OutputSet>& o, const std::string& name) {      // as fill_component and take_look would
            if (o->dim != 3 || !(o->has(name) || o->from_velocity(name))) return;
            Ctx3D c = *now;
            c.out = o, c.field = name;
            c.gradient = o->is_ps() && ex::is_gradient_field(name) ? ss(ps_gradient_->currentData().toString()) : std::string("stored");
            const auto comps = ex::components(name, o->ncomp(name), o->dim);
            c.component = comps.empty() ? "" : std::find(comps.begin(), comps.end(), kept) != comps.end() ? kept : comps.front();
            const MapColours::Look l = colours_->look_kept(*o, name, c.component);
            c.symmetric = o->diverging(name, c.component);
            c.log = colours_->look_key(*o, name, c.component) == colours_->look_of() ? colours_->look_now().log : l.log;
            c.cmap = l.cmap;
            class_look(c, false);
            all.push_back(c);
        };
        add(current_, now->field);
        for (const auto& o : outputs_->near_outputs()) add(o, now->field);
        for (int i = 0; i < field_->count(); i++)
            if (const std::string name = ss(field_->itemData(i).toString()); name != now->field && !ex::is_class_field(name)) add(current_, name);
        return all;
    };
    v3d_->voids = [this]() -> std::optional<VoidSource3D> {
        VoidSource3D v;
        v.look = !v3d_->shown() || voids_->needed(VoidsPanel::solid) ? voids_->look() : nullptr;
        if (!v.look) return std::nullopt;
        v.key = voids_->shown_key();
        v.ticked = voids_->ticked();
        v.picked = voids_->picked_row();
        return v;
    };
    v3d_->tables = [this] { return tables_; };
    v3d_->outputs = [this] {
        std::vector<std::shared_ptr<const ex::OutputSet>> all;
        for (const auto& [_, o] : outputs_->list()) all.push_back(o);
        return all;
    };
    v3d_->want_voids = [this](bool on) { voids_->want(on); };
    v3d_->voids_wanted = [this] { return voids_->needed(VoidsPanel::solid); };
    v3d_->voids_stopped = [this] { return voids_->stopped(); };
    v3d_->find_voids = [this] { voids_->try_again(); };
    voids_->about_one = [this] { return presets_->about_one(); };
    v3d_->ics = [this](const ex::OutputSet& o) {
        return std::pair{server_->chosen(o).second, ex::ic_search_roots(data_root_ ? data_root_() : std::string())};
    };
    v3d_->files_wanted = [this] { outputs_->look_files(); };
    v3d_->missing_shown = [this] { return presets_->missing_shown(); };
    v3d_->missing_queue = [this] { return presets_->missing_queue(); };
    v3d_->pick_void = [this](int64_t row) { voids_->pick_row(row); };
    v3d_->unpick_void = [this](int64_t row) {
        if (voids_->picked_row() == row) voids_->unpick();
    };
    v3d_->void_text = [this](int64_t row, bool short_text) { return voids_->info(row, short_text); };
    v3d_->void_state = [this] { return voids_->state_text(); };
    voids_->noted = [this] {
        presets_->list_voids();
        v3d_->voids_noted();
    };
    v3d_->save_options = [this] { return saver_->save_options(); };
    v3d_->map_left = [this] {
        answers_->answer_at("3d");
        voids_->set_compared(false);                                   // (the 3D view and the grid draw the voids)
        fill_component();                                              // (3D shows the grid, never a hi-res slice's magnitude)
        colours_->take_look();
        colours_->show_fixed("");                                                // (the field itself, also beside a comparison)
        sync_controls();
        saver_->save_tips();
    };
    v3d_->map_back = [this] {
        fill_component();
        colours_->take_look();
        sync_controls();
        render();
    };
    v3d_->restyled = [this] {
        if (v3d_->shown()) sync_controls();
    };
    v3d_->opening = [this] {
        if (grid_->shown()) grid_->leave();
    };
    v3d_->status = [this](const std::string& t) {
        if (status) status(t);
    };
}

// the figure grid and the nested zoom
void ExploreControls::wire_grid() {
    grid_->opening = [this] {
        if (!grid_->zoom_on()) steps_->take_grid_steps();
        if (v3d_->shown()) v3d_->show(false);
        colours_->show_fixed("");                                                // (the field itself, as in 3D)
    };
    grid_->on_result = [this](std::shared_ptr<GridResult> r) {
        grid_shown(std::move(r));
        say_waits();
    };
    grid_->asked = [this] {
        if (!waits_->isActive()) waits_->start();
    };
    // each panel's own voids; the nested zoom's squares evaluated as the map's zoom is
    // (a preset about one void draws its own, and one that is ending leaves panels nobody asked for: no catalogue is found for those)
    grid_->panel_voids = [this](std::shared_ptr<const ex::OutputSet> o) {
        const auto* p = presets_->preset();
        return (p ? p->menu == "grid" && p->voids : presets_->preset_applying()) ? nullptr : voids_->panel_look(std::move(o));
    };
    grid_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    grid_->rows_changed = [this] {
        sync_controls();
        presets_->preset_soon();
    };
    grid_->on_shown = [this] {
        grid_follow_ = map_now();
        sync_controls();
    };
    grid_->on_leave = [this] {
        grid_follow_.reset();
        sync_controls();
        view_->canvas->set_panel_labels({});
        view_->canvas->set_links({}, {}, {});
        view_->canvas->set_contours({}, {});     // (else drawn once more for the canvas beside the bar)
        view_->colorbar->show();
        shown_.reset();                          // the map again, drawn anew (at the step it was)
        previews_->preview_gone();
        pic_key_.clear();
        render();
        steps_->carry_waited();
        steps_->sync_line();
    };
}

// the streamlines, the skeleton and the tides
void ExploreControls::wire_marks() {
    flow_->changed = [this] {
        voids_redraw();
        presets_->preset_soon();      // (one of its lines, maybe other lines by hand now)
    };
    marks_->changed = [this] {
        voids_redraw();
        presets_->preset_soon();
    };
    marks_->said = [this](const std::string& row, const std::string& text) { presets_->marks_say(row, text); };
    marks_->voids_smoothing = [this] { return voids_->sigma_now(); };
    marks_->ics = v3d_->ics;
    marks_->files_wanted = [this] { outputs_->look_files(); };
    mark_sources_["skeleton"] = [this](const SliceGeom& g) { return marks_->skeleton(g, view_->canvas->view()); };
    mark_sources_["tides"] = [this](const SliceGeom& g) { return marks_->tides(g, view_->canvas->view()); };
}

}  // namespace lamina::app
