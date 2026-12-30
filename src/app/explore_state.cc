// The Explore tab's settings as the window remembers them, and the tests' view of it (dump).
#include "explore_tab.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <QAbstractButton>
#include <QAbstractSlider>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QLabel>
#include <QLineEdit>
#include <QPoint>
#include <QPushButton>
#include <QRadioButton>
#include <QRect>
#include <QSlider>
#include <QSpinBox>
#include <QString>
#include <QTabWidget>
#include <QTimer>
#include <QToolButton>
#include <QVariant>
#include <QWidget>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/base/grid.h"
#include "../analysis/explore/vector_field.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_answer_ui.h"
#include "explore_canvas.h"
#include "explore_layers.h"
#include "explore_colour_bar.h"
#include "explore_colours.h"
#include "explore_critical_ui.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_ahead.h"
#include "explore_map_arrows.h"
#include "explore_map_request.h"
#include "explore_marks_ui.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_saving.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "text.h"
#include "view_line.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

QWidget* ExploreControls::widget(const std::string& name) const {
    if (QWidget* v = presets_->widget(name)) return v;
    if (name == "zoom_cancel") return view_->line->widget("cancel");
    if (name.rfind("view_", 0) == 0 || name.rfind("step_", 0) == 0) return view_->line->widget(name);
    if (name.rfind("zoom_", 0) == 0) return zoom_->widget(name.substr(5));
    if (name.rfind("view3d_", 0) == 0) return v3d_->widget(name.substr(7));
    if (name.rfind("server_", 0) == 0) return server_->widget(name.substr(7));
    const std::map<std::string, QWidget*> w{
        {"field", field_},     {"component", component_}, {"vectors", vectors_}, {"axis", axis_},         {"index", index_},         {"slider", slider_},
        {"position", position_}, {"thickness", thickness_}, {"frame", frame_},   {"smooth", smooth_},     {"smooth2d", smooth2d_},
        {"smooth3d", smooth3d_}, {"ps_gradient", ps_gradient_}, {"contours", contours_}, {"detail", detail_}, {"compare", compare_},
        {"compare_mode", compare_mode_}, {"busy", view_->busy}};
    auto it = w.find(name);
    if (it != w.end()) return it->second;
    if (QWidget* v = outputs_->widget(name)) return v;
    if (QWidget* v = colours_->widget(name)) return v;
    if (QWidget* v = stacks_->widget(name)) return v;
    if (QWidget* v = saver_->widget(name)) return v;
    if (QWidget* v = view_->under->widget(name)) return v;
    if (QWidget* v = voids_->widget(name)) return v;
    if (QWidget* v = flow_->widget(name)) return v;
    if (QWidget* v = marks_->widget(name)) return v;
    if (QWidget* v = grid_->widget(name)) return v;
    if (name.rfind("grid_", 0) == 0) {           // grid_R_C: the table's row R, column C
        int r = -1, c = -1;
        if (std::sscanf(name.c_str(), "grid_%d_%d", &r, &c) == 2 && c >= 0 && c < 5) return grid_->cell(r, c);
    }
    return crit_->widget(name);
}

json::object ExploreControls::scroll_state() const {
    json::object d = previews_->dump();
    d["title"] = ss(view_->title->text());          // (what the preview or the full map says, as it is on screen)
    d["readout"] = ss(view_->readout->text());
    if (const auto r = view_->colorbar->range()) d["bar"] = json::array{r->first, r->second, view_->colorbar->log()};
    if (grid_->shown()) d["panels"] = grid_->standing_in();
    return d;
}

bool ExploreControls::wait_drawn(int ms) {
    QElapsedTimer t;
    t.start();
    QTimer tick;                        // (woken by the next event, a worker's result, or this at the latest: a state
    tick.start(5);                      // that changes without one)
    while (outputs_->listing() || outputs_->looking() || stacks_->looking() || drawn_serial_ < serial_ || steps_->following() || colours_->waiting() || seen_timer_->isActive() ||
           zoom_->carrying() || provisional_ || render_pending_ || lines_stale_ || presets_->busy() || voids_->searching() || voids_->basins().busy() || tables_->busy() || crit_->searching() ||
           flow_->busy() || marks_->busy() || grid_->busy() || grid_->zoom_busy() || saver_->busy()) {
        if (t.elapsed() > ms) return false;
        QApplication::processEvents(ms > 0 ? QEventLoop::WaitForMoreEvents : QEventLoop::AllEvents);
    }
    finish_lines();                     // (the map's contour lines as a test reads them: not left to the worker)
    static const bool step_times = Env::flag("LAMINA_STEP_TIMES");       // (timed: as the window gets them)
    while (step_times && t.elapsed() < ms && view_->canvas->strokes_coming()) QApplication::processEvents(QEventLoop::WaitForMoreEvents);
    view_->canvas->finish_strokes();
    return true;
}

namespace {

// The options kept for every output, and those kept with its output (the voids' tick last: its catalogue is asked
// for once, at the remembered smoothing)
const char* const kStateEvery[] = {"smooth", "ps_gradient", "light", "vectors", "frame", "contours", "detail", "compare_mode", "void_shape", "void_arrows", "void_shade"};

const char* const kStateOutput[] = {"field",      "component",  "hires",     "hires_central", "axis",
                                    "index",      "compare",    "thickness", "void_sigma",    "void_rmin",
                                    "void_rmax",  "void_depth", "voids"};

}  // namespace

json::value ExploreControls::value_of(const QWidget* w) {
    if (const auto* c = qobject_cast<const QComboBox*>(w)) {
        const QVariant d = c->currentData();        // its choice's data, else its place (the axis)
        if (!d.isValid() || d.toString().isEmpty()) return int64_t(c->currentIndex());
        const std::string t = ss(d.toString());
        return json::value(t);
    }
    if (const auto* b = qobject_cast<const QAbstractButton*>(w)) return b->isChecked();
    if (const auto* sp = qobject_cast<const QSpinBox*>(w)) return int64_t(sp->value());
    if (const auto* dsp = qobject_cast<const QDoubleSpinBox*>(w)) return dsp->value();
    if (const auto* e = qobject_cast<const QLineEdit*>(w)) {
        const std::string t = ss(e->text());
        return json::value(t);
    }
    if (const auto* sl = qobject_cast<const QAbstractSlider*>(w)) return int64_t(sl->value());
    return nullptr;
}

// a remembered value back into its widget (a value of another kind, or a choice no longer offered: left as it is)
void ExploreControls::set_value(QWidget* w, const json::value& v) {
    if (auto* c = qobject_cast<QComboBox*>(w)) {
        if (v.is_int64() && c->isEnabled() && v.as_int64() >= 0 && v.as_int64() < c->count()) {
            if (int(v.as_int64()) != c->currentIndex()) c->setCurrentIndex(int(v.as_int64()));
            return;
        }
        if (!v.is_string()) return;
        const QString t = QString::fromStdString(std::string(v.as_string()));
        int i = c->findData(t);
        if (i < 0) i = c->findText(t);
        if (i >= 0 && i != c->currentIndex()) c->setCurrentIndex(i);
    } else if (auto* b = qobject_cast<QAbstractButton*>(w)) {
        if (!v.is_bool() || !b->isCheckable() || !b->isEnabled()) return;
        if (const auto* g = v.as_bool() || !b->isChecked() ? nullptr : b->group(); g && g->exclusive()) {
            for (QAbstractButton* other : g->buttons())       // (one of two choices: not this one is the other; of more: none is meant)
                if (other != b && g->buttons().size() == 2) other->setChecked(true);
        } else {
            b->setChecked(v.as_bool());
        }
    } else if (auto* sp = qobject_cast<QSpinBox*>(w)) {
        if (v.is_number() && sp->isEnabled()) {
            sp->setValue(int(v.to_number<double>()));
            emit sp->editingFinished();          // (as typed: a spin box acting on editing finished acts)
        }
    } else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(w)) {
        if (v.is_number()) dsp->setValue(v.to_number<double>());
    } else if (auto* e = qobject_cast<QLineEdit*>(w)) {
        if (v.is_string()) {
            e->setText(QString::fromStdString(std::string(v.as_string())));
            emit e->editingFinished();
        }
    } else if (auto* sl = qobject_cast<QAbstractSlider*>(w)) {
        if (v.is_number()) sl->setValue(int(v.to_number<double>()));
    }
}

json::object ExploreControls::state() const {
    json::object d = controls_state();
    if (current_) presets_->preset_state(d);
    return d;
}

json::object ExploreControls::controls_state() const {
    json::object d = current_ ? json::object() : outputs_->unshown();
    if (current_) {
        d["root"] = current_->root;
        json::array by_hand;                      // (Open Output…: listed again in the next session)
        for (const auto& r : outputs_->opened()) by_hand.emplace_back(r);
        d["opened"] = by_hand;
        d["critical"] = crit_->state();
        d["flow"] = flow_->state();
        d["marks"] = marks_->state();
        d["grid_rows"] = grid_->rows();
        for (const char* k : kStateOutput)
            if (const QWidget* w = widget(k)) d[k] = value_of(w);
        if (!component_kept_.isEmpty()) d["component"] = ss(component_kept_);
        if (slab_mpc_) d["thickness_mpc"] = *slab_mpc_;
    }
    d["page"] = ss(pages_->currentWidget()->objectName());
    for (const char* k : kStateEvery)
        if (const QWidget* w = widget(k)) d[k] = value_of(w);
    d["smooth3d"] = smooth3d_chosen_;
    colours_->state(d);
    for (const auto& [k, v] : v3d_->state()) d[k] = v;
    d["tessellation"] = server_->state();
    d["zoom"] = zoom_->state();
    json::object grid = grid_->state();
    // (the tick of an older version stays until the output is there: it says whose rows 'grid_rows' are)
    if (const json::value* g = current_ ? nullptr : outputs_->unshown().if_contains("grid"); g && g->is_object())
        if (const json::value* n = g->as_object().if_contains("nested")) grid["nested"] = *n;
    d["grid"] = std::move(grid);
    return d;
}

bool ExploreControls::restore_state(const json::object& d) {
    presets_->end_preset(false);
    presets_->preset_forget_waits();
    const json::value *root = d.if_contains("root"), *on = d.if_contains("preset");
    const bool here = current_ && root && root->is_string() && std::string(root->as_string()) == current_->root;
    if (current_ && !here && on && on->is_object())       // a preset of an output that has gone: the rest as it was before it
        if (const json::value* own = on->as_object().if_contains("own"); own && own->is_object()) return restore_state(own->as_object());
    colours_->restore(d);
    if (const json::value* v = d.if_contains("smooth3d"); v && v->is_bool()) smooth_in_3d(v->as_bool());
    v3d_->restore_state(d);
    if (const json::value* t = d.if_contains("tessellation"); t && t->is_object()) server_->restore_state(t->as_object());
    v3d_->sync();                                 // (the initial conditions a preset needs)
    if (const json::value* z = d.if_contains("zoom"); z && z->is_object()) zoom_->restore_state(z->as_object());
    if (const json::value* g = d.if_contains("grid"); g && g->is_object()) grid_->restore_state(g->as_object());
    for (const char* k : kStateEvery)
        if (const json::value* v = d.if_contains(k)) {
            QWidget* w = widget(k);
            if (auto* b = qobject_cast<QCheckBox*>(w); b && v->is_bool()) b->setChecked(v->as_bool());    // (greyed ones too)
            else if (w) set_value(w, *v);
        }
    voids_->restore_old(d);
    if (const json::value* p = d.if_contains("page"); p && p->is_string())
        for (int i = 0; i < pages_->count(); i++)
            if (pages_->widget(i)->objectName() == qs(std::string(p->as_string())).toLower()) pages_->setCurrentIndex(i);
    auto overlays = [&](bool shown) {             // (whether they are shown: with the output they were shown on)
        if (const json::value* v = d.if_contains("critical"); v && v->is_object()) crit_->restore_state(v->as_object(), shown);
        if (const json::value* v = d.if_contains("flow"); v && v->is_object()) flow_->restore_state(v->as_object(), shown);
        if (const json::value* v = d.if_contains("marks"); v && v->is_object()) marks_->restore_state(v->as_object(), shown);
    };
    overlays(false);
    if (const json::value* v = d.if_contains("grid_rows"); v && v->is_array()) grid_->restore_rows(v->as_array());
    if (!current_) outputs_->keep_unshown(d);
    if (!here) return false;
    const json::value* hires = d.if_contains("hires");
    if (hires && hires->is_string() && !stacks_->listed(std::string(hires->as_string()))) stacks_->fill(true);
    const bool older = d.contains("clip");        // (one clipping for all fields: a version whose maps had no vectors or shear magnitude)
    for (const char* k : kStateOutput) {
        if (std::string(k) == "index" && hires && hires->is_string() && stacks_->chosen() != std::string(hires->as_string()))
            continue;                             // (a cell of a hi-res slice that has gone)
        const json::value* v = d.if_contains(k);
        // (what the arrows and the shear's magnitude now come before)
        const QString first = component_->currentData().toString();
        if (older && v && std::string(k) == "component" && ((*v == "norm" && first == ex::kVectors) || (*v == "xx" && first == "magnitude"))) continue;
        QWidget* w = widget(k);
        const bool grey = w && !w->isEnabled() && current_->dim == 3 && (w == axis_ || w == index_ || w == thickness_);
        if (grey) w->setEnabled(true);            // (under a hi-res slice: the grid's, there again after it)
        if (v && w) set_value(w, *v);
        if (grey) sync_controls();
    }
    if (const json::value* v = d.if_contains("thickness_mpc"); v && v->is_number()) {
        const auto typed = std::exchange(slab_mpc_, v->to_number<double>());
        if (slab_on(slab_grid_shown()) != thickness_->value()) slab_mpc_ = typed;      // (another grid under the same name)
    }
    if (d.contains("fixed")) {                    // (as older versions kept it: the field's only)
        colours_->restore_fixed(d);
        render();
    }
    overlays(true);
    if (on && on->is_object()) presets_->restore_preset(on->as_object(), controls_state());
    return true;
}

namespace {

// The page's controls that lie on another one (rows of a form that fell together)
static json::array covered(const QWidget* page) {
    std::vector<std::pair<const QWidget*, QRect>> on;
    for (const QWidget* w : page->findChildren<QWidget*>())
        if ((qobject_cast<const QComboBox*>(w) || qobject_cast<const QAbstractButton*>(w) || qobject_cast<const QAbstractSpinBox*>(w)) &&
            w->isVisible())
            on.emplace_back(w, QRect(w->mapTo(page, QPoint(0, 0)), w->size()));
    json::array out;
    for (size_t i = 0; i < on.size(); i++)
        for (size_t k = 0; k < i; k++)
            if (on[i].second.intersects(on[k].second) && !on[k].first->isAncestorOf(on[i].first) &&
                !on[i].first->isAncestorOf(on[k].first))
                out.emplace_back(ss(on[i].first->objectName()) + " on " + ss(on[k].first->objectName()));
    return out;
}

}  // namespace

json::object ExploreControls::dump() const {
    json::object d;
    outputs_->dump(d);
    ahead_->dump(d);
    steps_->dump(d);
    {
        const auto v = view_->canvas->view();
        d["view"] = json::array{v[0], v[1], v[2], v[3]};
    }
    d["info"] = outputs_->line();
    d["position"] = position_->isHidden() ? json::value(nullptr) : json::value(ss(position_->text()));
    d["thickness"] = thickness_->value();
    d["slab_note"] = ss(slab_note_->text());
    d["smooth_note"] = ss(smooth_note_->text());
    d["title"] = ss(view_->title->text());
    colours_->dump(d);
    json::array fields;
    for (int i = 0; i < field_->count(); i++) fields.emplace_back(ss(field_->itemData(i).toString()));
    d["fields"] = fields;
    json::array components;
    for (int i = 0; i < component_->count(); i++) components.emplace_back(ss(component_->itemText(i)));
    d["components"] = components;
    json::array cmp;
    for (int i = 1; i < compare_->count(); i++) cmp.emplace_back(ss(compare_->itemData(i).toString()));
    d["compare"] = cmp;
    d["kept_maps"] = ahead_->kept_maps()->stats();
    d["hires"] = stacks_->dump();
    json::object grey;                            // the controls greyed, with why
    for (const char* k : {"component", "vectors", "cmap", "log", "range_mode", "smooth", "axis", "index", "thickness", "smooth2d", "smooth3d",
                          "compare", "take_range", "save_options"})
        if (const QWidget* w = widget(k); !w->isEnabled()) grey[k] = ss(w->toolTip());
    for (const char* k : {"ps_gradient", "position", "light"})
        if (const QWidget* w = widget(k); !w->isHidden() && !w->isEnabled()) grey[k] = ss(w->toolTip());
    d["greyed"] = grey;
    d["light"] = shown_ && shown_->lit() ? json::value(json::object{{"lo", shown_->light->lo}, {"hi", shown_->light->hi}}) : json::value(nullptr);
    d["frame_note"] = frame_->isHidden() ? json::value(nullptr) : json::value(ss(frame_note_->text()));
    d["copies_button"] = widget("copies")->isHidden() ? json::value(nullptr) : json::value(ss(static_cast<QPushButton*>(widget("copies"))->text()));
    json::array hidden;                           // the rows that would do nothing
    for (const char* k : {"component", "ps_gradient", "compare_mode", "light"})
        if (widget(k)->isHidden()) hidden.emplace_back(k);
    d["hidden_rows"] = hidden;
    d["covered"] = covered(pages_->currentWidget());
    d["can"] = json::object{{"previous_slice", can_step_slice(-1)}, {"next_slice", can_step_slice(1)},
                            {"previous_field", can_step_field(-1)}, {"next_field", can_step_field(1)},
                            {"zoom_in", steps_->can_magnify()}, {"zoom_out", steps_->can_zoom_out()}, {"whole_slice", steps_->zoomed_in()},
                            {"step_back", steps_->can_step_zoom(-1)}, {"step_forward", steps_->can_step_zoom(1)},
                            {"save", saver_->can_save()}};
    d["line"] = view_->line->dump();
    d["page"] = ss(pages_->currentWidget()->objectName());
    d["view3d"] = v3d_->dump();
    d["presets"] = presets_->preset_dump();
    d["phase"] = presets_->phase_dump();
    d["thickness_enabled"] = thickness_->isEnabled();
    d["contours_enabled"] = contours_->isEnabled();
    {
        json::object z{{"kind", zoom_->kind()}, {"res", zoom_->res()},
                       {"running", zoom_->running()}, {"state", zoom_->state_text()},
                       {"at", zoom_->at()}, {"evaluate", zoom_->widget("run")->isEnabled() ? "" : ss(zoom_->widget("run")->toolTip())},
                       {"rows", !zoom_->widget("res")->isHidden() && !zoom_->widget("run")->isHidden()}};
        json::array steps;
        for (const ZoomStep& s : zoom_->steps())
            steps.push_back(json::object{{"at", json::array{s.at[0], s.at[1], s.at[2], s.at[3]}},
                                         {"values", s.shot ? json::value(s.shot->exact ? "exact" : "point") : json::value(nullptr)}});
        z["steps"] = steps;
        const auto v = view_->canvas->view();
        z["view"] = json::array{v[0], v[1], v[2], v[3]};
        if (const auto s = zoom_->shown()) {
            z["shown"] = json::object{{"exact", s->exact}, {"memo", s->memo},
                                      {"n0", s->n0()}, {"n1", s->n1()}, {"axis", s->region.axis},
                                      {"index", s->region.index}, {"thickness", s->region.thickness},
                                      {"a0", json::array{s->region.a0[0], s->region.a0[1]}},
                                      {"a1", json::array{s->region.a1[0], s->region.a1[1]}},
                                      {"i0", s->i0}, {"ps", s->ps}, {"sub", s->sub}, {"thinned", s->thinned}};
        }
        d["zoom"] = z;
        json::array rows;
        for (const auto& r : view_->under->rows()) {
            json::array row;
            for (const auto& cell : r) row.emplace_back(cell);
            rows.push_back(row);
        }
        d["server"] = json::object{{"phase", server_->phase()}, {"state", server_->state_text()}, {"open", server_->group_open()},
                                   {"button", server_->button_text()}, {"snapshot", server_->snapshot_path()}, {"ics", server_->ics_text()}, {"partitions", server_->n_partitions()}, {"ahead", server_->ahead()},
                                   {"answer", ss(view_->under->text())}, {"answer_button", ss(view_->under->button_text())}, {"streams", rows},
                                   {"streams_visible", view_->under->table_open()}};
        json::object chosen{{"line", ss(view_->under->void_text())}, {"mark", ""}, {"outlines", 0}, {"canvas_height", view_->canvas->height()}};
        if (const auto& m = view_->canvas->void_mark()) chosen["mark"] = ss(m->text), chosen["outlines"] = int64_t(m->over.shapes.size());
        d["void_chosen"] = chosen;
    }
    d["grid"] = grid_->dump();
    if (!shown_) {
        d["map"] = nullptr;
        return d;
    }
    const auto& r = *shown_;
    json::object m;
    d["arrows_late"] = arrows_late_;               // the maps whose arrows came after them
    m["field"] = r.req.field;
    m["component"] = shown_as(r.req);
    m["axis"] = r.req.axis;
    m["index"] = r.req.index;
    m["thickness"] = r.req.thickness;
    m["smooth_mpc"] = r.req.smooth_mpc;
    m["cmap"] = r.req.cmap;
    m["smooth3d"] = r.req.smooth3d;
    m["log"] = r.req.log;
    m["clip"] = r.req.clip;
    m["range_mode"] = r.req.range_mode;
    m["cube_range"] = r.cube_range;
    m["compared"] = r.compared;
    m["lo"] = r.lo;
    m["hi"] = r.hi;
    m["nodata"] = r.nodata;
    m["w"] = r.w;
    m["h"] = r.h;
    m["cell"] = r.cell;
    m["note"] = r.note;
    m["shown_field"] = r.shown_field;
    m["zoomed"] = bool(r.req.zoom);
    if (const auto f = map_frame(r)) m["map_frame"] = json::array{(*f)[0], (*f)[1], (*f)[2], (*f)[3]};
    json::array plane;
    for (double v : r.plane->v) plane.emplace_back(std::isfinite(v) ? json::value(v) : json::value(nullptr));
    m["plane"] = plane;
    json::array rgb;
    for (uint8_t b : *r.rgb) rgb.emplace_back(int(b));
    m["rgb"] = rgb;
    if (r.lines) {
        json::array lv, widths, dashed;
        int64_t lines = 0, points = 0;
        for (size_t k = 0; k < r.lines->levels.size(); k++) {
            lv.emplace_back(r.lines->levels[k]);
            widths.emplace_back(r.lines->styles[k].width);
            dashed.emplace_back(r.lines->styles[k].dashed);
            lines += int64_t(r.lines->lines[k].size());
            points += k < r.layers.size() ? int64_t(r.layers[k].path.elementCount()) : 0;
        }
        m["contours"] = json::object{{"levels", lv},     {"widths", widths}, {"dashed", dashed}, {"lines", lines}, {"points", points},
                                     {"labels", int64_t(r.lines->labels.size())}, {"factor", r.lines->factor}};
    }
    if (r.arrows)
        m["arrows"] = json::object{{"of", arrows_of(*r.req.out, r.req.field)}, {"count", int64_t(r.arrows->x.size())}, {"weighting", r.arrows->weighting},
                                   {"ref", r.arrows->ref},             {"key_speed", r.arrows->key_speed}};
    if (const auto a = view_->canvas->arrow_layer(); r.vectors && a && a->painted) {
        json::array x, y, dx, dy, colours;           // (as drawn, in the picture's cells, lengths in blocks)
        for (size_t k = 0; k < a->x.size(); k++) {
            x.emplace_back(a->x[k]), y.emplace_back(a->y[k]), dx.emplace_back(a->dx[k]), dy.emplace_back(a->dy[k]);
            colours.push_back(int64_t(a->colours[k] & 0xffffff));
        }
        m["vectors"] = json::object{{"spacing", a->spacing}, {"x", x}, {"y", y}, {"dx", dx}, {"dy", dy}, {"colours", colours}};
    }
    d["map"] = m;
    d["readout"] = ss(view_->readout->text());
    d["voids"] = voids_->dump();
    d["critical"] = crit_->dump();
    d["flow"] = flow_->dump();
    d["marks"] = marks_->dump();
    d["mark_layers"] = int64_t(view_->canvas->mark_layers()->size());
    return d;
}

}  // namespace lamina::app
