// The Explore tab's 3D page (explore_3d_ui.h): what is asked for, made on a worker, and shown.
#include "explore_3d_ui.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QLineEdit>
#include <QMetaObject>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QString>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/grid_reads.h"
#include "../analysis/runs/machine.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/base/util.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "../gb_units.h"
#include "../memory_budget.h"
#include "explore_3d_make.h"
#include "explore_colour_bar.h"
#include "explore_map_titles.h"
#include "explore_rows.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "quiet_work.h"
#include "text.h"
#include "view3d_draw.h"
#include "view3d_ui.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace vol = lamina::explore::vol;
namespace ps = lamina::explore::presets;

namespace {

// work ahead: what a volume may take of memory, and read from files: of a field of the menu, of an output a step of the
// redshift away (and of the map's field once 3D was used)
constexpr double kAheadBytes = 1e9, kAheadRead = 2.5e8, kAheadStep = 6e8;
constexpr int kFieldsAhead = 6;

// whose range and opacity a preset's volume has: the whole box's, or those of one void or cluster
std::string look_name(const ps::Request& q, int cluster) {
    return "preset|" + q.id + ((q.id == "flow" && q.row >= 0) || cluster > 0 ? "|one" : "");
}

}  // namespace

void View3DPanel::follow() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out) return;
    list_presets(c->out);
    if (!out_ || out_->root != c->out->root || out_->n != c->out->n) {
        out_ = c->out;
        v3_->unit = out_->box ? "Mpc" : "cells";
        // (the void chosen for a preset about one is looked for in the other output: preset_wanted)
        const auto* p = ps::find(preset());
        const bool stays = close_ && !chose_ && p && p->of == ps::Of::one_void && c->out->box && std::abs(c->out->length()[0] / close_->box - 1) < 1e-3 &&
                           why_not(p->id, c->out).empty();
        if (stays) close_->carried = true;
        else close_.reset();
        aside_.reset(), chose_.reset();
        index_ = box_index_ = {c->out->n / 2, c->out->n / 2, c->out->n / 2};
        refit_ = true;
        if (restyled) restyled();
    }
    out_ = c->out;                               // (read again by a refresh: with the grids it has now)
    if (!close_) index_[size_t(c->axis)] = c->index;
    else if (close_->carried) box_index_[size_t(c->axis)] = c->index;
    request();
}

std::pair<std::string, std::string> View3DPanel::derivative_for(const Ctx3D& c) {
    // (decided once for the field shown: a change of colours or a turn asks nothing again)
    for (const Request3D* q : {waiting_.get(), busy_ ? inflight_.get() : nullptr, res_ ? &res_->req : nullptr})
        if (q && q->style == "volume" && q->c.out == c.out && q->c.field == c.field && q->c.component == c.component &&
            q->asked == c.gradient)
            return {q->c.gradient, q->stored_why};
    const ex::OutputSet& o = *c.out;
    if (!vol::computed_field(o, c.field, c.gradient)) return {c.gradient, ""};
    std::string why = vol::computed_why_not(o, c.field, c.component, c.gradient);
    const double need = vol::computed_bytes(o, c.field);
    if (why.empty() && !vol::computed_kept(o, c.field, c.component) &&
        need > available_memory_bytes() + vol::computed_freed() - memory_budget::kHeadroom &&
        !heavy_ok(owner_, "3D volume", need / gb::kMemory, nullptr))
        why = "not computed beside the run";
    if (why.empty()) return {c.gradient, ""};
    return {o.has(c.field) ? "stored" : "", why};
}

std::pair<int, std::string> View3DPanel::detail_for(const ex::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi) {
    const int want = detail_->currentData().toInt();
    for (const Request3D* q : {waiting_.get(), busy_ ? inflight_.get() : nullptr, res_ ? &res_->req : nullptr})
        if (q && q->style == "volume" && q->want == want && q->c.out.get() == &o && q->lo == lo && q->hi == hi)
            return {q->detail, q->note};
    const double need = vol::need_bytes(vol::window_shape(o, lo, hi, want)) + double(v3_->gpu_bytes());
    if (need <= 1e9) return {want, ""};
    auto fitting = [&](double room) {
        int best = vol::kDetails[0];
        for (int d : vol::kDetails)
            if (d < want && vol::need_bytes(vol::window_shape(o, lo, hi, d)) <= room) best = std::max(best, d);
        return best;
    };
    const double free = available_memory_bytes();
    const double held = res_ && res_->prep ? double(res_->prep->bytes()) : 0.0;
    auto instead = [&](int d, const char* why) {
        return std::pair{d, std::to_string(d) + "³ instead of " + std::to_string(want) + "³" + why};
    };
    if (free > 0 && need > free - 2e9 + held) return instead(fitting(free - 2e9 + held), ": memory is short");
    if (!heavy_ok(owner_, "3D volume", need / gb::kMemory, nullptr)) return instead(fitting(1e9), " beside the run");
    return {want, ""};
}

// the Planes style switched to by the view itself, the reason said beside the planes (a 1024³ divergence showed nothing
// but a message before)
void View3DPanel::planes_only(const Ctx3D& c, const std::string& why) {
    style_->blockSignals(true);
    style_->setCurrentIndex(style_->findData("planes"));
    style_->blockSignals(false);
    style_changed();
    style_note_ = "planes only: " + why;
    style_note_field_ = c.field;
}

// the request under way is no longer wanted
void View3DPanel::drop_request() {
    if (progress_) progress_->cancel = true;
    ++serial_;
    busy_ = false;
    waiting_.reset();
    ticker_->stop();
}

// nothing to show: said in the view's place, under the preset's name
void View3DPanel::say_nothing(const std::string& why, const Request3D& q) {
    clear();
    v3_->message = qs(sentence(why));
    say("");
    if (const auto* p = ps::find(q.preset.id.empty() ? preset() : q.preset.id); p && q.c.out) {
        Ctx3D c = q.c;
        c.label = p->name, c.component.clear();
        title(c, "");
        view_->colorbar->clear();
        view_->colorbar->setToolTip(QString());
    }
    buttons();
    v3_->update();
}

// why there are no voids yet, in the words of the 3D view: there is no tick here
std::string View3DPanel::void_words() const {
    const std::string t = void_state ? void_state() : "";
    return t.empty() ? "finding the voids…" : preset_words(t);
}

void View3DPanel::request() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out || c->field.empty()) return;
    want();
    const bool closed = close_.has_value();
    keep_void();
    if (closed != close_.has_value() && restyled) restyled();
    const lamina::LastAnswers last;              // (of a preset's files beside the grids)
    auto q = std::make_shared<Request3D>();
    q->c = *c;
    q->style = volume_style() ? "volume" : "planes";
    std::tie(q->lo, q->hi) = window(*c->out);
    if (close_) q->closed = {close_->row, close_->key};
    q->index = index_;
    for (int a = 0; a < 3; a++) q->shown[size_t(a)] = axes_[size_t(a)]->isChecked();
    q->first_levels = preview_levels, q->first_from = double(preview_from);
    // what is there from before the map was shown stays only if it is what is asked for now
    const bool back = std::exchange(resumed_, false) && res_;
    const auto* p = ps::find(preset());
    if (!(p ? preset_wanted(*p, *q, back) : q->style == "volume" ? volume_wanted(*q, back) : planes_wanted(*q))) return;
    if (back) clear();
    if (!res_ && q->style == "volume") {         // (no picture yet: the name of what is being made)
        title(q->c, "");
        view_->colorbar->clear();
        view_->colorbar->setToolTip(QString());
    }
    // one worker at a time: the one under way is told to stop, and this starts when it has (waiting for it here would
    // hold the window)
    if (running_) {
        progress_->cancel = true;
        ++serial_;
        busy_ = true;
        waiting_ = q;
        return;
    }
    start(q);
}

// the whole of what is asked for is on screen
bool View3DPanel::on_screen(const Request3D& q) const {
    return res_ && !res_->first && res_->req.vkey == q.vkey && res_->req.style == q.style;
}

bool View3DPanel::preset_wanted(const ps::Preset& p, Request3D& q, bool back) {
    const Ctx3D& c = q.c;
    auto cannot = [&](const std::string& why) {
        drop_request();
        say_nothing(why, q);
        return false;
    };
    q.preset = preset_request(c.out);
    list_presets(c.out);                         // (the run's other outputs are known by it)
    if (p.of == ps::Of::cluster && cluster_of_ != c.out->root) {
        const bool here = res_ && res_->built && res_->req.preset.id == p.id && res_->req.c.out->root == c.out->root;
        list_clusters(c.out->root, here ? res_->built->clusters : std::vector<std::string>());
    }
    const bool inside = p.of == ps::Of::inside;
    if (((p.skeleton && (p.of != ps::Of::one_void || close_)) || p.of == ps::Of::cluster || inside || q.preset.id == "halos" || q.preset.id == "fates") &&
        !files_there(c.out)) {                   // (files_known asks again)
        preset_why_ = "…";
        if (files_wanted) files_wanted();
        return cannot("looking for the preset's files…");
    }
    const std::string why_not = preset_why_ = this->why_not(p.id, c.out);
    form_->setRowVisible(later_, why_not.empty() && std::string(p.table) == "fates");
    const auto range = why_not.empty() ? ps::smoothing_of(q.preset) : std::nullopt;
    form_->setRowVisible(smoothing_, range.has_value());
    if (range) {
        const QSignalBlocker b(smoothing_);
        smoothing_->setMinimum(range->least);
        smoothing_->setValue(q.preset.smoothing > 0 ? q.preset.smoothing : range->value);
    }
    if (!why_not.empty()) return cannot(std::string(p.name) + ": " + why_not);
    want();
    if (p.voids && !q.preset.voids) q.preset = preset_request(c.out);        // (kept: there at once)
    if (p.voids && !q.preset.voids) return cannot(void_words());        // voids_changed asks again
    if (*p.table && !table_there(q)) return false;       // voids_changed asks again
    if (own_window()) {
        const auto vs = voids();
        if (close_ && close_->key != vs->key) {              // (of another catalogue: the void at that place, if there is one)
            resumed_ = back;
            const auto same = chose_ ? std::nullopt : ps::void_at(*vs->look->cat, close_->centre, close_->box);
            if (!same || !go_to(*same)) whole_box();
            return false;
        }
        std::optional<int64_t> row;
        if (inside && !close_) {             // the void inspected, else the one with the most voids inside
            row = vs->picked;
            if (!row) {
                const auto* g = group_there(q.preset.table, c.out, vs->look->cat, -1);
                if (!g) return cannot("finding the voids inside…");      // group_there asks again
                if (g->row >= 0) row = g->row;
            }
            if (!row)
                if (const auto top = ps::largest_voids(*vs->look->cat, 1); !top.empty()) row = top[0];
            if (!row) return cannot("no voids here");
        }
        if (inside) {                        // its window is that of the voids inside it
            const auto at = row ? row : std::optional<int64_t>(close_->row);
            if (!group_there(q.preset.table, c.out, vs->look->cat, *at)) return cannot("finding the voids inside…");
            if (close_ && close_->of != window_of(*at)) row = at;
        }
        if (row) {
            resumed_ = back;
            if (!close_) chose_ = Chose{*row, !vs->picked};
            if (!go_to(*row)) cannot("no voids here");           // (else it has asked again, with its window)
            return false;
        }
    }
    q.want = detail_->currentData().toInt();
    std::tie(q.detail, q.note) = detail_for(*c.out, q.lo, q.hi);
    q.preset.detail = q.detail;
    q.c.label = p.name, q.c.component.clear(), q.c.cmap.clear(), q.c.gradient = "stored";
    q.c.symmetric = q.c.contours = false, q.c.log = true;
    auto there = [&] {                       // shown, on its way, or kept
        q.vkey = ps::key_of(q.preset);
        if (on_screen(q)) {
            if (busy_) drop_request();
            if (back || !tf_ || tf_->of != look_name(q.preset, res_->built->cluster)) volume_shown();     // (back before the map's field was there)
            else apply_tf();
            return true;
        }
        if (under_way(q.vkey)) return true;
        const auto b = ps::kept(q.preset);
        if (b && back) clear();
        if (b) serve_now(preset_result(q, b));
        return bool(b);
    };
    if (there()) return false;
    if (const double need = ps::need_bytes(q.preset); need > 0) {
        // (asked once for each choice of a preset; a No ends with the run)
        const std::string of = ps::smoothing_name(p.id) + "|" + c.out->root + "|" + fmt("%g", q.preset.smoothing);
        if (heavy_asked_.first != of || (!heavy_asked_.second && machine::dtfe_processes().runs.empty())) {
            const bool yes = heavy_ok(owner_, "Caustic skeleton", need / gb::kMemory, nullptr);
            heavy_asked_ = {of, yes};
        }
        if (!heavy_asked_.second && !ps::own_window(q.preset)) return cannot(std::string(p.name) + ": not made beside the run");
        q.preset.walls = heavy_asked_.second;
        if (!q.preset.walls && there()) return false;
    }
    return true;
}

bool View3DPanel::volume_wanted(Request3D& q, bool back) {
    const Ctx3D& c = q.c;
    form_->setRowVisible(smoothing_, false);
    const auto [gradient, why] = derivative_for(c);
    if (gradient.empty()) {          // the planes show it: switched to by itself, the reason said beside them
        planes_only(c, why);
        return false;
    }
    q.asked = c.gradient, q.stored_why = why;
    const std::string family = c.out->gradient_family(c.field, gradient);
    if (gradient != c.gradient) q.c.gradient = gradient, q.c.label = c.out->field_label(c.field, family);
    q.want = detail_->currentData().toInt();
    std::tie(q.detail, q.note) = detail_for(*c.out, q.lo, q.hi);
    std::ostringstream k;
    k << c.out->root << "|" << c.field << "|" << family << "|" << c.component << "|" << c.log << "|" << q.lo[0] << "," << q.lo[1]
      << "," << q.lo[2] << "|" << q.hi[0] << "," << q.hi[1] << "," << q.hi[2] << "|" << q.detail << "|";
    const std::string view = k.str();
    for (const auto& f : ex::source_files(*c.out, c.field, gradient))
        k << ex::file_identity(f).value_or(f + ": gone") << "|";
    q.vkey = k.str();
    if (tf_ && !ranges_.count(tf_->of) && res_ && res_->req.vkey != q.vkey && res_->req.vkey.rfind(view, 0) == 0)
        tf_.reset();                 // the files are others now: their own range, unless one was set by hand
    if (on_screen(q)) {                    // the volume shown: recoloured only
        take_colours(res_->req.c, c);
        res_->req.note = q.note;
        res_->req.asked = q.asked, res_->req.stored_why = why;
        if (busy_) drop_request();
        if (back) volume_shown();
        else apply_tf();
        return false;
    }
    if (under_way(q.vkey)) {
        if (res_ && res_->first && res_->req.vkey == q.vkey) take_colours(res_->req.c, c), apply_tf();
        return false;
    }
    if (const auto p = kept_volume(q)) {
        if (back) clear();
        serve_now(volume_result(q, p));
        return false;
    }
    return true;
}

bool View3DPanel::planes_wanted(Request3D& q) {
    const Ctx3D& c = q.c;
    std::ostringstream k;
    k.precision(17);
    k << "planes|" << c.out->root << "|" << c.field << "|" << c.out->gradient_family(c.field, c.gradient) << "|" << c.component << "|"
      << c.smooth_mpc << "|" << c.smooth3d;
    for (const auto& e : {q.lo, q.hi})
        for (const double v : e) k << "|" << v;
    for (const auto& f : ex::source_files(*c.out, c.field, c.gradient)) k << "|" << ex::file_identity(f).value_or(f + ": gone");
    q.values_key = k.str();
    for (size_t a = 0; a < 3; a++) k << "|" << (q.shown[a] ? std::to_string(q.index[a]) : "-");
    k << "|" << c.cmap << "|" << c.log << "|" << c.symmetric << "|" << c.clip << "|" << c.contours << "|" << c.contour_detail << "|" << c.label;
    if (c.fixed) k << "|" << c.fixed->first << "," << c.fixed->second;
    q.vkey = k.str();
    if (on_screen(q)) {                            // as they are drawn already
        if (busy_) drop_request();
        planes_shown();
        return false;
    }
    if (res_ && !res_->prep) q.had = res_->raw;
    return true;
}

// the colours and contours of the map's field as they are chosen now
void View3DPanel::take_colours(Ctx3D& to, const Ctx3D& now) {
    to.cmap = now.cmap, to.contours = now.contours, to.contour_detail = now.contour_detail, to.scalar_dataset = now.scalar_dataset;
}

// the volume of this key is being made, or is next
bool View3DPanel::under_way(const std::string& vkey) const {
    const Request3D* q = waiting_ ? waiting_.get() : inflight_.get();
    return busy_ && q && q->style == "volume" && q->vkey == vkey;
}

void View3DPanel::start(std::shared_ptr<Request3D> q) {
    QuietWork::app().touched();
    const uint64_t serial = ++serial_;
    auto prog = std::make_shared<vol::Progress>();
    progress_ = prog;
    inflight_ = q;
    busy_ = true;
    if (q->style == "volume") ticker_->start();
    running_ = true;
    worker_ = std::thread([this, q, prog, serial] {
        const lamina::CancelScope scope(&prog->cancel);
        std::shared_ptr<Result3D> r;
        std::string why;
        bool cancelled = false;
        auto first = [&](std::shared_ptr<Result3D> f) {
            f->first = true;
            QMetaObject::invokeMethod(this, [this, serial, f] { served(serial, f); }, Qt::QueuedConnection);
        };
        try {
            if (!q->preset.id.empty()) {
                r = preset_result(*q, ps::build(q->preset, prog.get(), [&](std::shared_ptr<const ps::Built> b) { first(preset_result(*q, b)); }));
            } else if (q->style == "volume") {
                auto p = kept_volume(*q);
                if (!p) {
                    try {
                        if (const auto f = first_volume(*q, prog.get())) first(volume_result(*q, f));
                    } catch (const lamina::Cancelled&) {
                        throw;
                    } catch (const std::exception&) {        // (a copy that cannot be read: the volume itself says why)
                    }
                    prog->set_stage("");
                    const auto avg = vol::average_window(q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, prog.get(),
                                                         q->c.gradient);
                    prog->set_stage("colouring");
                    p = vol::prepare(avg, q->c.log, prog.get(), fitted(*q));
                }
                r = volume_result(*q, p);
            } else {
                r = read_planes(*q);
            }
        } catch (const lamina::Cancelled&) {
            cancelled = true;
        } catch (const std::exception& e) {
            why = e.what();
        }
        if (prog->cancel) cancelled = true;
        QMetaObject::invokeMethod(this, [this, serial, r, why, cancelled] {
            running_ = false;
            worker_.join();                      // (at its end)
            if (auto next = std::exchange(waiting_, nullptr)) {
                start(next);
                return;
            }
            if (r && why.empty() && !cancelled) served(serial, r);
            else failed(serial, why, cancelled);
        }, Qt::QueuedConnection);
    });
}

void View3DPanel::failed(uint64_t serial, const std::string& why, bool cancelled) {
    if (serial != serial_) return;
    busy_ = false;
    ticker_->stop();
    if (cancelled || !shown_) return;
    const bool volume = inflight_ && inflight_->style == "volume";
    const auto* p = inflight_ ? ps::find(inflight_->preset.id) : nullptr;
    if (p) {
        say_nothing(std::string(p->name) + ": " + why, *inflight_);
        return;
    }
    v3_->message = qs("Could not read the " + std::string(volume ? "volume" : "planes") + ": " + why);
    if (volume) {
        clear();
    } else {
        v3_->set_scene({}, v3_->lo(), v3_->hi());
    }
    say("");
}

namespace {

// a volume of the same field or preset, output and window
bool same_view(const Request3D& a, const Request3D& b) {
    return a.style == b.style && a.preset.id == b.preset.id && a.c.out->root == b.c.out->root && a.lo == b.lo && a.hi == b.hi &&
           (!a.preset.id.empty() || (a.c.field == b.c.field && a.c.component == b.c.component && a.c.gradient == b.c.gradient && a.c.log == b.c.log));
}

}  // namespace

// at hand: shown in place of what is being made
void View3DPanel::serve_now(std::shared_ptr<Result3D> r) {
    drop_request();
    served(serial_, std::move(r));
}

// (a first look: what was asked for is still being made)
void View3DPanel::served(uint64_t serial, std::shared_ptr<Result3D> r) {
    if (serial != serial_) return;
    if (!r->first) {
        busy_ = false;
        ticker_->stop();
    }
    const auto c = context ? context() : std::nullopt;
    if (!shown_ || !c || !c->out || c->out->root != r->req.c.out->root || r->req.style != (volume_style() ? "volume" : "planes") ||
        r->req.preset.id != preset() || (r->req.preset.id.empty() && r->req.c.field != c->field))
        return;
    if (r->first && res_ && !res_->first && same_view(res_->req, r->req)) return;      // (at another detail or smoothing: it stays)
    // (the colours chosen meanwhile)
    if (r->req.style == "volume" && r->req.preset.id.empty()) take_colours(r->req.c, *c);
    res_ = r;
    if (r->req.style == "volume") volume_shown();
    else planes_shown();
}

void View3DPanel::planes_shown() {
    const auto& r = *res_;
    v3_->set_scene(r.planes, r.lo, r.hi);
    v3_->plane_opacity = plane_opacity_->value() / 100.0;
    if (refit_) {
        refit_ = false;
        v3_->fit();
    }
    const auto& q = r.req;
    const ex::OutputSet& o = *q.c.out;
    const std::string bar = ex::colourbar_label(q.c.label, q.c.field, q.c.component, q.c.log);
    std::vector<std::pair<double, QColor>> marks;
    if (r.marks_of)
        for (size_t k = 0; k < r.marks_of->size() && k < r.mark_rgb.size(); k++)
            marks.emplace_back((*r.marks_of)[k], QColor::fromRgbF(float(r.mark_rgb[k][0]), float(r.mark_rgb[k][1]),
                                                                  float(r.mark_rgb[k][2])));
    view_->colorbar->set(q.c.cmap, r.vrange.first, r.vrange.second, qs(screen_bar_label(bar, q.c.log)), q.c.log,
                         r.nodata, marks);
    std::string planes, note;
    int stride = 1;
    for (int a = 0; a < 3; a++)
        if (const auto& pl = r.planes[size_t(a)]) {
            planes += (planes.empty() ? "" : ", ") + std::string(kAxes[a]) + " = " + fmt("%.2f", pl->pos);
            stride = std::max(stride, pl->stride);
        }
    title(q.c, planes.empty() ? "" : planes + (o.box ? " Mpc" : " cells"));
    auto add = [&](const std::string& t) { note += (note.empty() ? "" : " · ") + t; };
    if (planes.empty()) add("no plane ticked");
    if (stride > 1) add("one cell in " + std::to_string(stride) + " drawn");
    if (!style_note_.empty() && style_note_field_ == q.c.field) add(style_note_);
    say(note);
    build_voids();
}

void View3DPanel::title(const Ctx3D& c, const std::string& planes) {
    planes_said_ = planes;
    view_->title->setText(qs(title_words(c, true, false) + (res_ && res_->first && !res_->built ? " · <i>coarse preview</i>" : "")));
}

std::string View3DPanel::title_words(const Ctx3D& c, bool html, bool output) const {
    std::string t = c.label + ex::component_suffix(c.component);
    if (html) t = "<b>" + t + "</b>";
    if (output && c.out) {                       // (as the figure grid names its panels)
        const ex::OutputSet& o = *c.out;
        const QString who = qs(o.sim.empty() ? std::filesystem::path(o.dir).filename().generic_string() : o.sim);
        t += " · " + ss(html ? who.toHtmlEscaped() : who);
        if (o.redshift) t += " · " + save::at_redshift(*o.redshift);
    }
    return t + " · 3D" + (closed_named() ? " · void " + std::to_string(close_->row) : close_ ? " · close-up" : "") +
           (res_ && res_->built && !res_->built->subject.empty() ? " · " + res_->built->subject : "") +
           (planes_said_.empty() ? "" : " · " + planes_said_);
}

void View3DPanel::volume_shown() {
    const auto& r = *res_;
    const auto& q = r.req;
    const ps::Built* b = r.built.get();
    // a cluster's window is known only now: flown to from the whole box, and back
    const bool of_clusters = b && clusters(), moved = of_clusters && (v3_->lo() != r.lo || v3_->hi() != r.hi);
    const auto whole = window(*q.c.out);
    const bool near = (v3_->lo() == whole.first && v3_->hi() == whole.second) || (b && b->cluster == 0);
    v3_->set_shapes(b ? b->scene : nullptr);
    v3_->set_volume(r.prep, r.lo, r.hi);
    if (of_clusters) {
        cluster_n_ = b->cluster;
        list_clusters(q.c.out->root, b->clusters);
        if (moved && !refit_) v3_->fly_to(r.lo, r.hi, near ? View3D::kFlight : 0);
    }
    bool fresh = false;                          // (a range of its own: what is typed in the boxes was of another)
    const std::string of = b ? look_name(q.preset, b->cluster) : q.c.field + "|" + q.c.out->gradient_family(q.c.field, q.c.gradient) + "|" + q.c.component + "|" + (q.c.log ? "log" : "lin") + "|" + (q.c.symmetric ? "sym" : "");
    if (!tf_ || tf_->of != of) {
        const auto kept = ranges_.find(of);
        tf_ = Tf{of, 0, 1};
        fresh = true;
        const End set = kept != ranges_.end() ? End::set : End::own;
        if (set == End::set) std::tie(tf_->lo, tf_->hi) = kept->second;
        else tf_whole();
        tf_ends_ = {set, set};
        if (b) {
            const QSignalBlocker s1(opacity_), s2(shade_);
            opacity_->setValue(opacity_position(b->look.opacity));
            shade_->setChecked(b->look.shade);
        }
    } else if (!b && tf_first_) {                // over a first look: its own ends give way to this volume's
        const Tf was = *tf_;
        const auto ends = span();
        tf_whole();
        if (tf_ends_[0] != End::own) tf_->lo = tf_ends_[0] == End::set ? was.lo : ends.first;
        if (tf_ends_[1] != End::own) tf_->hi = tf_ends_[1] == End::set ? was.hi : ends.second;
        if (!(tf_->hi > tf_->lo)) *tf_ = was;
        if (!r.first && tf_ends_ != std::array{End::own, End::own}) ranges_[of] = {tf_->lo, tf_->hi};
    }
    tf_first_ = r.first && !b && (fresh || tf_first_);       // (a range held from the volume before stays)
    sliders();
    range_texts(fresh || !(lo_box_->hasFocus() || hi_box_->hasFocus()));
    apply_tf();
    if (refit_) {
        refit_ = false;
        v3_->fit();
    }
    build_voids();
    if (!r.first) ahead_->start();
}

// The volumes that the next click is likely to ask for, made in the quiet with the same steps and kept: with the map on
// screen that of its field, so that 3D is there at once; with a volume on screen those a step of the redshift away and of
// the other fields. Only where little is read for it: from a coarse copy, a grid in memory or a small one; more for the
// map's field once 3D was used
void View3DPanel::look_ahead() {
    std::vector<QuietWork::Job> jobs;
    const bool volumes = near && volume_style() && preset().empty() && !busy_ && !close_ && !vol::volumes_capped();
    const auto all = volumes ? near() : std::vector<Ctx3D>{};
    const int detail = detail_->currentData().toInt();
    int fields = 0;
    for (const Ctx3D& c : all) {
        if (!c.out || !applicable(c.out.get()).empty() || c.field.rfind("scalar", 0) == 0) continue;       // (a scalar's unit is read with HDF5)
        const bool own = all.front().out && c.out->root == all.front().out->root;
        if (shown_ ? &c == &all.front() : &c != &all.front()) continue;
        if (shown_ && own && ++fields > kFieldsAhead) break;
        Request3D q;
        q.c = c, q.detail = detail;
        const auto l = c.out->lo(), n = c.out->length();
        for (size_t a = 0; a < 3; a++) q.lo[a] = l[a], q.hi[a] = l[a] + n[a];
        if (vol::need_bytes(vol::window_shape(*c.out, q.lo, q.hi, detail)) > kAheadBytes) continue;
        jobs.push_back({c.out->root + "|" + c.field + "|" + c.component + "|" + c.gradient + (c.log ? "|log|" : "|") + std::to_string(detail),
                        [q, most = shown_ ? own ? kAheadRead : kAheadStep : used_ ? kAheadStep : kAheadRead](const std::atomic<bool>&) {
                            if (kept_volume(q) || vol::read_bytes(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.gradient) > most)
                                return;
                            const auto avg = vol::average_window(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, nullptr, q.c.gradient);
                            vol::prepare(avg, q.c.log, nullptr, fitted(q));
                        }});
    }
    QuietWork::app().want("3d", std::move(jobs), 2);
#ifndef __APPLE__
    if (!used_ && !shown_) return;               // (Vulkan and OpenGL start on the window's own thread: only once 3D was used)
#endif
    if (!vol::volumes_capped() && volume_style()) v3_->warm(used_);
}

}  // namespace lamina::app
