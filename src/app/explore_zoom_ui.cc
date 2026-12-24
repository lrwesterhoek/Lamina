#include "explore_zoom_ui.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <tuple>
#include "../env_knobs.h"
#include "../memory_budget.h"
#include "../posix_compat.h"

#include "../analysis/explore_data.h"
#include "../analysis/explore_server.h"
#include "../analysis/machine.h"
#include "../analysis/util.h"
#include "explore_rows.h"
#include "explore_server_ui.h"
#include "explore_voids_ui.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;

namespace {

std::string pf(const char* f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

double fields_bytes(const ex::ZoomFields& f) {
    double b = 0;
    for (const auto& [k, v] : f.data) b += double(v.size()) * sizeof(double);
    return b;
}

std::string duration(double s) {
    if (s < 60) return pf("%.1f s", s);
    if (s < 3600) return pf("%d min %02d s", int(s) / 60, int(s) % 60);
    return pf("%d h %02d min", int(s) / 3600, (int(s) % 3600) / 60);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ ZoomShot
std::string ZoomShot::where() const {
    const auto& z = region;
    const char* unit = out && out->box ? "Mpc" : "cells";
    return pf("%c %.2f–%.2f, %c %.2f–%.2f %s", "xyz"[z.rest[0]], z.a0[0], z.a0[1], "xyz"[z.rest[1]], z.a1[0], z.a1[1],
              unit);
}

int64_t ZoomShot::n0() const {
    if (!fields) return 0;
    const int r0 = fields->dim == 2 ? 0 : region.axis == 0 ? 1 : 0;
    return fields->shape[size_t(r0)];
}

int64_t ZoomShot::n1() const {
    if (!fields) return 0;
    const int r1 = fields->dim == 2 ? 1 : region.axis == 2 ? 1 : 2;
    return fields->shape[size_t(r1)];
}

std::string zoom_memo_key(const ex::OutputSet& o, const ex::ZoomRegion& z, bool exact,
                          const std::pair<std::string, std::string>& chosen) {
    std::vector<std::string> stamp;
    std::vector<std::string> paths;
    for (const auto& f : o.files) paths.push_back(f.path);
    paths.push_back(o.root + ".gui.json");
    for (const auto& p : paths) {
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0) continue;
#ifdef __APPLE__
        const long long ns = (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
        const long long ns = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
        stamp.push_back(fs::path(p).filename().generic_string() + ":" + std::to_string(ns) + ":" +
                        std::to_string((long long)st.st_size));
    }
    std::sort(stamp.begin(), stamp.end());
    std::string key = o.root + pf("|%d|%lld|%lld|%.9f|%.9f|%.9f|%.9f|%d|", z.axis, (long long)z.index,
                                  (long long)z.thickness, z.a0[0], z.a0[1], z.a1[0], z.a1[1], z.res);
    for (const auto& s : stamp) key += s + ";";
    key += exact ? "|exact" : "|point";
    return chosen.first.empty() && chosen.second.empty() ? key : key + "|" + chosen.first + "|" + chosen.second;
}

bool start_ok(QWidget* owner, const std::string& title, ex::Takes takes, bool is_long,
              const std::function<std::optional<double>()>& memory) {
    const auto runs = machine::dtfe_processes().runs;
    if (memory) takes.memory_gb = memory();
    else if (!is_long && runs.empty()) return true;
    const std::optional<double> free = machine::memory_status().free_gb;
    const bool known = takes.memory_gb && free;
    const bool fits = known && *takes.memory_gb <= *free - (runs.empty() ? 0.0 : memory_budget::kHeadroom / gb::kMemory);
    if (!is_long && (fits || (!known && runs.empty()))) return true;
    std::string text = ex::takes_text(takes, free);
    if (!runs.empty())
        text += (text.empty() ? "" : "\n\n") + runs.front().name + " is running" + (fits ? "" : " and may be killed if memory runs out");
    text += (text.empty() ? "" : "\n\n") + (title == kZoomExactText ? std::string("Start the zoom") : title) + "?";
    if (heavy_ok_test_answer) return heavy_ok_test_answer(title, text);
    return QMessageBox::question(owner, qs(title), qs(text)) == QMessageBox::Yes;
}

double zoom_keep_bytes() {
    static const double b = [] {
        const double gb = ::Env::real("LAMINA_ZOOM_KEEP_GB", 0);
        return gb > 0 ? gb * gb::kMemory : physical_memory_bytes() / 8;
    }();
    return b;
}

std::optional<ex::Plane> zoom_field_plane(const ZoomShot& s, const std::string& name, const std::string& component) {
    if (!s.fields) return std::nullopt;
    auto p = ex::zoom_plane(*s.fields, name, component, s.region.axis, s.region.index - s.i0);
    if (p && name == "scalar" && s.out) {         // the map's units (OutputSet.velocity_factor: a^a_scaling)
        const double f = s.out->velocity_factor("scalar");
        for (double& v : p->v) v *= f;
    }
    return p;
}

// ------------------------------------------------------------------------------------------------ ZoomPanel
ZoomPanel::ZoomPanel(QVBoxLayout* v, QWidget* owner) : QObject(owner), owner_(owner) {
    kinds_ = new QButtonGroup(this);
    view_ = new QRadioButton(kZoomViewText);
    point_ = new QRadioButton(kZoomPointText);
    exact_ = new QRadioButton(kZoomExactText);
    point_->setToolTip("From the tessellation, at up to 2 × 2 points a pixel");
    exact_->setToolTip("Runs the program again on the region");
    view_->setChecked(true);
    auto* krow = new WrapRow;
    for (auto* b : {view_, point_, exact_}) {
        kinds_->addButton(b);
        krow->addWidget(b);
    }
    v->addLayout(krow);
    auto* zrow = new WrapRow;
    res_ = new QSpinBox;
    res_->setRange(64, 4096);
    res_->setSingleStep(64);
    res_->setValue(kZoomResDefault);
    res_->setSuffix(" per side");
    res_->setToolTip("Along the longer side");
    zrow->addWidget(res_);
    cancel_ = new QPushButton("Cancel");
    cancel_->setEnabled(false);
    back_ = new QPushButton("Back");
    back_->setEnabled(false);
    out_ = new QPushButton("Whole slice");
    out_->setEnabled(false);
    for (auto* b : {cancel_, back_, out_}) zrow->addWidget(b);
    v->addLayout(zrow);
    stretch_ = new WrapCheck("Stretch the colours to the zoom");
    v->addWidget(stretch_);
    auto* prow = new QHBoxLayout;
    bar_ = new QProgressBar;
    bar_->setTextVisible(false);
    bar_->setMaximumHeight(10);
    bar_->setVisible(false);
    prow->addWidget(bar_, 1);
    time_ = new QLabel;
    time_->setStyleSheet("color: gray");
    time_->setVisible(false);
    prow->addWidget(time_);
    v->addLayout(prow);
    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setStyleSheet("color: gray");
    state_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    v->addWidget(state_);
    tick_ = new QTimer(this);
    tick_->setInterval(200);
    connect(tick_, &QTimer::timeout, this, [this] {
        time_->setText(qs(duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count())));
    });
    connect(cancel_, &QPushButton::clicked, this, [this] { cancel(); });
    connect(back_, &QPushButton::clicked, this, [this] {
        if (on_back) on_back();
    });
    connect(out_, &QPushButton::clicked, this, [this] {
        if (on_out) on_out();
    });
    connect(stretch_, &QCheckBox::toggled, this, [this] {
        if (shown_ && changed) changed();
    });
    connect(view_, &QRadioButton::toggled, this, [this] { sync_rows(); });
    connect(point_, &QRadioButton::toggled, this, [this] { need_tessellation(); });
    sync_rows();
}

ZoomPanel::~ZoomPanel() {
    if (run_) {
        run_->cancel = true;
        run_->kill();
    }
    join();
}

void ZoomPanel::join() {
    if (thread_.joinable()) thread_.join();
}

std::string ZoomPanel::kind() const { return exact_->isChecked() ? "exact" : point_->isChecked() ? "point" : "view"; }

void ZoomPanel::set_kind(const std::string& k) {
    (k == "exact" ? exact_ : k == "point" ? point_ : view_)->setChecked(true);
}

boost::json::object ZoomPanel::state() const {
    return {{"kind", kind()}, {"res", res()}, {"stretch", stretch()}};
}

void ZoomPanel::restore_state(const boost::json::object& d) {
    const auto *k = d.if_contains("kind"), *r = d.if_contains("res"), *s = d.if_contains("stretch");
    if (r && r->is_int64()) res_->setValue(int(r->as_int64()));
    if (s && s->is_bool()) stretch_->setChecked(s->as_bool());
    if (k && k->is_string()) set_kind(std::string(k->as_string()));
}

void ZoomPanel::sync_rows() {
    const bool on = kind() != "view" || shown_;
    res_->setVisible(on);
    stretch_->setVisible(on);
}

void ZoomPanel::need_tessellation() {
    if (kind() == "point" && server_) server_->need();
}

int ZoomPanel::res() const { return res_->value(); }
bool ZoomPanel::stretch() const { return stretch_->isChecked(); }
std::string ZoomPanel::state_text() const { return ss(state_->text()); }

void ZoomPanel::set_state(const std::string& text, Line line) {
    state_->setText(qs(text));
    line_ = line;
}

void ZoomPanel::set_view_note(const std::string& text, bool kept) {
    if (running_ || shown_) return;               // the zoom's own line stays
    if (text.empty() && line_ != Line::magnified && line_ != Line::kept_magnified) return;   // another line (a note) stays
    set_state(text, text.empty() ? Line::own : kept ? Line::kept_magnified : Line::magnified);
}

void ZoomPanel::drop_kept_line() {
    if (line_ == Line::kept || line_ == Line::kept_magnified) set_state("");
}

void ZoomPanel::set_buttons(bool back, bool whole) {
    can_back_ = back, can_out_ = whole;
    set_3d(in_3d_);
}

void ZoomPanel::set_3d(bool on) {
    in_3d_ = on;
    const std::string why = on ? "not in 3D" : "";
    for (QWidget* w : {static_cast<QWidget*>(view_), static_cast<QWidget*>(point_), static_cast<QWidget*>(exact_),
                       static_cast<QWidget*>(res_)})
        set_use(w, true, why);
    set_use(stretch_, true, on ? why : no_stretch_);
    set_use(back_, can_back_, why);
    set_use(out_, can_out_, why);
}

void ZoomPanel::set_own_range(const std::string& why) {
    if (why == no_stretch_) return;
    no_stretch_ = why;
    set_3d(in_3d_);
}

QWidget* ZoomPanel::widget(const std::string& name) const {
    if (name == "kind_view") return view_;
    if (name == "kind_point") return point_;
    if (name == "kind_exact") return exact_;
    if (name == "res") return res_;
    if (name == "stretch") return stretch_;
    if (name == "cancel") return cancel_;
    if (name == "back") return back_;
    if (name == "out") return out_;
    return nullptr;
}

std::shared_ptr<ZoomShot> ZoomPanel::memo_get(const std::string& key) {
    for (auto it = memo_.begin(); it != memo_.end(); ++it)
        if (it->first == key) {
            auto shot = it->second;
            memo_.splice(memo_.begin(), memo_, it);
            return shot;
        }
    return nullptr;
}

void ZoomPanel::memo_put(const std::string& key, std::shared_ptr<ZoomShot> shot) {
    for (auto it = memo_.begin(); it != memo_.end(); ++it)
        if (it->first == key) {
            memo_.erase(it);
            break;
        }
    memo_.emplace_front(key, std::move(shot));
}

double ZoomPanel::held_bytes() const {
    std::set<const ex::ZoomFields*> f;
    if (shown_) f.insert(shown_->fields.get());
    for (const auto& s : history_) f.insert(s->fields.get());
    for (const auto& [k, s] : memo_) f.insert(s->fields.get());
    double b = 0;
    for (const auto* p : f) b += p ? fields_bytes(*p) : 0;
    return b;
}

double ZoomPanel::let_go(double bytes, size_t levels) {
    const double had = held_bytes();
    if (history_.size() > levels) history_.erase(history_.begin(), history_.end() - std::ptrdiff_t(levels));
    auto needed = [&](const ZoomShot& s) {
        return (shown_ && shown_->fields == s.fields) ||
               std::any_of(history_.begin(), history_.end(), [&](const auto& h) { return h->fields == s.fields; });
    };
    for (auto it = memo_.end(); it != memo_.begin() && had - held_bytes() < bytes;) {
        --it;
        if (!needed(*it->second)) it = memo_.erase(it);
    }
    return had - held_bytes();
}

// The zooms held here and by the nested zoom down to zoom_keep_bytes(): first the nested squares not shown, then the
// oldest zooms that Back does not need, then the first levels of Back. The one shown stays.
void ZoomPanel::trim() {
    const auto over = [this] { return held_bytes() + (nested_held ? nested_held() : 0) - zoom_keep_bytes(); };
    if (over() > 0 && nested_let_go) nested_let_go(over());
    while (over() > 0) {
        let_go(over());
        if (over() <= 0 || history_.empty()) return;
        history_.erase(history_.begin());
    }
}

void ZoomPanel::dragged(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z_in,
                        std::optional<ZoomColours> colours, int least_res) {
    if (!o) return;
    if (kind() == "view") return;                // (Magnify is the canvas's)
    if (carrying()) {                            // (a carried window's values give way)
        drop_carried();
        next_ = [this, o, z_in, colours, least_res] { dragged(o, z_in, colours, least_res); };
        return;
    }
    if (running_) {
        set_state("A zoom is running: cancel it first");
        return;
    }
    ex::ZoomRegion z = z_in;
    z.res = std::max(res(), std::min(least_res, res_->maximum()));
    const int depth = shown_ ? shown_->depth + 1 : 1;
    if (kind() == "point") {
        point(o, z, depth, colours);
        return;
    }
    ex::PlanOptions po = server_->plan_options(*o);
    po.make_dir = false;                          // first the plan alone: its region is the memory's key
    ex::ExactPlan plan;
    try {
        plan = ex::exact_zoom_plan(*o, z, po);
    } catch (const std::exception& e) {
        set_state(std::string("⚠ ") + e.what());
        return;
    }
    if (plan.cmd.empty()) {
        set_state("⚠ " + plan.note);
        if (plan.note == server_->why_not(*o)) server_->open_group();
        if (status) status(plan.note);
        return;
    }
    ex::ZoomRegion gridded = z;
    gridded.a0 = plan.e0, gridded.a1 = plan.e1;
    const std::string key = zoom_memo_key(*o, gridded, true, {po.snapshot, po.ics});
    if (auto hit = memo_get(key)) {               // the same exact zoom ran a moment ago: no run, no question
        auto shot = std::make_shared<ZoomShot>(*hit);
        shot->depth = depth, shot->memo = true, shot->seconds.reset();
        if (colours) shot->colours = colours;
        show_shot(shot);
        return;
    }
    const auto est = ex::exact_zoom_estimate(plan);
    const ex::Takes takes = est ? ex::exact_zoom_takes(*est) : ex::Takes();
    if (!start_ok(owner_, kZoomExactText, takes, takes.is_long(), [&] { return ex::exact_zoom_memory_gb(plan); })) {
        set_state("Not started");
        return;
    }
    po.make_dir = true;
    try {
        plan = ex::exact_zoom_plan(*o, z, po);
    } catch (const std::exception& e) {
        set_state(std::string("⚠ ") + e.what());
        return;
    }
    if (plan.cmd.empty()) {
        set_state("⚠ " + plan.note);
        return;
    }
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = gridded;
    shot->i0 = plan.i0;
    shot->depth = depth;
    shot->exact = true;
    shot->ps = plan.ps;
    shot->mass_weighted_map = plan.mass_weighted_map;
    shot->colours = colours;
    join();
    run_ = std::make_shared<ex::ExactRun>();
    point_running_ = false;
    begin_progress();
    const auto cells = ex::zoom_cells(z);
    set_state(pf("Running, %lld × %lld cells", (long long)cells[0], (long long)cells[1]) +
              (est && est->time ? ", " + times::about(*est->time) : ""));
    if (changed) changed();
    auto run = run_;
    thread_ = std::thread([this, plan, run, shot, key] {
        std::string why;
        try {
            ex::run_exact(plan, *run, [this](const ex::ExactStep& s) {
                QMetaObject::invokeMethod(this, [this, s] { progress(s); }, Qt::QueuedConnection);
            });
            auto f = std::make_shared<ex::ZoomFields>(ex::load_exact_fields(plan.root, plan.grid, shot->out->redshift));
            shot->fields = f;
        } catch (const std::exception& e) {
            why = e.what();
        }
        std::error_code ec;
        fs::remove_all(plan.out_dir, ec);
        if (why.empty())
            QMetaObject::invokeMethod(this, [this, shot, key] { finished(shot, key); }, Qt::QueuedConnection);
        else
            QMetaObject::invokeMethod(this, [this, why] { failed(why); }, Qt::QueuedConnection);
    });
}

void ZoomPanel::begin_progress() {
    running_ = true;
    cancel_->setEnabled(true);
    t0_ = std::chrono::steady_clock::now();
    bar_->setRange(0, 0);
    bar_->setVisible(true);
    time_->setText(qs(duration(0)));
    time_->setVisible(true);
    tick_->start();
}

void ZoomPanel::drop_point_memo() {
    for (auto it = memo_.begin(); it != memo_.end();)
        it = it->second->exact ? std::next(it) : memo_.erase(it);
}

// explore_zoom._dragged's point branch and _point_zoom: the region from the loaded tessellation (loaded first when it
// can be without asking), from memory when it was evaluated a moment ago
void ZoomPanel::point(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, int depth,
                      std::optional<ZoomColours> colours) {
    if (!server_) return;
    const ex::PointZoomPlan plan = ex::point_zoom_plan(*o, z, 2);
    if (!plan.note.empty()) {
        set_state("⚠ " + plan.note);
        return;
    }
    ex::ZoomRegion gridded = z;
    gridded.a0 = plan.e0, gridded.a1 = plan.e1;
    const std::string key = zoom_memo_key(*o, gridded, false, server_->chosen(*o));
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = gridded;
    shot->i0 = plan.i0;
    shot->depth = depth;
    shot->exact = false;
    shot->sub = plan.sub;
    shot->thinned = plan.thinned;
    shot->ps = o->is_ps();
    shot->other_cells = !ex::lattice_elements(*o).empty();
    shot->colours = colours;
    if (auto hit = memo_get(key)) {               // the same region was evaluated a moment ago
        auto s = std::make_shared<ZoomShot>(*hit);
        s->depth = depth, s->memo = true, s->seconds.reset();
        if (colours) s->colours = colours;
        show_shot(s);
        return;
    }
    auto go = [this, plan, shot, key] {
        load_waiting_ = false;
        if (running_) return;
        point_running_ = true;
        begin_progress();
        set_state("0 of " + ex::commas_text(int64_t(plan.points())) + " points");
        if (changed) changed();
        point_stop_ = server_->point_zoom(
            plan,
            [this](uint64_t a, uint64_t b) {
                if (!point_running_) return;
                bar_->setRange(0, 1000);
                bar_->setValue(int(1000.0 * double(a) / double(std::max<uint64_t>(1, b))));
                set_state(ex::commas_text(int64_t(a)) + " of " + ex::commas_text(int64_t(b)) + " points");
            },
            [this, shot, key](std::shared_ptr<ex::ZoomFields> f) {
                shot->fields = std::move(f);
                finished(shot, key);
            },
            [this](const std::string& why) {   // (its own failure: the map's zoom ends, its line says why)
                if (point_running_) failed(why);
            });
    };
    if (server_->running_for(o.get())) {
        go();
        return;
    }
    if (server_->load_then(o, go)) {
        load_waiting_ = true;
        cancel_->setEnabled(true);
        set_state("Loading the tessellation…");
        if (changed) changed();
        return;
    }
    const std::string need = "Point values need the tessellation";       // (its group says what is missing)
    const std::string todo = server_->why_not(*o).empty() ? server_->to_do(*o) : "";
    server_->open_group();
    set_state(need + (todo.empty() ? "" : ": " + todo + " it first"));
    if (answer) answer(need + (todo.empty() ? ": see the Zoom tab" : ": " + todo + " it on the Zoom tab"));
}

void ZoomPanel::progress(const ex::ExactStep& s) {
    if (!running_) return;
    set_state(s.text);
    if (s.total) {
        bar_->setRange(0, s.total);
        bar_->setValue(s.done);
    }
}

void ZoomPanel::end_progress() {
    if (!point_running_ && server_) server_->refresh();      // (an exact zoom keeps the tessellation it has made)
    tick_->stop();
    bar_->setVisible(false);
    time_->setVisible(false);
    running_ = false;
    point_running_ = carried_ = false;
    cancel_->setEnabled(false);
}

void ZoomPanel::drop_carried() {
    if (!carrying() || !point_stop_) return;
    dropped_ = true;
    *point_stop_ = true;
}

void ZoomPanel::finished(std::shared_ptr<ZoomShot> shot, const std::string& key) {
    const bool cancelled = shot->exact ? run_ && run_->cancel : point_stop_ && *point_stop_;    // (on its last step)
    end_progress();
    join();
    shot->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    memo_put(key, shot);
    if (std::exchange(dropped_, false)) ended_quietly();
    else if (cancelled) failed(ex::kCancelled);
    else show_shot(shot);
}

void ZoomPanel::ended_quietly() {
    if (line_ == Line::own) set_state("");         // (its progress)
    if (auto next = std::exchange(next_, nullptr)) next();
    else if (changed) changed();
}

void ZoomPanel::failed(const std::string& why) {
    end_progress();
    join();
    if (std::exchange(dropped_, false)) {
        ended_quietly();
        return;
    }
    const bool cancelled = why == ex::kCancelled;
    set_state(cancelled ? "Cancelled" : "⚠ " + why);
    if (status) status(cancelled ? "Zoom cancelled" : why);
    if (changed) changed();
}

bool ZoomPanel::carry(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, bool exact_first, bool points,
                      std::optional<ZoomColours> colours) {
    if (!o || running_) return false;
    for (const bool exact : {exact_first, !exact_first}) {
        ex::ZoomRegion g = z;
        ex::PlanOptions po = server_->plan_options(*o);
        po.make_dir = false;
        try {
            if (exact) {
                const ex::ExactPlan plan = ex::exact_zoom_plan(*o, z, po);
                if (plan.cmd.empty()) continue;
                g.a0 = plan.e0, g.a1 = plan.e1;
            } else {
                const ex::PointZoomPlan plan = ex::point_zoom_plan(*o, z, 2);
                if (!plan.note.empty()) continue;
                g.a0 = plan.e0, g.a1 = plan.e1;
            }
        } catch (const std::exception&) {
            continue;
        }
        if (auto hit = memo_get(zoom_memo_key(*o, g, exact, {po.snapshot, po.ics}))) {
            auto s = std::make_shared<ZoomShot>(*hit);
            s->depth = 1, s->memo = true, s->seconds.reset();
            show_shot(s);
            return true;
        }
    }
    if (points && server_ && server_->running_for(o.get())) {
        point(o, z, 1, colours);
        carried_ = running_;
        return true;
    }
    return false;
}

void ZoomPanel::show_shot(std::shared_ptr<ZoomShot> shot) {
    if (shown_ && shot->depth > shown_->depth) history_.push_back(shown_);
    shown_ = std::move(shot);
    sync_rows();
    trim();
    say_level();
    out_->setEnabled(true);
    back_->setEnabled(true);
    if (changed) changed();
}

// the size and the region stand in the map's title
void ZoomPanel::say_level() {
    set_state(pf("Level %d", shown_->depth) + (shown_->memo || !shown_->seconds ? "" : " · " + duration(*shown_->seconds)) +
              (shown_->thinned.empty() ? "" : " · " + shown_->thinned));
}

void ZoomPanel::load_ended() {
    if (!load_waiting_) return;
    load_waiting_ = false;
    cancel_->setEnabled(running_);
    set_state("Tessellation not loaded");
    if (changed) changed();
}

void ZoomPanel::cancel() {
    if (running_ && point_running_ && point_stop_) {
        *point_stop_ = true;
        set_state("Cancelling…");
        return;
    }
    if (!running_ && load_waiting_ && server_) server_->cancel_load();   // (its end comes back to load_ended)
    if (!running_ || !run_) return;
    run_->cancel = true;
    run_->kill();
    set_state("Cancelling…");
}

bool ZoomPanel::back() {
    if (!shown_) return false;
    if (history_.empty()) return false;
    if (!carrying()) cancel();                     // (a deeper one on its way: it would come back into view)
    shown_ = history_.back();
    history_.pop_back();
    shown_->memo = true;
    say_level();
    if (changed) changed();
    return true;
}

void ZoomPanel::clear(const std::string& why) {
    const bool had = shown_ != nullptr;
    shown_.reset();
    history_.clear();
    sync_rows();
    if (!running_) set_state(why);
    if (had && changed) changed();
}

}  // namespace lamina::app
