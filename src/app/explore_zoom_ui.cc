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
#include <regex>
#include <stdexcept>
#include "../posix_compat.h"

#include "../analysis/explore_data.h"
#include "../analysis/explore_server.h"
#include "explore_server_ui.h"
#include "explore_voids_ui.h"
#include "widgets.h"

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

constexpr const char* kViewTip =
    "Magnifies the picture on screen: nothing is evaluated again, so it is instant, and it stays while you step "
    "through slices, fields and redshifts. The scroll wheel or a pinch zooms too; a two-finger scroll or a "
    "middle-button drag moves the magnified picture; Back and Zoom out return.";
constexpr const char* kPointTip =
    "The fields AT points of the dragged region, at the resolution below (no grid involved), from the output's "
    "tessellation: every pixel the mean of 2 × 2 points (one per pixel past 4096² points), as thick as the map's "
    "slab; every field of the list comes from that one evaluation. The tessellation is built once (Source, above) and "
    "loaded when a drag or a click needs it.";
constexpr const char* kExactTip =
    "Runs DTFE / PS-DTFE again on the dragged region, as thick as the map's slab: every cell the exact average over "
    "its volume (mass is conserved), on square cells, that many across the region's longer side. A whole run, so "
    "slower; a phase-space run tessellates the whole box as the original run did and deposits only into the "
    "region, so the zoom shows exactly what a full run at that resolution would show there. It reuses the "
    "tessellation cache on disk and skips the partitions whose streams never reach the region.";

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

std::string zoom_memo_key(const ex::OutputSet& o, const ex::ZoomRegion& z, bool exact) {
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
    return key + (exact ? "|exact" : "|point");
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
ZoomPanel::ZoomPanel(QVBoxLayout* v, QWidget* owner, std::string repo, std::function<std::string()> data_root)
    : QObject(owner), owner_(owner), repo_(std::move(repo)), data_root_(std::move(data_root)) {
    auto* note = new QLabel(
        "Drag a rectangle on the map (or scroll, or pinch). Magnify is instant; point values and exact cell averages "
        "evaluate the region again at the resolution below. A click on the map lists the streams at that point. A "
        "middle-button drag moves a magnified picture.");
    note->setWordWrap(true);
    note->setStyleSheet("color: gray");
    v->addWidget(note);
    kinds_ = new QButtonGroup(this);
    view_ = new QRadioButton(kZoomViewText);
    point_ = new QRadioButton(kZoomPointText);
    exact_ = new QRadioButton(kZoomExactText);
    view_->setToolTip(kViewTip);
    point_->setToolTip(kPointTip);
    exact_->setToolTip(kExactTip);
    view_->setChecked(true);
    auto* krow = new QHBoxLayout;
    for (auto* b : {view_, point_, exact_}) {
        kinds_->addButton(b);
        krow->addWidget(b);
    }
    krow->addStretch(1);
    v->addLayout(krow);
    auto* zrow = new QHBoxLayout;
    res_ = new QSpinBox;
    res_->setRange(64, 4096);
    res_->setSingleStep(64);
    res_->setValue(kZoomResDefault);
    res_->setSuffix(" per side");
    res_->setToolTip("Cells along the zoomed region's longer side (square cells: the shorter side gets fewer)");
    zrow->addWidget(res_);
    cancel_ = new QPushButton("Cancel");
    cancel_->setToolTip("Stop the zoom that is running");
    cancel_->setEnabled(false);
    back_ = new QPushButton("Back");
    back_->setToolTip("Back to the previous magnification or zoom level, kept in memory (no new evaluation); at the "
                      "first level, back to the slice");
    back_->setEnabled(false);
    out_ = new QPushButton("Zoom out");
    out_->setToolTip("Back to the whole slice");
    out_->setEnabled(false);
    for (auto* b : {cancel_, back_, out_}) zrow->addWidget(b);
    zrow->addStretch(1);
    v->addLayout(zrow);
    stretch_ = new QCheckBox("Stretch the colours to the zoom");
    stretch_->setToolTip("Off: the zoom keeps the map's colour range, so a colour means the same value as on the "
                         "map. On: the range is the zoomed region's own (as the colour range setting picks it)");
    v->addWidget(stretch_);
    auto* prow = new QHBoxLayout;
    bar_ = new QProgressBar;
    bar_->setTextVisible(false);
    bar_->setMaximumHeight(10);
    bar_->setVisible(false);
    prow->addWidget(bar_, 1);
    time_ = new QLabel;
    time_->setStyleSheet("color: gray");
    time_->setToolTip("How long the zoom has been running (the last one: how long it took)");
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
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        time_->setText(qs(pf("%.1f s", s)));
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

int ZoomPanel::res() const { return res_->value(); }
bool ZoomPanel::stretch() const { return stretch_->isChecked(); }
std::string ZoomPanel::state_text() const { return ss(state_->text()); }

void ZoomPanel::set_state(const std::string& text) { state_->setText(qs(text)); }

void ZoomPanel::set_view_note(const std::string& text) {
    if (running_ || shown_) return;               // the zoom's own line stays
    if (text.empty() && !state_->text().startsWith("magnified") &&
        !state_->text().contains("magnified from this output's grid"))
        return;                                   // another line (a note) stays
    state_->setText(qs(text));
}

void ZoomPanel::set_buttons(bool view_zoomed, bool view_back) {
    back_->setEnabled(view_back || view_zoomed || shown_ != nullptr);
    out_->setEnabled(view_zoomed || shown_ != nullptr);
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
    auto total = [&] {
        double b = 0;
        for (const auto& [k, s] : memo_) b += s->fields ? fields_bytes(*s->fields) : 0;
        return b;
    };
    while (memo_.size() > 1 && total() > kZoomMemoBytes) memo_.pop_back();
}

void ZoomPanel::dragged(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z_in,
                        std::optional<ZoomColours> colours, int least_res) {
    if (!o) return;
    if (kind() == "view") return;                // (Magnify is the canvas's)
    if (running_) {
        set_state(std::string(point_running_ ? "a point zoom" : "an exact zoom") +
                  " is still running: Cancel it to start another");
        return;
    }
    ex::ZoomRegion z = z_in;
    z.res = std::max(res(), std::min(least_res, res_->maximum()));
    const int depth = shown_ ? shown_->depth + 1 : 1;
    if (kind() == "point") {
        point(o, z, depth, colours);
        return;
    }
    ex::PlanOptions po;
    po.repo = repo_;
    po.ic_roots = ex::ic_search_roots(data_root_ ? data_root_() : std::string());
    if (server_ && server_->running_for(o.get())) po.server_partitions = server_->n_partitions();   // its cache
    if (server_) po.cache_dir = server_->cache_dir_for(*o);   // the Tessellation folder chosen there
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
        if (status) status(plan.note);
        return;
    }
    ex::ZoomRegion gridded = z;
    gridded.a0 = plan.e0, gridded.a1 = plan.e1;
    const std::string key = zoom_memo_key(*o, gridded, true);
    if (auto hit = memo_get(key)) {               // the same exact zoom ran a moment ago: no run, no question
        auto shot = std::make_shared<ZoomShot>(*hit);
        shot->depth = depth, shot->memo = true, shot->seconds.reset();
        if (colours) shot->colours = colours;
        time_->setText("from memory");
        show_shot(shot);
        return;
    }
    if (!heavy_ok(owner_, "Exact zoom",
                  plan.ps ? "An exact zoom runs PS-DTFE over the whole snapshot again; it"
                          : "An exact zoom runs DTFE on the region; it",
                  std::nullopt, confirm_heavy, status)) {
        set_state("exact zoom not started: a DTFE run is going");
        return;
    }
    // a long one asks first, with its estimate (explore_zoom._confirm_exact)
    const auto est = ex::exact_zoom_estimate(plan);
    if (est && est->seconds > ex::kExactConfirmSeconds) {
        const std::string text = ex::exact_confirm_text(*est);
        const bool go = confirm_long ? confirm_long(text)
                                     : QMessageBox::question(owner_, "Exact zoom", qs(text)) == QMessageBox::Yes;
        if (!go) {
            set_state("exact zoom not started");
            return;
        }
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
    set_state(pf("exact zoom: running %s for the region (%lld × %lld cells%s)…",
                 fs::path(plan.cmd[0]).filename().generic_string().c_str(), (long long)cells[0], (long long)cells[1],
                 est ? (", about " + ex::fmt_duration(est->seconds)).c_str() : ""));
    if (changed) changed();
    auto run = run_;
    thread_ = std::thread([this, plan, run, shot, key] {
        std::string why;
        try {
            ex::run_exact(plan, *run, [this](const std::string& s) {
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
    time_->setText("0.0 s");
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
    const std::string key = zoom_memo_key(*o, gridded, false);
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = gridded;
    shot->i0 = plan.i0;
    shot->depth = depth;
    shot->exact = false;
    shot->sub = plan.sub;
    shot->thinned = plan.thinned;
    shot->ps = o->estimator_label() == "PS-DTFE";
    shot->colours = colours;
    if (auto hit = memo_get(key)) {               // the same region was evaluated a moment ago
        auto s = std::make_shared<ZoomShot>(*hit);
        s->depth = depth, s->memo = true, s->seconds.reset();
        if (colours) s->colours = colours;
        time_->setText("from memory");
        show_shot(s);
        return;
    }
    auto go = [this, plan, shot, key] {
        load_waiting_ = false;
        if (running_) return;
        point_running_ = true;
        begin_progress();
        set_state("zoom: evaluating " + ex::commas_text(int64_t(plan.points())) + " points" +
                  (plan.sub > 1 ? " (2 × 2 per pixel)" : "") + "…");
        if (changed) changed();
        point_stop_ = server_->point_zoom(
            plan,
            [this](uint64_t a, uint64_t b) {
                if (!point_running_) return;
                bar_->setRange(0, 1000);
                bar_->setValue(int(1000.0 * double(a) / double(std::max<uint64_t>(1, b))));
                set_state("zoom: evaluated " + ex::commas_text(int64_t(a)) + " of " + ex::commas_text(int64_t(b)) +
                          " points…");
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
        set_state("zoom: loading the tessellation first…");
        if (changed) changed();
        return;
    }
    const std::string why = server_->why_not(*o);
    const std::string text =
        why.empty() ? std::string("Point values need the tessellation: Build tessellation (Zoom tab, Source), once; "
                                  "the region is then evaluated again, point by point, at any resolution (or choose '") +
                          kZoomViewText + "' or '" + kZoomExactText + "')."
                    : "No point values here: " + why;
    set_state(text);
    if (answer) answer(text);
}

void ZoomPanel::progress(const std::string& text) {
    if (!running_) return;
    set_state("exact zoom: " + text);
    static const std::regex part(R"(partition (\d+) of (\d+))");
    std::smatch m;
    if (std::regex_search(text, m, part)) {
        bar_->setRange(0, std::stoi(m[2].str()));
        bar_->setValue(std::stoi(m[1].str()));
    }
}

void ZoomPanel::end_progress() {
    tick_->stop();
    bar_->setVisible(false);
    running_ = false;
    point_running_ = false;
    cancel_->setEnabled(false);
}

void ZoomPanel::finished(std::shared_ptr<ZoomShot> shot, const std::string& key) {
    end_progress();
    join();
    shot->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    time_->setText(qs(duration(*shot->seconds)));
    memo_put(key, shot);
    show_shot(shot);
}

void ZoomPanel::failed(const std::string& why) {
    const std::string what = point_running_ ? "zoom" : "exact zoom";
    end_progress();
    join();
    set_state(why == "cancelled" ? what + " cancelled" : "⚠ " + why);
    if (status) status(why == "cancelled" ? what + " cancelled" : why);
    if (changed) changed();
}

bool ZoomPanel::carry(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, bool exact_first) {
    if (!o || running_) return false;
    for (const bool exact : {exact_first, !exact_first}) {
        ex::ZoomRegion g = z;
        try {
            if (exact) {
                ex::PlanOptions po;
                po.repo = repo_;
                po.ic_roots = ex::ic_search_roots(data_root_ ? data_root_() : std::string());
                if (server_ && server_->running_for(o.get())) po.server_partitions = server_->n_partitions();
                if (server_) po.cache_dir = server_->cache_dir_for(*o);   // the Tessellation folder chosen there
                po.make_dir = false;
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
        if (auto hit = memo_get(zoom_memo_key(*o, g, exact))) {
            auto s = std::make_shared<ZoomShot>(*hit);
            s->depth = 1, s->memo = true, s->seconds.reset();
            time_->setText("from memory");
            show_shot(s);
            return true;
        }
    }
    if (server_ && server_->running_for(o.get())) {
        point(o, z, 1, std::nullopt);
        return true;
    }
    return false;
}

void ZoomPanel::show_shot(std::shared_ptr<ZoomShot> shot) {
    if (shown_ && shot->depth > shown_->depth) history_.push_back(shown_);
    shown_ = std::move(shot);
    std::string took = shown_->memo ? "; from memory"
                       : shown_->seconds ? pf("; %.1f s", *shown_->seconds)
                                         : std::string();
    const int64_t k = shown_->fields && shown_->fields->dim == 3
                          ? shown_->fields->shape[size_t(shown_->region.axis)] : 1;
    const std::string thick = k > 1 ? pf("%lld slice cells thick", (long long)k) : std::string("one slice cell thick");
    const std::string how = shown_->exact ? "cells (exact cell averages, " + thick + ")"
                                          : std::string("pixels (point values, ") +
                                                (shown_->sub > 1 ? "2 × 2 points each, " : "one point each, ") + thick +
                                                ", velocity mass-weighted)";
    set_state(pf("%s level %d: %lld × %lld ", shown_->exact ? "exact zoom" : "zoom", shown_->depth,
                 (long long)shown_->n0(), (long long)shown_->n1()) +
              how + " on " + shown_->where() + took + "; drag again to go deeper" +
              (shown_->thinned.empty() ? std::string() : " · " + shown_->thinned));
    out_->setEnabled(true);
    back_->setEnabled(true);
    if (changed) changed();
}

void ZoomPanel::load_ended(const std::string& why) {
    if (!load_waiting_) return;
    load_waiting_ = false;
    set_state("zoom: no point values: " + why);
    if (changed) changed();
}

void ZoomPanel::cancel() {
    if (running_ && point_running_ && point_stop_) {
        *point_stop_ = true;
        set_state("zoom: cancelling…");
        return;
    }
    if (!running_ || !run_) return;
    run_->cancel = true;
    run_->kill();
    set_state("exact zoom: cancelling…");
}

bool ZoomPanel::back() {
    if (!shown_) return false;
    if (history_.empty()) return false;
    shown_ = history_.back();
    history_.pop_back();
    shown_->memo = true;
    set_state(pf("%s level %d on ", shown_->exact ? "exact zoom" : "zoom", shown_->depth) + shown_->where() +
              "; from memory");
    if (changed) changed();
    return true;
}

void ZoomPanel::clear(const std::string& why) {
    const bool had = shown_ != nullptr;
    shown_.reset();
    history_.clear();
    if (!running_) set_state(why);
    if (had && changed) changed();
}

}  // namespace lamina::app
