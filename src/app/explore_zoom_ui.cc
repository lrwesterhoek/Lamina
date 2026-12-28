#include "explore_zoom_ui.h"

#include <QButtonGroup>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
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
#include <map>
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
#include "view_line.h"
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

// The cells per side: any number, its arrows halve and double
class SideBox : public QSpinBox {
public:
    void stepBy(int steps) override {
        int v = value(), p = minimum();
        for (; steps > 0; steps--) {
            while (p <= v) p *= 2;
            v = p;
        }
        for (; steps < 0; steps++) {
            for (p = maximum(); p >= v && p > minimum();) p /= 2;
            v = p;
        }
        setValue(v);
    }
};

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

std::array<double, 4> zoom_window(const ex::OutputSet& o, const std::array<int, 2>& rest, const std::array<double, 2>& a0,
                                  const std::array<double, 2>& a1) {
    const auto lo = o.lo(), len = o.length();
    double l[2], n[2];
    for (size_t j = 0; j < 2; j++) {
        l[j] = o.box ? lo[size_t(rest[j])] : 0.0;
        n[j] = o.box ? len[size_t(rest[j])] : double(o.n);
    }
    auto cl = [](double v) { return std::clamp(v, 0.0, 1.0); };
    return {cl((a0[0] - l[0]) / n[0]), cl(1.0 - (a1[1] - l[1]) / n[1]), cl((a0[1] - l[0]) / n[0]), cl(1.0 - (a1[0] - l[1]) / n[1])};
}

std::array<double, 4> ZoomShot::window() const { return zoom_window(*out, region.rest, region.a0, region.a1); }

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

ExactAsk ask_exact(const ex::OutputSet& o, const ex::ZoomRegion& z, const std::function<ex::PlanOptions()>& options,
                   const std::set<std::string>& known, const std::function<bool()>& question, bool window) {
    ExactAsk a;
    std::optional<RememberedOnly> remembered;
    if (!window) remembered.emplace();
    try {
        a.options = options();
        a.options.make_dir = false;               // (the plan alone: its region is the memory's key)
        a.plan = ex::exact_zoom_plan(o, z, a.options);
        if (!a.plan.cmd.empty()) {
            ex::ZoomRegion gridded = z;
            gridded.a0 = a.plan.e0, gridded.a1 = a.plan.e1;
            a.key = zoom_memo_key(o, gridded, true, {a.options.snapshot, a.options.ics});
            if (!known.count(a.key)) a.estimate = ex::exact_zoom_estimate(a.plan);
        }
    } catch (const std::exception& e) {
        a.plan = {};
        a.plan.note = e.what();
    }
    a.missed = remembered && remembered->missed();
    if (a.missed || a.plan.cmd.empty() || known.count(a.key) || !question()) return a;
    (void)machine::dtfe_processes();              // (start_ok asks again: remembered for a moment)
    a.memory_gb = ex::exact_zoom_memory_gb(a.plan);
    return a;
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
    res_ = new SideBox;
    res_->setRange(64, 4096);
    res_->setValue(kZoomResDefault);
    res_->setSuffix(" per side");
    res_->setToolTip("Along the longer side");
    res_->setKeyboardTracking(false);
    zrow->addWidget(res_);
    evaluate_ = new QPushButton("Evaluate");
    zrow->addWidget(evaluate_);
    v->addLayout(zrow);
    nested_rows_ = new QWidget;
    nested_rows_->hide();
    v->addWidget(nested_rows_);
    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setStyleSheet("color: gray");
    state_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    v->addWidget(state_);
    state_->hide();
    tick_ = new QTimer(this);
    tick_->setInterval(200);
    connect(tick_, &QTimer::timeout, this, [this] {
        if (run_changed) run_changed();
    });
    connect(evaluate_, &QPushButton::clicked, this, [this] {
        res_->interpretText();                    // (typed, not yet entered)
        if (on_evaluate) on_evaluate();
    });
    connect(res_, qOverload<int>(&QSpinBox::valueChanged), this, [this] { chosen(); });
    connect(view_, &QRadioButton::toggled, this, [this] { sync_rows(); });
    connect(point_, &QRadioButton::toggled, this, [this] { need_tessellation(); });
    for (auto* b : {view_, point_, exact_})
        connect(b, &QRadioButton::toggled, this, [this](bool on) {
            if (!on) return;
            if (!running_ && line_ == Line::own) set_state("");         // (what the last kind's zoom said)
            chosen();
        });
    sync_rows();
}

void ZoomPanel::chosen() {
    if (on_choice) on_choice();
}

void ZoomPanel::add_nested(QLayout* rows, QLabel* line) {
    rows->setContentsMargins(0, 0, 0, 0);
    nested_rows_->setLayout(rows);
    nested_line_ = line;
    line->hide();
    auto* v = qobject_cast<QVBoxLayout*>(nested_rows_->parentWidget()->layout());
    v->insertWidget(v->indexOf(state_) + 1, line);
}

void ZoomPanel::set_nested(bool on) {
    nested_ = on;
    nested_rows_->setVisible(on);
    state_->setVisible(!on && !state_->text().isEmpty());
    if (nested_line_) nested_line_->setVisible(on && !nested_line_->text().isEmpty());
}

ZoomPanel::~ZoomPanel() {
    plan_no_++;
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
    return {{"kind", kind()}, {"res", res()}};
}

void ZoomPanel::restore_state(const boost::json::object& d) {
    const auto *k = d.if_contains("kind"), *r = d.if_contains("res");
    if (r && r->is_int64()) res_->setValue(int(r->as_int64()));
    if (k && k->is_string()) set_kind(std::string(k->as_string()));
}

void ZoomPanel::sync_rows() {
    const bool on = kind() != "view";
    res_->setVisible(on);
    evaluate_->setVisible(on);
}

void ZoomPanel::need_tessellation() {
    if (kind() == "point" && server_) server_->need();
    head_for();
}

void ZoomPanel::head_for() {
    if (kind() == "point" && server_ && point_->isVisible()) server_->load_ahead(300);
}

int ZoomPanel::res() const { return res_->value(); }
std::string ZoomPanel::state_text() const { return ss(state_->text()); }

void ZoomPanel::set_state(const std::string& text, Line line) {
    state_->setText(qs(text));
    state_->setVisible(!nested_ && !text.empty());
    line_ = line;
}

void ZoomPanel::drop_kept_line() {
    if (line_ == Line::kept) set_state("");
}

void ZoomPanel::set_evaluate(const std::string& why) {
    no_evaluate_ = why;
    set_use(evaluate_, true, running_ ? "A zoom is running" : !away_.empty() ? away_ : why);
}

void ZoomPanel::set_away(const std::string& why) {
    away_ = why;
    for (QWidget* w : {static_cast<QWidget*>(view_), static_cast<QWidget*>(point_), static_cast<QWidget*>(exact_),
                       static_cast<QWidget*>(res_)})
        set_use(w, true, why);
    set_evaluate(no_evaluate_);
}

QWidget* ZoomPanel::widget(const std::string& name) const {
    if (name == "kind_view") return view_;
    if (name == "kind_point") return point_;
    if (name == "kind_exact") return exact_;
    if (name == "res") return res_;
    if (name == "run") return evaluate_;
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
    for (const auto& s : steps_)
        for (const auto& x : {s.shot, s.base})
            if (x) f.insert(x->fields.get());
    for (const auto& [k, s] : memo_) f.insert(s->fields.get());
    double b = 0;
    for (const auto* p : f) b += p ? fields_bytes(*p) : 0;
    return b;
}

bool ZoomPanel::holds(const ex::ZoomFields* f) const {
    const auto is = [f](const std::shared_ptr<ZoomShot>& s) { return s && s->fields.get() == f; };
    return is(shown_) || std::any_of(steps_.begin(), steps_.end(), [&](const auto& s) { return is(s.shot) || is(s.base); }) ||
           std::any_of(memo_.begin(), memo_.end(), [&](const auto& m) { return is(m.second); });
}

double ZoomPanel::let_go(double bytes, size_t levels) {
    const double had = held_bytes();
    size_t kept = 0;                              // the steps with values, but the one shown
    for (const auto& s : steps_) kept += s.shot && s.shot != shown_;
    for (; kept > levels; kept--) drop_farthest();
    auto needed = [&](const ZoomShot& s) {
        const auto same = [&s](const std::shared_ptr<ZoomShot>& x) { return x && x->fields == s.fields; };
        return same(shown_) || std::any_of(steps_.begin(), steps_.end(), [&](const auto& x) { return same(x.shot); });
    };
    for (auto it = memo_.end(); it != memo_.begin() && had - held_bytes() < bytes;) {
        --it;
        if (!needed(*it->second)) it = memo_.erase(it);
    }
    return had - held_bytes();
}

void ZoomPanel::drop_farthest() {
    int far = -1, best = 0;
    for (int k = 0; k < int(steps_.size()); k++) {
        if (!steps_[size_t(k)].shot || steps_[size_t(k)].shot == shown_) continue;
        const int d = 2 * std::abs(k + 1 - at_) + (k + 1 > at_ ? 1 : 0);        // (of two as far: the one left behind)
        if (d > best) best = d, far = k;
    }
    if (far < 0) return;
    const auto gone = std::exchange(steps_[size_t(far)].shot, nullptr);
    for (auto& s : steps_)
        if (s.base == gone) s.base.reset();
    for (auto it = memo_.begin(); it != memo_.end();) it = it->second->fields == gone->fields ? memo_.erase(it) : std::next(it);
    if (changed_steps) changed_steps();
}

// The zooms held here and by the nested zoom down to zoom_keep_bytes(): first the nested squares not shown, then the
// oldest zooms that no step has, then those of the steps farthest from the one shown, which stays.
void ZoomPanel::trim() {
    const auto over = [this] { return held_bytes() + (nested_held ? nested_held() : 0) - zoom_keep_bytes(); };
    if (over() > 0 && nested_let_go) nested_let_go(over());
    while (over() > 0) {
        let_go(over());
        if (over() <= 0 || std::none_of(steps_.begin(), steps_.end(), [this](const auto& s) { return s.shot && s.shot != shown_; })) return;
        drop_farthest();
    }
}

void ZoomPanel::dragged(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z_in,
                        std::optional<ZoomColours> colours, int least_res, int step) {
    if (!o) return;
    res_->interpretText();
    if (kind() == "view") return;                // (Magnify is the canvas's)
    if (planning_) stop_planning();              // (nothing runs yet: it gives way)
    if (running_ && point_running_) {            // (the point values on their way give way)
        dropped_ = true;
        if (point_stop_) *point_stop_ = true;
        next_ = [this, o, z_in, colours, least_res, step] { dragged(o, z_in, colours, least_res, step); };
        return;
    }
    if (running_) {
        set_state("A zoom is running: cancel it first");
        return;
    }
    from_ = this->step() ? this->step()->id : 0;
    asked_++;                                     // (one that waits for the tessellation gives way)
    if (std::exchange(load_waiting_, false) && run_changed) run_changed();
    ex::ZoomRegion z = z_in;
    z.res = std::max(res(), std::min(least_res, res_->maximum()));
    if (kind() == "point") {
        point(o, z, step, colours);
        return;
    }
    exact(o, z, step, colours);
}

// The plan of an exact zoom, off the window's thread (planned() then)
void ZoomPanel::exact(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, int step, std::optional<ZoomColours> colours) {
    run_.reset();
    planning_ = true;
    begin_progress();
    say_run("Preparing…");
    // (the thread before: ended, or a plan that nobody wants now, waited for there)
    thread_ = std::thread([this, n = ++plan_no_, o, z, step, colours, options = server_->plan_finder(o), known = kept_keys(),
                           before = std::make_shared<std::thread>(std::move(thread_))] {
        if (before->joinable()) before->join();
        if (n != plan_no_) return;
        const auto a = std::make_shared<ExactAsk>(ask_exact(*o, z, options, known, [this, n] { return n == plan_no_; }, false));
        QMetaObject::invokeMethod(this, [this, n, a, o, z, step, colours] {
            if (planning_ && n == plan_no_) planned(std::move(*a), o, z, step, colours);
        }, Qt::QueuedConnection);
    });
}

std::set<std::string> ZoomPanel::kept_keys() const {
    std::set<std::string> keys;
    for (const auto& m : memo_) keys.insert(m.first);
    return keys;
}

void ZoomPanel::stop_planning() {
    plan_no_++;
    planning_ = running_ = cancelling_ = false;
    tick_->stop();
    set_evaluate(no_evaluate_);
    if (run_changed) run_changed();
}

void ZoomPanel::planned(ExactAsk a, std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, int step,
                        std::optional<ZoomColours> colours) {
    stop_planning();
    join();
    if (a.missed) a = ask_exact(*o, z, server_->plan_finder(o), kept_keys(), [] { return true; }, true);
    const ex::ExactPlan& plan = a.plan;
    const auto not_run = [this](const std::string& why) {
        set_state(why);
        if (changed) changed();              // (what waited for it goes on)
    };
    if (plan.cmd.empty()) {
        if (plan.note == server_->why_not(*o)) server_->open_group();
        if (status) status(plan.note);
        not_run("⚠ " + plan.note);
        return;
    }
    ex::ZoomRegion gridded = z;
    gridded.a0 = plan.e0, gridded.a1 = plan.e1;
    const std::string key = a.key;
    if (auto hit = memo_get(key)) {               // the same exact zoom ran a moment ago: no run, no question
        auto shot = std::make_shared<ZoomShot>(*hit);
        shot->out = o, shot->memo = true, shot->seconds.reset();
        if (colours) shot->colours = colours;
        show_shot(shot, step);
        return;
    }
    const auto& est = a.estimate;
    const ex::Takes takes = est ? ex::exact_zoom_takes(*est) : ex::Takes();
    asking_ = true;                               // (events go on under the question)
    const bool go = start_ok(owner_, kZoomExactText, takes, takes.is_long(), [&] { return a.memory_gb; });
    asking_ = false;
    if (!go) {
        not_run("Not started");
        return;
    }
    // (its folder made with the run; where the window's thread had to look, it plans that too)
    ex::PlanOptions po = a.options;
    po.make_dir = true;
    std::optional<ex::ExactPlan> whole;
    if (a.missed) {
        try {
            whole = ex::exact_zoom_plan(*o, z, po);
        } catch (const std::exception& e) {
            not_run(std::string("⚠ ") + e.what());
            return;
        }
    }
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = gridded;
    shot->i0 = plan.i0;
    shot->exact = true;
    shot->ps = plan.ps;
    shot->mass_weighted_map = plan.mass_weighted_map;
    shot->colours = colours;
    join();
    run_ = std::make_shared<ex::ExactRun>();
    point_running_ = false;
    begin_progress();
    if (est && est->time) run_about_ = est->time->seconds;
    const auto cells = ex::zoom_cells(z);
    set_state("");
    say_run(pf("%lld × %lld cells", (long long)cells[0], (long long)cells[1]));
    if (changed) changed();
    auto run = run_;
    thread_ = std::thread([this, whole, z, po, run, shot, key, step] {
        std::string why;
        ex::ExactPlan plan;
        try {
            if (whole) {
                plan = *whole;
            } else {
                const RememberedOnly known;
                plan = ex::exact_zoom_plan(*shot->out, z, po);
            }
            if (plan.cmd.empty()) throw std::runtime_error(plan.note);
            ex::run_exact(plan, *run, [this](const ex::ExactStep& s) {
                QMetaObject::invokeMethod(this, [this, s] { progress(s); }, Qt::QueuedConnection);
            });
            auto f = std::make_shared<ex::ZoomFields>(ex::load_exact_fields(plan.root, plan.grid, shot->out->redshift));
            shot->fields = f;
        } catch (const std::exception& e) {
            why = e.what();
        }
        std::error_code ec;
        if (!plan.out_dir.empty()) fs::remove_all(plan.out_dir, ec);
        if (why.empty())
            QMetaObject::invokeMethod(this, [this, shot, key, step] { finished(shot, key, step); }, Qt::QueuedConnection);
        else
            QMetaObject::invokeMethod(this, [this, why] { failed(why); }, Qt::QueuedConnection);
    });
}

void ZoomPanel::begin_progress() {
    running_ = true;
    cancelling_ = false;
    run_done_ = run_total_ = 0;
    run_about_.reset();
    t0_ = std::chrono::steady_clock::now();
    tick_->start();
    set_evaluate(no_evaluate_);
}

void ZoomPanel::say_run(const std::string& text) {
    run_text_ = text;
    if (run_changed) run_changed();
}

std::optional<ViewLine::Run> ZoomPanel::run() const {
    if (!running_ && !load_waiting_) return std::nullopt;
    std::string text = cancelling_ ? "Cancelling…" : run_text_;
    const double left = run_about_ ? *run_about_ - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count() : 0;
    if (running_ && !cancelling_ && left > 0 && text.find(" left") == std::string::npos) text += ", about " + times::duration(left) + " left";
    return ViewLine::Run{text, run_done_, run_total_, !cancelling_};
}

void ZoomPanel::drop_point_memo() {
    for (auto it = memo_.begin(); it != memo_.end();)
        it = it->second->exact ? std::next(it) : memo_.erase(it);
}

// explore_zoom._dragged's point branch and _point_zoom: the region from the loaded tessellation (loaded first when it
// can be without asking), from memory when it was evaluated a moment ago
void ZoomPanel::point(std::shared_ptr<const ex::OutputSet> o, const ex::ZoomRegion& z, int step,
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
    shot->exact = false;
    shot->sub = plan.sub;
    shot->thinned = plan.thinned;
    shot->ps = o->is_ps();
    shot->other_cells = !ex::lattice_elements(*o).empty();
    shot->colours = colours;
    if (auto hit = memo_get(key)) {               // the same region was evaluated a moment ago
        auto s = std::make_shared<ZoomShot>(*hit);
        s->out = o, s->memo = true, s->seconds.reset();
        if (colours) s->colours = colours;
        show_shot(s, step);
        return;
    }
    auto go = [this, plan, shot, key, step, asked = asked_] {
        if (asked != asked_) return;
        load_waiting_ = false;
        if (running_) return;
        point_running_ = true;
        begin_progress();
        set_state("");
        say_run("0 of " + ex::commas_text(int64_t(plan.points())) + " points");
        if (changed) changed();
        point_stop_ = server_->point_zoom(
            plan,
            [this](uint64_t a, uint64_t b) {
                if (!point_running_) return;
                run_total_ = 1000;
                run_done_ = int(1000.0 * double(a) / double(std::max<uint64_t>(1, b)));
                say_run(ex::commas_text(int64_t(a)) + " of " + ex::commas_text(int64_t(b)) + " points");
            },
            [this, shot, key, step](std::shared_ptr<ex::ZoomFields> f) {
                shot->fields = std::move(f);
                finished(shot, key, step);
            },
            [this](const std::string& why) {   // (its own failure: the map's zoom ends, its line says why)
                if (point_running_) failed(why);
            },
            [this, shot, plan](std::shared_ptr<ex::ZoomFields> f) {
                if (!point_running_ || !first_look) return;
                auto look = std::make_shared<ZoomShot>(*shot);
                look->fields = std::move(f);
                look->look_at = {plan.n0, plan.n1};
                first_look(look);
            });
    };
    if (server_->running_for(o.get())) {
        go();
        return;
    }
    const auto missing = [this, o, z, step, colours] {      // (the line under the map says what, until it is there)
        server_->open_group();
        set_state("");
        if (wanting)
            wanting([this, o, z, step, colours] {
                if (kind() == "point" && !running_) point(o, z, step, colours);
            });
    };
    const auto not_loaded = [this, missing, asked = asked_] {
        if (asked != asked_ || !std::exchange(load_waiting_, false)) return;
        if (run_changed) run_changed();
        missing();
        if (changed) changed();
    };
    if (server_->load_then(o, go, not_loaded)) {
        load_waiting_ = true;
        cancelling_ = false;
        run_done_ = run_total_ = 0;
        set_state("");
        say_run("Loading the tessellation…");
        if (changed) changed();
        return;
    }
    missing();
}

void ZoomPanel::progress(const ex::ExactStep& s) {
    if (!running_) return;
    if (s.total) run_total_ = s.total, run_done_ = s.done;
    say_run(s.text);
}

void ZoomPanel::end_progress() {
    if (!point_running_ && server_) server_->refresh();      // (an exact zoom keeps the tessellation it has made)
    tick_->stop();
    running_ = cancelling_ = false;
    point_running_ = carried_ = false;
    set_evaluate(no_evaluate_);
    if (run_changed) run_changed();
}

void ZoomPanel::drop_carried() {
    if (!carrying() || !point_stop_) return;
    dropped_ = true;
    *point_stop_ = true;
}

void ZoomPanel::finished(std::shared_ptr<ZoomShot> shot, const std::string& key, int step) {
    const bool cancelled = shot->exact ? run_ && run_->cancel : point_stop_ && *point_stop_;    // (on its last step)
    end_progress();
    join();
    shot->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    if (read_ && read_->root == shot->out->root && zoom_memo_key(*read_, shot->region, shot->exact, server_->chosen(*read_)) == key)
        shot->out = read_;                        // (the list was read again meanwhile)
    memo_put(key, shot);
    if (std::exchange(dropped_, false)) ended_quietly();
    else if (cancelled) failed(ex::kCancelled);
    else show_shot(shot, step);
}

void ZoomPanel::ended_quietly() {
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
    if (!o || running_ || asking_) return false;
    for (const bool exact : {exact_first, !exact_first}) {
        if (std::none_of(memo_.begin(), memo_.end(),
                         [&](const auto& m) { return m.second->exact == exact && m.second->out->root == o->root; }))
            continue;                             // (nothing kept that it could be: no plan, which looks at files)
        ex::ZoomRegion g = z;
        ex::PlanOptions po = server_->plan_options(o);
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
            s->out = o, s->memo = true, s->seconds.reset();
            stand_at(zoom_window(*o, z.rest, z.a0, z.a1));
            show_shot(s, step()->id);
            return true;
        }
    }
    if (points && server_ && server_->running_for(o.get())) {
        stand_at(zoom_window(*o, z.rest, z.a0, z.a1));
        point(o, z, step()->id, colours);
        carried_ = running_;
        return true;
    }
    return false;
}

void ZoomPanel::add_step(const std::array<double, 4>& at, std::shared_ptr<ZoomShot> base) {
    steps_.resize(size_t(at_));
    ZoomStep s;
    s.id = ++ids_, s.at = at, s.base = std::move(base);
    steps_.push_back(std::move(s));
    at_ = int(steps_.size());
}

int ZoomPanel::place(int id) const {
    for (size_t k = 0; k < steps_.size(); k++)
        if (steps_[k].id == id) return int(k) + 1;
    return 0;
}

void ZoomPanel::drop_step() {
    if (at_ > 0) steps_.erase(steps_.begin() + --at_);
}

void ZoomPanel::stand_at(const std::array<double, 4>& at) {
    const auto same = [&at](const ZoomStep& s) {
        for (size_t j = 0; j < 4; j++)
            if (std::fabs(s.at[j] - at[j]) > 1e-9) return false;
        return true;
    };
    if (const ZoomStep* s = step(); s && same(*s)) return;
    for (size_t k = 0; k < steps_.size(); k++)
        if (same(steps_[k])) {
            at_ = int(k) + 1;
            return;
        }
    add_step(at, nullptr);
}

void ZoomPanel::renew(const std::shared_ptr<const ex::OutputSet>& o) {
    read_ = o;
    std::map<const ZoomShot*, std::shared_ptr<ZoomShot>> as;
    const auto one = [&](std::shared_ptr<ZoomShot>& s) {
        if (!s || s->out == o || s->out->root != o->root) return;
        const auto it = as.try_emplace(s.get()).first;
        if (!it->second)
            if (const auto kept = find(*o, s->region, s->exact); kept && kept->fields == s->fields) {
                it->second = std::make_shared<ZoomShot>(*s);
                it->second->out = o;
            }
        s = it->second;
    };
    const bool had = shown_ != nullptr;
    one(shown_);
    if (had && !shown_ && !running_) set_state("The output has changed: evaluate the zoom again");
    for (auto& s : steps_) one(s.shot), one(s.base);
}

void ZoomPanel::forget_values() {
    for (auto& s : steps_) s.shot.reset(), s.base.reset();
    if (changed_steps) changed_steps();
}

std::shared_ptr<const ZoomShot> ZoomPanel::find(const ex::OutputSet& o, const ex::ZoomRegion& z, bool exact) const {
    std::shared_ptr<const ZoomShot> found;
    for (const auto& [key, s] : memo_) {
        const auto& r = s->region;
        const double near = 1e-6 * (z.a0[1] - z.a0[0]);
        const auto same = [near](const std::array<double, 2>& a, const std::array<double, 2>& b) {
            return std::fabs(a[0] - b[0]) < near && std::fabs(a[1] - b[1]) < near;
        };
        if (!s->out || s->out->root != o.root || r.axis != z.axis || r.index != z.index || r.thickness != z.thickness ||
            !same(r.a0, z.a0) || !same(r.a1, z.a1))
            continue;
        ex::ZoomRegion as = r;
        if (key != zoom_memo_key(o, as, s->exact, server_ ? server_->chosen(o) : std::pair<std::string, std::string>())) continue;
        if (s->exact == exact && r.res == z.res) return s;
        if (!found || (found->exact != exact && s->exact == exact)) found = s;
    }
    return found;
}

void ZoomPanel::show(std::shared_ptr<ZoomShot> shot, const std::string& text) {
    if (shot == shown_) return;
    shown_ = std::move(shot);
    if (!running_) set_state(text);
    if (changed) changed();
}

void ZoomPanel::show_shot(std::shared_ptr<ZoomShot> shot, int id) {
    if (fits && !fits(*shot)) return set_state("Zoom left: the output or slice changed");      // (in memory alone)
    before_ = step() ? step()->id : 0;
    if (const int k = place(id)) {
        at_ = k;
    } else {                                      // a rectangle dragged: after the step it was dragged on
        at_ = std::max(at_, place(from_));
        add_step(shot->window(), nullptr);
    }
    ZoomStep* s = step();
    for (auto& x : steps_)
        if (s->shot && x.base == s->shot) x.base = shot;
    s->at = shot->window();
    s->shot = shot;
    s->base.reset();
    shown_ = std::move(shot);
    trim();
    say_shown();
    if (changed) changed();
}

// the size and the region stand in the map's title and at its step
void ZoomPanel::say_shown() {
    std::string t = shown_->memo || !shown_->seconds ? "" : "Evaluated in " + duration(*shown_->seconds);
    if (!shown_->thinned.empty()) t += (t.empty() ? "" : " · ") + shown_->thinned;
    set_state(t);
}

void ZoomPanel::load_ended() {
    if (!load_waiting_) return;
    load_waiting_ = cancelling_ = false;
    set_state("Tessellation not loaded");
    if (run_changed) run_changed();
    if (changed) changed();
}

void ZoomPanel::cancel() {
    if (!running_ && load_waiting_ && server_) server_->cancel_load();   // (its end comes back to load_ended)
    if (planning_) {
        stop_planning();
        QMetaObject::invokeMethod(this, [this, n = plan_no_.load()] {     // (said when what cancelled it is done, as a run's end is)
            if (n != plan_no_ || running_) return;
            set_state("Cancelled");
            if (status) status("Zoom cancelled");
            if (changed) changed();
        }, Qt::QueuedConnection);
        return;
    }
    if (!running_) return;
    if (point_running_) {
        if (!point_stop_) return;
        next_ = nullptr, dropped_ = false;        // (nor the one dragged over it)
        *point_stop_ = true;
    } else {
        if (!run_) return;
        run_->cancel = true;
        run_->kill();
    }
    cancelling_ = true;
    if (run_changed) run_changed();
}

}  // namespace lamina::app
