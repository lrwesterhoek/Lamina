// Explore's presets that draw over the map, the caustic skeleton and the tides (explore_presets_ui.h), and the Overlays rows
// that draw them (explore_marks_ui.h).
#include "explore_marks_ui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QLabel>
#include <QTimer>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/base/json_get.h"
#include "../analysis/base/util.h"
#include "../gb_units.h"
#include "explore_presets_ui.h"
#include "explore_rows.h"
#include "explore_tab.h"
#include "overlay_search.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;
namespace mk = lamina::explore::marks;
namespace vol = lamina::explore::vol;

namespace {
// on the greys of the density: the walls, the two kinds of filament (the 3D presets' colours, darker)
const QColor kWall(224, 60, 50), kSwallowtail(47, 125, 225), kUmbilic(31, 174, 91);
// one ink for the tides, deeper from a quarter, a half and the whole of a strong one on (mk::Tides::strong)
const std::array<QColor, 4> kTide{QColor(240, 157, 84), QColor(235, 112, 37), QColor(214, 74, 9), QColor(171, 40, 2)};
size_t tide_ink(double part) { return part < 0.25 ? 0 : part < 0.5 ? 1 : part < 1 ? 2 : 3; }
constexpr double kBarsAcross = 36;         // the bars' places over the larger side of what is shown
constexpr double kLongest = 1.25;          // of the distance between two of them: the bar of a strong tide (mk::Tides::strong)
constexpr double kMost = 1.5;              // ... and of any
constexpr double kVoidSize = 3.5;          // the preset's smallest void, in smoothing lengths of the tides
constexpr double kVoidsCut = 6;            // ... smaller where a slice would cut fewer of them than this
constexpr int kPauseMs = 400;              // a smoothing stepped through: made once it stands still

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double tenth_up(double x) { return std::ceil(10 * x - 1e-6) / 10; }
// 1, 2 or 5 times a power of ten, at most x
double round_down(double x) {
    const double p = std::pow(10.0, std::floor(std::log10(x)));
    return (x >= 5 * p ? 5 : x >= 2 * p ? 2 : 1) * p;
}
// the smallest sphere shown with tides smoothed so much: large enough to stand in such a field; where voids are smaller
// (early on, a small box) so large that a slice cuts kVoidsCut of them -- one of radius R lies across 2 R / L of the slices
double least_void(double smoothing, const ex::VoidCatalogue* c) {
    const double large = std::round(kVoidSize * smoothing);
    std::vector<double> r;
    if (c)
        for (int64_t k : ex::void_rows(*c, "largest", 0, 0)) r.push_back(c->r_largest[size_t(k)]);
    std::sort(r.begin(), r.end(), std::greater<>());
    double cut = 0, least = large;
    for (double x : r) {
        if (cut >= kVoidsCut) break;
        cut += 2 * x / c->box, least = std::floor(2 * x) / 2;
    }
    return std::min(large, least);
}
}  // namespace

struct MarksPanel::Job {
    std::string key;
    double t0 = now_s();
    vol::Progress progress;
    std::function<std::shared_ptr<const void>(vol::Progress*)> make;
    std::shared_ptr<const void> made;
    std::string error;
    // the memory it takes, and whether it is on disk or in memory already; 'ask': not started, the person is asked first
    double need = 0;
    std::function<bool()> kept;
    bool agreed = false, ask = false;
    MemoryNow memory;
};

struct MarksPanel::Row {
    std::string name;
    QCheckBox* tick = nullptr;
    QDoubleSpinBox* box = nullptr;
    QLabel* note = nullptr;
    QTimer* pause = nullptr;
    double typed = 0;                      // the smoothing chosen (Mpc; 0: the output's own)
    std::string key, error;                // of what is there, or why it is not
    std::shared_ptr<const void> what;
    bool asking = false;
    std::shared_ptr<Job> job, next;        // being made, and what follows it
    std::thread thread;
    // the layer drawn last, for what
    std::string layer_of;
    std::optional<mk::Plane> plane;
    std::array<double, 4> view{};
    MarkLayer layer;

    void stop() {
        next.reset();
        if (job) job->progress.cancel = true;
    }
    void forget() { key.clear(), error.clear(), what.reset(), layer_of.clear(), plane.reset(), layer = {}; }
};

std::unique_ptr<MarksPanel::Row> MarksPanel::row(QFormLayout* form, const char* name, const char* tip) {
    auto r = std::make_unique<Row>();
    Row* p = r.get();
    r->name = name;
    r->tick = new QCheckBox(name);
    r->tick->setToolTip(tip);
    auto* line = new WrapRow;
    line->addWidget(new QLabel("Smoothing"));
    line->join();
    r->box = new QDoubleSpinBox;
    r->box->setDecimals(1);
    r->box->setSingleStep(0.5);
    r->box->setRange(0.1, 100);
    r->box->setSuffix(" Mpc");
    r->box->setKeyboardTracking(false);
    line->addWidget(r->box);
    form->addRow(r->tick, line);
    r->note = new QLabel;
    r->note->setWordWrap(true);
    r->note->setStyleSheet("color: gray");
    form->addRow("", r->note);
    form->setRowVisible(r->note, false);
    r->pause = new QTimer(this);
    r->pause->setSingleShot(true);
    r->pause->setInterval(kPauseMs);
    connect(r->pause, &QTimer::timeout, this, [this] {
        if (changed) changed();
    });
    connect(r->tick, &QCheckBox::toggled, this, [this, p](bool on) {
        if (!on) p->stop(), say(*p, "");
        else if (!p->error.empty()) p->forget();       // (failed or refused before: tried again)
        sync();
        if (changed) changed();
    });
    connect(r->box, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [p](double mpc) {
        p->typed = mpc;
        p->pause->start();
    });
    return r;
}

MarksPanel::MarksPanel(QFormLayout* form, QWidget* owner) : QObject(owner), owner_(owner), form_(form) {
    skeleton_ = row(form, "Caustic skeleton", "Its walls and filaments where the slice cuts them");
    tides_ = row(form, "Tides", "Along the strongest compression; a short dark bar points out of the slice");
    tick_ = new QTimer(this);
    tick_->setInterval(300);
    connect(tick_, &QTimer::timeout, this, [this] { progress(); });
    sync();
}

MarksPanel::~MarksPanel() {
    for (Row* r : {skeleton_.get(), tides_.get()}) {
        r->stop();
        if (r->thread.joinable()) r->thread.join();
    }
}

QWidget* MarksPanel::widget(const std::string& name) const {
    for (const auto& [k, r] : {std::pair{std::string("skeleton"), skeleton_.get()}, {"tides", tides_.get()}}) {
        if (name == k) return r->tick;
        if (name == k + "_smooth") return r->box;
        if (name == k + "_note") return r->note;
    }
    return nullptr;
}

// ------------------------------------------------------------------------------------------------- what can be had
std::optional<ex::skel::Inputs> MarksPanel::skeleton_inputs(std::string* why) const {
    if (!out_) {
        if (why) *why = "needs an output";
        return std::nullopt;
    }
    const lamina::LastAnswers last;
    const auto [file, roots] = ics ? ics(*out_) : std::pair<std::string, std::vector<std::string>>{};
    return ex::skel::inputs(*out_, file, roots, why);
}

std::string MarksPanel::skeleton_why() const {
    std::string why;
    return skeleton_inputs(&why) ? "" : why;
}

double MarksPanel::tides_smoothing() const {
    const double voids = voids_smoothing ? voids_smoothing() : 0;
    return std::round(10 * std::max(2 * (voids > 0 ? voids : ex::standard_sigma(*out_)), tenth_up(mk::least_tides_smoothing(*out_)))) / 10;
}

void MarksPanel::sync() {
    std::string why;
    const auto in = skeleton_inputs(&why);
    const bool coming = out_ && !in && why.empty();              // (its files are looked for: the row as it is until then)
    const auto one = [&](Row& r, const std::string& why, double least, double own) {
        const std::string not_here = !away_.empty() ? away_ : why.empty() && compared_ ? "not on a comparison" : "";
        set_use(r.tick, true, !not_here.empty() ? not_here : why.empty() ? "" : "Not here: " + why);
        const QSignalBlocker quiet(r.box);
        r.box->setSpecialValueText(why.empty() ? QString() : QStringLiteral("—"));
        if (!why.empty()) r.box->setValue(r.box->minimum());
        if (why.empty() && out_) {
            r.box->setMinimum(least);
            if (!r.pause->isActive()) r.box->setValue(r.typed > 0 ? r.typed : own);
        }
        set_use(r.box, why.empty() && r.tick->isChecked(), not_here);
        if (!why.empty() || !not_here.empty()) say(r, "");
    };
    if (coming) set_use(skeleton_->tick, true, away_), set_use(skeleton_->box, false);
    else one(*skeleton_, why, in ? tenth_up(ex::skel::least_smoothing(*in)) : 0, in ? ex::skel::default_smoothing(*in) : 0);
    why = tides_why();
    one(*tides_, why, why.empty() ? tenth_up(mk::least_tides_smoothing(*out_)) : 0, why.empty() ? tides_smoothing() : 0);
}

void MarksPanel::set_output(std::shared_ptr<const ex::OutputSet> o) {
    const bool other = !out_ || !o || out_->root != o->root;
    out_ = std::move(o);
    if (other)
        for (Row* r : {skeleton_.get(), tides_.get()}) r->stop(), r->forget(), say(*r, "");
    sync();
}

void MarksPanel::files_changed() {
    sync();
    if (changed) changed();
}

void MarksPanel::files_known() {
    sync();
    if (skeleton_->tick->isChecked() && changed) changed();
}

void MarksPanel::set_away(const std::string& why) {
    if (why == away_) return;
    away_ = why;
    sync();
}

void MarksPanel::forget() {
    for (Row* r : {skeleton_.get(), tides_.get()}) r->forget();
}

void MarksPanel::stop() {
    for (Row* r : {skeleton_.get(), tides_.get()}) {
        if (!r->job) continue;
        const std::string key = r->next ? r->next->key : r->job->key;
        r->stop(), r->forget();
        r->key = key;                                  // (not again by the next picture)
        say(*r, r->error = "stopped for the job: tick again to start");
    }
}

bool MarksPanel::again() {
    bool any = false;
    for (Row* r : {skeleton_.get(), tides_.get()})
        if (r->tick->isChecked() && !r->error.empty()) r->forget(), any = true;
    if (any && changed) changed();
    return any;
}

bool MarksPanel::busy() const {
    return skeleton_->job || tides_->job || skeleton_->asking || tides_->asking || skeleton_->pause->isActive() || tides_->pause->isActive();
}

bool MarksPanel::follows_view() const {
    const auto drawn = [](const Row& r) { return r.what && r.plane && r.tick->isChecked(); };
    return drawn(*skeleton_) || drawn(*tides_);
}

// ------------------------------------------------------------------------------------------------- making one
void MarksPanel::say(Row& r, const std::string& text) {
    if (r.note->text() == qs(text)) return;
    r.note->setText(qs(text));
    form_->setRowVisible(r.note, !text.empty());
    if (said) said(&r == skeleton_.get() ? "skeleton" : "tides", text);
}

std::string MarksPanel::note(const std::string& row) const { return ss((row == "skeleton" ? skeleton_ : tides_)->note->text()); }

void MarksPanel::progress() {
    bool any = false;
    for (Row* r : {skeleton_.get(), tides_.get()}) {
        if (!r->job) continue;
        any = true;
        if (const double s = now_s() - r->job->t0; s > 0.4 && !r->job->progress.cancel) {
            const std::string stage = r->job->progress.get_stage();
            const int64_t total = r->job->progress.total, done = std::min<int64_t>(r->job->progress.done, total);
            say(*r, (stage.empty() ? "starting" : stage) + "… " + (total > 1 ? std::to_string(int(100 * done / total)) + "%" : std::to_string(int(s)) + " s"));
        }
    }
    if (!any) tick_->stop();
}

void MarksPanel::start(Row& r, std::shared_ptr<Job> j) {
    if (r.job) {                                       // one at a time: that one is told to stop, and this follows
        r.job->progress.cancel = true;
        r.next = std::move(j);
        return;
    }
    if (r.thread.joinable()) r.thread.join();
    r.job = j;
    tick_->start();
    r.thread = std::thread([this, &r, j] {
        try {
            if (!j->agreed && !j->kept()) {           // (too little memory: the making says so)
                j->memory = memory_now_with_runs();
                j->ask = !j->memory.run.empty() && !memory_fits(j->need / gb::kMemory, j->memory);
            }
            if (!j->ask) j->made = j->make(&j->progress);
        } catch (const lamina::Cancelled&) {
        } catch (const std::exception& e) {
            j->error = e.what();
            if (j->error.empty()) j->error = "failed";
        }
        QMetaObject::invokeMethod(this, [this, &r] { made(r); }, Qt::QueuedConnection);
    });
}

void MarksPanel::made(Row& r) {
    const auto j = std::exchange(r.job, nullptr);
    if (r.next) {
        start(r, std::exchange(r.next, nullptr));
        return;
    }
    if (j->ask && !j->progress.cancel) {
        r.asking = true;                               // (events go on while the question is open)
        const std::string why = memory_question(owner_, r.name, j->need / gb::kMemory, j->memory, nullptr);
        r.asking = false;
        if (why.empty() && r.tick->isChecked()) j->agreed = true, j->ask = false, start(r, j);
        else if (!why.empty()) {
            r.forget();
            r.key = j->key, r.error = why;
            say(r, r.error);
        }
        if (changed) changed();                        // (the smoothing or the output may be another by now)
        return;
    }
    if (!j->made && (j->error.empty() || j->progress.cancel)) return;          // (stopped)
    r.forget();
    r.key = j->key, r.what = j->made, r.error = j->error;
    say(r, r.error);
    if (changed) changed();
}

// what has this key: there, or asked for ('need' its memory, 'kept' whether it is on disk or in memory already)
const void* MarksPanel::get(Row& r, const std::string& key, double need, const std::function<bool()>& kept,
                            std::function<std::shared_ptr<const void>(vol::Progress*)> make) {
    if (r.key == key) return r.what.get();
    if (r.asking || r.pause->isActive()) return nullptr;
    const Job* last = r.next ? r.next.get() : r.job.get();
    if (last && last->key == key && !last->progress.cancel) return nullptr;
    auto j = std::make_shared<Job>();
    j->key = key, j->make = std::move(make), j->need = need, j->kept = kept;
    start(r, std::move(j));
    return nullptr;
}

// ------------------------------------------------------------------------------------------------- the layers
mk::Plane MarksPanel::plane(const SliceGeom& g, const std::vector<double>& lo) const {
    const auto len = out_->length();
    mk::Plane p;
    p.axis = g.axis, p.rest = g.rest;
    p.at = (g.position - lo[size_t(g.axis)]) / len[size_t(g.axis)];
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(g.rest[j]);
        p.lo[j] = (g.lo[j] - lo[a]) / len[a], p.hi[j] = (g.hi[j] - lo[a]) / len[a];
    }
    return p;
}

std::optional<MarkLayer> MarksPanel::skeleton(const SliceGeom& g, const std::array<double, 4>& view) {
    Row& r = *skeleton_;
    compared_ = g.compared;
    sync();
    if (!r.tick->isChecked() || !r.tick->isEnabled()) return std::nullopt;
    if (files_wanted) files_wanted();                  // (they may be others by now: files_known then)
    const auto in = skeleton_inputs();
    if (!in) return std::nullopt;
    const double s = r.box->value();
    const std::string key = ex::skel::kept_file(*in, s);
    const auto* cuts = static_cast<const mk::SkeletonSlices*>(
        get(r, key, ex::skel::need_bytes(*in, s), [in, s] { return ex::skel::kept(*in, s); }, [in, s](vol::Progress* p) -> std::shared_ptr<const void> {
            return std::make_shared<const mk::SkeletonSlices>(ex::skel::skeleton(*in, s, p));
        }));
    if (!cuts) return std::nullopt;
    const ex::skel::Skeleton& all = cuts->skeleton();
    if (all.tri.empty() && all.swallowtail.empty() && all.umbilic.empty()) {
        say(r, "nothing has folded yet at " + fmt_g(s, 3) + " Mpc");
        return std::nullopt;
    }
    const mk::Plane p = plane(g, {0, 0, 0});     // (its places are the snapshot's, those of the tides from the grids' corner)
    // the key: what is on screen
    const auto done = [&]() -> std::optional<MarkLayer> {
        const bool none = r.layer.lines.empty() && r.layer.dots.empty();
        say(r, none ? "none on this map" : in->cosmo.no_omega ? ex::cosmology_note(in->cosmo) : "");
        if (none) return std::nullopt;
        const QRectF on(QPointF(view[0], view[1]), QPointF(view[2], view[3]));
        r.layer.key.clear();
        for (const auto& l : r.layer.lines)
            if (std::any_of(l.segs.begin(), l.segs.end(), [&](const QLineF& s) { return on.contains(s.p1()) || on.contains(s.p2()); }))
                r.layer.key.push_back({l.colour, '-', "wall"});
        for (const auto& d : r.layer.dots)
            if (std::any_of(d.at.begin(), d.at.end(), [&](const QPointF& q) { return on.contains(q); }))
                r.layer.key.push_back({d.colour, 'o', d.colour == kUmbilic ? "filament (umbilic)" : "filament (swallowtail)"});
        return r.layer;
    };
    if (r.layer_of == key && r.plane == p) return done();
    // (what bends less than a thirtieth of the skeleton's own mesh is drawn straight)
    const mk::SkeletonCut cut = cuts->cut(p, 0.033 / std::max(1, all.nodes));
    const auto at = [&](const mk::P2& q) {
        return QPointF((q[0] - p.lo[0]) / (p.hi[0] - p.lo[0]), 1 - (q[1] - p.lo[1]) / (p.hi[1] - p.lo[1]));
    };
    MarkLayer m;
    if (!cut.walls.empty()) {
        MarkLayer::Lines l{.colour = kWall, .width_pt = 2, .edge = false, .segs = {}};
        for (const auto& w : cut.walls)
            for (size_t i = 0; i + 1 < w.size(); i++) l.segs.emplace_back(at(w[i]), at(w[i + 1]));
        m.lines.push_back(std::move(l));
    }
    for (const auto& [from, colour] : {std::pair{&cut.swallowtail, kSwallowtail}, {&cut.umbilic, kUmbilic}}) {
        if (from->empty()) continue;
        MarkLayer::Dots d{.colour = colour, .size_pt = 6, .shape = 'o', .at = {}};
        for (const auto& q : *from) d.at.push_back(at(q));
        m.dots.push_back(std::move(d));
    }
    m.words = "caustic skeleton at " + fmt_g(s, 3) + " Mpc";
    r.layer_of = key, r.plane = p, r.layer = std::move(m);
    return done();
}

std::optional<MarkLayer> MarksPanel::tides(const SliceGeom& g, const std::array<double, 4>& view) {
    Row& r = *tides_;
    compared_ = g.compared;
    sync();
    if (!r.tick->isChecked() || !r.tick->isEnabled()) return std::nullopt;
    const double s = r.box->value();
    const std::string key = mk::tides_key(*out_, s);
    const auto* field = static_cast<const mk::Tides*>(get(r, key, mk::tides_bytes(*out_, s), [o = out_, s] { return mk::tides_kept(*o, s); },
                                                          [o = out_, s](vol::Progress* p) -> std::shared_ptr<const void> { return mk::tides(o, s, p); }));
    if (!field) return std::nullopt;
    const mk::Plane p = plane(g, out_->lo());
    if (r.layer_of == key && r.plane == p && r.view == view) return r.layer;
    const std::array<double, 2> side{p.hi[0] - p.lo[0], p.hi[1] - p.lo[1]};
    const std::array<double, 2> from{p.lo[0] + view[0] * side[0], p.hi[1] - view[3] * side[1]}, to{p.lo[0] + view[2] * side[0], p.hi[1] - view[1] * side[1]};
    // the bars stand on the points of a lattice of the box, which stay where they are while the view moves
    const double n = std::max(1.0, std::round(kBarsAcross / std::max(to[0] - from[0], to[1] - from[1])));
    std::array<std::vector<double>, 2> at;
    for (size_t k = 0; k < 2; k++)
        for (double i = std::floor(from[k] * n) - 1; i <= std::ceil(to[k] * n); i++)
            if (const double f = (i + 0.5) / n; f > p.lo[k] && f < p.hi[k]) at[k].push_back(f);
    const double full = kLongest / n, per = field->strong() > 0 ? full / field->strong() : 0;       // the length of a strength
    MarkLayer m;
    std::array<MarkLayer::Lines, kTide.size()> ink;
    for (const auto& b : field->bars(p, at[0], at[1])) {
        const double half = 0.5 * std::min(per * b.strength, kMost / n);
        const double dx = half * b.axis[size_t(p.rest[0])] / side[0], dy = half * b.axis[size_t(p.rest[1])] / side[1];
        const double x = (b.at[0] - p.lo[0]) / side[0], y = 1 - (b.at[1] - p.lo[1]) / side[1];
        ink[tide_ink(per * b.strength / full)].segs.emplace_back(x - dx, y + dy, x + dx, y - dy);
    }
    for (size_t k = 0; k < ink.size(); k++)
        if (!ink[k].segs.empty()) ink[k].colour = kTide[k], ink[k].width_pt = 1.7, ink[k].edge = false, m.lines.push_back(std::move(ink[k]));
    if (per > 0) {
        const double v = round_down(field->strong());
        m.key.push_back({kTide[tide_ink(v / field->strong())], '-', "tidal compression " + QString::number(v), per * v / side[0]});
    }
    m.words = "tides at " + fmt_g(s, 3) + " Mpc";
    r.layer_of = key, r.plane = p, r.view = view, r.layer = m;
    return m;
}

// ------------------------------------------------------------------------------------------------- remembered
json::object MarksPanel::state() const {
    json::object d;
    for (const auto& [k, r] : {std::pair{"skeleton", skeleton_.get()}, {"tides", tides_.get()}})
        d[k] = json::object{{"on", r->tick->isChecked()}, {"smoothing", r->typed > 0 ? json::value(r->typed) : json::value(nullptr)}};
    return d;
}

void MarksPanel::restore_state(const json::object& d, bool ticks) {
    for (const auto& [k, r] : {std::pair{"skeleton", skeleton_.get()}, {"tides", tides_.get()}}) {
        const json::value* v = d.if_contains(k);
        if (!v || !v->is_object()) continue;
        const json::value *on = v->as_object().if_contains("on");
        r->typed = std::max(0.0, jget::num(v->as_object(), "smoothing"));
        if (ticks && on && on->is_bool()) {
            const QSignalBlocker quiet(r->tick);
            r->tick->setChecked(on->as_bool());
        }
    }
    files_changed();                                   // (their choice is remembered too)
}

json::object MarksPanel::dump() const {
    json::object d;
    for (const auto& [k, r] : {std::pair{"skeleton", skeleton_.get()}, {"tides", tides_.get()}}) {
        json::object o{{"on", r->tick->isChecked()},     {"enabled", r->tick->isEnabled()}, {"tip", ss(r->tick->toolTip())},
                       {"smoothing", r->box->value()},   {"least", r->box->minimum()},      {"typed", r->typed},
                       {"note", ss(r->note->text())},    {"busy", r->job != nullptr},       {"there", r->what != nullptr}};
        json::array lines, dots, key;
        for (const auto& l : r->layer.lines) lines.push_back(int64_t(l.segs.size()));
        for (const auto& l : r->layer.dots) dots.push_back(int64_t(l.at.size()));
        for (const auto& l : r->layer.key) key.push_back(json::array{ss(l.text), l.length});
        o["lines"] = lines, o["dots"] = dots, o["key"] = key;
        d[k] = o;
    }
    return d;
}

// ------------------------------------------------------------------------------------------------- the presets
void MapPresets::add_overlay_presets(std::vector<ViewPreset>& to) {
    ViewPreset p;
    p.id = "caustic_skeleton", p.name = "Caustic skeleton", p.menu = "map";
    p.needs = {"density"};
    p.why = [this]() -> std::string { return !c_.current_->has("density") ? "needs the density" : c_.marks_->skeleton_why(); };
    p.settings = [] {
        return json::object{{"field", "density"}, {"compare", 0}, {"~cmap", "gray_r"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.1}, {"~smooth", 0.0},
                            {"skeleton", true}};
    };
    p.place = [this]() -> ViewPreset::Placed { return c_.marks_->note("skeleton"); };
    to.push_back(p);
    p.id = "tides", p.name = "Tides around voids", p.voids = true;
    p.why = [this]() -> std::string { return c_.marks_->tides_why(); };
    p.settings = [this] {
        return json::object{{"field", "density"}, {"compare", 0}, {"~cmap", "gray_r"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.1}, {"~smooth", 0.0},
                            {"~void_shape", "largest"}, {"~void_rmin", least_void(c_.marks_->tides_smoothing(), c_.voids_->shown_catalogue().get())}, {"voids", true}, {"tides", true}};
    };
    p.place = [this]() -> ViewPreset::Placed {            // the voids are found, or are those of another output
        preset_again("void_rmin", json::value(least_void(c_.marks_->tides_smoothing(), c_.voids_->shown_catalogue().get())));
        return c_.marks_->note("tides");
    };
    to.push_back(std::move(p));
}

}  // namespace lamina::app
