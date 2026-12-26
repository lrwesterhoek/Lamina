#include "explore_flow_ui.h"
#include "explore_rows.h"
#include "wrap_row.h"

#include <QColor>
#include <QComboBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QSpinBox>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include "../analysis/explore_data.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../gb_units.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fl = lamina::explore::flow;
namespace json = boost::json;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template <class... A>
std::string fmt(const char* f, A... a) {
    char b[512];
    std::snprintf(b, sizeof b, f, a...);
    return b;
}

// a redshift in words, 0.00 for one a rounding below it
std::string z_text(double z) { return fmt("%.2f", std::round(100 * z) / 100 + 0.0); }

constexpr int kDefaultCount = 32;          // lines a side, any whole number from kMinCount to kMaxCount (Luuk 17 Dec)
constexpr int kMinCount = 1, kMaxCount = 128;
constexpr int kMaxParticleCount = 256;  // particle paths: each line one particle's track (Luuk 17 Dec)
constexpr int kColourBins = 32;            // a coloured line's pieces: this many colours over the key's range
const char* const kModes[][2] = {{"off", ""}, {"streamlines", "stream"}, {"path lines", "path"},
                                 {"streaklines", "streak"}, {"particle paths", "particles"}};

// what a line's colour shows, and the kinds of line that have it (across: only in 3D)
struct Colour {
    const char *key, *text, *modes;
    bool of(const std::string& mode, bool flat) const {
        return !mode.empty() && std::strstr(modes, mode.c_str()) && !(flat && !std::strcmp(key, "across"));
    }
};
const Colour kColours[] = {{"across", "velocity across the slice", "stream"},
                           {"across", "distance from the slice", "path streak particles"},
                           {"speed", "speed", "stream path streak particles"},
                           {"direction", "direction", "stream path particles"},
                           {"when", "redshift", "path particles"},
                           {"when", "redshift of release", "streak"},
                           {"white", "white", "stream path streak particles"}};

// bright colours from one hue to another (in turns), to be seen on a dark map
std::array<uint8_t, 768> hues(double from, double to) {
    std::array<uint8_t, 768> l{};
    for (int i = 0; i < 256; i++) {
        const double h = from + (i + 0.5) / 256.0 * (to - from);
        const QColor c = QColor::fromHsvF(float(h - std::floor(h)), 0.75f, 1.0f);
        l[size_t(3 * i)] = uint8_t(c.red()), l[size_t(3 * i + 1)] = uint8_t(c.green()), l[size_t(3 * i + 2)] = uint8_t(c.blue());
    }
    return l;
}
const std::array<uint8_t, 768> kCircle = hues(0.5, 1.5);      // -180 to 180 degrees: red along the first axis
const std::array<uint8_t, 768> kTimes = hues(0.6, 0.15);      // blue at the earliest, yellow at the latest

const char* kFlowTip = "Path lines follow the mean flow; particle paths the simulation's own particles";
const char* kParticleTip = "Of the simulation's particles within half a cell of the slice";
const char* kCountTip = "Lines a side over the map; for streamlines, their spacing";
const char* kSpreadTip = "By mass: more lines where there is more matter";
}  // namespace

struct FlowPanel::Job {
    fl::Request req;
    std::string key, place;                // the whole request, and all of it but the slice's place
    std::string kind;                      // ... and but the part of the plane shown (lo, hi): lines of the same kind
    fl::Progress prog;
    std::mutex m;
    std::string said = "computing";
    double t0 = 0;
};

FlowPanel::FlowPanel(QFormLayout* form, QWidget* owner) : QObject(owner), form_(form) {
    auto* row = new WrapRow;
    mode_ = new QComboBox;
    for (const auto& m : kModes) mode_->addItem(m[0], m[1]);
    mode_->setItemData(mode_->findData("particles"), kParticleTip, Qt::ToolTipRole);
    mode_->setToolTip(kFlowTip);
    row->addWidget(mode_);
    from_ = new QComboBox;
    from_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    from_->setMinimumContentsLength(10);
    row->addWidget(from_, 1);
    count_ = new QSpinBox;
    count_->setRange(kMinCount, kMaxCount);
    count_->setValue(kDefaultCount);
    count_->setSuffix("/side");
    count_->setKeyboardTracking(false);
    count_->setToolTip(kCountTip);
    row->addWidget(count_);
    form->addRow("Flow lines", row);
    colour_row_ = new WrapRow;
    colour_ = new QComboBox;
    // (its longest entry read in full: Explore's column gives a menu ten letters)
    int widest = 0;
    for (const Colour& c : kColours) widest = std::max(widest, colour_->fontMetrics().horizontalAdvance(c.text));
    colour_->setMinimumWidth(widest + 40);
    colour_row_->addWidget(colour_);
    form->addRow("Flow colour", colour_row_);
    spread_row_ = new WrapRow;
    spread_ = new QComboBox;
    spread_->addItem("by mass", "mass");
    spread_->addItem("uniform", "area");
    spread_->setToolTip(kSpreadTip);
    spread_row_->addWidget(spread_);
    form->addRow("Flow spread", spread_row_);
    reso_row_ = new QHBoxLayout;
    reso_ = new QComboBox;
    reso_->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    reso_row_->addWidget(reso_, 1);
    form->addRow("Flow resolution", reso_row_);
    note_ = new QLabel;
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    form->addRow("", note_);
    form->setRowVisible(note_, false);
    tick_ = new QTimer(this);
    tick_->setInterval(300);
    connect(tick_, &QTimer::timeout, this, [this] { progress(); });
    auto again = [this] {
        sync();
        if (changed) changed();
    };
    connect(mode_, qOverload<int>(&QComboBox::currentIndexChanged), this, again);
    connect(from_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, again] {
        for (const auto& b : chain_)
            if (b->root == ss(from_->currentData().toString()) && b->redshift) z_pref_ = *b->redshift;
        again();
    });
    connect(count_, qOverload<int>(&QSpinBox::valueChanged), this, [this, again](int v) {
        count_pref_ = v;                       // kept across a mode whose maximum is lower
        again();
    });
    connect(reso_, qOverload<int>(&QComboBox::activated), this, [this] {
        reso_pref_ = reso_->currentData().toLongLong();
    });
    connect(reso_, qOverload<int>(&QComboBox::currentIndexChanged), this, again);
    connect(colour_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        colour_pref_ = ss(colour_->currentData().toString());
        if (changed) changed();                // the same lines, coloured anew
    });
    connect(spread_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, again] {
        spread_pref_[mode()] = ss(spread_->currentData().toString());
        again();
    });
    thread_ = std::thread([this] { loop(); });
    sync();
}

FlowPanel::~FlowPanel() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        if (job_) job_->prog.cancel = true;
        if (pending_) pending_->prog.cancel = true;
    }
    cv_.notify_all();
    thread_.join();
}

QWidget* FlowPanel::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"flow_mode", mode_},     {"flow_from", from_}, {"flow_count", count_},
                                            {"flow_colour", colour_}, {"flow_spread", spread_}, {"flow_res", reso_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

// ------------------------------------------------------------------------------------------------- the menus
void FlowPanel::set_output(std::shared_ptr<const ex::OutputSet> o, const fl::Outputs& outputs) {
    const QString from = o && out_ && o->root == out_->root ? from_->currentData().toString() : QString();
    out_ = std::move(o);
    outputs_ = outputs;
    chain_ = out_ ? fl::series(out_, outputs_) : fl::Outputs{};
    gap_ = out_ && chain_.size() < 2 ? fl::series_gap(out_, outputs_) : "";
    pwhy_ = out_ ? fl::particles_why(*out_) : "";
    const QSignalBlocker bl(from_);
    from_->clear();
    const double zo = !chain_.empty() && out_->redshift ? *out_->redshift : 0.0;
    for (const auto& b : chain_) {
        if (b == out_ || b->root == out_->root) continue;
        const double z = *b->redshift;
        const std::string other = b->prefix == out_->prefix ? "" : " · " + b->type_label();
        from_->addItem(qs(fmt("%s z = ", z > zo ? "from" : "to") + z_text(z) + other), qs(b->root));
    }
    int j = -1;
    if (z_pref_)
        for (int i = 0; i < from_->count() && j < 0; i++)
            for (const auto& b : chain_)
                if (b->root == ss(from_->itemData(i).toString()) && std::fabs(*b->redshift - *z_pref_) < 1e-3) j = i;
    if (j < 0 && !from.isEmpty()) j = from_->findData(from);       // (more snapshots of the same run: the one chosen stays)
    if (j < 0 && from_->count()) j = 0;        // the earliest (the series runs earliest first)
    from_->setCurrentIndex(j);
    // the flow resolutions: the quick default, then doubling up to the largest grid of the run (no menu with one choice)
    {
        const QSignalBlocker rb(reso_);
        reso_->clear();
        int64_t top = out_ ? out_->n : 0;
        for (const auto& b : chain_) top = std::max(top, b->n);
        const int64_t quick = fl::settings().flow_n;
        std::vector<int64_t> levels{quick};
        while (levels.back() * 2 <= top) levels.push_back(levels.back() * 2);
        if (top > levels.back()) levels.push_back(top);
        const bool d3 = !out_ || out_->dim == 3;
        for (int64_t L : levels) {
            if (L > quick && (!out_ || L > top)) break;
            const double bytes = out_ ? double(fl::flow_grid_bytes(out_, L)) : 0.0;
            const std::string cube = std::to_string(fl::flow_level(top, L)) + (d3 ? "³" : "²");
            reso_->addItem(qs(cube + (L >= top ? ", the grid's own" : "") + " · " + gb::memory(bytes) + " per snapshot"),
                           QVariant(qlonglong(L)));
        }
        int k = 0;
        for (int i = 0; i < reso_->count(); i++)
            if (reso_->itemData(i).toLongLong() <= std::max<int64_t>(reso_pref_, quick)) k = i;
        reso_->setCurrentIndex(k);
    }
    sync();
}

void FlowPanel::sync() {
    const std::string why = out_ ? fl::flow_why(out_.get()) : "no output shown", why3d = away_;
    const std::string mode = ss(mode_->currentData().toString());
    set_use(mode_, true);
    mode_->setToolTip(mode == "particles" ? kParticleTip : kFlowTip);
    set_use(mode_, true, !away_.empty() || why.empty() ? why3d : "No flow lines: " + why);
    const bool on = why.empty() && !mode.empty();
    set_use(from_, on && from_->count() > 0, !away_.empty() ? why3d : mode == "stream" ? "not for streamlines" : "");
    set_use(count_, on, why3d);
    const int top = mode == "particles" ? kMaxParticleCount : kMaxCount;
    if (count_->maximum() != top || count_->value() != std::min(count_pref_, top)) {
        const QSignalBlocker quiet(count_);    // the mode's change recomputes anyway
        count_->setMaximum(top);
        count_->setValue(std::min(count_pref_, top));
    }
    set_use(reso_, on, why3d);
    form_->setRowVisible(reso_row_, !mode.empty() && mode != "particles" && reso_->count() > 1);
    set_use(colour_, on, why3d);
    {
        const QSignalBlocker quiet(colour_);
        std::vector<const Colour*> of;
        for (const Colour& c : kColours)
            if (c.of(mode, out_ && out_->dim == 2)) of.push_back(&c);
        bool same = int(of.size()) == colour_->count();        // (an open menu is not made again under the mouse)
        for (size_t i = 0; same && i < of.size(); i++) same = colour_->itemText(int(i)) == of[i]->text;
        if (!same) {
            colour_->clear();
            for (const Colour* c : of) colour_->addItem(c->text, c->key);
        }
        colour_->setCurrentIndex(colour_->findData(qs(colour(mode))));
    }
    form_->setRowVisible(colour_row_, !mode.empty());
    set_use(spread_, on, why3d);
    {
        const QSignalBlocker quiet(spread_);
        const auto chosen = spread_pref_.find(mode);
        spread_->setCurrentIndex(spread_->findData(qs(chosen == spread_pref_.end() ? fl::own_seeding(mode) : chosen->second)));
    }
    form_->setRowVisible(spread_row_, !mode.empty());
}

std::string FlowPanel::colour(const std::string& mode) const {
    const bool flat = out_ && out_->dim == 2;
    for (const Colour& c : kColours)
        if (c.of(mode, flat) && colour_pref_ == c.key) return colour_pref_;
    return flat ? "white" : "across";
}

json::object FlowPanel::state() const {
    json::object spread;
    for (const auto& [mode, how] : spread_pref_) spread[mode] = how;
    return {{"mode", ss(mode_->currentData().toString())}, {"redshift", z_pref_ ? json::value(*z_pref_) : json::value(nullptr)},
            {"count", count_pref_}, {"colour", colour_pref_}, {"spread", spread}, {"resolution", reso_pref_}};
}

void FlowPanel::restore_state(const json::object& d, bool kind) {
    auto number = [&](const char* k, double none) {
        const json::value* v = d.if_contains(k);
        return v && v->is_number() ? v->to_number<double>() : none;
    };
    auto choose = [&](const char* k, QComboBox* b) {
        const json::value* v = d.if_contains(k);
        const int i = v && v->is_string() ? b->findData(qs(std::string(v->as_string()))) : -1;
        if (i >= 0) b->setCurrentIndex(i);
    };
    count_pref_ = std::clamp(int(number("count", kDefaultCount)), kMinCount, kMaxParticleCount);
    reso_pref_ = int64_t(number("resolution", 0));
    if (const double z = number("redshift", NAN); std::isfinite(z)) z_pref_ = z;     // (null: none chosen; below 0: past today)
    {
        const QSignalBlocker b1(mode_);
        if (const json::value* v = d.if_contains("colour"); v && v->is_string())
            for (const Colour& c : kColours)
                if (v->as_string() == c.key) colour_pref_ = c.key;
        spread_pref_.clear();
        if (const json::value* v = d.if_contains("spread"); v && v->is_object())
            for (const auto& [mode, how] : v->as_object())
                if (mode_->findData(qs(std::string(mode))) > 0 && how.is_string() && (how.as_string() == "mass" || how.as_string() == "area"))
                    spread_pref_[std::string(mode)] = std::string(how.as_string());
        if (kind) choose("mode", mode_);
    }
    set_output(out_, outputs_);                // (its menus, at what was chosen)
    if (changed) changed();
}

void FlowPanel::set_away(const std::string& why) {
    if (why == away_) return;
    away_ = why;
    sync();
}

// ------------------------------------------------------------------------------------------------- requests
std::shared_ptr<FlowPanel::Job> FlowPanel::request() const {
    const std::string mode = ss(mode_->currentData().toString());
    if (mode.empty() || !out_ || !geom_ || !fl::flow_why(out_.get()).empty()) return nullptr;
    auto j = std::make_shared<Job>();
    fl::Request& q = j->req;
    q.mode = mode;
    q.output = out_;
    if (mode == "particles" && !pwhy_.empty()) return nullptr;
    if (mode != "stream") {
        const std::string root = ss(from_->currentData().toString());
        for (const auto& b : chain_)
            if (b->root == root) q.other = b;
        if (!q.other) return nullptr;
    }
    q.chain = chain_;
    q.axis = geom_->axis;
    q.rest = geom_->rest;
    q.position = geom_->position;
    q.lo = {geom_->lo[0], geom_->lo[1]};
    q.hi = {geom_->hi[0], geom_->hi[1]};
    q.count = count_->value();
    q.seeding = ss(spread_->currentData().toString());
    q.half_width = 0;                          // particles: half a cell of the output shown
    q.resolution = mode == "particles" || reso_->count() == 0 ? 0 : reso_->currentData().toLongLong();
    q.progress = &j->prog;
    const std::string other = q.other ? q.other->root : "";
    // the files the lines are made from, as they are now
    std::string files;
    const fl::Outputs run = q.other && out_->redshift && q.other->redshift ? fl::between(chain_, *out_->redshift, *q.other->redshift)
                                                                           : fl::Outputs{out_};
    for (const auto& b : run) {
        std::vector<std::string> from;
        if (mode == "particles") from.push_back(b->snapshot_file().value_or(""));
        else
            for (const char* grid : {"velocity", "density"})
                for (const std::string& f : ex::source_files(*b, grid)) from.push_back(f);
        for (const std::string& f : from) files += "|" + ex::file_identity(f).value_or(f + ": gone");
    }
    j->place = fmt("%s|%s|%s|%d|%d,%d|%.9g,%.9g|%.9g,%.9g|%d|%lld", mode.c_str(), out_->root.c_str(), other.c_str(),
                   q.axis, q.rest[0], q.rest[1], q.lo[0], q.lo[1], q.hi[0], q.hi[1], q.count,
                   (long long)q.resolution);
    j->place += "|" + q.seeding + files;
    j->key = j->place + fmt("|%.9f", q.position);
    j->kind = fmt("%s|%s|%s|%d|%d,%d|%d|%lld", mode.c_str(), out_->root.c_str(), other.c_str(), q.axis, q.rest[0],
                  q.rest[1], q.count, (long long)q.resolution);
    j->kind += "|" + q.seeding + files;
    return j;
}

std::optional<FlowLayer> FlowPanel::layer(const std::optional<SliceGeom>& g) {
    geom_ = g;
    sync();
    auto req = request();
    if (!req) {
        clear(false);
        const std::string mode = ss(mode_->currentData().toString());
        const std::string name = mode == "path" ? "path lines" : mode == "streak" ? "streaklines" : "particle paths";
        if (mode == "particles" && out_ && !pwhy_.empty())
            say("No particle paths: " + pwhy_);
        else if (mode != "stream" && !mode.empty() && !gap_.empty() && from_->count() == 0 && out_)
            say("No " + name + ": " + gap_);
        return std::nullopt;
    }
    if (req->key != key_) {
        // another map's lines go; lines of the same kind (the slice scrolled, the view zoomed or moved) stay on
        // screen until their own are made
        if (!key_.empty() && (!res_job_ || res_job_->kind != req->kind)) clear(true);
        if (job_ && job_->key == req->key) {
            next_.reset();
        } else if (job_) {
            job_->prog.cancel = true;
            next_ = req;
        } else {
            start(req);
        }
    }
    return build();
}

void FlowPanel::start(std::shared_ptr<Job> j) {
    job_ = j;
    j->t0 = now_s();
    j->prog.say = [p = j.get()](const std::string& t) {
        std::lock_guard<std::mutex> l(p->m);
        p->said = t;
    };
    {
        std::lock_guard<std::mutex> l(m_);
        pending_ = j;
    }
    cv_.notify_all();
    tick_->start();
}

void FlowPanel::loop() {
    for (;;) {
        std::shared_ptr<Job> j;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || pending_; });
            if (stop_) return;
            j = std::move(pending_);
            pending_.reset();
        }
        std::shared_ptr<fl::Result> r;
        std::string err;
        try {
            r = std::make_shared<fl::Result>(fl::compute(j->req));
        } catch (const fl::Cancelled&) {
        } catch (const std::exception& e) {
            err = e.what();
            if (err.empty()) err = "failed";
        }
        QMetaObject::invokeMethod(this, [this, j, r, err] { finished(j, r, err); }, Qt::QueuedConnection);
    }
}

void FlowPanel::finished(std::shared_ptr<Job> j, std::shared_ptr<fl::Result> r, std::string error) {
    if (j == job_) job_.reset();
    auto nxt = std::move(next_);
    next_.reset();
    if (nxt) start(nxt);
    else if (!job_) tick_->stop();
    auto want = request();
    if (!want || want->key != j->key) return;           // the map moved on meanwhile (its own request follows)
    if (!r) {
        if (!error.empty()) {
            clear(true);
            say("No flow lines: " + error);
        }
        return;
    }
    key_ = j->key;
    res_ = std::move(r);
    res_job_ = j;
    say(text(*res_));
    if (changed) changed();
}

void FlowPanel::progress() {
    if (!job_) {
        tick_->stop();
        return;
    }
    if (now_s() - job_->t0 < 0.4) return;
    std::string t;
    {
        std::lock_guard<std::mutex> l(job_->m);
        t = job_->said;
    }
    say("Flow lines: " + t + "… " + fmt("%.0f s", now_s() - job_->t0));
}

void FlowPanel::say(const std::string& text) {
    note_->setText(qs(text));
    form_->setRowVisible(note_, !text.empty());
}

void FlowPanel::clear(bool keep_job) {
    if (!keep_job && job_) {
        job_->prog.cancel = true;
        next_.reset();
    }
    key_.clear();
    res_.reset();
    res_job_.reset();
    if (!keep_job) say("");
}

std::string FlowPanel::title_words() const {
    if (!res_) return "";
    const fl::Result& r = *res_;
    std::string w = r.mode == "stream"      ? "streamlines"
                    : r.mode == "path"      ? "path lines"
                    : r.mode == "streak"    ? "streaklines"
                    : r.mode == "particles" ? "particle paths"
                                            : r.mode;
    if (r.mode != "stream" && r.z.size() == 2 && r.z[0] && r.z[1])
        w += " z = " + z_text(*r.z[0]) + "–" + z_text(*r.z[1]);
    const int64_t at = res_job_ ? res_job_->req.resolution : 0;
    if (r.mode != "particles" && at > fl::settings().flow_n)
        w += fmt(" (%lld³ flow)", (long long)fl::flow_level(res_job_->req.output->n, at));
    return w;
}

std::string FlowPanel::text(const fl::Result& r) const {
    if (r.mode == "stream") return "";
    const std::string n = std::to_string(r.snapshots) + " snapshots";
    if (r.mode == "streak") return "Released at the dots · " + n;
    if (!r.moved || !std::isfinite(*r.moved)) return n;
    const bool across = res_job_ && res_job_->req.output->dim == 3 && r.out_of_plane && std::isfinite(*r.out_of_plane);
    return n + fmt(" · median move %.1f Mpc in the plane", *r.moved) + (across ? fmt(", %.1f Mpc across it", *r.out_of_plane) : "");
}

// ------------------------------------------------------------------------------------------------- the layer
// explore_flow's bands (the opacity along each line: a path line fades in towards its later end, a streakline out
// towards its oldest matter) crossed with the colour of each piece (the mean of its two ends' values)
std::optional<FlowLayer> FlowPanel::build() const {
    if (!res_ || !res_job_) return std::nullopt;
    const fl::Result& r = *res_;
    // placed in the part of the plane on screen now (the last lines stay over a zoomed or moved view until its own
    // are made)
    fl::Pt lo = res_job_->req.lo, hi = res_job_->req.hi;
    if (geom_ && geom_->axis == res_job_->req.axis && geom_->rest == res_job_->req.rest) {
        lo = {geom_->lo[0], geom_->lo[1]};
        hi = {geom_->hi[0], geom_->hi[1]};
    }
    FlowLayer L;
    // the colour: its values per point and the key's range
    const std::string colour = this->colour(r.mode);
    const std::vector<std::vector<double>>* vals = colour == "across" ? &r.across : colour == "speed" ? &r.speed : nullptr;
    if (vals && vals->size() != r.lines.size()) vals = nullptr;      // (a 2D run: nothing across it, its lines white)
    double vlo = 0, vhi = 1;
    const std::array<uint8_t, 768>* lut = nullptr;
    const auto axis_name = [](int q) { return QChar("xyz"[q]); };
    const bool direction = colour == "direction";
    const std::vector<double>* when = colour == "when" && !r.when.empty() ? &r.when : nullptr;
    if (direction) {
        vlo = -180, vhi = 180;
        lut = &kCircle;
        L.key_lo = QString::fromUtf8("−180°"), L.key_hi = QString::fromUtf8("180°");
        L.key_label = QString::fromUtf8("direction (0° along %1, 90° along %2)")
                          .arg(axis_name(res_job_->req.rest[0]), axis_name(res_job_->req.rest[1]));
    } else if (when) {
        const auto [first, last] = std::minmax_element(when->begin(), when->end());
        vlo = *first, vhi = std::max(*last, vlo + 1e-12);
        lut = &kTimes;
        L.key_lo = qs(z_text(1 / vlo - 1)), L.key_hi = qs(z_text(1 / vhi - 1));
        L.key_label = r.mode == "streak" ? "redshift of release, linear in a" : "redshift, linear in a";
    } else if (vals) {
        std::vector<double> mag;
        for (const auto& v : *vals)
            for (double x : v)
                if (std::isfinite(x)) mag.push_back(colour == "across" ? std::fabs(x) : x);
        if (mag.empty()) {
            vals = nullptr;
        } else {
            const size_t k = std::min(mag.size() - 1, size_t(std::floor(0.95 * double(mag.size() - 1))));
            std::nth_element(mag.begin(), mag.begin() + std::ptrdiff_t(k), mag.end());
            double top = mag[k];
            if (!(top > 0)) top = 1.0;
            const bool stream = r.mode == "stream";
            const QString unit = stream || colour == "speed" ? "km/s" : "Mpc";
            auto num = [](double v) {               // two digits, never as a power of ten: 400, 570, 12, 0.35
                const QString s = QString::number(v, 'g', 2);
                return s.toDouble() < 100 ? s : QString::number(s.toDouble(), 'f', 0);
            };
            if (colour == "across") {
                vlo = -top, vhi = top;
                lut = &ex::lut("coolwarm");
                L.key_lo = QString::fromUtf8("−") + num(top);
                L.key_hi = "+" + num(top) + " " + unit;
                L.key_label = stream ? QString::fromUtf8("velocity across the slice (+: along %1)")
                                           .arg(axis_name(res_job_->req.axis))
                                     : QString::fromUtf8("distance from the slice (+: along %1)")
                                           .arg(axis_name(res_job_->req.axis));
            } else {
                vlo = 0, vhi = top;
                lut = &ex::lut("viridis");
                L.key_lo = "0";
                L.key_hi = num(top) + " " + unit;
                L.key_label = r.mode == "streak" && r.z.size() == 2 && r.z[1] ? qs("speed at z = " + z_text(*r.z[1])) : "speed";
            }
        }
    }
    if (lut) L.key_lut = *lut;
    double a0 = 0.85, a1 = 0.85;
    if (when) a0 = a1 = 0.85;                                   // (the colour tells the time, not a fading line)
    else if (r.mode == "path" || r.mode == "particles") a0 = 0.2, a1 = 1.0;
    else if (r.mode == "streak") a0 = 1.0, a1 = 0.3;
    const int nb = fl::kBands, nc = lut ? kColourBins : 1;
    std::vector<std::vector<QLineF>> per(size_t(nb * nc));
    for (size_t li = 0; li < r.lines.size(); li++) {
        const auto& ln = r.lines[li];
        if (ln.size() < 2) continue;
        const auto f = fl::to_fractions(ln, lo, hi);
        const int64_t ns = int64_t(f.size()) - 1;
        const std::vector<double>* v = vals && (*vals)[li].size() == ln.size() ? &(*vals)[li] : nullptr;
        for (int64_t i = 0; i < ns; i++) {
            const int64_t b = std::min<int64_t>(nb - 1, (i * nb) / ns);
            int64_t c = 0;
            if (lut) {
                const auto &p = ln[size_t(i)], &q = ln[size_t(i + 1)];
                const double x = direction                                ? std::atan2(q[1] - p[1], q[0] - p[0]) * 180 / M_PI
                                 : when && size_t(i + 1) < when->size() ? 0.5 * ((*when)[size_t(i)] + (*when)[size_t(i + 1)])
                                 : v                                    ? 0.5 * ((*v)[size_t(i)] + (*v)[size_t(i + 1)])
                                                                        : 0.5 * (vlo + vhi);
                c = std::isfinite(x) ? std::clamp<int64_t>(int64_t(std::floor((x - vlo) / (vhi - vlo) * nc)), 0, nc - 1)
                                     : nc / 2;
            }
            per[size_t(b * nc + c)].emplace_back(f[size_t(i)][0], f[size_t(i)][1], f[size_t(i + 1)][0],
                                                 f[size_t(i + 1)][1]);
        }
    }
    for (int b = 0; b < nb; b++)
        for (int c = 0; c < nc; c++) {
            auto& s = per[size_t(b * nc + c)];
            if (s.empty()) continue;
            QColor col("white");
            if (lut) {
                const int e = std::clamp(int(std::lround((c + 0.5) / nc * 255.0)), 0, 255);
                col = QColor((*lut)[size_t(3 * e)], (*lut)[size_t(3 * e + 1)], (*lut)[size_t(3 * e + 2)]);
            }
            L.groups.push_back({a0 + (a1 - a0) * (b + 0.5) / nb, col, std::move(s)});
        }
    for (const auto& h : fl::head_fractions(r.heads, lo, hi)) L.heads.push_back(h);
    if (r.dots)
        for (const auto& d : fl::to_fractions(fl::Line(r.dots->begin(), r.dots->end()), lo, hi))
            L.dots.emplace_back(d[0], d[1]);
    return L;
}

json::object FlowPanel::dump() const {
    json::object d;
    d["mode"] = ss(mode_->currentData().toString());
    d["enabled"] = mode_->isEnabled();
    json::array from;
    for (int i = 0; i < from_->count(); i++) from.push_back(json::value(ss(from_->itemText(i))));
    d["from"] = from;
    d["from_root"] = ss(from_->currentData().toString());
    d["from_enabled"] = from_->isEnabled();
    d["count"] = count_->value();
    d["count_max"] = count_->maximum();
    d["count_suffix"] = ss(count_->suffix());
    d["resolution"] = reso_->count() ? int64_t(reso_->currentData().toLongLong()) : int64_t(0);
    d["resolution_shown"] = form_->isRowVisible(reso_row_);
    json::array levels;
    for (int i = 0; i < reso_->count(); i++)
        levels.push_back(json::object{{"n", int64_t(reso_->itemData(i).toLongLong())}, {"text", ss(reso_->itemText(i))}});
    d["resolutions"] = levels;
    d["colour"] = ss(colour_->currentData().toString());
    d["colour_shown"] = form_->isRowVisible(colour_row_);
    json::array colours;
    for (int i = 0; i < colour_->count(); i++) colours.push_back(json::value(ss(colour_->itemText(i))));
    d["colours"] = colours;
    d["spread"] = ss(spread_->currentData().toString());
    d["spread_enabled"] = spread_->isEnabled();
    d["spread_shown"] = form_->isRowVisible(spread_row_);
    d["note"] = ss(note_->text());
    d["busy"] = busy();
    d["key"] = key_;
    if (res_) {
        json::array lines;
        for (const auto& ln : res_->lines) {
            json::array a;
            for (const auto& p : ln) a.push_back(json::array{p[0], p[1]});
            lines.push_back(a);
        }
        d["lines"] = lines;
        d["heads"] = int64_t(res_->heads.size());
        d["dots"] = res_->dots ? int64_t(res_->dots->size()) : int64_t(0);
    }
    if (auto L = build()) {
        int64_t segs = 0;
        json::array groups;
        for (const auto& g : L->groups) {
            segs += int64_t(g.segs.size());
            groups.push_back(json::array{g.alpha, ss(g.colour.name()), int64_t(g.segs.size())});
        }
        d["groups"] = groups;
        d["segments"] = segs;
        d["key_label"] = ss(L->key_label);
        d["key_range"] = json::array{ss(L->key_lo), ss(L->key_hi)};
    }
    return d;
}

}  // namespace lamina::app

namespace lamina::app {
std::string FlowPanel::mode() const { return mode_ ? mode_->currentData().toString().toStdString() : ""; }
}  // namespace lamina::app
