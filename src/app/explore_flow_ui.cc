#include "explore_flow_ui.h"

#include <QComboBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>

#include "../analysis/explore_data.h"
#include "../analysis/explore_view.h"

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

constexpr int kDefaultCount = 24;          // FLOW_DEFAULT_COUNT
constexpr int kColourBins = 32;            // a coloured line's pieces: this many colours over the key's range
const char* const kModes[][2] = {{"off", ""}, {"streamlines", "stream"}, {"path lines", "path"},
                                 {"streaklines", "streak"}, {"particle paths", "particles"}};

const char* kFlowTip =
    "Lines of the flow of matter over the map, from the velocity grids. Streamlines: along the velocity on this slice "
    "at this snapshot, evenly spaced (the arrows' field as lines). Path lines: where the matter on this slice was, or "
    "will be, at the redshift chosen beside, carried in 3D through the velocity of every snapshot in between and "
    "drawn projected on the slice, faint at the earlier end, the arrow at the later one. Particle paths: the paths of "
    "the simulation's own dark-matter particles that lie on the slice (within half a grid cell of it) at this "
    "snapshot, found by their IDs in every snapshot file between this one and the redshift chosen beside and drawn "
    "through their positions and velocities there (cubic in a): the true tracks, which also show where the mean flow "
    "of the path lines smooths over shell crossing in halos and filaments. They need the snapshot files (combined_NNN"
    ".hdf5 with the particles) at both ends; the first draw reads each file's IDs once. Streaklines: the matter that "
    "passed fixed points of the slice (the dots) between the two redshifts, as it lies at the later one: the line a "
    "dye released there all the while would draw. Where the three differ, the flow changed between the snapshots. The "
    "velocity is read at most 256 cells a side (a coarse copy where there is one, averaged by mass) and kept in "
    "memory, so moving the slice is quick once it is read; a 1024³ grid without a coarse copy is a pass over its 12.9 "
    "GB velocity file once, then kept in the user cache";
const char* kFromTip =
    "The other end of the path lines and streaklines: another snapshot of this simulation with a velocity grid; the "
    "velocity of every snapshot in between is used. An earlier one shows where the matter on the slice came from, a "
    "later one where it goes";
const char* kCountTip =
    "How many lines: seeds on a lattice of this many a side over the map (streaklines: half as many a side); for "
    "streamlines, their spacing";
const char* kColourTip =
    "The lines' colour. Across the slice: streamlines by the velocity through the slice there (blue into it, red out "
    "of it, along the axis the slice is cut across), path lines and streaklines by how far the matter is from the "
    "slice there (a path drawn on the slice may run well in front of or behind it). Speed: streamlines by the speed "
    "of the flow. White: as the launcher drew them. The key is in the map's top-right corner";
const char* kSeedsTip =
    "Where path lines start. By mass: drawn in proportion to the density over the slice (each of count² equal shares "
    "of the mass gets one), so the lines follow where the matter is and where it goes. Even: on a jittered lattice "
    "over the map, as the launcher placed them (an empty void gets as many lines as a filament)";
}  // namespace

struct FlowPanel::Job {
    fl::Request req;
    std::string key, place;                // the whole request, and all of it but the slice's place
    fl::Progress prog;
    std::mutex m;
    std::string said = "computing";
    double t0 = 0;
};

FlowPanel::FlowPanel(QFormLayout* form, QWidget* owner) : QObject(owner), form_(form) {
    auto* row = new QHBoxLayout;
    mode_ = new QComboBox;
    for (const auto& m : kModes) mode_->addItem(m[0], m[1]);
    mode_->setToolTip(kFlowTip);
    row->addWidget(mode_);
    from_ = new QComboBox;
    from_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    from_->setMinimumContentsLength(10);
    from_->setToolTip(kFromTip);
    row->addWidget(from_, 1);
    count_ = new QSpinBox;
    count_->setRange(4, 64);
    count_->setValue(kDefaultCount);
    count_->setSuffix("/side");
    count_->setKeyboardTracking(false);
    count_->setToolTip(kCountTip);
    row->addWidget(count_);
    form->addRow("Flow lines", row);
    auto* row2 = new QHBoxLayout;
    colour_ = new QComboBox;
    colour_->addItem("across the slice", "across");
    colour_->addItem("speed", "speed");
    colour_->addItem("white", "white");
    colour_->setToolTip(kColourTip);
    row2->addWidget(colour_);
    seeds_ = new QComboBox;
    seeds_->addItem("seeds by mass", "mass");
    seeds_->addItem("seeds even", "area");
    seeds_->setToolTip(kSeedsTip);
    row2->addWidget(seeds_);
    row2->addStretch(1);
    form->addRow("Coloured", row2);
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
    connect(count_, qOverload<int>(&QSpinBox::valueChanged), this, again);
    connect(seeds_, qOverload<int>(&QComboBox::currentIndexChanged), this, again);
    connect(colour_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (changed) changed();                // the same lines, coloured anew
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
                                            {"flow_colour", colour_}, {"flow_seeds", seeds_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

// ------------------------------------------------------------------------------------------------- the menus
void FlowPanel::set_output(std::shared_ptr<const ex::OutputSet> o, const fl::Outputs& outputs) {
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
        from_->addItem(qs(fmt("%s z = %.2f", z > zo ? "from" : "to", z) + other), qs(b->root));
        from_->setItemData(from_->count() - 1, qs(b->root + ".*"), Qt::ToolTipRole);
    }
    int j = -1;
    if (z_pref_)
        for (int i = 0; i < from_->count() && j < 0; i++)
            for (const auto& b : chain_)
                if (b->root == ss(from_->itemData(i).toString()) && std::fabs(*b->redshift - *z_pref_) < 1e-3) j = i;
    if (j < 0 && from_->count()) j = 0;        // the earliest (the series runs earliest first)
    from_->setCurrentIndex(j);
    sync();
}

void FlowPanel::sync() {
    const std::string why = out_ ? fl::flow_why(out_.get()) : "no map shown";
    mode_->setEnabled(why.empty());
    mode_->setToolTip(why.empty() ? QString(kFlowTip) : qs("no flow lines: " + why));
    const std::string mode = ss(mode_->currentData().toString());
    const bool on = why.empty() && !mode.empty();
    from_->setEnabled(on && from_->count() > 0 && mode != "stream");
    count_->setEnabled(on);
    seeds_->setEnabled(on && mode == "path");
    colour_->setEnabled(on);
    // speed: streamlines only (a path line's colour is its distance from the slice)
    if (auto* m = qobject_cast<QStandardItemModel*>(colour_->model())) {
        QStandardItem* it = m->item(1);
        const bool sp = mode == "stream" || mode.empty();
        it->setFlags(sp ? it->flags() | Qt::ItemIsEnabled : it->flags() & ~Qt::ItemIsEnabled);
        it->setToolTip(sp ? QString() : "path lines and streaklines are coloured by their distance from the slice");
    }
    colour_->setItemText(0, mode == "stream" || mode.empty() ? "across the slice" : "distance from the slice");
    if (!(mode == "stream" || mode.empty()) && colour_->currentIndex() == 1) {
        const QSignalBlocker bl(colour_);      // speed chosen for streamlines: a path line's colour is its distance
        colour_->setCurrentIndex(0);
    }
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
    q.seeding = ss(seeds_->currentData().toString());
    q.half_width = 0;                          // particles: half a cell of the output shown
    q.progress = &j->prog;
    const std::string other = q.other ? q.other->root : "";
    j->place = fmt("%s|%s|%s|%d|%d,%d|%.9g,%.9g|%.9g,%.9g|%d|%s", mode.c_str(), out_->root.c_str(), other.c_str(),
                   q.axis, q.rest[0], q.rest[1], q.lo[0], q.lo[1], q.hi[0], q.hi[1], q.count,
                   mode == "path" ? q.seeding.c_str() : "");
    j->key = j->place + fmt("|%.9f", q.position);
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
            say("No particle paths: " + pwhy_ + ".");
        else if (mode != "stream" && !mode.empty() && !gap_.empty() && from_->count() == 0 && out_)
            say("No " + name + ": they run between two snapshots of one simulation, and " + gap_ + ".");
        return std::nullopt;
    }
    if (req->key != key_) {
        if (!key_.empty() && (!res_job_ || res_job_->place != req->place)) clear(true);   // another map's lines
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
            say("flow lines: " + error);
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
    say("flow lines: " + t + "…");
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

std::string FlowPanel::text(const fl::Result& r) const {
    const size_t n = r.lines.size();
    const std::string took = r.seconds >= 0.1 ? fmt("%.1f s", r.seconds) : std::string("under 0.1 s");
    bool one = true;
    for (const auto& g : r.grids) one = one && g == r.grids[0];
    const std::string src = one && !r.grids.empty() ? r.grids[0]
                            : r.mode == "particles"          ? "the snapshots' particle files"
                                                             : "the snapshots' velocity grids";
    if (r.mode == "stream") {
        const std::string at = r.z.empty() || !r.z[0] ? "" : fmt(" at z = %.2f", *r.z[0]);
        return fmt("%zu streamlines of the in-plane velocity", n) + at + ", from " + src + " · " + took;
    }
    const std::string what = r.mode == "path"        ? "path lines"
                             : r.mode == "particles" ? "particle paths (the slice's own particles, by ID)"
                                                     : "streaklines (released at the dots)";
    std::string moved;
    if (r.moved && std::isfinite(*r.moved)) {
        moved = fmt(" · median move %.1f Mpc in the plane", *r.moved);
        if (r.out_of_plane && *r.out_of_plane > 0) moved += fmt(", %.1f Mpc across it", *r.out_of_plane);
    }
    return fmt("%zu ", n) + what + fmt(", z = %.2f → %.2f through %d snapshots, from ", r.z[0].value_or(0.0),
                                       r.z.size() > 1 ? r.z[1].value_or(0.0) : 0.0, r.snapshots) +
           src + moved + " · " + took;
}

// ------------------------------------------------------------------------------------------------- the layer
// explore_flow's bands (the opacity along each line: a path line fades in towards its later end, a streakline out
// towards its oldest matter) crossed with the colour of each piece (the mean of its two ends' values)
std::optional<FlowLayer> FlowPanel::build() const {
    if (!res_ || !res_job_) return std::nullopt;
    const fl::Result& r = *res_;
    const fl::Pt lo = res_job_->req.lo, hi = res_job_->req.hi;
    FlowLayer L;
    // the colour: its values per point and the key's range
    std::string colour = ss(colour_->currentData().toString());
    if (colour == "speed" && r.mode != "stream") colour = "white";
    const std::vector<std::vector<double>>* vals = colour == "across" ? &r.across
                                                 : colour == "speed"  ? &r.speed
                                                                      : nullptr;
    if (vals && vals->size() != r.lines.size()) vals = nullptr;      // (a 2D run: nothing across it)
    double vlo = 0, vhi = 1;
    const std::array<uint8_t, 768>* lut = nullptr;
    if (vals) {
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
            const QString unit = stream ? "km/s" : "Mpc";
            auto num = [](double v) { return QString::number(v, 'g', 2); };
            if (colour == "across") {
                vlo = -top, vhi = top;
                lut = &ex::lut("coolwarm");
                L.key_lo = QString::fromUtf8("−") + num(top);
                L.key_hi = "+" + num(top) + " " + unit;
                L.key_label = stream ? QString::fromUtf8("velocity across the slice (+: along %1)")
                                           .arg(QChar("xyz"[res_job_->req.axis]))
                                     : QString::fromUtf8("distance from the slice (+: along %1)")
                                           .arg(QChar("xyz"[res_job_->req.axis]));
            } else {
                vlo = 0, vhi = top;
                lut = &ex::lut("viridis");
                L.key_lo = "0";
                L.key_hi = num(top) + " " + unit;
                L.key_label = "speed in the plane and across it";
            }
            L.key_lut = *lut;
        }
    }
    double a0 = 0.85, a1 = 0.85;
    if (r.mode == "path" || r.mode == "particles") a0 = 0.2, a1 = 1.0;
    else if (r.mode == "streak") a0 = 1.0, a1 = 0.3;
    const int nb = fl::kBands, nc = vals ? kColourBins : 1;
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
            if (vals) {
                const double x = v ? 0.5 * ((*v)[size_t(i)] + (*v)[size_t(i + 1)]) : 0.5 * (vlo + vhi);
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
    d["colour"] = ss(colour_->currentData().toString());
    d["seeds"] = ss(seeds_->currentData().toString());
    d["seeds_enabled"] = seeds_->isEnabled();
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
