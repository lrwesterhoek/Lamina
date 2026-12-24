#include "explore_flow_ui.h"
#include "wrap_row.h"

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

constexpr int kDefaultCount = 32;          // lines a side, any whole number from kMinCount to kMaxCount (Luuk 17 Dec)
constexpr int kMinCount = 1, kMaxCount = 128;
constexpr int kMaxParticleCount = 256;  // particle paths: each line one particle's track (Luuk 17 Dec); slow past 128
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
    "How many lines: seeds on a lattice of this many a side over the map (streaklines: half as many a side, at least "
    "3); for streamlines, their spacing. Any whole number from 1 to 128 (Page Up/Down step by 10). Path lines and "
    "particle paths take time in proportion to its square: twice as many a side take about four times as long. Lines "
    "closer than about two cells of the Flow resolution follow the same flow, so 128 a side pays off on a whole-box "
    "map or at a finer Flow resolution. Particle paths go up to 256 a side (65,536 particles), marked slow past 128";
const char* kColourTip =
    "The lines' colour. Across the slice: streamlines by the velocity through the slice there (blue into it, red out "
    "of it, along the axis the slice is cut across), path lines and streaklines by how far the matter is from the "
    "slice there (a path drawn on the slice may run well in front of or behind it). Speed: streamlines by the speed "
    "of the flow. White: as the launcher drew them. The key is in the map's top-right corner";
const char* kResTip =
    "How finely the flow lines read the velocity: each snapshot's velocity grid averaged to at most this many cells a "
    "side. The quick default is coarse but every snapshot fits in memory, so scrolling is quick. Finer follows "
    "narrower filaments but each snapshot is larger: a 1024³ velocity grid is 12.9 GB. At the grid's own cells each "
    "snapshot is read whole the first time only (about 13 s from the internal disk: its fastest speed sets the lines' "
    "steps); after that only the parts that the lines pass are read. Seeds by mass come from the quick grid's density. Particle paths use the particles, not "
    "these grids";
const char* kSeedsTip =
    "Where path lines start. By mass: drawn in proportion to the density over the slice (each of count² equal shares "
    "of the mass gets one), so the lines follow where the matter is and where it goes. Even: on a jittered lattice "
    "over the map, as the launcher placed them (an empty void gets as many lines as a filament)";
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
    mode_->setToolTip(kFlowTip);
    row->addWidget(mode_);
    from_ = new QComboBox;
    from_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    from_->setMinimumContentsLength(10);
    from_->setToolTip(kFromTip);
    row->addWidget(from_, 1);
    count_ = new QSpinBox;
    count_->setRange(kMinCount, kMaxCount);
    count_->setValue(kDefaultCount);
    count_->setSuffix("/side");
    count_->setKeyboardTracking(false);
    count_->setToolTip(kCountTip);
    row->addWidget(count_);
    form->addRow("Flow lines", row);
    auto* row2 = new WrapRow;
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
    form->addRow("Coloured", row2);
    auto* row3 = new QHBoxLayout;
    reso_ = new QComboBox;
    reso_->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    reso_->setToolTip(kResTip);
    row3->addWidget(reso_);
    row3->addStretch(1);
    form->addRow("Flow resolution", row3);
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
    connect(seeds_, qOverload<int>(&QComboBox::currentIndexChanged), this, again);
    connect(reso_, qOverload<int>(&QComboBox::activated), this, [this] {
        reso_pref_ = reso_->currentData().toLongLong();
    });
    connect(reso_, qOverload<int>(&QComboBox::currentIndexChanged), this, again);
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
                                            {"flow_colour", colour_}, {"flow_seeds", seeds_},
                                            {"flow_res", reso_}};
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
    // the flow resolutions: the quick default, then doubling up to the largest grid of the run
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
            const std::string cube = std::to_string(L) + (d3 ? "³" : "²");
            const double gb = out_ ? double(fl::flow_grid_bytes(out_, L)) / 1e9 : 0.0;
            std::string label, tip;
            if (L == quick) {
                label = cube + " · quick";
                tip = "The default: each snapshot's velocity averaged to at most " + cube + " cells (" +
                      fmt("%.2f GB", gb) + "), read once and kept";
            } else {
                const bool slow = gb > 4.0;
                const bool parts = out_ && fl::flow_in_place(out_, L);    // the grid's own cells, off its file
                label = cube + (L >= top ? " (the grid's own)" : "") + fmt(" · %.1f GB a snapshot", gb) +
                        (!slow ? " · slower" : parts ? " · slow the first time" : " · slow");
                tip = "Each snapshot's velocity at " + cube + " cells: " + fmt("%.1f GB", gb) +
                      " a snapshot, read from disk the first time (about 1 s per GB from the internal disk, longer "
                      "from an external one). " +
                      (parts ? "After that only the parts that the lines pass are read: a small share of the file for "
                               "each new slice."
                       : slow ? "Path lines and streaklines then hold two snapshots at a time and read them again "
                              "whenever the slice or the view changes; streamlines keep their one snapshot."
                            : "Every snapshot of a run is kept in memory, so the next slice is quick.");
            }
            reso_->addItem(qs(label), QVariant(qlonglong(L)));
            reso_->setItemData(reso_->count() - 1, qs(tip), Qt::ToolTipRole);
        }
        int k = 0;
        for (int i = 0; i < reso_->count(); i++)
            if (reso_->itemData(i).toLongLong() <= std::max<int64_t>(reso_pref_, quick)) k = i;
        reso_->setCurrentIndex(k);
    }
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
    const int top = mode == "particles" ? kMaxParticleCount : kMaxCount;
    if (count_->maximum() != top || count_->value() != std::min(count_pref_, top)) {
        const QSignalBlocker quiet(count_);    // the mode's change recomputes anyway
        count_->setMaximum(top);
        count_->setValue(std::min(count_pref_, top));
    }
    count_->setSuffix(count_->value() > kMaxCount ? "/side · slow" : "/side");
    seeds_->setEnabled(on && mode == "path");
    reso_->setEnabled(on && mode != "particles" && reso_->count() > 1);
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
    q.resolution = mode == "particles" || reso_->count() == 0 ? 0 : reso_->currentData().toLongLong();
    q.progress = &j->prog;
    const std::string other = q.other ? q.other->root : "";
    j->place = fmt("%s|%s|%s|%d|%d,%d|%.9g,%.9g|%.9g,%.9g|%d|%s|%lld", mode.c_str(), out_->root.c_str(), other.c_str(),
                   q.axis, q.rest[0], q.rest[1], q.lo[0], q.lo[1], q.hi[0], q.hi[1], q.count,
                   mode == "path" ? q.seeding.c_str() : "", (long long)q.resolution);
    j->key = j->place + fmt("|%.9f", q.position);
    j->kind = fmt("%s|%s|%s|%d|%d,%d|%d|%s|%lld", mode.c_str(), out_->root.c_str(), other.c_str(), q.axis, q.rest[0],
                  q.rest[1], q.count, mode == "path" ? q.seeding.c_str() : "", (long long)q.resolution);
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
    say("flow lines: " + t + "… " + fmt("%.0f s", now_s() - job_->t0));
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
        w += fmt(" z = %.2f–%.2f", *r.z[0], *r.z[1]);
    const int64_t at = res_job_ ? res_job_->req.resolution : 0;
    if (r.mode != "particles" && at > fl::settings().flow_n) w += fmt(" (%lld³ flow)", (long long)at);
    return w;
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
    // placed in the part of the plane on screen now (the last lines stay over a zoomed or moved view until its own
    // are made)
    fl::Pt lo = res_job_->req.lo, hi = res_job_->req.hi;
    if (geom_ && geom_->axis == res_job_->req.axis && geom_->rest == res_job_->req.rest) {
        lo = {geom_->lo[0], geom_->lo[1]};
        hi = {geom_->hi[0], geom_->hi[1]};
    }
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
    d["count_max"] = count_->maximum();
    d["count_suffix"] = ss(count_->suffix());
    d["resolution"] = reso_->count() ? int64_t(reso_->currentData().toLongLong()) : int64_t(0);
    d["resolution_enabled"] = reso_->isEnabled();
    json::array levels;
    for (int i = 0; i < reso_->count(); i++)
        levels.push_back(json::object{{"n", int64_t(reso_->itemData(i).toLongLong())}, {"text", ss(reso_->itemText(i))},
                                      {"tip", ss(reso_->itemData(i, Qt::ToolTipRole).toString())}});
    d["resolutions"] = levels;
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
