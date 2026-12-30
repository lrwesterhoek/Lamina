#include "explore_voids_ui.h"
#include "explore_rows.h"
#include "text.h"
#include "widgets.h"
#include "wrap_row.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QTimer>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <utility>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "../analysis/explore/explore_data.h"
#include "../analysis/base/json_get.h"
#include "../analysis/runs/machine.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/base/util.h"
#include "../memory_budget.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {
double now_s() { return double(QDateTime::currentMSecsSinceEpoch()) / 1000.0; }

constexpr double kSigmaMinCells = 2.0;      // the smallest smoothing offered: two cells of the shown grid
constexpr double kSearchAskS = 120.0;       // a search expected to take longer asks first
constexpr double kStepAheadS = 30.0;        // ... to take longer is not made ahead of the smoothing's next step
constexpr int64_t kStepAheadCells = 512;    // ... nor on a grid of more cells a side while none has been timed
constexpr double kManySmall = 170;          // the grid's side over the smoothing from which it finds many small voids
constexpr double kRestartAheadS = 10;       // a search ahead that is asked for: one this long may start again (ahead_lags)
constexpr int kMapFirstMs = 3000;           // the search of an output waits this long at most for its map
const char* kNotCompared = "not on a comparison";
constexpr int kSigmaPauseMs = 700;          // the arrows of the smoothing box: a search starts this long after

const char* const kVoidTip = "Click a void on the map for its details";
const char* const kSizeTip = "The radius of a sphere of the void's volume";
const char* const kDepthTip = "δ_min: the smoothed density contrast at the void's minimum";
}  // namespace

// The smoothing box: 0 is the standard smoothing; a real value at least two cells of the
// shown grid
class VoidSigmaBox : public QDoubleSpinBox {
public:
    double cell = 1.0, production = 10.0;
    int stepped = 0;                                          // the way, while stepBy sets a value
    void set_grid(double c, double prod) {
        cell = c, production = prod;
        setSingleStep(cell);
        const QString t = qs(fmt("standard (%.3g Mpc)", production));
        if (t == specialValueText()) return;
        setSpecialValueText(t);
        updateGeometry();
    }
    double smallest() const { return std::min(kSigmaMinCells * cell, production); }
    double step_from(double v, int way) const {               // one step further from v
        if (way > 0) return std::min(v <= 0 ? production : v + cell, maximum());
        return v - cell < smallest() - 1e-9 ? 0.0 : v - cell;
    }
    double shown(double v) const { return QString::number(v, 'f', decimals()).toDouble(); }      // ... as the box holds it
    void stepBy(int steps) override {
        double v = value();
        for (int i = 0; i < std::abs(steps); i++) v = step_from(v, steps);
        stepped = steps > 0 ? 1 : -1;
        setValue(v);
        stepped = 0;
    }
};

// The depth box: 0 is 'any' (Qt has a word for the smallest value only)
class VoidDepthBox : public QDoubleSpinBox {
    static QString any() { return "any"; }

public:
    QString textFromValue(double v) const override { return v < 0 ? QDoubleSpinBox::textFromValue(v) : any(); }
    double valueFromText(const QString& t) const override {
        return t.trimmed() == any() ? 0.0 : QDoubleSpinBox::valueFromText(t);
    }
    QValidator::State validate(QString& t, int& at) const override {
        const QString s = t.trimmed();
        if (s == any()) return QValidator::Acceptable;
        return !s.isEmpty() && any().startsWith(s) ? QValidator::Intermediate : QDoubleSpinBox::validate(t, at);
    }
};

VoidsPanel::VoidsPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir)
    : QObject(owner), owner_(owner), lamina_(std::move(lamina)), cache_dir_(std::move(cache_dir)), form_(form) {
    tick_ = new QCheckBox("Voids");
    tick_->setToolTip(kVoidTip);
    auto* row = new WrapRow;
    shape_ = new QComboBox;
    const auto item = [](QComboBox* box, const char* text, const char* data, const char* tip = nullptr) {
        box->addItem(QString::fromUtf8(text), data);
        if (tip) box->setItemData(box->count() - 1, QString::fromUtf8(tip), Qt::ToolTipRole);
    };
    item(shape_, "own shapes", "shape", "The basin around each centre, out to half its depth");
    item(shape_, "whole basins", "basin", "Wall to wall");
    item(shape_, "ellipsoids", "ellipsoid", "Axis ratios fitted around the centre, each void's own volume");
    row->addWidget(shape_, 1);
    form->addRow(tick_, row);
    row = new WrapRow;
    arrows_ = new QComboBox;
    item(arrows_, "none", "none");
    item(arrows_, "shape", "shape", "The axes of its ellipsoid");
    item(arrows_, "expansion", "expansion", "How its matter moves, seen from the void");
    row->addWidget(arrows_, 1);
    form->addRow("Void arrows", row);
    rows_.push_back(row);
    row = new WrapRow;
    shade_ = new QComboBox;
    item(shade_, "one colour", "none");
    item(shade_, "depth", "depth");
    item(shade_, "size", "size");
    item(shade_, "lowest wall", "wall", "Its density over the centre's");
    item(shade_, "surroundings", "around", "The mean contrast within three radii");
    item(shade_, "roundness", "round", "The shortest axis over the longest");
    item(shade_, "expansion", "flow", "The mean velocity divergence");
    row->addWidget(shade_, 1);
    form->addRow("Void shading", row);
    rows_.push_back(row);
    row = new WrapRow;
    row->addWidget(new QLabel("Smoothing"));
    row->join();
    sigma_ = new VoidSigmaBox;
    sigma_->setRange(0.0, 50.0);
    sigma_->setDecimals(3);
    sigma_->setSuffix(" Mpc");
    sigma_->setSpecialValueText("standard");
    sigma_->setToolTip("At least two grid cells");
    sigma_->setKeyboardTracking(false);
    row->addWidget(sigma_);
    density_ = new QPushButton("Show the smoothed density");
    density_->setToolTip("The field the voids are found in");
    density_->hide();
    row->addWidget(density_);
    form->addRow("", row);
    rows_.push_back(row);
    note_ = new QLabel;
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    form->addRow("", note_);
    auto* srow = new WrapRow;
    srow->addWidget(new QLabel("R from"));
    srow->join();
    rmin_ = new QDoubleSpinBox;
    rmax_ = new QDoubleSpinBox;
    for (auto* w : {rmin_, rmax_}) {
        w->setRange(0.0, 1000.0);
        w->setDecimals(1);
        w->setSingleStep(1.0);
        w->setSuffix(" Mpc");
        w->setSpecialValueText("any");
        w->setToolTip(kSizeTip);
        w->setKeyboardTracking(false);
    }
    srow->addWidget(rmin_);
    srow->addWidget(new QLabel("to"));
    srow->join();
    srow->addWidget(rmax_);
    form->addRow("Sizes", srow);
    rows_.push_back(srow);
    srow = new WrapRow;                   // (the depth and the count on a row of their own)
    srow->addWidget(new QLabel(QString::fromUtf8("δ_min ≤")));
    srow->join();
    depth_ = new VoidDepthBox;
    depth_->setRange(-1.0, 0.0);
    depth_->setDecimals(2);
    depth_->setSingleStep(0.05);
    depth_->setValue(0.0);
    depth_->setToolTip(kDepthTip);
    depth_->setKeyboardTracking(false);
    srow->addWidget(depth_);
    count_ = new QLabel;
    count_->setStyleSheet("color: gray");
    srow->addWidget(count_);
    form->addRow("Depth", srow);
    rows_.push_back(srow);
    info_ = new QLabel;
    info_->setWordWrap(true);
    info_->setTextFormat(Qt::RichText);
    info_->setStyleSheet("color: gray");
    form->addRow("", info_);
    form->setRowVisible(note_, false);
    show_picked();

    tick_timer_ = new QTimer(this);
    tick_timer_->setInterval(1000);
    connect(tick_timer_, &QTimer::timeout, this, [this] { note(); });
    map_wait_ = new QTimer(this);
    map_wait_->setSingleShot(true);
    connect(map_wait_, &QTimer::timeout, this, [this] {
        if (std::exchange(map_first_, false)) request();
        note();
    });
    searcher_ = new OverlaySearcher(this);
    searcher_->ended = [this](const std::shared_ptr<OverlaySearch>& s) { ended(s); };
    pause_ = new QTimer(this);
    pause_->setSingleShot(true);
    pause_->setInterval(kSigmaPauseMs);
    connect(pause_, &QTimer::timeout, this, [this] { sigma_commit(); });

    auto redraw = [this] {
        drop_hidden();
        count_note();
        if (changed) changed();
    };
    connect(tick_, &QCheckBox::toggled, this, [this, redraw](bool on) {
        if (on) {
            try_again();
        } else if (!wanted_) {
            refused_.clear();
            queue_.clear();
            unpick();
            forget_tables();
        }
        show_rows();
        note();
        redraw();
    });
    for (QComboBox* w : {shape_, arrows_, shade_}) connect(w, qOverload<int>(&QComboBox::currentIndexChanged), this, redraw);
    basins_.made = redraw;
    for (QDoubleSpinBox* w : {rmin_, rmax_, static_cast<QDoubleSpinBox*>(depth_)})
        connect(w, qOverload<double>(&QDoubleSpinBox::valueChanged), this, redraw);
    connect(sigma_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        sigma_way_ = sigma_->stepped;
        if (sigma_->stepped) {
            pause_->start();
            return;
        }
        pause_->stop();
        sigma_commit();
    });
    connect(density_, &QPushButton::clicked, this, [this] {
        const Entry* e = entry();
        if (e && e->what && show_density) show_density(e->what->sigma);
    });
    sync();
}

VoidsPanel::~VoidsPanel() = default;

QWidget* VoidsPanel::widget(const std::string& name) const {
    if (name == "voids") return tick_;
    if (name == "void_shape") return shape_;
    if (name == "void_arrows") return arrows_;
    if (name == "void_shade") return shade_;
    if (name == "void_sigma") return sigma_;
    if (name == "void_rmin") return rmin_;
    if (name == "void_rmax") return rmax_;
    if (name == "void_depth") return depth_;
    if (name == "void_density") return density_;
    return nullptr;
}

std::string VoidsPanel::key_of(const ex::OutputSet& o, double sigma) const {
    const ex::FieldFile* f = o.file("density");
    std::string stamp = "?";
    std::error_code ec;
    if (f) {
        const auto t = std::filesystem::last_write_time(f->path, ec);
        if (!ec) stamp = std::to_string(static_cast<long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()));
    }
    char s[64];
    std::snprintf(s, sizeof s, "%.6f", sigma);
    return o.root + "|" + std::to_string(o.n) + "|" + stamp + "|" + s;
}

const VoidsPanel::Entry* VoidsPanel::entry() const {
    if (!out_ || compared_ || !on() || !ex::voids_applicable(out_.get()).empty()) return nullptr;
    return finds_.get(key_of(*out_, sigma_now_));
}

bool VoidsPanel::on() const { return wanted_ || tick_->isChecked(); }

bool VoidsPanel::ticked() const { return tick_->isChecked(); }

bool VoidsPanel::needed(Needs by) const { return (wanted_ & by) || tick_->isChecked(); }

void VoidsPanel::want(bool on, Needs by) {
    if (on == bool(wanted_ & by)) return;
    wanted_ ^= by;
    if (on) try_again();
    else if (!this->on()) unpick();
    note();
}

void VoidsPanel::try_again() {
    refused_.clear();
    finds_.forget_errors();
    basins_.try_again();
    request();
}

bool VoidsPanel::stopped() const {
    const Entry* e = entry();
    return on() && out_ && why_not().empty() && (!refused_.empty() || (e && !e->what));
}

void VoidsPanel::unpick() {
    picked_.reset();
    show_picked();
}

bool VoidsPanel::searching() const { return map_first_ || finds_.waited_for(); }

void VoidsPanel::set_output(std::shared_ptr<ex::OutputSet> o) {
    const bool same = out_ && o && out_->root == o->root;
    out_ = std::move(o);
    refused_.clear();
    if (!same) {
        finds_.another_map();
        picked_.reset();
        show_picked();
        forget_tables();
    }
    sync();
    map_first_ = false;
    map_wait_->stop();
    const std::string key = out_ ? key_of(*out_, sigma_now_) : std::string();
    if (on() && out_ && !compared_ && ex::voids_applicable(out_.get()).empty() && !finds_.has(key)) {
        if (finds_.key() == key || !map_coming || !map_coming()) {
            request();
        } else {                                // (the map's own reads first: layer() follows it)
            if (finds_.going() && !search_queued_) stop();
            map_first_ = true;
            t0_ = now_s();
            est_ = ex::search_time(out_->n, cells_of(*out_, sigma_now_));
            tick_timer_->start();
            map_wait_->start(kMapFirstMs);
        }
    }
    note();
    count_note();
}

void VoidsPanel::set_compared(bool on) {
    if (compared_ == on) return;
    compared_ = on;
    unpick();
    sync();
    if (this->on()) request();
    note();
    count_note();
}

std::string VoidsPanel::why_not() const {
    const std::string why = ex::voids_applicable(out_.get());
    return why.empty() && compared_ ? kNotCompared : why;
}

// the options of voids that are not drawn: none; where they cannot be drawn: greyed
void VoidsPanel::show_rows() {
    const bool on = tick_->isChecked();
    const std::string why = why_not();
    set_use(shape_, on, on ? why : "");
    for (QWidget* w : {static_cast<QWidget*>(arrows_), static_cast<QWidget*>(shade_), static_cast<QWidget*>(sigma_), static_cast<QWidget*>(rmin_), static_cast<QWidget*>(rmax_),
                       static_cast<QWidget*>(depth_)})
        set_use(w, true, why);
    for (QLayout* r : rows_) form_->setRowVisible(r, on);
}

void VoidsPanel::sync() {
    const std::string why = why_not();
    tick_->setEnabled(why.empty());
    tick_->setToolTip(why.empty() ? QString(kVoidTip) : qs("No voids: " + why));
    show_rows();
    if (!why.empty() || !out_) return;
    const double cell = out_->length()[0] / double(out_->n);
    const Entry* prod = finds_.get(key_of(*out_, 0.0));
    // (as its catalogue says, which writes a smoothing under one cell as one cell)
    const double production = prod && prod->what && prod->what->sigma > 1.000001 * cell
                                  ? prod->what->sigma
                                  : ex::standard_sigma(*out_);
    sigma_->set_grid(cell, production);
    const double v = sigma_->value();
    if (v > 0 && v < sigma_->smallest() - 1e-9) {
        const QSignalBlocker b(sigma_);
        sigma_->setValue(sigma_->smallest());
        sigma_now_ = sigma_->value();
    }
}

void VoidsPanel::sigma_commit() {
    pause_->stop();
    double v = sigma_->value();
    if (v > 0 && v < sigma_->smallest() - 1e-9) {
        const QSignalBlocker b(sigma_);
        sigma_->setValue(sigma_->smallest());
        v = sigma_->value();
    }
    if (std::fabs(v - sigma_now_) < 1e-9) return;
    refused_.clear();
    sigma_back_ = sigma_now_;
    sigma_now_ = v;
    finds_.another_map();
    unpick();
    forget_tables();
    if (on()) request();
    note();
    count_note();
    if (changed) changed();
}

std::function<bool(const std::string&, const std::string&)> heavy_ok_test_answer;

bool heavy_ok(QWidget* owner, const std::string& title, std::optional<double> need_gb,
              const std::function<bool(const std::string&, const std::string&)>& confirm) {
    const MemoryNow now = memory_now_with_runs();
    return now.run.empty() || memory_question(owner, title, need_gb, now, confirm).empty();
}

bool ahead_lags(double whole_s, double since_s) {
    // (on a lower priority with four threads at most: about twice as long, less where there are no more cores)
    const double takes = (std::thread::hardware_concurrency() > 4 ? 2.0 : 1.5) * whole_s;
    return whole_s >= kRestartAheadS && takes - since_s > whole_s;
}

std::string preset_words(std::string row) {
    if (const size_t at = row.find(": tick"); at != std::string::npos) row = row.substr(0, at) + ": choose the preset again";
    return row;
}

void VoidsPanel::request() {
    if (!out_ || compared_) return;
    request_for(out_, false);
}

double VoidsPanel::cells_of(const ex::OutputSet& o, double sigma) const {
    return (sigma > 0 ? sigma : ex::standard_sigma(o)) / (o.length()[0] / double(o.n));
}

void VoidsPanel::request_for(std::shared_ptr<const ex::OutputSet> op, bool queued) {
    if (!op || !on() || !ex::voids_applicable(op.get()).empty()) return;
    const ex::OutputSet& o = *op;
    const double sigma = sigma_now_;
    const std::string key = key_of(o, sigma);
    if (finds_.has(key)) return;
    if (finds_.ahead()) {               // a search ahead running: now asked for, or in the way of the one asked
        // (a long one started again at the normal priority where that ends sooner: on macOS its class cannot be raised)
        if (finds_.key() == key && !ahead_lags(est_ ? est_->seconds : 2 * kRestartAheadS, now_s() - t0_)) {
            finds_.ask_for_it();
            search_queued_ = queued;
            tick_timer_->start();
            if (asked) asked();
            note();
            return;
        }
        stop();
    }
    if (finds_.key() == key) return;
    if (finds_.going()) {
        if (queued) {                   // a grid panel's: after the search running
            for (const auto& w : queue_)
                if (key_of(*w, sigma_now_) == key) return;
            queue_.push_back(op);
            return;
        }
        if (search_queued_ && search_out_) queue_.insert(queue_.begin(), search_out_);   // a grid panel's search stopped
                                                                                         // for the map's: it comes back
    }
    const double cells = cells_of(o, sigma);
    if (sigma > 0 && !queued) {
        const auto t = ex::search_time(o.n, cells);
        const bool many = double(o.n) / cells > kManySmall;
        if (t ? t->seconds > kSearchAskS : many) {
            const std::string b = fmt("Finding the voids at %.3g Mpc ", sigma) + (t ? "takes " + times::about(*t) : "") +
                                  (t && many ? " and " : "") + (many ? "gives thousands of small ones" : "") + ". Start?";
            asking_ = true;
            const bool ok = confirm ? confirm(b) : question(owner_, "Find the voids", qs(b), "Start", Return::yes);
            asking_ = false;
            if (!ok) {          // declined: the box and the committed smoothing back to the value before
                const double back = std::fabs(sigma_back_ - sigma_now_) > 1e-9 ? sigma_back_ : 0.0;
                const std::string r = fmt("Smoothing back to %.3g Mpc", back > 0 ? back : sigma_->production);
                {
                    const QSignalBlocker bl(sigma_);
                    sigma_->setValue(back);
                }
                sigma_now_ = sigma_->value();
                sigma_back_ = 0;
                refused_ = r;
                request();
                return;
            }
        }
    }
    stop();
    if (!o.file("density")) return;
    start_search(op, key, queued, sigma);
}

void VoidsPanel::start_search(std::shared_ptr<const ex::OutputSet> op, const std::string& key, bool queued, double sigma,
                              bool agreed) {
    const ex::OutputSet& o = *op;
    const double cells = cells_of(o, sigma);
    auto s = std::make_shared<OverlaySearch>();
    s->command = "voids";
    s->argv = {lamina_, "voids", o.file("density")->path, "--json"};
    if (sigma > 0) s->argv.insert(s->argv.end(), {"--smooth-mpc", ss(QString::number(sigma, 'g', 17))});
    s->argv.insert(s->argv.end(), {"--cache-dir", cache_dir_});
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("LAMINA_SMOOTH_MPC");          // the smoothing is the --smooth-mpc, never the shell's
    env.remove("CLICOLOR_FORCE");
    if (!o.sim.empty()) env.insert("LAMINA_SIM", qs(o.sim));
    env.insert("LAMINA_DATA_ROOT", qs(std::filesystem::path(o.dir).parent_path().parent_path().generic_string()));
    if (finds_.ahead()) env.insert("LAMINA_BACKGROUND", "1");         // (a few threads on a lower priority, util.h)
    for (const QString& e : env.toStringList()) s->env.push_back(ss(e));
    s->need_gb = ex::void_build_gb(o.n, cells);
    s->ahead = finds_.ahead();
    s->agreed = agreed;
    auto e = std::make_shared<Entry>();
    s->read = [e, op](const std::string& line) {              // (on the search's thread)
        try {
            const auto c = std::make_shared<ex::VoidCatalogue>(ex::read_catalogue(lamina::parse_json(line).as_object()));
            ex::presets::add_largest(*c);
            e->what = c;
        } catch (const std::exception&) {
            throw std::runtime_error(ex::kUnreadable);
        }
        e->bytes = 2.0 * double(line.size());
        const std::string why = ex::frame_mismatch(*e->what, *op);
        if (!why.empty()) throw std::runtime_error(why);
    };
    const bool waited_for = finds_.begin(s, key, e);
    search_out_ = op;
    search_sigma_ = sigma;
    search_queued_ = queued;
    if (!agreed) {
        t0_ = now_s();
        est_ = ex::search_time(o.n, cells);
    }
    if (waited_for) {
        if (asked) asked();
        tick_timer_->start();
    }
    searcher_->start(std::move(s));
    if (waited_for) note();                   // (one ahead is said once it is asked for)
}

// the shown output's catalogue at the committed smoothing found while the voids are
// not ticked, so that ticking them draws at once (lamina voids keeps it on disk too); while they are ticked, that of the
// next smoothing the way it was last stepped (a short search only) and of the output the next step of the Redshift menu
// shows. On a lower priority, only when nothing else searches, no DTFE run is going, it fits the free memory with room to
// spare and is not a long search.
bool VoidsPanel::ahead(std::shared_ptr<const ex::OutputSet> next) {
    if (compared_ || asking_ || Env::flag("LAMINA_NO_OVERLAYS_AHEAD")) return false;
    struct Want {
        std::shared_ptr<const ex::OutputSet> o;
        double sigma;
        std::string key;
    };
    std::vector<Want> wanted;
    const auto add = [&](std::shared_ptr<const ex::OutputSet> o, double sigma, bool step) {
        if (!o || !ex::voids_applicable(o.get()).empty() || !o->file("density")) return;
        const double cells = cells_of(*o, sigma);
        const bool many = double(o->n) / cells > kManySmall;
        auto t = ex::search_time(o->n, cells);
        if (step && !t) t = ex::search_time(o->n, 8);        // (times are kept for each whole number of cells below 8)
        if (step ? many || (t ? t->seconds > kStepAheadS : o->n > kStepAheadCells) : t ? t->seconds > kSearchAskS : o->n > 1024 || many) return;
        std::string key = key_of(*o, sigma);
        wanted.push_back({std::move(o), sigma, std::move(key)});
    };
    if (!tick_->isChecked()) {
        add(out_, sigma_now_, false);
    } else {
        if (const double s = sigma_way_ ? sigma_->shown(sigma_->step_from(sigma_now_, sigma_way_)) : sigma_now_; s != sigma_now_)
            add(out_, s, true);
        add(std::move(next), sigma_now_, false);
    }
    return finds_.look_ahead(wanted, [this] { stop(); }, [this](const Want& w) { start_search(w.o, w.key, false, w.sigma); });
}

void VoidsPanel::next() {
    while (!finds_.going() && !queue_.empty() && tick_->isChecked()) {
        auto o = queue_.front();
        queue_.erase(queue_.begin());
        if (!finds_.has(key_of(*o, sigma_now_))) request_for(o, true);
    }
}

std::shared_ptr<const VoidLook> VoidsPanel::panel_look(std::shared_ptr<const ex::OutputSet> o) {
    if (!o || !tick_->isChecked() || !ex::voids_applicable(o.get()).empty()) return nullptr;
    const std::string key = key_of(*o, sigma_now_);
    const Entry* e = finds_.show(key);
    if (!e) request_for(o, true);
    return e && e->what ? look_of(o, key, e->what) : nullptr;
}

void VoidsPanel::stop_search() {
    const bool mine = map_first_ || (finds_.going() && out_ && finds_.key() == key_of(*out_, sigma_now_));
    queue_.clear();
    stop();
    if (mine) refused_ = "Stopped for the job: tick Voids again to find them";
    note();
}

void VoidsPanel::stop_ahead(bool memory) {
    if (!finds_.ahead()) return;
    if (memory) finds_.put_off();
    stop();
}

void VoidsPanel::stop() {
    map_first_ = false;
    map_wait_->stop();
    tick_timer_->stop();
    search_out_.reset();
    finds_.stop();
}

void VoidsPanel::ended(const std::shared_ptr<OverlaySearch>& s) {
    const std::string key = finds_.key();
    const auto o = search_out_;
    if (!finds_.over(s, [&] { return memory_question(owner_, "Find the voids", s->need_gb, s->memory, confirm_heavy); },
                     [&](bool agreed) { start_search(o, key, search_queued_, search_sigma_, agreed); }))
        return;
    const bool quiet = finds_.ahead();        // a search ahead: kept, said nowhere
    finds_.finish();
    stop();
    if (s->end == OverlaySearch::End::memory_short) {        // the grid's panels waiting: not asked one by one
        for (const auto& w : queue_) finds_.keep(key_of(*w, sigma_now_), Entry{nullptr, s->error});
        queue_.clear();
        note();
        if (changed) changed();
        return;
    }
    if (s->end == OverlaySearch::End::read && key.size() > 9 && key.substr(key.size() - 9) == "|0.000000")
        sync();                               // production: now known in Mpc
    note();
    count_note();
    if (changed && !quiet) changed();
    request();          // (the output or smoothing changed while it ran)
    next();             // a grid panel's catalogue waiting
    if (quiet && ahead_done) ahead_done();
}

VoidLook::As VoidsPanel::as() const {
    const QString s = shape_->currentData().toString();
    return s == "basin" ? VoidLook::As::basin : s == "ellipsoid" ? VoidLook::As::ellipsoid : VoidLook::As::shape;
}

std::string VoidsPanel::sizes() const {
    return ss(shape_->currentData().toString()) + fmt("|%.9g|%.9g|%.9g", rmin_->value(), rmax_->value(), depth_->value());
}

std::shared_ptr<const VoidLook> VoidsPanel::look_of(const std::shared_ptr<const ex::OutputSet>& o, const std::string& key,
                                                    const std::shared_ptr<const ex::VoidCatalogue>& c, VoidBasins::Have* have) const {
    using By = VoidLook::By;
    static const std::map<QString, By> kBy{{"depth", By::depth}, {"size", By::size}, {"wall", By::wall}, {"around", By::around}, {"round", By::round}, {"flow", By::flow}};
    VoidLook v;
    v.cat = c, v.as = as();
    if (const auto it = kBy.find(shade_->currentData().toString()); it != kBy.end()) v.by = it->second;
    const QString arrows = arrows_->currentData().toString();
    v.arrows = arrows == "shape" ? VoidLook::Arrows::axes : arrows == "expansion" ? VoidLook::Arrows::flow : VoidLook::Arrows::none;
    const bool moves = v.arrows == VoidLook::Arrows::flow || v.by == By::flow;
    const VoidBasins::Have h = basins_.of(key, o, sigma_now_ > 0 ? sigma_now_ : ex::standard_sigma(*o), c, moves);
    v.shapes = h.shapes, v.flow = h.flow, v.coming = !h.shapes && !h.coming.empty();
    if (!h.shapes && !v.coming) v.as = VoidLook::As::ellipsoid;                 // (they cannot be had)
    if (have) *have = h;
    const std::string as_drawn = key + "|" + std::to_string(int(v.as)) + "|" + std::to_string(int(v.by)) + "|" + std::to_string(int(v.arrows)) + (v.coming ? "|coming" : "") + sizes() + "|" +
                                 std::to_string(reinterpret_cast<uintptr_t>(v.shapes.get())) + "|" + std::to_string(reinterpret_cast<uintptr_t>(v.flow.get()));
    for (const Looked& l : looks_)
        if (l.key == as_drawn && l.cat == c) return l.look;
    v.rows = ex::void_rows(drawable(v), void_sizes(*c, v.shapes.get(), v.as), rmin_->value(), rmax_->value());
    if (const double depth = depth_->value(); depth < 0) std::erase_if(v.rows, [&](int64_t k) { return !(c->delta[size_t(k)] <= depth); });      // only voids at least this deep
    v.prepare();
    looks_.insert(looks_.begin(), {as_drawn, c, std::make_shared<const VoidLook>(std::move(v))});
    if (looks_.size() > 16) looks_.pop_back();
    std::erase_if(looks_, [&](const Looked& l) { return l.look->shapes && !basins_.has(l.look->shapes.get()); });       // (they hold the shapes)
    return looks_.front().look;
}

int64_t VoidsPanel::let_go() {
    const std::string shown = shown_key();
    std::erase_if(looks_, [&](const Looked& l) { return shown.empty() || !l.key.starts_with(shown + "|"); });
    return finds_.let_go() + basins_.let_go(shown);
}

// (the panels of a grid show other outputs, at the same smoothing; a preset's own go with it)
void VoidsPanel::forget_tables() {
    const std::string shown = on() ? shown_key() : "", smoothing = shown.substr(std::min(shown.size(), shown.rfind('|')));
    const bool map = !map_coming || map_coming();
    basins_.forget_but([&](const std::string& key) { return key.starts_with("each|") || (!shown.empty() && (map ? key == shown : key.ends_with(smoothing))); });
}

std::shared_ptr<const VoidLook> VoidsPanel::look() const {
    const Entry* e = entry();
    return e && e->what ? look_of(out_, key_of(*out_, sigma_now_), e->what) : nullptr;
}

VoidBasins::Have VoidsPanel::own_shapes() {
    const Entry* e = entry();
    return e && e->what ? basins_.of(key_of(*out_, sigma_now_), out_, sigma(), e->what, false) : VoidBasins::Have{};
}

std::shared_ptr<const VoidLook> VoidsPanel::one_look(int64_t row) {
    const Entry* e = entry();
    if (!e || !e->what || row < 0 || row >= int64_t(e->what->size())) return nullptr;
    const VoidBasins::Have h = own_shapes();
    if (!h.shapes && !h.coming.empty()) return nullptr;
    VoidLook v;
    const bool own = h.shapes && h.shapes->has(row);
    v.cat = e->what, v.shapes = own ? h.shapes : nullptr, v.rows = {row}, v.chosen = row;
    v.as = own ? VoidLook::As::shape : VoidLook::As::ellipsoid;
    v.prepare();
    return std::make_shared<const VoidLook>(std::move(v));
}

namespace {
bool same_place(const SliceGeom& a, const SliceGeom& b) {
    return a.axis == b.axis && a.position == b.position && a.rest == b.rest && a.lo == b.lo && a.hi == b.hi && a.n0 == b.n0 && a.n1 == b.n1 && a.half == b.half;
}
}  // namespace

std::optional<VoidLayer> VoidsPanel::layer(const SliceGeom& g, bool light) {
    if (map_first_) map_wait_->start(0);       // the output's map is drawn: its search now
    const bool here = geom_ && same_place(*geom_, g) && drawn_light_ == light;
    geom_ = g, drawn_light_ = light;
    shown_w_ = int64_t(std::max(g.n0, g.n1));
    const Entry* e = entry();
    if (e) finds_.show(key_of(*out_, sigma_now_));
    std::optional<VoidLayer> out;
    const auto now = e && e->what && !g.compared && !hidden_ ? look() : nullptr;
    if (!now) shown_ = {};
    else if (now != drawn_ || !here) shown_ = voids_on(*now, g, light);       // (a slice's cuts take some ms: not made again)
    drawn_ = now;
    if (now && tick_->isChecked()) {           // (else a preset's: a click finds them, none is drawn)
        const ex::VoidCatalogue& c = *now->cat;
        VoidLayer L = shown_.layer;
        if (auto x = ex::extrema_items(c, g.field, g.axis, g.position, g.rest, g.lo, g.hi, g.n0, g.n1, g.half, c.periodic)) {
            for (const auto& k : x->regions) L.regions.push_back({k.x, k.y, k.rx, k.ry});
            for (const auto& m : x->points) L.points.push_back({m.x, m.y, m.own});
        }
        out = std::move(L);
    }
    note();
    return out;
}

std::optional<int64_t> VoidsPanel::pick(double x, double y) const {
    if (!geom_ || !drawn_) return std::nullopt;
    return shown_.at(x, y, std::max(3.0, 0.012 * double(shown_w_)));
}

std::string VoidsPanel::hover_text(double x, double y) const {
    auto k = pick(x, y);                       // the hit test first: the catalogue's key stats the density file
    return k ? info(*k, true) : std::string{};
}

bool VoidsPanel::click(double x, double y) {
    const Entry* e = entry();
    if (!e || !e->what || hidden_) return false;
    auto k = pick(x, y);
    const auto now = picked_row();
    if (k && k != now) pick_row(*k);
    else if (picked_ && !(wanted_ & map)) unpick();              // (once more on it, or beside them all; a map about one void keeps it)
    return k.has_value();
}

namespace {
std::pair<std::string, double> size_of(const VoidLook& v, int64_t k) {
    return {size_name(v), v.radius[size_t(k)]};
}
}  // namespace

std::string VoidsPanel::line() const {
    const auto row = picked_row();
    const auto v = row ? look() : nullptr;
    return v ? ex::void_line(*v->cat, *row, {size_of(*v, *row)}) : "";
}

std::optional<std::array<double, 3>> VoidsPanel::picked_centre() const {
    const auto row = picked_row();
    const Entry* e = row ? entry() : nullptr;
    return e && e->what ? std::optional(e->what->centres[size_t(*row)]) : std::nullopt;
}

std::optional<VoidMark> VoidsPanel::mark() const {
    const auto row = picked_row();
    if (!row) return std::nullopt;
    VoidMark m;
    m.text = QString::number(*row);
    m.over = chosen_void(shown_.layer, *row);
    for (const auto& k : shown_.marks)
        if (k.k == *row) m.over.marks.push_back({k.x, k.y, k.own});
    return m;
}

void VoidsPanel::drop_hidden() {
    if (((wanted_ & map) && !tick_->isChecked()) || (about_one && about_one())) return;         // (a map about one void keeps it)
    const auto row = picked_row();
    const auto v = row ? look() : nullptr;
    if (v && std::find(v->rows.begin(), v->rows.end(), *row) == v->rows.end()) unpick();
}

// the chosen void's details
void VoidsPanel::show_picked() {
    const Entry* e = picked_ ? entry() : nullptr;
    const bool any = e && e->what;
    info_->setText(any ? qs(info(picked_->second, false)) : QString());
    form_->setRowVisible(info_, any);
    if (picked) picked();
}

void VoidsPanel::density_button() {
    const Entry* e = tick_->isChecked() ? entry() : nullptr;          // (its row is shown with the tick only)
    const auto why = e && e->what && !e->what->centres.empty() && density_state ? density_state(e->what->sigma) : std::nullopt;
    density_->setVisible(why.has_value());
    if (why) set_use(density_, true, *why);
}

std::shared_ptr<const ex::VoidCatalogue> VoidsPanel::shown_catalogue() const {
    const Entry* e = entry();
    return e ? e->what : nullptr;
}

std::string VoidsPanel::shown_key() const { return out_ ? key_of(*out_, sigma_now_) : std::string{}; }

std::vector<int64_t> VoidsPanel::shown_rows() const {
    const auto v = look();
    return v ? v->rows : std::vector<int64_t>{};
}

void VoidsPanel::restore_old(const json::object& d) {
    const std::string s = jget::str(d, "void_shape");
    if (s == "both") shape_->setCurrentIndex(shape_->findData("ellipsoid"));
    if (s == "sphere" || s == "largest" || s == "radii") shape_->setCurrentIndex(shape_->findData("shape"));
}

std::optional<int64_t> VoidsPanel::picked_row() const {
    if (!picked_ || !out_ || picked_->first != key_of(*out_, sigma_now_)) return std::nullopt;
    return picked_->second;
}

void VoidsPanel::pick_row(int64_t row) {
    const Entry* e = entry();
    if (!e || !e->what || row < 0 || row >= int64_t(e->what->size())) return;
    picked_ = {key_of(*out_, sigma_now_), row};
    show_picked();
}

std::string VoidsPanel::info(int64_t row, bool short_text) const {
    const Entry* e = entry();
    if (!e || !e->what || row < 0 || row >= int64_t(e->what->size())) return {};
    const auto v = look();
    const auto [name, r] = size_of(*v, row);
    const size_t k = size_t(row);
    if (short_text) {
        std::string t = "void " + std::to_string(row) + ": " + name + " " + (std::isfinite(r) ? fmt("%.2f", r) + " Mpc" : "none") + ", " + ex::depth_text(e->what->delta[k]);
        if (v->by != VoidLook::By::none && v->by != VoidLook::By::depth && v->by != VoidLook::By::size && std::isfinite(v->value[k]))
            t += ", " + v->scale.label + " " + fmt("%.3g", v->value[k]);
        return t;
    }
    std::string t = ex::void_info(*e->what, row);
    if (v->shapes && v->shapes->has(row)) {
        const auto& s = *v->shapes;
        t += "<br>own shape: R " + fmt("%.2f", s.radius[k]) + " Mpc · whole basin " + fmt("%.2f", s.whole[k]) + " Mpc";
        if (std::isfinite(s.wall[k])) t += " · lowest wall " + fmt("%.3g", s.wall[k]) + " × centre";
        if (std::isfinite(s.around[k])) t += " · mean δ within 3 R " + fmt("%.2f", s.around[k]);
    }
    if (v->flow && k < v->flow->size() && std::isfinite((*v->flow)[k][0])) {
        const auto w = ex::shapes::principal((*v->flow)[k]).first;
        t += "<br>expands at " + fmt("%.0f, %.0f, %.0f", w[2], w[1], w[0]) + " km/s/Mpc along its axes";
    }
    return t;
}

void VoidsPanel::count_note() {
    const auto v = look();
    if (!v) {
        count_->clear();
        return;
    }
    const auto base = drawable(*v);
    const int64_t n = std::count(base.begin(), base.end(), true), kept = int64_t(v->rows.size());
    count_->setText(qs((kept == n ? "" : std::to_string(kept) + " of ") + std::to_string(n) + (n == 1 ? " void" : " voids")));
}

std::string VoidsPanel::state_text() const {
    if (!on()) return "no voids: tick Voids under Overlays";
    const std::string why = why_not();
    if (!why.empty()) return "no voids: " + why;
    const Entry* e = entry();
    if (!e) return refused_.empty() ? "finding the voids…" : refused_;
    if (!e->what) return "no voids: " + e->error;
    const auto v = look();
    if (!v->rows.empty()) return "";
    const auto base = drawable(*v);
    return std::find(base.begin(), base.end(), true) == base.end() ? "no voids at this smoothing"
                                                                   : "no voids of this size and depth";
}

std::string VoidsPanel::search_text() const {
    return searching() ? fmt("Finding the voids: %.0f s ", now_s() - t0_) + (est_ ? "of " + times::about(*est_) : "so far") : "";
}

void VoidsPanel::note() {
    std::string t;
    if (tick_->isChecked() && out_ && why_not().empty()) {
        if (searching()) {
            t = search_text();
        } else if (const Entry* e = entry()) {
            if (!e->what) t = "No voids: " + e->error;
            else {
                const ex::VoidCatalogue& c = *e->what;
                if (std::find(c.shown.begin(), c.shown.end(), true) == c.shown.end() &&
                    std::find(c.shown_ell.begin(), c.shown_ell.end(), true) == c.shown_ell.end())
                    t = "No voids at this smoothing";
                if (geom_) {
                    const std::string kind = ex::field_extrema_kind(geom_->field);
                    const json::value* ex_v = c.raw.if_contains("extrema");
                    const json::value* k = !kind.empty() && ex_v && ex_v->is_object() ? ex_v->as_object().if_contains(kind) : nullptr;
                    const json::value* cs = k && k->is_object() ? k->as_object().if_contains("centres_mpc") : nullptr;
                    if (cs && cs->is_array() && !cs->as_array().empty())
                        t += (t.empty() ? "" : "\n") + std::to_string(cs->as_array().size()) + " " + ex::extrema_text(kind);
                }
                VoidBasins::Have have;
                look_of(out_, key_of(*out_, sigma_now_), e->what, &have);
                const std::string more = !have.coming.empty() ? sentence(have.coming) + "…" : !have.why.empty() ? "No own shapes: " + have.why
                                         : !have.flow_why.empty() ? "No expansion: " + have.flow_why : "";
                if (!more.empty()) t += (t.empty() ? "" : "\n") + more;
                if (c.coarsened > 1)
                    t = "Voids found at " + std::to_string(c.n_grid) + "³: the full grid does not fit in memory" +
                        (t.empty() ? "" : "\n" + t);
            }
        }
        if (!refused_.empty()) t = t.empty() ? refused_ : refused_ + "\n" + t;
    }
    note_->setText(qs(t));
    form_->setRowVisible(note_, !t.empty());
    density_button();
    if (noted) noted();
}

json::object VoidsPanel::dump() const {
    json::object d;
    d["ticked"] = tick_->isChecked();
    d["enabled"] = tick_->isEnabled();
    d["tip"] = ss(tick_->toolTip());
    d["shape"] = ss(shape_->currentText());
    d["sigma_text"] = ss(sigma_->text());
    d["depth_text"] = ss(depth_->text());
    d["searching"] = searching();
    d["sigma_now"] = sigma_now_;
    d["note"] = ss(note_->text());
    d["count"] = ss(count_->text());
    d["info"] = ss(info_->text());
    d["density_button"] = density_->isHidden() ? "" : ss(density_->text());
    d["density_why"] = density_->isEnabled() ? "" : ss(density_->toolTip());
    const Entry* e = entry();
    d["error"] = e && !e->what ? json::value(e->error) : json::value(nullptr);
    d["minima"] = e && e->what ? int64_t(e->what->size()) : int64_t(0);
    json::array rws;
    for (int64_t k : shown_rows()) rws.push_back(k);
    d["rows"] = rws;
    auto list = [](const auto& v, auto row) {
        json::array a;
        for (const auto& x : v) a.push_back(row(x));
        return a;
    };
    json::object ov;
    ov["shapes"] = list(shown_.layer.shapes, [](const VoidShape& s) {
        const QRectF r = s.area.boundingRect();
        return json::object{{"void", s.k}, {"x", s.middle.x()}, {"y", s.middle.y()}, {"box", json::array{r.left(), r.top(), r.right(), r.bottom()}},
                            {"points", s.area.elementCount()}, {"colour", s.colour.isValid() ? ss(s.colour.name()) : ""}};
    });
    ov["areas"] = list(shown_.pieces, [](const auto& p) { return json::array{p.k, p.area}; });       // Mpc^2
    ov["arrows"] = list(shown_.layer.arrows, [](const VoidArrow& a) { return json::array{a.from.x(), a.from.y(), a.to.x(), a.to.y(), a.both}; });
    ov["keys"] = list(shown_.layer.keys, [](const auto& k) { return json::array{ss(k.label), ss(k.lo), ss(k.hi), k.speed > 0 ? ss(key_arrow(k, 1, 1e30).second) : "", k.length}; });
    ov["ellipses"] = list(shown_.ellipses,
                          [](const ex::Ellipse& c) { return json::array{c.x, c.y, c.rx, c.ry, c.angle, c.k}; });
    ov["marks"] = list(shown_.marks, [](const ex::Mark& m) { return json::array{m.x, m.y, m.k, m.own}; });
    d["overlay"] = ov;
    return d;
}

}  // namespace lamina::app

namespace lamina::app {

bool VoidsPanel::outlines_shown() const {
    return tick_->isChecked() && !shown_.empty();
}

// one row per void drawn (the outlines and the
// centres' marks on the map now), the catalogue's radii, R_eff, central delta, resolved and distinct, then the drawn
// ellipsoid's semi-axes and R_ell; a '#' line first saying the snapshot, the frame and the smoothing
std::string VoidsPanel::write_csv(const std::string& path) const {
    const auto v = look();
    const std::vector<int64_t> rows = shown_.rows();
    if (!v || rows.empty()) throw std::runtime_error("no voids on the map");
    const ex::VoidCatalogue& c = *v->cat;
    const ex::shapes::Shapes* own = v->shapes.get();
    const json::object& res = c.raw;
    auto num = [](double v) { return std::isfinite(v) || std::isinf(v) ? fmt("%.6g", v) : std::string(); };
    auto jnum = [&](const json::value* v) {
        if (!v || v->is_null()) return std::string();
        if (v->is_number()) return num(v->to_number<double>());
        return std::string();
    };
    auto jtext = [](const json::value* v) {
        if (!v || v->is_null()) return std::string("None");
        if (v->is_string()) return std::string(v->as_string());
        if (v->is_int64()) return std::to_string(v->as_int64());
        if (v->is_uint64()) return std::to_string(v->as_uint64());
        return json::serialize(*v);
    };
    std::vector<std::pair<std::string, const json::array*>> defs;
    if (const json::value* d = res.if_contains("r_v_defs"); d && d->is_object())
        for (const auto& kv : d->as_object())
            if (kv.key() != "crossing" && kv.value().is_array()) defs.emplace_back(std::string(kv.key()), &kv.value().as_array());
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::string head = "# " + jtext(res.if_contains("sim")) + " snapshot " + jtext(res.if_contains("snap")) + " " +
                       jtext(res.if_contains("method"));
    if (const json::value* p = res.if_contains("prefix"); p && p->is_string() && !p->as_string().empty())
        head += " prefix " + std::string(p->as_string());
    head += ": box " + jnum(res.if_contains("box_mpc")) + " Mpc, " + jtext(res.if_contains("n_grid")) +
            "^3 cells, sigma " + jnum(res.if_contains("sigma_mpc")) +
            " Mpc; centres = cell centres; R_v = first up-crossing of the mean, R_eff = (a b c)^(1/3) of the "
            "catalogue's resolved ellipsoid; ell_a/b/c = the semi-axes of the fitted ellipsoid, where the quadratic fit "
            "around the minimum reaches half its depth (sqrt(|delta| / lambda)), r_ell = (a b c)^(1/3) of it" +
            std::string(own ? " (drawn times r_shape / r_ell: at the void's own volume)" : "") + "; r_v_raw08 = "
            "where the mean of the unsmoothed density inside rises through a fifth of the cosmic mean" +
            (own ? "; r_shape, r_basin = the radius of a sphere of the void's volume, out to half its depth and of its whole basin; wall_over_centre = "
                   "the density of the lowest wall around it over its centre's; delta_3r = the mean contrast within 3 r_shape; c_over_a = its shortest "
                   "axis over its longest, from its second moments" : std::string()) +
            (v->flow ? "; h_1..3 = how it expands along its axes, km/s/Mpc" : "") + "\n";
    std::string cols = "void,x_mpc,y_mpc,z_mpc,r_v_mpc";
    for (const auto& [d, _a] : defs) cols += ",r_v_" + d + "_mpc";
    cols += ",r_eff_mpc,delta,resolved,distinct,ell_a_mpc,ell_b_mpc,ell_c_mpc,r_ell_mpc,r_v_raw08_mpc";
    if (own) cols += ",r_shape_mpc,r_basin_mpc,wall_over_centre,delta_3r,c_over_a";
    if (v->flow) cols += ",h_1,h_2,h_3";
    cols += "\r\n";
    const json::value* raw = res.if_contains("raw08_mpc");
    const json::array* fifth = raw && raw->is_array() ? &raw->as_array() : nullptr;
    std::string body = head + cols;
    auto at = [](const std::vector<double>& v, int64_t k) {
        return k >= 0 && size_t(k) < v.size() ? v[size_t(k)] : std::numeric_limits<double>::quiet_NaN();
    };
    for (int64_t k : rows) {
        if (k < 0 || size_t(k) >= c.size()) continue;
        std::string line = std::to_string(k);
        for (double x : c.centres[size_t(k)]) line += "," + num(x);
        line += "," + num(at(c.r_v, k));
        for (const auto& [d, a] : defs) line += "," + (size_t(k) < a->size() ? jnum(&(*a)[size_t(k)]) : std::string());
        line += "," + num(at(c.r_eff, k)) + "," + num(at(c.delta, k));
        line += std::string(",") + (size_t(k) < c.resolved.size() && c.resolved[size_t(k)] ? "1" : "0");
        line += std::string(",") + (size_t(k) < c.distinct.size() && c.distinct[size_t(k)] ? "1" : "0");
        for (int j = 0; j < 3; j++)
            line += "," + num(size_t(k) < c.drawn.semi.size() ? c.drawn.semi[size_t(k)][size_t(j)]
                                                               : std::numeric_limits<double>::quiet_NaN());
        line += "," + num(at(c.drawn.r, k)) + "," + (fifth && size_t(k) < fifth->size() ? jnum(&(*fifth)[size_t(k)]) : std::string());
        if (own)
            for (const auto* x : {&own->radius, &own->whole, &own->wall, &own->around, &own->round}) line += "," + num(at(*x, k));
        if (v->flow) {
            const ex::Mat3& m = (*v->flow)[size_t(k)];
            const auto w = std::isfinite(m[0]) ? ex::shapes::principal(m).first : ex::Vec3{m[0], m[0], m[0]};
            for (const int j : {2, 1, 0}) line += "," + num(w[size_t(j)]);
        }
        line += "\r\n";
        body += line;
    }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("cannot write " + path);
    return path;
}

}  // namespace lamina::app
