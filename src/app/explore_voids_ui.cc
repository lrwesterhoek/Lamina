#include "explore_voids_ui.h"

#include "../posix_compat.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QTimer>

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "../analysis/explore_data.h"
#include "../analysis/machine.h"
#include "../analysis/util.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
double now_s() { return double(QDateTime::currentMSecsSinceEpoch()) / 1000.0; }
template <class... A>
std::string fmt(const char* f, A... a) {
    char b[512];
    std::snprintf(b, sizeof b, f, a...);
    return b;
}

constexpr double kSigmaMinCells = 2.0;      // the smallest smoothing offered: two cells of the shown grid
constexpr double kProductionCells = 10.0;   // the analysis scripts' production smoothing, before a catalogue says it
constexpr double kSearchAskS = 120.0;       // a search estimated longer than this asks first
constexpr double kRestartAheadS = 10;   // a search ahead asked for in its first half: again at the normal priority
constexpr int kSigmaPauseMs = 700;          // the arrows of the smoothing box: a search starts this long after

const char* kVoidTip =
    "Draw the voids on the map as their ellipsoids, or as spheres of R_v. How they are found: lamina smooths the "
    "density in 3D (the production smoothing, or σ beside), takes its local minima, and at each the Hessian (the "
    "field's curvature): its eigenvectors are the ellipsoid's axes, its eigenvalues λ its shape, cut where that "
    "quadratic fit around the minimum reaches half its depth, δ_min/2: semi-axes √(|δ_min| / λ), their (a b c)^⅓ "
    "called R_ell. The map draws the ellipsoid of every deep minimum that is not inside a deeper one's (nor ten times "
    "longer than wide) where it cuts the slice, and a dot at the minimum on its own layer. R_v is where the spherical "
    "average of the smoothed density returns to the mean. The catalogue is found once per output and smoothing and "
    "cached. Click a void for its whole entry";
const char* kSigmaTip =
    "The smoothing the voids are found at: the analysis scripts' own ('production', 10 cells of the grid) or one "
    "scale in Mpc for every box (the cross-box comparison), each with its own cached catalogue. The arrows step from "
    "production to its own value, then one cell at a time, down to two cells: a search starts when you press Return, "
    "leave the box or stop clicking. A small σ finds thousands of small voids, and its first search can take minutes";
const char* kRangeTip =
    "Draw only the voids of this size ('any' = no bound), by the size drawn: R_ell of the ellipsoid, or R_v with the "
    "spheres";
const char* kDepthTip =
    "Draw only the voids at least this deep: δ_min, the smoothed density contrast at the minimum, at or below the "
    "value ('any' = every depth). Shallow minima are the noise of the smoothed field; the deep ones are the voids "
    "that shape statistics are about";
}  // namespace

// The smoothing box (explore_voids.VoidSigmaBox): 0 is 'production'; a real value at least two cells of the shown grid
class VoidSigmaBox : public QDoubleSpinBox {
public:
    double cell = 1.0, production = 10.0;
    bool stepped = false;
    void set_grid(double c, double prod) {
        cell = c, production = prod;
        setSingleStep(cell);
    }
    double smallest() const { return std::min(kSigmaMinCells * cell, production); }
    void stepBy(int steps) override {
        double v = value();
        for (int i = 0; i < std::abs(steps); i++) {
            if (steps > 0) v = v <= 0 ? production : v + cell;
            else v = v - cell < smallest() - 1e-9 ? 0.0 : v - cell;
        }
        stepped = true;
        setValue(std::min(v, maximum()));
        stepped = false;
    }
};

VoidsPanel::VoidsPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir)
    : QObject(owner), owner_(owner), lamina_(std::move(lamina)), cache_dir_(std::move(cache_dir)), form_(form) {
    tick_ = new QCheckBox("Voids");
    tick_->setToolTip(kVoidTip);
    auto* row = new QHBoxLayout;
    shape_ = new QComboBox;
    shape_->addItem("as ellipsoids", "ellipsoid");
    shape_->addItem("as spheres of R_v", "sphere");
    row->addWidget(shape_);
    dashed_ = new QCheckBox("R_v too (dashed)");
    row->addWidget(dashed_);
    row->addStretch(1);
    form->addRow(tick_, row);
    row = new QHBoxLayout;                // (σ and the button on a row of their own: one row held the column wide)
    row->addWidget(new QLabel(QString::fromUtf8("σ")));
    sigma_ = new VoidSigmaBox;
    sigma_->setRange(0.0, 50.0);
    sigma_->setDecimals(3);
    sigma_->setSuffix(" Mpc");
    sigma_->setSpecialValueText("production");
    sigma_->setToolTip(kSigmaTip);
    sigma_->setKeyboardTracking(false);
    row->addWidget(sigma_);
    go_ = new QPushButton("Go to its centre");
    go_->setToolTip("Show the slice through the centre of the void last clicked");
    go_->setEnabled(false);
    row->addWidget(go_);
    row->addStretch(1);
    form->addRow("", row);
    note_ = new QLabel;
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    form->addRow("", note_);
    auto* srow = new QHBoxLayout;
    srow->addWidget(new QLabel("R from"));
    rmin_ = new QDoubleSpinBox;
    rmax_ = new QDoubleSpinBox;
    for (auto* w : {rmin_, rmax_}) {
        w->setRange(0.0, 1000.0);
        w->setDecimals(1);
        w->setSingleStep(1.0);
        w->setSuffix(" Mpc");
        w->setSpecialValueText("any");
        w->setToolTip(kRangeTip);
        w->setKeyboardTracking(false);
    }
    srow->addWidget(rmin_);
    srow->addWidget(new QLabel("to"));
    srow->addWidget(rmax_);
    srow->addStretch(1);
    form->addRow("Sizes", srow);
    srow = new QHBoxLayout;               // (the depth and the count on a row of their own)
    srow->addWidget(new QLabel(QString::fromUtf8("δ_min ≤")));
    depth_ = new QDoubleSpinBox;
    depth_->setRange(-1.0, 0.0);
    depth_->setDecimals(2);
    depth_->setSingleStep(0.05);
    depth_->setValue(0.0);
    depth_->setSpecialValueText("any");
    depth_->setToolTip(kDepthTip);
    depth_->setKeyboardTracking(false);
    srow->addWidget(depth_);
    count_ = new QLabel;
    count_->setStyleSheet("color: gray");
    count_->setToolTip("Drawn as ellipsoids: the deep minima, none inside a deeper one's ellipsoid. As spheres: the "
                       "catalogue's distinct voids. The other minima are not drawn");
    srow->addWidget(count_);
    srow->addStretch(1);
    form->addRow("Depth", srow);
    info_ = new QLabel;
    info_->setWordWrap(true);
    info_->setTextFormat(Qt::RichText);
    info_->setStyleSheet("color: gray");
    form->addRow("", info_);
    form->setRowVisible(note_, false);
    form->setRowVisible(info_, false);

    tick_timer_ = new QTimer(this);
    tick_timer_->setInterval(1000);
    connect(tick_timer_, &QTimer::timeout, this, [this] { note(); });
    pause_ = new QTimer(this);
    pause_->setSingleShot(true);
    pause_->setInterval(kSigmaPauseMs);
    connect(pause_, &QTimer::timeout, this, [this] { sigma_commit(); });

    auto redraw = [this] {
        count_note();
        if (changed) changed();
    };
    connect(tick_, &QCheckBox::toggled, this, [this, redraw](bool on) {
        refused_.clear();
        if (on) {
            for (auto it = cache_.begin(); it != cache_.end();)       // ticked again: errors are tried again
                it = it->second.error.empty() ? std::next(it) : cache_.erase(it);
            request();
        } else {
            queue_.clear();
            picked_.reset();
            info_->clear();
            form_->setRowVisible(info_, false);
            go_->setEnabled(false);
        }
        note();
        redraw();
    });
    connect(shape_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, redraw] {
        const bool ell = shape_->currentData().toString() == "ellipsoid";
        dashed_->setText(ell ? "R_v too (dashed)" : "R_eff too (dashed)");
        redraw();
    });
    connect(dashed_, &QCheckBox::toggled, this, redraw);
    for (auto* w : {rmin_, rmax_, depth_}) connect(w, qOverload<double>(&QDoubleSpinBox::valueChanged), this, redraw);
    connect(sigma_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        if (sigma_->stepped) {
            pause_->start();
            return;
        }
        pause_->stop();
        sigma_commit();
    });
    connect(go_, &QPushButton::clicked, this, [this] {
        const Entry* e = entry();
        if (!e || !e->cat || !picked_ || !geom_ || !go_to) return;
        go_to(geom_->axis, e->cat->centres[size_t(picked_->second)][size_t(geom_->axis)]);
    });
    sync();
}

VoidsPanel::~VoidsPanel() { stop(); }

QWidget* VoidsPanel::widget(const std::string& name) const {
    if (name == "voids") return tick_;
    if (name == "void_shape") return shape_;
    if (name == "void_dashed") return dashed_;
    if (name == "void_sigma") return sigma_;
    if (name == "void_rmin") return rmin_;
    if (name == "void_rmax") return rmax_;
    if (name == "void_depth") return depth_;
    if (name == "void_go") return go_;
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
    if (!out_ || !tick_->isChecked() || !ex::voids_applicable(out_.get()).empty()) return nullptr;
    auto it = cache_.find(key_of(*out_, sigma_now_));
    return it == cache_.end() ? nullptr : &it->second;
}

bool VoidsPanel::searching() const { return proc_ != nullptr && !ahead_; }

void VoidsPanel::set_output(std::shared_ptr<ex::OutputSet> o) {
    const bool same = out_ && o && out_->root == o->root;
    out_ = std::move(o);
    refused_.clear();
    if (!same) {
        picked_.reset();
        info_->clear();
        form_->setRowVisible(info_, false);
        go_->setEnabled(false);
    }
    sync();
    if (tick_->isChecked()) request();
    note();
    count_note();
}

void VoidsPanel::sync() {
    const std::string why = ex::voids_applicable(out_.get());
    tick_->setEnabled(why.empty());
    tick_->setToolTip(why.empty() ? QString(kVoidTip) : qs("Void outlines: " + why + "."));
    if (!why.empty() || !out_) return;
    const double cell = out_->length()[0] / double(out_->n);
    const auto prod = cache_.find(key_of(*out_, 0.0));
    const double production = prod != cache_.end() && prod->second.cat && prod->second.cat->sigma > 0
                                  ? prod->second.cat->sigma
                                  : kProductionCells * cell;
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
    picked_.reset();
    info_->clear();
    form_->setRowVisible(info_, false);
    go_->setEnabled(false);
    if (tick_->isChecked()) request();
    note();
    count_note();
    if (changed) changed();
}

std::function<bool(const std::string&, const std::string&)> heavy_ok_test_answer;

bool heavy_ok(QWidget* owner, const std::string& title, const std::string& what, std::optional<double> need_gb,
              const std::function<bool(const std::string&, const std::string&)>& confirm,
              const std::function<void(const std::string&)>& status) {
    constexpr double kHeadroomGb = 4.0;                       // explore.HEAVY_HEADROOM_GB
    const machine::Processes procs = machine::dtfe_processes();
    if (procs.runs.empty()) return true;
    const std::optional<double> free = machine::memory_status().free_gb;
    std::string who;
    for (size_t k = 0; k < procs.runs.size(); k++) {
        const auto& r = procs.runs[k];
        who += (k ? "; " : "") + r.name + " pid " + std::to_string(r.pid);
        if (r.gb) who += fmt(", %.1f GB", *r.gb);
    }
    if (need_gb && free && *need_gb <= *free - kHeadroomGb) {
        if (status)
            status(fmt("a DTFE run is going (%s); this needs about %.1f GB of the %.0f GB free: started", who.c_str(),
                       *need_gb, *free));
        return true;
    }
    const std::string need = need_gb ? fmt("about %.0f GB", *need_gb) : std::string("an unknown amount of memory");
    const std::string text =
        "A DTFE run is going (" + who + ").\n\n" + what + " needs " + need + "; " +
        (free ? fmt("%.0f GB is free now.", *free) : std::string("the free memory could not be read.")) +
        "\n\nStarting it beside the run can push the machine into swap or get the run killed. Start it anyway?";
    if (heavy_ok_test_answer) return heavy_ok_test_answer(title, text);
    if (confirm) return confirm(title, text);
    return QMessageBox::question(owner, qs(title), qs(text)) == QMessageBox::Yes;
}

bool ahead_room(std::optional<double> need_gb) {
    constexpr double kHeadroomGb = 4.0;
    if (!machine::dtfe_processes().runs.empty()) return false;       // (never beside a DTFE run)
    const std::optional<double> free = machine::memory_status().free_gb;
    return need_gb && free && *need_gb <= *free - kHeadroomGb;
}

void nice_child(QProcess* p) {
#ifdef Q_OS_UNIX
    p->setChildProcessModifier([] {
        if (::nice(10) == -1) {}      // (stays at the priority it had)
    });
#else
    (void)p;
#endif
}

void VoidsPanel::request() {
    if (!out_) return;
    request_for(out_, false);
}

void VoidsPanel::request_for(std::shared_ptr<const ex::OutputSet> op, bool queued) {
    if (!op || !tick_->isChecked() || !ex::voids_applicable(op.get()).empty()) return;
    const ex::OutputSet& o = *op;
    const std::string key = key_of(o, sigma_now_);
    if (proc_ && ahead_) {              // a search ahead running: now asked for, or in the way of the one asked
        // early in a long one, started again at the normal priority: a search ahead runs niced at the utility QoS,
        // which the app cannot raise back, so the one now waited for would stay throttled (on a busy machine 1.5-3x)
        const bool early = est_ >= kRestartAheadS && now_s() - t0_ < 0.5 * est_;
        if (proc_key_ == key && !early) {
            ahead_ = false;
            proc_queued_ = queued;
            tick_timer_->start();
            note();
            return;
        }
        stop();
    }
    if (cache_.count(key) || (proc_ && proc_key_ == key)) return;
    if (proc_) {
        if (queued) {                   // a grid panel's: after the search running
            for (const auto& w : queue_)
                if (key_of(*w, sigma_now_) == key) return;
            queue_.push_back(op);
            return;
        }
        if (proc_queued_ && proc_out_) queue_.insert(queue_.begin(), proc_out_);   // a grid panel's search stopped for
                                                                                   // the map's: it comes back
    }
    const double cell = o.length()[0] / double(o.n);
    const double cells = (sigma_now_ > 0 ? sigma_now_ : sigma_->production) / cell;
    if (sigma_now_ > 0 && !queued) {
        const double t = ex::search_seconds(o.n, cells);
        if (t > kSearchAskS) {
            char b[512];
            std::snprintf(b, sizeof b,
                          "Finding the voids at σ = %.3g Mpc (%.1f cells of this %lld³ grid) takes %s the first time, "
                          "and so small a smoothing finds many thousands of small voids: too many to read on a map. "
                          "Start it anyway?",
                          sigma_now_, cells, (long long)o.n, ex::duration_text(t).c_str());
            const bool ok = confirm ? confirm(b)
                                    : QMessageBox::question(owner_, "Find the voids", QString::fromUtf8(b)) ==
                                          QMessageBox::Yes;
            if (!ok) {          // declined: the box and the committed smoothing back to the value before
                const double back = std::fabs(sigma_back_ - sigma_now_) > 1e-9 ? sigma_back_ : 0.0;
                char r[200];
                std::snprintf(r, sizeof r, "not started: the voids at σ %.3g Mpc would take long (σ is back to %s)",
                              sigma_now_, back > 0 ? (std::to_string(back) + " Mpc").c_str() : "production");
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
    const ex::FieldFile* f = o.file("density");
    if (!f) return;
    if (!heavy_ok(owner_, "Find the voids",
                  "Finding the voids of " + o.title + " builds its catalogue when it is not cached yet; that",
                  ex::void_build_gb(o.n, cells, machine::memory_status().free_gb), confirm_heavy, status)) {
        cache_[key] = Entry{nullptr, "not started while a DTFE run is going (tick again to retry)"};
        for (const auto& w : queue_)    // the grid's panels waiting: not asked one by one
            cache_[key_of(*w, sigma_now_)] = Entry{nullptr, "not started while a DTFE run is going (tick again to retry)"};
        queue_.clear();
        if (status) status("void outlines not started: a DTFE run is going");
        note();
        return;
    }
    start_search(op, key, queued, cells);
}

void VoidsPanel::start_search(std::shared_ptr<const ex::OutputSet> op, const std::string& key, bool queued,
                              double cells) {
    const ex::OutputSet& o = *op;
    const ex::FieldFile* f = o.file("density");
    proc_ = new QProcess(this);
    if (ahead_) nice_child(proc_);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("LAMINA_SMOOTH_MPC");          // the smoothing is the --smooth-mpc below, never the shell's
    env.remove("CLICOLOR_FORCE");
    if (ahead_) env.insert("LAMINA_BACKGROUND", "1");   // (macOS: the utility QoS class, util.h)
    if (!o.sim.empty()) env.insert("LAMINA_SIM", qs(o.sim));
    env.insert("LAMINA_DATA_ROOT", qs(std::filesystem::path(o.dir).parent_path().parent_path().generic_string()));
    proc_->setProcessEnvironment(env);
    QStringList args = {"voids", qs(f->path), "--json"};
    if (sigma_now_ > 0) args << "--smooth-mpc" << QString::number(sigma_now_, 'g', 17);
    args << "--cache-dir" << qs(cache_dir_);
    proc_key_ = key;
    proc_out_ = op;
    proc_queued_ = queued;
    t0_ = now_s();
    est_ = ex::search_seconds(o.n, cells);
    QProcess* p = proc_;
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus) {
        if (p == proc_) done(code);
        else p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || p != proc_) return;
        cache_[proc_key_] = Entry{nullptr, "lamina did not start (" + lamina_ + "): build it with make lamina"};
        proc_ = nullptr;
        ahead_ = false;
        p->deleteLater();
        tick_timer_->stop();
        note();
    });
    p->start(qs(lamina_), args);
    if (ahead_) return;                       // (said once it is asked for)
    if (status)
        status("finding the voids of " + o.title + " (" + ex::duration_text(est_) +
               " the first time; a cached catalogue takes a second)");
    tick_timer_->start();
    note();
}

// Luuk's choice of 16 Dec (item 4): the shown output's catalogue at the committed smoothing found while the voids are
// not ticked, on a lower priority, so that ticking them draws at once (lamina voids keeps it on disk too). Only when
// nothing else searches, no DTFE run is going, it fits the free memory with room to spare and is not a long search.
bool VoidsPanel::ahead() {
    if (proc_ || !out_ || tick_->isChecked() || !ex::voids_applicable(out_.get()).empty() ||
        std::getenv("LAMINA_NO_OVERLAYS_AHEAD"))
        return false;
    const ex::OutputSet& o = *out_;
    const ex::FieldFile* f = o.file("density");
    const std::string key = key_of(o, sigma_now_);
    if (!f || cache_.count(key)) return false;
    const double cell = o.length()[0] / double(o.n);
    const double cells = (sigma_now_ > 0 ? sigma_now_ : sigma_->production) / cell;
    if (ex::search_seconds(o.n, cells) > kSearchAskS) return false;
    if (!ahead_room(ex::void_build_gb(o.n, cells, machine::memory_status().free_gb))) return false;
    ahead_ = true;
    start_search(out_, key, false, cells);
    return true;
}

void VoidsPanel::next() {
    while (!proc_ && !queue_.empty() && tick_->isChecked()) {
        auto o = queue_.front();
        queue_.erase(queue_.begin());
        if (!cache_.count(key_of(*o, sigma_now_))) request_for(o, true);
    }
}

std::shared_ptr<const ex::VoidSet> VoidsPanel::panel_set(std::shared_ptr<const ex::OutputSet> o) {
    if (!o || !tick_->isChecked() || !ex::voids_applicable(o.get()).empty()) return nullptr;
    auto it = cache_.find(key_of(*o, sigma_now_));
    if (it == cache_.end()) {
        request_for(o, true);
        return nullptr;
    }
    if (!it->second.cat) return nullptr;
    const ex::VoidCatalogue& c = *it->second.cat;
    return std::make_shared<const ex::VoidSet>(
        ex::void_set(c, rows(c), ss(shape_->currentData().toString()), dashed_->isChecked()));
}

void VoidsPanel::stop_search() {
    const bool mine = proc_ && out_ && proc_key_ == key_of(*out_, sigma_now_);
    queue_.clear();
    stop();
    if (mine) refused_ = "stopped when a job started: tick Voids again to find them";
    note();
}

void VoidsPanel::stop() {
    ahead_ = false;
    if (!proc_) return;
    QProcess* p = proc_;
    proc_ = nullptr;
    proc_key_.clear();
    proc_out_.reset();
    tick_timer_->stop();
    p->disconnect(this);
    p->kill();
    p->waitForFinished(2000);
    p->deleteLater();
}

void VoidsPanel::done(int code) {
    const bool quiet = ahead_;                // a search ahead: kept, said nowhere
    ahead_ = false;
    QProcess* p = proc_;
    const std::string key = proc_key_;
    auto o = proc_out_;
    proc_ = nullptr;
    proc_key_.clear();
    proc_out_.reset();
    tick_timer_->stop();
    const std::string out = p->readAllStandardOutput().toStdString(), err = p->readAllStandardError().toStdString();
    p->deleteLater();
    auto last_line = [](const std::string& t) {
        std::string s = t;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        const size_t k = s.rfind('\n');
        return k == std::string::npos ? s : s.substr(k + 1);
    };
    try {
        if (code != 0 || last_line(out).empty()) {
            const std::string e = last_line(err);
            throw std::runtime_error(e.empty() ? "the helper exited with " + std::to_string(code) : e);
        }
        auto cat = std::make_shared<ex::VoidCatalogue>(ex::read_catalogue(lamina::parse_json(last_line(out)).as_object()));
        if (o) {
            const std::string why = ex::frame_mismatch(*cat, *o);
            if (!why.empty()) throw std::runtime_error(why);
        }
        cache_[key] = Entry{cat, ""};
        int64_t ell = 0, dist = 0;
        for (size_t i = 0; i < cat->size(); i++) ell += cat->shown_ell[i], dist += cat->shown[i];
        char b[256];
        std::snprintf(b, sizeof b, "voids: %lld as ellipsoids, %lld distinct with R_v, at σ %.3g Mpc", (long long)ell,
                      (long long)dist, cat->sigma);
        std::string msg = b;
        if (cat->coarsened > 1)
            msg += " (found on the grid averaged in " + std::to_string(cat->coarsened) + "³-cell blocks, " +
                   std::to_string(cat->n_grid) + "³: the full grid's catalogue would not fit in memory)";
        if (status && !quiet) status(msg);
        if (key.size() > 9 && key.substr(key.size() - 9) == "|0.000000") sync();     // production: now known in Mpc
    } catch (const std::exception& e) {
        if (quiet) cache_.erase(key);        // (asked for later: tried again, and said then)
        else cache_[key] = Entry{nullptr, e.what()};
        if (status && !quiet) status(std::string("no void outlines: ") + e.what());
    }
    note();
    count_note();
    if (changed && !quiet) changed();
    request();          // (the output or smoothing changed while it ran)
    next();             // a grid panel's catalogue waiting
    if (quiet && ahead_done) ahead_done();
}

std::vector<int64_t> VoidsPanel::rows(const ex::VoidCatalogue& c) const {
    const bool ell = shape_->currentData().toString() == "ellipsoid";
    std::vector<int64_t> r = ex::void_rows(c, ell ? "_r_ell" : "_r_v", rmin_->value(), rmax_->value());
    const double depth = depth_->value();
    if (depth < 0) {        // choice 28: only voids at least this deep
        std::vector<int64_t> keep;
        for (int64_t k : r)
            if (c.delta[size_t(k)] <= depth) keep.push_back(k);
        r = std::move(keep);
    }
    return r;
}

std::optional<VoidLayer> VoidsPanel::layer(const SliceGeom& g) {
    geom_ = g;
    shown_ = ex::Overlay{};
    shown_w_ = int64_t(std::max(g.n0, g.n1));
    const Entry* e = entry();
    std::optional<VoidLayer> out;
    if (e && e->cat && !g.compared) {
        const ex::VoidCatalogue& c = *e->cat;
        const std::string shape = ss(shape_->currentData().toString());
        const ex::VoidSet v = ex::void_set(c, rows(c), shape, dashed_->isChecked());
        shown_ = ex::void_overlay(&v, g.axis, g.position, g.rest, g.lo, g.hi, g.n0, g.n1, g.half, v.periodic);
        VoidLayer L;
        for (const auto& k : shown_.circles) L.outlines.push_back({k.x, k.y, k.rx, k.ry, 0.0, false});
        for (const auto& k : shown_.ellipses) L.outlines.push_back({k.x, k.y, k.rx, k.ry, k.angle, false});
        for (const auto& k : shown_.dashed) L.outlines.push_back({k.x, k.y, k.rx, k.ry, 0.0, true});
        for (const auto& m : shown_.marks) L.marks.push_back({m.x, m.y, m.own});
        if (auto x = ex::extrema_items(c, g.field, g.axis, g.position, g.rest, g.lo, g.hi, g.n0, g.n1, g.half,
                                       c.periodic)) {
            for (const auto& k : x->regions) L.regions.push_back({k.x, k.y, k.rx, k.ry, 0.0, false});
            for (const auto& m : x->points) L.points.push_back({m.x, m.y, m.own});
        }
        out = std::move(L);
    }
    note();
    return out;
}

std::optional<int64_t> VoidsPanel::pick(double x, double y) const {
    if (!geom_) return std::nullopt;
    const double reach = std::max(3.0, 0.012 * double(shown_w_));
    auto k = ex::outline_pick(x, y, shown_.circles, shown_.ellipses, shown_.marks, reach);
    if (!k) k = ex::void_at(shown_.dashed, x, y);
    return k;
}

std::string VoidsPanel::hover_text(double x, double y) const {
    auto k = pick(x, y);                       // the hit test first: the catalogue's key stats the density file
    if (!k) return {};
    const Entry* e = entry();
    return e && e->cat ? ex::void_info(*e->cat, *k, true) : std::string{};
}

bool VoidsPanel::click(double x, double y) {
    const Entry* e = entry();
    if (!e || !e->cat) return false;
    auto k = pick(x, y);
    if (!k) return false;
    picked_ = {key_of(*out_, sigma_now_), *k};
    info_->setText(qs(ex::void_info(*e->cat, *k)));
    form_->setRowVisible(info_, true);
    go_->setEnabled(true);
    return true;
}

std::shared_ptr<const ex::VoidCatalogue> VoidsPanel::shown_catalogue() const {
    const Entry* e = entry();
    return e ? e->cat : nullptr;
}

std::string VoidsPanel::shown_key() const { return out_ ? key_of(*out_, sigma_now_) : std::string{}; }

std::vector<int64_t> VoidsPanel::shown_rows() const {
    const Entry* e = entry();
    return e && e->cat ? rows(*e->cat) : std::vector<int64_t>{};
}

bool VoidsPanel::ellipsoids() const { return shape_->currentData().toString() == "ellipsoid"; }

bool VoidsPanel::dashed() const { return dashed_->isChecked(); }

std::optional<int64_t> VoidsPanel::picked_row() const {
    if (!picked_ || !out_ || picked_->first != key_of(*out_, sigma_now_)) return std::nullopt;
    return picked_->second;
}

void VoidsPanel::pick_row(int64_t row) {
    const Entry* e = entry();
    if (!e || !e->cat || row < 0 || row >= int64_t(e->cat->size())) return;
    picked_ = {key_of(*out_, sigma_now_), row};
    info_->setText(qs(ex::void_info(*e->cat, row)));
    form_->setRowVisible(info_, true);
    go_->setEnabled(true);
}

std::string VoidsPanel::info(int64_t row, bool short_text) const {
    const Entry* e = entry();
    if (!e || !e->cat || row < 0 || row >= int64_t(e->cat->size())) return {};
    return ex::void_info(*e->cat, row, short_text);
}

void VoidsPanel::count_note() {
    const Entry* e = entry();
    if (!e || !e->cat) {
        count_->clear();
        return;
    }
    const ex::VoidCatalogue& c = *e->cat;
    const bool ell = shape_->currentData().toString() == "ellipsoid";
    const auto& base = ell ? c.shown_ell : c.shown;
    int64_t n = 0;
    for (bool b : base) n += b;
    const int64_t kept = int64_t(rows(c).size());
    std::string t = kept == n ? "all " + std::to_string(n) + " voids"
                              : std::to_string(kept) + " of " + std::to_string(n) + " voids";
    if (ell) t += " (by R_ell)";
    if (int64_t(c.size()) > n) t += " · " + std::to_string(c.size()) + " minima";
    count_->setText(qs(t));
}

// 'found in the density smoothed in 3D at 5.91 Mpc (10 cells): show the density, tick 3D and set Smoothing to 5.91
// Mpc to see that field' while the map shows anything else
std::string VoidsPanel::density_text(const ex::VoidCatalogue& c) const {
    bool any = false;
    for (size_t i = 0; i < c.size(); i++) any = any || c.shown[i] || c.shown_ell[i];
    if (!any) return "no voids at this smoothing";
    if (!geom_ || !out_) return "";
    const double cell = out_->length()[0] / double(out_->n);
    const double cells = c.sigma / cell;
    const bool density = geom_->field == "density";
    const bool near = std::fabs(geom_->smooth_mpc - c.sigma) <= 0.05 * cell + 1e-9;
    if (density && geom_->smooth3d && near && !geom_->compared) return "";
    char b[160];
    std::snprintf(b, sizeof b, "found in the density smoothed in 3D at %.3g Mpc (%.1f cells)", c.sigma, cells);
    std::vector<std::string> steps;
    if (!density) steps.push_back("show the density");
    if (!geom_->smooth3d) steps.push_back("tick 3D");
    if (!near) {
        char s[64];
        std::snprintf(s, sizeof s, "set Smoothing to %.2f Mpc", c.sigma);
        steps.push_back(s);
    }
    if (steps.empty()) return b;
    std::string said = steps[0];
    for (size_t i = 1; i < steps.size(); i++) said += (i + 1 == steps.size() ? " and " : ", ") + steps[i];
    return std::string(b) + ": " + said + " to see that field";
}

void VoidsPanel::note() {
    std::string t;
    if (tick_->isChecked() && out_ && ex::voids_applicable(out_.get()).empty()) {
        if (proc_) {
            char b[200];
            std::snprintf(b, sizeof b, "finding the voids: %.0f s so far (%s the first time)", now_s() - t0_,
                          ex::duration_text(est_).c_str());
            t = b;
        } else if (const Entry* e = entry()) {
            if (!e->cat) t = "no void outlines: " + e->error;
            else {
                t = density_text(*e->cat);
                if (geom_) {
                    const std::string kind = ex::field_extrema_kind(geom_->field);
                    const json::value* ex_v = e->cat->raw.if_contains("extrema");
                    if (!kind.empty() && ex_v && ex_v->is_object()) {
                        const json::value* k = ex_v->as_object().if_contains(kind);
                        const json::value* cs = k && k->is_object() ? k->as_object().if_contains("centres_mpc") : nullptr;
                        if (cs && cs->is_array() && !cs->as_array().empty()) {
                            const std::string also = "also this field's " + std::to_string(cs->as_array().size()) +
                                                     " " + ex::extrema_text(kind);
                            t = t.empty() ? also : t + "; " + also;
                        }
                    }
                }
            }
        }
        if (!refused_.empty()) t = t.empty() ? refused_ : refused_ + "; " + t;
    }
    note_->setText(qs(t));
    form_->setRowVisible(note_, !t.empty());
}

json::object VoidsPanel::dump() const {
    json::object d;
    d["ticked"] = tick_->isChecked();
    d["enabled"] = tick_->isEnabled();
    d["searching"] = searching();
    d["sigma_now"] = sigma_now_;
    d["note"] = ss(note_->text());
    d["count"] = ss(count_->text());
    d["info"] = ss(info_->text());
    d["go_enabled"] = go_->isEnabled();
    const Entry* e = entry();
    d["error"] = e && !e->cat ? json::value(e->error) : json::value(nullptr);
    d["minima"] = e && e->cat ? int64_t(e->cat->size()) : int64_t(0);
    json::array rws;
    if (e && e->cat)
        for (int64_t k : rows(*e->cat)) rws.push_back(k);
    d["rows"] = rws;
    auto list = [](const auto& v, auto row) {
        json::array a;
        for (const auto& x : v) a.push_back(row(x));
        return a;
    };
    json::object ov;
    ov["circles"] = list(shown_.circles, [](const ex::Circle& c) { return json::array{c.x, c.y, c.rx, c.ry, c.k}; });
    ov["dashed"] = list(shown_.dashed, [](const ex::Circle& c) { return json::array{c.x, c.y, c.rx, c.ry, c.k}; });
    ov["ellipses"] = list(shown_.ellipses,
                          [](const ex::Ellipse& c) { return json::array{c.x, c.y, c.rx, c.ry, c.angle, c.k}; });
    ov["marks"] = list(shown_.marks, [](const ex::Mark& m) { return json::array{m.x, m.y, m.k, m.own}; });
    d["overlay"] = ov;
    return d;
}

}  // namespace lamina::app

namespace lamina::app {

bool VoidsPanel::outlines_shown() const {
    return !(shown_.circles.empty() && shown_.ellipses.empty() && shown_.dashed.empty() && shown_.marks.empty());
}

// tools/void_outlines.write_csv with explore_voids._void_csv_columns: one row per void drawn (the outlines and the
// centres' marks on the map now), the catalogue's radii, R_eff, central delta, resolved and distinct, then the drawn
// ellipsoid's semi-axes and R_ell; a '#' line first saying the snapshot, the frame and the smoothing
std::string VoidsPanel::write_csv(const std::string& path) const {
    const Entry* e = entry();
    std::set<int64_t> rows;
    for (const auto& k : shown_.circles) rows.insert(k.k);
    for (const auto& k : shown_.ellipses) rows.insert(k.k);
    for (const auto& k : shown_.dashed) rows.insert(k.k);
    for (const auto& m : shown_.marks) rows.insert(m.k);
    if (!e || !e->cat || rows.empty()) throw std::runtime_error("no void outlines on the map (tick 'voids')");
    const ex::VoidCatalogue& c = *e->cat;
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
            "catalogue's resolved ellipsoid; ell_a/b/c = the semi-axes of the ellipsoid drawn, where the quadratic fit "
            "around the minimum reaches half its depth (sqrt(|delta| / lambda)), r_ell = (a b c)^(1/3) of it\n";
    std::string cols = "void,x_mpc,y_mpc,z_mpc,r_v_mpc";
    for (const auto& [d, _a] : defs) cols += ",r_v_" + d + "_mpc";
    cols += ",r_eff_mpc,delta,resolved,distinct,ell_a_mpc,ell_b_mpc,ell_c_mpc,r_ell_mpc\r\n";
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
        line += "," + num(at(c.drawn.r, k)) + "\r\n";
        body += line;
    }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("cannot write " + path);
    return path;
}

}  // namespace lamina::app
