#include "explore_voids_ui.h"
#include "explore_rows.h"
#include "wrap_row.h"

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
#include "../memory_budget.h"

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
constexpr double kSearchAskS = 120.0;       // a search expected to take longer asks first
constexpr double kManySmall = 170;          // the grid's side over the smoothing from which it finds many small voids
constexpr double kRestartAheadS = 10;   // a search ahead asked for in its first half: again at the normal priority
const char* kNotCompared = "not on a comparison";
constexpr int kSigmaPauseMs = 700;          // the arrows of the smoothing box: a search starts this long after

const char* const kVoidTip = "Click a void on the map for its details";
const char* const kSizeTip = "R_ell = (a b c)^⅓ of ellipsoids, R_v of spheres";
const char* const kReffTip = "R_eff, dashed: (a b c)^⅓ of the catalogue's fit";
const char* const kDepthTip = "δ_min: the smoothed density contrast at the void's minimum";
}  // namespace

// The smoothing box (explore_voids.VoidSigmaBox): 0 is the standard smoothing; a real value at least two cells of the
// shown grid
class VoidSigmaBox : public QDoubleSpinBox {
public:
    double cell = 1.0, production = 10.0;
    bool stepped = false;
    void set_grid(double c, double prod) {
        cell = c, production = prod;
        setSingleStep(cell);
        const QString t = qs(fmt("standard (%.3g Mpc)", production));
        if (t == specialValueText()) return;
        setSpecialValueText(t);
        updateGeometry();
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
    shape_->addItem("ellipsoids", "ellipsoid");
    shape_->addItem("spheres of R_v", "sphere");
    shape_->addItem("ellipsoids and R_v", "both");
    shape_->addItem("spheres of R_v and R_eff", "radii");
    shape_->setItemData(shape_->count() - 1, qs(kReffTip), Qt::ToolTipRole);
    row->addWidget(shape_, 1);
    form->addRow(tick_, row);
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
        }
        show_rows();
        note();
        redraw();
    });
    connect(shape_, qOverload<int>(&QComboBox::currentIndexChanged), this, redraw);
    for (QDoubleSpinBox* w : {rmin_, rmax_, static_cast<QDoubleSpinBox*>(depth_)})
        connect(w, qOverload<double>(&QDoubleSpinBox::valueChanged), this, redraw);
    connect(sigma_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        if (sigma_->stepped) {
            pause_->start();
            return;
        }
        pause_->stop();
        sigma_commit();
    });
    connect(density_, &QPushButton::clicked, this, [this] {
        const Entry* e = entry();
        if (e && e->cat && show_density) show_density(e->cat->sigma);
    });
    sync();
}

VoidsPanel::~VoidsPanel() { stop(); }

QWidget* VoidsPanel::widget(const std::string& name) const {
    if (name == "voids") return tick_;
    if (name == "void_shape") return shape_;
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
    auto it = cache_.find(key_of(*out_, sigma_now_));
    return it == cache_.end() ? nullptr : &it->second;
}

bool VoidsPanel::on() const { return wanted_ || tick_->isChecked(); }

void VoidsPanel::want(bool on) {
    if (on == wanted_) return;
    wanted_ = on;
    if (on) try_again();
    else if (!tick_->isChecked()) unpick();
    note();
}

// a search stopped, refused or failed before is made again
void VoidsPanel::try_again() {
    refused_.clear();
    for (auto it = cache_.begin(); it != cache_.end();) it = it->second.error.empty() ? std::next(it) : cache_.erase(it);
    request();
}

void VoidsPanel::unpick() {
    picked_.reset();
    show_picked();
}

bool VoidsPanel::searching() const { return proc_ != nullptr && !ahead_; }

void VoidsPanel::set_output(std::shared_ptr<ex::OutputSet> o) {
    const bool same = out_ && o && out_->root == o->root;
    out_ = std::move(o);
    refused_.clear();
    if (!same) {
        picked_.reset();
        show_picked();
    }
    sync();
    if (on()) request();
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
    for (QWidget* w : {static_cast<QWidget*>(sigma_), static_cast<QWidget*>(rmin_), static_cast<QWidget*>(rmax_),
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
    const auto prod = cache_.find(key_of(*out_, 0.0));
    // (as its catalogue says, which writes a smoothing under one cell as one cell)
    const double production = prod != cache_.end() && prod->second.cat && prod->second.cat->sigma > 1.000001 * cell
                                  ? prod->second.cat->sigma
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
    unpick();
    if (on()) request();
    note();
    count_note();
    if (changed) changed();
}

std::function<bool(const std::string&, const std::string&)> heavy_ok_test_answer;

// "This needs about 12 GB and 8.4 GB is free"
static std::string needs_text(double need_gb, double free_gb) {
    const std::string need = gb::memory(need_gb * gb::kMemory);
    return "This needs " + (need[0] == '<' ? "" : std::string("about ")) + need + " and " + gb::memory(free_gb * gb::kMemory) + " is free";
}

bool heavy_ok(QWidget* owner, const std::string& title, std::optional<double> need_gb,
              const std::function<bool(const std::string&, const std::string&)>& confirm) {
    constexpr double kHeadroomGb = memory_budget::kHeadroom / gb::kMemory;
    const machine::Processes procs = machine::dtfe_processes();
    if (procs.runs.empty()) return true;
    const std::optional<double> free = machine::memory_status().free_gb;
    if (need_gb && free && *need_gb <= *free - kHeadroomGb) return true;
    const std::string name = procs.runs.front().name;
    const std::string text =
        need_gb && free ? name + " is running. " + needs_text(*need_gb, *free) + "; the run may be killed. Start anyway?"
                        : name + " is running and may be killed if memory runs out. Start anyway?";
    if (heavy_ok_test_answer) return heavy_ok_test_answer(title, text);
    if (confirm) return confirm(title, text);
    return QMessageBox::question(owner, qs(title), qs(text)) == QMessageBox::Yes;
}

std::string memory_refused(QWidget* owner, const std::string& title, std::optional<double> need_gb,
                           const std::function<bool()>& kept,
                           const std::function<bool(const std::string&, const std::string&)>& confirm) {
    const bool beside = !machine::dtfe_processes().runs.empty();
    const std::optional<double> free = machine::memory_status().free_gb;
    const bool fits = need_gb && free && *need_gb <= *free - (beside ? memory_budget::kHeadroom / gb::kMemory : 0.0);
    if (!fits && kept && kept()) return "";
    if (beside)
        return heavy_ok(owner, title, need_gb, confirm) ? "" : "not started beside the run: tick again to start";
    if (fits || !need_gb || !free) return "";
    const std::string text = needs_text(*need_gb, *free) + ". Start anyway?";
    const bool ok = heavy_ok_test_answer ? heavy_ok_test_answer(title, text)
                    : confirm            ? confirm(title, text)
                                         : QMessageBox::question(owner, qs(title), qs(text)) == QMessageBox::Yes;
    return ok ? "" : "not started, memory is short: tick again to start";
}

bool search_kept(const std::string& lamina, const QStringList& args, const QProcessEnvironment& env) {
    QProcess p;
    p.setProcessEnvironment(env);
    p.start(qs(lamina), args + QStringList{"--status"});
    return p.waitForFinished(10000) && p.readAllStandardOutput().contains("\"cached\"");
}

std::string not_started(const QProcess& p) { return "the search did not start: " + ss(p.errorString()); }

std::string last_line(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    const size_t k = s.rfind('\n');
    return k == std::string::npos ? s : s.substr(k + 1);
}

std::string search_error(const std::string& command, const std::string& err, int code) {
    const std::string e = last_line(err), who = "lamina " + command + ": ";
    if (e.empty()) return "the search failed (code " + std::to_string(code) + ")";
    return e.rfind(who, 0) == 0 ? e.substr(who.size()) : e;
}

bool ahead_room(std::optional<double> need_gb) {
    constexpr double kHeadroomGb = memory_budget::kHeadroom / gb::kMemory;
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
    if (!out_ || compared_) return;
    request_for(out_, false);
}

void VoidsPanel::request_for(std::shared_ptr<const ex::OutputSet> op, bool queued) {
    if (!op || !on() || !ex::voids_applicable(op.get()).empty()) return;
    const ex::OutputSet& o = *op;
    const std::string key = key_of(o, sigma_now_);
    if (proc_ && ahead_) {              // a search ahead running: now asked for, or in the way of the one asked
        // early in a long one, started again at the normal priority: a search ahead runs niced at the utility QoS,
        // which the app cannot raise back, so the one now waited for would stay throttled (on a busy machine 1.5-3x)
        const double whole = est_ ? est_->seconds : 2 * kRestartAheadS;
        const bool early = whole >= kRestartAheadS && now_s() - t0_ < 0.5 * whole;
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
    const double cells = (sigma_now_ > 0 ? sigma_now_ : ex::standard_sigma(o)) / cell;
    if (sigma_now_ > 0 && !queued) {
        const auto t = ex::search_time(o.n, cells);
        const bool many = double(o.n) / cells > kManySmall;
        if (t ? t->seconds > kSearchAskS : many) {
            const std::string b = fmt("Finding the voids at %.3g Mpc ", sigma_now_) + (t ? "takes " + times::about(*t) : "") +
                                  (t && many ? " and " : "") + (many ? "gives thousands of small ones" : "") + ". Start?";
            const bool ok = confirm ? confirm(b)
                                    : QMessageBox::question(owner_, "Find the voids", qs(b)) == QMessageBox::Yes;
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
    const ex::FieldFile* f = o.file("density");
    if (!f) return;
    const std::string why =
        memory_refused(owner_, "Find the voids", ex::void_build_gb(o.n, cells),
                       [&] { return search_kept(lamina_, search_args(o), search_env(o)); }, confirm_heavy);
    if (!why.empty()) {
        cache_[key] = Entry{nullptr, why};
        for (const auto& w : queue_)    // the grid's panels waiting: not asked one by one
            cache_[key_of(*w, sigma_now_)] = Entry{nullptr, why};
        queue_.clear();
        note();
        return;
    }
    start_search(op, key, queued, cells);
}

QStringList VoidsPanel::search_args(const ex::OutputSet& o) const {
    QStringList args = {"voids", qs(o.file("density")->path), "--json"};
    if (sigma_now_ > 0) args << "--smooth-mpc" << QString::number(sigma_now_, 'g', 17);
    return args << "--cache-dir" << qs(cache_dir_);
}

QProcessEnvironment VoidsPanel::search_env(const ex::OutputSet& o) const {
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("LAMINA_SMOOTH_MPC");          // the smoothing is the --smooth-mpc, never the shell's
    env.remove("CLICOLOR_FORCE");
    if (!o.sim.empty()) env.insert("LAMINA_SIM", qs(o.sim));
    env.insert("LAMINA_DATA_ROOT", qs(std::filesystem::path(o.dir).parent_path().parent_path().generic_string()));
    return env;
}

void VoidsPanel::start_search(std::shared_ptr<const ex::OutputSet> op, const std::string& key, bool queued,
                              double cells) {
    const ex::OutputSet& o = *op;
    proc_ = new QProcess(this);
    if (ahead_) nice_child(proc_);
    QProcessEnvironment env = search_env(o);
    if (ahead_) env.insert("LAMINA_BACKGROUND", "1");   // (macOS: the utility QoS class, util.h)
    proc_->setProcessEnvironment(env);
    proc_key_ = key;
    proc_out_ = op;
    proc_queued_ = queued;
    t0_ = now_s();
    est_ = ex::search_time(o.n, cells);
    QProcess* p = proc_;
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus) {
        if (p == proc_) done(code);
        else p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || p != proc_) return;
        cache_[proc_key_] = Entry{nullptr, not_started(*p)};
        proc_ = nullptr;
        ahead_ = false;
        p->deleteLater();
        tick_timer_->stop();
        note();
    });
    p->start(qs(lamina_), search_args(o));
    if (ahead_) return;                       // (said once it is asked for)
    tick_timer_->start();
    note();
}

// Luuk's choice of 16 Dec (item 4): the shown output's catalogue at the committed smoothing found while the voids are
// not ticked, on a lower priority, so that ticking them draws at once (lamina voids keeps it on disk too). Only when
// nothing else searches, no DTFE run is going, it fits the free memory with room to spare and is not a long search.
bool VoidsPanel::ahead() {
    if (proc_ || !out_ || compared_ || tick_->isChecked() || !ex::voids_applicable(out_.get()).empty() ||
        std::getenv("LAMINA_NO_OVERLAYS_AHEAD"))
        return false;
    const ex::OutputSet& o = *out_;
    const ex::FieldFile* f = o.file("density");
    const std::string key = key_of(o, sigma_now_);
    if (!f || cache_.count(key) || ahead_failed_.count(key)) return false;
    const double cell = o.length()[0] / double(o.n);
    const double cells = (sigma_now_ > 0 ? sigma_now_ : sigma_->production) / cell;
    const auto t = ex::search_time(o.n, cells);
    if (t ? t->seconds > kSearchAskS : o.n > 1024 || double(o.n) / cells > kManySmall) return false;
    if (!ahead_room(ex::void_build_gb(o.n, cells))) return false;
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
    return std::make_shared<const ex::VoidSet>(ex::void_set(c, rows(c), ellipsoids() ? "ellipsoid" : "sphere", dashed()));
}

void VoidsPanel::stop_search() {
    const bool mine = proc_ && out_ && proc_key_ == key_of(*out_, sigma_now_);
    queue_.clear();
    stop();
    if (mine) refused_ = "Stopped for the job: tick Voids again to find them";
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
    try {
        if (code != 0 || last_line(out).empty()) throw std::runtime_error(search_error("voids", err, code));
        std::shared_ptr<ex::VoidCatalogue> cat;
        try {
            cat = std::make_shared<ex::VoidCatalogue>(ex::read_catalogue(lamina::parse_json(last_line(out)).as_object()));
        } catch (const std::exception&) {
            throw std::runtime_error(ex::kUnreadable);
        }
        if (o) {
            const std::string why = ex::frame_mismatch(*cat, *o);
            if (!why.empty()) throw std::runtime_error(why);
        }
        cache_[key] = Entry{cat, ""};
        if (key.size() > 9 && key.substr(key.size() - 9) == "|0.000000") sync();     // production: now known in Mpc
    } catch (const std::exception& e) {
        if (quiet) cache_.erase(key), ahead_failed_.insert(key);        // (asked for later: tried again, and said then)
        else cache_[key] = Entry{nullptr, e.what()};
    }
    note();
    count_note();
    if (changed && !quiet) changed();
    request();          // (the output or smoothing changed while it ran)
    next();             // a grid panel's catalogue waiting
    if (quiet && ahead_done) ahead_done();
}

std::vector<int64_t> VoidsPanel::rows(const ex::VoidCatalogue& c) const {
    std::vector<int64_t> r = ex::void_rows(c, ellipsoids() ? "_r_ell" : "_r_v", rmin_->value(), rmax_->value());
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
        const ex::VoidSet v = ex::void_set(c, rows(c), ellipsoids() ? "ellipsoid" : "sphere", dashed());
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
    if (k) pick_row(*k);
    else if (picked_) unpick();
    return k.has_value();
}

std::string VoidsPanel::line() const {
    const auto row = picked_row();
    const Entry* e = row ? entry() : nullptr;
    return e && e->cat ? ex::void_line(*e->cat, *row, ellipsoids(), dashed()) : "";
}

std::optional<std::array<double, 3>> VoidsPanel::picked_centre() const {
    const auto row = picked_row();
    const Entry* e = row ? entry() : nullptr;
    return e && e->cat ? std::optional(e->cat->centres[size_t(*row)]) : std::nullopt;
}

std::optional<VoidMark> VoidsPanel::mark() const {
    const auto row = picked_row();
    if (!row) return std::nullopt;
    VoidMark m;
    m.text = QString::number(*row);
    for (const auto& k : shown_.circles)
        if (k.k == *row) m.outlines.push_back({k.x, k.y, k.rx, k.ry, 0.0, false});
    for (const auto& k : shown_.ellipses)
        if (k.k == *row) m.outlines.push_back({k.x, k.y, k.rx, k.ry, k.angle, false});
    for (const auto& k : shown_.dashed)
        if (k.k == *row) m.outlines.push_back({k.x, k.y, k.rx, k.ry, 0.0, true});
    for (const auto& k : shown_.marks)
        if (k.k == *row) m.marks.push_back({k.x, k.y, k.own});
    return m;
}

void VoidsPanel::drop_hidden() {
    const auto row = picked_row();
    const Entry* e = row ? entry() : nullptr;
    if (!e || !e->cat) return;
    const std::vector<int64_t> r = rows(*e->cat);
    if (std::find(r.begin(), r.end(), *row) == r.end()) unpick();
}

// the chosen void's details
void VoidsPanel::show_picked() {
    const Entry* e = picked_ ? entry() : nullptr;
    const bool any = e && e->cat;
    info_->setText(any ? qs(ex::void_info(*e->cat, picked_->second)) : QString());
    form_->setRowVisible(info_, any);
    if (picked) picked();
}

void VoidsPanel::density_button() {
    const Entry* e = tick_->isChecked() ? entry() : nullptr;          // (its row is shown with the tick only)
    const auto why = e && e->cat && !e->cat->centres.empty() && density_state ? density_state(e->cat->sigma) : std::nullopt;
    density_->setVisible(why.has_value());
    if (why) set_use(density_, true, *why);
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

bool VoidsPanel::ellipsoids() const {
    const QString s = shape_->currentData().toString();
    return s != "sphere" && s != "radii";
}

bool VoidsPanel::dashed() const {
    const QString s = shape_->currentData().toString();
    return s == "both" || s == "radii";
}

void VoidsPanel::restore_old(const json::object& d) {
    const json::value* v = d.if_contains("void_dashed");
    if (v && v->is_bool() && v->as_bool()) shape_->setCurrentIndex(shape_->findData(ellipsoids() ? "both" : "radii"));
}

std::optional<int64_t> VoidsPanel::picked_row() const {
    if (!picked_ || !out_ || picked_->first != key_of(*out_, sigma_now_)) return std::nullopt;
    return picked_->second;
}

void VoidsPanel::pick_row(int64_t row) {
    const Entry* e = entry();
    if (!e || !e->cat || row < 0 || row >= int64_t(e->cat->size())) return;
    picked_ = {key_of(*out_, sigma_now_), row};
    show_picked();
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
    const auto& base = ellipsoids() ? c.shown_ell : c.shown;
    int64_t n = 0;
    for (bool b : base) n += b;
    const int64_t kept = int64_t(rows(c).size());
    count_->setText(qs((kept == n ? "" : std::to_string(kept) + " of ") + std::to_string(n) + (n == 1 ? " void" : " voids")));
}

std::string VoidsPanel::state_text() const {
    if (!on()) return "no voids: tick Voids under Overlays";
    const std::string why = why_not();
    if (!why.empty()) return "no voids: " + why;
    const Entry* e = entry();
    if (!e) return refused_.empty() ? "finding the voids…" : refused_;
    if (!e->cat) return "no voids: " + e->error;
    if (!rows(*e->cat).empty()) return "";
    const auto& base = ellipsoids() ? e->cat->shown_ell : e->cat->shown;
    return std::find(base.begin(), base.end(), true) == base.end() ? "no voids at this smoothing"
                                                                   : "no voids of this size and depth";
}

void VoidsPanel::note() {
    std::string t;
    if (tick_->isChecked() && out_ && why_not().empty()) {
        if (proc_) {
            t = fmt("Finding the voids: %.0f s ", now_s() - t0_) + (est_ ? "of " + times::about(*est_) : "so far");
        } else if (const Entry* e = entry()) {
            if (!e->cat) t = "No voids: " + e->error;
            else {
                const ex::VoidCatalogue& c = *e->cat;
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
    if (!e || !e->cat || rows.empty()) throw std::runtime_error("no voids on the map");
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
