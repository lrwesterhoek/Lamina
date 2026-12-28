#include "explore_server_ui.h"

#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include "../posix_compat.h"

#include "../analysis/util.h"
#include "explore_zoom_ui.h"
#include "folders.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;

namespace {
const char* const kSnapshotText = "Snapshot…";
const char* const kIcsText = "ICs…";

const ex::OutputSet& run_of(const ex::OutputSet& o) { return o.parent ? *o.parent : o; }

// free space on the disk of 'path' (its nearest existing ancestor), in bytes; inf when it cannot be read
double free_bytes(const std::string& path) {
    fs::path p(path);
    std::error_code ec;
    while (!fs::exists(p, ec) && p != p.parent_path()) p = p.parent_path();
    const double b = disk_free_bytes(p.generic_string());
    return b > 0 ? b : std::numeric_limits<double>::infinity();
}

std::string tail_of(const std::string& path, size_t n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    const std::streamoff from = size > std::streamoff(n) ? size - std::streamoff(n) : 0;
    in.seekg(from);
    std::string s(size_t(size - from), '\0');
    in.read(s.data(), std::streamsize(s.size()));
    return s;
}

}  // namespace

ServerPanel::ServerPanel(QVBoxLayout* page, QWidget* owner, std::string repo, std::function<std::string()> data_root)
    : QObject(owner), owner_(owner), repo_(std::move(repo)), data_root_(std::move(data_root)) {
    group_ = new Collapsible("Tessellation", "", nullptr, [this] { return state_ ? state_text() : std::string(); });
    auto* f = form_ = group_->form();
    auto* srow = new QHBoxLayout;
    snapshot_ = new ElidedLabel("—");
    srow->addWidget(snapshot_, 1);
    auto* snap_btn = new QToolButton;
    snap_btn->setText(kSnapshotText);
    connect(snap_btn, &QToolButton::clicked, this, [this] { choose_snapshot(); });
    srow->addWidget(snap_btn);
    f->addRow("Snapshot", srow);
    ics_row_ = new QWidget;
    auto* irow = new QHBoxLayout(ics_row_);
    irow->setContentsMargins(0, 0, 0, 0);
    ics_ = new ElidedLabel("—");
    irow->addWidget(ics_, 1);
    ics_btn_ = new QToolButton;
    ics_btn_->setText(kIcsText);
    connect(ics_btn_, &QToolButton::clicked, this, [this] { choose_ics(); });
    irow->addWidget(ics_btn_);
    f->addRow("Initial conditions", ics_row_);
    auto* brow = new QHBoxLayout;
    state_ = new QLabel;
    state_->setWordWrap(true);
    brow->addWidget(state_, 1);
    btn_ = new QPushButton(ex::kTessBuildText);
    connect(btn_, &QPushButton::clicked, this, [this] { button(); });
    brow->addWidget(btn_, 0, Qt::AlignTop);
    f->addRow(brow);
    page->addWidget(group_);
    ahead_timer_ = new QTimer(this);
    ahead_timer_->setSingleShot(true);
    connect(ahead_timer_, &QTimer::timeout, this, [this] {
        if (!current_ || shut_ || starting_ || checking_ || ahead_ || running_for(current_.get())) return;
        (void)run_of(*current_).is_ps();
        off_window([this, n = ++ahead_no_, o = current_, c = choice()] {
            const auto k = std::make_shared<Check>(check_of(o, c));
            if (!k->look.missed && k->small && k->look.quick && k->look.tess.ready)
                QMetaObject::invokeMethod(this, [this, n, k] {
                    if (n == ahead_no_) begin_ahead(*k);
                }, Qt::QueuedConnection);
        });
    });
    build_timer_ = new QTimer(this);
    build_timer_->setInterval(500);
    connect(build_timer_, &QTimer::timeout, this, [this] { poll_build(); });
    on_folders_changed([self = QPointer<ServerPanel>(this)] {
        if (self) self->drop_ahead(), self->refresh();
    });
    thread_ = std::thread([this] { loop(); });
    files_thread_ = std::thread([this] {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> l(files_m_);
                files_cv_.wait(l, [this] { return files_stop_ || !files_jobs_.empty(); });
                if (files_stop_) return;
                job = std::move(files_jobs_.front());
                files_jobs_.pop_front();
            }
            try {
                job();
            } catch (const std::exception&) {
            }
        }
    });
}

ServerPanel::~ServerPanel() {
    // end the running server's process (and a build in progress), so a request the thread is blocked in returns at once
    shut_ = true;
    zoom_cancel_ = true;
    for (int pid : {spawn_pid_.load(), server_pid_.load()})
        if (pid > 0) ::kill(pid, SIGKILL);
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        jobs_.clear();
    }
    cv_.notify_all();
    if (taking_) taking_->stop();
    if (ahead_) ahead_->stop();
    std::deque<std::function<void()>> left;
    {
        std::lock_guard<std::mutex> l(files_m_);
        files_stop_ = true;
        left.swap(files_jobs_);
    }
    files_cv_.notify_all();
    if (files_thread_.joinable()) files_thread_.join();
    if (thread_.joinable()) thread_.join();
    if (!log_path_.empty()) ::unlink(log_path_.c_str());
}

void ServerPanel::post(std::function<void()> job) {
    {
        std::lock_guard<std::mutex> l(m_);
        jobs_.push_back(std::move(job));
    }
    cv_.notify_all();
}

void ServerPanel::loop() {
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || !points_.empty() || !jobs_.empty(); });
            if (stop_) break;
            if (!points_.empty()) {
                job = std::move(points_.front().second);
                points_.erase(points_.begin());
            } else {
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
        }
        try {
            job();
        } catch (const std::exception&) {      // (a click's: said by itself)
        }
    }
    if (est_) {
        try {
            est_->close();
        } catch (...) {
        }
        est_.reset();
    }
}

// (on the server's own thread, in the middle of a point zoom) the points that wait; their server gone: the zoom's end too
void ServerPanel::answer_points() {
    std::vector<std::pair<std::string, std::function<void()>>> waiting;
    {
        std::lock_guard<std::mutex> l(m_);
        waiting.swap(points_);
    }
    for (const auto& [what, ask] : waiting) ask();
}

// (on the server's own thread) the loaded tessellation let go, its process ended
void ServerPanel::release() {
    if (est_) {
        try {
            est_->close();
        } catch (...) {
        }
        est_.reset();
    }
    server_pid_ = -1;
}

bool ServerPanel::same(const ex::OutputSet* a, const ex::OutputSet* b) { return a && b && a->root == b->root; }

namespace {
// a file chosen by hand holds for the outputs of one snapshot folder (its initial conditions: of the simulation), or for a
// run of its own file
std::string files_key(const ex::OutputSet& o0) {
    const ex::OutputSet& o = run_of(o0);
    return o.sidecar() ? o.root : o.dir;
}
std::string ics_key(const ex::OutputSet& o0) {
    const ex::OutputSet& o = run_of(o0);
    return o.sidecar() ? o.root : fs::path(o.dir).parent_path().generic_string();
}
bool is_file(const std::string& path) {
    std::error_code ec;
    return !path.empty() && fs::is_regular_file(path, ec);
}
}  // namespace

void ServerPanel::off_window(std::function<void()> job) {
    {
        std::lock_guard<std::mutex> l(files_m_);
        files_jobs_.push_back(std::move(job));
    }
    files_cv_.notify_all();
}

ServerPanel::Choice ServerPanel::choice() const {
    return {repo_, data_root_ ? data_root_() : std::string(), snapshots_, ics_by_, moved_, {folders().tessellation, folders().scratch}};
}

std::pair<std::string, std::string> ServerPanel::chosen(const ex::OutputSet& o) const { return chosen_of(o, choice()); }

std::function<std::string(const ex::OutputSet&)> ServerPanel::ics_finder() const {
    return [c = choice()](const ex::OutputSet& o) { return chosen_of(o, c).second; };
}

std::pair<std::string, std::string> ServerPanel::chosen_of(const ex::OutputSet& o, const Choice& c) {
    const auto one = [](const std::map<std::string, std::string>& by, const std::string& key) {
        const auto it = by.find(key);
        return it != by.end() && is_file(it->second) ? it->second : std::string();      // (gone since: the one it finds)
    };
    return {one(c.snapshots, files_key(o)), one(c.ics, ics_key(o))};
}

ex::TessFolders ServerPanel::folders_of(const std::string& snapshot, const Choice& c) {
    ex::TessFolders f = c.folders;
    std::error_code ec;
    if (const auto it = c.moved.find(snapshot); f.chosen.empty() && it != c.moved.end() && fs::is_directory(it->second, ec))
        f.chosen = it->second;
    return f;
}

boost::json::object ServerPanel::state() const {
    boost::json::object d;
    for (const auto& [name, by] : {std::pair("snapshots", &snapshots_), std::pair("ics", &ics_by_), std::pair("moved", &moved_)}) {
        boost::json::object o;
        for (const auto& [k, v] : *by) o[k] = v;
        if (!o.empty()) d[name] = o;
    }
    return d;
}

void ServerPanel::restore_state(const boost::json::object& d) {
    for (const auto& [name, by] : {std::pair("snapshots", &snapshots_), std::pair("ics", &ics_by_), std::pair("moved", &moved_)})
        if (const auto* v = d.if_contains(name); v && v->is_object())
            for (const auto& kv : v->as_object())
                if (kv.value().is_string()) (*by)[std::string(kv.key())] = std::string(kv.value().as_string());
    refresh();
}

std::function<ex::PlanOptions()> ServerPanel::plan_finder(std::shared_ptr<const ex::OutputSet> o) const {
    ex::PlanOptions po;
    po.repo = repo_;
    if (running_for(o.get())) po.server_partitions = n_partitions();
    if ((running_ || starting_) && same(server_output_.get(), o.get())) po.cache_dir = server_cache_;
    return [po, o = std::move(o), c = choice()]() mutable {
        std::tie(po.snapshot, po.ics) = chosen_of(*o, c);
        po.ic_roots = ex::ic_search_roots(c.data_root);
        const auto kw = ex::server_settings(run_of(*o), po.snapshot, po.ics, po.ic_roots);
        po.folders = folders_of(kw ? kw->snapshot : "", c);
        return po;
    };
}

ex::ServerPlan ServerPanel::plan_of(const ex::OutputSet& o, const Choice& c) {
    ex::ServerInputs in;
    in.repo = c.repo;
    std::tie(in.snapshot, in.ics) = chosen_of(o, c);
    in.ic_roots = ex::ic_search_roots(c.data_root);
    const auto kw = ex::server_settings(run_of(o), in.snapshot, in.ics, in.ic_roots);
    in.folders = folders_of(kw ? kw->snapshot : "", c);
    const char* flat = std::getenv("LAMINA_FLAT_MESH");
    in.flat_mesh = !(flat && std::string(flat) == "0");
    if (const char* p = std::getenv("LAMINA_SERVER_PARTITION")) in.partition = std::atoi(p);   // tests: a composite
    return ex::server_plan(o, in);
}

std::pair<std::string, std::string> ServerPanel::files(const ex::OutputSet& o) const {
    const ex::ServerPlan p = plan(o);
    return p.kw ? std::make_pair(p.kw->snapshot, p.kw->lagrangian_input) : std::pair<std::string, std::string>();
}

// Another file chosen by hand: a tessellation loaded or loading from the one before goes ('had': what the output shown
// was read from)
void ServerPanel::rechosen(const std::pair<std::string, std::string>& had) {
    drop_ahead();
    if (checking_) cancel_load();
    if ((running_ || starting_) && server_output_ && files(*server_output_) != server_files_) {
        if (starting_) cancel_load();
        else unload();
    }
    refresh();
    if (files_changed && files(*current_) != had) files_changed();
}

std::string ServerPanel::phase() const { return starting_ || checking_ ? "starting" : running_ ? "running" : "stopped"; }

bool ServerPanel::running_for(const ex::OutputSet* o) const { return running_ && same(server_output_.get(), o); }

int ServerPanel::n_partitions() const { return running_ ? parts_.load() : 0; }

std::string ServerPanel::state_text() const { return ss(state_->text()); }
std::string ServerPanel::snapshot_path() const {
    return snapshot_->full_text() == "not found" ? std::string() : ss(snapshot_->toolTip());
}
std::string ServerPanel::button_text() const { return btn_->isHidden() ? std::string() : ss(btn_->text()); }
bool ServerPanel::group_open() const { return group_->is_open(); }

QWidget* ServerPanel::widget(const std::string& name) const {
    if (name == "snapshot") return snapshot_;
    if (name == "ics") return ics_btn_;
    if (name == "button") return btn_;
    if (name == "state") return state_;
    if (name == "group") return group_;
    return nullptr;
}

std::string ServerPanel::why_not(const ex::OutputSet& o) {
    const ex::ServerPlan& p = known(o).plan;
    return !p.kw ? std::string(ex::kNoSnapshotText) : p.problem;
}

bool ServerPanel::at_hand(const ex::OutputSet& o) { return running_for(&o) || known(o).quick; }

std::string ServerPanel::to_do(const ex::OutputSet& o) { return known(o).tess.complete ? "load" : "build"; }

ServerPanel::Remedy ServerPanel::remedy(const ex::OutputSet& o) {
    if (starting_ || checking_) return {ex::kTessCancelText, ""};
    const bool here = same(&o, current_.get());
    if (here && !(look_ && same(look_->o.get(), &o))) return {};       // (its files are still looked at)
    const Look& l = here ? *look_ : known(o);
    if (!l.plan.kw) return {kSnapshotText, "snapshot"};
    if (!l.plan.problem.empty()) return {kIcsText, "initial conditions"};
    return {l.tess.complete ? ex::kTessLoadText : ex::kTessBuildText, ""};
}

void ServerPanel::press(std::function<void()> then) {
    if (!current_) return;
    if (starting_ || checking_) {
        cancel_load();
        if (then) then();
        return;
    }
    if (std::exchange(pressed_, true)) return;            // (twice, and the first still waits for its look)
    refresh();                                            // (as it is at this moment: the button said what it was)
    once_looked([this, then = std::move(then)] {
        pressed_ = false;
        const std::string what = remedy(*current_).button;
        if (what == kSnapshotText) {
            choose_snapshot();
        } else if (what == kIcsText) {
            choose_ics();
        } else if (!starting_ && !checking_) {
            note_.clear();
            start(true);
        }
        if (then) then();
    });
}

void ServerPanel::once_looked(std::function<void()> then) {
    if (looking_) after_look_.emplace_back(current_, std::move(then));
    else then();
}

bool ServerPanel::has(const ex::OutputSet* o) const {
    return ((running_ || starting_) && same(server_output_.get(), o)) || same(checking_.get(), o);
}

void ServerPanel::open_group() { group_->set_open(true); }

void ServerPanel::need() {
    if (current_)
        once_looked([this] {
            if (!has(current_.get()) && look_ && !look_->quick) open_group();
        });
}

void ServerPanel::say(const std::string& text) {
    state_->setText(qs(text));
    group_->update_summary();
}

void ServerPanel::set_output(std::shared_ptr<const ex::OutputSet> o) {
    const bool other = !same(o.get(), current_.get()), zoomed = other && current_ && zoomed_ == current_->root;
    current_ = std::move(o);
    if (other) drop_ahead(), pressed_ = false, after_look_.clear();
    refresh();
    if (zoomed) load_ahead(1500);            // (point values were asked for on the one before: likely on this one too)
}

ServerPanel::Look ServerPanel::look_at(std::shared_ptr<const ex::OutputSet> o, const Choice& c) {
    Look l;
    l.plan = plan_of(*o, c);
    if (const auto& kw = l.plan.kw) {
        const std::string& lag = kw->lagrangian_input;
        l.ics = !l.plan.problem.empty() ? "not found"
                : !lag.empty()          ? fs::path(lag).filename().generic_string()
                : kw->phase_space && ex::has_initial_coordinates(kw->snapshot) == std::optional<bool>(true) ? "in the snapshot"
                                                                                                                 : "—";
    }
    l.tess = ex::tess_state(l.plan);
    l.quick = ex::tess_quick(l.plan, l.tess);
    l.line = ex::tessellation_text(l.plan, l.tess);
    l.o = std::move(o);
    return l;
}

void ServerPanel::look_now() {
    looks_.drop("look");                     // (one under way is not needed)
    const bool waited = std::exchange(looking_, false);
    look_ = look_at(current_, choice());
    if (waited) QMetaObject::invokeMethod(this, [this] { seen(); }, Qt::QueuedConnection);
}

// the files of the output shown are looked at: what waited for that
void ServerPanel::seen() {
    if (looking_) return;                    // (again: then)
    const auto waited = std::exchange(after_look_, {});
    for (const auto& [o, then] : waited)
        if (same(o.get(), current_.get())) then();       // (listed again meanwhile: the same output)
    if (looked) looked();
}

std::string ServerPanel::seen_missing(const ex::OutputSet& o) const {
    if (starting_ || checking_ || looking_ || !look_ || !same(look_->o.get(), &o)) return "";
    return !look_->plan.kw ? "snapshot" : look_->plan.problem.empty() ? "" : "initial conditions";
}

const ServerPanel::Look& ServerPanel::known(const ex::OutputSet& o) {
    if (!same(&o, current_.get())) {         // (not the output shown: looked at now)
        static const auto none = [](const ex::OutputSet*) {};
        aside_ = look_at(std::shared_ptr<const ex::OutputSet>(&o, none), choice());
        aside_->o.reset();
        return *aside_;
    }
    if (looking_ || !look_ || !same(look_->o.get(), &o)) {
        look_now();
        show();
    }
    return *look_;
}

void ServerPanel::refresh() {
    show();
    if (!current_) return;
    looking_ = true;
    looks_.ask("look", [this, o = current_, c = choice()]() -> Looks::Then {
        const auto l = std::make_shared<Look>();
        try {
            *l = look_at(o, c);
        } catch (const std::exception&) {    // (a folder that went meanwhile)
            l->o = o;
        }
        return [this, l] {
            came_ = look_ && same(look_->o.get(), l->o.get()) && !look_->quick && l->quick;
            look_ = std::move(*l);
            looking_ = false;
            show();
            seen();
        };
    });
}

void ServerPanel::show() {
    const ex::OutputSet* o = current_.get();
    const std::string ph = phase();
    const Look* l = o && look_ && same(look_->o.get(), o) ? &*look_ : nullptr;      // (none yet: as it was, for a moment)
    const bool has = l && l->plan.kw;
    if (has) {
        form_->setRowVisible(ics_row_, l->plan.kw->phase_space);
        snapshot_->set_full_text(qs(fs::path(l->plan.kw->snapshot).filename().generic_string()));
        snapshot_->setToolTip(qs(l->plan.kw->snapshot));
        ics_text_ = l->ics;
        ics_->set_full_text(qs(ics_text_));
        ics_->setToolTip(qs(l->plan.kw->lagrangian_input));
    } else if (l || !o) {
        form_->setRowVisible(ics_row_, false);
        snapshot_->set_full_text("not found");
        ics_text_ = "not found";
        ics_->set_full_text(qs(ics_text_));
    }
    const bool mine = o && same(server_output_.get(), o);
    btn_->setVisible(true);
    if (ph == "starting") {
        btn_->setText(ex::kTessCancelText);
        btn_->setEnabled(true);
    } else if (ph == "running" && mine) {
        btn_->setText(ex::kTessUnloadText);
        btn_->setEnabled(true);
        say("Loaded: " + info_);
    } else if (l || !o) {
        const bool noted = !note_.empty() && o && note_for_ == o->root, ok = l && l->plan.ok();
        btn_->setText(l && l->tess.complete ? ex::kTessLoadText : ex::kTessBuildText);
        btn_->setEnabled(ok);
        btn_->setVisible(ok && (!l->quick || noted));      // (a click on the map or a zoom loads it)
        std::string line = noted ? note_ : l ? l->line : std::string();
        if (!noted) {
            note_.clear();
            state_->setToolTip("");
        }
        if (ph == "running") {                   // loaded for another output: its memory is still held
            line += " · still loaded: " + (server_output_ ? server_output_->title : "another output");
            btn_->setText(ex::kTessUnloadText);
            btn_->setEnabled(true);
            btn_->setVisible(true);
        }
        say(line);
    }
}

void ServerPanel::set_note(const std::string& text) {
    note_ = text;
    note_for_ = current_ ? current_->root : "";
    refresh();
}

void ServerPanel::cancel_load() {
    if (checking_) {                                // (nothing has begun: at once)
        check_no_++;
        const auto o = std::exchange(checking_, nullptr);
        cancelled_for(o->root);
        return;
    }
    if (!starting_) return;
    after_load_.clear();
    start_cancelled_ = true;                        // the build's start() then fails: reported as cancelled
    if (taking_) taking_->stop();
    if (const int pid = spawn_pid_.load(); pid > 0) ::kill(pid, SIGKILL);
}

void ServerPanel::button() {
    if (starting_ || checking_) {
        cancel_load();
        return;
    }
    if (running_) {
        unload();
        return;
    }
    note_.clear();
    start(true);
}

// (said at once, not when the process has ended: a click made meanwhile waits for the next load)
void ServerPanel::unload() {
    running_ = false;
    parts_ = 0;
    post([this] { release(); });
    refresh();
    if (stopped) stopped();
}

bool ServerPanel::load_then(std::shared_ptr<const ex::OutputSet> o, std::function<void()> then, std::function<void()> otherwise, bool look_again) {
    if (running_ && same(server_output_.get(), o.get())) {
        then();
        return true;
    }
    if ((starting_ && same(server_output_.get(), o.get())) || same(checking_.get(), o.get())) {
        after_load_.push_back({std::move(o), std::move(then), std::move(otherwise)});
        return true;
    }
    if (starting_ || checking_ || !o || !same(o.get(), current_.get())) return false;
    if (!looking_ && look_ && same(look_->o.get(), o.get()) && !(look_again ? look_->plan.ok() : look_->quick)) {
        refresh();                                   // (made elsewhere since? 'looked' says)
        return false;
    }
    after_load_ = {{o, std::move(then), std::move(otherwise)}};
    start(false);
    return starting_ || checking_;
}

// What loading or building o's tessellation takes, and where a build goes
ServerPanel::Check ServerPanel::check_of(std::shared_ptr<const ex::OutputSet> o, const Choice& c) {
    Check k;
    const RememberedOnly known_ones;           // (HDF5: see refresh)
    k.look = look_at(std::move(o), c);
    ex::ServerPlan& p = k.look.plan;
    k.look.missed = known_ones.missed();
    if (!p.ok() || k.look.missed) return k;
    weigh(k, c);
    k.look.missed = known_ones.missed();
    return k;
}

void ServerPanel::weigh(Check& k, const Choice& c) {
    ex::ServerPlan& p = k.look.plan;
    const ex::ServerSettings& kw = *p.kw;
    std::string cache = p.cache_dir;
    const auto cost = server_cost(kw.snapshot, kw.phase_space);
    const TessState& st = k.look.tess;
    const double room = free_bytes(cache), need_bytes = cost ? ex::cache_need_gb(p, *cost) * gb::kDisk : 0.0;
    if (cost && c.folders.chosen.empty() && room < 1.1 * need_bytes && !st.built) {
        // no Tessellation folder is set and the disk has no room (and holds none of it yet): the roomiest other disk with
        // simulations
        std::string best;
        double best_free = -1;
        for (const auto& r : ex::ic_search_roots(c.data_root)) {
            std::error_code ec;
            if (!fs::is_directory(r, ec) || ::access(r.c_str(), W_OK) != 0 ||
                r.find("Mobile Documents") != std::string::npos)
                continue;
            const double f = free_bytes(r);
            if (f > best_free) best = r, best_free = f;
        }
        if (!best.empty() && best_free >= 1.1 * need_bytes) {
            k.moved = true;
            cache = lamina::tessellation_folder(best);
            p.cache_dir = cache;
            p.opts.tessellation_cache = cache;
        }
    }
    k.need_bytes = need_bytes;
    k.no_room = free_bytes(cache) < 1.1 * need_bytes;
    k.builds = cost && cost->split && !st.ready;
    if (k.builds) {
        if (!st.complete) k.takes.time = times::expect(ex::build_work(p));
        k.takes.disk_bytes = need_bytes, k.takes.folder = cache;
    }
    // (compact copies are mapped: the pages a request touches, which the system takes back. A grid run's own split of a smaller
    // snapshot is too: only the reading of the snapshot, 132 bytes a particle at most)
    const bool mapped = st.ready && p.opts.flat_mesh && !st.split.empty();
    if (cost) k.takes.memory_gb = cost->split ? (mapped ? 0 : cost->budget_gb)
                                  : mapped ? std::min(cost->single_gb, 132. * double(cost->particles) / gb::kMemory)
                                           : cost->single_gb;
    // (start_ok asks for the runs again: remembered for a moment)
    const bool runs = !machine::dtfe_processes().runs.empty();
    k.small = mapped && !runs && k.takes.memory_gb && *k.takes.memory_gb * gb::kMemory < available_memory_bytes() / 8;
}

void ServerPanel::start(bool confirm) {
    if (!current_ || shut_ || checking_) return;
    if (ahead_ && same(ahead_->o.get(), current_.get())) {     // (loaded already, or nearly)
        const auto a = std::exchange(ahead_, nullptr);
        begin(current_, a->plan, a->tess, a);
        return;
    }
    const Look* l = !looking_ && look_ && same(look_->o.get(), current_.get()) ? &*look_ : nullptr;       // (none: the check looks)
    if (l && !l->plan.ok()) return;
    checking_ = current_;
    build_ready_ = !l || l->tess.ready;
    show();
    say(l && !l->quick && !confirm ? "Looking at its files…" : build_ready_ ? "Loading…" : "Building…");
    off_window([this, confirm, n = ++check_no_, o = current_, c = choice()] {
        const auto k = std::make_shared<Check>(check_of(o, c));
        QMetaObject::invokeMethod(this, [this, confirm, n, k] {
            if (n == check_no_ && checking_) checked(std::move(*k), confirm);
        }, Qt::QueuedConnection);
    });
}

void ServerPanel::checked(Check k, bool confirm) {
    if (k.look.missed) {
        k.look = look_at(checking_, choice());
        if (k.look.plan.ok()) weigh(k, choice());
    }
    const TessState& st = k.look.tess;
    const uint64_t n = check_no_;
    const bool go = k.look.plan.ok() && (confirm || k.look.quick) &&
                    start_ok(owner_, st.complete ? "Load the tessellation" : "Build the tessellation", k.takes,
                             confirm && k.builds && (!k.takes.time || k.takes.is_long() || k.no_room));
    if (n != check_no_) return;                      // (cancelled under the question)
    const auto o = std::exchange(checking_, nullptr);
    std::error_code ec;
    if (go) fs::create_directories(k.look.plan.cache_dir, ec);
    if (!go || ec) {
        const auto waiting = std::exchange(after_load_, {});
        if (ec) {
            set_note("Cannot make the tessellation folder: " + ec.message());
            if (failed) failed(note_);
        } else if (k.look.quick) {
            set_note(st.complete ? "Not loaded" : "Not built");    // (its button shows)
        } else {
            refresh();
        }
        if (!ec && not_started) not_started();
        for (const auto& w : waiting)
            if (w.otherwise) w.otherwise();
        return;
    }
    if (k.moved) moved_[k.look.plan.kw->snapshot] = k.look.plan.cache_dir;
    begin(o, k.look.plan, st);
}

namespace {
std::string new_log() {
    std::string tmpl = (fs::temp_directory_path() / "lamina-explore-XXXXXX.log").generic_string();
    const int fd = mkstemps(tmpl.data(), 4);
    if (fd >= 0) ::close(fd);
    return fd >= 0 ? tmpl : std::string();
}
}  // namespace

void ServerPanel::Ahead::stop() {
    stopped = true;
    if (const int p = pid.load(); p > 0) ::kill(p, SIGKILL);
}

ServerPanel::Ahead::~Ahead() {
    stop();
    if (thread.joinable()) thread.join();
    est.reset();
    if (!log.empty()) ::unlink(log.c_str());
}

void ServerPanel::load_ahead(int ms) {
    static const bool none = std::getenv("LAMINA_NO_QUIET_WORK") != nullptr;
    if (!none && !ahead_) ahead_timer_->start(ms);
}

void ServerPanel::drop_ahead() {
    ahead_timer_->stop();
    ahead_no_++;
    if (!ahead_) return;
    ahead_->stop();
    off_window([a = std::exchange(ahead_, nullptr)] {});       // (its thread's end waited for there)
}

void ServerPanel::begin_ahead(const Check& k) {
    if (shut_ || starting_ || checking_ || ahead_ || !same(k.look.o.get(), current_.get()) || running_for(current_.get())) return;
    const auto a = std::make_shared<Ahead>();
    a->o = current_, a->plan = k.look.plan, a->tess = k.look.tess, a->log = new_log();
    a->thread = std::thread([a = a.get()] {
        try {
            QueryServerOptions q = a->plan.options();
            q.log_path = a->log;
            q.on_spawn = [a](int pid) {
                a->pid = pid;
                if (a->stopped) ::kill(pid, SIGKILL);
            };
            a->est = std::make_unique<QueryServer>(q);
        } catch (const std::exception&) {      // (asked for, it is loaded anew, and that says why not)
        }
    });
    ahead_ = a;
}

// o's tessellation loaded on the server's own thread, the one before let go ('ahead': the one that is loaded, or on its way)
void ServerPanel::begin(std::shared_ptr<const ex::OutputSet> o, const ex::ServerPlan& p, const TessState& st, std::shared_ptr<Ahead> ahead) {
    if (!log_path_.empty()) ::unlink(log_path_.c_str());       // the previous load's log
    log_path_ = ahead ? std::exchange(ahead->log, "") : new_log();
    server_output_ = std::move(o);
    server_files_ = {p.kw->snapshot, p.kw->lagrangian_input};
    server_cache_ = p.cache_dir;
    taking_ = ahead;
    running_ = false;                          // the tessellation loaded before goes first: one at a time in memory
    parts_ = 0;
    if (on_load_start) on_load_start();
    note_.clear();
    starting_ = true;
    start_cancelled_ = false;
    build_t0_ = std::chrono::steady_clock::now();
    build_ready_ = st.ready;
    show();
    say(build_ready_ ? "Loading…" : "Building…");
    build_timer_->start();
    auto opts = std::make_shared<ex::ServerPlan>(p);
    const std::string log = log_path_;
    post([this, opts, log, st, ahead = std::move(ahead), t0 = build_t0_] {
        release();
        try {
            if (const char* d = std::getenv("LAMINA_TEST_START_DELAY_MS"))   // tests: time to press Cancel
                for (int ms = std::atoi(d); ms > 0 && !start_cancelled_.load(); ms -= 10)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (start_cancelled_.load()) throw std::runtime_error(ex::kCancelled);
            std::unique_ptr<QueryServer> s;
            if (ahead) {
                ahead->thread.join();
                ahead->pid = -1;
                if (ahead->est && ahead->est->running()) s = std::move(ahead->est);
            }
            if (!s && start_cancelled_.load()) throw std::runtime_error(ex::kCancelled);
            if (!s) {
                QueryServerOptions q = opts->options();
                q.log_path = log;
                q.on_spawn = [this](int pid) {
                    spawn_pid_ = pid;
                    if (start_cancelled_.load()) ::kill(pid, SIGKILL);   // Cancel came before the process
                };
                s = std::make_unique<QueryServer>(q);
            }
            if (start_cancelled_.load()) {                          // ... or after it was ready
                try {
                    s->close();
                } catch (...) {
                }
                throw std::runtime_error(ex::kCancelled);
            }
            server_pid_ = s->pid();
            parts_ = int(s->n_partitions ? s->n_partitions : 1);
            const std::string info = ex::loaded_text(*s);
            ex::record_build(*opts, st, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            est_ = std::move(s);
            spawn_pid_ = -1;
            QMetaObject::invokeMethod(this, [this, info] { on_started(info); }, Qt::QueuedConnection);
        } catch (const std::exception& e) {
            spawn_pid_ = -1;
            const std::string full = e.what();
            if (start_cancelled_.load()) {
                std::cerr << "the tessellation build was cancelled" << std::endl;     // (the app's log)
                QMetaObject::invokeMethod(this, [this] { on_cancelled_start(); }, Qt::QueuedConnection);
            } else {
                std::cerr << "the tessellation failed to load: " << full << std::endl;
                QMetaObject::invokeMethod(this, [this, full] { on_failed_start(full); }, Qt::QueuedConnection);
            }
        }
    });
}

void ServerPanel::poll_build() {
    if (!starting_ || log_path_.empty()) {
        build_timer_->stop();
        return;
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - build_t0_).count();
    if (same(server_output_.get(), current_.get()))
        say(ex::build_progress(tail_of(log_path_, 20000), el, build_ready_));
    if (progressed) progressed();
}

void ServerPanel::on_started(const std::string& info) {
    starting_ = false;
    taking_.reset();
    build_timer_->stop();
    running_ = true;
    info_ = info;
    refresh();
    if (status) status("Tessellation loaded");
    auto waiting = std::move(after_load_);
    after_load_.clear();
    for (auto& w : waiting)                        // a click or a point zoom that asked for it
        if (same(w.o.get(), server_output_.get())) w.then();
    if (started) started();
}

// Cancel pressed while it built or loaded: no failure and no reason, the build's log stays for its progress
void ServerPanel::on_cancelled_start() {
    starting_ = false;
    start_cancelled_ = false;
    taking_.reset();
    build_timer_->stop();
    cancelled_for(server_output_ ? server_output_->root : "");
}

void ServerPanel::cancelled_for(const std::string& root) {
    after_load_.clear();
    note_for_ = root;
    note_ = build_ready_ ? "Loading cancelled" : "Building cancelled";
    refresh();
    state_->setToolTip("");
    if (stopped) stopped();
}

void ServerPanel::on_failed_start(const std::string& full) {
    starting_ = false;
    taking_.reset();
    build_timer_->stop();
    after_load_.clear();
    note_for_ = server_output_ ? server_output_->root : "";
    note_ = "Failed: " + ex::failure_reason(full);
    refresh();
    state_->setToolTip(qs(full.size() > 3000 ? full.substr(full.size() - 3000) : full));
    open_group();
    if (failed) failed("Tessellation not loaded: " + ex::failure_reason(full));
}

void ServerPanel::on_request_failed(const std::string& what, const std::string& msg, bool exited,
                                    const std::function<void(const std::string&)>& fail) {
    const auto say = [&](const std::string& t) {
        if (fail) fail(t);
        else if (failed) failed(t);
    };
    if (exited) {
        running_ = false;
        parts_ = 0;
        refresh();
        if (stopped) stopped();
        say(what + " failed: load the tessellation again");
        return;
    }
    say(what + " failed: " + ex::failure_reason(msg));
}

void ServerPanel::query(std::vector<double> x, std::function<void(std::shared_ptr<PointFields>)> answered, const std::string& what) {
    auto ask = [this, x, answered, what] {
        if (!est_) {
            QMetaObject::invokeMethod(this, [this] {
                if (failed) failed("Tessellation not loaded");
            }, Qt::QueuedConnection);
            return;
        }
        try {
            auto f = std::make_shared<PointFields>(est_->evaluate(x));
            QMetaObject::invokeMethod(this, [answered, f] { answered(f); }, Qt::QueuedConnection);
        } catch (const std::exception& e) {
            const bool exited = !est_->running();
            const std::string msg = e.what();
            QMetaObject::invokeMethod(this, [this, what, msg, exited] { on_request_failed(what, msg, exited); },
                                      Qt::QueuedConnection);
            if (exited) {
                post([this] { release(); });
                throw;
            }
        }
    };
    {
        std::lock_guard<std::mutex> l(m_);
        std::erase_if(points_, [&](const auto& p) { return p.first == what; });
        points_.emplace_back(what, std::move(ask));
    }
    cv_.notify_all();
}

std::shared_ptr<std::atomic<bool>> ServerPanel::point_zoom(ex::PointZoomPlan zp,
                                                         std::function<void(uint64_t, uint64_t)> progress,
                                                         std::function<void(std::shared_ptr<ex::ZoomFields>)> done,
                                                         std::function<void(const std::string&)> fail,
                                                         std::function<void(std::shared_ptr<ex::ZoomFields>)> coarse) {
    auto stop = std::make_shared<std::atomic<bool>>(false);
    if (server_output_) zoomed_ = server_output_->root;
    post([this, zp, progress, done, fail, coarse, stop] {
        auto say = [this, fail](const std::string& t) {
            QMetaObject::invokeMethod(this, [this, fail, t] {
                if (fail) fail(t);
                else if (failed) failed(t);
            }, Qt::QueuedConnection);
        };
        if (stop->load()) {
            say(ex::kCancelled);
            return;
        }
        if (!est_) {
            say("Tessellation not loaded");
            return;
        }
        try {
            ex::PointZoomCalls calls;
            calls.progress = [this, progress, stop](uint64_t a, uint64_t b) {
                QMetaObject::invokeMethod(this, [progress, a, b] { progress(a, b); }, Qt::QueuedConnection);
                return !zoom_cancel_.load() && !stop->load();
            };
            calls.between = [this] { answer_points(); };
            if (coarse)
                calls.coarse = [this, coarse, stop](ex::ZoomFields c) {
                    QMetaObject::invokeMethod(this, [coarse, stop, first = std::make_shared<ex::ZoomFields>(std::move(c))] {
                        if (!stop->load()) coarse(first);
                    }, Qt::QueuedConnection);
                };
            auto f = std::make_shared<ex::ZoomFields>(ex::point_zoom_eval(zp, *est_, calls));
            QMetaObject::invokeMethod(this, [done, f] { done(f); }, Qt::QueuedConnection);
        } catch (const std::exception& e) {
            const std::string msg = e.what();
            if (msg == ex::kCancelled) {
                say(ex::kCancelled);
                return;
            }
            const bool exited = !est_->running();
            if (exited) {
                try {
                    est_->close();
                } catch (...) {
                }
                est_.reset();
                server_pid_ = -1;
            }
            QMetaObject::invokeMethod(this, [this, msg, exited, fail] { on_request_failed("Zoom", msg, exited, fail); },
                                      Qt::QueuedConnection);
        }
    });
    return stop;
}

void ServerPanel::choose_snapshot() {
    if (!current_) return;
    const QString f = QFileDialog::getOpenFileName(owner_, "The snapshot of this output", qs(current_->dir),
                                                   "Snapshots (*.hdf5 *.h5 *.hdf);;All files (*)");
    if (!f.isEmpty()) set_snapshot(ss(f));
}

void ServerPanel::set_snapshot(const std::string& path) {
    if (!current_) return;
    const auto had = files(*current_);
    snapshots_.erase(files_key(*current_));
    if (files(*current_).first != path) snapshots_[files_key(*current_)] = path;      // (the one it finds: nothing to keep)
    rechosen(had);
}

void ServerPanel::choose_ics() {
    if (!current_) return;
    const ex::ServerPlan p = plan(*current_);
    const std::string start = p.kw && !p.kw->lagrangian_input.empty()
                                  ? fs::path(p.kw->lagrangian_input).parent_path().generic_string()
                                  : fs::path(current_->dir).parent_path().generic_string();
    const QString f = QFileDialog::getOpenFileName(owner_, "The initial conditions of this simulation", qs(start),
                                                   "Initial conditions (*.hdf5 *.h5 *.hdf);;All files (*)");
    if (!f.isEmpty()) set_ics(ss(f));
}

void ServerPanel::set_ics(const std::string& path) {
    if (!current_) return;
    const auto had = files(*current_);
    ics_by_.erase(ics_key(*current_));
    if (files(*current_).second != path) ics_by_[ics_key(*current_)] = path;
    rechosen(had);
}

}  // namespace lamina::app
