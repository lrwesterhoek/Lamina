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
    build_timer_ = new QTimer(this);
    build_timer_->setInterval(500);
    connect(build_timer_, &QTimer::timeout, this, [this] { poll_build(); });
    on_folders_changed([self = QPointer<ServerPanel>(this)] {
        if (self) self->refresh();
    });
    thread_ = std::thread([this] { loop(); });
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
            cv_.wait(l, [this] { return stop_ || !jobs_.empty(); });
            if (stop_) break;
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        job();
    }
    if (est_) {
        try {
            est_->close();
        } catch (...) {
        }
        est_.reset();
    }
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
    const ex::OutputSet& o = o0.parent ? *o0.parent : o0;
    return o.sidecar() ? o.root : o.dir;
}
std::string ics_key(const ex::OutputSet& o0) {
    const ex::OutputSet& o = o0.parent ? *o0.parent : o0;
    return o.sidecar() ? o.root : fs::path(o.dir).parent_path().generic_string();
}
bool is_file(const std::string& path) {
    std::error_code ec;
    return !path.empty() && fs::is_regular_file(path, ec);
}
}  // namespace

std::pair<std::string, std::string> ServerPanel::chosen(const ex::OutputSet& o) const {
    const auto one = [](const std::map<std::string, std::string>& by, const std::string& key) {
        const auto it = by.find(key);
        return it != by.end() && is_file(it->second) ? it->second : std::string();      // (gone since: the one it finds)
    };
    return {one(snapshots_, files_key(o)), one(ics_by_, ics_key(o))};
}

ex::TessFolders ServerPanel::folders_for(const std::string& snapshot) const {
    ex::TessFolders f{folders().tessellation, folders().scratch};
    std::error_code ec;
    if (const auto it = moved_.find(snapshot); f.chosen.empty() && it != moved_.end() && fs::is_directory(it->second, ec))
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

ex::PlanOptions ServerPanel::plan_options(const ex::OutputSet& o) const {
    ex::PlanOptions po;
    po.repo = repo_;
    std::tie(po.snapshot, po.ics) = chosen(o);
    po.ic_roots = ex::ic_search_roots(data_root_ ? data_root_() : std::string());
    if (running_for(&o)) po.server_partitions = n_partitions();
    if ((running_ || starting_) && same(server_output_.get(), &o)) po.cache_dir = server_cache_;
    const auto kw = ex::server_settings(o.parent ? *o.parent : o, po.snapshot, po.ics, po.ic_roots);
    po.folders = folders_for(kw ? kw->snapshot : "");
    return po;
}

ex::ServerPlan ServerPanel::plan(const ex::OutputSet& o) const {
    ex::ServerInputs in;
    in.repo = repo_;
    std::tie(in.snapshot, in.ics) = chosen(o);
    in.ic_roots = ex::ic_search_roots(data_root_ ? data_root_() : std::string());
    const auto kw = ex::server_settings(o.parent ? *o.parent : o, in.snapshot, in.ics, in.ic_roots);
    in.folders = folders_for(kw ? kw->snapshot : "");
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
    if ((running_ || starting_) && server_output_ && files(*server_output_) != server_files_) {
        if (starting_) cancel_load();
        else unload();
    }
    refresh();
    if (files_changed && files(*current_) != had) files_changed();
}

std::string ServerPanel::phase() const { return starting_ ? "starting" : running_ ? "running" : "stopped"; }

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
    const ex::ServerPlan p = plan(o);
    return !p.kw ? std::string(ex::kNoSnapshotText) : p.problem;
}

std::string ServerPanel::to_do(const ex::OutputSet& o) const { return ex::tess_state(plan(o)).complete ? "load" : "build"; }

ServerPanel::Remedy ServerPanel::remedy(const ex::OutputSet& o) const {
    if (starting_) return {ex::kTessCancelText, ""};
    const ex::ServerPlan p = plan(o);
    if (!p.kw) return {kSnapshotText, "snapshot"};
    if (!p.problem.empty()) return {kIcsText, "initial conditions"};
    return {ex::tess_state(p).complete ? ex::kTessLoadText : ex::kTessBuildText, ""};
}

void ServerPanel::press() {
    if (!current_) return;
    const std::string what = remedy(*current_).button;
    if (what == kSnapshotText) {
        choose_snapshot();
    } else if (what == kIcsText) {
        choose_ics();
    } else if (starting_) {
        cancel_load();
    } else {
        note_.clear();
        start(true);
    }
}

bool ServerPanel::has(const ex::OutputSet* o) const { return (running_ || starting_) && same(server_output_.get(), o); }

void ServerPanel::open_group() { group_->set_open(true); }

void ServerPanel::need() {
    if (current_ && !has(current_.get()) && !ex::tess_quick(plan(*current_)))
        open_group();
}

void ServerPanel::say(const std::string& text) {
    state_->setText(qs(text));
    group_->update_summary();
}

void ServerPanel::set_output(std::shared_ptr<const ex::OutputSet> o) {
    current_ = std::move(o);
    refresh();
}

void ServerPanel::refresh() {
    const ex::OutputSet* o = current_.get();
    const std::string ph = phase();
    std::optional<ex::ServerPlan> p;
    if (o) p = plan(*o);
    const bool has = p && p->kw;
    form_->setRowVisible(ics_row_, has && p->kw->phase_space);
    if (has) {
        snapshot_->set_full_text(qs(fs::path(p->kw->snapshot).filename().generic_string()));
        snapshot_->setToolTip(qs(p->kw->snapshot));
        const std::string lag = p->kw->lagrangian_input;
        ics_text_ = !p->problem.empty() ? "not found"
                    : !lag.empty()      ? fs::path(lag).filename().generic_string()
                    : p->kw->phase_space && ex::has_initial_coordinates(p->kw->snapshot) == std::optional<bool>(true)
                        ? "in the snapshot"
                        : "—";
        ics_->set_full_text(qs(ics_text_));
        ics_->setToolTip(qs(lag));
    } else {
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
    } else {
        const bool noted = !note_.empty() && o && note_for_ == o->root, quick = p && ex::tess_quick(*p);
        btn_->setText(p && ex::tess_state(*p).complete ? ex::kTessLoadText : ex::kTessBuildText);
        btn_->setEnabled(p && p->ok());
        btn_->setVisible(p && p->ok() && (!quick || noted));      // (a click on the map or a zoom loads it)
        std::string line = noted ? note_ : o ? ex::tessellation_text(*p) : std::string();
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
    if (!starting_) return;
    after_load_.clear();
    start_cancelled_ = true;                        // the build's start() then fails: reported as cancelled
    if (const int pid = spawn_pid_.load(); pid > 0) ::kill(pid, SIGKILL);
}

void ServerPanel::button() {
    if (starting_) {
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

bool ServerPanel::load_then(std::shared_ptr<const ex::OutputSet> o, std::function<void()> then) {
    if (running_ && same(server_output_.get(), o.get())) {
        then();
        return true;
    }
    if (starting_ && same(server_output_.get(), o.get())) {
        after_load_.emplace_back(std::move(o), std::move(then));
        return true;
    }
    if (starting_ || !o || !same(o.get(), current_.get())) return false;
    const ex::ServerPlan p = plan(*o);
    if (!ex::tess_quick(p)) return false;
    after_load_ = {{o, std::move(then)}};
    start(false);
    return starting_;
}

void ServerPanel::start(bool confirm) {
    if (!current_ || shut_) return;
    ex::ServerPlan p = plan(*current_);
    if (!p.ok()) return;
    const ex::ServerSettings& kw = *p.kw;
    std::string cache = p.cache_dir;
    const auto cost = server_cost(kw.snapshot, kw.phase_space);
    const TessState st = ex::tess_state(p);
    const double room = free_bytes(cache), need_bytes = cost ? ex::cache_need_gb(p, *cost) * gb::kDisk : 0.0;
    bool moved = false;
    if (cost && folders().tessellation.empty() && room < 1.1 * need_bytes && !st.built) {
        // no Tessellation folder is set and the disk has no room (and holds none of it yet): the roomiest other disk with
        // simulations
        std::string best;
        double best_free = -1;
        for (const auto& r : ex::ic_search_roots(data_root_ ? data_root_() : std::string())) {
            std::error_code ec;
            if (!fs::is_directory(r, ec) || ::access(r.c_str(), W_OK) != 0 ||
                r.find("Mobile Documents") != std::string::npos)
                continue;
            const double f = free_bytes(r);
            if (f > best_free) best = r, best_free = f;
        }
        if (!best.empty() && best_free >= 1.1 * need_bytes) {
            moved = true;
            cache = lamina::tessellation_folder(best);
            p.cache_dir = cache;
            p.opts.tessellation_cache = cache;
        }
    }
    ex::Takes takes;
    const bool builds = cost && cost->split && !st.ready;
    if (builds) {
        if (!st.complete) takes.time = times::expect(ex::build_work(p));
        takes.disk_bytes = need_bytes, takes.folder = cache;
    }
    // (compact copies are mapped: the pages a request touches, which the system takes back. A grid run's own split of a smaller
    // snapshot is too: only the reading of the snapshot, 132 bytes a particle at most)
    const bool mapped = st.ready && p.opts.flat_mesh && !st.split.empty();
    if (cost) takes.memory_gb = cost->split ? (mapped ? 0 : cost->budget_gb)
                                : mapped ? std::min(cost->single_gb, 132. * double(cost->particles) / gb::kMemory)
                                         : cost->single_gb;
    if (!start_ok(owner_, st.complete ? "Load the tessellation" : "Build the tessellation", takes,
                  confirm && builds && (!takes.time || takes.is_long() || free_bytes(cache) < 1.1 * need_bytes))) {
        after_load_.clear();
        if (ex::tess_quick(plan(*current_))) set_note(st.complete ? "Not loaded" : "Not built");    // (its button shows)
        else refresh();
        return;
    }
    std::error_code ec;
    fs::create_directories(cache, ec);
    if (ec) {
        after_load_.clear();
        set_note("Cannot make the tessellation folder: " + ec.message());
        if (failed) failed(note_);
        return;
    }
    if (moved) moved_[kw.snapshot] = cache;
    if (!log_path_.empty()) ::unlink(log_path_.c_str());       // the previous load's log
    std::string tmpl = (fs::temp_directory_path() / "lamina-explore-XXXXXX.log").generic_string();
    const int fd = mkstemps(tmpl.data(), 4);
    if (fd >= 0) ::close(fd);
    log_path_ = fd >= 0 ? tmpl : std::string();
    server_output_ = current_;
    server_files_ = {kw.snapshot, kw.lagrangian_input};
    server_cache_ = cache;
    running_ = false;                          // the tessellation loaded before goes first: one at a time in memory
    parts_ = 0;
    if (on_load_start) on_load_start();
    note_.clear();
    starting_ = true;
    start_cancelled_ = false;
    build_t0_ = std::chrono::steady_clock::now();
    build_ready_ = st.ready;
    refresh();
    say(build_ready_ ? "Loading…" : "Building…");
    build_timer_->start();
    auto opts = std::make_shared<ex::ServerPlan>(p);
    const std::string log = log_path_;
    post([this, opts, log, st, t0 = build_t0_] {
        release();
        try {
            if (const char* d = std::getenv("LAMINA_TEST_START_DELAY_MS"))   // tests: time to press Cancel
                for (int ms = std::atoi(d); ms > 0 && !start_cancelled_.load(); ms -= 10)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (start_cancelled_.load()) throw std::runtime_error(ex::kCancelled);
            QueryServerOptions q = opts->options();
            q.log_path = log;
            q.on_spawn = [this](int pid) {
                spawn_pid_ = pid;
                if (start_cancelled_.load()) ::kill(pid, SIGKILL);   // Cancel came before the process
            };
            auto s = std::make_unique<QueryServer>(q);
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
    build_timer_->stop();
    running_ = true;
    info_ = info;
    refresh();
    if (status) status("Tessellation loaded");
    auto waiting = std::move(after_load_);
    after_load_.clear();
    for (auto& [o, then] : waiting)                // a click or a point zoom that asked for it
        if (same(o.get(), server_output_.get())) then();
    if (started) started();
}

// Cancel pressed while it built or loaded: no failure and no reason, the build's log stays for its progress
void ServerPanel::on_cancelled_start() {
    starting_ = false;
    start_cancelled_ = false;
    build_timer_->stop();
    after_load_.clear();
    note_for_ = server_output_ ? server_output_->root : "";
    note_ = build_ready_ ? "Loading cancelled" : "Building cancelled";
    refresh();
    state_->setToolTip("");
    if (stopped) stopped();
}

void ServerPanel::on_failed_start(const std::string& full) {
    starting_ = false;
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

void ServerPanel::query(std::vector<double> x, std::function<void(std::shared_ptr<PointFields>)> answered) {
    post([this, x, answered] {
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
            if (exited) {
                try {
                    est_->close();
                } catch (...) {
                }
                est_.reset();
                server_pid_ = -1;
            }
            QMetaObject::invokeMethod(this, [this, msg, exited] { on_request_failed("Click", msg, exited); },
                                      Qt::QueuedConnection);
        }
    });
}

std::shared_ptr<std::atomic<bool>> ServerPanel::point_zoom(ex::PointZoomPlan zp,
                                                         std::function<void(uint64_t, uint64_t)> progress,
                                                         std::function<void(std::shared_ptr<ex::ZoomFields>)> done,
                                                         std::function<void(const std::string&)> fail) {
    auto stop = std::make_shared<std::atomic<bool>>(false);
    post([this, zp, progress, done, fail, stop] {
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
            auto f = std::make_shared<ex::ZoomFields>(ex::point_zoom_eval(zp, *est_, [this, progress, stop](uint64_t a, uint64_t b) {
                QMetaObject::invokeMethod(this, [progress, a, b] { progress(a, b); }, Qt::QueuedConnection);
                return !zoom_cancel_.load() && !stop->load();
            }));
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
