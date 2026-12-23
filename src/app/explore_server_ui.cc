#include "explore_server_ui.h"

#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include "../posix_compat.h"

#include "../analysis/util.h"
#include "explore_voids_ui.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;

namespace {

std::string pf(const char* f, ...) {
    char b[1024];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

std::string commas(int64_t v) {
    std::string s = std::to_string(v), out;
    for (size_t i = 0; i < s.size(); i++) {
        if (i && (s.size() - i) % 3 == 0) out += ',';
        out += s[i];
    }
    return out;
}

// free space on the disk of 'path' (its nearest existing ancestor), in GB; inf when it cannot be read
double free_gb(const std::string& path) {
    fs::path p(path);
    std::error_code ec;
    while (!fs::exists(p, ec) && p != p.parent_path()) p = p.parent_path();
    const double b = disk_free_bytes(p.generic_string());
    return b > 0 ? b / 1e9 : std::numeric_limits<double>::infinity();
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
    auto* g = new QGroupBox("Source");
    g->setToolTip("Point values and the streams at a point come from the output's tessellation: every stream at a "
                  "point, with its density, velocity and the Lagrangian position its matter came from. A big "
                  "snapshot's tessellation is kept on disk as partitions, each with a compact copy that loads in "
                  "moments; it is built once, about as long as a grid run of that snapshot.");
    auto* f = new FormLayout(g);
    auto* srow = new QHBoxLayout;
    snapshot_ = new ElidedLabel("—");
    srow->addWidget(snapshot_, 1);
    auto* snap_btn = new QToolButton;
    snap_btn->setText("Snapshot…");
    snap_btn->setToolTip("The snapshot file this output was computed from, when the launcher cannot find it (the "
                         "input moved, or an output opened by hand). Point values and exact cell averages read it.");
    connect(snap_btn, &QToolButton::clicked, this, [this] { choose_snapshot(); });
    srow->addWidget(snap_btn);
    f->addRow("Snapshot", srow);
    ics_row_ = new QWidget;
    auto* irow = new QHBoxLayout(ics_row_);
    irow->setContentsMargins(0, 0, 0, 0);
    ics_ = new ElidedLabel("—");
    irow->addWidget(ics_, 1);
    ics_btn_ = new QToolButton;
    ics_btn_->setText("ICs…");
    ics_btn_->setToolTip("The simulation's initial conditions (combined_ics.hdf5), when the launcher cannot find "
                         "them. It looks beside the snapshot folder, on a run's scratch disk and on every mounted disk "
                         "under a folder of the data root's name. Phase-space point values and exact cell averages "
                         "take the Lagrangian positions from them.");
    connect(ics_btn_, &QToolButton::clicked, this, [this] { choose_ics(); });
    irow->addWidget(ics_btn_);
    f->addRow("Initial conditions", ics_row_);
    cache_ = new QLineEdit;
    cache_->setToolTip("Where the tessellation is kept: a local disk with room, never iCloud Drive. About 0.15 KB per "
                       "tessellation vertex, tens of GB for a big snapshot; empty, the runs' scratch disk, else beside "
                       "the data (the grey text).");
    // a folder typed or picked is kept; emptied, the default comes back
    connect(cache_, &QLineEdit::textEdited, this, [this](const QString& t) { cache_user_set_ = !t.trimmed().isEmpty(); });
    connect(cache_, &QLineEdit::editingFinished, this, [this] { refresh(); });
    auto* crow = new QHBoxLayout;
    crow->addWidget(cache_, 1);
    auto* cb = new QToolButton;
    cb->setText("…");
    connect(cb, &QToolButton::clicked, this, [this] { browse_cache(); });
    crow->addWidget(cb);
    f->addRow("Tessellation folder", crow);
    auto* brow = new QHBoxLayout;
    state_ = new QLabel;
    state_->setWordWrap(true);
    brow->addWidget(state_, 1);
    btn_ = new QPushButton(ex::kTessBuildText);
    connect(btn_, &QPushButton::clicked, this, [this] { button(); });
    brow->addWidget(btn_, 0, Qt::AlignTop);
    f->addRow(brow);
    page->addWidget(g);
    build_timer_ = new QTimer(this);
    build_timer_->setInterval(500);
    connect(build_timer_, &QTimer::timeout, this, [this] { poll_build(); });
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

bool ServerPanel::same(const ex::OutputSet* a, const ex::OutputSet* b) { return a && b && a->root == b->root; }

ex::ServerPlan ServerPanel::plan(const ex::OutputSet& o) const {
    ex::ServerInputs in;
    in.repo = repo_;
    if (auto it = snapshots_.find(o.root); it != snapshots_.end()) in.snapshot = it->second;
    const std::string ics_key = o.sidecar() ? o.root : fs::path(o.dir).parent_path().generic_string();
    if (auto it = ics_by_.find(ics_key); it != ics_by_.end()) in.ics = it->second;
    in.ic_roots = ex::ic_search_roots(data_root_ ? data_root_() : std::string());
    in.cache_dir = ss(cache_->text());
    const char* flat = std::getenv("LAMINA_FLAT_MESH");
    in.flat_mesh = !(flat && std::string(flat) == "0");
    if (const char* p = std::getenv("LAMINA_SERVER_PARTITION")) in.partition = std::atoi(p);   // tests: a composite
    return ex::server_plan(o, in);
}

TessState ServerPanel::tess(const ex::ServerPlan& p) {
    if (!p.kw) return {};
    std::error_code ec;
    const auto t = fs::last_write_time(p.cache_dir, ec);
    const std::string key = p.cache_dir + "|" + (ec ? std::string("-") : std::to_string(static_cast<long long>(t.time_since_epoch().count()))) +
                            "|" + p.kw->snapshot + "|" + p.kw->lagrangian_input + "|" + (p.kw->phase_space ? "1" : "0");
    if (auto it = tess_memo_.find(key); it != tess_memo_.end()) return it->second;
    if (tess_memo_.size() > 64) tess_memo_.clear();
    return tess_memo_[key] = ex::tess_state(p);
}

std::string ServerPanel::phase() const { return starting_ ? "starting" : running_ ? "running" : "stopped"; }

bool ServerPanel::running_for(const ex::OutputSet* o) const { return running_ && same(server_output_.get(), o); }

int ServerPanel::n_partitions() const { return running_ ? parts_.load() : 0; }

std::string ServerPanel::cache_dir_for(const ex::OutputSet& o) const {
    if ((running_ || starting_) && same(server_output_.get(), &o)) return server_cache_;
    return ss(cache_->text());
}

std::string ServerPanel::state_text() const { return ss(state_->text()); }
std::string ServerPanel::button_text() const { return ss(btn_->text()); }

QWidget* ServerPanel::widget(const std::string& name) const {
    if (name == "snapshot") return snapshot_;
    if (name == "ics") return ics_btn_;
    if (name == "cache") return cache_;
    if (name == "button") return btn_;
    if (name == "state") return state_;
    return nullptr;
}

std::string ServerPanel::why_not(const ex::OutputSet& o) {
    const ex::ServerPlan p = plan(o);
    return !p.kw ? std::string(ex::kNoSnapshotText) : p.problem;
}

void ServerPanel::set_output(std::shared_ptr<const ex::OutputSet> o) {
    current_ = std::move(o);
    if (current_ && !cache_user_set_) cache_->setText("");
    refresh();
}

void ServerPanel::refresh() {
    const ex::OutputSet* o = current_.get();
    const std::string ph = phase();
    std::optional<ex::ServerPlan> p;
    if (o) p = plan(*o);
    const bool has = p && p->kw;
    ics_row_->setVisible(has && p->kw->phase_space);
    if (has) {
        snapshot_->set_full_text(qs(fs::path(p->kw->snapshot).filename().generic_string()));
        snapshot_->setToolTip(qs(p->kw->snapshot));
        const std::string lag = p->kw->lagrangian_input;
        ics_->set_full_text(qs(lag.empty() ? std::string("the snapshot's own InitialCoordinates")
                                           : fs::path(lag).filename().generic_string()));
        ics_->setToolTip(qs(lag));
    } else {
        snapshot_->set_full_text("not found");
        snapshot_->setToolTip("");
        ics_->set_full_text("the snapshot's own InitialCoordinates");
        ics_->setToolTip("");
    }
    if (!cache_user_set_ && p) cache_->setPlaceholderText(qs(p->cache_dir));
    const bool mine = o && same(server_output_.get(), o);
    if (ph == "starting") {
        btn_->setText(ex::kTessCancelText);
        btn_->setEnabled(true);
    } else if (ph == "running" && mine) {
        btn_->setText(ex::kTessUnloadText);
        btn_->setEnabled(true);
        state_->setText(qs("Tessellation: loaded (" + info_ + "). Click the map for the streams at a point."));
    } else {
        const std::string why = o && !has ? std::string(ex::kNoSnapshotText) : p ? p->problem : std::string();
        const bool quick = p && p->ok() && tess(*p).ready;
        btn_->setText(quick ? ex::kTessLoadText : ex::kTessBuildText);
        btn_->setEnabled(has && why.empty());
        if (!note_.empty() && o && note_for_ == o->root) {
            state_->setText(qs(note_));
        } else {
            note_.clear();
            state_->setText(o ? qs(ex::tessellation_text(*p)) : QString());
            state_->setToolTip("");
        }
        if (ph == "running") {                   // loaded for another output: its memory is still held
            const std::string other = server_output_ ? server_output_->title : "another output";
            state_->setText(state_->text() + qs(" (Loaded now: " + other + "'s; Unload frees it.)"));
            btn_->setText(ex::kTessUnloadText);
            btn_->setEnabled(true);
        }
    }
}

void ServerPanel::set_note(const std::string& text) {
    note_ = text;
    note_for_ = current_ ? current_->root : "";
    refresh();
}

void ServerPanel::button() {
    if (starting_) {
        after_load_.clear();
        start_cancelled_ = true;                    // the build's start() then fails: reported as cancelled
        if (const int pid = spawn_pid_.load(); pid > 0) ::kill(pid, SIGKILL);
        return;
    }
    if (running_) {
        running_ = false;
        parts_ = 0;
        post([this] {
            if (est_) {
                try {
                    est_->close();
                } catch (...) {
                }
                est_.reset();
            }
            server_pid_ = -1;
            QMetaObject::invokeMethod(this, [this] {
                if (stopped) stopped();
            }, Qt::QueuedConnection);
        });
        refresh();
        return;
    }
    note_.clear();
    start(true);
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
    const TessState st = tess(p);
    std::optional<double> need;
    if (cost) need = cost->split ? cost->budget_gb : cost->single_gb;
    if (st.ready && cost && cost->split) need.reset();     // mapped flat meshes: the pages a request touches
    const std::string name = fs::path(kw.snapshot).filename().generic_string();
    if (!heavy_ok(owner_, "Load the tessellation",
                  cost ? "The tessellation of " + name + " (" + commas(cost->particles) + " particles)"
                       : std::string("The tessellation"),
                  need, confirm_heavy, status)) {
        after_load_.clear();
        set_note("Tessellation: not loaded: a DTFE run is going.");
        return;
    }
    double room = free_gb(cache);
    const double need_gb = cost ? cost->cache_gb + (p.opts.flat_mesh ? cost->flat_gb : 0.0) : 0.0;   // .tess + .flat
    std::string moved;
    if (cost && !cache_user_set_ && room < 1.1 * need_gb && !st.built &&
        cached_partition_sets(cache, kw.snapshot, kw.lagrangian_input).empty()) {
        // the default folder's disk has no room (and holds none of them yet): the roomiest other disk with simulations
        std::string best;
        double best_free = -1;
        for (const auto& r : ex::ic_search_roots(data_root_ ? data_root_() : std::string())) {
            std::error_code ec;
            if (!fs::is_directory(r, ec) || ::access(r.c_str(), W_OK) != 0 ||
                r.find("Mobile Documents") != std::string::npos)
                continue;
            const double f = free_gb(r);
            if (f > best_free) best = r, best_free = f;
        }
        if (!best.empty() && best_free >= 1.1 * need_gb) {
            moved = pf(" (moved from %s: %.0f GB free there)", cache.c_str(), room);
            cache = (fs::path(best) / ".dtfe-tessellation-cache").generic_string();
            room = best_free;
            cache_->setText(qs(cache));
            p.cache_dir = cache;
            p.opts.tessellation_cache = cache;
        }
    }
    if (confirm && cost && cost->split && !st.ready) {
        const std::string full = room >= 1.1 * need_gb
                                     ? std::string()
                                     : "\n\n⚠ Not enough room there: choose a tessellation folder on a disk with more "
                                       "free space (…).";
        const std::string first =
            st.complete ? "every partition is built already: this first load reads each once and writes its compact "
                          "copy beside it; later loads take seconds."
                        : std::string("builds every partition") + (st.built ? " still missing" : "") +
                              ", about as long as a grid run of this snapshot; later loads take seconds.";
        const std::string text =
            pf("%s particles: one tessellation would need ~%.0f GB, more than the %.0f GB this machine allows a run. "
               "It is kept on disk as partitions instead:\n\n  folder  ~%.0f GB in %s  (%.0f GB free)%s\n  now  ",
               commas(cost->particles).c_str(), cost->single_gb, cost->budget_gb, need_gb, cache.c_str(), room,
               moved.c_str()) +
            first + full + "\n\nBuild it?";
        const bool go = confirm_build ? confirm_build(text)
                                      : QMessageBox::question(owner_, "Build the tessellation", qs(text)) ==
                                            QMessageBox::Yes;
        if (!go) {
            after_load_.clear();
            return;
        }
    }
    std::error_code ec;
    fs::create_directories(cache, ec);
    if (ec) {
        after_load_.clear();
        set_note("Tessellation: cannot create its folder: " + ec.message());
        return;
    }
    if (!log_path_.empty()) ::unlink(log_path_.c_str());       // the previous load's log
    std::string tmpl = (fs::temp_directory_path() / "dtfe-explore-XXXXXX.log").generic_string();
    const int fd = mkstemps(tmpl.data(), 4);
    if (fd >= 0) ::close(fd);
    log_path_ = fd >= 0 ? tmpl : std::string();
    server_output_ = current_;
    server_cache_ = cache;
    if (on_load_start) on_load_start();
    note_.clear();
    starting_ = true;
    start_cancelled_ = false;
    build_t0_ = std::chrono::steady_clock::now();
    build_ready_ = st.ready;
    flat_ = p.opts.flat_mesh;
    refresh();
    state_->setText(build_ready_ ? "Tessellation: loading…" : "Tessellation: building…");
    build_timer_->start();
    auto opts = std::make_shared<ex::ServerPlan>(p);
    const std::string log = log_path_;
    post([this, opts, log] {
        try {
            if (const char* d = std::getenv("LAMINA_TEST_START_DELAY_MS"))   // tests: time to press Cancel
                for (int ms = std::atoi(d); ms > 0 && !start_cancelled_.load(); ms -= 10)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (start_cancelled_.load()) throw std::runtime_error("cancelled");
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
                throw std::runtime_error("cancelled");
            }
            server_pid_ = s->pid();
            parts_ = int(s->n_partitions ? s->n_partitions : 1);
            const std::string info = ex::loaded_text(*s, q.flat_mesh);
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
        state_->setText(qs(ex::build_progress(tail_of(log_path_, 20000), el, build_ready_)));
}

void ServerPanel::on_started(const std::string& info) {
    starting_ = false;
    build_timer_->stop();
    running_ = true;
    info_ = info;
    tess_memo_.clear();                            // a build or the first load wrote files
    refresh();
    if (status) status("tessellation loaded (" + info + ")");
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
    note_ = build_ready_ ? "Tessellation: loading cancelled" : "Tessellation: building cancelled";
    tess_memo_.clear();
    refresh();
    state_->setToolTip("");
    if (status) status(build_ready_ ? "tessellation loading cancelled" : "tessellation build cancelled");
    if (stopped) stopped();
}

void ServerPanel::on_failed_start(const std::string& full) {
    starting_ = false;
    build_timer_->stop();
    after_load_.clear();
    const std::string why = ex::failure_reason(full);
    note_for_ = server_output_ ? server_output_->root : "";
    note_ = "Tessellation: failed: " + why;
    tess_memo_.clear();
    refresh();
    state_->setToolTip(qs(full.size() > 3000 ? full.substr(full.size() - 3000) : full));
    if (failed) failed("the tessellation did not load: " + why);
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
        say(what + " failed: the point evaluator has exited; load the tessellation again");
        if (stopped) stopped();
        return;
    }
    say(what + " failed: " + ex::failure_reason(msg));
}

void ServerPanel::query(std::vector<double> x, std::function<void(std::shared_ptr<PointFields>)> answered) {
    post([this, x, answered] {
        if (!est_) {
            QMetaObject::invokeMethod(this, [this] {
                if (failed) failed("the tessellation is not loaded");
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
            QMetaObject::invokeMethod(this, [this, msg, exited] { on_request_failed("query", msg, exited); },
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
            say("cancelled");
            return;
        }
        if (!est_) {
            say("the tessellation is not loaded");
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
            if (msg == "cancelled") {
                say("cancelled");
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
            QMetaObject::invokeMethod(this, [this, msg, exited, fail] { on_request_failed("zoom", msg, exited, fail); },
                                      Qt::QueuedConnection);
        }
    });
    return stop;
}

void ServerPanel::choose_snapshot() {
    if (!current_) return;
    const QString f = QFileDialog::getOpenFileName(owner_, "The snapshot of this output", qs(current_->dir),
                                                   "Snapshots (*.hdf5 *.h5 *.hdf);;All files (*)");
    if (f.isEmpty()) return;
    snapshots_[current_->root] = ss(f);
    if (status)
        status(fs::path(ss(f)).filename().generic_string() + ": the snapshot of " + current_->title +
               " (point values and exact zooms read it)");
    refresh();
}

void ServerPanel::choose_ics() {
    if (!current_) return;
    const ex::ServerPlan p = plan(*current_);
    const std::string start = p.kw && !p.kw->lagrangian_input.empty()
                                  ? fs::path(p.kw->lagrangian_input).parent_path().generic_string()
                                  : fs::path(current_->dir).parent_path().generic_string();
    const QString f = QFileDialog::getOpenFileName(owner_,
                                                   "The initial conditions of this simulation (combined_ics.hdf5)",
                                                   qs(start), "Initial conditions (*.hdf5 *.h5 *.hdf);;All files (*)");
    if (f.isEmpty()) return;
    const std::string key = current_->sidecar() ? current_->root : fs::path(current_->dir).parent_path().generic_string();
    ics_by_[key] = ss(f);
    if (status)
        status(ss(f) + ": the initial conditions of " + current_->title + " (point values and exact zooms read them)");
    refresh();
}

void ServerPanel::browse_cache() {
    const QString d = QFileDialog::getExistingDirectory(owner_, "Tessellation folder (a local disk with room)",
                                                        cache_->text().isEmpty() ? qs(std::string(std::getenv("HOME") ? std::getenv("HOME") : ""))
                                                                                 : cache_->text());
    if (d.isEmpty()) return;
    cache_->setText(d);
    cache_user_set_ = true;
    refresh();
}

}  // namespace lamina::app
