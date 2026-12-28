#include "explore_tables.h"

#include <QApplication>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QTimer>
#include <QWidget>

#include <algorithm>
#include <filesystem>
#include <thread>
#include <utility>

#include "../analysis/table_io.h"
#include "explore_voids_ui.h"
#include "overlay_search.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;
namespace ex = explore;

namespace {
// what the screen says of a helper that did not start, or failed: the last line of its stderr without 'lamina <command>: '
std::string not_started(const QProcess& p) { return "the search did not start: " + ss(p.errorString()); }
std::string search_error(const std::string& command, std::string err, int code) {
    while (!err.empty() && (err.back() == '\n' || err.back() == '\r' || err.back() == ' ')) err.pop_back();
    if (const size_t k = err.rfind('\n'); k != std::string::npos) err.erase(0, k + 1);
    const std::string who = "lamina " + command + ": ";
    if (err.empty()) return "the search failed (code " + std::to_string(code) + ")";
    return err.rfind(who, 0) == 0 ? err.substr(who.size()) : err;
}
}  // namespace

VoidTables::VoidTables(QWidget* owner, std::string lamina) : QObject(owner), owner_(owner), lamina_(std::move(lamina)) {}

VoidTables::~VoidTables() {
    listeners_.clear();
    stop();
    wait_gone();
}

void VoidTables::tell() {
    for (const auto& f : listeners_) f();
}

VoidTables::Asked VoidTables::tree(const Output& o, double sigma, int cells) {
    const ex::FieldFile* f = o ? o->file("density") : nullptr;
    if (!f) return {"", false, "needs the density"};
    if (o->dim != 3 || !o->wraps()) return {"", false, "needs a whole periodic box"};
    Job j;
    j.file = ex::tables::tree_file(f->path, sigma, cells);
    for (const std::string& a : ex::tables::tree_args(f->path, sigma, cells, j.file)) j.args << qs(a);
    j.what = "finding the walls between the voids";
    j.sim = o->sim, j.root = fs::path(o->dir).parent_path().parent_path().generic_string();
    j.need_gb = ex::tables::need_gb(o->n, o->smooth_cells(sigma));
    return ask(std::move(j));
}

VoidTables::Asked VoidTables::fates(const std::vector<Output>& outputs, double sigma, int cells) {
    if (outputs.size() < 2) return {"", false, "needs another snapshot"};
    std::vector<std::string> files;
    Job j;
    for (const Output& o : outputs) {
        const ex::FieldFile* f = o ? o->file("density") : nullptr;
        if (!f) return {"", false, "needs the density at every snapshot"};
        if (o->dim != 3 || !o->wraps()) return {"", false, "needs a whole periodic box"};
        if (std::string why = ex::tables::no_particles(f->path); !why.empty()) return {"", false, why};
        files.push_back(f->path);
        j.need_gb = std::max(j.need_gb, ex::tables::need_gb(o->n, o->smooth_cells(sigma), outputs.size(), o->run ? o->run->particles : 0));
    }
    j.file = ex::tables::fates_file(files, sigma, cells);
    for (const std::string& a : ex::tables::fates_args(files, sigma, cells, j.file)) j.args << qs(a);
    j.what = "following the voids";
    j.sim = outputs.front()->sim, j.root = fs::path(outputs.front()->dir).parent_path().parent_path().generic_string();
    return ask(std::move(j));
}

VoidTables::Asked VoidTables::ask(Job j) {
    if (ex::tables::kept(j.file)) return {j.file, false, ""};
    if (const auto it = failed_.find(j.file); it != failed_.end()) return {j.file, false, it->second};
    const Asked coming{j.file, true, j.what};
    if ((proc_ || asking_) && now_.file == j.file) return coming;
    if (std::none_of(queue_.begin(), queue_.end(), [&](const Job& q) { return q.file == j.file; })) {
        queue_.push_back(std::move(j));
        // (not from within the caller's own redraw: a question may come first)
        QTimer::singleShot(0, this, [this] { next(); });
    }
    return coming;
}

void VoidTables::next() {
    if (proc_ || !ending_.empty() || asking_ || queue_.empty()) return;
    now_ = queue_.front();
    queue_.erase(queue_.begin());
    asking_ = true;                              // (events go on while the question is open: one at a time)
    // (the runs going and the memory free now are looked up on a thread: a tenth of a second on a busy computer)
    std::thread([self = QPointer<VoidTables>(this)] {
        const MemoryNow now = memory_now_with_runs();
        QMetaObject::invokeMethod(qApp, [self, now] {
            if (!self) return;
            const std::string why = self->now_.file.empty() ? "" : memory_question(self->owner_, "Voids", self->now_.need_gb, now, self->confirm_heavy);
            if (!self) return;
            self->asking_ = false;
            self->start(why);
        }, Qt::QueuedConnection);
    }).detach();
}

// ... now_ made, or 'why' not
void VoidTables::start(const std::string& why) {
    if (now_.file.empty()) return next();        // (nobody waits for it any more)
    if (!why.empty()) {
        failed_[now_.file] = preset_words(why);
        tell();
        return next();
    }
    std::error_code ec;
    fs::create_directories(fs::path(now_.file).parent_path(), ec);
    proc_ = new QProcess(this);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("LAMINA_SMOOTH_MPC");
    env.remove("CLICOLOR_FORCE");
    if (!now_.sim.empty()) env.insert("LAMINA_SIM", qs(now_.sim));
    env.insert("LAMINA_DATA_ROOT", qs(now_.root));
    proc_->setProcessEnvironment(env);
    QProcess* p = proc_;
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus) {
        if (p == proc_) done(code);
        else p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || p != proc_) return;
        failed_[now_.file] = not_started(*p);
        proc_ = nullptr;
        p->deleteLater();
        tell();
        next();
    });
    p->start(qs(lamina_), now_.args);
}

void VoidTables::done(int code) {
    QProcess* p = proc_;
    proc_ = nullptr;
    const std::string err = p->readAllStandardError().toStdString();
    const bool killed = p->exitStatus() == QProcess::CrashExit;
    p->deleteLater();
    if (killed) half_gone(now_.file);
    if (killed) failed_[now_.file] = code == 9 ? ex::kKilled : "stopped by signal " + std::to_string(code);      // (its last words: how far it was)
    else if (code != 0 || !ex::tables::kept(now_.file)) failed_[now_.file] = search_error(ss(now_.args.value(0)), err, code);
    else ex::tables::prune(now_.file);
    tell();
    next();
}

void VoidTables::forget(const std::string& file) {
    const auto it = std::remove_if(queue_.begin(), queue_.end(), [&](const Job& q) { return q.file == file; });
    const bool waiting = it != queue_.end();
    queue_.erase(it, queue_.end());
    if (asking_ && now_.file == file) now_ = {};
    if (!proc_ || now_.file != file) {
        if (waiting) tell();
        return;
    }
    const std::vector<Job> others = std::exchange(queue_, {});
    stop();
    queue_ = others;
    tell();
    next();
}

// (not waited for: one that gives back 30 GB takes a while; what is asked for next starts when it is gone)
void VoidTables::stop() {
    queue_.clear();
    if (asking_) now_ = {};
    if (!proc_) return;
    QProcess* p = std::exchange(proc_, nullptr);
    p->disconnect(this);
    ending_.insert(p);
    const auto gone = [this, p, table = now_.file] {
        if (!ending_.erase(p)) return;
        half_gone(table);
        p->deleteLater();
        next();
    };
    connect(p, &QProcess::finished, this, gone);
    connect(p, &QProcess::errorOccurred, this, [gone](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) gone();
    });
    p->kill();
}

void VoidTables::stop_for_job() {
    const std::string why = "stopped for the job: choose the preset again";
    for (const Job& j : queue_) failed_[j.file] = why;
    if (proc_ || asking_) failed_[now_.file] = why;
    stop();
    wait_gone();                                   // (a job counts the free memory as it starts)
}

void VoidTables::wait_gone() {
    for (QProcess* p : std::vector<QProcess*>(ending_.begin(), ending_.end())) p->waitForFinished(2000);
}

// what a helper that was killed had written of its table
void VoidTables::half_gone(const std::string& table) {
    const fs::path p(table);
    remove_partials(p.parent_path().generic_string(), p.filename().generic_string() + ".");
}

}  // namespace lamina::app
