// The plans of what the shown Grids, Pipeline or own-file job will take (ShownJob): half a second after the last change the
// job's program plans it from the snapshot's header alone (run_plan.h), in processes of its own, one answer kept per
// settings; Check memory (job_tabs_check.cc) stays for the exact answer from the particles, which goes before this one.
#include <csignal>

#include "../posix_compat.h"
#include <chrono>
#include <deque>
#include <map>

#include <QCheckBox>
#include <QProcess>
#include <QProcessEnvironment>
#include <QTimer>

#include "../analysis/fieldset.h"
#include "../analysis/jobs_detail.h"
#include "../analysis/preset_needs.h"
#include "../analysis/run_plan.h"
#include "../analysis/util.h"
#include "job_tabs.h"
#include "run_panel.h"
#include "widgets.h"

namespace lamina::app {

namespace {
double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double num_of(const json::object& r, const char* k) {
    const json::value* v = r.if_contains(k);
    return v && v->is_number() ? v->to_number<double>() : 0.0;
}
}  // namespace

struct JobTabs::Planner {
    struct Answer {
        double made = 0;                             // when, and the memory the runs could take then
        double room = 0;
    };
    std::map<std::string, Answer> answers;
    std::shared_ptr<const ShownJob::Plans> plans;    // ... what they say (a thread may still read an earlier one)
    std::deque<ShownJob::Planned> todo;
    ShownJob::Planned now;
    std::string output;
    size_t step = 0;
    QProcess* proc = nullptr;
    QTimer timer;
};

void JobTabs::PlannerDelete::operator()(Planner* p) const {
    if (p->proc && p->proc->state() != QProcess::NotRunning) {
        p->proc->disconnect();
        const std::vector<int64_t> tree = process_tree(p->proc->processId());
        for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGTERM);
        p->proc->waitForFinished(2000);
    }
    delete p;
}

std::shared_ptr<const ShownJob::Plans> JobTabs::plans_made() const { return planner_ ? planner_->plans : nullptr; }

void JobTabs::plan_soon(std::vector<ShownJob::Planned> plans, double room) {
    if (!plan_by_itself) return;
    if (!planner_) {
        planner_.reset(new Planner);
        planner_->timer.setSingleShot(true);
        planner_->timer.setInterval(500);
        connect(&planner_->timer, &QTimer::timeout, this, [this] { plan_next(); });
    }
    Planner& p = *planner_;
    p.todo.clear();
    for (auto& ask : plans) {
        const auto it = p.answers.find(ask.key);
        if (it != p.answers.end()) {
            // planned with another room: again where the answer may change (not more than twice a minute)
            const double need = num_of(p.plans->at(ask.key), "predicted_gb");
            const bool fitted = need <= it->second.room, fits = need <= room;
            if (need <= 0 || (fitted ? fits : room < 1.05 * it->second.room) || seconds_now() - it->second.made < 30) continue;
        }
        if (!p.proc || p.now.key != ask.key) p.todo.push_back(std::move(ask));
    }
    if (p.todo.empty()) p.timer.stop();
    else if (!p.proc) p.timer.start();               // (once more after each change)
}

bool JobTabs::planning() const {
    return !settled() || (planner_ && (planner_->proc || planner_->timer.isActive() || !planner_->todo.empty()));
}

void JobTabs::plan_next() {
    Planner& p = *planner_;
    if (p.proc || p.todo.empty()) return;
    p.now = std::move(p.todo.front());
    p.todo.pop_front();
    p.output.clear();
    p.step = 0;
    plan_step();
}

void JobTabs::plan_step() {
    Planner& p = *planner_;
    if (p.step >= p.now.steps.size()) {
        json::object plan = jobs::plan_answer(p.output, p.now.snap);
        plan["quick"] = true;                        // (not Check memory's)
        p.answers[p.now.key] = {seconds_now(), jobs::memory_room_gb(job_spec(shown_job()), panel_ && panel_->running())};
        auto plans = p.plans ? std::make_shared<ShownJob::Plans>(*p.plans) : std::make_shared<ShownJob::Plans>();
        (*plans)[p.now.key] = std::move(plan);
        p.plans = std::move(plans);
        p.now = {};
        if (p.todo.empty()) refresh();
        else plan_next();
        return;
    }
    const jobs::Step step = p.now.steps[p.step++];
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    for (const auto& [k, v] : step.env.items()) env.insert(qs(k), qs(v));
    // (the memory a job of this window holds is free again once it has ended)
    if (panel_ && panel_->running()) env.insert("LAMINA_FREE_GB", QString::number(physical_memory_bytes() / gb::kMemory));
    auto* proc = new QProcess(this);
    p.proc = proc;
    proc->setProcessEnvironment(env);
    proc->setWorkingDirectory(qs(jobs::places().repo));
    proc->setProcessChannelMode(QProcess::MergedChannels);
    auto done = [this, proc] {
        if (!planner_ || planner_->proc != proc) return;
        planner_->output += QString::fromUtf8(proc->readAllStandardOutput()).toStdString() + "\n";
        planner_->proc = nullptr;
        proc->deleteLater();
        plan_step();
    };
    connect(proc, &QProcess::finished, this, [done](int, QProcess::ExitStatus) { done(); });
    connect(proc, &QProcess::errorOccurred, this, [done](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) done();
    });
    QStringList args;
    for (size_t i = 1; i < step.argv.size(); i++) args << qs(step.argv[i]);
    proc->start(qs(step.argv[0]), args);
}

void JobTabs::free_memory_changed() {
    const int tab = tabs_->currentIndex();
    if (!panel_ || !isVisible() || !(tab == GRIDS || tab == OWN)) return;
    if (tab == GRIDS) sync_from_explore();           // (a map that was still being drawn)
    ask_checks(true);
}

// each optional output's size, for the settings chosen
void JobTabs::sync_sizes(const std::string& tab) {
    RunTabWidgets& w = shared_[tab];
    const bool own = tab == "custom";
    const jobs::JobSpec& s = job_spec(own ? OWN : pipelined() ? PIPELINE : GRIDS);
    const int64_t grid = own ? custom.grid : spec.grid;
    const std::string per = own ? "" : " per snapshot";
    const json::object& plan = own ? checked_.own_plan : checked_.grids_plan;
    auto show = [&](QCheckBox* box, const char* step, const char* tip, const char* sized_tip) {
        if (!box) return;
        if (!box->property("label").isValid()) box->setProperty("label", box->text());
        const double bytes = num_of(plan, step);
        box->setText(box->property("label").toString() + (bytes > 0 ? qs(" (" + gb::disk(bytes) + ")") : QString()));
        box->setToolTip(bytes > 0 ? sized_tip : tip);
    };
    // (the box's words without a size: show())
    w.keep_tess->setProperty("label", s.smooth() ? "Keep the smooth sheet for zooms" : "Keep a tessellation for zooms");
    const char* sized = own ? "Skipped when short of disk" : "Per snapshot; skipped when short of disk";
    show(w.keep_tess, "tessellation_b", "Skipped when short of disk", sized);
    show(w.brick_grids, "bricks_b", "From 512³; skipped when short of disk", sized);
    if (!own)
        for (const auto& f : jobs::kStackFields)
            stack_checks_[f.name]->setToolTip(qs(gb::disk(double(grid) * double(grid) * double(grid) * f.bytes) + " per snapshot"));
    // a field of its own: its components on the grid, in the job's precision
    const double cube = double(grid) * double(grid) * double(grid) * (jobs::job_precision(s) == "double" ? 8 : 4);
    auto field_tip = [&](QCheckBox* box, int n) {
        if (n <= 0) return;
        if (!box->property("tip").isValid()) box->setProperty("tip", box->toolTip());
        const QString tip = box->property("tip").toString();
        box->setToolTip(tip + (tip.isEmpty() ? "" : "\n") + qs(gb::disk(cube * n) + per));
    };
    for (const auto& x : w.mf_extra) {
        int n = 0;
        for (const auto& f : extra_fields_of(x.first)) n += extra_field(f)->ncomp;
        field_tip(x.second, n);
    }
    for (const auto& x : w.tng) field_tip(x.second, 1);
    for (const auto& [name, box] : w.tables) {
        const double bytes = box->isEnabled() ? num_of(plan, (name + "_b").c_str()) : 0;
        const double memory = box->isEnabled() ? num_of(plan, (name + "_memory").c_str()) : 0;
        box->setToolTip(box->property("tip").toString() + (memory > 0 ? qs("\nSkipped: needs " + gb::memory(memory) + " of memory")
                                                           : bytes > 0 ? qs("\n" + gb::disk(bytes) + per + "; skipped when short of disk") : QString()));
    }
    static const std::map<std::string, int> components = {{"velocity", 3}, {"divergence", 1}, {"shear", 5}, {"vorticity", 3}, {"gradient", 9}};
    for (const auto* row : {&w.twins, &w.rho})
        for (const auto& x : *row) field_tip(x.second, components.at(x.first));
}

}  // namespace lamina::app
