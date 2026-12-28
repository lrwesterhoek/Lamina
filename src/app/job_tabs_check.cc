// The memory check: asking the binary's own auto-tuner what the Grids tab's settings need per snapshot
// (run_ps_dtfe.sh / run_dtfe.sh AUTO_TUNE_REPORT=1, or the binary's --auto-tune-report for a file of one's own), one
// process per pass; the reports kept in mem_results for the checks and for a Pipeline job's plan of slice sizes.
#include <csignal>

#include "../posix_compat.h"
#include <deque>
#include <set>
#include <thread>

#include <QLabel>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>

#include "../analysis/jobs_detail.h"
#include "../analysis/machine.h"
#include "../analysis/util.h"
#include "job_tabs.h"
#include "run_panel.h"
#include "widgets.h"

namespace lamina::app {

namespace {
std::string check_key(const std::string& sim, int64_t n, std::optional<int64_t> nu) {
    json::array a{json::value(sim), json::value(n)};
    a.push_back(nu ? json::value(*nu) : json::value(nullptr));
    return json::serialize(a);
}

std::string plural_s(int64_t n, const char* one, const char* many) { return n == 1 ? one : many; }

std::string read_all(QProcess* p) {
    const QByteArray b = p->readAllStandardOutput();
    return QString::fromUtf8(b).toStdString();      // (invalid bytes replaced, as decode(errors="replace"))
}
}  // namespace

struct JobTabs::MemCheck {
    struct Pass {
        std::string sim;
        std::optional<int64_t> nu;
        std::vector<int64_t> snaps;
    };
    int job = GRIDS;
    std::string key;
    std::deque<Pass> passes;
    int64_t done = 0, failed = 0;
    std::unique_ptr<jobs::JobSpec> spec;
    std::vector<std::pair<std::string, std::vector<int64_t>>> first;
    Pass current;
    std::string buf;
    QProcess* proc = nullptr;
};

JobTabs::~JobTabs() {
    // a running memory check: its process tree stopped, not orphaned
    if (mcheck_ && mcheck_->proc && mcheck_->proc->state() != QProcess::NotRunning) {
        QProcess* p = mcheck_->proc;
        const std::vector<int64_t> tree = process_tree(p->processId());
        for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGTERM);
        p->waitForFinished(2000);
    }
}

void JobTabs::MemCheckDelete::operator()(MemCheck* m) const { delete m; }

bool JobTabs::checking() const { return mcheck_ != nullptr; }

void JobTabs::check_memory() {
    if (mcheck_ || panel_->running()) return;
    looks_.ask("memory check", [this, taken = std::make_shared<const ShownJob>(take())]() -> Looks::Then {
        const auto shown = std::make_shared<ShownJob>(*taken);
        const ShownJob& job = *shown;
        if (!shown->take_own_file() || !job.checkable()) return {};
        std::vector<std::pair<std::string, std::vector<int64_t>>> of;      // a Pipeline job's simulations, the snapshots each will compute
        if (job.job == PIPELINE)
            for (const std::string& sim : job.pipe.sims)
                if (jobs::detail::is_dir(jobs::sim_dir(sim, job.pipe.data_root)))
                    if (const std::vector<int64_t> todo = job.pipe.stale(sim, job.pipe.nu).first; !todo.empty()) of.emplace_back(sim, todo);
        return [this, shown, of] {
            if (!mcheck_ && !panel_->running()) check_memory_of(*shown, of);
        };
    });
}

void JobTabs::check_memory_of(const ShownJob& of_job, const std::vector<std::pair<std::string, std::vector<int64_t>>>& of) {
    const int job = of_job.job;
    const jobs::RunSpec& spec = of_job.spec;
    const jobs::PipelineSpec& pipe = of_job.pipe;
    const jobs::CustomSpec& custom = of_job.custom;
    MemCheckPtr mc(new MemCheck);
    mc->job = job;
    if (job == GRIDS) {
        // either estimator (a slice stack sizes its runs itself)
        if (spec.snapshots.empty() || spec.is_stack()) return;
        mc->key = spec.memory_key();
        std::vector<int64_t> snaps = spec.snapshots;
        std::sort(snaps.begin(), snaps.end());
        mc->passes.push_back({spec.sim, std::nullopt, snaps});
        mc->spec = spec.clone();
    } else if (job == OWN) {
        mc->key = custom.memory_key();
        mc->passes.push_back({jobs::detail::name_of(custom.input_file), std::nullopt, {0}});   // the bare line: 0
        mc->spec = custom.clone();
    } else if (job == PIPELINE) {
        if (pipe.snapshots.empty() && !pipe.own_snapshots) return;
        mc->key = pipe.memory_key();
        const std::optional<int64_t> nu = pipe.slice ? std::optional<int64_t>(pipe.nu) : std::nullopt;
        for (const auto& [sim, todo] : of) mc->passes.push_back({sim, nu, todo});
        if (mc->passes.empty()) {
            panel_->status()->setText("Nothing to check: every snapshot is up to date");
            return;
        }
        mc->spec = pipe.clone();
    } else {
        return;
    }
    for (const auto& p : mc->passes) mc->first.emplace_back(p.sim, p.snaps);
    if (!mem_results.contains(mc->key) || !mem_results[mc->key].is_object()) mem_results[mc->key] = json::object();
    mcheck_ = std::move(mc);
    next_check();
    refresh();
}

void JobTabs::next_check() {
    MemCheck* mc = mcheck_.get();
    if (!mc) return;
    if (mc->passes.empty()) {
        finish_check();
        return;
    }
    mc->current = mc->passes.front();
    mc->passes.pop_front();
    const MemCheck::Pass& pass = mc->current;
    jobs::Step step;
    if (mc->job == GRIDS) step = static_cast<jobs::RunSpec&>(*mc->spec).check_step();
    else if (mc->job == OWN) step = static_cast<jobs::CustomSpec&>(*mc->spec).check_step();
    else step = static_cast<jobs::PipelineSpec&>(*mc->spec).check_step(pass.sim, pass.snaps, pass.nu.value_or(0));
    mc->buf.clear();
    const int64_t n = int64_t(pass.snaps.size());
    panel_->status()->setText(qs("Checking memory: " + pass.sim + (pass.nu ? " at " + std::to_string(*pass.nu) + "²" : "") +
                                 ", " + std::to_string(n) + " snapshot" + plural_s(n, "", "s") + "…"));
    QProcessEnvironment penv = QProcessEnvironment::systemEnvironment();
    for (const auto& [k, v] : step.env.items()) penv.insert(qs(k), qs(v));
    auto* proc = new QProcess(this);
    proc->setProcessEnvironment(penv);
    proc->setWorkingDirectory(qs(jobs::places().repo));
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        if (mcheck_ && mcheck_->proc == proc) mcheck_->buf += read_all(proc);
    });
    connect(proc, &QProcess::finished, this, [this, proc](int code, QProcess::ExitStatus) { check_pass_done(proc, code); });
    const std::string program = step.argv.empty() ? std::string() : step.argv[0];
    connect(proc, &QProcess::errorOccurred, this, [this, proc, program](QProcess::ProcessError err) {
        // the check's process could not start (no 'finished' follows then): else the check would stay on forever
        if (!mcheck_ || mcheck_->proc != proc || err != QProcess::FailedToStart) return;
        mcheck_.reset();
        machine::forget_processes();
        panel_->status()->setText(qs("Memory check failed: could not start " + jobs::detail::name_of(program)));
        proc->deleteLater();
        refresh();
    });
    mc->proc = proc;
    QStringList args;
    for (size_t i = 1; i < step.argv.size(); i++) args << qs(step.argv[i]);
    proc->start(qs(program), args);
}

void JobTabs::check_pass_done(QProcess* proc, int code) {
    MemCheck* mc = mcheck_.get();
    proc->deleteLater();
    if (!mc || mc->proc != proc) return;            // cancelled meanwhile
    mc->buf += read_all(proc);
    mc->proc = nullptr;
    const MemCheck::Pass pass = mc->current;
    std::map<int64_t, json::object> reports;
    for (auto& [n, r] : jobs::parse_reports(mc->buf)) reports[n] = r;    // (a later report of a snapshot wins)
    // each record keeps the build it was taken under: under another one its device counts for nothing
    const bool built = jobs::job_gpu_built(*mc->spec);
    json::object& results = mem_results[mc->key].as_object();
    std::vector<int64_t> over;
    bool any = false;
    for (int64_t n : pass.snaps) {
        auto it = reports.find(n);
        if (it == reports.end()) continue;
        any = true;
        json::object r = it->second;
        r["gpu_built"] = built;
        const json::value* ob = r.if_contains("over_budget");
        if (ob && ((ob->is_bool() && ob->as_bool()) || (ob->is_number() && ob->to_number<double>() != 0))) over.push_back(n);
        results[check_key(pass.sim, n, pass.nu)] = r;
    }
    if (code != 0 || !any) {
        mc->failed++;               // a crashed pass, or one that reported nothing, is not "fits"
        // its output into the log, which the status line points to; the last 200 lines are enough
        std::vector<std::string> lines;
        {
            const std::string clean = jobs::strip_ansi(mc->buf);
            size_t a = 0;
            while (a < clean.size()) {
                size_t b = clean.find('\n', a);
                if (b == std::string::npos) b = clean.size();
                std::string line = clean.substr(a, b - a);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                lines.push_back(line);
                a = b + 1;
            }
        }
        std::string tail;
        const size_t from = lines.size() > 200 ? lines.size() - 200 : 0;
        for (size_t i = from; i < lines.size(); i++) tail += (i > from ? "\n" : "") + lines[i];
        panel_->log()->appendPlainText(qs("== memory check of " + pass.sim +
                                          (pass.nu ? " at " + std::to_string(*pass.nu) + "²" : "") +
                                          " failed (exit " + std::to_string(code) + "):\n" +
                                          (tail.empty() ? "(no output)" : tail)));
    }
    mc->done++;
    // a new slice: what does not fit is tried again at half its size
    if (pass.nu && !over.empty() && *pass.nu / 2 >= jobs::kAdaptiveMinNu)
        mc->passes.push_back({pass.sim, *pass.nu / 2, over});
    next_check();
}

void JobTabs::finish_check() {
    MemCheckPtr mc = std::move(mcheck_);
    machine::forget_processes();        // the check's own PS-DTFE must not read as "already running"
    json::object results;
    if (const json::value* v = mem_results.if_contains(mc->key); v && v->is_object()) results = v->as_object();
    auto over_budget = [](const json::value& r) {
        const json::value* ob = r.is_object() ? r.as_object().if_contains("over_budget") : nullptr;
        return ob && ((ob->is_bool() && ob->as_bool()) || (ob->is_number() && ob->to_number<double>() != 0));
    };
    int64_t over = 0;                                       // the snapshots that do not fit
    std::map<int64_t, int64_t, std::greater<>> smaller;     // ... and those that get a smaller slice than asked for, by its size
    const auto* sliced = mc->job == PIPELINE ? static_cast<const jobs::PipelineSpec*>(mc->spec.get()) : nullptr;
    if (sliced && sliced->slice) {
        json::object plan;
        for (const auto& [sim, snaps] : mc->first)
            for (int64_t n : snaps) {
                // the plane sizes checked for this snapshot, from the one asked for down; the largest that fits, else the smallest
                std::set<int64_t, std::greater<>> sizes;
                for (const auto& kv : results) {
                    const json::value k = lamina::parse_json(std::string(kv.key()));
                    const json::array& a = k.as_array();
                    if (a.size() == 3 && a[0].is_string() && a[0].as_string() == sim && a[1].to_number<int64_t>() == n &&
                        !a[2].is_null() && a[2].to_number<int64_t>() <= sliced->nu)
                        sizes.insert(a[2].to_number<int64_t>());
                }
                if (sizes.empty()) continue;
                std::optional<int64_t> pick;
                for (int64_t nu : sizes)
                    if (!over_budget(results.at(check_key(sim, n, nu)))) {
                        pick = nu;
                        break;
                    }
                if (!pick || (*pick != sliced->nu && !sliced->adaptive)) over++;
                else if (*pick != sliced->nu) smaller[*pick]++;
                char name[32];
                std::snprintf(name, sizeof name, "%03lld", static_cast<long long>(n));
                json::value& s = plan[sim];
                if (!s.is_object()) s = json::object();
                s.as_object()[name] = pick ? *pick : *sizes.rbegin();
            }
        pipe.plan = plan;
        pipe.plan_key = mc->key;
        pipe.plan_nu = sliced->nu;
        if (on_save) on_save();
    } else
        for (const auto& kv : results)
            if (over_budget(kv.value())) over++;
    std::vector<std::string> parts;
    if (over) parts.push_back(std::to_string(over) + " do" + plural_s(over, "es", "") + " not fit");
    for (const auto& [nu, n] : smaller) parts.push_back(std::to_string(n) + " fit" + plural_s(n, "s", "") + " at " + std::to_string(nu) + "²");
    if (parts.empty() && !results.empty()) parts.push_back("all fit");
    if (mc->failed) parts.push_back(std::to_string(mc->failed) + " failed (see the log)");
    std::string text = "Memory check: ";
    for (size_t i = 0; i < parts.size(); i++) text += (i ? "; " : "") + parts[i];
    panel_->status()->setText(qs(text));
    refresh();
}

void JobTabs::cancel_check() {
    MemCheckPtr mc = std::move(mcheck_);
    if (mc && mc->proc && mc->proc->state() != QProcess::NotRunning)
        std::thread([pid = mc->proc->processId()] {
            const std::vector<int64_t> tree = process_tree(pid);
            for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGTERM);
        }).detach();
    panel_->status()->setText("Memory check cancelled");
    refresh();
}

QProcess* JobTabs::check_process() const { return mcheck_ ? mcheck_->proc : nullptr; }

}  // namespace lamina::app
