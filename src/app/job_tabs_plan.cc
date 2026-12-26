// What the shown Grids, Pipeline or own-file job will take: the memory it needs beside what this computer has free, and
// what it writes beside the free disk space. Half a second after the last change the job's program plans it from the
// snapshot's header alone (run_plan.h), in processes of its own, one answer kept per settings; Check memory
// (job_tabs_check.cc) stays for the exact answer from the particles, which goes before this one.
#include <csignal>

#include "../posix_compat.h"
#include <algorithm>
#include <chrono>
#include <deque>
#include <filesystem>
#include <map>
#include <set>

#include <QCheckBox>
#include <QProcess>
#include <QProcessEnvironment>
#include <QTimer>

#include "../analysis/fieldset.h"
#include "../analysis/jobs_detail.h"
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
std::string number(double gigabytes) {               // of 2^30 bytes, without the unit
    std::string t = gb::memory(gigabytes * gb::kMemory);
    return t.substr(0, t.size() - 3);
}
std::string squared(int64_t n) { return std::to_string(n) + "²"; }
// the snapshots to compute, without those the driver is still asked about
std::vector<int64_t> to_do(const jobs::ToCompute& c) {
    std::vector<int64_t> out;
    for (const int64_t n : c.todo)
        if (!(c.asking && c.unsure.count(n))) out.push_back(n);
    return out;
}
// "use a, b or c": what a job that does not fit has left to lower
std::string use_one_of(const std::vector<std::string>& ways) {
    std::string out = "use ";
    for (size_t i = 0; i < ways.size(); i++) out += (i == 0 ? "" : i + 1 == ways.size() ? " or " : ", ") + ways[i];
    return out;
}
}  // namespace

struct JobTabs::Planner {
    struct Answer {
        json::object plan;
        double made = 0;                             // when, and the memory the runs could take then
        double room = 0;
    };
    std::map<std::string, Answer> answers;
    std::deque<Planned> todo;
    Planned now;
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

const json::object* JobTabs::plan_of(const std::string& key) const {
    if (!planner_) return nullptr;
    const auto it = planner_->answers.find(key);
    return it != planner_->answers.end() ? &it->second.plan : nullptr;
}

std::string JobTabs::plan_key(const jobs::JobSpec& s, const std::string& sim, std::optional<int64_t> nu) const {
    const std::string program = jobs::places().repo + "/" + jobs::binary_name(s.estimator(), jobs::job_precision(s), s.dim());
    std::string key = s.memory_key() + "|" + s.mean_field_extra + "|" + s.tng_fields + "|" + sim + "|" + (nu ? std::to_string(*nu) : "") + "|" + jobs::detail::file_stamp(program);
    if (s.is_custom()) key += "|" + custom.output_dir + "|" + jobs::detail::file_stamp(jobs::detail::expanded(custom.input_file));
    return key;
}

// the plans the shown job needs: one snapshot of a simulation stands for its others (their headers say the same)
std::vector<JobTabs::Planned> JobTabs::to_plan(int job) {
    std::vector<Planned> out;
    if (job == GRIDS) {
        if (spec.sim.empty() || spec.is_stack() || spec.snapshots.empty() || !jobs::root_ok(spec.data_root)) return out;
        for (const int64_t n : to_do(spec.to_compute())) {
            const std::string folder = spec.sim_path() + "/snapdir_" + jobs::detail::snap3(n);
            if (!jobs::detail::is_file(folder + "/combined_" + jobs::detail::snap3(n) + ".hdf5")) continue;
            jobs::RunSpec one = spec;
            one.snapshots = {n};
            out.push_back({plan_key(spec, spec.sim, std::nullopt), n, jobs::plan_steps(spec, one.check_step())});
            break;
        }
    } else if (job == OWN) {
        if (custom_checkable()) out.push_back({plan_key(custom, "", std::nullopt), 0, jobs::plan_steps(custom, custom.check_step())});
    } else if (job == PIPELINE) {
        if (!jobs::root_ok(pipe.data_root) || (pipe.snapshots.empty() && !pipe.own_snapshots)) return out;
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            std::map<int64_t, int64_t> sizes;        // a plane size, and a snapshot of it
            for (const int64_t n : to_do(pipe.to_compute(sim))) sizes.emplace(plane_size(sim, n), n);
            for (const auto& [size, n] : sizes)
                for (int64_t nu = size;; nu /= 2) {  // (a size that does not fit: the smaller ones too)
                    const std::string key = plan_key(pipe, sim, nu);
                    out.push_back({key, n, jobs::plan_steps(pipe, pipe.check_step(sim, {n}, nu))});
                    const json::object* plan = plan_of(key);
                    if (!plan || num_of(*plan, "predicted_gb") <= memory_room(pipe) || nu / 2 < jobs::kAdaptiveMinNu) break;      // (0: no slice)
                }
        }
    }
    return out;
}

// the pixels a side of a snapshot's new slice; 0: the job has none
int64_t JobTabs::plane_size(const std::string& sim, int64_t snap) const {
    if (!pipe.slice) return 0;
    if (pipe.planned())
        if (const auto nu = pipe.planned_nu(sim, snap); nu && *nu) return *nu;
    return pipe.nu;
}

// (a job of this window that is running has ended when the next one starts)
double JobTabs::memory_room(const jobs::JobSpec& s) const { return jobs::memory_room_gb(s, panel_ && panel_->running()); }

void JobTabs::plan_soon() {
    if (!plan_by_itself) return;
    if (!planner_) {
        planner_.reset(new Planner);
        planner_->timer.setSingleShot(true);
        planner_->timer.setInterval(500);
        connect(&planner_->timer, &QTimer::timeout, this, [this] { plan_next(); });
    }
    Planner& p = *planner_;
    p.todo.clear();
    const int job = shown_job();
    const jobs::JobSpec& s = job_spec(job);
    for (auto& ask : to_plan(job)) {
        const auto it = p.answers.find(ask.key);
        if (it != p.answers.end()) {
            // planned with another room: again where the answer may change (not more than twice a minute)
            const double need = num_of(it->second.plan, "predicted_gb"), room = memory_room(s);
            const bool fitted = need <= it->second.room, fits = need <= room;
            if (need <= 0 || (fitted ? fits : room < 1.05 * it->second.room) || seconds_now() - it->second.made < 30) continue;
        }
        if (!p.proc || p.now.key != ask.key) p.todo.push_back(std::move(ask));
    }
    if (p.todo.empty()) p.timer.stop();
    else if (!p.proc) p.timer.start();               // (once more after each change)
}

bool JobTabs::planning() const {
    return planner_ && (planner_->proc || planner_->timer.isActive() || !planner_->todo.empty());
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
        p.answers[p.now.key] = {std::move(plan), seconds_now(), memory_room(job_spec(shown_job()))};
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

// ================================================================ memory
JobTabs::MemoryFit JobTabs::memory_fit(const jobs::JobSpec& s, const json::object& plan, const std::string& sim, int64_t grid,
                                       const std::string& points) {
    MemoryFit f;
    f.need = num_of(plan, "predicted_gb");
    f.room = memory_room(s);
    f.sure = !plan.contains("quick");
    const double alone = jobs::memory_room_gb(s, true);
    // (the peaks belong to the split of a computer with nothing else on it, or to the one that is set)
    if (f.room >= 0.9 * alone || jobs::job_partition(s) > 0)
        if (const auto peak = jobs::earlier_peak_gb(runs(), s, sim, grid, points); peak && *peak >= f.need) f.need = *peak, f.sure = true;
    f.fits = f.need <= f.room;
    f.alone = f.need <= alone;
    // (the grids that find no room in the scratch folder stay in memory)
    const std::string& scratch = s.is_custom() ? custom.scratch_dir : s.kind() == "pipeline" ? pipe.scratch_dir : spec.scratch_dir;
    if (const double bytes = num_of(plan, "scratch_b"); bytes > 0) {
        const double free = disk_free_bytes(nearest_folder(jobs::detail::expanded(scratch)));
        if (free > 0 && 1.05 * bytes + std::min(2e9, bytes) > free) f.scratch = bytes, f.scratch_free = free;
    }
    return f;
}

// (the smooth sheet's memory grows with the cube of its sites)
static void offer_fewer_sites(std::vector<std::string>& ways, const jobs::JobSpec& s) {
    if (const double sites = jobs::job_smooth_sites(s); s.smooth() && sites != 1) ways.insert(ways.begin(), "fewer sites per spacing (More)");
}

std::vector<std::pair<std::string, std::string>> JobTabs::memory_lines(int job) {
    std::vector<std::pair<std::string, std::string>> out;
    std::string slower;                              // what of the settings makes the runs several times slower
    auto fit = [&](const jobs::JobSpec& s, const json::object& r, const std::string& sim, int64_t grid, const std::string& points) {
        if (slower.empty()) slower = jobs::slower_text(r);
        return memory_fit(s, r, sim, grid, points);
    };
    std::vector<MemoryFit> fits;
    std::vector<std::pair<std::string, std::string>> unchecked;     // (the simulation where there are several, the snapshot)
    MemoryFit beside, server, scratch;               // the most a run needs that would fit with nothing else running; that one
                                                     // is short of as much as a tessellation holds, or not; without scratch
    bool counting = false;                           // (the driver has not said yet what it will compute)
    auto put = [&](const MemoryFit& f, const std::string& what, const std::string& instead) {
        if (f.scratch > scratch.scratch) scratch = f;
        if (f.fits) {
            if (!(f.scratch > 0)) fits.push_back(f);
            return;
        }
        const auto busy = f.alone ? jobs::busy_problems(f.need, f.room) : jobs::Problems{};
        if (std::any_of(busy.begin(), busy.end(), [](auto& p) { return p.first == "warning"; })) {
            if (f.need > beside.need) beside = f;
            return;
        }
        if (!busy.empty() && f.need > server.need) server = f;
        out.emplace_back("warning", what + " needs ~" + number(f.need) + " of " + gb::memory(f.room * gb::kMemory) + ": " + instead);
    };
    // the memory check's own answer goes first, while it was made with the memory there is
    auto checked = [&](const jobs::JobSpec& s, const std::string& sub) -> const json::object* {
        const json::value* all = mem_results.if_contains(s.memory_key());
        const json::value* r = all && all->is_object() ? all->as_object().if_contains(sub) : nullptr;
        if (!r || !r->is_object() || !(num_of(r->as_object(), "predicted_gb") > 0)) return nullptr;
        const double need = num_of(r->as_object(), "predicted_gb"), made = num_of(r->as_object(), "budget_gb"), room = memory_room(s);
        return need <= room || (made <= 1.02 * room && room <= 1.05 * made) ? &r->as_object() : nullptr;
    };
    auto sub_key = [](const std::string& sim, int64_t n, int64_t nu) {      // (nu 0: without a new slice)
        json::array a{json::value(sim), json::value(n)};
        a.push_back(nu ? json::value(nu) : json::value(nullptr));
        return json::serialize(a);
    };
    // the grids alone are too large for the memory, of one simulation and of several alike: said once
    auto grids_too_large = [&](const jobs::JobSpec& s, const json::object& plan, const MemoryFit& f, const std::string& folder) {
        const double grids = num_of(plan, "run_b");
        if (f.fits || f.alone || !folder.empty() || !(grids > f.room * gb::kMemory) || s.estimator() != "ps" || s.smooth()) return false;
        const std::pair<std::string, std::string> line{"warning", gb::memory(grids) + " of grids do not fit in " + gb::memory(f.room * gb::kMemory) +
                                                                      ": set a scratch folder (Settings) or choose Slice stack"};
        if (std::find(out.begin(), out.end(), line) == out.end()) out.push_back(line);
        return true;
    };
    if (job == GRIDS && !spec.sim.empty() && !spec.is_stack()) {
        std::vector<std::string> ways = {"fewer fields"};
        offer_fewer_sites(ways, spec);
        if (!spec.slice_plane.empty()) ways.push_back("a smaller hi-res slice");
        if (spec.scratch_dir.empty()) ways.push_back("a scratch folder (Settings)");
        const std::string instead = use_one_of(ways);
        const std::string points = spec.slice_plane.empty() ? "" : jobs::detail::expanded(spec.slice_plane);
        const json::object* plan = plan_of(plan_key(spec, spec.sim, std::nullopt));
        std::vector<int64_t> planned;
        const auto count = spec.to_compute();
        counting = count.asking;
        for (const int64_t n : to_do(count)) {
            if (const json::object* r = checked(spec, sub_key(spec.sim, n, 0)))
                put(fit(spec, *r, spec.sim, spec.grid, points), "Snapshot " + jobs::detail::snap3(n), instead);
            else planned.push_back(n);
        }
        if (plan && num_of(*plan, "predicted_gb") > 0 && !planned.empty()) {
            const MemoryFit f = fit(spec, *plan, spec.sim, spec.grid, points);
            if (!grids_too_large(spec, *plan, f, spec.scratch_dir))
                put(f, planned.size() == 1 ? "Snapshot " + jobs::detail::snap3(planned[0]) : "Each snapshot", instead);
        } else if (plan)
            for (const int64_t n : planned) unchecked.emplace_back("", jobs::detail::snap3(n));
    } else if (job == OWN && !custom.input_file.empty()) {
        const json::object* r = checked(custom, sub_key(jobs::detail::name_of(custom.input_file), 0, 0));
        if (!r) r = plan_of(plan_key(custom, "", std::nullopt));
        std::vector<std::string> ways = {"a smaller grid", "fewer fields"};
        offer_fewer_sites(ways, custom);
        if (custom.scratch_dir.empty()) ways.push_back("a scratch folder (Settings)");
        if (r && num_of(*r, "predicted_gb") > 0)
            put(fit(custom, *r, "", custom.grid, custom.sample_points), "This run", use_one_of(ways));
        else if (r) out.emplace_back("info", num_of(*r, "run_b") > 0 ? "No memory prediction for this run" : "Memory not checked");
    } else if (job == PIPELINE && (!pipe.snapshots.empty() || pipe.own_snapshots)) {
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            const std::string name = pipe.sims.size() > 1 ? sim + " " : "Snapshot ";
            const auto at = [](int64_t nu) { return nu ? " at " + squared(nu) : std::string(); };
            auto fit_at = [&](const json::object& r, int64_t nu) {
                const std::string points = !nu ? "" : jobs::sim_dir(sim, pipe.data_root) + "/hires_plane_" + pipe.axis + std::to_string(nu) + ".bin";
                return fit(pipe, r, sim, pipe.grid, points);
            };
            // the largest of the smaller sizes that fits
            auto smaller = [&](int64_t n, int64_t nu) {
                std::vector<std::string> ways = {"fewer fields"};
                if (nu) ways.insert(ways.begin(), "fewer pixels");
                offer_fewer_sites(ways, pipe);
                if (pipe.scratch_dir.empty()) ways.push_back("a scratch folder (Settings)");
                if (!nu) return use_one_of(ways);
                for (int64_t k = nu / 2; k >= jobs::kAdaptiveMinNu; k /= 2) {
                    const json::object* r = checked(pipe, sub_key(sim, n, k));
                    if (!r) r = plan_of(plan_key(pipe, sim, k));
                    if (!r || !(num_of(*r, "predicted_gb") > 0)) return use_one_of(ways);
                    if (fit_at(*r, k).fits) return "use " + squared(k);
                }
                if (nu / 2 >= jobs::kAdaptiveMinNu) ways.erase(ways.begin());              // (none of the sizes fits)
                return use_one_of(ways);
            };
            std::map<int64_t, std::vector<int64_t>> planned;
            const auto count = pipe.to_compute(sim);
            counting = counting || count.asking;
            for (const int64_t n : to_do(count)) {
                const int64_t nu = plane_size(sim, n);
                if (const json::object* r = checked(pipe, sub_key(sim, n, nu)))
                    put(fit_at(*r, nu), name + jobs::detail::snap3(n) + at(nu), smaller(n, nu));
                else planned[nu].push_back(n);
            }
            for (const auto& [nu, snaps] : planned) {
                const json::object* plan = plan_of(plan_key(pipe, sim, nu));
                if (plan && num_of(*plan, "predicted_gb") > 0) {
                    const MemoryFit f = fit_at(*plan, nu);
                    if (nu || !grids_too_large(pipe, *plan, f, pipe.scratch_dir))
                        put(f, (snaps.size() == 1 ? name + jobs::detail::snap3(snaps[0]) : pipe.sims.size() > 1 ? sim : "Each snapshot") + at(nu),
                            smaller(snaps[0], nu));
                } else if (plan)
                    for (const int64_t n : snaps) unchecked.emplace_back(pipe.sims.size() > 1 ? sim + " " : "", jobs::detail::snap3(n));
            }
        }
    }
    for (const MemoryFit& f : {beside, beside.need > 0 ? MemoryFit() : server})
        if (f.need > 0)
            for (const auto& p : jobs::busy_problems(f.need, f.room)) out.push_back(p);
    if (scratch.scratch > 0)
        out.emplace_back("warning", "Not enough disk for the scratch folder: ~" + gb::disk(scratch.scratch) + " needed, " +
                                        gb::disk(scratch.scratch_free) + " free");
    if (!counting && out.empty() && !fits.empty()) {
        const auto big = std::max_element(fits.begin(), fits.end(), [](auto& a, auto& b) { return a.need < b.need; });
        // (the quick plan does not see how clustered the particles are)
        const bool sure = std::all_of(fits.begin(), fits.end(), [](auto& f) { return f.sure || f.need <= 0.8 * f.room; });
        out.emplace_back(sure ? "ok" : "info", std::string(sure ? "Memory: fits (" : "Memory: probably fits (") + (fits.size() > 1 ? "at most " : "") +
                                                   "~" + number(big->need) + " of " + gb::memory(big->room * gb::kMemory) +
                                                   (sure ? ")" : "): run Check memory to be sure"));
    }
    if (!counting && !unchecked.empty()) {
        std::string list;
        for (size_t i = 0; i < std::min<size_t>(12, unchecked.size()); i++) {    // ("TNG50-3-Dark 004 017, TNG100-3-Dark 004")
            const bool same = i && unchecked[i - 1].first == unchecked[i].first;
            list += (same ? " " : i ? ", " : "") + (same ? "" : unchecked[i].first) + unchecked[i].second;
        }
        out.emplace_back("info", "Memory not checked for " + list + (unchecked.size() > 12 ? " …" : ""));
    }
    if (!slower.empty()) out.emplace_back("info", "Slower engine because of: " + slower);
    return out;
}

void JobTabs::free_memory_changed() {
    const int tab = tabs_->currentIndex();
    if (!isVisible() || !(tab == GRIDS || tab == OWN)) return;
    if (tab == GRIDS) sync_from_explore();           // (a map that was still being drawn)
    std::vector<std::string> levels;
    for (const auto& l : memory_lines(shown_job())) levels.push_back(l.first);
    if (levels != memory_levels_) refresh();
    else plan_soon();
}

// Export's job: the memory check's answers, else the plans
JobNeeds JobTabs::job_needs() {
    JobNeeds needs;
    const std::string kind = job_kind();
    const std::string key = kind == "grids" ? spec.memory_key() : kind == "custom" ? custom.memory_key() : kind == "pipeline" ? pipe.memory_key() : "";
    if (const json::value* v = key.empty() ? nullptr : mem_results.if_contains(key); v && v->is_object())
        for (const auto& kv : v->as_object())
            if (kv.value().is_object()) needs.memory_gb = std::max(needs.memory_gb, num_of(kv.value().as_object(), "predicted_gb"));
    if (!(needs.memory_gb > 0) && !key.empty())
        for (const auto& ask : to_plan(shown_job()))
            if (const json::object* plan = plan_of(ask.key)) needs.memory_gb = std::max(needs.memory_gb, num_of(*plan, "predicted_gb"));
    if (const auto t = cpu_time_estimate()) needs.seconds = t->seconds * double(std::max<size_t>(1, spec.to_compute().todo.size()));
    return needs;
}

// ================================================================ disk
std::optional<JobTabs::DiskNeed> JobTabs::disk_need(int job) {
    DiskNeed d;
    auto add = [&](const jobs::JobSpec& s, const std::string& key, int64_t snaps, const std::string& folder, double once = 0) {
        const json::object* plan = plan_of(key);
        if (!plan || !(num_of(*plan, "run_b") > 0) || snaps <= 0) return;
        const jobs::WriteNeed w = jobs::write_need(s, *plan);
        d.free = disk_free_bytes(nearest_folder(folder));
        d.first = std::max(d.first, once + w.sure);
        d.snapshots += snaps;
        d.all += once;
        d.all += jobs::bytes_to_write(w, snaps, d.free - d.all);
    };
    if (job == GRIDS && !spec.sim.empty() && !spec.is_stack() && !spec.plan_only) {
        const auto count = spec.to_compute();
        d.known = count.unsure.empty();
        add(spec, plan_key(spec, spec.sim, std::nullopt), int64_t(count.todo.size() - count.unsure.size()), spec.sim_path());
    } else if (job == OWN && !custom.input_file.empty())
        add(custom, plan_key(custom, "", std::nullopt), 1, std::filesystem::path(custom.output_root()).parent_path().generic_string());
    else if (job == PIPELINE && !pipe.plan_only && (!pipe.snapshots.empty() || pipe.own_snapshots))
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            std::map<int64_t, int64_t> sizes;
            const auto count = pipe.to_compute(sim);
            d.known = d.known && count.unsure.empty();
            for (const int64_t n : count.todo)
                if (!count.unsure.count(n)) sizes[plane_size(sim, n)]++;
            for (const auto& [nu, snaps] : sizes) {
                const std::string slice = pipe.plane_json(sim, nu);
                double points = 0;                       // the slice's file, made once: x, y and z of each point
                if (nu && (!jobs::detail::is_file(slice.substr(0, slice.size() - 5) + ".bin") || pipe.plane_matches(sim, nu) == std::optional<bool>(false)))
                    points = 24. * double(pipe.plane_points(nu));
                add(pipe, plan_key(pipe, sim, nu), snaps, jobs::sim_dir(sim, pipe.data_root), points);
            }
        }
    if (!(d.all > 0)) return std::nullopt;
    return d;
}

std::string JobTabs::disk_text(int job) {
    const auto d = disk_need(job);
    if (!d || !d->known) return "";
    return "≈ " + gb::disk(d->all) + " to write" + (d->free > 0 ? ", " + gb::disk(d->free) + " free" : std::string());
}

void JobTabs::disk_problem(int job, jobs::Problems& problems) {
    const auto d = disk_need(job);
    if (!d || !(d->free > 0) || d->all <= d->free) return;
    const bool none = d->first > d->free;            // (else the first ones fit)
    problems.emplace_back(none ? "error" : "warning",
                          "Not enough disk: ~" + gb::disk(none ? d->first : d->all) + " needed" +
                              (none && d->snapshots > 1 ? " per snapshot, " : ", ") + gb::disk(d->free) + " free");
}

// each optional output's size, for the settings chosen
void JobTabs::sync_sizes(const std::string& tab) {
    RunTabWidgets& w = shared_[tab];
    const bool own = tab == "custom", pipeline = !own && pipelined();
    const jobs::JobSpec& s = job_spec(own ? OWN : pipeline ? PIPELINE : GRIDS);
    const int64_t grid = own ? custom.grid : spec.grid;
    const std::string per = own ? "" : " per snapshot";
    const json::object* plan = own ? plan_of(plan_key(custom, "", std::nullopt)) : nullptr;
    if (!own && !pipeline) plan = plan_of(plan_key(spec, spec.sim, std::nullopt));
    for (const auto& sim : pipe.sims)
        if (pipeline && !plan) plan = plan_of(plan_key(pipe, sim, pipe.slice ? pipe.nu : 0));
    auto show = [&](QCheckBox* box, const char* step, const char* tip, const char* sized_tip) {
        if (!box) return;
        if (!box->property("label").isValid()) box->setProperty("label", box->text());
        const double bytes = plan ? num_of(*plan, step) : 0;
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
    static const std::map<std::string, int> components = {{"velocity", 3}, {"divergence", 1}, {"shear", 5}, {"vorticity", 3}, {"gradient", 9}};
    for (const auto* row : {&w.twins, &w.rho})
        for (const auto& x : *row) field_tip(x.second, components.at(x.first));
}

}  // namespace lamina::app
