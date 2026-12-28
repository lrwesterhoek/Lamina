// What the job of the tab shown would do and what it takes (shown_job.h). Its memory beside what this computer has free,
// and what it writes beside the free disk space, come from the plans that the job tabs have the job's program make
// (job_tabs_plan.cc); the memory check's exact answers (job_tabs_check.cc) go before those.
#include "shown_job.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <tuple>

#include "../analysis/ascii.h"
#include "../analysis/jobs_detail.h"
#include "../analysis/preset_needs.h"
#include "../analysis/run_plan.h"
#include "../analysis/util.h"
#include "job_lists.h"

namespace lamina::app {

namespace {
std::string n3(int64_t n) { return jobs::detail::snap3(n); }
std::string plural(int64_t n) { return n != 1 ? "s" : ""; }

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

// the time of n snapshots: "≈ 12 min per snapshot, 1.5 h in all"; rough: "~12 min per snapshot, 1.5 h in all, rough"
std::string time_text(const times::Expected& all, int64_t n) {
    if (n < 2) return times::about(all, "≈ ");
    return (all.rough ? "~" : "≈ ") + times::duration(all.seconds / double(n)) + " per snapshot, " + times::duration(all.seconds) +
           " in all" + (all.rough ? ", rough" : "");
}
std::string to_compute_text(const jobs::ToCompute& c) {
    if (c.asking) return "counting the snapshots to compute…";
    const int64_t n = int64_t(c.todo.size());
    if (n == c.total && c.unsure.empty()) return std::to_string(n) + " snapshot" + plural(n);
    return (c.unsure.empty() ? "" : "at most ") + std::to_string(n) +
           (n == c.total && !c.unsure.empty() ? "" : " of " + std::to_string(c.total)) + " snapshot" + plural(c.total) + " to compute";
}
std::string joined(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) out += (out.empty() ? "" : "   ·   ") + p;
    return out;
}

}  // namespace

const std::vector<runlog::RunRecord>& ShownJob::records() const {
    static const std::vector<runlog::RunRecord> none;
    return runs ? *runs : none;
}

std::string ShownJob::kind() const {
    switch (job) {
        case DATA: return "data";
        case GRIDS: return "grids";
        case OWN: return "custom";
        case PIPELINE: return "pipeline";
        case PLOTS: return "plots";
    }
    return "";
}

json::object ShownJob::settings() const {
    if (job == DATA) return data.to_dict();
    if (job == PLOTS) return plots.to_dict();
    return kind().empty() ? json::object() : job_spec().to_dict();
}

std::optional<jobqueue::Built> ShownJob::built() const {
    if (kind().empty()) return std::nullopt;
    try {
        return jobqueue::Built::of(kind(), settings());
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::string ShownJob::script_kind() const { return job == GRIDS && spec.is_stack() ? "stack" : kind(); }

std::string ShownJob::script_name() const {
    std::string name;
    switch (job) {
        case DATA: name = data.sim + "-data"; break;
        case OWN: name = jobs::detail::name_of(custom.output_root()) + "-" + std::to_string(custom.grid); break;
        case PIPELINE: name = (pipe.sims.empty() ? "" : pipe.sims[0]) + "-" + std::to_string(pipe.grid); break;
        case PLOTS: name = plots.sim + "-figures"; break;
        default: name = spec.sim + "-" + std::to_string(spec.grid);
    }
    for (char& c : name)
        if (ascii::space(c) || c == '"' || c == '\'' || c == '\\' || c == '/') c = '-';
    return name[0] == '-' ? "lamina" + name : name;
}

bool ShownJob::take_own_file() {
    if (job != OWN || !own_before) return true;
    const lists::OwnFile file = lists::own_file(custom.input_file, *own_before, root);
    if (file.tells.unread) return false;
    file.into(custom);
    own_before.reset();
    return true;
}

const jobs::ToCompute& ShownJob::to_compute(const std::string& sim) const {
    const auto it = to_compute_.find(sim);
    return it != to_compute_.end() ? it->second : to_compute_.emplace(sim, sim.empty() ? spec.to_compute() : pipe.to_compute(sim)).first->second;
}


std::pair<std::vector<jobs::Step>, jobs::Problems> ShownJob::steps() const {
    std::vector<jobs::Step> steps;
    jobs::Problems problems;
    const auto overwrites = [&](const std::string& of, const std::string& prefix, const jobs::ToCompute& c, bool named) {
        for (auto& p : jobs::overwrite_problems(of, root, prefix, c, named)) problems.push_back(p);
    };
    switch (job) {
        case DATA:
            if (!data.sim.empty() && jobs::root_ok(data.data_root)) steps = data.steps();
            problems = data.problems();
            break;
        case GRIDS:
            if (!spec.sim.empty() && jobs::root_ok(spec.data_root)) steps = spec.steps();
            problems = spec.problems();
            if (!spec.is_stack() && !spec.plan_only && !steps.empty())
                overwrites(spec.sim, spec.estimator() == "ps" ? spec.output_prefix : "output", to_compute(), false);
            break;
        case OWN:
            if (!custom.input_file.empty()) steps = custom.steps();
            problems = custom.problems();
            break;
        case PIPELINE:
            if (spec.snapshots.empty() && !pipe.own_snapshots) {       // (none named is all of them to the driver)
                problems = spec.problems();
                break;
            }
            if (jobs::root_ok(pipe.data_root)) steps = pipe.steps();
            problems = pipe.problems();
            for (const auto& s : pipe.plan_only ? std::vector<std::string>{} : pipe.sims) overwrites(s, pipe.output_prefix, to_compute(s), pipe.sims.size() > 1);
            break;
        case PLOTS:
            if (!plots.sim.empty() && jobs::root_ok(plots.data_root)) steps = plots.steps();
            problems = plots.problems();
            if (panel && !running && !plots.coming.empty()) {       // (Run would draw before the jobs that wait)
                jobs::PlotSpec now = plots;
                now.coming.clear();
                if (now.problems() != problems) problems.emplace_back("warning", "What these need is still in the queue: use Add to queue");
            }
            break;
        default: break;
    }
    return {steps, problems};
}


ShownJob::Checked ShownJob::check() const {
    Checked c;
    std::tie(c.steps, c.problems) = steps();
    if ((job == GRIDS || job == PIPELINE) && !spec.is_stack() && !c.steps.empty()) {      // (what is overwritten, and the disk: nothing to a dry run)
        c.clear = std::none_of(c.problems.begin(), c.problems.end(), jobs::stops);
        c.clear_queue = std::none_of(c.problems.begin(), c.problems.end(), jobs::stops_queue);
    }
    const auto disk = disk_need();
    disk_problem(disk, c.problems);
    table_problems(c.problems);
    if (c.steps.empty() && std::none_of(c.problems.begin(), c.problems.end(), jobs::stops)) c.problems.emplace_back("hint", "Nothing to run");
    c.memory = memory_lines();
    c.estimate = estimate(c.steps, disk);
    c.checkable = checkable();
    c.to_plan = to_plan();
    c.room = memory_room();
    // (the grids page's sizes: of its shown job, for a Pipeline job of the first simulation that has a plan)
    if (const json::object* plan = plan_of(plan_key(custom, "", std::nullopt))) c.own_plan = *plan;
    if (job == PIPELINE) {
        for (const auto& sim : pipe.sims)
            if (const json::object* plan = plan_of(plan_key(pipe, sim, pipe.slice ? pipe.nu : 0))) {
                c.grids_plan = *plan;
                break;
            }
    } else if (const json::object* plan = plan_of(plan_key(spec, spec.sim, std::nullopt))) {
        c.grids_plan = *plan;
    }
    c.tells = jobs::file_tells(custom.input_file);
    c.box_mpc = custom.box_mpc();
    return c;
}

bool ShownJob::checkable() const {
    if (job == GRIDS || job == PIPELINE) return (!spec.snapshots.empty() || each_its_own()) && !spec.sim.empty() && jobs::root_ok(spec.data_root);
    return job == OWN && custom_checkable();
}

bool ShownJob::custom_checkable() const {
    // the check of a file of one's own needs the estimator's binary and the file (the standard binary reports too)
    return !custom.input_file.empty() && jobs::detail::is_file(jobs::detail::expanded(custom.input_file)) &&
           jobs::detail::is_file(custom.binary());
}

std::optional<times::Expected> ShownJob::cpu_time() const {
    if (job != GRIDS || spec.is_stack()) return std::nullopt;
    auto q = jobs::earlier_runs_query(spec, spec.sim, spec.grid, double(jobs::plane_points(spec.slice_plane)));
    q.gpu = false;
    q.sliced = !spec.slice_plane.empty();
    q.run_mode = "";
    return runlog::time_estimate(records(), q);
}

std::string ShownJob::estimate(const std::vector<jobs::Step>& steps, const std::optional<DiskNeed>& disk) const {
    if (job == DATA) {
        if (data.sim.empty() || !jobs::root_ok(data.data_root) || steps.empty()) return "";
        const auto [raw, merged] = data.download_bytes();
        std::string free;
        if (const double b = disk_free_bytes(data.data_root); b > 0)
            free = "   ·   " + gb::disk(b) + " free";
        const auto np = jobs::dm_particles(data.sim);
        std::string size;
        if (np && *np && raw) size = "   ·   ≈ " + gb::disk(double(raw)) + " to download" + (merged ? ", " + gb::disk(double(merged)) + " merged" : "");
        else if (np && *np && merged) size = "   ·   ≈ " + gb::disk(double(merged)) + " merged";
        return std::to_string(steps.size()) + " step" + plural(int64_t(steps.size())) + size + free;
    }
    if ((job == GRIDS || job == PIPELINE) && spec.snapshots.empty() && !each_its_own()) return "";
    if (job == GRIDS && spec.is_stack()) return spec.stack_estimate();
    if (job == GRIDS) {
        const auto& c = to_compute();
        std::vector<std::string> parts;
        if (const std::string d = disk_text(disk); !d.empty()) parts.push_back(d);
        const double points = spec.slice_plane.empty() ? 0 : double(jobs::plane_points(spec.slice_plane));
        if (points > 0) parts.push_back("hi-res slice " + jobs::plane_shape(spec.slice_plane));
        const auto t = c.unsure.empty() && !spec.plan_only ? jobs::snapshots_time(spec, records(), spec.sim, spec.data_root, c.todo, spec.grid, points) : std::nullopt;
        if (t) parts.push_back(time_text(*t, int64_t(c.todo.size())));
        parts.push_back(to_compute_text(c));
        return joined(parts);
    }
    if (job == OWN) {
        std::vector<std::string> parts;
        if (const std::string d = disk_text(disk); !d.empty()) parts.push_back(d);
        const std::string input = jobs::detail::expanded(custom.input_file);
        auto q = runlog::query_of(custom.command(), custom.run_mode, custom.mode().gpu);
        q.sim = input;
        if (jobs::detail::is_file(input)) q.particles = jobs::particles_in(input);
        if (q.sliced) q.points = double(jobs::plane_points(custom.sample_points));
        if (const auto t = custom.grid > 0 ? runlog::time_estimate(records(), q) : std::nullopt) parts.push_back(times::about(*t, "≈ "));
        parts.push_back(custom.output_root() + ".*");
        return joined(parts);
    }
    if (job == PIPELINE) {
        std::vector<std::string> counts, slices;
        times::Expected all;
        size_t snapshots = 0;
        bool known = !pipe.plan_only;                          // (every simulation has a time)
        const bool several = pipe.sims.size() > 1;
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            const auto& c = to_compute(sim);
            std::map<int64_t, std::vector<int64_t>> sized;      // (each slice size's snapshots)
            for (const auto snap : c.todo) sized[plane_size(sim, snap)].push_back(snap);
            known = known && c.unsure.empty();
            for (const auto& [nu, snaps] : sized) {
                const auto t = known ? jobs::snapshots_time(pipe, records(), sim, pipe.data_root, snaps, pipe.grid, nu ? double(pipe.plane_points(nu)) : 0)
                                     : std::nullopt;
                known = t.has_value();
                if (!t) break;
                all.seconds += t->seconds, all.rough = all.rough || t->rough, snapshots += snaps.size();
            }
            counts.push_back((several ? sim + ": " : "") + to_compute_text(c));
        }
        if (pipe.planned()) {
            for (const auto& sim : pipe.sims) {
                const auto groups = pipe.adaptive_groups(sim);
                if (groups.empty()) continue;
                std::string s = several ? sim + ": " : "";
                for (size_t i = 0; i < groups.size(); i++) {
                    std::string ns;
                    for (size_t k = 0; k < groups[i].second.size(); k++) ns += (k ? " " : "") + n3(groups[i].second[k]);
                    s += (i ? ", " : "") + ns + " at " + std::to_string(groups[i].first) + "²";
                }
                slices.push_back(s);
            }
        } else if (pipe.slice) {
            const int64_t samples = pipe.nu * pipe.planes * pipe.supersample * pipe.supersample;
            const int64_t nv = samples > 0 ? pipe.plane_points() / samples : 0;            // (a window's follows its shape)
            slices.push_back("hi-res slice " + std::to_string(pipe.nu) + (nv == pipe.nu ? "²" : " × " + std::to_string(nv)) + " pixels");
        }
        std::vector<std::string> parts;                        // (in the order of a Grids job's)
        if (const std::string d = disk_text(disk); !d.empty()) parts.push_back(d);
        parts.insert(parts.end(), slices.begin(), slices.end());
        if (known && snapshots) parts.push_back(time_text(all, int64_t(snapshots)));
        parts.insert(parts.end(), counts.begin(), counts.end());
        return joined(parts);
    }
    return "";
}


const json::object* ShownJob::plan_of(const std::string& key) const {
    if (!plans) return nullptr;
    const auto it = plans->find(key);
    return it != plans->end() ? &it->second : nullptr;
}

std::string ShownJob::plan_key(const jobs::JobSpec& s, const std::string& sim, std::optional<int64_t> nu) const {
    const std::string program = jobs::places().repo + "/" + jobs::binary_name(s.estimator(), jobs::job_precision(s), s.dim());
    std::string key = s.memory_key() + "|" + s.mean_field_extra + "|" + s.tng_fields + "|" + sim + "|" + (nu ? std::to_string(*nu) : "") + "|" + jobs::detail::file_stamp(program);
    if (s.is_custom()) key += "|" + custom.output_dir + "|" + jobs::detail::file_stamp(jobs::detail::expanded(custom.input_file));
    return key;
}

// the plans the shown job needs: one snapshot of a simulation stands for its others (their headers say the same)
std::vector<ShownJob::Planned> ShownJob::to_plan() const {
    std::vector<Planned> out;
    if (job == GRIDS) {
        if (spec.sim.empty() || spec.is_stack() || spec.snapshots.empty() || !jobs::root_ok(spec.data_root)) return out;
        for (const int64_t n : to_do(to_compute())) {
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
            for (const int64_t n : to_do(to_compute(sim))) sizes.emplace(plane_size(sim, n), n);
            for (const auto& [size, n] : sizes)
                for (int64_t nu = size;; nu /= 2) {  // (a size that does not fit: the smaller ones too)
                    const std::string key = plan_key(pipe, sim, nu);
                    out.push_back({key, n, jobs::plan_steps(pipe, pipe.check_step(sim, {n}, nu))});
                    const json::object* plan = plan_of(key);
                    if (!plan || num_of(*plan, "predicted_gb") <= memory_room() || nu / 2 < jobs::kAdaptiveMinNu) break;      // (0: no slice)
                }
        }
    }
    return out;
}

// the pixels a side of a snapshot's new slice; 0: the job has none
int64_t ShownJob::plane_size(const std::string& sim, int64_t snap) const {
    if (!pipe.slice) return 0;
    if (pipe.planned())
        if (const auto nu = pipe.planned_nu(sim, snap); nu && *nu) return *nu;
    return pipe.nu;
}

// (a job of this window that is running has ended when the next one starts)
double ShownJob::memory_room() const { return jobs::memory_room_gb(job_spec(), running); }


ShownJob::MemoryFit ShownJob::memory_fit(const jobs::JobSpec& s, const json::object& plan, const std::string& sim, int64_t grid,
                                       const std::string& points) const {
    MemoryFit f;
    f.need = num_of(plan, "predicted_gb");
    f.room = memory_room();
    f.sure = !plan.contains("quick");
    const double alone = jobs::memory_room_gb(s, true);
    // (the peaks belong to the split of a computer with nothing else on it, or to the one that is set)
    if (f.room >= 0.9 * alone || jobs::job_partition(s) > 0)
        if (const auto peak = jobs::earlier_peak_gb(records(), s, sim, grid, points); peak && *peak >= f.need) f.need = *peak, f.sure = true;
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

jobs::Problems ShownJob::memory_lines() const {
    jobs::Problems out;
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
        const double need = num_of(r->as_object(), "predicted_gb"), made = num_of(r->as_object(), "budget_gb"), room = memory_room();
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
        const auto& count = to_compute();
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
            const auto& count = to_compute(sim);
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


// Export's job: the memory check's answers, else the plans
JobNeeds ShownJob::needs() const {
    JobNeeds needs;
    const std::string key = job == GRIDS && !spec.is_stack() ? spec.memory_key() : job == OWN ? custom.memory_key() : job == PIPELINE ? pipe.memory_key() : "";
    if (const json::value* v = key.empty() ? nullptr : mem_results.if_contains(key); v && v->is_object())
        for (const auto& kv : v->as_object())
            if (kv.value().is_object()) needs.memory_gb = std::max(needs.memory_gb, num_of(kv.value().as_object(), "predicted_gb"));
    if (!(needs.memory_gb > 0) && !key.empty())
        for (const auto& ask : to_plan())
            if (const json::object* plan = plan_of(ask.key)) needs.memory_gb = std::max(needs.memory_gb, num_of(*plan, "predicted_gb"));
    if (const auto t = cpu_time()) needs.seconds = t->seconds * double(std::max<size_t>(1, to_compute().todo.size()));
    return needs;
}

// ================================================================ disk
std::optional<ShownJob::DiskNeed> ShownJob::disk_need() const {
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
        const auto& count = to_compute();
        d.known = count.unsure.empty();
        add(spec, plan_key(spec, spec.sim, std::nullopt), int64_t(count.todo.size() - count.unsure.size()), spec.sim_path());
    } else if (job == OWN && !custom.input_file.empty())
        add(custom, plan_key(custom, "", std::nullopt), 1, std::filesystem::path(custom.output_root()).parent_path().generic_string());
    else if (job == PIPELINE && !pipe.plan_only && (!pipe.snapshots.empty() || pipe.own_snapshots))
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            std::map<int64_t, int64_t> sizes;
            const auto& count = to_compute(sim);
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

std::string ShownJob::disk_text(const std::optional<DiskNeed>& d) const {
    if (!d || !d->known) return "";
    return "≈ " + gb::disk(d->all) + " to write" + (d->free > 0 ? ", " + gb::disk(d->free) + " free" : std::string());
}

void ShownJob::disk_problem(const std::optional<DiskNeed>& d, jobs::Problems& problems) const {
    if (!d || !(d->free > 0) || d->all <= d->free) return;
    const bool none = d->first > d->free;            // (else the first ones fit)
    problems.emplace_back(none ? "error" : "warning",
                          "Not enough disk: ~" + gb::disk(none ? d->first : d->all) + " needed" +
                              (none && d->snapshots > 1 ? " per snapshot, " : ", ") + gb::disk(d->free) + " free");
}

// the tables ticked that this computer has too little memory for: the run leaves them out
void ShownJob::table_problems(jobs::Problems& problems) const {
    const std::string& ticked = job_spec().tables;
    std::set<std::string> said;
    for (const auto& ask : ticked.empty() ? std::vector<Planned>{} : to_plan())
        if (const json::object* plan = plan_of(ask.key))
            for (const auto& t : explore::needs::tables())
                if (const double memory = num_of(*plan, (std::string(t.name) + "_memory").c_str()); memory > 0 && explore::needs::has(ticked, t.name) && said.insert(t.name).second)
                    problems.emplace_back("warning", std::string(t.label) + ": skipped, needs " + gb::memory(memory) + " of memory");
}


}  // namespace lamina::app
