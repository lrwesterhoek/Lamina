#include "run_plan.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>

#include "../env_knobs.h"
#include "../field_table.h"
#include "../memory_budget.h"
#include "bricks.h"
#include "fieldset.h"
#include "h5util.h"
#include "jobs_detail.h"
#include "preset_needs.h"
#include "tng_columns.h"
#include "util.h"

namespace lamina::jobs {

namespace {
int64_t file_bytes(const std::string& path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(path, ec);
    return ec ? 0 : int64_t(n);
}
double value(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v && v->is_number() ? v->to_number<double>() : 0.0;
}
}  // namespace

// tng_fields_in, asked again once the merged file or one of the folders has changed
std::vector<std::string> tng_columns_beside(const std::string& snapdir) {
    static std::mutex m;
    static std::map<std::string, std::pair<std::string, std::vector<std::string>>> kept;
    const std::string merged = first_combined_in(snapdir);
    std::vector<std::string> files;
    if (!merged.empty()) files.push_back(merged);
    std::string stamp;
    for (const std::string& p : tng_column_places(snapdir, files)) stamp += detail::file_stamp(p) + "|";
    const std::lock_guard<std::mutex> lock(m);
    auto& [of, fields] = kept[snapdir];
    if (of == stamp) return fields;
    if (RememberedOnly::leaves("columns beside|" + snapdir, [snapdir] { (void)tng_columns_beside(snapdir); })) return {};
    of = stamp, fields = tng_fields_in(snapdir, files);
    return fields;
}

std::vector<Step> plan_steps(const JobSpec& s, Step check) {
    if (!s.is_custom()) {
        check.env.set("AUTO_TUNE_REPORT", "plan");
        return {check};
    }
    // an own file's command is the program's: its files are listed by a second call
    std::vector<std::string> run;
    for (const auto& a : check.argv)
        if (a != "--auto-tune-report") run.push_back(a);
    Step files{"", {places().repo + "/lamina", "diskplan"}, check.env, "", ""};
    if (const auto& own = static_cast<const CustomSpec&>(s); !own.after_driver().empty()) {
        // (every step planned, switched on or not: write_need)
        const auto derived = own.after_fields();
        std::string names;
        for (const auto& f : derived) names += (names.empty() ? "" : " ") + f;
        if (!names.empty()) files.argv.insert(files.argv.end(), {"--meanfield", names});
        if (own.whole_box() && !own.mean_field_extra.empty()) files.argv.insert(files.argv.end(), {"--extra", own.mean_field_extra});
        if (own.grid >= 512 && (own.window.empty() || own.estimator() != "ps"))
            files.argv.insert(files.argv.end(), {"--coarse", own.estimator() == "ps" ? "1" : "0", "--bricks", "1"});
        files.argv.insert(files.argv.end(), {"--tessellation", "1"});
        if (own.whole_box()) files.argv.insert(files.argv.end(), {"--tables", explore::needs::without("all", explore::needs::kFates)});
        if (!own.tess_folder.empty()) files.argv.insert(files.argv.end(), {"--tessellation-dir", detail::expanded(own.tess_folder)});
    }
    files.argv.push_back("--");
    files.argv.insert(files.argv.end(), run.begin(), run.end());
    check.argv.push_back("--auto-tune-plan");
    return {check, files};
}

std::vector<Step> plan_box_steps(RunSpec like, int64_t n, double box_mpc, const std::string& folder) {
    like.data_root = folder, like.sim = "box", like.snapshots = {kBoxSnap};
    const std::string snap = "snapdir_" + detail::snap3(kBoxSnap);
    std::filesystem::create_directories(std::filesystem::path(like.sim_path()) / snap);
    const uint64_t count = uint64_t(n) * uint64_t(n) * uint64_t(n);
    const std::vector<uint32_t> low = {0, uint32_t(count), 0, 0, 0, 0}, high = {0, uint32_t(count >> 32), 0, 0, 0, 0};
    for (const std::string& name : {snap + "/combined_" + detail::snap3(kBoxSnap) + ".hdf5", std::string("combined_ics.hdf5")}) {
        const h5::Id f = h5::create_file(like.sim_path() + "/" + name), head = h5::create_group(f, "Header");
        h5::set_attr_u32(head, "NumPart_ThisFile", low, {6});
        h5::set_attr_u32(head, "NumPart_Total", low, {6});
        h5::set_attr_u32(head, "NumPart_Total_HighWord", high, {6});
        h5::set_attr_f64(head, "MassTable", {0, 1, 0, 0, 0, 0}, {6});
        h5::set_attr_i64(head, "NumFilesPerSnapshot", 1);
        for (const auto& [key, v] : std::initializer_list<std::pair<const char*, double>>{{"BoxSize", box_mpc * 1000}, {"Time", 1}, {"Redshift", 0},
                                                                                         {"Omega0", 0.3}, {"OmegaLambda", 0.7}, {"HubbleParam", 0.7}})
            h5::set_attr_f64(head, key, v);
    }
    return plan_steps(like, like.check_step());
}

json::object plan_answer(const std::string& output, int64_t snap) {
    json::object out;
    for (auto& [n, r] : parse_reports(output))
        if (n == snap) out = r;
    std::istringstream in(strip_ansi(output));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("DISK-PLAN\t", 0) != 0) continue;
        std::istringstream f(line.substr(10));
        std::string bytes, step;
        if (!std::getline(f, bytes, '\t') || !std::getline(f, step, '\t')) continue;
        std::replace(step.begin(), step.end(), '-', '_');
        out[step + "_b"] = value(out, (step + "_b").c_str()) + std::strtod(bytes.c_str(), nullptr);
        if (const size_t at = line.rfind("\tneeds "); at != std::string::npos) {                 // (a table: too large for the memory)
            std::string gigabytes = line.substr(at + 7);
            std::erase(gigabytes, ',');
            out[step + "_memory"] = std::strtod(gigabytes.c_str(), nullptr) * gb::kMemory;
        }
    }
    return out;
}

double memory_room_gb(const JobSpec& s, bool alone) {
    double budget = job_memory_budget(s);
    if (!(budget > 0)) budget = ::Env::real("LAMINA_MEM_BUDGET_GB", 0.0);
    const double installed = physical_memory_bytes() / gb::kMemory;
    // (a simulated computer has no other programs: auto_tune.h)
    const double free = alone || ::Env::real("LAMINA_RAM_GB", 0.0) > 0 ? -1.0 : memory_now::available() / gb::kMemory;
    if (!(budget > 0)) return memory_budget::automatic(installed * gb::kMemory, free > 0 ? free * gb::kMemory : -1.0) / gb::kMemory;
    const double left = free - memory_budget::kHeadroom / gb::kMemory;
    return free > 0 && left < budget - 0.5 ? std::max(left, std::min(budget, 1.0)) : budget;
}

std::optional<double> earlier_peak_gb(const std::vector<runlog::RunRecord>& runs, const JobSpec& s, const std::string& sim,
                                      int64_t grid, const std::string& points) {
    const double count = points.empty() ? 0 : double(plane_points(points));
    runlog::EstimateQuery q;
    if (s.is_custom()) {
        const auto& own = static_cast<const CustomSpec&>(s);
        q = runlog::query_of(own.command(), s.run_mode, s.mode().gpu);
        q.sim = detail::expanded(own.input_file);
        q.points = count;
    } else {
        q = earlier_runs_query(s, sim, grid, count);
    }
    q.sliced = !points.empty();
    std::vector<runlog::RunRecord> same;
    for (const auto& r : runs)
        // (the resident memory of a run with its grids on a scratch folder holds their file pages)
        if (r.partition() == job_partition(s) && (points.empty() || r.command.find(points) != std::string::npos) &&
            (r.footprint_gb || !r.has("--scratch-dir")))
            same.push_back(r);
    return runlog::peak_estimate_gb(same, q);
}

WriteNeed write_need(const JobSpec& s, const json::object& plan) {
    WriteNeed w;
    w.sure = value(plan, "run_b");
    if (s.is_custom() && static_cast<const CustomSpec&>(s).after_driver().empty()) return w;
    const bool ps = s.estimator() == "ps";
    w.sure += value(plan, "meanfield_extra_b") + (ps ? value(plan, "coarse_b") : 0) +
              (ps && s.mean_field_grids ? value(plan, "meanfield_b") : 0);
    const std::string root = s.kind() == "pipeline" ? static_cast<const PipelineSpec&>(s).data_root
                             : s.is_custom() ? static_cast<const CustomSpec&>(s).output_root() : static_cast<const RunSpec&>(s).data_root;
    const bool here = s.tess_folder.empty() || same_disk(detail::expanded(s.tess_folder), detail::expanded(root));
    w.extra = (s.brick_grids ? value(plan, "bricks_b") : 0) + (s.keep_tess && here ? value(plan, "tessellation_b") : 0);
    // (the class grids lie beside the others, the tables in lamina's cache folder)
    const bool cache = same_disk(cache_root(), detail::expanded(root));
    for (const auto& t : explore::needs::tables()) {
        const bool beside = ends_with(t.name, "_class");
        if (explore::needs::has(s.tables, t.name) && (beside || cache))
            (std::string(t.name) == explore::needs::kFates ? w.fates : w.tables) += value(plan, (std::string(t.name) + "_b").c_str());
    }
    return w;
}

double bytes_to_write(const WriteNeed& w, int64_t n, double free) {
    double total = 0;
    const auto tables = [&](double bytes) {
        if (free - total - bytes >= explore::needs::keep_free(bytes)) total += bytes;
    };
    for (int64_t k = 0; k < n; k++) {
        total += w.sure;
        if (free - total - w.extra >= kKeepFreeBytes) total += w.extra;
        tables(w.tables);
    }
    for (int64_t k = 0; k < n; k++) tables(w.fates);
    return total;
}

NewFiles copies_to_make(const runlog::RunRecord& r, bool coarse, bool bricks) {
    NewFiles out;
    const int64_t n = r.grid().value_or(0);
    if (n <= 0) return out;
    const std::string root = runlog::output_root(r);
    const double cells = double(n) * double(n) * double(n);
    for (const auto& sfx : bricks ? brick_default_suffixes() : std::vector<std::string>())
        if (const auto cell = int64_t(double(file_bytes(root + "." + sfx)) / cells); cell > 0 && !bricked_grid(root, sfx)) {
            out.files++;
            out.bytes += double(bricks_bytes(n, cell));
        }
    for (const int level : kCoarseLevels) {
        if (!coarse || level >= n || n % level) continue;
        const auto have = coarse_files(root, level);
        const double share = std::pow(double(level) / double(n), 3);
        for (const auto& sfx : coarse_grid_suffixes())
            if (const int64_t size = file_bytes(root + "." + sfx); size > 0 && !have.count(sfx)) {
                out.files++;
                out.bytes += share * double(size);
            }
    }
    return out;
}

NewFiles mean_field_to_make(const runlog::RunRecord& r, bool defaults, const std::string& extra) {
    NewFiles out;
    const std::string root = runlog::output_root(r);
    std::string velocity = root + ".a_vel";
    if (file_bytes(velocity) <= 0) velocity = root + ".vel";
    const double cube = double(file_bytes(velocity)) / 3;
    if (!(cube > 0)) return out;
    std::vector<std::string> run_wrote;
    if (r.face_gradient())
        for (const auto& [name, n] : mean_field_defaults())
            if (const FieldInfo* f = field_info(name); f && file_bytes(root + ".a_" + f->suffix) > 0) run_wrote.push_back(name);
    const auto w = mean_field_work(defaults ? mean_field_wanted() : std::vector<std::string>{}, run_wrote, extra_fields_of(extra), mean_field_files(velocity, 0));
    out.files = int(w.names().size());
    out.bytes = cube * w.comps;
    return out;
}

std::vector<std::pair<std::string, NewFiles>> tng_fields_to_make(const runlog::RunRecord& r) {
    std::vector<std::pair<std::string, NewFiles>> out;
    if (!runlog::copies_candidate(r) || !r.has("--periodic") || r.has("--grid-window")) return out;
    const std::string root = runlog::output_root(r);
    double cube = double(file_bytes(root + ".a_den"));
    if (!(cube > 0)) cube = double(file_bytes(root + ".den"));
    if (!(cube > 0)) return out;
    for (const std::string& f : tng_columns_beside(std::filesystem::path(root).parent_path().generic_string()))
        if (file_bytes(root + ".a_" + fieldtable::find(f.c_str(), fieldtable::kAux)->suffix) <= 0) out.push_back({f, {1, cube}});
    return out;
}

}  // namespace lamina::jobs
