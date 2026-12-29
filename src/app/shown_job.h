// The job of the tab shown, as it stood when it was asked about: the steps it would run and what is in their way, and the
// memory, disk space and time it will take. All of this looks at the disk and at the programs running, so it is worked out
// in a thread (JobTabs::refresh, looks.h): a ShownJob holds copies, and touches no widget.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/jobs/jobqueue.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/runs/runlog.h"

namespace lamina::app {

namespace json = boost::json;

// the pages (OWN: the Grids tab on a snapshot file of one's own, the same tab on the bar as GRIDS)
enum Tab { DATA = 0, GRIDS, OWN, PLOTS, EXPLORE };
// what JobTabs::shown_job gives for GRIDS when its job is a Pipeline job (not a page)
inline constexpr int PIPELINE = 100;

// What a job needs, from the memory checks or plans and earlier runs (0: no estimate)
struct JobNeeds {
    double memory_gb = 0, seconds = 0;
};

using RunRecords = std::shared_ptr<const std::vector<runlog::RunRecord>>;

class ShownJob {
public:
    int job = GRIDS;                               // a page, or PIPELINE
    std::string root;                              // the data folder
    jobs::RunSpec spec;
    jobs::PipelineSpec pipe;
    jobs::PlotSpec plots;
    jobs::DataSpec data;
    jobs::CustomSpec custom;
    json::object mem_results;                      // JobTabs::mem_results
    using Plans = std::map<std::string, json::object>;
    std::shared_ptr<const Plans> plans;            // the plans made so far, per plan_key
    RunRecords runs;                               // the run logs (null: not read yet, no estimates from them)
    bool running = false, panel = true;            // a job of this window runs; there is a run panel at all
    std::optional<std::string> own_before;         // the file that the own-file page's rows are of, while the disk is asked
                                                   // about the one just chosen (custom.input_file)

    // the job as its settings are kept: for the run panel, the queue and Export ('' and nothing on Explore)
    std::string kind() const;
    json::object settings() const;
    std::optional<jobqueue::Built> built() const;
    std::string script_kind() const;               // Export's: a slice stack is one of its own
    std::string script_name() const;
    // what the file just chosen sets, which the page does not say yet; false: it cannot be read now
    bool take_own_file();
    std::pair<std::vector<jobs::Step>, jobs::Problems> steps() const;      // its commands and checks
    struct Planned {                                   // one plan to make: the steps to run, and the snapshot they plan
        std::string key;
        int64_t snap = 0;
        std::vector<jobs::Step> steps;
    };
    // everything the window says of the job
    struct Checked {
        std::vector<jobs::Step> steps;
        jobs::Problems problems, memory;               // the checks, and the memory's lines below them
        bool clear = false, clear_queue = false;       // nothing stops a dry run now, or in the queue
        std::string estimate;
        bool checkable = false;
        std::vector<Planned> to_plan;
        double room = 0;                               // memory_room of the job
        json::object grids_plan, own_plan;             // the plans that the two run pages' sizes come from (empty: none)
        jobs::FileTells tells;                         // of the file of one's own
        double box_mpc = 0;
    };
    Checked check() const;
    std::vector<Planned> to_plan() const;
    double memory_room() const;
    JobNeeds needs() const;                            // Export's: the memory check's answers, else the plans
    // earlier CPU runs of a Grids job's settings, (median seconds per snapshot, runs); nothing for another job
    std::optional<times::Expected> cpu_time() const;
    bool each_its_own() const { return pipe.own_snapshots && job == PIPELINE; }      // its simulations run what each one lacks
    bool custom_checkable() const;
    bool checkable() const;                            // Check memory can look at it
    const jobs::JobSpec& job_spec() const { return job == OWN ? static_cast<const jobs::JobSpec&>(custom) : job == PIPELINE ? static_cast<const jobs::JobSpec&>(pipe) : spec; }

private:
    struct MemoryFit {
        double need = 0, room = 0;                     // GB
        bool fits = false, alone = false;              // alone: with the other programs ended
        bool sure = true;                              // from the memory check or an earlier run, not the quick plan
        double scratch = 0, scratch_free = 0;          // bytes for a scratch folder that is short of them, and its room
    };
    struct DiskNeed {
        double first = 0, all = 0, free = 0;           // bytes: one snapshot's run, all of them, the disk's room
        int64_t snapshots = 0;                         // ... of how many
        bool known = true;                             // false: 'all' may miss snapshots the pipeline has not judged
    };
    const std::vector<runlog::RunRecord>& records() const;
    const jobs::ToCompute& to_compute(const std::string& sim = "") const;      // of 'spec', or of 'pipe' for a simulation: once
    std::string plan_key(const jobs::JobSpec& s, const std::string& sim, std::optional<int64_t> nu) const;
    const json::object* plan_of(const std::string& key) const;
    int64_t plane_size(const std::string& sim, int64_t snap) const;
    MemoryFit memory_fit(const jobs::JobSpec& s, const json::object& plan, const std::string& sim, int64_t grid, const std::string& points) const;
    jobs::Problems memory_lines() const;
    std::optional<DiskNeed> disk_need() const;
    std::string disk_text(const std::optional<DiskNeed>& d) const;
    void disk_problem(const std::optional<DiskNeed>& d, jobs::Problems& problems) const;
    void table_problems(jobs::Problems& problems) const;
    std::string estimate(const std::vector<jobs::Step>& steps, const std::optional<DiskNeed>& disk) const;
    mutable std::map<std::string, jobs::ToCompute> to_compute_;
};

}  // namespace lamina::app
