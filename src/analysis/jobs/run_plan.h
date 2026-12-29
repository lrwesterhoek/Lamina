// What a run will take, before it starts: its program's own plan from the file's header alone (the memory check's step
// with AUTO_TUNE_REPORT=plan: tool_run.cc), the bytes its files will fill (disk_plan.h) and the most that earlier runs of
// the same settings took. The app asks after every change (src/app/job_tabs_plan.cc).
#pragma once
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "jobs.h"

namespace lamina::jobs {

// The steps to run for the answer, given the memory check's own step; plan_answer reads what they print: the report's
// values and '<step>_b' for the bytes of each step's files (disk_plan.h). Empty: none.
std::vector<Step> plan_steps(const JobSpec& s, Step check);
json::object plan_answer(const std::string& output, int64_t snap);
// The same for a box that is still to be had: a Grids job with the settings 'like' on n^3 particles, whose files hold
// their headers alone, written into 'folder' (kBoxSnap is the snapshot to read the answer of).
inline constexpr int64_t kBoxSnap = 0;
std::vector<Step> plan_box_steps(RunSpec like, int64_t n, double box_mpc, const std::string& folder);

// The memory a run may take now, in GB: the job's budget, else the programs' own rule (memory_budget.h), and never more
// than the other programs leave (not counted with 'alone': once they have ended).
double memory_room_gb(const JobSpec& s, bool alone);
// The largest peak (GB) of the last finished runs with the job's settings, its split and its sample points file ('': none).
std::optional<double> earlier_peak_gb(const std::vector<runlog::RunRecord>& runs, const JobSpec& s, const std::string& sim,
                                      int64_t grid, const std::string& points);

// The bytes one snapshot's run writes: 'sure' what the run refuses to start without (its own files, the mean-field grids
// and the coarse copies), 'extra' the fast-read copies and the tessellation that are ticked, which are left out where they
// would leave less than kKeepFreeBytes (util.h) free; 'tables' those of Explore's presets, 'fates' its table of the void
// fates, once all are done (left out by preset_needs.h's keep_free).
struct WriteNeed {
    double sure = 0, extra = 0, tables = 0, fates = 0;
};
WriteNeed write_need(const JobSpec& s, const json::object& plan);
// what 'n' snapshots fill of a disk with 'free' bytes
double bytes_to_write(const WriteNeed& w, int64_t n, double free);

// The files the Runs tab's jobs would add to a finished run, those that are there already left out: the coarse and
// fast-read copies, the mean-field grids ('extra': 'lamina meanfield --extra' options), and of TNG's own fields (by name)
// those whose columns are beside the snapshot.
struct NewFiles {
    int files = 0;
    double bytes = 0;
};
NewFiles copies_to_make(const runlog::RunRecord& r, bool coarse = true, bool bricks = true);
NewFiles mean_field_to_make(const runlog::RunRecord& r, bool defaults, const std::string& extra);
std::vector<std::pair<std::string, NewFiles>> tng_fields_to_make(const runlog::RunRecord& r);

}  // namespace lamina::jobs
