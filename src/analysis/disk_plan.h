// The disk one pipeline step fills, counted before it starts: the binary's own files, as it lists them itself
// ('--list-outputs', src/output_plan.h), then what the after-steps make of them: the mean-field grids and their stage
// folder ('lamina meanfield', fieldset.h mean_field_work) and the coarse copies ('lamina coarse'). lamina run's
// preflight checks each file system against it ('lamina diskplan --check' does it for any caller). Not
// counted: the void catalogue (small), the tessellation kept for Explore and the fast-read copies ('lamina bricks')
// (each checked by its own step, which leaves 100 GB of its disk free), a partition
// checkpoint (skipped without room) and '--scratch-dir' files (freed as the run ends).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "fieldset.h"

namespace lamina {

struct PlannedFile {
    std::string path;     // where it lands
    int64_t bytes = 0;
    bool sure = true;     // false: it may be left out, or its size is an upper bound (why)
    std::string step;     // "run", "meanfield", "meanfield-stage" (removed as the step ends) or "coarse"
    std::string why;
};

// The steps after a good run (the drivers' knobs).
struct AfterSteps {
    bool meanfield_defaults = false;          // MEAN_FIELD_GRIDS: the default four of a PS-DTFE run
    std::string meanfield_extra;              // MEAN_FIELD_EXTRA
    std::string stage_dir;                    // meanfield's --stage-dir; '' = the temporary folder
    bool coarse = false;                      // COARSE_GRIDS, for a grid of 512^3 and up (the drivers' rule)
    std::vector<int> coarse_levels = kCoarseLevels;
};

struct DiskPlan {
    std::vector<PlannedFile> files;   // the run's, the mean-field step's, its stage, the coarse copies
    std::string error;                // the binary gave no plan (a stand-in or older binary, a refused option): why
    struct Need {
        std::string dir;              // an existing folder on the file system (the output folder's first)
        int64_t bytes = 0;            // all that lands there
        int64_t run = 0, meanfield = 0, stage = 0, coarse = 0;
    };
    std::vector<Need> needs() const;  // per file system
};

// 'run_cmd': the binary's command line as the driver runs it, '<binary> <input> <output root> <options...>' (without
// '--list-outputs'). The binary answers within 'timeout' seconds or the plan has an error.
DiskPlan disk_plan(const std::vector<std::string>& run_cmd, const AfterSteps& after, double timeout = 30.0);

// "" when every file system has room; else one '  Error: ...' line per file system short of it (the drivers' text,
// 'this run's grids need about', with the steps' shares).
std::string disk_plan_problem(const DiskPlan& plan);

}  // namespace lamina
