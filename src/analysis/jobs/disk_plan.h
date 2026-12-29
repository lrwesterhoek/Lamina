// The disk one pipeline step fills, counted before it starts: the binary's own files, as it lists them itself
// ('--list-outputs', src/output_plan.h), then what the after-steps make of them: the mean-field grids and their stage
// folder ('lamina meanfield', fieldset.h mean_field_work), TNG's own fields ('lamina tng-fields', tng_columns.h) and the
// coarse copies ('lamina coarse'). lamina run's preflight checks each file system against it ('lamina diskplan --check'
// does it for any caller). The fast-read copies ('lamina bricks'), the tessellation kept for Explore and the tables of its
// presets are listed where asked for, and are no part of the need: their steps leave them out where they would leave less
// than kKeepFreeBytes (util.h) free. Not counted: the void catalogue (small), a partition checkpoint (skipped without room) and
// '--scratch-dir' files (freed as the run ends).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../grids/fieldset.h"

namespace lamina {

struct PlannedFile {
    std::string path;     // where it lands
    int64_t bytes = 0;
    bool sure = true;     // false: it may be left out, or its size is an upper bound (why)
    std::string step;     // "run", "meanfield", "meanfield-extra" (TNG's own fields too), "meanfield-stage" (removed as the
                          // step ends), "coarse", "bricks", "bricks-extra" (BRICK_GRIDS=all), "tessellation" or a table's
                          // name (preset_tables.h; the fates': one file for each snapshot, once all are done)
    std::string why;
    double memory = 0;    // of a table: the bytes it takes where this computer has fewer: it is left out
};

// The steps after a good run (the drivers' knobs).
struct AfterSteps {
    std::vector<std::string> meanfield;       // MEAN_FIELD_GRIDS: those of the default four that a PS-DTFE run's FIELDS name
    std::string meanfield_extra;              // MEAN_FIELD_EXTRA
    std::vector<std::string> tng_fields;      // TNG_FIELDS: counted are those whose columns are there
    std::string stage_dir;                    // meanfield's --stage-dir; '' = the temporary folder
    bool coarse = false;                      // COARSE_GRIDS, for a grid of 512^3 and up (the drivers' rule)
    std::vector<int> coarse_levels = kCoarseLevels;
    bool bricks = false;                      // BRICK_GRIDS: the fast-read copies of the density and velocity
    bool bricks_all = false;                  // ... and of the other grids
    bool tessellation = false;                // KEEP_TESSELLATION (the snapshot is the command's input)
    std::string tessellation_dir;             // TESSELLATION_FOLDER; '' = beside the data
    std::vector<std::string> tables;          // EXPLORE_TABLES
};

struct DiskPlan {
    std::vector<PlannedFile> files;   // the run's, then each step's
    std::string error;                // the binary gave no plan (a stand-in or older binary, a refused option): why
    std::string gradient;             // where the run takes its velocity gradient from: "face", "per-tet" or "none" (no such field)
    struct Need {
        std::string dir;              // an existing folder on the file system (the output folder's first)
        int64_t bytes = 0;            // all that lands there
        int64_t run = 0, meanfield = 0, stage = 0, coarse = 0;
    };
    std::vector<Need> needs() const;  // per file system, without the copies, the tessellation and the tables
};

// 'run_cmd': the binary's command line as the driver runs it, '<binary> <input> <output root> <options...>' (without
// '--list-outputs'). The binary answers within 'timeout' seconds or the plan has an error.
DiskPlan disk_plan(const std::vector<std::string>& run_cmd, const AfterSteps& after, double timeout = 30.0);

// "" when every file system has room; else one '  Error: ...' line per file system short of it (the drivers' text).
std::string disk_plan_problem(const DiskPlan& plan);

}  // namespace lamina
