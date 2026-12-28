// What the presets of Explore and the 3D view read besides the density. The tables and class grids that a run makes ahead
// (EXPLORE_TABLES, the Grids tab's "Voids and folds") or 'lamina explore tables' afterwards: where each lies, whether it is
// there, and why it cannot be made. And for a preset that is grey: what its output lacks, and which job makes it.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "explore_data.h"
#include "explore_zoom.h"

namespace lamina::explore::needs {

using Output = std::shared_ptr<const OutputSet>;

// The tables, in the order they are made; the fates once for all the snapshots of a run
struct Table {
    const char* name;                    // EXPLORE_TABLES's word, and a preset's 'needs'
    const char* label;
    const char* about;                   // one line, for the tick
};
const std::vector<Table>& tables();
inline constexpr const char* kFates = "fates";
// Those that a list names, with spaces or commas between them ("all": every one), in the table's order; throws on an unknown one
std::vector<std::string> tables_of(const std::string& words);
// ... whether a list names one of them, and the list without it (neither throws)
bool has(const std::string& words, const std::string& name);
std::string without(const std::string& words, const std::string& name);
std::string label_of(const std::string& need);

// The outputs whose voids are followed when 'o' is shown: 'o', then the run's other outputs (its prefix, one a snapshot) by
// redshift, the latest first. The table's name holds the list, so the app and the runs make it by this one rule.
std::vector<Output> run_of(const Output& o, const std::vector<Output>& all);

struct Places {
    std::string ics;                     // the initial conditions chosen, '' the output's own
    std::vector<std::string> roots;      // ic_search_roots
    TessFolders tessellations;           // where they are looked for
};
// The snapshot behind an output and its initial conditions, as the caustic skeleton finds them (its 'ics' '': the snapshot holds
// the first positions itself); 'why' what is not there
struct Start {
    std::string snapshot, ics, why;
};
Start start_of(const OutputSet& o, const Places& at);
// One table of one output, as the presets ask for it by default
struct State {
    std::string why;                     // why it cannot be made; '' it can
    std::vector<std::string> files;      // where it is read from
    std::vector<std::string> todo;       // those that are not there, or older than what they are made from
    double bytes = 0;                    // about what those will take on the disk
};
State state_of(const std::string& table, const Output& o, const std::vector<Output>& all, const Places& at);

// The sizes on disk, about: of a snapshot's tables on a grid of n cells a side, 'bytes' a value of the density's. What stays
// free beside one: as beside the other optional files (kKeepFreeBytes), for a small one twenty times its size
double keep_free(double bytes);
double class_bytes(int64_t n, int bytes);
double cells_bytes(int64_t n);                                     // a void table's cells, a label and a contrast each (tables::kCells)
inline constexpr double kRowsBytes = 5e6;                          // ... and its rows: 1 to 4 MB seen
inline constexpr double kSkeletonBytes = 100e6;                    // the most seen: 0.5 to 98 MB
// The memory (bytes) that one takes: n cells a side of a box of 'box' Mpc, 'particles' in each snapshot, the fates over
// 'outputs' of them; 0 for NEXUS+, which averages the grid until it fits
double memory_bytes(const std::string& table, int64_t n, double box, double particles, size_t outputs = 1);

// What an output lacks of 'keys': a field ("density", "velocity", "streams", "caustics"…), a table, "tessellation"; "voids"
// (the catalogue) is never lacking: Explore makes it when it is asked for
struct Missing {
    std::string key, label;
    std::string why;                     // why Lamina cannot make it; '' it can
    std::string job;                     // the job that makes it: "tables", "meanfield" or "grids" (the run again, with it)
    std::string word;                    // ... and what that job calls it: a table, a --extra option, a word of FIELDS or "caustics"
    double bytes = 0;                    // about, on the disk (0: not known)
    double seconds = 0;                  // "grids": how long the run took (0: not known)
};
std::vector<Missing> missing(const Output& o, const std::vector<std::string>& keys, const std::vector<Output>& all,
                             const Places& at);

}  // namespace lamina::explore::needs
