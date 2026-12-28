// How long work took, and what the same work will take. The times come from two places in one form: PS-DTFE's and
// DTFE's run logs (runlog.h) and '<cache>/run-times.jsonl', where lamina and the app add one line for each piece of
// work they time themselves. A line is written whole in one append, so two writers never mix theirs.
//
// An expected time is the median of the last three similar runs: the same kind of work, settings and fields, on this
// computer, of the size nearest to the one wanted, by the engine that made the newest of those. Runs without an engine
// count as an older engine and are used only while no similar run names one. A time from another size is scaled and
// rough.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lamina::times {

struct Timing {
    std::string kind;                  // "grids", "stack", "exact zoom", "tessellation", ...
    std::string like;                  // the settings a similar run shares
    std::string what;                  // the simulation: stands in for the particles where they are not known
    std::vector<std::string> fields;   // in any order; empty in what is looked for: any
    std::string engine;                // e.g. "flat Delaunay, shared faces, CPU"; empty: an older one
    std::string machine;               // e.g. "Apple M1 Max, 10 cores, 64 GB"
    double particles = 0, cells = 0;   // the size (0: not known, or plays no part)
    double seconds = 0, peak_gb = 0;
    double when = 0;                   // s since the epoch
};

struct Expected {
    double seconds = 0;
    bool rough = false;                // scaled from another size
    int runs = 0;                      // the runs it comes from
    double peak_gb = 0;                // the largest peak memory of those runs (0: not known)
};

// What a program's summary says of its run, from its output line by line
struct Summary {
    std::string engine;                // of the first run read: the later ones load the tessellations it built
    double peak_gb = 0;                // the largest of the runs read
    void read(const std::string& line);
};

const std::string& this_machine();                         // "<processor>, <n> cores, <n> GB"

void record(Timing t);                                     // adds a line for this computer, now; a failure is silent
std::vector<Timing> recorded();                            // the lines, oldest first
double own_peak_gb(bool children = false);                 // this process's peak memory, or the largest of those it ran

std::optional<Expected> expect(const std::vector<Timing>& runs, const Timing& wanted);
std::optional<Expected> expect(const Timing& wanted);      // from the recorded lines
// The largest peak memory of the last three similar runs of this very size; nullopt when it has not run.
std::optional<double> similar_peak_gb(const std::vector<Timing>& runs, const Timing& wanted);

// The steps after a snapshot's grid run that are timed together ("after grids"), as Timing::like; coarse, bricks: the copies that they
// make, "0", "1", "all", or "rest" (of the grids made after the run alone: the run has made those of its own); tng: TNG_FIELDS;
// tables: EXPLORE_TABLES without the void fates
std::string steps_after(bool mean_field, const std::string& mean_field_extra, const std::string& coarse, const std::string& bricks, bool voids,
                        const std::string& tng, const std::string& tables);

// A search for the voids or the critical points of a grid of n cells a side smoothed over sigma_cells: the size, and as
// 'like' the smoothing where it is short (the many small extrema take the time then), after 'how'
Timing smoothed_search(const std::string& kind, int64_t n, double sigma_cells, const std::string& how = "");

// A simulation 'how' ("tree, standard accuracy") of n particles on a mesh of that many cells a side, to redshift z
Timing simulation(const std::string& how, double particles, double mesh, double z);

// The way 'lamina stack' makes a stack, as Timing::like
std::string stack_route(bool exact, bool one_sweep, bool gpu, const std::string& run_mode);

std::string duration(double seconds);                      // "40 s", "12 min", "1.5 h", "3 days"
std::string about(const Expected& e, const char* sign = "about ");   // "about 12 min"; rough: "~12 min, rough"

}  // namespace lamina::times
