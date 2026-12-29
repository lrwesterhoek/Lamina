// What the lists of the job tabs show of the disk, each read in one go: in a thread, and kept until the disk says
// something else (DiskAnswers, looks.h)
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/jobs/jobs.h"

namespace lamina::app::lists {

// the data folder
struct Sims {
    std::vector<std::string> names, begun;         // its simulations, and those of TNG that have a folder there but no snapshot
    bool operator==(const Sims&) const = default;
};
Sims sims(const std::string& root);

// a simulation's folder, there or not, and the merged snapshots in it
struct Snaps {
    std::string path;
    bool there = false;
    std::vector<jobs::SnapInfo> snaps;
    bool operator==(const Snaps&) const = default;
};
Snaps snaps(const std::string& sim, const std::string& root);
// what each of them has of an output ('of', of its folder)
using Marks = std::map<int64_t, jobs::OnDisk>;
Marks marks(const std::string& sim, const std::string& root, const std::function<jobs::OnDisk(const std::string&)>& of);

// the files of hi-res slices, each with its text in a menu
using Slices = std::vector<std::pair<std::string, std::string>>;
Slices slices(const std::string& sim, const std::string& root);

// what of its data the simulation has, per snapshot of TNG's ladder and of the disk
struct Data {
    struct Row {
        int64_t n = 0;
        jobs::SnapshotState state;
        bool fields = false;                       // all of TNG's own fields that it can have
        std::optional<double> z;                   // of a merged snapshot that the ladder does not have
        bool operator==(const Row&) const = default;
    };
    bool root = false, there = false;
    std::string path;
    std::vector<Row> rows;
    jobs::SimState whole;
    bool operator==(const Data&) const = default;
};
Data data(const std::string& sim, const std::string& root);

// ---- the Plots tab
struct PlotSlice {
    std::string sidecar, text;
    int planes = 0;
    bool operator==(const PlotSlice&) const = default;
};
struct PlotChoices {
    std::vector<PlotSlice> slices;
    std::vector<jobs::SnapInfo> snaps;
    std::vector<std::string> prefixes;
    bool operator==(const PlotChoices&) const = default;
};
PlotChoices plot_choices(const std::string& sim, const std::string& root);
// the folders of runs made here (box_sets: of sets of boxes), at most two levels below the data folder
std::vector<std::string> run_folders(const std::string& root, bool box_sets);
// the cells of the grids the ticked snapshots have, and the 512th part of the box, in Mpc (0: not known); also the fields
// those grids hold
struct Cells {
    double cell = 0, cell_512 = 0;
    std::set<std::string> fields;
    bool operator==(const Cells&) const = default;
};
Cells cells(const jobs::PlotSpec& plots);

// ---- a file of one's own
using OwnTng = std::optional<std::pair<std::string, int64_t>>;
// the simulation and snapshot it is, where it lies in the data folder's layout (<simulation>/snapdir_NNN/...)
OwnTng tng_of(const std::string& file, const std::string& root);

// what its page has from the file itself; before: the file that the page's rows are of ('' none)
struct OwnFile {
    jobs::FileTells tells;
    std::optional<int64_t> type;                   // by the file, else by its name
    std::optional<int> dim;
    std::vector<std::string> places;               // the folders for one's own files, where Explore looks
    std::string mine, run, run_before;             // ... the usual one; the snapshots' own runs
    // the output folder follows the file while nobody chose one: the snapshot's own run, else the folder for one's own files
    std::string folder(const std::string& typed) const;
    void into(jobs::CustomSpec& c) const;
};
OwnFile own_file(const std::string& file, const std::string& before, const std::string& root);

}  // namespace lamina::app::lists
