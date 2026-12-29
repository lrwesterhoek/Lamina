// Where a run's grids are written and how a run is recognised, the same for every kind of simulation:
//   <data root>/<box>/<run>/snapdir_NNN/<prefix>.*     e.g. TNG300/TNG300-3-Dark, TNG300/TNG300-DMO-624, Gpc/Gpc-910
// NNN is TNG's snapshot number at that redshift (z = 0: 099), so up to today the same number is the same moment in every
// run; outputs past today are 100, 101, ...; a run with outputs that match no TNG snapshot, or more than one per TNG
// snapshot, keeps its own numbers. The settings sidecar '<prefix>.gui.json' beside the grids names the particles they came from.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

namespace lamina::runs {

namespace json = boost::json;

// the kinds of simulation, in the order the menus list them
enum class Kind { tng, dmo, gpc, zoom, box_set, quijote, other, custom, opened };
const char* kind_title(Kind k);                 // "TNG", "DMO", "1 Gpc boxes", ... (a heading)
const char* kind_name(Kind k);                  // "TNG", "DMO", "1 Gpc box", ... (of one run)
const char* kind_key(Kind k);                   // "tng", "dmo", "gpc", ... (lamina runs list --json)

// One simulation: a folder with snapshots or grids in it.
struct Run {
    std::string folder;                         // '' when only the name is known
    std::string name;                           // what the menus and the figures' file names call it
    Kind kind = Kind::other;
    double box = 0;                             // the periodic box in Mpc (0: not known)
    double h = 0;                               // 0: not known
    int64_t particles = 0;                      // per axis (0: not known); a zoom: those its window would need
    std::string variant;                        // '' for the usual initial conditions and dark energy
    std::vector<double> redshifts;              // of output/snapshot_000.hdf5, 001, ... as its marker file lists them
    bool marked = false;                        // it has a dmo.json, zoom.json or quijote.json (dmo_settings)
    std::string flags;                          // the PS-DTFE options its marker file gives

    std::string size_text() const;              // "302.6 Mpc, 624³ particles" ('' when neither is known)
};

// the run in 'folder', from its marker file (dmo.json, zoom.json, quijote.json) or its name
std::shared_ptr<Run> read_run(const std::string& folder);
// the folder of the run a file or folder belongs to: the nearest one up that has a marker file ('' none), not above 'top'
std::string marked_folder(const std::string& path, const std::string& top = "");
// the kind of the simulation 'name' that a file belongs to: its run folder's, else the one the name says
Kind kind_of(const std::string& path, const std::string& name);
bool run_less(const Run& a, const Run& b);      // kind, box, particles (finest first), the plain run before its variants, name

// the numbers the grids of a run's own snapshots 000, 001, ... are filed under
std::vector<int> grid_numbers(const Run& r);
int grid_number(const Run& r, int own);         // 'own' itself where the run lists no such snapshot
std::optional<int> own_number(const Run& r, int number);     // the run's own snapshot behind snapdir_<number>
std::string snapshot_file(const Run& r, int own);            // <folder>/output/snapshot_NNN.hdf5
std::vector<int> snapshots_there(const Run& r);              // the own numbers of the snapshot files on disk
std::string snapdir(const Run& r, int own);                  // <folder>/snapdir_NNN

// A set of boxes (lamina box-set): one box's table of a kind (population, profiles, voids, multistream) at redshift z and
// smoothing 'sigma' (Mpc), and whether the box in 'dir' has them all (multistream only where the set counts streams)
std::string box_table(const std::string& dir, double z, double sigma, const std::string& what);
bool box_done(const std::string& dir, const std::vector<double>& redshifts, const std::vector<double>& smooth_mpc, bool streams);

// A run's folder while a program writes the run into it: lamina dmo, zoom and box-set hold a lock on
// '<folder>/.running', which the system lets go of however they end. Where the file system has no locks the run goes
// ahead without one.
class FolderHold {
public:
    FolderHold(const std::string& folder, const std::string& program);     // throws std::runtime_error: another one has it
    ~FolderHold();
    FolderHold(const FolderHold&) = delete;
    FolderHold& operator=(const FolderHold&) = delete;

private:
    std::string path_;
    int fd_ = -1;
};
std::string running_in(const std::string& folder);           // "lamina dmo, process 1234"; '' nothing runs there
void refuse_running(const std::string& folder);              // throws as FolderHold does, and holds nothing

// the settings sidecar of a run's grids made with 'flags' (its own when empty), as the app's Grids tab writes one:
// lengths in Mpc, the snapshot, the initial conditions and the cells
json::object grid_settings(const Run& r, int own, const std::string& flags = "");
json::object grid_settings(const Run& r, int own, const std::vector<std::string>& flags);       // (paths may have spaces)

// '--grid-window' (x0 x1 y0 y1 z0 z1 in a periodic box of side 'box' with 'grid' cells along it): the edges of the cells
// it writes, which PS-DTFE takes outwards to whole ones; and a window as a cube, as many whole cells along every axis,
// its edges a tenth of a cell inside so that no rounding adds one
std::vector<double> window_edges(const std::vector<double>& window, double box, int64_t grid);
std::vector<double> cube_window(const std::vector<double>& window, double box, int64_t grid);

// in the data folder: the grids of one's own snapshot files (the older name second)
inline constexpr const char* kOwnFiles[] = {"Own files", "Custom"};
// the app's folder in the home folder: ~/Lamina, or ~/Lamina-data where that is the program's own source folder
std::string home_folder();
// where a new run goes by default: <data root>/<box>/<name>, without a data root <home_folder>/<name>
// (~/DTFE-output/<name> where that run or only that folder is there)
std::string new_run_folder(const std::string& data_root, const std::string& family, const std::string& name);
// the output folder for the grids of 'snapshot': its run's snapdir when it is a run's own, else '' (no such run)
std::string grids_folder_of(const std::string& snapshot);
// TNG's initial conditions in a simulation's folder, beside the snapshots or in ics/: combined_ics.hdf5 (lamina merge --ics),
// else the raw file (ics.hdf5, *_ics.hdf5); '' none
std::string ics_file(const std::string& sim_folder);

// A folder with files of runs in it.
struct Found {
    std::string dir;
    int level = 0;                              // below the folder searched (0: that folder itself)
    std::string run;                            // the run's folder: the one with a marker file it is in, else the
                                                // parent of snapdir_NNN, else the folder itself
    bool marked = false, snapdir = false;       // it has a marker file; 'dir' is a snapdir_NNN
    std::vector<std::string> files;             // the names that were asked for, sorted
};
// Every folder with files of the 'wanted' names, 'top' and up to 'depth' levels below it, in path order. Hidden folders
// and those of catalogues, trees, reduced copies, slice stacks and solver files are not looked into. 'only': that folder
// and those on the way to it alone.
std::vector<Found> search(const std::string& top, int depth, const std::function<bool(const std::string& name)>& wanted,
                          const std::string& only = "");
inline constexpr int kSearchDepth = 6;          // <data root>/<box>/<set>/<run>/lamina/snapdir_NNN

}  // namespace lamina::runs
