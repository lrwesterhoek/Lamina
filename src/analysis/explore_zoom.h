// The Explore tab's exact zoom, its Qt-free part (tests/reference/gui/explore_zoom.py, with Luuk's choices 31 and 33): the
// region dragged on the map evaluated again by the program itself -- PS-DTFE's exact cell averages on a window of a
// virtual grid, or standard DTFE on the region -- and the grids it writes read back as planes the map can show.
//   31: the zoom's cells are square: 'res' cells along the region's longer side, as many of the same size along the
//       shorter one (explore_zoom.py: res x res cells stretched over any rectangle).
//   33: the zoom is as thick as the map's slab ('thickness' cells centred on the slice, explore_slice slab_plane) and
//       averages over it as the map does (explore_zoom.py: always one cell).
// Also the snapshot behind an output (grids.server_settings), its initial conditions (find_ics, ics_problem), which
// the query server (query_client.h) and the point zoom use too.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "cancel.h"
#include "explore_data.h"
#include "explore_view.h"
#include "run_times.h"
#include "tess_cache.h"

namespace lamina::explore {

// ---- the snapshot behind an output (grids.server_settings): dtfelib.Estimator's arguments
struct ServerSettings {
    std::string snapshot, lagrangian_input;
    bool phase_space = true, periodic = true;
    std::optional<double> mpc_unit;          // nullopt: the program's default
    int input_type = 105, dim = 3;
    std::vector<std::string> options;        // a custom snapshot's own --box (and --ps-alpha-shape)
};
inline constexpr const char* kIcFile = "combined_ics.hdf5";
// why a zoom or a tessellation cannot be made
inline constexpr const char* kNoSnapshotText = "Snapshot not found: choose it with Snapshot…";
inline constexpr const char* kNoBoxText = "Box size unknown: no zoom";
inline constexpr const char* kNoRegionText = "Drag a larger region";
// the folders besides a simulation's own where its converted ICs may be: 'extra' (the runs' scratch disks) and, on a
// Mac, a folder of the data root's name on each mounted volume
std::vector<std::string> ic_search_roots(const std::string& data_root, const std::vector<std::string>& extra = {});
// the converted ICs of the simulation in 'sim_dir': its own, else the same simulation's under one of 'roots' ('')
std::string find_ics(const std::string& sim_dir, const std::vector<std::string>& roots = {});
// a snapshot's particles carry their Lagrangian positions ('InitialCoordinates'); nullopt when it cannot tell
std::optional<bool> has_initial_coordinates(const std::string& snapshot);
// the tessellation a query server or an exact zoom with these settings builds, of one that is there the one it loads
TessRun tess_run(const ServerSettings& kw, int real_bytes = 4);
std::optional<ServerSettings> server_settings(const OutputSet& o, const std::string& snapshot = "",
                                              const std::string& ics = "", const std::vector<std::string>& ic_roots = {});
// why a phase-space server or exact zoom cannot start for want of Lagrangian positions ('' when it can)
std::string ics_problem(const std::optional<ServerSettings>& kw);
// an exact zoom computes the mean flow's derivatives ('--face-gradient') as the map shows them (grids.zoom_mean_field)
bool zoom_mean_field(const OutputSet& o);
// where new tessellations go: the Tessellation folder of the settings, else (left empty there) the scratch folder's, else
// beside the data ('near'), else the user cache
struct TessFolders {
    std::string chosen, scratch;
};
std::string default_cache_dir(const std::string& near, const TessFolders& folders = {});
// those of them, and of the ones on 'roots' (ic_search_roots), where a tessellation may be kept: both names of each
std::vector<std::string> kept_cache_dirs(const std::string& near, const TessFolders& folders = {},
                                         const std::vector<std::string>& roots = {});
// default_cache_dir for a run, but one of kept_cache_dirs that has all of its tessellation where there is one
std::string kept_cache_dir(const TessRun& run, const std::string& near, const TessFolders& folders = {},
                           const std::vector<std::string>& roots = {});

// ---- the region
struct ZoomRegion {
    int axis = 2;                            // the slice's normal
    int64_t index = 0;                       // the slice's cell along it
    int64_t thickness = 1;                   // the map's slab (choice 24): this many cells centred on 'index'
    std::array<int, 2> rest{0, 1};           // the plane's axes (rows, columns)
    std::array<double, 2> a0{0, 1}, a1{0, 1};    // the dragged extents along rest[0], rest[1] (Mpc; cells without a box)
    int res = 256;                           // cells along the longer side
};
// choice 31: the cells along the two plane axes for square cells
std::array<int64_t, 2> zoom_cells(const ZoomRegion& z);
// the slab's first cell along the axis, the map's (OutputSet::slab_first): below 0 across the face of a periodic box
int64_t slab_start(const OutputSet& o, const ZoomRegion& z);

inline constexpr int64_t kWindowGridMax = int64_t(1) << 20;     // explore.WINDOW_GRID_MAX
inline constexpr const char* kZoomDirPrefix = "lamina-zoom-";  // (lamina runs tells it apart, machine.cc)

struct ExactPlan {
    std::vector<std::string> cmd;            // empty, with 'note', when it cannot be built
    std::string note, out_dir, root, cache_dir, snapshot, lagrangian;
    bool ps = false, mass_weighted_map = false;
    std::vector<int64_t> grid;               // the cells it writes, by axis (x, y, z; 2D: x, y)
    std::array<double, 2> e0{0, 0}, e1{0, 0};    // the region as gridded along rest[0], rest[1] (Mpc)
    int64_t i0 = 0, k = 1;                   // the slab's cells along the axis: i0 .. i0+k-1
    std::optional<std::array<int, 3>> partition;
    uint64_t whole_bytes = 0;                // the size of the kept tessellation it takes, one that is not split (0: none)
    std::vector<std::string> env;            // NAME=value: this program's environment, for a log without colours
    std::array<std::array<double, 2>, 3> window{};   // a phase-space run's deposit window (Mpc, per axis)
    bool periodic = true;
    TessRun tess;                            // the tessellation it takes (not on lattice cells)
    // a run on lattice cells ('--ps-elements', the run's sidecar): cut again in the window, no tessellation
    std::string elements;                    // '' = the Delaunay tessellation
    int subdivide = 2;
    bool lattice_ids = false;                // the sites from the particle IDs ('--ps-lattice-ids')
    double smooth_sites = 0;                 // elements 'smooth': the sheet's sites a particle spacing (0: another lattice)
    bool starts_as_given = false;            // ... and '--ps-starts-as-given'
    std::array<double, 3> box_length{};      // (its estimate: the share of the lattice that reaches the window)
};
struct PlanOptions {
    std::string repo;                        // where the DTFE binaries are
    std::string snapshot, ics;               // chosen by hand ('' = found)
    std::string cache_dir;                   // this folder ('' = kept_cache_dir)
    std::vector<std::string> ic_roots;
    TessFolders folders;
    int server_partitions = 0;               // the running query server's split (its cache is reused)
    bool make_dir = true;                    // the output folder created (mkdtemp); tests of the command: false
};
ExactPlan exact_zoom_plan(const OutputSet& o, const ZoomRegion& z, const PlanOptions& p);

// ---- the run: its output lines become its steps, a cancel kills it
// What an exact zoom takes (nullopt: the snapshot cannot be read): the partitions skipped, loaded from the cache and
// built, the cache it adds, and the time of earlier zooms that went the same way (none yet: no time). 'work' is what
// run_exact records of it: as its particles the vertices (a lattice's particles) the run works on
struct ZoomEstimate {
    std::optional<times::Expected> time;
    times::Timing work;
    double new_gb = 0;
    int64_t n_total = 1, n_skip = 0, n_load = 0, n_build = 0, particles = 0;
    std::string cache_dir;
    bool split = false, read_skipped = false, whole = false;   // whole: one tessellation, kept already
    bool lattice = false;                    // lattice cells: no tessellation to build or load
    bool lattice_cached = false;             // ... and the placed lattice is in the cache folder: no snapshot read
    bool smooth = false;                     // ... which is the smooth sheet, to be solved for when not cached
};
std::optional<ZoomEstimate> exact_zoom_estimate(const ExactPlan& plan, double ram_bytes = 0);
// What a run on lattice cells made its cells of ('quadratic': curved, 'lattice-linear': straight; '' any other run). Point
// values, streams and flow lines come from the Delaunay tessellation, also on these
std::string lattice_elements(const OutputSet& o);

// the memory its program plans with, from the snapshot's header alone (GB; nullopt: it gave none)
std::optional<double> exact_zoom_memory_gb(const ExactPlan& plan);

// What a zoom or the build of a tessellation takes, for the one window before a long one (start_ok, explore_zoom_ui.h):
// over a minute, much added to the tessellation folder, or as much read by a zoom of a kind not measured yet
struct Takes {
    std::optional<times::Expected> time;
    bool unmeasured = false;                 // no time known, for much work
    int panels = 1;                          // a nested zoom's, each that long
    double disk_bytes = 0;                   // to write in 'folder'
    std::string folder;
    std::optional<double> memory_gb;
    bool is_long() const;
};
Takes exact_zoom_takes(const ZoomEstimate& e, int panels = 1);
// a line each for the time, the disk and the memory known
std::string takes_text(const Takes& t, std::optional<double> free_memory_gb = std::nullopt);

struct ExactRun {
    std::atomic<bool> cancel{false};
    std::atomic<int> pid{-1};
    void kill();                             // from any thread
};
struct ExactStep {
    std::string text;                        // what the run does ('' for a line of its output that says no such thing)
    int done = 0, total = 0;                 // its partitions (total 0: not said)
    std::optional<double> left;              // the seconds the program still expects
};
ExactStep exact_step(const std::string& line);
// run the plan's command; 'progress' per new step; throws runtime_error (its last lines) on a failure and
// Cancelled on a cancel. The output folder is left for load_exact_fields (remove it after).
void run_exact(const ExactPlan& plan, ExactRun& run, const std::function<void(const ExactStep&)>& progress);

// ---- the fields it wrote
struct ZoomFields {
    int dim = 3;
    std::vector<int64_t> shape;              // by axis
    std::map<std::string, std::vector<double>> data;   // grids.FIELDS name -> values (C order, components last)
    std::map<std::string, int> ncomp;
    bool has(const std::string& name) const { return data.count(name) > 0; }
};
// explore_zoom.load_exact_planes: '<root>.a_<suffix>' (else '<root>.<suffix>') of the right size, velocities scaled
// to peculiar km/s; throws when no density was written
ZoomFields load_exact_fields(const std::string& root, const std::vector<int64_t>& grid,
                             std::optional<double> redshift);
// the zoom's plane of a field (rows = rest[0], columns = rest[1]), averaged over the slab as the map averages it
// (choice 33: velocity by mass, the rest by volume, flags and classes from the middle cell); nullopt when the zoom
// has no such field. 'center' the slab's cell holding the slice (index - i0).
bool zoom_has_plane(const ZoomFields& f, const std::string& name, const std::string& component);     // ... is not nullopt
std::optional<Plane> zoom_plane(const ZoomFields& f, const std::string& name, const std::string& component, int axis,
                                int64_t center = 0);

}  // namespace lamina::explore
