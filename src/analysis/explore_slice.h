// One plane of a run's grids as the Explore map shows it (tests/reference/gui/grids.py OutputSet.slice and friends, no Qt): the
// stored grid's plane read off the file (whole cubes kept in a cache within a memory budget), its component in
// peculiar km/s, the exact fold flag, the mean-field velocity derivatives computed from the velocity grid, the 2D
// smoothing, and the arrows of a vector field.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "explore_data.h"
#include "explore_view.h"
#include "fieldset.h"

namespace lamina::explore {

// ---- the cube cache (grids.cached_cube): whole grid files kept in memory, least recently used dropped first
// A whole grid file in memory (raw bytes as stored). Luuk's choice of 16 Dec: the file is mapped read-only and read
// through once, so the system's file cache holds its pages and no private copy is made (grids.py read it into an
// array: the file cache and the copy, twice the memory). A page that can no longer be read (the disk went away) is
// zeros instead of a crash (SIGBUS), and lost() says so; bytes made in memory (a computed field) are kept as they are.
class CubeBytes {
public:
    explicit CubeBytes(std::vector<char> v);
    CubeBytes(std::shared_ptr<const std::vector<char>> v);
    ~CubeBytes();
    CubeBytes(const CubeBytes&) = delete;
    CubeBytes& operator=(const CubeBytes&) = delete;
    // the first 'nbytes' of the file mapped (none read yet); null when it cannot be mapped. Throws when the file is
    // shorter than that or cannot be opened.
    static std::shared_ptr<CubeBytes> map(const std::string& path, int64_t nbytes);
    // the same bytes in memory of their own
    static std::shared_ptr<const CubeBytes> copy_of(const CubeBytes& of);
    const char* data() const { return p_; }
    size_t size() const { return n_; }
    bool mapped() const { return slot_ >= 0; }
    bool lost() const;
    // a file read through just now, its pages all in the file cache (watch), still has them there: looked at 64 of them,
    // four times a second at most
    void watch();
    bool in_memory() const;

private:
    CubeBytes() = default;
    double sample() const;
    bool watched_ = false;
    mutable std::atomic<int64_t> looked_{0};
    std::vector<char> own_;
    std::shared_ptr<const std::vector<char>> shared_;
    std::unique_ptr<char[]> copy_;
    const char* p_ = nullptr;
    size_t n_ = 0, len_ = 0;
    int slot_ = -1;
};
// while one lives on a thread, a map is being made there: background whole-grid loads (load_full) pause between their
// chunks so the map's own reads go first, at most 30 s in all per file (a map that waits for such a load lets it go
// on meanwhile). reads_done(): this thread's maps have read what they need (the rest is computing), loads go on.
// Pause: this thread waits on another one (that may wait on a load): its holds let the loads go on meanwhile
struct ForegroundRead {
    ForegroundRead();
    ~ForegroundRead();
    ForegroundRead(const ForegroundRead&) = delete;
    ForegroundRead& operator=(const ForegroundRead&) = delete;
    static void reads_done();
    struct Pause {
        Pause();
        ~Pause();
        Pause(const Pause&) = delete;
        Pause& operator=(const Pause&) = delete;
    private:
        int n_ = 0, c_ = 0;
    };
};
// while one lives on a thread, a map is being computed there or its contour lines traced: the passes ahead of the user
// on the CPU (BackgroundWork) pause between their slabs, at most 250 ms a time and 2 s in all per pass, so the map
// has the cores. A ForegroundRead::Pause on the thread lets them go on meanwhile (it may wait on one of them).
// LAMINA_NO_CPU_YIELD: they never pause for it
struct ForegroundCompute {
    ForegroundCompute();
    ~ForegroundCompute();
    ForegroundCompute(const ForegroundCompute&) = delete;
    ForegroundCompute& operator=(const ForegroundCompute&) = delete;
};
// while one lives on a thread, that thread works ahead of the user (colour ranges, planes ahead): its passes over a
// velocity grid pause between their slabs while a map is being made (ForegroundRead), at most 30 s in all per pass.
// On macOS the thread runs at the utility QoS class meanwhile (lower_thread_qos, util.h)
struct BackgroundWork {
    BackgroundWork();
    ~BackgroundWork();
    BackgroundWork(const BackgroundWork&) = delete;
    BackgroundWork& operator=(const BackgroundWork&) = delete;
};
int64_t cube_budget();                    // LAMINA_GUI_CUBE_GB, else half the RAM (at least 1.5 GB)
int64_t cube_room();                      // the budget not taken by the grids, components and smoothed cubes kept
int64_t cube_eager_bytes();               // any plane of a file up to this size reads it whole (128 MB, at most the budget)
// the mapped grid files the last drop_cubes closed (bytes): their pages are the file cache's, which the system takes
// back as it needs (not counted in what a drop frees)
int64_t last_closed_mapped();
bool cubes_capped();                      // ... now
int64_t cap_cubes(bool on);               // a job runs: at most 1 GB kept (on: the cubes dropped, their bytes)
int64_t drop_cubes();                     // empties the cache; the app's own bytes freed (not mapped files' pages)
int64_t trim_cubes();                     // memory pressure: down to the run-time cap (1 GB), oldest first; own bytes freed
// the cube cache's copy of a grid file (raw bytes as stored), without reading it; null when not kept
std::shared_ptr<const CubeBytes> kept_cube(const std::string& path);
// tests: the cube cache's grid of a file read whole now (null: larger than the budget)
std::shared_ptr<const CubeBytes> read_cube(const std::string& path, int64_t nbytes);
// a whole grid file for a reader outside the cube cache (flow lines at the grid's own cells), without a private copy:
// the cube cache's when it holds the file, else the file mapped and read through (its pages are the system's file
// cache, which gives them back under memory pressure). Null when it cannot be mapped (LAMINA_NO_MMAP, too many
// mapped): the caller reads it into memory. 'progress' cancels (LoadCancelled); the read never pauses for maps.
struct LoadProgress;
std::shared_ptr<const CubeBytes> mapped_grid(const std::string& path, int64_t nbytes, LoadProgress* progress = nullptr);
// ... the same without reading it: its pages come when they are touched, one at a time (flow lines that pass through a
// small part of a grid; block_reader.h reads that part ahead of them)
std::shared_ptr<const CubeBytes> unread_grid(const std::string& path, int64_t nbytes);
// a grid file whose bytes are all in memory: the cube cache's grid, or the file's pages in the system's file cache.
// Those are copied out in pieces where a pass over a new mapping costs more (macOS takes the page faults of a mapping
// one at a time for all threads together, some microseconds each; LAMINA_CACHED_READ=0 or 1: never or always)
class CachedGrid {
public:
    static std::shared_ptr<const CachedGrid> of(const std::string& path, int64_t nbytes);     // null: not all in memory
    ~CachedGrid();
    CachedGrid(const CachedGrid&) = delete;
    CachedGrid& operator=(const CachedGrid&) = delete;
    // 'count' bytes from 'offset': where they lie, or in 'buf' (a buffer of the calling thread's own)
    const char* at(int64_t offset, int64_t count, std::vector<char>& buf) const;
    void check() const;                   // throws when the file's disk stopped answering meanwhile

private:
    CachedGrid() = default;
    std::string path_;
    std::shared_ptr<const CubeBytes> map_;
    int fd_ = -1;
};

// ---- a faster maker of the mean-field passes' sums (the app's GPU, src/app/gpu_sums.cc), set once at start. A pass
// over a float32 velocity grid (n^3 x 3) for the planes 'axis'/'index' with the line kernels 'w' (n values each) asks
// it first: normal[k][(r * n + s) * 3 + c] = sum over the line through (r, s) normal to axis[k] of w[k][j] v[.., c],
// and plane[k] the velocity of plane k itself, each laid out as gradient_pass lays them out. 'cube' is the whole grid
// when the cube cache holds it, else null and read(s, e, out) reads x-layers s..e-1 off the file. 'key' names the
// file's contents (path and identity). false: the CPU makes the sums (no GPU, too large, it failed).
// sums() may decline (false: the CPU makes the pass), e.g. a map's pass while the GPU is busy or slower. It leaves off
// (false) soon after given_up() says that nobody waits for the pass any more
struct GradientSums {
    virtual ~GradientSums() = default;
    virtual bool sums(const std::string& key, const char* cube, int64_t n,
                      const std::function<void(int64_t, int64_t, char*)>& read, const std::vector<int>& axis,
                      const std::vector<int64_t>& index, const std::vector<std::vector<double>>& w,
                      std::vector<std::vector<double>>& normal, std::vector<std::vector<double>>& plane,
                      const std::function<bool()>& given_up) = 0;
    virtual void drop() = 0;              // forget every grid kept (drop_cubes)
    // the grid of this key (n^3) is kept whole where the sums are made: a pass reads nothing, so the caller need not
    // load the file into the cube cache for it
    virtual bool holds(const std::string& key, int64_t n) const { return false; }
    // a pass the CPU made instead, of this many planes, with the grid in memory: its time (the GPU's choice: sums())
    virtual void cpu_pass(int64_t n, size_t planes, double ms) {}
    // the grid in memory (data, n^3 x 3 floats, kept alive by owner): copied to the GPU in the background when it
    // fits there, so that later passes may run on it (a pass never waits for that copy)
    virtual void warm(const std::string& key, int64_t n, std::shared_ptr<const void> owner, const char* data) {}
};
void set_gradient_sums(std::shared_ptr<GradientSums> g);   // (LAMINA_NO_GPU_SUMS=1: never asked)
std::shared_ptr<GradientSums> gradient_sums_set();       // the one set (tests)
bool background_thread();                 // a BackgroundWork lives on this thread
// while one lives on a BackgroundWork thread, its work is what the map shown waits for (the colour range of the view
// itself): the thread runs at its usual QoS class meanwhile and does not pause for maps being computed
struct UrgentWork {
    UrgentWork();
    ~UrgentWork();
    UrgentWork(const UrgentWork&) = delete;
    UrgentWork& operator=(const UrgentWork&) = delete;
};

// ---- whole grids loaded in the background (grids.full_load_plan / load_full). A map's x-plane is one block of its
// file; its y- and z-planes are a pass over all of it unless the grid is in memory. So once a map is shown, Explore
// loads its grid whole in the background: the files themselves into the cube cache (mapped and read through) where
// they fit in three quarters of the budget, else the map's component for every cell (float32 n^3), computed in one
// pass and kept in the same budget. A z-plane asked for while that load runs waits for it rather than reading the
// file a second time.
struct FullLoadPlan {
    std::string key;                      // the load's identity: 'cube|<first file>' or 'component|<file>|field|comp'
    std::vector<std::string> keys;        // every key a z-plane may wait on
    std::string kind;                     // 'cube' | 'component'
    std::vector<std::string> names;       // the grid files (fields) it reads
    int64_t bytes = 0;                    // read
    std::string label;                    // the field's label
    std::shared_ptr<const OutputSet> output;
    std::string field, component;
    bool for_derived = false;             // the velocity grid, loaded for 'field', which is computed from it
    bool feeds_derived = false;           // the velocity grid, which the fields computed from it read whole
    bool slow_disk = false;               // on a disk measured slow (slow_disk): preloaded only when feeds_derived
};
// the disk this file is on read under 1.5 GB/s in its last measured whole-file read (LAMINA_SLOW_DISK=1/0: always/never)
bool slow_disk(const std::string& path);
// the outputs whose z-planes had to read a whole grid file of 1 GiB or more (no fast-read copy, the grid not kept)
// since the last call: Explore's tip to make the copies (once per output)
std::set<std::string> take_whole_reads();
struct LoadProgress {
    std::atomic<bool> cancel{false};
    std::atomic<bool> background{false};     // a load ahead of the user: it also pauses while a map waits for another
    std::atomic<int64_t> done{0}, total{0};
    std::atomic<int> awaited{0};             // maps waiting for this very load (await_loading): it never pauses for them
    std::atomic<bool> was_ahead{false};      // ... and it was ahead of the user until they came
    const std::atomic<bool>* cancel_too = nullptr;   // another job's stop flag (flow lines'), read beside 'cancel'
};
struct LoadCancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// what load_full loads so that every plane of a map is quick; nullopt for a 2D output, a coarse copy, a mean field
// computed from the velocity, grids small enough to be read whole when a plane asks, grids kept already, or no room
std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient = "stored");
// what full_load_plan asks the disk about an output's grids the first time (the record of its fast-read copies), asked now:
// from another thread, before the window's thread asks for its plans
void learn_grids(const OutputSet& o);
// register a load about to start (before any plane can ask): a z-plane of its grid then waits for it; end_loading
// when it ends either way (load_full does)
void begin_loading(const FullLoadPlan& plan, const std::shared_ptr<LoadProgress>& progress);
void end_loading(const FullLoadPlan& plan);
// load what the plan planned, reporting to 'progress' and stopping on its cancel (LoadCancelled; nothing partly
// read kept); end_loading when done either way
void load_full(const FullLoadPlan& plan, LoadProgress& progress);
// is a load of this key registered (running or about to)?
bool loading(const std::string& key);
// a vector whose elements start unset (a whole-grid array every element of which is written next: setting it to zero
// first is a single-threaded pass over gigabytes)
template <class T>
struct UninitAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = UninitAlloc<U>;
    };
    UninitAlloc() = default;
    template <class U>
    UninitAlloc(const UninitAlloc<U>&) noexcept {}
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
using CompCube = std::vector<float, UninitAlloc<float>>;
// the map's values of 'name' and 'component' for every cell (float32 n^3) when load_full made them and the cache keeps
// them; 'wait': first wait for such a load that runs
std::shared_ptr<const CompCube> component_cube(const OutputSet& o, const std::string& name,
                                               const std::string& component, bool wait = false);
// a file's identity for cache keys: 'canonical path|mtime ns|size'; nullopt when it is missing
std::optional<std::string> file_identity(const std::string& path);

// A field's plane as stored, widened to double: rows x cols x ncomp, components last (a 2D grid: the whole grid);
// throws std::runtime_error when the file cannot be read or the index is outside the grid
std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index);
// ... only where that takes no pass over the file: any x- or y-plane of a 3D grid; a z-plane when the grid is in the
// cube cache or the system's file cache, a window of planes holding it is kept, or a tiled copy lies beside the grid
std::optional<std::vector<double>> quick_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index);
// what the Component menu offers for a field: components(), a caustic class's parts with the flags the middle x-plane has
std::vector<std::string> shown_components(const OutputSet& o, const std::string& name);
// ... of a map: a vector field's vectors first
std::vector<std::string> map_components(const OutputSet& o, const std::string& name);
// the values a map of 'name' shows from its plane as stored: the component ('norm', 'trace ...', or by name), in
// float64, times the field's velocity factor
std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr,
                                     int64_t cells, const std::string& component);
// the exact fold flag on a plane (0/1) of a periodic phase-space run (OutputSet::fold_exact)
bool fold_exact(const OutputSet& o);
// g[..., a, b] = dv_a / dx_b on a plane (rows x cols x 3 x 3, raw u-units per Mpc): dtfelib.fields
// mean_field_gradient_plane (spectral, the Nyquist mode zeroed), one pass over the velocity grid
std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index);
// the mean-field 'name' from such a gradient, rounded to the grid's precision as the cube's would be: its components
// last (dtfelib.fields.mean_field_from_gradient)
std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes);

// ---- the coarse copies ('lamina coarse': 512^3 and 256^3 block averages a z-plane is previewed from)
constexpr int64_t kPreviewBytes = int64_t(1.2e9);     // the copy a preview reads whole at most
constexpr int64_t kPreviewMinBytes = int64_t(512e6);  // a z-plane read of fewer bytes is quick enough without one
// The level-L copies of the 3D output 'o' as an output of their own (parent = o), null when none is vouched for
std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level);
// The coarse output that a map of 'name' is previewed from: the finest level holding all its files (within kPreviewBytes)
// whose plane is there within 'within' seconds -- a copy in memory costs nothing, else the disk's rate says -- and when
// there is none the one there soonest; null: no level holds them. A mean-field derivative ('gradient') is found from the
// level's velocity. ('levels': io.COARSE_LEVELS unless a test names others)
std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient = "stored",
                                                const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// A map as it is asked for: of 'vectors' (the density read too when they are weighted by mass), a slab of 'thickness'
// planes, smoothed over 'sigma' of its output's cells ('smooth3d': the whole cube)
struct MapAsk {
    std::string name = "density", component = "norm", gradient = "stored";
    int axis = 2;
    int64_t index = 0, thickness = 1;
    double sigma = 0;
    bool smooth3d = false, vectors = false;
};
// The coarse copy to draw first when the map itself takes longer than 'within' seconds and the copy's less than half of
// that, any kind of map (a plane, slab, vectors, smoothed in 3D, a derivative found from the velocity); null: draw the
// map. The copy's map: index i -> i m / n, thickness k -> max(1, round(k m / n)), sigma s -> s m / n with n and m the two
// outputs' cells a side
std::shared_ptr<const OutputSet> quick_output(const std::shared_ptr<const OutputSet>& o, const MapAsk& q,
                                              const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// ... of a comparison of two outputs ('q' in the first one's cells): two copies on the same cells, or none
std::pair<std::shared_ptr<const OutputSet>, std::shared_ptr<const OutputSet>>
quick_outputs(const std::shared_ptr<const OutputSet>& a, const std::shared_ptr<const OutputSet>& b, const MapAsk& q,
              const std::vector<int>& levels = kCoarseLevels, double within = 0.1);
// is a z-map's preview from 'coarse' sooner there than the map itself: fewer bytes to read than the full grid's (its
// fast-read copy's bricks, else the whole file), counting nothing for what is in memory
bool preview_sooner(const OutputSet& o, const OutputSet& coarse, const std::string& name, const std::string& gradient);
// is the full plane quick to read (not a z-plane pass over a large file that no cache holds, nor a mean-field
// derivative whose values are still to be found from the velocity grid)?
bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index,
                 const std::string& gradient = "stored", int64_t min_bytes = kPreviewMinBytes,
                 const std::string& component = "");
// what a map costs now: the bytes it reads from files that are not in memory, and whether it goes over a whole grid (a
// mean-field derivative whose values are still to be found from the velocity, a cube smoothed). Some microseconds to a
// millisecond (it asks the file system what is in memory)
struct MapCost {
    int64_t read = 0;
    int64_t most = 0;                    // ... and what any number of planes of the same map takes: those files whole
    bool pass = false;
};
MapCost map_cost(const OutputSet& o, const MapAsk& q);
// the smallest coarse copy that a field's preview can come from read into memory ahead (cancel.h stops it), so that the
// preview is there at once; false: there is none, or no room for it beside the grids kept
bool warm_preview(const std::shared_ptr<const OutputSet>& o, const std::string& name, const std::string& component,
                  const std::string& gradient = "stored", const std::vector<int>& levels = kCoarseLevels);

// ---- the map smoothed in 3D (the whole cube, as the void catalogue smooths it)
constexpr double kSmooth3dChunk = 32e6;
constexpr double kSmooth3dHeadroomGB = 4.0;
// a Gaussian of sigma cells over an n0 x n1 x n2 float32 cube, in place, one axis at a time (grids.gauss3d): periodic,
// or with 'wrap' false mirrored at the faces (each line transformed with its mirror image, as scipy's 'reflect')
void gauss3d(float* v, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap = true);
inline void gauss3d(std::vector<float>& cube, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap = true) {
    gauss3d(cube.data(), n0, n1, n2, sigma, wrap);
}
// ... of a cube that is a Gaussian's samples itself (half_smooth.h): narrow ones as sums too (from half a cell on), as a
// narrow kernel's spectrum is cut off at the grid's and would leave ripples around a cluster
void gauss3d_corners(float* v, int64_t n, double sigma, bool wrap);
std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                          bool hires = false);   // '' when the map is a slice of a stored 3D grid, else why not
std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                         bool hires = false, double sigma = 0,     // ... and the memory: '' when it can be smoothed in 3D
                         int cubes = 1);                           // (2: the two components of a map of vectors)
// peak bytes beyond the grid's own copy in memory; 'sigma' the width in cells (0: the most of any width)
double smooth3d_need(const OutputSet& o, const std::string& name, double sigma = 0);
bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma);
int64_t drop_smoothed3d(const OutputSet* keep = nullptr);   // those of other outputs' files with 'keep'; bytes freed
// map_plane will not smooth this cube in 3D: what() is the sentence the view shows
struct Smooth3DRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One plane of a field as the map shows it: rows = the first remaining axis (a 2D grid: the whole grid, rows = x)
Plane slice(const OutputSet& o, const std::string& name, int axis = 2, std::optional<int64_t> index = std::nullopt,
            const std::string& component = "norm", const std::string& gradient = "stored");
// slice() of each of 'indices' along one axis; a mean-field derivative's planes found in one pass over the velocity
// grid (as many at a time as a quarter of the cube budget holds), with the numbers slice() gives. 'range': the planes
// of a colour range (kept apart from a map's); 'also' (axis, index): a map's plane found in the first pass too and
// kept for the map_plane that follows (a mean-field derivative's map and its range read the velocity grid once)
std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component = "norm", const std::string& gradient = "stored",
                          bool range = false, std::optional<std::pair<int, int64_t>> also = std::nullopt);
// The mean-field velocity gradient of these planes along 'axis' found ahead (in as few passes over the velocity grid
// as the cube budget allows) and kept for the slice() / map_plane() of a mean-field derivative that follows; no-op
// without a velocity grid in a 3D box
void prefetch_mean_field(const OutputSet& o, int axis, const std::vector<int64_t>& indices);
// The z-planes of a stored field around 'index' read ahead of the arrow key (the window a z-map reads its plane from),
// when that takes no pass over a grid file; nothing when they are at hand.
void prefetch_z_planes(const OutputSet& o, const std::string& name, const std::string& component,
                       const std::string& gradient, int64_t index);
// A mean-field derivative's values for every cell, made ahead from the velocity grid in memory (derived_cube.h) and
// kept in the cube cache's budget: every plane, range and average of its map is then read off them. False: they do not
// fit, or 'go_on' (asked now and then) stopped it; the planes are then found one by one
bool prefetch_derived(const OutputSet& o, const std::string& name, const std::string& component,
                      const std::string& gradient = "stored", const std::function<bool()>& go_on = {});
bool derived_kept(const OutputSet& o, const std::string& name, const std::string& component,
                  const std::string& gradient = "stored");      // they are kept
// several planes along one axis in one pass (kept as mean_field_gradient_plane keeps them)
std::vector<std::vector<double>> mean_field_gradient_planes(const OutputSet& o, int axis, const std::vector<int64_t>& indices);
// ... smoothed in 2D, or with 'smooth3d' the plane of the cube smoothed in 3D (grids.map_plane); the smoothing wraps
// at the edges of a whole periodic box (OutputSet::wraps) and mirrors elsewhere; 'wrap' overrides that
Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient = "stored", double smooth = 0.0, bool smooth3d = false,
                std::optional<bool> wrap = std::nullopt);
// ---- planes averaged over cells (reviewed additions: slab maps, compare across resolutions)
// whether a map can be averaged over cells: not a class map or a set of flags (the fold and caustic flags, the
// hidden-streams bit); '' when it can, else why not
std::string average_why_not(const std::string& name);
// a mean over cells of 'name' is the matter's: weighted by the density beside it (a velocity, also PS-DTFE's density-weighted one)
bool mass_weighted(const OutputSet& o, const std::string& name);
// ... by the mass in which grid ("" when not weighted): the density, for the gas's temperature and metallicity the gas's
std::string weight_of(const OutputSet& o, const std::string& name);
// The mean over planes i0 .. i0+k-1 along 'axis' (wrapped on a periodic box; elsewhere the window moved inside it)
// and over f x f blocks in the plane: rows and columns n / f. A velocity (its components and norm) is averaged by
// mass where the density grid is beside it (sum rho v / sum rho, the norm of that mean); everything else by volume.
Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient = "stored",
                     std::optional<bool> wrap = std::nullopt);
// a slab map: 'thickness' cells centred on the plane 'index' (thickness 1: slice())
Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient = "stored",
                 std::optional<bool> wrap = std::nullopt);
// while it lives this thread reads planes no map shows: those kept of the last maps are left alone
class PlanesPassing {
public:
    PlanesPassing();
    ~PlanesPassing();
    PlanesPassing(const PlanesPassing&) = delete;
    PlanesPassing& operator=(const PlanesPassing&) = delete;

private:
    const bool before_;
};
// ... at each of 'indices', for a colour range: the planes read for them are not kept among the maps' own
std::vector<Plane> slab_planes(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                               int64_t thickness, const std::string& component, const std::string& gradient = "stored");
// The plane of a finer output averaged onto a coarser one's cells: the coarse cell 'index' along 'axis' covers the
// fine planes index*f .. index*f+f-1 (f = o.n / coarse_n, a whole number); a slab: 'thickness' coarse cells, slab_plane's
Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient = "stored", int64_t thickness = 1,
                    std::optional<bool> wrap = std::nullopt);
// ... of two outputs that are compared, read and averaged at the same time (matched_plane of each)
std::pair<Plane, Plane> matched_planes(const OutputSet& a, const OutputSet& b, int64_t coarse_n, const std::string& name, int axis,
                                       int64_t index, const std::string& component, const std::string& gradient = "stored",
                                       int64_t thickness = 1, std::optional<bool> wrap = std::nullopt);
// two outputs whose maps can be differenced once the finer is averaged onto the coarser: the same box (corners), the
// same field and components, one grid size a whole multiple of the other (equal sizes too)
bool comparable_across(const OutputSet& a, const OutputSet& b, const std::string& name);
// The colour range of a field over the whole cube (reviewed addition: the same colours on every slice): the range of
// 'planes' x-planes spread evenly through it (a 2D grid: its plane), as value_range takes it
std::pair<double, double> cube_range(const OutputSet& o, const std::string& name, const std::string& component,
                                     const std::string& gradient, bool log, double clip_lo = 1.0,
                                     double clip_hi = 99.0, bool symmetric = false, bool nodata = true,
                                     int planes = 16);
std::vector<int64_t> range_planes(int64_t n, int planes);   // the planes it reads

// the files a map of 'name' reads
std::vector<std::string> source_files(const OutputSet& o, const std::string& name, const std::string& gradient = "stored");

// Arrows of a vector field on a plane in IMAGE coordinates (grids.OutputSet.arrow_field, reviewed): each block's
// velocity is its momentum over its mass (sum rho v / sum rho, with the density grid beside it; else the plain mean),
// and the lengths are scaled to the 95th percentile of the blocks' speeds (that speed is one block spacing long),
// capped at kArrowCap spacings, with a key: a round speed and its length, in the field's unit.
inline constexpr double kArrowPercentile = 95.0, kArrowCap = 1.5;
struct ArrowOptions {
    bool mass = true;                  // false: the plain block mean (grids.py)
    bool p95 = true;                   // false: scaled to the largest block speed (grids.py)
    std::optional<bool> wrap;          // the smoothing's edges (default: OutputSet::wraps)
    int64_t thickness = 1;             // the mean over slab_plane's planes, by mass for a velocity
    std::array<double, 3> motion{0, 0, 0};       // taken off the vectors, in the field's unit (a void's own)
};
struct Arrows {
    std::vector<double> x, y, dx, dy;          // block centres (image cells from the top-left), scaled vectors
    int64_t rows = 0, cols = 0;                // blocks along the plane's rows and columns
    std::vector<double> u, v, c0, c1;          // the block means (plane frame) and the block centres
    double spacing = 0, vmax = 0;
    int axes[2] = {0, 1};
    std::string weighting = "volume";          // "mass" | "volume"
    double ref = 0;                            // the speed drawn one spacing long (vmax with p95 off)
    double key_speed = 0, key_length = 0;      // the key: a round speed <= ref and its length in spacings
    int64_t capped = 0;                        // arrows shortened to kArrowCap spacings
};
std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis = 2,
                                  std::optional<int64_t> index = std::nullopt, int per_side = 32, double smooth = 0.0,
                                  const std::string& gradient = "stored", const ArrowOptions& opt = {});

// ---- a map of vectors: a vector field's part in the slice's plane, drawn as arrows in the colours of their speed
struct VectorField {
    int64_t n0 = 0, n1 = 0;
    std::vector<float> u, v;               // the components along the plane's rows' axis and its columns', a cell
    std::vector<float> w;                  // what a mean over cells weighs them with (a velocity: the density; or empty)
    Plane speed() const;                   // their length in every cell
};
VectorField vector_field(const Plane& u, const Plane& v, const Plane* weights = nullptr);
// ... of a grid's slice, or its mean over 'thickness' planes, smoothed by 'sigma' cells (in 3D: each component's cube, as
// map_plane's); 'along': other axes' components than those in the plane; nullopt: no vector field
std::optional<VectorField> vector_field(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                        double sigma = 0.0, const std::string& gradient = "stored", int64_t thickness = 1,
                                        std::optional<std::array<int, 2>> along = std::nullopt, bool smooth3d = false);
struct VectorBlocks {                      // its means over blocks of s0 x s1 cells
    int64_t s0 = 1, s1 = 1;
    std::vector<double> r, c;              // the blocks' centres (rows, columns; cells)
    std::vector<double> u, v, speed;
};
// the blocks that the plane's part (first row, last row + 1, first column, last column + 1) touches; a block without a
// finite value is left out
VectorBlocks vector_blocks(const VectorField& f, int64_t s0, int64_t s1, const std::array<int64_t, 4>& part);
// cells a block along a side of n cells of which the fraction 'shown' is on screen: about 'per_side' arrows across it
inline constexpr int kVectorsPerSide = 64;
int64_t vector_step(int64_t n, double shown = 1.0, int per_side = kVectorsPerSide);

}  // namespace lamina::explore
