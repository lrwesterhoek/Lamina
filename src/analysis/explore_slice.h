// One plane of a run's grids as the Explore map shows it (tests/reference/gui/grids.py OutputSet.slice and friends, no Qt): the
// stored grid's plane read off the file (whole cubes kept in a cache within a memory budget), its component in
// peculiar km/s, the exact fold flag, the mean-field velocity derivatives computed from the velocity grid, the 2D
// smoothing, and the arrows of a vector field.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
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
    const char* data() const { return p_; }
    size_t size() const { return n_; }
    bool mapped() const { return slot_ >= 0; }
    bool lost() const;

private:
    CubeBytes() = default;
    std::vector<char> own_;
    std::shared_ptr<const std::vector<char>> shared_;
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
        int n_ = 0;
    };
};
int64_t cube_budget();                    // LAMINA_GUI_CUBE_GB, else a quarter of the RAM (1.5 GB .. 16 GiB)
int64_t cube_eager_bytes();               // a z-plane of a file up to this size reads it whole (2 GB, at most the budget)
void cap_cubes(bool on);                  // a job runs: at most 1 GB kept
int64_t drop_cubes();                     // empties the cache; the bytes freed
// the cube cache's copy of a grid file (raw bytes as stored), without reading it; null when not kept
std::shared_ptr<const CubeBytes> kept_cube(const std::string& path);
// tests: the cube cache's grid of a file read whole now (null: larger than the budget)
std::shared_ptr<const CubeBytes> read_cube(const std::string& path, int64_t nbytes);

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
};
struct LoadProgress {
    std::atomic<bool> cancel{false};
    std::atomic<int64_t> done{0}, total{0};
};
struct LoadCancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// what load_full loads so that every plane of a map is quick; nullopt for a 2D output, a coarse copy, a mean field
// computed from the velocity, grids small enough to be read whole when a plane asks, grids kept already, or no room
std::optional<FullLoadPlan> full_load_plan(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                           const std::string& component, const std::string& gradient = "stored");
// register a load about to start (before any plane can ask): a z-plane of its grid then waits for it; end_loading
// when it ends either way (load_full does)
void begin_loading(const FullLoadPlan& plan, const std::shared_ptr<LoadProgress>& progress);
void end_loading(const FullLoadPlan& plan);
// load what the plan planned, reporting to 'progress' and stopping on its cancel (LoadCancelled; nothing partly
// read kept); end_loading when done either way
void load_full(const FullLoadPlan& plan, LoadProgress& progress);
// is a load of this key registered (running or about to)?
bool loading(const std::string& key);
// the map's values of 'name' and 'component' for every cell (float32 n^3) when load_full made them and the cache keeps
// them; 'wait': first wait for such a load that runs
std::shared_ptr<const std::vector<float>> component_cube(const OutputSet& o, const std::string& name,
                                                         const std::string& component, bool wait = false);
// a file's identity for cache keys: 'canonical path|mtime ns|size'; nullopt when it is missing
std::optional<std::string> file_identity(const std::string& path);

// A field's plane as stored, widened to double: rows x cols x ncomp, components last (a 2D grid: the whole grid);
// throws std::runtime_error when the file cannot be read or the index is outside the grid
std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index);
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
                                             int bytes, std::optional<double> scale_factor,
                                             std::optional<double> hubble_h, double lambda_th);

// ---- the coarse copies ('lamina coarse': 512^3 and 256^3 block averages a z-plane is previewed from)
constexpr int64_t kPreviewBytes = int64_t(1.2e9);     // the copy a preview reads whole at most
constexpr int64_t kPreviewMinBytes = int64_t(512e6);  // a z-plane read of fewer bytes is quick enough without one
// The level-L copies of the 3D output 'o' as an output of their own (parent = o), null when none is vouched for
std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level);
// the coarse output a map of 'name' is previewed from: the finest level holding all its files within kPreviewBytes
// ('levels': io.COARSE_LEVELS unless a test names others)
std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient = "stored",
                                                const std::vector<int>& levels = kCoarseLevels);
// is the full plane quick to read (not a z-plane pass over a large file that no cache holds)?
bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index,
                 const std::string& gradient = "stored", int64_t min_bytes = kPreviewMinBytes,
                 const std::string& component = "");

// ---- the map smoothed in 3D (the whole cube, as the void catalogue smooths it)
constexpr double kSmooth3dChunk = 32e6;
constexpr double kSmooth3dHeadroomGB = 4.0;
// a Gaussian of sigma cells over an n0 x n1 x n2 float32 cube, in place, one axis at a time (grids.gauss3d): periodic,
// or with 'wrap' false mirrored at the faces (each line transformed with its mirror image, as scipy's 'reflect')
void gauss3d(std::vector<float>& cube, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap = true);
std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                          bool hires = false);   // '' when the map is a slice of a stored 3D grid, else why not
std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient = "stored",
                         bool hires = false);    // ... and the memory: '' when it can be smoothed in 3D
double smooth3d_need(const OutputSet& o, const std::string& name);    // peak bytes (0: kept already)
bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma);
// the whole cube of a field's component in the map's units, smoothed in 3D (float32 n^3), kept within the budget
std::shared_ptr<const std::vector<float>> smoothed3d_cube(const OutputSet& o, const std::string& name,
                                                          const std::string& component, double sigma);
int64_t drop_smoothed3d(const OutputSet* keep = nullptr);   // those of other outputs' files with 'keep'; bytes freed
// map_plane will not smooth this cube in 3D: what() is the sentence the view shows
struct Smooth3DRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One plane of a field as the map shows it: rows = the first remaining axis (a 2D grid: the whole grid, rows = x)
Plane slice(const OutputSet& o, const std::string& name, int axis = 2, std::optional<int64_t> index = std::nullopt,
            const std::string& component = "norm", const std::string& gradient = "stored");
// slice() of each of 'indices' along one axis; a mean-field derivative's planes found in one pass over the velocity
// grid (as many at a time as a quarter of the cube budget holds), with the numbers slice() gives
std::vector<Plane> slices(const OutputSet& o, const std::string& name, int axis, const std::vector<int64_t>& indices,
                          const std::string& component = "norm", const std::string& gradient = "stored");
// ... smoothed in 2D, or with 'smooth3d' the plane of the cube smoothed in 3D (grids.map_plane); the smoothing wraps
// at the edges of a whole periodic box (OutputSet::wraps) and mirrors elsewhere; 'wrap' overrides that
Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient = "stored", double smooth = 0.0, bool smooth3d = false,
                std::optional<bool> wrap = std::nullopt);
// ---- planes averaged over cells (reviewed additions: slab maps, compare across resolutions)
// whether a map can be averaged over cells: not a class map or a set of flags (the T-web / V-web classes, the fold and
// caustic flags, the hidden-streams bit); '' when it can, else why not
std::string average_why_not(const std::string& name, const std::string& component);
// The mean over planes i0 .. i0+k-1 along 'axis' (wrapped on a periodic box; elsewhere the window moved inside it)
// and over f x f blocks in the plane: rows and columns n / f. The velocity (its components and norm) is averaged by
// mass where the density grid is beside it (sum rho v / sum rho, the norm of that mean); everything else by volume.
Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient = "stored",
                     std::optional<bool> wrap = std::nullopt);
// a slab map: 'thickness' cells centred on the plane 'index' (thickness 1: slice())
Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient = "stored",
                 std::optional<bool> wrap = std::nullopt);
// The plane of a finer output averaged onto a coarser one's cells: the coarse cell 'index' along 'axis' covers the
// fine planes index*f .. index*f+f-1 (f = o.n / coarse_n, a whole number)
Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient = "stored");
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
// capped at kArrowCap spacings, with a key: a round speed and its length, so the arrows can be read in km/s.
inline constexpr double kArrowPercentile = 95.0, kArrowCap = 1.5;
struct ArrowOptions {
    bool mass = true;                  // false: the plain block mean (grids.py)
    bool p95 = true;                   // false: scaled to the largest block speed (grids.py)
    std::optional<bool> wrap;          // the smoothing's edges (default: OutputSet::wraps)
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

}  // namespace lamina::explore
