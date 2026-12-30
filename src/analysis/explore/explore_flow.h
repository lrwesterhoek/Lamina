// Explore's flow lines: where the matter on a slice streams, at one snapshot
// (evenly spaced streamlines) and across the redshifts of one simulation (path lines, streaklines), from the outputs'
// velocity grids averaged to a flow grid of at most 256 cells a side -- by mass where a density grid is beside them.
// Every kind of line can be placed by mass or uniformly over the map; every line carries
// what its colour can show: the flow across the slice or how far a path left it, the speed, the time.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../base/cancel.h"
#include "../base/expansion.h"
#include "explore_data.h"
#include "void_shapes.h"

namespace lamina {
class BlockReader;
}
namespace lamina::explore {
class CubeBytes;
}

namespace lamina::explore::flow {

// Tunables (tests set them smaller)
struct Settings {
    int64_t flow_n = 256;                 // the flow grid's cells a side at most
    int64_t slab_bytes = 256 << 20;       // a full grid is averaged this many bytes of x-layers at a time
    int64_t cache_min_bytes = 512 << 20;  // a flow grid averaged from a grid this big is kept on disk
    std::string cache_dir;                // '' = lamina's cache: cache_root()/flow (util.h)
    // The flow grid's velocity over a block: the matter's, sum(rho v) / sum(rho) (true), or the plain volume mean (false)
    bool mass_weighted = true;
    int64_t particle_chunk = 4'000'000;   // particle paths: the particles read at a time
    int64_t row_cost = 4096;              // ... one read by itself takes as long as this many bytes read in order
    int64_t hold_bytes = 0;               // path lines hold every snapshot up to this much, else two at a time (0: RAM/3)
    int64_t cache_cap_bytes = -1;         // the cache's size cap (-1: LAMINA_FLOW_CACHE_GB, else kFlowCacheCap; 0: none)
};
Settings& settings();
// the flow grids kept on disk (cache_dir) stay within this: one simulation's 17-snapshot ladder at the default 256^3
// with its density (17 x 268 MB) fits; the least recently used go first once a new one is written
constexpr int64_t kFlowCacheCap = int64_t(5e9);
int64_t flow_cache_cap();
// the cache's grids (*.npy) beyond the cap let go of, the least recently used first, never 'keep' nor one used in the
// last 10 minutes; the bytes freed
int64_t prune_flow_cache(const std::set<std::string>& keep = {});

constexpr double kCFL = 0.5;
constexpr int kMaxSteps = 6000;
constexpr int kPathPoints = 96;
constexpr int kReleases = 40;
constexpr int kStreamSamples = 160;
constexpr int kBands = 5;

// A job's progress: 'cancel' stops it (LoadCancelled), 'say' is told the step in words.
struct Progress {
    std::atomic<bool> cancel{false};
    const std::atomic<bool>* cancel_too = nullptr;       // another job's stop flag, read beside 'cancel'
    std::function<void(const std::string&)> say;
};
struct Cancelled : lamina::Cancelled {
    Cancelled() : lamina::Cancelled("flow lines: no longer wanted") {}
};

double hubble_rate(double a, const theory::Cosmo& c); // km/s/Mpc

// ---- one snapshot's velocity on the flow grid
class FlowGrid {
public:
    FlowGrid(std::vector<float> v, int d, int64_t m, const std::vector<double>& lo, const std::vector<double>& length,
             double a, bool periodic, std::optional<double> z, std::string source, std::vector<float> rho = {});
    // a grid at its own cells used where its float32 files lie (mapped, or the cube cache's whole file): no copy. The
    // raw velocity times 'scale' (a float product, as the copy's) is the peculiar km/s; 'rho' null without a density.
    // 'reader': the file is read as the lines need it (prepare), and 'vmax' was found before (else every cell's
    // speed is looked at now)
    FlowGrid(std::shared_ptr<const CubeBytes> v, float scale, std::shared_ptr<const CubeBytes> rho, int d, int64_t m,
             const std::vector<double>& lo, const std::vector<double>& length, double a, bool periodic,
             std::optional<double> z, std::string source, std::unique_ptr<BlockReader> reader = nullptr,
             std::optional<double> vmax = std::nullopt);
    // the two planes of cells either side of one slice of a 3D grid, all that its streamlines pass through: 'v' is
    // (2, m, m, 3) values, times 'scale' km/s, of the cells below the slice and of those above it. No fastest speed
    // (vmax NaN), and only points on that slice may be asked for
    FlowGrid(std::vector<float> v, float scale, int axis, int64_t m, const std::vector<double>& lo,
             const std::vector<double>& length, double a, bool periodic, std::optional<double> z, std::string source);
    ~FlowGrid();
    FlowGrid(const FlowGrid&) = delete;
    FlowGrid& operator=(const FlowGrid&) = delete;
    std::vector<float> v;                 // (m,)*d + (d,) peculiar km/s at cell centres lo + (i + 0.5) h (empty: mapped)
    std::vector<float> rho;               // (m,)*d block-mean density (the grid's units), empty without one or mapped
    const float* vel() const { return vp_; }     // the velocity values: times scale() they are km/s
    float scale() const { return scale_; }       // (1 for a grid held in v)
    const float* dens() const { return rp_; }    // the density values, null without a density grid
    bool has_rho() const { return rp_ != nullptr; }
    bool mapped() const { return bool(map_v_); }
    bool lost() const;                    // a mapped file's disk stopped answering (its pages read as zeros since)
    std::vector<float> values() const;    // the velocity in km/s, (m,)*d + (d,) (tests)
    int d;
    int64_t m;
    std::array<double, 3> lo{}, length{}, h{};
    double a;
    std::optional<double> z;
    bool periodic;
    std::string source;                   // what it was read from, in words
    mutable std::string file;             // a mapped grid's file name
    double vmax = 0;
    int64_t nbytes() const { return cells_ * (d + (rp_ ? 1 : 0)) * 4; }
    // a grid read as the lines need it: it holds no memory, and before the cells round k positions are asked for,
    // prepare() reads the parts of the file that hold them, side by side, until 'cancel' (any other grid: nothing to do)
    bool fetches() const { return bool(reader_); }
    int64_t held_bytes() const { return reader_ ? 0 : nbytes(); }
    void prepare(const double* x, int64_t k, const std::atomic<bool>* cancel = nullptr) const;
    void forget() const;                  // (the file cache may have let go of what was read: read it again)
    // such a grid whose file was read through once (its fastest speed, a z slice's streamlines): not a second time
    mutable std::atomic<bool> read_through{false};
    int slab() const { return slab_; }    // the axis across the two planes held (-1: the whole grid)
    int64_t owned_bytes() const { return int64_t(v.size() + rho.size()) * 4; }   // (a mapped grid's pages are the file's)
    // the velocity at k positions (k*d Mpc): trilinear between cell centres; a periodic box wraps, else edge cells
    void sample_one(const double* x, double* v) const;                      // the velocity at one point (d values each)
    std::vector<double> sample(const std::vector<double>& x) const;
    std::vector<double> sample_rho(const std::vector<double>& x) const;     // the density there (empty: none)

private:
    void place(const std::vector<double>& lo, const std::vector<double>& length);
    void fastest();
    std::shared_ptr<const CubeBytes> map_v_, map_rho_;
    const float* vp_ = nullptr;
    const float* rp_ = nullptr;
    float scale_ = 1.0f;
    int64_t cells_ = 0;
    std::unique_ptr<BlockReader> reader_;
    int slab_ = -1;
};

// a void's own motion (km/s): the mean velocity of the grid's cells within 'radius' of its centre
std::array<double, 3> mean_motion(const FlowGrid& g, const std::array<double, 3>& centre, double radius);

// a void whose own motion is taken off the velocity: the mean within 'radius' of its centre (Mpc)
struct Frame {
    std::array<double, 3> centre{0, 0, 0};
    double radius = 0;
    bool operator==(const Frame&) const = default;
};
// ... that motion (km/s), of a large grid read off its own cells there, else off the flow grid
std::array<double, 3> frame_motion(const std::shared_ptr<const OutputSet>& o, const Frame& f, Progress* prog = nullptr);
std::vector<std::array<double, 3>> frame_motions(const std::shared_ptr<const OutputSet>& o, const std::vector<Frame>& of,
                                                 Progress* prog = nullptr);      // the last ones are kept

// voids, each in its own frame (the mean velocity within half its radius) and seen inside itself alone: its sphere (Mpc),
// or the shape of its own (void_shapes.h)
struct Sphere {
    std::array<double, 3> centre{0, 0, 0};
    double radius = 0;
    bool operator==(const Sphere&) const = default;
};
// ... any number of them: copies share one list, and are compared by its key
class Spheres {
public:
    Spheres() = default;
    explicit Spheres(std::vector<Sphere> of);
    struct Own {
        std::shared_ptr<const shapes::Shapes> shapes;
        shapes::Edge edge = shapes::Edge::half;
        std::vector<int64_t> rows;       // which of them each sphere is
    };
    Spheres(std::vector<Sphere> of, Own own);
    const Own* own() const { return own_ ? own_.get() : nullptr; }
    bool empty() const { return !of_; }
    size_t size() const { return of_ ? of_->size() : 0; }
    const Sphere& operator[](size_t k) const { return (*of_)[k]; }
    const std::string& key() const { return key_; }
    bool operator==(const Spheres& o) const { return key_ == o.key_; }

private:
    std::shared_ptr<const std::vector<Sphere>> of_;
    std::shared_ptr<const Own> own_;
    std::string key_;
};

// the flow grid's cells a side for an n-cell grid: at most 'at_most' (0: settings().flow_n), a divisor of n
int64_t flow_level(int64_t n, int64_t at_most = 0);
struct Source {
    std::shared_ptr<const OutputSet> src;
    int64_t f = 1;
    std::string words;
};
Source flow_source(const std::shared_ptr<const OutputSet>& o, int64_t at_most = 0);
// a resolution above the default at which the output's grid is used at its own cells, off its file: read as the lines
// need it once its fastest speed is known (flow_vmax), and no memory held
bool flow_in_place(const std::shared_ptr<const OutputSet>& o, int64_t at_most);
std::string flow_why(const OutputSet* o, bool across = false);
std::shared_ptr<const FlowGrid> flow_grid(const std::shared_ptr<const OutputSet>& o, Progress* prog = nullptr,
                                          int64_t at_most = 0);
int64_t flow_grid_bytes(const std::shared_ptr<const OutputSet>& o, int64_t at_most = 0);   // its memory, before reading
// the output's velocity for the streamlines of one slice: flow_grid, or only the two planes either side of the slice
// where that would read a large grid's file (flow_in_place) and they can be had without (quick_plane)
std::shared_ptr<const FlowGrid> flow_slice(const std::shared_ptr<const OutputSet>& o, int axis, double position,
                                           Progress* prog = nullptr, int64_t at_most = 0);
// the grid's fastest speed (FlowGrid::vmax), kept in the user cache once known (the steps of path lines need every
// snapshot's speed first; with it, a large grid's file is read only where the lines pass)
double flow_vmax(const std::shared_ptr<const OutputSet>& o, Progress* prog = nullptr, int64_t at_most = 0);
int64_t flow_grids_held();                       // the bytes of the flow grids, particle rows and lines kept (not mapped files')
int64_t drop_flow_grids();                       // let go of them; the bytes they held
int64_t flow_memo_bytes();
std::string cache_dir();

// ---- the snapshots of one simulation
using Outputs = std::vector<std::shared_ptr<const OutputSet>>;
Outputs series(const std::shared_ptr<const OutputSet>& o, const Outputs& outputs);
std::string series_gap(const std::shared_ptr<const OutputSet>& o, const Outputs& outputs);
Outputs between(const Outputs& chain, double z0, double z1);

// ---- the time-dependent flow
class Flow {
public:
    Flow(std::vector<std::shared_ptr<const FlowGrid>> grids, const theory::Cosmo& c);
    // Snapshots read when a step needs them: only the two around the time being stepped are held (grids too large
    // to hold all at once). 'outs' any order; vmax[i] is outs[i]'s fastest speed (flow_vmax).
    Flow(const std::vector<std::shared_ptr<const OutputSet>>& outs, const std::vector<double>& vmax, int64_t at_most,
         const theory::Cosmo& c, std::function<std::shared_ptr<const FlowGrid>(const std::shared_ptr<const OutputSet>&)> load);
    mutable std::vector<std::shared_ptr<const FlowGrid>> grids;   // (lazy: null where not held)
    std::vector<double> a, k, vmax;
    int d;
    std::array<double, 3> lo{}, length{};
    bool periodic;
    double hmin;
    std::vector<double> rate(const std::vector<double>& x, double a) const;
    std::vector<double> steps(double a0, double a1) const;
    // one midpoint step from a to b; 'alive' (one per position) is updated in a non-periodic box
    // 'cancel': given up between the reads of a grid read as the lines need it (Cancelled); 'rate0': rate(x, a)
    std::vector<double> advance(const std::vector<double>& x, double a, double b, std::vector<char>* alive,
                                const std::atomic<bool>* cancel = nullptr, std::vector<double>* rate0 = nullptr) const;
    // lazy: the grids a step between a0 and a1 needs read, the others let go
    void ensure(double a0, double a1) const;
    bool lazy() const { return bool(load_); }

private:
    std::vector<std::shared_ptr<const OutputSet>> outs_;
    std::function<std::shared_ptr<const FlowGrid>(const std::shared_ptr<const OutputSet>&)> load_;
};

// (k, P, d) positions, earliest first; P = points per path
struct Paths {
    int64_t k = 0, p = 0;
    int d = 3;
    std::vector<double> x;
    std::vector<double> a;                // (P) the scale factor at each point; a streakline's: when it was released
    std::vector<std::vector<double>> speed;            // per path, per point: km/s
};
Paths path_lines(const Flow& flow, const std::vector<double>& seeds, double a_seed, double a_other,
                 int keep = kPathPoints, Progress* prog = nullptr);
Paths streak_lines(const Flow& flow, const std::vector<double>& seeds, double a_early, double a_late,
                   int releases = kReleases, Progress* prog = nullptr);

// ---- the slice
using Pt = std::array<double, 2>;
using Line = std::vector<Pt>;
// Evenly spaced streamlines of the in-plane velocity over the window (Jobard & Lefer 1997): lines 'count' a side
// apart (d_sep = the window's width / count), each grown both ways from a seed until it leaves the window, the flow
// stalls, it comes within d_sep / 2 of another line or closes on itself; new seeds d_sep to either side of every
// line, then a lattice for what those cannot reach; lines shorter than d_sep dropped. Each line runs with the flow.
// 'dense' (a grid with a density): d_sep follows the mass, in proportion to 1 / sqrt(the density over the window's
// mean), that density smoothed over d_sep / 2 and the factor within kSpacing -- as many lines, closer together where
// the matter is.
struct Streamlines {
    std::vector<Line> lines;
    std::vector<std::vector<double>> across, speed;    // per point: the velocity across the slice, the speed (km/s)
};
constexpr std::array<double, 2> kSpacing{0.4, 2.0};
// 'motion' (km/s) is taken off the velocity; 'within': the part of the window that has lines (empty: all of it);
// 'apart' (Mpc): d_sep itself, 'count' then those along the longer side.
Streamlines even_streamlines(const FlowGrid& g, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi,
                             int count, const FlowGrid* dense = nullptr, const std::array<double, 3>& motion = {0, 0, 0},
                             const std::function<bool(Pt)>& within = {}, double apart = 0);

// what a slice cuts of voids: circles, the periodic images' too; where two overlap, a point is in the one it lies deeper
// in. Or their own shapes, which do not
class SliceVoids {
public:
    SliceVoids(const Spheres& voids, const OutputSet& o, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi);
    struct Cut {
        size_t of = 0;                    // which void
        Pt lo{}, hi{};                    // where it lies in the slice
        double reach = 0;                 // the circle's radius, or that of a circle of its area
        Pt at{};                          // the circle's centre
        double off2 = 0, r2 = 0;          // the slice's distance from the void's centre, the sphere's radius (squared)
    };
    const std::vector<Cut>& cuts() const { return cuts_; }
    int at(Pt p) const;                   // of cuts() (-1: in none)
    std::vector<Frame> frames() const;    // of cuts()

private:
    Spheres voids_;
    std::vector<Cut> cuts_;
    std::vector<shapes::Piece> pieces_;   // of each cut, its own shape: in units of 'unit_' from the window's top left corner
    Pt corner_{};
    double unit_ = 1;
};
std::vector<Pt> seed_points(Pt lo, Pt hi, int count, uint64_t rng_seed = 0);
std::vector<double> lift(const std::vector<Pt>& seeds, int d, int axis, std::array<int, 2> rest, double position);
using Head = std::array<double, 5>;      // x, y, dx, dy, length
Head head(const Line& line);

// count x count seeds placed by mass: drawn in proportion to the density over the window (stratified: each of the
// count^2 equal shares of the mass gets one seed), the same every time; area seeds (seed_points) without a density
std::vector<Pt> mass_seed_points(const FlowGrid& g, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi,
                                 int count, uint64_t rng_seed = 0);

// ---- the particles' own paths: the snapshot files' dark-matter particles (PartType1) that sit on the slice at the
// snapshot shown, found again by their IDs in every snapshot between (each one's combined_NNN.hdf5), the curve between
// two snapshots the cubic in a through both positions with the velocities' dx/da = v / (a^2 H) as its slopes. The
// particles: count^2 of those within half_width of the slice over the window (by mass, as matter is; the same ones
// every time: the smallest of a hash of their IDs), or 'uniform': one in each of count x count equal parts of the window
// that has any, the smallest hash there. Missing snapshot files in between are passed over; both ends must have one.
// Paths earliest first, as path_lines.
struct ParticleSnap {
    std::string file;
    double a = 1;
};
std::string particles_why(const OutputSet& o);   // '' when its snapshot file holds PartType1 coordinates and IDs
Paths particle_paths(const OutputSet& shown, const std::vector<ParticleSnap>& snaps, const theory::Cosmo& c, int axis,
                     std::array<int, 2> rest, double position, double half_width, std::array<double, 2> lo,
                     std::array<double, 2> hi, int count, Progress* prog = nullptr, int64_t chunk = 0,
                     bool uniform = false);

// ---- a request
struct Request {
    std::string mode;                     // stream | path | streak | particles
    std::shared_ptr<const OutputSet> output, other;
    Outputs chain;
    int axis = 2;
    std::array<int, 2> rest{0, 1};
    double position = 0;
    Pt lo{}, hi{};
    int count = 12;
    // how the lines are spread over the map: "mass", "area" (uniformly) or "" (own_seeding of the mode). Path lines'
    // seeds, streaklines' release points, the particles followed, the spacing of streamlines
    std::string seeding;
    double half_width = 0;                // particle paths: the slab's half width in Mpc (0: half a grid cell)
    int64_t resolution = 0;               // the flow grid's cells a side at most (0: settings().flow_n)
    std::optional<Frame> frame;           // streamlines of the velocity in a void's own frame
    Spheres voids;                        // ... inside these voids alone, in each one's own (none: all over the window)
    Progress* progress = nullptr;
};
std::string own_seeding(const std::string& mode);      // path lines and particle paths "mass", the others "area"
struct Result {
    std::string mode;
    std::string seeding;                  // as it was done: "area" also where there is no density to go by
    std::vector<Line> lines;
    std::vector<Head> heads;
    // per line, per point: streamlines the velocity across the slice (km/s), the others the distance from the slice
    // along its axis (Mpc, signed; 3D only); the speed (km/s): of the flow there, of the matter on its path, of a
    // streakline's matter where it lies now
    std::vector<std::vector<double>> across, speed;
    std::vector<double> when;             // per point, the same for every line: Paths::a (streamlines: empty)
    std::optional<std::vector<Pt>> dots;
    std::vector<std::string> grids;
    int snapshots = 1;
    std::vector<std::optional<double>> z;
    std::optional<double> z_other;
    std::optional<double> moved, out_of_plane;
    std::optional<std::array<double, 3>> motion;      // Request::frame's, taken off the velocity (km/s)
    bool own_frames = false;              // ... each of Request::voids its own
    std::string note;                     // cosmology_note of what carried the matter (streamlines: none)
};
Result compute(const Request& req);
// the lines made last, by the caller's key for the request (its files as they are included): kept up to 128 MB, the least
// recently used let go first, all of them by drop_flow_grids
std::shared_ptr<const Result> kept_lines(const std::string& key);
void keep_lines(const std::string& key, std::shared_ptr<const Result> lines);

// ---- for the canvas
std::vector<Pt> to_fractions(const Line& pts, Pt lo, Pt hi);
struct Band {
    double alpha;
    std::vector<std::array<Pt, 2>> segments;   // image fractions
};
std::vector<Band> bands(const std::vector<Line>& lines, const std::string& mode, Pt lo, Pt hi, int n = kBands);
std::vector<Head> head_fractions(const std::vector<Head>& heads, Pt lo, Pt hi);

}  // namespace lamina::explore::flow
