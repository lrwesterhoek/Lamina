// The 3D view's volume, its Qt-free part (tests/reference/gui/volume3d.py and the data side of volume_gl.py): the map's field
// over the window averaged down to at most 'detail' cells a side (128^3 .. 1024^3), quantised to 256 levels, a
// transfer function giving each level a colour and an opacity, the empty-space blocks and the half cube the GPU's
// ray-march uses, and the slice-stack geometry the QPainter fallback composites.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "explore_data.h"
#include "view3d.h"

namespace lamina::explore::vol {

using view3d::V3;

inline constexpr std::array<int, 4> kDetails{128, 256, 512, 1024};
inline constexpr int kDefaultDetail = 256;
inline constexpr int kCoarseMax = 160;       // the copy drawn while turning: at most this many cells a side
inline constexpr int kLevels = 256;          // level 0: no value (NaN), transparent; 1..255 the range
inline constexpr int kRefCells = 128;        // opacity: that of a cell 1/kRefCells of the window's longest side thick
inline constexpr double kOpacityMin = 0.003, kOpacityMax = 1.0;
inline constexpr double kDefaultOpacity = 0.3;
inline constexpr double kDefaultGamma = 1.6;
inline constexpr int64_t kVolumeCacheBytes = int64_t(6e8);
inline constexpr int64_t kPreparedBytes = int64_t(2.5e9);
inline constexpr double kBytesPerCell = 10.0;
inline constexpr int kBlock = 4;             // the GPU's empty-space blocks: B^3 cells
inline constexpr int kMipFrom = 64;          // a cube this large a side also gets its half for turning

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

// what a long step reports and how it is stopped: 'done' of 'total', 'stage' a word ('averaging', 'colouring')
struct Progress {
    std::atomic<int64_t> done{0}, total{0};
    std::atomic<bool> cancel{false};
    std::mutex lock;
    std::string stage;
    void set_stage(const std::string& s) {
        std::lock_guard<std::mutex> l(lock);
        stage = s;
    }
    std::string get_stage() {
        std::lock_guard<std::mutex> l(lock);
        return stage;
    }
};

int workers();                               // threads per pass: max(2, min(8, cores - 2)); in work ahead (BackgroundWork) fewer
// fn(i) for i in 0..n-1 on worker threads; Cancelled when progress->cancel or the calling thread's cancel flag (cancel.h)
// is set; the first error rethrown
void parallel_for(int64_t n, const std::function<void(int64_t)>& fn, Progress* progress = nullptr, bool count = false);

// ---- averaging the grid down
std::vector<int64_t> block_edges(int64_t count, int64_t m);          // np.round(np.linspace(0, count, m + 1))
std::vector<std::string> mass_sources(const OutputSet& o, const std::string& name);
std::vector<std::string> sources(const OutputSet& o, const std::string& name);
std::array<int64_t, 3> window_shape(const OutputSet& o, const V3& lo, const V3& hi, int detail);
double need_bytes(const std::array<int64_t, 3>& shape);
std::shared_ptr<const OutputSet> coarse_for_volume(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                   const V3& lo, const V3& hi, int detail);

// an averaged window: 'values' C order (m0, m1, m2), float32 (it may alias the cube cache's own bytes)
struct Average {
    std::shared_ptr<const void> owner;
    const float* values = nullptr;
    std::array<int64_t, 3> shape{0, 0, 0};
    V3 lo{0, 0, 0}, hi{0, 0, 0};             // the window snapped to whole cells (Mpc)
    std::array<int64_t, 3> cells{0, 0, 0};   // its fine cells a side
    std::string key;                         // '' when a file is missing (not cached)
    int64_t size() const { return shape[0] * shape[1] * shape[2]; }
};
// choice 48: a field computed from the velocity (the run stored no grid of it, or 'gradient' asks for the mean field:
// OutputSet::from_velocity) is averaged from its whole grid computed in memory, where the free memory allows
bool computed_field(const OutputSet& o, const std::string& name, const std::string& gradient = "stored");
double computed_bytes(const OutputSet& o, const std::string& name);
// the computed field's whole grid kept from the last 3D view of it (its memory is not asked for again)
bool computed_kept(const OutputSet& o, const std::string& name, const std::string& component);
std::string computed_why_not(const OutputSet& o, const std::string& name, const std::string& component,
                             const std::string& gradient = "stored");         // '' when it can be shown
double computed_freed();                     // the bytes given back before the next one is computed: the last one's, a running one's
int64_t drop_computed();                     // forget the last computed grid; the bytes freed (drop_volumes does too)
std::string volume_key(const OutputSet& o, const std::string& name, const std::string& component,
                       const view3d::CellWindow& w, int detail, const std::string& gradient = "stored");
Average average_window(const std::shared_ptr<const OutputSet>& o, const std::string& name, const std::string& component,
                       const V3& lo, const V3& hi, int detail = kDefaultDetail, Progress* progress = nullptr,
                       const std::string& gradient = "stored");
// what averaging this window reads from files, bytes: 0 when it is kept, or its grid is in memory; infinite for a field that
// is computed from the velocity first
double read_bytes(const std::shared_ptr<const OutputSet>& o, const std::string& name, const std::string& component,
                  const V3& lo, const V3& hi, int detail, const std::string& gradient = "stored");
// The coarse copy to show such a volume from first, while its own average is made: the smallest there is; null: none. (Not
// the same numbers: the copies hold block means, and the length of a mean is not the mean of the lengths)
std::shared_ptr<const OutputSet> first_look(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                            const std::string& gradient, std::vector<int> levels);
int64_t drop_volumes();                      // forget the averaged and prepared cubes; the bytes freed
void cap_volumes(bool on);                   // a job runs: none kept
bool volumes_capped();

// the cube averaged over blocks to at most 'most' cells a side and at least halved (nullopt under 32 a side)
std::optional<std::vector<float>> shrink(const float* v, const std::array<int64_t, 3>& shape, int most,
                                         std::array<int64_t, 3>& out_shape, Progress* progress = nullptr);

// ---- levels
// the values on the map's scale: log10 of the positive ones (the rest at 'floor'), NaN kept; float32 as numpy
void scaled_into(const float* v, int64_t n, bool log, float floor, float* out);
// the scaled values' range and the log floor (the smallest positive value; 1 when none)
std::pair<std::pair<double, double>, double> value_range(const float* v, const std::array<int64_t, 3>& shape, bool log,
                                                         Progress* progress = nullptr);
// scaled values -> levels: 0 for NaN, 1..255 over qrange (quantize / _quantize_into, float32 as numpy does it)
void quantize_into(float* s, int64_t n, std::pair<double, double> qrange, uint8_t* out);
std::vector<double> level_values(std::pair<double, double> qrange);  // level 0: -inf
double percentile_level(const std::vector<int64_t>& counts, const std::vector<double>& levels, double pct);

struct Prepared {
    std::shared_ptr<const std::vector<uint8_t>> q;   // levels, C order
    std::array<int64_t, 3> shape{0, 0, 0};
    std::shared_ptr<const std::vector<uint8_t>> coarse;   // the copy drawn while turning (CPU), or null
    std::array<int64_t, 3> coarse_shape{0, 0, 0};
    std::pair<double, double> qrange{0, 1};
    std::vector<double> levels;              // each level's scaled value
    bool fitted = false;                     // ... not evenly spaced: closer together where most cells lie
    std::vector<int64_t> counts;
    std::vector<int64_t> spread;             // the cells by value, finer than the levels: share_above
    V3 lo{0, 0, 0}, hi{0, 0, 0};
    std::array<int64_t, 3> cells{0, 0, 0};
    bool log = false;
    std::string key;
    mutable std::shared_ptr<const std::vector<double>> slopes;     // level_slopes, once
    int64_t bytes() const;
};
// 'fitted': a linear scale's levels follow the values where a few extreme ones would leave the rest a level or two (a
// stream count of 1 to 30,000)
std::shared_ptr<const Prepared> prepare(const Average& avg, bool log, Progress* progress = nullptr, bool fitted = false);
// the volume of this window when it is kept (null: it is not); nothing is read for it
std::shared_ptr<const Prepared> prepared_hit(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                             const std::string& component, const V3& lo, const V3& hi, int detail, bool log,
                                             const std::string& gradient = "stored", bool fitted = false);

// ---- the transfer function
double opacity_curve(double t, double gamma = kDefaultGamma);
std::vector<double> level_slopes(const Prepared& p, const std::vector<uint8_t>* region = nullptr);
std::optional<std::vector<uint8_t>> basin(const Prepared& p, const V3& centre, double top);
struct Shell {                               // contours.shell_spec: a shell at 'value' on the map's scale
    double value = 0;
    int r = 0, g = 0, b = 0;
    double opacity = 0, half = 0;
};
std::pair<std::vector<double>, std::vector<std::array<double, 3>>> shell_weights(const std::vector<double>& levels,
                                                                                 const std::vector<Shell>& shells,
                                                                                 bool symmetric = false);
std::shared_ptr<const Prepared> shells_within(const std::shared_ptr<const Prepared>& p, const std::vector<uint8_t>& region,
                                              const std::vector<Shell>& shells, bool symmetric = false);
// each level's premultiplied RGBA, 16 bits a channel (QImage::Format_RGBA64_Premultiplied's order); 'colours' the
// map's 256 colours (r, g, b 0..255). 'exponent': the opacity raised to the path through a sample over the
// reference thickness (1: the table holds a reference cell's opacity, the shader corrects each sample)
std::vector<std::array<uint16_t, 4>> transfer(const std::vector<double>& levels, double lo, double hi, double opacity,
                                              double exponent, const std::vector<std::array<uint8_t, 3>>& colours,
                                              bool symmetric = false, double gamma = kDefaultGamma,
                                              const std::vector<Shell>& shells = {});
std::pair<double, double> default_range(const Prepared& p, const std::string& name, bool symmetric = false);
double visible_fraction(const Prepared& p, double lo, bool symmetric = false);
// the share of the volume's cells with a value above lo (symmetric: |value|), from Prepared::spread; a cell at lo itself,
// which the transfer function leaves clear, is not above it
double share_above(const Prepared& p, double lo, bool symmetric = false);
std::pair<int, int> clear_levels(const std::vector<std::array<uint16_t, 4>>& lut);

// ---- the GPU's side
// per block of B^3 cells (each widened by a cell along every axis): its levels' max and smallest non-zero (0, 0 when
// it holds only level 0), (nb0, nb1, nb2, 2) uint8
std::vector<uint8_t> occupancy(const uint8_t* q, const std::array<int64_t, 3>& shape, std::array<int64_t, 3>& nb,
                               int B = kBlock);
std::array<int64_t, 3> mip_shape(const std::array<int64_t, 3>& shape);
// the cube's half: the mean value over 2^3 blocks in value space (a log scale's levels as 10^level), re-quantised
std::vector<uint8_t> mip_levels(const Prepared& p, Progress* progress = nullptr);
// the camera in the cube's cell units for the shader: view point (x, y) on the target plane = q0 + x qx + y qy
struct Geometry {
    V3 q0, qx, qy, eye{0, 0, 0}, dir{0, 0, 0};
    bool persp = false;
};
Geometry geometry(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape);

// ---- the ray-march (choice 46; volume_rhi's shader, and raymarch_cpu its reference with the same float32 steps)
// each ray samples the cube once per smallest cell length (in Mpc) along its own path, the level interpolated
// trilinearly and only then coloured; a sample's opacity is 1 - (1 - a)^(step / reference thickness), 'a' a
// reference cell's opacity (kRefCells): the picture's opacity follows each ray's true path, at any detail and angle
inline constexpr double kDoneAlpha = 1.0 - 1.0 / 1024;    // a ray ends once this opaque
struct MarchTable {                          // per level: straight colour (0..1) and a reference cell's opacity
    std::vector<std::array<float, 4>> rgba;
    int c0 = 256, c1 = 256;                  // the longest run of transparent levels (1..255): blocks within skip
};
MarchTable march_table(const std::vector<double>& levels, double lo, double hi, double opacity,
                       const std::vector<std::array<uint8_t, 3>>& colours, bool symmetric = false,
                       double gamma = kDefaultGamma, const std::vector<Shell>& shells = {});
// Contour shells as surfaces (Luuk's choice 49): where a ray crosses a shell's value between two samples, the place
// found by bisection on the trilinear field, drawn there once in the shell's colour at its opacity, lit by the
// field's gradient (0.35 + 0.65 |n . ray|); in a close-up only inside the void's basin (choice 50): a block mask
inline constexpr int kMaxSurfaces = 8;       // values crossed (a |value| shell is two)
inline constexpr int kBisect = 6;            // bisection steps on a crossing
struct Surface {
    float level = 0;                         // the value as a level position (the march's interpolated level)
    float rgb[3] = {1, 1, 1};                // straight colour, 0..1
    float alpha = 0.4f;                      // opacity of one crossing
};
struct Surfaces {
    std::vector<Surface> list;
    std::vector<uint8_t> region;             // the basin's blocks (nb, C order; empty: everywhere)
    std::array<int64_t, 3> region_nb{0, 0, 0};
    double region_f = 0;                     // full-cube cells per region block
    std::array<int64_t, 3> full_shape{0, 0, 0};
    std::string key;                         // what they are (pictures' keys)
};
// a value on the levels' scale (levels[1..255] ascending) as a fractional level position; nullopt outside them
std::optional<float> level_position(const std::vector<double>& levels, double value);
// the basin's blocks (basin()'s region before its cells): the block side f (cells) and nb blocks. The blocks joined
// to the centre's whose cells all lie below 'bound' (above it with 'above': a maximum's basin, choice 51), grown by
// one block; top_level: the last level below the bound (above: the first level above it)
struct BasinBlocks {
    std::vector<uint8_t> region;
    std::array<int64_t, 3> nb{0, 0, 0};
    int64_t f = 1;
    int top_level = 0;
    bool open = false;                       // before the last block: it reached a face of the cube (not closed)
};
// per block of the basin's grid its highest level (a cell with no value: 255), with 'above' its lowest (no value: 0):
// what a flood needs, kept by a caller that floods again as the bound moves
struct BlockLevels {
    std::vector<uint8_t> v;
    std::array<int64_t, 3> nb{0, 0, 0};
    int64_t f = 1;
    bool above = false;
};
BlockLevels block_levels(const Prepared& p, bool above = false);
std::optional<BasinBlocks> basin_blocks(const Prepared& p, const V3& centre, double bound, bool above = false,
                                        const BlockLevels* blocks = nullptr);
// a close-up's void: the lowest value (the levels' scale; the highest with 'above') within kVoidEdgeShare of its
// smallest radius 'radius' (Mpc) of its centre, at least a cell (explore_3d.py _3d_void_floor); nullopt when the
// centre is outside the cube or no cell there has a value
inline constexpr double kVoidEdgeShare = 0.3;
std::optional<double> void_edge(const Prepared& p, const V3& centre, double radius, bool above = false);

struct MarchParams {
    Geometry g;                              // in the marched cube's cell units
    std::array<int64_t, 3> shape{0, 0, 0}, nb{0, 0, 0};
    int B = kBlock;
    V3 cell{1, 1, 1};                        // Mpc per cell along each axis
    double step = 1, k = 1;                  // Mpc between samples; step / reference thickness
    double pxs[2] = {1, 1};                  // the view's pixels per picture pixel
    double done = kDoneAlpha;
    int c0 = 256, c1 = 256;
    bool masked = false;                     // the cube has level 0 (no value): renormalised over the cells with one
    bool shade = false, jitter = false;      // choice 47: gradient lighting; start offsets per pixel (hash)
    std::vector<Surface> surfaces;           // choice 49 (at most kMaxSurfaces)
    double region_f = 0;                     // the marched cube's cells per region block (0: no region)
    std::array<int64_t, 3> region_nb{0, 0, 0};
    bool debug = false;                      // the picture holds counts (crossings found, left out by the region,
                                             // samples mod 256) / 255 and alpha 1, not colours (LAMINA_MARCH_DEBUG)
};
MarchParams march_params(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape,
                         int width, int height, const MarchTable& table, bool masked, bool shade = false,
                         bool jitter = false, const Surfaces* surfaces = nullptr);
uint32_t march_hash(uint32_t x, uint32_t y);
// the picture (height x width x 4 floats, premultiplied, row 0 the top) the shader draws; 'occ' = occupancy(q, shape)
std::vector<float> raymarch_cpu(const uint8_t* q, const std::vector<uint8_t>& occ, const MarchTable& table,
                                const MarchParams& p, int width, int height, Progress* progress = nullptr,
                                const std::vector<uint8_t>* region = nullptr);

// ---- the slices on the screen (the QPainter fallback)
std::pair<int, V3> slice_axis(const view3d::Camera& cam, const V3& lo, const V3& hi,
                              const std::optional<std::array<int64_t, 3>>& shape = std::nullopt);
struct SlicePart {
    int axis = 0, sign = 1;
    std::vector<int64_t> order;
    std::vector<view3d::T9> transforms;      // per slice index
    std::array<int, 2> size{0, 0};           // the slice image's (width, height)
    std::optional<std::pair<int64_t, double>> first;
};
struct SlicePlan {
    int axis = 0;
    bool perspective = false;
    double exponent = 1;
    std::vector<SlicePart> parts;
    std::vector<int64_t> order;
    std::vector<view3d::T9> transforms;
    std::array<int, 2> size{0, 0};
    std::array<V3, 4> view{};                // perspective: (corner, x step, y step, eye) in cell units
    std::array<int, 2> screen{0, 0};
};
SlicePlan slice_plan(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape);
std::vector<int8_t> part_ids(const SlicePlan& plan, int width, int height);   // empty: orthographic
inline int part_id(const SlicePart& p) { return 2 * p.axis + (p.sign < 0 ? 1 : 0); }
// the slice image k across axis a of a C-order level cube: rows along the first remaining axis
void slice_image(const uint8_t* q, const std::array<int64_t, 3>& shape, int a, int64_t k, uint8_t* out);

}  // namespace lamina::explore::vol
