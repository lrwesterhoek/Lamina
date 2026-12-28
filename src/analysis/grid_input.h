// Finding and reading the density (and the other fields the extrema need) of one output: a grid set
// '<dir>/<prefix>.*' written by the programs (a TNG snapshot folder's ps_output / output, or a launcher run with its
// '<prefix>.gui.json'), or a slice stack folder (stack.json). Optionally averaged over k^3 blocks while it is read, so a
// grid too large for memory (a 4096^3 stack) is never held whole.
#pragma once
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "grid.h"
#include "util.h"
#include "voids.h"

namespace lamina {

struct OutputInput {
    std::string kind;                 // "grids" or "stack"
    std::string root;                 // grids: '<dir>/<prefix>' (no trailing dot); stack: the folder
    std::string density_path;         // the density file
    std::vector<int64_t> stamp;       // (size, mtime_ns) of the density file, taken before it is read
    int dim = 3;
    int64_t n = 0;                    // cells along each axis of the stored grid
    int bytes = 4;                    // 4 (float32) or 8 (float64) per value
    Frame frame;                      // of the stored grid (cell, lower corner, periodic)
    bool box_known = false;           // false: no box found, the frame is in cells (cell_mpc = 1)
    double full_box_mpc = 0.0;        // the simulation box the grid is part of (the grid's own box when not known)
    double rho_bar = 0.0;             // 1e10 Msun / Mpc^3 from the snapshot header (0: unknown)
    double redshift = std::nan("");   // from the snapshot header (NaN: unknown)
    std::string sim, snap, method, prefix;   // the TNG layout's names, where the path follows it
    std::string field_path(const std::string& field) const;   // '' when the output has no such grid
    // stacks: the geometry
    std::string stack_axis;           // "x" | "y" | "z": the slice normal
    int64_t slices = 0, nv = 0, nu = 0;
};

// Options that override what is found on disk.
struct InputOverrides {
    std::optional<double> box_mpc;               // a cubic box from 0 to this
    std::optional<std::vector<double>> region;   // x0 x1 y0 y1 [z0 z1] in Mpc
    std::optional<bool> periodic;
    std::optional<int> dim;
    std::string estimator;                       // "ps" | "dtfe" for a snapshot folder ('' = PS-DTFE when present)
};

// Resolve a path (output root, grid file, snapshot folder or stack folder). Throws std::runtime_error with a one-line
// reason when it is none of them.
OutputInput find_output(const std::string& path, const InputOverrides& ov);

// The snapshots on disk a grid set may be made from, the likeliest first: the file its run read (its .gui.json), then the
// merged one beside the grids
std::vector<std::string> snapshot_files(const OutputInput& in);

// The density in rho/rho_bar, float32, averaged over k^3 blocks (k = 1: as stored). A physical-units grid is divided
// by the header's rho_bar, as FieldSet.density(units='mean'). 'copies': off a coarse copy ('lamina coarse') whose cells fit
// the blocks where there is one: the same means to float32's rounding, 0.5 GB read for the 275 GB of 4096^3
Grid<float> read_density(const OutputInput& in, int k, bool copies = false);

// read_density(in, 1)'s values one plane at a time, by any number of threads at once and without the rest of the grid: a
// cubic 3D grid set. What the stored values are divided by (read_density's rule: every 997th of all of them) is taken from
// eight planes to begin with and checked by settled() against all: false where it was another (then used from there on: read
// the planes again), and it throws as read_density where there is none. Call it once every plane was read.
class DensityPlanes {
public:
    explicit DensityPlanes(const OutputInput& in);
    ~DensityPlanes();
    DensityPlanes(const DensityPlanes&) = delete;
    DensityPlanes& operator=(const DensityPlanes&) = delete;
    int64_t n() const { return n_; }
    void read(int64_t plane, float* out);        // n x n values
    bool settled();

private:
    std::string path_;
    int fd_ = -1, bytes_ = 4;
    int64_t n_ = 0;
    double rho_bar_ = 0.0, scale_ = 1.0;
    std::vector<double> sum_;                    // of each plane's samples
};

// The mean density (rho/rho_bar) along the first axis over the planes i0 .. i1 - 1 (periodic), n x n: the map of a slab,
// read without the rest of the grid. 3D grid sets only.
std::vector<float> read_density_slab(const OutputInput& in, int64_t i0, int64_t i1);

// Another field's grid averaged over k^3 blocks: 'divergence' (the velocity divergence) or 'streams' with
// 'hidden_streams' (for the single-stream regions: a block is single-stream only where all its cells are). Empty
// grid (n0 = 0) when the output has none.
// ('from': another grid file of the output's cells holding the field)
Grid<float> read_field(const OutputInput& in, const std::string& field, int k, const std::string& from = "");

// The velocity in peculiar km/s (FieldSet.load: a float32 grid times the float32 factor a^0.5 in float32), averaged
// over k^3 blocks; n = 0 when the output has none. Needs the redshift.
VecGrid read_velocity(const OutputInput& in, int k);

// The single-stream fraction of each k^3 block (k = 1: 1 single-stream, 0 not; io.single_stream_mask: |streams - 1|
// <= 1e-3 in float32 and bit 1 of hidden_streams clear). Empty grid when the output has no stream count.
Grid<float> read_single_fraction(const OutputInput& in, int k);

// The stream count itself, averaged over k^3 blocks (a cell's value is its volume-weighted mean count: 1 + 2 f where a
// share f of the cell is a three-stream fold). Empty grid when the output has none, or is a slice stack.
Grid<float> read_stream_count(const OutputInput& in, int k);

}  // namespace lamina
