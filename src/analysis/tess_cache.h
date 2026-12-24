// The tessellation cache's partition sets (dtfelib / grids.cached_partition_sets): which split of a snapshot is cached.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "../memory_budget.h"

namespace lamina {

// the folder for tessellations in 'dir' (beside the data, or on a scratch disk); the older name where only that is there
std::string tessellation_folder(const std::string& dir);
// where one may be kept in 'dir': that folder, then the older name's where both are there
std::vector<std::string> kept_tessellation_folders(const std::string& dir);

// What the binary's cache lookup matches of a tessellation's descriptor (cache_key_lines.h cacheMatchKey, KEEP IN STEP):
// the descriptor without its 'padding=' line where a 'lagPadding=' line is in force. A Lagrangian-padded partition is the
// same tessellation whatever the Eulerian '--padding' (a padding-50 stack's and a padding-5 zoom's), so its twins are
// one cached partition: the binary loads either, and the lists below count it once. A phase-space tessellation that is
// not split ('partition=0') is the same with '1,1,1,' there and without.
std::string cache_match_key(const std::string& desc);

// The partition split (nx, ny, nz) of the periodic 3D tessellations of 'combined' (with the Lagrangian input 'ics',
// '' = any) in the cache folder 'cache': the split with the largest share of its partitions cached, then the most;
// nullopt when none is (tool_stack's choice for a stack's exact runs, explore_zoom's for an exact zoom). A partition
// counts by its .tess file or by a .flat copy that such a run can read (format 3). real_bytes 4 or
// 8: only the tessellations of that build's precision (the descriptor's 'real='; 0 = any).
std::optional<std::array<int, 3>> cached_split(const std::string& cache, const std::string& combined, const std::string& ics,
                                               int real_bytes = 0);

// ---- grids.py's reading of the tessellation cache without the binary (the query server's line, the exact
// zoom's estimate)

// A snapshot's particles, from its header (nullopt: unreadable).
std::optional<int64_t> snapshot_particles(const std::string& snapshot);

// Whether a split tessellation's partitions are kept as compact copies alone, made without their .tess files: those of a
// periodic 3D PS-DTFE one (ps_flat_partition.h psFlatServeWanted; LAMINA_FLAT_PARTITION=0 makes the .tess files as well).
bool compact_alone(bool phase_space, bool periodic, int dim);

// What a query server on this snapshot would take, as its program reckons (auto_tune.cc autoTuneServe): its particles, one
// whole tessellation's memory, the budget (memory_budget.h), whether it must be split into partitions on disk, and that cache's size. nullopt when
// the snapshot's header cannot be read. ram_bytes 0: this computer's and what is free on it.
// cache_gb is the .tess files alone (what an exact zoom writes); flat_gb the .flat compact copies (Point values).
struct ServerCost {
    int64_t particles = 0;
    double single_gb = 0, budget_gb = 0, cache_gb = 0, flat_gb = 0;
    bool split = false;
    // on disk: the one file of a tessellation kept whole, or a split's partitions: their .tess files, with (flat) the
    // compact copies, which may be all there is (alone)
    double disk_bytes(bool flat, bool alone) const {
        return (flat && split ? (alone ? 0 : cache_gb) + flat_gb : cache_gb) * gb::kDisk;
    }
};
std::optional<ServerCost> server_cost(const std::string& snapshot, bool phase_space = true, double ram_bytes = 0);

// A tessellation's size on disk: bytes per vertex of a .tess file and of its .flat copy (TNG300-3 z=0 as a 5^3 split,
// 16 Dec build: 49.7 GB of .tess and 59.6 GB of .flat for about 350 M vertices). The vertices per particle a split
// holds: each partition is padded by lag_pad mean particle spacings on every side (PS-DTFE --ps-lagrangian-padding,
// default 8), so 1 + 2 lag_pad p / n^(1/3) per axis (1.44 for that split); kSplitCopies when the split is not known yet
// (the binary picks it from the memory, keeping each partition's share about the same, so the factor stays near 1.4-1.5).
inline constexpr double kTessBytesPerVertex = 145.0, kFlatBytesPerVertex = 170.0, kSplitCopies = 1.5,
                        kWholeCopies = 1.73;
// of a PS tessellation loaded whole from its cache
inline constexpr double kMemoryBytesPerVertex = memory_budget::kPSVertexBytes + memory_budget::kBuildBytes;
double split_copies(int64_t particles, const std::array<int, 3>& part, double lag_pad = 8.0);


// One cached partition of a split (grids.cached_partition_sets): its tessellation (or, flat, the flat mesh that is there
// without one), the file with its occupancy map ('' = none), size, region (6 numbers: lo, hi per axis as the descriptor
// lists them) and periodicity. A partition cached twice (twins, cache_match_key) is listed once, the first by name;
// real_bytes as cached_split's.
struct CachedPartition {
    std::string tess, occ;
    bool flat = false;
    uint64_t bytes = 0;
    std::vector<double> region;
    bool periodic = true;
};
// by the split (nx, ny, nz; two numbers in 2D)
std::map<std::vector<int>, std::vector<CachedPartition>> cached_partition_sets(const std::string& cache,
                                                                              const std::string& snapshot,
                                                                              const std::string& lagrangian = "",
                                                                              std::optional<bool> periodic = std::nullopt,
                                                                              int real_bytes = 0);

// What a query server or an exact zoom builds its tessellation from. The functions that take one count only what that run
// loads; the others count every tessellation of the snapshot (grids.py).
struct TessRun {
    std::string snapshot, lagrangian;        // ('' = no '--ps-lagrangian-input')
    int input_type = 105;
    double mpc_unit = 1000;                  // (the Makefile's MPC_UNIT without '--mpc-unit')
    bool periodic = true;
    std::vector<double> box;                 // '--box' (the file's unit); empty: the header's
    int real_bytes = 4;
    bool phase_space = true;
    int dim = 3;
};
std::map<std::vector<int>, std::vector<CachedPartition>> cached_partition_sets(const std::string& cache, const TessRun& run);
// the size of the one that is not split (0: none)
uint64_t cached_whole(const std::string& cache, const TessRun& run);

// grids.tessellation_state: the most complete split (or one whole tessellation: split empty) of this snapshot there
struct TessState {
    std::vector<int> split;
    int64_t parts = 0, built = 0, flat = 0;
    uint64_t bytes = 0;
    bool complete = false, ready = false;
};
TessState tessellation_state(const std::string& cache, const std::string& snapshot, const std::string& lagrangian = "",
                             std::optional<bool> periodic = std::nullopt, bool phase_space = true);
TessState tessellation_state(const std::string& cache, const TessRun& run);

// grids.globals_recorded: the snapshot's particle-derived globals are recorded there (a window run whose partitions
// are all cached then never reads the snapshot)
bool globals_recorded(const std::string& cache, const std::string& snapshot, const std::string& lagrangian = "");

// the placed lattice of a '--ps-elements' run of this snapshot kept there (ps_lattice_cache.h): its size in bytes; a
// lattice run with the same inputs reads it instead of the snapshot (the binary checks the whole key, this is a guess
// for the estimate: the snapshot, the initial conditions when given, the sites from the IDs or not, and of the smooth
// sheet its sites a spacing, 0 = another lattice, and '--ps-starts-as-given')
std::optional<uint64_t> lattice_cached(const std::string& cache, const std::string& snapshot, const std::string& lagrangian,
                                       bool ids, double smooth_sites, bool starts_as_given);

// a partition's 64^3 occupancy map (grids.read_occupancy), from its '.occ' file or its flat mesh: its vertices and the
// buckets its streams reach ([i][j][k])
inline constexpr int kOccN = 64;
struct Occupancy {
    uint64_t vertices = 0;
    std::vector<bool> bits;                  // kOccN^3, index (i * kOccN + j) * kOccN + k
};
std::optional<Occupancy> read_occupancy(const std::string& path);
// does it reach the window (per axis lo, hi in Mpc)? The binary's test: the window's buckets widened by one each side
bool occupancy_touches(const std::vector<bool>& bits, const std::vector<double>& region, bool periodic,
                       const std::array<std::array<double, 2>, 3>& window);

}  // namespace lamina
