// The tessellation cache's partition sets (dtfelib / grids.cached_partition_sets): which split of a snapshot is cached.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace lamina {

// What the binary's cache lookup matches of a tessellation's descriptor (cache_key_lines.h cacheMatchKey, KEEP IN STEP):
// the descriptor without its 'padding=' line where a 'lagPadding=' line is in force. A Lagrangian-padded partition is the
// same tessellation whatever the Eulerian '--padding' (a padding-50 stack's and a padding-5 zoom's), so its twins are
// one cached partition: the binary loads either, and the lists below count it once.
std::string cache_match_key(const std::string& desc);

// The partition split (nx, ny, nz) of the periodic 3D tessellations of 'combined' (with the Lagrangian input 'ics',
// '' = any) in the cache folder 'cache': the split with the largest share of its partitions cached, then the most;
// nullopt when none is (tool_stack's choice for a stack's exact runs, explore_zoom's for an exact zoom). real_bytes 4 or
// 8: only the tessellations of that build's precision (the descriptor's 'real='; 0 = any).
std::optional<std::array<int, 3>> cached_split(const std::string& cache, const std::string& combined, const std::string& ics,
                                               int real_bytes = 0);

// ---- grids.py's reading of the tessellation cache without the binary (the query server's Source line, the exact
// zoom's estimate)

// What a query server on this snapshot would take (grids.server_cost): its particles, one whole tessellation's memory,
// the budget (0.6 of the RAM), whether it must be split into partitions on disk, and that cache's size. nullopt when
// the snapshot's header cannot be read. ram_bytes 0: this machine's.
// cache_gb is the .tess files alone (what an exact zoom writes); flat_gb what the .flat compact copies add (Point values).
struct ServerCost {
    int64_t particles = 0;
    double single_gb = 0, budget_gb = 0, cache_gb = 0, flat_gb = 0;
    bool split = false;
};
std::optional<ServerCost> server_cost(const std::string& snapshot, bool phase_space = true, double ram_bytes = 0);

// A tessellation's size on disk: bytes per vertex of a .tess file and of its .flat copy (TNG300-3 z=0 as a 5^3 split,
// 16 Dec build: 49.7 GB of .tess and 59.6 GB of .flat for about 350 M vertices). The vertices per particle a split
// holds: each partition is padded by lag_pad mean particle spacings on every side (PS-DTFE --ps-lagrangian-padding,
// default 8), so 1 + 2 lag_pad p / n^(1/3) per axis (1.44 for that split); kSplitCopies when the split is not known yet
// (the binary picks it from the memory, keeping each partition's share about the same, so the factor stays near 1.4-1.5).
inline constexpr double kTessBytesPerVertex = 145.0, kFlatBytesPerVertex = 170.0, kSplitCopies = 1.5,
                        kWholeCopies = 1.73;
double split_copies(int64_t particles, const std::array<int, 3>& part, double lag_pad = 8.0);
double machine_ram_bytes();

// One cached partition of a split (grids.cached_partition_sets): its tessellation, its occupancy map ('' = none), size,
// region (6 numbers: lo, hi per axis as the descriptor lists them) and periodicity. A partition cached twice (twins,
// cache_match_key) is listed once, the first by name; real_bytes as cached_split's.
struct CachedPartition {
    std::string tess, occ;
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

// grids.tessellation_state: the most complete split (or one whole tessellation: split empty) of this snapshot there
struct TessState {
    std::vector<int> split;
    int64_t parts = 0, built = 0, flat = 0;
    uint64_t bytes = 0;
    bool complete = false, ready = false;
};
TessState tessellation_state(const std::string& cache, const std::string& snapshot, const std::string& lagrangian = "",
                             std::optional<bool> periodic = std::nullopt, bool phase_space = true);

// grids.globals_recorded: the snapshot's particle-derived globals are recorded there (a window run whose partitions
// are all cached then never reads the snapshot)
bool globals_recorded(const std::string& cache, const std::string& snapshot, const std::string& lagrangian = "");

// the placed lattice of a '--ps-elements' run of this snapshot kept there (ps_lattice_cache.h): its size in bytes; a
// lattice run with the same inputs reads it instead of the snapshot (the binary checks the whole key, this is a guess
// for the estimate: the snapshot, the initial conditions when given, and the sites from the IDs or not)
std::optional<uint64_t> lattice_cached(const std::string& cache, const std::string& snapshot, const std::string& lagrangian,
                                       bool ids);

// a partition's 64^3 occupancy map (grids.read_occupancy): its vertices and the buckets its streams reach ([i][j][k])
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
