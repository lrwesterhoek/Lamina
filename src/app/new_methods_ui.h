// The words of the PS-DTFE cells and per-stream rows on the Grids tab's own-file page (job_tabs_build.cc), with the
// values each choice stands for (jobs.h CustomSpec; docs/running.md).
#pragma once

namespace lamina::app::newmethods {

struct Choice {
    const char *text, *data, *tip;
};

inline constexpr Choice kCells[] = {
    {"Delaunay tetrahedra", "delaunay", ""},
    {"Curved cells (lattice start)", "quadratic",
     "More accurate at the same number of particles"},
};
inline constexpr Choice kStraightCells = {"Straight cells (lattice start)", "lattice-linear", ""};   // in the menu of a job that has them

inline constexpr const char* kSubdivideSuffix = " sub-cubes per spacing";

inline constexpr Choice kSites[] = {
    {"from the initial positions", "positions", "The initial positions must lie close to the lattice sites"},
    {"from the ParticleIDs", "ids", "IDs in N-GenIC or monofonIC order"},
    {"from the ParticleIDs, in tiles", "ids_auto", "IDs that run tile by tile (2LPTic, CAMELS)"},
};

inline constexpr const char* kStreamsText = "Write each cell's streams";
inline constexpr const char* kStreamsTip = "Each stream's density, velocity and share; the files are large";
inline constexpr const char* kCapSuffix = " streams a cell at most";
inline constexpr const char* kCapTip = "The last one holds the rest";

inline constexpr const char* kFlatText = "Thicken flat tetrahedra instead of dropping them";

}  // namespace lamina::app::newmethods
