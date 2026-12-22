// The Grids tab's PS-DTFE cells and per-stream values on a file of one's own (the Qt app, 20 Dec): the rows' words,
// in one place for the tab (job_tabs_build.cc) and the reference the tabs test patches (tests/_reference_patches.py
// NEW_METHODS, which must say the same). The options: PS-DTFE '--ps-elements', '--ps-subdivide', '--ps-lattice-ids',
// '--ps-lattice-tiles auto', '--ps-cell-streams', '--ps-flat-tets' (docs/running.md).
#pragma once

namespace lamina::app::newmethods {

struct Choice {
    const char *text, *data, *tip;
};

inline constexpr Choice kCells[] = {
    {"Delaunay tetrahedra (any start)", "delaunay",
     "The particles' Delaunay tetrahedra in Lagrangian space: any start, a glass such as TNG's too (the default)"},
    {"Curved cells on the particle lattice", "quadratic",
     "Tri-quadratic cells through 27 particles of a cubic-lattice start, cut into straight tetrahedra: as accurate as "
     "straight cells on 2 to 3 times the particles. The start must be a lattice, which TNG's is not (see Lattice twin)"},
    {"Straight cells on the particle lattice", "lattice-linear",
     "The lattice cut into straight tetrahedra: the lattice path's check against the Delaunay cells"},
};
inline constexpr const char* kCellsTip = "Which cells the particles' sheet is cut into (--ps-elements)";
inline constexpr const char* kCellsMore =
    "Curved cells need a periodic box of n³ particles that started on a cubic lattice, the Exact deposit and only the "
    "density and velocity; they do not take a grid window, sample points, caustics or the halo release. On test boxes "
    "they were as accurate as straight cells on 2 to 3 times the particles; on CAMELS (8 times fewer particles) they "
    "halved the smoothed density error of straight cells.";

inline constexpr const char* kSubdivideSuffix = " sub-cubes per spacing";
inline constexpr const char* kSubdivideTip =
    "Lattice cells are cut this many times per particle spacing into straight tetrahedra (--ps-subdivide; 2 by "
    "default, 4 checks convergence)";

inline constexpr const char* kTwinText = "Lattice twin of a TNG box…";
inline constexpr const char* kTwinTip =
    "A TNG box rebuilt from its own seed on a cubic lattice (monofonIC) and evolved by lamina's particle-mesh code "
    "or Gadget-4 (lamina twin): its snapshots take curved cells";

inline constexpr Choice kSites[] = {
    {"from the initial positions", "positions",
     "Each particle's site is the lattice site nearest its initial position, which must lie within 0.45 spacings of "
     "it: an initial-conditions snapshot at high redshift"},
    {"from the ParticleIDs", "ids",
     "ID − min ID = (i n + j) n + k, as N-GenIC and monofonIC number a lattice (a lattice twin's snapshots): no "
     "initial positions needed"},
    {"from the ParticleIDs, tiled (found from the initial positions)", "ids_auto",
     "IDs that run tile by tile, as 2LPTic numbers a tiled grid (CAMELS: 8 tiles per axis): the tiling whose sites lie "
     "closest to the initial positions"},
};
inline constexpr const char* kSitesTip =
    "Where each particle's lattice site comes from (--ps-lattice-ids, --ps-lattice-tiles auto)";

inline constexpr const char* kStreamsText = "Each cell's streams: their count, densities and velocities";
inline constexpr const char* kStreamsTip =
    "Writes each cell's streams (--ps-cell-streams) and the maps Explore shows: the streams in each cell, those\n"
    "covering at least 5% of it, the two heaviest streams' densities and the heaviest one's share of the mass";
inline constexpr const char* kStreamsMore =
    "A stream is the part of the sheet in the cell that stays connected without crossing a fold. The records go to "
    "'.a_stream_n' and '.a_stream_rec'; './lamina streams' makes the maps again. On the Delaunay cells the run keeps "
    "about 40 bytes for every tetrahedron's piece of every cell (spilled to disk past a quarter of the memory) and "
    "takes about 2 to 3 times as long: on TNG50-3 at 512³ the middle 1/27 of the box held about 40 GB. Use a grid "
    "window or a modest grid.";
inline constexpr const char* kCapSuffix = " streams a cell at most";
inline constexpr const char* kCapTip = "Past this many streams in a cell the last record holds the rest (the cap of --ps-cell-streams)";

inline constexpr const char* kFlatText = "Thicken flat tetrahedra instead of dropping them";
inline constexpr const char* kFlatTip =
    "A tetrahedron flatter than the degeneracy tolerance is stretched along its normal to twice the tolerance, so its "
    "mass stays in the grid (--ps-flat-tets; off: the grids stay as before)";

}  // namespace lamina::app::newmethods
