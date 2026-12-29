// Zoom initial conditions: a region of a lattice twin's box refined to 2, 4 or 8 times its particles per axis, the rest
// of the box in ever larger particles with the distance from it (Katz & White 1993; Tormen, Bouchet & White 1997).
//
// The parent's displacement holds every wave up to its lattice's Nyquist frequency. In the region it is evaluated at the
// finer lattice's sites as the trigonometric sum it is (no interpolation error), and the waves the finer lattice can
// hold beyond that are added from white noise of its own, drawn from (seed, level, lattice site): nearly the same small
// structure whatever the region's shape (it is filtered in a periodic block around the region, whose size changes it by 10
// to 25% of its rms), and the same coarse part of it at refinement 4 and 8. Outside, a particle takes the place of 1, 2^3,
// 4^3 ... of the parent's, at their centre of mass with their mean velocity.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "../runs/run_lines.h"

namespace lamina {

// lamina zoom's line on the region and its lattice sites holds this (for the log: the app leaves that line out)
inline constexpr const char* kZoomSites = " parent particles end within ";

// The parent's initial conditions (monofonIC's Gadget HDF5 file): n^3 equal particles, IDs (i n + j) n + k + id0.
struct ZoomParent {
    std::filesystem::path ics;
    int64_t n = 0;
    uint64_t id0 = 0;
    double box = 0., a = 0.;                         // Mpc/h; the scale factor
    double omega_m = 0., omega_l = 0., h = 0.;
    double site_mass = 0.;                           // of one parent particle, 1e10 Msun/h
    std::array<double, 3> origin{};                  // of site (0, 0, 0), in sites
    double spacing() const { return box / double(n); }
};
ZoomParent read_zoom_parent(const std::filesystem::path& ics);

// The parent's sites to refine.
struct ZoomRegion {
    std::vector<uint8_t> dist;                       // n^3: 0 in the region, else the Chebyshev distance to it (255: further)
    int64_t sites = 0;                               // in the region
    std::array<int64_t, 3> lo{}, size{};             // the smallest periodic block of sites that holds it
};
// 'sites' (lattice indices) grown by 'grow' sites on all sides, enclosed holes filled; 'reach': how far dist is wanted
ZoomRegion make_zoom_region(int64_t n, const std::vector<int64_t>& sites, int grow, int reach);

struct ZoomLevels {
    int refine = 4;                                  // the finest particles per parent spacing: 2, 4 or 8
    double pad = 4.;                                 // each size of particle fills a shell at least this many of itself thick
    int coarsest = 0;                                // the largest particles' side in parent spacings, a power of 2 (0: chosen)
};
int zoom_coarsest(int64_t n);                        // the default for it: the box still has at least 100 of them a side
int zoom_reach(const ZoomLevels& l, int64_t n);      // make_zoom_region's 'reach' for these levels

// The particles that tile the box, finest first. A particle covers a cube of 'side' finest spacings (more than one side
// where the box is no whole number of the largest particles: 'odd' ones).
struct ZoomTiles {
    struct Tile {
        int32_t x, y, z;                             // its first corner, in finest spacings, 0 .. n refine - 1
        int16_t sx, sy, sz;                          // its sides, in finest spacings
    };
    std::array<std::vector<Tile>, 6> type;           // 1: the finest, 2 to 4: twice the side each, 5: all larger ones
    std::array<int, 6> side{};                       // of types 1 to 4, in finest spacings (0: none)
    int64_t count() const;
};
ZoomTiles make_zoom_tiles(int64_t n, const ZoomRegion& region, const ZoomLevels& levels);

struct ZoomIcs {
    std::filesystem::path out;
    ZoomLevels levels;
    uint64_t seed = 1;                               // of the added waves
    std::vector<int64_t> core;                       // parent sites of the cluster's own matter, kept in the file (Zoom/CoreSites)
    bool small_waves = true;                         // false: the parent's own waves only (tests)
    std::function<double(double)> power;             // the linear P(k), k in h/Mpc, any units (its amplitude is measured)
    double growth_rate = 0.;                         // the expected w / psi for a check, 0: none
};
struct ZoomIcsInfo {
    double power_ratio = 0.;                         // the parent's power / 'power', near its Nyquist frequency
    double rms_parent = 0., rms_small = 0.;          // rms displacement in the region: the parent's waves, the added ones (Mpc/h)
    double velocity_factor = 0.;                     // Gadget velocity / displacement of the parent's waves
};
int64_t zoom_block_sites(int64_t n, const ZoomRegion& region, const ZoomLevels& levels);   // the block refined as one grid, parent sites a side
double zoom_ics_memory_gb(int64_t n, const ZoomRegion& region, const ZoomLevels& levels, double particles);
ZoomIcsInfo write_zoom_ics(const ZoomParent& parent, const ZoomRegion& region, const ZoomTiles& tiles, const ZoomIcs& how,
                           const RunLines& say);

}  // namespace lamina
