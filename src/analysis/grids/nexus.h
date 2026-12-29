// The NEXUS+ map of a periodic box: every cell a node, a filament, a wall or part of a void, from its largest signature over
// several smoothing scales (nexus_scales.h) and thresholds found from the box itself (Cautun, van de Weygaert & Jones 2013;
// Cautun et al. 2014, who find the nodes from the density smoothed as it is, and filaments and walls from its logarithm):
// - nodes: the signature at which half of the objects heavy enough are denser than a virialised halo;
// - filaments, then walls: the signature S where the mass M in cells above it changes most, |d M^2 / d log S|.
// Each cell belongs to the first of the three that takes it. An object is cells above the threshold that share faces, across
// the box's edges too.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../base/grid.h"

namespace lamina {

enum NexusKind : uint8_t { kVoid = 0, kWall = 1, kFilament = 2, kNode = 3 };

struct NexusSettings {
    std::vector<double> scales;         // the smoothing lengths in cells (a Gaussian's sigma)
    double over_density = 370.;         // a node's mean density over the box's
    double least_node = 0.;             // a node's least mass, in cells of the box's mean density
    double least_filament = 0., least_wall = 0.;   // in cells
    std::array<double, 4> given{};      // a threshold to use instead, by kind (0: found)
    bool lean = false;                  // less memory for more reading (nexus_map)
};

// |d M^2 / d log10 S| of the filaments or walls and its peak
struct NexusPeak {
    double threshold = 0.;              // S at the peak (or as given)
    double low = 0., high = 0.;         // where the curve is still 99% of the peak
    std::vector<double> signature, change, mass, volume;   // the curve, and the shares of the box in cells above S
};

struct NexusMap {
    int64_t n = 0;
    std::vector<uint8_t> kind;          // NexusKind of each cell
    double node_threshold = 0.;         // 0: no object is dense enough
    int64_t nodes = 0;                  // the objects kept
    int64_t heavy = 0;                  // the objects heavy enough at the threshold found, and the share of them dense enough
    double dense_share = 0.;
    std::vector<double> node_signature, node_share;        // the share dense enough against the threshold
    std::vector<int64_t> node_objects;                     // and how many were heavy enough
    NexusPeak filament, wall;
    double cells_below = 0.;            // cells under the floor of the logarithm (1e-4 of the mean), raised to it
};

// 'density': n^3 cells, in any unit. With settings.lean it is let go of while the scales are gone through, and 'again' gives
// it anew. 'say' gets a line for each step.
NexusMap nexus_map(Grid<float>& density, const std::function<Grid<float>()>& again, const NexusSettings& settings,
                   const std::function<void(const std::string&)>& say);

// The most bytes nexus_map holds at a time for n^3 cells, the density with them unless lean
double nexus_bytes(int64_t n, bool lean, int threads);

}  // namespace lamina
