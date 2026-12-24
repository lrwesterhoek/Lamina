/* The memory a run may take when no budget is set, and what one whole tessellation takes: the figures the auto-tuner
   (auto_tune.h, auto_tune/model.cc) and lamina share, so that the app's answer is the program's. Plain C++17, header only. */
#ifndef LAMINA_MEMORY_BUDGET_H
#define LAMINA_MEMORY_BUDGET_H

#include <algorithm>

#include "free_memory.h"

namespace memory_budget {

// this share of the memory, but at most what the other programs leave free less the headroom (and never under 1 GB)
constexpr double kShare = 0.60;
constexpr double kHeadroom = 4. * gb::kMemory;
// free < 0: unknown, no bound
inline double automatic(double installed, double free) {
    const double budget = kShare * installed;
    return free > 0. && free - kHeadroom < budget ? std::max(free - kHeadroom, gb::kMemory) : budget;
}

// A finished PS-DTFE tessellation, per vertex: the 120 B vertex + 6.77 cells x 72 B (CGAL's cell) + slack (sizeof probe
// and runs)
constexpr double kPSVertexBytes = 666.;
// Delaunay tetrahedra per vertex of a 3D tessellation (the Poisson mean, which the measured runs follow)
constexpr double kTetsPerVertex = 6.77;
// ... and a standard-DTFE one, itemized (CGAL's Tds with Parallel_tag): the vertex (16 B), Point_3<Epick> (24), vertexData
// (48 in single precision: std_plan.cc stdVertexDataBytes) and 6.77 cells of 72 B. Fitted on the TNG100-3-Dark partitions
// at 512^3.
constexpr double kStdVertexBytes = 16. + 24. + 48. + kTetsPerVertex * 72.;
// what a resident tessellation's build holds beside it, per vertex: the particle copy, or with the parallel insertion the
// sorted points and CGAL's own copy (triangulation.cpp)
constexpr double kBuildBytes = 160., kParallelBuildBytes = 330.;
// PS-DTFE's exact averages on the CPU go in partitions from this many particles on, however much memory there is: a partition
// without CGAL's structures (auto_tune/model.cc) costs a third of one domain's cells
constexpr double kFlatMinN = 2.5e5;

}  // namespace memory_budget

#endif
