/* A partition's tessellation without CGAL's structures, for the grid runs whose every sum the shared-face deposit makes
   (mesh_deposit.h): its points as flat arrays, tessellated by flat_delaunay.h, and of the tetrahedra only what the deposit reads.
   The tetrahedra are CGAL's, ties included, and so are the filter's decisions (psFilterCell: where the quick test here is not
   sure it asks that one).

   The padding is a few mean spacings and checked rather than trusted: a tetrahedron counts as the box's own only when its
   circumsphere lies in the padded box, all of whose points are here, and psFlatTessellate says no unless that holds for every
   tetrahedron that meets the partition and every one around their vertices (the degrees). The loop then pads more
   (dtfe/ps_flat_select.cc). */

#ifndef PS_FLAT_PARTITION_HEADER
#define PS_FLAT_PARTITION_HEADER

#if defined(PHASE_SPACE) && NO_DIM==3

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mesh_deposit.h"
#include "ps_deposit_params.h"

struct User_options;

struct PSFlatPartition
{
    // the points: every particle, periodic copies as exact shifts, whose Lagrangian position lies in [padLo, padHi)
    size_t n = 0;
    double padLo[3], padHi[3];
    std::vector<double> lag, pos;        // 3 each: the Lagrangian position, the Eulerian one (its image is of no matter)
    std::vector<float> vel, weight;      // 3, 1

    // the tessellation, reduced (psFlatTessellate): the partition's kept tetrahedra, and what the pass's setup asks for
    meshDeposit::Mesh mesh;
    std::vector<int32_t> degree;         // per point: the depositing tetrahedra around it (of those of the kept tetrahedra)
    std::vector<uint32_t> left;          // 4 points each: the kept ones the deposit does not take
    std::vector<int32_t> touched[3];     // per axis: how many tetrahedra start less end at the grid's planes (psFlatTouched)
    std::vector<char> touchedLeft[3];
    PSFixedBounds bounds;
    double massBound = 0.;               // psVertexMassBound's
    double lagVolume = 0.;               // the Lagrangian volume of the tetrahedra whose centroid the partition owns
    double spacing = 0.;                 // mean particle spacing
    size_t nDegenerate = 0, nFlatDropped = 0, nExact = 0, nLeftFlat = 0, nLeftWrapped = 0;
    double selectSec = 0., delaunaySec = 0., cellSec = 0., ownSec = 0., filterSec = 0.;   // (cellSec: with the two after it)
    size_t cells = 0;
};

// Tessellates the points and reduces the result to what the deposit reads. False, with why: "margin" when the padded box is too
// small, else a reason this path does not take the partition at all (equal points, a weight of zero, a number that is none).
bool psFlatTessellate(PSFlatPartition &F, User_options &userOptions, std::string &why);

// Whether the run's options leave the flat path every partition (its grid pass must then be psMeshEligible's)
bool psFlatWanted(User_options &userOptions);

#endif
#endif
