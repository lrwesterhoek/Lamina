/* A partition's tessellation without CGAL's structures, for the grid runs whose every sum the shared-face deposit makes
   (mesh_deposit.h): its points as flat arrays, tessellated by flat_delaunay.h, and of the tetrahedra only what the deposit reads.
   The tetrahedra are CGAL's, ties included, and so are the filter's decisions (psFilterCell: where the quick test here is not
   sure it asks that one).

   The padding is a few mean spacings and checked rather than trusted: a tetrahedron counts as the box's own only when its
   circumsphere lies in the padded box, all of whose points are here, and psFlatTessellate says no unless that holds for every
   tetrahedron that meets the partition and every one around their vertices (the degrees). The loop then pads more
   (dtfe/ps_flat_select.cc). A partition whose flat mesh is written ('--flat-mesh') holds one layer more: a vertex's mass ratio
   is made of the shares of all the vertices of the tetrahedra around it, so their stars must be whole too. */

#ifndef PS_FLAT_PARTITION_HEADER
#define PS_FLAT_PARTITION_HEADER

#if defined(PHASE_SPACE) && NO_DIM==3

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../env_knobs.h"
#include "flat_delaunay.h"
#include "mesh_deposit.h"
#include "ps_deposit_params.h"

struct User_options;

struct PSFlatPartition
{
    // the points: every particle, periodic copies as exact shifts, whose Lagrangian position lies in [padLo, padHi).
    // psFlatTessellate puts them in the tessellation's order, in which neighbours in space are neighbours in memory
    size_t n = 0;
    double padLo[3], padHi[3];
    std::vector<double> lag, pos;        // 3 each: the Lagrangian position, the Eulerian one (its image is of no matter)
    std::vector<float> vel, weight;      // 3, 1

    // Nothing else takes what this path cannot (a sweep of the box): points at one place are one vertex, tetrahedra of half a box and
    // more go into the mesh like the others, and there are no planes touched and no bounds of a pass's sums
    bool sweep = false;
    size_t nMerged = 0;                  // ... the points that became part of another in the partition's box
    // whether a cell's circumsphere, which reaches past the padded box, holds no particle that is not here (null: none has been asked for)
    std::function<bool(flatDelaunay::Tessellation const &, size_t)> clear;

    // '--flat-mesh' (ps_flat_mesh.h): each point's ID and scalars, and of the vertices of the partition's tetrahedra the density
    // (vertexDensity's) and the mass ratio c_v (prepareVertexMass's), which psFlatTessellate forms
    bool keep = false;
    std::vector<uint64_t> id;
    bool named = false;                  // (the IDs alone: '--ps-cell-streams')
    bool tracer = false;                 // (the scalars alone, of a run that grids them)
    std::vector<float> scalar;
    std::vector<Real> density;
    std::vector<double> massRatio;
    void forgetKept()
    {
        std::vector<uint64_t>().swap( id ); std::vector<float>().swap( scalar );
        std::vector<Real>().swap( density ); std::vector<double>().swap( massRatio );
    }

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
    flatDelaunay::Signs signs;           // the tessellation's, and those of the tries with a smaller margin
};

// Tessellates the points and reduces the result to what the deposit reads. False, with why: "margin" when the padded box is too
// small, else a reason this path does not take the partition at all (equal points, a weight of zero, a number that is none).
bool psFlatTessellate(PSFlatPartition &F, User_options &userOptions, std::string &why);

// The most points of one partition: its cells' links are 32-bit. (LAMINA_TEST_PARTITION_POINTS: fewer)
inline size_t psFlatMostPoints() { static size_t const n = size_t( Env::integer( "LAMINA_TEST_PARTITION_POINTS", 1L << 26 ) ); return n; }

// A tetrahedron's four points in the canonical vertex order (ps_vertex_order.h), as every cell of CGAL's has them
void psFlatCanonical(PSFlatPartition const &F, uint32_t const *c, uint32_t *out);

// Whether the run's options leave the flat path every partition (its grid pass must then be psMeshEligible's); what of them does not,
// in words ("": it does)
bool psFlatWanted(User_options &userOptions);
std::string psFlatRefuses(User_options &userOptions);
// The settings that alone keep a run off that several times faster path, comma-separated
std::string psSlowerBecause(User_options &userOptions);

// ... and whether a server makes its partitions' flat meshes this way (no grid pass follows): with '--flat-mesh', or in memory
// without a cache
bool psFlatServeWanted(User_options const &userOptions);

#endif
#endif
