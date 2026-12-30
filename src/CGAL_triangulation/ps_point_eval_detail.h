/* The point evaluation's private header, shared by ps_point_eval.cc and ps_serve.cc ('--serve'): the stream records and their
   packed layout, the evaluation context (g_pe), the bucket walk and the two per-cell steps a server repeats per tessellation.
   Include it from those two files only; the public interface is ../ps_point_eval.h. */

#ifndef PS_POINT_EVAL_DETAIL_HEADER
#define PS_POINT_EVAL_DETAIL_HEADER

#include "../define.h"

#include "../ps_point_eval.h"
#include "../thread_count.h"

#include "triangulation_common.h"
#include "cell_chunks.h"
#include "ps_caustic_class.h"
#include "ps_exact_inside.h"
#include "ps_flat_mesh.h"

// the triangulation's finite simplices: CGAL calls them faces in 2D, cells in 3D
#if NO_DIM == 2
typedef DT::Finite_faces_iterator PSFiniteCellIterator;
#define PS_PE_FINITE_BEGIN(t) (t).finite_faces_begin()
#define PS_PE_FINITE_END(t) (t).finite_faces_end()
#else
typedef DT::Finite_cells_iterator PSFiniteCellIterator;
#define PS_PE_FINITE_BEGIN(t) (t).finite_cells_begin()
#define PS_PE_FINITE_END(t) (t).finite_cells_end()
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "../posix_compat.h"
#include <sstream>
#ifdef OPEN_MP
#include <omp.h>
#endif

// terminal-message prefix only -- the machinery is shared by both binaries and the PS
// output must stay byte-identical (including its log lines)
#ifdef PHASE_SPACE
#define PTS_MSG_BINARY "PS-DTFE:"
#else
#define PTS_MSG_BINARY "DTFE:"
#endif

namespace psPointEvalDetail {

using namespace psExactInside;

// One stream (containing tetrahedron) at a query point. Both densities are kept: the reduction and the
// per-stream records take denDtfe; denGeo is a hull cell's density and the second key of the streams' sort.
struct StreamRec
{
    double denGeo;              // rho_bar * V_lag / V_eul, constant per tet (the standard binary: = denDtfe)
    double denDtfe;             // 'dtfe': vertex densities linearly interpolated at the point
    double vel[noVelComp];      // velocity linearly interpolated at the point
    double grad[NO_DIM];        // constant 'dtfe' density-profile gradient of the tet (--pts-den-grad; 0 otherwise)
    double vgrad[NO_DIM*NO_DIM];// constant velocity gradient of the tet, [d*3+j] = dv_j/dx_d (--pts-vel-grad; 0 otherwise)
    uint64_t ids[NO_DIM+1];     // sorted Lagrangian-vertex ParticleIDs (--ps-per-stream-ids; all 0 otherwise)
    PSCausticClass::CausticMask caustic;   // --ps-caustics: this tetrahedron's fold parity + stratification bits (ps_caustic_class.h; 0 otherwise). Point evaluation runs the derivative-free classifyTet only, so bits 7..8 (the A3/A4 indicators, which need the vertex-incident stencil) are never set here -- the type matches the grid deposit's so that adding them later cannot silently truncate
    double scal[noScalarComp];  // --pts-scalar: the stream's linear interpolant of its vertices' scalar values (0 otherwise)
    double lag[NO_DIM];         // --ps-per-stream-lagrangian (PS-DTFE): the stream's Lagrangian coordinate q(x), wrapped into the box when periodic (0 otherwise)
};

// The STORED form of a StreamRec: only the members this run's options fill (the core always; density gradient, velocity gradient
// and vertex IDs only with --pts-den-grad / --pts-vel-grad / --ps-per-stream-ids), as the records ARE the memory of a large run.
// unpack() zeroes the members not stored, exactly what the builders put there when the option is off, so finalize() reduces the
// SAME records: bit-identical output.
struct RecLayout
{
    bool   grad = false, vgrad = false, ids = false, scal = false, lag = false;
    size_t bytes = 0;
    void init(bool withGrad, bool withVGrad, bool withIds, bool withScal, bool withLag)
    {
        grad = withGrad; vgrad = withVGrad; ids = withIds; scal = withScal; lag = withLag;
        bytes = 2*sizeof(double) + noVelComp*sizeof(double) + sizeof(PSCausticClass::CausticMask)
              + (grad  ? NO_DIM*sizeof(double)        : 0)
              + (vgrad ? NO_DIM*NO_DIM*sizeof(double) : 0)
              + (ids   ? (NO_DIM+1)*sizeof(uint64_t)  : 0)
              + (scal  ? noScalarComp*sizeof(double)  : 0)
              + (lag   ? NO_DIM*sizeof(double)        : 0);
    }
    void pack(std::vector<unsigned char> &out, StreamRec const &r) const
    {
        size_t const at = out.size();
        out.resize( at + bytes );
        unsigned char *p = out.data() + at;
        auto put = [&p](void const *src, size_t n) { std::memcpy( p, src, n ); p += n; };
        put( &r.denGeo, sizeof(r.denGeo) );
        put( &r.denDtfe, sizeof(r.denDtfe) );
        put( r.vel, sizeof(r.vel) );
        put( &r.caustic, sizeof(r.caustic) );
        if ( grad )  put( r.grad, sizeof(r.grad) );
        if ( vgrad ) put( r.vgrad, sizeof(r.vgrad) );
        if ( ids )   put( r.ids, sizeof(r.ids) );
        if ( scal )  put( r.scal, sizeof(r.scal) );
        if ( lag )   put( r.lag, sizeof(r.lag) );
    }
    void unpackOne(unsigned char const *p, StreamRec &r) const
    {
        r = StreamRec();                    // value-initialized: every unstored member is 0
        auto get = [&p](void *dst, size_t k) { std::memcpy( dst, p, k ); p += k; };
        get( &r.denGeo, sizeof(r.denGeo) );
        get( &r.denDtfe, sizeof(r.denDtfe) );
        get( r.vel, sizeof(r.vel) );
        get( &r.caustic, sizeof(r.caustic) );
        if ( grad )  get( r.grad, sizeof(r.grad) );
        if ( vgrad ) get( r.vgrad, sizeof(r.vgrad) );
        if ( ids )   get( r.ids, sizeof(r.ids) );
        if ( scal )  get( r.scal, sizeof(r.scal) );
        if ( lag )   get( r.lag, sizeof(r.lag) );
    }
};

// An Eulerian ownership box (see Context::own). 'on' = false keeps every tetrahedron.
struct OwnBox
{
    bool   on = false;
    double lo[NO_DIM], hi[NO_DIM];
    bool contains(double const c[NO_DIM]) const
    {
        for (int d = 0; d < NO_DIM; ++d)
            if ( c[d] < lo[d] || c[d] >= hi[d] ) return false;
        return true;
    }
};

// One axis of points that make a grid: its coordinates, wrapped and ascending, and what each adds to a point's number
struct PointAxis
{
    std::vector<double>   at;
    std::vector<uint32_t> step;
    double perUnit = 0.;                 // coordinates per unit length, were they evenly spaced
    long below(double const x) const     // how many of them lie below x
    {
        long const n = long( at.size() );
        double const g = ( x - at[0] ) * perUnit;
        long i = g > 0. ? ( g < double(n) ? long( g ) + 1 : n ) : 0;
        for (int k = 0; k < 4; ++k)      // (evenly spaced ones are one off at most)
        {
            if ( i > 0 and at[size_t(i-1)] >= x ) --i;
            else if ( i < n and at[size_t(i)] < x ) ++i;
            else return i;
        }
        return long( std::lower_bound( at.begin(), at.end(), x ) - at.begin() );
    }
};

struct Context
{
    bool   active = false;
    bool   finalized = false;
    bool   perStream = false;
    bool   perStreamIds = false;
    bool   ptsDenGrad = false;
    bool   ptsVelGrad = false;
    bool   psCaustics = false;      // --ps-caustics: also emit the per-point caustic mask
    bool   ptsScalar = false;       // --pts-scalar: also interpolate the vertex scalars per stream
    bool   ptsLagrangian = false;   // --ps-per-stream-lagrangian (PS): also record each stream's Lagrangian coordinate
    // the grid deposit's conventions, which the points follow: see 'The grid deposit's conventions at the
    // points' below
    bool   vertexMass = false;      // --ps-vertex-mass: the grid's tetrahedron masses in both per-stream densities
    bool   volumeWeighted = false;  // equal-volume stream means (velocity, its gradient, scalars): every PS-DTFE run
                                    // (psPointEvalInit sets it); false in the standard binary
    bool   flatTets = false;        // --ps-flat-tets: the flattest tetrahedra are kept, thickened
    bool   periodic = false;
    double rhoBar = 1.;             // output densities are rho/rhoBar (grid convention)
    double boxLo[NO_DIM], boxLen[NO_DIM];

    // exact containment: the canonical-image frame (ps_exact_inside.h, whose header says why)
    Frame  canon;

    // Standard binary: which tets this triangulation OWNS, those whose Eulerian centroid (min-image wrapped to vertex 0) lies in
    // [lo, hi): a periodic single triangulation holds boundary tets twice (original + image) and owns the primary-box one; a
    // composite server's partition owns its own region. The PS worker uses the Lagrangian-centroid test in psFilterCell instead.
    OwnBox own;
    // a batch '--sample-points --partition' run set a partition's box here (psPointEvalSetOwnership):
    // finalize() then words its overlap warning for partitions
    bool   ownPartitioned = false;

    size_t nPoints = 0;
    std::vector<double> pos;        // 3*nPoints, wrapped into the box when periodic (once 'wrapped': needBuckets)
    std::vector<uint32_t> curve;     // the points' numbers in their order along a curve through the box (flat meshes)
    std::vector<std::array<double, 6>> shareBox;      // ... and the boxes of its shares (interpolatePoints_phaseSpaceFlat): lower corner, upper corner
    bool   wrapped = false;
    // points that make a grid (an image plane, a box of cells), in any order that runs along its axes: point
    // step_0[i] + step_1[j] + step_2[k] is at (at_0[i], at_1[j], at_2[k]). Looked for when the points come (installPoints)
    bool   lattice = false;
    PointAxis axis[NO_DIM];

    // a bucket grid over the query points (CSR layout): nB[d] layers of width 1 / bInvW[d] along axis d; only the
    // layers that hold a point have buckets (bMap: a layer's index among those, -1 for an empty one; nC of them;
    // bOcc: how many of them lie below each layer, nB + 1 entries, the per-axis test of anyPointInBuckets)
    int    nB[NO_DIM];
    double bInvW[NO_DIM];
    int    nC[NO_DIM];
    std::vector<int> bMap[NO_DIM];
    std::vector<int> bOcc[NO_DIM];
    std::vector<size_t>   bucketStart;   // prod(nC) + 1 offsets
    std::vector<uint32_t> bucketPts;     // point indices grouped by bucket
    int    bucketFloor = -1;             // ... made with this floor and so many points a bucket (-1: not made)
    double bucketShare = 0.;

    // The stream records of every point, appended in BLOCKS by (possibly concurrent) workers. An entry is the uint32 point index
    // followed by the PACKED record (RecLayout); finalize() groups the entries by point with a counting sort. A worker holds one
    // block at most: one std::vector per point with every worker holding its hits UNPACKED until one merge would take far more memory.
    std::vector< std::vector<unsigned char> > recBlocks;
    // the partition each block's records belong to (psPointEvalSetPartition; -1 outside a partition loop), one
    // per block: a worker's sink serves one triangulation, so a block never mixes partitions. The '--resume'
    // checkpoint saves a merged partition's blocks
    std::vector<int> recBlockPart;
    size_t nRecs = 0;
    RecLayout layout;

    // finalized outputs
    std::vector<double>   outDen;        // N
    std::vector<double>   outVel;        // 3N
    std::vector<double>   outDisp;       // 6N, upper triangle row-major: xx xy xz yy yz zz
    std::vector<int32_t>  outStreams;    // N
    std::vector<uint64_t> outOffsets;    // N+1 (only with --ps-per-stream)
    std::vector<double>   outRecords;    // 4 per stream: density, vx, vy, vz
    std::vector<uint64_t> outIds;        // NO_DIM+1 per stream (only with --ps-per-stream-ids)
    std::vector<double>   outDenGrad;    // 3N (only with --pts-den-grad)
    std::vector<double>   outVelGrad;    // 9N (only with --pts-vel-grad)
    std::vector<double>   outRecGrad;    // 3 per stream (only with --pts-den-grad + --ps-per-stream)
    std::vector<int32_t>  outCaustic;    // N (only with --ps-caustics): OR of the containing tetrahedra's masks
    std::vector<double>   outScalar;     // noScalarComp per point (only with --pts-scalar): mean over the streams (equal-volume in PS-DTFE)
    std::vector<double>   outRecScalar;  // noScalarComp per stream (--pts-scalar + --ps-per-stream)
    std::vector<double>   outRecLag;     // 3 per stream (only with --ps-per-stream-lagrangian)
};

// The state the point evaluation and the servers share, ONE instance (g_pe, defined in ps_point_eval.cc). The partition
// tag of the calling thread (g_curPartition, ps_point_eval.cc) is thread_local and so stays a variable of its own; the
// servers' own state (the protocol channel, the composite server) is ps_serve.cc's g_serve.
struct TooManyStreams {};                                 // thrown by the workers of a request at 'recordLimit'
struct PointEvalState
{
    Context ctx;                                          // points, records, outputs (psPointEvalInit re-arms it)
    std::mutex mergeMutex;                                // guards ctx.recBlocks while workers hand over their blocks
    double recordLimit = 0.;                              // bytes the records of a server's request may take (0: any)
    bool   full = false;                                  // ... which they have reached (also under mergeMutex)
    std::vector<Cell_handle> const *cellList = nullptr;   // candidate cells of one '--serve' request (a server's
                                                          // cell index), or null: every finite cell
};
extern PointEvalState g_pe;

// Installs a query point set as it comes, with fresh records, and sees whether they make a grid; wraps the points into
// the box and buckets them, unless they are already so (at least 'bucketFloor' layers per axis, about 'share' points in a bucket).
// ps_point_eval.cc
void installPoints(std::vector<double> &&pts);
void wrapPoints();
void needBuckets(int const bucketFloor, double const share = 4.);
int pointEvalThreads();
// f(task) for the tasks 0 .. n - 1, on this thread and the free cores, whichever is free next ('work' units in all: small ones stay here)
template <class F>
inline void pointTasks(size_t const n, size_t const work, F const &f)
{
    int const want = work < 40000 ? 0 : int( std::min<size_t>( n, size_t( pointEvalThreads() ) ) ) - 1;
    int const got = want > 0 ? CorePool::take( want ) : 0;
    std::atomic<size_t> next{ 0 };
    try { parallelRanges( size_t( got + 1 ), got + 1, [&](size_t, size_t) { for (size_t k; ( k = next++ ) < n; ) f( k ); } ); }
    catch (...) { CorePool::give( got ); throw; }
    CorePool::give( got );
}

// The flat index of every bucket of [lo, hi] per axis (inclusive; n[d] buckets on axis d, periodic indices
// wrapped), the last axis fastest, in any NO_DIM.
template <class F>
inline void forEachBucketIn(int const lo[NO_DIM], int const hi[NO_DIM], int const n[NO_DIM], bool const periodic,
                            F const &f)
{
    int c[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        if ( lo[d] > hi[d] ) return;
        c[d] = lo[d];
    }
    for (;;)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
        {
            int const w = periodic ? ((c[d] % n[d]) + n[d]) % n[d] : c[d];
            b = b * size_t(n[d]) + size_t(w);
        }
        f( b );
        int d = NO_DIM - 1;
        while ( d >= 0 and ++c[d] > hi[d] ) { c[d] = lo[d]; --d; }
        if ( d < 0 ) return;
    }
}

} // namespace psPointEvalDetail

#ifdef PHASE_SPACE

namespace psPointEvalDetail {

/* The grid deposit's conventions at the points (else planes and grids of one run measure different things). Under --ps-vertex-mass
   the point densities carry the grid's tet masses through ONE number per vertex, c_v = sum m_tet / sum rho_bar V_lag over the
   vertex's star of depositing tets: 'dtfe' rho_v -> rho_v c_v, denGeo -> rho_tet <c_v>; c_v = 1 with the default masses. Not
   m_tet/V_eul(t) itself: near-flat slivers carry a normal mass in almost no volume, which a POINT almost never hits. Velocity,
   gradient and scalar are equal-weight stream means (the grid's moments are volume-weighted). prepareVertexMass fills volumeAccumulator().
   'owned': also the cells the partition keeps (psFilterCell with its ownership test), each as its vertices' numbers in the order of
   the finite vertices. */
inline void prepareVertexMass(DT &dt, User_options &userOptions, std::vector<uint32_t> *const owned = nullptr)
{
    Box boxCoordinates = userOptions.region;
    size_t const nV = dt.number_of_vertices();
    if ( nV > size_t( std::numeric_limits<int32_t>::max() ) )
        throwError( "--ps-vertex-mass point evaluation: more than 2^31 vertices in one tessellation." );
    // (0) index the vertices through psDegree
    {
        int32_t k = 0;
        for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
            vit->info().psDegree() = k++;
    }
    std::vector<int32_t> deg( nV, 0 );
    std::vector<double> lagStar( nV, 0. ), massStar( nV, 0. );
    double const invFact = 1. / factorial( NO_DIM );
    auto lagVolume = [invFact](Cell_handle &cell)
    {
        double Lag[NO_DIM][NO_DIM];
        for (int v = 0; v < NO_DIM; ++v)
            for (int i = 0; i < NO_DIM; ++i)
                Lag[v][i] = double(cell->vertex(v+1)->point()[i]) - double(cell->vertex(0)->point()[i]);
        return std::fabs( determinant(Lag) ) * invFact;
    };
    // (1) the degrees (the grid's) and the Lagrangian star volumes. The filter runs once: 'took' is its answer per finite cell
    std::vector<uint8_t> took;
    auto count = [&](Cell_handle cell)
    {
        double const vl = lagVolume( cell );
        for (int v = 0; v <= NO_DIM; ++v)
        {
            size_t const k = size_t( cell->vertex(v)->info().psDegree() );
            deg[k] += 1;
            lagStar[k] += vl;
        }
    };
    auto takes = [&](Cell_handle cell)
    {
        PSCellGeometry geo;
        return psFilterCell( cell, userOptions, boxCoordinates, true, NULL, geo, /*skipOwnership=*/true );
    };
#if NO_DIM == 3
    forFiniteCellChunks( dt, [&](Cell_handle const *cells, size_t const n)
    {
        size_t const at = took.size();
        took.resize( at + n );
        chunkRanges( n, [&](size_t const lo, size_t const hi) { for (size_t i = lo; i < hi; ++i) took[at+i] = takes( cells[i] ) ? 1 : 0; } );
        for (size_t i = 0; i < n; ++i) if ( took[at+i] ) count( cells[i] );
    } );
#else
    for (PSFiniteCellIterator it = PS_PE_FINITE_BEGIN(dt); it != PS_PE_FINITE_END(dt); ++it)
    {
        took.push_back( takes( it ) ? 1 : 0 );
        if ( took.back() ) count( it );
    }
#endif
    // (2) the grid's tetrahedron masses (psVertexShareMass's sum, from the table's degrees) summed per star
    size_t at = 0;
    for (PSFiniteCellIterator it = PS_PE_FINITE_BEGIN(dt); it != PS_PE_FINITE_END(dt); ++it)
    {
        if ( not took[at++] ) continue;
        Cell_handle cell = it;
        double m = 0.;
        for (int v = 0; v <= NO_DIM; ++v)
        {
            int32_t const d = deg[ size_t( cell->vertex(v)->info().psDegree() ) ];
            if ( d > 0 ) m += double( cell->vertex(v)->info().weight() ) / double( d );
        }
        for (int v = 0; v <= NO_DIM; ++v)
            massStar[ size_t( cell->vertex(v)->info().psDegree() ) ] += m;
        if ( owned != nullptr and psCellOwned( cell, userOptions ) )
            for (int v = 0; v <= NO_DIM; ++v) owned->push_back( uint32_t( cell->vertex(v)->info().psDegree() ) );
    }
    // (3) c_v into volumeAccumulator, the true degree back into psDegree
    double const rhoBar = double( userOptions.averageDensity );
    for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
    {
        size_t const k = size_t( vit->info().psDegree() );
        vit->info().volumeAccumulator() = lagStar[k] > 0. ? massStar[k] / ( rhoBar * lagStar[k] ) : 0.;
        vit->info().psDegree() = deg[k];
    }
}

} // namespace psPointEvalDetail

#else // !PHASE_SPACE

namespace psPointEvalDetail {

// The standard worker's per-cell filter, shared with the composite server's occupancy pass: the vertex densities/velocities
// (false when one is not positive), the Eulerian vertex positions min-image wrapped to vertex 0 (eulerPos) and as stored (rawPos,
// for the exact test's canonical frame), and ownership: a periodic run holds a boundary tet once per image, a composite partition
// also its neighbours' tets in its padding, and exactly ONE copy (centroid in 'own') is kept, so a point near a boundary
// receives one record from each physical tetrahedron.
inline bool standardCell(Cell_handle &cell, OwnBox const &own, double rho[NO_DIM+1],
                         double vel[NO_DIM+1][noVelComp], PosReal eulerPos[NO_DIM+1][NO_DIM],
                         PosReal rawPos[NO_DIM+1][NO_DIM])
{
    // skip cells touching a dummy padding-test vertex
    for (int v = 0; v <= NO_DIM; ++v)
        if (cell->vertex(v)->info().isDummy()) return false;

    // vertex DTFE densities must be positive to interpolate the linear profile
    for (int v = 0; v <= NO_DIM; ++v)
    {
        rho[v] = double( cell->vertex(v)->info().density() );
        if ( rho[v] <= 0. ) return false;
        for (size_t j = 0; j < noVelComp; ++j)
            vel[v][j] = double( cell->vertex(v)->info().velocity(j) );
    }

    for (int v = 0; v <= NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d)
            rawPos[v][d] = eulerPos[v][d] = PosReal( cell->vertex(v)->point()[d] );
    if ( g_pe.ctx.periodic )
        for (int v = 1; v <= NO_DIM; ++v)
            for (int d = 0; d < NO_DIM; ++d)
            {
                PosReal const diff = eulerPos[v][d] - eulerPos[0][d];
                if (diff >  PosReal(0.5) * PosReal(g_pe.ctx.boxLen[d])) eulerPos[v][d] -= PosReal(g_pe.ctx.boxLen[d]);
                if (diff < -PosReal(0.5) * PosReal(g_pe.ctx.boxLen[d])) eulerPos[v][d] += PosReal(g_pe.ctx.boxLen[d]);
            }
    if ( own.on )
    {
        double cen[NO_DIM];
        for (int d = 0; d < NO_DIM; ++d)
        {
            cen[d] = 0.;
            for (int v = 0; v <= NO_DIM; ++v) cen[d] += double(eulerPos[v][d]);
            cen[d] /= double(NO_DIM + 1);
        }
        if ( not own.contains(cen) ) return false;
    }
    return true;
}

} // namespace psPointEvalDetail

#endif // PHASE_SPACE

// The per-triangulation workers (ps_point_eval.cc, besides those of triangulation.h), which the servers call per request and partition.
#ifdef PHASE_SPACE
// interpolatePoints_phaseSpace from partitions' flat meshes, all at once. Points that make a grid: from every kept cell of a mesh, or only those of
// 'list'; loose points: from the mesh's 'tree' (ps_point_flat.h), or without one from its own index. In 2D from the listed cells or
// every one, the points in buckets (at least 'bucketFloor' layers per axis). 'done': called after a partition's last share of the
// work, by the thread that had it. ps_point_eval.cc
namespace psPointEvalDetail { class CellTree; }
struct FlatWork
{
    psFlat::FlatMesh const *mesh;
    User_options *options;
    psPointEvalDetail::CellTree const *tree;
    std::vector<uint32_t> const *list;
    std::function<void()> done;
};
void interpolatePoints_phaseSpaceFlat(std::vector<FlatWork> const &work, int const bucketFloor, int const threads = 0);     // (0: pointEvalThreads)
#else
void interpolatePoints_standardOwn(DT &dt, User_options &userOptions, psPointEvalDetail::OwnBox const &own);
#endif

#endif
