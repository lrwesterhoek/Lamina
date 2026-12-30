/* Arbitrary-point evaluation (--sample-points), shared by BOTH binaries: the phase-space fields (PS-DTFE: one stream per
   tetrahedron containing the point) or the plain DTFE interpolant (standard binary: one containing tet), at Eulerian points.
   The bucket index, reduction and writers are shared; ps_serve.cc holds the '--serve' servers, ps_point_eval_detail.h what they share. */

#include "ps_point_eval_detail.h"
#include "ps_point_flat.h"

// Partition protocol: the cell filters below are the CPU grid deposit's VERBATIM (ps_interpolation.cc), so a stream is
// contributed by exactly one Lagrangian partition and the union over partitions is the serial stream set. Per-point records
// accumulate across partitions and the moments are formed once, in psPointEvalFinalize, from the deterministically sorted
// records, so results do not depend on partition or thread order. Containment is EXACT and tie-consistent (ps_exact_inside.h).

#include "../grid_copies.h"
#include "../output_staging.h"
#include "../env_knobs.h"
#include "../thread_count.h"

namespace psPointEvalDetail {

// The state shared with the servers (ps_point_eval_detail.h).
PointEvalState g_pe;

// the partition the calling thread deposits (psPointEvalSetPartition): read where a triangulation's cell walk
// starts, and carried by its sinks onto their worker threads
static thread_local int g_curPartition = -1;

// A worker thread's hits: packed at once (point index + RecLayout bytes) and handed to the shared
// store whenever the block reaches FLUSH_BYTES -- a thread never holds more than one block.
struct HitSink
{
    static constexpr size_t FLUSH_BYTES = size_t(16) << 20;
    std::vector<unsigned char> buf;
    size_t n = 0;
    int part = -1;                  // the partition whose triangulation this sink walks (g_pe.ctx.recBlockPart)

    void add(uint32_t const point, StreamRec const &rec)
    {
        if ( buf.capacity() == 0 ) buf.reserve( FLUSH_BYTES + 1024 );
        size_t const at = buf.size();
        buf.resize( at + sizeof(uint32_t) );
        std::memcpy( buf.data() + at, &point, sizeof(uint32_t) );
        g_pe.ctx.layout.pack( buf, rec );
        ++n;
        if ( buf.size() >= FLUSH_BYTES ) flush();
    }
    void flush()
    {
        if ( n == 0 ) return;
        if ( buf.size() < FLUSH_BYTES ) buf.shrink_to_fit();
        std::lock_guard<std::mutex> lock( g_pe.mergeMutex );
        if ( g_pe.recordLimit > 0. and double( g_pe.ctx.nRecs + n ) * double( sizeof(uint32_t) + g_pe.ctx.layout.bytes ) > g_pe.recordLimit )
            g_pe.full = true;
        if ( g_pe.full ) throw TooManyStreams();     // (the server takes fewer points at once: servePoints)
        g_pe.ctx.recBlocks.push_back( std::move(buf) );
        g_pe.ctx.recBlockPart.push_back( part );
        g_pe.ctx.nRecs += n;
        buf = std::vector<unsigned char>();
        n = 0;
    }
};


// 2x2 / 3x3 double inverse by the adjugate (math_functions.h adjugateInverse) WITHOUT inverseNd's relative
// singularity guard: the standard worker drops no tetrahedron for being small or flat (interpolatePoints_standardOwn
// says why). Returns det, or 0 when det is exactly 0 (2D: or not finite); the inverse is valid when det is finite
// and nonzero.
inline double inverse3x3Unguarded(double const m[NO_DIM][NO_DIM], double inv[NO_DIM][NO_DIM])
{
    double det;
#if NO_DIM == 2
    auto const singular = [](double const d) { return d == 0. || not std::isfinite(d); };
#else
    auto const singular = [](double const d) { return d == 0.; };
#endif
    return adjugateInverse( m, inv, det, singular ) ? det : 0.;
}


// Eulerian bounding box of a wrapped tetrahedron: [from, to] per axis, and off vertex 0 (the pre-test's bounds). The slack covers
// the canonical-vs-wrapped discrepancy (epsAbs), so no point the exact test could accept is culled.
inline void tetReach(PosReal const eulerPos[NO_DIM+1][NO_DIM], double relLo[NO_DIM], double relHi[NO_DIM],
                     double *const from = nullptr, double *const to = nullptr)
{
    for (int d = 0; d < NO_DIM; ++d)
    {
        double eMin = double(eulerPos[0][d]);
        double eMax = eMin;
        for (int v = 1; v <= NO_DIM; ++v)
        {
            double const c = double(eulerPos[v][d]);
            if (c < eMin) eMin = c;
            if (c > eMax) eMax = c;
        }
        double const margin = 1.e-5 * (eMax - eMin) + 1.e-12 + g_pe.ctx.canon.epsAbs;
        relLo[d] = eMin - double(eulerPos[0][d]) - margin;
        relHi[d] = eMax - double(eulerPos[0][d]) + margin;
        if ( from ) { from[d] = eMin - margin; to[d] = eMax + margin; }
    }
}

// ... and the point buckets it reaches, for the walks through a tessellation. False when the (non-periodic) range misses every one.
inline bool tetBucketRange(PosReal const eulerPos[NO_DIM+1][NO_DIM],
                           double relLo[NO_DIM], double relHi[NO_DIM],
                           int bLo[NO_DIM], int bHi[NO_DIM])
{
    double from[NO_DIM], to[NO_DIM];
    tetReach( eulerPos, relLo, relHi, from, to );
    for (int d = 0; d < NO_DIM; ++d)
    {
        bLo[d] = int( std::floor( (from[d] - g_pe.ctx.boxLo[d]) * g_pe.ctx.bInvW[d] ) );
        bHi[d] = int( std::floor( (to[d] - g_pe.ctx.boxLo[d]) * g_pe.ctx.bInvW[d] ) );
        if ( g_pe.ctx.periodic )
        {
            if ( bHi[d] - bLo[d] + 1 >= g_pe.ctx.nB[d] ) { bLo[d] = 0; bHi[d] = g_pe.ctx.nB[d] - 1; }  // spans every bucket: visit each once
        }
        else
        {
            if ( bLo[d] < 0 ) bLo[d] = 0;
            if ( bHi[d] >= g_pe.ctx.nB[d] ) bHi[d] = g_pe.ctx.nB[d] - 1;
            if ( bLo[d] > bHi[d] ) return false;
        }
    }
    return true;
}


// ---- exact, tie-consistent containment (ps_exact_inside.h) --------------------------------

// Minimum-image displacement of the query point at x (wrapped into the box) to (wrapped) vertex 0 and the rel-space bbox pre-test, then the containment
// decision in three tiers, each deciding only what it provably can: (1) barycentrics on the wrapped geometry outside the tet's
// fineBand; (2) a double classification in the canonical frame outside its own narrower band; (3) the exact predicate. Every
// tier-1/2 decision equals the exact one. bary[] are the interpolation weights (Ax stores edges as rows: bary = inv^T * rel,
// note the [i][v] transpose). Shared by the PS and standard workers.
inline bool pointInTet(double const x[NO_DIM], PosReal const eulerPos[NO_DIM+1][NO_DIM],
                       PosReal const rawPos[NO_DIM+1][NO_DIM], TetTest &T, double const band1,
                       double const inv[NO_DIM][NO_DIM],
                       double const relLo[NO_DIM], double const relHi[NO_DIM],
                       double bary[NO_DIM])
{
    double rel[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        double r = x[d] - double(eulerPos[0][d]);
        if ( g_pe.ctx.periodic )
        {
            if (r >  0.5 * g_pe.ctx.boxLen[d]) r -= g_pe.ctx.boxLen[d];
            if (r < -0.5 * g_pe.ctx.boxLen[d]) r += g_pe.ctx.boxLen[d];
        }
        if ( r < relLo[d] || r > relHi[d] ) return false;
        rel[d] = r;
    }

    // tier 1: the wrapped-geometry barycentrics (also the interpolation weights)
    int const fine = fineClassify( inv, rel, band1, bary );
    if ( fine != 0 ) return fine > 0;

    // tiers 2 and 3 in the canonical frame (bary[] already holds the tier-1 weights)
    double pc[NO_DIM];
    canonicalQuery( g_pe.ctx.canon, x, pc );
    return canonicalInside( g_pe.ctx.canon, rawPos, T, pc );
}


// Threads for one triangulation's point evaluation: every core when this is the only triangulation being processed; inside the
// partitioned PS loop the cores left per partition, so the two levels never oversubscribe (thread_count.h). std::thread, as
// a nested OpenMP region is disabled by default. LAMINA_PTS_THREADS pins it.
int pointEvalThreads()
{
    return coresPerTeam( "LAMINA_PTS_THREADS" );
}

// Runs work(cell, hits) over every finite cell of dt (or only g_pe.cellList when the server narrowed a request) with nThreads
// threads, each taking every nThreads-th block of 256 cells. Each thread's HitSink hands its packed records to the shared
// store in blocks; record order is irrelevant: finalize sorts every point's records, so any order gives identical outputs.
template <typename Work>
void forEachCellParallel(DT &dt, int nThreads, Work work)
{
    size_t const BLOCK = 256;
    if ( g_pe.cellList )   // a small candidate list is not worth a thread per block
        nThreads = int( std::min<size_t>( size_t(std::max(1, nThreads)), g_pe.cellList->size() / (8 * BLOCK) + 1 ) );
    size_t const nT = size_t( std::max(1, nThreads) );
    std::vector<HitSink> hits( nT );
    for (HitSink &h : hits) h.part = g_curPartition;   // this thread's partition, for the worker threads below
    std::vector<std::exception_ptr> errors( nT );

    auto run = [&](int t)
    {
        try
        {
            if ( g_pe.cellList )
            {
                std::vector<Cell_handle> const &list = *g_pe.cellList;
                for (size_t b = size_t(t) * BLOCK; b < list.size(); b += nT * BLOCK)
                    for (size_t i = b; i < std::min(b + BLOCK, list.size()); ++i)
                    {
                        Cell_handle cell = list[i];
                        work( cell, hits[size_t(t)] );
                    }
                return;
            }
            size_t idx = 0;
            for (PSFiniteCellIterator itC = PS_PE_FINITE_BEGIN(dt); itC != PS_PE_FINITE_END(dt); ++itC, ++idx)
            {
                if ( ( (idx / BLOCK) % nT ) != size_t(t) ) continue;
                Cell_handle cell = itC;
                work( cell, hits[size_t(t)] );
            }
        }
        catch (...) { errors[size_t(t)] = std::current_exception(); }
    };

    if ( nT <= 1 )
        run(0);
    else
    {   // a fixed team beside the partition loop's other work: its cores counted in the core pool while it runs, so the
        // pooled loops of the other partitions in flight do not take them as free (thread_count.h CorePool::Hold)
        CorePool::Hold const hold( int(nT) - 1 );
        std::vector<std::thread> pool;
        pool.reserve( nT - 1 );
        for (size_t t = 1; t < nT; ++t)
            pool.emplace_back( run, int(t) );
        run(0);
        for (std::thread &th : pool) th.join();
    }
    for (std::exception_ptr const &e : errors)
        if ( e ) std::rethrow_exception( e );

    for (HitSink &h : hits)                 // the last, partial blocks
        h.flush();
}


// Reads the sample-point file: text ("x y z" per line) or raw binary (float64, N x 3,
// row-major, native little-endian, no header), auto-detected from the leading bytes.
static void readSamplePoints(std::string const &filename, std::vector<double> &points)
{
    std::ifstream file( filename.c_str(), std::ios::binary );
    if ( not file )
        throwError( "Cannot open the '--sample-points' file '", filename, "'." );
    file.seekg( 0, std::ios::end );
    size_t const fileSize = size_t( file.tellg() );
    file.seekg( 0, std::ios::beg );
    if ( fileSize == 0 )
        throwError( "The '--sample-points' file '", filename, "' is empty." );

    char head[4096];
    size_t const headSize = std::min( fileSize, sizeof(head) );
    file.read( head, headSize );
    bool isText = true;
    for (size_t i = 0; i < headSize; ++i)
    {
        char const c = head[i];
        bool const numeric = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.'
                             || c == 'e' || c == 'E' || c == ' ' || c == '\t'
                             || c == '\n' || c == '\r';
        if ( not numeric ) { isText = false; break; }
    }

    if ( isText )
    {
        file.clear();
        file.seekg( 0, std::ios::beg );
        double v[NO_DIM];
        while ( file >> v[0] )
        {
            for (int d = 1; d < NO_DIM; ++d)
                if ( not (file >> v[d]) )
                    throwError( "The '--sample-points' text file '", filename,
                                NO_DIM == 2 ? "' ends mid-point; every line must hold 'x y'."
                                            : "' ends mid-point; every line must hold 'x y z'." );
            for (int d = 0; d < NO_DIM; ++d) points.push_back( v[d] );
        }
    }
    else
    {
        if ( fileSize % (NO_DIM * sizeof(double)) != 0 )
            throwError( "The '--sample-points' file '", filename,
                        NO_DIM == 2 ? "' is not text and its size is not a multiple of 16 bytes -- expected raw float64 x/y pairs (N x 2, no header)."
                                    : "' is not text and its size is not a multiple of 24 bytes -- expected raw float64 x/y/z triplets (N x 3, no header)." );
        points.resize( fileSize / sizeof(double) );
        file.clear();
        file.seekg( 0, std::ios::beg );
        lamina_read( file, points.data(), size_t( fileSize ) );
        if ( not file )
            throwError( "Failed reading the binary '--sample-points' file '", filename, "'." );
    }

    if ( points.empty() )
        throwError( "No sample points found in '", filename, "'." );
    for (size_t i = 0; i < points.size(); ++i)
        if ( not std::isfinite( points[i] ) )
            throwError( "Point ", i / NO_DIM + 1, " of the '--sample-points' file '", filename, "' has a coordinate that is no finite number." );
}

void setQueryRecords();                                                 // defined below

} // namespace psPointEvalDetail


using namespace psPointEvalDetail;


bool psPointEvalActive()
{
    return g_pe.ctx.active;
}


void psPointEvalInit(User_options &userOptions)
{
    MESSAGE::Message message( userOptions.verboseLevel );

    bool const again = g_pe.ctx.active;     // (after a sweep that gave up: its records go)
    g_pe.ctx = Context();
    g_pe.ctx.perStream    = userOptions.psPerStream;
    g_pe.ctx.perStreamIds = userOptions.psPerStreamIds;
    g_pe.ctx.ptsDenGrad   = userOptions.psPtsDenGrad;
    g_pe.ctx.ptsVelGrad   = userOptions.psPtsVelGrad;
#ifdef PHASE_SPACE
    g_pe.ctx.psCaustics   = userOptions.psCaustics;
    g_pe.ctx.ptsLagrangian = userOptions.psPtsLagrangian;
#endif
    g_pe.ctx.ptsScalar    = userOptions.psPtsScalar;
    g_pe.ctx.periodic     = userOptions.periodic;
#ifdef PHASE_SPACE
    // the grid deposit's mass model and velocity weighting: the points follow the grid's conventions (the
    // velocity moments are volume-weighted in every PS-DTFE run; the standard binary keeps the density-weighted
    // reduction, with its one stream per point)
    g_pe.ctx.vertexMass     = userOptions.psVertexMass;
    g_pe.ctx.flatTets       = userOptions.psFlatTets;
    g_pe.ctx.volumeWeighted = true;
    g_pe.ctx.rhoBar       = double( userOptions.averageDensity );   // PS vertex densities are physical
#else
    g_pe.ctx.rhoBar       = 1.;   // standard vertexDensity() already normalizes by averageDensity
                               // (triangulation.cpp: factor = (NO_DIM+1)/averageDensity), so the
                               // interpolated values are rho/rho_bar as-is
#endif
    for (int d = 0; d < NO_DIM; ++d)
    {
        g_pe.ctx.boxLo[d]  = double( userOptions.region[2*d] );
        g_pe.ctx.boxLen[d] = double( userOptions.region[2*d+1] ) - double( userOptions.region[2*d] );
    }

    // Canonical-image frame of the exact containment test (ps_exact_inside.h): the box length
    // is formed with the SAME Real expression as every periodic-copy generator, so
    // canonicalCoord replays their exact float additions.
    g_pe.ctx.canon.init( userOptions );

    // standard binary, single triangulation: a periodic run owns the primary-box image of each
    // boundary tetrahedron (a composite server sets each partition's own box per request)
    g_pe.ctx.own.on = g_pe.ctx.periodic;
    for (int d = 0; d < NO_DIM; ++d)
    {
        g_pe.ctx.own.lo[d] = g_pe.ctx.boxLo[d];
        g_pe.ctx.own.hi[d] = g_pe.ctx.boxLo[d] + g_pe.ctx.boxLen[d];
    }

    g_pe.ctx.active = true;
    if ( userOptions.psServe )
    {
        message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset()
                << " point evaluation server armed (--serve): points arrive per request.\n" << MESSAGE::Flush;
        return;     // installPoints() runs per request (serveLoop)
    }

    std::vector<double> pts;
    readSamplePoints( userOptions.psSamplePointsFile, pts );
    installPoints( std::move(pts) );
    needBuckets( 1 );
    if ( again ) return;

    MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) )
            << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset()
            << " point evaluation at " << MESSAGE::cMagenta() << g_pe.ctx.nPoints << MESSAGE::cReset()
            << " sample points from '" << MESSAGE::cBlue() << userOptions.psSamplePointsFile
            << MESSAGE::cReset() << "'" << MESSAGE::Flush;
    MESSAGE::Message( MESSAGE::shortOnly( userOptions.verboseLevel ) ) << "\n" << MESSAGE::Flush;
    message << " (per-stream density: "
            << MESSAGE::cMagenta() << "dtfe" << MESSAGE::cReset()
            << (g_pe.ctx.vertexMass ? " with the grids' vertex-share masses" : "")
            << (g_pe.ctx.volumeWeighted ? ", volume-weighted stream means" : "")
            << (g_pe.ctx.perStream ? ", writing per-stream records" : "")
            << (g_pe.ctx.perStreamIds ? " + stream ids" : "")
            << (g_pe.ctx.ptsDenGrad ? ", writing density gradients" : "")
            << (g_pe.ctx.ptsVelGrad ? ", writing velocity gradients" : "")
            << (g_pe.ctx.ptsScalar ? ", writing scalar values" : "")
            << (g_pe.ctx.ptsLagrangian ? ", writing Lagrangian positions" : "") << ").\n" << MESSAGE::Flush;
}


/* Partitioned point evaluation in the standard binary (ps_point_eval.h). A tet is OWNED by the partition whose sub-box holds its
   centroid (standardCell). The sub-boxes tile the box (neighbours share the SAME float cut, half-open [lo, hi), both sides
   from one expression in optimalPartitionSplit), so every tet has exactly one owner and the exact containment hands every
   point to one of them. A periodic box's outer faces are the single run's primary-box faces bit for bit; a non-periodic
   one opens to infinity. */
void psPointEvalOwnBox(double const lo[], double const hi[], bool const outerLo[], bool const outerHi[],
                       double ownLo[], double ownHi[])
{
    double const inf = std::numeric_limits<double>::infinity();
    for (int d = 0; d < NO_DIM; ++d)
    {
        ownLo[d] = lo[d];
        ownHi[d] = hi[d];
        if ( outerLo[d] ) ownLo[d] = g_pe.ctx.periodic ? g_pe.ctx.boxLo[d] : -inf;
        // the expression psPointEvalInit gives the single triangulation's own.hi
        if ( outerHi[d] ) ownHi[d] = g_pe.ctx.periodic ? g_pe.ctx.boxLo[d] + g_pe.ctx.boxLen[d] : inf;
    }
}

void psPointEvalSetOwnership(double const *ownLo, double const *ownHi)
{
#ifndef PHASE_SPACE
    if ( ownLo != nullptr and ownHi != nullptr )
    {
        g_pe.ctx.own.on = true;
        for (int d = 0; d < NO_DIM; ++d)
        {
            g_pe.ctx.own.lo[d] = ownLo[d];
            g_pe.ctx.own.hi[d] = ownHi[d];
        }
        g_pe.ctx.ownPartitioned = true;
        return;
    }
    // the single-triangulation default (psPointEvalInit)
    g_pe.ctx.own.on = g_pe.ctx.periodic;
    for (int d = 0; d < NO_DIM; ++d)
    {
        g_pe.ctx.own.lo[d] = g_pe.ctx.boxLo[d];
        g_pe.ctx.own.hi[d] = g_pe.ctx.boxLo[d] + g_pe.ctx.boxLen[d];
    }
#else
    (void)ownLo; (void)ownHi;   // PS-DTFE owns by the Lagrangian centroid (psFilterCell)
#endif
}


namespace psPointEvalDetail {

// a coordinate wrapped into the periodic box
inline double wrapPoint(double const x, int const d)
{
    double v = std::fmod( x - g_pe.ctx.boxLo[d], g_pe.ctx.boxLen[d] );
    if ( v < 0. ) v += g_pe.ctx.boxLen[d];
    return g_pe.ctx.boxLo[d] + v;
}

/* Whether the points make a grid (Context::lattice), which image planes and boxes of cells do: then the coordinates are few, and a
   tetrahedron finds its points by its faces' heights over a row of them instead of trying all around it (latticeReach). The points
   that share two coordinates with the first one give the third axis; the rest must then be where the axes put them, bit for bit. */
static bool findLattice()
{
#if NO_DIM == 3
    Context &C = g_pe.ctx;
    size_t const N = C.nPoints;
    if ( N < 64 ) return false;
    double const *const pos = C.pos.data();
    struct Line { double x; uint32_t p; };
    std::vector<Line> line[3];
    std::mutex m;
    size_t const G = size_t(1) << 18;
    pointTasks( ( N + G - 1 ) / G, N, [&](size_t const g)
    {
        std::vector<Line> mine[3];
        for (size_t p = std::max<size_t>( 1, g * G ), end = std::min( N, ( g + 1 ) * G ); p < end; ++p)
        {
            bool const a = pos[3*p] == pos[0], b = pos[3*p+1] == pos[1], c = pos[3*p+2] == pos[2];
            if ( int(a) + int(b) + int(c) < 2 ) continue;
            int const d = not a ? 0 : not b ? 1 : 2;    // (the first point once more: on the last axis, and seen there below)
            mine[d].push_back( Line{ pos[3*p+size_t(d)], uint32_t(p) } );
        }
        std::lock_guard<std::mutex> const lock( m );
        for (int d = 0; d < 3; ++d) line[d].insert( line[d].end(), mine[d].begin(), mine[d].end() );
    } );
    double cells = 1.;
    for (int d = 0; d < 3; ++d) cells *= double( line[d].size() + 1 );
    if ( cells != double(N) ) return false;
    for (int d = 0; d < 3; ++d)
    {
        line[d].push_back( Line{ pos[d], 0 } );
        std::sort( line[d].begin(), line[d].end(), [](Line const &x, Line const &y) { return x.x < y.x; } );
        for (size_t i = 1; i < line[d].size(); ++i) if ( not ( line[d][i-1].x < line[d][i].x ) ) return false;
    }
    std::atomic<bool> good{ true };
    pointTasks( line[0].size(), N, [&](size_t const i)
    {
        if ( not good ) return;
        for (Line const &y : line[1])
            for (Line const &z : line[2])
            {
                size_t const p = size_t( line[0][i].p ) + y.p + z.p;
                if ( p >= N or pos[3*p] != line[0][i].x or pos[3*p+1] != y.x or pos[3*p+2] != z.x ) { good = false; return; }
            }
    } );
    if ( not good ) return false;
    for (int d = 0; d < 3; ++d)
    {
        PointAxis &A = C.axis[d];
        if ( C.periodic )
        {
            for (Line &l : line[d]) l.x = wrapPoint( l.x, d );
            std::sort( line[d].begin(), line[d].end(), [](Line const &x, Line const &y) { return x.x != y.x ? x.x < y.x : x.p < y.p; } );
        }
        size_t const n = line[d].size();
        A.at.resize( n );
        A.step.resize( n );
        for (size_t i = 0; i < n; ++i) { A.at[i] = line[d][i].x; A.step[i] = line[d][i].p; }
        double const wide = A.at[n-1] - A.at[0];
        A.perUnit = wide > 0. ? double( n - 1 ) / wide : 0.;
    }
    return true;
#else
    return false;
#endif
}

void installPoints(std::vector<double> &&pts)
{
    Context &C = g_pe.ctx;
    C.pos = std::move(pts);
    C.nPoints = C.pos.size() / NO_DIM;
    if ( C.nPoints > size_t(0xFFFFFFFFu) )
        throwError( "Point evaluation supports at most 2^32-1 points per request." );
    C.wrapped = false;
    C.curve.clear();
    C.bucketFloor = -1;
    C.lattice = findLattice();
    setQueryRecords();
}

// periodic box: the query points inside; the per-tetrahedron test uses the minimum-image displacement to vertex 0, mirroring the
// grid deposit's index wrapping
void wrapPoints()
{
    Context &C = g_pe.ctx;
    if ( C.wrapped ) return;
    size_t const G = size_t(1) << 16;
    if ( C.periodic )
        pointTasks( ( C.nPoints + G - 1 ) / G, C.nPoints, [&](size_t const g)
        {
            for (size_t i = g * G, end = std::min( C.nPoints, ( g + 1 ) * G ); i < end; ++i)
                for (int d = 0; d < NO_DIM; ++d) C.pos[i*NO_DIM+size_t(d)] = wrapPoint( C.pos[i*NO_DIM+size_t(d)], d );
        } );
    C.wrapped = true;
}

static void bucketQueryPoints(int const bucketFloor, double const share);

// 'bucketFloor' is the minimum buckets per axis -- the sparse-request case (--serve) wants buckets about tetrahedron-sized, so that
// tetrahedra far from every point are dropped by the cheap occupancy test instead of the full per-tet work.
void needBuckets(int const bucketFloor, double const share)
{
    Context &C = g_pe.ctx;
    if ( C.bucketFloor == bucketFloor and C.bucketShare == share ) return;
    wrapPoints();
    bucketQueryPoints( bucketFloor, share );
    C.bucketFloor = bucketFloor;
    C.bucketShare = share;
}

// Buckets the installed points (~'share' points per bucket, at least 'bucketFloor' layers per axis). A cloud that fills the box takes
// n layers per axis, n^NO_DIM ~ points / share, at most 256. A set with points in at most an eighth of an axis's layers (a plane of
// image points) keeps that axis at n layers and the other axes take finer ones (up to 2048, at most 2^24 buckets), so a small tet
// near the plane tests few points; this changes which points a tet tests, not which contain it.
static void bucketQueryPoints(int const bucketFloor, double const share)
{
    {
        size_t const N = g_pe.ctx.nPoints;
        int n = int( std::pow( double(N) / share, 1. / double(NO_DIM) ) ) + 1;
        if ( n < bucketFloor ) n = bucketFloor;
        if ( n < 1 )   n = 1;
        if ( n > 256 ) n = 256;
        // the layer of point i along axis d in a grid of bInvW[d] layers per unit length (non-periodic points may
        // lie outside the box: the edge layers take them)
        auto layerOf = [&](size_t i, int d) -> int
        {
            int c = int( std::floor( (g_pe.ctx.pos[i*NO_DIM+d] - g_pe.ctx.boxLo[d]) * g_pe.ctx.bInvW[d] ) );
            if ( c < 0 ) c = 0;
            if ( c >= g_pe.ctx.nB[d] ) c = g_pe.ctx.nB[d] - 1;
            return c;
        };
        // the layers that hold points, per axis, at the current nB and bInvW
        auto occupancy = [&](int d) -> std::vector<char>
        {
            std::vector<char> occ( size_t( g_pe.ctx.nB[d] ), 0 );
            for (size_t i = 0; i < N; ++i) occ[ size_t( layerOf(i, d) ) ] = 1;
            return occ;
        };
        bool sparse[NO_DIM];
        double sparseLayers = 1.;
        int nDense = 0;
        for (int d = 0; d < NO_DIM; ++d)
        {
            g_pe.ctx.nB[d]    = n;
            g_pe.ctx.bInvW[d] = double(n) / g_pe.ctx.boxLen[d];
            size_t used = 0;
            for (char const o : occupancy(d)) used += size_t(o);
            sparse[d] = N > 0 and n >= 8 and used * 8 <= size_t(n);
            if ( sparse[d] ) sparseLayers *= double(used);
            else ++nDense;
        }
        if ( nDense > 0 and nDense < NO_DIM )
        {
            double const want = std::pow( std::max( 1., double(N) / share ) / sparseLayers, 1. / double(nDense) );
            double const room = std::pow( double(1u << 24) / sparseLayers, 1. / double(nDense) );
            int const fine = std::max( n, std::min( { int(want), int(room), 2048 } ) );
            for (int d = 0; d < NO_DIM; ++d)
                if ( not sparse[d] )
                {
                    g_pe.ctx.nB[d]    = fine;
                    g_pe.ctx.bInvW[d] = double(fine) / g_pe.ctx.boxLen[d];
                }
        }
        size_t nTotal = 1;
        for (int d = 0; d < NO_DIM; ++d)
        {
            std::vector<char> const occ = occupancy(d);
            g_pe.ctx.bMap[d].assign( occ.size(), -1 );
            g_pe.ctx.bOcc[d].assign( occ.size() + 1, 0 );
            int k = 0;
            for (size_t c = 0; c < occ.size(); ++c)
            {
                if ( occ[c] ) g_pe.ctx.bMap[d][c] = k++;
                g_pe.ctx.bOcc[d][c+1] = k;
            }
            g_pe.ctx.nC[d] = k;
            nTotal *= size_t(k);
        }

        std::vector<size_t> count( nTotal, 0 );
        auto bucketOf = [&](size_t i) -> size_t
        {
            size_t b = 0;
            for (int d = 0; d < NO_DIM; ++d)
                b = b * size_t(g_pe.ctx.nC[d]) + size_t( g_pe.ctx.bMap[d][ size_t( layerOf(i, d) ) ] );
            return b;
        };
        for (size_t i = 0; i < N; ++i)
            count[ bucketOf(i) ]++;
        g_pe.ctx.bucketStart.assign( nTotal + 1, 0 );
        for (size_t b = 0; b < nTotal; ++b)
            g_pe.ctx.bucketStart[b+1] = g_pe.ctx.bucketStart[b] + count[b];
        g_pe.ctx.bucketPts.resize( g_pe.ctx.nPoints );
        std::vector<size_t> fill( g_pe.ctx.bucketStart.begin(), g_pe.ctx.bucketStart.end() - 1 );
        for (size_t i = 0; i < N; ++i)
            g_pe.ctx.bucketPts[ fill[ bucketOf(i) ]++ ] = uint32_t(i);
    }
}

// fresh per-point records and outputs for the installed points
void setQueryRecords()
{
    // fresh records and outputs (finalize fills the out* arrays; the ragged ones append)
    std::vector< std::vector<unsigned char> >().swap( g_pe.ctx.recBlocks );
    std::vector<int>().swap( g_pe.ctx.recBlockPart );
    g_pe.ctx.nRecs = 0;
    if ( Env::flag( "LAMINA_PTS_FULL_RECORDS" ) )     // test switch: store every member, unpacked
        g_pe.ctx.layout.init( true, true, true, true, true );   // packing (tests/ps_point_eval_check.sh compares)
    else
        g_pe.ctx.layout.init( g_pe.ctx.ptsDenGrad, g_pe.ctx.ptsVelGrad, g_pe.ctx.perStreamIds, g_pe.ctx.ptsScalar, g_pe.ctx.ptsLagrangian );
    g_pe.ctx.outRecords.clear();
    g_pe.ctx.outIds.clear();
    g_pe.ctx.outRecGrad.clear();
    g_pe.ctx.outRecScalar.clear();
    g_pe.ctx.outRecLag.clear();
    g_pe.ctx.outOffsets.clear();
    g_pe.ctx.finalized = false;
}

// The buckets of a range [bLo, bHi] per axis (inclusive), in NO_DIM dimensions: the last axis runs
// fastest, and a periodic index wraps.
inline bool firstBucket(int bc[NO_DIM], int const bLo[NO_DIM], int const bHi[NO_DIM])
{
    for (int d = 0; d < NO_DIM; ++d)
    {
        if ( bLo[d] > bHi[d] ) return false;
        bc[d] = bLo[d];
    }
    return true;
}
inline bool nextBucket(int bc[NO_DIM], int const bLo[NO_DIM], int const bHi[NO_DIM])
{
    int d = NO_DIM - 1;
    while ( d >= 0 and ++bc[d] > bHi[d] ) { bc[d] = bLo[d]; --d; }
    return d >= 0;
}
// The bucket of layers bc, or SIZE_MAX when a layer of it holds no point (no bucket).
size_t const NO_BUCKET = SIZE_MAX;
inline size_t bucketIndex(int const bc[NO_DIM])
{
    size_t b = 0;
    for (int d = 0; d < NO_DIM; ++d)
    {
        int const w = g_pe.ctx.periodic ? ((bc[d] % g_pe.ctx.nB[d] + g_pe.ctx.nB[d]) % g_pe.ctx.nB[d]) : bc[d];
        int const m = g_pe.ctx.bMap[d][ size_t(w) ];
        if ( m < 0 ) return NO_BUCKET;
        b = b * size_t(g_pe.ctx.nC[d]) + size_t(m);
    }
    return b;
}

// Whether the layers [lo, hi] of axis d (a periodic range wraps; it spans fewer than nB layers or exactly the
// tetBucketRange's 0 .. nB-1) hold any point.
inline bool layersHoldPoints(int const d, int const lo, int const hi)
{
    int const n = g_pe.ctx.nB[d];
    std::vector<int> const &occ = g_pe.ctx.bOcc[d];
    int const l = g_pe.ctx.periodic ? ((lo % n + n) % n) : lo;
    int const len = hi - lo + 1;
    if ( l + len <= n ) return occ[ size_t(l + len) ] > occ[ size_t(l) ];
    return occ[ size_t(n) ] > occ[ size_t(l) ] or occ[ size_t(l + len - n) ] > 0;
}


// True when any query point lies in the bucket range [bLo, bHi] (periodic ranges wrap). The
// cheap test that lets a tetrahedron with no point anywhere near it skip all per-tet work.
inline bool anyPointInBuckets(int const bLo[NO_DIM], int const bHi[NO_DIM])
{
    for (int d = 0; d < NO_DIM; ++d)                 // an axis whose layers in range hold no point: none
        if ( not layersHoldPoints( d, bLo[d], bHi[d] ) ) return false;
    int bc[NO_DIM];
    for (bool more = firstBucket(bc, bLo, bHi); more; more = nextBucket(bc, bLo, bHi))
    {
        size_t const b = bucketIndex(bc);
        if ( b != NO_BUCKET and g_pe.ctx.bucketStart[b+1] > g_pe.ctx.bucketStart[b] ) return true;
    }
    return false;
}

} // namespace psPointEvalDetail


#ifdef PHASE_SPACE

// The points a CGAL cell tries: those of the buckets that its extent reaches
struct BucketPoints
{
    int bLo[NO_DIM], bHi[NO_DIM];
    bool near(PosReal const eulerPos[NO_DIM+1][NO_DIM], double relLo[NO_DIM], double relHi[NO_DIM])
    {
        return tetBucketRange(eulerPos, relLo, relHi, bLo, bHi) and anyPointInBuckets(bLo, bHi);
    }
    template <class F> void each(F const &f) const
    {
        int bc[NO_DIM];
        for (bool more = firstBucket(bc, bLo, bHi); more; more = nextBucket(bc, bLo, bHi))
        {
            size_t const b = bucketIndex(bc);
            if ( b == NO_BUCKET ) continue;
            for (size_t s = g_pe.ctx.bucketStart[b]; s < g_pe.ctx.bucketStart[b+1]; ++s)
            {
                uint32_t const p = g_pe.ctx.bucketPts[s];
                f( p, &g_pe.ctx.pos[size_t(p)*NO_DIM] );
            }
        }
    }
};

// One cell's streams at the installed points: the per-cell work of interpolatePoints_phaseSpace, on a CGAL cell or on a flat mesh's
// (ps_flat_mesh.h FlatCell, the same reads): the same arithmetic on the same numbers either way. 'points': the points to try, all
// that the cell may hold (which it holds is decided here). onReach() runs once the cell has query points in reach, before its
// vertex data is read (the batch's lazy vertex-mass pass).
template <class CellT, class Points, class OnReach>
inline void phaseSpaceCell(CellT &cell, User_options &userOptions, Box &boxCoordinates, double const avgDens,
                           Points &points, OnReach const &onReach, HitSink &hits)
{
    bool const vertexMass = g_pe.ctx.vertexMass;
    // The CPU grid deposit's filter chain, shared via ps_cell_filter.h (Real/double
    // arithmetic identical to the grid path, so borderline cells classify identically).
    PSCellGeometry geo;
    if ( !psFilterCell(cell, userOptions, boxCoordinates, true, NULL, geo) )
        return;
    bool const useVolumeRatioDensity = geo.useVolumeRatioDensity;
    PosReal (&eulerPos)[NO_DIM+1][NO_DIM] = geo.eulerPos;
    double (&Ax)[NO_DIM][NO_DIM] = geo.Ax;
    double const cellAbsDet = geo.cellAbsDet;

    // Eulerian bounding box (+ exact-test slack); a tetrahedron with no query point in reach skips everything below
    double relLo[NO_DIM], relHi[NO_DIM];
    if ( not points.near(eulerPos, relLo, relHi) ) { return; }
    onReach();

    // double-precision inverse for the evaluation (same zero criterion as above)
    double inv[NO_DIM][NO_DIM];
    if ( not inverseNd(Ax, inv) ) { return; }

    // the tetrahedron's constant density rho_bar * V_lag / V_eul (= m_tet * d! / |det Ax|): a hull
    // cell's density (below) and the second key of the streams' sort (finalizeLoadPoint)
    double denGeo;
    // --ps-caustics: the same per-tetrahedron mask the grid deposit accumulates (fold parity
    // plus the collapse multiplicity from the constant deformation tensor), carried per stream
    // so the reduction can OR the masks of every tetrahedron containing the point.
    PSCausticClass::CausticMask tetCaustic = 0;
    {
        double Lag[NO_DIM][NO_DIM];
        for (int v = 0; v < NO_DIM; ++v)
            for (int i = 0; i < NO_DIM; ++i)
                Lag[v][i] = double(cell->vertex(v+1)->point()[i]) - double(cell->vertex(0)->point()[i]);
        denGeo = avgDens * std::fabs(determinant(Lag)) / cellAbsDet;
        // --ps-vertex-mass (the grid's conventions): times the mean mass-model ratio of the vertices (above)
        if ( vertexMass )
        {
            double c = 0.;
            for (int v = 0; v <= NO_DIM; ++v)
                c += cell->vertex(v)->info().volumeAccumulator();
            denGeo *= c / double( NO_DIM + 1 );
        }
        if (denGeo < 0.) denGeo = 0.;
        if ( g_pe.ctx.psCaustics )
            tetCaustic = (PSCausticClass::CausticMask)
                         ( (geo.cellDet > 0. ? PSCausticClass::BIT_PARITY_POS
                                             : PSCausticClass::BIT_PARITY_NEG)
                           | PSCausticClass::classifyTet( geo.Ax, Lag ) );
    }

    double rho[NO_DIM+1], vel[NO_DIM+1][noVelComp];
    for (int v = 0; v <= NO_DIM; ++v)
    {
        rho[v] = double( cell->vertex(v)->info().density() );
        for (size_t j = 0; j < noVelComp; ++j)
            vel[v][j] = double( cell->vertex(v)->info().velocity(j) );
    }
    // the 'dtfe' vertex densities with the grid's masses: rho_v c_v (prepareVertexMass). It is M(star)/V_eul(star) where all of the
    // star deposits; beside flat tetrahedra it is that times the star's Lagrangian volume over the part of it that deposits, for
    // rho_v takes the volume of the whole star and c_v that of the part
    if ( vertexMass )
        for (int v = 0; v <= NO_DIM; ++v)
            rho[v] *= cell->vertex(v)->info().volumeAccumulator();
    // --pts-scalar: the vertices' scalar values; --ps-per-stream-lagrangian: their Lagrangian positions
    // (the triangulation's own points). A tetrahedron is compact in Lagrangian space, so the
    // differences need no wrap; only the interpolated q is wrapped into the box.
    double scal[NO_DIM+1][noScalarComp], lagV[NO_DIM+1][NO_DIM];
    if ( g_pe.ctx.ptsScalar )
        for (int v = 0; v <= NO_DIM; ++v)
            for (size_t j = 0; j < noScalarComp; ++j)
                scal[v][j] = double( cell->vertex(v)->info().scalar(int(j)) );
    if ( g_pe.ctx.ptsLagrangian )
        for (int v = 0; v <= NO_DIM; ++v)
            for (int d = 0; d < NO_DIM; ++d)
                lagV[v][d] = double( cell->vertex(v)->point()[d] );

    // stored (unwrapped) Eulerian vertex positions: the exact containment test canonicalizes
    // these, so a periodic copy and its original resolve to the same vertex
    PosReal rawPos[NO_DIM+1][NO_DIM];
    for (int v = 0; v <= NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d)
            rawPos[v][d] = cell->vertex(v)->info().eulerianPosition(d);
    TetTest tt;
    double const band1 = fineBand( g_pe.ctx.canon, Ax, cellAbsDet );

    StreamRec rec;
    rec.denGeo = denGeo;
    rec.caustic = tetCaustic;
    for (size_t j = 0; j < noScalarComp; ++j)
        rec.scal[j] = 0.;
    for (int d = 0; d < NO_DIM; ++d)
        rec.lag[d] = 0.;
    for (int v = 0; v <= NO_DIM; ++v)
        rec.ids[v] = 0;
    if ( g_pe.ctx.perStreamIds )
    {
        // sorted ascending: the quadruple is orientation-independent, and identical for the
        // original cell and any periodic image (copies keep the original's ParticleID)
        for (int v = 0; v <= NO_DIM; ++v)
            rec.ids[v] = cell->vertex(v)->info().particleID();
        std::sort( rec.ids, rec.ids + NO_DIM + 1 );
    }
    for (int i = 0; i < NO_DIM; ++i)
        rec.grad[i] = 0.;
    if ( g_pe.ctx.ptsDenGrad && !useVolumeRatioDensity )
    {
        // constant 'dtfe' gradient of this stream: rho(p) = rho_0 + grad . (p - x_0) with
        // bary = (Ax^-1)^T rel  =>  grad_i = sum_v inv[i][v] (rho_{v+1} - rho_0) -- the same
        // affine convention as the velocity gradient below. Hull
        // cells (volume-ratio density) have a constant profile: gradient stays 0.
        for (int i = 0; i < NO_DIM; ++i)
            for (int v = 0; v < NO_DIM; ++v)
                rec.grad[i] += inv[i][v] * (rho[v+1] - rho[0]);
    }
    for (int q = 0; q < NO_DIM*NO_DIM; ++q)
        rec.vgrad[q] = 0.;
    if ( g_pe.ctx.ptsVelGrad )
    {
        // constant velocity gradient of this stream: dv_j/dx_d = sum_v inv[d][v] (vel_{v+1,j} - vel_{0,j}), the same matrix
        // as the grid deposit's velGrad, stored TRANSPOSED: the grid writes it [j*3+d], a point [d*3+j]. The velocity
        // profile is linear on every kept cell (hull cells included), so there is no volume-ratio gate here.
        for (int d = 0; d < NO_DIM; ++d)
            for (size_t j = 0; j < noVelComp; ++j)
                for (int v = 0; v < NO_DIM; ++v)
                    rec.vgrad[d*NO_DIM + j] += inv[d][v] * (vel[v+1][j] - vel[0][j]);
    }

    points.each( [&](uint32_t const p, double const *const x)
    {
        // min-image displacement + bbox pre-test + exact containment (shared helper)
        double bary[NO_DIM];
        if ( not pointInTet(x, eulerPos, rawPos, tt, band1, inv, relLo, relHi, bary) ) return;

        if ( useVolumeRatioDensity )
            rec.denDtfe = denGeo;   // hull cell: vertex densities are undefined (0)
        else
        {
            double dd = rho[0];
            for (int v = 0; v < NO_DIM; ++v)
                dd += bary[v] * (rho[v+1] - rho[0]);
            rec.denDtfe = (dd > 0.) ? dd : 0.;   // a point ON a face can graze negative by rounding
        }
        for (size_t j = 0; j < noVelComp; ++j)
        {
            double vv = vel[0][j];
            for (int v = 0; v < NO_DIM; ++v)
                vv += bary[v] * (vel[v+1][j] - vel[0][j]);
            rec.vel[j] = vv;
        }
        // the scalar and the Lagrangian coordinate follow the SAME affine map as the
        // velocity: q(x) = q_0 + sum_v bary_v (q_{v+1} - q_0) inverts x(q) on this stream
        if ( g_pe.ctx.ptsScalar )
            for (size_t j = 0; j < noScalarComp; ++j)
            {
                double ss = scal[0][j];
                for (int v = 0; v < NO_DIM; ++v)
                    ss += bary[v] * (scal[v+1][j] - scal[0][j]);
                rec.scal[j] = ss;
            }
        if ( g_pe.ctx.ptsLagrangian )
            for (int d = 0; d < NO_DIM; ++d)
            {
                double qq = lagV[0][d];
                for (int v = 0; v < NO_DIM; ++v)
                    qq += bary[v] * (lagV[v+1][d] - lagV[0][d]);
                if ( g_pe.ctx.periodic )
                {
                    double w = std::fmod( qq - g_pe.ctx.boxLo[d], g_pe.ctx.boxLen[d] );
                    if ( w < 0. ) w += g_pe.ctx.boxLen[d];
                    if ( w >= g_pe.ctx.boxLen[d] ) w -= g_pe.ctx.boxLen[d];
                    qq = g_pe.ctx.boxLo[d] + w;
                }
                rec.lag[d] = qq;
            }

        hits.add( p, rec );
    } );
}

/* Collects this partition's stream contributions for every query point. Called once per Lagrangian partition (or once for a
   single-triangulation run) after vertexDensity(); the tessellation is read-only here and concurrent workers synchronize
   only on the short record merge at the end. */
void interpolatePoints_phaseSpace(DT &dt, User_options &userOptions)
{
    if ( not g_pe.ctx.active || dt.number_of_vertices() < NO_DIM + 1 )
        return;

    Box boxCoordinates = userOptions.region;
    double const avgDens = double( userOptions.averageDensity );
    // --ps-vertex-mass (the grid's conventions): the vertices' mass-model ratios. A server ran the pass when it
    // built or loaded the tessellation (a request must not repeat a whole-tessellation pass); a batch partition
    // runs it when its walk first meets a tetrahedron with query points in reach, so the many partitions a plane
    // never reaches skip it. The pass runs once and alone (call_once); the walk reads no field it writes before.
    bool const vertexMassLazy = g_pe.ctx.vertexMass and not userOptions.psServe;
    std::once_flag vertexMassOnce;
    auto const onReach = [&]()
    {
        if ( vertexMassLazy )
            std::call_once( vertexMassOnce, [&]() { prepareVertexMass( dt, userOptions ); } );
    };

    forEachCellParallel( dt, pointEvalThreads(), [&](Cell_handle &cell, HitSink &hits)
    {
        BucketPoints points;
        phaseSpaceCell( cell, userOptions, boxCoordinates, avgDens, points, onReach, hits );
    } );
}

#if NO_DIM == 3
// The points that a flat mesh's cell tries (phaseSpaceCell's 'points'): the candidates found for it. (A cell all outside a non-periodic box
// has none, as in the walks: tetBucketRange)
struct FoundPoints
{
    std::vector<GridPoints::Point> const &found;
    bool near(PosReal const eulerPos[NO_DIM+1][NO_DIM], double relLo[NO_DIM], double relHi[NO_DIM])
    {
        double from[NO_DIM], to[NO_DIM];
        tetReach( eulerPos, relLo, relHi, from, to );
        if ( not g_pe.ctx.periodic )
            for (int d = 0; d < NO_DIM; ++d)
                if ( from[d] - g_pe.ctx.boxLo[d] >= g_pe.ctx.boxLen[d] or to[d] < g_pe.ctx.boxLo[d] ) return false;
        return true;
    }
    template <class F> void each(F const &f) const { for (GridPoints::Point const &q : found) f( q.p, q.x ); }
};
#endif

void interpolatePoints_phaseSpaceFlat(std::vector<FlatWork> const &work, int const bucketFloor, int const threads)
{
    if ( not g_pe.ctx.active ) return;
    Context &C = g_pe.ctx;
    wrapPoints();
#if NO_DIM == 3
    // Loose points look for their cells together with those next to them, each cell then takes all of its own
    bool const loose = not C.lattice;
#else
    bool const loose = false;
    needBuckets( bucketFloor );
#endif
    // the work in shares, handed out in turn over all the partitions
    size_t const SHARE = loose ? 2048 : 1024;
#if NO_DIM == 3
    if ( loose )
    {
        static std::mutex once;                  // (a batch run's partitions come here side by side)
        std::lock_guard<std::mutex> const lock( once );
        double const boxHi[3] = { C.boxLo[0] + C.boxLen[0], C.boxLo[1] + C.boxLen[1], C.boxLo[2] + C.boxLen[2] };
        if ( C.curve.size() != C.nPoints )
        {
            C.curve = alongCurve( C.nPoints, C.boxLo, boxHi, [&](size_t const p, double x[3]) { for (int d = 0; d < 3; ++d) x[d] = C.pos[3*p+size_t(d)]; } );
            C.shareBox.resize( ( C.nPoints + SHARE - 1 ) / SHARE );
            for (size_t s = 0; s < C.shareBox.size(); ++s)
                for (size_t d = 0; d < 3; ++d)
                {
                    double lo = std::numeric_limits<double>::max(), hi = -lo;
                    for (size_t i = s * SHARE; i < std::min( C.nPoints, ( s + 1 ) * SHARE ); ++i) { double const x = C.pos[3*size_t(C.curve[i])+d]; lo = std::min( lo, x ); hi = std::max( hi, x ); }
                    C.shareBox[s][d] = lo; C.shareBox[s][3+d] = hi;
                }
        }
    }
    std::vector<uint32_t> const &order = C.curve;
    (void)bucketFloor;
#endif
    struct Range { size_t work, from, to; };
    std::vector<Range> ranges;
    std::vector<std::atomic<size_t>> left( work.size() );
    for (size_t w = 0; w < work.size(); ++w)
    {
        size_t const n = work[w].mesh->nc == 0 ? 0 : loose ? C.nPoints : work[w].list ? work[w].list->size() : size_t( work[w].mesh->nc ),
                     first = ranges.size();
        for (size_t i = 0; i < n; i += SHARE)
        {
#if NO_DIM == 3
            if ( loose and work[w].tree and not work[w].tree->meets( C.shareBox[i / SHARE].data() ) ) continue;
#endif
            ranges.push_back( Range{ w, i, std::min( i + SHARE, n ) } );
        }
        left[w] = ranges.size() - first;
        if ( ranges.size() == first and work[w].done ) work[w].done();
    }
    auto const onReach = []() {};
    int const part = g_curPartition;
    std::atomic<size_t> next{ 0 };
    int const want = int( std::min<size_t>( size_t( std::max( 1, threads > 0 ? threads : pointEvalThreads() ) ), ranges.size() ) );
    CorePool::Hold const hold( want - 1 );
    parallelRanges( size_t( want ), want, [&](size_t, size_t)
    {
        HitSink hits;
        hits.part = part;
#if NO_DIM == 3
        GridPoints grid;
        FoundPoints points{ grid.found };
        std::vector<uint64_t> pairs;             // (cell << 32 | a point of the share)
        std::vector<double> at;                  // the share's points
#else
        BucketPoints points;
#endif
        for (size_t t; ( t = next++ ) < ranges.size(); )
        {
            Range const &r = ranges[t];
            FlatWork const &W = work[r.work];
            psFlat::FlatMesh const &m = *W.mesh;
            Box boxCoordinates = W.options->region;
            double const avgDens = double( W.options->averageDensity );
            auto evaluate = [&](uint64_t const c)
            {
                psFlat::FlatCell cell{ &m, c };
                phaseSpaceCell( cell, *W.options, boxCoordinates, avgDens, points, onReach, hits );
            };
#if NO_DIM == 3
            if ( loose )
            {
                pairs.clear();
                at.resize( 3 * ( r.to - r.from ) );
                for (size_t i = r.from; i < r.to; ++i) for (size_t d = 0; d < 3; ++d) at[3*(i-r.from)+d] = C.pos[3*size_t(order[i])+d];
                auto add = [&](size_t const k, uint32_t const c)
                {   // (the tree gives a flat cell to every point of its leaf's box)
                    if ( W.tree and C.flatTets and not mayHold( CellCorners( m, c ), &at[3*k] ) ) return;
                    pairs.push_back( ( uint64_t( c ) << 32 ) | uint64_t( k ) );
                };
                if ( W.tree ) W.tree->holding( r.to - r.from, at.data(), add );
                else for (size_t k = 0; k < r.to - r.from; ++k)
                {
                    double const *const x = &at[3*k];
                    auto const b = flatBucket( m, x );
                    for (uint64_t j = b.first; j < b.first + b.second; ++j)
                        if ( mayHold( CellCorners( m, m.imemb[j] ), x ) ) add( k, m.imemb[j] );
                }
                std::sort( pairs.begin(), pairs.end() );
                pairs.erase( std::unique( pairs.begin(), pairs.end() ), pairs.end() );
                for (size_t k = 0; k < pairs.size(); )
                {
                    uint64_t const c = pairs[k] >> 32;
                    grid.found.clear();
                    for (; k < pairs.size() and pairs[k] >> 32 == c; ++k)
                    {
                        size_t const q = size_t( pairs[k] & 0xFFFFFFFFu );
                        grid.found.push_back( GridPoints::Point{ order[r.from+q], { at[3*q], at[3*q+1], at[3*q+2] } } );
                    }
                    evaluate( c );
                }
            }
            else
#endif
            for (size_t i = r.from; i < r.to; ++i)
            {
                uint64_t const c = W.list ? uint64_t( (*W.list)[i] ) : uint64_t( i );
#if NO_DIM == 3
                if ( not grid.look( CellCorners( m, c ) ) ) continue;
#endif
                evaluate( c );
            }
            if ( --left[r.work] == 0 and W.done ) W.done();
        }
        hits.flush();
    } );
}

#else // !PHASE_SPACE

/* Standard-DTFE worker: the tessellation is Eulerian, so a query point has exactly one containing tetrahedron (stream count =
   0/1 coverage; psPointEvalFinalize keeps a 1-record cap as a safety net). It reuses the PS candidate search verbatim; the
   differences: (a) vertex positions are the Delaunay points, min-image-wrapped to vertex 0 as in ps_cell_filter.h; (b) --periodic
   pads the box with particle COPIES, so exactly ONE image of a boundary tet is kept (Eulerian centroid in the primary box);
   (c) there is no Lagrangian volume, so denGeo aliases the 'dtfe' value and the shared sort behaves identically. */

// (standardCell, the per-cell filter it shares with the composite server: ps_point_eval_detail.h)
void interpolatePoints_standardOwn(DT &dt, User_options &userOptions, OwnBox const &own)
{
    if ( not g_pe.ctx.active || dt.number_of_vertices() < NO_DIM + 1 )
        return;

    (void)userOptions;   // box geometry/periodicity already captured in g_pe.ctx at init

    forEachCellParallel( dt, pointEvalThreads(),
                         [&](Cell_handle &cell, HitSink &hits)
    {
        double rho[NO_DIM+1], vel[NO_DIM+1][noVelComp];
        PosReal eulerPos[NO_DIM+1][NO_DIM], rawPos[NO_DIM+1][NO_DIM];
        if ( not standardCell( cell, own, rho, vel, eulerPos, rawPos ) ) { return; }

        // Eulerian edge matrix. Unlike the PS worker (whose stream set must equal the grid deposit's), NO tet is dropped for being
        // small or flat: the Eulerian tessellation tiles the box, so every drop is a hole. Containment is decided exactly
        // regardless of shape (fineBand grows as the tet flattens, handing the decision to the exact tiers) and a guard-free
        // inverse gives the weights; only an exactly zero-volume cell holds no points.
        double relLo[NO_DIM], relHi[NO_DIM];
        int bLo[NO_DIM], bHi[NO_DIM];
        if ( not tetBucketRange(eulerPos, relLo, relHi, bLo, bHi) ) { return; }
        if ( not anyPointInBuckets(bLo, bHi) ) { return; }   // no query point in reach

        double Ax[NO_DIM][NO_DIM];
        for (int v = 0; v < NO_DIM; ++v)
            for (int i = 0; i < NO_DIM; ++i)
                Ax[v][i] = double(eulerPos[v+1][i]) - double(eulerPos[0][i]);
        double inv[NO_DIM][NO_DIM];
        double const absDet = std::fabs( inverse3x3Unguarded(Ax, inv) );
        if ( not (absDet > 0.) || not std::isfinite(absDet) ) { return; }
        TetTest tt;
        double const band1 = fineBand( g_pe.ctx.canon, Ax, absDet );

        StreamRec rec;
        rec.caustic = 0;                    // --ps-caustics is PS-only (no fold parity to report here)
        for (int v = 0; v <= NO_DIM; ++v)
            rec.ids[v] = 0;                 // --ps-per-stream-ids is PS-only (rejected at parsing)
        for (int d = 0; d < NO_DIM; ++d)
            rec.lag[d] = 0.;                // --ps-per-stream-lagrangian is PS-only
        for (size_t j = 0; j < noScalarComp; ++j)
            rec.scal[j] = 0.;
        double scal[NO_DIM+1][noScalarComp];
        if ( g_pe.ctx.ptsScalar )
            for (int v = 0; v <= NO_DIM; ++v)
                for (size_t j = 0; j < noScalarComp; ++j)
                    scal[v][j] = double( cell->vertex(v)->info().scalar(int(j)) );
        for (int i = 0; i < NO_DIM; ++i)
            rec.grad[i] = 0.;
        if ( g_pe.ctx.ptsDenGrad )
        {
            // constant gradient of the linear DTFE profile, same affine convention as PS:
            // rho(p) = rho_0 + grad . (p - x_0), grad_i = sum_v inv[i][v] (rho_{v+1} - rho_0)
            for (int i = 0; i < NO_DIM; ++i)
                for (int v = 0; v < NO_DIM; ++v)
                    rec.grad[i] += inv[i][v] * (rho[v+1] - rho[0]);
        }
        for (int q = 0; q < NO_DIM*NO_DIM; ++q)
            rec.vgrad[q] = 0.;
        if ( g_pe.ctx.ptsVelGrad )
        {
            // the containing tetrahedron's constant velocity gradient, same [d*3+j] layout
            // as the PS worker (exactly one stream per point here, so the 'mean' is it)
            for (int d = 0; d < NO_DIM; ++d)
                for (size_t j = 0; j < noVelComp; ++j)
                    for (int v = 0; v < NO_DIM; ++v)
                        rec.vgrad[d*NO_DIM + j] += inv[d][v] * (vel[v+1][j] - vel[0][j]);
        }

        int bc[NO_DIM];
        for (bool more = firstBucket(bc, bLo, bHi); more; more = nextBucket(bc, bLo, bHi))
        {
            size_t const b = bucketIndex(bc);
            if ( b == NO_BUCKET ) continue;

            for (size_t s = g_pe.ctx.bucketStart[b]; s < g_pe.ctx.bucketStart[b+1]; ++s)
            {
                uint32_t const p = g_pe.ctx.bucketPts[s];

                double bary[NO_DIM];
                if ( not pointInTet(&g_pe.ctx.pos[size_t(p)*NO_DIM], eulerPos, rawPos, tt, band1, inv, relLo, relHi, bary) ) continue;

                double dd = rho[0];
                for (int v = 0; v < NO_DIM; ++v)
                    dd += bary[v] * (rho[v+1] - rho[0]);
                rec.denDtfe = (dd > 0.) ? dd : 0.;   // a point ON a face can graze negative by rounding
                rec.denGeo  = rec.denDtfe;           // no V_lag/V_eul density on the Eulerian tessellation
                for (size_t j = 0; j < noVelComp; ++j)
                {
                    double vv = vel[0][j];
                    for (int v = 0; v < NO_DIM; ++v)
                        vv += bary[v] * (vel[v+1][j] - vel[0][j]);
                    rec.vel[j] = vv;
                }
                if ( g_pe.ctx.ptsScalar )
                    for (size_t j = 0; j < noScalarComp; ++j)
                    {
                        double ss = scal[0][j];
                        for (int v = 0; v < NO_DIM; ++v)
                            ss += bary[v] * (scal[v+1][j] - scal[0][j]);
                        rec.scal[j] = ss;
                    }

                hits.add( p, rec );
            }
        }
    } );   // end cell loop
}

void interpolatePoints_standard(DT &dt, User_options &userOptions)
{
    interpolatePoints_standardOwn( dt, userOptions, g_pe.ctx.own );
}

#endif // PHASE_SPACE


namespace psPointEvalDetail {

// psPointEvalFinalize's counts, for its report
struct FinalizeCounts
{
    size_t covered = 0, multi = 0;
    size_t maxStreams = 0;
    size_t overlapped = 0;                  // standard binary: points inside more than one owned tetrahedron
};

// Finalize, phase 1: the stored entries grouped by TILES of points (tile t: the points t << shift and on): where a tile's records are
// (block << 32 | entry within the block) and whose, in [start[t], start[t+1]). A tile's points are then finished by one thread.
struct RecordTiles
{
    int shift = 12;
    std::vector<size_t>   start;
    std::vector<uint64_t> where;
    std::vector<uint32_t> point;
    size_t tiles() const { return start.size() - 1; }
};

static void finalizeGroupRecords(size_t const N, size_t const E, RecordTiles &T)
{
    while ( ( N >> T.shift ) >= 1024 ) ++T.shift;
    size_t const nT = ( N >> T.shift ) + 1, G = size_t(1) << 18;
    struct Chunk { size_t block, from, to; };
    std::vector<Chunk> chunks;
    size_t R = 0;
    for (size_t b = 0; b < g_pe.ctx.recBlocks.size(); ++b)
    {
        size_t const n = g_pe.ctx.recBlocks[b].size() / E;
        for (size_t k = 0; k < n; k += G) chunks.push_back( Chunk{ b, k, std::min( k + G, n ) } );
        R += n;
    }
    auto pointOf = [&](size_t const b, size_t const k)
    {
        uint32_t pt;
        std::memcpy( &pt, g_pe.ctx.recBlocks[b].data() + k * E, sizeof(uint32_t) );
        return pt;
    };
    // a counting sort: how many each chunk gives each tile, then where they go
    std::vector<size_t> at( chunks.size() * nT, 0 );
    pointTasks( chunks.size(), R, [&](size_t const c)
    {
        for (size_t k = chunks[c].from; k < chunks[c].to; ++k) ++at[c * nT + ( pointOf( chunks[c].block, k ) >> T.shift )];
    } );
    T.start.assign( nT + 1, 0 );
    size_t sum = 0;
    for (size_t t = 0; t < nT; ++t)
    {
        T.start[t] = sum;
        for (size_t c = 0; c < chunks.size(); ++c) { size_t const n = at[c * nT + t]; at[c * nT + t] = sum; sum += n; }
    }
    T.start[nT] = sum;
    T.where.resize( R );
    T.point.resize( R );
    pointTasks( chunks.size(), R, [&](size_t const c)
    {
        size_t *const next = &at[c * nT];
        for (size_t k = chunks[c].from; k < chunks[c].to; ++k)
        {
            uint32_t const pt = pointOf( chunks[c].block, k );
            size_t const to = next[pt >> T.shift]++;
            T.where[to] = ( uint64_t( chunks[c].block ) << 32 ) | uint64_t( k );
            T.point[to] = pt;
        }
    } );
}

// Finalize, phase 2: a point's n records, unpacked into recs (the buffer is reused) and sorted into the strict order.
static void finalizeLoadPoint(uint64_t const *const where, size_t const n, size_t const E, std::vector<StreamRec> &recs)
{
    // strict total order (the 'dtfe' density descending, then denGeo, then the full tie-break) -> the
    // outputs are deterministic and independent of the partition split and thread completion order
    auto recLess = [](StreamRec const &a, StreamRec const &b) -> bool
    {
        if (a.denDtfe != b.denDtfe) return a.denDtfe > b.denDtfe;
        if (a.denGeo  != b.denGeo)  return a.denGeo  > b.denGeo;
        for (size_t j = 0; j < noVelComp; ++j)
            if (a.vel[j] != b.vel[j]) return a.vel[j] < b.vel[j];
        for (int i = 0; i < NO_DIM; ++i)        // all 0 unless --pts-den-grad
            if (a.grad[i] != b.grad[i]) return a.grad[i] < b.grad[i];
        for (int q = 0; q < NO_DIM*NO_DIM; ++q) // all 0 unless --pts-vel-grad
            if (a.vgrad[q] != b.vgrad[q]) return a.vgrad[q] < b.vgrad[q];
        for (int v = 0; v <= NO_DIM; ++v)       // all 0 unless --ps-per-stream-ids; only breaks exact
            if (a.ids[v] != b.ids[v]) return a.ids[v] < b.ids[v];   // den+vel ties, so the ids file
                                                                    // is partition-invariant too
        for (size_t j = 0; j < noScalarComp; ++j)   // all 0 unless --pts-scalar
            if (a.scal[j] != b.scal[j]) return a.scal[j] < b.scal[j];
        for (int d = 0; d < NO_DIM; ++d)             // all 0 unless --ps-per-stream-lagrangian
            if (a.lag[d] != b.lag[d]) return a.lag[d] < b.lag[d];
        return false;
    };

    recs.resize( n );
    for (size_t r = 0; r < n; ++r)
        g_pe.ctx.layout.unpackOne( g_pe.ctx.recBlocks[ size_t(where[r] >> 32) ].data() + (where[r] & 0xFFFFFFFFu) * E
                                + sizeof(uint32_t), recs[r] );
    if ( n > 1 ) std::sort( recs.begin(), recs.end(), recLess );
}

// Finalize, phase 3: point i's outputs from its sorted records -- the stream count, the caustic mask (OR of the
// streams' masks), the moments and the per-stream records.
static void finalizeReducePoint(size_t const i, std::vector<StreamRec> &recs, double const invRhoBar,
                                FinalizeCounts &counts)
{
#ifndef PHASE_SPACE
    // Eulerian tessellation: exactly one containing tet per point, which the exact
    // containment test guarantees even ON shared faces. Kept as a safety net: should a
    // second record ever appear, both interpolate the same continuous field, so keep the
    // deterministic sorted-first one and the coverage count stays an honest 0/1.
    if ( recs.size() > 1 )
    {
        recs.resize( 1 );
        ++counts.overlapped;                // said in the report (phase 4)
    }
#endif

    size_t const nS = recs.size();
    g_pe.ctx.outStreams[i] = int32_t( nS );
    // --ps-caustics: OR the masks of every tetrahedron covering this point. OR is commutative
    // and idempotent, so the result is independent of the partition and thread schedule -- the
    // same guarantee the grid '.caustic' has, and the reason a point ON a fold reports both
    // parities exactly as the enclosing grid cell does.
    if ( g_pe.ctx.psCaustics )
    {
        int mask = 0;
        for (size_t s = 0; s < nS; ++s) mask |= int( recs[s].caustic );
        g_pe.ctx.outCaustic[i] = int32_t( mask );
    }
    if (nS > 0) ++counts.covered;
    if (nS > 1) ++counts.multi;
    if (nS > counts.maxStreams) counts.maxStreams = nS;

    // moments in sorted order (the psDeferNormalization pattern: sums are linear across
    // partitions; the means and the dispersion are formed exactly once, here)
    double W = 0., mom1[noVelComp] = {0.}, mom2[noDispComp] = {0.};
    double momG[NO_DIM*NO_DIM] = {0.};
    double momS[noScalarComp] = {0.};
    for (size_t s = 0; s < nS; ++s)
    {
        double const den = recs[s].denDtfe;
        W += den;
        for (size_t j = 0; j < noVelComp; ++j)
            mom1[j] += den * recs[s].vel[j];
        if ( g_pe.ctx.ptsScalar )
            for (size_t j = 0; j < noScalarComp; ++j)
                momS[j] += den * recs[s].scal[j];
        if ( g_pe.ctx.ptsVelGrad )
            for (int q = 0; q < NO_DIM*NO_DIM; ++q)
                momG[q] += den * recs[s].vgrad[q];
        size_t c = 0;
        for (int a = 0; a < NO_DIM; ++a)
            for (int b = a; b < NO_DIM; ++b)
                mom2[c++] += den * recs[s].vel[a] * recs[s].vel[b];
    }
    g_pe.ctx.outDen[i] = W * invRhoBar;
    if ( g_pe.ctx.ptsDenGrad )
    {
        // gradient of the total ('dtfe') density: sum of the streams' constant gradients,
        // accumulated in the same sorted order as the moments (deterministic across splits)
        double gsum[NO_DIM] = {0.};
        for (size_t s = 0; s < nS; ++s)
            for (int d = 0; d < NO_DIM; ++d)
                gsum[d] += recs[s].grad[d];
        for (int d = 0; d < NO_DIM; ++d)
            g_pe.ctx.outDenGrad[i*NO_DIM + d] = gsum[d] * invRhoBar;
    }
    if ( g_pe.ctx.volumeWeighted and nS > 0 )
    {
        // PS-DTFE (the grid's conventions): the grid weights each stream's velocity, gradient and scalar by the Eulerian volume it
        // fills in the cell, and at a point every stream fills the point equally: the plain mean over the streams (sorted order).
        // The DISPERSION stays the mass-weighted second moment about the mass-weighted mean (see the 'dispersion' field).
        double const invN = 1. / double( nS );
        double sum1[noVelComp] = {0.}, sumG[NO_DIM*NO_DIM] = {0.}, sumS[noScalarComp] = {0.};
        for (size_t s = 0; s < nS; ++s)
        {
            for (size_t j = 0; j < noVelComp; ++j)
                sum1[j] += recs[s].vel[j];
            if ( g_pe.ctx.ptsVelGrad )
                for (int q = 0; q < NO_DIM*NO_DIM; ++q)
                    sumG[q] += recs[s].vgrad[q];
            if ( g_pe.ctx.ptsScalar )
                for (size_t j = 0; j < noScalarComp; ++j)
                    sumS[j] += recs[s].scal[j];
        }
        for (size_t j = 0; j < noVelComp; ++j)
            g_pe.ctx.outVel[i*noVelComp+j] = sum1[j] * invN;
        if ( g_pe.ctx.ptsVelGrad )
            for (int q = 0; q < NO_DIM*NO_DIM; ++q)
                g_pe.ctx.outVelGrad[i*NO_DIM*NO_DIM + q] = sumG[q] * invN;
        if ( g_pe.ctx.ptsScalar )
            for (size_t j = 0; j < noScalarComp; ++j)
                g_pe.ctx.outScalar[i*noScalarComp + j] = sumS[j] * invN;
        if ( nS > 1 and W > 0. )
        {
            double const invW = 1. / W;
            double vm[noVelComp];
            for (size_t j = 0; j < noVelComp; ++j)
                vm[j] = mom1[j] * invW;
            size_t c = 0;
            for (int a = 0; a < NO_DIM; ++a)
                for (int b = a; b < NO_DIM; ++b)
                {
                    double s2 = mom2[c] * invW - vm[a] * vm[b];
                    if (a == b && s2 < 0.) s2 = 0.;   // variance: clamp FP-noise negatives
                    g_pe.ctx.outDisp[i*noDispComp + c] = s2;
                    ++c;
                }
        }
    }
    else if ( W > 0. )
    {
        double const invW = 1. / W;
        for (size_t j = 0; j < noVelComp; ++j)
            g_pe.ctx.outVel[i*noVelComp+j] = mom1[j] * invW;
        if ( g_pe.ctx.ptsVelGrad )
            for (int q = 0; q < NO_DIM*NO_DIM; ++q)
                g_pe.ctx.outVelGrad[i*NO_DIM*NO_DIM + q] = momG[q] * invW;
        // the scalar: the same density-weighted stream mean as the velocity
        if ( g_pe.ctx.ptsScalar )
            for (size_t j = 0; j < noScalarComp; ++j)
                g_pe.ctx.outScalar[i*noScalarComp + j] = momS[j] * invW;
        // a single stream has zero dispersion by definition; skip the moment difference
        // (it would only return ~1e-9 cancellation noise)
        if ( nS > 1 )
        {
            size_t c = 0;
            for (int a = 0; a < NO_DIM; ++a)
                for (int b = a; b < NO_DIM; ++b)
                {
                    double s2 = mom2[c] * invW
                              - g_pe.ctx.outVel[i*noVelComp+a] * g_pe.ctx.outVel[i*noVelComp+b];
                    if (a == b && s2 < 0.) s2 = 0.;   // variance: clamp FP-noise negatives
                    g_pe.ctx.outDisp[i*noDispComp + c] = s2;
                    ++c;
                }
        }
    }

    if ( g_pe.ctx.perStream )
        for (size_t s = 0; s < nS; ++s)
        {
            size_t const at = size_t( g_pe.ctx.outOffsets[i] ) + s;
            double *const rec = &g_pe.ctx.outRecords[at * (1 + noVelComp)];
            rec[0] = recs[s].denDtfe * invRhoBar;
            for (size_t j = 0; j < noVelComp; ++j)
                rec[1+j] = recs[s].vel[j];
            if ( g_pe.ctx.perStreamIds )
                std::copy( recs[s].ids, recs[s].ids + NO_DIM + 1, &g_pe.ctx.outIds[at * (NO_DIM + 1)] );
            if ( g_pe.ctx.ptsDenGrad )
                for (size_t d = 0; d < size_t(NO_DIM); ++d)
                    g_pe.ctx.outRecGrad[at * NO_DIM + d] = recs[s].grad[d] * invRhoBar;
            if ( g_pe.ctx.ptsScalar )
                std::copy( recs[s].scal, recs[s].scal + noScalarComp, &g_pe.ctx.outRecScalar[at * noScalarComp] );
            if ( g_pe.ctx.ptsLagrangian )
                std::copy( recs[s].lag, recs[s].lag + NO_DIM, &g_pe.ctx.outRecLag[at * NO_DIM] );
        }
}

// Finalize, phase 4: the report -- the coverage line and, in the standard binary, the ownership warning.
static void finalizeReport(User_options const &userOptions, size_t const N, FinalizeCounts const &counts)
{
    MESSAGE::Message message( counts.covered < N ? MESSAGE::brief( userOptions.verboseLevel ) : userOptions.verboseLevel );
    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset() << " point evaluation -- "
            << MESSAGE::cMagenta() << counts.covered << "/" << N << MESSAGE::cReset() << " points covered, "
            << MESSAGE::cMagenta() << counts.multi << MESSAGE::cReset() << " multi-stream, max streams "
            << MESSAGE::cMagenta() << counts.maxStreams << MESSAGE::cReset() << "."
            << ( counts.covered < N ? "  (uncovered points lie outside the tessellation or in empty regions)" : "" )
            << "\n" << MESSAGE::Flush;
#ifndef PHASE_SPACE
    // The safety net of phase 3 warns: the Eulerian tessellation gives every point exactly one containing tet (and on a periodic
    // box every point has one). A second record, or none on a periodic box, means a tet was OWNED twice or not at all: by
    // partitions whose padding does not reproduce the tessellation near their faces, or by the two images of a tet across a
    // periodic face, whose centroids come from periodic copies the box shift rounds.
    bool const holes = g_pe.ctx.periodic and counts.covered < N;
    if ( counts.overlapped > 0 or holes )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        if ( counts.overlapped > 0 )
            warning << counts.overlapped << " of " << N << " points lie inside more than one owned tetrahedron (each keeps the "
                    << "first in the deterministic order). ";
        if ( holes )
            warning << ( N - counts.covered ) << " of " << N << " points are covered by none, although the box is periodic. ";
        warning << "Either " << ( g_pe.ctx.ownPartitioned ? "the partitions' '--padding'" : "'--padding'" ) << " is too small "
                << "(increase it), or, for a few points next to a periodic box face, the rounding of the periodic copies made a "
                << "tetrahedron across the face owned by both of its images or by neither.\n" << MESSAGE::EndWarning;
    }
#endif
}

} // namespace psPointEvalDetail


void psPointEvalFinalize(User_options const &userOptions)
{
    if ( not g_pe.ctx.active || g_pe.ctx.finalized )
        return;

    size_t const N = g_pe.ctx.nPoints;
    double const invRhoBar = g_pe.ctx.rhoBar > 0. ? 1. / g_pe.ctx.rhoBar : 1.;

    // the outputs, the records grouped by tiles of points (phase 1), the per-stream outputs
    g_pe.ctx.outDen.assign( N, 0. );
    g_pe.ctx.outVel.assign( N * noVelComp, 0. );
    g_pe.ctx.outDisp.assign( N * noDispComp, 0. );
    g_pe.ctx.outStreams.assign( N, 0 );
    if ( g_pe.ctx.psCaustics )
        g_pe.ctx.outCaustic.assign( N, 0 );
    if ( g_pe.ctx.ptsScalar )
        g_pe.ctx.outScalar.assign( N * noScalarComp, 0. );
    if ( g_pe.ctx.ptsDenGrad )
        g_pe.ctx.outDenGrad.assign( N * NO_DIM, 0. );
    if ( g_pe.ctx.ptsVelGrad )
        g_pe.ctx.outVelGrad.assign( N * NO_DIM*NO_DIM, 0. );

    // The order of a tile's records here is the arrival order; the strict sort of phase 2 makes the output independent of it.
    size_t const E = sizeof(uint32_t) + g_pe.ctx.layout.bytes, totalStreams = g_pe.ctx.nRecs;
    RecordTiles T;
    finalizeGroupRecords( N, E, T );
    if ( g_pe.ctx.perStream )
    {
        // where each point's streams go: as many as it has records (in the standard binary one at most, phase 3)
        std::vector<uint64_t> &to = g_pe.ctx.outOffsets;
        to.assign( N + 1, 0 );
        pointTasks( T.tiles(), totalStreams, [&](size_t const t)
        { for (size_t r = T.start[t]; r < T.start[t+1]; ++r) ++to[size_t( T.point[r] ) + 1]; } );
#ifndef PHASE_SPACE
        for (uint64_t &n : to) n = std::min<uint64_t>( n, 1 );
#endif
        for (size_t i = 0; i < N; ++i) to[i+1] += to[i];
        size_t const S = size_t( to[N] );
        g_pe.ctx.outRecords.resize( S * (1 + noVelComp) );
        if ( g_pe.ctx.perStreamIds )
            g_pe.ctx.outIds.resize( S * (NO_DIM + 1) );
        if ( g_pe.ctx.ptsDenGrad )
            g_pe.ctx.outRecGrad.resize( S * NO_DIM );
        if ( g_pe.ctx.ptsScalar )
            g_pe.ctx.outRecScalar.resize( S * noScalarComp );
        if ( g_pe.ctx.ptsLagrangian )
            g_pe.ctx.outRecLag.resize( S * NO_DIM );
    }

    // every point: its sorted records (phase 2) reduced to its outputs (phase 3), tile by tile
    FinalizeCounts counts;
    std::mutex countsMutex;
    pointTasks( T.tiles(), N + totalStreams, [&](size_t const t)
    {
        size_t const first = t << T.shift, end = std::min( N, ( t + 1 ) << T.shift ), n = T.start[t+1] - T.start[t];
        std::vector<uint32_t> at( end - first + 2, 0 );     // the tile's records by point: point first + i's from at[i] to at[i+1]
        std::vector<uint64_t> where( n );
        for (size_t r = T.start[t]; r < T.start[t+1]; ++r) ++at[T.point[r] - first + 2];
        for (size_t i = 2; i < at.size(); ++i) at[i] += at[i-1];
        for (size_t r = T.start[t]; r < T.start[t+1]; ++r) where[at[T.point[r] - first + 1]++] = T.where[r];
        FinalizeCounts mine;
        std::vector<StreamRec> recs;        // one point's records, unpacked (the buffer is reused)
        for (size_t i = first; i < end; ++i)
        {
            finalizeLoadPoint( where.data() + at[i-first], at[i-first+1] - at[i-first], E, recs );
            finalizeReducePoint( i, recs, invRhoBar, mine );
        }
        std::lock_guard<std::mutex> const lock( countsMutex );
        counts.covered += mine.covered;
        counts.multi += mine.multi;
        counts.maxStreams = std::max( counts.maxStreams, mine.maxStreams );
        counts.overlapped += mine.overlapped;
    } );
    std::vector< std::vector<unsigned char> >().swap( g_pe.ctx.recBlocks );
    std::vector<int>().swap( g_pe.ctx.recBlockPart );
    g_pe.ctx.nRecs = 0;
    g_pe.ctx.finalized = true;

    finalizeReport( userOptions, N, counts );   // phase 4
}


void psPointEvalWriteOutputs(User_options const &userOptions)
{
    if ( not g_pe.ctx.active || not g_pe.ctx.finalized )
        return;

    MESSAGE::Message message( userOptions.verboseLevel );

    auto writeRaw = [&userOptions](std::string const &ext, void const *data, size_t bytes,
                                   char const *what)
    {
        std::string const name = userOptions.outputFilename + ext;
        // staged as '<file>.part.<pid>' (or rescued) with the grids, renamed by main.cpp (output_staging.h)
        std::string path = outputStagePath( name );
        std::ofstream f( path.c_str(), std::ios::binary | std::ios::trunc );
        if ( not f )
        {
            path = outputStageRetry( name );
            if ( not path.empty() ) f.open( path.c_str(), std::ios::binary | std::ios::trunc );
        }
        if ( not f.is_open() )
            throwError( "Cannot open the point-evaluation output file '", name, "'." );
        gridCopies::write( f, path, std::ios::binary, [&]() { lamina_write( f, data, size_t( bytes ) ); } );
        if ( not f )
            throwError( "Failed writing the point-evaluation output file '", name, "'." );
        MESSAGE::Message m( userOptions.verboseLevel );
        m << "Writing the " << what << " to the file '" << MESSAGE::cBlue() << name
          << MESSAGE::cReset() << "' ... Done.\n" << MESSAGE::Flush;
    };

    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset()
            << " writing the point-evaluation outputs (raw binary):\n" << MESSAGE::Flush;
    writeRaw( ".pts_den",     g_pe.ctx.outDen.data(),     g_pe.ctx.outDen.size()     * sizeof(double),
              "point densities (float64, rho/rho_bar)" );
    writeRaw( ".pts_vel",     g_pe.ctx.outVel.data(),     g_pe.ctx.outVel.size()     * sizeof(double),
              NO_DIM == 2 ? "point mean velocities (float64 x 2)" : "point mean velocities (float64 x 3)" );
    writeRaw( ".pts_velDisp", g_pe.ctx.outDisp.data(),    g_pe.ctx.outDisp.size()    * sizeof(double),
              NO_DIM == 2 ? "point velocity dispersion tensors (float64 x 3, xx xy yy)"
                          : "point velocity dispersion tensors (float64 x 6, xx xy xz yy yz zz)" );
    writeRaw( ".pts_streams", g_pe.ctx.outStreams.data(), g_pe.ctx.outStreams.size() * sizeof(int32_t),
              "point stream counts (int32)" );
    if ( g_pe.ctx.psCaustics )
        writeRaw( ".pts_caustic", g_pe.ctx.outCaustic.data(), g_pe.ctx.outCaustic.size() * sizeof(int32_t),
                  "point caustic masks (int32; bits as in '.causticClass', both parity bits = fold)" );
    if ( g_pe.ctx.ptsDenGrad )
        writeRaw( ".pts_denGrad", g_pe.ctx.outDenGrad.data(), g_pe.ctx.outDenGrad.size() * sizeof(double),
                  NO_DIM == 2 ? "point density gradients (float64 x 2, d(rho/rho_bar)/dx_i, 'dtfe' profile)"
                              : "point density gradients (float64 x 3, d(rho/rho_bar)/dx_i, 'dtfe' profile)" );
    if ( g_pe.ctx.ptsVelGrad )
        writeRaw( ".pts_velGrad", g_pe.ctx.outVelGrad.data(), g_pe.ctx.outVelGrad.size() * sizeof(double),
                  g_pe.ctx.volumeWeighted
                  ? ( NO_DIM == 2 ? "point velocity gradients (float64 x 4, [d*2+j] = dv_j/dx_d, equal-volume stream mean)"
                                  : "point velocity gradients (float64 x 9, [d*3+j] = dv_j/dx_d, equal-volume stream mean)" )
                  : ( NO_DIM == 2 ? "point velocity gradients (float64 x 4, [d*2+j] = dv_j/dx_d, density-weighted stream mean)"
                                  : "point velocity gradients (float64 x 9, [d*3+j] = dv_j/dx_d, density-weighted stream mean)" ) );
    if ( g_pe.ctx.ptsScalar )
        writeRaw( ".pts_scalar", g_pe.ctx.outScalar.data(), g_pe.ctx.outScalar.size() * sizeof(double),
                  g_pe.ctx.volumeWeighted ? "point scalar values (float64, equal-volume mean over the streams)"
                                       : "point scalar values (float64, density-weighted mean over the streams)" );
    if ( g_pe.ctx.perStream )
    {
        writeRaw( ".pts_stream_offsets", g_pe.ctx.outOffsets.data(),
                  g_pe.ctx.outOffsets.size() * sizeof(uint64_t),
                  "per-stream record offsets (uint64, N+1)" );
        writeRaw( ".pts_stream_records", g_pe.ctx.outRecords.data(),
                  g_pe.ctx.outRecords.size() * sizeof(double),
                  NO_DIM == 2 ? "per-stream records (float64 x 3: density, vx, vy; density-descending)"
                              : "per-stream records (float64 x 4: density, vx, vy, vz; density-descending)" );
        if ( g_pe.ctx.perStreamIds )
            writeRaw( ".pts_stream_ids", g_pe.ctx.outIds.data(),
                      g_pe.ctx.outIds.size() * sizeof(uint64_t),
                      NO_DIM == 2 ? "per-stream identities (uint64 x 3: sorted Lagrangian-vertex ParticleIDs)"
                                  : "per-stream identities (uint64 x 4: sorted Lagrangian-vertex ParticleIDs)" );
        if ( g_pe.ctx.ptsDenGrad )
            writeRaw( ".pts_stream_dengrad", g_pe.ctx.outRecGrad.data(),
                      g_pe.ctx.outRecGrad.size() * sizeof(double),
                      NO_DIM == 2 ? "per-stream density gradients (float64 x 2, 'dtfe' profile)"
                                  : "per-stream density gradients (float64 x 3, 'dtfe' profile)" );
        if ( g_pe.ctx.ptsScalar )
            writeRaw( ".pts_stream_scalar", g_pe.ctx.outRecScalar.data(),
                      g_pe.ctx.outRecScalar.size() * sizeof(double),
                      "per-stream scalar values (float64)" );
        if ( g_pe.ctx.ptsLagrangian )
            writeRaw( ".pts_stream_lagpos", g_pe.ctx.outRecLag.data(),
                      g_pe.ctx.outRecLag.size() * sizeof(double),
                      NO_DIM == 2 ? "per-stream Lagrangian coordinates (float64 x 2, the initial position of each stream's matter)"
                                  : "per-stream Lagrangian coordinates (float64 x 3, the initial position of each stream's matter)" );
    }
}


/* ---- '--resume' with '--sample-points' --------------------------------------------------------------------------------
   Every stream-record block carries its partition, and a checkpoint (partition_checkpoint.h) writes, BEFORE its manifest, one
   file per merged partition not saved yet (<checkpoint dir>/points.<i>: text header, then the entries), once each (temp file,
   fsync, rename). '--resume' reads them back and skips those partitions; finalize sorts each point's records strictly before
   any sum, so outputs are byte-identical to an uninterrupted run's. The STANDARD binary shares the format ('DTFE-PS-POINTS 1'). */

namespace psPointEvalDetail {

static char const *const POINTS_MAGIC = "DTFE-PS-POINTS 1";

static std::string pointsPath(std::string const &dir, size_t pi)
{
    return dir + "/points." + std::to_string( pi );
}

// the (data, bytes) of every stored block of each partition to save, taken under the store's lock: another
// partition's flush may move the block VECTORS (the outer vector grows), never their buffers, and a saved
// partition's blocks are complete (it merged after its cell walk flushed every sink)
static std::vector< std::vector< std::pair<unsigned char const *, size_t> > >
blocksToSave(std::vector<char> const &merged, std::vector<char> const &saved)
{
    std::vector< std::vector< std::pair<unsigned char const *, size_t> > > parts( merged.size() );
    std::lock_guard<std::mutex> lock( g_pe.mergeMutex );
    for (size_t k = 0; k < g_pe.ctx.recBlocks.size(); ++k)
    {
        int const p = g_pe.ctx.recBlockPart[k];
        if ( p < 0 or size_t(p) >= merged.size() or not merged[size_t(p)] or saved[size_t(p)] ) continue;
        parts[size_t(p)].push_back( std::make_pair( g_pe.ctx.recBlocks[k].data(), g_pe.ctx.recBlocks[k].size() ) );
    }
    return parts;
}

} // namespace psPointEvalDetail


void psPointEvalSetPartition(int const partition)
{
    g_curPartition = partition;
}

double psPointEvalUnsavedBytes(std::vector<char> const &merged, std::vector<char> const &saved)
{
    if ( not g_pe.ctx.active ) return 0.;
    double bytes = 0.;
    for (auto const &part : blocksToSave( merged, saved ))
        for (auto const &b : part) bytes += double( b.second );
    return bytes;
}

bool psPointEvalSavePartitions(std::string const &dir, std::string const &keyHash, std::vector<char> const &merged,
                               std::vector<char> &saved, std::string &why)
{
    if ( not g_pe.ctx.active ) return true;
    size_t const E = sizeof(uint32_t) + g_pe.ctx.layout.bytes;
    auto const parts = blocksToSave( merged, saved );
    for (size_t pi = 0; pi < merged.size(); ++pi)
    {
        if ( not merged[pi] or saved[pi] ) continue;
        size_t bytes = 0;
        for (auto const &b : parts[pi]) bytes += b.second;
        std::ostringstream h;
        h << POINTS_MAGIC << "\nhash " << keyHash << "\npartition " << pi << "\npoints " << g_pe.ctx.nPoints
          << "\nentry_bytes " << E << "\nrecords " << bytes / E << "\nheader-end\n";
        std::string const header = h.str();
        std::string const path = pointsPath( dir, pi );
        std::string const tmp = path + ".tmp." + std::to_string( long( ::getpid() ) );
        FILE *f = std::fopen( tmp.c_str(), "wb" );
        if ( not f ) { why = "cannot write '" + tmp + "': " + std::strerror( errno ); return false; }
        bool ok = std::fwrite( header.data(), 1, header.size(), f ) == header.size();
        for (auto const &b : parts[pi])
            if ( ok ) ok = std::fwrite( b.first, 1, b.second, f ) == b.second;
        ok = ok and std::fflush( f ) == 0 and ::fsync( ::fileno( f ) ) == 0;
        int const err = errno;
        ok = ( std::fclose( f ) == 0 ) and ok;
        if ( not ok or lamina_rename( tmp.c_str(), path.c_str() ) != 0 )
        {
            why = "writing the point records '" + tmp + "' failed: " + std::strerror( ok ? errno : err );
            std::remove( tmp.c_str() );
            return false;
        }
        saved[pi] = 1;
    }
    return true;
}

bool psPointEvalLoadPartitions(std::string const &dir, std::string const &keyHash, std::vector<char> const &merged,
                               std::string &why)
{
    if ( not g_pe.ctx.active ) return true;
    size_t const E = sizeof(uint32_t) + g_pe.ctx.layout.bytes;
    size_t const CHUNK = std::max<size_t>( 1, HitSink::FLUSH_BYTES / E ) * E;   // blocks the size the sinks hand over
    for (size_t pi = 0; pi < merged.size(); ++pi)
    {
        if ( not merged[pi] ) continue;
        std::string const path = pointsPath( dir, pi );
        std::ifstream in( path, std::ios::binary );
        if ( not in ) { why = "the point records of partition " + std::to_string( pi ) + " ('" + path + "') are missing"; return false; }
        std::string line;
        std::string hash;
        long long part = -1, points = -1, entry = -1, records = -1;
        bool ended = false;
        if ( not std::getline( in, line ) or line != POINTS_MAGIC ) { why = "'" + path + "' is not a point-record file"; return false; }
        while ( std::getline( in, line ) )
        {
            if ( line == "header-end" ) { ended = true; break; }
            std::istringstream ls( line );
            std::string tag;
            ls >> tag;
            if ( tag == "hash" ) ls >> hash;
            else if ( tag == "partition" ) ls >> part;
            else if ( tag == "points" ) ls >> points;
            else if ( tag == "entry_bytes" ) ls >> entry;
            else if ( tag == "records" ) ls >> records;
        }
        if ( not ended ) { why = "the header of '" + path + "' is incomplete"; return false; }
        if ( hash != keyHash or part != (long long)pi )
        { why = "'" + path + "' belongs to another run or partition (key hash " + hash + ", this run " + keyHash + ")"; return false; }
        if ( points != (long long)g_pe.ctx.nPoints or entry != (long long)E or records < 0 )
        {
            why = "'" + path + "' holds " + std::to_string( points ) + " points with " + std::to_string( entry ) + "-byte "
                  "entries, this run " + std::to_string( g_pe.ctx.nPoints ) + " and " + std::to_string( E ) + " (another sample-point "
                  "file or record layout, e.g. LAMINA_PTS_FULL_RECORDS)";
            return false;
        }
        long long const start = (long long)in.tellg();
        struct stat st;
        if ( ::stat( path.c_str(), &st ) != 0 or (unsigned long long)st.st_size != (unsigned long long)start + (unsigned long long)records * E )
        { why = "'" + path + "' is not the size its header lists (cut or damaged)"; return false; }
        size_t left = size_t( records ) * E;
        while ( left > 0 )
        {
            size_t const n = std::min( left, CHUNK );
            std::vector<unsigned char> blk( n );
            if ( not in.read( reinterpret_cast<char *>( blk.data() ), std::streamsize( n ) ) )
            { why = "reading '" + path + "' failed"; return false; }
            for (size_t k = 0; k < n; k += E)
            {
                uint32_t pt;
                std::memcpy( &pt, blk.data() + k, sizeof(uint32_t) );
                if ( size_t( pt ) >= g_pe.ctx.nPoints ) { why = "'" + path + "' names a point beyond this run's"; return false; }
            }
            std::lock_guard<std::mutex> lock( g_pe.mergeMutex );
            g_pe.ctx.recBlocks.push_back( std::move( blk ) );
            g_pe.ctx.recBlockPart.push_back( int( pi ) );
            g_pe.ctx.nRecs += n / E;
            left -= n;
        }
    }
    return true;
}

void psPointEvalRemoveUnsaved(std::string const &dir, std::vector<char> const &saved)
{
    DIR *d = ::opendir( dir.c_str() );
    if ( not d ) return;
    std::vector<std::string> stale;
    while ( dirent *e = ::readdir( d ) )
    {
        std::string const n = e->d_name;
        if ( n.rfind( "points.", 0 ) != 0 or n.find( ".tmp." ) != std::string::npos ) continue;
        char *end = nullptr;
        unsigned long long const pi = std::strtoull( n.c_str() + 7, &end, 10 );
        if ( end == n.c_str() + 7 or *end != '\0' ) continue;
        if ( pi >= saved.size() or not saved[size_t(pi)] ) stale.push_back( dir + "/" + n );
    }
    ::closedir( d );
    for (auto const &s : stale) std::remove( s.c_str() );
}
