/* '--serve' (both binaries): the point-evaluation server over stdin/stdout, one tessellation or a COMPOSITE of partition
   tessellations, plus the partitions' occupancy maps (which a batch '--grid-window' run reads too). Every request is answered by
   the '--sample-points' machinery of ps_point_eval.cc, so an answer is bit-identical to a batch run's. */

#include "ps_point_eval_detail.h"

#include "tessellation_cache.h"
#include "cell_chunks.h"
#include "../auto_tune.h"

#include <atomic>
#include <chrono>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include "../env_knobs.h"
#include "../run_mode.h"
#include "ps_flat_partition.h"
#include "ps_point_flat.h"
#include "ps_flat_window.h"


/* --serve protocol (client: python/dtfelib/estimator.py). Integers little-endian, doubles native. Server -> client once: "DTFESRV2", uint32 flags
   (bit0 PS build, 1 per-stream, 2 per-stream-ids, 3 den-grad, 4 vel-grad, 5 caustics, 6 reserved 0, 7 periodic, 8 scalar,
   9 per-stream-lagrangian, 10 composite, 11 2D), uint32 S (scalar components), uint64 vertex count, double region[2 NO_DIM],
   uint32 partitions, uint32 resident. Per request: uint64 n (0 or closing stdin ends), double xyz[n NO_DIM]; the reply is
   "DTFEPTS1", n, R, then the '.pts_*' arrays in the order of the writer below; a rejected request gets "DTFEERR1", length, text. */

namespace psPointEvalDetail {

// The server's cell index: every finite cell registered in the buckets its Eulerian bounding box overlaps (wrapped and padded
// like tetBucketRange, so a containing cell is always in its point's bucket). A small request lists only the cells of its points'
// buckets (deduplicated by a per-request stamp); identical per-cell work on a superset of the containing cells keeps answers
// bit-identical to a full walk.
struct ServeIndex
{
    int    n[NO_DIM];
    double invW[NO_DIM];
    std::vector<Cell_handle> cells;     // every finite cell
    std::vector<size_t>   start;        // CSR over buckets: members[start[b] .. start[b+1])
    std::vector<uint32_t> members;      // indices into 'cells'
    std::vector<uint32_t> stamp;        // per cell: the last request that listed it
    uint32_t request = 0;
};

/* ---- composite '--serve' (--serve + --partition) ---------------------------------------------------------------------------
   Boxes that do not fit in memory are served as ONE tessellation by the run's usual partitions (Lagrangian sub-boxes in PS-DTFE,
   Eulerian ones in the standard binary: OwnBox), so the union of the owned tetrahedra is the single tessellation's and an answer
   is bit-identical to a single server's (records are sorted before any reduction). Routing: each partition has an OCCUPANCY map,
   one bit per bucket of a coarse OCC_N grid. With '--tessellation-cache' at most 'resident' partitions are in memory (LRU). */

static const int OCC_N = 64;                 // occupancy buckets per axis (32 KB per partition)
// A partition's cell index is built only once it has answered this many requests by walking its cells while in memory.
// Fitted on TNG100-3-Dark's partitions: building it on the first request would slow the first zoom, and an evicted partition
// would rebuild it every time.
static const uint64_t INDEX_AFTER_WALKS = 8;
// What looking up one loose point in the flat meshes' own indices costs, and each cell found there, in cells put into a search tree
static const double CELLS_PER_LOOK = 400., CELLS_PER_MEMBER = 0.2;
// ... and in a tree, and each leaf read there, in cells that a grid of points goes over
static const double CELLS_PER_TREE_LOOK = 2., CELLS_PER_LEAF = 1.;
// Memory of a resident partition, for the automatic resident set: its tessellation per vertex (fitted on the server's RSS with
// 8 resident partitions; the figures of auto_tune.h autoTuneServe) and, before one is built, its cell index per vertex.
#ifdef PHASE_SPACE
static const double SERVE_TRI_BYTES_PER_VERTEX = 666.;
#else
static const double SERVE_TRI_BYTES_PER_VERTEX = 648.;
#endif
static const double SERVE_INDEX_BYTES_PER_VERTEX = 192.;
static const size_t OCC_WORDS = ( NO_DIM == 2 ? size_t(OCC_N) * OCC_N : size_t(OCC_N) * OCC_N * OCC_N ) / 64;
static const char OCC_MAGIC[8] = { 'D','T','F','E','O','C','C','1' };
static const char OCC_ALPHA_TAG[4] = { 'O','C','C','A' };

struct ServePart
{
    User_options opts;                       // this partition's options: its ownership + cache identity
    OwnBox own;                              // standard binary: the Eulerian box it owns
    std::vector<uint64_t> occ;               // occupancy bits (OCC_WORDS words); empty = owns nothing
    std::unique_ptr<DT> dt;                  // resident tessellation, or null (in the cache only)
#ifdef PHASE_SPACE
    std::unique_ptr<psFlat::FlatArrays> held; // without a cache: the arrays 'flat' reads then, with the tree in place of an index
    std::unique_ptr<psFlat::FlatMesh> flat;  // its flat mesh, mapped ('--flat-mesh') or in memory (then dt stays null)
#if NO_DIM == 3
    std::unique_ptr<CellTree> tree;          // ... and the search tree over it (compositeEvaluateFlat)
#endif
#endif
    std::unique_ptr<ServeIndex> index;       // its cell index (see INDEX_AFTER_WALKS)
    uint64_t walks = 0;                      // requests answered by walking it since it was loaded
    double indexBytes = 0.;                  // its cell index's arrays, while it has one
    uint64_t lastUse = 0;
    uint64_t nVertices = 0;
    bool cached = false;                     // a valid cache file exists: may be dropped and reloaded
    bool flatReady() const
    {
#ifdef PHASE_SPACE
        return bool( flat );
#else
        return false;
#endif
    }
};

struct Composite
{
    std::vector<ServePart> parts;
    int verbose = 1;
    std::mutex logMutex;
    int done = 0;
    uint64_t clock = 0;
    size_t maxResident = 1;                  // cap on resident CACHED partitions (uncached ones are pinned)
    bool byBytes = false;                    // automatic: as many as fit in budgetBytes (else maxResident)
    double budgetBytes = 0.;
    double indexPerVertex = SERVE_INDEX_BYTES_PER_VERTEX;   // the last built index's, per vertex
    bool flat = false;                       // '--flat-mesh': partitions answered from their flat meshes
    double looked = 0.;                      // loose points looked up in the flat meshes' own indices so far
};

// The servers' state, ONE instance (g_serve): the protocol channel, '--serve-progress' and the composite server.
// (What they share with the point evaluation is ps_point_eval_detail.h's g_pe.)
struct ServeState
{
    int       fd = -1;               // the protocol channel: a private duplicate of the original stdout
    bool      progress = false;      // '--serve-progress' (serveProgress)
    Composite comp;                  // the composite server's partitions and resident set
};
static ServeState g_serve;

} // namespace psPointEvalDetail


using namespace psPointEvalDetail;

void psServeRedirectStdout()
{
    std::cout.flush();
    std::fflush( stdout );
    int const fd = ::dup( STDOUT_FILENO );
    if ( fd < 0 || ::dup2( STDERR_FILENO, STDOUT_FILENO ) < 0 )
    {
        std::fprintf( stderr, "--serve: cannot set up the protocol channel (dup/dup2 failed).\n" );
        std::exit( 1 );
    }
    g_serve.fd = fd;
}

namespace psPointEvalDetail {

// A vanished client (EPIPE) ends the server quietly: nobody is left to report to.
static void serveWrite(void const *data, size_t bytes)
{
    char const *p = static_cast<char const *>(data);
    while ( bytes > 0 )
    {
        ssize_t const w = ::write( g_serve.fd, p, bytes );
        if ( w < 0 )
        {
            if ( errno == EINTR ) continue;
            std::_Exit( 0 );
        }
        p += w;
        bytes -= size_t(w);
    }
}

// false on end of input (the client closed stdin), which ends the session
static bool serveRead(void *data, size_t bytes)
{
    char *p = static_cast<char *>(data);
    while ( bytes > 0 )
    {
        ssize_t const r = ::read( STDIN_FILENO, p, bytes );
        if ( r < 0 && errno == EINTR ) continue;
        if ( r <= 0 ) return false;
        p += r;
        bytes -= size_t(r);
    }
    return true;
}

template <typename T>
static void serveWriteVec(std::vector<T> const &v)
{
    if ( not v.empty() ) serveWrite( v.data(), v.size() * sizeof(T) );
}

static void serveError(std::string const &msg)
{
    uint64_t const len = msg.size();
    serveWrite( "DTFEERR1", 8 );
    serveWrite( &len, sizeof(len) );
    serveWrite( msg.data(), msg.size() );
}

inline PosReal storedEulerian(Cell_handle const &c, int v, int d)
{
#ifdef PHASE_SPACE
    return c->vertex(v)->info().eulerianPosition(d);
#else
    return PosReal( c->vertex(v)->point()[d] );
#endif
}

#ifdef PHASE_SPACE
inline PosReal storedEulerian(psFlat::FlatCell const &c, int v, int d)
{
    return c.vertex(v).info().eulerianPosition(d);
}
#endif

// The bucket frame of an occupancy map: the box it covers (the run's region), its periodicity and
// the canonical-frame slack. The server takes it from its point-evaluation context; a batch
// partition run (its map writer, and the --grid-window partition skip) builds the same from the
// partition's options -- the region is the box in both, from the moment the header is read.
struct OccFrame
{
    double boxLo[NO_DIM], boxLen[NO_DIM];
    bool   periodic = false, flatTets = false;
    double epsAbs = 0.;
};

static OccFrame occFrameFromCtx()
{
    OccFrame F;
    for (int d = 0; d < NO_DIM; ++d) { F.boxLo[d] = g_pe.ctx.boxLo[d]; F.boxLen[d] = g_pe.ctx.boxLen[d]; }
    F.periodic = g_pe.ctx.periodic;
    F.flatTets = g_pe.ctx.flatTets;
    F.epsAbs = g_pe.ctx.canon.epsAbs;
    return F;
}

// A cell's extent on one axis, its vertices next to the first across the periodic boundary, with the slack the index and the
// occupancy maps give it
template <class CellT>
static void serveReach(OccFrame const &F, CellT const &c, int const d, double &from, double &to)
{
    double const x0 = double( storedEulerian(c, 0, d) );
    double eMin = x0, eMax = x0;
    auto const near = [&F](double x, double const first, int const k)
    {
        double const r = x - first;
        if ( F.periodic and r >  0.5 * F.boxLen[k] ) x -= F.boxLen[k];
        if ( F.periodic and r < -0.5 * F.boxLen[k] ) x += F.boxLen[k];
        return x;
    };
    for (int v = 1; v <= NO_DIM; ++v)
    {
        double const x = near( double( storedEulerian(c, v, d) ), x0, d );
        eMin = std::min( eMin, x );
        eMax = std::max( eMax, x );
    }
    double margin = 1.e-5 * (eMax - eMin) + 1.e-12 + 2. * F.epsAbs;
#ifdef PHASE_SPACE
    if ( F.flatTets )
    {
        double e[NO_DIM][NO_DIM];
        for (int k = 0; k < NO_DIM; ++k)
        {
            double const first = double( storedEulerian(c, 0, k) );
            for (int v = 0; v < NO_DIM; ++v) e[v][k] = near( double( storedEulerian(c, v + 1, k) ), first, k ) - first;
        }
        margin += psThickenReach( e );
    }
#endif
    from = eMin - margin;
    to = eMax + margin;
}

// the buckets of that extent, of n of width 1 / invW on this axis (unwrapped for a periodic one; callers wrap); false = none
static inline bool serveSpan(OccFrame const &F, int const d, int const n, double const invW, double const from, double const to, int &lo, int &hi)
{
    lo = int( std::floor( (from - F.boxLo[d]) * invW ) );
    hi = int( std::floor( (to - F.boxLo[d]) * invW ) );
    if ( F.periodic )
    {
        if ( hi - lo + 1 >= n ) { lo = 0; hi = n - 1; }
        return true;
    }
    if ( lo < 0 ) lo = 0;
    if ( hi >= n ) hi = n - 1;
    return lo <= hi;
}

static bool serveRange(OccFrame const &F, ServeIndex const &I, Cell_handle const &c, int lo[NO_DIM], int hi[NO_DIM])
{
    for (int d = 0; d < NO_DIM; ++d)
    {
        double from, to;
        serveReach( F, c, d, from, to );
        if ( not serveSpan( F, d, I.n[d], I.invW[d], from, to, lo[d], hi[d] ) ) return false;
    }
    return true;
}

static void buildServeIndex(DT &dt, ServeIndex &I)
{
    for (PSFiniteCellIterator it = PS_PE_FINITE_BEGIN(dt); it != PS_PE_FINITE_END(dt); ++it)
        I.cells.push_back( it );
    size_t const T = I.cells.size();
    int nb = int( std::pow( double(T) / 8., 1. / double(NO_DIM) ) );    // buckets about a few tetrahedra wide
    nb = std::max( 1, std::min( nb, 256 ) );
    size_t nTot = 1;
    for (int d = 0; d < NO_DIM; ++d)
    {
        I.n[d] = nb;
        I.invW[d] = double(nb) / g_pe.ctx.boxLen[d];
        nTot *= size_t(nb);
    }

    // two passes (count, fill) over the same per-cell bucket ranges
    OccFrame const F = occFrameFromCtx();
    I.start.assign( nTot + 1, 0 );
    std::vector<size_t> fill;
    for (int pass = 0; pass < 2; ++pass)
    {
        for (size_t ci = 0; ci < T; ++ci)
        {
            int lo[NO_DIM], hi[NO_DIM];
            if ( not serveRange( F, I, I.cells[ci], lo, hi ) ) continue;
            forEachBucketIn( lo, hi, I.n, g_pe.ctx.periodic, [&](size_t b) {
                if ( pass == 0 ) ++I.start[b+1];
                else             I.members[ fill[b]++ ] = uint32_t(ci);
            } );
        }
        if ( pass == 0 )
        {
            for (size_t b = 0; b < nTot; ++b) I.start[b+1] += I.start[b];
            I.members.resize( I.start[nTot] );
            fill.assign( I.start.begin(), I.start.end() - 1 );
        }
    }
    I.stamp.assign( T, 0u );
}

// The buckets of a grid over the box (n per axis, 1 / invW wide) that hold one of the installed points, one bit each; how many.
// Points outside a non-periodic box go to its outermost buckets.
static size_t heldBuckets(int const n[NO_DIM], double const invW[NO_DIM], std::vector<uint64_t> &held)
{
    Context const &C = g_pe.ctx;
    size_t nTot = 1;
    for (int d = 0; d < NO_DIM; ++d) nTot *= size_t( n[d] );
    held.assign( ( nTot + 63 ) / 64, 0 );
    auto bucketOf = [&](double const x, int const d)
    {
        double const b = std::floor( ( x - C.boxLo[d] ) * invW[d] );
        return size_t( std::min( std::max( b, 0. ), double( n[d] - 1 ) ) );
    };
    if ( C.lattice )
    {
        std::vector<size_t> on[NO_DIM];                 // each axis's buckets, once
        for (int d = 0; d < NO_DIM; ++d)
            for (double const x : C.axis[d].at) if ( size_t const b = bucketOf( x, d ); on[d].empty() or on[d].back() != b ) on[d].push_back( b );
        size_t at[NO_DIM] = {};
        for (int d = 0; d >= 0; )
        {
            size_t b = 0;
            for (int k = 0; k < NO_DIM; ++k) b = b * size_t( n[k] ) + on[k][at[k]];
            held[b >> 6] |= uint64_t(1) << ( b & 63 );
            for (d = NO_DIM - 1; d >= 0 and ++at[d] == on[d].size(); --d) at[d] = 0;
        }
    }
    else
    {
        std::mutex merge;
        size_t const G = size_t(1) << 18;
        pointTasks( ( C.nPoints + G - 1 ) / G, C.nPoints, [&](size_t const g)
        {
            std::vector<uint64_t> mine( held.size(), 0 );
            for (size_t i = g * G, end = std::min( C.nPoints, ( g + 1 ) * G ); i < end; ++i)
            {
                size_t b = 0;
                for (int d = 0; d < NO_DIM; ++d) b = b * size_t( n[d] ) + bucketOf( C.pos[i*NO_DIM+size_t(d)], d );
                mine[b >> 6] |= uint64_t(1) << ( b & 63 );
            }
            std::lock_guard<std::mutex> const lock( merge );
            for (size_t w = 0; w < held.size(); ++w) held[w] |= mine[w];
        } );
    }
    size_t count = 0;
    for (uint64_t const w : held) count += size_t( __builtin_popcountll( w ) );
    return count;
}

// the deduplicated cells registered in the buckets of the current request's points. The buckets are collected first (one bit
// each), so a bucket holding many points (an image plane of millions) lists its cells once, not once per point; the list's
// order (bucket order) does not matter, as finalize sorts every point's records.
static void serveCandidates(ServeIndex &I, std::vector<Cell_handle> &list)
{
    if ( ++I.request == 0 )     // stamp wrap-around: reset and start over
    {
        std::fill( I.stamp.begin(), I.stamp.end(), 0u );
        I.request = 1;
    }
    list.clear();
    std::vector<uint64_t> used;
    heldBuckets( I.n, I.invW, used );
    for (size_t w = 0; w < used.size(); ++w)
        for (uint64_t bits = used[w]; bits != 0; bits &= bits - 1)
        {
            size_t const b = w * 64 + size_t( __builtin_ctzll( bits ) );
            for (size_t m = I.start[b]; m < I.start[b+1]; ++m)
            {
                uint32_t const ci = I.members[m];
                if ( I.stamp[ci] == I.request ) continue;
                I.stamp[ci] = I.request;
                list.push_back( I.cells[ci] );
            }
        }
}

} // namespace psPointEvalDetail

namespace psPointEvalDetail {

// The handshake (protocol above): written once the server can answer.
static void serveHandshake(uint64_t const nVert, uint32_t const nPartitions, uint32_t const nResident)
{
    uint32_t flags = 0;
#ifdef PHASE_SPACE
    flags |= 1u;
#endif
    if ( g_pe.ctx.perStream )     flags |= 1u << 1;
    if ( g_pe.ctx.perStreamIds )  flags |= 1u << 2;
    if ( g_pe.ctx.ptsDenGrad )    flags |= 1u << 3;
    if ( g_pe.ctx.ptsVelGrad )    flags |= 1u << 4;
    if ( g_pe.ctx.psCaustics )    flags |= 1u << 5;
    // bit 6 stays reserved (always 0), so the other bits keep their places
    if ( g_pe.ctx.periodic )      flags |= 1u << 7;
    if ( g_pe.ctx.ptsScalar )     flags |= 1u << 8;
    if ( g_pe.ctx.ptsLagrangian ) flags |= 1u << 9;
    if ( nPartitions > 1 )     flags |= 1u << 10;
    if ( NO_DIM == 2 )         flags |= 1u << 11;   // a 2D server: points, the region and every vector carry 2 components
    uint32_t const nScalar = g_pe.ctx.ptsScalar ? uint32_t(noScalarComp) : 0u;
    double region[2*NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        region[2*d]   = g_pe.ctx.boxLo[d];
        region[2*d+1] = g_pe.ctx.boxLo[d] + g_pe.ctx.boxLen[d];
    }
    serveWrite( "DTFESRV2", 8 );
    serveWrite( &flags, sizeof(flags) );
    serveWrite( &nScalar, sizeof(nScalar) );
    serveWrite( &nVert, sizeof(nVert) );
    serveWrite( region, sizeof(region) );
    serveWrite( &nPartitions, sizeof(nPartitions) );
    serveWrite( &nResident, sizeof(nResident) );
}

// '--serve-progress': plain progress lines on stderr (the server's log), whatever '--verbose' says --
// MESSAGE::Message prints nothing at the launcher's verbose 1, which left its progress bar blind
static void serveProgress(char const *fmt, ...) __attribute__((format(printf, 1, 2)));
static void serveProgress(char const *fmt, ...)
{
    if ( not g_serve.progress ) return;
    va_list ap;
    va_start( ap, fmt );
    std::vfprintf( stderr, fmt, ap );
    va_end( ap );
    std::fflush( stderr );
}

// A request whose points lie in at most this share of a THIN_N^NO_DIM bucket grid over the box goes through the cell indices
// whatever its size: a walk runs the per-cell filter chain on every cell to find the few near a plane of points, the index
// lists only the cells in the plane's buckets (a superset of the containing cells: the same answers, bit for bit).
static const int    THIN_N     = 32;
static const double THIN_SHARE = 1. / 16.;

// The share of the THIN_N^NO_DIM buckets over the box that hold an installed point
static double requestShare()
{
    int n[NO_DIM];
    double invW[NO_DIM], nTot = 1.;
    for (int d = 0; d < NO_DIM; ++d) { n[d] = THIN_N; invW[d] = double( THIN_N ) / g_pe.ctx.boxLen[d]; nTot *= double( THIN_N ); }
    std::vector<uint64_t> held;
    return double( heldBuckets( n, invW, held ) ) / nTot;
}

// f(array) for the '.pts_*' arrays of the points just evaluated, in the order they are sent in
template <typename F>
static void eachOutput(Context &C, F const &f)
{
    f( C.outDen );
    f( C.outVel );
    f( C.outDisp );
    f( C.outStreams );
    if ( C.psCaustics )   f( C.outCaustic );
    if ( C.ptsDenGrad )   f( C.outDenGrad );
    if ( C.ptsVelGrad )   f( C.outVelGrad );
    if ( C.perStream )
    {
        f( C.outOffsets );
        f( C.outRecords );
        if ( C.perStreamIds ) f( C.outIds );
        if ( C.ptsDenGrad )   f( C.outRecGrad );
    }
    if ( C.ptsScalar )
    {
        f( C.outScalar );
        if ( C.perStream ) f( C.outRecScalar );
    }
    if ( C.ptsLagrangian ) f( C.outRecLag );
}

// The outputs of a request's points taken in parts, one behind the other
class OutputParts
{
    std::vector<std::vector<unsigned char>> bytes;
public:
    void add(Context &C)
    {
        size_t k = 0;
        eachOutput( C, [&](auto &part)
        {
            using T = typename std::decay_t<decltype( part )>::value_type;
            if ( bytes.size() == k ) bytes.emplace_back();
            std::vector<unsigned char> &all = bytes[k++];
            size_t skip = 0;
            if constexpr ( std::is_same_v<T, uint64_t> )
                if ( &part == &C.outOffsets and not all.empty() )       // (they go on from the last one, which is there already)
                {
                    uint64_t last;
                    std::memcpy( &last, all.data() + all.size() - sizeof last, sizeof last );
                    for (uint64_t &x : part) x += last;
                    skip = 1;
                }
            unsigned char const *const from = reinterpret_cast<unsigned char const*>( part.data() + skip );
            all.insert( all.end(), from, from + ( part.size() - skip ) * sizeof(T) );
            std::remove_reference_t<decltype( part )>().swap( part );
        } );
    }
    void giveBack(Context &C)
    {
        size_t k = 0;
        eachOutput( C, [&](auto &whole)
        {
            using T = typename std::decay_t<decltype( whole )>::value_type;
            whole.resize( bytes[k].size() / sizeof(T) );
            if ( not whole.empty() ) std::memcpy( whole.data(), bytes[k].data(), bytes[k].size() );
            std::vector<unsigned char>().swap( bytes[k++] );
        } );
    }
};

// The memory a request's stream records may take: a sixth of what is free (LAMINA_POINT_RECORDS_GB pins it)
static double requestRecordLimit()
{
    if ( double const v = Env::real( "LAMINA_POINT_RECORDS_GB", 0. ); v > 0. ) return v * gb::kMemory;
    return std::max( memory_now::available() / 6., 0.25 * gb::kMemory );
}

/* A request's points evaluated and reduced to the outputs (serveLoop). Where so many streams cross them (the core of a cluster has
   thousands at every point) that their records would not fit in memory, fewer points at once: half as many until they fit, then as many as
   the last ones' streams allow, which the next request starts from. No point's outputs depend on the others', so the answer is that of one
   evaluation. */
template <typename Evaluate>
static std::string servePoints(User_options &userOptions, std::vector<double> &&pts, size_t const indexCells, Evaluate &evaluate)
{
    Context &C = g_pe.ctx;
    size_t const N = pts.size() / NO_DIM;
    double const limit = requestRecordLimit();
    OutputParts done;
    std::vector<double> part;
    static double each = 0.;                        // bytes a point's records took in the last part
    auto const fitting = [&] { return size_t( std::clamp( 0.7 * limit / each, 1., double( N ) ) ); };
    size_t from = 0, take = N, row = 0;
    // The points of a row of a grid of them: after so many the outermost axis goes on, and the other two begin again. (Each place
    // along an axis steps over so many points; a zoom's pixels have points of their own, so an axis has small steps and large ones)
    auto const findRow = [&]
    {
        if ( not C.lattice ) return;
        size_t most[3], outer = 0;
        for (size_t d = 0; d < 3; ++d)
        {
            most[d] = *std::max_element( C.axis[d].step.begin(), C.axis[d].step.end() );
            if ( most[d] > most[outer] ) outer = d;
        }
        size_t const inner = most[0] + most[1] + most[2] - most[outer];
        row = 0;
        for (uint32_t const s : C.axis[outer].step) if ( s > inner and ( row == 0 or s < row ) ) row = s;
    };
    if ( each > 0. and each * double( N ) > limit )
    {
        installPoints( std::vector<double>( pts ) );
        findRow();
        take = fitting();
    }
    while ( from < N )
    {
        if ( take < N - from )                  // (whole rows, of a grid of points: they stay one)
        {
            if ( row > 0 and take > row ) take -= take % row;
        }
        else take = N - from;
        part.assign( pts.begin() + std::ptrdiff_t( from * NO_DIM ), pts.begin() + std::ptrdiff_t( ( from + take ) * NO_DIM ) );
        installPoints( std::move(part) );
        if ( take == N ) findRow();
        wrapPoints();
        g_pe.recordLimit = take > 1 ? limit : 0.;   // (one point needs what it needs)
        g_pe.full = false;
        size_t streams = 0;
        try
        {
            std::string const failure = evaluate( take * 64 < indexCells or requestShare() <= THIN_SHARE );
            g_pe.cellList = nullptr;
            if ( not failure.empty() ) return failure;
            streams = C.nRecs;
        }
        catch (TooManyStreams const &)
        {
            g_pe.cellList = nullptr;
            take = ( take + 1 ) / 2;
            continue;
        }
        psPointEvalFinalize( userOptions );
        each = std::max( 1., double( streams ) / double( take ) ) * double( sizeof(uint32_t) + C.layout.bytes );
        if ( take == N ) return std::string();
        done.add( C );
        from += take;
        take = fitting();
    }
    done.giveBack( C );
    C.nPoints = N;
    return std::string();
}

/* The request loop shared by the single and the composite server. 'evaluate' collects the streams of the installed query points
   and returns an empty string, or an error message (the request is then refused and the session continues). 'indexCells': fewer
   points than 1/64 of it go through the servers' cell indices ('useIndex'), and so does a request of any size whose points fill
   at most THIN_SHARE of the box (an image plane: requestShare); the others walk the tessellation(s). */
template <typename Evaluate>
[[noreturn]] void serveLoop(User_options &userOptions, size_t const indexCells, Evaluate evaluate)
{
#ifdef __GLIBC__
    mallopt( M_MMAP_THRESHOLD, 4 << 20 );           // a request's large blocks go back to the system with it, whatever is between them
#endif
    size_t nRequests = 0;
    for (;;)
    {
        uint64_t n = 0;
        if ( not serveRead( &n, sizeof(n) ) || n == 0 )
            break;
        if ( n > uint64_t(0xFFFFFFFFu) )
        {
            // drain the payload so the stream stays in sync, then refuse
            std::vector<char> sink( size_t(1) << 20 );
            uint64_t left = n * NO_DIM * sizeof(double);
            bool ok = true;
            while ( left > 0 && ok )
            {
                size_t const chunk = size_t( std::min<uint64_t>( left, sink.size() ) );
                ok = serveRead( sink.data(), chunk );
                left -= chunk;
            }
            if ( not ok ) break;
            serveError( "a request holds at most 2^32-1 points; split it" );
            continue;
        }

        std::vector<double> pts( size_t(n) * NO_DIM );
        if ( not serveRead( pts.data(), pts.size() * sizeof(double) ) )
            break;
        bool finite = true;
        for (double const x : pts)
            if ( not std::isfinite(x) ) { finite = false; break; }
        if ( not finite )
        {
            serveError( "non-finite point coordinate (NaN or inf) in the request" );
            continue;
        }

        std::string const failure = servePoints( userOptions, std::move(pts), indexCells, evaluate );
        if ( not failure.empty() )
        {
            serveError( failure );
            continue;
        }

        uint64_t const R = g_pe.ctx.perStream ? uint64_t( g_pe.ctx.outRecords.size() / (1 + noVelComp) ) : 0;
        serveWrite( "DTFEPTS1", 8 );
        serveWrite( &n, sizeof(n) );
        serveWrite( &R, sizeof(R) );
        eachOutput( g_pe.ctx, [](auto const &values) { serveWriteVec( values ); } );
        ++nRequests;
    }

    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset() << " server done ("
            << nRequests << " requests answered).\n" << MESSAGE::Flush;
    std::cout.flush();
    std::fflush( stdout );
    std::fflush( stderr );
    ::close( g_serve.fd );
    // _Exit: nothing is left to write, and tearing down a large triangulation (plus the
    // static state of the libraries) would only delay the client's clean shutdown
    std::_Exit( 0 );
}

} // namespace psPointEvalDetail

[[noreturn]] void psServe(DT &dt, User_options &userOptions)
{
    if ( g_serve.fd < 0 )
        throwError( "'--serve': the protocol channel is not set up (main() must call psServeRedirectStdout() before any output)." );
    if ( not g_pe.ctx.active )
        throwError( "'--serve': the point-evaluation context was not initialized." );

    // the cell index answers small requests without touching the rest of the tessellation;
    // large ones walk it all (with buckets about a few tetrahedra wide, so cells far from
    // every point still fail the cheap occupancy test)
    ServeIndex index;
    {
        Timer t;
        t.start();
        buildServeIndex( dt, index );
        printComputationTime( &t, &userOptions, "point-evaluation server cell index" );
    }
    size_t const nCells = index.cells.size();
    int const bucketFloor = int( std::pow( double(nCells) / 16., 1. / double(NO_DIM) ) );
    std::vector<Cell_handle> candidates;
#ifdef PHASE_SPACE
    // --ps-vertex-mass (the grid's conventions): the vertex degrees and star volumes, once for every request
    if ( g_pe.ctx.vertexMass )
        prepareVertexMass( dt, userOptions );
#endif

    serveHandshake( uint64_t( dt.number_of_vertices() ), 1u, 1u );
    {
        MESSAGE::Message message( userOptions.verboseLevel );
        message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset()
                << " serving point-evaluation requests (" << dt.number_of_vertices()
                << " vertices); close stdin to stop.\n" << MESSAGE::Flush;
    }

    g_serve.progress = userOptions.psServeProgress;
    serveLoop( userOptions, nCells, [&](bool const useIndex) -> std::string
    {
        auto const t0 = std::chrono::steady_clock::now();
        serveProgress( "[request 1/1] one tessellation: in memory\n" );
        needBuckets( useIndex ? 1 : bucketFloor );
        if ( useIndex )
        {
            serveCandidates( index, candidates );
            g_pe.cellList = &candidates;
        }
#ifdef PHASE_SPACE
        interpolatePoints_phaseSpace( dt, userOptions );
#else
        interpolatePoints_standard( dt, userOptions );
#endif
        serveProgress( "[request done] %zu points, 1 of 1 partitions, 0 loaded from the cache in 0.0 s, %.2f s in all\n",
                       g_pe.ctx.nPoints, std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
        return std::string();
    } );
}


namespace psPointEvalDetail {

static OccFrame occFrameFrom(User_options const &o)
{
    OccFrame F;
    for (int d = 0; d < NO_DIM; ++d)
    {
        F.boxLo[d]  = double( o.region.coords[2*d] );
        F.boxLen[d] = double( o.region.coords[2*d+1] ) - double( o.region.coords[2*d] );
    }
    F.periodic = o.periodic;
#ifdef PHASE_SPACE
    F.flatTets = o.psFlatTets;
#endif
    User_options c = o;                // Frame::init takes a non-const reference
    Frame canon;
    canon.init( c );
    F.epsAbs = canon.epsAbs;
    return F;
}

// The map's buckets of an extent on one axis (unwrapped for a periodic one; forEachBucketIn wraps)
static inline void occSpan(OccFrame const &F, int const d, double const from, double const to, int &lo, int &hi)
{
    double const w = double(OCC_N) / F.boxLen[d];
    lo = int( std::floor( (from - F.boxLo[d]) * w ) );
    hi = int( std::floor( (to - F.boxLo[d]) * w ) );
    if ( F.periodic )
    {
        if ( hi - lo + 1 >= OCC_N ) { lo = 0; hi = OCC_N - 1; }
    }
    else
    {
        lo = std::max( 0, std::min( lo, OCC_N - 1 ) );
        hi = std::max( 0, std::min( hi, OCC_N - 1 ) );
    }
}

// Marks the occupancy buckets of one tetrahedron's (wrapped) Eulerian vertices -- the same bbox
// and slack as tetBucketRange, so no bucket the exact test could accept a point in is missed.
static void markOccupancy(std::vector<uint64_t> &occ, PosReal const eulerPos[NO_DIM+1][NO_DIM], OccFrame const &F)
{
    int lo[NO_DIM], hi[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        double eMin = double(eulerPos[0][d]), eMax = eMin;
        for (int v = 1; v <= NO_DIM; ++v)
        {
            double const c = double(eulerPos[v][d]);
            eMin = std::min( eMin, c );
            eMax = std::max( eMax, c );
        }
        double const margin = 1.e-5 * (eMax - eMin) + 1.e-12 + 2. * F.epsAbs;
        occSpan( F, d, eMin - margin, eMax + margin, lo[d], hi[d] );
    }
    int const nOcc[NO_DIM] = { OCC_N, OCC_N
#if NO_DIM == 3
                               , OCC_N
#endif
                             };
    forEachBucketIn( lo, hi, nOcc, true, [&](size_t b) { occ[b >> 6] |= uint64_t(1) << (b & 63); } );
}

// The partition's occupancy map from its OWNED tetrahedra (the workers' own filters). In 3D the cells go in chunks on
// the free cores (cell_chunks.h), each thread marking a map of its own; the maps are OR-ed, so the map is the same at any split.
static void computeOccupancy(DT &dt, ServePart &P, OccFrame const &F)
{
    P.occ.assign( OCC_WORDS, 0 );
#if NO_DIM == 3
    std::mutex merge;
    forFiniteCellChunks( dt, [&](Cell_handle const *cells, size_t const n)
    {
        chunkRanges( n, [&](size_t const lo, size_t const hi)
        {
            std::vector<uint64_t> occ( OCC_WORDS, 0 );
            for (size_t i = lo; i < hi; ++i)
            {
                Cell_handle cell = cells[i];
#ifdef PHASE_SPACE
                PSCellGeometry geo;
                Box boxCoordinates = P.opts.region;
                if ( not psFilterCell( cell, P.opts, boxCoordinates, true, NULL, geo ) ) continue;
                markOccupancy( occ, geo.eulerPos, F );
#else
                double rho[NO_DIM+1], vel[NO_DIM+1][noVelComp];
                PosReal eulerPos[NO_DIM+1][NO_DIM], rawPos[NO_DIM+1][NO_DIM];
                if ( not standardCell( cell, P.own, rho, vel, eulerPos, rawPos ) ) continue;
                markOccupancy( occ, eulerPos, F );
#endif
            }
            std::lock_guard<std::mutex> const lock( merge );
            for (size_t w = 0; w < OCC_WORDS; ++w) P.occ[w] |= occ[w];
        } );
    } );
#else
    for (PSFiniteCellIterator it = PS_PE_FINITE_BEGIN(dt); it != PS_PE_FINITE_END(dt); ++it)
    {
        Cell_handle cell = it;
#ifdef PHASE_SPACE
        PSCellGeometry geo;
        Box boxCoordinates = P.opts.region;
        if ( not psFilterCell( cell, P.opts, boxCoordinates, true, NULL, geo ) ) continue;
        markOccupancy( P.occ, geo.eulerPos, F );
#else
        double rho[NO_DIM+1], vel[NO_DIM+1][noVelComp];
        PosReal eulerPos[NO_DIM+1][NO_DIM], rawPos[NO_DIM+1][NO_DIM];
        if ( not standardCell( cell, P.own, rho, vel, eulerPos, rawPos ) ) continue;
        markOccupancy( P.occ, eulerPos, F );
#endif
    }
#endif
}

#ifdef PHASE_SPACE
/* ---- '--flat-mesh' (ps_flat_mesh.h) ------------------------------------------------------------------------------------------ */

/* The flat mesh of a partition in the cache folder: beside the cache file of the partition's own name (ownCachePath), else one of
   a twin's name (tessellation_cache.h twinCachePath: the same tessellation under another Eulerian '--padding'), else its own
   name. A FORMAT 3 file goes before a FORMAT 2 one. The folder's files are read once and again only after it changed. */
static psFlat::FlatFilter flatFilterOf(User_options const &o) { return psFlat::FlatFilter{ double( o.psLagAlphaRadius ), o.psFlatTets }; }
static std::string flatOwnPath(User_options const &o) { return psFlat::flatPathOf( TessellationCache::ownCachePath( o ) ); }

static uint32_t flatFormatOf(std::string const &path, std::string *const descriptor = nullptr)
{
    std::ifstream f( path.c_str(), std::ios::binary );
    char magic[8];
    uint32_t fmt = 0, L = 0;
    if ( not f.read( magic, 8 ) or std::memcmp( magic, psFlat::MAGIC, 8 ) != 0 ) return 0;
    if ( not f.read( reinterpret_cast<char*>(&fmt), 4 ) or not f.read( reinterpret_cast<char*>(&L), 4 ) or L > (1u<<20) ) return 0;
    if ( fmt != 2 and fmt != psFlat::FORMAT ) return 0;
    if ( descriptor != nullptr )
    {
        descriptor->assign( size_t(L), '\0' );
        if ( L == 0 or not f.read( &(*descriptor)[0], std::streamsize(L) ) ) return 0;
    }
    return fmt;
}

static std::string flatPath(User_options const &o)
{
    std::string const own = flatOwnPath( o );
    uint32_t const ownFormat = flatFormatOf( own );
    if ( ownFormat == psFlat::FORMAT ) return own;
    struct Twin { std::string path; uint32_t fmt; };
    struct Scan { long long mtime = -1; std::unordered_map<std::string, Twin> byKey; };
    static std::mutex mutex;
    static std::unordered_map<std::string, Scan> scans;
    std::string const &dir = o.tessellationCacheDir;
    struct stat ds;
    if ( ::stat( dir.c_str(), &ds ) != 0 ) return own;
    std::lock_guard<std::mutex> lock( mutex );
    Scan &s = scans[dir];
    if ( s.mtime != (long long)ds.st_mtime )
    {
        s.mtime = (long long)ds.st_mtime;
        s.byKey.clear();
        std::vector<std::string> names;
        if ( DIR *d = ::opendir( dir.c_str() ) )
        {
            while ( struct dirent *e = ::readdir( d ) )
            {
                std::string const name = e->d_name;
                if ( name.size() > 15 and name.compare( 0, 5, "tess_" ) == 0 and name.compare( name.size() - 10, 10, ".tess.flat" ) == 0 )
                    names.push_back( name );
            }
            ::closedir( d );
        }
        std::sort( names.begin(), names.end() );
        for (std::string const &name : names)
        {
            std::string stored;
            uint32_t const fmt = flatFormatOf( dir + "/" + name, &stored );
            if ( fmt == 0 ) continue;
            Twin &t = s.byKey[ cacheMatchKey( stored ) ];
            if ( t.path.empty() or fmt > t.fmt ) t = Twin{ dir + "/" + name, fmt };
        }
    }
    auto const it = s.byKey.find( cacheMatchKey( TessellationCache::makeDescriptor( o ) ) );
    if ( it == s.byKey.end() or it->second.fmt <= ownFormat ) return own;
    return it->second.path;
}

// the flat index's bucket widths: its grid over the run's box (the same frame as the servers' cell index)
static void flatIndexFrame(psFlat::FlatMesh &m, OccFrame const &F)
{
    for (int d = 0; d < NO_DIM; ++d)
        m.invW[d] = double( m.nb[d] ) / F.boxLen[d];
}

// the bits of a bucket's numbers per axis (< 2^16), interleaved: its place on the Morton curve through the buckets
static uint64_t flatMorton(int const b[NO_DIM])
{
    uint64_t key = 0;
    for (int bit = 15; bit >= 0; --bit)
        for (int d = 0; d < NO_DIM; ++d) key = ( key << 1 ) | ( ( uint64_t( b[d] ) >> bit ) & 1u );
    return key;
}

// forEachBucketIn for a first bucket within the grid and at most all of an axis: without its remainders, which cost more than the rest
template <class G>
static inline void forEachBucketFrom(int const lo[NO_DIM], int const count[NO_DIM], int const n[NO_DIM], G const &f)
{
    int c[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { if ( count[d] <= 0 ) return; c[d] = 0; }
    for (;;)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
        {
            int const k = lo[d] + c[d];
            b = b * size_t(n[d]) + size_t( k >= n[d] ? k - n[d] : k );
        }
        f( b );
        int d = NO_DIM - 1;
        while ( d >= 0 and ++c[d] == count[d] ) { c[d] = 0; --d; }
        if ( d < 0 ) return;
    }
}
static inline int bucketWithin(int const k, int const n) { int const r = k % n; return r < 0 ? r + n : r; }

// What a run's own files still need of the disk its flat meshes go to (psFlatMeshReserve; a server has none), and the bytes of the
// meshes that the partitions in flight are writing (the disk does not show them yet)
static std::mutex g_flatWritingMutex;
static std::string g_flatReserveDir;
static double g_flatReserve = 0., g_flatWriting = 0.;
static double flatReserveOn(std::string const &cacheDir)
{
    struct stat a, b;
    return g_flatReserve > 0. and ::stat( cacheDir.c_str(), &a ) == 0 and ::stat( g_flatReserveDir.c_str(), &b ) == 0 and a.st_dev == b.st_dev
           ? g_flatReserve : 0.;
}

/* Makes partition 'opts''s flat mesh from its vertices and the cells it keeps (psFilterCell's answer, which the caller has), as
   arrays ('src': no index, no occupancy map; the cells in the canonical vertex order): the cells in the order of a curve through
   the box, their vertices by first use, the cell index and the occupancy map. It is written, or without a cache it stays in
   'held', without the index. False, with why, when it could not be written: nothing is left behind then. */
static bool writeFlatArrays(psFlat::FlatMesh const &src, double const massBound, User_options &opts, std::string &why,
                            psFlat::FlatArrays *const held = nullptr)
{
    size_t const n = size_t( src.nc ), V = size_t( NO_DIM + 1 );
    if ( src.nv >= uint64_t( std::numeric_limits<uint32_t>::max() ) ) { why = "more than 2^32 vertices in one partition"; return false; }
    if ( n >= size_t( std::numeric_limits<uint32_t>::max() ) ) { why = "more than 2^32 kept cells in one partition"; return false; }
    std::string const path = held ? std::string() : flatOwnPath( opts ),
                      descriptor = held ? std::string() : TessellationCache::makeDescriptor( opts );
    // the room first, beside what the run's own files take (psFlatMeshReserve) and the other partitions' meshes being written;
    // 'book': held until this one is written
    double booked = 0.;
    auto room = [&](double const need, bool const book = false)
    {
        std::lock_guard<std::mutex> const lock( g_flatWritingMutex );
        double const free = TessellationCache::freeBytes( opts.tessellationCacheDir ),
                     own = flatReserveOn( opts.tessellationCacheDir ) + g_flatWriting;
        if ( not ( free > 0. and need + own > free ) )
        {
            if ( book ) g_flatWriting += booked = need;
            return true;
        }
        char buf[200];
        std::snprintf( buf, sizeof buf, "one needs %.3g GB and the disk has %.3g GB free", need / gb::kDisk, free / gb::kDisk );
        why = buf;
        if ( own > 0. )
        {
            std::snprintf( buf, sizeof buf, ", %.3g GB of which the run's own files take", own / gb::kDisk );
            why += buf;
        }
        return false;
    };
    if ( not held ) TessellationCache::removeStaleParts( path );
    OccFrame const F = occFrameFrom( opts );
    psFlat::FlatArrays mine, &A = held ? *held : mine;
    A.dtVertices = src.dtVertices;
    A.massBound = massBound;
    A.filter = flatFilterOf( opts );
    // buckets about a few tetrahedra wide, as buildServeIndex
    int nb = int( std::pow( double(n) / 8., 1. / double(NO_DIM) ) );
    nb = std::max( 1, std::min( nb, 256 ) );
    size_t nTot = 1;
    for (int d = 0; d < NO_DIM; ++d) { A.nb[d] = nb; nTot *= size_t(nb); }
    // (1) each cell's buckets of the index, its place on the curve (its middle's bucket), and the occupancy map
    struct Span { int16_t lo[NO_DIM], n[NO_DIM]; };     // the first bucket and how many (nb <= 256), n[0] = 0: in none
    std::vector<Span> span( n );
    std::vector<uint32_t> key( n );
    A.occ.assign( OCC_WORDS, 0 );
    std::mutex merge;
    int nOcc[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) nOcc[d] = OCC_N;
    poolRanges( n, size_t(1) << 14, 16, [&](size_t const from, size_t const to)
    {
        std::vector<uint64_t> occ( OCC_WORDS, 0 );
        for (size_t c = from; c < to; ++c)
        {
            psFlat::FlatCell const cell{ &src, uint64_t(c) };
            int lo[NO_DIM], hi[NO_DIM], b[NO_DIM];
            bool in = true;
            for (int d = 0; d < NO_DIM; ++d)
            {
                double x0, x1;
                serveReach( F, cell, d, x0, x1 );
                in = serveSpan( F, d, nb, double(nb) / F.boxLen[d], x0, x1, lo[d], hi[d] ) and in;
                span[c].lo[d] = int16_t( F.periodic ? bucketWithin( lo[d], nb ) : lo[d] );
                span[c].n[d] = int16_t( hi[d] - lo[d] + 1 );
                b[d] = int( std::floor( ( 0.5 * ( x0 + x1 ) - F.boxLo[d] ) / F.boxLen[d] * double(nb) ) );
                if ( F.periodic ) b[d] = bucketWithin( b[d], nb );
                b[d] = std::max( 0, std::min( b[d], nb - 1 ) );
                occSpan( F, d, x0, x1, lo[d], hi[d] );
                hi[d] -= lo[d] - 1;                      // (how many)
                lo[d] = bucketWithin( lo[d], OCC_N );
            }
            if ( not in ) span[c].n[0] = 0;
            key[c] = uint32_t( flatMorton( b ) );         // (24 bits)
            forEachBucketFrom( lo, hi, nOcc, [&](size_t k) { occ[k >> 6] |= uint64_t(1) << (k & 63); } );
        }
        std::lock_guard<std::mutex> const lock( merge );
        for (size_t w = 0; w < OCC_WORDS; ++w) A.occ[w] |= occ[w];
    } );
    // (2) the cells along the curve (a counting sort: the source's order within a bucket), the vertices by first use
    std::vector<uint32_t> order( n );
    {
        uint32_t top = 0;
        for (uint32_t const k : key) top = std::max( top, k );
        std::vector<uint32_t> at( size_t(top) + 2, 0 );
        for (uint32_t const k : key) ++at[size_t(k) + 1];
        for (size_t k = 0; k <= size_t(top); ++k) at[k+1] += at[k];
        for (size_t c = 0; c < n; ++c) order[at[key[c]]++] = uint32_t(c);
    }
    std::vector<uint32_t>().swap( key );
    uint32_t const NONE = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> id( size_t( src.nv ), NONE ), used;
    A.cells.resize( V * n );
    for (size_t k = 0; k < n; ++k)
        for (size_t v = 0; v < V; ++v)
        {
            uint32_t const i = src.cells[size_t( order[k] ) * V + v];
            if ( id[i] == NONE ) { id[i] = uint32_t( used.size() ); used.push_back( i ); }
            A.cells[k * V + v] = id[i];
        }
    std::vector<uint32_t>().swap( id );
    size_t const nv = used.size();
    double const perVertex = double( 2 * NO_DIM + 2 ) * 8. + double( 2 + noVelComp + noScalarComp ) * double( sizeof(Real) ) + 4.;
    if ( not held and not room( double(nv) * perVertex + double(n) * 4. * double(V + 1) ) ) return false;
    A.lag.resize( NO_DIM * nv ); A.euler.resize( NO_DIM * nv ); A.den.resize( nv ); A.vel.resize( noVelComp * nv );
    A.scal.resize( noScalarComp * nv ); A.pid.resize( nv ); A.cmass.resize( nv ); A.weight.resize( nv ); A.degree.resize( nv );
    poolRanges( nv, size_t(1) << 14, 16, [&](size_t const lo, size_t const hi)
    {
        for (size_t k = lo; k < hi; ++k)
        {
            size_t const i = used[k];
            for (size_t d = 0; d < size_t(NO_DIM); ++d) { A.lag[NO_DIM*k+d] = src.lag[NO_DIM*i+d]; A.euler[NO_DIM*k+d] = src.euler[NO_DIM*i+d]; }
            for (size_t j = 0; j < noVelComp; ++j) A.vel[noVelComp*k+j] = src.vel[noVelComp*i+j];
            for (size_t j = 0; j < noScalarComp; ++j) A.scal[noScalarComp*k+j] = src.scal[noScalarComp*i+j];
            A.den[k] = src.den[i]; A.pid[k] = src.pid[i]; A.cmass[k] = src.cmass[i]; A.weight[k] = src.weight[i]; A.degree[k] = src.degree[i];
        }
    } );
    std::vector<uint32_t>().swap( used );
    if ( held ) return true;
    // (3) the cell index
    A.istart.assign( nTot + 1, 0 );
    std::vector<uint64_t> fill;
    for (int pass = 0; pass < 2; ++pass)
    {
        for (size_t k = 0; k < n; ++k)
        {
            Span const &S = span[order[k]];
            int lo[NO_DIM], count[NO_DIM];
            for (int d = 0; d < NO_DIM; ++d) { lo[d] = S.lo[d]; count[d] = S.n[d]; }
            forEachBucketFrom( lo, count, A.nb, [&](size_t b) {
                if ( pass == 0 ) ++A.istart[b+1];
                else             A.imemb[ fill[b]++ ] = uint32_t(k);
            } );
        }
        if ( pass == 0 )
        {
            for (size_t b = 0; b < nTot; ++b) A.istart[b+1] += A.istart[b];
            A.imemb.resize( A.istart[nTot] );
            fill.assign( A.istart.begin(), A.istart.end() - 1 );
        }
    }
    if ( not room( double( A.fileBytes( descriptor ) ), true ) ) return false;
    if ( double const s = Env::real( "LAMINA_TEST_CACHE_HOLD_S", 0. ); s > 0. )     // (tests/ps_flat_mesh_check.sh)
        std::this_thread::sleep_for( std::chrono::duration<double>( s ) );
    bool const written = A.write( path, descriptor, why );
    std::lock_guard<std::mutex> const lock( g_flatWritingMutex );
    g_flatWriting -= booked;
    return written;
}

// Partition 'opts''s flat mesh from its tessellation 'dt' (loaded or just built, read-only but for the vertex-mass pass,
// prepareVertexMass: its ratios are stored whatever this run's '--ps-vertex-mass'), beside its cached tessellation or without one.
static bool writeFlatMesh(DT &dt, User_options &opts, std::string &why)
{
    std::vector<uint32_t> cells;
    prepareVertexMass( dt, opts, &cells );
    size_t const nV = size_t( dt.number_of_vertices() );
    std::vector<double> lag, cmass;
    std::vector<PosReal> euler;
    std::vector<Real> den, vel, scal, weight;
    std::vector<uint64_t> pid;
    std::vector<int32_t> degree;
    lag.reserve( NO_DIM * nV ); euler.reserve( NO_DIM * nV ); den.reserve( nV ); vel.reserve( noVelComp * nV ); scal.reserve( noScalarComp * nV );
    cmass.reserve( nV ); weight.reserve( nV ); pid.reserve( nV ); degree.reserve( nV );
    double wSum = 0., lagLo[NO_DIM], lagHi[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { lagLo[d] = std::numeric_limits<double>::max(); lagHi[d] = -lagLo[d]; }
    for (DT::Finite_vertices_iterator vh = dt.finite_vertices_begin(); vh != dt.finite_vertices_end(); ++vh)
    {
        for (int d = 0; d < NO_DIM; ++d)
        {
            double const q = double( vh->point()[d] );
            lag.push_back( q );
            euler.push_back( vh->info().eulerianPosition(d) );
            lagLo[d] = std::min( lagLo[d], q );
            lagHi[d] = std::max( lagHi[d], q );
        }
        den.push_back( vh->info().density() );
        for (size_t j = 0; j < noVelComp; ++j) vel.push_back( vh->info().velocity(int(j)) );
        for (size_t j = 0; j < noScalarComp; ++j) scal.push_back( vh->info().scalar(int(j)) );
        pid.push_back( vh->info().particleID() );
        cmass.push_back( vh->info().volumeAccumulator() );
        weight.push_back( vh->info().weight() );
        degree.push_back( vh->info().psDegree() );
        wSum += std::fabs( double( vh->info().weight() ) );
    }
    double lagVolume = 1.;
    for (int d = 0; d < NO_DIM; ++d) lagVolume *= std::max( 0., lagHi[d] - lagLo[d] );
    psFlat::FlatMesh m;
    m.nv = m.dtVertices = uint64_t( nV );
    m.nc = uint64_t( cells.size() / (NO_DIM + 1) );
    m.lag = lag.data(); m.euler = euler.data(); m.den = den.data(); m.vel = vel.data(); m.scal = scal.data(); m.pid = pid.data();
    m.cmass = cmass.data(); m.weight = weight.data(); m.degree = degree.data(); m.cells = cells.data();
    return writeFlatArrays( m, std::max( wSum, std::fabs( opts.rhoBar() ) * lagVolume ), opts, why );
}

#if NO_DIM == 3
// A flat partition with the flat mesh's numbers (ps_flat_partition.h: keep) as a flat mesh, before its deposit takes the mesh: 'm'
// reads its arrays and 'cells', without an index
static bool viewFlatPartition(PSFlatPartition const &P, std::vector<uint32_t> &cells, psFlat::FlatMesh &m, std::string &why)
{
    if constexpr ( not std::is_same<Real, float>::value ) { (void)P; (void)cells; (void)m; why = "a double build"; return false; }
    else
    {
        static_assert( std::is_same<PosReal, double>::value, "the flat partition's Eulerian positions are doubles" );
        size_t const nMesh = P.mesh.tets(), nLeft = P.left.size() / 4;
        cells.resize( 4 * ( nMesh + nLeft ) );
        std::atomic<bool> bad( false );
        poolRanges( nMesh + nLeft, size_t(1) << 14, 16, [&](size_t const lo, size_t const hi)
        {
            for (size_t t = lo; t < hi; ++t)
            {
                psFlatCanonical( P, t < nMesh ? &P.mesh.tet[4*t] : &P.left[4*(t-nMesh)], &cells[4*t] );
                for (int v = 0; v < 4; ++v) if ( not ( P.density[cells[4*t+size_t(v)]] > Real(0.) ) ) bad = true;
            }
        } );
        if ( bad ) { why = "a vertex without a density"; return false; }   // (the filter's one test the partition did not make)
        m.nv = m.dtVertices = uint64_t( P.n );
        m.nc = uint64_t( nMesh + nLeft );
        m.lag = P.lag.data(); m.euler = P.pos.data(); m.den = P.density.data(); m.pid = P.id.data(); m.cmass = P.massRatio.data();
        m.vel = reinterpret_cast<Real const *>( P.vel.data() );        // (Real is float here)
        m.scal = reinterpret_cast<Real const *>( P.scalar.data() );
        m.weight = reinterpret_cast<Real const *>( P.weight.data() );
        m.degree = P.degree.data();
        m.cells = cells.data();
        return true;
    }
}

static bool writeFlatPartition(PSFlatPartition const &P, User_options &opts, std::string &why, psFlat::FlatArrays *const held = nullptr)
{
    std::vector<uint32_t> cells;
    psFlat::FlatMesh m;
    return viewFlatPartition( P, cells, m, why ) and writeFlatArrays( m, P.massBound, opts, why, held );
}
#endif

// Partition P is answered from 'm' from now on; its occupancy map and vertex count come with it.
static void takeFlatMesh(ServePart &P, std::unique_ptr<psFlat::FlatMesh> m)
{
    P.occ.assign( m->occ, m->occ + m->occWords );
    bool any = false;
    for (uint64_t const w : P.occ) if ( w ) { any = true; break; }
    if ( not any ) P.occ.clear();               // owns nothing
    P.nVertices = m->dtVertices;
    P.flat = std::move( m );
}

#if NO_DIM == 3
// Partition P's flat mesh from its flat partition, in memory with the search tree over it
static bool holdFlatMesh(ServePart &P, PSFlatPartition const &made, std::string &why)
{
    std::unique_ptr<psFlat::FlatArrays> held( new psFlat::FlatArrays );
    if ( not writeFlatPartition( made, P.opts, why, held.get() ) ) return false;
    std::unique_ptr<psFlat::FlatMesh> m( new psFlat::FlatMesh );
    held->view( *m );
    m->istart = nullptr;
    m->imemb = nullptr;
    P.tree.reset( new CellTree( *m ) );
    m->fileBytes = held->fileBytes( std::string() ) + uint64_t( double( m->nc ) * CellTree::bytesPerCell() );
    P.held = std::move( held );
    takeFlatMesh( P, std::move( m ) );
    return true;
}
#endif

// Maps partition P's flat mesh when one was written for exactly its inputs.
static bool mapFlatMesh(ServePart &P, std::string &why)
{
    std::unique_ptr<psFlat::FlatMesh> m( new psFlat::FlatMesh );
    if ( not psFlat::mapFlat( flatPath( P.opts ), TessellationCache::makeDescriptor( P.opts ), flatFilterOf( P.opts ), *m, why ) ) return false;
    if ( m->occWords != OCC_WORDS ) { why = "damaged"; return false; }
    flatIndexFrame( *m, occFrameFromCtx() );
    takeFlatMesh( P, std::move( m ) );
    return true;
}

// The kept cells of a flat mesh registered in the buckets of the current request's points (serveCandidates on its index).
static void flatCandidates(psFlat::FlatMesh const &m, std::vector<uint32_t> &list)
{
    list.clear();
    std::vector<uint64_t> used;
    heldBuckets( m.nb, m.invW, used );
    std::vector<uint64_t> seen( size_t( (m.nc + 63) / 64 ), 0 );
    for (size_t w = 0; w < used.size(); ++w)
        for (uint64_t bits = used[w]; bits != 0; bits &= bits - 1)
        {
            size_t const b = w * 64 + size_t( __builtin_ctzll( bits ) );
            for (uint64_t k = m.istart[b]; k < m.istart[b+1]; ++k)
            {
                uint32_t const c = m.imemb[k];
                uint64_t &s = seen[c >> 6];
                uint64_t const bit = uint64_t(1) << (c & 63);
                if ( s & bit ) continue;
                s |= bit;
                list.push_back( c );
            }
        }
}
#endif // PHASE_SPACE

// '<cache file>.occ': the occupancy map, stamped with the tessellation's own descriptor.
static std::string occPath(User_options const &o) { return TessellationCache::cachePath( o ) + ".occ"; }

static void writeOccupancy(ServePart const &P)
{
    std::string const desc = TessellationCache::makeDescriptor( P.opts );
    // the temp name is this writer's own: the composite server and a batch run share the cache
    // folder, and two writers of one map would truncate one shared '.tmp' under each other
    std::string const path = occPath( P.opts ), tmp = path + ".tmp." + std::to_string( long( ::getpid() ) );
    std::ofstream f( tmp.c_str(), std::ios::binary | std::ios::trunc );
    if ( not f ) return;
    uint32_t const len = uint32_t( desc.size() ), n = uint32_t( OCC_N );
    uint64_t const words = uint64_t( P.occ.size() );
    f.write( OCC_MAGIC, 8 );
    f.write( reinterpret_cast<char const*>(&len), sizeof len );
    f.write( desc.data(), std::streamsize(len) );
    f.write( reinterpret_cast<char const*>(&n), sizeof n );
    f.write( reinterpret_cast<char const*>(&P.nVertices), sizeof P.nVertices );
    f.write( reinterpret_cast<char const*>(&words), sizeof words );
    f.write( reinterpret_cast<char const*>(P.occ.data()), std::streamsize( words * sizeof(uint64_t) ) );
    // trailer: the one cell filter the descriptor does not pin -- the non-periodic alpha shape's
    // radius (0 = the whole hull). A --grid-window run trusts a map for skipping only when it kept at
    // least the tetrahedra the run keeps. Readers that stop after the words (the server) ignore it.
#ifdef PHASE_SPACE
    double const alpha = double( P.opts.psLagAlphaRadius );
#else
    double const alpha = 0.;                        // the standard binary has no alpha shape
#endif
    f.write( OCC_ALPHA_TAG, 4 );
    f.write( reinterpret_cast<char const*>(&alpha), sizeof alpha );
    f.close();
    if ( f ) lamina_rename( tmp.c_str(), path.c_str() );
    else     std::remove( tmp.c_str() );
}

static bool readOccupancy(ServePart &P)
{
    std::ifstream f( occPath( P.opts ).c_str(), std::ios::binary );
    if ( not f ) return false;
    char magic[8] = {0};
    uint32_t len = 0, n = 0;
    uint64_t nVert = 0, words = 0;
    f.read( magic, 8 );
    f.read( reinterpret_cast<char*>(&len), sizeof len );
    if ( not f or std::memcmp( magic, OCC_MAGIC, 8 ) != 0 or len == 0 or len > (1u<<20) ) return false;
    std::string stored( size_t(len), '\0' );
    f.read( &stored[0], std::streamsize(len) );
    f.read( reinterpret_cast<char*>(&n), sizeof n );
    f.read( reinterpret_cast<char*>(&nVert), sizeof nVert );
    f.read( reinterpret_cast<char*>(&words), sizeof words );
    if ( not f or not cacheDescriptorMatches( stored, TessellationCache::makeDescriptor( P.opts ) ) or n != uint32_t(OCC_N)
         or (words != OCC_WORDS and words != 0) ) return false;
    std::vector<uint64_t> occ( static_cast<size_t>(words) );
    f.read( reinterpret_cast<char*>(occ.data()), std::streamsize( words * sizeof(uint64_t) ) );
    if ( not f ) return false;
    P.occ.swap( occ );
    P.nVertices = nVert;
    return true;
}

static size_t residentCached()
{
    size_t k = 0;
    for (ServePart const &P : g_serve.comp.parts)
        if ( P.dt and P.cached ) ++k;
    return k;
}

inline double serveTriBytes(ServePart const &P)
{
    return SERVE_TRI_BYTES_PER_VERTEX * double( std::max<uint64_t>( P.nVertices, 1 ) );
}

// the memory of the resident CACHED partitions (uncached ones are pinned and not counted)
static double residentBytes()
{
    double b = 0.;
    for (ServePart const &P : g_serve.comp.parts)
        if ( P.dt and P.cached ) b += serveTriBytes( P ) + ( P.index ? P.indexBytes : 0. );
    return b;
}

// may partition P be loaded next to the resident ones? (by bytes when automatic, else by count)
static bool roomToLoad(ServePart const &P)
{
    if ( g_serve.comp.byBytes ) return residentBytes() + serveTriBytes( P ) <= g_serve.comp.budgetBytes;
    return residentCached() < g_serve.comp.maxResident;
}

static void dropResident(ServePart &P)
{
    P.index.reset();                         // its Cell_handles point into the tessellation
    P.indexBytes = 0.;
    P.dt.reset();
    P.walks = 0;
}

// Loads partition p (dropping the least recently used cached ones beyond the cap). False when its
// cached tessellation cannot be read back.
static bool ensureResident(size_t const p, double &loadSeconds)
{
    ServePart &P = g_serve.comp.parts[p];
    if ( P.dt ) return true;
    while ( not roomToLoad( P ) )
    {
        size_t victim = g_serve.comp.parts.size();
        for (size_t q = 0; q < g_serve.comp.parts.size(); ++q)
        {
            ServePart const &Q = g_serve.comp.parts[q];
            if ( q == p or not Q.dt or not Q.cached ) continue;
            if ( victim == g_serve.comp.parts.size() or Q.lastUse < g_serve.comp.parts[victim].lastUse ) victim = q;
        }
        if ( victim == g_serve.comp.parts.size() ) break;
        dropResident( g_serve.comp.parts[victim] );
    }
    auto const t0 = std::chrono::steady_clock::now();
    std::unique_ptr<DT> dt( new DT );
    if ( not TessellationCache::tryLoad( *dt, P.opts ) ) return false;
#ifdef PHASE_SPACE
    if ( g_pe.ctx.vertexMass )   // the grid conventions' vertex-mass pass, once per load (not per request)
        prepareVertexMass( *dt, P.opts );
#endif
    loadSeconds += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    P.dt = std::move( dt );
    return true;
}

} // namespace psPointEvalDetail


void psServeCompositeBegin(User_options const &userOptions, int const totalPartitions)
{
    if ( g_serve.fd < 0 )
        throwError( "'--serve': the protocol channel is not set up (main() must call psServeRedirectStdout() before any output)." );
    if ( not g_pe.ctx.active )
        throwError( "'--serve': the point-evaluation context was not initialized." );
    g_serve.comp.parts.clear();
    g_serve.comp.parts.resize( size_t( std::max( 1, totalPartitions ) ) );
    g_serve.comp.verbose = userOptions.verboseLevel;
    g_serve.comp.flat = userOptions.psServeFlat and not userOptions.tessellationCacheDir.empty();
    g_serve.progress = userOptions.psServeProgress;
    g_serve.comp.done = 0;
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset() << " composite server over "
            << MESSAGE::cMagenta() << totalPartitions << MESSAGE::cReset() << " partition tessellations"
            << ( userOptions.tessellationCacheDir.empty()
                 ? " (no '--tessellation-cache': every partition stays in memory)"
                 : " (out of core: partitions live in '" + userOptions.tessellationCacheDir + "')" )
            << ".\n" << MESSAGE::Flush;
}


void psServeCompositeAddPartition(int const index, User_options &partOptions,
                                  std::function<void(std::vector<Particle_data>&)> const &selectParticles,
                                  double const *ownLo, double const *ownHi,
                                  std::function<std::shared_ptr<PSFlatPartition>(User_options&, std::string&)> const &flatPartition)
{
    ServePart &P = g_serve.comp.parts.at( size_t(index) );
    P.opts = partOptions;
    P.own.on = ( ownLo != nullptr );
    for (int d = 0; d < NO_DIM; ++d)
    {
        P.own.lo[d] = ownLo ? ownLo[d] : 0.;
        P.own.hi[d] = ownHi ? ownHi[d] : 0.;
    }
    auto const t0 = std::chrono::steady_clock::now();
    bool const caching = not P.opts.tessellationCacheDir.empty();
    char const *how = "built";

    bool const flat = caching and g_serve.comp.flat;
    std::string flatWhy, mapWhy;
#if defined(PHASE_SPACE) && NO_DIM==3
    auto flatMade = [&]()
    {
        std::string left;
        std::shared_ptr<PSFlatPartition> const made = flatPartition( P.opts, left );
        if ( not made ) flatWhy = "tessellated with CGAL (" + left + ")";
        return made and ( caching ? writeFlatPartition( *made, P.opts, mapWhy ) and mapFlatMesh( P, mapWhy ) : holdFlatMesh( P, *made, mapWhy ) );
    };
#else
    (void)flatPartition;
#endif
#ifdef PHASE_SPACE
    // '--flat-mesh': a flat mesh written for exactly these inputs is mapped, and that is all
    if ( flat and mapFlatMesh( P, mapWhy ) )
    {
        P.cached = true;
        how = "flat mesh";
    }
    else
#endif
#if defined(PHASE_SPACE) && NO_DIM==3
    // without one, and without a cached tessellation to make it from: made from the partition's own flat tessellation, where that
    // takes the partition (ps_flat_partition.h); nothing else is cached then
    if ( ( flat or not caching ) and flatPartition and not ( caching and TessellationCache::headerMatches( P.opts ) ) and flatMade() )
    {
        P.cached = caching;
        how = caching ? "built, flat mesh written" : "built as a flat mesh";
    }
    else
#endif
    // an earlier session (or a batch run with the cache) left this partition's tessellation AND
    // its map: register it without loading anything ('--flat-mesh' wants the tessellation: below)
    if ( not flat and caching and TessellationCache::headerMatches( P.opts ) and readOccupancy( P ) )
    {
        P.cached = true;
        how = "cached";
    }
    else
    {
        // the tessellation may be cached without its map (a batch run wrote it): load it; else
        // select the particles and build (and, with the cache, save) it
        std::unique_ptr<DT> dt( new DT );
        bool have = caching and TessellationCache::headerMatches( P.opts )
                    and TessellationCache::tryLoad( *dt, P.opts );
        if ( have )
            how = "loaded";
        else
        {
            std::vector<Particle_data> particles;
            selectParticles( particles );
            if ( not particles.empty() )
            {
                buildTessellation( &particles, P.opts, *dt );
                have = true;
            }
        }
        if ( not have )
        {
            P.occ.clear();              // no particles: owns nothing
            how = "empty";
        }
        else
        {
            P.nVertices = uint64_t( dt->number_of_vertices() );
            bool const cached = caching and TessellationCache::headerMatches( P.opts );
            bool mapped = false;
#ifdef PHASE_SPACE
            if ( flat )
            {
                // the flat mesh from this tessellation, then mapped (the partition is answered from it from now on); its
                // occupancy map is the partition's
                std::string why;
                mapped = writeFlatMesh( *dt, P.opts, why ) and mapFlatMesh( P, why );
                if ( mapped ) how = std::strcmp( how, "built" ) == 0 ? "built, flat mesh written" : "loaded, flat mesh written";
                else flatWhy = ( flatWhy.empty() ? "" : flatWhy + "; " ) + "its flat mesh was not written (" + why + "): it "
                             + ( cached ? "reloads from the cache when needed" : "stays in memory" );
            }
#endif
            if ( not mapped ) computeOccupancy( *dt, P, occFrameFromCtx() );
            if ( cached or mapped )
            {
                if ( cached ) writeOccupancy( P );
                P.cached = true;
                dt.reset();             // out of core: reloaded when a request needs it
            }
            else
            {
#ifdef PHASE_SPACE
                if ( g_pe.ctx.vertexMass )   // the grid conventions' vertex-mass pass, once (not per request)
                    prepareVertexMass( *dt, P.opts );
#endif
                P.dt = std::move( dt ); // no cache (or it could not be written): stays in memory
            }
        }
    }

    double const sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::lock_guard<std::mutex> lock( g_serve.comp.logMutex );
    ++g_serve.comp.done;
    serveProgress( "[partitions %d/%zu] partition %d: %s, %llu vertices, %.1f s\n", g_serve.comp.done, g_serve.comp.parts.size(),
                   index, how, (unsigned long long)P.nVertices, sec );
    if ( not flatWhy.empty() )
        serveProgress( "[partitions %d/%zu] partition %d: %s\n", g_serve.comp.done, g_serve.comp.parts.size(), index,
                       flatWhy.c_str() );
    MESSAGE::Message prog( g_serve.comp.verbose );
    prog << MESSAGE::cGreen() << "  [partitions " << g_serve.comp.done << "/" << g_serve.comp.parts.size() << "]"
         << MESSAGE::cReset() << MESSAGE::cDim() << "  partition " << index << ": " << how << ", "
         << P.nVertices << " vertices, " << MESSAGE::formatDuration(sec) << MESSAGE::cReset() << "\n"
         << MESSAGE::Flush;
}


namespace psPointEvalDetail {

// Composite run, phase 1: the resident set.
static void compositeResidentSet(User_options const &userOptions, size_t const nParts, uint64_t const nVertMax,
                                 size_t const nCached)
{
    // which cached partitions may be in memory at once: --serve-resident N, else as many as fit in the auto-tune memory budget
    // (their tessellations plus the cell indexes that exist; counting an index for every partition would keep fewer resident than
    // fit). LAMINA_SERVE_BUDGET_GB overrides the budget (tests).
    g_serve.comp.byBytes = false;
    if ( userOptions.serveResident > 0 )
        g_serve.comp.maxResident = size_t( userOptions.serveResident );
    else if ( nCached > 0 )
    {
        std::string why;
        double budget = autoTuneBudget( autoTunePhysicalRAM(), why );
        if ( double const v = Env::real( "LAMINA_SERVE_BUDGET_GB", 0. ); v > 0. )
            budget = v * gb::kMemory;
        g_serve.comp.byBytes = true;
        g_serve.comp.budgetBytes = budget;
        double const perPart = SERVE_TRI_BYTES_PER_VERTEX * double( std::max<uint64_t>( nVertMax, 1 ) );
        g_serve.comp.maxResident = size_t( std::max( 1., std::floor( budget / perPart ) ) );   // reported only
    }
    else
        g_serve.comp.maxResident = nParts;
    g_serve.comp.maxResident = std::max<size_t>( 1, std::min( g_serve.comp.maxResident, nParts ) );
}

// Composite request, phase 1: the partitions whose occupancy map holds one of the installed points.
static std::vector<size_t> compositeNeeded(size_t const nParts)
{
    // the buckets holding a requested point
    std::vector<uint64_t> want;
    int n[NO_DIM];
    double invW[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { n[d] = OCC_N; invW[d] = double(OCC_N) / g_pe.ctx.boxLen[d]; }
    heldBuckets( n, invW, want );
    std::vector<size_t> need;
    for (size_t p = 0; p < nParts; ++p)
    {
        std::vector<uint64_t> const &occ = g_serve.comp.parts[p].occ;
        if ( occ.empty() ) continue;
        for (size_t w = 0; w < OCC_WORDS; ++w)
            if ( occ[w] & want[w] ) { need.push_back( p ); break; }
    }
    // the resident ones first, so a load never evicts a partition this request still needs
    // while an already-loaded one waits
    std::stable_partition( need.begin(), need.end(), [](size_t p)
                           { return bool( g_serve.comp.parts[p].dt ) or g_serve.comp.parts[p].flatReady(); } );
    return need;
}

// Composite request, phase 2: the parallel loads (compositeStartLoads) and their state. The destructor waits for the
// loads in flight, so every exit path of a request does, and keeps those not evaluated (a request that is taken in parts).
struct CompositeLoads
{
    struct Prefetch { std::unique_ptr<DT> dt; bool ok = false, done = false; double sec = 0.; };
    std::vector<size_t> toLoad;
    std::vector<Prefetch> pre;
    std::vector<long> preIndex;
    std::mutex preMutex;
    std::condition_variable preCv;
    std::atomic<size_t> preNext{ 0 };
    std::vector<std::thread> loaders;
    ~CompositeLoads()
    {
        for (std::thread &t : loaders) if ( t.joinable() ) t.join();
        for (size_t i = 0; i < pre.size(); ++i)
            if ( pre[i].ok and pre[i].dt and not g_serve.comp.parts[toLoad[i]].dt ) g_serve.comp.parts[toLoad[i]].dt = std::move( pre[i].dt );
    }
};

// PARALLEL LOADS: the needed partitions not in memory are read back from the cache by background threads (as many as fit under
// the resident cap once the unneeded ones are dropped) while the resident ones are evaluated. The evaluation ORDER does not
// depend on the loads (resident first, then the others in 'need' order), so no answer does. The rest load one at a time afterwards.
static void compositeStartLoads(std::vector<size_t> const &need, size_t const nParts, CompositeLoads &L)
{
    std::vector<char> inNeed( nParts, 0 );
    for (size_t const p : need)
    {
        inNeed[p] = 1;
        if ( not g_serve.comp.parts[p].dt and not g_serve.comp.parts[p].flatReady() ) L.toLoad.push_back( p );
    }
    // how many of toLoad (in order) fit next to the resident ones
    auto fittingLoads = [&]() -> size_t
    {
        if ( not g_serve.comp.byBytes )
        {
            size_t const r = residentCached();
            return g_serve.comp.maxResident > r ? std::min( g_serve.comp.maxResident - r, L.toLoad.size() ) : 0;
        }
        double free = g_serve.comp.budgetBytes - residentBytes();
        size_t k = 0;
        while ( k < L.toLoad.size() and serveTriBytes( g_serve.comp.parts[L.toLoad[k]] ) <= free )
            free -= serveTriBytes( g_serve.comp.parts[L.toLoad[k++]] );
        return k;
    };
    size_t room = fittingLoads();
    while ( room < L.toLoad.size() )
    {
        size_t victim = nParts;
        for (size_t q = 0; q < nParts; ++q)
        {
            ServePart const &Q = g_serve.comp.parts[q];
            if ( inNeed[q] or not Q.dt or not Q.cached ) continue;
            if ( victim == nParts or Q.lastUse < g_serve.comp.parts[victim].lastUse ) victim = q;
        }
        if ( victim == nParts ) break;
        dropResident( g_serve.comp.parts[victim] );
        room = fittingLoads();
    }
    size_t const nPre = std::min( room, L.toLoad.size() );
    L.pre.resize( nPre );
    L.preIndex.assign( nParts, -1 );
    for (size_t i = 0; i < nPre; ++i) L.preIndex[L.toLoad[i]] = long(i);
    if ( nPre > 0 )
    {
        unsigned const hw = unsigned( dtfeHardwareThreads() );
        size_t const nThreads = std::min<size_t>( nPre, std::max<size_t>( 1, std::min( 8u, std::max( 1u, hw / 2u ) ) ) );
        for (size_t t = 0; t < nThreads; ++t)
            L.loaders.emplace_back( [&L, nPre]()   // (L outlives the threads: its destructor joins them)
            {
                for (;;)
                {
                    size_t const i = L.preNext.fetch_add( 1 );
                    if ( i >= nPre ) return;
                    auto const t0 = std::chrono::steady_clock::now();
                    std::unique_ptr<DT> dt( new DT );
                    ServePart &Q = g_serve.comp.parts[L.toLoad[i]];
                    bool const ok = TessellationCache::tryLoad( *dt, Q.opts );
#ifdef PHASE_SPACE
                    // the grid conventions' vertex-mass pass, once per load as ensureResident runs it (without it every
                    // point density read 0 from a partition loaded here); this partition's own tessellation and options
                    if ( ok and g_pe.ctx.vertexMass )
                        prepareVertexMass( *dt, Q.opts );
#endif
                    double const sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
                    std::lock_guard<std::mutex> lk( L.preMutex );
                    L.pre[i].dt = std::move( dt );
                    L.pre[i].ok = ok;
                    L.pre[i].sec = sec;
                    L.pre[i].done = true;
                    L.preCv.notify_all();
                }
            } );
    }
}

#ifdef PHASE_SPACE
/* Composite request, phase 3 for the partitions with a flat mesh ('--flat-mesh': mapped since the server started), all at once:
   their cells or the points go to the threads in turn. For points that make a grid each partition lists the cells near them (its
   index or its search tree; every cell where the grid fills the box), but few of them in a partition with many cells look theirs up
   in the trees as loose points do. Loose ones without trees look into the meshes' own indices, a few reads all over the files for each,
   until they have cost what the trees cost; those then answer a hundred times faster. */
static void compositeEvaluateFlat(std::vector<size_t> const &need, size_t const nFlat, bool const thin, int const bucketFloor)
{
    auto const t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> lists( nFlat );
    std::vector<FlatWork> work( nFlat );
    size_t cells = 0;
    for (size_t k = 0; k < nFlat; ++k) cells += size_t( g_serve.comp.parts[need[k]].flat->nc );
#if NO_DIM == 3
    Context &C = g_pe.ctx;
    double const points = double( C.nPoints );
    double toMake = 0., trees = 0.;
    for (ServePart const &P : g_serve.comp.parts) if ( P.tree ) trees += double( P.flat->nc ) * CellTree::bytesPerCell();
    for (size_t k = 0; k < nFlat; ++k) if ( ServePart const &P = g_serve.comp.parts[need[k]]; not P.tree ) toMake += double( P.flat->nc );
    std::atomic<int64_t> left{ std::numeric_limits<int64_t>::max() };
    if ( C.lattice and toMake == 0. )
    {
        double cost = 0.;                               // of the points on their own, from some of them
        size_t const some = std::min( C.nPoints, size_t(32) );
        for (size_t k = 0; k < nFlat; ++k)
            if ( ServePart const &P = g_serve.comp.parts[need[k]]; P.tree )
                for (size_t i = 0; i < some; ++i)
                    cost += CELLS_PER_TREE_LOOK + CELLS_PER_LEAF * double( P.tree->leavesAt( &C.pos[3*( ( 2 * i + 1 ) * C.nPoints / ( 2 * some ) )] ) );
        cost *= points / double( some );
        if ( not thin and cost < double( cells ) ) C.lattice = false;
        else if ( thin ) left = int64_t( cost );
    }
    bool const useIndex = C.lattice and ( thin or ( toMake > 0. and points * CELLS_PER_LOOK < double( cells ) ) );
    bool each = false;                                  // (no room for all the trees: one after the other)
    if ( not C.lattice and toMake > 0. )
    {
        double cost = points * CELLS_PER_LOOK;
        for (size_t k = 0; k < nFlat and cost < toMake; ++k)
            if ( ServePart const &P = g_serve.comp.parts[need[k]]; not P.tree and P.flat->nc > 0 )
                for (size_t p = 0; p < C.nPoints; ++p) cost += CELLS_PER_MEMBER * double( flatBucket( *P.flat, &C.pos[3*p] ).second );
        g_serve.comp.looked += cost;
        if ( g_serve.comp.looked >= toMake )
        {
            std::string why;
            each = trees + toMake * CellTree::bytesPerCell() > 0.25 * autoTuneBudget( autoTunePhysicalRAM(), why );
            if ( each and cost < toMake ) each = false;
            else
            {
                for (size_t k = 0; k < nFlat and not each; ++k)
                    if ( ServePart &P = g_serve.comp.parts[need[k]]; not P.tree ) P.tree.reset( new CellTree( *P.flat ) );
                g_serve.comp.looked = 0.;
            }
        }
    }
#else
    bool const useIndex = thin or g_pe.ctx.nPoints * 256 < cells;
#endif
    if ( useIndex )
        pointTasks( nFlat, cells, [&](size_t const k)
        {
            ServePart const &P = g_serve.comp.parts[need[k]];
#if NO_DIM == 3
            if ( P.tree and ( thin or P.flat->istart == nullptr ) ) return P.tree->around( C.axis, lists[k], left );
#endif
            flatCandidates( *P.flat, lists[k] );
#if NO_DIM == 3
            left -= int64_t( lists[k].size() );
#endif
        } );
#if NO_DIM == 3
    if ( left < 0 ) C.lattice = false;                  // (the cells near the grid cost more than its points on their own)
    bool const loose = not C.lattice;
#else
    bool const loose = false;
#endif
    for (size_t k = 0; k < nFlat; ++k)
    {
        ServePart &P = g_serve.comp.parts[need[k]];
        P.lastUse = ++g_serve.comp.clock;
        serveProgress( "[request %zu/%zu] partition %zu: flat mesh\n", k + 1, need.size(), need[k] );
        work[k] = FlatWork{ P.flat.get(), &P.opts, nullptr, useIndex and not loose ? &lists[k] : nullptr, [&need, k, t0]()
        {
            serveProgress( "[request %zu/%zu] partition %zu done in %.2f s (load 0.00 s, index 0.00 s)\n", k + 1, need.size(), need[k],
                           std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
        } };
    }
#if NO_DIM == 3
    if ( each )
    {
        for (size_t k = 0; k < nFlat; ++k)
        {
            ServePart const &P = g_serve.comp.parts[need[k]];
            std::unique_ptr<CellTree> const own( P.tree ? nullptr : new CellTree( *P.flat ) );
            work[k].tree = own ? own.get() : P.tree.get();
            interpolatePoints_phaseSpaceFlat( { work[k] }, bucketFloor );
        }
        return;
    }
    if ( loose ) for (size_t k = 0; k < nFlat; ++k) work[k].tree = g_serve.comp.parts[need[k]].tree.get();
#endif
    interpolatePoints_phaseSpaceFlat( work, useIndex ? 1 : bucketFloor );
}
#endif

// Composite request, phase 3: partition p (the k-th of the nNeed this request visits) loaded if need be and evaluated;
// an error message when its cached tessellation cannot be read back, else empty.
static std::string compositeEvaluatePartition(size_t const p, size_t const k, size_t const nNeed, bool const useIndex,
                                              int const bucketFloor, std::vector<Cell_handle> &candidates,
                                              CompositeLoads &L, double &loadSeconds, size_t &loaded)
{
    ServePart &P = g_serve.comp.parts[p];
    bool const wasResident = bool( P.dt );
    serveProgress( "[request %zu/%zu] partition %zu: %s\n", k, nNeed, p,
                   wasResident ? "in memory" : "loading from the cache" );
    auto const tPart = std::chrono::steady_clock::now();
    double const loadBefore = loadSeconds;
    double indexSeconds = 0.;
    std::string const unreadable = "partition " + std::to_string(p) + "'s cached tessellation could not be read back from '"
        + P.opts.tessellationCacheDir + "' (deleted, or the inputs changed since the server started); restart the server";
    if ( not wasResident )
    {
        long const i = L.preIndex[p];
        if ( i >= 0 )
        {
            std::unique_lock<std::mutex> lk( L.preMutex );
            L.preCv.wait( lk, [&]{ return L.pre[size_t(i)].done; } );
            if ( not L.pre[size_t(i)].ok ) return unreadable;
            P.dt = std::move( L.pre[size_t(i)].dt );
            loadSeconds += L.pre[size_t(i)].sec;
        }
        else if ( not ensureResident( p, loadSeconds ) )
            return unreadable;
        ++loaded;
    }
    g_pe.cellList = nullptr;
    // the index for a small request only once this partition has earned it (INDEX_AFTER_WALKS),
    // or when it exists already; else the walk
    // ... and, under the automatic resident set, only when the index fits next to the resident
    // partitions WITHOUT evicting one (a reload costs more than the index saves); else walk
    bool const indexFits = P.index or not g_serve.comp.byBytes or not P.cached
        or residentBytes() + g_serve.comp.indexPerVertex * double( std::max<uint64_t>( P.nVertices, 1 ) ) <= g_serve.comp.budgetBytes;
    bool const partIndex = useIndex and indexFits and ( P.index or P.walks >= INDEX_AFTER_WALKS );
    if ( useIndex and not indexFits and P.walks >= INDEX_AFTER_WALKS )
        serveProgress( "[request %zu/%zu] partition %zu: its cell index would not fit in memory, walking\n",
                       k, nNeed, p );
    if ( not partIndex ) ++P.walks;
    if ( not partIndex or g_pe.ctx.bucketFloor < 0 ) needBuckets( partIndex ? 1 : bucketFloor );   // (a walk wants more; an index takes any)
    if ( partIndex )
    {
        if ( not P.index )
        {
            serveProgress( "[request %zu/%zu] partition %zu: building its cell index\n", k, nNeed, p );
            auto const tIdx = std::chrono::steady_clock::now();
            P.index.reset( new ServeIndex );
            buildServeIndex( *P.dt, *P.index );
            indexSeconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - tIdx ).count();
            ServeIndex const &I = *P.index;
            P.indexBytes = double( I.cells.capacity() ) * sizeof(Cell_handle) + double( I.start.capacity() ) * sizeof(size_t)
                         + double( I.members.capacity() + I.stamp.capacity() ) * sizeof(uint32_t);
            g_serve.comp.indexPerVertex = P.indexBytes / double( std::max<uint64_t>( P.nVertices, 1 ) );
        }
        serveCandidates( *P.index, candidates );
        g_pe.cellList = &candidates;
    }
#ifdef PHASE_SPACE
    interpolatePoints_phaseSpace( *P.dt, P.opts );
#else
    interpolatePoints_standardOwn( *P.dt, P.opts, P.own );
#endif
    g_pe.cellList = nullptr;
    P.lastUse = ++g_serve.comp.clock;
    double const partSeconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - tPart ).count();
    serveProgress( "[request %zu/%zu] partition %zu done in %.2f s (load %.2f s, index %.2f s)\n", k, nNeed, p,
                   partSeconds, loadSeconds - loadBefore, indexSeconds );
    return std::string();
}

// Composite request, phase 4: the request's progress line and log line.
static void compositeRequestReport(User_options const &userOptions, size_t const nNeed, size_t const nParts, size_t const loaded,
                                   double const loadSeconds, std::chrono::steady_clock::time_point const tReq)
{
    serveProgress( "[request done] %zu points, %zu of %zu partitions, %zu loaded from the cache in %.1f s, %.2f s in all\n",
                   g_pe.ctx.nPoints, nNeed, nParts, loaded, loadSeconds,
                   std::chrono::duration<double>( std::chrono::steady_clock::now() - tReq ).count() );
    if ( userOptions.verboseLevel >= 2 or loaded > 0 )
    {
        MESSAGE::Message m( userOptions.verboseLevel );
        m << MESSAGE::cDim() << "  request of " << g_pe.ctx.nPoints << " points: " << nNeed
          << " of " << nParts << " partitions (" << loaded << " loaded from the cache in "
          << MESSAGE::formatDuration(loadSeconds) << ")" << MESSAGE::cReset() << "\n" << MESSAGE::Flush;
    }
}

} // namespace psPointEvalDetail


[[noreturn]] void psServeCompositeRun(User_options &userOptions)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    size_t const nParts = g_serve.comp.parts.size();
    uint64_t nVertTotal = 0, nVertMax = 0;
    size_t nCached = 0, nFlat = 0;
    double flatBytes = 0.;
    for (ServePart const &P : g_serve.comp.parts)
    {
        nVertTotal += P.nVertices;
        nVertMax = std::max( nVertMax, P.nVertices );
        if ( P.cached ) ++nCached;
#ifdef PHASE_SPACE
        if ( P.flat ) { ++nFlat; flatBytes += double( P.flat->fileBytes ); }
#endif
    }

    compositeResidentSet( userOptions, nParts, nVertMax, nCached );
    // '--flat-mesh': the mapped partitions are all "in memory" (the page cache holds what the requests read)
    if ( nFlat > 0 and nFlat == nCached )
        g_serve.comp.maxResident = nParts;
    char budgetText[32];
    std::snprintf( budgetText, sizeof budgetText, "%.1f GB", g_serve.comp.budgetBytes / gb::kMemory );

    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset() << " composite server ready: "
            << nParts << " partitions, " << nVertTotal << " vertices in total; "
            << ( nCached == 0 and nFlat == nParts
                 ? "all held in memory, as flat meshes (" + std::to_string( long( flatBytes / 1.e6 + 0.5 ) ) + " MB)"
                 : nFlat > 0 and nFlat == nCached
                 ? "every partition mapped from its flat mesh (" + std::to_string( long( flatBytes / 1.e6 + 0.5 ) ) + " MB)"
                 : nFlat > 0 and nCached > 0 ? std::to_string( nFlat ) + " mapped from their flat meshes, the others reloaded from the cache on demand"
                 : nCached == 0 ? std::string( "all held in memory" )
                 : g_serve.comp.byBytes ? "as many held in memory at once as fit in " + std::string( budgetText )
                                    + " (" + std::to_string( g_serve.comp.maxResident ) + " of the largest), the others reloaded from the cache on demand"
                 : std::to_string( g_serve.comp.maxResident ) + " held in memory at once (--serve-resident), the others reloaded from the cache on demand" )
            << "; close stdin to stop.\n" << MESSAGE::Flush;

    size_t const indexCells = size_t( 6.8 * double( std::max<uint64_t>( nVertMax, 1 ) ) );
    int const bucketFloor = int( std::pow( double(indexCells) / 16., 1. / double(NO_DIM) ) );
    std::vector<Cell_handle> candidates;
    serveHandshake( nVertTotal, uint32_t(nParts), uint32_t(g_serve.comp.maxResident) );

    serveLoop( userOptions, indexCells, [&](bool const useIndex) -> std::string
    {
        std::vector<size_t> need = compositeNeeded( nParts );
        size_t loaded = 0;
        double loadSeconds = 0.;
        auto const tReq = std::chrono::steady_clock::now();

        CompositeLoads loads;
        compositeStartLoads( need, nParts, loads );

        // the flat meshes first ('need' starts with the partitions in memory), then the others one by one
        size_t k = 0;
#ifdef PHASE_SPACE
        std::stable_partition( need.begin(), need.end(), [](size_t p) { return g_serve.comp.parts[p].flatReady(); } );
        while ( k < need.size() and g_serve.comp.parts[need[k]].flatReady() ) ++k;
        if ( k > 0 ) compositeEvaluateFlat( need, k, requestShare() <= THIN_SHARE, bucketFloor );
#endif
        while ( k < need.size() )
        {
            size_t const p = need[k];
            std::string const failure = compositeEvaluatePartition( p, ++k, need.size(), useIndex, bucketFloor,
                                                                    candidates, loads, loadSeconds, loaded );
            if ( not failure.empty() ) return failure;
        }
        compositeRequestReport( userOptions, need.size(), nParts, loaded, loadSeconds, tReq );
        return std::string();
    } );
}


// ======================================================================================
// Batch partition runs and the occupancy maps (DTFE.cpp's Lagrangian partition loop).
// --------------------------------------------------------------------------------------

#if defined(PHASE_SPACE) && NO_DIM==3
// whether a '--grid-window' run deposits partition 'o' from its flat mesh (ps_flat_window.h): the cache holds no tessellation of
// it, the mesh fits the run's inputs and cell filter, and the deposit is one the window load serves
static bool psFlatWindowServes(User_options const &o)
{
    using namespace psPointEvalDetail;
    if ( o.tessellationCacheDir.empty() or psPointEvalActive() or not TessellationCache::windowLoadWanted( o )
         or TessellationCache::headerMatches( o ) ) return false;
    psFlat::FileReader file( flatPath( o ) );
    psFlat::FlatHeader h;
    std::string why;
    return psFlat::openFlatWindow( file, TessellationCache::makeDescriptor( o ), flatFilterOf( o ), h, why );
}
#endif

// --grid-window: can partition 'partOpts' deposit into the window of 'mainOpts'? 1 = its occupancy map has a bucket inside the
// window, 0 = none (skipped: no selection, load or build), -1 = no usable map (process it). The map is validated by the same full
// descriptor as the cached tessellation; the window's bucket range is widened by one bucket each side so rounding never drops one.
// The occupancy map beside partition 'partOpts''s cached tessellation, validated as psOccupancyTouchesWindow says: 1 = read
// into 'occ', 0 = the partition owns no tetrahedron (occ empty), -1 = no usable map.
static int psReadOccupancyFile(User_options const &partOpts, std::vector<uint64_t> &occ)
{
    using namespace psPointEvalDetail;
    occ.clear();
    if ( partOpts.tessellationCacheDir.empty() ) return -1;
    std::ifstream f( occPath( partOpts ).c_str(), std::ios::binary );
    if ( not f ) return -1;
    char magic[8] = {0};
    uint32_t len = 0, n = 0;
    uint64_t nVert = 0, words = 0;
    f.read( magic, 8 );
    f.read( reinterpret_cast<char*>(&len), sizeof len );
    if ( not f or std::memcmp( magic, OCC_MAGIC, 8 ) != 0 or len == 0 or len > (1u<<20) ) return -1;
    std::string stored( size_t(len), '\0' );
    f.read( &stored[0], std::streamsize(len) );
    f.read( reinterpret_cast<char*>(&n), sizeof n );
    f.read( reinterpret_cast<char*>(&nVert), sizeof nVert );
    f.read( reinterpret_cast<char*>(&words), sizeof words );
    if ( not f or not cacheDescriptorMatches( stored, TessellationCache::makeDescriptor( partOpts ) ) or n != uint32_t(OCC_N)
         or (words != OCC_WORDS and words != 0) ) return -1;
    occ.assign( static_cast<size_t>(words), 0 );
    f.read( reinterpret_cast<char*>(occ.data()), std::streamsize( words * sizeof(uint64_t) ) );
    if ( not f ) { occ.clear(); return -1; }
    char tag[4] = {0};
    double alphaMap = -1.;
    bool alphaKnown = false;
    if ( f.read( tag, 4 ) and std::memcmp( tag, OCC_ALPHA_TAG, 4 ) == 0
         and f.read( reinterpret_cast<char*>(&alphaMap), sizeof alphaMap ) )
        alphaKnown = true;

    // the map holds the tetrahedra the server's cell filter kept; the descriptor pins all of that
    // filter except the non-periodic alpha shape (a periodic box never has one): trust the map only
    // when it kept at least the tetrahedra this run keeps
#ifdef PHASE_SPACE
    double const az = double( partOpts.psLagAlphaRadius );
#else
    double const az = 0.;
#endif
    bool filterOk;
    if ( partOpts.periodic and az <= 0. ) filterOk = true;
    else if ( not alphaKnown )            filterOk = false;
    else if ( az <= 0. )                  filterOk = ( alphaMap <= 0. );
    else                                  filterOk = ( alphaMap <= 0. or alphaMap >= az * (1. - 1.e-12) );
    if ( not filterOk ) { occ.clear(); return -1; }
    return words == 0 ? 0 : 1;             // 0: the partition owns no tetrahedron at all
}

// ... the map beside the cached tessellation, else the one its flat mesh holds (a partition kept as its flat mesh alone)
static int psReadOccupancyMap(User_options const &partOpts, std::vector<uint64_t> &occ)
{
    int const r = psReadOccupancyFile( partOpts, occ );
#ifdef PHASE_SPACE
    using namespace psPointEvalDetail;
    if ( r >= 0 or partOpts.tessellationCacheDir.empty() ) return r;
    psFlat::FileReader file( flatPath( partOpts ) );
    psFlat::FlatHeader h;
    std::string why;
    if ( not psFlat::openFlatWindow( file, TessellationCache::makeDescriptor( partOpts ), flatFilterOf( partOpts ), h, why )
         or h.len[psFlat::OCC] != OCC_WORDS * sizeof(uint64_t) ) return r;
    occ.assign( OCC_WORDS, 0 );
    if ( not file.read( h.off[psFlat::OCC], h.len[psFlat::OCC], reinterpret_cast<char*>( occ.data() ) ) ) { occ.clear(); return r; }
    for (uint64_t const w : occ) if ( w ) return 1;
    return 0;
#else
    return r;
#endif
}

int psOccupancyTouchesWindow(User_options const &partOpts, User_options const &mainOpts)
{
    using namespace psPointEvalDetail;
    if ( not mainOpts.psWindowOn ) return -1;
    std::vector<uint64_t> occ;
    int const r = psReadOccupancyMap( partOpts, occ );
    if ( r <= 0 ) return r;

    OccFrame const F = occFrameFrom( partOpts );
    Box const &b = mainOpts.regionOn ? mainOpts.region : mainOpts.boxCoordinates;
    std::vector<int> bk[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const lo = double( b.coords[2*d] );
        double const dx = ( double( b.coords[2*d+1] ) - lo ) / double( mainOpts.gridSize[d] );
        double const x0 = lo + double( mainOpts.psWindowLo[d] ) * dx;
        double const x1 = lo + double( mainOpts.psWindowLo[d] + mainOpts.psWindowDims[d] ) * dx;
        double const w = double(OCC_N) / F.boxLen[d];
        long b0 = long( std::floor( (x0 - F.boxLo[d]) * w ) ) - 1;
        long b1 = long( std::floor( (x1 - F.boxLo[d]) * w ) ) + 1;
        if ( F.periodic )
        {
            if ( b1 - b0 + 1 >= OCC_N ) { b0 = 0; b1 = OCC_N - 1; }
            for (long q = b0; q <= b1; ++q) bk[d].push_back( int( ((q % OCC_N) + OCC_N) % OCC_N ) );
        }
        else
        {
            b0 = std::max( 0L, std::min( b0, long(OCC_N) - 1 ) );
            b1 = std::max( 0L, std::min( b1, long(OCC_N) - 1 ) );
            for (long q = b0; q <= b1; ++q) bk[d].push_back( int(q) );
        }
    }
    // every combination of the per-axis bucket lists (an odometer over them, the last axis fastest)
    size_t idx[NO_DIM] = {};
    for (int d = 0; d < NO_DIM; ++d) if ( bk[d].empty() ) return 0;
    for (;;)
    {
        size_t q = 0;
        for (int d = 0; d < NO_DIM; ++d) q = q * OCC_N + size_t( bk[d][idx[d]] );
        if ( (occ[q >> 6] >> (q & 63)) & 1u ) return 1;
        int d = NO_DIM - 1;
        while ( d >= 0 and ++idx[d] == bk[d].size() ) { idx[d] = 0; --d; }
        if ( d < 0 ) break;
    }
    return 0;
}

// --grid-window: crops partition 'partOpts''s sub-grid to the part of the window its occupancy map can reach (psSubgridBox
// then allocates, deposits, normalizes and merges only that box, not the whole window: on a 2048^2 x 32 stack window with 64
// partitions a few tenths of it). The buckets of the map inside the window, widened by two cells and a bucket each side
// (so the deposit's own span tests, in float or double, with the sampled deposit's one-cell ring, can never reach a window
// cell outside the crop), are projected on each axis; the crop is the hull of the cells they cover there, or on a periodic
// axis the window spans whole, the complement of the largest gap (a box that may wrap, as psSubgridBox's). Every tet that
// reaches the window then reaches it inside the crop only, so the pass takes the same tets, units and cells: the grids
// are the same bytes. Sets partOpts.psWindowCrop*; false (no crop) without a usable map or when the crop is the window.
static bool windowCropFromMap(User_options &partOpts, User_options const &mainOpts, std::vector<uint64_t> const &occ,
                              bool noReachCell = false);

bool psOccupancyWindowCrop(User_options &partOpts, User_options const &mainOpts)
{
    partOpts.psWindowCropOn = false;
    partOpts.psWindowCropLate = false;
    if ( not mainOpts.psWindowOn ) return false;
    std::vector<uint64_t> occ;
    int const r = psReadOccupancyMap( partOpts, occ );
    if ( r < 0 ) { partOpts.psWindowCropLate = true; return false; }   // no map yet: its tessellation makes one
    if ( r == 0 ) return false;
    return windowCropFromMap( partOpts, mainOpts, occ );
}

// ... the crop from a map (the file's, or the one a partition's tessellation just made: psOccupancyAfterBuild). A partition
// whose map reaches no window cell: false (a run that planned by a map skipped it), or with noReachCell (the late crop: the
// partition is planned and runs) the window's first cell alone, which no tet of it reaches
static bool windowCropFromMap(User_options &partOpts, User_options const &mainOpts, std::vector<uint64_t> const &occ,
                              bool const noReachCell)
{
    using namespace psPointEvalDetail;
    partOpts.psWindowCropOn = false;
    OccFrame const F = occFrameFrom( partOpts );
    Box const &b = mainOpts.regionOn ? mainOpts.region : mainOpts.boxCoordinates;
    double lo[NO_DIM], dx[NO_DIM];
    long n[NO_DIM], wLo[NO_DIM], wD[NO_DIM];
    std::vector<long> bk[NO_DIM];   // the window's buckets (widened), as unwrapped indices
    for (int d = 0; d < NO_DIM; ++d)
    {
        n[d] = long( mainOpts.gridSize[d] );
        wLo[d] = long( mainOpts.psWindowLo[d] );
        wD[d] = long( mainOpts.psWindowDims[d] );
        if ( n[d] <= 0 or wD[d] <= 0 ) return false;
        lo[d] = double( b.coords[2*d] );
        dx[d] = ( double( b.coords[2*d+1] ) - lo[d] ) / double( n[d] );
        double const x0 = lo[d] + double( wLo[d] - 2 ) * dx[d];
        double const x1 = lo[d] + double( wLo[d] + wD[d] + 2 ) * dx[d];
        double const w = double(OCC_N) / F.boxLen[d];
        long b0 = long( std::floor( (x0 - F.boxLo[d]) * w ) ) - 1;
        long b1 = long( std::floor( (x1 - F.boxLo[d]) * w ) ) + 1;
        if ( F.periodic ) { if ( b1 - b0 + 1 >= OCC_N ) { b0 = 0; b1 = OCC_N - 1; } }
        else
        {
            b0 = std::max( 0L, std::min( b0, long(OCC_N) - 1 ) );
            b1 = std::max( 0L, std::min( b1, long(OCC_N) - 1 ) );
        }
        for (long q = b0; q <= b1; ++q) bk[d].push_back( q );
    }
    // the occupied buckets among the window's: their indices on each axis
    std::vector<char> hit[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) hit[d].assign( bk[d].size(), char(0) );
    size_t idx[NO_DIM] = {};
    bool any = false;
    for (;;)
    {
        size_t q = 0;
        for (int d = 0; d < NO_DIM; ++d) q = q * OCC_N + size_t( ((bk[d][idx[d]] % OCC_N) + OCC_N) % OCC_N );
        if ( (occ[q >> 6] >> (q & 63)) & 1u )
        {
            any = true;
            for (int d = 0; d < NO_DIM; ++d) hit[d][idx[d]] = 1;
        }
        int d = NO_DIM - 1;
        while ( d >= 0 and ++idx[d] == bk[d].size() ) { idx[d] = 0; --d; }
        if ( d < 0 ) break;
    }
    if ( not any and noReachCell )
    {
        bool smaller = false;
        for (int d = 0; d < NO_DIM; ++d) smaller = smaller or wD[d] > 1;
        if ( not smaller ) return false;
        partOpts.psWindowCropOn = true;
        for (int d = 0; d < NO_DIM; ++d) { partOpts.psWindowCropLo[d] = size_t( wLo[d] ); partOpts.psWindowCropDims[d] = 1; }
        return true;
    }
    if ( not any ) return false;   // (a partition the skip test would have dropped: leave it alone)
    size_t cropLo[NO_DIM], cropDims[NO_DIM];
    bool smaller = false;
    for (int d = 0; d < NO_DIM; ++d)
    {
        // the window's cells (window-local j = 0..wD-1) within a bucket and two cells of a hit bucket
        std::vector<char> need( size_t(wD[d]), char(0) );
        double const bl = F.boxLen[d] / double(OCC_N);
        for (size_t i = 0; i < bk[d].size(); ++i)
        {
            if ( not hit[d][i] ) continue;
            long const q = bk[d][i];
            long const cA = long( std::floor( (F.boxLo[d] + double(q - 1) * bl - lo[d]) / dx[d] ) ) - 2;
            long const cB = long( std::floor( (F.boxLo[d] + double(q + 2) * bl - lo[d]) / dx[d] ) ) + 2;
            if ( mainOpts.periodic and cB - cA + 1 >= n[d] ) { std::fill( need.begin(), need.end(), char(1) ); break; }
            for (long c = cA; c <= cB; ++c)
            {
                long g = c;
                if ( mainOpts.periodic ) g = ((c % n[d]) + n[d]) % n[d];
                else if ( g < 0 or g >= n[d] ) continue;
                long j = g - wLo[d];
                if ( mainOpts.periodic ) j = ((j % n[d]) + n[d]) % n[d];
                if ( j >= 0 and j < wD[d] ) need[size_t(j)] = 1;
            }
        }
        long first = -1, last = -1;
        for (long j = 0; j < wD[d]; ++j) if ( need[size_t(j)] ) { if ( first < 0 ) first = j; last = j; }
        if ( first < 0 ) return false;
        long a = first, len = last - first + 1;   // the crop, window-local: [a, a + len), wrapping only a whole periodic axis
        if ( mainOpts.periodic and wD[d] == n[d] and need[0] and need[size_t(wD[d] - 1)] )
        {
            long bestLen = 0, bestStart = -1, cur = -1;   // the largest strictly interior run of unneeded cells
            for (long j = 0; j < wD[d]; ++j)
            {
                if ( not need[size_t(j)] ) { if ( cur < 0 ) cur = j; }
                else if ( cur >= 0 ) { if ( j - cur > bestLen ) { bestLen = j - cur; bestStart = cur; } cur = -1; }
            }
            if ( bestLen <= 0 ) { a = 0; len = wD[d]; }
            else { a = bestStart + bestLen; len = wD[d] - bestLen; }
        }
        long g0 = wLo[d] + a;
        if ( mainOpts.periodic ) g0 %= n[d];
        cropLo[d] = size_t( g0 );
        cropDims[d] = size_t( len );
        if ( len < wD[d] ) smaller = true;
    }
    if ( not smaller ) return false;
    partOpts.psWindowCropOn = true;
    for (int d = 0; d < NO_DIM; ++d) { partOpts.psWindowCropLo[d] = cropLo[d]; partOpts.psWindowCropDims[d] = cropDims[d]; }
    return true;
}

bool psTessellationCached(User_options const &opts)
{
    if ( opts.tessellationCacheDir.empty() ) return false;
    if ( TessellationCache::headerMatches( opts ) ) return true;
#if defined(PHASE_SPACE) && NO_DIM==3
    return psFlatWindowServes( opts );
#else
    return false;
#endif
}

#if defined(PHASE_SPACE) && NO_DIM==3
// The cells of partition 'opts' within reach of its window from its flat mesh, as 'dt' (ps_flat_window.h), with the load's record.
// False where that does not apply (psFlatWindowServes), or with why where the file cannot be read back
bool psLoadFlatWindow(DT &dt, User_options const &opts, std::string &why)
{
    using namespace psPointEvalDetail;
    why.clear();
    if ( not psFlatWindowServes( opts ) ) return false;
    std::shared_ptr<TessellationCache::WindowLoad> info( new TessellationCache::WindowLoad );
    std::string const path = flatPath( opts );
    dt.clear();
    if ( not psFlat::readFlatWindow( path, TessellationCache::makeDescriptor( opts ), flatFilterOf( opts ), dt, opts, *info, why ) )
    {
        dt.clear();
        why = "the compact copy '" + path + "' matched this partition's descriptor but could not be read back (" + why
            + "). Delete it (the run then tessellates the partition) or run without '--tessellation-cache'.";
        return false;
    }
    std::lock_guard<std::mutex> lock( TessellationCache::windowLoadMutex() );
    TessellationCache::windowLoadTable()[ static_cast<void const*>( &dt ) ] = info;
    return true;
}
#endif

/* '--flat-mesh' in a grid run: each partition's flat mesh is left in the tessellation cache instead of its tessellation, for
   Explore's server and its exact zoom. A partition that is tessellated without CGAL's structures writes it from its own arrays,
   the others from CGAL's tessellation. Never fatal: a file that is not written leaves the run as it is. */
bool psKeepsFlatMesh(User_options const &o)
{
#ifdef PHASE_SPACE
    return o.psServeFlat and not o.psServe and o.psUseSubgrid and not o.psWindowOn and not o.tessellationCacheDir.empty();
#else
    (void)o;
    return false;
#endif
}

#ifdef PHASE_SPACE
bool psFlatMeshPresent(User_options const &o)
{
    using namespace psPointEvalDetail;
    psFlat::FileReader file( flatPath( o ) );
    psFlat::FlatHeader h;
    std::string why;
    return psFlat::openFlatWindow( file, TessellationCache::makeDescriptor( o ), flatFilterOf( o ), h, why );
}

static struct { std::mutex mutex; int written = 0, refused = 0; std::string why; } flatTally;
static bool psFlatCount(bool const ok, std::string const &why)
{
    std::lock_guard<std::mutex> lock( flatTally.mutex );
    ++( ok ? flatTally.written : flatTally.refused );
    if ( not ok and flatTally.why.empty() ) flatTally.why = why;
    return ok;
}
void psFlatMeshesWritten(int &written, int &refused, std::string &why, bool const reset)
{
    std::lock_guard<std::mutex> lock( flatTally.mutex );
    written = flatTally.written; refused = flatTally.refused; why = flatTally.why;
    if ( reset ) { flatTally.written = flatTally.refused = 0; flatTally.why.clear(); }
}

void psFlatMeshReserve(std::string const &dir, double const bytes)
{
    std::lock_guard<std::mutex> const lock( psPointEvalDetail::g_flatWritingMutex );
    psPointEvalDetail::g_flatReserveDir = dir;
    psPointEvalDetail::g_flatReserve = bytes;
}

bool psWriteFlatMesh(DT &dt, User_options &o, std::string &why)
{
    return psFlatCount( psPointEvalDetail::writeFlatMesh( dt, o, why ), why );
}
#if NO_DIM==3
bool psWriteFlatPartition(PSFlatPartition const &P, User_options &o, std::string &why)
{
    return psFlatCount( psPointEvalDetail::writeFlatPartition( P, o, why ), why );
}

bool psPointEvalFlat(PSFlatPartition const &P, User_options &o, std::string &why, int const threads)
{
    using namespace psPointEvalDetail;
    std::vector<uint32_t> cells;
    psFlat::FlatMesh m;
    if ( not viewFlatPartition( P, cells, m, why ) ) return false;
    std::unique_ptr<CellTree const> const tree( g_pe.ctx.lattice ? nullptr : new CellTree( m ) );      // (the cells look for the points of a grid)
    interpolatePoints_phaseSpaceFlat( { FlatWork{ &m, &o, tree.get(), nullptr, nullptr } }, 0, threads );
    return true;
}
#endif
#endif

bool psOccupancyMapPresent(User_options const &opts)
{
    std::vector<uint64_t> occ;
    return psReadOccupancyMap( opts, occ ) >= 0;
}

// A batch partition's occupancy map, made once its tessellation is built or loaded (one pass of the cell filter on the free
// cores), for two uses:
//  - a partition run with '--tessellation-cache' leaves it beside its cached tessellation when none is there yet, so a later
//    --grid-window run skips the partitions that never reach its window and a composite server registers the partition
//    without loading it;
//  - a --grid-window run that found no map when it planned the partition (psWindowCropLate: the run that builds the cache, or
//    one without '--tessellation-cache') crops the partition's window from it as psOccupancyWindowCrop does from the file:
//    the map is the one written, so the crop is the one a later run reads, and every tet that reaches the window reaches it
//    inside the crop (the same tets, units and cells: the same bytes); one that reaches no window cell gets the window's first
//    cell alone (nothing to deposit, as a planned run skips it). With a cache folder always (the tuner booked the
//    crop); without one only for a window of at least 4M cells (the pass then costs less than the grids it saves);
//    LAMINA_TEST_LATE_CROP_ALL=1 for any window.
// Returns true when it cropped.
bool psOccupancyAfterBuild(DT &dt, User_options &partOpts)
{
#ifdef PHASE_SPACE
    using namespace psPointEvalDetail;
    bool const late = partOpts.psWindowCropLate and partOpts.psWindowOn and not partOpts.psWindowCropOn;
    partOpts.psWindowCropLate = false;
    if ( not partOpts.psUseSubgrid ) return false;
    if ( TessellationCache::windowLoaded( dt ) ) return false;          // only the window's cells: no map from them
    ServePart P;
    P.opts = partOpts;
    bool const write = not partOpts.tessellationCacheDir.empty() and TessellationCache::headerMatches( partOpts )
                       and not readOccupancy( P );                       // (cached, and no map there yet)
    double windowCells = 1.;
    for (int d = 0; d < NO_DIM; ++d) windowCells *= double( partOpts.psWindowDims[d] );
    // (with a cache folder the tuner booked the crop whatever the window: so it crops even when nothing is written --
    // the save refused for lack of disk, or a map there that failed the alpha check -- auto_tune.cc in.windowCrop)
    bool const crop = late and ( write or not partOpts.tessellationCacheDir.empty() or windowCells >= double( 1 << 22 )
                                 or Env::flag( "LAMINA_TEST_LATE_CROP_ALL" ) );
    if ( not write and not crop ) return false;
    P.nVertices = uint64_t( dt.number_of_vertices() );
    computeOccupancy( dt, P, occFrameFrom( partOpts ) );
    if ( write ) writeOccupancy( P );
    return crop and windowCropFromMap( partOpts, partOpts, P.occ, true );   // (a partition's options hold the run's window)
#else
    (void)dt; (void)partOpts;
    return false;
#endif
}
