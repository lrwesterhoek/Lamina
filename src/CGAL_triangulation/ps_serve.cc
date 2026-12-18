/* '--serve' (both binaries): the point-evaluation server over stdin/stdout, one tessellation or a COMPOSITE of partition
   tessellations, plus the partitions' occupancy maps (which a batch '--grid-window' run reads too). Every request is answered by
   the '--sample-points' machinery of ps_point_eval.cc, so an answer is bit-identical to a batch run's. */

#include "ps_point_eval_detail.h"

#include "tessellation_cache.h"
#include "cell_chunks.h"
#include "../auto_tune.h"

#include <mutex>
#include <unordered_map>
#include "../env_knobs.h"
#include "../run_mode.h"


// '--tessellation-cache' load or build of a tessellation plus its vertex densities (triangulation.cpp,
// the first half of DTFE_interpolation); true when it came from the cache. Composite --serve only.
bool buildTessellation(std::vector<Particle_data> *p, User_options &userOptions, DT &dt);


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
    std::unique_ptr<psFlat::FlatMesh> flat;  // '--flat-mesh': its mapped flat mesh (then dt stays null)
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

inline int serveBucketOf(ServeIndex const &I, double x, int d)
{
    int b = int( std::floor( (x - g_pe.ctx.boxLo[d]) * I.invW[d] ) );
    if ( b < 0 ) b = 0;                      // wrapped periodic points never are; others clamp
    if ( b >= I.n[d] ) b = I.n[d] - 1;
    return b;
}

#ifdef PHASE_SPACE
inline PosReal storedEulerian(psFlat::FlatCell const &c, int v, int d)
{
    return c.vertex(v).info().eulerianPosition(d);
}
#endif

// the cell's bucket range in a grid of n[d] buckets of width 1 / invW[d] (unwrapped for periodic axes; callers wrap);
// false = no overlap
template <class CellT>
static bool serveRangeOf(int const n[NO_DIM], double const invW[NO_DIM], CellT const &c, int lo[NO_DIM], int hi[NO_DIM])
{
    struct { int const *n; double const *invW; } const I{ n, invW };
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const x0 = double( storedEulerian(c, 0, d) );
        double eMin = x0, eMax = x0;
        for (int v = 1; v <= NO_DIM; ++v)
        {
            double x = double( storedEulerian(c, v, d) );
            if ( g_pe.ctx.periodic )
            {
                double const r = x - x0;
                if ( r >  0.5 * g_pe.ctx.boxLen[d] ) x -= g_pe.ctx.boxLen[d];
                if ( r < -0.5 * g_pe.ctx.boxLen[d] ) x += g_pe.ctx.boxLen[d];
            }
            eMin = std::min( eMin, x );
            eMax = std::max( eMax, x );
        }
        double const margin = 1.e-5 * (eMax - eMin) + 1.e-12 + 2. * g_pe.ctx.canon.epsAbs;
        lo[d] = int( std::floor( (eMin - margin - g_pe.ctx.boxLo[d]) * I.invW[d] ) );
        hi[d] = int( std::floor( (eMax + margin - g_pe.ctx.boxLo[d]) * I.invW[d] ) );
        if ( g_pe.ctx.periodic )
        {
            if ( hi[d] - lo[d] + 1 >= I.n[d] ) { lo[d] = 0; hi[d] = I.n[d] - 1; }
        }
        else
        {
            if ( lo[d] < 0 ) lo[d] = 0;
            if ( hi[d] >= I.n[d] ) hi[d] = I.n[d] - 1;
            if ( lo[d] > hi[d] ) return false;
        }
    }
    return true;
}

static bool serveRange(ServeIndex const &I, Cell_handle const &c, int lo[NO_DIM], int hi[NO_DIM])
{
    return serveRangeOf( I.n, I.invW, c, lo, hi );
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
    I.start.assign( nTot + 1, 0 );
    std::vector<size_t> fill;
    for (int pass = 0; pass < 2; ++pass)
    {
        for (size_t ci = 0; ci < T; ++ci)
        {
            int lo[NO_DIM], hi[NO_DIM];
            if ( not serveRange( I, I.cells[ci], lo, hi ) ) continue;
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
    size_t const nTot = I.start.size() - 1;
    std::vector<uint64_t> used( (nTot + 63) / 64, 0 );
    for (size_t i = 0; i < g_pe.ctx.nPoints; ++i)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
            b = b * size_t(I.n[d]) + size_t( serveBucketOf( I, g_pe.ctx.pos[i*NO_DIM+d], d ) );
        used[b >> 6] |= uint64_t(1) << (b & 63);
    }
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

// The share of the THIN_N^NO_DIM buckets over the box that hold a point of 'pts' (as received: periodic points wrapped here,
// others clamped to the edge buckets).
static double requestShare(std::vector<double> const &pts)
{
    size_t nTot = 1;
    for (int d = 0; d < NO_DIM; ++d) nTot *= size_t(THIN_N);
    std::vector<uint64_t> used( (nTot + 63) / 64, 0 );
    size_t held = 0;
    size_t const n = pts.size() / NO_DIM;
    for (size_t i = 0; i < n; ++i)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
        {
            double const len = g_pe.ctx.boxLen[d];
            double v = pts[i*NO_DIM+d] - g_pe.ctx.boxLo[d];
            if ( g_pe.ctx.periodic )
            {
                v = std::fmod( v, len );
                if ( v < 0. ) v += len;
            }
            int c = int( std::min( std::max( v / len, 0. ), 1. ) * THIN_N );
            if ( c >= THIN_N ) c = THIN_N - 1;
            b = b * size_t(THIN_N) + size_t(c);
        }
        uint64_t const bit = uint64_t(1) << (b & 63);
        if ( not ( used[b >> 6] & bit ) ) { used[b >> 6] |= bit; ++held; }
    }
    return double(held) / double(nTot);
}

/* The request loop shared by the single and the composite server. 'evaluate' collects the streams of the installed query points
   and returns an empty string, or an error message (the request is then refused and the session continues). 'indexCells': fewer
   points than 1/64 of it go through the servers' cell indices ('useIndex'), and so does a request of any size whose points fill
   at most THIN_SHARE of the box (an image plane: requestShare); the others walk the tessellation(s) with buckets about
   'bucketFloor' per axis. */
template <typename Evaluate>
[[noreturn]] void serveLoop(User_options &userOptions, size_t const indexCells, int const bucketFloor,
                            Evaluate evaluate)
{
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

        bool const useIndex = n * 64 < uint64_t(indexCells) or requestShare( pts ) <= THIN_SHARE;
        setQueryPoints( std::move(pts), useIndex ? 1 : bucketFloor );
        std::string const failure = evaluate( useIndex );
        g_pe.cellList = nullptr;
        if ( not failure.empty() )
        {
            serveError( failure );
            continue;
        }
        psPointEvalFinalize( userOptions );

        uint64_t const R = g_pe.ctx.perStream ? uint64_t( g_pe.ctx.outRecords.size() / (1 + noVelComp) ) : 0;
        serveWrite( "DTFEPTS1", 8 );
        serveWrite( &n, sizeof(n) );
        serveWrite( &R, sizeof(R) );
        serveWriteVec( g_pe.ctx.outDen );
        serveWriteVec( g_pe.ctx.outVel );
        serveWriteVec( g_pe.ctx.outDisp );
        serveWriteVec( g_pe.ctx.outStreams );
        if ( g_pe.ctx.psCaustics )   serveWriteVec( g_pe.ctx.outCaustic );
        if ( g_pe.ctx.ptsDenGrad )   serveWriteVec( g_pe.ctx.outDenGrad );
        if ( g_pe.ctx.ptsVelGrad )   serveWriteVec( g_pe.ctx.outVelGrad );
        if ( g_pe.ctx.perStream )
        {
            serveWriteVec( g_pe.ctx.outOffsets );
            serveWriteVec( g_pe.ctx.outRecords );
            if ( g_pe.ctx.perStreamIds ) serveWriteVec( g_pe.ctx.outIds );
            if ( g_pe.ctx.ptsDenGrad )   serveWriteVec( g_pe.ctx.outRecGrad );
        }
        if ( g_pe.ctx.ptsScalar )
        {
            serveWriteVec( g_pe.ctx.outScalar );
            if ( g_pe.ctx.perStream ) serveWriteVec( g_pe.ctx.outRecScalar );
        }
        if ( g_pe.ctx.ptsLagrangian ) serveWriteVec( g_pe.ctx.outRecLag );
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
    serveLoop( userOptions, nCells, bucketFloor, [&](bool const useIndex) -> std::string
    {
        auto const t0 = std::chrono::steady_clock::now();
        serveProgress( "[request 1/1] one tessellation: in memory\n" );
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

inline int occBucket(double x, int d)
{
    double const w = double(OCC_N) / g_pe.ctx.boxLen[d];
    int b = int( std::floor( (x - g_pe.ctx.boxLo[d]) * w ) );
    if ( g_pe.ctx.periodic )
    {
        b %= OCC_N;
        if ( b < 0 ) b += OCC_N;
    }
    else
    {
        if ( b < 0 ) b = 0;
        if ( b >= OCC_N ) b = OCC_N - 1;
    }
    return b;
}

// The bucket frame of an occupancy map: the box it covers (the run's region), its periodicity and
// the canonical-frame slack. The server takes it from its point-evaluation context; a batch
// partition run (its map writer, and the --grid-window partition skip) builds the same from the
// partition's options -- the region is the box in both, from the moment the header is read.
struct OccFrame
{
    double boxLo[NO_DIM], boxLen[NO_DIM];
    bool   periodic = false;
    double epsAbs = 0.;
};

static OccFrame occFrameFromCtx()
{
    OccFrame F;
    for (int d = 0; d < NO_DIM; ++d) { F.boxLo[d] = g_pe.ctx.boxLo[d]; F.boxLen[d] = g_pe.ctx.boxLen[d]; }
    F.periodic = g_pe.ctx.periodic;
    F.epsAbs = g_pe.ctx.canon.epsAbs;
    return F;
}

static OccFrame occFrameFrom(User_options const &o)
{
    OccFrame F;
    for (int d = 0; d < NO_DIM; ++d)
    {
        F.boxLo[d]  = double( o.region.coords[2*d] );
        F.boxLen[d] = double( o.region.coords[2*d+1] ) - double( o.region.coords[2*d] );
    }
    F.periodic = o.periodic;
    User_options c = o;                // Frame::init takes a non-const reference
    Frame canon;
    canon.init( c );
    F.epsAbs = canon.epsAbs;
    return F;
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
        double const w = double(OCC_N) / F.boxLen[d];
        lo[d] = int( std::floor( (eMin - margin - F.boxLo[d]) * w ) );
        hi[d] = int( std::floor( (eMax + margin - F.boxLo[d]) * w ) );
        if ( F.periodic )
        {
            if ( hi[d] - lo[d] + 1 >= OCC_N ) { lo[d] = 0; hi[d] = OCC_N - 1; }
        }
        else
        {
            lo[d] = std::max( 0, std::min( lo[d], OCC_N - 1 ) );
            hi[d] = std::max( 0, std::min( hi[d], OCC_N - 1 ) );
        }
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

static std::string flatPath(User_options const &o) { return psFlat::flatPathOf( TessellationCache::cachePath( o ) ); }

// the flat index's bucket widths: its grid over the run's box (the same frame as the servers' cell index)
static void flatIndexFrame(psFlat::FlatMesh &m)
{
    for (int d = 0; d < NO_DIM; ++d)
        m.invW[d] = double( m.nb[d] ) / g_pe.ctx.boxLen[d];
}

// Partition P's flat mesh from its tessellation 'dt' (loaded or just built, read-only but for the vertex-mass pass): the cells
// the point evaluation keeps (psFilterCell, as interpolatePoints_phaseSpace runs it), their vertices, the vertex-mass ratios
// (prepareVertexMass: stored whatever this server's '--ps-vertex-mass'), a cell index over the kept cells and the occupancy
// map, written beside the cached tessellation. False, with why, when it could not be written (the partition then loads its
// tessellation as without '--flat-mesh').
static bool writeFlatMesh(DT &dt, ServePart &P, std::string &why)
{
    User_options &opts = P.opts;
    prepareVertexMass( dt, opts );
    Box boxCoordinates = opts.region;
    psFlat::FlatArrays A;
    A.dtVertices = uint64_t( dt.number_of_vertices() );
    std::unordered_map<void const *, uint32_t> id;
    id.reserve( dt.number_of_vertices() );
    auto vertexId = [&](Vertex_handle const &vh) -> uint32_t
    {
        auto const it = id.find( &*vh );
        if ( it != id.end() ) return it->second;
        uint32_t const k = uint32_t( A.den.size() );
        id.emplace( &*vh, k );
        for (int d = 0; d < NO_DIM; ++d)
        {
            A.lag.push_back( double( vh->point()[d] ) );
            A.euler.push_back( vh->info().eulerianPosition(d) );
        }
        A.den.push_back( vh->info().density() );
        for (size_t j = 0; j < noVelComp; ++j) A.vel.push_back( vh->info().velocity(int(j)) );
        for (size_t j = 0; j < noScalarComp; ++j) A.scal.push_back( vh->info().scalar(int(j)) );
        A.pid.push_back( vh->info().particleID() );
        A.cmass.push_back( vh->info().volumeAccumulator() );
        return k;
    };
    for (PSFiniteCellIterator it = PS_PE_FINITE_BEGIN(dt); it != PS_PE_FINITE_END(dt); ++it)
    {
        Cell_handle cell = it;
        PSCellGeometry geo;
        if ( not psFilterCell( cell, opts, boxCoordinates, true, NULL, geo ) ) continue;
        if ( A.den.size() + NO_DIM + 1 > size_t( std::numeric_limits<uint32_t>::max() ) )
        {
            why = "more than 2^32 vertices in one partition";
            return false;
        }
        for (int v = 0; v <= NO_DIM; ++v) A.cells.push_back( vertexId( cell->vertex(v) ) );
    }
    size_t const nc = A.cells.size() / (NO_DIM + 1);
    if ( nc > size_t( std::numeric_limits<uint32_t>::max() ) ) { why = "more than 2^32 kept cells in one partition"; return false; }
    // the cell index (as buildServeIndex: buckets about a few tetrahedra wide), over the kept cells only
    int nb = int( std::pow( double(nc) / 8., 1. / double(NO_DIM) ) );
    nb = std::max( 1, std::min( nb, 256 ) );
    size_t nTot = 1;
    for (int d = 0; d < NO_DIM; ++d) { A.nb[d] = nb; nTot *= size_t(nb); }
    psFlat::FlatMesh m;
    A.istart.assign( nTot + 1, 0 );
    A.view( m );
    flatIndexFrame( m );
    std::vector<uint64_t> fill;
    for (int pass = 0; pass < 2; ++pass)
    {
        for (size_t c = 0; c < nc; ++c)
        {
            int lo[NO_DIM], hi[NO_DIM];
            if ( not serveRangeOf( m.nb, m.invW, psFlat::FlatCell{ &m, uint64_t(c) }, lo, hi ) ) continue;
            forEachBucketIn( lo, hi, m.nb, g_pe.ctx.periodic, [&](size_t b) {
                if ( pass == 0 ) ++A.istart[b+1];
                else             A.imemb[ fill[b]++ ] = uint32_t(c);
            } );
        }
        if ( pass == 0 )
        {
            for (size_t b = 0; b < nTot; ++b) A.istart[b+1] += A.istart[b];
            A.imemb.resize( A.istart[nTot] );
            fill.assign( A.istart.begin(), A.istart.end() - 1 );
            A.view( m );
        }
    }
    // the occupancy map, from the kept cells read through the flat view (the same filter, the same answer as computeOccupancy)
    A.occ.assign( OCC_WORDS, 0 );
    A.view( m );
    OccFrame const F = occFrameFromCtx();
    for (size_t c = 0; c < nc; ++c)
    {
        psFlat::FlatCell cell{ &m, uint64_t(c) };
        PSCellGeometry geo;
        if ( not psFilterCell( cell, opts, boxCoordinates, true, NULL, geo ) ) continue;
        markOccupancy( A.occ, geo.eulerPos, F );
    }
    std::string const path = flatPath( opts );
    std::string const descriptor = TessellationCache::makeDescriptor( opts );
    double const need = double( A.fileBytes( descriptor ) );
    double const free = TessellationCache::freeBytes( opts.tessellationCacheDir );
    if ( free > 0. and need > free )
    {
        char buf[160];
        std::snprintf( buf, sizeof buf, "it needs %.1f GB and the cache volume has %.1f GB free", need / 1.e9, free / 1.e9 );
        why = buf;
        return false;
    }
    return A.write( path, descriptor, why );
}

// Maps partition P's flat mesh when one was written for exactly its inputs; its occupancy map and vertex count come with it.
static bool mapFlatMesh(ServePart &P, std::string &why)
{
    std::unique_ptr<psFlat::FlatMesh> m( new psFlat::FlatMesh );
    if ( not psFlat::mapFlat( flatPath( P.opts ), TessellationCache::makeDescriptor( P.opts ), *m, why ) ) return false;
    if ( m->occWords != OCC_WORDS ) { why = "damaged"; return false; }
    flatIndexFrame( *m );
    P.occ.assign( m->occ, m->occ + m->occWords );
    bool any = false;
    for (uint64_t const w : P.occ) if ( w ) { any = true; break; }
    if ( not any ) P.occ.clear();               // owns nothing
    P.nVertices = m->dtVertices;
    P.flat = std::move( m );
    return true;
}

// The kept cells of a flat mesh registered in the buckets of the current request's points (serveCandidates on its index).
static void flatCandidates(psFlat::FlatMesh const &m, std::vector<uint32_t> &list)
{
    list.clear();
    size_t const nTot = m.nBuckets();
    std::vector<uint64_t> used( (nTot + 63) / 64, 0 );
    for (size_t i = 0; i < g_pe.ctx.nPoints; ++i)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
        {
            int k = int( std::floor( (g_pe.ctx.pos[i*NO_DIM+d] - g_pe.ctx.boxLo[d]) * m.invW[d] ) );
            if ( k < 0 ) k = 0;
            if ( k >= m.nb[d] ) k = m.nb[d] - 1;
            b = b * size_t(m.nb[d]) + size_t(k);
        }
        used[b >> 6] |= uint64_t(1) << (b & 63);
    }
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
                                  double const *ownLo, double const *ownHi)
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
#ifdef PHASE_SPACE
    // '--flat-mesh': a flat mesh written for exactly these inputs is mapped, and that is all
    if ( flat and mapFlatMesh( P, mapWhy ) )
    {
        P.cached = true;
        how = "flat mesh";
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
            computeOccupancy( *dt, P, occFrameFromCtx() );
            if ( caching and TessellationCache::headerMatches( P.opts ) )
            {
                writeOccupancy( P );
                P.cached = true;
#ifdef PHASE_SPACE
                if ( flat )
                {
                    // the flat mesh from this tessellation, then mapped (the partition is answered from it from now on)
                    std::string why;
                    if ( writeFlatMesh( *dt, P, why ) and mapFlatMesh( P, why ) )
                        how = std::strcmp( how, "built" ) == 0 ? "built, flat mesh written" : "loaded, flat mesh written";
                    else
                        flatWhy = "its flat mesh was not written (" + why + "): it reloads from the cache when needed";
                }
#endif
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
            budget = v * 1.e9;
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
    std::vector<uint64_t> want( OCC_WORDS, 0 );
    for (size_t i = 0; i < g_pe.ctx.nPoints; ++i)
    {
        size_t b = 0;
        for (int d = 0; d < NO_DIM; ++d)
            b = b * size_t(OCC_N) + size_t( occBucket( g_pe.ctx.pos[i*NO_DIM+d], d ) );
        want[b >> 6] |= uint64_t(1) << (b & 63);
    }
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
// loads in flight, so every exit path of a request does.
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
    ~CompositeLoads() { for (std::thread &t : loaders) if ( t.joinable() ) t.join(); }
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

// Composite request, phase 3: partition p (the k-th of the nNeed this request visits) loaded if need be and evaluated;
// an error message when its cached tessellation cannot be read back, else empty.
static std::string compositeEvaluatePartition(size_t const p, size_t const k, size_t const nNeed, bool const useIndex,
                                              int const bucketFloor, bool &walkBucketed, std::vector<Cell_handle> &candidates,
                                              CompositeLoads &L, double &loadSeconds, size_t &loaded)
{
    ServePart &P = g_serve.comp.parts[p];
#ifdef PHASE_SPACE
    if ( P.flat )
    {
        // '--flat-mesh': mapped since the server started; a small or thin request lists its cells from the mesh's index
        serveProgress( "[request %zu/%zu] partition %zu: flat mesh\n", k, nNeed, p );
        auto const tFlat = std::chrono::steady_clock::now();
        static thread_local std::vector<uint32_t> flatList;
        if ( useIndex )
        {
            flatCandidates( *P.flat, flatList );
            interpolatePoints_phaseSpaceFlat( *P.flat, P.opts, &flatList );
        }
        else
        {
            if ( not walkBucketed )
            {   // the request was bucketed for the index (1 bucket floor): a walk wants the walk's buckets
                bucketQueryPoints( bucketFloor );
                walkBucketed = true;
            }
            interpolatePoints_phaseSpaceFlat( *P.flat, P.opts, nullptr );
        }
        P.lastUse = ++g_serve.comp.clock;
        serveProgress( "[request %zu/%zu] partition %zu done in %.2f s (load 0.00 s, index 0.00 s)\n", k, nNeed, p,
                       std::chrono::duration<double>( std::chrono::steady_clock::now() - tFlat ).count() );
        (void)candidates; (void)L; (void)loadSeconds; (void)loaded;
        return std::string();
    }
#endif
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
    if ( useIndex and not partIndex and not walkBucketed )
    {   // the request was bucketed for the index (1 bucket floor): a walk wants the walk's buckets
        bucketQueryPoints( bucketFloor );
        walkBucketed = true;
    }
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
    std::snprintf( budgetText, sizeof budgetText, "%.1f GB", g_serve.comp.budgetBytes / 1.e9 );

    message << "\n" << MESSAGE::cBold() << PTS_MSG_BINARY << MESSAGE::cReset() << " composite server ready: "
            << nParts << " partitions, " << nVertTotal << " vertices in total; "
            << ( nFlat > 0 and nFlat == nCached
                 ? "every partition mapped from its flat mesh (" + std::to_string( long( flatBytes / 1.e6 + 0.5 ) ) + " MB)"
                 : nFlat > 0 ? std::to_string( nFlat ) + " mapped from their flat meshes, the others reloaded from the cache on demand"
                 : nCached == 0 ? std::string( "all held in memory" )
                 : g_serve.comp.byBytes ? "as many held in memory at once as fit in " + std::string( budgetText )
                                    + " (" + std::to_string( g_serve.comp.maxResident ) + " of the largest), the others reloaded from the cache on demand"
                 : std::to_string( g_serve.comp.maxResident ) + " held in memory at once (--serve-resident), the others reloaded from the cache on demand" )
            << "; close stdin to stop.\n" << MESSAGE::Flush;

    size_t const indexCells = size_t( 6.8 * double( std::max<uint64_t>( nVertMax, 1 ) ) );
    int const bucketFloor = int( std::pow( double(indexCells) / 16., 1. / double(NO_DIM) ) );
    std::vector<Cell_handle> candidates;
    serveHandshake( nVertTotal, uint32_t(nParts), uint32_t(g_serve.comp.maxResident) );

    serveLoop( userOptions, indexCells, bucketFloor, [&](bool const useIndex) -> std::string
    {
        std::vector<size_t> const need = compositeNeeded( nParts );
        size_t loaded = 0;
        double loadSeconds = 0.;
        auto const tReq = std::chrono::steady_clock::now();

        CompositeLoads loads;
        compositeStartLoads( need, nParts, loads );

        size_t k = 0;
        bool walkBucketed = not useIndex;
        for (size_t const p : need)
        {
            std::string const failure = compositeEvaluatePartition( p, ++k, need.size(), useIndex, bucketFloor, walkBucketed,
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

// --grid-window: can partition 'partOpts' deposit into the window of 'mainOpts'? 1 = its occupancy map has a bucket inside the
// window, 0 = none (skipped: no selection, load or build), -1 = no usable map (process it). The map is validated by the same full
// descriptor as the cached tessellation; the window's bucket range is widened by one bucket each side so rounding never drops one.
// The occupancy map beside partition 'partOpts''s cached tessellation, validated as psOccupancyTouchesWindow says: 1 = read
// into 'occ', 0 = the partition owns no tetrahedron (occ empty), -1 = no usable map.
static int psReadOccupancyMap(User_options const &partOpts, std::vector<uint64_t> &occ)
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
    return not opts.tessellationCacheDir.empty() and TessellationCache::headerMatches( opts );
}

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
