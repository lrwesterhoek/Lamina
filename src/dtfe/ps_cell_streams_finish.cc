/* '--ps-cell-streams' on the Delaunay path, the end of the run (ps_cell_streams.h has the collection): the records of
   every thread and partition, joined into each output cell's streams, scaled to the cell's '.a_den', written as
   '<root>.a_stream_n' and '<root>.a_stream_rec'. */

#if NO_DIM==3
#include "../CGAL_triangulation/ps_cell_streams.h"

#include <chrono>
#include <numeric>

// before the deposit: the join (LAMINA_CELL_STREAMS_JOIN faces|cubes), the Lagrangian box, the cube size
// (LAMINA_CELL_STREAMS_LAG mean spacings, default 0.5), the output grid's slabs and the memory budget
// (LAMINA_CELL_STREAMS_GB, default a quarter of RAM)
static void psCellStreamsBegin(DTFE_State &state, User_options &userOptions)
{
    if ( userOptions.psCellStreams <= 0 || userOptions.psElements != "delaunay" ) return;
    psCellStreams::State &S = psCellStreams::state();
    double lo[3], L[3];
    for (int d = 0; d < 3; ++d)
    {
        lo[d] = double( userOptions.boxCoordinates[2*d] );
        L[d] = double( userOptions.boxCoordinates[2*d+1] ) - lo[d];
    }
    std::lock_guard<std::mutex> lk( S.mutex );
    S.collectors.clear();
    S.on = true;
    std::string const join = Env::text( "LAMINA_CELL_STREAMS_JOIN", "faces" );
    if ( join != "faces" && join != "vertices" && join != "cubes" )
        throwError( "LAMINA_CELL_STREAMS_JOIN is 'faces', 'vertices' or 'cubes', not '", join, "'." );
    S.faces = join != "cubes";
    S.vertices = join == "vertices";
    if ( S.faces ) psCellStreamsNumber( state );
    size_t const N = state.options.psParticlesDeferred ? state.options.psPresetN : state.particles.size();
    double const n = std::cbrt( double( std::max<size_t>( N, 1 ) ) );
    double const lag = std::max( Env::real( "LAMINA_CELL_STREAMS_LAG", 0.5 ), 1e-3 );
    S.nc = size_t( std::max( 1., std::floor( n / lag ) ) );
    for (int d = 0; d < 3; ++d)
    {
        S.lo[d] = lo[d]; S.L[d] = L[d];
        S.full[d] = userOptions.gridSize[d];
        bool const win = userOptions.psWindowOn && userOptions.psWindowDims[d] > 0;
        S.G[d] = win ? userOptions.psWindowDims[d] : S.full[d];
        S.wlo[d] = win ? userOptions.psWindowLo[d] : 0;
    }
    double gb = Env::real( "LAMINA_CELL_STREAMS_GB", 0. );
    if ( !( gb > 0. ) ) gb = 0.25 * autoTunePhysicalRAM() / gb::kMemory;
    S.budget = size_t( gb * gb::kMemory / double( sizeof(psCellStreams::Rec) ) );
    // a slab: as many x layers as hold the budget at ~16 records a cell (the reduction reads one slab at a time)
    size_t const plane = S.G[1] * S.G[2];
    S.layers = std::max<size_t>( 1, std::min( S.G[0], S.budget / std::max<size_t>( 1, plane * 16 ) ) );
    while ( S.layers > 1 && S.layers * plane > size_t( UINT32_MAX ) ) S.layers /= 2;
    S.nSlabs = ( S.G[0] + S.layers - 1 ) / S.layers;
    S.held = 0;
    S.spilled.clear();
    S.saved.clear();
    std::string dir = userOptions.scratchDir;
    std::string base = userOptions.outputFilename;
    if ( !dir.empty() )
    {
        size_t const slash = base.find_last_of( '/' );
        base = dir + "/" + ( slash == std::string::npos ? base : base.substr( slash + 1 ) );
    }
    S.spillRoot = base + ".streams-spill";
    psCellStreams::removeSpills( S );
}

static void psCellStreamsFinish(User_options &userOptions, Quantities *aQuantities)
{
    using psCellStreams::Rec;
    psCellStreams::State &S = psCellStreams::state();
    if ( !S.on ) return;
    S.on = false;
    MESSAGE::Message message( userOptions.verboseLevel );
    auto const t0 = std::chrono::steady_clock::now();
    size_t const *G = S.G;
    double cellVol = 1.;
    for (int d = 0; d < 3; ++d)
        cellVol *= ( double( userOptions.region[2*d+1] ) - double( userOptions.region[2*d] ) ) / double( S.full[d] );
    size_t const cells = G[0] * G[1] * G[2], plane = G[1] * G[2];
    if ( aQuantities->density.size() != cells )
        throwError( "'--ps-cell-streams': the density grid holds ", aQuantities->density.size(), " cells, not ", cells, "." );
    // the caches into the slabs
    unsigned long long pieces = 0;
    for (auto &c : S.collectors)
    {
        psCellStreams::flush( *c );
        pieces += c->pieces;
    }
    for (auto const &kv : S.saved) pieces += kv.second.pieces;
    bool const spilled = not S.spilled.empty();
    // once anything spilled, the held records follow, so that the reduction's groups have the whole budget
    if ( spilled ) for (auto &c : S.collectors) psCellStreams::spill( *c );
    if ( S.failed )
    {
        psCellStreams::removeSpills( S );
        std::cerr << "\n~~~ WARNING ~~~ " << S.failure << ": no per-stream files are written. The other grids are, and the "
                     "run ends with exit status 1.\n\n" << std::flush;
        return;
    }
    int const adjMax = int( Env::integer( "LAMINA_CELL_STREAMS_ADJ", 2 ) );
    int const cap = userOptions.psCellStreams;
    int const nThreads = std::max( 1, omp_get_max_threads() );
    std::vector<uint32_t> nStreams( cells, 0u );
    std::string const recName = userOptions.outputFilename + ".a_stream_rec", cntName = userOptions.outputFilename + ".a_stream_n";
    std::FILE *rf = std::fopen( recName.c_str(), "wb" );
    if ( !rf ) throwError( "Cannot write the per-stream records '", recName, "'." );
    size_t nRecords = 0, nCapped = 0, maxStreams = 0, total = 0, slabMax = 0, nGroups = 0;
    // one group of consecutive cells (records sorted by cell: start[c] .. start[c+1]), global cells g0 + c:
    // each cell's records joined into streams, capped, scaled to the density, appended to the records file
    auto reduceGroup = [&](std::vector<Rec> &all, std::vector<size_t> const &start, size_t const g0, size_t const gc)
    {
    std::vector<std::vector<float>> out( nThreads );
    std::vector<uint32_t> kept( gc, 0u );
    std::vector<std::pair<uint32_t,size_t>> span( gc );
    #pragma omp parallel
    {
        int const tid = omp_get_thread_num();
        psCellStreams::Joiner join;
        join.cap = size_t( cap );
        join.adjacent = adjMax;
        #pragma omp for schedule(dynamic, 1024)
        for (long c = 0; c < long(gc); ++c)
        {
            int const k = int( start[c+1] - start[c] );
            span[c] = { uint32_t(tid), out[tid].size() };
            if ( k == 0 ) continue;
            size_t const g = g0 + size_t( c ), ns = join.cell( all.data() + start[c], k, double( aQuantities->density[g] ), cellVol, out[tid] );
            nStreams[g] = uint32_t( ns );
            kept[c] = uint32_t( std::min( ns, size_t( cap ) ) );
        }
        #pragma omp critical
        { nCapped += join.capped; maxStreams = std::max( maxStreams, join.most ); }
    }
    std::vector<Rec>().swap( all );
    for (size_t c = 0; c < gc; ++c)
    {
        if ( kept[c] == 0 ) continue;
        float const *src = out[ span[c].first ].data() + span[c].second;
        if ( std::fwrite( src, sizeof(float), 5 * size_t( kept[c] ), rf ) != 5 * size_t( kept[c] ) )
            throwError( "Cannot write the per-stream records '", recName, "'." );
        nRecords += kept[c];
    }
    };
    for (size_t k = 0; k < S.nSlabs; ++k)
    {
        size_t const x0 = k * S.layers, x1 = std::min( G[0], x0 + S.layers ), sc = ( x1 - x0 ) * plane;
        // the slab's records, spilled and held, read twice: once to count them per cell, then group by group
        // (consecutive cells holding at most the memory budget) into their cells' places -- a slab that holds more
        // records than its estimate (dense halo cores) is never loaded whole
        struct Filed { std::string path; long long at; size_t n; };        // (n of the slab's records from byte 'at' of a file)
        std::vector<Filed> files;
        for (auto const &kv : S.spilled)
            if ( kv.second[k] > 0 ) files.push_back( { psCellStreams::slabFile( S, kv.first, k ), 0, kv.second[k] } );
        for (auto const &kv : S.saved)
        {
            std::vector<size_t> const &n = kv.second.count;
            size_t const before = std::accumulate( n.begin(), n.begin() + long(k), size_t(0) );
            if ( n[k] > 0 ) files.push_back( { kv.second.path, kv.second.start + (long long)( before * sizeof(Rec) ), n[k] } );
        }
        size_t nSlabRecs = 0;
        for (Filed const &e : files) nSlabRecs += e.n;
        for (auto const &c : S.collectors) nSlabRecs += c->slab[k].size();
        auto forEach = [&](auto &&fn)
        {
            std::vector<Rec> buf( files.empty() ? 0 : size_t(1) << 21 );
            for (Filed const &e : files)
            {
                std::ifstream f( e.path, std::ios::binary );
                f.seekg( e.at );
                for (size_t left = e.n; left > 0; )
                {
                    size_t const n = std::min( left, buf.size() );
                    if ( !f.read( reinterpret_cast<char *>( buf.data() ), std::streamsize( n * sizeof(Rec) ) ) )
                        throwError( "'--ps-cell-streams': cannot read the stream records '", e.path, "'." );
                    for (size_t i = 0; i < n; ++i) fn( buf[i] );
                    left -= n;
                }
            }
            for (auto &c : S.collectors) for (Rec const &e : c->slab[k]) fn( e );
        };
        std::vector<size_t> perCell( sc, 0 );
        forEach( [&](Rec const &e) { ++perCell[ e.cell ]; } );
        total += nSlabRecs;
        size_t const groupMax = std::max<size_t>( S.budget, 1 );
        for (size_t cb = 0; cb < sc; )
        {
            size_t ce = cb, held = 0;
            while ( ce < sc && ( ce == cb || held + perCell[ce] <= groupMax ) ) held += perCell[ce++];
            slabMax = std::max( slabMax, held );
            ++nGroups;
            size_t const gc = ce - cb;
            std::vector<size_t> start( gc + 1, 0 );
            for (size_t c = 0; c < gc; ++c) start[c+1] = start[c] + perCell[cb + c];
            std::vector<Rec> all( held );
            {
                std::vector<size_t> at( start.begin(), start.end() - 1 );
                forEach( [&](Rec const &e) { if ( e.cell >= cb && e.cell < ce ) all[ at[e.cell - cb]++ ] = e; } );
            }
            reduceGroup( all, start, x0 * plane + cb, gc );
            cb = ce;
        }
        for (auto const &kv : S.spilled) std::remove( psCellStreams::slabFile( S, kv.first, k ).c_str() );
        for (auto &c : S.collectors) std::vector<Rec>().swap( c->slab[k] );
    }
    S.collectors.clear();
    std::fclose( rf );
    std::FILE *cf = std::fopen( cntName.c_str(), "wb" );
    if ( !cf || std::fwrite( nStreams.data(), sizeof(uint32_t), cells, cf ) != cells )
        throwError( "Cannot write the per-stream counts '", cntName, "'." );
    std::fclose( cf );
    double const secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::string const joinText = S.faces ? ( S.vertices ? "joined by shared vertices" : "joined by shared faces" )
                                         : "joined by neighbouring cubes of " + std::to_string( S.nc ) + "^3";
    message << "PS-DTFE per-stream records: " << pieces << " pieces as " << total << " (cell, "
            << ( S.faces ? "tetrahedron" : "Lagrangian cube" ) << ") records (" << total * sizeof(Rec) / gb::kMemory << " GB; "
            << joinText << "; " << S.nSlabs << " x slab(s) of "
            << S.layers << " layers, reduced in " << nGroups << " group(s), the largest " << slabMax * sizeof(Rec) / gb::kMemory << " GB"
            << ( spilled ? ", spilled to '" + S.spillRoot + ".*'" : "" ) << "), " << nRecords
            << " streams kept (" << double( nRecords ) / double( cells ) << " a cell, at most " << maxStreams << ", "
            << nCapped << " cells over the cap of " << cap << "), " << secs << " s -> '" << cntName << "' and '"
            << recName << "'\n" << MESSAGE::Flush;
    psCellStreamMaps( userOptions );
}
#endif
