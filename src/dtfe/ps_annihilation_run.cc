// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: '--ps-annihilation', the
// mean of the density squared in every cell, streams and their pairs summed (CGAL_triangulation/pair_sums.h says how).
//
// The grid is made a few planes along x at a time, each written as soon as it is whole, so that no grid is in memory. For every
// layer whoever has the tetrahedra gives those that reach it: here the tessellated partitions (as '--ps-stack' makes them, kept
// from layer to layer while there is room), in ps_lattice_run.cc the lattice's elements.

#if NO_DIM==3

#include "../CGAL_triangulation/pair_sums.h"
#include "../output_staging.h"

namespace
{
struct PSAnnihilationSweep
{
    User_options &options;
    MESSAGE::Message message;
    pairSums::Grid grid;
    std::unique_ptr<pairSums::Layers> layers;
    int threads;
    double room;                             // bytes a layer's tetrahedra may take
    double perPlane = 0.;                    // ... and what they do, a plane (a guess before the first layer)
    double gatherSec = 0., sumSec = 0., writeSec = 0., mostBytes = 0.;
    std::chrono::steady_clock::time_point const begun = std::chrono::steady_clock::now();

    struct File { std::string name, path; std::FILE *f = nullptr; };
    File file[2];

    PSAnnihilationSweep(User_options &u, int const T) : options( u ), message( u.verboseLevel ), threads( T )
    {
        for (int d = 0; d < 3; ++d)
        {
            bool const window = u.psWindowOn and u.psWindowDims[d] > 0;
            grid.n[d] = long( u.gridSize[size_t(d)] );
            grid.first[d] = window ? long( u.psWindowLo[d] ) : 0;
            grid.dims[d] = window ? long( u.psWindowDims[d] ) : grid.n[d];
        }
        grid.periodic = true;
        layers.reset( new pairSums::Layers( grid, u.psAnnihilationError, u.psAnnihilationCap, threads ) );
    }
    ~PSAnnihilationSweep()
    {
        for (File &f : file) if ( f.f ) { std::fclose( f.f ); std::remove( f.path.c_str() ); }
    }
    bool whole() const { return grid.dims[0] == grid.n[0] and grid.dims[1] == grid.n[1] and grid.dims[2] == grid.n[2]; }
    static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    // the planes of the next layer: at most 8, as many as fit
    long thickness(long const left) const
    {
        long k = 8;
        while ( k > 1 and perPlane * ( double( k ) + 1. ) > room ) k /= 2;
        return std::min( k, left );
    }

    void write(File &f, float const *const data, size_t const n)
    {
        if ( std::fwrite( data, sizeof(float), n, f.f ) != n )
            throwError( "the output file '", f.path, "' could not be written: ", std::strerror( errno ), "." );
    }

    // gather( at, count ): every tetrahedron that reaches the window's planes at .. at + count - 1 into 'layers'
    template <class Gather> void run(Gather const &gather)
    {
        file[0].name = options.outputFilename + ".a_annihilation";
        file[1].name = options.outputFilename + ".a_annihilationSame";
        for (File &f : file)
        {
            f.path = outputStageUnfinished( f.name );
            f.f = std::fopen( f.path.c_str(), "wb" );
            if ( not f.f ) throwError( "the output file '", f.path, "' cannot be written: ", std::strerror( errno ), "." );
        }
        long const nx = grid.dims[0];
        size_t const plane = size_t( grid.dims[1] ) * size_t( grid.dims[2] );
        std::vector<float> total, same;
        auto told = std::chrono::steady_clock::now();
        runProgressPhase( "annihilation", 0, nx );
        for (long at = 0; at < nx; )
        {
            long const count = thickness( nx - at );
            double const t0 = now();
            layers->begin( at, count );
            gather( at, count );
            double const t1 = now(), bytes = 1.3 * double( layers->bytes() );   // (with the lists that 'finish' makes)
            mostBytes = std::max( mostBytes, bytes );
            perPlane = bytes / ( double( count ) + 1. );   // (a tetrahedron reaches a plane or so past the layer's ends)
            total.resize( size_t( count ) * plane );
            same.resize( total.size() );
            layers->finish( total.data(), same.data() );
            double const t2 = now();
            write( file[0], total.data(), total.size() );
            write( file[1], same.data(), same.size() );
            writeSec += now() - t2;
            gatherSec += t1 - t0;
            sumSec += t2 - t1;
            at += count;
            double const gone = std::chrono::duration<double>( std::chrono::steady_clock::now() - begun ).count(), left = gone * double( nx - at ) / double( at );
            runProgressPhase( "annihilation", at, nx, left );
            if ( std::chrono::steady_clock::now() - told > std::chrono::seconds( 60 ) )
            {
                told = std::chrono::steady_clock::now();
                char line[160];
                std::snprintf( line, sizeof line, "\t annihilation: plane %ld of %ld, %.0f min so far, about %.0f min left\n", at, nx, gone / 60., left / 60. );
                MESSAGE::Message( MESSAGE::brief( options.verboseLevel ) ) << line << MESSAGE::Flush;
            }
        }
        outputStageBegin( options.outputFilename );
        for (File &f : file)
        {
            bool const good = std::fclose( f.f ) == 0;
            f.f = nullptr;
            if ( not good ) throwError( "the output file '", f.path, "' could not be written: ", std::strerror( errno ), "." );
            std::string const to = outputStagePath( f.name );
            if ( lamina_rename( f.path.c_str(), to.c_str() ) != 0 )
                throwError( "'" + f.path + "' (whole) could not be renamed to '" + to + "': " + std::strerror( errno ) + "." );
        }
        options.outputsWritten = true;
        engineNote::deposit( "pairs of streams" );
        report();
    }

    void report()
    {
        pairSums::Report const R = layers->report();
        double const cells = double( grid.dims[0] ) * double( grid.dims[1] ) * double( grid.dims[2] ), mean = R.mass / cells;
        double const signal = ( R.same + R.pairs ) / cells, wall = std::chrono::duration<double>( std::chrono::steady_clock::now() - begun ).count();
        char b[900];
        std::snprintf( b, sizeof b, " the annihilation signal <rho^2> / rho_bar^2, mean over the %s: %.6g +- %.2g; mean density %.7g.\n",
                       whole() ? "box" : "window", signal, std::sqrt( R.variance ) / cells, mean );
        MESSAGE::Message( MESSAGE::brief( options.verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << b << MESSAGE::Flush;
        std::snprintf( b, sizeof b, "\t streams with themselves %.6g, with each other %.6g\n"
                       "\t streams overlap in %.1f%% of the cells: %.1f%% of these pair by pair, the others from %.0f points each (%zu wanted more "
                       "than there may be)%s\n",
                       R.same / cells, R.pairs / cells,
                       100. * double( R.cells ) / cells, 100. * double( R.exact ) / double( std::max<size_t>( 1, R.cells ) ),
                       double( R.points ) / double( std::max<size_t>( 1, R.cells - R.exact ) ), R.capped,
                       options.psAnnihilationCap > 0. ? "" : "; no limit to a stream's own density" );
        message << b;
        if ( options.psAnnihilationCap > 0. )
        {
            std::snprintf( b, sizeof b, "\t a stream meets itself with at most %.3g mean densities ('--ps-annihilation-cap'): without that limit the folds' "
                           "flattest tetrahedra would add %.3g\n", options.psAnnihilationCap, R.beyond / cells );
            message << b;
        }
        std::snprintf( b, sizeof b, "\t %.3g tetrahedra in %.3g pieces; %.1f s: %.1f s for the tetrahedra, %.1f s for the sums (cutting %.0f, pairs %.0f "
                       "thread-seconds), %.1f s writing; a layer took at most %.2f GB\n", double( R.tets ), double( R.pieces ), wall, gatherSec, sumSec,
                       R.cutSec, R.pairSec, writeSec, mostBytes / gb::kMemory );
        message << b << MESSAGE::Flush;
        if ( whole() and not ( std::fabs( mean - 1. ) < 1e-3 ) )
        {
            MESSAGE::Warning warning( options.verboseLevel );
            warning << "The tetrahedra's mass is " << mean << " of the box's: the signal is off by about twice that difference.\n" << MESSAGE::EndWarning;
        }
    }
};

// whether planes lo .. hi of a periodic axis of n reach the planes from .. from + count - 1
bool psPlanesReach(long const lo, long const hi, long const from, long const count, long const n)
{
    if ( hi - lo + 1 >= n or count >= n ) return true;
    long const c = ( ( lo - from ) % n + n ) % n;     // (the first one, from the layer's)
    return c < count or c + ( hi - lo ) >= n;
}

// Of a sweep of planes only what cuts the box into partitions, says which planes each reaches and tessellates them
struct PSAnnihilationPartitions : PSPlaneSweep
{
    using PSPlaneSweep::PSPlaneSweep;
    void add(int, meshDeposit::Mesh const &, meshDeposit::SweepBlock const &, long) override {}
    void give(int, long, long) override {}
};
} // namespace

// The run on the Delaunay tessellation
static void psAnnihilationRun(DTFE_State &state, User_options &userOptions, Box &lagBoxGlobal, bool const periodicCopies)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    psResolveWindow( state, userOptions );
    if ( state.particles.empty() and not userOptions.psParticleStore ) throwError( "'--ps-annihilation': there are no particles." );
    if ( state.particles.empty() ) throwError( "'--ps-annihilation' needs all particles in memory ('--particle-store off')." );
    state.options.region = state.options.boxCoordinates;
    state.options.paddedBox = state.options.region;
    state.options.paddedBox.addPadding( state.options.paddingLength );
    // (the partitions' options, as psFlatWanted takes them)
    state.options.psWindowOn = state.options.psFlatTets = false;
    state.options.aField = Field();
    state.options.aField.density = true;
    if ( not periodicCopies or not psFlatWanted( state.options ) )
        throwError( "'--ps-annihilation': these options leave its tessellations no way (LAMINA_FLAT_PARTITION, LAMINA_MESH_DEPOSIT and the "
                    "test hooks unset? '--ps-lagrangian-input' and the box periodic?)." );

    int const threads = dtfeOmpMax();
    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    bins.build( state.particles, plan, threads );
    if ( not bins.on ) throwError( "'--ps-annihilation': too many particles (", state.particles.size(), ")." );

    // the partitions as a sweep of planes has them (dtfe/ps_plane_sweep.cc), and the planes each reaches on every axis
    PSAnnihilationPartitions S( state, plan, bins, message );
    for (int k = 0; k < 2; ++k) S.wide[k] = S.n[S.across[k]];
    std::string bad = S.unfit();
    if ( bad.empty() ) bad = S.check().fault;
    if ( not bad.empty() ) throwError( "'--ps-annihilation': ", bad, "." );
    PSAnnihilationSweep sweep( userOptions, threads );
    pairSums::Grid const &G = sweep.grid;
    size_t const total = size_t( plan.total );
    struct Range { long lo[3], hi[3]; bool any = true; };
    std::vector<Range> range( total );
    for (int d = 2; d >= 0; --d)
    {
        if ( d > 0 and G.dims[d] == G.n[d] ) continue;
        S.axis = d;
        auto const planes = S.reach();
        for (size_t p = 0; p < total; ++p)
        {
            Range &r = range[p];
            if ( planes[p].first > planes[p].second ) { r.any = false; continue; }
            r.lo[d] = long( std::floor( planes[p].first ) ) - 1;
            r.hi[d] = long( std::floor( planes[p].second ) ) + 1;
            if ( d > 0 ) r.any = r.any and psPlanesReach( r.lo[d], r.hi[d], G.first[d], G.dims[d], G.n[d] );
        }
    }
    S.axis = 0;
    S.tall = std::max( 8L, std::min( 48L, G.n[0] / 4 ) );

    // THE MEMORY: the particles, their bins, the tessellations being built; of the rest two fifths for a layer's tetrahedra, the
    // others for the tessellations that a later layer needs again
    std::string why;
    S.weigh();
    double const N = double( state.particles.size() ), building = S.working();
    double const budget = autoTuneBudget( autoTunePhysicalRAM(), why ), particles = N * ( double( sizeof( Particle_data ) ) + 4. );
    double all = 0.;                                           // (what the tessellations take while they wait)
    for (PSPlaneSweep::Weight const &w : S.weight) all += 220. * w.points;
    double const each = all / double( total );
    double const rest = std::max( 0., budget - particles - building );
    double const wide = std::max( 1., S.cells().spacing );       // (a tetrahedron's width in cells, about)
    sweep.perPlane = 2. * 6.8 * N / double( G.n[0] ) * wide * 1.3 * 150. * double( G.dims[1] ) / double( G.n[1] ) * double( G.dims[2] ) / double( G.n[2] );
    sweep.room = std::max( 0.4 * rest, 2e8 );
    double const keep = std::max( rest - sweep.room, 0. );
    double const need = particles + building + std::min( sweep.room, 9. * sweep.perPlane ) + std::min( keep, all );
    runProgressSetPredicted( need );
    if ( userOptions.autoTuneReport )
    {
        std::printf( "AUTO-TUNE-REPORT partition=%d mc=%d predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f over_budget=%d\n", plan.total, threads,
                     need / gb::kMemory, budget / gb::kMemory, particles / gb::kMemory, particles / gb::kMemory, need > budget ? 1 : 0 );
        std::fflush( stdout );
        std::exit( 0 );
    }
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " the annihilation signal on " << G.dims[0] << " x " << G.dims[1] << " x " << G.dims[2]
            << " cells to " << 100. * userOptions.psAnnihilationError << "% a cell, up to 8 planes at a time: " << plan.total << " partitions, " << threads
            << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB.\n" << MESSAGE::Flush;

    std::vector< std::shared_ptr<PSPlaneSweep::Part> > part( total );
    std::vector<char> done( total, 0 );
    double live = 0., tessSec = 0.;
    size_t made = 0;
    // the first plane of the window at or after 'at' that a partition reaches (dims[0]: none)
    auto const next = [&](size_t const p, long const at) -> long
    {
        Range const &r = range[p];
        if ( not r.any ) return G.dims[0];
        long const from = G.first[0] + at;
        if ( r.hi[0] - r.lo[0] + 1 >= G.n[0] ) return at;
        long const c = ( ( r.lo[0] - from ) % G.n[0] + G.n[0] ) % G.n[0];
        return std::min( G.dims[0], c + ( r.hi[0] - r.lo[0] ) >= G.n[0] ? at : at + c );
    };
    if ( userOptions.psVertexMass )
        message << "\t '--ps-vertex-mass' gives neighbouring tetrahedra unequal densities, which count as clumps: without it the voids' signal "
                   "is lower and nearer the truth\n";
    sweep.run( [&](long const at, long const count)
    {
        // the partitions that this layer needs; to fill the threads, those that come next too
        double const t0 = PSPlaneSweep::now();
        std::vector<size_t> use, build;
        std::vector< std::pair<long, size_t> > later;
        for (size_t p = 0; p < total; ++p)
        {
            long const first = next( p, at );
            if ( first < at + count ) { use.push_back( p ); if ( not part[p] ) build.push_back( p ); }
            else if ( first < G.dims[0] and not part[p] ) later.push_back( { first, p } );
        }
        if ( build.size() % size_t( threads ) != 0 )
        {
            std::sort( later.begin(), later.end() );
            size_t const want = ( build.size() / size_t( threads ) + 1 ) * size_t( threads );
            for (size_t k = 0; k < later.size() and build.size() < want and live + each * double( build.size() + 1 ) < keep; ++k) build.push_back( later[k].second );
        }
        std::exception_ptr failed;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (long k = 0; k < long( build.size() ); ++k)
        {
            try { part[build[size_t( k )]] = S.tessellate( int( build[size_t( k )] ), 0 ); }
            catch (...)
            {
                #pragma omp critical (psAnnihilationFailed)
                if ( not failed ) failed = std::current_exception();
            }
        }
        if ( failed ) std::rethrow_exception( failed );
        for (size_t const p : build)
        {
            if ( not part[p] ) throwError( "'--ps-annihilation': a partition cannot be tessellated (", S.refused, ")." );
            live += part[p]->bytes;
            if ( not done[p] ) { S.volumeSum += part[p]->F->lagVolume; S.nMerged[p] = part[p]->F->nMerged; }
            done[p] = 1;
            ++made;
        }
        tessSec += PSPlaneSweep::now() - t0;
        std::vector< std::pair<uint32_t, uint32_t> > work;
        for (size_t const p : use)
            for (size_t b = 0; b < part[p]->blocks.size(); ++b)
            {
                meshDeposit::SweepBlock const &B = part[p]->blocks[b];
                bool reach = psPlanesReach( B.first[0], B.first[0] + B.cells[0] - 1, G.first[0] + at, count, G.n[0] );
                for (int d = 1; d < 3 and reach; ++d) reach = psPlanesReach( B.first[d], B.first[d] + B.cells[d] - 1, G.first[d], G.dims[d], G.n[d] );
                if ( reach ) work.push_back( { uint32_t( p ), uint32_t( b ) } );
            }
        #pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
        for (long k = 0; k < long( work.size() ); ++k)
        {
            meshDeposit::Mesh const &M = part[work[size_t( k )].first]->F->mesh;
            meshDeposit::SweepBlock const &B = part[work[size_t( k )].first]->blocks[work[size_t( k )].second];
            int thread = 0;
#ifdef OPEN_MP
            thread = omp_get_thread_num();
#endif
            for (size_t t = B.at; t < B.at + B.n; ++t)
            {
                double p[4][3], e[3][3];
                for (int v = 0; v < 4; ++v) for (size_t d = 0; d < 3; ++d) p[v][d] = M.x[3 * size_t( M.tet[4*t+size_t(v)] ) + d];
                for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = p[v+1][d] - p[0][d];
                double const V = std::fabs( e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) - e[0][1] * ( e[1][0] * e[2][2] - e[1][2] * e[2][0] )
                                            + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] ) ) / 6.;
                if ( V > 0. ) sweep.layers->add( thread, p, M.mass[t] / ( V * S.meanMass ), uint64_t( work[size_t( k )].first ) << 36 | uint64_t( t ) );
            }
        }
        // what no later layer needs goes, and what is needed last where it is more than there is room for
        std::vector< std::pair<long, size_t> > held;
        for (size_t p = 0; p < total; ++p)
            if ( part[p] ) held.push_back( { next( p, at + count ), p } );
        std::sort( held.begin(), held.end() );
        for (size_t k = held.size(); k-- > 0; )
            if ( held[k].first >= G.dims[0] or live > keep ) { live -= part[held[k].second]->bytes; part[held[k].second].reset(); }
    } );
    char line[200];
    std::snprintf( line, sizeof line, "\t %zu tessellations of %zu partitions, %.1f s\n", made, total, tessSec );
    message << line << S.mergedLine() << MESSAGE::Flush;
    // every partition's own tetrahedra fill the period once
    if ( std::all_of( done.begin(), done.end(), [](char const c) { return c != 0; } ) )
    {
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
}
#endif // NO_DIM==3
