// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: a grid of the Delaunay
// tetrahedra in one sweep of the box along x (ps_plane_sweep.cc), its planes into the output files as they are done.
//   '--point-values': the fields at the cell centres (point_raster.h), in the plain fields' files
//   the exact averages of the density and the velocity, where the grid has many more cells than there are particles (psGridSweepTakes):
//   the partitioned run (ps_partitioned_run.cc) keeps whole grids in memory, one more for every partition at work

#if NO_DIM==3

#include "../CGAL_triangulation/point_raster.h"
#include "ps_plane_output.h"

namespace
{
struct PSGridSweep : PSPlaneSweep
{
    bool const points;
    bool velocity = false, gradient = false, caustics = false;
    size_t cells = 0;                                         // of a plane
    psPlanes::PlaneOutput *out = nullptr;

    // the ring of the point values
    std::unique_ptr< psPlanes::ZeroPages<double> > sum, vel, grad;
    std::unique_ptr< psPlanes::ZeroPages<uint32_t> > fold;
    pointRaster::Planes planes;
    pointRaster::Locks locks;
    std::vector<pointRaster::Raster> raster;
    double toGrid[3];                                         // the mesh's coordinates (cells of dx rounded to a Real) in cells
    // ... of the exact averages
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > mass, volume, flow;
    double fastest = 0.;                                      // the largest velocity component, the unit of 'flow'
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > bits;
    double const scale = std::ldexp( 1., 36 );                // words per mean cell mass, and per cell volume (ps_stack_run.cc)
    std::unique_ptr<meshDeposit::StackDeposit> deposit;
    std::vector< std::vector<double> > plane, planeFlow;      // a thread's plane of them, as numbers
    std::vector< std::vector<uint32_t> > planeBits;
    long donePlanes = 0;
    std::function<void(long, long)> progress;                 // (planes written, of all)

    PSGridSweep(DTFE_State &s, bool const pointValues, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : PSPlaneSweep( s, p, g, msg ), points( pointValues )
    {
        User_options &u = state.options;
        stars = points;
        for (int k = 0; k < 2; ++k)
        {
            across[k] = 1 + k;
            from[k] = u.psWindowOn ? long( u.psWindowLo[1+k] ) : 0;
            wide[k] = u.psWindowOn ? long( u.psWindowDims[1+k] ) : n[1+k];
        }
        cells = size_t( wide[0] ) * size_t( wide[1] );
        for (int d = 0; d < 3; ++d)
        {
            double const len = double( u.region[2*d+1] ) - double( u.region[2*d] );
            toGrid[d] = double( Real( ( u.region[2*d+1] - u.region[2*d] ) / u.gridSize[size_t(d)] ) ) * double( n[d] ) / len;
            planes.perCell[d] = double( n[d] ) / len;
        }
    }

    // bytes of a plane of the ring
    double planeBytes() const { return double( cells ) * ( points ? 16. + 24. * velocity + 72. * gradient + 4. * caustics : 18. + 24. * velocity ); }

    void room()
    {
        size_t const N = size_t( held ) * cells;
        if ( points )
        {
            sum.reset( new psPlanes::ZeroPages<double>( 2 * N ) );
            vel.reset( new psPlanes::ZeroPages<double>( velocity ? 3 * N : 0 ) );
            grad.reset( new psPlanes::ZeroPages<double>( gradient ? 9 * N : 0 ) );
            fold.reset( new psPlanes::ZeroPages<uint32_t>( caustics ? N : 0 ) );
            return;
        }
        mass.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        volume.reset( new psPlanes::ZeroPages<int64_t>( N ) );
        flow.reset( new psPlanes::ZeroPages<int64_t>( velocity ? 3 * N : 0 ) );
        bits.reset( new psPlanes::ZeroPages<uint16_t>( N ) );
        plane.resize( size_t( threads ) );
        planeFlow.resize( size_t( threads ) );
        planeBits.resize( size_t( threads ) );
    }

    void begin() override
    {
        if ( points )
        {
            for (int d = 0; d < 3; ++d) { planes.n[d] = n[d]; planes.first[d] = d ? from[d-1] : 0; planes.cells[d] = d ? wide[d-1] : held; }
            planes.stride[0] = cells; planes.stride[1] = size_t( wide[1] ); planes.stride[2] = 1;
            planes.ring = 0; planes.held = held; planes.lo = a; planes.hi = b;
            planes.sum = sum->data(); planes.velocity = vel->data(); planes.gradient = grad->data(); planes.bits = fold->data();
            raster.clear();
            for (int t = 0; t < threads; ++t) raster.emplace_back( planes, locks );
            return;
        }
        meshDeposit::Target target;
        target.mass.w = mass->data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume->data(); target.volume.scale = scale;
        target.velocity.w = flow->data(); target.velocity.scale = scale / fastest;
        target.bits = bits->data();
        deposit.reset( new meshDeposit::StackDeposit( this->PSPlaneSweep::cells(), target, axis, held, a, b, threads ) );
    }

    void take(PSFlatPartition &F) override
    {
        if ( not ( velocity or gradient ) ) std::vector<float>().swap( F.mesh.v );
        if ( not points ) return;
        // the density at the vertices in units of the mean, as the point search has it: from the volumes around each, times the
        // mass there with '--ps-vertex-mass'
        double const mean = double( state.options.averageDensity );
        bool const weigh = state.options.psVertexMass;
        F.mesh.rho.resize( F.density.size() );
        for (size_t i = 0; i < F.density.size(); ++i) F.mesh.rho[i] = double( F.density[i] ) * ( weigh ? F.massRatio[i] : 1. ) / mean;
        std::vector<double>().swap( F.mesh.mass );
    }

    void add(int const thread, meshDeposit::Mesh const &M, meshDeposit::SweepBlock const &B, long const shift) override
    {
        if ( points ) raster[size_t( thread )].mesh( M, B.at, B.n, toGrid, shift );
        else deposit->block( thread, M, B, shift );
    }

    void give(int const thread, long const first, long const count) override
    {
        for (long p = first; p < first + count; ++p)
        {
            size_t const c = size_t( p % held ) * cells;
            psPlanes::PlaneSums S;
            if ( points )
            {
                S.sum = sum->data(); S.mv = vel->data(); S.grad = grad->data(); S.caus = fold->data();
                out->plane( size_t( p - a ), S, c, thread );
                std::memset( static_cast<void*>( S.sum + 2 * c ), 0, 2 * cells * sizeof( double ) );
                if ( velocity ) std::memset( static_cast<void*>( S.mv + 3 * c ), 0, 3 * cells * sizeof( double ) );
                if ( gradient ) std::memset( static_cast<void*>( S.grad + 9 * c ), 0, 9 * cells * sizeof( double ) );
                if ( caustics ) std::memset( static_cast<void*>( S.caus + c ), 0, cells * sizeof( uint32_t ) );
                continue;
            }
            std::vector<double> &mine = plane[size_t( thread )], &speed = planeFlow[size_t( thread )];
            std::vector<uint32_t> &seen = planeBits[size_t( thread )];
            mine.resize( 2 * cells );
            seen.resize( cells );
            int64_t *const M = mass->data() + c, *const V = volume->data() + c;
            uint16_t *const B = bits->data() + c;
            double const inv = 1. / scale;
            for (size_t i = 0; i < cells; ++i)
            {   // (what the lines through a cell leave there that no tetrahedron reaches is rounding: psMeshSilence)
                double const rho = double( M[i] ) * inv, vol = double( V[i] ) * inv;
                mine[2*i] = rho >= 1e-12 ? rho : 0.;
                mine[2*i+1] = vol >= 1e-9 ? vol : 0.;
                seen[i] = B[i];
            }
            if ( velocity )
            {
                int64_t *const W = flow->data() + 3 * c;
                speed.resize( 3 * cells );
                for (size_t i = 0; i < 3 * cells; ++i) speed[i] = double( W[i] ) * inv * fastest;
                std::memset( W, 0, 3 * cells * sizeof( int64_t ) );
                S.mv = speed.data();
            }
            std::memset( M, 0, cells * sizeof( int64_t ) );
            std::memset( V, 0, cells * sizeof( int64_t ) );
            std::memset( B, 0, cells * sizeof( uint16_t ) );
            S.sum = mine.data(); S.caus = seen.data();
            out->plane( size_t( p - a ), S, 0, thread );
        }
        if ( out->failed() ) out->check();
    }

    void given(long, long const planes) override
    {
        donePlanes += planes;
        if ( progress ) progress( donePlanes, b - a );
    }
};
} // namespace

// Whether a run of '--point-values' can be made: everything that its options do not refuse already (user_options.cc)
static bool psPointValuesFit(User_options const &u, std::string &why)
{
    if ( not std::is_same<Real, float>::value ) why = "the double-precision build has no such sweep";
    else if ( u.psLagAlphaRadius > 0. ) why = "the particles fill no periodic box";
    else return true;
    return false;
}

/* Whether a run of exact averages goes this way by itself: of the fields that the sweep has, on a grid of 8 cells and more to a particle
   (from there on it takes no longer than the partitions, and their grids are most of their memory), into files plane by plane; and nothing asked for that the
   partitions alone have. LAMINA_PS_SWEEP=1: on any grid, with the grids in memory too; 0: never */
static bool psGridSweepTakes(User_options &u, size_t const nParticles)
{
    int const asked = Env::tristate( "LAMINA_PS_SWEEP" );
    if ( asked == 0 or not u.DTFE or u.psElements != "delaunay" or u.psAnnihilation or not u.psStackFile.empty() or not u.psSamplePointsFile.empty() ) return false;
    if ( u.psCellStreams > 0 or u.redshiftConeOn or u.poisson != 0 ) return false;
    Field others = u.aField;
    others.density = others.velocity = false;
    if ( others.selected() or not psFlatWanted( u ) or not u.tessellationCacheDir.empty() ) return false;
    if ( u.partitionGiven or u.partitionOn or u.partNo >= 0 or u.maxConcurrent != 0 or u.psResume or u.psParticleStore or u.psParticlesDeferred ) return false;
    if ( asked == 1 ) return true;
    double cells = 1.;
    for (int d = 0; d < 3; ++d) cells *= double( u.gridSize[size_t(d)] );
    return cells >= 8. * double( nParticles ) and outputPlanesWanted( u ) and u.scratchDir.empty();
}

// The run; false with 'why' when the sweep cannot make it (the particles are as they were)
static bool psGridSweepRun(DTFE_State &state, User_options &userOptions, Quantities &grids, Box &lagBoxGlobal, bool const periodicCopies, std::string &why)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    double const t0 = PSPlaneSweep::now();
    bool const points = userOptions.psPointValues;
    if ( not periodicCopies ) { why = "the box is not periodic in its initial positions"; return false; }
    if ( points and not psPointValuesFit( state.options, why ) ) return false;
    bool const planned = state.options.tunePlanOnly;           // (from the header alone: '--auto-tune-plan')
    if ( state.particles.empty() and not planned ) { why = "the particles are not in memory"; return false; }

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    if ( not planned ) bins.build( state.particles, plan, dtfeOmpMax() );
    if ( not ( planned ? state.options.psPresetN < size_t( 0xffffffffu ) : bins.on ) ) { why = "too many particles"; return false; }

    PSGridSweep S( state, points, plan, bins, message );
    if ( not ( S.meanMass > 0. ) or not ( S.spacing > 0. ) ) { why = "no mean density"; return false; }
    Field const &field = points ? userOptions.uField : userOptions.aField;
    Field f = field;
    S.gradient = f.velocity_gradient or f.selectedVelocityDerivatives();
    S.velocity = f.velocity or S.gradient;
    S.caustics = userOptions.psCaustics;
    long const nx = userOptions.psWindowOn ? long( userOptions.psWindowDims[0] ) : S.n[0], x0 = userOptions.psWindowOn ? long( userOptions.psWindowLo[0] ) : 0;

    // THE MEMORY (ps_plane_sweep.cc). A tetrahedron of the voids reaches over some 12 spacings
    std::string budgetIs;
    double const budget = autoTuneBudget( autoTunePhysicalRAM(), budgetIs );
    auto const reach = S.reach();
    S.a = x0; S.b = x0 + nx;
    S.listTasks( reach );
    int const asked = Env::integer( "LAMINA_STACK_PLANES", 0 );
    long const G = PSGridSweep::G, whole = ( nx + G - 1 ) / G * G;
    double const cellsPerSpacing = double( S.n[0] ) / std::cbrt( S.particles );
    long const most = asked >= 16 ? asked : std::max( 96L, long( 24. * cellsPerSpacing ) );
    double const planeBytes = S.planeBytes();
    // beside those: the grids that do not go into their files plane by plane, else a plane of them for each thread; and one of the sums as numbers
    bool const toFiles = outputPlanesWanted( userOptions );
    psPlanes::PlaneOutput::Kind const kind = points ? psPlanes::PlaneOutput::CENTRES : psPlanes::PlaneOutput::DELAUNAY;
    double const a_cell = psPlanes::PlaneOutput::bytes( userOptions, field, kind, toFiles );
    S.beside = double( S.cells ) * ( a_cell * double( toFiles ? long( S.threads ) : nx ) + ( points ? 0. : 20. + 24. * S.velocity ) * double( S.threads ) );
    double need = S.planMemory( budget, planeBytes, std::min( ( most + G - 1 ) / G * G, std::max( whole, 32L ) ), asked >= 16 ? asked : 32 );
    if ( not toFiles ) need = std::max( need, double( S.cells ) * double( nx ) * ( a_cell + psPlanes::PlaneOutput::derivedBytes( field ) ) );
    S.tall = std::max( S.held / 2, S.held - 24 );
    if ( need > budget and not points and Env::tristate( "LAMINA_PS_SWEEP" ) != 1 )
    {
        std::ostringstream text;
        text << "it would take " << std::round( 10. * need / gb::kMemory ) / 10. << " GB, more than the memory budget (" << budgetIs << ")";
        why = text.str();
        return false;
    }
    if ( userOptions.autoTuneReport )                          // (as AutoTuneReport::line; one sweep, not partitions one by one)
    {
        double const list = S.particles * sizeof( Particle_data );
        std::printf( "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f planes_gb=%.3f over_budget=%d\n",
                     need / gb::kMemory, budget / gb::kMemory, list / gb::kMemory, list / gb::kMemory, planeBytes * double( S.held ) / gb::kMemory, need > budget ? 1 : 0 );
        std::fflush( stdout );
        std::exit( 0 );
    }
    runProgressSetPredicted( need );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << ( points ? " the fields at the cell centres" : " the exact averages" ) << " in one sweep of the box: "
            << S.held << " of " << nx << " x planes in memory at a time (" << planeBytes * double( S.held ) / gb::kMemory << " GB), " << plan.total << " partitions, "
            << S.threads << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB.\n" << MESSAGE::Flush;
    shortSplitLines( userOptions, userOptions.psWindowOn ? "the window in one sweep" : "the whole box in one sweep", need, budget );
    engineNote::deposit( points ? "cell centres" : "shared faces" );

    if ( S.velocity and not points )
    {
        std::mutex one;
        bool finite = true;
        parallelRanges( state.particles.size(), S.threads, [&](size_t const i0, size_t const i1)
        {
            double v = 0.;
            bool all = true;
            for (size_t i = i0; i < i1; ++i)
                for (int d = 0; d < 3; ++d)
                {
                    double const w = std::fabs( double( state.particles[i].velocity( d ) ) );
                    all = all and std::isfinite( w );
                    v = std::max( v, w );
                }
            std::lock_guard<std::mutex> const turn( one );
            S.fastest = std::max( S.fastest, v );
            finite = finite and all;
        } );
        if ( not finite ) { why = "a particle's velocity is no finite number"; return false; }
    }
    if ( not ( S.fastest > 0. ) ) S.fastest = 1.;
    S.room();
    psPlanes::PlaneOutput out( userOptions, field, kind, grids, toFiles, size_t( nx ), S.cells, S.threads );
    S.out = &out;
    double const setup = PSPlaneSweep::now() - t0, begun = PSPlaneSweep::now();
    double said = begun;
    runProgressPhase( "partitions", 0, plan.total );
    S.progress = [&](long const planes, long const of)         // (the partitions go by with the planes)
    {
        double const t = PSPlaneSweep::now(), f = double( planes ) / double( of );
        if ( planes < of and t - said < 5. ) return;
        said = t;
        int const done = int( f * plan.total );
        double const elapsed = t - begun, eta = elapsed * ( 1. - f ) / f;
        runProgressPhase( "partitions", done, plan.total, eta );
        partitionProgress( userOptions.verboseLevel, done, plan.total, int( 100. * f + 0.5 ), elapsed, eta );
    };
    S.sweep( x0, x0 + nx, reach );
    if ( not S.refused.empty() ) { why = S.refused; return false; }
    if ( S.deposit and S.deposit->full() ) { why = "a cell's sum has outgrown its 64 bits (a density beyond 6e7 times the mean)"; return false; }
    out.check();
    // the partitions' own tetrahedra fill the period once (their Lagrangian volumes), where the sweep took them all
    if ( nx == S.n[0] )
    {
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
    char line[400];
    std::snprintf( line, sizeof line, " the sweep took %.1f s (setup %.1f s): tessellations %.1f, deposits %.1f, writing %.1f, waiting %.1f thread-seconds; "
                   "%.4g tetrahedra in %zu blocks; tessellations in memory at most %.2f GB. Mean density %.6f of the box's.\n",
                   PSPlaneSweep::now() - t0, setup, S.tessSec, S.depositSec, S.writeSec, S.waitSec, double( S.nTets ), S.nPieces, S.peakBytes / gb::kMemory, out.mean() );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << MESSAGE::Flush;
    if ( not points )
    {
        auto const seen = out.streamsSeen();
        psStreamLine( userOptions.verboseLevel, "the box in one sweep", seen.most, seen.multi, seen.covered, size_t( nx ) * S.cells );
    }
    std::vector<Particle_data>().swap( state.particles );
    userOptions.outputsWritten = out.finish();
    return true;
}
#endif
