// Part of src/DTFE.cpp: included once, in order, by that file and compiled only as part of its object, never alone.
// Standard DTFE's periodic box, or '--region' of it, in one sweep (CGAL_triangulation/std_sweep.h; User_options::sweepRefuses says which runs do
// not take it): its memory plan, and its rows into the run's grids. Everything else, and a sweep that says no, goes the partitioned way (std_partitioned_run.cc).

#if NO_DIM==3 && !defined(PHASE_SPACE)
#include "../CGAL_triangulation/std_sweep.h"
#include "../output_planes.h"
#include "../std_particle_store.h"
#include <stdexcept>

// What a sweep of n particles holds: the particles, the grids, the planes in the making, and each thread's task
struct StdSweepPlan
{
    double particles = 0., grids = 0., planes = 0., tasks = 0., budget = 0.;
    double copies = 0.;                   // the coarse and the fast-read copies in the making (output_planes.h)
    double plane = 0.;                    // bytes of one plane in the making
    double speed = 0.;                    // (stdSweep::Share)
    int threads = 1;
    std::string why;
    double peak() const { return particles + planes + tasks + grids + copies; }
    std::string line() const   // (as AutoTuneReport::line)
    {
        char b[320];
        std::snprintf( b, sizeof b, "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f planes_gb=%.3f "
                       "tasks_gb=%.3f over_budget=%d", peak()/gb::kMemory, budget/gb::kMemory, ( particles + grids + copies )/gb::kMemory, particles/gb::kMemory, planes/gb::kMemory, tasks/gb::kMemory,
                       peak() > budget ? 1 : 0 );
        return b;
    }
};
// The grids that the run writes, whole
static double stdGridBytes(User_options const &u)
{
    double values = 0.;
    for (Field const &f : { u.aField, u.uField })
        values += double( f.density ) + 3. * double( f.velocity ) + 9. * double( f.velocity_gradient ) + double( f.velocity_divergence )
                  + 5. * double( f.velocity_shear ) + 3. * double( f.velocity_vorticity ) + double( noScalarComp ) * ( double( f.scalar ) + 3. * double( f.scalar_gradient ) )
                  + 3. * ( double( f.density_gradient ) + double( f.momentum ) );
    return values * sizeof( Real ) * double( u.gridSize[0] ) * double( u.gridSize[1] ) * double( u.gridSize[2] );
}
// Without a velocity up to three scalars go in its place, and need no pass of their own
static bool stdScalarsAsVelocity(User_options &u) { return noScalarComp <= 3 and not u.aField.selectedVelocity() and not u.uField.selectedVelocity(); }
// What the sweep makes for the run's averages, or for its values at the centres
static stdSweep::Fields stdSweepFields(User_options &u, bool const average)
{
    Field &f = average ? u.aField : u.uField;
    bool const instead = stdScalarsAsVelocity( u );
    stdSweep::Fields s;
    s.density = f.density;
    s.gradient = f.velocity_gradient or f.selectedVelocityDerivatives() or ( instead and f.scalar_gradient );
    s.velocity = f.velocity or s.gradient or ( instead and f.scalar );
    s.densityGradient = f.density_gradient;
    s.momentum = f.momentum;
    s.scalar = f.scalar and not instead;
    s.scalarGradient = f.scalar_gradient and not instead;
    return s;
}
// The box in the cells by which the sweep finds its n particles
static stdSweep::Cells stdSweepCells(User_options const &u, size_t const n)
{
    double from[3], side[3];
    for (int d = 0; d < 3; ++d)
    {
        from[d] = double( u.boxCoordinates.coords[2*d] );
        side[d] = double( u.boxCoordinates.coords[2*d+1] ) - from[d];
    }
    return stdSweep::Cells( from, side, double( n ) );
}
// (std_particle_store.h)
void stdSweepBox(User_options const &u, stdSweep::Input &in)
{
    for (int d = 0; d < 3; ++d)
    {
        Real const corner = u.boxCoordinates.coords[2*d], side = u.boxCoordinates.coords[2*d+1] - corner;
        in.lo[d] = double( corner );
        in.length[d] = double( u.boxCoordinates.coords[2*d+1] ) - in.lo[d];
        in.grid[d] = long( u.gridSize[size_t(d)] );
        if ( not u.regionOn ) continue;
        Real const from = u.region.coords[2*d], to = u.region.coords[2*d+1];            // (box lengths, or Mpc as User_options::updateEntries has them)
        in.window = true;
        in.from[d] = double( u.regionMpcOn ? from : Real( corner + from * side ) ) - in.lo[d];
        in.side[d] = double( u.regionMpcOn ? to : Real( corner + to * side ) ) - double( u.regionMpcOn ? from : Real( corner + from * side ) );
    }
}
// How the sweep has its particles: a list of them all (record 0), or 'kept' of them in records of so many bytes, on disk or in memory
struct StdKept { size_t record = 0, kept = 0; bool inMemory = false; };
static StdSweepPlan stdSweepPlan(User_options &u, size_t const n, StdKept const &have)
{
    StdSweepPlan P;
    int const most = dtfeParallelThreads( u );
    P.budget = autoTuneBudget( autoTunePhysicalRAM(), P.why );
    double const plane = double( u.gridSize[1] ) * double( u.gridSize[2] );
    StdParticleStore const *const store = have.record > 0 ? u.stdParticleStore.get() : nullptr;
    P.particles = have.record > 0 ? stdSweep::sourceMemory( double( have.kept ), double( have.record ), stdSweepCells( u, n ), store and not store->start.empty() ? store : nullptr )
                                    + ( have.inMemory ? double( have.kept ) * double( have.record ) : 0. )
                                  : double( n ) * ( sizeof( Particle_data ) + 5. );   // (and their bins)
    P.grids = u.scratchThresholdBytes() > 0. or outputPlanesWanted( u ) ? 0. : stdGridBytes( u );   // (0: in files)
    stdSweep::Input box;                  // ... and the particles' mean spacing in cells along x
    stdSweepBox( u, box );
    double const spacing = double( u.gridSize[0] ) / ( box.window ? box.side[0] : box.length[0] )
                           * std::cbrt( box.length[0] * box.length[1] * box.length[2] / double( std::max<size_t>( n, 1 ) ) );
    P.plane = plane * 8. * double( stdSweep::wordsOf( stdSweepFields( u, true ), noScalarComp ) + stdSweep::doublesOf( stdSweepFields( u, false ), noScalarComp ) );
    stdSweep::Share const s = stdSweep::share( P.budget - P.particles - P.grids, double( u.gridSize[0] ), spacing, P.plane, most );
    P.threads = s.threads; P.tasks = s.tasks; P.planes = s.planes; P.speed = s.speed;
    if ( not s.fits and Env::integer( "LAMINA_STD_SWEEP", -1 ) == 1 )
    {
        P.threads = most; P.tasks = stdSweep::taskBytes * double( most );
        P.planes = stdSweep::planesFreely( double( u.gridSize[0] ), spacing ) * P.plane;
    }
    if ( outputPlanesWanted( u ) ) P.copies = outputCopiesRoom( u, P.threads, P.budget - P.peak() );
    return P;
}

static StdSweepPlan stdSweepPlan(User_options &u, size_t const n)
{
    StdParticleStore const *const s = u.stdParticleStore.get();
    return stdSweepPlan( u, n, s ? StdKept{ s->record(), s->kept, s->inMemory } : StdKept() );
}

static double stdPartitionsNeed(User_options const &userOptions, size_t N);     // (dtfe/setup.cc)

// (std_particle_store.h)
bool stdMemoryPlan(User_options const &userOptions, size_t const N, size_t const record, size_t const kept, StdMemoryPlan &plan)
{
    if ( N == 0 or N > stdSweep::mostParticles or userOptions.gridSize.size() != 3 ) return false;
    User_options u = userOptions;
    StdSweepPlan const memory = stdSweepPlan( u, N, kept < N ? StdKept{ record, kept, true } : StdKept() ), disk = stdSweepPlan( u, N, StdKept{ record, kept, false } );
    plan.inMemory = memory.peak();
    plan.onDisk = disk.peak();
    plan.budget = memory.budget;
    plan.gain = memory.speed > 0. ? disk.speed / memory.speed : 0.;
    plan.partitions = stdPartitionsNeed( u, N );
    return true;
}

// ... and whether the memory holds them, or partitions would take still more (LAMINA_STD_SWEEP=1: take the sweep all the same); 'why': what
// it says where it does not
static bool stdSweepFits(User_options &u, size_t const n, std::string &why)
{
    why = stdSweep::tooMany( n );
    if ( not why.empty() ) return false;
    StdSweepPlan const plan = stdSweepPlan( u, n );
    bool const fromDisk = u.stdParticleStore and not u.stdParticleStore->inMemory;
    if ( not ( plan.peak() > plan.budget ) or Env::integer( "LAMINA_STD_SWEEP", -1 ) == 1 ) return true;
    double const other = u.stdParticleStore ? 0. : stdPartitionsNeed( u, n );       // (they need every particle in memory)
    if ( u.stdParticleStore or plan.peak() < other )
    {
        MESSAGE::Warning warning( u.verboseLevel );
        warning << "The run needs about " << std::round( 10. * plan.peak() / gb::kMemory ) / 10. << ( fromDisk ? " GB with its particles on disk" : " GB" )
                << ", more than the memory budget (" << plan.why << "): expect swapping. ";
        if ( u.stdParticleStore ) warning << "A smaller '--grid' takes less.\n" << MESSAGE::EndWarning;
        else warning << "In partitions it would need " << std::round( 10. * other / gb::kMemory ) / 10. << " GB.\n" << MESSAGE::EndWarning;
        return true;
    }
    std::ostringstream text;
    text << "one sweep of the whole box would take at least " << std::round( 10. * plan.peak() / gb::kMemory ) / 10. << " GB, more than the memory budget (" << plan.why << ")";
    why = text.str();
    MESSAGE::Message( MESSAGE::brief( u.verboseLevel ) ) << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " " << why << ": in partitions instead.\n" << MESSAGE::Flush;
    return false;
}

// Particles to a task. In a part of the box that is drawn finely their cells are the work, not their tetrahedra: fewer then, or a few
// threads would have it all
static size_t stdSweepTask(stdSweep::Input const &in)
{
    if ( not in.window ) return stdSweep::taskPoints;
    double cells = 1. / double( in.inBox );                    // (to a particle at the mean density)
    for (int d = 0; d < 3; ++d) cells *= in.length[d] / in.side[d] * double( in.grid[d] );
    return size_t( std::min( 1., std::max( 0.02, 8. / cells ) ) * double( stdSweep::taskPoints ) );
}

// The sweep: true when the run's grids are made; false, with 'why' and the particles as they were, when it does not take them
static bool stdSweepRun(DTFE_State &state, User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities, std::string &why)
{
    User_options &o = state.options;
    bool const scalars = userOptions.aField.selectedScalar() or userOptions.uField.selectedScalar(), instead = stdScalarsAsVelocity( userOptions );
    vector<Particle_data> &p = state.particles;
    MESSAGE::Message message( userOptions.verboseLevel );
    StdParticleStore const *const store = userOptions.stdParticleStore.get();       // (the particles are there, not in the list)
    size_t const N = store ? store->facts.n : p.size();
    StdSweepPlan const plan = stdSweepPlan( userOptions, N );
    runProgressSetPredicted( plan.peak() );
    message << "\n" << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << ( userOptions.regionOn ? " the region" : " the whole box" ) << " in one sweep along x" << ( store and not store->inMemory ? ", its particles from the disk" : "" )
            << " on " << plan.threads << " thread(s), " << ( userOptions.aField.selected() ? "exact averages and face gradients from the tetrahedra's shared faces" : "" )
            << ( userOptions.aField.selected() and userOptions.uField.selected() ? ", and " : "" ) << ( userOptions.uField.selected() ? "the values at the cell centres" : "" ) << "; about "
            << std::round( 10. * plan.peak() / gb::kMemory ) / 10. << " GB at the peak (LAMINA_STD_SWEEP=0: in partitions).\n" << MESSAGE::Flush;

    stdSweep::Input in;
    Particle_data probe;
    char const *const base = reinterpret_cast<char const*>( &probe );
    in.first = reinterpret_cast<char const*>( p.data() );
    in.n = store ? store->kept : N;
    in.inBox = N;
    in.stride = sizeof( Particle_data );
    in.position = size_t( reinterpret_cast<char const*>( &probe.pos[0] ) - base );
    in.weight = size_t( reinterpret_cast<char const*>( &probe.weight() ) - base );
    size_t const scalarAt = size_t( reinterpret_cast<char const*>( &probe.scalar( 0 ) ) - base );
    if ( scalars and instead ) { in.velocity = scalarAt; in.components = int( noScalarComp ); }
    else in.velocity = size_t( reinterpret_cast<char const*>( &probe.velocity( 0 ) ) - base );
    if ( scalars and not instead ) { in.scalar = scalarAt; in.scalars = int( noScalarComp ); }
    if ( store )
    {
        in.source = store;
        in.first = nullptr;
        in.stride = store->record();
        in.position = 0;
        in.velocity = 3 * sizeof(float);
        in.weight = in.stride - sizeof(float);
        if ( not store->weights ) in.weightOfAll = store->weight;
        if ( not store->velocities ) { in.velocity = 0; in.components = 0; }
        in.sourceBytes = stdSweep::sourceBytes( double( store->kept ), double( in.stride ), stdSweepCells( o, N ).n[0], store );
    }
    stdSweepBox( o, in );
    in.meanDensity = o.rhoBar();
    in.cells = stdSweepFields( userOptions, true );
    in.centres = stdSweepFields( userOptions, false );
    in.threads = plan.threads;
    if ( Env::integer( "LAMINA_STD_SWEEP", -1 ) != 1 )     // (what the budget leaves; the plan's own at least)
    {
        double const free = plan.budget - plan.particles - plan.grids - plan.copies;
        in.mostPlanes = size_t( std::max( plan.planes, free - plan.tasks ) / plan.plane ) + 1;
        in.taskBytes = std::max( plan.tasks, free - plan.planes );
    }
    long const asked = Env::integer( "LAMINA_SWEEP_TASK", 0 );       // (0 or less: the usual size)
    size_t const usual = asked > 0 ? size_t( asked ) : stdSweepTask( in );
    in.taskPoints = usual;

    // the rows go straight into the output files, a plane at a time, or into the run's grids
    bool const direct = outputPlanesWanted( userOptions );
    long const ny = in.grid[1], nz = in.grid[2];
    size_t const plane = size_t( ny ) * size_t( nz );
    OutputPlanes files;
    files.plane = plane;
    files.planes = size_t( in.grid[0] );
    enum Kind { DENSITY, VELOCITY, GRADIENT, DIVERGENCE, SHEAR, VORTICITY, SCALAR, SCALAR_GRADIENT, MOMENTUM, DENSITY_GRADIENT };
    struct Grid { Kind kind; bool average; size_t parts; Real *values; };
    std::vector<Grid> grids;
    for (int k = DENSITY; k <= DENSITY_GRADIENT; ++k)
        for (bool const average : { false, true })
        {
            Field const &f = average ? userOptions.aField : userOptions.uField;
            bool const wants[] = { f.density, f.velocity, f.velocity_gradient, f.velocity_divergence, f.velocity_shear, f.velocity_vorticity, f.scalar, f.scalar_gradient, f.momentum, f.density_gradient };
            size_t const parts[] = { 1, noVelComp, noGradComp, 1, noShearComp, noVortComp, noScalarComp, noScalarGradComp, NO_DIM, NO_DIM };
            char const *const names[][2] = { { "den", "density" }, { "vel", "velocity" }, { "velGrad", "velocity gradient" }, { "velDiv", "velocity divergence" },
                                             { "velShear", "velocity shear" }, { "velVort", "velocity vorticity" }, { "scalar", "scalar" }, { "scalarGrad", "scalar gradient" },
                                             { "momentum", "momentum (rho/rho_bar) v" }, { "denGrad", "gradient of the density rho/rho_bar" } };   // (writeOutputData's)
            if ( not wants[k] ) continue;
            grids.push_back( Grid{ Kind( k ), average, parts[k], nullptr } );
            files.add( userOptions.outputFilename + ( average ? ".a_" : "." ) + names[k][0], std::string( average ? "volume averaged " : "" ) + names[k][1], parts[k] * sizeof( Real ) );
        }
    if ( direct )
    {
        if ( not files.open() ) throwError( "The output files '", userOptions.outputFilename, ".*' could not be opened for writing: ", std::strerror( errno ), "." );
        files.copy( userOptions, plan.threads, plan.copies );
        if ( files.copies and in.taskBytes > 0. )              // (they can be made from the files as well)
            in.moreRoom = [&]() { files.copies.reset(); return in.taskBytes + plan.copies; };
    }
    else
    {
        double const peakBefore = runProgressPeak();
        if ( userOptions.aField.selected() ) aQuantities->reserveMemory( &( o.gridSize[0] ), userOptions.aField );
        if ( userOptions.uField.selected() ) uQuantities->reserveMemory( &( o.gridSize[0] ), userOptions.uField );
        runProgressNoteStartPeak( peakBefore );
        for (Grid &g : grids)
        {
            Quantities &q = g.average ? *aQuantities : *uQuantities;
            switch ( g.kind )
            {
                case DENSITY: g.values = q.density.data(); break;
                case VELOCITY: g.values = reinterpret_cast<Real*>( q.velocity.data() ); break;
                case GRADIENT: g.values = reinterpret_cast<Real*>( q.velocity_gradient.data() ); break;
                case DIVERGENCE: g.values = q.velocity_divergence.data(); break;
                case SHEAR: g.values = reinterpret_cast<Real*>( q.velocity_shear.data() ); break;
                case VORTICITY: g.values = reinterpret_cast<Real*>( q.velocity_vorticity.data() ); break;
                case SCALAR: g.values = reinterpret_cast<Real*>( q.scalar.data() ); break;
                case SCALAR_GRADIENT: g.values = reinterpret_cast<Real*>( q.scalar_gradient.data() ); break;
                case MOMENTUM: g.values = reinterpret_cast<Real*>( q.momentum.data() ); break;
                case DENSITY_GRADIENT: g.values = reinterpret_cast<Real*>( q.density_gradient.data() ); break;
            }
        }
    }
    std::atomic<long> planesDone{ 0 };
    // a thread's rows of a plane, one after the other (z fastest): some at a time, or many threads' whole planes would add up
    long const together = std::max( 1L, 65536 / nz );
    stdSweep::Row const row = [&](long const i, long const j, stdSweep::Rows const &cells, stdSweep::Rows const &centres, bool const add)
    {
        static thread_local std::vector<std::vector<float>> buffer;
        buffer.resize( std::max( buffer.size(), grids.size() ) );
        size_t const n = size_t( nz ), at = size_t( j % together ) * n;
        for (size_t k = 0; k < grids.size(); ++k)
        {
            Grid const &g = grids[k];
            stdSweep::Rows const &from = g.average ? cells : centres;
            size_t const c = g.parts;
            buffer[k].resize( size_t( together ) * n * c );
            float *const to = buffer[k].data() + at * c;
            if ( g.kind == DENSITY ) std::copy( from.density, from.density + n, to );
            else if ( g.kind == VELOCITY ) std::copy( from.velocity, from.velocity + 3 * n, to );
            else if ( g.kind == SCALAR and instead ) for (size_t z = 0; z < n; ++z) for (size_t d = 0; d < c; ++d) to[c * z + d] = from.velocity[3 * z + d];
            else if ( g.kind == SCALAR ) std::copy( from.scalar, from.scalar + c * n, to );
            else if ( g.kind == SCALAR_GRADIENT and instead ) for (size_t z = 0; z < n; ++z) for (size_t d = 0; d < c; ++d) to[c * z + d] = from.gradient[9 * z + d];
            else if ( g.kind == SCALAR_GRADIENT ) std::copy( from.scalarGradient, from.scalarGradient + c * n, to );
            else if ( g.kind == GRADIENT ) std::copy( from.gradient, from.gradient + 9 * n, to );
            else if ( g.kind == MOMENTUM ) std::copy( from.momentum, from.momentum + 3 * n, to );
            else if ( g.kind == DENSITY_GRADIENT ) std::copy( from.densityGradient, from.densityGradient + 3 * n, to );
            else
                for (size_t z = 0; z < n; ++z)
                {
                    Pvector<Real, noGradComp> v;
                    for (size_t d = 0; d < noGradComp; ++d) v[d] = Real( from.gradient[noGradComp * z + d] );
                    if ( g.kind == DIVERGENCE ) to[z] = float( velocityDivergence( v ) );
                    else if ( g.kind == SHEAR ) { auto const s = velocityShear( v ); for (size_t d = 0; d < c; ++d) to[c * z + d] = float( s[d] ); }
                    else { auto const w = velocityVorticity( v ); for (size_t d = 0; d < c; ++d) to[c * z + d] = float( w[d] ); }
                }
            if ( j + 1 < ny and ( j + 1 ) % together != 0 ) continue;
            float const *const all = buffer[k].data();
            size_t const first = size_t( j ) * n - at, some = at + n;
            if ( direct )
            {
                if ( add ) files.addTo( k, size_t( i ), first, some, all );
                else files.write( k, size_t( i ), first, some, all );
                if ( files.failed ) throw std::runtime_error( "an output file could not be written" );   // (no use in going on)
                continue;
            }
            Real *const values = g.values + ( size_t( i ) * plane + first ) * c;
            for (size_t z = 0; z < some * c; ++z) values[z] = add ? Real( values[z] + all[z] ) : Real( all[z] );
        }
        if ( j + 1 == ny ) sweepOnly::planesOut( ++planesDone );
    };
    auto const start = std::chrono::steady_clock::now();
    auto said = start;
    stdSweep::Report R;
    runProgressPhase( "partitions", 0, 1 );
    stdSweep::Progress const progress = [&](size_t const done, size_t const of)
    {
        auto const t = std::chrono::steady_clock::now();
        if ( done == 0 )                   // (it takes the run)
        {
            if ( R.wanted > 0. )
            {
                MESSAGE::Warning warning( userOptions.verboseLevel );
                warning << "The particles are so uneven that the densest part of the box needs " << std::round( 10. * R.wanted / gb::kMemory ) / 10. << " GB at once, more than the "
                        << std::round( 10. * in.taskBytes / gb::kMemory ) / 10. << " GB that the memory budget (" << plan.why
                        << ") leaves for it: expect swapping; on a computer with more memory, or with other programs closed, the run is faster.\n" << MESSAGE::EndWarning;
            }
            return shortSplitLines( userOptions, std::string( o.regionOn ? "the region" : "the whole box" ) + " in one sweep" + ( R.taskPoints == usual ? std::string() : ", in tasks of "
                                                 + std::to_string( R.taskPoints ) + " particles to stay within the memory" ), plan.peak(), plan.budget );
        }
        if ( done < of and std::chrono::duration<double>( t - said ).count() < 5. ) return;
        said = t;
        double const elapsed = std::chrono::duration<double>( t - start ).count(), eta = elapsed * double( of - done ) / double( done );
        runProgressPhase( "partitions", long( done ), long( of ), eta );
        partitionProgress( userOptions.verboseLevel, int( done ), int( of ), int( 100. * double( done ) / double( of ) + 0.5 ), elapsed, eta );
    };
    bool good = false;
    try
    {
        good = stdSweep::run( in, row, progress, R, why );
        if ( not good and R.densest > 0. )      // (a halo's core in a deep zoom)
        {
            in.densest = 1.01 * R.densest;  // (in tasks of another size it has other last digits)
            files.copies.reset();          // (they have had planes: from the files, then)
            good = stdSweep::run( in, row, progress, R, why );
        }
    }
    catch (stdSweep::SourceLost const &lost)       // (there is no run without them, and no half file stays behind)
    {
        files.drop();
        throwError( lost.why );
    }
    if ( not good )
    {
        files.stopOnError();               // (another way would write to the same disk)
        if ( R.ownFault ) why += ", which is a fault of the program: please report it";
        MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) ) << "\nThe sweep does not take this run (" << why << "): the partitioned way instead.\n" << MESSAGE::Flush;
        shortSplitSaid = false;            // (the split and the memory are others)
        *aQuantities = Quantities();
        *uQuantities = Quantities();
        return false;
    }
    engineNote::tessellation( "flat Delaunay" );
    engineNote::deposit( userOptions.aField.selected() ? "shared faces" : "cell centres" );
    PhaseTotals::add( "sweep: tessellation", R.delaunaySec );
    PhaseTotals::add( "sweep: particles and their certificate", R.selectSec + R.certifySec );
    PhaseTotals::add( "sweep: vertex densities", R.densitySec );
    PhaseTotals::add( "sweep: deposit", R.depositSec );
    PhaseTotals::add( "sweep: the planes' rows", R.rowSec );
    char b[640], sums[160];
    if ( o.regionOn )
        std::snprintf( sums, sizeof sums, "the region's within %.1e; it takes the particles up to %.3g Mpc beyond it", std::fabs( R.volumeError ), R.reach );
    else std::snprintf( sums, sizeof sums, "the box's within %.1e, their mass to the particles' within %.1e", std::fabs( R.volumeError ), std::fabs( R.massError ) );
    std::snprintf( b, sizeof b, "  sweep: %zu tasks of some %zu particles, %.3g particles with their shells (%.2f x), %.3g tetrahedra; at most %zu planes of %.3g MB at once; "
                   "%.1f s before the first task\n"
                   "  deposit: %.3g faces (%.1f%% at a block's edge, %.2f%% steep), %.3g edges, %.1f%% of the tetrahedra in one cell; %.1f s gathering, "
                   "%.1f s cutting, %.1f s adding\n"
                   "  check: the tetrahedra's volumes add up to %s%s\n",
                   R.tasks, R.taskPoints, double( R.points ), double( R.points ) / double( in.n ), double( R.tets ), R.planesHeld, R.planeBytes / 1e6, R.planSec,
                   double( R.deposit.faces ), 100. * double( R.deposit.open ) / double( std::max<size_t>( 1, R.deposit.faces ) ),
                   100. * double( R.deposit.steep ) / double( std::max<size_t>( 1, R.deposit.faces ) ), double( R.deposit.edges ),
                   100. * double( R.deposit.inside ) / double( std::max<size_t>( 1, R.tets ) ), R.deposit.gatherSec, R.deposit.cutSec, R.deposit.flushSec,
                   sums,
                   R.merged ? ( "; " + std::to_string( R.merged ) + " particle(s) at another one's place, their mass added to it" ).c_str() : "" );
    message << b;
    if ( userOptions.verboseLevel >= 3 ) message << R.signs.line();
    if ( store and not store->inMemory ) message << "  the particles were read back from the disk " << std::round( 100. * R.readBack ) / 100. << " times\n";
    message << MESSAGE::Flush;
    vector<Particle_data>().swap( p );
    userOptions.stdParticleStore.reset();
    o.stdParticleStore.reset();
    if ( direct )
    {
        files.finish( userOptions );
        userOptions.outputsWritten = true;
    }
    return true;
}
#endif
