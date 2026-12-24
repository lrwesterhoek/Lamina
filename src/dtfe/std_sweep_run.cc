// Part of src/DTFE.cpp: included once, in order, by that file and compiled only as part of its object, never alone.
// Standard DTFE's whole periodic box in one sweep (CGAL_triangulation/std_sweep.h; User_options::sweepOptions says which runs take
// it): its memory plan, and its rows into the run's grids. Everything else, and a sweep that says no, goes the partitioned way (std_partitioned_run.cc).

#if NO_DIM==3 && !defined(PHASE_SPACE)
#include "../CGAL_triangulation/std_sweep.h"
#include "../output_staging.h"
#include <atomic>
#include <fcntl.h>
#include <stdexcept>

// Whether its output files are written plane by plane as it goes, so that no grid is ever in memory: where the caller wants the files
// and not the grids (main.cpp), and their folder is there (a run whose folder is not waits for it at its end: output_staging.h)
static bool stdSweepWrites(User_options const &u)
{
    if ( not u.outputsAsMade or u.outputFileType != 101 or u.outputFilename.empty() or Env::integer( "LAMINA_SWEEP_WRITE", 1 ) == 0 ) return false;
    static bool const there = outputStageDirWritable( outputStageDirOf( u.outputFilename ) );      // (one answer for the plan and the run)
    return there;
}

// The run's output files in the making: '<file>.unfinished.<pid>', made whole by writes of planes in any order
struct StdSweepFiles
{
    struct File { std::string name, what, path; int fd = -1; size_t bytes = 0; };   // (bytes: of a cell)
    std::vector<File> file;
    std::mutex m;
    std::string error;                    // the first write that failed
    std::atomic<bool> failed{ false };
    size_t plane = 0, planes = 0;         // cells of a plane, and their number

    ~StdSweepFiles() { drop(); }
    void add(std::string const &name, std::string const &what, size_t const bytes)
    {
        File f;
        f.name = name; f.what = what; f.bytes = bytes;
        file.push_back( f );
    }
    bool open()
    {
        for (File &f : file)
        {
            f.path = outputStageUnfinished( f.name );
            f.fd = ::open( f.path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644 );
            if ( f.fd < 0 ) { drop(); return false; }
        }
        return true;
    }
    void drop()
    {
        for (File &f : file)
            if ( f.fd >= 0 ) { ::close( f.fd ); std::remove( f.path.c_str() ); f.fd = -1; }
    }
    void stopOnError()          // (throwError ends the program without another word: no half files stay behind)
    {
        if ( error.empty() ) return;
        for (File &f : file) { if ( f.fd >= 0 ) ::close( f.fd ); f.fd = -1; std::remove( f.path.c_str() ); }
        throwError( error, "." );
    }
    void fail(File const &f)
    {
        std::lock_guard<std::mutex> const lock( m );
        failed = true;
        if ( error.empty() ) error = "the output file '" + f.path + "' could not be written: " + std::strerror( errno );
    }
    // the row of plane u that starts at cell 'from' of it: 'n' cells
    void write(size_t const k, size_t const u, size_t const from, size_t const n, void const *const data)
    {
        File &f = file[k];
        char const *p = static_cast<char const*>( data );
        size_t left = n * f.bytes, at = ( u * plane + from ) * f.bytes;
        while ( left )
        {
            ssize_t const w = ::pwrite( f.fd, p, std::min( left, size_t( 1 ) << 26 ), off_t( at ) );
            if ( w < 0 and errno == EINTR ) continue;
            if ( w <= 0 ) { fail( f ); return; }
            p += w; at += size_t( w ); left -= size_t( w );
        }
    }
    void addTo(size_t const k, size_t const u, size_t const from, size_t const n, float const *const data)
    {
        File &f = file[k];
        std::vector<float> there( n * f.bytes / sizeof( float ) );
        char *p = reinterpret_cast<char*>( there.data() );
        size_t left = n * f.bytes, at = ( u * plane + from ) * f.bytes;
        while ( left )
        {
            ssize_t const got = ::pread( f.fd, p, left, off_t( at ) );
            if ( got < 0 and errno == EINTR ) continue;
            if ( got <= 0 ) { fail( f ); return; }
            p += got; at += size_t( got ); left -= size_t( got );
        }
        for (size_t i = 0; i < there.size(); ++i) there[i] += data[i];
        write( k, u, from, n, there.data() );
    }
    // whole: each under the name that the run's outputs are put in place from (output_staging.h). An output folder that went away
    // in the meantime gets them back from the open files, in the rescue folder
    void finish(User_options const &u)
    {
        stopOnError();
#ifdef _WIN32
        for (File &f : file) { if ( ::close( f.fd ) != 0 ) fail( f ); f.fd = -1; }       // (an open file has a name for good there)
        stopOnError();
#endif
        std::vector<char> named( file.size(), 0 );
        for (size_t k = 0; k < file.size(); ++k)      // (from here on a run that is killed leaves files that nobody removes)
            named[k] = lamina_rename( file[k].path.c_str(), outputStagePartOf( file[k].name ).c_str() ) == 0;
        outputStageBegin( u.outputFilename );
        MESSAGE::Message message( u.verboseLevel );
        for (size_t k = 0; k < file.size(); ++k)
        {
            File &f = file[k];
            message << "Writing the " << f.what << " to the binary file '" << f.name << "' ...  ";
            std::string const from = named[k] ? outputStagePartOf( f.name ) : f.path, to = outputStagePath( f.name );
            if ( from != to and lamina_rename( from.c_str(), to.c_str() ) != 0 and not copy( f, from, to ) )
                throwError( "The finished output '" + from + "' could not be put into '" + to + "': " + std::strerror( errno )
                            + ". It is whole: once its folder is back, and before another run of this name, move it to '" + f.name + "'." );
            if ( f.fd >= 0 and ::close( f.fd ) != 0 ) { f.fd = -1; fail( f ); throwError( error, "." ); }
            f.fd = -1;
            message << "Done.\n";
        }
        message << MESSAGE::Flush;
    }
    // the file's bytes, from its open descriptor where there is one, to another disk
    bool copy(File const &f, std::string const &from, std::string const &to)
    {
        int const in = f.fd >= 0 ? f.fd : ::open( from.c_str(), O_RDONLY ), out = in < 0 ? -1 : ::open( to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644 );
        std::vector<char> part( out < 0 ? 0 : size_t( 1 ) << 24 );
        size_t const all = planes * plane * f.bytes;
        size_t at = 0;
        bool good = out >= 0;
        while ( good and at < all )
        {
            ssize_t const got = ::pread( in, part.data(), std::min( part.size(), all - at ), off_t( at ) );
            if ( got < 0 and errno == EINTR ) continue;
            if ( got == 0 ) errno = EIO;
            good = got > 0;
            for (ssize_t done = 0; good and done < got; )
            {
                ssize_t const w = ::pwrite( out, part.data() + done, size_t( got - done ), off_t( at ) + off_t( done ) );
                if ( w < 0 and errno == EINTR ) continue;
                good = w > 0;
                done += good ? w : 0;
            }
            at += good ? size_t( got ) : 0;
        }
        int const why = errno;
        if ( out >= 0 ) { good = ::close( out ) == 0 and good; if ( not good ) std::remove( to.c_str() ); }
        if ( f.fd < 0 and in >= 0 ) ::close( in );
        if ( not good ) errno = why;
        return good;
    }
};

// What a sweep of n particles holds: the particles, the grids, the planes in the making, and each thread's task
struct StdSweepPlan
{
    double particles = 0., grids = 0., planes = 0., tasks = 0., budget = 0.;
    double plane = 0.;                    // bytes of one plane in the making
    int threads = 1;
    size_t taskPoints = 0;                // the particles of a task
    std::string why;
    double peak() const { return particles + planes + tasks + grids; }
    std::string line() const   // (as AutoTuneReport::line)
    {
        char b[320];
        std::snprintf( b, sizeof b, "AUTO-TUNE-REPORT partition=1 mc=1 predicted_gb=%.2f budget_gb=%.2f fixed_gb=%.2f pts_gb=%.3f planes_gb=%.3f "
                       "tasks_gb=%.3f over_budget=%d", peak()/1e9, budget/1e9, ( particles + grids )/1e9, particles/1e9, planes/1e9, tasks/1e9,
                       peak() > budget ? 1 : 0 );
        return b;
    }
};
static StdSweepPlan stdSweepPlan(User_options &u, size_t const n)
{
    StdSweepPlan P;
    Field &a = u.aField;
    int const most = dtfeParallelThreads( u );
    P.budget = autoTuneBudget( autoTunePhysicalRAM(), P.why );
    double const plane = double( u.gridSize[1] ) * double( u.gridSize[2] ), cells = plane * double( u.gridSize[0] );
    bool const gradient = a.velocity_gradient or a.selectedVelocityDerivatives();
    double const values = double( a.density ) + 3. * double( a.velocity ) + 9. * double( a.velocity_gradient ) + double( a.velocity_divergence )
                          + 5. * double( a.velocity_shear ) + 3. * double( a.velocity_vorticity ) + double( noScalarComp ) * double( a.scalar );
    P.particles = double( n ) * ( sizeof( Particle_data ) + 5. );   // (and their bins)
    P.grids = values * sizeof( Real ) * cells;
    if ( u.scratchThresholdBytes() > 0. or stdSweepWrites( u ) ) P.grids = 0.;             // (in files)
    double side[3];                       // the box, and the particles' mean spacing in cells along x
    for (int d = 0; d < 3; ++d) side[d] = double( u.boxCoordinates.coords[2*d+1] ) - double( u.boxCoordinates.coords[2*d] );
    double const spacing = double( u.gridSize[0] ) * std::cbrt( side[1] / side[0] * ( side[2] / side[0] ) / double( std::max<size_t>( n, 1 ) ) );
    P.plane = plane * 8. * ( gradient ? 13. : a.velocity or a.scalar ? 4. : 1. );
    /* The planes that wait: about 85 mean spacings of them when no thread ever waits, 50 when the box's slabs (26 spacings) are made one
       after the other, at some 15% more time. A task of half the particles takes about half the memory, with more of its surroundings
       made twice. Of what the budget holds the fastest; where it holds nothing, the least there is. */
    double const nx = double( u.gridSize[0] ), all = std::min( nx, 85. * spacing + 10. ) * P.plane, least = std::min( nx, 50. * spacing + 12. ) * P.plane;
    struct { size_t points; double bytes, speed; } const kinds[3] = { { 200000, 350e6, 1. }, { 100000, 190e6, .97 }, { 50000, 105e6, .93 } };
    double best = 0.;
    for (auto const &k : kinds)
        for (int t = most; t >= 1; --t)
        {
            double const tasks = k.bytes * double( t ), left = P.budget - P.particles - P.grids - tasks, speed = double( t ) * k.speed * ( left < all ? .85 : 1. );
            if ( left < least or speed <= best ) continue;
            best = speed;
            P.threads = t; P.taskPoints = k.points; P.tasks = tasks; P.planes = std::min( left, all );
        }
    if ( best == 0. and Env::integer( "LAMINA_STD_SWEEP", -1 ) == 1 )
    {
        P.threads = most; P.taskPoints = kinds[0].points; P.tasks = kinds[0].bytes * double( most ); P.planes = all;
    }
    else if ( best == 0. ) { P.threads = 1; P.taskPoints = kinds[2].points; P.tasks = kinds[2].bytes; P.planes = least; }
    return P;
}

// ... and whether the memory holds them (LAMINA_STD_SWEEP=1: take the sweep all the same)
static bool stdSweepFits(User_options &u, size_t const n)
{
    StdSweepPlan const plan = stdSweepPlan( u, n );
    if ( not ( plan.peak() > plan.budget ) or Env::integer( "LAMINA_STD_SWEEP", -1 ) == 1 ) return true;
    MESSAGE::Message message( u.verboseLevel );
    message << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " one sweep of the whole box would take at least " << std::round( plan.peak()/1.e8 )/10.
            << " GB, more than the memory budget (" << plan.why << "): in partitions instead (LAMINA_STD_SWEEP=1 sweeps all the same).\n" << MESSAGE::Flush;
    return false;
}

// The sweep: true when the run's grids are made; false, with the particles as they were, when it does not take them
static bool stdSweepRun(DTFE_State &state, User_options &userOptions, Quantities *aQuantities)
{
    User_options &o = state.options;
    Field &want = userOptions.aField;
    bool const gradient = want.velocity_gradient or want.selectedVelocityDerivatives(), scalar = want.scalar;
    vector<Particle_data> &p = state.particles;
    MESSAGE::Message message( userOptions.verboseLevel );
    StdSweepPlan const plan = stdSweepPlan( userOptions, p.size() );
    runProgressSetPredicted( plan.peak() );
    message << "\n" << MESSAGE::cBold() << "DTFE:" << MESSAGE::cReset() << " the whole box in one sweep along x: tasks of some " << plan.taskPoints << " particles on "
            << plan.threads << " thread(s), exact averages and face gradients from the tetrahedra's shared faces; about "
            << std::round( plan.peak()/1.e8 )/10. << " GB at the peak (LAMINA_STD_SWEEP=0: in partitions).\n" << MESSAGE::Flush;

    stdSweep::Input in;
    Particle_data probe;
    char const *const base = reinterpret_cast<char const*>( &probe );
    in.first = reinterpret_cast<char const*>( p.data() );
    in.n = p.size();
    in.stride = sizeof( Particle_data );
    in.position = size_t( reinterpret_cast<char const*>( &probe.pos[0] ) - base );
    in.weight = size_t( reinterpret_cast<char const*>( &probe.weight() ) - base );
#ifdef SCALAR
    if ( scalar ) { in.velocity = size_t( reinterpret_cast<char const*>( &probe.scalar( 0 ) ) - base ); in.components = int( std::min<size_t>( 3, noScalarComp ) ); }
    else
#endif
    in.velocity = size_t( reinterpret_cast<char const*>( &probe.velocity( 0 ) ) - base );
    if ( scalar and noScalarComp > 3 ) return false;
    for (int d = 0; d < 3; ++d)
    {
        in.lo[d] = double( o.boxCoordinates.coords[2*d] );
        in.length[d] = double( o.boxCoordinates.coords[2*d+1] ) - in.lo[d];
        in.grid[d] = long( o.gridSize[size_t(d)] );
    }
    in.meanDensity = o.rhoBar();
    in.withVelocity = want.velocity or gradient or scalar;
    in.withGradient = gradient;
    in.threads = plan.threads;
    if ( Env::integer( "LAMINA_STD_SWEEP", -1 ) != 1 )     // (what the budget leaves; the plan's own at least)
    {
        double const free = plan.budget - plan.particles - plan.grids;
        in.mostPlanes = size_t( std::max( plan.planes, free - plan.tasks ) / plan.plane ) + 1;
        in.taskBytes = std::max( plan.tasks, free - plan.planes );
    }
    in.taskPoints = size_t( std::max( 0L, Env::integer( "LAMINA_SWEEP_TASK", long( plan.taskPoints ) ) ) );

    // the rows go straight into the output files, a plane at a time, or into the run's grids
    Quantities &q = *aQuantities;
    bool const direct = stdSweepWrites( userOptions );
    long const ny = in.grid[1], nz = in.grid[2];
    size_t const plane = size_t( ny ) * size_t( nz );
    StdSweepFiles files;
    files.plane = plane;
    files.planes = size_t( in.grid[0] );
    enum { K_DEN, K_VEL, K_GRAD, K_DIV, K_SHR, K_VORT, K_SCAL, KINDS };
    size_t const parts[KINDS] = { 1, 3, noGradComp, 1, noShearComp, noVortComp, noScalarComp };
    bool const wants[KINDS] = { want.density, want.velocity, want.velocity_gradient, want.velocity_divergence, want.velocity_shear, want.velocity_vorticity, scalar };
    char const *const names[KINDS][2] = { { ".a_den", "volume averaged density" }, { ".a_vel", "volume averaged velocity" },
        { ".a_velGrad", "volume averaged velocity gradient" }, { ".a_velDiv", "volume averaged velocity divergence" },
        { ".a_velShear", "volume averaged velocity shear" }, { ".a_velVort", "volume averaged velocity vorticity" }, { ".a_scalar", "volume averaged scalar" } };   // (writeOutputData's)
    size_t fileOf[KINDS] = {};
    if ( direct )
    {
        for (int k = 0; k < KINDS; ++k)
            if ( wants[k] ) { fileOf[k] = files.file.size(); files.add( userOptions.outputFilename + names[k][0], names[k][1], parts[k] * sizeof( Real ) ); }
        if ( not files.open() ) throwError( "The output files '", userOptions.outputFilename, ".*' could not be opened for writing: ", std::strerror( errno ), "." );
    }
    else
    {
        double const peakBefore = runProgressPeak();
        q.reserveMemory( &( o.gridSize[0] ), want );
        runProgressNoteStartPeak( peakBefore );
    }
    auto const grid = [&](int const k) -> Real*      // the grid of field k
    {
        switch ( k )
        {
            case K_DEN: return q.density.data();
            case K_VEL: return reinterpret_cast<Real*>( q.velocity.data() );
            case K_GRAD: return reinterpret_cast<Real*>( q.velocity_gradient.data() );
            case K_DIV: return q.velocity_divergence.data();
            case K_SHR: return reinterpret_cast<Real*>( q.velocity_shear.data() );
            case K_VORT: return reinterpret_cast<Real*>( q.velocity_vorticity.data() );
            default: return reinterpret_cast<Real*>( q.scalar.data() );
        }
    };
    // a thread's plane in the making: one row after the other, z fastest
    stdSweep::Row const row = [&](long const i, long const j, float const *const density, float const *const velocity, float const *const grad, bool const add)
    {
        static thread_local std::vector<float> buffer[KINDS];
        size_t const n = size_t( nz ), at = size_t( j ) * n;
        for (int k = 0; k < KINDS; ++k)
        {
            if ( not wants[k] ) continue;
            size_t const c = parts[k];
            buffer[k].resize( plane * c );
            float *const to = buffer[k].data() + at * c;
            if ( k == K_DEN ) std::copy( density, density + n, to );
            else if ( k == K_VEL ) std::copy( velocity, velocity + 3 * n, to );
            else if ( k == K_SCAL ) for (size_t z = 0; z < n; ++z) for (size_t d = 0; d < c; ++d) to[c * z + d] = velocity[3 * z + d];
            else if ( k == K_GRAD ) std::copy( grad, grad + 9 * n, to );
            else
                for (size_t z = 0; z < n; ++z)
                {
                    Pvector<Real, noGradComp> g;
                    for (size_t d = 0; d < noGradComp; ++d) g[d] = Real( grad[noGradComp * z + d] );
                    if ( k == K_DIV ) to[z] = float( velocityDivergence( g ) );
                    else if ( k == K_SHR ) { auto const s = velocityShear( g ); for (size_t d = 0; d < c; ++d) to[c * z + d] = float( s[d] ); }
                    else { auto const w = velocityVorticity( g ); for (size_t d = 0; d < c; ++d) to[c * z + d] = float( w[d] ); }
                }
            if ( j + 1 < ny ) continue;
            float const *const all = buffer[k].data();
            if ( direct )
            {
                if ( add ) files.addTo( fileOf[k], size_t( i ), 0, plane, all );
                else files.write( fileOf[k], size_t( i ), 0, plane, all );
                if ( files.failed ) throw std::runtime_error( "an output file could not be written" );   // (no use in going on)
                continue;
            }
            Real *const g = grid( k ) + size_t( i ) * plane * c;
            for (size_t z = 0; z < plane * c; ++z) g[z] = add ? Real( g[z] + all[z] ) : Real( all[z] );
        }
    };
    auto const start = std::chrono::steady_clock::now();
    auto said = start;
    runProgressPhase( "partitions", 0, 1 );
    stdSweep::Progress const progress = [&](size_t const done, size_t const of)
    {
        auto const t = std::chrono::steady_clock::now();
        if ( done < of and std::chrono::duration<double>( t - said ).count() < 5. ) return;
        said = t;
        double const elapsed = std::chrono::duration<double>( t - start ).count(), eta = elapsed * double( of - done ) / double( done );
        runProgressPhase( "partitions", long( done ), long( of ), eta );
        partitionProgress( userOptions.verboseLevel, int( done ), int( of ), int( 100. * double( done ) / double( of ) + 0.5 ), elapsed, eta );
    };
    stdSweep::Report R;
    std::string why;
    bool const good = stdSweep::run( in, row, progress, R, why );
    if ( not good )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "The sweep does not take this run (" << why << "): the partitioned way instead.\n" << MESSAGE::EndWarning;
        q = Quantities();
        files.stopOnError();
        return false;
    }
    engineNote::tessellation( "flat Delaunay" );
    engineNote::deposit( "shared faces" );
    PhaseTotals::add( "sweep: tessellation", R.delaunaySec );
    PhaseTotals::add( "sweep: particles and their certificate", R.selectSec + R.certifySec );
    PhaseTotals::add( "sweep: vertex densities", R.densitySec );
    PhaseTotals::add( "sweep: deposit", R.depositSec );
    PhaseTotals::add( "sweep: the planes' rows", R.rowSec );
    char b[640];
    std::snprintf( b, sizeof b, "  sweep: %zu tasks, %.3g particles with their shells (%.2f x), %.3g tetrahedra; at most %zu planes of %.3g MB at once; "
                   "%.1f s before the first task\n"
                   "  deposit: %.3g faces (%.1f%% at a block's edge, %.2f%% steep), %.3g edges, %.1f%% of the tetrahedra in one cell; %.1f s gathering, "
                   "%.1f s cutting, %.1f s adding\n"
                   "  check: the tetrahedra's volumes add up to the box's within %.1e, their mass to the particles' within %.1e%s\n",
                   R.tasks, double( R.points ), double( R.points ) / double( in.n ), double( R.tets ), R.planesHeld, R.planeBytes / 1e6, R.planSec,
                   double( R.deposit.faces ), 100. * double( R.deposit.open ) / double( std::max<size_t>( 1, R.deposit.faces ) ),
                   100. * double( R.deposit.steep ) / double( std::max<size_t>( 1, R.deposit.faces ) ), double( R.deposit.edges ),
                   100. * double( R.deposit.inside ) / double( std::max<size_t>( 1, R.tets ) ), R.deposit.gatherSec, R.deposit.cutSec, R.deposit.flushSec,
                   std::fabs( R.volumeError ), std::fabs( R.massError ),
                   R.merged ? ( "; " + std::to_string( R.merged ) + " particle(s) at another one's place, their mass added to it" ).c_str() : "" );
    message << b << MESSAGE::Flush;
    vector<Particle_data>().swap( p );
    if ( direct )
    {
        files.finish( userOptions );
        userOptions.outputsWritten = true;
    }
    return true;
}
#endif
