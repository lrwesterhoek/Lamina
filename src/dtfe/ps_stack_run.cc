// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: '--ps-stack', the exact
// cell averages of a STACK of the grid's planes for 'lamina stack', in one sweep of the box along the stack's axis.
//
// The grid (4096^3 cells, say) is never in memory: K of its planes are, as fixed-point words. The Lagrangian partitions are
// tessellated in the order of their lowest plane (ps_flat_partition.h), each tetrahedron is cut once (mesh_deposit.h StackDeposit),
// and a plane is written to the stack's files as soon as no tetrahedron that reaches it is left. The sums are integers, so the
// planes do not depend on the number of threads or on who came first.

#if NO_DIM==3

#include "../posix_compat.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// What this sweep cannot do is not an error of the run: 'lamina stack' then makes the slices by '--grid-window' runs
static int const PS_STACK_REFUSED = 4;

// The request ('--ps-stack <file>', written by 'lamina stack'): one 'key values' line each
struct PSStackRequest
{
    int axis = 2, u = 0, v = 1;                 // the grid's axes: across the slices, along a row, from row to row
    long nu = 0, nv = 0, u0 = 0, v0 = 0;        // the pixels, and the grid cell of the first
    long first = 0;                             // the grid's plane that is slice 0
    std::vector< std::pair<long, long> > slices;   // the slices to make, a .. b - 1 each
    std::string density, streams, over, caustic;   // the stack's files (empty: not stored)
    long cap = 65535;                           // the largest stream count of 'streams'; the slice's larger ones go to 'over'
    double memory = 0.;                         // bytes the run may take (0: the auto-tuner's budget)

    void read(std::string const &file)
    {
        std::ifstream in( file );
        if ( not in ) throwError( "'--ps-stack': cannot read '", file, "'." );
        std::string line;
        while ( std::getline( in, line ) )
        {
            std::istringstream s( line );
            std::string key;
            if ( not ( s >> key ) ) continue;
            auto const rest = [&s]() { std::string t; std::getline( s >> std::ws, t ); return t; };
            bool ok = true;
            if ( key == "axes" ) ok = bool( s >> axis >> u >> v );
            else if ( key == "pixels" ) ok = bool( s >> nu >> nv );
            else if ( key == "corner" ) ok = bool( s >> u0 >> v0 >> first );
            else if ( key == "slices" ) { long a, b; ok = bool( s >> a >> b ) and a < b; if ( ok ) slices.push_back( { a, b } ); }
            else if ( key == "density" ) density = rest();
            else if ( key == "streams" ) streams = rest();
            else if ( key == "over" ) over = rest();
            else if ( key == "caustic" ) caustic = rest();
            else if ( key == "cap" ) ok = bool( s >> cap );
            else if ( key == "memory" ) ok = bool( s >> memory );
            else ok = false;
            if ( not ok ) throwError( "'--ps-stack': '", file, "' has a line it cannot use: '" + line + "'." );
        }
        bool const axes = axis >= 0 and u >= 0 and v >= 0 and axis < 3 and u < 3 and v < 3 and axis != u and axis != v and u != v;
        if ( not axes or nu < 1 or nv < 1 or slices.empty() ) throwError( "'--ps-stack': '", file, "' names no stack." );
    }
};

namespace
{
struct PSStackSweep : PSPlaneSweep
{
    PSStackRequest const &req;
    std::vector<int64_t> mass, volume;        // the ring: 'held' planes of the pixels, the grid's z fastest
    std::vector<uint16_t> bits;
    size_t stride[3];                         // of the ring's cells, per grid axis
    double scale;                             // words per mean cell mass, and per cell volume
    std::unique_ptr<meshDeposit::StackDeposit> deposit;

    // the slices' files
    int fd[3] = { -1, -1, -1 };
    std::atomic<int> fdOver{ -1 };            // opened by the first count beyond the cap
    std::mutex overMutex;
    struct Told { double sum[G] = { 0. }; uint32_t top[G] = { 0 }; size_t over[G] = { 0 }; };   // what the log says of a group's slices
    std::vector<Told> told;

    PSStackSweep(DTFE_State &s, PSStackRequest const &r, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : PSPlaneSweep( s, p, g, msg ), req( r )
    {
        axis = req.axis;
        across[0] = req.u; from[0] = req.u0; wide[0] = req.nu;
        across[1] = req.v; from[1] = req.v0; wide[1] = req.nv;
    }
    ~PSStackSweep()
    {
        for (int const f : fd) if ( f >= 0 ) ::close( f );
        if ( fdOver >= 0 ) ::close( fdOver );
    }

    void begin() override
    {
        told.assign( size_t( groups() ), Told() );
        meshDeposit::Target target;
        target.mass.w = mass.data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume.data(); target.volume.scale = scale;
        target.bits = bits.data();
        deposit.reset( new meshDeposit::StackDeposit( cells(), target, axis, held, a, b, threads ) );
    }
    void add(int const thread, meshDeposit::Mesh const &M, meshDeposit::SweepBlock const &B, long const shift) override
    {
        deposit->block( thread, M, B, shift );
    }

    static void writeAt(int const file, void const *data, size_t bytes, off_t at)
    {
        char const *p = static_cast<char const*>( data );
        while ( bytes > 0 )
        {
            ssize_t const w = ::pwrite( file, p, bytes, at );
            if ( w < 0 and errno == EINTR ) continue;
            if ( w <= 0 ) throwError( "'--ps-stack': writing the slices failed: ", std::strerror( errno ), "." );
            p += w; at += off_t( w ); bytes -= size_t( w );
        }
    }

    // planes from the ring into the stack's files, and the ring cleared
    void give(int, long const p0, long const planes) override
    {
        size_t const nu = size_t( req.nu ), nv = size_t( req.nv ), ROWS = 64;
        std::vector<float> den( size_t( planes ) * ROWS * nu );
        std::vector<uint16_t> str( req.streams.empty() ? 0 : den.size() );
        std::vector<uint8_t> cau( req.caustic.empty() ? 0 : den.size() );
        Told &t = told[size_t( ( p0 - a ) / G )];
        double (&sum)[G] = t.sum;
        uint32_t (&top)[G] = t.top;
        std::vector< std::pair<uint64_t, uint32_t> > over[G];
        double const inv = 1. / scale;
        size_t plane[G];
        for (long k = 0; k < planes; ++k) plane[k] = size_t( ( p0 + k ) % held ) * stride[req.axis];
        for (size_t v0 = 0; v0 < nv; v0 += ROWS)
        {
            size_t const rows = std::min( ROWS, nv - v0 );
            // (the ring is far larger than the caches and most walks through it skip: the lines of the cells 'ahead' are
            // asked for early)
            auto const cell = [&](size_t const k, size_t const v, size_t const u, size_t const ahead)
            {
                size_t const c = plane[k] + ( v0 + v ) * stride[req.v] + u * stride[req.u];
                if ( ahead and c + ahead < volume.size() )
                {
                    __builtin_prefetch( &mass[c+ahead], 1 );
                    __builtin_prefetch( &volume[c+ahead], 1 );
                    __builtin_prefetch( &bits[c+ahead], 1 );
                }
                size_t const o = ( k * ROWS + v ) * nu + u;
                double const rho = double( mass[c] ) * inv;
                float const f = rho > 0. ? float( rho ) : 0.f;
                den[o] = f;
                sum[k] += double( f );
                double const s = std::nearbyint( double( Real( double( volume[c] ) * inv ) ) );
                uint32_t const full = uint32_t( std::max( 0., std::min( s, 4294967295. ) ) );
                if ( full > top[k] ) top[k] = full;
                if ( not str.empty() )
                {
                    str[o] = uint16_t( std::min<uint32_t>( full, uint32_t( req.cap ) ) );
                    if ( long( full ) > req.cap and not req.over.empty() ) over[k].push_back( { ( v0 + v ) * nu + u, full } );
                }
                if ( not cau.empty() ) cau[o] = uint8_t( bits[c] & 0xFF );
                mass[c] = volume[c] = 0;
                bits[c] = 0;
            };
            // (along the ring's memory: its fastest axis is the grid's z)
            size_t const P = size_t( planes );
            if ( req.axis == 2 )
            {
                size_t const far = 12 * stride[1];
                if ( req.u == 0 ) { for (size_t u = 0; u < nu; ++u) for (size_t v = 0; v < rows; ++v) for (size_t k = 0; k < P; ++k) cell( k, v, u, k == 0 ? far : 0 ); }
                else              { for (size_t v = 0; v < rows; ++v) for (size_t u = 0; u < nu; ++u) for (size_t k = 0; k < P; ++k) cell( k, v, u, k == 0 ? far : 0 ); }
            }
            else if ( req.u == 2 ) { for (size_t k = 0; k < P; ++k) for (size_t v = 0; v < rows; ++v) for (size_t u = 0; u < nu; ++u) cell( k, v, u, 0 ); }
            else                   { for (size_t k = 0; k < P; ++k) for (size_t u = 0; u < nu; ++u) for (size_t v = 0; v < rows; ++v) cell( k, v, u, 0 ); }
            for (size_t k = 0; k < P; ++k)
            {
                off_t const pixel = off_t( ( size_t( p0 - req.first ) + k ) * nv + v0 ) * off_t( nu );
                size_t const from = k * ROWS * nu, count = rows * nu;
                if ( fd[0] >= 0 ) writeAt( fd[0], &den[from], count * 4, pixel * 4 );
                if ( fd[1] >= 0 ) writeAt( fd[1], &str[from], count * 2, pixel * 2 );
                if ( fd[2] >= 0 ) writeAt( fd[2], &cau[from], count, pixel );
            }
        }
        // the counts beyond the cap: 12 bytes each, the pixel's number in the stack and the count (python/dtfelib/pointstack.py)
        for (size_t k = 0; k < size_t( planes ); ++k)
        {
            if ( over[k].empty() ) continue;
            std::sort( over[k].begin(), over[k].end() );
            std::vector<char> rec( 12 * over[k].size() );
            for (size_t i = 0; i < over[k].size(); ++i)
            {
                uint64_t const at = ( uint64_t( p0 - req.first ) + k ) * nv * nu + over[k][i].first;
                std::memcpy( &rec[12*i], &at, 8 );
                std::memcpy( &rec[12*i+8], &over[k][i].second, 4 );
            }
            if ( fdOver < 0 )
            {
                std::lock_guard<std::mutex> const one( overMutex );
                if ( fdOver < 0 ) fdOver = ::open( req.over.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644 );
                if ( fdOver < 0 ) throwError( "'--ps-stack': cannot open '", req.over, "': ", std::strerror( errno ), "." );
            }
            if ( ::write( fdOver, rec.data(), rec.size() ) != ssize_t( rec.size() ) )   // (O_APPEND, one call)
                throwError( "'--ps-stack': writing '", req.over, "' failed: ", std::strerror( errno ), "." );
        }
        for (size_t k = 0; k < size_t( planes ); ++k) t.over[k] = over[k].size();
        if ( deposit->full() )
            throwError( "'--ps-stack': a cell's sum has outgrown its 64 bits (a density beyond 6e7 times the mean?)." );
    }
    void given(long const p0, long const planes) override
    {
        Told const &t = told[size_t( ( p0 - a ) / G )];
        double const each = double( req.nu ) * double( req.nv );
        for (long k = 0; k < planes; ++k)   // 'lamina stack' reads these lines
            std::printf( "PS-DTFE stack: slice %ld mean %.9g streams %u over %zu\n", p0 - req.first + k, t.sum[k] / each, t.top[k], t.over[k] );
        std::fflush( stdout );
    }
};
} // namespace

// The run. Returns the program's exit status
static int psStackRun(DTFE_State &state, User_options &userOptions, Box &lagBoxGlobal, bool const periodicCopies)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    auto const t0 = std::chrono::steady_clock::now();
    PSStackRequest req;
    req.read( userOptions.psStackFile );
    if ( not userOptions.regionOn )
    {
        state.options.region = state.options.boxCoordinates;
        state.options.paddedBox = state.options.region;
        state.options.paddedBox.addPadding( state.options.paddingLength );
    }
    auto const refuse = [](std::string const &why)
    {
        std::printf( "PS-DTFE stack: refused: %s\n", why.c_str() );
        std::fflush( stdout );
        return PS_STACK_REFUSED;
    };
    if ( not periodicCopies or not psFlatWanted( state.options ) ) return refuse( "the options leave the sweep no way (periodic, exact, density and caustics only)" );
    if ( state.options.aField.velocity_dispersion or state.options.aField.selectedExactExtras() )
        return refuse( "it makes the density and the caustics only, not the fields weighted by the density" );
    if ( state.particles.empty() ) return refuse( "the particles are not in memory" );

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    int const threads = dtfeOmpMax();
    bins.build( state.particles, plan, threads );
    if ( not bins.on ) return refuse( "too many particles" );

    PSStackSweep S( state, req, plan, bins, message );
    S.scale = std::ldexp( 1., 36 );           // (densities and stream counts below 2^26, to 1.5e-11)
    if ( not ( S.meanMass > 0. ) or not ( S.spacing > 0. ) ) return refuse( "no mean density" );
    if ( req.nu > S.n[req.u] or req.nv > S.n[req.v] ) throwError( "'--ps-stack': a slice wider than the grid." );

    // THE MEMORY: the particles and their bins, the tessellations at work and in waiting, and for the rest planes
    std::string why;
    double const budget = req.memory > 0. ? req.memory : autoTuneBudget( autoTunePhysicalRAM(), why );
    double const planeBytes = 18. * double( req.nu ) * double( req.nv );
    auto const planes = S.reach();
    S.a = req.slices.front().first + req.first; S.b = req.slices.back().second + req.first;
    S.listTasks( planes );
    int const asked = Env::integer( "LAMINA_STACK_PLANES", 0 );
    long const force = asked >= 16 ? ( asked + PSStackSweep::G - 1 ) / PSStackSweep::G * PSStackSweep::G : 0;
    double const need = S.planMemory( budget, planeBytes, force ? force : 96, force ? force : 32 );
    if ( need > budget and asked <= 0 )
        return refuse( "it would take " + std::to_string( need / gb::kMemory ) + " GB of the " + std::to_string( budget / gb::kMemory ) + " GB it may" );
    S.tall = std::max( S.held / 2, S.held - 24 );
    runProgressSetPredicted( need );

    size_t slices = 0;
    for (auto const &r : req.slices) slices += size_t( r.second - r.first );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " a stack of " << slices << " slices of " << req.nu << " x " << req.nv
            << " pixels in one sweep: " << S.held << " planes held (" << planeBytes * double( S.held ) / gb::kMemory << " GB), blocks of at most " << S.tall << ", "
            << plan.total << " partitions, " << threads << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB.\n" << MESSAGE::Flush;

    engineNote::deposit( "shared faces" );

    // the ring, and the files
    long dims[3] = { S.n[0], S.n[1], S.n[2] };
    dims[req.axis] = S.held; dims[req.u] = req.nu; dims[req.v] = req.nv;
    S.stride[2] = 1; S.stride[1] = size_t( dims[2] ); S.stride[0] = size_t( dims[1] ) * size_t( dims[2] );
    size_t const cells = size_t( dims[0] ) * S.stride[0];
    S.mass.assign( cells, 0 );
    S.volume.assign( cells, 0 );
    S.bits.assign( cells, 0 );
    std::string const *const files[3] = { &req.density, &req.streams, &req.caustic };
    for (int f = 0; f < 3; ++f)
    {
        if ( files[f]->empty() ) continue;
        S.fd[f] = ::open( files[f]->c_str(), O_RDWR | O_CLOEXEC );
        if ( S.fd[f] < 0 ) throwError( "'--ps-stack': cannot open '", *files[f], "': ", std::strerror( errno ), "." );
    }
    double const setup = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    for (auto const &r : req.slices)
    {
        S.sweep( r.first + req.first, r.second + req.first, planes );
        if ( not S.refused.empty() ) return refuse( S.refused );
    }
    double const wall = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    char line[400];
    std::snprintf( line, sizeof line, " the sweep took %.1f s (setup %.1f s): tessellations %.1f, deposits %.1f, writing %.1f, waiting %.1f thread-seconds; "
                   "%.4g tetrahedra in %zu blocks; tessellations in memory at most %.2f GB.\n",
                   wall, setup, S.tessSec, S.depositSec, S.writeSec, S.waitSec, double( S.nTets ), S.nPieces, S.peakBytes / gb::kMemory );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << MESSAGE::Flush;
    // the partitions' own tetrahedra fill the period once (their Lagrangian volumes), where the sweep took them all
    if ( req.slices.size() == 1 and req.slices[0].second - req.slices[0].first == S.n[req.axis] and S.aside == 0 )
    {
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
    return 0;
}
#endif
