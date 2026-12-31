// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: '--ps-stack', the exact
// cell averages of a STACK of the grid's planes for 'lamina stack', in one sweep of the box along the stack's axis.
//
// The grid (4096^3 cells, say) is never in memory: K of its planes are, as fixed-point words. The Lagrangian partitions are
// tessellated in the order of their lowest plane (ps_flat_partition.h), each tetrahedron is cut once (mesh_deposit.h StackDeposit),
// and a plane is written to the stack's files as soon as no tetrahedron that reaches it is left. The sums are integers, so the
// planes do not depend on the number of threads or on who came first. Where the planes do not fit, the rows of the slices are made some
// at a time, in a sweep each: the same bytes, as every sweep cuts the tetrahedra into the blocks of the whole stack. How many rows are made is
// then in a file ('begun'), where the next run of a stack that was stopped finds it.

#if NO_DIM==3

#include "../posix_compat.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#elif defined( __GLIBC__ )
#include <malloc.h>
#endif

#include "ps_plane_output.h"

// What this sweep cannot do is not an error of the run: 'lamina stack' then makes the slices by '--grid-window' runs
static int const PS_STACK_REFUSED = 4;

// The request ('--ps-stack <file>', written by 'lamina stack'): one 'key values' line each
struct PSStackRequest
{
    int axis = 2, u = 0, v = 1;                 // the grid's axes: across the slices, along a row, from row to row
    long nu = 0, nv = 0, u0 = 0, v0 = 0;        // the pixels, and the grid cell of the first
    long first = 0;                             // the grid's plane that is slice 0
    std::vector< std::pair<long, long> > slices;   // the slices to make, a .. b - 1 each
    long depth = 0;                             // the stack's slices, made or not (0: up to the last of these)
    std::string density, streams, over, caustic;   // the stack's files (empty: not stored)
    std::string velocity, spread, divergence;   // ... in km/s: the velocity, the root of the dispersion's trace, the velocity's divergence
    std::string begun;                          // (empty: not kept) what a run that was stopped has of the slices it was at
    double expansion = 1.;                      // 1 / (1 + z): times its root the snapshot's velocities are peculiar km/s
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
            else if ( key == "depth" ) ok = bool( s >> depth ) and depth > 0;
            else if ( key == "expansion" ) ok = bool( s >> expansion ) and expansion > 0.;
            else if ( key == "velocity" ) velocity = rest();
            else if ( key == "dispTrace" ) spread = rest();
            else if ( key == "velDiv" ) divergence = rest();
            else if ( key == "density" ) density = rest();
            else if ( key == "streams" ) streams = rest();
            else if ( key == "over" ) over = rest();
            else if ( key == "caustic" ) caustic = rest();
            else if ( key == "begun" ) begun = rest();
            else if ( key == "cap" ) ok = bool( s >> cap );
            else if ( key == "memory" ) ok = bool( s >> memory );
            else ok = false;
            if ( not ok ) throwError( "'--ps-stack': '", file, "' has a line it cannot use: '" + line + "'." );
        }
        bool const axes = axis >= 0 and u >= 0 and v >= 0 and axis < 3 and u < 3 and v < 3 and axis != u and axis != v and u != v;
        if ( not axes or nu < 1 or nv < 1 or slices.empty() ) throwError( "'--ps-stack': '", file, "' names no stack." );
        for (auto const &r : slices) depth = std::max( depth, r.second );
    }
};
// ... what the log says of its slices, whose rows may come from several sweeps
struct PSStackTold
{
    std::vector<double> sum;
    std::vector<uint32_t> top;
    std::vector<size_t> over;
    explicit PSStackTold(size_t const slices) : sum( slices, 0. ), top( slices, 0 ), over( slices, 0 ) {}
};
// Slices of which the first rows are made, those of whole sweeps; the file 'begun' has them, with what is told of each so far
struct PSStackBegun
{
    long a = 0, b = 0, rows = 0;                // (none: rows = 0)
    void read(PSStackRequest const &req, PSStackTold &told)
    {
        std::ifstream in( req.begun );
        long first, end, there;
        if ( not ( in >> first >> end >> there ) or first < 0 or end > req.depth or there < 1 or there > req.nv ) return;
        PSStackTold was = told;
        for (long k = first; k < end; ++k)
            if ( not ( in >> was.sum[size_t( k )] >> was.top[size_t( k )] >> was.over[size_t( k )] ) ) return;
        for (auto const &r : req.slices)        // (the first of them may be whole by now)
        {
            a = std::max( first, r.first ); b = std::min( end, r.second );
            if ( a >= b ) continue;
            for (long k = a; k < b; ++k) { size_t const i = size_t( k ); told.sum[i] = was.sum[i]; told.top[i] = was.top[i]; told.over[i] = was.over[i]; }
            rows = there;
            return;
        }
    }
    static void write(PSStackRequest const &req, PSStackTold const &told, long const first, long const end, long const there)
    {
        if ( req.begun.empty() ) return;
        std::string const part = req.begun + ".part";
        {
            std::ofstream out( part );
            out << std::setprecision( 17 ) << first << ' ' << end << ' ' << there << '\n';
            for (long k = first; k < end; ++k) out << told.sum[size_t( k )] << ' ' << told.top[size_t( k )] << ' ' << told.over[size_t( k )] << '\n';
            if ( not out.flush() ) return;      // (a stop then costs these rows)
        }
        lamina_rename( part.c_str(), req.begun.c_str() );
    }
};

namespace
{
struct PSStackSweep : PSPlaneSweep
{
    PSStackRequest const &req;
    long const row0, rows;                    // the rows of the slices that this sweep makes
    bool const velocity, spread, divergence;
    std::vector<int64_t> mass, volume;        // the ring: 'held' planes of the pixels, the grid's z fastest
    std::vector<uint16_t> bits;
    // ... of the further fields, as a grid's sweep has them (ps_grid_sweep.cc): the volume times the velocity (3); the mass, the mass times the
    // velocity (3) and twice (6), with 16 further bits; over the cells' lower faces the velocity (9) and the area (3)
    std::unique_ptr< psPlanes::ZeroPages<int64_t> > flow, weight, momentum, second, through, area;
    std::unique_ptr< psPlanes::ZeroPages<uint16_t> > weightLow, momentumLow, secondLow;
    std::vector< std::atomic<unsigned char> > readers;        // per plane: who is through with its faces (its own reader, and that of the plane below)
    double fastest = 0.;                      // the largest velocity component: the unit of these
    double perCell[3];                        // 1 / the cells' sides
    size_t stride[3];                         // of the ring's cells, per grid axis
    double scale = std::ldexp( 1., 36 );      // words per mean cell mass, and per cell volume (densities and stream counts below 2^26, to 1.5e-11)
    std::unique_ptr<meshDeposit::StackDeposit> deposit;

    // the slices' files
    static constexpr int FILES = 6;
    static constexpr size_t BYTES[FILES] = { 4, 2, 1, 12, 4, 4 };      // of a pixel
    int fd[FILES] = { -1, -1, -1, -1, -1, -1 };
    std::atomic<int> fdOver{ -1 };            // opened by the first count beyond the cap
    std::mutex overMutex;
    PSStackTold *told = nullptr;
    bool last = true;                         // of the sweeps over its slices: they are whole then
    static constexpr size_t ROWS = 64;        // (written at a time)

    PSStackSweep(DTFE_State &s, PSStackRequest const &r, long const first, long const count, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : PSPlaneSweep( s, p, g, msg ), req( r ), row0( first ), rows( count ), velocity( not r.velocity.empty() ), spread( not r.spread.empty() ),
          divergence( not r.divergence.empty() )
    {
        weighted = spread;
        faces = divergence;
        blockMost = meshDeposit::blockCells( velocity or spread or divergence, divergence, spread );
        axis = req.axis;
        across[0] = req.u; from[0] = req.u0;
        across[1] = req.v; from[1] = ( req.v0 + row0 ) % n[req.v];
        // (with the faces a window has one more cell along each axis)
        wide[0] = std::min( n[req.u], req.nu + faces );
        wide[1] = std::min( n[req.v], rows + faces );
        entire.a = req.first; entire.b = req.first + req.depth + faces;
        entire.from[0] = req.u0; entire.wide[0] = wide[0];
        entire.from[1] = req.v0; entire.wide[1] = std::min( n[req.v], req.nv + faces );
        for (int d = 0; d < 3; ++d)
            perCell[d] = 1. / double( Real( ( state.options.region[2*d+1] - state.options.region[2*d] ) / Real( state.options.gridSize[size_t(d)] ) ) );
    }
    ~PSStackSweep()
    {
        for (int const f : fd) if ( f >= 0 ) ::close( f );
        if ( fdOver >= 0 ) ::close( fdOver );
    }

    // bytes of a cell of the ring ...
    static double cellBytes(PSStackRequest const &r) { return 18. + 24. * not r.velocity.empty() + 100. * not r.spread.empty() + 96. * not r.divergence.empty(); }
    // ... and of what the threads have beside it: a block each, and the rows that go out
    double threadBytes() const
    {
        double pixel = 0.;
        for (size_t const b : BYTES) pixel += double( b );
        size_t const most = std::min( blockMost, size_t( n[0] ) * size_t( n[1] ) * size_t( n[2] ) );      // (none is larger than the box)
        return double( threads ) * ( meshDeposit::blockBytes( cells().spacing, velocity or divergence, divergence, false, spread, spread, false, most )
                                     + double( G * ROWS ) * double( req.nu ) * ( divergence or spread or velocity ? pixel : 7. ) );
    }

    // the ring and the files
    void room()
    {
        long dims[3];
        dims[axis] = held; dims[across[0]] = wide[0]; dims[across[1]] = wide[1];
        stride[2] = 1; stride[1] = size_t( dims[2] ); stride[0] = size_t( dims[1] ) * size_t( dims[2] );
        size_t const N = size_t( dims[0] ) * stride[0];
        mass.assign( N, 0 );
        volume.assign( N, 0 );
        bits.assign( N, 0 );
        flow.reset( new psPlanes::ZeroPages<int64_t>( velocity ? 3 * N : 0 ) );
        weight.reset( new psPlanes::ZeroPages<int64_t>( spread ? N : 0 ) );
        momentum.reset( new psPlanes::ZeroPages<int64_t>( spread ? 3 * N : 0 ) );
        second.reset( new psPlanes::ZeroPages<int64_t>( spread ? 6 * N : 0 ) );
        weightLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? N : 0 ) );
        momentumLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? 3 * N : 0 ) );
        secondLow.reset( new psPlanes::ZeroPages<uint16_t>( spread ? 6 * N : 0 ) );
        through.reset( new psPlanes::ZeroPages<int64_t>( divergence ? 9 * N : 0 ) );
        area.reset( new psPlanes::ZeroPages<int64_t>( divergence ? 3 * N : 0 ) );
        std::string const *const files[FILES] = { &req.density, &req.streams, &req.caustic, &req.velocity, &req.spread, &req.divergence };
        for (int f = 0; f < FILES; ++f)
        {
            if ( files[f]->empty() ) continue;
            fd[f] = ::open( files[f]->c_str(), O_RDWR | O_CLOEXEC );
            if ( fd[f] < 0 ) throwError( "'--ps-stack': cannot open '", *files[f], "': ", std::strerror( errno ), "." );
        }
    }

    void begin() override
    {
        meshDeposit::Target target;
        target.mass.w = mass.data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume.data(); target.volume.scale = scale;
        target.bits = bits.data();
        target.velocity.w = flow->data(); target.velocity.scale = scale / fastest;
        target.momentum.w = momentum->data(); target.momentum.scale = scale / ( meanMass * fastest ); target.momentum.low = momentumLow->data();
        target.momentumWeight.w = weight->data(); target.momentumWeight.scale = scale / meanMass; target.momentumWeight.low = weightLow->data();
        target.second.w = second->data(); target.second.scale = scale / ( meanMass * fastest * fastest ); target.second.low = secondLow->data();
        for (int d = 0; d < 3; ++d)
        {
            target.faceVelocity[d].w = through->data(); target.faceVelocity[d].scale = scale / fastest;
            target.faceArea[d].w = area->data(); target.faceArea[d].scale = scale;
        }
        if ( faces )
        {
            std::vector< std::atomic<unsigned char> > fresh( size_t( b - a ) );
            readers.swap( fresh );
            readers[0] = 1;                   // (nothing below it)
        }
        deposit.reset( new meshDeposit::StackDeposit( cells(), target, axis, held, a, b, threads, blockMost ) );
    }
    void take(PSFlatPartition &F) override { if ( not ( velocity or spread or divergence ) ) std::vector<float>().swap( F.mesh.v ); }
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

    // cell( k, v, u, ahead ) for so many planes, rows and pixels, along the ring's memory: its fastest axis is the grid's z. 'ahead': how far on
    // the cells are to ask for early (the ring is far larger than the caches, and most walks through it skip)
    template <typename F> void along(size_t const planes, size_t const many, F const &cell) const
    {
        size_t const nu = size_t( req.nu );
        if ( req.axis == 2 )
        {
            size_t const far = 12 * stride[1];
            if ( req.u == 0 ) { for (size_t u = 0; u < nu; ++u) for (size_t v = 0; v < many; ++v) for (size_t k = 0; k < planes; ++k) cell( k, v, u, k == 0 ? far : 0 ); }
            else              { for (size_t v = 0; v < many; ++v) for (size_t u = 0; u < nu; ++u) for (size_t k = 0; k < planes; ++k) cell( k, v, u, k == 0 ? far : 0 ); }
        }
        else if ( req.u == 2 ) { for (size_t k = 0; k < planes; ++k) for (size_t v = 0; v < many; ++v) for (size_t u = 0; u < nu; ++u) cell( k, v, u, 0 ); }
        else                   { for (size_t k = 0; k < planes; ++k) for (size_t u = 0; u < nu; ++u) for (size_t v = 0; v < many; ++v) cell( k, v, u, 0 ); }
    }

    // planes from the ring into the stack's files, and the ring cleared
    void give(int, long const p0, long const count) override
    {
        long const planes = std::min( count, b - faces - p0 );      // (the last one is there for its faces)
        size_t const nu = size_t( req.nu ), nv = size_t( req.nv ), many = size_t( rows );
        std::vector<float> den( size_t( std::max( 0L, planes ) ) * ROWS * nu ), more[3];
        std::vector<uint16_t> str( req.streams.empty() ? 0 : den.size() );
        std::vector<uint8_t> cau( req.caustic.empty() ? 0 : den.size() );
        if ( velocity ) more[0].resize( 3 * den.size() );
        if ( spread ) more[1].resize( den.size() );
        if ( divergence ) more[2].resize( den.size() );
        double sum[G];
        uint32_t top[G];
        for (long k = 0; k < planes; ++k)
        {
            sum[k] = told->sum[size_t( p0 - req.first + k )];
            top[k] = told->top[size_t( p0 - req.first + k )];
        }
        std::vector< std::pair<uint64_t, uint32_t> > over[G];
        double const inv = 1. / scale;
        size_t plane[G];
        for (long k = 0; k < planes; ++k) plane[k] = size_t( ( p0 + k ) % held ) * stride[req.axis];
        for (size_t v0 = 0; planes > 0 and v0 < many; v0 += ROWS)
        {
            size_t const some = std::min( ROWS, many - v0 );
            if ( velocity or spread or divergence ) further( p0, size_t( planes ), v0, some, more );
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
                    if ( long( full ) > req.cap and not req.over.empty() ) over[k].push_back( { ( size_t( row0 ) + v0 + v ) * nu + u, full } );
                }
                if ( not cau.empty() ) cau[o] = uint8_t( bits[c] & 0xFF );
                mass[c] = volume[c] = 0;
                bits[c] = 0;
            };
            along( size_t( planes ), some, cell );
            for (size_t k = 0; k < size_t( planes ); ++k)
            {
                off_t const pixel = off_t( ( size_t( p0 - req.first ) + k ) * nv + size_t( row0 ) + v0 ) * off_t( nu );
                size_t const start = k * ROWS * nu;
                void const *const data[FILES] = { den.data() + start, str.data() + start, cau.data() + start, more[0].data() + 3 * start, more[1].data() + start, more[2].data() + start };
                for (int f = 0; f < FILES; ++f)
                    if ( fd[f] >= 0 ) writeAt( fd[f], data[f], some * nu * BYTES[f], pixel * off_t( BYTES[f] ) );
            }
        }
        // the counts beyond the cap: 12 bytes each, the pixel's number in the stack and the count (python/dtfelib/pointstack.py)
        for (size_t k = 0; long( k ) < planes; ++k)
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
        for (long k = 0; k < planes; ++k)
        {
            size_t const slice = size_t( p0 - req.first + k );
            told->sum[slice] = sum[k]; told->top[slice] = top[k]; told->over[slice] += over[k].size();
        }
        for (long p = p0; p < p0 + count; ++p)
        {
            if ( velocity ) wipe( flow->data(), 3, p );
            if ( spread )
            {
                wipe( weight->data(), 1, p ); wipe( momentum->data(), 3, p ); wipe( second->data(), 6, p );
                wipe( weightLow->data(), 1, p ); wipe( momentumLow->data(), 3, p ); wipe( secondLow->data(), 6, p );
            }
            if ( not faces ) continue;
            wipe( mass.data(), 1, p ); wipe( volume.data(), 1, p ); wipe( bits.data(), 1, p );      // (the window's further cells)
            read( p );
            if ( p + 1 < b ) read( p + 1 );
        }
    }

    // the further fields of rows v0 .. v0 + some - 1 of the slices of planes p0 .., as the output files of a grid of them and then as the stack has
    // them: the velocity, the root of the dispersion's trace, the divergence of the mean flow (ps_grid_sweep.cc handOut)
    void further(long const p0, size_t const planes, size_t const v0, size_t const some, std::vector<float> (&more)[3]) const
    {
        size_t const nu = size_t( req.nu );
        double const inv = 1. / scale, invFlow = inv * fastest;
        Real const half = Real( float( std::pow( req.expansion, 0.5 ) ) ), full = Real( float( req.expansion ) );
        size_t plane[G], above[G];
        for (size_t k = 0; k < planes; ++k)
        {
            plane[k] = size_t( ( p0 + long( k ) ) % held ) * stride[axis];
            above[k] = size_t( ( p0 + long( k ) + 1 ) % held ) * stride[axis];
        }
        auto const number = [](psPlanes::ZeroPages<int64_t> const &words, psPlanes::ZeroPages<uint16_t> const &low, size_t const i)
        { return double( words.data()[i] ) + double( low.data()[i] ) / 65536.; };
        along( planes, some, [&](size_t const k, size_t const v, size_t const u, size_t)
        {
            size_t const at = ( v0 + v ) * stride[req.v] + u * stride[req.u], c = plane[k] + at, o = ( k * ROWS + v ) * nu + u;
            double const cellVolume = double( volume[c] ) * inv, vol = cellVolume >= 1e-9 ? cellVolume : 0.;
            if ( velocity )
                for (size_t m = 0; m < 3; ++m)
                    more[0][3*o+m] = float( ( vol > 0. ? Real( double( flow->data()[3*c+m] ) * invFlow / vol ) : Real( 0. ) ) * half );
            if ( spread )
            {
                bool const any = double( mass[c] ) * inv >= 1e-12;
                double dM[3], dS[6];
                for (size_t m = 0; m < 3; ++m) dM[m] = any ? number( *momentum, *momentumLow, 3*c+m ) * invFlow : 0.;
                for (size_t m = 0; m < 6; ++m) dS[m] = number( *second, *secondLow, 6*c+m ) * invFlow * fastest;
                Pvector<Real,noDispComp> const s = psPlanes::dispersionOf( any ? number( *weight, *weightLow, c ) * inv : 0., dM, dS, true );
                more[1][o] = float( std::sqrt( std::max( s[0] + s[3] + s[5], Real( 0. ) ) * full ) );
            }
            if ( not divergence ) return;
            Real own[3] = { Real( 0. ), Real( 0. ), Real( 0. ) };
            for (size_t d = 0; vol > 0. and d < 3; ++d)
            {   // (the cell whose lower face is this one's upper one)
                size_t const next = int( d ) == axis ? above[k] + at
                                    : int( d ) == req.u ? c + ( long( u ) + 1 < wide[0] ? stride[d] : stride[d] - size_t( wide[0] ) * stride[d] )
                                                        : c + ( long( v0 + v ) + 1 < wide[1] ? stride[d] : stride[d] - size_t( wide[1] ) * stride[d] );
                double const lo = double( through->data()[9*c+4*d] ) * invFlow, hi = double( through->data()[9*next+4*d] ) * invFlow;
                double const nLo = double( area->data()[3*c+d] ) * inv, nUp = double( area->data()[3*next+d] ) * inv;
                if ( nLo > 1e-9 and nUp > 1e-9 ) own[d] = Real( hi * ( perCell[d] / nUp ) - lo * ( perCell[d] / nLo ) );
            }
            more[2][o] = float( ( ( own[0] + own[1] ) + own[2] ) * half );
        } );
    }

    // plane p of one of the ring's sums zero again
    template <typename T> void wipe(T *const of, size_t const words, long const p) const
    {
        int const o = std::max( across[0], across[1] ), far = std::min( across[0], across[1] );      // (the memory's faster one of the two)
        size_t const nearCells = size_t( o == across[0] ? wide[0] : wide[1] ), farCells = size_t( o == across[0] ? wide[1] : wide[0] );
        for (size_t i = 0; i < farCells; ++i)
        {
            T *const row = of + words * ( size_t( p % held ) * stride[axis] + i * stride[far] );
            if ( stride[o] == 1 ) { std::memset( static_cast<void*>( row ), 0, words * nearCells * sizeof( T ) ); continue; }
            for (size_t j = 0; j < nearCells; ++j) for (size_t w = 0; w < words; ++w) row[words * j * stride[o] + w] = T( 0 );
        }
    }
    // one of the two that read the faces below plane p's cells is through with them; after the last one they are zero again
    void read(long const p)
    {
        if ( readers[size_t( p - a )].fetch_add( 1, std::memory_order_acq_rel ) == 0 ) return;
        wipe( through->data(), 9, p );
        wipe( area->data(), 3, p );
    }

    bool outgrown() const override { return deposit->full(); }
    void given(long const p0, long const planes) override
    {
        if ( not last ) return;               // (the rest of these slices is to come)
        double const each = double( req.nu ) * double( req.nv );
        for (long p = p0; p < std::min( p0 + planes, b - faces ); ++p)   // 'lamina stack' reads these lines
        {
            size_t const k = size_t( p - req.first );
            std::printf( "PS-DTFE stack: slice %zu mean %.9g streams %u over %zu\n", k, told->sum[k] / each, told->top[k], told->over[k] );
        }
        std::fflush( stdout );
    }

    // the rows made so far on the disk, before a file says that they are there
    void flush() const { for (int const f : fd) if ( f >= 0 ) ::fsync( f ); if ( fdOver >= 0 ) ::fsync( fdOver ); }
};
} // namespace

// Memory that a sweep has freed goes back to the system: the next one takes its own in other pieces
static void psStackGiveBack()
{
#ifdef __APPLE__
    malloc_zone_pressure_relief( nullptr, 0 );
#elif defined( __GLIBC__ )
    malloc_trim( 0 );
#endif
}

// Says that the run cannot make the stack; returns the program's exit status
static int psStackRefuse(std::string const &why)
{
    std::printf( "PS-DTFE stack: refused: %s\n", why.c_str() );
    std::fflush( stdout );
    return PS_STACK_REFUSED;
}

/* The run. Returns the program's exit status. 'planOnly': only what one sweep of it takes, of the particles of 'sample' or of a number of them
   (the options'), and the budget for it */
static int psStackRun(DTFE_State &state, User_options &userOptions, Box &lagBoxGlobal, bool const periodicCopies, PSMemoryPlan *const planOnly = nullptr,
                      std::vector<Particle_data> const *const sample = nullptr)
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
    auto const refuse = [&](std::string const &text) { return planOnly ? PS_STACK_REFUSED : psStackRefuse( text ); };
    if ( not periodicCopies ) return refuse( "the box is not periodic in its initial positions" );
    if ( std::string const against = psFlatRefuses( state.options ); not against.empty() ) return refuse( against );
    Field const &asked = userOptions.aField;
    if ( ( not req.velocity.empty() and not asked.velocity ) or ( not req.spread.empty() and not asked.velocity_dispersion ) or ( not req.divergence.empty() and not asked.velocity_divergence ) )
        throwError( "'--ps-stack': '", userOptions.psStackFile, "' asks for the velocity, the dispersion or the divergence, which '--field' must name too ('velocity_a', "
                    "'dispersion_a', 'divergence_a')." );
    state.options.aField.deselectVelocity();  // (of the partitions' tessellations: they need no bounds of a pass's sums)
    if ( state.particles.empty() and not planOnly and not state.options.psParticleStore ) return refuse( "there are no particles" );

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    int threads = dtfeOmpMax();
    bool const onDisk = state.options.psParticleStore != nullptr;
    if ( not onDisk and not planOnly )
    {
        bins.build( state.particles, plan, threads );
        std::string stays;
        if ( not bins.on ) return refuse( psTooMany( userOptions, state.particles.size(), stays ) );
    }

    // THE MEMORY: the particles and their bins, the tessellations at work and in waiting, and for the rest planes: of whole slices, or of some of
    // their rows at a time, in a sweep each (at most 64: each goes through most of the box again), by as many threads as finish first: each
    // has a tessellation and a block of its own, so that fewer leave the room for more rows
    std::string why;
    double const budget = req.memory > 0. ? req.memory : autoTuneBudget( autoTunePhysicalRAM(), why );
    long const G = PSStackSweep::G, faces = not req.divergence.empty();
    long most = 0;                            // the slices of a sweep
    size_t slices = 0;
    for (auto const &r : req.slices) { most = std::max( most, r.second - r.first ); slices += size_t( r.second - r.first ); }
    double const cellBytes = PSStackSweep::cellBytes( req );
    int const planesAsked = Env::integer( "LAMINA_STACK_PLANES", 0 );
    long const force = planesAsked >= 16 ? std::max( ( planesAsked + G - 1 ) / G * G, faces ? 24L : 16L ) : 0;
    long const full = force ? force : std::min( 96L, std::max( ( most + faces + G - 1 ) / G * G, faces ? 16L : 8L ) );
    struct Way { int threads = 0; long held = 0, fit = 0; double need = 0., base = 0., cost = 0.; } way;     // ('fit': the rows that fit at a time)
    double row = 0., fastest = 0., padding[3];
    {
        PSStackSweep S( state, req, 0, req.nv, plan, bins, message );
        S.sample = sample;
        std::copy( S.padding, S.padding + 3, padding );
        if ( onDisk or planOnly )             // (the disk holds each partition's surroundings: no more of them than it takes)
            for (int d = 0; d < 3; ++d) plan.lagPadding[d] = std::min( plan.lagPadding[d], Real( 5. * S.spacing ) );
        if ( not ( why = S.unfit() ).empty() ) return refuse( why );
        if ( not onDisk and not planOnly )
        {
            PSPlaneSweep::Checked const all = S.check();
            if ( not all.fault.empty() ) return refuse( all.fault );
            fastest = all.fastest;
        }
        if ( req.nu > S.n[req.u] or req.nv > S.n[req.v] ) throwError( "'--ps-stack': a slice wider than the grid." );
        S.a = req.first + req.slices.front().first; S.b = req.first + req.slices.back().second + faces;
        S.listTasks( S.reach() );
        row = cellBytes * double( S.wide[0] ) * double( full );
        for (S.threads = threads; S.threads > 0; --S.threads)
        {
            Way w;
            w.threads = S.threads;
            S.beside = S.threadBytes();
            w.base = S.planMemory( budget, 0., full, full ) - S.keepBytes;
            w.need = S.planMemory( budget, cellBytes * double( S.wide[0] * S.wide[1] ), full, std::min( full, 32L ) );
            w.held = S.held;
            w.fit = std::max( 0L, long( std::floor( ( budget - w.base ) / row ) ) - faces );
            long const sweeps = planOnly or force or w.need <= budget ? 1 : w.fit * 64 < req.nv ? 0 : ( req.nv + w.fit - 1 ) / w.fit;
            // (what each sweep does again, and what is done once whatever their number: 1 to 20 times as much, by fields and pixels)
            w.cost = sweeps ? ( double( sweeps ) + 8. ) / double( w.threads ) : std::numeric_limits<double>::infinity();
            if ( way.threads == 0 or w.cost < way.cost or ( std::isinf( way.cost ) and w.threads == 1 ) ) way = w;
            if ( sweeps == 1 ) break;
        }
    }
    threads = way.threads;
    double need = way.need;
    long held = way.held;
    if ( planOnly ) { planOnly->predicted = need; planOnly->budget = budget; return 0; }
    long rows = req.nv;
    if ( need > budget and not force )
    {
        held = full;
        if ( std::isinf( way.cost ) )
        {
            std::ostringstream text;
            text << std::setprecision( 3 ) << "one sweep would take " << need / gb::kMemory << " GB of the " << budget / gb::kMemory << " GB it may, and ";
            if ( way.fit < 1 ) text << "not one row of the slices fits beside the " << way.base / gb::kMemory << " GB of the tessellations" << ( onDisk ? "" : " and the particles" );
            else text << "only " << way.fit << " of a slice's " << req.nv << " rows fit at a time";
            return refuse( text.str() );
        }
        long const sweeps = ( req.nv + way.fit - 1 ) / way.fit;
        rows = ( req.nv + sweeps - 1 ) / sweeps;
        need = way.base + row * double( rows + faces );
    }
    // (what a block may span decides the last digits: the same with all the planes at hand)
    long const tall = not force and held >= most + faces ? 72 : std::min( std::max( held / 2, held - 24 ), faces ? held - 16 : held );
    if ( onDisk ) need = std::max( need, state.options.psParticleStore->openPeak + state.options.psParticleStore->coarseBytes() );
    runProgressSetPredicted( need );

    // the sweeps: a part of the slices at a time where each takes several. The first goes on where a run that was stopped has left it
    PSStackTold told( size_t( req.depth ) );
    PSStackBegun begun;
    begun.read( req, told );
    struct Part { long a, b, row, from; };       // ('from': its first slice still to be made)
    std::vector<Part> parts;
    long const chunk = rows < req.nv ? std::max( held, 8 * long( state.options.gridSize[size_t(req.axis)] ) / long( plan.grid[req.axis] ) ) : most;
    for (auto const &r : req.slices)
        for (long s = r.first, end; s < r.second; s = end)
        {
            bool const on = begun.rows > 0 and s == begun.a;
            end = on ? begun.b : std::min( s + chunk, begun.rows > 0 and s < begun.a and begun.a < r.second ? begun.a : r.second );
            for (long row = on ? begun.rows : 0; row < req.nv; row += rows) parts.push_back( Part{ s, end, row, s } );
        }

    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " a stack of " << slices << " slices of " << req.nu << " x " << req.nv << " pixels in "
            << ( rows < req.nv ? std::to_string( parts.size() ) + " sweeps, of " + std::to_string( rows ) + " rows each" : std::string( "one sweep" ) ) << ": " << held << " planes held ("
            << cellBytes * double( req.nu ) * double( rows ) * double( held ) / gb::kMemory << " GB), blocks of at most " << tall << ", "
            << plan.total << " partitions, " << threads << " threads; about " << need / gb::kMemory << " GB of " << budget / gb::kMemory << " GB.\n";
    if ( begun.rows > 0 ) message << "   " << begun.rows << " rows of slices " << begun.a << " to " << begun.b - 1 << " are there from a run that was stopped.\n";
    message << MESSAGE::Flush;

    engineNote::deposit( "shared faces" );

    double tess = 0., deposits = 0., writes = 0., waits = 0., peak = 0., tets = 0., setup = 0.;
    size_t blocks = 0;
    std::vector<size_t> merged;               // of each partition, in all sweeps
    std::string mergedLine;
    int unit = 0;                             // the sums count 2^-36 of a mean cell's mass and volume, or by so many powers of 2 more
    for (size_t i = 0, sweeps = 0; i < parts.size(); )
    {
        Part &P = parts[i];
        if ( sweeps > 0 ) psStackGiveBack();
        if ( onDisk and sweeps > 0 )          // (the store's files are split for the sweep before, or used up)
        {
            state.options.psParticleStore.reset();
            if ( not psReopenStore( userOptions ) ) return refuse( "the disk has no more room for the particles" );
            state.options.psParticleStore = userOptions.psParticleStore;
        }
        PSStackSweep S( state, req, P.row, std::min( rows, req.nv - P.row ), plan, bins, message );
        S.told = &told;
        S.last = P.row + rows >= req.nv;
        S.threads = threads;
        S.a = req.first + P.from; S.b = req.first + P.b + faces;
        S.scale = std::ldexp( 1., 36 - unit );
        std::copy( padding, padding + 3, S.padding );
        S.beside = S.threadBytes();
        auto const planes = S.reach();
        S.listTasks( planes );
        S.planMemory( budget, cellBytes * double( S.wide[0] * S.wide[1] ), held, held );
        if ( onDisk ) state.options.psParticleStore->forgetCoarse();
        S.tall = tall;
        S.fastest = fastest;
        if ( onDisk )
        {
            if ( not S.splitStore( {}, userOptions.verboseLevel, why ) ) return refuse( why );
            S.fastest = S.store->fastest;
            if ( not S.store->bad.empty() ) return refuse( S.store->bad );
        }
        if ( not ( S.fastest > 0. ) ) S.fastest = 1.;
        S.room();
        if ( sweeps++ == 0 ) setup = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
        S.sweep( S.a, S.b, planes );
        tess += S.tessSec; deposits += S.depositSec; writes += S.writeSec; waits += S.waitSec; tets += double( S.nTets ); blocks += S.nPieces;
        peak = std::max( peak, S.peakBytes );
        mergedLine = S.mergedLine( merged );
        merged.resize( S.nMerged.size(), 0 );
        for (size_t pi = 0; pi < merged.size(); ++pi) merged[pi] = std::max( merged[pi], S.nMerged[pi] );
        if ( not S.refused.empty() )
        {   // (the slices that have gone out are right: the others once more, with sums in coarser units)
            if ( S.refused != S.OUTGROWN or S.coarser( unit ) > S.COARSEST ) return refuse( S.refused );
            unit = S.coarser( unit );
            P.from += S.nextWrite * G;
            MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) ) << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " " << S.refused << psCoarserText( unit ) << ".\n" << MESSAGE::Flush;
            continue;
        }
        ++i;
        if ( not S.last )
        {
            S.flush();
            PSStackBegun::write( req, told, P.a, P.b, P.row + S.rows );
        }
        if ( rows < req.nv )                  // 'lamina stack' reads this line
        {
            std::printf( "PS-DTFE stack: sweep %zu of %zu\n", i, parts.size() );
            std::fflush( stdout );
        }
        // the partitions' own tetrahedra fill the period once (their Lagrangian volumes), where the sweep took them all
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( P.b - P.from == S.n[req.axis] and S.aside == 0 and not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
    double const wall = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    char line[400];
    std::snprintf( line, sizeof line, " the sweep took %.1f s (setup %.1f s): tessellations %.1f, deposits %.1f, writing %.1f, waiting %.1f thread-seconds; "
                   "%.4g tetrahedra in %zu blocks; tessellations in memory at most %.2f GB.\n",
                   wall, setup, tess, deposits, writes, waits, tets, blocks, peak / gb::kMemory );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << mergedLine << MESSAGE::Flush;
    return 0;
}

// What one sweep of this run's stack takes with its N particles in memory, and what it may: from the headers, and from a sample of the particles
static bool psStackPlan(User_options const &userOptions, size_t const N, std::vector<Particle_data> const *const sample, PSMemoryPlan &plan)
{
    User_options o = userOptions;
    o.verboseLevel = 0;
    o.tunePlanOnly = true;
    o.psPresetN = N;
    if ( o.averageDensity < Real(0.) ) o.averageDensity = Real(1.);   // (not known yet, and not the plan's)
    std::vector<Particle_data> none;
    std::vector<Sample_point> noSamples;
    DTFE_State state = DTFE_setup( &none, noSamples, o );
    Box box = state.options.boxCoordinates;
    plan = PSMemoryPlan();
    plan.partitions = 8;                      // (many, one after another)
    return psStackRun( state, o, box, true, &plan, sample ) == 0;
}
#endif
