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
#include <condition_variable>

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

// The partitions per axis of a sweep over N particles: some 72 particles a side, a second or two of tessellation each
static size_t psStackPartitions(size_t const N)
{
    int const asked = Env::integer( "LAMINA_STACK_PARTITIONS", 0 );
    return asked > 0 ? size_t( asked ) : size_t( std::max( 2L, std::lround( std::cbrt( double( N ) ) / 72. ) ) );
}

namespace
{
struct PSStackSweep
{
    // one partition's tessellation while blocks of it wait, and the periods between its planes and the grid's
    struct Part
    {
        std::shared_ptr<PSFlatPartition> F;
        std::vector<meshDeposit::SweepBlock> blocks;
        double bytes = 0.;
    };
    struct Task                               // a partition in one of its periods: its planes, in the sweep's
    {
        int pi;
        long shift, lo, hi;
    };
    struct Piece                              // a block in one of its periods
    {
        long hi;
        uint32_t block;
        long shift;
        std::shared_ptr<Part> part;
        bool operator<(Piece const &o) const { return hi > o.hi; }   // (heaps: the one that ends first on top)
    };

    DTFE_State &state;
    PSStackRequest const &req;
    PSPartitionPlan &plan;
    PSLagrangianBins const &bins;
    MESSAGE::Message &message;
    int threads;
    double spacing, meanMass;                 // the particles' mean spacing; the mean mass of a cell
    long n[3];                                // the grid

    static constexpr long G = 8;              // planes written at a time
    long held = 64, tall = 48;                // K; and the most planes a block may span

    std::vector<int64_t> mass, volume;        // the ring: 'held' planes of the pixels, the grid's z fastest
    std::vector<uint16_t> bits;
    size_t stride[3];                         // of the ring's cells, per grid axis
    double scale;                             // words per mean cell mass, and per cell volume
    std::unique_ptr<meshDeposit::StackDeposit> deposit;

    // the slices' files
    int fd[3] = { -1, -1, -1 };
    std::atomic<int> fdOver{ -1 };            // opened by the first count beyond the cap
    std::mutex overMutex;

    // shared, under 'm'
    std::mutex m;
    std::condition_variable wake;
    std::exception_ptr failed;
    std::string refused;                      // why the sweep cannot be done at all
    std::vector<Task> tasks;
    size_t nextTask = 0;
    std::vector<int> left;                    // per partition: its tasks not begun
    std::vector< std::shared_ptr<Part> > kept;   // ... its tessellation, where a later period needs it again and there is room
    long a = 0, b = 0;                        // the sweep's planes
    std::vector< std::vector<Piece> > queue;  // per group of G planes: the pieces that begin in it, a heap
    std::vector<long> open;                   // ... pieces not yet deposited, and tasks not yet cut to pieces
    std::vector<char> written;
    long doneGroups = 0, base = 0;            // groups with nothing open before them; the first plane in the ring
    long nextWrite = 0;
    int writing = 0, cutting = 0;
    double liveBytes = 0., peakBytes = 0., roomBytes = 0.;
    double tessSec = 0., depositSec = 0., writeSec = 0., waitSec = 0., volumeSum = 0.;
    size_t nTets = 0, nPieces = 0, slicesDone = 0, slicesAll = 0;
    std::chrono::steady_clock::time_point begun = std::chrono::steady_clock::now();

    long groups() const { return ( b - a + G - 1 ) / G; }
    long groupOf(long const plane) const { return ( std::max( plane, a ) - a ) / G; }
    static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    PSStackSweep(DTFE_State &s, PSStackRequest const &r, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg)
        : state( s ), req( r ), plan( p ), bins( g ), message( msg ) {}
    ~PSStackSweep()
    {
        for (int const f : fd) if ( f >= 0 ) ::close( f );
        if ( fdOver >= 0 ) ::close( fdOver );
    }

    // the planes each partition's tetrahedra reach, from the particles of its padded box
    std::vector< std::pair<double, double> > reach()
    {
        int const ax = req.axis;
        size_t const nc = bins.start32.size() - 1;
        double const lo = double( state.options.region[2*ax] ), dx = double( Real( ( state.options.region[2*ax+1] - state.options.region[2*ax] )
                                                                                   / state.options.gridSize[size_t(ax)] ) );
        std::vector<float> low( nc, 1e30f ), high( nc, -1e30f );
        parallelRanges( nc, threads, [&](size_t const c0, size_t const c1)
        {
            for (size_t c = c0; c < c1; ++c)
                for (size_t k = bins.start32[c]; k < bins.start32[c+1]; ++k)
                {
                    Particle_data const &P = state.particles[bins.index[k]];
                    double const q = double( P.lagPos[ax] ), L = bins.length[ax];
                    double p = double( P.pos[ax] );
                    p += L * ( std::nearbyint( ( q - p ) / L ) - double( bins.periods( ax, q ) ) );
                    float const x = float( ( p - lo ) / dx );
                    low[c] = std::min( low[c], x );
                    high[c] = std::max( high[c], x );
                }
        } );
        std::vector< std::pair<double, double> > out( size_t( plan.total ), { 1e30, -1e30 } );
        for (int pi = 0; pi < plan.total; ++pi)
        {
            Box region, padded;
            plan.regions( pi, region, padded );
            std::vector< std::pair<long, long> > cells[3];
            for (int d = 0; d < 3; ++d)
            {
                double const pad = std::min( 5. * spacing, double( plan.lagPadding[d] ) );   // (psFlatPartition begins with 3)
                long const i0 = long( std::floor( ( double( region[2*d] ) - pad - bins.base[d] ) / bins.width[d] ) );
                long const i1 = long( std::floor( ( double( region[2*d+1] ) + pad - bins.base[d] ) / bins.width[d] ) );
                for (long i = i0; i <= i1; ++i)
                {
                    long const k = i >= 0 ? i / bins.cells[d] : -( ( bins.cells[d] - 1 - i ) / bins.cells[d] );
                    cells[d].push_back( { i - k * bins.cells[d], k } );
                }
            }
            for (auto const &x : cells[0]) for (auto const &y : cells[1]) for (auto const &z : cells[2])
            {
                size_t const c = ( size_t( x.first ) * size_t( bins.cells[1] ) + size_t( y.first ) ) * size_t( bins.cells[2] ) + size_t( z.first );
                double const move = double( ax == 0 ? x.second : ax == 1 ? y.second : z.second ) * double( n[ax] );
                if ( low[c] > high[c] ) continue;
                out[size_t(pi)].first = std::min( out[size_t(pi)].first, double( low[c] ) + move );
                out[size_t(pi)].second = std::max( out[size_t(pi)].second, double( high[c] ) + move );
            }
        }
        return out;
    }

    // the tasks of the planes a .. b - 1, by their lowest one
    void listTasks(std::vector< std::pair<double, double> > const &planes)
    {
        tasks.clear();
        left.assign( planes.size(), 0 );
        long const N = n[req.axis];
        for (size_t pi = 0; pi < planes.size(); ++pi)
        {
            if ( planes[pi].first > planes[pi].second ) continue;
            long const lo = long( std::floor( planes[pi].first ) ) - 1, hi = long( std::floor( planes[pi].second ) ) + 1;
            for (long k = -4; k <= 4; ++k)
                if ( hi + k * N >= a and lo + k * N < b )
                {
                    tasks.push_back( Task{ int( pi ), k * N, lo + k * N, hi + k * N } );
                    ++left[pi];
                }
        }
        std::sort( tasks.begin(), tasks.end(), [](Task const &x, Task const &y) { return x.lo != y.lo ? x.lo < y.lo : x.pi != y.pi ? x.pi < y.pi : x.shift < y.shift; } );
    }

    // the most a layer of tessellations takes at once, in particles: the tasks that reach a window of the ring
    double liveParticles() const
    {
        double most = 0.;
        double const each = double( state.particles.size() ) / double( plan.total );
        for (Task const &t : tasks)
        {
            size_t k = 0;
            for (Task const &o : tasks) k += o.lo <= t.lo + held and o.hi >= t.lo;
            most = std::max( most, double( k ) * each );
        }
        return most;
    }

    bool inWindow(meshDeposit::SweepBlock const &B, int const d, long const from, long const count) const
    {
        if ( count >= n[d] or B.cells[d] >= n[d] ) return true;
        long const c = ( ( B.first[d] - from ) % n[d] + n[d] ) % n[d];   // (the block's first cell, from the window's)
        return c < count or c + B.cells[d] > n[d];
    }

    // One partition tessellated (or taken from 'kept') and cut to blocks. Null: refused
    std::shared_ptr<Part> tessellate(int const pi)
    {
        std::shared_ptr<Part> P( new Part );
        User_options opt = state.options;
        Box region, padded;
        plan.regions( pi, region, padded );
        opt.lagrangianRegion = region;
        opt.psSuppressGridStats = opt.psDeferNormalization = opt.psUseSubgrid = true;
        opt.verboseLevel = 0;
        std::string why;
        int tries = 0;
        P->F = psFlatPartition( state.particles, bins, plan, pi, spacing, opt, why, tries );
        if ( not P->F ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = why; return nullptr; }
        PSFlatPartition &F = *P->F;
        if ( not F.left.empty() ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = "tetrahedra half a box long or without volume"; return nullptr; }
        // of the partition only the mesh is needed from here on
        for (auto *const v : { &F.lag, &F.pos }) std::vector<double>().swap( *v );
        for (auto *const v : { &F.vel, &F.weight, &F.mesh.v }) std::vector<float>().swap( *v );
        std::vector<int32_t>().swap( F.degree );
        for (int d = 0; d < 3; ++d) std::vector<int32_t>().swap( F.touched[d] );
        meshDeposit::Grid grid = cells();
        meshDeposit::halveTall( F.mesh, req.axis, tall );
        meshDeposit::sweepBlocks( F.mesh, grid, req.axis, tall, P->blocks );
        std::vector<float>().swap( F.mesh.q );
        meshDeposit::Mesh const &M = F.mesh;
        P->bytes = double( M.x.capacity() + M.mass.capacity() ) * 8. + double( M.tet.capacity() ) * 4. + double( M.bits.capacity() ) * 2.
                   + double( P->blocks.capacity() * sizeof( meshDeposit::SweepBlock ) );
        return P;
    }

    meshDeposit::Grid cells() const
    {
        meshDeposit::Grid g;
        for (int d = 0; d < 3; ++d) { g.n[d] = n[d]; g.origin[d] = 0; g.dims[d] = n[d]; }
        g.origin[req.u] = req.u0; g.dims[req.u] = req.nu;
        g.origin[req.v] = req.v0; g.dims[req.v] = req.nv;
        g.dims[req.axis] = held;
        g.periodic = true;
        double cell = 1.;
        for (int d = 0; d < 3; ++d) cell *= double( Real( ( state.options.region[2*d+1] - state.options.region[2*d] ) / state.options.gridSize[size_t(d)] ) );
        g.spacing = spacing / std::cbrt( cell );
        g.mean = meanMass;
        return g;
    }

    // ---- the jobs. Each takes the lock held, gives it up while it works, and holds it again at its end

    void cutTask(std::unique_lock<std::mutex> &lock)
    {
        Task const T = tasks[nextTask++];
        --left[size_t(T.pi)];
        ++cutting;
        std::shared_ptr<Part> P = kept[size_t(T.pi)];
        kept[size_t(T.pi)].reset();
        bool const again = bool( P );
        lock.unlock();
        double const t0 = now();
        if ( not again ) P = tessellate( T.pi );
        std::vector< std::pair<long, Piece> > pieces;
        if ( P )
            for (size_t k = 0; k < P->blocks.size(); ++k)
            {
                meshDeposit::SweepBlock const &B = P->blocks[k];
                long const lo = B.first[req.axis] + T.shift, hi = lo + B.cells[req.axis] - 1;
                if ( hi < a or lo >= b or not inWindow( B, req.u, req.u0, req.nu ) or not inWindow( B, req.v, req.v0, req.nv ) ) continue;
                Piece q;
                q.hi = std::min( hi, b - 1 );
                q.block = uint32_t( k );
                q.shift = T.shift;
                q.part = P;
                pieces.push_back( { groupOf( lo ), std::move( q ) } );
            }
        double const t1 = now();
        lock.lock();
        tessSec += t1 - t0;
        --cutting;
        if ( not P ) return;
        if ( not again )
        {
            nTets += P->F->mesh.tets();
            if ( T.shift == tasks[firstTask( T.pi )].shift ) volumeSum += P->F->lagVolume;
            liveBytes += P->bytes;
            peakBytes = std::max( peakBytes, liveBytes );
            // (counted as gone when the last piece lets go of it)
            Part *const raw = P.get();
            P = std::shared_ptr<Part>( raw, [this, own = P](Part *) mutable { released( own ); } );
            for (auto &q : pieces) q.second.part = P;
        }
        if ( left[size_t(T.pi)] > 0 and liveBytes < roomBytes ) kept[size_t(T.pi)] = P;
        nPieces += pieces.size();
        long const from = groupOf( T.lo );
        for (auto &q : pieces)
        {
            if ( q.first < doneGroups or q.first < from )
                throwError( "internal: a tetrahedron of partition ", T.pi, " reaches a plane its particles do not (please report this run's command)." );
            ++open[size_t(q.first)];
            queue[size_t(q.first)].push_back( std::move( q.second ) );
            std::push_heap( queue[size_t(q.first)].begin(), queue[size_t(q.first)].end() );
        }
        --open[size_t(from)];
        advance();
    }
    size_t firstTask(int const pi) const
    {
        for (size_t k = 0; k < tasks.size(); ++k) if ( tasks[k].pi == pi ) return k;
        return 0;
    }
    // (the last holder of a partition's tessellation lets go: always with the lock held)
    void released(std::shared_ptr<Part> &P) { liveBytes -= P->bytes; P.reset(); }

    // groups whose every piece is deposited; planes whose groups are written
    void advance()
    {
        while ( doneGroups < groups() and open[size_t(doneGroups)] == 0 ) ++doneGroups;
        long g = ( base - a ) / G;
        while ( g < groups() and written[size_t(g)] ) ++g;
        base = a + g * G;
        wake.notify_all();
    }

    // the first group with a piece whose planes are all in the ring, or -1
    long depositable()
    {
        long const g0 = ( base - a ) / G, g1 = std::min( groups(), g0 + held / G );
        for (long g = g0; g < g1; ++g)
            if ( not queue[size_t(g)].empty() and queue[size_t(g)].front().hi < base + held ) return g;
        return -1;
    }

    void depositSome(std::unique_lock<std::mutex> &lock, int const thread, long const g)
    {
        std::vector<Piece> &q = queue[size_t(g)], mine;
        while ( mine.size() < 24 and not q.empty() and q.front().hi < base + held )
        {
            std::pop_heap( q.begin(), q.end() );
            mine.push_back( std::move( q.back() ) );
            q.pop_back();
        }
        lock.unlock();
        double const t0 = now();
        // (one partition's blocks after one another, in their order)
        std::sort( mine.begin(), mine.end(), [](Piece const &x, Piece const &y) { return x.part != y.part ? x.part < y.part : x.block < y.block; } );
        for (Piece const &p : mine)
            deposit->block( thread, p.part->F->mesh, p.part->blocks[p.block], p.shift );
        double const t1 = now();
        lock.lock();
        depositSec += t1 - t0;
        open[size_t(g)] -= long( mine.size() );
        mine.clear();                         // (with the lock held: 'released')
        if ( open[size_t(g)] == 0 ) advance();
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

    // group g's planes from the ring into the stack's files, and the ring cleared
    void writeGroup(std::unique_lock<std::mutex> &lock)
    {
        long const g = nextWrite++;
        ++writing;
        lock.unlock();
        double const t0 = now();
        long const p0 = a + g * G, planes = std::min( b, p0 + G ) - p0;
        size_t const nu = size_t( req.nu ), nv = size_t( req.nv ), ROWS = 64;
        std::vector<float> den( size_t( planes ) * ROWS * nu );
        std::vector<uint16_t> str( req.streams.empty() ? 0 : den.size() );
        std::vector<uint8_t> cau( req.caustic.empty() ? 0 : den.size() );
        double sum[G] = { 0. };
        uint32_t top[G] = { 0 };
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
        double const t1 = now();
        lock.lock();
        writeSec += t1 - t0;
        --writing;
        written[size_t(g)] = 1;
        slicesDone += size_t( planes );
        if ( deposit->full() )
            throwError( "'--ps-stack': a cell's sum has outgrown its 64 bits (a density beyond 6e7 times the mean?)." );
        double const each = double( nu ) * double( nv );
        for (size_t k = 0; k < size_t( planes ); ++k)   // 'lamina stack' reads these lines
            std::printf( "PS-DTFE stack: slice %ld mean %.9g streams %u over %zu\n", p0 - req.first + long( k ), sum[k] / each, top[k], over[k].size() );
        std::fflush( stdout );
        advance();
    }

    // one thread's work: what lets the sweep go on first, then what can be done ahead
    void work(int const thread)
    {
        std::unique_lock<std::mutex> lock( m );
        try
        {
            while ( not failed and refused.empty() and base < b )
            {
                bool const more = nextTask < tasks.size();
                long g = -1;
                if ( nextWrite < doneGroups and a + ( nextWrite + 1 ) * G <= base + held and writing < std::max( 1, ( threads + 1 ) / 2 ) ) writeGroup( lock );
                else if ( more and tasks[nextTask].lo < base + held ) cutTask( lock );
                else if ( ( g = depositable() ) >= 0 ) depositSome( lock, thread, g );
                else if ( more and liveBytes < roomBytes and cutting < std::max( 1, threads - 1 ) ) cutTask( lock );
                else
                {
                    double const t0 = now();
                    wake.wait( lock );
                    waitSec += now() - t0;
                }
            }
        }
        catch (...)
        {
            if ( not lock.owns_lock() ) lock.lock();
            if ( not failed ) failed = std::current_exception();
        }
        wake.notify_all();
    }

    // the planes a .. b - 1
    void sweep(long const from, long const to, std::vector< std::pair<double, double> > const &planes)
    {
        a = from; b = to;
        listTasks( planes );
        kept.assign( size_t( plan.total ), nullptr );
        queue.assign( size_t( groups() ), {} );
        open.assign( size_t( groups() ), 0 );
        written.assign( size_t( groups() ), 0 );
        nextTask = 0; doneGroups = 0; nextWrite = 0; base = a;
        for (Task const &t : tasks) ++open[size_t( groupOf( t.lo ) )];
        meshDeposit::Target target;
        target.mass.w = mass.data(); target.mass.scale = scale / meanMass;
        target.volume.w = volume.data(); target.volume.scale = scale;
        target.bits = bits.data();
        deposit.reset( new meshDeposit::StackDeposit( cells(), target, req.axis, held, a, b, threads ) );
        {
            std::lock_guard<std::mutex> lock( m );
            advance();
        }
        std::vector<std::thread> team;
        for (int t = 1; t < threads; ++t) team.emplace_back( [this, t] { work( t ); } );
        work( 0 );
        for (std::thread &t : team) t.join();
        for (auto &q : queue) q.clear();
        kept.clear();
        if ( failed ) std::rethrow_exception( failed );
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
    if ( state.particles.empty() ) return refuse( "the particles are not in memory" );

    PSPartitionPlan plan;
    plan.init( state, lagBoxGlobal, periodicCopies, message );
    PSLagrangianBins bins;
    int const threads = dtfeOmpMax();
    bins.build( state.particles, plan, threads );
    if ( not bins.on ) return refuse( "too many particles" );

    PSStackSweep S( state, req, plan, bins, message );
    S.threads = threads;
    double cell = 1.;
    for (int d = 0; d < 3; ++d)
    {
        S.n[d] = long( state.options.gridSize[size_t(d)] );
        cell *= ( double( state.options.region[2*d+1] ) - double( state.options.region[2*d] ) ) / double( S.n[d] );
    }
    double const rhoBar = state.options.rhoBar();
    S.meanMass = rhoBar * cell;
    S.scale = std::ldexp( 1., 36 );           // (densities and stream counts below 2^26, to 1.5e-11)
    S.spacing = psLagMeanSpacing( Real(1.), double( state.particles.size() ), plan.eulerLen );
    if ( not ( S.meanMass > 0. ) or not ( S.spacing > 0. ) ) return refuse( "no mean density" );
    if ( req.nu > S.n[req.u] or req.nv > S.n[req.v] ) throwError( "'--ps-stack': a slice wider than the grid." );

    // THE MEMORY: the particles and their bins, the tessellations at work and in waiting, and for the rest planes
    std::string why;
    double const budget = req.memory > 0. ? req.memory : autoTuneBudget( autoTunePhysicalRAM(), why );
    double const N = double( state.particles.size() ), perPart = N / double( plan.total );
    double const grown = std::pow( 1. + 6. * std::cbrt( double( plan.total ) / N ), 3. );
    double const particles = N * ( double( sizeof( Particle_data ) ) + 4. ), building = 800. * perPart * grown * double( threads );
    double const planeBytes = 18. * double( req.nu ) * double( req.nv );
    auto const planes = S.reach();
    S.a = req.slices.front().first + req.first; S.b = req.slices.back().second + req.first;
    S.listTasks( planes );
    double const MESH = 220.;                 // bytes per particle of a tessellation in waiting
    int const asked = Env::integer( "LAMINA_STACK_PLANES", 0 );
    S.held = 96;
    double live = 0.;
    for (;; S.held -= PSStackSweep::G)
    {
        live = std::min( N * 1.2, S.liveParticles() ) * MESH * grown;
        if ( S.held <= 32 or particles + building + live + planeBytes * double( S.held ) <= budget ) break;
    }
    if ( asked >= 16 ) S.held = ( asked + PSStackSweep::G - 1 ) / PSStackSweep::G * PSStackSweep::G;
    double const need = particles + building + live + planeBytes * double( S.held );
    if ( need > budget and asked <= 0 )
        return refuse( "it would take " + std::to_string( need / 1e9 ) + " GB of the " + std::to_string( budget / 1e9 ) + " GB it may" );
    S.tall = std::max( S.held / 2, S.held - 24 );
    S.roomBytes = std::max( live, budget - particles - building - planeBytes * double( S.held ) );
    runProgressSetPredicted( need );

    size_t slices = 0;
    for (auto const &r : req.slices) slices += size_t( r.second - r.first );
    S.slicesAll = slices;
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << " a stack of " << slices << " slices of " << req.nu << " x " << req.nv
            << " pixels in one sweep: " << S.held << " planes held (" << planeBytes * double( S.held ) / 1e9 << " GB), blocks of at most " << S.tall << ", "
            << plan.total << " partitions, " << threads << " threads; about " << need / 1e9 << " GB of " << budget / 1e9 << " GB.\n" << MESSAGE::Flush;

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
                   wall, setup, S.tessSec, S.depositSec, S.writeSec, S.waitSec, double( S.nTets ), S.nPieces, S.peakBytes / 1e9 );
    message << MESSAGE::cBold() << "PS-DTFE:" << MESSAGE::cReset() << line << MESSAGE::Flush;
    // the partitions' own tetrahedra fill the period once (their Lagrangian volumes), where the sweep took them all
    if ( req.slices.size() == 1 and req.slices[0].second - req.slices[0].first == S.n[req.axis] )
    {
        double const period = double( plan.eulerLen[0] ) * double( plan.eulerLen[1] ) * double( plan.eulerLen[2] );
        if ( not ( std::fabs( S.volumeSum / period - 1. ) < 1e-9 ) )
            throwError( "internal: the partitions' tetrahedra fill ", S.volumeSum / period, " of the box (please report this run's command)." );
    }
    return 0;
}
#endif
