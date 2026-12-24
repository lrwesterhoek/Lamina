// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: one sweep of the box, plane by
// plane, over the Delaunay tetrahedra of all particles ('lamina stack': ps_stack_run.cc; a whole grid: ps_grid_sweep.cc).

#if NO_DIM==3

#include <condition_variable>

namespace
{
/* The planes of a grid along one axis, made in one sweep of the box: only 'held' of them are in memory. The Lagrangian partitions are
   tessellated in the order of their lowest plane (ps_flat_partition.h), their tetrahedra go in blocks into the planes, and planes are
   given out as soon as no tetrahedron that reaches them is left. What a block adds to the planes and what becomes of a finished one is
   its heirs' (ps_stack_run.cc, ps_grid_sweep.cc). */
struct PSPlaneSweep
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
    PSPartitionPlan &plan;
    PSLagrangianBins const &bins;
    MESSAGE::Message &message;
    int threads;
    double particles;                         // their number ('--auto-tune-plan': the header's, and none is read)
    double spacing, meanMass;                 // the particles' mean spacing; the mean mass of a cell
    long n[3];                                // the grid

    int axis = 0;                             // the sweep's; and the window of the other two: first cell, cells
    int across[2] = { 1, 2 };
    long from[2] = { 0, 0 }, wide[2] = { 0, 0 };

    static constexpr long G = 8;              // planes given out at a time
    long held = 64, tall = 48;                // the ring: plane p lies at p mod held; and the most planes a block may span
    bool stars = false;                       // the density at the vertices too, which takes the whole tetrahedra around them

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
    double beside = 0.;                                       // what else the run holds (planMemory)
    double tessSec = 0., depositSec = 0., writeSec = 0., waitSec = 0., volumeSum = 0.;
    size_t nTets = 0, nPieces = 0;

    long groups() const { return ( b - a + G - 1 ) / G; }
    long groupOf(long const plane) const { return ( std::max( plane, a ) - a ) / G; }
    static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    PSPlaneSweep(DTFE_State &s, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg) : state( s ), plan( p ), bins( g ), message( msg )
    {
        threads = dtfeOmpMax();
        particles = double( state.options.tunePlanOnly ? state.options.psPresetN : state.particles.size() );
        double cell = 1.;
        for (int d = 0; d < 3; ++d)
        {
            n[d] = long( state.options.gridSize[size_t(d)] );
            cell *= ( double( state.options.region[2*d+1] ) - double( state.options.region[2*d] ) ) / double( n[d] );
        }
        meanMass = state.options.rhoBar() * cell;
        spacing = psLagMeanSpacing( Real(1.), particles, plan.eulerLen );
    }
    virtual ~PSPlaneSweep() {}

    // the heirs' part
    virtual void begin() {}                                                     // the planes a .. b - 1 are next
    virtual void take(PSFlatPartition &F) { std::vector<float>().swap( F.mesh.v ); }      // a new partition: what of it is needed on
    virtual void add(int thread, meshDeposit::Mesh const &M, meshDeposit::SweepBlock const &B, long shift) = 0;
    virtual void give(int thread, long first, long planes) = 0;                 // whole planes, out; the ring's zero again
    virtual void given(long, long) {}                                           // ... with the lock held

    // the planes each partition's tetrahedra reach, from the particles of its padded box
    std::vector< std::pair<double, double> > reach()
    {
        int const ax = axis;
        double const lo = double( state.options.region[2*ax] ), dx = double( Real( ( state.options.region[2*ax+1] - state.options.region[2*ax] )
                                                                                   / state.options.gridSize[size_t(ax)] ) );
        if ( state.options.tunePlanOnly )     // (no particles: some 10 Mpc from where they began)
        {
            std::vector< std::pair<double, double> > planned( size_t( plan.total ) );
            for (int pi = 0; pi < plan.total; ++pi)
            {
                Box region, padded;
                plan.regions( pi, region, padded );
                double const pad = std::min( 5. * spacing, double( plan.lagPadding[ax] ) ) + 10.;
                planned[size_t(pi)] = { ( double( region[2*ax] ) - pad - lo ) / dx, ( double( region[2*ax+1] ) + pad - lo ) / dx };
            }
            return planned;
        }
        size_t const nc = bins.start32.size() - 1;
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
        long const N = n[axis];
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
        double const each = particles / double( plan.total );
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
        P->F = psFlatPartition( state.particles, bins, plan, pi, spacing, opt, why, tries, stars );
        if ( not P->F ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = why; return nullptr; }
        PSFlatPartition &F = *P->F;
        if ( not F.left.empty() ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = "tetrahedra half a box long or without volume"; return nullptr; }
        // of the partition only the mesh is needed from here on
        for (auto *const v : { &F.lag, &F.pos }) std::vector<double>().swap( *v );
        for (auto *const v : { &F.vel, &F.weight }) std::vector<float>().swap( *v );
        std::vector<int32_t>().swap( F.degree );
        for (int d = 0; d < 3; ++d) std::vector<int32_t>().swap( F.touched[d] );
        take( F );
        F.forgetKept();
        meshDeposit::Grid grid = cells();
        meshDeposit::halveTall( F.mesh, axis, tall );
        meshDeposit::sweepBlocks( F.mesh, grid, axis, tall, P->blocks );
        std::vector<float>().swap( F.mesh.q );
        meshDeposit::Mesh const &M = F.mesh;
        P->bytes = double( M.x.capacity() + M.mass.capacity() + M.rho.capacity() ) * 8. + double( M.tet.capacity() + M.v.capacity() ) * 4. + double( M.bits.capacity() ) * 2.
                   + double( P->blocks.capacity() * sizeof( meshDeposit::SweepBlock ) );
        return P;
    }

    meshDeposit::Grid cells() const
    {
        meshDeposit::Grid g;
        for (int d = 0; d < 3; ++d) { g.n[d] = n[d]; g.origin[d] = 0; g.dims[d] = n[d]; }
        for (int k = 0; k < 2; ++k) { g.origin[across[k]] = from[k]; g.dims[across[k]] = wide[k]; }
        g.dims[axis] = held;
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
                long const lo = B.first[axis] + T.shift, hi = lo + B.cells[axis] - 1;
                if ( hi < a or lo >= b or not inWindow( B, across[0], from[0], wide[0] ) or not inWindow( B, across[1], from[1], wide[1] ) ) continue;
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
        long const start = groupOf( T.lo );
        for (auto &q : pieces)
        {
            if ( q.first < doneGroups or q.first < start )
                throwError( "internal: a tetrahedron of partition ", T.pi, " reaches a plane its particles do not (please report this run's command)." );
            ++open[size_t(q.first)];
            queue[size_t(q.first)].push_back( std::move( q.second ) );
            std::push_heap( queue[size_t(q.first)].begin(), queue[size_t(q.first)].end() );
        }
        --open[size_t(start)];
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
            add( thread, p.part->F->mesh, p.part->blocks[p.block], p.shift );
        double const t1 = now();
        lock.lock();
        depositSec += t1 - t0;
        open[size_t(g)] -= long( mine.size() );
        mine.clear();                         // (with the lock held: 'released')
        if ( open[size_t(g)] == 0 ) advance();
    }

    // group g's planes
    void giveOut(std::unique_lock<std::mutex> &lock, int const thread)
    {
        long const g = nextWrite++;
        ++writing;
        lock.unlock();
        double const t0 = now();
        long const first = a + g * G, planes = std::min( b, first + G ) - first;
        give( thread, first, planes );
        double const t1 = now();
        lock.lock();
        writeSec += t1 - t0;
        --writing;
        written[size_t(g)] = 1;
        given( first, planes );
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
                if ( nextWrite < doneGroups and a + ( nextWrite + 1 ) * G <= base + held and writing < std::max( 1, ( threads + 1 ) / 2 ) ) giveOut( lock, thread );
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
    void sweep(long const first, long const end, std::vector< std::pair<double, double> > const &planes)
    {
        a = first; b = end;
        listTasks( planes );
        kept.assign( size_t( plan.total ), nullptr );
        queue.assign( size_t( groups() ), {} );
        open.assign( size_t( groups() ), 0 );
        written.assign( size_t( groups() ), 0 );
        nextTask = 0; doneGroups = 0; nextWrite = 0; base = a;
        for (Task const &t : tasks) ++open[size_t( groupOf( t.lo ) )];
        begin();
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

    // The planes held, for 'planeBytes' each beside the particles, the tessellations at work (each thread's) and those in waiting, within
    // 'budget': from 'most' of them down to 'least'. What the whole takes; 'listTasks' has been called
    double planMemory(double const budget, double const planeBytes, long const most, long const least)
    {
        double const N = particles, perPart = N / double( plan.total );
        double const grown = std::pow( 1. + 6. * std::cbrt( double( plan.total ) / N ), 3. );
        double const fixed = N * ( double( sizeof( Particle_data ) ) + 4. ) + 800. * perPart * grown * double( threads ) + beside;
        double live = 0.;
        for (held = most; ; held -= G)
        {
            live = std::min( N * 1.2, liveParticles() ) * ( stars ? 260. : 220. ) * grown;      // (bytes per particle of a tessellation in waiting)
            if ( held <= least or fixed + live + planeBytes * double( held ) <= budget ) break;
        }
        roomBytes = std::max( live, budget - fixed - planeBytes * double( held ) );
        return fixed + live + planeBytes * double( held );
    }
};
} // namespace

// The partitions per axis of a sweep over N particles: some 72 particles a side, a second or two of tessellation each
static size_t psSweepPartitions(size_t const N)
{
    int const asked = Env::integer( "LAMINA_STACK_PARTITIONS", 0 );
    return asked > 0 ? size_t( asked ) : size_t( std::max( 2L, std::lround( std::cbrt( double( N ) ) / 72. ) ) );
}
#endif
