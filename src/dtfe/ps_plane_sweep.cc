// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: one sweep of the box, plane by
// plane, over the Delaunay tetrahedra of all particles ('lamina stack': ps_stack_run.cc; a whole grid: ps_grid_sweep.cc).

#if NO_DIM==3

#include <condition_variable>

// Whether a run leaves its partitions' flat meshes in the tessellation cache ('--flat-mesh'; the second grid of '--interlace': none)
static bool psSweepKeeps(User_options const &u) { return u.psServeFlat and not u.tessellationCacheDir.empty(); }

namespace
{
/* The planes of a grid along one axis, made in one sweep of the box: only 'held' of them are in memory (or, 'round', all). The Lagrangian partitions are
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
    // ... and what of it waits in the end: the blocks that end in the same few planes, with the vertices they need. A partition that
    // reaches far gives its memory back slice by slice
    struct Slice
    {
        meshDeposit::Mesh mesh;
        std::vector<meshDeposit::SweepBlock> blocks;
        double bytes = 0.;
    };
    typedef std::vector< std::shared_ptr<Slice> > Slices;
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
        std::shared_ptr<Slice> part;
        bool operator<(Piece const &o) const { return hi > o.hi; }   // (heaps: the one that ends first on top)
    };

    DTFE_State &state;
    PSPartitionPlan &plan;
    PSLagrangianBins const &bins;
    PSParticleStore *const store;             // the particles on disk, a partition's share at a time (null: in memory, sorted in 'bins')
    MESSAGE::Message &message;
    int threads;
    double particles;                         // their number ('--auto-tune-plan': the header's, and none is read)
    double padding[3];                        // how far a partition is padded at most before it asks for single particles
    double spacing, meanMass;                 // the particles' mean spacing; the mean mass of a cell
    long n[3];                                // the grid

    int axis = 0;                             // the sweep's; and the window of the other two: first cell, cells
    int across[2] = { 1, 2 };
    long from[2] = { 0, 0 }, wide[2] = { 0, 0 };

    // planes and a window of them. 'entire': where a grid is made part by part, all the parts (empty: the sweep's own planes and window). Its
    // blocks are cut as for one sweep of them all, so that a cell's last digits do not depend on the parts
    struct Range { long a = 0, b = 0, from[2] = { 0, 0 }, wide[2] = { 0, 0 }; } entire;
    Range own() const { return Range{ a, b, { from[0], from[1] }, { wide[0], wide[1] } }; }

    static constexpr long G = 8;              // planes given out at a time
    static constexpr long THICK = 2 * G;      // ... and those of a slice's blocks' ends
    long held = 64, tall = 48;                // the ring: plane p lies at p mod held; and the most planes a block may span
    bool round = false;                       // the ring is the whole period: a block goes into it once, wherever it lies, and the planes go out at the end
    bool stars = false;                       // the density at the vertices too, which takes the whole tetrahedra around them
    bool faces = false;                       // the sums over the cells' lower faces too: a plane goes out once the one above it is whole as well
    bool evaluates = false;                   // '--sample-points' (psPointEvalInit has been called): the points in every partition's tetrahedra
    bool keeps = false;                       // '--flat-mesh': every partition's flat mesh into the tessellation cache
    bool weighted = false;                    // the sums weighted by the density too
    size_t blockMost = 0;                     // the most cells of a block's box, one tetrahedron alone too (0: by the sums)
    bool tracer = false;                      // the particles' scalar too: 12 bytes more for each (meshDeposit::Mesh::more)
    double keptEach = 0.;                     // bytes per particle that the heir keeps of a partition until its planes go out ('taken'), which is then work for every thread

    // shared, under 'm'
    std::mutex m;
    std::condition_variable wake;
    std::exception_ptr failed;
    std::string refused;                      // why the sweep cannot be done at all
    static constexpr char const *OUTGROWN = "a cell's sum has outgrown its 64 bits";
    std::vector<Task> tasks;
    size_t nextTask = 0;
    std::vector<int> left;                    // per partition: its tasks not begun
    struct Kept { bool is = false; Slices slices; double bytes = 0.; };
    std::vector<Kept> kept;                   // ... what a later period needs of its tessellation (else it is tessellated again)
    std::vector<char> keep;                   // ... whether there is room for that (planMemory)
    std::vector<int> tessellated;             // ... how often it has been
    std::vector<char> making;                 // ... whether a thread is at one of its tasks: the next waits for what that keeps
    long a = 0, b = 0;                        // the sweep's planes
    std::vector< std::vector<Piece> > queue;  // per group of G planes: the pieces that begin in it, a heap
    std::vector<long> open;                   // ... pieces not yet deposited, and tasks not yet cut to pieces
    std::vector<char> written;
    long doneGroups = 0, base = 0;            // groups with nothing open before them; the first plane in the ring
    long nextWrite = 0, planesGiven = 0;      // (planesGiven: of all sweeps with this object)
    int writing = 0, cutting = 0, depositing = 0;
    double liveBytes = 0., peakBytes = 0., keptBytes = 0.;    // the slices in memory; of them the kept ones
    double roomBytes = 0., keepBytes = 0., eachBytes = 0.;    // ... the most of both (planMemory); a partition's
    double workBytes = 0.;                                    // the tessellations in the making, all threads'
    double beside = 0.;                                       // what else the run holds (planMemory)
    double tessSec = 0., depositSec = 0., writeSec = 0., waitSec = 0., volumeSum = 0.;
    size_t nTets = 0, nPieces = 0, nAgain = 0, aside = 0;     // (partitions tessellated again; those clear of the window)
    size_t nFlat = 0;                                         // tetrahedra dropped as flat
    std::vector<size_t> nMerged;                              // per partition: its particles that became part of another with the same start
    flatDelaunay::Signs signs;                                // of the tessellations

    long groups() const { return ( b - a + G - 1 ) / G; }
    long groupOf(long const plane) const { return ( std::max( plane, a ) - a ) / G; }
    static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    PSPlaneSweep(DTFE_State &s, PSPartitionPlan &p, PSLagrangianBins const &g, MESSAGE::Message &msg) : state( s ), plan( p ), bins( g ), store( s.options.psParticleStore.get() ), message( msg )
    {
        threads = dtfeOmpMax();
        particles = double( state.options.tunePlanOnly or store ? state.options.psPresetN : state.particles.size() );
        if ( not state.options.tunePlanOnly ) cutCrowds();
        double cell = 1.;
        for (int d = 0; d < 3; ++d)
        {
            padding[d] = double( plan.lagPadding[d] );
            n[d] = long( state.options.gridSize[size_t(d)] );
            cell *= ( double( state.options.region[2*d+1] ) - double( state.options.region[2*d] ) ) / double( n[d] );
        }
        meanMass = state.options.rhoBar() * cell;
        spacing = psLagMeanSpacing( Real(1.), particles, plan.eulerLen );
    }
    virtual ~PSPlaneSweep() {}

    // The log's line of the particles that start where another one does ("": none), with those of the sweeps before this one
    std::string mergedLine(std::vector<size_t> const &before = {}) const
    {
        size_t all = 0;
        for (size_t pi = 0; pi < nMerged.size(); ++pi) all += std::max( nMerged[pi], before.empty() ? 0 : before[pi] );
        return all ? "\t " + std::to_string( all ) + " particles have the initial position of another: each such group is one, with its mass together and its mean position and velocity.\n" : "";
    }

    // The powers of 2 by which the unit gets coarser where a sum has outgrown its 64 bits: then the mass and the streams of the whole box
    // fit in one cell. ('now': by so many already, which a face of a thin tetrahedron can still pass)
    int coarser(int const now) const
    {
        if ( now ) return now + 6;
        double const most = std::max( double( n[0] ) * double( n[1] ) * double( n[2] ), 7. * particles );
        return std::max( 1, int( std::ceil( std::log2( most ) ) ) - 25 );
    }
    static constexpr int COARSEST = 30;

    // Whether the masses give a mean density, for a run with them at hand ("": they do)
    std::string unfit() const { return meanMass <= 0. ? "the particles have no mass, so there is no mean density" : ""; }
    // What a particle in memory has that nothing can be made of; the largest velocity, and the range of each scalar
    struct Checked { double fastest = 0.; std::vector<double> least, most; std::string fault; };
    Checked check() const
    {
        Checked all;
        all.least.assign( noScalarComp, std::numeric_limits<double>::max() );
        all.most.assign( noScalarComp, std::numeric_limits<double>::lowest() );
        ParticleFault first;
        bool ids = false;
        std::mutex one;
        parallelRanges( state.particles.size(), threads, [&](size_t const i0, size_t const i1)
        {
            double v = 0.;
            bool id = false;
            ParticleFault fault;
            std::vector<double> least( noScalarComp, std::numeric_limits<double>::max() ), most( noScalarComp, std::numeric_limits<double>::lowest() );
            for (size_t i = i0; i < i1; ++i)
            {
                Particle_data &P = state.particles[i];
                bool speed = true, place = true, number = true;
                for (int d = 0; d < 3; ++d)
                {
                    double const w = std::fabs( double( P.velocity( d ) ) );
                    speed = speed and std::isfinite( w );
                    v = std::max( v, w );
                    place = place and std::isfinite( double( P.pos[d] ) ) and std::isfinite( double( P.lagPos[d] ) );
                }
                for (size_t m = 0; tracer and m < noScalarComp; ++m)
                {
                    double const s = double( P.scalar( int( m ) ) );
                    number = number and std::isfinite( s );
                    least[m] = std::min( least[m], s );
                    most[m] = std::max( most[m], s );
                }
                double const mass = double( P.weight() );
                id = id or P.particleID() != 0;
                fault.add( not speed ? "velocity" : not place ? "position" : not number ? "scalar" : not std::isfinite( mass ) ? "mass" : nullptr, mass <= 0., i, P.particleID() );
            }
            std::lock_guard<std::mutex> const turn( one );
            all.fastest = std::max( all.fastest, v );
            ids = ids or id;
            first.add( fault );
            for (size_t m = 0; m < noScalarComp; ++m) { all.least[m] = std::min( all.least[m], least[m] ); all.most[m] = std::max( all.most[m], most[m] ); }
        } );
        all.fault = first.text( ids );
        return all;
    }

    // the heirs' part
    virtual void begin() {}                                                     // the planes a .. b - 1 are next
    virtual void take(PSFlatPartition &F) { std::vector<float>().swap( F.mesh.v ); }      // a new partition: what of it is needed on
    virtual void taken(int, long, PSFlatPartition const &) {}                   // ... before that, in a period ('shift'): whole
    virtual void add(int thread, meshDeposit::Mesh const &M, meshDeposit::SweepBlock const &B, long shift) = 0;
    virtual void give(int thread, long first, long planes) = 0;                 // whole planes, out; the ring's zero again
    virtual bool outgrown() const { return false; }                             // a sum of theirs has come near the end of its 64 bits
    virtual void given(long, long) {}                                           // ... with the lock held
    virtual void cut(size_t) {}                                                 // 'round': so many partitions are done; with the lock held

    /* A partition with far more particles than the others ('zoom' simulations, whose particles' masses differ) or than a tessellation can number
       is cut on: in two with as many particles each, along its longest side, and again. Kept tessellations are found again by their cut:
       there all partitions are halved along each axis */
    void cutCrowds()
    {
        std::vector<Particle_data> const &p = store ? store->sample : state.particles;
        if ( p.empty() or not plan.holds.empty() ) return;     // (known from an earlier sweep of this plan)
        size_t const step = 1 + p.size() / ( size_t( 1 ) << 24 ), taken = ( p.size() - 1 ) / step + 1;
        double const each = particles / double( taken ), half = 0.5 * double( psFlatMostPoints() );
        std::vector<double> count;
        auto const where = [&](Particle_data const &P)
        {
            size_t pi = 0;
            for (int d = 0; d < 3; ++d) pi = pi * plan.grid[d] + size_t( plan.axisIndex( d, P.lagPos[d] ) );
            return pi;
        };
        bool const files = psSweepKeeps( state.options );
        double most;
        while ( true )
        {
            count.assign( size_t( plan.total ), 0. );
            std::mutex one;
            parallelRanges( taken, threads, [&](size_t const k0, size_t const k1)
            {
                std::vector<double> mine( count.size(), 0. );
                for (size_t k = k0; k < k1; ++k) mine[where( p[k * step] )] += each;
                std::lock_guard<std::mutex> const turn( one );
                for (size_t i = 0; i < count.size(); ++i) count[i] += mine[i];
            } );
            double const mean = particles / double( plan.total );
            most = std::min( half, files ? half : std::max( 4. * mean, double( psFlatMostPoints() ) / 64. ) );
            std::array<int, 3> split;
            plan.holds = count;                                // (the memory's plan asks for it: weigh)
            if ( *std::max_element( count.begin(), count.end() ) <= most or ( files and autoTuneKeptSplit( state.options, split ) > 0 ) ) return;
            if ( not files ) break;
            plan.total *= 8;
            for (int d = 0; d < 3; ++d) state.options.partition[size_t(d)] = plan.grid[d] *= 2;
        }
        // the particles of the crowds, each in the period of its partition
        typedef std::array<double, 3> Place;
        std::vector< std::vector<Place> > crowd( count.size() );
        for (size_t k = 0; k < taken; ++k)
        {
            Particle_data const &P = p[k * step];
            size_t const pi = where( P );
            if ( count[pi] <= most ) continue;
            Place q;
            for (size_t d = 0; d < 3; ++d)
            {
                double const L = double( plan.eulerLen[d] ), x = double( P.lagPos[d] );
                q[d] = x - L * std::floor( ( x - ( double( plan.seam[d] ) - L ) ) / L );
            }
            crowd[pi].push_back( q );
        }
        plan.pieces.resize( count.size() );
        plan.cutFrom.assign( count.size(), 0 );
        plan.most = size_t( 2. * most );
        for (size_t pi = 0; pi < count.size(); ++pi)
        {
            plan.gridRegion( int( pi ), plan.pieces[pi] );
            struct Rest { size_t piece, a, b; };
            std::vector<Rest> rest( 1, Rest{ pi, 0, crowd[pi].size() } );
            while ( not rest.empty() )
            {
                Rest const r = rest.back();
                rest.pop_back();
                if ( double( r.b - r.a ) * each <= most ) continue;
                Box box = plan.pieces[r.piece];
                int axes[3] = { 0, 1, 2 };
                std::sort( axes, axes + 3, [&](int const i, int const j)
                {
                    double const x = double( box[2*i+1] ) - double( box[2*i] ), y = double( box[2*j+1] ) - double( box[2*j] );
                    return x != y ? x > y : i < j;
                } );
                for (int const d : axes)
                {
                    auto const begin = crowd[pi].begin();
                    size_t const mid = ( r.a + r.b ) / 2;
                    std::nth_element( begin + long( r.a ), begin + long( mid ), begin + long( r.b ), [d](Place const &x, Place const &y) { return x[size_t(d)] < y[size_t(d)]; } );
                    Real const at = Real( crowd[pi][mid][size_t(d)] );
                    if ( not ( at > box[2*d] and at < box[2*d+1] ) ) continue;      // (all in one place)
                    size_t const low = size_t( std::partition( begin + long( r.a ), begin + long( r.b ), [&](Place const &x) { return x[size_t(d)] < double( at ); } ) - begin );
                    if ( low == r.a or low == r.b ) continue;
                    size_t const other = plan.pieces.size();
                    plan.pieces.push_back( box );
                    plan.pieces[r.piece][2*d+1] = plan.pieces[other][2*d] = at;
                    plan.holds.push_back( double( r.b - low ) * each );
                    plan.holds[r.piece] = double( low - r.a ) * each;
                    plan.cutFrom[pi] = 1;
                    rest.push_back( { r.piece, r.a, low } );
                    rest.push_back( { other, low, r.b } );
                    break;
                }
            }
        }
        plan.total = int( plan.pieces.size() );
    }
    // how a partition's particles lie over the planes: the shares of the groups of G planes from group 'first' on (planMemory)
    struct Spread
    {
        long first = 0;
        std::vector<double> share;
        void add(double const lo, double const hi, double const what)     // evenly over the planes lo .. hi
        {
            double const each = what / std::max( hi - lo, 1e-3 );
            for (long g = long( std::floor( lo / G ) ); g <= long( std::floor( hi / G ) ); ++g)
            {
                size_t const k = size_t( std::max( 0L, std::min( long( share.size() ) - 1, g - first ) ) );
                share[k] += each * std::max( 0., std::min( hi, double( g + 1 ) * G ) - std::max( lo, double( g ) * G ) ) + ( hi - lo < 1e-3 ? each * 1e-3 : 0. );
            }
        }
        void room(double const lo, double const hi)
        {
            first = long( std::floor( lo / G ) );
            share.assign( size_t( long( std::floor( hi / G ) ) - first + 1 ), 0. );
        }
        void whole()
        {
            double sum = 0.;
            for (double const x : share) sum += x;
            if ( sum > 0. ) for (double &x : share) x /= sum;
        }
        // the part of it in the planes from 'plane' to 'end', shifted by 'shift' (to a group)
        double beyond(double const plane, double const end, long const shift) const
        {
            double sum = 0.;
            for (size_t k = 0; k < share.size(); ++k)
            {
                double const p = double( ( first + long( k ) ) * G + shift );
                if ( p >= plane and p < end ) sum += share[k];
            }
            return sum;
        }
    };
    std::vector<Spread> spread;
    std::vector<Particle_data> const *sample = nullptr;       // of a run planned without its particles (or null)

    // How far each partition's tetrahedra can reach at all, and whether that is so far that it needs more than its padding (measure)
    std::vector<PSStartGaps::Room> rooms;
    void measure()
    {
        PSStartGaps gaps;
        double base[3], length[3];
        for (int d = 0; d < 3; ++d) { base[d] = double( state.options.boxCoordinates[2*d] ); length[d] = double( plan.eulerLen[d] ); }
        if ( store and not state.options.planFromHeader ) gaps.build( store->marks, base, length );
        else if ( not state.options.tunePlanOnly ) gaps.build( state.particles, base, length, threads );
        rooms.resize( size_t( plan.total ) );
        parallelRanges( rooms.size(), threads, [&](size_t const p0, size_t const p1)
        {
            for (size_t pi = p0; pi < p1; ++pi)
            {
                Box region, padded;
                plan.regions( int( pi ), region, padded );
                rooms[pi] = gaps.of( region, stars or evaluates or keeps, spacing );
            }
        } );
    }
    // How far around partition pi the particles are that its tetrahedra can have. Of a whole box 5 mean spacings do where its initial positions
    // are even (psFlatPartition begins with 3)
    double around(int const pi, int const d) const
    { return std::max( windowed() ? double( plan.lagPadding[d] ) : std::min( 5. * spacing, double( plan.lagPadding[d] ) ), rooms[size_t(pi)].reach ); }

    // the planes each partition's tetrahedra reach, from the particles of its padded box; and their spread. A partition that stays
    // clear of the window along another axis has none. (Before the sweep's planes a .. b - 1 are set it looks as for a window's)
    std::vector< std::pair<double, double> > reach()
    {
        if ( rooms.empty() ) measure();
        nMerged.resize( size_t( plan.total ), 0 );
        spread.assign( size_t( plan.total ), Spread() );
        std::vector< std::pair<double, double> > out = along( axis, &spread );
        for (int k = 0; k < 2; ++k)
        {
            int const ax = across[k];
            if ( wide[k] <= 0 or wide[k] >= n[ax] ) continue;
            auto const other = along( ax, nullptr );
            for (size_t pi = 0; pi < out.size(); ++pi)
            {
                if ( out[pi].first > out[pi].second ) continue;
                long const lo = long( std::floor( other[pi].first ) ) - 1, count = long( std::floor( other[pi].second ) ) + 2 - lo;
                long const c = count >= n[ax] ? 0 : ( ( lo - from[k] ) % n[ax] + n[ax] ) % n[ax];
                if ( count >= n[ax] or c < wide[k] or c + count > n[ax] ) continue;
                out[pi] = { 1e30, -1e30 };
                ++aside;
            }
        }
        return out;
    }

    // ... along axis 'ax', in cells of the grid
    std::vector< std::pair<double, double> > along(int const ax, std::vector<Spread> *const spreads)
    {
        double const lo = double( state.options.region[2*ax] ), dx = double( Real( ( state.options.region[2*ax+1] - state.options.region[2*ax] )
                                                                                   / state.options.gridSize[size_t(ax)] ) );
        if ( state.options.tunePlanOnly )     // (no particles: as those of the sample moved, else up to 15 Mpc)
        {
            std::vector<double> moved;
            if ( sample )
                for (size_t i = 0, step = std::max<size_t>( 1, sample->size() / 65536 ); i < sample->size(); i += step)
                {
                    double const L = double( plan.eulerLen[ax] ), s = double( (*sample)[i].pos[ax] ) - double( (*sample)[i].lagPos[ax] );
                    moved.push_back( s - L * std::nearbyint( s / L ) );
                }
            std::sort( moved.begin(), moved.end() );
            if ( moved.empty() )
                for (int k = 0; k <= 32; ++k) moved.push_back( -15. + 30. / 32. * k );
            std::vector< std::pair<double, double> > planned( size_t( plan.total ) );
            for (int pi = 0; pi < plan.total; ++pi)
            {
                Box region, padded;
                plan.regions( pi, region, padded );
                double const pad = around( pi, ax );
                double const p0 = ( double( region[2*ax] ) - pad - lo ) / dx, p1 = ( double( region[2*ax+1] ) + pad - lo ) / dx;
                planned[size_t(pi)] = { p0 + moved.front() / dx, p1 + moved.back() / dx };
                if ( not spreads ) continue;
                Spread &here = (*spreads)[size_t(pi)];
                here.room( planned[size_t(pi)].first, planned[size_t(pi)].second );
                for (int k = 0; k < 32; ++k)
                {
                    double const m = moved[( moved.size() - 1 ) * size_t( 2 * k + 1 ) / 64] / dx;
                    here.add( p0 + m, p1 + m, 1. / 32. );
                }
            }
            return planned;
        }
        // the particles by cells of their initial positions: how many, and between which planes they lie
        double base[3], width[3];
        long cell[3];
        std::vector<float> low, high;
        std::vector<uint32_t> count;
        if ( store )
        {
            for (int d = 0; d < 3; ++d)
            {
                cell[d] = PSParticleStore::COARSE;
                base[d] = double( state.options.boxCoordinates[2*d] );
                width[d] = double( plan.eulerLen[d] ) / double( cell[d] );
            }
            if ( store->coarseLow[ax].empty() ) throwError( "internal: the particle store has not measured the particles along axis ", ax, " (please report this run's command)." );
            count = store->coarseCount; low = store->coarseLow[ax]; high = store->coarseHigh[ax];
            for (float &x : low ) if ( x < 1e30f ) x = float( ( double( x ) - lo ) / dx );
            for (float &x : high) if ( x > -1e30f ) x = float( ( double( x ) - lo ) / dx );
        }
        else
        {
            size_t const nc = bins.start32.size() - 1;
            for (int d = 0; d < 3; ++d) { cell[d] = bins.cells[d]; base[d] = bins.base[d]; width[d] = bins.width[d]; }
            low.assign( nc, 1e30f ); high.assign( nc, -1e30f ); count.resize( nc );
            parallelRanges( nc, threads, [&](size_t const c0, size_t const c1)
            {
                for (size_t c = c0; c < c1; ++c)
                {
                    count[c] = bins.start32[c+1] - bins.start32[c];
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
                }
            } );
        }
        std::vector< std::pair<double, double> > out( size_t( plan.total ), { 1e30, -1e30 } );
        for (int pi = 0; pi < plan.total; ++pi)
        {
            Box region, padded;
            plan.regions( pi, region, padded );
            std::vector< std::pair<long, long> > cells[3];
            for (int d = 0; d < 3; ++d)
            {
                double const pad = around( pi, d );
                long const i0 = long( std::floor( ( double( region[2*d] ) - pad - base[d] ) / width[d] ) );
                long const i1 = long( std::floor( ( double( region[2*d+1] ) + pad - base[d] ) / width[d] ) );
                for (long i = i0; i <= i1; ++i)
                {
                    long const k = i >= 0 ? i / cell[d] : -( ( cell[d] - 1 - i ) / cell[d] );
                    cells[d].push_back( { i - k * cell[d], k } );
                }
            }
            Spread none, &here = spreads ? (*spreads)[size_t(pi)] : none;
            for (int const pass : { 0, 1 })
            {
                for (auto const &x : cells[0]) for (auto const &y : cells[1]) for (auto const &z : cells[2])
                {
                    size_t const c = ( size_t( x.first ) * size_t( cell[1] ) + size_t( y.first ) ) * size_t( cell[2] ) + size_t( z.first );
                    double const move = double( ax == 0 ? x.second : ax == 1 ? y.second : z.second ) * double( n[ax] );
                    if ( low[c] > high[c] ) continue;
                    double const p0 = double( low[c] ) + move, p1 = double( high[c] ) + move;
                    if ( pass ) { here.add( p0, p1, double( count[c] ) ); continue; }
                    out[size_t(pi)].first = std::min( out[size_t(pi)].first, p0 );
                    out[size_t(pi)].second = std::max( out[size_t(pi)].second, p1 );
                }
                if ( pass ) here.whole();
                else if ( spreads and out[size_t(pi)].first <= out[size_t(pi)].second ) here.room( out[size_t(pi)].first, out[size_t(pi)].second );
                else break;
            }
        }
        return out;
    }

    // the least whole number of periods that puts a plane at 'from', the sweep's first one, or beyond
    long firstPeriod(long const plane) const { return firstPeriod( plane, a ); }
    long firstPeriod(long const plane, long const from) const { long const N = n[axis], up = from - plane; return up > 0 ? ( up + N - 1 ) / N : -( -up / N ); }

    // the tasks of the planes a .. b - 1, by their lowest one. 'evaluates': a partition that reaches none of them has one too, for the
    // points among its tetrahedra
    void listTasks(std::vector< std::pair<double, double> > const &planes)
    {
        tasks.clear();
        left.assign( planes.size(), 0 );
        long const N = n[axis];
        for (size_t pi = 0; pi < planes.size(); ++pi)
        {
            bool const any = planes[pi].first <= planes[pi].second;
            if ( any and round ) { tasks.push_back( Task{ int( pi ), 0, a, b - 1 } ); left[pi] = 1; continue; }
            long const lo = any ? long( std::floor( planes[pi].first ) ) - 1 : 0, hi = any ? long( std::floor( planes[pi].second ) ) + 1 : 0;
            for (long k = firstPeriod( hi ); any and lo + k * N < b; ++k)
            {
                tasks.push_back( Task{ int( pi ), k * N, lo + k * N, hi + k * N } );
                ++left[pi];
            }
            if ( evaluates and left[pi] == 0 ) { tasks.push_back( Task{ int( pi ), 0, a, a } ); left[pi] = 1; }
        }
        std::sort( tasks.begin(), tasks.end(), [](Task const &x, Task const &y) { return x.lo != y.lo ? x.lo < y.lo : x.pi != y.pi ? x.pi < y.pi : x.shift < y.shift; } );
    }

    bool inWindow(meshDeposit::SweepBlock const &B, int const d, long const from, long const count) const
    {
        if ( count >= n[d] or B.cells[d] >= n[d] ) return true;
        long const c = ( ( B.first[d] - from ) % n[d] + n[d] ) % n[d];   // (the block's first cell, from the window's)
        return c < count or c + B.cells[d] > n[d];
    }

    // whether the planes a .. b - 1 of the window are a part of the box only (as none are, before a sweep and where there is none)
    bool windowed(Range const &R) const { return R.wide[0] < n[across[0]] or R.wide[1] < n[across[1]] or R.b - R.a < n[axis]; }
    bool windowed() const { return windowed( own() ); }

    // whether a block has a part in the planes a .. b - 1 of the window, 'shift' planes on
    bool reaches(meshDeposit::SweepBlock const &B, long const shift, Range const &R) const
    {
        long const lo = B.first[axis] + shift;
        return ( round or ( lo + B.cells[axis] > R.a and lo < R.b ) ) and inWindow( B, across[0], R.from[0], R.wide[0] ) and inWindow( B, across[1], R.from[1], R.wide[1] );
    }
    bool reaches(meshDeposit::SweepBlock const &B, long const shift) const { return reaches( B, shift, own() ); }

    // ... or in any of its periods
    bool reachesAny(meshDeposit::SweepBlock const &B, Range const &R) const
    {
        if ( round ) return reaches( B, 0, R );
        for (long k = firstPeriod( B.first[axis] + B.cells[axis] - 1, R.a ); B.first[axis] + k * n[axis] < R.b; ++k) if ( reaches( B, k * n[axis], R ) ) return true;
        return false;
    }

    // whether every plane that a partition's tetrahedra reach was foreseen ('around'): whether each period that puts one of its blocks on
    // the sweep's planes has its task
    bool foreseen(int const pi, Part const &P) const
    {
        if ( round or P.blocks.empty() ) return true;
        long lo = std::numeric_limits<long>::max(), hi = std::numeric_limits<long>::min();
        for (meshDeposit::SweepBlock const &B : P.blocks) { lo = std::min( lo, B.first[axis] ); hi = std::max( hi, B.first[axis] + B.cells[axis] ); }
        for (long k = firstPeriod( hi - 1 ); lo + k * n[axis] < b; ++k)
            if ( std::none_of( tasks.begin(), tasks.end(), [&](Task const &t) { return t.pi == pi and t.shift == k * n[axis]; } )
                 and std::any_of( P.blocks.begin(), P.blocks.end(), [&](meshDeposit::SweepBlock const &B) { return reaches( B, k * n[axis] ); } ) ) return false;
        return true;
    }
    [[noreturn]] static void unforeseen(int const pi) { throwError( "internal: partition ", pi, " reaches planes that were not foreseen (please report this run's command)." ); }

    // How far around partition pi the store has the particles for it (splitStore)
    double share(int const pi) const
    {
        double have = rooms[size_t(pi)].margin;
        if ( not rooms[size_t(pi)].sparse ) for (Real const pad : plan.lagPadding) have = std::min( have, double( pad ) );
        return have;
    }
    static Box wider(Box const &region, double const margin)
    {
        Box out = region;
        for (int d = 0; d < 3; ++d) { out[2*d] = Real( double( region.coords[2*d] ) - margin ); out[2*d+1] = Real( double( region.coords[2*d+1] ) + margin ); }
        return out;
    }
    // The particles on the disk, by partition, in the order the sweep asks for them: for each the slabs of the cut along each axis, whose products
    // are the padded boxes, and a box of its own where it needs more. 'claims': what grows there beside them. False with 'why': there is no room
    bool splitStore(std::vector<PSParticleStore::Claim> const &claims, int const verboseLevel, std::string &why) const
    {
        std::vector<Real> lo[NO_DIM], hi[NO_DIM];
        for (int d = 0, stride = int( plan.grid[0] * plan.grid[1] * plan.grid[2] ); d < NO_DIM; ++d)
        {
            stride /= int( plan.grid[d] );
            for (int i = 0; i < int( plan.grid[d] ); ++i)
            {
                Box region, padded;
                plan.gridRegion( i * stride, region );
                plan.pad( region, padded );
                lo[d].push_back( padded[2*d] );
                hi[d].push_back( padded[2*d+1] );
            }
        }
        std::vector<PSParticleStore::Own> own;
        for (int pi = 0; pi < plan.total; ++pi)
        {
            if ( not rooms[size_t(pi)].sparse and not plan.isPiece( pi ) ) continue;
            Box region, padded;
            plan.regions( pi, region, padded );
            own.push_back( { pi, wider( region, share( pi ) ) } );
        }
        std::vector<int> const order = loads();
        store->split( lo, hi, plan.eulerLen, own );
        if ( store->begin( order, claims, verboseLevel, true ) ) return true;
        why = "no folder has the room for the particles beside the output files" + ( store->refusal.empty() ? std::string() : " (" + store->refusal + ")" );
        return false;
    }

    // One partition tessellated and cut to blocks, for a task in the period 'shift'; its points and its file on the way, while it is whole
    // ('time': 0 the first time; later ones without them). Null: refused
    std::shared_ptr<Part> tessellate(int const pi, long const shift, int const time = 0)
    {
        std::shared_ptr<Part> P( new Part );
        Box region, padded;
        plan.regions( pi, region, padded );
        User_options opt = psPartitionOptions( state.options, region );
        opt.verboseLevel = 0;
        bool const points = evaluates and time == 0, file = keeps and time == 0 and not psFlatMeshPresent( opt );
        bool const whole = stars or evaluates or keeps;       // (the same grid whether its file is there already or not)
        std::string why;
        int tries = 0;
        PSStartGaps::Room const &room = rooms[size_t(pi)];
        if ( store )                          // its share from the disk, in the order that all particles would have it
        {
            std::vector<Particle_data> mine;
            PSLagrangianBins own;
            double have = share( pi );
            store->load( pi, &mine, time );
            for (bool more = false; ; more = true)
            {
                psUnwrapEulerian( mine, opt );
                own.build( mine, plan, 1, store->N );
                if ( own.on ) P->F = psFlatPartition( mine, own, plan, pi, spacing, opt, why, tries, whole, &padding, room.margin, have );
                else why = "share";
                if ( P->F or why != "share" or more ) break;
                have = room.margin;           // (rare: its spheres go beyond what the store has around it)
                store->loadWide( state.options, wider( region, have ), plan.eulerLen, mine );
            }
        }
        else P->F = psFlatPartition( state.particles, bins, plan, pi, spacing, opt, why, tries, whole, &padding, room.margin );
        if ( not P->F and ( why == "margin" or why == "share" ) )
            throwError( "internal: partition ", pi, "'s tetrahedra reach farther than the gaps in the initial positions allow (please report this run's command)." );
        if ( not P->F ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = why; return nullptr; }
        PSFlatPartition &F = *P->F;
        if ( not F.left.empty() ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = "tetrahedra without volume ('--ps-flat-tets')"; return nullptr; }
        if ( points and not psPointEvalFlat( F, opt, why, 1 ) ) { std::lock_guard<std::mutex> lock( m ); if ( refused.empty() ) refused = why; return nullptr; }
        if ( file ) psWriteFlatPartition( F, opt, why );      // (what was not written is told at the end)
        taken( pi, shift, F );
        // of the partition only the mesh is needed from here on
        for (auto *const v : { &F.lag, &F.pos }) std::vector<double>().swap( *v );
        for (auto *const v : { &F.vel, &F.weight }) std::vector<float>().swap( *v );
        std::vector<int32_t>().swap( F.degree );
        for (int d = 0; d < 3; ++d) std::vector<int32_t>().swap( F.touched[d] );
        take( F );
        F.forgetKept();
        meshDeposit::Grid grid = cells();
        std::function<bool(meshDeposit::SweepBlock const &)> wanted;
        Range const all = entire.b > entire.a ? entire : own();
        if ( b > a and windowed( all ) )
            wanted = [&](meshDeposit::SweepBlock const &B) { return reachesAny( B, all ); };
        meshDeposit::halveTall( F.mesh, axis, tall, wanted, weighted, blockMost );
        meshDeposit::sweepBlocks( F.mesh, grid, axis, tall, P->blocks, faces, weighted );
        std::vector<float>().swap( F.mesh.q );
        meshDeposit::Mesh const &M = F.mesh;
        P->bytes = double( M.x.capacity() + M.mass.capacity() + M.rho.capacity() ) * 8. + double( M.tet.capacity() + M.v.capacity() + M.more.capacity() ) * 4. + double( M.bits.capacity() ) * 2.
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

    // A partition's blocks in slices, without those that reach no plane of the sweep with any of the 'shifts'. The vertices keep their
    // order: the sums do not depend on what is cut together
    Slices slices(Part const &P, std::vector<long> const &shifts) const
    {
        meshDeposit::Mesh const &M = P.F->mesh;
        std::vector< std::pair<long, uint32_t> > order;       // (slice, block)
        for (size_t k = 0; k < P.blocks.size(); ++k)
        {
            meshDeposit::SweepBlock const &B = P.blocks[k];
            bool wanted = false;
            for (long const shift : shifts) wanted = wanted or reaches( B, shift );
            long const last = B.first[axis] + B.cells[axis] - 1;
            if ( wanted ) order.push_back( { last >= 0 ? last / THICK : -( ( THICK - 1 - last ) / THICK ), uint32_t( k ) } );
        }
        std::sort( order.begin(), order.end() );
        Slices out;
        size_t const nv = M.x.size() / 3;
        std::vector<uint32_t> place( nv );
        std::vector<char> used( nv );
        for (size_t i = 0, j; i < order.size(); i = j)
        {
            std::shared_ptr<Slice> S( new Slice );
            meshDeposit::Mesh &m = S->mesh;
            size_t tets = 0, vertices = 0;
            for (j = i; j < order.size() and order[j].first == order[i].first; ++j) tets += P.blocks[order[j].second].n;
            std::fill( used.begin(), used.end(), 0 );
            S->blocks.reserve( j - i );
            m.tet.reserve( 4 * tets );
            if ( not M.mass.empty() ) m.mass.reserve( tets );
            if ( not M.bits.empty() ) m.bits.reserve( tets );
            for (size_t k = i; k < j; ++k)
            {
                meshDeposit::SweepBlock B = P.blocks[order[k].second];
                size_t const t0 = size_t( B.at ), t1 = t0 + size_t( B.n );
                m.tet.insert( m.tet.end(), M.tet.begin() + long( 4 * t0 ), M.tet.begin() + long( 4 * t1 ) );
                if ( not M.mass.empty() ) m.mass.insert( m.mass.end(), M.mass.begin() + long( t0 ), M.mass.begin() + long( t1 ) );
                if ( not M.bits.empty() ) m.bits.insert( m.bits.end(), M.bits.begin() + long( t0 ), M.bits.begin() + long( t1 ) );
                B.at = decltype( B.at )( m.tets() - size_t( B.n ) );
                S->blocks.push_back( B );
            }
            for (uint32_t const v : m.tet) used[v] = 1;
            for (size_t v = 0; v < nv; ++v) if ( used[v] ) place[v] = uint32_t( vertices++ );
            for (uint32_t &v : m.tet) v = place[v];
            m.x.resize( 3 * vertices );
            if ( not M.v.empty() ) m.v.resize( 3 * vertices );
            m.values = M.values;
            m.more.resize( M.values * vertices );
            if ( not M.rho.empty() ) m.rho.resize( vertices );
            for (size_t v = 0; v < nv; ++v)
            {
                if ( not used[v] ) continue;
                size_t const w = place[v];
                for (size_t d = 0; d < 3; ++d) m.x[3*w+d] = M.x[3*v+d];
                if ( not M.v.empty() ) for (size_t d = 0; d < 3; ++d) m.v[3*w+d] = M.v[3*v+d];
                for (size_t d = 0; d < M.values; ++d) m.more[M.values*w+d] = M.more[M.values*v+d];
                if ( not M.rho.empty() ) m.rho[w] = M.rho[v];
            }
            S->bytes = double( m.x.capacity() + m.mass.capacity() + m.rho.capacity() ) * 8. + double( m.tet.capacity() + m.v.capacity() + m.more.capacity() ) * 4. + double( m.bits.capacity() ) * 2.
                       + double( S->blocks.capacity() * sizeof( meshDeposit::SweepBlock ) );
            out.push_back( std::move( S ) );
        }
        return out;
    }

    // the next partition's blocks
    void cutTask(std::unique_lock<std::mutex> &lock)
    {
        Task const T = tasks[nextTask++];
        long const made = long( nextTask );
        ++cutting;
        making[size_t(T.pi)] = 1;
        Slices mine;
        bool const again = kept[size_t(T.pi)].is;
        if ( again )
        {
            mine.swap( kept[size_t(T.pi)].slices );
            keptBytes -= kept[size_t(T.pi)].bytes;
            kept[size_t(T.pi)] = Kept();
        }
        int const time = tessellated[size_t(T.pi)];                 // (how often it has been tessellated)
        if ( not again ) ++tessellated[size_t(T.pi)];
        bool const first = time == 0 and not again;
        std::vector<long> shifts( 1, T.shift );               // this period and those to come
        if ( --left[size_t(T.pi)] > 0 )
            for (size_t k = nextTask; k < tasks.size(); ++k) if ( tasks[k].pi == T.pi ) shifts.push_back( tasks[k].shift );
        lock.unlock();
        double const t0 = now();
        size_t tets = 0, flat = 0, merged = 0;
        flatDelaunay::Signs asked;
        double volume = 0.;
        if ( not again )
        {
            std::shared_ptr<Part> const P = tessellate( T.pi, T.shift, time );
            if ( P )
            {
                if ( not foreseen( T.pi, *P ) ) unforeseen( T.pi );
                tets = P->F->mesh.tets();
                flat = P->F->nFlatDropped;
                asked = P->F->signs;
                volume = P->F->lagVolume;
                merged = P->F->nMerged;
                mine = slices( *P, shifts );
            }
            else tets = size_t( -1 );
        }
        double const t1 = now();
        sweepOnly::taskMade( made, [this]()
        {
            std::lock_guard<std::mutex> look( m );
            return failed or not refused.empty() or ( cutting == 1 and depositing + writing == 0 and not complete() and depositable() < 0 and not mayCut() );
        } );
        lock.lock();
        tessSec += t1 - t0;
        --cutting;
        if ( tets == size_t( -1 ) ) return;                   // (refused)
        if ( not again )
        {
            nTets += tets;
            signs += asked;
            if ( first ) { volumeSum += volume; nFlat += flat; nMerged[size_t(T.pi)] = merged; }
            else ++nAgain;
            for (std::shared_ptr<Slice> &s : mine)
            {   // (counted as gone when the last piece lets go of it: always with the lock held)
                liveBytes += s->bytes;
                Slice *const raw = s.get();
                s = std::shared_ptr<Slice>( raw, [this, own = s](Slice *) mutable { liveBytes -= own->bytes; own.reset(); } );
            }
            peakBytes = std::max( peakBytes, liveBytes );
        }
        long const start = groupOf( T.lo );
        for (std::shared_ptr<Slice> const &s : mine)
            for (size_t k = 0; k < s->blocks.size(); ++k)
            {
                meshDeposit::SweepBlock const &B = s->blocks[k];
                if ( not reaches( B, T.shift ) ) continue;
                long const N = n[axis], shift = round ? ( ( B.first[axis] % N + N ) % N ) - B.first[axis] : T.shift;
                long const lo = B.first[axis] + shift, g = round ? 0 : groupOf( lo );
                if ( g < doneGroups or g < start ) unforeseen( T.pi );
                ++open[size_t(g)];
                ++nPieces;
                std::vector<Piece> &q = queue[size_t(g)];
                q.push_back( Piece{ std::min( lo + B.cells[axis] - 1, b - 1 ), uint32_t( k ), shift, s } );
                std::push_heap( q.begin(), q.end() );
            }
        if ( shifts.size() > 1 )
        {
            Kept later;
            later.is = true;
            for (std::shared_ptr<Slice> const &s : mine)
            {
                bool wanted = false;
                for (size_t k = 1; k < shifts.size(); ++k)
                    for (meshDeposit::SweepBlock const &B : s->blocks) wanted = wanted or reaches( B, shifts[k] );
                if ( not wanted ) continue;
                later.slices.push_back( s );
                later.bytes += s->bytes;
            }
            if ( keep[size_t(T.pi)] and ( store or keptBytes + later.bytes <= 1.2 * keepBytes ) )      // (the store has it once)
            {
                keptBytes += later.bytes;
                kept[size_t(T.pi)] = std::move( later );
            }
        }
        making[size_t(T.pi)] = 0;
        --open[size_t(start)];
        advance();
        if ( round and nextTask > size_t( cutting ) + 1 ) cut( nextTask - size_t( cutting ) - 1 );      // (this one's blocks are to come)
    }
    // whether the next task's partition is still in the making for an earlier one, which keeps it: with more threads than partitions
    // it would be tessellated twice, and the particle store has it once (loads)
    bool early() const { int const pi = tasks[nextTask].pi; return making[size_t(pi)] and keep[size_t(pi)]; }
    // the next task, within the memory or where nothing else can go on
    bool mayCut() const { return nextTask < tasks.size() and not early() and ( liveBytes + double( cutting + 1 ) * eachBytes <= roomBytes or cutting + depositing + writing == 0 ); }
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
        long const g0 = ( base - a ) / G, g1 = round ? 1 : std::min( groups(), g0 + held / G );      // ('round': all are in the first)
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
        ++depositing;
        lock.unlock();
        double const t0 = now();
        // (one partition's blocks after one another, in their order)
        std::sort( mine.begin(), mine.end(), [](Piece const &x, Piece const &y) { return x.part != y.part ? x.part < y.part : x.block < y.block; } );
        for (Piece const &p : mine)
            add( thread, p.part->mesh, p.part->blocks[p.block], p.shift );
        double const t1 = now();
        lock.lock();
        depositSec += t1 - t0;
        --depositing;
        open[size_t(g)] -= long( mine.size() );
        double const before = liveBytes;
        mine.clear();                         // (with the lock held: their slices are counted)
        if ( open[size_t(g)] == 0 ) advance();
        else if ( liveBytes < before ) wake.notify_all();     // (room for the next partition)
    }

    // the next group's planes can go: nothing that reaches them is left, and they (with the plane above, 'faces') are in the ring
    bool complete() const
    {
        if ( round ) return nextWrite < doneGroups;
        return nextWrite < doneGroups and ( not faces or nextWrite + 1 < doneGroups or doneGroups == groups() )
               and a + ( nextWrite + 1 ) * G + faces <= base + held;
    }

    // group g's planes
    void giveOut(std::unique_lock<std::mutex> &lock, int const thread)
    {
        if ( outgrown() ) { refused = OUTGROWN; wake.notify_all(); return; }      // (every plane before this group is right)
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
        planesGiven += planes;
        given( first, planes );
        sweepOnly::planesOut( planesGiven );
        advance();
    }

    // one thread's work: whole planes out, then all that the planes in the ring can take, and only then the next partition, so that few
    // tessellations wait; within their memory, or where nothing else can go on
    void work(int const thread)
    {
        std::unique_lock<std::mutex> lock( m );
        try
        {
            while ( not failed and refused.empty() and base < b )
            {
                long g = -1;
                if ( complete() and writing < ( round or keptEach > 0. ? threads : std::max( 1, ( threads + 1 ) / 2 ) ) ) giveOut( lock, thread );
                else if ( ( g = depositable() ) >= 0 ) depositSome( lock, thread, g );
                else if ( mayCut() ) cutTask( lock );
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
        kept.assign( size_t( plan.total ), Kept() );
        making.assign( size_t( plan.total ), 0 );
        tessellated.assign( size_t( plan.total ), 0 );
        keptBytes = 0.;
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
        CorePool::Hold const hold( evaluates or keeps ? threads - 1 : 0 );      // (points and files take no cores beside these)
        for (int t = 1; t < threads; ++t) team.emplace_back( [this, t] { work( t ); } );
        work( 0 );
        for (std::thread &t : team) t.join();
        for (auto &q : queue) q.clear();
        kept.clear();
        if ( failed ) std::rethrow_exception( failed );
    }

    // the most that waits in memory of the tessellations, in bytes, 'each' a point, with 'held' planes: of the partitions begun the part above the
    // ring (what the heir keeps of them: from the ring's first plane on); and what of those that begin before the box's end and go on at its
    // beginning can be kept meanwhile
    void waiting(long const planes, double const each, double &live, double &between) const
    {
        live = between = 0.;
        double above = 0., all = 0.;
        // (a slice goes when the ring holds its last block whole)
        double const inside = double( planes - G - THICK ) - 4. * double( n[axis] ) * spacing / double( plan.eulerLen[axis] );
        std::vector<long> begun( size_t( plan.total ), std::numeric_limits<long>::max() );
        for (Task const &t : tasks) begun[size_t(t.pi)] = std::min( begun[size_t(t.pi)], t.lo );
        for (long base = a; base < b; base += G)
        {
            double up = 0., on = 0., later = 0.;
            for (Task const &t : tasks)
                if ( t.lo < base + G )
                {
                    if ( t.hi <= base ) continue;
                    up += each * weight[size_t(t.pi)].points * spread[size_t(t.pi)].beyond( double( base ) + inside, double( b ), t.shift );
                    if ( keptEach > 0. ) on += keptEach * holds( t.pi ) * spread[size_t(t.pi)].beyond( double( base ), double( b ), t.shift );
                }
                else if ( begun[size_t(t.pi)] < base + G ) later += waits( t.pi, each ) * spread[size_t(t.pi)].beyond( double( a ), double( b ), t.shift );
            if ( planes < b - a ) above = std::max( above, up );      // (a ring of them all takes every block at once)
            all = std::max( all, on );
            between = std::max( between, later );
        }
        live = above + all;
    }

    // the partitions in the order the sweep asks for them, one that is not kept to the box's end as often as it comes (planMemory has been called)
    std::vector<int> loads() const
    {
        std::vector<int> order;
        std::vector<char> begun( size_t( plan.total ), 0 );
        for (Task const &t : tasks)
        {
            if ( not begun[size_t(t.pi)] or not keep[size_t(t.pi)] ) order.push_back( t.pi );
            begun[size_t(t.pi)] = 1;
        }
        return order;
    }

    // What each partition's tessellation takes: the bytes while it is made, and the points of what waits of it then
    struct Weight { double work = 0., points = 0.; };
    std::vector<Weight> weight;
    double holds(int const pi) const { return plan.holds.empty() ? particles / double( plan.total ) : plan.holds[size_t(pi)]; }      // its own particles
    // ... in waiting, for 'each' bytes a point, with what the heir keeps
    double waits(int const pi, double const each) const { return each * weight[size_t(pi)].points + keptEach * holds( pi ); }
    void weigh()
    {
        if ( not weight.empty() ) return;
        // with the particles within 3 spacings of a partition, 4 and more for whole stars; from the disk with its own list of particles, of a
        // box padded by the plan's spacings
        double grown = 1., read = 1.;
        for (int d = 0; d < 3; ++d)
        {
            double const side = double( plan.eulerLen[d] ) / spacing / double( plan.grid[d] );
            grown *= 1. + ( evaluates or keeps ? 9. : 6. ) / side;
            read *= 1. + 2. * double( plan.lagPadding[d] ) / spacing / side;
        }
        weight.resize( size_t( plan.total ) );
        for (size_t pi = 0; pi < weight.size(); ++pi)
        {
            double const own = holds( int( pi ) );
            weight[pi].points = own * grown;
            weight[pi].work = ( keeps ? 860. : 800. ) * own * grown + ( store ? own * read * double( sizeof( Particle_data ) ) : 0. );
        }
        if ( std::none_of( rooms.begin(), rooms.end(), [](PSStartGaps::Room const &r) { return r.sparse; } ) ) return;
        // Beside wide gaps: those of the box with all its padding, and what its spheres ask for beyond (some layer of the faces of all that lies
        // within their reach); the search for them has a tessellation of its own
        double base[3], length[3];
        for (int d = 0; d < 3; ++d) { base[d] = store ? double( state.options.boxCoordinates[2*d] ) : bins.base[d]; length[d] = double( plan.eulerLen[d] ); }
        PSStartCounts const counts( bins, base, length, store );
        for (size_t pi = 0; pi < weight.size(); ++pi)
        {
            if ( not rooms[pi].sparse ) continue;
            Box region, none;
            plan.regions( int( pi ), region, none );
            double const margin = plan.isPiece( int( pi ) ) ? 3. * std::min( spacing, plan.spacingIn( int( pi ) ) ) : std::max( std::max( padding[0], padding[1] ), padding[2] );
            double const at = counts.within( wider( region, margin ), false ), asked = 1.3 * std::cbrt( std::pow( counts.within( wider( region, rooms[pi].margin ), false ), 2. ) );
            weight[pi].points = plan.holds[pi] + asked;
            weight[pi].work = 1000. * ( ( plan.most > 0 ? std::min( at, double( plan.most ) ) : at ) + asked )
                              + ( store ? ( double( sizeof( Particle_data ) ) + 8. ) * counts.within( wider( region, share( int( pi ) ) ), true ) : 0. );
        }
    }
    // ... and of those that are made at a time: the heaviest ones (one in several periods can be made by two threads at once)
    double working() const
    {
        std::vector<double> work;
        for (Weight const &w : weight) work.push_back( w.work );
        std::sort( work.begin(), work.end(), std::greater<double>() );
        double sum = 0.;
        for (size_t t = 0; t < size_t( threads ); ++t) sum += work[t % work.size()];
        return sum;
    }

    // The planes held, for 'planeBytes' each beside the particles, the tessellations at work (each thread's) and those in waiting, within
    // 'budget': 'most' of them, else as near to it as fits from 'least' to 'top'. 'mayRound': or the whole period ('round'), where that
    // takes no more or less than a quarter of the budget: no block is then cut twice, at the period's end, and no tessellation waits. What
    // the whole takes; 'listTasks' has been called
    double planMemory(double const budget, double const planeBytes, long const most, long const least, long const top = 0, bool const mayRound = false)
    {
        weigh();
        double const N = particles;
        workBytes = working();
        double const fixed = ( store ? 0. : N * ( double( sizeof( Particle_data ) ) + 4. ) ) + workBytes + beside;
        double const each = ( stars ? 260. : 220. ) + 12. * tracer;      // (bytes per point of a tessellation in waiting)
        eachBytes = 0.;
        for (int pi = 0; pi < plan.total; ++pi) eachBytes = std::max( eachBytes, waits( pi, each ) );
        double live = 0., between = 0., need = 0.;
        auto const with = [&](long const planes)
        {
            waiting( planes, each, live, between );
            live += eachBytes * double( threads );        // (and the partitions that the threads are ahead with)
            return fixed + live + planeBytes * double( planes );
        };
        held = most;
        need = with( most );
        if ( need > budget )
        {
            long best = most;
            bool fits = false;
            for (long planes = least; planes <= std::max( most, top ); planes += G)
            {
                double const it = with( planes );
                bool const in = it <= budget, better = in != fits ? in : in ? std::labs( planes - most ) <= std::labs( best - most ) : it < need;
                if ( better ) { best = planes; need = it; fits = in; }
            }
            held = best;
            need = with( held );
        }
        double const free = std::max( 0., budget - need );
        keepBytes = std::min( free, 1.1 * between );
        roomBytes = live + keepBytes;
        // (the partitions with the least to keep first: so most of them are tessellated once)
        std::vector< std::pair<double, int> > later;
        std::vector<char> begun( size_t( plan.total ), 0 );
        for (Task const &t : tasks)
            if ( begun[size_t(t.pi)] ) later.push_back( { spread[size_t(t.pi)].beyond( double( a ), double( b ), t.shift ), t.pi } );
            else begun[size_t(t.pi)] = 1;
        std::sort( later.begin(), later.end() );
        keep.assign( size_t( plan.total ), 0 );
        double sum = 0.;
        bool const all = keepBytes < free;
        for (auto const &l : later) keep[size_t(l.second)] = ( sum += 1.1 * waits( l.second, each ) * l.first ) <= keepBytes or all;
        double const flat = fixed + eachBytes * double( threads ) + keptEach * N + planeBytes * double( n[axis] );
        if ( not mayRound or flat > std::max( need + keepBytes, 0.25 * budget ) ) return need + keepBytes;
        round = true;
        held = n[axis];
        roomBytes = eachBytes * double( threads ) + keptEach * N;
        keepBytes = 0.;
        return flat;
    }
};
} // namespace

// The particle store of a run opened anew for another sweep: its files are split for the one before, or used up. False: the disk has no room
// for it now, or it is not to be ('disk'), and the options are those of a run whose particles are still to be read
static bool psReopenStore(User_options &u, bool const disk = true)
{
    std::string none;
    if ( u.psParticleStore ) u.psParticleStore->close();       // (the sweep's own options hold it too: its files give the disk back now)
    u.psParticleStore.reset();
    u.psParticlesDeferred = u.psParticlesOnDisk = false;
    u.boxCoordinates = u.psBoxAsGiven;
    return disk and psOpenParticleStore( &u, autoTuneBudget( autoTunePhysicalRAM(), none ) );
}

// What the log says of more particles than a list in memory has numbers for; 'stays': what keeps them off the disk ("": nothing)
static std::string psTooMany(User_options const &u, size_t const N, std::string &stays)
{
    stays = u.psParticleStoreMode == "off" ? "'--particle-store off'" : u.psStoreNoRoom ? "no folder has the room ('--particle-store DIR' names another)" : psParticleStoreRefusal( u );
    return "memory has numbers for " + std::to_string( PSLagrangianBins::most() ) + " particles, and these are " + std::to_string( N )
           + ( stays.empty() ? "" : ", which the particle store does not take: " + stays );
}

// What the log says of a sweep that begins again since a sum has outgrown its 64 bits
static std::string psCoarserText(int const unit) { return ": the sweep begins again with sums in units of 2^" + std::to_string( unit - 36 ) + " of a mean cell's"; }

// The partitions of a sweep over N particles: some 72 particles a side, a second or two of tessellation each (larger ones where the disk
// holds the particles, each with those around it). Of a sweep along x: half as thick along it as they are wide, with as many particles.
// Less of a tessellation then waits above the planes in memory, and less is kept for the box's end.
// Kept ones are found again by their cut: the one whose files the folder has, else the same cubes wherever the particles are
static std::vector<size_t> psSweepPartitions(size_t const N, User_options const &u)
{
    int const asked = Env::integer( "LAMINA_STACK_PARTITIONS", 0 );
    if ( asked > 0 ) return std::vector<size_t>( size_t(NO_DIM), size_t( asked ) );
    bool const thin = u.psGridSweep and not u.psPointValues, kept = u.psGridSweep and psSweepKeeps( u );
    if ( std::array<int, 3> split; kept and autoTuneKeptSplit( u, split ) > 0 ) return std::vector<size_t>( split.begin(), split.end() );
    // (a stack's the same from the disk: its slices to the last digit too)
    double const side = std::cbrt( double( N ) ) / ( ( u.psParticleStore and u.psStackFile.empty() ) or kept ? 84. : 72. );
    if ( kept ) return std::vector<size_t>( size_t(NO_DIM), size_t( std::max( 2L, std::lround( side ) ) ) );
    std::vector<size_t> out;
    for (int d = 0; d < NO_DIM; ++d)
        out.push_back( size_t( std::max( 2L, std::lround( not thin ? side : d == 0 ? side * std::cbrt( 4. ) : side * std::cbrt( 0.5 ) ) ) ) );
    return out;
}
#endif
