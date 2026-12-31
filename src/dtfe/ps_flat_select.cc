// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: the particles of a
// partition without CGAL's structures (CGAL_triangulation/ps_flat_partition.h): the run's particles binned once by their
// Lagrangian position, a padded box read from the bins, and the partition with as much padding as it turns out to need; where the
// initial positions leave wide gaps, with the particles that its own spheres ask for.

#if NO_DIM==3

// The particles by the cell of a coarse Lagrangian grid over one period that they lie in
struct PSLagrangianBins
{
    // so many particles in memory have no 32-bit numbers left (LAMINA_TEST_MOST_PARTICLES: of a test)
    static size_t most() { static size_t const n = size_t( Env::integer( "LAMINA_TEST_MOST_PARTICLES", 0xffffffffL ) ); return n; }

    double base[3], length[3], width[3];
    long cells[3] = { 1, 1, 1 };
    std::vector<uint32_t> start32;            // (start of each cell's run in 'index')
    std::vector<uint32_t> index;
    bool on = false;
    // For those who look for the particle nearest to a place (PSFlatClosure): which blocks of 2^k cells a side hold any, k = 0, 1, ... up to one
    // block; and the cells with more than a few (some 250 where the starts are even; thousands in a zoom simulation, or where they fill a corner of
    // the box) as k-d trees. Each made when the first one asks
    struct Crowd
    {
        struct Node { float lo[3], hi[3]; uint32_t a, b, right; };      // the box around the particles a .. b - 1 of 'index', from the cell's corner; its halves are the next node and 'right' (0: none)
        std::once_flag made;
        std::vector<Node> node;
        std::vector<uint32_t> index;
    };
    struct Search
    {
        std::once_flag made;
        struct Level { long n[3]; std::vector<char> any; };
        std::vector<Level> level;
        std::vector<uint32_t> of;                              // of each cell: 0, or 1 + the number of its crowd
        std::unique_ptr<Crowd[]> crowd;
    };
    std::shared_ptr<Search> search;

    // the whole number of periods a position lies above the period [base, base + length)
    long periods(int const d, double const x) const { return long( std::floor( ( x - base[d] ) / length[d] ) ); }
    size_t cellOf(Particle_data const &p) const
    {
        size_t c = 0;
        for (int d = 0; d < 3; ++d)
        {
            double const x = double( p.lagPos[d] );
            long i = long( ( x - double( periods( d, x ) ) * length[d] - base[d] ) / width[d] );
            i = std::max( 0L, std::min( cells[d] - 1, i ) );
            c = c * size_t( cells[d] ) + size_t( i );
        }
        return c;
    }
    // about 250 particles to a cell; two passes over the particles on 'threads' threads, each cell's run in the particles' order.
    // ('all': the run's particles, where the list is one partition's share: the same cells, so the same order as with all in memory)
    template <class List>
    void build(List const &p, PSPartitionPlan const &plan, int const threads, size_t const all = 0)
    {
        size_t const N = p.size();
        on = N > 0 and N < most();
        search.reset( new Search );
        if ( not on ) return;
        long const per = PSStartMarks::perAxis( std::max( N, all ) );
        for (int d = 0; d < 3; ++d)
        {
            length[d] = double( plan.eulerLen[d] );
            base[d] = double( plan.seam[d] ) - length[d];
            cells[d] = per;
            width[d] = length[d] / double( per );
        }
        size_t const nc = size_t( per ) * size_t( per ) * size_t( per );
        int const T = int( std::max<size_t>( 1, std::min<size_t>( size_t( std::max( 1, threads ) ), N / 65536 + 1 ) ) );
        std::vector< std::vector<uint32_t> > count( static_cast<size_t>( T ) );
        index.resize( N );
        start32.assign( nc + 1, 0 );
        auto const team = [&](auto const &work)
        {
            std::vector<std::thread> pool;
            for (int t = 1; t < T; ++t) pool.emplace_back( work, t );
            work( 0 );
            for (std::thread &x : pool) x.join();
        };
        std::vector<uint32_t> cell( N );
        team( [&](int const t)
        {
            std::vector<uint32_t> &h = count[size_t( t )];
            h.assign( nc, 0 );
            for (size_t i = N * size_t( t ) / size_t( T ); i < N * size_t( t + 1 ) / size_t( T ); ++i) ++h[cell[i] = uint32_t( cellOf( p[i] ) )];
        } );
        uint32_t at = 0;
        for (size_t c = 0; c < nc; ++c)
        {
            start32[c] = at;
            for (int t = 0; t < T; ++t) { uint32_t const k = count[size_t( t )][c]; count[size_t( t )][c] = at; at += k; }
        }
        start32[nc] = at;
        team( [&](int const t)
        {
            std::vector<uint32_t> &h = count[size_t( t )];
            for (size_t i = N * size_t( t ) / size_t( T ); i < N * size_t( t + 1 ) / size_t( T ); ++i) index[h[cell[i]]++] = uint32_t( i );
        } );
    }

    Search const &searched() const
    {
        Search &S = *search;
        std::call_once( S.made, [&]()
        {
            S.of.assign( start32.size() - 1, 0 );
            S.level.push_back( { { cells[0], cells[1], cells[2] }, std::vector<char>( S.of.size() ) } );
            uint32_t crowds = 0;
            for (size_t c = 0; c < S.of.size(); ++c)
            {
                uint32_t const n = start32[c+1] - start32[c];
                S.level[0].any[c] = n > 0;
                if ( n > 64 ) S.of[c] = ++crowds;
            }
            S.crowd.reset( new Crowd[crowds] );
            while ( S.level.back().any.size() > 1 )
            {
                Search::Level const &low = S.level.back();
                Search::Level up;
                for (int d = 0; d < 3; ++d) up.n[d] = ( low.n[d] + 1 ) / 2;
                up.any.assign( size_t( up.n[0] * up.n[1] * up.n[2] ), 0 );
                for (long i = 0; i < low.n[0]; ++i) for (long j = 0; j < low.n[1]; ++j) for (long k = 0; k < low.n[2]; ++k)
                    if ( low.any[size_t( ( i * low.n[1] + j ) * low.n[2] + k )] ) up.any[size_t( ( i / 2 * up.n[1] + j / 2 ) * up.n[2] + k / 2 )] = 1;
                S.level.push_back( std::move( up ) );
            }
        } );
        return S;
    }
    // the tree of a cell, or null for one with a few particles
    template <class List>
    Crowd const *crowdOf(List const &p, size_t const cell) const
    {
        Search const &S = searched();
        if ( S.of[cell] == 0 ) return nullptr;
        Crowd &C = S.crowd[S.of[cell] - 1];
        std::call_once( C.made, [&]()
        {
            struct At { float x[3]; uint32_t i; };
            uint32_t const n = start32[cell+1] - start32[cell];
            std::vector<At> at( n );
            long const where[3] = { long( cell / size_t( cells[2] ) / size_t( cells[1] ) ), long( cell / size_t( cells[2] ) % size_t( cells[1] ) ), long( cell % size_t( cells[2] ) ) };
            for (uint32_t j = 0; j < n; ++j)
            {
                at[j].i = index[start32[cell] + j];
                for (int d = 0; d < 3; ++d)
                {
                    double const x = double( p[at[j].i].lagPos[d] );
                    at[j].x[d] = float( x - double( periods( d, x ) ) * length[d] - base[d] - double( where[d] ) * width[d] );
                }
            }
            // halved along the longest side of the box around them, down to a few
            struct Open { uint32_t a, b, parent; };            // (parent: 1 + the node whose 'right' it is)
            std::vector<Open> open( 1, Open{ 0, n, 0 } );
            while ( not open.empty() )
            {
                Open const o = open.back();
                open.pop_back();
                if ( o.parent ) C.node[o.parent - 1].right = uint32_t( C.node.size() );
                Crowd::Node N{ { 1e30f, 1e30f, 1e30f }, { -1e30f, -1e30f, -1e30f }, o.a, o.b, 0 };
                for (uint32_t j = o.a; j < o.b; ++j) for (int d = 0; d < 3; ++d) { N.lo[d] = std::min( N.lo[d], at[j].x[d] ); N.hi[d] = std::max( N.hi[d], at[j].x[d] ); }
                C.node.push_back( N );
                if ( o.b - o.a <= 16 ) continue;
                int d = 0;
                for (int k = 1; k < 3; ++k) if ( N.hi[k] - N.lo[k] > N.hi[d] - N.lo[d] ) d = k;
                uint32_t const mid = ( o.a + o.b ) / 2;
                std::nth_element( at.begin() + o.a, at.begin() + mid, at.begin() + o.b, [d](At const &x, At const &y) { return x.x[d] != y.x[d] ? x.x[d] < y.x[d] : x.i < y.i; } );
                open.push_back( { mid, o.b, uint32_t( C.node.size() ) } );
                open.push_back( { o.a, mid, 0 } );             // (the next node)
            }
            C.index.resize( n );
            for (uint32_t j = 0; j < n; ++j) C.index[j] = at[j].i;
        } );
        return &C;
    }

    // the numbers, in rising order, of all particles in the cells that reach into [lo, hi] (at any whole number of periods, and with
    // room for the rounding of a Real); false where they are no small part of all
    bool near(double const (&lo)[3], double const (&hi)[3], std::vector<uint32_t> &out) const
    {
        out.clear();
        long first[3], n[3];
        for (int d = 0; d < 3; ++d)
        {
            double const slack = 1e-3 * width[d] + 1e-6 * std::max( std::fabs( lo[d] ), std::fabs( hi[d] ) );
            first[d] = long( std::floor( ( lo[d] - slack - base[d] ) / width[d] ) );
            n[d] = std::min( cells[d], long( std::floor( ( hi[d] + slack - base[d] ) / width[d] ) ) - first[d] + 1 );
        }
        if ( 4 * n[0] * n[1] * n[2] > cells[0] * cells[1] * cells[2] ) return false;
        auto const cell = [&](int const d, long const i) { long const m = ( first[d] + i ) % cells[d]; return size_t( m < 0 ? m + cells[d] : m ); };
        for (long i = 0; i < n[0]; ++i)
            for (long j = 0; j < n[1]; ++j)
                for (long k = 0; k < n[2]; ++k)
                {
                    size_t const c = ( cell( 0, i ) * size_t( cells[1] ) + cell( 1, j ) ) * size_t( cells[2] ) + cell( 2, k );
                    out.insert( out.end(), index.begin() + long( start32[c] ), index.begin() + long( start32[c+1] ) );
                }
        std::sort( out.begin(), out.end() );
        return true;
    }

    // particle P in the image that is 'image' whole periods above the period that starts at 'base'
    void place(Particle_data const &P, long const (&image)[3], double (&q)[3], double (&e)[3]) const
    {
        for (int d = 0; d < 3; ++d)
        {
            double const l = double( P.lagPos[d] ), shift = double( image[d] - periods( d, l ) ) * length[d];
            q[d] = l + shift;
            e[d] = double( P.pos[d] ) + shift;
        }
    }
    // ... into place n of the partition's arrays, which have it
    static void put(PSFlatPartition &F, size_t const n, Particle_data const &P, double const (&q)[3], double const (&e)[3])
    {
        for (size_t d = 0; d < 3; ++d) { F.lag[3*n+d] = q[d]; F.pos[3*n+d] = e[d]; F.vel[3*n+d] = float( const_cast<Particle_data &>( P ).velocity( int( d ) ) ); }
        F.weight[n] = float( const_cast<Particle_data &>( P ).weight() );
        if ( F.keep or F.named ) F.id[n] = const_cast<Particle_data &>( P ).particleID();
        for (size_t j = 0; ( F.keep or F.tracer ) and j < noScalarComp; ++j) F.scalar[noScalarComp*n+j] = float( const_cast<Particle_data &>( P ).scalar( int( j ) ) );
    }
    static void room(PSFlatPartition &F, size_t const n)
    {
        F.lag.resize( 3 * n ); F.pos.resize( 3 * n ); F.vel.resize( 3 * n ); F.weight.resize( n );
        if ( F.keep or F.named ) F.id.resize( n );
        if ( F.keep or F.tracer ) F.scalar.resize( size_t( noScalarComp ) * n );
    }

    // every particle, periodic copies as exact shifts, whose Lagrangian position lies in [lo, hi), into the partition's arrays. False: more
    // than 'most'
    template <class List>
    bool select(List const &p, double const (&lo)[3], double const (&hi)[3], PSFlatPartition &F, size_t const most) const
    {
        F.n = 0;
        double expect = double( p.size() ) * 1.1;
        for (int d = 0; d < 3; ++d) { F.padLo[d] = lo[d]; F.padHi[d] = hi[d]; expect *= ( hi[d] - lo[d] ) / length[d]; }
        size_t have = std::min( size_t( expect ), most ) + 1024;
        room( F, have );
        // per axis: the cells that reach into the box, with the period they do it in
        std::vector< std::pair<long, long> > reach[3];
        for (int d = 0; d < 3; ++d)
        {
            double const slack = 1e-6 * width[d];
            long const a = long( std::floor( ( lo[d] - slack - base[d] ) / width[d] ) ), b = long( std::floor( ( hi[d] + slack - base[d] ) / width[d] ) );
            for (long i = a; i <= b; ++i)
            {
                long const m = i >= 0 ? i / cells[d] : -( ( cells[d] - 1 - i ) / cells[d] );
                reach[d].push_back( { i - m * cells[d], m } );
            }
        }
        size_t n = 0;
        for (auto const &x : reach[0]) for (auto const &y : reach[1]) for (auto const &z : reach[2])
        {
            size_t const c = ( size_t( x.first ) * size_t( cells[1] ) + size_t( y.first ) ) * size_t( cells[2] ) + size_t( z.first );
            long const image[3] = { x.second, y.second, z.second };
            size_t const a = start32[c], b = start32[c+1];
            if ( n > most ) return false;
            if ( n + ( b - a ) > have ) { have = ( n + ( b - a ) ) * 5 / 4; room( F, have ); }
            for (size_t k = a; k < b; ++k)
            {
                if ( k + 12 < b ) { __builtin_prefetch( &p[index[k+12]] ); __builtin_prefetch( reinterpret_cast<char const *>( &p[index[k+12]] ) + 64 ); }
                Particle_data const &P = p[index[k]];
                double q[3], e[3];
                place( P, image, q, e );
                bool in = true;
                for (int d = 0; d < 3; ++d) in = in and q[d] >= lo[d] and q[d] < hi[d];
                if ( in ) put( F, n++, P, q, e );
            }
        }
        room( F, n );
        F.n = n;
        return n <= most;
    }
};

/* Where the initial positions leave gaps, and how far around a partition one must look for that. A sphere of the tessellation is free of
   particles, so its radius is at most the distance from its centre to the nearest one. That distance is bounded here over the box, from
   the cells of a grid of some 1.6 mean spacings that hold a particle at all. */
struct PSStartGaps
{
    // How far beyond a partition's box the corners of its tetrahedra lie at most, and the spheres of all tetrahedra around these
    // corners ('keep': and of those around the corners of these)
    struct Room { double reach = 0., margin = 0.; bool sparse = false; };

    double base[3], length[3], floor = 0.;       // (floor: the bound where every cell has a particle)
    long n[3] = { 0, 0, 0 };                     // blocks of these cells ...
    struct Gap { double radius; uint32_t block; };
    std::vector<Gap> gaps;                       // ... with an empty one: the bound over each, the largest first

    void build(PSStartMarks const &M, double const (&from)[3], double const (&len)[3])
    {
        long const E = PSStartMarks::EACH, fine = E * M.cells, step = ( fine + 255 ) / 256, m = ( fine + step - 1 ) / step;
        double w[3], f = 0.;
        for (int d = 0; d < 3; ++d)
        {
            base[d] = from[d]; length[d] = len[d];
            f += ( len[d] / double( fine ) ) * ( len[d] / double( fine ) );
            w[d] = len[d] / double( fine ) * double( step );
        }
        floor = std::sqrt( f );
        gaps.clear();
        if ( std::all_of( M.bits.begin(), M.bits.end(), [](uint64_t const b) { return b == ~uint64_t( 0 ); } ) ) return;
        // the squared distance from anywhere in a cell to anywhere in the nearest one with a particle: axis after axis
        size_t const all = size_t( m ) * size_t( m ) * size_t( m );
        std::vector<float> D( all, 1e30f ), line;
        std::vector<char> empty( all, 0 );
        for (size_t c = 0; c < M.bits.size(); ++c)
            for (unsigned b = 0; b < 64; ++b)
            {
                long const C = M.cells, at = long( c ), i = at / ( C * C ) * E + b / 16, j = at / C % C * E + b / 4 % 4, k = at % C * E + b % 4;
                size_t const to = size_t( ( ( i / step ) * m + j / step ) * m + k / step );
                if ( M.bits[c] >> b & 1 ) D[to] = 0.f; else empty[to] = 1;
            }
        for (int d = 2; d >= 0; --d)
        {
            size_t const stride = d == 2 ? 1 : d == 1 ? size_t( m ) : size_t( m * m );
            parallelRanges( all / size_t( m ), dtfeOmpMax(), [&](size_t const a, size_t const b)
            {
                std::vector<float> in( static_cast<size_t>( m ) );
                for (size_t l = a; l < b; ++l)
                {
                    size_t const at = l / stride * stride * size_t( m ) + l % stride;
                    for (size_t i = 0; i < size_t( m ); ++i) in[i] = D[at + i * stride];
                    for (long i = 0; i < m; ++i)
                    {
                        float best = 1e30f;
                        for (long g = 0; 2 * g <= m; ++g)
                        {
                            float const s = float( double( g + 1 ) * w[d] ), far = s * s;
                            if ( far >= best ) break;
                            best = std::min( best, far + std::min( in[size_t( ( i + g ) % m )], in[size_t( ( i - g + m ) % m )] ) );
                        }
                        D[at + size_t( i ) * stride] = best;
                    }
                }
            } );
        }
        // blocks of them, 64 a side at most
        long const side = ( m + 63 ) / 64;
        for (long &k : n) k = ( m + side - 1 ) / side;
        std::vector<float> most( size_t( n[0] * n[1] * n[2] ), 0.f );
        for (long i = 0; i < m; ++i) for (long j = 0; j < m; ++j) for (long k = 0; k < m; ++k)
        {
            size_t const c = size_t( ( i * m + j ) * m + k );
            // (a cell of full ones among such: the floor holds)
            if ( float &x = most[size_t( ( ( i / side ) * n[1] + j / side ) * n[2] + k / side )]; empty[c] ) x = std::max( x, D[c] );
        }
        for (int d = 0; d < 3; ++d) block[d] = w[d] * double( side );
        for (size_t c = 0; c < most.size(); ++c)
            if ( double const r = 1.000001 * std::sqrt( double( most[c] ) ); r > floor ) gaps.push_back( { r, uint32_t( c ) } );
        std::sort( gaps.begin(), gaps.end(), [](Gap const &a, Gap const &b) { return a.radius != b.radius ? a.radius > b.radius : a.block < b.block; } );
    }

    // the particles in memory
    void build(std::vector<Particle_data> const &p, double const (&from)[3], double const (&len)[3], int const threads)
    {
        PSStartMarks M;
        M.empty( p.size() );
        {
            std::vector<std::atomic<uint64_t>> marked( M.bits.size() );
            parallelRanges( p.size(), threads, [&](size_t const i0, size_t const i1)
            {
                for (size_t i = i0; i < i1; ++i)
                {
                    double const q[3] = { double( p[i].lagPos[0] ), double( p[i].lagPos[1] ), double( p[i].lagPos[2] ) };
                    M.mark( q, from, len, marked );
                }
            } );
            for (size_t k = 0; k < marked.size(); ++k) M.bits[k] = marked[k];
        }
        build( M, from, len );
    }

    // the most that a sphere's radius can be that comes within 'far' of the box
    double radius(Box const &box, double const far) const
    {
        for (Gap const &g : gaps)
        {
            long const at[3] = { long( g.block ) / ( n[1] * n[2] ), long( g.block ) / n[2] % n[1], long( g.block ) % n[2] };
            double away = 0.;
            for (int d = 0; d < 3; ++d)
            {
                double const mid = 0.5 * ( double( box.coords[2*d] ) + double( box.coords[2*d+1] ) ), half = 0.5 * ( double( box.coords[2*d+1] ) - double( box.coords[2*d] ) );
                double x = base[d] + ( double( at[d] ) + 0.5 ) * block[d] - mid;
                x = std::max( 0., std::fabs( x - length[d] * std::nearbyint( x / length[d] ) ) - half - 0.5 * block[d] );
                away += x * x;
            }
            if ( std::sqrt( away ) <= g.radius + far ) return g.radius;
        }
        return floor;
    }
    // (a tetrahedron's centroid is within its sphere, and no corner of it farther from there than one and a half of its radius)
    Room of(Box const &box, bool const keep, double const spacing) const
    {
        Room R;
        double const r = radius( box, 0. );
        R.reach = 1.5 * r;
        R.margin = R.reach + 2. * radius( box, R.reach );
        if ( keep ) R.margin += 2. * radius( box, R.margin );
        R.sparse = r > 3.9 * spacing;
        return R;
    }
private:
    double block[3] = { 1., 1., 1. };
};

// How many particles start in a box, from the counts of a coarse grid's cells, spread evenly over each
struct PSStartCounts
{
    double base[3], length[3], width[3];
    long n[3];
    std::vector<double> below;                   // those in the cells before (i, j, k) along every axis, (n[0] + 1) x (n[1] + 1) x (n[2] + 1)

    PSStartCounts(PSLagrangianBins const &bins, double const (&from)[3], double const (&len)[3], PSParticleStore const *const store)
    {
        for (int d = 0; d < 3; ++d)
        {
            base[d] = from[d]; length[d] = len[d];
            n[d] = store ? long( PSParticleStore::COARSE ) : bins.cells[d];
            width[d] = len[d] / double( n[d] );
        }
        below.assign( size_t( n[0] + 1 ) * size_t( n[1] + 1 ) * size_t( n[2] + 1 ), 0. );
        size_t c = 0;
        for (long i = 1; i <= n[0]; ++i) for (long j = 1; j <= n[1]; ++j)
        {
            double row = 0.;
            for (long k = 1; k <= n[2]; ++k, ++c)
            {
                row += store ? double( store->coarseCount[c] ) : double( bins.start32[c+1] - bins.start32[c] );
                below[at( i, j, k )] = row + below[at( i - 1, j, k )] + below[at( i, j - 1, k )] - below[at( i - 1, j - 1, k )];
            }
        }
    }
    size_t at(long const i, long const j, long const k) const { return ( size_t( i ) * size_t( n[1] + 1 ) + size_t( j ) ) * size_t( n[2] + 1 ) + size_t( k ); }

    // 'once': a particle with several periodic copies in the box counts as one
    double within(Box const &box, bool const once) const
    {
        std::vector< std::pair<double, double> > part[3];      // (the box in the period, in cells)
        for (int d = 0; d < 3; ++d)
        {
            double lo = double( box.coords[2*d] ) - base[d], hi = double( box.coords[2*d+1] ) - base[d];
            if ( once and hi - lo > length[d] ) { lo = 0.; hi = length[d]; }
            for (double p = std::floor( lo / length[d] ); p * length[d] < hi; p += 1.)
                part[d].push_back( { std::max( 0., lo - p * length[d] ) / width[d], std::min( length[d], hi - p * length[d] ) / width[d] } );
        }
        double sum = 0.;
        for (auto const &x : part[0]) for (auto const &y : part[1]) for (auto const &z : part[2])
            sum += upTo( x.second, y.second, z.second ) - upTo( x.first, y.second, z.second ) - upTo( x.second, y.first, z.second ) - upTo( x.second, y.second, z.first )
                   + upTo( x.first, y.first, z.second ) + upTo( x.first, y.second, z.first ) + upTo( x.second, y.first, z.first ) - upTo( x.first, y.first, z.first );
        return std::max( 0., sum );
    }
private:
    double upTo(double const x, double const y, double const z) const
    {
        double const p[3] = { x, y, z };
        long i[3];
        double f[3];
        for (int d = 0; d < 3; ++d) { i[d] = std::max( 0L, std::min( n[d] - 1, long( p[d] ) ) ); f[d] = p[d] - double( i[d] ); }
        double sum = 0.;
        for (int h = 0; h < 8; ++h)
            sum += ( h & 4 ? f[0] : 1. - f[0] ) * ( h & 2 ? f[1] : 1. - f[1] ) * ( h & 1 ? f[2] : 1. - f[2] ) * below[at( i[0] + ( h >> 2 & 1 ), i[1] + ( h >> 1 & 1 ), i[2] + ( h & 1 ) )];
        return sum;
    }
};

/* A partition with the particles that its tetrahedra ask for, beyond those of its padded box: each tetrahedron that comes near the box or
   ends at a corner of one of its own must have a circumsphere without a particle that is not here, and one that has such a particle in it
   takes the deepest. 'have': how far around the partition the particles in 'p' are all there are */
template <class List>
struct PSFlatClosure
{
    List const &p;
    PSLagrangianBins const &bins;
    PSFlatPartition &F;
    double own[2][3], known[2][3];           // the partition's box; the one that all particles of are at hand
    std::unordered_set<uint64_t> added;      // the particles beyond the padded box: number and image
    std::vector<double> more;                // ... those that the tessellation has yet to take

    PSFlatClosure(List const &list, PSLagrangianBins const &b, PSFlatPartition &f, Box const &region, double const have) : p( list ), bins( b ), F( f )
    {
        for (int d = 0; d < 3; ++d)
        {
            own[0][d] = double( region.coords[2*d] ); own[1][d] = double( region.coords[2*d+1] );
            known[0][d] = own[0][d] - have; known[1][d] = own[1][d] + have;
        }
    }

    // A cell's circumsphere, told from one of its corners: where a place x lies follows from w = x - 'at' by |w|^2 - 2 w.o ('power': below 0 inside), which
    // near that corner is good to rounding however large the sphere; 'error': of o. False where the arithmetic cannot tell it: a sliver, its four points
    // all but on one circle, whose sphere lies in those of its neighbours
    struct Sphere
    {
        double at[3], o[3], r, error;
        bool of(flatDelaunay::Tessellation const &T, size_t const c)
        {
            int32_t const *const v = T.at( c ).v;
            int first = 0;
            while ( first < 3 and T.isOuter( v[first] ) ) ++first;
            std::copy( T.point( size_t( v[first] ) ), T.point( size_t( v[first] ) ) + 3, at );
            double t[3][3], l2[3], S = 0., P = 1., det = 0.;
            for (int a = 0; a < 3; ++a)
            {
                double const *const x = T.point( size_t( v[a < first ? a : a + 1] ) );
                l2[a] = 0.;
                for (int d = 0; d < 3; ++d) { t[a][d] = x[d] - at[d]; l2[a] += t[a][d] * t[a][d]; }
                S += std::sqrt( l2[a] ); P *= std::sqrt( l2[a] );
            }
            double N[3], r2 = 0.;
            for (int d = 0; d < 3; ++d)
            {
                int const e = ( d + 1 ) % 3, f = ( d + 2 ) % 3;
                double X[3];
                for (int a = 0; a < 3; ++a) { double const *const m = t[( a + 1 ) % 3], *const n = t[( a + 2 ) % 3]; X[a] = m[e] * n[f] - m[f] * n[e]; }
                N[d] = l2[0] * X[0] + l2[1] * X[1] + l2[2] * X[2];
                det += t[0][d] * X[0];
            }
            for (int d = 0; d < 3; ++d) { o[d] = 0.5 * N[d] / det; r2 += o[d] * o[d]; }
            r = std::sqrt( r2 );
            // (rounding by the terms' sizes, as in flat_delaunay.cc, with twice the room)
            error = 1.1102230246251565e-16 * ( P * ( 20. * S + 23. * r ) / std::fabs( det ) + 8. * r );
            return std::isfinite( r ) and error < 1e-3 * r;
        }
        // the power of a place, and how far off that can be
        double power(double const (&w)[3], double &off) const
        {
            double const w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], l = std::sqrt( w2 );
            off = l * ( 2. * error + 2e-15 * ( l + r ) );
            return w2 - 2. * ( w[0] * o[0] + w[1] * o[1] + w[2] * o[2] );
        }
        // whether a point lies in the sphere, ties as in the tessellation
        bool holds(flatDelaunay::Tessellation const &T, size_t const c, double const *const q, flatDelaunay::Signs &signs) const
        {
            double const w[3] = { q[0] - at[0], q[1] - at[1], q[2] - at[2] };
            double off;
            double const s = power( w, off );
            if ( std::fabs( s ) > off ) return s < 0.;
            int32_t const *const v = T.at( c ).v;
            return flatDelaunay::exactInSphere( T.point( size_t( v[0] ) ), T.point( size_t( v[1] ) ), T.point( size_t( v[2] ) ), T.point( size_t( v[3] ) ), q, signs ) > 0;
        }
        // whether a box may reach into it
        bool meets(double const (&lo)[3], double const (&hi)[3]) const
        {
            double w[3], far[3], off;
            for (int d = 0; d < 3; ++d)
            {
                w[d] = std::max( lo[d] - at[d], std::min( hi[d] - at[d], o[d] ) );
                far[d] = std::max( std::fabs( lo[d] - at[d] ), std::fabs( hi[d] - at[d] ) );
            }
            power( far, off );
            double none;
            return power( w, none ) < off;
        }
    };

    // Whether a particle that is not here lies in the cell's circumsphere (FOUND; 'take': it is added), or may lie there: where the particles
    // are not at hand. Of several the one nearest to the sphere's centre; in a sphere far larger than the bins, nearest to the cell. The bounds of
    // the sphere are another tessellation's own for the same cell: one that 'take' found clear stays so without
    enum Answer { CLEAR, FOUND, BEYOND };
    struct Look                                                // a part of the bins' search yet to look at, in one image: a block of cells, or a node of a cell's tree
    {
        double away2;                                          // (at least so far from there)
        int32_t image[3], at[3];
        int32_t level;                                         // the block's; -1: of the tree
        uint32_t node;
        bool operator<(Look const &o) const { return away2 > o.away2; }      // (heaps: the nearest on top)
    };
    Answer finds(flatDelaunay::Tessellation const &T, size_t const c, bool const take)
    {
        Sphere sphere;
        if ( not sphere.of( T, c ) ) return CLEAR;
        double const r = sphere.r, centre[3] = { sphere.at[0] + sphere.o[0], sphere.at[1] + sphere.o[1], sphere.at[2] + sphere.o[2] };
        bool all = true;                                       // (in the padded box, whose particles are here)
        for (int d = 0; d < 3; ++d) all = all and centre[d] - 1.001 * r > F.padLo[d] and centre[d] + 1.001 * r < F.padHi[d];
        if ( all ) return CLEAR;
        // (one that waits to be added changes this cell too: enough, or all cells beside a crowd would look for others)
        for (size_t i = 0; take and i < more.size(); i += 3)
            if ( sphere.holds( T, c, &more[i], F.signs ) ) return FOUND;
        double g[3] = { 0., 0., 0. }, k = 0.;
        for (int32_t const v : T.at( c ).v)
            if ( not T.isOuter( v ) ) { for (int d = 0; d < 3; ++d) g[d] += T.point( size_t( v ) )[d]; k += 1.; }
        for (double &x : g) x /= std::max( k, 1. );
        bool small = true;
        for (int d = 0; d < 3; ++d) small = small and r < 1.5 * bins.width[d];
        if ( small or k < 1. ) std::copy( centre, centre + 3, g );

        PSLagrangianBins::Search const &S = bins.searched();
        std::vector<Look> open;
        open.reserve( 128 );
        // what may hold one: it reaches into the sphere, and out of the padded box, and is not where none are at hand
        auto const put = [&](Look &L, double const (&lo)[3], double const (&hi)[3])
        {
            bool out = false;
            double from[3], to[3];
            L.away2 = 0.;
            for (int d = 0; d < 3; ++d)
            {
                double const slack = 1e-6 * bins.width[d], a = lo[d] - slack, b = hi[d] + slack;
                double const near = std::max( std::max( a - g[d], g[d] - b ), 0. );
                if ( a > known[1][d] or b < known[0][d] ) return;
                from[d] = a; to[d] = b;
                L.away2 += near * near;
                out = out or a < F.padLo[d] or b >= F.padHi[d];
            }
            if ( not out or not sphere.meets( from, to ) ) return;
            open.push_back( L );
            std::push_heap( open.begin(), open.end() );
        };
        auto const block = [&](Look &L)
        {
            double lo[3], hi[3];
            long const side = 1L << L.level;
            for (int d = 0; d < 3; ++d)
            {
                double const from = bins.base[d] + double( L.image[d] ) * bins.length[d];
                lo[d] = from + double( L.at[d] * side ) * bins.width[d];
                hi[d] = from + double( std::min( bins.cells[d], ( L.at[d] + 1 ) * side ) ) * bins.width[d];
            }
            put( L, lo, hi );
        };
        auto const node = [&](Look const &of, PSLagrangianBins::Crowd const &C, uint32_t const n)
        {
            Look L = of;
            L.level = -1;
            L.node = n;
            double lo[3], hi[3];
            for (int d = 0; d < 3; ++d)
            {
                double const from = bins.base[d] + double( L.image[d] ) * bins.length[d] + double( L.at[d] ) * bins.width[d];
                lo[d] = from + double( C.node[n].lo[d] );
                hi[d] = from + double( C.node[n].hi[d] );
            }
            put( L, lo, hi );
        };

        bool found = false;
        double best = 1e300, bq[3] = {}, be[3] = {};
        uint32_t which = 0;
        uint64_t bestKey = 0;
        auto const add = [&](uint32_t const i, uint64_t const key, double const (&q)[3], double const (&e)[3])
        {
            if ( not added.insert( key ).second ) return;
            more.insert( more.end(), q, q + 3 );
            PSLagrangianBins::room( F, F.n + 1 );
            PSLagrangianBins::put( F, F.n++, p[i], q, e );
        };
        // these particles, in this image (true: one lies in it, which is all that is asked)
        auto const look = [&](uint32_t const *const from, uint32_t const *const end, long const (&image)[3])
        {
            for (uint32_t const *j = from; j < end; ++j)
            {
                uint32_t const i = *j;
                double q[3], e[3], near = 0.;
                bins.place( p[i], image, q, e );
                bool here = true, there = true;
                for (int d = 0; d < 3; ++d)
                {
                    near += ( q[d] - g[d] ) * ( q[d] - g[d] );
                    here = here and q[d] >= F.padLo[d] and q[d] < F.padHi[d];
                    there = there and q[d] >= known[0][d] and q[d] <= known[1][d];
                }
                if ( here or not there or not sphere.holds( T, c, q, F.signs ) ) continue;
                uint64_t const key = uint64_t( i ) | uint64_t( image[0] + 512 ) << 32 | uint64_t( image[1] + 512 ) << 42 | uint64_t( image[2] + 512 ) << 52;
                if ( added.count( key ) ) continue;
                if ( not take ) return true;
                found = true;
                if ( near >= best ) continue;
                best = near; which = i; bestKey = key;
                std::copy( q, q + 3, bq ); std::copy( e, e + 3, be );
            }
            return false;
        };

        long a[3], b[3];                                       // (the images)
        for (int d = 0; d < 3; ++d)
        {
            double const slack = 1e-6 * bins.width[d];
            a[d] = bins.periods( d, std::max( centre[d] - r, known[0][d] ) - slack );
            b[d] = bins.periods( d, std::min( centre[d] + r, known[1][d] ) + slack );
        }
        for (long x = a[0]; x <= b[0]; ++x) for (long y = a[1]; y <= b[1]; ++y) for (long z = a[2]; z <= b[2]; ++z)
        {
            Look L{ 0., { int32_t( x ), int32_t( y ), int32_t( z ) }, { 0, 0, 0 }, int32_t( S.level.size() ) - 1, 0 };
            block( L );
        }
        while ( not open.empty() and open.front().away2 < best )
        {
            std::pop_heap( open.begin(), open.end() );
            Look const L = open.back();
            open.pop_back();
            if ( L.level > 0 )
            {
                PSLagrangianBins::Search::Level const &low = S.level[size_t( L.level ) - 1];
                for (int h = 0; h < 8; ++h)
                {
                    Look half = L;
                    half.level = L.level - 1;
                    for (int d = 0; d < 3; ++d) half.at[d] = 2 * L.at[d] + ( h >> d & 1 );
                    if ( half.at[0] < low.n[0] and half.at[1] < low.n[1] and half.at[2] < low.n[2]
                         and low.any[size_t( ( half.at[0] * low.n[1] + half.at[1] ) * low.n[2] + half.at[2] )] ) block( half );
                }
                continue;
            }
            size_t const cell = ( size_t( L.at[0] ) * size_t( bins.cells[1] ) + size_t( L.at[1] ) ) * size_t( bins.cells[2] ) + size_t( L.at[2] );
            PSLagrangianBins::Crowd const *const C = bins.crowdOf( p, cell );
            if ( L.level == 0 and C ) { node( L, *C, 0 ); continue; }
            if ( C and C->node[L.node].right ) { node( L, *C, L.node + 1 ); node( L, *C, C->node[L.node].right ); continue; }
            uint32_t const *const index = C ? C->index.data() : bins.index.data();
            long const image[3] = { L.image[0], L.image[1], L.image[2] };
            if ( look( index + ( C ? C->node[L.node].a : bins.start32[cell] ), index + ( C ? C->node[L.node].b : bins.start32[cell+1] ), image ) ) return FOUND;
        }
        if ( best < 1e300 ) add( which, bestKey, bq, be );
        if ( found ) return FOUND;
        double const past = take ? r : 0.998 * r;
        for (int d = 0; d < 3; ++d) if ( centre[d] - past < known[0][d] or centre[d] + past > known[1][d] ) return BEYOND;
        return CLEAR;
    }

    // The partition with all it asks for ('margin': the most it can, which is a bound). False: a sphere reaches beyond the particles at hand
    bool close(double const margin)
    {
        flatDelaunay::Tessellation T;
        double box[6];
        for (int d = 0; d < 3; ++d) { box[d] = own[0][d] - margin; box[3+d] = own[1][d] + margin; }
        for (size_t i = 0; i < 3 * F.n; ++i) { box[i % 3] = std::min( box[i % 3], F.lag[i] ); box[3 + i % 3] = std::max( box[3 + i % 3], F.lag[i] ); }
        for (int d = 0; d < 3; ++d) { known[0][d] = std::max( known[0][d], box[d] ); known[1][d] = std::min( known[1][d], box[3+d] ); }
        T.build( F.lag.data(), F.n, box );
        // per point, 2: a corner of the partition's own (without 'keep' that is all that counts), 1: of a tetrahedron around one
        std::vector<uint8_t> level( T.next(), 0 );
        uint8_t const first = F.keep ? 2 : 1;
        std::vector<uint32_t> stack, again, open;                      // (again: a particle was found; open: BEYOND)
        std::vector<int32_t> around;
        auto const overlaps = [&](flatDelaunay::Cell const &C)
        {
            for (int d = 0; d < 3; ++d)
            {
                double lo = 1e300, hi = -1e300;
                for (int32_t const v : C.v) if ( not T.isOuter( v ) ) { double const x = T.point( size_t( v ) )[d]; lo = std::min( lo, x ); hi = std::max( hi, x ); }
                if ( lo > own[1][d] or hi < own[0][d] ) return false;
            }
            return true;
        };
        auto const raise = [&](int32_t const v, uint32_t const c, uint8_t const to)
        {
            if ( level[size_t( v )] >= to ) return;
            level[size_t( v )] = to;
            around.assign( 1, int32_t( c ) );
            for (size_t k = 0; k < around.size(); ++k)
            {
                flatDelaunay::Cell const &C = T.at( size_t( around[k] ) );
                stack.push_back( uint32_t( around[k] ) );
                for (int i = 0; i < 4; ++i)
                    if ( C.v[i] != v and C.n[i] >= 4 and std::find( around.begin(), around.end(), C.n[i] >> 2 ) == around.end() ) around.push_back( C.n[i] >> 2 );
            }
        };
        auto const drain = [&]
        {
            while ( not stack.empty() )
            {
                uint32_t const c = stack.back();
                stack.pop_back();
                flatDelaunay::Cell const &C = T.at( c );
                if ( C.v[0] < 0 ) continue;
                if ( T.note( c ) > 1 ) continue;               // (asked already: a corner's cells come more than once)
                if ( T.note( c ) != 1 )
                {
                    Answer const now = finds( T, c, true );
                    if ( now != CLEAR ) { ( now == FOUND ? again : open ).push_back( c ); T.note( c ) = now == FOUND ? 2 : 3; continue; }
                    T.note( c ) = 1;
                }
                bool outer = false, corner = false;
                for (int32_t const v : C.v) { outer = outer or T.isOuter( v ); corner = corner or ( not T.isOuter( v ) and level[size_t( v )] == 2 ); }
                if ( outer ) continue;                         // (of the hull, with nothing beyond it: none that counts)
                bool mine = true;
                for (int d = 0; d < 3 and mine; ++d)
                {
                    double sLo = 0., sHi = 0.;
                    for (int32_t const v : C.v) { sLo += T.point( size_t( v ) )[d] - own[0][d]; sHi += T.point( size_t( v ) )[d] - own[1][d]; }
                    mine = sLo >= 0. and sHi < 0.;
                }
                int32_t const v[4] = { C.v[0], C.v[1], C.v[2], C.v[3] };
                for (int32_t const i : v) if ( mine ) raise( i, c, first ); else if ( corner ) raise( i, c, 1 );
            }
        };
        auto const wanted = [&](flatDelaunay::Cell const &C)
        {
            for (int32_t const v : C.v) if ( not T.isOuter( v ) and level[size_t( v )] ) return true;
            return overlaps( C );
        };
        for (size_t c = 0; c < T.cells(); ++c) if ( T.at( c ).v[0] >= 0 and overlaps( T.at( c ) ) ) stack.push_back( uint32_t( c ) );
        while ( true )
        {
            drain();
            if ( more.empty() )
            {   // the cell around the box's middle is one of the tessellation: with all others that meet the box, found from it
                int32_t const c = middle( T );
                if ( c < 0 ) throwError( "internal: no tetrahedron holds the middle of a partition (please report this run's command)." );
                if ( T.note( size_t( c ) ) == 1 ) break;
                stack.push_back( uint32_t( c ) );
                drain();
                if ( more.empty() ) break;
            }
            T.add( more.data(), more.size() / 3 );
            more.clear();
            level.resize( T.next(), 0 );
            for (uint32_t const c : again) { if ( T.note( c ) == 2 ) T.note( c ) = 0; stack.push_back( c ); }      // (it may be another cell now)
            again.clear();
            for (int32_t const c : T.made) if ( T.at( size_t( c ) ).v[0] >= 0 and wanted( T.at( size_t( c ) ) ) ) stack.push_back( uint32_t( c ) );
        }
        return std::none_of( open.begin(), open.end(), [&](uint32_t const c) { return T.at( c ).v[0] >= 0 and T.note( c ) != 1 and wanted( T.at( c ) ); } );
    }

    // the cell that holds the middle of the partition's box, by exact signs: on a lattice it lies on a face or an edge, and rounding alone
    // would put it outside of all of them (-1: none, which cannot be)
    int32_t middle(flatDelaunay::Tessellation const &T) const
    {
        double m[3];
        for (int d = 0; d < 3; ++d) m[d] = 0.5 * ( own[0][d] + own[1][d] );
        for (size_t c = 0; c < T.cells(); ++c)
        {
            int32_t const *const v = T.at( c ).v;
            if ( v[0] < 0 ) continue;
            double const *const x[4] = { T.point( size_t( v[0] ) ), T.point( size_t( v[1] ) ), T.point( size_t( v[2] ) ), T.point( size_t( v[3] ) ) };
            if ( wholeNumbers::orientation( m, x[1], x[2], x[3] ) >= 0 and wholeNumbers::orientation( x[0], m, x[2], x[3] ) >= 0
                 and wholeNumbers::orientation( x[0], x[1], m, x[3] ) >= 0 and wholeNumbers::orientation( x[0], x[1], x[2], m ) >= 0 ) return int32_t( c );
        }
        return -1;
    }
};

// Partition pi flat, or null with why: padded by 3 mean spacings first, then by more, up to the plan's own padding. 'keep': with
// what its flat mesh file needs, whose one more layer of whole stars takes 4 spacings. 'padding' (null: the plan's, and the partition has
// another way where it is not enough): the most of it before the partition takes only the particles that its spheres ask for (PSFlatClosure), which
// lie within 'bound'. 'have': how far around it all particles are in 'p'; false with why = "share" where that is too little
template <class List>
static std::shared_ptr<PSFlatPartition> psFlatPartition(List const &p, PSLagrangianBins const &bins, PSPartitionPlan &plan, int const pi,
                                                        double const spacing, User_options &opt, std::string &why, int &tries, bool const keep = false,
                                                        double const (*const padding)[3] = nullptr, double const bound = 0., double const have = std::numeric_limits<double>::infinity())
{
    Box region, padded;
    plan.regions( pi, region, padded );
    double pad[3], most = 0.;
    for (int d = 0; d < 3; ++d) most = std::max( most, pad[d] = double( plan.lagPadding[d] ) );
    // (a piece of a crowd: by the spacing in it, and on its edge no more around it than its spheres ask for)
    bool const piece = plan.isPiece( pi );
    double const local = piece ? std::min( spacing, plan.spacingIn( pi ) ) : spacing;
    double margin = Env::real( "LAMINA_FLAT_PADDING", keep ? 4. : 3. ) * local;
    size_t const atMost = not padding ? std::numeric_limits<size_t>::max() : plan.most > 0 ? plan.most : psFlatMostPoints();
    double selectSec = 0., delaunaySec = 0., cellSec = 0.;           // (these and the signs: of all tries)
    flatDelaunay::Signs signs;
    bool closed = false;
    for (tries = 1; ; ++tries)
    {
        auto const t0 = std::chrono::steady_clock::now();
        std::shared_ptr<PSFlatPartition> F( new PSFlatPartition );
        F->keep = keep;
        F->named = opt.psCellStreams > 0;
        F->tracer = ( opt.psPointValues ? opt.uField : opt.aField ).selectedScalar();
        F->sweep = padding != nullptr;
        double lo[3], hi[3];
        for (int d = 0; d < 3; ++d)
        {
            double const m = std::min( margin, pad[d] );
            if ( m > have * ( 1. + 1e-6 ) ) { why = "share"; return nullptr; }
            lo[d] = double( region[2*d] ) - m;
            hi[d] = double( region[2*d+1] ) + m;
        }
        bool const crowd = not bins.select( p, lo, hi, *F, closed ? atMost / 4 * 3 : atMost );     // (closed: room for those that are asked for)
        F->selectSec = selectSec += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
        F->delaunaySec = delaunaySec;
        F->cellSec = cellSec;
        F->signs = signs;
        if ( crowd )                                           // (beside many: with a thinner margin, and what is asked for of them)
        {
            if ( not ( margin > 0. ) ) { why = "more than " + std::to_string( atMost / 4 * 3 ) + " particles in one partition"; return nullptr; }
            closed = true;
            margin = margin > 1e-3 * local ? 0.7 * std::min( margin, most ) : 0.;
            continue;
        }
        if ( closed )
        {
            auto const t1 = std::chrono::steady_clock::now();
            std::shared_ptr< PSFlatClosure<List> > const closure( new PSFlatClosure<List>( p, bins, *F, region, have ) );
            if ( not closure->close( bound ) ) { why = "share"; return nullptr; }
            F->clear = [closure](flatDelaunay::Tessellation const &T, size_t const c) { return closure->finds( T, c, false ) == PSFlatClosure<List>::CLEAR; };
            F->delaunaySec = delaunaySec += std::chrono::duration<double>( std::chrono::steady_clock::now() - t1 ).count();
        }
        bool const good = psFlatTessellate( *F, opt, why );
        F->clear = nullptr;
        if ( good ) { engineNote::tessellation( "flat Delaunay" ); return F; }
        if ( why != "margin" or closed ) return nullptr;
        delaunaySec = F->delaunaySec;
        cellSec = F->cellSec;
        signs = F->signs;
        if ( piece ) { closed = true; continue; }
        if ( margin < most ) { margin *= 1.3; continue; }
        if ( not padding ) { why = "a tetrahedron whose circumsphere reaches past the padding"; return nullptr; }
        // (from the store the plan's padding is a little less, which is tried first)
        double const last = most;
        for (int d = 0; d < 3; ++d) most = std::max( most, pad[d] = std::max( pad[d], ( *padding )[d] ) );
        closed = most <= last;
    }
}
#endif
