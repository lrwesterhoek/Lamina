// Part of src/DTFE.cpp (inside its PHASE_SPACE block), included once by that file, never compiled alone: the particles of a
// partition without CGAL's structures (CGAL_triangulation/ps_flat_partition.h): the run's particles binned once by their
// Lagrangian position, a padded box read from the bins, and the partition with as much padding as it turns out to need.

#if NO_DIM==3

// The particles by the cell of a coarse Lagrangian grid over one period that they lie in
struct PSLagrangianBins
{
    double base[3], length[3], width[3];
    long cells[3] = { 1, 1, 1 };
    std::vector<uint32_t> start32;            // (start of each cell's run in 'index')
    std::vector<uint32_t> index;
    bool on = false;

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
        on = N > 0 and N < size_t( 0xffffffffu );
        if ( not on ) return;
        long const per = std::max( 1L, std::min( 512L, std::lround( std::cbrt( double( std::max( N, all ) ) / 250. ) ) ) );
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

    // every particle, periodic copies as exact shifts, whose Lagrangian position lies in [lo, hi), into the partition's arrays
    template <class List>
    void select(List const &p, double const (&lo)[3], double const (&hi)[3], PSFlatPartition &F) const
    {
        F.n = 0;
        double expect = double( p.size() ) * 1.1;
        for (int d = 0; d < 3; ++d) { F.padLo[d] = lo[d]; F.padHi[d] = hi[d]; expect *= ( hi[d] - lo[d] ) / length[d]; }
        size_t room = size_t( expect ) + 1024;
        auto const grow = [&](size_t const n)
        {
            F.lag.resize( 3 * n ); F.pos.resize( 3 * n ); F.vel.resize( 3 * n ); F.weight.resize( n );
            if ( F.keep ) F.id.resize( n );
            if ( F.keep or F.tracer ) F.scalar.resize( size_t( noScalarComp ) * n );
        };
        grow( room );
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
            if ( n + ( b - a ) > room ) { room = ( n + ( b - a ) ) * 5 / 4; grow( room ); }
            for (size_t k = a; k < b; ++k)
            {
                if ( k + 12 < b ) { __builtin_prefetch( &p[index[k+12]] ); __builtin_prefetch( reinterpret_cast<char const *>( &p[index[k+12]] ) + 64 ); }
                Particle_data const &P = p[index[k]];
                bool in = true;
                double q[3], e[3];
                for (int d = 0; d < 3; ++d)
                {
                    double const l = double( P.lagPos[d] ), shift = double( image[d] - periods( d, l ) ) * length[d];
                    q[d] = l + shift;
                    e[d] = double( P.pos[d] ) + shift;
                    in = in and q[d] >= lo[d] and q[d] < hi[d];
                }
                if ( not in ) continue;
                for (size_t d = 0; d < 3; ++d) { F.lag[3*n+d] = q[d]; F.pos[3*n+d] = e[d]; F.vel[3*n+d] = float( const_cast<Particle_data &>( P ).velocity( int( d ) ) ); }
                F.weight[n] = float( const_cast<Particle_data &>( P ).weight() );
                if ( F.keep ) F.id[n] = const_cast<Particle_data &>( P ).particleID();
                for (size_t j = 0; ( F.keep or F.tracer ) and j < noScalarComp; ++j) F.scalar[noScalarComp*n+j] = float( const_cast<Particle_data &>( P ).scalar( int( j ) ) );
                ++n;
            }
        }
        grow( n );
        F.n = n;
    }
};

// Partition pi flat, or null with why: padded by 3 mean spacings first, then by more, up to the plan's own padding. 'keep': with
// what its flat mesh file needs, whose one more layer of whole stars takes 4 spacings
template <class List>
static std::shared_ptr<PSFlatPartition> psFlatPartition(List const &p, PSLagrangianBins const &bins, PSPartitionPlan &plan, int const pi,
                                                        double const spacing, User_options &opt, std::string &why, int &tries, bool const keep = false)
{
    Box region, padded;
    plan.regions( pi, region, padded );
    double const most = std::max( double( plan.lagPadding[0] ), std::max( double( plan.lagPadding[1] ), double( plan.lagPadding[2] ) ) );
    double margin = std::min( most, Env::real( "LAMINA_FLAT_PADDING", keep ? 4. : 3. ) * spacing );
    double selectSec = 0., delaunaySec = 0., cellSec = 0.;           // (these and the signs: of all tries)
    flatDelaunay::Signs signs;
    for (tries = 1; ; ++tries)
    {
        auto const t0 = std::chrono::steady_clock::now();
        std::shared_ptr<PSFlatPartition> F( new PSFlatPartition );
        F->keep = keep;
        F->tracer = ( opt.psPointValues ? opt.uField : opt.aField ).selectedScalar();
        double lo[3], hi[3];
        for (int d = 0; d < 3; ++d)
        {
            double const m = std::min( margin, double( plan.lagPadding[d] ) );
            lo[d] = double( region[2*d] ) - m;
            hi[d] = double( region[2*d+1] ) + m;
        }
        bins.select( p, lo, hi, *F );
        F->selectSec = selectSec += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
        F->delaunaySec = delaunaySec;
        F->cellSec = cellSec;
        F->signs = signs;
        bool const good = psFlatTessellate( *F, opt, why );
        if ( good ) { engineNote::tessellation( "flat Delaunay" ); return F; }
        if ( why != "margin" ) return nullptr;
        if ( margin >= most ) { why = "a tetrahedron whose circumsphere reaches past the padding"; return nullptr; }
        delaunaySec = F->delaunaySec;
        cellSec = F->cellSec;
        signs = F->signs;
        margin = std::min( most, 1.3 * margin );
    }
}
#endif
