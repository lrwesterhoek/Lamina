/* '--ps-cell-streams' in the sweep of the box (ps_grid_sweep.cc). Every partition's tetrahedra wait whole here, some hundreds that lie
   together in a block, until the last plane that they reach goes out. A group of planes that nothing more can reach is cut into tiles, a part of
   the rows of one plane; a tile's tetrahedra are clipped to its cells, and each cell's pieces joined into its streams as the partitions'
   records are (ps_cell_streams.h Joiner: shared faces and one orientation), scaled to the density of the sweep's own sums. The tiles go into the two
   files in their order. Nothing goes to the disk on the way: what waits is in the sweep's memory plan (PSPlaneSweep::keptEach). */

#if NO_DIM==3
#include "../CGAL_triangulation/exact_proj.h"
#include "../CGAL_triangulation/ps_cell_streams.h"

#include <map>
#include <tuple>

namespace
{
class PSSweepStreams
{
public:
    static constexpr double EACH = 310.;                      // bytes of a particle's tetrahedra that wait
    static constexpr double WORK = 48. * 1048576.;            // ... of a thread at a tile

    // 'n': the grid; its cells from[k] .. from[k] + wide[k] - 1 along y and z are wanted. 'waiting': so many bytes more (or fewer) wait
    PSSweepStreams(User_options const &options, long const (&n)[3], long const (&from)[2], long const (&wide)[2], std::function<void(double)> const &waiting)
        : u( options ), grid{ n[0], n[1], n[2] }, from{ from[0], from[1] }, wide{ wide[0], wide[1] }, tell( waiting ),
          rows( std::max( 1L, TILE / wide[1] ) ), chunks( ( wide[0] + rows - 1 ) / rows ),
          countName( outputStageUnfinished( u.outputFilename + ".a_stream_n" ) ), listName( outputStageUnfinished( u.outputFilename + ".a_stream_rec" ) )
    {
        counts = std::fopen( countName.c_str(), "wb" );
        lists = std::fopen( listName.c_str(), "wb" );
        if ( not counts or not lists ) fail( counts ? listName : countName );
    }
    ~PSSweepStreams() { drop(); }
    // the files that are not in place go, and nothing more is written, whoever is at it
    void drop()
    {
        std::lock_guard<std::mutex> const lock( files );
        remove();
    }

    // the sweep makes the planes a .. b - 1, 'group' of them at a time
    void begin(long const first, long const end, long const group)
    {
        a = first; b = end; G = group;
        list.assign( size_t( ( b - a + G - 1 ) / G ), {} );
    }

    // a partition's tetrahedra, for the periods 'shifts' of the sweep's axis (in cells)
    void add(PSFlatPartition const &F, std::vector<long> const &shifts)
    {
        meshDeposit::Mesh const &M = F.mesh;
        struct Box { long lo[3], hi[3]; };
        auto const boxOf = [&](uint32_t const *const v)
        {
            Box B;
            for (size_t d = 0; d < 3; ++d)
            {
                double lo = M.x[3*size_t(v[0])+d], hi = lo;
                for (int k = 1; k < 4; ++k) { double const x = M.x[3*size_t(v[k])+d]; lo = std::min( lo, x ); hi = std::max( hi, x ); }
                B.lo[d] = below( lo ); B.hi[d] = below( hi );
            }
            return B;
        };
        // those that reach a wanted cell, by the planes where they end (a block goes when its last plane does) and then by their place among the
        // initial positions, where neighbours share their vertices
        double low[3], high[3];
        for (size_t d = 0; d < 3; ++d)
        {
            low[d] = high[d] = F.lag[d];
            for (size_t i = d; i < F.lag.size(); i += 3) { low[d] = std::min( low[d], F.lag[i] ); high[d] = std::max( high[d], F.lag[i] ); }
        }
        auto const placeOf = [&](size_t const v)
        {
            uint32_t q[3], k = 0;
            for (size_t d = 0; d < 3; ++d) q[d] = uint32_t( 255.9 * ( F.lag[3*v+d] - low[d] ) / std::max( high[d] - low[d], 1e-300 ) );
            for (int b = 7; b >= 0; --b) for (int d = 0; d < 3; ++d) k = k << 1 | ( q[d] >> b & 1 );
            return k;
        };
        struct Next { long last; uint32_t place, t; bool operator<(Next const &o) const { return std::tie( last, place, t ) < std::tie( o.last, o.place, o.t ); } };
        std::vector<Next> order;
        for (size_t t = 0; t < M.tets(); ++t)
        {
            Box const B = boxOf( &M.tet[4*t] );
            bool in = std::any_of( shifts.begin(), shifts.end(), [&](long const s) { return B.hi[0] + s >= a and B.lo[0] + s < b; } );
            for (int k = 0; k < 2; ++k) in = in and periods( B.lo[1+k], B.hi[1+k], k, [](long) {} );
            if ( in ) order.push_back( { long( std::floor( double( B.hi[0] ) / 16. ) ), placeOf( M.tet[4*t] ), uint32_t( t ) } );
        }
        std::sort( order.begin(), order.end() );
        std::vector<uint32_t> place( M.x.size() / 3 ), seen( M.x.size() / 3, 0 );
        uint32_t turn = 0;
        std::vector< std::shared_ptr<Tetrahedra> > made;
        double all = 0.;
        for (size_t i = 0, j; i < order.size(); i = j)
        {
            std::shared_ptr<Tetrahedra> T( new Tetrahedra );
            ++turn;
            size_t n = 0;
            for (j = i; j < order.size() and j - i < BLOCK and order[j].last == order[i].last; ++j)
                for (size_t k = 0; k < 4; ++k)
                {
                    uint32_t const v = M.tet[4*size_t( order[j].t )+k];
                    if ( seen[v] != turn ) { seen[v] = turn; place[v] = uint32_t( n++ ); }
                }
            T->x.resize( 3 * n ); T->v.resize( 3 * n );
            T->tet.reserve( 4 * ( j - i ) ); T->label.reserve( 4 * ( j - i ) ); T->mass.reserve( j - i ); T->planes.reserve( 2 * ( j - i ) );
            for (size_t q = i; q < j; ++q)
            {
                size_t const t = order[q].t;
                uint32_t const *const v = &M.tet[4*t];
                uint64_t ids[4];
                double e[3][3];
                for (size_t k = 0; k < 4; ++k)
                {
                    size_t const w = place[v[k]];
                    ids[k] = F.id[v[k]];
                    T->tet.push_back( uint16_t( w ) );
                    for (size_t d = 0; d < 3; ++d)
                    {
                        T->x[3*w+d] = M.x[3*size_t(v[k])+d];
                        T->v[3*w+d] = M.v[3*size_t(v[k])+d];
                        if ( k ) e[k-1][d] = M.x[3*size_t(v[k])+d] - M.x[3*size_t(v[0])+d];
                    }
                }
                uint32_t label[4];
                double const centre[3] = { 0., 0., 0. };       // (the faces' labels take none)
                psCellStreams::key( ids, centre, determinant( e ) > 0., label );      // (a mesh's tetrahedra are positive in the initial positions)
                T->label.insert( T->label.end(), label, label + 4 );
                T->mass.push_back( float( M.mass[t] ) );
                Box const B = boxOf( v );
                for (int d = 0; d < 3; ++d)
                {
                    T->lo[d] = q == i ? B.lo[d] : std::min( T->lo[d], B.lo[d] );
                    T->hi[d] = q == i ? B.hi[d] : std::max( T->hi[d], B.hi[d] );
                }
            }
            for (size_t q = i; q < j; ++q)
            {   // ('last' beyond a word's end: the block's own)
                Box const B = boxOf( &M.tet[4*size_t( order[q].t )] );
                T->planes.push_back( uint16_t( std::min( B.lo[0] - T->lo[0], 65535L ) ) );
                T->planes.push_back( uint16_t( std::min( B.hi[0] - T->lo[0], 65535L ) ) );
            }
            T->bytes = double( T->x.size() * 8 + ( T->v.size() + T->label.size() + T->mass.size() ) * 4 + ( T->tet.size() + T->planes.size() ) * 2 + sizeof( Tetrahedra ) );
            all += T->bytes;
            made.push_back( std::move( T ) );
        }
        change( all );
        std::lock_guard<std::mutex> const lock( m );
        for (std::shared_ptr<Tetrahedra> &T : made)
        {   // (counted as gone when the last group lets go of it)
            Tetrahedra *const raw = T.get();
            std::shared_ptr<Tetrahedra> const own( raw, [this, block = std::move( T )](Tetrahedra *) mutable { change( -block->bytes ); block.reset(); } );
            for (long const s : shifts)
                for (long g = ( std::max( own->lo[0] + s, a ) - a ) / G; g < long( list.size() ) and own->hi[0] + s >= a + g * G; ++g)
                    list[size_t(g)].push_back( Piece{ own, s } );
        }
    }

    // The planes first .. first + planes - 1, which no tetrahedron to come reaches: their streams. 'density': that of a cell, as the run
    // has written it (plane, row, place along z). From several threads at once: they work together at the lowest planes' tiles, so that few wait for their turn
    void give(long const first, long const planes, std::function<double(long, size_t, size_t)> const &density)
    {
        if ( failed ) return;
        Group mine;
        mine.first = first; mine.tiles = size_t( planes * chunks ); mine.density = &density;
        {
            std::lock_guard<std::mutex> const lock( m );
            mine.pieces.swap( list[size_t( ( first - a ) / G )] );
        }
        mine.at.resize( size_t( chunks ) );
        for (Piece const &p : mine.pieces)
            periods( p.of->lo[1], p.of->hi[1], 0, [&](long const y) { periods( p.of->lo[2], p.of->hi[2], 1, [&](long const z)
            {
                long const j0 = std::max( p.of->lo[1] + y, 0L ), j1 = std::min( p.of->hi[1] + y, wide[0] - 1 );
                for (long c = j0 / rows; c <= j1 / rows; ++c) mine.at[size_t(c)].push_back( Place{ p.of.get(), { p.shift, y, z } } );
            } ); } );
        std::unique_lock<std::mutex> lock( m );
        groups[first] = &mine;
        wake.notify_all();
        while ( mine.done < mine.tiles )
        {
            Group *G0 = nullptr;
            for (auto const &g : groups) if ( g.second->next < g.second->tiles ) { G0 = g.second; break; }
            if ( not G0 ) { wake.wait( lock ); continue; }
            size_t const t = G0->next++;
            lock.unlock();
            std::exception_ptr threw;
            try { tile( *G0, t ); }
            catch (...) { threw = std::current_exception(); }
            lock.lock();
            if ( threw and not trouble ) trouble = threw;
            if ( ++G0->done == G0->tiles ) wake.notify_all();
        }
        groups.erase( first );
        std::exception_ptr const threw = trouble;
        lock.unlock();
        if ( threw ) std::rethrow_exception( threw );
    }

    // the files whole and in place, and what is in them. False: one of them could not be written, and there are none
    bool finish(MESSAGE::Message &message)
    {
        if ( not failed and ( std::fflush( counts ) != 0 or std::fflush( lists ) != 0 ) ) fail( listName );
        close();
        std::string const names[2] = { u.outputFilename + ".a_stream_n", u.outputFilename + ".a_stream_rec" };
        if ( not failed and ( lamina_rename( countName.c_str(), names[0].c_str() ) != 0 or lamina_rename( listName.c_str(), names[1].c_str() ) != 0 ) ) fail( names[1] );
        if ( failed )
        {
            std::cerr << "\n~~~ WARNING ~~~ " << psCellStreams::state().failure << ": no per-stream files are written. The other grids are, and the "
                         "run ends with exit status 1.\n\n" << std::flush;
            return false;
        }
        double const cells = double( b - a ) * double( wide[0] ) * double( wide[1] );
        message << "PS-DTFE per-stream records: " << pieces << " pieces joined by shared faces, " << kept << " streams kept (" << double( kept ) / cells << " a cell, at most "
                << most << ", " << capped << " cells over the cap of " << u.psCellStreams << "), the tetrahedra in waiting at most " << peak / gb::kMemory << " GB, " << seconds << " thread-seconds -> '" << names[0] << "' and '" << names[1] << "'\n" << MESSAGE::Flush;
        return true;
    }

private:
    typedef psCellStreams::Rec Rec;
    static constexpr long TILE = 1L << 15;                    // cells of a tile (at least one row)
    static constexpr size_t BLOCK = 512;                      // tetrahedra of a block
    static constexpr size_t PIECES = size_t( 1 ) << 17;       // of a part of a tile, unless a cell has more

    struct Tetrahedra
    {
        std::vector<double> x;                                // 3 per vertex: its position in cells (not wrapped) ...
        std::vector<float> v;                                 // ... its velocity
        std::vector<uint16_t> tet;                            // 4 each: the vertices ...
        std::vector<uint32_t> label;                          // ... the labels of its faces
        std::vector<float> mass;
        std::vector<uint16_t> planes;                         // 2 each: the first and the last plane that it reaches, from lo[0] on
        long lo[3], hi[3];                                    // the first and the last cells
        double bytes = 0.;
    };
    struct Piece { std::shared_ptr<Tetrahedra> of; long shift; };
    struct Place { Tetrahedra const *of; long shift[3]; };    // a block in one of its periods: the wanted cells are its own plus these
    struct Group
    {
        long first = 0;
        size_t tiles = 0, next = 0, done = 0;
        std::vector<Piece> pieces;
        std::vector< std::vector<Place> > at;                 // per part of the rows
        std::function<double(long, size_t, size_t)> const *density = nullptr;
    };
    struct One { Place const *in; uint32_t tet; int lo[2], hi[2]; };      // a tetrahedron in a part of a tile: the cells it may reach, along y and z
    struct Part { long lo[2], hi[2]; };                       // cells lo .. hi - 1 along y and z
    struct Told { uint32_t streams = 0, kept = 0; size_t at = 0; };
    struct Tile
    {
        long plane, row0;
        std::vector<Told> cells;
        std::vector<float> out;
        std::vector<Rec> found, sorted;
        std::vector<size_t> start;
        psCellStreams::Joiner join;
        size_t pieces = 0;
        std::function<double(long, size_t, size_t)> const *density;
    };

    // the cell of a coordinate (std::floor is a call where the processor is not known)
    static long below(double const x) { long const i = long( x ); return i - ( x < double( i ) ); }

    static double determinant(double const (&e)[3][3])
    {
        return e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) - e[0][1] * ( e[1][0] * e[2][2] - e[1][2] * e[2][0] ) + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] );
    }

    // every period that puts one of the cells lo .. hi on the wanted ones along across-axis k, as the shift to these; whether there is one
    template <class Do> bool periods(long const lo, long const hi, int const k, Do &&each) const
    {
        long const N = grid[1+k];
        bool any = false;
        // the lowest cell at or above the wanted ones' start less the length
        for (long s = ( ( from[k] - hi ) >= 0 ? ( from[k] - hi + N - 1 ) / N : -( ( hi - from[k] ) / N ) ) * N; lo + s < from[k] + wide[k]; s += N) { any = true; each( s - from[k] ); }
        return any;
    }

    void tile(Group const &g, size_t const t)
    {
        double const t0 = PSPlaneSweep::now();
        long const chunk = long( t % size_t( chunks ) );
        Tile T;
        T.plane = g.first + long( t / size_t( chunks ) );
        T.row0 = chunk * rows;
        T.density = g.density;
        T.join.cap = size_t( u.psCellStreams );
        Part const all = { { T.row0, 0 }, { std::min( wide[0], T.row0 + rows ), wide[1] } };
        T.cells.resize( size_t( ( all.hi[0] - all.lo[0] ) * wide[1] ) );
        std::vector<Place> here;
        for (Place const &p : g.at[size_t( chunk )]) if ( p.of->lo[0] + p.shift[0] <= T.plane and p.of->hi[0] + p.shift[0] >= T.plane ) here.push_back( p );
        if ( not failed ) blocks( T, all, here );
        // the kept streams in the cells' order
        Made M;
        M.streams.resize( T.cells.size() );
        M.out.reserve( T.out.size() );
        for (size_t c = 0; c < T.cells.size(); ++c)
        {
            Told const &C = T.cells[c];
            M.streams[c] = C.streams;
            M.out.insert( M.out.end(), T.out.begin() + long( C.at ), T.out.begin() + long( C.at + 5 * size_t( C.kept ) ) );
        }
        double const t1 = PSPlaneSweep::now();
        write( size_t( T.plane - a ) * size_t( chunks ) + size_t( chunk ), std::move( M ) );
        std::lock_guard<std::mutex> const lock( m );
        seconds += t1 - t0;
        pieces += T.pieces; kept += T.join.kept; capped += T.join.capped; most = std::max( most, T.join.most );
    }

    // a part of a tile from its blocks: halved until these are few, then from their tetrahedra
    void blocks(Tile &T, Part const &P, std::vector<Place> const &here) const
    {
        size_t tets = 0;
        for (Place const &p : here) tets += p.of->mass.size();
        if ( tets == 0 ) return;
        if ( tets > PIECES and std::max( P.hi[0] - P.lo[0], P.hi[1] - P.lo[1] ) > 8 )
        {
            halves( P, [&](Part const &half)
            {
                std::vector<Place> some;
                for (Place const &p : here)
                    if ( p.of->lo[1] + p.shift[1] < half.hi[0] and p.of->hi[1] + p.shift[1] >= half.lo[0] and p.of->lo[2] + p.shift[2] < half.hi[1] and p.of->hi[2] + p.shift[2] >= half.lo[1] ) some.push_back( p );
                blocks( T, half, some );
            } );
            return;
        }
        std::vector<One> ones;
        for (Place const &p : here)
        {
            size_t const plane = size_t( std::min( T.plane - p.shift[0] - p.of->lo[0], 65535L ) );
            for (size_t t = 0; t < p.of->mass.size(); ++t)
            {
                if ( p.of->planes[2*t] > plane or p.of->planes[2*t+1] < plane ) continue;
                One o = { &p, uint32_t( t ), { 0, 0 }, { 0, 0 } };
                uint16_t const *const v = &p.of->tet[4*t];
                bool in = true;
                for (int d = 0; in and d < 2; ++d)
                {
                    auto const at = [&](int const k) { return p.of->x[3*size_t(v[k])+size_t(d)+1]; };
                    long const c0 = below( std::min( std::min( at( 0 ), at( 1 ) ), std::min( at( 2 ), at( 3 ) ) ) ) + p.shift[1+d];
                    long const c1 = below( std::max( std::max( at( 0 ), at( 1 ) ), std::max( at( 2 ), at( 3 ) ) ) ) + p.shift[1+d];
                    in = c0 < P.hi[d] and c1 >= P.lo[d];
                    o.lo[d] = int( std::max( c0, P.lo[d] ) ); o.hi[d] = int( std::min( c1, P.hi[d] - 1 ) );
                }
                if ( in ) ones.push_back( o );
            }
        }
        some( T, P, ones );
    }
    // ... halved until they leave few pieces
    void some(Tile &T, Part const &P, std::vector<One> const &ones) const
    {
        if ( ones.empty() ) return;
        double bound = 0.;
        for (One const &o : ones) bound += double( o.hi[0] - o.lo[0] + 1 ) * double( o.hi[1] - o.lo[1] + 1 );
        if ( bound > double( PIECES ) and ( P.hi[0] - P.lo[0] ) * ( P.hi[1] - P.lo[1] ) > 1 )
        {
            halves( P, [&](Part const &half)
            {
                std::vector<One> in;
                for (One o : ones)
                {
                    for (int k = 0; k < 2; ++k) { o.lo[k] = std::max( o.lo[k], int( half.lo[k] ) ); o.hi[k] = std::min( o.hi[k], int( half.hi[k] ) - 1 ); }
                    if ( o.lo[0] <= o.hi[0] and o.lo[1] <= o.hi[1] ) in.push_back( o );
                }
                some( T, half, in );
            } );
            return;
        }
        size_t const nz = size_t( P.hi[1] - P.lo[1] ), nc = size_t( P.hi[0] - P.lo[0] ) * nz;
        T.found.clear();
        for (One const &o : ones) clip( T, P, o );
        T.pieces += T.found.size();
        T.start.assign( nc + 1, 0 );
        for (Rec const &r : T.found) ++T.start[size_t( r.cell )+1];
        for (size_t c = 0; c < nc; ++c) T.start[c+1] += T.start[c];
        T.sorted.resize( T.found.size() );
        for (Rec const &r : T.found) T.sorted[T.start[r.cell]++] = r;      // ('start' is each cell's end from here on)
        for (size_t c = 0, at = 0; c < nc; at = T.start[c], ++c)
        {
            if ( T.start[c] == at ) continue;
            size_t const j = size_t( P.lo[0] ) + c / nz, k = size_t( P.lo[1] ) + c % nz;
            Told &C = T.cells[( j - size_t( T.row0 ) ) * size_t( wide[1] ) + k];
            C.at = T.out.size();
            double const rho = ( *T.density )( T.plane, j, k );
            if ( not ( rho > 0. ) ) continue;                  // (what lies there is rounding: the density has none)
            C.streams = uint32_t( T.join.cell( &T.sorted[at], int( T.start[c] - at ), rho, 1., T.out ) );
            C.kept = std::min( C.streams, uint32_t( T.join.cap ) );
        }
    }
    template <class Do> static void halves(Part const &P, Do &&each)
    {
        int const k = P.hi[0] - P.lo[0] >= P.hi[1] - P.lo[1] ? 0 : 1;
        for (int const h : { 0, 1 })
        {
            Part half = P;
            ( h ? half.lo : half.hi )[k] = ( P.lo[k] + P.hi[k] ) / 2;
            each( half );
        }
    }

    // a tetrahedron's pieces of the cells of a part: volume, mass, and mass times the velocity at the piece's centre of mass
    void clip(Tile &T, Part const &P, One const &o) const
    {
        Tetrahedra const &B = *o.in->of;
        long const *const shift = o.in->shift;
        uint16_t const *const v = &B.tet[4*size_t( o.tet )];
        double const *const x0 = &B.x[3*size_t(v[0])];
        double p[4][3], e[3][3], dv[3][3];
        for (int k = 0; k < 4; ++k)
            for (int d = 0; d < 3; ++d)
            {
                p[k][d] = B.x[3*size_t(v[k])+size_t(d)] - x0[d];
                if ( k ) { e[k-1][d] = p[k][d]; dv[k-1][d] = double( B.v[3*size_t(v[k])+size_t(d)] ) - double( B.v[3*size_t(v[0])+size_t(d)] ); }
            }
        double const det = determinant( e );
        if ( det == 0. ) return;
        // where a point is between the vertices: the rows of e's inverse
        double inverse[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                int const a1 = ( j + 1 ) % 3, a2 = ( j + 2 ) % 3, b1 = ( i + 1 ) % 3, b2 = ( i + 2 ) % 3;
                inverse[i][j] = ( e[a1][b1] * e[a2][b2] - e[a1][b2] * e[a2][b1] ) / det;
            }
        double const perVolume = double( B.mass[o.tet] ) * 6. / std::fabs( det );
        if ( det < 0. ) std::swap_ranges( p[2], p[2] + 3, p[3] );      // (the clip takes a positive one)
        // (clipped in its own cells, whatever the period)
        int const lo[3] = { int( T.plane - shift[0] ), int( o.lo[0] - shift[1] ), int( o.lo[1] - shift[2] ) }, hi[3] = { lo[0] + 1, int( o.hi[0] - shift[1] ) + 1, int( o.hi[1] - shift[2] ) + 1 };
        exactProj::sweepMoments<1>( p, lo, hi, [&](int const d, int const i) { return double( i ) - x0[d]; }, [](int, int) { return 0L; }, [&](int const *const c, long const *, double const *const mom)
        {
            if ( not ( mom[0] > 0. ) ) return;
            Rec r;
            r.cell = uint32_t( ( c[1] + shift[1] - P.lo[0] ) * ( P.hi[1] - P.lo[1] ) + ( c[2] + shift[2] - P.lo[1] ) );
            std::copy( &B.label[4*size_t( o.tet )], &B.label[4*size_t( o.tet )] + 4, r.k );
            double const mass = mom[0] * perVolume;
            double velocity[3];
            for (int j = 0; j < 3; ++j) velocity[j] = double( B.v[3*size_t(v[0])+size_t(j)] );
            for (int k = 0; k < 3; ++k)
            {
                double const share = ( inverse[0][k] * mom[1] + inverse[1][k] * mom[2] + inverse[2][k] * mom[3] ) / mom[0];
                for (int j = 0; j < 3; ++j) velocity[j] += share * dv[k][j];
            }
            r.mass = float( mass ); r.vol = float( mom[0] );
            for (int j = 0; j < 3; ++j) r.mv[j] = float( mass * velocity[j] );
            T.found.push_back( r );
        } );
    }

    struct Made { std::vector<uint32_t> streams; std::vector<float> out; };
    // tile 'number' into the files, once those before it are there
    void write(size_t const number, Made &&made)
    {
        std::lock_guard<std::mutex> const lock( files );
        waiting[number] = std::move( made );
        for (auto it = waiting.begin(); it != waiting.end() and it->first == written; it = waiting.erase( it ), ++written)
        {
            Made const &M = it->second;
            if ( failed ) continue;
            if ( std::fwrite( M.streams.data(), sizeof( uint32_t ), M.streams.size(), counts ) != M.streams.size() ) fail( countName );
            else if ( std::fwrite( M.out.data(), sizeof( float ), M.out.size(), lists ) != M.out.size() ) fail( listName );
            if ( failed ) remove();                            // (the grids get their room on the disk)
        }
    }
    // so many bytes more (or fewer) wait
    void change(double const bytes)
    {
        std::lock_guard<std::mutex> const lock( counting );
        held += bytes;
        peak = std::max( peak, held );
        tell( bytes );
    }
    void fail(std::string const &name)
    {
        psCellStreams::State &S = psCellStreams::state();
        S.failure = "'--ps-cell-streams': cannot write '" + name + "' (" + std::strerror( errno ) + ")";
        S.failed = failed = true;
    }
    void remove()
    {
        failed = true;
        close();
        std::remove( countName.c_str() );
        std::remove( listName.c_str() );
    }
    void close()
    {
        for (std::FILE **const f : { &counts, &lists })
        {
            if ( *f and std::fclose( *f ) != 0 and not failed ) fail( f == &counts ? countName : listName );
            *f = nullptr;
        }
    }

    User_options const &u;
    long const grid[3], from[2], wide[2];
    std::function<void(double)> const tell;
    long const rows, chunks;                                  // of a tile; the tiles of a plane
    std::string const countName, listName;
    long a = 0, b = 0, G = 1;

    std::mutex counting;                                      // (above 'list', whose blocks count themselves out as they go)
    double held = 0., peak = 0.;                              // bytes that wait
    std::mutex m;                                             // the lists and the groups
    std::condition_variable wake;
    std::vector< std::vector<Piece> > list;                   // per group of planes: the blocks that reach it
    std::map<long, Group *> groups;                           // those on their way out, by their first plane
    std::exception_ptr trouble;
    size_t pieces = 0, kept = 0, capped = 0, most = 0;
    double seconds = 0.;

    std::mutex files;
    std::FILE *counts = nullptr, *lists = nullptr;
    std::map<size_t, Made> waiting;                           // tiles before their turn
    size_t written = 0;
    std::atomic<bool> failed{ false };
};
} // namespace

// The faces' labels come from the particles' IDs: where a file has none, they are numbered
static void psCellStreamsNumber(DTFE_State &state)
{
    if ( auto const &store = state.options.psParticleStore ) store->numbered = not store->anyID and store->N > 1;
    if ( std::any_of( state.particles.begin(), state.particles.end(), [](Particle_data &p) { return p.particleID() != 0; } ) or state.particles.size() < 2 ) return;
    for (size_t i = 0; i < state.particles.size(); ++i) state.particles[i].particleID() = uint64_t( i ) + 1;
}
#endif
