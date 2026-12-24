/* The window load of a '--grid-window' run from a partition's flat mesh (ps_flat_mesh.h), where the cache holds no '.tess' of it:
   the kept cells the window can reach and their vertices, as the small CGAL structure that readTriangulationWindow
   (tessellation_cache.h) makes from a '.tess'. The file has no neighbours and no cells around the partition's own: the deposit asks
   for them only to count the vertices' degrees, which the file holds (WindowLoad::degrees), as it does the bound of the mass sum.

   The cell index names the cells of the buckets the window meets. Everything is read in whole stretches: pieces closer than
   GAP bytes are read as one, since an external disk that reads 0.85 GB/s in order gives some 36 MB/s in small pieces (about 0.4 MB
   lost per piece). The cells lie along a curve through the buckets and the vertices in the cells' order (FORMAT 3), so a window's
   share of each array is a few stretches. */

#ifndef PS_FLAT_WINDOW_HEADER
#define PS_FLAT_WINDOW_HEADER

#ifdef PHASE_SPACE

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../posix_compat.h"

#include "ps_flat_mesh.h"
#include "tessellation_cache.h"

namespace psFlat {

struct FileReader
{
    int fd = -1;
    uint64_t bytes = 0, got = 0, pieces = 0;     // the file's size; what was read, in how many pieces
    std::vector<char> buffer;
    static constexpr uint64_t GAP = uint64_t(512) << 10, MOST = uint64_t(16) << 20;

    explicit FileReader(std::string const &path)
    {
        fd = ::open( path.c_str(), O_RDONLY );
        struct stat st;
        if ( fd >= 0 and ::fstat( fd, &st ) == 0 ) bytes = uint64_t( st.st_size );
    }
    FileReader(FileReader const &) = delete;
    FileReader &operator=(FileReader const &) = delete;
    ~FileReader() { if ( fd >= 0 ) ::close( fd ); }

    bool read(uint64_t const at, uint64_t const n, char *const to)
    {
        for (uint64_t done = 0; done < n; )
        {
            ssize_t const r = ::pread( fd, to + done, size_t( std::min<uint64_t>( n - done, uint64_t(1) << 30 ) ), off_t( at + done ) );
            if ( r <= 0 ) return false;
            done += uint64_t( r );
        }
        got += n;
        ++pieces;
        return true;
    }

    // f(k, bytes) for the elements list[k] (ascending) of the section at 'off' of E-byte elements
    template <class List, class F>
    bool elements(uint64_t const off, uint64_t const E, List const &list, F const &f)
    {
        size_t const n = list.size();
        for (size_t a = 0; a < n; )
        {
            uint64_t const first = uint64_t( list[a] ) * E;
            size_t b = a + 1;
            while ( b < n and uint64_t( list[b] ) * E <= ( uint64_t( list[b-1] ) + 1 ) * E + GAP and ( uint64_t( list[b] ) + 1 ) * E - first <= MOST ) ++b;
            uint64_t const len = ( uint64_t( list[b-1] ) + 1 ) * E - first;
            if ( buffer.size() < len ) buffer.resize( size_t( len ) );
            if ( not read( off + first, len, buffer.data() ) ) return false;
            for (size_t k = a; k < b; ++k) f( k, static_cast<char const *>( buffer.data() ) + ( uint64_t( list[k] ) * E - first ) );
            a = b;
        }
        return true;
    }
};

// The header of the flat mesh 'path' when a window run with this descriptor and cell filter can deposit from it (FORMAT 3)
inline bool openFlatWindow(FileReader &file, std::string const &descriptor, FlatFilter const &filter, FlatHeader &h, std::string &why)
{
    if ( file.fd < 0 ) { why = "absent"; return false; }
    std::vector<char> head( size_t( std::min<uint64_t>( file.bytes, 16 ) ) );
    if ( head.size() < 16 or not file.read( 0, 16, head.data() ) ) { why = "unreadable"; return false; }
    uint32_t L = 0, fmt = 0;
    std::memcpy( &L, head.data() + 12, 4 );
    if ( L > ( 1u << 20 ) ) { why = "damaged"; return false; }
    head.resize( size_t( std::min<uint64_t>( file.bytes, 16 + uint64_t(L) + 8 + sizeof(FlatHeader) ) ) );
    if ( not file.read( 0, head.size(), head.data() ) ) { why = "unreadable"; return false; }
    if ( not readFlatHeader( head.data(), head.size(), file.bytes, descriptor, filter, fmt, h, why ) ) return false;
    if ( fmt != FORMAT ) { why = "another format"; return false; }
    return true;
}

#if NO_DIM==3
// Builds in 'dt' the cells of the flat mesh 'path' within reach of the window of 'o' (at least one, so there is a tessellation).
// False, with why, when the file cannot be read as it says.
template <class Tr>
inline bool readFlatWindow(std::string const &path, std::string const &descriptor, FlatFilter const &filter, Tr &dt, User_options const &o,
                           TessellationCache::WindowLoad &info, std::string &why)
{
    FileReader file( path );
    FlatHeader h;
    if ( not openFlatWindow( file, descriptor, filter, h, why ) ) return false;
    uint64_t const nv = h.n.nv, nc = h.n.nc, nMembers = h.len[IMEMB] / sizeof(uint32_t);
    if ( nc == 0 ) { why = "it holds no cell"; return false; }
    if ( nv >= UINT32_MAX or nc >= UINT32_MAX ) { why = "damaged"; return false; }
    why = "damaged or truncated";

    // the window widened by four cells, as readTriangulationWindow's, in the box's units, and the buckets it meets on each axis
    double lo[3], len[3], dx[3], w0[3], w1[3];
    std::vector<uint64_t> bucket[3];
    for (int d = 0; d < 3; ++d)
    {
        lo[d] = double( o.region.coords[2*d] );
        len[d] = double( o.region.coords[2*d+1] ) - lo[d];
        dx[d] = len[d] / double( o.gridSize[d] );
        w0[d] = double( o.psWindowLo[d] ) * dx[d] - 4. * dx[d];               // (from the box's lower edge)
        w1[d] = double( o.psWindowLo[d] + o.psWindowDims[d] ) * dx[d] + 4. * dx[d];
        long const nb = long( h.n.nb[d] );
        double const w = double( nb ) / len[d];
        long a = long( std::floor( w0[d] * w - 1.e-6 ) ), b = long( std::floor( w1[d] * w + 1.e-6 ) );
        if ( not o.periodic ) { a = std::max( 0L, std::min( a, nb - 1 ) ); b = std::max( 0L, std::min( b, nb - 1 ) ); }
        else if ( b - a + 1 >= nb ) { a = 0; b = nb - 1; }
        for (long k = a; k <= b; ++k) bucket[d].push_back( uint64_t( ( ( k % nb ) + nb ) % nb ) );
        std::sort( bucket[d].begin(), bucket[d].end() );
        bucket[d].erase( std::unique( bucket[d].begin(), bucket[d].end() ), bucket[d].end() );
    }
    // the cells these buckets name: the ends of each bucket's list (the start of the next), then the lists
    std::vector<uint64_t> ends, at;
    for (uint64_t const x : bucket[0]) for (uint64_t const y : bucket[1]) for (uint64_t const z : bucket[2])
    {
        uint64_t const b = ( x * uint64_t( h.n.nb[1] ) + y ) * uint64_t( h.n.nb[2] ) + z;
        if ( ends.empty() or ends.back() != b ) ends.push_back( b );
        ends.push_back( b + 1 );
    }
    at.resize( ends.size() );
    if ( not file.elements( h.off[ISTART], 8, ends, [&](size_t const k, char const *p) { std::memcpy( &at[k], p, 8 ); } ) ) return false;
    std::vector<uint64_t> cells;                                             // (first the lists' places, then the cells they name)
    size_t inWindow = 0;
    for (size_t k = 0; k + 1 < ends.size(); ++k)
    {
        if ( at[k+1] < at[k] or at[k+1] > nMembers ) return false;           // (between two buckets too: the starts ascend)
        uint64_t const x = ends[k] / ( uint64_t( h.n.nb[1] ) * uint64_t( h.n.nb[2] ) ), y = ends[k] / uint64_t( h.n.nb[2] ) % uint64_t( h.n.nb[1] ),
                       z = ends[k] % uint64_t( h.n.nb[2] );
        if ( ends[k+1] != ends[k] + 1 or not std::binary_search( bucket[0].begin(), bucket[0].end(), x )
             or not std::binary_search( bucket[1].begin(), bucket[1].end(), y ) or not std::binary_search( bucket[2].begin(), bucket[2].end(), z ) ) continue;
        for (uint64_t m = at[k]; m < at[k+1]; ++m) cells.push_back( m );
        ++inWindow;
    }
    bool good = true;
    {
        std::vector<uint64_t> named( cells.size() );
        if ( not file.elements( h.off[IMEMB], 4, cells, [&](size_t const k, char const *p)
             { uint32_t c; std::memcpy( &c, p, 4 ); named[k] = c; good = good and c < nc; } ) or not good ) return false;
        cells.swap( named );
    }
    std::sort( cells.begin(), cells.end() );
    cells.erase( std::unique( cells.begin(), cells.end() ), cells.end() );
    if ( cells.empty() ) cells.push_back( 0 );
    std::vector<uint32_t> tet( 4 * cells.size() );
    if ( not file.elements( h.off[CELLS], 16, cells, [&](size_t const k, char const *p) { std::memcpy( &tet[4*k], p, 16 ); } ) ) return false;
    std::vector<uint32_t> vert( tet );
    std::sort( vert.begin(), vert.end() );
    vert.erase( std::unique( vert.begin(), vert.end() ), vert.end() );
    if ( vert.back() >= nv ) return false;
    auto const numberVertices = [&]()
    {
        for (uint32_t &t : tet) t = uint32_t( std::lower_bound( vert.begin(), vert.end(), t ) - vert.begin() );
    };
    numberVertices();
    std::vector<double> euler( 3 * vert.size() );
    static_assert( sizeof(PosReal) == sizeof(double), "FORMAT 3 stores the Eulerian positions as doubles" );
    if ( not file.elements( h.off[EULER], 24, vert, [&](size_t const k, char const *p) { std::memcpy( &euler[3*k], p, 24 ); } ) ) return false;

    // of these the cells whose own extent meets the widened window (a bucket is a few tetrahedra wide, a window may be one cell thin)
    size_t kept = 0;
    std::vector<uint8_t> used( vert.size(), 0 );
    for (size_t k = 0; k < cells.size(); ++k)
    {
        bool meets = true;
        for (int d = 0; d < 3 and meets; ++d)
        {
            double const x0 = euler[3*size_t( tet[4*k] )+size_t(d)];
            double eLo = x0, eHi = x0;
            for (size_t v = 1; v < 4; ++v)
            {
                double x = euler[3*size_t( tet[4*k+v] )+size_t(d)];
                if ( o.periodic ) x -= len[d] * std::nearbyint( ( x - x0 ) / len[d] );
                eLo = std::min( eLo, x );
                eHi = std::max( eHi, x );
            }
            // (an edge about half a box long: either image counts)
            if ( o.periodic and 2. * ( eHi - eLo ) > len[d] - 16. * dx[d] ) continue;
            double const a = eLo - lo[d], b = eHi - lo[d];
            if ( not o.periodic ) { meets = a <= w1[d] and b >= w0[d]; continue; }
            // some image [a, b] + k L meets [w0, w1]: k >= (w0 - b) / L and k <= (w1 - a) / L
            meets = std::ceil( ( w0[d] - b ) / len[d] ) <= std::floor( ( w1[d] - a ) / len[d] );
        }
        if ( not meets and not ( kept == 0 and k + 1 == cells.size() ) ) continue;
        for (size_t v = 0; v < 4; ++v) { tet[4*kept+v] = tet[4*k+v]; used[tet[4*k+v]] = 1; }
        cells[kept++] = cells[k];
    }
    cells.resize( kept );
    tet.resize( 4 * kept );
    {   // the vertices they use, numbered anew in the file's order
        std::vector<uint32_t> number( vert.size(), 0 );
        size_t n = 0;
        for (size_t i = 0; i < vert.size(); ++i)
        {
            if ( not used[i] ) continue;
            number[i] = uint32_t( n );
            vert[n] = vert[i];
            for (size_t d = 0; d < 3; ++d) euler[3*n+d] = euler[3*i+d];
            ++n;
        }
        vert.resize( n );
        for (uint32_t &t : tet) t = number[t];
    }

    typedef typename Tr::Triangulation_data_structure Tds;
    typedef typename Tr::Vertex_handle Vertex_handle;
    typedef typename Tr::Cell_handle Cell_handle;
    typedef typename Tr::Point TrPoint;
    Tds &tds = dt.tds();
    tds.clear();
    dt.set_infinite_vertex( tds.create_vertex() );
    tds.set_dimension( 3 );
    Vertex_handle const inf = dt.infinite_vertex();
    std::vector<Vertex_handle> V( vert.size() );
    for (Vertex_handle &v : V) v = tds.create_vertex();
    bool ok = file.elements( h.off[LAG], 24, vert, [&](size_t const k, char const *p)
    {
        double q[3];
        std::memcpy( q, p, 24 );
        V[k]->set_point( TrPoint( q[0], q[1], q[2] ) );
        for (int d = 0; d < 3; ++d) V[k]->info().eulerianPosition( d ) = PosReal( euler[3*k+size_t(d)] );
    } );
    auto const reals = [&](Section const s, size_t const comp, auto const &set)
    {
        if ( comp == 0 or not ok ) return;
        ok = file.elements( h.off[s], comp * sizeof(Real), vert, [&](size_t const k, char const *p)
        {
            for (size_t j = 0; j < comp; ++j) { Real x; std::memcpy( &x, p + j * sizeof(Real), sizeof x ); set( V[k]->info(), int( j ), x ); }
        } );
    };
    typedef typename std::remove_reference<decltype( V[0]->info() )>::type Info;
    reals( DEN, 1, [](Info &i, int, Real const x) { i.setDensity( x ); } );
    reals( WEIGHT, 1, [](Info &i, int, Real const x) { i.setWeight( x ); } );
#ifdef VELOCITY
    reals( VEL, noVelComp, [](Info &i, int const j, Real const x) { i.velocity( j ) = x; } );
#endif
#ifdef SCALAR
    reals( SCAL, noScalarComp, [](Info &i, int const j, Real const x) { i.scalar( j ) = x; } );
#endif
    ok = ok and file.elements( h.off[PID], 8, vert, [&](size_t const k, char const *p) { uint64_t x; std::memcpy( &x, p, 8 ); V[k]->info().setParticleID( x ); } );
    ok = ok and file.elements( h.off[DEGREE], 4, vert, [&](size_t const k, char const *p) { std::memcpy( &V[k]->info().psDegree(), p, 4 ); } );
    if ( not ok ) return false;

    Cell_handle const stub = tds.create_cell();      // (what lies across every face)
    stub->set_vertices( inf, inf, inf, inf );
    stub->set_neighbors( stub, stub, stub, stub );
    inf->set_cell( stub );
    for (size_t k = 0; k < kept; ++k)
    {
        Cell_handle const c = tds.create_cell();
        for (int v = 0; v < 4; ++v)
        {
            Vertex_handle const x = V[tet[4*k+size_t(v)]];
            c->set_vertex( v, x );
            x->set_cell( c );
        }
        c->set_neighbors( stub, stub, stub, stub );
    }
    info.nVertices = size_t( dt.number_of_vertices() );
    info.nCellsLoaded = kept + 1;
    info.cellsInFile = info.finiteInFile = nc;
    info.ord.swap( cells );
    info.degrees = true;
    info.massBound = h.massBound;
    static bool const prof = Env::flag( "LAMINA_WINDOW_LOAD_PROFILE" );
    if ( prof )
        std::fprintf( stderr, "LAMINA_WINDOW_LOAD_PROFILE: flat mesh, %zu of %llu cells, %zu vertices, %zu buckets; read %.3f of %.1f MB in %llu pieces\n",
                      kept, (unsigned long long)nc, vert.size(), inWindow, double( file.got ) / 1.e6, double( file.bytes ) / 1.e6,
                      (unsigned long long)file.pieces );
    why.clear();
    return true;
}
#endif

} // namespace psFlat

#endif
#endif
