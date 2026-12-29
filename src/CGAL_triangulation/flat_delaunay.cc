/* The incremental Delaunay tessellation of flat_delaunay.h. */

#include "flat_delaunay.h"
#include "flat_vectors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace flatDelaunay
{
namespace
{
int32_t const EMPTY = 2, SPARE = 3;     // two cells that are none (insert)

// the sign of the orientation of a b c d: the determinant when it exceeds its error (the constant of CGAL's static filter)
inline int orientation(double const *a, double const *b, double const *c, double const *d, Signs &asked)
{
    double const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    double const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    double const wx = d[0] - a[0], wy = d[1] - a[1], wz = d[2] - a[2];
    double const det = ux * ( vy * wz - vz * wy ) + uy * ( vz * wx - vx * wz ) + uz * ( vx * wy - vy * wx );
    double const mx = std::max( std::fabs( ux ), std::max( std::fabs( vx ), std::fabs( wx ) ) );
    double const my = std::max( std::fabs( uy ), std::max( std::fabs( vy ), std::fabs( wy ) ) );
    double const mz = std::max( std::fabs( uz ), std::max( std::fabs( vz ), std::fabs( wz ) ) );
    double const e = 6e-15 * mx * my * mz;
    if ( det > e ) return 1;
    if ( det < -e ) return -1;
    return exactOrientation( a, b, c, d, asked );
}

// the cell of a link (4 x cell + face)
static_assert( sizeof( Cell ) == 64, "the links are multiples of 4, the cells of 64" );
FLAT_INLINE Cell &behind(Cell *const cells, int32_t const link)
{ return *reinterpret_cast<Cell*>( reinterpret_cast<char*>( cells ) + ( size_t( uint32_t( link ) & ~3u ) << 4 ) ); }
FLAT_INLINE Cell const &behind(Cell const *const cells, int32_t const link)
{ return *reinterpret_cast<Cell const*>( reinterpret_cast<char const*>( cells ) + ( size_t( uint32_t( link ) & ~3u ) << 4 ) ); }
/* The Hilbert curve by a table, two levels at a time (Hamilton's description: a cube is known by the corner where the curve comes
   in and the axis along which it leaves; a corner or an octant is three bits, one for each axis). */
struct Curve
{
    uint16_t step[24][64];      // [corner x 3 + axis][the place's two bits on each axis]: the next state x 64 + 6 bits of the curve
    static constexpr unsigned right(unsigned const b, unsigned const by) { return ( b >> by | b << ( 3 - by ) ) & 7u; }
    static constexpr unsigned left(unsigned const b, unsigned const by) { return ( b << by | b >> ( 3 - by ) ) & 7u; }
    static constexpr unsigned place(unsigned &corner, unsigned &axis, unsigned const octant)
    {
        unsigned const g = right( octant ^ corner, ( axis + 1 ) % 3 ), w = ( g ^ g >> 1 ^ g >> 2 ) & 7u;    // (Gray's code undone)
        unsigned const e = w == 0 ? 0 : 2 * ( ( w - 1 ) / 2 ), odd = w == 0 ? 7 : ( w - 1 ) | 1u;
        corner ^= left( e ^ e >> 1, ( axis + 1 ) % 3 );
        axis = ( axis + 1 + ( odd == 3 ? 2 : odd == 7 ? 0 : 1 ) ) % 3;
        return w;
    }
    constexpr Curve() : step()
    {
        for (unsigned s = 0; s < 24; ++s)
            for (unsigned p = 0; p < 64; ++p)
            {
                unsigned corner = s / 3, axis = s % 3;
                unsigned const x = p >> 4, y = p >> 2 & 3u, z = p & 3u;
                unsigned const a = place( corner, axis, x >> 1 | ( y >> 1 ) << 1 | ( z >> 1 ) << 2 );
                unsigned const b = place( corner, axis, ( x & 1u ) | ( y & 1u ) << 1 | ( z & 1u ) << 2 );
                step[s][p] = uint16_t( ( corner * 3 + axis ) << 6 | a << 3 | b );
            }
    }
};
constexpr Curve curve;

// The place of a cell of the cube (2^LEVELS)^3 along the curve
int const LEVELS = 18;
inline uint64_t hilbert(uint32_t const x, uint32_t const y, uint32_t const z)
{
    uint64_t key = 0;
    unsigned state = 0;
    for (int b = LEVELS - 2; b >= 0; b -= 2)
    {
        unsigned const t = curve.step[state][( x >> b & 3u ) << 4 | ( y >> b & 3u ) << 2 | ( z >> b & 3u )];
        key = key << 6 | ( t & 63u );
        state = t >> 6;
    }
    return key;
}
// The table of a boundary's edges (from, to): a square of 'width' vertices ...
template <class Width> struct Square
{
    int32_t *at;
    Width width;
    int32_t &operator()(uint32_t const from, uint32_t const to) const { return at[from * width + to]; }
};
// ... or their hash: 'key' is 0 where a place is free, and mask + 1 of them, a power of two, are more than the edges
struct Hash
{
    int32_t *at;
    uint64_t *key;
    size_t mask;
    int32_t &operator()(uint32_t const from, uint32_t const to) const
    {
        uint64_t const k = ( uint64_t( from ) << 32 | to ) + 1;
        size_t i = size_t( k * 0x9e3779b97f4a7c15u >> 32 ) & mask;
        while ( key[i] != 0 && key[i] != k ) i = ( i + 1 ) & mask;
        key[i] = k;
        return at[i];
    }
};

} // namespace

// The rounds (each point in the last one with a chance of 7 in 8, else in the one before, and so on: a random order keeps the
// cavities small whatever the points are) and the curve inside each; or the curve alone
void Tessellation::sortPoints(double const *const p, size_t const n, bool const rounds)
{
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], p[3*i+d] ); hi[d] = std::max( hi[d], p[3*i+d] ); }
    double const side = std::max( std::max( hi[0] - lo[0], hi[1] - lo[1] ), std::max( hi[2] - lo[2], 1e-300 ) );
    double const f = double( ( 1u << LEVELS ) - 1 ) / side;
    int const CURVE = 3 * LEVELS;                 // the curve's bits; the round's five are above them
    int top = 0;
    while ( rounds && ( size_t( 64 ) << ( 3 * top ) ) < n ) ++top;
    order.resize( n );
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < n; ++i)
    {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int round = top;
        for (uint64_t r = rng >> 8; round > 0 && ( r & 7u ) == 0; r >>= 3) --round;
        order[i] = Place{ uint64_t( round ) << CURVE | hilbert( uint32_t( ( p[3*i] - lo[0] ) * f ), uint32_t( ( p[3*i+1] - lo[1] ) * f ),
                                                                 uint32_t( ( p[3*i+2] - lo[2] ) * f ) ), uint32_t( i ) };
    }
    auto const before = [](Place const &a, Place const &b) { return a.key != b.key ? a.key < b.key : a.point < b.point; };
    if ( n < 2000 ) { std::sort( order.begin(), order.end(), before ); return; }
    // by the upper 33 bits, the least significant digit first; where points share these (a crowd), by the others too
    int const BITS = 11, low = CURVE + 5 - 3 * BITS;
    other.resize( n );
    std::vector<uint32_t> count( size_t( 3 ) << BITS, 0 );
    uint32_t const mask = ( 1u << BITS ) - 1;
    for (Place const &q : order)
        for (int d = 0; d < 3; ++d) ++count[size_t( d ) << BITS | size_t( q.key >> ( low + d * BITS ) & mask )];
    for (int d = 0; d < 3; ++d)
    {
        uint32_t *const next = &count[size_t( d ) << BITS];
        uint32_t sum = 0;
        for (size_t b = 0; b <= mask; ++b) { uint32_t const m = next[b]; next[b] = sum; sum += m; }
        for (Place const &q : order) other[next[q.key >> ( low + d * BITS ) & mask]++] = q;
        order.swap( other );
    }
    for (size_t a = 0; a < n; )
    {
        size_t b = a + 1;
        while ( b < n && order[b].key >> low == order[a].key >> low ) ++b;
        if ( b - a > 1 ) std::sort( order.begin() + long( a ), order.begin() + long( b ), before );
        a = b;
    }
}

// is p inside the cell's circumsphere, where the sphere in single precision cannot tell: the determinant less its error (the
// constant of CGAL's static filter), else exactly
int Tessellation::unsure(int32_t const c, double const *const p)
{
    ++nDouble;
    int32_t const *const v = cell[size_t( c )].v;
    double const *const q[4] = { &x[3 * size_t( v[0] )], &x[3 * size_t( v[1] )], &x[3 * size_t( v[2] )], &x[3 * size_t( v[3] )] };
    double t[4][3], tt[4], m[3] = { 0., 0., 0. };
    for (int a = 0; a < 4; ++a)
    {
        for (int d = 0; d < 3; ++d) { t[a][d] = q[a][d] - p[d]; m[d] = std::max( m[d], std::fabs( t[a][d] ) ); }
        tt[a] = t[a][0] * t[a][0] + t[a][1] * t[a][1] + t[a][2] * t[a][2];
    }
    auto const minor = [&](int const a, int const b) { return t[a][0] * t[b][1] - t[a][1] * t[b][0]; };
    double const m01 = minor( 0, 1 ), m02 = minor( 0, 2 ), m03 = minor( 0, 3 ), m12 = minor( 1, 2 ), m13 = minor( 1, 3 ), m23 = minor( 2, 3 );
    double const d123 = t[1][2] * m23 - t[2][2] * m13 + t[3][2] * m12, d023 = t[0][2] * m23 - t[2][2] * m03 + t[3][2] * m02;
    double const d013 = t[0][2] * m13 - t[1][2] * m03 + t[3][2] * m01, d012 = t[0][2] * m12 - t[1][2] * m02 + t[2][2] * m01;
    double const det = tt[0] * d123 - tt[1] * d023 + tt[2] * d013 - tt[3] * d012;
    double const top = std::max( m[0], std::max( m[1], m[2] ) ), e = 2e-13 * m[0] * m[1] * m[2] * top * top;
    if ( det > e ) return 1;
    if ( det < -e ) return -1;
    return exactInSphere( q[0], q[1], q[2], q[3], p, signs );
}

// inside (1), outside (-1), or p is one of the cell's points (0)
inline int Tessellation::conflict(int32_t const c, double const *const p)
{
    Cell const &C = cell[size_t( c )];
    float const dx = float( ( p[0] - origin[0] ) * scale ) - C.c[0], dy = float( ( p[1] - origin[1] ) * scale ) - C.c[1],
                dz = float( ( p[2] - origin[2] ) * scale ) - C.c[2], d = dx * dx + dy * dy + dz * dz;
    if ( d < C.in ) return 1;
    if ( d > C.out ) return -1;
    return unsure( c, p );
}

void Tessellation::circumsphere(size_t const c, double (&centre)[3], double &radius) const
{
    int32_t const *const v = cell[c].v;
    double const *const p = &x[3 * size_t( v[0] )];
    double t[3][3], tt[3];
    for (int a = 0; a < 3; ++a)
    {
        for (int d = 0; d < 3; ++d) t[a][d] = x[3 * size_t( v[a + 1] ) + size_t( d )] - p[d];
        tt[a] = t[a][0] * t[a][0] + t[a][1] * t[a][1] + t[a][2] * t[a][2];
    }
    double N[3], X[3][3];
    for (int d = 0; d < 3; ++d)
    {
        int const e = ( d + 1 ) % 3, f = ( d + 2 ) % 3;
        for (int a = 0; a < 3; ++a)
        {
            double const *const s = t[( a + 1 ) % 3], *const u = t[( a + 2 ) % 3];
            X[a][d] = s[e] * u[f] - s[f] * u[e];
        }
        N[d] = tt[0] * X[0][d] + tt[1] * X[1][d] + tt[2] * X[2][d];
    }
    double const inv = 0.5 / ( t[0][0] * X[0][0] + t[0][1] * X[0][1] + t[0][2] * X[0][2] );
    double rr = 0.;
    for (int d = 0; d < 3; ++d) { double const o = N[d] * inv; centre[d] = p[d] + o; rr += o * o; }
    radius = std::sqrt( rr );
}

Tessellation::Walls Tessellation::walls(double const (&lo)[3], double const (&hi)[3]) const
{
    Walls W;
    for (int d = 0; d < 3; ++d)
    {   // (the walls and a centre's distance from them are each good to 2^-24 of the coordinates)
        double const l = ( lo[d] - origin[d] ) * scale, h = ( hi[d] - origin[d] ) * scale;
        W.lo[d] = float( l + 4e-7 * ( 1. + std::fabs( l ) ) );
        W.hi[d] = float( h - 4e-7 * ( 1. + std::fabs( h ) ) );
    }
    return W;
}

// Of four cells: the squared distance of 'at' (p in the cells' own coordinates) from their centres, less 'in'; and whether that is
// too close to call for one of them (unsure: 0 or a sign that is none)
#define FLAT_FOUR_TESTS( d0, d1, d2, d3, inside, clear )                                                                         \
    Cell const &c0_ = d0, &c1_ = d1, &c2_ = d2, &c3_ = d3;                                                                        \
    F4 X_ = load( c0_.c ), Y_ = load( c1_.c ), Z_ = load( c2_.c ), I_ = load( c3_.c );                                            \
    turn( X_, Y_, Z_, I_ );                                                                                                      \
    X_ = px - X_; Y_ = py - Y_; Z_ = pz - Z_;                                                                                    \
    F4 const D_ = X_ * X_ + Y_ * Y_ + Z_ * Z_, inside = D_ - I_, clear = inside * ( D_ - F4{ c0_.out, c1_.out, c2_.out, c3_.out } );

/* A cell whose circumsphere holds p. -1: p is a point the tessellation has. From the last cell made on, always to the neighbour
   whose sphere p lies deepest in, or least far out of (|p - c|^2 - r^2; two neighbours' spheres agree in this on the plane of their
   face, so it falls all the way to the cell around p). Where rounding stops that, by orientations: across any face p lies beyond. */
int32_t Tessellation::locate(double const *const p, float const (&at)[4])
{
    Cell const *const cells = cell.get();
    int32_t c = hint;
    {
        Cell const &C = cells[c];
        float const dx = at[0] - C.c[0], dy = at[1] - C.c[1], dz = at[2] - C.c[2];
        float here = dx * dx + dy * dy + dz * dz - C.in;
        if ( here < 0.f ) return c;
        F4 const px = four( at[0] ), py = four( at[1] ), pz = four( at[2] );
        for (int steps = 0; steps < 64; ++steps)
        {
            int32_t const *const n = cells[c].n;
            FLAT_FOUR_TESTS( behind( cells, n[0] ), behind( cells, n[1] ), behind( cells, n[2] ), behind( cells, n[3] ), depth, clear )
            (void)clear;
            ++nWalk;
            float const a = depth[0], b = depth[1], e = depth[2], f = depth[3];
            int const i = b < a ? 1 : 0, j = f < e ? 3 : 2;
            float const u = b < a ? b : a, w = f < e ? f : e, least = w < u ? w : u;
            if ( !( least < here ) ) break;
            here = least;
            c = n[w < u ? j : i] >> 2;
            if ( least < 0.f ) return c;
        }
    }
    int32_t from = -1;
    uint32_t r = stamp;
    for (;;)
    {
        int const in = conflict( c, p );
        if ( in > 0 ) return c;
        Cell const &C = cells[c];
        if ( in == 0 ) return -1;
        ++nWalk;
        double const *const q[4] = { &x[3 * size_t( C.v[0] )], &x[3 * size_t( C.v[1] )], &x[3 * size_t( C.v[2] )], &x[3 * size_t( C.v[3] )] };
        r = r * 1664525u + 1013904223u;
        int32_t next = -1;
        for (int k = 0; k < 4; ++k)
        {
            int const i = int( ( r >> 16 ) + uint32_t( k ) ) & 3;
            if ( C.n[i] >> 2 == from || C.n[i] < 4 ) continue;
            double const *t[4] = { q[0], q[1], q[2], q[3] };
            t[i] = p;
            if ( orientation( t[0], t[1], t[2], t[3], signs ) < 0 ) { next = C.n[i] >> 2; break; }
        }
        if ( next < 0 ) return c;   // (inside the cell: inside its sphere)
        from = c;
        c = next;
    }
}

bool Tessellation::insert(int32_t const point)
{
    double const *const p = &x[3 * size_t( point )];
    double const away[3] = { ( p[0] - origin[0] ) * scale, ( p[1] - origin[1] ) * scale, ( p[2] - origin[2] ) * scale };
    float const at[4] = { float( away[0] ), float( away[1] ), float( away[2] ), 0.f };
    int32_t const seed = locate( p, at );
    if ( seed < 0 ) return false;

    /* The cavity: the cells whose circumsphere holds p, from the one found across faces; and the ways out of it. A cell on the list
       is written as the way into it (4 x cell + face), so that no face is looked through twice. Four cells are looked at at a time,
       the twelve tests made before the first one's outcome is asked for; where fewer are waiting, the empty cell makes up the
       number. Nothing branches on an outcome (half of them would be mispredicted) */
    uint32_t const IN = ++stamp;
    size_t nCav = 1, m = 0;
    {
        Cell *const cells = cell.get();
        F4 const px = four( at[0] ), py = four( at[1] ), pz = four( at[2] );
        int32_t *cav = cavity.data(), *edge = rim.data();
        cells[EMPTY].mark = IN;
        cells[seed].mark = IN;
        int32_t way[12];
        Cell *next[12];
        alignas( 16 ) float depth[12], sure[12];
        auto const look = [&](auto const tests)
        {
            I4 all = { -1, -1, -1, -1 };
            for (int j = 0; j < tests; j += 4)
            {
                FLAT_FOUR_TESTS( *next[j], *next[j+1], *next[j+2], *next[j+3], inside, clear )
                *reinterpret_cast<F4*>( depth + j ) = inside;
                *reinterpret_cast<F4*>( sure + j ) = clear;
                all &= I4( clear > four( 0.f ) );
            }
            if ( __builtin_expect( ( all[0] & all[1] & all[2] & all[3] ) == 0, 0 ) )
                for (int j = 0; j < tests; ++j)
                    if ( !( sure[j] > 0.f ) )
                    {
                        bool again = next[j]->mark == IN;
                        for (int i = 0; i < j; ++i) again = again || ( next[i] == next[j] && depth[i] < 0.f );
                        depth[j] = again || unsure( way[j] >> 2, p ) > 0 ? -1.f : 1.f;
                    }
            // (one on the list already is found inside again)
            size_t in = nCav, out = m;
            for (int j = 0; j < tests; ++j)
            {
                Cell &s = *next[j];
                uint32_t bit;
                std::memcpy( &bit, depth + j, 4 );
                uint32_t const inside = bit >> 31, before = s.mark == IN;
                s.mark = inside ? IN : s.mark;
                cav[in] = edge[out] = way[j];
                in += inside; in -= before;
                out += 1u; out -= inside;
            }
            nCav = in; m = out;
        };
        for (int i = 0; i < 4; ++i) { way[i] = cells[seed].n[i]; next[i] = &behind( cells, way[i] ); }
        cav[0] = seed << 2;
        look( std::integral_constant<int, 4>() );
        for (size_t k = 1; k < nCav; )
        {
            if ( nCav + 16 > cavity.size() || m + 16 > rim.size() )
            {
                cavity.resize( 2 * cavity.size() ); rim.resize( 2 * rim.size() );
                cav = cavity.data(); edge = rim.data();
            }
            for (size_t j = nCav; j < nCav + 3; ++j) cav[j] = EMPTY << 2;
            for (size_t j = 0; j < 4; ++j)
            {
                int32_t const e = cav[k + j];
                int32_t const *const n = behind( cells, e ).n;
                for (int i = 1; i < 4; ++i)
                {
                    int32_t const to = n[( e & 3 ) ^ i];
                    way[3 * j + size_t( i ) - 1] = to;
                    next[3 * j + size_t( i ) - 1] = &behind( cells, to );
                }
            }
            k = std::min( k + 4, nCav );
            look( std::integral_constant<int, 12>() );
        }
    }

    // the new cells' places: first those of cells that died before (this cavity's are read once more, and are the next one's)
    size_t const dead = std::min( freeCells.size(), m );
    if ( created.size() < m + 16 ) created.resize( std::max( 2 * m + 16, size_t( 1024 ) ) );
    int32_t *const id = created.data();
    if ( dead ) std::memcpy( id, freeCells.data() + ( freeCells.size() - dead ), dead * sizeof( int32_t ) );
    freeCells.resize( freeCells.size() - dead );
    for (size_t j = dead, c = nCells; j < m; ++j, ++c) id[j] = int32_t( c );
    nCells += m - dead;
    if ( nCells > room ) makeRoom( nCells + nCells / 2 );
    if ( adding ) made.insert( made.end(), id, id + m );

    /* The new cells: p and the three vertices of a boundary face, which stand in the dead cell so that p completes them to a
       positively oriented one. The boundary's vertices are numbered (a sphere's triangulation: m / 2 + 2 of them), and each cell is
       joined to its neighbours by the face's edges: opposite v[1 + a] lie p and the face's other two vertices */
    Cell *const cells = cell.get();
    size_t width = 32;
    while ( width < m / 2 + 2 ) width *= 2;
    bool const many = width > 2048;                   // (a point with very many neighbours: the square would take gigabytes)
    if ( !many && table.size() < width * width ) table.resize( width * width );
    if ( many ) { hashed.assign( 16 * width, 0 ); table.resize( std::max( table.size(), hashed.size() ) ); }
    if ( corner.size() < 3 * m + 4 )
    {
        corner.resize( std::max( 6 * m, size_t( 4096 ) ) );
        face.resize( corner.size() );
        side.resize( 4 * corner.size() );
    }
    Face *const F = face.data();
    uint32_t nSlots = 0;
    auto const link = [&](auto const T)
    {
        int32_t const *const edge = rim.data();
        int32_t *const which = corner.data();
        int32_t *const slot = slotOf.data(), slots = 0;
        for (size_t j = 0; j < m; ++j)
        {
            int32_t const out = edge[j], to = id[j] << 2;
            int32_t &back = behind( cells, out ).n[out & 3], by = back;
            back = to;
            int32_t const *const v = behind( cells, by ).v;
            Cell &C = behind( cells, to );
            uint32_t s[3];
            C.v[0] = point;
            for (int a = 0; a < 3; ++a)
            {
                int32_t const w = v[( by & 3 ) ^ ( a + 1 )];
                C.v[a + 1] = w;
                int32_t const had = slot[uint32_t( w )], e = had < 0 ? slots : had;
                which[slots] = w;
                slot[uint32_t( w )] = e;
                s[a] = uint32_t( e );
                slots += int32_t( uint32_t( had ) >> 31 );
            }
            F[j].s[0] = s[0]; F[j].s[1] = s[1]; F[j].s[2] = s[2];
            C.n[0] = out;
            T( s[1], s[2] ) = to | 1;
            T( s[2], s[0] ) = to | 2;
            T( s[0], s[1] ) = to | 3;
        }
        nSlots = uint32_t( slots );
        for (int32_t k = 0; k < slots; ++k) slot[uint32_t( which[k] )] = -1;
    };
    Square<std::integral_constant<uint32_t, 32>> const by32 = { table.data(), {} };
    Square<uint32_t> const byWidth = { table.data(), uint32_t( width ) };
    Hash const byHash = { table.data(), hashed.data(), hashed.size() - 1 };
    if ( width == 32 ) link( by32 ); else if ( many ) link( byHash ); else link( byWidth );
    for (size_t j = 0; j < nCav; ++j) { int32_t const c = cavity[j] >> 2; cells[c].v[0] = -1; freeCells.push_back( c ); }

    // the boundary's vertices less p, and their distances from it
    float *const S = side.data();
    for (size_t s = 0; s < nSlots; ++s)
    {
        double const *const q = &x[3 * size_t( corner[s] )];
        S[4*s] = float( ( q[0] - p[0] ) * scale ); S[4*s+1] = float( ( q[1] - p[1] ) * scale ); S[4*s+2] = float( ( q[2] - p[2] ) * scale );
    }
    for (size_t s = 0; s < nSlots; s += 4)
    {
        F4 *const t = reinterpret_cast<F4*>( S + 4 * s );
        F4 a = t[0], b = t[1], c = t[2], d = t[3];
        turn( a, b, c, d );
        d = root( a * a + b * b + c * c );
        turn( a, b, c, d );
        t[0] = a; t[1] = b; t[2] = c; t[3] = d;
    }

    /* Their circumspheres. With u, v, w a face's vertices less p:
           centre - p = o = N / (2 det),   N = |u|^2 v x w + |v|^2 w x u + |w|^2 u x v,   det = u . (v x w),
       all in single precision, F = 2^-24. Counted in roundings, N is good to 20 F P S and det to 12 F P, with P = |u| |v| |w| and
       S = |u| + |v| + |w|, so o to F P (20 S + 23 |o|) / (2 |det|) + 2 F |o|; half as much again is taken for the first term: e. The
       centre and the point tested are rounded too, to F of the coordinates' size X each: together the centre is off by
       E = e + 2 F (X + |o|). For a point at distance d of it the error of d^2 - |o|^2 is at most 2 (d + |o|) E, and
       4 F (d^2 + |o|^2) of the sums and of the limit itself; at d near |o| that is 4 |o| E + 8 F |o|^2, and twice as much vouches for
       every other d as well while it is far below |o|^2 (else the sphere is never vouched for: out = infinity, in = - infinity). */
    auto const spheres = [&](auto const T)
    {
        float const F1 = 5.9604645e-8f, huge = std::numeric_limits<float>::infinity();
        float const X = std::fabs( at[0] ) + std::fabs( at[1] ) + std::fabs( at[2] );
        F4 const cx = four( at[0] ), cy = four( at[1] ), cz = four( at[2] );
        F4 const lx = four( float( away[0] - double( at[0] ) ) ), ly = four( float( away[1] - double( at[1] ) ) ), lz = four( float( away[2] - double( at[2] ) ) );
        for (size_t j = m; j < m + 3; ++j) { F[j] = F[m - 1]; id[j] = SPARE; }
        for (size_t j = 0; j < m; j += 4)
        {
            Face const *const f = F + j;
            F4 ux = load( S + 4 * f[0].s[0] ), uy = load( S + 4 * f[1].s[0] ), uz = load( S + 4 * f[2].s[0] ), lu = load( S + 4 * f[3].s[0] );
            F4 vx = load( S + 4 * f[0].s[1] ), vy = load( S + 4 * f[1].s[1] ), vz = load( S + 4 * f[2].s[1] ), lv = load( S + 4 * f[3].s[1] );
            F4 wx = load( S + 4 * f[0].s[2] ), wy = load( S + 4 * f[1].s[2] ), wz = load( S + 4 * f[2].s[2] ), lw = load( S + 4 * f[3].s[2] );
            turn( ux, uy, uz, lu ); turn( vx, vy, vz, lv ); turn( wx, wy, wz, lw );
            F4 const uu = lu * lu, vv = lv * lv, ww = lw * lw;
            F4 const ax = vy * wz - vz * wy, ay = vz * wx - vx * wz, az = vx * wy - vy * wx;
            F4 const bx = wy * uz - wz * uy, by = wz * ux - wx * uz, bz = wx * uy - wy * ux;
            F4 const ex = uy * vz - uz * vy, ey = uz * vx - ux * vz, ez = ux * vy - uy * vx;
            F4 const inv = four( 0.5f ) / ( ux * ax + uy * ay + uz * az );
            F4 const ox = ( uu * ax + vv * bx + ww * ex ) * inv, oy = ( uu * ay + vv * by + ww * ey ) * inv, oz = ( uu * az + vv * bz + ww * ez ) * inv;
            F4 const rr = ox * ox + oy * oy + oz * oz, r = root( rr );
            // (positively oriented: inv is not negative, and where rounding makes it so nothing is vouched for)
            F4 const e = four( F1 ) * inv * ( lu * lv * lw ) * ( four( 30.f ) * ( lu + lv + lw ) + four( 34.f ) * r );
            F4 const err = four( 8.f ) * r * ( e + four( 2.f * F1 * X ) ) + four( 32.f * F1 ) * rr;
            I4 const good = I4( err < four( 1e-2f ) * rr ) & I4( uu + vv + ww > four( 1e-12f ) ) & I4( inv > four( 0.f ) );
            F4 a = cx + ( ox + lx ), b = cy + ( oy + ly ), c = cz + ( oz + lz ), in = good ? rr - err : four( -huge );
            F4 const most = good ? rr + err : four( huge );
            turn( a, b, c, in );
            F4 const sphere[4] = { a, b, c, in };
            for (size_t l = 0; l < 4; ++l)
            {
                uint32_t const *const s = f[l].s;
                Cell &C = cells[size_t( uint32_t( id[j + l] ) )];
                C.n[1] = T( s[2], s[1] );
                C.n[2] = T( s[0], s[2] );
                C.n[3] = T( s[1], s[0] );
                *reinterpret_cast<F4*>( C.c ) = sphere[l];
                *reinterpret_cast<F4*>( &C.out ) = F4{ most[l], 0.f, 0.f, 0.f };       // (mark and spare: 0)
            }
        }
    };
    hint = id[m - 1];
    if ( width == 32 ) spheres( by32 ); else if ( many ) spheres( byHash ); else spheres( byWidth );
    return true;
}

void Tessellation::makeRoom(size_t const cells)
{
    std::unique_ptr<Cell[]> more( new Cell[cells] );
    if ( nCells && cell ) std::memcpy( more.get(), cell.get(), std::min( nCells, room ) * sizeof( Cell ) );
    cell.swap( more );
    room = cells;
}

void Tessellation::arrange(double const *const points, size_t const n, std::vector<uint32_t> &in)
{
    sortPoints( points, n, true );
    in.resize( n );
    for (size_t i = 0; i < n; ++i) in[i] = order[i].point;
}

void Tessellation::build(double const *const points, size_t const n, double const *const box, bool const arranged)
{
    if ( n >= size_t( 1 ) << 27 ) throw std::runtime_error( "flat Delaunay: too many points in one block" );
    n_ = n;
    outer_ = int32_t( n );
    freeCells.clear(); left.clear();
    signs = Signs();
    nDouble = nWalk = 0;
    slotOf.assign( n + 4, -1 );
    stamp = 0;
    if ( rim.size() < 1024 ) { cavity.resize( 1024 ); rim.resize( 1024 ); }
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], points[3*i+d] ); hi[d] = std::max( hi[d], points[3*i+d] ); }
    if ( n == 0 ) for (int d = 0; d < 3; ++d) lo[d] = hi[d] = 0.;
    // the cells' own coordinates: the points' size about one, by a power of two
    double const extent = std::max( std::max( hi[0] - lo[0], hi[1] - lo[1] ), hi[2] - lo[2] );
    scale = extent > 1e-200 ? std::ldexp( 1., -std::ilogb( extent ) ) : 1.;
    // the outer tetrahedron: a regular one, far around the points' box
    if ( box ) for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], box[d] ); hi[d] = std::max( hi[d], box[3 + d] ); }
    double const R = 64. * std::max( std::max( hi[0] - lo[0], hi[1] - lo[1] ), std::max( hi[2] - lo[2], 1e-30 ) );
    for (int d = 0; d < 3; ++d) origin[d] = 0.5 * ( lo[d] + hi[d] );
    // the points, for the time being in the order they go in: neighbours in space are neighbours in memory
    x.resize( 3 * ( n + 4 ) );
    if ( arranged ) { if ( n ) std::memcpy( x.data(), points, 3 * n * sizeof( double ) ); }
    else
    {
        sortPoints( points, n, true );
        for (size_t i = 0; i < n; ++i) for (size_t d = 0; d < 3; ++d) x[3*i+d] = points[3 * size_t( order[i].point ) + d];
    }
    double const corners[4][3] = { { 1., 1., 1. }, { 1., -1., -1. }, { -1., 1., -1. }, { -1., -1., 1. } };
    for (int v = 0; v < 4; ++v)
        for (int d = 0; d < 3; ++d) x[3*( n + size_t( v ) )+size_t( d )] = origin[d] + R * corners[v][d];
    nCells = 0;
    if ( room < 7 * n + 64 ) makeRoom( 7 * n + 64 );
    Cell C = {};
    for (int v = 0; v < 4; ++v) { C.v[v] = int32_t( n ) + v; C.n[v] = v; }
    if ( exactOrientation( &x[3*n], &x[3*n+3], &x[3*n+6], &x[3*n+9], signs ) < 0 ) std::swap( C.v[0], C.v[1] );
    // cell 0 stands for the outside: no point lies in its sphere. The empty one is its own neighbour, and every point lies in its
    // sphere; the spare one is written to and never read. Cell 1's sphere, the outer tetrahedron's, holds every point
    float const all = std::numeric_limits<float>::infinity();
    cell[0] = Cell{ { -1, -1, -1, -1 }, { 4, 5, 6, 7 }, { 0.f, 0.f, 0.f }, -all, -all, 0, { 0, 0 } };
    cell[EMPTY] = cell[SPARE] = Cell{ { -1, -1, -1, -1 }, { EMPTY << 2, EMPTY << 2, EMPTY << 2, EMPTY << 2 }, { 0.f, 0.f, 0.f }, all, all, 0, { 0, 0 } };
    C.c[0] = C.c[1] = C.c[2] = 0.f; C.in = C.out = all; C.mark = 0;
    cell[1] = C;
    nCells = 4;
    hint = 1;
    for (size_t i = 0; i < n; ++i)
        if ( !insert( int32_t( i ) ) ) left.push_back( arranged ? uint32_t( i ) : order[i].point );
    if ( arranged ) return;
    // the caller's numbers again
    if ( n ) std::memcpy( x.data(), points, 3 * n * sizeof( double ) );
    for (size_t c = 1; c < nCells; ++c)
        for (int32_t &v : cell[c].v) if ( uint32_t( v ) < uint32_t( n ) ) v = int32_t( order[size_t( v )].point );
}

void Tessellation::add(double const *const points, size_t const m)
{
    if ( m == 0 ) return;
    size_t const first = slotOf.size();      // (the points so far, the outer tetrahedron's four among them)
    if ( first + m >= size_t( 1 ) << 27 ) throw std::runtime_error( "flat Delaunay: too many points in one block" );
    x.resize( 3 * ( first + m ) );
    std::memcpy( &x[3 * first], points, 3 * m * sizeof( double ) );
    slotOf.resize( first + m, -1 );
    n_ = first + m;
    sortPoints( points, m, false );
    made.clear();
    adding = true;
    for (Place const &i : order)
        if ( !insert( int32_t( first + i.point ) ) ) left.push_back( uint32_t( first + i.point ) );
    adding = false;
}
}
