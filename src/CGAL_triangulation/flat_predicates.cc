/* The exact predicates of flat_delaunay.h: whole numbers of a fixed width where the points allow them, else CGAL's; and the symbolic
   perturbation of CGAL's Delaunay_triangulation_3 (Devillers and Teillaud), so that points on one sphere are tessellated as CGAL
   does. An object of its own, with the flags CGAL's interval arithmetic needs. */

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "flat_delaunay.h"

namespace flatDelaunay
{
typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef K::Point_3 P;
static inline P point(double const *a) { return P( a[0], a[1], a[2] ); }

int exactOrientation(double const *a, double const *b, double const *c, double const *d, Signs &asked)
{
    ++asked.cgal;
    return int( K().orientation_3_object()( point( a ), point( b ), point( c ), point( d ) ) );
}

/* A lattice asks for some twenty exact signs a point, all of them ties or within the rounding of the points' places. The differences
   of such places are whole numbers of a small unit, and the determinant is a whole number of some 300 bits: the same answer as
   CGAL's numbers of any length, without their memory. It is written in words of 61 bits, the lower ones never negative, so that
   every product is one of two 64-bit numbers with their signs. */
__extension__ typedef __int128 Two;
int const WORD = 61;
static inline int64_t low(Two const x) { return int64_t( x & ( ( Two( 1 ) << WORD ) - 1 ) ); }
static inline int64_t high(Two const x) { return int64_t( x >> WORD ); }
struct Three
{
    int64_t a, b, c;                                     // a + 2^61 b + 2^122 c
    int sign() const { return c < 0 ? -1 : ( a | b | c ) != 0; }
};
// x p - y q + z r, of factors below 2^60 and 2^122
static inline Three three(int64_t const x, Two const p, int64_t const y, Two const q, int64_t const z, Two const r)
{
    Two const first = Two( x ) * low( p ) - Two( y ) * low( q ) + Two( z ) * low( r );
    Two const second = Two( x ) * high( p ) - Two( y ) * high( q ) + Two( z ) * high( r ) + ( first >> WORD );
    return Three{ low( first ), low( second ), high( second ) };
}

// The in-sphere determinant of the points at[0 .. 3] and at[4], and the orientations of the first four with one of them replaced by
// the fifth. false: a difference is not exact, or takes more than 60 bits beside the largest one
static bool byWords(double const *const (&at)[5], int &side, int (&replaced)[4])
{
    double t[4][3], most = 0.;
    for (int a = 0; a < 4; ++a)
        for (int d = 0; d < 3; ++d)
        {
            double const x = at[a][d], y = at[4][d], s = x - y, back = x - s;
            if ( ( x - ( s + back ) ) + ( back - y ) != 0. ) return false;      // (what rounding left out of the difference)
            t[a][d] = s;
            most = std::max( most, std::fabs( s ) );
        }
    if ( !( most > 1e-200 && most < 1e200 ) ) return false;
    uint64_t bits;                                       // (a power of two that takes 'most' to between 2^59 and 2^60)
    std::memcpy( &bits, &most, 8 );
    bits = ( uint64_t( 2 * 1023 + 59 ) << 52 ) - ( bits & uint64_t( 0x7ff ) << 52 );
    double unit;
    std::memcpy( &unit, &bits, 8 );
    int64_t n[4][3];
    for (int a = 0; a < 4; ++a)
        for (int d = 0; d < 3; ++d)
        {
            double const s = t[a][d] * unit;
            n[a][d] = int64_t( s );
            if ( double( n[a][d] ) != s ) return false;
        }
    // (below 2^60 each, 2^122 the minors of two rows and the sums of squares, 2^184 the minors of three, 2^308 the whole)
    auto const minor = [&](int const a, int const b) { return Two( n[a][0] ) * n[b][1] - Two( n[a][1] ) * n[b][0]; };
    Two const m01 = minor( 0, 1 ), m02 = minor( 0, 2 ), m03 = minor( 0, 3 ), m12 = minor( 1, 2 ), m13 = minor( 1, 3 ), m23 = minor( 2, 3 );
    int64_t const z0 = n[0][2], z1 = n[1][2], z2 = n[2][2], z3 = n[3][2];
    Three const rest[4] = { three( z1, m23, z2, m13, z3, m12 ), three( z0, m23, z2, m03, z3, m02 ), three( z0, m13, z1, m03, z3, m01 ), three( z0, m12, z1, m02, z2, m01 ) };
    Two sum[5] = { 0, 0, 0, 0, 0 };                      // the words of the whole, their carries still in them
    for (int a = 0; a < 4; ++a)
    {
        Three const r = rest[a];
        replaced[a] = a & 1 ? -r.sign() : r.sign();
        Two const squares = Two( n[a][0] ) * n[a][0] + Two( n[a][1] ) * n[a][1] + Two( n[a][2] ) * n[a][2];
        int64_t const l = a & 1 ? -low( squares ) : low( squares ), h = a & 1 ? -high( squares ) : high( squares );
        sum[0] += Two( r.a ) * l;
        sum[1] += Two( r.b ) * l + Two( r.a ) * h;
        sum[2] += Two( r.c ) * l + Two( r.b ) * h;
        sum[3] += Two( r.c ) * h;
    }
    int64_t any = 0;
    for (int k = 0; k < 4; ++k) { any |= low( sum[k] ); sum[k+1] += sum[k] >> WORD; }
    side = sum[4] < 0 ? -1 : ( any != 0 || sum[4] != 0 );
    return true;
}

int exactInSphere(double const *a, double const *b, double const *c, double const *d, double const *e, Signs &asked)
{
    double const *const at[5] = { a, b, c, d, e };
    int side, replaced[4];
    bool const known = byWords( at, side, replaced );
    ++( known ? asked.own : asked.cgal );
    if ( !known ) side = int( K().side_of_oriented_sphere_3_object()( point( a ), point( b ), point( c ), point( d ), point( e ) ) );
    if ( side != 0 ) return side;
    for (int i = 0; i < 4; ++i) if ( std::equal( e, e + 3, at[i] ) ) return 0;
    // the perturbation: the last one of the five (by x, y, z) decides, and where it has no say the one before it
    int last = -1;
    for (int turn = 0; turn < 2; ++turn)
    {
        int next = -1;
        for (int i = 0; i < 5; ++i)
            if ( i != last && ( next < 0 || std::lexicographical_compare( at[next], at[next] + 3, at[i], at[i] + 3 ) ) ) next = i;
        last = next;
        if ( last == 4 ) return -1;
        double const *p[4] = { a, b, c, d };
        p[last] = e;
        int const o = known ? replaced[last] : exactOrientation( p[0], p[1], p[2], p[3], asked );
        if ( o != 0 ) return o;
    }
    return -1;
}
}
