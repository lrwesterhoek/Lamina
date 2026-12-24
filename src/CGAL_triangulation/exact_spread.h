/* The mass, the mass times the velocity and times the velocity's products (the second moments) that a straight tetrahedron
   of uniform density leaves in the cells of a grid, the velocity linear on it ('dispersion_a' of dtfe/ps_lattice_run.cc).

   No volume and no velocity gradient is formed, so a tetrahedron may be thin, or flat: exact_proj.h's moments of a piece's
   shape, times the gradient twice, lose all digits where it is a few 1e-6 of a cell thick. (Corners are rounded to 1e-16 of
   a cell, so of a tetrahedron that is h cells high along an axis some 1e-16 / h may go to the wrong side of a plane through
   it: the caller keeps h above 1e-7 or so.) A plane cuts off a tip or a wedge: one tetrahedron or three, their corners on
   the edges, where position and velocity are interpolated, and each with a share of the mass that is a product of ratios
   along those edges. A tetrahedron of mass m with the velocities v_c at its corners has the moments m, m sum(v) / 4 and
   m (sum(v v^T) + sum(v) sum(v)^T) / 20.

   Of the two sides of a plane only the simpler one is made. The whole goes to one layer of cells, and every plane that
   crosses it takes what it cuts off away from the layer on the one side and gives it to that on the other: the same moments
   twice, with opposite signs. Axis after axis, so a piece ends in at most 2 x 2 columns. What rounding leaves of all that in
   a cell is some 1e-16 of the tetrahedron's own moments, so one that spans many cells is halved first (kLongest), and the
   caller takes the velocities from one nearby (and puts it back in each cell: moved). */

#ifndef EXACT_SPREAD_HEADER
#define EXACT_SPREAD_HEADER

#include <algorithm>
#include <cmath>

namespace exactSpread {

// Four doubles (NEON: two registers); aligned as mesh_faces.h's Vec, and for its reasons
#if defined( __clang__ )
typedef double Four __attribute__(( vector_size( 32 ), may_alias ));
#else
typedef double Four __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
#endif

struct Corner { Four x, v; };             // position in cells (and 0), velocity (and 1)
// mass times (v, 1), times (v_x^2, v_y^2, v_z^2, -) and times (v_x v_y, v_y v_z, v_z v_x, -)
struct Sums { Four a, b, c; };

// the cells a tetrahedron goes to: those of a box [0, n) that holds its corners, and of them only the layers from .. to
struct Cells { int n[3], from[3], to[3]; };

inline Four turned(Four const &v)         // (y, z, x, -)
{
#if defined( __clang__ ) || __GNUC__ >= 12
    return __builtin_shufflevector( v, v, 1, 2, 0, 3 );
#else
    return Four{ v[1], v[2], v[0], v[3] };
#endif
}

inline void operator+=(Sums &s, Sums const &q) { s.a += q.a; s.b += q.b; s.c += q.c; }
inline void operator-=(Sums &s, Sums const &q) { s.a -= q.a; s.b -= q.b; s.c -= q.c; }

// adds the moments of the tetrahedron with these velocities at its corners and the mass m
inline void moments(Four const &p, Four const &q, Four const &r, Four const &s, double const m, Sums &Q)
{
    Four const all = p + q + r + s;
    Q.a += ( 0.25 * m ) * all;
    Q.b += ( 0.05 * m ) * ( all * all + p * p + q * q + r * r + s * s );
    Q.c += ( 0.05 * m ) * ( all * turned( all ) + p * turned( p ) + q * turned( q ) + r * turned( r ) + s * turned( s ) );
}

// the moments of velocities that are u (and 0) higher
inline void moved(Sums &s, Four const &u)
{
    Four const by = s.a[3] * u;
    s.b += u * ( 2. * s.a + by );
    s.c += u * turned( s.a ) + turned( u ) * ( s.a + by );
    s.a += by;
}

// where a piece goes along an axis: to layer 'to' and, with 'two', away from layer 'from'
struct Layers { int to, from; bool two; };

// the corners in order along an axis
inline void sorted(Corner const *const in[4], int const axis, Corner const *c[4])
{
    Corner const *a = in[0], *b = in[1], *d = in[2], *e = in[3];
    auto const order = [axis](Corner const *&p, Corner const *&q)
    {
        Corner const *const u = p, *const w = q;
        bool const swap = w->x[axis] < u->x[axis];
        p = swap ? w : u; q = swap ? u : w;
    };
    order( a, b ); order( d, e ); order( a, d ); order( b, e ); order( b, d );
    c[0] = a; c[1] = b; c[2] = d; c[3] = e;
}

// the layer of a coordinate in the box (a cut corner's may be rounded over its edge)
inline int layer(double const u, int const n) { return u > 0. ? ( u < n ? int( u ) : n - 1 ) : 0; }

// The last axis: each layer's moments, from what the planes below and above it cut off
template <class Out>
inline void spreadZ(Corner const *const in[4], double const m, Cells const &B, Layers const &X, Layers const &Y, Out &out)
{
    Corner const *c[4];
    sorted( in, 2, c );
    double const u0 = c[0]->x[2], u1 = c[1]->x[2], u2 = c[2]->x[2], u3 = c[3]->x[2];
    Four const v0 = c[0]->v, v1 = c[1]->v, v2 = c[2]->v, v3 = c[3]->v;
    int const first = layer( u0, B.n[2] ), last = layer( u3, B.n[2] );
    int const lo = std::max( first, B.from[2] ), hi = std::min( last, B.to[2] );
    if ( lo > hi ) return;
    typename Out::Column col[4];
    bool minus[4];
    int cols = 0;
    for (int a = 0; a <= int( X.two ); ++a)
        for (int b = 0; b <= int( Y.two ); ++b, ++cols)
        {
            col[cols] = out.column( a ? X.from : X.to, b ? Y.from : Y.to, lo, hi );
            minus[cols] = a != b;
        }
    // the simpler side of the plane z = k; true: the one below it
    auto const cut = [&](int const k, Sums &Q) -> bool
    {
        double const p = k;
        Q = Sums{};
        if ( u1 >= p )
        {   // the tip at the lowest corner
            double const r1 = ( p - u0 ) / ( u1 - u0 ), r2 = ( p - u0 ) / ( u2 - u0 ), r3 = ( p - u0 ) / ( u3 - u0 );
            moments( v0, v0 + r1 * ( v1 - v0 ), v0 + r2 * ( v2 - v0 ), v0 + r3 * ( v3 - v0 ), m * r1 * r2 * r3, Q );
            return true;
        }
        if ( u2 >= p )
        {   // the wedge below: the edge of the two lowest corners and the four points on the plane
            double const r02 = ( p - u0 ) / ( u2 - u0 ), r03 = ( p - u0 ) / ( u3 - u0 );
            double const r12 = ( p - u1 ) / ( u2 - u1 ), r13 = ( p - u1 ) / ( u3 - u1 );
            Four const v02 = v0 + r02 * ( v2 - v0 ), v03 = v0 + r03 * ( v3 - v0 );
            Four const v12 = v1 + r12 * ( v2 - v1 ), v13 = v1 + r13 * ( v3 - v1 );
            moments( v0, v1, v02, v03, m * r02 * r03, Q );
            moments( v03, v1, v02, v13, m * r02 * ( 1. - r03 ) * r13, Q );
            moments( v02, v1, v12, v13, m * ( 1. - r02 ) * r12 * r13, Q );
            return true;
        }
        // the tip at the highest corner
        double const r0 = ( u3 - p ) / ( u3 - u0 ), r1 = ( u3 - p ) / ( u3 - u1 ), r2 = ( u3 - p ) / ( u3 - u2 );
        moments( v3, v3 + r0 * ( v0 - v3 ), v3 + r1 * ( v1 - v3 ), v3 + r2 * ( v2 - v3 ), m * r0 * r1 * r2, Q );
        return false;
    };
    Sums under = {}, over;
    bool underBelow = lo == first || cut( lo, under );         // (nothing lies below the first layer, nothing above the last)
    for (int k = lo; k <= hi; ++k)
    {
        bool overBelow = false;
        if ( k < last ) overBelow = cut( k + 1, over ); else over = Sums{};
        Sums Q = {};
        if ( overBelow ) { Q += over; Q -= under; }
        else
        {
            if ( underBelow ) { moments( v0, v1, v2, v3, m, Q ); Q -= under; } else Q += under;
            Q -= over;
        }
        for (int i = 0; i < cols; ++i) out.add( col[i], k, minus[i], Q );
        under = over; underBelow = overBelow;
    }
}

inline Corner between(Corner const &a, Corner const &b, double const t)
{
    return Corner{ a.x + t * ( b.x - a.x ), a.v + t * ( b.v - a.v ) };
}

// along AXIS (0 or 1) and those after it, X the layers along the axis before
template <int AXIS, class Out>
inline void spreadAlong(Corner const *const in[4], double const m, Cells const &B, Layers const &X, Out &out)
{
    Corner const *c[4];
    sorted( in, AXIS, c );
    double const u0 = c[0]->x[AXIS], u1 = c[1]->x[AXIS], u2 = c[2]->x[AXIS], u3 = c[3]->x[AXIS];
    int const from = B.from[AXIS], to = B.to[AXIS];
    auto const next = [&](Corner const *const p[4], double const part, Layers const &where)
    {
        if constexpr ( AXIS == 0 ) spreadAlong<1>( p, part, B, where, out );
        else spreadZ( p, part, B, X, where, out );
    };
    int const first = layer( u0, B.n[AXIS] ), last = layer( u3, B.n[AXIS] );
    int const whole = std::max( first, std::min( last, layer( u2, B.n[AXIS] ) ) );      // the layer that gets all of it
    if ( whole >= from && whole <= to ) next( c, m, Layers{ whole, 0, false } );
    for (int k = std::max( first + 1, from ); k <= std::min( last, to + 1 ); ++k)
    {
        double const p = k;
        if ( u1 >= p )
        {   // the tip at the lowest corner
            double const r1 = ( p - u0 ) / ( u1 - u0 ), r2 = ( p - u0 ) / ( u2 - u0 ), r3 = ( p - u0 ) / ( u3 - u0 );
            Corner const P1 = between( *c[0], *c[1], r1 ), P2 = between( *c[0], *c[2], r2 ), P3 = between( *c[0], *c[3], r3 );
            Corner const *const T[4] = { c[0], &P1, &P2, &P3 };
            next( T, m * r1 * r2 * r3, Layers{ k - 1, k, true } );
        }
        else if ( u2 >= p )
        {   // the wedge below: the edge of the two lowest corners and the four points on the plane
            double const r02 = ( p - u0 ) / ( u2 - u0 ), r03 = ( p - u0 ) / ( u3 - u0 );
            double const r12 = ( p - u1 ) / ( u2 - u1 ), r13 = ( p - u1 ) / ( u3 - u1 );
            Corner const P02 = between( *c[0], *c[2], r02 ), P03 = between( *c[0], *c[3], r03 ),
                         P12 = between( *c[1], *c[2], r12 ), P13 = between( *c[1], *c[3], r13 );
            Corner const *const T[3][4] = { { c[0], c[1], &P02, &P03 }, { &P03, c[1], &P02, &P13 }, { &P02, c[1], &P12, &P13 } };
            double const part[3] = { m * r02 * r03, m * r02 * ( 1. - r03 ) * r13, m * ( 1. - r02 ) * r12 * r13 };
            for (int t = 0; t < 3; ++t) if ( part[t] != 0. ) next( T[t], part[t], Layers{ k - 1, k, true } );
        }
        else if ( u3 > p )
        {   // the tip at the highest corner
            double const r0 = ( u3 - p ) / ( u3 - u0 ), r1 = ( u3 - p ) / ( u3 - u1 ), r2 = ( u3 - p ) / ( u3 - u2 );
            Corner const P0 = between( *c[3], *c[0], r0 ), P1 = between( *c[3], *c[1], r1 ), P2 = between( *c[3], *c[2], r2 );
            Corner const *const T[4] = { c[3], &P0, &P1, &P2 };
            next( T, m * r0 * r1 * r2, Layers{ k, k - 1, true } );
        }
    }
}

// the two halves p and q of a tetrahedron, cut at 'mid' of the edge that is longest along an axis; its length there, in cells
inline double halves(Corner const *const c[4], Corner &mid, Corner const *p[4], Corner const *q[4])
{
    int a = 0, b = 0;
    double most = -1.;
    for (int d = 0; d < 3; ++d)
    {
        int l = 0, h = 0;
        for (int v = 1; v < 4; ++v) { if ( c[v]->x[d] < c[l]->x[d] ) l = v; if ( c[v]->x[d] > c[h]->x[d] ) h = v; }
        if ( c[h]->x[d] - c[l]->x[d] > most ) { most = c[h]->x[d] - c[l]->x[d]; a = l; b = h; }
    }
    mid = between( *c[a], *c[b], 0.5 );
    for (int v = 0; v < 4; ++v) { p[v] = v == a ? &mid : c[v]; q[v] = v == b ? &mid : c[v]; }
    return most;
}

// The moments of the tetrahedron with the corners c and the mass m into the cells of B. 'out' has column(i, j, first, last), a
// column's cells (the layers first .. last will come; i and j may lie outside from .. to by one), and add(column, k, minus, sums)
double const kLongest = 32.;              // cells along an axis, above which it is halved
template <class Out>
void spread(Corner const *const c[4], double const m, Cells const &B, Out &out)
{
    if ( std::max( B.n[0], std::max( B.n[1], B.n[2] ) ) > int( kLongest ) )
    {
        Corner mid;
        Corner const *p[4], *q[4];
        if ( halves( c, mid, p, q ) > kLongest ) { spread( p, 0.5 * m, B, out ); spread( q, 0.5 * m, B, out ); return; }
    }
    spreadAlong<0>( c, m, B, Layers{ 0, 0, false }, out );
}

} // namespace exactSpread

#endif
