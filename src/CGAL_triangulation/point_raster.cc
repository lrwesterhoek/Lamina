// See point_raster.h. Compiled on its own, without CGAL; every height of a face comes from one piece of code (add), whatever the compiler
// makes of it.

#include "point_raster.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include "lattice_faces.h"
#include "mesh_deposit.h"

namespace pointRaster
{
namespace
{
#define RASTER_INLINE inline __attribute__(( always_inline ))
#if defined( __clang__ )
typedef double Vec __attribute__(( vector_size( 32 ), may_alias ));
#define PICK( v, a, b, c, d ) __builtin_shufflevector( v, v, a, b, c, d )
#define PICK2( v, w, a, b, c, d ) __builtin_shufflevector( v, w, a, b, c, d )
#else
typedef double Vec __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
#define PICK( v, a, b, c, d ) __builtin_shuffle( v, Index{ a, b, c, d } )
#define PICK2( v, w, a, b, c, d ) __builtin_shuffle( v, w, Index{ a, b, c, d } )
#endif
typedef long long Index __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));

RASTER_INLINE Vec all(double const a) { return Vec{ a, a, a, a }; }
RASTER_INLINE Vec least(Vec const a, Vec const b) { return a < b ? a : b; }
RASTER_INLINE Vec most(Vec const a, Vec const b) { return a > b ? a : b; }
RASTER_INLINE Vec size(Vec const a) { return a < Vec{} ? -a : a; }
// the least whole number that is not below (a up to 2^51)
RASTER_INLINE Vec upwards(Vec const a)
{
    Vec const big = all( 6755399441055744. ), whole = ( a + big ) - big;
    return whole < a ? whole + all( 1. ) : whole;
}
// an index into 0 .. n - 1: from a few turns away, or from one after it
RASTER_INLINE long around(long i, long const n) { while ( i < 0 ) i += n; while ( i >= n ) i -= n; return i; }
RASTER_INLINE long turned(long i, long const n) { while ( i >= n ) i -= n; return i; }
RASTER_INLINE double sum(Vec const a) { return ( a[0] + a[1] ) + ( a[2] + a[3] ); }
RASTER_INLINE void bounds(Vec const a, double (&b)[2])
{
    b[0] = std::min( std::min( a[0], a[1] ), std::min( a[2], a[3] ) );
    b[1] = std::max( std::max( a[0], a[1] ), std::max( a[2], a[3] ) );
}
RASTER_INLINE double within(double const a, double const (&b)[2]) { return a < b[0] ? b[0] : a > b[1] ? b[1] : a; }

struct Guard
{
    std::atomic<unsigned char> *f = nullptr;
    size_t at = size_t( -1 );
    RASTER_INLINE void take(Locks &l, size_t const key)
    {
        size_t const k = ( uint64_t( key ) * 0x9E3779B97F4A7C15ull ) >> 50;
        if ( k == at ) return;
        drop();
        at = k;
        f = &l.flag[k];
        for (int spins = 0; f->exchange( 1, std::memory_order_acquire ) != 0; )
            while ( f->load( std::memory_order_relaxed ) != 0 )
                if ( ++spins > 200 ) std::this_thread::yield();
    }
    RASTER_INLINE void drop() { if ( f ) f->store( 0, std::memory_order_release ); f = nullptr; at = size_t( -1 ); }
    ~Guard() { drop(); }
};
} // namespace

// Four corners in their canonical order: x, y, z (in cells, the centres at whole numbers) and the density; their velocities
struct Raster::Four
{
    Vec c[4];
    float const *vf[4];
    double const *vd[4];
};

template <bool VEL, bool GRA>
inline void Raster::add(Four const &t, uint32_t const bits)
{
    Vec const lo = least( least( t.c[0], t.c[1] ), least( t.c[2], t.c[3] ) ), hi = most( most( t.c[0], t.c[1] ), most( t.c[2], t.c[3] ) );
    long a[3], b[3];
    for (int d = 0; d < 3; ++d)
    {
        a[d] = long( std::ceil( lo[d] - P.slack ) );
        b[d] = long( std::floor( hi[d] + P.slack ) );
        if ( a[d] > b[d] ) return;
    }
    ++rep.tets;

    // the coordinates of the four corners, then face i (opposite corner i) from its corners p < q < r in lane i
    Vec const l0 = PICK2( t.c[0], t.c[1], 0, 4, 1, 5 ), l1 = PICK2( t.c[2], t.c[3], 0, 4, 1, 5 );
    Vec const h0 = PICK2( t.c[0], t.c[1], 2, 6, 3, 7 ), h1 = PICK2( t.c[2], t.c[3], 2, 6, 3, 7 );
    Vec const X = PICK2( l0, l1, 0, 1, 4, 5 ), Y = PICK2( l0, l1, 2, 3, 6, 7 ), Z = PICK2( h0, h1, 0, 1, 4, 5 ), R = PICK2( h0, h1, 2, 3, 6, 7 );
    Vec const px = PICK( X, 1, 0, 0, 0 ), py = PICK( Y, 1, 0, 0, 0 ), pz = PICK( Z, 1, 0, 0, 0 );
    Vec const qx = PICK( X, 2, 2, 1, 1 ) - px, qy = PICK( Y, 2, 2, 1, 1 ) - py, qz = PICK( Z, 2, 2, 1, 1 ) - pz;
    Vec const rx = PICK( X, 3, 3, 3, 2 ) - px, ry = PICK( Y, 3, 3, 3, 2 ) - py, rz = PICK( Z, 3, 3, 3, 2 ) - pz;
    Vec const nx = qy * rz - qz * ry, ny = qz * rx - qx * rz, nz = qx * ry - qy * rx;
    Vec const s = nx * ( X - px ) + ny * ( Y - py ) + nz * ( Z - pz );      // (six times the volume, by the side the tetrahedron lies on)
    Vec const wide3 = hi - lo;
    double const longest = std::max( wide3[0], std::max( wide3[1], wide3[2] ) ), cubed = longest * longest * longest;
    if ( !( std::fabs( s[0] ) > 1e-14 * cubed ) ) return;                    // (four corners in a plane: no inside, and the signs would be rounding)
    // a face along z: its height goes from - to + infinity where it crosses the column
    Vec const steep = size( nz ) <= all( 1e-11 ) * ( size( nx ) + size( ny ) ) ? all( 1e-30 ) : nz, down = all( -1. ) / steep;
    Vec const bx = nx * down, by = ny * down;
    Index const lower = ( s > Vec{} ) == ( steep > Vec{} );                  // (the tetrahedron lies above this one)
    Vec const far = all( 1e18 );
    bool const flat = !( std::fabs( s[0] ) > 1e-9 * cubed );
    // (a flat one has no slack: what it says there of the fields is no better than their mean)
    Vec const wider = all( flat ? 0. : P.slack ) * ( all( 1. ) + size( bx ) + size( by ) ), hz = pz + ( lower ? -wider : wider );

    // the fields, linear: at corner 0, and their slopes
    // (of a flat one, which only rounding lets have a centre, the mean of its corners and no slopes)
    Vec const is = flat ? Vec{} : all( 1. ) / s;
    Vec const wx = nx * is, wy = ny * is, wz = nz * is;                       // d(barycentric coordinate i)/dx, dy, dz
    double const x0 = X[0] - OFF[0], y0 = Y[0] - OFF[1], z0 = Z[0] - OFF[2];   // (OFF decides on which side of a face a centre is, not what is there)
    double const r0 = flat ? 0.25 * sum( R ) : R[0], gx = sum( R * wx ), gy = sum( R * wy ), gz = sum( R * wz );
    double v0[3], vx[3], vy[3], vz[3], grad[9], rBounds[2] = {}, vBounds[3][2] = {};      // (the least and the largest at the corners)
    if ( P.at ) bounds( R, rBounds );
    if ( VEL || GRA )
        for (int j = 0; j < 3; ++j)
        {
            Vec const V = t.vf[0] ? Vec{ double( t.vf[0][j] ), double( t.vf[1][j] ), double( t.vf[2][j] ), double( t.vf[3][j] ) }
                                  : Vec{ t.vd[0][j], t.vd[1][j], t.vd[2][j], t.vd[3][j] };
            if ( P.at ) bounds( V, vBounds[j] );
            v0[j] = flat ? 0.25 * sum( V ) : V[0]; vx[j] = sum( V * wx ); vy[j] = sum( V * wy ); vz[j] = sum( V * wz );
            if ( GRA )
            {
                grad[3*j] = double( float( vx[j] * P.perCell[0] ) );
                grad[3*j+1] = double( float( vy[j] * P.perCell[1] ) );
                grad[3*j+2] = double( float( vz[j] * P.perCell[2] ) );
            }
        }

    // Where the arrays have the indices from a[d] on along each axis: at o[d], and round again after 'turn'. Of a ring only lo .. hi - 1
    long o[3], turn[3];
    for (int d = 0; d < 3; ++d)
    {
        turn[d] = d == P.ring ? P.held : P.n[d];
        o[d] = around( a[d] + shift[d] - ( d == P.ring ? 0 : P.first[d] ), turn[d] );
        if ( d == P.ring ) { a[d] = std::max( a[d], P.lo - shift[d] ); b[d] = std::min( b[d], P.hi - 1 - shift[d] ); }
    }
    if ( P.ring >= 0 )
    {
        if ( a[P.ring] > b[P.ring] ) return;
        o[P.ring] = around( a[P.ring] + shift[P.ring], turn[P.ring] );
    }
    long const wide = P.ring == 1 ? P.held : P.cells[1], deep = P.ring == 2 ? P.held : P.cells[2];

    // the lower faces' heights count for a column's bottom, the upper ones' for its top
    Vec const bottom = lower ? Vec{} : -far, top = lower ? far : Vec{};
    Vec const B0 = PICK( bottom, 0, 0, 0, 0 ), B1 = PICK( bottom, 1, 1, 1, 1 ), B2 = PICK( bottom, 2, 2, 2, 2 ), B3 = PICK( bottom, 3, 3, 3, 3 );
    Vec const T0 = PICK( top, 0, 0, 0, 0 ), T1 = PICK( top, 1, 1, 1, 1 ), T2 = PICK( top, 2, 2, 2, 2 ), T3 = PICK( top, 3, 3, 3, 3 );
    Vec const b0 = PICK( by, 0, 0, 0, 0 ), b1 = PICK( by, 1, 1, 1, 1 ), b2 = PICK( by, 2, 2, 2, 2 ), b3 = PICK( by, 3, 3, 3, 3 );
    Vec const y0s = PICK( py, 0, 0, 0, 0 ), y1s = PICK( py, 1, 1, 1, 1 ), y2s = PICK( py, 2, 2, 2, 2 ), y3s = PICK( py, 3, 3, 3, 3 );
    Vec const first = all( double( a[2] ) ), end = all( double( b[2] + 1 ) ), last = all( double( b[1] ) );

    Guard lock;
    for (long i = a[0], pi = o[0]; i <= b[0]; ++i, ++pi)
    {
        if ( pi == turn[0] ) pi = 0;
        if ( P.ring != 0 && pi >= P.cells[0] ) continue;
        long const px0 = P.slot ? long( P.slot[pi].load( std::memory_order_relaxed ) ) : pi;
        if ( px0 < 0 ) continue;
        Vec const at = hz + bx * ( all( double( i ) ) - px );
        Vec const a0 = PICK( at, 0, 0, 0, 0 ), a1 = PICK( at, 1, 1, 1, 1 ), a2 = PICK( at, 2, 2, 2, 2 ), a3 = PICK( at, 3, 3, 3, 3 );
        double const ri = r0 + gx * ( double( i ) - x0 );
        double wi[3];
        if ( VEL ) for (int d = 0; d < 3; ++d) wi[d] = v0[d] + vx[d] * ( double( i ) - x0 );
        long pj4 = o[1];
        for (long j4 = a[1]; j4 <= b[1]; j4 += 4, pj4 += 4)
        {   // four columns at a time: the highest of the lower faces, the lowest of the upper ones, and the first centre at or above each
            Vec const J = all( double( j4 ) ) + Vec{ 0., 1., 2., 3. };
            Vec const h0 = a0 + b0 * ( J - y0s ), h1 = a1 + b1 * ( J - y1s ), h2 = a2 + b2 * ( J - y2s ), h3 = a3 + b3 * ( J - y3s );
            Vec const low = most( most( B0 != Vec{} ? B0 : h0, B1 != Vec{} ? B1 : h1 ), most( B2 != Vec{} ? B2 : h2, B3 != Vec{} ? B3 : h3 ) );
            Vec const high = least( least( T0 != Vec{} ? T0 : h0, T1 != Vec{} ? T1 : h1 ), least( T2 != Vec{} ? T2 : h2, T3 != Vec{} ? T3 : h3 ) );
            Vec const from = upwards( least( most( low, first ), end ) ), to = upwards( least( most( high, first ), end ) );
            Index const some = ( from < to ) & ( J <= last );
            if ( ( some[0] | some[1] | some[2] | some[3] ) == 0 ) continue;
            for (int c4 = 0; c4 < 4; ++c4)
            {
                if ( some[c4] == 0 ) continue;
                long const j = j4 + c4, pj = turned( pj4 + c4, turn[1] );
                if ( pj >= wide ) continue;
                long k0 = long( from[c4] );
                long const k1 = long( to[c4] );
                lock.take( L, ( size_t( pi >> 2 ) << 24 ) + size_t( pj >> 3 ) );
                ++rep.rows;
                size_t const row = size_t( px0 ) * P.stride[0] + size_t( pj ) * P.stride[1];
                double const rj = ri + gy * ( double( j ) - y0 );
                double w[3];
                if ( VEL ) for (int d = 0; d < 3; ++d) w[d] = wi[d] + vy[d] * ( double( j ) - y0 );
                long pk = turned( o[2] + ( k0 - a[2] ), turn[2] );
                while ( k0 < k1 )
                {   // the centres k0 .. k0 + len - 1 lie one after another in the arrays
                    if ( pk >= deep ) { k0 += turn[2] - pk; pk = 0; continue; }
                    long const len = std::min( k1 - k0, deep - pk );
                    size_t const c = row + size_t( pk ) * P.stride[2];
                    double const dz = double( k0 ) - z0;
                    rep.centres += size_t( len );
                    if ( P.at )
                    {
                        // (never beyond the corners' values: a centre that OFF or the slack takes into a sliver lies past its face, and far in units
                        // of its height)
                        double *own = reinterpret_cast<double*>( P.at[pi] ) + P.from;
                        size_t const centres = size_t( P.n[1] ) * size_t( P.n[2] ), n = size_t( P.lanes );
                        if ( P.counts )
                        {
                            for (size_t k = 0; k < size_t( len ); ++k)
                            {
                                own[2*(c+k)] += double( float( within( rj + gz * ( dz + double( k ) ), rBounds ) ) );
                                own[2*(c+k)+1] += 1.;
                            }
                            own += 2 * centres;
                        }
                        if ( VEL )
                            for (size_t k = 0; k < size_t( len ); ++k)
                                for (size_t d = 0; d < n; ++d) own[n*(c+k)+d] += double( float( within( w[d] + vz[d] * ( dz + double( k ) ), vBounds[d] ) ) );
                        if ( GRA )
                            for (size_t k = 0; k < size_t( len ); ++k)
                                for (size_t d = 0; d < 3 * n; ++d) own[n*centres+3*n*(c+k)+d] += grad[d];
                        k0 += len; pk = turned( pk + len, turn[2] );
                        continue;
                    }
                    if ( P.sum )
                    {
                        double *const sums = P.sum + 2 * c;
                        for (long k = 0; k < len; ++k)
                        {
                            double const r = rj + gz * ( dz + double( k ) );
                            sums[2*k] += double( float( r > 0. ? r : 0. ) );
                            sums[2*k+1] += 1.;
                        }
                    }
                    if ( VEL )
                    {
                        double *const v = P.velocity + 3 * c;
                        for (long k = 0; k < len; ++k)
                            for (int d = 0; d < 3; ++d) v[3*k+d] += double( float( w[d] + vz[d] * ( dz + double( k ) ) ) );
                    }
                    if ( GRA )
                    {
                        double *const g = P.gradient + 9 * c;
                        for (long k = 0; k < len; ++k)
                            for (int d = 0; d < 9; ++d) g[9*k+d] += grad[d];
                    }
                    if ( P.bits ) for (long k = 0; k < len; ++k) P.bits[c+size_t( k )] |= bits;
                    k0 += len; pk = turned( pk + len, turn[2] );
                }
            }
        }
    }
}

void Raster::mesh(meshDeposit::Mesh const &m, size_t const at, size_t const n, double const (&scale)[3], long const move)
{
    shift[0] = shift[1] = shift[2] = 0;
    if ( P.ring >= 0 ) shift[P.ring] = move;
    Vec const mul = { scale[0], scale[1], scale[2], 0. }, plus = { OFF[0] - 0.5 - P.moved[0], OFF[1] - 0.5 - P.moved[1], OFF[2] - 0.5 - P.moved[2], 0. };
    bool const vel = P.at ? P.lanes > 0 : P.velocity != nullptr, gra = P.at ? P.slopes : P.gradient != nullptr;
    float const *const field = ( P.scalars ? m.more : m.v ).data();
    Four t;
    for (size_t i = at; i < at + n; ++i)
    {
        uint32_t v[4] = { m.tet[4*i], m.tet[4*i+1], m.tet[4*i+2], m.tet[4*i+3] };
        if ( i + 8 < at + n ) __builtin_prefetch( &m.x[3*size_t( m.tet[4*(i+8)] )] );
        // (the canonical order: by the vertices' numbers)
        if ( v[0] > v[1] ) std::swap( v[0], v[1] );
        if ( v[2] > v[3] ) std::swap( v[2], v[3] );
        if ( v[0] > v[2] ) std::swap( v[0], v[2] );
        if ( v[1] > v[3] ) std::swap( v[1], v[3] );
        if ( v[1] > v[2] ) std::swap( v[1], v[2] );
        for (int k = 0; k < 4; ++k)
        {
            double const *const x = &m.x[3*size_t( v[k] )];
            t.c[k] = Vec{ x[0], x[1], x[2], 0. } * mul + plus + Vec{ 0., 0., 0., m.rho[v[k]] };
            t.vf[k] = vel || gra ? field + 3*size_t( v[k] ) : nullptr;
            t.vd[k] = nullptr;
        }
        uint32_t const bits = m.bits.empty() ? 0 : m.bits[i] & 3u;            // (the two orientations; no strata at a point)
        if ( gra ) add<true, true>( t, bits );
        else if ( vel ) add<true, false>( t, bits );
        else add<false, false>( t, bits );
    }
}

void Raster::cubes(double const *const x, double const *const v, double const *const rho, int const (&np)[3], int const (&from)[3], int const (&to)[3],
                   long const (&corner)[3], uint8_t const *const bits)
{
    for (int d = 0; d < 3; ++d) shift[d] = corner[d];
    Vec const plus = { OFF[0] - 0.5, OFF[1] - 0.5, OFF[2] - 0.5, 0. };
    bool const vel = P.velocity != nullptr, gra = P.gradient != nullptr;
    size_t const sx = size_t( np[1] ) * size_t( np[2] ), sy = size_t( np[2] );
    size_t cube = 0;
    Four t;
    for (int k = 0; k < 4; ++k) t.vf[k] = nullptr;
    for (int i = from[0]; i < to[0]; ++i)
        for (int j = from[1]; j < to[1]; ++j)
            for (int k = from[2]; k < to[2]; ++k, ++cube)
            {
                size_t p[8];
                Vec c[8];
                for (int b = 0; b < 8; ++b)
                {
                    p[b] = size_t( i + ( b & 1 ) ) * sx + size_t( j + ( b >> 1 & 1 ) ) * sy + size_t( k + ( b >> 2 ) );
                    double const *const q = x + 3 * p[b];
                    c[b] = Vec{ q[0], q[1], q[2], rho[p[b]] } + plus;
                }
                for (int s = 0; s < 6; ++s)
                {
                    for (int q = 0; q < 4; ++q)
                    {
                        int const b = latticeFaces::KUHN[s][q];
                        t.c[q] = c[b];
                        t.vd[q] = v ? v + 3 * p[b] : nullptr;
                    }
                    uint32_t const o = bits ? bits[6*cube+size_t( s )] : 0;
                    if ( gra ) add<true, true>( t, o );
                    else if ( vel ) add<true, false>( t, o );
                    else add<false, false>( t, o );
                }
            }
}

} // namespace pointRaster
