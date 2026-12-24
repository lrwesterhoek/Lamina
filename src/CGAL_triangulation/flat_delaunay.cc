/* The incremental Delaunay tessellation of flat_delaunay.h. */

#include "flat_delaunay.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace flatDelaunay
{
namespace
{
double const EPS = 1.1102230246251565e-16;
int const FACE[4][3] = { { 1, 2, 3 }, { 0, 3, 2 }, { 0, 1, 3 }, { 0, 2, 1 } };   // opposite v[i]

// the sign of the orientation of a b c d: the determinant when it exceeds its error (the constant of CGAL's static filter)
inline int orientation(double const *a, double const *b, double const *c, double const *d)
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
    return exactOrientation( a, b, c, d );
}

// The place of a cell of the cube (2^bits)^3 along a Hilbert curve (Skilling's transform)
inline uint64_t hilbert(uint32_t x, uint32_t y, uint32_t z, int const bits)
{
    uint32_t X[3] = { x, y, z };
    for (uint32_t Q = 1u << ( bits - 1 ); Q > 1; Q >>= 1)
    {
        uint32_t const P = Q - 1;
        for (int i = 0; i < 3; ++i)
        {
            uint32_t const on = ( X[i] & Q ) ? 0xffffffffu : 0u, t = ( X[0] ^ X[i] ) & P & ~on;
            X[0] ^= ( P & on ) | t;
            X[i] ^= t;
        }
    }
    X[1] ^= X[0];
    X[2] ^= X[1];
    uint32_t t = 0;
    for (uint32_t Q = 1u << ( bits - 1 ); Q > 1; Q >>= 1) if ( X[2] & Q ) t ^= Q - 1;
    for (int i = 0; i < 3; ++i) X[i] ^= t;
    uint64_t key = 0;
    for (int b = bits - 1; b >= 0; --b)
        key = key << 3 | uint64_t( ( X[0] >> b & 1u ) << 2 | ( X[1] >> b & 1u ) << 1 | ( X[2] >> b & 1u ) );
    return key;
}
} // namespace

// The rounds (each point in the last one with a chance of 7 in 8, else in the one before, and so on: a random order keeps the
// cavities small whatever the points are) and the curve inside each; or the curve alone. The points first .. first + n - 1
void Tessellation::sortPoints(size_t const first, size_t const n, bool const rounds)
{
    double const *const x = this->x.data() + 3 * first;
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], x[3*i+d] ); hi[d] = std::max( hi[d], x[3*i+d] ); }
    double const side = std::max( std::max( hi[0] - lo[0], hi[1] - lo[1] ), std::max( hi[2] - lo[2], 1e-300 ) );
    int const BITS = 19;                      // 57 bits of curve, 5 of round
    double const f = double( ( 1u << BITS ) - 1 ) / side;
    int top = 0;
    while ( rounds && ( size_t( 64 ) << ( 3 * top ) ) < n ) ++top;
    std::vector<uint64_t> key( n ), key2( n );
    std::vector<uint32_t> order2( n );
    order.resize( n );
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < n; ++i)
    {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int round = top;
        uint64_t r = rng >> 8;
        while ( round > 0 && ( r & 7u ) == 0 ) { --round; r >>= 3; }
        key[i] = uint64_t( round ) << 57 | hilbert( uint32_t( ( x[3*i] - lo[0] ) * f ), uint32_t( ( x[3*i+1] - lo[1] ) * f ),
                                                    uint32_t( ( x[3*i+2] - lo[2] ) * f ), BITS );
        order[i] = uint32_t( first + i );
    }
    // least significant digit first, 11 bits at a time; the digits all points share are skipped
    uint64_t any = 0, all = ~uint64_t( 0 );
    for (uint64_t const k : key) { any |= k; all &= k; }
    std::vector<size_t> count( 2049 );
    for (int shift = 0; shift < 62; shift += 11)
    {
        if ( ( ( any ^ all ) >> shift & 2047u ) == 0 ) continue;
        std::fill( count.begin(), count.end(), 0 );
        for (size_t i = 0; i < n; ++i) ++count[( key[i] >> shift & 2047u ) + 1];
        for (int c = 0; c < 2048; ++c) count[size_t( c ) + 1] += count[size_t( c )];
        for (size_t i = 0; i < n; ++i)
        {
            size_t const to = count[key[i] >> shift & 2047u]++;
            key2[to] = key[i];
            order2[to] = order[i];
        }
        key.swap( key2 );
        order.swap( order2 );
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
    ++nExact;
    return exactInSphere( q[0], q[1], q[2], q[3], p );
}

inline int Tessellation::conflict(int32_t const c, double const *const p)
{
    Cell const &C = cell[size_t( c )];
    float const dx = float( p[0] - origin[0] ) - C.c[0], dy = float( p[1] - origin[1] ) - C.c[1], dz = float( p[2] - origin[2] ) - C.c[2];
    float const d = dx * dx + dy * dy + dz * dz;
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

// A cell whose circumsphere holds p: the walk from the last cell made towards p, across any face that p lies beyond. -1: p is a
// point the tessellation has
int32_t Tessellation::locate(double const *const p)
{
    int32_t c = hint, from = -1;
    uint32_t r = stamp;
    for (;;)
    {
        int const in = conflict( c, p );
        if ( in > 0 ) return c;
        Cell const &C = cell[size_t( c )];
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
            if ( orientation( t[0], t[1], t[2], t[3] ) < 0 ) { next = C.n[i] >> 2; break; }
        }
        if ( next < 0 ) return c;   // (inside the cell: inside its sphere)
        from = c;
        c = next;
    }
}

/* The circumspheres of the cells made around p, each p and a boundary face. With u, v, w the face's vertices less p:
       centre - p = o = N / (2 det),   N = |u|^2 v x w + |v|^2 w x u + |w|^2 u x v,   det = u . (v x w).
   With L the longest of the three (as a sum of components), N is good to 16 eps L^4 and det to 8 eps L^3 (each a handful of
   roundings, u, v and w carrying one each), and o to e = 8 eps L^3 (L + |o|) / |det|. The centre and the point tested are then
   rounded to single precision, F = 2^-24 of the coordinates' size X each: together the centre is off by E = e + 2 F X (+ F |o|). For
   a point at distance d of it the error of d^2 - |o|^2 is at most 2 (d + |o|) E, and 4 F (d^2 + |o|^2) of the sums and of the
   limit itself; at d near |o| that is 4 |o| E + 8 F |o|^2, and twice as much vouches for every other d as well while it is far
   below |o|^2 (else the sphere is never vouched for: in = -1, out = infinity). */
void Tessellation::spheres(double const *const p, size_t const m)
{
    float const huge = std::numeric_limits<float>::infinity();
    int32_t const *const id = created.data();
    Face const *const F = face.data();
    double const *const X0 = x.data();
    Cell *const S = cell.data();
    enum { B = 8 };
    double const px = p[0], py = p[1], pz = p[2];
    double const ax0 = px - origin[0], ay0 = py - origin[1], az0 = pz - origin[2], F1 = 5.9604644775390625e-8;
    double const X = std::fabs( ax0 ) + std::fabs( ay0 ) + std::fabs( az0 );
    for (size_t b = 0; b < m; b += B)
    {
        double q[9][B];
        float c[3][B], in[B], out[B];
        int const k = int( std::min( size_t( B ), m - b ) );
        for (int j = 0; j < k; ++j)
            for (int a = 0; a < 3; ++a)
            {
                double const *const g = X0 + 3 * size_t( F[b + size_t( j )].v[a] );
                q[3*a][j] = g[0]; q[3*a+1][j] = g[1]; q[3*a+2][j] = g[2];
            }
        for (int j = k; j < B; ++j) for (int a = 0; a < 9; ++a) q[a][j] = q[a][0];
        #pragma GCC ivdep
        for (int j = 0; j < B; ++j)
        {
            double const ux = q[0][j] - px, uy = q[1][j] - py, uz = q[2][j] - pz;
            double const vx = q[3][j] - px, vy = q[4][j] - py, vz = q[5][j] - pz;
            double const wx = q[6][j] - px, wy = q[7][j] - py, wz = q[8][j] - pz;
            double const uu = ux * ux + uy * uy + uz * uz, vv = vx * vx + vy * vy + vz * vz, ww = wx * wx + wy * wy + wz * wz;
            double const ax = vy * wz - vz * wy, ay = vz * wx - vx * wz, az = vx * wy - vy * wx;
            double const bx = wy * uz - wz * uy, by = wz * ux - wx * uz, bz = wx * uy - wy * ux;
            double const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
            double const inv = 0.5 / ( ux * ax + uy * ay + uz * az );
            double const ox = ( uu * ax + vv * bx + ww * cx ) * inv, oy = ( uu * ay + vv * by + ww * cy ) * inv,
                         oz = ( uu * az + vv * bz + ww * cz ) * inv;
            double const rr = ox * ox + oy * oy + oz * oz, L2 = 3. * ( uu + vv + ww );   // (>= the square of the sum of components)
            double const L = std::sqrt( L2 ), r = std::sqrt( rr );
            double const e = 16. * EPS * L2 * L * ( L + r ) * std::fabs( inv );
            double const err = 2. * ( 4. * r * ( e + F1 * ( 2. * X + r ) ) + 8. * F1 * rr );
            bool const good = err < 1e-2 * rr;
            c[0][j] = float( ax0 + ox ); c[1][j] = float( ay0 + oy ); c[2][j] = float( az0 + oz );
            in[j] = good ? float( rr - err ) : -1.f;
            out[j] = good ? float( rr + err ) : huge;
        }
        for (int j = 0; j < k; ++j)
        {
            Cell &s = S[size_t( id[b + size_t( j )] )];
            s.c[0] = c[0][j]; s.c[1] = c[1][j]; s.c[2] = c[2][j];
            s.in = in[j]; s.out = out[j];
            s.mark = 0;
            s.spare[0] = 0;
        }
    }
}

bool Tessellation::insert(int32_t const point)
{
    double const *const p = &x[3 * size_t( point )];
    int32_t const seed = locate( p );
    if ( seed < 0 ) return false;

    // the cavity: the cells whose circumsphere holds p, from the one found across faces; and its boundary, as 4 x cell + face.
    // No branch on a test's outcome (half of them would be mispredicted); a cell met twice gives the same answer again
    uint32_t const IN = ++stamp;
    size_t nCav = 1, m = 0;
    {
        if ( cavity.size() < 256 ) { cavity.resize( 256 ); rim.resize( 1024 ); }
        int32_t *cav = cavity.data(), *out = rim.data();
        Cell *const cells = cell.data();
        float const px = float( p[0] - origin[0] ), py = float( p[1] - origin[1] ), pz = float( p[2] - origin[2] );
        cav[0] = seed;
        cells[seed].mark = IN;
        for (size_t k = 0; k < nCav; ++k)
        {
            if ( nCav + 4 > cavity.size() || m + 4 > rim.size() )
            {
                cavity.resize( 2 * cavity.size() );
                rim.resize( 2 * rim.size() );
                cav = cavity.data();
                out = rim.data();
            }
            int32_t const c = cav[k];
            Cell const &C = cells[c];
            for (int i = 0; i < 4; ++i)
            {
                int32_t const d = C.n[i] >> 2;
                Cell &s = cells[d];
                float const dx = px - s.c[0], dy = py - s.c[1], dz = pz - s.c[2], dd = dx * dx + dy * dy + dz * dz;
                bool const before = s.mark == IN;
                bool inside = dd < s.in;
                if ( __builtin_expect( !( ( dd - s.in ) * ( dd - s.out ) > 0.f ), 0 ) ) inside = before || unsure( d, p ) > 0;   // (between them)
                s.mark = inside ? IN : s.mark;
                cav[nCav] = d;
                nCav += inside & !before;
                out[m] = c << 2 | i;
                m += !( inside | before );
            }
        }
    }
    if ( face.size() < m ) face.resize( std::max( m, size_t( 1024 ) ) );
    for (size_t j = 0; j < m; ++j)
    {   // (the three vertices that p completes to a positively oriented cell, p first, and the cell beyond)
        Cell const &C = cell[size_t( rim[j] >> 2 )];
        int const i = rim[j] & 3;
        face[j] = Face{ { C.v[FACE[i][0]], C.v[FACE[i][1]], C.v[FACE[i][2]] }, C.n[i] };
    }

    // the new cells' places: first the dead cells'
    if ( created.size() < m ) created.resize( std::max( m, size_t( 1024 ) ) );
    {
        size_t k = std::min( m, nCav );
        std::memcpy( created.data(), cavity.data(), k * sizeof( int32_t ) );
        for (size_t j = k; j < nCav; ++j) { cell[size_t( cavity[j] )].v[0] = -1; freeCells.push_back( cavity[j] ); }
        for (; k < m && !freeCells.empty(); ++k) { created[k] = freeCells.back(); freeCells.pop_back(); }
        if ( k < m )
        {
            size_t first = nCells;
            nCells += m - k;
            if ( nCells > cell.size() ) cell.resize( nCells + nCells / 2 );
            for (; k < m; ++k, ++first) created[k] = int32_t( first );
        }
    }

    // the boundary's vertices numbered (a sphere's triangulation: m / 2 + 2 of them), and each new face joined to its twin by its
    // edge: the face opposite v[1 + a] holds p and the boundary face's other two vertices
    size_t width = 64;
    while ( width < m / 2 + 2 ) width *= 2;
    if ( table.size() < width * width ) table.resize( width * width );
    int32_t *const T = table.data();
    uint32_t nSlots = 0;
    if ( slots.size() < 3 * m ) slots.resize( std::max( 3 * m, size_t( 4096 ) ) );
    uint32_t *const at = slots.data();
    Face const *const F = face.data();
    int32_t const *const id = created.data();
    if ( adding ) made.insert( made.end(), id, id + m );
    uint64_t *const slot = slotOf.data();
    for (size_t j = 0; j < m; ++j)
    {
        uint32_t *const s = at + 3 * j;
        for (int a = 0; a < 3; ++a)
        {
            uint64_t &e = slot[F[j].v[a]];
            bool const first = uint32_t( e >> 32 ) != IN;
            e = first ? uint64_t( IN ) << 32 | nSlots : e;
            nSlots += first;
            s[a] = uint32_t( e );
        }
        int32_t const to = id[j] << 2;
        T[s[1] * width + s[2]] = to | 1;
        T[s[2] * width + s[0]] = to | 2;
        T[s[0] * width + s[1]] = to | 3;
    }
    Cell *const cells = cell.data();
    for (size_t j = 0; j < m; ++j)
    {
        uint32_t const *const s = at + 3 * j;
        Cell &C = cells[id[j]];
        C.v[0] = point; C.v[1] = F[j].v[0]; C.v[2] = F[j].v[1]; C.v[3] = F[j].v[2];
        C.n[0] = F[j].out;
        C.n[1] = T[s[2] * width + s[1]];
        C.n[2] = T[s[0] * width + s[2]];
        C.n[3] = T[s[1] * width + s[0]];
        cells[F[j].out >> 2].n[F[j].out & 3] = id[j] << 2;
    }
    spheres( p, m );
    hint = id[m - 1];
    return true;
}

void Tessellation::build(double const *const points, size_t const n, double const *const box)
{
    if ( n >= size_t( 1 ) << 27 ) throw std::runtime_error( "flat Delaunay: too many points in one block" );
    n_ = n;
    outer_ = int32_t( n );
    x.resize( 3 * ( n + 4 ) );
    if ( n ) std::memcpy( x.data(), points, 3 * n * sizeof( double ) );
    freeCells.clear(); left.clear();
    nExact = nDouble = nWalk = 0;
    slotOf.assign( n + 4, 0 );
    stamp = 0;
    // the outer tetrahedron: a regular one, far around the points' box
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], x[3*i+d] ); hi[d] = std::max( hi[d], x[3*i+d] ); }
    if ( n == 0 ) for (int d = 0; d < 3; ++d) lo[d] = hi[d] = 0.;
    if ( box ) for (int d = 0; d < 3; ++d) { lo[d] = std::min( lo[d], box[d] ); hi[d] = std::max( hi[d], box[3 + d] ); }
    double const R = 64. * std::max( std::max( hi[0] - lo[0], hi[1] - lo[1] ), std::max( hi[2] - lo[2], 1e-30 ) );
    double const corner[4][3] = { { 1., 1., 1. }, { 1., -1., -1. }, { -1., 1., -1. }, { -1., -1., 1. } };
    for (int v = 0; v < 4; ++v)
        for (int d = 0; d < 3; ++d) x[3*( n + size_t( v ) )+size_t( d )] = 0.5 * ( lo[d] + hi[d] ) + R * corner[v][d];
    Cell C = {};
    for (int v = 0; v < 4; ++v) { C.v[v] = int32_t( n ) + v; C.n[v] = 0; }
    if ( exactOrientation( &x[3*n], &x[3*n+3], &x[3*n+6], &x[3*n+9] ) < 0 ) std::swap( C.v[0], C.v[1] );
    if ( cell.size() < 7 * n + 64 ) cell.resize( 7 * n + 64 );
    // cell 0 stands for the outside: no point lies in its sphere; cell 1's holds every point
    cell[0] = Cell{ { -1, -1, -1, -1 }, { 0, 0, 0, 0 }, { 0.f, 0.f, 0.f }, -1.f, -1.f, 0, { 0, 0 } };
    float const all = std::numeric_limits<float>::infinity();
    C.c[0] = C.c[1] = C.c[2] = 0.f; C.in = C.out = all; C.mark = 0;
    cell[1] = C;
    for (int d = 0; d < 3; ++d) origin[d] = 0.5 * ( lo[d] + hi[d] );
    nCells = 2;
    hint = 1;
    if ( n == 0 ) return;
    sortPoints( 0, n, true );
    for (uint32_t const i : order)
        if ( !insert( int32_t( i ) ) ) left.push_back( i );
}

void Tessellation::add(double const *const points, size_t const m)
{
    if ( m == 0 ) return;
    size_t const first = slotOf.size();      // (the points so far, the outer tetrahedron's four among them)
    if ( first + m >= size_t( 1 ) << 27 ) throw std::runtime_error( "flat Delaunay: too many points in one block" );
    x.resize( 3 * ( first + m ) );
    std::memcpy( &x[3 * first], points, 3 * m * sizeof( double ) );
    slotOf.resize( first + m, 0 );
    n_ = first + m;
    sortPoints( first, m, false );
    made.clear();
    adding = true;
    for (uint32_t const i : order)
        if ( !insert( int32_t( i ) ) ) left.push_back( i );
    adding = false;
}
}
