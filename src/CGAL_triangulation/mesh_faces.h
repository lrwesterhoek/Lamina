/* THE SHARED-FACE DEPOSIT's kernel: exact cell integrals of a tetrahedral mesh from its FACES, each cut on the grid once.
   mesh_deposit.cc drives it; the tetrahedron-by-tetrahedron deposit (exact_proj.h, face_sweep.h) makes the same sums and
   stays for the tetrahedra and options this one leaves out.

   THE IDEA. In grid units, take a block of tetrahedra s, each with a field q_s linear in (x, y, z) inside it. Write z_f(x, y) for
   the height of face f. A tetrahedron is what lies below its upper faces less what lies below its lower ones, so
       sum_s q_s 1_s (x, y, z)  =  sum_f  J_f(x, y, z) [z < z_f(x, y)],     J_f = +-q_a -+ q_b,
   J_f the JUMP of q across the face its two tetrahedra a and b share. A cell's integral of the left side is then a sum over faces:
   whole columns below a face (summed down each z column once, in 'flush'), and the piece of the column the face itself lies in. Each
   face is cut into cells once instead of twice, and a tetrahedron's interior cells cost nothing.
   The density jumps at a face (J constant). The velocity v is CONTINUOUS there, so only its slope jumps:
       J = [dv/dz] (z - z_f),
   three numbers and no large terms that must cancel; its volume and value terms remain on the faces where the sheet folds
   over and on the block's own boundary (GEN below).
   The same identity holds in every grid plane x = i or y = j, with the face's section (a chord) in place of the face: the
   cell faces' integrals of the mean velocity, its covered area and the momentum flux (the face gradient's sums) come from
   the chords that the cutting finds anyway. The planes z = k need no cutting at all: they are the columns' running sums.

   SIGNS. A face is given by its corners in the order that is counter-clockwise seen from outside its tetrahedron a IN THE UNFOLDED
   (Lagrangian) SHEET. With o = +-1 the tetrahedron's orientation in the grid's space, its projected area dA (signed by that order)
   carries o_a q_a, and the neighbour b, which sees the face from the other side, -o_b q_b. So J dA = (o_a q_a - o_b q_b) dA with
   no case distinction: 0 for the volume of an ordinary face, +-2 where the sheet folds. */

#ifndef MESH_FACES_HEADER
#define MESH_FACES_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace meshFaces
{

// What a pass sums beside each cell's mass and covered volume
enum { SUM_VELOCITY = 1,   // the volume integral of the velocity
       SUM_FACES = 2,      // ... and over each cell's lower faces the integral of the velocity and the covered area
       SUM_FLUX = 4,       // ... and the integral of density times the velocity's normal component
       SUM_LINEAR = 8 };   // the density is linear in a tetrahedron and continuous, as the velocity is (standard DTFE): it goes with
                           // the velocity as its 4th component, and J.r is 0 (with SUM_VELOCITY, without SUM_FLUX)

// Four doubles (NEON: two registers). gcc keeps its 32-byte stack slots aligned on every system but Windows: unaligned moves there, and
// they cost nothing. clang drops 'aligned' from the type on its way through a template: the natural alignment, which Block's scratch has
#if defined( __clang__ )
typedef double Vec __attribute__(( vector_size( 32 ), may_alias ));
#else
typedef double Vec __attribute__(( vector_size( 32 ), aligned( 8 ), may_alias ));
#endif

#define MESH_INLINE inline __attribute__(( always_inline ))

/* A cell's scratch, in doubles. 'own' holds what a face piece gives the cell it lies in, 'run' what it gives EVERY cell below:
   a piece in layer K adds R0 + k R1 to the cell in layer k < K.
     [0] mass own  [1] mass run  [2] volume own  [3] volume run
     [4..7] velocity own  [8..11] R0  [12..15] R1                      (the 4th: density x v_z, for the planes z = k)
     [16..31] the same three, then area own, area run, for the plane x = i + 1 ABOVE the cell (the 4th: density x v_x)
     [32..47] ... for the plane y = j + 1 above the cell (the 4th: density x v_y)
     [30] and [48..51] what the faces' level lines give the plane z = k: its area, and the velocity (the 4th: density x v_z)
                       (Sweep only: the rest of that plane's sums are the running ones) */
constexpr int stride(int const S) { return S & SUM_FACES ? 52 : S & SUM_VELOCITY ? 16 : 4; }

// One face's numbers: the jumps J (header), in the order of its corners
struct Jump
{
    double r;          // of the density
    double w;          // of the covered volume (GEN only: 0 on an ordinary face)
    double g[3];       // of dv/dz, the three velocity components
    double p[3];       // of density x dv_a/dz, a = x, y, z (SUM_LINEAR: of the density's d/dz, three times)
    uint16_t mask;     // the two tetrahedra's caustic bits
};

// What one cell gets from a block (flush)
struct CellSums
{
    double mass, volume, velocity[4];
    double face[3][4];    // the planes x and y above the cell, and z below it: the velocity's integral, then the momentum's normal component
    double area[3];
};

struct Block
{
    int dim[3] = { 0, 0, 0 };           // the cells of the block's box
    int S = 0;
    std::vector<double> cell;           // stride(S) per cell, z fastest, from the first 32-byte boundary (cells)
    std::vector<int32_t> lo, hi;        // each column's touched layers (hi < lo: none)
    std::vector<uint16_t> mask;         // the caustic bits of the tetrahedra with a face piece in the cell
    std::vector<double> folds;          // OpenFace: 12 per cell, by the plane's axis ([4 j + i]: the velocity's component i)
    std::vector<int32_t> foldLo, foldHi;   // ... each column's layers with any
    std::vector<CellSums> sums;         // flush: one column's

    void start(int const s, int const nx, int const ny, int const nz)
    {
        S = s;
        dim[0] = nx; dim[1] = ny; dim[2] = nz;
        size_t const col = size_t( nx ) * size_t( ny ), n = col * size_t( nz );
        if ( cell.size() < n * size_t( stride( s ) ) + 4 ) cell.assign( n * size_t( stride( s ) ) + 4, 0. );   // (else zero: flush cleans up)
        if ( mask.size() < n ) mask.assign( n, 0 );
        if ( lo.size() < col ) { lo.resize( col ); hi.resize( col ); }
        std::fill_n( lo.begin(), col, nz );
        std::fill_n( hi.begin(), col, -1 );
    }

    void startFolds()
    {
        size_t const col = size_t( dim[0] ) * size_t( dim[1] ), n = col * size_t( dim[2] );
        if ( folds.size() < 12 * n ) folds.assign( 12 * n, 0. );     // (else zero: clearFolds)
        if ( foldLo.size() < col ) { foldLo.resize( col ); foldHi.resize( col ); }
        std::fill_n( foldLo.begin(), col, dim[2] );
        std::fill_n( foldHi.begin(), col, -1 );
    }
    double *foldColumn(size_t const col) { return folds.data() + col * size_t( dim[2] ) * 12; }
    void clearFolds(size_t const col)
    {
        if ( foldHi[col] >= foldLo[col] )
            std::memset( foldColumn( col ) + 12 * size_t( foldLo[col] ), 0, size_t( foldHi[col] - foldLo[col] + 1 ) * 12 * sizeof( double ) );
    }

    double *cells() { return cell.data() + ( ( 32 - ( reinterpret_cast<uintptr_t>( cell.data() ) & 31u ) ) & 31u ) / sizeof( double ); }

    /* The block's sums: f(i, j, k0, k1, sums, bits) for the touched layers k0 .. k1 of every column (sums and bits by k), then
       the scratch is zero again.
       A column's sums run from its highest piece to its lowest: below that every closed tetrahedron cancels (what is left is
       rounding, and is dropped). */
    template <int SS, class F> void flush(F &&f)
    {
        constexpr int N = stride( SS );
        int const nz = dim[2];
        if ( sums.size() < size_t( nz ) ) sums.resize( size_t( nz ) );
        for (int i = 0; i < dim[0]; ++i)
            for (int j = 0; j < dim[1]; ++j)
            {
                size_t const col = size_t( i ) * size_t( dim[1] ) + size_t( j );
                int const kLo = lo[col], kHi = hi[col];
                if ( kHi < kLo ) continue;
                double *const base = cells() + col * size_t( nz ) * size_t( N );
                uint16_t *const bits = mask.data() + col * size_t( nz );
                double m = 0., w = 0.;
                Vec const none = { 0., 0., 0., 0. };
                Vec a0 = none, a1 = none, x0 = none, x1 = none, y0 = none, y1 = none;
                double nx = 0., ny = 0.;
                for (int k = kHi; k >= kLo; --k)
                {
                    double const *const c = base + size_t( k ) * size_t( N );
                    double const kd = double( k );
                    CellSums &s = sums[size_t( k )];
                    s.mass = c[0] + m;
                    s.volume = c[2] + w;
                    m += c[1];
                    w += c[3];
                    if constexpr ( ( SS & SUM_VELOCITY ) != 0 )
                    {
                        Vec const *const v = reinterpret_cast<Vec const*>( c );
                        Vec const vel = v[1] + a0 + kd * a1;
                        std::memcpy( s.velocity, &vel, sizeof( vel ) );
                        a0 += v[2];
                        a1 += v[3];
                        if constexpr ( ( SS & SUM_FACES ) != 0 )
                        {
                            Vec const fz = a0 + ( kd - 0.5 ) * a1 + v[12];   // the plane z = k: the pieces above it, this layer's included
                            Vec const fx = v[4] + x0 + kd * x1, fy = v[8] + y0 + kd * y1;
                            std::memcpy( s.face[0], &fx, sizeof( fx ) );
                            std::memcpy( s.face[1], &fy, sizeof( fy ) );
                            std::memcpy( s.face[2], &fz, sizeof( fz ) );
                            s.area[0] = c[28] + nx;
                            s.area[1] = c[44] + ny;
                            s.area[2] = w + c[30];
                            nx += c[29];
                            ny += c[45];
                            x0 += v[5]; x1 += v[6];
                            y0 += v[9]; y1 += v[10];
                        }
                    }
                }
                f( i, j, kLo, kHi, sums.data(), bits );
                std::memset( base + size_t( kLo ) * size_t( N ), 0, size_t( kHi - kLo + 1 ) * size_t( N ) * sizeof( double ) );
                std::memset( bits + kLo, 0, size_t( kHi - kLo + 1 ) * sizeof( uint16_t ) );
            }
    }
};

/* One face cut on the grid into polygons, one to a cell (the faces that Sweep leaves out: see there). S: the sums (above). GEN: the volume's jump J.w is not 0 (a fold, or the block's boundary): the terms of
   the velocity's value come in, which an ordinary face does not have. A value on the face (the velocity times J.w, and in the 4th
   lane the momentum's normal component) is V(p) = V0 + T . (p - ref), T its gradient WITHIN the face's plane: no larger for
   a face seen edge on, where the slopes in x and y alone would blow up. */
template <int S, bool GEN>
struct Cut
{
    static constexpr bool VEL = ( S & SUM_VELOCITY ) != 0, FAC = ( S & SUM_FACES ) != 0, FLX = ( S & SUM_FLUX ) != 0;
    static constexpr bool FOUR = FLX || ( S & SUM_LINEAR ) != 0;   // the 4th lane has a slope of its own
    static constexpr bool VAL = FLX || ( GEN && VEL );      // a value is read on the face
    static constexpr int N = stride( S );
    static constexpr int MAXP = 16;

    double *cells;
    uint16_t *bits;
    int32_t *lo, *hi;
    long ny, nz;
    double r, w;
    Vec g[3];                        // dv/dz's jump, and in the 4th the momentum's for the planes of axis a
    Vec ref, value[3], slope[3][3];  // (axis a's 4th lane: the momentum along a)
    uint16_t mask;

    template <int X> static MESH_INLINE Vec with(Vec const v, double const c)   // v with coordinate X = c
    {
        typedef long long Sel __attribute__(( vector_size( 32 ) ));
        Sel const pick = { X == 0 ? -1ll : 0ll, X == 1 ? -1ll : 0ll, X == 2 ? -1ll : 0ll, 0ll };
        return (Vec)( ( (Sel)v & ~pick ) | ( (Sel)Vec{ c, c, c, c } & pick ) );
    }
    static MESH_INLINE Vec lerp(Vec const p, Vec const q, double const t) { return p + t * ( q - p ); }

    template <int A> MESH_INLINE Vec at(Vec const p) const
    {
        Vec const d = p - ref;
        return value[A] + d[0] * slope[A][0] + d[1] * slope[A][1] + d[2] * slope[A][2];
    }

    MESH_INLINE void touch(long const col, int const a, int const b)
    {
        if ( a < lo[col] ) lo[col] = a;
        if ( b > hi[col] ) hi[col] = b;
    }

    // a chord's part inside one layer K of its column, for the plane of axis A below the cell: length dl (signed), at its ends the
    // heights u in the layer and the values v
    template <int A> MESH_INLINE void chordPiece(double const u1, double const u2, Vec const v1, Vec const v2, double const dl,
                                                 long const col, int const K)
    {
        double *const c = cells + ( col * nz + K ) * N + 16 + 16 * A;
        Vec *const v = reinterpret_cast<Vec*>( c );
        double const h = 0.5 * dl, sixth = dl * ( 1. / 6. );
        double const U = h * ( u1 + u2 ), U2 = sixth * ( u1*u1 + u1*u2 + u2*u2 );   // (U2: half the integral of u^2)
        Vec own = -U2 * g[A], r0 = -( U + ( K - 0.5 ) * dl ) * g[A];
        if constexpr ( VAL )
        {
            own += ( sixth * ( 2. * u1 + u2 ) ) * v1 + ( sixth * ( 2. * u2 + u1 ) ) * v2;
            r0 += h * ( v1 + v2 );
        }
        v[0] += own;
        v[1] += r0;
        v[2] += dl * g[A];
        if constexpr ( GEN )
        {
            c[12] += w * U;
            c[13] += w * dl;
        }
    }

    // the plane y = j: a chord inside one column, cut at the layers; dl its signed length
    MESH_INLINE void chordY(Vec a, Vec b, double const dl, long const col)
    {
        double za = a[2], zb = b[2];
        if ( za > zb ) { std::swap( a, b ); std::swap( za, zb ); }
        int const top = int( std::ceil( zb ) ) - 1;
        int k = std::min( int( std::floor( za ) ), top );
        touch( col, k, top );
        Vec va = {}, vb = {};
        if constexpr ( VAL ) { va = at<1>( a ); vb = at<1>( b ); }
        if ( k == top ) { chordPiece<1>( za - k, zb - k, va, vb, dl, col, k ); return; }
        double const inv = 1. / ( zb - za );
        Vec const dv = vb - va;
        Vec from = va;
        double t0 = 0., u = za - k;
        for (; k < top; ++k)
        {
            double const t = ( double( k + 1 ) - za ) * inv;
            Vec const to = va + t * dv;
            chordPiece<1>( u, 1., from, to, dl * ( t - t0 ), col, k );
            from = to; t0 = t; u = 0.;
        }
        chordPiece<1>( 0., zb - top, from, vb, dl * ( 1. - t0 ), col, top );
    }

    // the plane x = i: the chord from p (on the way up in x) to q (on the way down), cell by cell along its length
    MESH_INLINE void chordX(Vec a, Vec b, int const i)
    {
        double const dl = b[1] - a[1];
        if ( dl == 0. ) return;
        double za = a[2], zb = b[2];
        if ( za > zb ) { std::swap( a, b ); std::swap( za, zb ); }
        double const ya = a[1], yb = b[1], dy = yb - ya, dz = zb - za;
        int const step = dy > 0. ? 1 : -1;
        int j, jEnd;
        if ( step > 0 ) { j = int( std::floor( ya ) ); jEnd = std::max( j, int( std::ceil( yb ) ) - 1 ); }
        else { jEnd = int( std::floor( yb ) ); j = std::max( jEnd, int( std::ceil( ya ) ) - 1 ); }
        int const top = int( std::ceil( zb ) ) - 1;
        int k = std::min( int( std::floor( za ) ), top );
        Vec va = {}, vb = {};
        if constexpr ( VAL ) { va = at<0>( a ); vb = at<0>( b ); }
        long col = ( i - 1 ) * ny + j;        // (stored with the cells below the plane)
        if ( j == jEnd && k == top ) { touch( col, k, k ); chordPiece<0>( za - k, zb - k, va, vb, dl, col, k ); return; }
        double const invY = 1. / dy, invZ = dz > 0. ? 1. / dz : 0.;
        double const side = step > 0 ? 1. : 0.;
        Vec const dv = vb - va;
        Vec from = va;
        double t0 = 0., u = za - k;
        double tY = j == jEnd ? 2. : ( double( j ) + side - ya ) * invY, tZ = k == top ? 2. : ( double( k + 1 ) - za ) * invZ;
        while ( j != jEnd || k != top )
        {
            bool const up = tZ <= tY;
            double const t = up ? tZ : tY, u2 = up ? 1. : za + t * dz - k;
            Vec const to = va + t * dv;
            touch( col, k, k );
            chordPiece<0>( u, u2, from, to, dl * ( t - t0 ), col, k );
            from = to; t0 = t;
            if ( up ) { ++k; u = 0.; tZ = k == top ? 2. : ( double( k + 1 ) - za ) * invZ; }
            else { j += step; col += step; u = u2; tY = j == jEnd ? 2. : ( double( j ) + side - ya ) * invY; }
        }
        touch( col, k, k );
        chordPiece<0>( u, zb - k, from, vb, dl * ( 1. - t0 ), col, k );
    }

    // a convex polygon of the face inside one cell: the integrals over its projection (signed) and the cell's shares
    MESH_INLINE void piece(Vec const *p, int const n, long const col, int const K)
    {
        double *const c = cells + ( col * nz + K ) * N;
        double const u0 = p[0][2] - K;
        Vec const p0 = p[0];
        if constexpr ( !VEL )
        {
            double A = 0., D = 0.;
            double x1 = p[1][0] - p[0][0], y1 = p[1][1] - p[0][1], d1 = p[1][2] - p[0][2];
            for (int i = 2; i < n; ++i)
            {
                double const x2 = p[i][0] - p[0][0], y2 = p[i][1] - p[0][1], d2 = p[i][2] - p[0][2], a = x1 * y2 - y1 * x2;
                A += a;
                D += a * ( d1 + d2 );
                x1 = x2; y1 = y2; d1 = d2;
            }
            A *= 0.5;
            double const U = u0 * A + D * ( 1. / 6. );
            c[0] += r * U;
            c[1] += r * A;
            if constexpr ( GEN ) { c[2] += w * U; c[3] += w * A; }
        }
        else
        {
            double A = 0.;                      // twice the area; then 6 x and 24 x the integrals of (x, y, z) and of (x, y, z) z from p[0]
            Vec M = {}, Q = {};
            Vec e = p[1] - p0;
            for (int i = 2; i < n; ++i)
            {
                Vec const f = p[i] - p0, s = e + f;
                double const a = e[0] * f[1] - e[1] * f[0];
                A += a;
                M += a * s;
                Q += a * ( s[2] * s + e[2] * e + f[2] * f );
                e = f;
            }
            A *= 0.5;
            M *= Vec{ 1. / 6., 1. / 6., 1. / 6., 0. };
            Q *= Vec{ 1. / 24., 1. / 24., 1. / 24., 0. };
            double const U = u0 * A + M[2], U2 = 0.5 * ( u0 * ( U + M[2] ) + Q[2] );   // (U2: half the integral of u^2)
            Vec *const v = reinterpret_cast<Vec*>( c );
            Vec const G = g[2];
            Vec own = -U2 * G, r0 = -( U + ( K - 0.5 ) * A ) * G;
            if constexpr ( VAL )
            {
                Vec const V = at<2>( p0 );
                r0 += A * V + M[0] * slope[2][0] + M[1] * slope[2][1] + M[2] * slope[2][2];
                if constexpr ( GEN )
                {
                    Vec const R = u0 * M + Q;
                    own += U * V + R[0] * slope[2][0] + R[1] * slope[2][1] + R[2] * slope[2][2];
                }
            }
            if constexpr ( GEN ) v[0] += Vec{ r * U, r * A, w * U, w * A };
            else { c[0] += r * U; c[1] += r * A; }
            v[1] += own;
            v[2] += r0;
            v[3] += A * G;
        }
        bits[col * nz + K] |= mask;
    }

    /* Splits the convex polygon p at coordinate X = c: the part below into 'below' (returned count), the rest (points AT c included)
       into 'above'. up / down: the points of 'above' where its outline crosses c on the way up / down. */
    template <int X>
    static MESH_INLINE int split(Vec const *p, int const n, double const c, Vec *below, Vec *above, int &nAbove, int &up, int &down)
    {
        int nb = 0, na = 0;
        Vec prev = p[n-1];
        double dp = p[n-1][X] - c;
        for (int i = 0; i < n; ++i)
        {
            Vec const q = p[i];
            double const dq = p[i][X] - c;
            if ( ( dp < 0. ) != ( dq < 0. ) )
            {
                Vec const m = with<X>( lerp( prev, q, dp / ( dp - dq ) ), c );
                below[nb++] = m;
                ( dp < 0. ? up : down ) = na;
                above[na++] = m;
            }
            below[nb] = q;
            above[na] = q;
            nb += dq < 0.;
            na += !( dq < 0. );
            dp = dq;
            prev = q;
        }
        nAbove = na;
        return nb;
    }

    // the polygon inside one column, cut at the layers
    MESH_INLINE void column(Vec const *p, int n, long const col)
    {
        double a = p[0][2], b = a;
        for (int i = 1; i < n; ++i) { a = std::min( a, p[i][2] ); b = std::max( b, p[i][2] ); }
        int const top = int( std::ceil( b ) ) - 1;
        int k = std::min( int( std::floor( a ) ), top );
        touch( col, k, top );
        if ( k == top ) { piece( p, n, col, k ); return; }
        Vec buf[2][MAXP], below[MAXP];
        int which = 0, up, down;
        for (; k < top; ++k)
        {
            int na;
            int const nb = split<2>( p, n, double( k + 1 ), below, buf[which], na, up, down );
            if ( nb > 2 ) piece( below, nb, col, k );
            p = buf[which];
            n = na;
            which ^= 1;
        }
        if ( n > 2 ) piece( p, n, col, top );
    }

    // the polygon between the planes x = i and x = i + 1, cut at the planes y = j, whose chords it yields
    MESH_INLINE void strip(Vec const *p, int n, int const i)
    {
        double a = p[0][1], b = a;
        for (int m = 1; m < n; ++m) { a = std::min( a, p[m][1] ); b = std::max( b, p[m][1] ); }
        int j = int( std::floor( a ) );
        int const last = std::max( j, int( std::ceil( b ) ) - 1 );
        long const row = i * ny;
        if constexpr ( FAC )
            if ( a == double( j ) && b > a )
            {   // it starts ON the plane y = j: the edge that lies in it, if one does, is the chord (the limit from above)
                int up = -1, down = -1;
                for (int m = 0; m < n; ++m)
                {
                    int const nx = m + 1 < n ? m + 1 : 0;
                    if ( p[m][1] == a && p[nx][1] > a ) up = m;
                    if ( p[m][1] > a && p[nx][1] == a ) down = nx;
                }
                if ( up >= 0 && down >= 0 && p[up][0] != p[down][0] ) chordY( p[down], p[up], p[up][0] - p[down][0], row + j - 1 );
            }
        if ( j == last ) { column( p, n, row + j ); return; }
        Vec buf[2][MAXP], below[MAXP];
        int which = 0;
        for (; j < last; ++j)
        {
            int na, up = -1, down = -1;
            Vec *const above = buf[which];
            int const nb = split<1>( p, n, double( j + 1 ), below, above, na, up, down );
            if ( nb > 2 ) column( below, nb, row + j );
            if constexpr ( FAC )
                if ( up >= 0 && down >= 0 ) chordY( above[down], above[up], above[up][0] - above[down][0], row + j );
            p = above;
            n = na;
            which ^= 1;
        }
        if ( n > 2 ) column( p, n, row + last );
    }

    // the values on the face, from its corners'
    MESH_INLINE void values(Vec const (&P)[3], Vec const (&v)[3])
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const n[3] = { e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0] };
        double const nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        // (a face that is a line as far as arithmetic can tell: its first corner's value. Against its own sides: the faces in the core
        // of a halo have next to no area in cells, but a jump in density that makes up for it)
        double const ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2], ff = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        double const inv = nn > 1e-24 * ee * ff ? 1. / nn : 0.;
        double const h[3] = { ( f[1] * n[2] - f[2] * n[1] ) * inv, ( f[2] * n[0] - f[0] * n[2] ) * inv, ( f[0] * n[1] - f[1] * n[0] ) * inv };
        double const k[3] = { ( n[1] * e[2] - n[2] * e[1] ) * inv, ( n[2] * e[0] - n[0] * e[2] ) * inv, ( n[0] * e[1] - n[1] * e[0] ) * inv };
        Vec const v0 = v[0], d1 = v[1] - v0, d2 = v[2] - v0;
        ref = P[0];
        for (int a = FAC ? 0 : 2; a < 3; ++a) value[a] = w * v0 + Vec{ 0., 0., 0., FLX ? r * v0[a] : 0. };
        for (int d = 0; d < 3; ++d)
        {
            Vec const t = h[d] * d1 + k[d] * d2, s = w * t;
            for (int a = FAC ? 0 : 2; a < 3; ++a) slope[a][d] = s + Vec{ 0., 0., 0., FLX ? r * t[a] : 0. };
        }
    }

    // the face P0 P1 P2 (header, SIGNS), in cells of the block's box
    static void face(Block &B, Vec const (&P)[3], Vec const (&v)[3], Jump const &J)
    {
        // the corners by x; the outline a, c, b keeps the given order's sign with 'odd'
        int a = 0, b = 1, c = 2;
        bool odd = true;                      // (the outline a c b = 0 2 1 is an odd permutation of 0 1 2)
        if ( P[a][0] > P[b][0] ) { std::swap( a, b ); odd = !odd; }
        if ( P[b][0] > P[c][0] ) { std::swap( b, c ); odd = !odd; }
        if ( P[a][0] > P[b][0] ) { std::swap( a, b ); odd = !odd; }
        double const xa = P[a][0], xb = P[b][0], xc = P[c][0];
        if ( !( xc > xa ) ) return;           // upright and at one x: no area, no chord
        Vec const pa = P[a], pb = P[b], pc = P[c];

        Cut K;
        K.cells = B.cells();
        K.bits = B.mask.data();
        K.lo = B.lo.data();
        K.hi = B.hi.data();
        K.ny = B.dim[1];
        K.nz = B.dim[2];
        double const sign = odd ? -1. : 1.;
        K.r = sign * J.r;
        K.w = sign * J.w;
        if constexpr ( VEL )
            for (int d = 0; d < 3; ++d) K.g[d] = Vec{ sign * J.g[0], sign * J.g[1], sign * J.g[2], FOUR ? sign * J.p[d] : 0. };
        if constexpr ( VAL ) K.values( P, v );
        K.mask = J.mask;

        int i = int( std::floor( xa ) );
        int const last = std::max( i, int( std::ceil( xc ) ) - 1 );
        if constexpr ( FAC )
            if ( xa == double( i ) && xb == xa ) K.chordX( pa, pb, i );   // (an edge in the plane: the limit from above)
        if ( i == last )                      // one strip
        {
            Vec const poly[3] = { pa, pc, pb };
            K.strip( poly, 3, i );
            return;
        }
        Vec const ac = ( pc - pa ) * ( 1. / ( xc - xa ) );
        Vec const ab = ( pb - pa ) * ( xb > xa ? 1. / ( xb - xa ) : 0. ), bc = ( pc - pb ) * ( xc > xb ? 1. / ( xc - xb ) : 0. );
        Vec low = pa, up = pa;                // the outline at the strip's lower plane: on a c, and on a b c
        bool first = true;                    // (the first strip starts in the point a)
        for (; i <= last; ++i)
        {
            Vec poly[5];
            int n = 0;
            poly[n++] = low;
            double const x = double( i + 1 );
            Vec low1 = low, up1 = up;
            if ( i < last )
            {
                low1 = with<0>( pa + ( x - xa ) * ac, x );
                up1 = with<0>( x < xb ? pa + ( x - xa ) * ab : pb + ( x - xb ) * bc, x );
                poly[n++] = low1;
                poly[n++] = up1;
            }
            else poly[n++] = pc;
            if ( xb < x && xb >= double( i ) ) poly[n++] = pb;
            if ( !first ) poly[n++] = up;
            first = false;
            if ( n > 2 ) K.strip( poly, n, i );
            low = low1;
            up = up1;
            if constexpr ( FAC )
                if ( i < last ) K.chordX( low, up, i + 1 );
        }
    }
};

/* THE STREAMS' OWN GRADIENT, summed over the streams, from the sums over the cells' faces. In space the streams' summed velocity
   S = sum_s v_s 1_s is a field whose gradient is that of every stream inside it, and a jump where a stream ends: at a fold (two end
   there), or at the block's own boundary. So over a cell
       sum_s (integral of dv_i/dx_j in s)  =  S_i over the cell's upper face on axis j - S_i over the lower one
                                               + the integral of J.w v_i dN_j over the open faces' pieces in the cell,
   dN the face's area vector (its corners in the header's order), J.w its volume jump: 0 on the ordinary faces, which need nothing.
   The first two are the sums the mean flow's gradient takes; here is the third. */
struct OpenFace
{
    static constexpr int MAXP = 16;
    Block &B;
    int a, b, m;                 // the face is seen along axis m, where its area is largest
    double n[3];                 // its area vector over the component m, times J.w
    Vec ref, value, da, db;      // the velocity on it: value + (p - ref)_a da + (p - ref)_b db

    MESH_INLINE void piece(Vec const *const p, int const count, size_t const col, int const k)
    {
        double A = 0., Ma = 0., Mb = 0.;
        double x1 = p[1][a] - p[0][a], y1 = p[1][b] - p[0][b];
        for (int i = 2; i < count; ++i)
        {
            double const x2 = p[i][a] - p[0][a], y2 = p[i][b] - p[0][b], t = x1 * y2 - y1 * x2;
            A += t;
            Ma += t * ( x1 + x2 );
            Mb += t * ( y1 + y2 );
            x1 = x2; y1 = y2;
        }
        Vec const at = value + ( p[0][a] - ref[a] ) * da + ( p[0][b] - ref[b] ) * db;
        Vec const I = ( 0.5 * A ) * at + ( Ma * ( 1. / 6. ) ) * da + ( Mb * ( 1. / 6. ) ) * db;
        B.foldLo[col] = std::min( B.foldLo[col], k );
        B.foldHi[col] = std::max( B.foldHi[col], k );
        double *const c = B.foldColumn( col ) + 12 * size_t( k );
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) c[4 * j + i] += n[j] * I[i];
    }

    // the convex polygon between the planes of axes 0 .. X - 1, cut at those of axis X; col: its column so far
    template <int X> MESH_INLINE void cut(Vec const *p, int count, size_t const col)
    {
        double lo = p[0][X], hi = lo;
        for (int i = 1; i < count; ++i) { lo = std::min( lo, p[i][X] ); hi = std::max( hi, p[i][X] ); }
        int const top = B.dim[X] - 1, last = std::min( top, std::max( 0, int( std::ceil( hi ) ) - 1 ) );
        int k = std::min( last, std::max( 0, int( std::floor( lo ) ) ) );
        Vec buf[2][MAXP], below[MAXP];
        int which = 0, up, down;
        auto const next = [&](Vec const *const q, int const nq, int const at)
        {
            if ( nq < 3 ) return;
            if constexpr ( X == 2 ) piece( q, nq, col, at );
            else cut<X + 1>( q, nq, ( col + size_t( at ) ) * ( X == 0 ? size_t( B.dim[1] ) : size_t( 1 ) ) );
        };
        for (; k < last; ++k)
        {
            int na;
            int const nb = Cut<0, false>::split<X>( p, count, double( k + 1 ), below, buf[which], na, up, down );
            next( below, nb, k );
            p = buf[which];
            count = na;
            which ^= 1;
        }
        next( p, count, last );
    }

    static void face(Block &B, Vec const (&P)[3], Vec const (&v)[3], double const w)
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const N[3] = { e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0] };
        int m = std::fabs( N[1] ) > std::fabs( N[0] ) ? 1 : 0;
        if ( std::fabs( N[2] ) > std::fabs( N[m] ) ) m = 2;
        if ( !( std::fabs( N[m] ) > 0. ) ) return;
        OpenFace F{ B, ( m + 1 ) % 3, ( m + 2 ) % 3, m, {}, P[0], v[0], {}, {} };
        double const inv = 1. / N[m];
        Vec const d1 = v[1] - v[0], d2 = v[2] - v[0];
        F.da = inv * ( f[F.b] * d1 - e[F.b] * d2 );
        F.db = inv * ( e[F.a] * d2 - f[F.a] * d1 );
        for (int j = 0; j < 3; ++j) F.n[j] = w * N[j] * inv;
        F.cut<0>( P, 3, 0 );
    }
};

/* THE SWEEP: a face's integrals from its outline instead of its polygons. For any f(x, y) on a face, the integral over its piece in
   one cell is the line integral of F dy along the piece's outline, F the integral of f over x from the cell's own side x = i. The
   outline's parts:
     - on the planes y = j, dy = 0, and on the side x = i, F = 0: nothing;
     - on the side x = i + 1: a stretch of the face's chord in that plane, which the plane's own sums want as well;
     - on a layer's plane z = c: a stretch of the face's level line. The pieces below and above it share it with opposite signs,
       and what is left of the two is a transfer between those two cells alone;
     - on the face's own edges. The terms are LINEAR in the face's numbers, so an edge's faces are added up first (Edge) and the
       edge is followed through the grid ONCE for all of them (some five faces).
   With u the height in the layer, a = dz/dx on the face, V a value on it and b = dV/dx (both slopes at constant y):
       f = 1: x     f = u: x u - a x^2 / 2     f = u^2 / 2: (x u^2 - a x^2 u + a^2 x^3 / 3) / 2
       f = V: x V - b x^2 / 2     f = V u: x V u - x^2 (a V + b u) / 2 + a b x^3 / 3.
   A steep face (large a) would lose digits to these cancelling terms: it goes to Cut, as does one of a very thin tetrahedron. */

// The faces around one edge, added up with the sign of the edge's direction in each face's outline
struct Edge
{
    Vec m;               // sums of r, r a, w, w a
    Vec G0, G1, G2;      // of G, G a, G a^2 (4th lane: the momentum along z)
    Vec B, AB;           // of w b (4th: r b_z) and of w a b
    uint32_t from, to;   // its vertices in the block
    uint16_t mask;
    bool open;           // some face with w != 0
};

// the slope of a face's height at constant y, and of its velocity: false for a face too steep or too heavy for the sweep
struct Slopes
{
    double a;
    Vec b;
};

template <int S>
struct Sweep
{
    static constexpr bool VEL = ( S & SUM_VELOCITY ) != 0, FAC = ( S & SUM_FACES ) != 0, FLX = ( S & SUM_FLUX ) != 0;
    static constexpr bool FOUR = FLX || ( S & SUM_LINEAR ) != 0;
    static constexpr int N = stride( S );
    static constexpr double STEEP = 256., TINY = 1e-8;    // (TINY: a stretch this short is rounding or mesh_deposit.h's GENERIC, and marks no cell)

    double *cells;
    uint16_t *bits;
    int32_t *lo, *hi;
    long ny, nz;

    explicit Sweep(Block &B) : cells( B.cells() ), bits( B.mask.data() ), lo( B.lo.data() ), hi( B.hi.data() ), ny( B.dim[1] ), nz( B.dim[2] ) {}

    MESH_INLINE void touch(long const col, int const a, int const b)
    {
        lo[col] = std::min( lo[col], a );
        hi[col] = std::max( hi[col], b );
    }
    MESH_INLINE void mark(long const cell, uint16_t const mask, double const length) { bits[cell] |= length > TINY ? mask : uint16_t( 0 ); }

    // The cells along one axis of the way from p (t = 0) to q (t = 1): the first one, the crossings and where they lie
    struct Way
    {
        int i, n, s;
        double t, at, step;
        MESH_INLINE Way(double const p, double const q)
        {
            if ( q >= p )
            {
                int const e = int( std::ceil( q ) ) - 1;
                i = std::min( int( std::floor( p ) ), e );
                n = e - i;
                s = 1;
            }
            else
            {
                int const e = int( std::floor( q ) );
                i = std::max( int( std::ceil( p ) ) - 1, e );
                n = i - e;
                s = -1;
            }
            step = at = 0.;
            t = 2.;
            if ( n > 0 )
            {
                double const inv = 1. / ( q - p );
                at = ( double( i + ( s > 0 ) ) - p ) * inv;
                step = double( s ) * inv;
                t = at;
            }
        }
        // crosses into the next cell where 'go'
        MESH_INLINE void next(bool const go)
        {
            i += go ? s : 0;
            n -= go;
            at += go ? step : 0.;
            t = n > 0 ? at : 2.;
        }
    };

    // one stretch of a chord in a plane x = c or y = c: its share of the plane's own sums
    static MESH_INLINE void planeShare(double *const c, double const w, Vec const G, Vec const V1, Vec const V2, double const L,
                                       double const u1, double const u2, double const Lu, double const Luu, int const K)
    {
        Vec *const v = reinterpret_cast<Vec*>( c );
        double const sixth = L * ( 1. / 6. );
        v[0] += ( sixth * ( 2. * u1 + u2 ) ) * V1 + ( sixth * ( 2. * u2 + u1 ) ) * V2 - ( 0.5 * Luu ) * G;
        v[1] += ( 0.5 * L ) * ( V1 + V2 ) - ( Lu + ( K - 0.5 ) * L ) * G;
        v[2] += L * G;
        c[12] += w * Lu;
        c[13] += w * L;
    }

    // the plane x = i + 1: the face's chord from p (where its outline goes up in x) to q, its share of the cells below the plane too
    MESH_INLINE void chordX(Vec const p, Vec const q, Vec const vp, Vec const vq, int const i, Jump const &J, Slopes const &F,
                            Vec const (&G)[3])
    {
        double const dl = q[1] - p[1], z0 = p[2], dz = q[2] - p[2], length = std::fabs( dl );
        Way Y( p[1], q[1] ), Z( p[2], q[2] );
        Vec V0 = {}, dV = {}, X0 = {}, dX = {}, Bz = {};
        if constexpr ( VEL )
        {
            Vec const d = vq - vp;
            V0 = J.w * vp; dV = J.w * d; Bz = J.w * F.b;
            X0 = V0; dX = dV;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., J.r };
                V0 += only * vp[2]; dV += only * d[2]; Bz += only * F.b[2];
                X0 += only * vp[0]; dX += only * d[0];
            }
        }
        double t0 = 0., z1 = z0;
        Vec V1 = V0, X1 = X0;
        for (int left = Y.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < Y.t;
            double const t1 = left ? ( inZ ? Z.t : Y.t ) : 1., z2 = z0 + t1 * dz;
            int const K = Z.i;
            long const col = i * ny + Y.i, at = col * nz + K;
            double *const c = cells + at * N;
            double const L = dl * ( t1 - t0 ), u1 = z1 - K, u2 = z2 - K;
            double const Lu = 0.5 * L * ( u1 + u2 ), e = Lu - 0.5 * F.a * L;
            touch( col, K, K );
            if constexpr ( !VEL )
            {
                c[0] += J.r * e; c[1] += J.r * L; c[2] += J.w * e; c[3] += J.w * L;
            }
            else
            {
                Vec *const v = reinterpret_cast<Vec*>( c );
                double const Luu = L * ( 1. / 3. ) * ( u1*u1 + u1*u2 + u2*u2 ), sixth = L * ( 1. / 6. );
                Vec const V2 = V0 + t1 * dV;
                Vec const LV = ( 0.5 * L ) * ( V1 + V2 ), LVu = ( sixth * ( 2. * u1 + u2 ) ) * V1 + ( sixth * ( 2. * u2 + u1 ) ) * V2;
                v[0] += Vec{ J.r * e, J.r * L, J.w * e, J.w * L };
                v[1] += LVu - ( 0.5 * F.a ) * LV + ( F.a * L * ( 1. / 3. ) - 0.5 * Lu ) * Bz
                        - ( 0.5 * ( Luu - F.a * Lu + F.a * F.a * L * ( 1. / 3. ) ) ) * G[2];
                v[2] += LV - ( 0.5 * L ) * Bz - ( e + ( K - 0.5 ) * L ) * G[2];
                v[3] += L * G[2];
                if constexpr ( FAC )
                {
                    Vec const X2 = X0 + t1 * dX;
                    planeShare( c + 16, J.w, G[0], X1, X2, L, u1, u2, Lu, Luu, K );
                    X1 = X2;
                }
                V1 = V2;
            }
            mark( at, J.mask, length * ( t1 - t0 ) );
            if ( !left ) break;
            t0 = t1; z1 = z2;
            Z.next( inZ );
            Y.next( !inZ );
        }
    }

    // the plane y = j + 1: its own sums only
    MESH_INLINE void chordY(Vec const p, Vec const q, Vec const vp, Vec const vq, int const j, Jump const &J, Vec const G)
    {
        double const dl = p[0] - q[0], z0 = p[2], dz = q[2] - p[2];
        Way X( p[0], q[0] ), Z( p[2], q[2] );
        Vec const d = vq - vp;
        Vec V0 = J.w * vp, dV = J.w * d;
        if constexpr ( FLX )
        {
            Vec const only = { 0., 0., 0., J.r };
            V0 += only * vp[1]; dV += only * d[1];
        }
        double t0 = 0., z1 = z0;
        Vec V1 = V0;
        for (int left = X.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < X.t;
            double const t1 = left ? ( inZ ? Z.t : X.t ) : 1., z2 = z0 + t1 * dz;
            int const K = Z.i;
            long const col = X.i * ny + j;
            double const L = dl * ( t1 - t0 ), u1 = z1 - K, u2 = z2 - K;
            Vec const V2 = V0 + t1 * dV;
            touch( col, K, K );
            planeShare( cells + ( col * nz + K ) * N + 32, J.w, G, V1, V2, L, u1, u2, 0.5 * L * ( u1 + u2 ),
                        L * ( 1. / 3. ) * ( u1*u1 + u1*u2 + u2*u2 ), K );
            if ( !left ) break;
            t0 = t1; z1 = z2; V1 = V2;
            Z.next( inZ );
            X.next( !inZ );
        }
    }

    // the plane z = k + 1: the face's level line, what the cell below it (k) gains from the cell above
    MESH_INLINE void level(Vec const p, Vec const q, Vec const vp, Vec const vq, int const k, Jump const &J, Slopes const &F, Vec const G)
    {
        double const y0 = p[1], dy = q[1] - y0, x0 = p[0], dx = q[0] - x0, length = std::fabs( dx ) + std::fabs( dy );
        Way X( p[0], q[0] ), Y( p[1], q[1] );
        double t0 = 0., x1 = x0;
        double const mr = -J.r * F.a, mw = -J.w * F.a, half = -0.5 * F.a * F.a;
        Vec const d = vq - vp, wb = ( J.w * F.a ) * F.b;
        Vec W0 = {}, dW = {}, Wb = {};
        if constexpr ( FAC )
        {
            W0 = J.w * vp; dW = J.w * d; Wb = J.w * F.b;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., J.r };
                W0 += only * vp[2]; dW += only * d[2]; Wb += only * F.b[2];
            }
        }
        for (int left = X.n + Y.n; ; --left)
        {
            bool const inX = X.t < Y.t;
            double const t1 = left ? ( inX ? X.t : Y.t ) : 1., x2 = x0 + t1 * dx;
            long const col = X.i * ny + Y.i, at = col * nz + k;
            double *const c = cells + at * N;
            double const L = dy * ( t1 - t0 ), a = x1 - X.i, b = x2 - X.i;
            double const X2 = L * ( 1. / 6. ) * ( a*a + a*b + b*b );
            touch( col, k, k + 1 );
            if constexpr ( !VEL )
            {
                c[0] += mr * X2; c[2] += mw * X2;
                c[N] -= mr * X2; c[N+2] -= mw * X2;
            }
            else
            {
                double const X3 = L * ( 1. / 12. ) * ( a + b ) * ( a*a + b*b );
                Vec T = ( half * X3 ) * G;
                if ( J.w != 0. )
                {
                    double const s = mw * L * ( 1. / 24. );
                    T += ( s * ( 3.*a*a + 2.*a*b + b*b ) ) * ( vp + t0 * d ) + ( s * ( a*a + 2.*a*b + 3.*b*b ) ) * ( vp + t1 * d ) + X3 * wb;
                }
                Vec *const v = reinterpret_cast<Vec*>( c ), *const above = reinterpret_cast<Vec*>( c + N );
                Vec const m = { mr * X2, 0., mw * X2, 0. };
                v[0] += m; above[0] -= m;
                v[1] += T; above[1] -= T;
                if constexpr ( FAC )
                {   // the plane's own sums: the pieces above it end here
                    Vec P = ( X2 * F.a ) * G;
                    if ( FLX || J.w != 0. )
                    {
                        double const s = L * ( 1. / 6. );
                        P += ( s * ( 2.*a + b ) ) * ( W0 + t0 * dW ) + ( s * ( a + 2.*b ) ) * ( W0 + t1 * dW ) - X2 * Wb;
                    }
                    above[12] -= P;
                    c[N + 30] -= J.w * L * 0.5 * ( a + b );
                }
            }
            mark( at, J.mask, length * ( t1 - t0 ) );
            mark( at + 1, J.mask, length * ( t1 - t0 ) );
            if ( !left ) break;
            t0 = t1; x1 = x2;
            X.next( inX );
            Y.next( !inX );
        }
    }

    // f(p, q, vp, vq, c) for every plane c of axis A that cuts the face (min <= c < max): p where its outline goes up through c, q
    // where it comes down
    template <int A, class F>
    static MESH_INLINE void planes(Vec const (&P)[3], Vec const (&v)[3], F &&f)
    {
        int a = 0, b = 1, c = 2;
        bool even = true;
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        if ( P[b][A] > P[c][A] ) { std::swap( b, c ); even = !even; }
        if ( P[a][A] > P[b][A] ) { std::swap( a, b ); even = !even; }
        double const za = P[a][A], zb = P[b][A], zc = P[c][A];
        int k = int( std::ceil( za ) );
        if ( !( double( k ) < zc ) ) return;
        double const inv = 1. / ( zc - za ), invAB = zb > za ? 1. / ( zb - za ) : 0., invBC = zc > zb ? 1. / ( zc - zb ) : 0.;
        Vec const Pa = P[a], Pb = P[b], va = v[a], vb = v[b], D = P[c] - Pa, dv = v[c] - va;
        for (; double( k ) < zc; ++k)
        {
            double const z = double( k ), t = ( z - za ) * inv;
            Vec const l = Pa + t * D, vl = va + t * dv;
            bool const low = z < zb;
            double const s = low ? ( z - za ) * invAB : ( z - zb ) * invBC;
            Vec const from = low ? Pa : Pb, to = low ? Pb : P[c], vf = low ? va : vb, vt = low ? vb : v[c];
            Vec const u = from + s * ( to - from ), vu = vf + s * ( vt - vf );
            if ( even ) f( u, l, vu, vl, k );
            else f( l, u, vl, vu, k );
        }
    }

    // a face: its chords and level lines
    MESH_INLINE void face(Vec const (&P)[3], Vec const (&v)[3], Jump const &J, Slopes const &F)
    {
        Vec G[3] = {};
        if constexpr ( VEL ) for (int d = 0; d < 3; ++d) G[d] = Vec{ J.g[0], J.g[1], J.g[2], FOUR ? J.p[d] : 0. };
        planes<0>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c) { chordX( p, q, vp, vq, c - 1, J, F, G ); } );
        planes<2>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c) { level( p, q, vp, vq, c - 1, J, F, G[2] ); } );
        if constexpr ( FAC )
            planes<1>( P, v, [&](Vec const p, Vec const q, Vec const vp, Vec const vq, int const c) { chordY( p, q, vp, vq, c - 1, J, G[1] ); } );
    }

    // the face's slopes; false: it goes to Cut
    static MESH_INLINE bool slopes(Vec const (&P)[3], Vec const (&v)[3], Jump const &J, double const heavy, Slopes &F)
    {
        Vec const e = P[1] - P[0], f = P[2] - P[0];
        double const det = e[0] * f[1] - e[1] * f[0], n = e[2] * f[1] - f[2] * e[1];
        if ( !( std::fabs( n ) < STEEP * std::fabs( det ) ) ) return false;
        double const inv = 1. / det;
        F.a = n * inv;
        if ( std::fabs( J.r ) * ( 1. + std::fabs( F.a ) ) > heavy ) return false;
        // (the sweep's terms are as large as the density's change along the face, whatever its area)
        if constexpr ( ( S & SUM_LINEAR ) != 0 )
            if ( std::fabs( J.p[0] ) * ( std::fabs( e[0] ) + std::fabs( e[1] ) + std::fabs( f[0] ) + std::fabs( f[1] ) ) * ( 1. + std::fabs( F.a ) ) > heavy ) return false;
        if constexpr ( VEL ) F.b = ( f[1] * inv ) * ( v[1] - v[0] ) - ( e[1] * inv ) * ( v[2] - v[0] );
        return true;
    }

    // adds a face to one of its edges ('sign': the edge's direction in its outline)
    static MESH_INLINE void join(Edge &E, double const sign, Jump const &J, Slopes const &F)
    {
        double const r = sign * J.r, w = sign * J.w, a = F.a;
        E.m += Vec{ r, r * a, w, w * a };
        if constexpr ( VEL )
        {
            Vec const G = Vec{ sign * J.g[0], sign * J.g[1], sign * J.g[2], FOUR ? sign * J.p[2] : 0. }, Ga = a * G;
            E.G0 += G; E.G1 += Ga; E.G2 += a * Ga;
            if constexpr ( FLX ) E.B += Vec{ 0., 0., 0., r * F.b[2] };
            if ( J.w != 0. ) { E.B += w * F.b; E.AB += ( w * a ) * F.b; }
        }
        E.mask |= J.mask;
        E.open |= J.w != 0.;
    }

    // an edge through the grid. OPEN: a face with w != 0 around it; else its sums of r, w and G are 0 (each tetrahedron around it
    // gives two of its faces with opposite signs)
    template <bool OPEN>
    MESH_INLINE void edge(Vec const p, Vec const q, Vec const vp, Vec const vq, Edge const &E)
    {
        double const dy = q[1] - p[1], dx = q[0] - p[0], dz = q[2] - p[2], length = std::fabs( dx ) + std::fabs( dy ) + std::fabs( dz );
        Way X( p[0], q[0] ), Y( p[1], q[1] ), Z( p[2], q[2] );
        Vec V0 = {}, dV = {};
        double const Rr = OPEN ? E.m[0] : 0., Ra = E.m[1], Ww = OPEN ? E.m[2] : 0., Wa = OPEN ? E.m[3] : 0.;
        if constexpr ( OPEN && VEL )
        {
            Vec const d = vq - vp;
            V0 = Ww * vp; dV = Ww * d;
            if constexpr ( FLX )
            {
                Vec const only = { 0., 0., 0., Rr };
                V0 += only * vp[2]; dV += only * d[2];
            }
        }
        double t0 = 0.;
        for (int left = X.n + Y.n + Z.n; ; --left)
        {
            bool const inZ = Z.t < X.t && Z.t < Y.t, inX = !inZ && X.t < Y.t;
            double const t1 = left ? ( inZ ? Z.t : inX ? X.t : Y.t ) : 1.;
            int const K = Z.i;
            long const col = X.i * ny + Y.i, at = col * nz + K;
            double *const c = cells + at * N;
            touch( col, K, K );
            mark( at, E.mask, length * ( t1 - t0 ) );
            // two Gauss points: exact for the cubics here
            double const h = 0.5 * ( t1 - t0 ), tm = 0.5 * ( t0 + t1 ), W = dy * h, off = h * 0.57735026918962576451;
            double const g1 = tm - off, g2 = tm + off;
            double const xa = p[0] + g1 * dx - X.i, xb = p[0] + g2 * dx - X.i, ua = p[2] + g1 * dz - K, ub = p[2] + g2 * dz - K;
            double const xxa = xa * xa, xxb = xb * xb;
            double const XX = 0.5 * W * ( xxa + xxb );
            double X1 = 0., XU = 0.;
            if constexpr ( OPEN ) { X1 = W * ( xa + xb ); XU = W * ( xa * ua + xb * ub ); }
            if constexpr ( !VEL )
            {
                if constexpr ( OPEN )
                {
                    c[0] += Rr * XU - Ra * XX; c[1] += Rr * X1;
                    c[2] += Ww * XU - Wa * XX; c[3] += Ww * X1;
                }
                else c[0] -= Ra * XX;
            }
            else
            {
                Vec *const v = reinterpret_cast<Vec*>( c );
                double const XXU = 0.5 * W * ( xxa * ua + xxb * ub ), XXX = W * ( 1. / 3. ) * ( xxa * xa + xxb * xb );
                if constexpr ( OPEN )
                {
                    double const XUU = 0.5 * W * ( xa * ua * ua + xb * ub * ub );
                    double const T = W * ( xa * g1 + xb * g2 ), TU = W * ( xa * ua * g1 + xb * ub * g2 ), TX = 0.5 * W * ( xxa * g1 + xxb * g2 );
                    v[0] += Vec{ Rr * XU - Ra * XX, Rr * X1, Ww * XU - Wa * XX, Ww * X1 };
                    v[1] += ( Ww * XU - Wa * XX ) * vp + ( Ww * TU - Wa * TX ) * ( vq - vp ) - XXU * E.B + XXX * E.AB
                            - XUU * E.G0 + XXU * E.G1 - ( 0.5 * XXX ) * E.G2;
                    v[2] += X1 * V0 + T * dV - XX * E.B + XX * E.G1 - ( XU + ( K - 0.5 ) * X1 ) * E.G0;
                    v[3] += X1 * E.G0;
                }
                else
                {
                    c[0] -= Ra * XX;
                    v[1] += XXU * E.G1 - ( 0.5 * XXX ) * E.G2;
                    v[2] += XX * ( E.G1 - E.B );
                }
            }
            if ( !left ) break;
            t0 = t1;
            Z.next( inZ );
            X.next( inX );
            Y.next( !inZ && !inX );
        }
    }
};

} // namespace meshFaces

#endif
