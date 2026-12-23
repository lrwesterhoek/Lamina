/* The exact deposit of a BLOCK of tetrahedra that share their faces (a group of elements of dtfe/ps_lattice_run.cc): the
   same cell averages as exact_proj.h's, each face cut into the cells once instead of once for each of its two tetrahedra.

   Within a cell, a tetrahedron's integral of a function g is the sum over its four faces of the integral of g over the part
   of the cell BELOW the face, signed by the z component of its outward normal (the divergence theorem in z). So of a
   quantity that is constant or linear on every tetrahedron (the density, 1 for the volume, the velocity) a face needs only
   the JUMP of the coefficients across it, and of the face's part in a cell the moments
       A, int x, int y                         (for the whole cells below it in the column)
       int h, int x h, int y h, int h^2        (h = z_face - the cell's floor: for the cell itself).
   What the cells below get goes into one running sum down the column (flush()), so no cell is visited by a face above it.
   On a face between two tetrahedra of one stream (neither folded, or both) the volume does not jump, and the velocity,
   continuous across it, only in its slope: A, int h and int h^2 are enough there.

   Coordinates are in cells from the block's own corner: the planes are integers, and no large numbers cancel. What does
   cancel is a tetrahedron's density times the areas of its four faces, to ~1e-16 of its mass over its thickness in cells:
   the caller keeps the thinnest ones out (coefficients 0, deposited one by one), so what is left over in the cells below
   is some 1e-8 of a tetrahedron's mass at the very most, and 1e-13 for an ordinary one. */

#ifndef EXACT_FACES_HEADER
#define EXACT_FACES_HEADER

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace exactFaces {

// which sums a block keeps: density and volume; the velocity's too; its gradient's too
enum Sums { SUM_DENSITY, SUM_VELOCITY, SUM_GRADIENT };

// a tetrahedron's coefficients, all times its orientation: density, 1, the velocity a + x Gx + y Gy + z Gz (a, Gx, Gy, Gz)
enum { NQ = 14 };
struct Coef { double q[NQ]; };

struct Point { double x[3], v[3]; int c[3]; };     // position in cells from the block's corner, the velocity, the cell

// a convex polygon (a face or a part of it). A plane adds one vertex at most; the room is for rounding's sake
struct Poly { int n; double u[3][24]; };

// 'in' cut by the plane u[a] = c. An edge's crossing is always worked out from its lower to its upper end, so the two faces
// on an edge get the same point
inline void split(Poly const &in, int const a, double const c, Poly &lo, Poly &hi)
{
    int nl = 0, nh = 0, p = in.n - 1;
    int const b = a == 2 ? 0 : a + 1, d = a == 0 ? 2 : a - 1;
    double const *const ua = in.u[a], *const ub = in.u[b], *const ud = in.u[d];
    bool pl = ua[p] < c;
    for (int i = 0; i < in.n; p = i++)
    {
        bool const il = ua[i] < c;
        if ( il != pl )
        {
            int const s = il ? i : p, e = il ? p : i;          // s below the plane, e on or above it
            double const t = ( c - ua[s] ) / ( ua[e] - ua[s] );
            double const wb = ub[s] + t * ( ub[e] - ub[s] ), wd = ud[s] + t * ( ud[e] - ud[s] );
            lo.u[a][nl] = c; lo.u[b][nl] = wb; lo.u[d][nl] = wd; ++nl;
            hi.u[a][nh] = c; hi.u[b][nh] = wb; hi.u[d][nh] = wd; ++nh;
        }
        if ( il ) { lo.u[a][nl] = ua[i]; lo.u[b][nl] = ub[i]; lo.u[d][nl] = ud[i]; ++nl; }
        else      { hi.u[a][nh] = ua[i]; hi.u[b][nh] = ub[i]; hi.u[d][nh] = ud[i]; ++nh; }
        pl = il;
    }
    lo.n = nl; hi.n = nh;
}

// a cell's sums: density [0], volume [1] and what each adds to every cell below it ([2], [3]); the velocity [4..6], its
// steps [7..9] and their slope in z [10..12]; its gradient [13..21] and its steps [22..30]
constexpr int nSums(Sums const S) { return S == SUM_DENSITY ? 4 : S == SUM_VELOCITY ? 13 : 31; }

struct Block
{
    int n[3] = { 0, 0, 0 };       // its cells
    int kBot = 0, kTop = 0;       // the cells wanted in z [kBot, kTop]; what lies above goes into the slot kTop + 1
    std::vector<double> sum;      // [i][j][k][nSums]
    std::vector<int> lo, hi;      // the cells touched in each column (lo > hi: none)
    std::vector<int> li, lj, lk;  // each cell's place in the grid (-1: not wanted)

    // room for the block's cells, all zero (flush() leaves them so)
    void shape(int const nx, int const ny, int const nz, Sums const S)
    {
        n[0] = nx; n[1] = ny; n[2] = nz;
        size_t const cols = size_t(nx) * size_t(ny), all = cols * size_t(nz) * nSums( S );
        if ( sum.size() < all ) sum.assign( all, 0. );        // (assign: no more than asked for)
        if ( lo.size() < cols ) { lo.assign( cols, 1 << 30 ); hi.assign( cols, -1 ); }
        li.resize( nx ); lj.resize( ny ); lk.resize( nz );
    }
};

// The part of a face inside cell k of a column (or above the last one wanted) into the cell's sums s, for the coefficients'
// jump C. INNER: a face inside one stream, C = the density's jump and the velocity slope's in z (its jump is C (z - z_face))
template <Sums S, bool INNER>
inline void part(Poly const &P, int const k, double const *const C, double const *const G, double *const s)
{
    bool const VEL = S != SUM_DENSITY, FULL = VEL && !INNER;
    double const *const x = P.u[0], *const y = P.u[1], *const z = P.u[2];
    double const x0 = x[0], y0 = y[0], h0 = z[0] - k;
    double A = 0., Sx = 0., Sy = 0., H = 0., XH = 0., YH = 0., HH = 0.;
    double xa = x[1] - x0, ya = y[1] - y0, ha = z[1] - k;
    for (int i = 2; i < P.n; ++i)
    {
        double const xb = x[i] - x0, yb = y[i] - y0, hb = z[i] - k;
        double const D = xa * yb - xb * ya, h = h0 + ha + hb;           // twice the triangle's area
        A += D; H += D * h;
        if ( VEL ) HH += D * ( h * h + h0 * h0 + ha * ha + hb * hb );
        if ( FULL )
        {   // (from the first vertex: moved to the corner below)
            double const X = xa + xb, Y = ya + yb;
            Sx += D * X; Sy += D * Y;
            XH += D * ( X * h + xa * ha + xb * hb );
            YH += D * ( Y * h + ya * ha + yb * hb );
        }
        xa = xb; ya = yb; ha = hb;
    }
    A *= 0.5; H *= 1. / 6.; HH *= 1. / 24.;
    s[0] += C[0] * H; s[2] += C[0] * A;
    if ( !INNER ) { s[1] += C[1] * H; s[3] += C[1] * A; }
    if ( VEL && INNER )
    {
        double const below = H + k * A;                                 // int z
        for (int j = 0; j < 3; ++j)
        {
            s[4+j]  -= C[1+j] * ( 0.5 * HH );
            s[7+j]  -= C[1+j] * below;
            s[10+j] += C[1+j] * A;
        }
    }
    if ( FULL )
    {
        Sx = Sx * ( 1. / 6. ) + x0 * A; Sy = Sy * ( 1. / 6. ) + y0 * A;
        XH = XH * ( 1. / 24. ) + x0 * H; YH = YH * ( 1. / 24. ) + y0 * H;
        double const ZH = k * H + 0.5 * HH;
        for (int j = 0; j < 3; ++j)
        {
            s[4+j]  += C[2+j] * H + C[5+j] * XH + C[8+j] * YH + C[11+j] * ZH;
            s[7+j]  += C[2+j] * A + C[5+j] * Sx + C[8+j] * Sy;
            s[10+j] += C[11+j] * A;
        }
    }
    if ( S == SUM_GRADIENT ) for (int q = 0; q < 9; ++q) { s[13+q] += G[q] * H; s[22+q] += G[q] * A; }
}

// a face's part in one column of cells, cut at their floors from below
template <Sums S, bool INNER>
inline void column(Block &B, int const i, int const j, Poly &P, double const *const C, double const *const G)
{
    double zmn = P.u[2][0], zmx = zmn;
    for (int v = 1; v < P.n; ++v) { zmn = std::min( zmn, P.u[2][v] ); zmx = std::max( zmx, P.u[2][v] ); }
    int k = std::max( 0, int( zmn ) );
    int const kEnd = std::min( B.n[2] - 1, int( zmx ) );
    size_t const col = size_t(i) * B.n[1] + j;
    if ( kEnd < B.kBot )
    {   // (no cell wanted is below it, but those above it may be in the block: flush() has to come down to them)
        B.lo[col] = B.kBot; B.hi[col] = std::max( B.hi[col], B.kBot );
        return;
    }
    double *const s = &B.sum[ col * B.n[2] * nSums( S ) ];
    Poly Q[2], *in = &P, *hi = &Q[0], low;
    int spare = 1;
    if ( k < B.kBot ) { split( *in, 2, double( B.kBot ), low, *hi ); in = hi; hi = &Q[ spare ]; spare ^= 1; k = B.kBot; }
    if ( k > B.kTop ) k = B.kTop + 1;
    int const last = std::min( kEnd, B.kTop + 1 );
    B.lo[col] = std::min( B.lo[col], k ); B.hi[col] = std::max( B.hi[col], last );
    for (; k < last; ++k)
    {
        split( *in, 2, double( k + 1 ), low, *hi );
        if ( low.n >= 3 ) part<S, INNER>( low, k, C, G, s + k * nSums( S ) );
        in = hi; hi = &Q[ spare ]; spare ^= 1;
    }
    if ( in->n >= 3 ) part<S, INNER>( *in, last, C, G, s + last * nSums( S ) );
}

// a face's part in one x layer of cells, cut into its columns
template <Sums S, bool INNER>
inline void strip(Block &B, int const i, Poly &P, double const *const C, double const *const G)
{
    double ymn = P.u[1][0], ymx = ymn;
    for (int v = 1; v < P.n; ++v) { ymn = std::min( ymn, P.u[1][v] ); ymx = std::max( ymx, P.u[1][v] ); }
    int j = std::max( 0, int( ymn ) );
    int const last = std::min( B.n[1] - 1, int( ymx ) );
    Poly Q[2], *in = &P, *hi = &Q[0], low;
    int spare = 1;
    for (; j < last; ++j)
    {
        split( *in, 1, double( j + 1 ), low, *hi );
        if ( low.n >= 3 && B.lj[j] >= 0 ) column<S, INNER>( B, i, j, low, C, G );
        in = hi; hi = &Q[ spare ]; spare ^= 1;
    }
    if ( in->n >= 3 && B.lj[last] >= 0 ) column<S, INNER>( B, i, last, *in, C, G );
}

// one face (its vertices in the order in which its two tetrahedra have them), C the jump of the coefficients across it (as
// part() takes it), G the velocity gradient's
template <Sums S, bool INNER>
inline void face(Block &B, Point const &a, Point const &b, Point const &c, double const *const C, double const *const G)
{
    if ( ( b.x[0] - a.x[0] ) * ( c.x[1] - a.x[1] ) - ( c.x[0] - a.x[0] ) * ( b.x[1] - a.x[1] ) == 0. ) return;   // along z
    Poly P;
    P.n = 3;
    for (int d = 0; d < 3; ++d) { P.u[d][0] = a.x[d]; P.u[d][1] = b.x[d]; P.u[d][2] = c.x[d]; }
    int i = std::min( a.c[0], std::min( b.c[0], c.c[0] ) );
    int const last = std::max( a.c[0], std::max( b.c[0], c.c[0] ) );
    Poly Q[2], *in = &P, *hi = &Q[0], low;
    int spare = 1;
    for (; i < last; ++i)
    {
        split( *in, 0, double( i + 1 ), low, *hi );
        if ( low.n >= 3 && B.li[i] >= 0 ) strip<S, INNER>( B, i, low, C, G );
        in = hi; hi = &Q[ spare ]; spare ^= 1;
    }
    if ( in->n >= 3 && B.li[last] >= 0 ) strip<S, INNER>( B, last, *in, C, G );
}

// the block's wanted cells to put(place x, y, z, density, volume, volume x velocity [3], volume x its gradient [9]), the sums
// from the top of each column down; the block's own back to zero
template <Sums S, class Put>
inline void flush(Block &B, Put &&put)
{
    bool const VEL = S != SUM_DENSITY;
    int const NS = nSums( S );
    for (int i = 0; i < B.n[0]; ++i)
        for (int j = 0; j < B.n[1]; ++j)
        {
            size_t const col = size_t(i) * B.n[1] + j;
            int const kl = B.lo[col], kh = B.hi[col];
            if ( kl > kh ) continue;
            B.lo[col] = 1 << 30; B.hi[col] = -1;
            double *const s = &B.sum[ col * B.n[2] * NS ];
            double D = 0., W = 0., U[6] = { 0., 0., 0., 0., 0., 0. }, T[9] = { 0., 0., 0., 0., 0., 0., 0., 0., 0. };
            for (int k = kh; k >= kl; --k)
            {
                double *const c = s + k * NS;
                if ( k <= B.kTop && B.lk[k] >= 0 )
                {
                    double v[3] = { 0., 0., 0. }, g[9] = { 0., 0., 0., 0., 0., 0., 0., 0., 0. };
                    if ( VEL ) for (int d = 0; d < 3; ++d) v[d] = c[4+d] + U[d] + ( k + 0.5 ) * U[3+d];
                    if ( S == SUM_GRADIENT ) for (int q = 0; q < 9; ++q) g[q] = c[13+q] + T[q];
                    put( B.li[i], B.lj[j], B.lk[k], c[0] + D, c[1] + W, v, g );
                }
                D += c[2]; W += c[3];
                if ( VEL ) for (int q = 0; q < 6; ++q) U[q] += c[7+q];
                if ( S == SUM_GRADIENT ) for (int q = 0; q < 9; ++q) T[q] += c[22+q];
                for (int q = 0; q < NS; ++q) c[q] = 0.;
            }
        }
}

} // namespace exactFaces

#endif
