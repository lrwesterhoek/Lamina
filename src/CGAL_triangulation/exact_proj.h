/* The CPU exact deposit's cell volumes and moments without 3D clipping (the default; LAMINA_TEST_EXACT_R3D=1: r3d, exact_sweep.h).
   For the column R x (-inf, c] over a cell's xy rectangle R, the divergence theorem with F = (0, 0, z - c) gives
       vol( T ∩ R x (-inf, c] ) = sum over T's outward faces f of the integral over proj(f) ∩ R ∩ {z_f <= c} of (z_f - c) dx dy
   with the projection's signed area (n_z dA): the column's walls are vertical (n_z = 0) and its cap z = c has z - c = 0.
   Each face is a triangle in the xy plane with z linear on it, so the work is 2D: a face clipped to the cell's x strip,
   then to its y column (<= 7 vertices), then by z <= c, and a triangle fan. A cell's volume is V(z_hi) - V(z_lo).
   The column's polygons sit in a frame at the cell's corner (x, y) and the integrand is z - c, so no product of large
   coordinates enters: the volumes agree with r3d run in the cell's own frame to ~1e-14 of a cell (r3d in the
   tetrahedron's frame, exact_sweep.h, forms triple products of positions up to the tetrahedron's extent: ~1e-12),
   about 3-5x faster per piece (2-3x with the order-2 moments, sweepMoments). Adjacent cells share their planes (edge(axis, i + 1) is the next cell's lower plane):
   a column's volumes telescope to its total, and a --grid-window run forms every cell's volume as the full run does. */

#ifndef EXACT_PROJ_HEADER
#define EXACT_PROJ_HEADER

#include <cmath>
#include <cstdlib>

#include "../env_knobs.h"

namespace exactProj {

// a convex polygon in the xy plane with z linear on it (a face, or its part in a strip or column)
struct Poly { int n = 0; double x[9], y[9], z[9]; };

// out = in with x (axis 0) or y (axis 1) >= c (up) or <= c; fewer than 3 vertices left: empty
inline void clip( Poly const &in, Poly &out, int const axis, double const c, bool const up )
{
    out.n = 0;
    int const n = in.n;
    if ( n == 0 ) return;
    double const *const u = axis ? in.y : in.x;
    for (int i = 0; i < n; ++i)
    {
        int const j = i + 1 < n ? i + 1 : 0;
        double const ua = u[i], ub = u[j];
        bool const ia = up ? ua >= c : ua <= c, ib = up ? ub >= c : ub <= c;
        if ( ia ) { out.x[out.n] = in.x[i]; out.y[out.n] = in.y[i]; out.z[out.n] = in.z[i]; ++out.n; }
        if ( ia != ib )
        {
            double const t = ( c - ua ) / ( ub - ua );
            out.x[out.n] = in.x[i] + t * ( in.x[j] - in.x[i] );
            out.y[out.n] = in.y[i] + t * ( in.y[j] - in.y[i] );
            out.z[out.n] = in.z[i] + t * ( in.z[j] - in.z[i] );
            if ( axis ) out.y[out.n] = c; else out.x[out.n] = c;
            ++out.n;
        }
    }
    if ( out.n < 3 ) out.n = 0;
}

// a face's part in one column, x and y from the cell's corner; its z range, signed area A and integral S of z
struct ColPoly { int n; double x[9], y[9], z[9]; double zlo, zhi, A, S; };

inline void prepare( Poly const &q, double const x0, double const y0, ColPoly &c )
{
    c.n = q.n;
    double lo = q.z[0], hi = q.z[0];
    for (int i = 0; i < q.n; ++i)
    {
        c.x[i] = q.x[i] - x0; c.y[i] = q.y[i] - y0; c.z[i] = q.z[i];
        if ( q.z[i] < lo ) lo = q.z[i];
        if ( q.z[i] > hi ) hi = q.z[i];
    }
    double a = 0., s = 0.;
    for (int i = 1; i + 1 < c.n; ++i)
    {
        double const at = ( c.x[i] - c.x[0] ) * ( c.y[i+1] - c.y[0] ) - ( c.x[i+1] - c.x[0] ) * ( c.y[i] - c.y[0] );
        a += at;
        s += at * ( c.z[0] + c.z[i] + c.z[i+1] );
    }
    c.zlo = lo; c.zhi = hi; c.A = 0.5 * a; c.S = s / 6.;
}

// the sum over a column's polygons of the integral of (z - c) over their parts with z <= c
inline double below( ColPoly const *P, int const np, double const c )
{
    double v = 0.;
    for (int p = 0; p < np; ++p)
    {
        ColPoly const &q = P[p];
        if ( q.zhi <= c ) { v += q.S - c * q.A; continue; }
        if ( q.zlo >= c ) continue;
        double px[10], py[10], pz[10];
        int k = 0;
        for (int i = 0; i < q.n; ++i)
        {
            int const j = i + 1 < q.n ? i + 1 : 0;
            double const za = q.z[i], zb = q.z[j];
            bool const ia = za <= c, ib = zb <= c;
            if ( ia ) { px[k] = q.x[i]; py[k] = q.y[i]; pz[k] = za - c; ++k; }
            if ( ia != ib )
            {
                double const t = ( c - za ) / ( zb - za );
                px[k] = q.x[i] + t * ( q.x[j] - q.x[i] );
                py[k] = q.y[i] + t * ( q.y[j] - q.y[i] );
                pz[k] = 0.;
                ++k;
            }
        }
        double s = 0.;
        for (int i = 1; i + 1 < k; ++i)
            s += ( ( px[i] - px[0] ) * ( py[i+1] - py[0] ) - ( px[i+1] - px[0] ) * ( py[i] - py[0] ) ) * ( pz[0] + pz[i] + pz[i+1] );
        v += s / 6.;
    }
    return v;
}

// beyondLo / beyondHi of exact_sweep.h: the extent [mn, mx] has nothing in the cell [lo, hi]
inline bool beyondLo( double const mn, double const mx, double const lo ) { return mn < lo && mx <= lo; }
inline bool beyondHi( double const mn, double const mx, double const hi ) { return mn >= hi && mx > hi; }

// The tetrahedron's part within the sweep's z planes (a --grid-window run's slab: [edge(2, cLo[2]), edge(2, cHi[2])]) seen
// from above: a column whose rectangle misses it has its whole z range beyond the slab, so the sweep would visit none of
// its cells. A thin window (a stack's run) holds a few cells of a tetrahedron's columns: without this every column of the
// tetrahedron is clipped and prepared for nothing. The slab is widened by eta (1e-6 of a cell, and 1e-12 of the
// tetrahedron's extent), and so is the footprint: far beyond the rounding of the column polygons, so every column the sweep
// would visit is kept, its polygons, planes and volumes formed as before (the pieces are the same to the bit).
// The footprint is the convex hull of the tetrahedron's vertices in the slab and its edges' crossings of the two planes
// (at most 8 points); each x strip asks for its y range (the hull clipped to the strip). A tetrahedron within the slab
// (a full run's: cLo, cHi from its own bbox) skips nothing, and nor does one whose bbox spans fewer than kMinColumns
// columns: there the hull costs more than the columns it could skip (measured on an M1 Max: 1-2-cell tetrahedra 24-31%
// slower in a 1-cell window without this gate, neutral with it).
struct SlabFoot
{
    static constexpr long kMinColumns = 6;                 // x strips times y columns of the bbox, below which: off
    // LAMINA_TEST_EXACT_NO_FOOTPRINT=1: never on (tests/ps_exact_proj_check.sh J7: the same bytes either way)
    static bool disabled() { static bool const v = Env::flag("LAMINA_TEST_EXACT_NO_FOOTPRINT"); return v; }
    bool on = false;
    double eta = 0., x0 = 0., x1 = 0., y0 = 0., y1 = 0.;   // the footprint's bbox, widened by eta
    int nh = 0;                                            // its hull (counter-clockwise; fewer than 3: the bbox alone)
    double hx[8], hy[8];
    bool empty = false;                                    // the tetrahedron misses the widened slab

    template <class Edge>
    void init( double const (&p)[4][3], int const cLo[3], int const cHi[3], Edge &&edge )
    {
        if ( long( cHi[0] - cLo[0] ) * long( cHi[1] - cLo[1] ) < kMinColumns ) return;   // too few columns to skip
        if ( disabled() ) return;
        double zmn = p[0][2], zmx = p[0][2], ext = 0.;
        for (int v = 0; v < 4; ++v)
        {
            if ( p[v][2] < zmn ) zmn = p[v][2];
            if ( p[v][2] > zmx ) zmx = p[v][2];
            for (int d = 0; d < 3; ++d) { double const a = p[v][d] < 0. ? -p[v][d] : p[v][d]; if ( a > ext ) ext = a; }
        }
        double const lo = edge( 2, cLo[2] ), hi = edge( 2, cHi[2] );
        double const h = cHi[2] > cLo[2] ? ( hi - lo ) / double( cHi[2] - cLo[2] ) : 0.;
        eta = 1e-6 * ( h < 0. ? -h : h ) + 1e-12 * ext;
        double const s0 = lo - eta, s1 = hi + eta;
        if ( zmn >= s0 && zmx <= s1 ) return;   // within the slab
        on = true;
        double px[16], py[16];
        int np = 0;
        for (int v = 0; v < 4; ++v)
            if ( p[v][2] >= s0 && p[v][2] <= s1 ) { px[np] = p[v][0]; py[np] = p[v][1]; ++np; }
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
            {
                double const za = p[a][2], zb = p[b][2];
                for (int k = 0; k < 2; ++k)
                {
                    double const c = k ? s1 : s0;
                    if ( ( za < c && zb > c ) || ( za > c && zb < c ) )
                    {
                        double const t = ( c - za ) / ( zb - za );
                        px[np] = p[a][0] + t * ( p[b][0] - p[a][0] );
                        py[np] = p[a][1] + t * ( p[b][1] - p[a][1] );
                        ++np;
                    }
                }
            }
        if ( np == 0 ) { empty = true; return; }
        x0 = x1 = px[0]; y0 = y1 = py[0];
        for (int i = 1; i < np; ++i)
        {
            if ( px[i] < x0 ) x0 = px[i];
            if ( px[i] > x1 ) x1 = px[i];
            if ( py[i] < y0 ) y0 = py[i];
            if ( py[i] > y1 ) y1 = py[i];
        }
        x0 -= eta; x1 += eta; y0 -= eta; y1 += eta;
        // the hull (monotone chain); collinear and repeated points dropped
        int ord[16];
        for (int i = 0; i < np; ++i) ord[i] = i;
        for (int i = 1; i < np; ++i)          // insertion sort by x, then y
        {
            int const o = ord[i];
            int j = i;
            while ( j > 0 && ( px[ord[j-1]] > px[o] || ( px[ord[j-1]] == px[o] && py[ord[j-1]] > py[o] ) ) ) { ord[j] = ord[j-1]; --j; }
            ord[j] = o;
        }
        auto turn = [&](int const o, int const a, int const c)
        { return ( px[a] - px[o] ) * ( py[c] - py[o] ) - ( py[a] - py[o] ) * ( px[c] - px[o] ); };
        int H[34], k = 0;
        for (int i = 0; i < np; ++i) { while ( k >= 2 && turn( H[k-2], H[k-1], ord[i] ) <= 0. ) --k; H[k++] = ord[i]; }
        for (int i = np - 2, t = k + 1; i >= 0; --i) { while ( k >= t && turn( H[k-2], H[k-1], ord[i] ) <= 0. ) --k; H[k++] = ord[i]; }
        if ( k > 1 ) --k;
        if ( k < 3 || k > 8 ) return;
        nh = k;
        for (int i = 0; i < k; ++i) { hx[i] = px[H[i]]; hy[i] = py[H[i]]; }
    }

    // a strip [xl, xh] that misses the footprint (x0, x1 widened already)
    bool stripBefore( double const xh ) const { return on && xh < x0; }
    bool stripAfter( double const xl ) const { return on && xl > x1; }

    // the footprint's y range in the strip [xl, xh] (widened by eta): the hull clipped to the widened strip
    void yRange( double const xl, double const xh, double &lo, double &hi ) const
    {
        if ( !on ) { lo = -HUGE_VAL; hi = HUGE_VAL; return; }
        lo = y0; hi = y1;
        if ( nh < 3 ) return;
        double ax[12], ay[12], by[12];
        int na = 0, nb = 0;
        double const c0 = xl - eta, c1 = xh + eta;
        for (int i = 0; i < nh; ++i)                      // x >= c0
        {
            int const j = i + 1 < nh ? i + 1 : 0;
            bool const ia = hx[i] >= c0, ib = hx[j] >= c0;
            if ( ia ) { ax[na] = hx[i]; ay[na] = hy[i]; ++na; }
            if ( ia != ib )
            {
                double const t = ( c0 - hx[i] ) / ( hx[j] - hx[i] );
                ax[na] = c0; ay[na] = hy[i] + t * ( hy[j] - hy[i] ); ++na;
            }
        }
        for (int i = 0; i < na; ++i)                      // x <= c1
        {
            int const j = i + 1 < na ? i + 1 : 0;
            bool const ia = ax[i] <= c1, ib = ax[j] <= c1;
            if ( ia ) by[nb++] = ay[i];
            if ( ia != ib )
            {
                double const t = ( c1 - ax[i] ) / ( ax[j] - ax[i] );
                by[nb++] = ay[i] + t * ( ay[j] - ay[i] );
            }
        }
        if ( nb == 0 ) return;                            // (rounding at the bbox's edge: keep the bbox's range)
        double l = by[0], h = by[0];
        for (int i = 1; i < nb; ++i) { if ( by[i] < l ) l = by[i]; if ( by[i] > h ) h = by[i]; }
        lo = l - eta; hi = h + eta;
    }
};

// Every cell of the window [cLo, cHi) that the tetrahedron p (vertices in its own frame, POSITIVELY oriented) reaches,
// in gi-gj-gk order, with its volume (rounding can leave a grazed cell's at or below 0: the caller drops those).
// edge(axis, i) is cell i's lower plane in p's frame (cell i is [edge(i), edge(i + 1)]); local(axis, i) the grid
// position, < 0 to skip (asked before any clipping); visit(idx, loc, volume).
template <class Edge, class Local, class Visit>
inline void sweep( double const (&p)[4][3], int const cLo[3], int const cHi[3], Edge &&edge, Local &&local, Visit &&visit )
{
    static int const FACE[4][3] = { {1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1} };   // outward for a positive tetrahedron
    Poly tri[4];
    int nt = 0;
    for (int f = 0; f < 4; ++f)
    {
        Poly &t = tri[nt];
        t.n = 3;
        for (int v = 0; v < 3; ++v) { int const q = FACE[f][v]; t.x[v] = p[q][0]; t.y[v] = p[q][1]; t.z[v] = p[q][2]; }
        double const a = ( t.x[1] - t.x[0] ) * ( t.y[2] - t.y[0] ) - ( t.x[2] - t.x[0] ) * ( t.y[1] - t.y[0] );
        if ( a == 0. ) continue;                  // a vertical face: n_z = 0, nothing to integrate
        ++nt;
    }
    if ( nt == 0 ) return;
    double xmn = p[0][0], xmx = p[0][0];
    for (int v = 1; v < 4; ++v) { if ( p[v][0] < xmn ) xmn = p[v][0]; if ( p[v][0] > xmx ) xmx = p[v][0]; }
    SlabFoot foot;
    foot.init( p, cLo, cHi, edge );
    if ( foot.empty ) return;
    Poly strip[4], tmp, cpoly;
    ColPoly col[4];
    int idx[3];
    long loc[3];
    for (idx[0] = cLo[0]; idx[0] < cHi[0]; ++idx[0])
    {
        double const xl = edge( 0, idx[0] ), xh = edge( 0, idx[0] + 1 );
        if ( beyondLo( xmn, xmx, xl ) ) break;
        if ( beyondHi( xmn, xmx, xh ) ) continue;
        if ( foot.stripBefore( xh ) ) continue;
        if ( foot.stripAfter( xl ) ) break;
        if ( (loc[0] = local( 0, idx[0] )) < 0 ) continue;
        int ns = 0;
        double ymn = 0., ymx = 0.;
        for (int f = 0; f < nt; ++f)
        {
            clip( tri[f], tmp, 0, xl, true );
            clip( tmp, strip[ns], 0, xh, false );
            Poly const &s = strip[ns];
            if ( s.n == 0 ) continue;
            if ( ns == 0 ) ymn = ymx = s.y[0];
            for (int i = 0; i < s.n; ++i) { if ( s.y[i] < ymn ) ymn = s.y[i]; if ( s.y[i] > ymx ) ymx = s.y[i]; }
            ++ns;
        }
        if ( ns == 0 ) continue;
        double fy0, fy1;                  // the footprint's y range in this strip
        foot.yRange( xl, xh, fy0, fy1 );
        for (idx[1] = cLo[1]; idx[1] < cHi[1]; ++idx[1])
        {
            double const yl = edge( 1, idx[1] ), yh = edge( 1, idx[1] + 1 );
            if ( beyondLo( ymn, ymx, yl ) ) break;
            if ( beyondHi( ymn, ymx, yh ) ) continue;
            if ( yh < fy0 ) continue;
            if ( yl > fy1 ) break;
            if ( (loc[1] = local( 1, idx[1] )) < 0 ) continue;
            int nc = 0;
            double zmn = 0., zmx = 0.;
            for (int s = 0; s < ns; ++s)
            {
                clip( strip[s], tmp, 1, yl, true );
                clip( tmp, cpoly, 1, yh, false );
                if ( cpoly.n == 0 ) continue;
                prepare( cpoly, xl, yl, col[nc] );
                if ( nc == 0 ) { zmn = col[0].zlo; zmx = col[0].zhi; }
                if ( col[nc].zlo < zmn ) zmn = col[nc].zlo;
                if ( col[nc].zhi > zmx ) zmx = col[nc].zhi;
                ++nc;
            }
            if ( nc == 0 ) continue;
            // the column's whole volume, and V(c) at a cell plane: 0 below the column, the total above it (a rule of c
            // alone, so a window run that starts mid-column forms its first cell's lower V as the full run does)
            double total = 0.;
            for (int s = 0; s < nc; ++s) total += col[s].S - zmx * col[s].A;
            auto vAt = [&](double const c) -> double
            { return c >= zmx ? total : c <= zmn ? 0. : below( col, nc, c ); };
            int nextIdx = cLo[2] - 1;          // the cell whose lower V is vPrev
            double vPrev = 0.;
            for (idx[2] = cLo[2]; idx[2] < cHi[2]; ++idx[2])
            {
                double const zl = edge( 2, idx[2] ), zh = edge( 2, idx[2] + 1 );
                if ( beyondLo( zmn, zmx, zl ) ) break;
                if ( beyondHi( zmn, zmx, zh ) ) continue;
                if ( (loc[2] = local( 2, idx[2] )) < 0 ) continue;
                double const vLo = nextIdx == idx[2] ? vPrev : vAt( zl );
                double const vHi = vAt( zh );
                visit( idx, loc, vHi - vLo );
                vPrev = vHi;
                nextIdx = idx[2] + 1;
            }
        }
    }
}

// ---- the moments (r3d's order-1/2 layout: 1, x, y, z, xx, xy, xz, yy, yz, zz) by the same construction
// For g = x^a y^b z^k, F = (0, 0, x^a y^b (z^(k+1) - c^(k+1)) / (k + 1)) has div F = g and vanishes on the cap z = c, so
// the moments of T ∩ R x (-inf, c] are integrals over the faces' column parts below c of polynomials (degree <= 3) in x, y
// and w = z - c, all linear on a face: products of linear functions, integrated exactly over each triangle of a fan
// (the integral of f g h over a triangle of area A is A/60 (FGH + (fg)H + (gh)F + (fh)G + 2 fgh), sums over its corners).
// The column's polygons sit in a frame at (the cell's x and y corner, the column's lowest z): a piece's moments are formed
// there, as differences of two such integrals, and moved to the tetrahedron's frame at the end. The piece's volume is
// sweep()'s (below() on the same polygons, before the shift), so it, and whether the piece is dropped, does not depend on
// the moment order the fields ask for.

// adds the moments of the parts below cz of one polygon to M (NM = 4 or 10): x, y as sweep()'s, z less zmn (the column
// frame, cz in it)
template <int NM>
inline void momentsBelow( ColPoly const &q, double const zmn, double const cz, double *M )
{
    double px[10], py[10], pw[10];
    int k = 0;
    if ( q.zhi - zmn <= cz )
        for (int i = 0; i < q.n; ++i) { px[k] = q.x[i]; py[k] = q.y[i]; pw[k] = ( q.z[i] - zmn ) - cz; ++k; }
    else
        for (int i = 0; i < q.n; ++i)
        {
            int const j = i + 1 < q.n ? i + 1 : 0;
            double const za = q.z[i] - zmn, zb = q.z[j] - zmn;
            bool const ia = za <= cz, ib = zb <= cz;
            if ( ia ) { px[k] = q.x[i]; py[k] = q.y[i]; pw[k] = za - cz; ++k; }
            if ( ia != ib )
            {
                double const t = ( cz - za ) / ( zb - za );
                px[k] = q.x[i] + t * ( q.x[j] - q.x[i] );
                py[k] = q.y[i] + t * ( q.y[j] - q.y[i] );
                pw[k] = 0.;
                ++k;
            }
        }
    // the integrals over the part of w, x w, y w, w^2 (and for order 2 x^2 w, x y w, x w^2, y^2 w, y w^2, w^3)
    double Iw = 0., Ixw = 0., Iyw = 0., Iww = 0., Ixxw = 0., Ixyw = 0., Ixww = 0., Iyyw = 0., Iyww = 0., Iwww = 0.;
    for (int i = 1; i + 1 < k; ++i)
    {
        int const t[3] = { 0, i, i + 1 };
        double const D = ( px[i] - px[0] ) * ( py[i+1] - py[0] ) - ( px[i+1] - px[0] ) * ( py[i] - py[0] );   // 2 A
        double X = 0., Y = 0., W = 0., Sxw = 0., Syw = 0., Sww = 0.;
        double Sxx = 0., Sxy = 0., Syy = 0., Sxxw = 0., Sxyw = 0., Sxww = 0., Syyw = 0., Syww = 0., Swww = 0.;
        for (int v = 0; v < 3; ++v)
        {
            double const x = px[t[v]], y = py[t[v]], w = pw[t[v]];
            X += x; Y += y; W += w;
            Sxw += x * w; Syw += y * w; Sww += w * w;
            if ( NM == 10 )
            {
                Sxx += x * x; Sxy += x * y; Syy += y * y;
                Sxxw += x * x * w; Sxyw += x * y * w; Sxww += x * w * w; Syyw += y * y * w; Syww += y * w * w; Swww += w * w * w;
            }
        }
        Iw  += D * ( 20. * W );                                   // all over 120: A/3 = 2A * 20/120
        Ixw += D * ( 5. * ( X * W + Sxw ) );                      // A/12
        Iyw += D * ( 5. * ( Y * W + Syw ) );
        Iww += D * ( 5. * ( W * W + Sww ) );
        if ( NM == 10 )
        {                                                         // A/60
            Ixxw += D * ( X * X * W + Sxx * W + 2. * X * Sxw + 2. * Sxxw );
            Ixyw += D * ( X * Y * W + Sxy * W + X * Syw + Y * Sxw + 2. * Sxyw );
            Ixww += D * ( X * W * W + 2. * W * Sxw + X * Sww + 2. * Sxww );
            Iyyw += D * ( Y * Y * W + Syy * W + 2. * Y * Syw + 2. * Syyw );
            Iyww += D * ( Y * W * W + 2. * W * Syw + Y * Sww + 2. * Syww );
            Iwww += D * ( W * W * W + 3. * W * Sww + 2. * Swww );
        }
    }
    double const f = 1. / 120.;
    Iw *= f; Ixw *= f; Iyw *= f; Iww *= f;
    // x^a y^b (z^(k+1) - c^(k+1)) / (k+1) in w = z - c: k = 0: w; k = 1: w^2/2 + c w; k = 2: w^3/3 + c w^2 + c^2 w
    M[0] += Iw;
    M[1] += Ixw;
    M[2] += Iyw;
    M[3] += 0.5 * Iww + cz * Iw;
    if ( NM == 10 )
    {
        Ixxw *= f; Ixyw *= f; Ixww *= f; Iyyw *= f; Iyww *= f; Iwww *= f;
        M[4] += Ixxw;
        M[5] += Ixyw;
        M[6] += 0.5 * Ixww + cz * Ixw;
        M[7] += Iyyw;
        M[8] += 0.5 * Iyww + cz * Iyw;
        M[9] += Iwww / 3. + cz * Iww + cz * cz * Iw;
    }
}

// Every cell of the window [cLo, cHi) that the tetrahedron p reaches, as sweep() above, with the piece's moments of order
// ORDER (1: 4 of them, 2: 10) in p's frame, r3d's layout and scale: visit(idx, loc, mom), mom[0] the volume (at or below 0:
// a grazed cell's rounding, the caller drops it).
template <int ORDER, class Edge, class Local, class Visit>
inline void sweepMoments( double const (&p)[4][3], int const cLo[3], int const cHi[3], Edge &&edge, Local &&local, Visit &&visit )
{
    static_assert( ORDER == 1 || ORDER == 2, "orders 1 and 2 (order 0: sweep)" );
    int const NM = ORDER == 1 ? 4 : 10;
    static int const FACE[4][3] = { {1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1} };
    Poly tri[4];
    int nt = 0;
    for (int f = 0; f < 4; ++f)
    {
        Poly &t = tri[nt];
        t.n = 3;
        for (int v = 0; v < 3; ++v) { int const q = FACE[f][v]; t.x[v] = p[q][0]; t.y[v] = p[q][1]; t.z[v] = p[q][2]; }
        double const a = ( t.x[1] - t.x[0] ) * ( t.y[2] - t.y[0] ) - ( t.x[2] - t.x[0] ) * ( t.y[1] - t.y[0] );
        if ( a == 0. ) continue;
        ++nt;
    }
    if ( nt == 0 ) return;
    double xmn = p[0][0], xmx = p[0][0];
    for (int v = 1; v < 4; ++v) { if ( p[v][0] < xmn ) xmn = p[v][0]; if ( p[v][0] > xmx ) xmx = p[v][0]; }
    SlabFoot foot;
    foot.init( p, cLo, cHi, edge );
    if ( foot.empty ) return;
    Poly strip[4], tmp, cpoly;
    ColPoly col[4];
    int idx[3];
    long loc[3];
    for (idx[0] = cLo[0]; idx[0] < cHi[0]; ++idx[0])
    {
        double const xl = edge( 0, idx[0] ), xh = edge( 0, idx[0] + 1 );
        if ( beyondLo( xmn, xmx, xl ) ) break;
        if ( beyondHi( xmn, xmx, xh ) ) continue;
        if ( foot.stripBefore( xh ) ) continue;
        if ( foot.stripAfter( xl ) ) break;
        if ( (loc[0] = local( 0, idx[0] )) < 0 ) continue;
        int ns = 0;
        double ymn = 0., ymx = 0.;
        for (int f = 0; f < nt; ++f)
        {
            clip( tri[f], tmp, 0, xl, true );
            clip( tmp, strip[ns], 0, xh, false );
            Poly const &s = strip[ns];
            if ( s.n == 0 ) continue;
            if ( ns == 0 ) ymn = ymx = s.y[0];
            for (int i = 0; i < s.n; ++i) { if ( s.y[i] < ymn ) ymn = s.y[i]; if ( s.y[i] > ymx ) ymx = s.y[i]; }
            ++ns;
        }
        if ( ns == 0 ) continue;
        double fy0, fy1;                  // the footprint's y range in this strip
        foot.yRange( xl, xh, fy0, fy1 );
        for (idx[1] = cLo[1]; idx[1] < cHi[1]; ++idx[1])
        {
            double const yl = edge( 1, idx[1] ), yh = edge( 1, idx[1] + 1 );
            if ( beyondLo( ymn, ymx, yl ) ) break;
            if ( beyondHi( ymn, ymx, yh ) ) continue;
            if ( yh < fy0 ) continue;
            if ( yl > fy1 ) break;
            if ( (loc[1] = local( 1, idx[1] )) < 0 ) continue;
            int nc = 0;
            double zmn = 0., zmx = 0.;
            for (int s = 0; s < ns; ++s)
            {
                clip( strip[s], tmp, 1, yl, true );
                clip( tmp, cpoly, 1, yh, false );
                if ( cpoly.n == 0 ) continue;
                prepare( cpoly, xl, yl, col[nc] );
                if ( nc == 0 ) { zmn = col[0].zlo; zmx = col[0].zhi; }
                if ( col[nc].zlo < zmn ) zmn = col[nc].zlo;
                if ( col[nc].zhi > zmx ) zmx = col[nc].zhi;
                ++nc;
            }
            if ( nc == 0 ) continue;
            // the volume as sweep() forms it, from the same polygons (its vAt)
            double totalV = 0.;
            for (int s = 0; s < nc; ++s) totalV += col[s].S - zmx * col[s].A;
            auto vAt = [&](double const c) -> double
            { return c >= zmx ? totalV : c <= zmn ? 0. : below( col, nc, c ); };
            // the column frame's z from the column's lowest point (a rule of the column: a window run's is the same),
            // taken in momentsBelow so the polygons stay sweep()'s
            double const top = zmx - zmn;
            double total[10];
            bool haveTotal = false;
            // M(c) in the column frame: 0 below the column, the whole column's above it (a rule of c alone)
            auto mAt = [&](double const c, double *M)
            {
                for (int m = 0; m < NM; ++m) M[m] = 0.;
                if ( c <= zmn ) return;
                if ( c >= zmx )
                {
                    if ( !haveTotal )
                    {
                        for (int m = 0; m < NM; ++m) total[m] = 0.;
                        for (int s = 0; s < nc; ++s) momentsBelow<NM>( col[s], zmn, top, total );
                        haveTotal = true;
                    }
                    for (int m = 0; m < NM; ++m) M[m] = total[m];
                    return;
                }
                double const cz = c - zmn;
                for (int s = 0; s < nc; ++s)
                    if ( col[s].zlo - zmn < cz ) momentsBelow<NM>( col[s], zmn, cz, M );
            };
            int nextIdx = cLo[2] - 1;
            double vPrev = 0.;
#if defined( __GNUC__ ) && !defined( __clang__ )
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"   // (mPrev is the pass before's, which set nextIdx)
#endif
            double mPrev[10], mLo[10], mHi[10], mom[10];
#if defined( __GNUC__ ) && !defined( __clang__ )
#pragma GCC diagnostic pop
#endif
            for (idx[2] = cLo[2]; idx[2] < cHi[2]; ++idx[2])
            {
                double const zl = edge( 2, idx[2] ), zh = edge( 2, idx[2] + 1 );
                if ( beyondLo( zmn, zmx, zl ) ) break;
                if ( beyondHi( zmn, zmx, zh ) ) continue;
                if ( (loc[2] = local( 2, idx[2] )) < 0 ) continue;
                double const vLo = nextIdx == idx[2] ? vPrev : vAt( zl );
                double const vHi = vAt( zh );
                vPrev = vHi;
                if ( nextIdx == idx[2] ) for (int m = 0; m < NM; ++m) mLo[m] = mPrev[m];
                else mAt( zl, mLo );
                mAt( zh, mHi );
                double l[10];
                for (int m = 0; m < NM; ++m) { l[m] = mHi[m] - mLo[m]; mPrev[m] = mHi[m]; }
                nextIdx = idx[2] + 1;
                // to p's frame: the column frame's origin is (xl, yl, zmn); the volume is sweep()'s (vAt)
                double const V = l[0], ox = xl, oy = yl, oz = zmn;
                mom[0] = vHi - vLo;
                mom[1] = l[1] + ox * V;
                mom[2] = l[2] + oy * V;
                mom[3] = l[3] + oz * V;
                if ( ORDER == 2 )
                {
                    mom[4] = l[4] + 2. * ox * l[1] + ox * ox * V;
                    mom[5] = l[5] + ox * l[2] + oy * l[1] + ox * oy * V;
                    mom[6] = l[6] + ox * l[3] + oz * l[1] + ox * oz * V;
                    mom[7] = l[7] + 2. * oy * l[2] + oy * oy * V;
                    mom[8] = l[8] + oy * l[3] + oz * l[2] + oy * oz * V;
                    mom[9] = l[9] + 2. * oz * l[3] + oz * oz * V;
                }
                visit( idx, loc, mom );
            }
        }
    }
}

}   // namespace exactProj

#endif
