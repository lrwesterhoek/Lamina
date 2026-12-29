/* PS-DTFE on the particles' initial LATTICE instead of a Delaunay tessellation ('--ps-elements quadratic' or
   'lattice-linear'): curved phase-space cells and folds resolved inside them.

   Initial conditions made from a cubic lattice (N-GenIC and similar codes; NOT glass starts such as TNG's, whose
   z = 127 positions are a glass) give each particle a lattice site, so their neighbours are known without a
   tessellation. Each lattice cube of 2 x 2 x 2 spacings
   (one of 3 per axis when the side is odd) is one ELEMENT, its 27 (or up to 64) particles the nodes of a tensor-product
   Lagrange interpolant of the displacement and the velocity: 'quadratic' is Hahn & Angulo's (2016) tri-quadratic
   element on the particles we have, 'lattice-linear' the same lattice cut into straight tetrahedra (a check of this
   code path against the Delaunay one). An element is cut into m^3 sub-cubes per lattice cube ('--ps-subdivide m'), each
   into the 6 tetrahedra of its Kuhn (Freudenthal) split, and the grid gets the exact integrals of these straight
   sub-tetrahedra over its cells: a cell's mass is exact for this piecewise-straight approximation of the curved
   element, and converges to the curved element's as m grows.

   Two ways to those integrals. The density, the stream count, the velocity and its gradient come from the tetrahedra's
   FACES, each cut into the cells once for the two tetrahedra on it (lattice_faces.h; a group of elements at a time, so only
   the faces on a group's outside are cut twice): several times faster than the exact clip of the Delaunay path
   (exact_proj.h), which takes the tetrahedra one by one and stays for what needs every piece of them (the per-stream
   records), for refined folds and for the few tetrahedra that are all but flat. Beside the faces, the dispersion takes each
   tetrahedron's mass and velocity moments apart by the grid's planes, no volume needed (exact_spread.h), and the caustics
   ask only which cells a tetrahedron has a piece in (Marking, below): both go tetrahedron by tetrahedron, but clip hardly any.

   Folds ('--ps-fold-levels L'): where the six sub-tetrahedra of a sub-cube disagree on the sign of their Jacobian, the
   sheet folds over inside it; that sub-cube is cut into 8 again, its new points from the curved element, up to L more
   times. A straight tetrahedron has a constant Jacobian, so a fold can only lie on a face between two of them; inside a
   curved element it lies where it is, and the refinement puts the faces there. A sub-tetrahedron's MASS is the
   lattice's mean density times its Lagrangian volume, whatever its Eulerian volume, so the density spike at the fold
   (integrable, ~1/sqrt(distance)) is never evaluated: the mass is placed by the clipped volumes, and the grid's total
   is the particles' total to rounding.

   Fields: 'density_a' (with '.a_streams', the volume-weighted stream count) and 'velocity_a' (volume-weighted over the
   streams, as the Delaunay path's). The elements come in the order of their first x layer of cells, and a layer's sums are in
   memory only while elements reach it: then it goes into the output files, so that no grid is ever in memory whole
   (ps_lattice_planes.h). Where even that takes too much (LAMINA_LATTICE_SLAB_GB: at most this many GB of sums;
   ps_lattice_plan.h), the run goes in passes over some of the layers each, every element that reaches a pass re-evaluated for
   it. The sums are doubles added by the threads as they come, so a rerun can differ at double rounding (the Delaunay path's
   fixed-point sums are order-free). Masses are uniform per
   lattice site ('--ps-vertex-mass' has nothing to correct here).

   '--point-values' asks for the fields AT the cell centres instead, in the plain files: the density at the sub-lattice's points is
   that of the volumes around each (the Delaunay path's at its particles), linear between them, and every sub-tetrahedron adds its
   values at the centres inside it (centres, below; point_raster.h).

   The particles come from a list (the general reader), from the lattice an earlier run kept (ps_lattice_cache.h), or,
   with '--ps-lattice-ids', straight from the snapshot onto their sites (io/lattice_sites.cc): 24 bytes a site. */

#if NO_DIM==3

#include "../CGAL_triangulation/exact_proj.h"
#include "../CGAL_triangulation/lattice_faces.h"
#include "../CGAL_triangulation/point_raster.h"
#include "../CGAL_triangulation/exact_spread.h"
#include "../run_progress.h"
#include "../ps_lattice_cache.h"
#include "../ps_lattice_plan.h"
#include "../output_planes.h"
#include "ps_lattice_planes.h"
#include "ps_plane_output.h"

#include <array>
#include <atomic>
#include <deque>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <tuple>
#include <omp.h>

namespace psLattice {

// 1-D Lagrange weights of the nodes 0..len at u (len = 1: linear, 2: quadratic, 3: cubic)
inline void lagrangeWeights(int const len, double const u, double *w)
{
    for (int j = 0; j <= len; ++j)
    {
        double num = 1., den = 1.;
        for (int k = 0; k <= len; ++k)
            if ( k != j ) { num *= ( u - k ); den *= double( j - k ); }
        w[j] = num / den;
    }
}

using psPlanes::PlaneOutput;
using psPlanes::PlaneSums;
using psPlanes::ZeroPages;

struct Run : PlaneSums
{
    size_t n = 0;                 // lattice sites per side
    double L[3], box0[3], h[3];   // box, its origin, the lattice spacing
    double f0[3];                 // the lattice's offset in spacings: site i sits at box0 + (i + f0) h
    std::vector<double> disp;     // [site][3] displacement from the site (minimum image)
    std::vector<float>  pos;      // ... or the position as the snapshot stores it, 'unit' of its units per Mpc
    double unit = 1.;
    bool moved = false;           // ... or, there too, the displacement from the site (Mpc: the smooth sheet)
    std::vector<float>  vel;      // [site][3]
    bool quadratic = true;        // curved elements (tri-quadratic, or tri-cubic with cubic)
    bool cubic = false;           // '--ps-elements cubic': elements of 3 x 3 x 3 spacings
    int  m = 2, foldLevels = 2;
    // elements per axis: their first node and length in spacings (2, one 3 on an odd side; 1 for lattice-linear)
    std::vector<int> eStart, eLen;
    // the grid
    size_t G[3];
    double g0[3], dx[3];
    double tetMassUnit = 0.;      // mass of a lattice cube (one site's mass)
    // the output window (--grid-window; else the whole grid): cells [W0, W0 + WN) per axis of the G grid, wrapping
    long W0[3] = { 0, 0, 0 }, WN[3] = { 0, 0, 0 };
    // the pass's planes of cells, [s0, s1) of the window, and each one's place in the sums (ps_lattice_planes.h)
    size_t s0 = 0, s1 = 0;
    std::atomic<int> const *slot = nullptr;
    double cellMean = 1.;                                  // the mean mass of a cell
    latticeFaces::ColumnLocks *locks = nullptr;            // of the sums' columns
    // per-stream records (--ps-cell-streams K, 0 = off): the streams of each cell, at most K
    int streamCap = 0;
    size_t partCells = 1;                                  // the pass's records are kept by parts of so many cells, ...
    std::atomic<size_t> *kept = nullptr;                   // ... and counted: how many it has so far
    double vRef[3] = { 0., 0., 0. };   // the dispersion's sums take the velocity from here: a cold flow's spread is then no
                                       // small difference of two large numbers
    // '--ps-annihilation': the sub-tetrahedra go there instead, their density in units of the mean 'pairNorm' times mass per volume
    pairSums::Layers *pairs = nullptr;
    double pairNorm = 0.;

    // site s = (i, j, k): its particle's displacement along each axis (minimum image)
    inline void siteDisp(size_t const s, long const idx[3], double out[3]) const
    {
        if ( pos.empty() ) { for (int d = 0; d < 3; ++d) out[d] = disp[3*s + d]; return; }
        if ( moved ) { for (int d = 0; d < 3; ++d) out[d] = double( pos[3*s + d] ); return; }
        for (int d = 0; d < 3; ++d)
        {
            double const q = box0[d] + ( double( idx[d] ) + f0[d] ) * h[d];
            double dd = double( pos[3*s + d] ) / unit - q;
            dd -= L[d] * std::round( dd / L[d] );
            out[d] = dd;
        }
    }
};

// a piece of a cell from one lattice cube's sub-tetrahedra of one orientation: the unit the streams are built from
struct SRec
{
    uint32_t part, cell;   // the pass's cells in parts (Run::partCells), and the cell in its part
    uint64_t key;       // the sub-cube's index on the (n m)^3 sub-lattice << 1 | (Jacobian > 0)
    float mass, vol, mv[3];   // its mass and volume in the cell, mass x velocity
};

// a point of a sub-cube: Eulerian position and velocity
struct Pt { double x[3], v[3]; };

// a block's moments of the velocity, cell by cell (exact_spread.h's 'out')
struct SpreadBlock
{
    using Column = exactSpread::Sums *;
    std::vector<exactSpread::Sums> sum;      // [i][j][k]; all zero between the blocks
    std::vector<int> lo, hi;                 // the cells touched in each column (lo > hi: none)
    int n1 = 0, n2 = 0;
    void shape(int const n[3])
    {
        n1 = n[1]; n2 = n[2];
        size_t const cols = size_t( n[0] ) * n1;
        if ( sum.size() < cols * n2 ) sum.assign( cols * n2, exactSpread::Sums{} );
        if ( lo.size() < cols ) { lo.assign( cols, 1 << 30 ); hi.assign( cols, -1 ); }
    }
    Column column(int const i, int const j, int const first, int const last)
    {
        size_t const col = size_t( i ) * n1 + j;
        lo[col] = std::min( lo[col], first ); hi[col] = std::max( hi[col], last );
        return sum.data() + col * n2;
    }
    void add(Column const c, int const k, bool const minus, exactSpread::Sums const &Q) const
    { if ( minus ) c[k] -= Q; else c[k] += Q; }
};

// one cell's moments into the sums ('dispersion_a'), its column locked
inline void addMoments(Run const &R, size_t const c, exactSpread::Sums const &Q)
{
    R.dW[c] += Q.a[3];
    for (int j = 0; j < 3; ++j) R.dM[3*c + j] += Q.a[j];
    double const S[6] = { Q.b[0], Q.c[0], Q.c[2], Q.b[1], Q.c[1], Q.b[2] };     // xx xy xz yy yz zz
    for (int q = 0; q < 6; ++q) R.dS[6*c + q] += S[q];
}

// one thread's state: counters, and (per-stream) the records of the element being cut and of the pass
struct Counts { long long nTets = 0, nRefined = 0, nFlat = 0, nPieces = 0, nOneCell = 0, nAsked = 0; };
struct Sink : Counts
{
    long long nDone = 0;
    int thread = 0;
    uint64_t key = 0;                 // the current sub-cube's index (<< 1), the orientation bit added per tet
    std::vector<SRec> elem;
    std::vector<std::deque<SRec>> kept;                // (by parts)
    // the shared faces' route: the block's cells, its points in cells from its corner, its tetrahedra's coefficients
    std::vector<Pt> pts;
    latticeFaces::Worker faces;
    std::vector<latticeFaces::Point> pt;
    std::vector<double> det;
    std::vector<int> place[3];
    // its caustic bits: a cell's so far, the cells' places in the grid, the points' cells, the pairs left for the second pass
    std::vector<unsigned char> seen;
    std::vector<long> at[3];
    std::vector<std::array<int,8>> near;
    struct Pair { uint32_t tet; int c[3]; };
    std::vector<Pair> open;
    // '--point-values': the points in cells of the grid, their velocities and densities, the tetrahedra's orientations
    std::vector<double> centre, speed, around;
    std::vector<uint8_t> side;
    std::unique_ptr<pointRaster::Raster> raster;
    // its moments of the velocity ('dispersion_a'): the points, the cells' sums and which of a column's cells have any
    std::vector<exactSpread::Corner> corner;
    SpreadBlock spread;
};

// the site of an unwrapped node, its wrapped indices into 'idx'
inline size_t site(Run const &R, long const i, long const j, long const k, long idx[3])
{
    long const n = long(R.n);
    idx[0] = i % n; if ( idx[0] < 0 ) idx[0] += n;
    idx[1] = j % n; if ( idx[1] < 0 ) idx[1] += n;
    idx[2] = k % n; if ( idx[2] < 0 ) idx[2] += n;
    return ( size_t(idx[0]) * R.n + size_t(idx[1]) ) * R.n + size_t(idx[2]);
}

// one element: its nodes' Lagrangian origin (in spacings, unwrapped), lengths, and node values [a][b][c][6]
struct Element
{
    long o[3];
    int  len[3];
    double node[4][4][4][6];
    // the interpolant at local coordinates u (in spacings, 0..len): Lagrangian position q (in spacings, unwrapped),
    // Eulerian position x and velocity v
    inline void eval(Run const &R, double const u[3], double x[3], double v[3]) const
    {
        double w[3][4];
        for (int d = 0; d < 3; ++d) lagrangeWeights( len[d], u[d], w[d] );
        double s[6] = { 0., 0., 0., 0., 0., 0. };
        for (int a = 0; a <= len[0]; ++a)
            for (int b = 0; b <= len[1]; ++b)
            {
                double const wab = w[0][a] * w[1][b];
                for (int c = 0; c <= len[2]; ++c)
                {
                    double const ww = wab * w[2][c];
                    double const *nd = node[a][b][c];
                    for (int q = 0; q < 6; ++q) s[q] += ww * nd[q];
                }
            }
        for (int d = 0; d < 3; ++d)
        {
            x[d] = R.box0[d] + ( double(o[d]) + u[d] + R.f0[d] ) * R.h[d] + s[d];
            v[d] = s[3+d];
        }
    }
};

// the 6 Kuhn tetrahedra of a cube, as corner bit masks (bit d = +1 along axis d), and their Lagrangian orientation
using latticeFaces::KUHN;

inline double det3(double const a[3], double const b[3], double const c[3])
{
    return a[0] * ( b[1]*c[2] - b[2]*c[1] ) - a[1] * ( b[0]*c[2] - b[2]*c[0] ) + a[2] * ( b[0]*c[1] - b[1]*c[0] );
}

// the Lagrangian orientation sign of each Kuhn tetrahedron (a unit cube's corners), computed once
inline std::array<int,6> kuhnLagSign()
{
    std::array<int,6> s{};
    for (int t = 0; t < 6; ++t)
    {
        double e[3][3];
        for (int v = 1; v <= 3; ++v)
            for (int d = 0; d < 3; ++d)
                e[v-1][d] = double( ( KUHN[t][v] >> d ) & 1 ) - double( ( KUHN[t][0] >> d ) & 1 );
        s[t] = det3( e[0], e[1], e[2] ) > 0. ? 1 : -1;
    }
    return s;
}

// The clip finds a tetrahedron's volume to some 1e-16 / (width x height), in cells (or in its lengths, if it is longer than a
// cell). One with less than kThin for that product, or lower than kFlat, is made wider and higher, or its mass would drown in
// the rounding: a flat one by some kFlat, one pressed into a line or a point by up to kLine
double const kThin = 1e-8, kFlat = 1e-7, kLine = 1e-4;
// The dispersion of a tetrahedron that is clipped anyway and large against the cells (its box holds more than kFine) comes
// faster from the clip's second moments, as the velocity's gradient twice times the piece's shape. A rounding error grows as
// (length / height)^2 there, so only where the determinant is above kFat of the length cubed, and against the small spread
// within a cell it grows with the length in cells (1e-3 of it and more at 5000), so only up to kWide; all others by exact_spread.h
double const kFine = 512., kFat = 1e-3, kWide = 1024.;

// A straight sub-tetrahedron as the clip takes it: its edges from vertex 0 (a flat one's made thicker) and its box of raw cells
struct Shape
{
    double e[3][3], det, det1, L;    // the edges; the determinant of the tetrahedron as it is, and of what is clipped; its length
    bool flat;                       // (its velocity gradient means nothing)
    double xo[3], p[4][3];           // vertex 0; the vertices from it, positively oriented for the sweep:
    int ord[4];                      // which vertices they are (1 and 2 swapped when the tetrahedron is folded)
    int cLo[3], cHi[3];              // the raw cells of its box, [cLo, cHi)
    bool oneCell() const { return cHi[0] - cLo[0] == 1 && cHi[1] - cLo[1] == 1 && cHi[2] - cLo[2] == 1; }
    double cells() const { return double( cHi[0] - cLo[0] ) * ( cHi[1] - cLo[1] ) * ( cHi[2] - cLo[2] ); }
    double width() const { return std::max( cHi[0] - cLo[0], std::max( cHi[1] - cLo[1], cHi[2] - cLo[2] ) ); }
};

inline void shape(Run const &R, Pt const *const P[4], Shape &T)
{
    double (&e)[3][3] = T.e;
    for (int v = 1; v <= 3; ++v)
        for (int d = 0; d < 3; ++d) e[v-1][d] = P[v]->x[d] - P[0]->x[d];
    double const det = det3( e[0], e[1], e[2] );
    double L2 = 0.;
    int longest = 0;                                 // its longest edge from vertex 0
    for (int v = 0; v < 3; ++v)
    {
        double const l2 = e[v][0]*e[v][0] + e[v][1]*e[v][1] + e[v][2]*e[v][2];
        if ( l2 > L2 ) { L2 = l2; longest = v; }
    }
    double const L = T.L = std::sqrt( L2 );
    T.flat = std::fabs( det ) <= 1e-9 * L2 * L;
    double const unit = std::max( L, std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) ) ), least = kLine * unit;
    double det1 = det;
    if ( !( std::fabs( det ) >= kFlat * unit * unit * L ) || !( L > 0. ) )
    {
        if ( !( L >= least ) )                       // all but a point: whole into its first vertex's cell
            for (int d = 0; d < 3; ++d)
            {
                double const at = ( P[0]->x[d] - R.g0[d] ) / R.dx[d];
                for (int v = 0; v < 3; ++v) e[v][d] = 0.;
                e[d][d] = ( at - std::floor( at ) < 0.5 ? kLine : -kLine ) * R.dx[d];
            }
        else
        {
            // the longest edge and the vertex farthest from its line: the base
            double const *const u = e[longest];
            double off[3][3], far2 = -1.;
            int b = 0;
            for (int v = 0; v < 3; ++v)
            {
                if ( v == longest ) continue;
                double const t = ( e[v][0]*u[0] + e[v][1]*u[1] + e[v][2]*u[2] ) / L2;
                for (int d = 0; d < 3; ++d) off[v][d] = e[v][d] - t * u[d];
                double const o2 = off[v][0]*off[v][0] + off[v][1]*off[v][1] + off[v][2]*off[v][2];
                if ( o2 > far2 ) { far2 = o2; b = v; }
            }
            double wide = std::sqrt( far2 );
            if ( wide < least )
            {   // pressed into a line: that vertex away from it, on the side where it is (any side, where that is but rounding)
                double w[3] = { off[b][0], off[b][1], off[b][2] }, w2 = far2;
                if ( !( wide > 1e-6 * least ) )
                {
                    int ax = 0;
                    for (int d = 1; d < 3; ++d) if ( std::fabs( u[d] ) < std::fabs( u[ax] ) ) ax = d;
                    w2 = 0.;
                    for (int d = 0; d < 3; ++d) { w[d] = ( d == ax ? 1. : 0. ) - u[ax] * u[d] / L2; w2 += w[d] * w[d]; }
                }
                for (int d = 0; d < 3; ++d) e[b][d] += least / std::sqrt( w2 ) * w[d] - off[b][d];
                wide = least;
            }
            // the last vertex away from the base's plane, as far as it takes
            int const c = 3 - longest - b;
            double nrm[3] = { u[1]*e[b][2] - u[2]*e[b][1], u[2]*e[b][0] - u[0]*e[b][2], u[0]*e[b][1] - u[1]*e[b][0] };
            double const area = std::sqrt( nrm[0]*nrm[0] + nrm[1]*nrm[1] + nrm[2]*nrm[2] );
            for (int d = 0; d < 3; ++d) nrm[d] /= area;
            double const high = e[c][0]*nrm[0] + e[c][1]*nrm[1] + e[c][2]*nrm[2], want = unit * std::max( kThin * unit / wide, kFlat );
            if ( std::fabs( high ) < want )
                for (int d = 0; d < 3; ++d) e[c][d] += ( ( high < 0. ? -want : want ) - high ) * nrm[d];
        }
        det1 = det3( e[0], e[1], e[2] );
    }
    T.det = det; T.det1 = det1;
    for (int v = 0; v < 4; ++v) T.ord[v] = v;
    if ( det1 < 0. ) { T.ord[1] = 2; T.ord[2] = 1; }
    for (int d = 0; d < 3; ++d)
    {
        T.xo[d] = P[0]->x[d];
        T.p[0][d] = 0.;
        for (int v = 1; v < 4; ++v) T.p[v][d] = e[T.ord[v]-1][d];
        double mn = T.p[0][d], mx = mn;
        for (int v = 1; v < 4; ++v) { mn = std::min( mn, T.p[v][d] ); mx = std::max( mx, T.p[v][d] ); }
        T.cLo[d] = int( std::floor( ( T.xo[d] + mn - R.g0[d] ) / R.dx[d] ) );
        T.cHi[d] = int( std::floor( ( T.xo[d] + mx - R.g0[d] ) / R.dx[d] ) ) + 1;
    }
}

// does the clip find a piece of the tetrahedron in the raw cell 'at'? (what sets a caustic bit in depositTet)
bool clipFinds(Run const &R, Pt const *const P[4], int const at[3])
{
    Shape T;
    shape( R, P, T );
    for (int d = 0; d < 3; ++d) if ( at[d] < T.cLo[d] || at[d] >= T.cHi[d] ) return false;
    if ( T.oneCell() ) return true;
    int const lo[3] = { at[0], at[1], at[2] }, hi[3] = { at[0] + 1, at[1] + 1, at[2] + 1 };
    bool found = false;
    exactProj::sweepMoments<1>( T.p, lo, hi, [&](int const d, int const raw) -> double { return R.g0[d] + raw * R.dx[d] - T.xo[d]; },
                                [](int, int) -> long { return 0; },
                                [&](int const *, long const *, double const *mom) { found = mom[0] > 0.; } );
    return found;
}

// a cell's place in the window (x: its plane's place in the sums), or -1
inline long placeOf(Run const &R, int const d, long const raw)
{
    long const g = long( R.G[d] );
    long w = ( raw - R.W0[d] ) % g; if ( w < 0 ) w += g;
    if ( w >= R.WN[d] ) return -1;
    if ( d == 0 ) return w < long( R.s0 ) || w >= long( R.s1 ) ? -1 : R.slot[w - long( R.s0 )].load( std::memory_order_relaxed );
    return w;
}

// the places of n[d] cells an axis from the raw cell lo[d] on, into K.at; those in the window, and what lies between them, into
// B. False: none
bool places(Run const &R, Sink &K, long const lo[3], int const n[3], exactSpread::Cells &B)
{
    for (int d = 0; d < 3; ++d)
    {
        B.n[d] = n[d]; B.from[d] = n[d]; B.to[d] = -1;
        if ( K.at[d].size() < size_t( n[d] ) ) K.at[d].resize( size_t( n[d] ) );
        for (int i = 0; i < n[d]; ++i)
            if ( ( K.at[d][size_t( i )] = placeOf( R, d, lo[d] + i ) ) >= 0 ) { B.from[d] = std::min( B.from[d], i ); B.to[d] = i; }
        if ( B.to[d] < 0 ) return false;
    }
    return true;
}

// the moments in K.spread into the sums (the places as places() left them), its cells back to zero; its velocities are from u
void flushSpread(Run const &R, Sink &K, int const n[3], exactSpread::Four const &u)
{
    SpreadBlock &S = K.spread;
    for (int i = 0; i < n[0]; ++i)
        for (int j = 0; j < n[1]; ++j)
        {
            size_t const col = size_t( i ) * n[1] + j;
            int const kl = S.lo[col], kh = S.hi[col];
            if ( kl > kh ) continue;
            S.lo[col] = 1 << 30; S.hi[col] = -1;
            long const x = K.at[0][size_t( i )], y = K.at[1][size_t( j )];
            latticeFaces::ColumnLocks::Guard const lock( *R.locks, size_t( std::max( 0l, x * R.WN[1] + y ) ) );
            for (int k = kl; k <= kh; ++k)
            {
                exactSpread::Sums &s = S.sum[col * n[2] + k];
                long const z = K.at[2][size_t( k )];
                if ( ( x | y | z ) >= 0 )
                {
                    exactSpread::moved( s, u );
                    addMoments( R, size_t( ( x * R.WN[1] + y ) * R.WN[2] + z ), s );
                }
                s = exactSpread::Sums{};
            }
        }
}

// one tetrahedron's moments of the velocity (from u) into the sums ('dispersion_a'), its corners in cells from the raw cell
// lo; halved where it is long, so that its box fits the scratch
void spreadTet(Run const &R, Sink &K, exactSpread::Corner const *const c[4], double const mass, long const lo[3],
               exactSpread::Four const &u)
{
    using namespace exactSpread;
    long at[3];
    int n[3];
    for (int d = 0; d < 3; ++d)
    {
        double const mn = std::min( std::min( c[0]->x[d], c[1]->x[d] ), std::min( c[2]->x[d], c[3]->x[d] ) );
        double const mx = std::max( std::max( c[0]->x[d], c[1]->x[d] ), std::max( c[2]->x[d], c[3]->x[d] ) );
        long const first = long( std::floor( mn ) );
        at[d] = lo[d] + first;
        n[d] = int( mx - double( first ) ) + 1;
    }
    Cells B;
    if ( !places( R, K, at, n, B ) ) return;
    Corner mid;
    Corner const *p[4], *q[4];
    if ( std::max( n[0], std::max( n[1], n[2] ) ) > int( kLongest ) && halves( c, mid, p, q ) > kLongest )
    {
        spreadTet( R, K, p, 0.5 * mass, lo, u );
        spreadTet( R, K, q, 0.5 * mass, lo, u );
        return;
    }
    // (a part of a long one takes its velocities from its own first corner: they may differ by little there)
    Four const from = { double( at[0] - lo[0] ), double( at[1] - lo[1] ), double( at[2] - lo[2] ), 0. };
    Four const by = { c[0]->v[0], c[0]->v[1], c[0]->v[2], 0. };
    Corner const in[4] = { { c[0]->x - from, c[0]->v - by }, { c[1]->x - from, c[1]->v - by }, { c[2]->x - from, c[2]->v - by },
                           { c[3]->x - from, c[3]->v - by } };
    Corner const *const V[4] = { &in[0], &in[1], &in[2], &in[3] };
    K.spread.shape( n );
    spread( V, mass, B, K.spread );
    flushSpread( R, K, n, u + by );
}
void spreadTet(Run const &R, Sink &K, Pt const *const P[4], Shape const &T, double const mass)
{   // (one made thicker in the shape its volume has, so that its mass and its velocities go to the same cells)
    using namespace exactSpread;
    Corner c[4];
    long lo[3];
    for (int d = 0; d < 3; ++d) lo[d] = long( std::floor( ( P[0]->x[d] - R.g0[d] ) / R.dx[d] ) );
    for (int v = 0; v < 4; ++v)
        for (int d = 0; d < 4; ++d)
        {
            double const x = d < 3 ? T.det1 == T.det || v == 0 ? P[v]->x[d] : T.xo[d] + T.e[v-1][d] : 0.;
            c[v].x[d] = d < 3 ? ( x - R.g0[d] ) / R.dx[d] - double( lo[d] ) : 0.;
            c[v].v[d] = d < 3 ? P[v]->v[d] - P[0]->v[d] : 1.;
        }
    Corner const *const V[4] = { &c[0], &c[1], &c[2], &c[3] };
    spreadTet( R, K, V, mass, lo, Four{ P[0]->v[0] - R.vRef[0], P[0]->v[1] - R.vRef[1], P[0]->v[2] - R.vRef[2], 0. } );
}

// one straight sub-tetrahedron into the window's sums
inline void depositTet(Run &R, Sink &K, Pt const *P[4], double const mass, int const lagSign)
{
    Shape T;
    shape( R, P, T );
    ++K.nTets;
    K.nFlat += T.det1 != T.det;
    if ( R.pairs )
    {
        double q[4][3];
        for (int v = 0; v < 4; ++v)
            for (int d = 0; d < 3; ++d) q[v][d] = ( P[0]->x[d] - R.g0[d] + ( v ? T.e[v-1][d] : 0. ) ) / R.dx[d] + meshDeposit::GENERIC[d];
        R.pairs->add( K.thread, q, mass / ( std::fabs( T.det1 ) / 6. ) * R.pairNorm, K.key++ );
        return;
    }
    // the dispersion's moments: from the clip ('second'), or without it; of a velocity that is not finite only into the cells
    // the clip finds a piece in
    bool lost = false, second = false;
    if ( R.dS )
    {
        for (int v = 0; v < 4; ++v) for (int d = 0; d < 3; ++d) lost = lost || !std::isfinite( P[v]->v[d] );
        second = !lost && T.cells() > kFine && T.width() <= kWide && std::fabs( T.det ) > kFat * T.L * T.L * T.L;
        if ( !lost && !second ) spreadTet( R, K, P, T, mass );
    }
    double const det = T.det, det1 = T.det1;
    double const (&p)[4][3] = T.p, (&xo)[3] = T.xo;
    int const (&ord)[4] = T.ord, (&cLo)[3] = T.cLo, (&cHi)[3] = T.cHi;
    double const absDet = std::fabs( det1 );
    double const vol = absDet / 6.;
    // edge matrix rows in the sweep frame and its inverse (barycentric weights of a piece's centroid)
    double Er[3][3];
    for (int v = 1; v <= 3; ++v) for (int d = 0; d < 3; ++d) Er[v-1][d] = p[v][d] - p[0][d];
    double inv[3][3];
    {
        double const a = Er[0][0], b = Er[0][1], c = Er[0][2], dd = Er[1][0], ee = Er[1][1], ff = Er[1][2], gg = Er[2][0], hh = Er[2][1], ii = Er[2][2];
        double const D = a*(ee*ii - ff*hh) - b*(dd*ii - ff*gg) + c*(dd*hh - ee*gg);
        inv[0][0] = (ee*ii - ff*hh)/D; inv[0][1] = (c*hh - b*ii)/D; inv[0][2] = (b*ff - c*ee)/D;
        inv[1][0] = (ff*gg - dd*ii)/D; inv[1][1] = (a*ii - c*gg)/D; inv[1][2] = (c*dd - a*ff)/D;
        inv[2][0] = (dd*hh - ee*gg)/D; inv[2][1] = (b*gg - a*hh)/D; inv[2][2] = (a*ee - b*dd)/D;
    }
    long const Gx = long(R.G[0]);
    auto edge = [&](int const d, int const raw) -> double { return R.g0[d] + raw * R.dx[d] - xo[d]; };
    auto local = [&](int const d, int const raw) -> long { return placeOf( R, d, raw ); };
    double const massPerVol = mass / vol;
    bool const streams = R.streamCap > 0;
    uint64_t const key = K.key | uint64_t( det * lagSign > 0. ? 1 : 0 );
    size_t const ny = size_t( R.WN[1] ), nz = size_t( R.WN[2] );
    // the tetrahedron's velocity gradient G[i][j] = d v_j / d x_i (constant on it): inv (rows: barycentric weights of
    // a point's offset) times the vertices' velocity differences
    double G[3][3] = { { 0., 0., 0. }, { 0., 0., 0. }, { 0., 0., 0. } };
    if ( ( R.grad || second ) && !T.flat )   // (a thickened flat one: none, its true shape has no volume)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 1; k <= 3; ++k) G[i][j] += inv[i][k-1] * ( P[ord[k]]->v[j] - P[ord[0]]->v[j] );
    uint32_t const orient = det * lagSign > 0. ? 1u : 2u;
    // one piece into the sums: its cell, volume and mean velocity
    auto add = [&](size_t const c, double const pv, double const *vb)
    {
        ++K.nPieces;
        latticeFaces::ColumnLocks::Guard const lock( *R.locks, c / nz );
        R.sum[2*c] += pv * massPerVol;
        R.sum[2*c+1] += pv;
        if ( R.mv ) for (int j = 0; j < 3; ++j) R.mv[3*c + j] += pv * vb[j];
        if ( R.grad ) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) R.grad[9*c + 3*j + i] += pv * G[i][j];
        if ( lost )
            addMoments( R, c, exactSpread::Sums{ { NAN, NAN, NAN, pv * massPerVol }, { NAN, NAN, NAN, 0. }, { NAN, NAN, NAN, 0. } } );
        if ( R.caus ) __atomic_fetch_or( R.caus + c, orient, __ATOMIC_RELAXED );
        if ( streams )
        {
            double const pm = pv * massPerVol;
            K.elem.push_back( SRec{ uint32_t( c / R.partCells ), uint32_t( c % R.partCells ), key, float( pm ), float( pv ),
                                    { float( pm * vb[0] ), float( pm * vb[1] ), float( pm * vb[2] ) } } );
        }
    };
    if ( T.oneCell() )
    {   // within one cell (most of a halo core's at a fine cut): the whole tetrahedron is its piece, its mean velocity
        // the vertices' mean (the clip would find the same to rounding)
        long const l0 = local( 0, cLo[0] ), l1 = local( 1, cLo[1] ), l2 = local( 2, cLo[2] );
        if ( l0 < 0 || l1 < 0 || l2 < 0 ) return;
        ++K.nOneCell;
        size_t const c = ( size_t( l0 ) * ny + size_t( l1 ) ) * nz + size_t( l2 );
        double vb[3];
        for (int j = 0; j < 3; ++j) vb[j] = 0.25 * ( P[0]->v[j] + P[1]->v[j] + P[2]->v[j] + P[3]->v[j] );
        add( c, vol, vb );
        return;
    }
    // which raw x ranges of the bbox fall in the pass (periodic images)
    long const x0 = R.W0[0] + long(R.s0), x1 = R.W0[0] + long(R.s1);   // the pass's raw x cells (one image)
    long const kLo = ( cLo[0] - x1 ) / Gx - 1, kHi = ( cHi[0] - x0 ) / Gx + 1;
    for (long k = kLo; k <= kHi; ++k)
    {
        long const a = std::max<long>( cLo[0], x0 + k * Gx ), b = std::min<long>( cHi[0], x1 + k * Gx );
        if ( a >= b ) continue;
        int lo[3] = { int(a), cLo[1], cLo[2] }, hi[3] = { int(b), cHi[1], cHi[2] };
        auto visit = [&](int const *, long const *loc, double const *mom)
            {
                double const pv = mom[0];
                if ( !( pv > 0. ) ) return;
                size_t const c = ( size_t(loc[0]) * ny + size_t(loc[1]) ) * nz + size_t(loc[2]);
                // the piece's mean velocity: the linear profile at its centroid (barycentric weights, clamped)
                double const cx = mom[1] / pv - p[0][0], cy = mom[2] / pv - p[0][1], cz = mom[3] / pv - p[0][2];
                double lam[4];
                lam[1] = cx * inv[0][0] + cy * inv[1][0] + cz * inv[2][0];
                lam[2] = cx * inv[0][1] + cy * inv[1][1] + cz * inv[2][1];
                lam[3] = cx * inv[0][2] + cy * inv[1][2] + cz * inv[2][2];
                lam[0] = 1. - lam[1] - lam[2] - lam[3];
                double sum = 0.;
                for (int v = 0; v < 4; ++v) { lam[v] = std::min( 1., std::max( 0., lam[v] ) ); sum += lam[v]; }
                if ( !( sum > 0. ) ) { lam[0] = 1.; sum = 1.; }
                double vb[3];
                for (int j = 0; j < 3; ++j)
                {
                    vb[j] = 0.;
                    for (int v = 0; v < 4; ++v) vb[j] += lam[v] * P[ord[v]]->v[j];
                    vb[j] /= sum;
                }
                add( c, pv, vb );
                if ( !second ) return;
                // the mean's square and G^T cov G, cov the piece's shape from its order-2 moments (xx xy xz yy yz zz)
                double const cen[3] = { mom[1] / pv, mom[2] / pv, mom[3] / pv }, pm = pv * massPerVol;
                double const u[3] = { vb[0] - R.vRef[0], vb[1] - R.vRef[1], vb[2] - R.vRef[2] };
                double cov[3][3], S[3][3];
                int q = 4;
                for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b, ++q) cov[a][b] = cov[b][a] = mom[q] / pv - cen[a] * cen[b];
                for (int a = 0; a < 3; ++a)
                    for (int b = a; b < 3; ++b)
                    {
                        double gcg = 0.;
                        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) gcg += G[i][a] * cov[i][k] * G[k][b];
                        S[a][b] = pm * ( u[a] * u[b] + gcg );
                    }
                latticeFaces::ColumnLocks::Guard const lock( *R.locks, c / nz );
                addMoments( R, c, exactSpread::Sums{ { pm * u[0], pm * u[1], pm * u[2], pm }, { S[0][0], S[1][1], S[2][2], 0. },
                                                     { S[0][1], S[1][2], S[0][2], 0. } } );
            };
        if ( second ) exactProj::sweepMoments<2>( p, lo, hi, edge, local, visit );
        else exactProj::sweepMoments<1>( p, lo, hi, edge, local, visit );
    }
}

// a sub-cube of an element, its 8 corners given, local origin u0 and size du (in spacings): its 6 Kuhn tetrahedra,
// or (a fold inside, levels left) its 8 halves
void subCube(Run &R, Sink &K, Element const &E, Pt const *C[8], double const u0[3], double const du, int const level,
             std::array<int,6> const &lagSign)
{
    if ( level < R.foldLevels )
    {
        int pos = 0, neg = 0;
        for (int t = 0; t < 6; ++t)
        {
            double e[3][3];
            for (int v = 1; v <= 3; ++v)
                for (int d = 0; d < 3; ++d) e[v-1][d] = C[KUHN[t][v]]->x[d] - C[KUHN[t][0]]->x[d];
            double const dj = det3( e[0], e[1], e[2] ) * lagSign[t];
            if ( dj > 0. ) ++pos; else ++neg;
        }
        if ( pos > 0 && neg > 0 )
        {
            ++K.nRefined;
            Pt Q[3][3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    for (int c = 0; c < 3; ++c)
                    {
                        if ( ( a % 2 == 0 ) && ( b % 2 == 0 ) && ( c % 2 == 0 ) )
                        {   // a corner: the parent's point, as is (neighbouring sub-cubes share it bit for bit)
                            Q[a][b][c] = *C[ ( a / 2 ) | ( ( b / 2 ) << 1 ) | ( ( c / 2 ) << 2 ) ];
                            continue;
                        }
                        double const u[3] = { u0[0] + 0.5 * du * a, u0[1] + 0.5 * du * b, u0[2] + 0.5 * du * c };
                        E.eval( R, u, Q[a][b][c].x, Q[a][b][c].v );
                    }
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    for (int c = 0; c < 2; ++c)
                    {
                        Pt const *Kc[8];
                        for (int q = 0; q < 8; ++q) Kc[q] = &Q[a + ( q & 1 )][b + ( ( q >> 1 ) & 1 )][c + ( ( q >> 2 ) & 1 )];
                        double const u1[3] = { u0[0] + 0.5 * du * a, u0[1] + 0.5 * du * b, u0[2] + 0.5 * du * c };
                        subCube( R, K, E, Kc, u1, 0.5 * du, level + 1, lagSign );
                    }
            return;
        }
    }
    double const mass = R.tetMassUnit * du * du * du / 6.;   // the lattice's density times the Lagrangian volume
    if ( R.streamCap > 0 )
    {   // the level-0 sub-cube this one lies in, on the (n m)^3 sub-lattice (its centre's: a fold's halves share it)
        uint64_t const nm = uint64_t( R.n ) * uint64_t( R.m );
        uint64_t ix[3];
        for (int d = 0; d < 3; ++d)
        {
            long v = ( E.o[d] * long( R.m ) + long( std::floor( ( u0[d] + 0.5 * du ) * R.m ) ) ) % long( nm );
            if ( v < 0 ) v += long( nm );
            ix[d] = uint64_t( v );
        }
        K.key = ( ( ix[0] * nm + ix[1] ) * nm + ix[2] ) << 1;
    }
    for (int t = 0; t < 6; ++t)
    {
        Pt const *P[4] = { C[KUHN[t][0]], C[KUHN[t][1]], C[KUHN[t][2]], C[KUHN[t][3]] };
        depositTet( R, K, P, mass, lagSign[t] );
    }
}

// THE CAUSTIC BITS of a block whose volumes come from the shared faces: for every tetrahedron the cells where the clip of
// depositTet finds a piece of it (a volume above 0, however small). Where that can not depend on rounding, no volume is
// needed: a tetrahedron T shrunk by a factor s towards any point of T lies in T, so where it then lies in the cell, their
// common volume is s^3 T's or more; and there is none where the cell lies beyond one of T's planes. Both with room for the
// clip's rounding (kGrid). What is left, cells a tetrahedron all but touches, is asked from the clip itself, cell by cell.
// A cell that has its bit is asked no more, and the pairs that are not clear at once wait until all others have been seen.
size_t const kOpen = size_t( 1 ) << 18;   // the pairs a thread lets wait (4 MB)
double const kGrid = 16. * 2.3e-16;       // of a coordinate: how far a point may lie elsewhere from a cell's plane in the clip

struct Marking
{
    Run &R;
    Sink &K;
    Pt const *pts;                 // the block's points (strides s1, s2)
    size_t s1, s2;
    int const *np, *nc, *n;        // points, sub-cubes, cells an axis
    long const *lo;                // the raw cell at its corner
    std::array<int,6> const &lagSign;
    double tol[3], tolMax = 0.;
    long const p1, p2;

    Marking(Run &r, Sink &k, Pt const *const p, size_t const t1, size_t const t2, int const *const np_, int const *const nc_,
            int const *const n_, long const *const lo_, std::array<int,6> const &sign)
        : R( r ), K( k ), pts( p ), s1( t1 ), s2( t2 ), np( np_ ), nc( nc_ ), n( n_ ), lo( lo_ ), lagSign( sign ),
          p1( long( np_[1] ) * np_[2] ), p2( np_[2] )
    {
        for (int d = 0; d < 3; ++d)
        {
            double const far = std::fabs( R.g0[d] ) / R.dx[d];
            tol[d] = kGrid * ( 2. * far + double( std::max( std::labs( lo[d] ), std::labs( lo[d] + n[d] ) ) ) + 1. );
            tolMax = std::max( tolMax, tol[d] );
        }
    }

    // one tetrahedron against single cells (coordinates in cells from the block's corner)
    struct Tet
    {
        latticeFaces::Point const *V[4];
        double mn[3], mx[3], least;           // its box; the smallest s^3 that leaves no doubt
        double g[4][3], at[3];                // the slopes of the four barycentric coordinates, and vertex 0
        void box(double const det, double const tolerance)
        {
            double L2 = 0.;
            for (int d = 0; d < 3; ++d)
            {
                mn[d] = std::min( std::min( V[0]->x[d], V[1]->x[d] ), std::min( V[2]->x[d], V[3]->x[d] ) );
                mx[d] = std::max( std::max( V[0]->x[d], V[1]->x[d] ), std::max( V[2]->x[d], V[3]->x[d] ) );
                L2 += ( mx[d] - mn[d] ) * ( mx[d] - mn[d] );
            }
            double const L = std::sqrt( L2 ), L1 = std::max( 1., L );
            least = 6. * 64. * tolerance * L * L1 * L1 / std::fabs( det );
        }
        void planes()
        {
            double e[3][3];
            for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = V[v+1]->x[d] - V[0]->x[d];
            for (int v = 0; v < 3; ++v)
            {
                double const *const a = e[( v + 1 ) % 3], *const b = e[( v + 2 ) % 3];
                g[v+1][0] = a[1]*b[2] - a[2]*b[1]; g[v+1][1] = a[2]*b[0] - a[0]*b[2]; g[v+1][2] = a[0]*b[1] - a[1]*b[0];
            }
            double const f = 1. / ( e[0][0]*g[1][0] + e[0][1]*g[1][1] + e[0][2]*g[1][2] );
            for (int d = 0; d < 3; ++d)
            {
                for (int v = 1; v < 4; ++v) g[v][d] *= f;
                g[0][d] = - g[1][d] - g[2][d] - g[3][d];
                at[d] = V[0]->x[d];
            }
        }
        void weights(double const o[3], double w[4]) const
        {
            for (int v = 1; v < 4; ++v) w[v] = ( o[0] - at[0] ) * g[v][0] + ( o[1] - at[1] ) * g[v][1] + ( o[2] - at[2] ) * g[v][2];
            w[0] = 1. - w[1] - w[2] - w[3];
        }
        // T shrunk towards its point o until it lies in cell c: is that enough?
        bool holds(double const o[3], int const c[3]) const
        {
            double s = 1.;
            for (int d = 0; d < 3; ++d)
            {
                double const below = o[d] - c[d], above = 1. - below;
                if ( !( below > 0. && above > 0. ) ) return false;
                if ( mn[d] < c[d] ) s = std::min( s, below / ( o[d] - mn[d] ) );
                if ( mx[d] > c[d] + 1 ) s = std::min( s, above / ( mx[d] - o[d] ) );
            }
            return s * s * s > least;
        }
        // 1: in the cell for sure, -1: not in it for sure, 0: ask the clip (planes() before)
        int look(int const c[3], double const tolerance) const
        {
            double o[3] = { c[0] + 0.5, c[1] + 0.5, c[2] + 0.5 }, w[4];
            weights( o, w );
            // (a coordinate's error is a tolerance times the slopes, and grows with the coordinates themselves)
            double half[4], steep = 0., size = 1.;
            for (int v = 0; v < 4; ++v)
            {
                half[v] = 0.5 * ( std::fabs( g[v][0] ) + std::fabs( g[v][1] ) + std::fabs( g[v][2] ) );
                steep = std::max( steep, half[v] ); size += std::fabs( w[v] ) + half[v];
            }
            for (int v = 0; v < 4; ++v) if ( w[v] + half[v] + 16. * tolerance * steep * size < 0. ) return -1;
            for (int turn = 0; turn < 8; ++turn)
            {   // to a point of T, and from there to one well inside the cell, in turns
                double sum = 0.;
                bool in = true;
                for (int v = 0; v < 4; ++v) { if ( w[v] < 0. ) { w[v] = 0.; in = false; } sum += w[v]; }
                if ( !in )
                    for (int d = 0; d < 3; ++d)
                        o[d] = ( w[0] * V[0]->x[d] + w[1] * V[1]->x[d] + w[2] * V[2]->x[d] + w[3] * V[3]->x[d] ) / sum;
                if ( holds( o, c ) ) return 1;
                for (int d = 0; d < 3; ++d) o[d] = std::min( c[d] + 0.95, std::max( c[d] + 0.05, o[d] ) );
                weights( o, w );
            }
            return 0;
        }
    };

    // the corners of tetrahedron number i of the block
    void corners(size_t const i, latticeFaces::Point const *V[4], Pt const *P[4]) const
    {
        size_t const cu = i / 6, t = i % 6;
        size_t const x = cu / ( size_t( nc[1] ) * nc[2] ), y = ( cu / nc[2] ) % nc[1], z = cu % nc[2];
        latticeFaces::Point const *const q = K.pt.data() + ( x * np[1] + y ) * np[2] + z;
        Pt const *const o = pts + ( x * s1 + y ) * s2 + z;
        for (int v = 0; v < 4; ++v)
        {
            int const m = KUHN[t][v];
            V[v] = q + ( m & 1 ) * p1 + ( ( m >> 1 ) & 1 ) * p2 + ( ( m >> 2 ) & 1 );
            P[v] = o + ( size_t( m & 1 ) * s1 + ( ( m >> 1 ) & 1 ) ) * s2 + ( ( m >> 2 ) & 1 );
        }
    }

    // the place in 'seen' of a cell (from the block's corner; one more on every side), and in the sums
    size_t cell(int const c[3]) const
    { return ( size_t( c[0] + 1 ) * ( n[1] + 2 ) + size_t( c[1] + 1 ) ) * ( n[2] + 2 ) + size_t( c[2] + 1 ); }
    long at(int const d, int const c) const { return K.at[d][size_t( c + 1 )]; }
    size_t global(int const c[3]) const { return size_t( ( at( 0, c[0] ) * R.WN[1] + at( 1, c[1] ) ) * R.WN[2] + at( 2, c[2] ) ); }
    unsigned char orient(size_t const i) const { return K.det[i] * lagSign[i % 6] > 0. ? 1 : 2; }

    // the pairs that wait: a closer look at those whose cell has not got its bit since, then the clip
    void settle()
    {
        Tet T{};
        Pt const *P[4];
        size_t last = size_t( -1 ), left = 0;
        for (Sink::Pair const &o : K.open)
        {
            unsigned char &m = K.seen[cell( o.c )];
            unsigned char const bit = orient( o.tet );
            if ( m & bit ) continue;
            if ( last != o.tet )
            {
                last = o.tet;
                corners( last, T.V, P );
                T.box( K.det[last], tolMax );
                T.planes();
            }
            int const look = T.look( o.c, tolMax );
            if ( look > 0 ) m |= bit;
            else if ( look == 0 ) K.open[left++] = o;
        }
        for (size_t i = 0; i < left; ++i)
        {
            Sink::Pair const &o = K.open[i];
            unsigned char &m = K.seen[cell( o.c )];
            unsigned char const bit = orient( o.tet );
            if ( ( m & bit ) || ( __atomic_load_n( R.caus + global( o.c ), __ATOMIC_RELAXED ) & bit ) ) { m |= bit; continue; }
            corners( o.tet, T.V, P );
            int const raw[3] = { int( lo[0] + o.c[0] ), int( lo[1] + o.c[1] ), int( lo[2] + o.c[2] ) };
            if ( clipFinds( R, P, raw ) ) m |= bit;
            ++K.nAsked;
        }
        K.open.clear();
    }

    void run()
    {
        // the block's cells and one more on every side (a point on its outermost plane may lie beyond it in the clip)
        long const lo1[3] = { lo[0] - 1, lo[1] - 1, lo[2] - 1 };
        int const n2[3] = { n[0] + 2, n[1] + 2, n[2] + 2 };
        exactSpread::Cells B;
        if ( !places( R, K, lo1, n2, B ) ) return;
        // each cell's bits so far, from the sums
        K.seen.assign( size_t( n2[0] ) * n2[1] * n2[2], 0 );
        for (int x = B.from[0]; x <= B.to[0]; ++x)
            for (int y = B.from[1]; y <= B.to[1]; ++y)
            {
                long const px = K.at[0][size_t( x )], py = K.at[1][size_t( y )];
                if ( ( px | py ) < 0 ) continue;
                uint32_t const *const from = R.caus + ( px * R.WN[1] + py ) * R.WN[2];
                unsigned char *const row = &K.seen[( size_t( x ) * n2[1] + size_t( y ) ) * n2[2]];
                for (int z = B.from[2]; z <= B.to[2]; ++z)
                {
                    long const pz = K.at[2][size_t( z )];
                    if ( pz >= 0 ) row[z] = static_cast<unsigned char>( __atomic_load_n( from + pz, __ATOMIC_RELAXED ) );
                }
            }
        // the cells a point may lie in: the lowest an axis, then minus the highest (a tetrahedron's box is then all minima)
        size_t const nPts = size_t( np[0] ) * np[1] * np[2];
        if ( K.near.size() < nPts ) K.near.resize( nPts );
        for (size_t p = 0; p < nPts; ++p)
            for (int d = 0; d < 3; ++d)
            {
                double const x = K.pt[p].x[d];
                int const c = K.pt[p].c[d];
                K.near[p][d] = x - c < tol[d] ? c - 1 : c;
                K.near[p][4+d] = c + 1 - x < tol[d] ? -c - 1 : -c;
            }
        K.open.clear();
        size_t const s = size_t( p1 ), u = size_t( p2 ), corner[8] = { 0, s, u, s + u, 1, s + 1, u + 1, s + u + 1 };
        latticeFaces::Point const *const q = K.pt.data();
        size_t i = 0;
        for (int x = 0; x < nc[0]; ++x)
            for (int y = 0; y < nc[1]; ++y)
                for (int z = 0; z < nc[2]; ++z)
                    for (int t = 0; t < 6; ++t, ++i)
                    {
                        if ( K.det[i] == 0. ) continue;                        // (it went one by one)
                        size_t const o = ( size_t( x ) * np[1] + y ) * np[2] + z;
                        size_t const v4[4] = { o, o + corner[KUHN[t][1]], o + corner[KUHN[t][2]], o + corner[7] };
                        int const *const r0 = K.near[v4[0]].data(), *const r1 = K.near[v4[1]].data();
                        int const *const r2 = K.near[v4[2]].data(), *const r3 = K.near[v4[3]].data();
                        int box[8];
                        for (int d = 0; d < 8; ++d) box[d] = std::min( std::min( r0[d], r1[d] ), std::min( r2[d], r3[d] ) );
                        unsigned char const bit = orient( i );
                        int a[3], b[3];
                        bool one = true;
                        for (int d = 0; d < 3; ++d)
                        {   // (of its box what lies in the window)
                            one = one && box[d] == -box[4+d];
                            a[d] = std::max( box[d], B.from[d] - 1 ); b[d] = std::min( -box[4+d], B.to[d] - 1 );
                        }
                        if ( one ) { K.seen[cell( box )] |= bit; continue; }     // (within one cell: always counted there)
                        Tet T;
                        bool ready = false;
                        for (int v = 0; v < 4; ++v)
                        {   // the cells of its corners, by shrinking it towards them
                            latticeFaces::Point const &p = q[v4[v]];
                            unsigned char &m = K.seen[cell( p.c )];
                            if ( m & bit ) continue;
                            if ( !ready )
                            {
                                for (int w = 0; w < 4; ++w) T.V[w] = &q[v4[w]];
                                T.box( K.det[i], tolMax );
                                ready = true;
                            }
                            if ( T.holds( p.x, p.c ) ) m |= bit;
                        }
                        int c[3];
                        for (c[0] = a[0]; c[0] <= b[0]; ++c[0])
                            for (c[1] = a[1]; c[1] <= b[1]; ++c[1])
                            {
                                if ( ( at( 0, c[0] ) | at( 1, c[1] ) ) < 0 ) continue;
                                c[2] = 0;
                                unsigned char const *const row = &K.seen[cell( c )];
                                for (c[2] = a[2]; c[2] <= b[2]; ++c[2])
                                    if ( !( row[c[2]] & bit ) && at( 2, c[2] ) >= 0 )
                                        K.open.push_back( Sink::Pair{ uint32_t( i ), { c[0], c[1], c[2] } } );
                            }
                        if ( K.open.size() > kOpen ) settle();
                    }
        settle();
        int c[3];
        for (c[0] = B.from[0] - 1; c[0] < B.to[0]; ++c[0])
            for (c[1] = B.from[1] - 1; c[1] < B.to[1]; ++c[1])
                for (c[2] = B.from[2] - 1; c[2] < B.to[2]; ++c[2])
                {
                    uint32_t const m = K.seen[cell( c )];
                    if ( m == 0 || ( at( 0, c[0] ) | at( 1, c[1] ) | at( 2, c[2] ) ) < 0 ) continue;
                    uint32_t *const to = R.caus + global( c );
                    if ( ( __atomic_load_n( to, __ATOMIC_RELAXED ) & m ) != m ) __atomic_fetch_or( to, m, __ATOMIC_RELAXED );
                }
    }
};

// A block's moments of the velocity into the sums (exact_spread.h), those of the tetrahedra that did not go one by one
void spreadMoments(Run &R, Sink &K, int const np[3], int const nc[3], long const lo[3], int const n[3], double const mass)
{
    using namespace exactSpread;
    Cells B;
    if ( !places( R, K, lo, n, B ) ) return;
    size_t const nPts = size_t( np[0] ) * np[1] * np[2];
    if ( K.corner.size() < nPts ) K.corner.resize( nPts );
    // (the velocities from the block's first point's: what rounding leaves of a tetrahedron in its cells goes with their squares)
    double const *const v0 = K.pt[0].v;
    for (size_t p = 0; p < nPts; ++p)
    {
        double const *const x = K.pt[p].x, *const v = K.pt[p].v;
        K.corner[p].x = Four{ x[0], x[1], x[2], 0. };
        K.corner[p].v = Four{ v[0] - v0[0], v[1] - v0[1], v[2] - v0[2], 1. };
    }
    SpreadBlock &S = K.spread;
    S.shape( n );
    size_t const p1 = size_t( np[1] ) * np[2], p2 = size_t( np[2] );
    size_t const corner[8] = { 0, p1, p2, p1 + p2, 1, p1 + 1, p2 + 1, p1 + p2 + 1 };
    size_t cu = 0;
    for (int i = 0; i < nc[0]; ++i)
        for (int j = 0; j < nc[1]; ++j)
            for (int k = 0; k < nc[2]; ++k, ++cu)
            {
                size_t const o = ( size_t( i ) * np[1] + j ) * np[2] + k;
                int const *const c = K.pt[o].c;
                for (int t = 0; t < 6; ++t)
                {
                    if ( K.det[6*cu + t] == 0. ) continue;
                    Corner const *V[4];
                    bool one = true, below = true, above = true;           // (of the window in z, the last axis to be cut)
                    for (int v = 0; v < 4; ++v)
                    {
                        size_t const p = o + corner[KUHN[t][v]];
                        int const *const e = K.pt[p].c;
                        V[v] = &K.corner[p];
                        one = one && e[0] == c[0] && e[1] == c[1] && e[2] == c[2];
                        below = below && e[2] < B.from[2]; above = above && e[2] > B.to[2];
                    }
                    if ( below || above ) continue;
                    if ( one ) moments( V[0]->v, V[1]->v, V[2]->v, V[3]->v, mass, S.column( c[0], c[1], c[2], c[2] )[c[2]] );
                    else spread( V, mass, B, S );
                }
            }
    flushSpread( R, K, n, Four{ v0[0] - R.vRef[0], v0[1] - R.vRef[1], v0[2] - R.vRef[2], 0. } );
}

// A box of sub-cubes (a[d] .. b[d] - 1 of the points' sub-lattice, strides s1, s2) into the window, each face and each edge
// followed once (lattice_faces.h). It is halved until its cells and its sub-cubes fit the scratch; a single sub-cube with too many
// cells goes tetrahedron by tetrahedron
constexpr double kBlockCells[3] = { 262144., 65536., 32768. }, kBlockCubes = 4096.;     // (cells: by latticeFaces::Sums)

void cubes(Run &R, Sink &K, Pt const *pts, int const s1, int const s2, int const a[3], int const b[3], double const mass,
           std::array<int,6> const &lagSign)
{
    using namespace latticeFaces;
    Sums const what = R.grad ? SUM_GRADIENT : R.mv ? SUM_VELOCITY : SUM_DENSITY;
    int const np[3] = { b[0] - a[0] + 1, b[1] - a[1] + 1, b[2] - a[2] + 1 }, nc[3] = { np[0] - 1, np[1] - 1, np[2] - 1 };
    double const nSub = double( nc[0] ) * nc[1] * nc[2];
    auto halve = [&]()
    {
        int d = 0;
        for (int e = 1; e < 3; ++e) if ( nc[e] > nc[d] ) d = e;
        int m0[3] = { a[0], a[1], a[2] }, m1[3] = { b[0], b[1], b[2] };
        m1[d] = m0[d] = a[d] + nc[d] / 2;
        cubes( R, K, pts, s1, s2, a, m1, mass, lagSign );
        cubes( R, K, pts, s1, s2, m0, b, mass, lagSign );
    };
    if ( nSub > kBlockCubes ) { halve(); return; }
    size_t const nPts = size_t( np[0] ) * np[1] * np[2];
    if ( K.pt.size() < nPts ) K.pt.resize( nPts );
    Point *const q = K.pt.data();
    double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
    size_t at = 0;
    for (int i = 0; i < np[0]; ++i)
        for (int j = 0; j < np[1]; ++j)
            for (int k = 0; k < np[2]; ++k, ++at)
            {
                Pt const &P = pts[ ( size_t( a[0] + i ) * s1 + ( a[1] + j ) ) * s2 + ( a[2] + k ) ];
                for (int d = 0; d < 3; ++d)
                {
                    double const x = ( P.x[d] - R.g0[d] ) / R.dx[d];
                    q[at].x[d] = x; q[at].v[d] = P.v[d];
                    mn[d] = std::min( mn[d], x ); mx[d] = std::max( mx[d], x );
                }
            }
    long lo[3];
    int n[3];
    for (int d = 0; d < 3; ++d)
    {   // (the last cell from the shifted coordinate, as the points' below: x - lo may round up onto the next plane)
        lo[d] = long( std::floor( mn[d] ) );
        n[d] = int( mx[d] - double( lo[d] ) + GENERIC[d] ) + 1;
    }
    if ( double( n[0] ) * n[1] * n[2] > kBlockCells[what] )
    {
        if ( nSub > 1. ) halve();
        else
        {
            Pt const *C[8];
            for (int c = 0; c < 8; ++c)
                C[c] = &pts[ ( size_t( a[0] + ( c & 1 ) ) * s1 + ( a[1] + ( ( c >> 1 ) & 1 ) ) ) * s2 + ( a[2] + ( ( c >> 2 ) & 1 ) ) ];
            for (int t = 0; t < 6; ++t)
            {
                Pt const *P[4] = { C[KUHN[t][0]], C[KUHN[t][1]], C[KUHN[t][2]], C[KUHN[t][3]] };
                depositTet( R, K, P, mass, lagSign[t] );
            }
        }
        return;
    }
    bool any[3] = { false, false, false };
    for (int d = 0; d < 3; ++d)
    {
        K.place[d].resize( size_t( n[d] ) );
        for (int i = 0; i < n[d]; ++i) any[d] |= ( K.place[d][size_t( i )] = int( placeOf( R, d, lo[d] + i ) ) ) >= 0;
    }
    bool const inside = any[0] && any[1] && any[2];
    if ( !inside )
    {   // (depositTet moves the vertices of a tetrahedron without a thickness, perhaps over a plane into the window)
        double unit = std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) );
        for (int d = 0; d < 3; ++d) unit = std::max( unit, ( mx[d] - mn[d] ) * R.dx[d] );
        for (int d = 0; d < 3; ++d)
        {
            double const by = 2. * kLine * unit / R.dx[d];
            if ( !any[d] && placeOf( R, d, long( std::floor( mn[d] - by ) ) ) < 0 && placeOf( R, d, long( std::floor( mx[d] + by ) ) ) < 0 ) return;
        }
    }
    for (size_t p = 0; p < nPts; ++p)
        for (int d = 0; d < 3; ++d) { q[p].x[d] -= double( lo[d] ); q[p].c[d] = int( q[p].x[d] ); }
    // the tetrahedra; those too thin for the faces, and all that depositTet makes thicker, go one by one
    double const dxMax = std::max( R.dx[0], std::max( R.dx[1], R.dx[2] ) ), thin = kFlat * dxMax * dxMax * dxMax / R.cellVol;
    size_t const nCubes = size_t( nc[0] ) * nc[1] * nc[2], good = K.faces.tetrahedra( what, q, np, mass, thin, K.det );
    K.nTets += (long long)( good );
    if ( good < 6 * nCubes )
        for (size_t t = 0; t < 6 * nCubes; ++t)
        {
            if ( K.det[t] != 0. ) continue;
            size_t const cu = t / 6, i = cu / ( size_t( nc[1] ) * nc[2] ), j = cu / nc[2] % nc[1], k = cu % nc[2];
            Pt const *const O = &pts[ ( ( a[0] + i ) * s1 + ( a[1] + j ) ) * s2 + ( a[2] + k ) ];
            Pt const *P[4];
            for (int v = 0; v < 4; ++v)
            {
                int const m = KUHN[t % 6][v];
                P[v] = O + ( size_t( m & 1 ) * s1 + ( ( m >> 1 ) & 1 ) ) * s2 + ( ( m >> 2 ) & 1 );
            }
            depositTet( R, K, P, mass, lagSign[t % 6] );
        }
    if ( R.caus ) Marking( R, K, &pts[ ( size_t( a[0] ) * s1 + a[1] ) * s2 + a[2] ], s1, s2, np, nc, n, lo, lagSign ).run();
    if ( !inside ) return;
    if ( R.dS ) spreadMoments( R, K, np, nc, lo, n, mass );
    Slab slab;
    slab.sums = R.sum; slab.velocity = R.mv; slab.gradient = R.grad;
    slab.ny = size_t( R.WN[1] ); slab.nz = size_t( R.WN[2] );
    slab.cellVol = R.cellVol;
    for (int d = 0; d < 3; ++d) slab.dx[d] = R.dx[d];
    slab.mean = R.cellMean;
    int const *const place[3] = { K.place[0].data(), K.place[1].data(), K.place[2].data() };
    K.nPieces += K.faces.deposit( n, place, slab, *R.locks );
}

// an element's nodes, and the points from[d] .. to[d] of its sub-lattice into pts[i][j][k] (strides s1, s2; m a spacing); element -1 is
// the last one, a box to the left, and so on
void points(Run const &R, long const ei, long const ej, long const ek, Element &E, int const from[3], int const to[3], Pt *const pts,
            size_t const s1, size_t const s2)
{
    long const eIdx[3] = { ei, ej, ek }, nE = long( R.eStart.size() );
    for (int d = 0; d < 3; ++d)
    {
        long const e = ( eIdx[d] % nE + nE ) % nE;
        E.o[d] = R.eStart[e] + ( eIdx[d] - e ) / nE * long( R.n ); E.len[d] = R.eLen[e];
    }
    for (int a = 0; a <= E.len[0]; ++a)
        for (int b = 0; b <= E.len[1]; ++b)
            for (int c = 0; c <= E.len[2]; ++c)
            {
                long idx[3];
                size_t const s = site( R, E.o[0] + a, E.o[1] + b, E.o[2] + c, idx );
                R.siteDisp( s, idx, E.node[a][b][c] );
                for (int d = 0; d < 3; ++d)
                {
                    E.node[a][b][c][3+d] = double( R.vel[3*s + d] );
                }
            }
    int const m = R.m;
    int const n0 = to[0] - from[0] + 1, n1 = to[1] - from[1] + 1, n2 = to[2] - from[2] + 1;
    // through the separable weights
    std::vector<double> w0( size_t(n0) * 4 ), w1( size_t(n1) * 4 ), w2( size_t(n2) * 4 );
    for (int i = 0; i < n0; ++i) lagrangeWeights( E.len[0], double( from[0] + i ) / m, &w0[4*i] );
    for (int i = 0; i < n1; ++i) lagrangeWeights( E.len[1], double( from[1] + i ) / m, &w1[4*i] );
    for (int i = 0; i < n2; ++i) lagrangeWeights( E.len[2], double( from[2] + i ) / m, &w2[4*i] );
    // contract z, then y, then x
    std::vector<double> A( size_t(E.len[0] + 1) * ( E.len[1] + 1 ) * n2 * 6, 0. ), B( size_t(E.len[0] + 1) * n1 * n2 * 6, 0. );
    for (int a = 0; a <= E.len[0]; ++a)
        for (int b = 0; b <= E.len[1]; ++b)
            for (int k = 0; k < n2; ++k)
            {
                double *o = &A[ ( ( size_t(a) * ( E.len[1] + 1 ) + b ) * n2 + k ) * 6 ];
                for (int c = 0; c <= E.len[2]; ++c)
                    for (int q = 0; q < 6; ++q) o[q] += w2[4*k + c] * E.node[a][b][c][q];
            }
    for (int a = 0; a <= E.len[0]; ++a)
        for (int j = 0; j < n1; ++j)
            for (int k = 0; k < n2; ++k)
            {
                double *o = &B[ ( ( size_t(a) * n1 + j ) * n2 + k ) * 6 ];
                for (int b = 0; b <= E.len[1]; ++b)
                {
                    double const *s = &A[ ( ( size_t(a) * ( E.len[1] + 1 ) + b ) * n2 + k ) * 6 ];
                    for (int q = 0; q < 6; ++q) o[q] += w1[4*j + b] * s[q];
                }
            }
    for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
            for (int k = 0; k < n2; ++k)
            {
                double s[6] = { 0., 0., 0., 0., 0., 0. };
                for (int a = 0; a <= E.len[0]; ++a)
                {
                    double const *b = &B[ ( ( size_t(a) * n1 + j ) * n2 + k ) * 6 ];
                    for (int q = 0; q < 6; ++q) s[q] += w0[4*i + a] * b[q];
                }
                Pt &P = pts[ ( size_t(i) * s1 + j ) * s2 + k ];
                double const u[3] = { double( from[0] + i ) / m, double( from[1] + j ) / m, double( from[2] + k ) / m };
                for (int d = 0; d < 3; ++d)
                {
                    P.x[d] = R.box0[d] + ( double(E.o[d]) + u[d] + R.f0[d] ) * R.h[d] + s[d];
                    P.v[d] = s[3+d];
                }
            }
}

// all of an element's points
void points(Run const &R, long const ei, long const ej, long const ek, Element &E, Pt *const pts, size_t const s1, size_t const s2)
{
    int const from[3] = { 0, 0, 0 }, to[3] = { R.eLen[ei] * R.m, R.eLen[ej] * R.m, R.eLen[ek] * R.m };
    points( R, ei, ej, ek, E, from, to, pts, s1, s2 );
}

// a box of elements [g0, g1) into the window, every face inside it cut once
void patch(Run &R, Sink &K, long const g0[3], long const g1[3], std::array<int,6> const &lagSign)
{
    int const m = R.m;
    int n[3];
    for (int d = 0; d < 3; ++d) n[d] = ( R.eStart[g1[d] - 1] + R.eLen[g1[d] - 1] - R.eStart[g0[d]] ) * m;
    size_t const s1 = size_t( n[1] ) + 1, s2 = size_t( n[2] ) + 1, all = ( size_t( n[0] ) + 1 ) * s1 * s2;
    if ( K.pts.size() < all ) K.pts.resize( all );
    Element E;
    for (long i = g0[0]; i < g1[0]; ++i)
        for (long j = g0[1]; j < g1[1]; ++j)
            for (long k = g0[2]; k < g1[2]; ++k)
                points( R, i, j, k, E, &K.pts[ ( size_t( R.eStart[i] - R.eStart[g0[0]] ) * m * s1 + ( R.eStart[j] - R.eStart[g0[1]] ) * m ) * s2
                                                + ( R.eStart[k] - R.eStart[g0[2]] ) * m ], s1, s2 );
    int const a[3] = { 0, 0, 0 };
    double const du = 1. / m;
    double const mass = R.tetMassUnit * du * du * du / 6.;
    cubes( R, K, K.pts.data(), s1, s2, a, n, mass, lagSign );
}

/* '--point-values': a box of elements [g0, g1) into the sums of the centres. The density at a point of the sub-lattice, in units of the
   mean: the Lagrangian volume of the 24 tetrahedra on it over their volume now, so the box takes a layer of sub-cubes around it along.
   (The points in cells of the grid itself, not of the block: neighbours need the same numbers, point_raster.h) */
void centres(Run const &R, Sink &K, long const g0[3], long const g1[3], std::array<int,6> const &lagSign)
{
    int const m = R.m;
    int n[3], np[3];
    for (int d = 0; d < 3; ++d) { n[d] = ( R.eStart[g1[d] - 1] + R.eLen[g1[d] - 1] - R.eStart[g0[d]] ) * m; np[d] = n[d] + 3; }
    size_t const s1 = size_t( np[1] ), s2 = size_t( np[2] ), all = size_t( np[0] ) * s1 * s2;
    if ( K.pts.size() < all ) K.pts.resize( all );
    Element E;
    long const nE = long( R.eStart.size() );
    // along an axis: the points from[d] .. to[d] of element e, the first at 'at' in the block
    int from[3], to[3], at[3];
    auto const part = [&](int const d, long const e)
    {
        int const last = R.eLen[( e + nE ) % nE] * m;
        from[d] = e < g0[d] ? last - 1 : e < g1[d] ? 0 : 1;
        to[d] = e < g0[d] ? last - 1 : e < g1[d] ? last : 1;
        at[d] = e < g0[d] ? 0 : e < g1[d] ? 1 + ( R.eStart[e] - R.eStart[g0[d]] ) * m : np[d] - 1;
    };
    for (long i = g0[0] - 1; i <= g1[0]; ++i)
        for (long j = g0[1] - 1; j <= g1[1]; ++j)
            for (long k = g0[2] - 1; k <= g1[2]; ++k)
            {
                part( 0, i ); part( 1, j ); part( 2, k );
                points( R, i, j, k, E, from, to, &K.pts[ ( size_t( at[0] ) * s1 + at[1] ) * s2 + at[2] ], s1, s2 );
            }
    K.centre.resize( 3 * all ); K.speed.resize( R.mv ? 3 * all : 0 );
    K.around.assign( all, 0. );
    for (size_t p = 0; p < all; ++p)
        for (int d = 0; d < 3; ++d)
        {
            K.centre[3*p + d] = ( K.pts[p].x[d] - R.g0[d] ) / R.dx[d];
            if ( R.mv ) K.speed[3*p + d] = K.pts[p].v[d];
        }
    if ( R.caus ) K.side.resize( 6 * size_t( n[0] ) * n[1] * n[2] );
    size_t cube = 0;
    for (int i = 0; i + 1 < np[0]; ++i)
        for (int j = 0; j + 1 < np[1]; ++j)
            for (int k = 0; k + 1 < np[2]; ++k)
            {
                bool const own = i > 0 && i <= n[0] && j > 0 && j <= n[1] && k > 0 && k <= n[2];
                size_t const o = ( size_t( i ) * s1 + j ) * s2 + k;
                size_t p[8];
                for (int b = 0; b < 8; ++b) p[b] = o + ( size_t( b & 1 ) * s1 + ( b >> 1 & 1 ) ) * s2 + ( b >> 2 );
                for (int t = 0; t < 6; ++t)
                {
                    double const *const q = &K.centre[3*p[KUHN[t][0]]];
                    double e[3][3];
                    for (int v = 0; v < 3; ++v)
                        for (int d = 0; d < 3; ++d) e[v][d] = K.centre[3*p[KUHN[t][v+1]] + d] - q[d];
                    double const det = det3( e[0], e[1], e[2] );
                    for (int v = 0; v < 4; ++v) K.around[p[KUHN[t][v]]] += std::fabs( det );
                    if ( own && R.caus ) K.side[cube++] = ( det > 0. ) == ( lagSign[t] > 0 ) ? 1 : 2;
                }
            }
    // (6 x the volume of the 24 tetrahedra on a point where the box is at rest)
    double const rest = 24. * R.h[0] * R.h[1] * R.h[2] / ( double( m ) * m * m * R.cellVol );
    for (size_t p = 0; p < all; ++p) K.around[p] = rest / std::max( K.around[p], 1e-30 * rest );
    int const first[3] = { 1, 1, 1 }, end[3] = { n[0] + 1, n[1] + 1, n[2] + 1 };
    long const corner[3] = { 0, 0, 0 };
    K.raster->cubes( K.centre.data(), R.mv ? K.speed.data() : nullptr, K.around.data(), np, first, end, corner, R.caus ? K.side.data() : nullptr );
    K.nTets += 6ll * n[0] * n[1] * n[2];
}

// one element into the window, sub-cube by sub-cube
void element(Run &R, Sink &K, long const ei, long const ej, long const ek, std::array<int,6> const &lagSign)
{
    Element E;
    int const m = R.m;
    int const n0 = R.eLen[ei] * m + 1, n1 = R.eLen[ej] * m + 1, n2 = R.eLen[ek] * m + 1;
    std::vector<Pt> pts( size_t(n0) * n1 * n2 );
    points( R, ei, ej, ek, E, pts.data(), n1, n2 );
    double const du = 1. / m;
    for (int i = 0; i + 1 < n0; ++i)
        for (int j = 0; j + 1 < n1; ++j)
            for (int k = 0; k + 1 < n2; ++k)
            {
                Pt const *C[8];
                for (int q = 0; q < 8; ++q)
                    C[q] = &pts[ ( size_t( i + ( q & 1 ) ) * n1 + ( j + ( ( q >> 1 ) & 1 ) ) ) * n2 + ( k + ( ( q >> 2 ) & 1 ) ) ];
                double const u0[3] = { i * du, j * du, k * du };
                subCube( R, K, E, C, u0, du, 0, lagSign );
            }
    if ( R.streamCap > 0 && !K.elem.empty() )
    {   // the element's records combined per (cell, cube, orientation), into the pass's
        std::sort( K.elem.begin(), K.elem.end(), [](SRec const &a, SRec const &b)
                   { return std::tie( a.part, a.cell, a.key ) < std::tie( b.part, b.cell, b.key ); } );
        SRec cur = K.elem[0];
        size_t made = 0;
        for (size_t i = 1; i <= K.elem.size(); ++i)
        {
            if ( i < K.elem.size() && K.elem[i].part == cur.part && K.elem[i].cell == cur.cell && K.elem[i].key == cur.key )
            {
                SRec const &r = K.elem[i];
                cur.mass += r.mass; cur.vol += r.vol;
                for (int j = 0; j < 3; ++j) cur.mv[j] += r.mv[j];
                continue;
            }
            K.kept[cur.part].push_back( cur );
            ++made;
            if ( i < K.elem.size() ) cur = K.elem[i];
        }
        K.elem.clear();
        R.kept->fetch_add( made, std::memory_order_relaxed );
    }
}

// An element's Eulerian extent along each axis in grid cells (raw), and one more on either side: that of its interpolant's Bernstein
// coefficients, between which it lies wherever it is cut (a straight one's are its nodes)
inline void elementSpans(Run const &R, long const ix[3], long lo[3], long hi[3])
{
    long const o[3] = { R.eStart[ix[0]], R.eStart[ix[1]], R.eStart[ix[2]] };
    int const len[3] = { R.eLen[ix[0]], R.eLen[ix[1]], R.eLen[ix[2]] };
    double f[4][4][4][3];
    for (int a = 0; a <= len[0]; ++a)
        for (int b = 0; b <= len[1]; ++b)
            for (int c = 0; c <= len[2]; ++c)
            {
                long idx[3];
                size_t const s = site( R, o[0] + a, o[1] + b, o[2] + c, idx );
                double disp[3];
                R.siteDisp( s, idx, disp );
                int const u[3] = { a, b, c };
                for (int d = 0; d < 3; ++d) f[a][b][c][d] = ( double(o[d] + u[d]) + R.f0[d] ) * R.h[d] + disp[d];
            }
    // along each axis in turn, from the values at the nodes
    int const step[3] = { 48, 12, 3 };
    double *const all = &f[0][0][0][0];
    for (int d = 0; d < 3; ++d)
    {
        if ( len[d] == 1 ) continue;
        int const e = ( d + 1 ) % 3, g = ( d + 2 ) % 3, s = step[d];
        for (int a = 0; a <= len[e]; ++a)
            for (int b = 0; b <= len[g]; ++b)
                for (int q = 0; q < 3; ++q)
                {
                    double *const v = all + a * step[e] + b * step[g] + q;
                    if ( len[d] == 2 ) { v[s] = 2. * v[s] - 0.5 * ( v[0] + v[2*s] ); continue; }
                    double const v1 = v[s], v2 = v[2*s];
                    v[s] = ( -5. * v[0] + 18. * v1 - 9. * v2 + 2. * v[3*s] ) / 6.;
                    v[2*s] = ( 2. * v[0] - 9. * v1 + 18. * v2 - 5. * v[3*s] ) / 6.;
                }
    }
    double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
    for (int a = 0; a <= len[0]; ++a)
        for (int b = 0; b <= len[1]; ++b)
            for (int c = 0; c <= len[2]; ++c)
                for (int d = 0; d < 3; ++d) { mn[d] = std::min( mn[d], f[a][b][c][d] ); mx[d] = std::max( mx[d], f[a][b][c][d] ); }
    for (int d = 0; d < 3; ++d)
    {   // (a cell more, and what the deposit moves the points of a flat tetrahedron by: kLine)
        double const from = R.box0[d] - R.g0[d], pad = R.dx[d] + 1e-3 * ( mx[d] - mn[d] );
        lo[d] = long( std::floor( ( mn[d] + from - pad ) / R.dx[d] ) );
        hi[d] = long( std::floor( ( mx[d] + from + pad ) / R.dx[d] ) ) + 1;
    }
}

// does the raw cell span [lo, hi) reach [a, b) on a periodic axis of n cells (any image)?
inline bool spanReaches(long const lo, long const hi, long const a, long const b, long const n)
{
    if ( hi - lo >= n ) return true;
    for (long k = ( lo - b ) / n - 1; k <= ( hi - a ) / n + 1; ++k)
        if ( std::max( lo, a + k * n ) < std::min( hi, b + k * n ) ) return true;
    return false;
}

// '--ps-cell-streams': what the run wrote
struct StreamsWritten { size_t records = 0, capped = 0, most = 0; };

// A pass's records into the per-stream files' form: each cell's streams, its pieces joined where their cubes are lattice neighbours of one
// orientation, heaviest first, at most K (the K-th then holds every lighter one). The number of streams of each of its 'cells' into
// 'count', the streams' values (float32 x 5) into 'file', cell by cell. The threads' lists are given back part by part.
static void writeStreams(Run const &R, std::vector<Sink> &sinks, size_t const cells, double const denNorm, std::FILE *const file,
                         uint32_t *const count, StreamsWritten &written)
{
    uint64_t const nm = uint64_t( R.n ) * uint64_t( R.m );
    // neighbours that join: 1 = the 6 across faces (default), 2 = also across edges (18), 3 = all 26
    int const adjMax = int( Env::integer( "LAMINA_CELL_STREAMS_ADJ", 1 ) );
    bool good = true;
    #pragma omp parallel
    {
        std::vector<SRec> all;
        std::vector<size_t> start, at;
        std::vector<float> text;
        std::vector<int> parent, order;
        std::vector<double> acc;
        size_t capped = 0, mx = 0;
        #pragma omp for ordered schedule(dynamic, 1)
        for (long part = 0; part < long( sinks[0].kept.size() ); ++part)
        {
            size_t const c0 = std::min( cells, size_t( part ) * R.partCells ), n = std::min( cells, c0 + R.partCells ) - c0;
            // its pieces by cell (counting sort over the threads' lists)
            start.assign( n + 1, 0 );
            for (Sink const &k : sinks) for (SRec const &r : k.kept[part]) ++start[ r.cell + 1 ];
            for (size_t c = 0; c < n; ++c) start[c+1] += start[c];
            at.assign( start.begin(), start.end() - 1 );
            all.clear();
            all.resize( start[n] );
            for (Sink &k : sinks)
            {
                for (SRec const &r : k.kept[part]) all[ at[r.cell]++ ] = r;
                std::deque<SRec>().swap( k.kept[part] );
            }
            text.clear();
            for (size_t c = 0; c < n; ++c)
            {
                SRec *const r = all.data() + start[c];
                int const k = int( start[c+1] - start[c] );
                if ( k == 0 ) continue;
                std::sort( r, r + k, [](SRec const &a, SRec const &b) { return a.key < b.key; } );
                parent.resize( k );
                for (int i = 0; i < k; ++i) parent[i] = i;
                auto find = [&](int i) { while ( parent[i] != i ) { parent[i] = parent[ parent[i] ]; i = parent[i]; } return i; };
                for (int i = 0; i < k; ++i)
                {
                    uint64_t const st = r[i].key >> 1, sg = r[i].key & 1;
                    long const ix = long( st / ( nm * nm ) ), iy = long( ( st / nm ) % nm ), iz = long( st % nm );
                    for (int dx = -1; dx <= 1; ++dx)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dz = -1; dz <= 1; ++dz)
                            {
                                int const off = std::abs( dx ) + std::abs( dy ) + std::abs( dz );
                                if ( off == 0 || off > adjMax ) continue;
                                auto wrap = [&](long v) { v %= long( nm ); return uint64_t( v < 0 ? v + long( nm ) : v ); };
                                uint64_t const nk = ( ( ( wrap( ix + dx ) * nm + wrap( iy + dy ) ) * nm + wrap( iz + dz ) ) << 1 ) | sg;
                                if ( nk < r[i].key ) continue;   // each pair once, from its lower key
                                SRec const *const f = std::lower_bound( r, r + k, nk,
                                    [](SRec const &a, uint64_t const v) { return a.key < v; } );
                                if ( f != r + k && f->key == nk )
                                {
                                    int const a = find( i ), b = find( int( f - r ) );
                                    if ( a != b ) parent[ std::max( a, b ) ] = std::min( a, b );
                                }
                            }
                }
                // the streams' sums: mass, volume, mass x velocity
                acc.assign( size_t(k) * 5, 0. );
                for (int i = 0; i < k; ++i)
                {
                    double *const s = &acc[ size_t( find( i ) ) * 5 ];
                    s[0] += r[i].mass; s[1] += r[i].vol;
                    for (int j = 0; j < 3; ++j) s[2+j] += r[i].mv[j];
                }
                order.clear();
                for (int i = 0; i < k; ++i) if ( parent[i] == i ) order.push_back( i );
                std::sort( order.begin(), order.end(), [&](int const a, int const b)
                           { return acc[5*a] != acc[5*b] ? acc[5*a] > acc[5*b] : a < b; } );
                size_t const ns = order.size();
                mx = std::max( mx, ns );
                count[c0 + c] = uint32_t( ns );
                size_t const keep = std::min( ns, size_t( R.streamCap ) );
                if ( ns > keep )
                {   // the lighter streams into the last one kept
                    ++capped;
                    double *const last = &acc[ size_t( order[keep-1] ) * 5 ];
                    for (size_t q = keep; q < ns; ++q)
                        for (int j = 0; j < 5; ++j) last[j] += acc[ size_t( order[q] ) * 5 + j ];
                }
                for (size_t q = 0; q < keep; ++q)
                {
                    double const *const s = &acc[ size_t( order[q] ) * 5 ];
                    text.push_back( float( s[0] * denNorm ) );          // the stream's rho / rho_bar in the cell
                    text.push_back( float( s[1] / R.cellVol ) );        // the cell volume it covers (fraction)
                    for (int j = 0; j < 3; ++j) text.push_back( float( s[0] > 0. ? s[2+j] / s[0] : 0. ) );   // mass-weighted velocity
                }
            }
            #pragma omp ordered
            {
                if ( std::fwrite( text.data(), sizeof(float), text.size(), file ) != text.size() ) good = false;
                written.records += text.size() / 5;
            }
        }
        #pragma omp critical
        { written.capped += capped; written.most = std::max( written.most, mx ); }
    }
    if ( !good ) throwError( "Cannot write the per-stream records." );
}

} // namespace psLattice

// The lattice run: the particles' lattice, its elements, the averaged fields ('--point-values': the plain ones, at the cell centres)
// into the output files, or into aQuantities (uQuantities).
static void psLatticeRun(DTFE_State &state, User_options &userOptions, Quantities *uQuantities, Quantities *aQuantities)
{
    using namespace psLattice;
    MESSAGE::Message message( userOptions.verboseLevel );
    auto const t0 = std::chrono::steady_clock::now();
    std::vector<Particle_data> &parts = state.particles;
    // the placed lattice kept by an earlier run (main() took the file's header): no particles were read
    std::string const cacheFile = userOptions.psLatticeCacheFile;
    bool const fromCache = !cacheFile.empty();
    // ... or the snapshot's particles already on their sites (io/lattice_sites.cc)
    std::shared_ptr<PSLatticeSites> const direct = userOptions.psLatticeSites;
    bool const fromList = !fromCache && !direct;
    size_t const N = fromList ? parts.size() : userOptions.psPresetN;
    Run R;
    R.cubic = userOptions.psElements == "cubic";
    bool const smooth = userOptions.psElements == "smooth";   // (the sites hold the smooth sheet: io/smooth_sites.cc)
    R.quadratic = userOptions.psElements == "quadratic" || R.cubic || smooth;
    R.foldLevels = R.quadratic ? userOptions.psFoldLevels : 0;   // (straight elements fold only on their faces)
    R.n = size_t( std::llround( std::cbrt( double(N) ) ) );
    R.m = latticeCut( userOptions, double( R.n ) );
    if ( R.n * R.n * R.n != N )
        throwError( "'--ps-elements ", userOptions.psElements, "' needs the particles of a cubic lattice: ", N,
                    " particles is no cube of an integer." );
    if ( R.quadratic && R.n < 3 )
        throwError( "'--ps-elements ", userOptions.psElements, "' needs at least 3 particles per side." );
    Box &box = userOptions.boxCoordinates;
    for (int d = 0; d < 3; ++d)
    {
        R.box0[d] = double( box[2*d] );
        R.L[d] = double( box[2*d+1] ) - R.box0[d];
        R.h[d] = R.L[d] / double( R.n );
        R.G[d] = userOptions.gridSize[d];
        R.g0[d] = double( userOptions.region[2*d] );
        R.dx[d] = ( double( userOptions.region[2*d+1] ) - R.g0[d] ) / double( R.G[d] );
        R.cellVol *= R.dx[d];
    }
    double worst = 0.;
    if ( fromCache )
    {
        PSLatticeCache::Header h;
        auto const tRead = std::chrono::steady_clock::now();
        if ( !PSLatticeCache::readHeader( userOptions, cacheFile, h ) || h.N != N || !PSLatticeCache::load( cacheFile, h, R.disp, R.pos, R.vel ) )
            throwError( "The lattice kept in '", cacheFile, "' could not be read (changed or cut short since the run "
                        "began). Delete it and run again: the run then reads the snapshot." );
        for (int d = 0; d < 3; ++d) R.f0[d] = h.f0[d];
        R.unit = h.unit;
        R.moved = h.moved;
        worst = h.worst;
        message << "PS-DTFE lattice run: " << ( smooth ? "the smooth sheet" : "the placed lattice" ) << " read from the cache in "
                << std::chrono::duration<double>( std::chrono::steady_clock::now() - tRead ).count() << " s\n" << MESSAGE::Flush;
    }
    else if ( direct )
    {
        for (int d = 0; d < 3; ++d) R.f0[d] = 0.;   // (the IDs' sites are the lattice's own)
        R.unit = direct->unit;
        R.moved = direct->moved;
        R.disp = std::move( direct->disp );
        R.pos = std::move( direct->pos );
        R.vel = std::move( direct->vel );
    }
    else
    {
    // the lattice's offset: the circular mean of the initial positions' fractional part, per axis (summed in fixed
    // chunks over the threads, then the chunks in order: the same sum at any thread count)
    {
        size_t const nChunk = 1024, per = ( N + nChunk - 1 ) / nChunk;
        std::vector<double> part( 6 * nChunk, 0. );
        #pragma omp parallel for schedule(dynamic, 8)
        for (long c = 0; c < long(nChunk); ++c)
        {
            double acc[6] = { 0., 0., 0., 0., 0., 0. };
            for (size_t i = size_t(c) * per; i < std::min( N, size_t(c + 1) * per ); ++i)
                for (int d = 0; d < 3; ++d)
                {
                    double const f = ( double( parts[i].lagrangianPosition(d) ) - R.box0[d] ) / R.h[d];
                    double const ang = 2. * M_PI * ( f - std::floor( f ) );
                    acc[2*d] += std::cos( ang ); acc[2*d+1] += std::sin( ang );
                }
            for (int q = 0; q < 6; ++q) part[6*size_t(c) + q] = acc[q];
        }
        for (int d = 0; d < 3; ++d)
        {
            double sc = 0., ss = 0.;
            for (size_t c = 0; c < nChunk; ++c) { sc += part[6*c + 2*d]; ss += part[6*c + 2*d + 1]; }
            double f0 = std::atan2( ss, sc ) / ( 2. * M_PI );
            // in [-0.25, 0.75): the cut lies far from 0 and 1/2, so a lattice on the sites or at the cell centres
            // always gets the same indices, and with them the same elements
            R.f0[d] = f0 - std::floor( f0 + 0.25 );
        }
    }
    R.disp.assign( 3 * N, 0. );
    R.vel.assign( 3 * N, 0.f );
    std::vector<uint8_t> seen( N, 0 );
    long long dup = 0;
    // each particle onto its site (in parallel: a site claimed twice is an error, so which claim wins does not matter)
    #pragma omp parallel for schedule(static) reduction(max:worst) reduction(+:dup)
    for (long ii = 0; ii < long(N); ++ii)
    {
        size_t const i = size_t( ii );
        long idx[3];
        for (int d = 0; d < 3; ++d)
        {
            double const u = ( double( parts[i].lagrangianPosition(d) ) - R.box0[d] ) / R.h[d] - R.f0[d];
            double const r = std::round( u );
            worst = std::max( worst, std::fabs( u - r ) );
            long k = long( r ) % long( R.n );
            if ( k < 0 ) k += long( R.n );
            idx[d] = k;
        }
        size_t const s = ( size_t(idx[0]) * R.n + size_t(idx[1]) ) * R.n + size_t(idx[2]);
        if ( __atomic_exchange_n( &seen[s], uint8_t(1), __ATOMIC_RELAXED ) ) { ++dup; continue; }
        for (int d = 0; d < 3; ++d)
        {
            double const q = R.box0[d] + ( double( idx[d] ) + R.f0[d] ) * R.h[d];
            double dd = double( parts[i].position(d) ) - q;
            dd -= R.L[d] * std::round( dd / R.L[d] );
            R.disp[3*s + d] = dd;
            R.vel[3*s + d] = float( parts[i].velocity(d) );
        }
    }
    if ( dup > 0 || worst > 0.45 )
    {
        std::ostringstream why;
        why << "'--ps-elements " << userOptions.psElements << "': the initial positions are no lattice (" << dup
            << " sites claimed twice; the largest offset from a site is " << worst << " spacings, at most 0.45 allowed).";
        throwError( why.str() );
    }
    std::vector<Particle_data>().swap( parts );   // the lattice holds what is needed
    std::vector<uint8_t>().swap( seen );
    }
    // kept for the next run with these inputs (Explore's zooms): beside the tessellations, '--tessellation-cache'
    if ( !fromCache && PSLatticeCache::eligible( userOptions ) )
    {
        PSLatticeCache::Header h;
        h.N = N;
        h.raw = !R.pos.empty();
        h.moved = R.moved;
        h.unit = R.unit;
        for (int d = 0; d < 3; ++d) h.f0[d] = R.f0[d];
        h.worst = worst;
        for (int i = 0; i < 6; ++i) h.box[i] = double( box[i] );
        h.hubble = double( userOptions.hubbleParam );
        h.scaleFactor = double( userOptions.scaleFactor );
        h.averageDensity = double( userOptions.averageDensity );
        h.averageDensityExact = userOptions.averageDensityExact;
        auto const tWrite = std::chrono::steady_clock::now();
        std::string why;
        size_t const bytes = PSLatticeCache::store( userOptions, h, R.disp, R.pos, R.vel, why );
        if ( bytes > 0 )
            message << "PS-DTFE lattice run: " << ( smooth ? "the smooth sheet" : "the placed lattice" ) << " kept in '" << PSLatticeCache::path( userOptions ) << "' ("
                    << double( bytes ) / 1e9 << " GB, " << std::chrono::duration<double>( std::chrono::steady_clock::now()
                    - tWrite ).count() << " s): the next run with these inputs reads it instead of the snapshot\n" << MESSAGE::Flush;
        else if ( !why.empty() )
        {
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << ( smooth ? "The smooth sheet" : "The placed lattice" ) << " was not kept in the tessellation cache: " << why << ". The run goes on; the next "
                    << "one reads the snapshot again.\n" << MESSAGE::EndWarning;
        }
    }
    R.tetMassUnit = 1.;                               // one site's mass; the density is normalized below
    double const rhoBar = double( N ) / ( R.L[0] * R.L[1] * R.L[2] );
    // elements per axis
    {
        long const n = long( R.n );
        if ( !R.quadratic ) for (long i = 0; i < n; ++i) { R.eStart.push_back( int(i) ); R.eLen.push_back( 1 ); }
        else
        {
            // quadratic: 2 spacings (one of 3 on an odd side); cubic: 3 spacings (the last one or two of 2)
            long i = 0;
            while ( i < n )
            {
                int const len = R.cubic ? ( ( n - i == 4 || n - i == 2 ) ? 2 : 3 ) : ( ( n - i == 3 ) ? 3 : 2 );
                R.eStart.push_back( int(i) ); R.eLen.push_back( len );
                i += len;
            }
        }
    }
    long const nE = long( R.eStart.size() );
    message << "PS-DTFE lattice run: " << R.n << "^3 ";
    if ( smooth ) message << "sites of the smooth sheet, ";
    else message << "particles on a lattice (largest offset from a site " << worst << " spacings), ";
    message << nE << "^3 " << ( R.cubic ? "tri-cubic" : R.quadratic ? "tri-quadratic" : "straight" )
            << " elements, " << R.m << " sub-cubes per spacing, " << R.foldLevels << " fold levels\n" << MESSAGE::Flush;
    // the output window (--grid-window; its cell range set by psResolveWindow), else the whole grid
    for (int d = 0; d < 3; ++d)
    {
        bool const on = userOptions.psWindowOn && userOptions.psWindowDims[d] > 0;
        R.W0[d] = on ? long( userOptions.psWindowLo[d] ) : 0;
        R.WN[d] = on ? long( userOptions.psWindowDims[d] ) : long( R.G[d] );
    }
    bool const windowed = R.WN[0] < long( R.G[0] ) || R.WN[1] < long( R.G[1] ) || R.WN[2] < long( R.G[2] );
    if ( windowed )
        message << "PS-DTFE lattice run: the window of " << R.WN[0] << "x" << R.WN[1] << "x" << R.WN[2] << " cells at ("
                << R.W0[0] << ", " << R.W0[1] << ", " << R.W0[2] << ") of the " << R.G[0] << "x" << R.G[1] << "x" << R.G[2]
                << " grid\n" << MESSAGE::Flush;
    // the elements go in groups, boxes of gs[0] x gs[1] x gs[2] of them: the x span of every group (which layers it reaches).
    // With a window, only the elements that reach it on all three axes, listed one by one (a zoom's few thousand); one by one
    // at a fine cut too, where few faces lie on an element's outside
    bool const single = windowed || R.m > kLatticeGroupMaxCut;
    long gs[3] = { 1, 1, 1 };
    if ( !single ) latticeGroup( userOptions, double( R.n ), gs );
    long const ng[3] = { ( nE + gs[0] - 1 ) / gs[0], ( nE + gs[1] - 1 ) / gs[1], ( nE + gs[2] - 1 ) / gs[2] };
    size_t const nEl = size_t(nE) * nE * nE, nGroups = size_t(ng[0]) * ng[1] * ng[2];
    // a group's elements, [lo, hi) an axis; the next group is the next along y: two threads that add to the same columns of cells, as
    // neighbours along z do, would wait for each other
    auto groupBox = [&]( size_t const g, long lo[3], long hi[3] ) {
        long const at[3] = { long( g / ( size_t(ng[1]) * ng[2] ) ), long( g % ng[1] ), long( ( g / ng[1] ) % ng[2] ) };
        for (int d = 0; d < 3; ++d) { lo[d] = at[d] * gs[d]; hi[d] = std::min( nE, lo[d] + gs[d] ); }
    };
    auto const tSpans = std::chrono::steady_clock::now();
    struct Span { uint64_t g; int32_t lo, hi; };      // a window's: the group and its raw x cells [lo, hi)
    std::vector<Span> list;
    std::vector<int32_t> spLo, spHi;
    if ( windowed )
    {
        std::vector<std::vector<Span>> found( std::max( 1, omp_get_max_threads() ) );
        #pragma omp parallel for schedule(static)
        for (long e = 0; e < long(nEl); ++e)
        {
            long const ix[3] = { e / ( nE * nE ), e % nE, ( e / nE ) % nE };   // (as groupBox)
            long lo[3], hi[3];
            elementSpans( R, ix, lo, hi );
            bool reach = true;
            for (int d = 0; d < 3 && reach; ++d) reach = spanReaches( lo[d], hi[d], R.W0[d], R.W0[d] + R.WN[d], long( R.G[d] ) );
            if ( reach ) found[ omp_get_thread_num() ].push_back( Span{ uint64_t( e ), int32_t( lo[0] ), int32_t( hi[0] ) } );
        }
        for (auto &f : found) { list.insert( list.end(), f.begin(), f.end() ); std::vector<Span>().swap( f ); }
        std::sort( list.begin(), list.end(), [](Span const &a, Span const &b) { return a.g < b.g; } );
        message << "PS-DTFE lattice run: " << list.size() << " of " << nEl << " elements reach the window (their spans in "
                << std::chrono::duration<double>( std::chrono::steady_clock::now() - tSpans ).count() << " s)\n" << MESSAGE::Flush;
    }
    else
    {
        spLo.resize( nGroups ); spHi.resize( nGroups );
        #pragma omp parallel for schedule(static)
        for (long g = 0; g < long(nGroups); ++g)
        {
            long a = LONG_MAX, b = LONG_MIN, e0[3], e1[3], ix[3];
            groupBox( size_t(g), e0, e1 );
            for (ix[0] = e0[0]; ix[0] < e1[0]; ++ix[0])
                for (ix[1] = e0[1]; ix[1] < e1[1]; ++ix[1])
                    for (ix[2] = e0[2]; ix[2] < e1[2]; ++ix[2])
                    {
                        long lo[3], hi[3];
                        elementSpans( R, ix, lo, hi );
                        a = std::min( a, lo[0] ); b = std::max( b, hi[0] );
                    }
            spLo[g] = int32_t( a ); spHi[g] = int32_t( b );
        }
    }
    size_t const nList = windowed ? list.size() : nGroups;
    auto const spanOf = [&](size_t const i) -> std::pair<long,long>
    { return windowed ? std::pair<long,long>( list[i].lo, list[i].hi ) : std::pair<long,long>( spLo[i], spHi[i] ); };
    if ( userOptions.psAnnihilation )
    {
        PSLatticePlan const plan = psLatticePlan( userOptions, double( N ), R.pos.empty() ? 36. : 24., fromList,
                                                  windowed ? double( list.capacity() * sizeof(Span) ) : -1. );
        int const nThreads = std::max( 1, omp_get_max_threads() );
        double const scratch = 8e7 * double( nThreads );         // (a thread's block of cells, its tetrahedra and pieces)
        runProgressSetPredicted( plan.peak() + scratch );
        message << "PS-DTFE lattice run: the annihilation signal to " << 100. * userOptions.psAnnihilationError << "% a cell, about "
                << ( plan.run() + scratch ) / gb::kMemory << " GB at its peak (particles " << plan.sites / gb::kMemory << ")\n" << MESSAGE::Flush;
        R.pairNorm = 1. / rhoBar;
        engineNote::tessellation( "lattice" );
        PSAnnihilationSweep sweep( userOptions, nThreads );
        sweep.perPlane = plan.perLayer;
        sweep.room = plan.room;
        R.pairs = sweep.layers.get();
        auto const lagSign = kuhnLagSign();
        std::vector<Sink> sinks( nThreads );
        for (int t = 0; t < nThreads; ++t) sinks[t].thread = t;
        sweep.run( [&](long const at, long const count)
        {
            long const x0 = R.W0[0] + at, Gx = long( R.G[0] );
            #pragma omp parallel for schedule(dynamic, 4)
            for (long i = 0; i < long(nList); ++i)
            {
                size_t const g = windowed ? size_t( list[ size_t(i) ].g ) : size_t( i );
                if ( !spanReaches( windowed ? list[ size_t(i) ].lo : spLo[g], windowed ? list[ size_t(i) ].hi : spHi[g], x0, x0 + count, Gx ) ) continue;
                long e0[3], e1[3], ix[3];
                groupBox( g, e0, e1 );
                Sink &K = sinks[ omp_get_thread_num() ];
                for (ix[0] = e0[0]; ix[0] < e1[0]; ++ix[0])
                    for (ix[1] = e0[1]; ix[1] < e1[1]; ++ix[1])
                        for (ix[2] = e0[2]; ix[2] < e1[2]; ++ix[2])
                        {
                            if ( !windowed )
                            {
                                long lo[3], hi[3];
                                elementSpans( R, ix, lo, hi );
                                if ( !spanReaches( lo[0], hi[0], x0, x0 + count, Gx ) ) continue;
                            }
                            K.key = ( ( uint64_t( ix[0] ) * uint64_t( nE ) + uint64_t( ix[1] ) ) * uint64_t( nE ) + uint64_t( ix[2] ) ) << 28;
                            element( R, K, ix[0], ix[1], ix[2], lagSign );
                        }
            }
        } );
        return;
    }
    size_t const nx = size_t( R.WN[0] ), plane = size_t( R.WN[1] ) * size_t( R.WN[2] ), nCells = nx * plane;
    R.streamCap = userOptions.psCellStreams;
    bool const streams = R.streamCap > 0;
    // the other fields Explore's zoom reads: the velocity gradient (and what is derived from it), the dispersion, caustics
    bool const atCentres = userOptions.psPointValues;
    Field const &af = atCentres ? userOptions.uField : userOptions.aField;
    bool const wantGrad = af.velocity_gradient || af.velocity_divergence || af.velocity_shear || af.velocity_vorticity;
    bool const wantDisp = af.velocity_dispersion;
    bool const wantCaus = userOptions.psCaustics;
    bool const wantVel = af.velocity;
    // the planes' sums: 2 doubles a cell (+3 velocity, +9 gradient, +10 dispersion, +1 caustic word; and the per-stream records), of as
    // many planes at a time as the memory left takes. Where that is not what the run needs, it goes in passes over some of the planes each
    static_assert( sizeof(SRec) == size_t( kLatticeSRecBytes ), "ps_lattice_plan.h kLatticeSRecBytes" );
    PSLatticePlan plan = psLatticePlan( userOptions, double( N ), R.pos.empty() ? 36. : 24., fromList,
                                        double( windowed ? list.capacity() * sizeof(Span) : nGroups * 2 * sizeof(int32_t) ) );
    PlaneRing ring( R.W0[0], long( R.G[0] ) );
    size_t passes = 0, perPass, needed;
    do
    {
        ++passes;
        perPass = ( nx + passes - 1 ) / passes;
        needed = streams ? perPass : 1;                        // (the records of a pass are sorted when it is over)
        for (size_t s0 = 0; s0 < nx && !streams; s0 += perPass)
        {
            ring.plan( s0, std::min( nx, s0 + perPass ), nList, spanOf );
            needed = std::max( needed, ring.need() );
        }
    } while ( needed > plan.most );
    passes = ( nx + perPass - 1 ) / perPass;
    size_t const layers = plan.layers = std::min( { perPass, plan.most, needed + 8 + 2 * size_t( std::max( 1, omp_get_max_threads() ) ) } );   // (some for the items under way)
    message << "PS-DTFE lattice run: about " << plan.run() / gb::kMemory << " GB at its peak (particles " << plan.sites / gb::kMemory << ", grids "
            << plan.grids / gb::kMemory << ", the sums of " << layers << " of " << nx << " x layers at a time " << plan.perLayer * double( layers ) / gb::kMemory
            << ")";
    if ( plan.read > plan.run() )
        message << "; " << ( smooth ? "the smooth sheet took " : "the particle list took " ) << plan.read / gb::kMemory << " GB while it was "
                << ( smooth ? "made" : "read" );
    message << "\n" << MESSAGE::Flush;
    shortSplitLines( userOptions, "", plan.peak(), 0. );
    runProgressSetPredicted( plan.peak() );
    if ( plan.run() > autoTunePhysicalRAM() )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "This run needs more memory than this computer has (" << autoTunePhysicalRAM() / gb::kMemory << " GB): choose "
                << ( plan.files ? "fewer fields or a coarser '--grid'" : "fewer fields, a coarser '--grid', or '--scratch-dir' (the full grids in files on a fast disk)" )
                << ".\n" << MESSAGE::EndWarning;
    }
    ZeroPages<double> const sum( 2 * layers * plane ), mv( wantVel || wantGrad ? 3 * layers * plane : 0 ), grad( wantGrad ? 9 * layers * plane : 0 ),
                            dW( wantDisp ? layers * plane : 0 ), dM( wantDisp ? 3 * layers * plane : 0 ), dS( wantDisp ? 6 * layers * plane : 0 );
    ZeroPages<uint32_t> const caus( wantCaus ? layers * plane : 0 );
    R.sum = sum.data(); R.mv = mv.data(); R.grad = grad.data(); R.dW = dW.data(); R.dM = dM.data(); R.dS = dS.data(); R.caus = caus.data();
    // the fields: each plane straight into the output files as it is done, or into the run's grids
    PlaneOutput out( userOptions, af, atCentres ? PlaneOutput::CENTRES : PlaneOutput::ELEMENTS, atCentres ? *uQuantities : *aQuantities, plan.files, nx, plane, omp_get_max_threads() );
    out.copy( plan.copies );
    // the mean velocity of the sites, from which the dispersion's sums take theirs, and the sites without a finite one (in
    // chunks, added up in order: the same at any thread count)
    size_t lost = 0;
    if ( ( wantVel || wantGrad || wantDisp ) && !atCentres )
    {
        size_t const chunk = size_t(1) << 20, chunks = ( N + chunk - 1 ) / chunk;
        std::vector<std::array<double,4>> part( chunks );
        #pragma omp parallel for schedule(static)
        for (long c = 0; c < long( chunks ); ++c)
        {
            std::array<double,4> a = {};
            for (size_t i = size_t( c ) * chunk; i < std::min( N, size_t( c + 1 ) * chunk ); ++i)
            {
                float const *const v = &R.vel[3*i];
                if ( !( std::isfinite( v[0] ) && std::isfinite( v[1] ) && std::isfinite( v[2] ) ) ) { a[3] += 1.; continue; }
                for (int d = 0; d < 3; ++d) a[d] += double( v[d] );
            }
            part[size_t( c )] = a;
        }
        std::array<double,4> all = {};
        for (auto const &a : part) for (int d = 0; d < 4; ++d) all[d] += a[d];
        lost = size_t( all[3] );
        for (int d = 0; d < 3 && lost < N; ++d) R.vRef[d] = all[d] / double( N - lost );
    }
    if ( lost > 0 )
        message << "PS-DTFE lattice run: " << lost << " particles have no finite velocity: the run goes tetrahedron by tetrahedron, "
                << "so that only the cells they reach have none\n" << MESSAGE::Flush;
    // each face cut once (lattice_faces.h), where the sums are the density's, the volume's, the velocity's and its gradient's;
    // the records and refined folds take the elements tetrahedron by tetrahedron
    bool const sharedFaces = !atCentres && R.foldLevels == 0 && !streams && lost == 0 && !Env::isSet( "LAMINA_TEST_LATTICE_TETS" );
    auto const lagSign = kuhnLagSign();
    int const nThreads = std::max( 1, omp_get_max_threads() );
    std::vector<Sink> sinks( nThreads );
    // per-stream output: the number of streams per cell (uint32) and their records, cell by cell (float32 x 5)
    std::vector<uint32_t> nStreams;
    std::FILE *recFile = nullptr;
    StreamsWritten written;
    std::string const recName = userOptions.outputFilename + ".a_stream_rec", cntName = userOptions.outputFilename + ".a_stream_n";
    if ( streams )
    {
        nStreams.assign( nCells, 0u );
        recFile = std::fopen( recName.c_str(), "wb" );
        if ( !recFile ) throwError( "Cannot write the per-stream records '", recName, "'." );
    }
    double const denNorm = 1. / ( rhoBar * R.cellVol );
    out.denNorm = atCentres ? 1. : denNorm;
    R.cellMean = rhoBar * R.cellVol;
    latticeFaces::ColumnLocks locks;
    R.locks = &locks;
    pointRaster::Planes centrePlanes;
    pointRaster::Locks centreLocks;
    if ( atCentres )
    {
        for (int d = 0; d < 3; ++d)
        {
            centrePlanes.n[d] = long( R.G[d] ); centrePlanes.first[d] = R.W0[d]; centrePlanes.cells[d] = R.WN[d];
            centrePlanes.perCell[d] = 1. / R.dx[d];
        }
        centrePlanes.stride[0] = plane; centrePlanes.stride[1] = size_t( R.WN[2] ); centrePlanes.stride[2] = 1;
        centrePlanes.sum = R.sum; centrePlanes.velocity = R.mv; centrePlanes.gradient = R.grad; centrePlanes.bits = R.caus;
        for (Sink &K : sinks) K.raster.reset( new pointRaster::Raster( centrePlanes, centreLocks ) );
    }
    std::atomic<size_t> kept{ 0 };
    R.kept = &kept;
    // progress: the share done of the groups, over all passes, in the log and the progress sidecar every 60 s
    double work = 0.;                                          // (a group once for each pass that it reaches)
    for (size_t pass = 0; pass < passes; ++pass)
    {
        ring.plan( pass * perPass, std::min( nx, ( pass + 1 ) * perPass ), nList, spanOf );
        work += double( ring.items() );
    }
    std::atomic<long> elDone{ 0 };
    std::mutex progressMutex;
    auto const tLoop = std::chrono::steady_clock::now();
    auto lastReport = tLoop;
    runProgressPhase( "lattice", 0, 1000 );
    auto report = [&]( size_t const pass ) {
        std::unique_lock<std::mutex> lock( progressMutex, std::try_to_lock );
        if ( !lock.owns_lock() ) return;
        auto const now = std::chrono::steady_clock::now();
        if ( now - lastReport < std::chrono::seconds( 60 ) ) return;
        lastReport = now;
        double const f = std::min( 1., double( elDone.load() ) / std::max( 1., work ) );
        double const el = std::chrono::duration<double>( now - tLoop ).count();
        double const eta = f > 0. ? el * ( 1. - f ) / f : -1.;
        std::ostringstream line;
        line.setf( std::ios::fixed ); line.precision( 0 );
        line << "\t lattice run: " << 100. * f << "%";
        if ( passes > 1 ) line << " (pass " << pass + 1 << " of " << passes << ")";
        line << ", " << el / 60. << " min so far";
        if ( eta >= 0. ) line << ", about " << eta / 60. << " min left";
        MESSAGE::Message( MESSAGE::brief( userOptions.verboseLevel ) ) << line.str() << "\n" << MESSAGE::Flush;
        runProgressPhase( "lattice", long( 1000. * f ), 1000, eta );
    };
    size_t recordsMade = 0;
    for (size_t pass = 0, next = 0; next < nx && !out.failed(); ++pass)
    {
        R.s0 = next; R.s1 = std::min( nx, next + perPass );
        if ( passes > 1 ) ring.plan( R.s0, R.s1, nList, spanOf );
        ring.places( std::min( layers, R.s1 - R.s0 ), streams );
        R.slot = ring.slot.data();
        centrePlanes.first[0] = R.W0[0] + long( R.s0 ); centrePlanes.cells[0] = long( R.s1 - R.s0 ); centrePlanes.slot = R.slot;
        PlaneSums sums = R;
        if ( atCentres ) sums.cellVol = 1.;                    // (the streams are counted, not their volumes)
        auto const clear = [&](size_t const c)
        {
            std::memset( static_cast<void*>( R.sum + 2 * c ), 0, 2 * plane * sizeof( double ) );
            for (auto const &a : { std::pair<double*, size_t>( R.mv, 3 ), { R.grad, 9 }, { R.dW, 1 }, { R.dM, 3 }, { R.dS, 6 } })
                if ( a.first ) std::memset( static_cast<void*>( a.first + a.second * c ), 0, a.second * plane * sizeof( double ) );
            if ( R.caus ) std::memset( static_cast<void*>( R.caus + c ), 0, plane * sizeof( uint32_t ) );
        };
        auto const finish = [&](size_t const p, size_t const at)
        {
            out.plane( p, sums, at * plane, omp_get_thread_num() );
            clear( at * plane );
        };
        // the per-stream records are kept until the pass is over. How many there will be shows only as the elements are cut (haloes): a pass
        // with more than the memory planned holds is given up, and done again over fewer planes
        size_t const nPlanes = R.s1 - R.s0, cells = nPlanes * plane, nParts = streams ? std::min( cells, size_t( 16 * nThreads ) ) : 0;
        size_t const room = streams && nPlanes > 1 ? plan.records( nPlanes ) : size_t( -1 );
        std::vector<Counts> const before( sinks.begin(), sinks.end() );
        if ( streams )
        {
            R.partCells = ( cells + nParts - 1 ) / nParts;
            kept = 0;
            for (Sink &K : sinks) K.kept.resize( nParts );
        }
        // (elements one by one: several at a time)
        size_t const many = ( ( sharedFaces || atCentres ) && !single ) || streams ? 1 : 4;
        #pragma omp parallel
        {
            Sink &K = sinks[ omp_get_thread_num() ];
            size_t from, to;
            while ( !out.failed() && kept.load( std::memory_order_relaxed ) <= room && ring.take( many, from, to, spanOf ) )
                for (size_t o = from; o < to; ++o)
                {
                    long e0[3], e1[3], ix[3];
                    size_t const i = ring.item( o );
                    groupBox( windowed ? size_t( list[i].g ) : i, e0, e1 );
                    if ( atCentres ) centres( R, K, e0, e1, lagSign );
                    else if ( sharedFaces ) patch( R, K, e0, e1, lagSign );
                    else
                        for (ix[0] = e0[0]; ix[0] < e1[0]; ++ix[0])
                            for (ix[1] = e0[1]; ix[1] < e1[1]; ++ix[1])
                                for (ix[2] = e0[2]; ix[2] < e1[2]; ++ix[2])
                                {
                                    if ( nPlanes < nx && !windowed )    // (and this element?)
                                    {
                                        long lo[3], hi[3], image[2][2];
                                        elementSpans( R, ix, lo, hi );
                                        if ( ring.ranges( lo[0], hi[0], image ) == 0 ) continue;
                                    }
                                    element( R, K, ix[0], ix[1], ix[2], lagSign );
                                }
                    ring.done( o, spanOf, finish );
                    // (counted 64 at a time: one shared counter per group could hold the threads up)
                    if ( ++K.nDone % 64 == 0 ) { elDone.fetch_add( 64, std::memory_order_relaxed ); report( pass ); }
                }
        }
        if ( out.failed() ) break;
        if ( !streams )
        {
            ring.untouched( finish );
            next = R.s1;
            continue;
        }
        size_t const was = perPass;
        double const cut = double( ring.items() );
        if ( kept > room )
        {
            // over as many of its planes as have room for their records so far, no further than the next element's first one (or a
            // quarter of them): those before it have all theirs
            size_t part = 0, held = 0;
            for (; part < nParts; ++part)
            {
                for (Sink const &K : sinks) held += K.kept[part].size();
                if ( double( held ) > 0.9 * double( room ) ) break;
            }
            size_t const fit = std::min( part * R.partCells / plane, std::max( ring.before( spanOf ), nPlanes / 4 ) );
            perPass = std::max( size_t( 1 ), std::min( nPlanes - 1, fit ) );
            #pragma omp parallel for schedule(static)
            for (long p = 0; p < long( nPlanes ); ++p) clear( size_t( p ) * plane );
            for (int t = 0; t < nThreads; ++t) { static_cast<Counts&>( sinks[t] ) = before[t]; sinks[t].kept.clear(); }
            message << "\t lattice run: more per-stream records than planned in " << nPlanes << " x layers, again with " << perPass << "\n" << MESSAGE::Flush;
        }
        else
        {
            #pragma omp parallel for schedule(dynamic)
            for (long p = long( R.s0 ); p < long( R.s1 ); ++p) finish( size_t( p ), size_t( p ) - R.s0 );
            writeStreams( R, sinks, cells, denNorm, recFile, nStreams.data() + R.s0 * plane, written );
            recordsMade += kept;
            next = R.s1;
            // the next pass by what this one made
            double const fit = 0.8 * double( plan.records( nPlanes ) ) * double( nPlanes ) / double( std::max<size_t>( 1, kept ) );
            perPass = std::max( size_t( 1 ), std::min( { layers, 2 * nPlanes, size_t( std::min( fit, 1e9 ) ) } ) );
        }
        if ( perPass != was && next < nx )
        {
            size_t const left = ( nx - next + perPass - 1 ) / perPass;
            passes = pass + 1 + left;
            work = double( elDone.load() ) + cut * double( left );
        }
    }
    long long nTets = 0, nRefined = 0, nFlat = 0, nPieces = 0, nOneCell = 0, nAsked = 0;
    for (auto const &k : sinks)
    {
        nTets += k.nTets; nRefined += k.nRefined; nFlat += k.nFlat; nPieces += k.nPieces; nOneCell += k.nOneCell;
        nAsked += k.nAsked;
    }
    double const secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    engineNote::tessellation( smooth ? "smooth sheet" : "lattice by layers" );
    engineNote::deposit( atCentres ? "cell centres" : sharedFaces ? "shared faces" : "cell by cell" );
    message << "PS-DTFE lattice run: " << nTets << " straight sub-tetrahedra (" << nRefined
            << " sub-cubes refined at folds, " << nFlat << " flat ones thickened), ";
    if ( atCentres )
    {
        size_t rows = 0, found = 0;
        for (auto const &k : sinks) { rows += k.raster->rep.rows; found += k.raster->rep.centres; }
        message << "their values at the cell centres (" << found << " of them in " << rows << " columns), ";
    }
    else if ( sharedFaces )
    {
        message << "each face cut once, " << nPieces << " sums into cells, ";
        if ( wantCaus ) message << nAsked << " cells asked from the clip for the caustic bits, ";
    }
    else message << nPieces << " cell pieces (" << nOneCell << " sub-tetrahedra within one cell), ";
    if ( streams ) message << recordsMade << " cube pieces, ";
    if ( passes > 1 ) message << passes << " passes of " << ( streams ? "up to " : "" ) << ( streams ? layers : perPass ) << " x layers";
    else message << "one pass, the sums of " << layers << " x layers at a time";
    message << "; mean rho/rho_bar " << out.mean() << "; " << secs << " s\n" << MESSAGE::Flush;
    out.check();
    if ( streams )
    {
        std::fclose( recFile );
        std::FILE *cf = std::fopen( cntName.c_str(), "wb" );
        if ( !cf || std::fwrite( nStreams.data(), sizeof(uint32_t), nStreams.size(), cf ) != nStreams.size() )
            throwError( "Cannot write the per-stream counts '", cntName, "'." );
        std::fclose( cf );
        message << "PS-DTFE per-stream records: " << written.records << " (" << double( written.records ) / double( nStreams.size() )
                << " a cell, " << written.records * 20 + nStreams.size() * 4 << " bytes), at most " << written.most
                << " streams in a cell, " << written.capped << " cells over the cap of " << R.streamCap << " -> '" << cntName
                << "' (uint32 per cell) and '" << recName << "' (float32 x 5 per stream: rho/rho_bar, volume fraction, "
                << "vx vy vz)\n" << MESSAGE::Flush;
        psCellStreamMaps( userOptions );
    }
    userOptions.outputsWritten = out.finish();
}

#endif // NO_DIM==3
