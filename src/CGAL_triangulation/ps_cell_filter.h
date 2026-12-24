/* Shared PS-DTFE per-cell filter chain (dummy skip, partition ownership, hull handling, wrap, degeneracy test). Every
   consumer (grid deposit, GPU extraction, point evaluation) must classify borderline cells IDENTICALLY, so the chain
   lives here once and runs the same arithmetic in the same precision. */

#ifndef PS_CELL_FILTER_HEADER
#define PS_CELL_FILTER_HEADER

#ifdef PHASE_SPACE   // both consumers (ps_interpolation.cc, ps_point_eval.cc) are PS-only

#include <algorithm>

// Geometry of a cell that passed psFilterCell().
struct PSCellGeometry
{
    PosReal   eulerPos[NO_DIM+1][NO_DIM]; // Eulerian vertex positions, minimum-image wrapped
    double Ax[NO_DIM][NO_DIM];         // Eulerian edge matrix (rows = vertices 1..NO_DIM relative to vertex 0)
    double cellDet;                    // determinant(Ax)
    double cellAbsDet;                 // |cellDet|
    Real   posMatInv[NO_DIM][NO_DIM];  // matrixInverse(Ax); filled only when checkSingularInverse is true
    bool   useVolumeRatioDensity;      // zero/negative-density hull vertex found (kept: non-periodic cloud surface)
    // --ps-flat-tets: the tetrahedron was flatter than DEGENERATE_DET_TOL and is kept THICKENED (psThickenFlat): 'flat';
    // or it fell below the tolerance and was dropped (the option off, or exactly coplanar): 'flatDropped'
    bool   flat = false;
    bool   flatDropped = false;
};

// --ps-flat-tets: how far psThickenFlat may move a corner of the tetrahedron with these edges off its first corner, or a little more;
// 0 for one that is not flat
inline double psThickenReach(double const (&e)[NO_DIM][NO_DIM])
{
    double longest = 0., area = 0.;                       // (squared; twice the largest face's area, in 2D the longest edge)
    for (int v = 0; v < NO_DIM; ++v)
    {
        double const *const p = e[v], *const q = e[( v + 1 ) % NO_DIM];
        double own = 0., across = 0.;
        for (int d = 0; d < NO_DIM; ++d) { own += p[d] * p[d]; across += ( p[d] - q[d] ) * ( p[d] - q[d] ); }
        longest = std::max( longest, std::max( own, across ) );
#if NO_DIM==3
        double const n[3] = { p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0] };
        area = std::max( area, n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
#endif
    }
#if NO_DIM!=3
    area = longest;
#endif
    double const edge3 = longest * std::sqrt( longest );
    double m[NO_DIM][NO_DIM];
    for (int v = 0; v < NO_DIM; ++v) for (int d = 0; d < NO_DIM; ++d) m[v][d] = e[v][d];
    if ( !( std::fabs( determinant( m ) ) < 1.1e-6 * edge3 ) || !( area > 0. ) ) return 0.;     // (psFilterCell's DEGENERATE_DET_TOL)
    return 2.2e-6 * edge3 / std::sqrt( area );
}

// --ps-flat-tets: a tetrahedron flatter than the degeneracy tolerance is a piece of the sheet at a fold, squashed to (nearly)
// zero thickness: dropping it moves its mass (to its neighbours through the vertex degrees under --ps-vertex-mass, else out
// of the grid). Kept instead, it is stretched along its own normal about its centroid until |det| = target: the edge
// matrix's component along the normal scales by s, so the determinant scales by exactly s, the shape in the plane
// (and so where its mass lies, up to the new thickness) stays, and a kept flat tet passes every later test as a tet at
// the tolerance does (the inverse's relative test, the GPU kernels' float re-check). Its mass is the tet's own, whatever
// its volume, so the deposit shares it out by the volume pieces of the thickened tet: in the limit, by the area its thin
// slab covers in each cell. False (nothing changed) for an exactly coplanar tetrahedron, which has no normal profile.
inline bool psThickenFlat(PSCellGeometry &g, double const target)
{
    if ( !( g.cellAbsDet > 0. ) || !( target > g.cellAbsDet ) ) return false;
#if NO_DIM==3
    // the normal: the largest of the edge pairs' cross products (any well-conditioned pair gives the same plane)
    double n[3] = { 0., 0., 0. }, best = -1.;
    for (int a = 0; a < 3; ++a)
    {
        int const b = (a + 1) % 3;
        double const c[3] = { g.Ax[a][1]*g.Ax[b][2] - g.Ax[a][2]*g.Ax[b][1],
                              g.Ax[a][2]*g.Ax[b][0] - g.Ax[a][0]*g.Ax[b][2],
                              g.Ax[a][0]*g.Ax[b][1] - g.Ax[a][1]*g.Ax[b][0] };
        double const c2 = c[0]*c[0] + c[1]*c[1] + c[2]*c[2];
        if ( c2 > best ) { best = c2; n[0] = c[0]; n[1] = c[1]; n[2] = c[2]; }
    }
    if ( !( best > 0. ) ) return false;
    double const inv = 1. / std::sqrt( best );
    for (int d = 0; d < 3; ++d) n[d] *= inv;
#else
    // 2D: the line's normal from its longest edge
    int lo = 0;
    double l0 = g.Ax[0][0]*g.Ax[0][0] + g.Ax[0][1]*g.Ax[0][1], l1 = g.Ax[1][0]*g.Ax[1][0] + g.Ax[1][1]*g.Ax[1][1];
    if ( l1 > l0 ) { lo = 1; l0 = l1; }
    if ( !( l0 > 0. ) ) return false;
    double n[2] = { -g.Ax[lo][1] / std::sqrt( l0 ), g.Ax[lo][0] / std::sqrt( l0 ) };
#endif
    double const s = target / g.cellAbsDet;
    // heights above the plane through the centroid (in the vertex-0 frame: vertex 0 at the origin)
    double c[NO_DIM] = {};
    for (int v = 0; v < NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d) c[d] += g.Ax[v][d] / double(NO_DIM + 1);
    double h[NO_DIM+1];
    h[0] = 0.;
    for (int d = 0; d < NO_DIM; ++d) h[0] -= c[d] * n[d];
    for (int v = 0; v < NO_DIM; ++v)
    {
        h[v+1] = 0.;
        for (int d = 0; d < NO_DIM; ++d) h[v+1] += ( g.Ax[v][d] - c[d] ) * n[d];
    }
    PosReal p[NO_DIM+1][NO_DIM];
    for (int v = 0; v <= NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d)
            p[v][d] = g.eulerPos[v][d] + PosReal( ( s - 1. ) * h[v] * n[d] );
    for (int v = 0; v <= NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d) g.eulerPos[v][d] = p[v][d];
    for (int v = 0; v < NO_DIM; ++v)
        for (int i = 0; i < NO_DIM; ++i)
            g.Ax[v][i] = double(g.eulerPos[v+1][i]) - double(g.eulerPos[0][i]);
    g.cellDet = determinant(g.Ax);
    g.cellAbsDet = std::fabs(g.cellDet);
    return g.cellAbsDet >= target * 0.5;
}

// Partition ownership: a cell is kept only if its Lagrangian centroid lies in the primary box, decided per edge as
// sum_v (x_v - lo) >= 0 and sum_v (x_v - hi) < 0. Each x_v - edge is exact in double, and so is the sum where the
// answer is close, in any vertex order: a tetrahedron and its periodic copy (exact shift by L) get complementary
// answers bit for bit. (Summing the raw coordinates first can round: both or neither owned.)
template <class CellT>
inline bool psCellOwned(CellT &cell, User_options &userOptions)
{
    if ( userOptions.lagrangianRegion.isNullBox() ) return true;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const lo = double(userOptions.lagrangianRegion[2*d]);
        double const hi = double(userOptions.lagrangianRegion[2*d+1]);
        double sLo = 0., sHi = 0.;
        for (int v = 0; v <= NO_DIM; ++v)
        {
            double const x = double(cell->vertex(v)->point()[d]);
            sLo += x - lo;
            sHi += x - hi;
        }
        if ( sLo < 0. || sHi >= 0. ) return false;
    }
    return true;
}

// Runs the filter chain on one cell; false = skip it, else 'g' holds the wrapped geometry. checkSingularInverse also
// drops a zero matrixInverse() (it reads as "inside" for the whole bbox; the Metal kernel mirrors it, keep the two in step).
// skipOwnership keeps every chart-independent filter but not the ownership tiling (vertex degrees count globally).
// No early rejection (the default of psFilterCell's last argument).
struct PSNoEarlyReject { bool operator()(PosReal const (&)[NO_DIM+1][NO_DIM]) const { return false; } };

// earlyReject(eulerPos) drops a cell on its wrapped positions alone, before the edge matrix (default: none).
// CellT: a CGAL Cell_handle, or a view with the same reads (cell->vertex(v)->point()[d], ->info().density(), ...), such as a
// flat mesh's cell (ps_flat_mesh.h): the same arithmetic on the same numbers, so the same answer.
template <class CellT, class EarlyReject = PSNoEarlyReject>
inline bool psFilterCell(CellT &cell,
                         User_options &userOptions,
                         Box &boxCoordinates,
                         bool const checkSingularInverse,
                         size_t *nDegenerateInverse,
                         PSCellGeometry &g,
                         bool const skipOwnership = false,
                         EarlyReject const &earlyReject = EarlyReject())
{
#ifdef TEST_PADDING
    // Skip cells touching a dummy padding vertex.
    {
        bool hasDummy = false;
        for (int v = 0; v <= NO_DIM; ++v)
            if (cell->vertex(v)->info().isDummy()) { hasDummy = true; break; }
        if (hasDummy) { return false; }
    }
#endif

    if ( !skipOwnership && !psCellOwned( cell, userOptions ) ) { return false; }

    // Non-periodic clouds (--ps-alpha-shape): keep only tetrahedra whose Lagrangian circumradius is at most
    // psLagAlphaRadius, dropping hull slivers. A function of the four vertices only, and a tetrahedron within the cut
    // is in a partition's triangulation exactly when in the global one (the plan pads by >= 4 cuts). Applies with
    // skipOwnership too.
    if ( userOptions.psLagAlphaRadius > 0. )
    {
#if NO_DIM==3
        double e[3][3];
        for (int v = 0; v < 3; ++v)
            for (int d = 0; d < 3; ++d)
                e[v][d] = double(cell->vertex(v+1)->point()[d]) - double(cell->vertex(0)->point()[d]);
        auto cross = [](double const *a, double const *b, double *c)
        { c[0] = a[1]*b[2] - a[2]*b[1]; c[1] = a[2]*b[0] - a[0]*b[2]; c[2] = a[0]*b[1] - a[1]*b[0]; };
        double bc[3], ca[3], ab[3];
        cross(e[1], e[2], bc); cross(e[2], e[0], ca); cross(e[0], e[1], ab);
        double const den = 2. * (e[0][0]*bc[0] + e[0][1]*bc[1] + e[0][2]*bc[2]);
        double n2[3];
        for (int v = 0; v < 3; ++v) n2[v] = e[v][0]*e[v][0] + e[v][1]*e[v][1] + e[v][2]*e[v][2];
        double num2 = 0.;
        for (int d = 0; d < 3; ++d)
        {
            double const c = n2[0]*bc[d] + n2[1]*ca[d] + n2[2]*ab[d];
            num2 += c*c;
        }
        // circumradius = |num| / |den|; a flat tetrahedron (den -> 0) is beyond any cut
        double const a = userOptions.psLagAlphaRadius;
        if ( !( num2 <= a*a * den*den ) || den == 0. ) { return false; }
#else
        double const p0x = cell->vertex(0)->point()[0], p0y = cell->vertex(0)->point()[1];
        double const ax = cell->vertex(1)->point()[0] - p0x, ay = cell->vertex(1)->point()[1] - p0y;
        double const bx = cell->vertex(2)->point()[0] - p0x, by = cell->vertex(2)->point()[1] - p0y;
        double const den = 2. * (ax*by - ay*bx);
        double const ux = by*(ax*ax + ay*ay) - ay*(bx*bx + by*by), uy = ax*(bx*bx + by*by) - bx*(ax*ax + ay*ay);
        double const a = userOptions.psLagAlphaRadius;
        if ( !( ux*ux + uy*uy <= a*a * den*den ) || den == 0. ) { return false; }
#endif
    }

    // zero/negative-density vertex sits on the Lagrangian convex hull. Periodic: artefact, drop the
    // cell. Non-periodic: real cloud surface, give it a constant volume-ratio density (avgDensity * V_Lag/V_Eul).
    g.useVolumeRatioDensity = false;
    {
        bool hasBadVertex = false;
        for (int v = 0; v <= NO_DIM; ++v)
            if (cell->vertex(v)->info().density() <= Real(0.)) { hasBadVertex = true; break; }
        if (hasBadVertex)
        {
            if ( userOptions.periodic ) { return false; }
            g.useVolumeRatioDensity = true;
        }
    }

    // Gather the Eulerian positions; the minimum-image wrap below keeps boundary cells from spanning the periodic box.
    for (int v = 0; v <= NO_DIM; ++v)
        for (int d = 0; d < NO_DIM; ++d)
            g.eulerPos[v][d] = cell->vertex(v)->info().eulerianPosition(d);

    if ( userOptions.periodic )
    {
        PosReal boxLen[NO_DIM];
        for (int d = 0; d < NO_DIM; ++d)
            boxLen[d] = PosReal(boxCoordinates[2*d+1]) - PosReal(boxCoordinates[2*d]);

        // Wrap vertices 1..NO_DIM to their nearest image of vertex 0.
        for (int v = 1; v <= NO_DIM; ++v)
            for (int d = 0; d < NO_DIM; ++d)
            {
                PosReal diff = g.eulerPos[v][d] - g.eulerPos[0][d];
                if (diff >  boxLen[d] * PosReal(0.5)) g.eulerPos[v][d] -= boxLen[d];
                if (diff < -boxLen[d] * PosReal(0.5)) g.eulerPos[v][d] += boxLen[d];
            }
    }

    if ( earlyReject(g.eulerPos) ) { return false; }

    // Eulerian edge matrix (rows = vertices 1..NO_DIM relative to vertex 0, possibly wrapped).
    for (int v = 0; v < NO_DIM; ++v)
        for (int i = 0; i < NO_DIM; ++i)
            g.Ax[v][i] = double(g.eulerPos[v+1][i]) - double(g.eulerPos[0][i]);

    g.cellDet = determinant(g.Ax);
    g.cellAbsDet = std::fabs(g.cellDet);

    // Drop degenerate cells: |det| < tol * edge^3. The edge scale is the LARGEST over the vertices of the mean squared
    // edge length there, a function of the tetrahedron and not of CGAL's labelling (vertex 0 follows the insertion
    // history), so a tet is kept or dropped identically in every run. It bounds every labelling's vertex-0 scale, so a
    // kept tet also passes matrixInverse()'s relative test (AM-GM) and the GPU kernels' float re-check.
    double const DEGENERATE_DET_TOL = 1.e-6;
    {
        // squared edge lengths, each unordered pair once (wrapped positions, the frame of Ax)
        double e2[NO_DIM+1][NO_DIM+1];
        for (int v = 0; v <= NO_DIM; ++v)
        {
            e2[v][v] = 0.;
            for (int w = v + 1; w <= NO_DIM; ++w)
            {
                double len2 = 0.;
                for (int i = 0; i < NO_DIM; ++i)
                {
                    double const d = double(g.eulerPos[w][i]) - double(g.eulerPos[v][i]);
                    len2 += d * d;
                }
                e2[v][w] = e2[w][v] = len2;
            }
        }
        double maxAvgEdge2 = 0.;
        for (int v = 0; v <= NO_DIM; ++v)
        {
            // the star's lengths summed in ascending order: the same bits whatever the labelling
            double star[NO_DIM];
            int n = 0;
            for (int w = 0; w <= NO_DIM; ++w)
                if (w != v) star[n++] = e2[v][w];
            std::sort(star, star + NO_DIM);
            double avgEdge2 = 0.;
            for (int k = 0; k < NO_DIM; ++k) avgEdge2 += star[k];
            avgEdge2 /= NO_DIM;
            maxAvgEdge2 = std::max(maxAvgEdge2, avgEdge2);
        }
        double edgeScale = maxAvgEdge2 * std::sqrt(maxAvgEdge2); // (max over vertices of the mean edge)^3
        if (g.cellAbsDet < DEGENERATE_DET_TOL * edgeScale)
        {
            // --ps-flat-tets: keep it, thickened to twice the tolerance (a margin against the edge scale's own change)
            if ( !userOptions.psFlatTets || !psThickenFlat( g, 2. * DEGENERATE_DET_TOL * edgeScale ) )
            {
                g.flatDropped = true;
                return false;
            }
            g.flat = true;
        }
    }

    if ( checkSingularInverse )
    {
        matrixInverse(g.Ax, g.posMatInv);
        bool singularInverse = true;
        for (int a = 0; a < NO_DIM && singularInverse; ++a)
            for (int b = 0; b < NO_DIM; ++b)
                if (g.posMatInv[a][b] != Real(0.)) { singularInverse = false; break; }
        if (singularInverse)
        {
            if (nDegenerateInverse) ++(*nDegenerateInverse);
            return false;
        }
    }

    return true;
}


/* --ps-vertex-mass, shared by the grid deposit and the point evaluation so both read one definition.
   psForEachDepositingCell calls f(cell, geometry) for every cell that deposits (all drop filters, ownership skipped).
   psVertexDegreePass counts those cells per vertex after a reset, so repeated passes give the same counts; a
   tetrahedron's mass is the sum of its vertices' weight/degree shares, so the masses add up to the particles' exactly. */
template <class F>
inline void psForEachDepositingCell(DT &dt, User_options &userOptions, Box &boxCoordinates, F &&f)
{
    size_t degDropped = 0;   // local counter: the deposit loop reports its own
#if NO_DIM==2
    for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
#else
    for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
#endif
    {
        Cell_handle cell = itC;
        PSCellGeometry dgeo;
        if ( !psFilterCell(cell, userOptions, boxCoordinates, true, &degDropped, dgeo,
                           /*skipOwnership=*/true) )
            continue;
        f( cell, dgeo );
    }
}

inline void psVertexDegreePass(DT &dt, User_options &userOptions, Box &boxCoordinates)
{
    for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
        vit->info().psDegree() = 0;
    psForEachDepositingCell( dt, userOptions, boxCoordinates, [](Cell_handle &cell, PSCellGeometry const &)
    {
        for (int v = 0; v <= NO_DIM; ++v)
            cell->vertex(v)->info().psDegree() += 1;
    } );
}

// per-tet vertex-share mass: sum over the cell's vertices of weight/degree (a non-positive degree contributes nothing)
inline double psVertexShareMass(Cell_handle const &cell)
{
    double m = 0.;
    for (int v = 0; v <= NO_DIM; ++v)
    {
        int32_t const deg = cell->vertex(v)->info().psDegree();
        if (deg > 0)
            m += double(cell->vertex(v)->info().weight()) / double(deg);
    }
    return m;
}

#endif  // PHASE_SPACE

#endif
