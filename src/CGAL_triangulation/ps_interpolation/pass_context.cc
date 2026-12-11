// Part of ps_interpolation.cc (included in order inside its #ifdef PHASE_SPACE, never compiled alone). The cell-loop macros
// (never #undef'd: later parts use them), the pass's contexts (PSPassCtx, PSGridsCtx, PSLayoutCtx, PSBlockClaim), its tet tests.

// The cell iteration of the pass and its phases: the finite faces (2D) / cells (3D) of the triangulation 'dt'.
#if NO_DIM==2
    #define PS_FOREACH_FINITE_CELL for (DT::Finite_faces_iterator itC = dt.finite_faces_begin(); itC != dt.finite_faces_end(); ++itC)
    #define PS_FINITE_CELLS_BEGIN dt.finite_faces_begin()
    #define PS_FINITE_CELLS_END dt.finite_faces_end()
#elif NO_DIM==3
    #define PS_FOREACH_FINITE_CELL for (DT::Finite_cells_iterator itC = dt.finite_cells_begin(); itC != dt.finite_cells_end(); ++itC)
    #define PS_FINITE_CELLS_BEGIN dt.finite_cells_begin()
    #define PS_FINITE_CELLS_END dt.finite_cells_end()
#endif

// The pass's triangulation, options, fields and grid geometry, as references, for the phases around its deposit.
struct PSPassCtx
{
    DT &dt;
    User_options &userOptions;
    Quantities *quantities;
    Field &field;
    MESSAGE::Message &message;
    Box &boxCoordinates;
    size_t const *nGrid;
    Real (&dx)[NO_DIM];
    int nSub;
    size_t noTotalCells;
    bool windowMode;
    size_t (&subOrigin)[NO_DIM];
    size_t (&subDims)[NO_DIM];
    // a window-loaded tessellation (TessellationCache::windowLoaded): the cached file's finite cells, and the file ordinal
    // of each loaded finite cell in the loop's order, so the blocks of the bound walk and the static thread rule group the
    // cells as the full load's do. Else noTotalCells and null.
    size_t noTotalCellsFile;
    uint64_t const *cellOrd;
};

// The pass's accumulators, its per-tetrahedron scratch and the flags that select them, as references.
struct PSGridsCtx
{
    size_t totalGrid;
    std::vector<int> &streamCount;
    std::vector<Real> &releasedMult;
    std::vector<unsigned char> &subSampleMassFlag;
    std::vector<unsigned char> &flippedFlag;
    std::vector<Real> &exactMult;
    std::vector<PSCausticClass::CausticMask> &orientBits;
    std::vector<Real> &massWeight;
    std::vector<Real> &dispWeight;
    std::vector< Pvector<Real,noVelComp> > &dispVel;
    PSFxWords &massFx;
    float &massFxScale;   // (massFx.scale)
    bool &massFxOn;
    std::vector<size_t> &insideFlat;
    std::vector<Real> &insideRel;
    std::vector<double> &exMom, &exW;
    bool const (&fxSel)[PS_FX_CPU_N];
    bool massFxWanted, fxMomWanted, haveVel, needWeight, dispNeedsOwnWeight, deferNorm, psExact, psCaustics;
};

// The CPU deposit's thread layout: the thread count, the slab mode and the slabs' tetrahedra, the dynamic team, as
// references.
struct PSLayoutCtx
{
    int &nDepThreads;
    bool &slabMode;
    bool &dynamicTeam;   // blocks claimed from one counter (PSBlockClaim); nDepThreads is then the team's most threads
    bool &teamGrows;     // ... and the team follows the free cores (else pinned by DTFE_DEPOSIT_THREADS)
    int &nSlabs;
    std::vector<long> &slabXLo, &slabXHi;
    std::vector< std::vector<uint32_t> > &slabTetLists;
    std::vector<Cell_handle> &slabTets;
    std::vector<uint8_t> &slabFirst;
};

// THE DYNAMIC TEAM of the CPU deposit (psDepositThreadMode says when): the finite cells in blocks of 'blockLen' (DEP_BLOCK),
// each claimed whole from one shared counter by whichever thread is free, the team grown by its first thread whenever the core
// pool (CorePool) has a free core. Only where every accumulator is shared and order-free (integer fixed-point words, counts,
// flags, masks; relaxed atomics, no private copies): the sums do not depend on which thread deposits which block, so the grids
// are those of DTFE_DEPOSIT_THREADS=1 byte for byte. The block index holds each block's first cell; one walk builds it.
template <class CellIt>
struct PSBlockClaim
{
    std::vector<CellIt> blockStart;            // block b's first finite cell, in the loop's order
    std::vector<size_t> blockEnd;              // (when set: one past block b's last cell, the blocks of uneven length)
    size_t nCells = 0, blockLen = 256;
    std::atomic<size_t> next{ 0 };
    std::function<void()> recruit;             // (the first thread, per claim) one more helper if a core is free

    // block b for thread th, with its first cell and its number of cells (>= 1); false when every block is taken
    bool claim(size_t const th, CellIt &first, size_t &cells)
    {
        if ( th == 0 && recruit ) recruit();
        size_t const b = next.fetch_add( 1, std::memory_order_relaxed );
        if ( b >= blockStart.size() ) return false;
        first = blockStart[b];
        cells = blockEnd.empty() ? std::min( blockLen, nCells - b * blockLen ) : blockEnd[b] - ( b ? blockEnd[b-1] : 0 );
        return true;
    }
    // ... and the block's index b, for a caller that keeps a result per block (psFxBoundWalk's per-block sums)
    bool claim(size_t const th, CellIt &first, size_t &cells, size_t &block)
    {
        if ( th == 0 && recruit ) recruit();
        size_t const b = next.fetch_add( 1, std::memory_order_relaxed );
        if ( b >= blockStart.size() ) return false;
        first = blockStart[b];
        cells = blockEnd.empty() ? std::min( blockLen, nCells - b * blockLen ) : blockEnd[b] - ( b ? blockEnd[b-1] : 0 );
        block = b;
        return true;
    }
};

// THE KEPT LIST of a CPU --grid-window deposit (DTFE_KEPT_LIST, default on; psKeptListWanted says when): the bound walk
// (psFxBoundWalk), which visits every finite cell anyway, keeps the cells that pass the deposit loop's own filter with its
// early window cull (psEarlyWindowOut) -- the only cells the loop deposits from -- in block order, and computes the vertex
// degrees of exactly those cells (--ps-vertex-mass: lazily, psLazyDegrees, instead of the full single-threaded degree pass
// over every cell). The dynamic team then claims chunks of this list instead of blocks of every cell: the same cells through
// the same body, so the order-free sums are the same words.
struct PSKeptList
{
    bool want = false;          // the walk builds it
    bool lazyDegrees = false;   // ... and computes its cells' vertex degrees (psDegree -1 = not yet)
    bool valid = false;         // built
    std::vector<Cell_handle> cells;
    size_t nDegenerate = 0;     // cells the filter dropped as non-invertible past the cull (the loop's own count)
    double walkSec = 0.;        // the walk's wall time (DTFE_CPU_PROFILE)
    // the loop's early-cull constants (psEarlyWindowOut)
    Real boxL[2*NO_DIM], dxL[NO_DIM];
    size_t nGridL[NO_DIM], subOriginL[NO_DIM], subDimsL[NO_DIM];
    bool periodic = false;
};

// A vertex's degree (--ps-vertex-mass) from its own incident cells (the full pass's filter, ownership skipped: the same count
// as psVertexDegreePass), for the four vertices of 'cell' whose degree is not computed yet (-1). The vertex's cells are
// gathered by walking its star across the faces that hold it (read-only on the triangulation; CGAL's incident_cells marks the
// cells it visits, so two threads could not share it); the count is stored once per vertex, atomically (two threads that
// meet the same vertex count the same cells). 'star' is the calling thread's scratch.
#if NO_DIM==3
static inline void psLazyDegrees(DT const &dt, User_options &userOptions, Box &boxCoordinates, Cell_handle const &cell,
                                 std::vector<Cell_handle> &star)
{
    for (int v = 0; v <= NO_DIM; ++v)
    {
        Vertex_handle const vh = cell->vertex(v);
        int32_t &deg = vh->info().psDegree();
        if ( __atomic_load_n( &deg, __ATOMIC_RELAXED ) >= 0 ) continue;
        star.clear();
        star.push_back( vh->cell() );
        // the cells seen so far, in a small open-addressing set of their addresses (a star holds a few dozen cells; past
        // half the table, the list search as before)
        static int const SEEN = 256;
        void const *seen[SEEN] = {};
        auto const slotOf = [](void const *p) { return int( ( reinterpret_cast<uintptr_t>( p ) >> 4 ) * 0x9E3779B97F4A7C15ull >> 56 ); };
        auto const firstSeen = [&](Cell_handle const &h) -> bool   // true: h is new (and now recorded)
        {
            void const *const p = &*h;
            if ( star.size() >= SEEN / 2 ) return std::find( star.begin(), star.end(), h ) == star.end();
            for (int i = slotOf( p ); ; i = ( i + 1 ) & ( SEEN - 1 ))
            {
                if ( seen[i] == p ) return false;
                if ( !seen[i] ) { seen[i] = p; return true; }
            }
        };
        firstSeen( star[0] );
        for (size_t k = 0; k < star.size(); ++k)
        {
            Cell_handle const c = star[k];
            int const iv = c->index( vh );
            for (int j = 0; j <= NO_DIM; ++j)
            {
                if ( j == iv ) continue;   // (the face opposite vertex j holds vh: its neighbour is in the star)
                Cell_handle const nb = c->neighbor( j );
                if ( firstSeen( nb ) ) star.push_back( nb );
            }
        }
        int32_t n = 0;
        size_t dropped = 0;
        for (Cell_handle c : star)
        {
            if ( dt.is_infinite( c ) ) continue;
            PSCellGeometry g;
            if ( psFilterCell(c, userOptions, boxCoordinates, true, &dropped, g, /*skipOwnership=*/true) ) ++n;
        }
        __atomic_store_n( &deg, n, __ATOMIC_RELAXED );
    }
}
#endif

// ---- the pass's per-tetrahedron tests ----

// --grid-window: a tetrahedron whose Eulerian footprint misses the window on some axis deposits
// nothing: skipped before extraction / sampling. The one-cell ring kept here for nSub > 1 is only
// generous (the deposits have no sample margin: no sample lies in it)
static inline bool psWindowTouched(PSPassCtx const &passCtx, Real const (&ep)[NO_DIM+1][NO_DIM])
{
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    int const nSub = passCtx.nSub;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    for (int d = 0; d < NO_DIM; ++d)
    {
        Real eLo = ep[0][d], eHi = ep[0][d];
        for (int v = 1; v <= NO_DIM; ++v) { eLo = std::min(eLo, ep[v][d]); eHi = std::max(eHi, ep[v][d]); }
        long lo = long(std::floor(double(eLo - boxCoordinates[2*d]) / double(dx[d])));
        long hi = long(std::floor(double(eHi - boxCoordinates[2*d]) / double(dx[d]))) + 1;
        if ( nSub > 1 && !userOptions.psExactDeposit ) { lo -= 1; hi += 1; }
        if ( !psSpanTouches(lo, hi, long(nGrid[d]), userOptions.periodic, long(subOrigin[d]), long(subDims[d])) )
            return false;
    }
    return true;
}

// The exact CPU deposit loop's own test of whether a tetrahedron reaches the grid (and, under --grid-window, the window), on
// its wrapped positions: the loop's bounding-box cell span formed in Real exactly as its "iMin / iMax" block (KEEP THE TWO IN
// STEP). psFaceWalk rejects on this test, not psWindowTouched: that one divides in double, and the loop's float quotient can
// round onto a grid plane where the double one does not, and it has no rule for a tet wholly outside a non-periodic grid.
// So the face sums beside a GPU deposit come from exactly the tets the CPU loop deposits faces for.
static inline bool psLoopSpanReaches(Real const (&ep)[NO_DIM+1][NO_DIM], Real const *boxL, Real const *dxL,
                                     size_t const *nGridL, bool const periodic, bool const windowMode,
                                     size_t const *subOriginL, size_t const *subDimsL)
{
    if ( periodic && !windowMode ) return true;   // (a periodic grid without a window: every kept tetrahedron reaches it)
    int iMinU[NO_DIM], iMaxU[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        Real eMin = ep[0][d], eMax = ep[0][d];
        for (int v = 1; v <= NO_DIM; ++v)
        {
            if (ep[v][d] < eMin) eMin = ep[v][d];
            if (ep[v][d] > eMax) eMax = ep[v][d];
        }
        iMinU[d] = int(floor((eMin - boxL[2*d]) / dxL[d]));
        iMaxU[d] = int(floor((eMax - boxL[2*d]) / dxL[d])) + 1;
        // the loop's "outsideGrid" (it tests the clamped span, which says the same)
        if ( !periodic && ( iMinU[d] >= (int)nGridL[d] || iMaxU[d] <= 0 ) ) return false;
    }
    if ( windowMode )
        for (int d = 0; d < NO_DIM; ++d)
            if ( !psSpanTouches(iMinU[d], iMaxU[d], long(nGridL[d]), periodic, long(subOriginL[d]), long(subDimsL[d])) )
                return false;
    return true;
}

// --face-gradient in a non-periodic run without a window: does a tet the span test puts OUTSIDE the grid own the grid's section in
// an UPPER boundary plane (the upper face of the last layer, which no tet inside owns: face_sweep.h's half-open rule)? True when,
// on every axis where the span starts at the grid's end, the lowest vertex lies in or below the plane (in double, against the same
// rounded nGrid * dx as psDepositFaces' first plane test) and on every other axis the span reaches the grid. Not under
// --grid-window. KEEP IN STEP with the loop's span block and psLoopSpanReaches.
static inline bool psOwnsUpperBoundarySection(Real const (&ep)[NO_DIM+1][NO_DIM], Real const *boxL, Real const *dxL,
                                              size_t const *nGridL, bool const periodic, bool const windowMode)
{
    if ( periodic || windowMode ) return false;   // (no boundary plane; a window: see above)
    bool atEnd = false;
    for (int d = 0; d < NO_DIM; ++d)
    {
        Real eMin = ep[0][d], eMax = ep[0][d];
        for (int v = 1; v <= NO_DIM; ++v)
        {
            if (ep[v][d] < eMin) eMin = ep[v][d];
            if (ep[v][d] > eMax) eMax = ep[v][d];
        }
        int const iMinU = int(floor((eMin - boxL[2*d]) / dxL[d]));
        int const iMaxU = int(floor((eMax - boxL[2*d]) / dxL[d])) + 1;
        if ( iMaxU <= 0 || iMinU > (int)nGridL[d] ) return false;   // below the grid, or a whole cell beyond its end
        if ( iMinU < (int)nGridL[d] ) continue;                       // reaches the grid along this axis
        // at the end: psDepositFaces' test (its first plane, ceil(min / dx), is nGrid exactly when min <= nGrid dx,
        // the same rounded double product as here)
        if ( double(eMin) - double(boxL[2*d]) > double(nGridL[d]) * double(dxL[d]) ) return false;
        atEnd = true;
    }
    return atEnd;
}

// The centroid-fallback cell of a tetrahedron: its Eulerian centroid (Real) and that centroid's flat sub-grid index; false when
// outside this partition region. ONE definition for the CPU fallback, the released tets and the GPU record: all three must put
// the mass in the same cell. The cell is found in double from the vertices' differences from vertex 0 and its offset from the box
// corner, reduced by the Real box length where periodic, so it is the same in every periodic image (a Real sum of the four
// positions rounds at the image's own ulp and could move a centroid near a plane). The returned centroid stays the Real one.
static inline bool psCentroidCell(PSPassCtx const &passCtx, Real const (&ep)[NO_DIM+1][NO_DIM], Real (&centroid)[NO_DIM],
                                  size_t &flat)
{
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    for (int d = 0; d < NO_DIM; ++d)
    {
        centroid[d] = Real(0.);
        for (int v = 0; v <= NO_DIM; ++v) centroid[d] += ep[v][d];
        centroid[d] /= Real(NO_DIM + 1);
    }
    flat = 0;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const lo = double( boxCoordinates[2*d] );
        double const len = double( Real( boxCoordinates[2*d+1] - boxCoordinates[2*d] ) );   // the copies' period
        double rel = 0.;   // the centroid's offset from vertex 0
        for (int v = 1; v <= NO_DIM; ++v) rel += double( ep[v][d] ) - double( ep[0][d] );
        rel /= double( NO_DIM + 1 );
        double a0 = double( ep[0][d] ) - lo;   // vertex 0's offset from the box corner
        if ( userOptions.periodic ) a0 -= len * std::floor( a0 / len );
        int raw = int( std::floor( ( a0 + rel ) * double( nGrid[d] ) / len ) );
        int w = userOptions.periodic ? ((raw % (int)nGrid[d] + (int)nGrid[d]) % (int)nGrid[d]) : raw;
        long loc = (long)w - (long)subOrigin[d];
        if (loc < 0) loc += (long)nGrid[d];        // sub-box may wrap a periodic axis
        if (w < 0 || w >= (int)nGrid[d] || loc < 0 || loc >= (long)subDims[d]) return false;
        flat = flat * subDims[d] + (size_t)loc;
    }
    return true;
}

#if NO_DIM==3
// psMarkFlipped's per-tetrahedron state (3D): the folded tet in its vertex-0 frame, its bbox [wLo, wHi) in cells (double,
// clamped to a non-periodic grid) and the cells it visits, [lLo, lHi): the bbox, or under --grid-window its hull with the
// window's images. live: a folded tet with cells to visit.
struct PSFlipCells
{
    bool live = false;
    double v[4][3], half[3];
    int wLo[3], wHi[3], lLo[3], lHi[3];
    size_t cells = 1;   // the whole bbox's cells: 1 means the tet fits one cell
};
static inline PSFlipCells psFlipCellsSetup(PSPassCtx const &passCtx, PSCellGeometry const &geo)
{
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    bool const windowMode = passCtx.windowMode;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    PSFlipCells F;
    if ( !(geo.cellDet < 0.) ) return F;
    Real const (&ep)[NO_DIM+1][NO_DIM] = geo.eulerPos;
    for (int d = 0; d < 3; ++d)
    {
        double eLo = double(ep[0][d]), eHi = eLo;
        for (int k = 0; k < 4; ++k)
        {
            F.v[k][d] = double(ep[k][d]) - double(ep[0][d]);
            eLo = std::min(eLo, double(ep[k][d]));
            eHi = std::max(eHi, double(ep[k][d]));
        }
        F.half[d] = 0.5 * double(dx[d]);
        F.wLo[d] = int(std::floor((eLo - double(boxCoordinates[2*d])) / double(dx[d])));
        F.wHi[d] = int(std::floor((eHi - double(boxCoordinates[2*d])) / double(dx[d]))) + 1;
        if ( !userOptions.periodic )
        {
            F.wLo[d] = std::max(F.wLo[d], 0);
            F.wHi[d] = std::min(F.wHi[d], (int)nGrid[d]);
            if ( F.wLo[d] >= F.wHi[d] ) return F;
        }
        F.cells *= size_t(F.wHi[d] - F.wLo[d]);   // the whole bbox: 'cells == 1' below means the tet fits one cell
    }
    // --grid-window: only the window's cells are stored, so visit only the hull of the bbox with the
    // window's images (as the exact deposit does) -- on a zoom's fine virtual grid a folded void
    // tet's bbox holds millions of cells, and the whole walk would dominate the pass
    for (int d = 0; d < 3; ++d) { F.lLo[d] = F.wLo[d]; F.lHi[d] = F.wHi[d]; }
    if ( windowMode )
        for (int d = 0; d < 3; ++d)
        {
            long hl = 0, hh = 0;
            if ( !psWindowHull(F.wLo[d], F.wHi[d], long(nGrid[d]), userOptions.periodic,
                               long(subOrigin[d]), long(subDims[d]), hl, hh) ) return F;
            F.lLo[d] = int(hl); F.lHi[d] = int(hh);
        }
    F.live = true;
    return F;
}
// one cell (raw indices) of a live PSFlipCells: flagged where the folded tet overlaps it (TetBoxSAT), unless outside the
// sub-box, in another slab's x range, or flagged already
static inline void psFlipCell(PSPassCtx const &passCtx, PSFlipCells const &F, TetBoxSAT const &sat, Real const (&ep)[NO_DIM+1][NO_DIM],
                              int const (&raw)[3], std::vector<unsigned char> &flags, long const xLo, long const xHi, bool const shared)
{
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    size_t flat = 0;
    for (int d = 0; d < 3; ++d)
    {
        int const w = userOptions.periodic ? ((raw[d] % (int)nGrid[d] + (int)nGrid[d]) % (int)nGrid[d]) : raw[d];
        long loc = (long)w - (long)subOrigin[d];
        if (loc < 0) loc += (long)nGrid[d];        // sub-box may wrap a periodic axis
        if (loc < 0 || loc >= (long)subDims[d]) return;
        if (d == 0 && (loc < xLo || loc >= xHi)) return;   // another slab's cell
        flat = flat * subDims[d] + (size_t)loc;
    }
    if ( shared ? __atomic_load_n( &flags[flat], __ATOMIC_RELAXED ) != 0 : flags[flat] != 0 ) return;
    if ( F.cells == 1 ) { psSetFlag( flags[flat], shared ); return; }   // the whole (non-degenerate) tet is in this cell
    double c[3];
    for (int d = 0; d < 3; ++d)
        c[d] = double(boxCoordinates[2*d]) + (raw[d] + 0.5) * double(dx[d]) - double(ep[0][d]);
    if ( sat.overlaps(c) ) psSetFlag( flags[flat], shared );
}
#endif

// '.hidden_streams' bit 1 (flippedFlag in interpolateGrid_phaseSpace): a folded tetrahedron's overlap with the cells.
// xLo/xHi: only cells whose local x index lies in [xLo, xHi) -- the slab deposit's thread owns them;
// shared: the copy mode's threads write the same flags (relaxed atomics, psSetFlag; a flag only goes 0 -> 1)
static inline void psMarkFlipped(PSPassCtx const &passCtx, PSCellGeometry const &geo, std::vector<unsigned char> &flags,
                                 long const xLo, long const xHi, bool const shared)
{
#if NO_DIM==3
    PSFlipCells const F = psFlipCellsSetup( passCtx, geo );
    if ( !F.live ) return;
    TetBoxSAT const sat(F.v, F.half);
    int raw[3];
    for (raw[0] = F.lLo[0]; raw[0] < F.lHi[0]; ++raw[0])
    for (raw[1] = F.lLo[1]; raw[1] < F.lHi[1]; ++raw[1])
    for (raw[2] = F.lLo[2]; raw[2] < F.lHi[2]; ++raw[2])
        psFlipCell( passCtx, F, sat, geo.eulerPos, raw, flags, xLo, xHi, shared );
#else
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    bool const windowMode = passCtx.windowMode;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    auto isSet = [&flags, shared](size_t const f) -> bool
    { return shared ? __atomic_load_n( &flags[f], __ATOMIC_RELAXED ) != 0 : flags[f] != 0; };
    // 2D: a folded triangle overlapping the cell with positive area (ps_clip2d.h); under
    // --grid-window only the hull of the bbox with the window's images, as in 3D
    if ( !(geo.cellDet < 0.) ) return;
    Real const (&ep)[NO_DIM+1][NO_DIM] = geo.eulerPos;
    double tri[NO_DIM+1][NO_DIM];
    int wLo[NO_DIM], wHi[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d)
    {
        double eLo = double(ep[0][d]), eHi = eLo;
        for (int k = 0; k <= NO_DIM; ++k)
        {
            tri[k][d] = double(ep[k][d]) - double(ep[0][d]);
            eLo = std::min(eLo, double(ep[k][d]));
            eHi = std::max(eHi, double(ep[k][d]));
        }
        wLo[d] = int(std::floor((eLo - double(boxCoordinates[2*d])) / double(dx[d])));
        wHi[d] = int(std::floor((eHi - double(boxCoordinates[2*d])) / double(dx[d]))) + 1;
        if ( !userOptions.periodic )
        {
            wLo[d] = std::max(wLo[d], 0);
            wHi[d] = std::min(wHi[d], (int)nGrid[d]);
            if ( wLo[d] >= wHi[d] ) return;
        }
    }
    for (int d = 0; d < NO_DIM; ++d) std::swap( tri[1][d], tri[2][d] );   // folded: counter-clockwise now
    if ( windowMode )
        for (int d = 0; d < NO_DIM; ++d)
        {
            long hl = 0, hh = 0;
            if ( !psWindowHull(wLo[d], wHi[d], long(nGrid[d]), userOptions.periodic,
                               long(subOrigin[d]), long(subDims[d]), hl, hh) ) return;
            wLo[d] = int(hl); wHi[d] = int(hh);
        }
    for (int gi = wLo[0]; gi < wHi[0]; ++gi)
    for (int gj = wLo[1]; gj < wHi[1]; ++gj)
    {
        int const raw[NO_DIM] = { gi, gj };
        size_t flat = 0;
        bool inSub = true;
        for (int d = 0; d < NO_DIM; ++d)
        {
            int const w = userOptions.periodic ? ((raw[d] % (int)nGrid[d] + (int)nGrid[d]) % (int)nGrid[d]) : raw[d];
            long loc = (long)w - (long)subOrigin[d];
            if (loc < 0) loc += (long)nGrid[d];
            if (loc < 0 || loc >= (long)subDims[d]) { inSub = false; break; }
            if (d == 0 && (loc < xLo || loc >= xHi)) { inSub = false; break; }   // another slab's cell
            flat = flat * subDims[d] + (size_t)loc;
        }
        if ( !inSub || isSet(flat) ) continue;
        double lo[NO_DIM], hi[NO_DIM], mom[psClip2d::MOMENTS];
        for (int d = 0; d < NO_DIM; ++d)
        {
            lo[d] = double(boxCoordinates[2*d]) + raw[d] * double(dx[d]) - double(ep[0][d]);
            hi[d] = lo[d] + double(dx[d]);
        }
        if ( psClip2d::clipTriangleToCell( tri, lo, hi, mom ) ) psSetFlag( flags[flat], shared );
    }
#endif
}

#if NO_DIM==3
// psMarkFlipped for a folded tetrahedron the exact deposit has clipped (DTFE_FLIP_NEAR, the default): only the cells near
// its pieces ('pieces': their raw indices, triples, not empty), i.e. per column the z range of the pieces of the 3x3
// columns around it, widened by a cell. A cell the tet overlaps with positive volume holds a piece itself or, a graze
// below r3d's resolution, borders one, so these are the full walk's flags. False, marking nothing, when the hull has
// more than 2^16 columns (the caller walks them all).
static inline bool psMarkFlippedNear(PSPassCtx const &passCtx, PSCellGeometry const &geo, std::vector<unsigned char> &flags,
                                     long const xLo, long const xHi, bool const shared, std::vector<int> const &pieces,
                                     int const stride, std::vector<int> &zRange)
{
    PSFlipCells const F = psFlipCellsSetup( passCtx, geo );
    if ( !F.live ) return true;
    long const nx = long(F.lHi[0]) - F.lLo[0], ny = long(F.lHi[1]) - F.lLo[1];
    if ( nx * ny > ( 1L << 16 ) ) return false;
    if ( stride == 3 )
    {
        // (DTFE_FLIP_TABLE=0: the cell-by-cell form, psFlipCell per cell)
        zRange.resize( size_t(2 * nx * ny) );   // per column: [lo, hi) of the cells to test; lo >= hi: none
        for (long c = 0; c < nx * ny; ++c) { zRange[size_t(2*c)] = INT_MAX; zRange[size_t(2*c+1)] = INT_MIN; }
        for (size_t p = 0; p + 2 < pieces.size(); p += 3)
        {
            // (a piece just beyond the hull's columns -- the clip's float span against this double one -- still widens
            // the columns inside)
            long const i = long(pieces[p]) - F.lLo[0], j = long(pieces[p+1]) - F.lLo[1];
            int const zLo = pieces[p+2] - 1, zHi = pieces[p+2] + 2;
            for (long a = std::max( 0L, i - 1 ); a <= std::min( nx - 1, i + 1 ); ++a)
                for (long b = std::max( 0L, j - 1 ); b <= std::min( ny - 1, j + 1 ); ++b)
                {
                    int &lo = zRange[size_t(2*(a*ny + b))], &hi = zRange[size_t(2*(a*ny + b) + 1)];
                    if ( zLo < lo ) lo = zLo;
                    if ( zHi > hi ) hi = zHi;
                }
        }
        TetBoxSAT const sat(F.v, F.half);
        int raw[3];
        for (long a = 0; a < nx; ++a)
            for (long b = 0; b < ny; ++b)
            {
                int const lo = std::max( zRange[size_t(2*(a*ny + b))], F.lLo[2] );
                int const hi = std::min( zRange[size_t(2*(a*ny + b) + 1)], F.lHi[2] );
                raw[0] = int(F.lLo[0] + a);
                raw[1] = int(F.lLo[1] + b);
                for (raw[2] = lo; raw[2] < hi; ++raw[2])
                    psFlipCell( passCtx, F, sat, geo.eulerPos, raw, flags, xLo, xHi, shared );
            }
        return true;
    }
    // The same cells and tests as psFlipCell cell by cell, in tables: (1) each column's own pieces' z range, over the hull's
    // columns and a ring of one around them (a piece just beyond the hull's columns -- the clip's float span against this
    // double one -- still widens the columns inside; one further out widens none); (2) per hull column the range over the
    // 3x3 columns around it, by rows then columns, widened by a cell: [min - 1, max + 2); (3) each hull row's, column's and
    // level's local index (or -1: outside the sub-box, another slab's row), the periodic wrap once per index, not per cell.
    // A cell is the same flat index, flag test and box centre (to the bit) as psFlipCell's, so the flags are the same.
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    long const wx = nx + 2, wy = ny + 2, nz = long(F.lHi[2]) - F.lLo[2];
    if ( nz <= 0 ) return true;
    size_t const nOwn = size_t( 2 * wx * wy ), nRow = size_t( 2 * wx * ny );
    zRange.resize( nOwn + nRow + size_t( nx + ny + nz ) );
    int *const own = zRange.data();          // [wx][wy] (lo, hi): the column's own pieces' z, lo > hi: none
    int *const rowR = own + nOwn;            // [wx][ny]: over the column's row neighbours b-1..b+1
    int *const locX = rowR + nRow, *const locY = locX + nx, *const locZ = locY + ny;
    for (size_t c = 0; c < nOwn; c += 2) { own[c] = INT_MAX; own[c+1] = INT_MIN; }
    for (size_t p = 0; p + 3 < pieces.size(); p += 4)
    {
        long const i = long(pieces[p]) - F.lLo[0] + 1, j = long(pieces[p+1]) - F.lLo[1] + 1;
        if ( i < 0 || i >= wx || j < 0 || j >= wy ) continue;
        int *const r = own + 2 * ( i * wy + j );
        int const z = pieces[p+2];
        if ( z < r[0] ) r[0] = z;
        if ( z > r[1] ) r[1] = z;
    }
    for (long i = 0; i < wx; ++i)
        for (long b = 0; b < ny; ++b)
        {
            int const *const o = own + 2 * ( i * wy + b );   // columns b-1, b, b+1 of the ring frame: b, b+1, b+2
            int *const r = rowR + 2 * ( i * ny + b );
            r[0] = std::min( std::min( o[0], o[2] ), o[4] );
            r[1] = std::max( std::max( o[1], o[3] ), o[5] );
        }
    auto const localOf = [&](int const d, int const raw) -> int
    {
        int const w = userOptions.periodic ? ((raw % (int)nGrid[d] + (int)nGrid[d]) % (int)nGrid[d]) : raw;
        long loc = (long)w - (long)subOrigin[d];
        if (loc < 0) loc += (long)nGrid[d];        // sub-box may wrap a periodic axis
        if (loc < 0 || loc >= (long)subDims[d]) return -1;
        if (d == 0 && (loc < xLo || loc >= xHi)) return -1;   // another slab's cell
        return int(loc);
    };
    for (long a = 0; a < nx; ++a) locX[a] = localOf( 0, int( F.lLo[0] + a ) );
    for (long b = 0; b < ny; ++b) locY[b] = localOf( 1, int( F.lLo[1] + b ) );
    for (long k = 0; k < nz; ++k) locZ[k] = localOf( 2, int( F.lLo[2] + k ) );
    TetBoxSAT const sat(F.v, F.half);
    Real const (&ep)[NO_DIM+1][NO_DIM] = geo.eulerPos;
    size_t const dimY = subDims[1], dimZ = subDims[2];
    // a solid piece's cell first (pieces[p+3]): the tet overlaps it far above rounding, so the test below would flag it
    for (size_t p = 0; p + 3 < pieces.size(); p += 4)
    {
        if ( !pieces[p+3] ) continue;
        long const a = long(pieces[p]) - F.lLo[0], b = long(pieces[p+1]) - F.lLo[1], k = long(pieces[p+2]) - F.lLo[2];
        if ( a < 0 || a >= nx || b < 0 || b >= ny || k < 0 || k >= nz ) continue;   // (beyond the hull: the test's too)
        if ( locX[a] < 0 || locY[b] < 0 || locZ[k] < 0 ) continue;
        unsigned char &f = flags[( size_t( locX[a] ) * dimY + size_t( locY[b] ) ) * dimZ + size_t( locZ[k] )];
        if ( shared ? __atomic_load_n( &f, __ATOMIC_RELAXED ) == 0 : f == 0 ) psSetFlag( f, shared );
    }
    for (long a = 0; a < nx; ++a)
    {
        if ( locX[a] < 0 ) continue;
        int const *const r0 = rowR + 2 * ( a * ny ), *const r1 = r0 + 2 * ny, *const r2 = r1 + 2 * ny;   // rows a-1, a, a+1
        double c[3];
        c[0] = double(boxCoordinates[0]) + (int( F.lLo[0] + a ) + 0.5) * double(dx[0]) - double(ep[0][0]);
        for (long b = 0; b < ny; ++b)
        {
            if ( locY[b] < 0 ) continue;
            int const pLo = std::min( std::min( r0[2*b], r1[2*b] ), r2[2*b] );
            int const pHi = std::max( std::max( r0[2*b+1], r1[2*b+1] ), r2[2*b+1] );
            if ( pLo > pHi ) continue;                                     // no piece in the 3x3 columns
            int const lo = std::max( pLo - 1, F.lLo[2] );
            int const hi = std::min( pHi + 2, F.lHi[2] );
            if ( lo >= hi ) continue;
            c[1] = double(boxCoordinates[2]) + (int( F.lLo[1] + b ) + 0.5) * double(dx[1]) - double(ep[0][1]);
            size_t const base = ( size_t( locX[a] ) * dimY + size_t( locY[b] ) ) * dimZ;
            for (int z = lo; z < hi; ++z)
            {
                int const lz = locZ[z - F.lLo[2]];
                if ( lz < 0 ) continue;
                unsigned char &f = flags[base + size_t( lz )];
                if ( shared ? __atomic_load_n( &f, __ATOMIC_RELAXED ) != 0 : f != 0 ) continue;
                if ( F.cells == 1 ) { psSetFlag( f, shared ); continue; }   // the whole (non-degenerate) tet is in this cell
                c[2] = double(boxCoordinates[4]) + (z + 0.5) * double(dx[2]) - double(ep[0][2]);
                if ( sat.overlaps(c) ) psSetFlag( f, shared );
            }
        }
    }
    return true;
}
#endif
