// Part of ps_interpolation.cc (included in order inside its #ifdef PHASE_SPACE, never compiled alone). The pass's setup:
// sub-grid box, sample positions, audit count, moment grids, the lazy degrees' self-check, fixed-point units.

// The pass's sub-grid box: the --grid-window box, or (psUseSubgrid) the Eulerian bbox of the partition's kept cells.
static inline void psSubgridBox(PSPassCtx const &passCtx)
{
    DT &dt = passCtx.dt;   // (PS_FOREACH_FINITE_CELL)
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    Real (&dx)[NO_DIM] = passCtx.dx;
    int const nSub = passCtx.nSub;
    bool const windowMode = passCtx.windowMode;
    size_t (&subOrigin)[NO_DIM] = passCtx.subOrigin;
    size_t (&subDims)[NO_DIM] = passCtx.subDims;
    if ( userOptions.psUseSubgrid && !windowMode )
    {
        std::vector<char> touched[NO_DIM];
        for (int d = 0; d < NO_DIM; ++d) touched[d].assign(nGrid[d], char(0));
#if NO_DIM==3
        if ( PSFlatPartition const *const flat = userOptions.psFlat.get() )
        {   // (its tetrahedra left their marks: psFlatTessellate)
            for (int d = 0; d < NO_DIM; ++d)
            {
                long const n = long( nGrid[d] ), zero = n + n / 2;
                long in = 0;
                for (long g = 0; g < long( flat->touched[d].size() ); ++g)
                {
                    in += flat->touched[d][size_t(g)];
                    if ( in > 0 ) touched[d][size_t( ( g - zero + 2 * n ) % n )] = char(1);
                }
                for (size_t g = 0; g < nGrid[d]; ++g) if ( flat->touchedLeft[d][g] ) touched[d][g] = char(1);
            }
        }
#endif
        PS_FOREACH_FINITE_CELL   // (none in a flat partition's triangulation)
        {
            Cell_handle cell = itC;
            PSCellGeometry geo;   // dummy/ownership/hull/degeneracy filters (no inverse check here)
            if ( !psFilterCell(cell, userOptions, boxCoordinates, false, NULL, geo) ) continue;
            PosReal (&ep)[NO_DIM+1][NO_DIM] = geo.eulerPos;
            PosReal eLo[NO_DIM],eHi[NO_DIM];
            for (int d=0;d<NO_DIM;++d){eLo[d]=ep[0][d];eHi[d]=ep[0][d];}
            for (int v=1;v<=NO_DIM;++v) for (int d=0;d<NO_DIM;++d){ if(ep[v][d]<eLo[d])eLo[d]=ep[v][d]; if(ep[v][d]>eHi[d])eHi[d]=ep[v][d]; }
            for (int d=0;d<NO_DIM;++d)
            {
                int iLo=int(floor((eLo[d]-boxCoordinates[2*d])/dx[d]));
                int iHi=int(floor((eHi[d]-boxCoordinates[2*d])/dx[d]))+1;
                if (nSub>1){iLo-=1;iHi+=1;}
                if (!userOptions.periodic){ if(iLo<0)iLo=0; if(iHi>(int)nGrid[d])iHi=(int)nGrid[d]; }
                for (int g=iLo; g<iHi; ++g){ int w = userOptions.periodic ? ((g%(int)nGrid[d]+(int)nGrid[d])%(int)nGrid[d]) : g; if (w>=0 && w<(int)nGrid[d]) touched[d][w]=char(1); }
            }
        }
        for (int d = 0; d < NO_DIM; ++d)
        {
            int lo=-1, hi=-1;
            for (int g=0; g<(int)nGrid[d]; ++g) if (touched[d][g]){ if(lo<0)lo=g; hi=g; }
            if (lo<0) { subOrigin[d]=0; subDims[d]=nGrid[d]; }                                 // no cells touched: keep full axis (harmless)
            else if (touched[d][0] && touched[d][nGrid[d]-1])
            {
                // Touched planes reach both ends: the NORMAL case under --periodic for a partition straddling the box seam, and
                // keeping the full axis would make every such slab allocate the whole grid. The footprint is a WRAPPED arc, so crop
                // to it: its complement is the largest run of untouched planes, strictly interior, found by a linear scan.
                int bestLen=0, bestStart=-1, curStart=-1;
                for (int g=0; g<(int)nGrid[d]; ++g)
                {
                    if (!touched[d][g]) { if (curStart<0) curStart=g; }
                    else if (curStart>=0)
                    {
                        int const len = g - curStart;
                        if (len > bestLen) { bestLen=len; bestStart=curStart; }
                        curStart = -1;
                    }
                }
                if (bestLen<=0) { subOrigin[d]=0; subDims[d]=nGrid[d]; }                       // every plane touched: genuinely full
                else { subOrigin[d]=(size_t)((bestStart+bestLen)%(int)nGrid[d]); subDims[d]=(size_t)((int)nGrid[d]-bestLen); }
            }
            else { subOrigin[d]=(size_t)lo; subDims[d]=(size_t)(hi-lo+1); }                    // crop to the touched [lo,hi] span
        }
    }
    if ( windowMode )
        for (int d = 0; d < NO_DIM; ++d) { subOrigin[d] = userOptions.psWindowLo[d]; subDims[d] = userOptions.psWindowDims[d]; }
    // a partition's crop of the window (psOccupancyWindowCrop): every tet that reaches the window reaches it inside the crop
    // only, so the pass's tests against "the window" (this box) take the same tets and cells
    if ( windowMode && userOptions.psWindowCropOn )
        for (int d = 0; d < NO_DIM; ++d) { subOrigin[d] = userOptions.psWindowCropLo[d]; subDims[d] = userOptions.psWindowCropDims[d]; }
    // LAMINA_TEST_CHECK_WINDOW_CROP=1: checks that claim on every owned tet, its cell span widened by a cell each side (the
    // deposit's rounding, the sampled ring): on each axis, every window cell of a span that reaches the window lies in the crop
    if ( windowMode && userOptions.psWindowCropOn && Env::flag( "LAMINA_TEST_CHECK_WINDOW_CROP" ) )
    {
        bool const periodic = userOptions.periodic;
        std::vector<char> inWin[NO_DIM], inCrop[NO_DIM];
        for (int d = 0; d < NO_DIM; ++d)
        {
            size_t const n = nGrid[d];
            inWin[d].assign( n, char(0) ); inCrop[d].assign( n, char(0) );
            for (size_t k = 0; k < userOptions.psWindowDims[d]; ++k) inWin[d][( userOptions.psWindowLo[d] + k ) % n] = 1;
            for (size_t k = 0; k < subDims[d]; ++k) inCrop[d][( subOrigin[d] + k ) % n] = 1;
        }
        auto cellOf = [&](long const c, int const d, long &g) -> bool
        {
            long const n = long(nGrid[d]);
            if ( periodic ) { g = ((c % n) + n) % n; return true; }
            g = c;
            return c >= 0 && c < n;
        };
        size_t nReach = 0, nBad = 0;
        PS_FOREACH_FINITE_CELL
        {
            Cell_handle cell = itC;
            PSCellGeometry geo;
            if ( !psFilterCell(cell, userOptions, boxCoordinates, true, NULL, geo) ) continue;
            PosReal (&ep)[NO_DIM+1][NO_DIM] = geo.eulerPos;
            long lo[NO_DIM], hi[NO_DIM];
            bool reaches = true;
            for (int d = 0; d < NO_DIM && reaches; ++d)
            {
                double eLo = double(ep[0][d]), eHi = eLo;
                for (int v = 1; v <= NO_DIM; ++v) { eLo = std::min( eLo, double(ep[v][d]) ); eHi = std::max( eHi, double(ep[v][d]) ); }
                lo[d] = long( std::floor( (eLo - double(boxCoordinates[2*d])) / double(dx[d]) ) ) - 1;
                hi[d] = long( std::floor( (eHi - double(boxCoordinates[2*d])) / double(dx[d]) ) ) + 2;
                if ( periodic && hi[d] - lo[d] > long(nGrid[d]) ) hi[d] = lo[d] + long(nGrid[d]);
                bool meet = false;
                long g = 0;
                for (long c = lo[d]; c < hi[d] && !meet; ++c) if ( cellOf( c, d, g ) && inWin[d][size_t(g)] ) meet = true;
                reaches = meet;
            }
            if ( !reaches ) continue;
            ++nReach;
            bool bad = false;
            for (int d = 0; d < NO_DIM && !bad; ++d)
            {
                long g = 0;
                for (long c = lo[d]; c < hi[d] && !bad; ++c)
                    if ( cellOf( c, d, g ) && inWin[d][size_t(g)] && !inCrop[d][size_t(g)] ) bad = true;
            }
            if ( bad ) ++nBad;
        }
        std::fprintf( stderr, "LAMINA_TEST_CHECK_WINDOW_CROP: crop" );
        for (int d = 0; d < NO_DIM; ++d) std::fprintf( stderr, " [%zu+%zu)", subOrigin[d], subDims[d] );
        std::fprintf( stderr, " of window" );
        for (int d = 0; d < NO_DIM; ++d) std::fprintf( stderr, " [%zu+%zu)", userOptions.psWindowLo[d], userOptions.psWindowDims[d] );
        std::fprintf( stderr, ": %zu tets reach the window, %zu of them outside the crop\n", nReach, nBad );
        if ( nBad > 0 )
            throwError( "LAMINA_TEST_CHECK_WINDOW_CROP: " + std::to_string( nBad ) + " tetrahedra reach the window outside the "
                        "partition's crop (psOccupancyWindowCrop)." );
    }
}

// The sample positions per axis, in double (samplePosAxis[d][g * nSub + k]), and the grid's lengths.
static inline void psSamplePositions(PSPassCtx const &passCtx, double (&gridLenD)[NO_DIM],
                                     std::vector<double> (&samplePosAxis)[NO_DIM])
{
    Box &boxCoordinates = passCtx.boxCoordinates;
    size_t const *nGrid = passCtx.nGrid;
    int const nSub = passCtx.nSub;
    for (int d = 0; d < NO_DIM; ++d)
    {
        double const lo = double( boxCoordinates[2*d] );
        gridLenD[d] = double( boxCoordinates[2*d+1] ) - lo;
        samplePosAxis[d].resize( nGrid[d] * size_t(nSub) );
        for (size_t g = 0; g < nGrid[d]; ++g)
            for (int k = 0; k < nSub; ++k)
            {
                double const frac = (nSub == 1) ? 0.5 : (double(k) + 0.5) / double(nSub);
                samplePosAxis[d][g * size_t(nSub) + size_t(k)] = lo + ((double(g) + frac) * gridLenD[d]) / double(nGrid[d]);
            }
    }
}

// LAMINA_MASS_AUDIT: counts what the pass should deposit, before it deposits (a template: the audit is the pass's type).
template <class MassAudit, class FullDegreePass>
static inline void psMassAuditCount(PSPassCtx const &passCtx, bool const massAudit, bool const psVertexMass,
                                    bool &degreesLazy, FullDegreePass const &fullDegreePass, MassAudit &audit)
{
    DT &dt = passCtx.dt;
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    if ( massAudit )
    {
        if ( degreesLazy ) { fullDegreePass(); degreesLazy = false; }   // the same counts (LAMINA_TEST_DEGREES)
        Box &own = userOptions.lagrangianRegion;
        bool const ownsAll = own.isNullBox();
        auto owned = [&](double const (&p)[NO_DIM]) -> bool   // psFilterCell's half-open ownership test
        {
            if ( ownsAll ) return true;
            for (int d = 0; d < NO_DIM; ++d)
                if ( p[d] < own[2*d] || p[d] >= own[2*d+1] ) return false;
            return true;
        };
        for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
        {
#ifdef TEST_PADDING
            if ( vit->info().isDummy() ) continue;
#endif
            double p[NO_DIM];
            for (int d = 0; d < NO_DIM; ++d) p[d] = double(vit->point()[d]);
            if ( !owned(p) ) continue;
            double const w = double(vit->info().weight());
            audit.owned += w; ++audit.nOwned;
            if ( psVertexMass && vit->info().psDegree() == 0 ) { audit.deg0 += w; ++audit.nDeg0; }
        }
        PS_FOREACH_FINITE_CELL
        {
            Cell_handle cell = itC;
            PSCellGeometry g;
            double Lag[NO_DIM][NO_DIM];
            for (int v = 0; v < NO_DIM; ++v)
                for (int i = 0; i < NO_DIM; ++i)
                    Lag[v][i] = double(cell->vertex(v+1)->point()[i]) - double(cell->vertex(0)->point()[i]);
            double const lagMass = userOptions.rhoBar() * std::fabs(determinant(Lag)) / factorial(NO_DIM);
            if ( psFilterCell(cell, userOptions, boxCoordinates, true, NULL, g) )
            {
                audit.tets += psVertexMass ? psVertexShareMass(cell) : lagMass;
                ++audit.nTets;
                if ( psVertexMass )
                    for (int v = 0; v <= NO_DIM; ++v)
                        if ( cell->vertex(v)->info().psDegree() == 0 ) { ++audit.nTetsDeg0; break; }   // must stay 0
                continue;
            }
            bool dummy = false;
#ifdef TEST_PADDING
            for (int v = 0; v <= NO_DIM; ++v) dummy = dummy || cell->vertex(v)->info().isDummy();
#endif
            double cen[NO_DIM];
            for (int d = 0; d < NO_DIM; ++d)
            {
                cen[d] = 0.;
                for (int v = 0; v <= NO_DIM; ++v) cen[d] += double(cell->vertex(v)->point()[d]);
                cen[d] /= double(NO_DIM + 1);
            }
            if ( !dummy && owned(cen) ) { audit.dropped += lagMass; ++audit.nDropped; }
        }
        // LAMINA_MASS_AUDIT=2 on one domain: the per-particle closure -- a particle's shares over the kept tets
        // of ALL its copies (periodic images) must add up to its weight; the worst offenders are listed
        if ( PSMassAudit::level() >= 2 && PSMassAudit::partition < 0 && psVertexMass )
        {
            std::unordered_map<uint64_t, double> share;
            std::unordered_map<uint64_t, std::vector<Vertex_handle> > copies;
            for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
            {
#ifdef TEST_PADDING
                if ( vit->info().isDummy() ) continue;
#endif
                copies[ vit->info().particleID() ].push_back( vit );
            }
            PS_FOREACH_FINITE_CELL
            {
                Cell_handle cell = itC;
                PSCellGeometry g;
                if ( !psFilterCell(cell, userOptions, boxCoordinates, true, NULL, g) ) continue;
                for (int v = 0; v <= NO_DIM; ++v)
                {
                    int32_t const deg = cell->vertex(v)->info().psDegree();
                    if ( deg > 0 ) share[ cell->vertex(v)->info().particleID() ] += double(cell->vertex(v)->info().weight()) / double(deg);
                }
            }
            std::vector< std::pair<double, uint64_t> > bad;
            double net = 0.;
            for (auto const &c : copies)
            {
                double const w = double( c.second[0]->info().weight() );
                double const dev = share[c.first] - w;
                if ( std::fabs(dev) > 1e-9 * w ) { bad.emplace_back( dev, c.first ); net += dev; }
            }
            std::sort( bad.begin(), bad.end(), [](auto const &a, auto const &b) { return std::fabs(a.first) > std::fabs(b.first); } );
            std::ostringstream s;
            s << std::setprecision(9) << "PS mass audit: per-particle closure: " << bad.size() << " of " << copies.size()
              << " particles off (net " << net << ")";
            for (size_t i = 0; i < bad.size() && i < 6; ++i)
            {
                s << "\n    id " << bad[i].second << " off " << bad[i].first << ", copies (Lagrangian position: degree):";
                for (Vertex_handle const &vh : copies[bad[i].second])
                {
                    s << " (";
                    for (int d = 0; d < NO_DIM; ++d) s << vh->point()[d] << (d + 1 < NO_DIM ? " " : ": ");
                    s << vh->info().psDegree() << ")";
                }
            }
            std::fprintf( stderr, "%s\n", s.str().c_str() );
        }
    }
}

// Allocates the moment grids' Real accumulators of a float-sum pass, or releases them for the fixed-point words.
static inline void psAllocMoments(PSPassCtx const &passCtx, bool const haveVel, bool const fxMomWanted, size_t const totalGrid)
{
    Quantities *quantities = passCtx.quantities;
    Field &field = passCtx.field;
    // (fxMomWanted: allocated when the pass knows whether each one is a fixed-point sum -- fx.ensureReal)
    if ( haveVel && !fxMomWanted )
        quantities->velocity.assign(totalGrid, Pvector<Real,noVelComp>::zero());
    if ( field.velocity_gradient && !fxMomWanted )
        quantities->velocity_gradient.assign(totalGrid, Pvector<Real,noGradComp>::zero());
    if ( field.velocity_dispersion && !fxMomWanted )
        quantities->velocity_dispersion.assign(totalGrid, Pvector<Real,noDispComp>::zero());
#ifdef SCALAR
    if ( field.scalar && !fxMomWanted )
        quantities->scalar.assign(totalGrid, Pvector<Real,noScalarComp>::zero());
    if ( field.scalar_gradient && !fxMomWanted )
        quantities->scalar_gradient.assign(totalGrid, Pvector<Real,noScalarGradComp>::zero());
#endif
    if ( fxMomWanted )
    {   // a grid left over from an earlier use of 'quantities' is released here, as the density is by the caller
        // (interpolateGrid_phaseSpace, ps_interpolation.cc)
        std::vector< Pvector<Real,noVelComp> >().swap( quantities->velocity );
        std::vector< Pvector<Real,noGradComp> >().swap( quantities->velocity_gradient );
        std::vector< Pvector<Real,noDispComp> >().swap( quantities->velocity_dispersion );
#ifdef SCALAR
        std::vector< Pvector<Real,noScalarComp> >().swap( quantities->scalar );
        std::vector< Pvector<Real,noScalarGradComp> >().swap( quantities->scalar_gradient );
#endif
    }
}

// LAMINA_TEST_DEGREES: checks the lazily computed vertex degrees of a --grid-window pass against the full pass.
static inline void psDebugDegreesCheck(PSPassCtx const &passCtx)
{
    DT &dt = passCtx.dt;
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    if ( Env::flag( "LAMINA_TEST_DEGREES" ) )
    {   // every vertex the bound walk computed must carry the full pass's count
        std::unordered_map<void const*, int32_t> full;
        size_t degDropped = 0;
        PS_FOREACH_FINITE_CELL
        {
            Cell_handle cell = itC;
            PSCellGeometry dgeo;
            if ( !psFilterCell(cell, userOptions, boxCoordinates, true, &degDropped, dgeo, true) ) continue;
            for (int v = 0; v <= NO_DIM; ++v) full[ &*cell->vertex(v) ] += 1;
        }
        size_t checked = 0, bad = 0;
        for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
        {
            int32_t const lazy = vit->info().psDegree();
            if ( lazy < 0 ) continue;
            ++checked;
            auto const it = full.find( &*vit );
            if ( lazy != ( it == full.end() ? 0 : it->second ) ) ++bad;
        }
        std::fprintf( stderr, "LAMINA_TEST_DEGREES: %zu lazy vertex degrees checked against the full pass, %zu differ\n", checked, bad );
        if ( bad ) throwError( "LAMINA_TEST_DEGREES: the lazy vertex degrees differ from the full pass." );
    }
}

// The face sums' units (--face-gradient) from a pass's bounds, and their zeroed words (int64: the threads add in any
// order) for every cell of the pass. False, with nothing changed, when a bound gives no unit.
static inline bool psFaceUnits(PSFxState &fx, PSFixedBounds const &fb, size_t const totalGrid)
{
    auto unit = [](double const bound, float &scale) { return psMomentFixedScale( bound, scale ) && scale > 0.f; };
    float sS = 0.f, sN = 0.f, sP = 0.f, sR = 0.f, sM = 0.f;
    if ( fx.faceVelocity && !( unit( fb.faceS, sS ) && unit( fb.faceN, sN ) && ( !fx.faceMomentum || unit( fb.faceP, sP ) ) ) )
        return false;
    // 'densityGradient_a': the face density's unit (its bound: the density times the section area, PSFixedBounds::addFace)
    if ( fx.faceDensity && !unit( fb.faceR, sR ) ) return false;
    // the density-weighted derivatives' whole momentum vector: the normal momentum's bound holds every component (vMax
    // bounds each), so its unit
    if ( fx.faceMomentum3 && !unit( fb.faceP, sM ) ) return false;
    size_t const faces = fx.faceCompact ? NO_DIM : 2 * NO_DIM;   // per cell: its lower faces, or lower and upper
    if ( fx.faceVelocity )
    {
        fx.faceS.scale = sS;
        fx.faceS.w.assign( totalGrid * faces * noVelComp, 0 );
        fx.faceN.scale = sN;
        fx.faceN.w.assign( totalGrid * faces, 0 );
        if ( fx.faceMomentum )
        {
            fx.faceP.scale = sP;
            fx.faceP.w.assign( totalGrid * faces, 0 );
        }
    }
    if ( fx.faceDensity )
    {
        fx.faceR.scale = sR;
        fx.faceR.w.assign( totalGrid * faces, 0 );
    }
    if ( fx.faceMomentum3 )
    {
        fx.faceM.scale = sM;
        fx.faceM.w.assign( totalGrid * faces * noVelComp, 0 );
    }
    return true;
}

// The mass grid's fixed-point bound of a pass: one walk over the tessellation's vertices -- under --ps-vertex-mass their total
// weight, else rho_bar times their Lagrangian bounding box; the larger of the two, deterministic. A --grid-window pass takes it
// too, not its window's own total: a share finer than the unit rounds to it, so a window's cells equal the full grid's bit for
// bit only in the same unit (the full run's, from the same partition's vertices).
static inline double psVertexMassBound(DT &dt, User_options const &userOptions)
{
    double wSum = 0., lagLo[NO_DIM], lagHi[NO_DIM];
    for (int d = 0; d < NO_DIM; ++d) { lagLo[d] = std::numeric_limits<double>::max(); lagHi[d] = -lagLo[d]; }
    for (DT::Finite_vertices_iterator vit = dt.finite_vertices_begin(); vit != dt.finite_vertices_end(); ++vit)
    {
#ifdef TEST_PADDING
        if ( vit->info().isDummy() ) continue;   // the filters drop every tet that touches one
#endif
        wSum += std::fabs( double(vit->info().weight()) );
        for (int d = 0; d < NO_DIM; ++d)
        {
            double const p = double( vit->point()[d] );
            lagLo[d] = std::min( lagLo[d], p );
            lagHi[d] = std::max( lagHi[d], p );
        }
    }
    double lagVolume = 1.;
    for (int d = 0; d < NO_DIM; ++d) lagVolume *= std::max( 0., lagHi[d] - lagLo[d] );
    return std::max( wSum, std::fabs( userOptions.rhoBar() ) * lagVolume );
}

// The CPU deposit's fixed-point units: the mass accumulator and the moment grids' units.
static inline void psCpuFixedUnits(PSPassCtx const &passCtx, PSGridsCtx const &gridsCtx, PSFxState &fx,
                                   bool const psVertexMass, PSFixedBounds const *const preBounds)
{
    DT &dt = passCtx.dt;
    User_options &userOptions = passCtx.userOptions;
    Quantities *quantities = passCtx.quantities;
    Field &field = passCtx.field;
    size_t const totalGrid = gridsCtx.totalGrid;
    PSFxWords &massFx = gridsCtx.massFx;
    float &massFxScale = gridsCtx.massFxScale;
    bool &massFxOn = gridsCtx.massFxOn;
    bool const (&fxSel)[PS_FX_N] = gridsCtx.fxSel;
    bool const massFxWanted = gridsCtx.massFxWanted, fxMomWanted = gridsCtx.fxMomWanted;
    // preBounds: the bound walk already ran for this pass (the empty-pass test in ps_interpolation.cc), with fx.kept as here
    PSFixedBounds walkBounds = preBounds ? *preBounds : PSFixedBounds();
    bool walked = preBounds != nullptr;
    // the pass's bounds, walked once whoever asks first (moment grids, face sums)
    auto bounds = [&]() -> PSFixedBounds const &
    {
        if ( !walked ) { walkBounds = psFxBoundWalk( passCtx, fx, psVertexMass ); walked = true; }
        return walkBounds;
    };

    // The mass accumulator: the density (double build) or the fixed-point grid from zero (massFx). Its unit must hold the pass's
    // mass before the loop sees a tet, so it comes from an upper bound found in one walk over the vertices (psVertexMassBound),
    // under --grid-window too: every run of a partition sums its shares in the same unit.
    if ( field.density && !massFxWanted )
        quantities->density.assign( totalGrid, Real(0.) );   // the float (double build: double) accumulator
    else if ( field.density )
    {
#if NO_DIM==3
        auto const window = TessellationCache::windowLoaded( dt );   // (from a flat mesh: the part's vertices do not make the bound)
        double const bound = userOptions.psFlat ? userOptions.psFlat->massBound
                           : window && window->degrees ? window->massBound : psVertexMassBound( dt, userOptions );
#else
        double const bound = psVertexMassBound( dt, userOptions );
#endif
        float scale = 0.f;
        if ( psMassFixedScale( bound, scale ) )
        {
            massFx.w.assign( totalGrid, 0 );
            massFxScale = scale;
            massFxOn = true;
        }
        else
            quantities->density.assign( totalGrid, Real(0.) );   // (no vertices / no mass: the float grid)
    }

    // The moment grids as fixed-point sums (fxg): their units need bounds before the loop deposits. No cheap vertex walk bounds
    // the gradients or volumes, so they come from the bound walk (psFxBoundWalk; under --grid-window the window's tets only). DW
    // is not accumulated when the mass grid is this pass's own words.
    if ( fxMomWanted )
    {
        bool any = false;
        for (int g = 0; g < PS_FX_N; ++g) any = any || ( fxSel[g] && !( g == PS_FX_DW && massFxOn ) );
        if ( any )
        {
            PSFixedBounds const &fb = bounds();
            for (int g = 0; g < PS_FX_N; ++g)
            {
                if ( !fxSel[g] || ( g == PS_FX_DW && massFxOn ) ) continue;
                bool const byFaces = g == PS_FX_GRAD && fx.face && !passCtx.windowMode && Env::tristate( "LAMINA_MESH_DEPOSIT" ) != 0;
                float const scale = fx.unit( g, byFaces ? fb.gradBound() : fb.B[g] );
                if ( scale > 0.f ) fx.start( g, scale );
                else fx.ensureReal( g );
            }
        }
        else
            for (int g = 0; g < PS_FX_N; ++g)
                if ( !( g == PS_FX_DW && massFxOn ) ) fx.ensureReal( g );   // (nothing selected: a no-op)
    }
    // --face-gradient: the face sums' units, from the same bounds; their int64 words for every cell of the pass. No unit (a
    // bound that is not finite): the face gradient is off for the pass.
    if ( fx.face )
    {
        bool const units = psFaceUnits( fx, bounds(), totalGrid );
        if ( !units && fx.faceDensity )
            throwError( std::string( "PS-DTFE: the face sums' bounds give no fixed-point unit, so " )
                        + ( fx.faceMomentum3 ? "the density-weighted derivatives" : "'densityGradient_a'" )
                        + " cannot be made (a non-finite position, velocity or mass is the usual cause)." );
        if ( !units && userOptions.psNoStreamAverage )
            throwError( "PS-DTFE: the face sums' bounds give no fixed-point unit, and '--ps-no-stream-average' left no "
                        "stream-average gradient to fall back on: run without '--ps-no-stream-average'." );
        if ( !units )
        {
            PSFixedBounds const &fb = bounds();
            fx.face = false;
            MESSAGE::Warning warning( userOptions.verboseLevel );
            warning << "PS-DTFE: the face sums' bounds (" << fb.faceS << ", " << fb.faceN << ") give no fixed-point unit; "
                    << "'--face-gradient' is off for this pass (its gradient stays the stream average).\n" << MESSAGE::EndWarning;
        }
    }
    fx.logUnits( massFxOn ? massFxScale : 0.f );
}
