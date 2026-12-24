// Part of ps_interpolation.cc (included in order inside its #ifdef PHASE_SPACE, never compiled alone). The shared-face deposit
// (mesh_deposit.h) as the CPU pass's main path: which passes take it (psMeshEligible), the triangulation as flat arrays, the
// pass's words as its target, and the tetrahedra it leaves to the cell-by-cell loop (psMeshDeposit).

#if NO_DIM==3

// what the pass did, for the log and the loop after it
struct PSMeshPass
{
    bool on = false;                      // the mesh deposit ran: the loop deposits only 'left'
    std::vector<Cell_handle> left;        // the tetrahedra it left out, in the cells' order
    size_t tets = 0, flat = 0, wrapped = 0, thin = 0, far = 0;   // deposited; left out: why
    size_t nDegenerate = 0;               // (the loop's count: cells its filter would have dropped as non-invertible)
    double gatherSec = 0., depositSec = 0.;
    meshDeposit::Report rep;
};

// Whether the shared-face deposit can make every sum this pass asks for: a periodic single-build exact deposit on the CPU of the
// density, the velocity, the mass-weighted sums (momentum, dispersion), the streams, the caustic bits and the compact face sums.
// Everything else keeps the loop.
static inline bool psMeshEligible(PSPassCtx const &passCtx, PSGridsCtx const &gridsCtx, PSFxState const &fx,
                                  bool const metalDeposited, bool const massAudit, bool const slabMode)
{
    User_options const &u = passCtx.userOptions;
    Field const &f = passCtx.field;
    if ( !std::is_same<Real, float>::value || metalDeposited || massAudit || slabMode || !gridsCtx.psExact || !u.periodic ) return false;
    if ( Env::tristate( "LAMINA_MESH_DEPOSIT" ) == 0 ) return false;
    if ( u.psHaloRelease > Real(0.) || u.psCausticCusps || u.psMap || u.psTetTouchOut() || psCellStreams::on() ) return false;
    if ( fixedShareTestNanEvery() || !PSCpuProfile::projVolumes() ) return false;   // (the tests' hooks into the loop)
    for (int g = 0; g < PS_FX_CPU_N; ++g)
    {
        if ( !gridsCtx.fxSel[g] || ( g == PS_FX_DW && gridsCtx.massFxOn ) ) continue;   // (the mass grid's words are that one's too)
        if ( g == PS_FX_SCAL || g == PS_FX_SG || g == PS_FX_RM || ( g == PS_FX_GRAD && !fx.face ) ) return false;
        if ( fx.fxg[g].w.empty() ) return false;
    }
    if ( f.density && !gridsCtx.massFxOn ) return false;
    if ( fx.face && ( !fx.faceCompact || ( fx.faceVelocity && fx.faceS.w.empty() ) || ( fx.faceDensity && fx.faceR.w.empty() )
                      || ( fx.faceMomentum3 && fx.faceM.w.empty() ) ) ) return false;
    // (the deposit numbers vertices and tetrahedra in 32 bits)
    return size_t( passCtx.dt.number_of_vertices() ) < size_t( 1 ) << 31 && size_t( passCtx.noTotalCells ) < size_t( 1 ) << 32;
}

// The triangulation 'dt' as the deposit's arrays: the vertices, the kept tetrahedra ('handles': their cells), the mean particle
// spacing; what stays with the loop goes to 'out'
static void psMeshGather(PSPassCtx const &passCtx, PSGridsCtx const &gridsCtx, PSFxState const &fx, bool const psVertexMass,
                         int const maxThreads, double const (&lo)[3], double const (&len)[3], double const (&dx)[3],
                         double const cellVolume, meshDeposit::Mesh &mesh, std::vector<Cell_handle> &handles, double &unit, PSMeshPass &out)
{
    DT &dt = passCtx.dt;
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    bool const needVel = gridsCtx.haveVel || fx.face || gridsCtx.dispNeedsOwnWeight;
    bool const caustics = gridsCtx.psCaustics, flags = psFlagsWanted( userOptions );
    uint16_t const NEGATIVE = 2;   // (orientBits' parity bits: 1 upright, 2 folded)

    // The vertices, numbered in the triangulation's order; the number stands in the vertex's degree slot while the cells are read
    std::vector<Vertex_handle> vh;
    vh.reserve( dt.number_of_vertices() );
    for (auto it = dt.finite_vertices_begin(); it != dt.finite_vertices_end(); ++it) vh.push_back( it );
    size_t const nV = vh.size();
    mesh.x.resize( 3 * nV );
    mesh.q.resize( 3 * nV );
    mesh.v.assign( 3 * nV, 0.f );
    std::vector<int32_t> degree( nV );
    double corner[3] = { 1e300, 1e300, 1e300 };
    for (size_t i = 0; i < nV; ++i)
        for (int d = 0; d < 3; ++d) corner[d] = std::min( corner[d], double( vh[i]->point()[d] ) );
    poolRanges( nV, size_t( 1 ) << 15, maxThreads, [&](size_t const a, size_t const b)
    {
        for (size_t i = a; i < b; ++i)
        {
            auto &info = vh[i]->info();
            degree[i] = info.psDegree();
            info.psDegree() = int32_t( i );
            for (int d = 0; d < 3; ++d)
            {
                // the image of the position nearest the vertex's place in the unfolded sheet: neighbours in the sheet are neighbours
                double const q = double( vh[i]->point()[d] );
                double p = double( info.eulerianPosition( d ) );
                p += len[d] * std::nearbyint( ( q - p ) / len[d] );
                mesh.x[3*i+d] = ( p - lo[d] ) / dx[d];
                mesh.q[3*i+d] = float( q - corner[d] );
                if ( needVel ) mesh.v[3*i+d] = float( info.velocity( d ) );
            }
        }
    } );

    // The tetrahedra, a chunk at a time: the loop's own filter and mass, and which of them stay with the loop
    enum : uint8_t { DROP = 0, KEEP, FLAT, WRAPPED, THIN };
    std::vector<uint8_t> what( kCellChunk );
    std::vector<uint32_t> cTet( 4 * kCellChunk );
    std::vector<double> cMass( kCellChunk );
    std::vector<uint16_t> cBits( kCellChunk );
    double const thinCut = [] { std::string const s = Env::text( "LAMINA_MESH_THIN" ); return s.empty() ? 1e300 : std::atof( s.c_str() ); }();
    std::atomic<size_t> degenerate{ 0 }, flatDropped{ 0 };
    double const rhoBar = double( userOptions.rhoBar() );
    // --grid-window: a tetrahedron that stays more than a cell clear of the window leaves nothing in it (a partition loaded for the
    // window holds none of them; one built just now holds them all)
    auto const outside = [&](PosReal const (&ep)[NO_DIM+1][NO_DIM]) { return passCtx.windowMode && !psWindowTouched( passCtx, ep, 1 ); };
    forFiniteCellChunks( dt, [&](Cell_handle const *const cells, size_t const count)
    {
        chunkRanges( count, [&](size_t const a, size_t const b)
        {
            size_t nDeg = 0, nFlat = 0;
            for (size_t i = a; i < b; ++i)
            {
                Cell_handle cell = cells[i];
                PSCellGeometry geo;
                what[i] = DROP;
                if ( !psFilterCell( cell, userOptions, boxCoordinates, true, &nDeg, geo, false, outside ) ) { nFlat += geo.flatDropped; continue; }
                uint32_t *const t = &cTet[4*i];
                double m = 0.;
                bool number = true;                   // (a velocity that is none: the loop leaves such shares out and says so)
                for (int v = 0; v < 4; ++v)
                {
                    auto &info = cell->vertex(v)->info();
                    t[v] = uint32_t( info.psDegree() );
                    if ( needVel ) for (size_t d = 0; d < 3; ++d) number = number && std::isfinite( mesh.v[3*size_t(t[v])+d] );
                    if ( psVertexMass && degree[t[v]] > 0 ) m += double( info.weight() ) / double( degree[t[v]] );   // (psVertexShareMass)
                }
                double Lag[3][3];
                for (int v = 0; v < 3; ++v)
                    for (int d = 0; d < 3; ++d)
                        Lag[v][d] = double( cell->vertex(v+1)->point()[d] ) - double( cell->vertex(0)->point()[d] );
                if ( !psVertexMass ) m = rhoBar * std::fabs( determinant( Lag ) ) / 6.;
                cMass[i] = m > 0. ? m : 0.;
                cBits[i] = uint16_t( geo.cellDet > 0. ? 1 : NEGATIVE );
                if ( caustics ) cBits[i] |= uint16_t( PSCausticClass::analyzeTet( geo.Ax, Lag ).bits );
                what[i] = KEEP;
                if ( geo.flat || !number || !std::isfinite( m ) ) { what[i] = FLAT; continue; }
                for (int v = 0; v < 3; ++v)
                    for (int d = 0; d < 3; ++d)
                        if ( std::fabs( mesh.x[3*size_t(t[v+1])+d] - mesh.x[3*size_t(t[0])+d] - geo.Ax[v][d] / dx[d] )
                             > 0.25 * double( passCtx.nGrid[d] ) ) what[i] = WRAPPED;
                if ( what[i] == KEEP && 6. * cMass[i] * cellVolume > thinCut * rhoBar * cellVolume * geo.cellAbsDet ) what[i] = THIN;
            }
            degenerate += nDeg;
            flatDropped += nFlat;
        } );
        for (size_t i = 0; i < count; ++i)
        {
            if ( what[i] == DROP ) continue;
            if ( what[i] != KEEP )
            {
                out.left.push_back( cells[i] );
                ++( what[i] == FLAT ? out.flat : what[i] == WRAPPED ? out.wrapped : out.thin );
                continue;
            }
            mesh.tet.insert( mesh.tet.end(), &cTet[4*i], &cTet[4*i] + 4 );
            mesh.mass.push_back( cMass[i] );
            if ( caustics || flags ) mesh.bits.push_back( cBits[i] );
            handles.push_back( cells[i] );
        }
    } );
    for (size_t i = 0; i < nV; ++i) vh[i]->info().psDegree() = degree[i];
    std::vector<int32_t>().swap( degree );
    std::vector<Vertex_handle>().swap( vh );
    out.nDegenerate = degenerate.load();
    psFlatDropped += flatDropped.load();

    // the mean particle spacing, from the tetrahedra (6.77 to a particle in a Delaunay tessellation of a glass)
    {
        double hi[3] = { 0., 0., 0. };
        for (size_t i = 0; i < nV; ++i) for (int d = 0; d < 3; ++d) hi[d] = std::max( hi[d], double( mesh.q[3*i+d] ) );
        unit = std::cbrt( hi[0] * hi[1] * hi[2] / double( std::max<size_t>( 1, nV ) ) );
        if ( !( unit > 0. ) ) unit = 1.;
        for (float &q : mesh.q) q = float( double( q ) / unit );
    }
    mesh.offGrid();
}

// The tetrahedra a flat partition leaves to the loop, as cells of the (else empty) triangulation: their vertices with what the
// loop reads of one; the cells have no neighbours
static void psFlatCells(PSFlatPartition const &F, std::vector<uint32_t> const &tets, DT &dt, std::vector<Cell_handle> &cells)
{
    std::unordered_map<uint32_t, Vertex_handle> made;
    for (size_t k = 0; k + 3 < tets.size(); k += 4)
    {
        Vertex_handle v[4];
        for (size_t j = 0; j < 4; ++j)
        {
            uint32_t const i = tets[k+j];
            Vertex_handle &h = made[i];
            if ( h == Vertex_handle() )
            {
                h = dt.tds().create_vertex();
                h->set_point( Point( F.lag[3*size_t(i)], F.lag[3*size_t(i)+1], F.lag[3*size_t(i)+2] ) );
                auto &info = h->info();
                info.setWeight( Real( F.weight[i] ) );
                info.setDensity( Real(1.) );   // (inside the tessellation: psFilterCell's hull test)
                info.psDegree() = F.degree[i];
                for (int d = 0; d < 3; ++d)
                {
                    info.eulerianPosition( d ) = PosReal( F.pos[3*size_t(i)+size_t(d)] );
                    info.velocity( d ) = Real( F.vel[3*size_t(i)+size_t(d)] );
                }
            }
            v[j] = h;
        }
        Cell_handle const c = dt.tds().create_cell( v[0], v[1], v[2], v[3] );
        psCanonicalCell( c );
        cells.push_back( c );
    }
}

// The streams' own gradient, summed over the streams (mesh_faces.h, OpenFace): to the open faces' share, which the deposit left in
// its words, the differences of the velocity's sums over the cells' faces
static void psMeshStreamGradient(PSPassCtx const &passCtx, PSFxState &fx, int const threads)
{
    size_t dims[3], stride[3];
    bool wraps[3];
    for (int d = 0; d < 3; ++d) { dims[d] = size_t( passCtx.subDims[d] ); wraps[d] = dims[d] == size_t( passCtx.nGrid[d] ); }
    stride[0] = dims[1] * dims[2]; stride[1] = dims[2]; stride[2] = 1;
    int64_t const *const S = fx.faceS.w.data();
    int64_t *const G = fx.fxg[PS_FX_GRAD].w.data();
    double const scale = double( fx.fxg[PS_FX_GRAD].scale ) / double( fx.faceS.scale );
    parallelRanges( dims[0], threads, [&](size_t const from, size_t const to)
    {
        size_t at[3];
        for (at[0] = from; at[0] < to; ++at[0])
            for (at[1] = 0; at[1] < dims[1]; ++at[1])
                for (at[2] = 0; at[2] < dims[2]; ++at[2])
                {
                    size_t const c = at[0] * stride[0] + at[1] * stride[1] + at[2];
                    for (size_t a = 0; a < 3; ++a)
                    {   // (past the pass's box no tetrahedron reaches: its faces there are empty)
                        bool const end = at[a] + 1 == dims[a];
                        int64_t const *const low = S + 9 * c + 3 * a;
                        int64_t const *const up = !end ? low + 9 * stride[a] : wraps[a] ? low - 9 * stride[a] * at[a] : nullptr;
                        for (size_t i = 0; i < 3; ++i)
                            G[9 * c + 3 * i + a] += int64_t( std::llrint( double( ( up ? up[i] : 0 ) - low[i] ) * scale ) );
                    }
                }
    } );
}

// The words of a cell that no tetrahedron reaches are not all 0: the sums along its lines cancel to rounding only, and a mean
// would divide the one leftover by the other. Where the pass covers less than 1e-9 of a cell, its velocity's sums and their
// weight are 0; where it brings less than 1e-12 of the mean mass, that mass and the sums weighted by it are.
static void psMeshSilence(PSGridsCtx const &gridsCtx, PSFxState &fx, double const cellVolume, double const meanMass, int const threads)
{
    PSFxWords &weight = fx.fxg[PS_FX_MOMW], &own = fx.fxg[PS_FX_DW], &mass = gridsCtx.massFxOn ? gridsCtx.massFx : own;
    int64_t const v = int64_t( 1e-9 * cellVolume * double( weight.scale ) );      // (as words)
    int64_t const m = int64_t( 1e-12 * meanMass * double( gridsCtx.massFxOn ? gridsCtx.massFxScale : own.scale ) );
    auto const clear = [](PSFxWords &w, size_t const parts, size_t const c)
    {
        if ( !w.w.empty() ) std::fill_n( w.w.data() + parts * c, parts, int64_t( 0 ) );
    };
    parallelRanges( std::max( weight.w.size(), mass.w.size() ), threads, [&](size_t const from, size_t const to)
    {
        for (size_t c = from; c < to; ++c)
        {
            if ( !weight.w.empty() && weight.w[c] < v )
            {
                weight.w[c] = 0;
                clear( fx.fxg[PS_FX_MOM], noVelComp, c );
                clear( fx.fxg[PS_FX_GRAD], noGradComp, c );
            }
            if ( !mass.w.empty() && mass.w[c] < m )
            {
                mass.w[c] = 0;
                clear( own, 1, c );
                clear( fx.fxg[PS_FX_DV], noVelComp, c );
                clear( fx.fxg[PS_FX_M2], noDispComp, c );
            }
        }
    } );
}

static void psMeshDeposit(PSPassCtx const &passCtx, PSGridsCtx const &gridsCtx, PSFxState &fx, bool const psVertexMass,
                          int const maxThreads, bool const grow, PSMeshPass &out, PSFlatPartition *const flat = nullptr)
{
    User_options &userOptions = passCtx.userOptions;
    Box &boxCoordinates = passCtx.boxCoordinates;
    double const t0 = PSCpuProfile::now();
    double lo[3], len[3], dx[3], cellVolume = 1.;
    for (int d = 0; d < 3; ++d)
    {
        lo[d] = double( boxCoordinates[2*d] );
        len[d] = double( boxCoordinates[2*d+1] ) - lo[d];
        dx[d] = double( passCtx.dx[d] );   // (the loop's cells: the grid of the tetrahedra it still deposits is the same)
        cellVolume *= dx[d];
    }
    double const rhoBar = double( userOptions.rhoBar() );
    bool const caustics = gridsCtx.psCaustics, flags = psFlagsWanted( userOptions );
    uint16_t const NEGATIVE = 2;   // (orientBits' parity bits: 1 upright, 2 folded)

    meshDeposit::Mesh gathered;
    meshDeposit::Mesh &mesh = flat ? flat->mesh : gathered;
    std::vector<Cell_handle> handles;
    double unit = 0.;
    if ( flat )
    {
        unit = flat->spacing;
        out.nDegenerate = flat->nDegenerate;
        psFlatDropped += (long long)( flat->nFlatDropped );
        out.flat = flat->nLeftFlat;
        out.wrapped = flat->nLeftWrapped;
    }
    else psMeshGather( passCtx, gridsCtx, fx, psVertexMass, maxThreads, lo, len, dx, cellVolume, mesh, handles, unit, out );
    double const t1 = PSCpuProfile::now();
    out.gatherSec = t1 - t0;

    meshDeposit::Grid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = long( passCtx.nGrid[d] );
        grid.origin[d] = long( passCtx.subOrigin[d] );
        grid.dims[d] = long( passCtx.subDims[d] );
    }
    grid.periodic = true;
    grid.spacing = unit / std::cbrt( cellVolume );
    grid.mean = rhoBar * cellVolume;

    meshDeposit::Target target;
    auto const words = [](PSFxWords &w, double const factor)
    {
        meshDeposit::Words W;
        if ( !w.w.empty() ) { W.w = w.w.data(); W.scale = double( w.scale ) * factor; }
        return W;
    };
    if ( gridsCtx.massFxOn ) { target.mass.w = gridsCtx.massFx.w.data(); target.mass.scale = double( gridsCtx.massFxScale ); }
    target.volume = words( fx.fxg[PS_FX_SV], 1. );
    target.weight = words( fx.fxg[PS_FX_MOMW], cellVolume );
    target.velocity = words( fx.fxg[PS_FX_MOM], cellVolume );
    if ( fx.face )
        for (int a = 0; a < 3; ++a)
        {
            double const area = dx[( a + 1 ) % 3] * dx[( a + 2 ) % 3];
            target.faceVelocity[a] = words( fx.faceS, area );
            target.faceArea[a] = words( fx.faceN, area );
            target.faceFlux[a] = words( fx.faceP, area / ( rhoBar * cellVolume ) );
            target.openFaces[a] = words( fx.fxg[PS_FX_GRAD], area );
            target.faceDensity[a] = words( fx.faceR, area / ( rhoBar * cellVolume ) );
            target.faceMomentum[a] = words( fx.faceM, area / ( rhoBar * cellVolume ) );
        }
    target.momentum = words( fx.fxg[PS_FX_DV], 1. );
    target.momentumWeight = words( fx.fxg[PS_FX_DW], 1. );
    target.second = words( fx.fxg[PS_FX_M2], 1. );
    static_assert( sizeof( PSCausticClass::CausticMask ) == sizeof( uint16_t ), "the caustic mask's type" );
    if ( caustics ) target.bits = reinterpret_cast<uint16_t*>( gridsCtx.orientBits.data() );
    if ( flags ) { target.flipped = gridsCtx.flippedFlag.data(); target.flippedBit = NEGATIVE; }
    target.covered = gridsCtx.streamCount.data();

    std::vector<uint32_t> far;
    out.rep = meshDeposit::run( mesh, grid, target, maxThreads, grow, far );
    if ( target.openFaces[0].w ) psMeshStreamGradient( passCtx, fx, maxThreads );   // (the face words hold the mesh's sums alone so far)
    psMeshSilence( gridsCtx, fx, cellVolume, grid.mean, maxThreads );
    out.tets = mesh.tets() - far.size();
    out.far = far.size();
    if ( flat )
    {
        std::vector<uint32_t> tets = flat->left;
        for (uint32_t const t : far) tets.insert( tets.end(), &mesh.tet[4*size_t(t)], &mesh.tet[4*size_t(t)] + 4 );
        psFlatCells( *flat, tets, passCtx.dt, out.left );
        mesh = meshDeposit::Mesh();   // (the last use: PSFlatPartition holds one pass's partition)
    }
    else for (uint32_t const t : far) out.left.push_back( handles[t] );
    out.depositSec = PSCpuProfile::now() - t1;
    out.on = true;
    if ( PSCpuProfile::on() )
        std::fprintf( stderr, "PS-DTFE mesh deposit: %zu tets in %zu blocks, %zu faces cut (%.3f open); gather %.2f s, deposit %.2f s "
                      "wall on %d thread(s): fields %.2f, cutting %.2f, adding %.2f of %.2f thread-s; left to the loop: %zu flat, %zu wrapped, "
                      "%zu thin, %zu large; %zu faces cut to polygons, density-weighted: %zu tets in one cell, %zu cut to pieces\n",
                      out.tets, out.rep.blocks, out.rep.faces,
                      double( out.rep.open ) / double( std::max<size_t>( 1, out.rep.faces ) ), out.gatherSec, out.depositSec, out.rep.threads,
                      out.rep.gatherSec, out.rep.cutSec, out.rep.flushSec, out.rep.threadSec, out.flat, out.wrapped, out.thin, out.far,
                      out.rep.steep, out.rep.whole, out.rep.pieces );
}
#endif
