// Part of ps_interpolation.cc (included in order inside its #ifdef PHASE_SPACE, never compiled alone). The partition without
// CGAL's structures (ps_flat_partition.h): from points to the mesh the shared-face deposit takes.

#if NO_DIM==3

// a run they are made for, whatever it deposits
static bool psFlatRun(User_options &u)
{
    if ( Env::tristate( "LAMINA_FLAT_PARTITION" ) == 0 ) return false;
    if ( !u.periodic || !u.psExactDeposit || u.psUseMetal || u.psWindowOn || u.psServe || u.Voronoi || !u.aField.selected() ) return false;
    if ( u.psLagAlphaRadius > 0. || u.psMap || u.psTetTouchOut() || u.aField.triangulation ) return false;
    // (the tests' and the debugger's ways into the loop over CGAL's cells)
    if ( Env::tristate( "LAMINA_MESH_DEPOSIT" ) == 0 || PSMassAudit::on() || fixedShareTestNanEvery() || !PSCpuProfile::projVolumes() ) return false;
    if ( Env::tristate( "LAMINA_DEPOSIT_SLABS" ) == 1 || Env::flag( "LAMINA_TEST_FX_BOUNDS" ) || Env::flag( "LAMINA_TEST_DEGREES" ) ) return false;
    return true;
}

// the settings of such a run that need CGAL's structures, by the names of the report's 'slower=' (jobs.cc slower_text)
static std::vector<char const*> psFlatAgainst(User_options &u)
{
    Field &f = u.aField;
    std::vector<char const*> out;
    auto const add = [&](bool const on, char const *const name) { if ( on ) out.push_back( name ); };
    add( !std::is_same<Real, float>::value, "double" );
    // (a cache folder with '--flat-mesh' takes the partitions' flat meshes; without it, CGAL's tessellations)
    add( !u.tessellationCacheDir.empty() && !u.psServeFlat, "tessellation-cache" );
    add( u.uField.selected(), "cell-centre-values" );
    add( u.psHaloRelease > Real(0.), "halo-release" );
    add( u.psCausticCusps, "cusps" );
    add( psCellStreams::on(), "per-stream" );
    add( f.velocity_std, "velocity-std" );
    add( f.scalar || f.scalar_gradient, "scalar" );
    add( ( f.velocity_gradient || f.velocity_divergence || f.velocity_shear || f.velocity_vorticity || f.density_gradient
           || f.selectedDensityWeightedDerivatives() ) && !u.faceGradient, "per-tet-gradient" );
    return out;
}

bool psFlatWanted(User_options &u) { return psFlatRun( u ) and psFlatAgainst( u ).empty(); }

std::string psSlowerBecause(User_options &u)
{
    std::string out;
    if ( psFlatRun( u ) )
        for (char const *const name : psFlatAgainst( u )) out += ( out.empty() ? "" : "," ) + std::string( name );
    return out;
}

bool psFlatServeWanted(User_options const &u)
{
    // (with a cache folder but not '--flat-mesh', CGAL's tessellations are what is kept)
    return std::is_same<Real, float>::value && Env::tristate( "LAMINA_FLAT_PARTITION" ) != 0 && u.psServe
           && u.psServeFlat == !u.tessellationCacheDir.empty() && u.periodic && u.psLagPadding >= Real(3.) && !( u.psLagAlphaRadius > 0. ) && !u.psFlatTets;
}

namespace
{
// A tetrahedron of the flat arrays with the reads psFilterCell makes of a CGAL cell, its vertices in the canonical order
// (ps_vertex_order.h): the same arithmetic on the same numbers, so the same answer
struct PSFlatRef
{
    PSFlatPartition const *F;
    uint32_t v[4];
    struct PointRef { double const *p; double operator[](int const d) const { return p[d]; } };
    struct InfoRef
    {
        PSFlatPartition const *F;
        size_t i;
        bool isDummy() const { return false; }
        Real density() const { return Real(1.); }
        PosReal eulerianPosition(int const d) const { return PosReal( F->pos[3*i+size_t(d)] ); }
    };
    struct VertexRef
    {
        PSFlatPartition const *F;
        size_t i;
        VertexRef const *operator->() const { return this; }
        PointRef point() const { return PointRef{ &F->lag[3*i] }; }
        InfoRef info() const { return InfoRef{ F, i }; }
    };
    PSFlatRef *operator->() { return this; }
    VertexRef vertex(int const k) const { return VertexRef{ F, size_t( v[k] ) }; }
    PSFlatRef(PSFlatPartition const &P, int32_t const *const c) : F( &P )
    {
        int idx[4] = { 0, 1, 2, 3 }, swaps = 0;
        auto const less = [&](int const a, int const b)
        {
            double const *const p = &P.lag[3*size_t(c[a])], *const q = &P.lag[3*size_t(c[b])];
            for (int d = 0; d < 3; ++d) if ( p[d] != q[d] ) return p[d] < q[d];
            return false;
        };
        for (int i = 1; i < 4; ++i)
            for (int j = i; j > 0 && less( idx[j], idx[j-1] ); --j) { std::swap( idx[j], idx[j-1] ); ++swaps; }
        if ( swaps & 1 ) std::swap( idx[2], idx[3] );
        for (int k = 0; k < 4; ++k) v[k] = uint32_t( c[idx[k]] );
    }
};
// The flat mesh's numbers of the vertices of the partition's own tetrahedra ('need'), from all tetrahedra around them, which are
// here ('real': a finite one; 'deposits': the filter kept it; F.degree is whole for every vertex of these): the density as
// vertexDensity forms it, the mass ratio as prepareVertexMass does, each term the same arithmetic on the same canonical order
template <class Real1, class Deposits>
static void psFlatKeepStars(PSFlatPartition &F, flatDelaunay::Tessellation const &T, std::vector<uint8_t> const &need,
                            User_options const &userOptions, Real1 const &real, Deposits const &deposits)
{
    struct Star { double lag = 0., euler = 0., lagDeposit = 0., mass = 0.; };
    std::vector<Star> star( F.n );
    for (size_t c = 0; c < T.cells(); ++c)
    {
        if ( !real( c ) ) continue;
        flatDelaunay::Cell const &C = T.at( c );
        if ( !( need[size_t(C.v[0])] | need[size_t(C.v[1])] | need[size_t(C.v[2])] | need[size_t(C.v[3])] ) ) continue;
        PSFlatRef const cell( F, C.v );
        double const *q[4];
        for (int v = 0; v < 4; ++v) q[v] = &F.lag[3*size_t(cell.v[v])];
        double const lag = double( K::Tetrahedron_3( Point( q[0][0], q[0][1], q[0][2] ), Point( q[1][0], q[1][1], q[1][2] ),
                                                     Point( q[2][0], q[2][1], q[2][2] ), Point( q[3][0], q[3][1], q[3][2] ) ).volume() );
        double E[3][3];
        for (int v = 0; v < 3; ++v) for (size_t d = 0; d < 3; ++d) E[v][d] = F.pos[3*size_t(cell.v[v+1])+d] - F.pos[3*size_t(cell.v[0])+d];
        double const euler = double( simplexVolume( E ) );
        bool const mass = deposits( c );
        double m = 0., lagDeposit = 0.;
        if ( mass )
        {
            double L[3][3];
            for (int v = 0; v < 3; ++v) for (size_t d = 0; d < 3; ++d) L[v][d] = q[v+1][d] - q[0][d];
            lagDeposit = std::fabs( determinant( L ) ) * ( 1. / factorial( NO_DIM ) );
            for (int v = 0; v < 4; ++v) m += double( F.weight[cell.v[v]] ) / double( F.degree[cell.v[v]] );
        }
        for (int v = 0; v < 4; ++v)
        {
            Star &s = star[cell.v[v]];
            s.lag += lag;
            s.euler += euler;
            s.lagDeposit += lagDeposit;
            s.mass += m;
        }
    }
    double const rhoBar = double( userOptions.averageDensity );
    F.density.assign( F.n, Real(0.) );
    F.massRatio.assign( F.n, 0. );
    for (size_t i = 0; i < F.n; ++i)
    {
        if ( !need[i] ) continue;
        Star const &s = star[i];
        F.density[i] = s.euler > 0. ? Real( rhoBar * double( Real( s.lag ) ) / s.euler ) : Real(0.);
        F.massRatio[i] = s.lagDeposit > 0. ? s.mass / ( rhoBar * s.lagDeposit ) : 0.;
    }
}
} // namespace

void psFlatCanonical(PSFlatPartition const &F, uint32_t const *const c, uint32_t *const out)
{
    int32_t const in[4] = { int32_t( c[0] ), int32_t( c[1] ), int32_t( c[2] ), int32_t( c[3] ) };
    PSFlatRef const cell( F, in );
    for (int k = 0; k < 4; ++k) out[k] = cell.v[k];
}

bool psFlatTessellate(PSFlatPartition &F, User_options &userOptions, std::string &why)
{
    size_t const n = F.n;
    if ( n < 5 ) { why = "too few points"; return false; }
    if ( n > size_t( 1 ) << 26 ) { why = "more than 67 million points in one partition"; return false; }   // (its cells' links are 32-bit)
    for (size_t i = 0; i < n; ++i)
        if ( !( F.weight[i] > 0.f && std::isfinite( F.weight[i] ) ) ) { why = "a particle without weight"; return false; }
    {   // (a sum that is no number tells of any term that is none; a double holds 1e4 particles' worth of the largest floats)
        double s = 0.;
        for (double const p : F.pos) s += p;
        for (double const p : F.lag) s += p;
        double t = 0.;
        for (float const v : F.vel) t += double( v );
        if ( !std::isfinite( s ) || !std::isfinite( t ) ) { why = "a position or velocity that is not a number"; return false; }
    }
    double t0 = PSCpuProfile::now();
    flatDelaunay::Tessellation T;
    T.build( F.lag.data(), n );
    F.delaunaySec += PSCpuProfile::now() - t0;
    t0 = PSCpuProfile::now();
    if ( !T.left.empty() ) { why = "equal Lagrangian positions"; return false; }

    // the grid, as the pass has it (interpolateGrid_phaseSpace, psMeshDeposit)
    Box &box = userOptions.region;
    double lo[3], len[3], dx[3], cellVolume = 1.;
    long nGrid[3];
    for (int d = 0; d < 3; ++d)
    {
        nGrid[d] = long( userOptions.gridSize[size_t(d)] );
        lo[d] = double( box[2*d] );
        len[d] = double( box[2*d+1] ) - lo[d];
        dx[d] = double( Real( ( box[2*d+1] - box[2*d] ) / userOptions.gridSize[size_t(d)] ) );
        cellVolume *= dx[d];
    }
    double const rhoBar = double( userOptions.rhoBar() );
    bool const vertexMass = userOptions.psVertexMass, caustics = userOptions.psCaustics;
    bool const flags = psFlagsWanted( userOptions );
    int const nSub = std::max( 1, userOptions.psAvgSubsamples );

    // the points' places: in the unfolded sheet, in grid cells, and what the bounds need of the whole set
    meshDeposit::Mesh &mesh = F.mesh;
    double corner[3] = { 1e300, 1e300, 1e300 }, top[3] = { -1e300, -1e300, -1e300 }, wSum = 0.;
    mesh.x.resize( 3 * n );
    for (size_t i = 0; i < n; ++i)
    {
        wSum += double( F.weight[i] );
        for (int d = 0; d < 3; ++d)
        {
            double const q = F.lag[3*i+d];
            double p = F.pos[3*i+d];
            p += len[d] * std::nearbyint( ( q - p ) / len[d] );
            mesh.x[3*i+d] = ( p - lo[d] ) / dx[d];
            corner[d] = std::min( corner[d], q );
            top[d] = std::max( top[d], q );
        }
    }
    double const lagBox = ( top[0] - corner[0] ) * ( top[1] - corner[1] ) * ( top[2] - corner[2] );
    F.massBound = std::max( wSum, std::fabs( rhoBar ) * lagBox );
    F.spacing = std::cbrt( lagBox / double( n ) );
    if ( !( F.spacing > 0. ) ) { why = "points in a plane"; return false; }

    // OWNERSHIP (psFilterCell's: the centroid in the partition's box, decided on exact differences where it is close) and the
    // CERTIFICATE: a tetrahedron whose circumsphere lies in the padded box is one of the whole set's tessellation
    enum : uint8_t { LIVE = 1, CERTAIN = 2, OWNED = 4, DEPOSITS = 8 };
    size_t const nc = T.cells();
    F.cells = nc;
    std::vector<uint8_t> state( nc, 0 ), need( n, 0 );
    Box &own = userOptions.lagrangianRegion;
    double oLo[3], oHi[3], tol[3];
    for (int d = 0; d < 3; ++d)
    {
        oLo[d] = double( own[2*d] ); oHi[d] = double( own[2*d+1] );
        tol[d] = 1e-14 * ( std::fabs( oLo[d] ) + std::fabs( oHi[d] ) + std::fabs( corner[d] ) + std::fabs( top[d] ) );
    }
    double const *const Q = F.lag.data();
    std::vector<uint32_t> doubtful;         // the living ones without a certificate, the hull's among them
    size_t nOwned = 0;
    double lagVolume = 0.;
    int32_t const N = int32_t( n );
    for (size_t c = 0; c < nc; ++c)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] < 0 ) continue;
        if ( C.v[0] >= N || C.v[1] >= N || C.v[2] >= N || C.v[3] >= N ) { state[c] = LIVE; doubtful.push_back( uint32_t( c ) ); continue; }
        double const *const q[4] = { Q + 3*size_t(C.v[0]), Q + 3*size_t(C.v[1]), Q + 3*size_t(C.v[2]), Q + 3*size_t(C.v[3]) };
        bool owned = true, sure = true;
        for (int d = 0; d < 3; ++d)
        {
            double const s = q[0][d] + q[1][d] + q[2][d] + q[3][d], a = s - 4. * oLo[d], b = 4. * oHi[d] - s;
            owned = owned && a >= 0. && b > 0.;
            sure = sure && std::fabs( a ) > tol[d] && std::fabs( b ) > tol[d];
        }
        if ( !sure )
        {
            owned = true;
            for (int d = 0; d < 3 && owned; ++d)
            {
                double sLo = 0., sHi = 0.;
                for (int v = 0; v < 4; ++v) { sLo += q[v][d] - oLo[d]; sHi += q[v][d] - oHi[d]; }
                if ( sLo < 0. || sHi >= 0. ) owned = false;
            }
        }
        double centre[3], r2;
        T.sphereBound( c, centre, r2 );
        bool certain = true;
        for (int d = 0; d < 3; ++d)
        {
            double const a = centre[d] - F.padLo[d], b = F.padHi[d] - centre[d];
            certain = certain && a > 0. && b > 0. && a * a > r2 && b * b > r2;
        }
        state[c] = uint8_t( LIVE | ( certain ? CERTAIN : 0 ) | ( owned ? OWNED : 0 ) );
        if ( !certain ) doubtful.push_back( uint32_t( c ) );
        if ( !owned ) continue;
        if ( !certain && std::isfinite( r2 ) ) { why = "margin"; return false; }
        for (int v = 0; v < 4; ++v) need[size_t(C.v[v])] = 1;
        ++nOwned;
        double e[3][3];
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = q[v+1][d] - q[0][d];
        lagVolume += ( e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) + e[0][1] * ( e[1][2] * e[2][0] - e[1][0] * e[2][2] )
                       + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] ) ) / 6.;
    }
    if ( nOwned == 0 ) { why = "margin"; return false; }
    F.lagVolume = lagVolume;

    // the vertices whose stars must be whole: the owned tetrahedra's, for a flat mesh also those of the tetrahedra around these
    std::vector<uint8_t> ring;
    if ( F.keep )
    {
        ring = need;
        for (size_t c = 0; c < nc; ++c)
        {
            int32_t const *const v = T.at( c ).v;
            if ( v[0] < 0 || v[0] >= N || v[1] >= N || v[2] >= N || v[3] >= N ) continue;
            if ( !( need[size_t(v[0])] | need[size_t(v[1])] | need[size_t(v[2])] | need[size_t(v[3])] ) ) continue;
            for (int k = 0; k < 4; ++k) ring[size_t(v[k])] = 1;
        }
    }
    std::vector<uint8_t> const &whole = F.keep ? ring : need;

    // a sliver whose sphere the arithmetic cannot tell (its four points all but on one circle): between four of the whole set's
    // tetrahedra nothing else fits
    for (uint32_t const c : doubtful)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] >= N || C.v[1] >= N || C.v[2] >= N || C.v[3] >= N || std::isfinite( C.out ) ) continue;
        bool among = true;
        for (int k = 0; k < 4; ++k) among = among && C.n[k] >= 4 && ( state[size_t(C.n[k] >> 2)] & CERTAIN );
        if ( among ) state[c] |= CERTAIN;
    }
    // Every tetrahedron of the whole set that meets the partition's box is here: from one of them each other one is reached through
    // faces that meet the box (it is convex), so none of these may have a doubtful one behind it. And none that holds a wanted
    // vertex may be doubtful
    for (uint32_t const c : doubtful)
    {
        if ( state[c] & CERTAIN ) continue;
        flatDelaunay::Cell const &C = T.at( c );
        bool bad = ( state[c] & OWNED ) != 0;
        for (int v = 0; v < 4; ++v) bad = bad || ( C.v[v] < N && whole[size_t(C.v[v])] );
        for (int k = 0; k < 4 && !bad; ++k)
        {
            if ( C.n[k] < 4 || !( state[size_t(C.n[k] >> 2)] & CERTAIN ) ) continue;
            bool meets = true;
            for (int d = 0; d < 3; ++d)
            {
                double fLo = 1e300, fHi = -1e300;
                for (int j = 0; j < 4; ++j)
                    if ( j != k ) { double const x = Q[3*size_t(C.v[j])+size_t(d)]; fLo = std::min( fLo, x ); fHi = std::max( fHi, x ); }
                meets = meets && fLo <= oHi[d] && fHi >= oLo[d];
            }
            bad = meets;
        }
        if ( bad ) { why = "margin"; return false; }
    }
    double const t1 = PSCpuProfile::now();
    F.ownSec += t1 - t0;

    // THE FILTER, over the tetrahedra around the owned ones' vertices: those that deposit give the degrees; of the owned ones the
    // mesh and the bounds of the pass's sums (PSFxState::tetBound)
    F.degree.assign( n, 0 );
    mesh.tet.resize( 4 * nOwned );
    if ( caustics || flags ) mesh.bits.resize( nOwned );
    if ( !vertexMass ) mesh.mass.resize( nOwned );
    std::vector<float> flux( nOwned );     // per tetrahedron of the mesh: what its mass multiplies in the momentum's bound
    std::vector<double> leftFlux;
    // ... and in the bounds of the density-weighted sums, where a field needs them: its largest velocity, and its sections'
    // area over its volume
    Field const &field = userOptions.aField;
    bool const weighted = field.velocity_dispersion || field.selectedExactExtras();
    struct Reach { float speed, section; };
    std::vector<Reach> reach( weighted ? nOwned : 0 ), leftReach;
    size_t nt = 0;
    for (int d = 0; d < 3; ++d)
    {
        F.touched[d].assign( size_t( 4 * nGrid[d] + 2 ), 0 );
        F.touchedLeft[d].assign( size_t( nGrid[d] ), 0 );
    }
    float const *const V = F.vel.data();
    double const *const X = mesh.x.data();
    double bMom = 0., bVol = 0., bS = 0., bN = 0., bGrad = 0., bTerm = 0.;
    double const half[3] = { 0.49 * double( nGrid[0] ), 0.49 * double( nGrid[1] ), 0.49 * double( nGrid[2] ) };
    double const blur = 2e-15 * ( std::fabs( lo[0] ) + len[0] + std::fabs( lo[1] ) + len[1] + std::fabs( lo[2] ) + len[2] );
    long const wide = nSub > 1 ? 1 : 0;    // (psSubgridBox's extra plane each side)
    uint16_t const NEGATIVE = 2;           // (orientBits' parity bits: 1 upright, 2 folded)
    bool const streamGradient = ( field.velocity_gradient || field.velocity_divergence || field.velocity_shear || field.velocity_vorticity )
                                && !userOptions.psNoStreamAverage;
    for (size_t c = 0; c < nc; ++c)
    {
        if ( !( state[c] & CERTAIN ) ) continue;
        flatDelaunay::Cell const &C = T.at( c );
        size_t const i0 = size_t( C.v[0] ), i1 = size_t( C.v[1] ), i2 = size_t( C.v[2] ), i3 = size_t( C.v[3] );
        if ( !( whole[i0] | whole[i1] | whole[i2] | whole[i3] ) ) continue;
        bool const owned = ( state[c] & OWNED ) != 0;
        double const *const p0 = X + 3*i0, *const p1 = X + 3*i1, *const p2 = X + 3*i2, *const p3 = X + 3*i3;
        double A[3][3], over = -1e300;
        for (int d = 0; d < 3; ++d)
        {
            double const a = p1[d] - p0[d], b = p2[d] - p0[d], e = p3[d] - p0[d];
            // (the widest of the six edges along d)
            over = std::max( over, std::max( std::max( a, b ), std::max( e, 0. ) ) - std::min( std::min( a, b ), std::min( e, 0. ) ) - half[d] );
            A[0][d] = a * dx[d]; A[1][d] = b * dx[d]; A[2][d] = e * dx[d];
        }
        double const det = A[0][0] * ( A[1][1] * A[2][2] - A[1][2] * A[2][1] ) + A[0][1] * ( A[1][2] * A[2][0] - A[1][0] * A[2][2] )
                         + A[0][2] * ( A[1][0] * A[2][1] - A[1][1] * A[2][0] );
        double const e01 = A[0][0]*A[0][0] + A[0][1]*A[0][1] + A[0][2]*A[0][2], e02 = A[1][0]*A[1][0] + A[1][1]*A[1][1] + A[1][2]*A[1][2],
                     e03 = A[2][0]*A[2][0] + A[2][1]*A[2][1] + A[2][2]*A[2][2];
        auto const gap = [&A](int const a, int const b)
        {
            double const x = A[a][0] - A[b][0], y = A[a][1] - A[b][1], z = A[a][2] - A[b][2];
            return x*x + y*y + z*z;
        };
        double const e12 = gap( 0, 1 ), e13 = gap( 0, 2 ), e23 = gap( 1, 2 );
        double const star = std::max( std::max( e01 + e02 + e03, e01 + e12 + e13 ), std::max( e02 + e12 + e23, e03 + e13 + e23 ) ) / 3.;
        double const flat = 1e-6 * star * std::sqrt( star );
        double size = std::fabs( det );
        double ext[3];
        bool toLoop = false;
        if ( !( over < 0. ) || !( size > 1.001 * flat + blur * star ) )
        {   // close to the filter's edge, or two vertices half a box apart: the filter itself
            PSFlatRef cell( F, C.v );
            PSCellGeometry geo;
            size_t nDeg = 0;
            ++F.nExact;
            if ( !psFilterCell( cell, userOptions, box, true, &nDeg, geo, true ) )
            {
                if ( owned ) { F.nDegenerate += nDeg; F.nFlatDropped += geo.flatDropped ? 1 : 0; }
                continue;
            }
            toLoop = geo.flat || !( over < 0. );
            if ( owned && toLoop )
            {   // the planes the loop reaches with it, as psSubgridBox marks them, and one more each side
                ++( geo.flat ? F.nLeftFlat : F.nLeftWrapped );
                size = geo.cellAbsDet;
                for (int d = 0; d < 3; ++d)
                {
                    double eLo = double( geo.eulerPos[0][d] ), eHi = eLo;
                    for (int v = 1; v < 4; ++v) { eLo = std::min( eLo, double( geo.eulerPos[v][d] ) ); eHi = std::max( eHi, double( geo.eulerPos[v][d] ) ); }
                    ext[d] = ( eHi - eLo ) / dx[d];
                    long const a = long( std::floor( ( eLo - lo[d] ) / dx[d] ) ) - 1, b = long( std::floor( ( eHi - lo[d] ) / dx[d] ) ) + 1;
                    for (long g = a; g <= b; ++g) F.touchedLeft[d][size_t( ( g % nGrid[d] + nGrid[d] ) % nGrid[d] )] = 1;
                }
            }
        }
        ++F.degree[i0]; ++F.degree[i1]; ++F.degree[i2]; ++F.degree[i3];
        state[c] |= DEPOSITS;
        if ( !owned ) continue;
        if ( !toLoop )
        {
            bool inRange = true;
            for (int d = 0; d < 3; ++d)
            {
                double const a = std::min( std::min( p0[d], p1[d] ), std::min( p2[d], p3[d] ) ), b = std::max( std::max( p0[d], p1[d] ), std::max( p2[d], p3[d] ) );
                ext[d] = b - a;
                long const zero = nGrid[d] + nGrid[d] / 2;
                long const first = long( std::floor( a ) ) + zero - wide, end = long( std::floor( b ) ) + zero + wide + 1;
                if ( first < 0 || end > 4 * nGrid[d] ) { inRange = false; break; }
                ++F.touched[d][size_t( first )];
                --F.touched[d][size_t( end )];
            }
            if ( !inRange ) { why = "a particle more than a box from its Lagrangian position"; return false; }
        }
        // the bounds of the pass's sums (PSFxState::tetBound)
        float vMax = 0.f;
        for (size_t const i : { i0, i1, i2, i3 })
            for (size_t d = 0; d < 3; ++d) vMax = std::max( vMax, std::fabs( V[3*i+d] ) );
        double const volume = size / 6., vm = double( vMax );
        double const ex = ext[0] * dx[0], ey = ext[1] * dx[1], ez = ext[2] * dx[2];
        double const section = double( long( ext[0] ) + 2 ) * ey * ez + double( long( ext[1] ) + 2 ) * ez * ex + double( long( ext[2] ) + 2 ) * ex * ey;
        if ( streamGradient )
        {   // volume x dv_i/dx_j: a velocity's change times an area of the tetrahedron, seen along j
            double dv = 0.;
            for (size_t d = 0; d < 3; ++d)
            {
                float const *const u = V + d;
                dv = std::max( dv, double( std::max( std::max( u[3*i0], u[3*i1] ), std::max( u[3*i2], u[3*i3] ) ) )
                                   - double( std::min( std::min( u[3*i0], u[3*i1] ), std::min( u[3*i2], u[3*i3] ) ) ) );
            }
            bGrad += dv * std::max( ex * ey, std::max( ey * ez, ez * ex ) );
            bTerm = std::max( bTerm, vm * section );
        }
        bMom += volume * vm;
        bVol += volume;
        bS += vm * section;
        bN += section;
        double const f = vm * section / ( volume * rhoBar );
        Reach const far{ vMax, float( section / ( volume * rhoBar ) ) };
        if ( toLoop )
        {
            F.left.insert( F.left.end(), { uint32_t( i0 ), uint32_t( i1 ), uint32_t( i2 ), uint32_t( i3 ) } );
            leftFlux.push_back( f );
            if ( weighted ) leftReach.push_back( far );
            continue;
        }
        uint32_t *const t = &mesh.tet[4*nt];
        t[0] = uint32_t( i0 ); t[1] = uint32_t( i1 ); t[2] = uint32_t( i2 ); t[3] = uint32_t( i3 );
        flux[nt] = float( f );
        if ( weighted ) reach[nt] = far;
        if ( !vertexMass || caustics )
        {
            double Lag[3][3];
            for (size_t d = 0; d < 3; ++d)
            {
                Lag[0][d] = Q[3*i1+d] - Q[3*i0+d];
                Lag[1][d] = Q[3*i2+d] - Q[3*i0+d];
                Lag[2][d] = Q[3*i3+d] - Q[3*i0+d];
            }
            if ( !vertexMass ) mesh.mass[nt] = rhoBar * std::fabs( determinant( Lag ) ) / 6.;
            if ( caustics ) mesh.bits[nt] = uint16_t( PSCausticClass::quickClassifyTet( A, Lag ) );
        }
        if ( caustics || flags ) mesh.bits[nt] |= uint16_t( det > 0. ? 1 : NEGATIVE );
        ++nt;
    }
    mesh.tet.resize( 4 * nt );
    if ( caustics || flags ) mesh.bits.resize( nt );

    double const t2 = PSCpuProfile::now();
    F.filterSec += t2 - t1;

    // the masses: each vertex's weight in equal shares over the tetrahedra around it (psVertexShareMass)
    std::vector<double> share;
    if ( vertexMass )
    {
        share.assign( n, 0. );
        for (size_t i = 0; i < n; ++i) if ( F.degree[i] > 0 ) share[i] = double( F.weight[i] ) / double( F.degree[i] );
        mesh.mass.resize( nt );
        for (size_t t = 0; t < nt; ++t)
        {
            uint32_t const *const v = &mesh.tet[4*t];
            mesh.mass[t] = share[v[0]] + share[v[1]] + share[v[2]] + share[v[3]];
        }
    }
    else mesh.mass.resize( nt );
    double bP = 0., bMass = 0., bMean = 0., bSecond = 0., bR = 0.;
    auto const addWeighted = [&](double const m, Reach const &r)
    {
        bMass += m;
        bMean += m * double( r.speed );
        bSecond += m * double( r.speed ) * double( r.speed );
        bR += m * double( r.section );
    };
    for (size_t t = 0; t < nt; ++t) bP += mesh.mass[t] * double( flux[t] );
    for (size_t t = 0; weighted && t < nt; ++t) addWeighted( mesh.mass[t], reach[t] );
    for (size_t k = 0; k < leftFlux.size(); ++k)
    {
        uint32_t const *const v = &F.left[4*k];
        double m = 0.;
        if ( vertexMass ) m = share[v[0]] + share[v[1]] + share[v[2]] + share[v[3]];
        else
        {
            double Lag[3][3];
            for (size_t a = 0; a < 3; ++a) for (size_t d = 0; d < 3; ++d) Lag[a][d] = Q[3*size_t(v[a+1])+d] - Q[3*size_t(v[0])+d];
            m = rhoBar * std::fabs( determinant( Lag ) ) / 6.;
        }
        bP += m * leftFlux[k];
        if ( weighted ) addWeighted( m, leftReach[k] );
    }
    if ( F.keep )
        psFlatKeepStars( F, T, need, userOptions, [&](size_t const c) { return ( state[c] & CERTAIN ) != 0; },
                         [&](size_t const c) { return ( state[c] & DEPOSITS ) != 0; } );
    F.bounds = PSFixedBounds();
    F.bounds.B[PS_FX_MOM] = bMom;
    F.bounds.B[PS_FX_GRAD] = bGrad;
    F.bounds.openTerm = bTerm;
    F.bounds.B[PS_FX_MOMW] = bVol;
    F.bounds.B[PS_FX_SV] = bVol / cellVolume;
    F.bounds.faceS = bS;
    F.bounds.faceN = bN;
    F.bounds.faceP = bP;
    F.bounds.faceR = bR;
    F.bounds.B[PS_FX_DV] = bMean;
    F.bounds.B[PS_FX_DW] = bMass;
    F.bounds.B[PS_FX_M2] = bSecond;
    // (velocities or masses next to nothing: the sums' bounds have no fixed-point unit, and the loop adds them up in Real)
    bool const moves = userOptions.aField.selectedVelocity();
    for (double const b : { F.massBound, moves ? bMom : 0., moves ? bS : 0., moves ? bP : 0., F.bounds.gradBound(), bR, bMean,
                            field.velocity_dispersion ? bSecond : 0. })
    {
        float unit = 0.f;
        if ( !psMomentFixedScale( b, unit ) ) { why = "sums too small for fixed point"; return false; }
    }

    // the rest of the mesh: the Lagrangian positions in mean spacings, the velocities
    mesh.q.resize( 3 * n );
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) mesh.q[3*i+d] = float( ( Q[3*i+d] - corner[d] ) / F.spacing );
    mesh.v = F.vel;
    if ( !userOptions.psPointValues ) mesh.offGrid();   // (the point values' own: point_raster.h, OFF)
    F.cellSec += PSCpuProfile::now() - t0;
    return true;
}
#endif
