// Part of ps_interpolation.cc (included in order inside its #ifdef PHASE_SPACE, never compiled alone). The partition without
// CGAL's structures (ps_flat_partition.h): from points to the mesh the shared-face deposit takes.

#if NO_DIM==3
#include "../flat_vectors.h"

// what makes the run none that they are made for, whatever it deposits ("": nothing)
static std::string psNoFlatRun(User_options &u)
{
    if ( !u.periodic ) return "the box is not periodic";
    if ( u.psServe ) return "'--serve' keeps the tessellation for the requests to come";
    if ( !u.aField.selected() ) return "the fields without '_a' are samples of the deposit, not averages over the cells";
    if ( !u.psExactDeposit ) return "the averages are sampled" + ( u.averageModeSource.empty() ? "" : ": " + u.averageModeSource );
    if ( u.psWindowOn ) return "'--grid-window' takes a part of the grid";
    if ( u.Voronoi ) return "'--voronoi' takes the volumes of Voronoi cells";
    if ( u.psLagAlphaRadius > 0. ) return "the tetrahedra of an open cloud are dropped by their circumradius";
    if ( u.psMap ) return "'--ps-map' has a deposit of its own";
    if ( u.psTetTouchOut() ) return "the '.tetTouch' of '--ps-diagnostics' counts tetrahedra cell by cell";
    if ( u.aField.triangulation ) return "the triangulation itself is asked for";
    // (the tests' and the debugger's ways into the loop over CGAL's cells)
    if ( Env::tristate( "LAMINA_FLAT_PARTITION" ) == 0 ) return "LAMINA_FLAT_PARTITION=0";
    if ( Env::tristate( "LAMINA_MESH_DEPOSIT" ) == 0 ) return "LAMINA_MESH_DEPOSIT=0";
    if ( PSMassAudit::on() ) return "LAMINA_MASS_AUDIT adds up the mass tetrahedron by tetrahedron";
    if ( fixedShareTestNanEvery() ) return "LAMINA_TEST_NAN_SHARE is set";
    if ( !PSCpuProfile::projVolumes() ) return "LAMINA_TEST_EXACT_R3D is set";
    if ( Env::tristate( "LAMINA_DEPOSIT_SLABS" ) == 1 ) return "LAMINA_DEPOSIT_SLABS=1";
    if ( Env::flag( "LAMINA_TEST_FX_BOUNDS" ) ) return "LAMINA_TEST_FX_BOUNDS is set";
    if ( Env::flag( "LAMINA_TEST_DEGREES" ) ) return "LAMINA_TEST_DEGREES is set";
    return "";
}

// a setting of such a run that needs CGAL's structures, by its name in the report's 'slower=' (jobs.cc slower_text) and in words
struct PSFlatNo { char const *name, *why; };
static std::vector<PSFlatNo> psFlatAgainst(User_options &u)
{
    Field &f = u.aField;
    std::vector<PSFlatNo> out;
    auto const add = [&](bool const on, char const *const name, char const *const why) { if ( on ) out.push_back( { name, why } ); };
    add( !std::is_same<Real, float>::value, "double", "the double-precision build has no sweep" );
    // (a cache folder with '--flat-mesh' takes the partitions' flat meshes; without it, CGAL's tessellations)
    add( !u.tessellationCacheDir.empty() && !u.psServeFlat, "tessellation-cache", "'--tessellation-cache' keeps CGAL's tessellations" );
    add( u.uField.selected(), "cell-centre-values", "a field without '_a' beside the averages is sampled by the partitions" );
    add( u.psHaloRelease > Real(0.), "halo-release", "'--ps-halo-release' takes tetrahedra apart" );
    add( u.psCausticCusps, "cusps", "'--ps-caustic-cusps' needs each tetrahedron's neighbours" );
    add( psCellStreams::on(), "per-stream", "'--ps-cell-streams' lists the streams of each cell" );
    add( f.velocity_std, "velocity-std", "'velocityStd_a' is sampled" );
    add( f.scalar || f.scalar_gradient, "scalar", "it has no scalar field" );
    add( ( f.velocity_gradient || f.velocity_divergence || f.velocity_shear || f.velocity_vorticity || f.density_gradient
           || f.selectedDensityWeightedDerivatives() ) && !u.faceGradient, "per-tet-gradient",
         "the gradient is added up tetrahedron by tetrahedron (the option '--per-tet-gradient', or LAMINA_FACE_GRADIENT=0)" );
    return out;
}

std::string psFlatRefuses(User_options &u)
{
    std::string const why = psNoFlatRun( u );
    if ( not why.empty() ) return why;
    std::vector<PSFlatNo> const against = psFlatAgainst( u );
    return against.empty() ? "" : against[0].why;
}
bool psFlatWanted(User_options &u) { return psFlatRefuses( u ).empty(); }

std::string psSlowerBecause(User_options &u)
{
    std::string out;
    if ( psNoFlatRun( u ).empty() )
        for (PSFlatNo const &no : psFlatAgainst( u )) out += ( out.empty() ? "" : "," ) + std::string( no.name );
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
// The volume at the start of a tetrahedron with the corners q, in CGAL's order of operations: the last digits of kept files and of points
// hang on it
static double psFlatVolume(double const *const (&q)[4])
{
    double a[3][3];
    for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) a[v][d] = q[v+1][d] - q[0][d];
    double const m01 = a[0][0] * a[1][1] - a[1][0] * a[0][1];
    double const m02 = a[0][0] * a[2][1] - a[2][0] * a[0][1];
    double const m12 = a[1][0] * a[2][1] - a[2][0] * a[1][1];
    return ( m01 * a[2][2] - m02 * a[1][2] + m12 * a[0][2] ) / 6;
}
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
        double const lag = psFlatVolume( q );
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

// The points that lie on another ('left'): each such place is one vertex, with their mass together and what else they have
// weighted by it, the first of their IDs. Summed in an order that every partition finds
void psFlatMerge(PSFlatPartition &F, std::vector<uint32_t> const &left, User_options const &userOptions)
{
    Box const &own = userOptions.lagrangianRegion;
    double const *const q = F.lag.data();
    auto const before = [&](uint32_t const a, uint32_t const b)
    {
        for (size_t d = 0; d < 3; ++d) if ( q[3*size_t(a)+d] != q[3*size_t(b)+d] ) return q[3*size_t(a)+d] < q[3*size_t(b)+d];
        return false;
    };
    std::vector<uint32_t> places( left ), members;
    std::sort( places.begin(), places.end(), before );
    places.erase( std::unique( places.begin(), places.end(), [&](uint32_t const a, uint32_t const b) { return !before( a, b ) && !before( b, a ); } ), places.end() );
    for (size_t i = 0; i < F.n; ++i) if ( std::binary_search( places.begin(), places.end(), uint32_t( i ), before ) ) members.push_back( uint32_t( i ) );
    std::vector<uint8_t> isLeft( F.n, 0 );
    for (uint32_t const i : left) isLeft[i] = 1;
    size_t const S = F.scalar.size() / F.n;
    std::sort( members.begin(), members.end(), [&](uint32_t const a, uint32_t const b)
    {
        if ( before( a, b ) ) return true;
        if ( before( b, a ) ) return false;
        if ( F.weight[a] != F.weight[b] ) return F.weight[a] < F.weight[b];
        for (size_t d = 0; d < 3; ++d) if ( F.pos[3*size_t(a)+d] != F.pos[3*size_t(b)+d] ) return F.pos[3*size_t(a)+d] < F.pos[3*size_t(b)+d];
        for (size_t d = 0; d < 3; ++d) if ( F.vel[3*size_t(a)+d] != F.vel[3*size_t(b)+d] ) return F.vel[3*size_t(a)+d] < F.vel[3*size_t(b)+d];
        return a < b;
    } );
    std::vector<double> mean( 6 + S );
    for (size_t i = 0, j; i < members.size(); i = j)
    {
        double mass = 0.;
        uint32_t keep = members[i];
        uint64_t id = ~uint64_t( 0 );
        std::fill( mean.begin(), mean.end(), 0. );
        for (j = i; j < members.size() && !before( members[i], members[j] ); ++j)
        {
            size_t const p = members[j];
            double const w = double( F.weight[p] );
            mass += w;
            for (size_t d = 0; d < 3; ++d)
            {   // (their places as moved from the one start, by less than half a box)
                double const L = double( userOptions.region.coords[2*d+1] ) - double( userOptions.region.coords[2*d] ), s = F.pos[3*p+d] - q[3*p+d];
                mean[d] += w * ( s - L * std::nearbyint( s / L ) );
                mean[3+d] += w * double( F.vel[3*p+d] );
            }
            for (size_t k = 0; k < S; ++k) mean[6+k] += w * double( F.scalar[S*p+k] );
            if ( F.keep or F.named ) id = std::min( id, F.id[p] );
            if ( !isLeft[p] ) keep = uint32_t( p );
        }
        size_t const p = keep;
        F.weight[p] = float( mass );
        for (size_t d = 0; d < 3; ++d) { F.pos[3*p+d] = q[3*p+d] + mean[d] / mass; F.vel[3*p+d] = float( mean[3+d] / mass ); }
        for (size_t k = 0; k < S; ++k) F.scalar[S*p+k] = float( mean[6+k] / mass );
        if ( F.keep or F.named ) F.id[p] = id;
        bool here = true;
        for (size_t d = 0; d < 3; ++d) here = here && q[3*p+d] >= double( own.coords[2*d] ) && q[3*p+d] < double( own.coords[2*d+1] );
        if ( here ) F.nMerged += j - i - 1;
    }
    for (uint32_t const i : left) F.weight[i] = 0.f;     // (no corner of a tetrahedron, and no mass twice)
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
    if ( n < 5 ) { why = F.sweep ? "margin" : "too few points"; return false; }
    if ( n > psFlatMostPoints() ) { why = "more than " + std::to_string( psFlatMostPoints() / 1000000 ) + " million points in one partition"; return false; }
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
    {   // the points in the order the tessellation takes them in, in which neighbours in space are neighbours in memory
        std::vector<uint32_t> order;
        T.arrange( F.lag.data(), n, order );
        auto const arrange = [&](auto &a)
        {
            typename std::decay<decltype( a )>::type b( a.size() );
            size_t const w = a.size() / n;
            for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < w; ++k) b[w*i+k] = a[w*size_t(order[i])+k];
            a.swap( b );
        };
        arrange( F.lag ); arrange( F.pos ); arrange( F.vel ); arrange( F.weight ); arrange( F.id ); arrange( F.scalar );
    }
    T.build( F.lag.data(), n, nullptr, true );
    F.signs += T.signs;
    F.delaunaySec += PSCpuProfile::now() - t0;
    t0 = PSCpuProfile::now();
    if ( !T.left.empty() )
    {
        if ( !F.sweep ) { why = "equal Lagrangian positions"; return false; }
        psFlatMerge( F, T.left, userOptions );
    }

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
    Box &own = userOptions.lagrangianRegion;
    double oLo[3], oHi[3];
    for (int d = 0; d < 3; ++d) { oLo[d] = double( own[2*d] ); oHi[d] = double( own[2*d+1] ); }
    enum : uint8_t { OUTER = 64 };          // (a point of the outer tetrahedron)
    std::vector<uint8_t> beyond( n + 4, 0 );             // a bit for each side of the partition's box that the point lies beyond
    std::fill( beyond.end() - 4, beyond.end(), uint8_t( OUTER ) );
    struct alignas(16) Near { float cell[3], speed; };   // the grid's cell the point lies in, and its velocity's largest component
    std::vector<Near> near( n );
    for (size_t i = 0; i < n; ++i)
    {
        wSum += double( F.weight[i] );
        unsigned out = 0;
        float speed = 0.f;
        for (int d = 0; d < 3; ++d)
        {
            double const q = F.lag[3*i+d];
            double p = F.pos[3*i+d];
            double const images = ( q - p ) / len[d];
            if ( std::fabs( images ) > 0.5 ) p += len[d] * std::nearbyint( images );
            double const x = mesh.x[3*i+d] = ( p - lo[d] ) / dx[d];
            corner[d] = std::min( corner[d], q );
            top[d] = std::max( top[d], q );
            out |= unsigned( q < oLo[d] ) << d | unsigned( q >= oHi[d] ) << ( 3 + d );
            int const down = int( x );
            near[i].cell[d] = float( down - int( x < double( down ) ) );
            speed = std::max( speed, std::fabs( F.vel[3*i+d] ) );
        }
        near[i].speed = speed;
        beyond[i] = uint8_t( out );
    }
    double const lagBox = ( top[0] - corner[0] ) * ( top[1] - corner[1] ) * ( top[2] - corner[2] );
    F.massBound = std::max( wSum, std::fabs( rhoBar ) * lagBox );
    F.spacing = std::cbrt( lagBox / double( n ) );
    if ( !( F.spacing > 0. ) ) { why = F.sweep ? "margin" : "points in a plane"; return false; }

    // OWNERSHIP (psFilterCell's: the centroid in the partition's box, told by the vertices where they all lie in it or beyond one of
    // its sides, else by its exact differences) and the CERTIFICATE: a tetrahedron whose circumsphere lies in the padded box is one
    // of the whole set's tessellation. The owned ones go into the mesh as they come
    enum : uint8_t { LIVE = 1, CERTAIN = 2, OWNED = 4, DEPOSITS = 8, ASKED = 16 };
    size_t const nc = T.cells();
    F.cells = nc;
    std::vector<uint8_t> state( nc, 0 ), need( n, 0 );
    double const *const Q = F.lag.data();
    std::vector<uint32_t> doubtful;         // the living ones without a certificate, the hull's among them
    std::vector<uint32_t> others;           // the living ones that are not owned
    std::vector<uint32_t> cellOf;           // of each tetrahedron of the mesh, where it is kept
    int32_t const N = int32_t( n );
    flatDelaunay::Tessellation::Walls const padded = T.walls( F.padLo, F.padHi );
    mesh.tet.clear();
    mesh.tet.reserve( 4 * size_t( 7. * double( n ) * std::min( 1., 1.05 * ( oHi[0] - oLo[0] ) * ( oHi[1] - oLo[1] ) * ( oHi[2] - oLo[2] ) / lagBox ) ) );
    uint32_t some[4096];                    // (they go into the mesh a thousand at a time)
    size_t nSome = 0;
    for (size_t c = 1; c < nc; ++c)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] < 0 ) continue;
        size_t const v0 = size_t( C.v[0] ), v1 = size_t( C.v[1] ), v2 = size_t( C.v[2] ), v3 = size_t( C.v[3] );
        unsigned const b0 = beyond[v0], b1 = beyond[v1], b2 = beyond[v2], b3 = beyond[v3], any = b0 | b1 | b2 | b3;
        if ( any & OUTER ) { state[c] = LIVE; doubtful.push_back( uint32_t( c ) ); continue; }
        bool owned = any == 0;
        if ( any != 0 && ( b0 & b1 & b2 & b3 ) == 0 )
        {
            owned = true;
            for (size_t d = 0; d < 3 && owned; ++d)
            {
                double sLo = 0., sHi = 0.;
                for (size_t const v : { v0, v1, v2, v3 }) { sLo += Q[3*v+d] - oLo[d]; sHi += Q[3*v+d] - oHi[d]; }
                if ( sLo < 0. || sHi >= 0. ) owned = false;
            }
        }
        bool const certain = flatDelaunay::Tessellation::within( C, padded ) || ( owned && F.clear && F.clear( T, c ) );
        state[c] = uint8_t( LIVE | ( certain ? CERTAIN : 0 ) | ( owned ? OWNED : 0 ) );
        if ( !certain ) doubtful.push_back( uint32_t( c ) );
        if ( !owned ) { others.push_back( uint32_t( c ) ); continue; }
        if ( !certain && std::isfinite( C.out ) ) { why = "margin"; return false; }
        need[v0] = need[v1] = need[v2] = need[v3] = 1;
        std::memcpy( some + nSome, C.v, 16 );
        if ( ( nSome += 4 ) == 4096 ) { mesh.tet.insert( mesh.tet.end(), some, some + nSome ); nSome = 0; }
        if ( F.keep ) cellOf.push_back( uint32_t( c ) );
    }
    mesh.tet.insert( mesh.tet.end(), some, some + nSome );
    size_t const nOwned = mesh.tet.size() / 4;
    if ( nOwned == 0 && !F.clear ) { why = "margin"; return false; }      // (one in a wide hole may have none)
    double lagVolume = 0.;
    for (uint32_t const *t = mesh.tet.data(), *const end = t + mesh.tet.size(); t != end; t += 4)
    {
        double const *const q[4] = { Q + 3*size_t(t[0]), Q + 3*size_t(t[1]), Q + 3*size_t(t[2]), Q + 3*size_t(t[3]) };
        double e[3][3];
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) e[v][d] = q[v+1][d] - q[0][d];
        lagVolume += ( e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) + e[0][1] * ( e[1][2] * e[2][0] - e[1][0] * e[2][2] )
                       + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] ) ) / 6.;
    }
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

    // whether nothing else lies in a tetrahedron's sphere (of one that reaches out of the padded box it is asked once it matters)
    auto const sure = [&](size_t const c)
    {
        if ( ( state[c] & ( CERTAIN | ASKED ) ) || !F.clear ) return ( state[c] & CERTAIN ) != 0;
        int32_t const *const v = T.at( c ).v;
        state[c] = uint8_t( state[c] | ( v[0] < N && v[1] < N && v[2] < N && v[3] < N && F.clear( T, c ) ? CERTAIN : ASKED ) );
        return ( state[c] & CERTAIN ) != 0;
    };
    // a sliver whose sphere the arithmetic cannot tell (its four points all but on one circle): between four of the whole set's
    // tetrahedra nothing else fits
    for (uint32_t const c : doubtful)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] >= N || C.v[1] >= N || C.v[2] >= N || C.v[3] >= N || std::isfinite( C.out ) ) continue;
        if ( sure( c ) ) continue;
        bool among = true;
        for (int k = 0; k < 4; ++k) among = among && C.n[k] >= 4 && sure( size_t(C.n[k] >> 2) );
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
            if ( C.n[k] < 4 ) continue;
            bool meets = true;
            for (int j = 0; j < 4; ++j) if ( j != k && C.v[j] >= N ) meets = false;     // (a face of the hull's outside: no certain one behind it)
            if ( !meets ) continue;
            for (int d = 0; d < 3; ++d)
            {
                double fLo = 1e300, fHi = -1e300;
                for (int j = 0; j < 4; ++j)
                    if ( j != k ) { double const x = Q[3*size_t(C.v[j])+size_t(d)]; fLo = std::min( fLo, x ); fHi = std::max( fHi, x ); }
                meets = meets && fLo <= oHi[d] && fHi >= oLo[d];
            }
            bad = meets && sure( size_t(C.n[k] >> 2) );
        }
        if ( bad && !sure( c ) ) { why = "margin"; return false; }
    }
    double const t1 = PSCpuProfile::now();
    F.ownSec += t1 - t0;

    // THE FILTER, over the tetrahedra around the owned ones' vertices: those that deposit give the degrees; of the owned ones the
    // mesh and the bounds of the pass's sums (PSFxState::tetBound)
    F.degree.assign( n, 0 );
    if ( caustics || flags ) mesh.bits.resize( nOwned );
    if ( !vertexMass ) mesh.mass.resize( nOwned );
    std::vector<float> flux( nOwned + 4 );   // per tetrahedron of the mesh: what its mass multiplies in the momentum's bound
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
    double const half[3] = { 0.49 * double( nGrid[0] ), 0.49 * double( nGrid[1] ), 0.49 * double( nGrid[2] ) };
    double const blur = 2e-15 * ( std::fabs( lo[0] ) + len[0] + std::fabs( lo[1] ) + len[1] + std::fabs( lo[2] ) + len[2] );
    int const wide = nSub > 1 ? 1 : 0;     // (psSubgridBox's extra plane each side)
    uint16_t const NEGATIVE = 2;           // (orientBits' parity bits: 1 upright, 2 folded)
    bool const streamGradient = ( field.velocity_gradient || field.velocity_divergence || field.velocity_shear || field.velocity_vorticity )
                                && !userOptions.psNoStreamAverage;
    enum : int { DROPPED = 0, KEPT = 1, TO_LOOP = 2 };
    // One tetrahedron in double precision, and by the filter itself where that is close to its edge, or two vertices are half a box
    // apart. For one that the loop takes: its extent in cells and six times its volume
    auto const closely = [&](uint32_t const *const t, bool const owned, bool &upright, float (&ext)[3], float &size) -> int
    {
        double const *const p0 = X + 3*size_t(t[0]), *const p1 = X + 3*size_t(t[1]), *const p2 = X + 3*size_t(t[2]), *const p3 = X + 3*size_t(t[3]);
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
        upright = det > 0.;
        size = float( std::fabs( det ) );
        if ( over < 0. && std::fabs( det ) > 1.001 * flat + blur * star ) return KEPT;
        // (half a box long or longer: its corners lie where their displacements put them, not at the nearest image of the first)
        if ( F.sweep && over >= 0. )
        {
            if ( std::fabs( det ) > flat ) return KEPT;
            if ( owned ) ++F.nFlatDropped;
            return DROPPED;
        }
        int32_t const c[4] = { int32_t( t[0] ), int32_t( t[1] ), int32_t( t[2] ), int32_t( t[3] ) };
        PSFlatRef cell( F, c );
        PSCellGeometry geo;
        size_t nDeg = 0;
        ++F.nExact;
        if ( !psFilterCell( cell, userOptions, box, true, &nDeg, geo, true ) )
        {
            if ( owned ) { F.nDegenerate += nDeg; F.nFlatDropped += geo.flatDropped ? 1 : 0; }
            return DROPPED;
        }
        if ( !geo.flat && over < 0. ) return KEPT;
        if ( owned )
        {   // the planes the loop reaches with it, as psSubgridBox marks them, and one more each side
            ++( geo.flat ? F.nLeftFlat : F.nLeftWrapped );
            size = float( geo.cellAbsDet );
            for (int d = 0; d < 3; ++d)
            {
                double eLo = double( geo.eulerPos[0][d] ), eHi = eLo;
                for (int v = 1; v < 4; ++v) { eLo = std::min( eLo, double( geo.eulerPos[v][d] ) ); eHi = std::max( eHi, double( geo.eulerPos[v][d] ) ); }
                ext[d] = float( ( eHi - eLo ) / dx[d] );
                long const a = long( std::floor( ( eLo - lo[d] ) / dx[d] ) ) - 1, b = long( std::floor( ( eHi - lo[d] ) / dx[d] ) ) + 1;
                for (long g = a; g <= b; ++g) F.touchedLeft[d][size_t( ( g % nGrid[d] + nGrid[d] ) % nGrid[d] )] = 1;
            }
        }
        return TO_LOOP;
    };
    /* Four of them at a time, in single precision from the differences of their positions. A tetrahedron passes at once when it is a
       hundred times as thick as the filter wants it, by a scale that is never the smaller one (S >= the filter's: twice the mean of
       its six edges' squares): rounding is some 10^-6 of that scale's cube, so its volume is good to a percent, and enough for the
       bounds. The few others go through closely(). */
    using flatDelaunay::F4; using flatDelaunay::I4; using flatDelaunay::four; using flatDelaunay::larger; using flatDelaunay::smaller;
    typedef double D4 __attribute__(( vector_size( 32 ) ));
    D4 bMom = {}, bVol = {}, bS = {}, bN = {}, bGrad = {};     // the bounds
    float bTerm = 0.f;
    F4 const dx4[3] = { four( float( dx[0] ) ), four( float( dx[1] ) ), four( float( dx[2] ) ) };
    F4 const half4[3] = { four( float( half[0] * ( 1. - 1e-6 ) ) ), four( float( half[1] * ( 1. - 1e-6 ) ) ), four( float( half[2] * ( 1. - 1e-6 ) ) ) };
    F4 const blur4 = four( float( 1.21 * blur * blur ) ), rho4 = four( float( rhoBar ) );
    int32_t zero[4] = { 0, 0, 0, 0 }, planes[4] = { 0, 0, 0, INT32_MAX };
    for (int d = 0; d < 3; ++d) { zero[d] = int32_t( nGrid[d] + nGrid[d] / 2 ); planes[d] = int32_t( 4 * nGrid[d] ); }
    I4 const from4 = { zero[0] - wide, zero[1] - wide, zero[2] - wide, 0 }, end4 = { zero[0] + wide + 1, zero[1] + wide + 1, zero[2] + wide + 1, 0 };
    I4 const planes4 = { planes[0], planes[1], planes[2], planes[3] };
    int32_t *const degree = F.degree.data(), *const touch[3] = { F.touched[0].data(), F.touched[1].data(), F.touched[2].data() };
    bool inRange = true;
    // the first m of the four tetrahedra t; the mesh's own ones (OWN) are number k on in it, and move up to number nt on
    auto const fourOf = [&](uint32_t const *const t, size_t const m, auto const OWN, size_t const k, uint32_t const *const cells)
    {
        alignas( 16 ) float e[9][4];
        F4 low[4], high[4];
        for (size_t s = 0; s < 4; ++s)
        {
            uint32_t const *const v = t + 4 * std::min( s, m - 1 );
            double const *const p0 = X + 3*size_t(v[0]), *const p1 = X + 3*size_t(v[1]), *const p2 = X + 3*size_t(v[2]), *const p3 = X + 3*size_t(v[3]);
            for (int d = 0; d < 3; ++d) { e[d][s] = float( p1[d] - p0[d] ); e[3+d][s] = float( p2[d] - p0[d] ); e[6+d][s] = float( p3[d] - p0[d] ); }
            F4 const n0 = flatDelaunay::load( near[v[0]].cell ), n1 = flatDelaunay::load( near[v[1]].cell ), n2 = flatDelaunay::load( near[v[2]].cell ),
                     n3 = flatDelaunay::load( near[v[3]].cell );
            low[s] = smaller( smaller( n0, n1 ), smaller( n2, n3 ) );
            high[s] = larger( larger( n0, n1 ), larger( n2, n3 ) );
        }
        F4 const none = four( 0.f );
        F4 ext[3], A[9];
        I4 good = { -1, -1, -1, -1 };
        for (int d = 0; d < 3; ++d)
        {
            F4 const a = flatDelaunay::load( e[d] ), b = flatDelaunay::load( e[3+d] ), c = flatDelaunay::load( e[6+d] );
            ext[d] = larger( larger( a, b ), larger( c, none ) ) - smaller( smaller( a, b ), smaller( c, none ) );
            good &= I4( ext[d] < half4[d] );
            A[d] = a * dx4[d]; A[3+d] = b * dx4[d]; A[6+d] = c * dx4[d];
        }
        F4 const det = A[0] * ( A[4] * A[8] - A[5] * A[7] ) + A[1] * ( A[5] * A[6] - A[3] * A[8] ) + A[2] * ( A[3] * A[7] - A[4] * A[6] );
        // (the squares of all six edges: four times those from one vertex, less the square of these edges' sum)
        F4 squares = none, sums = none;
        for (int d = 0; d < 3; ++d)
        {
            F4 const sum = A[d] + A[3+d] + A[6+d];
            squares += A[d] * A[d] + A[3+d] * A[3+d] + A[6+d] * A[6+d];
            sums += sum * sum;
        }
        F4 const S = ( four( 4.f ) * squares - sums ) * four( 0.33334f ), size2 = det * det;
        good &= I4( size2 > four( 2.f ) * S * S * ( four( 1e-8f ) * S + blur4 ) );
        F4 size = larger( det, -det );
        // ('all': each of them passed at once)
        auto const take = [&](auto const all, int const (&kind)[4], bool const (&upright)[4])
        {
            for (size_t s = 0; s < ( all ? 4 : m ); ++s)
            {
                if ( !all && kind[s] == DROPPED ) continue;
                uint32_t const *const v = t + 4 * s;
                ++degree[v[0]]; ++degree[v[1]]; ++degree[v[2]]; ++degree[v[3]];
                if ( F.keep ) state[cells[s]] |= DEPOSITS;
            }
            if constexpr ( !OWN ) return;
            F4 const kept = { float( kind[0] != DROPPED ), float( kind[1] != DROPPED ), float( kind[2] != DROPPED ), float( kind[3] != DROPPED ) };
            for (size_t s = 0; s < 4; ++s)
            {   // the planes it starts at and ends before
                if ( F.sweep || ( !all && kind[s] != KEPT ) ) continue;     // (a sweep has its own)
                I4 const a = __builtin_convertvector( low[s], I4 ) * I4{ 1, 1, 1, 0 } + from4, b = __builtin_convertvector( high[s], I4 ) * I4{ 1, 1, 1, 0 } + end4;
                I4 const bad = I4( a < I4{ 0, 0, 0, 0 } ) | I4( b > planes4 );
                if ( __builtin_expect( ( bad[0] | bad[1] | bad[2] ) != 0, 0 ) ) { inRange = false; return; }
                for (int d = 0; d < 3; ++d) { ++touch[d][a[d]]; --touch[d][b[d]]; }
            }
            // the bounds of the pass's sums (PSFxState::tetBound)
            F4 const speed = F4{ high[0][3], high[1][3], high[2][3], high[3][3] } * kept, volume = size * kept * four( 1.f / 6.f );
            F4 const ex = ext[0] * dx4[0], ey = ext[1] * dx4[1], ez = ext[2] * dx4[2], two = four( 2.f );
            auto const cuts = [&](F4 const x) { return __builtin_convertvector( __builtin_convertvector( x, I4 ), F4 ) + two; };
            F4 const section = ( cuts( ext[0] ) * ey * ez + cuts( ext[1] ) * ez * ex + cuts( ext[2] ) * ex * ey ) * kept, load = speed * section;
            if ( streamGradient )
            {   // volume x dv_i/dx_j: a velocity's change times an area of the tetrahedron, seen along j
                F4 dv = none;
                for (size_t s = 0; s < m; ++s)
                    for (size_t d = 0; d < 3; ++d)
                    {
                        float const a = V[3*size_t(t[4*s])+d], b = V[3*size_t(t[4*s+1])+d], c = V[3*size_t(t[4*s+2])+d], g = V[3*size_t(t[4*s+3])+d];
                        dv[int( s )] = std::max( dv[int( s )], std::max( std::max( a, b ), std::max( c, g ) ) - std::min( std::min( a, b ), std::min( c, g ) ) );
                    }
                bGrad += __builtin_convertvector( dv * kept * larger( ex * ey, larger( ey * ez, ez * ex ) ), D4 );
                for (int s = 0; s < 4; ++s) bTerm = std::max( bTerm, load[s] );
            }
            bMom += __builtin_convertvector( volume * speed, D4 );
            bVol += __builtin_convertvector( volume, D4 );
            bS += __builtin_convertvector( load, D4 );
            bN += __builtin_convertvector( section, D4 );
            F4 const over = four( 1.f ) / ( volume * rho4 ), f = load * over, g = section * over;
            for (size_t s = 0; s < ( all ? 4 : m ); ++s)
            {
                uint32_t const *const v = t + 4 * s;
                if ( !all && kind[s] == DROPPED ) continue;
                Reach const far{ speed[int( s )], g[int( s )] };
                if ( !all && kind[s] == TO_LOOP )
                {
                    F.left.insert( F.left.end(), v, v + 4 );
                    leftFlux.push_back( double( f[int( s )] ) );
                    if ( weighted ) leftReach.push_back( far );
                    continue;
                }
                if ( nt != k + s )
                {
                    std::copy( v, v + 4, &mesh.tet[4*nt] );
                    if ( F.keep ) cellOf[nt] = cellOf[k + s];
                }
                flux[nt] = f[int( s )];
                if ( weighted ) reach[nt] = far;
                if ( caustics || flags ) mesh.bits[nt] = uint16_t( upright[s] ? 1 : NEGATIVE );
                ++nt;
            }
        };
        int kind[4] = { KEPT, KEPT, KEPT, KEPT };
        bool upright[4] = { det[0] > 0.f, det[1] > 0.f, det[2] > 0.f, det[3] > 0.f };
        if ( __builtin_expect( ( good[0] & good[1] & good[2] & good[3] ) != 0 && m == 4, 1 ) ) { take( std::true_type(), kind, upright ); return; }
        for (size_t s = 0; s < 4; ++s)
        {
            if ( s >= m ) { kind[s] = DROPPED; continue; }
            if ( good[int( s )] ) continue;
            float far[3] = { ext[0][int( s )], ext[1][int( s )], ext[2][int( s )] }, thick = size[int( s )];
            kind[s] = closely( t + 4 * s, OWN, upright[s], far, thick );
            for (int d = 0; d < 3; ++d) ext[d][int( s )] = far[d];
            size[int( s )] = thick;
        }
        take( std::false_type(), kind, upright );
    };
    for (size_t k = 0; k < nOwned && inRange; k += 4)
        fourOf( &mesh.tet[4*k], std::min( size_t( 4 ), nOwned - k ), std::true_type(), k, F.keep ? &cellOf[k] : nullptr );
    if ( !inRange ) { why = "a particle more than a box from its Lagrangian position"; return false; }
    {   // the others around the vertices whose stars must be whole
        uint32_t t[16], cells[4];
        size_t m = 0;
        for (uint32_t const c : others)
        {
            if ( !( state[c] & CERTAIN ) ) continue;
            int32_t const *const v = T.at( c ).v;
            if ( !( whole[size_t(v[0])] | whole[size_t(v[1])] | whole[size_t(v[2])] | whole[size_t(v[3])] ) ) continue;
            for (int j = 0; j < 4; ++j) t[4*m+size_t(j)] = uint32_t( v[j] );
            cells[m] = c;
            if ( ++m == 4 ) { fourOf( t, m, std::false_type(), 0, cells ); m = 0; }
        }
        if ( m ) fourOf( t, m, std::false_type(), 0, cells );
    }
    mesh.tet.resize( 4 * nt );
    if ( caustics || flags ) mesh.bits.resize( nt );
    // what else is asked of a tetrahedron: its Lagrangian volume, its caustic bits
    for (size_t t = 0; ( !vertexMass || caustics ) && t < nt; ++t)
    {
        uint32_t const *const v = &mesh.tet[4*t];
        double Lag[3][3], A[3][3];
        for (size_t a = 0; a < 3; ++a) for (size_t d = 0; d < 3; ++d) Lag[a][d] = Q[3*size_t(v[a+1])+d] - Q[3*size_t(v[0])+d];
        if ( !vertexMass ) mesh.mass[t] = rhoBar * std::fabs( determinant( Lag ) ) / 6.;
        if ( !caustics ) continue;
        for (size_t a = 0; a < 3; ++a) for (size_t d = 0; d < 3; ++d) A[a][d] = ( X[3*size_t(v[a+1])+d] - X[3*size_t(v[0])+d] ) * dx[d];
        mesh.bits[t] |= uint16_t( PSCausticClass::quickClassifyTet( A, Lag ) );
    }

    // (no longer needed: the most memory is taken here)
    if ( !F.keep ) T = flatDelaunay::Tessellation();
    std::vector<Near>().swap( near );
    std::vector<uint32_t>().swap( others );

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
    auto const all = [](D4 const &s) { return ( s[0] + s[1] ) + ( s[2] + s[3] ); };
    double const momentum = all( bMom ), eulerVolume = all( bVol ), faceS = all( bS );
    F.bounds.B[PS_FX_MOM] = momentum;
    F.bounds.B[PS_FX_GRAD] = all( bGrad );
    F.bounds.openTerm = double( bTerm );
    F.bounds.B[PS_FX_MOMW] = eulerVolume;
    F.bounds.B[PS_FX_SV] = eulerVolume / cellVolume;
    F.bounds.faceS = faceS;
    F.bounds.faceN = all( bN );
    F.bounds.faceP = bP;
    F.bounds.faceR = bR;
    F.bounds.B[PS_FX_DV] = bMean;
    F.bounds.B[PS_FX_DW] = bMass;
    F.bounds.B[PS_FX_M2] = bSecond;
    // (velocities or masses next to nothing: the sums' bounds have no fixed-point unit, and the loop adds them up in Real)
    bool const moves = userOptions.aField.selectedVelocity();
    if ( !F.sweep ) for (double const b : { F.massBound, moves ? momentum : 0., moves ? faceS : 0., moves ? bP : 0., F.bounds.gradBound(), bR, bMean,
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
