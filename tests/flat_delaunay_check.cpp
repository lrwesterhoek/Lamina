// Compiled by tests/flat_delaunay_check.sh: the flat tessellation (src/CGAL_triangulation/flat_delaunay.h) against CGAL's, and the
// sweep over a periodic box that is made of it (std_sweep.h), whose deposit is taken by a stand-in here. No data.
//   T1 the tetrahedra whose spheres lie among the points are CGAL's, ties included: random points, a jittered and a perfect lattice,
//      one whose places are rounded, a halo, coincident, coplanar, collinear and cospherical ones, a handful; made at once, in the tessellation's own order
//      (arrange), and with points put in later (add); one point among 10,000 neighbours, on a sphere around it, without a table of
//      their pairs
//   T2 its links: each one's partner leads back over the same three vertices
//   T3 a sphere's bound holds the cell's four points, and within() speaks of no sphere that leaves the box
//   T4 the exact signs, the in-sphere test's and the orientation's in space and in the plane, against CGAL's: lattices, points all but
//      on one sphere, numbers of the full width, ties undone by less than such a number holds, some of the points far around the
//      others, numbers of single precision from 1e-38 to 1e38, doubles of any size, boxes whose sides differ by up to 2^140 (ties,
//      which CGAL's perturbation answers), equal points
//   S1 the sweep's tetrahedra close up: every face of the periodic box belongs to two of them, their spheres are free of particles;
//      evenly spread and crowded particles, a lattice, particles at one place, an empty box but for a slab; 1 and 2 threads give the same
//   S2 beside a bin that holds many times a task's particles its searches look at few of them
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>

#include "flat_delaunay.h"
#include "std_sweep.h"
#include "whole_numbers.h"

typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef CGAL::Triangulation_data_structure_3<CGAL::Triangulation_vertex_base_with_info_3<uint32_t, K>, CGAL::Delaunay_triangulation_cell_base_3<K>> Tds;
typedef CGAL::Delaunay_triangulation_3<K, Tds> Reference;
typedef std::array<uint32_t, 4> Four;
typedef std::array<uint32_t, 3> Three;

// the largest block of memory asked for
static std::atomic<size_t> largest( 0 );
void *operator new(size_t const n, std::nothrow_t const &) noexcept
{
    for (size_t was = largest; n > was && !largest.compare_exchange_weak( was, n );) {}
    return std::malloc( n ? n : 1 );
}
void *operator new(size_t const n)
{
    if ( void *const p = operator new( n, std::nothrow ) ) return p;
    throw std::bad_alloc();
}
void operator delete(void *const p) noexcept { std::free( p ); }
void operator delete(void *const p, std::nothrow_t const &) noexcept { std::free( p ); }
void operator delete(void *const p, size_t) noexcept { std::free( p ); }

static int failures = 0;
static void check(bool const ok, std::string const &what)
{
    std::printf( "   %s  %s\n", ok ? "PASS" : "FAIL", what.c_str() );
    if ( !ok ) ++failures;
}

typedef std::vector<double> Points;      // 3 each
static std::mt19937_64 rng( 20261227 );
static double uniform() { return std::uniform_real_distribution<double>( 0., 1. )( rng ); }
static double normal() { return std::normal_distribution<double>( 0., 1. )( rng ); }

static Points randomOnes(size_t const n) { Points p( 3 * n ); for (double &x : p) x = uniform(); return p; }
static Points lattice(int const n, double const jitter)
{
    Points p;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k)
        for (int const a : { i, j, k }) p.push_back( ( a + 0.5 + jitter * ( uniform() - 0.5 ) ) / n );
    return p;
}
static void addHalo(Points &p, size_t const n, double const x, double const y, double const z, double const size)
{
    double const at[3] = { x, y, z };
    for (size_t i = 0; i < n; ++i)
    {
        double u[3] = { normal(), normal(), normal() };
        double const l = std::sqrt( u[0] * u[0] + u[1] * u[1] + u[2] * u[2] ), r = size * std::pow( uniform(), 3. );    // (a steep centre)
        for (int d = 0; d < 3; ++d) p.push_back( at[d] + r * u[d] / l );
    }
}
static Points degenerate()
{
    Points p;
    auto const add = [&](double const x, double const y, double const z) { p.push_back( x ); p.push_back( y ); p.push_back( z ); };
    for (int i = 0; i < 1500; ++i)
    {
        double const u = normal(), v = normal(), w = normal(), l = 2. * std::sqrt( u * u + v * v + w * w );
        add( 0.5 + u / l, 0.5 + v / l, 0.5 + w / l );                                        // on a sphere, but for rounding
        add( std::floor( 8. * uniform() ) / 8., std::floor( 8. * uniform() ) / 8., std::floor( 8. * uniform() ) / 8. );   // many at one place
        add( uniform(), uniform(), 0.25 );
        if ( i % 4 == 0 ) add( uniform(), 0.5, 0.5 );
    }
    addHalo( p, 1500, 0.3, 0.3, 0.3, 1e-7 );
    return p;
}

static Four sorted(uint32_t const a, uint32_t const b, uint32_t const c, uint32_t const d) { Four f = { { a, b, c, d } }; std::sort( f.begin(), f.end() ); return f; }
// the sphere through four points in extended precision; false: they are all but coplanar
static bool sphere(double const *const p, double const *const q, double const *const r, double const *const s, double (&centre)[3], double &radius)
{
    long double e[3][3], l[3], N[3];
    double const *const o[3] = { q, r, s };
    for (int a = 0; a < 3; ++a) { l[a] = 0.; for (int d = 0; d < 3; ++d) { e[a][d] = (long double)( o[a][d] ) - p[d]; l[a] += e[a][d] * e[a][d]; } }
    long double det = 0.;
    for (int d = 0; d < 3; ++d)
    {
        int const f = ( d + 1 ) % 3, g = ( d + 2 ) % 3;
        N[d] = 0.;
        for (int a = 0; a < 3; ++a) { int const b = ( a + 1 ) % 3, c = ( a + 2 ) % 3; long double const m = e[b][f] * e[c][g] - e[b][g] * e[c][f]; N[d] += l[a] * m; if ( a == 0 ) det += e[0][d] * m; }
    }
    long double rr = 0.;
    for (int d = 0; d < 3; ++d) { long double const x = N[d] / ( 2. * det ); centre[d] = double( p[d] + x ); rr += x * x; }
    radius = double( std::sqrt( rr ) );
    return std::fabs( det ) > 1e-9L * std::pow( std::max( l[0], std::max( l[1], l[2] ) ), 1.5L ) && std::isfinite( radius );
}
// does the sphere lie among the points (in their box, clear of its sides)? Two tessellations have to agree on such ones only
static bool among(double const (&lo)[3], double const (&hi)[3], double const (&centre)[3], double const r)
{
    bool in = true;
    for (int d = 0; d < 3; ++d) { double const m = 1e-3 * ( hi[d] - lo[d] ); in = in && centre[d] - r > lo[d] + m && centre[d] + r < hi[d] - m; }
    return in;
}

struct Range { double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 }; };
static Range rangeOf(Points const &p)
{
    Range r;
    for (size_t i = 0; i < p.size(); ++i) { r.lo[i % 3] = std::min( r.lo[i % 3], p[i] ); r.hi[i % 3] = std::max( r.hi[i % 3], p[i] ); }
    return r;
}

// the vertices as the first of the points at the same place, so that it is of no matter which one was left out
static std::vector<uint32_t> firstAt(Points const &p)
{
    std::map<std::array<double, 3>, uint32_t> at;
    std::vector<uint32_t> first( p.size() / 3 );
    for (size_t i = 0; i < first.size(); ++i) first[i] = at.emplace( std::array<double, 3>{ { p[3*i], p[3*i+1], p[3*i+2] } }, uint32_t( i ) ).first->second;
    return first;
}

static std::set<Four> reference(Points const &p, Range const &range, std::vector<uint32_t> const &first)
{
    Reference R;
    for (size_t i = 0; i < first.size(); ++i)
        if ( first[i] == i ) R.insert( K::Point_3( p[3*i], p[3*i+1], p[3*i+2] ) )->info() = uint32_t( i );
    std::set<Four> out;
    for (auto c = R.finite_cells_begin(); c != R.finite_cells_end(); ++c)
    {
        uint32_t v[4];
        for (int k = 0; k < 4; ++k) v[k] = c->vertex( k )->info();
        double centre[3], r;
        if ( sphere( &p[3*v[0]], &p[3*v[1]], &p[3*v[2]], &p[3*v[3]], centre, r ) && among( range.lo, range.hi, centre, r ) ) out.insert( sorted( v[0], v[1], v[2], v[3] ) );
    }
    return out;
}

// 'caller': the numbers of the tessellation's points in p
static std::set<Four> flat(flatDelaunay::Tessellation const &T, Points const &p, Range const &range, std::vector<uint32_t> const &first, std::vector<uint32_t> const &caller)
{
    std::set<Four> out;
    for (size_t c = 1; c < T.cells(); ++c)
    {
        int32_t const *const v = T.at( c ).v;
        if ( v[0] < 0 || T.isOuter( v[0] ) || T.isOuter( v[1] ) || T.isOuter( v[2] ) || T.isOuter( v[3] ) ) continue;
        uint32_t w[4];
        for (int k = 0; k < 4; ++k) w[k] = caller[size_t( v[k] )];
        double centre[3], r;
        if ( sphere( &p[3*w[0]], &p[3*w[1]], &p[3*w[2]], &p[3*w[3]], centre, r ) && among( range.lo, range.hi, centre, r ) )
            out.insert( sorted( first[w[0]], first[w[1]], first[w[2]], first[w[3]] ) );
    }
    return out;
}

static bool linked(flatDelaunay::Tessellation const &T)
{
    size_t bad = 0;
    for (size_t c = 1; c < T.cells(); ++c)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] < 0 ) continue;
        for (int f = 0; f < 4; ++f)
        {
            if ( C.n[f] < 4 ) continue;
            flatDelaunay::Cell const &D = T.at( size_t( C.n[f] >> 2 ) );
            int const g = C.n[f] & 3;
            Three a, b;
            for (int k = 0; k < 3; ++k) { a[size_t( k )] = uint32_t( C.v[( f + 1 + k ) & 3] ); b[size_t( k )] = uint32_t( D.v[( g + 1 + k ) & 3] ); }
            std::sort( a.begin(), a.end() ); std::sort( b.begin(), b.end() );
            if ( D.v[0] < 0 || D.n[g] != int32_t( 4 * c ) + f || a != b ) ++bad;
        }
    }
    return bad == 0;
}

static bool bounded(flatDelaunay::Tessellation const &T, double &inside)
{
    double const lo[3] = { 0.2, 0.25, 0.3 }, hi[3] = { 0.8, 0.75, 0.7 };
    flatDelaunay::Tessellation::Walls const W = T.walls( lo, hi );
    size_t bad = 0, in = 0, n = 0;
    for (size_t c = 1; c < T.cells(); ++c)
    {
        flatDelaunay::Cell const &C = T.at( c );
        if ( C.v[0] < 0 ) continue;
        double centre[3], r2;
        T.sphereBound( c, centre, r2 );
        bool const says = flatDelaunay::Tessellation::within( C, W );
        ++n;
        if ( !std::isfinite( r2 ) ) { bad += says; continue; }       // (one it cannot tell)
        for (int const v : C.v)
        {
            double s = 0.;
            for (int d = 0; d < 3; ++d) { double const a = T.point( size_t( v ) )[d] - centre[d]; s += a * a; }
            bad += !( s <= r2 );
        }
        double const r = std::sqrt( r2 );
        for (int d = 0; says && d < 3; ++d) bad += !( centre[d] - r > lo[d] && centre[d] + r < hi[d] );
        in += says;
    }
    inside = double( in ) / double( n );
    return bad == 0;
}

static void tessellations()
{
    std::vector<std::pair<std::string, Points>> sets;
    sets.push_back( { "random points", randomOnes( 30000 ) } );
    sets.push_back( { "a jittered lattice", lattice( 28, 0.3 ) } );
    sets.push_back( { "a perfect lattice", lattice( 16, 0. ) } );
    Points rounded = lattice( 14, 0. );
    for (double &x : rounded) x = 3.1 + 14. * x * ( 205. / 455. );
    sets.push_back( { "a perfect lattice with rounded places", rounded } );
    Points halo = randomOnes( 5000 );
    addHalo( halo, 15000, 0.4, 0.5, 0.6, 0.1 );
    sets.push_back( { "a halo", halo } );
    sets.push_back( { "coincident, coplanar, collinear, cospherical", degenerate() } );
    Points star = lattice( 2, 0. );                  // (so that the sphere lies among the points)
    for (int i = 0; i < 10000; ++i)
    {
        double const u = normal(), v = normal(), w = normal(), l = 5. * std::sqrt( u * u + v * v + w * w );
        for (double const a : { u, v, w }) star.push_back( 0.5 + a / l );
    }
    star.insert( star.end(), 3, 0.5 );
    sets.push_back( { "a point within a sphere of 10000", star } );
    for (int const n : { 4, 5, 9, 40 }) sets.push_back( { std::to_string( n ) + " points", randomOnes( size_t( n ) ) } );
    flatDelaunay::Tessellation T;                    // (one for all: its storage is kept)
    for (auto const &s : sets)
    {
        Points const &p = s.second;
        size_t const n = p.size() / 3;
        Range const range = rangeOf( p );
        std::vector<uint32_t> const first = firstAt( p );
        std::set<Four> const want = reference( p, range, first );
        size_t distinct = 0;
        for (size_t i = 0; i < n; ++i) distinct += first[i] == i;
        std::vector<uint32_t> same( n + 4 ), order;
        for (size_t i = 0; i < same.size(); ++i) same[i] = uint32_t( i );
        std::string const count = " (" + std::to_string( want.size() ) + ")";
        largest = 0;
        T.build( p.data(), n );
        check( flat( T, p, range, first, same ) == want && T.left.size() == n - distinct, "T1 " + s.first + ": CGAL's tetrahedra" + count );
        check( linked( T ), "T2 ... its links" );
        double inside = 0.;
        bool const good = bounded( T, inside );
        check( good, "T3 ... its spheres' bounds (" + std::to_string( inside ) + " of them within a box)" );
        T.arrange( p.data(), n, order );
        Points q( p.size() );
        for (size_t i = 0; i < n; ++i) for (size_t d = 0; d < 3; ++d) q[3*i+d] = p[3 * size_t( order[i] ) + d];
        T.build( q.data(), n, nullptr, true );
        order.resize( n + 4 );
        check( flat( T, p, range, first, order ) == want && linked( T ), "T1 ... in the tessellation's own order" );

        size_t const m = n - n / 4 - 1;
        double box[6];
        for (int d = 0; d < 3; ++d) { box[d] = range.lo[d]; box[3+d] = range.hi[d]; }
        T.build( p.data(), m, box );
        T.add( &p[3 * m], ( n - m ) / 2 );
        T.add( &p[3 * ( m + ( n - m ) / 2 )], n - m - ( n - m ) / 2 );
        std::vector<uint32_t> late( same );                 // (the outer tetrahedron's four stand between the first and the later ones)
        for (size_t i = m + 4; i < n + 4; ++i) late[i] = uint32_t( i - 4 );
        check( flat( T, p, range, first, late ) == want && linked( T ) && T.left.size() == n - distinct, "T1 ... with a quarter of the points put in later" );
        check( largest < 3000 * n + 1000000, "T1 ... no block of memory above " + std::to_string( 3 * n / 1000 + 1 ) + " MB (" + std::to_string( largest / 1000000 ) + ")" );
    }
}

// (its in-sphere test with the ties perturbed is for its heirs)
struct Perturbed : Reference { using Reference::side_of_oriented_sphere; };
static void signs()
{
    int const KINDS = 9;
    char const *const what[KINDS] = { "lattice points", "points all but on a sphere", "numbers of the full width", "a box's corners, one moved by next to nothing",
                                      "points with some of them far away", "numbers of single precision, 1e-38 to 1e38", "doubles of any size", "corners of a box, its sides 2^-70 to 2^70", "equal points" };
    int const corner[5] = { 1, 2, 4, 7, 0 };
    size_t asked[KINDS] = {}, wrong[KINDS] = {}, ties[KINDS] = {}, turned[KINDS] = {}, flats[KINDS] = {};
    flatDelaunay::Signs signs[KINDS];
    Perturbed const cgal;
    auto const size = [](int const from, int const to) { return std::ldexp( 1., from + int( uniform() * ( to - from + 1 ) ) ); };
    for (int k = 0; k < 900000; ++k)
    {
        int const kind = k % KINDS, moved = int( 3. * uniform() );
        double p[5][3], centre[3], r = 0.;
        double const h = 0.4505 * std::pow( 10., 6. * uniform() - 3. );
        for (double &c : centre) { c = normal(); r += c * c; }
        for (int i = 0; i < 5; ++i)
        {
            double u[3], s = 0.;
            for (double &x : u) { x = normal(); s += x * x; }
            for (int d = 0; d < 3; ++d)
                p[i][d] = kind == 0 ? 3.1 + double( int( 5. * uniform() ) ) * h
                        : kind == 3 ? ( corner[i] >> d & 1 ? h : i == moved && d != i ? h * std::ldexp( uniform() - 0.5, -50 - int( 50. * uniform() ) ) : 0. )
                        : i == 4    ? 0.
                        : kind == 1 ? centre[d] + u[d] * std::sqrt( r / s )
                        : kind == 2 ? ( u[d] < 0. ? -1. : 1. ) * ( 1. - ( k & 64 ? 0. : std::ldexp( std::floor( 4. * uniform() ), -52 ) ) )
                        : kind == 4 ? ( uniform() < 0.3 ? 1e3 * h : 1. ) * u[d]
                        : kind == 5 ? double( float( u[d] * size( -128, 124 ) ) )
                        : kind == 6 ? u[d] * size( -1060, 1000 )
                                    : 0.;
        }
        if ( kind == 7 )                                 // (five of the eight corners)
        {
            double const side[3] = { ( 1. + uniform() ) * size( -70, 69 ), ( 1. + uniform() ) * size( -70, 69 ), ( 1. + uniform() ) * size( -70, 69 ) };
            int order[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            std::shuffle( order, order + 8, rng );
            for (int i = 0; i < 5; ++i) for (int d = 0; d < 3; ++d) p[i][d] = order[i] >> d & 1 ? side[d] : -side[d];
        }
        if ( kind == 8 )
        {
            for (int i = 0; i < 5; ++i) for (int d = 0; d < 3; ++d) p[i][d] = normal() * size( -40, 40 );
            std::copy_n( p[k / KINDS % 4], 3, p[4] );
        }
        auto const at = [&](int const i) { return K::Point_3( p[i][0], p[i][1], p[i][2] ); };
        int const turn = int( CGAL::orientation( at( 0 ), at( 1 ), at( 2 ), at( 3 ) ) );
        turned[kind] += flatDelaunay::exactOrientation( p[0], p[1], p[2], p[3], signs[kind] ) != turn;
        auto const in = [&](int const i) { return K::Point_2( p[i][0], p[i][1] ); };
        turned[kind] += wholeNumbers::orientation( p[0], p[1], p[2] ) != int( CGAL::orientation( in( 0 ), in( 1 ), in( 2 ) ) );
        flats[kind] += turn == 0;
        if ( turn < 0 ) for (int d = 0; d < 3; ++d) std::swap( p[0][d], p[1][d] );
        int const side = int( CGAL::side_of_oriented_sphere( at( 0 ), at( 1 ), at( 2 ), at( 3 ), at( 4 ) ) );
        if ( side == 0 && turn == 0 ) continue;          // (all on one circle: no cell of a tessellation)
        ++asked[kind];
        ties[kind] += side == 0;
        bool equal = false;                              // (some of the lattice's too)
        for (int i = 0; i < 4; ++i) equal = equal || std::equal( p[4], p[4] + 3, p[i] );
        int const want = side != 0 || equal ? side : int( cgal.side_of_oriented_sphere( at( 0 ), at( 1 ), at( 2 ), at( 3 ), at( 4 ), true ) );
        wrong[kind] += flatDelaunay::exactInSphere( p[0], p[1], p[2], p[3], p[4], signs[kind] ) != want;
    }
    for (int kind = 0; kind < KINDS; ++kind)
    {
        check( asked[kind] > 5000 && wrong[kind] == 0, std::string( "T4 the signs of " ) + what[kind] + " (" + std::to_string( asked[kind] ) + ", " + std::to_string( ties[kind] ) + " of them ties)" );
        check( turned[kind] == 0, "T4 ... and their orientations (" + std::to_string( flats[kind] ) + " flat; " + std::to_string( signs[kind].wide ) + " signs from longer numbers)" );
    }
}

// THE SWEEP, its deposit a stand-in that keeps the meshes
static std::mutex taking;
static std::vector<meshDeposit::Mesh> taken;
namespace meshDeposit
{
struct LinearDeposit::Impl {};
LinearDeposit::LinearDeposit(Planes const &, int) : I( new Impl ) {}
LinearDeposit::~LinearDeposit() {}
Report LinearDeposit::report() const { return Report(); }
void LinearDeposit::mesh(int, Mesh &m, long) { std::lock_guard<std::mutex> const lock( taking ); taken.push_back( m ); }
}

// 'x' in a box of 32: single-precision places, so that a move by the box is exact
static stdSweep::Report sweep(std::string const &name, Points x, bool const doubles, bool const flat = false)
{
    double const side = 32.;
    long const grid = 32;
    size_t const n = x.size() / 3;
    std::vector<float> record( 7 * n );
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t d = 0; d < 3; ++d)
        {
            float f = float( x[3*i+d] * side );
            f -= float( side ) * std::floor( f / float( side ) );
            record[7*i+d] = f >= float( side ) ? 0.f : f;
        }
        record[7*i+6] = 1.f;
    }
    stdSweep::Input in;
    in.first = reinterpret_cast<char const*>( record.data() );
    in.n = n; in.stride = 28; in.position = 0; in.velocity = 12; in.weight = 24;
    for (int d = 0; d < 3; ++d) { in.lo[d] = 0.; in.length[d] = side; in.grid[d] = grid; }
    in.meanDensity = double( n ) / ( side * side * side );
    in.taskPoints = 1500;
    in.cells.density = in.cells.velocity = in.cells.gradient = true;
    // a vertex by its place in the box, in steps of 2^-30 of it (grid cells are its units: the deposit's places, less GENERIC)
    auto const place = [&](double const *const p)
    {
        std::array<uint32_t, 3> k;
        for (size_t d = 0; d < 3; ++d) k[d] = uint32_t( int64_t( std::nearbyint( ( p[d] - meshDeposit::GENERIC[d] ) * 33554432. ) ) ) & ( ( 1u << 30 ) - 1 );
        return k;
    };
    std::set<std::array<std::array<uint32_t, 3>, 4>> tets[2];
    size_t made = 0, dropped = 0;
    stdSweep::Report work;
    for (int const threads : { 1, 2 })
    {
        in.threads = threads;
        taken.clear();
        stdSweep::Report R;
        std::string why;
        bool const ok = stdSweep::run( in, [](long, long, stdSweep::Rows const &, stdSweep::Rows const &, bool) {}, nullptr, R, why );
        check( ok && taken.size() > 3, "S1 " + name + ", " + std::to_string( threads ) + " thread(s): " + std::to_string( taken.size() ) + " tasks, "
               + std::to_string( double( R.points ) / double( n ) ).substr( 0, 4 ) + " times the particles tessellated " + why );
        made = 0;
        dropped = R.flat;
        work = R;
        for (auto const &m : taken)
            for (size_t t = 0; t < m.tets(); ++t)
            {
                std::array<std::array<uint32_t, 3>, 4> k;
                for (size_t v = 0; v < 4; ++v) k[v] = place( &m.x[3 * size_t( m.tet[4*t+v] )] );
                std::sort( k.begin(), k.end() );
                tets[threads - 1].insert( k );
                ++made;
            }
    }
    check( tets[0] == tets[1] && tets[0].size() == made, "S1 ... each tetrahedron once (" + std::to_string( made ) + "), the same with either" );
    // Tetrahedra without a volume are not handed on: with doubles or a lattice their faces are missing, and the volume tells alone
    double volume = 0.;
    std::map<std::array<std::array<uint32_t, 3>, 3>, int> faces;
    size_t bad = 0, looked = 0;
    std::set<std::array<uint32_t, 3>> vertices;
    for (auto const &m : taken)
    {
        for (size_t t = 0; t < m.tets(); ++t)
        {
            double const *q[4];
            std::array<std::array<uint32_t, 3>, 4> k;
            for (size_t v = 0; v < 4; ++v) { q[v] = &m.x[3 * size_t( m.tet[4*t+v] )]; k[v] = place( q[v] ); vertices.insert( k[v] ); }
            double e[3][3];
            for (int a = 0; a < 3; ++a) for (int d = 0; d < 3; ++d) e[a][d] = q[a+1][d] - q[0][d];
            volume += ( e[0][0] * ( e[1][1] * e[2][2] - e[1][2] * e[2][1] ) + e[0][1] * ( e[1][2] * e[2][0] - e[1][0] * e[2][2] )
                        + e[0][2] * ( e[1][0] * e[2][1] - e[1][1] * e[2][0] ) ) / 6.;
            for (size_t f = 0; f < 4; ++f)
            {
                std::array<std::array<uint32_t, 3>, 3> b = { { k[( f + 1 ) & 3], k[( f + 2 ) & 3], k[( f + 3 ) & 3] } };
                std::sort( b.begin(), b.end() );
                ++faces[b];
            }
            if ( uniform() > 600. / double( made ) ) continue;
            double centre[3], r;
            if ( !sphere( q[0], q[1], q[2], q[3], centre, r ) ) continue;
            ++looked;
            double const inside = std::max( 0., r * ( 1. - 5e-10 ) - 1e-13 );      // (the places themselves are rounded, some 10^-15)
            for (size_t i = 0; i < n; ++i)
            {
                double s = 0.;
                for (size_t d = 0; d < 3; ++d) { double a = double( record[7*i+d] ) + meshDeposit::GENERIC[d] - centre[d]; a -= side * std::nearbyint( a / side ); s += a * a; }
                bad += s < inside * inside;
            }
        }
    }
    size_t open = 0;
    for (auto const &f : faces) open += f.second != 2;
    check( std::fabs( volume / ( side * side * side ) - 1. ) < 1e-9, "S1 ... they fill the box" );
    if ( !doubles ) check( open == 0 && vertices.size() == n, "S1 ... every face is the face of two (" + std::to_string( faces.size() ) + "), every particle a vertex" );
    check( bad == 0 && looked > 300, "S1 ... no particle in the spheres of " + std::to_string( looked ) + " of them" );
    if ( flat ) check( dropped > 100, "S1 ... and " + std::to_string( dropped ) + " tetrahedra without a volume were left out" );
    return work;
}

int main()
{
    signs();
    tessellations();
    sweep( "a jittered lattice", lattice( 26, 0.6 ), false );
    Points halo = randomOnes( 12000 );
    addHalo( halo, 6000, 0.99, 0.5, 0.02, 0.06 );
    addHalo( halo, 3000, 0.4, 0.3, 0.6, 0.01 );
    sweep( "two halos, one on the box's edge", halo, true );
    sweep( "a perfect lattice", lattice( 32, 0. ), true );
    Points twice = lattice( 24, 0.5 );
    twice.insert( twice.end(), twice.begin(), twice.begin() + 3 * 2000 );
    sweep( "particles at one place", twice, true );
    Points even = lattice( 24, 0. );                     // a plane of it so little uneven that the squares there are flat tetrahedra
    for (size_t i = 0; i < even.size(); i += 3) { even[i] -= 0.5 / 24.; if ( even[i] < 1e-6 ) even[i] = 3e-11 * uniform(); }
    sweep( "a lattice with a plane that is hardly uneven", even, true, true );
    // The rest of the box empty: tetrahedra across it and over the box's end, whose far corners' own spheres lie beyond the bins near
    // the task
    Points slab = randomOnes( 12000 );
    for (size_t i = 2; i < slab.size(); i += 3) slab[i] *= 0.1;
    sweep( "a slab in an empty box", slab, false );
    Points steep = lattice( 18, 0.6 );                   // sparse tasks beside a bin with many times their particles
    addHalo( steep, 60000, 0.41, 0.52, 0.63, 0.02 );
    stdSweep::Report const work = sweep( "a steep halo", steep, true );
    double const each = double( steep.size() / 3 );
    check( double( work.tried ) < 320. * each, "S2 ... its searches look at few particles, " + std::to_string( double( work.tried ) / each ).substr( 0, 5 ) + " to each of the box" );
    check( double( work.looked ) < 5. * each, "S2 ... and are few, " + std::to_string( double( work.looked ) / each ).substr( 0, 5 ) + " to each" );
    std::printf( failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS  (the flat tessellation is CGAL's, and the sweep's tetrahedra are the periodic box's)\n", failures );
    return failures != 0;
}
