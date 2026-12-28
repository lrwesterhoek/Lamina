/* The parts of the reading that no run's output shows to be wrong at once, each against the plain way (tests/reading_test.py):
     reading_check sums                   the sum of equal masses (particle_passes.h), and the facts of a list on 1 and 3 threads
     reading_check rows FILE N DATASET... rows of (N, 3) and (N) datasets, read directly (h5_rows.h) and by HDF5, byte by byte
     reading_check chunks FILE DATASET... datasets of very many chunks, block by block: the same bytes, and no more than a few times
                                          the CPU time HDF5 takes (a search through every chunk for each one took a hundred times it) */

#include "../src/particle_passes.h"
#include "../src/h5_rows.h"

#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

std::atomic<int> dtfePartitionsInFlight( 0 ), dtfeTriangulationConcurrency( 0 ), dtfeTriangulationsRemaining( 0 );

static int bad = 0;
static void check(bool const ok, std::string const &what)
{
    if ( not ok ) { ++bad; std::printf( "BAD %s\n", what.c_str() ); }
}
static bool same(double const a, double const b) { return std::memcmp( &a, &b, sizeof(a) ) == 0; }

static double loop(double const m, size_t const n)
{
    double s = 0.;
    for (size_t i = 0; i < n; ++i) s += m;
    return s;
}

static void sums()
{
    std::vector<double> masses = { 1., 0.05, double( 0.05f ), double( 0.0047271638f ), 1. / 3., 3.e7, 1.e-30, 4503599627370497., 0., -0.7, 1. + std::ldexp( 1., -52 ) };
    std::mt19937_64 rng( 5 );
    for (int k = 0; k < 40; ++k) masses.push_back( double( float( std::uniform_real_distribution<double>( 1.e-3, 9. )( rng ) ) ) );
    size_t checked = 0;
    for (double const m : masses)
        for (size_t const n : { size_t( 0 ), size_t( 1 ), size_t( 2 ), size_t( 3 ), size_t( 7 ), size_t( 1000 ), size_t( 65537 ), size_t( 2097152 ), size_t( 3000001 ) })
        {
            ++checked;
            check( same( sumOfEqual( m, n ), loop( m, n ) ), "the sum of " + std::to_string( n ) + " masses of " + std::to_string( m ) );
        }

    std::vector<Particle_data> p( 100003 );
    for (bool const equal : { true, false })
    {
        for (size_t i = 0; i < p.size(); ++i)
        {
            auto const u = [&]() { return Real( std::uniform_real_distribution<double>( -300., 300. )( rng ) ); };
            p[i].weight() = equal ? Real( 0.3 ) : Real( 0.3 + 1.e-3 * double( u() ) );
            for (size_t j = 0; j < noVelComp; ++j) p[i].velocity( int(j) ) = u();
#ifdef PHASE_SPACE
            for (int d = 0; d < NO_DIM; ++d) p[i].lagPos[d] = u();
#endif
        }
        double sum = 0.;
        for (Particle_data &q : p) sum += double( q.weight() );
        ParticleFacts const one = ParticleFacts::of( p, 1 ), three = ParticleFacts::of( p, 3 );
        ++checked;
        check( same( one.totalMass, sum ) and same( three.totalMass, sum ), equal ? "the mass of a list, equal masses" : "the mass of a list, masses that differ" );
#ifdef PHASE_SPACE
        for (int d = 0; d < NO_DIM; ++d)
        {
            Real lo = p[0].lagPos[d], hi = lo;
            for (Particle_data &q : p) { lo = std::min( lo, q.lagPos[d] ); hi = std::max( hi, q.lagPos[d] ); }
            for (ParticleFacts const *f : { &one, &three }) check( f->lagExtent[2*d] == lo and f->lagExtent[2*d+1] == hi and f->lagOrdered, "the extent of the initial positions" );
        }
#else
        double v = 0.;
        for (Particle_data &q : p) for (size_t j = 0; j < noVelComp; ++j) v = std::max( v, std::fabs( double( q.velocity( int(j) ) ) ) );
        check( one.vmax == v and three.vmax == v, "the largest velocity" );
#endif
    }
    std::printf( "%zu sums, %d wrong\n", checked, bad );
}

// rows of a dataset as HDF5 reads them
static bool byHDF5(hid_t const ds, hsize_t const lo, hsize_t const m, hsize_t const cols, hid_t const mem, void *out)
{
    hid_t const space = H5Dget_space( ds );
    hsize_t const start[2] = { lo, 0 }, count[2] = { m, cols };
    hid_t const ms = H5Screate_simple( H5Sget_simple_extent_ndims( space ), count, nullptr );
    H5Sselect_hyperslab( space, H5S_SELECT_SET, start, nullptr, count, nullptr );
    bool const ok = H5Dread( ds, mem, ms, space, H5P_DEFAULT, out ) >= 0;
    H5Sclose( ms );
    H5Sclose( space );
    return ok;
}

static void rows(char const *const name, long const n, std::vector<std::string> const &sets)
{
    hid_t const f = H5Fopen( name, H5F_ACC_RDONLY, H5P_DEFAULT );
    if ( f < 0 ) { check( false, std::string( "cannot open " ) + name ); return; }
    long reads = 0, found = 0;
    bool direct = false;
    for (std::string const &set : sets)
    {
        hid_t const ds = H5Dopen2( f, set.c_str(), H5P_DEFAULT ), type = H5Dget_type( ds ), space = H5Dget_space( ds );
        bool const ids = H5Sget_simple_extent_ndims( space ) == 1;
        size_t const cols = ids ? 1 : 3;
        direct = direct or h5rows::descriptorOf( ds ) >= 0;
        h5rows::Chunks chunks;
        for (hid_t const mem : { ids ? H5T_NATIVE_UINT64 : H5T_NATIVE_FLOAT, ids ? H5T_NATIVE_UINT64 : H5T_NATIVE_DOUBLE })
            for (std::pair<long, long> const r : { std::make_pair( 0L, n ), std::make_pair( n / 17, n / 2 ), std::make_pair( n / 3, 2 * ( n / 3 ) ), std::make_pair( n - 1003, 1003L ), std::make_pair( n / 5, 1L ) })
            {
                size_t const bytes = size_t( r.second ) * cols * H5Tget_size( mem );
                std::vector<char> a( bytes, 1 ), b( bytes, 2 ), c( bytes, 3 );
                hsize_t const lo = hsize_t( r.first ), m = hsize_t( r.second );
                std::string const what = set + " of " + name + ", rows " + std::to_string( lo ) + " + " + std::to_string( m );
                ++reads;
                check( byHDF5( ds, lo, m, cols, mem, b.data() ) and h5rows::read( ds, lo, m, mem, a.data() ) and a == b, what );
                check( h5rows::read( ds, lo, m, mem, c.data(), &chunks ) and c == b, what + ", its chunks' places kept" );
            }
        found += not chunks.place.empty();
        H5Sclose( space );
        H5Tclose( type );
        H5Dclose( ds );
    }
    H5Fclose( f );
#ifdef H5_ROWS_CHUNK_ITER
    check( direct == ( found > 0 ), "the places of the chunks" );
#endif
    std::printf( "%ld reads, %d wrong, %s, the chunks of %ld datasets found\n", reads, bad, direct ? "from the file itself" : "by HDF5", found );
}

static void chunks(char const *const name, std::vector<std::string> const &sets)
{
    hid_t const f = H5Fopen( name, H5F_ACC_RDONLY, H5P_DEFAULT );
    if ( f < 0 ) { check( false, std::string( "cannot open " ) + name ); return; }
    for (std::string const &set : sets)
    {
        hid_t const ds = H5Dopen2( f, set.c_str(), H5P_DEFAULT );
        h5rows::Layout L;
        check( h5rows::layoutOf( ds, L ) and L.chunked, set + ": its layout" );
        // blocks of 256 rows of chunks and of 96: with a list of the places kept, with one made for each read, and without one
        for (hsize_t const block : { 256 * L.chunk[0], 96 * L.chunk[0] })
            for (bool const keep : { true, false })
            {
                h5rows::Chunks kept;
                double direct = 0., plain = 0.;
                bool same = true;
                std::vector<float> a( size_t( block * L.dim[1] ) ), b( a.size() );
                for (hsize_t lo = 0; lo < L.dim[0]; lo += block)
                {
                    hsize_t const m = std::min( block, L.dim[0] - lo );
                    std::clock_t const t0 = std::clock();
                    same = byHDF5( ds, lo, m, L.dim[1], H5T_NATIVE_FLOAT, b.data() ) and same;
                    std::clock_t const t1 = std::clock();
                    same = h5rows::read( ds, lo, m, H5T_NATIVE_FLOAT, a.data(), keep ? &kept : nullptr ) and same;
                    std::clock_t const t2 = std::clock();
                    plain += double( t1 - t0 ) / CLOCKS_PER_SEC;
                    direct += double( t2 - t1 ) / CLOCKS_PER_SEC;
                    same = same and std::memcmp( a.data(), b.data(), size_t( m * L.dim[1] ) * sizeof(float) ) == 0;
                }
                std::string const what = set + " (" + std::to_string( L.chunkRows() * L.chunkCols() ) + " chunks), " + std::to_string( block ) + " rows a block"
                                         + ( keep ? ", the places kept" : "" );
                check( same, what );
                check( direct < 6. * plain + 0.5, what + ": " + std::to_string( direct ) + " s of CPU time, " + std::to_string( plain ) + " s by HDF5" );
                std::printf( "%s: %.2f s, by HDF5 %.2f s\n", what.c_str(), direct, plain );
            }
        H5Dclose( ds );
    }
    H5Fclose( f );
}

int main(int argc, char **argv)
{
    if ( argc > 1 and std::string( argv[1] ) == "sums" ) sums();
    else if ( argc > 3 and std::string( argv[1] ) == "rows" ) rows( argv[2], std::atol( argv[3] ), std::vector<std::string>( argv + 4, argv + argc ) );
    else if ( argc > 3 and std::string( argv[1] ) == "chunks" ) chunks( argv[2], std::vector<std::string>( argv + 3, argv + argc ) );
    else return 2;
    return bad != 0;
}
