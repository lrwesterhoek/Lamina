/* The particles of a '--ps-elements ... --ps-lattice-ids' run, read straight onto their lattice sites (ps_lattice_sites.h).

   Such a run needs no particle list: a particle's ID names its site, and the site's position and velocity are all the
   cells are cut from. The general reader holds every array of the snapshot at once and repacks them into a list of
   72-byte particles, 132 bytes a particle at its peak: 100 GB for a 910^3 box. Here the file is read a block of rows at a
   time and each block put on its sites: 24 bytes a site (18 GB at 910^3), the float32 values of the file as they are.

   The checks are the general reader's: the IDs are N consecutive values (and each once), n^3 = N, the positions are
   finite, and the initial positions, where there are any, lie by their sites. The last one reads a sample of the initial
   conditions (64 blocks spread over the file, 4 million particles; all of a smaller file): it tells whether the IDs run
   over the lattice in this order, which every block shows. */

#if defined(PHASE_SPACE) && NO_DIM==3 && defined(HDF5)

#include "../h5_rows.h"
#include "../ps_lattice_sites.h"

namespace {

// the particles of one species in one file of a snapshot
struct LatticeSegment
{
    std::string file, group;
    hsize_t rows = 0;
    double  mass = 0.;        // the header's (0: a 'Masses' dataset)
    bool    swift = false;
    double  time = 0.;
};

// an open file, group or dataset of the C API, closed when it goes
struct LatticeH5
{
    hid_t id;
    herr_t (*close)(hid_t);
    LatticeH5(hid_t const i, herr_t (*c)(hid_t)) : id( i ), close( c ) {}
    ~LatticeH5() { if ( id >= 0 ) close( id ); }
    LatticeH5(LatticeH5 const &) = delete;
    LatticeH5 &operator=(LatticeH5 const &) = delete;
};

// the segments of a snapshot (one file, or its '%i' files), with the first file's header; false: not HDF5
bool latticeSegments(std::string const &name, User_options const &u, Gadget_header &first, std::vector<LatticeSegment> &out)
{
    Gadget_header h;
    bool const single = bfs::exists( name );
    std::string const file0 = single ? name : h.filename( name, 0 );
    if ( H5Fis_hdf5( file0.c_str() ) <= 0 ) return false;
    HDF5_readGadgetHeader( file0, &first );
    int const nf = single ? 1 : first.num_files;
    for (int i = 0; i < nf; ++i)
    {
        std::string const file = single ? name : h.filename( name, i );
        Gadget_header fh;
        HDF5_readGadgetHeader( file, &fh );
        H5File *f = HDF5_openReadOnly( file, "snapshot file" );
        bool const swift = HDF5_isSwift( f );
        delete f;
        for (int t = 0; t < 6; ++t)
        {
            if ( not u.readParticleSpecies[t] or fh.npart[t] <= 0 ) continue;
            LatticeSegment s;
            s.file = file;
            s.group = "/PartType" + std::to_string( t );
            s.rows = hsize_t( fh.npart[t] );
            s.mass = fh.mass[t];
            s.swift = swift;
            s.time = fh.time;
            out.push_back( s );
        }
    }
    return true;
}

// rows of one dataset, any type HDF5 converts to T; the float32 and unsigned types on file as they are
template <typename T>
void latticeRows(hid_t const ds, hsize_t const lo, hsize_t const m, hid_t const mem, std::vector<T> &out, size_t const cols,
                 LatticeSegment const &s, char const *name)
{
    out.resize( size_t( m ) * cols );
    if ( not h5rows::read( ds, lo, m, mem, out.data() ) )
    {
        std::string const why = hdf5filters::missing( ds );   // a compression this build has no filter for
        throwError( "HDF5 could not read '" + s.group + "/" + name + "' of '" + s.file + "' (" + ( why.empty() ? "cut short or damaged?" : why ) + ")." );
    }
}

// the site (in spacings) of an ID offset with T^3 tiles of m^3 (readInputData, '--ps-lattice-tiles')
inline void latticeSiteOf(uint64_t const s, uint64_t const T, uint64_t const m, uint64_t idx[3])
{
    uint64_t const m3 = m * m * m, tile = s / m3, g = s % m3;
    idx[0] = tile / ( T * T ) * m + g / ( m * m );
    idx[1] = ( tile / T ) % T * m + ( g / m ) % m;
    idx[2] = tile % T * m + g % m;
}

} // namespace

// True: 'userOptions' holds the box, the mean density, the particle count (psPresetN) and the particles on their sites
// (psLatticeSites; left empty for '--auto-tune-report', which reads the header alone). False: nothing was changed, and
// the general reader takes the run. LAMINA_LATTICE_DIRECT=0 turns it off.
bool readLatticeSites(User_options *userOptions)
{
    User_options &u = *userOptions;
    if ( u.psElements == "delaunay" or not u.psLatticeIds or not u.periodic or u.inputFileType != 105 or u.regionOn
         or u.poisson != 0 or u.randomSample >= Real(0.) or u.transformToRedshiftSpaceOn or u.interlace or u.redshiftConeOn
         or not u.scalarDataset.empty() or Env::integer( "LAMINA_LATTICE_DIRECT", 1 ) == 0 )
        return false;
    if ( not u.readParticleData[0] or not u.readParticleData[2] ) return false;
    for (size_t i = 3; i < u.readParticleData.size(); ++i)
        if ( u.readParticleData[i] ) return false;

    bool wide = false;   // float64 positions in any file: the displacements in double
    Gadget_header header;
    std::vector<LatticeSegment> segs;
    if ( not latticeSegments( u.inputFilename, u, header, segs ) or segs.empty() ) return false;
    // initial conditions in Gadget's binary format (Quijote, CAMELS) are the general reader's
    if ( not u.lagrangianInputFilename.empty() )
    {
        std::string const lag0 = bfs::exists( u.lagrangianInputFilename ) ? u.lagrangianInputFilename : header.filename( u.lagrangianInputFilename, 0 );
        if ( gadgetbin::format_of( lag0 ) != 0 ) return false;
    }
    // a snapshot with initial positions of its own is the general reader's (it compares every one with its site)
    for (auto const &s : segs)
    {
        LatticeH5 f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
        if ( f.id < 0 or H5Lexists( f.id, s.group.c_str(), H5P_DEFAULT ) <= 0
             or H5Lexists( f.id, ( s.group + "/InitialCoordinates" ).c_str(), H5P_DEFAULT ) > 0 ) return false;
        for (char const *d : { "Coordinates", "Velocities", "ParticleIDs" })
            if ( H5Lexists( f.id, ( s.group + "/" + d ).c_str(), H5P_DEFAULT ) <= 0 ) return false;
        H5File file( s.file.c_str(), H5F_ACC_RDONLY );
        Group g = file.openGroup( s.group );
        wide = wide or g.openDataSet( "Coordinates" ).getDataType().getSize() > sizeof(float);
        HDF5_checkParticleDataset( g.openDataSet( "Coordinates" ), s.group.c_str(), "Coordinates", (long long)s.rows, NO_DIM, s.file.c_str() );
        HDF5_checkParticleDataset( g.openDataSet( "Velocities" ), s.group.c_str(), "Velocities", (long long)s.rows, NO_DIM, s.file.c_str() );
        HDF5_checkParticleDataset( g.openDataSet( "ParticleIDs" ), s.group.c_str(), "ParticleIDs", (long long)s.rows, 0, s.file.c_str() );
        for (char const *d : { "Coordinates", "Velocities", "ParticleIDs" })
        {
            std::string const why = hdf5filters::missing( g.openDataSet( d ).getId() );
            if ( not why.empty() ) throwError( "HDF5 cannot read '" + s.group + "/" + d + "' of '" + s.file + "': " + why + "." );
        }
    }

    MESSAGE::Message message( u.verboseLevel );
    auto const t0 = std::chrono::steady_clock::now();
    size_t N = 0;
    for (auto const &s : segs) N += size_t( s.rows );
    size_t const n = size_t( std::llround( std::cbrt( double( N ) ) ) );
    if ( n * n * n != N )
        throwError( "'--ps-lattice-ids': ", N, " particles is no cube of an integer." );
    gadgetHeaderDefaults( &header, userOptions, message );
    if ( u.MpcValue != Real(1.) )
        for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;
    u.psPresetN = N;
    u.psSiteBytes = wide ? 36. : 24.;
    u.psParticlesDeferred = true;

    // the mean density, as the general reader's particles give it (averageDensity, subpartition.h)
    size_t const kRows = size_t( 1 ) << 24;   // rows a block (0.5 GB for the three arrays)
    if ( u.averageDensity < Real(0.) )
    {
        double total = 0.;
        for (auto const &s : segs)
        {
            if ( not u.readParticleData[1] ) { total += double( s.rows ); continue; }
            if ( s.mass != 0. or u.autoTuneReport ) { total += double( Real( s.mass != 0. ? s.mass : 1. ) ) * double( s.rows ); continue; }
            LatticeH5 f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
            std::string const name = H5Lexists( f.id, ( s.group + "/Mass" ).c_str(), H5P_DEFAULT ) > 0 ? "Mass" : "Masses";
            if ( H5Lexists( f.id, ( s.group + "/" + name ).c_str(), H5P_DEFAULT ) <= 0 )
                throwError( "The header gives no common mass for '" + s.group + "' (MassTable = 0), but neither a 'Mass' nor a "
                            "'Masses' dataset exists there." );
            LatticeH5 d( H5Dopen2( f.id, ( s.group + "/" + name ).c_str(), H5P_DEFAULT ), H5Dclose );
            std::vector<float> w;
            for (hsize_t lo = 0; lo < s.rows; lo += kRows)
            {
                hsize_t const m = std::min<hsize_t>( kRows, s.rows - lo );
                latticeRows( d.id, lo, m, H5T_NATIVE_FLOAT, w, 1, s, name.c_str() );
                for (float const x : w) total += double( x );
            }
        }
        double volume = 1.;
        for (int d = 0; d < NO_DIM; ++d) volume *= double( u.boxCoordinates.coords[2*d+1] ) - double( u.boxCoordinates.coords[2*d] );
        u.averageDensity = Real( total / double( u.boxCoordinates.volume() ) );
        u.averageDensityExact = volume > 0. and total > 0. ? total / volume : -1.;
        message << "Average density in the box: " << u.averageDensity << "\n" << MESSAGE::Flush;
    }
    if ( u.autoTuneReport ) return true;

    message << "Reading " << MESSAGE::cMagenta() << N << MESSAGE::cReset() << " particles from '" << MESSAGE::cBlue() << u.inputFilename
            << MESSAGE::cReset() << "' (" << segs.size() << " block" << ( segs.size() > 1 ? "s" : "" )
            << ") straight onto their lattice sites...\n" << MESSAGE::Flush;

    // the IDs' range, and whether they run in the file's order
    uint64_t minID = ~uint64_t( 0 ), maxID = 0;
    bool ordered = true;
    {
        std::vector<uint64_t> ids;
        uint64_t firstID = 0;
        size_t at = 0;
        for (auto const &s : segs)
        {
            LatticeH5 f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
            LatticeH5 d( H5Dopen2( f.id, ( s.group + "/ParticleIDs" ).c_str(), H5P_DEFAULT ), H5Dclose );
            for (hsize_t lo = 0; lo < s.rows; lo += kRows)
            {
                hsize_t const m = std::min<hsize_t>( kRows, s.rows - lo );
                latticeRows( d.id, lo, m, H5T_NATIVE_UINT64, ids, 1, s, "ParticleIDs" );
                if ( at == 0 ) firstID = ids[0];
                uint64_t a = minID, b = maxID;
                bool same = true;
                #pragma omp parallel for schedule(static) reduction(min:a) reduction(max:b) reduction(&&:same)
                for (long i = 0; i < long( m ); ++i)
                {
                    uint64_t const id = ids[size_t( i )];
                    a = std::min( a, id ); b = std::max( b, id );
                    same = same && id == firstID + at + uint64_t( i );
                }
                minID = a; maxID = b; ordered = ordered and same;
                at += size_t( m );
            }
        }
    }
    if ( maxID - minID + 1 != N )
        throwError( "'--ps-lattice-ids': the IDs run from ", minID, " to ", maxID, ", not over N consecutive values." );

    double lo3[3], L3[3];
    for (int d = 0; d < 3; ++d)
    {
        lo3[d] = double( u.boxCoordinates[2*d] );
        L3[d] = double( u.boxCoordinates[2*d+1] ) - lo3[d];
    }
    double const unit = double( PosReal( u.MpcValue ) );

    // the initial positions against the sites, on a sample; it also picks the tiling of '--ps-lattice-tiles auto'
    uint64_t T = uint64_t( u.psLatticeTiles );
    std::string icLine;
    if ( not u.lagrangianInputFilename.empty() )
    {
        Gadget_header lagHeader;
        std::vector<LatticeSegment> lag;
        if ( not latticeSegments( u.lagrangianInputFilename, u, lagHeader, lag ) )
            throwError( "The initial conditions '" + u.lagrangianInputFilename + "' (--ps-lagrangian-input) are no HDF5 file." );
        size_t nLag = 0;
        for (auto const &s : lag) nLag += size_t( s.rows );
        if ( nLag != N )
            throwError( "Particle count mismatch: main file has ", N, " particles, Lagrangian file has ", nLag, "." );
        size_t const kBlock = size_t( 1 ) << 16, kBlocks = 64;
        bool const all = N <= kBlock * kBlocks;
        std::vector<float> x;
        std::vector<uint64_t> id;
        std::vector<float> xb;
        std::vector<uint64_t> ib;
        size_t at = 0;
        for (auto const &s : lag)
        {
            LatticeH5 f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
            LatticeH5 dx( f.id < 0 ? -1 : H5Dopen2( f.id, ( s.group + "/Coordinates" ).c_str(), H5P_DEFAULT ), H5Dclose );
            LatticeH5 di( f.id < 0 ? -1 : H5Dopen2( f.id, ( s.group + "/ParticleIDs" ).c_str(), H5P_DEFAULT ), H5Dclose );
            if ( dx.id < 0 or di.id < 0 )
                throwError( "No 'Coordinates' or 'ParticleIDs' in '" + s.group + "' of the initial conditions '" + s.file + "'." );
            auto take = [&]( hsize_t const lo, hsize_t const m )
            {
                latticeRows( dx.id, lo, m, H5T_NATIVE_FLOAT, xb, 3, s, "Coordinates" );
                latticeRows( di.id, lo, m, H5T_NATIVE_UINT64, ib, 1, s, "ParticleIDs" );
                x.insert( x.end(), xb.begin(), xb.end() );
                id.insert( id.end(), ib.begin(), ib.end() );
            };
            if ( all ) take( 0, s.rows );
            else
                for (size_t b = 0; b < kBlocks; ++b)
                {
                    size_t const a0 = std::max( at, b * ( N / kBlocks ) ), a1 = std::min( at + size_t( s.rows ), b * ( N / kBlocks ) + kBlock );
                    if ( a0 < a1 ) take( a0 - at, a1 - a0 );
                }
            at += size_t( s.rows );
        }
        checkFinitePositions( x.data(), id.size(), "Lagrangian (initial) position", u.lagrangianInputFilename );
        size_t const S = id.size();
        for (size_t p = 0; p < S; ++p)
            if ( id[p] < minID or id[p] > maxID )
                throwError( "Particle ID " + std::to_string( id[p] ) + " of the Lagrangian file is not in the main file, whose IDs run from "
                            + std::to_string( minID ) + " to " + std::to_string( maxID ) + "." );
        // a particle's offset from its site along axis d, in spacings
        auto offset = [&]( size_t const p, uint64_t const idx[3], int const d ) -> double
        {
            double dd = double( Real( x[3*p + size_t(d)] ) / u.MpcValue ) - ( lo3[d] + double( idx[d] ) * L3[d] / double( n ) );
            dd -= L3[d] * std::round( dd / L3[d] );
            return dd * double( n ) / L3[d];
        };
        if ( T == 0 )
        {   // the divisor of n whose sites lie closest to the initial positions, on about 100,000 particles
            size_t const step = std::max<size_t>( 1, S / 100000 );
            double best = -1.;
            for (uint64_t t = 1; t <= n; ++t)
            {
                if ( n % t ) continue;
                double sum[3] = {}, sum2[3] = {}, var = 0.;   // about the mean offset per axis (a shifted lattice is fine)
                size_t cnt = 0;
                for (size_t p = 0; p < S; p += step, ++cnt)
                {
                    uint64_t idx[3];
                    latticeSiteOf( id[p] - minID, t, n / t, idx );
                    for (int d = 0; d < 3; ++d) { double const o = offset( p, idx, d ); sum[d] += o; sum2[d] += o * o; }
                }
                for (int d = 0; d < 3; ++d) var += sum2[d] / double( cnt ) - ( sum[d] / double( cnt ) ) * ( sum[d] / double( cnt ) );
                double const rms = std::sqrt( std::max( 0., var ) / 3. );
                if ( best < 0. or rms < best ) best = rms, T = t;
            }
            message << "\t '--ps-lattice-tiles auto': " << T << "^3 tile" << ( T > 1 ? "s" : "" ) << " (initial positions "
                    << best << " spacings rms from those sites)\n" << MESSAGE::Flush;
        }
        if ( n % T == 0 )
        {
            double worst = 0., sum2 = 0.;
            #pragma omp parallel for schedule(static) reduction(max:worst) reduction(+:sum2)
            for (long p = 0; p < long( S ); ++p)
            {
                uint64_t idx[3];
                latticeSiteOf( id[size_t( p )] - minID, T, n / T, idx );
                for (int d = 0; d < 3; ++d) { double const o = std::fabs( offset( size_t( p ), idx, d ) ); worst = std::max( worst, o ); sum2 += o * o; }
            }
            double const rms = std::sqrt( sum2 / ( 3. * double( S ) ) );
            std::ostringstream line;
            line << "; the initial positions" << ( all ? "" : " of " + std::to_string( S ) + " of them" ) << " lie " << rms
                 << " spacings (rms per axis) and at most " << worst << " from them";
            icLine = line.str();
            if ( rms > 0.05 * double( n ) )
                throwError( "'--ps-lattice-ids': the initial positions are not ordered by ID on the lattice (IDs numbered tile by "
                            "tile need '--ps-lattice-tiles', or 'auto' to find it)." );
        }
    }
    else if ( T == 0 )
        throwError( "'--ps-lattice-tiles auto' needs the initial positions ('--ps-lagrangian-input' or the snapshot's "
                    "'InitialCoordinates') to choose the tiling." );
    uint64_t const mT = n / T;
    if ( mT * T != n )
        throwError( "'--ps-lattice-tiles ", T, "' does not divide the ", n, "^3 lattice." );
    message << "\t Lagrangian positions: lattice sites from the ParticleIDs (" << n << "^3, IDs " << minID << ".." << maxID;
    if ( T > 1 ) message << ", " << T << "^3 tiles of " << mT << "^3";
    message << ")" << icLine << "\n" << MESSAGE::Flush;

    // the particles, a block of rows at a time
    auto sites = std::make_shared<PSLatticeSites>();
    sites->N = N;
    sites->unit = unit;
    if ( wide ) sites->disp.resize( 3 * N );
    else        sites->pos.resize( 3 * N );
    sites->vel.resize( 3 * N );
    std::vector<uint64_t> seen( ordered ? 0 : N / 64 + 1, 0 );
    bool const plain = ordered and T == 1;       // the file's order is the sites': no buffer between
    std::vector<float> xb, vb;
    std::vector<double> xd;
    std::vector<uint64_t> ids;
    size_t at = 0;
    long long bad = 0, dup = 0;
    for (auto const &s : segs)
    {
        LatticeH5 f( H5Fopen( s.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
        LatticeH5 dx( H5Dopen2( f.id, ( s.group + "/Coordinates" ).c_str(), H5P_DEFAULT ), H5Dclose );
        LatticeH5 dv( H5Dopen2( f.id, ( s.group + "/Velocities" ).c_str(), H5P_DEFAULT ), H5Dclose );
        LatticeH5 di( H5Dopen2( f.id, ( s.group + "/ParticleIDs" ).c_str(), H5P_DEFAULT ), H5Dclose );
        // SWIFT's velocities are peculiar: into Gadget's convention, as the general reader
        float const vf = s.swift and s.time > 0. ? float( 1. / std::sqrt( s.time ) ) : 1.f;
        for (hsize_t lo = 0; lo < s.rows; lo += kRows)
        {
            hsize_t const m = std::min<hsize_t>( kRows, s.rows - lo );
            if ( not ordered ) latticeRows( di.id, lo, m, H5T_NATIVE_UINT64, ids, 1, s, "ParticleIDs" );
            float *const px = plain and not wide ? sites->pos.data() + 3 * at : nullptr;
            float *const pv = plain ? sites->vel.data() + 3 * at : nullptr;
            bool ok = true;
            if ( wide ) latticeRows( dx.id, lo, m, H5T_NATIVE_DOUBLE, xd, 3, s, "Coordinates" );
            else if ( px ) ok = h5rows::read( dx.id, lo, m, H5T_NATIVE_FLOAT, px );
            else latticeRows( dx.id, lo, m, H5T_NATIVE_FLOAT, xb, 3, s, "Coordinates" );
            if ( pv ) ok = h5rows::read( dv.id, lo, m, H5T_NATIVE_FLOAT, pv ) and ok;
            else latticeRows( dv.id, lo, m, H5T_NATIVE_FLOAT, vb, 3, s, "Velocities" );
            if ( not ok )
                throwError( "HDF5 could not read the positions or velocities in '" + s.group + "' of '" + s.file + "' (cut short or "
                            "damaged?)." );
            #pragma omp parallel for schedule(static) reduction(+:bad) reduction(+:dup)
            for (long ii = 0; ii < long( m ); ++ii)
            {
                size_t const i = size_t( ii );
                uint64_t const id = ordered ? uint64_t( at + i ) : ids[i] - minID;
                uint64_t idx[3] = { 0, 0, 0 };
                size_t q = size_t( id );
                if ( T > 1 or wide )
                {
                    latticeSiteOf( id, T, mT, idx );
                    q = ( size_t( idx[0] ) * n + size_t( idx[1] ) ) * n + size_t( idx[2] );
                }
                if ( not ordered )
                {
                    uint64_t const bit = uint64_t( 1 ) << ( q & 63 );
                    if ( __atomic_fetch_or( &seen[q >> 6], bit, __ATOMIC_RELAXED ) & bit ) { ++dup; continue; }
                }
                for (int d = 0; d < 3; ++d)
                {
                    if ( wide )
                    {
                        double const x = xd[3*i + size_t(d)];
                        if ( not std::isfinite( x ) ) ++bad;
                        double dd = x / unit - ( lo3[d] + double( idx[d] ) * ( L3[d] / double( n ) ) );
                        dd -= L3[d] * std::round( dd / L3[d] );
                        sites->disp[3*q + size_t(d)] = dd;
                    }
                    else
                    {
                        float const x = px ? px[3*i + size_t(d)] : xb[3*i + size_t(d)];
                        if ( not std::isfinite( x ) ) ++bad;
                        if ( not px ) sites->pos[3*q + size_t(d)] = x;
                    }
                    float &v = sites->vel[3*q + size_t(d)];
                    if ( not pv ) v = vb[3*i + size_t(d)];
                    if ( vf != 1.f ) v *= vf;
                }
            }
            at += size_t( m );
        }
    }
    if ( bad > 0 )
        throwError( std::to_string( bad ) + " position coordinate(s) of " + std::to_string( N ) + " particles are not finite (NaN or "
                    "infinite) in '" + u.inputFilename + "': the file is damaged (an interrupted download? fetch it again) or the "
                    "dataset is not positions." );
    if ( dup > 0 )
        throwError( "'--ps-lattice-ids': ", dup, " of the particles repeat an ID another one has: the snapshot is no lattice's." );
    u.psLatticeSites = sites;
    message << "\t " << N << " particles on their sites in "
            << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s ("
            << double( 3 * N * ( ( wide ? sizeof(double) : sizeof(float) ) + sizeof(float) ) ) / 1e9 << " GB"
            << ( ordered ? ", the file in the lattice's order" : "" ) << ")\n" << MESSAGE::Flush;
    return true;
}

#else

// (only the 3-D PS-DTFE program reads a lattice's sites)
bool readLatticeSites(User_options *) { return false; }

#endif
