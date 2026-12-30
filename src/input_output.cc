/*
 *  Copyright (c) 2011       Marius Cautun
 *
 *                           Kapteyn Astronomical Institute
 *                           University of Groningen, the Netherlands
 *
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

/* Reads particle data and writes result fields, dispatching to a format-specific reader/writer by file-type code. */

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
#include <string>
#include <boost/filesystem.hpp>
namespace bfs=boost::filesystem;

#include "define.h"
#include "gadget_binary.h"
#ifdef HDF5
#include "hdf5_filters.h"
#endif
#include "particle_data.h"
#include "quantities.h"
#include "user_options.h"
#include "interpolations.h"
#include "message.h"
#include "ps_point_eval.h"
#include "output_plan.h"
#include "output_planes.h"
#include "field_table.h"
#include "cell_stream_maps.h"
#include "env_knobs.h"
#include "particle_passes.h"
#include "thread_count.h"
#include <chrono>

// the field table (src/field_table.h) holds every grid's file and values a cell for lamina, Python and the app; the
// output plan below reads it, and these hold it to the writer's own counts in every build (2D, NO_SCALARS)
static_assert( fieldtable::comps( "density", fieldtable::kGrid, NO_DIM ) == 1, "field table: density" );
static_assert( fieldtable::comps( "velocity", fieldtable::kGrid, NO_DIM ) == int(noVelComp), "field table: velocity" );
static_assert( fieldtable::comps( "gradient", fieldtable::kGrid, NO_DIM ) == int(noGradComp), "field table: gradient" );
static_assert( fieldtable::comps( "divergence", fieldtable::kGrid, NO_DIM ) == 1, "field table: divergence" );
static_assert( fieldtable::comps( "shear", fieldtable::kGrid, NO_DIM ) == int(noShearComp), "field table: shear" );
static_assert( fieldtable::comps( "vorticity", fieldtable::kGrid, NO_DIM ) == int(noVortComp), "field table: vorticity" );
static_assert( fieldtable::comps( "dispersion_tensor", fieldtable::kGrid, NO_DIM ) == int(noDispComp),
               "field table: dispersion tensor" );
static_assert( fieldtable::comps( "gradient_streams", fieldtable::kGrid, NO_DIM ) == int(noGradComp), "field table" );
static_assert( fieldtable::comps( "shear_streams", fieldtable::kGrid, NO_DIM ) == int(noShearComp), "field table" );
static_assert( fieldtable::comps( "vorticity_streams", fieldtable::kGrid, NO_DIM ) == int(noVortComp), "field table" );
static_assert( fieldtable::comps( "scalar", fieldtable::kAux, NO_DIM ) * NO_SCALARS == int(noScalarComp),
               "field table: scalar" );
static_assert( fieldtable::comps( "scalar_gradient", fieldtable::kAux, NO_DIM ) * NO_SCALARS == int(noScalarGradComp),
               "field table: scalar gradient" );
static_assert( fieldtable::comps( "momentum", fieldtable::kExtra, NO_DIM ) == int(noVelComp), "field table: momentum" );
static_assert( fieldtable::comps( "density_gradient", fieldtable::kExtra, NO_DIM ) == NO_DIM,
               "field table: density gradient" );
static_assert( fieldtable::comps( "velocity_rho", fieldtable::kGrid, NO_DIM ) == int(noVelComp), "field table: velocity_rho" );
static_assert( fieldtable::comps( "shear_rho", fieldtable::kGrid, NO_DIM ) == int(noShearComp), "field table: shear_rho" );
static_assert( fieldtable::comps( "vorticity_rho", fieldtable::kGrid, NO_DIM ) == int(noVortComp), "field table: vorticity_rho" );
// the per-stream maps' files (cell_stream_maps.h writes them; the output plan lists them through the table's rows)
static_assert( fieldtable::same( fieldtable::find( "cell_streams", fieldtable::kAux )->suffix, cellstreammaps::kSuffixes[0] )
               and fieldtable::same( fieldtable::find( "cell_streams_major", fieldtable::kAux )->suffix, cellstreammaps::kSuffixes[1] )
               and fieldtable::same( fieldtable::find( "stream1_density", fieldtable::kAux )->suffix, cellstreammaps::kSuffixes[2] )
               and fieldtable::same( fieldtable::find( "stream2_density", fieldtable::kAux )->suffix, cellstreammaps::kSuffixes[3] )
               and fieldtable::same( fieldtable::find( "stream1_share", fieldtable::kAux )->suffix, cellstreammaps::kSuffixes[4] ),
               "field table: the per-stream maps (src/cell_stream_maps.h)" );


#include "io/input_output.h"
#include "io/gadget_reader_header.cc"
#include "io/gadget_reader_binary.cc"
#include "io/gadget_reader_HDF5.cc"
#include "io/binary_io.cc"
#include "io/text_io.cc"
#include "io/density_file_io.cc"



void openInputBinaryFile(std::fstream & inputFile,
                         std::string & fileName);
std::string openOutputBinaryFile(std::fstream & outputFile,
                                 std::string & fileName);
void openInputTextFile(std::fstream & inputFile,
                       std::string & fileName);
std::string openOutputTextFile(std::fstream & outputFile,
                               std::string const & fileName);





// Functions for reading the input data

typedef void (*FunctionReadInputData)(std::string, Read_data<Real> *, User_options *);

// Pick the reader function for the given 'inputFileType'.
FunctionReadInputData chooseInputDataReadFunction(int const inputFileType)
{
    // every reader fills Real buffers, so all of them work in a DOUBLE build too
    if ( inputFileType==101 )
        return &readGadgetFile;    // single/multiple Gadget snapshot, type 1 or 2
#ifdef HDF5
    else if ( inputFileType==105 )
        return &HDF5_readGadgetFile;        // HDF5 Gadget snapshot
    else if ( inputFileType==106 )
        return &HDF5_readGadgetFile_HI;     // HI data from HDF5 Gadget snapshot
#endif
    else if ( inputFileType==111 )
        return &readTextFile;               // text file
    else if ( inputFileType==112 )
        return &readTextFile_positions;     // text file, positions only
    else if ( inputFileType==121 )
        return &readBinaryFile;             // custom binary reader
    else if ( inputFileType==122 )
        return &readBinaryFile_StructuredData;  // structured-data binary reader
    else
        throwError( "Unknown value for the 'inputFileType' argument in function 'chooseInputDataReadFunction'. The program could not recognize the input data file type." );
    
    return NULL;
}





// The quickstart footgun: the default input type is 105 (Gadget HDF5), but a plain binary Gadget snapshot (type 101) is not
// HDF5, so the HDF5 open would die with an opaque exception. A binary Gadget file starts with a Fortran record marker (256
// for type 1, 8 for type 2, either endianness), an HDF5 file never does. Redirect exactly that case to the binary Gadget
// reader; anything else keeps the requested type. A snapshot in several files ('snap_004.%i') is known by its first one.
static int sniffGadgetBinaryInput(std::string const &filename, int const inputFileType,
                                  int const verboseLevel)
{
    if ( inputFileType != 105 )
        return inputFileType;
    std::string const file = bfs::exists( filename ) ? filename : Gadget_header().filename( filename, 0, false );
    if ( gadgetbin::format_of( file ) == 0 )
        return inputFileType;   // (also a missing file: the HDF5 reader says so)
    MESSAGE::Message message( verboseLevel );
    message << MESSAGE::cYellow() << "NOTE: '" << file << "' is not an HDF5 file but "
            "starts with a Gadget record marker; reading it as a binary Gadget snapshot "
            "(--input-format 101). Pass '--input-format' explicitly to override." << MESSAGE::cReset()
            << "\n" << MESSAGE::Flush;
    return 101;
}


#ifdef PHASE_SPACE
// The initial positions and IDs of one file of '--ps-lagrangian-input' (binary Gadget or HDF5), the requested species one
// after the other: appended to 'coords' (NO_DIM a particle) and 'ids' at 'offset', which moves on. With 'coords' null only
// the particles are counted. Returns the files the snapshot is in, as this one's header says.
static int readLagrangianFile(std::string const &file, User_options const &userOptions, float *coords, uint64_t *ids, size_t *offset)
{
    if ( gadgetbin::format_of( file ) != 0 )
    {
        gadgetbin::Reader in = openGadgetBinary( file );
        if ( coords )
        {
            if ( not hasGadgetBlock( in, gadgetbin::Reader::Ids ) )
                throwError( "The initial-conditions file '" + file + "' holds no particle IDs to match the particles by." );
            readGadgetBlock( in, gadgetbin::Reader::Positions, userOptions.readParticleSpecies, NO_DIM, coords + *offset * NO_DIM );
            readGadgetBlock( in, gadgetbin::Reader::Ids, userOptions.readParticleSpecies, 1, ids + *offset );
        }
        for (int type=0; type<6; ++type)
            if ( userOptions.readParticleSpecies[type] ) *offset += in.header().npart[type];
        return in.header().num_files;
    }
#ifdef HDF5
    Gadget_header header;
    HDF5_readGadgetHeader( file, &header );
    H5::H5File in( file.c_str(), H5F_ACC_RDONLY );
    for (int type = 0; type < 6; ++type)
    {
        if ( not userOptions.readParticleSpecies[type] or header.npart[type] <= 0 ) continue;
        if ( coords )
        {
            char buf[500];
            snprintf( buf, sizeof(buf), "/PartType%d", type );
            H5::Group group = in.openGroup( buf );
            // the shapes, before reading into buffers sized N*NO_DIM / N (gadget_reader_HDF5.cc)
            // ('LatticeCoordinates': the undisplaced sites, which 'lamina zoom' writes beside its perturbed positions)
            char const * const sites = H5Lexists( group.getId(), "LatticeCoordinates", H5P_DEFAULT ) > 0 ? "LatticeCoordinates" : "Coordinates";
            H5::DataSet coordDS = group.openDataSet( sites );
            HDF5_checkParticleDataset( coordDS, buf, sites, header.npart[type], NO_DIM, file.c_str() );
            HDF5_readDataset( coordDS, coords + *offset * NO_DIM, H5::PredType::NATIVE_FLOAT, file );
            H5::DataSet idDS = group.openDataSet( "ParticleIDs" );
            HDF5_checkParticleDataset( idDS, buf, "ParticleIDs", header.npart[type], 0, file.c_str() );
            HDF5_readDataset( idDS, ids + *offset, H5::PredType::NATIVE_UINT64, file );
        }
        *offset += header.npart[type];
    }
    return header.num_files;
#else
    throwError( "'" + file + "' is no binary Gadget snapshot, and reading an HDF5 one needs HDF5 support. Please compile with -DHDF5." );
    return 0;
#endif
}
#endif


// A position that is not finite (NaN or infinite: a damaged file, or a dataset of another kind) would leave the
// triangulation spinning: such a run ends here with an error that names the file and counts them.
static void nonFinitePositions(long long const bad, size_t const n, std::string const &what, std::string const &file)
{
    if ( bad > 0 )
        throwError( std::to_string( bad ) + " " + what + " coordinate(s) of " + std::to_string( n ) + " particles are not "
                    "finite (NaN or infinite) in '" + file + "': the file is damaged (an interrupted download? fetch it "
                    "again) or the dataset is not positions." );
}
template <class T>
static void checkFinitePositions(T const *x, size_t const n, std::string const &what, std::string const &file)
{
    long long bad = 0;
    std::ptrdiff_t const m = std::ptrdiff_t( n ) * NO_DIM;
    #pragma omp parallel for reduction(+:bad) schedule(static)
    for (std::ptrdiff_t i = 0; i < m; ++i)
        bad += std::isfinite( x[i] ) ? 0 : 1;
    nonFinitePositions( bad, n, what, file );
}


#ifdef PHASE_SPACE
// PS-DTFE without 'InitialCoordinates' in the snapshot: ends the run unless '--ps-lagrangian-input' names the IC file.
static void noInitialPositions(User_options const &u)
{
    if ( u.lagrangianInputFilename.empty() )
        throwError( "PS-DTFE requires Lagrangian (initial condition) positions. The main input file does not contain an 'InitialCoordinates' dataset. Specify an IC snapshot using '--ps-lagrangian-input'." );
}
#endif


#include "io/snapshot_rows.cc"     // a snapshot's particles by blocks of rows, and an IC file's positions by ID
#include "io/snapshot_stream.cc"   // readSnapshotStraight: an HDF5 snapshot straight into the particle list
#include "io/lattice_sites.cc"     // readLatticeSites: a lattice run's particles straight onto their sites
#include "io/smooth_sites.cc"      // readSmoothSites: the smooth sheet through the particles, on a lattice's sites
#include "io/particle_store.cc"    // psOpenParticleStore: a partitioned run's particles kept on disk by partition
#include "io/std_particle_store.cc"   // stdOpenParticleStore: standard DTFE's, by layers of the box for its sweep


void planInputHeader(User_options *userOptions)
{
    User_options &u = *userOptions;
#ifdef HDF5
    if ( u.poisson == 0 and sniffGadgetBinaryInput( u.inputFilename, u.inputFileType, u.verboseLevel ) == 105 )
    {
        Gadget_header header;
        size_t N = 0;
        HDF5_gadgetCounts( u.inputFilename, userOptions, &header, &N );
        HDF5_checkGadgetSelection( userOptions, N );
        if ( u.MpcValue != Real(1.) )
            for (size_t i = 0; i < u.boxCoordinates.size(); ++i) u.boxCoordinates[i] /= u.MpcValue;
        if ( u.randomSample >= Real(0.) ) N = size_t( double( N ) * double( u.randomSample ) );
        if ( u.averageDensity < Real(0.) ) u.averageDensity = Real(1.);   // (not the plan's)
        u.psPresetN = N;
        u.tunePlanOnly = true;
        return;
    }
#endif
    throwError( "'--auto-tune-plan' needs an HDF5 snapshot ('--input-format 105'): '--auto-tune-report' reads the particles." );
}


// Read the particle data used for the DTFE computation.
void readInputData(std::vector<Particle_data> *p,
                   std::vector<Sample_point> *samplingCoordinates,
                   User_options *userOptions)
{
    if ( userOptions->poisson != 0 )        // random particles instead of a snapshot's
        return randomParticles( p, userOptions );
    std::string filename = userOptions->inputFilename;
    Read_data<Real> readData; // stores the data read from the input file


    int const inputFileType = sniffGadgetBinaryInput( filename, userOptions->inputFileType,
                                                      userOptions->verboseLevel );
#ifdef PHASE_SPACE
    // the match by 'ParticleIDs' needs the IDs, which only the Gadget readers fill (the type as read, after the
    // binary Gadget file's redirect above)
    if ( inputFileType != 105 and inputFileType != 101 and not userOptions->lagrangianInputFilename.empty() )
        throwError( "'--ps-lagrangian-input' needs a Gadget snapshot, HDF5 or binary ('--input-format 105' or '101'): only ",
                    "those readers give the particle IDs the Lagrangian positions are matched by." );
#endif
#ifdef HDF5
    if ( inputFileType == 105 and readSnapshotStraight( p, userOptions ) ) return;
#endif
    FunctionReadInputData functionReadInputData = chooseInputDataReadFunction( inputFileType );
    (*functionReadInputData)( filename, &readData, userOptions );
    checkFinitePositions( readData.position(), readData.noParticles(), "position", filename );


    // MpcValue is the conversion factor from input-file units to Mpc; rescale only if != 1
    if ( userOptions->MpcValue!=Real(1.) )
    {
        for (size_t i=0; i<userOptions->boxCoordinates.size(); ++i)
            userOptions->boxCoordinates[i] /= userOptions->MpcValue;
        
        size_t noParticles = readData.noParticles();
        PosReal *positions = readData.position();
        for (size_t i=0; i<noParticles*NO_DIM; ++i)
            positions[i] /= PosReal(userOptions->MpcValue);

        // rescale any user-defined sampling points too
        if ( readData.noSamples()!=size_t(0) )
        {
            Real *sampling = readData.sampling();  // sampling coordinates
            Real *delta = readData.delta();        // sampling cell sizes
            for (size_t i=0; i<readData.noSamples()*NO_DIM; ++i)
            {
                sampling[i] /= userOptions->MpcValue;
                delta[i] /= userOptions->MpcValue;
            }
        }
    }
    
    
    // PS-DTFE needs Lagrangian (initial-condition) positions
#ifdef PHASE_SPACE
    // already read from the main file's InitialCoordinates dataset: just rescale
    if ( readData._lagrangianPositionPopulated and userOptions->MpcValue!=Real(1.) )
    {
        size_t noParticles2 = readData.noParticles();
        Real *lagPos = readData.lagrangianPosition();
        for (size_t i=0; i<noParticles2*NO_DIM; ++i)
            lagPos[i] /= userOptions->MpcValue;
    }
    userOptions->sayInitialPositions( readData._lagrangianPositionPopulated );

    // otherwise read from a separate IC file, matching by particle ID
    if ( not readData._lagrangianPositionPopulated and not ( userOptions->psLatticeIds and userOptions->lagrangianInputFilename.empty() ) )
    {
        noInitialPositions( *userOptions );

        MESSAGE::Message message( userOptions->verboseLevel );
        size_t const noParticles = readData.noParticles();

        // the file, or the first of the snapshot's files ('ics.%i')
        std::string const lagFilename = userOptions->lagrangianInputFilename;
        bool const lagSingleFile = bfs::exists( lagFilename );
        auto lagFile = [&](int i) { return lagSingleFile ? lagFilename : Gadget_header().filename( lagFilename, i ); };

        // count total particles in the Lagrangian file(s)
        size_t lagTotalParticles = 0;
        int lagNumFiles = readLagrangianFile( lagFile( 0 ), *userOptions, nullptr, nullptr, &lagTotalParticles );
        if ( lagSingleFile ) lagNumFiles = 1;
        for (int fi = 1; fi < lagNumFiles; ++fi)
            readLagrangianFile( lagFile( fi ), *userOptions, nullptr, nullptr, &lagTotalParticles );

        if (lagTotalParticles != noParticles)
            throwError( "Particle count mismatch: main file has ", noParticles, " particles, Lagrangian file has ", lagTotalParticles, "." );

        message << "\nReading Lagrangian positions from '" << MESSAGE::cBlue() << userOptions->lagrangianInputFilename
                << MESSAGE::cReset() << "' (" << MESSAGE::cMagenta() << lagTotalParticles << MESSAGE::cReset()
                << " particles, " << lagNumFiles << " file(s)) with ID matching...\n" << MESSAGE::Flush;

        std::vector<float> lagCoords(lagTotalParticles * NO_DIM);
        std::vector<uint64_t> lagIDs(lagTotalParticles);
        size_t lagOffset = 0;
        for (int fi = 0; fi < lagNumFiles; ++fi)
            readLagrangianFile( lagFile( fi ), *userOptions, lagCoords.data(), lagIDs.data(), &lagOffset );

        // match Lagrangian positions to main-file particles by ID
        Real *lagPosOut = readData.lagrangianPosition();

        // contiguous IDs (IDs = 1..N) allow O(N) direct indexing instead of a sort
        uint64_t minID = *std::min_element(lagIDs.begin(), lagIDs.end());
        uint64_t maxID = *std::max_element(lagIDs.begin(), lagIDs.end());

        if (maxID - minID + 1 == lagTotalParticles)
        {
            message << "\t ID range is contiguous (" << MESSAGE::cMagenta() << minID << ".." << maxID
                    << MESSAGE::cReset() << "), using direct indexing.\n" << MESSAGE::Flush;

            // position lookup indexed by (id - minID); handles unordered IC files
            std::vector<float> lagByID(lagTotalParticles * NO_DIM);
            for (size_t i = 0; i < lagTotalParticles; ++i)
            {
                size_t slot = lagIDs[i] - minID;
                for (int d = 0; d < NO_DIM; ++d)
                    lagByID[slot * NO_DIM + d] = lagCoords[i * NO_DIM + d];
            }
            // the raw chunk arrays are dead once the by-ID table exists; free them before the
            // matching loop (20 B/particle transient)
            std::vector<float>().swap(lagCoords);
            std::vector<uint64_t>().swap(lagIDs);

            for (size_t i = 0; i < noParticles; ++i)
            {
                uint64_t id = readData._particleIDs[i];
                if ( id < minID or id > maxID )
                    throwError( "Particle ID ", id, " from main file not found in Lagrangian file." );
                size_t slot = id - minID;
                for (int d = 0; d < NO_DIM; ++d)
                    lagPosOut[NO_DIM*i + d] = lagByID[slot * NO_DIM + d];
            }
        }
        else
        {
            // non-contiguous IDs: sort-based matching, O(N log N)
            message << "\t IDs are non-contiguous, using sort-based matching.\n" << MESSAGE::Flush;

            std::vector<size_t> lagSortIdx(lagTotalParticles);
            std::iota(lagSortIdx.begin(), lagSortIdx.end(), size_t(0));
            std::sort(lagSortIdx.begin(), lagSortIdx.end(),
                      [&lagIDs](size_t a, size_t b) { return lagIDs[a] < lagIDs[b]; });

            for (size_t i = 0; i < noParticles; ++i)
            {
                uint64_t id = readData._particleIDs[i];
                auto it = std::lower_bound(lagSortIdx.begin(), lagSortIdx.end(), id,
                            [&lagIDs](size_t idx, uint64_t val) { return lagIDs[idx] < val; });
                if (it == lagSortIdx.end() || lagIDs[*it] != id)
                    throwError( "Particle ID ", id, " from main file not found in Lagrangian file." );
                size_t lagIdx = *it;
                for (int d = 0; d < NO_DIM; ++d)
                    lagPosOut[NO_DIM*i + d] = lagCoords[lagIdx * NO_DIM + d];
            }
        }

        // rescale Lagrangian positions to Mpc
        if (userOptions->MpcValue != Real(1.))
        {
            for (size_t i = 0; i < noParticles * NO_DIM; ++i)
                lagPosOut[i] /= userOptions->MpcValue;
        }

        readData._lagrangianPositionPopulated = true;
        message << "\t " << MESSAGE::cGreen() << "Lagrangian position matching complete." << MESSAGE::cReset() << "\n" << MESSAGE::Flush;
    }

    // '--ps-lattice-ids' (with '--ps-elements'): each particle's Lagrangian position is its lattice site from its ID,
    // ID - min(ID) = (i n + j) n + k (N-GenIC's order), or tile by tile with '--ps-lattice-tiles T' (N-GenIC/2LPTic
    // tiling a small grid 'glass' T times per axis: ((ti T + tj) T + tk) m^3 + (a m + b) m + c, m = n/T, i = ti m + a);
    // no IC file needed. Initial positions already read are only
    // (the snapshot's own or '--ps-lagrangian-input') compared against the sites: their largest offset checks the ID order.
    if ( userOptions->psLatticeIds )
    {
        MESSAGE::Message message( userOptions->verboseLevel );
        size_t const N = readData.noParticles();
        if ( readData._particleIDs.size() != N or N == 0 )
            throwError( "'--ps-lattice-ids' needs the particles' IDs (a Gadget snapshot, HDF5 or binary: '--input-format 105' or '101')." );
        size_t const n = size_t( std::llround( std::cbrt( double( N ) ) ) );
        if ( n * n * n != N )
            throwError( "'--ps-lattice-ids': ", N, " particles is no cube of an integer." );
        uint64_t const minID = *std::min_element( readData._particleIDs.begin(), readData._particleIDs.end() );
        uint64_t const maxID = *std::max_element( readData._particleIDs.begin(), readData._particleIDs.end() );
        if ( maxID - minID + 1 != N )
            throwError( "'--ps-lattice-ids': the IDs run from ", minID, " to ", maxID, ", not over N consecutive values." );
        bool const hadIC = readData._lagrangianPositionPopulated;
        Real *lag = readData._lagrangianPosition._assigned ? readData.lagrangianPosition() : readData.lagrangianPosition( N );
        // the site (in spacings) of an ID offset s with T^3 tiles of m^3
        auto siteOf = []( uint64_t s, uint64_t T, uint64_t m, uint64_t idx[3] ) {
            uint64_t const m3 = m * m * m, tile = s / m3, g = s % m3;
            idx[0] = tile / ( T * T ) * m + g / ( m * m ); idx[1] = ( tile / T ) % T * m + ( g / m ) % m; idx[2] = tile % T * m + g % m;
        };
        // '--ps-lattice-tiles auto': the tiling (a divisor of n) whose sites lie closest to the initial positions, on
        // about 100,000 particles
        uint64_t T = uint64_t( userOptions->psLatticeTiles );
        if ( T == 0 )
        {
            if ( not hadIC )
                throwError( "'--ps-lattice-tiles auto' needs the initial positions ('--ps-lagrangian-input' or the snapshot's "
                            "'InitialCoordinates') to choose the tiling." );
            size_t const step = std::max<size_t>( 1, N / 100000 );
            double best = -1.;
            for (uint64_t t = 1; t <= n; ++t)
            {
                if ( n % t ) continue;
                // spread about the mean offset per axis (a lattice shifted by a constant, e.g. cell-centred, is fine)
                double sum[NO_DIM] = {}, sum2[NO_DIM] = {}; size_t cnt = 0;
                for (size_t p = 0; p < N; p += step, ++cnt)
                {
                    uint64_t idx[3]; siteOf( readData._particleIDs[p] - minID, t, n / t, idx );
                    for (int d = 0; d < NO_DIM; ++d)
                    {
                        double const lo = double( userOptions->boxCoordinates[2*d] ), L = double( userOptions->boxCoordinates[2*d+1] ) - lo;
                        double dd = double( lag[NO_DIM*p + d] ) - ( lo + double( idx[d] ) * L / double( n ) );
                        dd -= L * std::round( dd / L );
                        dd *= double( n ) / L;
                        sum[d] += dd; sum2[d] += dd * dd;
                    }
                }
                double var = 0.;
                for (int d = 0; d < NO_DIM; ++d) var += sum2[d] / double( cnt ) - ( sum[d] / double( cnt ) ) * ( sum[d] / double( cnt ) );
                double const rms = std::sqrt( std::max( 0., var ) / 3. );
                if ( best < 0. or rms < best ) best = rms, T = t;
            }
            message << "\t '--ps-lattice-tiles auto': " << T << "^3 tile" << ( T > 1 ? "s" : "" ) << " (initial positions "
                    << best << " spacings rms from those sites)\n" << MESSAGE::Flush;
        }
        uint64_t const m = n / T;
        if ( m * T != n )
            throwError( "'--ps-lattice-tiles ", T, "' does not divide the ", n, "^3 lattice." );
        double worst = 0., sum2 = 0.;
        for (size_t p = 0; p < N; ++p)
        {
            uint64_t idx[3]; siteOf( readData._particleIDs[p] - minID, T, m, idx );
            for (int d = 0; d < NO_DIM; ++d)
            {
                double const lo = double( userOptions->boxCoordinates[2*d] ), L = double( userOptions->boxCoordinates[2*d+1] ) - lo;
                double const q = lo + double( idx[d] ) * L / double( n );
                if ( hadIC )
                {
                    double dd = double( lag[NO_DIM*p + d] ) - q;
                    dd -= L * std::round( dd / L );
                    double const sp = std::fabs( dd ) * double( n ) / L;
                    worst = std::max( worst, sp );
                    sum2 += sp * sp;
                }
                lag[NO_DIM*p + d] = Real( q );
            }
        }
        readData._lagrangianPositionPopulated = true;
        message << "\t Lagrangian positions: lattice sites from the ParticleIDs (" << n << "^3, IDs " << minID << ".." << maxID;
        if ( T > 1 ) message << ", " << T << "^3 tiles of " << m << "^3";
        message << ")";
        double const rms = std::sqrt( sum2 / ( 3. * double( N ) ) );
        if ( hadIC ) message << "; the initial positions lie " << rms << " spacings (rms per axis) and at most " << worst
                             << " from them";
        message << "\n" << MESSAGE::Flush;
        // IDs in another order put the sites at random: rms ~0.29 n spacings, where a start redshift's displacement is
        // a few spacings at most
        if ( hadIC and rms > 0.05 * double( n ) )
            throwError( "'--ps-lattice-ids': the initial positions are not ordered by ID on the lattice (IDs numbered tile by "
                        "tile need '--ps-lattice-tiles', or 'auto' to find it)." );
    }

    if ( not readData._lagrangianPositionPopulated )
        throwError( "PS-DTFE mode requires Lagrangian positions but none were loaded." );
    checkFinitePositions( readData.lagrangianPosition(), readData.noParticles(), "Lagrangian (initial) position",
                          userOptions->lagrangianInputFilename.empty() ? filename : userOptions->lagrangianInputFilename );
#endif

    if ( userOptions->inputFileType!=101 and userOptions->inputFileType!=105 )   // (those say it as they start)
        MESSAGE::Message( MESSAGE::shortOnly( userOptions->verboseLevel ) )
                << "Read " << readData.noParticles() << " particles from '" << filename << "'\n" << MESSAGE::Flush;

    // store particles (and any user-given sampling coordinates) in the output lists
    readData.transferData( p, samplingCoordinates );
}


// Functions for writing the output data


// Dispatches output writing to the format chosen via the '--output-format' option.
class OutputData
{
    public:
    int outputFileType;
    std::unique_ptr<gridCopies::Maker> copies;    // the coarse and the fast-read copies, made from the grids in memory

    OutputData(int fileType)
    {
        this->outputFileType = fileType;
    }

    // before the first grid: '--coarse-copies', '--fast-read-copies'
    void copy(User_options const &u)
    {
        gridCopies::Want const want = gridCopies::wantOf( u );
        if ( not want.any() ) return;
        std::string said;
        this->copies = gridCopies::Maker::make( u.outputFilename, this->outputFileType == 101 ? outputCopiesCells( u ) : 0, sizeof( Real ), outputCopiesGrids( u ),
                                                outputCopiesOthers( u ), want, 0., 1, said );
        if ( not said.empty() ) MESSAGE::Message( u.verboseLevel ) << said << "\n" << MESSAGE::Flush;
    }

    template <typename T>
    void write(T &dataToWrite,
                std::string filename,
                std::string variableName,
                User_options const &userOptions)
    {
        if ( this->outputFileType==101 )
        {
            writeBinaryFile( dataToWrite, filename, variableName, userOptions );        // binary file
            if ( this->copies and not dataToWrite.empty() )
                this->copies->whole( filename.substr( userOptions.outputFilename.size() + 1 ), dataToWrite.data(), dataToWrite.size() * sizeof( dataToWrite[0] ) );
        }
        else if ( this->outputFileType==111 )
            writeTextFile( dataToWrite, filename, variableName, userOptions );          // text file
        else if ( this->outputFileType==112 )
            writeTextFile_gridIndex( dataToWrite, filename, variableName, userOptions );// text file, each line prefixed with grid-cell coordinates
        else if ( this->outputFileType==113 )
            writeTextFile_samplingPosition( dataToWrite, filename, variableName, userOptions ); // text file, each line prefixed with sampling-point coordinates
        else if ( this->outputFileType==114 )
            writeTextFile_redshiftConePosition( dataToWrite, filename, variableName, userOptions ); // text file, each line prefixed with redshift-cone coordinates
        else if ( this->outputFileType==100 )
            writeSpecialFile( dataToWrite, filename, variableName, userOptions );   // binary with self-describing header
    }
};


// Write the output data, each variable to a separate file.
void writeOutputData(Quantities &uQuantities,
                     Quantities &aQuantities,
                     User_options const &userOptions)
{
    OutputData output( userOptions.outputFileType );
    Field there = userOptions.psPlainWritten;                     // (these have their files: the copies are made from all of them together, at the end)
    if ( not there.selected() ) output.copy( userOptions );

    if ( userOptions.uField.density )
        output.write( uQuantities.density, userOptions.outputFilename + ".den", "density", userOptions );
    if ( userOptions.aField.density )
        output.write( aQuantities.density, userOptions.outputFilename + ".a_den", "volume averaged density", userOptions );

    if ( userOptions.uField.velocity )
        output.write( uQuantities.velocity, userOptions.outputFilename + ".vel", "velocity", userOptions );
    if ( userOptions.aField.velocity )
        output.write( aQuantities.velocity, userOptions.outputFilename + ".a_vel", "volume averaged velocity", userOptions );

    if ( userOptions.uField.velocity_gradient )
        output.write( uQuantities.velocity_gradient, userOptions.outputFilename + ".velGrad", "velocity gradient", userOptions );
    if ( userOptions.aField.velocity_gradient )
        output.write( aQuantities.velocity_gradient, userOptions.outputFilename + ".a_velGrad", "volume averaged velocity gradient", userOptions );

    if ( userOptions.uField.velocity_divergence )
        output.write( uQuantities.velocity_divergence, userOptions.outputFilename + ".velDiv", "velocity divergence", userOptions );
    if ( userOptions.aField.velocity_divergence )
        output.write( aQuantities.velocity_divergence, userOptions.outputFilename + ".a_velDiv", "volume averaged velocity divergence", userOptions );

    if ( userOptions.uField.velocity_shear )
        output.write( uQuantities.velocity_shear, userOptions.outputFilename + ".velShear", "velocity shear", userOptions );
    if ( userOptions.aField.velocity_shear )
        output.write( aQuantities.velocity_shear, userOptions.outputFilename + ".a_velShear", "volume averaged velocity shear", userOptions );

    if ( userOptions.uField.velocity_vorticity )
        output.write( uQuantities.velocity_vorticity, userOptions.outputFilename + ".velVort", "velocity vorticity", userOptions );
    if ( userOptions.aField.velocity_vorticity )
        output.write( aQuantities.velocity_vorticity, userOptions.outputFilename + ".a_velVort", "volume averaged velocity vorticity", userOptions );

    if ( userOptions.aField.velocity_std )
        output.write( aQuantities.velocity_std, userOptions.outputFilename + ".a_velStd", "volume averaged velocity standard deviation", userOptions );

    // PS-DTFE velocity dispersion: full tensor sigma_ij to '.velDispTensor', trace sigma^2 to '.velDisp' (mass-weighted, ~0 single-stream).
#ifdef PHASE_SPACE
    {
        // offset of diagonal element (i,i) in the upper-triangle row-major packing
        size_t diag[NO_DIM];
        for (int i=0, off=0; i<NO_DIM; off += (NO_DIM-i), ++i) diag[i] = size_t(off);
        auto writeDispersion = [&](std::vector< Pvector<Real,noDispComp> > &tens,
                                   std::string const &traceExt, std::string const &tensorExt,
                                   std::string const &traceDesc, std::string const &tensorDesc)
        {
            if ( tens.empty() ) return;
            std::vector<Real> trace( tens.size() );
            #pragma omp parallel for schedule(static)
            for (size_t c=0; c<tens.size(); ++c)
            {
                Real t = Real(0.);
                for (int i=0; i<NO_DIM; ++i) t += tens[c][ diag[i] ];
                trace[c] = t;
            }
            output.write( trace, userOptions.outputFilename + traceExt, traceDesc, userOptions );
            output.write( tens,  userOptions.outputFilename + tensorExt, tensorDesc, userOptions );
        };
        if ( userOptions.uField.velocity_dispersion )
            writeDispersion( uQuantities.velocity_dispersion, ".velDisp", ".velDispTensor",
                             "velocity dispersion (trace sigma^2)", "velocity dispersion tensor" );
        if ( userOptions.aField.velocity_dispersion )
            writeDispersion( aQuantities.velocity_dispersion, ".a_velDisp", ".a_velDispTensor",
                             "volume averaged velocity dispersion (trace sigma^2)", "volume averaged velocity dispersion tensor" );
    }
#endif

    if ( userOptions.uField.scalar )
        output.write( uQuantities.scalar, userOptions.outputFilename + ".scalar", "scalar", userOptions );
    if ( userOptions.aField.scalar )
        output.write( aQuantities.scalar, userOptions.outputFilename + ".a_scalar", "volume averaged scalar", userOptions );

    if ( userOptions.uField.scalar_gradient )
        output.write( uQuantities.scalar_gradient, userOptions.outputFilename + ".scalarGrad", "scalar gradient", userOptions );
    if ( userOptions.aField.scalar_gradient )
        output.write( aQuantities.scalar_gradient, userOptions.outputFilename + ".a_scalarGrad", "volume averaged scalar gradient", userOptions );

    // 'momentum_a', 'densityGradient_a' (3D, the exact deposit): the files 'lamina meanfield --extra' would make from the
    // grids, here the exact cell averages the run sums itself (the field table's momentum and density_gradient rows)
    if ( userOptions.aField.momentum )
        output.write( aQuantities.momentum, userOptions.outputFilename + ".a_momentum",
                      "volume averaged momentum (rho/rho_bar) v (exact)", userOptions );
    if ( userOptions.aField.density_gradient )
        output.write( aQuantities.density_gradient, userOptions.outputFilename + ".a_denGrad",
                      "volume averaged density gradient grad(rho/rho_bar) (exact, per Mpc)", userOptions );
#ifdef PHASE_SPACE
    // PS-DTFE's density-weighted velocity and its derivatives (the field table's velocity_rho ... rows)
    if ( userOptions.aField.velocity_rho )
        output.write( aQuantities.velocity_rho, userOptions.outputFilename + ".a_velRho",
                      "density-weighted velocity sum_s rho_s v_s / sum_s rho_s (exact)", userOptions );
    if ( userOptions.aField.divergence_rho )
        output.write( aQuantities.velocity_divergence_rho, userOptions.outputFilename + ".a_velDivRho",
                      "density-weighted velocity divergence (exact, face sums)", userOptions );
    if ( userOptions.aField.shear_rho )
        output.write( aQuantities.velocity_shear_rho, userOptions.outputFilename + ".a_velShearRho",
                      "density-weighted velocity shear (exact, face sums)", userOptions );
    if ( userOptions.aField.vorticity_rho )
        output.write( aQuantities.velocity_vorticity_rho, userOptions.outputFilename + ".a_velVortRho",
                      "density-weighted velocity vorticity (exact, face sums)", userOptions );
#endif


    // stream count (PS-DTFE only): per-cell for unaveraged fields, cell-averaged for '_a' fields.
#ifdef PHASE_SPACE
    if ( not uQuantities.stream_count.empty() )
        output.write( uQuantities.stream_count, userOptions.outputFilename + ".streams", "stream count", userOptions );
    if ( not aQuantities.stream_count.empty() )
        output.write( aQuantities.stream_count, userOptions.outputFilename + ".a_streams", "averaged stream count", userOptions );
    // the companion of '.streams' (quantities.h): bit 1 = multi-stream volume the stream count
    // does not show (exact), bit 2 = mass from a never-sampled tetrahedron
    // for single-stream masks (quantities.h)
    if ( not uQuantities.hidden_streams.empty() )
        output.write( uQuantities.hidden_streams, userOptions.outputFilename + ".hidden_streams", "hidden-stream flags", userOptions );
    if ( not aQuantities.hidden_streams.empty() )
        output.write( aQuantities.hidden_streams, userOptions.outputFilename + ".a_hidden_streams", "averaged-grid hidden-stream flags", userOptions );

    // --exact: raw tetrahedron-touch count (geometric multiplicity, NOT a stream
    // count -- see '.streams' for the physical one). One file, same preference order as '.caustic'.
    // --face-gradient: the stream average's divergence beside the mean flow's (the '_a' grid only: the face sums are
    // exact-deposit averages)
    if ( not aQuantities.velocity_divergence_streams.empty() and ( userOptions.psStreamTwinsAllowed & 8u ) )   // (--ps-stream-twins)
        output.write( aQuantities.velocity_divergence_streams, userOptions.outputFilename + ".a_velDivStreams",
                      "stream-averaged velocity divergence (--face-gradient: the streams' own; the mean flow's is '.a_velDiv')", userOptions );
    // ... and its gradient, shear and vorticity, where the run writes the mean flow's
    if ( not aQuantities.velocity_gradient_streams.empty() )
        output.write( aQuantities.velocity_gradient_streams, userOptions.outputFilename + ".a_velGradStreams",
                      "stream-averaged velocity gradient (--face-gradient: the streams' own; the mean flow's is "
                      "'.a_velGrad')", userOptions );
    if ( not aQuantities.velocity_shear_streams.empty() )
        output.write( aQuantities.velocity_shear_streams, userOptions.outputFilename + ".a_velShearStreams",
                      "stream-averaged velocity shear (--face-gradient: the streams' own; the mean flow's is "
                      "'.a_velShear')", userOptions );
    if ( not aQuantities.velocity_vorticity_streams.empty() )
        output.write( aQuantities.velocity_vorticity_streams, userOptions.outputFilename + ".a_velVortStreams",
                      "stream-averaged velocity vorticity (--face-gradient: the streams' own; the mean flow's is "
                      "'.a_velVort')", userOptions );
    if ( not aQuantities.mass_flux_divergence.empty() )
        output.write( aQuantities.mass_flux_divergence, userOptions.outputFilename + ".a_massFluxDiv",
                      "mass flux divergence div(sum rho_s v_s) (--face-gradient; rho/rho_bar x velocity / length)", userOptions );
    if ( not uQuantities.tet_touch.empty() )
        output.write( uQuantities.tet_touch, userOptions.outputFilename + ".tetTouch", "tetrahedron-touch count", userOptions );
    else if ( not aQuantities.tet_touch.empty() )
        output.write( aQuantities.tet_touch, userOptions.outputFilename + ".tetTouch", "tetrahedron-touch count", userOptions );

    /* --ps-caustics writes two files from ONE grid, so the ORDER BELOW IS LOAD-BEARING:
       caustic_bits arrives holding the full mask, '.causticClass' must be written from it FIRST,
       and only then is it collapsed in place to the 0/1 fold flag for '.caustic'. Both prefer the
       unaveraged grid (nSub=1, the granularity of '.streams'), falling back to the '_a' pass. */
    {
        Quantities *src = not uQuantities.caustic_bits.empty() ? &uQuantities
                        : not aQuantities.caustic_bits.empty() ? &aQuantities : NULL;
        if ( src != NULL )
        {
            // Only export the stratification when the deposit produced it: nothing above the
            // parity bits means a grid claiming "k = 0 everywhere", which is worse than no grid.
            bool haveClass = false;
            for (size_t i = 0; i < src->caustic_bits.size() and not haveClass; ++i)
                if ( (int(src->caustic_bits[i]) & ~3) != 0 ) haveClass = true;
            if ( haveClass )
                output.write( src->caustic_bits, userOptions.outputFilename + ".causticClass", "caustic stratification mask", userOptions );

            // now collapse the mask to the fold flag: bits 0 AND 1 both set = a fold crosses the cell
            // ('--ps-no-diagnostics': not written; '.causticClass' holds it)
            if ( not userOptions.psNoDiagnostics )
            {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < src->caustic_bits.size(); ++i)
                    src->caustic_bits[i] = ( (int(src->caustic_bits[i]) & 3) == 3 ) ? Real(1.) : Real(0.);
                output.write( src->caustic_bits, userOptions.outputFilename + ".caustic", "fold-caustic cell flag", userOptions );
            }
        }
    }

#endif

    if ( output.copies ) gridCopies::waitForGrids( std::move( output.copies ) );
    if ( there.selected() )
    {
        User_options all = userOptions;
        all.uField = there;
        outputCopiesFromFiles( all, dtfeOmpMax() );
    }

    // arbitrary-point evaluation outputs ('<root>.pts_*', both binaries; no-op unless
    // --sample-points was given)
    psPointEvalWriteOutputs( userOptions );
}



namespace {
// the run writes grids of cells in space
bool extentHasGrids(User_options const &o)
{
    Field u = o.uField, a = o.aField;
    return ( u.selected() or a.selected() ) and not o.psServe and not o.psAnnihilation;
}
} // namespace

bool writesExtent(User_options const &u)
{
    return extentHasGrids( u ) and not u.redshiftConeOn and not u.userDefinedSampling
           and ( u.psWindowOn or u.regionOn or u.partNo >= 0 or u.userGivenBoxCoordinates );
}

void writeExtent(User_options const &userOptions)
{
    if ( not writesExtent( userOptions ) ) return;
    Box const &box = ( userOptions.regionOn or userOptions.partNo >= 0 ) ? userOptions.region : userOptions.boxCoordinates;
    std::ostringstream text;
    text.precision( sizeof(Real) > 4 ? 17 : 9 );
    auto list = [&](char const *key, Box const &b)
    {
        text << " \"" << key << "\": [";
        for (int i = 0; i < 2*NO_DIM; ++i) text << ( i ? ", " : "" ) << b.coords[i];
        text << "],\n";
    };
    text << "{\n \"dim\": " << NO_DIM << ",\n";
    list( "box_mpc", box );
    if ( userOptions.psWindowOn )
    {
        Box window;
        userOptions.outputBox( window );
        list( "window", window );
    }
    bool const whole = userOptions.periodic and not userOptions.psWindowOn and not userOptions.regionOn and userOptions.partNo < 0;
    text << " \"periodic\": " << ( whole ? "true" : "false" ) << "\n}\n";
    std::fstream f;
    std::string name = userOptions.outputFilename + ".extent.json";
    std::string const path = openOutputTextFile( f, name );
    gridCopies::write( f, path, std::ios::openmode(), [&]() { f << text.str(); } );
    f.close();
    checkFileOperations( f, "write to" );
}

void dropExtent(User_options const &userOptions)
{
    if ( extentHasGrids( userOptions ) and not writesExtent( userOptions ) )
        std::remove( ( userOptions.outputFilename + ".extent.json" ).c_str() );
}


/* ---- '--list-outputs' (output_plan.h): the files writeOutputData and psPointEvalWriteOutputs above write, from the options
   alone. KEEP IN STEP with them: every condition below mirrors one there (or in the pass that fills the grid it writes),
   and tests/output_plan_check.sh compares the plan with real runs' files. ---- */

namespace {

// the bytes of a grid file of 'values' per cell in the run's output format, and whether that size is exact
uint64_t outputPlanGridBytes(int const format, size_t const values, uint64_t const cells, bool &exact)
{
    uint64_t const n = uint64_t(values) * cells;
    exact = true;
    if ( format == 101 ) return n * sizeof(Real);                                   // writeBinaryFile: raw, no header
    if ( format == 100 )                                                            // writeSpecialFile: two framed records
        return n * sizeof(Real) + 4u * sizeof(size_t) + sizeof(Density_header);
    // text (111-114): '<value>\t' with max_digits10 digits, a sign, a point and an exponent (an upper bound: a flag writes '0'),
    // and 112-114 prefix each line with NO_DIM coordinates
    exact = false;
    uint64_t const each = uint64_t( std::numeric_limits<Real>::max_digits10 ) + ( sizeof(Real) == 4 ? 7u : 8u );
    return ( n + ( format == 111 ? 0u : uint64_t(NO_DIM) * cells ) ) * each + cells;
}

// the points in a '--sample-points' file, as ps_point_eval.cc readSamplePoints reads it: text 'x y z' lines (counted by
// their numbers) or raw float64 NO_DIM-tuples; 0 where the file cannot be read (the run itself then stops at its read)
uint64_t outputPlanSamplePoints(std::string const &file, bool &exact)
{
    exact = true;
    std::ifstream f( file.c_str(), std::ios::binary );
    if ( not f ) { exact = false; return 0; }
    f.seekg( 0, std::ios::end );
    uint64_t const size = uint64_t( f.tellg() );
    f.seekg( 0, std::ios::beg );
    char head[4096];
    size_t const headSize = size_t( std::min<uint64_t>( size, sizeof(head) ) );
    f.read( head, std::streamsize(headSize) );
    bool isText = true;
    for (size_t i = 0; i < headSize and isText; ++i)
    {
        char const c = head[i];
        isText = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E' || c == ' '
                 || c == '\t' || c == '\n' || c == '\r';
    }
    if ( not isText ) return size / ( uint64_t(NO_DIM) * sizeof(double) );
    // text: the whitespace-separated numbers, NO_DIM per point
    f.clear();
    f.seekg( 0, std::ios::beg );
    std::vector<char> buf( size_t(1) << 20 );
    uint64_t numbers = 0;
    bool inNumber = false;
    while ( f )
    {
        f.read( buf.data(), std::streamsize(buf.size()) );
        std::streamsize const got = f.gcount();
        for (std::streamsize i = 0; i < got; ++i)
        {
            char const c = buf[size_t(i)];
            bool const space = c == ' ' || c == '\t' || c == '\n' || c == '\r';
            if ( not space and not inNumber ) ++numbers;
            inNumber = not space;
        }
    }
    return numbers / uint64_t(NO_DIM);
}

// the '_a' pass's face sums (ps_interpolation.cc fx.face; DTFE_setup asks for the gradient of every derivative field):
// PS-DTFE with the exact deposit and the face gradient in 3D, for a run whose '_a' fields hold the gradient or one of its
// parts. (The standard binary's face gradient writes no files of its own.)
bool outputPlanFaceSums(User_options const &userOptions, Field a)
{
#ifdef PHASE_SPACE
    bool const aGradient = a.velocity_gradient or a.selectedVelocityDerivatives();
    return NO_DIM == 3 and a.selected() and aGradient and userOptions.faceGradient and userOptions.psExactDeposit;
#else
    (void)userOptions; (void)a;
    return false;
#endif
}

} // namespace

std::vector<OutputPlanFile> outputPlan(User_options const &userOptions)
{
    std::vector<OutputPlanFile> plan;
    if ( userOptions.psServe or userOptions.autoTuneReport ) return plan;   // neither writes a file

    // the cells each grid file holds (User_options::outputGridSize once the box is known)
    uint64_t cells = 1;
    for (int d = 0; d < NO_DIM and size_t(d) < userOptions.gridSize.size(); ++d) cells *= uint64_t(userOptions.gridSize[d]);
    bool cellsSure = true;
    std::string cellsWhy;
#ifdef PHASE_SPACE
    if ( userOptions.psWindowOn )
    {   // (the window's cell range needs the grid box, which the input's header gives: counted as the whole grid)
        cellsSure = false;
        cellsWhy = "--grid-window: the window's cells need the input's box; the whole grid counted";
    }
#endif
    if ( userOptions.partNo >= 0 )
    {
        cellsSure = false;
        cellsWhy = "--partition-index: one partition's cells; the whole grid counted";
    }
    if ( userOptions.redshiftConeOn )
    {
        cellsSure = false;
        cellsWhy = "--redshift-cone: the cone grid counted as '--grid'";
    }

    int const format = userOptions.outputFileType;
    // a grid file of a field-table row (src/field_table.h): '.<suffix>', or the cell average's '.a_<suffix>'
    auto grid = [&](char const *name, bool const averaged, bool const sure = true, std::string const &why = "")
    {
        // (the run's grids; the two exact extras a run may write itself are the meanfield extras' rows)
        fieldtable::Group const group = fieldtable::find( name, fieldtable::kGrid ) ? fieldtable::kGrid
                                      : fieldtable::find( name, fieldtable::kAux ) ? fieldtable::kAux : fieldtable::kExtra;
        fieldtable::Row const *row = fieldtable::find( name, group );
        bool const perScalar = fieldtable::same( row->name, "scalar" ) or fieldtable::same( row->name, "scalar_gradient" );
        OutputPlanFile f;
        f.suffix = std::string( averaged ? ".a_" : "." ) + row->suffix;
        f.values = size_t( fieldtable::comps( name, group, NO_DIM ) ) * ( perScalar ? size_t(NO_SCALARS) : 1u );
        f.cells = cells;
        bool exact = true;
        f.bytes = outputPlanGridBytes( format, f.values, cells, exact );
        f.sure = sure and exact and cellsSure;
        f.why = not sure ? why : not cellsSure ? cellsWhy : not exact ? std::string( "a text format: the size estimated (an upper bound)" ) : "";
        plan.push_back( f );
    };

#ifdef PHASE_SPACE
    if ( userOptions.psAnnihilation )   // (dtfe/ps_annihilation_run.cc writes these two and nothing else)
    {
        grid( "annihilation", true );
        grid( "annihilation_same", true );
        return plan;
    }
#endif

    Field u = userOptions.uField, a = userOptions.aField;
    bool const otherMethod = userOptions.NGP or userOptions.CIC or userOptions.TSC or userOptions.PCS or userOptions.SPH
                             or userOptions.Voronoi;
    if ( userOptions.Voronoi )
    {   // (triangulation.cpp: the Voronoi path assigns the density alone)
        bool const ud = u.density, ad = a.density;
        u = Field(); a = Field();
        u.density = ud; a.density = ad;
    }

    // in writeOutputData's order: each field's plain grid, then its cell average
    auto both = [&](char const *name, bool const plain, bool const averaged)
    {
        if ( plain ) grid( name, false );
        if ( averaged ) grid( name, true );
    };
    both( "density", u.density, a.density );
    both( "velocity", u.velocity, a.velocity );
    both( "gradient", u.velocity_gradient, a.velocity_gradient );
    both( "divergence", u.velocity_divergence, a.velocity_divergence );
    both( "shear", u.velocity_shear, a.velocity_shear );
    both( "vorticity", u.velocity_vorticity, a.velocity_vorticity );
    both( "velocity_std", false, a.velocity_std );
#ifdef PHASE_SPACE
    if ( u.velocity_dispersion ) { grid( "dispersion", false ); grid( "dispersion_tensor", false ); }
    if ( a.velocity_dispersion ) { grid( "dispersion", true ); grid( "dispersion_tensor", true ); }
#endif
    both( "scalar", u.scalar, a.scalar );
    both( "scalar_gradient", u.scalar_gradient, a.scalar_gradient );
    both( "momentum", false, a.momentum );
    both( "density_gradient", false, a.density_gradient );
#ifdef PHASE_SPACE
    both( "velocity_rho", false, a.velocity_rho );
    both( "divergence_rho", false, a.divergence_rho );
    both( "shear_rho", false, a.shear_rho );
    both( "vorticity_rho", false, a.vorticity_rho );
#endif

#ifdef PHASE_SPACE
    if ( not otherMethod )
    {
        // each grid pass exports its stream count and hidden-stream flags (pass_close.cc psExportStreams); a lattice run
        // (dtfe/ps_lattice_run.cc) the stream count alone
        bool const uPass = u.selected(), aPass = a.selected(), lattice = userOptions.psElements != "delaunay";
        both( "streams", uPass, aPass );
        bool centres = userOptions.psPointValues;            // (what is hidden, or lies in strata, is a cell's)
#if NO_DIM==3
        std::string why;
        centres = centres or psPlainAtCentres( userOptions, why );
#endif
        if ( not userOptions.psNoDiagnostics and not lattice ) both( "hidden_streams", uPass and not centres, aPass );

        // the '_a' pass's face sums and what the normalization makes of them (Quantities::psFaceGradientBegin; the
        // twins: DTFE_setup's mask)
        bool const face = outputPlanFaceSums( userOptions, a );
        if ( face and not userOptions.psNoStreamAverage and ( userOptions.psStreamTwinsAllowed & 8u ) )
            grid( "divergence_streams", true );
        unsigned const twins = face and not userOptions.psNoStreamAverage
            ? ( ( a.velocity_gradient ? 1u : 0u ) | ( a.velocity_shear ? 2u : 0u ) | ( a.velocity_vorticity ? 4u : 0u ) )
              & userOptions.psStreamTwinsAllowed
            : 0u;
        if ( twins & 1u ) grid( "gradient_streams", true );
        if ( twins & 2u ) grid( "shear_streams", true );
        if ( twins & 4u ) grid( "vorticity_streams", true );
        if ( face and not userOptions.psNoMassFlux ) grid( "mass_flux_divergence", true );

        // one of each for the run, named without 'a_'
        if ( userOptions.psExactDeposit and ( uPass or aPass ) and userOptions.psTetTouchOut() and not lattice ) grid( "tet_touch", false );
        if ( userOptions.psCaustics and ( uPass or aPass ) )
        {
            if ( not lattice and not userOptions.psPointValues ) grid( "caustic_class", false, false, "written only where the deposit finds caustic strata" );
            if ( not userOptions.psNoDiagnostics ) grid( "caustic", false );
        }

        // '--ps-cell-streams' (3D, the exact deposit; dtfe/ps_cell_streams_finish.cc, ps_lattice_run.cc): each cell's
        // stream count (uint32) and its streams' records (float32 x 5, as many as the run finds: 3 a cell counted),
        // then the five per-stream maps made from them (dtfe/ps_cell_stream_maps.cc)
        if ( userOptions.psCellStreams > 0 and NO_DIM == 3 )
        {
            OutputPlanFile f;
            f.suffix = ".a_stream_n";
            f.values = 1;
            f.cells = cells;
            f.bytes = cells * sizeof(uint32_t);
            f.sure = cellsSure;
            f.why = cellsWhy;
            plan.push_back( f );
            f.suffix = ".a_stream_rec";
            f.values = 5;
            f.cells = 3u * cells;
            f.bytes = 3u * cells * 5u * sizeof(float);
            f.sure = false;
            f.why = "the per-stream records: 3 streams per cell counted";
            plan.push_back( f );
            for (char const *m : {"cell_streams", "cell_streams_major", "stream1_density", "stream2_density", "stream1_share"})
                grid( m, true );
        }
    }
#else
    (void)otherMethod;
#endif
    if ( writesExtent( userOptions ) )
    {
        OutputPlanFile f;
        f.suffix = ".extent.json";
        f.values = 1;
        f.bytes = 1024;
        f.sure = false;
        f.why = "the part of the box that the grids cover: the size estimated (an upper bound)";
        plan.push_back( f );
    }

    // the point evaluation's raw files (ps_point_eval.cc psPointEvalWriteOutputs; float64 unless named), of a slice that
    // does not exist yet too (auto_tune.cc)
    double const pointsToCome = Env::real( "LAMINA_AUTO_PTS_N", -1. );
    if ( not userOptions.psSamplePointsFile.empty() or pointsToCome > 0. )
    {
        bool pointsExact = true;
        uint64_t const n = userOptions.psSamplePointsFile.empty() ? uint64_t(pointsToCome)
                                                                  : outputPlanSamplePoints( userOptions.psSamplePointsFile, pointsExact );
        auto points = [&](char const *suffix, size_t const values, size_t const item, uint64_t const count,
                          bool const sure = true, std::string const &why = "")
        {
            OutputPlanFile f;
            f.suffix = suffix;
            f.values = values;
            f.cells = count;
            f.bytes = uint64_t(values) * count * uint64_t(item);
            f.sure = sure and pointsExact;
            f.why = not sure ? why : not pointsExact ? std::string( "the '--sample-points' file cannot be read now" ) : "";
            plan.push_back( f );
        };
        points( ".pts_den", 1, sizeof(double), n );
        points( ".pts_vel", noVelComp, sizeof(double), n );
        points( ".pts_velDisp", noDispComp, sizeof(double), n );
        points( ".pts_streams", 1, sizeof(int32_t), n );
#ifdef PHASE_SPACE
        if ( userOptions.psCaustics ) points( ".pts_caustic", 1, sizeof(int32_t), n );
#endif
        if ( userOptions.psPtsDenGrad ) points( ".pts_denGrad", NO_DIM, sizeof(double), n );
        if ( userOptions.psPtsVelGrad or Env::flag( "LAMINA_AUTO_PTS_VEL_GRAD" ) ) points( ".pts_velGrad", size_t(NO_DIM) * NO_DIM, sizeof(double), n );
        if ( userOptions.psPtsScalar ) points( ".pts_scalar", noScalarComp, sizeof(double), n );
        if ( userOptions.psPerStream )
        {
            // the records count the streams at each point, known only once they are found: 2 per point counted (the
            // auto-tuner's assumption before its estimate)
            uint64_t const s = 2u * n;
            std::string const why = "the stream records: 2 streams per point counted";
            points( ".pts_stream_offsets", 1, sizeof(uint64_t), n + 1u );
            points( ".pts_stream_records", 1u + NO_DIM, sizeof(double), s, false, why );
            if ( userOptions.psPerStreamIds ) points( ".pts_stream_ids", 1u + NO_DIM, sizeof(uint64_t), s, false, why );
            if ( userOptions.psPtsDenGrad ) points( ".pts_stream_dengrad", NO_DIM, sizeof(double), s, false, why );
            if ( userOptions.psPtsScalar ) points( ".pts_stream_scalar", noScalarComp, sizeof(double), s, false, why );
            if ( userOptions.psPtsLagrangian ) points( ".pts_stream_lagpos", NO_DIM, sizeof(double), s, false, why );
        }
    }
    return plan;
}

void printOutputPlan(User_options const &userOptions)
{
    std::vector<OutputPlanFile> const plan = outputPlan( userOptions );
    uint64_t total = 0;
    for (OutputPlanFile const &f : plan)
    {
        std::printf( "OUTPUT-PLAN %llu %s %zu %llu %s%s%s\n", (unsigned long long)f.bytes, f.suffix.c_str(), f.values,
                     (unsigned long long)f.cells, f.sure ? "sure" : "maybe", f.why.empty() ? "" : " ", f.why.c_str() );
        total += f.bytes;
    }
    // the velocity gradient's route (the mean-field step skips the fields a face-gradient run wrote: lamina diskplan)
    Field a = userOptions.aField, u = userOptions.uField;
    bool const gradient = a.velocity_gradient or a.selectedVelocityDerivatives()
                          or u.velocity_gradient or u.selectedVelocityDerivatives();
    std::printf( "OUTPUT-PLAN-ROUTE velocity-gradient %s\n",
                 not gradient ? "none" : outputPlanFaceSums( userOptions, a ) or userOptions.faceGradient ? "face" : "per-tet" );
    std::printf( "OUTPUT-PLAN-TOTAL %llu %zu\n", (unsigned long long)total, plan.size() );
    std::fflush( stdout );
}
