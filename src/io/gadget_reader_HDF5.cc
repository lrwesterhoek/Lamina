/*
 *  Copyright (c) 2013       Marius Cautun
 *
 *                           ICC, 
 *                           Durham University, UK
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




/* Readers for Gadget snapshots stored in HDF5 (standard and HI-mass variants). */
#ifdef HDF5
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include <H5Cpp.h>
using namespace H5;

// Memory type of the Real buffers the datasets are read into. HDF5 converts from whatever the
// file stores (TNG keeps Coordinates in float64), so a DOUBLE build keeps the full precision
// that the default single-precision build rounds away on read.
#ifdef DOUBLE
#define REAL_H5_TYPE PredType::NATIVE_DOUBLE
#else
#define REAL_H5_TYPE PredType::NATIVE_FLOAT
#endif
// the positions' buffer (PosReal, define.h): double in PS-DTFE whatever Real is
#define POS_H5_TYPE ( sizeof(PosReal) == sizeof(double) ? PredType::NATIVE_DOUBLE : PredType::NATIVE_FLOAT )


// A file HDF5 cannot open ends the run with an error that names it, not an abort: 'not an HDF5 file' when none of the
// places a superblock may start (0, 512, 1024, ...) holds the HDF5 signature, else an HDF5 file that is cut short or
// damaged (an interrupted download). HDF5's own error stack is printed above it.
H5File *HDF5_openReadOnly(std::string const &filename, std::string const &what)
{
    hdf5filters::enable();
    try
    {
        return new H5File( filename.c_str(), H5F_ACC_RDONLY );
    }
    catch ( H5::Exception const &e )
    {
        std::string why = "it does not exist or cannot be read";
        if ( FILE *f = std::fopen( filename.c_str(), "rb" ) )
        {
            static unsigned char const magic[8] = { 0x89, 'H', 'D', 'F', '\r', '\n', 0x1a, '\n' };
            bool signature = false;
            for ( long at = 0; at <= (1L << 20) and not signature; at = at == 0 ? 512 : 2 * at )
            {
                unsigned char head[8] = {0};
                if ( std::fseek( f, at, SEEK_SET ) != 0 or std::fread( head, 1, 8, f ) != 8 ) break;
                signature = std::memcmp( head, magic, 8 ) == 0;
            }
            std::fclose( f );
            why = signature ? "it is an HDF5 file that is cut short or damaged (an interrupted download? fetch it again)"
                            : "it is not an HDF5 file (no HDF5 signature: an incomplete download, or another file under "
                              "that name)";
        }
        throwError( "HDF5 cannot open the " + what + " '" + filename + "' (" + e.getDetailMsg() + "): " + why + "." );
    }
    return nullptr;
}


// dataset.read(), ending the run with an error that names the dataset instead of an uncaught HDF5 exception: a dataset
// compressed with a filter this build lacks says which one and what to install (hdf5_filters.h).
void HDF5_readDataset(DataSet const &dataset, void *buf, DataType const &type, std::string const &file)
{
    try
    {
        dataset.read( buf, type );
    }
    catch ( H5::Exception const &e )
    {
        std::string const why = hdf5filters::missing( dataset.getId() );
        throwError( "HDF5 cannot read the dataset '" + dataset.getObjName() + "' of '" + file + "' (" + e.getDetailMsg() + "): "
                    + ( why.empty() ? std::string( "the file is damaged (an interrupted download? fetch it again)" ) : why ) + "." );
    }
}


// Returns true if the HDF5 object 'obj_id' has an attribute named 'name'.
extern "C"
{
    bool doesAttributeExist(hid_t obj_id, const char* name)
    {
        return( H5Aexists( obj_id, name ) > 0 ? true : false );
    }
}




// A particle dataset must hold one row per particle of 'cols' values (cols 0: a 1-D dataset). HDF5's read()
// writes the WHOLE dataset into the buffer, so a 3-column snapshot read by a 2D binary would write 3N values into
// a 2N buffer (a heap overflow) and a 2-column one read by a 3D binary would be a misaligned short read.
static void HDF5_checkParticleDataset(DataSet const &dataset, char const *group, char const *name,
                                      long long nParticles, int cols, char const *file)
{
    DataSpace const space = dataset.getSpace();
    int const rank = space.getSimpleExtentNdims();
    hsize_t dims[2] = {0, 0};
    if ( rank == 1 or rank == 2 ) space.getSimpleExtentDims( dims );
    long long const nCols = rank == 2 ? (long long)dims[1] : 0;
    std::ostringstream what;
    what << "'" << group << "/" << name << "' in '" << file << "' ";
    if ( cols > 0 and rank == 2 and nCols != cols and (nCols == 2 or nCols == 3) )
    {
        what << "holds " << nCols << " coordinates per particle, but this binary is built for " << NO_DIM
             << " dimensions: run a " << nCols << "D snapshot with the "
             << ( nCols == 2 ? "2D binaries (DTFE-2d / PS-DTFE-2d, 'make ... DIM=2')" : "3D binaries (DTFE / PS-DTFE)" ) << ".";
        throwError( what.str() );
    }
    if ( rank != (cols > 0 ? 2 : 1) or (long long)dims[0] != nParticles or (cols > 0 and nCols != cols) )
    {
        what << "has the wrong shape: expected " << nParticles;
        if ( cols > 0 ) what << " x " << cols; else what << " values (1-D)";
        what << " for the " << nParticles << " particles the header gives, found a rank-" << rank << " dataset";
        if ( rank >= 1 ) what << " of " << (long long)dims[0];
        if ( rank == 2 ) what << " x " << nCols;
        what << ".";
        throwError( what.str() );
    }
}




// An attribute read whole, whatever its length. SWIFT writes 7 particle types where Gadget writes 6, and BoxSize as a
// 3-vector where Gadget writes one number: read straight into the 6-entry or scalar Gadget_header field, the extra
// values would land on the fields after it (a 3-vector BoxSize overwrote Omega0 and OmegaLambda).
template <typename T>
static std::vector<T> HDF5_readAttributeWhole(Group &group, char const *name, PredType const &type)
{
    Attribute attr = group.openAttribute( name );
    hssize_t const n = attr.getSpace().getSimpleExtentNpoints();
    std::vector<T> v( size_t(n > 0 ? n : 1) );
    attr.read( type, v.data() );
    return v;
}

static double HDF5_readAttributeScalar(Group &group, char const *name)
{
    return HDF5_readAttributeWhole<double>( group, name, PredType::NATIVE_DOUBLE ).at( 0 );
}

// True for a SWIFT snapshot (Header/Code = "SWIFT"). SWIFT differs from Gadget in: Header/Time is the cosmic time (the
// scale factor is Header/Scale-factor), the cosmology sits in /Cosmology (Omega_m, Omega_lambda, h), the velocities
// are peculiar (a dx/dt; Gadget's are a^(-1/2) times that) and the lengths are in the snapshot's own unit (/Units).
static bool HDF5_isSwift(H5File *file)
{
    if ( H5Lexists( file->getId(), "Header", H5P_DEFAULT ) <= 0 ) return false;
    Group group = file->openGroup( "/Header" );
    if ( not doesAttributeExist( group.getId(), "Code" ) ) return false;
    Attribute attr = group.openAttribute( "Code" );
    if ( attr.getTypeClass() != H5T_STRING ) return false;
    std::string code;
    attr.read( attr.getStrType(), code );
    return code.rfind( "SWIFT", 0 ) == 0;
}


// Whether a header's warning is to be given: once a run, however often the header is read
static bool HDF5_firstWarning(std::string const &filename, char const *what)
{
    static std::mutex m;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> const lock( m );
    return said.insert( filename + '\n' + what ).second;
}

// Reads selected entries of the Gadget header from an HDF5 file (particle number, mass array,
// box length, number of files per snapshot, cosmology), not the full header. SWIFT snapshots are read into the
// same fields (see HDF5_isSwift): their 7th particle type (neutrinos) is not read.
void HDF5_readGadgetHeader(std::string filename,
                           Gadget_header *gadgetHeader)
{
    H5File *file = HDF5_openReadOnly( filename, "snapshot file" );
    bool const swift = HDF5_isSwift( file );
    Group *group = new Group( file->openGroup("/Header") );

    // one entry per particle type: Gadget 6, SWIFT 7 (the 7th only counted, to say it is left out)
    auto perType = [&](char const *name, bool required, auto setOne) {
        if ( not doesAttributeExist( group->getId(), name ) )
        {
            if ( required ) throwError( "No '" + std::string(name) + "' attribute found in the HDF5 file '" + filename + "'. Cannot continue with the program!" );
            return;
        }
        std::vector<double> v = HDF5_readAttributeWhole<double>( *group, name, PredType::NATIVE_DOUBLE );
        if ( v.size() < 6 )
            throwError( "The '" + std::string(name) + "' attribute in the HDF5 file '" + filename + "' holds " + std::to_string(v.size()) + " values, not one per particle type (6, or 7 for SWIFT)." );
        for (int t = 0; t < 6; ++t) setOne( t, v[t] );
        return;
    };
    perType( "NumPart_ThisFile", true, [&](int t, double x) { gadgetHeader->npart[t] = int(x); } );
    perType( "MassTable", true, [&](int t, double x) { gadgetHeader->mass[t] = x; } );
    perType( "NumPart_Total", false, [&](int t, double x) { gadgetHeader->npartTotal[t] = int((unsigned long long)(x) & 0xffffffffULL); } );
    if ( doesAttributeExist( group->getId(), "NumPart_ThisFile" ) )
    {
        std::vector<double> n = HDF5_readAttributeWhole<double>( *group, "NumPart_ThisFile", PredType::NATIVE_DOUBLE );
        for (size_t t = 6; t < n.size(); ++t)
            if ( n[t] > 0 and HDF5_firstWarning( filename, "types" ) )
            {
                MESSAGE::Warning warning( 1 );
                warning << "'" << filename << "' holds " << (long long)n[t] << " particles of type " << t << " (SWIFT's neutrinos), which are not read." << MESSAGE::EndWarning;
            }
    }

    std::string name = "NumFilesPerSnapshot";
    if ( doesAttributeExist( group->getId(), name.c_str() ) )
        gadgetHeader->num_files = HDF5_readAttributeWhole<int>( *group, name.c_str(), PredType::NATIVE_INT ).at( 0 );
    else throwError( "No '" + name + "' attribute found in the HDF5 file '" + filename + "'. Cannot continue with the program!" );

    // a number, or SWIFT's 3-vector: only a cubic box is supported
    if ( doesAttributeExist( group->getId(), "BoxSize" ) )
    {
        std::vector<double> box = HDF5_readAttributeWhole<double>( *group, "BoxSize", PredType::NATIVE_DOUBLE );
        for (double b : box)
            if ( std::fabs( b - box[0] ) > 1e-10 * std::fabs( box[0] ) )
                throwError( "The box in '" + filename + "' is not a cube (Header/BoxSize = " + std::to_string(box[0]) + ", " + std::to_string(box.size() > 1 ? box[1] : 0.) + ", " + std::to_string(box.size() > 2 ? box[2] : 0.) + "): only cubic boxes are supported." );
        gadgetHeader->BoxSize = box[0];
    }

    if ( doesAttributeExist( group->getId(), "Redshift" ) )
        gadgetHeader->redshift = HDF5_readAttributeScalar( *group, "Redshift" );

    if ( swift )
    {
        // SWIFT: Time is the cosmic time; the scale factor and the cosmology are elsewhere
        if ( doesAttributeExist( group->getId(), "Scale-factor" ) )
            gadgetHeader->time = HDF5_readAttributeScalar( *group, "Scale-factor" );
        if ( H5Lexists( file->getId(), "Cosmology", H5P_DEFAULT ) > 0 )
        {
            Group cosmo = file->openGroup( "/Cosmology" );
            auto get = [&](char const *n, double &dst) { if ( doesAttributeExist( cosmo.getId(), n ) ) dst = HDF5_readAttributeScalar( cosmo, n ); };
            get( "Omega_m", gadgetHeader->Omega0 );
            get( "Omega_lambda", gadgetHeader->OmegaLambda );
            get( "h", gadgetHeader->HubbleParam );
        }
        // lengths are in the snapshot's unit: say which --mpc-unit reads them as Mpc/h when it is not Mpc/h or kpc/h
        if ( H5Lexists( file->getId(), "Units", H5P_DEFAULT ) > 0 and gadgetHeader->HubbleParam > 0 )
        {
            Group units = file->openGroup( "/Units" );
            char const *ul = "Unit length in cgs (U_L)";
            if ( doesAttributeExist( units.getId(), ul ) )
            {
                double const mpcPerUnit = HDF5_readAttributeScalar( units, ul ) / (3.08567758e24 / gadgetHeader->HubbleParam);
                if ( std::fabs( mpcPerUnit - 1. ) > 1e-4 and std::fabs( mpcPerUnit - 1e-3 ) > 1e-7 and HDF5_firstWarning( filename, "unit" ) )
                {
                    MESSAGE::Warning warning( 1 );
                    warning << "The SWIFT snapshot '" << filename << "' gives lengths in units of " << mpcPerUnit << " Mpc/h (not h-scaled). Pass '--mpc-unit " << 1. / mpcPerUnit << "' for Mpc/h scales, or write the snapshots in Mpc/h (Snapshots: UnitLength_in_cgs = 3.08567758e24/h, as lamina twin does)." << MESSAGE::EndWarning;
                }
            }
        }
    }
    else
    {
        name = "Time";
        if ( doesAttributeExist( group->getId(), name.c_str() ) )
            gadgetHeader->time = HDF5_readAttributeScalar( *group, name.c_str() );
        name = "Time_GYR";
        if ( doesAttributeExist( group->getId(), name.c_str() ) )
            gadgetHeader->time = HDF5_readAttributeScalar( *group, name.c_str() );
        auto get = [&](char const *n, double &dst) { if ( doesAttributeExist( group->getId(), n ) ) dst = HDF5_readAttributeScalar( *group, n ); };
        get( "Omega0", gadgetHeader->Omega0 );
        get( "OmegaLambda", gadgetHeader->OmegaLambda );
        get( "HubbleParam", gadgetHeader->HubbleParam );
    }

    delete group;
    delete file;
}



// Ends the run on one file of a snapshot in several that was given by its own name (refuseSnapshotPart). The counts are read as
// they are: the header's int holds 2^31 particles at most, and the totals may come in a low and a high 32-bit word.
void HDF5_refuseSnapshotPart(std::string const &filename, User_options const &userOptions)
{
    H5File *file = HDF5_openReadOnly( filename, "snapshot file" );
    double here[6] = {0.}, all[6] = {0.};
    int numFiles = 1;
    {
        Group group = file->openGroup( "/Header" );
        auto const add = [&](char const *name, double const factor, double *to)
        {
            if ( not doesAttributeExist( group.getId(), name ) ) return;
            std::vector<double> const v = HDF5_readAttributeWhole<double>( group, name, PredType::NATIVE_DOUBLE );
            for (size_t t = 0; t < 6 and t < v.size(); ++t) to[t] += factor * v[t];
        };
        add( "NumPart_ThisFile", 1., here );
        add( "NumPart_Total", 1., all );
        add( "NumPart_Total_HighWord", 4294967296., all );
        if ( doesAttributeExist( group.getId(), "NumFilesPerSnapshot" ) )
            numFiles = HDF5_readAttributeWhole<int>( group, "NumFilesPerSnapshot", PredType::NATIVE_INT ).at( 0 );
    }
    delete file;
    refuseSnapshotPart( filename, numFiles, here, all, userOptions );
}



// Per-block readers shared by HDF5_readGadgetData and HDF5_readGadgetData_HI. Each fills the
// slab of the (already sized) Read_data arrays starting at particle 'numberParticlesRead'.

// read the coordinates
static void HDF5_readCoordinatesBlock(H5File *file,
                                      Read_data<Real> *readData,
                                      Gadget_header const &gadgetHeader,
                                      User_options &userOptions,
                                      size_t const numberParticlesRead,
                                      MESSAGE::Message &message)
{
    if ( not userOptions.readParticleData[0] ) return;
    PosReal *positions = readData->position();
    size_t dataOffset = numberParticlesRead * NO_DIM;   // offset (in values) where new data starts
    message << "\t reading the particles positions ... " << MESSAGE::Flush;
    for(int type=0; type<6; type++)
    {
        if ( gadgetHeader.npart[type]<=0 ) continue;
        char buf[500];
        snprintf( buf, sizeof(buf), "/PartType%d", type );
        Group *group = new Group( file->openGroup(buf) );

        DataSet dataset = group->openDataSet("Coordinates");
        HDF5_checkParticleDataset( dataset, buf, "Coordinates", gadgetHeader.npart[type], NO_DIM, file->getFileName().c_str() );

        HDF5_readDataset( dataset, &(positions[dataOffset]), POS_H5_TYPE, file->getFileName() );
        delete group;

        dataOffset += gadgetHeader.npart[type] * NO_DIM;
    }
    message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
}

// read the masses (or weights) if different
static void HDF5_readMassesBlock(H5File *file,
                                 Read_data<Real> *readData,
                                 Gadget_header const &gadgetHeader,
                                 User_options &userOptions,
                                 size_t const numberParticlesRead,
                                 MESSAGE::Message &message)
{
    if ( not userOptions.readParticleData[1] ) return;
    Real *weights = readData->weight();
    size_t dataOffset = numberParticlesRead;
    message << "\t reading the particles masses ... " << MESSAGE::Flush;
    for(int type=0; type<6; type++)
    {
        if ( gadgetHeader.npart[type]<=0 ) continue;
        if ( gadgetHeader.mass[type]!=0. )          // common mass given in header
        {
            Real mass = gadgetHeader.mass[type];
            for (size_t j=dataOffset; j<dataOffset+gadgetHeader.npart[type]; ++j)
                weights[j] = mass;
        }
        else                                        // per-particle masses in a dataset
        {
            char buf[500];
            snprintf( buf, sizeof(buf),  "/PartType%d", type );
            Group *group = new Group( file->openGroup(buf) );

            // Gadget writes 'Mass'; IllustrisTNG and most GADGET-4 outputs write 'Masses'
            char const *massName = ( H5Lexists(group->getId(), "Mass", H5P_DEFAULT) > 0 ) ? "Mass" : "Masses";
            if ( H5Lexists(group->getId(), massName, H5P_DEFAULT) <= 0 )
                throwError( "The header gives no common mass for particle type ", type, " (MassTable = 0), but neither a 'Mass' nor a 'Masses' dataset exists in '", buf, "'." );
            DataSet dataset = group->openDataSet(massName);
            HDF5_checkParticleDataset( dataset, buf, massName, gadgetHeader.npart[type], 0, file->getFileName().c_str() );

            HDF5_readDataset( dataset, &(weights[dataOffset]), REAL_H5_TYPE, file->getFileName() );
            delete group;
        }
        dataOffset += gadgetHeader.npart[type];
    }
    message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
}

// read the velocities
static void HDF5_readVelocitiesBlock(H5File *file,
                                     Read_data<Real> *readData,
                                     Gadget_header const &gadgetHeader,
                                     User_options &userOptions,
                                     size_t const numberParticlesRead,
                                     MESSAGE::Message &message)
{
    if ( not userOptions.readParticleData[2] ) return;
    Real *velocities = readData->velocity();
    size_t dataOffset = numberParticlesRead * NO_DIM;
    bool const swift = HDF5_isSwift( file );
    message << "\t reading the particles velocities" << (swift ? " (SWIFT's peculiar velocities, times a^(-1/2))" : "") << " ... " << MESSAGE::Flush;
    for(int type=0; type<6; type++)
    {
        if ( gadgetHeader.npart[type]<=0 ) continue;
        char buf[500];
        snprintf( buf, sizeof(buf), "/PartType%d", type );
        Group *group = new Group( file->openGroup(buf) );

        DataSet dataset = group->openDataSet("Velocities");
        HDF5_checkParticleDataset( dataset, buf, "Velocities", gadgetHeader.npart[type], NO_DIM, file->getFileName().c_str() );

        HDF5_readDataset( dataset, &(velocities[dataOffset]), REAL_H5_TYPE, file->getFileName() );
        delete group;

        // SWIFT's velocities are peculiar (a dx/dt): stored in Gadget's convention (a^(-1/2) times that), which the
        // grids and their readers assume
        if ( swift and gadgetHeader.time > 0. )
        {
            Real const f = Real( 1. / std::sqrt( gadgetHeader.time ) );
            for (size_t j = dataOffset; j < dataOffset + size_t(gadgetHeader.npart[type]) * NO_DIM; ++j)
                velocities[j] *= f;
        }

        dataOffset += gadgetHeader.npart[type] * NO_DIM;
    }
    message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
}

// read the gas temperature (gas particles only) and store it mass-weighted as a scalar field
static void HDF5_readGasTemperatureBlock(H5File *file,
                                         Read_data<Real> *readData,
                                         Gadget_header const &gadgetHeader,
                                         User_options &userOptions,
                                         size_t const numberParticlesRead,
                                         MESSAGE::Message &message,
                                         int &noScalarsRead)
{
    if ( not (userOptions.readParticleData[3] and gadgetHeader.npart[0]>0) ) return;
    if ( not userOptions.scalarDataset.empty() ) return;   // '--scalar-dataset' replaces the default scalar
    message << "\t reading the gas temperature ..." << MESSAGE::Flush;
    Group *group = new Group( file->openGroup( "/PartType0" ) );
    DataSet dataset = group->openDataSet("Temperature");
    HDF5_checkParticleDataset( dataset, "/PartType0", "Temperature", gadgetHeader.npart[0], 0, file->getFileName().c_str() );
    Real *tempData = new Real[ gadgetHeader.npart[0] ];
    HDF5_readDataset( dataset, tempData, REAL_H5_TYPE, file->getFileName() );
    delete group;

    // store the mass-weighted temperature as a scalar field
    Real *scalar = readData->scalar();
    Real *weights = readData->weight();
    size_t dataOffset = numberParticlesRead;
    for (size_t i=0; i<size_t(gadgetHeader.npart[0]); ++i)
    {
        size_t index1 = dataOffset + i;
        size_t index2 = index1 * NO_SCALARS + noScalarsRead;
        scalar[index2] = weights[index1] * tempData[i];
    }

    delete[] tempData;
    noScalarsRead += 1;
    message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
}


// '--scalar-dataset NAME': read '/PartTypeN/NAME' of every selected species as scalar component 0,
// raw (one value per particle, NOT mass-weighted: the estimators interpolate it as an intensive
// per-particle value, like the velocity). A missing dataset is an error, not a silent zero field.
static void HDF5_readScalarDatasetBlock(H5File *file,
                                        Read_data<Real> *readData,
                                        Gadget_header const &gadgetHeader,
                                        User_options &userOptions,
                                        size_t const numberParticlesRead,
                                        MESSAGE::Message &message,
                                        int &noScalarsRead)
{
    if ( userOptions.scalarDataset.empty() ) return;
    message << "\t reading the scalar dataset '" << userOptions.scalarDataset << "' ... " << MESSAGE::Flush;
    Real *scalar = readData->scalar();
    size_t dataOffset = numberParticlesRead;
    for (int type=0; type<6; type++)
    {
        if ( gadgetHeader.npart[type]<=0 ) continue;
        char buf[500];
        snprintf( buf, sizeof(buf), "/PartType%d", type );
        Group *group = new Group( file->openGroup(buf) );
        if ( H5Lexists(group->getId(), userOptions.scalarDataset.c_str(), H5P_DEFAULT) <= 0 )
        {
            delete group;
            throwError( "'--scalar-dataset ", userOptions.scalarDataset, "': no such dataset in '", buf,
                        "' of the input file." );
        }
        DataSet dataset = group->openDataSet( userOptions.scalarDataset.c_str() );
        hsize_t dims[2] = {0, 0};
        int const rank = dataset.getSpace().getSimpleExtentNdims();
        if ( rank == 1 ) dataset.getSpace().getSimpleExtentDims( dims );
        if ( rank != 1 or dims[0] != hsize_t(gadgetHeader.npart[type]) )
        {
            delete group;
            throwError( "'--scalar-dataset " + userOptions.scalarDataset + "' in '" + std::string(buf)
                        + "' must hold exactly one value per particle (a 1-D dataset of "
                        + std::to_string( gadgetHeader.npart[type] ) + " entries)." );
        }
        std::vector<Real> values( size_t(gadgetHeader.npart[type]) );
        HDF5_readDataset( dataset, values.data(), REAL_H5_TYPE, file->getFileName() );
        delete group;
        for (size_t i=0; i<values.size(); ++i)
            scalar[ (dataOffset + i) * NO_SCALARS + noScalarsRead ] = values[i];
        dataOffset += gadgetHeader.npart[type];
    }
    noScalarsRead += 1;
    message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
}


// Reads the Gadget particle data from a single HDF5 file (one of possibly several per snapshot).
void HDF5_readGadgetData(std::string filename,
                         Read_data<Real> *readData,
                         User_options &userOptions,
                         int const fileIndex,
                         size_t *numberParticlesRead)
{
    MESSAGE::Message message( userOptions.verboseLevel );

    Gadget_header gadgetHeader;
    HDF5_readGadgetHeader( filename, &gadgetHeader );

    // keep only the species of interest
    for (int i=0; i<6; ++i)
        if ( not userOptions.readParticleSpecies[i] )
            gadgetHeader.npart[i] = 0;


    H5File *file = HDF5_openReadOnly( filename, "snapshot file" );
    Group *group;


    HDF5_readCoordinatesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );
    HDF5_readMassesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );
    HDF5_readVelocitiesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );



#ifdef PHASE_SPACE
    // particle IDs are needed to match particles against a separate Lagrangian file
    {
        size_t dataOffset = *numberParticlesRead;
        message << "\t reading ParticleIDs ... " << MESSAGE::Flush;
        for(int type=0; type<6; type++)
        {
            if ( gadgetHeader.npart[type]<=0 ) continue;
            char buf[500];
            snprintf( buf, sizeof(buf), "/PartType%d", type );
            group = new Group( file->openGroup(buf) );
            DataSet dataset = group->openDataSet("ParticleIDs");
            HDF5_checkParticleDataset( dataset, buf, "ParticleIDs", gadgetHeader.npart[type], 0, filename.c_str() );
            HDF5_readDataset( dataset, &(readData->_particleIDs[dataOffset]), PredType::NATIVE_UINT64, file->getFileName() );
            delete group;
            dataOffset += gadgetHeader.npart[type];
        }
        message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
    }

    // InitialCoordinates may be absent if Lagrangian positions come from a separate --ps-lagrangian-input file
    if ( readData->_lagrangianPosition._assigned )
    {
        Real *lagPositions = readData->lagrangianPosition();
        size_t dataOffset = (*numberParticlesRead) * NO_DIM;
        bool success = true;
        for(int type=0; type<6; type++)
        {
            if ( gadgetHeader.npart[type]<=0 ) continue;
            char buf[500];
            snprintf( buf, sizeof(buf), "/PartType%d", type );
            group = new Group( file->openGroup(buf) );

            if ( H5Lexists(group->getId(), "InitialCoordinates", H5P_DEFAULT) <= 0 )
            {
                delete group;
                message << "\t No 'InitialCoordinates' dataset found (will use --ps-lagrangian-input).\n" << MESSAGE::Flush;
                success = false;
                break;
            }

            DataSet dataset = group->openDataSet("InitialCoordinates");
            HDF5_checkParticleDataset( dataset, buf, "InitialCoordinates", gadgetHeader.npart[type], NO_DIM, filename.c_str() );
            HDF5_readDataset( dataset, &(lagPositions[dataOffset]), REAL_H5_TYPE, file->getFileName() );
            delete group;
            dataOffset += gadgetHeader.npart[type] * NO_DIM;
        }
        if (success)
        {
            message << "\t reading the Lagrangian positions ... " << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n" << MESSAGE::Flush;
            readData->_lagrangianPositionPopulated = true;
        }
    }
#endif

    int noScalarsRead = 0;
    HDF5_readGasTemperatureBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message, noScalarsRead );
    HDF5_readScalarDatasetBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message, noScalarsRead );


    delete file;
    for (int i=0; i<6; ++i)
        (*numberParticlesRead) += gadgetHeader.npart[i];
}






// Counts the particles in a Gadget snapshot split across multiple HDF5 files.
void HDF5_countGadgetParticleNumber(std::string filenameRoot,
                                    int const noFiles,
                                    int const verboseLevel,
                                    size_t numberTotalParticles[])
{
    for (int i=0; i<6; ++i)
        numberTotalParticles[i] = 0;

    for (int i=0; i<noFiles; ++i)
    {
        Gadget_header gadgetHeader;
        std::string fileName = gadgetHeader.filename( filenameRoot, i );

        HDF5_readGadgetHeader( fileName, &gadgetHeader );

        for (int j=0; j<6; ++j)
            numberTotalParticles[j] += gadgetHeader.npart[j];
    }
    
    MESSAGE::Message message( verboseLevel );
    message << "The data is in " << MESSAGE::cMagenta() << noFiles << MESSAGE::cReset()
            << " files and contains the following number of particles: " << MESSAGE::cMagenta()
            << numberTotalParticles[0] << " + "  << numberTotalParticles[1] << " + "  << numberTotalParticles[2] << " + "  << numberTotalParticles[3] << " + "  << numberTotalParticles[4] << " + "  << numberTotalParticles[5]
            << MESSAGE::cReset() << " .\n" << MESSAGE::Flush;
}




// Reads the Gadget header for one snapshot, initializes the corresponding userOptions values and counts the particles of
// the requested species.
void HDF5_gadgetCounts(std::string filename,
                       User_options *userOptions,
                       Gadget_header *gadgetHeader,
                       size_t *noParticles)
{
    MESSAGE::Message message( userOptions->verboseLevel );
    std::string fileName = filename;
    bool singleFile = true;

    if ( not bfs::exists(fileName) ) // a missing root file means the input is split across several files
    {
        fileName = gadgetHeader->filename( filename, 0 );
        singleFile = false;
    }


    HDF5_readGadgetHeader( fileName, gadgetHeader );


    // box coordinates + HubbleParam defaults from the header (shared, gadget_reader_header.cc)
    gadgetHeaderDefaults( gadgetHeader, userOptions, message );


    // total number of particles across the file(s)
    size_t numberTotalParticles[6];
    if ( singleFile )
    {
        gadgetHeader->num_files = 1;
        for (int i=0; i<6; ++i)
            numberTotalParticles[i] = gadgetHeader->npart[i];
        HDF5_refuseSnapshotPart( fileName, *userOptions );
    }
    else
        HDF5_countGadgetParticleNumber( filename, gadgetHeader->num_files, userOptions->verboseLevel, numberTotalParticles );

    // keep only the species the user requested
    *noParticles = 0;
    for (int i=0; i<6; ++i)
    {
        if ( not userOptions->readParticleSpecies[i] )
            numberTotalParticles[i] = 0;
        *noParticles += numberTotalParticles[i];
    }
    MESSAGE::Message( MESSAGE::brief( userOptions->verboseLevel ) )
            << "Reading " << MESSAGE::cMagenta() << *noParticles << MESSAGE::cReset() << " particle data from the input file."
            << MESSAGE::Flush;
    MESSAGE::Message( MESSAGE::shortOnly( userOptions->verboseLevel ) ) << "\n" << MESSAGE::Flush;
    message << " These particles are made from the particle species: "
            << MESSAGE::cMagenta() << numberTotalParticles[0] << " + "  << numberTotalParticles[1] << " + "  << numberTotalParticles[2] << " + "  << numberTotalParticles[3] << " + "  << numberTotalParticles[4] << " + "  << numberTotalParticles[5]
            << MESSAGE::cReset() << " .\n" << MESSAGE::Flush;
}


// Checks that the 'readParticleData' and 'readParticleSpecies' options make sense for these 'noParticles' particles.
void HDF5_checkGadgetSelection(User_options const *userOptions,
                               size_t const noParticles)
{
    if ( not userOptions->readParticleData[0] )
        throwError( "The program needs the particle position information to be able to interpolate the fields on a grid. Please add '1' to the integer number giving the data blocks to be read from the input Gadget snapshot." );
    if ( not userOptions->readParticleData[1] )
    {
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "You selected not to read the Gadget particle masses. This means that the program will treat all particles as having the same weight (mass)." << MESSAGE::EndWarning;
    }
    if ( noParticles<=0 )
        throwError( "Please select again the particle species that you would like to read from the Gadget file. There are no particles in the current selection!" );
#ifdef SCALAR
    int noScalars = 0;
    for (size_t i=3; i<userOptions->readParticleData.size(); ++i)
        if ( userOptions->readParticleData[i] )
            noScalars += 1;
    if ( noScalars>NO_SCALARS )
        throwError( "You asked for too many scalars to be read from the file using the input data option. Either ask for less scalar quantities or increase the number of scalar field components using the Makefile option '-DNO_SCALARS'. You asked for ", noScalars, " scalar components, but 'NO_SCALARS' is only ", NO_SCALARS, "." );
#endif
}



// ... and allocates the general reader's arrays for them.
void HDF5_initializeGadget(std::string filename,
                           Read_data<Real> *readData,
                           User_options *userOptions,
                           Gadget_header *gadgetHeader,
                           size_t *noParticles)
{
    HDF5_gadgetCounts( filename, userOptions, gadgetHeader, noParticles );

    // allocate memory for the particle data
    if ( userOptions->readParticleData[0] )
        readData->position( *noParticles );
    if ( userOptions->readParticleData[1] )
        readData->weight( *noParticles );    // weights = particle masses
#ifdef VELOCITY
    if ( userOptions->readParticleData[2] )
        readData->velocity( *noParticles );
#endif
#ifdef SCALAR
    int noScalars = 0;
    for (size_t i=3; i<userOptions->readParticleData.size(); ++i)
        if ( userOptions->readParticleData[i] )
            noScalars += 1;
    if ( noScalars>0 )
        readData->scalar( *noParticles );
#endif
#ifdef PHASE_SPACE
    readData->lagrangianPosition( *noParticles );
    readData->_particleIDs.resize( *noParticles );  // for ID-based Lagrangian matching
#endif

    HDF5_checkGadgetSelection( userOptions, *noParticles );
}



// Reads the Gadget data from single or multiple HDF5 files.
void HDF5_readGadgetFile(std::string filename,
                         Read_data<Real> *readData,
                         User_options *userOptions)
{
    MESSAGE::Message message( userOptions->verboseLevel );

    Gadget_header gadgetHeader;
    size_t noParticles = 0;
    HDF5_initializeGadget( filename, readData, userOptions, &gadgetHeader, &noParticles );


    size_t numberParticlesRead = 0;
    std::string fileName;
    for (int i=0; i<gadgetHeader.num_files; ++i)
    {
        fileName = gadgetHeader.filename( filename, i );
        message << "Reading GADGET snapshot file '" << MESSAGE::cBlue() << fileName << MESSAGE::cReset()
                << "' which is file " << i+1 << " of " << gadgetHeader.num_files << " files...\n" << MESSAGE::Flush;

        HDF5_readGadgetData( fileName, readData, *userOptions, i, &numberParticlesRead );
    }
}







// Reads HI Gadget data from 2 HDF5 files: the first gives the gas content, the second the HI fraction.
// Reads one of possibly several files per snapshot.
void HDF5_readGadgetData_HI(std::string filename,
                            std::string h1FileName,
                            Read_data<Real> *readData,
                            User_options &userOptions,
                            int const fileIndex,
                            size_t *numberParticlesRead)
{
    MESSAGE::Message message( userOptions.verboseLevel );

    Gadget_header gadgetHeader;
    HDF5_readGadgetHeader( filename, &gadgetHeader );

    // keep only the species of interest
    for (int i=0; i<6; ++i)
        if ( not userOptions.readParticleSpecies[i] )
            gadgetHeader.npart[i] = 0;


    H5File *file = HDF5_openReadOnly( filename, "snapshot file" );        // gas data
    Group *group;
    H5File *file2 = HDF5_openReadOnly( h1FileName, "HI fraction file" ); // HI fraction


    HDF5_readCoordinatesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );
    HDF5_readMassesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );


    // convert the gas mass to HI mass using the HI fraction (gas particles only)
    if ( gadgetHeader.npart[0]>0 )
    {
        message << "\t reading the HI fraction ... " << MESSAGE::Flush;

        group = new Group( file->openGroup( "/PartType0/ElementAbundance" ) );
        DataSet dataset = group->openDataSet("Hydrogen");
        HDF5_checkParticleDataset( dataset, "/PartType0/ElementAbundance", "Hydrogen", gadgetHeader.npart[0], 0, filename.c_str() );
        float *hydrogenMassFraction = new float[ gadgetHeader.npart[0] ];
        HDF5_readDataset( dataset, hydrogenMassFraction, PredType::NATIVE_FLOAT, filename );
        delete group;
        
        group = new Group( file2->openGroup( "/PartType0" ) );
        DataSet datasetMolecular = group->openDataSet("MolecularHydrogenMassFraction");
        DataSet datasetHydrogen = group->openDataSet("HydrogenOneFraction");
        HDF5_checkParticleDataset( datasetMolecular, "/PartType0", "MolecularHydrogenMassFraction", gadgetHeader.npart[0], 0, h1FileName.c_str() );
        HDF5_checkParticleDataset( datasetHydrogen, "/PartType0", "HydrogenOneFraction", gadgetHeader.npart[0], 0, h1FileName.c_str() );
        
        float *molecularMassFraction = new float[ gadgetHeader.npart[0] ];
        HDF5_readDataset( datasetMolecular, molecularMassFraction, PredType::NATIVE_FLOAT, h1FileName );
        float *hydrogenOneFraction   = new float[ gadgetHeader.npart[0] ];
        HDF5_readDataset( datasetHydrogen, hydrogenOneFraction, PredType::NATIVE_FLOAT, h1FileName );
        delete group;


        // HI mass = gas mass * hydrogen fraction * atomic (non-molecular) fraction * HI fraction
        Real *weights = readData->weight();
        size_t dataOffset = (*numberParticlesRead);
        for (size_t i=0; i<size_t(gadgetHeader.npart[0]); ++i)
        {
            size_t index = dataOffset + i;
            weights[index] *= hydrogenMassFraction[i] * (float(1.)-molecularMassFraction[i]) * hydrogenOneFraction[i];
            weights[index] = weights[index]<float(0.) ? float(0.) : weights[index];
        }
        
        delete[] hydrogenMassFraction;
        delete[] molecularMassFraction;
        delete[] hydrogenOneFraction;
        message << MESSAGE::cGreen() << "Done" << MESSAGE::cReset() << "\n";
    }
    
    
    HDF5_readVelocitiesBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message );


    int noScalarsRead = 0;
    HDF5_readGasTemperatureBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message, noScalarsRead );
    HDF5_readScalarDatasetBlock( file, readData, gadgetHeader, userOptions, *numberParticlesRead, message, noScalarsRead );


    delete file;
    delete file2;
    for (int i=0; i<6; ++i)
        (*numberParticlesRead) += gadgetHeader.npart[i];
}



// Reads HI data from single or multiple HDF5 files; reads the HI mass, not the gas mass.
void HDF5_readGadgetFile_HI(std::string filename,
                            Read_data<Real> *readData,
                            User_options *userOptions)
{
    MESSAGE::Message message( userOptions->verboseLevel );
    message << "Reading the HI mass fraction from an HDF5 file ...\n" << MESSAGE::Flush;

    Gadget_header gadgetHeader;
    size_t noParticles = 0;
    HDF5_initializeGadget( filename, readData, userOptions, &gadgetHeader, &noParticles );

    // HI content is defined only for gas, so reject any other requested species
    bool otherSpecies = false;
    for (int i=1; i<6; ++i)
        if ( userOptions->readParticleSpecies[i] )     // [i]: every species but gas (type 0)
            otherSpecies = true;
    if ( otherSpecies )
        throwError( "You asked for the function that reads in the HI data yet you also asked for reading other particle species. This does not make sense." );
    if ( userOptions->additionalOptions.empty() )
        throwError( "You need to give the name of the HDF5 files giving the Urchin HI fraction if you want to compute the HI mass distribution. This is inserted using the '--reader-options' program option." );


    size_t numberParticlesRead = 0;
    std::string fileName, h1FractionFile;
    for (int i=0; i<gadgetHeader.num_files; ++i)
    {
        fileName = gadgetHeader.filename( filename, i );
        h1FractionFile = gadgetHeader.filename( userOptions->additionalOptions[0], i );
        message << "Reading GADGET snapshot file '" << fileName << "' and the HI fraction file '" << h1FractionFile << "' which are files " << i+1 << " of " << gadgetHeader.num_files << " files ...\n" << MESSAGE::Flush;
        
        HDF5_readGadgetData_HI( fileName, h1FractionFile, readData, *userOptions, i, &numberParticlesRead );
    }
}






#endif





