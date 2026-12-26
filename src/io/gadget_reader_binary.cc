/*
 *  Copyright (c) 2021       Marius Cautun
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



/* Reader for binary Gadget snapshot files; which particles and properties are read is controlled by the program options.
The file format itself is in ../gadget_binary.h. */


// Opens a binary Gadget file; one that cannot be read ends the run with an error that names it.
static gadgetbin::Reader openGadgetBinary(std::string const &fileName)
{
    try { return gadgetbin::Reader( fileName, NO_DIM ); }
    catch ( std::exception const &e ) { throwError( std::string( "The GADGET snapshot file " ) + e.what() ); }
    throw;      // (throwError does not return)
}

// Whether a file has a block; a damaged one ends the run.
static bool hasGadgetBlock(gadgetbin::Reader const &file, gadgetbin::Reader::Block const block)
{
    try { return file.has( block ); }
    catch ( std::exception const &e ) { throwError( std::string( "The GADGET snapshot file " ) + e.what() ); }
    throw;
}

// One block of the requested species of a file, one species after the other from 'out' on (in values), as T.
template <typename T>
static void readGadgetBlock(gadgetbin::Reader &file,
                            gadgetbin::Reader::Block const block,
                            std::vector<int> const &species,
                            int const valuesPerParticle,
                            T *out)
{
    try
    {
        if ( block != gadgetbin::Reader::Masses ) file.require( block );   // (the header may give the masses)
        for (int i=0; i<6; ++i)
        {
            if ( not species[i] or file.header().npart[i]==0 ) continue;
            if ( file.holds( block, i ) ) file.read( block, i, out );
            out += size_t(file.header().npart[i]) * valuesPerParticle;
        }
    }
    catch ( std::exception const &e ) { throwError( std::string( "The GADGET snapshot file " ) + e.what() ); }
}


// Ends the run on one file of a snapshot in several that was given by its own name (refuseSnapshotPart).
static void refuseGadgetPart(gadgetbin::Reader const &file, User_options const &userOptions)
{
    double here[6], all[6];
    for (int i=0; i<6; ++i)
    {
        here[i] = file.header().npart[i];
        all[i] = double( file.total( i ) );
    }
    refuseSnapshotPart( file.path(), file.header().num_files, here, all, userOptions );
}


// Counts the particles per species over the files of a snapshot.
static void countGadgetParticleNumber(std::string filenameRoot,
                                      int const noFiles,
                                      int const verboseLevel,
                                      size_t numberTotalParticles[])
{
    for (int i=0; i<6; ++i)
        numberTotalParticles[i] = 0;
    for (int i=0; i<noFiles; ++i)
    {
        gadgetbin::Reader file = openGadgetBinary( Gadget_header().filename( filenameRoot, i ) );
        for (int j=0; j<6; ++j)
            numberTotalParticles[j] += file.header().npart[j];
    }

    MESSAGE::Message message( verboseLevel );
    message << "The data is in " << noFiles << " files and contains the following number of particles: " << numberTotalParticles[0] << " + "  << numberTotalParticles[1] << " + "  << numberTotalParticles[2] << " + "  << numberTotalParticles[3] << " + "  << numberTotalParticles[4] << " + "  << numberTotalParticles[5] << " .\n" << MESSAGE::Flush;
}


// Reads the Gadget header of the first input file and sets everything needed to read the data:
// number of files, box dimensions, particle count, and memory allocation.
template <typename T>
void initializeGadget(std::string filename,
                      Read_data<T> *readData,
                      User_options *userOptions,
                      Gadget_header *gadgetHeader,
                      size_t *noParticles)
{
    MESSAGE::Message message( userOptions->verboseLevel );
    bool const singleFile = bfs::exists( filename );    // a missing root file means the input is split across several files
    gadgetbin::Reader file = openGadgetBinary( singleFile ? filename : gadgetHeader->filename( filename, 0 ) );
    static_assert( sizeof(Gadget_header) == sizeof(gadgetbin::Header), "one header layout" );
    std::memcpy( static_cast<void *>(gadgetHeader), &file.header(), sizeof(gadgetbin::Header) );
    if ( file.swapped() )
        message << "Detected that the input data file has a different endianness than the current system. The program will automatically change endianness for the data!" << MESSAGE::Flush;

    // Only 4 (float) and 8 (double) bytes/value exist. Some writers store inconsistent record markers (e.g. npart*36-byte
    // markers around a float32 velocity block): warn and read float32, the standard Gadget width.
    for (auto const &[block, name] : { std::pair( gadgetbin::Reader::Positions, "position" ), std::pair( gadgetbin::Reader::Velocities, "velocity" ) })
        if ( file.odd_length( block ) )
        {
            MESSAGE::Warning warning( userOptions->verboseLevel );
            warning << "The " << name << " block's record marker implies " << file.stated_width( block ) << " bytes per value, but only 4 (float) or 8 (double) exist -- the file's record markers are inconsistent. Assuming float32." << MESSAGE::EndWarning;
        }


    // box coordinates + HubbleParam defaults from the header (shared, gadget_reader_header.cc)
    gadgetHeaderDefaults( gadgetHeader, userOptions, message );


    // total number of particles across the file(s)
    size_t numberTotalParticles[6];
    if ( singleFile )
    {
        gadgetHeader->num_files = 1;
        for (int i=0; i<6; ++i)
            numberTotalParticles[i] = gadgetHeader->npart[i];
        refuseGadgetPart( file, *userOptions );
    }
    else
        countGadgetParticleNumber( filename, gadgetHeader->num_files, userOptions->verboseLevel, numberTotalParticles );

    // keep only the species the user requested
    *noParticles = 0;
    for (int i=0; i<6; ++i)
    {
        if ( not userOptions->readParticleSpecies[i] )
            numberTotalParticles[i] = 0;
        *noParticles += numberTotalParticles[i];
    }
    MESSAGE::Message( MESSAGE::brief( userOptions->verboseLevel ) )
            << "Reading " << *noParticles << " particle data from the input file."
            << MESSAGE::Flush;
    MESSAGE::Message( MESSAGE::shortOnly( userOptions->verboseLevel ) ) << "\n" << MESSAGE::Flush;
    message << " These particles are made from the particle species: " << numberTotalParticles[0] << " + "  << numberTotalParticles[1] << " + "  << numberTotalParticles[2] << " + "  << numberTotalParticles[3] << " + "  << numberTotalParticles[4] << " + "  << numberTotalParticles[5] << " .\n" << MESSAGE::Flush;



    // allocate memory for the particle data
    message << "Allocating memory for: positions... " << MESSAGE::Flush;
    if ( userOptions->readParticleData[0] )
        readData->position( *noParticles );
    message << "weights... " << MESSAGE::Flush;
    if ( userOptions->readParticleData[1] )
        readData->weight( *noParticles );    // weights = particle masses
#ifdef VELOCITY
    message << "velocity... " << MESSAGE::Flush;
    if ( userOptions->readParticleData[2] )
        readData->velocity( *noParticles );
#endif
#ifdef SCALAR
    message << "scalars... " << MESSAGE::Flush;
    int noScalars = 0;
    for (size_t i=3; i<userOptions->readParticleData.size(); ++i)
        if ( userOptions->readParticleData[i] )
            noScalars += 1;
    if ( noScalars>0 )
    {
        // the one scalar of a binary snapshot is its gas' internal energy: other particles have none
        if ( not userOptions->scalarDataset.empty() )
            throwError( "'--scalar-dataset ", userOptions->scalarDataset, "' reads a dataset of an HDF5 snapshot; '", filename, "' is a binary one." );
        if ( numberTotalParticles[0]==0 and ( userOptions->uField.selectedScalar() or userOptions->aField.selectedScalar() or userOptions->psPtsScalar ) )
            throwError( "The scalar field of a binary GADGET snapshot is the internal energy of its gas, and there is no gas among the particles read from '", filename, "'." );
        Real *scalar = readData->scalar( *noParticles );
        std::fill( scalar, scalar + *noParticles * NO_SCALARS, Real(0) );
    }
#endif
#ifdef PHASE_SPACE
    // the IDs: for the match to the initial positions ('--ps-lagrangian-input') or the lattice sites ('--ps-lattice-ids')
    readData->lagrangianPosition( *noParticles );
    readData->_particleIDs.resize( *noParticles );
#endif
    message << "Done.\n";

    // check that the 'readParticleData' and 'readParticleSpecies' options make sense
    if ( not userOptions->readParticleData[0] )
        throwError( "The program needs the particle position information to be able to interpolate the fields on a grid. Please add '1' to the integer number giving the data blocks to be read from the input Gadget snapshot." );
    if ( not userOptions->readParticleData[1] )
    {
        MESSAGE::Warning warning( userOptions->verboseLevel );
        warning << "You selected not to read the Gadget particle masses. This means that the program will treat all particles as having the same weight (mass)." << MESSAGE::EndWarning;
    }
    if ( (*noParticles)<=0 )
        throwError( "Please select again the particle species that you would like to read from the Gadget file. There are no particles in the current selection!" );
}



// Reads the gadget data from a single file (called once per file when reading a multi-file snapshot).
void readGadgetData(std::string fileName,
                    Read_data<Real> *readData,
                    User_options &userOptions,
                    size_t *numberParticlesRead)
{
    using gadgetbin::Reader;
    MESSAGE::Message message( userOptions.verboseLevel );
    Reader file = openGadgetBinary( fileName );
    std::vector<int> const &species = userOptions.readParticleSpecies;
    size_t const first = *numberParticlesRead;

    if ( userOptions.readParticleData[0] )
    {
        message << "\t reading positions of the particles... " << MESSAGE::Flush;
        readGadgetBlock( file, Reader::Positions, species, NO_DIM, readData->position() + first * NO_DIM );
        message << "Done.";
    }
    else
        message << "\n\t (skipping positions)" << MESSAGE::Flush;

#ifdef VELOCITY
    if ( userOptions.readParticleData[2] )
    {
        message << "\n\t reading velocities of the particles... " << MESSAGE::Flush;
        // a file of positions alone will do for a density
        bool const wanted = userOptions.needsVelocities();
        bool readable = false;
        try { readable = file.has( Reader::Velocities ); }
        catch ( std::exception const & ) {}
        if ( wanted or readable )
        {
            readGadgetBlock( file, Reader::Velocities, species, NO_DIM, readData->velocity() + first * NO_DIM );
            message << "Done.";
        }
        else
        {
            size_t n = 0;
            for (int i=0; i<6; ++i) if ( species[i] ) n += size_t(file.header().npart[i]);
            std::fill( readData->velocity() + first * NO_DIM, readData->velocity() + ( first + n ) * NO_DIM, Real(0) );
            message << "the file holds none that can be read, and none is needed.";
        }
    }
    else
#endif
        message << "\n\t (skipping velocities)" << MESSAGE::Flush;

#ifdef PHASE_SPACE
    if ( not hasGadgetBlock( file, Reader::Ids ) )
        throwError( "The GADGET snapshot file '" + fileName + "' holds no particle IDs, which PS-DTFE links each particle to its initial position with." );
    message << "\n\t reading ids of the particles... " << MESSAGE::Flush;
    readGadgetBlock( file, Reader::Ids, species, 1, readData->_particleIDs.data() + first );
    message << "Done.";
#else
    message << "\n\t (skipping ids)" << MESSAGE::Flush;
#endif

    if ( userOptions.readParticleData[1] )
    {
        message << "\n\t reading masses of the particles... " << MESSAGE::Flush;
        Real *weights = readData->weight() + first;
        for (int i=0; i<6; ++i)         // a common mass from the header, else the mass record (below)
        {
            if ( not species[i] ) continue;
            size_t const n = size_t(file.header().npart[i]);
            if ( n > 0 and file.header().mass[i]==0. and not hasGadgetBlock( file, Reader::Masses ) )
                throwError( "The GADGET snapshot file '" + fileName + "' gives no mass for its particles of type ", i, ": neither in the header nor in a mass record." );
            std::fill( weights, weights + n, Real( float( file.header().mass[i] ) ) );
            weights += n;
        }
        readGadgetBlock( file, Reader::Masses, species, 1, readData->weight() + first );
        message << "Done.\n";
    }

    // the internal energy (gas particles only), per unit mass in Gadget, so multiplied by the mass
#ifdef SCALAR
    size_t const nGas = size_t(file.header().npart[0]);
    if ( userOptions.readParticleData[3] and species[0] and nGas>0 )
    {
        if ( not hasGadgetBlock( file, Reader::Energy ) )
            throwError( "The GADGET snapshot file '" + fileName + "' holds no internal energies for its gas particles." );
        message << "\t reading internal energy of the particles... " << MESSAGE::Flush;
        std::vector<float> energy( nGas );
        std::vector<int> const gas = {1, 0, 0, 0, 0, 0};
        readGadgetBlock( file, Reader::Energy, gas, 1, energy.data() );
        Real *scalar = readData->scalar();
        Real *weights = readData->weight();
        float mean = 0;
        for (size_t i=0; i<nGas; ++i)
        {
            size_t const index = (first + i) * NO_SCALARS;
            scalar[index] = weights[first + i] * energy[i];
            mean += scalar[index];
        }
        mean /= nGas;
        message << "\r\t reading internal energy of the particles (mean energy: " << mean << ")... Done.\n";
    }
#endif

    message << "\n";
    for (int i=0; i<6; ++i)
        if ( species[i] )
            (*numberParticlesRead) += file.header().npart[i];
}


// Reads a Gadget snapshot saved in a single or multiple files.
void readGadgetFile(std::string filename,
                    Read_data<Real> *readData,
                    User_options *userOptions)
{
    size_t noParticles;     // total number of particles to read
    Gadget_header gadgetHeader; // header of the first file
    initializeGadget( filename, readData, userOptions, &gadgetHeader, &noParticles );

    MESSAGE::Message message( userOptions->verboseLevel );
    size_t numberParticlesRead = 0;   // running particle count across files
    for (int i=0; i<gadgetHeader.num_files; ++i )
    {
        std::string const fileName = gadgetHeader.num_files == 1 and bfs::exists( filename ) ? filename : gadgetHeader.filename( filename, i );
        message << "Reading GADGET snapshot file '" << fileName << "' which is file " << i+1 << " of " << gadgetHeader.num_files << " files...\n" << MESSAGE::Flush;
        readGadgetData( fileName, readData, *userOptions, &numberParticlesRead );
    }
}
