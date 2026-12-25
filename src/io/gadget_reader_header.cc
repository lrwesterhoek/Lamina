/*
 *  Copyright (c) 2013       Marius Cautun
 *
 *                           Institute for Computational Cosmology
 *                           Durham University, Durham, UK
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
 
 
// The 256-byte Gadget snapshot header (standard layout), with helpers for file naming and printing; gadget_binary.h reads
// it from a binary file.
struct Gadget_header
{
    int      npart[6];
    double   mass[6];
    double   time;
    double   redshift;
    int      flag_sfr;
    int      flag_feedback;
    int      npartTotal[6];
    int      flag_cooling;
    int      num_files;
    double   BoxSize;
    double   Omega0;
    double   OmegaLambda;
    double   HubbleParam;
    char     fill[256- 6*4- 6*8- 2*8- 2*4- 6*4- 2*4 - 4*8];  // fills to 256 Bytes


    // file name for snapshot file 'fileNumber'; fileRoot must contain a '%i' or '%s' for multiple files
    std::string filename(std::string fileRoot, int const fileNumber, bool checkFileExists=true )
    {
        char buf[500];
        snprintf( buf, sizeof(buf), fileRoot.c_str(), fileNumber );
        std::string fileName( buf );
        if ( not bfs::exists(fileName) and checkFileExists )
            throwError( "There is no snapshot '" + fileName + "': check its name." );
        return fileName;
    }

    // Prints the Gadget header contents to stdout.
    void print()
    {
        std::cout << "\nThe header of the Gadget file contains the following info:\n"
            << "npart[6]     =  " << npart[0] << "  " << npart[1] << "  " << npart[2] << "  " << npart[3] << "  " <<  npart[4] << "  " <<  npart[5] << "\n"
            << "mass[6]      =  " << mass[0] << "  " << mass[1] << "  " << mass[2] << "  " << mass[3] << "  " << mass[4] << "  " << mass[5] << "\n"
            << "time         =  " << time << "\n"
            << "redshift     =  " << redshift << "\n"
            << "flag_sfr     =  " << flag_sfr << "\n"
            << "flag_feedback=  " << flag_feedback << "\n"
            << "npartTotal[6]=  " << npartTotal[0] << "  " << npartTotal[1] << "  " << npartTotal[2] << "  " << npartTotal[3] << "  " << npartTotal[4] << "  " << npartTotal[5] << "  " << "\n"
            << "flag_cooling =  " << flag_cooling << "\n"
            << "num_files    =  " << num_files << "\n"
            << "BoxSize      =  " << BoxSize << "\n"
            << "Omega0       =  " << Omega0 << "\n"
            << "OmegaLambda  =  " << OmegaLambda << "\n"
            << "h            =  " << HubbleParam << "\n\n";
    }
};



// Post-header setup shared by the binary and HDF5 Gadget initializers: default the box
// coordinates from the header unless the user supplied them, and keep the header's HubbleParam and scale factor
// (recorded with PS-DTFE's globals for a resume).
void gadgetHeaderDefaults(Gadget_header *gadgetHeader,
                          User_options *userOptions,
                          MESSAGE::Message &message)
{
    // set the box coordinates from the header unless the user supplied them
    if ( not userOptions->userGivenBoxCoordinates )
    {
        for (size_t i=0; i<NO_DIM; ++i)
        {
            userOptions->boxCoordinates[2*i] = 0.;                    // left edge of the full box
            userOptions->boxCoordinates[2*i+1] = gadgetHeader->BoxSize;// right edge of the full box
        }
    }
    else
        message << "The box coordinates were set by the user using the program options. The program will keep this values and will NOT use the box length information from the Gadget file!" << MESSAGE::Flush;

    if ( userOptions->hubbleParam < Real(0.) && gadgetHeader->HubbleParam > 0. )
        userOptions->hubbleParam = Real(gadgetHeader->HubbleParam);
    if ( userOptions->scaleFactor < Real(0.) && gadgetHeader->time > 0. )      // Gadget 'time' for snapshots
        userOptions->scaleFactor = Real(gadgetHeader->time);
}


// Ends the run on a file that was given by its own name and is one of a snapshot in several: its header counts more particles,
// of the kinds that are read, than it holds. (A file merged from the parts may still give their number, but it holds every
// particle; a header without totals gives zeros.)
void refuseSnapshotPart(std::string const &file, int const numFiles, double const here[6], double const all[6],
                        User_options const &userOptions)
{
    double have = 0., of = 0.;
    for (int i=0; i<6; ++i)
        if ( userOptions.readParticleSpecies[i] )
        {
            have += here[i];
            of += std::max( here[i], all[i] );
        }
    if ( numFiles <= 1 or not ( have < of ) ) return;
    // the name that stands for them all: '%i' ('%03i' for a number filled up with zeros) in place of the last number
    size_t end = file.size();
    for (std::string const ext : { ".hdf5", ".h5", ".hdf" })
        if ( end == file.size() and end > ext.size() and file.compare( end - ext.size(), ext.size(), ext ) == 0 ) end -= ext.size();
    size_t at = end;
    while ( at > 0 and file[at-1] >= '0' and file[at-1] <= '9' ) --at;
    std::string const number = end - at > 1 and file[at] == '0' ? "%0" + std::to_string( end - at ) + "i" : "%i";
    throwError( "'" + file + "' is one of a snapshot's " + std::to_string( numFiles ) + " files: it holds " + std::to_string( (long long)have )
                + " of the " + std::to_string( (long long)of ) + " particles. Give the name with '%i' for the file's number"
                + ( at < end ? ", '" + file.substr( 0, at ) + number + file.substr( end ) + "'" : "" ) + ", and all of them are read." );
}
