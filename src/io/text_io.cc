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



/* This file implements functions for reading and writing the data from/to text files. */
#include <cmath>
#include <limits>

// Example reader. Line 1 = particle count; line 2 = box; line 3+ = "posX posY posZ weight" per
// particle (matches demo/example_input_data_from_text_file.txt and the '--input-format 111' help).
// Sized Read_data accessors allocate AND mark the array as assigned -- transferData then copies
// it into every particle -- so only arrays this reader actually fills may be requested.
void readTextFile(std::string filename,
                  Read_data<Real> *readData,
                  User_options *userOptions)
{
    MESSAGE::Message message( userOptions->verboseLevel );
    message << "Reading the input data from the text file '" << filename << "' ... " << MESSAGE::Flush;
    std::fstream inputFile;
    openInputTextFile( inputFile, filename );


    // line 1: particle count; line 2: box coordinates
    size_t noParticles;
    inputFile >> noParticles;
    for (int i=0; i<2*NO_DIM; ++i)
        inputFile >> userOptions->boxCoordinates[i];


    // each particle line is: posX, posY, posZ, weight(=mass). Velocity/scalar arrays are NOT
    // requested: they would be flagged assigned but never filled, and transferData would copy
    // the uninitialized buffers into the particles (the particles' zero defaults apply instead).
    PosReal *positions = readData->position(noParticles);
    Real *weights = readData->weight(noParticles);    // weights = particle/galaxy masses


    for (size_t i=0; i<noParticles; ++i)
    {
        for (int j=0; j<NO_DIM; ++j)
            inputFile >> positions[NO_DIM*i+j];
        inputFile >> weights[i];
    }

    checkFileOperations( inputFile, "read from" );
    inputFile.close();
    message << "Done.\n";
}


// Reads only the particle positions from a text file that contains only the positions.
void readTextFile_positions(std::string filename,
                            Read_data<Real> *readData,
                            User_options *userOptions)
{
    MESSAGE::Message message( userOptions->verboseLevel );
    message << "Reading the particle position data from the text file '" << filename << "' ... " << MESSAGE::Flush;
    std::fstream inputFile;
    openInputTextFile( inputFile, filename );

    // line 1: particle count; line 2: box coordinates
    size_t noParticles;
    inputFile >> noParticles;
    for (int i=0; i<2*NO_DIM; ++i)
        inputFile >> userOptions->boxCoordinates[i];

    // assumes each particle line is: posX, posY, posZ
    PosReal *positions = readData->position(noParticles);

    for (int i=0; i<noParticles; ++i)
    {
        for (int j=0; j<NO_DIM; ++j)
            inputFile >> positions[NO_DIM*i+j];
    }

    checkFileOperations( inputFile, "read from" );
    inputFile.close();
    message << "Done.\n";
}



// Writers for text output files: a line for each sampling point, with the digits that give every number back exactly.

static void printText(std::ostream &out, Real const value) { out << value; }
template <typename T, size_t N>
static void printText(std::ostream &out, Pvector<T,N> const &value) { for (size_t i=0; i<N; ++i) out << value[i] << "\t"; }

// 'place' prints what stands before the value of point i
template <typename Value, typename Place>
void writeTextLines(std::vector<Value> const &dataToWrite,
                    std::string const &filename,
                    std::string const &variableName,
                    User_options const &userOptions,
                    Place const &place)
{
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "Writing the " << variableName << " to the text file '" << filename << "' ...  " << MESSAGE::Flush;
    std::fstream outputFile;
    openOutputTextFile( outputFile, filename );
    outputFile.precision( std::numeric_limits<Real>::max_digits10 );
    for (size_t i=0; i<dataToWrite.size(); ++i)
    {
        place( outputFile, i );
        printText( outputFile, dataToWrite[i] );
        outputFile << "\n";
    }
    checkFileOperations( outputFile, "write to" );
    outputFile.close();
    message << "Done.\n";
}

// Stops where a field to write holds not one value per cell of the grid the files hold.
static void checkCellCount(size_t const noValues, User_options const &userOptions, std::string const &variableName)
{
    if ( userOptions.userDefinedSampling ) return;      // (one value per sampling point)
    size_t grid[NO_DIM], cells = 1;
    userOptions.outputGridSize( grid );
    for (int d=0; d<NO_DIM; ++d) cells *= grid[d];
    if ( noValues != cells )
        throwError( "The ", variableName + " holds ", noValues, " values for a grid of ", std::to_string( cells ) + " cells: it is not written." );
}

// The grid the files hold (the window's, the partition's or the full one): the numbers of cell i along the axes.
struct TextGrid
{
    size_t n[NO_DIM];
    TextGrid(size_t const noValues, User_options const &userOptions, std::string const &variableName)
    {
        if ( userOptions.userDefinedSampling ) throwError( "The output formats 112, 113 and 114 write the cells of a grid, which user defined sampling points have not: use '--output-format 111'." );
        checkCellCount( noValues, userOptions, variableName );
        userOptions.outputGridSize( n );
    }
    Pvector<size_t,NO_DIM> operator()(size_t i) const
    {
        Pvector<size_t,NO_DIM> at;
        for (int d=NO_DIM-1; d>=0; --d) { at[d] = i % n[d]; i /= n[d]; }
        return at;
    }
};

// Each line the value alone.
template <typename Value>
void writeTextFile(std::vector<Value> const &dataToWrite, std::string const &filename, std::string const &variableName, User_options const &userOptions)
{
    writeTextLines( dataToWrite, filename, variableName, userOptions, [](std::ostream &, size_t) {} );
}

// ... after the grid indices. A partition's are those of the whole grid, a window's count from its first cell.
template <typename Value>
void writeTextFile_gridIndex(std::vector<Value> const &dataToWrite, std::string const &filename, std::string const &variableName, User_options const &userOptions)
{
    TextGrid const grid( dataToWrite.size(), userOptions, variableName );
    writeTextLines( dataToWrite, filename, variableName, userOptions, [&](std::ostream &out, size_t const i)
    {
        auto const at = grid( i );
        for (int d=0; d<NO_DIM; ++d) out << userOptions.partLo[d] + at[d] << "\t";
    } );
}

// ... after the coordinates of the cell's centre. Regular rectangular grids only.
template <typename Value>
void writeTextFile_samplingPosition(std::vector<Value> const &dataToWrite, std::string const &filename, std::string const &variableName, User_options const &userOptions)
{
    TextGrid const grid( dataToWrite.size(), userOptions, variableName );
    if ( userOptions.redshiftConeOn ) throwError( "'--output-format 113' writes the places of a rectangular grid's cells: use 114 for a redshift cone." );
    Box box;                           // of those cells
    userOptions.outputBox( box );
    Real dx[NO_DIM];
    for (int d=0; d<NO_DIM; ++d) dx[d] = (box[2*d+1]-box[2*d]) / grid.n[d];
    writeTextLines( dataToWrite, filename, variableName, userOptions, [&](std::ostream &out, size_t const i)
    {
        auto const at = grid( i );
        for (int d=0; d<NO_DIM; ++d) out << Real( box[2*d] + dx[d] * (at[d]+0.5) ) << "\t";
    } );
}

// ... after the Cartesian coordinates (x, y or x, y, z) of the sampling point of a redshift cone.
template <typename Value>
void writeTextFile_redshiftConePosition(std::vector<Value> const &dataToWrite, std::string const &filename, std::string const &variableName, User_options const &userOptions)
{
    TextGrid const grid( dataToWrite.size(), userOptions, variableName );
    if ( not userOptions.redshiftConeOn ) throwError( "'--output-format 114' writes the places of a redshift cone's cells: use 113 for a rectangular grid." );
    std::vector<Real> const &cone = userOptions.redshiftCone.coords;
    std::vector<Real> const &origin = userOptions.originPosition;
    Real dx[NO_DIM];
    for (int d=0; d<NO_DIM; ++d) dx[d] = (cone[2*d+1]-cone[2*d]) / grid.n[d];
    Real const factor = Real(PI/180.); // degrees to radians (the same PI as the interpolation)
    writeTextLines( dataToWrite, filename, variableName, userOptions, [&](std::ostream &out, size_t const i)
    {
        auto const at = grid( i );
        Real place[NO_DIM];            // r, theta (and phi)
        for (int d=0; d<NO_DIM; ++d) place[d] = cone[2*d] + dx[d] * (at[d]+0.5);
        Real const r = place[0], theta = place[1] * factor;
#if NO_DIM==2
        Real const x[2] = { Real( origin[0] + r*cos(theta) ), Real( origin[1] + r*sin(theta) ) };
#else
        Real const phi = place[2] * factor;
        Real const x[3] = { Real( origin[0] + r*sin(theta)*cos(phi) ), Real( origin[1] + r*sin(theta)*sin(phi) ), Real( origin[2] + r*cos(theta) ) };
#endif
        for (Real const c : x) out << c << "\t";
    } );
}
