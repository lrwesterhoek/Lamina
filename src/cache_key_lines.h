/* Pieces of the tessellation-cache key (tessellation_cache.h makeDescriptor) that autoTuneServe also needs: it must
   compare exactly the text the cache writes, so both build the build-configuration and input-stamp lines here. */

#ifndef DTFE_CACHE_KEY_LINES_HEADER
#define DTFE_CACHE_KEY_LINES_HEADER

#include <sstream>
#include <string>
#include "posix_compat.h"

#include "define.h"
#include "canonical_path.h"
#include "file_stamp.h"   // cacheFileStamp

// the compile-time configuration: it changes the payload layout and/or the triangulated coordinates
inline std::string cacheBuildLines()
{
    std::ostringstream d;
    d << "dim="      << NO_DIM << " real=" << sizeof(Real) << " velComp=" << noVelComp
      << " scalarComp=" << noScalarComp << '\n';
    d << "build="
#ifdef PHASE_SPACE
      << "PS"
#else
      << "std"
#endif
#ifdef VELOCITY
      << "+vel"
#endif
#ifdef SCALAR
      << "+scalar"
#endif
#ifdef TEST_PADDING
      << "+testpad"
#endif
      << '\n';
    return d.str();
}

/* The data blocks the run reads ('--input-format', its second value), empty for the default (positions, masses and
   velocities): without the velocities or the masses the payload is another. '--scalar-dataset' has a line of its own. */
template <class Options>
inline std::string cacheBlocksLine(Options const &u)
{
    std::string blocks;
    bool usual = true;
    for (size_t i = 0; i < u.readParticleData.size(); ++i)
    {
        int const read = i == 3 and not u.scalarDataset.empty() ? 0 : u.readParticleData[i];
        blocks += char( '0' + read );
        usual = usual and read == ( i < 3 ? 1 : 0 );
    }
    return usual ? std::string() : "blocks=" + blocks + '\n';
}

/* The standard program's line for a triangulation without the padding test's dummy points (triangulation.cpp), empty with them.
   '--serve' and '--sample-points' leave the test out themselves (user_options.cc): in a periodic box, where the dummies lie
   beyond the image copies, they share the files of the grid runs. */
template <class Options>
inline std::string cachePaddingTestLine(Options const &u)
{
#if defined(TEST_PADDING) && !defined(PHASE_SPACE)
    if ( not u.testPaddedBoundaries and not ( u.periodicInput and ( u.psServe or not u.psSamplePointsFile.empty() ) ) ) return "paddingTest=0\n";
#endif
    (void)u;
    return "";
}

// an input file's key line: its canonical path and stamp ("input=..." / "lagrange=...")
inline std::string cacheFileLine(char const *key, std::string const &path)
{
    return std::string( key ) + "=" + canonicalPath( path ) + ' ' + cacheFileStamp( path );
}

/* What a cache lookup matches of a descriptor (cacheDescriptorMatches): the descriptor itself (a PS format 3 read as 4;
   a PS tessellation that is not split without the '1,1,1,' some have there: '--partition 1 1 1' or none, it is the same),
   without its 'padding=' line
   where a 'lagPadding=' line is in force. A Lagrangian-partitioned PS-DTFE run pads each partition by
   '--ps-lagrangian-padding' (ps_partition_plan.cc: k mean spacings replace the Eulerian fraction) and makes its periodic
   copies per partition, so the Eulerian '--padding' moves no vertex of its tessellations: a padding-50 stack or
   production run and a padding-5 zoom or query server build the same partitions, to the byte. The line stays in the
   descriptor, so the caches on disk keep their names; a lookup with no file of its own name takes such a twin
   (tessellation_cache.h cachePath), and the counts of cached partitions count the twins once (auto_tune/model.cc). */
inline std::string cacheMatchKey(std::string const &desc0)
{
    // A PS-DTFE cache of format 3 (Eulerian positions stored in Real) from a double build holds the same tessellation as
    // format 4 (stored in double, 17 Dec): it is a twin, read with its own layout (tessellation_cache.h readPayload's
    // legacyEuler). A single-precision build's format 3 is NOT: its positions were rounded to float (the needle streaks
    // in caustic cells), so it is built again.
    std::string desc = ( desc0.compare( 0, 9, "format=3\n" ) == 0 && desc0.find( "\nbuild=PS" ) != std::string::npos
                               && desc0.find( " real=8 " ) != std::string::npos )
                           ? "format=4\n" + desc0.substr( 9 ) : desc0;
    std::string::size_type const whole = desc.find( "\npartition=0 " );
    if ( whole != std::string::npos and desc.find( "\nbuild=PS" ) != std::string::npos )
        desc.erase( whole + 13, desc.find_first_not_of( "0123456789,", whole + 13 ) - ( whole + 13 ) );
    if ( desc.find( "\nlagPadding=" ) == std::string::npos ) return desc;
    std::string::size_type const p = desc.find( "\npadding=" );
    if ( p == std::string::npos ) return desc;
    std::string::size_type const e = desc.find( '\n', p + 1 );
    return desc.substr( 0, p ) + ( e == std::string::npos ? std::string() : desc.substr( e ) );
}

// a stored descriptor (a cache file's, its occupancy map's or flat mesh's) against this run's
inline bool cacheDescriptorMatches(std::string const &stored, std::string const &current)
{
    return stored == current or cacheMatchKey( stored ) == cacheMatchKey( current );
}

#endif
