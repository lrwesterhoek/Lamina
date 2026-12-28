/* What the particle stores of both programs share (io/particle_store.cc, io/std_particle_store.cc): their files, the room on the
   disks, and numbers for the run log. Part of input_output.cc. */

#ifndef STORE_FILES_HEADER
#define STORE_FILES_HEADER

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../env_knobs.h"
#include "../gb_units.h"
#include "../message.h"
#include "../posix_compat.h"
#include "../ps_merge_spill.h"

namespace particlestore
{

// what else a run puts on its disks beside the store: the bytes 'dir' must keep free for it, or should
struct Claim { std::string dir; double bytes; bool must; };

// the whole buffer at a place in the file; false on any error
inline bool writeAt(int const fd, char const *p, size_t n, uint64_t at)
{
    while ( n > 0 )
    {
        ssize_t const w = ::pwrite( fd, p, std::min( n, size_t( 1 ) << 30 ), off_t( at ) );
        if ( w < 0 and errno == EINTR ) continue;
        if ( w <= 0 ) return false;
        p += w; n -= size_t( w ); at += uint64_t( w );
    }
    return true;
}
inline bool readAt(int const fd, char *p, size_t n, uint64_t at)
{
    while ( n > 0 )
    {
        ssize_t const r = ::pread( fd, p, std::min( n, size_t( 1 ) << 30 ), off_t( at ) );
        if ( r < 0 and errno == EINTR ) continue;
        if ( r <= 0 ) return false;
        p += r; n -= size_t( r ); at += uint64_t( r );
    }
    return true;
}

// a file of the store, gone from its folder at once: the descriptor keeps it
inline int makeFile(std::string const &dir)
{
    std::string const path = dir + "/lamina_particles_" + std::to_string( long( ::getpid() ) ) + "_XXXXXX";
    std::vector<char> name( path.begin(), path.end() );
    name.push_back( '\0' );
    int const fd = lamina_mkstemp_unlinked( name.data() );
    if ( fd < 0 ) throwError( "The particle store cannot create a file in '" + dir + "': " + std::strerror( errno ) + "." );
    return fd;
}

// bytes as the run log writes them, GB to three digits: on disk, and in memory
inline std::string gb(double const bytes, double const unit = ::gb::kDisk)
{
    char b[32];
    std::snprintf( b, sizeof(b), "%.3g GB", bytes / unit );
    return b;
}
inline std::string ram(double const bytes) { return gb( bytes, ::gb::kMemory ); }
// ... and seconds
inline std::string seconds(std::chrono::steady_clock::time_point const t0)
{
    char b[32];
    std::snprintf( b, sizeof(b), "%.3g s", std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
    return b;
}

// the free space the store leaves on its volume, and the most its partitions may take there at a time (a round)
inline double keepFree() { return 1.e9 * std::max( 0., Env::real( "LAMINA_PARTICLE_STORE_KEEP_GB", 20. ) ); }
inline double mostBytes()
{
    double const cap = Env::real( "LAMINA_PARTICLE_STORE_GB", 0. );
    return cap > 0. ? cap * 1.e9 : HUGE_VAL;
}

inline bool sameVolume(std::string const &a, std::string const &b)
{
    struct stat x, y;
    return ::stat( a.c_str(), &x ) == 0 and ::stat( b.c_str(), &y ) == 0 and x.st_dev == y.st_dev;
}

// the bytes the store may still take in 'dir': the volume's free space less what the run's other files must have there and
// keepFree(), or what they should have where that is more ('polite')
inline double room(std::string const &dir, std::vector<Claim> const &claims, bool const polite)
{
    double const f = PSMergeSpill::diskFree( dir );
    if ( f < 0. ) return 0.;
    double must = 0., should = 0.;
    for (auto const &c : claims)
        if ( sameVolume( c.dir, dir ) ) ( c.must ? must : should ) += c.bytes;
    return std::max( 0., f - must - std::max( keepFree(), polite ? should : 0. ) );
}

// takes the blocks of a file from byte 'have' to byte 'want', where the file system can, so that nothing else written
// meanwhile (a checkpoint, a spilled partition) finds them free
enum class Taken { yes, full, cannot };   // (full: the disk does not hold them)
inline Taken preallocate(int const fd, double const have, double const want)
{
    if ( want <= have ) return Taken::yes;
#if defined(__APPLE__)
    fstore_t s = {};
    s.fst_flags = F_ALLOCATEALL;
    s.fst_posmode = F_PEOFPOSMODE;
    s.fst_length = off_t( want - have );
    if ( ::fcntl( fd, F_PREALLOCATE, &s ) != -1 ) return Taken::yes;
    return errno == ENOSPC or errno == EDQUOT ? Taken::full : Taken::cannot;
#elif defined(__linux__)
    if ( ::fallocate( fd, FALLOC_FL_KEEP_SIZE, off_t( have ), off_t( want - have ) ) == 0 ) return Taken::yes;
    return errno == ENOSPC or errno == EDQUOT ? Taken::full : Taken::cannot;
#else
    (void)fd;
    return Taken::cannot;
#endif
}

} // namespace particlestore

#endif
