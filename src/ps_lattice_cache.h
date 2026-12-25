/* The PLACED LATTICE of a '--ps-elements' run (dtfe/ps_lattice_run.cc): the lattice's offset and every site's
   displacement (double, as the positions: float ones make needle streaks at caustics) -- or, from a run that read the
   snapshot straight onto the sites (ps_lattice_sites.h), its position as the snapshot stores it (float, nothing
   rounded: the displacement is taken from it in double), or, of the smooth sheet, its displacement (float) -- and
   velocity (float, as read),
   kept in the tessellation cache folder ('--tessellation-cache') beside the globals record (ps_globals_record.h), keyed
   by everything that decides which particles are read and how they find their sites. A later lattice run with the same
   inputs -- Explore's zoom -- reads this file instead of the snapshot and the initial conditions, and only cuts the
   cells: the same grids as placing the particles again (the sums' order aside, as any two lattice runs).
   File: the key, "values", the globals (hex floats), "end\n", then disp double[3N] or, with "raw=1" (and "moved=1" for the
   smooth sheet), pos float[3N], and
   vel float[3N], site by site. */

#ifndef PS_LATTICE_CACHE_HEADER
#define PS_LATTICE_CACHE_HEADER

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "posix_compat.h"

#include "env_knobs.h"
#include "ps_globals_record.h"
#include "user_options.h"

namespace PSLatticeCache {

// the globals key (inputs, units, species, box) and what places the particles on their sites
inline std::string key(User_options const &u)
{
    std::ostringstream d;
    d << PSGlobals::keyOf( u ) << "lattice=1\n";
#ifdef PHASE_SPACE
    d << "ids=" << ( u.psLatticeIds ? 1 : 0 ) << " tiles=" << u.psLatticeTilesArg << '\n';
    if ( u.psElements == "smooth" )   // (the number: of the method, smooth_sheet.cc)
        d << "smooth=1 sites=" << PSGlobals::hexReal( u.psSmoothSites ) << " start=" << ( u.psStartsAsGiven ? 0 : 1 ) << '\n';
#endif
    d << "blocks=";
    for (int const b : u.readParticleData) d << b;
    d << '\n';
    return d.str();
}

inline std::string path(User_options const &u)
{
    std::string const k = key( u );
    uint64_t h = 1469598103934665603ull;                  // FNV-1a, as the globals record
    for (char const c : k) { h ^= static_cast<unsigned char>( c ); h *= 1099511628211ull; }
    char hex[17];
    std::snprintf( hex, sizeof hex, "%016llx", (unsigned long long)h );
    return u.tessellationCacheDir + "/lattice_" + hex + ".bin";
}

struct Header
{
    size_t N = 0;                       // the sites (particles)
    double f0[3] = { 0., 0., 0. };      // the lattice's offset, in spacings
    double worst = 0.;                  // the largest offset of an initial position from its site (the log line)
    double box[6] = {};                 // the box after the header and the length unit
    double hubble = -1., scaleFactor = -1.;
    double averageDensity = 0., averageDensityExact = -1.;
    bool raw = false;                   // positions in the snapshot's float32 and unit, not displacements
    double unit = 1.;                   // ... that unit per Mpc
    bool moved = false;                 // ... or there the displacements in float32 (Mpc: the smooth sheet)
    size_t offset = 0;                  // where the data starts
};

inline size_t dataBytes(Header const &h)
{ return 3 * h.N * ( ( h.raw ? sizeof(float) : sizeof(double) ) + sizeof(float) ); }

// A run that may read its lattice from the cache, or write it there: a lattice run over a periodic box with a
// tessellation cache folder, reading a Gadget snapshot, with nothing that selects or generates particles differently.
// LAMINA_LATTICE_CACHE=0 turns it off.
inline bool eligible(User_options const &u)
{
#if defined(PHASE_SPACE) && NO_DIM==3
    return u.psElements != "delaunay" and not u.tessellationCacheDir.empty() and u.periodic and not u.regionOn
        and u.poisson == 0 and u.randomSample < Real(0.) and not u.transformToRedshiftSpaceOn and not u.interlace
        and not u.redshiftConeOn and ( u.inputFileType == 101 or u.inputFileType == 105 )
        and Env::integer( "LAMINA_LATTICE_CACHE", 1 ) != 0;
#else
    (void)u;
    return false;
#endif
}

// True with the header when a complete file for exactly these inputs exists.
inline bool readHeader(User_options const &u, std::string const &file, Header &h)
{
    std::ifstream f( file.c_str(), std::ios::binary );
    if ( not f ) return false;
    std::string const k = key( u );
    std::string line, text;
    while ( text.size() < k.size() and std::getline( f, line ) ) text += line + '\n';
    if ( text != k ) return false;                                        // another snapshot, or a stale one
    if ( not std::getline( f, line ) or line != "values" ) return false;
    auto parse = [](std::string const &s, double *out, int const n) -> bool
    {
        std::istringstream ls( s );
        std::string tok;
        for (int i = 0; i < n; ++i)
        {
            if ( not std::getline( ls, tok, ',' ) ) return false;
            out[i] = std::strtod( tok.c_str(), nullptr );
        }
        return true;
    };
    int got = 0;
    h.raw = false; h.unit = 1.; h.moved = false;
    while ( std::getline( f, line ) )
    {
        if ( line == "end" ) { got |= 128; break; }
        size_t const eq = line.find( '=' );
        if ( eq == std::string::npos ) return false;
        std::string const name = line.substr( 0, eq ), val = line.substr( eq + 1 );
        if      ( name == "N" )                   { h.N = size_t( std::strtoull( val.c_str(), nullptr, 10 ) ); got |= 1; }
        else if ( name == "f0" )                  { if ( not parse( val, h.f0, 3 ) ) return false; got |= 2; }
        else if ( name == "worst" )               { h.worst = std::strtod( val.c_str(), nullptr ); got |= 4; }
        else if ( name == "box" )                 { if ( not parse( val, h.box, 6 ) ) return false; got |= 8; }
        else if ( name == "hubble" )              { h.hubble = std::strtod( val.c_str(), nullptr ); got |= 16; }
        else if ( name == "scaleFactor" )         { h.scaleFactor = std::strtod( val.c_str(), nullptr ); got |= 32; }
        else if ( name == "averageDensity" )      { h.averageDensity = std::strtod( val.c_str(), nullptr ); got |= 64; }
        else if ( name == "raw" )                 h.raw = val == "1";
        else if ( name == "moved" )               h.moved = val == "1";
        else if ( name == "unit" )                h.unit = std::strtod( val.c_str(), nullptr );
        else if ( name == "averageDensityExact" ) h.averageDensityExact = std::strtod( val.c_str(), nullptr );
    }
    if ( got != 255 or h.N == 0 or not ( h.averageDensity > 0. ) or not ( h.unit > 0. ) ) return false;
    for (int d = 0; d < 3; ++d) if ( h.f0[d] < -0.25 ) return false;      // sites numbered from another cut (dtfe/ps_lattice_run.cc)
    std::streamoff const at = f.tellg();
    if ( at <= 0 ) return false;
    h.offset = size_t( at );
    struct stat st;
    if ( ::stat( file.c_str(), &st ) != 0 ) return false;
    return size_t( st.st_size ) == h.offset + dataBytes( h );             // complete (written aside, then renamed)
}

// big reads and writes in pieces of at most 1 GiB (some platforms take no more in one call)
inline bool readAll(std::FILE *f, void *dst, size_t const bytes)
{
    char *p = static_cast<char *>( dst );
    for (size_t done = 0; done < bytes; )
    {
        size_t const piece = std::min<size_t>( bytes - done, size_t(1) << 30 );
        if ( std::fread( p + done, 1, piece, f ) != piece ) return false;
        done += piece;
    }
    return true;
}

inline bool writeAll(std::FILE *f, void const *src, size_t const bytes)
{
    char const *p = static_cast<char const *>( src );
    for (size_t done = 0; done < bytes; )
    {
        size_t const piece = std::min<size_t>( bytes - done, size_t(1) << 30 );
        if ( std::fwrite( p + done, 1, piece, f ) != piece ) return false;
        done += piece;
    }
    return true;
}

// The sites' displacements (or, raw, positions) and velocities of a file whose header readHeader took.
inline bool load(std::string const &file, Header const &h, std::vector<double> &disp, std::vector<float> &pos,
                 std::vector<float> &vel)
{
    std::FILE *f = std::fopen( file.c_str(), "rb" );
    if ( not f ) return false;
    if ( h.raw ) pos.resize( 3 * h.N ); else disp.resize( 3 * h.N );
    vel.resize( 3 * h.N );
    bool const ok = std::fseek( f, long( h.offset ), SEEK_SET ) == 0   // (the header: a few hundred bytes)
                and ( h.raw ? readAll( f, pos.data(), pos.size() * sizeof(float) ) : readAll( f, disp.data(), disp.size() * sizeof(double) ) )
                and readAll( f, vel.data(), vel.size() * sizeof(float) );
    std::fclose( f );
    return ok;
}

// Written once the lattice is placed: aside, then renamed; left alone when the same file is there, and skipped
// when the folder's volume would keep less than 16 GB free (LAMINA_LATTICE_CACHE_MIN_GB). Returns the bytes written
// (0: not written; 'why' then says why, empty when the file was there already).
inline size_t store(User_options const &u, Header const &h, std::vector<double> const &disp, std::vector<float> const &pos,
                    std::vector<float> const &vel, std::string &why)
{
    why.clear();
    std::string const p = path( u );
    {
        Header old;
        if ( readHeader( u, p, old ) and old.N == h.N ) return 0;
    }
    size_t const bytes = dataBytes( h );
    double const margin = std::max( 0., Env::real( "LAMINA_LATTICE_CACHE_MIN_GB", 16. ) ) * 1e9;
    struct statvfs vfs;
    if ( ::statvfs( u.tessellationCacheDir.c_str(), &vfs ) == 0
         and double( vfs.f_bavail ) * double( vfs.f_frsize ) < double( bytes ) + margin )
    {
        why = "the folder's disk would keep less than " + std::to_string( long( margin / 1e9 ) ) + " GB free";
        return 0;
    }
    std::ostringstream text;
    text << key( u ) << "values\n";
    text << "N=" << h.N << '\n';
    text << "f0=" << PSGlobals::hexReal( h.f0[0] ) << ',' << PSGlobals::hexReal( h.f0[1] ) << ','
         << PSGlobals::hexReal( h.f0[2] ) << '\n';
    text << "worst=" << PSGlobals::hexReal( h.worst ) << '\n';
    text << "box=";
    for (int i = 0; i < 6; ++i) text << PSGlobals::hexReal( h.box[i] ) << ( i < 5 ? "," : "\n" );
    text << "hubble=" << PSGlobals::hexReal( h.hubble ) << '\n';
    text << "scaleFactor=" << PSGlobals::hexReal( h.scaleFactor ) << '\n';
    text << "averageDensity=" << PSGlobals::hexReal( h.averageDensity ) << '\n';
    if ( h.averageDensityExact > 0. ) text << "averageDensityExact=" << PSGlobals::hexReal( h.averageDensityExact ) << '\n';
    if ( h.raw ) text << "raw=1\nunit=" << PSGlobals::hexReal( h.unit ) << '\n';
    if ( h.moved ) text << "moved=1\n";
    text << "end\n";
    // the temp name is this writer's own: two runs sharing the folder would truncate one '.part'
    std::string const tmp = p + ".part." + std::to_string( long( ::getpid() ) );
    std::FILE *f = std::fopen( tmp.c_str(), "wb" );
    if ( not f ) { why = "cannot write '" + tmp + "'"; return 0; }
    std::string const t = text.str();
    bool ok = writeAll( f, t.data(), t.size() )
          and ( h.raw ? writeAll( f, pos.data(), pos.size() * sizeof(float) ) : writeAll( f, disp.data(), disp.size() * sizeof(double) ) )
          and writeAll( f, vel.data(), vel.size() * sizeof(float) );
    ok = ( std::fclose( f ) == 0 ) and ok;
    if ( not ok or lamina_rename( tmp.c_str(), p.c_str() ) != 0 )
    {
        std::remove( tmp.c_str() );
        why = "writing '" + p + "' failed";
        return 0;
    }
    return t.size() + bytes;
}

}   // namespace PSLatticeCache

#endif
