/* What tells one state of an input file from another in the caches' keys: '<size>:<modification time>'. Of a snapshot in
   several files ('snap.%i.hdf5') all of them count: '<bytes together>:<latest time>:<files>'. Shared by the programs
   (cache_key_lines.h, ps_globals_record.h) and lamina (analysis/base/util.cc), which compare each other's. */

#ifndef DTFE_FILE_STAMP_HEADER
#define DTFE_FILE_STAMP_HEADER

#include <algorithm>
#include <cstdio>
#include <string>
#include "posix_compat.h"

inline std::string cacheFileStamp(std::string const &path)
{
    if ( path.empty() ) return "absent";
    struct stat st;
    if ( ::stat( path.c_str(), &st ) == 0 )
        return std::to_string( (long long)st.st_size ) + ":" + std::to_string( (long long)st.st_mtime );
    // the file number's place: '%i' or '%d', perhaps with digits ('%03i')
    size_t const at = path.find( '%' );
    size_t const end = at == std::string::npos ? at : path.find_first_not_of( "0123456789", at + 1 );
    if ( end == std::string::npos or ( path[end] != 'i' and path[end] != 'd' ) ) return "missing";
    std::string const form = path.substr( at, end - at ) + "d";
    long long files = 0, bytes = 0, latest = 0;
    for (;; ++files)
    {
        char number[64];
        std::snprintf( number, sizeof number, form.c_str(), int( files ) );
        if ( ::stat( ( path.substr( 0, at ) + number + path.substr( end + 1 ) ).c_str(), &st ) != 0 ) break;
        bytes += (long long)st.st_size;
        latest = std::max( latest, (long long)st.st_mtime );
    }
    if ( files == 0 ) return "missing";
    return std::to_string( bytes ) + ":" + std::to_string( latest ) + ":" + std::to_string( files );
}

#endif
