// macOS: the allocator's cache of freed blocks off, for the programs whose memory would grow with it (DTFE, PS-DTFE and
// 'lamina nexus').
#pragma once

#ifdef __APPLE__
#include <cstdint>
#include <cstdlib>

#include <mach-o/dyld.h>
#include <unistd.h>

#include "env_knobs.h"
#endif

/* Unless MallocLargeCache is set (an empty value is unset), the program sets it to 0 and executes itself again, once, with
   the same arguments (libmalloc reads it only at process start). With the cache on, a freed block under 4 GiB stays in the
   footprint and serves only a later request of about its size, so the footprint ratchets up over a partition loop (the
   grids stay byte-identical). The memory models book the live memory. MallocLargeCache=1 keeps the cache. If the executable
   cannot be run, the run goes on as it is. To be called first: before anything is printed, opened or run in threads. */
inline void restartWithoutAllocatorCache(char *argv[])
{
#ifdef __APPLE__
    if ( Env::isSet( "MallocLargeCache" ) )
        return;
    char path[4096];
    uint32_t size = sizeof path;
    if ( _NSGetExecutablePath( path, &size ) != 0 )
        return;
    if ( setenv( "MallocLargeCache", "0", 1 ) != 0 )
        return;
    execv( path, argv );   // returns only on failure: the run goes on with the cache
    unsetenv( "MallocLargeCache" );
#else
    (void)argv;
#endif
}
