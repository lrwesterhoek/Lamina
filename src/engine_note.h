/* What a run was really made with, for the SUMMARY's lines (main.cpp)

       engine            : flat Delaunay, shared faces, CPU
       machine           : Apple M1 Max, 10 cores, 64 GB

   : the tessellation and the deposit as the paths taken note them here, not as the options asked for them, and the device,
   which older logs give as the CPU or the GPU. The app takes its expected times from the logs of runs with the same engine
   and machine (three parts, commas between them only; where a run used several, ' + ' joins them), so a word changes here
   only when the engine itself does.
     tessellation: 'flat Delaunay', 'CGAL Delaunay', 'cached Delaunay', 'lattice by layers', 'smooth sheet', 'none'
     deposit:      'shared faces', 'cell by cell', 'samples', 'cell centres', 'map', 'points', 'nearest particle',
                   'pairs of streams', 'NGP', 'CIC', 'TSC', 'PCS', 'none'
   Beside them the split that the run took ('the whole box in one sweep', '4 x 4 x 4, 3 at a time'), in any words. */
#ifndef DTFE_ENGINE_NOTE_H
#define DTFE_ENGINE_NOTE_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace engineNote
{
struct Notes
{
    std::mutex m;
    std::set<std::string> tessellation, deposit;   // (sets: the same line whichever thread came first)
    std::string split;
};
inline Notes &notes()
{
    static Notes n;
    return n;
}

inline void tessellation(char const *const what)
{
    std::lock_guard<std::mutex> lock( notes().m );
    notes().tessellation.insert( what );
}

inline void deposit(char const *const what)
{
    std::lock_guard<std::mutex> lock( notes().m );
    notes().deposit.insert( what );
}

inline std::string engine()
{
    std::lock_guard<std::mutex> lock( notes().m );
    auto const joined = [](std::set<std::string> const &s)
    {
        std::string all;
        for (std::string const &w : s) all += ( all.empty() ? "" : " + " ) + w;
        return all.empty() ? std::string( "none" ) : all;
    };
    return joined( notes().tessellation ) + ", " + joined( notes().deposit ) + ( notes().deposit.empty() ? ", none" : ", CPU" );
}

// the processor's own name, its cores (hardware threads) and the memory (bytes)
inline std::string machine(int const cores, double const memory)
{
    std::string name;
#ifdef __APPLE__
    char buffer[256];
    size_t size = sizeof buffer;
    if ( sysctlbyname( "machdep.cpu.brand_string", buffer, &size, NULL, 0 ) == 0 ) name.assign( buffer, strnlen( buffer, size ) );
#elif defined(_WIN32)
    if ( char const *const id = std::getenv( "PROCESSOR_IDENTIFIER" ) ) name = id;
#else
    if ( std::FILE *const f = std::fopen( "/proc/cpuinfo", "r" ) )
    {
        char line[512];
        while ( name.empty() && std::fgets( line, sizeof line, f ) )
            if ( std::strncmp( line, "model name", 10 ) == 0 )
                if ( char const *const colon = std::strchr( line, ':' ) ) name = colon + 1;
        std::fclose( f );
    }
#endif
    std::string clean;   // (single spaces, no commas)
    for (char const c : name)
        if ( c == ',' || c == '\n' || c == '\r' || c == '\t' || c == ' ' ) { if ( !clean.empty() && clean.back() != ' ' ) clean += ' '; }
        else clean += c;
    while ( !clean.empty() && clean.back() == ' ' ) clean.pop_back();
    if ( clean.empty() ) clean = "unknown processor";
    char rest[64];
    std::snprintf( rest, sizeof rest, ", %d cores, %.0f GB", cores, std::round( memory / ( 1024. * 1024. * 1024. ) ) );
    return clean + rest;
}
} // namespace engineNote

#endif
