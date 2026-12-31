/* Crash-safe outputs: each file is written as '<file>.part.<pid>' and the whole set is renamed into place only
   once every file is written (outputStageCommit). A missing or read-only output folder is waited for
   (LAMINA_OUTPUT_WAIT s), then the set goes to $TMPDIR/lamina-rescue (exit 3). Header-only; before outputStageBegin() paths pass unchanged. */
#ifndef OUTPUT_STAGING_H
#define OUTPUT_STAGING_H

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "posix_compat.h"
#include <mutex>
#include <signal.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "env_knobs.h"

struct OutputStaging
{
    bool begun = false, rescue = false;
    bool committedOk = false;   // outputStageCommit put the whole set in the output folder (it returned 0 after a begin)
    std::string outDir, rescueDir, name;
    std::vector< std::pair<std::string,std::string> > staged;   // (written '.part.<pid>' path, final path)
    std::vector<std::string> rescued;                            // final paths written to the rescue folder
    std::vector<std::string> placed;                             // final paths the last commit put in place
    std::vector<std::string> direct;                             // files written under their own names, beside the set
    std::mutex m;
};

inline OutputStaging &outputStagingState()
{
    static OutputStaging s;
    return s;
}

inline std::string outputStageDirOf(std::string const &path)
{
    size_t const slash = path.find_last_of( '/' );
    if ( slash == std::string::npos ) return ".";
    if ( slash == 0 ) return "/";
    return lamina_folder( path.substr( 0, slash + 1 ) );
}

inline std::string outputStageBaseOf(std::string const &path)
{
    size_t const slash = path.find_last_of( '/' );
    return slash == std::string::npos ? path : path.substr( slash + 1 );
}

// can a file be created in 'dir' now? (a probe file, removed again)
inline bool outputStageDirWritable(std::string const &dir)
{
    struct stat st;
    if ( ::stat( dir.c_str(), &st ) != 0 or not S_ISDIR( st.st_mode ) ) return false;
    std::string const probe = dir + "/.dtfe-write-probe." + std::to_string( long( ::getpid() ) );
    FILE *f = std::fopen( probe.c_str(), "w" );
    if ( not f ) return false;
    std::fclose( f );
    std::remove( probe.c_str() );
    return true;
}

// '<file>.part.<pid>' -> pid (0 when the name is not of that form); so for another 'kind' than ".part."
inline long outputStagePartPid(std::string const &file, std::string const &kind = ".part.")
{
    size_t const at = file.rfind( kind );
    if ( at == std::string::npos or at + kind.size() >= file.size() ) return 0;
    char *end = nullptr;
    long const pid = std::strtol( file.c_str() + at + kind.size(), &end, 10 );
    return ( end and *end == '\0' and pid > 0 ) ? pid : 0;
}

// the name that a whole output file has until the set is put in place
inline std::string outputStagePartOf(std::string const &path) { return path + ".part." + std::to_string( long( ::getpid() ) ); }

// The name of a file that a run writes while it computes (dtfe/std_sweep_run.cc): it becomes a '.part.' one when it is whole, so
// one whose writer is gone is never the only copy of anything
inline std::string outputStageUnfinished(std::string const &path) { return path + ".unfinished." + std::to_string( long( ::getpid() ) ); }

// deletes '<output name>.*.part.<pid>' files in the output folder whose writer no longer runs, unless the final
// file is missing (then the part is kept and pointed to); returns how many were deleted
inline int outputStageCleanStale(std::string const &outputFilename)
{
    std::string const dir = outputStageDirOf( outputFilename ), prefix = outputStageBaseOf( outputFilename ) + ".";
    DIR *d = ::opendir( dir.c_str() );
    if ( not d ) return 0;
    int removed = 0;
    while ( struct dirent *e = ::readdir( d ) )
    {
        std::string const f = e->d_name;
        if ( f.compare( 0, prefix.size(), prefix ) != 0 ) continue;
        if ( long const w = outputStagePartPid( f, ".unfinished." ); w > 0 and w != long( ::getpid() ) and ::kill( pid_t( w ), 0 ) != 0 and errno != EPERM )
        {
            removed += std::remove( ( dir + "/" + f ).c_str() ) == 0;
            continue;
        }
        long const pid = outputStagePartPid( f );
        if ( pid <= 0 or pid == long( ::getpid() ) ) continue;
        if ( ::kill( pid_t( pid ), 0 ) == 0 or errno == EPERM ) continue;   // that writer is alive
        // no final file beside it: a write phase whose rename failed (the disk went away and came back) may
        // have left the only copy here -- never delete that one
        std::string const finalPath = dir + "/" + f.substr( 0, f.rfind( ".part." ) );
        struct stat st;
        if ( ::stat( finalPath.c_str(), &st ) != 0 )
        {
            std::fprintf( stderr, "Kept the partial output '%s/%s' (its writer, pid %ld, is gone, and '%s' does not exist: "
                          "it may be the only copy). If it is complete, put it in place with:\n    mv '%s/%s' '%s'\n",
                          dir.c_str(), f.c_str(), pid, finalPath.c_str(), dir.c_str(), f.c_str(), finalPath.c_str() );
            continue;
        }
        if ( std::remove( ( dir + "/" + f ).c_str() ) == 0 )
        {
            ++removed;
            std::fprintf( stderr, "Removed the stale partial output '%s/%s' (its writer, pid %ld, is gone).\n",
                          dir.c_str(), f.c_str(), pid );
        }
    }
    ::closedir( d );
    return removed;
}

// the rescue folder: $TMPDIR/lamina-rescue/<parent folder>_<output name> (another '-<pid>' when it exists)
inline std::string outputStageMakeRescueDir(std::string const &outputFilename)
{
    std::string root = lamina_temp_folder();
    while ( root.size() > 1 and root.back() == '/' ) root.pop_back();
    root += "/lamina-rescue";
    ::mkdir( root.c_str(), 0755 );
    std::string const parent = outputStageBaseOf( outputStageDirOf( outputFilename ) );
    std::string name = ( parent.empty() or parent == "." or parent == "/" ? std::string() : parent + "_" )
                       + outputStageBaseOf( outputFilename );
    std::string dir = root + "/" + name;
    if ( ::mkdir( dir.c_str(), 0755 ) != 0 )
    {
        dir += "-" + std::to_string( long( ::getpid() ) );
        ::mkdir( dir.c_str(), 0755 );
    }
    return dir;
}

// called with the lock held: from now on every file goes to the rescue folder
inline void outputStageEnterRescueLocked(OutputStaging &s, char const *why)
{
    if ( s.rescue ) return;
    s.rescue = true;
    s.rescueDir = outputStageMakeRescueDir( s.name );
    std::fprintf( stderr, "\n~~~ OUTPUT RESCUE ~~~ The output folder '%s' %s. The results are written to the rescue "
                  "folder '%s' instead (nothing computed is lost).\n", s.outDir.c_str(), why, s.rescueDir.c_str() );
}

// A run that writes while it computes can write no more, says 'why': its files go to the rescue folder, this one
inline std::string outputStageRescue(std::string const &outputFilename, std::string const &why)
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    s.name = outputFilename;
    s.outDir = outputStageDirOf( outputFilename );
    outputStageEnterRescueLocked( s, ( "takes no more of the run's files (" + why + ")" ).c_str() );
    return s.rescueDir;
}

// the write phase starts: probe the output folder (waiting for it a while), else rescue
inline void outputStageBegin(std::string const &outputFilename)
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    s.begun = true;
    s.committedOk = false;
    s.name = outputFilename;
    s.outDir = outputStageDirOf( outputFilename );
    if ( s.rescue or outputStageDirWritable( s.outDir ) ) return;
    double waitSec = 300.;
    waitSec = std::max( 0., Env::real( "LAMINA_OUTPUT_WAIT", waitSec ) );
    if ( waitSec > 0. )
        std::fprintf( stderr, "The output folder '%s' cannot be written now (an unmounted disk?); waiting up to %.0f s "
                      "for it (LAMINA_OUTPUT_WAIT) ...\n", s.outDir.c_str(), waitSec );
    auto const t0 = std::chrono::steady_clock::now();
    while ( std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() < waitSec )
    {
        std::this_thread::sleep_for( std::chrono::seconds( 5 ) );
        if ( outputStageDirWritable( s.outDir ) )
        {
            std::fprintf( stderr, "The output folder '%s' is writable again.\n", s.outDir.c_str() );
            return;
        }
    }
    outputStageEnterRescueLocked( s, "could not be written" );
}

// the path a writer opens for the output file 'finalName'
inline std::string outputStagePath(std::string const &finalName)
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    if ( not s.begun ) return finalName;
    if ( s.rescue )
    {
        s.rescued.push_back( finalName );
        return s.rescueDir + "/" + outputStageBaseOf( finalName );
    }
    std::string const part = outputStagePartOf( finalName );
    s.staged.emplace_back( part, finalName );
    return part;
}

// the writer could not open the path outputStagePath gave: rescue this and every later file; returns the new
// path ('' when the rescue is unavailable too, or the staging is not active)
inline std::string outputStageRetry(std::string const &finalName)
{
    OutputStaging &s = outputStagingState();
    {
        std::lock_guard<std::mutex> lock( s.m );
        if ( not s.begun or s.rescue ) return std::string();
        if ( not s.staged.empty() and s.staged.back().second == finalName ) s.staged.pop_back();
        outputStageEnterRescueLocked( s, "stopped being writable during the write" );
    }
    return outputStagePath( finalName );
}

// an output file that a run wrote under its own name, for the run log
inline void outputStageDirect(std::string const &finalName)
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    s.direct.push_back( finalName );
}

// the files of the last commit, for the run log: the first with its path, the others that differ only in the suffix by that
inline std::string outputStageWritten(std::string const &outputFilename)
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    std::string text;
    for ( auto const *list : { &s.placed, &s.direct } )
        for ( std::string const &f : *list )
        {
            bool const own = f.compare( 0, outputFilename.size() + 1, outputFilename + "." ) == 0;
            text += text.empty() ? f : ", " + ( own ? f.substr( outputFilename.size() ) : f );
        }
    return text;
}

// every file is written: rename the set into place. Returns 0 when the set is in the output folder, 3 when
// it is (partly) in the rescue folder.
inline int outputStageCommit()
{
    OutputStaging &s = outputStagingState();
    std::lock_guard<std::mutex> lock( s.m );
    if ( not s.begun ) return 0;
    std::vector< std::pair<std::string,std::string> > unplaced;   // (staged part, final path) whose rename failed
    s.placed.clear();
    for ( auto const &pf : s.staged )
        if ( lamina_rename( pf.first.c_str(), pf.second.c_str() ) != 0 )
            unplaced.push_back( pf );
        else s.placed.push_back( pf.second );
    s.staged.clear();
    s.begun = false;
    if ( not s.rescue and unplaced.empty() ) { s.committedOk = true; return 0; }
    if ( not unplaced.empty() )
    {
        // not lost: the disk may still hold them as '.part.<pid>'; the next run deletes a part where an older final
        // file exists, so the mv must happen before the rerun
        std::fprintf( stderr, "~~~ OUTPUT RESCUE ~~~ %zu file(s) written to '%s' before it went away could not be put "
                      "in place. They may still be there as '.part.%ld' files: once the folder is back, and BEFORE "
                      "running this snapshot again, put them in place with:\n", unplaced.size(), s.outDir.c_str(),
                      long( ::getpid() ) );
        for ( auto const &pf : unplaced )
            std::fprintf( stderr, "    mv '%s' '%s'\n", pf.first.c_str(), pf.second.c_str() );
    }
    if ( s.rescue )
        std::fprintf( stderr, "~~~ OUTPUT RESCUE ~~~ %zu output file(s) are in '%s'. Once the output folder is back, "
                      "move them with:\n    mv '%s'/* '%s'/\n", s.rescued.size(), s.rescueDir.c_str(),
                      s.rescueDir.c_str(), s.outDir.c_str() );
    return 3;
}

#endif
