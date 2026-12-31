/* A run's binary output files, written plane by plane (x slowest) while it computes, so that no grid is ever in memory whole: the sweep of
   standard DTFE (dtfe/std_sweep_run.cc) and the lattice run of PS-DTFE (dtfe/ps_lattice_run.cc). Included after define.h, message.h and
   user_options.h. */

#ifndef OUTPUT_PLANES_HEADER
#define OUTPUT_PLANES_HEADER

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "env_knobs.h"
#include "grid_copies.h"
#include "output_plan.h"
#include "output_staging.h"

// Whether a run writes its files so: where the caller wants the files and not the grids (main.cpp), and their folder is there (a run
// whose folder is not waits for it at its end: output_staging.h). LAMINA_SWEEP_WRITE=0: never
inline bool outputPlanesWanted(User_options const &u)
{
    if ( not u.outputsAsMade or u.outputFileType != 101 or u.outputFilename.empty() or Env::integer( "LAMINA_SWEEP_WRITE", 1 ) == 0 ) return false;
    static bool const there = outputStageDirWritable( outputStageDirOf( u.outputFilename ) );      // (one answer for the plan and the run)
    return there;
}

// The cells a side of the run's grids where they are cubes, which is what copies are made of; else 0
inline size_t outputCopiesCells(User_options const &u)
{
    if ( NO_DIM != 3 or u.partNo >= 0 or u.redshiftConeOn or u.userDefinedSampling or u.gridSize.size() != NO_DIM ) return 0;
    size_t n[3] = {};
    for (size_t d = 0; d < u.gridSize.size() and d < 3; ++d) n[d] = u.gridSize[d];
#ifdef PHASE_SPACE
    if ( u.psWindowOn ) for (size_t d = 0; d < NO_DIM and d < 3; ++d) n[d] = size_t( u.psWindowDims[d] );
#endif
    return n[0] == n[1] and n[1] == n[2] ? n[0] : 0;
}

// ... and the grids that it writes
inline std::vector<gridCopies::Grid> outputCopiesGrids(User_options const &u)
{
    User_options run = u;
    run.autoTuneReport = false;                    // (the run that is reported on)
    std::vector<gridCopies::Grid> grids;
    for (OutputPlanFile const &f : outputPlan( run ))
        if ( gridCopies::isGrid( f.suffix.substr( 1 ) ) ) grids.push_back( { f.suffix.substr( 1 ), f.values } );
    return grids;
}

// ... and the bytes of the files that it writes after them, the points' (a cell's streams have theirs before: dtfe/ps_cell_streams_finish.cc)
inline double outputCopiesOthers(User_options const &u)
{
    User_options run = u;
    run.autoTuneReport = false;
    double bytes = 0.;
    for (OutputPlanFile const &f : outputPlan( run ))
        if ( f.suffix.compare( 0, 5, ".pts_" ) == 0 ) bytes += double( f.bytes );
    return bytes;
}

// Of 'free' bytes, those for the coarse and the fast-read copies ('--coarse-copies', '--fast-read-copies') while 'threads' threads
// hand in planes; 0 where there is no use in so few (the copies are then made from the files at the end)
inline double outputCopiesRoom(User_options const &u, int const threads, double const free)
{
    gridCopies::Want const want = gridCopies::wantOf( u );
    size_t const n = want.any() ? outputCopiesCells( u ) : 0;
    if ( n == 0 ) return 0.;
    gridCopies::Memory const most = gridCopies::memory( n, sizeof( Real ), outputCopiesGrids( u ), want, threads );
    return free >= most.least ? std::min( free, most.most ) : 0.;
}

// The run's output files in the making: '<file>.unfinished.<pid>', made whole by writes of planes in any order. Where their folder
// takes no more they move to the rescue folder (output_staging.h), and the run goes on.
// LAMINA_TEST_WRITE_FAILS=K: from the K-th write on their first folder is full
struct OutputPlanes
{
    struct File { std::string name, what, path, suffix; int fd = -1; size_t bytes = 0; };   // (bytes: of a cell)
    std::vector<File> file;
    std::mutex m;
    std::string error;                    // the first write that failed
    std::atomic<bool> failed{ false };
    std::shared_mutex moving;             // shared: a thread works on the files; whole: they move
    bool moved = false;
    std::atomic<long> writes{ 0 };
    size_t plane = 0, planes = 0;         // cells of a plane, and their number
    std::unique_ptr<gridCopies::Maker> copies;            // the coarse and the fast-read copies, made with them
    std::function<void()> dropBeside;     // the run's files in the making that are not planes: gone with these where a write has failed

    ~OutputPlanes() { drop(); }
    void add(std::string const &name, std::string const &what, size_t const bytes)
    {
        File f;
        f.name = name; f.what = what; f.bytes = bytes;
        file.push_back( f );
    }
    bool open()
    {
        for (File &f : file)
        {
            f.path = outputStageUnfinished( f.name );
            f.fd = ::open( f.path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644 );
            if ( f.fd < 0 ) { drop(); return false; }
        }
        return true;
    }
    // the files that open() has opened get their copies, where the user asked for them: 'threads' hand in planes, 'room' bytes are free
    void copy(User_options const &u, int const threads, double const room)
    {
        gridCopies::Want const want = gridCopies::wantOf( u );
        if ( not want.any() ) return;
        std::vector<gridCopies::Grid> grids;
        for (File &f : file)
        {
            f.suffix = f.name.substr( u.outputFilename.size() + 1 );
            grids.push_back( { f.suffix, f.bytes / sizeof( Real ) } );
        }
        std::string said;
        copies = gridCopies::Maker::make( u.outputFilename, planes == outputCopiesCells( u ) ? planes : 0, sizeof( Real ), grids,
                                          outputCopiesOthers( u ), want, room, threads, said );
        MESSAGE::Message message( u.verboseLevel );
        if ( copies ) message << "With the grids' planes: " << copies->summary() << ".\n";
        if ( not said.empty() ) message << said << "\n";
        message << MESSAGE::Flush;
    }
    // file k is not wanted after all
    void leaveOut(size_t const k)
    {
        if ( copies ) copies->leaveOut( file[k].suffix );
        if ( file[k].fd >= 0 ) { ::close( file[k].fd ); std::remove( file[k].path.c_str() ); }
        file.erase( file.begin() + long( k ) );
    }
    void drop()
    {
        copies.reset();
        for (File &f : file)
            if ( f.fd >= 0 ) { ::close( f.fd ); std::remove( f.path.c_str() ); f.fd = -1; }
    }
    void stopOnError()          // (throwError ends the program without another word: no half files stay behind)
    {
        if ( error.empty() ) return;
        copies.reset();
        for (File &f : file) { if ( f.fd >= 0 ) ::close( f.fd ); f.fd = -1; std::remove( f.path.c_str() ); }
        if ( dropBeside ) dropBeside();
        throwError( error, "." );
    }
    void fail(File const &f)
    {
        std::lock_guard<std::mutex> const lock( m );
        failed = true;
        if ( error.empty() )
            error = "The output file '" + f.path + "' could not be written (" + std::strerror( errno )
                    + "), and the folder for rescued files, in '" + lamina_temp_folder() + "', does not take them either: free some space and start the run again";
    }
    // the row of plane u that starts at cell 'from' of it: 'n' cells
    void write(size_t const k, size_t const u, size_t const from, size_t const n, void const *const data)
    {
        put( k, u, from, n, data );
        std::shared_lock<std::shared_mutex> const lock( moving );
        if ( copies and not failed ) copies->cells( file[k].suffix, u, from, n, data );
    }
    void put(size_t const k, size_t const u, size_t const from, size_t const n, void const *const data)
    {
        File &f = file[k];
        char const *p = static_cast<char const*>( data );
        size_t left = n * f.bytes, at = ( u * plane + from ) * f.bytes;
        int tries = 0;
        static long const last = Env::integer( "LAMINA_TEST_WRITE_FAILS", 0 );
        while ( left )
        {
            ssize_t w = -1;
            int why = ENOSPC;
            bool before = false;
            {
                std::shared_lock<std::shared_mutex> const lock( moving );
                before = not moved;
                if ( not gridCopies::fullInTest() and not ( last > 0 and before and ++writes >= last ) )
                {
                    w = ::pwrite( f.fd, p, std::min( left, size_t( 1 ) << 26 ), off_t( at ) );
                    why = w < 0 ? errno : EIO;
                }
            }
            if ( w > 0 ) { p += w; at += size_t( w ); left -= size_t( w ); continue; }
            if ( why == EINTR ) continue;
            if ( not failed and gridCopies::tryAgain( why, tries ) ) continue;     // (the copies had taken the room)
            if ( failed or not before or not move( why ) ) { errno = why; fail( f ); return; }
        }
    }
    // to the rescue folder, for the reason 'why', once. False: they do not fit there either
    bool move(int const why)
    {
        std::unique_lock<std::shared_mutex> const lock( moving );
        if ( moved or failed ) return moved;
        size_t cell = 0;
        for (File const &f : file) cell += f.bytes;
        double const bytes = double( cell ) * double( plane ) * double( planes );
        struct statvfs disk;
        if ( ::statvfs( lamina_temp_folder().c_str(), &disk ) != 0 or double( disk.f_bavail ) * double( disk.f_frsize ) < bytes ) return false;
        copies.reset();                    // (what there is of them stands beside the files that were to be)
        std::string const dir = outputStageRescue( file[0].name.substr( 0, file[0].name.rfind( '.' ) ), std::strerror( why ) );
        std::vector<int> fd;
        std::vector<std::string> path;
        for (File const &f : file)
        {
            struct stat now;
            path.push_back( outputStageUnfinished( dir + "/" + outputStageBaseOf( f.name ) ) );
            fd.push_back( ::fstat( f.fd, &now ) == 0 and copy( f, f.path, path.back(), size_t( now.st_size ) ) ? ::open( path.back().c_str(), O_RDWR ) : -1 );
            if ( fd.back() >= 0 ) continue;
            for (size_t k = 0; k < path.size(); ++k) { if ( fd[k] >= 0 ) ::close( fd[k] ); std::remove( path[k].c_str() ); }
            return false;
        }
        for (size_t k = 0; k < file.size(); ++k)
        {
            ::close( file[k].fd );
            std::remove( file[k].path.c_str() );
            file[k].fd = fd[k];
            file[k].path = path[k];
        }
        return moved = true;
    }
    void addTo(size_t const k, size_t const u, size_t const from, size_t const n, float const *const data)
    {
        File &f = file[k];
        std::vector<float> there( n * f.bytes / sizeof( float ) );
        char *p = reinterpret_cast<char*>( there.data() );
        size_t left = n * f.bytes, at = ( u * plane + from ) * f.bytes;
        while ( left )
        {
            std::shared_lock<std::shared_mutex> const lock( moving );
            ssize_t const got = ::pread( f.fd, p, left, off_t( at ) );
            if ( got < 0 and errno == EINTR ) continue;
            if ( got <= 0 ) { fail( f ); return; }
            p += got; at += size_t( got ); left -= size_t( got );
        }
        for (size_t i = 0; i < there.size(); ++i) there[i] += data[i];
        put( k, u, from, n, there.data() );
        std::shared_lock<std::shared_mutex> const lock( moving );
        if ( copies ) copies->changed( u );
    }
    // planes [u, u + some) of a file back from it
    bool read(std::string const &suffix, size_t const u, size_t const some, void *const to)
    {
        for (File &f : file)
        {
            if ( f.suffix != suffix ) continue;
            char *p = static_cast<char*>( to );
            size_t left = some * plane * f.bytes, at = u * plane * f.bytes;
            while ( left )
            {
                ssize_t const got = ::pread( f.fd, p, std::min( left, size_t( 1 ) << 26 ), off_t( at ) );
                if ( got < 0 and errno == EINTR ) continue;
                if ( got <= 0 ) return false;
                p += got; at += size_t( got ); left -= size_t( got );
            }
            return true;
        }
        return false;
    }
    // whole: each under the name that the run's outputs are put in place from (output_staging.h). An output folder that went away
    // in the meantime gets them back from the open files, in the rescue folder
    void finish(User_options const &u)
    {
        stopOnError();
        if ( copies )
        {
            copies->finish( [&](std::string const &suffix, size_t const p, size_t const some, void *const to) { return read( suffix, p, some, to ); } );
            gridCopies::waitForGrids( std::move( copies ) );
        }
#ifdef _WIN32
        for (File &f : file) { if ( ::close( f.fd ) != 0 ) fail( f ); f.fd = -1; }       // (an open file has a name for good there)
        stopOnError();
#endif
        std::vector<char> named( file.size(), 0 );
        for (size_t k = 0; k < file.size(); ++k)      // (from here on a run that is killed leaves files that nobody removes)
            named[k] = not moved and lamina_rename( file[k].path.c_str(), outputStagePartOf( file[k].name ).c_str() ) == 0;
        outputStageBegin( u.outputFilename );
        MESSAGE::Message message( u.verboseLevel );
        for (size_t k = 0; k < file.size(); ++k)
        {
            File &f = file[k];
            message << "Writing the " << f.what << " to the binary file '" << f.name << "' ...  ";
            std::string const from = named[k] ? outputStagePartOf( f.name ) : f.path, to = outputStagePath( f.name );
            if ( from != to and lamina_rename( from.c_str(), to.c_str() ) != 0 and not copy( f, from, to, planes * plane * f.bytes ) )
                throwError( "The finished output '" + from + "' could not be put into '" + to + "': " + std::strerror( errno )
                            + ". It is whole: once its folder is back, and before another run of this name, move it to '" + f.name + "'." );
            if ( f.fd >= 0 and ::close( f.fd ) != 0 ) { f.fd = -1; fail( f ); throwError( error, "." ); }
            f.fd = -1;
            message << "Done.\n";
        }
        message << MESSAGE::Flush;
    }
    // the file's bytes, 'all' of them, from its open descriptor where there is one, to another disk
    bool copy(File const &f, std::string const &from, std::string const &to, size_t const all)
    {
        int const in = f.fd >= 0 ? f.fd : ::open( from.c_str(), O_RDONLY ), out = in < 0 ? -1 : ::open( to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644 );
        std::vector<char> part( out < 0 ? 0 : size_t( 1 ) << 24 );
        size_t at = 0;
        bool good = out >= 0;
        while ( good and at < all )
        {
            ssize_t const got = ::pread( in, part.data(), std::min( part.size(), all - at ), off_t( at ) );
            if ( got < 0 and errno == EINTR ) continue;
            if ( got == 0 ) errno = EIO;
            good = got > 0;
            for (ssize_t done = 0; good and done < got; )
            {
                ssize_t const w = ::pwrite( out, part.data() + done, size_t( got - done ), off_t( at ) + off_t( done ) );
                if ( w < 0 and errno == EINTR ) continue;
                good = w > 0;
                done += good ? w : 0;
            }
            at += good ? size_t( got ) : 0;
        }
        int const why = errno;
        if ( out >= 0 ) { good = ::close( out ) == 0 and good; if ( not good ) std::remove( to.c_str() ); }
        if ( f.fd < 0 and in >= 0 ) ::close( in );
        if ( not good ) errno = why;
        return good;
    }
};

// The coarse and the fast-read copies of a run that has written its files in more than one sweep: from the files
inline void outputCopiesFromFiles(User_options const &u, int const threads)
{
    size_t const n = gridCopies::wantOf( u ).any() ? outputCopiesCells( u ) : 0;
    OutputPlanes files;
    files.plane = n * n;
    files.planes = n;
    for (gridCopies::Grid const &g : outputCopiesGrids( u ))
    {
        std::string const name = u.outputFilename + "." + g.suffix;
        int const fd = n > 0 ? ::open( outputStagePartOf( name ).c_str(), O_RDONLY ) : -1;
        if ( fd < 0 ) continue;                    // (one that only might have been written)
        files.add( name, "", g.values * sizeof( Real ) );
        files.file.back().fd = fd;
    }
    if ( files.file.empty() ) return;
    files.copy( u, threads, 0. );
    if ( files.copies )
    {
        files.copies->finish( [&](std::string const &suffix, size_t const p, size_t const some, void *const to) { return files.read( suffix, p, some, to ); } );
        gridCopies::waitForGrids( std::move( files.copies ) );
    }
    for (OutputPlanes::File &f : files.file) { ::close( f.fd ); f.fd = -1; }
}

#endif
