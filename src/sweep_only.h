/* What the tests ask of a run in one sweep of the box (docs/developing.md).
   LAMINA_SWEEP_ONLY=1: a run that leaves the sweep, for partitions or a tessellation by CGAL, ends with an error that names the
   function where it does and the reason. LAMINA_SWEEP_ONLY_LIST=FILE adds a line for each such run to FILE, with that variable or
   without it: the function, the reason and the command, between tabs.
   LAMINA_TEST_EXIT_AFTER_PLANES=K: a sweep dies, as if killed, once K planes of the grid have gone out. */
#ifndef SWEEP_ONLY_HEADER
#define SWEEP_ONLY_HEADER

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "env_knobs.h"
#include "message.h"
#include "posix_compat.h"

// A test's kill in the middle of a run: no handler runs, as after SIGKILL
[[noreturn]] inline void dieAsKilled()
{
    std::fflush( nullptr );
#ifndef _WIN32
    ::raise( SIGKILL );
#endif
    std::_Exit( 128 + SIGKILL );           // (Windows has no SIGKILL to raise)
}

namespace sweepOnly
{
struct Run
{
    std::string command, why;               // why: the reason that the choice of engine gave ("": it gave none)
    std::atomic<bool> listed{ false };      // (one line a run, from whichever thread is there first)
};
inline Run &run() { static Run r; return r; }

// The run leaves the sweep in 'function'; 'why' counts where the choice of engine has given no reason
inline void left(char const *const function, std::string const &why)
{
    Run &r = run();
    std::string const &reason = r.why.empty() ? why : r.why, list = Env::text( "LAMINA_SWEEP_ONLY_LIST" );
    if ( not list.empty() and not r.listed.exchange( true ) )
    {
        std::FILE *const f = std::fopen( list.c_str(), "a" );
        if ( f == nullptr )                 // (a run that is missing from the list looks like one that stayed in the sweep)
            throwError( "LAMINA_SWEEP_ONLY_LIST=", list, " cannot be opened to list this run: give the whole path of a file in a folder that exists." );
        std::fputs( ( std::string( function ) + "\t" + reason + "\t" + r.command + "\n" ).c_str(), f );
        std::fclose( f );
    }
    if ( Env::flag( "LAMINA_SWEEP_ONLY" ) )
        throwError( "LAMINA_SWEEP_ONLY=1 ends this run, which leaves the sweep of the box in ", function, "() (", reason, "): run it without that variable." );
}

// A run begins, or its next pass
inline void begins(std::string const &command)
{
    Run &r = run();
    r.command = command;
    r.why.clear();
    r.listed = false;
}

// The run leaves the sweep at the choice of engine, for the reason 'why' ("": it has an engine of its own)
inline void chosen(std::string const &why)
{
    run().why = why;
    if ( not why.empty() ) left( "DTFE", why );
}

// So many planes of the grid have gone out
inline void planesOut(long const planes)
{
    static long const last = Env::integer( "LAMINA_TEST_EXIT_AFTER_PLANES", 0 );
    if ( last > 0 and planes >= last ) dieAsKilled();
}
}

#endif
