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


/*
    Runtime user messages, filtered by 'verboseLevel' (3 all, incl. percentages; 2 user messages, warnings, errors; 1 the
    short log (the lines of a 'Message m( brief( level ) )'), warnings, errors; 0 errors only; bothLogs: 3 and 1 in one
    stream, see split_log.h). Streamed with operator<<, e.g. Message m(level); m << "x = " << 10 << "\n"; */


#ifndef MESSAGE_HEADER
#define MESSAGE_HEADER

#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <cstdlib>
#include "posix_compat.h"

#include "env_knobs.h"
#include "split_log.h"


#define OUT std::cout


namespace MESSAGE
{

// ANSI colours for the runtime log; emitted only when stdout is a real terminal and NO_COLOR is unset or empty, so piped output stays clean.
// CLICOLOR_FORCE (a flag: on unless empty, 0, false, no or off) forces colours through pipes -- run_ps_dtfe.sh sets it so colours survive its 'tee' runlog pipe.
inline bool colorEnabled()
{
    static bool const enabled = []()
    {
        if ( Env::isSet("NO_COLOR") )
            return false;
        if ( Env::flag("CLICOLOR_FORCE") )
            return true;
        return isatty(STDOUT_FILENO)==1;
    }();
    return enabled;
}
inline char const* cRed()     { return colorEnabled() ? "\033[1;31m" : ""; }  // errors
inline char const* cYellow()  { return colorEnabled() ? "\033[1;33m" : ""; }  // warnings
inline char const* cGreen()   { return colorEnabled() ? "\033[1;32m" : ""; }  // timings / success / progress
inline char const* cCyan()    { return colorEnabled() ? "\033[1;36m" : ""; }  // section banners / headers
inline char const* cBlue()    { return colorEnabled() ? "\033[1;34m" : ""; }  // file paths / I/O
inline char const* cMagenta() { return colorEnabled() ? "\033[1;35m" : ""; }  // physics results (density, streams, ...)
inline char const* cYellowD() { return colorEnabled() ? "\033[33m"   : ""; }  // labels / keys (non-bold)
inline char const* cDim()     { return colorEnabled() ? "\033[2m"    : ""; }  // separators / secondary
inline char const* cBold()    { return colorEnabled() ? "\033[1m"    : ""; }
inline char const* cReset()   { return colorEnabled() ? "\033[0m"    : ""; }

// Horizontal rule of repeated character 'c'.
inline std::string hrule( char c = '=', int width = 74 )
{ return std::string( size_t(width<0?0:width), c ); }

// Section banner: title centred between '=' rules (cyan+bold).
inline std::string banner( std::string const &title )
{
    size_t const W = 74;
    std::string t = "  " + title + "  ";
    size_t const pad  = ( t.size() < W ) ? ( W - t.size() ) : size_t(0);
    size_t const left = pad / 2;
    std::ostringstream o;
    o << "\n" << cCyan() << std::string(left,'=') << t << std::string(pad-left,'=')
      << cReset() << "\n";
    return o.str();
}

// Format a duration in seconds as "Hh Mm Ss" / "Mm Ss" / "Ss".
inline std::string formatDuration( double seconds )
{
    if ( seconds < 0. ) seconds = 0.;
    long s = long( seconds + 0.5 );
    long const h = s/3600; s %= 3600;
    long const m = s/60;   s %= 60;
    std::ostringstream o;
    if      ( h>0 ) o << h << "h " << m << "m " << s << "s";
    else if ( m>0 ) o << m << "m " << s << "s";
    else            o << s << "s";
    return o.str();
}


// What this thread has said since its last line end or Flush. It goes out in one piece: another partition's thread may be writing a line of its own.
struct Held
{
    std::string text;
    ~Held() { write(); }
    void write()
    {
        if ( text.empty() ) return;
        OUT.write( text.data(), std::streamsize( text.size() ) );
        text.clear();
    }
    void add(std::string const &piece, bool const endsLine)
    {
        text += piece;
        if ( endsLine ) write();
    }
    void flush()
    {
        write();
        OUT << std::flush;
    }
};
inline Held &held() { static thread_local Held h; return h; }

// 'x' as OUT would write it (a manipulator changes OUT for what follows)
template <typename T>
std::string asWritten(T const &x)
{
    std::ostringstream text;
    text.copyfmt( OUT );
    text << x;
    OUT.copyfmt( text );
    return text.str();
}


// Sentinel ending an error message; printing it terminates the program (must be sent).
struct EndErrorMessage
{
    inline friend std::ostream& operator << (std::ostream& out, EndErrorMessage &end)
    {
        out << " The program ended unsuccessfully!\n\n";
        exit( EXIT_FAILURE );
        return out;
    }
};


// Sentinel ending a warning message.
struct EndWarningMessage
{
    inline friend std::ostream& operator << (std::ostream& out, EndWarningMessage &end)
    {
        out << "\n\n" << std::flush;
        return out;
    }
};


// Flushes a message from the buffer.
struct FlushMessage
{
    inline friend std::ostream& operator << (std::ostream& out, FlushMessage &end)
    {
        out << std::flush;
        return out;
    }
};



// Error message; always printed. Must end with 'EndError' to terminate the program.
struct Error
{
    int _verboseLevel;  // unused; kept for consistency with the other message classes
    int iterationNo;

    Error(void)
    {
        _verboseLevel = 0;
        iterationNo = 0;
    }
    Error(int const verboseLevel)
    {
        if ( verboseLevel<0 )
            OUT << "\n\n~~~ ERROR ~~~ " << "The constructor of the 'Error' class must receive an integer value >= " << 0 << ". This represents the verbose level of the program - check 'message.h' for additional details." << " The program ended unsuccessfully!\n";
        _verboseLevel = verboseLevel;
        iterationNo = 0;
    }
    
    template <typename T>
    inline Error& operator << (T right)
    {
        if ( (iterationNo++)==0 )
        {
            held().write();
            OUT << "\n\n" << cRed() << "~~~ ERROR ~~~ " << cReset();
        }
        OUT << right;
        return *this;
    }
};


// Warning message; printed only if verbose level >= 1. Must end with 'EndWarning'.
struct Warning
{
    int _verboseLevel;
    int iterationNo;

    Warning(int const verboseLevel)
    {
        if ( verboseLevel<0 )
        {
            Error error;
            error << "The constructor of the 'Warning' class must receive an integer value >= " << 0 << ". This represents the verbose level of the program - check 'message.h' for additional details." << EndErrorMessage();
        }
        _verboseLevel = verboseLevel;
        iterationNo = 0;
    }
    
    template <typename T>
    inline Warning& operator << (T right)
    {
        if ( _verboseLevel<1 )
            return *this;
        if ( (iterationNo++)==0 )
            held().text += std::string( "\n\n" ) + cYellow() + "~~~ WARNING ~~~ " + cReset();
        held().text += asWritten( right );
        return *this;
    }
    inline Warning& operator << (EndWarningMessage)
    {
        if ( _verboseLevel<1 )
            return *this;
        held().text += "\n\n";
        held().flush();
        return *this;
    }
};


// Level 4: the whole log and the short one in one stream, what only one of them has between that one's marks.
int const bothLogs = 4, onlyShort = 5;

// The level of a message that belongs in the short log: 'Message m( brief( level ) )' prints at every level but 0.
inline int brief(int const verboseLevel) { return verboseLevel == 1 or verboseLevel == bothLogs ? 2 : verboseLevel; }
// ... and of one that the short log has instead of the whole one's own words.
inline int shortOnly(int const verboseLevel) { return verboseLevel == 1 ? 2 : verboseLevel == bothLogs ? onlyShort : 0; }


// Sends a message to the user; printed only if verbose level >= 2.
struct Message
{
    int _verboseLevel;
    int _percentangeDone;
    
    
    Message(int const verboseLevel)
    {
        if ( verboseLevel<0 )
        {
            Error error;
            error << "The constructor of the 'Message' class must receive an integer value >= " << 0 << ". This represents the verbose level of the program - check 'message.h' for additional details." << EndErrorMessage();
        }
        _verboseLevel = verboseLevel;
        _percentangeDone = 0;
    }

    template <typename T>
    inline Message& operator << (T right)
    {
        if ( _verboseLevel<2 )
            return *this;
        std::string const text = asWritten( right );
        held().add( _verboseLevel>=bothLogs ? splitLog::marked( text, _verboseLevel==onlyShort ) : text,
                    not text.empty() and text.back()=='\n' );
        return *this;
    }
    inline Message& operator << (FlushMessage)
    {
        if ( _verboseLevel>=2 )
            held().flush();
        return *this;
    }
    
    inline void updateProgress(int const percentageDone)      // (drawn over: for a screen only)
    {
        if ( _verboseLevel!=3 or _percentangeDone==percentageDone )
            return;
        _percentangeDone = percentageDone;
        char const del[4] = "\b\b\b";
        held().write();
        OUT << std::setw(2) << _percentangeDone << "\%" << std::flush << del;
    }
};



// Prints array/vector elements to a string, joined by 'separation'.
template <typename T>
std::string printElements(T *ptr, size_t const size, std::string separation=" ")
{
    if ( size<1 ) return "";
    
    std::ostringstream buffer;
    buffer << ptr[0];
    for (size_t i=1; i<size; ++i)
        buffer << separation << ptr[i];
    return buffer.str();
}
template <typename T>
std::string printElements(T &vec, std::string separation=" ")
{
    return printElements( &(vec[0]), vec.size(), separation );
}


static const EndErrorMessage   EndError   = EndErrorMessage();
static const EndWarningMessage EndWarning = EndWarningMessage();
static const FlushMessage      Flush      = FlushMessage();
} // end namespace MESSAGE




// Throw an error message (1 to 5 parts) and stop the program; for more parts use MESSAGE::Error directly.
template <typename T1, typename T2, typename T3, typename T4, typename T5>
void throwError(T1 message_1,
                T2 message_2,
                T3 message_3,
                T4 message_4,
                T5 message_5)
{
    MESSAGE::Error error;
    error << message_1 << message_2 << message_3 << message_4 <<  message_5 << MESSAGE::EndError;
}
template <typename T1, typename T2, typename T3, typename T4>
void throwError(T1 m1, T2 m2, T3 m3, T4 m4)
{
    throwError( m1, m2, m3, m4, "" );
}
template <typename T1, typename T2, typename T3>
void throwError(T1 m1, T2 m2, T3 m3)
{
    throwError( m1, m2, m3, "", "" );
}
template <typename T1, typename T2>
void throwError(T1 m1, T2 m2)
{
    throwError( m1, m2, "", "", "" );
}
template <typename T1>
void throwError(T1 m1)
{
    throwError( m1, "", "", "", "" );
}


#endif
