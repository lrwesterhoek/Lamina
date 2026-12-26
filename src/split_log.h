/* The whole log and the short one of a program in one stream (LAMINA_SPLIT_LOG=1, set by lamina for the programs it runs):
   what only the whole log has stands between SO and SI, what only the short one has between STX and ETX, the rest is in
   both. splitLog::Reader takes the stream apart; text without marks goes into both as it is. Plain C++17. */
#ifndef LAMINA_SPLIT_LOG_H
#define LAMINA_SPLIT_LOG_H

#include <string>
#include <string_view>

namespace splitLog
{
char const WHOLE_BEGIN = '\x0e', WHOLE_END = '\x0f', SHORT_BEGIN = '\x02', SHORT_END = '\x03';

inline std::string marked(std::string const &text, bool const onlyShort)
{
    if ( text.empty() ) return text;
    return ( onlyShort ? SHORT_BEGIN : WHOLE_BEGIN ) + text + ( onlyShort ? SHORT_END : WHOLE_END );
}

struct Reader
{
    std::string whole, brief;      // the two logs' share of the last piece

    void read(std::string_view const piece)
    {
        whole.clear();
        brief.clear();
        for (char const c : piece)
            if ( c == WHOLE_BEGIN ) ++inWhole;
            else if ( c == WHOLE_END ) inWhole -= inWhole > 0;
            else if ( c == SHORT_BEGIN ) ++inShort;
            else if ( c == SHORT_END ) inShort -= inShort > 0;
            else
            {
                if ( inShort == 0 ) whole += c;
                if ( inWhole == 0 ) brief += c;
            }
    }

private:
    int inWhole = 0, inShort = 0;
};
}

#endif
