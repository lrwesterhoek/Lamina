/* The grid cells whose value may be wrong because the tessellation does not reach all of them (padding_test.h), counted over the
   threads and partitions of a run: one warning for each kind of field at its end. */
#ifndef LAMINA_INCOMPLETE_CELLS_H
#define LAMINA_INCOMPLETE_CELLS_H

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#include "message.h"

namespace incompleteCells {

struct Count { size_t incomplete = 0, cells = 0; std::string files; };
inline std::mutex guard;
inline std::map<std::string, Count> counts;       // by what is counted: "density", "fields"

// 'incomplete' of a part's 'cells', listed in files that begin with 'files'
inline void add(std::string const &what, size_t const incomplete, size_t const cells, std::string const &files)
{
    std::lock_guard<std::mutex> const lock( guard );
    Count &c = counts[what];
    c.incomplete += incomplete;
    c.cells += cells;
    c.files = files;
}

inline void report(int const verboseLevel, bool const periodic)
{
    std::lock_guard<std::mutex> const lock( guard );
    for (auto const &[what, c] : counts)
    {
        if ( c.incomplete == 0 ) continue;
        char share[32];
        std::snprintf( share, sizeof share, "%.3g%%", 100. * double( c.incomplete ) / double( c.cells ) );
        MESSAGE::Warning warning( verboseLevel );
        warning << ( what == "density" ? "The density is" : "The other fields are" ) << " incomplete in " << c.incomplete << " grid cells (" << share
                << "), which the tessellation does not cover: use " << ( periodic ? "" : "'--periodic' for a periodic box, or " )
                << "a larger '--padding'. See '" << c.files << "*'." << MESSAGE::EndWarning;
    }
    counts.clear();
}

} // namespace incompleteCells

#endif
