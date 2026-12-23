#ifndef LAMINA_CELL_STREAM_MAPS_H
#define LAMINA_CELL_STREAM_MAPS_H

/* The per-stream maps: five grids made from '--ps-cell-streams' records, which Explore shows as fields (the field
   table's 'cell_streams' rows, src/field_table.h):
     '<root>.a_cellStreams'       the streams the run found in the cell (the records, fragments included)
     '<root>.a_cellStreamsMajor'  the streams that cover at least 5% of the cell (kFloor: the fragments a join leaves
                                  in dense cells drop out; docs/running.md)
     '<root>.a_stream1Den'        the heaviest stream's own density: its mass over the volume it covers, / rho_bar
     '<root>.a_stream2Den'        the second-heaviest stream's own density (0 where the cell holds one stream)
     '<root>.a_stream1Share'      the heaviest stream's share of the cell's mass
   from '<root>.a_stream_n' (uint32 per cell, x slowest: the streams found) and '<root>.a_stream_rec' (float32 x 5 per
   stream kept, cell by cell, heaviest first: rho_s/rho_bar, volume fraction, vx vy vz). A cell keeps at most the
   run's cap of records (--ps-cell-streams K), the K-th holding the lighter rest, so '.a_cellStreams' is the count
   found and the others read the records kept: '.a_cellStreamsMajor' may count the merged rest as one stream, and at
   a cap of 2 '.a_stream2Den' is the rest's density. Each grid is raw values of the run's precision, cell by cell as
   the run's other grids. The binaries call it at the end of a '--ps-cell-streams' run; 'lamina streams' for an
   output made before. Header-only and free of lamina's code, so the binaries (C++17) and lamina (C++20) both use it. */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "posix_compat.h"

namespace cellstreammaps {

// the maps' file suffixes, in the order written (the field table's suffixes after '.a_')
inline constexpr const char *kSuffixes[] = {"cellStreams", "cellStreamsMajor", "stream1Den", "stream2Den", "stream1Share"};
inline constexpr int kMaps = 5;
inline constexpr double kFloor = 0.05;

struct Result {
    bool ok = false;
    std::string error;
    uint64_t cells = 0, records = 0, multi = 0, major_multi = 0;   // multi: cells of >= 2 streams (>= 2 major ones)
    uint64_t cap = 0, capped = 0;   // the records a cell keeps at most (0: none was needed), the cells over it
};

namespace detail {
inline long long fileSize(std::FILE *f)
{
    if ( ::fseeko( f, 0, SEEK_END ) != 0 ) return -1;      // (fseek's long has 32 bits on Windows)
    long long const n = ::ftello( f );
    ::fseeko( f, 0, SEEK_SET );
    return n;
}
struct File {
    std::FILE *f = nullptr;
    File() = default;
    File(std::string const &p, char const *mode) : f( std::fopen( p.c_str(), mode ) ) {}
    ~File() { if ( f ) std::fclose( f ); }
    File(File const &) = delete;
    File &operator=(File const &) = delete;
    File(File &&o) noexcept : f( o.f ) { o.f = nullptr; }
    bool close() { bool const ok = f == nullptr || std::fclose( f ) == 0; f = nullptr; return ok; }
};

// the cap K that makes sum_c min(n_c, K) the number of records (0 when no cell was capped), from a histogram of the
// counts; -1 when none does
inline long long inferCap(std::vector<uint64_t> const &hist, uint64_t records)
{
    uint64_t total = 0, cells = 0;
    for (size_t n = 0; n < hist.size(); ++n) { total += hist[n] * n; cells += hist[n]; }
    if ( total == records ) return 0;
    if ( total < records ) return -1;
    // sum min(n, K) grows by the cells with n > K as K steps up
    uint64_t sum = 0, below = hist.empty() ? 0 : hist[0];   // below: cells with n <= K
    for (size_t K = 1; K < hist.size(); ++K)
    {
        sum += cells - below;          // each cell with n >= K adds one record at step K
        below += hist[K];
        if ( sum == records ) return (long long)( K );
        if ( sum > records ) return -1;
    }
    return -1;
}
} // namespace detail

/* Make the five maps of '<root>' with values of type T (float for a single-precision run, double for a double one).
   cap: the run's --ps-cell-streams K (0: found from the files, as 'lamina streams' does). floor: the volume fraction
   a stream must cover to count in '.a_cellStreamsMajor' (the field table's label says 5%). Writes each map to
   '<map>.partial' and renames it when all five are complete; on failure the partial files are removed and Result.error
   says why. 'chunk' cells are read at a time (the records of a chunk are held: ~20 B a record). */
template <class T>
Result write(std::string const &root, uint64_t cap = 0, double floor = kFloor, size_t chunk = size_t(1) << 20)
{
    Result r;
    std::string const cntName = root + ".a_stream_n", recName = root + ".a_stream_rec";
    detail::File cf( cntName, "rb" ), rf( recName, "rb" );
    if ( !cf.f ) { r.error = "cannot read '" + cntName + "'"; return r; }
    if ( !rf.f ) { r.error = "cannot read '" + recName + "'"; return r; }
    long long const cntBytes = detail::fileSize( cf.f ), recBytes = detail::fileSize( rf.f );
    if ( cntBytes <= 0 || cntBytes % 4 != 0 ) { r.error = "'" + cntName + "' is not a whole number of uint32 counts"; return r; }
    if ( recBytes < 0 || recBytes % 20 != 0 ) { r.error = "'" + recName + "' is not a whole number of 5-float records"; return r; }
    r.cells = uint64_t( cntBytes / 4 );
    uint64_t const recTotal = uint64_t( recBytes / 20 );
    chunk = std::max<size_t>( chunk, 1 );
    std::vector<uint32_t> n( chunk );
    {   // the records the counts call for: with the run's cap, or the cap that fits (a first pass over the counts)
        std::vector<uint64_t> hist;
        for (uint64_t c0 = 0; c0 < r.cells; c0 += chunk)
        {
            size_t const k = size_t( std::min<uint64_t>( chunk, r.cells - c0 ) );
            if ( std::fread( n.data(), sizeof(uint32_t), k, cf.f ) != k ) { r.error = "cannot read '" + cntName + "'"; return r; }
            for (size_t i = 0; i < k; ++i)
            {
                if ( n[i] >= hist.size() ) hist.resize( size_t( n[i] ) + 1, 0 );
                ++hist[ n[i] ];
            }
        }
        std::fseek( cf.f, 0, SEEK_SET );
        uint64_t want = 0;
        for (size_t v = 0; v < hist.size(); ++v) want += hist[v] * ( cap > 0 ? std::min<uint64_t>( v, cap ) : v );
        if ( cap > 0 && want != recTotal )
        {
            r.error = "'" + recName + "' holds " + std::to_string( recTotal ) + " records, not the " + std::to_string( want ) +
                      " that '" + cntName + "' calls for at " + std::to_string( cap ) + " a cell";
            return r;
        }
        if ( cap == 0 )
        {
            long long const k = detail::inferCap( hist, recTotal );
            if ( k < 0 )
            {
                r.error = "'" + recName + "' holds " + std::to_string( recTotal ) + " records, which no cap on '" + cntName +
                          "' (" + std::to_string( want ) + " streams) gives";
                return r;
            }
            cap = uint64_t( k );
        }
        for (size_t v = 0; v < hist.size(); ++v)
            if ( cap > 0 && v > cap ) r.capped += hist[v];
        if ( r.capped == 0 ) cap = 0;
        r.cap = cap;
    }
    std::vector<std::string> names, partial;
    std::vector<detail::File> out;
    for (char const *s : kSuffixes)
    {
        names.push_back( root + ".a_" + s );
        partial.push_back( names.back() + ".partial" );
        out.emplace_back( partial.back(), "wb" );
    }
    auto fail = [&](std::string const &why) {
        for (auto &o : out) o.close();
        for (auto const &p : partial) std::remove( p.c_str() );
        r.ok = false;
        r.error = why;
        return r;
    };
    for (int m = 0; m < kMaps; ++m)
        if ( !out[m].f ) return fail( "cannot write '" + partial[m] + "': " + std::strerror( errno ) );
    std::vector<float> rec;
    std::vector<T> maps[kMaps];
    for (auto &v : maps) v.resize( chunk );
    for (uint64_t c0 = 0; c0 < r.cells; c0 += chunk)
    {
        size_t const k = size_t( std::min<uint64_t>( chunk, r.cells - c0 ) );
        if ( std::fread( n.data(), sizeof(uint32_t), k, cf.f ) != k ) return fail( "cannot read '" + cntName + "'" );
        auto kept = [cap](uint32_t v) { return cap > 0 ? uint32_t( std::min<uint64_t>( v, cap ) ) : v; };
        uint64_t want = 0;
        for (size_t i = 0; i < k; ++i) want += kept( n[i] );
        if ( r.records + want > recTotal )
            return fail( "'" + recName + "' holds fewer records than '" + cntName + "' counts (" + std::to_string( recTotal ) + ")" );
        rec.resize( size_t( want ) * 5 );
        if ( want > 0 && std::fread( rec.data(), sizeof(float), rec.size(), rf.f ) != rec.size() )
            return fail( "cannot read '" + recName + "'" );
        float const *p = rec.data();
        for (size_t i = 0; i < k; ++i)
        {
            uint32_t const ns = n[i], nk = kept( ns );
            // the records come heaviest first (past the cap the last one holds the lighter rest, so it is not
            // compared): the first is the heaviest stream, the second the next
            double const rho1 = nk > 0 ? p[0] : 0., vf1 = nk > 0 ? p[1] : 0.;
            double const rho2 = nk > 1 ? p[5] : 0., vf2 = nk > 1 ? p[6] : 0.;
            double sum = 0.;
            uint32_t major = 0;
            for (uint32_t s = 0; s < nk; ++s)
            {
                sum += p[5*s];
                if ( p[5*s + 1] >= floor ) ++major;
            }
            maps[0][i] = T( ns );
            maps[1][i] = T( major );
            maps[2][i] = T( vf1 > 0. ? rho1 / vf1 : 0. );
            maps[3][i] = T( vf2 > 0. ? rho2 / vf2 : 0. );
            maps[4][i] = T( sum > 0. ? rho1 / sum : 0. );
            r.multi += ns > 1;
            r.major_multi += major > 1;
            p += 5 * size_t( nk );
        }
        r.records += want;
        for (int m = 0; m < kMaps; ++m)
            if ( std::fwrite( maps[m].data(), sizeof(T), k, out[m].f ) != k )
                return fail( "cannot write '" + partial[m] + "': " + std::strerror( errno ) );
    }
    if ( r.records != recTotal )
        return fail( "'" + recName + "' holds more records (" + std::to_string( recTotal ) + ") than '" + cntName +
                     "' counts (" + std::to_string( r.records ) + ")" );
    for (int m = 0; m < kMaps; ++m)
        if ( !out[m].close() ) return fail( "cannot write '" + partial[m] + "': " + std::strerror( errno ) );
    for (int m = 0; m < kMaps; ++m)
        if ( lamina_rename( partial[m].c_str(), names[m].c_str() ) != 0 )
            return fail( "cannot rename '" + partial[m] + "': " + std::strerror( errno ) );
    r.ok = true;
    return r;
}

} // namespace cellstreammaps

#endif
