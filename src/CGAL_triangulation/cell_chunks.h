/* The tessellation build's per-cell passes (the canonical vertex order, ps_vertex_order.h; the occupancy map, ps_serve.cc) on
   the free cores (thread_count.h poolRanges); the cache save forms its index arrays in chunks of its own
   (tessellation_cache.h writeTriangulationBlocks). The finite cells go in chunks whose handles the CALLING thread collects: no CGAL
   iterator runs while a chunk's threads do (the compact container keeps its bookkeeping in a cell's neighbour slot), and each
   cell is one thread's. Every result is the one-thread loop's: a pass forms per-cell values in parallel and leaves any sum
   over cells to the caller, in iteration order. */

#ifndef CELL_CHUNKS_HEADER
#define CELL_CHUNKS_HEADER

#include <cstddef>
#include <vector>

#include "triangulation_common.h"
#include "../thread_count.h"

constexpr size_t kCellChunk       = size_t(1) << 18;    // handles per chunk (2 MB)
constexpr size_t kCellChunkMinPer = size_t(1) << 14;    // cells per thread at least
constexpr int    kCellChunkCap    = 16;                 // threads per chunk at most (the pool's free cores decide)

#if NO_DIM == 3
// f(cells, count) for the finite cells, in iteration order, a chunk at a time
template <class F>
inline void forFiniteCellChunks(DT &dt, F &&f)
{
    std::vector<Cell_handle> chunk;
    chunk.reserve( kCellChunk );
    for (DT::Finite_cells_iterator it = dt.finite_cells_begin(); it != dt.finite_cells_end(); ++it)
    {
        chunk.push_back( it );
        if ( chunk.size() == kCellChunk )
        {
            f( static_cast<Cell_handle const*>( chunk.data() ), chunk.size() );
            chunk.clear();
        }
    }
    if ( not chunk.empty() ) f( static_cast<Cell_handle const*>( chunk.data() ), chunk.size() );
}

// g(lo, hi) over one chunk's [0, count) on the caller and the pool's free cores
template <class G>
inline void chunkRanges(size_t const count, G const &g)
{
    poolRanges( count, kCellChunkMinPer, kCellChunkCap, g );
}
#endif

#endif
