/* '--ps-cell-streams', both paths (ps_lattice_run.cc, ps_cell_streams_finish.cc): after the records are written, the
   five per-stream maps Explore shows (src/cell_stream_maps.h): the streams in each cell, those covering at least 5%
   of it, the two heaviest streams' own densities and the heaviest one's share of the cell's mass, as grids of the
   run's precision. A failure leaves the records and the grids and says how to make
   the maps later ('lamina streams'). */

#if NO_DIM==3
#include "../cell_stream_maps.h"
#include "../output_staging.h"

#include <chrono>

static void psCellStreamMaps(User_options const &userOptions)
{
    if ( userOptions.psCellStreams <= 0 ) return;
    for (char const *const records : { ".a_stream_n", ".a_stream_rec" }) outputStageDirect( userOptions.outputFilename + records );
    auto const t0 = std::chrono::steady_clock::now();
    double const floor = cellstreammaps::kFloor;
    cellstreammaps::Result const r = cellstreammaps::write<Real>( userOptions.outputFilename, uint64_t( userOptions.psCellStreams ), floor );
    if ( !r.ok )
    {
        MESSAGE::Warning warning( userOptions.verboseLevel );
        warning << "'--ps-cell-streams': the per-stream maps were not written (" << r.error << "); the records are "
                << "kept, and './lamina streams " << userOptions.outputFilename << "' makes the maps from them.\n"
                << MESSAGE::EndWarning;
        return;
    }
    for (char const *const map : cellstreammaps::kSuffixes) outputStageDirect( userOptions.outputFilename + ".a_" + map );
    double const secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    MESSAGE::Message message( userOptions.verboseLevel );
    message << "PS-DTFE per-stream maps: " << r.multi << " of " << r.cells << " cells hold 2 or more streams, "
            << r.major_multi << " 2 or more covering at least " << floor << " of the cell";
    if ( r.capped > 0 ) message << ", " << r.capped << " cells over the cap (their last stream kept holds the rest)";
    message << "; " << secs << " s -> '"
            << userOptions.outputFilename << ".a_cellStreams', '.a_cellStreamsMajor', '.a_stream1Den', "
            << "'.a_stream2Den', '.a_stream1Share'\n" << MESSAGE::Flush;
}
#endif
