// lamina streams: the per-stream maps of an output made with PS-DTFE '--ps-cell-streams' (src/cell_stream_maps.h),
// from its '.a_stream_n' and '.a_stream_rec': for an output written before the run made them itself, or to make them
// again. Explore shows them as fields: the streams in each cell, those covering at least 5% of it, the two heaviest
// streams' own densities and the heaviest stream's share of the cell's mass.
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>

#include "../cell_stream_maps.h"
#include "cli.h"
#include "tools.h"

namespace lamina {

namespace {
namespace fs = std::filesystem;

// the run's precision from a grid beside the records: '.a_den' (1 value a cell), else '.a_vel' (3); 0 when neither
// says (no grid, or a size that fits neither float32 nor float64)
int grid_bytes(const std::string& root, uint64_t cells) {
    for (const auto& [sfx, comps] : {std::pair<const char*, uint64_t>{".a_den", 1}, {".a_vel", 3}, {".a_streams", 1}}) {
        std::error_code ec;
        const auto n = fs::file_size(root + sfx, ec);
        if (ec) continue;
        if (n == cells * comps * 4) return 4;
        if (n == cells * comps * 8) return 8;
    }
    return 0;
}
}  // namespace

int run_streams(int argc, char** argv) {
    std::string root, precision = "auto";
    int cap = 0;
    po::options_description opts(
        "lamina streams <root> [--precision auto|single|double] [--cap K]\n\n"
        "The per-stream maps of a PS-DTFE output made with '--ps-cell-streams', from its '<root>.a_stream_n' and "
        "'<root>.a_stream_rec': '<root>.a_cellStreams' (the streams in each cell), '.a_cellStreamsMajor' (those "
        "covering at least 5% of the cell), '.a_stream1Den' and '.a_stream2Den' (the heaviest and second-heaviest "
        "stream's own density, its mass over the volume it covers, / rho_bar) and '.a_stream1Share' (the heaviest "
        "stream's share of the cell's mass). A run with '--ps-cell-streams' writes them itself; this makes them for "
        "an output written before, or again. Explore shows them as fields.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("precision", po::value(&precision), "the maps' values: float32 (single), float64 (double), or 'auto' (default): "
                                              "as the output's density grid")
        ("cap", po::value(&cap), "the run's --ps-cell-streams K, checked against the files (default: found from them)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&root));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("streams", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (root.empty()) {
        std::cerr << "lamina streams: give the output's root (the path before '.a_stream_n')" << std::endl;
        return 2;
    }
    for (const char* sfx : {".a_stream_n", ".a_stream_rec"})
        if (root.size() > 12 && root.compare(root.size() - std::string(sfx).size(), std::string::npos, sfx) == 0)
            root.resize(root.size() - std::string(sfx).size());   // (the counts' or records' file named instead)
    std::error_code ec;
    const auto cnt = fs::file_size(root + ".a_stream_n", ec);
    if (ec) {
        std::cerr << "lamina streams: no '" << root << ".a_stream_n': the output was not made with '--ps-cell-streams'"
                  << std::endl;
        return 1;
    }
    int bytes = precision == "single" ? 4 : precision == "double" ? 8 : precision == "auto" ? -1 : 0;
    if (bytes == 0) {
        std::cerr << "lamina streams: --precision takes auto, single or double, not '" << precision << "'" << std::endl;
        return 2;
    }
    if (bytes < 0) bytes = grid_bytes(root, cnt / 4);
    if (bytes == 0) bytes = 4;
    const cellstreammaps::Result r =
        bytes == 8 ? cellstreammaps::write<double>(root, uint64_t(std::max(cap, 0)))
                   : cellstreammaps::write<float>(root, uint64_t(std::max(cap, 0)));
    if (!r.ok) {
        std::cerr << "lamina streams: " << r.error << std::endl;
        return 1;
    }
    std::cout << "lamina streams: " << r.records << " streams kept in " << r.cells << " cells; " << r.multi
              << " cells hold 2 or more, " << r.major_multi << " 2 or more covering at least 5% of the cell";
    if (r.capped > 0) std::cout << ", " << r.capped << " over the cap of " << r.cap;
    std::cout << " -> '"
              << root << ".a_cellStreams', '.a_cellStreamsMajor', '.a_stream1Den', '.a_stream2Den', '.a_stream1Share' ("
              << (bytes == 8 ? "float64" : "float32") << ")" << std::endl;
    return 0;
}

}  // namespace lamina
