// 'lamina bricks': writes the fast-read copies of outputs' grids, or times a read from one (bricks.h).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <boost/program_options.hpp>

#include "../grids/bricks.h"
#include "../base/cli.h"
#include "tools.h"
#include "../base/util.h"

namespace po = boost::program_options;

namespace lamina {

namespace {

// 'lamina bricks <output> --read SPEC --out PATH'
int read_command(const std::vector<std::string>& outputs, const std::string& spec, const std::string& out_path) {
    if (outputs.size() != 1 || out_path.empty()) {
        std::cerr << "lamina bricks --read: one <output> and --out" << std::endl;
        return 2;
    }
    std::vector<std::string> part;
    {
        std::string w;
        for (char c : spec + ":") {
            if (c == ':') part.push_back(w), w.clear();
            else w += c;
        }
    }
    std::string why;
    const auto g = part.size() >= 2 ? bricked_grid(outputs[0], part[0], why) : std::nullopt;
    if (!g) {
        std::cerr << "lamina bricks --read: " << (part.size() < 2 ? "SPEC is SUFFIX:AXIS:FIRST[:LAST] or SUFFIX:x0,x1,y0,y1,z0,z1" : why) << std::endl;
        return 1;
    }
    std::vector<unsigned char> buf;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (part.size() == 2) {
            std::vector<int64_t> v;
            std::string w;
            for (char c : part[1] + ",") {
                if (c == ',') v.push_back(std::stoll(w)), w.clear();
                else w += c;
            }
            if (v.size() != 6) throw std::runtime_error("a box is x0,x1,y0,y1,z0,z1");
            const int64_t lo[3] = {v[0], v[2], v[4]}, hi[3] = {v[1], v[3], v[5]};
            g->read_box(lo, hi, buf);
        } else {
            const std::string ax = part[1];
            const int axis = ax == "x" || ax == "0" ? 0 : ax == "y" || ax == "1" ? 1 : ax == "z" || ax == "2" ? 2 : -1;
            const int64_t first = std::stoll(part[2]);
            const int64_t last = part.size() > 3 && !part[3].empty() ? std::stoll(part[3]) : first + 1;
            g->read_slab(axis, first, last, buf);
        }
    } catch (const std::exception& e) {
        std::cerr << "lamina bricks --read: " << e.what() << std::endl;
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f || std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) {
        if (f) std::fclose(f);
        std::cerr << "lamina bricks --read: cannot write " << out_path << std::endl;
        return 1;
    }
    std::fclose(f);
    std::printf("read %zu bytes in %.4f s\n", buf.size(), secs);
    return 0;
}

}  // namespace

int run_bricks(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::string suffixes, read_spec, read_out;
    bool all = false, force = false;
    double keep_free_pct = 0, keep_free_gb = 0;
    po::options_description opts(
        "lamina bricks <output>... [options]\n\n"
        "Fast-read copies of an output's grids for Explore: bricks of 32^3 cells in '<folder>/bricks', by default of the "
        "density and the velocity. The run drivers make them for grids of 512^3 or more. <output> is '<folder>/<prefix>'.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("all", po::bool_switch(&all), "every grid file of the output (the mean-field grids and extras too)")
        ("suffixes", po::value(&suffixes), "these grid files, space- or comma-separated suffixes ('a_den,a_velDivMean')")
        ("force", po::bool_switch(&force), "write copies that are up to date again")
        ("keep-free", po::value(&keep_free_pct), "write nothing where less than this % of the disk would stay free (default 0)")
        ("keep-free-gb", po::value(&keep_free_gb), "the same in GB (default 0; the larger of the two counts)")
        ("read", po::value(&read_spec), "read from the copy: SUFFIX:AXIS:FIRST[:LAST] (planes) or SUFFIX:x0,x1,y0,y1,z0,z1 (a "
                                        "box), to --out")
        ("out", po::value(&read_out), "where --read writes");
    po::options_description hidden;
    hidden.add_options()("outputs", po::value(&outputs)->multitoken());
    po::positional_options_description pos;
    pos.add("outputs", -1);
    po::options_description allopts;
    allopts.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("bricks", argc, argv, allopts, pos, vm)) return 2;
    if (vm.count("help") || outputs.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    if (!read_spec.empty()) return read_command(outputs, read_spec, read_out);
    if (all && !suffixes.empty()) {
        std::cerr << "lamina bricks: --all and --suffixes exclude each other" << std::endl;
        return 2;
    }
    // each output on its own: one that fails (a missing grid, a read error after a disk hiccup) is reported and the
    // rest are still copied; the exit code says some failed
    int failed = 0;
    for (const auto& o : outputs) {
        try {
            std::string root = o;
            while (root.size() > 1 && root.back() == '/') root.pop_back();
            std::vector<std::string> sfx;
            if (all) sfx = brick_all_suffixes(root);
            else if (!suffixes.empty()) {
                std::string w;
                for (char c : suffixes + " ") {
                    if (c == ',' || c == ' ' || c == '\t') {
                        if (!w.empty()) sfx.push_back(w);
                        w.clear();
                    } else {
                        w += c;
                    }
                }
            } else sfx = brick_default_suffixes();
            std::cout << write_bricks(root, sfx, force, keep_free_pct / 100.0, keep_free_gb * 1e9) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << o << ": " << e.what() << std::endl;
            failed++;
        }
    }
    if (failed && outputs.size() > 1)
        std::cerr << "lamina bricks: " << failed << " of " << outputs.size() << " outputs failed (above)" << std::endl;
    return failed ? 1 : 0;
}

}  // namespace lamina
