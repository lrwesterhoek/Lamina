// lamina redshifts: a simulation folder's snapshot -> redshift table (the group catalogues' headers, else the
// snapshots', log(a) interpolated between them for a snapshot folder without a readable header), so the figure scripts
// read no headers themselves. One HDF5 table: 'snaps' (int64) and 'redshift' (float64), in order;
// 'header_snaps' / 'header_redshift': each snapdir_NNN's own header redshift (its first *.hdf5 by name: config's
// verify_snapshot_redshifts), and attr 'box_mpc': the h-free box of the newest combined_*.hdf5, without any that of the
// newest grids with settings beside them (own_file_meta: a DMO run's); NaN without either.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <iostream>
#include <string>
#include <vector>

#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../halos/groupcat.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"

namespace lamina {

namespace {
void say(const std::string& s) { std::cerr << s << std::endl; }

namespace fs = std::filesystem;

// snapdir_NNN folders under root, by name (NNN all digits)
std::vector<std::pair<int64_t, fs::path>> snapdirs(const fs::path& root) {
    std::vector<std::pair<int64_t, fs::path>> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (nm.rfind("snapdir_", 0) != 0 || !e.is_directory(ec)) continue;
        const std::string num = nm.substr(8);
        if (num.empty() || !std::all_of(num.begin(), num.end(), ::isdigit)) continue;
        out.emplace_back(std::stoll(num), e.path());
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    return out;
}

std::vector<fs::path> hdf5_in(const fs::path& dir, const std::string& stem) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (e.path().extension() == ".hdf5" && nm.rfind(stem, 0) == 0) out.push_back(e.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

// the box said beside a folder's grids ('<prefix>.gui.json'); NaN without one
double box_beside_grids(const fs::path& dir) {
    const std::string end = ".gui.json";
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string path = e.path().generic_string();
        if (!ends_with(path, end)) continue;
        if (const auto own = own_file_meta(path.substr(0, path.size() - end.size()))) return own->box_mpc;
    }
    return std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

int run_redshifts(int argc, char** argv) {
    std::string root, out;
    po::options_description opts(
        "lamina redshifts <simulation folder> -o <table.h5>\n\n"
        "Every snapshot's redshift from the headers on disk (group catalogues first, then the snapshots; log(a) "
        "interpolated for a snapshot without one).\n\nOptions");
    opts.add_options()("help,h", "this help")("out,o", po::value(&out), "the table to write (HDF5)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&root));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("redshifts", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (root.empty() || out.empty())
        return say("lamina redshifts: give the simulation folder and -o <table.h5> ('lamina redshifts --help')"), 2;
    try {
        if (!std::filesystem::is_directory(root)) throw std::runtime_error("no simulation folder " + root);
        std::vector<int64_t> snaps;
        std::vector<double> z;
        for (const auto& [s, zz] : redshift_table(root)) snaps.push_back(s), z.push_back(zz);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<int64_t> hsnaps;
        std::vector<double> hz;
        double box = nan;
        const auto dirs = snapdirs(root);
        for (const auto& [s, dir] : dirs) {
            const auto files = hdf5_in(dir, "");
            if (files.empty()) continue;
            const auto v = h5_attr(files.front().generic_string(), "Header", "Redshift");
            hsnaps.push_back(s);
            hz.push_back(v && !v->empty() ? (*v)[0] : nan);
        }
        for (auto it = dirs.rbegin(); it != dirs.rend() && std::isnan(box); ++it) {
            const auto combined = hdf5_in(it->second, "combined_");
            if (combined.empty()) continue;
            const auto v = h5_attr(combined.back().generic_string(), "Header", "BoxSize");
            if (!v || v->empty()) throw std::runtime_error(combined.back().generic_string() + ": no Header/BoxSize");
            box = (*v)[0] / 1000.0;   // merged files are h-free ckpc
        }
        for (auto it = dirs.rbegin(); it != dirs.rend() && std::isnan(box); ++it) box = box_beside_grids(it->second);
        TableWriter t(out);
        t.i64("snaps", snaps);
        t.f64("redshift", z);
        t.i64("header_snaps", hsnaps);
        t.f64("header_redshift", hz);
        t.attr("box_mpc", box);
        t.attr("format", "lamina-redshifts-1");
        t.attr("root", root);
        t.close();
    } catch (const std::exception& e) {
        say(std::string("lamina redshifts: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
