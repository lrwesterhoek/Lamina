// lamina multistream: how much of the box holds three streams of dark matter or more. The streams are counted at points, so the
// answer does not depend on a cell size: more points only make it less noisy. (A cell's average count does depend on it: three
// streams that fill a tenth of a cell raise its count to 1.2.) It does depend on how finely the particles follow the matter's
// sheet. '--spacing' takes the same detail in every box: the sheet through particles that started that far apart. See
// sheet_count.h for the count.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <omp.h>

#include "../base/cli.h"
#include "../explore/explore_data.h"
#include "../explore/explore_zoom.h"
#include "../grids/grid_input.h"
#include "../base/h5util.h"
#include "../grids/sheet_count.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_shares.h"
#include "../voids/void_source.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
const std::vector<int64_t> kLeast = {3, 5, 7, 9, 11, 13, 15};     // streams: always an odd number, off the folds themselves
constexpr int64_t kBlocks = 8;

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string percent(double share) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3f%%", 100. * share);
    return b;
}

// What the points say of the box
struct Shares {
    std::vector<double> least;                      // of the points with kLeast streams or more
    std::vector<double> blocks;                     // with three or more, in each of 8 x 8 x 8 parts of the box
    double mean = 0., even = 0.;                    // streams a point; the points with an even number, which only rounding can give
    double points_error = 0., box_error = 0.;       // of the share with three or more
};

Shares shares_of(const std::vector<uint32_t>& n, int64_t g) {
    Shares s;
    const size_t K = kLeast.size(), top = size_t(kLeast.back()) + 1, B = size_t(kBlocks);
    std::vector<int64_t> many(top + 1, 0), part(B * B * B, 0), sub(8, 0);
    int64_t sum = 0, even = 0;
#pragma omp parallel
    {
        std::vector<int64_t> m(many.size(), 0), p(part.size(), 0), h(8, 0);
#pragma omp for collapse(2) schedule(static) reduction(+ : sum, even)
        for (int64_t i = 0; i < g; i++)
            for (int64_t j = 0; j < g; j++) {
                const uint32_t* row = &n[size_t((i * g + j) * g)];
                const size_t at = size_t((i * kBlocks / g * kBlocks + j * kBlocks / g) * kBlocks), half = size_t((i & 1) * 4 + (j & 1) * 2);
                for (int64_t k = 0; k < g; k++) {
                    const uint32_t v = row[k];
                    sum += v, even += (v & 1) == 0;
                    m[std::min<size_t>(v, top)]++;
                    if (v >= 3) p[at + size_t(k * kBlocks / g)]++, h[half + size_t(k & 1)]++;
                }
            }
#pragma omp critical
        {
            for (size_t i = 0; i < m.size(); i++) many[i] += m[i];
            for (size_t i = 0; i < p.size(); i++) part[i] += p[i];
            for (size_t i = 0; i < 8; i++) sub[i] += h[i];
        }
    }
    const double all = double(g) * double(g) * double(g);
    for (size_t k = 0; k < K; k++) {
        int64_t c = 0;
        for (size_t i = size_t(kLeast[k]); i < many.size(); i++) c += many[i];
        s.least.push_back(double(c) / all);
    }
    s.mean = double(sum) / all, s.even = double(even) / all;
    // a mean's error from the scatter of its 'of' parts
    auto error = [&](const std::vector<int64_t>& c) {
        const double of = double(c.size());
        double v = 0.;
        for (int64_t x : c) v += std::pow(double(x) * of / all - s.least[0], 2);
        return std::sqrt(v / (of - 1.) / of);
    };
    s.points_error = error(sub), s.box_error = error(part);
    for (int64_t c : part) s.blocks.push_back(double(c) * double(part.size()) / all);
    return s;
}

}  // namespace

int run_multistream(int argc, char** argv) {
    std::string path, out, estimator, snapshot, ics;
    double box_mpc = 0, spacing = 0;
    int64_t g = 512;
    int threads = 0, n_boot = 200;
    uint64_t seed = 0;
    bool voids = false, keep_overlaps = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina multistream <output> [--spacing MPC] [-o table.h5] [--voids] [options]\n\n"
        "The share of the volume where matter has folded into three streams or more, counted at points: it does not depend on a "
        "cell size. It grows with the number of particles, which show smaller folds. To compare boxes, give all of them one "
        "--spacing: at least twice the distance between the particles in each, three times where the start is a glass (TNG).\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("spacing", po::value(&spacing), "use particles that started this many Mpc apart (default: all particles of a lattice, a glass at 3 times their distance)")
        ("grid,g", po::value(&g), "points along each axis, a multiple of 8 (default 512)")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("voids", po::bool_switch(&voids), "the share in and around the output's voids")
        ("snapshot", po::value(&snapshot), "the snapshot, where the output's own is not found")
        ("ics", po::value(&ics), "its initial positions, likewise")
        ("keep-overlaps", po::bool_switch(&keep_overlaps), "with --voids: every resolved void, not only the distinct ones")
        ("n-boot", po::value(&n_boot), "bootstrap draws for the voids' bands (default 200)")
        ("seed", po::value(&seed), "their random seed (default 0)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_catalogue_options(opts, o, ov, estimator, box_mpc);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("multistream", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty()) return say("lamina multistream: error: give the output ('lamina multistream --help')"), 2;
    if (voids && out.empty()) return say("lamina multistream: error: --voids needs a table (-o)"), 2;
    if (g < 8 || g % 8 || g > 4096) return say("lamina multistream: error: --grid takes a multiple of 8, up to 4096"), 2;
    if (vm.count("spacing") && !(spacing > 0)) return say("lamina multistream: error: --spacing takes a length in Mpc"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator.empty() ? "ps" : estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3) throw std::runtime_error(in.root + ": this needs a 3D grid set");
        if (!in.frame.periodic) throw std::runtime_error(in.root + ": this needs the whole periodic box, not a region of it");
        if (!in.box_known) throw std::runtime_error(in.root + ": the size of its box is not known: give --box-mpc");
        const double box = in.frame.box_mpc();
        const auto set = explore::opened_output(in.root);
        const auto from = set ? explore::server_settings(*set, snapshot, ics, explore::ic_search_roots("")) : std::nullopt;
        if (!from) throw std::runtime_error("no snapshot known for this output: give --snapshot (and --ics)");
        std::string start = !ics.empty() ? ics : from->lagrangian_input, start_name = "Coordinates";
        if (start.empty()) {
            if (explore::has_initial_coordinates(from->snapshot) != std::optional<bool>(true))
                throw std::runtime_error("no initial positions found for " + from->snapshot + ": give --ics");
            start = from->snapshot, start_name = "InitialCoordinates";
        }
        say("reading " + from->snapshot + " and its start, " + start);
        // (the lengths go by the output's box; one a thousand times larger is the same in kpc)
        const std::optional<double> held = from->mpc_unit ? h5::file_value(from->snapshot, "BoxSize") : std::nullopt;
        const double other = held ? *held / *from->mpc_unit : box;
        if (std::min(std::abs(other / box - 1.), std::abs(other / box / 1000. - 1.)) > 0.01)
            say("lamina multistream: warning: the box of " + from->snapshot + " is " + fmt_g(other, 4) + " Mpc, the output's " + fmt_g(box, 4) +
                ": spacings here go by the output's");
        const SheetSites sites = sheet_sites(start, start_name, spacing > 0 ? std::max<int64_t>(1, std::llround(box / spacing)) : 0);
        const double own = box / std::cbrt(double(sites.particles)), used = box / double(sites.m);
        // (a glass's particles lie off their sites: where two have changed places the sheet is folded from the start)
        const double folded = shares_of(sheet_streams(sheet_positions(sites, start, start_name), sites.m, g), g).least[0];
        const std::vector<uint32_t> n = sheet_streams(sheet_positions(sites, from->snapshot, "Coordinates"), sites.m, g);
        const Shares s = shares_of(n, g);
        std::cout << fmt_g(used, 4) << " Mpc between the particles (" << sites.m << "^3 of " << sites.particles << ", which lie " << fmt_g(own, 4) << " apart), from a "
                  << (sites.lattice ? "lattice" : "glass") << "; " << g << "^3 points\n";
        for (size_t k = 0; k < 3; k++) std::cout << kLeast[k] << " streams or more: " << percent(s.least[k]) << " of the volume" << (k == 0 ? " (+-" + percent(s.points_error) + " from the points, +-" + percent(s.box_error) + " from the size of the box)" : "") << "\n";
        std::cout << std::flush;
        if (folded > 0.) std::cout << "folded at the start already: " << percent(folded) << std::endl;
        if (!sites.lattice && used < 0.98 * kGlass * own && sites.m > glass_sites(sites.particles))       // (the sites are a whole number a side)
            say("lamina multistream: warning: a glass's particles this close fold too early: take a --spacing of " + fmt_g(kGlass * own, 3) + " Mpc or more");
        if (s.even > 1e-6) say("lamina multistream: warning: " + percent(s.even) + " of the points have an even number of streams");
        if (out.empty()) return 0;
        TableWriter t(out);
        t.attr("snapshot", from->snapshot);
        t.attr("start", start);
        t.attr("particles", sites.particles);
        t.attr("from_lattice", sites.lattice);
        t.attr("spacing_mpc", used);
        t.attr("own_spacing_mpc", own);
        t.attr("sites", sites.m);
        t.attr("points", g);
        t.attr("box_mpc", box);
        {                                                        // (the snapshot's own: --snapshot may name another one than the grids')
            const h5::Id file = h5::open_file(from->snapshot), header = h5::open_group(file, "Header");
            const double z = h5::has_attr(header, "Redshift") ? h5::attr_doubles(header, "Redshift").at(0) : in.redshift;
            if (std::isfinite(z)) t.attr("redshift", z);
        }
        t.attr("mean_streams", s.mean);
        t.attr("points_error", s.points_error);
        t.attr("box_error", s.box_error);
        t.attr("folded_at_start", folded);
        t.i64("streams", kLeast);
        t.f64("volume_fraction", s.least);
        t.f64("block_fraction", s.blocks, {hsize_t(kBlocks), hsize_t(kBlocks), hsize_t(kBlocks)});
        std::vector<uint8_t> slice(size_t(g * g));               // (255 stands for more)
        for (int64_t i = 0; i < g; i++)
            for (int64_t j = 0; j < g; j++) slice[size_t(i * g + j)] = uint8_t(std::min<uint32_t>(255, n[size_t((i * g + j) * g + g / 2)]));
        t.u8("streams_slice", slice, {hsize_t(g), hsize_t(g)});
        if (voids) {
            const VoidShares v = void_shares(t, in, o, "lamina multistream", say, g, 1, [&](size_t, Grid<float>& has) {
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(n.size()); i++) has.v[size_t(i)] = n[size_t(i)] >= 3 ? 1.f : 0.f;
            }, keep_overlaps, n_boot, seed);
            double sum = 0.;
            for (size_t i = 0; i < v.voids; i++) sum += v.inside[(i + 1) * v.x.size() - 1];
            std::cout << v.voids << " voids: inside R_v " << (v.voids ? percent(sum / double(v.voids)) : "-") << " (their mean)" << std::endl;
        }
        t.close();
        say("-> " + out);
    } catch (const CatalogueRefused& e) {
        return say(e.what()), 1;
    } catch (const std::exception& e) {
        return say(std::string("lamina multistream: error: ") + e.what()), 1;
    }
    return 0;
}

}  // namespace lamina
