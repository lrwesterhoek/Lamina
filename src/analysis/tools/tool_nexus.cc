// lamina nexus: every cell of a periodic box a node, a filament, a wall or part of a void, by the NEXUS+ method over several
// smoothing scales (nexus.h). It writes '<root>.a_nexusClass' (0 void, 1 wall, 2 filament, 3 node) and one HDF5 table: each
// environment's share of the volume, the mass and the multi-stream regions, the curves its thresholds come from, and the
// environment of each halo (the group catalogue's, or friends-of-friends groups of the snapshot where there is none).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#include "../../output_staging.h"
#include "../../posix_compat.h"
#include "../base/cli.h"
#include "../halos/fof.h"
#include "../grids/grid_file.h"
#include "../grids/grid_input.h"
#include "../halos/halo_env.h"
#include "../halos/halo_so.h"
#include "../halos/halocat.h"
#include "../base/h5util.h"
#include "../grids/nexus.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;
const double kNan = std::numeric_limits<double>::quiet_NaN();
const char* const kNames[4] = {"void", "wall", "filament", "node"};
constexpr int64_t kHaloParticles = 100;          // the least a halo is made of
constexpr double kBin = 0.5;                     // of the halo masses, in log10

void say(const std::string& s) { std::cerr << s << std::endl; }

std::vector<double> numbers(const std::string& text, const std::string& option) {
    std::vector<double> v;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, ',');) {
        size_t used = 0;
        double x = 0.;
        try {
            x = std::stod(part, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != part.size() || !std::isfinite(x)) throw std::runtime_error(option + " takes numbers with commas between them, not '" + text + "'");
        v.push_back(x);
    }
    return v;
}

// The mean density inside a halo that has just virialised, over the box's mean (Bryan & Norman 1998, for a flat universe)
double virial_density(double omega_m) {
    const double x = omega_m - 1.;
    return (18. * M_PI * M_PI + 82. * x - 39. * x * x) / omega_m;
}

// The cell (of k^3 of the grid's) a point is in
int64_t cell_of(const Frame& frame, int k, const std::array<double, 3>& x) {
    const int64_t n = frame.n / k;
    int64_t c = 0;
    for (size_t d = 0; d < 3; d++) c = c * n + ((int64_t(std::floor((x[d] - frame.lo_mpc[d]) / (frame.cell_mpc * k))) % n) + n) % n;
    return c;
}

struct Halos {
    std::string source, mass_name;
    std::vector<double> mass;                    // Msun
    std::vector<std::array<double, 3>> centre;   // Mpc
    std::vector<uint8_t> kind;                   // of the cell its centre is in
};

// How many particles a snapshot file holds. An error where its groups could not be this box's.
int64_t particles_for_groups(const std::string& file, const OutputInput& in, double h) {
    const h5::Id f = h5::open_file(file), header = h5::open_group(f, "Header");
    for (const char* type : {"PartType2", "PartType3", "PartType4", "PartType5"})
        if (h5::exists(f, type)) throw std::runtime_error(file + " holds particles of several kinds");
    const int64_t np = int64_t(h5::shape_of(h5::open_dataset(f, "PartType1/Coordinates")).rows());
    double all = 0.;
    if (h5::has_attr(header, "NumPart_Total")) all = h5::attr_doubles(header, "NumPart_Total").at(1);
    if (h5::has_attr(header, "NumPart_Total_HighWord")) all += 4294967296. * h5::attr_doubles(header, "NumPart_Total_HighWord").at(1);
    if (all > double(np)) throw std::runtime_error(file + " is one file of a snapshot in several: merge them first (lamina merge)");
    const double box = h5::attr_doubles(header, "BoxSize").at(0), mine = in.frame.box_mpc();
    bool same = false;                           // in Mpc or kpc, with or without h
    for (const double unit : {1., h, 1000., 1000. * h}) same = same || std::fabs(box / (mine * unit) - 1.) < 2e-3;
    if (!same) throw std::runtime_error(file + " is of another box");
    return np;
}

// The snapshot's own friends-of-friends groups: their mass (each particle its share of the box's matter), and as the centre
// the middle of the densest cell one of their particles is in. 'k': the cells of the grid in one of 'density', which is let go:
// the groups need the more memory
Halos groups_of(const std::string& file, const OutputInput& in, Grid<float>& density, int k, const theory::Cosmo& cosmo) {
    const SoSnapshot s = read_so_snapshot(file, cosmo);
    const int64_t np = s.first[2], n = density.n0;
    const Frame& frame = in.frame;
    const double cell = frame.cell_mpc * k, box = frame.box_mpc();
    auto cell_at = [&](int64_t i) {
        const float* x = &s.x[3 * size_t(i)];
        return cell_of(frame, k, {x[0] / s.box * box, x[1] / s.box * box, x[2] / s.box * box});
    };
    std::vector<float> near;                     // the density of each particle's cell
    large_zeros(near, np);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < np; i++) near[size_t(i)] = density.v[size_t(cell_at(i))];
    density.release();
    const FofGroups g = fof_groups(s.x, s.box, 0.2 * s.box / std::cbrt(double(np)), kHaloParticles);
    struct Top {
        float density = -1.f;
        int64_t cell = 0;
        void take(float d, int64_t c) {
            if (d > density || (d == density && c < cell)) density = d, cell = c;
        }
    };
    std::vector<Top> top(g.size.size());
#pragma omp parallel
    {
        std::vector<Top> mine(top.size());
#pragma omp for schedule(static)
        for (int64_t i = 0; i < np; i++) {
            const int32_t group = g.group[size_t(i)];
            if (group >= 0) mine[size_t(group)].take(near[size_t(i)], cell_at(i));
        }
#pragma omp critical
        for (size_t j = 0; j < top.size(); j++)
            if (mine[j].density >= 0.f) top[j].take(mine[j].density, mine[j].cell);
    }
    Halos out;
    out.source = "friends-of-friends groups of " + file, out.mass_name = "FoF mass";
    const double particle = theory::omega_m_of_z(0., cosmo) * kRhoCrit10 * 1e10 * cosmo.h * cosmo.h * box * box * box / double(np);
    for (size_t j = 0; j < top.size(); j++) {
        const int64_t c = top[j].cell;
        out.mass.push_back(double(g.size[j]) * particle);
        out.centre.push_back({frame.lo_mpc[0] + (double(c / (n * n)) + 0.5) * cell, frame.lo_mpc[1] + (double(c / n % n) + 0.5) * cell,
                              frame.lo_mpc[2] + (double(c % n) + 0.5) * cell});
    }
    return out;
}

Halos catalogue_halos(const OutputInput& in) {
    const SnapshotOf at = [&] {
        try {
            return snapshot_of(in);
        } catch (const std::exception& e) {
            throw std::runtime_error(in.root + ": " + e.what());
        }
    }();
    const HaloSet set = read_halos(at.sim_root, at.snap, HaloRequest{});
    Halos out;
    out.source = set.origin, out.mass_name = "M200c";
    for (size_t i = 0; i < set.size(); i++)
        if (set.n_particles[i] >= kHaloParticles && set.mass_msun[i] > 0.) out.mass.push_back(set.mass_msun[i]), out.centre.push_back(set.pos_mpc[i]);
    return out;
}

// The map as a grid of the output's own cells (n k a side), in the precision of its other grids
template <class Real>
void write_map(const std::string& path, const NexusMap& map, int k) {
    const std::string part = outputStageUnfinished(path);
    try {
        GridFile file(part, true);
        const int64_t n = map.n, g = n * k;
        ForEach planes;
#pragma omp parallel
        {
            std::vector<Real> plane(size_t(g * g));
            planes.run(n, [&](int64_t i) {
                for (int64_t j = 0; j < g; j++) {
                    Real* row = plane.data() + j * g;
                    const uint8_t* from = map.kind.data() + (i * n + j / k) * n;
                    for (int64_t z = 0; z < g; z++) row[z] = Real(from[z / k]);
                }
                for (int64_t s = 0; s < k; s++) file.write(plane.data(), plane.size() * sizeof(Real), size_t(i * k + s) * plane.size() * sizeof(Real));
            });
        }
        planes.check();
        file.finish();
        put_in_place(part, path);
    } catch (...) {
        std::error_code ec;
        fs::remove(part, ec);
        throw;
    }
}

std::string percent(double v) {
    char b[32];
    if (!std::isfinite(v)) return "-";
    if (v == 0.) return "0";
    std::snprintf(b, sizeof b, v < 0.001 ? "%.3f%%" : v < 0.1 ? "%.2f%%" : "%.1f%%", 100. * v);
    return b;
}
std::string padded(const std::string& s, size_t width) { return std::string(s.size() < width ? width - s.size() : 0, ' ') + s; }

}  // namespace

int run_nexus(int argc, char** argv) {
    std::string path, out, scales_text, given_text, halos_from = "auto", snapshot;
    double delta = 0., least_node = 5e13, least_filament = 10., least_wall = 10., box_mpc = 0.;
    int threads = 0;
    bool no_grid = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina nexus <output> [-o table.h5] [options]\n\n"
        "Every cell a node, a filament, a wall or part of a void, by NEXUS+ (Cautun, van de Weygaert & Jones 2013) over several "
        "smoothing scales at once, with thresholds found from the box. Writes '<output>.a_nexusClass' (0 void, 1 wall, 2 filament, "
        "3 node), which Explore shows, and a table: each environment's share of the volume, the mass and the multi-stream "
        "regions, and the environment of each halo.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("scales", po::value(&scales_text), "the smoothing lengths in Mpc/h, with commas (default: 0.5 to 4 in steps of sqrt(2), those of a cell or more)")
        ("delta", po::value(&delta), "a node's mean density over the box's (default: a virialised halo's, Bryan & Norman 1998; Cautun et al. have 370)")
        ("min-node", po::value(&least_node), "the least mass of a node, in Msun/h (default 5e13)")
        ("min-filament", po::value(&least_filament), "the least volume of a filament, in (Mpc/h)^3 (default 10); smaller ones are tried as walls")
        ("min-wall", po::value(&least_wall), "the least volume of a wall, likewise (default 10)")
        ("thresholds", po::value(&given_text), "the signatures of a node, a filament and a wall to use, with commas (0: found from the box)")
        ("halos", po::value(&halos_from), "auto (default: the group catalogue, else friends-of-friends groups of the snapshot), catalogue, fof or none")
        ("snapshot", po::value(&snapshot), "the snapshot, where the output's own is not found")
        ("no-grid", po::bool_switch(&no_grid), "the table alone")
        ("coarsen", po::value(&o.coarsen), "average blocks of this many cells a side first (default: 1, or the smallest of 2, 4, 8 that fits in memory)")
        ("memory-gb", po::value(&o.memory_gb), "the memory to use (default: 60% of the RAM)")
        ("estimator", po::value(&ov.estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("nexus", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    auto wrong = [](const std::string& why) { return say("lamina nexus: error: " + why), 2; };
    if (path.empty()) return wrong("give the output ('lamina nexus --help')");
    if (halos_from != "auto" && halos_from != "catalogue" && halos_from != "fof" && halos_from != "none") return wrong("--halos is auto, catalogue, fof or none");
    if (no_grid && out.empty()) return wrong("--no-grid needs a table (-o)");
    if (!snapshot.empty() && !fs::is_regular_file(snapshot)) return wrong("no file " + snapshot);
    if (delta < 0. || least_node < 0. || least_filament < 0. || least_wall < 0.) return wrong("--delta and the least sizes are not negative");
    if (threads > 0) omp_set_num_threads(threads);
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3) throw std::runtime_error(in.root + ": this needs a 3D grid set");
        if (!in.box_known) throw std::runtime_error(in.root + ": no box size known: give --box-mpc");
        if (!in.frame.periodic) throw std::runtime_error(in.root + ": this needs the whole periodic box, not a region of it");
        std::string cosmology_from;
        const std::vector<std::string> snapshots = snapshot.empty() ? snapshot_files(in) : std::vector<std::string>{snapshot};
        const theory::Cosmo cosmo = theory::snapshot_cosmology(snapshots.empty() ? in.root : snapshots.front(), &cosmology_from);
        if (!std::isfinite(in.redshift) && !(delta > 0.)) say("no redshift found with the output: a virialised halo's density today taken (--delta)");
        const double z = std::isfinite(in.redshift) ? in.redshift : 0., h = cosmo.h;

        // ---- the settings
        std::vector<double> scales = numbers(scales_text, "--scales"), given = numbers(given_text, "--thresholds");
        for (const double s : scales)
            if (!(s > 0. && s < 0.5 * in.frame.box_mpc() * h)) throw std::runtime_error("--scales are lengths above 0 and below half the box");
        if (!given.empty() && (given.size() != 3 || *std::min_element(given.begin(), given.end()) < 0.))
            throw std::runtime_error("--thresholds are three: a node's, a filament's and a wall's (0: found from the box)");
        const double full = in.frame.cell_mpc * h;         // a cell of the grid, in Mpc/h
        const double smallest = scales.empty() ? 0.5 : *std::min_element(scales.begin(), scales.end());
        // whole cells where they fit, the density held or read again; else averaged blocks
        auto fits = [&](double bytes) { return blocks_that_fit(in, o, bytes / std::pow(double(in.n), 3)) == 1; };
        auto blocks = [&](bool lean) {
            for (const int c : {1, 2, 4, 8})
                if (in.n % c == 0 && fits(nexus_bytes(in.n / c, lean, omp_get_max_threads()))) return c;
            return 0;
        };
        const int held = blocks(false), k = o.coarsen > 0 ? o.coarsen : blocks(true);
        if (k == 0) throw std::runtime_error("the map of " + std::to_string(in.n) + "^3 cells does not fit in memory (--memory-gb)");
        NexusSettings set;
        set.lean = held == 0 || held > k;
        if (in.n % k) throw std::runtime_error("--coarsen has to divide the grid's " + std::to_string(in.n) + " cells a side");
        const double cell = full * k;
        if (scales.empty())
            for (int e = 0; e <= 6; e++)
                if (const double s = 0.5 * std::pow(2., 0.5 * e); s >= 0.999 * cell) scales.push_back(s);
        if (scales.empty()) throw std::runtime_error("the cells are " + fmt_g(cell, 3) + " Mpc/h: wider than the largest smoothing length");
        if (smallest < 0.999 * cell && !scales_text.empty()) throw std::runtime_error("a smoothing length of " + fmt_g(smallest, 3) + " Mpc/h is below a cell (" + fmt_g(cell, 3) + " Mpc/h)");
        std::sort(scales.begin(), scales.end());
        const double volume = cell * cell * cell, cell_mass = theory::omega_m_of_z(0., cosmo) * kRhoCrit10 * 1e10 * volume;   // Msun/h at the mean density
        for (const double s : scales) set.scales.push_back(s / cell);
        set.over_density = delta > 0. ? delta : virial_density(theory::omega_m_of_z(z, cosmo));
        set.least_node = least_node / cell_mass, set.least_filament = least_filament / volume, set.least_wall = least_wall / volume;
        if (!given.empty()) set.given = {0., given[2], given[1], given[0]};
        say(in.density_path + ": " + std::to_string(in.n) + "^3 cells" + (k > 1 ? " in blocks of " + std::to_string(k) + "^3" : "") + ", " + std::to_string(scales.size()) +
            " smoothing lengths from " + fmt_g(scales.front(), 3) + " to " + fmt_g(scales.back(), 3) + " Mpc/h");
        if (set.least_node < set.over_density) say("the lightest nodes are smaller than a cell: they may be missed");

        // ---- where the halos come from, and whether the results can be written: known before the long part
        std::optional<Halos> halos;
        std::string groups_from, no_halos;
        if (halos_from == "auto" || halos_from == "catalogue") {
            try {
                halos = catalogue_halos(in);
            } catch (const std::exception& e) {
                if (halos_from == "catalogue") throw;
                no_halos = std::string(e.what()) + "; ";
            }
        }
        if (!halos && (halos_from == "auto" || halos_from == "fof")) {
            try {
                if (snapshots.empty()) throw std::runtime_error("no snapshot known for this output (--snapshot)");
                const int64_t np = particles_for_groups(snapshots.front(), in, h);
                const double cells_here = std::pow(double(in.n / k), 3);
                if (!fits(std::max(16. * double(np) + 5. * cells_here, 52. * double(np) + cells_here)))   // (groups_of: with the density, then without)
                    throw std::runtime_error("friends-of-friends groups of " + std::to_string(np) + " particles do not fit in memory (--memory-gb)");
                groups_from = snapshots.front();
            } catch (const std::exception& e) {
                if (halos_from == "fof") throw;
                say("no halos: " + no_halos + e.what());
            }
        }
        if (!no_grid && access(fs::path(in.root).parent_path().string().c_str(), W_OK) != 0) throw std::runtime_error("cannot write beside " + in.root + " (--no-grid)");
        std::optional<TableWriter> table;
        if (!out.empty()) table.emplace(out);

        // ---- the map
        Grid<float> density = read_density(in, k);
        const int64_t n = density.n0;
        const NexusMap map = nexus_map(density, [&] { return read_density(in, k); }, set, say);
        if (!no_grid) (in.bytes == 8 ? write_map<double> : write_map<float>)(in.root + ".a_nexusClass", map, k);
        if (map.cells_below > 0.) say(fmt_g(map.cells_below) + " cells below 1e-4 of the mean density were taken as 1e-4");

        // ---- what each environment holds
        auto by_kind = [&](auto&& value) {                 // the sum of 'value' over each environment's cells
            std::vector<std::array<double, 4>> layer(size_t(n), std::array<double, 4>{});
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; i++)
                for (size_t c = size_t(i * n * n); c < size_t((i + 1) * n * n); c++) layer[size_t(i)][map.kind[c]] += double(value(c));
            std::array<double, 4> sum{};
            for (const auto& l : layer)
                for (size_t e = 0; e < 4; e++) sum[e] += l[e];
            return sum;
        };
        auto over = [](const std::array<double, 4>& a, const std::array<double, 4>& b) {
            std::vector<double> v(4, kNan);
            for (size_t e = 0; e < 4; e++)
                if (b[e] > 0.) v[e] = a[e] / b[e];
            return v;
        };
        auto shares = [&](const std::array<double, 4>& a) {
            const double all = a[0] + a[1] + a[2] + a[3];
            return over(a, {all, all, all, all});
        };
        const auto cells = by_kind([](size_t) { return 1.; }), mass = by_kind([&](size_t c) { return density.v[c]; });
        const std::vector<double> in_volume = shares(cells), in_mass = shares(mass);
        std::vector<double> mean = over(mass, cells);
        for (double& m : mean) m *= double(n * n * n) / (mass[0] + mass[1] + mass[2] + mass[3]);
        std::vector<double> multi_volume, multi_mass, of_multi, stream_count;
        if (const Grid<float> streams = read_stream_count(in, k); !streams.v.empty()) {
            // folded: a mean count of 2 or more, a share that hardly moves with the cell size (docs/output-files.md)
            const auto multi = by_kind([&](size_t c) { return streams.v[c] >= 2.f; });
            multi_volume = over(multi, cells), of_multi = shares(multi);
            multi_mass = over(by_kind([&](size_t c) { return streams.v[c] >= 2.f ? density.v[c] : 0.f; }), mass);
            stream_count = over(by_kind([&](size_t c) { return streams.v[c]; }), cells);
        }
        const bool folds = !multi_volume.empty();

        // ---- the halos
        if (!groups_from.empty()) halos = groups_of(groups_from, in, density, k, cosmo);
        if (halos) say("halos: " + std::to_string(halos->mass.size()) + " in " + halos->source);
        if (halos && halos->mass.empty()) say("no halo of " + std::to_string(kHaloParticles) + " particles or more");
        std::vector<double> edges;
        std::vector<int64_t> counts;                       // (bins, 4)
        if (halos && !halos->mass.empty()) {
            double lo = std::numeric_limits<double>::max(), hi = 0.;
            for (size_t i = 0; i < halos->mass.size(); i++) {
                halos->kind.push_back(map.kind[size_t(cell_of(in.frame, k, halos->centre[i]))]);
                lo = std::min(lo, halos->mass[i] * h), hi = std::max(hi, halos->mass[i] * h);
            }
            const double from = std::floor(std::log10(lo) / kBin) * kBin;
            const size_t bins = size_t(std::floor((std::log10(hi) - from) / kBin)) + 1;
            for (size_t b = 0; b <= bins; b++) edges.push_back(std::pow(10., from + kBin * double(b)));
            counts.assign(4 * bins, 0);
            for (size_t i = 0; i < halos->mass.size(); i++)
                counts[4 * std::min(bins - 1, size_t(std::max(0., (std::log10(halos->mass[i] * h) - from) / kBin))) + halos->kind[i]]++;
        }

        // ---- said and written
        std::cout << "environment    volume      mass   density" << (folds ? "   multi-stream: volume    mass" : "") << "\n";
        for (const size_t e : {3, 2, 1, 0}) {
            std::cout << kNames[e] << std::string(11 - std::string(kNames[e]).size(), ' ') << padded(percent(in_volume[e]), 10) << padded(percent(in_mass[e]), 10)
                      << padded(std::isfinite(mean[e]) ? fmt_g(mean[e], 3) : "-", 10);
            if (folds) std::cout << padded(percent(multi_volume[e]), 23) << padded(percent(multi_mass[e]), 8);
            std::cout << "\n";
        }
        if (map.node_threshold > 0.) {
            std::cout << map.nodes << " nodes, signatures above " << fmt_g(map.node_threshold, 3);
            if (set.given[kNode] > 0.) std::cout << " (given)\n";
            else std::cout << " (" << percent(map.dense_share) << " of the " << map.heavy << " objects there denser than " << fmt_g(set.over_density, 3) << " times the mean)\n";
        } else {
            std::cout << "no nodes: no object of " << fmt_g(least_node, 3) << " Msun/h or more is " << fmt_g(set.over_density, 3) << " times as dense as the mean\n";
        }
        auto peak = [](const char* what, const NexusPeak& p, double by_hand) {
            if (!(p.threshold > 0.)) std::cout << "no " << what << "\n";
            else if (by_hand > 0.) std::cout << what << " above " << fmt_g(p.threshold, 3) << " (given)\n";
            else std::cout << what << " above " << fmt_g(p.threshold, 3) << " (" << fmt_g(p.low, 3) << " to " << fmt_g(p.high, 3) << " are within 1% of the peak)\n";
        };
        peak("filaments", map.filament, set.given[kFilament]);
        peak("walls", map.wall, set.given[kWall]);
        if (!edges.empty()) {
            std::cout << "halos (" << halos->mass_name << " in Msun/h)   number      node  filament      wall      void\n";
            for (size_t b = 0; b + 1 < edges.size(); b++) {
                int64_t total = 0;
                for (size_t e = 0; e < 4; e++) total += counts[4 * b + e];
                if (!total) continue;
                std::cout << padded(fmt_g(edges[b], 2) + " to " + fmt_g(edges[b + 1], 2), 25) << padded(std::to_string(total), 9);
                for (const size_t e : {3, 2, 1, 0}) std::cout << padded(percent(double(counts[4 * b + e]) / double(total)), 10);
                std::cout << "\n";
            }
        }
        std::cout << std::flush;
        if (!no_grid) say("-> " + in.root + ".a_nexusClass");
        if (!table) return 0;
        TableWriter& t = *table;
        t.attr_strings("environments", {kNames, kNames + 4});
        t.attr("source", in.density_path);
        t.attr("cells", in.n);
        t.attr("block", k);
        t.attr("box_mpc", in.frame.cell_mpc * double(in.n));
        if (std::isfinite(in.redshift)) t.attr("redshift", in.redshift);
        theory::write_cosmology(t, cosmo, cosmology_from);
        t.attr("delta", set.over_density);
        t.attr("min_node_msun_h", least_node);
        t.attr("min_filament_mpc_h3", least_filament);
        t.attr("min_wall_mpc_h3", least_wall);
        t.attr("nodes", map.nodes);
        t.f64("scales_mpc_h", scales);
        t.f64("threshold", {0., map.wall.threshold, map.filament.threshold, map.node_threshold});
        t.f64("threshold_low", {kNan, map.wall.low, map.filament.low, kNan});
        t.f64("threshold_high", {kNan, map.wall.high, map.filament.high, kNan});
        t.f64("volume_fraction", in_volume);
        t.f64("mass_fraction", in_mass);
        t.f64("density", mean);
        if (folds) {
            t.f64("multistream_volume", multi_volume);
            t.f64("multistream_mass", multi_mass);
            t.f64("multistream_share", of_multi);
            t.f64("streams", stream_count);
        }
        std::vector<uint8_t> slice(size_t(n * n));
        for (int64_t i = 0; i < n * n; i++) slice[size_t(i)] = map.kind[size_t(i * n + n / 2)];
        t.u8("class_slice", slice, {hsize_t(n), hsize_t(n)});
        if (!map.node_signature.empty()) {
            t.group("node");
            t.f64("node/signature", map.node_signature);
            t.f64("node/dense_share", map.node_share);
            t.i64("node/objects", map.node_objects);
        }
        for (const auto& [name, p] : {std::pair<std::string, const NexusPeak&>{"filament", map.filament}, {"wall", map.wall}}) {
            t.group(name);
            t.f64(name + "/signature", p.signature);
            t.f64(name + "/mass_change", p.change);
            t.f64(name + "/mass_above", p.mass);
            t.f64(name + "/volume_above", p.volume);
        }
        if (!edges.empty()) {
            std::vector<double> centre;
            for (const auto& c : halos->centre) centre.insert(centre.end(), c.begin(), c.end());
            t.group("halo");
            t.f64("halo/mass_msun", halos->mass);
            t.f64("halo/centre_mpc", centre, {halos->centre.size(), 3});
            t.u8("halo/environment", halos->kind);
            t.f64("halo/bin_edges_msun_h", edges);
            t.i64("halo/bin_counts", counts, {edges.size() - 1, 4});
            t.attr("halo_source", halos->source);
            t.attr("halo_mass", halos->mass_name);
        }
        t.close();
        say("-> " + out);
    } catch (const std::exception& e) {
        return say(std::string("lamina nexus: error: ") + e.what()), 1;
    }
    return 0;
}

}  // namespace lamina
