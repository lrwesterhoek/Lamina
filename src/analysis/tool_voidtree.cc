// lamina void-tree: which void lies inside which larger one, how dense the wall between them is, and which voids stand out.
// The box is cut into the basins of the smoothed density, one a void, and joined through the lowest passes between them
// (watershed.h). A void's wall is its lowest pass to a deeper void; how much denser than the void's centre it is, the ratio
// of the two densities, is the void's persistence (Sousbie 2011's ratio). A void whose wall is hardly denser than its centre
// is a dent in the void behind it: --min-ratio counts those as part of that one.
//
// Voids that keep joining end as one that holds the box. That happens at once, in a narrow range of densities, as the
// underdense regions connect into one network (they percolate: Klypin & Shandarin 1993), and past it a parent says nothing
// about a void's place. So a void counts as inside another only over a wall less dense than where the network forms: the
// pass at which two large groups of voids meet, the smaller of the two as large as it gets (or --max-wall).
//
// A finite number of particles makes basins of its own. A Gaussian kernel of length R over Poisson points of mean density n
// turns the density rho into rho +- sqrt(rho / (n (4 pi)^(3/2) R^3)); a wall is measured against that, at the mean density of
// the wall and the centre, and noise_share() gives how many basins of noise alone stand out as much
// (ZOBOV's and DisPerSE's own fits hold for the unsmoothed density of a tessellation). The particles of a simulation
// that began from a lattice or a glass are more even than Poisson points where they have not mixed: there the noise is less.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#include "basin_cells.h"
#include "cli.h"
#include "grid_input.h"
#include "h5util.h"
#include "npstats.h"
#include "region_map.h"
#include "spectral.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "util.h"
#include "voids.h"
#include "watershed.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string gfmt(double v, int digits = 4) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

// the output's snapshot, from the header of the file its run read, else of the merged one beside the grids: how many
// particles made the density (0: not known) and the cosmology
struct Snapshot {
    double particles = 0;
    theory::Cosmo cosmo;
    std::string cosmo_source;
};
Snapshot snapshot_of(const OutputInput& in) {
    Snapshot s;
    s.cosmo = theory::snapshot_cosmology(in.root, &s.cosmo_source);
    for (const std::string& p : snapshot_files(in)) {
        try {
            const h5::Id file = h5::open_file(p), hdr = h5::open_group(file, "Header");
            s.cosmo = theory::snapshot_cosmology(p, &s.cosmo_source);
            if (h5::exists(file, "Zoom")) break;       // (particles of several masses: no one noise for the box)
            double n = 0;                               // of type 1, the dark matter: the density is made of that
            if (h5::has_attr(hdr, "NumPart_Total")) n = h5::attr_doubles(hdr, "NumPart_Total").at(1);
            if (h5::has_attr(hdr, "NumPart_Total_HighWord")) n += 4294967296. * h5::attr_doubles(hdr, "NumPart_Total_HighWord").at(1);
            if (h5::has_attr(hdr, "NumPart_ThisFile")) n = std::max(n, h5::attr_doubles(hdr, "NumPart_ThisFile").at(1));
            if ((s.particles = n) > 0) break;
        } catch (const std::exception&) {      // (not a Gadget file)
        }
    }
    return s;
}

// how many cells of the grid go in one: as many as leave at least 8 blocks in a smoothing length
int blocks_in(const OutputInput& in, double sigma) {
    int k = 1;
    while (in.n % (2 * k) == 0 && sigma / (in.frame.cell_mpc * 2 * k) >= 8.) k *= 2;
    return k;
}

// The share of the basins of smoothed noise whose wall lies t times its rms or more above their centre, at every quarter of
// the rms. Up to 3.5: counted, 181,000 basins in 7 periodic boxes 128 smoothing lengths wide (in a narrower box deep basins
// find no deeper one, and the share is too low). Past it: the minima of a Gaussian field deeper than t + 1.2 (Bardeen et al.
// 1986), as the deepest basins meet a deeper one where the noise's own valleys join into one network, 1.2 times the
// rms below the mean; the counts from 3 to 3.75 agree with that within a fifth, and beyond it are too few to tell. Few
// particles in a kernel give a lower share.
constexpr std::array<double, 21> kNoise{1.,     0.5193,  0.3499,  0.2419,  0.1669,  0.1123, 0.07338, 0.04607, 0.02746, 0.01522, 7.95e-3,
                                        3.72e-3, 1.55e-3, 6.3e-4, 2.3e-4, 8.5e-5, 2.7e-5, 7.8e-6, 2.1e-6, 5.4e-7, 1.3e-7};
constexpr double kNoiseVolume = 81.1;      // the mean volume of such a basin in smoothing lengths cubed (Bardeen et al. 1986)
double noise_share(double t) {
    if (!(t > 0)) return 1.;
    const double at = 4. * t;
    const size_t i = size_t(std::min(at, double(kNoise.size() - 2)));      // (past the last one its slope: too high rather than too low)
    return std::exp(std::max(std::log(kNoise[i]) + (at - double(i)) * (std::log(kNoise[i + 1]) - std::log(kNoise[i])), -700.));
}

// the void a basin counts as part of once the voids with a wall of less than 'least' times their centre's density are left
// out: itself, or the one behind its wall, or the one behind that one's ... until one stays. (The parent would be the
// deepest void of the group behind the wall, often far away. The steps end: they stay in that group until its deepest void,
// whose own wall is denser and leads to yet another group.)
std::vector<int64_t> main_voids(const BasinTree& t, const std::vector<double>& ratio, double least) {
    std::vector<int64_t> m(t.size(), -1);
    std::vector<size_t> way;
    for (size_t v = 0; v < t.size(); v++) {
        size_t x = v;
        for (way.clear(); m[x] < 0 && t.parent[x] >= 0 && ratio[x] < least; x = size_t(t.across[x])) way.push_back(x);
        if (m[x] < 0) m[x] = int64_t(x);
        for (const size_t y : way) m[y] = m[x];
    }
    return m;
}

double sphere_radius(double volume) { return std::cbrt(3. * volume / (4. * std::numbers::pi)); }

}  // namespace

int run_void_tree(int argc, char** argv) {
    std::string path, out, csv, estimator;
    double smooth_mpc = 0, box_mpc = 0, least = 1., highest = 0, particles = -1;
    int threads = 0;
    int64_t most_cells = 0;
    bool copies = false, no_map = false;
    po::options_description opts(
        "lamina void-tree <output> -o <table.h5> [options]\n\n"
        "Which void lies inside which larger one, how dense the wall between them is, and which voids stand out. Every cell of "
        "the smoothed density flows down to a minimum, so the box is cut into basins, one a void. Raise the density level: "
        "where two basins meet, at the lowest pass between them, the one with the shallower minimum becomes part of the "
        "deeper one. The table has a row per basin: its parent, its wall (the density contrast at that pass, and where), the "
        "ratio of the wall's density to the centre's, its volume and mass alone and with the voids inside it, and how likely the "
        "particles' noise is to make a void that stands out as much. It also has the numbers and the slab of the figures "
        "(plot_void_tree.py).\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("csv", po::value(&csv), "also the voids as text, one a line")
        ("smooth-mpc", po::value(&smooth_mpc), "the smoothing length in comoving Mpc (default: 10 cells of a 512^3 grid of "
                                               "the box, the void catalogue's)")
        ("max-wall", po::value(&highest), "a void lies inside another only when the wall between them is less dense than this, in "
                                          "units of the mean density (default: where the voids join into one network)")
        ("min-ratio", po::value(&least), "voids whose wall is less than this many times as dense as their centre count as part of "
                                         "the one behind it (default 1: every void counts)")
        ("particles", po::value(&particles), "the particles of the whole box, for the noise (default: from the snapshot's header; 0: no noise)")
        ("estimator", po::value(&estimator), "a snapshot folder's grids: ps or dtfe (default: PS-DTFE when present)")
        ("box-mpc", po::value(&box_mpc), "the box side in Mpc, when the output does not say it")
        ("cells", po::value(&most_cells), "also the basins and the smoothed contrast, on a grid of at most this many cells a side")
        ("copies", po::bool_switch(&copies), "read the density off its coarse copy where that is enough (the numbers change by their rounding)")
        ("no-map", po::bool_switch(&no_map), "leave out the slab for the map (a table for Explore)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("void-tree", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty() || path.empty()) return say("lamina void-tree: give an output and -o <table.h5> ('lamina void-tree --help')"), 2;
    if (vm.count("smooth-mpc") && !(smooth_mpc > 0)) return say("lamina void-tree: --smooth-mpc must be positive"), 2;
    if (vm.count("max-wall") && !(highest > 0)) return say("lamina void-tree: --max-wall must be positive"), 2;
    if (vm.count("cells") && most_cells < 8) return say("lamina void-tree: --cells must be 8 or more"), 2;
    if (!(least >= 1)) return say("lamina void-tree: --min-ratio must be 1 or more"), 2;
    if (vm.count("particles") && !(particles >= 0)) return say("lamina void-tree: --particles must be 0 or more"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    h5::quiet();
    try {
        const double t0 = omp_get_wtime();
        InputOverrides ov;
        ov.estimator = estimator;
        if (box_mpc > 0) ov.box_mpc = box_mpc;
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic)
            throw std::runtime_error(in.root + ": the void tree needs a periodic 3D box of grids");
        if (!in.box_known) throw std::runtime_error(in.root + ": no box size (--box-mpc)");
        const double box = in.frame.box_mpc(), sigma = smooth_mpc > 0 ? smooth_mpc : 10. * box / 512.;
        const Snapshot snapshot = snapshot_of(in);
        if (particles < 0 && !((particles = snapshot.particles) > 0))
            say("lamina void-tree: no particle count for this output, so no noise (--particles)");

        // the density on blocks of cells that keep at least 8 of them (else the grid's own cells) in a smoothing length
        const int k = blocks_in(in, sigma);
        const Grid<float> rho = read_density(in, k, copies);
        Frame fr = in.frame;
        fr.n = rho.n0, fr.cell_mpc *= k;
        auto smoothed = [&](double length) {
            Grid<float> g = rho;
            density_contrast_inplace(g);
            smooth_catalogue_field(g, length / fr.cell_mpc, fr, "fourier");
            return g;
        };
        const Basins b = find_basins(smoothed(sigma));
        const BasinTree t = join_basins(b);
        const int64_t n = b.n, nb = int64_t(b.size());
        const double cell = box / double(n), cell_vol = cell * cell * cell;
        auto place = [&](int64_t c) {
            const auto& lo = in.frame.lo_mpc;
            return std::array<double, 3>{lo[0] + (double(c / (n * n)) + 0.5) * cell, lo[1] + (double((c / n) % n) + 0.5) * cell,
                                         lo[2] + (double(c % n) + 0.5) * cell};
        };

        // the matter in each basin, in units of the mean density times a cell; sums by plane, so no thread count shows
        std::vector<double> matter(size_t(nb), 0.);
        {
            std::vector<std::vector<std::pair<int32_t, double>>> planes(static_cast<size_t>(n));
#pragma omp parallel
            {
                std::vector<double> sum(size_t(nb), 0.);
                std::vector<int32_t> seen;
                std::vector<uint8_t> here(size_t(nb), 0);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; i++) {
                    seen.clear();
                    for (int64_t c = i * n * n; c < (i + 1) * n * n; c++) {
                        const size_t l = size_t(b.label[size_t(c)]);
                        if (!here[l]) here[l] = 1, seen.push_back(int32_t(l));
                        sum[l] += double(rho.v[size_t(c)]);
                    }
                    for (int32_t l : seen) planes[size_t(i)].emplace_back(l, sum[size_t(l)]), sum[size_t(l)] = 0., here[size_t(l)] = 0;
                }
            }
            for (const auto& p : planes)
                for (const auto& [l, m] : p) matter[size_t(l)] += m;
        }
        double all_matter = 0;
        for (double m : matter) all_matter += m;
        const theory::Cosmo& cosmo = snapshot.cosmo;
        const double mean = cosmo.omega_m * 2.77536627e11 * cosmo.h * cosmo.h;   // of all matter, Msun / Mpc^3
        for (double& m : matter) m *= mean * box * box * box / all_matter;

        // the density at which the voids become one network: the pass where the largest groups meet, by the smaller of the two
        // (either can be the deeper: a network may become part of one small deep void that joins it late)
        double network = kInf;
        {
            std::vector<int64_t> cells = b.cells;
            int64_t most = 0;
            for (int32_t v : t.order)
                if (const int32_t p = t.parent[size_t(v)]; p >= 0) {
                    if (const int64_t less = std::min(cells[size_t(v)], cells[size_t(p)]); less > most)
                        most = less, network = 1. + double(b.field.v[size_t(t.pass[size_t(v)])]);
                    cells[size_t(p)] += cells[size_t(v)];
                }
        }
        if (highest <= 0) highest = network;

        // a row per basin. Those whose wall is no denser than 'highest' lie inside their parent: their cells and matter count
        // as part of it too
        std::vector<double> at, wall_at, delta, wall, ratio, volume, mass = matter, radius, volume_all, mass_all = matter, radius_all;
        std::vector<int64_t> parent, across, beside, level(size_t(nb), 0), inside(size_t(nb), 0), neighbours;
        for (size_t v = 0; v < size_t(nb); v++) {
            const bool top = t.parent[v] < 0;
            for (double x : place(b.cell[v])) at.push_back(x);
            for (double x : top ? std::array<double, 3>{kNaN, kNaN, kNaN} : place(t.pass[v])) wall_at.push_back(x);
            delta.push_back(double(b.delta[v]));
            wall.push_back(top ? kNaN : double(b.field.v[size_t(t.pass[v])]));
            ratio.push_back(top ? kInf : std::max(1., (1. + wall.back()) / std::max(1. + delta.back(), 1e-6)));
            volume.push_back(double(b.cells[v]) * cell_vol);
            parent.push_back(!top && 1. + wall.back() < highest ? int64_t(t.parent[v]) : -1);
            across.push_back(t.across[v]), beside.push_back(t.beside[v]), neighbours.push_back(t.neighbours[v]);
        }
        volume_all = volume;
        for (int32_t v : t.order)
            if (const int64_t p = parent[size_t(v)]; p >= 0) {
                mass_all[size_t(p)] += mass_all[size_t(v)], volume_all[size_t(p)] += volume_all[size_t(v)];
                inside[size_t(p)] += inside[size_t(v)] + 1;
            }
        for (size_t i = t.order.size(); i-- > 0;)
            if (const size_t v = size_t(t.order[i]); parent[v] >= 0) level[v] = level[size_t(parent[v])] + 1;
        for (size_t v = 0; v < size_t(nb); v++) radius.push_back(sphere_radius(volume[v])), radius_all.push_back(sphere_radius(volume_all[v]));

        // a wall against its centre in units of the particles' noise, how many basins of noise alone have as high a one, and
        // the centre against the parent's: under 1 or so, noise may have picked which of the two is the parent. The deepest
        // void of the box has no wall: the density where the voids join into one network stands in for it
        const double sigma3 = sigma * sigma * sigma, volume_box = box * box * box;
        const double kernel = std::pow(4. * std::numbers::pi, 1.5) * sigma3 * particles / volume_box;
        const double noise_basins = particles > 0 ? volume_box / (kNoiseVolume * sigma3) : 0.;
        std::vector<double> above(size_t(nb), kNaN), chance(size_t(nb), kNaN), above_parent(size_t(nb), kNaN);
        for (size_t v = 0; v < size_t(nb) && particles > 0; v++) {
            const bool top = t.parent[v] < 0;
            // (no less than of one particle in the kernel)
            auto noise = [&](double x) { return std::sqrt(std::max(1. + 0.5 * (delta[v] + x), 1. / kernel) / kernel); };
            const double w = top ? network - 1. : wall[v];
            above[v] = std::isfinite(w) ? (w - delta[v]) / noise(w) : kInf;
            chance[v] = noise_share(above[v]);
            if (!top) above_parent[v] = (delta[v] - delta[size_t(t.parent[v])]) / noise(delta[size_t(t.parent[v])]);
        }

        const std::vector<int64_t> main = main_voids(t, ratio, least);
        std::vector<double> main_volume(size_t(nb), 0.), main_mass(size_t(nb), 0.), main_radius;
        for (size_t v = 0; v < size_t(nb); v++) main_volume[size_t(main[v])] += volume[v], main_mass[size_t(main[v])] += mass[v];
        for (double x : main_volume) main_radius.push_back(sphere_radius(x));

        // the figures' numbers, of the voids whose centre is underdense: how many stay, and their median size, when those with
        // a lower wall are left out; how many stand out from the noise by so many times, and how many noise alone would make;
        // and the share of the box in the largest group of voids joined over walls up to a density
        std::vector<double> cut, cut_radius, joined_density, joined_share;
        std::vector<int64_t> cut_voids, noise_voids;
        std::vector<double> noise_level, noise_alone;
        for (int i = 0; i <= 40; i++) {
            const double c = std::pow(10., i / 40.);
            const std::vector<int64_t> to = main_voids(t, ratio, c);
            std::vector<double> vol(size_t(nb), 0.), rad;
            for (size_t v = 0; v < size_t(nb); v++) vol[size_t(to[v])] += volume[v];
            for (size_t v = 0; v < size_t(nb); v++)
                if (to[v] == int64_t(v) && delta[v] < 0) rad.push_back(sphere_radius(vol[v]));
            cut.push_back(c), cut_voids.push_back(int64_t(rad.size()));
            cut_radius.push_back(rad.empty() ? kNaN : np_median(rad));
        }
        for (int i = 0; i <= 20 && particles > 0; i++) {
            noise_level.push_back(0.25 * i), noise_alone.push_back(noise_basins * noise_share(0.25 * i));
            noise_voids.push_back(0);
            for (size_t v = 0; v < size_t(nb); v++) noise_voids.back() += delta[v] < 0 && above[v] >= noise_level.back();
        }
        {
            std::vector<double> vol = volume;
            double largest = *std::max_element(vol.begin(), vol.end());
            size_t next = 0;
            for (int i = 0; i <= 100; i++) {
                const double d = 0.02 * i;
                for (; next < t.order.size() && t.parent[size_t(t.order[next])] >= 0 && 1. + wall[size_t(t.order[next])] < d; next++) {
                    double& to = vol[size_t(t.parent[size_t(t.order[next])])];
                    to += vol[size_t(t.order[next])], largest = std::max(largest, to);
                }
                joined_density.push_back(d), joined_share.push_back(largest / volume_box);
            }
        }

        TableWriter tw(out);
        tw.attr("format", "lamina-void-tree-1");
        tw.attr("sim", in.sim);
        tw.attr("snap", in.snap);
        tw.attr("redshift", in.redshift);
        tw.attr("box_mpc", box);
        tw.attr("sigma_mpc", sigma);
        tw.attr("grid", n);
        tw.attr("network_density", network);
        tw.attr("max_wall", highest);
        tw.attr("min_ratio", least);
        tw.attr("particles", particles);
        tw.attr("particles_in_kernel", kernel);
        tw.attr("noise_basins", noise_basins);  // that many basins noise alone would make in the box
        tw.attr("mean_density_msun_mpc3", mean);
        theory::write_cosmology(tw, cosmo, snapshot.cosmo_source);
        const std::vector<hsize_t> xyz{hsize_t(nb), 3};
        tw.f64("pos_mpc", at, xyz);
        tw.f64("delta", delta);                 // the smoothed contrast at the centre
        tw.i64("parent", parent);               // the row of the deeper void it lies inside (-1: none, over a wall below max_wall)
        tw.f64("wall", wall);                   // the smoothed contrast at its lowest pass to a deeper void (NaN: it is the deepest)
        tw.f64("wall_pos_mpc", wall_at, xyz);
        tw.i64("across", across);               // the basin on the wall's other side
        tw.i64("beside", beside);               // the basin on its own side: itself, or one inside it
        tw.f64("ratio", ratio);                 // the wall's density over the centre's (the deepest: infinite)
        tw.i64("level", level);                 // 0: inside no other
        tw.i64("inside", inside);               // the voids inside it
        tw.i64("neighbours", neighbours);       // the basins that touch its own
        tw.f64("volume_mpc3", volume);
        tw.f64("radius_mpc", radius);           // of the sphere of the same volume
        tw.f64("mass_msun", mass);
        tw.f64("volume_all_mpc3", volume_all);  // with the voids inside it
        tw.f64("radius_all_mpc", radius_all);
        tw.f64("mass_all_msun", mass_all);
        tw.f64("above_noise", above);           // the wall's contrast less the centre's, in units of the particles' noise there
        tw.f64("noise_chance", chance);         // the share of the basins of noise alone that stand out as much
        tw.f64("above_parent", above_parent);   // its centre's contrast less the parent's, in the same units
        tw.i64("main", main);                   // the void it counts as part of under --min-ratio (itself: it counts)
        tw.f64("main_radius_mpc", main_radius);
        tw.f64("main_volume_mpc3", main_volume);
        tw.f64("main_mass_msun", main_mass);
        tw.f64("cut_ratio", cut);
        tw.i64("cut_voids", cut_voids);
        tw.f64("cut_radius_median_mpc", cut_radius);
        tw.f64("noise_level", noise_level);
        tw.i64("noise_voids", noise_voids);
        tw.f64("noise_alone", noise_alone);
        tw.f64("joined_density", joined_density);
        tw.f64("joined_largest_share", joined_share);

        // the slab across the first axis through the centre of the void with the most voids inside, two smoothing lengths deep,
        // and the basins in its middle plane
        if (!no_map) {
            const size_t v = size_t(std::max_element(inside.begin(), inside.end()) - inside.begin());
            const int64_t mid = b.cell[v] / (n * n);
            const double depth = std::min(2. * sigma, box), x0 = (double(mid) + 0.5) * cell;   // (from the box's edge)
            const int64_t m = in.n, i0 = int64_t(std::floor((x0 - 0.5 * depth) / box * double(m)));
            const int64_t planes = std::max<int64_t>(1, std::llround(depth / box * double(m)));
            tw.attr("map_void", int64_t(v));
            tw.attr("map_position_mpc", at[3 * v]);
            tw.attr("map_depth_mpc", depth);
            tw.f32("map", read_density_slab(in, i0, i0 + planes), {hsize_t(m), hsize_t(m)});
            std::vector<int64_t> plane(size_t(n * n));
            for (int64_t c = 0; c < n * n; c++) plane[size_t(c)] = b.label[size_t(mid * n * n + c)];
            tw.i64("map_basin", clean_region_map(std::move(plane), n, disc_cells(sigma, box, n)), {hsize_t(n), hsize_t(n)});
        }
        if (most_cells) write_cells(tw, b, most_cells);
        tw.close();
        if (!csv.empty()) {
            std::ostringstream f;
            f << "void,x_mpc,y_mpc,z_mpc,delta,parent,wall_delta,ratio,level,inside,radius_mpc,volume_mpc3,mass_msun,radius_all_mpc,above_noise,noise_chance,main\n";
            for (size_t v = 0; v < size_t(nb); v++) {
                f << v;
                for (double x : {at[3 * v], at[3 * v + 1], at[3 * v + 2], delta[v]}) f << ',' << gfmt(x, 6);
                f << ',' << parent[v] << ',' << gfmt(wall[v], 6) << ',' << gfmt(ratio[v], 6) << ',' << level[v] << ',' << inside[v];
                for (double x : {radius[v], volume[v], mass[v], radius_all[v], above[v], chance[v]}) f << ',' << gfmt(x, 6);
                f << ',' << main[v] << '\n';
            }
            if (const fs::path dir = fs::path(csv).parent_path(); !dir.empty()) fs::create_directories(dir);
            write_text_atomic(csv, f.str());
        }
        int64_t voids = 0, within = 0, counted = 0, clear = 0;
        for (size_t v = 0; v < size_t(nb); v++)
            if (delta[v] < 0) voids++, within += parent[v] >= 0, counted += main[v] == int64_t(v), clear += chance[v] * noise_basins < 1.;
        say("lamina void-tree: the voids join into one network over walls of " + gfmt(network, 3) + " times the mean density");
        say("lamina void-tree: " + std::to_string(voids) + " voids at " + gfmt(sigma) + " Mpc smoothing on " + std::to_string(n) + "^3 cells, " +
            std::to_string(within) + " inside another" + (least > 1 ? ", " + std::to_string(counted) + " with a wall " + gfmt(least) + " times their centre's density or more" : "") +
            (particles > 0 ? ", " + std::to_string(clear) + " stand out from the particles' noise" : ""));
        say("lamina void-tree: -> " + out + " (" + gfmt(omp_get_wtime() - t0, 3) + " s)");
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina void-tree: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
