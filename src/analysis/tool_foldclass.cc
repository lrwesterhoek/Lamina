// lamina fold-class: void, wall, filament or halo from how the matter there has folded: along how many axes a particle has
// crossed another one since the start. 0 of them: matter that has not folded, a void; 1: a wall; 2: a filament; 3: a halo.
// That is ORIGAMI (Falck, Neyrinck & Szalay 2012, ApJ 754, 126): along a line of the starting lattice the particles keep their
// order until the sheet folds there. Each particle is tested along four sets of three perpendicular axes (the box's, and each
// of these with the two diagonals of its plane) against every particle up to a quarter of the box away on the line, and takes
// the set with the most crossings. Density, a smoothing length or a threshold do not come into it.
//
// The start of a TNG box is a glass, not a lattice: then every site of a lattice moves as the particle that started nearest to
// it did, and a particle has the class of the site it started at.
//
// It writes '<root>.a_foldClass' (each cell that of the particle nearest to a point in it, 0 to 3) and one HDF5 table: the
// classes' shares of the mass and the volume, and with the void catalogue what the voids are made of.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <omp.h>

#include "../output_staging.h"
#include "cli.h"
#include "explore_data.h"
#include "explore_zoom.h"
#include "grid_input.h"
#include "h5util.h"
#include "nearest_grid.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;
const double kNan = std::numeric_limits<double>::quiet_NaN();
const char* const kNames[4] = {"void", "wall", "filament", "halo"};

void say(const std::string& s) { std::cerr << s << std::endl; }

// ---------------------------------------------------------------------------------------------------- the particles

// a snapshot's or its start's particles, in the order of their IDs: positions as fractions of the box
struct Particles {
    std::vector<float> x;                    // (n, 3), in [0, 1)
    uint64_t first = 0;                      // the lowest ID
    int64_t n() const { return int64_t(x.size() / 3); }
};

Particles read_particles(const std::string& file, const std::string& positions) {
    h5::Id f = h5::open_file(file), header = h5::open_group(f, "Header");
    double box = kNan;
    if (h5::has_attr(header, "BoxSize")) box = h5::attr_doubles(header, "BoxSize").at(0);
    if (!(box > 0)) throw std::runtime_error(file + ": no Header/BoxSize");
    for (const std::string& name : {"PartType1/" + positions, std::string("PartType1/ParticleIDs")})
        if (!h5::exists(f, name)) throw std::runtime_error(file + ": no " + name);
    h5::Id dx = h5::open_dataset(f, "PartType1/" + positions), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const hsize_t n = h5::shape_of(dx).rows();
    if (n < 64 || h5::shape_of(di).rows() != n) throw std::runtime_error(file + ": too few particles, or not an ID for each");
    if (n > 0xFFFFFFF0ull) throw std::runtime_error(file + ": more than 4 billion particles");
    const hsize_t part = std::min<hsize_t>(n, hsize_t(1) << 22);
    std::vector<uint64_t> id(size_t(part), 0);
    std::vector<double> buf(size_t(3 * part));
    uint64_t lo = UINT64_MAX, hi = 0;
    for (hsize_t at = 0; at < n; at += part) {
        const hsize_t m = std::min(part, n - at);
        h5::read_rows(di, at, m, H5T_NATIVE_UINT64, id.data());
#pragma omp parallel for schedule(static) reduction(min : lo) reduction(max : hi)
        for (int64_t i = 0; i < int64_t(m); i++) lo = std::min(lo, id[size_t(i)]), hi = std::max(hi, id[size_t(i)]);
    }
    if (hi - lo != n - 1) throw std::runtime_error(file + ": its " + std::to_string(n) + " particle IDs are not consecutive (" + std::to_string(lo) + " to " + std::to_string(hi) + ")");
    Particles p;
    p.first = lo;
    p.x.assign(size_t(3 * n), std::numeric_limits<float>::quiet_NaN());
    for (hsize_t at = 0; at < n; at += part) {
        const hsize_t m = std::min(part, n - at);
        h5::read_rows(di, at, m, H5T_NATIVE_UINT64, id.data());
        h5::read_rows(dx, at, m, H5T_NATIVE_DOUBLE, buf.data());
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(m); i++)
            for (int d = 0; d < 3; d++) {
                const double v = buf[size_t(3 * i + d)] / box;
                const float w = float(v - std::floor(v));
                p.x[size_t(3 * (id[size_t(i)] - lo)) + size_t(d)] = w < 1.f ? w : 0.f;
            }
    }
    bool gap = false;
#pragma omp parallel for schedule(static) reduction(|| : gap)
    for (int64_t i = 0; i < int64_t(n); i++) gap = gap || std::isnan(p.x[size_t(3 * i)]);
    if (gap) throw std::runtime_error(file + ": a particle ID is there twice, another one missing");
    return p;
}

// ---------------------------------------------------------------------------------------------------- the lattice

// How far each site of the n^3 lattice has moved (in spacings), and the site of each particle
struct Lattice {
    int64_t n = 0;
    bool exact = false;                      // the particles started on it, one a site
    double off = 0.;                         // ... at most this far from it (spacings)
    std::vector<float> move;                 // (n^3, 3)
    std::vector<uint32_t> site;              // of each particle
};

inline double nearest_image(double d) { return d - std::rint(d); }       // of a distance in boxes

Lattice lattice_of(const Particles& start, const Particles& now) {
    const int64_t np = start.n();
    Lattice L;
    L.n = std::llround(std::cbrt(double(np)));
    if (L.n * L.n * L.n != np) throw std::runtime_error(std::to_string(np) + " particles are not n x n x n: no lattice to test them along");
    const int64_t n = L.n;
    const double side = double(n);
    // where the sites lie between the planes, by the particles' mean phase
    double phase[3];
    for (int d = 0; d < 3; d++) {
        double c = 0., s = 0.;
#pragma omp parallel for schedule(static) reduction(+ : c, s)
        for (int64_t i = 0; i < np; i++) {
            const double a = 2. * M_PI * double(start.x[size_t(3 * i + d)]) * side;
            c += std::cos(a), s += std::sin(a);
        }
        phase[d] = std::hypot(c, s) > 0.2 * double(np) ? std::atan2(s, c) / (2. * M_PI) : 0.5;
    }
    L.site.resize(size_t(np));
    double off = 0.;
    auto place = [&](int64_t i, double* e) {
        int64_t at = 0;
        for (int d = 0; d < 3; d++) {
            const double q = double(start.x[size_t(3 * i + d)]) * side - phase[d], k = std::rint(q);
            e[d] = q - k;
            at = at * n + ((int64_t(k) % n) + n) % n;
        }
        return at;
    };
#pragma omp parallel for schedule(static) reduction(max : off)
    for (int64_t i = 0; i < np; i++) {
        double e[3];
        L.site[size_t(i)] = uint32_t(place(i, e));
        off = std::max(off, std::max(std::fabs(e[0]), std::max(std::fabs(e[1]), std::fabs(e[2]))));
    }
    // the particles site by site
    std::vector<uint32_t> begin(size_t(np) + 1, 0), order(static_cast<size_t>(np));
    for (int64_t i = 0; i < np; i++) begin[size_t(L.site[size_t(i)]) + 1]++;
    bool one = true;
#pragma omp parallel for schedule(static) reduction(&& : one)
    for (int64_t s = 0; s < np; s++) one = one && begin[size_t(s) + 1] == 1;
    for (int64_t s = 0; s < np; s++) begin[size_t(s) + 1] += begin[size_t(s)];
    for (int64_t i = 0; i < np; i++) order[begin[L.site[size_t(i)]]++] = uint32_t(i);
    for (int64_t s = np; s > 0; s--) begin[size_t(s)] = begin[size_t(s) - 1];
    begin[0] = 0;
    L.exact = one;
    L.off = off;
    L.move.resize(size_t(3 * np));
#pragma omp parallel for collapse(2) schedule(static)
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t c = 0; c < n; c++) {
                const int64_t s = (a * n + b) * n + c, at[3] = {a, b, c};
                uint32_t best = 0;
                if (one) best = order[size_t(s)];
                else {
                    // the particle that started nearest: shells of sites until none can be nearer
                    double d2 = std::numeric_limits<double>::max();
                    for (int64_t r = 1; r <= n / 2 && d2 > (double(r) - 1.5) * (double(r) - 1.5); r++)
                        for (int64_t x = -r; x <= r; x++)
                            for (int64_t y = -r; y <= r; y++)
                                for (int64_t z = -r; z <= r; z++) {
                                    if (r > 1 && std::max(std::llabs(x), std::max(std::llabs(y), std::llabs(z))) < r) continue;
                                    const int64_t t = (((a + x + n) % n) * n + (b + y + n) % n) * n + (c + z + n) % n;
                                    for (uint32_t k = begin[size_t(t)]; k < begin[size_t(t) + 1]; k++) {
                                        double e2 = 0.;
                                        for (int d = 0; d < 3; d++) {
                                            const double e = nearest_image(double(start.x[size_t(3 * order[k]) + size_t(d)]) - (double(at[d]) + phase[d]) / side) * side;
                                            e2 += e * e;
                                        }
                                        if (e2 < d2 || (e2 == d2 && order[k] < best)) d2 = e2, best = order[k];
                                    }
                                }
                }
                for (int d = 0; d < 3; d++) {
                    const double q = double(start.x[size_t(3 * int64_t(best) + d)]);
                    double m = nearest_image(double(now.x[size_t(3 * int64_t(best) + d)]) - q) * side;
                    if (one) m += nearest_image(q - (double(at[d]) + phase[d]) / side) * side;     // (where the particle is, not where the site went)
                    L.move[size_t(3 * s + d)] = float(m);
                }
            }
    return L;
}

// ---------------------------------------------------------------------------------------------------- the crossings

// Whether each site has crossed another one within 'far' steps along the direction 'dir' of the lattice: bit 'bit' of 'crossed'.
// The order along the line is that of t |dir|^2 + dir . move: the largest of the 'far' sites before must stay below, the least
// of those after above (van Herk's running extremes: about three comparisons a site, whatever 'far' is).
void cross(const Lattice& L, const int dir[3], int64_t far, int bit, std::vector<uint16_t>& crossed) {
    const int64_t n = L.n, wide = 32;        // lines side by side, neighbours in memory
    const int along = dir[0] ? 0 : dir[1] ? 1 : 2;
    const double step = double(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    const int64_t stride[3] = {n * n, n, 1};
    const int o0 = along == 0 ? 1 : 0, o1 = along == 2 ? 1 : 2;      // the other two axes, the last the nearer in memory
    const int64_t m = n + 2 * far, blocks = (m + far - 1) / far;
#pragma omp parallel
    {
        std::vector<double> y(size_t(m * wide)), up(y.size()), down(y.size()), least_up(y.size()), least_down(y.size());
        std::vector<int64_t> at(size_t(n * wide));
#pragma omp for collapse(2) schedule(static)
        for (int64_t u = 0; u < n; u++)
            for (int64_t v0 = 0; v0 < n; v0 += wide) {
                const int64_t w = std::min(wide, n - v0);
                for (int64_t t = 0; t < n; t++) {
                    const int64_t a = t * stride[along] + (((u + t * dir[o0]) % n + n) % n) * stride[o0];
                    for (int64_t l = 0; l < w; l++) {
                        const int64_t s = a + (((v0 + l + t * dir[o1]) % n + n) % n) * stride[o1];
                        const float* k = &L.move[size_t(3 * s)];
                        at[size_t(t * wide + l)] = s;
                        y[size_t((t + far) * wide + l)] = double(t) * step + dir[0] * double(k[0]) + dir[1] * double(k[1]) + dir[2] * double(k[2]);
                    }
                }
                const double turn = double(n) * step;                 // (once round the box)
                for (int64_t t = 0; t < far; t++)
                    for (int64_t l = 0; l < w; l++) {
                        y[size_t(t * wide + l)] = y[size_t((t + n) * wide + l)] - turn;
                        y[size_t((t + far + n) * wide + l)] = y[size_t((t + far) * wide + l)] + turn;
                    }
                // the extremes from the start and to the end of blocks of 'far' sites
                for (int64_t b = 0; b < blocks; b++) {
                    const int64_t b0 = b * far, b1 = std::min(m, b0 + far);
                    for (int64_t t = b0; t < b1; t++)
                        for (int64_t l = 0; l < w; l++) {
                            const size_t i = size_t(t * wide + l), p = i - size_t(wide);
                            up[i] = t == b0 ? y[i] : std::max(up[p], y[i]);
                            least_up[i] = t == b0 ? y[i] : std::min(least_up[p], y[i]);
                        }
                    for (int64_t t = b1; t-- > b0;)
                        for (int64_t l = 0; l < w; l++) {
                            const size_t i = size_t(t * wide + l), p = i + size_t(wide);
                            down[i] = t == b1 - 1 ? y[i] : std::max(down[p], y[i]);
                            least_down[i] = t == b1 - 1 ? y[i] : std::min(least_down[p], y[i]);
                        }
                }
                for (int64_t t = 0; t < n; t++)
                    for (int64_t l = 0; l < w; l++) {
                        const size_t i = size_t((t + far) * wide + l), before = size_t(t * wide + l), last = i - size_t(wide), next = i + size_t(wide), end = size_t((t + 2 * far) * wide + l);
                        const bool c = std::max(down[before], up[last]) >= y[i] || std::min(least_down[next], least_up[end]) <= y[i];
                        if (c) crossed[size_t(at[size_t(t * wide + l)])] |= uint16_t(1u << bit);
                    }
            }
    }
}

// Every site's class: the most crossed axes of a set
std::vector<uint8_t> classes(const Lattice& L, int64_t far) {
    static const int kDir[9][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, -1}, {1, 0, 1}, {1, 0, -1}, {1, 1, 0}, {1, -1, 0}};
    static const int kSet[4][3] = {{0, 1, 2}, {0, 3, 4}, {1, 5, 6}, {2, 7, 8}};
    std::vector<uint16_t> crossed(L.move.size() / 3, 0);
    for (int b = 0; b < 9; b++) cross(L, kDir[b], far, b, crossed);
    std::vector<uint8_t> c(crossed.size());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(c.size()); i++) {
        int most = 0;
        for (const auto& s : kSet) most = std::max(most, (crossed[size_t(i)] >> s[0] & 1) + (crossed[size_t(i)] >> s[1] & 1) + (crossed[size_t(i)] >> s[2] & 1));
        c[size_t(i)] = uint8_t(most);
    }
    return c;
}

std::string cell_text(double v, const char* form) {
    if (!std::isfinite(v)) return "-";
    char b[32];
    std::snprintf(b, sizeof b, form, v);
    return b;
}

void write_grid(const std::string& path, const std::vector<int32_t>& v) {
    const std::string part = outputStageUnfinished(path);
    std::FILE* f = std::fopen(part.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + part);
    std::vector<float> buf(std::min<size_t>(v.size(), size_t(1) << 20));
    bool good = true;
    for (size_t at = 0; good && at < v.size(); at += buf.size()) {
        const size_t m = std::min(buf.size(), v.size() - at);
        for (size_t i = 0; i < m; i++) buf[i] = float(v[at + i]);
        good = std::fwrite(buf.data(), sizeof(float), m, f) == m;
    }
    good = std::fclose(f) == 0 && good;
    std::error_code ec;
    if (good) fs::rename(part, path, ec);
    if (!good || ec) {
        fs::remove(part, ec);
        throw std::runtime_error("cannot write " + path);
    }
}

}  // namespace

int run_fold_class(int argc, char** argv) {
    std::string path, out, estimator, snapshot, ics, particles;
    double box_mpc = 0;
    int threads = 0, n_boot = 200;
    uint64_t seed = 0;
    bool voids = false, keep_overlaps = false, no_grid = false;
    CatalogueOptions o;
    InputOverrides ov;
    po::options_description opts(
        "lamina fold-class <output> [-o table.h5] [--voids] [options]\n\n"
        "Void, wall, filament or halo from how the matter there has folded: along 0, 1, 2 or 3 axes its particles have crossed "
        "others since the start (ORIGAMI, Falck, Neyrinck & Szalay 2012). It needs the snapshot and its initial positions, a "
        "lattice's or a glass's. Writes '<output>.a_foldClass' (0 to 3), which Explore shows, and a table: each class's share of "
        "the mass and the volume, and with --voids the classes inside the voids and against the distance from their centres.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("voids", po::bool_switch(&voids), "the classes in and around the output's voids")
        ("particles", po::value(&particles), "also write each particle's class to this HDF5 file, in the order of the IDs")
        ("no-grid", po::bool_switch(&no_grid), "the shares of the mass alone: no grid, no volumes")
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
    if (!cli_parse("fold-class", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (path.empty()) return say("lamina fold-class: error: give the output ('lamina fold-class --help')"), 2;
    if (voids && (no_grid || out.empty())) return say("lamina fold-class: error: --voids needs the grid and a table (-o)"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    if (box_mpc > 0) ov.box_mpc = box_mpc;
    ov.estimator = estimator.empty() ? "ps" : estimator;
    try {
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3) throw std::runtime_error(in.root + ": this needs a 3D grid set");
        if (!in.frame.periodic) throw std::runtime_error(in.root + ": this needs the whole periodic box, not a region of it");
        const auto set = explore::opened_output(in.root);
        const auto from = set ? explore::server_settings(*set, snapshot, ics, explore::ic_search_roots("")) : std::nullopt;
        if (!from) throw std::runtime_error("no snapshot known for this output: give --snapshot (and --ics)");
        std::string start_file = !ics.empty() ? ics : from->lagrangian_input, start_name = "Coordinates";
        if (start_file.empty()) {
            if (explore::has_initial_coordinates(from->snapshot) != std::optional<bool>(true))
                throw std::runtime_error("no initial positions found for " + from->snapshot + ": give --ics");
            start_file = from->snapshot, start_name = "InitialCoordinates";
        }
        say("reading " + from->snapshot + " and its start, " + start_file);
        Particles now = read_particles(from->snapshot, "Coordinates");
        int64_t far = 0;
        std::vector<uint8_t> of;                       // each particle's class
        bool exact = false;
        double off = 0.;
        {
            Particles start = read_particles(start_file, start_name);
            if (start.n() != now.n() || start.first != now.first)
                throw std::runtime_error("the snapshot and its start hold different particles (" + std::to_string(now.n()) + " and " + std::to_string(start.n()) + ")");
            Lattice L = lattice_of(start, now);
            std::vector<float>().swap(start.x);
            far = std::max<int64_t>(1, L.n / 4);
            exact = L.exact, off = L.off;
            const std::vector<uint8_t> c = classes(L, far);
            of.resize(size_t(now.n()));
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < now.n(); i++) of[size_t(i)] = c[L.site[size_t(i)]];
            say(std::to_string(L.n) + "^3 particles from " + (exact ? "a lattice (at most " + fmt_g(off, 2) + " spacings from its sites)" : "a glass: each site of the lattice moves as the particle nearest to it did"));
        }
        std::array<int64_t, 4> count{};
        {
            int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp parallel for schedule(static) reduction(+ : c0, c1, c2, c3)
            for (int64_t i = 0; i < int64_t(of.size()); i++) c0 += of[size_t(i)] == 0, c1 += of[size_t(i)] == 1, c2 += of[size_t(i)] == 2, c3 += of[size_t(i)] == 3;
            count = {c0, c1, c2, c3};
        }
        std::vector<double> mass(4), volume(4, kNan), density(4, kNan);
        for (size_t k = 0; k < 4; k++) mass[k] = double(count[k]) / double(now.n());
        const int64_t g = in.n;
        std::vector<int32_t> grid;
        if (!no_grid) {
            std::vector<int32_t> label(of.begin(), of.end());
            grid = nearest_label_grid(now.x, 1.0, label, g);
            std::array<int64_t, 4> cells{};
            int64_t c1 = 0, c2 = 0, c3 = 0;
#pragma omp parallel for schedule(static) reduction(+ : c1, c2, c3)
            for (int64_t i = 0; i < int64_t(grid.size()); i++) c1 += grid[size_t(i)] == 1, c2 += grid[size_t(i)] == 2, c3 += grid[size_t(i)] == 3;
            cells = {int64_t(grid.size()) - c1 - c2 - c3, c1, c2, c3};
            for (size_t k = 0; k < 4; k++) {
                volume[k] = double(cells[k]) / double(grid.size());
                density[k] = cells[k] > 0 ? mass[k] / volume[k] : kNan;
            }
            write_grid(in.root + ".a_foldClass", grid);
        }
        const int64_t np = now.n();
        std::vector<float>().swap(now.x);
        std::cout << "class       mass    volume   density\n";
        for (size_t k = 0; k < 4; k++) {
            char line[96];
            std::snprintf(line, sizeof line, "%-9s %6.3f    %6s  %8s\n", kNames[k], mass[k], cell_text(volume[k], "%.3f").c_str(), cell_text(density[k], "%.3g").c_str());
            std::cout << line;
        }
        std::cout << std::flush;
        if (!no_grid) say("-> " + in.root + ".a_foldClass (" + std::to_string(g) + "^3)");
        if (!particles.empty()) {
            TableWriter t(particles);
            t.u8("fold_class", of);
            t.attr("first_id", int64_t(now.first));
            t.attr("class_names", "0 void, 1 wall, 2 filament, 3 halo");
            t.attr("snapshot", from->snapshot);
            t.close();
            say("-> " + particles);
        }
        if (out.empty()) return 0;
        TableWriter t(out);
        t.attr_strings("class_names", {kNames, kNames + 4});
        t.attr("snapshot", from->snapshot);
        t.attr("start", start_file);
        t.attr("particles", np);
        t.attr("from_lattice", exact);
        t.attr("lattice_offset", off);
        t.attr("reach", far);
        if (std::isfinite(in.redshift)) t.attr("redshift", in.redshift);
        if (in.box_known) t.attr("box_mpc", in.frame.cell_mpc * double(in.n));
        t.f64("mass_fraction", mass);
        if (!no_grid) {
            t.f64("volume_fraction", volume);
            t.f64("density", density);
            std::vector<uint8_t> slice(size_t(g * g));
            for (int64_t i = 0; i < g; i++)
                for (int64_t j = 0; j < g; j++) slice[size_t(i * g + j)] = uint8_t(grid[size_t((i * g + j) * g + g / 2)]);
            t.u8("class_slice", slice, {hsize_t(g), hsize_t(g)});
        }
        if (voids) {
            const CatalogueResult cr = catalogue_for(in, o, "lamina fold-class", say);
            const VoidCatalogue& cat = cr.cat;
            const std::vector<double> r_all = r_v_mpc_of(cat, "crossing");
            std::vector<uint8_t> sel(cat.size());
            for (size_t i = 0; i < cat.size(); i++) sel[i] = cat.well_resolved[i] && std::isfinite(r_all[i]);
            if (!keep_overlaps) sel = distinct_mask(cat, sel);
            std::vector<int64_t> index;
            std::vector<Cell> cells;
            std::vector<std::array<double, 3>> centres;
            std::vector<double> r_mpc, r_cells;
            for (size_t i = 0; i < cat.size(); i++) {
                if (!sel[i]) continue;
                index.push_back(int64_t(i));
                std::array<double, 3> f{};
                Cell c{};
                for (size_t a = 0; a < 3; a++) {
                    f[a] = (double(cat.coords[i][a]) + 0.5) / double(cat.frame.n);
                    c[a] = std::min<int64_t>(g - 1, int64_t(f[a] * double(g)));
                }
                centres.push_back(f), cells.push_back(c);
                r_mpc.push_back(r_all[i]);
                r_cells.push_back(r_all[i] / cat.frame.cell_mpc * double(g) / double(cat.frame.n));
            }
            const std::vector<double> xs = {0.25, 0.5, 0.75, 1.0}, bins = default_shell_bins(), edges = {0., std::numeric_limits<double>::max()};
            const size_t V = index.size(), X = xs.size(), B = bins.size();
            std::vector<double> inner(V * X * 4), mean(4 * B, kNan), lo(4 * B, kNan), hi(4 * B, kNan);
            Grid<float> in_class(3, g, g, g);
            for (size_t k = 0; k < 4; k++) {
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(grid.size()); i++) in_class.v[size_t(i)] = grid[size_t(i)] == int32_t(k) ? 1.f : 0.f;
                const std::vector<double> f = interior_single_fraction(in_class, cells, r_cells, xs);
                for (size_t i = 0; i < V * X; i++) inner[4 * i + k] = f[i];
                ProfileGrids pg;
                pg.density = &in_class;
                const Profiles p = profile_grids(pg, centres, r_cells, bins, 200);
                std::vector<double> r;
                for (int64_t i : p.index) r.push_back(r_mpc[size_t(i)]);
                const Stack s = stack_profiles(p, r, edges, n_boot, seed, 2);
                if (k == 0) t.attr("voids_stacked", int64_t(p.rows()));
                if (s.density.mean.size() == B)
                    for (size_t b = 0; b < B; b++) mean[k * B + b] = s.density.mean[b], lo[k * B + b] = s.density.lo[b], hi[k * B + b] = s.density.hi[b];
            }
            t.i64("void_index", index);
            t.f64("void_r_v_mpc", r_mpc);
            t.f64("void_x", xs);
            t.f64("void_inside", inner, {V, X, 4});
            t.f64("profile_x", bins);
            t.f64("profile_mean", mean, {4, B});
            t.f64("profile_lo", lo, {4, B});
            t.f64("profile_hi", hi, {4, B});
            t.attr("catalogue", cr.file);
            t.attr("distinct", !keep_overlaps);
            std::vector<double> whole;
            for (size_t v = 0; v < V; v++) whole.push_back(inner[(v * X + X - 1) * 4]);
            std::cout << V << " voids: inside R_v " << (V ? fmt_g(100. * np_median(whole), 3) : "-") << "% of the volume has not folded (median)" << std::endl;
        }
        t.close();
        say("-> " + out);
    } catch (const CatalogueRefused& e) {
        return say(e.what()), 1;
    } catch (const std::exception& e) {
        return say(std::string("lamina fold-class: error: ") + e.what()), 1;
    }
    return 0;
}

}  // namespace lamina
