// lamina skeleton: the caustic skeleton of a '--ps-caustics' run, the numbers plot_caustic_skeleton draws and writes.
// From the caustic_class
// bitmask: the volume and mass fractions of the collapse classes (none, k = 0..3), of the fold / cusp / swallowtail /
// umbilic indicators and of the cumulative sheet (k >= 1), line (k >= 2) and node (k = 3) masks; each cumulative mask's
// periodic connected components (6-, 18- or 26-connected), their count, largest share and largest sizes and masses;
// the class and fold maps on the middle z slice. With --per-void, per distinct well-resolved void of the output's
// catalogue: the fold and sheet fractions of its shells (nearest cell, 200 directions) and the distance to the nearest
// sheet cell (an exact periodic distance transform, within the cut-out), their medians, and the random-sphere null
// (one sphere per void at a random cell with that void's radius, numpy's default_rng(seed) draws) with z-scores.
// One HDF5 table.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../grids/grid_input.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../base/pairwise_omp.h"
#include "../grids/shells.h"
#include "../grids/spectral.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;

void say(const std::string& s) { std::cerr << s << std::endl; }

constexpr double kStreamTol = 1e-3;                        // io.STREAM_TOL
constexpr int64_t kParityPair = (1 << 0) | (1 << 1);
const int64_t kCollapse[4] = {1 << 2, 1 << 3, 1 << 4, 1 << 5};
constexpr int64_t kDegenerate = 1 << 6, kCusp = 1 << 7, kSwallowtail = 1 << 8;
constexpr int kShellDirs = 200;                            // directions per shell
constexpr int kTop = 10;
const double kNan = std::numeric_limits<double>::quiet_NaN();

// (a vector's values left unset: every one is written before it is read, by the threads that use them)
template <class T>
struct Unset : std::allocator<T> {
    template <class U>
    struct rebind { using other = Unset<U>; };
    template <class U>
    void construct(U* p) { ::new (static_cast<void*>(p)) U; }
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};

// The density (rho/rho_bar) in the grid's own precision: a float32 grid held as float32 (half the memory), each value
// read widened to double, the numbers a double copy gives.
struct Density {
    std::vector<float> f;
    std::vector<double> d;
    double operator[](size_t i) const { return f.empty() ? d[i] : double(f[i]); }
    double total() const {                                 // numpy's pairwise sum, in double
        return pairwise_parallel<double>([this](int64_t i) { return (*this)[size_t(i)]; }, int64_t(f.size() + d.size()));
    }
};

// A field read in its grid's precision (float32 as float32): body(values) with the values widened as load() gives them.
template <class F>
void with_field(const FieldSet& fs, const std::string& name, F&& body) {
    if (fs.dtype_bytes(name) == 4) body(fs.load_as<float>(name));
    else body(fs.load_as<double>(name));
}

// np.rint(x).astype(np.int32) of a caustic-class value (0 where the cast has no value)
int64_t class_bits(double x) {
    const double r = std::nearbyint(x);
    if (!std::isfinite(r) || std::fabs(r) >= 2147483648.0) return 0;
    return int64_t(r);
}

// The mask's periodic connected components: per component (largest first; equal sizes in the order of their first
// cell in C order) its cells and its mass (np.bincount's sequential sum in C order); 'label' per cell 0 outside the
// mask, else 1 + the component's rank.
struct Components {
    std::vector<int64_t> cells;
    std::vector<double> mass;                  // empty without a density
    std::vector<uint32_t> label;
};

// Blocks of one size, whatever the thread count
constexpr int64_t kBlock = int64_t(1) << 18;

// (a union-find whose cells point to smaller ones: a component's root is its first cell in C order)
Components components(const std::vector<uint8_t>& mask, int64_t n, int connectivity, const Density* den,
                      bool want_labels) {
    const size_t cells = mask.size();
    if (cells >= size_t(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("the skeleton's components need a grid below 1625^3 cells");
    std::vector<uint32_t, Unset<uint32_t>> parent(cells);
    // the forward half of the neighbourhood: 6 -> 3 offsets, 18 -> 9, 26 -> 13
    std::vector<std::array<int, 3>> offs;
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
            for (int c = -1; c <= 1; c++) {
                const int nz = (a != 0) + (b != 0) + (c != 0);
                if (nz == 0 || nz > (connectivity == 6 ? 1 : connectivity == 18 ? 2 : 3)) continue;
                const int key = a * 9 + b * 3 + c;
                if (key > 0) offs.push_back({a, b, c});
            }
    uint32_t* const p = parent.data();
    auto root = [p](uint32_t x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    };
    // layer i joined within itself (step 0) or to the next one (step 1)
    auto join = [&](int64_t i, int step) {
        const int64_t ii = (i + step) % n;
        for (int64_t j = 0; j < n; j++) {
            const uint8_t* const row = mask.data() + (i * n + j) * n;
            for (int64_t k = 0; k < n; k++) {
                if (!row[k]) continue;
                const size_t at = size_t((i * n + j) * n + k);
                for (const auto& o : offs) {
                    if (o[0] != step) continue;
                    const int64_t jj = (j + o[1] + n) % n, kk = (k + o[2] + n) % n;
                    const size_t bt = size_t((ii * n + jj) * n + kk);
                    if (!mask[bt]) continue;
                    const uint32_t ra = root(uint32_t(at)), rb = root(uint32_t(bt));
                    if (ra != rb) p[std::max(ra, rb)] = std::min(ra, rb);
                }
            }
        }
    };
    // a slab of layers a thread, its cells joined to each other alone; then the slabs' faces in turn
    const int64_t slabs = std::min<int64_t>(n, std::max(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static, 1)
    for (int64_t q = 0; q < slabs; q++) {
        const int64_t i0 = n * q / slabs, i1 = n * (q + 1) / slabs;
        for (size_t c = size_t(i0 * n * n); c < size_t(i1 * n * n); c++) p[c] = uint32_t(c);
        for (int64_t i = i0; i < i1; i++) {
            join(i, 0);
            if (i + 1 < i1) join(i, 1);
        }
    }
    for (int64_t q = 0; q < slabs; q++) join(n * (q + 1) / slabs - 1, 1);
    // compact ids in the order of each component's first cell, its root: 'id' of a cell of the mask
    const int64_t blocks = (int64_t(cells) + kBlock - 1) / kBlock;
    std::vector<uint32_t> first(size_t(blocks) + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < blocks; b++)
        for (size_t i = size_t(b * kBlock); i < std::min(cells, size_t((b + 1) * kBlock)); i++) first[size_t(b) + 1] += mask[i] && p[i] == i;
    for (int64_t b = 0; b < blocks; b++) first[size_t(b) + 1] += first[size_t(b)];
    std::vector<uint32_t, Unset<uint32_t>> id(cells);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < blocks; b++) {
        uint32_t next = first[size_t(b)];
        for (size_t i = size_t(b * kBlock); i < std::min(cells, size_t((b + 1) * kBlock)); i++)
            if (mask[i] && p[i] == i) id[i] = next++;
    }
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < blocks; b++)
        for (size_t i = size_t(b * kBlock); i < std::min(cells, size_t((b + 1) * kBlock)); i++) {
            if (!mask[i] || p[i] == i) continue;
            uint32_t x = p[i];
            while (p[x] != x) x = p[x];
            id[i] = id[x];
        }
    std::vector<uint32_t, Unset<uint32_t>>().swap(parent);
    // sizes, and masses in C order
    std::vector<int64_t> count(size_t(first.back()), 0);
    std::vector<double> mass(den ? count.size() : 0, 0.0);
    for (size_t i = 0; i < cells; i++) {
        if (!mask[i]) continue;
        count[id[i]]++;
        if (den) mass[id[i]] += (*den)[i];
    }
    std::vector<size_t> order(count.size());
    for (size_t q = 0; q < order.size(); q++) order[q] = q;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return count[a] > count[b]; });
    Components out;
    for (size_t q : order) {
        out.cells.push_back(count[q]);
        if (den) out.mass.push_back(mass[q]);
    }
    if (want_labels) {
        std::vector<uint32_t> rank(count.size());
        for (size_t q = 0; q < order.size(); q++) rank[order[q]] = uint32_t(q + 1);
        out.label.assign(cells, 0);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(cells); i++)
            if (mask[size_t(i)]) out.label[size_t(i)] = rank[id[size_t(i)]];
    }
    return out;
}

// The exact periodic squared Euclidean distance (in cells) of every cell to the nearest set cell of the mask; -1 where
// the mask is empty. Felzenszwalb & Huttenlocher's lower envelope per axis. A line's lowest value holds its own cell, and
// nothing beyond it can be nearer than it is: once round the ring from there to its image is the whole envelope.
using Squares = std::vector<int32_t, Unset<int32_t>>;     // (at most 3 (n/2)^2, n < 1625)
Squares periodic_edt(const std::vector<uint8_t>& mask, int64_t n) {
    constexpr int32_t kInf = std::numeric_limits<int32_t>::max();
    constexpr int64_t kLines = 16;                         // side by side: a cache line of each row
    Squares d(mask.size());
#pragma omp parallel
    {
        std::vector<int32_t> f(size_t(kLines * n)), g(size_t(n + 1)), v(size_t(n + 1));
        std::vector<double> z(size_t(n + 2));
        // axis 2: the 1D periodic distance, forward then backward over two turns of the ring
#pragma omp for schedule(static)
        for (int64_t line = 0; line < n * n; line++) {
            const uint8_t* const m = mask.data() + line * n;
            int32_t* const to = d.data() + line * n;
            int64_t last = -1;
            for (int64_t k = n - 1; k >= 0 && last < 0; k--)
                if (m[k]) last = k;
            if (last < 0) {
                std::fill_n(to, n, kInf);
                continue;
            }
            int64_t near = last - n;                       // the last set cell before the line, one turn back
            for (int64_t k = 0; k < n; k++) {
                if (m[k]) near = k;
                to[k] = int32_t(k - near);
            }
            for (int64_t k = 0; k < n; k++)
                if (m[k]) {
                    near = k + n;
                    break;
                }
            for (int64_t k = n - 1; k >= 0; k--) {
                if (m[k]) near = k;
                const int32_t e = std::min(to[k], int32_t(near - k));
                to[k] = e * e;
            }
        }
        // axes 1 and 0: the lower envelope of the parabolas f(q) + (x - q)^2
        for (int axis = 1; axis >= 0; axis--) {
            const int64_t stride = axis == 1 ? n : n * n;
#pragma omp for schedule(static)
            for (int64_t a = 0; a < n; a++)
                for (int64_t b0 = 0; b0 < n; b0 += kLines) {
                    const int64_t have = std::min(kLines, n - b0);
                    int32_t* const base = d.data() + (axis == 1 ? a * n * n : a * n) + b0;
                    for (int64_t q = 0; q < n; q++)
                        for (int64_t l = 0; l < have; l++) f[size_t(l * n + q)] = base[q * stride + l];
                    for (int64_t l = 0; l < have; l++) {
                        int32_t* const line = f.data() + l * n;
                        const int64_t low = std::min_element(line, line + n) - line;
                        if (line[low] == kInf) continue;
                        std::copy(line + low, line + n, g.begin());
                        std::copy(line, line + low + 1, g.begin() + (n - low));
                        int64_t k = -1;
                        for (int64_t q = 0; q <= n; q++) {
                            const int64_t fq = g[size_t(q)];
                            if (fq == kInf) continue;
                            double s = 0;
                            while (k >= 0) {
                                const int64_t p = v[size_t(k)];
                                s = double((fq + q * q) - (g[size_t(p)] + p * p)) / double(2 * q - 2 * p);
                                if (s <= z[size_t(k)]) k--;
                                else break;
                            }
                            k++;
                            v[size_t(k)] = int32_t(q);
                            z[size_t(k)] = k == 0 ? -std::numeric_limits<double>::infinity() : s;
                            z[size_t(k + 1)] = std::numeric_limits<double>::infinity();
                        }
                        int64_t j = 0;
                        for (int64_t x = 0; x < n; x++) {
                            while (z[size_t(j + 1)] < double(x)) j++;
                            const int64_t p = v[size_t(j)], at = x + low;
                            line[at < n ? at : at - n] = int32_t((x - p) * (x - p) + g[size_t(p)]);
                        }
                    }
                    for (int64_t q = 0; q < n; q++)
                        for (int64_t l = 0; l < have; l++) base[q * stride + l] = f[size_t(l * n + q)];
                }
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < int64_t(d.size()); i++)
            if (d[size_t(i)] == kInf) d[size_t(i)] = -1;
    }
    return d;
}

// The masks' fractions on spherical shells: per sphere the mean over 200 directions of the mask at the
// nearest cell of centre + x r dir, for each shell x, then the mean over the shells.
std::vector<double> shell_fraction(const std::vector<uint8_t>& mask, int64_t n,
                                   const std::vector<std::array<double, 3>>& centres, const std::vector<double>& r,
                                   const std::vector<double>& shells, const std::vector<double>& dirs) {
    std::vector<double> out(r.size());
    const double nd = double(n);
#pragma omp parallel
    {
        std::vector<double> buf(kShellDirs), per(shells.size());
#pragma omp for schedule(dynamic, 16)
        for (int64_t v = 0; v < int64_t(r.size()); v++) {
            for (size_t s = 0; s < shells.size(); s++) {
                const double rad = shells[s] * r[size_t(v)];
                for (int t = 0; t < kShellDirs; t++) {
                    int64_t idx[3];
                    for (int a = 0; a < 3; a++) {
                        const double p = centres[size_t(v)][size_t(a)] + (rad * dirs[size_t(3 * t + a)]) / nd;
                        idx[a] = py_mod(int64_t(std::floor(p * nd)), n);
                    }
                    buf[size_t(t)] = mask[size_t((idx[0] * n + idx[1]) * n + idx[2])] ? 1.0 : 0.0;
                }
                // numpy's float32 mean, as of a float32 grid (the 0/1 count exact)
                per[s] = double(float(pairwise_sum<double>(buf.data(), kShellDirs)) / float(kShellDirs));
            }
            out[size_t(v)] = pairwise_sum<double>(per.data(), int64_t(per.size())) / double(per.size());
        }
    }
    return out;
}

// From the distance transform, per centre cell the distance to the nearest sheet cell
// (0 on the sheet), NaN and 'bounded' beyond the cut-out
void wall_distance(const Squares& edt, int64_t n, const std::vector<std::array<int64_t, 3>>& cells,
                   int64_t cutout, std::vector<double>& dist, std::vector<uint8_t>& bounded) {
    const double bound = double(std::max<int64_t>(1, cutout));
    dist.assign(cells.size(), kNan);
    bounded.assign(cells.size(), 1);
    for (size_t v = 0; v < cells.size(); v++) {
        const auto& c = cells[v];
        const int64_t d2 = edt[size_t((py_mod(c[0], n) * n + py_mod(c[1], n)) * n + py_mod(c[2], n))];
        if (d2 < 0) continue;
        const double d = std::sqrt(double(d2));
        if (d <= bound) dist[v] = d, bounded[v] = 0;
    }
}

double median_finite(const std::vector<double>& a) {
    std::vector<double> f;
    for (double x : a)
        if (std::isfinite(x)) f.push_back(x);
    return f.empty() ? kNan : np_median(f);
}

std::vector<double> parse_list(const std::string& s) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_not_of(" \t") != std::string::npos) out.push_back(std::stod(tok));
    return out;
}

// what a person asks for
struct Options {
    std::string path, out, estimator, radius = "r_v", shells_arg;
    double box_mpc = 0, min_mass = 0, sheet_min_density = 0;
    int connectivity = 26, threads = 0, null_draws = 50, min_cells = 0;
    int64_t cutout = -1;
    uint64_t null_seed = 0;
    bool per_void = false, keep_overlaps = false;
    CatalogueOptions cat;
    InputOverrides ov;
    std::vector<double> shells;                // of 'shells_arg', or the radius' own
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina skeleton <output> -o <table.h5> [options]\n\n"
        "The caustic skeleton of a --ps-caustics run: volume and mass of the collapse classes, the pieces of the sheets, lines "
        "and nodes, and the class map of the middle slice; --per-void: the folds around each void.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("connectivity", po::value(&o.connectivity), "6, 18 or 26 (default 26)")
        ("per-void", po::bool_switch(&o.per_void), "the per-void shell fractions and wall distances (the catalogue)")
        ("radius", po::value(&o.radius), "r_v (default) or r_eff: the radius the shells and distances are in")
        ("shells", po::value(&o.shells_arg), "the shells in units of --radius, comma-separated (default 0.8..1.2 R_v, 1.0..1.3 R_eff)")
        ("cutout", po::value(&o.cutout), "the farthest wall distance searched, in cells (default 10 smoothing lengths)")
        ("keep-overlaps", po::bool_switch(&o.keep_overlaps), "every resolved void, not only the distinct ones")
        ("null-draws", po::value(&o.null_draws), "the random-sphere null's realisations (default 50; 0: none)")
        ("null-seed", po::value(&o.null_seed), "the null's random seed (default 0)")
        ("min-component", po::value(&o.min_cells), "the void metrics' sheet: components of at least this many cells")
        ("min-component-mass", po::value(&o.min_mass), "... and at least this fraction of the box's mass")
        ("sheet-min-density", po::value(&o.sheet_min_density), "... and only cells denser than this x the mean")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.path.empty() || o.out.empty()) return "give the output and -o <table.h5> ('lamina skeleton --help')";
    if (o.connectivity != 6 && o.connectivity != 18 && o.connectivity != 26) return "--connectivity must be 6, 18 or 26";
    if (o.radius != "r_v" && o.radius != "r_eff") return "--radius must be r_v or r_eff";
    return "";
}

// the caustic classes of the n^3 cells: the highest collapse class (-1 none, 0..3) and the indicators
struct Masks {
    int64_t n = 0;
    std::vector<int8_t> kmax;
    std::vector<uint8_t> fold, cusp, swallow, umbilic;
    std::string fold_source;
};

Masks read_masks(const FieldSet& fs) {
    Masks m;
    m.n = fs.grid_n();
    const size_t cells = size_t(m.n) * size_t(m.n) * size_t(m.n);
    m.kmax.resize(cells);
    for (std::vector<uint8_t>* x : {&m.fold, &m.cusp, &m.swallow, &m.umbilic}) x->resize(cells);
    with_field(fs, "caustic_class", [&](const auto& cc) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(cells); i++) {
            const int64_t bits = class_bits(double(cc[size_t(i)]));
            int k = -1;
            for (int j = 0; j < 4; j++)
                if (bits & kCollapse[j]) k = j;
            m.kmax[size_t(i)] = int8_t(k);
            m.fold[size_t(i)] = (bits & kParityPair) == kParityPair;
            m.cusp[size_t(i)] = (bits & kCusp) != 0;
            m.swallow[size_t(i)] = (bits & kSwallowtail) != 0;
            m.umbilic[size_t(i)] = (bits & kDegenerate) != 0;
        }
    });
    // FieldSet.fold_mask: streams > 1 + tol (float32), hidden_streams bit 1, or both parity bits
    std::vector<std::string> fold_from;
    if (fs.has("streams")) {
        fold_from.push_back("streams > 1");
        const float tolf = float(kStreamTol);
        with_field(fs, "streams", [&](const auto& s) {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(cells); i++)
                if ((float(s[size_t(i)]) - 1.0f) > tolf) m.fold[size_t(i)] = 1;
        });
        if (fs.has("hidden_streams")) {
            fold_from.push_back("hidden_streams bit 1");
            with_field(fs, "hidden_streams", [&](const auto& h) {
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < int64_t(cells); i++) {
                    const float r = std::nearbyint(float(h[size_t(i)]));
                    if (std::isfinite(r) && std::fabs(r) < 2147483648.0f && (int64_t(r) & 1)) m.fold[size_t(i)] = 1;
                }
            });
        }
    }
    fold_from.push_back("caustic_class parity");
    for (size_t q = 0; q < fold_from.size(); q++) m.fold_source += (q ? " | " : "") + fold_from[q];
    return m;
}

// the density as the cells' weight, when the run wrote it
struct Matter {
    bool there = false;
    Density den;
    double total = kNan;
};

Matter read_matter(const FieldSet& fs) {
    Matter m;
    m.there = fs.has("density");
    if (!m.there) return m;
    if (fs.dtype_bytes("density") == 4) m.den.f = fs.density_mean_as<float>();
    else m.den.d = fs.density_mean();
    m.total = m.den.total();
    return m;
}

// The classes' and masks' fractions: volume = cells / N, mass = the masked density's sum / the box's
struct Fractions {
    std::vector<std::string> groups, names;
    std::vector<double> volume, mass;
};

Fractions fractions(const Masks& m, const Matter& matter) {
    Fractions out;
    const size_t cells = m.kmax.size();
    std::vector<double, Unset<double>> gather;
    auto fraction = [&](const std::string& g, const std::string& name, auto&& in_mask) {
        const int64_t blocks = (int64_t(cells) + kBlock - 1) / kBlock;
        std::vector<int64_t> at(size_t(blocks) + 1, 0);
#pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < blocks; b++) {
            int64_t in = 0;
            for (size_t i = size_t(b * kBlock); i < std::min(cells, size_t((b + 1) * kBlock)); i++) in += in_mask(i);
            at[size_t(b) + 1] = in;
        }
        for (int64_t b = 0; b < blocks; b++) at[size_t(b) + 1] += at[size_t(b)];
        const int64_t c = at.back();
        if (matter.there) {                              // the mask's densities in C order, for numpy's sum of them
            if (int64_t(gather.size()) < c) gather = decltype(gather)(size_t(c));
#pragma omp parallel for schedule(static)
            for (int64_t b = 0; b < blocks; b++) {
                double* to = gather.data() + at[size_t(b)];
                for (size_t i = size_t(b * kBlock); i < std::min(cells, size_t((b + 1) * kBlock)); i++)
                    if (in_mask(i)) *to++ = matter.den[i];
            }
        }
        out.groups.push_back(g);
        out.names.push_back(name);
        out.volume.push_back(double(c) / double(cells));
        const bool weighed = matter.there && matter.total > 0;
        out.mass.push_back(weighed ? pairwise_parallel<double>([&](int64_t i) { return gather[size_t(i)]; }, c) / matter.total : kNan);
    };
    const char* excl[5] = {"none", "k=0", "k=1", "k=2", "k=3"};
    for (int k = -1; k <= 3; k++) fraction("exclusive", excl[k + 1], [&](size_t i) { return m.kmax[i] == k; });
    fraction("indicator", "fold", [&](size_t i) { return m.fold[i] != 0; });
    fraction("indicator", "cusp", [&](size_t i) { return m.cusp[i] != 0; });
    fraction("indicator", "swallowtail", [&](size_t i) { return m.swallow[i] != 0; });
    fraction("indicator", "umbilic", [&](size_t i) { return m.umbilic[i] != 0; });
    fraction("cumulative", "sheet", [&](size_t i) { return m.kmax[i] >= 1; });
    fraction("cumulative", "line", [&](size_t i) { return m.kmax[i] >= 2; });
    fraction("cumulative", "node", [&](size_t i) { return m.kmax[i] == 3; });
    return out;
}

// the components of the sheets (k >= 1), lines (k >= 2) and nodes (k = 3)
void write_components(TableWriter& t, const Masks& masks, const Matter& matter, int connectivity, double cell) {
    const std::vector<int8_t>& kmax = masks.kmax;
    const size_t cells = kmax.size();
    for (int lo = 1; lo <= 3; lo++) {
        const std::string nm = lo == 1 ? "sheet" : lo == 2 ? "line" : "node";
        std::vector<uint8_t> m(cells);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(cells); i++) m[size_t(i)] = kmax[size_t(i)] >= lo;
        const Components c = components(m, masks.n, connectivity, matter.there ? &matter.den : nullptr, false);
        int64_t sum = 0;
        for (int64_t x : c.cells) sum += x;
        t.attr(nm + "_n", int64_t(c.cells.size()));
        t.attr(nm + "_largest_fraction", c.cells.empty() ? kNan : double(c.cells[0]) / double(sum));
        std::vector<int64_t> top(c.cells.begin(), c.cells.begin() + std::min<size_t>(kTop, c.cells.size()));
        std::vector<double> topv, topm;
        for (size_t q = 0; q < top.size(); q++) {
            topv.push_back(double(top[q]) * std::pow(cell, 3.0));
            if (matter.there) topm.push_back(matter.total > 0 ? c.mass[q] / matter.total : kNan);
        }
        t.i64(nm + "_top_cells", top);
        t.f64(nm + "_top_volume_mpc3", topv);
        if (matter.there) t.f64(nm + "_top_mass_fraction", topm);
    }
}

// the maps: the collapse class (0 none, 1..4 k = 0..3) and the fold on the middle z slice, [x, y]
void write_maps(TableWriter& t, const Masks& m) {
    const int64_t n = m.n;
    const int64_t mid = n / 2;
    std::vector<int8_t> cls(size_t(n * n));
    std::vector<uint8_t> fs_(size_t(n * n));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            const size_t at = size_t((i * n + j) * n + mid);
            cls[size_t(i * n + j)] = int8_t(m.kmax[at] + 1);
            fs_[size_t(i * n + j)] = m.fold[at];
        }
    t.i8("class_slice", cls, {hsize_t(n), hsize_t(n)});
    t.u8("fold_slice", fs_, {hsize_t(n), hsize_t(n)});
    t.attr("slice_index", mid);
}

// the sheet the void metrics use: denser than --sheet-min-density, components of --min-component cells and
// --min-component-mass of the mass
struct Sheet {
    std::vector<uint8_t> mask;
    bool filtered = false;
    int64_t n = 0, kept = 0, cells_removed = 0;            // components, and the cells of those left out
};

Sheet void_sheet(const Options& o, const Masks& m, const Matter& matter) {
    Sheet s;
    const std::vector<int8_t>& kmax = m.kmax;
    const size_t cells = kmax.size();
    std::vector<uint8_t>& sheet = s.mask;
    sheet.resize(cells);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(cells); i++) sheet[size_t(i)] = kmax[size_t(i)] >= 1;
    if (o.sheet_min_density > 0) {
        if (!matter.there) throw std::runtime_error("--sheet-min-density needs the density grid");
        const float thr = float(o.sheet_min_density);
        for (size_t i = 0; i < cells; i++) sheet[i] = sheet[i] && float(matter.den[i]) > thr;
    }
    s.filtered = o.min_cells > 1 || o.min_mass > 0;
    if (!s.filtered) return s;
    if (o.min_mass > 0 && !matter.there) throw std::runtime_error("a mass threshold needs the density grid");
    int64_t before = 0, after = 0;
    for (auto x : sheet) before += x;
    const Components c = components(sheet, m.n, o.connectivity, o.min_mass > 0 ? &matter.den : nullptr, true);
    std::vector<uint8_t> keep(c.cells.size() + 1, 0);
    for (size_t q = 0; q < c.cells.size(); q++) {
        bool ok = c.cells[q] >= o.min_cells;
        if (o.min_mass > 0) ok = ok && c.mass[q] / matter.total >= o.min_mass;
        keep[q + 1] = ok;
        s.kept += ok;
    }
    for (size_t i = 0; i < cells; i++) {
        sheet[i] = keep[c.label[i]];
        after += sheet[i];
    }
    s.n = int64_t(c.cells.size());
    s.cells_removed = before - after;
    return s;
}

// spheres in the caustic grid: the centres in fractions of the box and as cells, the radii in cells
struct Spheres {
    std::vector<std::array<double, 3>> centres;
    std::vector<std::array<int64_t, 3>> cells;
    std::vector<double> r;
};

// the voids' spheres, in the caustic grid's cells (the catalogue's own when it is that grid)
Spheres grid_spheres(const VoidCatalogue& cat, const VoidSample& voids, bool r_eff, int64_t n) {
    Spheres s;
    const int64_t nc = cat.frame.n;
    const double cell_c = cat.frame.cell_mpc;
    const float fcell = float(cell_c);
    for (size_t v = 0; v < voids.rows.size(); v++) {
        const size_t i = size_t(voids.rows[v]);
        std::array<double, 3> f{};
        std::array<int64_t, 3> c{};
        for (int a = 0; a < 3; a++) {
            const int64_t ci = cat.coords[i][size_t(a)];
            f[size_t(a)] = (double(ci) + 0.5) / double(nc);
            c[size_t(a)] = nc == n ? ci : int64_t(std::floor(f[size_t(a)] * double(n)));
        }
        s.centres.push_back(f);
        s.cells.push_back(c);
        // r / cell: float32 for R_eff (a float32 column over a Python float), double for R_v
        double rc = r_eff ? double(float(cat.r_eff_mpc[i]) / fcell) : voids.r[v] / cell_c;
        if (nc != n) rc *= double(n) / double(nc);
        s.r.push_back(rc);
    }
    return s;
}

// what spheres are measured against
struct Walls {
    const std::vector<uint8_t>&fold, &sheet;
    const Squares edt;                         // of the sheet
    const int64_t n, cutout;                   // cells
    const std::vector<double>& shells;
    const std::vector<double> dirs;
};

// the fold and sheet fractions of each sphere's shells and the distance from its centre to the nearest sheet cell
struct Around {
    std::vector<double> fold, sheet, dist, dist_r;
    std::vector<uint8_t> bounded;              // no sheet within the cut-out
    int64_t n_bounded = 0;
};

Around around(const Walls& w, const Spheres& s) {
    Around a;
    a.fold = shell_fraction(w.fold, w.n, s.centres, s.r, w.shells, w.dirs);
    a.sheet = shell_fraction(w.sheet, w.n, s.centres, s.r, w.shells, w.dirs);
    wall_distance(w.edt, w.n, s.cells, w.cutout, a.dist, a.bounded);
    a.dist_r.resize(a.dist.size());
    for (size_t v = 0; v < a.dist.size(); v++) {
        a.dist_r[v] = a.dist[v] / s.r[v];
        a.n_bounded += a.bounded[v];
    }
    return a;
}

// The random-sphere null: per draw one sphere per void at a random cell (Generator.integers(0, n, (voids, 3)) in turn),
// the same metrics, their medians.
struct Null {
    std::vector<double> fold, sheet, dist_r, bounded;
};

Null random_null(const Walls& w, const std::vector<double>& r, int draws, uint64_t seed) {
    Null null;
    NumpyRng rng(seed);
    for (int draw = 0; draw < draws; draw++) {
        std::vector<int64_t> raw;
        rng.below(w.n, int64_t(r.size()) * 3, raw);
        Spheres s;
        s.r = r;
        s.centres.resize(r.size());
        s.cells.resize(r.size());
        for (size_t v = 0; v < r.size(); v++)
            for (int a = 0; a < 3; a++) {
                s.cells[v][size_t(a)] = raw[v * 3 + size_t(a)];
                s.centres[v][size_t(a)] = (double(s.cells[v][size_t(a)]) + 0.5) / double(w.n);
            }
        const Around a = around(w, s);
        null.fold.push_back(median_finite(a.fold));
        null.sheet.push_back(median_finite(a.sheet));
        null.dist_r.push_back(median_finite(a.dist_r));
        null.bounded.push_back(double(a.n_bounded) / double(a.dist.size()));
    }
    return null;
}

// one metric's null, and the voids' median against it
void write_against_null(TableWriter& t, const std::string& key, const std::vector<double>& voids, const std::vector<double>& null) {
    const double v = median_finite(voids);
    std::vector<double> f;
    for (double x : null)
        if (std::isfinite(x)) f.push_back(x);
    const double mean = f.empty() ? kNan : pairwise_sum<double>(f.data(), int64_t(f.size())) / double(f.size());
    const double sd = f.size() > 1 ? np_std(f, 1) : kNan;
    const double zz = std::isfinite(v) && std::isfinite(mean) && std::isfinite(sd) && sd > 0 ? (v - mean) / sd : kNan;
    t.f64("null_" + key, null);
    t.attr("null_" + key + "_void", v);
    t.attr("null_" + key + "_mean", mean);
    t.attr("null_" + key + "_std", sd);
    t.attr("null_" + key + "_z", zz);
    t.attr("null_" + key + "_draws", int64_t(f.size()));
}

void write_null(TableWriter& t, const Options& o, const Walls& w, const Around& voids, const Null& null) {
    write_against_null(t, "fold", voids.fold, null.fold);
    write_against_null(t, "sheet", voids.sheet, null.sheet);
    write_against_null(t, "dist_r", voids.dist_r, null.dist_r);
    const size_t cells = w.fold.size();
    int64_t cf = 0, cs = 0;
#pragma omp parallel for schedule(static) reduction(+ : cf, cs)
    for (int64_t i = 0; i < int64_t(cells); i++) cf += w.fold[size_t(i)], cs += w.sheet[size_t(i)];
    t.attr("null_draws", int64_t(o.null_draws));
    t.attr("null_seed", int64_t(o.null_seed));
    t.attr("box_fold_volume", double(cf) / double(cells));
    t.attr("box_sheet_volume", double(cs) / double(cells));
    t.attr("bounded_fraction_mean", pairwise_sum<double>(null.bounded.data(), int64_t(null.bounded.size())) / double(null.bounded.size()));
    t.f64("null_bounded_fraction", null.bounded);
}

void write_voids(TableWriter& t, const Options& o, const OutputInput& in, const Masks& masks, const Matter& matter) {
    const CatalogueResult cr = catalogue_for(in, o.cat, "lamina skeleton", say);
    const VoidCatalogue& cat = cr.cat;
    const double cell = cat.frame.cell_mpc;
    const double sigma_mpc = std::max(cr.sigma_mpc / cell, 1.0) * cell;      // settings.smoothing_length_mpc
    const int64_t cutout = std::min<int64_t>(o.cutout < 0 ? py_round_int(10.0 * sigma_mpc / cell) : o.cutout, cat.frame.n / 2);
    const Sheet sheet = void_sheet(o, masks, matter);
    if (o.sheet_min_density > 0) t.attr("sheet_min_density", o.sheet_min_density);
    if (sheet.filtered) {
        t.attr("filter_n", sheet.n);
        t.attr("filter_kept", sheet.kept);
        t.attr("filter_cells_removed", sheet.cells_removed);
        t.attr("filter_min_cells", int64_t(o.min_cells));
        t.attr("filter_min_mass_fraction", o.min_mass);
    }
    const bool r_eff = o.radius == "r_eff";
    const VoidSample voids = void_sample(cat, r_eff ? r_eff_mpc_of(cat) : r_v_mpc_of(cat, "crossing"), false, o.keep_overlaps);
    const Spheres spheres = grid_spheres(cat, voids, r_eff, masks.n);
    const Walls walls{masks.fold, sheet.mask, periodic_edt(sheet.mask, masks.n), masks.n, cutout, o.shells,
                      shell_directions(kShellDirs, 3)};
    const Around a = around(walls, spheres);
    t.i64("void_index", voids.rows);
    t.f64("void_fold", a.fold);
    t.f64("void_sheet", a.sheet);
    t.f64("void_dist_cells", a.dist);
    t.f64("void_dist_r", a.dist_r);
    t.u8("void_bounded", a.bounded);
    t.f64("void_r_cells", spheres.r);
    t.f64("shells", o.shells);
    t.attr("radius", o.radius);
    t.attr("n_voids", int64_t(voids.rows.size()));
    t.attr("fold_shell_median", median_finite(a.fold));
    t.attr("dist_r_median", median_finite(a.dist_r));
    t.attr("beyond_cutout", a.n_bounded);
    t.attr("distinct", int64_t(!o.keep_overlaps));
    t.attr("sigma_mpc", sigma_mpc);
    t.attr("footprint_cells", int64_t(cat.settings.footprint));
    if (o.cat.sparse) t.attr("rules", rules_name(o.cat));
    t.attr("cutout_cells", cutout);
    if (o.null_draws > 0 && !voids.rows.empty())
        write_null(t, o, walls, a, random_null(walls, spheres.r, o.null_draws, o.null_seed));
}

void measure_and_write(const Options& o) {
    const OutputInput in = find_output(o.path, o.ov);
    if (in.kind != "grids" || in.dim != 3) throw std::runtime_error(in.root + ": the skeleton needs a 3D grid set");
    if (!in.frame.periodic) throw std::runtime_error(in.root + ": this needs the whole periodic box, not a region of it");
    const std::filesystem::path root(in.root);
    const FieldSet fs(root.parent_path().generic_string(), in.method.empty() ? o.estimator : in.method, true,
                      root.filename().generic_string() + ".");
    if (!fs.has("caustic_class"))
        throw std::runtime_error("no caustic_class grid in " + fs.snapdir + " (a --ps-caustics run writes one)");
    Masks masks = read_masks(fs);
    const Matter matter = read_matter(fs);
    const double cell = fs.meta.box_mpc / double(masks.n);

    TableWriter t(o.out);
    {
        const Fractions f = fractions(masks, matter);
        t.attr_strings("fraction_groups", f.groups);
        t.attr_strings("fraction_names", f.names);
        t.f64("fraction_volume", f.volume);
        t.f64("fraction_mass", f.mass);
    }
    bool cusp_bits = false;
    for (size_t i = 0; i < masks.cusp.size() && !cusp_bits; i++) cusp_bits = masks.cusp[i] || masks.swallow[i];
    for (std::vector<uint8_t>* x : {&masks.cusp, &masks.swallow, &masks.umbilic}) std::vector<uint8_t>().swap(*x);
    write_components(t, masks, matter, o.connectivity, cell);
    write_maps(t, masks);
    if (o.per_void) {
        try {
            write_voids(t, o, in, masks, matter);
        } catch (const std::runtime_error& e) {
            t.attr("voids_error", std::string(e.what()));
        }
    }
    t.attr("format", "lamina-skeleton-1");
    t.attr("snapdir", fs.snapdir);
    t.attr("prefix", fs.prefix);
    t.attr("method", fs.method);
    t.attr("n_grid", masks.n);
    t.attr("box_mpc", fs.meta.box_mpc);
    t.attr("cell_mpc", cell);
    t.attr("redshift", fs.meta.redshift);
    t.attr("connectivity", int64_t(o.connectivity));
    t.attr("cusp_bits_present", int64_t(cusp_bits));
    t.attr("fold_source", masks.fold_source);
    t.attr("has_density", int64_t(matter.there));
    t.close();
    say("lamina skeleton: -> " + o.out);
}

}  // namespace

int run_skeleton(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("skeleton", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina skeleton: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    if (o.estimator.empty()) o.estimator = "ps";
    o.ov.estimator = o.estimator;
    if (o.shells_arg.empty()) o.shells_arg = o.radius == "r_v" ? "0.8,0.9,1.0,1.1,1.2" : "1.0,1.1,1.2,1.3";
    o.shells = parse_list(o.shells_arg);
    if (o.shells.empty()) return say("lamina skeleton: --shells gives no radius"), 2;
    try {
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina skeleton: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
