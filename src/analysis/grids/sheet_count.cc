#include "sheet_count.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

#include "../base/h5util.h"

namespace lamina {

namespace {

const double kPlace[3] = {0.7, 0.9, 0.6};               // of the point in its cell

inline double nearest_image(double d) { return d - std::rint(d); }

struct Source {
    h5::Id file, x, id;
    hsize_t n = 0;
    double box = 0.;
};

Source open_source(const std::string& file, const std::string& positions) {
    Source s;
    s.file = h5::open_file(file);
    h5::Id header = h5::open_group(s.file, "Header");
    if (h5::has_attr(header, "BoxSize")) s.box = h5::attr_doubles(header, "BoxSize").at(0);
    if (!(s.box > 0)) throw std::runtime_error(file + ": no Header/BoxSize");
    for (const std::string& name : {"PartType1/" + positions, std::string("PartType1/ParticleIDs")})
        if (!h5::exists(s.file, name)) throw std::runtime_error(file + ": no " + name);
    s.x = h5::open_dataset(s.file, "PartType1/" + positions), s.id = h5::open_dataset(s.file, "PartType1/ParticleIDs");
    s.n = h5::shape_of(s.x).rows();
    if (s.n < 64 || h5::shape_of(s.id).rows() != s.n) throw std::runtime_error(file + ": too few particles, or not an ID for each");
    if (s.n > 0xFFFFFFF0ull) throw std::runtime_error(file + ": more than 4 billion particles");
    return s;
}

// 'each'(IDs, positions in boxes, how many) for the particles in parts; the positions only where wanted
void in_parts(const Source& s, bool with_x, const std::function<void(const uint64_t*, const double*, int64_t)>& each) {
    const hsize_t part = std::min<hsize_t>(s.n, hsize_t(1) << 22);
    std::vector<uint64_t> id(static_cast<size_t>(part));
    std::vector<double> x(with_x ? size_t(3 * part) : 0);
    for (hsize_t at = 0; at < s.n; at += part) {
        const hsize_t k = std::min(part, s.n - at);
        h5::read_rows(s.id, at, k, H5T_NATIVE_UINT64, id.data());
        if (with_x) {
            h5::read_rows(s.x, at, k, H5T_NATIVE_DOUBLE, x.data());
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(3 * k); i++) {
                const double v = x[size_t(i)] / s.box, w = v - std::floor(v);
                x[size_t(i)] = w < 1. ? w : 0.;
            }
        }
        each(id.data(), x.data(), int64_t(k));
    }
}

uint64_t first_id(const Source& s, const std::string& file) {
    uint64_t lo = UINT64_MAX, hi = 0;
    in_parts(s, false, [&](const uint64_t* id, const double*, int64_t k) {
#pragma omp parallel for schedule(static) reduction(min : lo) reduction(max : hi)
        for (int64_t i = 0; i < k; i++) lo = std::min(lo, id[i]), hi = std::max(hi, id[i]);
    });
    if (hi - lo != s.n - 1)
        throw std::runtime_error(file + ": its " + std::to_string(s.n) + " particle IDs are not consecutive (" + std::to_string(lo) + " to " + std::to_string(hi) + ")");
    return lo;
}

// How the IDs number a lattice of n^3 particles: in tiles^3 tiles, one after the other (1: row by row; 2LPTic and N-GenIC, so
// Quijote and CAMELS, repeat a small file), and which axis each digit stands for, the slowest first
struct Order {
    int64_t n = 0, tiles = 1;
    std::array<int, 3> in{}, among{};                   // a tile; the tiles
    uint64_t id(const int64_t* q) const {               // of the particle of place q, less the first
        const int64_t m = n / tiles;
        int64_t t = 0, r = 0;
        for (size_t d = 0; d < 3; d++) t = t * tiles + q[among[d]] / m, r = r * m + q[in[d]] % m;
        return uint64_t(t * m * m * m + r);
    }
};

// The order in which the particles lie at one common distance from their IDs' places, give or take the little they have moved;
// none for a glass.
std::optional<Order> id_order(const Source& s, uint64_t first, int64_t n) {
    if (uint64_t(n) * uint64_t(n) * uint64_t(n) != s.n) return std::nullopt;
    const hsize_t looks = 32, k = std::min<hsize_t>(s.n, 8192);
    const size_t many = size_t(looks * k);
    std::vector<uint64_t> id(many);
    std::vector<double> x(3 * many);
    for (hsize_t l = 0; l < looks; l++) {
        const hsize_t at = (s.n - k) / (looks - 1) * l;
        h5::read_rows(s.id, at, k, H5T_NATIVE_UINT64, &id[size_t(l * k)]);
        h5::read_rows(s.x, at, k, H5T_NATIVE_DOUBLE, &x[size_t(3 * l * k)]);
    }
    Order o;
    o.n = n;
    for (o.tiles = 1; o.tiles <= n / 2; o.tiles++) {
        if (n % o.tiles) continue;
        const int64_t T = o.tiles, m = n / T, M = m * m * m;
        // the axes 'to' of the digits of the place in a tile, by the particles' phase in it; then, with those, of the tiles
        auto axes = [&](bool tiles, double least, std::array<int, 3>& to) {
            double c[9] = {}, q[9] = {};                // for axis a and digit b
#pragma omp parallel for schedule(static) reduction(+ : c[:9], q[:9])
            for (int64_t i = 0; i < int64_t(many); i++) {
                const int64_t p = int64_t(id[size_t(i)] - first), t = p / M, r = p % M;
                const int64_t in[3] = {r / (m * m), r / m % m, r % m}, among[3] = {t / (T * T), t / T % T, t % T};
                for (int a = 0; a < 3; a++) {
                    const double v = x[size_t(3 * i + a)] / s.box;
                    int64_t inside = 0;
                    for (size_t d = 0; d < 3; d++) inside += tiles && o.in[d] == a ? in[d] : 0;
                    for (int b = 0; b < 3; b++) {
                        const double at = 2. * M_PI * (tiles ? v - double(among[b] * m + inside) / double(n) : v * double(T) - double(in[b]) / double(m));
                        c[3 * a + b] += std::cos(at), q[3 * a + b] += std::sin(at);
                    }
                }
            }
            to = {0, 1, 2};
            do {
                bool all = true;
                for (int b = 0; b < 3; b++) all = all && std::hypot(c[3 * to[size_t(b)] + b], q[3 * to[size_t(b)] + b]) > least * double(many);
                if (all) return true;
            } while (std::next_permutation(to.begin(), to.end()));
            return false;
        };
        if (axes(false, 0.5, o.in) && axes(true, 0.98, o.among)) return o;          // (0.98: within 3% of the box)
    }
    return std::nullopt;
}

// the nearer particle of a site, the lower ID where two are as near: its distance's bits above its ID
inline uint64_t packed(float d2, uint32_t id) {
    uint32_t b;
    std::memcpy(&b, &d2, 4);
    return uint64_t(b) << 32 | id;
}
inline void least(uint64_t& at, uint64_t v) {
    uint64_t old = __atomic_load_n(&at, __ATOMIC_RELAXED);
    while (v < old && !__atomic_compare_exchange_n(&at, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}

// The chosen particles' places in a list without the others: a bit for each particle, and the bits set before each word
struct Chosen {
    std::vector<uint64_t> bits;
    std::vector<uint32_t> before;
    int64_t n = 0;
    Chosen(const std::vector<uint32_t>& id, int64_t particles) : bits(size_t(particles / 64 + 1), 0), before(bits.size(), 0) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(id.size()); i++) __atomic_fetch_or(&bits[id[size_t(i)] >> 6], uint64_t(1) << (id[size_t(i)] & 63), __ATOMIC_RELAXED);
        for (size_t w = 0; w < bits.size(); w++) before[w] = uint32_t(n), n += __builtin_popcountll(bits[w]);
    }
    bool has(uint64_t i) const { return bits[i >> 6] >> (i & 63) & 1; }
    size_t place(uint64_t i) const { return size_t(before[i >> 6]) + size_t(__builtin_popcountll(bits[i >> 6] & ((uint64_t(1) << (i & 63)) - 1))); }
};

}  // namespace

int64_t glass_sites(int64_t particles) { return std::llround(std::cbrt(double(particles)) / kGlass); }

SheetSites sheet_sites(const std::string& start, const std::string& positions, int64_t m) {
    const Source src = open_source(start, positions);
    SheetSites s;
    s.particles = int64_t(src.n);
    s.first = first_id(src, start);
    int64_t n = std::llround(std::cbrt(double(src.n)));
    while (n * n * n > s.particles) n--;
    const std::optional<Order> order = id_order(src, s.first, n);
    s.lattice = order.has_value();
    s.m = m = m > 0 ? m : s.lattice ? n : glass_sites(s.particles);
    if (m < 4) throw std::runtime_error("a sheet of " + std::to_string(m) + "^3 particles is too coarse");
    if (double(m) * double(m) * double(m) > 1.02 * double(src.n)) throw std::runtime_error(start + ": fewer particles than " + std::to_string(m) + "^3");
    const int64_t all = m * m * m;
    s.id.resize(size_t(all));
    if (order) {
        std::vector<int64_t> at(static_cast<size_t>(m));                  // the particles' own planes nearest to the sites'
        for (int64_t i = 0; i < m; i++) at[size_t(i)] = std::llround(double(i) * double(n) / double(m)) % n;
#pragma omp parallel for collapse(2) schedule(static)
        for (int64_t a = 0; a < m; a++)
            for (int64_t b = 0; b < m; b++)
                for (int64_t c = 0; c < m; c++) {
                    const int64_t q[3] = {at[size_t(a)], at[size_t(b)], at[size_t(c)]};
                    s.id[size_t((a * m + b) * m + c)] = uint32_t(order->id(q));
                }
        return s;
    }
    // a glass: the particle that started nearest to the site, of those in the cube around it, and where that is empty of those
    // in the cubes around that; and which cubes of the particles' own size hold one, to know a start by
    std::vector<uint64_t> best(size_t(all), UINT64_MAX), full(size_t(n * n * n / 64 + 1), 0);
    const double side = double(m);
    auto nearest = [&](bool wide) {
        std::vector<uint64_t> empty;
        if (wide) {
            empty.assign(size_t(all / 64 + 1), 0);
            for (int64_t i = 0; i < all; i++) empty[size_t(i >> 6)] |= uint64_t(best[size_t(i)] == UINT64_MAX) << (i & 63);
        }
        in_parts(src, true, [&](const uint64_t* id, const double* x, int64_t k) {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < k; i++) {
                int64_t q[3];
                double e[3];
                for (int d = 0; d < 3; d++) {
                    const double v = x[3 * i + d] * side, r = std::rint(v);
                    q[d] = int64_t(r), e[d] = v - r;
                }
                if (!wide) {
                    int64_t t = 0;
                    for (int d = 0; d < 3; d++) t = t * n + std::min(n - 1, int64_t(x[3 * i + d] * double(n)));
                    __atomic_fetch_or(&full[size_t(t >> 6)], uint64_t(1) << (t & 63), __ATOMIC_RELAXED);
                }
                const uint32_t p = uint32_t(id[i] - s.first);
                const int64_t w = wide ? 1 : 0;
                for (int64_t a = -w; a <= w; a++)
                    for (int64_t b = -w; b <= w; b++)
                        for (int64_t c = -w; c <= w; c++) {
                            const int64_t t = (((q[0] + a + m) % m) * m + (q[1] + b + m) % m) * m + (q[2] + c + m) % m;
                            if (wide && !(empty[size_t(t >> 6)] >> (t & 63) & 1)) continue;
                            const double f[3] = {e[0] - double(a), e[1] - double(b), e[2] - double(c)};
                            least(best[size_t(t)], packed(float(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]), p));
                        }
            }
        });
        int64_t left = 0;
#pragma omp parallel for schedule(static) reduction(+ : left)
        for (int64_t i = 0; i < all; i++) left += best[size_t(i)] == UINT64_MAX;
        return left;                                            // sites without a particle
    };
    const int64_t left = nearest(false);
    int64_t with = 0;
    for (uint64_t w : full) with += __builtin_popcountll(w);
    std::vector<uint64_t>().swap(full);
    // (a glass leaves a sixth of those cubes empty, particles thrown at random 37%, clustered ones half of them and more)
    if (double(with) < 0.6 * double(n * n * n) || (left > 0 && nearest(true) > 0)) throw std::runtime_error(start + ": its particles do not fill the box evenly, as those of a start do");
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < all; i++) s.id[size_t(i)] = uint32_t(best[size_t(i)]);
    return s;
}

std::vector<float> sheet_positions(const SheetSites& s, const std::string& file, const std::string& positions) {
    const Source src = open_source(file, positions);
    if (int64_t(src.n) != s.particles || first_id(src, file) != s.first)
        throw std::runtime_error("the snapshot and its start hold different particles (" + std::to_string(src.n) + " and " + std::to_string(s.particles) + ")");
    const Chosen chosen(s.id, s.particles);
    const float none = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> at(size_t(3 * chosen.n), none);
    in_parts(src, true, [&](const uint64_t* id, const double* x, int64_t k) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < k; i++) {
            const uint64_t p = id[i] - s.first;
            if (!chosen.has(p)) continue;
            const size_t w = chosen.place(p);
            for (size_t d = 0; d < 3; d++) at[3 * w + d] = float(x[3 * i + int64_t(d)]);
        }
    });
    bool gap = false;
    for (float v : at) gap = gap || std::isnan(v);
    if (gap) throw std::runtime_error(file + ": a particle ID is there twice, another one missing");
    std::vector<float> x(3 * s.id.size());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(s.id.size()); i++) {
        const size_t w = chosen.place(s.id[size_t(i)]);
        for (size_t d = 0; d < 3; d++) x[size_t(3 * i) + d] = at[3 * w + d];
    }
    return x;
}

std::vector<uint32_t> sheet_streams(const std::vector<float>& x, int64_t m, int64_t g) {
    std::vector<uint32_t> count(size_t(g * g * g), 0);
    // the six tetrahedra about the cube's diagonal from corner 0 to corner 7 (bit 2 the first axis): the two corners between
    static const int kPath[6][2] = {{4, 6}, {4, 5}, {2, 6}, {2, 3}, {1, 5}, {1, 3}};
#pragma omp parallel for collapse(2) schedule(dynamic, 64)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++) {
            double p[8][3];                                 // the cube's corners, in cells from the first point
            for (int64_t k = 0; k < m; k++) {
                for (int b = 0; b < 8; b++) {
                    const int64_t s = ((i + (b >> 2 & 1)) % m * m + (j + (b >> 1 & 1)) % m) * m + (k + (b & 1)) % m;
                    for (int d = 0; d < 3; d++) p[b][d] = double(x[size_t(3 * s + d)]);
                }
                for (int b = 7; b >= 0; b--)                // each at the image nearest to the first
                    for (int d = 0; d < 3; d++) p[b][d] = (p[0][d] + nearest_image(p[b][d] - p[0][d])) * double(g) - kPlace[d];
                for (const auto& path : kPath) {
                    const double *v[4] = {p[0], p[path[0]], p[path[1]], p[7]};
                    int64_t lo[3], hi[3];
                    bool none = false;
                    for (int d = 0; d < 3; d++) {
                        lo[d] = int64_t(std::ceil(std::min(std::min(v[0][d], v[1][d]), std::min(v[2][d], v[3][d]))));
                        hi[d] = int64_t(std::floor(std::max(std::max(v[0][d], v[1][d]), std::max(v[2][d], v[3][d]))));
                        none = none || lo[d] > hi[d];
                    }
                    if (none) continue;
                    double e[3][3], n[4][3];                // the edges from corner 0; the gradients of the four corners' weights, times the volume
                    for (int a = 0; a < 3; a++)
                        for (int d = 0; d < 3; d++) e[a][d] = v[a + 1][d] - v[0][d];
                    for (int a = 0; a < 3; a++) {
                        const double *f = e[(a + 1) % 3], *w = e[(a + 2) % 3];
                        n[a + 1][0] = f[1] * w[2] - f[2] * w[1], n[a + 1][1] = f[2] * w[0] - f[0] * w[2], n[a + 1][2] = f[0] * w[1] - f[1] * w[0];
                    }
                    const double volume = e[0][0] * n[1][0] + e[0][1] * n[1][1] + e[0][2] * n[1][2];
                    if (volume == 0.) continue;
                    for (int d = 0; d < 3; d++) {
                        for (int a = 1; a < 4; a++) n[a][d] /= volume;
                        n[0][d] = -n[1][d] - n[2][d] - n[3][d];
                    }
                    for (int64_t u = lo[0]; u <= hi[0]; u++)
                        for (int64_t y = lo[1]; y <= hi[1]; y++) {
                            // the part of the line along z where every weight is positive
                            double z0 = double(lo[2]), z1 = double(hi[2]);
                            for (int a = 0; a < 4; a++) {
                                const double at = (a == 0 ? 1. : 0.) + (double(u) - v[0][0]) * n[a][0] + (double(y) - v[0][1]) * n[a][1];
                                if (n[a][2] > 0.) z0 = std::max(z0, v[0][2] - at / n[a][2]);
                                else if (n[a][2] < 0.) z1 = std::min(z1, v[0][2] - at / n[a][2]);
                                else if (at < 0.) z1 = z0 - 1.;
                            }
                            if (!(z0 <= z1)) continue;
                            const int64_t row = (((u % g + g) % g) * g + (y % g + g) % g) * g, end = int64_t(std::floor(z1));
                            for (int64_t z = int64_t(std::ceil(z0)); z <= end; z++) {
                                uint32_t& c = count[size_t(row + (z % g + g) % g)];
#pragma omp atomic
                                c++;
                            }
                        }
                }
            }
        }
    return count;
}

}  // namespace lamina
