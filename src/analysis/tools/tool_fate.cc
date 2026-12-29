// lamina fate: what becomes of every distinct resolved void between consecutive snapshots, by its member particles.
// The particles within a void's membership sphere are found
// again by ParticleID in the next snapshot's descendant pool (its followed voids, then every other minimum with a
// usable radius); the shared fractions give each void a class: survive, merge, split, vanish or unresolved (lives on
// in an unfollowed minimum). The links stream the later snapshot's particles once and never hold its pool's members.
// The arithmetic is SciPy's and numpy's: the membership test is cKDTree's (periodic box 1 + 1e-12, squared distances summed
// in axis order, <= r^2), the exclusive members' nearest centre is numpy's (einsum order, float32 ranks, lower sphere
// on a tie).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <omp.h>

#include "../grids/spectral.h"
#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

constexpr double kSurviveFrac = 0.5;      // the shared fraction that makes a descendant THE descendant
constexpr double kSplitFrac = 0.25;       // the fraction each of >= 2 descendants needs for a split
constexpr double kFateMaxSigma = 15.0;    // membership spheres capped at this many smoothing lengths
constexpr int64_t kDenseMax = 50'000'000; // link counts in a dense table up to this many (progenitor, descendant) cells
constexpr int64_t kThreadDenseMax = 4'000'000;   // ... one per thread up to this many
constexpr int64_t kBlock = 1 << 16;       // particles a thread takes at a time
const std::vector<std::string> kClasses{"survive", "merge", "split", "vanish", "unresolved"};
enum : int8_t { kSurvive = 0, kMerge = 1, kSplit = 2, kVanish = 3, kUnresolved = 4 };
const char* kLinkFormat = "lamina-fate-link-1";
constexpr double kPi = 3.141592653589793;   // np.pi

// cKDTree(boxsize = 1 + 1e-12)'s periodic box: a position of exactly 1.0 (np.mod of a tiny negative fraction) would be
// refused by a box of 1
const double kFullBox = 1.0 + 1e-12;
const double kHalfBox = 0.5 * kFullBox;

// np.mod(x, 1.0) (npy_divmod's remainder)
inline double np_mod1(double x) {
    if (x >= 0.0 && x < 1.0) return x + 0.0;    // (-0.0 becomes 0.0, as below)
    double m = std::fmod(x, 1.0);
    if (m != 0.0) {
        if (m < 0.0) m += 1.0;
    } else {
        m = 0.0;
    }
    return m;
}

// ckdtree's BoxDist1D::point_point: the difference wrapped into the box, its size
inline double box_dist(double x) {
    if (x < -kHalfBox) x = kFullBox + x;
    else if (x > kHalfBox) x = x - kFullBox;
    return std::fabs(x);
}

// ------------------------------------------------------------------ the particles of a combined snapshot
struct ParticleFile {
    std::string path;
    double box = 0;
    int64_t n = 0;
    h5::Id file, pos, ids;

    explicit ParticleFile(const std::string& p) : path(p) {
        file = h5::open_file(p);
        const h5::Id hdr = h5::open_group(file, "Header");
        box = h5::attr_doubles(hdr, "BoxSize").at(0);
        pos = h5::open_dataset(file, "PartType1/Coordinates");
        ids = h5::open_dataset(file, "PartType1/ParticleIDs");
        const h5::Shape sp = h5::shape_of(pos), si = h5::shape_of(ids);
        n = int64_t(si.rows());
        if (sp.dims.size() != 2 || sp.dims[1] != 3 || int64_t(sp.rows()) != n)
            throw std::runtime_error(p + ": PartType1/Coordinates is not (" + std::to_string(n) + ", 3)");
        if (!(box > 0)) throw std::runtime_error(p + ": Header BoxSize is not positive");
    }
    // particles lo .. lo + cnt
    void read(int64_t lo, int64_t cnt, struct ParticleChunk& c) const;
};

// Some particles as read: their ids and positions (float32 positions kept so, the file's own bytes; else doubles).
struct ParticleChunk {
    std::vector<uint64_t> ids;
    std::vector<float> x4;
    std::vector<double> x8;
    double box = 1;
    // particle p's position as fractions of the box (np.mod 1)
    void frac(int64_t p, double* f) const {
        const size_t q = size_t(p) * 3;
        for (size_t a = 0; a < 3; a++) f[a] = np_mod1((x4.empty() ? x8[q + a] : double(x4[q + a])) / box);
    }
};

void ParticleFile::read(int64_t lo, int64_t cnt, ParticleChunk& c) const {
    c.box = box;
    c.ids.resize(size_t(cnt));
    h5::read_rows(ids, hsize_t(lo), hsize_t(cnt), H5T_NATIVE_UINT64, c.ids.data());
    const h5::Id type = h5::type_of(pos);
    if (h5::is_float(type) && h5::type_size(type) == 4) {
        c.x4.resize(size_t(cnt) * 3);
        h5::read_rows(pos, hsize_t(lo), hsize_t(cnt), H5T_NATIVE_FLOAT, c.x4.data());
    } else {
        c.x8.resize(size_t(cnt) * 3);
        h5::read_rows(pos, hsize_t(lo), hsize_t(cnt), H5T_NATIVE_DOUBLE, c.x8.data());
    }
}

// ------------------------------------------------------------------ spheres and their cell lists
struct Spheres {
    std::vector<std::array<double, 3>> c;   // centres, fractional
    std::vector<double> r;                  // membership radii, fractional
    size_t size() const { return r.size(); }
};

// Which spheres can reach each of G^3 cells (the sphere, a hair wider than the box's wrap needs, meets the cell),
// each cell's list in sphere order: sphere v as v, or as ~v when the whole cell is inside it (no distance to work out).
// G: cells about a quarter of the median radius wide, coarser while the lists would exceed 64M entries.
struct SphereCells {
    int64_t G = 1;
    std::vector<int64_t> start;
    std::vector<int32_t> list;

    static constexpr double kMargin = 1e-9;

    // the cells along one axis a sphere at c of radius r can meet, with the distance from c to each (0 inside) and to
    // its far side
    static void axis(double c, double r, int64_t G, std::vector<int64_t>& cell, std::vector<double>& dist,
                     std::vector<double>& far) {
        cell.clear();
        dist.clear();
        far.clear();
        const int64_t lo = int64_t(std::floor((c - r - kMargin) * double(G)));
        const int64_t hi = int64_t(std::floor((c + r + kMargin) * double(G)));
        const bool all = hi - lo + 1 >= G;
        const int64_t a = all ? 0 : lo, b = all ? G - 1 : hi;
        for (int64_t j = a; j <= b; j++) {
            const int64_t w = ((j % G) + G) % G;
            // periodic distance from c to the cell's interval [w, w + 1) / G
            double d = std::fabs((double(w) + 0.5) / double(G) - c);
            d = std::min(d, 1.0 - d);
            cell.push_back(w);
            dist.push_back(std::max(0.0, d - 0.5 / double(G)));
            far.push_back(std::min(0.5, d + 0.5 / double(G)));
        }
    }

    int64_t entries(const Spheres& s, int64_t g) const {
        int64_t tot = 0;
        for (size_t v = 0; v < s.size(); v++) {
            if (!(s.r[v] > 0)) continue;
            int64_t n = 1;
            for (int a = 0; a < 3; a++) {
                const int64_t lo = int64_t(std::floor((s.c[v][size_t(a)] - s.r[v] - kMargin) * double(g)));
                const int64_t hi = int64_t(std::floor((s.c[v][size_t(a)] + s.r[v] + kMargin) * double(g)));
                n *= std::min(g, hi - lo + 1);
            }
            tot += n;
        }
        return tot;
    }

    explicit SphereCells(const Spheres& s) {
        std::vector<double> rs;
        for (double r : s.r)
            if (r > 0) rs.push_back(r);
        if (!rs.empty()) {
            std::nth_element(rs.begin(), rs.begin() + rs.size() / 2, rs.end());
            const double med = rs[rs.size() / 2];
            G = std::clamp<int64_t>(int64_t(std::floor(4.0 / med)), 1, 128);
            while (G > 4 && entries(s, G) > 64'000'000) G /= 2;
        }
        std::vector<int64_t> count(size_t(G * G * G) + 1, 0);
        std::vector<int64_t> cx, cy, cz;
        std::vector<double> dx, dy, dz, fx, fy, fz;
        std::vector<int64_t> fill;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1) {
                start.assign(count.size(), 0);
                for (size_t i = 0; i + 1 < count.size(); i++) start[i + 1] = start[i] + count[i];
                list.assign(size_t(start.back()), 0);
                fill.assign(start.begin(), start.end() - 1);
            }
            for (size_t v = 0; v < s.size(); v++) {
                const double r = s.r[v];
                if (!(r > 0)) continue;
                axis(s.c[v][0], r, G, cx, dx, fx);
                axis(s.c[v][1], r, G, cy, dy, fy);
                axis(s.c[v][2], r, G, cz, dz, fz);
                const double reach = (r + kMargin) * (r + kMargin);
                const double whole = r > kMargin ? (r - kMargin) * (r - kMargin) : -1.0;
                for (size_t i = 0; i < cx.size(); i++)
                    for (size_t j = 0; j < cy.size(); j++) {
                        const double dxy = dx[i] * dx[i] + dy[j] * dy[j];
                        if (dxy > reach) continue;
                        for (size_t k = 0; k < cz.size(); k++) {
                            if (dxy + dz[k] * dz[k] > reach) continue;
                            const size_t cell = size_t((cx[i] * G + cy[j]) * G + cz[k]);
                            if (pass == 0) count[cell]++;
                            else list[size_t(fill[cell]++)] =
                                fx[i] * fx[i] + fy[j] * fy[j] + fz[k] * fz[k] <= whole ? ~int32_t(v) : int32_t(v);
                        }
                    }
            }
        }
    }
    size_t cell_of(const double* t) const {
        int64_t ix[3];
        for (int a = 0; a < 3; a++) ix[a] = std::min<int64_t>(G - 1, std::max<int64_t>(0, int64_t(t[a] * double(G))));
        return size_t((ix[0] * G + ix[1]) * G + ix[2]);
    }
};

// The values of 'parts' in ascending order (parts is emptied): spread into ranges of 'id', which rises with the value,
// each range sorted by one thread.
template <class K, class Id>
void sort_parts(std::vector<std::vector<K>>& parts, std::vector<K>& out, const Id& id) {
    const int64_t np = int64_t(parts.size());
    size_t total = 0;
    uint64_t lo = std::numeric_limits<uint64_t>::max(), hi = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : total) reduction(min : lo) reduction(max : hi)
    for (int64_t t = 0; t < np; t++) {
        total += parts[size_t(t)].size();
        for (const K& k : parts[size_t(t)]) lo = std::min(lo, uint64_t(id(k))), hi = std::max(hi, uint64_t(id(k)));
    }
    out.resize(total);
    if (!total) return;
    int shift = 0;
    while (((hi - lo) >> shift) >= 4096) shift++;
    const size_t nb = size_t((hi - lo) >> shift) + 1;
    std::vector<std::vector<size_t>> at(size_t(np), std::vector<size_t>(nb, 0));
#pragma omp parallel for schedule(dynamic)
    for (int64_t t = 0; t < np; t++)
        for (const K& k : parts[size_t(t)]) at[size_t(t)][size_t((id(k) - lo) >> shift)]++;
    std::vector<size_t> start(nb + 1, 0);
    size_t sum = 0;
    for (size_t b = 0; b < nb; b++) {
        start[b] = sum;
        for (auto& a : at) {
            const size_t n = a[b];
            a[b] = sum;
            sum += n;
        }
    }
    start[nb] = sum;
#pragma omp parallel for schedule(dynamic)
    for (int64_t t = 0; t < np; t++) {
        for (const K& k : parts[size_t(t)]) out[at[size_t(t)][size_t((id(k) - lo) >> shift)]++] = k;
        std::vector<K>().swap(parts[size_t(t)]);
    }
#pragma omp parallel
    {
        std::vector<K> own;
        std::vector<size_t> to;
#pragma omp for schedule(dynamic)
        for (int64_t b = 0; b < int64_t(nb); b++) {
            K* const x = out.data() + start[size_t(b)];
            const size_t n = start[size_t(b) + 1] - start[size_t(b)], ids = size_t(1) << std::min(shift, 40);
            if (ids > 4 * n) {
                std::sort(x, x + n);
                continue;
            }
            // few ids for the values: placed by counting, then each id's own
            const uint64_t mask = uint64_t(ids) - 1;
            to.assign(ids + 1, 0);
            for (size_t i = 0; i < n; i++) to[size_t((id(x[i]) - lo) & mask) + 1]++;
            for (size_t i = 0; i < ids; i++) to[i + 1] += to[i];
            own.assign(x, x + n);
            for (const K& k : own) x[to[size_t((id(k) - lo) & mask)]++] = k;
            for (size_t i = 0, a = 0; i < ids; a = to[i++])
                if (to[i] - a > 1) std::sort(x + a, x + to[i]);
        }
    }
}

// The members (within the radius, periodic) of every sphere among a chunk's particles: use(thread, particle, spheres,
// how many) for each particle inside any, its spheres ascending. Exclusive: each particle to the sphere whose centre is
// nearest in units of its radius, spheres from n_s on ranked behind every one before (a pool's unfollowed minima behind
// its followed voids), one pair per ID.
template <class Use>
void chunk_members(const ParticleChunk& pc, const Spheres& s, const SphereCells& sc, bool exclusive, int64_t n_s,
                   const Use& use) {
    const int64_t m = int64_t(pc.ids.size()), blocks = (m + kBlock - 1) / kBlock;
    std::vector<float> best_q;
    std::vector<int32_t> best_v;
    if (exclusive) {
        best_q.assign(size_t(m), std::numeric_limits<float>::infinity());
        best_v.assign(size_t(m), -1);
    }
#pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        std::vector<int32_t> in;
#pragma omp for schedule(dynamic)
        for (int64_t b = 0; b < blocks; b++)
            for (int64_t p = b * kBlock; p < std::min(m, (b + 1) * kBlock); p++) {
                double f[3], t[3];
                pc.frac(p, f);
                for (int a = 0; a < 3; a++) t[a] = np_mod1(f[a]);    // the tree's own np.mod of the fractions
                const size_t cell = sc.cell_of(t);
                in.clear();
                for (int64_t q = sc.start[cell]; q < sc.start[cell + 1]; q++) {
                    const int32_t e = sc.list[size_t(q)], v = e < 0 ? ~e : e;
                    const double r = s.r[size_t(v)];
                    if (e >= 0) {
                        double d2 = 0.0;
                        for (int a = 0; a < 3; a++) {
                            const double r1 = box_dist(t[a] - s.c[size_t(v)][size_t(a)]);
                            d2 += r1 * r1;
                        }
                        if (!(d2 <= r * r)) continue;
                    }
                    if (!exclusive) {
                        in.push_back(v);
                        continue;
                    }
                    double d[3];
                    for (int a = 0; a < 3; a++) {
                        d[a] = f[a] - s.c[size_t(v)][size_t(a)];
                        d[a] -= std::nearbyint(d[a]);
                    }
                    const double dot = (d[0] * d[0] + d[2] * d[2]) + d[1] * d[1];   // numpy einsum's order
                    const float qv = float(std::sqrt(dot) / r + (v >= n_s ? 2.0 : 0.0));
                    if (qv < best_q[size_t(p)]) {
                        best_q[size_t(p)] = qv;
                        best_v[size_t(p)] = v;
                    }
                }
                if (!in.empty()) use(thread, p, in.data(), in.size());
            }
    }
    if (!exclusive) return;
    // one pair per ID: an ID held by two particles of the chunk (a hand-made input) keeps the nearest sphere over both
    std::vector<std::vector<uint64_t>> held(static_cast<size_t>(omp_get_max_threads()));
#pragma omp parallel
    {
        std::vector<uint64_t> mine;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < m; p++)
            if (best_v[size_t(p)] >= 0) mine.push_back(pc.ids[size_t(p)]);
        held[size_t(omp_get_thread_num())] = std::move(mine);
    }
    std::vector<uint64_t> sid;
    sort_parts(held, sid, [](uint64_t id) { return id; });
    const bool twice = std::adjacent_find(sid.begin(), sid.end()) != sid.end();
    std::vector<int64_t> has;
    has.reserve(sid.size());
    for (int64_t p = 0; p < m; p++)
        if (best_v[size_t(p)] >= 0) has.push_back(p);
    if (twice) {
        std::stable_sort(has.begin(), has.end(), [&](int64_t a, int64_t b) {
            const uint64_t ia = pc.ids[size_t(a)], ib = pc.ids[size_t(b)];
            if (ia != ib) return ia < ib;
            if (best_q[size_t(a)] != best_q[size_t(b)]) return best_q[size_t(a)] < best_q[size_t(b)];
            return best_v[size_t(a)] < best_v[size_t(b)];
        });
        std::vector<int64_t> keep;
        for (size_t i = 0; i < has.size(); i++)
            if (i == 0 || pc.ids[size_t(has[i])] != pc.ids[size_t(has[i - 1])]) keep.push_back(has[i]);
        has.swap(keep);
    }
#pragma omp parallel
    {
        const int thread = omp_get_thread_num();
#pragma omp for schedule(static)
        for (int64_t i = 0; i < int64_t(has.size()); i++) use(thread, has[size_t(i)], &best_v[size_t(has[size_t(i)])], size_t(1));
    }
}

// ------------------------------------------------------------------ member sets and links
// The member particles of k voids: (id, void) pairs sorted by id, then void; the member count per void; the particles
// read.
struct MemberSet {
    std::vector<uint64_t> ids;
    std::vector<int32_t> voids;
    std::vector<int64_t> n_members;
    int64_t n_particles = 0;
    bool ready = false;
    // where the ids of each range of 2^shift begin
    std::vector<int64_t> first;
    int shift = 0;

    void index() {
        const int64_t n = int64_t(ids.size());
        if (!n) return;
        auto range = [&](int64_t i) { return int64_t((ids[size_t(i)] - ids[0]) >> shift); };
        // (an id is any 64-bit number: a range of 2^63 or more is no int64)
        for (shift = 0; (ids[size_t(n - 1)] - ids[0]) >> shift > uint64_t(2 * n);) shift++;
        first.assign(size_t(range(n - 1)) + 2, n);
        first[0] = 0;
#pragma omp parallel for schedule(static)
        for (int64_t i = 1; i < n; i++)
            for (int64_t b = range(i - 1) + 1; b <= range(i); b++) first[size_t(b)] = i;
    }
    // the entries of an id: [first, last)
    std::pair<int64_t, int64_t> find(uint64_t id) const {
        if (ids.empty() || id < ids.front() || id > ids.back()) return {0, 0};
        const size_t b = size_t((id - ids[0]) >> shift);
        if (!shift) return {first[b], first[b + 1]};
        const auto r = std::equal_range(ids.begin() + first[b], ids.begin() + first[b + 1], id);
        return {r.first - ids.begin(), r.second - ids.begin()};
    }
};

// What one thread gathers in a pass: the members of each sphere counted, and (id, void) pairs, as one packed key where
// the id fits 32 bits.
struct alignas(128) Gathered {      // (threads write theirs side by side)
    std::vector<int64_t> n;
    std::vector<uint64_t> keys;
    std::vector<std::pair<uint64_t, int32_t>> wide;
    void add(uint64_t id, int32_t v) {
        if (id < (uint64_t(1) << 32)) keys.push_back((id << 32) | uint64_t(uint32_t(v)));
        else wide.emplace_back(id, v);
    }
};

// Every thread's pairs as one member set of k voids
MemberSet member_set(std::vector<Gathered>& own, size_t k, int64_t n_particles) {
    std::vector<std::vector<uint64_t>> keys;
    std::vector<std::vector<std::pair<uint64_t, int32_t>>> wide;
    for (Gathered& g : own) keys.push_back(std::move(g.keys)), wide.push_back(std::move(g.wide));
    std::vector<uint64_t> key;
    std::vector<std::pair<uint64_t, int32_t>> pair;
    sort_parts(keys, key, [](uint64_t x) { return x >> 32; });
    sort_parts(wide, pair, [](const std::pair<uint64_t, int32_t>& x) { return x.first; });
    MemberSet m;
    m.n_particles = n_particles;
    m.n_members.assign(k, 0);
    const int64_t nk = int64_t(key.size()), nw = int64_t(pair.size());     // (every wide id is above every packed one)
    m.ids.resize(size_t(nk + nw));
    m.voids.resize(size_t(nk + nw));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < nk + nw; i++) {
        m.ids[size_t(i)] = i < nk ? key[size_t(i)] >> 32 : pair[size_t(i - nk)].first;
        m.voids[size_t(i)] = i < nk ? int32_t(key[size_t(i)] & 0xFFFFFFFFu) : pair[size_t(i - nk)].second;
    }
    for (int32_t v : m.voids) m.n_members[size_t(v)]++;
    m.index();
    m.ready = true;
    return m;
}

// Shared member counts between k_a progenitors and k_b descendants (sparse, keys prog * k_b + desc ascending).
struct Link {
    std::vector<int64_t> prog, desc, count;
    std::vector<int64_t> n_prog_members, n_desc_members;
    int64_t n_desc_sample = -1;
    int64_t n_followed() const {
        const int64_t k_b = int64_t(n_desc_members.size());
        return n_desc_sample < 0 ? k_b : std::min(n_desc_sample, k_b);
    }
};

// A progenitor set's running counts against the pool: dense (per thread or shared) or sparse.
struct LinkAcc {
    int64_t k_a = 0, k_b = 0;
    bool per_thread = false, dense = false;
    std::vector<std::vector<int64_t>> td;                       // per thread, dense
    std::vector<int64_t> shared;                                // dense, atomic adds
    std::vector<std::unordered_map<int64_t, int64_t>> tm;       // per thread, sparse
    LinkAcc(int64_t ka, int64_t kb, int nt) : k_a(ka), k_b(kb) {
        const int64_t cells = ka * kb;
        if (cells <= kThreadDenseMax) {
            per_thread = dense = true;
            td.assign(size_t(nt), std::vector<int64_t>(size_t(cells), 0));
        } else if (cells <= kDenseMax) {
            dense = true;
            shared.assign(size_t(cells), 0);
        } else {
            tm.resize(size_t(nt));
        }
    }
    // one particle in progenitor a and in each of the descendants in[0..n)
    void add(int t, int64_t a, const int32_t* in, size_t n) {
        if (per_thread) {
            int64_t* const row = &td[size_t(t)][size_t(a * k_b)];
            for (size_t i = 0; i < n; i++) row[in[i]]++;
        } else if (dense) {
            int64_t* const row = &shared[size_t(a * k_b)];
            for (size_t i = 0; i < n; i++) {
#pragma omp atomic
                row[in[i]]++;
            }
        } else {
            for (size_t i = 0; i < n; i++) tm[size_t(t)][a * k_b + int64_t(in[i])]++;
        }
    }
    void finish(Link& lk) {
        std::vector<int64_t> keys, counts;
        if (dense) {
            std::vector<int64_t>& d = per_thread ? td[0] : shared;
            if (per_thread)
                for (size_t t = 1; t < td.size(); t++)
                    for (size_t i = 0; i < d.size(); i++) d[i] += td[t][i];
            for (size_t i = 0; i < d.size(); i++)
                if (d[i]) {
                    keys.push_back(int64_t(i));
                    counts.push_back(d[i]);
                }
        } else {
            std::unordered_map<int64_t, int64_t> all;
            for (auto& m : tm)
                for (const auto& [k, c] : m) all[k] += c;
            std::vector<std::pair<int64_t, int64_t>> kv(all.begin(), all.end());
            std::sort(kv.begin(), kv.end());
            for (const auto& [k, c] : kv) {
                keys.push_back(k);
                counts.push_back(c);
            }
        }
        lk.prog.resize(keys.size());
        lk.desc.resize(keys.size());
        for (size_t i = 0; i < keys.size(); i++) {
            lk.prog[i] = keys[i] / k_b;
            lk.desc[i] = keys[i] % k_b;
        }
        lk.count = counts;
    }
};

// One pass over a snapshot's particles with spheres 's': the members of every sphere (keep_from..: the pairs of
// spheres below 'keep_below' kept as a member set) and the links of every progenitor set of 'progs' to the spheres.
struct PassResult {
    std::vector<Link> links;
    MemberSet kept;
    int64_t n_particles = 0, n_pairs = 0;
};

PassResult particle_pass(const ParticleFile& pf, const Spheres& s, bool exclusive, int64_t n_s,
                         const std::vector<const MemberSet*>& progs, bool keep, int64_t keep_below, int64_t chunk) {
    const SphereCells sc(s);
    const int64_t k = int64_t(s.size());
    const int nt = omp_get_max_threads();
    std::vector<LinkAcc> accs;
    for (const MemberSet* a : progs) accs.emplace_back(int64_t(a->n_members.size()), k, nt);
    std::vector<Gathered> own(static_cast<size_t>(nt));
    PassResult res;
    ParticleChunk pc;
    for (int64_t lo = 0; lo < pf.n; lo += chunk) {
        const int64_t cnt = std::min(chunk, pf.n - lo);
        pf.read(lo, cnt, pc);
        res.n_particles += cnt;
        chunk_members(pc, s, sc, exclusive, n_s, [&](int thread, int64_t p, const int32_t* in, size_t n) {
            Gathered& g = own[size_t(thread)];
            if (g.n.empty()) g.n.assign(size_t(k), 0);
            const uint64_t id = pc.ids[size_t(p)];
            for (size_t i = 0; i < n; i++) g.n[size_t(in[i])]++;
            if (keep)
                for (size_t i = 0; i < n; i++)
                    if (in[i] < keep_below) g.add(id, in[i]);
            for (size_t j = 0; j < progs.size(); j++) {
                const auto [a, b] = progs[j]->find(id);
                for (int64_t e = a; e < b; e++) accs[j].add(thread, int64_t(progs[j]->voids[size_t(e)]), in, n);
            }
        });
    }
    std::vector<int64_t> n_desc(size_t(k), 0);
    for (const Gathered& g : own)
        for (size_t v = 0; v < g.n.size(); v++) n_desc[v] += g.n[v], res.n_pairs += g.n[v];
    for (size_t j = 0; j < progs.size(); j++) {
        Link lk;
        accs[j].finish(lk);
        lk.n_prog_members = progs[j]->n_members;
        lk.n_desc_members = n_desc;
        lk.n_desc_sample = n_s;
        res.links.push_back(std::move(lk));
    }
    if (keep) res.kept = member_set(own, size_t(std::min(keep_below, k)), res.n_particles);
    return res;
}

// ------------------------------------------------------------------ classes
struct Fate {
    std::vector<int64_t> cls, desc, n_split, n_main;
    std::vector<uint8_t> in_sample;
    std::vector<double> f_desc, f_max, f_second, f_sample;
};

// Over the entries 'use' of the link: per progenitor the descendant with the largest fraction (the lower index on a
// tie; -1 if none), that fraction and the second largest
void top_two(const Link& lk, const std::vector<double>& f, const std::vector<uint8_t>& use, int64_t k_a,
             std::vector<int64_t>& best, std::vector<double>& f_max, std::vector<double>& f_second) {
    best.assign(size_t(k_a), -1);
    f_max.assign(size_t(k_a), 0.0);
    f_second.assign(size_t(k_a), 0.0);
    std::vector<uint8_t> seen(size_t(k_a), 0), has2(size_t(k_a), 0);
    for (size_t i = 0; i < f.size(); i++) {
        if (!use[i]) continue;
        const size_t p = size_t(lk.prog[i]);
        if (!seen[p]) {
            seen[p] = 1;
            best[p] = lk.desc[i];
            f_max[p] = f[i];
        } else if (f[i] > f_max[p]) {
            f_second[p] = f_max[p];
            has2[p] = 1;
            best[p] = lk.desc[i];
            f_max[p] = f[i];
        } else if (!has2[p] || f[i] > f_second[p]) {
            f_second[p] = f[i];
            has2[p] = 1;
        }
    }
}

// What became of each progenitor of a link: its main descendant (a followed void where one took kSurviveFrac of its
// members, else the one with the largest share) and its class
Fate classify(const Link& lk) {
    const int64_t k_a = int64_t(lk.n_prog_members.size());
    const int64_t k_s = lk.n_followed();
    const size_t ne = lk.count.size();
    std::vector<double> f(ne, 0.0);
    for (size_t i = 0; i < ne; i++) {
        const double nm = double(lk.n_prog_members[size_t(lk.prog[i])]);
        if (nm > 0) f[i] = double(lk.count[i]) / nm;
    }
    std::vector<uint8_t> all(ne, 1), followed(ne, 0);
    for (size_t i = 0; i < ne; i++) followed[i] = lk.desc[i] < k_s;
    std::vector<int64_t> best, best_s;
    std::vector<double> f_max, f_second, f_sample, unused;
    top_two(lk, f, all, k_a, best, f_max, f_second);
    top_two(lk, f, followed, k_a, best_s, f_sample, unused);
    Fate F;
    F.desc.assign(size_t(k_a), -1);
    F.f_desc.assign(size_t(k_a), 0.0);
    F.n_split.assign(size_t(k_a), 0);
    F.n_main.assign(size_t(k_a), 0);
    F.in_sample.assign(size_t(k_a), 0);
    F.cls.assign(size_t(k_a), kVanish);
    std::vector<int64_t> desc(static_cast<size_t>(k_a));
    for (int64_t p = 0; p < k_a; p++) {
        const bool pick_s = f_sample[size_t(p)] >= kSurviveFrac;
        desc[size_t(p)] = pick_s ? best_s[size_t(p)] : best[size_t(p)];
        F.f_desc[size_t(p)] = pick_s ? f_sample[size_t(p)] : f_max[size_t(p)];
    }
    for (size_t i = 0; i < ne; i++)
        if (f[i] >= kSplitFrac) F.n_split[size_t(lk.prog[i])]++;
    std::vector<int64_t> shared(std::max<size_t>(lk.n_desc_members.size(), 1), 0);
    for (int64_t p = 0; p < k_a; p++)
        if (F.f_desc[size_t(p)] >= kSurviveFrac) shared[size_t(desc[size_t(p)])]++;
    for (int64_t p = 0; p < k_a; p++) {
        const size_t q = size_t(p);
        const bool main = F.f_desc[q] >= kSurviveFrac;
        F.n_main[q] = main ? shared[size_t(desc[q])] : 0;
        F.desc[q] = F.f_desc[q] > 0 ? desc[q] : -1;
        F.in_sample[q] = F.desc[q] >= 0 && F.desc[q] < k_s;
        int64_t c = kVanish;
        if (main) c = kSurvive;
        if (main && F.n_main[q] >= 2) c = kMerge;
        if (!main && F.n_split[q] >= 2) c = kSplit;
        if (main && !F.in_sample[q]) c = kUnresolved;
        F.cls[q] = c;
    }
    F.f_max = f_max;
    F.f_second = f_second;
    F.f_sample = f_sample;
    return F;
}

// Over fates[from..]: whether each progenitor of the first still has a followed main descendant (survive or merge)
// after every interval
std::vector<uint8_t> chain_survival(const std::vector<Fate>& fates, size_t from) {
    const size_t k = fates[from].cls.size();
    std::vector<uint8_t> alive(k, 1);
    std::vector<int64_t> cur(k);
    std::iota(cur.begin(), cur.end(), 0);
    for (size_t i = from; i < fates.size(); i++) {
        const Fate& F = fates[i];
        for (size_t p = 0; p < k; p++) {
            const size_t c = size_t(cur[p]);
            const bool ok = (F.cls[c] == kSurvive || F.cls[c] == kMerge) && F.in_sample[c];
            alive[p] = alive[p] && ok;
            cur[p] = alive[p] ? F.desc[c] : 0;
        }
    }
    return alive;
}

// ------------------------------------------------------------------ one snapshot's voids
struct Snap {
    OutputInput in;
    std::string combined, catalogue;
    std::vector<int64_t> stamp;              // the combined file's (size, mtime_ns)
    int64_t n_grid = 0, n_particles = 0;
    double cell = 0, box = 0, sigma_cells = 0, redshift = std::nan("");
    std::vector<int64_t> rows, pool_rows;    // followed rows (sorted), then the pool: followed first, then the rest
    Spheres followed, pool;
    std::vector<double> r_v_mpc, delta_c, pos_mpc;    // of the followed voids
    MemberSet members;                        // the followed voids' members, when held
};

std::string snap_label(const Snap& s) { return s.in.snap.empty() ? s.in.root : s.in.snap; }

// The snapshot's voids: the followed sample (distinct, well resolved, with a crossing R_v), the descendant pool
// (radius min(R_v, R_eff), capped at kFateMaxSigma smoothing lengths) and their spheres
void set_voids(Snap& s, const VoidCatalogue& cat) {
    s.n_grid = cat.frame.n;
    s.cell = cat.frame.cell_mpc;
    s.box = cat.frame.box_mpc();
    s.sigma_cells = cat.settings.sigma_cells;
    const double cap = kFateMaxSigma * std::max(s.sigma_cells, 1.0);
    s.rows = distinct_rows(cat);
    // the pool: the followed rows first (their R_v), then every other row with a usable claim, ascending
    const float fcell = float(s.cell);
    std::vector<uint8_t> in_sample(cat.size(), 0);
    for (int64_t r : s.rows) in_sample[size_t(r)] = 1;
    s.pool_rows = s.rows;
    std::vector<double> radii;
    for (int64_t r : s.rows) radii.push_back(cat.r_v_cells[size_t(r)]);
    for (size_t i = 0; i < cat.size(); i++) {
        if (in_sample[i]) continue;
        const double re = s.cell ? double(cat.r_eff_mpc[i] / fcell) : std::nan("");
        const double rvc = cat.r_v_cells[i];
        const double claim = std::isnan(rvc) ? re : std::isnan(re) ? rvc : std::min(rvc, re);   // np.fmin
        if (std::isfinite(claim) && claim > 0) {
            s.pool_rows.push_back(int64_t(i));
            radii.push_back(claim);
        }
    }
    const double n = double(s.n_grid);
    s.pool = Spheres{};
    s.followed = Spheres{};
    for (size_t t = 0; t < s.pool_rows.size(); t++) {
        const size_t r = size_t(s.pool_rows[t]);
        std::array<double, 3> c;
        for (int a = 0; a < 3; a++) c[size_t(a)] = np_mod1((double(cat.coords[r][size_t(a)]) + 0.5) / n);
        const double rad = std::min(radii[t], cap) / n;
        s.pool.c.push_back(c);
        s.pool.r.push_back(rad);
        if (t < s.rows.size()) {
            s.followed.c.push_back(c);
            s.followed.r.push_back(rad);
        }
    }
    s.r_v_mpc.clear();
    s.delta_c.clear();
    s.pos_mpc.clear();
    for (int64_t r : s.rows) {
        s.r_v_mpc.push_back(cat.r_v_cells[size_t(r)] * s.cell);
        s.delta_c.push_back(double(cat.delta_values[size_t(r)]));
        for (int a = 0; a < 3; a++) s.pos_mpc.push_back((double(cat.coords[size_t(r)][size_t(a)]) + 0.5) * s.cell);
    }
}

// ------------------------------------------------------------------ the link cache
std::string link_tag(const std::string& method, const std::string& prefix) {
    // '' for PS-DTFE's default grids, else '_<method>' or '_<prefix>'
    std::string p = prefix;
    while (!p.empty() && p.back() == '.') p.pop_back();
    const std::string g = (method == "ps" && (p.empty() || p == "ps_output")) || (method == "dtfe" && p == "output")
                              ? method : (p.empty() ? method : p);
    return g == "ps" ? "" : "_" + g;
}

std::string cache_path(const std::string& dir, const Snap& a, const Snap& b, const std::string& tag, bool exclusive) {
    const std::string key = a.combined + "|" + b.combined + "|" + a.in.root + "|" + b.in.root;
    char hx[20];
    std::snprintf(hx, sizeof hx, "%016zx", std::hash<std::string>{}(key));
    const std::string sim = b.in.sim.empty() ? "out" : b.in.sim;
    return (fs::path(dir) / (sim + tag + "_" + (b.in.method.empty() ? std::string("grid") : b.in.method) + "_fate" +
                             (exclusive ? "_excl" : "") + "_" + snap_label(a) + "_" + snap_label(b) + "_" + hx + ".h5"))
        .generic_string();
}

std::vector<double> flat(const Spheres& s) {
    std::vector<double> out;
    for (size_t i = 0; i < s.size(); i++) {
        out.insert(out.end(), s.c[i].begin(), s.c[i].end());
        out.push_back(s.r[i]);
    }
    return out;
}

bool read_cached(const std::string& path, const Snap& a, const Snap& b, bool exclusive, Link& lk, std::string& why) {
    if (!fs::is_regular_file(path)) return false;
    try {
        TableReader t(path);
        if (t.attr_str("format") != kLinkFormat) return why = "another format", false;
        if (bool(t.attr_i64("exclusive")) != exclusive) return why = "other members", false;
        if (t.attr_i64("n_desc_sample") != int64_t(b.rows.size())) return why = "other followed voids", false;
        if (t.i64("prog_stamp") != a.stamp || t.i64("desc_stamp") != b.stamp)
            return why = "the particle files changed", false;
        if (t.f64("prog_spheres") != flat(a.followed) || t.f64("desc_spheres") != flat(b.pool))
            return why = "made for other voids than today's catalogues", false;
        lk.prog = t.i64("prog");
        lk.desc = t.i64("desc");
        lk.count = t.i64("count");
        lk.n_prog_members = t.i64("n_prog_members");
        lk.n_desc_members = t.i64("n_desc_members");
        lk.n_desc_sample = t.attr_i64("n_desc_sample");
        return true;
    } catch (const std::exception& e) {
        why = std::string("unreadable (") + e.what() + ")";
        return false;
    }
}

void write_cached(const std::string& path, const Snap& a, const Snap& b, bool exclusive, const Link& lk) {
    try {
        fs::create_directories(fs::path(path).parent_path());
        TableWriter t(path);
        t.attr("format", kLinkFormat);
        t.attr("exclusive", exclusive);
        t.attr("n_desc_sample", lk.n_desc_sample);
        t.attr("prog_particles", a.combined);
        t.attr("desc_particles", b.combined);
        t.i64("prog_stamp", a.stamp);
        t.i64("desc_stamp", b.stamp);
        t.f64("prog_spheres", flat(a.followed), {hsize_t(a.followed.size()), 4});
        t.f64("desc_spheres", flat(b.pool), {hsize_t(b.pool.size()), 4});
        t.i64("prog", lk.prog);
        t.i64("desc", lk.desc);
        t.i64("count", lk.count);
        t.i64("n_prog_members", lk.n_prog_members);
        t.i64("n_desc_members", lk.n_desc_members);
        t.close();
    } catch (const std::exception& e) {
        say(std::string("lamina fate: the link cache ") + path + " was not written (" + e.what() + ")");
    }
}

// ------------------------------------------------------------------ the table
void write_link(TableWriter& tw, const std::string& pre, const Link& lk) {
    tw.i64(pre + "prog", lk.prog);
    tw.i64(pre + "desc", lk.desc);
    tw.i64(pre + "count", lk.count);
    tw.i64(pre + "n_prog_members", lk.n_prog_members);
    tw.i64(pre + "n_desc_members", lk.n_desc_members);
    tw.attr(pre + "n_desc_sample", lk.n_followed());
}

std::vector<int64_t> class_counts(const Fate& F) {
    std::vector<int64_t> c(kClasses.size(), 0);
    for (int64_t x : F.cls) c[size_t(x)]++;
    return c;
}

void write_fate(TableWriter& tw, const std::string& pre, const Fate& F, const Link& lk, const Snap& a, const Snap& b) {
    tw.i64(pre + "cls", F.cls);
    tw.i64(pre + "desc", F.desc);
    tw.u8(pre + "in_sample", F.in_sample);
    tw.f64(pre + "f_desc", F.f_desc);
    tw.f64(pre + "f_max", F.f_max);
    tw.f64(pre + "f_second", F.f_second);
    tw.f64(pre + "f_sample", F.f_sample);
    tw.i64(pre + "n_split", F.n_split);
    tw.i64(pre + "n_main", F.n_main);
    tw.i64(pre + "class_counts", class_counts(F));
    // the census line's numbers: the vanished voids' median largest share still in one void (NaN: none vanished), how
    // many of them have no member in any void, and the surviving fraction (survive or merge; NaN without voids)
    {
        std::vector<double> vf;
        int64_t none = 0, alive = 0;
        for (size_t p = 0; p < F.cls.size(); p++) {
            if (F.cls[p] == kVanish) {
                vf.push_back(F.f_max[p]);
                none += F.f_max[p] == 0.0;
            }
            alive += F.cls[p] == kSurvive || F.cls[p] == kMerge;
        }
        tw.attr(pre + "vanish_f_max_median", vf.empty() ? std::nan("") : np_median(vf));
        tw.attr(pre + "vanish_no_member", none);
        tw.attr(pre + "survive_fraction",
                F.cls.empty() ? std::nan("") : double(alive) / double(F.cls.size()));
    }
    // the descendant's catalogue row (-1: none) and whether it is followed (-1: none), as the fate table lists them
    std::vector<int64_t> drow, din;
    for (size_t p = 0; p < F.desc.size(); p++) {
        drow.push_back(F.desc[p] >= 0 ? b.pool_rows[size_t(F.desc[p])] : -1);
        din.push_back(F.desc[p] >= 0 ? int64_t(F.in_sample[p]) : -1);
    }
    tw.i64(pre + "desc_row", drow);
    tw.i64(pre + "desc_in_sample", din);
    // the mean density contrast inside each membership sphere: members / (N x 4/3 pi R^3) - 1
    std::vector<double> enc;
    for (size_t p = 0; p < a.rows.size(); p++) {
        const double vol = 4.0 / 3.0 * kPi * std::pow(a.followed.r[p], 3.0);
        enc.push_back(a.n_particles ? double(lk.n_prog_members[p]) / (double(a.n_particles) * vol) - 1.0 : std::nan(""));
    }
    tw.f64(pre + "enclosed_delta", enc);
}

// what a person asks for
struct Options {
    std::vector<std::string> paths;
    std::string out, estimator, link_cache, ref_snap;
    double box_mpc = 0;
    int64_t chunk = 8'000'000;
    int threads = 0;
    bool exclusive = false, relink = false, no_cache = false;
    CatalogueOptions cat;
    InputOverrides ov;
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina fate <output> <output> [<output> ...] -o <table.h5> [options]\n\n"
        "What becomes of each distinct resolved void from one snapshot to the next, by the particles inside its R_v: it "
        "survives, merges, splits, vanishes or is unresolved. The outputs are in time order, each beside its "
        "combined_NNN.hdf5. The links between two snapshots are kept and reused.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("ref-snap", po::value(&o.ref_snap), "SNAP: also link this one of the outputs directly to the last")
        ("exclusive", po::bool_switch(&o.exclusive), "give a particle in several voids to the nearest centre, in units of R_v")
        ("link-cache", po::value(&o.link_cache), "DIR: where the links are cached (default <cache>/fate)")
        ("relink", po::bool_switch(&o.relink), "make every link from the particles (the cache is rewritten)")
        ("no-link-cache", po::bool_switch(&o.no_cache), "neither read nor write cached links")
        ("chunk", po::value(&o.chunk), "particles read at a time (default 8000000)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    add_catalogue_options(opts, o.cat, o.ov, o.estimator, o.box_mpc);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.out.empty() || o.paths.size() < 2) return "give two or more outputs in time order and -o <table.h5> ('lamina fate --help')";
    if (o.chunk < 1) return "--chunk must be positive";
    if (o.cat.sparse)
        return "no --sparse: it follows the simulation's own particles, in spheres of R_v that the distinct voids of a sparse sample share";
    if (o.cat.smooth_mpc > 0 && o.cat.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    return "";
}

// one output with its particle file and its voids; why it is left out when it has not both
std::string read_snapshot(const Options& o, const std::string& path, Snap& s) {
    try {
        s.in = find_output(path, o.ov);
    } catch (const std::exception& e) {
        throw Refused(e.what());
    }
    if (s.in.kind != "grids" || s.in.dim != 3 || !s.in.frame.periodic)
        throw Refused(s.in.root + ": the fate needs a periodic 3D box of grids");
    const fs::path dir = fs::path(s.in.root).parent_path();
    if (s.in.snap.empty() && dir.filename().generic_string().rfind("snapdir_", 0) == 0) {   // a folder without its header
        s.in.snap = dir.filename().generic_string().substr(8);
        if (s.in.sim.empty()) s.in.sim = dir.parent_path().filename().generic_string();
    }
    s.combined = (dir / (s.in.snap.empty() ? std::string("combined.hdf5")
                                           : "combined_" + s.in.snap + ".hdf5")).generic_string();
    if (!fs::is_regular_file(s.combined)) return "no merged particle file " + s.combined + " ('lamina merge' makes it)";
    const FileStamp st = file_stamp(s.combined);
    s.stamp = {st.size, st.mtime_ns};
    try {
        const ParticleFile pf(s.combined);
        s.n_particles = pf.n;
    } catch (const std::exception& e) {
        return s.combined + " unreadable (" + e.what() + ")";
    }
    CatalogueResult cr;
    try {
        cr = catalogue_for(s.in, o.cat, "lamina fate", say);
    } catch (const CatalogueRefused& e) {
        return e.what();
    }
    s.catalogue = cr.file;
    s.redshift = s.in.redshift;
    set_voids(s, cr.cat);
    return "";
}

// what is wrong with the snapshots' order in time; "" when nothing is
std::string order_problem(const std::vector<Snap>& snaps) {
    for (size_t i = 1; i < snaps.size(); i++)
        if (snap_number(snaps[i].in.snap) >= 0 && snap_number(snaps[i - 1].in.snap) >= 0 &&
            snap_number(snaps[i].in.snap) <= snap_number(snaps[i - 1].in.snap))
            return "the outputs must come in time order (snapshot " + snaps[i - 1].in.snap + " before " + snaps[i].in.snap + ")";
    return "";
}

// the followed members of a snapshot, from its own pass over the followed spheres when not held
const MemberSet& members_of(Snap& s, const Options& o) {
    if (!s.members.ready) {
        const ParticleFile pf(s.combined);
        const double t0 = omp_get_wtime();
        PassResult r = particle_pass(pf, s.followed, o.exclusive, int64_t(s.rows.size()), {}, true,
                                     int64_t(s.rows.size()), o.chunk);
        s.members = std::move(r.kept);
        say("lamina fate:   snapshot " + snap_label(s) + ": " + std::to_string(s.rows.size()) + " followed voids, " +
            std::to_string(s.members.ids.size()) + " member particles read in " + fmt_g(omp_get_wtime() - t0, 3) + " s");
    }
    return s.members;
}

// links from some snapshots to one, each with where it came from ("cache" or "particles")
struct Found {
    std::vector<Link> links;
    std::vector<std::string> from;
};

// The links of the snapshots 'progs' to snaps[ib], out of the cache or from one pass over its particles; with 'hold' its
// own followed members are kept for the next interval.
Found link_to(const Options& o, std::vector<Snap>& snaps, const std::vector<size_t>& progs, size_t ib, bool hold, const std::string& tag) {
    Snap& b = snaps[ib];
    Found f;
    f.links.resize(progs.size());
    f.from.assign(progs.size(), "cache");
    std::vector<size_t> todo;
    for (size_t j = 0; j < progs.size(); j++) {
        const Snap& p = snaps[progs[j]];
        const std::string cp = cache_path(o.link_cache, p, b, tag, o.exclusive);
        std::string why;
        if (!o.no_cache && !o.relink && read_cached(cp, p, b, o.exclusive, f.links[j], why)) {
            say("lamina fate:   link " + snap_label(p) + " -> " + snap_label(b) + ": " + cp + " (cached)");
        } else {
            if (!why.empty()) say("lamina fate:   cached " + cp + ": " + why + ": relinking");
            todo.push_back(j);
            f.from[j] = "particles";
        }
    }
    if (todo.empty()) return f;
    std::vector<const MemberSet*> pm;
    for (size_t j : todo) pm.push_back(&members_of(snaps[progs[j]], o));
    const bool keep = hold && !b.members.ready;
    const ParticleFile pf(b.combined);
    const double t0 = omp_get_wtime();
    PassResult r = particle_pass(pf, b.pool, o.exclusive, int64_t(b.rows.size()), pm, keep,
                                 int64_t(b.rows.size()), o.chunk);
    say("lamina fate:   snapshot " + snap_label(b) + ": " + std::to_string(b.rows.size()) + " followed voids of " +
        std::to_string(b.pool_rows.size()) + " in the pool streamed against " + std::to_string(pm.size()) +
        " progenitor set(s) in " + fmt_g(omp_get_wtime() - t0, 3) + " s (" + std::to_string(r.n_pairs) +
        " member pairs)");
    if (keep) b.members = std::move(r.kept);
    for (size_t t = 0; t < todo.size(); t++) {
        f.links[todo[t]] = std::move(r.links[t]);
        if (!o.no_cache) write_cached(cache_path(o.link_cache, snaps[progs[todo[t]]], b, tag, o.exclusive),
                                      snaps[progs[todo[t]]], b, o.exclusive, f.links[todo[t]]);
    }
    return f;
}

// every interval's link and fates, and with --ref-snap those of that snapshot to the last
struct Linked {
    std::vector<Link> links;
    std::vector<Fate> fates;
    std::vector<std::string> from;
    Link direct;
    Fate direct_fate;
    std::string direct_from;
};

Linked link_all(const Options& o, std::vector<Snap>& snaps, size_t ref, const std::string& tag) {
    Linked out;
    const bool direct_wanted = ref + 1 < snaps.size();
    for (size_t i = 0; i + 1 < snaps.size(); i++) {
        Snap &a = snaps[i], &b = snaps[i + 1];
        const bool last = i + 2 == snaps.size();
        std::vector<size_t> progs{i};
        if (last && direct_wanted && ref != i) progs.push_back(ref);
        const Found f = link_to(o, snaps, progs, i + 1, !last, tag);
        const Fate F = classify(f.links[0]);
        const std::vector<int64_t> cc = class_counts(F);
        std::string line;
        for (size_t c = 0; c < kClasses.size(); c++) line += "  " + kClasses[c] + " " + std::to_string(cc[c]);
        say("lamina fate: " + snap_label(a) + " -> " + snap_label(b) + ": " + std::to_string(a.rows.size()) +
            " voids:" + line);
        out.links.push_back(f.links[0]);
        out.fates.push_back(F);
        out.from.push_back(f.from[0]);
        if (last && direct_wanted) {
            out.direct = f.links.back();
            out.direct_fate = f.links.size() > 1 ? classify(f.links.back()) : F;
            out.direct_from = f.from.back();
        }
        // the members a later link needs: the reference snapshot's, and this interval's descendant's
        if (i != ref) a.members = MemberSet();
        if (last) b.members = MemberSet();
    }
    return out;
}

void write_run(TableWriter& tw, const Options& o, const std::vector<Snap>& snaps, const std::string& tag,
               const std::vector<std::string>& left_out) {
    tw.attr("format", "lamina-void-fate-1");
    tw.attr_strings("classes", kClasses);
    tw.attr("survive_frac", kSurviveFrac);
    tw.attr("split_frac", kSplitFrac);
    tw.attr("fate_max_sigma", kFateMaxSigma);
    tw.attr("exclusive", o.exclusive);
    tw.attr("link_tag", tag);
    tw.attr("sim", snaps.back().in.sim);
    tw.attr("method", snaps.back().in.method);
    tw.attr("prefix", snaps.back().in.prefix);
    tw.attr("rules", o.cat.python ? "python" : "default");
    tw.attr("gate", void_gate(o.cat));
    tw.attr("n_snaps", int64_t(snaps.size()));
    tw.attr("n_intervals", int64_t(snaps.size() - 1));
    tw.attr_strings("left_out", left_out);
}

void write_snapshots(TableWriter& tw, const std::vector<Snap>& snaps) {
    std::vector<std::string> labels;
    std::vector<int64_t> snap_numbers;
    std::vector<double> z;
    for (size_t j = 0; j < snaps.size(); j++) {
        const Snap& s = snaps[j];
        const std::string pre = "snap" + std::to_string(j) + "_";
        labels.push_back(snap_label(s));
        snap_numbers.push_back(snap_number(s.in.snap));
        z.push_back(s.redshift);
        tw.attr(pre + "output", s.in.root);
        tw.attr(pre + "catalogue", s.catalogue);
        tw.attr(pre + "particles", s.combined);
        tw.attr(pre + "n_grid", s.n_grid);
        tw.attr(pre + "cell_mpc", s.cell);
        tw.attr(pre + "box_mpc", s.box);
        tw.attr(pre + "sigma_cells", s.sigma_cells);
        tw.attr(pre + "sigma_mpc", std::max(s.sigma_cells, 1.0) * s.cell);
        tw.attr(pre + "n_particles", s.n_particles);
        tw.i64(pre + "rows", s.rows);
        tw.i64(pre + "pool_rows", s.pool_rows);
        tw.f64(pre + "radii", s.followed.r);
        tw.f64(pre + "pool_radii", s.pool.r);
        tw.f64(pre + "r_v_mpc", s.r_v_mpc);
        tw.f64(pre + "delta_c", s.delta_c);
        tw.f64(pre + "pos_mpc", s.pos_mpc, {hsize_t(s.rows.size()), 3});
    }
    tw.strings("snap_labels", labels);
    tw.i64("snaps", snap_numbers);
    tw.f64("redshift", z);
}

void write_intervals(TableWriter& tw, const std::vector<Snap>& snaps, const Linked& l) {
    for (size_t i = 0; i < l.links.size(); i++) {
        const std::string pre = "int" + std::to_string(i) + "_";
        tw.attr(pre + "a", int64_t(i));
        tw.attr(pre + "b", int64_t(i + 1));
        tw.attr(pre + "link_from", l.from[i]);
        write_link(tw, pre + "link_", l.links[i]);
        write_fate(tw, pre, l.fates[i], l.links[i], snaps[i], snaps[i + 1]);
    }
}

// the fractions of each class in bins of x (np.digitize's); a bin's fraction 0 when it is empty
void write_census(TableWriter& tw, const std::string& name, const std::vector<double>& x, const std::vector<int64_t>& cls,
                  const std::vector<double>& edges) {
    const size_t nb = edges.size() - 1, nc = kClasses.size();
    std::vector<double> n(nb, 0.0), frac(nc * nb, 0.0);
    for (size_t j = 0; j < x.size(); j++) {
        if (!std::isfinite(x[j])) continue;
        const auto b = std::upper_bound(edges.begin(), edges.end(), x[j]) - edges.begin() - 1;
        if (b < 0 || size_t(b) >= nb) continue;
        n[size_t(b)] += 1;
        frac[size_t(cls[j]) * nb + size_t(b)] += 1;
    }
    for (size_t c = 0; c < nc; c++)
        for (size_t b = 0; b < nb; b++) frac[c * nb + b] = n[b] > 0 ? frac[c * nb + b] / n[b] : 0.0;
    tw.f64("census_" + name + "_edges", edges);
    tw.f64("census_" + name + "_n", n);
    tw.f64("census_" + name + "_frac", frac, {hsize_t(nc), hsize_t(nb)});
}

// The census figure's class fractions over every interval's progenitors, in 7 bins of R_v / sigma (snapshot 0's smoothing
// length; log-spaced from max(min, 1e-3) to 1.0001 max) and of the smoothed central delta (linear, min to just above max).
void write_censuses(TableWriter& tw, const std::vector<Snap>& snaps, const std::vector<Fate>& fates) {
    const double sig = std::max(snaps[0].sigma_cells, 1.0) * snaps[0].cell;
    std::vector<double> rv, dc;
    std::vector<int64_t> cls;
    for (size_t i = 0; i < fates.size(); i++) {
        for (double r : snaps[i].r_v_mpc) rv.push_back(r / sig);
        dc.insert(dc.end(), snaps[i].delta_c.begin(), snaps[i].delta_c.end());
        cls.insert(cls.end(), fates[i].cls.begin(), fates[i].cls.end());
    }
    auto finite_range = [](const std::vector<double>& v, double& lo, double& hi) {
        lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (double x : v)
            if (!std::isnan(x)) lo = std::min(lo, x), hi = std::max(hi, x);
        return lo <= hi;
    };
    double lo, hi;
    const std::vector<double> none{0.0, 1.0};
    write_census(tw, "rv", rv, cls,
                 !rv.empty() && finite_range(rv, lo, hi) ? theory::geomspace(std::max(lo, 1e-3), hi * 1.0001, 8) : none);
    write_census(tw, "dc", dc, cls, !dc.empty() && finite_range(dc, lo, hi) ? np_linspace(lo, hi * (1 - 1e-9) + 1e-9, 8) : none);
    tw.attr("census_sigma_mpc", sig);
}

// how many of each snapshot's voids live to the end
void write_chains(TableWriter& tw, const std::vector<Fate>& fates) {
    std::vector<int64_t> chain_snap, chain_n;
    std::vector<double> chain_frac;
    for (size_t i = 0; i < fates.size(); i++) {
        const std::vector<uint8_t> alive = chain_survival(fates, i);
        int64_t na = 0;
        for (uint8_t x : alive) na += x;
        chain_snap.push_back(int64_t(i));
        chain_frac.push_back(alive.empty() ? std::nan("") : double(na) / double(alive.size()));
        chain_n.push_back(int64_t(alive.size()));
    }
    tw.i64("chain_snap_index", chain_snap);
    tw.f64("chain_frac", chain_frac);
    tw.i64("chain_n", chain_n);
}

int link_and_write(const Options& o) {
    // the snapshots: each with its particle file and catalogue; one without either is left out (said)
    std::vector<Snap> snaps;
    std::vector<std::string> left_out;
    for (const std::string& p : o.paths) {
        Snap s;
        if (const std::string why = read_snapshot(o, p, s); !why.empty()) {
            say("lamina fate: snapshot " + snap_label(s) + " left out: " + why);
            left_out.push_back(snap_label(s));
            continue;
        }
        snaps.push_back(std::move(s));
    }
    if (snaps.size() < 2)
        throw Refused("fewer than two snapshots with a merged particle file and a void catalogue: nothing to link");
    if (const std::string why = order_problem(snaps); !why.empty()) return say("lamina fate: " + why), 2;
    const std::string tag = link_tag(snaps.back().in.method, snaps.back().in.prefix);
    std::string ls;
    for (const Snap& s : snaps) ls += (ls.empty() ? "" : " ") + snap_label(s) + " (" + std::to_string(s.rows.size()) +
                                      " followed of " + std::to_string(s.pool_rows.size()) + ")";
    say("lamina fate: linking " + std::to_string(snaps.size()) + " snapshots: " + ls);
    size_t ref = snaps.size();
    if (!o.ref_snap.empty()) {
        for (size_t i = 0; i < snaps.size(); i++)
            if (snap_number(snaps[i].in.snap) >= 0 && snap_number(snaps[i].in.snap) == snap_number(o.ref_snap)) ref = i;
        if (ref == snaps.size()) say("lamina fate: --ref-snap " + o.ref_snap + " is none of the linked snapshots: no direct link");
    }
    const bool direct_wanted = ref + 1 < snaps.size();
    const Linked l = link_all(o, snaps, ref, tag);

    TableWriter tw(o.out);
    write_run(tw, o, snaps, tag, left_out);
    write_snapshots(tw, snaps);
    write_intervals(tw, snaps, l);
    write_censuses(tw, snaps, l.fates);
    write_chains(tw, l.fates);
    tw.attr("has_direct", direct_wanted);
    if (direct_wanted) {
        tw.attr("direct_a", int64_t(ref));
        tw.attr("direct_b", int64_t(snaps.size() - 1));
        tw.attr("direct_link_from", l.direct_from);
        write_link(tw, "direct_link_", l.direct);
        write_fate(tw, "direct_", l.direct_fate, l.direct, snaps[ref], snaps.back());
    }
    tw.close();
    say("lamina fate: -> " + o.out);
    return 0;
}

}  // namespace

int run_fate(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("paths", po::value(&o.paths)->multitoken());
    po::positional_options_description pos;
    pos.add("paths", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("fate", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) return say("lamina fate: " + why), 2;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());          // the catalogues it builds: their smoothing and Hessian FFTs threaded
    if (o.box_mpc > 0) o.ov.box_mpc = o.box_mpc;
    o.ov.estimator = o.estimator;
    if (o.link_cache.empty()) o.link_cache = (fs::path(cache_root()) / "fate").generic_string();
    h5::quiet();
    try {
        return link_and_write(o);
    } catch (const Refused& e) {
        say(std::string("lamina fate: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
