#include "fof.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>

#include <omp.h>

#include "../base/counting_order.h"

namespace lamina {

namespace {

struct UnionFind {
    std::vector<std::atomic<uint32_t>> p;
    explicit UnionFind(size_t n) : p(n) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n); i++) p[size_t(i)].store(uint32_t(i), std::memory_order_relaxed);
    }
    uint32_t find(uint32_t i) {
        for (;;) {
            uint32_t a = p[i].load(std::memory_order_relaxed);
            if (a == i) return i;
            const uint32_t b = p[a].load(std::memory_order_relaxed);
            if (b == a) return a;
            p[i].compare_exchange_weak(a, b, std::memory_order_relaxed);   // path halving
            i = b;
        }
    }
    void unite(uint32_t a, uint32_t b) {     // the higher root under the lower: the last root is the group's lowest cell
        for (;;) {
            a = find(a);
            b = find(b);
            if (a == b) return;
            if (a < b) std::swap(a, b);
            uint32_t want = a;
            if (p[a].compare_exchange_strong(want, b, std::memory_order_relaxed)) return;
        }
    }
};

}  // namespace

FofGroups fof_groups(const std::vector<float>& x, double box, double link, int64_t min_particles) {
    const int64_t np = int64_t(x.size() / 3);
    if (!(link > 0) || !(link < 0.1 * box)) throw std::runtime_error("the linking length must be positive and below a tenth of the box");
    if (np >= int64_t(4294967295)) throw std::runtime_error("too many particles for the group finder");
    // cells of side <= link / sqrt(3): all particles of a cell are friends; friends lie at most 2 cells apart per axis
    const int64_t nc = int64_t(std::ceil(box * std::sqrt(3.0) / link * (1. + 1e-6)));
    const double inv = double(nc) / box;
    auto cell1 = [&](float v) {
        const int64_t c = int64_t(double(v) * inv);
        return c >= nc ? c - nc : c < 0 ? int64_t(0) : c;
    };

    // the particles in cell order: by x plane first, then each plane on its (y, z) cells; their positions beside them
    // (new T[]: not set to zero by one thread first)
    const std::unique_ptr<uint32_t[]> order(new uint32_t[size_t(np)]);
    std::vector<int64_t> plane;
    counting_order(np, nc, plane, [&](int64_t i) { return cell1(x[size_t(3 * i)]); }, [](int64_t) {},
                   [&](int64_t at, int64_t i) { order[size_t(at)] = uint32_t(i); });
    std::vector<uint64_t> first_of_plane(size_t(nc) + 1, 0);
    // per particle (in order) its (y, z) cell; then the occupied cells
    std::unique_ptr<uint32_t[]> cy(new uint32_t[size_t(np)]), cz(new uint32_t[size_t(np)]);
    std::unique_ptr<float[]> xs(new float[x.size()]);
#pragma omp parallel
    {
        struct Item {
            uint64_t key;       // the cell's z, then the particle
            float x[3];
        };
        std::vector<Item> buf;
        std::vector<uint32_t> at(static_cast<size_t>(nc) + 1), ys;
#pragma omp for schedule(dynamic)
        for (int64_t ix = 0; ix < nc; ix++) {
            const int64_t lo = plane[size_t(ix)], hi = plane[size_t(ix) + 1];
            buf.resize(size_t(hi - lo));
            ys.resize(size_t(hi - lo));
            std::fill(at.begin(), at.end(), 0u);
            for (int64_t t = lo; t < hi; t++) {
                const uint32_t y = uint32_t(cell1(x[3 * size_t(order[size_t(t)]) + 1]));
                ys[size_t(t - lo)] = y;
                at[size_t(y) + 1]++;
            }
            std::partial_sum(at.begin(), at.end(), at.begin());
            for (int64_t t = lo; t < hi; t++) {
                const uint32_t i = order[size_t(t)];
                const float* p = &x[3 * size_t(i)];
                buf[at[ys[size_t(t - lo)]]++] = {uint64_t(cell1(p[2])) << 32 | i, {p[0], p[1], p[2]}};
            }
            uint64_t cells = 0;
            uint32_t b = 0;                             // (at[y] is now the end of row y)
            for (int64_t y = 0; y < nc; y++) {
                const uint32_t e = at[size_t(y)];
                if (b == e) continue;
                std::sort(buf.begin() + b, buf.begin() + e, [](const Item& p, const Item& q) { return p.key < q.key; });
                for (uint32_t t = b; t < e; t++) {
                    const Item& p = buf[t];
                    const size_t to = size_t(lo) + t;
                    order[to] = uint32_t(p.key);
                    cy[to] = uint32_t(y);
                    cz[to] = uint32_t(p.key >> 32);
                    std::copy(p.x, p.x + 3, &xs[3 * to]);
                    cells += t == b || cz[to] != cz[to - 1] ? 1 : 0;
                }
                b = e;
            }
            first_of_plane[size_t(ix) + 1] = cells;
        }
    }
    std::partial_sum(first_of_plane.begin(), first_of_plane.end(), first_of_plane.begin());
    const size_t ncell = size_t(first_of_plane.back());
    std::vector<uint32_t> start(ncell + 1), zc(ncell);        // each occupied cell's first particle and z index
    std::vector<uint32_t> row(size_t(nc) * size_t(nc) + 1);   // the first occupied cell of each (x, y) row
#pragma omp parallel for schedule(dynamic)
    for (int64_t ix = 0; ix < nc; ix++) {
        size_t c = size_t(first_of_plane[size_t(ix)]);
        int64_t t = plane[size_t(ix)];
        const int64_t hi = plane[size_t(ix) + 1];
        for (int64_t iy = 0; iy < nc; iy++) {
            row[size_t(ix * nc + iy)] = uint32_t(c);
            for (; t < hi && int64_t(cy[size_t(t)]) == iy; t++)
                if (t == plane[size_t(ix)] || cy[size_t(t)] != cy[size_t(t) - 1] || cz[size_t(t)] != cz[size_t(t) - 1]) {
                    start[c] = uint32_t(t);
                    zc[c++] = cz[size_t(t)];
                }
        }
    }
    row.back() = uint32_t(ncell);
    start[ncell] = uint32_t(np);
    cy.reset();
    cz.reset();

    // link nearby cells: half of the 124 neighbours, row by row
    const float l2 = float(link * link), fbox = float(box), half = 0.5f * fbox;
    UnionFind uf(ncell);
    auto linked = [&](uint32_t a, uint32_t b) {
        for (uint32_t s = start[a]; s < start[a + 1]; s++) {
            const float* p = &xs[3 * size_t(s)];
            for (uint32_t t = start[b]; t < start[b + 1]; t++) {
                const float* q = &xs[3 * size_t(t)];
                float d2 = 0.f;
                for (int d = 0; d < 3; d++) {
                    float e = std::fabs(p[d] - q[d]);
                    if (e > half) e = fbox - e;
                    d2 += e * e;
                }
                if (d2 <= l2) return true;
            }
        }
        return false;
    };
    // 'up': a cell above a in the tree, or a itself. Inside a halo b hangs under it already, and no root is searched
    auto join = [&](uint32_t a, uint32_t& up, uint32_t b) {
        if (b == up || uf.p[b].load(std::memory_order_relaxed) == up) return;
        const bool few = start[a + 1] - start[a] + start[b + 1] - start[b] <= 3;     // the distances cost less than the roots
        if (few && !linked(a, b)) return;
        up = uf.find(a);
        if (up == uf.find(b) || (!few && !linked(a, b))) return;
        uf.unite(a, b);
        up = uf.find(a);
    };
    // Most cells have no occupied one near them: a bit a cell tells, for the planes at work. A row's bits start with those
    // of z = -2 and -1 and end with those of nc and nc + 1 (the other edge's cells), so 5 bits from bit z on are z - 2 .. z + 2.
    const size_t row_bytes = size_t(nc + 4 + 7) / 8 + 8;
    auto fill_plane = [&](std::vector<uint8_t>& bits, int64_t ix) {
        std::fill(bits.begin(), bits.end(), uint8_t(0));
        for (int64_t iy = 0; iy < nc; iy++) {
            uint8_t* r = &bits[size_t(iy) * row_bytes];
            auto set = [&](size_t at) { r[at >> 3] = uint8_t(r[at >> 3] | 1u << (at & 7)); };
            for (uint32_t c = row[size_t(ix * nc + iy)]; c < row[size_t(ix * nc + iy) + 1]; c++) {
                const int64_t z = zc[c];
                set(size_t(z + 2));
                if (z < 2) set(size_t(z + nc + 2));
                if (z >= nc - 2) set(size_t(z - nc + 2));
            }
        }
    };
    constexpr int64_t kPlanes = 16;       // a thread's planes at a time
#pragma omp parallel
    {
        std::vector<uint8_t> bits[3];
        for (auto& b : bits) b.resize(size_t(nc) * row_bytes);
#pragma omp for schedule(dynamic, 1)
        for (int64_t block = 0; block < (nc + kPlanes - 1) / kPlanes; block++)
            for (int64_t ix = block * kPlanes; ix < std::min(nc, (block + 1) * kPlanes); ix++) {
                for (int dx = ix == block * kPlanes ? 0 : 2; dx <= 2; dx++) fill_plane(bits[(ix + dx) % 3], (ix + dx) % nc);
                for (int64_t iy = 0; iy < nc; iy++) {
                    const uint32_t lo = row[size_t(ix * nc + iy)], hi = row[size_t(ix * nc + iy) + 1];
                    if (lo == hi) continue;
                    // the 12 rows beside this one and after it (half of the neighbours), and their cells from z - 2 on
                    const uint8_t* near[12];
                    uint32_t from[12], first[12], end[12];
                    int nr = 0;
                    for (int dx = 0; dx <= 2; dx++)
                        for (int dy = dx ? -2 : 1; dy <= 2; dy++, nr++) {
                            const int64_t jx = (ix + dx) % nc, jy = (iy + dy + nc) % nc;
                            near[nr] = &bits[(ix + dx) % 3][size_t(jy) * row_bytes];
                            from[nr] = first[nr] = row[size_t(jx * nc + jy)];
                            end[nr] = row[size_t(jx * nc + jy) + 1];
                        }
                    for (uint32_t a = lo; a < hi; a++) {
                        const int64_t z = zc[a];
                        uint32_t up = uf.p[a].load(std::memory_order_relaxed);
                        // its own row: the cells above
                        for (uint32_t b = a + 1; b < hi && zc[b] <= z + 2; b++) join(a, up, b);
                        if (z >= nc - 2)
                            for (uint32_t b = lo; b < hi && zc[b] + nc <= z + 2; b++) join(a, up, b);
                        uint8_t set[12], any = 0;
                        for (int r = 0; r < 12; r++) {
                            const uint8_t* p = near[r] + (z >> 3);
                            set[r] = uint8_t(((uint32_t(p[0]) | uint32_t(p[1]) << 8) >> (z & 7)) & 31);
                            any |= set[r];
                        }
                        if (!any) continue;
                        const bool edge = z < 2 || z >= nc - 2;
                        for (int r = 0; r < 12; r++) {
                            if (!set[r]) continue;
                            if (edge) {
                                for (int64_t k = 0; k < 5; k++)
                                    if (set[r] >> k & 1) {
                                        const uint32_t want = uint32_t((z - 2 + k + nc) % nc);
                                        join(a, up, uint32_t(std::lower_bound(&zc[first[r]], &zc[0] + end[r], want) - &zc[0]));
                                    }
                                continue;
                            }
                            while (int64_t(zc[from[r]]) < z - 2) from[r]++;
                            for (uint32_t b = from[r]; b < end[r] && zc[b] <= z + 2; b++) join(a, up, b);
                        }
                    }
                }
            }
    }

    xs.reset();
    std::vector<uint32_t> root(ncell);
    std::vector<std::atomic<uint32_t>> count(ncell), lowest(ncell);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < int64_t(ncell); c++) {
        root[size_t(c)] = uf.find(uint32_t(c));
        count[size_t(c)].store(0, std::memory_order_relaxed);
        lowest[size_t(c)].store(UINT32_MAX, std::memory_order_relaxed);
    }
    std::vector<uint32_t> big;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < int64_t(ncell); i++) {
            const size_t c = size_t(i), r = root[c];
            count[r].fetch_add(start[c + 1] - start[c], std::memory_order_relaxed);
            const uint32_t first = order[start[c]];             // (a cell's particles ascend)
            uint32_t was = lowest[r].load(std::memory_order_relaxed);
            while (first < was && !lowest[r].compare_exchange_weak(was, first, std::memory_order_relaxed)) {}
        }
        std::vector<uint32_t> mine;
#pragma omp for schedule(static)
        for (int64_t c = 0; c < int64_t(ncell); c++)
            if (int64_t(count[size_t(c)]) >= min_particles && root[size_t(c)] == uint32_t(c)) mine.push_back(uint32_t(c));
#pragma omp critical
        big.insert(big.end(), mine.begin(), mine.end());        // (sorted below)
    }
    std::sort(big.begin(), big.end(), [&](uint32_t a, uint32_t b) {
        return count[a] != count[b] ? count[a] > count[b] : lowest[a] < lowest[b];
    });
    FofGroups g;
    std::vector<int32_t> number(ncell, -1);
    for (size_t k = 0; k < big.size(); k++) {
        number[big[k]] = int32_t(k);
        g.size.push_back(int64_t(count[big[k]]));
    }
    g.group.assign(size_t(np), -1);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < int64_t(ncell); c++)
        for (uint32_t t = start[size_t(c)]; t < start[size_t(c) + 1]; t++) g.group[order[t]] = number[root[size_t(c)]];
    return g;
}

}  // namespace lamina
