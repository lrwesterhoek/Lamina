#include "fof.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include <omp.h>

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

    // the particles in cell order: by x plane first (a counting sort), then each plane sorted on (y, z) cell
    std::vector<uint32_t> order(static_cast<size_t>(np));
    std::vector<int64_t> plane(size_t(nc) + 1, 0);
    for (int64_t i = 0; i < np; i++) plane[size_t(cell1(x[size_t(3 * i)])) + 1]++;
    std::partial_sum(plane.begin(), plane.end(), plane.begin());
    {
        std::vector<int64_t> at(plane.begin(), plane.end() - 1);
        for (int64_t i = 0; i < np; i++) order[size_t(at[size_t(cell1(x[size_t(3 * i)]))]++)] = uint32_t(i);
    }
    std::vector<uint64_t> first_of_plane(size_t(nc) + 1, 0);
    // per particle (in order) its (y, z) cell; then the occupied cells
    std::vector<uint32_t> cy(static_cast<size_t>(np)), cz(static_cast<size_t>(np));
#pragma omp parallel
    {
        std::vector<std::pair<uint64_t, uint32_t>> buf;
#pragma omp for schedule(dynamic)
        for (int64_t ix = 0; ix < nc; ix++) {
            const int64_t lo = plane[size_t(ix)], hi = plane[size_t(ix) + 1];
            buf.resize(size_t(hi - lo));
            for (int64_t t = lo; t < hi; t++) {
                const uint32_t i = order[size_t(t)];
                buf[size_t(t - lo)] = {uint64_t(cell1(x[3 * size_t(i) + 1])) * uint64_t(nc) + uint64_t(cell1(x[3 * size_t(i) + 2])), i};
            }
            std::sort(buf.begin(), buf.end());
            uint64_t cells = 0;
            for (int64_t t = lo; t < hi; t++) {
                const auto& b = buf[size_t(t - lo)];
                order[size_t(t)] = b.second;
                cy[size_t(t)] = uint32_t(b.first / uint64_t(nc));
                cz[size_t(t)] = uint32_t(b.first % uint64_t(nc));
                cells += t == lo || b.first != buf[size_t(t - lo) - 1].first ? 1 : 0;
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
    std::vector<uint32_t>().swap(cy);
    std::vector<uint32_t>().swap(cz);

    // link nearby cells: half of the 124 neighbours, row by row
    const float l2 = float(link * link), fbox = float(box), half = 0.5f * fbox;
    UnionFind uf(ncell);
    auto linked = [&](uint32_t a, uint32_t b) {
        for (uint32_t s = start[a]; s < start[a + 1]; s++) {
            const float* p = &x[3 * size_t(order[s])];
            for (uint32_t t = start[b]; t < start[b + 1]; t++) {
                const float* q = &x[3 * size_t(order[t])];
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
#pragma omp parallel for schedule(dynamic, 4)
    for (int64_t ix = 0; ix < nc; ix++)
        for (int64_t iy = 0; iy < nc; iy++) {
            const uint32_t lo = row[size_t(ix * nc + iy)], hi = row[size_t(ix * nc + iy) + 1];
            if (lo == hi) continue;
            for (int dx = 0; dx <= 2; dx++)
                for (int dy = dx ? -2 : 0; dy <= 2; dy++) {
                    const int64_t jx = (ix + dx) % nc, jy = (iy + dy + nc) % nc;
                    const size_t r = size_t(jx * nc + jy);
                    const uint32_t rl = row[r], rh = row[r + 1];
                    if (rl == rh) continue;
                    for (uint32_t a = lo; a < hi; a++)
                        for (int dz = dx || dy ? -2 : 1; dz <= 2; dz++) {
                            const uint32_t jz = uint32_t((int64_t(zc[a]) + dz + nc) % nc);
                            const uint32_t* it = std::lower_bound(zc.data() + rl, zc.data() + rh, jz);
                            if (it == zc.data() + rh || *it != jz) continue;
                            const uint32_t b = uint32_t(it - zc.data());
                            if (uf.find(a) != uf.find(b) && linked(a, b)) uf.unite(a, b);
                        }
                }
        }

    // the groups: particles per root cell, the lowest particle for the ties, then the large ones by size
    std::vector<uint32_t> root(ncell), count(ncell, 0), lowest(ncell, UINT32_MAX);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < int64_t(ncell); c++) root[size_t(c)] = uf.find(uint32_t(c));
    for (size_t c = 0; c < ncell; c++) {
        count[root[c]] += start[c + 1] - start[c];
        for (uint32_t t = start[c]; t < start[c + 1]; t++) lowest[root[c]] = std::min(lowest[root[c]], order[t]);
    }
    std::vector<uint32_t> big;
    for (size_t c = 0; c < ncell; c++)
        if (int64_t(count[c]) >= min_particles && root[c] == uint32_t(c)) big.push_back(uint32_t(c));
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
