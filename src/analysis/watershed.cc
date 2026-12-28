#include "watershed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <omp.h>

namespace lamina {

// every cell points to the lowest of its 26 neighbours when that lies lower (the lower index on a tie), else to itself;
// the pointers followed to the end give the basins
Basins find_basins(Grid<float>&& d) {
    if (d.v.empty() || !std::isfinite(d.v[0])) throw std::runtime_error("the density holds values that are not numbers");
    Basins b;
    const int64_t n = b.n = d.n0;
    std::vector<int64_t> to(d.v.size());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = 0; k < n; k++) {
                int64_t best = d.idx(i, j, k);
                float low = d.v[size_t(best)];
                bool self = true;
                for (int di = -1; di <= 1; di++) {
                    const int64_t ii = i + di < 0 ? n - 1 : i + di == n ? 0 : i + di;
                    for (int dj = -1; dj <= 1; dj++) {
                        const int64_t jj = j + dj < 0 ? n - 1 : j + dj == n ? 0 : j + dj;
                        for (int dk = -1; dk <= 1; dk++) {
                            const int64_t kk = k + dk < 0 ? n - 1 : k + dk == n ? 0 : k + dk;
                            const int64_t c = d.idx(ii, jj, kk);
                            const float v = d.v[size_t(c)];
                            // on a plateau the lower index: the pointers never close a loop
                            if (v < low || (v == low && c < best)) low = v, best = c, self = false;
                        }
                    }
                }
                to[size_t(d.idx(i, j, k))] = self ? d.idx(i, j, k) : best;
            }
    for (bool moved = true; moved;) {
        moved = false;
        std::vector<int64_t> next(to.size());
#pragma omp parallel for schedule(static) reduction(|| : moved)
        for (int64_t c = 0; c < int64_t(to.size()); c++) {
            next[size_t(c)] = to[size_t(to[size_t(c)])];
            moved = moved || next[size_t(c)] != to[size_t(c)];
        }
        to.swap(next);
    }
    b.label.assign(to.size(), -1);
    for (int64_t c = 0; c < int64_t(to.size()); c++)
        if (to[size_t(c)] == c) {
            b.label[size_t(c)] = int32_t(b.cell.size());
            b.cell.push_back(c);
            b.delta.push_back(d.v[size_t(c)]);
        }
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < int64_t(to.size()); c++)
        if (to[size_t(c)] != c) b.label[size_t(c)] = b.label[size_t(to[size_t(c)])];
    b.cells.assign(b.cell.size(), 0);
    for (int32_t l : b.label) b.cells[size_t(l)]++;
    b.field = std::move(d);
    return b;
}

namespace {

// a cell's place in the order of values, the index telling equal ones apart (-0 with 0)
using Rank = std::pair<uint32_t, int64_t>;
Rank rank_of(float v, int64_t c) {
    uint32_t u;
    v += 0.f;
    std::memcpy(&u, &v, 4);
    return {(u & 0x80000000u) ? ~u : (u | 0x80000000u), c};
}

}  // namespace

BasinTree join_basins(const Basins& b) {
    const int64_t n = b.n;
    const uint64_t nb = b.size();
    // the lowest pass of every two touching basins (the lower number first), from each cell and its 13 neighbours ahead
    std::vector<std::array<int, 3>> ahead;
    for (int i = 0; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
            for (int k = -1; k <= 1; k++)
                if (i > 0 || j > 0 || (j == 0 && k > 0)) ahead.push_back({i, j, k});
    std::vector<PairMap<Rank, Lowest>> lows(static_cast<size_t>(omp_get_max_threads()));
#pragma omp parallel
    {
        PairMap<Rank, Lowest>& low = lows[size_t(omp_get_thread_num())];
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                for (const auto& [di, dj, dk] : ahead) {
                    const int64_t row = (i * n + j) * n, ii = i + di == n ? 0 : i + di, jj = j + dj < 0 ? n - 1 : j + dj == n ? 0 : j + dj;
                    const int64_t other = (ii * n + jj) * n;
                    for (int64_t k = 0; k < n; k++) {
                        const int64_t c = row + k, m = other + (k + dk < 0 ? n - 1 : k + dk == n ? 0 : k + dk);
                        const int32_t p = b.label[size_t(c)], q = b.label[size_t(m)];
                        if (p == q) continue;
                        low.add(uint64_t(std::min(p, q)) * nb + uint64_t(std::max(p, q)),
                                std::max(rank_of(b.field.v[size_t(c)], c), rank_of(b.field.v[size_t(m)], m)));
                    }
                }
    }
    for (size_t t = 1; t < lows.size(); t++) {
        lows[t].each([&](uint64_t k, const Rank& v) { lows[0].add(k, v); });
        lows[t] = {};
    }
    std::vector<std::pair<Rank, uint64_t>> passes;               // (the pass, the two basins), lowest first
    passes.reserve(lows[0].size());
    lows[0].each([&](uint64_t k, const Rank& v) { passes.emplace_back(v, k); });
    std::sort(passes.begin(), passes.end());

    BasinTree t;
    t.parent.assign(nb, -1), t.across = t.beside = t.parent;
    t.pass.assign(nb, -1);
    t.neighbours.assign(nb, 0);
    for (const auto& [v, k] : passes) t.neighbours[k / nb]++, t.neighbours[k % nb]++;
    std::vector<int32_t> pool(nb);                               // union-find: the pool's deepest basin at its end
    std::iota(pool.begin(), pool.end(), 0);
    auto deepest = [&](int32_t x) {
        while (pool[size_t(x)] != x) x = pool[size_t(x)] = pool[size_t(pool[size_t(x)])];
        return x;
    };
    auto rank = [&](int32_t x) { return rank_of(b.delta[size_t(x)], b.cell[size_t(x)]); };
    std::vector<std::pair<int32_t, int32_t>> here;               // the pools that meet at one cell: (their deepest, the basin there)
    for (size_t i = 0, j; i < passes.size(); i = j) {
        const int64_t cell = passes[i].first.second;
        const int32_t own = b.label[size_t(cell)];               // one of the two of every pass at this cell
        here.assign(1, {deepest(own), own});
        for (j = i; j < passes.size() && passes[j].first == passes[i].first; j++) {
            const int32_t p = int32_t(passes[j].second / nb), l = p == own ? int32_t(passes[j].second % nb) : p, a = deepest(l);
            if (std::none_of(here.begin(), here.end(), [&](const auto& h) { return h.first == a; })) here.emplace_back(a, l);
        }
        std::sort(here.begin(), here.end(), [&](const auto& x, const auto& y) { return rank(x.first) < rank(y.first); });
        const auto [a, across] = here.front();                   // the others become part of the deepest
        for (size_t h = 1; h < here.size(); h++) {
            const size_t s = size_t(here[h].first);
            t.parent[s] = pool[s] = a, t.across[s] = across, t.beside[s] = here[h].second, t.pass[s] = cell;
            t.order.push_back(here[h].first);
        }
    }
    for (int32_t x = 0; x < int32_t(nb); x++)
        if (t.parent[size_t(x)] < 0) t.order.push_back(x);       // the deepest of all
    return t;
}

}  // namespace lamina
