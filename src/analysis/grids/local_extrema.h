// The cells of a 3D grid that are the least (greatest) of the box around them, found without filtering the grid: few
// cells of a smooth field are at or below their six neighbours, and only those look at their box.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../base/ndfilter.h"
#include "../base/grid.h"

namespace lamina {

// whether the value at cell c is the greatest (Max) or least of the box of 'fp' cells a side around it, the edge extended
// as the filters do: ring after ring outwards, as a larger value is most often near. slack: also where no value of the
// box is larger (smaller) by more than this
template <bool Max, class T>
bool box_extremum(const T* f, int64_t n0, int64_t n1, int64_t n2, const Cell& c, int fp, Edge edge, T slack = T(0)) {
    const int64_t lo = fp / 2, hi = fp - 1 - lo;
    const T v = T(Max ? f[(c[0] * n1 + c[1]) * n2 + c[2]] + slack : f[(c[0] * n1 + c[1]) * n2 + c[2]] - slack);
    const bool inner = c[2] >= lo && c[2] + hi < n2;
    auto beaten = [v](T w) { return Max ? w > v : w < v; };
    for (int64_t r = 1; r <= std::max(lo, hi); r++) {
        const int64_t a0 = -std::min(r, lo), a1 = std::min(r, hi);
        for (int64_t a = a0; a <= a1; a++) {
            const T* const plane = f + extend_index(c[0] + a, n0, edge) * n1 * n2;
            for (int64_t b = a0; b <= a1; b++) {
                const T* const row = plane + extend_index(c[1] + b, n1, edge) * n2;
                auto at = [&](int64_t d) { return inner ? row[c[2] + d] : row[extend_index(c[2] + d, n2, edge)]; };
                if (a == -r || a == r || b == -r || b == r) {
                    int any = 0;
                    if (inner)
                        for (int64_t d = a0; d <= a1; d++) any |= beaten(row[c[2] + d]);
                    else
                        for (int64_t d = a0; d <= a1; d++) any |= beaten(at(d));
                    if (any) return false;
                } else if ((r <= lo && beaten(at(-r))) || (r <= hi && beaten(at(r)))) {
                    return false;
                }
            }
        }
    }
    return true;
}

// The cells (C order) equal to the greatest (Max) or least value of their box of fp >= 3 cells a side, of those at least
// (at most) 'bound': what comparing the grid with its box filter gives. false, and no cells, where the filter is the
// better way: a NaN in the grid, or large flat parts. slack: box_extremum's.
template <bool Max, class T>
bool find_box_extrema(const T* f, int64_t n0, int64_t n1, int64_t n2, int fp, Edge edge, T bound, std::vector<Cell>& out,
                      T slack = T(0)) {
    out.clear();
    if (fp < 3 || n2 < 3) return false;
    std::vector<std::vector<Cell>> planes(static_cast<size_t>(n0));
    std::atomic<bool> give_up{false};
#pragma omp parallel
    {
        std::vector<uint8_t> ok(size_t(n2) + 8, 0);
#pragma omp for schedule(dynamic, 2)
        for (int64_t i = 0; i < n0; i++) {
            if (give_up) continue;
            auto& mine = planes[size_t(i)];
            int64_t asked = 0;
            const int64_t up = extend_index(i - 1, n0, edge), dn = extend_index(i + 1, n0, edge);
            for (int64_t j = 0; j < n1; j++) {
                const T* const v = f + (i * n1 + j) * n2;
                const T* const a = f + (up * n1 + j) * n2;
                const T* const b = f + (dn * n1 + j) * n2;
                const T* const c = f + (i * n1 + extend_index(j - 1, n1, edge)) * n2;
                const T* const d = f + (i * n1 + extend_index(j + 1, n1, edge)) * n2;
                auto test = [&](int64_t k, T l, T r) {
                    const T x = T(Max ? v[k] + slack : v[k] - slack);
                    return Max ? uint8_t((x >= bound) & (x >= a[k]) & (x >= b[k]) & (x >= c[k]) & (x >= d[k]) & (x >= l) & (x >= r))
                               : uint8_t((x <= bound) & (x <= a[k]) & (x <= b[k]) & (x <= c[k]) & (x <= d[k]) & (x <= l) & (x <= r));
                };
                uint8_t* const o = ok.data();
                int bad = v[0] != v[0] || v[n2 - 1] != v[n2 - 1];
                for (int64_t k = 1; k < n2 - 1; k++) {
                    o[k] = test(k, v[k - 1], v[k + 1]);
                    bad |= v[k] != v[k];
                }
                o[0] = test(0, v[extend_index(-1, n2, edge)], v[1]);
                o[n2 - 1] = test(n2 - 1, v[n2 - 2], v[extend_index(n2, n2, edge)]);
                if (bad) give_up = true;
                // a row with many (the ridges of a distance): against the other neighbours too, before each looks at its box
                int64_t many = 0;
                for (int64_t k = 0; k < n2; k++) many += o[k];
                if (many > n2 / 64)
                    for (const int64_t x : {up, i, dn})
                        for (const int64_t s : {int64_t(-1), int64_t(0), int64_t(1)}) {
                            if (x == i && s == 0) continue;
                            const T* const r = f + (x * n1 + extend_index(j + s, n1, edge)) * n2;
                            for (int64_t k = 1; k < n2 - 1; k++) {
                                const T y = T(Max ? v[k] + slack : v[k] - slack);
                                o[k] = o[k] & uint8_t(Max ? (y >= r[k - 1]) & (y >= r[k]) & (y >= r[k + 1])
                                                          : (y <= r[k - 1]) & (y <= r[k]) & (y <= r[k + 1]));
                            }
                        }
                for (int64_t k = 0; k < n2; k += 8) {
                    uint64_t w;
                    std::memcpy(&w, o + k, 8);
                    if (!w) continue;
                    for (int64_t q = k; q < std::min(n2, k + 8); q++) {
                        if (!o[q]) continue;
                        asked++;
                        if (box_extremum<Max>(f, n0, n1, n2, {i, j, q}, fp, edge, slack)) mine.push_back({i, j, q});
                    }
                }
                if (asked > n1 * n2 / 8 + 4096) give_up = true;
                if (give_up) break;
            }
        }
    }
    if (give_up) return false;
    size_t total = 0;
    for (const auto& p : planes) total += p.size();
    out.reserve(total);
    for (const auto& p : planes) out.insert(out.end(), p.begin(), p.end());
    return true;
}

}  // namespace lamina
