// The regions a slice through a labelled box shows (the basins of 'lamina basins', the anti-halos of 'lamina
// anti-halos'), made ready for outlines on a map: a region's far-off crumbs dropped and its holes closed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

namespace lamina {

// 'label' (n x n, periodic; -1: no region) with every connected piece of fewer than 'least' cells taken out of its
// region, then every hole (a patch without a region) that one region alone surrounds given to that region.
inline std::vector<int64_t> clean_region_map(std::vector<int64_t> label, int64_t n, int64_t least) {
    std::vector<int64_t> piece, stack;
    std::vector<uint8_t> seen(label.size(), 0);
    // the connected cells of one label from 'c' on, and the labels around them
    auto flood = [&](int64_t c, std::map<int64_t, int64_t>& around) {
        const int64_t own = label[size_t(c)];
        piece.clear(), around.clear();
        stack.assign(1, c);
        seen[size_t(c)] = 1;
        while (!stack.empty()) {
            const int64_t at = stack.back(), i = at / n, j = at % n;
            stack.pop_back();
            piece.push_back(at);
            for (const int64_t b : {(i + 1) % n * n + j, (i + n - 1) % n * n + j, i * n + (j + 1) % n, i * n + (j + n - 1) % n}) {
                if (label[size_t(b)] != own) around[label[size_t(b)]]++;
                else if (!seen[size_t(b)]) seen[size_t(b)] = 1, stack.push_back(b);
            }
        }
    };
    std::map<int64_t, int64_t> around;
    for (const bool holes : {false, true}) {
        std::fill(seen.begin(), seen.end(), uint8_t(0));
        std::vector<int64_t> out = label;
        for (int64_t c = 0; c < n * n; c++) {
            if (seen[size_t(c)] || (label[size_t(c)] < 0) != holes) continue;
            flood(c, around);
            if (!holes && int64_t(piece.size()) < least)
                for (const int64_t p : piece) out[size_t(p)] = -1;
            if (holes && around.size() == 1)
                for (const int64_t p : piece) out[size_t(p)] = around.begin()->first;
        }
        label.swap(out);
    }
    return label;
}

// the cells of a disc of radius 'r' (in the map's own units, 'side' its edge), for 'least'
inline int64_t disc_cells(double r, double side, int64_t n) {
    const double cells = r / side * double(n);
    return std::max<int64_t>(1, std::llround(3.14159265358979323846 * cells * cells));
}

}  // namespace lamina
