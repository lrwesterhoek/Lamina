// The basins of a smoothed density (watershed.h) on a coarser grid, in the table of the tool that cut them ('--cells'):
// Explore draws the voids' bodies from it (void_tables.h)
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "../base/table_io.h"
#include "watershed.h"

namespace lamina {

// at most 'most' cells a side: of each block of cells the basin in its middle and the mean contrast. Where the grid does
// not divide into such blocks, 'most' cells a side: the basin and the contrast in the middle of each
inline void write_cells(TableWriter& tw, const Basins& b, int64_t most) {
    const int64_t n = b.n, k = (n + most - 1) / most, m = n % k ? most : n / k;
    std::vector<int32_t> label(size_t(m * m * m));
    std::vector<float> delta(label.size());
    auto cell = [&](int64_t x, int64_t y, int64_t z) { return size_t((x * n + y) * n + z); };
    auto middle = [&](int64_t i) { return (2 * i + 1) * n / (2 * m); };          // the cell there
    // the contrast there, between the middles of the cells on either side
    auto between = [&](int64_t i, int64_t j, int64_t l) {
        int64_t lo[3], hi[3];
        double f[3], sum = 0;
        for (int a = 0; a < 3; a++) {
            const double x = (double((a == 0 ? i : a == 1 ? j : l)) + 0.5) * double(n) / double(m) - 0.5;
            const int64_t at = int64_t(std::floor(x));
            f[a] = x - double(at), lo[a] = (at + n) % n, hi[a] = (at + 1) % n;
        }
        for (int c = 0; c < 8; c++)
            sum += (c & 1 ? f[0] : 1 - f[0]) * (c & 2 ? f[1] : 1 - f[1]) * (c & 4 ? f[2] : 1 - f[2]) *
                   double(b.field.v[cell(c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2])]);
        return float(sum);
    };
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            for (int64_t l = 0; l < m; l++) {
                const size_t to = size_t((i * m + j) * m + l);
                label[to] = b.label[cell(middle(i), middle(j), middle(l))];
                if (n % k) {
                    delta[to] = between(i, j, l);
                    continue;
                }
                double sum = 0;
                for (int64_t x = i * k; x < (i + 1) * k; x++)
                    for (int64_t y = j * k; y < (j + 1) * k; y++)
                        for (int64_t z = l * k; z < (l + 1) * k; z++) sum += double(b.field.v[cell(x, y, z)]);
                delta[to] = float(sum / double(k * k * k));
            }
    const std::vector<hsize_t> dims(3, hsize_t(m));
    tw.attr("cells", m);
    tw.i32("cells_label", label, dims);
    tw.f32("cells_delta", delta, dims);
}

}  // namespace lamina
