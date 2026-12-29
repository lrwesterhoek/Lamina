#include "nearest_grid.h"

#include "nearest_points.h"

namespace lamina {

void sample_point(int64_t c, int64_t g, double step, double* p) {
    const int64_t at[3] = {c / (g * g), (c / g) % g, c % g};
    uint64_t s = uint64_t(c);
    for (int d = 0; d < 3; d++) {                         // splitmix64
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        p[d] = (double(at[d]) + double((z ^ (z >> 31)) >> 11) * 0x1p-53) * step;
    }
}

std::vector<int32_t> nearest_label_grid(const std::vector<float>& x, double box, const std::vector<int32_t>& label, int64_t g) {
    const NearestPoints points(x.data(), int64_t(x.size() / 3), box);
    std::vector<int32_t> out(size_t(g * g * g));
    points.each(g, 0, g, 1, [&](int64_t i, int64_t j, int64_t k, uint32_t p) { out[size_t((i * g + j) * g + k)] = label[points.point(p)]; });
    return out;
}

}  // namespace lamina
