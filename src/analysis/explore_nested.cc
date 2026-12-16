// The figure grid's nested zoom geometry (tests/reference/gui/explore_grid.py, see explore_nested.h).
#include "explore_nested.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace lamina::explore {

namespace {
// Python's round(): half to even (the default rounding mode)
int64_t py_round(double x) { return int64_t(std::nearbyint(x)); }
}  // namespace

std::vector<int> zoom_order(int rows, int cols) {
    std::vector<int> out;
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < cols; k++) out.push_back(r * cols + (r % 2 == 0 ? k : cols - 1 - k));
    return out;
}

Square zoom_square(double a0, double a1, double b0, double b1) {
    const double side = std::min(1.0, std::max({a1 - a0, b1 - b0, 1e-6}));
    const double ca = (a0 + a1) / 2, cb = (b0 + b1) / 2;
    a0 = std::min(std::max(0.0, ca - side / 2), 1.0 - side);
    b0 = std::min(std::max(0.0, cb - side / 2), 1.0 - side);
    return {a0, a0 + side, b0, b0 + side};
}

ZoomStep zoom_region(const Square& parent, const Square& rel, std::optional<std::array<int64_t, 2>> shape) {
    const double pu0 = parent[0], pu1 = parent[1], pv0 = parent[2], pv1 = parent[3];
    const double u0 = pu0 + rel[0] * (pu1 - pu0), u1 = pu0 + rel[1] * (pu1 - pu0);
    const double v0 = pv0 + rel[2] * (pv1 - pv0), v1 = pv0 + rel[3] * (pv1 - pv0);
    if (!shape) return {{u0, u1, v0, v1}, std::nullopt};
    const int64_t n0 = (*shape)[0], n1 = (*shape)[1];
    // the parent's whole cells here
    const int64_t lo0 = int64_t(std::ceil(pu0 * double(n0) - 1e-6)), hi0 = int64_t(std::floor(pu1 * double(n0) + 1e-6));
    const int64_t lo1 = int64_t(std::ceil(pv0 * double(n1) - 1e-6)), hi1 = int64_t(std::floor(pv1 * double(n1) + 1e-6));
    int64_t s0 = std::max<int64_t>(kZoomMinCells, py_round((u1 - u0) * double(n0)));
    int64_t s1 = std::max<int64_t>(kZoomMinCells, py_round((v1 - v0) * double(n1)));
    if (n0 == n1) s0 = s1 = std::max(s0, s1);         // one count of cells for both sides: the square stays square
    auto place = [](double lo, double hi, int64_t s, int64_t room_lo, int64_t room_hi, int64_t n) {
        if (room_hi - room_lo < 1) {                  // the parent narrower than one cell of this grid: the cell under it
            const int64_t c = std::min(std::max<int64_t>(int64_t((lo + hi) / 2 * double(n)), 0), n - 1);
            return std::array<int64_t, 2>{c, c + 1};
        }
        s = std::min(s, room_hi - room_lo);
        int64_t i0 = py_round((lo + hi) / 2 * double(n) - double(s) / 2);
        i0 = std::min(std::max(i0, room_lo), room_hi - s);
        return std::array<int64_t, 2>{i0, i0 + s};
    };
    if (n0 == n1)
        s0 = s1 = std::min({s0, std::max<int64_t>(1, hi0 - lo0), std::max<int64_t>(1, hi1 - lo1)});
    const auto i = place(u0, u1, s0, lo0, hi0, n0);
    const auto j = place(v0, v1, s1, lo1, hi1, n1);
    return {{double(i[0]) / double(n0), double(i[1]) / double(n0), double(j[0]) / double(n1), double(j[1]) / double(n1)},
            Cells{i[0], i[1], j[0], j[1]}};
}

std::vector<double> sample_region(const std::vector<double>& plane, int64_t n0, int64_t n1, const Square& region,
                                  int res) {
    if (res < 1) throw std::invalid_argument("sample_region: res < 1");
    std::vector<int64_t> ii(static_cast<size_t>(res)), jj(static_cast<size_t>(res));
    for (int k = 0; k < res; k++) {
        const double t = (double(k) + 0.5) / double(res);
        ii[size_t(k)] = std::clamp<int64_t>(int64_t((region[0] + t * (region[1] - region[0])) * double(n0)), 0, n0 - 1);
        jj[size_t(k)] = std::clamp<int64_t>(int64_t((region[2] + t * (region[3] - region[2])) * double(n1)), 0, n1 - 1);
    }
    std::vector<double> out(size_t(res) * size_t(res));
    for (int a = 0; a < res; a++)
        for (int b = 0; b < res; b++) out[size_t(a) * size_t(res) + size_t(b)] = plane[size_t(ii[size_t(a)] * n1 + jj[size_t(b)])];
    return out;
}

std::vector<Square> zoom_regions(const std::vector<std::optional<Square>>& rels) {
    std::vector<Square> regs{kZoomFull};
    for (size_t k = 1; k < rels.size(); k++) regs.push_back(zoom_region(regs.back(), rels[k].value_or(kZoomDefault)).region);
    return regs;
}

int grid_gap(bool zoom, bool merged, int T) {
    if (zoom) return std::max(6, int(py_round(kZoomGap * double(T))));
    return merged ? 0 : 6;
}

std::vector<ZoomPair> zoom_pairs(const std::vector<int>& order, int cols, const std::vector<std::optional<Square>>& regions) {
    std::vector<ZoomPair> out;
    for (size_t k = 1; k < order.size(); k++) {
        const auto& a = regions[size_t(order[k - 1])];
        const auto& b = regions[size_t(order[k])];
        if (!a || !b) continue;
        const double pu0 = (*a)[0], pu1 = (*a)[1], pv0 = (*a)[2], pv1 = (*a)[3];
        const double u0 = (*b)[0], u1 = (*b)[1], v0 = (*b)[2], v1 = (*b)[3];
        ZoomPair p;
        p.a = order[k - 1], p.b = order[k];
        p.sq = {(u0 - pu0) / (pu1 - pu0), (u1 - pu0) / (pu1 - pu0), (v0 - pv0) / (pv1 - pv0), (v1 - pv0) / (pv1 - pv0)};
        const int ra = p.a / cols, ca = p.a % cols, rb = p.b / cols, cb = p.b % cols;
        p.side = cb > ca ? "right" : cb < ca ? "left" : rb > ra ? "below" : "above";
        out.push_back(p);
    }
    return out;
}

std::array<std::array<std::array<double, 2>, 2>, 2> zoom_lines(const Square& sq, const std::string& side) {
    const double x0 = sq[0], x1 = sq[1], y0 = sq[2], y1 = sq[3];
    if (side == "right") return {{{{{x1, y1}, {0.0, 1.0}}}, {{{x1, y0}, {0.0, 0.0}}}}};
    if (side == "left") return {{{{{x0, y1}, {1.0, 1.0}}}, {{{x0, y0}, {1.0, 0.0}}}}};
    if (side == "below") return {{{{{x0, y0}, {0.0, 1.0}}}, {{{x1, y0}, {1.0, 1.0}}}}};
    return {{{{{x0, y1}, {0.0, 0.0}}}, {{{x1, y1}, {1.0, 0.0}}}}};
}

ZoomLinks grid_zoom_links(const std::vector<int>& order, int cols, int T, int gap,
                          const std::vector<std::optional<Square>>& regions) {
    ZoomLinks L;
    L.T = T, L.gap = gap;
    auto px = [&](int cell, double fx, double fy) {
        const int r = cell / cols, c = cell % cols;
        return std::array<double, 2>{c * (T + gap) + fx * T, r * (T + gap) + (1.0 - fy) * T};
    };
    for (const auto& p : zoom_pairs(order, cols, regions)) {
        const auto a = px(p.a, p.sq[0], p.sq[2]);    // (x0, y1)
        const auto b = px(p.a, p.sq[1], p.sq[3]);    // (x1, y0)
        L.rects.push_back({a[0], b[1], b[0], a[1]});
        for (const auto& ln : zoom_lines(p.sq, p.side)) {
            const auto s = px(p.a, ln[0][0], ln[0][1]), e = px(p.b, ln[1][0], ln[1][1]);
            L.lines.push_back({s[0], s[1], e[0], e[1]});
        }
    }
    for (int cell : order)
        if (size_t(cell) < regions.size() && regions[size_t(cell)])
            L.tiles.push_back({(cell % cols) * (T + gap), (cell / cols) * (T + gap), T, T});
    return L;
}

std::string zoom_label_tail(const Square& region, const std::string& shown, bool numbered) {
    char b[64];
    std::snprintf(b, sizeof b, "\n×%.3g", 1.0 / std::max(region[1] - region[0], 1e-12));
    std::string how;
    if (shown == "point") how = " · points";
    else if (shown == "exact") how = " · exact";
    else if (shown == "magnified") how = " · magnified";
    else if (shown == "pending") how = numbered ? " · magnified, evaluating…" : " · magnified";
    return b + how;
}

}  // namespace lamina::explore
