#include "nexus.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <utility>

#include "cell_pieces.h"
#include "nexus_scales.h"
#include "../base/util.h"

namespace lamina {

namespace {

constexpr double kFloor = 1e-4;                      // of the mean density, for the logarithm
constexpr double kStep = 0.005, kSmooth = 0.1;       // of the curves, in log10 S: their steps, and the Gaussian over them
constexpr double kNodeVolume = 4.;                   // the node threshold is looked for down to this over 'over_density' of the box
constexpr double kFallen = 0.25;                     // and not past where the share of dense objects has fallen to this

using Codes = std::vector<uint16_t>;

int code_at_least(double s) {                        // the first code whose signatures all reach s
    int c = SignatureCode::code(float(s));
    while (c < SignatureCode::kCodes - 1 && SignatureCode::of(c) < s) ++c;
    return std::max(c, 1);
}

// Cells and mass (in mean densities) by signature code, of the cells that have no kind yet
struct ByCode {
    std::vector<double> cells, mass;
};
ByCode by_code(const Codes& codes, const std::vector<uint8_t>& kind, const std::vector<float>& density) {
    // the same parts whatever the number of threads, so the same sums
    constexpr int kParts = 32;
    const int64_t total = int64_t(codes.size());
    std::vector<ByCode> part(kParts);
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < kParts; ++p) {
        ByCode& h = part[size_t(p)];
        h.cells.assign(SignatureCode::kCodes, 0.), h.mass.assign(SignatureCode::kCodes, 0.);
        for (int64_t i = total * p / kParts, end = total * (p + 1) / kParts; i < end; ++i)
            if (kind[size_t(i)] == kVoid) h.cells[codes[size_t(i)]] += 1., h.mass[codes[size_t(i)]] += density[size_t(i)];
    }
    for (int p = 1; p < kParts; ++p)
        for (size_t c = 0; c < part[0].cells.size(); ++c) part[0].cells[c] += part[size_t(p)].cells[c], part[0].mass[c] += part[size_t(p)].mass[c];
    return std::move(part[0]);
}

// The peak of |d M^2 / d log10 S|, M(S) the share of the box's mass in cells with a signature of S or more
NexusPeak find_peak(const ByCode& h, double total) {
    // M and the volume above each code's lower edge
    const int codes = SignatureCode::kCodes;
    std::vector<double> mass(size_t(codes) + 1, 0.), volume(size_t(codes) + 1, 0.);
    for (int c = codes - 1; c > 0; --c) mass[size_t(c)] = mass[size_t(c) + 1] + h.mass[size_t(c)], volume[size_t(c)] = volume[size_t(c) + 1] + h.cells[size_t(c)];
    int low = 1, high = codes - 1;
    while (low < high && h.cells[size_t(low)] == 0.) ++low;
    while (high > low && h.cells[size_t(high)] == 0.) --high;
    NexusPeak out;
    if (!(volume[1] > 0.)) return out;
    const double from = std::floor(std::log10(SignatureCode::of(low)) / kStep) * kStep - 4. * kSmooth;
    const int steps = int(std::ceil((std::log10(SignatureCode::of(high)) + 4. * kSmooth - from) / kStep)) + 1;
    // a value above S = 10^x: between the edges of S's code in proportion
    auto above = [&](const std::vector<double>& v, double x) {
        const float s = float(std::pow(10., x));
        const int c = SignatureCode::code(s);
        if (c < 1) return v[1];
        if (c >= codes - 1) return v[size_t(codes - 1)];
        const double a = SignatureCode::of(c), b = SignatureCode::of(c + 1), w = std::clamp((double(s) - a) / (b - a), 0., 1.);
        return (1. - w) * v[size_t(c)] + w * v[size_t(c) + 1];
    };
    std::vector<double> squares(size_t(steps) + 1), change(size_t(steps), 0.);
    for (int k = 0; k <= steps; ++k) squares[size_t(k)] = std::pow(above(mass, from + kStep * k) / total, 2);
    std::vector<double> weight;
    double sum = 0.;
    for (int k = 0; k <= int(4. * kSmooth / kStep); ++k) weight.push_back(std::exp(-0.5 * std::pow(k * kStep / kSmooth, 2))), sum += k ? 2. * weight.back() : weight.back();
    size_t top = 0;
    for (int k = 0; k < steps; ++k) {
        for (int d = -int(weight.size()) + 1; d < int(weight.size()); ++d)
            if (k + d >= 0 && k + d < steps) change[size_t(k)] += weight[size_t(std::abs(d))] / sum * (squares[size_t(k + d)] - squares[size_t(k + d) + 1]) / kStep;
        if (change[size_t(k)] > change[top]) top = size_t(k);
        const double x = from + kStep * (k + 0.5);
        out.signature.push_back(std::pow(10., x));
        out.mass.push_back(above(mass, x) / total), out.volume.push_back(above(volume, x) / total);
    }
    // the top of the parabola through the highest point and its neighbours
    double shift = 0.;
    if (top > 0 && top + 1 < change.size()) {
        const double a = change[top - 1], b = change[top], c = change[top + 1], bend = a - 2. * b + c;
        if (bend < 0.) shift = std::clamp(0.5 * (a - c) / bend, -0.5, 0.5);
    }
    out.threshold = std::pow(10., from + kStep * (double(top) + 0.5 + shift));
    size_t a = top, b = top;
    while (a > 0 && change[a - 1] >= 0.99 * change[top]) --a;
    while (b + 1 < change.size() && change[b + 1] >= 0.99 * change[top]) ++b;
    out.low = out.signature[a], out.high = out.signature[b];
    out.change = std::move(change);
    return out;
}

// The node threshold: cells are added from the largest signature down, their objects joined as they meet, and the share of
// the objects heavy enough that are dense enough is followed. It falls from 1 to 0 as they grow; the threshold is the lowest
// signature at which it is still a half (where it has fallen well below that, a rise comes from sparse objects that join).
int node_threshold(const Codes& codes, const std::vector<float>& density, double mean, int64_t n, const NexusSettings& set, NexusMap& out) {
    const int64_t total = n * n * n;
    std::vector<int64_t> count(size_t(SignatureCode::kCodes), 0);
#pragma omp parallel
    {
        std::vector<int64_t> mine(size_t(SignatureCode::kCodes), 0);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < total; ++i) ++mine[codes[size_t(i)]];
#pragma omp critical
        for (size_t c = 0; c < mine.size(); ++c) count[c] += mine[c];
    }
    const int64_t most = std::max<int64_t>(int64_t(kNodeVolume / set.over_density * double(total)), 1000);
    int last = SignatureCode::kCodes;                // the lowest code looked at
    int64_t cells = 0;
    while (last > 1 && cells + count[size_t(last) - 1] <= most) cells += count[size_t(--last)];
    if (cells == 0) return 0;
    if (cells >= int64_t(UINT32_MAX)) throw std::runtime_error("too many cells to look for the nodes in");
    // the cells looked at, numbered in the grid's order (a bit each, and the number before each 64), and by signature
    const int64_t words = (total + 63) / 64;
    std::vector<uint64_t> bits(size_t(words), 0);
    std::vector<uint32_t> before(size_t(words) + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t w = 0; w < words; ++w) {
        for (int64_t i = 64 * w; i < std::min(total, 64 * w + 64); ++i)
            if (codes[size_t(i)] >= last) bits[size_t(w)] |= uint64_t(1) << (i % 64);
        before[size_t(w) + 1] = uint32_t(std::popcount(bits[size_t(w)]));
    }
    for (int64_t w = 0; w < words; ++w) before[size_t(w) + 1] += before[size_t(w)];
    auto number = [&](int64_t i) { return before[size_t(i / 64)] + uint32_t(std::popcount(bits[size_t(i / 64)] & ((uint64_t(1) << (i % 64)) - 1))); };
    std::vector<int64_t> place(size_t(SignatureCode::kCodes), 0), order(static_cast<size_t>(cells));
    for (int64_t c = SignatureCode::kCodes - 1, at = 0; c >= last; --c) place[size_t(c)] = at, at += count[size_t(c)];
    for (int64_t w = 0; w < words; ++w)
        for (uint64_t b = bits[size_t(w)]; b; b &= b - 1) {
            const int64_t i = 64 * w + std::countr_zero(b);
            order[size_t(place[codes[size_t(i)]]++)] = i;
        }
    constexpr uint32_t kNot = UINT32_MAX;
    std::vector<uint32_t> up(static_cast<size_t>(cells), kNot), size(static_cast<size_t>(cells), 1);
    std::vector<double> mass(static_cast<size_t>(cells));
    auto root = [&](uint32_t a) {
        while (up[a] != a) a = up[a] = up[up[a]];
        return a;
    };
    int64_t heavy = 0, dense = 0;
    auto tally = [&](uint32_t a, int sign) {
        if (mass[a] < set.least_node * mean) return;
        heavy += sign;
        if (mass[a] > set.over_density * mean * size[a]) dense += sign;
    };
    int best = 0;
    size_t at = 0;
    bool fallen = false;
    for (int c = SignatureCode::kCodes - 1; c >= last; --c) {
        if (!count[size_t(c)]) continue;
        for (int64_t k = 0; k < count[size_t(c)]; ++k, ++at) {
            const int64_t i = order[at], x = i / (n * n), y = i / n % n, z = i % n;
            uint32_t a = number(i);
            up[a] = a, mass[a] = density[size_t(i)];
            tally(a, 1);
            for (const int64_t j : {(x + 1) % n * n * n + y * n + z, (x + n - 1) % n * n * n + y * n + z, x * n * n + (y + 1) % n * n + z,
                                    x * n * n + (y + n - 1) % n * n + z, x * n * n + y * n + (z + 1) % n, x * n * n + y * n + (z + n - 1) % n}) {
                if (codes[size_t(j)] < c) continue;
                uint32_t b = number(j);
                if (up[b] == kNot) continue;
                a = root(a), b = root(b);
                if (a == b) continue;
                if (size[a] < size[b]) std::swap(a, b);
                tally(a, -1), tally(b, -1);
                up[b] = a, size[a] += size[b], mass[a] += mass[b];
                tally(a, 1);
            }
        }
        const double share = heavy ? double(dense) / double(heavy) : 0.;
        if (heavy && share >= 0.5 && !fallen) best = c, out.heavy = heavy, out.dense_share = share;
        fallen = fallen || (best > 0 && share < kFallen);
        if (heavy && (out.node_signature.empty() || SignatureCode::of(c) < 0.97 * out.node_signature.back()))
            out.node_signature.push_back(SignatureCode::of(c)), out.node_share.push_back(share), out.node_objects.push_back(heavy);
    }
    return best;
}

}  // namespace

double nexus_bytes(int64_t n, bool lean, int threads) {
    const double cells = double(n) * double(n) * double(n);
    return NexusScales::bytes(n, threads) + (lean ? 5. : 9.) * cells;
}

NexusMap nexus_map(Grid<float>& den, const std::function<Grid<float>()>& again, const NexusSettings& set, const std::function<void(const std::string&)>& say) {
    NexusMap out;
    const int64_t n = out.n = den.n0;
    if (den.n1 != n || den.n2 != n) throw std::runtime_error("the NEXUS+ map needs a cubic 3D grid");
    const size_t total = size_t(n * n * n);
    auto let_go = [&] { if (set.lean) den.release(); };
    auto have = [&] {
        if (den.v.empty()) den = again();
    };
    auto over_layers = [&](auto&& value) {               // a sum over the cells, the same with any number of threads
        std::vector<double> layer(size_t(n), 0.);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t k = i * n * n; k < (i + 1) * n * n; ++k) layer[size_t(i)] += double(value(den.v[size_t(k)]));
        double sum = 0.;
        for (const double v : layer) sum += v;
        return sum;
    };
    const double mean = over_layers([](float v) { return v; }) / double(total);
    if (!(mean > 0.) || !std::isfinite(mean)) throw std::runtime_error("the density has no positive mean");
    const float lowest = float(kFloor * mean);
    out.cells_below = over_layers([&](float v) { return v < lowest; });

    // (at any time the spectrum and the density, or one of them and the codes: nexus_bytes)
    std::optional<NexusScales> scales(std::in_place, static_cast<int>(n));
    Codes first, second;
    double t = omp_get_wtime();
    auto done = [&](const std::string& what) {
        const double now = omp_get_wtime();
        char took[32];
        std::snprintf(took, sizeof took, ": %.1f s", now - std::exchange(t, now));
        say(what + took);
    };
    const std::string of = " of " + std::to_string(set.scales.size());

    // ---- nodes, from the density as it is
    scales->transform([&](int64_t x, float* plane) { std::copy_n(den.v.data() + x * n * n, n * n, plane); });
    let_go();
    large_zeros(first, int64_t(total));
    for (size_t k = 0; k < set.scales.size(); ++k) {
        scales->nodes(set.scales[k], first.data());
        done("nodes, scale " + std::to_string(k + 1) + of);
    }
    scales.reset();
    have();
    large_zeros(out.kind, int64_t(total));
    const int node = set.given[kNode] > 0. ? code_at_least(set.given[kNode]) : node_threshold(first, den.v, mean, n, set, out);
    out.node_threshold = SignatureCode::of(node);
    if (node > 0) {
        const CellPieces pieces(n, [&](int64_t i) { return first[size_t(i)] >= node; });
        const std::vector<double> mass = pieces.sums([&](int64_t cell, int64_t cells) {
            double m = 0.;
            for (int64_t i = cell; i < cell + cells; ++i) m += den.v[size_t(i)];
            return m;
        });
        for (int64_t r = 0; r < pieces.runs(); ++r) out.nodes += pieces.root(r) == r && mass[size_t(r)] >= set.least_node * mean;
        pieces.each([&](int64_t r, int64_t cell, int64_t cells) {
            if (mass[pieces.root(r)] >= set.least_node * mean) std::fill_n(out.kind.data() + cell, cells, uint8_t(kNode));
        });
    }
    Codes().swap(first);
    done("node threshold");

    // ---- filaments and walls, from its logarithm
    scales.emplace(static_cast<int>(n));
    scales->transform([&](int64_t x, float* plane) {
        const float* row = den.v.data() + x * n * n;
        for (int64_t k = 0; k < n * n; ++k) plane[k] = std::log10(std::max(row[k], lowest));
    });
    let_go();
    large_zeros(first, int64_t(total));
    large_zeros(second, int64_t(total));
    for (size_t k = 0; k < set.scales.size(); ++k) {
        const double factor = mean / scales->mean_power(set.scales[k]);      // the smoothed density keeps the mean
        scales->filaments_walls(set.scales[k], factor, first.data(), second.data());
        done("filaments and walls, scale " + std::to_string(k + 1) + of);
    }
    scales.reset();
    have();
    auto sort_out = [&](const Codes& codes, uint8_t kind, double least, NexusPeak& peak) {
        peak = find_peak(by_code(codes, out.kind, den.v), mean * double(total));
        if (set.given[kind] > 0.) peak.threshold = set.given[kind];
        if (!(peak.threshold > 0.)) return;
        const int code = code_at_least(peak.threshold);
        const CellPieces pieces(n, [&](int64_t i) { return codes[size_t(i)] >= code && out.kind[size_t(i)] == kVoid; });
        const std::vector<double> cells = pieces.sums([](int64_t, int64_t c) { return double(c); });
        pieces.each([&](int64_t r, int64_t cell, int64_t c) {
            if (cells[pieces.root(r)] >= least) std::fill_n(out.kind.data() + cell, c, kind);
        });
    };
    sort_out(first, kFilament, set.least_filament, out.filament);
    Codes().swap(first);
    sort_out(second, kWall, set.least_wall, out.wall);
    done("filament and wall thresholds");
    return out;
}

}  // namespace lamina
