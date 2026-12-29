#include "extrema.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

#include "../grids/local_extrema.h"
#include "../base/ndfilter.h"
#include "../base/util.h"
#include "voids.h"

namespace lamina {

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();   // a squared distance with no source (distance_to)

// Felzenszwalb & Huttenlocher's 1D squared distance transform in whole numbers: d[t] = min over p in [0, m) of
// (q - p)^2 + f[p] at the positions q = q0 + t, t < len, of the line f (length m). Positions without a source (kNone)
// are left out: such a parabola never wins. The envelope's breakpoints are kept as fractions a / b (b > 0) and compared
// by cross-multiplying (far below 2^63 for grids up to 32768 cells a side), so the minimum is exact: it is the transform's value
// whatever the line's length or origin. kNone everywhere when the line has no source. v, za, zb are scratch.
void dt1d(const uint32_t* f, int64_t m, int64_t q0, int64_t len, uint32_t* d, std::vector<int64_t>& v,
          std::vector<int64_t>& za, std::vector<int64_t>& zb) {
    v.resize(size_t(m) + 1);
    za.resize(size_t(m) + 1);
    zb.resize(size_t(m) + 1);
    int64_t k = -1;
    for (int64_t q = 0; q < m; q++) {
        if (f[q] == kNone) continue;
        const int64_t fq = int64_t(f[q]) + q * q;
        int64_t a = 0, b = 1;
        while (k >= 0) {
            const int64_t p = v[size_t(k)];
            a = fq - (int64_t(f[p]) + p * p);
            b = 2 * (q - p);
            // the new parabola meets the top one at a / b; at or before the top one's own start, it hides it
            if (k > 0 && a * zb[size_t(k)] <= za[size_t(k)] * b) {
                k--;
                continue;
            }
            break;
        }
        k++;
        v[size_t(k)] = q;
        za[size_t(k)] = a;
        zb[size_t(k)] = b;
    }
    if (k < 0) {
        for (int64_t t = 0; t < len; t++) d[t] = kNone;
        return;
    }
    const int64_t K = k;
    k = 0;
    for (int64_t t = 0; t < len; t++) {
        const int64_t q = q0 + t;
        while (k < K && za[size_t(k + 1)] < q * zb[size_t(k + 1)]) k++;
        const int64_t p = v[size_t(k)];
        d[t] = uint32_t((q - p) * (q - p) + int64_t(f[p]));
    }
}

// The squared distance along one line (n cells from x, stride 1) to its nearest set cell, periodic or not, into
// d2 (kNone: none on the line): a pass each way.
void nearest1d(const uint8_t* x, int64_t n, bool periodic, uint32_t* d2) {
    int64_t first = -1, last = -1;
    for (int64_t i = 0; i < n; i++)
        if (x[i]) {
            if (first < 0) first = i;
            last = i;
        }
    if (first < 0) {
        for (int64_t i = 0; i < n; i++) d2[i] = kNone;
        return;
    }
    // forward: the distance to the last set cell at or before i (periodic: the line's last one before the first)
    int64_t prev = periodic ? last - n : std::numeric_limits<int64_t>::min() / 4;
    for (int64_t i = 0; i < n; i++) {
        if (x[i]) prev = i;
        const int64_t a = i - prev;
        d2[i] = a > int64_t(1) << 31 ? kNone : uint32_t(a);   // (a distance for now; squared below)
    }
    int64_t next = periodic ? first + n : std::numeric_limits<int64_t>::max() / 4;
    for (int64_t i = n - 1; i >= 0; i--) {
        if (x[i]) next = i;
        const int64_t b = next - i;
        int64_t a = d2[i] == kNone ? b : std::min<int64_t>(int64_t(d2[i]), b);
        d2[i] = uint32_t(a * a);
    }
}

// ---- the squared distances of a 3D grid in 16 bits, for sources nearer than 256 cells
constexpr uint16_t kFar = 65535;                 // that far or farther, or no source at all
constexpr int64_t kTile = 32;                    // columns side by side

// t^2 for t < 256, then kFar; and the same turned round, its last value 1^2
struct Squares {
    std::vector<uint16_t> up, down;
    explicit Squares(int64_t n) : up(static_cast<size_t>(n) + 1), down(static_cast<size_t>(n) + 1) {
        for (int64_t t = 0; t <= n; t++) up[size_t(t)] = t < 256 ? uint16_t(t * t) : kFar;
        for (int64_t t = 0; t < n; t++) down[size_t(t)] = up[size_t(n - t)];
    }
};

// nearest1d in 16 bits: the gaps between set cells (bytes 0 or 1) filled from the squares
void nearest1d_16(const uint8_t* x, int64_t n, bool periodic, const Squares& sq, uint16_t* d2) {
    auto next = [&](int64_t from) {
        const void* p = from < n ? std::memchr(x + from, 1, size_t(n - from)) : nullptr;
        return p ? int64_t(static_cast<const uint8_t*>(p) - x) : n;
    };
    const int64_t first = next(0);
    if (first == n) {
        std::fill_n(d2, n, kFar);
        return;
    }
    std::fill_n(d2, n, uint16_t(0));
    int64_t last = first;
    for (int64_t p = first + 1; p < n; p++) {
        if (x[p]) {
            last = p;
            continue;
        }
        const int64_t q = next(p);                       // the cells p .. q - 1 between two set ones
        if (q == n) break;
        const int64_t half = (q - p + 1) / 2, rest = q - p - half;
        std::copy_n(&sq.up[1], half, d2 + p);
        std::copy_n(&sq.down[size_t(n - rest)], rest, d2 + p + half);
        last = p = q;
    }
    // before the first and after the last set cell
    const int64_t gap = periodic ? first + n - last : 0;
    for (int64_t k = last + 1; k < n; k++) d2[k] = sq.up[size_t(periodic ? std::min(k - last, gap - (k - last)) : k - last)];
    for (int64_t k = 0; k < first; k++) d2[k] = sq.up[size_t(periodic ? std::min(first - k, gap - (first - k)) : first - k)];
}

// One more axis of the squared distance: out[k] = min over o of f[line i + o][k] + o^2 for k < cols of line i, the lines
// S values apart, zeros after a line up to a whole tile. The offsets go outwards until o^2 passes a tile's largest
// value: every line farther away is larger.
void lower_16(const uint16_t* f, int64_t S, int64_t lines, int64_t i, int64_t cols, bool periodic, uint16_t* out) {
    const int64_t reach = std::min<int64_t>(255, periodic ? lines / 2 : lines - 1);
    for (int64_t k0 = 0; k0 < cols; k0 += kTile) {
        uint16_t cur[kTile];
        std::copy_n(f + i * S + k0, kTile, cur);
        int64_t ask = 1;                                     // the offset at which to look at the largest value again
        for (int64_t o = 1; o <= reach; o++) {
            if (o == ask) {
                uint16_t top = 0;
                for (int64_t t = 0; t < kTile; t++) top = cur[t] > top ? cur[t] : top;
                if (top <= o * o) break;
                ask = o + 1 + o / 4;
            }
            const uint16_t oo = uint16_t(o * o), most = uint16_t(kFar - oo);       // (no sum passes kFar)
            for (const int64_t at : {i - o, i + o}) {
                if (!periodic && (at < 0 || at >= lines)) continue;
                const uint16_t* const row = f + (at < 0 ? at + lines : at >= lines ? at - lines : at) * S + k0;
                for (int64_t t = 0; t < kTile; t++) {
                    const uint16_t a = row[t] < most ? row[t] : most, b = uint16_t(a + oo);
                    cur[t] = cur[t] < b ? cur[t] : b;
                }
            }
        }
        std::copy_n(cur, std::min(kTile, cols - k0), out + k0);
    }
}

// The squared distances to the nearest cell where row_mask(line, bytes) sets a line's bytes, into d2 (n0 n1 n2 values).
// false where one is 256 cells or more (or there is no source): distance_to gives those.
template <class RowMask>
bool distance2_16(int64_t n0, int64_t n1, int64_t n2, bool periodic, const RowMask& row_mask, uint16_t* d2) {
    constexpr int64_t kCols = 256, kPad = 32;
    const int64_t blocks = (n2 + kCols - 1) / kCols, s = kCols + kPad, S = n2 + kPad;
    const Squares squares(n2);
    int far = 0;
#pragma omp parallel reduction(| : far)
    {
        std::vector<uint8_t> mask(static_cast<size_t>(n2));
        std::vector<uint16_t> in(size_t(std::max(n1 * S, n0 * s)));
#pragma omp for schedule(dynamic, 1)                              // each layer along axis 2 and 1
        for (int64_t i = 0; i < n0; i++) {
            for (int64_t j = 0; j < n1; j++) {
                row_mask(i * n1 + j, mask.data());
                nearest1d_16(mask.data(), n2, periodic, squares, &in[size_t(j * S)]);
                std::fill_n(&in[size_t(j * S + n2)], kPad, uint16_t(0));
            }
            for (int64_t j = 0; j < n1; j++) lower_16(in.data(), S, n1, j, n2, periodic, d2 + (i * n1 + j) * n2);
        }
#pragma omp for schedule(dynamic, 4)                              // then along axis 0, a block of columns together
        for (int64_t q = 0; q < n1 * blocks; q++) {
            const int64_t j = q / blocks, k0 = (q % blocks) * kCols, w = std::min(kCols, n2 - k0);
            for (int64_t i = 0; i < n0; i++) {
                std::copy_n(d2 + (i * n1 + j) * n2 + k0, w, &in[size_t(i * s)]);
                std::fill_n(&in[size_t(i * s + w)], kPad, uint16_t(0));
            }
            for (int64_t i = 0; i < n0; i++) {
                uint16_t* const out = d2 + (i * n1 + j) * n2 + k0;
                lower_16(in.data(), s, n0, i, w, periodic, out);
                uint16_t top = 0;
                for (int64_t k = 0; k < w; k++) top = std::max(top, out[k]);
                far |= top == kFar;
            }
        }
    }
    return !far;
}

}  // namespace

Extrema smoothed_maxima(Grid<float>& g, const Frame& fr, double sigma_cells, int footprint, const std::string& field,
                        float floor, const std::string& smoothing) {
    smooth_catalogue_field(g, sigma_cells, fr, smoothing);
    Extrema out;
    out.field = field;
    out.kind = "maxima";
    for (const Cell& c : local_extrema(g, footprint, fr.periodic, true)) {
        const float v = g(c[0], c[1], fr.dim == 3 ? c[2] : 0);
        if (!(v > floor)) continue;
        out.coords.push_back(c);
        out.values.push_back(v);
    }
    return out;
}

Grid<float> distance_to(const Grid<uint8_t>& source, bool periodic) {
    const int dim = source.dim;
    const int64_t n[3] = {source.n0, source.n1, source.n2};
    // (a squared distance below 3 * 32768^2 fits the 32 bits, and dt1d's products stay below 2^63)
    if (std::max({source.n0, source.n1, source.n2}) > 32768) throw std::invalid_argument("distance_to: a grid of over 32768 cells a side");
    const int64_t stride[3] = {source.n1 * source.n2, source.n2, 1};
    // squared distances in whole cells (exact; kNone: no source yet), 4 bytes a cell
    Grid<uint32_t> d2(dim, source.n0, source.n1, source.n2);
    const int fast = dim - 1;                         // the contiguous axis (a 2D grid has n2 = 1)
    {
        const int64_t len = n[fast], lines = d2.size() / len;
#pragma omp parallel for schedule(static)
        for (int64_t L = 0; L < lines; L++) nearest1d(&source.v[size_t(L * len)], len, periodic, &d2.v[size_t(L * len)]);
    }
    // the other axes: the lower envelope along each line, a bundle of W neighbouring lines read and written row by row.
    // A periodic line takes the images within half a line on each side: every source's nearest image lies there.
    for (int axis = 0; axis < fast; axis++) {
        const int64_t len = n[axis], S = stride[axis];
        if (len < 1) continue;
        const int64_t hmax = periodic ? (len + 1) / 2 : 0, mmax = len + 2 * hmax;
        const int64_t inner = S;                          // lines whose first cells are neighbours: base = o * len * S + c
        const int64_t outer = d2.size() / (len * S);
        constexpr int64_t W = 16;
        const int64_t parts = (inner + W - 1) / W;
#pragma omp parallel
        {
            std::vector<uint32_t> f(static_cast<size_t>(mmax * W)), dl(static_cast<size_t>(len));
            std::vector<int64_t> v, za, zb;
#pragma omp for schedule(static)
            for (int64_t b = 0; b < outer * parts; b++) {
                const int64_t o = b / parts, c0 = (b % parts) * W, w = std::min(W, inner - c0);
                const int64_t base = o * len * S + c0;
                // a periodic line's images: a cell's nearest source image lies within the square root of its own
                // value (d <= f there), so the bundle's largest value bounds the images it needs (all of them, up to
                // half a line, where a line has a cell with no source yet)
                int64_t h = 0;
                if (periodic) {
                    uint32_t top = 0;
                    for (int64_t i = 0; i < len && top != kNone; i++) {
                        const uint32_t* row = &d2.v[size_t(base + i * S)];
                        for (int64_t l = 0; l < w; l++) top = std::max(top, row[l]);
                    }
                    h = top == kNone ? hmax : std::min(hmax, int64_t(std::sqrt(double(top))) + 1);
                }
                const int64_t m = len + 2 * h;
                for (int64_t i = 0; i < m; i++) {
                    const int64_t at = periodic ? ((i - h) % len + len) % len : i;
                    const uint32_t* row = &d2.v[size_t(base + at * S)];
                    for (int64_t l = 0; l < w; l++) f[size_t(l * m + i)] = row[l];
                }
                for (int64_t l = 0; l < w; l++) {
                    dt1d(&f[size_t(l * m)], m, h, len, dl.data(), v, za, zb);
                    for (int64_t i = 0; i < len; i++) d2.v[size_t(base + i * S + l)] = dl[size_t(i)];
                }
            }
        }
    }
    Grid<float> out(dim, source.n0, source.n1, source.n2);
    const int64_t total = out.size();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; i++)
        out.v[size_t(i)] = d2.v[size_t(i)] == kNone ? std::numeric_limits<float>::infinity()
                                                    : float(std::sqrt(double(d2.v[size_t(i)])));
    return out;
}

Extrema single_stream_regions(const Grid<float>& streams, const Grid<float>* hidden, const Frame& fr, int footprint,
                              double min_radius_cells) {
    StageClock clock;   // (LAMINA_TIMING=1: the stages' times)
    // the bytes of one line of the last axis: 1 for a multi-stream cell
    auto line_mask = [&](int64_t line, uint8_t* m) {
        const int64_t n = streams.dim == 3 ? streams.n2 : streams.n1;
        const float* const s = streams.v.data() + line * n;
        for (int64_t k = 0; k < n; k++) m[k] = !(std::fabs(s[k] - 1.0f) <= 1e-3f);
        if (!hidden) return;
        const float* const h = hidden->v.data() + line * n;
        for (int64_t k = 0; k < n; k++) m[k] = m[k] | uint8_t(int(std::nearbyint(h[k])) & 1);
    };
    Extrema out;
    out.field = "single_stream";
    out.kind = "regions";
    std::vector<Cell> cand;
    std::vector<float> radius;
    bool done = false;
    if (streams.dim == 3) {
        const int64_t n0 = streams.n0, n1 = streams.n1, n2 = streams.n2;
        std::unique_ptr<uint16_t[]> d2(new uint16_t[size_t(streams.size())]);     // (every value written: no zero fill)
        done = distance2_16(n0, n1, n2, fr.periodic, line_mask, d2.get());
        clock.mark("single_stream_distance");
        if (done) {
            // (the squares' order is the distances', whose float32 values differ: they are below 2^16)
            const double least = std::floor(std::max(min_radius_cells, 0.0) * std::max(min_radius_cells, 0.0) * (1 - 1e-6));
            std::vector<Cell> all;
            done = find_box_extrema<true>(d2.get(), n0, n1, n2, footprint, fr.periodic ? Edge::wrap : Edge::reflect,
                                          uint16_t(std::min(least, 65535.0)), all);
            for (const Cell& c : all) {
                const float r = float(std::sqrt(double(d2[size_t((c[0] * n1 + c[1]) * n2 + c[2])])));
                if (double(r) >= min_radius_cells) cand.push_back(c), radius.push_back(r);
            }
        }
    }
    if (!done) {
        Grid<uint8_t> multi(streams.dim, streams.n0, streams.n1, streams.n2);
        const int64_t len = streams.dim == 3 ? streams.n2 : streams.n1, lines = multi.size() / std::max<int64_t>(1, len);
#pragma omp parallel for schedule(static)
        for (int64_t l = 0; l < lines; l++) line_mask(l, &multi.v[size_t(l * len)]);
        // no wall to measure from: no region (every cell would be as far as any other, and each of them a candidate)
        if (std::none_of(multi.v.begin(), multi.v.end(), [](uint8_t m) { return m != 0; })) return out;
        const Grid<float> dist = distance_to(multi, fr.periodic);
        cand.clear(), radius.clear();
        for (const Cell& c : local_extrema(dist, footprint, fr.periodic, true)) {
            const float r = dist(c[0], c[1], fr.dim == 3 ? c[2] : 0);
            if (std::isfinite(r) && double(r) >= min_radius_cells) cand.push_back(c), radius.push_back(r);
        }
    }
    clock.mark("single_stream_candidates");
    std::vector<size_t> order(cand.size());
    std::iota(order.begin(), order.end(), size_t(0));
    auto rad = [&](size_t i) { return radius[i]; };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rad(a) > rad(b); });
    const double n = double(fr.n);
    auto within = [&](const Cell& c, size_t k) {
        double ss = 0.0;
        for (int a = 0; a < 3; a++) {
            double d = double(c[size_t(a)] - out.coords[k][size_t(a)]);
            if (fr.periodic) d -= n * std::nearbyint(d / n);
            ss += d * d;
        }
        return std::sqrt(ss) < double(out.radius_cells[k]);
    };
    if (order.empty()) {                            // no candidate: no region (and no buckets to make)
        clock.mark("single_stream_kept");
        return out;
    }
    // a candidate inside a kept region lies within the largest radius (the first one's) of its centre: the kept
    // centres in buckets at least that wide (and at most 128 a side: a few MB of empty buckets, not GB, where every
    // region is small), and a candidate asks its own bucket and the ones beside it (whether ANY kept region holds it:
    // the order the regions are asked in, and so the buckets' width, changes nothing)
    const double rmax = std::max(1.0, double(rad(order[0])));
    int64_t nb[3] = {1, 1, 1}, ext[3] = {streams.n0, streams.n1, streams.n2};
    for (int a = 0; a < streams.dim; a++)
        nb[a] = std::clamp<int64_t>(int64_t(double(ext[a]) / (rmax + 1.0)), 1, 128);
    auto bucket = [&](const Cell& c, int a) { return std::min(nb[a] - 1, c[size_t(a)] * nb[a] / std::max<int64_t>(1, ext[a])); };
    std::vector<std::vector<uint32_t>> buckets(size_t(nb[0] * nb[1] * nb[2]));
    std::vector<int64_t> near[3];
    for (size_t i : order) {
        const Cell& c = cand[i];
        for (int a = 0; a < 3; a++) {               // the bucket indices beside c's along each axis, each once
            near[a].clear();
            const int64_t b = bucket(c, a);
            for (int64_t o = -1; o <= 1; o++) {
                int64_t q = b + o;
                if (q < 0 || q >= nb[a]) {
                    if (!fr.periodic) continue;
                    q = (q + nb[a]) % nb[a];
                }
                if (std::find(near[a].begin(), near[a].end(), q) == near[a].end()) near[a].push_back(q);
            }
        }
        bool inside = false;
        for (int64_t q0 : near[0])
            for (int64_t q1 : near[1])
                for (int64_t q2 : near[2]) {
                    for (uint32_t k : buckets[size_t((q0 * nb[1] + q1) * nb[2] + q2)])
                        if (within(c, k)) {
                            inside = true;
                            break;
                        }
                    if (inside) goto decided;
                }
    decided:
        if (inside) continue;
        buckets[size_t((bucket(c, 0) * nb[1] + bucket(c, 1)) * nb[2] + bucket(c, 2))].push_back(uint32_t(out.coords.size()));
        out.coords.push_back(c);
        out.radius_cells.push_back(rad(i));
        out.values.push_back(rad(i));
    }
    clock.mark("single_stream_kept");
    return out;
}

}  // namespace lamina
