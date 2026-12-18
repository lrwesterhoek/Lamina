#include "extrema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "ndfilter.h"
#include "util.h"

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
    Grid<uint8_t> multi(streams.dim, streams.n0, streams.n1, streams.n2);
    const int64_t cells = multi.size();
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < cells; c++) {
        const size_t i = size_t(c);
        bool single = std::fabs(streams.v[i] - 1.0f) <= 1e-3f;
        if (hidden) single = single && ((int(std::nearbyint(hidden->v[i])) & 1) == 0);
        multi.v[i] = single ? 0 : 1;
    }
    clock.mark("single_stream_mask");
    Grid<float> dist = distance_to(multi, fr.periodic);
    multi.release();
    clock.mark("single_stream_distance");
    Extrema out;
    out.field = "single_stream";
    out.kind = "regions";
    std::vector<Cell> cand;
    for (const Cell& c : local_extrema(dist, footprint, fr.periodic, true)) {
        const float r = dist(c[0], c[1], fr.dim == 3 ? c[2] : 0);
        if (std::isfinite(r) && double(r) >= min_radius_cells) cand.push_back(c);
    }
    clock.mark("single_stream_candidates");
    std::vector<size_t> order(cand.size());
    std::iota(order.begin(), order.end(), size_t(0));
    auto rad = [&](size_t i) { return dist(cand[i][0], cand[i][1], fr.dim == 3 ? cand[i][2] : 0); };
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
