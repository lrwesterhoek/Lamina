#include "extrema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "ndfilter.h"

namespace lamina {

namespace {

constexpr double kFar = 1e20;   // "no source": large and finite, so the envelope arithmetic stays finite

// Felzenszwalb & Huttenlocher's 1D squared distance transform of f (length n) into d; v, z are scratch.
void dt1d(const double* f, int64_t n, double* d, std::vector<int64_t>& v, std::vector<double>& z) {
    v.assign(size_t(n), 0);
    z.assign(size_t(n + 1), 0.0);
    int64_t k = 0;
    v[0] = 0;
    z[0] = -std::numeric_limits<double>::infinity();
    z[1] = std::numeric_limits<double>::infinity();
    auto meet = [&](int64_t q, int64_t p) {
        return ((f[q] + double(q) * double(q)) - (f[p] + double(p) * double(p))) / (2.0 * double(q - p));
    };
    for (int64_t q = 1; q < n; q++) {
        double s = meet(q, v[size_t(k)]);
        while (s <= z[size_t(k)]) {          // z[0] = -inf ends it
            k--;
            s = meet(q, v[size_t(k)]);
        }
        k++;
        v[size_t(k)] = q;
        z[size_t(k)] = s;
        z[size_t(k + 1)] = std::numeric_limits<double>::infinity();
    }
    k = 0;
    for (int64_t q = 0; q < n; q++) {
        while (z[size_t(k + 1)] < double(q)) k++;
        const int64_t p = v[size_t(k)];
        d[q] = double(q - p) * double(q - p) + f[p];
    }
}

}  // namespace

Extrema smoothed_maxima(Grid<float>& g, const Frame& fr, double sigma_cells, int footprint, const std::string& field,
                        float floor) {
    gaussian_filter(g, sigma_cells, fr.periodic ? Edge::wrap : Edge::reflect);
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
    Grid<double> d2(dim, source.n0, source.n1, source.n2);
    for (size_t i = 0; i < d2.v.size(); i++) d2.v[i] = source.v[i] ? 0.0 : kFar;
    for (int axis = 0; axis < dim; axis++) {
        const int64_t len = source.extent(axis);
        const int64_t ext = periodic ? 3 * len : len;
        const int64_t n1 = source.n1, n2 = source.n2;
        const int64_t lines = d2.size() / len;
#pragma omp parallel
        {
            std::vector<double> f(static_cast<size_t>(ext)), d(static_cast<size_t>(ext));
            std::vector<int64_t> v;
            std::vector<double> z;
#pragma omp for schedule(static)
            for (int64_t L = 0; L < lines; L++) {
                // the line's first cell and stride
                int64_t base, stride;
                if (axis == 2) {
                    base = L * n2, stride = 1;
                } else if (axis == 1) {
                    base = (L / n2) * n1 * n2 + (L % n2), stride = n2;
                } else {
                    base = L, stride = n1 * n2;
                }
                for (int64_t i = 0; i < ext; i++) f[size_t(i)] = d2.v[size_t(base + (i % len) * stride)];
                dt1d(f.data(), ext, d.data(), v, z);
                const int64_t off = periodic ? len : 0;
                for (int64_t i = 0; i < len; i++) d2.v[size_t(base + i * stride)] = std::min(d[size_t(i + off)], kFar);
            }
        }
    }
    Grid<float> out(dim, source.n0, source.n1, source.n2);
    for (size_t i = 0; i < out.v.size(); i++)
        out.v[i] = d2.v[i] >= kFar * 0.5 ? std::numeric_limits<float>::infinity() : float(std::sqrt(d2.v[i]));
    return out;
}

Extrema single_stream_regions(const Grid<float>& streams, const Grid<float>* hidden, const Frame& fr, int footprint,
                              double min_radius_cells) {
    Grid<uint8_t> multi(streams.dim, streams.n0, streams.n1, streams.n2);
    for (size_t i = 0; i < multi.v.size(); i++) {
        bool single = std::fabs(streams.v[i] - 1.0f) <= 1e-3f;
        if (hidden) single = single && ((int(std::nearbyint(hidden->v[i])) & 1) == 0);
        multi.v[i] = single ? 0 : 1;
    }
    Grid<float> dist = distance_to(multi, fr.periodic);
    multi.release();
    Extrema out;
    out.field = "single_stream";
    out.kind = "regions";
    std::vector<Cell> cand;
    for (const Cell& c : local_extrema(dist, footprint, fr.periodic, true)) {
        const float r = dist(c[0], c[1], fr.dim == 3 ? c[2] : 0);
        if (std::isfinite(r) && double(r) >= min_radius_cells) cand.push_back(c);
    }
    std::vector<size_t> order(cand.size());
    std::iota(order.begin(), order.end(), size_t(0));
    auto rad = [&](size_t i) { return dist(cand[i][0], cand[i][1], fr.dim == 3 ? cand[i][2] : 0); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rad(a) > rad(b); });
    const double n = double(fr.n);
    for (size_t i : order) {
        bool inside = false;
        for (size_t k = 0; k < out.coords.size() && !inside; k++) {
            double ss = 0.0;
            for (int a = 0; a < 3; a++) {
                double d = double(cand[i][size_t(a)] - out.coords[k][size_t(a)]);
                if (fr.periodic) d -= n * std::nearbyint(d / n);
                ss += d * d;
            }
            inside = std::sqrt(ss) < double(out.radius_cells[k]);
        }
        if (inside) continue;
        out.coords.push_back(cand[i]);
        out.radius_cells.push_back(rad(i));
        out.values.push_back(rad(i));
    }
    return out;
}

}  // namespace lamina
