// How the Explore tab draws a plane: see explore_view.h.
#include "explore_view.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

#include "../base/line_filter.h"
#include "../base/ndfilter.h"
#include "../grids/spectral.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../base/util.h"

namespace lamina::explore {

namespace {

#include "explore_luts.inc"

constexpr const char* kFolded = "folded\n";

// numpy's 10.0 ** x is libm's pow (a constant base lets Apple's clang call __exp10, an ulp off at times)
double pow10(double x) {
    static volatile double ten = 10.0;
    const double base = ten;
    return std::pow(base, x);
}

}  // namespace

Plane make_plane(int64_t rows, int64_t cols) { return Plane(2, rows, cols, 1); }

const std::vector<std::string>& cmap_names() {
    static const std::vector<std::string> n = [] {
        std::vector<std::string> v;
        for (const auto& [name, _] : kLuts) v.push_back(name);
        return v;
    }();
    return n;
}

std::string folded_cmap(const std::string& a, const std::string& b) { return kFolded + a + "\n" + b; }

const NamedColours* named_colours(const std::string& cmap) {
    static const std::map<std::string, NamedColours> all = [] {
        // the caustic skeleton's colours (python/plot/plot_caustic_skeleton.py), light to dark
        auto magma = [](double x) {
            const auto& t = lut("magma");
            const size_t i = 3 * size_t(x * 256);
            return std::array<uint8_t, 3>{t[i], t[i + 1], t[i + 2]};
        };
        const std::array<uint8_t, 3> c[4] = {magma(0.78), magma(0.56), magma(0.34), magma(0.12)};
        std::map<std::string, NamedColours> m;
        m["classes"] = {{"0", "1 (wall)", "2 (filament)", "3 (node)"}, {c[0], c[1], c[2], c[3]}};
        m["classes2d"] = {{"0", "1 (filament)", "2 (node)"}, {c[0], c[2], c[3]}};
        m["flag"] = {{"no", "yes"}, {{235, 235, 235}, c[2]}};
        m["fold_class"] = {{"void", "wall", "filament", "halo"}, {c[0], c[1], c[2], c[3]}};
        m["nexus_class"] = {{"void", "wall", "filament", "node"}, {c[0], c[1], c[2], c[3]}};
        // beside a density map, whose bright is dense: the voids nearly white, the nodes dark
        const std::vector<std::array<uint8_t, 3>> w = {{238, 241, 246}, {143, 193, 227}, {242, 165, 65}, {140, 28, 43}};
        m["web"] = {{"void", "wall", "filament", "node"}, w};
        m["web_halos"] = {{"void", "wall", "filament", "node or halo"}, w};
        return m;
    }();
    if (cmap.rfind(kFolded, 0) == 0) {
        static std::mutex& lock = *new std::mutex;       // (never destroyed: a thread may still draw at exit)
        static std::map<std::string, NamedColours>& made = *new std::map<std::string, NamedColours>;
        const std::lock_guard<std::mutex> l(lock);
        auto [at, anew] = made.try_emplace(cmap);
        if (anew) {
            const size_t from = std::string(kFolded).size(), split = std::min(cmap.find('\n', from), cmap.size() - 1);
            at->second = {{"neither", "both", cmap.substr(from, split - from) + " only", cmap.substr(split + 1) + " only"},
                          {{244, 245, 248}, {185, 191, 202}, {43, 111, 208}, {224, 57, 43}}};
        }
        return &at->second;
    }
    const auto it = all.find(cmap);
    return it == all.end() ? nullptr : &it->second;
}

std::array<uint8_t, 768> lut_over(const std::string& cmap, double lo, double hi) {
    const NamedColours* c = named_colours(cmap);
    if (!c) return lut(cmap);
    std::array<uint8_t, 768> t{};
    for (int i = 0; i < 256; i++) {
        const double v = lo + (i + 0.5) / 256.0 * (hi - lo);
        const auto& rgb = c->rgb[size_t(std::clamp<double>(std::floor(v + 0.5), 0, double(c->rgb.size()) - 1))];
        std::copy(rgb.begin(), rgb.end(), t.begin() + 3 * i);
    }
    return t;
}

const std::array<uint8_t, 768>& lut(const std::string& cmap) {
    for (const auto& [name, t] : kLuts)
        if (name == cmap) return t;
    if (const NamedColours* c = named_colours(cmap)) {
        static std::mutex m;
        static std::map<std::string, std::array<uint8_t, 768>> made;
        std::lock_guard<std::mutex> l(m);
        auto it = made.find(cmap);
        if (it == made.end()) it = made.emplace(cmap, lut_over(cmap, c->range().first, c->range().second)).first;
        return it->second;
    }
    static const std::array<uint8_t, 768> grey = [] {
        std::array<uint8_t, 768> g{};
        for (int i = 0; i < 256; i++) {
            const double x = double(i) / 255.0;          // np.linspace(0, 1, 256)
            const auto u = uint8_t(x * 255 + 0.5);
            g[size_t(3 * i)] = g[size_t(3 * i + 1)] = g[size_t(3 * i + 2)] = u;
        }
        return g;
    }();
    return grey;
}

std::vector<double> scaled(std::vector<double> values, bool log, bool floor_others) {
    if (!log) return values;
    const int64_t n = int64_t(values.size());
    std::vector<double>& d = values;           // (in place: each value read before it is written)
    const double* in = values.data();
    double* out = d.data();
    if (!floor_others) {
#pragma omp parallel for schedule(static) if (n > (1 << 16))
        for (int64_t i = 0; i < n; i++) out[i] = in[i] > 0 ? std::log10(in[i]) : std::numeric_limits<double>::quiet_NaN();
        return d;
    }
    double floor = std::numeric_limits<double>::infinity();
    bool any = false;
#pragma omp parallel for schedule(static) reduction(min : floor) reduction(|| : any) if (n > (1 << 16))
    for (int64_t i = 0; i < n; i++)
        if (in[i] > 0) {
            any = true;
            floor = std::min(floor, in[i]);
        }
    if (!any) floor = 1.0;
    // (OpenMP starts each thread's minimum at the largest finite double, not +inf: when the only positive values are
    // +inf the floor must stay +inf, as the serial loop and Python give)
    if (floor == std::numeric_limits<double>::max() && std::none_of(in, in + n, [](double v) {
            return v == std::numeric_limits<double>::max();
        }))
        floor = std::numeric_limits<double>::infinity();
#pragma omp parallel for schedule(static) if (n > (1 << 16))
    for (int64_t i = 0; i < n; i++) {
        double v = in[i];
        if (!(v > 0)) v = std::isnan(v) ? v : floor;
        out[i] = std::log10(v);
    }
    return d;
}

std::pair<double, double> range_of(const std::vector<double>& data, double clip_lo, double clip_hi, bool symmetric) {
    return range_of(data.data(), int64_t(data.size()), clip_lo, clip_hi, symmetric);
}

std::pair<double, double> range_of(const double* data, int64_t n, double clip_lo, double clip_hi, bool symmetric) {
    double vmin = 0.0, vmax = 1.0;
    const auto p = finite_percentiles(data, n, {clip_lo, clip_hi});
    if (!std::isnan(p[0])) {                    // (NaN: no finite value)
        vmin = p[0];
        vmax = p[1];
    }
    if (symmetric) {
        double m = std::max(std::fabs(vmin), std::fabs(vmax));
        if (m == 0.0) {
            for (int64_t i = 0; i < n; i++)
                if (std::isfinite(data[i])) m = std::max(m, std::fabs(data[i]));
            if (m == 0.0) m = 1.0;
        }
        vmin = -m;
        vmax = m;
    }
    if (!(vmax > vmin)) vmax = vmin + 1.0;
    return {vmin, vmax};
}

std::pair<double, double> value_range(const std::vector<double>& values, bool log, double clip_lo, double clip_hi,
                                      bool symmetric, bool nodata) {
    if (log && !(nodata && !symmetric)) return range_of(scaled(values, log, !nodata), clip_lo, clip_hi, symmetric);
    return value_range(values.data(), int64_t(values.size()), log, clip_lo, clip_hi, symmetric, nodata);
}

std::pair<double, double> value_range(const double* values, int64_t n, bool log, double clip_lo, double clip_hi,
                                      bool symmetric, bool nodata) {
    if (!log) return range_of(values, n, clip_lo, clip_hi, symmetric);
    if (nodata && !symmetric) {
        // log10 of the positive values (the rest no value): the percentiles of their logs, found among the values
        // themselves (log10 keeps their order) -- the same numbers, without a log for every value
        const auto p = finite_percentiles(values, n, {clip_lo, clip_hi}, true, [](double x) { return std::log10(x); });
        double vmin = 0.0, vmax = 1.0;
        if (!std::isnan(p[0])) vmin = p[0], vmax = p[1];
        if (!(vmax > vmin)) vmax = vmin + 1.0;
        return {vmin, vmax};
    }
    return range_of(scaled(std::vector<double>(values, values + n), log, !nodata), clip_lo, clip_hi, symmetric);
}

Colored colorize(std::vector<double> values, const std::string& cmap, bool log, double clip_lo, double clip_hi,
                 bool symmetric, std::optional<std::pair<double, double>> vrange, bool nodata) {
    const std::vector<double> data = scaled(std::move(values), log, !nodata);
    double vmin, vmax;
    if (vrange) {
        vmin = vrange->first;
        vmax = vrange->second;
        if (symmetric) {
            double m = std::max(std::fabs(vmin), std::fabs(vmax));
            if (m == 0.0) m = 1.0;
            vmin = -m;
            vmax = m;
        }
        if (!(vmax > vmin)) vmax = vmin + 1.0;
    } else {
        std::tie(vmin, vmax) = range_of(data, clip_lo, clip_hi, symmetric);
    }
    const auto& t = lut(cmap);
    Colored c;
    c.vmin = vmin;
    c.vmax = vmax;
    c.rgb.resize(data.size() * 3);
    const double span = vmax - vmin;
    const int64_t n = int64_t(data.size());
    int64_t nodata_n = 0;
    uint8_t* rgb = c.rgb.data();
#pragma omp parallel for schedule(static) reduction(+ : nodata_n) if (n > (1 << 16))
    for (int64_t i = 0; i < n; i++) {
        if (nodata && std::isnan(data[size_t(i)])) {
            for (int q = 0; q < 3; q++) rgb[3 * i + q] = kNoDataRgb[size_t(q)];
            nodata_n++;
            continue;
        }
        double x = (data[size_t(i)] - vmin) / span * 255.0;
        x = std::isnan(x) ? x : std::min(std::max(x, 0.0), 255.0);
        const size_t k = std::isfinite(x) ? size_t(uint8_t(x)) : 0;
        rgb[3 * i] = t[3 * k];
        rgb[3 * i + 1] = t[3 * k + 1];
        rgb[3 * i + 2] = t[3 * k + 2];
    }
    c.nodata = nodata_n;
    return c;
}

void smooth(Plane& p, double sigma, bool wrap) {
    if (sigma > 0) gaussian_filter(p, sigma, wrap ? Edge::wrap : Edge::reflect);
}

void smooth2(Plane& p, double sigma_rows, double sigma_cols, bool wrap) {
    if (sigma_rows == sigma_cols) return smooth(p, sigma_rows, wrap);
    gaussian_filter_axes(p, {sigma_rows, sigma_cols, 0.0}, wrap ? Edge::wrap : Edge::reflect);
}

namespace {
int64_t fft_size(int64_t n) {                  // the smallest 2^a 3^b 5^c 7^d >= n
    for (int64_t m = std::max<int64_t>(1, n);; m++) {
        int64_t r = m;
        for (int64_t f : {2, 3, 5, 7})
            while (r % f == 0) r /= f;
        if (r == 1) return m;
    }
}

// the spectrum of the Gaussian's weights wrapped on a circle of n cells: sum_j w_j cos(2 pi f j / n) (real: they are
// symmetric), f = 0 .. n / 2
std::vector<double> wrapped_kernel(const std::vector<double>& w, int64_t n) {
    constexpr int W = BatchFftD::W;
    const int64_t lw = int64_t(w.size()) / 2;
    const BatchFftD fft{int(n)};
    AlignedArray<double> x(size_t(2 * W * n)), work(size_t(2 * W * n));
    std::fill_n(x.data(), 2 * W * n, 0.0);
    for (int64_t j = -lw; j <= lw; j++) x.data()[2 * W * (((j % n) + n) % n)] += w[size_t(j + lw)];
    const double* r = fft.forward(x.data(), work.data());
    std::vector<double> K(static_cast<size_t>(n / 2 + 1));
    for (int64_t f = 0; f <= n / 2; f++) K[size_t(f)] = r[2 * W * f];
    return K;
}

void gauss_axis_fft(Plane& p, int axis, double sigma, Edge edge) {
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P;
    const std::vector<double> w = gaussian_weights(sigma);
    const int64_t lw = int64_t(w.size()) / 2;
    const int64_t n = axis == 0 ? p.n0 : p.n1, lines = axis == 0 ? p.n1 : p.n0;
    const int64_t stride = axis == 0 ? p.n1 : 1, step = axis == 0 ? 1 : p.n1;   // along a line; between lines
    const int64_t L = n + 2 * lw, M = fft_size(L);
    const Filter filter(M, wrapped_kernel(w, M));
    const bool fma = scipy_fma();
    std::vector<int64_t> from(static_cast<size_t>(L));      // the line with its edge extension
    for (int64_t t = 0; t < L; t++) from[size_t(t)] = extend_index(t - lw, n, edge);
#pragma omp parallel
    {
        AlignedArray<double> x(filter.buffer()), work(filter.buffer());
        std::vector<double> line, y;
#pragma omp for schedule(static)
        for (int64_t l0 = 0; l0 < lines; l0 += P) {
            const int64_t m = std::min(P, lines - l0);
            double* const v = p.v.data() + l0 * step;
            double* const in = x.data();
            for (int64_t t = 0; t < L; t++) {
                const double* a = v + from[size_t(t)] * stride;
                for (int64_t l = 0; l < P; l++) in[P * t + l] = l < m ? a[l * step] : 0.0;
            }
            bool finite[P];
            std::fill_n(finite, P, true);
            for (int64_t t = lw; t < lw + n; t++)
                for (int64_t l = 0; l < m; l++) finite[l] = finite[l] && std::isfinite(in[P * t + l]);
            if (std::any_of(finite, finite + m, [](bool f) { return !f; })) {   // scipy's sums (a NaN stays within
                line.resize(size_t(L)), y.resize(size_t(n));                    // 4 sigma): the line left out
                for (int64_t l = 0; l < m; l++) {
                    if (finite[l]) continue;
                    for (int64_t t = 0; t < L; t++) line[size_t(t)] = in[P * t + l], in[P * t + l] = 0.0;
                    if (fma) detail::corr_sym_rows<true>(line.data() + lw, 1, n, w.data(), lw, y.data());
                    else detail::corr_sym_rows<false>(line.data() + lw, 1, n, w.data(), lw, y.data());
                    for (int64_t i = 0; i < n; i++) v[l * step + i * stride] = y[size_t(i)];
                }
            }
            std::fill(in + P * L, in + P * M, 0.0);
            const double* r = filter.apply(in, work.data()) + P * lw;
            for (int64_t i = 0; i < n; i++)
                for (int64_t l = 0; l < m; l++)
                    if (finite[l]) v[l * step + i * stride] = r[P * i + l];
        }
    }
}
}  // namespace

void smooth2_fft(Plane& p, double sigma_rows, double sigma_cols, bool wrap, double fft_above) {
    if (!(fft_above > 0) || (!(sigma_rows > fft_above) && !(sigma_cols > fft_above)))
        return smooth2(p, sigma_rows, sigma_cols, wrap);
    const Edge edge = wrap ? Edge::wrap : Edge::reflect;
    const double s[2] = {sigma_rows, sigma_cols};
    for (int axis = 0; axis < 2; axis++) {                // axis 0 first, as scipy
        if (!(s[axis] > 0) || (axis == 0 ? p.n0 : p.n1) < 1) continue;
        if (s[axis] > fft_above) {
            gauss_axis_fft(p, axis, s[axis], edge);
        } else {
            std::array<double, 3> one{0.0, 0.0, 0.0};
            one[size_t(axis)] = s[axis];
            gaussian_filter_axes(p, one, edge);
        }
    }
}

bool smooth_periodic_fft(const double* in, int64_t n0, int64_t n1, double sigma, double* out) {
    if (!(sigma > 0)) {
        if (out != in) std::copy(in, in + n0 * n1, out);
        return true;
    }
    for (int64_t i = 0; i < n0 * n1; i++)
        if (!std::isfinite(in[i])) return false;
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P, kPad = 16;
    struct Work {                               // the last sigma's filters (a range's planes share them), the arrays
        double sigma = 0;
        int64_t n0 = 0, n1 = 0;
        std::unique_ptr<Filter> f0, f1;
        AlignedArray<double> x, work;
        std::vector<double> part;
    };
    thread_local Work t;
    if (t.sigma != sigma || t.n0 != n0 || t.n1 != n1) {
        const std::vector<double> w = gaussian_weights(sigma);
        t.f0 = std::make_unique<Filter>(n0, wrapped_kernel(w, n0));
        t.f1 = std::make_unique<Filter>(n1, wrapped_kernel(w, n1));
        t.x = AlignedArray<double>(std::max(t.f0->buffer(), t.f1->buffer()));
        t.work = AlignedArray<double>(std::max(t.f0->buffer(), t.f1->buffer()));
        t.part.resize(size_t(n0 * (n1 + kPad)));
        t.sigma = sigma, t.n0 = n0, t.n1 = n1;
    }
    // its rows, into a copy whose rows are a little longer (a column's values would fall on the same few places of the
    // cache), then its columns
    const int64_t s = n1 + kPad;
    double* const part = t.part.data();
    double* const x = t.x.data();
    for (int64_t i = 0; i < n0; i += P) {
        lines_in<P>(in + i * n1, n1, n1, n0 - i, x);
        lines_out<P>(t.f1->apply(x, t.work.data()), n1, n0 - i, part + i * s, s);
    }
    for (int64_t k = 0; k < n1; k += P) {
        const int64_t m = std::min(P, n1 - k);
        for (int64_t i = 0; i < n0; i++)
            for (int64_t l = 0; l < P; l++) x[P * i + l] = l < m ? part[i * s + k + l] : 0.0;
        const double* r = t.f0->apply(x, t.work.data());
        for (int64_t i = 0; i < n0; i++)
            for (int64_t l = 0; l < m; l++) out[i * n1 + k + l] = r[P * i + l];
    }
    return true;
}

namespace {
// per target index along one axis: the source indices and their overlap weights (summing to 1)
struct Taps {
    std::vector<int64_t> start;
    std::vector<std::vector<double>> w;
};
Taps taps(int64_t n, int64_t tn) {
    Taps t;
    const double s = double(n) / double(tn);
    for (int64_t x = 0; x < tn; x++) {
        const double a = double(x) * s, b = double(x + 1) * s;
        const int64_t i0 = int64_t(std::floor(a)), i1 = std::min(n, int64_t(std::ceil(b)));
        std::vector<double> w;
        for (int64_t i = i0; i < i1; i++) w.push_back((std::min(b, double(i + 1)) - std::max(a, double(i))) / s);
        t.start.push_back(i0);
        t.w.push_back(std::move(w));
    }
    return t;
}
}  // namespace

std::vector<uint8_t> area_downscale(const std::vector<uint8_t>& rgb, int64_t w, int64_t h, int64_t tw, int64_t th) {
    if (rgb.size() != size_t(w * h * 3))
        throw std::runtime_error("a picture of " + std::to_string(w) + " x " + std::to_string(h) +
                                 " cannot shrink to " + std::to_string(tw) + " x " + std::to_string(th));
    return area_downscale(rgb.data(), 3 * w, 0, 0, w, h, tw, th);
}

// (each output row on its own, in parallel: its source rows shrunk along x, then summed over its taps in their order --
// every value the same sums as before, without a whole picture of doubles in between)
std::vector<uint8_t> area_downscale(const uint8_t* rgb, int64_t stride, int64_t x0, int64_t y0, int64_t w, int64_t h,
                                    int64_t tw, int64_t th) {
    if (tw <= 0 || th <= 0 || w <= 0 || h <= 0 || tw > w || th > h)
        throw std::runtime_error("a picture of " + std::to_string(w) + " x " + std::to_string(h) +
                                 " cannot shrink to " + std::to_string(tw) + " x " + std::to_string(th));
    const Taps tx = taps(w, tw), ty = taps(h, th);
    std::vector<uint8_t> out(size_t(tw * th * 3));
#pragma omp parallel
    {
        std::vector<double> row(size_t(tw * 3)), acc(size_t(tw * 3));
#pragma omp for schedule(static)
        for (int64_t y = 0; y < th; y++) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t k = 0; k < ty.w[size_t(y)].size(); k++) {
                const int64_t sy = ty.start[size_t(y)] + int64_t(k);
                const uint8_t* src = rgb + (y0 + sy) * stride + x0 * 3;
                for (int64_t x = 0; x < tw; x++) {
                    double r = 0, g = 0, b = 0;
                    const std::vector<double>& wx = tx.w[size_t(x)];
                    const uint8_t* s0 = src + tx.start[size_t(x)] * 3;
                    for (size_t j = 0; j < wx.size(); j++) {
                        const double wt = wx[j];
                        r += wt * double(s0[3 * j]);
                        g += wt * double(s0[3 * j + 1]);
                        b += wt * double(s0[3 * j + 2]);
                    }
                    row[size_t(3 * x)] = r, row[size_t(3 * x + 1)] = g, row[size_t(3 * x + 2)] = b;
                }
                const double wy = ty.w[size_t(y)][k];
                for (int64_t q = 0; q < tw * 3; q++) acc[size_t(q)] += wy * row[size_t(q)];
            }
            uint8_t* o = out.data() + y * tw * 3;
            for (int64_t q = 0; q < tw * 3; q++)
                o[q] = uint8_t(std::min(255.0, std::max(0.0, std::nearbyint(acc[size_t(q)]))));
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ ticks
std::vector<double> nice_ticks(double lo, double hi, int n, bool integer) {
    if (!(std::isfinite(lo) && std::isfinite(hi)) || hi <= lo || n < 1) return {};
    const double raw = (hi - lo) / n;
    const double mag = pow10(std::floor(std::log10(raw)));
    std::vector<double> steps;
    for (double m : {1.0, 2.0, 2.5, 5.0, 10.0}) {
        if (integer && m == 2.5) continue;
        double st = m * mag;
        if (integer) st = std::max(st, 1.0);
        steps.push_back(st);
    }
    double step = steps[0], best = std::fabs(std::log(steps[0] / raw));
    for (size_t i = 1; i < steps.size(); i++) {
        const double d = std::fabs(std::log(steps[i] / raw));
        if (d < best) {
            best = d;
            step = steps[i];
        }
    }
    const auto k0 = int64_t(std::ceil(lo / step - 1e-9)), k1 = int64_t(std::floor(hi / step + 1e-9));
    const int digits = std::max(0, 2 - int(std::floor(std::log10(step))));
    std::vector<double> out;
    for (int64_t k = k0; k <= k1; k++) out.push_back(py_round(double(k) * step, digits) + 0.0);
    return out;
}

std::string tick_text(double v, const std::vector<double>& ticks) {
    if (ticks.size() > 1) {
        double mn = std::numeric_limits<double>::infinity();
        for (size_t i = 1; i < ticks.size(); i++) mn = std::min(mn, std::fabs(ticks[i] - ticks[i - 1]));
        const double step = std::strtod(fmt_g(mn, 3).c_str(), nullptr);
        if (step >= 1e5 || step <= 0) return fmt_g(v, 3);
        int d = 12;
        for (int k = 0; k < 13; k++) {
            const double s = step * pow10(double(k));
            if (std::fabs(s - std::nearbyint(s)) < 1e-6 * std::max(1.0, s)) {
                d = k;
                break;
            }
        }
        char b[64];
        std::snprintf(b, sizeof b, "%.*f", d, v);
        return b;
    }
    return fmt_g(v, 3);
}

double nice_length(double span, double frac) {
    if (!(std::isfinite(span) && span > 0)) return 0.0;
    const double target = frac * span;
    const double mag = pow10(std::floor(std::log10(target)));
    double best = mag, bd = std::fabs(std::log(mag / target));
    for (double m : {2.0, 5.0, 10.0}) {
        const double c = m * mag, d = std::fabs(std::log(c / target));
        if (d < bd) {
            bd = d;
            best = c;
        }
    }
    return best;
}

std::string decade_text(int64_t k) {
    if (k == 0) return "1";
    if (k == 1) return "10";
    static const char* const sup[] = {"⁰", "¹", "²", "³", "⁴",
                                      "⁵", "⁶", "⁷", "⁸", "⁹"};
    std::string s = "10";
    for (char c : std::to_string(k)) s += c == '-' ? "⁻" : sup[c - '0'];
    return s;
}

std::vector<std::pair<double, std::string>> colorbar_ticks(double lo, double hi, bool log, int n) {
    std::vector<std::pair<double, std::string>> out;
    if (log) {
        std::vector<int64_t> ks;
        for (auto k = int64_t(std::ceil(lo - 1e-9)); k <= int64_t(std::floor(hi + 1e-9)); k++) ks.push_back(k);
        if (ks.size() >= 3) {
            const auto every = std::max<int64_t>(1, int64_t(std::ceil(double(ks.size()) / n)));
            for (int64_t k : ks)
                if (py_mod(k, every) == 0) out.emplace_back(double(k), decade_text(k));
            return out;
        }
        for (auto k = int64_t(std::floor(lo)) - 1; k < int64_t(std::ceil(hi)) + 1; k++)
            for (int m : {1, 2, 5}) {
                const double v = std::log10(double(m)) + double(k);
                if (lo - 1e-9 <= v && v <= hi + 1e-9) out.emplace_back(v, fmt_g(double(m) * pow10(double(k)), 6));
            }
        if (out.size() >= 2) return out;
        out.clear();
        for (double v : nice_ticks(lo, hi, n)) out.emplace_back(v, fmt_g(pow10(v), 3));
        return out;
    }
    const auto ticks = nice_ticks(lo, hi, n);
    for (double v : ticks) out.emplace_back(v, tick_text(v, ticks));
    return out;
}

bool stream_bands(const std::string& field, const std::string& cmap, bool log) {
    return field == "streams" && cmap == "streams" && !log;
}

std::vector<std::pair<double, std::string>> band_ticks(const std::string& cmap, double lo, double hi, bool log) {
    if (cmap != "streams" || log || lo != kStreamRange.first || hi != kStreamRange.second) return {};
    return {{1, "1"}, {3, "3"}, {5, "5"}, {7, "7"}, {9, "9"}, {11, "≥ 11"}};
}

double lightness(double density, double lo, double hi, double floor) {
    const double x = density > 0 ? (std::log10(density) - lo) / std::max(hi - lo, 1e-12) : 0.0;
    return floor + (1 - floor) * std::pow(std::isfinite(x) ? std::clamp(x, 0.0, 1.0) : 0.0, kLightPower);
}

void full_bright(uint8_t* rgb) {
    const int most = std::max({rgb[0], rgb[1], rgb[2]});
    if (most > 0)
        for (int c = 0; c < 3; c++) rgb[c] = uint8_t((rgb[c] * 510 + most) / (2 * most));
}

std::array<uint8_t, 768> full_bright(std::array<uint8_t, 768> t) {
    for (size_t k = 0; k < 256; k++) full_bright(t.data() + 3 * k);
    return t;
}

std::vector<std::pair<double, std::string>> light_ticks(double lo, double hi) {
    std::vector<std::pair<double, std::string>> out;
    for (const auto& steps : {std::vector<int>{1}, std::vector<int>{1, 3}, std::vector<int>{1, 2, 5}}) {
        out.clear();
        for (auto k = int64_t(std::floor(lo)) - 1; k <= int64_t(std::ceil(hi)); k++)
            for (int m : steps) {
                const double v = std::log10(double(m)) + double(k);
                if (lo - 1e-9 <= v && v <= hi + 1e-9) out.emplace_back(v, fmt_g(double(m) * pow10(double(k)), 6));
            }
        if (out.size() >= 2) break;
    }
    while (out.size() > 4)                        // (every other decade)
        for (size_t k = 1; k < out.size(); k++) out.erase(out.begin() + std::ptrdiff_t(k));
    return out;
}

}  // namespace lamina::explore
