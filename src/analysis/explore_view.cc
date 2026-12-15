// How the Explore tab draws a plane: see explore_view.h.
#include "explore_view.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <limits>
#include <map>

#include "ndfilter.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "util.h"

namespace lamina::explore {

namespace {

#include "explore_luts.inc"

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

const std::array<uint8_t, 768>& lut(const std::string& cmap) {
    for (const auto& [name, t] : kLuts)
        if (name == cmap) return t;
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

std::vector<double> scaled(const std::vector<double>& values, bool log, bool floor_others) {
    std::vector<double> d = values;
    if (!log) return d;
    if (!floor_others) {
        for (double& v : d) v = v > 0 ? std::log10(v) : std::numeric_limits<double>::quiet_NaN();
        return d;
    }
    double floor = std::numeric_limits<double>::infinity();
    bool any = false;
    for (double v : d)
        if (v > 0) {
            any = true;
            floor = std::min(floor, v);
        }
    if (!any) floor = 1.0;
    for (double& v : d) {
        if (!(v > 0)) v = std::isnan(v) ? v : floor;
        v = std::log10(v);
    }
    return d;
}

std::pair<double, double> range_of(const std::vector<double>& data, double clip_lo, double clip_hi, bool symmetric) {
    std::vector<double> finite;
    finite.reserve(data.size());
    for (double v : data)
        if (std::isfinite(v)) finite.push_back(v);
    double vmin = 0.0, vmax = 1.0;
    if (!finite.empty()) {
        std::vector<double> f = finite;
        const auto p = np_percentiles(f, {clip_lo, clip_hi});
        vmin = p[0];
        vmax = p[1];
    }
    if (symmetric) {
        double m = std::max(std::fabs(vmin), std::fabs(vmax));
        if (m == 0.0) {
            for (double v : finite) m = std::max(m, std::fabs(v));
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
    return range_of(scaled(values, log, !nodata), clip_lo, clip_hi, symmetric);
}

Colored colorize(const std::vector<double>& values, const std::string& cmap, bool log, double clip_lo, double clip_hi,
                 bool symmetric, std::optional<std::pair<double, double>> vrange, bool nodata) {
    if (cmap == kWebCmap) {
        log = symmetric = false;
        vrange = std::pair<double, double>{kWebRange[0], kWebRange[1]};
    }
    const std::vector<double> data = scaled(values, log, !nodata);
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
    for (size_t i = 0; i < data.size(); i++) {
        if (nodata && std::isnan(data[i])) {
            for (int q = 0; q < 3; q++) c.rgb[3 * i + size_t(q)] = kNoDataRgb[size_t(q)];
            c.nodata++;
            continue;
        }
        double x = (data[i] - vmin) / span * 255.0;
        x = std::isnan(x) ? x : std::min(std::max(x, 0.0), 255.0);
        const size_t k = std::isfinite(x) ? size_t(uint8_t(x)) : 0;
        c.rgb[3 * i] = t[3 * k];
        c.rgb[3 * i + 1] = t[3 * k + 1];
        c.rgb[3 * i + 2] = t[3 * k + 2];
    }
    return c;
}

void smooth(Plane& p, double sigma, bool wrap) {
    if (sigma > 0) gaussian_filter(p, sigma, wrap ? Edge::wrap : Edge::reflect);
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
    if (tw <= 0 || th <= 0 || w <= 0 || h <= 0 || tw > w || th > h || rgb.size() != size_t(w * h * 3))
        throw std::runtime_error("area_downscale: a picture of " + std::to_string(w) + " x " + std::to_string(h) +
                                 " cannot shrink to " + std::to_string(tw) + " x " + std::to_string(th));
    const Taps tx = taps(w, tw), ty = taps(h, th);
    std::vector<double> rows(size_t(h * tw * 3), 0.0);       // each source row shrunk along x
    for (int64_t y = 0; y < h; y++)
        for (int64_t x = 0; x < tw; x++)
            for (size_t k = 0; k < tx.w[size_t(x)].size(); k++) {
                const double wt = tx.w[size_t(x)][k];
                const size_t src = size_t((y * w + tx.start[size_t(x)] + int64_t(k)) * 3);
                for (int c = 0; c < 3; c++) rows[size_t((y * tw + x) * 3 + c)] += wt * double(rgb[src + size_t(c)]);
            }
    std::vector<uint8_t> out(size_t(tw * th * 3));
    for (int64_t y = 0; y < th; y++)
        for (int64_t x = 0; x < tw; x++)
            for (int c = 0; c < 3; c++) {
                double v = 0;
                for (size_t k = 0; k < ty.w[size_t(y)].size(); k++)
                    v += ty.w[size_t(y)][k] * rows[size_t(((ty.start[size_t(y)] + int64_t(k)) * tw + x) * 3 + c)];
                out[size_t((y * tw + x) * 3 + c)] = uint8_t(std::min(255.0, std::max(0.0, std::nearbyint(v))));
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

}  // namespace lamina::explore
