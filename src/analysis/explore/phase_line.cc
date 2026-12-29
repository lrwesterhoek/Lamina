#include "phase_line.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <tuple>

#include "coarse_preview.h"
#include "explore_server.h"
#include "../base/npstats.h"
#include "../grids/query_client.h"
#include "../base/util.h"

namespace lamina::explore::phase {

namespace {

// the direction in which the points lie closest together and how flat they lie (0: a ball or a thread, 1: a sheet), from
// their second moments (xx xy xz yy yz zz)
struct Sheet {
    std::array<double, 3> normal{};
    double flat = 0;
};
Sheet sheet_of(const std::array<double, 6>& m) {
    double value[3], axis[3][3];                             // (the largest first)
    sym3_eigen(m.data(), value, axis);
    return {{axis[2][0], axis[2][1], axis[2][2]}, value[1] > 0 ? 1 - std::sqrt(std::max(0.0, value[2]) / value[1]) : 0};
}

struct Stretch {                           // a folded run of cells on a line through the window
    double thick = 0, three = 0;           // Mpc; the share of its cells with three streams
    double inner = 0, outer = 0;           // the single-stream runs beside it (Mpc): the void's side, the other
    int along = 0, i = 0, j = 0;           // the line: its cells along the other two axes
    double mid = 0;                        // the middle of the run (cells, from the window's first)
};

}  // namespace

std::optional<Wall> find_wall(const std::shared_ptr<const OutputSet>& full, const std::array<double, 3>& centre, double radius,
                              vol::Progress* progress) {
    if (!full || full->dim != 3 || !full->box || !(radius > 0)) return std::nullopt;
    // off a coarser copy of the grid where that has cells enough: the window of a large void in a 4096^3 grid is 30 GB
    std::shared_ptr<const OutputSet> o = full;
    std::vector<int> levels = kCoarseLevels;
    std::sort(levels.begin(), levels.end());
    for (const int level : levels) {
        if (level * 3.4 * radius < 0.75 * kWallCells * full->length()[0]) continue;
        if (const auto c = coarse_output(full, level); c && c->has("streams")) {
            o = c;
            break;
        }
    }
    const auto low = o->lo(), side = o->length();
    vol::V3 lo, hi;
    for (size_t a = 0; a < 3; a++) {
        const double reach = std::min(1.7 * radius, 0.5 * side[a] - 1.01 * o->cell(int(a)));
        lo[a] = centre[a] - reach, hi[a] = centre[a] + reach;
    }
    const vol::Average s = vol::average_window(o, "streams", "", lo, hi, kWallCells, progress);
    const std::array<int, 3> n{int(s.shape[0]), int(s.shape[1]), int(s.shape[2])};
    const double h = (s.hi[0] - s.lo[0]) / n[0];
    std::vector<uint8_t> folded(size_t(s.size()));           // (an average of 1, 3, 5, ... over a cell or more)
    for (size_t k = 0; k < folded.size(); k++) folded[k] = s.values[k] > 2.f;
    const std::array<int64_t, 3> step{int64_t(n[1]) * n[2], n[2], 1};
    std::array<double, 3> c;                                 // the void's centre in cells
    for (size_t a = 0; a < 3; a++) c[a] = (centre[a] - s.lo[a]) / h - 0.5;

    // every line along x or y (a picture's horizontal axis is one of the two) that passes near the void's middle: the
    // folded runs on it
    std::vector<Stretch> found;
    const int apart = std::max(1, int(std::lround(radius / 18 / h)));
    const double near = 0.7 * radius / h;
    for (int d = 0; d < 2; d++) {
        const int a = d == 0 ? 1 : 0, b = 2, N = n[size_t(d)];
        for (int i = std::max(0, int(c[size_t(a)] - near)); i < n[size_t(a)]; i += apart)
            for (int j = std::max(0, int(c[size_t(b)] - near)); j < n[size_t(b)]; j += apart) {
                if (std::hypot(i - c[size_t(a)], j - c[size_t(b)]) > near) continue;
                const int64_t at = i * step[size_t(a)] + j * step[size_t(b)], dt = step[size_t(d)];
                int before = 0;                              // where the last run ended
                for (int t = 0; t < N;) {
                    if (!folded[size_t(at + t * dt)]) {
                        t++;
                        continue;
                    }
                    int e = t, three = 0;
                    for (; e < N && folded[size_t(at + e * dt)]; e++) three += s.values[at + e * dt] < 3.6f;
                    int after = e;
                    while (after < N && !folded[size_t(at + after * dt)]) after++;
                    if (t > 0 && e < N) {
                        Stretch r;
                        r.thick = (e - t) * h, r.three = double(three) / (e - t);
                        r.along = d, r.i = i, r.j = j, r.mid = 0.5 * (t + e) - 0.5;
                        r.inner = (t - before) * h, r.outer = (after - e) * h;
                        if (r.mid < c[size_t(d)]) std::swap(r.inner, r.outer);
                        const double place = std::fmod(std::fmod(s.lo[size_t(d)] + (r.mid + 0.5) * h - low[size_t(d)], side[size_t(d)]) + side[size_t(d)], side[size_t(d)]);
                        if (place > 1.5 * r.thick && place < side[size_t(d)] - 1.5 * r.thick) found.push_back(r);     // (not across the box's face)
                    }
                    before = e, t = after;
                }
            }
    }

    // the best of them: a thick wall of three streams, flat, crossed straight, the void's one stream before it and one
    // stream behind it. Where there is none so clear, one with less room beside it
    for (const double strict : {1.0, 0.4, 0.0}) {
        std::vector<Stretch> good;
        for (const Stretch& r : found)
            if (r.inner >= 0.4 * strict * radius && r.outer >= strict * std::max(r.thick, 0.2 * radius) && r.three > 0) good.push_back(r);
        const size_t most = std::min<size_t>(good.size(), 400);
        // (through a flat wall many are equally good: the nearest to the void's middle first, in whole cells)
        const auto order = [&](const Stretch& r) {
            const double x = r.i - c[r.along == 0 ? 1 : 0], y = r.j - c[2];
            return std::tuple(-r.thick * r.three, int64_t(x * x + y * y), r.along, r.i, r.j, r.mid);
        };
        std::partial_sort(good.begin(), good.begin() + std::ptrdiff_t(most), good.end(),
                          [&](const Stretch& p, const Stretch& q) { return order(p) < order(q); });
        double best = 0;
        std::optional<Wall> wall;
        for (size_t k = 0; k < most; k++) {
            if (progress && progress->cancel) throw vol::Cancelled();
            const Stretch& r = good[k];
            const int d = r.along, a = d == 0 ? 1 : 0;
            std::array<double, 3> p{};
            p[size_t(d)] = r.mid, p[size_t(a)] = r.i, p[2] = r.j;
            // the folded cells around it: how they lie
            const double ball = std::max(1.5 * r.thick, 0.28 * radius) / h;
            const int skip = std::max(1, int(ball / 14));
            std::array<double, 3> sum{};
            std::array<double, 6> two{};
            int64_t m = 0;
            std::array<int, 3> u, w;
            for (size_t x = 0; x < 3; x++) u[x] = std::max(0, int(std::ceil(p[x] - ball))), w[x] = std::min(n[x] - 1, int(std::floor(p[x] + ball)));
            for (int x = u[0]; x <= w[0]; x += skip)
                for (int y = u[1]; y <= w[1]; y += skip)
                    for (int z = u[2]; z <= w[2]; z += skip) {
                        const double q[3] = {x - p[0], y - p[1], z - p[2]};
                        if (!folded[size_t(x * step[0] + y * step[1] + z)] || q[0] * q[0] + q[1] * q[1] + q[2] * q[2] > ball * ball) continue;
                        m++;
                        for (size_t f = 0, g = 0; f < 3; f++) {
                            sum[f] += q[f];
                            for (size_t e = f; e < 3; e++) two[g++] += q[f] * q[e];
                        }
                    }
            if (m < 10) continue;
            for (size_t f = 0, g = 0; f < 3; f++)
                for (size_t e = f; e < 3; e++, g++) two[g] = two[g] / double(m) - sum[f] * sum[e] / double(m * m);
            const Sheet sheet = sheet_of(two);
            const double square = std::fabs(sheet.normal[size_t(d)]);
            const double score = std::min(r.thick, 0.45 * radius) * r.three * std::pow(square, 4) * sheet.flat *
                                 (0.2 + 0.8 * std::min(1.0, r.outer / (1.5 * r.thick)));
            if (!(score > best * (1 + 1e-9))) continue;                              // (nor may the last digits choose)
            best = score;
            Wall out;
            out.along = d;
            // the slice that holds the line and, of the two along x, the wall's normal best
            out.axis = d == 1 ? 0 : std::fabs(sheet.normal[1]) < std::fabs(sheet.normal[2]) ? 1 : 2;
            for (size_t x = 0; x < 3; x++) {
                const double at = s.lo[x] + (p[x] + 0.5) * h - low[x];
                out.at[x] = low[x] + at - side[x] * std::floor(at / side[x]);
            }
            out.thick = r.thick, out.normal = sheet.normal;
            out.angle = std::asin(std::min(1.0, square)) * 180 / M_PI;
            out.width = std::max(8 * r.thick, 1.1 * radius);
            wall = out;
        }
        if (wall) return wall;
    }
    return std::nullopt;
}

Window window_of(const OutputSet& o, const Wall& w) {
    const auto low = o.lo(), side = o.length();
    const size_t x = size_t(w.along), y = size_t(w.along == 0 ? (w.axis == 1 ? 2 : 1) : 2);
    Window out;
    const auto put = [&](std::array<double, 2>& e, size_t a, double size) {
        size = std::min(size, side[a]);
        e[0] = std::clamp(w.at[a] - 0.5 * size, low[a], low[a] + side[a] - size);
        e[1] = e[0] + size;
    };
    put(out.x, x, w.width);
    put(out.y, y, kWindowAspect * (out.x[1] - out.x[0]));
    return out;
}

double particle_spacing(const OutputSet& o, const std::string& snapshot) {
    if (o.dim != 3) return 0;
    const double box = simulation_box(o);
    if (!(box > 0)) return 0;
    if (o.run && o.run->particles > 0) return box / double(o.run->particles);
    const double n = snapshot.empty() ? 0 : dark_particles(snapshot);
    return n > 0 ? box / std::cbrt(n) : 0;
}

// ------------------------------------------------------------------------------------------------ the line
std::vector<double> Line::first(int n) const {
    std::vector<double> x(size_t(std::max(2, n)));
    for (size_t k = 0; k < x.size(); k++) x[k] = x0_ + (x1_ - x0_) * (double(k) + 0.5) / double(x.size());
    return x;
}

void Line::add(const std::vector<double>& x, const PointFields& f, size_t from) {
    if (!f.per_stream || f.offsets.size() < from + x.size() + 1 || f.dim != 3) return;
    std::vector<Point> more(x.size());
    for (size_t k = 0; k < x.size(); k++) {
        more[k].x = x[k];
        for (uint64_t s = f.offsets[from + k]; s < f.offsets[from + k + 1]; s++)
            more[k].s.push_back({f.stream_velocity[size_t(3 * s) + size_t(along_)], f.stream_density[size_t(s)]});
        std::sort(more[k].s.begin(), more[k].s.end());
        streams_ += more[k].s.size();
    }
    const auto left = [](const Point& a, const Point& b) { return a.x < b.x; };
    std::sort(more.begin(), more.end(), left);
    std::vector<Point> all;
    all.reserve(p_.size() + more.size());
    std::merge(std::make_move_iterator(p_.begin()), std::make_move_iterator(p_.end()), std::make_move_iterator(more.begin()),
               std::make_move_iterator(more.end()), std::back_inserter(all), left);
    p_ = std::move(all);
}

std::vector<double> Line::next(double share, size_t most) const {
    double lo = 0, hi = 0;
    bool any = false;
    for (const Point& p : p_)
        for (const auto& s : p.s) lo = any ? std::min(lo, s[0]) : s[0], hi = any ? std::max(hi, s[0]) : s[0], any = true;
    const double jump = share * (hi - lo);
    std::vector<double> out;
    if (!(jump > 0)) return out;
    const double least = 1e-6 * (x1_ - x0_);                 // (closer together no picture tells them apart)
    for (size_t k = 0; k + 1 < p_.size(); k++) {
        const Point &a = p_[k], &b = p_[k + 1];
        if (b.x - a.x < least) continue;
        int more = 0;
        if (a.s.size() != b.s.size()) {
            more = 3;
        } else {
            double far = 0;
            for (size_t s = 0; s < a.s.size(); s++) far = std::max(far, std::fabs(a.s[s][0] - b.s[s][0]));
            more = std::min(7, int(far / jump));
        }
        if (out.size() + size_t(more) > most) break;
        for (int m = 1; m <= more; m++) out.push_back(a.x + (b.x - a.x) * m / (more + 1));
    }
    return out;
}

std::vector<std::array<double, 2>> Line::folded() const {
    std::vector<std::array<double, 2>> out;
    bool in = false;
    for (size_t k = 0; k < p_.size(); k++) {
        const bool now = p_[k].s.size() >= 3;
        if (now && !in) out.push_back({k ? 0.5 * (p_[k - 1].x + p_[k].x) : x0_, x1_});
        if (!now && in) out.back()[1] = 0.5 * (p_[k - 1].x + p_[k].x);
        in = now;
    }
    return out;
}

Line::Dots Line::dots(double motion) const {
    std::vector<std::array<double, 3>> all;
    for (const Point& p : p_)
        for (const auto& s : p.s) all.push_back({s[1], p.x, s[0] - motion});
    std::sort(all.begin(), all.end());
    Dots d;
    for (const auto& a : all) d.density.push_back(a[0]), d.x.push_back(a[1]), d.v.push_back(a[2]);
    return d;
}

std::vector<std::pair<double, int>> Line::counts() const {
    std::vector<std::pair<double, int>> out;
    for (const Point& p : p_) out.emplace_back(p.x, int(p.s.size()));
    return out;
}

// ------------------------------------------------------------------------------------------------ the void's own motion
std::vector<double> ball_points(const OutputSet& o, const std::array<double, 3>& centre, double radius) {
    const int n = 7;                                         // to each side: some 1400 points
    const auto low = o.lo(), side = o.length();
    std::vector<double> x;
    for (int i = -n; i <= n; i++)
        for (int j = -n; j <= n; j++)
            for (int k = -n; k <= n; k++) {
                if (i * i + j * j + k * k > n * n) continue;
                const int at[3] = {i, j, k};
                for (size_t a = 0; a < 3; a++) {
                    const double p = centre[a] + radius * at[a] / n - low[a];
                    x.push_back(low[a] + p - side[a] * std::floor(p / side[a]));
                }
            }
    return x;
}

std::array<double, 3> mean_velocity(const PointFields& f, size_t from, size_t n) {
    std::array<double, 3> sum{};
    size_t m = 0;
    for (size_t k = from; k < from + n && k < f.n; k++) {
        double v[3];
        if (!mass_velocity(f, k, 3, v))
            for (size_t a = 0; a < 3; a++) v[a] = f.velocity[3 * k + a];
        if (!std::isfinite(v[0] + v[1] + v[2])) continue;
        m++;
        for (size_t a = 0; a < 3; a++) sum[a] += v[a];
    }
    for (double& v : sum) v = m ? v / double(m) : 0;
    return sum;
}

std::pair<double, double> density_range(const std::vector<double>& density) {
    std::vector<double> l;
    for (double d : density)
        if (d > 0 && std::isfinite(d)) l.push_back(std::log10(d));
    if (l.empty()) return {-1, 1};
    const auto at = [&](double share) {
        const auto k = l.begin() + std::ptrdiff_t(share * double(l.size() - 1));
        std::nth_element(l.begin(), k, l.end());
        return *k;
    };
    const double lo = 0.5 * std::floor(2 * at(0.01)), hi = 0.5 * std::ceil(2 * at(0.99));
    return {lo, std::max(hi, lo + 1)};
}

}  // namespace lamina::explore::phase
