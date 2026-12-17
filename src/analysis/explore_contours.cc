// Contour lines of an Explore map: see explore_contours.h.
#include "explore_contours.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <atomic>
#include <bit>

#include "explore_view.h"
#include "numpy_ops.h"

namespace lamina::explore::contours {

namespace {

constexpr double kSteps[3] = {1.0, 5.0, 10.0};

// the pieces of each marching-squares case (corners a = (i, j), b = (i+1, j), c = (i+1, j+1), d = (i, j+1); edges
// 0 = a-b, 1 = b-c, 2 = c-d, 3 = d-a); -1: none (0, 15) or a saddle (5, 10)
constexpr int kFirst[16][2] = {{-1, -1}, {3, 0}, {0, 1}, {3, 1}, {1, 2}, {-1, -1}, {0, 2}, {3, 2},
                               {2, 3},   {0, 2}, {-1, -1}, {1, 2}, {1, 3}, {0, 1},   {3, 0}, {-1, -1}};

double pow10(double x) {
    volatile double ten = 10.0;              // (no __exp10: Python's 10.0 ** x is pow)
    return std::pow(ten, x);
}

int digits(double step) { return step > 0 ? std::max(0, 3 - int(std::floor(std::log10(step)))) : 6; }

double level_of(double round_multiple, double g, double anchor) {
    char b[64];
    std::snprintf(b, sizeof b, "%.12g", anchor + round_multiple * g);
    return std::strtod(b, nullptr) + 0.0;
}

std::vector<double> ladder(double anchor, double step, double lo, double hi, int side, double g) {
    std::vector<double> out;
    if (step <= 0) return out;
    const double eps = 1e-9 * (hi - lo);
    const int64_t n = int64_t(std::floor(((side < 0) ? (anchor - lo) : (hi - anchor)) / (step * g))) + 1;
    const int d = digits(step);
    for (int64_t k = 1; k <= std::min<int64_t>(n, 100000); k++) {
        const double v = level_of(double(side) * py_round(double(k) * step, d), g, anchor);
        if (lo + eps < v && v < hi - eps) out.push_back(v);
    }
    return out;
}

}  // namespace

std::string why_not(const std::string& field, const std::string& cmap, bool /*compare*/) {
    if (field == "hidden_streams" || field == "caustic" || field == "caustic_class")
        return "No contours on a class map (caustic flags): its colours are classes";
    if (cmap == "tab10")
        return "No contours with a colour map of discrete colours (" + cmap + "): choose a continuous one";
    return "";
}

double nice_step(double raw) {
    if (!(std::isfinite(raw) && raw > 0)) return 0.0;
    const double mag = pow10(std::floor(std::log10(raw)));
    double best = 0, key = std::numeric_limits<double>::infinity();
    for (double m : kSteps) {
        const double st = m * mag, k = std::fabs(std::log(st / raw));
        if (k < key) key = k, best = st;
    }
    return best;
}

double factor(int detail, const std::string& field, bool compare) {
    detail = std::min(std::max(detail, kDetailMin), kDetailMax);
    if (detail == kDetail) return 1.0;
    const double end = detail < 0 ? (field == "density" && !compare ? 4.4 : 2.6) : kFinest;
    const double t = double(detail) / double(detail < 0 ? kDetailMin : kDetailMax);
    return 1.0 / (1.0 + t * (1.0 / end - 1.0));
}

int from_stop(double stop, const std::string& field) {
    const double old = pow10(-stop / 2.0);
    int best = kDetailMin;
    double k0 = std::numeric_limits<double>::infinity();
    int k1 = 0;
    for (int p = kDetailMin; p <= kDetailMax; p++) {
        const double a = std::fabs(std::log(factor(p, field) / old));
        if (a < k0 || (a == k0 && std::abs(p) < k1)) k0 = a, k1 = std::abs(p), best = p;
    }
    return best;
}

LevelPlan level_plan(const std::string& field, double lo, double hi, bool log, bool compare, int detail) {
    const double g = factor(detail, field, compare);
    LevelPlan plan;
    plan.factor = g;
    if (!(std::isfinite(lo) && std::isfinite(hi) && hi > lo)) return plan;
    if (field == "streams" && !compare) {
        const double top = log ? pow10(hi) : hi, bot = log ? pow10(lo) : lo;
        std::vector<double> evens;
        const double stop = std::floor(top) + 1.0;
        const int64_t count = stop > 2.0 ? int64_t(std::ceil((stop - 2.0) / 2.0)) : 0;
        for (int64_t i = 0; i < count; i++) {
            const double e = 2.0 + 2.0 * double(i);
            if (e > bot && e < top) evens.push_back(e);
        }
        const int64_t stride = std::max<int64_t>(1, int64_t(std::ceil(double(evens.size()) * g / kMaxStreamLines)));
        for (size_t i = 0; i < evens.size(); i += size_t(stride)) plan.levels.push_back(log ? std::log10(evens[i]) : evens[i]);
        plan.step = 2.0 * double(stride);
        return plan;
    }
    const std::optional<double> mean =
        field == "density" && !compare ? std::optional<double>(log ? 0.0 : 1.0) : std::nullopt;
    if (mean && lo < *mean && *mean < hi) {
        const int n_void = int(kLevels * kVoidShare);
        const double rule = nice_step((*mean - lo) / n_void);
        const double rule_above = nice_step(std::max((hi - *mean) / (kLevels - n_void), rule));
        auto below = ladder(*mean, rule, lo, hi, -1, g);
        std::reverse(below.begin(), below.end());
        plan.levels = below;
        plan.levels.push_back(*mean);
        for (double v : ladder(*mean, rule_above, lo, hi, +1, g)) plan.levels.push_back(v);
        plan.mean = mean;
        plan.below = rule * g;
        plan.above = rule_above * g;
        return plan;
    }
    const double step = nice_step((hi - lo) / (mean ? kLevels : kOther));
    if (step <= 0) return plan;
    const double anchor = mean ? *mean : 0.0;
    const double s = step * g, eps = 1e-9 * (hi - lo);
    const int d = digits(step);
    const int64_t k0 = int64_t(std::ceil((lo - anchor) / s)), k1 = int64_t(std::floor((hi - anchor) / s));
    for (int64_t k = k0; k <= std::min(k1, k0 + 100000); k++) {
        const double v = level_of(py_round(double(k) * step, d), g, anchor);
        if (lo + eps < v && v < hi - eps) plan.levels.push_back(v);
    }
    plan.step = s;
    return plan;
}

std::vector<Rgba> colours(const std::vector<double>& levels, double lo, double hi, const std::string& cmap,
                          double alpha) {
    const double span = hi > lo ? hi - lo : 1.0;
    const auto& table = lut(cmap);
    std::vector<Rgba> out;
    for (double lev : levels) {
        const double x = std::nearbyint((lev - lo) / span * 255.0);
        const int idx = std::isnan(x) ? 0 : int(std::min(std::max(x, 0.0), 255.0));
        const double r = table[size_t(idx * 3)] / 255.0, g = table[size_t(idx * 3 + 1)] / 255.0,
                     b = table[size_t(idx * 3 + 2)] / 255.0;
        const double lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
        const double c = lum >= kLight ? 0.0 : 1.0;
        out.push_back({c, c, c, alpha});
    }
    return out;
}

std::vector<std::array<double, 3>> solid_colours(const std::vector<double>& levels, double lo, double hi,
                                                 const std::string& cmap, double alpha) {
    const double span = hi > lo ? hi - lo : 1.0;
    const auto& table = lut(cmap);
    const auto line = colours(levels, lo, hi, cmap, alpha);
    std::vector<std::array<double, 3>> out;
    for (size_t k = 0; k < levels.size(); k++) {
        const double x = std::nearbyint((levels[k] - lo) / span * 255.0);
        const int idx = std::isnan(x) ? 0 : int(std::min(std::max(x, 0.0), 255.0));
        std::array<double, 3> c{};
        for (int a = 0; a < 3; a++)
            c[size_t(a)] = alpha * line[k][size_t(a)] + (1.0 - alpha) * (table[size_t(idx * 3 + a)] / 255.0);
        out.push_back(c);
    }
    return out;
}

namespace {

// marching squares on one level: pieces between edge crossings, each edge known by a key so pieces chain into lines.
// Corners a = (i, j), b = (i+1, j), c = (i+1, j+1), d = (i, j+1); edges 0 = a-b, 1 = b-c, 2 = c-d, 3 = d-a.
struct Tracer {
    const std::vector<double>& v;
    int64_t nr, nc;
    double L;
    int64_t pr = 0, pc = 0;   // periods in grid rows / columns (0: none); a wrapped axis repeats its first row/column
    // the same edge on the periodic grid: the repeated last row / column is the first
    int64_t canon(int64_t k) const {
        int64_t i = (k / 2) / nc, j = (k / 2) % nc;
        if (pr && i == pr) i = 0;
        if (pc && j == pc) j = 0;
        return 2 * (i * nc + j) + k % 2;
    }
    int64_t key(int edge, int64_t I, int64_t J) const {
        switch (edge) {
            case 0: return 2 * (I * nc + J);                  // (I, J) - (I+1, J)
            case 1: return 2 * ((I + 1) * nc + J) + 1;        // (I+1, J) - (I+1, J+1)
            case 2: return 2 * (I * nc + J + 1);              // (I, J+1) - (I+1, J+1)
            default: return 2 * (I * nc + J) + 1;             // (I, J) - (I, J+1)
        }
    }
    // the crossing on an edge, interpolated from its lower end (the same point from either cell)
    Point point(int64_t k) const {
        const int64_t base = k / 2;
        const int64_t i = base / nc, j = base % nc;
        const bool along_i = (k % 2) == 0;
        const int64_t qi = i + (along_i ? 1 : 0), qj = j + (along_i ? 0 : 1);
        const double vp = v[size_t(i * nc + j)], vq = v[size_t(qi * nc + qj)];
        double t = (L - vp) / (vq - vp);
        t = std::isfinite(t) ? std::min(std::max(t, 0.0), 1.0) : 0.5;
        return {double(i) + t * double(qi - i), double(j) + t * double(qj - j)};
    }
    // the pieces of level L in the cell (I, J) with corners a, b, c, d (finite), appended to out
    static void cell_pieces(double a, double b, double c, double d, double L, int64_t I, int64_t J, int64_t nc,
                            std::vector<std::array<int64_t, 2>>& out) {
        const int cs = int(a >= L) + 2 * int(b >= L) + 4 * int(c >= L) + 8 * int(d >= L);
        if (cs == 0 || cs == 15) return;
        auto key = [&](int edge) {
            switch (edge) {
                case 0: return 2 * (I * nc + J);
                case 1: return 2 * ((I + 1) * nc + J) + 1;
                case 2: return 2 * (I * nc + J + 1);
                default: return 2 * (I * nc + J) + 1;
            }
        };
        if (cs == 5 || cs == 10) {
            // the asymptotic decider: the bilinear surface's value at its saddle says which corners connect
            const double den = a + c - b - d;
            const double saddle = den != 0 ? (a * c - b * d) / den : 0.25 * (a + b + c + d);
            const bool x = (cs == 5) == (saddle >= L);        // cut off b and d
            out.push_back({key(x ? 0 : 3), key(x ? 1 : 0)});
            out.push_back({key(x ? 2 : 1), key(x ? 3 : 2)});
        } else {
            out.push_back({key(kFirst[cs][0]), key(kFirst[cs][1])});
        }
    }
    std::vector<std::array<int64_t, 2>> pieces() const {
        std::vector<std::array<int64_t, 2>> out;
        auto at = [&](int64_t i, int64_t j) { return v[size_t(i * nc + j)]; };
        for (int64_t I = 0; I + 1 < nr; I++)
            for (int64_t J = 0; J + 1 < nc; J++) {
                const double a = at(I, J), b = at(I + 1, J), c = at(I + 1, J + 1), d = at(I, J + 1);
                if (!(std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(d))) continue;
                cell_pieces(a, b, c, d, L, I, J, nc, out);
            }
        return out;
    }
};

// Every level's pieces in one pass over the cells (the same pieces in the same order as Tracer::pieces per level): a
// level crosses a cell only when min < L <= max of its corners, so a cell is looked at once whatever the number of
// levels (a map's 20-odd levels each scanning the whole grid cost most of a contoured slice's time). Rows in chunks
// side by side, each chunk's pieces appended in chunk order.
using Pieces = std::vector<std::array<int64_t, 2>>;
std::vector<Pieces> all_pieces(const std::vector<double>& v, int64_t nr, int64_t nc, const std::vector<double>& levels,
                               const std::atomic<bool>* cancel) {
    const size_t nl = levels.size();
    std::vector<size_t> order;                     // the finite levels, ascending
    for (size_t k = 0; k < nl; k++)
        if (std::isfinite(levels[k])) order.push_back(k);
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return levels[x] < levels[y]; });
    std::vector<double> sorted;
    for (size_t k : order) sorted.push_back(levels[k]);
    std::vector<Pieces> out(nl);
    if (nr < 2 || nc < 2 || order.empty()) return out;
    const int64_t rows = nr - 1;
    const int64_t chunks = std::min<int64_t>(rows, 64);
    std::vector<std::vector<Pieces>> part(static_cast<size_t>(chunks), std::vector<Pieces>(nl));
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t ch = 0; ch < chunks; ch++) {
        if (cancel && cancel->load(std::memory_order_relaxed)) continue;
        auto& mine = part[size_t(ch)];
        for (int64_t I = ch * rows / chunks; I < (ch + 1) * rows / chunks; I++) {
            const double* r0 = v.data() + I * nc;
            const double* r1 = r0 + nc;
            for (int64_t J = 0; J + 1 < nc; J++) {
                const double a = r0[J], b = r1[J], c = r1[J + 1], d = r0[J + 1];
                if (!(std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(d))) continue;
                const double lo = std::min(std::min(a, b), std::min(c, d)), hi = std::max(std::max(a, b), std::max(c, d));
                // the levels with lo < L <= hi
                size_t q = size_t(std::upper_bound(sorted.begin(), sorted.end(), lo) - sorted.begin());
                for (; q < sorted.size() && sorted[q] <= hi; q++)
                    Tracer::cell_pieces(a, b, c, d, sorted[q], I, J, nc, mine[order[q]]);
            }
        }
    }
    for (size_t k = 0; k < nl; k++) {
        size_t n = 0;
        for (const auto& pc : part) n += pc[k].size();
        out[k].reserve(n);
        for (const auto& pc : part) out[k].insert(out[k].end(), pc[k].begin(), pc[k].end());
    }
    return out;
}

// the pieces chained into lines: open ones from an end, then the closed loops. On a periodic grid a line runs on across
// the edge (its points unwrapped: they leave the grid and come back a period on); a loop round the torus stays open.
// The pieces at each crossed edge (the first and the second piece found there, -1: none): a bit per edge of the grid
// and a count of the bits before each word, so an edge's slot is found in constant time (a hash map of the edges cost
// seconds on a screen-sized grid of a crowded map)
class EdgeIndex {
public:
    EdgeIndex(const Tracer& tr, const std::vector<std::array<int64_t, 2>>& pcs) {
        bits_.assign(size_t((2 * tr.nr * tr.nc + 63) / 64), 0);
        for (const auto& pc : pcs)
            for (int e = 0; e < 2; e++) {
                const int64_t c = tr.canon(pc[size_t(e)]);
                bits_[size_t(c >> 6)] |= uint64_t(1) << (c & 63);
            }
        rank_.resize(bits_.size());
        int64_t n = 0;
        for (size_t w = 0; w < bits_.size(); w++) {
            rank_[w] = n;
            n += std::popcount(bits_[w]);
        }
        two_.assign(size_t(n), {-1, -1});
        for (size_t p = 0; p < pcs.size(); p++)
            for (int e = 0; e < 2; e++) {
                auto& t = two_[size_t(slot(tr.canon(pcs[p][size_t(e)])))];
                if (t[0] < 0) t[0] = int64_t(p);
                else t[1] = int64_t(p);
            }
    }
    const std::array<int64_t, 2>& operator[](int64_t c) const { return two_[size_t(slot(c))]; }

private:
    int64_t slot(int64_t c) const {
        const size_t w = size_t(c >> 6);
        return rank_[w] + std::popcount(bits_[w] & ((uint64_t(1) << (c & 63)) - 1));
    }
    std::vector<uint64_t> bits_;
    std::vector<int64_t> rank_;
    std::vector<std::array<int64_t, 2>> two_;
};

std::vector<Polyline> chain(const Tracer& tr, const Pieces& pcs) {
    const EdgeIndex at_edge(tr, pcs);
    std::vector<char> used(pcs.size(), 0);
    std::vector<Polyline> out;
    auto cell = [&](int64_t k) { return std::array<int64_t, 2>{(k / 2) / tr.nc, (k / 2) % tr.nc}; };
    auto walk = [&](int64_t p, int64_t from) {      // from: the unwrapped key of p's end the line starts at
        Polyline ln;
        double si = 0, sj = 0;                      // the unwrapping shift so far
        auto put = [&](int64_t k) {
            const Point q = tr.point(k);
            ln.pts.push_back({q[0] + si, q[1] + sj});
        };
        put(from);
        const int64_t start = tr.canon(from);
        int64_t entry = from;
        while (p >= 0 && !used[size_t(p)]) {
            used[size_t(p)] = 1;
            const int64_t exit = pcs[size_t(p)][0] == entry ? pcs[size_t(p)][1] : pcs[size_t(p)][0];
            put(exit);
            const int64_t ce = tr.canon(exit);
            const auto& two = at_edge[ce];
            const int64_t q = two[0] == p ? two[1] : two[0];
            if (q < 0) break;
            const int64_t next = tr.canon(pcs[size_t(q)][0]) == ce ? pcs[size_t(q)][0] : pcs[size_t(q)][1];
            const auto ex = cell(exit), nx = cell(next);
            if (used[size_t(q)]) {
                ln.closed = ce == start && si + double(ex[0] - nx[0]) == 0 && sj + double(ex[1] - nx[1]) == 0;
                break;
            }
            si += double(ex[0] - nx[0]), sj += double(ex[1] - nx[1]);
            entry = next;
            p = q;
        }
        if (ln.closed) ln.pts.pop_back();
        return ln;
    };
    for (size_t p = 0; p < pcs.size(); p++)
        for (int e = 0; e < 2 && !used[p]; e++)
            if (at_edge[tr.canon(pcs[p][e])][1] < 0) out.push_back(walk(int64_t(p), pcs[p][e]));
    for (size_t p = 0; p < pcs.size(); p++)
        if (!used[p]) out.push_back(walk(int64_t(p), pcs[p][0]));
    return out;
}
std::vector<Polyline> chain(const Tracer& tr) { return chain(tr, tr.pieces()); }

// an unwrapped line folded back onto the grid: cut where it crosses a periodic edge, each part carrying the
// neighbouring point from across the edge so both sides are drawn up to it
std::vector<Polyline> fold(Polyline ln, int64_t pr, int64_t pc) {
    if ((!pr && !pc) || ln.pts.empty()) return {std::move(ln)};
    auto home = [&](const Point& p) {
        return std::array<int64_t, 2>{pr ? int64_t(std::floor((p[0] + 0.5) / double(pr))) : 0,
                                      pc ? int64_t(std::floor((p[1] + 0.5) / double(pc))) : 0};
    };
    auto& v = ln.pts;
    double si = 0, sj = 0;                                   // a loop round the torus: its last point is the first a
    bool loop = ln.closed;                                   // period or more on
    if (!loop && v.size() > 2) {
        const double di = v.back()[0] - v.front()[0], dj = v.back()[1] - v.front()[1];
        const bool whole_i = pr ? std::fmod(di, double(pr)) == 0 : di == 0;
        const bool whole_j = pc ? std::fmod(dj, double(pc)) == 0 : dj == 0;
        if (whole_i && whole_j && (di != 0 || dj != 0)) {
            loop = true, si = di, sj = dj;
            v.pop_back();
        }
    }
    const size_t n = v.size();
    if (loop) {
        size_t k = 1;
        while (k < n && home(v[k]) == home(v[k - 1])) k++;
        if (k == n && si == 0 && sj == 0 && home(v[0]) == home(v[n - 1])) {
            const auto h = home(v[0]);
            for (auto& p : v) p = {p[0] - double(h[0] * pr), p[1] - double(h[1] * pc)};
            return {std::move(ln)};
        }
        if (k == n) k = 0;                                   // the change is across the loop's closing segment
        for (size_t i = 0; i < k; i++) v[i] = {v[i][0] + si, v[i][1] + sj};
        std::rotate(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
        v.push_back({v.front()[0] + si, v.front()[1] + sj});  // the closing segment: only the last part's neighbour
    }
    const size_t end = loop ? v.size() - 1 : v.size();
    ln.closed = false;
    std::vector<Polyline> parts;
    for (size_t a = 0; a < end;) {
        size_t b = a;
        const auto h = home(v[a]);
        while (b + 1 < v.size() && home(v[b + 1]) == h) b++;
        Polyline part;
        const size_t lo = a > 0 ? a - 1 : a, hi = b + 1 < v.size() ? b + 1 : b;
        if (a == 0 && loop)                                  // the loop's first part: its neighbour is the last point
            part.pts.push_back({v[end - 1][0] - si - double(h[0] * pr), v[end - 1][1] - sj - double(h[1] * pc)});
        for (size_t i = lo; i <= hi; i++) part.pts.push_back({v[i][0] - double(h[0] * pr), v[i][1] - double(h[1] * pc)});
        if (part.pts.size() > 1) parts.push_back(std::move(part));
        a = b + 1;
    }
    return parts;
}

void chaikin(Polyline& ln, int iters) {
    for (int it = 0; it < iters && ln.pts.size() > 2; it++) {
        std::vector<Point> o;
        const size_t n = ln.pts.size();
        if (!ln.closed) o.push_back(ln.pts.front());
        const size_t segs = ln.closed ? n : n - 1;
        for (size_t i = 0; i < segs; i++) {
            const Point& p = ln.pts[i];
            const Point& q = ln.pts[(i + 1) % n];
            o.push_back({0.75 * p[0] + 0.25 * q[0], 0.75 * p[1] + 0.25 * q[1]});
            o.push_back({0.25 * p[0] + 0.75 * q[0], 0.25 * p[1] + 0.75 * q[1]});
        }
        if (!ln.closed) o.push_back(ln.pts.back());
        ln.pts = std::move(o);
    }
}

double length_of(const Polyline& ln) {
    double s = 0;
    for (size_t i = 0; i + 1 < ln.pts.size(); i++) s += std::hypot(ln.pts[i + 1][0] - ln.pts[i][0], ln.pts[i + 1][1] - ln.pts[i][1]);
    if (ln.closed && ln.pts.size() > 1)
        s += std::hypot(ln.pts.front()[0] - ln.pts.back()[0], ln.pts.front()[1] - ln.pts.back()[1]);
    return s;
}

}  // namespace

std::vector<Polyline> trace_level(const std::vector<double>& values, int64_t rows, int64_t cols, double level) {
    if (rows < 2 || cols < 2 || !std::isfinite(level)) return {};
    return chain(Tracer{values, rows, cols, level});
}

Traced trace(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::vector<double>& levels,
             const TraceOptions& o) {
    Traced t;
    int64_t r0 = std::max<int64_t>(0, o.window.r0), r1 = o.window.r1 < 0 ? rows : std::min(rows, o.window.r1);
    int64_t c0 = std::max<int64_t>(0, o.window.c0), c1 = o.window.c1 < 0 ? cols : std::min(cols, o.window.c1);
    if (r1 - r0 < 1 || c1 - c0 < 1) {
        t.lines.resize(levels.size());
        return t;
    }
    int64_t f = std::max<int64_t>(1, std::max(r1 - r0, c1 - c0) / std::max<int64_t>(1, o.target));
    if (o.max_side > 0) f = std::max(f, (std::max(r1 - r0, c1 - c0) + o.max_side - 1) / o.max_side);
    t.factor = f;
    // one block of margin past the window (the lines run on to its edge), on block boundaries from the plane's origin
    r0 = std::max<int64_t>(0, (r0 / f - 1) * f), c0 = std::max<int64_t>(0, (c0 / f - 1) * f);
    r1 = std::min(rows, (r1 / f + 2) * f), c1 = std::min(cols, (c1 / f + 2) * f);
    const bool wrap_r = o.periodic && r0 == 0 && r1 == rows && rows % f == 0 && rows / f >= 2;
    const bool wrap_c = o.periodic && c0 == 0 && c1 == cols && cols % f == 0 && cols / f >= 2;
    const int64_t br = (r1 - r0 + f - 1) / f, bc = (c1 - c0 + f - 1) / f;
    const int64_t nr = br + (wrap_r ? 1 : 0), nc = bc + (wrap_c ? 1 : 0);
    std::vector<double> a(size_t(nr * nc));
#pragma omp parallel for schedule(static)
    for (int64_t I = 0; I < nr; I++)
        for (int64_t J = 0; J < nc; J++) {
            const int64_t bi = I % br, bj = J % bc;
            double sum = 0;
            int64_t cnt = 0;
            for (int64_t i = r0 + bi * f; i < std::min(r1, r0 + bi * f + f); i++)
                for (int64_t j = c0 + bj * f; j < std::min(c1, c0 + bj * f + f); j++) {
                    sum += plane[size_t(i * cols + j)];
                    cnt++;
                }
            a[size_t(I * nc + J)] = cnt ? sum / double(cnt) : std::numeric_limits<double>::quiet_NaN();
        }
    const double off_r = double(r0) + 0.5 * double(f - 1), off_c = double(c0) + 0.5 * double(f - 1);
    t.lines.resize(levels.size());          // the levels chained side by side (each its own lines: the same result)
    const std::vector<Pieces> pcs = all_pieces(a, nr, nc, levels, o.cancel);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < levels.size(); k++) {
        const double L = levels[k];
        std::vector<Polyline> lines;
        if (nr >= 2 && nc >= 2 && std::isfinite(L) && !(o.cancel && o.cancel->load(std::memory_order_relaxed)))
            for (auto& ln : chain(Tracer{a, nr, nc, L, wrap_r ? br : 0, wrap_c ? bc : 0}, pcs[k])) {
                chaikin(ln, o.smooth);
                for (auto& part : fold(std::move(ln), wrap_r ? br : 0, wrap_c ? bc : 0)) {
                    for (auto& p : part.pts) p = {off_r + p[0] * double(f), off_c + p[1] * double(f)};
                    lines.push_back(std::move(part));
                }
            }
        t.lines[k] = std::move(lines);
    }
    return t;
}

std::vector<Style> styles(const LevelPlan& plan, const std::vector<double>& levels, bool diverging, bool log) {
    std::optional<double> ref = plan.mean;
    if (!ref && diverging && !log) ref = 0.0;
    std::vector<Style> out;
    double span = 0;
    for (double l : levels) span = std::max(span, std::fabs(l));
    const double tiny = 1e-12 * (span > 0 ? span : 1.0);
    for (double l : levels) {
        Style s{kLineWidthPt, false};
        if (ref) {
            if (std::fabs(l - *ref) <= tiny) s.width = 2.0 * kLineWidthPt;
            else s.dashed = l < *ref;
        }
        out.push_back(s);
    }
    return out;
}

void thin(std::vector<std::vector<Polyline>>& lines, size_t ref, int64_t rows, int64_t cols, int64_t block,
          double px_per_cell, double min_px) {
    if (!(min_px > 0) || !(px_per_cell > 0) || lines.empty()) return;
    block = std::max<int64_t>(1, block);
    const int64_t br = (rows + block - 1) / block, bc = (cols + block - 1) / block;
    auto bucket = [&](const Point& a, const Point& b) {
        // the segment's middle, cell centres at whole numbers (lines folded past an edge: back into the plane)
        auto wrap = [](double x, int64_t n) {
            int64_t i = int64_t(std::floor(x + 0.5));
            i %= n;
            return i < 0 ? i + n : i;
        };
        const int64_t i = wrap(0.5 * (a[0] + b[0]), rows), j = wrap(0.5 * (a[1] + b[1]), cols);
        return size_t((i / block) * bc + j / block);
    };
    auto for_segments = [](const Polyline& ln, auto&& fn) {
        const size_t n = ln.pts.size();
        for (size_t i = 0; i + 1 < n; i++) fn(i, ln.pts[i], ln.pts[i + 1]);
        if (ln.closed && n > 2) fn(n - 1, ln.pts[n - 1], ln.pts[0]);
    };
    // how many levels cross each square (the levels side by side: a bit per square for the level a thread is on)
    std::vector<std::atomic<uint32_t>> count(size_t(br * bc));
    for (auto& c : count) c.store(0, std::memory_order_relaxed);
#pragma omp parallel
    {
        std::vector<uint64_t> seen(size_t((br * bc + 63) / 64), 0);
#pragma omp for schedule(dynamic, 1)
        for (size_t k = 0; k < lines.size(); k++) {
            std::fill(seen.begin(), seen.end(), 0);
            for (const Polyline& ln : lines[k])
                for_segments(ln, [&](size_t, const Point& a, const Point& b) {
                    const size_t q = bucket(a, b);
                    const uint64_t bit = uint64_t(1) << (q & 63);
                    if (!(seen[q >> 6] & bit)) {
                        seen[q >> 6] |= bit;
                        count[q].fetch_add(1, std::memory_order_relaxed);
                    }
                });
        }
    }
    const double side = double(block) * px_per_cell;
    std::vector<uint32_t> stride(count.size(), 1);
    bool any = false;
    for (size_t q = 0; q < count.size(); q++) {
        const uint32_t n = count[q].load(std::memory_order_relaxed);
        while (n && side * stride[q] / n < min_px && stride[q] < (1u << 30)) stride[q] *= 2;
        any = any || stride[q] > 1;
    }
    if (!any) return;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < lines.size(); k++) {
        if (k == ref) continue;
        const size_t d = k > ref ? k - ref : ref - k;
        std::vector<Polyline> out;
        for (const Polyline& ln : lines[k]) {
            const size_t n = ln.pts.size();
            const size_t segs = ln.closed && n > 2 ? n : (n ? n - 1 : 0);
            std::vector<char> keep(segs, 1);
            bool dropped = false;
            for_segments(ln, [&](size_t i, const Point& a, const Point& b) {
                keep[i] = d % stride[bucket(a, b)] == 0;
                dropped = dropped || !keep[i];
            });
            if (!dropped) {
                out.push_back(ln);
                continue;
            }
            // the kept runs of segments; a closed line starts after a dropped segment so no run is cut at its start
            size_t start = 0;
            if (ln.closed && n > 2)
                while (keep[start]) start++;
            Polyline cur;
            for (size_t s = 0; s < segs; s++) {
                const size_t i = (start + s) % segs;
                if (!keep[i]) {
                    if (cur.pts.size() >= 2) out.push_back(std::move(cur));
                    cur = Polyline{};
                    continue;
                }
                if (cur.pts.empty()) cur.pts.push_back(ln.pts[i]);
                cur.pts.push_back(ln.pts[(i + 1) % n]);
            }
            if (cur.pts.size() >= 2) out.push_back(std::move(cur));
        }
        lines[k] = std::move(out);
    }
}

std::vector<Label> labels(const std::vector<std::vector<Polyline>>& lines, const std::vector<double>& values,
                          double min_length, int per_level) {
    std::vector<Label> out;
    for (size_t k = 0; k < lines.size() && k < values.size(); k++) {
        std::vector<std::pair<double, size_t>> by;
        for (size_t i = 0; i < lines[k].size(); i++) by.push_back({length_of(lines[k][i]), i});
        std::stable_sort(by.begin(), by.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        char txt[64];
        std::snprintf(txt, sizeof txt, "%.3g", values[k]);
        for (int n = 0; n < per_level && n < int(by.size()) && by[size_t(n)].first >= min_length; n++) {
            const Polyline& ln = lines[k][by[size_t(n)].second];
            const double half = 0.5 * by[size_t(n)].first;
            double acc = 0;
            for (size_t i = 0; i + 1 < ln.pts.size(); i++) {
                const double di = ln.pts[i + 1][0] - ln.pts[i][0], dj = ln.pts[i + 1][1] - ln.pts[i][1];
                const double sl = std::hypot(di, dj);
                if (acc + sl >= half && sl > 0) {
                    const double t = (half - acc) / sl;
                    double ang = std::atan2(-dj, di) * 180.0 / M_PI;      // in the image: x = i, y = -j
                    if (ang > 90) ang -= 180;
                    if (ang <= -90) ang += 180;
                    out.push_back({ln.pts[i][0] + t * di, ln.pts[i][1] + t * dj, ang, txt, k});
                    break;
                }
                acc += sl;
            }
        }
    }
    return out;
}

std::optional<MapLines> map_lines(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::string& field,
                                  double lo, double hi, bool log, const std::string& cmap, bool compare, int detail,
                                  const TraceOptions& o) {
    if (!why_not(field, cmap, compare).empty()) return std::nullopt;
    MapLines m;
    m.plan = level_plan(field, lo, hi, log, compare, detail);
    if (m.plan.levels.empty()) return std::nullopt;
    m.levels = m.plan.levels;
    for (double l : m.levels) m.values.push_back(log ? pow10(l) : l);
    m.colours = colours(m.levels, lo, hi, cmap);
    m.styles = styles(m.plan, m.levels, o.diverging, log);
    Traced t = trace(scaled(plane, log), rows, cols, m.levels, o);
    if (o.cancel && o.cancel->load()) return std::nullopt;       // (cut short: thrown away)
    m.lines = std::move(t.lines);
    m.factor = t.factor;
    const int64_t wr = (o.window.r1 < 0 ? rows : o.window.r1) - o.window.r0;
    const int64_t wc = (o.window.c1 < 0 ? cols : o.window.c1) - o.window.c0;
    if (o.min_px > 0 && wr > 0 && wc > 0) {
        size_t ref = 0;             // the reference line: the thick one, else the first level
        for (size_t k = 0; k < m.styles.size(); k++)
            if (m.styles[k].width > m.styles[ref].width) ref = k;
        thin(m.lines, ref, rows, cols, t.factor, double(o.target) / double(std::max(wr, wc)), o.min_px);
    }
    if (o.labels) {
        m.labels = labels(m.lines, m.values, 0.15 * double(std::min(wr, wc)), 2);
    }
    m.rows = rows, m.cols = cols;
    m.log = log, m.compare = compare, m.field = field, m.detail = detail;
    return m;
}

std::vector<std::vector<Polyline>> image_lines(const MapLines& lines, double scale0, double scale1) {
    const double n1 = double(lines.cols);
    std::vector<std::vector<Polyline>> out;
    for (const auto& per : lines.lines) {
        std::vector<Polyline> o;
        for (const Polyline& ln : per) {
            Polyline q{{}, ln.closed};
            for (const Point& p : ln.pts) q.pts.push_back({(p[0] + 0.5) * scale0, (n1 - p[1] - 0.5) * scale1});
            o.push_back(std::move(q));
        }
        out.push_back(std::move(o));
    }
    return out;
}

std::string describe(const MapLines* lines) {
    if (!lines) return "";
    auto num = [](double v) {
        char b[64];
        std::snprintf(b, sizeof b, "%.4g", v);
        return std::string(b);
    };
    const size_t n = lines->levels.size();
    const std::string unit = lines->log ? "in log₁₀ " : "";
    const std::string head = std::to_string(n) + " contour line" + (n != 1 ? "s" : "") + " at the values marked on the bar";
    if (lines->field == "streams" && !lines->compare)
        return head + ": the even stream counts (each the edge between n − 1 and n + 1 streams)";
    if (lines->plan.mean)
        return head + ": every " + num(lines->plan.below) + " " + unit + "below the mean ρ/ρ̄ = 1, the mean "
               "itself, every " + num(lines->plan.above) + " " + unit + "above it";
    std::string s = head + ": every " + num(lines->plan.step) + " " + unit + "from " + num(lines->values.front()) +
                    " to " + num(lines->values.back());
    for (size_t p = 0; (p = s.find("  ", p)) != std::string::npos; p++) s.replace(p, 2, " ");   // str.replace: one pass
    return s;
}

// ------------------------------------------------------------------------------------- the 3D volume's shells
std::string shell_side(const std::string& field, const std::string& scalar_dataset) {
    if (field == "density") return "below";
    if (field == "divergence" || field == "divergence_streams") return "above";      // outflow: the voids' centres
    if (field == "scalar" && scalar_dataset == "Potential") return "above";
    return "";
}

std::optional<ShellPlan> shell_plan(const std::string& field, const std::string& side, const std::vector<double>& levels,
                                    const std::vector<int64_t>& counts, double lo, bool log, const std::string& cmap,
                                    std::optional<double> edge, int detail, std::optional<double> outer) {
    if (side.empty() || !why_not(field, cmap).empty() || levels.size() < 3 || counts.size() != levels.size())
        return std::nullopt;
    const bool up = side == "above";
    double total = 0;
    for (size_t i = 1; i < counts.size(); i++) total += double(counts[i]);
    if (!(total > 0)) return std::nullopt;
    const LevelPlan plan = level_plan(field, levels[1], levels.back(), log, false, detail);
    const double step = plan.mean ? plan.below : plan.step;
    const double anchor = plan.mean ? *plan.mean : 0.0;
    if (!(step > 0)) return std::nullopt;
    // the share of cells past each level (below it for minima, above it for maxima), and the far percentile
    std::vector<double> cum(levels.size(), 0.0);           // cells at levels <= i
    for (size_t i = 1; i < levels.size(); i++) cum[i] = cum[i - 1] + double(counts[i]);
    auto share_past = [&](double v) {
        double below = 0;                                   // cells below v (levels ascending)
        for (size_t i = 1; i < levels.size(); i++)
            if (levels[i] < v) below = cum[i];
        return up ? 1.0 - below / total : below / total;
    };
    auto percentile = [&](double pct) {                     // the level below which pct % of the cells lie
        const double want = pct / 100.0 * total;
        for (size_t i = 1; i < levels.size(); i++)
            if (cum[i] >= want) return levels[i];
        return levels.back();
    };
    std::vector<double> cand;
    for (double v : plan.levels) {
        if (plan.mean && !(up ? v > *plan.mean : v < *plan.mean)) continue;
        if (!plan.mean && !(up ? v > 0.0 : v < 0.0)) continue;
        if (outer && !(up ? v > *outer : v < *outer)) continue;
        if (edge) {
            if (!(up ? v < *edge : v > *edge)) continue;
        } else {
            const double far = percentile(up ? 100.0 - kShellLowPct : kShellLowPct);
            if (!(up ? v < far : v > far) || share_past(v) > kShellEnclosed) continue;
        }
        cand.push_back(v);
    }
    const double dq = levels.size() > 3 ? std::abs(levels[2] - levels[1]) : 0.0;
    if (!up) {                                              // a density's shells where the volume is clear
        std::vector<double> c2;
        for (double v : cand)
            if (v + dq < lo) c2.push_back(v);
        cand.swap(c2);
    }
    if (cand.empty()) return std::nullopt;
    int k = int(std::ceil(double(cand.size()) / kShells));
    auto index = [&](double v) { return int64_t(std::llround(std::abs(anchor - v) / step)); };
    while (k > 1) {
        bool any = false;
        for (double v : cand) any = any || index(v) % k == 0;
        if (any) break;
        k--;
    }
    std::vector<double> keep;
    for (double v : cand)
        if (index(v) % k == 0) keep.push_back(v);
    // the outermost first: the largest density level below the mean, the smallest divergence above 0
    std::sort(keep.begin(), keep.end(), [&](double a, double b) { return up ? a < b : a > b; });
    if (int(keep.size()) > kShells) keep.resize(size_t(kShells));
    if (keep.empty()) return std::nullopt;
    ShellPlan out;
    out.field = field, out.side = side, out.log = log, out.spacing = k * step;
    const size_t n = keep.size();
    for (size_t i = 0; i < n; i++) {
        const double t = n > 1 ? double(i) / double(n - 1) : 0.0;
        out.levels.push_back(keep[i]);
        out.values.push_back(log ? std::pow(10.0, keep[i]) : keep[i]);
        std::array<uint8_t, 3> c{};
        for (int a = 0; a < 3; a++)
            c[size_t(a)] = uint8_t(std::lround((1.0 - t) * kShellNear[size_t(a)] + t * kShellDeep[size_t(a)]));
        out.colours.push_back(c);
        out.alpha.push_back(kShellAlphaNear + (kShellAlphaDeep - kShellAlphaNear) * t);
    }
    return out;
}

std::string describe_shells(const ShellPlan* s) {
    if (!s || s->levels.empty()) return "";
    const size_t n = s->levels.size();
    std::string vals;
    for (double v : s->values) {
        char b[32];
        std::snprintf(b, sizeof b, "%.2g", v);
        vals += (vals.empty() ? "" : ", ") + std::string(b);
    }
    const std::string name = s->field == "density" ? "ρ/ρ̄" : "value";
    const std::string where = s->side == "below" ? " where the volume is clear" : " around the field's maxima";
    return std::to_string(n) + " contour shell" + (n != 1 ? "s" : "") + where + ", at " + name + " = " + vals +
           " (the key at the top left): surfaces where the rays cross those values, lit by the field's gradient; "
           "lower the opacity to see them past the walls in front";
}

}  // namespace lamina::explore::contours

