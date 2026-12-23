// Contour lines of an Explore map: see explore_contours.h.
#include "explore_contours.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <atomic>
#include <bit>
#include <functional>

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

// false: the line is surely shorter than 'least' (its steps along the two axes add up to less)
bool longer_than(const Polyline& ln, double least) {
    double s = 0;
    const size_t n = ln.pts.size();
    for (size_t i = 0; i + 1 < n; i++) s += std::fabs(ln.pts[i + 1][0] - ln.pts[i][0]) + std::fabs(ln.pts[i + 1][1] - ln.pts[i][1]);
    if (ln.closed && n > 1) s += std::fabs(ln.pts[0][0] - ln.pts[n - 1][0]) + std::fabs(ln.pts[0][1] - ln.pts[n - 1][1]);
    return s * (1.0 + 1e-9) >= least;
}

double length_of(const Polyline& ln) {
    double s = 0;
    for (size_t i = 0; i + 1 < ln.pts.size(); i++) s += std::hypot(ln.pts[i + 1][0] - ln.pts[i][0], ln.pts[i + 1][1] - ln.pts[i][1]);
    if (ln.closed && ln.pts.size() > 1)
        s += std::hypot(ln.pts.front()[0] - ln.pts.back()[0], ln.pts.front()[1] - ln.pts.back()[1]);
    return s;
}

// the kept runs of a line's segments; a closed line starts after a dropped segment so no run is cut at its start
void kept_runs(const Polyline& ln, const std::vector<char>& keep, std::vector<Polyline>& out) {
    const size_t n = ln.pts.size(), segs = keep.size();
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

// ---- all the levels of a map traced at once, the crowded ones thinned on the way (choice 25): what chain, fold and
// thin give for every level (the same lines in the same order), without a list of pieces: a node keeps only the number
// of levels at or below it, a line is followed from cell to cell, and points are made for the pieces that stay.
struct Thinning {
    size_t ref = 0;                        // the level kept whole
    double side = 0, min_px = 0;           // a square's side on screen, the least distance (0: keep all)
};

class LevelWalk {
public:
    LevelWalk(const std::vector<double>& v, int64_t nr, int64_t nc, int64_t pr, int64_t pc, const std::vector<double>& levels,
              const std::atomic<bool>* cancel)
        : v_(v.data()), nr_(nr), nc_(nc), pr_(pr), pc_(pc), levels_(levels), cancel_(cancel) {
        for (size_t k = 0; k < levels.size(); k++)
            if (std::isfinite(levels[k])) order_.push_back(k);
        std::stable_sort(order_.begin(), order_.end(), [&](size_t x, size_t y) { return levels[x] < levels[y]; });
        for (size_t k : order_) sorted_.push_back(levels[k]);
        words_ = (sorted_.size() + 63) / 64;
        rank_nodes();
    }

    // every level's lines, points as the plane's coordinates: off + f * (the grid's)
    std::vector<std::vector<Polyline>> lines(const Thinning& th, double off_r, double off_c, double f) {
        std::vector<std::vector<Polyline>> out(levels_.size());
        if (nr_ < 2 || nc_ < 2 || sorted_.empty()) return out;
        const bool thin = th.min_px > 0 && th.side > 0;
        scan(thin);
        std::vector<uint32_t> mask;        // per node: a level stays where its distance from the reference & mask is 0
        if (thin) mask = strides(th);
#pragma omp parallel
        {
            std::vector<uint8_t> used(size_t(nr_ * nc_));
#pragma omp for schedule(dynamic, 1)
            for (size_t q = 0; q < sorted_.size(); q++) {
                if (cancel_ && cancel_->load(std::memory_order_relaxed)) continue;
                const size_t k = order_[q];
                std::fill(used.begin(), used.end(), 0);
                const size_t d = k > th.ref ? k - th.ref : th.ref - k;
                Follow w{*this, uint16_t(q), sorted_[q], used.data(), mask.empty() || k == th.ref ? nullptr : mask.data(),
                         uint32_t(d), off_r, off_c, f, out[k], {}, {}};
                w.all();
            }
        }
        return out;
    }

private:
    static constexpr uint16_t kNone = 0xffff;      // a node without a finite value
    // the two ends (edges) of a cell's piece; for a saddle its first piece's when 'cut' says b and d are cut off
    struct Ends {
        int8_t a, b;
    };

    void rank_nodes() {
        rank_.resize(size_t(nr_ * nc_));
        bool holes = false;
#pragma omp parallel for schedule(static) reduction(|| : holes)
        for (int64_t i = 0; i < nr_; i++) {
            size_t r = 0;
            for (int64_t j = 0; j < nc_; j++) {
                const double x = v_[i * nc_ + j];
                if (!std::isfinite(x)) {
                    rank_[size_t(i * nc_ + j)] = kNone;
                    holes = true;
                    continue;
                }
                while (r < sorted_.size() && sorted_[r] <= x) r++;
                while (r > 0 && sorted_[r - 1] > x) r--;
                rank_[size_t(i * nc_ + j)] = uint16_t(r);
            }
        }
        holes_ = holes;
    }

    int kind(int64_t c, uint16_t q) const {
        return int(rank_[size_t(c)] > q) + 2 * int(rank_[size_t(c + nc_)] > q) + 4 * int(rank_[size_t(c + nc_ + 1)] > q) +
               8 * int(rank_[size_t(c + 1)] > q);
    }
    bool whole(int64_t c) const {                  // a cell with four finite corners
        return !holes_ || (rank_[size_t(c)] != kNone && rank_[size_t(c + nc_)] != kNone &&
                           rank_[size_t(c + nc_ + 1)] != kNone && rank_[size_t(c + 1)] != kNone);
    }
    // a saddle (kind 5 or 10): b and d cut off (cell_pieces' asymptotic decider)
    bool cut(int64_t c, int cs, double L) const {
        const double a = v_[c], b = v_[c + nc_], e = v_[c + nc_ + 1], d = v_[c + 1];
        const double den = a + e - b - d;
        const double saddle = den != 0 ? (a * e - b * d) / den : 0.25 * (a + b + e + d);
        return (cs == 5) == (saddle >= L);
    }
    // where level L crosses an edge of cell c: the fraction of the way from the edge's lower end
    double fraction(int64_t c, int edge, double L) const {
        const int64_t p = c + (edge == 1 ? nc_ : edge == 2 ? 1 : 0), q = p + (edge == 0 || edge == 2 ? nc_ : 1);
        const double t = (L - v_[p]) / (v_[q] - v_[p]);
        return std::isfinite(t) ? std::min(std::max(t, 0.0), 1.0) : 0.5;
    }
    // the node nearest a piece's middle (thin()'s square: the one its middle lies in), as a step from the cell's first
    // corner: its ends (edges) say it but for a piece from side to side, and an end that is a corner
    struct Step {
        int i, j;
    };
    Step middle(int64_t c, int a, int b, double L) const {
        auto far = [&](int64_t p, int64_t q) { return L - v_[p] == v_[q] - v_[p]; };     // (the crossing is node q)
        switch (a * 4 + b) {
            case 3 * 4 + 0: case 0 * 4 + 3: return {far(c, c + nc_), far(c, c + 1)};
            case 0 * 4 + 1: case 1 * 4 + 0: return {1, far(c + nc_, c + nc_ + 1)};
            case 1 * 4 + 2: case 2 * 4 + 1: return {1, 1};
            case 2 * 4 + 3: case 3 * 4 + 2: return {far(c + 1, c + nc_ + 1), 1};
            case 3 * 4 + 1: case 1 * 4 + 3: return {1, fraction(c, 1, L) + fraction(c, 3, L) >= 1.0};
            default: return {fraction(c, 0, L) + fraction(c, 2, L) >= 1.0, 1};
        }
    }
    // ... on the grid without its repeated row and column
    int64_t node(int64_t I, int64_t J, const Step& s) const {
        int64_t i = I + s.i, j = J + s.j;
        if (i == pr_) i = 0;
        if (j == pc_) j = 0;
        return i * nc_ + j;
    }

    // each level's cells, row by row, and (count) the levels that cross each node's square
    void scan(bool count) {
        const int64_t rows = nr_ - 1;
        chunks_ = std::min<int64_t>(rows, 64);
        cells_.assign(size_t(chunks_), std::vector<std::vector<uint32_t>>(sorted_.size()));
        if (count) seen_.assign(size_t(nr_ * nc_) * words_, 0);
        std::vector<std::vector<uint64_t>> spill(count ? size_t(chunks_) : 0);     // (a chunk's last row of nodes: the
#pragma omp parallel for schedule(dynamic, 1)                                      //  next one writes it too)
        for (int64_t ch = 0; ch < chunks_; ch++) {
            if (cancel_ && cancel_->load(std::memory_order_relaxed)) continue;
            auto& mine = cells_[size_t(ch)];
            const int64_t begin = ch * rows / chunks_, end = (ch + 1) * rows / chunks_;
            std::vector<uint16_t> lo(static_cast<size_t>(nc_)), hi(static_cast<size_t>(nc_));
            std::vector<uint64_t> over(count ? size_t(nc_) * words_ : 0);
            for (int64_t I = begin; I < end; I++) {
                const uint16_t* r0 = rank_.data() + I * nc_;
                const uint16_t* r1 = r0 + nc_;
                for (int64_t j = 0; j < nc_; j++) lo[size_t(j)] = std::min(r0[j], r1[j]), hi[size_t(j)] = std::max(r0[j], r1[j]);
                for (int64_t J = 0; J + 1 < nc_; J++) {
                    const uint16_t a = std::min(lo[size_t(J)], lo[size_t(J + 1)]), b = std::max(hi[size_t(J)], hi[size_t(J + 1)]);
                    if (a == b || b == kNone) continue;
                    const int64_t c = I * nc_ + J;
                    for (uint16_t q = a; q < b; q++) {
                        mine[q].push_back(uint32_t(c));
                        if (!count) continue;
                        const int cs = kind(c, q);
                        auto mark = [&](int e0, int e1) {
                            const Step m = middle(c, e0, e1, sorted_[q]);
                            const int64_t row = I + m.i, col = J + m.j == pc_ ? 0 : J + m.j;
                            uint64_t* to = row < end ? seen_.data() + size_t(row * nc_ + col) * words_
                                                     : over.data() + size_t(col) * words_;
                            to[q >> 6] |= uint64_t(1) << (q & 63);
                        };
                        if (cs == 5 || cs == 10) {
                            const bool x = cut(c, cs, sorted_[q]);
                            mark(x ? 0 : 3, x ? 1 : 0);
                            mark(x ? 2 : 1, x ? 3 : 2);
                        } else {
                            mark(kFirst[cs][0], kFirst[cs][1]);
                        }
                    }
                }
            }
            if (count) spill[size_t(ch)] = std::move(over);
        }
        for (int64_t ch = 0; count && ch < chunks_; ch++) {
            if (spill[size_t(ch)].empty()) continue;
            int64_t row = (ch + 1) * rows / chunks_;
            if (row == pr_) row = 0;
            for (size_t w = 0; w < size_t(nc_) * words_; w++) seen_[size_t(row * nc_) * words_ + w] |= spill[size_t(ch)][w];
        }
    }

    std::vector<uint32_t> strides(const Thinning& th) const {
        std::vector<uint32_t> mask(size_t(nr_ * nc_), 0);
        bool any = false;
#pragma omp parallel for schedule(static) reduction(|| : any)
        for (int64_t n = 0; n < nr_ * nc_; n++) {
            uint32_t levels = 0, stride = 1;
            for (size_t w = 0; w < words_; w++) levels += uint32_t(std::popcount(seen_[size_t(n) * words_ + w]));
            while (levels && th.side * stride / levels < th.min_px && stride < (1u << 30)) stride *= 2;
            mask[size_t(n)] = stride - 1;
            any = any || stride > 1;
        }
        if (!any) mask.clear();
        return mask;
    }

    // one level's lines followed
    struct Follow {
        const LevelWalk& g;
        const uint16_t q;
        const double L;
        uint8_t* used;                             // per cell: a bit for each of its pieces already in a line
        const uint32_t* mask;                      // null: every piece stays
        const uint32_t dist;
        const double off_r, off_c, f;
        std::vector<Polyline>& out;
        struct At {
            uint32_t cell;
            uint8_t edge, keep;                    // the point's edge of the cell; the piece before it stays
        };
        std::vector<At> at;                        // the line's points
        struct Shift {
            size_t from;                           // the points from this one on lie so far from where they are drawn
            double i, j;
        };
        std::vector<Shift> shifts;

        void ends(int64_t c, int cs, int piece, int& a, int& b) const {
            if (cs == 5 || cs == 10) {
                const bool x = g.cut(c, cs, L);
                if (piece == 0) a = x ? 0 : 3, b = x ? 1 : 0;
                else a = x ? 2 : 1, b = x ? 3 : 2;
            } else {
                a = kFirst[cs][0], b = kFirst[cs][1];
            }
        }
        // the cell across an edge: I and J moved there, si and sj by how far a line's points move on when it crosses a
        // periodic edge; false: none (a border, or a hole)
        bool across(int64_t& I, int64_t& J, int edge, double& si, double& sj) const {
            switch (edge) {
                case 0:
                    if (J > 0) J--;
                    else if (g.pc_) J = g.pc_ - 1, sj -= double(g.pc_);
                    else return false;
                    break;
                case 1:
                    if (I + 2 < g.nr_) I++;
                    else if (g.pr_) I = 0, si += double(g.pr_);
                    else return false;
                    break;
                case 2:
                    if (J + 2 < g.nc_) J++;
                    else if (g.pc_) J = 0, sj += double(g.pc_);
                    else return false;
                    break;
                default:
                    if (I > 0) I--;
                    else if (g.pr_) I = g.pr_ - 1, si -= double(g.pr_);
                    else return false;
            }
            return g.whole(I * g.nc_ + J);
        }

        void all() {
            // open lines first: from the ends that no other piece meets (at a border, or beside a cell with a hole)
            if (g.holes_ || !g.pr_ || !g.pc_)
                each([&](int64_t c, int cs, int piece) {
                    if (!g.holes_) {
                        const int64_t I = c / g.nc_, J = c % g.nc_;
                        if (I > 0 && J > 0 && I + 2 < g.nr_ && J + 2 < g.nc_) return;
                    }
                    int e[2];
                    ends(c, cs, piece, e[0], e[1]);
                    for (int k = 0; k < 2 && !(used[c] >> piece & 1); k++) {
                        double si = 0, sj = 0;
                        int64_t I = c / g.nc_, J = c % g.nc_;
                        if (!across(I, J, e[k], si, sj)) line(c, e[k]);
                    }
                });
            each([&](int64_t c, int cs, int piece) {
                int a, b;
                ends(c, cs, piece, a, b);
                line(c, a);
            });
        }
        template <class Fn>
        void each(Fn&& fn) {
            for (const auto& part : g.cells_)
                for (const uint32_t c : part[q]) {
                    if (used[c] == 3) continue;
                    const int cs = g.kind(c, q);
                    if (!(used[c] & 1)) fn(int64_t(c), cs, 0);
                    if ((cs == 5 || cs == 10) && !(used[c] & 2)) fn(int64_t(c), cs, 1);
                }
        }

        // the piece from edge a to edge b of cell c = (I, J) stays where its square keeps this level
        bool stays(int64_t c, int64_t I, int64_t J, int a, int b) const {
            if (I + 1 == g.pr_ || J + 1 == g.pc_) return (dist & mask[g.node(I, J, g.middle(c, a, b, L))]) == 0;
            // (the four squares it could lie in mostly keep the same levels)
            const uint32_t m = mask[c], r = mask[c + g.nc_], s = mask[c + 1], t = mask[c + g.nc_ + 1];
            if (((m ^ r) | (m ^ s) | (m ^ t)) == 0) return (dist & m) == 0;
            const Step k = g.middle(c, a, b, L);
            return (dist & mask[c + k.i * g.nc_ + k.j]) == 0;
        }

        void line(int64_t c0, int from) {
            at.clear(), shifts.clear();
            at.push_back({uint32_t(c0), uint8_t(from), 0});
            double si = 0, sj = 0;
            bool any = false, dropped = false, edge_zone = false, closed = false;
            int64_t c = c0, I = c0 / g.nc_, J = c0 % g.nc_;
            int entry = from;
            for (;;) {
                const int cs = g.kind(c, q);
                int a = kFirst[cs][0], b = kFirst[cs][1], piece = 0;
                if (a < 0) {                                  // a saddle
                    ends(c, cs, 0, a, b);
                    if (a != entry && b != entry) piece = 1, ends(c, cs, 1, a, b);
                }
                used[c] |= uint8_t(1 << piece);
                const int exit = a ^ b ^ entry;
                const bool keep = !mask || stays(c, I, J, a, b);
                any |= keep, dropped |= !keep;
                edge_zone |= (I == g.pr_ - 1) | (J == g.pc_ - 1);
                at.push_back({uint32_t(c), uint8_t(exit), uint8_t(keep)});
                double ti = si, tj = sj;
                if (!across(I, J, exit, ti, tj)) break;
                const int64_t next = I * g.nc_ + J;
                const int in = (exit + 2) % 4;                // (0 <-> 2, 1 <-> 3)
                if (next == c0 && in == from) {               // back at the start
                    closed = ti == 0 && tj == 0;
                    break;
                }
                if (ti != si || tj != sj) {
                    si = ti, sj = tj;
                    shifts.push_back({at.size(), si, sj});
                    edge_zone = true;
                }
                c = next, entry = in;
            }
            if (!any) return;
            if (closed) {
                at[0].keep = at.back().keep;                  // (the closing piece: the one before the first point)
                at.pop_back();
            }
            if (edge_zone || (closed && at.size() < 3)) {
                folded(closed);
                return;
            }
            const size_t n = at.size();
            if (!dropped) {
                Polyline ln;
                ln.closed = closed;
                ln.pts.reserve(n);
                for (const At& p : at) ln.pts.push_back(place(p));
                out.push_back(std::move(ln));
                return;
            }
            // the kept runs of pieces (thin()): piece i from point i to i + 1; a closed line starts after a dropped one
            const size_t segs = closed ? n : n - 1;
            auto kept = [&](size_t i) { return at[i + 1 == n ? (closed ? 0 : n - 1) : i + 1].keep != 0; };
            size_t start = 0;
            if (closed)
                while (kept(start)) start++;
            for (size_t s = 0; s < segs;) {
                if (!kept((start + s) % segs)) {
                    s++;
                    continue;
                }
                size_t e = s + 1;
                while (e < segs && kept((start + e) % segs)) e++;
                Polyline ln;
                ln.pts.reserve(e - s + 1);
                for (size_t i = s; i <= e; i++) ln.pts.push_back(place(at[(start + i) % n]));
                out.push_back(std::move(ln));
                s = e;
            }
        }
        Point grid_point(const At& p) const {
            const double i = double(p.cell / uint32_t(g.nc_)), j = double(p.cell % uint32_t(g.nc_));
            const double t = g.fraction(p.cell, p.edge, L);
            switch (p.edge) {
                case 0: return {i + t, j};
                case 1: return {i + 1.0, j + t};
                case 2: return {i + t, j + 1.0};
                default: return {i, j + t};
            }
        }
        Point place(const At& p) const {
            const Point x = grid_point(p);
            return {off_r + x[0] * f, off_c + x[1] * f};
        }
        // a line that reaches a periodic edge: unwrapped, cut where it crosses (fold), its parts thinned
        void folded(bool closed) {
            Polyline ln;
            ln.closed = closed;
            ln.pts.reserve(at.size());
            size_t s = 0;
            double si = 0, sj = 0;
            for (size_t i = 0; i < at.size(); i++) {
                for (; s < shifts.size() && shifts[s].from <= i; s++) si = shifts[s].i, sj = shifts[s].j;
                const Point x = grid_point(at[i]);
                ln.pts.push_back({x[0] + si, x[1] + sj});
            }
            for (auto& part : fold(std::move(ln), g.pr_, g.pc_)) {
                std::vector<char> keep;
                const size_t n = part.pts.size(), segs = part.closed && n > 2 ? n : (n ? n - 1 : 0);
                bool dropped = false;
                if (mask) {
                    keep.resize(segs);
                    for (size_t i = 0; i < segs; i++) {
                        const Point& a = part.pts[i];
                        const Point& b = part.pts[(i + 1) % n];
                        auto wrap = [](double x, int64_t m) {
                            int64_t k = int64_t(std::floor(x + 0.5)) % m;
                            return k < 0 ? k + m : k;
                        };
                        const int64_t I = wrap(0.5 * (a[0] + b[0]), g.pr_ ? g.pr_ : g.nr_),
                                      J = wrap(0.5 * (a[1] + b[1]), g.pc_ ? g.pc_ : g.nc_);
                        keep[i] = (dist & mask[I * g.nc_ + J]) == 0;
                        dropped = dropped || !keep[i];
                    }
                }
                for (auto& p : part.pts) p = {off_r + p[0] * f, off_c + p[1] * f};
                if (!dropped) out.push_back(std::move(part));
                else kept_runs(part, keep, out);
            }
        }
    };

    const double* v_;
    const int64_t nr_, nc_, pr_, pc_;
    const std::vector<double>& levels_;
    const std::atomic<bool>* cancel_;
    std::vector<size_t> order_;                    // the finite levels, ascending
    std::vector<double> sorted_;
    std::vector<uint16_t> rank_;                   // per node: how many of them lie at or below its value
    bool holes_ = false;
    size_t words_ = 0;
    int64_t chunks_ = 0;
    std::vector<std::vector<std::vector<uint32_t>>> cells_;     // per chunk of rows and level: the cells it crosses
    std::vector<uint64_t> seen_;                   // per node: a bit for every level that crosses its square
};

}  // namespace

std::vector<Polyline> trace_level(const std::vector<double>& values, int64_t rows, int64_t cols, double level) {
    if (rows < 2 || cols < 2 || !std::isfinite(level)) return {};
    return chain(Tracer{values, rows, cols, level});
}

namespace {

Traced trace_thinned(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::vector<double>& levels,
                     const TraceOptions& o, const std::function<Thinning(int64_t)>& thinning) {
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
    for (int64_t I = 0; I < nr; I++) {
        if (f == 1) {                      // the plane's own cells
            const double* row = plane.data() + size_t((r0 + I % br) * cols + c0);
            double* to = a.data() + size_t(I * nc);
            for (int64_t J = 0; J < bc; J++) to[J] = 0.0 + row[J];
            if (nc > bc) to[bc] = to[0];
            continue;
        }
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
    }
    const double off_r = double(r0) + 0.5 * double(f - 1), off_c = double(c0) + 0.5 * double(f - 1);
    if (o.smooth <= 0) {
        LevelWalk w(a, nr, nc, wrap_r ? br : 0, wrap_c ? bc : 0, levels, o.cancel);
        t.lines = w.lines(thinning(f), off_r, off_c, double(f));
        return t;
    }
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

}  // namespace

Traced trace(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::vector<double>& levels,
             const TraceOptions& o) {
    return trace_thinned(plane, rows, cols, levels, o, [](int64_t) { return Thinning{}; });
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
            kept_runs(ln, keep, out);
        }
        lines[k] = std::move(out);
    }
}

std::vector<Label> labels(const std::vector<std::vector<Polyline>>& lines, const std::vector<double>& values,
                          double min_length, int per_level) {
    const size_t nl = std::min(lines.size(), values.size());
    std::vector<std::vector<Label>> per(nl);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < nl; k++) {
        std::vector<std::pair<double, size_t>> by;
        for (size_t i = 0; i < lines[k].size(); i++) {
            // (no line is longer than the sum of its steps along the axes: a short one needs no roots)
            const double length = longer_than(lines[k][i], min_length) ? length_of(lines[k][i]) : 0.0;
            if (length >= min_length) by.push_back({length, i});
        }
        std::stable_sort(by.begin(), by.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        char txt[64];
        std::snprintf(txt, sizeof txt, "%.3g", values[k]);
        for (int n = 0; n < per_level && n < int(by.size()); n++) {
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
                    per[k].push_back({ln.pts[i][0] + t * di, ln.pts[i][1] + t * dj, ang, txt, k});
                    break;
                }
                acc += sl;
            }
        }
    }
    std::vector<Label> out;
    for (auto& p : per) out.insert(out.end(), std::make_move_iterator(p.begin()), std::make_move_iterator(p.end()));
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
    const int64_t wr = (o.window.r1 < 0 ? rows : o.window.r1) - o.window.r0;
    const int64_t wc = (o.window.c1 < 0 ? cols : o.window.c1) - o.window.c0;
    const bool crowded = o.min_px > 0 && wr > 0 && wc > 0;
    size_t ref = 0;                 // the reference line: the thick one, else the first level
    for (size_t k = 0; k < m.styles.size(); k++)
        if (m.styles[k].width > m.styles[ref].width) ref = k;
    const double px_per_cell = wr > 0 && wc > 0 ? double(o.target) / double(std::max(wr, wc)) : 0;
    // (the crowded levels thinned while the lines are followed; smoothed lines afterwards)
    Traced t = trace_thinned(scaled(plane, log), rows, cols, m.levels, o, [&](int64_t block) {
        return crowded ? Thinning{ref, double(block) * px_per_cell, o.min_px} : Thinning{};
    });
    if (o.cancel && o.cancel->load()) return std::nullopt;       // (cut short: thrown away)
    m.lines = std::move(t.lines);
    m.factor = t.factor;
    if (crowded && o.smooth > 0) thin(m.lines, ref, rows, cols, t.factor, px_per_cell, o.min_px);
    if (o.labels) {
        m.labels = labels(m.lines, m.values, 0.15 * double(std::min(wr, wc)), 2);
    }
    m.rows = rows, m.cols = cols;
    m.log = log, m.compare = compare, m.field = field, m.detail = detail;
    return m;
}

std::vector<std::vector<Polyline>> image_lines(const MapLines& lines, double scale0, double scale1) {
    const double n1 = double(lines.cols);
    std::vector<std::vector<Polyline>> out(lines.lines.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < out.size(); k++) {
        out[k].reserve(lines.lines[k].size());
        for (const Polyline& ln : lines.lines[k]) {
            Polyline q{{}, ln.closed};
            q.pts.reserve(ln.pts.size());
            for (const Point& p : ln.pts) q.pts.push_back({(p[0] + 0.5) * scale0, (n1 - p[1] - 0.5) * scale1});
            out[k].push_back(std::move(q));
        }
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

