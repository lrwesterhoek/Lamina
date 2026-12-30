#include "void_shapes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "explore_flow.h"
#include "explore_view.h"

namespace lamina::explore::shapes {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kHalf = 0.5;                    // of its centre's depth: a void's edge
constexpr double kSmallest = 0.8;                // smoothing lengths squared: a smaller part in a plane is left out
constexpr double kAround = 3;                    // radii: a void's surroundings
constexpr double kStandsOut = 0.1;               // a basin's lowest wall over its centre, as a part of the centre's own depth (both in ln density)
// The cells about a place say which void it is in, weighed over this many smoothing lengths, so that the steps of their
// grid go: at most so many of them each way
constexpr double kSoft = 0.3;
constexpr int kTaps = 14;

int64_t wrap(int64_t i, int64_t m) { return ((i % m) + m) % m; }
double nearest(double d, double box) { return d - box * std::nearbyint(d / box); }
size_t threads() {
#ifdef _OPENMP
    return size_t(omp_get_max_threads());
#else
    return 1;
#endif
}
size_t me() {
#ifdef _OPENMP
    return size_t(omp_get_thread_num());
#else
    return 0;
#endif
}

// the row of the void that every basin counts to: its own, else that of the basin behind its lowest wall, and so on
std::vector<int32_t> owners(const tables::Tree& t, const std::vector<int32_t>& own) {
    std::vector<int32_t> of(t.size(), -1);
    for (size_t b = 0; b < t.size(); b++) {
        size_t at = b;
        for (size_t steps = 0; own[at] < 0 && t.across[at] >= 0 && steps < t.size(); steps++) at = size_t(t.across[at]);
        of[b] = own[at];
    }
    return of;
}

// the basin whose centre lies at p (Mpc from the corner), within 'reach' of it; else the one that p's cell is in
int64_t basin_of(const tables::Tree& t, const std::unordered_map<int64_t, std::vector<int32_t>>& at, const Vec3& p, double reach) {
    const int64_t m = t.cells.m;
    std::array<int64_t, 3> i{};
    for (size_t a = 0; a < 3; a++) i[a] = wrap(int64_t(std::floor(p[a] / t.box * double(m))), m);
    double best = reach * reach;
    int64_t row = -1;
    for (int64_t q = 0; q < 27; q++) {
        const int64_t c = (wrap(i[0] + q / 9 - 1, m) * m + wrap(i[1] + q / 3 % 3 - 1, m)) * m + wrap(i[2] + q % 3 - 1, m);
        const auto it = at.find(c);
        if (it == at.end()) continue;
        for (const int32_t b : it->second) {
            double d2 = 0;
            for (size_t a = 0; a < 3; a++) d2 += std::pow(nearest(p[a] - t.pos[size_t(b)][a], t.box), 2);
            if (d2 <= best) best = d2, row = b;
        }
    }
    return row >= 0 ? row : t.cells.label[size_t((i[0] * m + i[1]) * m + i[2])];
}

// Of every void: its volume in cells out to its edge and of its whole basin, and its first and second moments
struct Sums {
    double n = 0, all = 0;
    Vec3 x{0, 0, 0};
    std::array<double, 6> xx{0, 0, 0, 0, 0, 0};
};
std::vector<Sums> sums(const Shapes& s, const std::vector<Vec3>& centre) {
    const tables::Cells& c = *s.cells;
    const int64_t m = c.m;
    const double h = s.box / double(m);
    std::vector<std::vector<Sums>> each(threads());
#pragma omp parallel
    {
        std::vector<Sums>& own = each[me()];
        own.resize(s.size());
#pragma omp for schedule(static)
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                for (int64_t k = 0; k < m; k++) {
                    const size_t q = size_t((i * m + j) * m + k);
                    const int32_t v = s.of[size_t(c.label[q])];
                    if (v < 0) continue;
                    Sums& a = own[size_t(v)];
                    a.all++;
                    if (!(c.delta[q] < s.level[size_t(v)])) continue;
                    const Vec3& o = centre[size_t(v)];
                    const Vec3 d{nearest((double(i) + 0.5) * h - o[0], s.box), nearest((double(j) + 0.5) * h - o[1], s.box),
                                 nearest((double(k) + 0.5) * h - o[2], s.box)};
                    a.n++;
                    for (size_t e = 0; e < 3; e++) a.x[e] += d[e];
                    a.xx[0] += d[0] * d[0], a.xx[1] += d[1] * d[1], a.xx[2] += d[2] * d[2];
                    a.xx[3] += d[0] * d[1], a.xx[4] += d[0] * d[2], a.xx[5] += d[1] * d[2];
                }
    }
    std::vector<Sums> all(s.size());
    for (const auto& own : each)
        for (size_t v = 0; v < own.size(); v++) {
            all[v].n += own[v].n, all[v].all += own[v].all;
            for (size_t e = 0; e < 3; e++) all[v].x[e] += own[v].x[e];
            for (size_t e = 0; e < 6; e++) all[v].xx[e] += own[v].xx[e];
        }
    return all;
}

double shortest_over_longest(const Sums& a) {
    if (a.n < 8) return kNaN;
    const Vec3 mean{a.x[0] / a.n, a.x[1] / a.n, a.x[2] / a.n};
    const auto of = [&](size_t e, size_t i, size_t j) { return a.xx[e] / a.n - mean[i] * mean[j]; };
    const double xy = of(3, 0, 1), xz = of(4, 0, 2), yz = of(5, 1, 2);
    const Vec3 w = principal({of(0, 0, 0), xy, xz, xy, of(1, 1, 1), yz, xz, yz, of(2, 2, 2)}).first;
    return w[2] > 0 ? std::sqrt(std::max(0.0, w[0]) / w[2]) : kNaN;
}

// the mean contrast within r of a place: of the grid, or of it halved so often that r is still five cells
class Halved {
public:
    explicit Halved(const tables::Cells& c, double box) : box_(box) {
        of_.push_back({c.m, {}, c.delta.data()});
        while (of_.back().m % 2 == 0 && of_.back().m > 16) {
            const int64_t M = of_.back().m, m = M / 2;
            const float* from = of_.back().at;
            Level g{m, std::vector<float>(size_t(m) * size_t(m) * size_t(m)), nullptr};
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < m; i++)
                for (int64_t j = 0; j < m; j++)
                    for (int64_t k = 0; k < m; k++) {
                        float sum = 0;
                        for (int64_t q = 0; q < 8; q++) sum += from[((2 * i + q / 4) * M + 2 * j + q / 2 % 2) * M + 2 * k + q % 2];
                        g.own[size_t((i * m + j) * m + k)] = 0.125f * sum;
                    }
            of_.push_back(std::move(g));
            of_.back().at = of_.back().own.data();
        }
    }
    double mean(const Vec3& p, double r) const {
        size_t l = 0;
        while (l + 1 < of_.size() && r > 5 * box_ / double(of_[l + 1].m)) l++;
        const int64_t m = of_[l].m;
        const double h = box_ / double(m), R = std::min(r, 0.5 * box_) / h;
        std::array<int64_t, 3> a{}, b{};
        for (size_t e = 0; e < 3; e++) a[e] = int64_t(std::ceil(p[e] / h - 0.5 - R)), b[e] = int64_t(std::floor(p[e] / h - 0.5 + R));
        double sum = 0, n = 0;
        for (int64_t i = a[0]; i <= b[0]; i++)
            for (int64_t j = a[1]; j <= b[1]; j++) {
                const double left = R * R - std::pow(double(i) + 0.5 - p[0] / h, 2) - std::pow(double(j) + 0.5 - p[1] / h, 2);
                if (left < 0) continue;
                const float* row = of_[l].at + (wrap(i, m) * m + wrap(j, m)) * m;
                for (int64_t k = a[2]; k <= b[2]; k++)
                    if (std::pow(double(k) + 0.5 - p[2] / h, 2) <= left) sum += row[wrap(k, m)], n++;
            }
        return n > 0 ? sum / n : kNaN;
    }

private:
    struct Level {
        int64_t m;
        std::vector<float> own;
        const float* at;
    };
    double box_;
    std::vector<Level> of_;
};

// the volumes, the moments and the surroundings, once the owners and the levels are there
void measure(Shapes& s, const std::vector<Vec3>& centre, const std::atomic<bool>* stop) {
    const size_t n = s.size();
    s.radius.assign(n, kNaN), s.whole.assign(n, kNaN), s.around.assign(n, kNaN), s.round.assign(n, kNaN);
    const std::vector<Sums> of = sums(s, centre);
    if (stop && *stop) return;
    const double cell = std::pow(s.box / double(s.cells->m), 3);
    const auto sphere = [&](double cells) { return std::cbrt(3 * cells * cell / (4 * M_PI)); };
    const Halved mean(*s.cells, s.box);
#pragma omp parallel for schedule(dynamic, 8)
    for (int64_t v = 0; v < int64_t(n); v++) {
        const size_t k = size_t(v);
        if (!s.has(v) || !(of[k].n > 0) || (stop && *stop)) continue;
        s.radius[k] = sphere(of[k].n), s.whole[k] = sphere(of[k].all);
        s.round[k] = shortest_over_longest(of[k]);
        s.around[k] = mean.mean(centre[k], kAround * s.radius[k]);
    }
    for (size_t k = 0; k < n; k++)
        if (std::isnan(s.radius[k])) s.level[k] = kNaN;              // (smaller than a cell: no shape)
}
}  // namespace

int64_t Shapes::bytes() const {
    return int64_t(cells->label.size() * sizeof(int32_t) + cells->delta.size() * sizeof(float) + of.size() * 4 + level.size() * 6 * 8);
}

std::shared_ptr<const Shapes> shapes(const VoidCatalogue& c, std::shared_ptr<const tables::Tree> t, const std::atomic<bool>* stop) {
    if (t->cells.m < 2 || !t->size()) return nullptr;
    auto s = std::make_shared<Shapes>();
    s->cells = std::shared_ptr<const tables::Cells>(t, &t->cells);
    for (size_t a = 0; a < 3 && a < c.lo.size(); a++) s->lo[a] = c.lo[a];
    s->box = t->box, s->sigma = t->sigma;
    const int64_t m = t->cells.m;
    std::unordered_map<int64_t, std::vector<int32_t>> at;
    for (size_t b = 0; b < t->size(); b++) {
        int64_t q = 0;
        for (size_t a = 0; a < 3; a++) q = q * m + wrap(int64_t(std::floor(t->pos[b][a] / t->box * double(m))), m);
        at[q].push_back(int32_t(b));
    }
    std::vector<int32_t> own(t->size(), -1);
    std::vector<Vec3> centre(c.size(), Vec3{0, 0, 0});
    const double reach = 0.75 * std::max(c.cell, t->box / double(m));
    for (size_t k = 0; k < c.size(); k++) {
        for (size_t a = 0; a < 3; a++) centre[k][a] = c.centres[k][a] - s->lo[a];
        if (!c.shown[k] || !(c.delta[k] < 0)) continue;
        int32_t& row = own[size_t(basin_of(*t, at, centre[k], reach))];
        if (row < 0 || c.delta[k] < c.delta[size_t(row)]) row = int32_t(k);          // (two in one basin: the deeper)
    }
    s->level.assign(c.size(), kNaN), s->wall.assign(c.size(), kNaN);
    for (size_t b = 0; b < t->size(); b++)
        if (own[b] >= 0 && t->delta[b] < 0) s->level[size_t(own[b])] = kHalf * t->delta[b], s->wall[size_t(own[b])] = t->ratio[b];
    s->of = owners(*t, own);
    if (stop && *stop) return nullptr;
    measure(*s, centre, stop);
    return stop && *stop ? nullptr : s;
}

namespace {
// of every basin: itself, or -1 where it is too shallow to be a void of its own
std::vector<int32_t> standing_out(const tables::Tree& t) {
    std::vector<int32_t> own(t.size());
    for (size_t b = 0; b < own.size(); b++)
        own[b] = std::log(t.ratio[b]) < kStandsOut * std::fabs(std::log1p(t.delta[b])) ? -1 : int32_t(b);        // (the deepest has no wall)
    return own;
}

// 'of': the row that every basin counts to
template <class Table>
std::shared_ptr<Shapes> each_basin(const std::shared_ptr<const Table>& t, const Vec3& lo, std::vector<int32_t> of) {
    if (t->cells.m < 2 || !t->size()) return nullptr;
    auto s = std::make_shared<Shapes>();
    s->cells = std::shared_ptr<const tables::Cells>(t, &t->cells);
    s->lo = lo, s->box = t->box, s->sigma = t->sigma;
    s->level.assign(t->size(), kNaN), s->wall.assign(t->size(), kNaN);
    for (size_t b = 0; b < t->size(); b++)
        if (of[b] == int32_t(b) && t->delta[b] < 0) s->level[b] = kHalf * t->delta[b];
    s->of = std::move(of);
    s->centre.assign(t->pos.begin(), t->pos.end());
    for (Vec3& c : s->centre)
        for (size_t a = 0; a < 3; a++) c[a] += lo[a];
    measure(*s, t->pos, nullptr);
    return s;
}
}  // namespace

std::shared_ptr<const Shapes> shapes(std::shared_ptr<const tables::Fates> t, const Vec3& lo) {
    std::vector<int32_t> of(t->size());
    std::iota(of.begin(), of.end(), 0);
    return each_basin(t, lo, std::move(of));
}

std::shared_ptr<const Shapes> shapes(std::shared_ptr<const tables::Tree> t, const Vec3& lo) {
    auto s = each_basin(t, lo, owners(*t, standing_out(*t)));
    if (s) s->wall = t->ratio;
    return s;
}

int64_t at(const Shapes& s, const Vec3& place) {
    const int64_t m = s.cells->m;
    int64_t q = 0;
    for (size_t a = 0; a < 3; a++) q = q * m + wrap(int64_t(std::floor((place[a] - s.lo[a]) / s.box * double(m))), m);
    return s.of[size_t(s.cells->label[size_t(q)])];
}

std::shared_ptr<const Shapes> only(const Shapes& s, int64_t k) {
    if (!s.has(k)) return nullptr;
    auto out = std::make_shared<Shapes>();
    out->cells = s.cells, out->lo = s.lo, out->box = s.box, out->sigma = s.sigma;
    out->of.assign(s.of.size(), -1);
    for (size_t b = 0; b < s.of.size(); b++)
        if (s.of[b] == k) out->of[b] = 0;
    const size_t K = size_t(k);
    out->level = {s.level[K]}, out->radius = {s.radius[K]}, out->whole = {s.whole[K]};
    out->wall = {s.wall[K]}, out->around = {s.around[K]}, out->round = {s.round[K]};
    return out;
}

std::shared_ptr<const Shapes> only(std::shared_ptr<const tables::Tree> t, const Vec3& lo, const std::vector<int64_t>& basins) {
    if (t->cells.m < 2) return nullptr;
    std::vector<int32_t> own = standing_out(*t), row(t->size(), -1);
    const size_t n = basins.size();
    auto s = std::make_shared<Shapes>();
    s->cells = std::shared_ptr<const tables::Cells>(t, &t->cells);
    s->lo = lo, s->box = t->box, s->sigma = t->sigma;
    for (auto* v : {&s->level, &s->radius, &s->whole, &s->wall, &s->around, &s->round}) v->assign(n, kNaN);
    for (size_t k = 0; k < n; k++) {
        const size_t b = size_t(basins[k]);
        own[b] = int32_t(b), row[b] = int32_t(k);
        if (t->delta[b] < 0) s->level[k] = kHalf * t->delta[b];
        s->wall[k] = t->ratio[b];
    }
    s->of = owners(*t, own);
    for (int32_t& v : s->of) v = v < 0 ? -1 : row[size_t(v)];
    return s;
}

std::vector<Mat3> stretching(const Shapes& s, const flow::FlowGrid& g) {
    const int64_t m = g.m, M = s.cells->m;
    const float* v = g.vel();
    Mat3 none;
    none.fill(kNaN);
    std::vector<Mat3> out(s.size(), none);
    if (g.d != 3 || !v || m < 4 || !g.periodic) return out;
    struct Sum {
        double n = 0;
        std::array<double, 9> g{};
    };
    std::vector<std::vector<Sum>> each(threads());
    const double per = double(g.scale()) / (2 * g.h[0]);
#pragma omp parallel
    {
        std::vector<Sum>& own = each[me()];
        own.resize(s.size());
#pragma omp for schedule(static)
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                for (int64_t k = 0; k < m; k++) {
                    const auto cell = [&](int64_t a) { return std::min(M - 1, (2 * a + 1) * M / (2 * m)); };
                    const size_t q = size_t((cell(i) * M + cell(j)) * M + cell(k));
                    const int32_t row = s.of[size_t(s.cells->label[q])];
                    if (row < 0 || !(s.cells->delta[q] < s.level[size_t(row)])) continue;
                    const auto at = [&](int64_t a, int64_t b, int64_t c) { return v + 3 * ((wrap(a, m) * m + wrap(b, m)) * m + wrap(c, m)); };
                    const std::array<std::pair<const float*, const float*>, 3> side{
                        {{at(i - 1, j, k), at(i + 1, j, k)}, {at(i, j - 1, k), at(i, j + 1, k)}, {at(i, j, k - 1), at(i, j, k + 1)}}};
                    std::array<double, 9> d;
                    bool all = true;
                    for (size_t a = 0; a < 3; a++)
                        for (size_t b = 0; b < 3; b++) {
                            d[3 * a + b] = double(side[b].second[a]) - double(side[b].first[a]);
                            all = all && std::isfinite(d[3 * a + b]);
                        }
                    if (!all) continue;
                    own[size_t(row)].n++;
                    for (size_t e = 0; e < 9; e++) own[size_t(row)].g[e] += d[e];
                }
    }
    for (size_t r = 0; r < out.size(); r++) {
        Sum a;
        for (const auto& own : each) {
            if (own.empty()) continue;
            a.n += own[r].n;
            for (size_t e = 0; e < 9; e++) a.g[e] += own[r].g[e];
        }
        if (!(a.n > 0)) continue;
        for (size_t i = 0; i < 3; i++)
            for (size_t j = 0; j < 3; j++) out[r][3 * i + j] = 0.5 * per * (a.g[3 * i + j] + a.g[3 * j + i]) / a.n;
    }
    return out;
}

// (Jacobi's rotations: a few sweeps for three rows)
std::pair<Vec3, Mat3> principal(const Mat3& in) {
    double a[3][3], v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) a[i][j] = 0.5 * (in[size_t(3 * i + j)] + in[size_t(3 * j + i)]);
    for (int sweep = 0; sweep < 30; sweep++) {
        const double off = std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[1][2]);
        if (!(off > 1e-15 * (std::fabs(a[0][0]) + std::fabs(a[1][1]) + std::fabs(a[2][2])))) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (a[p][q] == 0) continue;
                const double th = 0.5 * (a[q][q] - a[p][p]) / a[p][q], t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) {
                    const double x = a[k][p], y = a[k][q];
                    a[k][p] = c * x - s * y, a[k][q] = s * x + c * y;
                }
                for (int k = 0; k < 3; k++) {
                    const double x = a[p][k], y = a[q][k];
                    a[p][k] = c * x - s * y, a[q][k] = s * x + c * y;
                    const double e = v[p][k], f = v[q][k];
                    v[p][k] = c * e - s * f, v[q][k] = s * e + c * f;
                }
            }
    }
    std::array<int, 3> by{0, 1, 2};
    std::sort(by.begin(), by.end(), [&](int i, int j) { return a[i][i] < a[j][j]; });
    std::pair<Vec3, Mat3> out;
    for (size_t i = 0; i < 3; i++) {
        out.first[i] = a[by[i]][by[i]];
        for (size_t k = 0; k < 3; k++) out.second[3 * i + k] = v[by[i]][k];
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ a plane
namespace {
// how much each void has of the cells about a place: the three with the most, that one first
struct Share {
    std::array<int32_t, 3> k{-3, -3, -3};
    std::array<float, 3> w{0, 0, 0};
    float of(int32_t v) const { return v == k[0] ? w[0] : v == k[1] ? w[1] : v == k[2] ? w[2] : 0.0f; }
    // ... over the most of any other: above 0 where the place is v's
    float lead(int32_t v) const { return v == k[0] ? w[0] - w[1] : of(v) - w[0]; }
};
struct Few {                                     // the voids of a stack of cells across the plane, with their weights
    std::array<int32_t, kTaps> k;
    std::array<float, kTaps> w;
    int n = 0;
    void add(int32_t v, float x) {
        for (int i = 0; i < n; i++)
            if (k[size_t(i)] == v) {
                w[size_t(i)] += x;
                return;
            }
        k[size_t(n)] = v, w[size_t(n++)] = x;
    }
};
struct Taps {
    int64_t from = 0;
    int n = 0;
    std::array<float, kTaps> w{};
};
// about x, in cells with their centres at whole numbers: (1 - (d / reach)^2)^3, a third of 'reach' wide and smooth also
// where it ends
Taps taps(double x, int reach) {
    Taps t;
    t.from = int64_t(std::floor(x)) - reach + 1, t.n = 2 * reach;
    double sum = 0;
    std::array<double, kTaps> w{};
    for (int i = 0; i < t.n; i++) {
        const double d = (x - double(t.from + i)) / reach, u = std::max(0.0, 1 - d * d);
        sum += w[size_t(i)] = u * u * u;
    }
    for (int i = 0; i < t.n; i++) t.w[size_t(i)] = float(w[size_t(i)] / sum);
    return t;
}
struct Cubic {                                   // Catmull and Rom's
    int64_t from = 0;
    std::array<float, 4> w{};
};
Cubic cubic(double x) {
    const double f = std::floor(x), t = x - f;
    return {int64_t(f) - 1, {float(0.5 * t * (-1 + t * (2 - t))), float(0.5 * (2 + t * t * (3 * t - 5))), float(0.5 * t * (1 + t * (4 - 3 * t))),
                             float(0.5 * t * t * (t - 1))}};
}

}  // namespace

std::vector<double> density_plane(const Shapes& s, int axis, double position, int64_t n) {
    const tables::Cells& c = *s.cells;
    const int64_t m = c.m;
    const std::array<int64_t, 3> stride{m * m, m, 1};
    const std::array<size_t, 2> rest{axis == 0 ? size_t(1) : 0, axis == 2 ? size_t(1) : 2};
    const Cubic across = cubic((position - s.lo[size_t(axis)]) / s.box * double(m) - 0.5);
    std::vector<float> flat(size_t(m * m));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++) {
            const int64_t base = i * stride[rest[0]] + j * stride[rest[1]];
            float d = 0;
            for (int t = 0; t < 4; t++) d += across.w[size_t(t)] * c.delta[size_t(base + wrap(across.from + t, m) * stride[size_t(axis)])];
            flat[size_t(i * m + j)] = d;
        }
    std::vector<Cubic> at(static_cast<size_t>(n));
    for (int64_t j = 0; j < n; j++) at[size_t(j)] = cubic((double(j) + 0.5) * double(m) / double(n) - 0.5);
    std::vector<double> out(size_t(n * n));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            const Cubic &a = at[size_t(i)], &b = at[size_t(j)];
            double d = 0;
            for (int p = 0; p < 4; p++) {
                const float* row = flat.data() + wrap(a.from + p, m) * m;
                double r = 0;
                for (int q = 0; q < 4; q++) r += b.w[size_t(q)] * row[wrap(b.from + q, m)];
                d += a.w[size_t(p)] * r;
            }
            out[size_t(i * n + j)] = std::max(1 + d, 1e-6);
        }
    return out;
}

namespace {
struct Nodes {                                   // the plane at evenly spaced places, a few of them past the picture's sides
    static constexpr int64_t kPast = 3;
    int64_t n0 = 0, n1 = 0;
    std::vector<float> delta;
    std::vector<Share> share;
    size_t at(int64_t i, int64_t j) const { return size_t(i * n1 + j); }
};

Nodes sample(const Shapes& s, int axis, double position, std::array<int, 2> rest, const std::array<double, 2>& from, const std::array<double, 2>& step,
             int64_t n0, int64_t n1) {
    const tables::Cells& c = *s.cells;
    const int64_t m = c.m;
    const double per = double(m) / s.box;
    const std::array<int64_t, 3> stride{m * m, m, 1};
    const int reach = int(std::clamp(std::lround(3 * kSoft * s.sigma * per), 3L, long(kTaps / 2))), wide = 2 * reach;
    const auto cells_at = [&](double mpc, int a) { return (mpc - s.lo[size_t(a)]) * per - 0.5; };
    const auto range = [&](size_t e, int64_t n) {      // the cells that the places along it reach: the first, how many
        const int64_t a = int64_t(std::floor(cells_at(from[e], rest[e]))) - kTaps;
        return std::pair{a, int64_t(std::ceil(cells_at(from[e] + step[e] * double(n - 1), rest[e]))) + kTaps - a + 1};
    };
    const auto [a0, w0] = range(0, n0);
    const auto [a1, w1] = range(1, n1);
    std::vector<Few> who(size_t(w0 * w1));
    std::vector<float> flat(size_t(w0 * w1));
    const Taps across = taps(cells_at(position, axis), reach);
    const Cubic smooth = cubic(cells_at(position, axis));
    const int64_t first0 = a0, first1 = a1, wide0 = w0, wide1 = w1;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < wide0; i++)
        for (int64_t j = 0; j < wide1; j++) {
            const int64_t base = wrap(first0 + i, m) * stride[size_t(rest[0])] + wrap(first1 + j, m) * stride[size_t(rest[1])];
            Few& f = who[size_t(i * wide1 + j)];
            for (int t = 0; t < wide; t++)
                if (across.w[size_t(t)] > 0)
                    f.add(s.of[size_t(c.label[size_t(base + wrap(across.from + t, m) * stride[size_t(axis)])])], across.w[size_t(t)]);
            float d = 0;
            for (int t = 0; t < 4; t++) d += smooth.w[size_t(t)] * c.delta[size_t(base + wrap(smooth.from + t, m) * stride[size_t(axis)])];
            flat[size_t(i * wide1 + j)] = d;
        }
    // how many cells from each on along the second axis are of one void alone, the same: most places have but one about them
    std::vector<int32_t> alike(who.size(), 0);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < wide0; i++)
        for (int64_t j = wide1 - 1; j >= 0; j--)
            if (const Few& f = who[size_t(i * wide1 + j)]; f.n == 1)
                alike[size_t(i * wide1 + j)] = 1 + (j + 1 < wide1 && who[size_t(i * wide1 + j + 1)].k[0] == f.k[0] ? alike[size_t(i * wide1 + j + 1)] : 0);
    Nodes out;
    out.n0 = n0, out.n1 = n1;
    out.delta.resize(size_t(n0 * n1)), out.share.resize(size_t(n0 * n1));
    std::vector<Taps> t1(static_cast<size_t>(n1));
    std::vector<Cubic> c1(static_cast<size_t>(n1));
    for (int64_t j = 0; j < n1; j++) {
        const double x = cells_at(from[1] + step[1] * double(j), rest[1]);
        t1[size_t(j)] = taps(x, reach), c1[size_t(j)] = cubic(x);
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n0; i++) {
        const double x = cells_at(from[0] + step[0] * double(i), rest[0]);
        const Taps t0 = taps(x, reach);
        const Cubic c0 = cubic(x);
        for (int64_t j = 0; j < n1; j++) {
            float d = 0;
            const Cubic& b = c1[size_t(j)];
            for (int p = 0; p < 4; p++) {
                const float* row = flat.data() + (c0.from + p - first0) * wide1 + b.from - first1;
                d += c0.w[size_t(p)] * (b.w[0] * row[0] + b.w[1] * row[1] + b.w[2] * row[2] + b.w[3] * row[3]);
            }
            out.delta[out.at(i, j)] = d;
            Share& to = out.share[out.at(i, j)];
            const Taps& t = t1[size_t(j)];
            const Few* about = who.data() + (t0.from - first0) * wide1 + t.from - first1;
            const int32_t* same = alike.data() + (about - who.data());
            bool one = true;
            for (int p = 0; p < wide && one; p++) one = same[p * wide1] >= wide && about[p * wide1].k[0] == about[0].k[0];
            if (one) {
                to.k[0] = about[0].k[0], to.w[0] = 1;
                continue;
            }
            // every void about the place: nearly always two or three
            std::array<int32_t, 32> k{};
            std::array<float, 32> w{};
            int n = 0;
            for (int p = 0; p < wide; p++) {
                const Few* row = about + p * wide1;
                for (int q = 0; q < wide; q++) {
                    const float both = t0.w[size_t(p)] * t.w[size_t(q)];
                    if (!(both > 0)) continue;
                    for (int e = 0; e < row[q].n; e++) {
                        const int32_t v = row[q].k[size_t(e)];
                        int a = 0;
                        while (a < n && k[size_t(a)] != v) a++;
                        if (a == n) {
                            if (n == int(k.size())) continue;
                            k[size_t(n)] = v, w[size_t(n++)] = 0;
                        }
                        w[size_t(a)] += both * row[q].w[size_t(e)];
                    }
                }
            }
            for (int e = 0; e < n; e++)
                for (size_t r = 0; r < 3; r++)
                    if (w[size_t(e)] > to.w[r]) {
                        for (size_t q = 2; q > r; q--) to.w[q] = to.w[q - 1], to.k[q] = to.k[q - 1];
                        to.w[r] = w[size_t(e)], to.k[r] = k[size_t(e)];
                        break;
                    }
        }
    }
    return out;
}

double shoelace(const std::vector<P2>& p) {
    double a = 0;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) a += p[j][0] * p[i][1] - p[i][0] * p[j][1];
    return 0.5 * a;
}

// its corners cut once (Chaikin), then the points left out that lie on the line between those around them
Loop rounded(const Loop& in, double off) {
    const size_t n = in.at.size();
    Loop mid;
    for (size_t i = 0; i < n; i++) {
        const P2 &a = in.at[i], &b = in.at[(i + 1) % n];
        mid.at.push_back({0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]}), mid.with.push_back(in.with[i]);
        mid.at.push_back({0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]}), mid.with.push_back(in.with[(i + 1) % n]);
    }
    Loop out;
    const size_t N = mid.at.size();
    size_t last = 0;
    const auto keep = [&](size_t i) { out.at.push_back(mid.at[i]), out.with.push_back(mid.with[i]), last = i; };
    keep(0);
    for (size_t i = 1; i < N; i++) {
        const P2 &a = mid.at[last], &b = mid.at[(i + 1) % N];
        const double dx = b[0] - a[0], dy = b[1] - a[1], len = std::hypot(dx, dy);
        bool straight = mid.with[i] == mid.with[last] && len > 0 && i - last < 24;
        for (size_t q = last + 1; q <= i && straight; q++) straight = std::fabs((mid.at[q][0] - a[0]) * dy - (mid.at[q][1] - a[1]) * dx) <= off * len;
        if (!straight) keep(i);
    }
    return out;
}
}  // namespace

std::vector<Piece> cut(const Shapes& s, Edge edge, const std::vector<bool>& drawn, int axis, double position, std::array<int, 2> rest,
                       std::array<double, 2> lo, std::array<double, 2> hi, double n0, double n1, int64_t keep) {
    std::vector<Piece> out;
    const double wide = std::max(hi[0] - lo[0], hi[1] - lo[1]);
    if (!s.cells || s.cells->m < 2 || !(wide > 0) || !(hi[0] > lo[0]) || !(hi[1] > lo[1]) || !std::isfinite(position)) return out;
    // two places a cell, more where the picture shows a small part of the box
    const double h = wide / std::clamp(std::ceil(2 * wide * double(s.cells->m) / s.box), 256.0, 1024.0);
    std::array<int64_t, 2> n{};
    std::array<double, 2> from{}, step{};
    for (size_t e = 0; e < 2; e++) {
        const int64_t steps = std::max<int64_t>(2, int64_t(std::ceil((hi[e] - lo[e]) / h - 1e-9)));
        step[e] = (hi[e] - lo[e]) / double(steps), from[e] = lo[e] - double(Nodes::kPast) * step[e], n[e] = steps + 1 + 2 * Nodes::kPast;
    }
    const Nodes at = sample(s, axis, position, rest, from, step, n[0], n[1]);
    const bool half = edge == Edge::half;
    const auto level = [&](int64_t k) { return float(half ? s.level[size_t(k)] : std::numeric_limits<double>::infinity()); };
    const auto shown = [&](int64_t k) { return k >= 0 && size_t(k) < drawn.size() && drawn[size_t(k)] && s.has(k); };
    // the void each place is in (-1: none); none on the outermost ones, so that every outline closes
    std::vector<int32_t> in(size_t(n[0] * n[1]), -1);
#pragma omp parallel for schedule(static)
    for (int64_t i = 1; i < n[0] - 1; i++)
        for (int64_t j = 1; j < n[1] - 1; j++)
            if (const size_t q = at.at(i, j); shown(at.share[q].k[0]) && at.delta[q] < level(at.share[q].k[0])) in[q] = at.share[q].k[0];

    // the steps of each outline from one edge between two places to the next, the void on its left
    struct Way {
        int64_t from, to;
        bool operator<(const Way& o) const { return from < o.from; }
    };
    std::unordered_map<int32_t, std::vector<Way>> ways;
    for (int64_t i = 0; i + 1 < n[0]; i++)
        for (int64_t j = 0; j + 1 < n[1]; j++) {
            const std::array<int32_t, 4> c{in[at.at(i, j)], in[at.at(i + 1, j)], in[at.at(i + 1, j + 1)], in[at.at(i, j + 1)]};
            if (c[0] == c[1] && c[1] == c[2] && c[2] == c[3]) continue;
            // (an edge's number: twice its first place's, and one more along the second axis)
            const std::array<int64_t, 4> e{2 * int64_t(at.at(i, j)), 2 * int64_t(at.at(i + 1, j)) + 1, 2 * int64_t(at.at(i, j + 1)), 2 * int64_t(at.at(i, j)) + 1};
            for (size_t a = 0; a < 4; a++) {
                const int32_t k = c[a];
                if (k < 0 || c[(a + 3) % 4] == k) continue;      // (a run of corners inside starts here)
                size_t b = a;
                while (c[(b + 1) % 4] == k) b = (b + 1) % 4;
                ways[k].push_back({e[b], e[(a + 3) % 4]});
            }
        }

    // where the outline of k crosses an edge, and what lies beyond it there
    const auto crossing = [&](int32_t k, int64_t e) {
        const int64_t q = e / 2, i = q / n[1], j = q % n[1];
        const bool second = e % 2;
        const size_t a = size_t(q), b = second ? size_t(q + 1) : size_t(q + n[1]);
        const bool first_in = in[a] == k;
        const size_t P = first_in ? a : b, Q = first_in ? b : a;
        const int64_t qi = int64_t(Q) / n[1], qj = int64_t(Q) % n[1];
        double t = 1;
        int64_t with = Loop::kFree;
        if (qi == 0 || qj == 0 || qi == n[0] - 1 || qj == n[1] - 1) {
            t = 0, with = Loop::kOutside;
        } else {
            const float g0 = at.share[P].lead(k), g1 = at.share[Q].lead(k);
            if (g1 < 0) t = double(g0) / double(g0 - g1), with = at.share[Q].k[0];
            if (const float d0 = level(k) - at.delta[P], d1 = level(k) - at.delta[Q]; half && d1 <= 0)
                if (const double u = double(d0) / double(d0 - d1); u < t || g1 >= 0) t = u, with = Loop::kFree;
            if (with >= 0 && !(shown(with) && at.delta[P] + t * double(at.delta[Q] - at.delta[P]) < level(with))) with = Loop::kFree;
        }
        const double along = first_in ? t : 1 - t;
        const double x = double(i - Nodes::kPast) + (second ? 0 : along), y = double(j - Nodes::kPast) + (second ? along : 0);
        return std::pair{P2{x * step[0] / (hi[0] - lo[0]) * n0, n1 - y * step[1] / (hi[1] - lo[1]) * n1}, with};
    };

    const double px = (hi[0] - lo[0]) * (hi[1] - lo[1]) / (n0 * n1);        // Mpc^2 a pixel
    const double least = half ? kSmallest * s.sigma * s.sigma : 4 * std::pow(s.box / double(s.cells->m), 2);
    std::vector<int32_t> rows;
    for (const auto& [k, _] : ways) rows.push_back(k);
    std::sort(rows.begin(), rows.end());
    std::vector<Piece> pieces(rows.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int64_t r = 0; r < int64_t(rows.size()); r++) {
        const int32_t k = rows[size_t(r)];
        std::vector<Way> w = ways.at(k);
        std::sort(w.begin(), w.end());
        std::vector<char> gone(w.size(), 0);
        Piece& p = pieces[size_t(r)];
        p.k = k;
        for (size_t first = 0; first < w.size(); first++) {
            if (gone[first]) continue;
            Loop l;
            for (size_t x = first; x < w.size() && !gone[x];) {
                gone[x] = 1;
                const auto [where, with] = crossing(k, w[x].from);
                l.at.push_back(where), l.with.push_back(with);
                const int64_t to = w[x].to;
                x = size_t(std::lower_bound(w.begin(), w.end(), Way{to, 0}) - w.begin());
                if (x < w.size() && w[x].from != to) break;
            }
            // (a stretch is shared, or the picture's side, where both of its ends are)
            const std::vector<int64_t> ends = l.with;
            const bool goes_on = std::find(ends.begin(), ends.end(), Loop::kOutside) != ends.end();       // (past the picture: its size is not known)
            for (size_t i = 0; i < ends.size(); i++)
                if (ends[(i + 1) % ends.size()] != ends[i]) l.with[i] = Loop::kFree;
            if (l.at.size() < 3) continue;
            const double a = shoelace(l.at) * px;
            if (std::fabs(a) < least && !goes_on && k != keep) continue;
            p.area -= a;                               // (y down: an outer loop turns the other way)
            p.loops.push_back(rounded(l, 0.03 * n0 * step[0] / (hi[0] - lo[0])));
        }
    }
    // the emptiest place of each, inside the picture
    std::unordered_map<int32_t, size_t> piece;
    for (size_t r = 0; r < rows.size(); r++) piece[rows[r]] = r;
    std::vector<float> lowest(rows.size(), std::numeric_limits<float>::infinity());
    int32_t last = -1;
    size_t of = 0;
    for (int64_t i = Nodes::kPast; i < n[0] - Nodes::kPast; i++)
        for (int64_t j = Nodes::kPast; j < n[1] - Nodes::kPast; j++) {
            const size_t q = at.at(i, j);
            if (in[q] < 0) continue;
            if (in[q] != last) last = in[q], of = piece.at(last);
            if (!(at.delta[q] < lowest[of])) continue;
            lowest[of] = at.delta[q];
            pieces[of].low = {double(i - Nodes::kPast) * step[0] / (hi[0] - lo[0]) * n0, n1 - double(j - Nodes::kPast) * step[1] / (hi[1] - lo[1]) * n1};
        }
    for (size_t r = 0; r < pieces.size(); r++)
        if (!pieces[r].loops.empty() && std::isfinite(lowest[r])) out.push_back(std::move(pieces[r]));
    return out;
}

bool inside(const Piece& p, double x, double y) {
    bool in = false;
    for (const Loop& l : p.loops)
        for (size_t i = 0, j = l.at.size() - 1; i < l.at.size(); j = i++) {
            const P2 &a = l.at[i], &b = l.at[j];
            if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) in = !in;
        }
    return in;
}

// ------------------------------------------------------------------------------------------------ the colours
std::vector<double> values(const VoidCatalogue& c, const Shapes* s, const std::vector<Mat3>* flow, By by, bool ellipsoids, Edge edge) {
    std::vector<double> v(c.size(), kNaN);
    const auto of = [&](const std::vector<double>& x) {
        if (x.size() == v.size()) v = x;
    };
    switch (by) {
    case By::none: break;
    case By::depth: of(c.delta); break;
    case By::size:
        if (s) of(edge == Edge::half ? s->radius : s->whole);
        else if (ellipsoids) of(c.drawn.r);
        break;
    case By::round:
        if (ellipsoids) {
            for (size_t k = 0; k < v.size(); k++)
                if (c.drawn.ok[k]) v[k] = c.drawn.semi[k][2] / c.drawn.semi[k][0];
        } else if (s) of(s->round);
        break;
    case By::wall: if (s) of(s->wall); break;
    case By::around: if (s) of(s->around); break;
    case By::flow:
        for (size_t k = 0; flow && k < v.size() && k < flow->size(); k++) v[k] = (*flow)[k][0] + (*flow)[k][4] + (*flow)[k][8];
        break;
    }
    return v;
}

Scale scale(By by, const std::vector<double>& values, const std::vector<int64_t>& rows) {
    Scale s;
    // about zero; how they expand only where not nearly all do
    const auto at = [&](int64_t k) { return size_t(k) < values.size() ? values[size_t(k)] : kNaN; };
    const bool grow = by == By::flow && 20 * std::count_if(rows.begin(), rows.end(), [&](int64_t k) { return at(k) < 0; }) < int64_t(rows.size());
    const bool both = by == By::around || (by == By::flow && !grow);
    s.cmap = both ? "RdBu_r" : grow ? "plasma" : "viridis";
    s.label = by == By::depth ? "δ_min" : by == By::size ? "R [Mpc]" : by == By::wall ? "ρ_wall / ρ_min" : by == By::around ? "mean δ within 3 R"
              : by == By::round ? "c / a" : by == By::flow ? "mean ∇·v [km/s/Mpc]" : "";
    std::vector<double> v;
    for (const int64_t k : rows)
        if (std::isfinite(at(k))) v.push_back(both ? std::fabs(at(k)) : at(k));
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    // (the few far from the others take the ends' colours; the ends on a round step of about a tenth of the way)
    const auto part = [&](double q) { return v[size_t(std::lround(q * double(v.size() - 1)))]; };
    const auto step = [](double x) {
        const double p = std::pow(10, std::floor(std::log10(x)));
        return (x >= 5 * p ? 5 : x >= 2 * p ? 2 : 1) * p;
    };
    double lo = part(0.03), hi = part(0.97);
    if (both) {
        const double by_step = hi > 0 ? step(hi / 4) : 1;
        hi = std::max(by_step, by_step * std::ceil(hi / by_step - 0.25)), lo = -hi;
    } else {
        const double by_step = hi > lo ? step((hi - lo) / 8) : step(std::max(1e-3, std::fabs(hi) / 8));
        lo = by_step * std::floor(lo / by_step + 1e-9), hi = by_step * std::ceil(hi / by_step - 1e-9);
        if (!(hi > lo)) hi = lo + by_step;
    }
    s.lo = lo, s.hi = hi, s.any = true;
    return s;
}

std::array<uint8_t, 3> colour(const Scale& s, double value) {
    if (!std::isfinite(value)) return {128, 128, 128};
    const auto& l = lut(s.cmap);
    const size_t i = size_t(std::clamp(std::lround(255 * (value - s.lo) / (s.hi - s.lo)), 0L, 255L));
    return {l[3 * i], l[3 * i + 1], l[3 * i + 2]};
}

}  // namespace lamina::explore::shapes
