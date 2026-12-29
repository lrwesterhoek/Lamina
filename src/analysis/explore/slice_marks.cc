#include "slice_marks.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <list>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "explore_voids.h"
#include "../base/grid.h"
#include "grid_reads.h"
#include "../base/npstats.h"
#include "../grids/spectral.h"
#include "../base/util.h"
#include "../../gb_units.h"

namespace lamina::explore::marks {

namespace {
using V3 = std::array<double, 3>;
double near(double d) { return d - std::round(d); }        // the nearest periodic image of a step

// the points of a line that lie within 'within' of the one without them left out (Douglas and Peucker)
std::vector<P2> thinned(const std::vector<P2>& p, double within) {
    if (!(within > 0) || p.size() < 3) return p;
    std::vector<char> keep(p.size(), 0);
    keep.front() = keep.back() = 1;
    std::vector<std::pair<size_t, size_t>> todo{{0, p.size() - 1}};
    while (!todo.empty()) {
        const auto [a, b] = todo.back();
        todo.pop_back();
        const double dx = p[b][0] - p[a][0], dy = p[b][1] - p[a][1], l2 = dx * dx + dy * dy;
        double most = within * within;
        size_t at = 0;
        for (size_t i = a + 1; i < b; i++) {
            const double x = p[i][0] - p[a][0], y = p[i][1] - p[a][1], t = l2 > 0 ? std::clamp((x * dx + y * dy) / l2, 0.0, 1.0) : 0.0;
            const double d2 = (x - t * dx) * (x - t * dx) + (y - t * dy) * (y - t * dy);
            if (d2 > most) most = d2, at = i;
        }
        if (at) keep[at] = 1, todo.emplace_back(a, at), todo.emplace_back(at, b);
    }
    std::vector<P2> out;
    for (size_t i = 0; i < p.size(); i++)
        if (keep[i]) out.push_back(p[i]);
    return out;
}

// the parts of a line inside the part of the plane shown, each a line
void clip(const std::vector<P2>& line, const P2& shift, const Plane& p, std::vector<std::vector<P2>>& out) {
    std::vector<P2> run;
    const auto done = [&] {
        if (run.size() > 1) out.push_back(run);
        run.clear();
    };
    for (size_t i = 0; i + 1 < line.size(); i++) {
        const P2 a{line[i][0] + shift[0], line[i][1] + shift[1]}, b{line[i + 1][0] + shift[0], line[i + 1][1] + shift[1]};
        double t0 = 0, t1 = 1;
        for (size_t k = 0; k < 2; k++) {
            const double d = b[k] - a[k];
            for (const auto& [q, r] : {std::pair{-d, a[k] - p.lo[k]}, {d, p.hi[k] - a[k]}}) {
                if (q == 0) t1 = r < 0 ? -1 : t1;
                else if (q < 0) t0 = std::max(t0, r / q);
                else t1 = std::min(t1, r / q);
            }
        }
        if (t0 > t1) {
            done();
            continue;
        }
        const auto on = [&](double t) { return P2{a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])}; };
        if (run.empty() || t0 > 0) done(), run.push_back(t0 > 0 ? on(t0) : a);
        run.push_back(t1 < 1 ? on(t1) : b);
        if (t1 < 1) done();
    }
    done();
}

// f(shift) for every periodic image of [lo, hi] that reaches into the part of the plane shown
template <class F>
void images(const Plane& p, const P2& lo, const P2& hi, F f) {
    for (double i = std::ceil(p.lo[0] - hi[0]); i <= p.hi[0] - lo[0]; i++)
        for (double j = std::ceil(p.lo[1] - hi[1]); j <= p.hi[1] - lo[1]; j++) f(P2{i, j});
}
}  // namespace

// ----------------------------------------------------------------------------------------------- the caustic skeleton
SkeletonSlices::SkeletonSlices(std::shared_ptr<const skel::Skeleton> s) : s_(std::move(s)), bins_(std::max(16, s_->nodes)) {
    const int64_t T = s_->triangles();
#pragma omp parallel for schedule(dynamic, 1)
    for (int a = 0; a < 3; a++) {
        const auto bins_of = [&](int64_t t) {          // the bins it lies in: from .first on, .second of them
            const uint32_t* c = &s_->tri[size_t(3 * t)];
            const double x = s_->x[size_t(3 * int64_t(c[0]) + a)];
            double lo = x, hi = x;
            for (int k = 1; k < 3; k++) {
                const double y = x + near(double(s_->x[size_t(3 * int64_t(c[k]) + a)]) - x);
                lo = std::min(lo, y), hi = std::max(hi, y);
            }
            const int64_t b0 = int64_t(std::floor((lo - 1e-9) * double(bins_))), b1 = int64_t(std::floor((hi + 1e-9) * double(bins_)));
            return std::pair{b0, std::min(b1 - b0 + 1, bins_)};
        };
        const auto in = [&](int64_t b) { return size_t(((b % bins_) + bins_) % bins_); };
        auto& first = first_[size_t(a)];
        first.assign(size_t(bins_) + 1, 0);
        for (int64_t t = 0; t < T; t++) {
            const auto [b, n] = bins_of(t);
            for (int64_t j = 0; j < n; j++) first[in(b + j) + 1]++;
        }
        for (size_t b = 0; b < size_t(bins_); b++) first[b + 1] += first[b];
        tri_[size_t(a)].resize(size_t(first.back()));
        std::vector<int64_t> next(first.begin(), first.end() - 1);
        for (int64_t t = 0; t < T; t++) {
            const auto [b, n] = bins_of(t);
            for (int64_t j = 0; j < n; j++) tri_[size_t(a)][size_t(next[in(b + j)]++)] = uint32_t(t);
        }
    }
}

SkeletonCut SkeletonSlices::cut(const Plane& p, double within) const {
    SkeletonCut out;
    const auto& X = s_->x;
    const size_t A = size_t(p.axis);
    const double at = p.at - std::floor(p.at);
    const auto x = [&](uint32_t v, size_t k) { return double(X[3 * size_t(v) + k]); };

    // every triangle's cut: the points on two of its edges. An edge has one point, whichever triangle asks for it: a corner's
    // height above the plane is its own place less the plane's image, exact but for one rounding
    struct End {
        uint64_t edge;
        P2 at;
    };
    std::vector<std::array<End, 2>> cuts;
    const auto crossing = [&](uint32_t u, uint32_t v, double hu, double hv) {
        if (u > v) std::swap(u, v), std::swap(hu, hv);
        const double t = hu / (hu - hv);
        P2 q;
        for (size_t k = 0; k < 2; k++) {
            const size_t c = size_t(p.rest[k]);
            q[k] = x(u, c) + t * near(x(v, c) - x(u, c));
        }
        return End{uint64_t(u) << 32 | v, q};
    };
    const int64_t bin = std::min(bins_ - 1, int64_t(at * double(bins_)));
    for (int64_t i = first_[A][size_t(bin)]; i < first_[A][size_t(bin) + 1]; i++) {
        const uint32_t* c = &s_->tri[3 * size_t(tri_[A][size_t(i)])];
        V3 y{x(c[0], A), 0, 0};
        for (size_t k = 1; k < 3; k++) y[k] = x(c[k], A) - std::round(x(c[k], A) - y[0]);
        for (int m = -1; m <= 1; m++) {
            V3 h;
            int below = 0;
            for (size_t k = 0; k < 3; k++) h[k] = (y[k] - m) - at, below += h[k] < 0;
            if (below == 0 || below == 3) continue;
            std::array<End, 2> e;
            size_t n = 0;
            for (size_t k = 0; k < 3; k++)
                if (const size_t l = (k + 1) % 3; (h[k] < 0) != (h[l] < 0)) e[n++] = crossing(c[k], c[l], h[k], h[l]);
            cuts.push_back(e);
        }
    }

    // joined where two of them share an edge (at one with more, the lines end)
    std::vector<std::pair<uint64_t, uint32_t>> ends;           // edge, 2 cut + end
    for (size_t i = 0; i < cuts.size(); i++)
        for (size_t e = 0; e < 2; e++) ends.emplace_back(cuts[i][e].edge, uint32_t(2 * i + e));
    std::sort(ends.begin(), ends.end());
    std::vector<uint32_t> across(2 * cuts.size(), UINT32_MAX);
    for (size_t i = 0; i < ends.size();) {
        size_t j = i;
        while (j < ends.size() && ends[j].first == ends[i].first) j++;
        if (j - i == 2) across[ends[i].second] = ends[i + 1].second, across[ends[i + 1].second] = ends[i].second;
        i = j;
    }
    std::vector<char> used(cuts.size(), 0);
    const auto follow = [&](uint32_t from) {                    // the line that starts at this end of a cut
        std::vector<P2> line{cuts[from / 2][from % 2].at};
        for (uint32_t e = from; e != UINT32_MAX && !used[e / 2]; e = across[e ^ 1]) {
            used[e / 2] = 1;
            P2 q = cuts[e / 2][(e ^ 1) % 2].at;
            for (size_t k = 0; k < 2; k++) q[k] -= std::round(q[k] - line.back()[k]);
            line.push_back(q);
        }
        line = thinned(line, within);
        P2 lo = line[0], hi = line[0];
        for (const P2& q : line)
            for (size_t k = 0; k < 2; k++) lo[k] = std::min(lo[k], q[k]), hi[k] = std::max(hi[k], q[k]);
        images(p, lo, hi, [&](const P2& shift) { clip(line, shift, p, out.walls); });
    };
    for (uint32_t e = 0; e < across.size(); e++)
        if (across[e] == UINT32_MAX && !used[e / 2]) follow(e);
    for (uint32_t e = 0; e < across.size(); e += 2)            // (the closed ones)
        if (!used[e / 2]) follow(e);

    for (const auto& [from, to] : {std::pair{&s_->swallowtail, &out.swallowtail}, {&s_->umbilic, &out.umbilic}}) {
        std::vector<P2>& found = *to;
        for (size_t i = 0; i + 5 < from->size(); i += 6) {
            const float* q = from->data() + i;
            for (int m = -1; m <= 1; m++) {
                const double ha = double(q[A]) - m - at, hb = double(q[3 + A]) - m - at;
                if ((ha < 0) == (hb < 0)) continue;
                P2 c;
                for (size_t k = 0; k < 2; k++) {
                    const size_t r = size_t(p.rest[k]);
                    c[k] = double(q[r]) + ha / (ha - hb) * (double(q[3 + r]) - double(q[r]));
                }
                images(p, c, c, [&](const P2& shift) { found.push_back({c[0] + shift[0], c[1] + shift[1]}); });
            }
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------------ the tides
namespace {
constexpr double kTau = 2 * M_PI;
constexpr int64_t kMostModes = 112;                    // K at most: 46 MB of them
constexpr int64_t kKept = int64_t(150e6);

int64_t modes_for(double box, double smoothing) { return std::max<int64_t>(1, int64_t(Tides::kReach * box / smoothing / kTau)); }
// the cells a side the density is averaged to, a whole number of its own in each: eight to a smoothing length up to 256, and
// always four (the averaging itself is taken out again; what it folds onto the kept modes is under 0.1% and 1% of them)
int64_t cells_for(int64_t n, double box, double smoothing) {
    const double lengths = box / smoothing;
    const double want = std::max({std::min(8 * lengths, 256.0), 4 * lengths, 2.0 * double(modes_for(box, smoothing)) + 2, 32.0});
    for (int64_t b = int64_t(double(n) / want); b > 1; b--)
        if (n % b == 0) return n / b;
    return n;
}

std::mutex g_lock;
std::list<std::pair<std::string, std::shared_ptr<const Tides>>>& g_tides = *new std::list<std::pair<std::string, std::shared_ptr<const Tides>>>;
int64_t held_locked() {
    int64_t n = 0;
    for (const auto& [_, t] : g_tides) n += t->bytes();
    return n;
}
}  // namespace

namespace {
using C = std::complex<double>;
constexpr int N = 5;                                   // the tensor's independent components (xx, xy, xz, yy, yz; the trace is 0)
// the wave e^(2 pi i m f) of the modes m = first .. first + n - 1 at the place f
std::vector<C> waves(int64_t first, int64_t n, double f) {
    std::vector<C> w(static_cast<size_t>(n));
    for (int64_t m = 0; m < n; m++) w[size_t(m)] = std::polar(1.0, kTau * double(first + m) * f);
    return w;
}
}  // namespace

std::shared_ptr<const Tides::Flat> Tides::flat(const Plane& p) const {
    std::lock_guard<std::mutex> l(lock_);
    if (flat_ && flat_of_.axis == p.axis && flat_of_.rest == p.rest && flat_of_.at == p.at) return flat_;
    const size_t A = size_t(p.axis), U = size_t(p.rest[0]), W = size_t(p.rest[1]);
    const std::array<int64_t, 3> first{-K_, -K_, 0}, count{2 * K_ + 1, 2 * K_ + 1, K_ + 1}, stride{count[1] * count[2], count[2], 1};
    const int64_t nu = count[U], nw = count[W];
    auto out = std::make_shared<Flat>(static_cast<size_t>(nu * nw * N));
    const auto wa = waves(first[A], count[A], p.at);
#pragma omp parallel for schedule(static) if (nu * nw * count[A] > 500000)
    for (int64_t u = 0; u < nu; u++)
        for (int64_t w = 0; w < nw; w++) {
            C s[N] = {};
            V3 k{};
            k[U] = double(first[U] + u), k[W] = double(first[W] + w);
            for (int64_t m = 0; m < count[A]; m++) {
                k[A] = double(first[A] + m);
                const float* d = &modes_[size_t(2 * (u * stride[U] + w * stride[W] + m * stride[A]))];
                if (d[0] == 0 && d[1] == 0) continue;
                const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                const C v = C(d[0], d[1]) * wa[size_t(m)] / k2;
                s[0] += v * (k[0] * k[0] - k2 / 3), s[1] += v * (k[0] * k[1]), s[2] += v * (k[0] * k[2]);
                s[3] += v * (k[1] * k[1] - k2 / 3), s[4] += v * (k[1] * k[2]);
            }
            std::copy(s, s + N, &(*out)[size_t((u * nw + w) * N)]);
        }
    flat_of_ = p;
    return flat_ = out;
}

std::vector<Tides::Bar> Tides::bars(const Plane& p, const std::vector<double>& x, const std::vector<double>& y) const {
    // the sums over the modes across the plane, then along rest[0], then along rest[1]
    const auto plane = flat(p);
    const auto first = [&](int a) { return a == 2 ? 0 : -K_; };
    const auto count = [&](int a) { return a == 2 ? K_ + 1 : 2 * K_ + 1; };
    const int64_t nu = count(p.rest[0]), nw = count(p.rest[1]), ny = int64_t(y.size());
    std::vector<std::vector<C>> wy;
    for (double f : y) wy.push_back(waves(first(p.rest[1]), nw, f));
    std::vector<Bar> out(x.size() * y.size());
#pragma omp parallel for schedule(static) if (nu * nw * int64_t(x.size()) > 500000)
    for (int64_t i = 0; i < int64_t(x.size()); i++) {
        const auto wx = waves(first(p.rest[0]), nu, x[size_t(i)]);
        std::vector<C> row(static_cast<size_t>(nw * N), C(0));
        for (int64_t u = 0; u < nu; u++)
            for (int64_t w = 0; w < nw * N; w++) row[size_t(w)] += (*plane)[size_t(u * nw * N + w)] * wx[size_t(u)];
        for (int64_t j = 0; j < ny; j++) {
            double t[N] = {};
            for (int64_t w = 0; w < nw; w++)
                for (int c = 0; c < N; c++) t[c] += (row[size_t(w * N + c)] * wy[size_t(j)][size_t(w)]).real();
            const double whole[6] = {t[0], t[1], t[2], t[3], t[4], -t[0] - t[3]};
            double value[3], axis[3][3];                       // (the largest first)
            sym3_eigen(whole, value, axis);
            out[size_t(i * ny + j)] = {{x[size_t(i)], y[size_t(j)]}, {axis[0][0], axis[0][1], axis[0][2]}, value[0]};
        }
    }
    return out;
}

std::string tides_why(const OutputSet* o) {
    if (!o) return "needs an output";
    if (o->dim != 3) return "needs a 3D output";
    if (!o->has("density")) return "needs the density";
    if (!o->box) return "needs the box's size";
    return !o->wraps() ? "needs a whole periodic box" : !voids_applicable(o).empty() ? "needs a cubic box" : "";
}

double least_tides_smoothing(const OutputSet& o) {
    const double L = o.length()[0];
    return std::max(2 * L / double(o.n), L * Tides::kReach / kTau / double(kMostModes));
}

double tides_bytes(const OutputSet& o, double smoothing) {
    const double m = double(cells_for(o.n, o.length()[0], smoothing)), k = double(modes_for(o.length()[0], smoothing));
    return 12 * m * m * m + 32 * k * k * k + 5e7;       // the averaged density, its copy and its transform; the modes
}

std::string tides_key(const OutputSet& o, double smoothing) {
    std::string k = o.root + "|" + std::to_string(o.n) + "|" + fmt_g(smoothing, 9);
    if (const FieldFile* f = o.file("density")) k += "|" + file_identity(f->path).value_or("-");
    return k;
}

bool tides_kept(const OutputSet& o, double smoothing) {
    const std::string key = tides_key(o, smoothing);
    std::lock_guard<std::mutex> l(g_lock);
    return std::any_of(g_tides.begin(), g_tides.end(), [&](const auto& t) { return t.first == key; });
}

std::shared_ptr<const Tides> tides(const std::shared_ptr<const OutputSet>& o, double smoothing, vol::Progress* progress) {
    if (const std::string why = tides_why(o.get()); !why.empty()) throw std::runtime_error(why);
    const double L = o->length()[0];
    if (smoothing < 0.999 * least_tides_smoothing(*o)) throw std::runtime_error("the grid does not resolve so little smoothing");
    const std::string key = tides_key(*o, smoothing);
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_tides.begin(); it != g_tides.end(); ++it)
            if (it->first == key) {
                g_tides.splice(g_tides.end(), g_tides, it);
                return g_tides.back().second;
            }
    }
    const auto stage = [&](const char* s) {
        if (progress && progress->cancel) throw vol::Cancelled();
        if (progress) progress->set_stage(s), progress->done = progress->total = 0;
    };
    if (const double free = available_memory_bytes(), needs = tides_bytes(*o, smoothing); free > 0 && needs > free)
        throw std::runtime_error("needs " + gb::memory(needs) + " of memory, " + gb::memory(free) + " free");
    stage("reading the density");
    const int64_t n = o->n, M = cells_for(n, L, smoothing), K = std::min(modes_for(L, smoothing), (M - 1) / 2), b = n / M;
    Grid<float> g;
    g.dim = 3, g.n0 = g.n1 = g.n2 = M;
    double mean = 0;
    {
        const auto lo = o->lo(), len = o->length();
        const vol::Average a = vol::average_window(o, "density", "", {lo[0], lo[1], lo[2]}, {lo[0] + len[0], lo[1] + len[1], lo[2] + len[2]}, int(M), progress);
        if (a.shape != std::array<int64_t, 3>{M, M, M}) throw std::runtime_error("the density could not be read");
        g.v.assign(a.values, a.values + a.size());
#pragma omp parallel for reduction(+ : mean)
        for (int64_t i = 0; i < M * M * M; i++) mean += g.v[size_t(i)];
        mean /= double(M * M * M);
    }
    if (!(mean > 0) || !std::isfinite(mean)) throw std::runtime_error("the density has cells without a value");
    stage("smoothing the density");
    auto t = std::make_shared<Tides>();
    t->smoothing_ = smoothing, t->K_ = K;
    {
        const PlannerThreads threads(vol::workers());
        const Spectrum F(g);
        std::vector<float>().swap(g.v);
        const float* d = F.modes();
        // an axis's part of a mode's factor: the averaging over b cells taken out, the phase from the first cell's centre to
        // the box's corner
        std::vector<std::complex<double>> part(static_cast<size_t>(2 * K + 1));
        for (int64_t m = -K; m <= K; m++) {
            const double block = m == 0 || b == 1 ? 1 : std::sin(M_PI * double(m) / double(M)) / (double(b) * std::sin(M_PI * double(m) / double(n)));
            part[size_t(m + K)] = std::polar(1 / block, -M_PI * double(m) / double(M));
        }
        const double s = kTau * smoothing / L, each = 1 / (mean * double(M) * double(M) * double(M));
        t->modes_.assign(size_t(2 * (2 * K + 1) * (2 * K + 1) * (K + 1)), 0.f);
#pragma omp parallel for schedule(static)
        for (int64_t i = -K; i <= K; i++)
            for (int64_t j = -K; j <= K; j++)
                for (int64_t l = 0; l <= K; l++) {
                    const double k2 = s * s * double(i * i + j * j + l * l);
                    if (k2 == 0 || k2 > Tides::kReach * Tides::kReach) continue;
                    const float* from = d + 2 * ((((i + M) % M) * M + (j + M) % M) * (M / 2 + 1) + l);
                    const auto v = std::complex<double>(from[0], from[1]) * part[size_t(i + K)] * part[size_t(j + K)] * part[size_t(l + K)] *
                                   ((l ? 2 : 1) * each * std::exp(-0.5 * k2));
                    float* to = &t->modes_[size_t(2 * (((i + K) * (2 * K + 1) + j + K) * (K + 1) + l))];
                    to[0] = float(v.real()), to[1] = float(v.imag());
                }
    }
    stage("finding the axes");
    {
        std::vector<double> at, all;
        for (int i = 0; i < 32; i++) at.push_back((i + 0.5) / 32);
        for (int i = 0; i < 16; i++) {
            Plane p;
            p.at = (i + 0.5) / 16;
            for (const auto& bar : t->bars(p, at, at)) all.push_back(bar.strength);
            if (progress && progress->cancel) throw vol::Cancelled();
        }
        const size_t k = size_t(0.95 * double(all.size()));
        std::nth_element(all.begin(), all.begin() + std::ptrdiff_t(k), all.end());
        t->strong_ = all[k];
    }
    std::lock_guard<std::mutex> l(g_lock);
    if (vol::volumes_capped()) return t;                // (a job runs)
    g_tides.emplace_back(key, t);
    int64_t bytes = held_locked();
    while (g_tides.size() > 1 && (bytes > kKept || g_tides.size() > 8)) bytes -= g_tides.front().second->bytes(), g_tides.pop_front();
    return t;
}

int64_t tides_held() {
    std::lock_guard<std::mutex> l(g_lock);
    return held_locked();
}

int64_t drop_tides() {
    std::lock_guard<std::mutex> l(g_lock);
    const int64_t n = held_locked();
    g_tides.clear();
    return n;
}

}  // namespace lamina::explore::marks
