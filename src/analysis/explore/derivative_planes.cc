// The mean-field velocity derivatives: see derivative_planes.h.
#include "derivative_planes.h"

#include "../../posix_compat.h"
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "../../env_knobs.h"
#include "derived_cube.h"
#include "field_values.h"
#include "../grids/fieldset.h"
#include "../base/free_later.h"
#include "grid_planes.h"
#include "../base/line_filter.h"
#include "../base/line_sums.h"
#include "running_loads.h"
#include "smoothed_cube.h"
#include "../base/util.h"

namespace lamina::explore {

using namespace grids;

namespace {

// the mean-field velocity gradient of a plane shown lately
struct MfKey {
    CubeKey key;
    int axis = 0;
    int64_t index = 0;
    double box = 0;
    bool operator==(const MfKey& o) const { return key == o.key && axis == o.axis && index == o.index && box == o.box; }
};
// the passes over the velocity grid under way: a plane one of them finds is waited for, never found again by another
struct MfPass : AheadPass {
    std::vector<MfKey> keys;
    std::vector<Gradient> got;
    bool done = false, failed = false;
};
// (under caches().lock, but for the cubes' two; never destroyed, as the caches)
struct Found {
    std::list<std::pair<MfKey, Gradient>> maps;
    // ... and of the whole cube's colour-range planes (cube_range's x-planes), apart: a range's 16 planes never push the
    // map's own out, and another derivative of the same velocity takes its range from them without a pass over the grid
    std::list<std::pair<MfKey, Gradient>> ranges;
    std::list<std::shared_ptr<MfPass>> passes;
    std::condition_variable cv;
    std::mutex cubes_lock;
    std::set<std::string> cubes_making;             // the derivatives' cubes being made
    std::set<std::string> no_cube;                  // velocity grids holding values that are not finite
};
Found& found() {
    static Found& f = *new Found;
    return f;
}
constexpr int64_t kMfPlaneBytes = int64_t(256e6);

// angular wave numbers of one axis (numpy's rfftfreq * 2 pi / box), the Nyquist mode zeroed
std::vector<double> half_wavenumbers(int64_t n, double box) {
    std::vector<double> k(static_cast<size_t>(n / 2 + 1));
    for (int64_t m = 0; m <= n / 2; m++) k[size_t(m)] = (2.0 * M_PI / box) * double(m);
    if (n % 2 == 0) k[size_t(n / 2)] = 0.0;
    return k;
}

constexpr long double kPiL = 3.141592653589793238462643383279502884L;    // (M_PIl is glibc-only)

// irfft(1j * k, n): the derivative's circular kernel, K[m] = -(2/n) sum_k k sin(2 pi k m / n)
std::vector<double> derivative_kernel(int64_t n, double box) {
    const auto k = half_wavenumbers(n, box);
    std::vector<double> K(static_cast<size_t>(n));
    for (int64_t m = 0; m < n; m++) {
        long double s = 0;
        for (int64_t j = 1; j <= (n - 1) / 2; j++)
            s += (long double)k[size_t(j)] * std::sin(2.0L * kPiL * (long double)((j * m) % n) / (long double)n);
        K[size_t(m)] = double(-2.0L * s / (long double)n);
    }
    return K;
}

// the derivative along one axis of a plane (rows x cols x 3), spectral: the transform of each line times i k and back;
// point p's component a goes to out[p point + a comp]. The lines are independent, a line holding a value that is not
// finite is NaN throughout. (Given up: what is left of 'out' is not set; the caller's check says so)
void spectral_derivative(const double* plane, int64_t n, int pa, double box, double* out, int64_t point, int64_t comp,
                         const GivenUp& given_up) {
    using Filter = LineFilter<double>;
    constexpr int64_t P = Filter::P;
    const Filter d(n, half_wavenumbers(n, box), true);
    // the lines: 3 n of them, value m of line q (component q % 3) at the point first(q) + m step
    const int64_t lines = 3 * n, step = pa == 0 ? n : 1;
    auto first = [&](int64_t q) { return pa == 0 ? q / 3 : q / 3 * n; };
#pragma omp parallel if (n >= 128)
    {
        AlignedArray<double> x(d.buffer()), work(d.buffer());
#pragma omp for schedule(static)
        for (int64_t q0 = 0; q0 < lines; q0 += P) {
            if (given_up()) continue;
            const int64_t have = std::min(P, lines - q0);
            int64_t at[P], to[P];                   // (each line's first value in the plane and in 'out')
            for (int64_t l = 0; l < P; l++) {
                const int64_t q = q0 + std::min(l, have - 1);
                at[l] = first(q) * 3 + q % 3, to[l] = first(q) * point + q % 3 * comp;
            }
            double* const in = x.data();
            double bad[P] = {};                     // (0 for finite values, else NaN)
            for (int64_t m = 0; m < n; m++)
                for (int64_t l = 0; l < P; l++) {
                    const double v = plane[at[l] + m * step * 3];
                    in[P * m + l] = v;
                    bad[l] += v * 0.0;
                }
            for (int64_t l = 0; l < P; l++)
                if (std::isnan(bad[l]))
                    for (int64_t m = 0; m < n; m++) in[P * m + l] = 0.0;
            const double* r = d.apply(in, work.data());
            for (int64_t m = 0; m < n; m++)
                for (int64_t l = 0; l < have; l++) out[to[l] + m * step * point] = r[P * m + l] + bad[l];
        }
    }
}

// dtfelib.fields._velgrad_terms: each output component as (a, b, coef) terms of g_ab
using Terms = std::vector<std::vector<std::tuple<int, int, double>>>;
Terms velgrad_terms(const std::string& name) {
    Terms t;
    if (name == "gradient") {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) t.push_back({{a, b, 1.0}});
    } else if (name == "divergence") {
        t.push_back({{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    } else if (name == "shear") {
        for (int i = 0; i < 2; i++)
            for (int j = i; j < 3; j++) {
                if (i == j) {
                    std::vector<std::tuple<int, int, double>> c;
                    for (int d = 0; d < 3; d++) c.emplace_back(d, d, d == i ? 2.0 / 3.0 : -1.0 / 3.0);
                    t.push_back(c);
                } else {
                    t.push_back({{i, j, 0.5}, {j, i, 0.5}});
                }
            }
    } else if (name == "vorticity") {
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++) t.push_back({{i, j, 0.5}, {j, i, -0.5}});
    } else {
        throw std::invalid_argument("no mean-field " + name);
    }
    return t;
}

double to_real(double v, int bytes) { return bytes == 4 ? double(float(v)) : v; }

// inside a pass's parallel loops: the team's own thread takes a boost asked meanwhile (the cube's x-plane sums are one
// slab, cstep = n: no check between slabs). The OpenMP workers keep the default QoS class: lowered with the pass
// ahead (gui-speed-18) they stretched it to 5-8 s on the Mac and slowed the smoothing finals made beside it
// (130-180 -> 250-480 ms), with no gain in the finals that wait on a pass
static void follow_pass_qos(const AheadPass* p) {
    if (p && omp_get_thread_num() == 0) boost_pass_if_asked();
}

// One pass over the velocity grid for the planes 'at' (each normal to its own axis: a map's plane and the colour
// range's x-planes share a pass): each plane's derivative along its axis (the grid's line through each point summed
// with the spectral kernel, 'normal') and its own velocity ('plane', for the two derivatives in it). Every sum runs
// over the line in the same order as a pass for one plane alone, so a plane comes out the same whichever planes share
// its pass. Slabs of x-layers: the cached cube, else read off the file on a thread of its own while the one before is
// summed on all of them.
struct GradPass {
    std::vector<RawDoubles> normal, plane;
};
template <class T>
GradPass gradient_pass(const OutputSet& o, const FieldFile* vf, const std::vector<PlaneAt>& at,
                       const std::vector<std::vector<double>>& w) {
    const int64_t n = o.n, row = n * 3, layer = n * row, K = int64_t(at.size());
    constexpr int64_t bytes = sizeof(T);
    GradPass gp;
    for (int64_t k = 0; k < K; k++)                      // (set to zero where the first sums go in)
        gp.normal.emplace_back(static_cast<size_t>(n * n * 3)), gp.plane.emplace_back(static_cast<size_t>(n * n * 3));
    std::array<std::vector<int64_t>, 3> by;             // the planes normal to each axis (their places in 'at')
    for (int64_t k = 0; k < K; k++) by[size_t(at[size_t(k)].axis)].push_back(k);
    const AheadPass* pass = marks().pass;                         // (follow_pass_qos in the loops)
    const GivenUp given_up;                              // (asked in the loops too: what is summed is then not used)
    auto sum_slab = [&](const char* base, int64_t s, int64_t e) {
        auto val = [&](int64_t i, int64_t t) {          // value t of x-layer i (s <= i < e)
            T x;
            std::memcpy(&x, base + ((i - s) * layer + t) * bytes, bytes);
            return double(x);
        };
        // the weights and the sums of the planes 'ks', from row 'first' and value 't0' on
        struct Lines {
            std::vector<const double*> w;
            std::vector<double*> out;
        };
        auto lines_of = [&](const std::vector<int64_t>& ks, int64_t first, int64_t t0) {
            Lines L;
            for (int64_t k : ks) L.w.push_back(w[size_t(k)].data() + first), L.out.push_back(gp.normal[size_t(k)].data() + t0);
            return L;
        };
        // out[t] += sum over the rows r of w[r] v[from + r stride + t], t < count
        auto line_sums = [&](const char* b, int64_t from, int64_t stride, int64_t rows, int64_t count, const Lines& L) {
            if constexpr (sizeof(T) == sizeof(float)) {
                add_line_sums(reinterpret_cast<const float*>(b) + from, stride, rows, count, L.w.data(), L.out.data(),
                              int(L.w.size()));
            } else {
                for (int64_t r = 0; r < rows; r++)
                    for (size_t q = 0; q < L.w.size(); q++)
                        for (int64_t t = 0; t < count; t++) {
                            T x;
                            std::memcpy(&x, b + (from + r * stride + t) * bytes, bytes);
                            L.out[q][t] += L.w[q][r] * double(x);
                        }
            }
        };
        if (!by[0].empty()) {                           // normal[t] += w[i] v[i, t], i in order
            // a chunk of the layer at a time, every layer of the slab summed into it (line_sums.h)
            constexpr int64_t kChunk = 2048;
            const int64_t chunks = (layer + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < chunks; ch++) {
                follow_pass_qos(pass);
                if (given_up()) continue;
                const int64_t t0 = ch * kChunk, m = std::min(layer, t0 + kChunk) - t0;
                const Lines L = lines_of(by[0], s, t0);
                if (s == 0)
                    for (double* to : L.out) std::fill_n(to, m, 0.0);
                line_sums(base, t0, layer, e - s, m, L);
                for (int64_t k : by[0])
                    if (const int64_t i = at[size_t(k)].index; i >= s && i < e)
                        for (int64_t t = t0; t < t0 + m; t++) gp.plane[size_t(k)][size_t(t)] = val(i, t);
            }
        }
        if (!by[1].empty()) {                           // normal[i, l, c] += v[i, j, l, c] w[j], j in order
            // (a chunk of the rows at a time: a slab may have fewer layers than there are cores)
            constexpr int64_t kChunk = 1024;
            const int64_t chunks = (row + kChunk - 1) / kChunk;
#pragma omp parallel for collapse(2) schedule(static)
            for (int64_t i = s; i < e; i++)
                for (int64_t ch = 0; ch < chunks; ch++) {
                    follow_pass_qos(pass);
                    if (given_up()) continue;
                    const int64_t t0 = ch * kChunk, m = std::min(row, t0 + kChunk) - t0;
                    const Lines L = lines_of(by[1], 0, i * row + t0);
                    for (double* to : L.out) std::fill_n(to, m, 0.0);
                    line_sums(base, (i - s) * layer + t0, row, n, m, L);
                    for (int64_t k : by[1])
                        for (int64_t t = t0; t < t0 + m; t++)
                            gp.plane[size_t(k)][size_t(i * row + t)] = val(i, at[size_t(k)].index * row + t);
                }
        }
        if (!by[2].empty()) {                           // normal[i, j, c] = sum over l of v[i, j, l, c] w[l]
#pragma omp parallel
            {
                Lines L = lines_of(by[2], 0, 0);
#pragma omp for collapse(2) schedule(static)
                for (int64_t i = s; i < e; i++)
                    for (int64_t j = 0; j < n; j++) {
                        if (j % 64 == 0) follow_pass_qos(pass);
                        if (given_up()) continue;
                        for (size_t q = 0; q < by[2].size(); q++)
                            L.out[q] = gp.normal[size_t(by[2][q])].data() + (i * n + j) * 3;
                        if constexpr (sizeof(T) == sizeof(float)) {
                            dot_line_sums(reinterpret_cast<const float*>(base) + (i - s) * layer + j * row, n, L.w.data(),
                                          L.out.data(), int(L.w.size()));
                        } else {
                            for (size_t q = 0; q < L.w.size(); q++)
                                for (int c = 0; c < 3; c++) {
                                    double sum = 0.0;
                                    for (int64_t l = 0; l < n; l++) sum += val(i, j * row + l * 3 + c) * L.w[q][l];
                                    L.out[q][c] = sum;
                                }
                        }
                        for (int64_t k : by[2])
                            for (int c = 0; c < 3; c++)
                                gp.plane[size_t(k)][size_t((i * n + j) * 3 + c)] =
                                    val(i, j * row + at[size_t(k)].index * 3 + c);
                    }
            }
        }
    };
    await_cube_load(vf->path);                      // (a load of this grid running: its cube, not a second read)
    Bytes cube = cached_cube(vf->path, n * layer * bytes, std::nullopt);
    // slabs of 64 MB; planes normal to x sum every layer into a whole layer of their own, so the slabs read off the file
    // are larger for them (each slab is one sweep over those sums, which no cache holds), and the cached cube is one slab
    int64_t step = std::max<int64_t>(1, (int64_t(64) << 20) / (layer * bytes));
    if (!by[0].empty()) step = std::max(step, std::min(n, budget_now() / 8 / (2 * layer * bytes)));
    if (cube) {
        const int64_t cstep = by[0].empty() ? step : n;
        auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(2));
        for (int64_t s = 0; s < n; s += cstep) {
            boost_pass_if_asked();
            yield_cpu_to_maps(cpu_left);
            sum_slab(cube->data() + s * layer * bytes, s, std::min(n, s + cstep));
            given_up.check();
        }
        check_lost(vf->path, cube);
        return gp;
    }
    const ReadFd in(vf->path);
    std::vector<char> cur, next;
    auto read_slab = [&](std::vector<char>& b, int64_t s) {      // in 4 parts side by side (one stream of preads
        const int64_t e = std::min(n, s + step);                  // copies out of the page cache at half the speed)
        const int64_t total = (e - s) * layer * bytes, part = (total + 3) / 4;
        b.resize(size_t(total));
        std::exception_ptr err;
        std::mutex m;
        std::vector<std::thread> ts;
        for (int64_t p0 = 0; p0 < total; p0 += part)
            ts.emplace_back([&, p0] {
                try {
                    in.read(b.data() + p0, std::min(part, total - p0), s * layer * bytes + p0);
                } catch (...) {
                    std::lock_guard<std::mutex> l(m);
                    if (!err) err = std::current_exception();
                }
            });
        for (auto& t : ts) t.join();
        if (err) std::rethrow_exception(err);
    };
    // work ahead of the user lets a map being made read first (its slabs would queue the map's reads behind them)
    auto pause_left = std::chrono::steady_clock::duration(std::chrono::seconds(30));
    std::atomic<bool> paused{false};
    auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(2));
    auto yield = [&] {
        given_up.check();
        boost_pass_if_asked();
        if (marks().background > 0 && marks().urgent == 0 && !marks().boosted) yield_to_maps(nullptr, pause_left, paused);
        yield_cpu_to_maps(cpu_left);
    };
    yield();
    read_slab(cur, 0);
    for (int64_t s = 0; s < n; s += step) {
        yield();
        std::exception_ptr err;
        std::thread ahead;
        if (s + step < n)
            ahead = std::thread([&] {
                try {
                    read_slab(next, s + step);
                } catch (...) {
                    err = std::current_exception();
                }
            });
        try {
            sum_slab(cur.data(), s, std::min(n, s + step));
        } catch (...) {
            if (ahead.joinable()) ahead.join();
            throw;
        }
        if (ahead.joinable()) ahead.join();
        if (err) std::rethrow_exception(err);
        std::swap(cur, next);
    }
    return gp;
}

// the gradient planes g[p * 9 + a * 3 + b] = dv_a/dx_b of the planes 'at' (each normal to its axis), one pass for all
std::vector<RawDoubles> compute_gradient_planes(const OutputSet& o, const FieldFile* vf, const std::vector<PlaneAt>& at) {
    const int64_t n = o.n;
    for (const PlaneAt& p : at)
        if (p.axis < 0 || p.axis > 2 || p.index < 0 || p.index >= n)
            throw std::runtime_error("plane " + std::to_string(p.index) + " along axis " + std::to_string(p.axis) +
                                     " is outside the " + std::to_string(n) + "³ grid");
    read_copy(o, *vf);
    const double box = o.length()[0];
    const auto Kd = derivative_kernel(n, box);
    std::vector<std::vector<double>> w;
    for (const PlaneAt& p : at) {
        std::vector<double> wk(static_cast<size_t>(n));
        for (int64_t j = 0; j < n; j++) wk[size_t(j)] = Kd[size_t(((p.index - j) % n + n) % n)];
        w.push_back(std::move(wk));
    }
    GradPass gp = o.bytes == 4 ? gradient_pass<float>(o, vf, at, w) : gradient_pass<double>(o, vf, at, w);
    const AheadPass* pass = marks().pass;
    const GivenUp given_up;
#pragma omp parallel
    follow_pass_qos(pass);                              // (a boost asked during the sums, taken before the planes')
    const int64_t K = int64_t(at.size());
    std::vector<RawDoubles> out(static_cast<size_t>(K));
    std::exception_ptr err;
    // several planes side by side, each on a thread; a few of them one after another, each on all
#pragma omp parallel for schedule(dynamic, 1) if (2 * K >= omp_get_max_threads())
    for (int64_t q = 0; q < K; q++) {
        try {
            const int axis = at[size_t(q)].axis;
            int rest[2], r = 0;
            for (int a = 0; a < 3; a++)
                if (a != axis) rest[r++] = a;
            RawDoubles g(static_cast<size_t>(n * n * 9));
            const RawDoubles &normal = gp.normal[size_t(q)], &plane = gp.plane[size_t(q)];
#pragma omp parallel for schedule(static)
            for (int64_t p = 0; p < n * n; p++)
                for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = normal[size_t(p * 3 + a)];
            if (given_up()) continue;
            for (int pa = 0; pa < 2; pa++) spectral_derivative(plane.data(), n, pa, box, g.data() + rest[pa], 9, 3, given_up);
            RawDoubles().swap(gp.normal[size_t(q)]);
            RawDoubles().swap(gp.plane[size_t(q)]);
            out[size_t(q)] = std::move(g);
        } catch (...) {
#pragma omp critical(lamina_gradient_planes)
            if (!err) err = std::current_exception();
        }
    }
    if (err) std::rethrow_exception(err);
    given_up.check();
    return out;
}

std::vector<double> values_from_gradient(const double* g, int64_t cells, const std::string& name, int bytes) {
    // (the terms flattened once: a component's (offset, coef) pairs, summed in the order the table gives them)
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<int> start(size_t(nc) + 1, 0), off;
    std::vector<double> coef;
    for (int c = 0; c < nc; c++) {
        for (const auto& [a, b, k] : terms[size_t(c)]) off.push_back(a * 3 + b), coef.push_back(k);
        start[size_t(c) + 1] = int(off.size());
    }
    std::vector<double> out(static_cast<size_t>(cells * nc));
#pragma omp parallel for schedule(static) if (cells >= 16384)
    for (int64_t i = 0; i < cells; i++) {
        const double* gi = g + i * 9;
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int t = start[size_t(c)]; t < start[size_t(c) + 1]; t++) s = s + coef[size_t(t)] * gi[off[size_t(t)]];
            out[size_t(i * nc + c)] = to_real(s, bytes);
        }
    }
    return out;
}

// ---- a mean-field derivative for every cell (derived_cube.h), kept with the component cubes: once the
// velocity grid is in memory it costs about what a colour range's 16 planes do, and every plane, range and average of
// the map is then read off it. Its values are the planes' own: each component rounded to float32 as theirs, times the
// map's factor when read (a norm is rounded to float32 once more).

// what the map shows of the field (component_values' cases), as derived_cube takes it
DerivedField derived_field_of(const std::string& name, const std::string& component_in) {
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<std::pair<int, double>> all;                 // (the grid's component, its factor), in the map's order
    if (is_curl_field(name) && nc == 3) all = {{2, -2.0}, {1, 2.0}, {0, -2.0}};
    else
        for (int c = 0; c < nc; c++) all.emplace_back(c, is_curl_field(name) ? -2.0 : 1.0);
    DerivedField f;
    std::vector<int> take;
    if (nc > 1) {
        const ComponentRule rule = component_rule(name, nc, 3, component_in);
        if (rule.kind == ComponentRule::Kind::norm || rule.kind == ComponentRule::Kind::magnitude) {
            f.value = rule.kind == ComponentRule::Kind::norm ? DerivedField::Value::norm : DerivedField::Value::magnitude;
            for (int c = 0; c < nc; c++) take.push_back(c);
        } else if (rule.kind == ComponentRule::Kind::trace) {
            f.value = DerivedField::Value::sum;
            for (int c = 0; c < rule.at; c++) take.push_back(c * rule.at + c);
        } else {
            take.push_back(rule.at);
        }
    } else {
        take.push_back(0);
    }
    for (int c : take) {
        std::vector<DerivedField::Term> t;
        for (const auto& [a, b, k] : terms[size_t(all[size_t(c)].first)]) t.push_back({a, b, k});
        f.comps.push_back(std::move(t));
        f.scale.push_back(all[size_t(c)].second);
    }
    return f;
}

std::optional<std::string> derived_key(const OutputSet& o, const std::string& name, const std::string& component) {
    const FieldFile* vf = o.file("velocity");
    const auto id = vf ? file_identity(vf->path) : std::nullopt;
    if (!id) return std::nullopt;
    char box[40];
    std::snprintf(box, sizeof box, "%.17g", o.length()[0]);
    return "derived|" + *id + "|" + name + "|" + component + "|" + box;
}

std::shared_ptr<const CompCube> kept_comp(const std::string& key) {
    const CachesLock l;
    for (auto it = caches().comp.begin(); it != caches().comp.end(); ++it)
        if (it->first == key) {
            caches().comp.splice(caches().comp.end(), caches().comp, it);
            return caches().comp.back().second;
        }
    return nullptr;
}

}  // namespace

std::vector<Gradient> grids::gradient_planes(const OutputSet& o, const std::vector<PlaneAt>& at) {
    const FieldFile* vf = o.file("velocity");
    if (!vf) throw std::runtime_error("no velocity grid");
    const auto key = cube_key(vf->path);
    if (!key) throw std::runtime_error(unread(vf->path));
    as_listed(vf->path, key->size, o.n * o.n * o.n * vf->ncomp * o.bytes);
    std::vector<Gradient> out(at.size());
    std::vector<PlaneAt> missing;
    std::vector<std::pair<size_t, std::shared_ptr<MfPass>>> waits;     // (plane asked for, the pass finding it)
    auto mine = std::make_shared<MfPass>();
    {
        const CachesLock l;
        for (size_t q = 0; q < at.size(); q++) {
            const MfKey k{*key, at[q].axis, at[q].index, o.length()[0]};
            for (auto* store : {&found().maps, &found().ranges}) {
                for (auto it = store->begin(); it != store->end(); ++it)
                    if (it->first == k) {
                        store->splice(store->end(), *store, it);
                        out[q] = store->back().second;
                        break;
                    }
                if (out[q]) break;
            }
            if (out[q]) continue;
            std::shared_ptr<MfPass> other;
            for (const auto& p : found().passes)
                if (std::find(p->keys.begin(), p->keys.end(), k) != p->keys.end()) other = p;
            if (other) waits.emplace_back(q, other);
            else if (std::find(missing.begin(), missing.end(), at[q]) == missing.end()) {
                missing.push_back(at[q]);
                mine->keys.push_back(k);
            }
        }
        mine->background = marks().background > 0 && marks().urgent == 0;
        for (const auto& wait : waits) wait.second->waiting.fetch_add(1);
        if (!missing.empty()) found().passes.push_back(mine);
    }
    struct Waiting {                                     // (however this thread leaves)
        std::vector<std::pair<size_t, std::shared_ptr<MfPass>>>& on;
        ~Waiting() {
            for (const auto& wait : on) wait.second->waiting.fetch_sub(1);
        }
    } const waiting{waits};
    if (!missing.empty()) {
        std::vector<RawDoubles> made;
        struct PassScope {                          // (marks().pass for boost_pass_if_asked; back at utility after a boost)
            explicit PassScope(MfPass* p) { marks().pass = p; }
            ~PassScope() {
                marks().pass = nullptr;
                if (marks().boosted) {
                    marks().boosted = false;
                    if (marks().background > 0 && marks().urgent == 0) (void)lower_thread_qos();
                }
            }
        };
        try {
            const PassScope scope(mine.get());
            made = compute_gradient_planes(o, vf, missing);
        } catch (...) {
            const CachesLock l;
            mine->done = mine->failed = true;
            found().passes.remove(mine);
            found().cv.notify_all();
            throw;
        }
        const CachesLock l;
        for (auto* store : {&found().maps, &found().ranges})
            store->remove_if([&](const auto& e) { return e.first.key.path == key->path && !(e.first.key == *key); });
        const int64_t nb = int64_t(o.n * o.n * 9 * int64_t(sizeof(double)));
        int64_t ranged = 0;
        for (const PlaneAt& p : missing) ranged += p.range ? nb : 0;
        const bool keep_range = ranged <= budget_now() / 4;
        for (size_t m = 0; m < missing.size(); m++) {
            auto g = std::make_shared<const RawDoubles>(std::move(made[m]));
            mine->got.push_back(g);
            for (size_t q = 0; q < at.size(); q++)
                if (at[q] == missing[m]) out[q] = g;
            auto& store = missing[m].range ? found().ranges : found().maps;
            const int64_t budget = missing[m].range ? (keep_range ? budget_now() / 4 : 0)
                                                    : std::max({kMfPlaneBytes, 2 * nb, budget_now() / 4});
            if (nb <= budget) {
                int64_t used = 0;
                for (const auto& e : store) used += int64_t(e.second->size() * sizeof(double));
                while (!store.empty() && used + nb > budget) {
                    used -= int64_t(store.front().second->size() * sizeof(double));
                    store.pop_front();
                }
                store.emplace_back(mine->keys[m], g);
            }
        }
        mine->done = true;
        found().passes.remove(mine);
        found().cv.notify_all();
    }
    if (waits.empty()) return out;
    std::vector<PlaneAt> again;                          // (another pass failed: found here)
    std::vector<size_t> again_q;
    {
        const ForegroundRead::Pause pause;      // (a pass ahead of the user finds them: it goes on meanwhile)
        std::unique_lock<std::mutex> l(caches().lock);
        for (auto& wait : waits) {
            const auto q = wait.first;
            const auto& p = wait.second;
            if ((marks().background == 0 || marks().urgent > 0) && p->background && !p->boost.exchange(true)) {   // (its maker speeds up)
                static const bool times = Env::flag("LAMINA_RANGE_TIMES");
                if (times) std::fprintf(stderr, "range: a pass ahead asked to boost (a %s waits on it)\n", marks().urgent ? "range" : "map");
            }
            wait_here(found().cv, l, [&] { return p->done; });
            if (!p->failed) {
                const MfKey k{*key, at[q].axis, at[q].index, o.length()[0]};
                const size_t i = size_t(std::find(p->keys.begin(), p->keys.end(), k) - p->keys.begin());
                if (i < p->got.size()) out[q] = p->got[i];
            }
            if (!out[q]) again.push_back(at[q]), again_q.push_back(q);
        }
    }
    if (!again.empty()) {
        auto g = gradient_planes(o, again);
        for (size_t i = 0; i < again.size(); i++) out[again_q[i]] = g[i];
    }
    return out;
}

void prefetch_mean_field(const OutputSet& o, int axis, const std::vector<int64_t>& indices) {
    if (indices.empty() || o.dim != 3 || !o.box || !o.file("velocity")) return;
    const int64_t n = o.n, per = 6 * 8 * n * n;
    const size_t group = size_t(std::clamp<int64_t>(budget_now() / 4 / std::max<int64_t>(1, per), 1, 32));
    for (size_t b = 0; b < indices.size(); b += group) {
        std::vector<PlaneAt> at;
        for (size_t i = b; i < std::min(indices.size(), b + group); i++)
            if (indices[i] >= 0 && indices[i] < n) at.push_back(PlaneAt{axis, indices[i], false});
        if (!at.empty()) gradient_planes(o, at);
    }
}

std::vector<std::vector<double>> mean_field_gradient_planes(const OutputSet& o, int axis,
                                                            const std::vector<int64_t>& indices) {
    std::vector<PlaneAt> at;
    for (int64_t i : indices) at.push_back(PlaneAt{axis, i, false});
    std::vector<std::vector<double>> out;
    for (const auto& p : gradient_planes(o, at)) out.emplace_back(p->begin(), p->end());
    return out;
}

std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index) {
    const Gradient g = gradient_planes(o, {PlaneAt{axis, index, false}})[0];
    return {g->begin(), g->end()};
}

std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes) {
    return values_from_gradient(g.data(), cells, name, bytes);
}

std::optional<FieldFile> grids::written_mean_field(const OutputSet& o, const std::string& name) {
    const std::string path = o.mean_field_file(name);
    if (path.empty()) return std::nullopt;
    return FieldFile{name, path, ncomp_of(name, 3), o.file("velocity")->averaged};
}

size_t grids::planes_at_once(const OutputSet& o, const FieldFile& f) {
    return size_t(std::clamp<int64_t>((int64_t(256) << 20) / (o.n * o.n * f.ncomp * o.bytes), 1, 16));
}

std::vector<double> grids::mean_values(const OutputSet& o, const std::string& name, const RawDoubles& g) {
    return values_from_gradient(g.data(), o.n * o.n, name, o.bytes);
}

bool grids::gradient_kept(const OutputSet& o, int axis, int64_t index) {
    const FieldFile* vf = o.file("velocity");
    const auto key = vf ? cube_key(vf->path) : std::nullopt;
    if (!key) return false;
    const MfKey k{*key, axis, index, o.length()[0]};
    const CachesLock l;
    for (const auto* store : {&found().maps, &found().ranges})
        if (std::any_of(store->begin(), store->end(), [&](const auto& e) { return e.first == k; })) return true;
    return false;
}

bool grids::within_planes(const std::string& name, const std::string& component, int axis) {
    const DerivedField f = derived_field_of(name, component);
    for (const auto& terms : f.comps)
        for (const auto& t : terms)
            if (t.b == axis) return false;
    return true;
}
std::vector<Plane> grids::planes_within(const OutputSet& o, const std::string& name, const std::string& component, int axis,
                                 const std::vector<int64_t>& indices) {
    const FieldFile& vf = *o.file("velocity");
    const int64_t n = o.n;
    const int rest[2] = {axis == 0 ? 1 : 0, axis == 2 ? 1 : 2};
    const GivenUp given_up;
    std::vector<Plane> out;
    const size_t group = planes_at_once(o, vf);
    for (size_t b = 0; b < indices.size(); b += group) {
        const std::vector<int64_t> part(indices.begin() + b, indices.begin() + std::min(indices.size(), b + group));
        for (const PlaneCells& c : plane_cells(o, vf, axis, part)) {
            const auto v = plane_values(c, n, 3, o.bytes);
            check_lost(vf.path, c.cube);
            RawDoubles g(static_cast<size_t>(n * n * 9));
#pragma omp parallel for schedule(static) if (n >= 128)
            for (int64_t p = 0; p < n * n; p++)
                for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = 0.0;         // (not used)
            for (int pa = 0; pa < 2; pa++)
                spectral_derivative(v.data(), n, pa, o.length()[0], g.data() + rest[pa], 9, 3, given_up);
            given_up.check();
            Plane p = make_plane(0, 0);
            p.n0 = p.n1 = n;
            p.v = component_values(o, name, mean_values(o, name, g), n * n, component);
            out.push_back(std::move(p));
        }
    }
    return out;
}

std::shared_ptr<const CompCube> grids::derived_values(const OutputSet& o, const std::string& name, const std::string& component,
                                                      bool make, const std::function<bool()>& go_on) {
    static const bool off = ::Env::flag("LAMINA_NO_DERIVED_CUBE");
    const FieldFile* vf = o.file("velocity");
    if (off || !vf || o.dim != 3 || !o.box || o.bytes != 4 || vf->ncomp != 3 || o.n < 16) return nullptr;
    const auto key = derived_key(o, name, component);
    if (!key) return nullptr;
    if (auto v = kept_comp(*key)) return v;
    if (!make) return nullptr;
    const int64_t n = o.n, cells = n * n * n, vb = cells * 12, bytes = cells * int64_t(sizeof(float));
    if (vb + bytes > budget_now()) return nullptr;
    const DerivedField field = derived_field_of(name, component);
    const bool user = marks().background == 0 || marks().urgent > 0;
    const std::string vid = file_identity(vf->path).value_or("");
    {
        std::lock_guard<std::mutex> l(found().cubes_lock);
        if (found().no_cube.count(vid)) return nullptr;
    }
    static const bool times = Env::flag("LAMINA_RANGE_TIMES");
    // work ahead of the user keeps to the room there is; the memory: the cube, the derivatives along x of a part of
    // the box, and what is left to the other programs
    if (!user) {
        const int64_t held = cube_kept(vf->path) ? 0 : vb;
        if (cube_room() < bytes + held) return nullptr;
    }
    int64_t most = bytes;
    if (const double free_b = available_memory_bytes(); free_b > 0) {
        const double leave = std::min(kSmooth3dHeadroomGB * gb::kMemory, physical_memory_bytes() / 16);
        const double left = free_b - double(bytes) - leave - (cube_kept(vf->path) ? 0.0 : double(vb));
        if (left < double(bytes) / 4) return nullptr;
        most = std::min(most, int64_t(left));
    }
    struct Making {                                         // one thread at a time makes it
        const std::string& key;
        const bool mine;
        explicit Making(const std::string& k) : key(k), mine(take(k)) {}
        ~Making() {
            if (!mine) return;
            std::lock_guard<std::mutex> l(found().cubes_lock);
            found().cubes_making.erase(key);
        }
        static bool take(const std::string& k) {
            std::lock_guard<std::mutex> l(found().cubes_lock);
            return found().cubes_making.insert(k).second;
        }
    } const making(*key);
    if (!making.mine) return nullptr;
    await_cube_load(vf->path);                              // (a load of this grid running: its cube)
    if (go_on && !go_on()) return nullptr;
    if (!user && !cube_kept(vf->path)) return nullptr;      // (ahead of the user: no read of a whole grid, which
                                                            // could not be stopped)
    const Bytes vel = cached_cube(vf->path, vb, std::nullopt);
    if (!vel) return nullptr;
    uint64_t gen;
    {
        const CachesLock l;
        gen = caches().drop_gen;
        if (const auto ck = cube_key(vf->path)) (void)find_cube_locked(*ck);     // (used now: not the one let go of)
        make_room_locked(bytes);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto out = std::make_shared<CompCube>(static_cast<size_t>(cells));
    auto cpu_left = std::chrono::steady_clock::duration(std::chrono::seconds(4));
    bool finite = true;
    const bool ok = derived_cube(reinterpret_cast<const float*>(vel->data()), n, o.length()[0], field, most, out->data(),
                                 [&] {
                                     if (!user) yield_cpu_to_maps(cpu_left);
                                     if (go_on && !go_on()) return false;
                                     return !(caches().capped || vel->lost());
                                 },
                                 &finite, cancel_flag());
    stop_if_cancelled();
    if (times)
        std::fprintf(stderr, "derived: %s %s, every cell, %d parts, %.2f s%s\n", name.c_str(), component.c_str(),
                     int(derived_cube_parts(n, field, most)),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ok ? "" : " (stopped)");
    check_lost(vf->path, vel);
    if (!ok) {
        if (!finite) {
            std::lock_guard<std::mutex> l(found().cubes_lock);
            found().no_cube.insert(vid);
        }
        return nullptr;
    }
    const CachesLock l;
    if (gen == caches().drop_gen && bytes <= budget_now()) {
        make_room_locked(bytes);
        caches().comp.emplace_back(*key, out);
    }
    return out;
}

std::optional<FieldFile> grids::source_file(const OutputSet& o, const std::string& name, const std::string& gradient) {
    if (o.from_velocity(name, gradient)) return written_mean_field(o, name);
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("no " + name + " grid");
    return *f;
}

bool prefetch_derived(const OutputSet& o, const std::string& name, const std::string& component,
                      const std::string& gradient, const std::function<bool()>& go_on) {
    return o.dim == 3 && o.computes_mean_field(name, gradient) && derived_values(o, name, component, true, go_on) != nullptr;
}

bool derived_kept(const OutputSet& o, const std::string& name, const std::string& component, const std::string& gradient) {
    if (o.dim != 3 || !o.computes_mean_field(name, gradient)) return false;
    const auto key = derived_key(o, name, component);
    return key && kept_comp(*key) != nullptr;
}

int64_t grids::gradient_bytes_locked() {
    int64_t own = 0;
    for (const auto& e : found().maps) own += int64_t(e.second->size() * sizeof(double));
    for (const auto& e : found().ranges) own += int64_t(e.second->size() * sizeof(double));
    return own;
}
void grids::drop_gradients_locked() { free_later(found().maps, found().ranges); }

}  // namespace lamina::explore
