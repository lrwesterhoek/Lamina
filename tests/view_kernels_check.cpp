// What Explore's maps are computed with against the plain formulas in double precision: the circular line filters
// (src/analysis/base/line_filter.h: smoothing, derivatives), the weighted sums of a grid's lines (line_sums.cc) and a
// field derived from a whole velocity grid at once (derived_cube.cc).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

#include "../src/analysis/explore/derived_cube.h"
#include "../src/analysis/base/line_filter.h"
#include "../src/analysis/base/line_sums.h"

using namespace lamina;

static int fails = 0;
static void report(const std::string& what, double err, double most) {
    const bool ok = err <= most;             // (false for NaN)
    std::printf("   %s  %s: %.2g (at most %.2g)\n", ok ? "ok  " : "FAIL", what.c_str(), err, most);
    if (!ok) fails++;
}

// the kernel of a spectrum as a circular convolution: out_j = sum over i of h[(j - i) mod n] x_i
static std::vector<double> kernel(int64_t n, const std::vector<double>& s, bool odd) {
    std::vector<double> h(static_cast<size_t>(n));
    for (int64_t d = 0; d < n; d++) {
        double sum = odd ? 0.0 : s[0];
        for (int64_t k = 1; 2 * k <= n; k++) {
            const double a = 2 * M_PI * double(k * d % n) / double(n);
            if (2 * k == n) sum += odd ? 0.0 : s[size_t(k)] * std::cos(a);
            else sum += odd ? -2 * s[size_t(k)] * std::sin(a) : 2 * s[size_t(k)] * std::cos(a);
        }
        h[size_t(d)] = sum / double(n);
    }
    return h;
}

template <class Real>
static void filters(const char* name, double most) {
    std::mt19937_64 rng(5);
    std::normal_distribution<double> g;
    constexpr int64_t P = LineFilter<Real>::P;
    double worst = 0, copies = 0;
    for (const int64_t n : {4, 6, 15, 16, 30, 34, 64, 91, 128, 200, 512})
        for (const bool odd : {false, true}) {
            std::vector<double> s;
            for (int64_t k = 0; k <= n / 2; k++) s.push_back(odd ? double(k) : std::exp(-0.5 * std::pow(3.0 * double(k) / double(n), 2)));
            const LineFilter<Real> f(n, s, odd);
            const auto h = kernel(n, s, odd);
            for (const int64_t have : {P, P - 3, int64_t(1)}) {
                std::vector<float> rows(size_t(P * (n + 5))), back(rows.size(), -7.0f);
                for (float& v : rows) v = float(g(rng));
                AlignedArray<Real> x(f.buffer()), w(f.buffer());
                lines_in<P>(rows.data(), n + 5, n, have, x.data());
                for (int64_t l = 0; l < P; l++)
                    for (int64_t j = 0; j < n; j++)
                        if (x.data()[P * j + l] != (l < have ? Real(rows[size_t(l * (n + 5) + j)]) : Real(0))) copies++;
                const Real* y = f.apply(x.data(), w.data());
                double size = 0;
                std::vector<double> want(size_t(have * n));
                for (int64_t l = 0; l < have; l++)
                    for (int64_t j = 0; j < n; j++) {
                        double sum = 0;
                        for (int64_t i = 0; i < n; i++) sum += h[size_t((j - i + n) % n)] * double(rows[size_t(l * (n + 5) + i)]);
                        want[size_t(l * n + j)] = sum;
                        size = std::max(size, std::abs(sum));
                    }
                for (int64_t l = 0; l < have; l++)
                    for (int64_t j = 0; j < n; j++) worst = std::max(worst, std::abs(double(y[P * j + l]) - want[size_t(l * n + j)]) / size);
                lines_out<P>(y, n, have, back.data(), n + 5);
                for (int64_t l = 0; l < P; l++)
                    for (int64_t j = 0; j < n + 5; j++)
                        if (back[size_t(l * (n + 5) + j)] != (l < have && j < n ? float(y[P * j + l]) : -7.0f)) copies++;
            }
        }
    report(std::string("line filters, ") + name + ": largest error of the largest value", worst, most);
    report(std::string("line filters, ") + name + ": values lost on the way in or out", copies, 0);
}

static void sums() {
    std::mt19937_64 rng(6);
    std::normal_distribution<double> g;
    double worst = 0, split = 0;
    for (const int64_t rows : {1, 7, 64, 301})
        for (const int64_t count : {1, 5, 48, 1000})
            for (const int k : {1, 2, 3, 4, 5, 9, 17}) {
                const int64_t stride = count + 3;
                std::vector<float> v(size_t(rows * stride));
                for (float& x : v) x = float(g(rng));
                std::vector<std::vector<double>> w(static_cast<size_t>(k)), out(w), one(w);
                std::vector<const double*> wp, wq;
                std::vector<double*> op, oq;
                for (int s = 0; s < k; s++) {
                    for (int64_t r = 0; r < rows; r++) w[size_t(s)].push_back(g(rng));
                    out[size_t(s)].assign(size_t(count), 0.5);
                    one[size_t(s)].assign(size_t(count), 0.5);
                    wp.push_back(w[size_t(s)].data());
                    op.push_back(out[size_t(s)].data());
                }
                add_line_sums(v.data(), stride, rows, count, wp.data(), op.data(), k);
                for (int s = 0; s < k; s++) {
                    // the same sum alone, its rows in two calls
                    const int64_t r0 = rows / 3;
                    const double* a = w[size_t(s)].data();
                    double* o = one[size_t(s)].data();
                    if (r0) add_line_sums(v.data(), stride, r0, count, &a, &o, 1);
                    a += r0;
                    add_line_sums(v.data() + r0 * stride, stride, rows - r0, count, &a, &o, 1);
                    if (std::memcmp(o, op[size_t(s)], size_t(count) * 8)) split++;
                    for (int64_t t = 0; t < count; t++) {
                        long double sum = 0.5L, all = 0.5L;
                        for (int64_t r = 0; r < rows; r++) {
                            const long double p = (long double)w[size_t(s)][size_t(r)] * (long double)v[size_t(r * stride + t)];
                            sum += p, all += std::abs(p);
                        }
                        worst = std::max(worst, double(std::abs((long double)o[t] - sum) / all));
                    }
                }
                // ... and of the three components along a line
                const int64_t n = rows;
                std::vector<float> u(size_t(3 * n));
                for (float& x : u) x = float(g(rng));
                std::vector<double> d(size_t(3 * k), 0.0);
                std::vector<double*> dp;
                for (int s = 0; s < k; s++) dp.push_back(d.data() + 3 * s);
                dot_line_sums(u.data(), n, wp.data(), dp.data(), k);
                for (int s = 0; s < k; s++) {
                    double alone[3] = {};
                    const double* a = w[size_t(s)].data();
                    double* o = alone;
                    dot_line_sums(u.data(), n, &a, &o, 1);
                    if (std::memcmp(alone, dp[size_t(s)], 24)) split++;
                    for (int c = 0; c < 3; c++) {
                        long double sum = 0, all = 1e-300L;
                        for (int64_t l = 0; l < n; l++) {
                            const long double p = (long double)a[l] * (long double)u[size_t(3 * l + c)];
                            sum += p, all += std::abs(p);
                        }
                        worst = std::max(worst, double(std::abs((long double)alone[c] - sum) / all));
                    }
                }
            }
    report("line sums: largest error of the terms' sizes", worst, 1e-14);
    report("line sums: sums that depend on the others or on the calls", split, 0);
}

static void cubes() {
    using T = DerivedField::Term;
    DerivedField div, vort, one;
    div.comps = {{T{0, 0, 1}, T{1, 1, 1}, T{2, 2, 1}}};
    div.scale = {0.5};
    vort.comps = {{T{2, 1, 0.5}, T{1, 2, -0.5}}, {T{0, 2, 0.5}, T{2, 0, -0.5}}, {T{1, 0, 0.5}, T{0, 1, -0.5}}};
    vort.scale = {2, 2, 2};
    vort.value = DerivedField::Value::norm;
    one.comps = {{T{1, 2, 1}}};
    one.scale = {1};
    std::mt19937_64 rng(7);
    std::normal_distribution<double> g;
    double worst = 0, parts = 0;
    int64_t many = 0;
    for (const int64_t n : {16, 30, 33, 48}) {
        const double box = 12.5;
        std::vector<float> vel(size_t(n * n * n * 3));
        for (float& v : vel) v = float(100 * g(rng));
        std::vector<double> k;
        for (int64_t m = 0; m <= n / 2; m++) k.push_back(2 * M_PI / box * double(m));
        const auto h = kernel(n, k, true);                  // (leaves an even n's last wave number out)
        const auto deriv = [&](int a, int b, int64_t x, int64_t y, int64_t z) {
            double sum = 0;
            for (int64_t i = 0; i < n; i++) {
                const int64_t p[3] = {b == 0 ? i : x, b == 1 ? i : y, b == 2 ? i : z}, at = b == 0 ? x : b == 1 ? y : z;
                sum += h[size_t((at - i + n) % n)] * double(vel[size_t(((p[0] * n + p[1]) * n + p[2]) * 3 + a)]);
            }
            return sum;
        };
        for (const DerivedField* f : {&div, &vort, &one}) {
            std::vector<float> whole(size_t(n * n * n)), cut(whole);
            bool finite = false;
            if (!derived_cube(vel.data(), n, box, *f, int64_t(1) << 40, whole.data(), [] { return true; }, &finite) || !finite) parts++;
            // a part of the box at a time, and on one thread
            many = std::max(many, derived_cube_parts(n, *f, 1));
            const int threads = omp_get_max_threads();
            omp_set_num_threads(1);
            if (!derived_cube(vel.data(), n, box, *f, 1, cut.data(), [] { return true; })) parts++;
            omp_set_num_threads(threads);
            if (std::memcmp(whole.data(), cut.data(), whole.size() * 4)) parts++;
            double size = 0, err = 0;
            for (int64_t x = 0; x < n; x++)
                for (int64_t y = 0; y < n; y++)
                    for (int64_t z = 0; z < n; z++) {
                        double v = 0, sq = 0;
                        for (size_t c = 0; c < f->comps.size(); c++) {
                            v = 0;
                            for (const T& t : f->comps[c]) v += t.coef * deriv(t.a, t.b, x, y, z);
                            v *= f->scale[c];
                            sq += v * v;
                        }
                        if (f->value == DerivedField::Value::norm) v = std::sqrt(sq);
                        size = std::max(size, std::abs(v));
                        err = std::max(err, std::abs(double(whole[size_t((x * n + y) * n + z)]) - v));
                    }
            worst = std::max(worst, err / size);
        }
        vel[size_t(3 * n + 1)] = NAN;                       // a cell without a value: said, not computed with
        std::vector<float> out(size_t(n * n * n));
        bool finite = true;
        if (derived_cube(vel.data(), n, box, div, int64_t(1) << 40, out.data(), [] { return true; }, &finite) || finite) parts++;
        vel[size_t(3 * n + 1)] = 1;
        if (derived_cube(vel.data(), n, box, div, int64_t(1) << 40, out.data(), [] { return false; }, &finite)) parts++;
    }
    report("derived cubes: largest error of the largest value", worst, 1.5e-7);
    report("derived cubes: results that depend on the parts or threads, or wrongly told to use", parts, 0);
    report("derived cubes: tried in one part only", many > 1 ? 0 : 1, 0);
}

int main() {
    filters<float>("single", 2e-6);
    filters<double>("double", 1e-13);
    sums();
    cubes();
    return fails ? 1 : 0;
}
