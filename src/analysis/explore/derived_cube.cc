// See derived_cube.h.
#include "derived_cube.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>

#include <omp.h>

#include "explore_data.h"
#include "../base/line_filter.h"

namespace lamina {

namespace {
using Filter = LineFilter<double>;
constexpr int64_t P = Filter::P;

// which derivatives a field needs: used[a][b]
struct Used {
    bool ab[3][3] = {};
    std::vector<int> along[3];         // the velocity components derived along each axis
    explicit Used(const DerivedField& f) {
        for (const auto& c : f.comps)
            for (const auto& t : c) ab[t.a][t.b] = true;
        for (int b = 0; b < 3; b++)
            for (int a = 0; a < 3; a++)
                if (ab[a][b]) along[b].push_back(a);
    }
};

// (0 for finite values, else NaN: a sum the compiler can keep in vector registers)
inline float not_finite(const float* v, int64_t count) {
    float bad = 0;
#pragma omp simd reduction(+ : bad)
    for (int64_t i = 0; i < count; i++) bad += v[i] * 0.0f;
    return bad;
}
}  // namespace

int DerivedField::x_terms() const { return int(Used(*this).along[0].size()); }

int64_t derived_cube_parts(int64_t n, const DerivedField& field, int64_t most) {
    const double all = double(field.x_terms()) * double(n) * double(n) * double(n) * 8.0;
    return std::clamp<int64_t>(int64_t(std::ceil(all / std::max(1.0, double(most)))), 1, std::max<int64_t>(1, n / 16));
}

bool derived_cube(const float* vel, int64_t n, double box, const DerivedField& field, int64_t most, float* out,
                  const std::function<bool()>& asked, bool* finite, const std::atomic<bool>* flag) {
    if (finite) *finite = true;
    auto halted = [flag] { return flag && flag->load(std::memory_order_relaxed); };
    auto go_on = [&] { return !halted() && asked(); };
    // the wave numbers, the Nyquist one left out (as half_wavenumbers of derivative_planes.cc)
    std::vector<double> k(static_cast<size_t>(n / 2 + 1));
    for (int64_t m = 0; m <= n / 2; m++) k[size_t(m)] = (2.0 * M_PI / box) * double(m);
    if (n % 2 == 0) k[size_t(n / 2)] = 0.0;
    const Filter d(n, k, true);
    const Used used(field);
    const int nx = int(used.along[0].size());
    const int64_t parts = derived_cube_parts(n, field, most), layer = n * n * 3;
    std::atomic<bool> bad{false};
    // the derivatives along x of a part's cells: [component][i][j][z of the part]
    const int64_t nk_most = (n + parts - 1) / parts;
    std::vector<AlignedArray<double>> dx;
    for (int q = 0; q < nx; q++) dx.emplace_back(size_t(n * n * nk_most));
    const int threads = std::max(1, omp_get_max_threads());
    constexpr int64_t kBlock = 256, kPad = 16;
    bool stop = false;                          // (a stop is final: 'go_on' may say yes again when asked later)
    for (int64_t part = 0; part < parts; part++) {
        const int64_t k0 = n * part / parts, k1 = n * (part + 1) / parts, nk = k1 - k0;
        if (nx > 0) {
            // lines along x: a block of z of one y at a time, copied together (a pass over the grid in long rows)
            const int64_t blocks = (nk + kBlock - 1) / kBlock, group = std::max<int64_t>(4 * threads, 16);
            for (int64_t j0 = 0; j0 < n; j0 += group) {
                if (bad.load() || !go_on()) {
                    stop = true;
                    break;
                }
                const int64_t j1 = std::min(n, j0 + group);
#pragma omp parallel
                {
                    AlignedArray<double> x(d.buffer()), work(d.buffer());
                    const int64_t s = kBlock + kPad;
                    std::vector<float> in(static_cast<size_t>(nx * n * s));
                    std::vector<double> res(static_cast<size_t>(n * s));
#pragma omp for collapse(2) schedule(dynamic, 1)
                    for (int64_t j = j0; j < j1; j++)
                        for (int64_t b = 0; b < blocks; b++) {
                            if (halted()) continue;
                            const int64_t kb = k0 + b * kBlock, w = std::min(kBlock, k1 - kb);
                            float nan = 0;
                            for (int64_t i = 0; i < n; i++) {
                                const float* row = vel + i * layer + (j * n + kb) * 3;
                                for (int q = 0; q < nx; q++) {
                                    float* to = in.data() + (q * n + i) * s;
                                    const int a = used.along[0][size_t(q)];
                                    for (int64_t t = 0; t < w; t++) to[t] = row[3 * t + a];
                                    nan += not_finite(to, w);
                                }
                            }
                            if (std::isnan(nan)) bad.store(true);
                            for (int q = 0; q < nx; q++) {
                                for (int64_t t0 = 0; t0 < w; t0 += P) {
                                    const int64_t m = std::min(P, w - t0);
                                    for (int64_t i = 0; i < n; i++) {
                                        const float* from = in.data() + (q * n + i) * s + t0;
                                        double* to = x.data() + P * i;
                                        for (int64_t l = 0; l < m; l++) to[l] = double(from[l]);
                                        for (int64_t l = m; l < P; l++) to[l] = 0.0;
                                    }
                                    const double* r = d.apply(x.data(), work.data());
                                    for (int64_t i = 0; i < n; i++) {
                                        const double* from = r + P * i;
                                        double* to = res.data() + i * s + t0;
                                        for (int64_t l = 0; l < m; l++) to[l] = from[l];
                                    }
                                }
                                double* to = dx[size_t(q)].data() + (j * nk + (kb - k0));
                                for (int64_t i = 0; i < n; i++)
                                    std::copy_n(res.data() + i * s, w, to + i * n * nk);
                            }
                        }
                }
            }
        }
        if (stop || bad.load() || !go_on()) break;
        // an x-layer at a time: the derivatives along y and z, and the field's values
        const auto& ya = used.along[1];
        const auto& za = used.along[2];
        const int64_t group = 2 * threads, sy = nk + kPad, sv = n + kPad;
        bool stopped = false;
        for (int64_t i0 = 0; i0 < n && !stopped; i0 += group) {
#pragma omp parallel
            {
                AlignedArray<double> x(d.buffer()), work(d.buffer());
                std::vector<double> dy(ya.size() * size_t(n * sy)), dz(za.size() * size_t(P * n));
                std::vector<float> layer_of(static_cast<size_t>(3 * n * sv));   // the layer, a component after another
                std::vector<double> sum(static_cast<size_t>(nk)), acc(static_cast<size_t>(nk)), trace(static_cast<size_t>(nk));
#pragma omp for schedule(dynamic, 1)
                for (int64_t i = i0; i < std::min(n, i0 + group); i++) {
                    if (halted()) continue;
                    const float* v = vel + i * layer;
                    float nan = 0;
                    float* const c0 = layer_of.data();
                    float* const c1 = c0 + n * sv;
                    float* const c2 = c1 + n * sv;
                    for (int64_t j = 0; j < n; j++) {
                        const float* from = v + j * n * 3;
                        float *t0 = c0 + j * sv, *t1 = c1 + j * sv, *t2 = c2 + j * sv;
                        for (int64_t t = 0; t < n; t++) t0[t] = from[3 * t], t1[t] = from[3 * t + 1], t2[t] = from[3 * t + 2];
                    }
                    for (const auto* along : {&ya, &za})
                        for (int a : *along)
                            for (int64_t j = 0; j < n; j++) nan += not_finite(c0 + (a * n + j) * sv, n);
                    for (size_t q = 0; q < ya.size(); q++) {
                        double* res = dy.data() + q * size_t(n * sy);
                        const float* from0 = c0 + ya[q] * n * sv + k0;
                        for (int64_t t0 = 0; t0 < nk; t0 += P) {
                            const int64_t m = std::min(P, nk - t0);
                            for (int64_t j = 0; j < n; j++) {
                                const float* from = from0 + j * sv + t0;
                                double* to = x.data() + P * j;
                                for (int64_t l = 0; l < m; l++) to[l] = double(from[l]);
                                for (int64_t l = m; l < P; l++) to[l] = 0.0;
                            }
                            const double* r = d.apply(x.data(), work.data());
                            for (int64_t j = 0; j < n; j++) {
                                const double* from = r + P * j;
                                double* to = res + j * sy + t0;
                                for (int64_t l = 0; l < m; l++) to[l] = from[l];
                            }
                        }
                    }
                    for (int64_t j0 = 0; j0 < n; j0 += P) {
                        const int64_t m = std::min(P, n - j0);
                        for (size_t q = 0; q < za.size(); q++) {
                            lines_in<P>(c0 + (za[q] * n + j0) * sv, sv, n, m, x.data());
                            const double* r = d.apply(x.data(), work.data()) + P * k0;
                            lines_out<P>(r, nk, m, dz.data() + q * size_t(P * n), nk);
                        }
                        for (int64_t l = 0; l < m; l++) {
                            const int64_t j = j0 + l;
                            const double* g[3][3] = {};
                            for (int q = 0; q < nx; q++)
                                g[used.along[0][size_t(q)]][0] = dx[size_t(q)].data() + (i * n + j) * nk;
                            for (size_t q = 0; q < ya.size(); q++) g[ya[q]][1] = dy.data() + q * size_t(n * sy) + j * sy;
                            for (size_t q = 0; q < za.size(); q++) g[za[q]][2] = dz.data() + q * size_t(P * n) + l * nk;
                            float* to = out + (i * n + j) * n + k0;
                            const bool one = field.value == DerivedField::Value::single;
                            std::fill(acc.begin(), acc.end(), 0.0), std::fill(trace.begin(), trace.end(), 0.0);
                            for (size_t c = 0; c < field.comps.size(); c++) {
                                std::fill(sum.begin(), sum.end(), 0.0);
                                for (const auto& t : field.comps[c]) {
                                    const double* from = g[t.a][t.b];
                                    const double coef = t.coef;
                                    double* s = sum.data();
                                    for (int64_t z = 0; z < nk; z++) s[z] = s[z] + coef * from[z];
                                }
                                const double f = field.scale[c];
                                const double* s = sum.data();
                                double* ac = acc.data();
                                if (one) {
                                    for (int64_t z = 0; z < nk; z++) to[z] = float(double(float(s[z])) * f);
                                } else if (field.value == DerivedField::Value::norm) {
                                    for (int64_t z = 0; z < nk; z++) {
                                        const double y = double(float(s[z])) * f;
                                        ac[z] += y * y;
                                    }
                                } else if (field.value == DerivedField::Value::magnitude) {
                                    const bool diagonal = explore::shear_diagonal(int(c));
                                    double* tr = trace.data();
                                    for (int64_t z = 0; z < nk; z++) {
                                        const double y = double(float(s[z])) * f;
                                        if (diagonal) ac[z] += y * y, tr[z] += y;
                                        else ac[z] += 2.0 * (y * y);
                                    }
                                } else {
                                    for (int64_t z = 0; z < nk; z++) ac[z] += double(float(s[z])) * f;
                                }
                            }
                            if (field.value == DerivedField::Value::magnitude)
                                for (int64_t z = 0; z < nk; z++)
                                    to[z] = float(std::sqrt(acc[size_t(z)] + trace[size_t(z)] * trace[size_t(z)]));
                            else if (field.value == DerivedField::Value::norm)
                                for (int64_t z = 0; z < nk; z++) to[z] = float(std::sqrt(acc[size_t(z)]));
                            else if (!one)
                                for (int64_t z = 0; z < nk; z++) to[z] = float(acc[size_t(z)]);
                        }
                    }
                    if (std::isnan(nan)) bad.store(true);
                }
            }
            stopped = bad.load() || !go_on();
        }
        if (stopped) {
            if (finite) *finite = !bad.load();
            return false;
        }
        if (part + 1 == parts) return true;
    }
    if (finite) *finite = !bad.load();
    return false;
}

}  // namespace lamina
