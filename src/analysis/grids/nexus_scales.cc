// The signatures of NEXUS+ at one smoothing scale (nexus_scales.h). Compiled with fused multiply-adds and without errno from
// square roots (Makefile), so that the loops over a batch's lanes become vector code.
#include "nexus_scales.h"
#include "../../env_knobs.h"

#include <cmath>
#include <cstdlib>
#include <numbers>
#include <stdexcept>
#include <string>

#include <omp.h>

namespace lamina {

using simd::V, simd::W;

namespace {

constexpr int kTile = 64 / W;                  // y modes taken along x together: 512 bytes of a plane
constexpr double kReach = 6.;                  // modes past k s = 6 are left out: the Gaussian is 1.5e-8 there
constexpr float kLn10 = 2.302585093f;

// sets of planes: as many as keep the three arrays of a set (3 / 1 / sets of the spectrum) near a GB (LAMINA_NEXUS_SETS: the
// tests' own number, the map is the same)
int sets_for(int64_t n) {
    if (const long sets = Env::integer("LAMINA_NEXUS_SETS", 0); sets > 0 && n % sets == 0) return sets;
    int sets = 1;
    while (n % (2 * sets) == 0 && n / (2 * sets) >= 32 && 12. * double(n) * double(n) * double(n) / sets > 1.7e9) sets *= 2;
    return sets;
}

int blocks_of(int64_t n) { return int((n / 2 + 1 + W - 1) / W); }

simd::Floats take(size_t count, bool huge) {
    simd::Floats p = simd::floats(count, huge);
    if (!p) throw std::runtime_error("not enough memory for the NEXUS+ map: " + std::to_string(count * 4 / 1000000000) + " GB at once");
    return p;
}

// the arrays each thread works in, taken before the threads start (an error for want of memory can be caught there)
struct Scratch {
    simd::Floats a, b, c, d;
    std::vector<int32_t> found_a, found_b;         // codes (32 bits wide: gcc makes its vectors as wide as the smallest type asks)
};
template <class Make>
std::vector<Scratch> for_threads(Make&& make) {
    std::vector<Scratch> all;
    for (int t = 0; t < omp_get_max_threads(); ++t) all.push_back(make());
    return all;
}

// 10^x, to 2e-7 of its value (|x| < 37); log10 2 in two parts, so that nothing is lost for large |x|
LANES_INLINE float power10(float exponent) {
    const float x = std::min(std::max(exponent, -37.6f), 37.6f);
    const int32_t whole = int32_t(x * 3.321928095f + 150.5f) - 150;     // the nearest whole number
    const float f = ((x - float(whole) * 0.301025390625f) - float(whole) * 4.60503898e-6f) * 2.302585093f;
    const float e = 1.f + f * (1.f + f * (0.5f + f * (0.1666666667f + f * (0.0416666667f + f * (0.0083333333f + f * (0.0013888889f + f * 0.0001984127f))))));
    return std::bit_cast<float>((whole + 127) << 23) * e;
}

// The eigenvalues l1 <= l2 <= l3 of the symmetric matrix (xx, yy, zz, xy, xz, yz), without branches. The angle's cosine t of
// the usual formula solves 4 t^3 - 3 t = |r|: two steps of Newton's method from a parabola.
LANES_INLINE void eigenvalues(float xx, float yy, float zz, float xy, float xz, float yz, float& l1, float& l2, float& l3) {
    const float q = (xx + yy + zz) * 0.3333333333f;
    const float a = xx - q, b = yy - q, c = zz - q;
    const float p2 = (a * a + b * b + c * c + 2.f * (xy * xy + xz * xz + yz * yz)) * 0.1666666667f + 1e-24f;   // (p2 p stays a number)
    const float p = std::sqrt(p2);
    const float det = a * (b * c - yz * yz) - xy * (xy * c - yz * xz) + xz * (xy * yz - b * xz);
    const float r = 0.5f * det / (p2 * p), u = std::min(std::fabs(r), 1.f);
    float t = 0.8660254038f + u * (0.1666666667f - 0.0326920704f * u);
    for (int k = 0; k < 2; ++k) t -= (t * (4.f * t * t - 3.f) - u) / (12.f * t * t - 3.f);
    const float s = 1.7320508076f * std::sqrt(std::max(1.f - t * t, 0.f));
    const float far = 2.f * p * t, low = -p * (t + s), high = -p * (t - s);   // for r > 0: l3, l1, l2 less the mean
    l1 = r >= 0.f ? q + low : q - far;
    l2 = r >= 0.f ? q + high : q - high;
    l3 = r >= 0.f ? q + far : q - low;
}

LANES_INLINE int32_t code_of(float s) {
    const int32_t c = (std::bit_cast<int32_t>(s) >> 13) - SignatureCode::kBase;
    return std::min(std::max(c, int32_t(0)), int32_t(SignatureCode::kCodes - 1));
}

// Two real fields' half spectra (modes 0 .. cut along z of W rows, real and imaginary parts in turn) in one complex line
LANES_INLINE void two_real(const V* a, const V* b, int cut, int n, V* x) {
    x[0] = a[0], x[1] = b[0];
    for (int k = 1; k <= cut; ++k) {
        const V ar = a[2 * k], ai = a[2 * k + 1], br = b[2 * k], bi = b[2 * k + 1];
        if (2 * k == n) {
            x[2 * k] = ar, x[2 * k + 1] = br;
            continue;
        }
        x[2 * k] = ar - bi, x[2 * k + 1] = ai + br;
        x[2 * (n - k)] = ar + bi, x[2 * (n - k) + 1] = br - ai;
    }
    for (int k = cut + 1; k < n - cut; ++k) x[2 * k] = x[2 * k + 1] = V{};
}

// The larger of each cell's code and the new one. 'found': W rows side by side, n cells along z; 'have': rows below n
void keep_larger(const int32_t* found, int n, int have, uint16_t* best) {
    for (int l = 0; l < have; ++l) {
        uint16_t* row = best + size_t(l) * n;
#pragma omp simd
        for (int z = 0; z < n; ++z) row[z] = std::max(row[z], uint16_t(found[size_t(z) * W + l]));
    }
}

}  // namespace

double NexusScales::bytes(int64_t n, int threads) {
    const double plane = 8. * W * blocks_of(n) * double(n);   // of the spectrum
    return plane * double(n) * (1. + 3. / sets_for(n)) + 7. * plane * threads;
}

NexusScales::NexusScales(int n)
    : n_(n), half_(n / 2 + 1), blocks_(blocks_of(n)), batch_(2 * size_t(W) * n), plane_(batch_ * blocks_), sets_(sets_for(n)), planes_(n / sets_),
      fft_(n), fft_set_(planes_) {}

void NexusScales::transform(const std::function<void(int64_t, float*)>& field) {
    if (!spectrum_) spectrum_ = take(plane_ * n_, true);
    const int n = n_;
    float* const all = spectrum_.get();
    const simd::Floats none = take(n, false);
    std::fill_n(none.get(), n, 0.f);
    const std::vector<Scratch> scratch = for_threads([&] {
        return Scratch{take(size_t(n) * n, true), take(batch_ * 3, false), take(batch_ * (kTile + 1), false), nullptr, {}, {}};
    });
#pragma omp parallel num_threads(int(scratch.size()))
    {
        const Scratch& mine = scratch[size_t(omp_get_thread_num())];
        float *const values = mine.a.get(), *const lines = mine.b.get(), *const tile = mine.c.get();
        V* const x = reinterpret_cast<V*>(lines);
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            field(i, values);
            float* const to = all + plane_ * i;
            for (int y = 0; y < n; y += 2 * W) {
                // 2 W rows, the first W as real parts, the others as imaginary parts
                const float* row[2 * W];
                for (int l = 0; l < 2 * W; ++l) row[l] = y + l < n ? values + size_t(n) * (y + l) : none.get();
                simd::rows_to_lanes(row, n, x, 2);
                simd::rows_to_lanes(row + W, n, x + 1, 2);
                const V* z = reinterpret_cast<const V*>(fft_.forward(lines, lines + batch_));
                for (int b = 0; b < blocks_; ++b) {
                    V part[4][W];
                    for (int c = 0; c < W; ++c) {
                        const int k = b * W + c;
                        if (k >= half_) {
                            for (auto& e : part) e[c] = V{};
                            continue;
                        }
                        const int m = k == 0 ? 0 : n - k;
                        part[0][c] = 0.5f * (z[2 * k] + z[2 * m]), part[1][c] = 0.5f * (z[2 * k + 1] - z[2 * m + 1]);
                        part[2][c] = 0.5f * (z[2 * k + 1] + z[2 * m + 1]), part[3][c] = 0.5f * (z[2 * m] - z[2 * k]);
                    }
                    for (auto& e : part) simd::transpose(e);
                    for (int l = 0; l < 2 * W && y + l < n; ++l) {
                        V* const out = reinterpret_cast<V*>(to + batch_ * b) + 2 * (y + l);
                        out[0] = part[l < W ? 0 : 2][l % W], out[1] = part[l < W ? 1 : 3][l % W];
                    }
                }
            }
            for (int b = 0; b < blocks_; ++b) {
                float* const at = to + batch_ * b;
                const float* const done = fft_.forward(at, lines);
                if (done != at) std::copy_n(done, batch_, at);
            }
        }
        // along x
        const float unit = float(1. / (double(n) * n * n));
#pragma omp for collapse(2) schedule(static)
        for (int b = 0; b < blocks_; ++b)
            for (int y0 = 0; y0 < n; y0 += kTile) {
                const int m = std::min(kTile, n - y0);
                const size_t at = batch_ * b + 2 * size_t(W) * y0;
                for (int i = 0; i < n; ++i) {
                    const V* from = reinterpret_cast<const V*>(all + plane_ * i + at);
                    for (int j = 0; j < m; ++j) {
                        V* const line = reinterpret_cast<V*>(tile + batch_ * j) + 2 * i;
                        line[0] = from[2 * j] * unit, line[1] = from[2 * j + 1] * unit;
                    }
                }
                const V* done[kTile];
                float* spare = tile + batch_ * m;
                for (int j = 0; j < m; ++j) {
                    float* const line = tile + batch_ * j;
                    float* const r = fft_.forward(line, spare);
                    if (r == spare) spare = line;
                    done[j] = reinterpret_cast<const V*>(r);
                }
                for (int i = 0; i < n; ++i) {
                    V* to = reinterpret_cast<V*>(all + plane_ * i + at);
                    for (int j = 0; j < m; ++j) to[2 * j] = done[j][2 * i], to[2 * j + 1] = done[j][2 * i + 1];
                }
            }
    }
}

// One scale: along x the smoothed field and its first and second x derivatives, for a set of planes; in each plane along y
// what the second derivatives need of the three; along z two fields a transform, and at each cell the signatures.
template <NexusScales::Pass P>
double NexusScales::pass(double s, double c, uint16_t* best_a, uint16_t* best_b) const {
    if (!spectrum_) throw std::logic_error("NexusScales: no field was transformed");
    constexpr int kAlongX = P == Pass::Mean ? 1 : 3, kAlongY = P == Pass::Mean ? 1 : 6;
    constexpr int kFields = P == Pass::Mean ? 1 : P == Pass::Log ? 10 : 6;
    const int n = n_, m = planes_;
    const int cut = std::min<int64_t>(n / 2, int64_t(std::ceil(kReach * n / (2. * std::numbers::pi * s))));
    const int nb = cut / W + 1;                                            // batches of z modes in use
    auto kept = [&](int i) { return i <= cut || n - i <= cut; };
    // the wave number of index i times s, 0 at the Nyquist mode (gradients), its square, and the Gaussian
    std::vector<float> wave(n), wave2(n), gauss(n);
    for (int i = 0; i < n; ++i) {
        const double k = 2. * std::numbers::pi * s / n * (2 * i <= n ? i : i - n);
        wave[i] = 2 * i == n ? 0.f : float(k), wave2[i] = float(k * k), gauss[i] = float(std::exp(-0.5 * k * k));
    }
    std::vector<V> gauss_z(nb);
    for (int k = 0; k < nb * W; ++k) gauss_z[k / W][k % W] = k <= cut ? gauss[k] : 0.f;

    const size_t set_plane = batch_ * nb;
    const simd::Floats made = take(set_plane * m * kAlongX, true);
    std::vector<double> sum(n, 0.);
    const float scale = float(c * double(kLn10));
    const size_t set_line = 2 * size_t(W) * m, half_row = 2 * size_t(W) * (cut + 1);
    std::vector<Scratch> scratch = for_threads([&] {
        return Scratch{take(set_line * (kAlongX * kTile + 1), false), take(set_plane * kAlongY, true), take(half_row * std::max(kFields, 2), false),
                       take(batch_ * 6, false), std::vector<int32_t>(size_t(n) * W), std::vector<int32_t>(size_t(n) * W)};
    });
#pragma omp parallel num_threads(int(scratch.size()))
    {
        Scratch& mine = scratch[size_t(omp_get_thread_num())];
        float *const folded = mine.a.get(), *const turned_y = mine.b.get(), *const rows = mine.c.get(), *const lines = mine.d.get();
        int32_t *const found_a = mine.found_a.data(), *const found_b = mine.found_b.data();
        std::vector<float> cos_x(n), sin_x(n);
        for (int set = 0; set < sets_; ++set) {
            for (int i = 0; i < n; ++i) {
                const double at = 2. * std::numbers::pi * double(int64_t(i) * set % n) / n;
                cos_x[i] = float(std::cos(at) * gauss[i]), sin_x[i] = float(std::sin(at) * gauss[i]);
            }
            // ---- along x: the planes set, set + sets_, ... need the modes of index i modulo m only, added up
#pragma omp for collapse(2) schedule(static)
            for (int b = 0; b < nb; ++b)
                for (int y0 = 0; y0 < n; y0 += kTile) {
                    const int have = std::min(kTile, n - y0);
                    bool any = false;
                    for (int j = 0; j < have; ++j) any = any || kept(y0 + j);
                    if (!any) continue;
                    std::fill_n(folded, set_line * kAlongX * have, 0.f);
                    const size_t at = batch_ * b + 2 * size_t(W) * y0;
                    for (int i = 0; i < n; ++i) {
                        if (!kept(i)) continue;
                        const V* from = reinterpret_cast<const V*>(spectrum_.get() + plane_ * i + at);
                        const float cr = cos_x[i], ci = sin_x[i], k1 = wave[i], k2 = wave2[i];
                        for (int j = 0; j < have; ++j) {
                            const V re = from[2 * j] * cr - from[2 * j + 1] * ci, im = from[2 * j] * ci + from[2 * j + 1] * cr;
                            V* to = reinterpret_cast<V*>(folded + set_line * (kAlongX * j)) + 2 * (i % m);
                            to[0] += re, to[1] += im;
                            if constexpr (kAlongX == 3) {
                                V *to1 = to + 2 * m, *to2 = to1 + 2 * m;
                                to1[0] -= k1 * im, to1[1] += k1 * re;
                                to2[0] -= k2 * re, to2[1] -= k2 * im;
                            }
                        }
                    }
                    const V* done[kTile * kAlongX];
                    float* spare = folded + set_line * (kAlongX * have);
                    for (int j = 0; j < have * kAlongX; ++j) {
                        float* const line = folded + set_line * j;
                        float* const r = fft_set_.backward(line, spare);
                        if (r == spare) spare = line;
                        done[j] = reinterpret_cast<const V*>(r);
                    }
                    for (int d = 0; d < kAlongX; ++d)
                        for (int q = 0; q < m; ++q) {
                            V* to = reinterpret_cast<V*>(made.get() + set_plane * (size_t(d) * m + q) + at);
                            for (int j = 0; j < have; ++j) {
                                const V w = gauss_z[b] * gauss[y0 + j];
                                const V* r = done[j * kAlongX + d] + 2 * q;
                                to[2 * j] = r[0] * w, to[2 * j + 1] = r[1] * w;
                            }
                        }
                }
            // ---- the planes
#pragma omp for schedule(dynamic, 1)
            for (int q = 0; q < m; ++q) {
                const int i = q * sets_ + set;
                // along y: f, i ky f, -ky^2 f, fx, i ky fx, fxx
                for (int b = 0; b < nb; ++b)
                    for (int e = 0; e < kAlongY; ++e) {
                        const int d = e < 3 ? 0 : e < 5 ? 1 : 2, power = e < 3 ? e : e == 4 ? 1 : 0;
                        const V* from = reinterpret_cast<const V*>(made.get() + set_plane * (size_t(d) * m + q) + batch_ * b);
                        V* x = reinterpret_cast<V*>(lines);
                        for (int y = 0; y < n; ++y) {
                            if (!kept(y)) x[2 * y] = x[2 * y + 1] = V{};
                            else if (power == 0) x[2 * y] = from[2 * y], x[2 * y + 1] = from[2 * y + 1];
                            else if (power == 1) x[2 * y] = -wave[y] * from[2 * y + 1], x[2 * y + 1] = wave[y] * from[2 * y];
                            else x[2 * y] = -wave2[y] * from[2 * y], x[2 * y + 1] = -wave2[y] * from[2 * y + 1];
                        }
                        const float* done = fft_.backward(lines, lines + batch_);
                        std::copy_n(done, batch_, turned_y + set_plane * e + batch_ * b);
                    }
                // rows y .. y + W - 1 of transform e, as modes along z with a row a lane
                auto take_rows = [&](int e, int y, V* out) {
                    for (int b = 0; b < nb; ++b) {
                        const V* from = reinterpret_cast<const V*>(turned_y + set_plane * e + batch_ * b) + 2 * y;
                        V re[W], im[W];
                        for (int l = 0; l < W; ++l) {
                            re[l] = y + l < n ? from[2 * l] : V{};
                            im[l] = y + l < n ? from[2 * l + 1] : V{};
                        }
                        simd::transpose(re);
                        simd::transpose(im);
                        for (int l = 0; l < W && b * W + l <= cut; ++l) out[2 * (b * W + l)] = re[l], out[2 * (b * W + l) + 1] = im[l];
                    }
                };
                auto field = [&](int f) { return reinterpret_cast<V*>(rows + half_row * f); };
                float* const work = lines + batch_ * 5;
                auto transform_pair = [&](int a, int b, int slot) {
                    float* const x = lines + batch_ * slot;
                    two_real(field(a), field(b), cut, n, reinterpret_cast<V*>(x));
                    float* const r = fft_.backward(x, work);
                    if (r != x) std::copy_n(r, batch_, x);
                    return static_cast<const float*>(x);
                };
                if constexpr (P == Pass::Mean) {
                    double total = 0.;
                    for (int y = 0; y < n; y += 2 * W) {
                        take_rows(0, y, field(0));
                        if (y + W < n) take_rows(0, y + W, field(1));
                        else std::fill_n(rows + half_row, half_row, 0.f);
                        const float* v = transform_pair(0, 1, 0);
                        const int have = std::min(2 * W, n - y);
                        float add[2 * W] = {};
                        for (int z = 0; z < n; ++z, v += 2 * W) {
#pragma omp simd
                            for (int l = 0; l < 2 * W; ++l) add[l] += power10(v[l]);
                            if (z % 64 == 63 || z == n - 1)
                                for (int l = 0; l < 2 * W; ++l) total += l < have ? double(add[l]) : 0., add[l] = 0.f;
                        }
                    }
                    sum[i] = total;
                } else {
                    for (int y = 0; y < n; y += W) {
                        // 0 .. 5: xx yy zz xy xz yz; 6 .. 9: f, x, y, z
                        const V *f0, *fy, *fx;
                        V *zz = field(2), *xz = field(4), *yz = field(5);
                        take_rows(5, y, field(0));
                        take_rows(2, y, field(1));
                        take_rows(4, y, field(3));
                        if constexpr (P == Pass::Log) {
                            take_rows(0, y, field(6)), take_rows(3, y, field(7)), take_rows(1, y, field(8));
                            f0 = field(6), fx = field(7), fy = field(8);
                        } else {
                            take_rows(0, y, zz), take_rows(3, y, xz), take_rows(1, y, yz);
                            f0 = zz, fx = xz, fy = yz;
                        }
                        V* const gz = P == Pass::Log ? field(9) : nullptr;
                        for (int k = 0; k <= cut; ++k) {
                            const float k1 = wave[k], k2 = wave2[k];
                            const V ar = f0[2 * k], ai = f0[2 * k + 1], br = fx[2 * k], bi = fx[2 * k + 1], cr = fy[2 * k], ci = fy[2 * k + 1];
                            zz[2 * k] = -k2 * ar, zz[2 * k + 1] = -k2 * ai;
                            xz[2 * k] = -k1 * bi, xz[2 * k + 1] = k1 * br;
                            yz[2 * k] = -k1 * ci, yz[2 * k + 1] = k1 * cr;
                            if constexpr (P == Pass::Log) gz[2 * k] = -k1 * ai, gz[2 * k + 1] = k1 * ar;
                        }
                        const float *h01 = transform_pair(0, 1, 0), *h23 = transform_pair(2, 3, 1), *h45 = transform_pair(4, 5, 2);
                        const float *g01 = nullptr, *g23 = nullptr;
                        if constexpr (P == Pass::Log) g01 = transform_pair(6, 7, 3), g23 = transform_pair(8, 9, 4);
                        const int have = std::min(W, n - y);
                        int32_t *fa = found_a, *fb = found_b;
                        for (int z = 0; z < n; ++z) {
                            const size_t o = 2 * size_t(W) * z;
#pragma omp simd
                            for (int l = 0; l < W; ++l) {
                                float xx = h01[o + l], yy = h01[o + W + l], hzz = h23[o + l], xy = h23[o + W + l], hxz = h45[o + l], hyz = h45[o + W + l];
                                float size = 1.f;
                                if constexpr (P == Pass::Log) {
                                    // the second derivatives of 10^g over ln 10 10^g
                                    const float dx = g01[o + W + l], dy = g23[o + l], dz = g23[o + W + l];
                                    size = scale * power10(g01[o + l]);
                                    xx += kLn10 * dx * dx, yy += kLn10 * dy * dy, hzz += kLn10 * dz * dz;
                                    xy += kLn10 * dx * dy, hxz += kLn10 * dx * dz, hyz += kLn10 * dy * dz;
                                }
                                float l1, l2, l3;
                                eigenvalues(xx, yy, hzz, xy, hxz, hyz, l1, l2, l3);
                                const float over = 1.f / std::min(l1, -1e-37f);   // 1 / l1, l1 the most negative
                                if constexpr (P == Pass::Log) {
                                    const float r2 = std::fabs(l2 * over), r3 = std::max(1.f - std::fabs(l3 * over), 0.f);
                                    const float filament = l2 < 0.f ? size * r2 * r3 * -l2 : 0.f;
                                    const float wall = l1 < 0.f ? size * std::max(1.f - r2, 0.f) * r3 * -l1 : 0.f;
                                    fa[l] = code_of(filament), fb[l] = code_of(wall);
                                } else {
                                    fa[l] = code_of(l3 < 0.f ? l3 * over * -l3 : 0.f);
                                }
                            }
                            fa += W, fb += W;
                        }
                        const size_t cell = (size_t(i) * n + y) * n;
                        keep_larger(found_a, n, have, best_a + cell);
                        if constexpr (P == Pass::Log) keep_larger(found_b, n, have, best_b + cell);
                    }
                }
            }
        }
    }
    double all = 0.;
    for (const double v : sum) all += v;
    return all / (double(n) * n * n);
}

void NexusScales::nodes(double s, uint16_t* node) const { pass<Pass::Linear>(s, 1., node, nullptr); }
double NexusScales::mean_power(double s) const { return pass<Pass::Mean>(s, 1., nullptr, nullptr); }
void NexusScales::filaments_walls(double s, double c, uint16_t* filament, uint16_t* wall) const { pass<Pass::Log>(s, c, filament, wall); }

}  // namespace lamina
