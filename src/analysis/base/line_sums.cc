// See line_sums.h.
#include "line_sums.h"

#include <algorithm>
#include <cstring>

#include "batch_fft.h"
#include "line_filter.h"

namespace lamina {

namespace {
constexpr int W = BatchFftD::W;                          // doubles a register
typedef double Vec __attribute__((vector_size(W * 8)));
constexpr int kWide = 2 * W;                             // values of a panel: two registers
constexpr int64_t kRows = 32, kCount = 2048;             // a block: rows x values, as doubles in the core's own cache
#if defined(__AVX512F__) || defined(__aarch64__)
constexpr int kSums = 8;                                 // sums a pass over a panel (32 registers)
#else
constexpr int kSums = 4;
#endif

inline Vec load(const double* p) {
    Vec v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline Vec all(double x) { return x - Vec{}; }

// K sums over the panel x[r][kWide]: out[k][0 .. kWide) += w[r][k] x[r]
template <int K>
void panel_sums(const double* x, int64_t rows, const double* w, int64_t wstep, double* const* out) {
    Vec a[K], b[K];
    for (int k = 0; k < K; k++) a[k] = load(out[k]), b[k] = load(out[k] + W);
    for (int64_t r = 0; r < rows; r++, x += kWide, w += wstep) {
        const Vec p = load(x), q = load(x + W);
        for (int k = 0; k < K; k++) {
            const Vec c = all(w[k]);
            a[k] += c * p;
            b[k] += c * q;
        }
    }
    for (int k = 0; k < K; k++) std::memcpy(out[k], &a[k], sizeof(Vec)), std::memcpy(out[k] + W, &b[k], sizeof(Vec));
}
using PanelSums = void (*)(const double*, int64_t, const double*, int64_t, double* const*);
template <int... K>
PanelSums panel_of(int k, std::integer_sequence<int, K...>) {
    static constexpr PanelSums f[] = {panel_sums<K + 1>...};
    return f[k - 1];
}

// one weight's sums over the three lines x[c][n]: U registers a line, their sums added pairwise at the end
constexpr int kDeep = 4;
inline void dot3(const double* const* x, int64_t n, const double* w, double* out) {
    Vec a[3][kDeep] = {};
    const int64_t body = n - n % (kDeep * W);
    for (int64_t l = 0; l < body; l += kDeep * W)
        for (int u = 0; u < kDeep; u++) {
            const Vec c = load(w + l + u * W);
            for (int q = 0; q < 3; q++) a[q][u] += c * load(x[q] + l + u * W);
        }
    for (int q = 0; q < 3; q++) {
        const Vec s = (a[q][0] + a[q][1]) + (a[q][2] + a[q][3]);
        double sum = 0;
        for (int i = 0; i < W; i++) sum += s[i];
        for (int64_t l = body; l < n; l++) sum += x[q][l] * w[l];
        out[q] = sum;
    }
}
}  // namespace

void add_line_sums(const float* v, int64_t stride, int64_t rows, int64_t count, const double* const* w,
                   double* const* out, int sums) {
    if (sums < 1) return;
    thread_local AlignedArray<double> kept(size_t(kRows * kCount));
    double* const pack = kept.data();
    constexpr int64_t most = 64;
    double ws[kRows * most];
    for (int k0 = 0; k0 < sums; k0 += int(most)) {
        const int K = std::min(int(most), sums - k0);
        for (int64_t t0 = 0; t0 < count; t0 += kCount) {
            const int64_t m = std::min(kCount, count - t0), panels = (m + kWide - 1) / kWide;
            for (int64_t r0 = 0; r0 < rows; r0 += kRows) {
                const int64_t h = std::min(kRows, rows - r0);
                for (int64_t r = 0; r < h; r++) {           // the block in panels: panel p's rows one after another
                    const float* from = v + (r0 + r) * stride + t0;
                    const int64_t whole = m / kWide;
                    for (int64_t p = 0; p < whole; p++) {
                        double* to = pack + (p * h + r) * kWide;
                        for (int i = 0; i < kWide; i++) to[i] = double(from[p * kWide + i]);
                    }
                    if (whole < panels) {
                        double* to = pack + (whole * h + r) * kWide;
                        for (int i = 0; i < kWide; i++) to[i] = whole * kWide + i < m ? double(from[whole * kWide + i]) : 0.0;
                    }
                    for (int k = 0; k < K; k++) ws[r * K + k] = w[k0 + k][r0 + r];
                }
                for (int64_t p = 0; p < panels; p++)
                    for (int k = 0; k < K; k += kSums) {
                        const int g = std::min(kSums, K - k);
                        const PanelSums f = panel_of(g, std::make_integer_sequence<int, kSums>{});
                        double* to[kSums];
                        const bool part = (p + 1) * kWide > m;
                        double edge[kSums][kWide];
                        for (int q = 0; q < g; q++) {
                            to[q] = out[k0 + k + q] + t0 + p * kWide;
                            if (part) {
                                std::fill_n(edge[q], kWide, 0.0);
                                std::copy(to[q], out[k0 + k + q] + t0 + m, edge[q]);
                                to[q] = edge[q];
                            }
                        }
                        f(pack + p * h * kWide, h, ws + k, K, to);
                        if (part)
                            for (int q = 0; q < g; q++) std::copy_n(edge[q], m - p * kWide, out[k0 + k + q] + t0 + p * kWide);
                    }
            }
        }
    }
}

void dot_line_sums(const float* v, int64_t n, const double* const* w, double* const* out, int sums) {
    thread_local AlignedArray<double> kept;
    thread_local int64_t have = 0;
    if (have < 3 * n) kept = AlignedArray<double>(size_t(3 * n)), have = 3 * n;
    double* const x[3] = {kept.data(), kept.data() + n, kept.data() + 2 * n};
    for (int64_t l = 0; l < n; l++) x[0][l] = double(v[3 * l]), x[1][l] = double(v[3 * l + 1]), x[2][l] = double(v[3 * l + 2]);
    for (int k = 0; k < sums; k++) dot3(x, n, w[k], out[k]);
}

namespace {
#if defined(__AVX512F__) && !defined(_WIN32)   // (batch_fft.h: why not on Windows)
constexpr int kF = 16, kA = 12;                // floats a register, registers of sums
#elif defined(__AVX__) && !defined(_WIN32)
constexpr int kF = 8, kA = 8;
#else
constexpr int kF = 4, kA = 16;
#endif
typedef float VF __attribute__((vector_size(kF * sizeof(float))));
inline VF load(const float* p) {
    VF v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
// kN registers of one output row
template <int kN>
inline void gauss_block(const float* const* rows, const float* w, int R, int64_t t, float* out) {
    VF s[kN] = {};
    for (int m = R; m > 0; m--) {
        const float *a = rows[R - m] + t, *b = rows[R + m] + t;
        const VF c = VF{} + w[m];
        for (int q = 0; q < kN; q++) s[q] += c * (load(a + q * kF) + load(b + q * kF));
    }
    const float* a = rows[R] + t;
    const VF c = VF{} + w[0];
    for (int q = 0; q < kN; q++) s[q] += c * load(a + q * kF);
    std::memcpy(out, s, sizeof s);
}
template <int kN>
inline void pair_block(const float* const* lo, const float* const* hi, const float* w, int R, int64_t t, float* out) {
    VF s[kN] = {};
    for (int m = R - 1; m >= 0; m--) {
        const float *a = lo[m] + t, *b = hi[m] + t;
        const VF c = VF{} + w[m];
        for (int q = 0; q < kN; q++) s[q] += c * (load(a + q * kF) + load(b + q * kF));
    }
    std::memcpy(out, s, sizeof s);
}
}  // namespace

void gauss_rows(const float* const* rows, const float* w, int R, int64_t n, int64_t count, float* out, int64_t ostride) {
    int64_t t = 0;
    for (; t + kA * kF <= count; t += kA * kF)
        for (int64_t j = 0; j < n; j++) gauss_block<kA>(rows + j, w, R, t, out + j * ostride + t);
    for (; t + kF <= count; t += kF)
        for (int64_t j = 0; j < n; j++) gauss_block<1>(rows + j, w, R, t, out + j * ostride + t);
    for (; t < count; t++)
        for (int64_t j = 0; j < n; j++) {
            float s = 0;
            for (int m = R; m > 0; m--) s += w[m] * (rows[j + R - m][t] + rows[j + R + m][t]);
            out[j * ostride + t] = s + w[0] * rows[j + R][t];
        }
}

void pair_rows(const float* const* lo, const float* const* hi, const float* w, int R, int64_t count, float* out) {
    int64_t t = 0;
    for (; t + kA * kF <= count; t += kA * kF) pair_block<kA>(lo, hi, w, R, t, out + t);
    for (; t + kF <= count; t += kF) pair_block<1>(lo, hi, w, R, t, out + t);
    for (; t < count; t++) {
        float s = 0;
        for (int m = R - 1; m >= 0; m--) s += w[m] * (lo[m][t] + hi[m][t]);
        out[t] = s;
    }
}

}  // namespace lamina
