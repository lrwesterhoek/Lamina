// The particle-mesh force on one mesh (pm_force.h). Compiled with fused multiply-adds (-ffp-contract=fast, Makefile).
#include "pm_force.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

#include <omp.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace lamina {

namespace {

constexpr int W = BatchFft::W;
constexpr int kRun = 32;                         // particles a run: neighbours along the lattice's last axis
constexpr int kTile = W >= 16 ? 64 : 32;         // columns of a plane taken along x or y at a time
constexpr int kBatches = kTile / W;
constexpr int kGroup = W == 4 ? 4 : 1;           // batches of phi read together for F_y + i F_z (faster with narrow vectors, slower with AVX-512's)
static_assert(2 * kGroup + 1 <= kBatches + 3);
typedef float V __attribute__((vector_size(4 * W)));
typedef float Vu __attribute__((vector_size(4 * W), aligned(4)));   // (anywhere in a row)
typedef float V4 __attribute__((vector_size(16)));
typedef float V4u __attribute__((vector_size(16), aligned(4)));
#define PM_INLINE inline __attribute__((always_inline))

// ---- shuffles: a's and b's elements in turn (low, high halves), and back; an axis turned round
#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define PM_SHUFFLE 1
#endif
#endif
template <int... I>
PM_INLINE void zip(const V& a, const V& b, V& lo, V& hi, std::integer_sequence<int, I...>) {
#ifdef PM_SHUFFLE
    const V l = __builtin_shufflevector(a, b, (I / 2 + (I % 2) * W)...);
    const V h = __builtin_shufflevector(a, b, (W / 2 + I / 2 + (I % 2) * W)...);
#else
    const V l = {(I % 2 ? b[I / 2] : a[I / 2])...}, h = {(I % 2 ? b[W / 2 + I / 2] : a[W / 2 + I / 2])...};
#endif
    lo = l, hi = h;
}
template <int... I>
PM_INLINE void unzip(const V& a, const V& b, V& even, V& odd, std::integer_sequence<int, I...>) {
#ifdef PM_SHUFFLE
    const V e = __builtin_shufflevector(a, b, (2 * I)...), o = __builtin_shufflevector(a, b, (2 * I + 1)...);
#else
    const V e = {(I < W / 2 ? a[(2 * I) % W] : b[(2 * I) % W])...}, o = {(I < W / 2 ? a[(2 * I) % W + 1] : b[(2 * I) % W + 1])...};
#endif
    even = e, odd = o;
}
template <int... I>
PM_INLINE V turned(const V& a, std::integer_sequence<int, I...>) {
#ifdef PM_SHUFFLE
    return __builtin_shufflevector(a, a, (W - 1 - I)...);
#else
    return V{a[W - 1 - I]...};
#endif
}
using Lanes = std::make_integer_sequence<int, W>;

PM_INLINE V load(const float* p) { return *reinterpret_cast<const Vu*>(p); }
PM_INLINE void store(float* p, const V& v) { *reinterpret_cast<Vu*>(p) = v; }

// W rows of W floats: rows and columns trade places
PM_INLINE void transpose(V* r) {
    V t[W];
    for (int half = 1; half < W; half *= 2) {
        for (int i = 0; i < W / 2; ++i) zip(r[i], r[i + W / 2], t[2 * i], t[2 * i + 1], Lanes());
        for (int i = 0; i < W; ++i) r[i] = t[i];
    }
}
// out[step c] = element c of each of the W rows, c < count; and back
PM_INLINE void rows_to_lanes(const float* const* row, int count, V* out, int step) {
    V t[W];
    for (int c = 0; c < count; c += W) {
        const int m = std::min(W, count - c);
        if (m == W)
            for (int l = 0; l < W; ++l) t[l] = load(row[l] + c);
        else
            for (int l = 0; l < W; ++l) {
                t[l] = V{};
                std::copy(row[l] + c, row[l] + c + m, reinterpret_cast<float*>(t + l));
            }
        transpose(t);
        for (int i = 0; i < m; ++i) out[step * (c + i)] = t[i];
    }
}
PM_INLINE void lanes_to_rows(const V* in, int step, int count, float* const* row) {
    V t[W];
    for (int c = 0; c < count; c += W) {
        const int m = std::min(W, count - c);
        for (int i = 0; i < W; ++i) t[i] = i < m ? in[step * (c + i)] : V{};
        transpose(t);
        if (m == W)
            for (int l = 0; l < W; ++l) store(row[l] + c, t[l]);
        else
            for (int l = 0; l < W; ++l) std::copy(reinterpret_cast<float*>(t + l), reinterpret_cast<float*>(t + l) + m, row[l] + c);
    }
}
// m <= W complex numbers side by side: their real and imaginary parts (0 beyond them); and back
PM_INLINE void load_complex(const float* p, int m, V& re, V& im) {
    if (m >= W) {
        unzip(load(p), load(p + W), re, im, Lanes());
        return;
    }
    re = im = V{};
    for (int l = 0; l < m; ++l) re[l] = p[2 * l], im[l] = p[2 * l + 1];
}
PM_INLINE void store_complex(float* p, int m, const V& re, const V& im) {
    if (m >= W) {
        V lo, hi;
        zip(re, im, lo, hi, Lanes());
        store(p, lo);
        store(p + W, hi);
        return;
    }
    for (int l = 0; l < m; ++l) p[2 * l] = re[l], p[2 * l + 1] = im[l];
}

struct FreeFloats {
    void operator()(float* p) const { std::free(p); }
};
using Floats = std::unique_ptr<float[], FreeFloats>;
Floats floats(size_t count, bool huge = false) {
    const size_t align = huge ? size_t(1) << 21 : 64, bytes = (count * 4 + align - 1) / align * align;
    void* p = nullptr;
#if defined(_WIN32)
    p = std::malloc(bytes);
#else
    if (posix_memalign(&p, align, bytes)) p = nullptr;
#endif
    if (!p) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (huge) madvise(p, bytes, MADV_HUGEPAGE);   // (2 MB pages: the passes along x step over a whole plane at a time)
#endif
    return Floats(static_cast<float*>(p));
}

// planes a thread deposits on at a time, and planes of F_y and F_z made at a time (more of them for many threads)
int deposit_planes(int mesh, int threads) { return std::min(mesh, std::clamp(mesh / (8 * threads), 4, 64)); }
int held_planes(int mesh, int threads) { return std::min(mesh, std::max(8, threads / 2)); }

}  // namespace

struct PmForce::Impl {
    int n, nm, nz, factor, threads;
    int block, held;              // planes of the mesh: a block of the deposit, F_y + i F_z at a time
    double inv_h;
    size_t row, plane;            // floats a row (2 nz) and a plane of the mesh
    size_t frow;                  // floats a row of the planes of F_y + i F_z (one column more than the mesh: z's wrap)
    BatchFft fft;
    Floats g, buf;                // the mesh; held + 1 planes of F_y + i F_z
    std::vector<Floats> scratch;  // a thread's: kBatches + 3 batches of lines (2 kGroup + 1 fit), and a row for the lanes past the last row
    // The lower nodes along x of the particles of a run, a lattice row and a lattice plane: the least and the greatest, from
    // their site's plane. A run is kRun neighbours along z, a row's last one shorter.
    struct Span {
        int16_t lo, hi;
    };
    int runs_a_row;
    std::vector<Span> of_run, of_row, of_plane;
    std::vector<float> wave;      // the wave number of index i (whole numbers), 0 at the Nyquist plane: for gradients
    std::vector<float> wave2;     // its square (with the Nyquist plane's)

    Impl(int n_, int mesh, double box)
        : n(n_), nm(mesh), nz(mesh / 2 + 1), factor(mesh / n_), threads(omp_get_max_threads()), inv_h(mesh / box),
          row(2 * size_t(nz)), plane(row * mesh), frow(2 * (size_t(mesh) + 1)), fft(mesh) {
        if (mesh % n) throw std::runtime_error("the mesh is not a whole number of cells a particle spacing");
        block = deposit_planes(nm, threads);
        held = held_planes(nm, threads);
        runs_a_row = (n + kRun - 1) / kRun;
        of_run.resize(size_t(n) * n * runs_a_row);
        of_row.resize(size_t(n) * n);
        of_plane.resize(n);
        g = floats(plane * nm, true);
        buf = floats(size_t(held + 1) * frow * nm, true);
        for (int t = 0; t < threads; ++t) scratch.push_back(floats(size_t(kBatches + 3) * batch() + frow));
        if (!g || !buf || !scratch.back()) throw std::runtime_error("not enough memory for the " + std::to_string(nm) + "^3 mesh");
        for (int i = 0; i < nm; ++i) {
            const int k = 2 * i <= nm ? i : i - nm;
            wave.push_back(2 * i == nm ? 0.f : float(k));
            wave2.push_back(float(double(k) * k));
        }
    }
    size_t batch() const { return 2 * size_t(W) * nm; }   // floats of W lines
    float* mine() { return scratch[omp_get_thread_num()].get(); }

    // Is index i of a transformed axis among the modes kept (|k| <= cut)?
    bool kept(int i, int cut) const { return i <= cut || nm - i <= cut; }

    // ---- the particles near a block of planes
    void find_spans(const float* s, double off) {
        auto join = [](const Span* a, int count) {
            Span all = a[0];
            for (int k = 1; k < count; ++k) all = {std::min(all.lo, a[k].lo), std::max(all.hi, a[k].hi)};
            return all;
        };
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const size_t ij = size_t(i) * n + j;
                Span* r = &of_run[ij * runs_a_row];
                for (int c = 0; c < runs_a_row; ++c) {
                    const float* x = s + 3 * (ij * n + c * kRun);
                    const int count = std::min(kRun, n - c * kRun);
                    float lo = x[0], hi = x[0];
                    for (int k = 1; k < count; ++k) lo = std::min(lo, x[3 * k]), hi = std::max(hi, x[3 * k]);
                    const double a = std::floor(lo * inv_h + off), b = std::floor(hi * inv_h + off);
                    // (farther than the numbers go: anywhere)
                    r[c] = a >= INT16_MIN && b <= INT16_MAX ? Span{int16_t(a), int16_t(b)} : Span{INT16_MIN, INT16_MAX};
                }
                of_row[ij] = join(r, runs_a_row);
            }
            of_plane[i] = join(&of_row[size_t(i) * n], n);
        }
    }
    // Can a node of 'a' (at site plane i) be among the planes [from, from + len)? more: planes above a node that count too
    bool meets(const Span& a, int i, int from, int len, int more) const {
        int d = (i * factor + a.lo - from) % nm;
        if (d < 0) d += nm;
        return d < len || d + (a.hi - a.lo) + more >= nm;
    }

    // The particles of a run whose lower node along x is among the planes [from, from + len), or (more = 1) just below: their
    // number, place k in the run, node on each axis (along x: planes above 'from', nm - 1 for just below) and the fractions.
    struct Near {
        int count;
        int k[kRun], x[kRun], y[kRun], z[kRun];
        float fx[kRun], fy[kRun], fz[kRun];
    };
    PM_INLINE void nodes(int count, const float* v, const int* site, double off, int* node, float* fr) const {
        const double per = 1. / nm, cells = nm;
        for (int k = 0; k < count; ++k) {
            const double w = v[k] * inv_h + off, fl = std::floor(w), u = site[k] + fl;
            double c = u - cells * std::floor(u * per);
            c = c >= cells ? c - cells : c;   // (u per a hair below a whole number)
            node[k] = int(c);
            fr[k] = float(w - fl);
        }
    }
    PM_INLINE void near(const float* s, int i, int j, int c, const double* off, int from, int len, int more, Near& p) const {
        const int k0 = c * kRun, count = std::min(kRun, n - k0);
        const float* q = s + 3 * ((size_t(i) * n + j) * n + k0);
        int site[kRun], x[kRun];
        float v[kRun], fx[kRun];
        for (int k = 0; k < count; ++k) v[k] = q[3 * k], site[k] = i * factor - from;
        nodes(count, v, site, off[0], x, fx);
        int m = 0;
        for (int k = 0; k < count; ++k) {
            p.k[m] = k, p.x[m] = x[k], p.fx[m] = fx[k];
            m += (x[k] < len) | (more && x[k] == nm - 1);
        }
        p.count = m;
        if (!m) return;
        for (int e = 0; e < m; ++e) v[e] = q[3 * p.k[e] + 1], site[e] = j * factor;
        nodes(m, v, site, off[1], p.y, p.fy);
        for (int e = 0; e < m; ++e) v[e] = q[3 * p.k[e] + 2], site[e] = (k0 + p.k[e]) * factor;
        nodes(m, v, site, off[2], p.z, p.fz);
    }

    void deposit(const float* s, const double* off) {
        const float mass = float(double(factor) * factor * factor);   // a particle's in mean cell densities
        const int nb = (nm + block - 1) / block;
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < nb; ++b) {
            const int from = b * block, len = std::min(block, nm - from);
            float* base = g.get() + plane * from;
            std::fill(base, base + plane * len, 0.f);
            Near p;
            auto run = [&](int i, int j, int c) {
                near(s, i, j, c, off, from, len, 1, p);
                for (int e = 0; e < p.count; ++e) {
                    const int y0 = p.y[e], y1 = y0 + 1 == nm ? 0 : y0 + 1, z = p.z[e];
                    const float fy = p.fy[e], fz = p.fz[e];
                    for (int up = 0; up < 2; ++up) {
                        const int x = p.x[e] + up == nm ? 0 : p.x[e] + up;
                        if (x >= len) continue;
                        const float w = (up ? p.fx[e] : 1.f - p.fx[e]) * mass, w0 = w * (1.f - fy), w1 = w * fy;
                        float *r0 = base + plane * x + row * y0 + z, *r1 = base + plane * x + row * y1 + z;
                        r0[0] += w0 * (1.f - fz);
                        r0[1] += w0 * fz;
                        r1[0] += w1 * (1.f - fz);
                        r1[1] += w1 * fz;
                    }
                }
            };
            for (int i = 0; i < n; ++i) {
                if (!meets(of_plane[i], i, from, len, 1)) continue;
                for (int j = 0; j < n; ++j) {
                    const size_t ij = size_t(i) * n + j;
                    if (!meets(of_row[ij], i, from, len, 1)) continue;
                    for (int c = 0; c < runs_a_row; ++c)
                        if (meets(of_run[ij * runs_a_row + c], i, from, len, 1)) run(i, j, c);
                }
            }
            for (int64_t y = 0; y < int64_t(len) * nm; ++y) base[row * y] += base[row * y + nm];   // z's wrap
        }
    }

    // ---- transforms of a plane's rows (along z), W at a time or W pairs of real ones
    // 2 W real rows as the real and imaginary parts of W complex ones -> their half spectra, in place
    void z_forward(float* pl, int cut) {
        float* tmp = mine();
        V* x = reinterpret_cast<V*>(tmp);
        float* none = tmp + size_t(kBatches + 3) * batch();
        for (int y = 0; y < nm; y += 2 * W) {
            float *ra[W], *rb[W];
            pairs(pl, y, none, ra, rb);
            rows_to_lanes(ra, nm, x, 2);
            rows_to_lanes(rb, nm, x + 1, 2);
            const V* z = reinterpret_cast<const V*>(fft.forward(tmp, tmp + batch()));
            V* a = reinterpret_cast<V*>(tmp + 2 * batch());   // the two spectra: 2 nz columns each
            V* b = a + 2 * nz;
            for (int k = 0; k <= cut; ++k) {
                const int c = k == 0 ? 0 : nm - k;
                const V sr = z[2 * k] + z[2 * c], si = z[2 * k + 1] + z[2 * c + 1];
                const V dr = z[2 * k] - z[2 * c], di = z[2 * k + 1] - z[2 * c + 1];
                a[2 * k] = 0.5f * sr, a[2 * k + 1] = 0.5f * di;
                b[2 * k] = 0.5f * si, b[2 * k + 1] = -0.5f * dr;
            }
            lanes_to_rows(a, 1, 2 * (cut + 1), ra);
            lanes_to_rows(b, 1, 2 * (cut + 1), rb);
        }
    }
    void z_backward(float* pl, int cut) {
        float* tmp = mine();
        float* none = tmp + size_t(kBatches + 3) * batch();
        V* a = reinterpret_cast<V*>(tmp + 2 * batch());
        V* b = a + 2 * nz;
        V* x = reinterpret_cast<V*>(tmp);
        for (int y = 0; y < nm; y += 2 * W) {
            float *ra[W], *rb[W];
            pairs(pl, y, none, ra, rb);
            rows_to_lanes(ra, 2 * (cut + 1), a, 1);
            rows_to_lanes(rb, 2 * (cut + 1), b, 1);
            a[1] = b[1] = V{};   // (real for real rows)
            if (nm % 2 == 0 && 2 * cut == nm) a[2 * cut + 1] = b[2 * cut + 1] = V{};
            for (int k = 0; k <= cut; ++k) {
                x[2 * k] = a[2 * k] - b[2 * k + 1];
                x[2 * k + 1] = a[2 * k + 1] + b[2 * k];
                if (k == 0 || 2 * k == nm) continue;
                x[2 * (nm - k)] = a[2 * k] + b[2 * k + 1];
                x[2 * (nm - k) + 1] = b[2 * k] - a[2 * k + 1];
            }
            for (int k = cut + 1; k < nm - cut; ++k) x[2 * k] = x[2 * k + 1] = V{};
            const V* z = reinterpret_cast<const V*>(fft.backward(tmp, tmp + batch()));
            lanes_to_rows(z, 2, nm, ra);
            lanes_to_rows(z + 1, 2, nm, rb);
            for (int l = 0; l < W; ++l) ra[l][nm] = ra[l][0], rb[l][nm] = rb[l][0];   // z's wrap
        }
    }
    // rows y .. y + 2 W - 1 of a plane in pairs; 'none' (cleared) stands for those past the last
    void pairs(float* pl, int y, float* none, float** ra, float** rb) const {
        if (y + 2 * W > nm) std::fill(none, none + frow, 0.f);
        for (int l = 0; l < W; ++l) {
            ra[l] = y + 2 * l < nm ? pl + row * (y + 2 * l) : none;
            rb[l] = y + 2 * l + 1 < nm ? pl + row * (y + 2 * l + 1) : none;
        }
    }
    // rows y .. y + W - 1 of a plane of F_y + i F_z: complex, the whole length
    void z_backward_pair(float* pl, int y, int cut) {
        for (int l = y; l < std::min(nm, y + W); ++l)   // (the modes left out: none without a cut)
            for (int k = 2 * (cut + 1); k < 2 * (nm - cut); ++k) pl[frow * l + k] = 0.f;
        float* tmp = mine();
        float* none = tmp + size_t(kBatches + 3) * batch();
        if (y + W > nm) std::fill(none, none + frow, 0.f);
        float* r[W];
        for (int l = 0; l < W; ++l) r[l] = y + l < nm ? pl + frow * (y + l) : none;
        rows_to_lanes(r, 2 * nm, reinterpret_cast<V*>(tmp), 1);
        const V* z = reinterpret_cast<const V*>(fft.backward(tmp, tmp + batch()));
        lanes_to_rows(z, 1, 2 * nm, r);
        for (int l = 0; l < W; ++l) r[l][2 * nm] = r[l][0], r[l][2 * nm + 1] = r[l][1];
    }

    // ---- transforms of columns [k0, k0 + kTile) of 'base', the nm elements 'step' floats apart: gathered, 'work' on
    // each batch of W columns (returns where its result is), and put back. Rows that are not kept read as 0.
    template <class Work>
    PM_INLINE void columns(float* base, size_t step, int k0, int cut, int in_cut, int out_cut, Work&& work) {
        float* tmp = mine();
        const int cols = std::min(kTile, cut + 1 - k0), nb = (cols + W - 1) / W;
        for (int i = 0; i < nm; ++i) {
            const float* p = base + step * i + 2 * k0;
            const bool in = kept(i, in_cut);
            for (int b = 0; b < nb; ++b) {
                V* x = reinterpret_cast<V*>(tmp + batch() * b) + 2 * i;
                if (in) load_complex(p + 2 * W * b, cols - W * b, x[0], x[1]);
                else x[0] = x[1] = V{};
            }
        }
        const V* done[kBatches];
        float* spare = tmp + batch() * nb;
        for (int b = 0; b < nb; ++b) {
            float* x = tmp + batch() * b;
            float* y = work(x, spare, k0 + W * b);
            if (y == spare) spare = x;
            done[b] = reinterpret_cast<const V*>(y);
        }
        for (int i = 0; i < nm; ++i) {
            if (!kept(i, out_cut)) continue;
            float* p = base + step * i + 2 * k0;
            for (int b = 0; b < nb; ++b) store_complex(p + 2 * W * b, cols - W * b, done[b][2 * i], done[b][2 * i + 1]);
        }
    }

    // the planes of F_y + i F_z from phi(x; ky, kz): with a = i ky phi and b = i kz phi, column kz of the complex
    // plane is the y transform of a + i b = (i ky - kz) phi, and column -kz that of conj(a - i b) = conj((i ky + kz) phi)
    void y_pair(const float* phi, float* out, int k0, int cut) {
        float* tmp = mine();
        const int cols = std::min(kTile / 2, cut + 1 - k0), nb = (cols + W - 1) / W;
        for (int b0 = 0; b0 < nb; b0 += kGroup) {
            const int bs = std::min(kGroup, nb - b0);
            int k[kGroup], m[kGroup];   // a batch's first column and its columns
            V kz[kGroup]{};
            for (int b = 0; b < bs; ++b) {
                k[b] = k0 + W * (b0 + b), m[b] = std::min(W, cols - W * (b0 + b));
                for (int l = 0; l < m[b]; ++l) kz[b][l] = 2 * (k[b] + l) == nm ? 0.f : float(k[b] + l);
            }
            for (int i = 0; i < nm; ++i) {
                const bool in = kept(i, cut);
                const float ky = wave[i];
                for (int b = 0; b < bs; ++b) {   // a + i b in batch 2 b, a - i b's in 2 b + 1
                    V* u = reinterpret_cast<V*>(tmp + batch() * (2 * b)) + 2 * i;
                    V* v = reinterpret_cast<V*>(tmp + batch() * (2 * b + 1)) + 2 * i;
                    if (!in) {
                        u[0] = u[1] = v[0] = v[1] = V{};
                        continue;
                    }
                    V re, im;
                    load_complex(phi + row * i + 2 * k[b], m[b], re, im);
                    const V yr = ky * re, yi = ky * im, zr = kz[b] * re, zi = kz[b] * im;
                    u[0] = -zr - yi, u[1] = yr - zi;
                    v[0] = zr - yi, v[1] = yr + zi;
                }
            }
            const V* done[2 * kGroup];
            float* spare = tmp + batch() * (2 * bs);
            for (int e = 0; e < 2 * bs; ++e) {
                float* x = tmp + batch() * e;
                float* y = fft.backward(x, spare);
                if (y == spare) spare = x;
                done[e] = reinterpret_cast<const V*>(y);
            }
            for (int i = 0; i < nm; ++i) {
                float* o = out + frow * i;
                for (int b = 0; b < bs; ++b) {
                    const V *c = done[2 * b] + 2 * i, *d = done[2 * b + 1] + 2 * i;
                    // (column 0 and the Nyquist column are real rows' own: no imaginary part, no column of the other sign)
                    if (m[b] == W && k[b] > 0 && 2 * (k[b] + W - 1) < nm) {
                        store_complex(o + 2 * k[b], W, c[0], c[1]);
                        store_complex(o + 2 * (nm - k[b] - W + 1), W, turned(d[0], Lanes()), -turned(d[1], Lanes()));
                        continue;
                    }
                    for (int l = 0; l < m[b]; ++l) {
                        const int at = k[b] + l;
                        const bool own = at == 0 || 2 * at == nm;
                        o[2 * at] = c[0][l];
                        o[2 * at + 1] = own ? 0.f : c[1][l];
                        if (own) continue;
                        o[2 * (nm - at)] = d[0][l];
                        o[2 * (nm - at) + 1] = -d[1][l];
                    }
                }
            }
        }
    }

    // ---- the force on the particles of a run, onto their momenta: F_y and F_z of those with their lower node among the planes
    // [from, from + len) (slot[i]: plane from + i), F_x of all. later: where p + kb F goes, p itself or an array beside it
    void pull_yz(const float* s, float* p, int i, int j, int c, const double* off, int from, int len, const float* const* slot,
                 float ka, float kb, float* later) const {
        Near a;
        near(s, i, j, c, off, from, len, 0, a);
        const size_t first = 3 * ((size_t(i) * n + j) * n + c * kRun);
        auto at = [](const float* e) -> V4 { return *reinterpret_cast<const V4u*>(e); };
        for (int e = 0; e < a.count; ++e) {
            const size_t y0 = frow * a.y[e], y1 = a.y[e] + 1 == nm ? 0 : y0 + frow, z = 2 * size_t(a.z[e]);
            const float *g0 = slot[a.x[e]] + z, *g1 = slot[a.x[e] + 1] + z;
            const float fx = a.fx[e], fy = a.fy[e], fz = a.fz[e];
            const V4 v = (1.f - fx) * ((1.f - fy) * at(g0 + y0) + fy * at(g0 + y1)) + fx * ((1.f - fy) * at(g1 + y0) + fy * at(g1 + y1));
            const float vy = (1.f - fz) * v[0] + fz * v[2], vz = (1.f - fz) * v[1] + fz * v[3];
            const size_t at_k = first + 3 * a.k[e];
            float *o = p + at_k, *l = later + at_k;
            o[1] += vy * ka;
            o[2] += vz * ka;
            if (kb != 0.f || later != p) l[1] = o[1] + vy * kb, l[2] = o[2] + vz * kb;
        }
    }
    void pull_x(const float* s, float* p, int i, int j, int c, const double* off, float ka, float kb, float* later) const {
        Near a;
        near(s, i, j, c, off, 0, nm, 0, a);
        const size_t first = 3 * ((size_t(i) * n + j) * n + c * kRun);
        for (int e = 0; e < a.count; ++e) {
            const size_t y0 = row * a.y[e], y1 = a.y[e] + 1 == nm ? 0 : y0 + row;
            const float *g0 = g.get() + plane * a.x[e] + a.z[e], *g1 = a.x[e] + 1 == nm ? g.get() + a.z[e] : g0 + plane;
            const float fx = a.fx[e], fy = a.fy[e], fz = a.fz[e];
            auto at = [&](const float* r) { return (1.f - fz) * r[0] + fz * r[1]; };
            const float v = (1.f - fx) * ((1.f - fy) * at(g0 + y0) + fy * at(g0 + y1)) + fx * ((1.f - fy) * at(g1 + y0) + fy * at(g1 + y1));
            const size_t at_k = first + 3 * a.k[e];
            p[at_k] += v * ka;
            if (kb != 0.f || later != p) later[at_k] = p[at_k] + v * kb;
        }
    }

    void kick(PmForce& own, const float* s, float* p, const double* off, float ka, float kb, bool lattice_modes, float* later) {
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](double& into) {
            const auto t = std::chrono::steady_clock::now();
            into += std::chrono::duration<double>(t - t0).count();
            t0 = t;
        };
        const int cut = lattice_modes ? std::min(nm / 2, n / 2) : nm / 2;
        find_spans(s, off[0]);
        deposit(s, off);
        lap(own.t_deposit);

#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nm; ++i) {
            float* pl = g.get() + plane * i;
            z_forward(pl, cut);
            for (int k = 0; k <= cut; k += kTile)
                columns(pl, row, k, cut, nm, cut, [&](float* x, float* w, int) { return fft.forward(x, w); });
        }
        // along x: phi = delta / k^2 with the transforms' 1 / mesh^3 (k in whole numbers: the force takes one more k)
        const float norm = float(1. / (2. * M_PI * inv_h / nm) / (double(nm) * nm * nm));
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < nm; ++j) {
            if (!kept(j, cut)) continue;
            for (int k0 = 0; k0 <= cut; k0 += kTile)
                columns(g.get() + row * j, plane, k0, cut, nm, nm, [&](float* x, float* w, int k) {
                    float* y = fft.forward(x, w);
                    V* z = reinterpret_cast<V*>(y);
                    V rest;
                    for (int l = 0; l < W; ++l) rest[l] = float(double(k + l) * (k + l)) + wave2[j];
                    for (int i = 0; i < nm; ++i) {
                        V k2 = rest + wave2[i];
                        if (i == 0 && j == 0 && k == 0) k2[0] = INFINITY;
                        const V f = kept(i, cut) ? norm / k2 : V{};
                        z[2 * i] *= f, z[2 * i + 1] *= f;
                    }
                    return fft.backward(y, y == x ? w : x);
                });
        }
        lap(own.t_fft);

        // F_y and F_z: 'held' planes at a time and the one after them, which the next planes begin with
        std::vector<float*> slot(held + 1);
        for (int i = 0; i <= held; ++i) slot[i] = buf.get() + size_t(i) * frow * nm;
        const int half = kTile / 2, tiles = cut / half + 1, sets = (nm + 4 * W - 1) / (4 * W);
        std::vector<int> lattice;   // the lattice planes with particles there
        for (int from = 0; from < nm; from += held) {
            const int len = std::min(held, nm - from), first = from == 0 ? 0 : 1;
#pragma omp parallel
            {
#pragma omp for schedule(dynamic, 1) collapse(2)
                for (int i = first; i <= len; ++i)
                    for (int t = 0; t < tiles; ++t) y_pair(g.get() + plane * ((from + i) % nm), slot[i], half * t, cut);
#pragma omp for schedule(dynamic, 1) collapse(2)
                for (int i = first; i <= len; ++i)
                    for (int t = 0; t < sets; ++t)
                        for (int y = 4 * W * t; y < std::min(nm, 4 * W * (t + 1)); y += W) z_backward_pair(slot[i], y, cut);
            }
            lap(own.t_fft);
            lattice.clear();
            for (int i = 0; i < n; ++i)
                if (meets(of_plane[i], i, from, len, 0)) lattice.push_back(i);
#pragma omp parallel for schedule(dynamic, 16)
            for (int64_t e = 0; e < int64_t(lattice.size()) * n; ++e) {
                const int i = lattice[e / n], j = int(e % n);
                const size_t ij = size_t(i) * n + j;
                if (!meets(of_row[ij], i, from, len, 0)) continue;
                for (int c = 0; c < runs_a_row; ++c)
                    if (meets(of_run[ij * runs_a_row + c], i, from, len, 0))
                        pull_yz(s, p, i, j, c, off, from, len, slot.data(), ka, kb, later);
            }
            std::swap(slot[0], slot[len]);
            lap(own.t_interpolate);
        }

        // F_x, in place
        const float back = float(1. / nm);
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < nm; ++j) {
            if (!kept(j, cut)) continue;
            for (int k0 = 0; k0 <= cut; k0 += kTile)
                columns(g.get() + row * j, plane, k0, cut, nm, nm, [&](float* x, float* w, int) {
                    float* y = fft.forward(x, w);
                    V* z = reinterpret_cast<V*>(y);
                    for (int i = 0; i < nm; ++i) {
                        const float f = wave[i] * back;
                        const V re = z[2 * i];
                        z[2 * i] = -f * z[2 * i + 1], z[2 * i + 1] = f * re;
                    }
                    return fft.backward(y, y == x ? w : x);
                });
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nm; ++i) {
            float* pl = g.get() + plane * i;
            for (int k = 0; k <= cut; k += kTile)
                columns(pl, row, k, cut, cut, nm, [&](float* x, float* w, int) { return fft.backward(x, w); });
            z_backward(pl, cut);
        }
        lap(own.t_fft);
#pragma omp parallel for schedule(dynamic, 16) collapse(2)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int c = 0; c < runs_a_row; ++c) pull_x(s, p, i, j, c, off, ka, kb, later);
        lap(own.t_interpolate);
    }
};

PmForce::PmForce(int n, int mesh, double box) : d(std::make_unique<Impl>(n, mesh, box)) {}
PmForce::~PmForce() = default;
void PmForce::kick(const float* s, float* p, const double off[3], float ka, float kb, bool lattice_modes, float* later) {
    d->kick(*this, s, p, off, ka, kb, lattice_modes, later ? later : p);
}
double PmForce::bytes(double n3, int mesh, int threads) {
    return 4. * mesh * mesh * 2. * (mesh / 2 + 1) + (held_planes(mesh, threads) + 1) * 8. * mesh * (mesh + 1.) +
           threads * 8. * W * mesh * (kBatches + 3.) + 4. * n3 / kRun;
}

}  // namespace lamina
