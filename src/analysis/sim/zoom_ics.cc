// Zoom initial conditions (zoom_ics.h).
#include "zoom_ics.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <stdexcept>

#include <fftw3.h>
#include <omp.h>

#include "../base/constants.h"
#include "../base/h5util.h"
#include "../base/util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

constexpr hsize_t kChunk = 1 << 21;

inline int64_t mod(int64_t i, int64_t n) {
    i %= n;
    return i < 0 ? i + n : i;
}

std::string g4(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

// splitmix64's finalizer (Steele, Lea & Flood 2014)
inline uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// a unit normal deviate that belongs to one site of one level's lattice
inline float site_noise(uint64_t key, uint64_t i, uint64_t j, uint64_t k) {
    const uint64_t s = mix(mix(mix(key ^ i) ^ (j << 1)) ^ (k << 2));
    const double u = (double(s >> 11) + 0.5) * 0x1p-53, v = (double(mix(s) >> 11) + 0.5) * 0x1p-53;
    return float(std::sqrt(-2. * std::log(u)) * std::cos(2. * M_PI * v));
}

// the parent's displacement from its sites, or its velocity, one float array per axis in lattice order
using Field = std::array<std::vector<float>, 3>;

Field read_field(const ZoomParent& p, bool velocities) {
    const size_t np = size_t(p.n * p.n * p.n);
    Field out;
    for (auto& v : out) v.resize(np);
    h5::Id f = h5::open_file(p.ics.string());
    h5::Id d = h5::open_dataset(f, velocities ? "PartType1/Velocities" : "PartType1/Coordinates");
    h5::Id di = h5::open_dataset(f, "PartType1/ParticleIDs");
    std::vector<double> x(3 * kChunk);
    std::vector<uint64_t> id(kChunk);
    const double inv = double(p.n) / p.box, h = p.spacing(), n = double(p.n);
    for (hsize_t lo = 0; lo < np; lo += kChunk) {
        const hsize_t m = std::min<hsize_t>(kChunk, np - lo);
        h5::read_rows(d, lo, m, H5T_NATIVE_DOUBLE, x.data());
        h5::read_rows(di, lo, m, H5T_NATIVE_UINT64, id.data());
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < int64_t(m); ++q) {
            const int64_t s = int64_t(id[size_t(q)] - p.id0);
            const int64_t at[3] = {s / (p.n * p.n), (s / p.n) % p.n, s % p.n};
            for (int c = 0; c < 3; ++c) {
                double v = x[3 * size_t(q) + size_t(c)];
                if (!velocities) {
                    v = v * inv - double(at[c]) - p.origin[size_t(c)];
                    v = (v - n * std::nearbyint(v / n)) * h;
                }
                out[size_t(c)][size_t(s)] = float(v);
            }
        }
    }
    return out;
}

// Waves of a field on the n^3 lattice, some of those between half the Nyquist frequency and it: the plain sums
// sum f exp(-i k x) at every combination of the axes' picks
struct Waves {
    std::array<std::vector<int>, 3> pick;
    std::vector<std::complex<double>> f;
    size_t count() const { return f.size(); }
};
Waves some_waves(const std::vector<float>& f, int64_t n) {
    Waves w;
    const int top = int(0.95 * 0.5 * double(n)), each = std::min(24, top);
    for (int c = 0; c < 3; ++c)
        for (int q = 0; q < each; ++q) {
            const int k = std::max(1, int(std::lround(double(top) * (q + 1) / each)) - (c == 1 && q % 2 ? 1 : 0));
            w.pick[size_t(c)].push_back(k);
            if (c < 2) w.pick[size_t(c)].push_back(-k);
        }
    const size_t n0 = w.pick[0].size(), n1 = w.pick[1].size(), n2 = w.pick[2].size(), nn = size_t(n);
    std::array<std::vector<double>, 6> tab;   // cos, sin of each axis
    for (size_t c = 0; c < 3; ++c) {
        tab[2 * c].resize(w.pick[c].size() * nn), tab[2 * c + 1].resize(w.pick[c].size() * nn);
        for (size_t q = 0; q < w.pick[c].size(); ++q)
            for (size_t i = 0; i < nn; ++i) {
                const double t = -2. * M_PI * double(mod(int64_t(w.pick[c][q]) * int64_t(i), n)) / double(n);
                tab[2 * c][q * nn + i] = std::cos(t), tab[2 * c + 1][q * nn + i] = std::sin(t);
            }
    }
    w.f.assign(n0 * n1 * n2, 0.);
    std::vector<std::complex<double>> plane(nn * n1 * n2);   // the last two axes done, slab by slab
#pragma omp parallel
    {
        std::vector<double> re(nn * n2), im(nn * n2);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < nn; ++j) {
                const float* row = &f[(size_t(i) * nn + j) * nn];
                for (size_t q = 0; q < n2; ++q) {
                    const double *co = &tab[4][q * nn], *si = &tab[5][q * nn];
                    double a = 0., b = 0.;
#pragma omp simd reduction(+ : a, b)
                    for (size_t l = 0; l < nn; ++l) a += row[l] * co[l], b += row[l] * si[l];
                    re[j * n2 + q] = a, im[j * n2 + q] = b;
                }
            }
            for (size_t p = 0; p < n1; ++p)
                for (size_t j = 0; j < nn; ++j) {
                    const double co = tab[2][p * nn + j], si = tab[3][p * nn + j];
                    for (size_t q = 0; q < n2; ++q)
                        plane[(size_t(i) * n1 + p) * n2 + q] += std::complex<double>(re[j * n2 + q] * co - im[j * n2 + q] * si,
                                                                                     re[j * n2 + q] * si + im[j * n2 + q] * co);
                }
        }
#pragma omp for schedule(static)
        for (int64_t o = 0; o < int64_t(n0); ++o)
            for (size_t i = 0; i < nn; ++i) {
                const std::complex<double> e(tab[0][size_t(o) * nn + i], tab[1][size_t(o) * nn + i]);
                for (size_t q = 0; q < n1 * n2; ++q) w.f[size_t(o) * n1 * n2 + q] += e * plane[i * n1 * n2 + q];
            }
    }
    const double half = 0.25 * double(n);   // only waves beyond half the Nyquist frequency are kept
    for (size_t o = 0; o < n0; ++o)
        for (size_t p = 0; p < n1; ++p)
            for (size_t q = 0; q < n2; ++q) {
                const double k0 = w.pick[0][o], k1 = w.pick[1][p], k2 = w.pick[2][q];
                if (k0 * k0 + k1 * k1 + k2 * k2 < half * half) w.f[(o * n1 + p) * n2 + q] = 0.;
            }
    return w;
}

// The value at u (in sites, from site 0) of the trigonometric polynomial through a periodic field's n samples, without
// its Nyquist wave (the parent's displacement has none): the weight of each sample.
std::vector<float> dirichlet(int64_t n, const std::vector<double>& u) {
    std::vector<float> w(u.size() * size_t(n));
    const int64_t top = (n - 1) / 2;
    for (size_t t = 0; t < u.size(); ++t)
        for (int64_t s = 0; s < n; ++s) {
            double d = u[t] - double(s);
            d -= double(n) * std::nearbyint(d / double(n));
            const double den = double(n) * std::sin(M_PI * d / double(n));
            w[t * size_t(n) + size_t(s)] = float(std::abs(d) < 1e-9 ? double(2 * top + 1) / double(n)
                                                                    : std::sin(M_PI * double(2 * top + 1) * d / double(n)) / den);
        }
    return w;
}

// out[t][.] = sum_s w[t][s] in[s][.] for rows of 'len' floats: four samples at a time, in pieces the cache holds
void weigh_rows(const float* w, size_t nt, size_t ns, const float* in, size_t in_stride, float* out, size_t out_stride, size_t len) {
    constexpr size_t kPiece = 1024;
    for (size_t lo = 0; lo < len; lo += kPiece) {
        const size_t m = std::min(kPiece, len - lo);
        for (size_t t = 0; t < nt; ++t) {
            float* __restrict o = out + t * out_stride + lo;
            std::fill(o, o + m, 0.f);
            size_t s = 0;
            for (; s + 4 <= ns; s += 4) {
                const float w0 = w[t * ns + s], w1 = w[t * ns + s + 1], w2 = w[t * ns + s + 2], w3 = w[t * ns + s + 3];
                const float *a = in + s * in_stride + lo, *b = a + in_stride, *c = b + in_stride, *d = c + in_stride;
#pragma omp simd
                for (size_t i = 0; i < m; ++i) o[i] += w0 * a[i] + w1 * b[i] + w2 * c[i] + w3 * d[i];
            }
            for (; s < ns; ++s) {
                const float w0 = w[t * ns + s];
                const float* a = in + s * in_stride + lo;
#pragma omp simd
                for (size_t i = 0; i < m; ++i) o[i] += w0 * a[i];
            }
        }
    }
}

// a block of the finest lattice around the region
struct Block {
    std::array<int64_t, 3> lo{};     // its first site (parent lattice; may be negative)
    int64_t sites = 0;               // parent sites a side
    int refine = 1;
    size_t side() const { return size_t(sites) * size_t(refine); }
};

// the parent's field at the block's finest sites
void refine_field(const std::vector<float>& f, int64_t n, const Block& b, float* out) {
    const size_t nn = size_t(n), m = b.side();
    std::array<std::vector<float>, 3> w;
    for (size_t c = 0; c < 3; ++c) {
        std::vector<double> u(m);
        for (size_t t = 0; t < m; ++t) u[t] = double(b.lo[c]) + (double(t) + 0.5) / b.refine - 0.5;
        w[c] = dirichlet(n, u);
    }
    // the first axis over the whole planes, in slices of the second axis
    std::vector<float> one(m * nn * nn);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t j = 0; j < n; ++j)
        weigh_rows(w[0].data(), m, nn, &f[size_t(j) * nn], nn * nn, &one[size_t(j) * nn], nn * nn, nn);
#pragma omp parallel
    {
        std::vector<float> two(m * nn), turned(nn * m), res(m * m);
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < int64_t(m); ++i) {
            weigh_rows(w[1].data(), m, nn, &one[size_t(i) * nn * nn], nn, two.data(), nn, nn);
            for (size_t j = 0; j < m; ++j)
                for (size_t l = 0; l < nn; ++l) turned[l * m + j] = two[j * nn + l];
            weigh_rows(w[2].data(), m, nn, turned.data(), m, res.data(), m, m);
            float* o = out + size_t(i) * m * m;
            for (size_t j = 0; j < m; ++j)
                for (size_t l = 0; l < m; ++l) o[j * m + l] = res[l * m + j];
        }
    }
}

struct FftwFree {
    void operator()(float* p) const { fftwf_free(p); }
};
using Grid3 = std::unique_ptr<float, FftwFree>;
Grid3 padded(size_t m) {
    Grid3 g(fftwf_alloc_real(m * m * 2 * (m / 2 + 1)));
    if (!g) throw std::runtime_error("not enough memory for the refined block, " + std::to_string(m) + "^3");
    return g;
}

// The waves the block's finer lattices add to the parent's: their density contrast's transform, delta(x) = sum_k
// delta_k exp(i k x) with x from the block's first finest site. Level l has 2^l sites a parent spacing and brings the
// waves outside the Nyquist cube of the level before and inside its own.
Grid3 small_waves(const ZoomParent& p, const Block& b, uint64_t seed, const std::function<double(double)>& power) {
    const size_t m = b.side(), mh = m / 2 + 1;
    Grid3 sum = padded(m);
    std::fill(sum.get(), sum.get() + m * m * 2 * mh, 0.f);
    auto* dk = reinterpret_cast<std::complex<float>*>(sum.get());
    const double side = double(b.sites) * p.spacing(), kf = 2. * M_PI / side, volume = side * side * side;
    const int64_t s = b.sites;
    for (int level = 1; (1 << level) <= b.refine; ++level) {
        const int64_t r = int64_t(1) << level, q = s * r, fine = p.n * r;
        const size_t qh = size_t(q) / 2 + 1, pad = 2 * qh;
        Grid3 g = padded(size_t(q));
        const uint64_t key = mix(mix(seed) ^ (uint64_t(level) * 0xd1342543de82ef95ull));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < q; ++i)
            for (int64_t j = 0; j < q; ++j)
                for (int64_t l = 0; l < q; ++l)
                    g.get()[(size_t(i) * size_t(q) + size_t(j)) * pad + size_t(l)] =
                        site_noise(key, uint64_t(mod(b.lo[0] * r + i, fine)), uint64_t(mod(b.lo[1] * r + j, fine)), uint64_t(mod(b.lo[2] * r + l, fine)));
        const int qi = int(q);
        fftwf_plan plan = fftwf_plan_dft_r2c_3d(qi, qi, qi, g.get(), reinterpret_cast<fftwf_complex*>(g.get()), FFTW_ESTIMATE);
        fftwf_execute(plan);
        fftwf_destroy_plan(plan);
        const auto* nk = reinterpret_cast<const std::complex<float>*>(g.get());
        const double norm = 1. / std::sqrt(double(q) * double(q) * double(q) * volume);
        // from the level's own sites to the finest ones: the first of those lies half a spacing of each apart
        const double shift = 0.5 / b.refine - 0.5 / double(r);   // in parent sites
        const int64_t inner = s * (r / 2), outer = q;            // twice the Nyquist index of the level before, and its own
        const int64_t mm = int64_t(m);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < q; ++i) {
            const int64_t ki = 2 * i < q ? i : i - q;
            if (2 * std::abs(ki) >= outer) continue;
            for (int64_t j = 0; j < q; ++j) {
                const int64_t kj = 2 * j < q ? j : j - q;
                if (2 * std::abs(kj) >= outer) continue;
                for (int64_t l = 0; 2 * l < outer; ++l) {
                    if (2 * std::max({std::abs(ki), std::abs(kj), l}) < inner) continue;
                    const double k = kf * std::sqrt(double(ki * ki + kj * kj + l * l));
                    const double amp = norm * std::sqrt(std::max(0., power(k)));
                    const double t = 2. * M_PI / double(s) * double(ki + kj + l) * shift;
                    dk[(size_t(mod(ki, mm)) * m + size_t(mod(kj, mm))) * mh + size_t(l)] +=
                        std::complex<float>(std::complex<double>(nk[(size_t(i) * size_t(q) + size_t(j)) * qh + size_t(l)]) * std::polar(amp, t));
                }
            }
        }
    }
    return sum;
}

// one axis of the displacement that goes with a density contrast: psi_k = i k delta_k / k^2; m^3 values, rows of 2 (m / 2 + 1)
Grid3 small_displacement(const Grid3& delta, const Block& b, double spacing, int axis) {
    const size_t m = b.side(), mh = m / 2 + 1;
    const int64_t mm = int64_t(m);
    const double kf = 2. * M_PI / (double(b.sites) * spacing);
    Grid3 g = padded(m);
    const auto* dk = reinterpret_cast<const std::complex<float>*>(delta.get());
    auto* gk = reinterpret_cast<std::complex<float>*>(g.get());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < mm; ++i)
        for (int64_t j = 0; j < mm; ++j)
            for (int64_t l = 0; l < int64_t(mh); ++l) {
                const double k[3] = {double(2 * i < mm ? i : i - mm), double(2 * j < mm ? j : j - mm), double(l)};
                const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                const float f = k2 > 0. ? float(k[axis] / (k2 * kf)) : 0.f;
                const size_t c = (size_t(i) * m + size_t(j)) * mh + size_t(l);
                gk[c] = std::complex<float>(-f * dk[c].imag(), f * dk[c].real());
            }
    const int mi = int(m);
    fftwf_plan plan = fftwf_plan_dft_c2r_3d(mi, mi, mi, reinterpret_cast<fftwf_complex*>(g.get()), g.get(), FFTW_ESTIMATE);
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return g;
}

bool fft_friendly(int64_t v) {
    for (int64_t f : {2, 3, 5, 7})
        while (v % f == 0) v /= f;
    return v == 1;
}

}  // namespace

ZoomParent read_zoom_parent(const fs::path& ics) {
    ZoomParent p;
    p.ics = ics;
    h5::Id f = h5::open_file(ics.string());
    h5::Id hdr = h5::open_group(f, "Header");
    const auto need = [&](const char* k) {
        if (!h5::has_attr(hdr, k)) throw std::runtime_error(ics.string() + ": no Header/" + k);
        return h5::attr_doubles(hdr, k);
    };
    p.box = need("BoxSize").at(0), p.a = need("Time").at(0);
    p.omega_m = need("Omega0").at(0), p.omega_l = need("OmegaLambda").at(0), p.h = need("HubbleParam").at(0);
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const int64_t np = int64_t(h5::shape_of(dx).rows());
    p.n = std::llround(std::cbrt(double(np)));
    if (p.n * p.n * p.n != np)
        throw std::runtime_error(ics.string() + ": " + std::to_string(np) + " particles, not a cubic lattice's (the parent is a run of 'lamina dmo')");
    for (int t = 2; t < 6; ++t)
        if (h5::exists(f, "PartType" + std::to_string(t) + "/ParticleIDs"))
            throw std::runtime_error(ics.string() + " holds several kinds of particles: a zoom starts from a plain run");
    p.site_mass = kRhoCrit10 * p.omega_m * p.box * p.box * p.box / double(np);   // 1e10 Msun/h
    // the IDs and where the lattice lies: its particles' mean displacement is zero
    std::vector<uint64_t> id(kChunk);
    std::vector<double> x(3 * kChunk);
    uint64_t lo_id = UINT64_MAX, hi_id = 0;
    for (hsize_t lo = 0; lo < hsize_t(np); lo += kChunk) {
        const hsize_t m = std::min<hsize_t>(kChunk, hsize_t(np) - lo);
        h5::read_rows(di, lo, m, H5T_NATIVE_UINT64, id.data());
        const auto [a, b] = std::minmax_element(id.begin(), id.begin() + std::ptrdiff_t(m));
        lo_id = std::min(lo_id, *a), hi_id = std::max(hi_id, *b);
    }
    if (hi_id - lo_id + 1 != uint64_t(np)) throw std::runtime_error(ics.string() + ": the IDs are not a lattice's (i n + j) n + k");
    p.id0 = lo_id;
    double re[3] = {0., 0., 0.}, im[3] = {0., 0., 0.};   // the mean of x n / L - site as an angle: no guess where it is needed
    for (hsize_t lo = 0; lo < hsize_t(np); lo += kChunk) {
        const hsize_t m = std::min<hsize_t>(kChunk, hsize_t(np) - lo);
        h5::read_rows(di, lo, m, H5T_NATIVE_UINT64, id.data());
        h5::read_rows(dx, lo, m, H5T_NATIVE_DOUBLE, x.data());
        for (hsize_t q = 0; q < m; ++q) {
            const int64_t s = int64_t(id[q] - lo_id), at[3] = {s / (p.n * p.n), (s / p.n) % p.n, s % p.n};
            for (int c = 0; c < 3; ++c) {
                const double t = 2. * M_PI * (x[3 * q + hsize_t(c)] / p.box - double(at[c]) / double(p.n));
                re[c] += std::cos(t), im[c] += std::sin(t);
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        const double u = std::atan2(im[c], re[c]) / (2. * M_PI) * double(p.n), half = std::nearbyint(2. * u) / 2.;
        if (std::hypot(re[c], im[c]) < 0.9 * double(np)) throw std::runtime_error(ics.string() + ": the particles are far from their lattice sites: not initial conditions");
        p.origin[size_t(c)] = std::abs(u - half) < 0.02 ? half : u;   // on the box's corner or half a spacing in
    }
    return p;
}

ZoomRegion make_zoom_region(int64_t n, const std::vector<int64_t>& sites, int grow, int reach) {
    if (sites.empty()) throw std::runtime_error("no particles in the region to refine");
    if (reach > 250) throw std::runtime_error("the shells around the region are too thick: fewer --pad or smaller --coarsest");
    ZoomRegion r;
    const size_t np = size_t(n * n * n);
    r.dist.assign(np, 255);
    std::vector<int64_t> now, next;
    for (int64_t s : sites)
        if (r.dist[size_t(s)]) r.dist[size_t(s)] = 0, now.push_back(s);
    // breadth first over the 26 neighbours: the distance in the maximum norm
    const auto spread_to = [&](std::vector<int64_t>& from, std::vector<int64_t>& to, uint8_t value) {
        to.clear();
        for (int64_t s : from) {
            const int64_t i = s / (n * n), j = (s / n) % n, k = s % n;
            for (int64_t a = -1; a <= 1; ++a)
                for (int64_t b = -1; b <= 1; ++b)
                    for (int64_t c = -1; c <= 1; ++c) {
                        const int64_t t = (mod(i + a, n) * n + mod(j + b, n)) * n + mod(k + c, n);
                        if (r.dist[size_t(t)] == 255) r.dist[size_t(t)] = value, to.push_back(t);
                    }
        }
        from.swap(to);
    };
    std::vector<int64_t> all = now;
    for (int g = 0; g < grow; ++g) {
        spread_to(now, next, 0);
        all.insert(all.end(), now.begin(), now.end());
    }
    // the smallest periodic run of sites that holds the region, by axis: beside the longest gap
    const auto extent = [&] {
        std::array<std::vector<uint8_t>, 3> on;
        for (auto& v : on) v = std::vector<uint8_t>(size_t(n));
        for (int64_t s : all) on[0][size_t(s / (n * n))] = on[1][size_t((s / n) % n)] = on[2][size_t(s % n)] = 1;
        for (size_t c = 0; c < 3; ++c) {
            int64_t best = 0, end = 0, run = 0;
            for (int64_t i = 0; i < 2 * n; ++i) {
                run = on[c][size_t(i % n)] ? 0 : run + 1;
                if (run > best && run <= n) best = run, end = i;   // empty sites end - best + 1 .. end
            }
            r.lo[c] = best ? mod(end + 1, n) : 0;
            r.size[c] = n - best;
        }
    };
    extent();
    // holes: sites of its block that the outside does not reach
    if (r.size[0] < n && r.size[1] < n && r.size[2] < n) {
        const std::array<int64_t, 3> w = {r.size[0] + 2, r.size[1] + 2, r.size[2] + 2};
        std::vector<uint8_t> out(size_t(w[0] * w[1] * w[2]), 0);
        const auto site = [&](int64_t i, int64_t j, int64_t k) {
            return size_t((mod(r.lo[0] + i - 1, n) * n + mod(r.lo[1] + j - 1, n)) * n + mod(r.lo[2] + k - 1, n));
        };
        std::vector<std::array<int64_t, 3>> todo{{0, 0, 0}};
        out[0] = 1;
        while (!todo.empty()) {
            const auto c = todo.back();
            todo.pop_back();
            for (int d = 0; d < 6; ++d) {
                auto t = c;
                t[size_t(d / 2)] += d % 2 ? 1 : -1;
                if (t[0] < 0 || t[1] < 0 || t[2] < 0 || t[0] >= w[0] || t[1] >= w[1] || t[2] >= w[2]) continue;
                uint8_t& o = out[size_t((t[0] * w[1] + t[1]) * w[2] + t[2])];
                if (o || r.dist[site(t[0], t[1], t[2])] == 0) continue;
                o = 1;
                todo.push_back(t);
            }
        }
        for (int64_t i = 0; i < w[0]; ++i)
            for (int64_t j = 0; j < w[1]; ++j)
                for (int64_t k = 0; k < w[2]; ++k)
                    if (const size_t s = site(i, j, k); !out[size_t((i * w[1] + j) * w[2] + k)] && r.dist[s])
                        r.dist[s] = 0, all.push_back(int64_t(s));
    }
    r.sites = int64_t(all.size());
    now = std::move(all);
    for (int g = 1; g <= reach && !now.empty(); ++g) spread_to(now, next, uint8_t(g));
    return r;
}

int zoom_coarsest(int64_t n) {
    int b = 1;
    while (n / (2 * b) >= 100 && b < 32) b *= 2;
    return b;
}

namespace {
// a particle of 's' parent spacings is as close to the region as this many whole sites between them, or it is split
double wanted_gap(const ZoomLevels& l, double s) { return l.pad * (s - 2. / l.refine); }
}  // namespace

int zoom_reach(const ZoomLevels& l, int64_t n) {
    return int(std::ceil(wanted_gap(l, l.coarsest ? l.coarsest : zoom_coarsest(n)))) + 1;
}

int64_t ZoomTiles::count() const {
    int64_t s = 0;
    for (const auto& t : type) s += int64_t(t.size());
    return s;
}

ZoomTiles make_zoom_tiles(int64_t n, const ZoomRegion& region, const ZoomLevels& levels) {
    const int m = levels.refine, big = levels.coarsest ? levels.coarsest : zoom_coarsest(n);
    if (m != 2 && m != 4 && m != 8) throw std::runtime_error("--refine takes 2, 4 or 8");
    if (big < 1 || big > n / 8 || (big & (big - 1))) throw std::runtime_error("--coarsest takes a power of 2 up to an eighth of the lattice");
    if (n * m > int64_t(1) << 30 || big * m > 32767) throw std::runtime_error("the refined lattice is too large");
    ZoomTiles t;
    for (int k = 1; k <= 4; ++k) t.side[size_t(k)] = (1 << (k - 1)) <= big * m ? 1 << (k - 1) : 0;
    // the axes in runs of 'big' sites from the region's middle, what is left over on the far side
    std::array<std::vector<std::array<int64_t, 2>>, 3> run;   // start (from 0 to 2 n), length
    for (size_t c = 0; c < 3; ++c) {
        const int64_t first = mod(region.lo[c] + region.size[c] / 2 - (n / big / 2) * big, n);
        int64_t at = 0;
        for (; at + big <= n; at += big) run[c].push_back({first + at, big});
        if (at < n) run[c].push_back({first + at, n - at});
    }
    const auto dist = [&](int64_t i, int64_t j, int64_t k) { return region.dist[size_t((mod(i, n) * n + mod(j, n)) * n + mod(k, n))]; };
    const int64_t blocks = int64_t(run[0].size());
    std::vector<ZoomTiles> part(static_cast<size_t>(blocks));
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bi = 0; bi < blocks; ++bi) {
        ZoomTiles& out = part[size_t(bi)];
        using Range = std::array<int64_t, 2>;
        const auto put = [&](int64_t x, int64_t y, int64_t z, int64_t sx, int64_t sy, int64_t sz) {   // finest spacings
            int type = 5;
            if (sx == sy && sy == sz)
                for (int k = 1; k <= 4; ++k)
                    if (t.side[size_t(k)] == sx) type = k;
            const int64_t f = n * m;
            out.type[size_t(type)].push_back({int32_t(mod(x, f)), int32_t(mod(y, f)), int32_t(mod(z, f)), int16_t(sx), int16_t(sy), int16_t(sz)});
        };
        const std::function<void(Range, Range, Range)> tile = [&](Range x, Range y, Range z) {
            const int64_t s = std::max({x[1], y[1], z[1]});
            int d = 255;
            for (int64_t i = 0; i < x[1]; ++i)
                for (int64_t j = 0; j < y[1]; ++j)
                    for (int64_t k = 0; k < z[1]; ++k) d = std::min(d, int(dist(x[0] + i, y[0] + j, z[0] + k)));
            if (d > 0 && double(d - 1) >= wanted_gap(levels, double(s))) {
                put(x[0] * m, y[0] * m, z[0] * m, x[1] * m, y[1] * m, z[1] * m);
                return;
            }
            if (s > 1) {
                const auto halves = [](Range r) {
                    std::vector<Range> h;
                    const int64_t a = r[1] / 2;
                    if (a) h.push_back({r[0], a});
                    h.push_back({r[0] + a, r[1] - a});
                    return h;
                };
                for (const Range& a : halves(x))
                    for (const Range& b : halves(y))
                        for (const Range& c : halves(z)) tile(a, b, c);
                return;
            }
            // one site: the finest in the region, else the largest its distance allows
            int64_t c = 1;
            if (d > 0)
                for (c = m / 2; c > 2 && double(d - 1) < wanted_gap(levels, double(c) / m);) c /= 2;
            for (int64_t i = 0; i < m; i += c)
                for (int64_t j = 0; j < m; j += c)
                    for (int64_t k = 0; k < m; k += c) put(x[0] * m + i, y[0] * m + j, z[0] * m + k, c, c, c);
        };
        for (const auto& y : run[1])
            for (const auto& z : run[2]) tile(run[0][size_t(bi)], y, z);
    }
    for (size_t k = 1; k < 6; ++k) {
        size_t total = 0;
        for (const ZoomTiles& p : part) total += p.type[k].size();
        t.type[k].reserve(total);
        for (ZoomTiles& p : part) {
            t.type[k].insert(t.type[k].end(), p.type[k].begin(), p.type[k].end());
            std::vector<ZoomTiles::Tile>().swap(p.type[k]);
        }
        if (total == 0) t.side[k] = 0;
    }
    return t;
}

// every site that is split, and a margin for the waves' own periodicity
int64_t zoom_block_sites(int64_t n, const ZoomRegion& region, const ZoomLevels& levels) {
    int split = 0;   // the sites around the region that are split as well
    while (split < 250 && double(split) < wanted_gap(levels, 1.)) ++split;
    int64_t sites = *std::max_element(region.size.begin(), region.size.end()) + 2 * (int64_t(split) + 4);
    while (!fft_friendly(sites) || sites % 2) ++sites;
    return std::min(sites, n);   // (n: the whole box, periodic as it is)
}

// three grids of the block, the half-refined planes, the parent's three components and the distances, the tiles and their values
double zoom_ics_memory_gb(int64_t n, const ZoomRegion& region, const ZoomLevels& levels, double particles) {
    const double side = double(zoom_block_sites(n, region, levels)) * levels.refine, parent = double(n);
    return (12. * side * side * side + 4. * side * parent * parent + 13. * parent * parent * parent + 32. * particles) / gb::kMemory;
}

ZoomIcsInfo write_zoom_ics(const ZoomParent& p, const ZoomRegion& region, const ZoomTiles& tiles, const ZoomIcs& how,
                           const RunLines& say) {
    ZoomIcsInfo info;
    const int64_t n = p.n;
    const int m = how.levels.refine;
    const double h = p.spacing();

    // the block of the finest lattice to work on
    Block b;
    b.refine = m;
    b.sites = zoom_block_sites(n, region, how.levels);
    for (size_t c = 0; c < 3; ++c) b.lo[c] = b.sites == n ? 0 : region.lo[c] - (b.sites - region.size[c]) / 2;
    const size_t side = b.side();
    say.detail("  refining a block of " + std::to_string(b.sites) + "^3 parent sites (" + g4(double(b.sites) * h) + " Mpc/h) to " +
        std::to_string(side) + "^3");

    // ---- file
    fs::create_directories(how.out.parent_path());
    const fs::path tmp = how.out.string() + ".part";
    h5::Id f = h5::create_file(tmp.string());
    {
        h5::Id in = h5::open_file(p.ics.string()), ih = h5::open_group(in, "Header"), hdr = h5::create_group(f, "Header");
        h5::copy_attrs(ih, hdr);
        std::vector<int64_t> num(6, 0);
        std::vector<double> mass(6, 0.);
        const double fine = p.site_mass / (double(m) * m * m);
        for (size_t k = 1; k < 6; ++k) {
            num[k] = int64_t(tiles.type[k].size());
            if (k < 5 && num[k]) mass[k] = fine * std::pow(double(tiles.side[k]), 3);
        }
        h5::set_attr_i64(hdr, "NumPart_ThisFile", num, {6});
        h5::set_attr_i64(hdr, "NumPart_Total", num, {6});
        h5::set_attr_f64(hdr, "MassTable", mass, {6});
        h5::set_attr_i64(hdr, "NumFilesPerSnapshot", 1);
        if (h5::has_attr(ih, "Flag_DoublePrecision")) h5::set_attr_i64(hdr, "Flag_DoublePrecision", 1);
        h5::Id z = h5::create_group(f, "Zoom");   // how a particle's place on the lattice follows from its ID
        h5::set_attr_i64(z, "ParentLattice", n);
        h5::set_attr_i64(z, "Refinement", m);
        // the largest particle's side over the mean spacing: PS-DTFE pads its partitions by it
        double all = 0., largest = 0.;
        for (size_t k = 1; k < 6; ++k) {
            all += double(tiles.type[k].size());
            if (k < 5 && !tiles.type[k].empty()) largest = std::max(largest, double(tiles.side[k]));
        }
        for (const auto& t : tiles.type[5]) largest = std::max({largest, double(t.sx), double(t.sy), double(t.sz)});
        h5::set_attr_f64(z, "CoarsestSpacing", largest * std::cbrt(all) / (double(n) * m));
        h5::set_attr_i64(z, "Seed", int64_t(how.seed));
        h5::set_attr_f64(z, "Origin", {p.origin[0], p.origin[1], p.origin[2]}, {3});
        if (!how.core.empty())
            h5::write_rows(h5::create_dataset(z, "CoreSites", H5T_NATIVE_INT64, {hsize_t(how.core.size())}), 0, how.core.size(), H5T_NATIVE_INT64, how.core.data());
        for (size_t k = 1; k < 6; ++k) {
            const auto& v = tiles.type[k];
            if (v.empty()) continue;
            h5::Id g = h5::create_group(f, "PartType" + std::to_string(k));
            h5::create_dataset(g, "Coordinates", H5T_NATIVE_DOUBLE, {hsize_t(v.size()), 3});
            h5::create_dataset(g, "Velocities", H5T_NATIVE_FLOAT, {hsize_t(v.size()), 3});
            h5::Id q = h5::create_dataset(g, "LatticeCoordinates", H5T_NATIVE_DOUBLE, {hsize_t(v.size()), 3});
            h5::Id di = h5::create_dataset(g, "ParticleIDs", H5T_NATIVE_UINT64, {hsize_t(v.size())});
            h5::Id dm = k == 5 ? h5::create_dataset(g, "Masses", H5T_NATIVE_DOUBLE, {hsize_t(v.size())}) : h5::Id();
            std::vector<uint64_t> id(std::min<size_t>(kChunk, v.size()));
            std::vector<double> ms(k == 5 ? id.size() : 0), qs(3 * id.size());
            const uint64_t nf = uint64_t(n) * uint64_t(m);
            for (size_t lo = 0; lo < v.size(); lo += kChunk) {
                const size_t c = std::min<size_t>(kChunk, v.size() - lo);
                for (size_t i = 0; i < c; ++i) {
                    const auto& t = v[lo + i];
                    id[i] = (uint64_t(t.x) * nf + uint64_t(t.y)) * nf + uint64_t(t.z);   // its first finest site
                    if (k == 5) ms[i] = fine * double(t.sx) * double(t.sy) * double(t.sz);
                    const double at[3] = {t.x + 0.5 * t.sx, t.y + 0.5 * t.sy, t.z + 0.5 * t.sz};
                    for (size_t d = 0; d < 3; ++d) {
                        double s = (at[d] / m - 0.5 + p.origin[d]) * h;
                        s -= p.box * std::floor(s / p.box);
                        qs[3 * i + d] = s < p.box ? s : 0.;
                    }
                }
                h5::write_rows(di, lo, c, H5T_NATIVE_UINT64, id.data());
                h5::write_rows(q, lo, c, H5T_NATIVE_DOUBLE, qs.data());
                if (k == 5) h5::write_rows(dm, lo, c, H5T_NATIVE_DOUBLE, ms.data());
            }
        }
    }

    // ---- the displacements, then the velocities: a component of every tile at a time
    Grid3 delta;
    std::vector<float> block(side * side * side);
    const size_t row = 2 * (side / 2 + 1);     // of the added waves' grid
    Waves psi_waves;
    std::array<std::vector<float>, 6> value;   // of the tiles, 3 a tile
    for (size_t k = 1; k < 6; ++k) value[k].resize(3 * tiles.type[k].size());
    for (const bool velocities : {false, true}) {
        const Field field = read_field(p, velocities);
        double scale = 1.;   // of the small waves' displacement
        if (!velocities) {
            psi_waves = some_waves(field[0], n);
            // the parent's |psi_x(k)|^2 against k_x^2 / k^4 P(k), over the same waves
            double have = 0., want = 0.;
            const Waves& w = psi_waves;
            const double kf = 2. * M_PI / p.box, cells = double(n) * double(n) * double(n), vol = p.box * p.box * p.box;
            size_t at = 0;
            for (int i : w.pick[0])
                for (int j : w.pick[1])
                    for (int l : w.pick[2]) {
                        const auto v = w.f[at++];
                        if (v == 0.) continue;
                        const double k2 = kf * kf * (double(i) * i + double(j) * j + double(l) * l), kx = kf * i;
                        have += std::norm(v) / (cells * cells);
                        want += kx * kx / (k2 * k2) * how.power(std::sqrt(k2)) / vol;
                    }
            if (!(have > 0. && want > 0.)) throw std::runtime_error(p.ics.string() + ": no waves near the lattice's Nyquist frequency to continue");
            info.power_ratio = have / want;
            if (how.small_waves)
                delta = small_waves(p, b, how.seed, [&](double k) { return info.power_ratio * how.power(k); });
        } else {
            const Waves w = some_waves(field[0], n);
            double up = 0., down = 0.;
            for (size_t i = 0; i < w.f.size(); ++i) up += (w.f[i] * std::conj(psi_waves.f[i])).real(), down += std::norm(psi_waves.f[i]);
            scale = info.velocity_factor = up / down;
        }
        double sum_parent = 0., sum_small = 0.;
        int64_t fine_count = 0;
        for (int d = 0; d < 3; ++d) {
            refine_field(field[size_t(d)], n, b, block.data());
            const Grid3 extra = how.small_waves ? small_displacement(delta, b, h, d) : Grid3();
            const std::vector<float>& whole = field[size_t(d)];
            for (size_t k = 1; k < 6; ++k) {
                const auto& v = tiles.type[k];
                float* out = value[k].data();
                double sp = 0., ss = 0.;
#pragma omp parallel for schedule(static) reduction(+ : sp, ss)
                for (int64_t q = 0; q < int64_t(v.size()); ++q) {
                    const ZoomTiles::Tile& t = v[size_t(q)];
                    double s = 0.;
                    if (t.sx >= m && t.sy >= m && t.sz >= m) {   // whole parent sites
                        for (int64_t i = t.x / m; i < (t.x + t.sx) / m; ++i)
                            for (int64_t j = t.y / m; j < (t.y + t.sy) / m; ++j)
                                for (int64_t l = t.z / m; l < (t.z + t.sz) / m; ++l)
                                    s += whole[size_t((mod(i, n) * n + mod(j, n)) * n + mod(l, n))];
                        out[3 * size_t(q) + size_t(d)] = float(s * m * m * m / (double(t.sx) * t.sy * t.sz));
                        continue;
                    }
                    const int64_t nf = n * m, x0 = mod(t.x - b.lo[0] * m, nf), y0 = mod(t.y - b.lo[1] * m, nf), z0 = mod(t.z - b.lo[2] * m, nf);
                    double e = 0.;
                    for (int64_t i = x0; i < x0 + t.sx; ++i)
                        for (int64_t j = y0; j < y0 + t.sy; ++j)
                            for (int64_t l = z0; l < z0 + t.sz; ++l) {
                                const size_t line = size_t(i) * side + size_t(j);
                                s += block[line * side + size_t(l)];
                                if (how.small_waves) e += extra.get()[line * row + size_t(l)];
                            }
                    const double c = 1. / (double(t.sx) * t.sy * t.sz);
                    out[3 * size_t(q) + size_t(d)] = float((s + scale * e) * c);
                    if (k == 1) sp += s * s * c * c, ss += e * e * c * c;
                }
                if (k == 1) sum_parent += sp, sum_small += ss, fine_count = int64_t(v.size());
            }
        }
        if (!velocities) {
            info.rms_parent = std::sqrt(sum_parent / double(std::max<int64_t>(1, fine_count)));
            info.rms_small = std::sqrt(sum_small / double(std::max<int64_t>(1, fine_count)));
        }
        std::vector<double> xs;
        for (size_t k = 1; k < 6; ++k) {
            const auto& v = tiles.type[k];
            if (v.empty()) continue;
            const std::string g = "PartType" + std::to_string(k);
            if (velocities) {
                h5::write_rows(h5::open_dataset(f, g + "/Velocities"), 0, v.size(), H5T_NATIVE_FLOAT, value[k].data());
                continue;
            }
            h5::Id dx = h5::open_dataset(f, g + "/Coordinates"), dq = h5::open_dataset(f, g + "/LatticeCoordinates");
            xs.resize(3 * std::min<size_t>(kChunk, v.size()));
            for (size_t lo = 0; lo < v.size(); lo += kChunk) {
                const size_t c = std::min<size_t>(kChunk, v.size() - lo);
                h5::read_rows(dq, lo, c, H5T_NATIVE_DOUBLE, xs.data());
                for (size_t i = 0; i < 3 * c; ++i) {
                    double s = xs[i] + double(value[k][3 * lo + i]);
                    s -= p.box * std::floor(s / p.box);
                    xs[i] = s < p.box ? s : 0.;
                }
                h5::write_rows(dx, lo, c, H5T_NATIVE_DOUBLE, xs.data());
            }
        }
    }
    if (H5Fflush(f, H5F_SCOPE_GLOBAL) < 0 || !f.close()) throw std::runtime_error("cannot write " + tmp.string() + " (is the disk full?)");
    put_in_place(tmp.string(), fs::path(how.out).string());
    return info;
}

}  // namespace lamina
