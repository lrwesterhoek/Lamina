/* The particle-mesh force of 'lamina twin --code pm' (src/analysis/sim/pm_force.cc) and its transforms (batch_fft.cc) against
 * FFTW in double precision; compiled and run by tests/pm_force_check.sh.
 *   lines:  BatchFft at the lengths a mesh can have (every radix with a kernel, larger primes, 1), forward and backward;
 *           no pass without a kernel but for the primes above 13
 *   forces: the plain way (cloud in cell, one 3D transform of the density, i k / k^2, one back for each axis) on random
 *           particles that have crossed the box, with and without the cut at the lattice's Nyquist cube, on even and
 *           odd meshes; a force put on in two kicks, also into an array beside the momenta; the same bits on another number of
 *           threads. */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <fftw3.h>
#include <omp.h>

#include "../src/analysis/base/batch_fft.h"
#include "../src/analysis/sim/pm_force.h"

using namespace lamina;
using cplx = std::complex<double>;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("   %s  %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

struct alignas(64) Line {   // a cache line, so that vectors of them are aligned as BatchFft asks
    float x[16];
};

static double line_error(int n) {
    constexpr int W = BatchFft::W;
    const BatchFft fft(n);
    const size_t len = 2 * size_t(W) * n;
    std::vector<Line> x(len / 16 + 1), w(len / 16 + 1);
    std::vector<float> x0(len);
    std::mt19937 rng(n);
    std::normal_distribution<float> gauss;
    for (float& v : x0) v = gauss(rng);
    std::vector<cplx> d(n);
    double worst = 0.;
    for (int back = 0; back < 2; ++back) {
        fftw_plan p = fftw_plan_dft_1d(n, reinterpret_cast<fftw_complex*>(d.data()), reinterpret_cast<fftw_complex*>(d.data()),
                                       back ? FFTW_BACKWARD : FFTW_FORWARD, FFTW_ESTIMATE);
        float *a = x[0].x, *b = w[0].x;
        std::copy(x0.begin(), x0.end(), a);
        const float* r = back ? fft.backward(a, b) : fft.forward(a, b);
        double err = 0., sum = 0.;
        for (int l = 0; l < W; ++l) {
            for (int j = 0; j < n; ++j) d[j] = {x0[2 * W * j + l], x0[2 * W * j + W + l]};
            fftw_execute(p);
            for (int j = 0; j < n; ++j) err += std::norm(d[j] - cplx(r[2 * W * j + l], r[2 * W * j + W + l])), sum += std::norm(d[j]);
        }
        fftw_destroy_plan(p);
        worst = std::max(worst, std::sqrt(err / sum));
    }
    return worst;
}

// F at the particles, the plain way
static std::vector<double> plain(int n, int nm, double box, const std::vector<float>& s, const double* off, bool cut) {
    const int64_t np = int64_t(n) * n * n;
    const int nz = nm / 2 + 1, f = nm / n, most = cut ? n / 2 : nm;
    std::vector<double> m(size_t(nm) * nm * nm, 0.), out(3 * np);
    std::vector<cplx> dk(size_t(nm) * nm * nz), fk(dk.size());
    auto cells = [&](int64_t q, auto&& take) {
        const int64_t site[3] = {q / n / n, q / n % n, q % n};
        int64_t i0[3];
        double w[3];
        for (int d = 0; d < 3; ++d) {
            const double u = s[3 * q + d] * (nm / box) + off[d];
            w[d] = u - std::floor(u);
            i0[d] = ((site[d] * f + int64_t(std::floor(u))) % nm + nm) % nm;
        }
        for (int c = 0; c < 8; ++c) {
            size_t id = 0;
            double p = 1.;
            for (int d = 0; d < 3; ++d) {
                const int up = c >> d & 1;
                id = id * nm + (i0[d] + up) % nm;
                p *= up ? w[d] : 1. - w[d];
            }
            take(id, p);
        }
    };
    for (int64_t q = 0; q < np; ++q) cells(q, [&](size_t id, double p) { m[id] += p * f * f * f; });
    fftw_plan a = fftw_plan_dft_r2c_3d(nm, nm, nm, m.data(), reinterpret_cast<fftw_complex*>(dk.data()), FFTW_ESTIMATE);
    fftw_plan b = fftw_plan_dft_c2r_3d(nm, nm, nm, reinterpret_cast<fftw_complex*>(fk.data()), m.data(), FFTW_ESTIMATE);
    fftw_execute(a);
    const double kf = 2. * M_PI / box, norm = 1. / (double(nm) * nm * nm);
    for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < nm; ++i)
            for (int j = 0; j < nm; ++j)
                for (int k = 0; k < nz; ++k) {
                    const int kk[3] = {2 * i <= nm ? i : i - nm, 2 * j <= nm ? j : j - nm, k};
                    const double k2 = double(kk[0]) * kk[0] + double(kk[1]) * kk[1] + double(kk[2]) * kk[2];
                    const size_t id = (size_t(i) * nm + j) * nz + k;
                    const bool out_of = k2 == 0. || 2 * std::abs(kk[d]) == nm || std::abs(kk[0]) > most || std::abs(kk[1]) > most || kk[2] > most;
                    fk[id] = out_of ? cplx(0.) : cplx(0., kk[d] / k2 / kf * norm) * dk[id];
                }
        fftw_execute(b);
        for (int64_t q = 0; q < np; ++q) cells(q, [&](size_t id, double p) { out[3 * q + d] += p * m[id]; });
    }
    fftw_destroy_plan(a);
    fftw_destroy_plan(b);
    return out;
}

static void forces(int n, int factor, int threads) {
    const int nm = n * factor;
    const double box = 100., cell = box / n;
    const size_t len = 3 * size_t(n) * n * n;
    std::vector<float> s(len);
    std::mt19937 rng(n + factor);
    std::normal_distribution<double> gauss;
    // streams a few spacings wide, a drift of more than a box, and a scatter of its own for each particle
    for (size_t q = 0; q < len / 3; ++q) {
        const double x[3] = {double(q / n / n) / n, double(q / n % n) / n, double(q % n) / n};
        for (int d = 0; d < 3; ++d)
            s[3 * q + d] = float(cell * (4. * std::sin(2. * M_PI * x[(d + 1) % 3] + d) + gauss(rng)) + (d == 1 ? -1.3 : d == 2 ? 2.1 : 0.) * box);
    }
    const double off[3] = {0.31, 0.72, 0.05};
    for (bool cut : {false, true}) {
        std::vector<float> p(len, 1.f), p2(len, 1.f);
        omp_set_num_threads(threads);
        PmForce(n, nm, box).kick(s.data(), p.data(), off, 0.75f, 0.5f, cut);
        omp_set_num_threads(threads == 1 ? 3 : 1);
        PmForce(n, nm, box).kick(s.data(), p2.data(), off, 0.75f, 0.5f, cut);
        const std::vector<double> ref = plain(n, nm, box, s, off, cut);
        double err = 0., sum = 0.;
        for (size_t i = 0; i < len; ++i) err += std::pow((p[i] - 1.) - 1.25 * ref[i], 2), sum += std::pow(1.25 * ref[i], 2);
        char what[200];
        const double rel = std::sqrt(err / sum);
        std::snprintf(what, sizeof what, "%d^3 particles on %d^3 cells%s: the force within %.1e (rms), the same bits on %d and %d threads",
                      n, nm, cut ? ", the lattice's modes" : "", rel, threads, threads == 1 ? 3 : 1);
        check(rel < 3e-6 && p == p2, what);
        // the momenta between the kicks and after them from one force, against a force for each kick
        for (float kb : {0.5f, 0.f}) {
            std::vector<float> one(len), after(len, NAN), two;
            for (size_t i = 0; i < len; ++i) one[i] = float(gauss(rng));
            two = one;
            PmForce(n, nm, box).kick(s.data(), one.data(), off, 0.75f, kb, cut, after.data());
            PmForce again(n, nm, box);
            again.kick(s.data(), two.data(), off, 0.75f, 0.f, cut);
            const bool between = one == two;
            again.kick(s.data(), two.data(), off, kb, 0.f, cut);
            std::snprintf(what, sizeof what, "... the momenta between two kicks and after the second (%g) from one force: the bits of two", kb);
            check(between && after == two, what);
        }
    }
}

int main() {
    double worst = 0.;
    int at = 0;
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 24, 27, 32, 34, 36, 48, 62, 64, 81, 97, 100, 128, 143, 192, 256, 289, 384,
                  506, 512, 768, 1000, 1024, 1125, 1536, 1728, 1820, 1872, 2048}) {
        const double e = line_error(n);
        if (e > worst) worst = e, at = n;
    }
    char what[160];
    std::snprintf(what, sizeof what, "transforms of 44 lengths, 1 to 2048, %d lines at a time: within %.1e (rms, at %d)", BatchFft::W, worst, at);
    check(worst < 3e-7, what);
    bool good = true;
    for (int n = 1; n <= 4096; ++n) {
        const BatchFft fft(n);
        int product = 1;
        for (int r : fft.radices()) {
            product *= r;
            for (int p = 2; r > 16 && p * p <= r; ++p) good &= r % p != 0;
        }
        good &= product == n;
    }
    check(good, "lengths 1 to 4096: every pass is one of the radices to 16 with a kernel, or a larger prime");
    forces(24, 3, 4);
    forces(26, 2, 3);
    forces(33, 1, 1);
    forces(15, 3, 2);
    forces(4, 2, 7);
    forces(6, 1, 2);
    forces(49, 1, 2);   // (49 (1. / 49) < 1: a node at the box's edge must not become cell 49)
    return fails ? 1 : 0;
}
