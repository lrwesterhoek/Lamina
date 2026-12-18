// lamina shear: the velocity shear's magnitude and triaxiality, the numbers plot_shear_triaxial draws (it computed
// them itself before): the three middle slices' maps, and the statistics (mean, spread, 99.5th percentile and largest
// |S|, mean and spread of T) over every cell of the cube (the Python took them from the three middle slices only;
// --stats slices still does). The statistics' smoothing is in Mpc, the void catalogue's (10 cells of a 512^3 grid of
// the box) unless given; the maps' in cells. The traceless symmetric shear S comes from the mean
// flow's five components (PS-DTFE: derived from the velocity grid by FFT as FieldSet.mean_field('shear') does, or the
// grids 'lamina meanfield' or a face-gradient run wrote), else from the stored 9-component gradient (sym(G) - tr/3) or
// 5-component shear. Each component is smoothed with scipy's periodic Gaussian (axis 0, then 1, then 2, each pass
// stored in the grid's precision) at the statistics' and the maps' sigma, but only where the middle slices need it:
// a slab of 2 r + 1 planes around each slice (r = int(4 sigma + 0.5)), the numbers the whole-cube smoothing gives
// there. Per slice cell: |S| (the Frobenius norm, summed as numpy sums the nine squares) and T = (s1 - s2) / (s1 - s3)
// of the eigenvalues s1 >= s2 >= s3 (in double, where numpy took LAPACK's float32 ones: T agrees to ~1e-6 but for
// nearly equal eigenvalues). The whole cube: the five traceless components (for the 9-component gradient sym(G) - tr/3
// is taken per cell first, then smoothed: the same up to rounding), each smoothed over the whole periodic cube, five
// cubes in the grid's precision (20 bytes a cell for float32). One HDF5 table: per sigma and slice the n x n planes,
// the cube's statistics as attributes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid.h"
#include "meanfield.h"
#include "midslices.h"
#include "ndfilter.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "spectral.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "voids.h"

namespace lamina {

namespace {

constexpr const char* kFormat = "lamina-shear-2";

void say(const std::string& s) { std::cerr << s << std::endl; }

using namespace midslices;

// |S| (sqrt of the nine squares summed as numpy's pairwise sum does: eight in a tree, then the ninth) and the
// triaxiality, from the tensor's rows in T
template <class T>
void products(const std::array<T, 9>& S, SymmetricEigen& eig, T& mag, T& tri) {
    T q[9];
    for (int a = 0; a < 9; a++) q[a] = S[size_t(a)] * S[size_t(a)];
    const T sum = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])) + q[8];
    mag = std::sqrt(sum);
    double h[9];
    for (int a = 0; a < 9; a++) h[a] = double(S[size_t(a)]);
    std::array<double, 3> e{};
    std::array<double, 9> v{};
    eig.solve(h, e, v);                                   // ascending
    const T s1 = T(e[2]), s2 = T(e[1]), s3 = T(e[0]);
    const T den = s1 - s3;
    tri = std::fabs(den) > T(1e-12) ? (s1 - s2) / den : T(0);
}

// T of a traceless symmetric tensor from its eigenvalues in closed form (the trigonometric solution of the cubic, in
// double): for the cube, where a solver per cell would cost ~5x as much. Agrees with the solver's T to ~1e-12, to
// ~1e-8 where two eigenvalues nearly coincide (T itself is ill-conditioned there).
template <class T>
T triaxiality_closed(T xx, T xy, T xz, T yy, T yz) {
    const double a = double(xx), b = double(yy), c = -(a + b), d = double(xy), e = double(xz), f = double(yz);
    const double p2 = (a * a + b * b + c * c) + 2.0 * (d * d + e * e + f * f);
    if (!(p2 > 0)) return T(0);
    const double p = std::sqrt(p2 / 6.0);
    // det(S / p) / 2
    const double A = a / p, B = b / p, C = c / p, D = d / p, E = e / p, F = f / p;
    const double r = 0.5 * (A * (B * C - F * F) - D * (D * C - F * E) + E * (D * F - B * E));
    const double phi = std::acos(std::clamp(r, -1.0, 1.0)) / 3.0;
    const double s1 = 2.0 * p * std::cos(phi), s3 = 2.0 * p * std::cos(phi + 2.0943951023931957);  // 2 pi / 3
    const double s2 = -(s1 + s3);
    const T den = T(s1) - T(s3);
    return std::fabs(den) > T(1e-12) ? (T(s1) - T(s2)) / den : T(0);
}

template <class T>
struct Shear {
    const FieldSet& fs;
    std::string source, mode;           // mode: "mean" (derived), "file5", "file9"
    std::string file;                   // the 5- or 9-component file
    int ncomp = 5;
    int bytes = 4;
    float factor = 1.0f;                // u-units -> km/s, applied as FieldSet.load does

    // every component's slabs; with 'cubes' (five n^3 grids), also the traceless components S_xx, S_xy, S_xz, S_yy,
    // S_yz of every cell (from the 9-component gradient: sym(G) - tr/3, unsmoothed). Where the cubes hold the very
    // components the slabs would (the 5-component shear), no slabs: smoothed() cuts each from its cube in turn.
    bool slabs_from_cubes(bool cube) const { return cube && ncomp == 5; }
    std::vector<std::unique_ptr<Slabs<T>>> slabs(int64_t n, int64_t r, std::vector<Grid<T>>* cubes = nullptr) {
        std::vector<std::unique_ptr<Slabs<T>>> out;
        const bool keep = !slabs_from_cubes(cubes != nullptr);
        if (keep)
            for (int c = 0; c < ncomp; c++) out.push_back(std::make_unique<Slabs<T>>(n, r));
        const size_t plane = size_t(n * n);
        auto scale = [&](T* a, size_t count) {
            if (factor == 1.0f) return;
            for (size_t i = 0; i < count; i++) a[i] = T(a[i] * T(factor));
        };
        if (mode == "mean") {
            mean_field_components(fs.field_path("velocity"), n, fs.meta.box_mpc, bytes, "shear",
                                  [&](int c, const void* cube) {
                                      const T* x = static_cast<const T*>(cube);
                                      std::vector<T> pl(plane);
                                      for (int64_t i = 0; i < n; i++) {
                                          std::copy(x + size_t(i) * plane, x + size_t(i + 1) * plane, pl.data());
                                          scale(pl.data(), plane);
                                          if (keep) out[size_t(c)]->take_plane(i, pl.data());
                                          if (cubes)
                                              std::copy(pl.begin(), pl.end(), (*cubes)[size_t(c)].v.begin() +
                                                                                  long(size_t(i) * plane));
                                      }
                                  });
            return out;
        }
        FILE* f = std::fopen(file.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + file);
        std::vector<T> buf(plane * size_t(ncomp));
        std::vector<std::vector<T>> pl(static_cast<size_t>(ncomp), std::vector<T>(plane));
        for (int64_t i = 0; i < n; i++) {
            if (std::fread(buf.data(), sizeof(T), buf.size(), f) != buf.size()) {
                std::fclose(f);
                throw std::runtime_error("cannot read " + file + " (shorter than " + std::to_string(n) + "^3 x " +
                                         std::to_string(ncomp) + ")");
            }
            for (int c = 0; c < ncomp; c++) {
                T* a = pl[size_t(c)].data();
                for (size_t q = 0; q < plane; q++) a[q] = buf[q * size_t(ncomp) + size_t(c)];
                scale(a, plane);
                if (keep) out[size_t(c)]->take_plane(i, a);
            }
            if (!cubes) continue;
            const size_t at = size_t(i) * plane;
            if (ncomp == 5) {
                for (int c = 0; c < 5; c++)
                    std::copy(pl[size_t(c)].begin(), pl[size_t(c)].end(), (*cubes)[size_t(c)].v.begin() + long(at));
                continue;
            }
            for (size_t q = 0; q < plane; q++) {          // S = 0.5 (G + G^T), less a third of its trace
                T G[9];
                for (int c = 0; c < 9; c++) G[c] = pl[size_t(c)][q];
                const T xx = G[0], yy = G[4], zz = G[8];
                const T tr = ((xx + yy) + zz) / T(3.0);
                (*cubes)[0].v[at + q] = xx - tr;
                (*cubes)[1].v[at + q] = T(0.5) * (G[1] + G[3]);
                (*cubes)[2].v[at + q] = T(0.5) * (G[2] + G[6]);
                (*cubes)[3].v[at + q] = yy - tr;
                (*cubes)[4].v[at + q] = T(0.5) * (G[5] + G[7]);
            }
        }
        std::fclose(f);
        return out;
    }

    // the three middle slices of every component smoothed at each sigma: out[k][c]. From the slabs, else (no slabs)
    // from the unsmoothed cubes, one component's slabs at a time (the same values as the slabs held)
    std::vector<std::vector<std::array<std::vector<T>, 3>>> smoothed(const std::vector<std::unique_ptr<Slabs<T>>>& sl,
                                                                     const std::vector<Grid<T>>* cubes, int64_t n,
                                                                     int64_t r, const std::vector<double>& sigmas) {
        std::vector<std::vector<std::array<std::vector<T>, 3>>> out(sigmas.size());
        for (int c = 0; c < ncomp; c++) {
            std::unique_ptr<Slabs<T>> own;
            const Slabs<T>* s = nullptr;
            if (!sl.empty()) {
                s = sl[size_t(c)].get();
            } else {
                own = std::make_unique<Slabs<T>>(n, r);
                const T* x = (*cubes)[size_t(c)].v.data();
                const size_t plane = size_t(n * n);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < n; i++) own->take_plane(i, x + size_t(i) * plane);   // each i its own slots
                s = own.get();
            }
            for (size_t k = 0; k < sigmas.size(); k++) out[k].push_back(smoothed_slices(*s, sigmas[k]));
        }
        return out;
    }

    // magnitude and triaxiality of the three slices from the components' smoothed slices (one sigma's)
    void planes(const std::vector<std::array<std::vector<T>, 3>>& comp, int64_t n,
                std::array<std::vector<float>, 3>& mag, std::array<std::vector<float>, 3>& tri,
                std::array<std::vector<double>, 3>& mag64, std::array<std::vector<double>, 3>& tri64) {
        for (int d = 0; d < 3; d++) {
            const size_t cells = size_t(n * n);
            std::vector<T> M(cells), Tr(cells);
#pragma omp parallel
            {
                SymmetricEigen eig(3);
#pragma omp for schedule(static)
                for (int64_t ii = 0; ii < int64_t(cells); ii++) {
                    const size_t i = size_t(ii);
                    std::array<T, 9> S{};
                    if (ncomp == 5) {         // Sxx Sxy Sxz Syy Syz, Szz = -(Sxx + Syy)
                        const T xx = comp[0][size_t(d)][i], xy = comp[1][size_t(d)][i], xz = comp[2][size_t(d)][i],
                                yy = comp[3][size_t(d)][i], yz = comp[4][size_t(d)][i];
                        const T zz = -(xx + yy);
                        S = {xx, xy, xz, xy, yy, yz, xz, yz, zz};
                    } else {                  // S = 0.5 (G + G^T), less a third of its trace on the diagonal
                        T G[9];
                        for (int c = 0; c < 9; c++) G[c] = comp[size_t(c)][size_t(d)][i];
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) S[size_t(a * 3 + b)] = T(0.5) * (G[a * 3 + b] + G[b * 3 + a]);
                        const T tr = ((S[0] + S[4]) + S[8]) / T(3.0);
                        S[0] -= tr, S[4] -= tr, S[8] -= tr;
                    }
                    products(S, eig, M[i], Tr[i]);
                }
            }
            if (sizeof(T) == 4) {
                mag[size_t(d)].assign(M.begin(), M.end());
                tri[size_t(d)].assign(Tr.begin(), Tr.end());
            } else {
                mag64[size_t(d)].assign(M.begin(), M.end());
                tri64[size_t(d)].assign(Tr.begin(), Tr.end());
            }
        }
    }
};

// The statistics of |S| and T over every cell of the cube.
struct CubeStats {
    double mean_mag = 0, std_mag = 0, p995_mag = 0, max_mag = 0, mean_tri = 0, std_tri = 0;
    int64_t cells = 0;
};

// The five components smoothed over the whole periodic cube at sigma (scipy's gaussian_filter, mode 'wrap'), then
// per cell |S| (as on the slices) and T (triaxiality_closed); the cubes are used up (|S| and T are left in the first two). Sums
// in double, plane by plane, then over the planes (the same numbers for any thread count); std as numpy's (ddof 0);
// the percentile by numpy's linear rule.
template <class T>
CubeStats cube_stats(std::vector<Grid<T>>& c, double sigma, int64_t n) {
    for (auto& g : c) gaussian_filter(g, sigma, Edge::wrap);
    const size_t plane = size_t(n * n), cells = c[0].v.size();
#pragma omp parallel for schedule(static)
    for (int64_t ii = 0; ii < int64_t(cells); ii++) {
        const size_t i = size_t(ii);
        const T xx = c[0].v[i], xy = c[1].v[i], xz = c[2].v[i], yy = c[3].v[i], yz = c[4].v[i];
        const T zz = -(xx + yy);
        const T q[9] = {xx * xx, xy * xy, xz * xz, xy * xy, yy * yy, yz * yz, xz * xz, yz * yz, zz * zz};
        const T sum = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])) + q[8];   // as products()
        c[0].v[i] = std::sqrt(sum);
        c[1].v[i] = triaxiality_closed(xx, xy, xz, yy, yz);
    }
    for (size_t k = 2; k < c.size(); k++) std::vector<T>().swap(c[k].v);
    const std::vector<T>&M = c[0].v, &Tr = c[1].v;
    std::vector<double> sm(static_cast<size_t>(n)), st(static_cast<size_t>(n)),
        mx(static_cast<size_t>(n), -std::numeric_limits<double>::infinity());
    auto sum_planes = [&](const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x;
        return s;
    };
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        double a = 0, b = 0, m = -std::numeric_limits<double>::infinity();
        for (size_t q = size_t(i) * plane; q < size_t(i + 1) * plane; q++) {
            a += double(M[q]);
            b += double(Tr[q]);
            m = std::max(m, double(M[q]));
        }
        sm[size_t(i)] = a, st[size_t(i)] = b, mx[size_t(i)] = m;
    }
    CubeStats out;
    out.cells = int64_t(cells);
    out.mean_mag = sum_planes(sm) / double(cells);
    out.mean_tri = sum_planes(st) / double(cells);
    out.max_mag = *std::max_element(mx.begin(), mx.end());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        double a = 0, b = 0;
        for (size_t q = size_t(i) * plane; q < size_t(i + 1) * plane; q++) {
            const double u = double(M[q]) - out.mean_mag, w = double(Tr[q]) - out.mean_tri;
            a += u * u;
            b += w * w;
        }
        sm[size_t(i)] = a, st[size_t(i)] = b;
    }
    out.std_mag = std::sqrt(sum_planes(sm) / double(cells));
    out.std_tri = std::sqrt(sum_planes(st) / double(cells));
    std::vector<T>().swap(c[1].v);
    // numpy's percentile (linear): between the order statistics floor(q) and floor(q) + 1, q = 0.995 (cells - 1)
    std::vector<T>& v = c[0].v;
    const double q = 0.995 * double(cells - 1);
    const size_t lo = size_t(std::floor(q));
    const double frac = q - double(lo);
    std::nth_element(v.begin(), v.begin() + long(lo), v.end());
    const double a = double(v[lo]);
    const double b = lo + 1 < cells ? double(*std::min_element(v.begin() + long(lo) + 1, v.end())) : a;
    out.p995_mag = frac >= 0.5 ? b - (b - a) * (1.0 - frac) : a + (b - a) * frac;
    std::vector<T>().swap(v);
    return out;
}

template <class T>
void write_table(const std::string& out, const FieldSet& fs, Shear<T>& sh, int64_t n, const std::vector<double>& sigmas,
                 bool raw, const std::string& snapdir, bool cube, double sigma_stats_mpc) {
    const int64_t r = std::max(radius_of(sigmas[0]), radius_of(sigmas.back()));
    std::vector<Grid<T>> cubes;
    if (cube)
        for (int k = 0; k < 5; k++) cubes.emplace_back(3, n, n, n);
    auto sl = sh.slabs(n, r, cube ? &cubes : nullptr);
    const auto comp = sh.smoothed(sl, cube ? &cubes : nullptr, n, r, sigmas);
    sl.clear();
    TableWriter t(out);
    const char* names[2] = {"stats", "maps"};
    for (size_t k = 0; k < sigmas.size(); k++) {
        std::array<std::vector<float>, 3> mag, tri;
        std::array<std::vector<double>, 3> mag64, tri64;
        sh.planes(comp[k], n, mag, tri, mag64, tri64);
        if (k == 0) {
            // the three middle slices alone (what the Python reported before the whole-cube numbers), in doubles
            std::vector<double> m, w;
            for (int d = 0; d < 3; d++) {
                if (sizeof(T) == 4) {
                    m.insert(m.end(), mag[size_t(d)].begin(), mag[size_t(d)].end());
                    w.insert(w.end(), tri[size_t(d)].begin(), tri[size_t(d)].end());
                } else {
                    m.insert(m.end(), mag64[size_t(d)].begin(), mag64[size_t(d)].end());
                    w.insert(w.end(), tri64[size_t(d)].begin(), tri64[size_t(d)].end());
                }
            }
            t.attr("slice_cells", int64_t(m.size()));
            t.attr("slice_mean_magnitude", np_mean(m.data(), int64_t(m.size())));
            t.attr("slice_std_magnitude", np_std(m, 0));
            t.attr("slice_max_magnitude", m.empty() ? std::nan("") : *std::max_element(m.begin(), m.end()));
            t.attr("slice_mean_triaxiality", np_mean(w.data(), int64_t(w.size())));
            t.attr("slice_std_triaxiality", np_std(w, 0));
            t.attr("slice_p995_magnitude", np_percentile(std::move(m), 99.5));
        }
        for (int d = 0; d < 3; d++) {
            const std::string base = std::string(names[k]) + "_" + std::to_string(d);
            if (sizeof(T) == 4) {
                t.f32(base + "_magnitude", mag[size_t(d)], {hsize_t(n), hsize_t(n)});
                t.f32(base + "_triaxiality", tri[size_t(d)], {hsize_t(n), hsize_t(n)});
            } else {
                t.f64(base + "_magnitude", mag64[size_t(d)], {hsize_t(n), hsize_t(n)});
                t.f64(base + "_triaxiality", tri64[size_t(d)], {hsize_t(n), hsize_t(n)});
            }
        }
    }
    CubeStats cs;
    if (cube) {
        cs = cube_stats(cubes, sigmas[0], n);
        cubes.clear();
    }
    t.attr("format", kFormat);
    t.attr("snapdir", snapdir);
    t.attr("method", fs.method);
    t.attr("prefix", fs.prefix);
    t.attr("averaged", int64_t(!raw));
    t.attr("source", sh.source);
    t.attr("stats_over", cube ? "cube" : "slices");
    if (cube) {                       // over every cell of the cube at the statistics' sigma
        t.attr("cube_cells", cs.cells);
        t.attr("cube_mean_magnitude", cs.mean_mag);
        t.attr("cube_std_magnitude", cs.std_mag);
        t.attr("cube_p995_magnitude", cs.p995_mag);
        t.attr("cube_max_magnitude", cs.max_mag);
        t.attr("cube_mean_triaxiality", cs.mean_tri);
        t.attr("cube_std_triaxiality", cs.std_tri);
    }
    t.attr("sigma_stats", sigmas[0]);
    t.attr("sigma_stats_mpc", sigma_stats_mpc);
    t.attr("sigma_maps", sigmas.back());
    t.attr("maps_are_stats", int64_t(sigmas.size() == 1));
    t.attr("n_grid", n);
    t.attr("grid_bytes", int64_t(sizeof(T)));
    t.attr("box_mpc", fs.meta.box_mpc);
    t.attr("redshift", fs.meta.redshift);
    t.close();
}

}  // namespace

int run_shear(int argc, char** argv) {
    std::string snapdir, out, method = "auto", prefix, gradient = "mean-field";
    double sigma_stats = 0.0, sigma_stats_mpc = 0.0, sigma_maps = 1.0;
    int64_t sigma_grid = 0;
    std::string stats = "cube";
    int threads = 0;
    bool raw = false;
    po::options_description opts(
        "lamina shear <snapshot dir> -o <table.h5> [options]\n\n"
        "The velocity shear's magnitude and triaxiality (plot_shear_triaxial): the three middle slices smoothed at the "
        "statistics' and the maps' sigma, and the statistics over every cell of the cube.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("sigma-stats-mpc", po::value(&sigma_stats_mpc),
         "the statistics' Gaussian sigma in Mpc (default: the void catalogue's, 10 cells of a 512^3 grid of the box)")
        ("sigma-stats", po::value(&sigma_stats), "the statistics' sigma in cells of this grid instead (0: none)")
        ("sigma-stats-grid", po::value(&sigma_grid),
         "with --sigma-stats: the cells are those of an N^3 grid of the box (sigma = cells x box / N Mpc)")
        ("sigma-maps", po::value(&sigma_maps), "the maps' sigma in cells (default 1)")
        ("stats", po::value(&stats),
         "cube (default: over every cell; five n^3 component grids in memory) or slices (the three middle slices only, "
         "as the Python did)")
        ("ps-gradient", po::value(&gradient), "PS-DTFE: mean-field (default: the mean flow's shear) or stored")
        ("estimator", po::value(&method), "auto (default), ps or dtfe")
        ("prefix", po::value(&prefix), "the grids' prefix (default: the estimator's)")
        ("raw", po::bool_switch(&raw), "the unaveraged grids")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&snapdir));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("shear", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (snapdir.empty() || out.empty())
        return say("lamina shear: give the snapshot folder and -o <table.h5> ('lamina shear --help')"), 2;
    if (gradient != "mean-field" && gradient != "stored") return say("lamina shear: --ps-gradient is mean-field or stored"), 2;
    if (!std::isfinite(sigma_stats) || !std::isfinite(sigma_maps) || !std::isfinite(sigma_stats_mpc))
        return say("lamina shear: the sigmas are numbers"), 2;
    if (vm.count("sigma-stats") && vm.count("sigma-stats-mpc"))
        return say("lamina shear: give --sigma-stats or --sigma-stats-mpc, not both"), 2;
    if (vm.count("sigma-stats-mpc") && !(sigma_stats_mpc > 0))
        return say("lamina shear: --sigma-stats-mpc must be positive (--sigma-stats 0: no smoothing)"), 2;
    if (vm.count("sigma-stats-grid") && (!vm.count("sigma-stats") || sigma_grid <= 0))
        return say("lamina shear: --sigma-stats-grid is a positive grid size and goes with --sigma-stats"), 2;
    if (stats != "cube" && stats != "slices") return say("lamina shear: --stats is cube or slices"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    try {
        const FieldSet fs(snapdir, method, !raw, prefix);
        const int64_t n = fs.grid_n();
        // compute_snapshot_slices' choice of the tensor
        std::string mode, file, source, field;
        int ncomp = 5;
        if (gradient == "mean-field" && fs.method == "ps") {
            if (fs.face_gradient()) {                     // the face run's own grids are the mean flow's
                if (!fs.has("shear")) throw std::runtime_error("no velocity grid to derive the mean-field shear from");
                mode = "file5", file = fs.field_path("shear"), field = "shear";
            } else {
                if (!fs.has("velocity")) throw std::runtime_error("no velocity grid to derive the mean-field shear from");
                const auto written = mean_field_files(fs.field_path("velocity"), fs.meta.box_mpc);
                if (written.count("shear")) mode = "file5", file = written.at("shear"), field = "velocity";
                else mode = "mean", field = "velocity";
            }
            source = "5-component shear, mean field (FFT of the PS velocity grid)";
        } else if (fs.has("gradient")) {
            mode = "file9", file = fs.field_path("gradient"), field = "gradient", ncomp = 9;
            source = "9-component gradient";
        } else if (fs.has("shear")) {
            mode = "file5", file = fs.field_path("shear"), field = "shear";
            source = "5-component shear";
        } else {
            throw std::runtime_error("no velocity shear/gradient fields found");
        }
        const int bytes = fs.dtype_bytes(field);
        if (mode != "mean") {
            const auto [gn, item] = grid_shape_of(file, ncomp);
            if (gn != n) throw std::runtime_error(file + ": not an " + std::to_string(n) + "^3 x " + std::to_string(ncomp) + " grid");
            (void)item;
        }
        fftw_threads(omp_get_max_threads());
        // the statistics' sigma: in cells as given, else from Mpc (the catalogue's rule: rounded to 9 digits)
        const double cell = fs.meta.box_mpc / double(n);
        if (sigma_grid > 0 && sigma_stats > 0) {      // plot_shear_triaxial's rule without a configured simulation
            sigma_stats_mpc = sigma_stats * fs.meta.box_mpc / double(sigma_grid);
            sigma_stats = py_round(sigma_stats_mpc / cell, 9);
        } else if (!vm.count("sigma-stats")) {
            if (!vm.count("sigma-stats-mpc")) sigma_stats_mpc = 10.0 * (fs.meta.box_mpc / 512.0);
            sigma_stats = py_round(sigma_stats_mpc / cell, 9);
        } else {
            sigma_stats_mpc = sigma_stats * cell;
        }
        const bool cube = stats == "cube";
        if (cube) {
            // the five cubes and the slabs held beside them (one component's for the 5-component shear, nine of the
            // 9-component gradient)
            const double slab = 3.0 * double(2 * radius_of(std::max(sigma_stats, sigma_maps)) + 1) * double(n) *
                                double(n) * double(bytes);
            const double need = 5.0 * double(n) * double(n) * double(n) * double(bytes) + (ncomp == 5 ? 1 : 9) * slab;
            const double avail = available_memory_bytes();
            if (avail > 0 && need > 0.9 * avail)
                throw std::runtime_error("the whole-cube statistics need " + fmt_g(need / 1e9, 3) + " GB for the five "
                                         "components, " + fmt_g(avail / 1e9, 3) + " GB is free (--stats slices: the "
                                         "three middle slices only)");
        }
        std::vector<double> sigmas{sigma_stats};
        if (sigma_maps != sigma_stats) sigmas.push_back(sigma_maps);
        say("lamina shear: " + fs.root() + ": " + std::to_string(n) + "^3 cells, " + source + "; statistics over the " +
            (cube ? "whole cube" : "three middle slices") + " at sigma " + fmt_g(sigma_stats_mpc, 6) + " Mpc (" +
            fmt_g(sigma_stats, 6) + " cells)");
        if (bytes == 8) {
            Shear<double> sh{fs, source, mode, file, ncomp, 8, fs.scale_factor32("shear")};
            write_table(out, fs, sh, n, sigmas, raw, snapdir, cube, sigma_stats_mpc);
        } else {
            Shear<float> sh{fs, source, mode, file, ncomp, 4, fs.scale_factor32("shear")};
            write_table(out, fs, sh, n, sigmas, raw, snapdir, cube, sigma_stats_mpc);
        }
    } catch (const std::exception& e) {
        say(std::string("lamina shear: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
