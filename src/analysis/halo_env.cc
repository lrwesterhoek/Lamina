#include "halo_env.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <gsl/gsl_eigen.h>
#include <gsl/gsl_matrix.h>
#include <omp.h>

#include "point_env.h"
#include "shells.h"
#include "spectral.h"
#include "void_stats.h"

namespace lamina {

namespace fs = std::filesystem;

const char* const kWebNames[4] = {"void", "sheet", "filament", "knot"};

SnapshotOf snapshot_of(const OutputInput& in, const std::string& who) {
    SnapshotOf s;
    s.snapdir = fs::path(in.root).parent_path();
    s.snap_s = in.snap;
    const std::string dn = s.snapdir.filename().generic_string();
    if (s.snap_s.empty() && dn.rfind("snapdir_", 0) == 0) s.snap_s = dn.substr(8);
    const bool digits = !s.snap_s.empty() && std::all_of(s.snap_s.begin(), s.snap_s.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (!digits) throw std::runtime_error(who + ": " + in.root + ": no snapshot number (a snapdir_NNN folder of a simulation)");
    s.snap = std::stoll(s.snap_s);
    s.sim_root = s.snapdir.parent_path();
    return s;
}

HaloCellList::HaloCellList(const std::vector<std::array<double, 3>>& p, const std::vector<size_t>& use, double box, int64_t nc)
    : p_(p), box_(box), nc_(std::max<int64_t>(1, nc)), cs_(box / double(std::max<int64_t>(1, nc))) {
    const size_t ncell = size_t(nc_ * nc_ * nc_);
    start_.assign(ncell + 1, 0);
    std::vector<size_t> cell(use.size());
    for (size_t q = 0; q < use.size(); q++) {
        cell[q] = cell_of(p_[use[q]]);
        start_[cell[q] + 1]++;
    }
    for (size_t c = 0; c < ncell; c++) start_[c + 1] += start_[c];
    items_.resize(use.size());
    std::vector<size_t> fill(start_.begin(), start_.end() - 1);
    for (size_t q = 0; q < use.size(); q++) items_[fill[cell[q]]++] = use[q];
}

size_t HaloCellList::cell_of(const std::array<double, 3>& x) const {
    int64_t c[3];
    for (int a = 0; a < 3; a++) c[a] = std::clamp<int64_t>(int64_t(std::floor(x[size_t(a)] / cs_)), 0, nc_ - 1);
    return size_t((c[0] * nc_ + c[1]) * nc_ + c[2]);
}

VoidSpheres void_spheres(const VoidCatalogue& cat, double box, const std::string& sample, const std::string& radius,
                         const std::string& definition, bool keep_overlaps, double x_out) {
    VoidSpheres v;
    const size_t ncat = cat.size();
    const int64_t n_cat = cat.frame.n;
    std::vector<uint8_t> sel(ncat);
    for (size_t i = 0; i < ncat; i++) sel[i] = cat.well_resolved[i] && (sample != "deep" || cat.deep[i]);
    const std::vector<double> r_all = radius == "r_v" ? r_v_mpc_of(cat, definition) : r_eff_mpc_of(cat);
    int64_t n_with = 0;
    for (size_t i = 0; i < ncat; i++) {
        v.n_sample += sel[i];
        sel[i] = sel[i] && std::isfinite(r_all[i]) && r_all[i] > 0;
        n_with += sel[i];
    }
    v.n_no_radius = v.n_sample - n_with;
    if (!keep_overlaps) sel = distinct_mask(cat, sel);
    int64_t n_sel = 0;
    for (size_t i = 0; i < ncat; i++) {
        if (!sel[i]) continue;
        n_sel++;
        if (x_out * r_all[i] > 0.5 * box) {
            v.n_wrap++;
            continue;
        }
        v.rows.push_back(i);
        std::array<double, 3> c;
        for (int a = 0; a < 3; a++) c[size_t(a)] = (double(cat.coords[i][size_t(a)]) + 0.5) / double(n_cat) * box;
        v.centre.push_back(c);
        v.r.push_back(r_all[i]);
    }
    v.n_overlapping = n_with - n_sel;
    return v;
}

void nearest_voids(const VoidSpheres& v, const std::vector<std::array<double, 3>>& pos, double box,
                   std::vector<int64_t>& index, std::vector<double>& x) {
    const size_t n = pos.size(), nv = v.rows.size();
    index.assign(n, -1);
    x.assign(n, std::numeric_limits<double>::quiet_NaN());
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < n; q++) {
        double best = INFINITY;
        int64_t at = -1;
        for (size_t t = 0; t < nv; t++) {
            const double dx = min_image(pos[q][0] - v.centre[t][0], box), dy = min_image(pos[q][1] - v.centre[t][1], box),
                         dz = min_image(pos[q][2] - v.centre[t][2], box);
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz) / v.r[t];
            if (r < best) {
                best = r;
                at = int64_t(t);
            }
        }
        if (at >= 0) {
            index[q] = at;
            x[q] = best;
        }
    }
}

void sym3_eigen(const double* h, double ev[3], double vec[3][3]) {
    double a[9] = {h[0], h[1], h[2], h[1], h[3], h[4], h[2], h[4], h[5]};
    bool finite = true;
    for (double q : a) finite = finite && std::isfinite(q);
    if (!finite) {
        for (int k = 0; k < 3; k++) {
            ev[k] = std::nan("");
            for (int c = 0; c < 3; c++) vec[k][c] = std::nan("");
        }
        return;
    }
    gsl_matrix_view m = gsl_matrix_view_array(a, 3, 3);
    gsl_vector* eval = gsl_vector_alloc(3);
    gsl_matrix* evec = gsl_matrix_alloc(3, 3);
    gsl_eigen_symmv_workspace* w = gsl_eigen_symmv_alloc(3);
    gsl_eigen_symmv(&m.matrix, eval, evec, w);
    gsl_eigen_symmv_sort(eval, evec, GSL_EIGEN_SORT_VAL_DESC);
    for (int k = 0; k < 3; k++) {
        ev[k] = gsl_vector_get(eval, size_t(k));
        int big = 0;
        for (int c = 0; c < 3; c++) {
            vec[k][c] = gsl_matrix_get(evec, size_t(c), size_t(k));
            if (std::fabs(vec[k][c]) > std::fabs(vec[k][big])) big = c;
        }
        if (vec[k][big] < 0)
            for (int c = 0; c < 3; c++) vec[k][c] = -vec[k][c];
    }
    gsl_eigen_symmv_free(w);
    gsl_matrix_free(evec);
    gsl_vector_free(eval);
}

double abs_cos(const double* v, const double* w) {
    double vv = 0, ww = 0, vw = 0;
    for (int a = 0; a < 3; a++) {
        vv += v[a] * v[a];
        ww += w[a] * w[a];
        vw += v[a] * w[a];
    }
    const double n = std::sqrt(vv) * std::sqrt(ww);
    return n > 0 && std::isfinite(n) ? std::min(1.0, std::fabs(vw / n)) : std::nan("");
}

int web_class(const double* ev, double lambda_th) {
    if (!std::isfinite(ev[0]) || !std::isfinite(ev[1]) || !std::isfinite(ev[2])) return -1;
    return int(ev[0] > lambda_th) + int(ev[1] > lambda_th) + int(ev[2] > lambda_th);
}

namespace {

Cell cell_of(const std::array<double, 3>& p, double box, int64_t n) {
    Cell c;
    for (int a = 0; a < 3; a++) {
        double f = std::fmod(p[size_t(a)] / box, 1.0);
        if (f < 0) f += 1.0;
        c[size_t(a)] = std::min<int64_t>(n - 1, int64_t(f * double(n)));
    }
    return c;
}

// A grid for sample_periodic that takes down the cells it reads, or gives them the values found for them since.
struct AskedCells {
    int dim = 3;
    int64_t n = 0;
    std::vector<Cell>* asked = nullptr;
    const float* values = nullptr;
    int64_t extent(int) const { return n; }
    double operator()(int64_t x, int64_t y, int64_t z) const {
        if (!asked) return double(*next++);
        asked->push_back({x, y, z});
        return 0.0;
    }
    mutable const float* next = values;
};
std::vector<double> trilinear(const std::vector<std::array<double, 3>>& pos_mpc, double box_mpc, const AskedCells& g) {
    std::vector<double> out(pos_mpc.size());
    for (size_t i = 0; i < pos_mpc.size(); i++) {
        double f[3];
        for (int a = 0; a < 3; a++) f[a] = pos_mpc[i][size_t(a)] / box_mpc;
        out[i] = sample_periodic(g, f);
    }
    return out;
}

TidalFrame eigen_frames(const std::vector<double>& h) {
    const size_t n = h.size() / 6;
    TidalFrame t;
    t.ev.resize(n * 3);
    t.evec.resize(n * 9);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        double ev[3], vec[3][3];
        sym3_eigen(&h[i * 6], ev, vec);
        for (int k = 0; k < 3; k++) {
            t.ev[i * 3 + size_t(k)] = ev[k];
            for (int a = 0; a < 3; a++) t.evec[(i * 3 + size_t(k)) * 3 + size_t(a)] = vec[k][a];
        }
    }
    return t;
}

// the tidal tensor (00, 01, 02, 11, 12, 22) by the whole grid's transform: a filter that reaches the smallest scales
std::vector<double> tidal_by_transform(Grid<float>& density, double box_mpc, double smooth_mpc, const std::vector<Cell>& cells) {
    for (float& v : density.v) v -= 1.0f;            // the contrast
    SpectrumD s(density, box_mpc / double(density.n0));
    density.release();
    const double s2 = smooth_mpc * smooth_mpc;
    // phi_k = -W(k) delta_k / k^2 (k = 0: 0), so that d_a d_b phi = IFT[k_a k_b / k^2 W delta]
    s.apply([&](double k0, double k1, double k2) {
        const double k2s = k0 * k0 + k1 * k1 + k2 * k2;
        return k2s > 0 ? -std::exp(-0.5 * k2s * s2) / k2s : 0.0;
    });
    return s.hessian_at(cells);
}

}  // namespace

DensityEnvironment density_environment(const OutputInput& in, int k, double box_mpc, const std::vector<double>& smooth_mpc,
                                       double tidal_mpc, const std::vector<std::array<double, 3>>& pos_mpc) {
    if (in.dim != 3) throw std::runtime_error("the environment of a density needs a cubic 3D grid");
    const int64_t n = in.n / k;
    const bool transform = tidal_mpc > 0 && !tidal_modes_fit(n, box_mpc, tidal_mpc);
    const double low = transform ? 0.0 : tidal_mpc;  // the radius taken from the low modes
    std::vector<Cell> cells(pos_mpc.size()), corners;
    for (size_t i = 0; i < pos_mpc.size(); i++) cells[i] = cell_of(pos_mpc[i], box_mpc, n);
    if (!smooth_mpc.empty()) trilinear(pos_mpc, box_mpc, AskedCells{3, n, &corners});
    CellEnvironment ce;
    Grid<float> den;
    if (k > 1 || in.kind != "grids" || transform) den = read_density(in, k);
    if (den.size()) {
        if (low > 0 || !smooth_mpc.empty()) ce = environment_at(planes_of(den), box_mpc, smooth_mpc, corners, low, cells);
    } else {
        DensityPlanes planes(in);
        const GridPlanes g{planes.n(), [&](int64_t i, float* buf) {
            planes.read(i, buf);
            return static_cast<const float*>(buf);
        }};
        do ce = environment_at(g, box_mpc, smooth_mpc, corners, low, cells);
        while (!planes.settled());
    }
    DensityEnvironment out;
    for (const std::vector<float>& v : ce.smooth) out.smooth.push_back(trilinear(pos_mpc, box_mpc, AskedCells{3, n, nullptr, v.data()}));
    if (tidal_mpc > 0) out.tidal = eigen_frames(transform ? tidal_by_transform(den, box_mpc, tidal_mpc, cells) : ce.tidal);
    return out;
}

namespace {

constexpr int64_t kBlocks = 64;              // the sums' blocks of particles
constexpr int kSide = 8;                     // blocks summed side by side

// The offsets of the particles with lo <= |x|^2 < hi, by block in their order: eight blocks side by side, x[24 i + 8 a +
// l] the component a of the i-th such particle of block l of eight, the shorter blocks filled up with zeros (a particle at
// the centre is in no region).
struct SideBySide {
    double lo = 0, hi = -1;
    std::vector<double> x[kBlocks / kSide];
    size_t len[kBlocks / kSide] = {};

    void take(const HaloOffsets& p, double from, double below) {
        lo = from, hi = below;
        const size_t n = p.size(), per = (n + size_t(kBlocks) - 1) / size_t(kBlocks);
        std::vector<uint32_t> in(per);
        for (size_t g = 0; g < size_t(kBlocks / kSide); g++) {
            std::vector<double>& v = x[g];
            v.clear();
            len[g] = 0;
            for (size_t l = 0; l < size_t(kSide); l++) {
                const size_t i0 = std::min(n, (g * size_t(kSide) + l) * per), i1 = std::min(n, i0 + per);
                size_t m = 0;
                for (size_t i = i0; i < i1; i++) {
                    in[m] = uint32_t(i - i0);
                    m += size_t(int(p.r2[i] >= lo) & int(p.r2[i] < hi));
                }
                if (m > len[g]) {
                    len[g] = m;
                    if (v.size() < m * 3 * size_t(kSide)) v.resize(m * 3 * size_t(kSide), 0.0);
                }
                for (size_t q = 0; q < m; q++)
                    for (size_t a = 0; a < 3; a++) v[(3 * q + a) * size_t(kSide) + l] = p.d[3 * (i0 + in[q]) + a];
            }
        }
    }
};

// The sums over the particles of a region (r2_lo <= r_ell^2 < r2_hi) of w x_a x_b (00, 01, 02, 11, 12, 22) and of 1.
template <bool Reduced>
std::array<double, 7> shape_sums(const SideBySide& s, const double E[3][3], double iq2, double is2, double a2, double r2_lo,
                                 double r2_hi) {
    std::array<double, 7> tot{};
    const double e00 = E[0][0], e01 = E[0][1], e02 = E[0][2], e10 = E[1][0], e11 = E[1][1], e12 = E[1][2], e20 = E[2][0],
                 e21 = E[2][1], e22 = E[2][2];
    for (int g = 0; g < kBlocks / kSide; g++) {
        double acc[7][kSide] = {};
        const double* x = s.x[g].data();
        for (size_t i = 0; i < s.len[g]; i++, x += 3 * kSide) {
#pragma omp simd
            for (int l = 0; l < kSide; l++) {
                const double x0 = x[l], x1 = x[kSide + l], x2 = x[2 * kSide + l];
                const double p0 = e00 * x0 + e01 * x1 + e02 * x2, p1 = e10 * x0 + e11 * x1 + e12 * x2,
                             p2 = e20 * x0 + e21 * x1 + e22 * x2;
                const double r2 = p0 * p0 + p1 * p1 * iq2 + p2 * p2 * is2;
                const bool in = (r2 < r2_hi) & (r2 >= r2_lo) & (r2 > 0);
                const double w = Reduced ? a2 / r2 : 1.0;    // reduced: 1 / (r_ell / a)^2
                const double w0 = w * x0, w1 = w * x1, w2 = w * x2;
                acc[0][l] += in ? w0 * x0 : 0.0;
                acc[1][l] += in ? w0 * x1 : 0.0;
                acc[2][l] += in ? w0 * x2 : 0.0;
                acc[3][l] += in ? w1 * x1 : 0.0;
                acc[4][l] += in ? w1 * x2 : 0.0;
                acc[5][l] += in ? w2 * x2 : 0.0;
                acc[6][l] += in ? 1.0 : 0.0;
            }
        }
        for (int l = 0; l < kSide; l++)
            for (int k = 0; k < 7; k++) tot[size_t(k)] += acc[k][l];
    }
    return tot;
}

}  // namespace

IterShape iterative_shape(const HaloOffsets& p, double r0, const ShapeSpec& spec) {
    IterShape out;
    const int64_t min_particles = spec.min_particles;
    if (!(r0 > 0) || !std::isfinite(r0) || int64_t(p.size()) < min_particles) return out;
    double q = 1, s = 1, a_major = r0;
    double E[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    // the shell's bounds in r_ell / a (the major semi-axis stays r0)
    const double lo2 = spec.shell ? std::pow(10.0, -spec.shell_dex) : 0.0, hi2 = spec.shell ? std::pow(10.0, spec.shell_dex) : 1.0;
    const bool grows = !spec.shell && spec.keep_volume;
    SideBySide near;
    for (int it = 1; it <= spec.max_iter; it++) {
        const double a2 = a_major * a_major, iq2 = 1.0 / (q * q), is2 = 1.0 / (s * s);
        const double r2_lo = lo2 * a2, r2_hi = hi2 * a2;
        // |x| <= r_ell <= |x| / s, taken with room for rounding, and for the next passes' s and a
        const double from = r2_lo * s * s * (1 - 1e-9), below = r2_hi * (1 + 1e-9);
        if (!(near.lo <= from) || !(near.hi >= below)) near.take(p, 0.5 * from, grows ? 1.5 * below : below);
        const std::array<double, 7> tot = spec.reduced ? shape_sums<true>(near, E, iq2, is2, a2, r2_lo, r2_hi)
                                                       : shape_sums<false>(near, E, iq2, is2, a2, r2_lo, r2_hi);
        out.iterations = it;
        out.n_used = int64_t(tot[6]);
        if (out.n_used < min_particles) {
            out.q = out.s = out.triaxiality = out.major = std::nan("");
            out.converged = false;
            return out;
        }
        double ev[3], vec[3][3];
        sym3_eigen(tot.data(), ev, vec);
        if (!(ev[0] > 0) || !(ev[2] >= 0)) return IterShape{};
        const double qn = std::sqrt(ev[1] / ev[0]), sn = std::sqrt(ev[2] / ev[0]);
        const bool done = it > 1 && std::fabs(qn - q) <= spec.tol * q && std::fabs(sn - s) <= spec.tol * s;
        q = qn;
        s = sn;
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < 3; c++) E[k][c] = vec[k][c];
        out.q = q;
        out.s = s;
        out.major = a_major;
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < 3; c++) out.axes[k][c] = vec[k][c];
        out.triaxiality = s < 1 ? (1 - q * q) / (1 - s * s) : std::nan("");
        if (done) {
            out.converged = true;
            return out;
        }
        if (grows && q > 0 && s > 0) a_major = r0 / std::cbrt(q * s);
    }
    return out;
}

double power_convergence_radius(const HaloOffsets& p, double r200, double weight) {
    const size_t n = p.size();
    if (!(r200 > 0) || n == 0 || !(weight > 0)) return std::nan("");
    std::vector<double> r;                       // those out to R200: r[i] with N(<= r[i]) = weight (i + 1) once sorted
    r.reserve(n);
    size_t inside = 0;
    for (size_t i = 0; i < n; i++) {
        const double x = std::sqrt(p.r2[i]);
        inside += x < r200;
        if (x <= r200) r.push_back(x);
    }
    const double n200 = weight * double(inside);
    if (!(n200 > 1)) return std::nan("");
    auto relaxed = [&](size_t i) {               // kappa < 1
        const double N = weight * double(i + 1);
        const double kappa = N > 1 ? std::sqrt(N * n200) / (8.0 * std::log(N)) * std::pow(r[i] / r200, 1.5) : 0.0;
        return kappa < 1;
    };
    // kappa grows with N from N = e^2 on, and with r: the last particle with kappa < 1 by halving, only the half that
    // holds it put in order
    size_t lo = 0, hi = r.size();                // (relaxed below lo, not from hi on)
    while (lo < hi && weight * double(lo + 1) < 8.0) lo++;
    const size_t first = lo;
    std::nth_element(r.begin(), r.begin() + ptrdiff_t(lo), r.end());
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        std::nth_element(r.begin() + ptrdiff_t(lo), r.begin() + ptrdiff_t(mid), r.begin() + ptrdiff_t(hi));
        if (relaxed(mid)) lo = mid + 1;
        else hi = mid;
    }
    if (lo > first) return *std::max_element(r.begin() + ptrdiff_t(first), r.begin() + ptrdiff_t(lo));
    std::sort(r.begin(), r.begin() + ptrdiff_t(first));
    for (size_t i = first; i-- > 0;)
        if (r[i] > 0 && relaxed(i)) return r[i];
    return 0.0;
}

}  // namespace lamina
