#include "halo_env.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <gsl/gsl_eigen.h>
#include <gsl/gsl_matrix.h>
#include <omp.h>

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

}  // namespace

TidalFrame tidal_at(Grid<float>& density, double box_mpc, double smooth_mpc,
                    const std::vector<std::array<double, 3>>& pos_mpc) {
    if (density.dim != 3 || density.n0 != density.n1 || density.n0 != density.n2)
        throw std::runtime_error("the tidal tensor needs a cubic 3D grid");
    const int64_t n = density.n0;
    const double cell = box_mpc / double(n);
    for (float& v : density.v) v -= 1.0f;            // the contrast
    Grid<float> phi;
    {
        SpectrumD s(density, cell);
        density.release();
        const double s2 = smooth_mpc * smooth_mpc;
        // phi_k = -W(k) delta_k / k^2 (k = 0: 0), so that d_a d_b phi = IFT[k_a k_b / k^2 W delta]
        phi = s.filtered([&](double k0, double k1, double k2) {
            const double k2s = k0 * k0 + k1 * k1 + k2 * k2;
            return k2s > 0 ? -std::exp(-0.5 * k2s * s2) / k2s : 0.0;
        }, true);
    }
    std::vector<Cell> cells(pos_mpc.size());
    for (size_t i = 0; i < pos_mpc.size(); i++) cells[i] = cell_of(pos_mpc[i], box_mpc, n);
    std::vector<double> h;
    {
        SpectrumD sp(phi, cell);
        phi.release();
        h = sp.hessian_at(cells);
    }
    TidalFrame t;
    t.ev.resize(cells.size() * 3);
    t.evec.resize(cells.size() * 9);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < cells.size(); i++) {
        double ev[3], vec[3][3];
        sym3_eigen(&h[i * 6], ev, vec);
        for (int k = 0; k < 3; k++) {
            t.ev[i * 3 + size_t(k)] = ev[k];
            for (int a = 0; a < 3; a++) t.evec[(i * 3 + size_t(k)) * 3 + size_t(a)] = vec[k][a];
        }
    }
    return t;
}

std::vector<double> smoothed_density_at(Grid<float>& density, double box_mpc, double smooth_mpc,
                                        const std::vector<std::array<double, 3>>& pos_mpc) {
    const double cell = box_mpc / double(density.n0);
    if (smooth_mpc > 0) gaussian_filter_fourier(density, smooth_mpc / cell);
    std::vector<double> out(pos_mpc.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < pos_mpc.size(); i++) {
        double f[3];
        for (int a = 0; a < 3; a++) f[a] = pos_mpc[i][size_t(a)] / box_mpc;
        out[i] = sample_periodic(density, f);
    }
    return out;
}

IterShape iterative_shape(const std::vector<double>& xyz, const double centre[3], double box, double r0,
                          const ShapeSpec& spec) {
    IterShape out;
    const int64_t n = int64_t(xyz.size() / 3);
    const int64_t min_particles = spec.min_particles;
    if (!(r0 > 0) || !std::isfinite(r0) || n < min_particles) return out;
    std::vector<double> d(static_cast<size_t>(3 * n));
    for (int64_t i = 0; i < n; i++)
        for (int a = 0; a < 3; a++) d[size_t(3 * i + a)] = min_image(xyz[size_t(3 * i + a)] - centre[a], box);
    double q = 1, s = 1, a_major = r0;
    double E[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    // the shell's bounds in r_ell / a (the major semi-axis stays r0)
    const double lo2 = spec.shell ? std::pow(10.0, -spec.shell_dex) : 0.0, hi2 = spec.shell ? std::pow(10.0, spec.shell_dex) : 1.0;
    constexpr int64_t kBlocks = 64;
    const int64_t per = (n + kBlocks - 1) / kBlocks;
    for (int it = 1; it <= spec.max_iter; it++) {
        std::vector<std::array<double, 7>> part(static_cast<size_t>(kBlocks));   // 6 tensor sums + the count
        const double a2 = a_major * a_major, iq2 = 1.0 / (q * q), is2 = 1.0 / (s * s);
        const double r2_lo = lo2 * a2, r2_hi = hi2 * a2;
#pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < kBlocks; b++) {
            std::array<double, 7> acc{};
            for (int64_t i = b * per; i < std::min(n, (b + 1) * per); i++) {
                const double* x = &d[size_t(3 * i)];
                double p[3];
                for (int k = 0; k < 3; k++) p[k] = E[k][0] * x[0] + E[k][1] * x[1] + E[k][2] * x[2];
                const double r2 = p[0] * p[0] + p[1] * p[1] * iq2 + p[2] * p[2] * is2;
                if (!(r2 < r2_hi) || !(r2 >= r2_lo) || !(r2 > 0)) continue;
                const double w = spec.reduced ? a2 / r2 : 1.0;   // reduced: 1 / (r_ell / a)^2
                acc[0] += w * x[0] * x[0];
                acc[1] += w * x[0] * x[1];
                acc[2] += w * x[0] * x[2];
                acc[3] += w * x[1] * x[1];
                acc[4] += w * x[1] * x[2];
                acc[5] += w * x[2] * x[2];
                acc[6] += 1;
            }
            part[size_t(b)] = acc;
        }
        std::array<double, 7> tot{};
        for (const auto& p : part)
            for (int k = 0; k < 7; k++) tot[size_t(k)] += p[size_t(k)];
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
        if (!spec.shell && spec.keep_volume && q > 0 && s > 0) a_major = r0 / std::cbrt(q * s);
    }
    return out;
}

double power_convergence_radius(const std::vector<double>& xyz, const double centre[3], double box, double r200,
                                double weight) {
    const size_t n = xyz.size() / 3;
    if (!(r200 > 0) || n == 0 || !(weight > 0)) return std::nan("");
    std::vector<double> r(n);
    for (size_t i = 0; i < n; i++) {
        double d2 = 0;
        for (int a = 0; a < 3; a++) {
            const double dd = min_image(xyz[3 * i + size_t(a)] - centre[a], box);
            d2 += dd * dd;
        }
        r[i] = std::sqrt(d2);
    }
    std::sort(r.begin(), r.end());
    const double n200 = weight * double(std::lower_bound(r.begin(), r.end(), r200) - r.begin());
    if (!(n200 > 1)) return std::nan("");
    double r_conv = 0;
    for (size_t i = 0; i < n; i++) {
        const double N = weight * double(i + 1);
        if (!(r[i] > 0)) continue;
        if (r[i] > r200) break;
        const double kappa = N > 1 ? std::sqrt(N * n200) / (8.0 * std::log(N)) * std::pow(r[i] / r200, 1.5) : 0.0;
        if (kappa < 1) r_conv = r[i];
    }
    return r_conv;
}

}  // namespace lamina
