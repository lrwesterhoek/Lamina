#include "void_stats.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <gsl/gsl_eigen.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>

#include "numpy_ops.h"
#include "shells.h"

namespace lamina {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// numpy's float array ** 2 (np.square)
inline double sq(double x) { return x * x; }

// numpy's einsum("ij,ij->i") over three components, as its SIMD loop sums them: two lanes (a0 b0, a1 b1), the third
// product joining lane 0 (a multiply-add where the platform has one: arm64), then the lanes added.
inline double np_dot3(const double* a, const double* b) {
#if defined(__aarch64__)
    return std::fma(a[2], b[2], a[0] * b[0]) + a[1] * b[1];
#else
    return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1];
#endif
}

// slope * (x - x0) + y0 as numpy's interp writes it (contracted to a multiply-add on arm64, where its build does).
inline double interp_step(double slope, double dx, double y0) {
#if defined(__aarch64__)
    return std::fma(slope, dx, y0);
#else
    return slope * dx + y0;
#endif
}

// The velocity at a fractional position, trilinear as environment.sample_grid on a (N,N,N,3) grid (the components
// in double, summed over the corners in its order).
void sample_velocity(const VecGrid& g, const double* f, double out[3]) {
    const int64_t n = g.n;
    int64_t i0[3], i1[3];
    double w[3];
    for (int a = 0; a < 3; a++) {
        const double fr = np_mod(f[a], 1.0);
        const double x = fr * double(n) - 0.5;
        const int64_t lo = int64_t(std::floor(x));
        w[a] = x - double(lo);
        i0[a] = py_mod(lo, n);
        i1[a] = (i0[a] + 1) % n;
    }
    bool first = true;
    for (int bx = 0; bx < 2; bx++) {
        const int64_t ix = bx ? i1[0] : i0[0];
        const double wx = bx ? w[0] : 1 - w[0];
        for (int by = 0; by < 2; by++) {
            const int64_t iy = by ? i1[1] : i0[1];
            const double wy = by ? w[1] : 1 - w[1];
            for (int bz = 0; bz < 2; bz++) {
                const int64_t iz = bz ? i1[2] : i0[2];
                const double wz = bz ? w[2] : 1 - w[2];
                const double wgt = wx * wy * wz;
                const float* v = g.at(ix, iy, iz);
                for (int c = 0; c < 3; c++) {
                    const double t = double(v[c]) * wgt;
                    out[c] = first ? t : out[c] + t;
                }
                first = false;
            }
        }
    }
}

// The mean radial velocity v . dir over the shell of radius r cells (profiles.shell_means with radial=True).
double shell_mean_radial(const VecGrid& g, const double* centre, double r, const std::vector<double>& dirs,
                         std::vector<double>& buf) {
    const int m = int(dirs.size() / 3);
    const double n = double(g.n);
    buf.resize(size_t(m));
    for (int t = 0; t < m; t++) {
        double p[3], v[3];
        for (int a = 0; a < 3; a++) p[a] = centre[a] + (r * dirs[size_t(3 * t + a)]) / n;
        sample_velocity(g, p, v);
        buf[size_t(t)] = np_dot3(v, &dirs[size_t(3 * t)]);
    }
    return pairwise_sum<double>(buf.data(), m) / double(m);
}

// The mean of a float32 grid sampled at the nearest cell over the shell (shell_means with mode='ngp'): numpy's
// float32 mean, then widened.
double shell_mean_ngp(const Grid<float>& g, const double* centre, double r, const std::vector<double>& dirs,
                      std::vector<float>& buf) {
    const int m = int(dirs.size() / 3);
    const int64_t n = g.n0;
    buf.resize(size_t(m));
    for (int t = 0; t < m; t++) {
        int64_t idx[3];
        for (int a = 0; a < 3; a++) {
            const double p = centre[a] + (r * dirs[size_t(3 * t + a)]) / double(n);
            idx[a] = py_mod(int64_t(std::floor(np_mod(p, 1.0) * double(n))), n);
        }
        buf[size_t(t)] = g(idx[0], idx[1], idx[2]);
    }
    const float s = pairwise_sum<float>(buf.data(), m);
    return double(float(double(s) / double(m)));
}

// numpy's nanmean over axis 0 of rows 'rows' of a (·, nb) row-major array: sequential sums of the non-NaN values.
void nanmean_rows(const std::vector<double>& a, size_t nb, const std::vector<int64_t>& rows, double* out) {
    for (size_t j = 0; j < nb; j++) {
        double s = 0.0;
        int64_t c = 0;
        for (int64_t r : rows) {
            const double v = a[size_t(r) * nb + j];
            if (!std::isnan(v)) {
                s += v;
                c++;
            }
        }
        out[j] = s / double(c);
    }
}

// numpy's nanmedian over axis 0 of those rows.
void nanmedian_rows(const std::vector<double>& a, size_t nb, const std::vector<int64_t>& rows, double* out) {
    std::vector<double> v;
    for (size_t j = 0; j < nb; j++) {
        v.clear();
        for (int64_t r : rows)
            if (const double x = a[size_t(r) * nb + j]; !std::isnan(x)) v.push_back(x);
        out[j] = np_median(v);
    }
}

// 3 x^-3 (inner + integral) for the shells: the integral of d x'^2 from the first shell on a fine grid
// (classify.enclosed_contrast's arithmetic).
std::vector<double> enclosed_of_delta(const std::vector<double>& x, const std::vector<double>& d) {
    const size_t nb = x.size();
    const std::vector<double> xf = np_linspace(x.front(), x.back(), std::max<int64_t>(4000, int64_t(50 * nb)));
    const std::vector<double> df = np_interp(xf, x, d);
    std::vector<double> integral(xf.size());
    integral[0] = 0.0;
    double acc = 0.0;
    for (size_t i = 0; i + 1 < xf.size(); i++) {
        const double inc = 0.5 * (df[i + 1] * sq(xf[i + 1]) + df[i] * sq(xf[i])) * (xf[i + 1] - xf[i]);
        acc += inc;
        integral[i + 1] = acc;
    }
    const double inner = d[0] * std::pow(x[0], 3.0) / 3.0;
    const std::vector<double> at = np_interp(x, xf, integral);
    std::vector<double> out(nb);
    for (size_t j = 0; j < nb; j++) out[j] = 3.0 * (inner + at[j]) / std::pow(x[j], 3.0);
    return out;
}

}  // namespace

std::vector<double> np_linspace(double a, double b, int64_t num) {
    std::vector<double> y(size_t(std::max<int64_t>(num, 0)));
    if (num <= 0) return y;
    if (num == 1) {
        y[0] = a;
        return y;
    }
    const double div = double(num - 1);
    const double delta = b - a;
    const double step = delta / div;
    for (int64_t i = 0; i < num; i++) y[size_t(i)] = step == 0 ? (double(i) / div) * delta + a : double(i) * step + a;
    y.back() = b;
    return y;
}

std::vector<double> np_interp(const std::vector<double>& x, const std::vector<double>& xp, const std::vector<double>& fp) {
    const size_t n = xp.size();
    std::vector<double> out(x.size());
    if (n == 0) throw std::invalid_argument("np_interp: empty xp");
    const double left = fp.front(), right = fp.back();
    if (n == 1) {
        for (size_t i = 0; i < x.size(); i++)
            out[i] = std::isnan(x[i]) ? x[i] : x[i] < xp[0] ? left : x[i] > xp[0] ? right : fp[0];
        return out;
    }
    for (size_t i = 0; i < x.size(); i++) {
        const double v = x[i];
        if (std::isnan(v)) {
            out[i] = v;
            continue;
        }
        if (v < xp[0]) {
            out[i] = left;
            continue;
        }
        if (v > xp[n - 1]) {
            out[i] = right;
            continue;
        }
        // j with xp[j] <= v < xp[j + 1] (j = n - 1 at the last point)
        const size_t j = size_t(std::upper_bound(xp.begin(), xp.end(), v) - xp.begin()) - 1;
        if (j == n - 1 || xp[j] == v) {
            out[i] = fp[j];
            continue;
        }
        const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
        double r = interp_step(slope, v - xp[j], fp[j]);
        if (std::isnan(r)) {
            r = interp_step(slope, v - xp[j + 1], fp[j + 1]);
            if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
        }
        out[i] = r;
    }
    return out;
}

std::vector<double> default_shell_bins() {
    std::vector<double> b = np_linspace(0.1, 3.0, 30);
    for (auto& x : b) x = std::nearbyint(x * 1e4) / 1e4;     // np.round(x, 4)
    return b;
}

std::vector<double> default_edges_mpc(double sigma_mpc, double box_mpc, const std::string& radius) {
    if (!(sigma_mpc > 0)) throw std::invalid_argument("the smoothing length must be positive");
    std::vector<double> ks;
    if (radius == "r_v") ks = {0.0, 2.5, 3.5, 5.0};
    else if (radius == "r_eff") ks = {0.0, 5.0, 6.0, 7.0};
    else throw std::invalid_argument("radius must be r_v or r_eff, got '" + radius + "'");
    const double cap = box_mpc / 6.0;
    std::vector<double> e;
    for (double k : ks)
        if (k * sigma_mpc < cap) e.push_back(k * sigma_mpc);
    e.push_back(cap);
    return e;
}

Profiles profile_grids(const ProfileGrids& g, const std::vector<std::array<double, 3>>& centres_frac,
                       const std::vector<double>& radius_cells, const std::vector<double>& bins, int m) {
    Profiles out;
    out.bins = bins;
    out.m = m;
    const int64_t n_grid = g.density ? g.density->n0 : g.velocity ? g.velocity->n : g.single ? g.single->n0 : 0;
    const double bmax = *std::max_element(bins.begin(), bins.end());
    for (size_t i = 0; i < radius_cells.size(); i++) {
        const double r = radius_cells[i];
        if (std::isfinite(r) && r > 0 && bmax * r <= 0.5 * double(n_grid)) out.index.push_back(int64_t(i));
        else out.dropped++;
    }
    const size_t rows = out.index.size(), nb = bins.size();
    if (g.density) out.density.assign(rows * nb, kNaN);
    if (g.velocity) out.v_r.assign(rows * nb, kNaN);
    if (g.single) out.single.assign(rows * nb, kNaN);
    if (!rows) return out;
    const std::vector<double> dirs = shell_directions(m, 3);
#pragma omp parallel
    {
        std::vector<double> buf;
        std::vector<float> fbuf;
#pragma omp for schedule(dynamic)
        for (int64_t t = 0; t < int64_t(rows); t++) {
            const size_t i = size_t(out.index[size_t(t)]);
            const double* c = centres_frac[i].data();
            for (size_t j = 0; j < nb; j++) {
                const double r = bins[j] * radius_cells[i];
                const size_t at = size_t(t) * nb + j;
                if (g.density) out.density[at] = shell_mean(*g.density, c, r, dirs, buf);
                if (g.velocity) out.v_r[at] = shell_mean_radial(*g.velocity, c, r, dirs, buf);
                if (g.single) out.single[at] = shell_mean_ngp(*g.single, c, r, dirs, fbuf);
            }
        }
    }
    return out;
}

FieldProfile profile_field(const Grid<float>& g, const std::vector<std::array<double, 3>>& centres_frac,
                           const std::vector<double>& radius_cells, const Profiles& at) {
    const size_t rows = at.rows(), nb = at.bins.size();
    FieldProfile out;
    out.mean.assign(rows * nb, kNaN);
    out.median.assign(rows * nb, kNaN);
    const std::vector<double> dirs = shell_directions(at.m, 3);
#pragma omp parallel
    {
        std::vector<double> buf;
#pragma omp for schedule(dynamic)
        for (int64_t t = 0; t < int64_t(rows); t++) {
            const size_t i = size_t(at.index[size_t(t)]);
            for (size_t j = 0; j < nb; j++) {
                out.mean[size_t(t) * nb + j] = shell_mean(g, centres_frac[i].data(), at.bins[j] * radius_cells[i], dirs, buf);
                out.median[size_t(t) * nb + j] = np_median(buf);        // (of the samples the mean left there)
            }
        }
    }
    return out;
}

std::vector<double> interior_single_fraction(const Grid<float>& single, const std::vector<Cell>& coords,
                                             const std::vector<double>& radius_cells, const std::vector<double>& xs) {
    const int64_t n = single.n0;
    const size_t nx = xs.size();
    std::vector<double> out(coords.size() * nx, kNaN);
    const double xmax = *std::max_element(xs.begin(), xs.end());
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < int64_t(coords.size()); i++) {
        const double r = radius_cells[size_t(i)];
        if (!(std::isfinite(r) && r > 0)) continue;
        int64_t h = int64_t(std::floor(xmax * r));
        h = std::min(h, (n - 1) / 2);
        const Cell& c = coords[size_t(i)];
        for (size_t j = 0; j < nx; j++) {
            const double lim = sq(xs[j] * r) * (1.0 + 1e-12);
            double s = 0.0;
            int64_t cnt = 0;
            for (int64_t a = -h; a <= h; a++)
                for (int64_t b = -h; b <= h; b++) {
                    // the row's cells within: a stretch about the centre, its wrapped parts in order
                    const int64_t ab = a * a + b * b;
                    if (!(double(ab) <= lim)) continue;
                    int64_t e = std::min(h, int64_t(std::sqrt(lim - double(ab))));
                    while (e < h && double(ab + (e + 1) * (e + 1)) <= lim) e++;
                    while (e > 0 && !(double(ab + e * e) <= lim)) e--;
                    const float* const row = &single.v[single.idx(py_mod(c[0] + a, n), py_mod(c[1] + b, n), 0)];
                    for (int64_t d = -e; d <= e;) {
                        const int64_t at = py_mod(c[2] + d, n), run = std::min(e + 1 - d, n - at);
                        for (int64_t q = at; q < at + run; q++) s += double(row[q]);
                        d += run;
                    }
                    cnt += 2 * e + 1;
                }
            out[size_t(i) * nx + j] = s / double(cnt);
        }
    }
    return out;
}

Stack stack_profiles(const Profiles& p, const std::vector<double>& r, const std::vector<double>& edges, int n_boot,
                     uint64_t seed, int min_count, bool median) {
    const auto over_rows = median ? nanmedian_rows : nanmean_rows;
    Stack st;
    st.edges = edges;
    st.bins = p.bins;
    st.n_boot = n_boot;
    st.min_count = min_count;
    const size_t nbin = edges.size() - 1, nb = p.bins.size();
    st.count.assign(nbin, 0);
    struct F {
        const std::vector<double>* v;
        StackedField* out;
    };
    std::vector<F> fields;
    st.has_density = !p.density.empty() || p.rows() == 0;
    st.has_v_r = !p.v_r.empty();
    st.has_single = !p.single.empty();
    if (st.has_density) fields.push_back({&p.density, &st.density});
    if (st.has_v_r) fields.push_back({&p.v_r, &st.v_r});
    if (st.has_single) fields.push_back({&p.single, &st.single});
    for (auto& f : fields) {
        f.out->mean.assign(nbin * nb, kNaN);
        f.out->lo.assign(nbin * nb, kNaN);
        f.out->hi.assign(nbin * nb, kNaN);
    }
    NumpyRng rng(seed);
    std::vector<int64_t> draws;
    for (size_t i = 0; i < nbin; i++) {
        std::vector<int64_t> sel;
        for (size_t t = 0; t < r.size(); t++)
            if (r[t] >= edges[i] && r[t] < edges[i + 1]) sel.push_back(int64_t(t));
        st.count[i] = int64_t(sel.size());
        if (st.count[i] < min_count) continue;
        for (auto& f : fields) {
            over_rows(*f.v, nb, sel, &f.out->mean[i * nb]);
            const int64_t n = int64_t(sel.size());
            if (n < 2) continue;                     // _band: NaN, no draws
            draws.clear();
            rng.below(n, int64_t(n_boot) * n, draws);
            std::vector<double> means(size_t(n_boot) * nb);
            std::vector<int64_t> rows(static_cast<size_t>(n));
            for (int b = 0; b < n_boot; b++) {
                for (int64_t k = 0; k < n; k++) rows[size_t(k)] = sel[size_t(draws[size_t(b * n + k)])];
                over_rows(*f.v, nb, rows, &means[size_t(b) * nb]);
            }
            std::vector<double> col(static_cast<size_t>(n_boot));
            for (size_t j = 0; j < nb; j++) {
                for (int b = 0; b < n_boot; b++) col[size_t(b)] = means[size_t(b) * nb + j];
                const std::vector<double> q = np_nanpercentiles(col, {16.0, 84.0});
                f.out->lo[i * nb + j] = q[0];
                f.out->hi[i * nb + j] = q[1];
            }
        }
    }
    return st;
}

void stack_scatter(const std::vector<double>& field, size_t nb, const std::vector<double>& r,
                   const std::vector<double>& edges, int min_count, std::vector<double>& mean, std::vector<double>& err) {
    const size_t nbin = edges.size() - 1;
    mean.assign(nbin * nb, kNaN);
    err.assign(nbin * nb, kNaN);
    for (size_t i = 0; i < nbin; i++) {
        std::vector<int64_t> sel;
        for (size_t t = 0; t < r.size(); t++)
            if (r[t] >= edges[i] && r[t] < edges[i + 1]) sel.push_back(int64_t(t));
        if (int64_t(sel.size()) < std::max(min_count, 2)) continue;
        for (size_t j = 0; j < nb; j++) {
            // np.nanmean / np.nanstd(ddof=1) over the bin's voids: sequential sums, NaN left out
            double s = 0.0;
            int64_t c = 0, fin = 0;
            for (int64_t t : sel) {
                const double v = field[size_t(t) * nb + j];
                if (std::isfinite(v)) fin++;
                if (!std::isnan(v)) {
                    s += v;
                    c++;
                }
            }
            const double avg = s / double(c);
            double ss = 0.0;
            for (int64_t t : sel) {
                const double v = field[size_t(t) * nb + j];
                const double d = std::isnan(v) ? 0.0 : v - avg;
                ss += d * d;
            }
            const int64_t dof = c - 1;
            const double var = dof <= 0 ? kNaN : ss / double(dof);
            mean[i * nb + j] = avg;
            err[i * nb + j] = std::sqrt(var) / std::sqrt(double(std::max<int64_t>(fin, 1)));
        }
    }
}

const std::array<const char*, 4> kHswParams{"delta_c", "r_s", "alpha", "beta"};
const std::array<double, 4> kHswLo{-1.0, 0.05, 0.1, 0.5}, kHswHi{0.0, 5.0, 20.0, 40.0};

double hsw_delta(double x, const std::array<double, 4>& p) {
    return p[0] * (1.0 - std::pow(x / p[1], p[2])) / (1.0 + std::pow(x, p[3]));
}

namespace {

// The HSW model's residuals (f - y) / e and their Jacobian (n x 4, row-major) at p.
void hsw_residuals(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& e,
                   const std::array<double, 4>& p, std::vector<double>& r, std::vector<double>* jac) {
    const size_t n = x.size();
    r.resize(n);
    if (jac) jac->resize(n * 4);
    for (size_t i = 0; i < n; i++) {
        const double u = std::pow(x[i] / p[1], p[2]);
        const double xb = std::pow(x[i], p[3]);
        const double den = 1.0 + xb;
        const double f = p[0] * (1.0 - u) / den;
        r[i] = (f - y[i]) / e[i];
        if (!jac) continue;
        double* J = &(*jac)[i * 4];
        J[0] = (1.0 - u) / den / e[i];
        J[1] = p[0] * (p[2] / p[1]) * u / den / e[i];
        J[2] = -p[0] * u * std::log(x[i] / p[1]) / den / e[i];
        J[3] = -p[0] * (1.0 - u) * xb * std::log(x[i]) / (den * den) / e[i];
    }
}

double half_sq(const std::vector<double>& r) {
    double s = 0.0;
    for (double v : r) s += v * v;
    return 0.5 * s;
}

// Solve the k x k system A d = b (Gaussian elimination with partial pivoting); false when singular.
bool solve_small(std::vector<double> A, std::vector<double> b, int k, std::vector<double>& d) {
    for (int c = 0; c < k; c++) {
        int piv = c;
        for (int r = c + 1; r < k; r++)
            if (std::fabs(A[size_t(r * k + c)]) > std::fabs(A[size_t(piv * k + c)])) piv = r;
        if (!(std::fabs(A[size_t(piv * k + c)]) > 0)) return false;
        if (piv != c) {
            for (int j = 0; j < k; j++) std::swap(A[size_t(c * k + j)], A[size_t(piv * k + j)]);
            std::swap(b[size_t(c)], b[size_t(piv)]);
        }
        for (int r = c + 1; r < k; r++) {
            const double f = A[size_t(r * k + c)] / A[size_t(c * k + c)];
            for (int j = c; j < k; j++) A[size_t(r * k + j)] -= f * A[size_t(c * k + j)];
            b[size_t(r)] -= f * b[size_t(c)];
        }
    }
    d.assign(size_t(k), 0.0);
    for (int r = k - 1; r >= 0; r--) {
        double s = b[size_t(r)];
        for (int j = r + 1; j < k; j++) s -= A[size_t(r * k + j)] * d[size_t(j)];
        d[size_t(r)] = s / A[size_t(r * k + r)];
    }
    return true;
}

}  // namespace

HswFit fit_hsw(const std::vector<double>& bins, const double* mean, const double* err, double x_lo, double x_hi) {
    HswFit out;
    std::vector<double> x, y, e;
    for (size_t i = 0; i < bins.size(); i++) {
        const double yi = mean[i] - 1.0;
        if (std::isfinite(yi) && std::isfinite(err[i]) && bins[i] >= x_lo && bins[i] <= x_hi) {
            x.push_back(bins[i]);
            y.push_back(yi);
            e.push_back(err[i]);
        }
    }
    out.n_shells = int(x.size());
    if (x.size() <= 4) return out;
    const double ptp = *std::max_element(y.begin(), y.end()) - *std::min_element(y.begin(), y.end());
    const double floor_e = 1e-3 * std::max(ptp, 1e-6);
    for (auto& v : e) v = std::max(v, floor_e);
    std::array<double, 4> p{-0.8, 0.9, 2.0, 8.0};
    p[0] = std::clamp(y[0], kHswLo[0] + 1e-3, kHswHi[0] - 1e-3);
    // A bounded Levenberg-Marquardt (curve_fit's trust-region fit to its tolerance): steps on the parameters that are
    // not held at a bound by the gradient, clipped into the box; the damping grows until a step lowers the cost.
    std::vector<double> r, J, rn;
    hsw_residuals(x, y, e, p, r, &J);
    double cost = half_sq(r);
    if (!std::isfinite(cost)) return out;
    double lam = 1e-3;
    const size_t n = x.size();
    for (int it = 0; it < 500; it++) {
        std::array<double, 4> g{};
        double A[16] = {0};
        for (size_t i = 0; i < n; i++)
            for (int a = 0; a < 4; a++) {
                g[size_t(a)] += J[i * 4 + size_t(a)] * r[i];
                for (int b = 0; b < 4; b++) A[a * 4 + b] += J[i * 4 + size_t(a)] * J[i * 4 + size_t(b)];
            }
        std::vector<int> fr;
        for (int a = 0; a < 4; a++) {
            const bool held = (p[size_t(a)] <= kHswLo[size_t(a)] && g[size_t(a)] > 0) ||
                              (p[size_t(a)] >= kHswHi[size_t(a)] && g[size_t(a)] < 0);
            if (!held) fr.push_back(a);
        }
        double gmax = 0.0;
        for (int a : fr) gmax = std::max(gmax, std::fabs(g[size_t(a)]) * std::max(1.0, std::fabs(p[size_t(a)])));
        if (fr.empty() || gmax <= 1e-13 * std::max(cost, 1e-300)) break;
        bool moved = false, done = false;
        while (lam < 1e20) {
            const int k = int(fr.size());
            std::vector<double> M(static_cast<size_t>(k * k)), b(static_cast<size_t>(k)), d;
            for (int s = 0; s < k; s++) {
                for (int t = 0; t < k; t++) M[size_t(s * k + t)] = A[fr[size_t(s)] * 4 + fr[size_t(t)]];
                M[size_t(s * k + s)] += lam * std::max(A[fr[size_t(s)] * 5], 1e-12);
                b[size_t(s)] = -g[size_t(fr[size_t(s)])];
            }
            if (!solve_small(M, b, k, d)) {
                lam *= 4;
                continue;
            }
            std::array<double, 4> pn = p;
            double step = 0.0;
            for (int s = 0; s < k; s++) {
                const int a = fr[size_t(s)];
                pn[size_t(a)] = std::clamp(p[size_t(a)] + d[size_t(s)], kHswLo[size_t(a)], kHswHi[size_t(a)]);
                step = std::max(step, std::fabs(pn[size_t(a)] - p[size_t(a)]) / (std::fabs(p[size_t(a)]) + 1e-8));
            }
            hsw_residuals(x, y, e, pn, rn, nullptr);
            const double cn = half_sq(rn);
            if (std::isfinite(cn) && cn < cost) {
                const double drop = cost - cn;
                p = pn;
                cost = cn;
                hsw_residuals(x, y, e, p, r, &J);
                lam = std::max(lam / 3.0, 1e-15);
                moved = true;
                if (drop <= 1e-15 * cost && step <= 1e-12) done = true;
                break;
            }
            if (step <= 1e-15) {
                done = true;
                break;
            }
            lam *= 4;
        }
        if (!moved || done) break;
    }
    // the covariance from the Jacobian at the solution (curve_fit: the pseudo-inverse of J^T J through J's singular
    // values above eps max(m, n) s_max; absolute sigma)
    double A[16] = {0};
    for (size_t i = 0; i < n; i++)
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) A[a * 4 + b] += J[i * 4 + size_t(a)] * J[i * 4 + size_t(b)];
    gsl_matrix_view Av = gsl_matrix_view_array(A, 4, 4);
    gsl_vector* ev = gsl_vector_alloc(4);
    gsl_matrix* evec = gsl_matrix_alloc(4, 4);
    gsl_eigen_symmv_workspace* w = gsl_eigen_symmv_alloc(4);
    gsl_eigen_symmv(&Av.matrix, ev, evec, w);
    double smax = 0.0;
    std::array<double, 4> s{};
    for (int a = 0; a < 4; a++) {
        s[size_t(a)] = std::sqrt(std::max(gsl_vector_get(ev, size_t(a)), 0.0));
        smax = std::max(smax, s[size_t(a)]);
    }
    const double thr = std::numeric_limits<double>::epsilon() * double(std::max<size_t>(n, 4)) * smax;
    double cov[16] = {0};
    for (int k = 0; k < 4; k++) {
        if (!(s[size_t(k)] > thr)) continue;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                cov[a * 4 + b] += gsl_matrix_get(evec, size_t(a), size_t(k)) * gsl_matrix_get(evec, size_t(b), size_t(k)) /
                                  (s[size_t(k)] * s[size_t(k)]);
    }
    gsl_eigen_symmv_free(w);
    gsl_matrix_free(evec);
    gsl_vector_free(ev);
    bool cov_finite = true;
    for (double c : cov) cov_finite = cov_finite && std::isfinite(c);
    out.params = p;
    for (int a = 0; a < 4; a++) out.errors[size_t(a)] = cov_finite ? std::sqrt(std::max(cov[a * 5], 0.0)) : kNaN;
    std::vector<double> chi(n);
    for (size_t i = 0; i < n; i++) chi[i] = sq((hsw_delta(x[i], p) - y[i]) / e[i]);
    out.chi2_dof = pairwise_sum<double>(chi.data(), int64_t(n)) / double(std::max<int64_t>(int64_t(n) - 4, 1));
    out.ok = true;
    bool all_err = true;
    for (int a = 0; a < 4; a++) {
        const double tol = 1e-4 * (kHswHi[size_t(a)] - kHswLo[size_t(a)]);
        if (p[size_t(a)] - kHswLo[size_t(a)] <= tol || kHswHi[size_t(a)] - p[size_t(a)] <= tol) out.at_bound.push_back(kHswParams[size_t(a)]);
        all_err = all_err && std::isfinite(out.errors[size_t(a)]) && out.errors[size_t(a)] < std::fabs(p[size_t(a)]);
    }
    out.constrained = out.at_bound.empty() && all_err;
    return out;
}

std::vector<HswFit> fit_stack(const Profiles& p, const std::vector<double>& r, const std::vector<double>& edges,
                              int min_count) {
    const size_t nb = p.bins.size();
    std::vector<double> mean, err;
    stack_scatter(p.density, nb, r, edges, min_count, mean, err);
    std::vector<HswFit> fits;
    for (size_t i = 0; i + 1 < edges.size(); i++) {
        bool any = false;
        for (size_t j = 0; j < nb; j++) any = any || std::isfinite(mean[i * nb + j]);
        HswFit f = any ? fit_hsw(p.bins, &mean[i * nb], &err[i * nb]) : HswFit{};
        f.edges = {edges[i], edges[i + 1]};
        std::vector<double> rs;
        for (double v : r)
            if (v >= edges[i] && v < edges[i + 1]) rs.push_back(v);
        f.count = int64_t(rs.size());
        f.mean_r_mpc = rs.empty() ? kNaN : np_mean(rs.data(), int64_t(rs.size()));
        fits.push_back(f);
    }
    return fits;
}

Cosmology cosmology_at(double z, const theory::Cosmo& cosmo) {
    // H0 = 100 h (67.74 exactly at TNG's h = 0.6774); the curvature term is 0 exactly for a flat header (TNG's), so
    // the numbers are then the Python's to the bit
    const double H0 = 100.0 * cosmo.h, Om = cosmo.omega_m;
    Cosmology c{};
    c.a = 1.0 / (1.0 + z);
    const double p3 = std::pow(1.0 + z, 3.0);
    const double e2 = theory::e2_of_z(z, cosmo);
    c.h_z = H0 * std::sqrt(e2);
    c.omega_m_z = Om * p3 / e2;
    c.f_growth = theory::growth_rate(z, cosmo);
    return c;
}

std::vector<double> enclosed_contrast(const std::vector<double>& bins, const double* density) {
    std::vector<double> d(bins.size());
    for (size_t i = 0; i < bins.size(); i++) d[i] = density[i] - 1.0;
    return enclosed_of_delta(bins, d);
}

std::vector<double> linear_v_r(const std::vector<double>& bins, const double* density_mean, double r_mpc, double z,
                               const theory::Cosmo& cosmo) {
    const std::vector<double> cum = enclosed_contrast(bins, density_mean);
    const Cosmology c = cosmology_at(z, cosmo);
    const double s = -(1.0 / 3.0) * c.f_growth * c.h_z * c.a;
    std::vector<double> v(bins.size());
    for (size_t j = 0; j < bins.size(); j++) v[j] = s * (bins[j] * r_mpc) * cum[j];
    return v;
}

const std::array<const char*, 3> kEnvCriteria{"velocity", "density_smoothed", "density_raw"};

namespace {

// classify.classify_grid: Delta(< factor R_v) of each void on a rho/rho_bar grid (40 shells, 300 directions).
struct EnclosedGrid {
    std::vector<double> bins, delta, profile;
    std::vector<uint8_t> kept;
};
EnclosedGrid classify_grid(const Grid<float>& density, const std::vector<std::array<double, 3>>& centres,
                           const std::vector<double>& r_cells, double factor) {
    EnclosedGrid g;
    g.bins = np_linspace(factor / 40.0, factor, 40);
    ProfileGrids pg;
    pg.density = &density;
    const Profiles prof = profile_grids(pg, centres, r_cells, g.bins, 300);
    const size_t n = r_cells.size(), nb = g.bins.size();
    g.delta.assign(n, kNaN);
    g.profile.assign(n * nb, kNaN);
    g.kept.assign(n, 0);
    for (size_t t = 0; t < prof.rows(); t++) {
        const size_t i = size_t(prof.index[t]);
        g.kept[i] = 1;
        std::copy(prof.density.begin() + long(t * nb), prof.density.begin() + long((t + 1) * nb), g.profile.begin() + long(i * nb));
        g.delta[i] = enclosed_contrast(g.bins, &prof.density[t * nb]).back();
    }
    return g;
}

}  // namespace

Environment measure_environment(const Grid<float>& density, const std::vector<std::array<double, 3>>& centres,
                                const std::vector<double>& r_v_mpc, double cell_mpc, double factor,
                                const VecGrid* velocity, const Grid<float>* density_smoothed, double redshift,
                                const std::string& criterion, const theory::Cosmo& cosmo) {
    if (std::find_if(kEnvCriteria.begin(), kEnvCriteria.end(), [&](const char* c) { return criterion == c; }) == kEnvCriteria.end())
        throw std::invalid_argument("criterion must be velocity, density_smoothed or density_raw, got '" + criterion + "'");
    if (criterion == "velocity" && !velocity)
        throw std::invalid_argument("the velocity criterion needs the velocity grid");
    if (criterion == "density_smoothed" && !density_smoothed)
        throw std::invalid_argument("the density_smoothed criterion needs the smoothed density");
    if (velocity && !std::isfinite(redshift))
        throw std::invalid_argument("the velocity measure needs the redshift (v_shell_norm is in units of H(z) a R_v)");
    const size_t n = r_v_mpc.size();
    std::vector<double> r_cells(n);
    for (size_t i = 0; i < n; i++) r_cells[i] = r_v_mpc[i] / cell_mpc;
    Environment out;
    out.criterion = criterion;
    const EnclosedGrid g = classify_grid(density, centres, r_cells, factor);
    out.bins = g.bins;
    out.profile = g.profile;
    out.delta_enclosed = g.delta;
    std::vector<uint8_t> kept_raw = g.kept, kept_sm, kept_vel;
    out.delta_smoothed_enclosed.assign(n, kNaN);
    if (density_smoothed) {
        const EnclosedGrid gs = classify_grid(*density_smoothed, centres, r_cells, 3.0);
        out.delta_smoothed_enclosed = gs.delta;
        kept_sm = gs.kept;
    }
    out.v_shell_kms.assign(n, kNaN);
    out.v_shell_norm.assign(n, kNaN);
    if (velocity) {
        // classify.velocity_shell_grid: the x^2-weighted trapezoid mean of v_r over 11 shells from 2 to 3 R_v
        const std::vector<double> bins = np_linspace(2.0, 3.0, 11);
        const size_t nb = bins.size();
        const double nn = double(velocity->n);
        kept_vel.assign(n, 0);
        std::vector<double> tw(nb, 0.0), wt(nb);
        for (size_t j = 1; j < nb; j++) tw[j] += 0.5 * (bins[j] - bins[j - 1]);
        for (size_t j = 0; j + 1 < nb; j++) tw[j] += 0.5 * (bins[j + 1] - bins[j]);
        for (size_t j = 0; j < nb; j++) wt[j] = sq(bins[j]) * tw[j];
        const double wsum = pairwise_sum<double>(wt.data(), int64_t(nb));
        for (size_t i = 0; i < n; i++)
            kept_vel[i] = std::isfinite(r_cells[i]) && r_cells[i] > 0 && bins.back() * r_cells[i] <= 0.5 * nn;
        const std::vector<double> dirs = shell_directions(300, 3);
#pragma omp parallel
        {
            std::vector<double> buf, row(nb);
#pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < int64_t(n); i++) {
                if (!kept_vel[size_t(i)]) continue;
                for (size_t j = 0; j < nb; j++)
                    row[j] = shell_mean_radial(*velocity, centres[size_t(i)].data(), bins[j] * r_cells[size_t(i)], dirs, buf) * wt[j];
                out.v_shell_kms[size_t(i)] = pairwise_sum<double>(row.data(), int64_t(nb)) / wsum;
            }
        }
        const Cosmology c = cosmology_at(redshift, cosmo);
        for (size_t i = 0; i < n; i++) out.v_shell_norm[i] = out.v_shell_kms[i] / (c.h_z * c.a * r_v_mpc[i]);
    }
    out.vic_velocity.assign(n, 0);
    out.vic_density_smoothed.assign(n, 0);
    out.vic_density_raw.assign(n, 0);
    for (size_t i = 0; i < n; i++) {
        out.vic_velocity[i] = std::isfinite(out.v_shell_kms[i]) && out.v_shell_kms[i] < 0.0;
        out.vic_density_smoothed[i] = std::isfinite(out.delta_smoothed_enclosed[i]) && out.delta_smoothed_enclosed[i] > 0.0;
        out.vic_density_raw[i] = g.kept[i] && g.delta[i] > 0.0;
    }
    const std::vector<uint8_t>& kept = criterion == "velocity" ? kept_vel : criterion == "density_smoothed" ? kept_sm : kept_raw;
    const std::vector<double>& measure = criterion == "velocity" ? out.v_shell_kms
                                       : criterion == "density_smoothed" ? out.delta_smoothed_enclosed : out.delta_enclosed;
    const std::vector<uint8_t>& vics = criterion == "velocity" ? out.vic_velocity
                                     : criterion == "density_smoothed" ? out.vic_density_smoothed : out.vic_density_raw;
    out.kept.assign(n, 0);
    out.vic.assign(n, 0);
    for (size_t i = 0; i < n; i++) {
        out.kept[i] = kept[i] && std::isfinite(measure[i]);
        out.vic[i] = vics[i] && out.kept[i];
        if (!out.kept[i]) out.dropped++;
    }
    out.shell = criterion == "velocity" ? std::array<double, 2>{2.0, 3.0}
              : criterion == "density_smoothed" ? std::array<double, 2>{0.0, 3.0} : std::array<double, 2>{0.0, factor};
    if (velocity) out.measured.push_back("velocity");
    if (density_smoothed) out.measured.push_back("density_smoothed");
    out.measured.push_back("density_raw");
    return out;
}

std::array<double, 3> vic_fraction(const std::vector<uint8_t>& vic, int n_boot, uint64_t seed) {
    const int64_t n = int64_t(vic.size());
    if (!n) return {kNaN, kNaN, kNaN};
    NumpyRng rng(seed);
    std::vector<int64_t> draws;
    rng.below(n, int64_t(n_boot) * n, draws);
    std::vector<double> boot(static_cast<size_t>(n_boot));
    for (int b = 0; b < n_boot; b++) {
        int64_t s = 0;
        for (int64_t k = 0; k < n; k++) s += vic[size_t(draws[size_t(b * n + k)])] ? 1 : 0;
        boot[size_t(b)] = double(s) / double(n);
    }
    int64_t tot = 0;
    for (auto v : vic) tot += v ? 1 : 0;
    const std::vector<double> q = np_percentiles(boot, {16.0, 84.0});
    return {double(tot) / double(n), q[0], q[1]};
}

std::vector<uint8_t> distinct_mask(const VoidCatalogue& cat, const std::vector<uint8_t>& sample) {
    const size_t nv = cat.size();
    std::vector<uint8_t> out(nv, 0);
    bool any = false;
    for (auto s : sample) any = any || s;
    std::vector<size_t> rows;
    for (size_t i = 0; i < nv; i++)
        if (cat.well_resolved[i] && std::isfinite(cat.r_eff_mpc[i])) rows.push_back(i);
    if (rows.empty() || !any) return out;
    std::vector<Cell> rc;
    std::vector<float> rd;
    std::vector<double> rv, re;
    const float fcell = float(cat.frame.cell_mpc);
    for (size_t i : rows) {
        rc.push_back(cat.coords[i]);
        rd.push_back(cat.delta_values[i]);
        rv.push_back(cat.r_v_cells[i]);
        re.push_back(double(cat.r_eff_mpc[i] / fcell));
    }
    const std::vector<uint8_t> keep = distinct_voids(rc, rd, rv, re, cat.frame);
    for (size_t t = 0; t < rows.size(); t++)
        if (keep[t] && sample[rows[t]]) out[rows[t]] = 1;
    return out;
}

std::vector<double> r_v_mpc_of(const VoidCatalogue& cat, const std::string& definition) {
    const std::vector<double>* cells = definition == "crossing" ? &cat.r_v_cells
                                     : definition == "delta08" ? &cat.r_v_delta08_cells
                                     : definition == "ridge" ? &cat.r_v_ridge_cells : nullptr;
    if (!cells) throw std::invalid_argument("R_v definition must be crossing, delta08 or ridge, got '" + definition + "'");
    std::vector<double> out(cells->size());
    for (size_t i = 0; i < out.size(); i++) out[i] = (*cells)[i] * cat.frame.cell_mpc;
    return out;
}

std::vector<double> r_eff_mpc_of(const VoidCatalogue& cat) {
    std::vector<double> out(cat.size());
    for (size_t i = 0; i < out.size(); i++) out[i] = double(cat.r_eff_mpc[i]);
    return out;
}

}  // namespace lamina
