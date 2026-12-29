#include "voids.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

#include <gsl/gsl_eigen.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>

#include "ball_mean.h"
#include "local_extrema.h"
#include "ndfilter.h"
#include "numpy_ops.h"
#include "pairwise_omp.h"
#include "shells.h"
#include "smooth3d.h"
#include "spectral.h"
#include "spectrum3d.h"
#include "util.h"

namespace lamina {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The distance in cells from cell c's centre to the nearest face of a region of n cells, less half a cell: the
// largest radius whose samples stay between the outermost cell centres.
double inner_reach(const Cell& c, const Frame& f) {
    double r = std::numeric_limits<double>::infinity();
    for (int a = 0; a < f.dim; a++) r = std::min(r, double(std::min(c[size_t(a)], f.n - 1 - c[size_t(a)])));
    return r;
}

std::array<double, 3> centre_frac(const Cell& c, const Frame& f) {
    std::array<double, 3> out{0, 0, 0};
    for (int a = 0; a < f.dim; a++) out[size_t(a)] = (double(c[size_t(a)]) + 0.5) / double(f.n);
    return out;
}

// The first column j >= 1 with prof[j] >= level when prof[0] is below it, interpolated from column j - 1
// (void_radius.first_up); NaN when there is none.
double first_up(const std::vector<double>& prof, const std::vector<double>& r_all, double level) {
    if (!(prof[0] < level)) return kNaN;
    for (size_t j = 1; j < prof.size(); j++) {
        if (prof[j] >= level) {
            const double pr = r_all[j - 1], pv = prof[j - 1], v = prof[j];
            return pr + (r_all[j] - pr) * (level - pv) / (v - pv);
        }
    }
    return kNaN;
}

// how far apart two cells are, in cells, the short way round a periodic box
double cells_apart(const Cell& p, const Cell& q, const Frame& fr) {
    const double n = double(fr.n);
    double ss = 0.0;
    for (int a = 0; a < 3; a++) {
        double d = double(p[size_t(a)]) - double(q[size_t(a)]);
        if (fr.periodic) d -= n * std::nearbyint(d / n);
        ss = a == 0 ? d * d : ss + d * d;
    }
    return std::sqrt(ss);
}

// pipeline._enclosed_contrast for one row: Delta(<r) at every radius of r_all (r_all[0] first) from the shell values
// 'prof', delta linear in r between the shells and r^2 dr integrated exactly over each piece.
void enclosed_contrast(const std::vector<double>& r_all, const std::vector<double>& prof, std::vector<double>& out) {
    const size_t k = r_all.size();
    out.assign(k, 0.0);
    out[0] = prof[0];
    double cum = 0.0;
    for (size_t j = 0; j + 1 < k; j++) {
        const double a = r_all[j], b = r_all[j + 1];
        const double va = prof[j], vb = prof[j + 1];
        const double d3 = (std::pow(b, 3.0) - std::pow(a, 3.0)) / 3.0;
        const double slope = (vb - va) / (b - a);
        const double piece = va * d3 + slope * ((std::pow(b, 4.0) - std::pow(a, 4.0)) / 4.0 - a * d3);
        cum = j == 0 ? piece : cum + piece;
        out[j + 1] = 3.0 * cum / std::pow(b, 3.0);
    }
}

// The 2D analogue: Delta(<r) = 2 / r^2 int delta r dr.
void enclosed_contrast_2d(const std::vector<double>& r_all, const std::vector<double>& prof, std::vector<double>& out) {
    const size_t k = r_all.size();
    out.assign(k, 0.0);
    out[0] = prof[0];
    double cum = 0.0;
    for (size_t j = 0; j + 1 < k; j++) {
        const double a = r_all[j], b = r_all[j + 1];
        const double va = prof[j], vb = prof[j + 1];
        const double d2 = (b * b - a * a) / 2.0;
        const double slope = (vb - va) / (b - a);
        const double piece = va * d2 + slope * ((std::pow(b, 3.0) - std::pow(a, 3.0)) / 3.0 - a * d2);
        cum = j == 0 ? piece : cum + piece;
        out[j + 1] = 2.0 * cum / (b * b);
    }
}

// Symmetric eigen-decomposition (ascending values; vectors as columns, each signed so that its largest component
// is positive: LAPACK's signs are arbitrary, so a fixed rule makes the files comparable).
struct Eigen {
    gsl_eigen_symmv_workspace* ws;
    gsl_matrix* m;
    gsl_vector* val;
    gsl_matrix* vec;
    int dim;
    explicit Eigen(int d) : dim(d) {
        ws = gsl_eigen_symmv_alloc(static_cast<size_t>(d));
        m = gsl_matrix_alloc(size_t(d), size_t(d));
        val = gsl_vector_alloc(static_cast<size_t>(d));
        vec = gsl_matrix_alloc(size_t(d), size_t(d));
    }
    ~Eigen() {
        gsl_eigen_symmv_free(ws);
        gsl_matrix_free(m);
        gsl_vector_free(val);
        gsl_matrix_free(vec);
    }
    void solve(const double* h, std::array<double, 3>& ev, std::array<double, 9>& evec) {
        for (int r = 0; r < dim; r++)
            for (int c = 0; c < dim; c++) gsl_matrix_set(m, size_t(r), size_t(c), h[r * 3 + c]);
        gsl_eigen_symmv(m, val, vec, ws);
        gsl_eigen_symmv_sort(val, vec, GSL_EIGEN_SORT_VAL_ASC);
        ev = {kNaN, kNaN, kNaN};
        evec.fill(0.0);
        for (int c = 0; c < dim; c++) {
            ev[size_t(c)] = gsl_vector_get(val, size_t(c));
            int big = 0;
            for (int r = 1; r < dim; r++)
                if (std::fabs(gsl_matrix_get(vec, size_t(r), size_t(c))) > std::fabs(gsl_matrix_get(vec, size_t(big), size_t(c)))) big = r;
            const double sgn = gsl_matrix_get(vec, size_t(big), size_t(c)) < 0 ? -1.0 : 1.0;
            for (int r = 0; r < dim; r++) evec[size_t(r * 3 + c)] = sgn * gsl_matrix_get(vec, size_t(r), size_t(c));
        }
    }
};

// The Hessian (row-major 3x3) of a region's smoothed field at a cell by central differences, the edge reflected
// (scipy's 'reflect': the cell beyond the face is the face cell).
void hessian_fd(const Grid<float>& f, const Cell& c, double* h) {
    const int dim = f.dim;
    auto at = [&](int64_t i, int64_t j, int64_t k) {
        int64_t idx[3] = {i, j, k};
        for (int a = 0; a < dim; a++) idx[a] = extend_index(idx[a], f.extent(a), Edge::reflect);
        return double(f(idx[0], idx[1], dim == 3 ? idx[2] : 0));
    };
    for (int a = 0; a < 9; a++) h[a] = 0.0;
    for (int a = 0; a < dim; a++)
        for (int b = a; b < dim; b++) {
            Cell p = c, q = c, r = c, s = c;
            double v;
            if (a == b) {
                p[size_t(a)] += 1;
                q[size_t(a)] -= 1;
                v = at(p[0], p[1], p[2]) - 2.0 * at(c[0], c[1], c[2]) + at(q[0], q[1], q[2]);
            } else {
                p[size_t(a)] += 1, p[size_t(b)] += 1;
                q[size_t(a)] += 1, q[size_t(b)] -= 1;
                r[size_t(a)] -= 1, r[size_t(b)] += 1;
                s[size_t(a)] -= 1, s[size_t(b)] -= 1;
                v = (at(p[0], p[1], p[2]) - at(q[0], q[1], q[2]) - at(r[0], r[1], r[2]) + at(s[0], s[1], s[2])) / 4.0;
            }
            h[a * 3 + b] = h[b * 3 + a] = v;
        }
}

// raw_radius.recentre_cells: each cell moves to the minimum of 'field' within its search ball (periodic; a region
// keeps the ball inside itself). Search radii below a cell (or NaN) keep the cell. Python scans the ball's offsets
// nearest first (stable among equal distances, which are in lexicographic order), and argmin keeps the first of equal
// minima; one pass over the ball's cube keeping the least (value, distance, offset) gives the same cell without
// holding every radius's offset list (Python's cache, some 4 MB per large void).
std::vector<Cell> recentre_cells(const Grid<float>& field, const std::vector<Cell>& cells,
                                 const std::vector<double>& search, const Frame& fr) {
    std::vector<Cell> out = cells;
    const int64_t n = fr.n;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < cells.size(); i++) {
        const double r = std::isfinite(search[i]) ? std::min(search[i], 0.25 * double(n)) : 0.0;
        if (!(r >= 1.0)) continue;
        const double rad = py_round(r, 1);
        const int64_t m = int64_t(std::floor(rad + 1e-9));
        const int64_t mk = fr.dim == 3 ? m : 0;
        const Cell& c0 = cells[i];
        auto at = [&](const Cell& c) { return field(c[0], c[1], fr.dim == 3 ? c[2] : 0); };
        float best = at(c0);                    // the offset (0, 0, 0) comes first
        int64_t best_s = 0;
        Cell bestc = c0;
        for (int64_t di = -m; di <= m; di++)
            for (int64_t dj = -m; dj <= m; dj++)
                for (int64_t dk = -mk; dk <= mk; dk++) {
                    const int64_t sq = di * di + dj * dj + dk * dk;
                    if (sq == 0 || double(sq) > rad * rad + 1e-9) continue;
                    const int64_t o[3] = {di, dj, dk};
                    Cell c{0, 0, 0};
                    bool inside = true;
                    for (int a = 0; a < fr.dim; a++) {
                        const int64_t v = c0[size_t(a)] + o[a];
                        if (fr.periodic) c[size_t(a)] = py_mod(v, n);
                        else if (v < 0 || v >= n) inside = false;
                        else c[size_t(a)] = v;
                    }
                    if (!inside) continue;
                    const float v = at(c);
                    // nearer wins a tie; at the same distance the earlier offset (this loop's order) already holds it
                    if (v < best || (v == best && sq < best_s)) {
                        best = v;
                        best_s = sq;
                        bestc = c;
                    }
                }
        out[i] = bestc;
    }
    return out;
}

// out[k] = one value of gaussian_filter's pass over 'n' lines side by side, rows[t] the lines' values at t - s1 from it
void weigh_rows(const float* const* rows, const std::vector<double>& w, int64_t n, bool fma, std::vector<double>& acc, float* out) {
    const int64_t s1 = int64_t(w.size()) / 2;
    acc.resize(static_cast<size_t>(n));
    double* const a = acc.data();
    for (int64_t k = 0; k < n; k++) a[k] = double(rows[s1][k]) * w[size_t(s1)];
    for (int64_t j = s1; j >= 1; j--) {
        const float* const lo = rows[s1 - j];
        const float* const hi = rows[s1 + j];
        const double wj = w[size_t(s1 - j)];
        if (fma) for (int64_t k = 0; k < n; k++) a[k] = std::fma(double(lo[k]) + double(hi[k]), wj, a[k]);
        else for (int64_t k = 0; k < n; k++) a[k] = a[k] + (double(lo[k]) + double(hi[k])) * wj;
    }
    for (int64_t k = 0; k < n; k++) out[k] = float(a[k]);
}

// recentre_cells(gaussian_filter(raw, sigma), ...) of a 3D grid, the smoothing worked in the search balls alone, a plane
// of a ball at a time (each pass rounded to float32 as the filter's, so the values are the filter's)
std::vector<Cell> recentre_smoothed(const Grid<float>& raw, double sigma, const std::vector<Cell>& cells,
                                    const std::vector<double>& search, const Frame& fr) {
    std::vector<Cell> out = cells;
    const int64_t n = fr.n;
    const std::vector<double> w = sigma > 0 ? gaussian_weights(sigma) : std::vector<double>{1.0};
    const int64_t s1 = int64_t(w.size()) / 2;
    const Edge edge = fr.periodic ? Edge::wrap : Edge::reflect;
    const bool fma = scipy_fma();
#pragma omp parallel
    {
        std::vector<float> in, first, second, line, third;
        std::vector<const float*> rows(w.size());
        std::vector<double> acc;
#pragma omp for schedule(dynamic, 1)
        for (size_t v = 0; v < cells.size(); v++) {
            const double r = std::isfinite(search[v]) ? std::min(search[v], 0.25 * double(n)) : 0.0;
            if (!(r >= 1.0)) continue;
            const double rad = py_round(r, 1);
            const int64_t most = int64_t(std::floor(rad * rad + 1e-9)), m = int64_t(std::floor(rad + 1e-9));
            const Cell& c0 = cells[v];
            // the smoothed plane c0[0] + di over |dj|, |dk| <= h: third[(dj + h) (2 h + 1) + dk + h]
            auto plane = [&](int64_t di, int64_t h) {
                const int64_t side = 2 * h + 1, wide = side + 2 * s1;
                in.resize(size_t(int64_t(w.size()) * wide));
                first.resize(size_t(wide * wide));
                second.resize(size_t(side * wide));
                third.resize(size_t(side * side));
                for (int64_t j = 0; j < wide; j++) {
                    const int64_t y = extend_index(c0[1] + j - h - s1, n, edge);
                    for (int64_t t = -s1; t <= s1; t++) {
                        const float* const from = &raw.v[size_t(raw.idx(extend_index(c0[0] + di + t, n, edge), y, 0))];
                        float* const to = &in[size_t((t + s1) * wide)];
                        const int64_t z0 = c0[2] - h - s1;
                        if (z0 >= 0 && z0 + wide <= n) std::copy_n(from + z0, wide, to);
                        else for (int64_t k = 0; k < wide; k++) to[k] = from[extend_index(z0 + k, n, edge)];
                        rows[size_t(t + s1)] = to;
                    }
                    weigh_rows(rows.data(), w, wide, fma, acc, &first[size_t(j * wide)]);
                }
                for (int64_t j = 0; j < side; j++) {
                    for (int64_t t = 0; t <= 2 * s1; t++) rows[size_t(t)] = &first[size_t((j + t) * wide)];
                    weigh_rows(rows.data(), w, wide, fma, acc, &second[size_t(j * wide)]);
                }
                for (int64_t j = 0; j < side; j++) {
                    for (int64_t t = 0; t <= 2 * s1; t++) rows[size_t(t)] = &second[size_t(j * wide + t)];
                    weigh_rows(rows.data(), w, side, fma, acc, &third[size_t(j * side)]);
                }
            };
            auto root = [](int64_t q) {                  // the largest whole number whose square is at most q
                int64_t a = int64_t(std::sqrt(double(q)));
                while (a * a > q) a--;
                while ((a + 1) * (a + 1) <= q) a++;
                return a;
            };
            plane(0, 0);
            float best = third[0];                       // the offset (0, 0, 0) comes first
            int64_t best_s = 0;
            Cell bestc = c0;
            for (int64_t di = -m; di <= m; di++) {
                const int64_t x = c0[0] + di;
                if (di * di > most || (!fr.periodic && (x < 0 || x >= n))) continue;
                const int64_t h = root(most - di * di), side = 2 * h + 1;
                plane(di, h);
                for (int64_t dj = -h; dj <= h; dj++) {
                    const int64_t y = c0[1] + dj;
                    if (!fr.periodic && (y < 0 || y >= n)) continue;
                    int64_t k0 = -root(most - di * di - dj * dj), k1 = -k0;
                    if (!fr.periodic) k0 = std::max(k0, -c0[2]), k1 = std::min(k1, n - 1 - c0[2]);
                    const float* const row = &third[size_t((dj + h) * side + h)];
                    int any = 0;
                    for (int64_t k = k0; k <= k1; k++) any |= row[k] <= best;
                    if (!any) continue;
                    for (int64_t dk = k0; dk <= k1; dk++) {
                        const int64_t sq = di * di + dj * dj + dk * dk;
                        // nearer wins a tie; at the same distance the earlier offset (this loop's order) already holds it
                        if (sq && (row[dk] < best || (row[dk] == best && sq < best_s))) {
                            best = row[dk];
                            best_s = sq;
                            bestc = {py_mod(x, n), py_mod(y, n), py_mod(c0[2] + dk, n)};
                        }
                    }
                }
            }
            out[v] = bestc;
        }
    }
    return out;
}

// The maxima (box of 'footprint') of the potential of the smoothed contrast. Without the modes that the smoothing left
// empty first; where a cell is within that potential's rounding of being a maximum or of not being one, with all of them.
// spec: the contrast's transform with every mode, used up, when there is one.
void potential_maxima_of(const Grid<float>& delta_s, double sigma, const Frame& fr, double rho_bar, int footprint, Fourier3D* spec,
                         Extrema& out) {
    const int64_t n0 = delta_s.n0, n1 = delta_s.n1, n2 = delta_s.n2, n = delta_s.size();
    out.field = "potential";
    out.kind = "maxima";
    out.coords.clear(), out.values.clear();
    std::unique_ptr<float[]> phi(new float[size_t(n)]);         // (every value written: no zero fill)
    const float all = -std::numeric_limits<float>::infinity();
    bool sure = false;
    if (sigma > 0 && !spec) {
        const double left = potential_of_smoothed(delta_s, sigma, fr.cell_mpc, rho_bar, phi.get());
        float top = 0;
#pragma omp parallel for schedule(static) reduction(max : top)
        for (int64_t i = 0; i < n; i++) top = std::max(top, std::fabs(phi[size_t(i)]));
        // (two values, each off by at most a few times what was left out, and by its rounding)
        const float slack = 2 * (float(8 * left) + std::numeric_limits<float>::epsilon() * top);
        std::vector<Cell> near;
        sure = find_box_extrema<true>(phi.get(), n0, n1, n2, footprint, Edge::wrap, all, near, slack);
        for (const Cell& c : near)
            sure = sure && box_extremum<true>(phi.get(), n0, n1, n2, c, footprint, Edge::wrap) &&
                   box_extremum<true>(phi.get(), n0, n1, n2, c, footprint, Edge::wrap, -slack);
        if (sure) out.coords = std::move(near);
    }
    if (!sure) {
        if (spec) potential_of(*spec, n0, n1, n2, fr.cell_mpc, rho_bar, phi.get(), true);
        else potential_of_smoothed(delta_s, 0.0, fr.cell_mpc, rho_bar, phi.get());
        if (!find_box_extrema<true>(phi.get(), n0, n1, n2, footprint, Edge::wrap, all, out.coords)) {
            Grid<float> g(3, n0, n1, n2);
            std::copy_n(phi.get(), n, g.v.data());
            out.coords = local_extrema(g, footprint, true, true);
        }
    }
    for (const Cell& c : out.coords) out.values.push_back(phi[size_t((c[0] * n1 + c[1]) * n2 + c[2])]);
}

}  // namespace

VoidSettings python_settings() {
    VoidSettings s;
    s.size_rule = "curvature";
    s.underdense_only = false;
    s.ridge_rule = "global";
    s.hessian = "float";
    s.smoothing = "real";
    s.raw_algorithm = 1;
    return s;
}

bool python_rules(const VoidSettings& s) {
    return s.size_rule == "curvature" && s.gate_rule == "curvature" && !s.underdense_only && s.ridge_rule == "global" &&
           s.hessian == "float" && s.smoothing == "real" && s.raw_algorithm == 1;
}

int footprint_for(double sigma_cells) {
    return std::max(3, int(2 * py_round_int((1.1 * sigma_cells - 1.0) / 2.0) + 1));
}

SymmetricEigen::SymmetricEigen(int dim) : impl_(new Eigen(dim)) {}
SymmetricEigen::~SymmetricEigen() { delete static_cast<Eigen*>(impl_); }
void SymmetricEigen::solve(const double* h, std::array<double, 3>& ev, std::array<double, 9>& evec) {
    static_cast<Eigen*>(impl_)->solve(h, ev, evec);
}

float density_contrast_inplace(Grid<float>& rho) {
    const int64_t n = rho.size();
    const float* const v = rho.v.data();
    const float mean = pairwise_parallel<float>([v](int64_t i) { return v[i]; }, n) / float(n);
    if (mean == 0.0f) return mean;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) rho.v[size_t(i)] = (rho.v[size_t(i)] - mean) / mean;
    return mean;
}

std::vector<Cell> local_extrema(const Grid<float>& field, int footprint, bool periodic, bool maxima) {
    if (field.dim == 3) {
        std::vector<Cell> found;
        const Edge edge = periodic ? Edge::wrap : Edge::reflect;
        const float far = std::numeric_limits<float>::infinity();
        const float* f = field.v.data();
        if (maxima ? find_box_extrema<true>(f, field.n0, field.n1, field.n2, footprint, edge, -far, found)
                   : find_box_extrema<false>(f, field.n0, field.n1, field.n2, footprint, edge, far, found))
            return found;
    }
    Grid<float> box = field;
    box_extremum_filter(box, footprint, periodic ? Edge::wrap : Edge::reflect, maxima);
    // the cells in C order: each plane's own list, joined in plane order
    std::vector<std::vector<Cell>> planes(size_t(field.n0));
#pragma omp parallel for schedule(dynamic, 4)
    for (int64_t i = 0; i < field.n0; i++)
        for (int64_t j = 0; j < field.n1; j++)
            for (int64_t k = 0; k < field.n2; k++)
                if (field(i, j, k) == box(i, j, k)) planes[size_t(i)].push_back({i, j, field.dim == 3 ? k : 0});
    std::vector<Cell> out;
    size_t total = 0;
    for (const auto& p : planes) total += p.size();
    out.reserve(total);
    for (const auto& p : planes) out.insert(out.end(), p.begin(), p.end());
    if (field.dim == 2)                      // a 2D grid's cells are (i, j)
        for (auto& c : out) c[2] = 0;
    return out;
}

std::vector<Cell> window_minima(const Grid<float>& f, double half, bool periodic) {
    const int64_t k = std::max<int64_t>(1, int64_t(half));
    const std::vector<Cell> cells = local_extrema(f, int(2 * k + 1), periodic, false);
    const double t = half - double(k);
    if (!(t > 0)) return cells;
    // the faces lie t beyond the cube's outermost cells: a point there has 1, 2 or 3 coordinates between two cells
    const Edge edge = periodic ? Edge::wrap : Edge::reflect;
    const int64_t out = k + 1, k2 = f.dim == 3 ? out : 0;
    std::vector<uint8_t> keep(cells.size(), 1);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t v = 0; v < cells.size(); v++) {
        const Cell& c = cells[v];
        // (most are the least of the cells on both sides of the faces, and so of what lies between)
        if (box_extremum<false>(f.v.data(), f.n0, f.n1, f.n2, c, int(2 * out + 1), edge)) continue;
        const auto at = [&](int64_t a, int64_t b, int64_t d) {
            return double(f(extend_index(c[0] + a, f.n0, edge), extend_index(c[1] + b, f.n1, edge),
                            f.dim == 3 ? extend_index(c[2] + d, f.n2, edge) : 0));
        };
        const double v0 = at(0, 0, 0);
        for (int64_t a = -out; a <= out && keep[v]; a++)
            for (int64_t b = -out; b <= out && keep[v]; b++)
                for (int64_t d = -k2; d <= k2; d++) {
                    const int64_t o[3] = {a, b, d};
                    if (std::abs(a) < out && std::abs(b) < out && std::abs(d) < out) continue;
                    double above = 0;                        // the point's value less the minimum's (0 over a flat bottom)
                    for (int m = 0; m < 8; m++) {            // the cells around the point: each outer coordinate, or one cell in
                        double w = 1;
                        int64_t q[3] = {a, b, d};
                        for (int x = 0; x < 3; x++) {
                            const bool in = m >> x & 1, outer = std::abs(o[x]) == out;
                            if (outer) w *= in ? 1 - t : t, q[x] -= in ? (o[x] > 0 ? 1 : -1) : 0;
                            else if (in) w = 0;
                        }
                        if (w > 0) above += w * (at(q[0], q[1], q[2]) - v0);
                    }
                    if (above < 0) {
                        keep[v] = 0;
                        break;
                    }
                }
    }
    std::vector<Cell> left;
    for (size_t v = 0; v < cells.size(); v++)
        if (keep[v]) left.push_back(cells[v]);
    return left;
}

double r_v_reach_cells(const VoidSettings& s, int64_t n) {
    const double sg = std::max(s.sigma_cells, 1.0);
    return std::max(std::min(s.rv_max_sigma * sg, 0.5 * double(n) - sg), 0.0);
}

void void_radii(const Grid<float>& delta_s, const Frame& fr, const VoidSettings& s, VoidCatalogue& cat) {
    const size_t nv = cat.size();
    cat.r_v_cells.assign(nv, kNaN);
    cat.r_v_delta08_cells.assign(nv, kNaN);
    cat.r_v_ridge_cells.assign(nv, kNaN);
    cat.r_half_cells.assign(nv, kNaN);
    const double step = s.rv_step_sigma * std::max(s.sigma_cells, 1.0);
    const double reach = r_v_reach_cells(s, fr.n);
    cat.reach_cells = reach;
    const int64_t nr = int64_t(reach / step);
    if (nr < 1) return;
    std::vector<double> r_all(size_t(nr + 1), 0.0);
    for (int64_t j = 1; j <= nr; j++) r_all[size_t(j)] = double(j) * step;
    const std::vector<double> dirs = shell_directions(s.rv_dirs, fr.dim);
    const bool global_ridge = s.ridge_rule == "global";
    if (!global_ridge && s.ridge_rule != "first_after_crossing") throw std::invalid_argument("unknown ridge rule " + s.ridge_rule);
#pragma omp parallel
    {
        std::vector<double> buf, prof, enc, rr;
#pragma omp for schedule(dynamic, 4)
        for (size_t v = 0; v < nv; v++) {
            const Cell& c = cat.coords[v];
            const double v0 = double(delta_s(c[0], c[1], fr.dim == 3 ? c[2] : 0));
            if (!(v0 < 0)) continue;                    // an overdense minimum has no underdense region
            int64_t k = nr;
            if (!fr.periodic) {                         // a region: only the shells inside it
                const double lim = inner_reach(c, fr);
                while (k > 0 && r_all[size_t(k)] > lim) k--;
                if (k < 1) continue;
            }
            const auto cen = centre_frac(c, fr);
            prof.assign(1, v0);
            int64_t jm = 0;
            // the shells from the centre outwards until the three radii are known: those farther out change none of them
            for (int64_t have = 0, most = k; have < most; k = have) {
                const int64_t to = global_ridge ? most : std::min(most, have + 8);
                for (int64_t j = have + 1; j <= to; j++) prof.push_back(shell_mean(delta_s, cen.data(), r_all[size_t(j)], dirs, buf));
                have = to;
                if (global_ridge) {                     // the largest shell mean (its first shell on ties)
                    jm = 1;
                    for (int64_t j = 2; j <= have; j++)
                        if (prof[size_t(j)] > prof[size_t(jm)]) jm = j;
                } else {                                // the first maximum at or beyond the crossing shell
                    int64_t j0 = 1;
                    while (j0 <= have && !(prof[size_t(j0)] >= 0.0)) j0++;
                    for (int64_t j = j0; j < have; j++)
                        if (prof[size_t(j)] >= prof[size_t(j - 1)] && prof[size_t(j)] > prof[size_t(j + 1)]) {
                            jm = j;
                            break;
                        }
                    if (jm == 0 && have < most) continue;
                }
                rr.assign(r_all.begin(), r_all.begin() + have + 1);
                if (fr.dim == 3) enclosed_contrast(rr, prof, enc);
                else enclosed_contrast_2d(rr, prof, enc);
                cat.r_v_delta08_cells[v] = first_up(enc, rr, s.rv_delta08);
                if (jm > 0 && (std::isfinite(cat.r_v_delta08_cells[v]) || !(v0 < s.rv_delta08))) most = have;
            }
            cat.r_v_cells[v] = first_up(prof, rr, 0.0);
            cat.r_half_cells[v] = first_up(prof, rr, 0.5 * v0);      // (crossed before the zero is)
            if (jm >= 1 && jm < k) {                    // the outermost shell is no ridge (truncated)
                const double f0 = prof[size_t(jm - 1)], f1 = prof[size_t(jm)], f2 = prof[size_t(jm + 1)];
                const double curv = f0 - 2.0 * f1 + f2;
                const double off = curv < 0 ? 0.5 * (f0 - f2) / curv : 0.0;
                cat.r_v_ridge_cells[v] = rr[size_t(jm)] + std::min(std::max(off, -0.5), 0.5) * step;
            }
        }
    }
}

// raw_algorithm 1, Python's: the enclosed mean from shells sampled in raw_dirs directions.
static RawRadii raw_radii_sampled(const Grid<float>& rho, const std::vector<Cell>& cells, const Frame& fr, const VoidSettings& s) {
    const size_t nv = cells.size();
    RawRadii out;
    out.r_cells.assign(nv, kNaN);
    out.min_enclosed.assign(nv, kNaN);
    out.never_below.assign(nv, 0);
    out.capped.assign(nv, 0);
    if (!nv) return out;
    const double step = s.raw_step_cells, level = s.raw_level;
    const double reach = s.raw_reach_frac * double(fr.n);
    const int64_t nr = int64_t(std::floor(reach / step + 1e-9));
    std::vector<double> radii(size_t(std::max<int64_t>(nr, 0)));
    for (int64_t j = 0; j < nr; j++) radii[size_t(j)] = double(j + 1) * step;
    const std::vector<double> dirs = shell_directions(s.raw_dirs, fr.dim);
    const int64_t block = s.raw_block;
#pragma omp parallel
    {
        std::vector<double> buf, sh, rr, prof, enc, D;
#pragma omp for schedule(dynamic, 1)
        for (size_t v = 0; v < nv; v++) {
            const Cell& c = cells[v];
            const auto cen = centre_frac(c, fr);
            const int64_t lim_n = fr.periodic ? nr : [&] {
                const double lim = inner_reach(c, fr);
                int64_t k = nr;
                while (k > 0 && radii[size_t(k - 1)] > lim) k--;
                return k;
            }();
            double last_r = 0.0;
            double last_v = sample_periodic(rho, cen.data()) - 1.0;
            double last_D = last_v, integ = 0.0, mind = last_D;
            double found = kNaN;
            for (int64_t a = 0; a < lim_n && !std::isfinite(found); a += block) {
                const int64_t k = std::min(block, lim_n - a);
                sh.resize(static_cast<size_t>(k));
                for (int64_t j = 0; j < k; j++) sh[size_t(j)] = shell_mean(rho, cen.data(), radii[size_t(a + j)], dirs, buf) - 1.0;
                rr.assign(size_t(k + 1), 0.0);
                prof.assign(size_t(k + 1), 0.0);
                rr[0] = last_r;
                prof[0] = last_v;
                for (int64_t j = 0; j < k; j++) {
                    rr[size_t(j + 1)] = radii[size_t(a + j)];
                    prof[size_t(j + 1)] = sh[size_t(j)];
                }
                if (fr.dim == 3) enclosed_contrast(rr, prof, enc);
                else enclosed_contrast_2d(rr, prof, enc);
                D.assign(size_t(k + 1), 0.0);
                D[0] = last_D;
                double tot = integ;
                double dmin = std::numeric_limits<double>::infinity();
                for (int64_t j = 1; j <= k; j++) {
                    const double r = rr[size_t(j)];
                    double part, Dj;
                    if (fr.dim == 3) {
                        part = enc[size_t(j)] * std::pow(r, 3.0) / 3.0;
                        tot = integ + part;
                        Dj = 3.0 * tot / std::pow(r, 3.0);
                    } else {
                        part = enc[size_t(j)] * (r * r) / 2.0;
                        tot = integ + part;
                        Dj = 2.0 * tot / (r * r);
                    }
                    D[size_t(j)] = Dj;
                    dmin = j == 1 ? Dj : std::min(dmin, Dj);
                }
                mind = std::min(mind, dmin);
                for (int64_t j = 1; j <= k; j++)
                    if (D[size_t(j - 1)] < level && D[size_t(j)] >= level) {
                        const double rlo = rr[size_t(j - 1)], dlo = D[size_t(j - 1)], dhi = D[size_t(j)];
                        found = rlo + (rr[size_t(j)] - rlo) * (level - dlo) / (dhi - dlo);
                        break;
                    }
                last_r = rr[size_t(k)];
                last_v = sh[size_t(k - 1)];
                last_D = D[size_t(k)];
                integ = tot;
            }
            out.r_cells[v] = found;
            out.min_enclosed[v] = mind;
            const bool rest = !std::isfinite(found);
            out.never_below[v] = rest && !(mind < level);
            out.capped[v] = rest && (mind < level);
        }
    }
    return out;
}

RawRadii raw_radii(const Grid<float>& rho, const std::vector<Cell>& cells, const Frame& fr, const VoidSettings& s) {
    if (s.raw_algorithm == 1) return raw_radii_sampled(rho, cells, fr, s);
    BallMean balls(rho, fr.periodic);
    return raw_radii(balls, cells, fr, s);
}

RawRadii raw_radii(BallMean& balls, const std::vector<Cell>& cells, const Frame& fr, const VoidSettings& s) {
    if (s.raw_algorithm != 2) throw std::invalid_argument("unknown raw radius algorithm " + std::to_string(s.raw_algorithm));
    const size_t nv = cells.size();
    RawRadii out;
    out.r_cells.assign(nv, kNaN);
    out.min_enclosed.assign(nv, kNaN);
    out.never_below.assign(nv, 0);
    out.capped.assign(nv, 0);
    const double step = s.raw_step_cells, level = s.raw_level;
    const int64_t nr = int64_t(std::floor(s.raw_reach_frac * double(fr.n) / step + 1e-9));
    if (nv && nr > 0) balls.prepare(double(nr) * step);
#pragma omp parallel
    {
        BallMean::Work work;
#pragma omp for schedule(dynamic, 1)
        for (size_t v = 0; v < nv; v++) {
            int64_t last = nr;
            if (!fr.periodic) {                          // a region: only the spheres inside it
                const double lim = inner_reach(cells[v], fr);
                while (last > 0 && double(last) * step > lim) last--;
            }
            double before = double(balls.at(cells[v])) - 1.0, least = before, found = kNaN;
            // spheres of 8, 16, 32, ... cells, until the radius lies in one
            int64_t j = 1;
            for (double wide = 8; j <= last && !std::isfinite(found); wide *= 2) {
                const int64_t to = std::min(last, int64_t(wide / step));
                if (to < j) continue;
                balls.gather(cells[v], double(to) * step, work);
                for (; j <= to; j++) {
                    const double r = double(j) * step, now = balls.mean(work, r) - 1.0;
                    least = std::min(least, now);
                    if (before < level && now >= level) {
                        found = r - step + step * (level - before) / (now - before);
                        break;
                    }
                    before = now;
                }
            }
            out.r_cells[v] = found;
            out.min_enclosed[v] = least;
            const bool rest = !std::isfinite(found);
            out.never_below[v] = rest && !(least < level);
            out.capped[v] = rest && least < level;
        }
    }
    return out;
}

std::vector<uint8_t> distinct_voids(const std::vector<Cell>& coords, const std::vector<float>& delta, const std::vector<double>& r,
                                    const Frame& fr, std::vector<int64_t>* by) {
    const size_t nv = coords.size();
    std::vector<size_t> order(nv);
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return double(delta[a]) < double(delta[b]); });
    std::vector<uint8_t> keep(nv, 0);
    std::vector<size_t> kept;
    if (by) by->assign(nv, -1);
    for (size_t i : order) {
        if (!std::isfinite(r[i])) continue;
        bool inside = false;
        for (size_t k : kept)
            if (cells_apart(coords[i], coords[k], fr) < r[k]) {
                inside = true;
                if (by) (*by)[i] = int64_t(k);
                break;
            }
        if (inside) continue;
        keep[i] = 1;
        kept.push_back(i);
    }
    return keep;
}

double half_reach(const VoidCatalogue& cat, size_t i) {
    if (std::isfinite(cat.r_half_cells[i])) return cat.r_half_cells[i];
    const double sigma = std::max(cat.settings.sigma_cells, 1.0), step = cat.settings.rv_step_sigma * sigma;
    const double lim = cat.frame.periodic ? cat.reach_cells : std::min(cat.reach_cells, inner_reach(cat.coords[i], cat.frame));
    return std::max(std::floor(lim / step) * step, window_half(sigma));
}

std::vector<uint8_t> distinct_resolved(const VoidCatalogue& cat, std::vector<int64_t>* by, std::vector<double>* claimed) {
    const size_t nv = cat.size();
    const bool measured = cat.settings.distinct_rule == "measured";
    if (!measured && cat.settings.distinct_rule != "fit") throw std::invalid_argument("unknown distinct rule " + cat.settings.distinct_rule);
    const float fcell = float(cat.frame.cell_mpc);
    std::vector<double> r(nv, kNaN);
    for (size_t i = 0; i < nv; i++) {
        if (!cat.well_resolved[i] || !std::isfinite(cat.r_eff_mpc[i])) continue;
        r[i] = std::fmin(cat.r_v_cells[i], double(cat.r_eff_mpc[i] / fcell));
        if (measured) r[i] = std::min(r[i], half_reach(cat, i));
    }
    std::vector<uint8_t> keep = distinct_voids(cat.coords, cat.delta_values, r, cat.frame, by);
    if (claimed) *claimed = std::move(r);
    return keep;
}

void smooth_catalogue_field(Grid<float>& g, double sigma, const Frame& fr, const std::string& smoothing) {
    if (smoothing != "fourier" && smoothing != "real") throw std::invalid_argument("unknown smoothing " + smoothing);
    if (smoothing == "fourier" && fr.periodic && g.dim == 3) gaussian_filter_fourier(g, sigma);
    else gaussian_smooth(g, sigma, fr.periodic ? Edge::wrap : Edge::reflect);
}

VoidCatalogue build_void_catalogue(Grid<float>& rho, const Frame& fr, const VoidSettings& s,
                                   const std::function<Grid<float>()>& reload, Extrema* potential_maxima) {
    VoidCatalogue cat;
    cat.frame = fr;
    cat.settings = s;
    const int dim = fr.dim;
    StageClock clock;
    // the raw density, kept for the raw radii (the float32 transforms' larger memory reads it again instead)
    const bool measures_raw = s.raw && reload;
    Grid<float> raw;
    if (measures_raw && dim == 3 && s.hessian == "double") {
        raw = large_grid<float>(dim, rho.n0, rho.n1, rho.n2);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < rho.size(); i++) raw.v[size_t(i)] = rho.v[size_t(i)];
    }
    // the smoothed density contrast, in place
    cat.density_mean = density_contrast_inplace(rho);
    clock.mark("contrast");
    smooth_catalogue_field(rho, s.sigma_cells, fr, s.smoothing);
    clock.mark("smooth");
    const Grid<float>& delta_s = rho;
    // its minima and the Hessian there
    std::vector<Cell> cand = s.window_rule == "sigma" ? window_minima(delta_s, window_half(s.sigma_cells), fr.periodic)
                                                         : local_extrema(delta_s, s.footprint, fr.periodic, false);
    clock.mark("minima");
    const size_t nc = cand.size();
    std::vector<double> H(nc * 9, 0.0);
    if (s.hessian != "double" && s.hessian != "float") throw std::invalid_argument("unknown Hessian precision " + s.hessian);
    if (fr.periodic) {
        Grid<float> phi;
        auto spectral = [&](auto& spec) {
            for (int a = 0; a < dim; a++)
                for (int b = a; b < dim; b++) {
                    const std::vector<double> d2 = spec.second_derivative_at(a, b, cand);
                    for (size_t i = 0; i < nc; i++) H[i * 9 + size_t(a * 3 + b)] = H[i * 9 + size_t(b * 3 + a)] = d2[i];
                }
            if (potential_maxima && dim == 3) phi = potential(spec, fr.cell_mpc, double(cat.density_mean));
        };
        if (s.hessian == "double" && dim == 3) {
            // the six second derivatives at the minima only, as sums over the lines and planes through them (of very many
            // minima, a light smoothing's, by transforms)
            std::unique_ptr<Fourier3D> spec;
            const std::vector<double> h6 = hessian_at_cells(delta_s, cand, &spec);
            static constexpr int kAb[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
            for (size_t i = 0; i < nc; i++)
                for (int c = 0; c < 6; c++)
                    H[i * 9 + size_t(kAb[c][0] * 3 + kAb[c][1])] = H[i * 9 + size_t(kAb[c][1] * 3 + kAb[c][0])] =
                        h6[i * 6 + size_t(c)];
            clock.mark("hessian");
            if (potential_maxima) {
                potential_maxima_of(delta_s, s.smoothing == "real" ? s.sigma_cells : 0.0, fr, double(cat.density_mean), s.footprint, spec.get(),
                                    *potential_maxima);
                clock.mark("potential_maxima");
            }
        } else if (s.hessian == "double") {
            SpectrumD spec(delta_s);
            spectral(spec);
        } else {
            Spectrum spec(delta_s);
            spectral(spec);
        }   // the transform's memory is freed before the potential's maxima are searched
        if (!(s.hessian == "double" && dim == 3)) clock.mark("hessian");
        if (phi.size()) {
            potential_maxima->field = "potential";
            potential_maxima->kind = "maxima";
            potential_maxima->coords = local_extrema(phi, s.footprint, true, true);
            potential_maxima->values.clear();
            for (const Cell& c : potential_maxima->coords) potential_maxima->values.push_back(phi(c[0], c[1], c[2]));
            clock.mark("potential_maxima");
        }
    } else {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nc; i++) hessian_fd(delta_s, cand[i], &H[i * 9]);
    }
    std::vector<std::array<double, 3>> ev(nc);
    std::vector<std::array<double, 9>> evec(nc);
#pragma omp parallel
    {
        Eigen eig(dim);
#pragma omp for schedule(static)
        for (size_t i = 0; i < nc; i++) eig.solve(&H[i * 9], ev[i], evec[i]);
    }
    // the eigenvalue criterion
    for (size_t i = 0; i < nc; i++) {
        bool keep = true;
        double sum = 0.0;
        for (int a = 0; a < dim; a++) {
            if (std::isnan(ev[i][size_t(a)])) keep = false;
            sum = a == 0 ? ev[i][size_t(a)] : sum + ev[i][size_t(a)];
        }
        if (s.criterion == "positive") {
            for (int a = 0; a < dim; a++) keep = keep && ev[i][size_t(a)] > 0;
        } else if (s.criterion == "trace") {
            keep = keep && sum > 0;
        }
        if (!keep) continue;
        cat.coords.push_back(cand[i]);
        cat.eigenvalues.push_back(ev[i]);
        cat.eigenvectors.push_back(evec[i]);
    }
    const size_t nv = cat.size();
    // shapes (fields.calculate_shape_parameters)
    cat.axis_ratios.assign(nv, {kNaN, kNaN});
    cat.bbks.assign(nv, {kNaN, kNaN});
    for (size_t i = 0; i < nv; i++) {
        const auto& e = cat.eigenvalues[i];
        if (dim == 3) {
            const double l1 = e[0], l2 = e[1], l3 = e[2];
            const double trace = l1 + l2 + l3;
            if (trace > 1e-12) {
                cat.bbks[i][0] = (l3 - l1) / (2 * trace);
                cat.bbks[i][1] = (l1 - 2 * l2 + l3) / (2 * trace);
            }
            if (l1 > 1e-12) {
                const double a = 1.0 / std::sqrt(l1), b = 1.0 / std::sqrt(l2), c = 1.0 / std::sqrt(l3);
                const double b_a = b / a, c_a = c / a;
                if (c_a >= 0 && c_a <= b_a && b_a <= 1.0) cat.axis_ratios[i] = {b_a, c_a};
            }
        } else if (e[0] > 1e-12) {
            const double b_a = (1.0 / std::sqrt(e[1])) / (1.0 / std::sqrt(e[0]));
            if (b_a >= 0 && b_a <= 1.0) cat.axis_ratios[i] = {b_a, kNaN};
        }
    }
    // values, deep, ellipsoid fits (pipeline._ellipsoid_fits)
    const double cell = fr.cell_mpc;
    const double sigma_mpc = std::max(s.sigma_cells, 1.0) * cell;
    const double min_axis = s.min_axis_cells * cell;
    const double max_axis = std::min(s.max_axis_sigma * sigma_mpc, s.max_axis_box_frac * fr.box_mpc());
    // the semi-axes cell sqrt(depth_factor |delta| / lambda): half_depth 1, zero_crossing 2; curvature 2 cell / sqrt(lambda)
    const double depth_factor = s.size_rule == "half_depth" ? 1.0 : s.size_rule == "zero_crossing" ? 2.0 : 0.0;
    if (depth_factor == 0.0 && s.size_rule != "curvature") throw std::invalid_argument("unknown size rule " + s.size_rule);
    const bool gate_on_size = s.gate_rule == "size";
    if (!gate_on_size && s.gate_rule != "curvature") throw std::invalid_argument("unknown gate rule " + s.gate_rule);
    cat.delta_values.resize(nv);
    cat.deep.resize(nv);
    cat.edge.assign(nv, 0);
    cat.well_resolved.assign(nv, 0);
    cat.semi_axes.assign(nv, {0, 0, 0});
    cat.orientations.assign(nv, {});
    cat.ellipticity.assign(nv, 0.0f);
    cat.prolateness.assign(nv, 0.0f);
    cat.positions_mpc.resize(nv);
    for (size_t i = 0; i < nv; i++) {
        const Cell& c = cat.coords[i];
        cat.delta_values[i] = delta_s(c[0], c[1], dim == 3 ? c[2] : 0);
        cat.deep[i] = cat.delta_values[i] < float(s.deep_threshold);
        if (!fr.periodic) cat.edge[i] = inner_reach(c, fr) + 0.5 < 2.0 * s.sigma_cells;
        const float fcell = float(cell);
        cat.positions_mpc[i] = {float(c[0]) * fcell, float(c[1]) * fcell, dim == 3 ? float(c[2]) * fcell : 0.0f};
        const auto& e = cat.eigenvalues[i];
        double eabs[3];
        int order[3] = {0, 1, 2};
        bool tiny = false;
        for (int a = 0; a < dim; a++) {
            tiny = tiny || std::fabs(e[size_t(a)]) < 1e-10;
            eabs[a] = std::fabs(e[size_t(a)]) + 1e-12;
        }
        std::stable_sort(order, order + dim, [&](int x, int y) { return eabs[x] < eabs[y]; });
        double axes[3] = {0, 0, 0}, curv[3] = {0, 0, 0};
        double amin = std::numeric_limits<double>::infinity(), amax = -amin;
        const double depth = depth_factor * std::fabs(double(cat.delta_values[i]));
        for (int a = 0; a < dim; a++) {
            curv[a] = 2.0 * cell / std::sqrt(eabs[order[a]]);
            axes[a] = depth_factor > 0 ? cell * std::sqrt(depth / eabs[order[a]]) : curv[a];
            const double g = gate_on_size ? axes[a] : curv[a];
            amin = std::min(amin, g);
            amax = std::max(amax, g);
        }
        const double ratio = gate_on_size ? axes[0] / axes[dim - 1] : curv[0] / curv[dim - 1];
        const bool ok = !tiny && !(s.underdense_only && !(cat.delta_values[i] < 0.0f)) && !(amin < min_axis) &&
                        !(amax > max_axis) && !(ratio > s.max_axis_ratio);
        if (!ok) continue;
        cat.well_resolved[i] = 1;
        for (int a = 0; a < dim; a++) {
            cat.semi_axes[i][size_t(a)] = float(axes[a]);
            for (int r = 0; r < 3; r++)
                cat.orientations[i][size_t(r * 3 + a)] = float(cat.eigenvectors[i][size_t(r * 3 + order[a])]);
        }
        const double a = axes[0], b = axes[1], cc = axes[dim - 1];
        cat.ellipticity[i] = float(1 - cc / a);
        if (dim == 3) {
            const double d2 = a * a - cc * cc;
            cat.prolateness[i] = float(d2 > 1e-12 ? (a * a - b * b) / d2 : 0.0);
        }
    }
    clock.mark("eigen_shapes");
    // the radii on the smoothed contrast
    void_radii(delta_s, fr, s, cat);
    clock.mark("radii");
    // R_eff = (a b c)^(1/3) of the resolved ellipsoid (sqrt(a b) in 2D), float32 as catalog.r_eff_mpc
    cat.r_eff_mpc.assign(nv, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = 0; i < nv; i++) {
        if (!cat.well_resolved[i]) continue;
        const auto& ax = cat.semi_axes[i];
        cat.r_eff_mpc[i] = dim == 3 ? std::pow(ax[0] * ax[1] * ax[2], float(1.0 / 3.0)) : std::pow(ax[0] * ax[1], 0.5f);
    }
    // the distinct voids (catalog.distinct_mask over the resolved voids with an R_eff; sample: those with an R_v)
    std::vector<int64_t> by;
    std::vector<double> claimed;
    cat.distinct = distinct_resolved(cat, &by, &claimed);
    std::vector<int64_t> far(nv, 0);
    for (size_t i = 0; i < nv; i++) {
        if (cat.distinct[i] && !std::isfinite(cat.r_v_cells[i] * cell)) cat.distinct[i] = 0;
        if (by[i] < 0 || !std::isfinite(cat.r_v_cells[i])) continue;
        const size_t k = size_t(by[i]);
        if (cells_apart(cat.coords[i], cat.coords[k], fr) < half_reach(cat, k)) continue;
        cat.n_far_claimed++;
        if (++far[k] > cat.n_far_most) cat.n_far_most = far[k], cat.far_most_cells = claimed[k];
    }
    // the raw-density delta08 radius of the well-resolved voids, about the minimum and about the re-centred centre
    cat.raw_measured.assign(nv, 0);
    cat.raw_r_cells.assign(nv, kNaN);
    cat.raw_min_enclosed.assign(nv, kNaN);
    cat.raw_never_below.assign(nv, 0);
    cat.raw_capped.assign(nv, 0);
    cat.rc_r_cells.assign(nv, kNaN);
    cat.rc_min_enclosed.assign(nv, kNaN);
    cat.rc_offset_cells.assign(nv, kNaN);
    cat.rc_never_below.assign(nv, 0);
    cat.rc_capped.assign(nv, 0);
    cat.rc_rule.assign(nv, 0);
    cat.rc_coords = cat.coords;
    if (measures_raw) {
        std::vector<size_t> rows;
        for (size_t i = 0; i < nv; i++)
            if (cat.well_resolved[i]) rows.push_back(i);
        if (!rows.empty()) {
            if (!raw.size()) {
                raw = reload();
                clock.mark("reload");
            }
            std::vector<Cell> cells;
            for (size_t i : rows) cells.push_back(cat.coords[i]);
            BallMean balls(raw, fr.periodic);
            const auto radii_of = [&](const std::vector<Cell>& at) {
                return s.raw_algorithm == 1 ? raw_radii_sampled(raw, at, fr, s) : raw_radii(balls, at, fr, s);
            };
            const RawRadii base = radii_of(cells);
            clock.mark("raw_radii");
            for (size_t t = 0; t < rows.size(); t++) {
                const size_t i = rows[t];
                cat.raw_measured[i] = 1;
                cat.raw_r_cells[i] = base.r_cells[t];
                cat.raw_min_enclosed[i] = base.min_enclosed[t];
                cat.raw_never_below[i] = base.never_below[t];
                cat.raw_capped[i] = base.capped[t];
            }
            if (s.recentre) {
                // raw_radius.recentred_radii_cells: search half the uncentred radius (else half the crossing R_v)
                Grid<float> smoothed;                    // (2D; in 3D only the search balls are smoothed)
                if (dim != 3) {
                    smoothed = raw;
                    gaussian_filter(smoothed, s.rc_smooth_cells, fr.periodic ? Edge::wrap : Edge::reflect);
                }
                const size_t m = rows.size();
                std::vector<int8_t> rule(m, 0);
                std::vector<double> search(m, kNaN);
                for (size_t t = 0; t < m; t++) {
                    const double r0 = base.r_cells[t], fb = cat.r_v_cells[rows[t]];
                    rule[t] = std::isfinite(r0) ? 1 : (std::isfinite(fb) ? 2 : 0);
                    search[t] = s.rc_search_frac * (rule[t] == 1 ? r0 : rule[t] == 2 ? fb : kNaN);
                }
                std::vector<Cell> cur = cells;
                RawRadii got = base;                     // of each void at its cell in 'cur'
                std::vector<size_t> active;
                for (size_t t = 0; t < m; t++)
                    if (rule[t] > 0) active.push_back(t);
                for (int it = 0; it < std::max(s.rc_iter, 1) && !active.empty(); it++) {
                    std::vector<Cell> ac;
                    std::vector<double> as;
                    for (size_t t : active) {
                        ac.push_back(cur[t]);
                        as.push_back(search[t]);
                    }
                    const std::vector<Cell> nw = dim == 3 ? recentre_smoothed(raw, s.rc_smooth_cells, ac, as, fr)
                                                          : recentre_cells(smoothed, ac, as, fr);
                    std::vector<size_t> moved;
                    std::vector<Cell> mc;
                    for (size_t u = 0; u < active.size(); u++)
                        if (nw[u] != cur[active[u]]) {
                            moved.push_back(active[u]);
                            mc.push_back(nw[u]);
                        }
                    active = moved;
                    if (active.empty()) break;
                    for (size_t u = 0; u < active.size(); u++) cur[active[u]] = mc[u];
                    const RawRadii again = radii_of(mc);
                    for (size_t u = 0; u < active.size(); u++) {
                        const size_t t = active[u];
                        if (std::isfinite(again.r_cells[u])) search[t] = s.rc_search_frac * again.r_cells[u];
                        got.r_cells[t] = again.r_cells[u];
                        got.min_enclosed[t] = again.min_enclosed[u];
                        got.never_below[t] = again.never_below[u];
                        got.capped[t] = again.capped[u];
                    }
                }
                for (size_t t = 0; t < m; t++) {
                    const size_t i = rows[t];
                    cat.rc_r_cells[i] = got.r_cells[t];
                    cat.rc_min_enclosed[i] = got.min_enclosed[t];
                    cat.rc_never_below[i] = got.never_below[t];
                    cat.rc_capped[i] = got.capped[t];
                    cat.rc_rule[i] = rule[t];
                    cat.rc_coords[i] = cur[t];
                    cat.rc_offset_cells[i] = cells_apart(cur[t], cells[t], fr);
                }
                clock.mark("recentre");
            }
        }
    }
    return cat;
}

}  // namespace lamina
