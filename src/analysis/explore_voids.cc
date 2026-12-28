// The Explore map's voids without Qt: see explore_voids.h.
#include "explore_voids.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include "util.h"
#include "voids.h"

namespace lamina::explore {

namespace json = boost::json;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double num_or_nan(const json::value& v) { return v.is_number() ? v.to_number<double>() : kNaN; }

const json::array* arr(const json::object& o, const char* k) {
    const json::value* v = o.if_contains(k);
    return v && v->is_array() ? &v->as_array() : nullptr;
}

std::vector<double> nums(const json::object& o, const char* k, size_t n) {
    std::vector<double> out(n, kNaN);
    if (const json::array* a = arr(o, k))
        for (size_t i = 0; i < n && i < a->size(); i++) out[i] = num_or_nan((*a)[i]);
    return out;
}

std::vector<bool> bools(const json::object& o, const char* k, size_t n, bool* present = nullptr) {
    std::vector<bool> out(n, false);
    const json::array* a = arr(o, k);
    if (present) *present = a != nullptr;
    if (a)
        for (size_t i = 0; i < n && i < a->size(); i++) {
            const json::value& v = (*a)[i];
            out[i] = v.is_bool() ? v.as_bool() : v.is_number() ? v.to_number<double>() != 0 : false;
        }
    return out;
}

// grids._rows_array: per-row lists (null where undefined) as rows of 'width', NaN where undefined
template <size_t W>
std::vector<std::array<double, W>> rows_array(const json::object& o, const char* k, size_t n) {
    std::vector<std::array<double, W>> out(n);
    for (auto& r : out) r.fill(kNaN);
    const json::array* a = arr(o, k);
    if (!a) return out;
    for (size_t i = 0; i < n && i < a->size(); i++) {
        const json::value& v = (*a)[i];
        if (!v.is_array()) continue;
        std::vector<double> flat;
        for (const auto& x : v.as_array()) {
            if (x.is_array())
                for (const auto& y : x.as_array()) flat.push_back(num_or_nan(y));
            else
                flat.push_back(num_or_nan(x));
        }
        if (flat.size() != W) throw std::invalid_argument(kUnreadable);
        std::copy(flat.begin(), flat.end(), out[i].begin());
    }
    return out;
}

double json_num(const json::object& o, const char* k, double dflt = kNaN) {
    const json::value* v = o.if_contains(k);
    return v && v->is_number() ? v->to_number<double>() : dflt;
}

double py_round_half_even(double x) { return std::nearbyint(x); }   // numpy's round (the default rounding mode)

std::string f2(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

// eigh of a symmetric 2 x 2 [[a, b], [b, c]]: ascending eigenvalues w and the eigenvectors as columns of V
void eigh2(double a, double b, double c, double w[2], double V[4]) {
    const double m = 0.5 * (a + c), d = std::hypot(0.5 * (a - c), b);
    w[0] = m - d;
    w[1] = m + d;
    if (b == 0.0) {
        if (a <= c) {
            V[0] = 1, V[1] = 0, V[2] = 0, V[3] = 1;
        } else {
            V[0] = 0, V[1] = 1, V[2] = 1, V[3] = 0;
        }
        if (a <= c) {
            w[0] = a, w[1] = c;
        } else {
            w[0] = c, w[1] = a;
        }
        return;
    }
    // the larger one's vector: (b, w1 - a) or (w1 - c, b), the better conditioned
    double x = b, y = w[1] - a;
    if (std::fabs(w[1] - c) > std::fabs(y)) x = w[1] - c, y = b;
    const double nrm = std::hypot(x, y);
    x /= nrm, y /= nrm;
    V[1] = x, V[3] = y;          // column 1
    V[0] = -y, V[2] = x;         // column 0: perpendicular
}

}  // namespace

// ------------------------------------------------------------------------------------------------ catalogue
DrawnEllipsoids drawn_ellipsoids(const json::object& res) {
    const json::array* cs = arr(res, "centres_mpc");
    const size_t n = cs ? cs->size() : 0;
    double cell = json_num(res, "cell_mpc", 0.0);
    if (!(cell != 0.0) || std::isnan(cell)) cell = json_num(res, "box_mpc") / json_num(res, "n_grid");
    const auto delta = nums(res, "delta", n);
    const auto semi_cat = rows_array<3>(res, "semi_axes_mpc", n);
    const auto dirs = rows_array<9>(res, "ellipsoid_axes", n);
    std::vector<std::array<double, 3>> ev;
    if (res.if_contains("eigenvalues_cells") && !res.at("eigenvalues_cells").is_null()) {
        ev = rows_array<3>(res, "eigenvalues_cells", n);
    } else {
        ev.resize(n);
        for (size_t i = 0; i < n; i++)
            for (int a = 0; a < 3; a++) {
                const double q = 2.0 * cell / semi_cat[i][size_t(a)];
                ev[i][size_t(a)] = q * q;
            }
    }
    DrawnEllipsoids d;
    d.semi.resize(n);
    d.dirs = dirs;
    d.M.resize(n);
    d.ok.assign(n, false);
    d.r.assign(n, kNaN);
    for (size_t i = 0; i < n; i++) {
        bool ok = std::isfinite(delta[i]) && delta[i] < 0;
        for (int a = 0; a < 3; a++) ok = ok && std::isfinite(ev[i][size_t(a)]) && ev[i][size_t(a)] > 0;
        for (int a = 0; a < 9; a++) ok = ok && std::isfinite(dirs[i][size_t(a)]);
        d.ok[i] = ok;
        for (int a = 0; a < 3; a++) {
            const double lam = ev[i][size_t(a)] > 0 ? ev[i][size_t(a)] : kNaN;
            d.semi[i][size_t(a)] = ok ? cell * std::sqrt(std::fabs(delta[i]) / lam) : kNaN;
        }
        for (int r = 0; r < 3; r++)              // M[r][c] = dirs[c][r] * semi[c]
            for (int c = 0; c < 3; c++) d.M[i][size_t(r * 3 + c)] = dirs[i][size_t(c * 3 + r)] * d.semi[i][size_t(c)];
        d.r[i] = std::cbrt(d.semi[i][0] * d.semi[i][1] * d.semi[i][2]);
    }
    return d;
}

namespace {
// x = M^-1 b by Gaussian elimination with partial pivoting (LAPACK gesv's rule); false when singular
bool solve3(const Mat3& M, const double b[3], double x[3]) {
    double A[3][4];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) A[r][c] = M[size_t(r * 3 + c)];
        A[r][3] = b[r];
    }
    for (int c = 0; c < 3; c++) {
        int p = c;
        for (int r = c + 1; r < 3; r++)
            if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
        if (A[p][c] == 0.0) return false;
        if (p != c)
            for (int k = 0; k < 4; k++) std::swap(A[p][k], A[c][k]);
        for (int r = c + 1; r < 3; r++) {
            const double f = A[r][c] / A[c][c];
            for (int k = c; k < 4; k++) A[r][k] -= f * A[c][k];
        }
    }
    for (int r = 2; r >= 0; r--) {
        double s = A[r][3];
        for (int k = r + 1; k < 3; k++) s -= A[r][k] * x[k];
        x[r] = s / A[r][r];
    }
    return true;
}
}  // namespace

std::vector<bool> ellipsoid_sample(const json::object& res, const DrawnEllipsoids& d) {
    const size_t n = d.ok.size();
    bool has_deep = false;
    std::vector<bool> deep = bools(res, "deep", n, &has_deep);
    if (!has_deep || res.at("deep").is_null()) deep = bools(res, "distinct", n);
    std::vector<int64_t> cand;
    for (size_t i = 0; i < n; i++) {
        const bool needle = d.semi[i][0] / d.semi[i][2] > kEllMaxAxisRatio;    // NaN compares false
        if (deep[i] && d.ok[i] && !needle) cand.push_back(int64_t(i));
    }
    const auto delta = nums(res, "delta", n);
    std::vector<Vec3> c(n);
    if (const json::array* a = arr(res, "centres_mpc"))
        for (size_t i = 0; i < n; i++) {
            const auto& row = (*a)[i].as_array();
            for (int k = 0; k < 3; k++) c[i][size_t(k)] = k < int(row.size()) ? num_or_nan(row[size_t(k)]) : 0.0;
        }
    const double box = json_num(res, "box_mpc");
    const json::value* pv = res.if_contains("periodic");
    const bool periodic = !pv || !pv->is_bool() || pv->as_bool();
    std::vector<bool> out(n, false), inside(n, false);
    std::vector<int64_t> order = cand;
    std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) { return delta[size_t(x)] < delta[size_t(y)]; });
    for (int64_t k : order) {
        if (inside[size_t(k)]) continue;
        out[size_t(k)] = true;
        double reach = 0.0;                     // np.nanmax of the semi-axes
        for (int a = 0; a < 3; a++)
            if (!std::isnan(d.semi[size_t(k)][size_t(a)])) reach = std::max(reach, d.semi[size_t(k)][size_t(a)]);
        for (int64_t j : cand) {
            if (j == k) continue;
            double dx[3], r2 = 0.0;
            for (int a = 0; a < 3; a++) {
                dx[a] = c[size_t(j)][size_t(a)] - c[size_t(k)][size_t(a)];
                if (periodic) dx[a] -= box * py_round_half_even(dx[a] / box);
                r2 += dx[a] * dx[a];
            }
            if (std::sqrt(r2) > reach) continue;    // the ball the tree is asked for
            double u[3];
            if (!solve3(d.M[size_t(k)], dx, u)) continue;
            if (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] < 1.0) inside[size_t(j)] = true;
        }
    }
    return out;
}

VoidCatalogue read_catalogue(const json::object& j) {
    VoidCatalogue c;
    c.raw = j;
    const json::array* cs = arr(j, "centres_mpc");
    if (!cs) throw std::invalid_argument(kUnreadable);
    for (const char* k : {"r_v_mpc", "r_eff_mpc", "distinct", "box_mpc", "n_grid", "delta"})
        if (!j.contains(k)) throw std::invalid_argument(kUnreadable);
    const size_t n = cs->size();
    c.centres.resize(n);
    for (size_t i = 0; i < n; i++) {
        const auto& row = (*cs)[i].as_array();
        if (row.size() != 3) throw std::invalid_argument(kUnreadable);
        for (int k = 0; k < 3; k++) c.centres[i][size_t(k)] = num_or_nan(row[size_t(k)]);
    }
    c.r_v = nums(j, "r_v_mpc", n);
    c.r_eff = nums(j, "r_eff_mpc", n);
    c.delta = nums(j, "delta", n);
    c.resolved = bools(j, "resolved", n);
    c.distinct = bools(j, "distinct", n);
    c.deep = bools(j, "deep", n);
    c.box = json_num(j, "box_mpc");
    c.n_grid = int64_t(json_num(j, "n_grid", 0));
    c.cell = json_num(j, "cell_mpc", 0.0);
    if (!(c.cell != 0.0) || std::isnan(c.cell)) c.cell = c.box / double(c.n_grid);
    c.sigma = json_num(j, "sigma_mpc", 0.0);
    c.coarsened = int64_t(json_num(j, "coarsened", 1));
    const json::value* pv = j.if_contains("periodic");
    c.periodic = !pv || !pv->is_bool() || pv->as_bool();
    c.lo = nums(j, "lo_mpc", arr(j, "lo_mpc") ? arr(j, "lo_mpc")->size() : 0);
    c.drawn = drawn_ellipsoids(j);
    c.shown = c.distinct;
    c.shown_ell = ellipsoid_sample(j, c.drawn);
    return c;
}

std::string frame_mismatch(const VoidCatalogue& c, const OutputSet& o) {
    if (!o.box || c.lo.empty()) return "";
    const auto lo = o.lo();
    const auto len = o.length();
    const double mx = *std::max_element(len.begin(), len.end());
    bool same = c.lo.size() == lo.size();
    for (size_t a = 0; same && a < lo.size(); a++) same = std::fabs(c.lo[a] - lo[a]) <= 1e-6 * mx;
    same = same && std::fabs(c.box - len[0]) <= 1e-6 * len[0];
    return same ? "" : kOtherBox;
}

// ------------------------------------------------------------------------------------------------ slices
std::array<int, 2> rest_axes(int axis) {
    std::array<int, 2> r{};
    int k = 0;
    for (int b = 0; b < 3; b++)
        if (b != axis) r[size_t(k++)] = b;
    return r;
}

std::vector<Circle> void_circles(const std::vector<Vec3>& c, const std::vector<double>& r, double L, int axis,
                                 double position, std::array<int, 2> rest, std::array<double, 2> lo,
                                 std::array<double, 2> hi, double n0, double n1, bool periodic) {
    const double u0 = lo[0], v0 = lo[1], u1 = hi[0], v1 = hi[1];
    const double sx = n0 / (u1 - u0), sy = n1 / (v1 - v0);
    std::vector<double> shifts = periodic && L > 0 ? std::vector<double>{-L, 0.0, L} : std::vector<double>{0.0};
    std::vector<Circle> out;
    for (size_t k = 0; k < c.size(); k++) {
        double d = c[k][size_t(axis)] - position;
        if (periodic && L > 0) d -= L * py_round_half_even(d / L);
        if (!(std::isfinite(r[k]) && std::fabs(d) < r[k])) continue;
        const double rho = std::sqrt(r[k] * r[k] - d * d);
        for (double du : shifts) {
            const double u = c[k][size_t(rest[0])] + du;
            if (u + rho < u0 || u - rho > u1) continue;
            for (double dv : shifts) {
                const double v = c[k][size_t(rest[1])] + dv;
                if (v + rho < v0 || v - rho > v1) continue;
                out.push_back({(u - u0) * sx, (v1 - v) * sy, rho * sx, rho * sy, int64_t(k)});
            }
        }
    }
    return out;
}

std::vector<Cut> plane_cuts(const std::vector<Vec3>& c, const std::vector<Mat3>& M, double box, int axis, double pos,
                            std::array<double, 2> lo, std::array<double, 2> hi, double width, double height,
                            bool periodic) {
    const auto rr = rest_axes(axis);
    const double u0 = lo[0], v0 = lo[1], u1 = hi[0], v1 = hi[1];
    const double sx = width / (u1 - u0), sy = height / (v1 - v0);
    std::vector<double> shifts = periodic && box > 0 ? std::vector<double>{-box, 0.0, box} : std::vector<double>{0.0};
    std::vector<Cut> out;
    for (size_t k = 0; k < c.size(); k++) {
        double S[3][3];                           // S = M M^T
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.0;
                for (int m = 0; m < 3; m++) s += M[k][size_t(i * 3 + m)] * M[k][size_t(j * 3 + m)];
                S[i][j] = s;
            }
        double d = pos - c[k][size_t(axis)];
        if (periodic && box > 0) d -= box * py_round_half_even(d / box);
        const double saa = S[axis][axis];
        const bool finite = std::isfinite(c[k][0]) && std::isfinite(c[k][1]) && std::isfinite(c[k][2]);
        if (!(std::isfinite(saa) && saa > 0 && d * d < saa && finite)) continue;
        const double sra[2] = {S[rr[0]][axis], S[rr[1]][axis]};
        const double mid[2] = {c[k][size_t(rr[0])] + sra[0] * (d / saa), c[k][size_t(rr[1])] + sra[1] * (d / saa)};
        const double f = 1.0 - d * d / saa;
        double C[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) C[i][j] = (S[rr[size_t(i)]][rr[size_t(j)]] - sra[i] * sra[j] / saa) * f;
        double w[2], V[4];
        eigh2(C[0][0], 0.5 * (C[0][1] + C[1][0]), C[1][1], w, V);
        Cut cut{};
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                cut.L[size_t(i * 2 + j)] = V[size_t(i * 2 + j)] * std::sqrt(std::max(w[j], 0.0)) * (i == 0 ? sx : -sy);
        const double hu = std::sqrt(C[0][0]), hv = std::sqrt(C[1][1]);
        for (double du : shifts) {
            const double u = mid[0] + du;
            if (u + hu < u0 || u - hu > u1) continue;
            for (double dv : shifts) {
                const double v = mid[1] + dv;
                if (v + hv < v0 || v - hv > v1) continue;
                Cut o = cut;
                o.x = (u - u0) * sx;
                o.y = (v1 - v) * sy;
                o.k = int64_t(k);
                out.push_back(o);
            }
        }
    }
    return out;
}

std::vector<Ellipse> void_ellipses(const std::vector<Vec3>& centres, const std::vector<Mat3>& M, double box, int axis,
                                   double position, std::array<int, 2> rest, std::array<double, 2> lo,
                                   std::array<double, 2> hi, double n0, double n1, bool periodic) {
    if (rest != rest_axes(axis))
        throw std::invalid_argument("the rest axes are not the map's for axis " + std::to_string(axis));
    std::vector<Ellipse> out;
    for (const Cut& cut : plane_cuts(centres, M, box, axis, position, lo, hi, n0, n1, periodic)) {
        const auto& L = cut.L;                    // the image of the unit circle under L: L L^T
        const double a = L[0] * L[0] + L[1] * L[1], b = L[0] * L[2] + L[1] * L[3], c = L[2] * L[2] + L[3] * L[3];
        double w[2], U[4];
        eigh2(a, b, c, w, U);
        out.push_back({cut.x, cut.y, std::sqrt(std::max(w[1], 0.0)), std::sqrt(std::max(w[0], 0.0)),
                       std::atan2(U[3], U[1]) * 180.0 / M_PI, cut.k});
    }
    return out;
}

std::vector<Mark> void_marks(const std::vector<Vec3>& c, const std::vector<double>& reach_in, double L, int axis,
                             double position, std::array<int, 2> rest, std::array<double, 2> lo,
                             std::array<double, 2> hi, double n0, double n1, double half, bool periodic) {
    const double u0 = lo[0], v0 = lo[1], u1 = hi[0], v1 = hi[1];
    const double sx = n0 / (u1 - u0), sy = n1 / (v1 - v0);
    std::vector<double> shifts = periodic && L > 0 ? std::vector<double>{-L, 0.0, L} : std::vector<double>{0.0};
    std::vector<Mark> out;
    for (size_t k = 0; k < c.size(); k++) {
        double reach = k < reach_in.size() ? reach_in[k] : 0.0;
        if (std::isnan(reach)) reach = 0.0;
        else if (std::isinf(reach)) reach = reach > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
        double d = position - c[k][size_t(axis)];
        if (periodic && L > 0) d -= L * py_round_half_even(d / L);
        if (!(std::isfinite(d) && std::fabs(d) < std::max(reach, half))) continue;
        const bool own = std::fabs(d) < half;
        for (double du : shifts) {
            const double u = c[k][size_t(rest[0])] + du;
            if (!(u0 <= u && u <= u1)) continue;
            for (double dv : shifts) {
                const double v = c[k][size_t(rest[1])] + dv;
                if (v0 <= v && v <= v1) out.push_back({(u - u0) * sx, (v1 - v) * sy, int64_t(k), own});
            }
        }
    }
    return out;
}

const std::vector<double>& sphere_radii(const VoidCatalogue& c, bool largest) { return largest ? c.r_largest : c.r_v; }

std::string sphere_name(const VoidCatalogue& c, bool largest) { return !largest ? "R_v" : c.early ? "R_ell" : "δ = −0.8 radius"; }

std::vector<int64_t> void_rows(const VoidCatalogue& c, const std::string& radius, double lo, double hi) {
    const bool ell = radius == "_r_ell", largest = radius == "largest";
    const auto& keep = ell ? c.shown_ell : largest ? c.shown_largest : c.shown;
    const auto& r = ell ? c.drawn.r : radius == "_r_eff" ? c.r_eff : sphere_radii(c, largest);
    std::vector<int64_t> out;
    for (size_t i = 0; i < keep.size(); i++) {
        bool k = keep[i];
        if (lo > 0) k = k && r[i] >= lo;
        if (hi > 0) k = k && r[i] <= hi;
        if (k) out.push_back(int64_t(i));
    }
    return out;
}

VoidSet void_set(const VoidCatalogue& c, const std::vector<int64_t>& rows, const std::string& shape, bool dashed) {
    VoidSet v;
    v.rows = rows;
    v.box = c.box;
    v.shape = shape;
    v.periodic = c.periodic;
    v.cell = c.cell;
    const auto& r = sphere_radii(c, shape == "largest");
    for (int64_t k : rows) {
        v.centres.push_back(c.centres[size_t(k)]);
        v.r_v.push_back(r[size_t(k)]);
        const Mat3& M = c.drawn.M[size_t(k)];
        v.M.push_back(M);
        Vec3 reach{};
        for (int i = 0; i < 3; i++)
            reach[size_t(i)] = std::sqrt(M[size_t(i * 3)] * M[size_t(i * 3)] + M[size_t(i * 3 + 1)] * M[size_t(i * 3 + 1)] +
                                         M[size_t(i * 3 + 2)] * M[size_t(i * 3 + 2)]);
        v.reach.push_back(reach);
    }
    if (dashed) {
        std::vector<double> o;
        for (int64_t k : rows) o.push_back(shape == "ellipsoid" ? c.r_v[size_t(k)] : c.r_eff[size_t(k)]);
        v.other = o;
    }
    return v;
}

Overlay void_overlay(const VoidSet* v, int axis, double position, std::array<int, 2> rest, std::array<double, 2> lo,
                     std::array<double, 2> hi, double n0, double n1, double half, bool periodic) {
    Overlay out;
    if (!v || v->rows.empty()) return out;
    auto row = [&](int64_t k) { return v->rows[size_t(k)]; };
    if (v->shape == "ellipsoid") {
        for (auto e : void_ellipses(v->centres, v->M, v->box, axis, position, rest, lo, hi, n0, n1, periodic)) {
            e.k = row(e.k);
            out.ellipses.push_back(e);
        }
        for (auto m : void_marks(v->centres, std::vector<double>(v->rows.size(), 0.0), v->box, axis, position, rest, lo,
                                 hi, n0, n1, half, periodic)) {
            m.k = row(m.k);
            out.marks.push_back(m);
        }
    } else {
        for (auto c : void_circles(v->centres, v->r_v, v->box, axis, position, rest, lo, hi, n0, n1, periodic)) {
            c.k = row(c.k);
            out.circles.push_back(c);
        }
    }
    if (v->other)
        for (auto c : void_circles(v->centres, *v->other, v->box, axis, position, rest, lo, hi, n0, n1, periodic)) {
            c.k = row(c.k);
            out.dashed.push_back(c);
        }
    return out;
}

Overlay void_overlay_mpc(const VoidSet* v, int axis, double position, std::array<int, 2> rest,
                         std::array<double, 2> lo, std::array<double, 2> hi, double half, bool periodic) {
    const double u0 = lo[0], v0 = lo[1], u1 = hi[0], v1 = hi[1];
    Overlay ov = void_overlay(v, axis, position, rest, lo, hi, u1 - u0, v1 - v0, half, periodic);
    Overlay out;
    for (const auto& c : ov.circles) out.circles.push_back({u0 + c.x, v1 - c.y, c.rx, c.rx, c.k});
    for (const auto& c : ov.dashed) out.dashed.push_back({u0 + c.x, v1 - c.y, c.rx, c.rx, c.k});
    for (const auto& e : ov.ellipses) out.ellipses.push_back({u0 + e.x, v1 - e.y, e.rx, e.ry, -e.angle, e.k});
    for (const auto& m : ov.marks) out.marks.push_back({u0 + m.x, v1 - m.y, m.k, m.own});
    (void)v0;
    return out;
}

std::array<double, 3> scale_ellipse(double rx, double ry, double angle, double k0, double k1) {
    if (std::fabs(k0 - k1) <= 1e-12 * std::max({std::fabs(k0), std::fabs(k1), 1e-300})) return {rx * k0, ry * k0, angle};
    const double t = angle * M_PI / 180.0, ct = std::cos(t), st = std::sin(t);
    // A = D R diag(rx^2, ry^2) R^T D
    const double R[2][2] = {{ct, -st}, {st, ct}}, D[2] = {k0, k1}, E[2] = {rx * rx, ry * ry};
    double A[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) A[i][j] = D[i] * (R[i][0] * E[0] * R[j][0] + R[i][1] * E[1] * R[j][1]) * D[j];
    double w[2], U[4];
    eigh2(A[0][0], 0.5 * (A[0][1] + A[1][0]), A[1][1], w, U);
    return {std::sqrt(std::max(w[1], 0.0)), std::sqrt(std::max(w[0], 0.0)), std::atan2(U[3], U[1]) * 180.0 / M_PI};
}

std::optional<int64_t> outline_pick(double x, double y, const std::vector<Circle>& circles,
                                    const std::vector<Ellipse>& ellipses, const std::vector<Mark>& marks,
                                    double mark_radius) {
    std::optional<std::pair<double, int64_t>> best;
    auto test = [&](double cx, double cy, double rx, double ry, double a, int64_t k) {
        if (rx <= 0 || ry <= 0) return;
        const double dx = x - cx, dy = y - cy;
        const double p = dx * std::cos(a) + dy * std::sin(a), q = -dx * std::sin(a) + dy * std::cos(a);
        if ((p / rx) * (p / rx) + (q / ry) * (q / ry) <= 1.0 && (!best || rx * ry < best->first)) best = {rx * ry, k};
    };
    for (const auto& c : circles) test(c.x, c.y, c.rx, c.ry, 0.0, c.k);
    for (const auto& e : ellipses) test(e.x, e.y, e.rx, e.ry, e.angle * M_PI / 180.0, e.k);
    if (best) return best->second;
    std::optional<std::pair<double, int64_t>> near;
    for (const auto& m : marks) {
        const double r2 = (x - m.x) * (x - m.x) + (y - m.y) * (y - m.y);
        if (r2 <= mark_radius * mark_radius && (!near || r2 < near->first)) near = {r2, m.k};
    }
    if (near) return near->second;
    return std::nullopt;
}

std::optional<int64_t> void_at(const std::vector<Circle>& circles, double x, double y) {
    std::optional<std::pair<double, int64_t>> best;
    for (const auto& c : circles) {
        if (c.rx <= 0 || c.ry <= 0) continue;
        const double p = (x - c.x) / c.rx, q = (y - c.y) / c.ry;
        if (p * p + q * q <= 1.0 && (!best || c.rx < best->first)) best = {c.rx, c.k};
    }
    if (best) return best->second;
    return std::nullopt;
}

// ------------------------------------------------------------------------------------------------ extrema
std::string field_extrema_kind(const std::string& field) {
    static const std::map<std::string, std::string> kinds = {
        {"divergence", "velocity_divergence_maxima"}, {"divergence_streams", "velocity_divergence_maxima"},
        {"streams", "single_stream_regions"},         {"hidden_streams", "single_stream_regions"},
        {"potential", "potential_maxima"}};
    auto it = kinds.find(field);
    return it == kinds.end() ? "" : it->second;
}

std::string extrema_text(const std::string& kind) {
    if (kind == "velocity_divergence_maxima") return "maxima of the smoothed velocity divergence, as +";
    if (kind == "single_stream_regions") return "single-stream regions, dotted: the largest ball in each";
    if (kind == "potential_maxima") return "maxima of the gravitational potential, as +";
    return "";
}

std::optional<ExtremaItems> extrema_items(const VoidCatalogue& c, const std::string& field, int axis, double position,
                                          std::array<int, 2> rest, std::array<double, 2> lo, std::array<double, 2> hi,
                                          double n0, double n1, double half, bool periodic) {
    const std::string kind = field_extrema_kind(field);
    if (kind.empty()) return std::nullopt;
    const json::value* ex = c.raw.if_contains("extrema");
    if (!ex || !ex->is_object()) return std::nullopt;
    const json::value* e = ex->as_object().if_contains(kind);
    if (!e || !e->is_object()) return std::nullopt;
    const json::array* cs = arr(e->as_object(), "centres_mpc");
    if (!cs || cs->empty()) return std::nullopt;
    std::vector<Vec3> centres(cs->size());
    for (size_t i = 0; i < cs->size(); i++) {
        const auto& row = (*cs)[i].as_array();
        for (int k = 0; k < 3; k++) centres[i][size_t(k)] = k < int(row.size()) ? num_or_nan(row[size_t(k)]) : kNaN;
    }
    ExtremaItems out;
    if (kind == "single_stream_regions") {
        out.regions = void_circles(centres, nums(e->as_object(), "radius_mpc", centres.size()), c.box, axis, position,
                                   rest, lo, hi, n0, n1, periodic);
        return out;
    }
    out.points = void_marks(centres, std::vector<double>(centres.size(), c.sigma), c.box, axis, position, rest, lo, hi,
                            n0, n1, half, periodic);
    return out;
}

// ------------------------------------------------------------------------------------------------ texts
std::string ellipsoid_text(const VoidCatalogue& c, int64_t k) {
    if (!c.drawn.ok[size_t(k)]) return "";
    const auto& s = c.drawn.semi[size_t(k)];
    return f2(s[0]) + ", " + f2(s[1]) + ", " + f2(s[2]) + " Mpc · R_ell " + f2(c.drawn.r[size_t(k)]) + " Mpc";
}

std::string void_info(const VoidCatalogue& c, int64_t k, bool short_text) {
    const size_t i = size_t(k);
    auto mpc = [](double v) { return std::isnan(v) ? std::string("none") : f2(v) + " Mpc"; };
    char dbuf[64];
    std::snprintf(dbuf, sizeof dbuf, "%s%.3f", c.delta[i] < 0 ? "−" : "", std::fabs(c.delta[i]));
    const std::string depth = std::string("δ_min ") + (std::isnan(c.delta[i]) ? "none" : dbuf);
    if (short_text)
        return "void " + std::to_string(k) + ": R_v " + mpc(c.r_v[i]) + ", " +
               (c.drawn.ok[i] ? "R_ell " + mpc(c.drawn.r[i]) + ", " : "") + depth;
    std::string centre;
    for (int a = 0; a < 3; a++) centre += (a ? ", " : "") + f2(c.centres[i][size_t(a)]);
    std::string radii = "R_v " + mpc(c.r_v[i]) + (std::isnan(c.r_v[i]) ? "" : " (mean)");
    if (const json::value* defs = c.raw.if_contains("r_v_defs"); defs && defs->is_object())
        for (const auto& kv : defs->as_object()) {
            const std::string d(kv.key());
            if (d == "crossing") continue;
            double v = kNaN;
            if (kv.value().is_array() && i < kv.value().as_array().size()) v = num_or_nan(kv.value().as_array()[i]);
            if (!std::isnan(v)) radii += " · " + mpc(v) + " (" + (d == "delta08" ? "δ = −0.8" : d) + ")";
        }
    if (const json::array* raw = arr(c.raw, "raw08_mpc"); raw && i < raw->size())      // (the circles of the presets)
        if (const double v = num_or_nan((*raw)[i]); !std::isnan(v)) radii += " · " + mpc(v) + " (δ = −0.8, unsmoothed density)";
    const std::string ell = ellipsoid_text(c, k);
    return "<b>void " + std::to_string(k) + "</b> · centre (" + centre + ") Mpc · " + depth + "<br>" + radii + "<br>" +
           (ell.empty() ? "no ellipsoid: only its centre is marked" : "ellipsoid a, b, c = " + ell) +
           (std::isnan(c.r_eff[i]) ? "" : "<br>R_eff " + mpc(c.r_eff[i]));
}

std::string depth_text(double delta) {
    char b[64];
    std::snprintf(b, sizeof b, "%.3f", std::fabs(delta));
    return std::string("δ_min ") + (delta < 0 ? "−" : "") + b;
}

std::string void_line(const VoidCatalogue& c, int64_t k, const std::vector<std::pair<std::string, double>>& radii) {
    std::string t = "<b>void " + std::to_string(k) + "</b>";
    for (const auto& [name, r] : radii) t += " · " + name + " " + (std::isnan(r) ? "none" : f2(r) + " Mpc");
    return std::isnan(c.delta[size_t(k)]) ? t : t + " · " + depth_text(c.delta[size_t(k)]);
}

std::string void_line(const VoidCatalogue& c, int64_t k, const std::string& shape, bool dashed) {
    const size_t i = size_t(k);
    const bool ellipsoids = shape == "ellipsoid", largest = shape == "largest";
    std::vector<std::pair<std::string, double>> radii;
    if (ellipsoids) radii.emplace_back("R_ell", c.drawn.r[i]);
    if (!ellipsoids || dashed) radii.emplace_back(sphere_name(c, largest), sphere_radii(c, largest)[i]);
    if (!ellipsoids && dashed) radii.emplace_back("R_eff", c.r_eff[i]);
    return void_line(c, k, radii);
}

std::string voids_applicable(const OutputSet* o) {
    if (!o) return "no output shown";
    if (o->dim != 3) return "they need a 3D output";
    if (!o->has("density")) return "this output has no density grid";
    if (!o->box) return "the box size of this output is unknown";
    if (auto s = o->sidecar()) {
        const json::value* w = s->if_contains("window");
        const bool on = w && !w->is_null() &&
                        !(w->is_bool() && !w->as_bool()) && !(w->is_array() && w->as_array().empty()) &&
                        !(w->is_string() && w->as_string().empty()) && !(w->is_number() && w->to_number<double>() == 0) &&
                        !(w->is_object() && w->as_object().empty());
        if (on) return "only part of the box was computed";
    }
    const auto len = o->length();
    const double mx = *std::max_element(len.begin(), len.end());
    if (mx - *std::min_element(len.begin(), len.end()) > 1e-9 * mx) return "the box is not a cube";
    return "";
}

double standard_sigma(const OutputSet& o) {
    return 10.0 * (simulation_box(o) / 512.0);
}

std::optional<times::Expected> search_time(int64_t n, double sigma_cells) {
    return times::expect(times::smoothed_search("voids", n, sigma_cells));
}

int lamina_coarsening(int64_t n, double sigma_cells, std::optional<double> plan_gb) {
    for (int k : {1, 2, 4, 8}) {
        if (k > 1 && (n % k || sigma_cells / k < 4.0)) break;
        if (!plan_gb || kVoidPlanPerCell * std::pow(double(n) / k, 3) / gb::kMemory <= *plan_gb - kVoidPlanSpare / gb::kMemory) return k;
    }
    return 1;
}

std::optional<double> void_build_gb(int64_t n, double sigma_cells) {
    if (!n) return std::nullopt;
    const double plan = void_plan_bytes();
    const int k = lamina_coarsening(n, sigma_cells, plan > 0 ? std::optional<double>(plan / gb::kMemory) : std::nullopt);
    return void_build_bytes(double(n) / k, sigma_cells / k) / gb::kMemory;
}

}  // namespace lamina::explore
