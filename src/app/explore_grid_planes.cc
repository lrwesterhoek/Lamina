#include "explore_grid_planes.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <QString>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/base/free_later.h"
#include "../analysis/base/grid.h"
#include "../analysis/explore/grid_reads.h"
#include "explore_grid_request.h"
#include "text.h"
#include "vector_arrows.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::array<int, 2> rest_of(int axis, int dim) {
    if (dim == 2) return {0, 1};
    std::array<int, 2> r{0, 1};
    for (int a = 0, j = 0; a < 3; a++)
        if (a != axis && j < 2) r[size_t(j++)] = a;
    return r;
}

void shrink(std::vector<double>& img, int64_t& rows, int64_t& cols, int TW, int TH, bool mask) {
    const int64_t f = std::min(rows / std::max(1, TH), cols / std::max(1, TW));
    if (f < 2) return;
    const int64_t R = (rows + f - 1) / f, C = (cols + f - 1) / f;
    std::vector<double> out(size_t(R * C));
#pragma omp parallel for schedule(static) if (rows * cols >= 65536)
    for (int64_t i = 0; i < R; i++)
        for (int64_t j = 0; j < C; j++) {
            double s = 0, mx = -INFINITY;
            int64_t n = 0;
            for (int64_t a = i * f; a < std::min(rows, (i + 1) * f); a++)
                for (int64_t b = j * f; b < std::min(cols, (j + 1) * f); b++) {
                    const double v = img[size_t(a * cols + b)];
                    if (std::isnan(v)) continue;
                    s += v, mx = std::max(mx, v), n++;
                }
            out[size_t(i * C + j)] = n == 0 ? NAN : mask ? mx : s / double(n);
        }
    img = std::move(out);
    rows = R, cols = C;
}

std::vector<double> turned(const std::vector<double>& plane, int64_t n0, int64_t n1, bool flip) {
    std::vector<double> out(plane.size());
    constexpr int64_t B = 32;
#pragma omp parallel for schedule(static) if (n0 * n1 >= 65536)
    for (int64_t b = 0; b < (n1 + B - 1) / B; b++)
        for (int64_t x0 = 0; x0 < n0; x0 += B)
            for (int64_t y = b * B; y < std::min(n1, (b + 1) * B); y++)
                for (int64_t x = x0; x < std::min(n0, x0 + B); x++)
                    out[size_t(y * n0 + x)] = plane[size_t(x * n1 + (flip ? n1 - 1 - y : y))];
    return out;
}

void GridMemo::cap(bool on) {
    std::lock_guard<std::mutex> l(m_);
    capped_ = on;
    while (double(total_) > most() && !kept_.empty()) drop(std::prev(kept_.end()));
}

double GridMemo::room() {                                  // what it holds at most (bytes)
    std::lock_guard<std::mutex> l(m_);
    return most();
}

int64_t GridMemo::held() {
    std::lock_guard<std::mutex> l(m_);
    return total_;
}

int64_t GridMemo::clear() {
    std::lock_guard<std::mutex> l(m_);
    const int64_t b = total_;
    free_later(kept_);
    at_.clear(), total_ = 0;
    return b;
}

void GridMemo::drop(std::list<Entry>::iterator it) {
    total_ -= it->bytes;
    at_.erase(it->key);
    kept_.erase(it);
}

GridMemo& g_grid_memo = *new GridMemo;

std::shared_ptr<const PanelPlane> keep_plane(const std::string& key, std::shared_ptr<const std::vector<double>> v,
                                             int64_t n0, int64_t n1, const std::array<double, 4>& ext,
                                             std::shared_ptr<const void> of,
                                             std::shared_ptr<const ex::VectorField> vectors) {
    static std::atomic<uint64_t> next{0};
    auto p = std::make_shared<PanelPlane>();
    p->id = "#" + std::to_string(++next) + "|";
    p->n0 = n0, p->n1 = n1, p->ext = ext, p->of = std::move(of);
    p->finite = std::any_of(v->begin(), v->end(), [](double x) { return std::isfinite(x); });
    p->positive = std::any_of(v->begin(), v->end(), [](double x) { return std::isfinite(x) && x > 0; });
    p->v = std::move(v);
    const size_t bytes = p->v->size() * sizeof(double) + (vectors ? (vectors->u.size() + vectors->v.size() + vectors->w.size()) * sizeof(float) : 0);
    p->vectors = std::move(vectors);
    return g_grid_memo.put<PanelPlane>(key, p, bytes);
}

namespace {

std::shared_ptr<const PanelPlane> keep_vectors(const std::string& key, std::optional<ex::VectorField> f,
                                               const std::array<double, 4>& ext, std::shared_ptr<const void> of) {
    if (!f) throw std::runtime_error("no vectors in this field");
    auto v = std::make_shared<const ex::VectorField>(std::move(*f));
    return keep_plane(key, std::make_shared<const std::vector<double>>(v->speed().v), v->n0, v->n1, ext, std::move(of), v);
}

}  // namespace

std::shared_ptr<const std::vector<double>> held(std::vector<double>&& v) {
    return std::make_shared<const std::vector<double>>(std::move(v));
}

std::string key_of(std::initializer_list<double> x) {
    std::string s;
    char b[40];
    for (const double v : x) std::snprintf(b, sizeof b, "%.17g|", v), s += b;
    return s;
}

std::string address(const void* p) { return std::to_string(reinterpret_cast<uintptr_t>(p)) + "|"; }

namespace {

std::string files_now(const std::vector<std::string>& files) {
    std::string s;
    for (const auto& f : files) s += ex::file_identity(f).value_or(f + ": gone") + ";";
    return s;
}

// a difference panel's plane: the log10 of the ratio of two planes, both smoothed by 'sigma' cells more, or in which of the
// two matter has folded (at least two streams there: folded_cmap's values, 'b' the first run)
std::shared_ptr<const PanelPlane> difference_plane(const PanelPlane& a, const PanelPlane& b, bool folded, double sigma, bool wraps) {
    const std::string key = std::string("plane|") + (folded ? "folded|" : "ratio|" + key_of({sigma})) + a.id + b.id;
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    if (a.n0 != b.n0 || a.n1 != b.n1) throw std::runtime_error("the two outputs' grids do not match");
    ex::Plane smoother[2];
    if (!folded && sigma > 0)
        for (int k = 0; k < 2; k++) {
            smoother[k] = ex::Plane(2, a.n0, a.n1, 1);
            smoother[k].v = *(k ? b : a).v;
            ex::smooth(smoother[k], sigma, wraps);
        }
    const std::vector<double>& one = smoother[0].v.empty() ? *a.v : smoother[0].v;
    const std::vector<double>& other = smoother[1].v.empty() ? *b.v : smoother[1].v;
    std::vector<double> v(one.size());
    for (size_t i = 0; i < v.size(); i++) {
        const double x = one[i], y = other[i];
        if (folded) v[i] = std::isnan(x) || std::isnan(y) ? NAN : x >= 2 ? (y >= 2 ? 1 : 3) : (y >= 2 ? 2 : 0);
        else v[i] = x > 0 && y > 0 ? std::log10(x / y) : NAN;
    }
    return keep_plane(key, held(std::move(v)), a.n0, a.n1, a.ext, {});
}

}  // namespace

bool folds(const GridPanelSpec& p) { return p.versus && ex::named_colours(p.cmap); }

std::string difference_text(const GridPanelSpec& p, double v) {
    if (!std::isfinite(v)) return "no value";
    if (folds(p)) return "folded in " + ex::named_colours(p.cmap)->names.at(size_t(std::lround(v)));
    return run_name(*p.out) + " / " + run_name(*p.versus) + " = " + ss(QString::number(std::pow(10.0, v), 'g', 4));
}

std::shared_ptr<const PanelPlane> cropped(const PanelPlane& from, const ex::Cells& c) {
    const std::string key = "plane|crop|" + from.id + key_of({double(c[0]), double(c[1]), double(c[2]), double(c[3])});
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    const int64_t wide = c[3] - c[2];
    std::vector<double> crop(size_t((c[1] - c[0]) * wide));
#pragma omp parallel for schedule(static) if ((c[1] - c[0]) * wide >= 65536)
    for (int64_t i = c[0]; i < c[1]; i++)
        std::copy_n(from.v->data() + i * from.n1 + c[2], wide, crop.data() + (i - c[0]) * wide);
    return keep_plane(key, held(std::move(crop)), c[1] - c[0], c[3] - c[2], {}, {});
}

std::shared_ptr<const PanelPlane> part_plane(const PanelPlane& from, const std::array<double, 4>& w,
                                             std::optional<ex::Cells>& cells) {
    const auto whole = [&w](int m) {
        return std::all_of(w.begin(), w.end(), [m](double x) { return std::fabs(x * m - std::round(x * m)) < 1e-4; });
    };
    const double d0 = w[1] - w[0], d1 = w[3] - w[2];
    if (whole(1)) {
        cells = ex::Cells{std::llround(w[0]), std::llround(w[1]), std::llround(w[2]), std::llround(w[3])};
        return cropped(from, *cells);
    }
    double per = 1024.0 / std::max(d0, d1);
    for (int m = 2; m <= 16 && m * std::max(d0, d1) <= 4096; m++)
        if (whole(m)) {
            per = m;
            break;
        }
    const int64_t m0 = std::max<int64_t>(1, std::llround(d0 * per)), m1 = std::max<int64_t>(1, std::llround(d1 * per));
    const std::string key = "plane|part|" + from.id + key_of({w[0], w[1], w[2], w[3], double(m0), double(m1)});
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    const auto cell = [](double at, int64_t n) { return std::clamp<int64_t>(int64_t(std::floor(at)), 0, n - 1); };
    std::vector<double> v(size_t(m0 * m1));
#pragma omp parallel for schedule(static) if (m0 * m1 >= 65536)
    for (int64_t i = 0; i < m0; i++) {
        const int64_t a = cell(w[0] + (double(i) + 0.5) / double(m0) * d0, from.n0);
        for (int64_t j = 0; j < m1; j++)
            v[size_t(i * m1 + j)] = (*from.v)[size_t(a * from.n1 + cell(w[2] + (double(j) + 0.5) / double(m1) * d1, from.n1))];
    }
    return keep_plane(key, held(std::move(v)), m0, m1, {}, {});
}

std::shared_ptr<const PanelPlane> plane_about(const PanelPlane& from, const CellsAbout& c) {
    const std::string key = "plane|about|" + from.id + key_of({c.start[0], c.start[1], c.step[0], c.step[1], double(c.count[0]),
                                                               double(c.count[1]), double(c.wraps), c.frame[0], c.frame[1]});
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    std::array<std::vector<int64_t>, 2> at;
    for (size_t j = 0; j < 2; j++)
        for (int64_t i = 0; i < c.count[j]; i++) {
            const int64_t n = j ? from.n1 : from.n0, k = int64_t(std::floor(c.start[j] + (double(i) + 0.5) * c.step[j]));
            at[j].push_back(c.wraps ? (k % n + n) % n : k < 0 || k >= n ? -1 : k);
        }
    const auto pick = [&](const auto& v, auto none, auto off) {
        std::remove_cvref_t<decltype(v)> out;
        out.reserve(at[0].size() * at[1].size());
        for (const int64_t i : at[0])
            for (const int64_t j : at[1]) out.push_back(i < 0 || j < 0 ? none : v[size_t(i * from.n1 + j)] - off);
        return out;
    };
    if (!from.vectors) return keep_plane(key, held(pick(*from.v, double(NAN), 0.0)), c.count[0], c.count[1], {}, {});
    const ex::VectorField& f = *from.vectors;
    ex::VectorField g;
    g.n0 = c.count[0], g.n1 = c.count[1];
    g.u = pick(f.u, float(NAN), float(c.frame[0])), g.v = pick(f.v, float(NAN), float(c.frame[1]));
    if (!f.w.empty()) g.w = pick(f.w, 0.0f, 0.0f);
    return keep_vectors(key, std::move(g), {}, {});
}

void cap_grid_memo(bool on) { g_grid_memo.cap(on); }

int64_t grid_memo_held() { return g_grid_memo.held(); }

int64_t drop_grid_memo() { return g_grid_memo.clear(); }

std::array<double, 4> plane_box(const ex::OutputSet& o, int axis) {
    std::array<double, 4> e{0, 1, 0, 1};
    const auto lo = o.lo(), len = o.length();
    const auto rest = rest_of(o.dim == 2 ? 2 : axis, o.dim);
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(rest[j]);
        e[2 * j] = o.box ? lo[a] : 0.0;
        e[2 * j + 1] = e[2 * j] + (o.box ? len[a] : double(o.n));
    }
    return e;
}

bool has_place(const GridRequest& q, const GridPanelSpec& p) { return p.place && p.out->dim == 3 && p.out->box && !q.zoom; }

int64_t panel_index(const GridRequest& q, const GridPanelSpec& p) {
    if (p.versus && p.versus->n < p.out->n) return grid_index(*p.versus, q.axis, q.position, q.rel);
    const bool own = has_place(q, p) && !(p.versus && p.versus->n != p.out->n);
    return grid_index(*p.out, q.axis_of(p), own ? p.place->centre[size_t(q.axis_of(p))] : q.position, q.rel);
}

std::vector<GridPanelSpec> of_outputs(const GridPanelSpec& p) {
    std::vector<GridPanelSpec> out{p};
    out[0].versus = nullptr;
    if (p.versus) out.push_back(out[0]), out[1].out = p.versus;
    return out;
}

namespace {

constexpr int64_t kGroundSide = 1024;            // a void table's density: the cells along a side at least, so that a part of it stays smooth

double plane_sigma(const GridRequest& q, const GridPanelSpec& p) {
    return ex::class_cmap(p.field, p.component, p.out->dim).empty() ? p.out->smooth_cells(q.smoothing(p)) : 0.0;
}

}  // namespace

std::string grid_plane_key(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    return "plane|grid|" + address(p.out.get()) + p.field + "|" + p.shows() + "|" + q.gradient + "|" +
           key_of({double(o.dim == 2 ? 2 : q.axis_of(p)), double(idx), double(p.thickness), plane_sigma(q, p), double(q.in_3d(p))}) + (p.ground ? "table " + address(p.ground->cells.get()) : "") +
           files_now(ex::source_files(o, p.field, q.gradient)) + (p.vectors ? files_now(ex::source_files(o, "density")) : "");
}

namespace {

// ... that plane, smoothed
std::shared_ptr<const PanelPlane> grid_plane(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    const int axis = o.dim == 2 ? 2 : q.axis_of(p);
    const double sigma = plane_sigma(q, p);
    const std::string key = grid_plane_key(q, p, idx);
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    if (p.vectors)
        return keep_vectors(key, ex::vector_field(o, p.field, axis, idx, sigma, q.gradient, p.thickness, std::nullopt, q.in_3d(p)), {}, p.out);
    ex::Plane pl;
    if (p.ground) {
        pl.n0 = pl.n1 = std::max(o.n, kGroundSide);
        pl.v = ex::shapes::density_plane(*p.ground, axis, o.lo()[size_t(axis)] + (double(idx) + 0.5) * o.cell(axis), pl.n0);
    } else if (p.thickness > 1) {
        pl = ex::slab_plane(o, p.field, axis, idx, p.thickness, p.component, q.gradient);
        ex::smooth(pl, sigma, o.wraps());
    } else {
        pl = ex::map_plane(o, p.field, axis, idx, p.component, q.gradient, sigma, q.in_3d(p));
    }
    return keep_plane(key, held(std::move(pl.v)), pl.n0, pl.n1, {}, p.out);
}

// a difference panel's: of its two outputs' planes, on the coarser grid's cells where they differ (smoothed in 2D then, as
// the map compares)
std::shared_ptr<const PanelPlane> versus_plane(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    // (a Gaussian after another: their widths' squares add up)
    const double more = std::sqrt(std::max(0.0, p.least_mpc * p.least_mpc - q.smoothing(p) * q.smoothing(p)));
    const auto two = of_outputs(p);
    if (p.versus->n == o.n) {
        const auto a = grid_plane(q, two[0], idx), b = grid_plane(q, two[1], idx);
        return difference_plane(*a, *b, folds(p), o.smooth_cells(more), o.wraps());
    }
    const int axis = o.dim == 2 ? 2 : q.axis_of(p);
    const int64_t m = std::min(o.n, p.versus->n), thick = std::max<int64_t>(1, std::llround(double(p.thickness * m) / double(o.n)));
    const auto coarse = [&](const ex::OutputSet& from, const std::shared_ptr<const ex::OutputSet>& held_by) {
        const double sigma = from.smooth_cells(q.smoothing(p), m);
        const std::string key = "plane|coarse|" + address(&from) + p.field + "|" + p.component + "|" +
                                key_of({double(axis), double(idx), double(thick), sigma, double(m)}) + files_now(ex::source_files(from, p.field, q.gradient));
        if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
        ex::Plane pl = ex::matched_plane(from, m, p.field, axis, idx, p.component, q.gradient, thick, from.wraps());
        ex::smooth(pl, sigma, from.wraps());
        return keep_plane(key, held(std::move(pl.v)), pl.n0, pl.n1, {}, held_by);
    };
    const auto a = coarse(o, p.out), b = coarse(*p.versus, p.versus);
    return difference_plane(*a, *b, folds(p), o.smooth_cells(more, m), o.wraps());
}

}  // namespace

FoundPanel find_panel(const GridRequest& q, const GridPanelSpec& p, const std::function<void(const FoundPanel&)>& plane) {
    FoundPanel f;
    const ex::OutputSet& o = *p.out;
    const int axis = o.dim == 2 ? 2 : q.axis_of(p);
    const int64_t idx = panel_index(q, p);
    const std::array<int, 2> rest = rest_of(axis, o.dim);
    const std::array<double, 4> box = plane_box(o, axis);
    f.ext = box;
    if (p.hires && o.dim == 3 && !has_place(q, p)) {        // the map's hi-res slice stack, as the map shows it (smoothed in 2D, in Mpc)
        try {
            const std::string key = "plane|stack|" + address(p.out.get()) + p.hires->data + "|" + p.field + "|" +
                                    p.shows() + "|" + key_of({double(p.hires->k), double(axis), q.smoothing(p)}) +
                                    files_now(ex::stack_files(p.hires->data, p.field));
            auto pl = g_grid_memo.get<PanelPlane>(key);
            if (!pl) {
                const auto along = [&](int j) { return std::string(1, "xyz"[rest[size_t(j)]]); };
                ex::HiresPlane h = ex::stack_plane(p.hires->data, p.hires->k, p.field, p.vectors ? along(0) : p.component, axis);
                const ex::HiresGeom& g = h.geom;
                const double c0 = (g.e0[1] - g.e0[0]) / double(std::max<int64_t>(1, h.plane.n0));
                const double c1 = (g.e1[1] - g.e1[0]) / double(std::max<int64_t>(1, h.plane.n1));
                std::function<void(ex::Plane&)> smooth;
                if (q.smoothing(p) > 0 && c0 > 0 && c1 > 0) {
                    const auto lo = o.lo(), len = o.length();
                    auto whole = [&](int a, const std::array<double, 2>& e) {
                        const double L = len[size_t(a)];
                        return o.box && std::abs(e[0] - lo[size_t(a)]) < 1e-6 * L &&
                               std::abs(e[1] - lo[size_t(a)] - L) < 1e-6 * L;
                    };
                    smooth = [s0 = q.smoothing(p) / c0, s1 = q.smoothing(p) / c1,
                              wrap = o.wraps() && whole(g.rest[0], g.e0) && whole(g.rest[1], g.e1)](ex::Plane& x) {
                        ex::smooth2_fft(x, s0, s1, wrap, ex::kSmoothFftAbove);
                    };
                }
                const std::array<double, 4> of_stack{g.e0[0], g.e0[1], g.e1[0], g.e1[1]};
                if (p.vectors) {
                    std::optional<ex::Plane> density;
                    if (ex::mass_weighted(o, p.field)) try {
                            density = ex::stack_plane(p.hires->data, p.hires->k, "density", "value", axis).plane;
                        } catch (const std::exception&) {     // (a stack without it: plain means)
                        }
                    pl = keep_vectors(key, hires_vectors(std::move(h.plane), ex::stack_plane(p.hires->data, p.hires->k, p.field, along(1), axis).plane,
                                                         std::move(density), smooth), of_stack, p.out);
                } else {
                    if (smooth) smooth(h.plane);
                    pl = keep_plane(key, held(std::move(h.plane.v)), h.plane.n0, h.plane.n1, of_stack, p.out);
                }
            }
            const auto& e = pl->ext;
            bool holds = true;                  // (a part it does not reach: the grid's slice)
            for (size_t j = 0; j < 2 && q.part; j++) {
                const double l = box[2 * j], w = box[2 * j + 1] - l, near = 1e-6 * w;
                holds = holds && l + (*q.part)[2 * j] * w > e[2 * j] - near && l + (*q.part)[2 * j + 1] * w < e[2 * j + 1] + near;
            }
            if (holds) f.pl = pl, f.ext = e, f.hires = true;
        } catch (const std::exception&) {       // a slice not written, a stack gone: the grid's slice
        }
        lamina::stop_if_cancelled();
    }
    const bool cube = q.cube_range && !p.fixed && !p.versus;
    const bool with_plane = cube && !plane && !f.hires && p.thickness <= 1 && !q.in_3d(p) && o.dim == 3 &&
                            o.computes_mean_field(p.field, q.gradient);
    if (with_plane) f.cube = q.cube_range(q, p, idx, true);
    if (p.versus) f.pl = versus_plane(q, p, idx);
    else if (!f.hires) f.pl = grid_plane(q, p, idx);
    if (p.level && has_place(q, p) && o.has(p.level->field)) {
        GridPanelSpec s = p;
        s.field = p.level->field, s.component = "value", s.vectors = false, s.versus = nullptr;
        f.level = grid_plane(q, s, idx);
    }
    lamina::stop_if_cancelled();
    if (plane) plane(f);
    if (cube && !with_plane) f.cube = q.cube_range(q, p, idx, false);
    lamina::stop_if_cancelled();
    return f;
}

}  // namespace lamina::app
