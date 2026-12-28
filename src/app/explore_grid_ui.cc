#include "explore_grid_ui.h"
#include "explore_rows.h"
#include "explore_runs.h"
#include "explore_save.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QButtonGroup>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QThread>
#include <QTimer>
#include <QTableWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../analysis/cancel.h"
#include "../analysis/explore_contours.h"
#include "../analysis/explore_hires.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/free_later.h"
#include "../analysis/pointstack.h"
#include "../analysis/util.h"
#include "explore_zoom_ui.h"
#include "quiet_work.h"
#include "vector_arrows.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;
namespace json = boost::json;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
template <class... A>
std::string fmt(const char* f, A... a) {
    char b[512];
    std::snprintf(b, sizeof b, f, a...);
    return b;
}

const std::pair<int, int> kLayouts[] = {{1, 2}, {2, 1}, {2, 2}, {1, 3}, {3, 1}, {2, 3}, {3, 2}, {3, 3}};
const char* const kCols[] = {"Simulation", "Redshift", "Type", "Field", "Component"};
enum { C_SIM, C_SNAP, C_TYPE, C_FLD, C_CMP };

std::string group_of(const ex::OutputSet& o) { return ex::output_group(o); }
bool by_run(const std::string& g) { return g == ex::kGroupCustom || g == ex::kGroupOpened; }
// the Redshift menu's key: the snapshot number in a simulation (the redshift without one), else the folder
std::string snap_key(const ex::OutputSet& o) { return ex::output_moment(o); }
std::string base(const std::string& p) { return std::filesystem::path(p).filename().generic_string(); }
// grids.type_order
std::tuple<std::string, bool, bool, std::string> type_order(const ex::OutputSet& o, const std::string& pref) {
    const std::string lab = o.estimator_label();
    const std::string def = o.is_ps() ? "ps_output" : "output";
    return {lab, o.prefix != def, o.prefix != pref, o.prefix};
}

// ---- grid_differences / panel_label
struct Diff {
    std::set<std::string> outs, sims, quantities;
    bool by_prefix = false;
};
std::string quantity(const GridPanelSpec& p, const std::string& gradient) {
    return p.out->field_key(p.field) + "|" + p.shows() + "|" + p.out->gradient_family(p.field, gradient);
}
std::string when(const ex::OutputSet& o) {
    if (o.redshift) return save::at_redshift(*o.redshift);
    const auto k = o.title.find(" · ");
    return k == std::string::npos ? "" : o.title.substr(k + 3);
}
Diff differences(const std::vector<std::optional<GridPanelSpec>>& ps, const std::string& gradient) {
    Diff d;
    std::set<std::string> moments, types;
    for (const auto& p : ps) {
        if (!p) continue;
        d.outs.insert(p->out->root);
        d.sims.insert(run_name(*p->out));
        d.quantities.insert(quantity(*p, gradient));
        moments.insert(run_name(*p->out) + "|" + when(*p->out));
        types.insert(p->out->type_label());
    }
    d.by_prefix = d.outs.size() > moments.size() || types.size() > 1;
    return d;
}
std::string panel_label(const GridPanelSpec& p, const Diff& d, const std::string& gradient) {
    if (!p.title.empty()) return p.title;
    const ex::OutputSet& o = *p.out;
    const std::string w = run_name(o), t = when(o);
    const std::string tag = d.by_prefix ? " · " + o.type_label() : "";
    std::vector<std::string> parts;
    if (d.outs.size() > 1) parts.push_back((d.sims.size() > 1 ? w + " · " : "") + (t.empty() ? w : t) + tag);
    if (d.quantities.size() > 1)
        parts.push_back(o.field_label(p.field, o.gradient_family(p.field, gradient)) + ex::component_suffix(p.shows()));
    std::string s;
    for (const auto& x : parts) s += (s.empty() ? "" : "\n") + x;
    return s.empty() ? (t.empty() ? w : t) : s;
}
}  // namespace

std::string readout_text(char x, double at_x, char y, double at_y, bool box, const std::string& cell, const std::string& value) {
    return fmt("%c = %.3f, %c = %.3f %s", x, at_x, y, at_y, box ? "Mpc" : "cells") + (cell.empty() ? "" : "   ·   " + cell) + "   ·   " +
           value;
}

std::string run_name(const ex::OutputSet& o) { return o.sim.empty() ? base(o.dir) : o.sim; }
std::string run_label(const ex::OutputSet& o) {
    const std::string t = when(o);
    return run_name(o) + (t.empty() ? "" : " · " + t);
}

std::string value_text(double v, const std::string& field, const std::string& component, int dim, bool log) {
    if (!ex::class_cmap(field, component, dim).empty()) return ex::class_words(v, field, component, dim);
    return !std::isfinite(v) || (log && !(v > 0)) ? "no value" : ss(QString::number(v, 'g', 5));
}

int64_t grid_index(const ex::OutputSet& o, int axis, double position, double rel) {
    if (o.dim == 2) return 0;
    if (o.box) {
        const double lo = o.lo()[size_t(axis)], len = o.length()[size_t(axis)];
        if (position >= lo && position < lo + len)
            return std::clamp<int64_t>(int64_t(std::floor((position - lo) / (len / double(o.n)))), 0, o.n - 1);
    }
    return std::clamp<int64_t>(int64_t(std::llround(rel * double(o.n - 1))), 0, o.n - 1);
}

// ------------------------------------------------------------------------------------------------- the picture
namespace {
std::array<int, 2> rest_of(int axis, int dim) {
    if (dim == 2) return {0, 1};
    std::array<int, 2> r{0, 1};
    for (int a = 0, j = 0; a < 3; a++)
        if (a != axis && j < 2) r[size_t(j++)] = a;
    return r;
}
// a hi-res panel at least twice the tile: its block means by the whole factor first, so the tile shows the plane's
// mean, not every n-th pixel (explore_grid._shrink; the partial edge blocks averaged as the map's are: choice 44; a
// mask's maximum). 'img' rows x cols.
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
// a plane (n0 x n1, rows the first axis) turned into a picture's rows, y up from the first row or ('flip') down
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

// What the figure's panels were made from, kept for the next picture: a change of one panel (of the colours, the range,
// the contour lines' detail) makes again only what depends on it, and panels of one plane (a nested zoom's steps) read
// and smooth it once. Shared with a saved picture's thread; the longest unused goes first. A key begins with the kind of
// thing it names (plane|, range|, tile|, rgb|, lines|), always of one type.
class GridMemo {
public:
    template <class T>
    std::shared_ptr<const T> get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        const auto it = at_.find(key);
        if (it == at_.end()) return nullptr;
        kept_.splice(kept_.begin(), kept_, it->second);
        return std::static_pointer_cast<const T>(it->second->what);
    }
    template <class T>
    std::shared_ptr<const T> put(const std::string& key, std::shared_ptr<const T> what, size_t bytes) {
        std::lock_guard<std::mutex> l(m_);
        static const bool off = std::getenv("LAMINA_NO_GRID_MEMO") != nullptr;
        if (off) return what;
        if (const auto it = at_.find(key); it != at_.end()) drop(it->second);
        kept_.push_front({key, what, int64_t(bytes + key.size()) + 256});
        at_[key] = kept_.begin();
        total_ += kept_.front().bytes;
        while (double(total_) > most() && !kept_.empty()) drop(std::prev(kept_.end()));
        return what;
    }
    void cap(bool on) {
        std::lock_guard<std::mutex> l(m_);
        capped_ = on;
        while (double(total_) > most() && !kept_.empty()) drop(std::prev(kept_.end()));
    }
    double room() {                                  // what it holds at most (bytes)
        std::lock_guard<std::mutex> l(m_);
        return most();
    }
    int64_t clear() {
        std::lock_guard<std::mutex> l(m_);
        const int64_t b = total_;
        free_later(kept_);
        at_.clear(), total_ = 0;
        return b;
    }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const void> what;
        int64_t bytes = 0;
    };
    double most() const { return std::min(capped_ ? 2e8 : 2e9, lamina::physical_memory_bytes() / 32.0); }
    void drop(std::list<Entry>::iterator it) {
        total_ -= it->bytes;
        at_.erase(it->key);
        kept_.erase(it);
    }
    std::mutex m_;
    std::list<Entry> kept_;                          // the last used first
    std::map<std::string, std::list<Entry>::iterator> at_;
    int64_t total_ = 0;
    bool capped_ = false;                            // a job runs: little is kept (the picture's tiles, some planes)
};
GridMemo& g_grid_memo = *new GridMemo;

// a panel's plane of values, as read and smoothed, or a square cut from one
struct PanelPlane {
    std::string id;                                  // its own, never given again: what is made from it goes by it
    std::shared_ptr<const std::vector<double>> v;    // n0 x n1 (rows the first rest axis)
    int64_t n0 = 0, n1 = 0;
    std::array<double, 4> ext{0, 1, 0, 1};           // (a stack's plane: its extent, Mpc)
    bool finite = false, positive = false;           // a finite value; one above zero
    std::shared_ptr<const ex::VectorField> vectors;  // the vectors whose lengths the values are (a panel of vectors)
    std::shared_ptr<const void> of;                  // what its key names by address, kept from being another's
};
std::shared_ptr<const PanelPlane> keep_plane(const std::string& key, std::shared_ptr<const std::vector<double>> v,
                                             int64_t n0, int64_t n1, const std::array<double, 4>& ext,
                                             std::shared_ptr<const void> of,
                                             std::shared_ptr<const ex::VectorField> vectors = {}) {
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
std::shared_ptr<const PanelPlane> keep_vectors(const std::string& key, std::optional<ex::VectorField> f,
                                               const std::array<double, 4>& ext, std::shared_ptr<const void> of) {
    if (!f) throw std::runtime_error("no vectors in this field");
    auto v = std::make_shared<const ex::VectorField>(std::move(*f));
    return keep_plane(key, std::make_shared<const std::vector<double>>(v->speed().v), v->n0, v->n1, ext, std::move(of), v);
}
// the arrows of a figure's panel along its longer side: fewer in its smaller tiles
int arrows_a_side(int rows, int cols) {
    const int n = std::max(rows, cols);
    return n <= 1 ? ex::kVectorsPerSide : n == 2 ? 40 : 28;
}
std::shared_ptr<const std::vector<double>> held(std::vector<double>&& v) {
    return std::make_shared<const std::vector<double>>(std::move(v));
}
// numbers and names as one key (a number to its last bit)
std::string key_of(std::initializer_list<double> x) {
    std::string s;
    char b[40];
    for (const double v : x) std::snprintf(b, sizeof b, "%.17g|", v), s += b;
    return s;
}
std::string address(const void* p) { return std::to_string(reinterpret_cast<uintptr_t>(p)) + "|"; }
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
bool folds(const GridPanelSpec& p) { return p.versus && ex::named_colours(p.cmap); }
// ... a value of it as the readout says it
std::string difference_text(const GridPanelSpec& p, double v) {
    if (!std::isfinite(v)) return "no value";
    if (folds(p)) return "folded in " + ex::named_colours(p.cmap)->names.at(size_t(std::lround(v)));
    return run_name(*p.out) + " / " + run_name(*p.versus) + " = " + ss(QString::number(std::pow(10.0, v), 'g', 4));
}

// some of a plane's cells (rows from..to, columns from..to)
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
// The part of a plane between 'w' (rows from..to, columns from..to, in its cells) as it lies: whole cells as they are
// ('cells' says which); edges inside cells: the cells in points of which a whole number fits between them, or 1024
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

// Cells of a plane about a panel's own place: along both axes 'count' of them from 'start' on (in cells, below 0 and past
// its end too), 'step' apart. Past an edge a periodic plane goes on at its other side, another has no values. 'frame' is
// taken off its vectors
struct CellsAbout {
    std::array<double, 2> start{0, 0}, step{1, 1};
    std::array<int64_t, 2> count{0, 0};
    bool wraps = true;
    std::array<double, 2> frame{0, 0};
};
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

// lines on a tile cut to it (each piece a line of its own)
std::vector<ct::Polyline> cut_to(const std::vector<ct::Polyline>& lines, double w, double h) {
    std::vector<ct::Polyline> out;
    for (const ct::Polyline& l : lines) {
        if (std::all_of(l.pts.begin(), l.pts.end(), [&](const ct::Point& p) { return p[0] >= 0 && p[0] <= w && p[1] >= 0 && p[1] <= h; })) {
            out.push_back(l);
            continue;
        }
        const size_t n = l.pts.size(), legs = n < 2 ? 0 : l.closed ? n : n - 1;
        ct::Polyline q{{}, false};
        for (size_t i = 0; i < legs; i++) {
            const ct::Point a = l.pts[i], b = l.pts[(i + 1) % n];
            const double dx = b[0] - a[0], dy = b[1] - a[1];
            double t0 = 0, t1 = 1;
            const std::array<double, 4> d{-dx, dx, -dy, dy}, room{a[0], w - a[0], a[1], h - a[1]};
            for (size_t s = 0; s < 4; s++) {
                if (d[s] == 0 && room[s] < 0) t0 = 2;
                else if (d[s] < 0) t0 = std::max(t0, room[s] / d[s]);
                else if (d[s] > 0) t1 = std::min(t1, room[s] / d[s]);
            }
            if (t0 > t1) continue;
            if (q.pts.empty()) q.pts.push_back(t0 > 0 ? ct::Point{a[0] + t0 * dx, a[1] + t0 * dy} : a);
            q.pts.push_back(t1 < 1 ? ct::Point{a[0] + t1 * dx, a[1] + t1 * dy} : b);
            if (t1 < 1 || i + 1 == legs) {
                out.push_back(std::move(q));
                q = ct::Polyline{{}, false};
            }
        }
        if (q.pts.size() > 1) out.push_back(std::move(q));
    }
    return out;
}

void add_line(QPainterPath& to, const ct::Polyline& l, double x0, double y0) {
    if (l.pts.empty()) return;
    to.moveTo(x0 + l.pts[0][0], y0 + l.pts[0][1]);
    for (size_t i = 1; i < l.pts.size(); i++) to.lineTo(x0 + l.pts[i][0], y0 + l.pts[i][1]);
    if (l.closed) to.closeSubpath();
}

// a panel's contour lines on its tile (its top-left corner at 0, 0)
struct PanelLines {
    std::optional<ct::MapLines> m;                   // (nullopt: no level in the range; its own lines emptied:)
    std::vector<std::vector<ct::Polyline>> tile;     // ... in the tile's pixels
    std::vector<ContourLabel> labels;                // ... theirs ('level': its number)
};
struct PanelLevel {                                  // its line of another field, on its tile
    std::vector<ct::Polyline> tile;
};
struct PanelTile {
    std::vector<uint8_t> rgb;
    int64_t nodata = 0;
};

// a panel's contour lines stroked for the canvas: the layer's pixels where they lie
struct PanelStrokes {
    QImage part;
    QPoint at;
};
// What the canvas shows of the picture, made here instead of on the screen's thread: the picture shrunk to its pixels,
// and the contour layer (stroke_contours' pixels). Each panel's lines are stroked on their own and kept, so a change of
// one panel strokes that one; where lines of two panels meet in a pixel (panels that touch) all are stroked together.
// Returns the panels stroked anew.
int prepare_canvas(GridResult& r) {
    CanvasGeom g = r.req.geom;
    if (g.size.isEmpty() || r.w <= 0 || r.h <= 0) return 0;
    g.view = {0, 0, 1, 1};                           // (a new picture is shown whole)
    const CanvasLayout L = canvas_layout(g, r.w, r.h, 1.0);
    if (r.prep.scaled.isNull()) {
        r.prep.src = L.src, r.prep.size = L.px;
        r.prep.scaled = shrink_shown(r.rgb.data(), r.w, r.h, L.src, L.px);
    }
    if (r.contours.empty() && r.vectors.empty()) return 0;
    const ContourKey key = contour_key(g, r.w, r.h, 1.0);
    if (key.dev.isEmpty()) return 0;
    if (!r.vectors.empty() && r.prep.arrows.isNull()) r.prep.arrows = stroke_arrows(r.vectors, key), r.prep.arrows_key = key;
    if (r.contours.empty()) return 0;
    const std::string canvas = key_of({double(key.dev.width()), double(key.dev.height()), key.dpr, key.pt, key.t.x(),
                                       key.t.y(), key.t.width(), key.t.height(), key.f.x(), key.f.y(), key.f.width(),
                                       key.f.height(), double(key.w), double(key.h)});
    std::vector<std::shared_ptr<const PanelStrokes>> parts;
    std::vector<std::pair<const GridSavePanel*, size_t>> anew;      // the panels not stroked yet, their place in 'parts'
    for (const auto& sp : r.save) {
        if (!sp || sp->contours_end == sp->contours_begin) continue;
        parts.push_back(g_grid_memo.get<PanelStrokes>(sp->strokes_key + canvas));
        if (!parts.back()) anew.push_back({&*sp, parts.size() - 1});
    }
    auto stroke = [&](const GridSavePanel& sp) {
        const std::vector<ContourLayer> mine(r.contours.begin() + std::ptrdiff_t(sp.contours_begin),
                                             r.contours.begin() + std::ptrdiff_t(sp.contours_end));
        double wide = 0;
        for (const auto& c : mine) wide = std::max(wide, std::max(0.6, c.width_pt * key.pt));
        // (where its lines reach: a periodic plane's go half a cell past the tile)
        double x0 = r.w, x1 = 0, y0 = r.h, y1 = 0;
        for (const auto& c : mine)
            for (int i = 0; i < c.path.elementCount(); i++) {
                const auto e = c.path.elementAt(i);
                x0 = std::min(x0, e.x), x1 = std::max(x1, e.x), y0 = std::min(y0, e.y), y1 = std::max(y1, e.y);
            }
        const double sx = key.f.width() / key.w * key.dpr, sy = key.f.height() / key.h * key.dpr;
        const int m = int(std::ceil(wide * key.dpr)) + 3;
        const QRect at = QRect(QPoint(int(std::floor(key.f.x() * key.dpr + x0 * sx)) - m,
                                      int(std::floor(key.f.y() * key.dpr + y0 * sy)) - m),
                               QPoint(int(std::ceil(key.f.x() * key.dpr + x1 * sx)) + m,
                                      int(std::ceil(key.f.y() * key.dpr + y1 * sy)) + m))
                             .intersected(QRect(QPoint(0, 0), key.dev));
        auto s = std::make_shared<PanelStrokes>();
        if (at.isValid()) s->part = stroke_contours(mine, key, 0, at), s->at = at.topLeft();
        const size_t bytes = size_t(s->part.sizeInBytes());
        return g_grid_memo.put<PanelStrokes>(sp.strokes_key + canvas, s, bytes);
    };
    // (one after the other: a nested zoom's first panel has nearly all of the lines)
    for (const auto& [sp, k] : anew) parts[k] = stroke(*sp);
    const int made = int(anew.size());
    QImage layer = clear_layer(key.dev);
    uchar* const bits = layer.bits();
    const qsizetype stride = layer.bytesPerLine();
    std::atomic<bool> apart{true};
#pragma omp parallel for schedule(static)
    for (int row = 0; row < key.dev.height(); row++) {
        QRgb* const to = reinterpret_cast<QRgb*>(bits + row * stride);
        for (const auto& p : parts) {
            const int y = row - p->at.y();
            if (y < 0 || y >= p->part.height()) continue;
            const QRgb* from = reinterpret_cast<const QRgb*>(p->part.constScanLine(y));
            QRgb* const at = to + p->at.x();
            const int n = p->part.width();
            uint32_t both = 0;                       // (no branch: a crowded map's rows are half strokes)
            for (int x = 0; x < n; x++) both |= uint32_t(from[x] != 0) & uint32_t(at[x] != 0), at[x] |= from[x];
            if (both) apart = false;
        }
    }
    layer.setDevicePixelRatio(key.dpr);
    r.prep.contours = apart ? layer : stroke_contours(r.contours, key);
    r.prep.key = key;
    return apart ? made : int(parts.size());
}
}  // namespace

// a range as ex::colorize draws it: about 0 for a diverging field
static std::pair<double, double> as_drawn(std::pair<double, double> r, bool symmetric) {
    if (symmetric) {
        const double m = std::max(std::fabs(r.first), std::fabs(r.second));
        r = m > 0 ? std::pair<double, double>{-m, m} : std::pair<double, double>{-1.0, 1.0};
    }
    if (!(r.second > r.first)) r.second = r.first + 1.0;
    return r;
}

void cap_grid_memo(bool on) { g_grid_memo.cap(on); }
int64_t drop_grid_memo() { return g_grid_memo.clear(); }

std::vector<double> GridSavePanel::values() const { return plane ? turned(*plane, n0, n1, false) : std::vector<double>{}; }

namespace {
// A panel's whole plane as found for a picture, or what stands in its place until it is
struct FoundPanel {
    std::shared_ptr<const PanelPlane> pl;            // (null: nothing yet)
    std::array<double, 4> ext{0, 1, 0, 1};           // its extent (Mpc; cells without a box)
    std::shared_ptr<const PanelPlane> level;         // the plane that its line of another field is of
    bool hires = false;                              // of the map's slice stack
    GridColours cube;                                // the whole cube's range
    // '' itself; 'coarse': its coarse copy's plane; 'before': what its cell showed in the picture before; 'nothing'
    std::string stand_in;
    bool range_waits = false;                        // drawn in its slice's colours until the cube's range is there
};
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
// whether it shows a square about a place of its own
bool has_place(const GridRequest& q, const GridPanelSpec& p) { return p.place && p.out->dim == 3 && p.out->box && !q.zoom; }
// its cell along the slice's axis (a difference panel's: of the coarser of the two grids)
int64_t panel_index(const GridRequest& q, const GridPanelSpec& p) {
    if (p.versus && p.versus->n < p.out->n) return grid_index(*p.versus, q.axis, q.position, q.rel);
    const bool own = has_place(q, p) && !(p.versus && p.versus->n != p.out->n);
    return grid_index(*p.out, q.axis, own ? p.place->centre[size_t(q.axis)] : q.position, q.rel);
}
// a panel's own output, and for a difference the other one: as panels of their grids' planes
std::vector<GridPanelSpec> of_outputs(const GridPanelSpec& p) {
    std::vector<GridPanelSpec> out{p};
    out[0].versus = nullptr;
    if (p.versus) out.push_back(out[0]), out[1].out = p.versus;
    return out;
}
double plane_sigma(const GridRequest& q, const GridPanelSpec& p) {
    return ex::class_cmap(p.field, p.component, p.out->dim).empty() ? p.out->smooth_cells(q.smooth_mpc) : 0.0;
}
// what a plane of a panel's output's grid is kept by
std::string grid_plane_key(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    return "plane|grid|" + address(p.out.get()) + p.field + "|" + p.shows() + "|" + q.gradient + "|" +
           key_of({double(o.dim == 2 ? 2 : q.axis), double(idx), double(p.thickness), plane_sigma(q, p), double(q.smooth3d)}) +
           files_now(ex::source_files(o, p.field, q.gradient)) + (p.vectors ? files_now(ex::source_files(o, "density")) : "");
}
// ... that plane, smoothed
std::shared_ptr<const PanelPlane> grid_plane(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    const int axis = o.dim == 2 ? 2 : q.axis;
    const double sigma = plane_sigma(q, p);
    const std::string key = grid_plane_key(q, p, idx);
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    if (p.vectors)
        return keep_vectors(key, ex::vector_field(o, p.field, axis, idx, sigma, q.gradient, p.thickness, std::nullopt, q.smooth3d), {}, p.out);
    ex::Plane pl;
    if (p.thickness > 1) {
        pl = ex::slab_plane(o, p.field, axis, idx, p.thickness, p.component, q.gradient);
        ex::smooth(pl, sigma, o.wraps());
    } else {
        pl = ex::map_plane(o, p.field, axis, idx, p.component, q.gradient, sigma, q.smooth3d);
    }
    return keep_plane(key, held(std::move(pl.v)), pl.n0, pl.n1, {}, p.out);
}
// a difference panel's: of its two outputs' planes, on the coarser grid's cells where they differ (smoothed in 2D then, as
// the map compares)
std::shared_ptr<const PanelPlane> versus_plane(const GridRequest& q, const GridPanelSpec& p, int64_t idx) {
    const ex::OutputSet& o = *p.out;
    // (a Gaussian after another: their widths' squares add up)
    const double more = std::sqrt(std::max(0.0, p.least_mpc * p.least_mpc - q.smooth_mpc * q.smooth_mpc));
    const auto two = of_outputs(p);
    if (p.versus->n == o.n) {
        const auto a = grid_plane(q, two[0], idx), b = grid_plane(q, two[1], idx);
        return difference_plane(*a, *b, folds(p), o.smooth_cells(more), o.wraps());
    }
    const int axis = o.dim == 2 ? 2 : q.axis;
    const int64_t m = std::min(o.n, p.versus->n), thick = std::max<int64_t>(1, std::llround(double(p.thickness * m) / double(o.n)));
    const auto coarse = [&](const ex::OutputSet& from, const std::shared_ptr<const ex::OutputSet>& held_by) {
        const double sigma = from.smooth_cells(q.smooth_mpc, m);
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
// A panel's plane, as read and smoothed, and its whole cube's range. 'plane': given the plane before its range is
// looked for (without it a mean-field derivative's plane comes with its range: one pass over the velocity grid)
FoundPanel find_panel(const GridRequest& q, const GridPanelSpec& p, const std::function<void(const FoundPanel&)>& plane = {}) {
    FoundPanel f;
    const ex::OutputSet& o = *p.out;
    const int axis = o.dim == 2 ? 2 : q.axis;
    const int64_t idx = panel_index(q, p);
    const std::array<int, 2> rest = rest_of(axis, o.dim);
    const std::array<double, 4> box = plane_box(o, q.axis);
    f.ext = box;
    if (p.hires && o.dim == 3 && !has_place(q, p)) {        // the map's hi-res slice stack, as the map shows it (smoothed in 2D, in Mpc)
        try {
            const std::string key = "plane|stack|" + address(p.out.get()) + p.hires->data + "|" + p.field + "|" +
                                    p.shows() + "|" + key_of({double(p.hires->k), double(axis), q.smooth_mpc}) +
                                    files_now(ex::stack_files(p.hires->data, p.field));
            auto pl = g_grid_memo.get<PanelPlane>(key);
            if (!pl) {
                const auto along = [&](int j) { return std::string(1, "xyz"[rest[size_t(j)]]); };
                ex::HiresPlane h = ex::stack_plane(p.hires->data, p.hires->k, p.field, p.vectors ? along(0) : p.component, axis);
                const ex::HiresGeom& g = h.geom;
                const double c0 = (g.e0[1] - g.e0[0]) / double(std::max<int64_t>(1, h.plane.n0));
                const double c1 = (g.e1[1] - g.e1[0]) / double(std::max<int64_t>(1, h.plane.n1));
                std::function<void(ex::Plane&)> smooth;
                if (q.smooth_mpc > 0 && c0 > 0 && c1 > 0) {
                    const auto lo = o.lo(), len = o.length();
                    auto whole = [&](int a, const std::array<double, 2>& e) {
                        const double L = len[size_t(a)];
                        return o.box && std::abs(e[0] - lo[size_t(a)]) < 1e-6 * L &&
                               std::abs(e[1] - lo[size_t(a)] - L) < 1e-6 * L;
                    };
                    smooth = [s0 = q.smooth_mpc / c0, s1 = q.smooth_mpc / c1,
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
    const bool with_plane = cube && !plane && !f.hires && p.thickness <= 1 && !q.smooth3d && o.dim == 3 &&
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

// the picture of these panels ('found': one per panel of the request)
GridResult draw_grid(const GridRequest& q, const std::vector<FoundPanel>& found,
                     const std::function<void(const GridResult&)>& before_lines, const std::atomic<bool>* newer) {
    GridResult r;
    r.req = q;
    static const bool times = std::getenv("LAMINA_STEP_TIMES") != nullptr;
    QElapsedTimer clk;
    clk.start();
    double t_planes = 0, t_range = 0, t_lines = 0, t_strokes = 0;       // (ms)
    auto ms = [&] { return double(clk.nsecsElapsed()) / 1e6; };
    struct Item {
        GridPanelSpec p;
        int64_t idx = 0, n0 = 0, n1 = 0;
        std::shared_ptr<const PanelPlane> pl;   // n0 x n1 (rows the first rest axis)
        // the plane its colours and contour lines are of: 'pl', or the whole slice of which 'pl' is the part 'window'
        // (rows from..to, columns from..to, in cells)
        std::shared_ptr<const PanelPlane> of;
        std::array<double, 4> window{0, 0, 0, 0};
        // its contour lines': 'of', or for a panel with a place 'pl' and a cell more on every side ('level': of the field
        // its own line is of)
        std::shared_ptr<const PanelPlane> lined, level;
        std::array<double, 2> origin{0, 0};          // the place that the extent of a panel with a place counts from
        std::array<int64_t, 2> plane_n{0, 0};        // the whole plane's cells and extent
        std::array<double, 4> plane_ext{0, 1, 0, 1};
        std::vector<double> img;                // the picture, y up, once something is to be made from it
        std::string lines_key;                  // what its contour lines are made from
        double lo = 0, hi = 1;
        GridColours cube;                       // the whole cube's range
        bool log = false, sym = false, finite = false, hires = false, whole = true, about = false;      // (about: its place)
        std::string stand_in;                   // FoundPanel's
        bool range_waits = false;
        std::string key;
        std::array<double, 4> ext{0, 1, 0, 1};     // the panel's extent (Mpc; cells without a box)
        std::array<int, 2> rest{0, 1};
        int step = -1;                      // the nested zoom's step
        std::string shown;
        ex::Square region = ex::kZoomFull;
        std::optional<ex::Cells> cells;
        std::shared_ptr<const ex::VectorField> vf;      // a panel of vectors: the plane's, the part drawn, the part its colours are of
        VectorView drawn;
        std::array<double, 4> coloured{0, 0, 1, 1};
        void take_vectors(const std::shared_ptr<const PanelPlane>& x) {
            vf = x->vectors;
            if (vf) drawn = {(ext[3] - ext[2]) / double(x->n1) / ((ext[1] - ext[0]) / double(x->n0)), {0, 0, 1, 1}};
        }
        std::vector<double>& picture() {
            if (img.empty()) img = turned(*pl->v, n0, n1, true);
            return img;
        }
        const std::vector<double>& values(std::vector<double>& room) {        // what its colour range is from
            if (vf) return room = blocks_shown(*vf, {drawn.aspect, coloured}, ex::kVectorsPerSide).speed;
            return of == pl ? picture() : (room = turned(*of->v, of->n0, of->n1, true));
        }
        void take(std::shared_ptr<const PanelPlane> x) { pl = std::move(x), n0 = pl->n0, n1 = pl->n1; }
        int64_t side = 0;                   // the longer side of the plane shown, or of the one it stands in for (cells)
    };
    const auto& z = q.zoom;
    const bool evaluate = z && z->kind != "view";
    // the colour range of some panels' values ('values': gathered only when it is not known yet)
    auto range_of = [&](const std::vector<Item*>& its, bool log, bool sym, const auto& values) {
        if (const auto* named = ex::named_colours(its[0]->p.cmap)) return named->range();
        const double clip = its[0]->p.clip;
        std::string key = "range|" + key_of({double(log), double(sym), clip});
        for (const Item* i : its) key += i->of->id;
        auto kept = g_grid_memo.get<std::pair<double, double>>(key);
        if (!kept)
            kept = g_grid_memo.put<std::pair<double, double>>(
                key, std::make_shared<const std::pair<double, double>>(
                         ex::value_range(values(), log, clip, 100.0 - clip, sym, true)), sizeof(double) * 2);
        return *kept;
    };
    std::vector<std::optional<Item>> items;
    std::vector<ex::Square> regions;        // (nested zoom) each step's region, in fractions of its box
    for (size_t k = 0; k < q.panels.size(); k++) {
        const auto& p = q.panels[k];
        if (!p) {
            if (z)                          // an empty step: the square it would show, for the steps after it
                regions.push_back(k == 0     ? ex::kZoomFull
                                  : evaluate ? z->regions.at(k)
                                             : ex::zoom_region(regions.back(), z->rel.at(k).value_or(ex::kZoomDefault)).region);
            items.emplace_back();
            continue;
        }
        Item it;
        it.p = *p;
        const ex::OutputSet& o = *p->out;
        const FoundPanel& f = found.at(k);
        it.idx = panel_index(q, *p);
        it.about = has_place(q, *p);
        it.rest = rest_of(o.dim == 2 ? 2 : q.axis, o.dim);
        const std::array<double, 4> box_ext = plane_box(o, q.axis);
        it.ext = f.ext;
        it.hires = f.hires, it.whole = !f.hires;
        it.cube = f.cube;
        it.stand_in = f.stand_in, it.range_waits = f.range_waits;
        it.log = p->log;
        it.sym = p->versus ? !folds(*p) : o.diverging(p->field, p->component) && !it.log;
        it.key = !p->key.empty() ? p->key : quantity(*p, q.gradient) + (p->versus ? "|" + p->versus->root : "");
        const double cells = double(p->versus ? std::min(o.n, p->versus->n) : o.n), wide = q.part && !z ? std::max((*q.part)[1] - (*q.part)[0], (*q.part)[3] - (*q.part)[2]) : 1.0;
        it.side = std::llround(cells * wide);
        if (it.about) it.side = std::max<int64_t>(1, std::llround(2 * p->place->half * cells / std::min(o.length()[size_t(it.rest[0])], o.length()[size_t(it.rest[1])])));
        if (!f.pl) {                        // (nothing of it yet)
            items.push_back(std::move(it));
            continue;
        }
        const bool coarse = it.stand_in == "coarse";
        it.take(f.pl);
        it.plane_n = {it.n0, it.n1}, it.plane_ext = it.ext;
        it.take_vectors(it.pl);
        if (z) {                            // the square of the step before, in whole cells of this plane
            const std::array<int64_t, 2> cells = coarse ? std::array<int64_t, 2>{o.n, o.n} : std::array<int64_t, 2>{it.n0, it.n1};
            const auto sampled = [&](const ex::Square& reg, int res) {
                const std::string key = "plane|sampled|" + it.pl->id + key_of({reg[0], reg[1], reg[2], reg[3], double(res)});
                auto kept = g_grid_memo.get<PanelPlane>(key);
                if (!kept) kept = keep_plane(key, held(ex::sample_region(*it.pl->v, it.n0, it.n1, reg, res)), res, res, {}, {});
                return kept;
            };
            it.step = int(k);
            if (k == 0) {
                it.region = ex::kZoomFull;
                it.cells = ex::Cells{0, cells[0], 0, cells[1]};
                regions.push_back(it.region);
            } else if (evaluate) {          // the square as dragged: evaluated, or sampled until it is
                const ex::Square reg = z->regions.at(k);
                if (p->evaluated) {
                    const GridEvaluated& ev = p->evaluated->found();
                    const std::string key = "plane|evaluated|" + address(p->evaluated.get());
                    auto kept = g_grid_memo.get<PanelPlane>(key);
                    if (!kept)
                        kept = keep_plane(key, std::shared_ptr<const std::vector<double>>(p->evaluated, &ev.plane), ev.n0,
                                          ev.n1, ev.ext, p->evaluated, ev.vectors);
                    it.take(kept);
                    it.stand_in.clear();
                    it.shown = ev.kind;
                    it.ext = ev.ext;
                    it.take_vectors(kept);
                    it.region = ev.region;
                } else {
                    it.take(sampled(reg, std::min(z->res, 1024)));
                    it.shown = p->zoom_wait ? "pending" : "magnified";
                    it.region = reg;
                }
                it.whole = false;
                regions.push_back(reg);
            } else {
                const auto st = ex::zoom_region(regions.back(), z->rel.at(k).value_or(ex::kZoomDefault), cells);
                it.region = st.region;
                it.cells = st.cells;
                it.take(coarse ? sampled(st.region, int(std::clamp<int64_t>(it.n0, 1, 1024))) : cropped(*it.pl, *st.cells));
                it.whole = false;
                regions.push_back(st.region);
            }
            if (!(evaluate && p->evaluated && k > 0) && it.vf) {
                const auto& u = regions.back();     // (rows from..to, columns from..to: the picture's y runs down)
                it.drawn.view = {u[0], 1 - u[3], u[1], 1 - u[2]};
                it.coloured = it.drawn.view;
            }
            if (!p->evaluated || k == 0) {  // the square's own extent (its axes in a saved figure, its voids)
                const auto e = it.ext;
                const double w0 = e[1] - e[0], w1 = e[3] - e[2];
                const auto& u = regions.back();
                it.ext = {e[0] + u[0] * w0, e[0] + u[1] * w0, e[2] + u[2] * w1, e[2] + u[3] * w1};
            }
        }
        it.of = it.pl;
        if (it.about) {                     // a square about its own place, in whole cells
            const std::shared_ptr<const PanelPlane> all = it.pl;
            const std::array<double, 2> n{double(all->n0), double(all->n1)};
            CellsAbout c;
            c.wraps = o.wraps();
            for (size_t j = 0; j < 2; j++) {
                const double lo = it.ext[2 * j], cell = (it.ext[2 * j + 1] - lo) / n[j], side = 2 * p->place->half / cell;
                const size_t a = size_t(it.rest[j]);
                c.count[j] = std::max<int64_t>(1, std::llround(side));
                c.step[j] = side / double(c.count[j]);
                c.start[j] = (p->place->centre[a] - p->place->half - lo) / cell;
                if (std::fabs(c.step[j] - 1) < 1e-6) c.step[j] = 1, c.start[j] = std::round(c.start[j]);
                c.frame[j] = p->vectors ? p->place->frame[a] : 0.0;
                it.origin[j] = lo + c.start[j] * cell + p->place->half;
            }
            const auto at = [](double x) { return int64_t(std::floor(x + 1e-9)); };
            it.cells = ex::Cells{at(c.start[0]), at(c.start[0] + double(c.count[0]) * c.step[0]), at(c.start[1]),
                                 at(c.start[1] + double(c.count[1]) * c.step[1])};
            it.take(plane_about(*all, c));
            if (p->vectors) it.of = it.pl;   // (seen from its own frame: its colours are its own)
            it.take_vectors(it.pl);
            it.ext = {-p->place->half, p->place->half, -p->place->half, p->place->half};
            it.whole = false;
            it.window = {1, 1 + double(it.n0), 1, 1 + double(it.n1)};
            for (size_t j = 0; j < 2; j++) c.start[j] -= c.step[j], c.count[j] += 2;
            it.lined = plane_about(*all, c);
            if (f.level && p->level && f.level->n0 == all->n0 && f.level->n1 == all->n1) it.level = plane_about(*f.level, c);
        } else if (q.part && !z) {          // the same place and size in every panel; its colours are the whole slice's
            const std::shared_ptr<const PanelPlane> all = it.pl;
            const std::array<double, 2> cells{double(all->n0), double(all->n1)};
            std::array<double, 4> ext{};
            for (size_t j = 0; j < 4; j++) {
                const size_t a = j / 2;
                ext[j] = box_ext[2 * a] + (*q.part)[j] * (box_ext[2 * a + 1] - box_ext[2 * a]);
                it.window[j] = std::clamp((ext[j] - it.ext[2 * a]) / (it.ext[2 * a + 1] - it.ext[2 * a]), 0.0, 1.0) * cells[a];
            }
            it.ext = ext;
            it.region = *q.part;
            const auto& w = it.window;
            it.drawn.view = {w[0] / cells[0], 1 - w[3] / cells[1], w[1] / cells[0], 1 - w[2] / cells[1]};
            it.take(part_plane(*all, it.window, it.cells));
        }
        if (!it.lined) it.lined = it.of;
        if (!q.shared && !q.merged) {       // (else from all of the quantity's panels, below)
            const GridColours own = p->fixed ? p->fixed : it.cube;
            std::vector<double> room;
            std::tie(it.lo, it.hi) = own ? as_drawn(*own, it.sym)
                                         : range_of({&it}, it.log, it.sym, [&]() -> const std::vector<double>& { return it.values(room); });
        }
        it.finite = it.log ? it.of->positive : it.of->finite;
        if (it.stand_in != "coarse") it.side = std::max(it.n0, it.n1);
        items.push_back(std::move(it));
    }
    t_planes = ms();
    if (z) {                                // the steps into their cells: everything after works in reading order
        std::vector<std::optional<Item>> placed(items.size());
        for (size_t k = 0; k < items.size(); k++) placed[size_t(z->order.at(k))] = std::move(items[k]);
        items = std::move(placed);
    }
    // choice 27: panels of one quantity share one range, made from all their values pooled and clipped once; in
    // whole-cube colours the one that holds each panel's
    if (q.shared || q.merged) {
        std::map<std::string, std::vector<Item*>> groups;
        for (auto& it : items)
            if (it && it->pl) groups[it->key].push_back(&*it);
        for (auto& group : groups) {
            const std::vector<Item*>& its = group.second;
            GridColours own = its[0]->p.fixed;
            if (!own && std::all_of(its.begin(), its.end(), [](const Item* i) { return i->cube.has_value(); })) {
                own = its[0]->cube;
                for (const Item* i : its)
                    own = {std::min(own->first, i->cube->first), std::max(own->second, i->cube->second)};
            }
            if (own) {
                for (Item* i : its) std::tie(i->lo, i->hi) = as_drawn(*own, i->sym);
                continue;
            }
            const bool waits = std::any_of(its.begin(), its.end(), [](const Item* i) { return i->range_waits; });
            for (Item* i : its) i->range_waits = waits;
            std::vector<double> pool;
            const auto [lo, hi] = range_of(its, its[0]->log, its[0]->sym, [&]() -> const std::vector<double>& {
                size_t all = 0;
                for (Item* i : its) all += i->of->v->size();
                pool.reserve(all);
                const auto add = [&](Item* i) {
                    std::vector<double> room;
                    const std::vector<double>& v = i->values(room);
                    pool.insert(pool.end(), v.begin(), v.end());
                };
                for (Item* i : its)
                    if (i->finite || its.size() == 1) add(i);
                if (pool.empty())
                    for (Item* i : its) add(i);
                return pool;
            });
            for (Item* i : its) i->lo = lo, i->hi = hi;
        }
    }
    t_range = ms() - t_planes;
    // the tiles: every panel coloured, resampled to one tile size (nearest), thin white gaps unless merged (a nested
    // zoom's: room for its lines)
    int64_t big = 0;
    for (const auto& it : items)
        if (it) big = std::max(big, it->side);
    // a small grid's tiles enlarged by a whole factor to at least 256 pixels (the gaps then stay thin on screen)
    const bool vectors = std::any_of(items.begin(), items.end(), [](const auto& it) { return it && (it->vf || it->about); });
    const int64_t least = q.enlarge ? 256 : vectors ? kFullVectorTile : 0, up = big > 0 && big < least ? (least - 1 + big) / big : 1;
    const int T = int(std::min<int64_t>(big * up, q.max_tile));
    // (a part of the slice in its own shape, its longer side a whole slice's)
    const double d0 = q.part && !z ? (*q.part)[1] - (*q.part)[0] : 1.0, d1 = q.part && !z ? (*q.part)[3] - (*q.part)[2] : 1.0;
    const int TW = d0 >= d1 ? T : std::max(1, int(std::lround(T * d0 / d1)));
    const int TH = d1 >= d0 ? T : std::max(1, int(std::lround(T * d1 / d0)));
    const int gap = ex::grid_gap(z.has_value(), q.merged, T);
    const int W = q.cols * TW + gap * (q.cols - 1), H = q.rows * TH + gap * (q.rows - 1);
    r.rgb.assign(size_t(W) * size_t(H) * 3, 255);
    r.w = W, r.h = H, r.tile = TW, r.tile_h = TH, r.gap = gap;
    std::vector<std::optional<GridPanelSpec>> specs;
    for (const auto& it : items) specs.push_back(it ? std::optional<GridPanelSpec>(it->p) : std::nullopt);
    const Diff diff = differences(specs, q.gradient);
    int64_t nodata = 0;
    std::vector<PanelLabel> still;           // the panels there is nothing of yet
    for (size_t k = 0; k < items.size(); k++) {
        const int row = int(k) / q.cols, col = int(k) % q.cols;
        const int y0 = row * (TH + gap), x0 = col * (TW + gap);
        if (items[k] && !items[k]->pl) {
            still.push_back({double(x0), double(y0), qs(panel_label(items[k]->p, diff, q.gradient) + " · reading…"), double(TW), double(TH), {}, 0, 1, false, {}});
            r.shown++;
        }
        if (!items[k] || !items[k]->pl) {
            for (int y = 0; y < TH; y++)
                for (int x = 0; x < TW; x++)
                    for (int c = 0; c < 3; c++) r.rgb[(size_t(y0 + y) * size_t(W) + size_t(x0 + x)) * 3 + size_t(c)] = 238;
            r.panels.emplace_back();
            r.save.emplace_back();
            continue;
        }
        Item& it = *items[k];
        const ex::OutputSet& o = *it.p.out;
        const std::string tile_key = it.pl->id + key_of({double(TW), double(TH), double(it.hires)});
        const std::string on_range = key_of({it.lo, it.hi, double(it.log), double(it.sym), it.p.clip});
        if (q.contours && !it.p.versus && ct::why_not(it.p.field, it.p.cmap).empty())
            it.lines_key = "lines|" + tile_key + on_range +
                           key_of({double(it.p.out->wraps() && it.whole), double(q.detail)});
        auto c = it.vf ? nullptr : g_grid_memo.get<PanelTile>("rgb|" + tile_key + on_range + it.p.cmap);
        if (!c && !it.vf) {
            auto sub = g_grid_memo.get<std::vector<double>>("tile|" + tile_key);
            if (!sub) {
                std::vector<double> src = std::move(it.picture());
                int64_t sh = it.n1, sw = it.n0;      // the picture's rows (y) and columns (x)
                if (it.hires) shrink(src, sh, sw, TW, TH, it.p.field == "caustic");   // a 4096^2 plane on a 1024 tile: its block means
                std::vector<double> t;
                if (sh == TH && sw == TW) {
                    t = std::move(src);
                } else {
                    t.resize(size_t(TH) * size_t(TW));
#pragma omp parallel for schedule(static) if (T >= 256)
                    for (int y = 0; y < TH; y++) {
                        const int64_t sy = int64_t(y) * sh / TH;
                        for (int x = 0; x < TW; x++) t[size_t(y) * size_t(TW) + size_t(x)] = src[size_t(sy * sw + int64_t(x) * sw / TW)];
                    }
                }
                const size_t bytes = t.size() * sizeof(double);
                sub = g_grid_memo.put<std::vector<double>>("tile|" + tile_key, held(std::move(t)), bytes);
            }
            auto k = ex::colorize(*sub, it.p.cmap, it.log, it.p.clip, 100.0 - it.p.clip, it.sym,
                                  std::pair<double, double>{it.lo, it.hi}, true);
            const size_t bytes = k.rgb.size();
            c = g_grid_memo.put<PanelTile>("rgb|" + tile_key + on_range + it.p.cmap,
                                           std::make_shared<const PanelTile>(PanelTile{std::move(k.rgb), k.nodata}), bytes);
        }
        it.img = {};
        if (c) nodata += c->nodata;
        for (int y = 0; c && y < TH; y++)
            std::copy_n(c->rgb.begin() + std::ptrdiff_t(size_t(y) * size_t(TW) * 3), size_t(TW) * 3,
                        r.rgb.begin() + std::ptrdiff_t((size_t(y0 + y) * size_t(W) + size_t(x0)) * 3));
        // arrows on white, panels with no gap on the canvas: an edge, or two side by side read as one (a saved figure has its axes')
        if (it.vf || (q.merged && !q.geom.size.isEmpty())) {
            const int e = std::max(1, TW / 512);
            for (int y = 0; y < TH; y++)
                for (int x = 0; x < TW; x++)
                    if (x < e || y < e || x >= TW - e || y >= TH - e)
                        std::fill_n(r.rgb.begin() + std::ptrdiff_t((size_t(y0 + y) * size_t(W) + size_t(x0 + x)) * 3), 3, uint8_t(150));
        }
        std::string label = (it.p.name.empty() ? "" : it.p.name + " · ") + panel_label(it.p, diff, q.gradient);
        std::string saved_label = label;
        if (z) {                             // the step's number (its row in the table), its magnification
            label = std::to_string(it.step + 1) + " · " + label;
            if (it.step > 0) {
                label += ex::zoom_label_tail(it.region, it.shown, true);
                saved_label += ex::zoom_label_tail(it.region, it.shown, false);
                if (q.smooth_mpc > 0 && (it.shown == "point" || it.shown == "exact")) label += " · not smoothed", saved_label += " · not smoothed";
            }
        }
        if (!it.stand_in.empty()) label += it.stand_in == "coarse" ? " · coarse" : " · reading…";
        else if (it.range_waits) label += " · this slice's range";
        r.labels.push_back({double(x0), double(y0), qs(label), double(TW), double(TH), {}, 0, 1, false, {}});
        GridPanelInfo info{it.p.out->root, it.p.field, it.p.shows(), it.idx, it.p.out->n, it.lo, it.hi, it.log};
        info.hires = it.hires;
        if (it.p.versus) info.versus = it.p.versus->root, info.n = std::min(info.n, it.p.versus->n);
        info.thickness = it.hires ? 1 : it.p.thickness;
        info.n0 = it.n0, info.n1 = it.n1;
        info.step = it.step;
        info.zoom_shown = it.shown;
        info.stand_in = it.stand_in, info.range_waits = it.range_waits;
        if (it.about) info.place = it.p.place;
        if (z || (q.part && !info.place)) info.region = it.region;
        if (it.cells) info.cells = std::array<int64_t, 4>{(*it.cells)[0], (*it.cells)[1], (*it.cells)[2], (*it.cells)[3]};
        // its voids (explore_grid.panel_overlay): over its tile, clipped to it
        std::optional<ex::Overlay> mpc_voids;
        if (it.p.voids && o.dim == 3 && it.stand_in != "before") {
            const int axis = q.axis;
            const double pos = o.lo()[size_t(axis)] + (double(it.idx) + 0.5) * o.length()[size_t(axis)] / double(o.n);
            const double half = 0.5 * double(info.thickness) * o.length()[size_t(axis)] / double(o.n);
            const std::array<double, 4> e{it.ext[0] + it.origin[0], it.ext[1] + it.origin[0], it.ext[2] + it.origin[1], it.ext[3] + it.origin[1]};
            const ex::Overlay ov = ex::void_overlay(it.p.voids.get(), axis, pos, it.rest, {e[0], e[2]}, {e[1], e[3]},
                                                    double(TW), double(TH), half, it.p.voids->periodic);
            const QRectF clip(x0, y0, TW, TH);
            const size_t before = r.voids.outlines.size();
            for (const auto& c : ov.circles) r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, 0.0, false, clip});
            for (const auto& c : ov.ellipses)
                r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, c.angle, false, clip});
            for (const auto& c : ov.dashed) r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, 0.0, true, clip});
            for (size_t i = before; i < r.voids.outlines.size(); i++)
                r.voids.outlines[i].width = it.p.void_line, r.voids.outlines[i].dark = it.vf && it.p.void_line > 1;
            for (const auto& m : ov.marks) r.voids.marks.push_back({x0 + m.x, y0 + m.y, m.own, clip});
            info.voids = int(ov.circles.size() + ov.ellipses.size() + ov.dashed.size());
            mpc_voids = ex::void_overlay(it.p.voids.get(), axis, pos, it.rest, {e[0], e[2]}, {e[1], e[3]}, e[1] - e[0],
                                         e[3] - e[2], half, it.p.voids->periodic);
        }
        r.panels.push_back(info);
        r.shown++;
        {                                    // what a saved picture draws of this panel
            GridSavePanel sp;
            sp.n0 = it.n0, sp.n1 = it.n1, sp.n = o.n;
            sp.plane = it.pl->v;
            sp.lo = it.lo, sp.hi = it.hi, sp.log = it.log, sp.cmap = it.p.cmap, sp.dim = o.dim;
            sp.names = {std::string(1, "xyz"[it.rest[0]]), std::string(1, "xyz"[it.rest[1]])};
            sp.box = bool(o.box);
            sp.ext = it.ext;
            const auto& whole = it.plane_ext;                                 // (axes in cells count the whole slice's)
            sp.corner = {whole[0], whole[2]};
            sp.length = {whole[1] - whole[0], whole[3] - whole[2]};
            if (info.place) {                                                 // (axes from the place)
                sp.corner = {0, 0}, sp.origin = it.origin;
                for (std::string& a : sp.names) a += " − " + a + "ᵥ";
            }
            const std::string fam = o.gradient_family(it.p.field, q.gradient);
            const std::string flabel = o.field_label(it.p.field, fam), ctext = ex::component_suffix(it.p.shows());
            sp.title = flabel + ctext + "\n" + run_label(o) + (diff.by_prefix ? " · " + o.type_label() : "");
            sp.label = saved_label;
            sp.quantity = it.key;
            if (!it.p.title.empty()) sp.title = it.p.title;
            sp.bar_label = ex::colourbar_label(flabel, it.p.field, it.p.shows(), it.log);
            const std::string unit = ex::field_unit(it.p.field);
            const bool comp = !(it.p.component == "value" || it.p.component.empty());
            sp.bar_label_merged = std::string(it.log ? ex::kLog10 : "") + flabel +
                                  (comp ? "\n" + (it.vf ? "in-plane" : ex::component_text(it.p.component)) : "") + (unit.empty() ? "" : " [" + unit + "]");
            if (it.p.versus) sp.bar_label = sp.bar_label_merged = folds(it.p) ? "folded in" : ex::kLog10 + flabel + "\n" + run_name(o) + " / " + run_name(*it.p.versus);
            else if (!it.p.key.empty()) sp.bar_label = sp.bar_label_merged = "";      // (its names say it)
            sp.hubble = o.hubble();
            sp.x0 = x0, sp.y0 = y0;
            if (!it.p.evaluated || it.step <= 0) sp.of_n = it.plane_n, sp.of_ext = it.plane_ext;
            sp.index = it.idx, sp.hires = it.hires;
            sp.voids = std::move(mpc_voids), sp.void_line = it.p.void_line, sp.void_dark = it.vf && it.p.void_line > 1;
            sp.step = it.step;
            sp.zoom_shown = it.shown;
            sp.region = it.region;
            r.save.push_back(std::move(sp));
        }
    }
    if (z) {                                 // the squares and the lines to the panels that show them
        std::vector<std::optional<ex::Square>> regs(items.size());
        for (size_t k = 0; k < items.size(); k++)
            if (items[k]) regs[k] = items[k]->region;
        r.links = ex::grid_zoom_links(z->order, q.cols, T, gap, regs);
        r.pairs = ex::zoom_pairs(z->order, q.cols, regs);
    }
    // the saved figure's title (explore_grid.grid_suptitle): merged or a nested zoom, what every panel shares and the
    // slice; else the slice alone ('' for 2D panels)
    {
        int pdim = 3;
        for (const auto& it : items)
            if (it) {
                pdim = it->p.out->dim;
                break;
            }
        const std::string where = q.position_text.empty() ? "" : " (" + q.position_text + ")";
        const std::string slice_text =
            pdim == 3 ? fmt("slice normal to %c at %.0f%% of the box", "xyz"[q.axis], 100 * q.rel) + where : "";
        if (!q.title.empty()) {
            r.save_title = q.title;
        } else if (!q.merged && !z) {
            r.save_title = slice_text;
        } else {
            std::vector<std::string> head;
            if (diff.quantities.size() == 1)
                for (const auto& it : items)
                    if (it) {
                        const ex::OutputSet& o = *it->p.out;
                        head.push_back(o.field_label(it->p.field, o.gradient_family(it->p.field, q.gradient)) +
                                       ex::component_suffix(it->p.shows()));
                        break;
                    }
            if (diff.sims.size() == 1) head.push_back(*diff.sims.begin());
            if (!slice_text.empty()) head.push_back(slice_text);
            for (const auto& h : head) r.save_title += (r.save_title.empty() ? "" : "   ·   ") + h;
        }
    }
    // the panels of vectors: each one's arrows on its tile
    for (size_t k = 0; k < items.size(); k++) {
        if (!items[k] || !items[k]->vf) continue;
        const Item& it = *items[k];
        GridSavePanel& sp = *r.save[k];
        ArrowLayer a = vector_layer(*it.vf, it.drawn, {it.p.cmap, it.lo, it.hi, it.log, arrows_a_side(q.rows, q.cols)});
        const auto& v = it.drawn.view;
        const double sx = TW / ((v[2] - v[0]) * double(it.vf->n0)), sy = TH / ((v[3] - v[1]) * double(it.vf->n1));
        for (size_t i = 0; i < a.x.size(); i++)
            a.x[i] = sp.x0 + (a.x[i] - v[0] * double(it.vf->n0)) * sx, a.y[i] = sp.y0 + (a.y[i] - v[1] * double(it.vf->n1)) * sy;
        a.spacing *= sx;
        a.clip = QRectF(sp.x0, sp.y0, TW, TH);
        sp.vectors = int(r.vectors.size());
        r.vectors.push_back(std::move(a));
    }
    // one quantity, one range: its colour bar under the picture, as the single map has; or the key some panels share
    std::set<std::pair<double, double>> ranges;
    std::set<std::string> quantities;
    for (const auto& it : items)
        if (it) {
            quantities.insert(it->key);
            if (it->pl) ranges.emplace(it->lo, it->hi);
        }
    const bool one = quantities.size() == 1 && ranges.size() == 1;
    if (one || std::any_of(items.begin(), items.end(), [](const auto& it) { return it && it->pl && !it->p.key.empty(); })) {
        for (const auto& it : items)
            if (it && it->pl && (one || !it->p.key.empty())) {
                const ex::OutputSet& o = *it->p.out;
                r.bar = true, r.bar_key = it->key;
                r.bar_cmap = it->p.cmap;
                r.bar_lo = it->lo, r.bar_hi = it->hi;
                r.bar_log = it->log;
                r.bar_label = ex::colourbar_label(o.field_label(it->p.field, o.gradient_family(it->p.field, q.gradient)),
                                                  it->p.field, it->p.shows(), it->log);
                r.bar_nodata = nodata;
                if (!it->p.key.empty()) r.bar_label = "", r.bar_nodata = 0;
                break;
            }
    }
    size_t labelled = 0;                     // a small one in each of the others
    for (const auto& it : items) {
        if (!it || !it->pl) continue;
        PanelLabel& l = r.labels[labelled++];
        if (r.bar && it->key == r.bar_key) continue;
        l.cmap = it->p.cmap, l.lo = it->lo, l.hi = it->hi, l.log = it->log || (it->p.versus && !folds(it->p));      // (a ratio's numbers)
        l.unit = it->p.versus ? "" : qs(ex::field_unit(it->p.field));
    }
    r.labels.insert(r.labels.end(), still.begin(), still.end());
    // each panel's contour lines on its final range, scaled to its tile; 'before_lines': shown without them meanwhile,
    // when some are to be made
    std::vector<std::shared_ptr<const PanelLines>> lines(items.size());
    bool all_known = true;
    for (size_t k = 0; k < items.size(); k++)
        if (items[k] && !items[k]->lines_key.empty()) {
            lines[k] = g_grid_memo.get<PanelLines>(items[k]->lines_key);
            all_known = all_known && lines[k];
        }
    if (!all_known && before_lines) {
        r.lines_pending = true;
        prepare_canvas(r);
        before_lines(r);
        r.lines_pending = false;
    }
    for (size_t k = 0; k < items.size(); k++) {
        if (!items[k] || !items[k]->pl) continue;
        const Item& it = *items[k];
        GridSavePanel& sp = *r.save[k];
        sp.contours_begin = sp.contours_end = r.contours.size();
        if (it.level) {
            const GridLevel& at = *it.p.level;
            const std::string key = "level|" + it.level->id + key_of({at.value, double(TW), double(TH)});
            auto made = g_grid_memo.get<PanelLevel>(key);
            if (!made) {
                ct::TraceOptions t;
                t.target = std::max<int64_t>(T, it.n0);
                ct::MapLines m;
                m.lines = ct::trace(*it.level->v, it.level->n0, it.level->n1, {at.value}, t).lines;
                m.rows = it.level->n0, m.cols = it.level->n1;
                const double s0 = double(TW) / double(it.n0), s1 = double(TH) / double(it.n1);
                auto own = ct::image_lines(m, s0, s1);
                size_t bytes = 0;
                for (auto& l : own[0])
                    for (auto& p : l.pts) p[0] -= s0, p[1] -= s1;
                auto on = std::make_shared<PanelLevel>();
                on->tile = cut_to(own[0], TW, TH);
                for (const auto& l : on->tile) bytes += l.pts.size() * sizeof(ct::Point) + sizeof l;
                made = g_grid_memo.put<PanelLevel>(key, on, bytes);
            }
            ContourLayer L;
            L.colour = QColor::fromRgbF(float(at.colour[0]), float(at.colour[1]), float(at.colour[2]));
            L.width_pt = at.width_pt;
            for (const auto& l : made->tile) add_line(L.path, l, sp.x0, sp.y0);
            r.panels[k]->level_lines = int(made->tile.size());
            r.contours.push_back(std::move(L));
            sp.levels.push_back(NAN);
            sp.contours_end = r.contours.size();
            sp.strokes_key = "strokes|" + key + key_of({at.width_pt, at.colour[0], at.colour[1], at.colour[2], double(sp.x0), double(sp.y0)});
        }
        if (it.lines_key.empty()) continue;
        auto& ln = lines[k];
        if (!ln) ln = g_grid_memo.get<PanelLines>(it.lines_key);      // (another panel's, traced just now)
        if (!ln) {
            const double t0 = ms();
            ct::TraceOptions t;
            t.target = T;
            const bool part = it.lined != it.pl;
            const auto& w = it.window;
            if (part) {
                t.window.r0 = int64_t(std::floor(w[0] + 1e-4)), t.window.r1 = int64_t(std::ceil(w[1] - 1e-4));
                t.window.c0 = int64_t(std::floor(w[2] + 1e-4)), t.window.c1 = int64_t(std::ceil(w[3] - 1e-4));
            }
            t.periodic = it.p.out->wraps() && it.whole;
            t.diverging = it.sym;
            t.min_px = 6.0;
            t.cancel = newer;
            auto made = std::make_shared<PanelLines>();
            made->m = ct::map_lines(*it.lined->v, it.lined->n0, it.lined->n1, it.p.field, it.lo, it.hi, it.log, it.p.cmap, false,
                                    q.detail, t);
            if (newer && newer->load()) {
                r.lines_pending = true;
                return r;                    // (left: another picture is asked for)
            }
            size_t bytes = 0;
            if (made->m) {
                const double s0 = TW / (part ? w[1] - w[0] : double(it.n0)), s1 = TH / (part ? w[3] - w[2] : double(it.n1));
                made->tile = ct::image_lines(*made->m, s0, s1);
                const double left = part ? w[0] * s0 : 0, top = part ? (double(it.lined->n1) - w[3]) * s1 : 0;
                for (auto& lv : made->tile) {
                    if (!part) break;
                    for (auto& l : lv)
                        for (auto& p : l.pts) p[0] -= left, p[1] -= top;
                    lv = cut_to(lv, TW, TH);
                }
                for (const auto& l : made->m->labels) {
                    const double x = (l.i + 0.5) * s0 - left, y = (double(it.lined->n1) - l.j - 0.5) * s1 - top;
                    if (!part || (x > 0 && y > 0 && x < TW && y < TH)) made->labels.push_back({x, y, l.angle, qs(l.text), {}, double(l.level)});
                }
                made->m->lines.clear();
                for (const auto& lv : made->tile)
                    for (const auto& l : lv) bytes += l.pts.size() * sizeof(ct::Point) + sizeof l;
            }
            r.traced++;
            t_lines += ms() - t0;
            ln = g_grid_memo.put<PanelLines>(it.lines_key, made, bytes);
        }
        if (!ln->m) continue;
        const ct::MapLines& m = *ln->m;
        auto colours = ct::colours(m.levels, it.lo, it.hi, it.p.cmap);
        if (it.vf) std::fill(colours.begin(), colours.end(), kLinesOnWhite);
        for (size_t lv = 0; lv < ln->tile.size(); lv++) {
            const auto& cc = colours[lv];
            ContourLayer L;
            L.colour = QColor::fromRgbF(float(cc[0]), float(cc[1]), float(cc[2]));
            L.width_pt = m.styles[lv].width;
            L.dashed = m.styles[lv].dashed;
            for (const auto& l : ln->tile[lv]) add_line(L.path, l, sp.x0, sp.y0);
            r.contours.push_back(std::move(L));
            sp.levels.push_back(m.levels[lv]);
        }
        for (const auto& l : ln->labels) {
            const size_t lv = size_t(l.level);
            const auto& cc = colours[lv];
            sp.labels.push_back({sp.x0 + l.x, sp.y0 + l.y, l.angle, l.text,
                                 QColor::fromRgbF(float(cc[0]), float(cc[1]), float(cc[2])), m.levels[lv]});
        }
        sp.contours_end = r.contours.size();
        sp.strokes_key = (sp.strokes_key.empty() ? "strokes|" : sp.strokes_key) + it.lines_key + (it.vf ? "white" : it.p.cmap) + "|" + key_of({double(sp.x0), double(sp.y0)});
    }
    t_strokes = ms();
    r.stroked = prepare_canvas(r);
    t_strokes = ms() - t_strokes;
    if (times)
        std::fprintf(stderr, "figure grid: panels %.0f ms, ranges %.0f ms, lines %.0f ms (%d panels), drawn %.0f ms (%d), all "
                     "%.0f ms\n", t_planes, t_range, t_lines, r.traced, t_strokes, r.stroked, ms());
    return r;
}

// Finds a figure's panels a few side by side, each on a thread with its share of the cores: the coarse copies that
// stand in for long reads first, then the panels' planes, each with its range. Two of one grid's files wait for each
// other (the second finds in memory what the first has read). What the next picture does not need is left at once
class PanelFinder {
public:
    struct Task {
        std::string key, file;                       // what it finds; the files it reads
        std::string window;                          // ... the stretch of z-planes read together ('': its plane alone)
        std::shared_ptr<const GridRequest> q;
        GridPanelSpec p;
        std::shared_ptr<const ex::OutputSet> coarse, coarse_versus;      // stands in for the panel's plane: this coarse copy's
        bool computes = false;                       // most of its time goes into computing, not reading: every core
        // (under the finder's lock)
        bool taken = false, done = false, wanted = true;
        std::optional<FoundPanel> found;             // once its plane is there ('done': with its range)
        std::exception_ptr error;
        std::atomic<bool> cancel{false};
    };
    using Tasks = std::vector<std::shared_ptr<Task>>;
    explicit PanelFinder(std::function<void()> moved = {}) : moved_(std::move(moved)) {}
    ~PanelFinder() {
        want({});
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
            for (const auto& t : tasks_) t->cancel = true;
        }
        cv_.notify_all();
        for (auto& t : lanes_) t.join();
    }
    PanelFinder(const PanelFinder&) = delete;
    PanelFinder& operator=(const PanelFinder&) = delete;

    // these from now on (one under way already goes on in the place of the one given), and no other: but one that
    // reads the planes around one of them goes on, as that one waits for it and takes its plane from memory
    void want(Tasks& now) {
        {
            std::lock_guard<std::mutex> l(m_);
            for (const auto& t : tasks_) t->wanted = false;
            std::set<std::string> windows;
            for (auto& t : now) {
                if (!t) continue;
                const auto on = std::find_if(tasks_.begin(), tasks_.end(), [&](const auto& x) { return !x->done && !x->cancel && x->key == t->key; });
                if (on != tasks_.end()) t = *on;
                else tasks_.push_back(t);
                t->wanted = true;
                if (!t->window.empty()) windows.insert(t->window);
            }
            for (const auto& t : tasks_)
                if (!t->wanted && !(t->taken && windows.count(t->window))) t->cancel = true;
            tasks_.remove_if([](const auto& t) { return !t->wanted && (!t->taken || t->done); });
            const size_t lanes = std::min(kLanes, tasks_.size());
            while (lanes_.size() < lanes) lanes_.emplace_back([this] { lane(); });
        }
        cv_.notify_all();
    }
    void want(Tasks&& now) { want(now); }
    struct Seen {
        std::optional<FoundPanel> found;
        bool done = false;
        std::exception_ptr error;
    };
    Seen see(const Task& t) {
        std::lock_guard<std::mutex> l(m_);
        return {t.found, t.done, t.error};
    }
    // these found (the first one's error thrown)
    std::vector<FoundPanel> all(Tasks& now) {
        want(now);
        std::vector<FoundPanel> found(now.size());
        std::unique_lock<std::mutex> l(m_);
        for (size_t k = 0; k < now.size(); k++) {
            if (!now[k]) continue;
            const Task& t = *now[k];
            ended_.wait(l, [&] { return t.done; });
            if (t.error) std::rethrow_exception(t.error);
            found[k] = *t.found;
        }
        return found;
    }

private:
    static constexpr size_t kLanes = 3;              // (more reads at a time make each of them slower, and all of them no faster)
    void lane() {
#ifdef _OPENMP
        const int cores = omp_get_max_threads();
#endif
        for (;;) {
            std::shared_ptr<Task> t;
            size_t beside = 0;                       // the files read, or to be: as many tasks at once
            {
                std::unique_lock<std::mutex> l(m_);
                for (;;) {
                    if (stop_) return;
                    std::set<std::string> read, all;
                    for (const auto& x : tasks_) {
                        if (!x->done) all.insert(x->file);
                        if (x->taken && !x->done) read.insert(x->file);
                    }
                    beside = all.size();
                    for (const bool coarse : {true, false})
                        for (const auto& x : tasks_)
                            if (!t && !x->taken && x->wanted && bool(x->coarse) == coarse && !read.count(x->file)) t = x;
                    if (t) break;
                    cv_.wait(l);
                }
                t->taken = true;
            }
#ifdef _OPENMP
            const int share = t->computes ? 1 : int(std::clamp<size_t>(beside, 1, kLanes));
            omp_set_num_threads(std::max(1, (cores + share - 1) / share));      // (this thread's own parallel regions only)
#endif
            FoundPanel f;
            std::exception_ptr error;
            try {
                const lamina::CancelScope scope(&t->cancel);
                const ex::ForegroundRead reading;           // (the loads and passes ahead wait meanwhile)
                const ex::ForegroundCompute computing;
                if (t->coarse) {
                    GridRequest q = *t->q;
                    q.cube_range = {};
                    GridPanelSpec p = t->p;
                    p.out = t->coarse, p.versus = t->coarse_versus;
                    p.thickness = std::max<int64_t>(1, t->p.thickness * t->coarse->n / t->p.out->n);
                    f = find_panel(q, p);
                    f.stand_in = "coarse";
                    if (t->q->cube_kept && !p.fixed && !p.versus) f.cube = t->q->cube_kept(*t->q, t->p);
                } else {
                    f = find_panel(*t->q, t->p, !moved_ ? std::function<void(const FoundPanel&)>() : [&](const FoundPanel& now) {
                        {
                            std::lock_guard<std::mutex> l(m_);
                            t->found = now;
                        }
                        moved_();
                    });
                }
            } catch (...) {
                error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> l(m_);
                if (!error) t->found = std::move(f);
                t->error = error;
                t->done = true;
                if (!t->wanted) tasks_.remove(t);
            }
            cv_.notify_all();                        // (another one of its file may go)
            ended_.notify_all();
            if (moved_) moved_();
        }
    }
    std::function<void()> moved_;                    // something was found (called by the lanes)
    std::mutex m_;
    std::condition_variable cv_, ended_;
    std::list<std::shared_ptr<Task>> tasks_;
    std::vector<std::thread> lanes_;
    bool stop_ = false;
};

// what an output finds out about itself when first asked: asked here, before several threads ask at once
void know(const ex::OutputSet& o) {
    o.derived_fields(), o.is_ps(), o.mean_field_reason(), o.face_gradient(), o.elements();
}
// the finder's tasks for a picture, one per panel (null: an empty cell; one for panels of the same plane)
PanelFinder::Tasks panel_tasks(const std::shared_ptr<const GridRequest>& q) {
    PanelFinder::Tasks out;
    for (const auto& p : q->panels) {
        out.push_back(nullptr);
        if (!p) continue;
        const ex::OutputSet& o = *p->out;
        know(o);
        if (p->versus) know(*p->versus);
        const bool cube = q->cube_range && !p->fixed && !p->versus, stack = p->hires && !has_place(*q, *p);
        const int64_t at = panel_index(*q, *p);
        auto t = std::make_shared<PanelFinder::Task>();
        t->q = q, t->p = *p;
        t->key = address(p->out.get()) + p->field + "|" + p->shows() + "|" + q->gradient + "|" + (stack ? p->hires->data : "") + "|" +
                 key_of({double(stack ? p->hires->k : -1), double(at), double(q->axis), double(p->thickness), q->smooth_mpc,
                         double(q->smooth3d), double(cube), cube ? p->clip : 0.0, double(cube && p->log)});
        if (stack && q->part) t->key += key_of({(*q->part)[0], (*q->part)[1], (*q->part)[2], (*q->part)[3]});
        if (p->versus) t->key += "|versus " + address(p->versus.get()) + key_of({p->least_mpc, double(folds(*p))});
        const std::string level = p->level && has_place(*q, *p) && o.has(p->level->field) ? p->level->field : "";
        if (!level.empty()) t->key += "|level " + level;
        try {
            for (const auto& f : stack ? ex::stack_files(p->hires->data, p->field) : ex::source_files(o, p->field, q->gradient)) t->file += f + "|";
            if (p->versus)
                for (const auto& f : ex::source_files(*p->versus, p->field, q->gradient)) t->file += f + "|";
        } catch (const std::exception&) {            // (a stack gone: find_panel says what is shown instead)
        }
        t->computes = !stack && (q->smooth3d || p->thickness > 1 || o.computes_mean_field(p->field, q->gradient));
        if (!stack && !p->versus && level.empty() && o.dim == 3 && q->axis == 2 && !o.computes_mean_field(p->field, q->gradient)) t->window = t->file + std::to_string(at / 32);
        const auto same = std::find_if(out.begin(), out.end(), [&](const auto& x) { return x && x->key == t->key; });
        out.back() = same != out.end() ? *same : t;
    }
    return out;
}
// ... those that show the coarse copies meanwhile (null: the plane is there soon, or it has none)
PanelFinder::Tasks coarse_tasks(const PanelFinder::Tasks& own) {
    PanelFinder::Tasks out(own.size());
    for (size_t k = 0; k < own.size(); k++) {
        if (!own[k]) continue;
        const auto first = std::find(own.begin(), own.end(), own[k]) - own.begin();
        if (size_t(first) < k) {
            out[k] = out[size_t(first)];
            continue;
        }
        const GridRequest& q = *own[k]->q;
        const GridPanelSpec& p = own[k]->p;
        if (!q.coarse || (p.hires && !has_place(q, p)) || p.out->dim != 3) continue;
        const int64_t idx = panel_index(q, p);
        const auto two = of_outputs(p);
        if (std::all_of(two.begin(), two.end(), [&](const auto& x) { return bool(g_grid_memo.get<PanelPlane>(grid_plane_key(q, x, idx))); })) continue;
        auto t = std::make_shared<PanelFinder::Task>();
        t->q = own[k]->q, t->p = p;
        t->key = "coarse|" + own[k]->key;
        std::vector<std::shared_ptr<const ex::OutputSet>> copies;
        for (const auto& x : two) {
            copies.push_back(q.coarse(q, x, grid_index(*x.out, q.axis, has_place(q, x) ? x.place->centre[size_t(q.axis)] : q.position, q.rel)));
            if (!copies.back()) break;
            know(*copies.back());
            for (const auto& f : ex::source_files(*copies.back(), p.field, q.gradient)) t->file += f + "|";
        }
        if (!copies.back()) continue;
        t->coarse = copies[0];
        if (p.versus) t->coarse_versus = copies[1];
        out[k] = t;
    }
    return out;
}
// everything a picture is asked for with but its slice: two requests alike in it differ in their slices alone
std::string but_slice(const GridRequest& q) {
    std::string s = q.gradient + "|" + key_of({double(q.rows), double(q.cols), double(q.axis), double(q.detail), q.smooth_mpc, double(q.smooth3d),
                                               double(q.shared), double(q.merged), double(q.contours), double(bool(q.cube_range))});
    if (q.part) s += key_of({(*q.part)[0], (*q.part)[1], (*q.part)[2], (*q.part)[3]});
    for (const auto& p : q.panels) {
        if (!p) {
            s += "-|";
            continue;
        }
        s += address(p->out.get()) + p->field + "|" + p->shows() + "|" + p->cmap + "|" + (p->hires ? p->hires->data : "") + "|" +
             key_of({double(p->log), p->clip, double(p->thickness), p->fixed ? p->fixed->first : NAN, p->fixed ? p->fixed->second : NAN});
        if (p->versus) s += "versus " + address(p->versus.get()) + key_of({p->least_mpc});
        if (p->level) s += "level " + p->level->field + key_of({p->level->value});
        if (has_place(q, *p)) {
            std::array<double, 3> c = p->place->centre;
            c[size_t(q.axis)] -= q.position;
            s += "place " + key_of({c[0], c[1], c[2], p->place->half});
        }
    }
    return s;
}
}  // namespace

GridResult make_grid(const GridRequest& q, const std::function<void(const GridResult&)>& before_lines,
                     const std::atomic<bool>* newer) {
    auto own = panel_tasks(std::make_shared<const GridRequest>(q));
    std::vector<FoundPanel> found(own.size());
    if (ex::background_thread()) {                   // (work ahead: on its one thread)
        for (size_t k = 0; k < own.size(); k++)
            if (own[k]) found[k] = find_panel(q, own[k]->p);
    } else {
        PanelFinder finder;
        found = finder.all(own);
    }
    return draw_grid(q, found, before_lines, newer);
}

// ------------------------------------------------------------------------------------------------- the panel
GridPanel::GridPanel(QVBoxLayout* v, QWidget* owner, std::function<GridContext()> context)
    : QObject(owner), context_(std::move(context)) {
    auto* lrow = new QHBoxLayout;
    auto* layout_label = new QLabel("Layout");
    lrow->addWidget(layout_label);
    layout_ = new QComboBox;
    for (const auto& [r, c] : kLayouts) layout_->addItem(qs(fmt("%d × %d", r, c)), qs(fmt("%dx%d", r, c)));
    lrow->addWidget(layout_);
    lrow->addStretch(1);
    v->addLayout(lrow);
    table_ = new QTableWidget(0, 5);
    QStringList heads;
    for (const char* h : kCols) heads << h;
    table_->setHorizontalHeaderLabels(heads);
    table_->verticalHeader()->setVisible(false);
    table_->verticalHeader()->setDefaultSectionSize(26);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    table_->horizontalHeader()->setSectionResizeMode(C_CMP, QHeaderView::ResizeToContents);
    table_->setSelectionMode(QAbstractItemView::NoSelection);
    table_->setToolTip("A row without a simulation leaves its panel blank");
    v->addWidget(table_, 100);                   // (as high as its rows; what is left under all)
    auto* frow = new WrapRow;
    fill_z_ = new QPushButton("This field across redshifts");
    fill_f_ = new QPushButton("This snapshot across fields");
    fill_t_ = new QPushButton("This snapshot across outputs");
    // (as many a line as fit: the three side by side held the Explore column 670 px wide and the map small)
    for (auto* b : {fill_z_, fill_f_, fill_t_}) frow->addWidget(b);
    v->addLayout(frow);
    auto* brow = new WrapRow;                    // (the ticks on a row of their own)
    auto* range_label = new QLabel("Colour range");
    per_field_ = new QRadioButton("per field");
    per_panel_ = new QRadioButton("per panel");
    per_field_->setToolTip("Panels of one field and component share a range");
    auto* range = new QButtonGroup(this);
    for (auto* b : {per_field_, per_panel_}) range->addButton(b);
    per_field_->setChecked(true);
    brow->addWidget(range_label);
    brow->join();
    brow->addWidget(per_field_);
    brow->join();
    brow->addWidget(per_panel_);
    v->addLayout(brow);
    brow = new WrapRow;
    merge_ = new QCheckBox("Merge the axes");
    brow->addWidget(merge_);
    v->addLayout(brow);
    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setStyleSheet("color: gray");
    v->addWidget(state_);
    v->addStretch(1);
    own_ = {layout_label, layout_, fill_z_, fill_f_, fill_t_, range_label, per_field_, per_panel_, merge_, state_};

    connect(layout_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (nested_) return;
        sync_rows();
        if (shown_) show(true);
    });
    connect(fill_z_, &QPushButton::clicked, this, [this] { fill("redshifts"); });
    connect(fill_f_, &QPushButton::clicked, this, [this] { fill("fields"); });
    connect(fill_t_, &QPushButton::clicked, this, [this] { fill("types"); });
    connect(per_field_, &QRadioButton::toggled, this, [this] {
        if (shared_user_) shared_user_ = shared();        // (a preset's end, while merged panels force it: the choice after them)
        if (shown_) show(true);
    });
    connect(merge_, &QCheckBox::toggled, this, [this] {
        update_merge();
        if (shown_) show(true);
    });
    thread_ = std::thread([this] { loop(); });
}

GridPanel::~GridPanel() {
    if (gz_exact_ && gz_thread_.joinable()) {    // a square's exact run going: ended, not waited for
        gz_exact_->cancel = true;
        gz_exact_->kill();
    }
    if (gz_point_cancel_) *gz_point_cancel_ = true;
    gz_join();
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = newer_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

QWidget* GridPanel::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"grid_layout", layout_},
                                            {"grid_range_field", per_field_}, {"grid_range_panel", per_panel_},
                                            {"grid_merge", merge_},
                                            {"grid_fill_z", fill_z_}, {"grid_fill_f", fill_f_},
                                            {"grid_fill_t", fill_t_},
                                            {"nested_layout", zoom_layout_}, {"grid_zoom_reset", zoom_reset_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

QComboBox* GridPanel::cell(int row, int col) const {
    return row < table_->rowCount() ? qobject_cast<QComboBox*>(table_->cellWidget(row, col)) : nullptr;
}

std::pair<int, int> GridPanel::dims() const {
    const QString d = (nested_ ? zoom_layout_ : layout_)->currentData().toString();
    const auto parts = d.split('x');
    return {parts.value(0).toInt(), parts.value(1).toInt()};
}

std::shared_ptr<const ex::OutputSet> GridPanel::by_root(const std::string& root) const {
    for (const auto& o : outputs_)
        if (o->root == root) return o;
    return nullptr;
}

// ---- the table
void GridPanel::make_row(int i) {
    table_->insertRow(i);
    for (int c = 0; c < 5; c++) {
        auto* w = new QComboBox;
        w->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        w->setMinimumContentsLength(c < C_FLD ? 6 : 8);
        table_->setCellWidget(i, c, w);
    }
    connect(cell(i, C_SIM), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_snaps(i); });
    connect(cell(i, C_SNAP), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_types(i); });
    connect(cell(i, C_TYPE), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] {
        if (auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString())))
            type_pref_[i] = {o->prefix, o->estimator_label(), o->root};
        row_fields(i, true);
    });
    connect(cell(i, C_FLD), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_components(i, false); });
    connect(cell(i, C_CMP), qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { row_edited(); });
}

void GridPanel::sync_rows() {
    const GridContext c = context_();
    outputs_ = c.outputs;
    const auto [rows, cols] = dims();
    const int want = rows * cols;
    while (table_->rowCount() < want) make_row(table_->rowCount());
    const bool hold = hold_;
    hold_ = true;
    for (int i = 0; i < table_->rowCount(); i++) {
        table_->setRowHidden(i, i >= want);
        row_sims(i, ss(cell(i, C_TYPE)->currentData().toString()));
        const auto it = kept_.find(i);
        if (it == kept_.end()) continue;
        const auto [root, field, component] = it->second;
        const bool filled = row(i).has_value();
        const auto o = by_root(root);
        if (!filled && !o) continue;
        kept_.erase(it);
        if (!filled) set_row(i, o, field, component);
    }
    hold_ = hold;
    // (no higher than its rows: what is under it stays in a low window's view)
    table_->setMaximumHeight(table_->horizontalHeader()->sizeHint().height() + want * 26 + 2 * table_->frameWidth());
    update_merge();
}

std::map<int, std::array<std::string, 3>> GridPanel::rows_now() const {
    std::map<int, std::array<std::string, 3>> all = kept_;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i)) all[i] = {p->out->root, p->field, p->shows()};
    return all;
}

namespace {
json::array rows_json(const std::map<int, std::array<std::string, 3>>& rows) {
    json::array out;
    for (const auto& [i, r] : rows) out.push_back(json::object{{"row", i}, {"root", r[0]}, {"field", r[1]}, {"component", r[2]}});
    return out;
}

std::map<int, std::array<std::string, 3>> read_rows(const json::array& d) {
    std::map<int, std::array<std::string, 3>> to;
    for (const auto& v : d) {
        if (!v.is_object()) continue;
        const json::object& o = v.as_object();
        const json::value *i = o.if_contains("row"), *r = o.if_contains("root"), *f = o.if_contains("field"), *c = o.if_contains("component");
        if (i && i->is_int64() && r && r->is_string() && f && f->is_string() && c && c->is_string())
            to[int(i->as_int64())] = {std::string(r->as_string()), std::string(f->as_string()), std::string(c->as_string())};
    }
    return to;
}
}  // namespace

json::array GridPanel::rows() const { return rows_json(nested_ ? parked_ : rows_now()); }

void GridPanel::restore_rows(const json::array& d) {
    auto& to = nested_ == old_nested_ ? kept_ : parked_;
    for (auto& [i, r] : read_rows(d)) to[i] = std::move(r);
    sync_rows();
}

void GridPanel::put_rows(const json::array& d) {
    if (nested_) {
        parked_ = read_rows(d);
        return;
    }
    const bool hold = std::exchange(hold_, true);
    kept_ = read_rows(d);
    led_.clear();
    for (int i = 0; i < table_->rowCount(); i++) set_row(i, nullptr);
    sync_rows();                                 // (takes each kept row whose output is listed)
    hold_ = hold;
    state_->clear();                             // (of the panels before)
    if (shown_ && rows_now().empty()) leave();
    else if (shown_) show(true);
}

void GridPanel::row_sims(int i, const std::string& keep_root) {
    QComboBox* sim = cell(i, C_SIM);
    std::string keep = ss(sim->currentData().toString());
    if (auto kept = by_root(keep_root)) keep = group_of(*kept);
    {
        const QSignalBlocker bl(sim);
        sim->clear();
        sim->addItem(QString::fromUtf8("—"), "");
        fill_simulations(sim, outputs_, keep);
        if (keep.empty() || ss(sim->currentData().toString()) != keep) sim->setCurrentIndex(0);
    }
    row_snaps(i, keep_root);
}

void GridPanel::row_snaps(int i, const std::string& keep_root) {
    QComboBox *sim = cell(i, C_SIM), *snap = cell(i, C_SNAP);
    const std::string grp = ss(sim->currentData().toString());
    auto kept = by_root(keep_root);
    const std::string want = kept ? snap_key(*kept) : ss(snap->currentData().toString());
    std::map<std::string, std::shared_ptr<const ex::OutputSet>> first;
    for (const auto& o : outputs_)
        if (!grp.empty() && group_of(*o) == grp) first.emplace(snap_key(*o), o);
    {
        const QSignalBlocker bl(snap);
        snap->clear();
        std::map<std::string, int> names;
        for (const auto& [k, o] : first) names[base(o->dir)]++;
        for (const auto& [k, o] : first) {
            std::string text;
            if (by_run(grp)) {
                text = names[base(o->dir)] > 1 ? o->dir : base(o->dir);
            } else {
                text = (o->redshift ? save::at_redshift(*o->redshift) + " " : "") +
                       (o->snap ? fmt("(%03lld)", (long long)*o->snap) : "(" + base(o->dir) + ")");
            }
            snap->addItem(qs(text), qs(k));
            snap->setItemData(snap->count() - 1, qs(o->dir), Qt::ToolTipRole);
        }
        int j = want.empty() ? -1 : snap->findData(qs(want));
        if (j < 0) j = snap->count() - 1;      // the default: the newest snapshot (today)
        snap->setCurrentIndex(j);
        snap->setEnabled(snap->count() > 0);
    }
    row_types(i, keep_root);
}

void GridPanel::row_types(int i, const std::string& keep_root) {
    QComboBox *sim = cell(i, C_SIM), *snap = cell(i, C_SNAP), *typ = cell(i, C_TYPE);
    const std::string grp = ss(sim->currentData().toString()), key = ss(snap->currentData().toString());
    std::array<std::string, 3> prev{"", "", ss(typ->currentData().toString())};
    if (auto it = type_pref_.find(i); it != type_pref_.end()) prev = it->second;
    std::vector<std::shared_ptr<const ex::OutputSet>> outs;
    for (const auto& o : outputs_)
        if (!grp.empty() && !key.empty() && group_of(*o) == grp && snap_key(*o) == key) outs.push_back(o);
    const std::string pref = context_().pref_prefix;
    std::stable_sort(outs.begin(), outs.end(),
                     [&](const auto& a, const auto& b) { return type_order(*a, pref) < type_order(*b, pref); });
    std::vector<std::string> labels;
    std::map<std::string, int> dup;
    for (const auto& o : outs) dup[o->type_label()]++;
    for (const auto& o : outs)
        labels.push_back(dup[o->type_label()] > 1 ? o->type_label() + " (" + base(o->dir) + ")" : o->type_label());
    {
        const QSignalBlocker bl(typ);
        typ->clear();
        for (size_t k = 0; k < outs.size(); k++) {
            typ->addItem(qs(labels[k]), qs(outs[k]->root));
        }
        int j = keep_root.empty() ? -1 : typ->findData(qs(keep_root));
        if (j < 0 && !prev[2].empty()) j = typ->findData(qs(prev[2]));
        auto find = [&](auto pred) {
            for (size_t k = 0; k < outs.size(); k++)
                if (pred(*outs[k])) return int(k);
            return -1;
        };
        if (j < 0 && !prev[0].empty() && !prev[1].empty())
            j = find([&](const ex::OutputSet& o) { return o.prefix == prev[0] && o.estimator_label() == prev[1]; });
        if (j < 0 && !prev[1].empty()) j = find([&](const ex::OutputSet& o) { return o.estimator_label() == prev[1]; });
        if (j < 0 && !prev[0].empty()) j = find([&](const ex::OutputSet& o) { return o.prefix == prev[0]; });
        if (j < 0 && !outs.empty()) {           // explore._preferred_prefix
            j = find([&](const ex::OutputSet& o) { return o.prefix == pref; });
            if (j < 0) j = find([&](const ex::OutputSet& o) { return o.prefix == "ps_output"; });
            if (j < 0) j = find([&](const ex::OutputSet& o) { return o.prefix.rfind("ps", 0) == 0; });
            if (j < 0) j = 0;
        }
        typ->setCurrentIndex(j);
        typ->setEnabled(typ->count() > 1);
    }
    row_fields(i, true);
}

void GridPanel::row_fields(int i, bool keep_field) {
    QComboBox* fld = cell(i, C_FLD);
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const QString keep = keep_field ? fld->currentData().toString() : QString();
    {
        const QSignalBlocker bl(fld);
        fld->clear();
        if (o)
            for (const auto& name : o->field_names()) fld->addItem(qs(o->field_label(name)), qs(name));
        const int j = keep.isEmpty() ? -1 : fld->findData(keep);
        fld->setCurrentIndex(j >= 0 ? j : 0);
        fld->setEnabled(o != nullptr);
    }
    row_components(i, keep_field);
}

void GridPanel::row_components(int i, bool keep_component) {
    QComboBox* cmp = cell(i, C_CMP);
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const std::string name = ss(cell(i, C_FLD)->currentData().toString());
    const QString keep = keep_component ? cmp->currentData().toString() : QString();
    {
        const QSignalBlocker bl(cmp);
        cmp->clear();
        if (o && !name.empty())
            for (const auto& c : ex::map_components(*o, name)) cmp->addItem(qs(ex::component_text(c)), qs(c));
        if (!keep.isEmpty() && cmp->findData(keep) >= 0) cmp->setCurrentIndex(cmp->findData(keep));
        cmp->setEnabled(cmp->count() > 1);
    }
    row_edited();
}

void GridPanel::row_edited() {
    for (int i = 0; i < table_->rowCount(); i++)
        for (int c = 0; c < 5; c++)
            if (QComboBox* w = cell(i, c)) w->setToolTip(w->currentText());                // (the column may cut it)
    if (hold_) return;
    led_.clear();
    update_merge();
    if (shown_) show(true);
}

std::optional<GridPanelSpec> GridPanel::row(int i) const {
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const std::string f = ss(cell(i, C_FLD)->currentData().toString());
    if (!o || f.empty()) return std::nullopt;
    GridPanelSpec p;
    p.out = o;
    p.field = f;
    p.component = cell(i, C_CMP)->currentIndex() < 0 ? "value" : ss(cell(i, C_CMP)->currentData().toString());
    p.vectors = p.component == ex::kVectors;
    if (p.vectors) p.component = "norm";
    return p;
}

void GridPanel::set_row(int i, std::shared_ptr<const ex::OutputSet> o, const std::string& field,
                        const std::string& component) {
    const bool hold = hold_;
    hold_ = true;
    if (o) type_pref_[i] = {o->prefix, o->estimator_label(), o->root};
    else type_pref_.erase(i);
    {
        QComboBox* sim = cell(i, C_SIM);
        const QSignalBlocker bl(sim);
        const int j = o ? sim->findData(qs(group_of(*o))) : 0;
        sim->setCurrentIndex(j >= 0 ? j : 0);
    }
    row_snaps(i, o ? o->root : "");
    QComboBox *fld = cell(i, C_FLD), *cmp = cell(i, C_CMP);
    if (!field.empty() && fld->findData(qs(field)) >= 0) {
        {
            const QSignalBlocker bl(fld);
            fld->setCurrentIndex(fld->findData(qs(field)));
        }
        row_components(i, false);
    }
    if (!component.empty() && cmp->findData(qs(component)) >= 0) {
        const QSignalBlocker bl(cmp);
        cmp->setCurrentIndex(cmp->findData(qs(component)));
        cmp->setToolTip(cmp->currentText());
    }
    hold_ = hold;
}

void GridPanel::fill(const std::string& mode) {
    const GridContext c = context_();
    const auto& o = c.current;
    if (!o || c.field.empty()) return;
    outputs_ = c.outputs;
    const auto [rows, cols] = dims();
    const size_t n = size_t(rows * cols);
    struct Plan {
        std::shared_ptr<const ex::OutputSet> o;
        std::string field, component;
    };
    std::vector<Plan> plan;
    auto has = [](const ex::OutputSet& x, const std::string& f) {
        const auto names = x.field_names();
        return std::find(names.begin(), names.end(), f) != names.end();
    };
    if (mode == "redshifts") {
        std::vector<std::shared_ptr<const ex::OutputSet>> sims, same;
        for (const auto& x : outputs_)
            if (group_of(*x) == group_of(*o) && has(*x, c.field)) sims.push_back(x);
        for (const auto& x : sims)
            if ((o->sim.empty() ? x->dir == o->dir : x->prefix == o->prefix) &&
                x->estimator_label() == o->estimator_label())
                same.push_back(x);
        if (same.size() > 1) sims = same;
        std::stable_sort(sims.begin(), sims.end(), [](const auto& a, const auto& b) {
            const std::string ka = a->sim.empty() ? "" : snap_key(*a), kb = b->sim.empty() ? "" : snap_key(*b);
            return std::tie(ka, a->root) < std::tie(kb, b->root);
        });
        const size_t from = sims.size() > n ? sims.size() - n : 0;
        for (size_t k = from; k < sims.size(); k++) plan.push_back({sims[k], c.field, c.component});
    } else if (mode == "fields") {
        auto fields = o->field_names();
        auto it = std::find(fields.begin(), fields.end(), c.field);
        if (it != fields.end()) std::rotate(fields.begin(), it, fields.end());
        for (size_t k = 0; k < std::min(n, fields.size()); k++) plan.push_back({o, fields[k], ""});
    } else if (mode == "types") {
        std::vector<std::shared_ptr<const ex::OutputSet>> outs;
        for (const auto& x : outputs_)
            if (group_of(*x) == group_of(*o) && snap_key(*x) == snap_key(*o) && has(*x, c.field)) outs.push_back(x);
        auto order = [&](const auto& a, const auto& b) {
            return type_order(*a, c.pref_prefix) < type_order(*b, c.pref_prefix);
        };
        std::stable_sort(outs.begin(), outs.end(), order);
        std::vector<std::shared_ptr<const ex::OutputSet>> pick;
        for (const auto& x : outs)
            if (x->root == o->root) pick.push_back(x);
        for (const auto& x : outs)
            if (x->estimator_label() != o->estimator_label()) {
                pick.push_back(x);
                break;
            }
        for (const auto& x : outs)
            if (std::find(pick.begin(), pick.end(), x) == pick.end()) pick.push_back(x);
        if (pick.size() > n) pick.resize(n);
        std::stable_sort(pick.begin(), pick.end(), order);
        for (const auto& x : pick) plan.push_back({x, c.field, c.component});
    }
    const bool hold = hold_;
    hold_ = true;
    kept_.clear();
    led_.clear();
    for (size_t i = 0; i < n; i++) {
        if (i < plan.size()) set_row(int(i), plan[i].o, plan[i].field, plan[i].component);
        else set_row(int(i), nullptr);
    }
    hold_ = hold;
    update_merge();
    show(true);
}

bool GridPanel::merge_applicable() const {
    const int axis = context_().axis;
    std::set<std::vector<double>> boxes;
    const auto [rows, cols] = dims();
    for (int i = 0; i < rows * cols; i++) {
        auto p = row(i);
        if (!p) continue;
        const ex::OutputSet& o = *p->out;
        std::array<int, 2> rest{0, 1};
        if (o.dim == 3)
            for (int a = 0, k = 0; a < 3; a++)
                if (a != axis) rest[size_t(k++)] = a;
        const auto lo = o.lo(), len = o.length();
        std::vector<double> b{double(o.dim)};
        for (int r : rest) b.push_back(std::round(lo[size_t(r)] * 1e6) / 1e6);
        for (int r : rest) b.push_back(std::round(len[size_t(r)] * 1e6) / 1e6);
        boxes.insert(b);
    }
    return boxes.size() == 1;
}

void GridPanel::update_merge() {
    rows_moved_ = true;
    // not with the nested zoom: its panels show different squares, apart for the lines
    const bool zoom = zoom_on();
    const bool ok = merge_applicable() && !zoom;
    merge_->setEnabled(ok);
    merge_->setToolTip(ok ? "" : zoom ? "Not with the nested zoom" : "Needs panels of one box size");
    const bool one = zoom || (ok && merge_->isChecked());     // (one colour bar serves the panels: one range)
    for (QWidget* w : {static_cast<QWidget*>(per_field_), static_cast<QWidget*>(per_panel_)})
        set_use(w, true, one ? "Merged panels share the range of their field" : "");
    const QSignalBlocker bl(per_field_);
    if (one && !shared_user_) {                // forced on meanwhile; the user's own choice comes back after
        shared_user_ = shared();
        per_field_->setChecked(true);
    } else if (!one && shared_user_) {
        (*shared_user_ ? per_field_ : per_panel_)->setChecked(true);
        shared_user_.reset();
    }
}

bool GridPanel::shared() const { return per_field_->isChecked(); }

// ---- the map's choices in its panels
// the rows of the table with an output listed, and those that are others now
GridPanel::Rows GridPanel::table_rows() const {
    Rows all;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i)) all[i] = {p->out->root, p->field, p->shows()};
    return all;
}

bool GridPanel::shows(const Shown& s) const {
    const Rows rows = table_rows();
    return std::any_of(rows.begin(), rows.end(), [&s](const auto& r) { return r.second[1] == s[0] && r.second[2] == s[1]; });
}

void GridPanel::set_rows(const Rows& was, const Rows& now) {
    const bool hold = std::exchange(hold_, true);
    for (const auto& [i, r] : now)
        if (const auto it = was.find(i); it == was.end() || it->second != r) set_row(i, by_root(r[0]), r[1], r[2]);
    hold_ = hold;
}

void GridPanel::follow(std::shared_ptr<const ex::OutputSet> old_out, const std::string& old_field,
                       const std::string& old_component) {
    const GridContext c = context_();
    if (!shown_ || !old_out || !c.current) return;
    outputs_ = c.outputs;
    if (nested_) map_was_ = {c.current->root, c.field, c.component};
    const Rows was = table_rows();
    Rows rows = was;
    along(rows, led_, *old_out, c.current, {old_field, old_component}, {c.field, c.component});
    set_rows(was, rows);
    update_merge();
    show(true);
}

// what the map shows of 'o' when the user chose this field and component: the first field where it lacks that one
GridPanel::Shown GridPanel::there(const ex::OutputSet& o, const Shown& own) {
    const auto names = o.field_names();
    if (names.empty()) return own;
    const std::string field = std::find(names.begin(), names.end(), own[0]) != names.end() ? own[0] : names[0];
    return {field, component_there(o, field, own[1])};
}

// (as a row's menu has it)
std::string GridPanel::component_there(const ex::OutputSet& o, const std::string& field, const std::string& component) {
    const auto all = ex::map_components(o, field);
    return all.empty() ? "value" : std::find(all.begin(), all.end(), component) != all.end() ? component : all[0];
}

GridPanel::Shown GridPanel::along(Rows& rows, Led& led, const Step& s) const {
    const Shown old = there(*s.from, s.was), now = there(*s.to, s.now);
    if (rows.empty()) return now;
    std::set<int> its;                           // (that show the map's field; where the next output has it again they show it again)
    for (const auto& [i, r] : rows)
        if (Shown{r[1], r[2]} == old) its.insert(i);
    along(rows, led, *s.from, s.to, old, now);
    if (old != now)
        for (int i : its)
            if (Shown{rows[i][1], rows[i][2]} == now) led['f'].insert(i);
    return now;
}

void GridPanel::go_along(bool nested, const Step& s, Led* led) {
    outputs_ = context_().outputs;
    const Rows was = nested == nested_ ? table_rows() : parked_;
    Rows rows = was;
    if (nested) {                                // (those that showed the map: the user's field, not the one it was opened with in between)
        const Shown shown = there(*s.from, s.was);
        for (auto& [i, r] : rows)
            if (r == map_was_) r = {s.from->root, shown[0], shown[1]};
    }
    const Shown now = along(rows, led ? *led : led_, s);
    if (nested) map_was_ = {s.to->root, now[0], now[1]};
    if (nested != nested_) {
        parked_ = std::move(rows);
        return;
    }
    set_rows(was, rows);
    update_merge();
}

void GridPanel::go_along(json::array& d, const Step& s, Led& led) {
    outputs_ = context_().outputs;
    Rows rows = read_rows(d);
    along(rows, led, s);
    d = rows_json(rows);
}

void GridPanel::go_along(NestedLook& l, const Step& s, Led& led) {
    outputs_ = context_().outputs;
    const Shown now = along(l.rows, led, s);
    l.map = {s.to->root, now[0], now[1]};
}

// The map went over from one output, field and component to others: the rows that showed it go along, the first one where
// none did
void GridPanel::along(Rows& rows, Led& led, const ex::OutputSet& old_out, std::shared_ptr<const ex::OutputSet> now_out, const Shown& old,
                      const Shown& now) const {
    const bool to_output = old_out.root != now_out->root && follow_output(rows, led, old_out, now_out, old, now);
    const bool to_field = old != now && follow_field(rows, led, old, now);
    if (to_output || to_field) return;
    rows[0] = {now_out->root, now[0], component_there(*now_out, now[0], now[1])};
    for (const char kind : {'s', 'z', 't', 'f'}) led[kind] = {0};
}

// of the rows that show what the map showed, those that went along with its last change of this kind, if any
void GridPanel::lead(Led& all, char kind, std::set<int>& rows) {
    std::set<int>& led = all[kind];
    std::set<int> on;
    std::set_intersection(rows.begin(), rows.end(), led.begin(), led.end(), std::inserter(on, on.end()));
    if (!on.empty()) rows = on;
    led = rows;
}

bool GridPanel::follow_field(Rows& all, Led& led, const Shown& old, const Shown& now) const {
    std::set<int> rows;
    for (const auto& [i, r] : all)
        if (Shown{r[1], r[2]} == old && by_root(r[0])) rows.insert(i);
    lead(led, 'f', rows);
    for (int i : rows) {
        auto& r = all[i];
        const auto out = by_root(r[0]);
        const auto names = out->field_names();
        if (std::find(names.begin(), names.end(), now[0]) != names.end()) r = {r[0], now[0], component_there(*out, now[0], now[1])};
    }
    return !rows.empty();
}

// Another simulation: its panels each at their own redshift there (the nearest it has); another redshift, or else type:
// the panels of the old one. What the map did not change stays the panel's own; one without such an output stays as it is
bool GridPanel::follow_output(Rows& all, Led& led, const ex::OutputSet& old, std::shared_ptr<const ex::OutputSet> now, const Shown& old_field,
                              const Shown& now_field) const {
    const auto type = [](const ex::OutputSet& o) { return std::pair(o.prefix, o.estimator_label()); };
    const char kind = group_of(old) != group_of(*now) ? 's' : snap_key(old) != snap_key(*now) ? 'z' : 't';
    std::set<int> rows;
    for (const auto& [i, r] : all)
        if (const auto o = by_root(r[0]); o && group_of(*o) == group_of(old) &&
                                          (kind == 's' || (kind == 'z' ? snap_key(*o) == snap_key(old) : type(*o) == type(old))))
            rows.insert(i);
    lead(led, kind, rows);
    for (int i : rows) {
        auto& r = all[i];
        const auto out = by_root(r[0]);
        const ex::OutputSet& o = *out;
        const bool with_map = snap_key(o) == snap_key(old);
        const auto want = type(o) == type(old) ? type(*now) : type(o);
        std::shared_ptr<const ex::OutputSet> to;
        double far = INFINITY;
        for (const auto& x : outputs_) {
            if (group_of(*x) != group_of(*now) || type(*x) != want) continue;
            const bool by_z = kind == 's' && !with_map && o.redshift && x->redshift;
            const double d = by_z ? std::fabs(*x->redshift - *o.redshift)
                             : snap_key(*x) == snap_key(with_map ? *now : o) ? 0.0 : INFINITY;
            if (d < far) to = x, far = d;
        }
        if (with_map && want == type(*now)) to = now;
        if (!to) continue;
        const Shown shown{r[1], r[2]};
        const auto names = to->field_names();
        const auto has = [&names](const std::string& f) { return std::find(names.begin(), names.end(), f) != names.end(); };
        if (has(shown[0])) r = {to->root, shown[0], component_there(*to, shown[0], shown[1])};
        else if (shown == old_field && has(now_field[0])) r = {to->root, now_field[0], component_there(*to, now_field[0], now_field[1])};
    }
    return !rows.empty();
}

// ---- showing it
std::optional<GridRequest> GridPanel::request() const {
    const GridContext c = context_();
    if (!c.current) return std::nullopt;
    GridRequest q;
    const auto [rows, cols] = dims();
    bool any = false;
    for (int i = 0; i < rows * cols; i++) {
        auto p = row(i);
        if (p) {
            if (c.look) c.look(*p);
            // a panel of the map's own output shows the map's slice stack at its cell, for a field the stack holds
            // (explore_grid._grid_hires); any other panel the grid's slice
            if (!c.stack.empty() && c.current->dim == 3 && p->out->root == c.current->root) {
                try {
                    const auto st = ex::open_stack(c.stack);
                    const std::string held = ex::stack_field_of(p->field);
                    if (!held.empty() && st->has(held)) p->hires = GridHires{c.stack, c.stack_k};
                } catch (const std::exception&) {
                }
            }
            if (panel_voids) p->voids = panel_voids(p->out);
            any = true;
        }
        q.panels.push_back(p);
    }
    if (!any) return std::nullopt;
    q.rows = rows, q.cols = cols;
    q.axis = c.axis;
    const ex::OutputSet& cur = *c.current;
    // (a stack shown: 'index' is the grid's cell holding the stack's plane, 'at' the plane's own place)
    q.rel = cur.n <= 1 || cur.dim == 2 ? 0.5 : double(c.index) / double(cur.n - 1);
    q.position = cur.dim == 3 ? cur.lo()[size_t(c.axis)] + (double(c.index) + 0.5) * cur.length()[size_t(c.axis)] /
                                                               double(cur.n)
                              : 0.0;
    if (!c.stack.empty() && cur.dim == 3) q.at = c.stack_pos;
    q.smooth_mpc = c.smooth_mpc;
    q.gradient = c.gradient;
    // in 3D only when every panel of the map's field can be (else all in 2D: one colour range, one smoothing)
    q.smooth3d = c.smooth3d;
    q.cube_range = c.cube_range, q.cube_kept = c.cube_kept, q.coarse = c.coarse, q.reads = c.reads;
    q.current = c.current, q.index = c.index, q.stack = c.stack, q.stack_k = c.stack_k;
    if (q.smooth3d)
        for (const auto& p : q.panels)
            if (p && p->field == c.field &&
                !ex::smooth3d_why(*p->out, p->field, c.gradient, false, p->out->smooth_cells(q.smooth_mpc), p->vectors ? 2 : 1).empty())
                q.smooth3d = false;
    q.shared = shared();
    q.zoom = zoom_request(rows, cols, q.axis);
    if (!q.zoom) q.part = c.part;
    q.merged = merge_->isChecked() && merge_->isEnabled() && !q.zoom;
    q.contours = c.contours;
    q.detail = c.detail;
    // the map's slab, as thick in Mpc on every panel's grid (a square's own evaluation is of one plane)
    q.position_text = c.position;
    if (c.thickness > 1 && cur.dim == 3 && !(q.zoom && q.zoom->kind != "view")) {
        const double part = double(c.thickness) / double(cur.n);          // ... in Mpc, or in parts of the box
        for (auto& p : q.panels) {
            if (!p || p->hires || p->out->dim != 3 || !ex::average_why_not(p->field).empty()) continue;
            const double of = cur.box && p->out->box ? part * cur.length()[size_t(q.axis)] / p->out->length()[size_t(q.axis)] : part;
            p->thickness = std::clamp<int64_t>(std::llround(of * double(p->out->n)), 1, p->out->n);
            q.position_text = c.slab;
        }
    }
    if (dress) dress(q);
    return q;
}

void GridPanel::show(bool on) {
    if (hold_) return;
    if (!on) {
        if (shown_) leave();
        return;
    }
    if (shown_ && std::exchange(rows_moved_, false) && rows_changed) rows_changed();
    const GridContext c = context_();
    if (!c.current) return;
    outputs_ = c.outputs;
    if (zoom_on()) {                             // another slice axis is another plane: its squares start over
        const auto [rows, cols] = dims();
        zoom_rels(rows * cols, c.axis);
    }
    auto q = request();
    if (!q) {
        const char* why = "⚠ No panel has an output: choose one in the table";
        if (nested_) gz_note_ = why, gz_say();
        else state_->setText(QString::fromUtf8(why));
        if (shown_) leave();
        return;
    }
    if (!shown_ || shown_nested_ != nested_) {
        if (!shown_ && opening) opening();
        shown_ = true;
        shown_nested_ = nested_;
        if (on_shown) on_shown();
        q = request();                           // (the controls are the grid's by now)
        if (!q) return;
    }
    if (q->zoom) {                               // the values its squares have, or wait for
        gz_attach(*q);
        gz_trim();
        gz_say();
    }
    submit(*q);
}

void GridPanel::refresh() {
    if (shown_) show(true);
}

bool GridPanel::any_panel(const std::function<bool(const GridPanelSpec&)>& can) const {
    const GridContext c = context_();
    const auto [rows, cols] = dims();
    for (int i = 0; i < rows * cols && i < table_->rowCount(); i++)
        if (auto p = row(i)) {
            if (c.look) c.look(*p);
            if (can(*p)) return true;
        }
    return false;
}

bool GridPanel::whole() const {
    if (!last_) return false;
    const auto there = [](const auto& of) { return std::count_if(of.begin(), of.end(), [](const auto& p) { return bool(p); }); };
    return there(last_->panels) >= there(last_->req.panels) &&        // (one still read is a cell without a panel)
           std::none_of(last_->panels.begin(), last_->panels.end(), [](const auto& p) { return p && (!p->stand_in.empty() || p->range_waits); });
}

std::optional<GridPanelInfo> GridPanel::range_of(const std::string& field, const std::string& component) const {
    if (whole())                                 // (else of a coarse panel, or a slice's where the cube's is on its way)
        for (const auto& p : last_->panels)
            if (p && p->field == field && p->component == component) return p;
    return std::nullopt;
}

void GridPanel::undress() {
    dress = {};
    refresh();
}

void GridPanel::leave() {
    shown_ = false;
    if (nested_) swap(false);                    // (its panels wait for the next look)
    gz_say();
    left_ = serial_++;                           // a picture in flight is not shown, nor made any further
    last_.reset();
    {
        std::lock_guard<std::mutex> l(m_);
        pending_.reset();
        newer_ = gone_ = true;
    }
    cv_.notify_all();
    busy_ = false;
    came_from_.reset();
    QuietWork::app().want("grid", {}, kQuietRank);
    if (on_leave) on_leave();
}

void GridPanel::submit(GridRequest q) {
    QuietWork::app().touched();
    q.serial = ++serial_;
    q.geom = context_().geom;
    submitted_ = q.serial;
    {
        std::lock_guard<std::mutex> l(m_);
        pending_ = std::move(q);
        newer_ = true;
        gone_ = false;
    }
    busy_ = true;
    submitted_at_.start();
    cv_.notify_all();
    if (asked) asked();
}

std::optional<double> GridPanel::waited() const {
    if (!shown_ || !busy_ || (last_ && last_->req.serial == submitted_)) return std::nullopt;
    return double(submitted_at_.elapsed()) / 1000;
}

// the picture of the panels found so far; a cell without its own as in the picture before ('was', 'before'), if any
static std::optional<GridResult> so_far(const GridRequest& asked, std::vector<FoundPanel> found, const GridRequest* was,
                                        const std::vector<FoundPanel>& before) {
    GridRequest q = asked;
    q.contours = false;
    for (size_t k = 0; k < found.size(); k++) {
        if (!q.panels[k]) continue;
        if (found[k].pl) {
            found[k].range_waits = q.cube_range && !q.panels[k]->fixed && !q.panels[k]->versus && !found[k].cube && found[k].stand_in.empty();
            continue;
        }
        found[k].stand_in = "nothing";
        found[k].ext = plane_box(*q.panels[k]->out, q.axis);
        const auto& p = was && k < before.size() ? was->panels[k] : q.panels[k];
        if (!was || !p || k >= before.size() || !before[k].pl) {
            if (q.zoom) return std::nullopt;                      // (its squares are drawn on all of its panels)
            continue;
        }
        const bool same = p->out == q.panels[k]->out && p->field == q.panels[k]->field && p->shows() == q.panels[k]->shows() && p->versus == q.panels[k]->versus;
        if (q.zoom && !same) return std::nullopt;
        found[k] = before[k];
        found[k].stand_in = "before";
        if (!same) q.panels[k] = p;
        else if (!q.panels[k]->level || !p->level || q.panels[k]->level->field != p->level->field) found[k].level.reset();
    }
    GridResult r = draw_grid(q, found, {}, nullptr);
    r.req = asked;
    r.lines_pending = true;
    return r;
}

// The worker: finds the panels of the request (PanelFinder) and draws them. A picture that takes longer than kPatience is shown as
// it comes: each panel once its plane is there, before that from its coarse copy, or as its cell was; the panels' labels
// say so, and its contour lines and its colours' whole-cube range come with the whole picture. A newer request takes
// over at once, one of another slice alone after kStep (the pictures of a key held show as they come).
void GridPanel::loop() {
    using clock = std::chrono::steady_clock;
    constexpr std::chrono::milliseconds kPatience{50}, kStep{250};
    PanelFinder finder([this] {
        {
            std::lock_guard<std::mutex> l(m_);
            moved_ = true;
        }
        cv_.notify_all();
    });
    std::shared_ptr<const GridRequest> was;          // the last picture's request and its panels
    std::vector<FoundPanel> before;
    clock::time_point waits{};                       // since when the person waits for a picture
    bool waiting = false;
    for (;;) {
        GridRequest next_one;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || pending_ || gone_; });
            if (stop_) return;
            if (!pending_) {                         // (the map took its place)
                gone_ = false;
                l.unlock();
                finder.want({});
                was.reset(), before.clear();
                waiting = false;
                continue;
            }
            next_one = std::move(*pending_);
            pending_.reset();
            newer_ = false;
        }
        const auto taken = clock::now();
        if (!waiting) waits = taken, waiting = true;
        auto r = std::make_shared<GridResult>();
        const std::string alike = but_slice(next_one);
        std::shared_ptr<const GridRequest> q;
        try {
            if (next_one.prepare) std::exchange(next_one.prepare, {})(next_one);
            q = std::make_shared<const GridRequest>(std::move(next_one));
            // ---- its panels
            auto own = panel_tasks(q), meanwhile = coarse_tasks(own);
            PanelFinder::Tasks all = own;
            all.insert(all.end(), meanwhile.begin(), meanwhile.end());
            finder.want(all);
            std::copy_n(all.begin(), own.size(), own.begin());
            std::copy_n(all.begin() + std::ptrdiff_t(own.size()), own.size(), meanwhile.begin());
            const bool same_cells = was && was->rows == q->rows && was->cols == q->cols && was->axis == q->axis && bool(was->zoom) == bool(q->zoom);
            std::vector<FoundPanel> found(own.size());
            std::vector<int> shown(own.size(), 0);   // what the picture on screen has of each: 1 its coarse copy, 2 its plane
            auto next = std::max(waits + kPatience, taken);
            bool left = false;
            for (;;) {
                bool all_done = true;
                std::vector<int> have(own.size(), 0);
                for (size_t k = 0; k < own.size(); k++) {
                    if (!own[k]) continue;
                    const auto s = finder.see(*own[k]);
                    if (s.error) std::rethrow_exception(s.error);
                    all_done = all_done && s.done;
                    if (s.found) found[k] = *s.found, have[k] = 2;
                    else if (meanwhile[k])
                        if (const auto c = finder.see(*meanwhile[k]); c.done && c.found && !c.error) found[k] = *c.found, have[k] = 1;
                }
                if (all_done) break;
                const bool more = have != shown;
                if (more && clock::now() >= next) {
                    if (auto now = so_far(*q, found, same_cells ? was.get() : nullptr, before))
                        show_picture(std::make_shared<GridResult>(std::move(*now)));
                    shown = have;
                    next = clock::now() + kPatience;
                    continue;
                }
                std::unique_lock<std::mutex> l(m_);
                const auto due = [this] { return stop_ || gone_ || pending_ || moved_; };
                if (pending_ && !stop_ && !gone_ && !q->zoom && clock::now() < taken + kStep && but_slice(*pending_) == alike) {
                    // (the slice is being stepped: this picture first when it is there soon)
                    const auto until = more ? std::min(next, taken + kStep) : taken + kStep;
                    cv_.wait_until(l, until, [this] { return stop_ || gone_ || moved_; });
                } else if (more) {
                    cv_.wait_until(l, next, due);
                } else {
                    cv_.wait(l, due);
                }
                moved_ = false;
                if (stop_) return;
                left = gone_ || (pending_ && (q->zoom || clock::now() >= taken + kStep || but_slice(*pending_) != alike));
                if (left) break;
            }
            if (left) continue;
            // ---- the picture (without its lines while they are made)
            std::function<void(const GridResult&)> first;
            if (!std::getenv("LAMINA_NO_QUICK_LINES"))
                first = [this](const GridResult& f) { show_picture(std::make_shared<GridResult>(f)); };
            *r = draw_grid(*q, found, first, &newer_);
            was = q, before = std::move(found);
        } catch (const std::exception& e) {
            r->req = q ? *q : next_one;
            r->error = e.what();
        }
        waiting = false;
        if (!r->lines_pending) show_picture(r);        // (else cut short for a newer one)
    }
}

// (the worker's thread) a picture made: shown by the screen's thread
void GridPanel::show_picture(std::shared_ptr<GridResult> r) {
    QMetaObject::invokeMethod(
        this,
        [this, r] {
            bool more;
            {
                std::lock_guard<std::mutex> l(m_);
                more = pending_.has_value();
            }
            if (r->req.serial != serial_) {          // a newer one follows (or the grid was left)
                // still busy while a newer request is on its way: the worker may have taken it already (no longer
                // pending), and a test reading the grid then saw this stale picture's panels with the newer
                // request's notes (the Linux CI's t_qt_grid_point: 'magnified' beside 'point values in 0.0 s')
                // (one asked for before the grid was left has no picture to come)
                busy_ = more || (submitted_ > left_ && r->req.serial < submitted_);
                // (while the slice is stepped each picture shows as it comes; not a nested zoom's, whose squares are
                // evaluated for the newest)
                if (!shown_ || r->req.serial <= left_ || r->req.zoom || !r->error.empty()) return;
            } else {
                busy_ = more || r->lines_pending;
                if (!shown_) return;
            }
            if (!r->error.empty()) {
                state_->setText(qs("⚠ Figure not made: " + r->error));
                leave();
                return;
            }
            last_ = r;
            const int n = r->shown;
            int hires = 0;
            std::string hi_text;
            for (const auto& p : r->panels)
                if (p && p->hires) hires++;
            if (hires) {
                for (const auto& p : r->req.panels)
                    if (p && p->hires) {
                        try {
                            const auto st = ex::open_stack(p->hires->data);
                            const std::string what =
                                fmt("%lld×%lld ", (long long)st->nu, (long long)st->nv) + ex::stack_kind(*st);
                            hi_text = hires < n ? fmt("; %d on the hi-res slice (", hires) + what + ")"
                                                : "; on the hi-res slice (" + what + ")";
                        } catch (const std::exception&) {
                        }
                        break;
                    }
            }
            // (panels that follow something each have a slice of their own)
            const bool apart = std::any_of(r->req.panels.begin(), r->req.panels.end(), [&](const auto& p) {
                return p && p->place && std::fabs(p->place->centre[size_t(r->req.axis)] - r->req.position) > 0.51 * p->out->cell(r->req.axis);
            });
            if (!nested_)
                state_->setText(qs(fmt("%d panel%s", n, n == 1 ? "" : "s") +
                                   (apart || r->req.position_text.empty() ? "" : " at " + r->req.position_text) + hi_text));
            if (on_result) on_result(r);
            if (!busy_) look_ahead(*r);
        },
        Qt::QueuedConnection);
}

// The slices beside the one shown, made in the quiet into the memo (QuietWork): the next one the way the last step went,
// then the one on the other side
void GridPanel::look_ahead(const GridResult& now) {
    static constexpr int64_t kMostAhead = int64_t(7e8);            // what one of them may read (bytes)
    const GridRequest& q = now.req;
    std::vector<QuietWork::Job> jobs;
    const bool stack = !q.stack.empty();
    const int64_t at = stack ? q.stack_k : q.index;
    if (came_from_ && at != *came_from_ && std::llabs(at - *came_from_) <= 10) stepped_ = at - *came_from_;
    else if (!came_from_ || at != *came_from_) stepped_ = 1;
    came_from_ = at;
    // (not when three pictures' planes are more than is kept: the slice shown would go for them)
    double bytes = 0;
    for (const auto& p : now.save)
        if (p) bytes += double(std::max<int64_t>(p->of_n[0] * p->of_n[1], p->n0 * p->n1) + now.tile * now.tile_h) * sizeof(double);
    if (q.current && q.current->dim == 3 && 3 * bytes < g_grid_memo.room()) {
        const ex::OutputSet& o = *q.current;
        const size_t a = size_t(q.axis);
        for (const int64_t by : {stepped_, -stepped_}) {
            GridRequest b = q;
            try {
                if (stack) {
                    b.stack_k = q.stack_k + by;
                    const auto st = ex::open_stack(q.stack);
                    if (b.stack_k < 0 || b.stack_k >= st->slices) continue;
                    b.at = ex::stack_position(q.stack, b.stack_k, q.axis);
                    b.index = ex::stack_grid_index(o, q.stack, b.stack_k, q.axis);
                } else {
                    b.index = q.index + by;
                    if (b.index < 0 || b.index >= o.n) continue;
                }
            } catch (const std::exception&) {
                continue;
            }
            b.rel = o.n <= 1 ? 0.5 : double(b.index) / double(o.n - 1);
            b.position = o.lo()[a] + (double(b.index) + 0.5) * o.length()[a] / double(o.n);
            for (auto& p : b.panels) {
                if (!p) continue;
                if (p->hires) p->hires->k = b.stack_k;
                if (p->place) {                              // (moves with the slice, a panel at another redshift too)
                    double& c = p->place->centre[a];
                    const double lo = p->out->lo()[a], len = p->out->length()[a];
                    c += b.position - q.position;
                    if (p->out->wraps() && len > 0) c -= len * std::floor((c - lo) / len);
                }
                p->evaluated.reset();                        // (this slice's own)
                p->voids.reset();
            }
            jobs.push_back({std::to_string(stack ? b.stack_k : b.index),
                            [b](const std::atomic<bool>& stop) {
                                int64_t bytes = 0;               // (a slice that takes a long read is not made ahead)
                                std::set<std::string> counted;   // (a plane that several panels show is read once)
                                for (const auto& p : b.panels) {
                                    if (!p || (p->hires && !has_place(b, *p)) || p->out->dim != 3 || !b.reads) continue;
                                    const int64_t idx = panel_index(b, *p);
                                    for (const GridPanelSpec& x : of_outputs(*p))
                                        if (const std::string key = grid_plane_key(b, x, idx); !g_grid_memo.get<PanelPlane>(key) && counted.insert(key).second) {
                                            const auto one = b.reads(b, x, idx);
                                            if (!one || (bytes += *one) > kMostAhead) return;
                                        }
                                }
                                for (const auto& p : b.panels)
                                    if (p && !stop) find_panel(b, *p);
                                if (!stop) make_grid(b, {}, &stop);
                            }});
        }
    }
    QuietWork::app().want("grid", std::move(jobs), kQuietRank);
}

std::string GridPanel::readout(int x, int y) const {
    if (!last_ || x < 0 || y < 0 || last_->tile <= 0) return "";
    const GridResult& r = *last_;
    const int col = x / (r.tile + r.gap), row = y / (r.tile_h + r.gap), px = x % (r.tile + r.gap), py = y % (r.tile_h + r.gap);
    const size_t k = size_t(row * r.req.cols + col);
    if (col >= r.req.cols || px >= r.tile || py >= r.tile_h || k >= r.save.size() || !r.save[k] || !r.panels[k]->stand_in.empty()) return "";
    const GridSavePanel& p = *r.save[k];
    const std::array<int64_t, 2> n{p.n0, p.n1}, at{int64_t(px) * p.n0 / r.tile, p.n1 - 1 - int64_t(py) * p.n1 / r.tile_h};
    const double v = (*p.plane)[size_t(at[0] * p.n1 + at[1])];
    std::array<double, 2> place{};
    std::array<int64_t, 3> cell{0, 0, 0};
    if (p.dim == 3) cell[size_t(r.req.axis)] = p.index;
    std::array<int64_t, 2> own{0, 0};
    for (size_t j = 0; j < 2; j++) {             // the centre of the plane's own cell there
        const double lo = p.of_ext[2 * j], len = p.of_ext[2 * j + 1] - lo;
        place[j] = p.origin[j] + p.ext[2 * j] + (double(at[j]) + 0.5) / double(n[j]) * (p.ext[2 * j + 1] - p.ext[2 * j]);
        if (!p.of_n[j]) continue;
        if (r.panels[k]->place) place[j] -= len * std::floor((place[j] - lo) / len);      // (over the box's edge)
        own[j] = std::clamp<int64_t>(int64_t(std::floor((place[j] - lo) / len * double(p.of_n[j]))), 0, p.of_n[j] - 1);
        place[j] = lo + (double(own[j]) + 0.5) * len / double(p.of_n[j]);
        cell[size_t(p.names[j][0] - 'x')] = own[j];
    }
    std::string where;
    if (p.of_n[0] && p.hires) where = fmt("stack cell (%lld, %lld)", (long long)own[0], (long long)own[1]);
    else if (p.of_n[0]) where = fmt("cell (%lld, %lld", (long long)cell[0], (long long)cell[1]) + (p.dim == 3 ? ", " + std::to_string(cell[2]) + ")" : ")");
    const GridPanelSpec* two = !r.req.zoom && r.req.panels[k] && r.req.panels[k]->versus ? &*r.req.panels[k] : nullptr;
    return readout_text(p.names[0][0], place[0], p.names[1][0], place[1], p.box, where,
                        two ? difference_text(*two, v) : value_text(v, r.panels[k]->field, r.panels[k]->component, p.dim, p.log));
}

std::optional<std::pair<int, std::array<double, 2>>> GridPanel::place_at(double x, double y) const {
    if (!last_ || !(x >= 0) || !(y >= 0) || last_->tile <= 0) return std::nullopt;
    const GridResult& r = *last_;
    const int col = int(x) / (r.tile + r.gap), row = int(y) / (r.tile_h + r.gap);
    const double u = (x - col * (r.tile + r.gap)) / r.tile, v = (y - row * (r.tile_h + r.gap)) / r.tile_h;
    const size_t k = size_t(row * r.req.cols + col);
    if (col >= r.req.cols || u >= 1 || v >= 1 || k >= r.save.size() || !r.save[k]) return std::nullopt;
    const auto& e = r.save[k]->ext;
    return std::pair{r.save[k]->step, std::array<double, 2>{e[0] + u * (e[1] - e[0]), e[3] - v * (e[3] - e[2])}};
}

// the lines of the picture shown, when still being made, waited for (a saved picture draws what is shown)
void GridPanel::finish_lines() {
    QElapsedTimer t;
    t.start();
    while (shown_ && busy_ && last_ && last_->lines_pending && t.elapsed() < 120000) {
        QApplication::processEvents(QEventLoop::AllEvents, 5);
        QThread::msleep(1);
    }
}

json::array GridPanel::standing_in() const {
    json::array out;
    if (last_ && shown_)
        for (const auto& p : last_->panels) out.emplace_back(p ? p->stand_in : std::string());
    return out;
}

json::object GridPanel::dump() const {
    json::object d;
    d["shown"] = shown_;
    d["busy"] = busy_;
    d["layout"] = ss(layout_->currentData().toString());
    d["state"] = ss(state_->text());
    d["shared"] = shared();
    d["merge"] = merge_->isChecked();
    d["merge_enabled"] = merge_->isEnabled();
    d["table_spare"] = table_->viewport()->height() - table_->verticalHeader()->length();
    d["zoom"] = zoom_on();
    d["nested_layout"] = ss(zoom_layout_->currentData().toString());
    d["zoom_rel"] = [&] {
        json::object o;
        for (const auto& [k, v] : zoom_rel_) o[std::to_string(k)] = json::array{v[0], v[1], v[2], v[3]};
        return o;
    }();
    d["zoom_queue"] = int64_t(gz_queue_.size());
    d["zoom_running"] = gz_running_ ? json::value(gz_running_->job.step) : json::value(nullptr);
    d["zoom_kept"] = int64_t(gz_store_.size());
    d["zoom_text"] = ss(zoom_line_->text());
    json::array rows;
    const auto [nr, nc] = dims();
    for (int i = 0; i < nr * nc && i < table_->rowCount(); i++) {
        json::array r;
        for (int c = 0; c < 5; c++) r.push_back(json::value(ss(cell(i, c)->currentText())));
        r.push_back(json::value(ss(cell(i, C_TYPE)->currentData().toString())));
        rows.push_back(r);
    }
    d["rows"] = rows;
    json::array sims;                             // the first row's Simulation menu
    if (table_->rowCount() > 0)
        for (int k = 0; k < cell(0, C_SIM)->count(); k++) sims.emplace_back(ss(cell(0, C_SIM)->itemText(k)));
    d["sims"] = sims;
    if (last_ && shown_) {
        const GridResult& r = *last_;
        json::array panels;
        for (const auto& p : r.panels) {
            if (!p) {
                panels.push_back(nullptr);
                continue;
            }
            json::object o{{"root", p->root},   {"field", p->field}, {"component", p->component},
                           {"index", p->index}, {"n", p->n},         {"lo", p->lo},
                           {"hi", p->hi},       {"log", p->log},     {"hires", p->hires},
                           {"thickness", p->thickness},
                           {"n0", p->n0},       {"n1", p->n1},       {"voids", p->voids},
                           {"step", p->step},   {"zoom_shown", p->zoom_shown}};
            if (!p->versus.empty()) o["versus"] = p->versus;
            if (p->region) o["region"] = json::array{(*p->region)[0], (*p->region)[1], (*p->region)[2], (*p->region)[3]};
            if (p->cells) o["cells"] = json::array{(*p->cells)[0], (*p->cells)[1], (*p->cells)[2], (*p->cells)[3]};
            if (p->place) {
                const GridPlace& at = *p->place;
                o["place"] = json::object{{"centre", json::array{at.centre[0], at.centre[1], at.centre[2]}}, {"half", at.half},
                                          {"frame", json::array{at.frame[0], at.frame[1], at.frame[2]}}};
                o["level_lines"] = p->level_lines;
            }
            panels.push_back(o);
        }
        d["panels"] = panels;
        d["title"] = r.save_title;
        d["traced"] = r.traced;
        d["size"] = json::array{r.w, r.h, r.tile, r.gap};
        d["tile_h"] = r.tile_h;
        json::array labels;
        json::array bars, ticks;                  // each panel's own colour bar (null: none), and what is written under it
        for (const auto& l : r.labels) {
            labels.push_back(json::value(ss(l.text)));
            bars.push_back(l.cmap.empty() ? json::value(nullptr) : json::value(json::array{l.lo, l.hi, l.log, json::value(ss(l.unit))}));
            json::array texts;
            if (!l.cmap.empty())
                for (const auto& [_, text] : l.ticks()) texts.push_back(json::value(text));
            ticks.push_back(texts);
        }
        d["labels"] = labels;
        d["bars"] = bars, d["bar_ticks"] = ticks;
        d["bar"] = r.bar ? json::value(json::array{r.bar_lo, r.bar_hi, json::value(r.bar_label)}) : json::value(nullptr);
        d["contour_layers"] = int64_t(r.contours.size());
        json::array vectors;                      // each panel of vectors' arrows, how many and their blocks (picture pixels)
        for (const auto& a : r.vectors) vectors.push_back(json::array{int64_t(a.x.size()), a.spacing});
        d["vectors"] = vectors;
        d["void_outlines"] = int64_t(r.voids.outlines.size());
        d["void_marks"] = int64_t(r.voids.marks.size());
        if (r.links) {
            json::array rects, lines;
            for (const auto& x : r.links->rects) rects.push_back(json::array{x[0], x[1], x[2], x[3]});
            for (const auto& x : r.links->lines) lines.push_back(json::array{x[0], x[1], x[2], x[3]});
            d["links"] = json::object{{"rects", rects}, {"lines", lines}, {"T", r.links->T}, {"gap", r.links->gap}};
        }
        // the picture's pixels at each tile's centre (tests: the colours of the shown values)
        json::array centres;
        for (int k = 0; k < r.req.rows * r.req.cols; k++) {
            const int x = (k % r.req.cols) * (r.tile + r.gap) + r.tile / 2, y = (k / r.req.cols) * (r.tile_h + r.gap) + r.tile_h / 2;
            const size_t o = (size_t(y) * size_t(r.w) + size_t(x)) * 3;
            centres.push_back(json::array{r.rgb[o], r.rgb[o + 1], r.rgb[o + 2]});
        }
        d["centres"] = centres;
    }
    return d;
}

}  // namespace lamina::app
