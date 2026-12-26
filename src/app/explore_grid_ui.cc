#include "explore_grid_ui.h"
#include "explore_rows.h"
#include "explore_runs.h"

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

#include "../analysis/explore_contours.h"
#include "../analysis/explore_hires.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/pointstack.h"
#include "../analysis/util.h"
#include "explore_zoom_ui.h"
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
std::string who(const ex::OutputSet& o) { return o.sim.empty() ? base(o.dir) : o.sim; }
std::string when(const ex::OutputSet& o) {
    if (o.redshift) return fmt("z = %.2f", *o.redshift);
    const auto k = o.title.find(" · ");
    return k == std::string::npos ? "" : o.title.substr(k + 3);
}
Diff differences(const std::vector<std::optional<GridPanelSpec>>& ps, const std::string& gradient) {
    Diff d;
    std::set<std::string> moments, types;
    for (const auto& p : ps) {
        if (!p) continue;
        d.outs.insert(p->out->root);
        d.sims.insert(who(*p->out));
        d.quantities.insert(quantity(*p, gradient));
        moments.insert(who(*p->out) + "|" + when(*p->out));
        types.insert(p->out->type_label());
    }
    d.by_prefix = d.outs.size() > moments.size() || types.size() > 1;
    return d;
}
std::string panel_label(const GridPanelSpec& p, const Diff& d, const std::string& gradient) {
    const ex::OutputSet& o = *p.out;
    const std::string w = who(o), t = when(o);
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

std::string value_text(double v, const std::string& component, int dim, bool log) {
    if (ex::is_class_part(component)) return ex::class_words(v, component, dim);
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
        if (off || capped_) return what;
        if (const auto it = at_.find(key); it != at_.end()) drop(it->second);
        kept_.push_front({key, what, int64_t(bytes + key.size()) + 256});
        at_[key] = kept_.begin();
        total_ += kept_.front().bytes;
        const double most = std::min(2e9, lamina::physical_memory_bytes() / 32.0);
        while (double(total_) > most && !kept_.empty()) drop(std::prev(kept_.end()));
        return what;
    }
    void cap(bool on) {
        std::lock_guard<std::mutex> l(m_);
        capped_ = on;
    }
    int64_t clear() {
        std::lock_guard<std::mutex> l(m_);
        const int64_t b = total_;
        kept_.clear(), at_.clear(), total_ = 0;
        return b;
    }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const void> what;
        int64_t bytes = 0;
    };
    void drop(std::list<Entry>::iterator it) {
        total_ -= it->bytes;
        at_.erase(it->key);
        kept_.erase(it);
    }
    std::mutex m_;
    std::list<Entry> kept_;                          // the last used first
    std::map<std::string, std::list<Entry>::iterator> at_;
    int64_t total_ = 0;
    bool capped_ = false;                            // a job runs: nothing is kept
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

// some of a plane's cells (rows from..to, columns from..to)
std::shared_ptr<const PanelPlane> cropped(const PanelPlane& from, const ex::Cells& c) {
    const std::string key = "plane|crop|" + from.id + key_of({double(c[0]), double(c[1]), double(c[2]), double(c[3])});
    if (auto kept = g_grid_memo.get<PanelPlane>(key)) return kept;
    std::vector<double> crop(size_t((c[1] - c[0]) * (c[3] - c[2])));
    for (int64_t i = c[0]; i < c[1]; i++)
        for (int64_t j = c[2]; j < c[3]; j++)
            crop[size_t((i - c[0]) * (c[3] - c[2]) + (j - c[2]))] = (*from.v)[size_t(i * from.n1 + j)];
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
    for (int64_t i = 0; i < m0; i++) {
        const int64_t a = cell(w[0] + (double(i) + 0.5) / double(m0) * d0, from.n0);
        for (int64_t j = 0; j < m1; j++)
            v[size_t(i * m1 + j)] = (*from.v)[size_t(a * from.n1 + cell(w[2] + (double(j) + 0.5) / double(m1) * d1, from.n1))];
    }
    return keep_plane(key, held(std::move(v)), m0, m1, {}, {});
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

// a panel's contour lines on its tile (its top-left corner at 0, 0)
struct PanelLines {
    std::optional<ct::MapLines> m;                   // (nullopt: no level in the range; its own lines emptied:)
    std::vector<std::vector<ct::Polyline>> tile;     // ... in the tile's pixels
    std::vector<ContourLabel> labels;                // ... theirs ('level': its number)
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

GridResult make_grid(const GridRequest& q, const std::function<void(const GridResult&)>& before_lines,
                     const std::atomic<bool>* newer) {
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
        std::array<int64_t, 2> plane_n{0, 0};        // the whole plane's cells and extent
        std::array<double, 4> plane_ext{0, 1, 0, 1};
        std::vector<double> img;                // the picture, y up, once something is to be made from it
        std::string lines_key;                  // what its contour lines are made from
        double lo = 0, hi = 1;
        GridColours cube;                       // the whole cube's range
        bool log = false, sym = false, finite = false, hires = false, whole = true;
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
        const int axis = o.dim == 2 ? 2 : q.axis;
        it.idx = grid_index(o, q.axis, q.position, q.rel);
        it.rest = rest_of(axis, o.dim);
        {
            const auto lo = o.lo(), len = o.length();
            for (int j = 0; j < 2; j++) {
                const int a = it.rest[size_t(j)];
                it.ext[size_t(2 * j)] = o.box ? lo[size_t(a)] : 0.0;
                it.ext[size_t(2 * j + 1)] = it.ext[size_t(2 * j)] + (o.box ? len[size_t(a)] : double(o.n));
            }
        }
        const std::array<double, 4> box_ext = it.ext;
        if (p->hires && o.dim == 3) {       // the map's hi-res slice stack, as the map shows it (smoothed in 2D, in Mpc)
            try {
                const std::string key = "plane|stack|" + address(p->out.get()) + p->hires->data + "|" + p->field + "|" +
                                        p->shows() + "|" + key_of({double(p->hires->k), double(axis), q.smooth_mpc}) +
                                        files_now(ex::stack_files(p->hires->data, p->field));
                it.pl = g_grid_memo.get<PanelPlane>(key);
                if (!it.pl) {
                    const auto along = [&](int j) { return std::string(1, "xyz"[it.rest[size_t(j)]]); };
                    ex::HiresPlane h = ex::stack_plane(p->hires->data, p->hires->k, p->field, p->vectors ? along(0) : p->component, axis);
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
                    if (p->vectors) {
                        std::optional<ex::Plane> density;
                        if (ex::mass_weighted(o, p->field)) try {
                                density = ex::stack_plane(p->hires->data, p->hires->k, "density", "value", axis).plane;
                            } catch (const std::exception&) {     // (a stack without it: plain means)
                            }
                        it.pl = keep_vectors(key, hires_vectors(std::move(h.plane), ex::stack_plane(p->hires->data, p->hires->k, p->field, along(1), axis).plane,
                                                                std::move(density), smooth), of_stack, p->out);
                    } else {
                        if (smooth) smooth(h.plane);
                        it.pl = keep_plane(key, held(std::move(h.plane.v)), h.plane.n0, h.plane.n1, of_stack, p->out);
                    }
                }
                const auto& e = it.pl->ext;
                bool holds = true;              // (a part it does not reach: the grid's slice)
                for (size_t j = 0; j < 2 && q.part; j++) {
                    const double l = it.ext[2 * j], w = it.ext[2 * j + 1] - l, near = 1e-6 * w;
                    holds = holds && l + (*q.part)[2 * j] * w > e[2 * j] - near && l + (*q.part)[2 * j + 1] * w < e[2 * j + 1] + near;
                }
                if (holds) {
                    it.take(it.pl);
                    it.ext = e;
                    it.hires = true;
                    it.whole = false;
                }
            } catch (const std::exception&) {
                it.hires = false;           // a slice not written, a stack gone: the grid's slice
            }
        }
        // (a mean-field derivative's plane comes with its range: one pass over the velocity grid)
        const bool cube = q.cube_range && !p->fixed;
        const bool with_plane = cube && !it.hires && p->thickness <= 1 && !q.smooth3d && o.dim == 3 &&
                                o.computes_mean_field(p->field, q.gradient);
        if (with_plane) it.cube = q.cube_range(q, *p, it.idx, true);
        if (!it.hires) {
            const double sigma = ex::is_class_part(p->component) || ex::is_class_field(p->field) ? 0.0 : o.smooth_cells(q.smooth_mpc);
            const std::string key = "plane|grid|" + address(p->out.get()) + p->field + "|" + p->shows() + "|" +
                                    q.gradient + "|" + key_of({double(axis), double(it.idx), double(p->thickness), sigma, double(q.smooth3d)}) +
                                    files_now(ex::source_files(o, p->field, q.gradient)) +
                                    (p->vectors ? files_now(ex::source_files(o, "density")) : "");
            auto kept = g_grid_memo.get<PanelPlane>(key);
            if (!kept && p->vectors) {
                kept = keep_vectors(key, ex::vector_field(o, p->field, axis, it.idx, sigma, q.gradient, p->thickness, std::nullopt, q.smooth3d), {}, p->out);
            } else if (!kept) {
                ex::Plane pl;
                if (p->thickness > 1) {
                    pl = ex::slab_plane(o, p->field, axis, it.idx, p->thickness, p->component, q.gradient);
                    ex::smooth(pl, sigma, o.wraps());
                } else {
                    pl = ex::map_plane(o, p->field, axis, it.idx, p->component, q.gradient, sigma, q.smooth3d);
                }
                kept = keep_plane(key, held(std::move(pl.v)), pl.n0, pl.n1, {}, p->out);
            }
            it.take(kept);
        }
        if (cube && !with_plane) it.cube = q.cube_range(q, *p, it.idx, false);
        it.plane_n = {it.n0, it.n1}, it.plane_ext = it.ext;
        it.take_vectors(it.pl);
        if (z) {                            // the square of the step before, in whole cells of this plane
            it.step = int(k);
            if (k == 0) {
                it.region = ex::kZoomFull;
                it.cells = ex::Cells{0, it.n0, 0, it.n1};
                regions.push_back(it.region);
            } else if (evaluate) {          // the square as dragged: evaluated, or sampled until it is
                const ex::Square reg = z->regions.at(k);
                if (p->evaluated) {
                    const GridEvaluated& ev = *p->evaluated;
                    const std::string key = "plane|evaluated|" + address(p->evaluated.get());
                    auto kept = g_grid_memo.get<PanelPlane>(key);
                    if (!kept)
                        kept = keep_plane(key, std::shared_ptr<const std::vector<double>>(p->evaluated, &ev.plane), ev.n0,
                                          ev.n1, ev.ext, p->evaluated, ev.vectors);
                    it.take(kept);
                    it.shown = ev.kind;
                    it.ext = ev.ext;
                    it.take_vectors(kept);
                    it.region = ev.region;
                } else {
                    const int res = std::min(z->res, 1024);
                    const std::string key = "plane|sampled|" + it.pl->id +
                                            key_of({reg[0], reg[1], reg[2], reg[3], double(res)});
                    auto kept = g_grid_memo.get<PanelPlane>(key);
                    if (!kept)
                        kept = keep_plane(key, held(ex::sample_region(*it.pl->v, it.n0, it.n1, reg, res)), res, res, {}, {});
                    it.take(kept);
                    it.shown = p->zoom_wait ? "pending" : "magnified";
                    it.region = reg;
                }
                it.whole = false;
                regions.push_back(reg);
            } else {
                const auto st = ex::zoom_region(regions.back(), z->rel.at(k).value_or(ex::kZoomDefault),
                                                std::array<int64_t, 2>{it.n0, it.n1});
                it.region = st.region;
                it.cells = st.cells;
                it.take(cropped(*it.pl, *st.cells));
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
        if (q.part && !z) {                 // the same place and size in every panel; its colours are the whole slice's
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
        it.log = p->log;
        it.sym = o.diverging(p->field, p->component) && !it.log;
        if (!q.shared && !q.merged) {       // (else from all of the quantity's panels, below)
            const GridColours own = p->fixed ? p->fixed : it.cube;
            std::vector<double> room;
            std::tie(it.lo, it.hi) = own ? as_drawn(*own, it.sym)
                                         : range_of({&it}, it.log, it.sym, [&]() -> const std::vector<double>& { return it.values(room); });
        }
        it.finite = it.log ? it.of->positive : it.of->finite;
        it.key = quantity(*p, q.gradient);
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
            if (it) groups[it->key].push_back(&*it);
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
        if (it) big = std::max({big, it->n0, it->n1});
    // a small grid's tiles enlarged by a whole factor to at least 256 pixels (the gaps then stay thin on screen)
    const bool vectors = std::any_of(items.begin(), items.end(), [](const auto& it) { return it && it->vf; });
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
    for (size_t k = 0; k < items.size(); k++) {
        const int row = int(k) / q.cols, col = int(k) % q.cols;
        const int y0 = row * (TH + gap), x0 = col * (TW + gap);
        if (!items[k]) {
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
        if (q.contours && ct::why_not(it.p.field, it.p.cmap).empty())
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
        if (it.vf) {                         // (arrows on white: an edge, or two side by side read as one)
            const int e = std::max(1, TW / 512);
            for (int y = 0; y < TH; y++)
                for (int x = 0; x < TW; x++)
                    if (x < e || y < e || x >= TW - e || y >= TH - e)
                        std::fill_n(r.rgb.begin() + std::ptrdiff_t((size_t(y0 + y) * size_t(W) + size_t(x0 + x)) * 3), 3, uint8_t(150));
        }
        std::string label = panel_label(it.p, diff, q.gradient);
        std::string saved_label = label;
        if (z) {                             // the step's number (its row in the table), its magnification
            label = std::to_string(it.step + 1) + " · " + label;
            if (it.step > 0) {
                label += ex::zoom_label_tail(it.region, it.shown, true);
                saved_label += ex::zoom_label_tail(it.region, it.shown, false);
                if (q.smooth_mpc > 0 && (it.shown == "point" || it.shown == "exact")) label += " · not smoothed", saved_label += " · not smoothed";
            }
        }
        r.labels.push_back({double(x0), double(y0), qs(label), double(TW), double(TH), {}, 0, 1, false, {}});
        GridPanelInfo info{it.p.out->root, it.p.field, it.p.shows(), it.idx, it.p.out->n, it.lo, it.hi, it.log};
        info.hires = it.hires;
        info.thickness = it.hires ? 1 : it.p.thickness;
        info.n0 = it.n0, info.n1 = it.n1;
        info.step = it.step;
        info.zoom_shown = it.shown;
        if (z || q.part) info.region = it.region;
        if (it.cells) info.cells = std::array<int64_t, 4>{(*it.cells)[0], (*it.cells)[1], (*it.cells)[2], (*it.cells)[3]};
        // its voids (explore_grid.panel_overlay): over its tile, clipped to it
        std::optional<ex::Overlay> mpc_voids;
        if (it.p.voids && o.dim == 3) {
            const int axis = q.axis;
            const double pos = o.lo()[size_t(axis)] + (double(it.idx) + 0.5) * o.length()[size_t(axis)] / double(o.n);
            const double half = 0.5 * double(info.thickness) * o.length()[size_t(axis)] / double(o.n);
            const auto& e = it.ext;
            const ex::Overlay ov = ex::void_overlay(it.p.voids.get(), axis, pos, it.rest, {e[0], e[2]}, {e[1], e[3]},
                                                    double(TW), double(TH), half, it.p.voids->periodic);
            const QRectF clip(x0, y0, TW, TH);
            for (const auto& c : ov.circles) r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, 0.0, false, clip});
            for (const auto& c : ov.ellipses)
                r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, c.angle, false, clip});
            for (const auto& c : ov.dashed) r.voids.outlines.push_back({x0 + c.x, y0 + c.y, c.rx, c.ry, 0.0, true, clip});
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
            const std::string fam = o.gradient_family(it.p.field, q.gradient);
            const std::string flabel = o.field_label(it.p.field, fam), ctext = ex::component_suffix(it.p.shows());
            const std::string tw = when(o);
            sp.title = flabel + ctext + "\n" + who(o) + (tw.empty() ? "" : " · " + tw) +
                       (diff.by_prefix ? " · " + o.type_label() : "");
            sp.label = saved_label;
            sp.quantity = it.key;
            sp.bar_label = ex::colourbar_label(flabel, it.p.field, it.p.shows(), it.log);
            const std::string unit = ex::field_unit(it.p.field);
            const bool comp = !(it.p.component == "value" || it.p.component.empty());
            sp.bar_label_merged = std::string(it.log ? ex::kLog10 : "") + flabel +
                                  (comp ? "\n" + (it.vf ? "in-plane" : ex::component_text(it.p.component)) : "") + (unit.empty() ? "" : " [" + unit + "]");
            sp.hubble = o.hubble();
            sp.x0 = x0, sp.y0 = y0;
            if (!it.p.evaluated || it.step <= 0) sp.of_n = it.plane_n, sp.of_ext = it.plane_ext;
            sp.index = it.idx, sp.hires = it.hires;
            sp.voids = std::move(mpc_voids);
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
        if (!q.merged && !z) {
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
    // one quantity, one range: its colour bar under the picture, as the single map has
    std::set<std::pair<double, double>> ranges;
    for (const auto& it : items)
        if (it) ranges.emplace(it->lo, it->hi);
    if (diff.quantities.size() == 1 && ranges.size() == 1) {
        for (const auto& it : items)
            if (it) {
                const ex::OutputSet& o = *it->p.out;
                r.bar = true;
                r.bar_cmap = it->p.cmap;
                r.bar_lo = it->lo, r.bar_hi = it->hi;
                r.bar_log = it->log;
                r.bar_label = ex::colourbar_label(o.field_label(it->p.field, o.gradient_family(it->p.field, q.gradient)),
                                                  it->p.field, it->p.shows(), it->log);
                r.bar_nodata = nodata;
                break;
            }
    } else {                                 // else a small one in each panel
        size_t k = 0;
        for (const auto& it : items) {
            if (!it) continue;
            PanelLabel& l = r.labels[k++];
            l.cmap = it->p.cmap, l.lo = it->lo, l.hi = it->hi, l.log = it->log;
            l.unit = qs(ex::is_class_part(it->p.component) ? std::string() : ex::field_unit(it->p.field));
        }
    }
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
        if (!items[k]) continue;
        const Item& it = *items[k];
        GridSavePanel& sp = *r.save[k];
        sp.contours_begin = sp.contours_end = r.contours.size();
        if (it.lines_key.empty()) continue;
        auto& ln = lines[k];
        if (!ln) ln = g_grid_memo.get<PanelLines>(it.lines_key);      // (another panel's, traced just now)
        if (!ln) {
            const double t0 = ms();
            ct::TraceOptions t;
            t.target = T;
            const bool part = it.of != it.pl;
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
            made->m = ct::map_lines(*it.of->v, it.of->n0, it.of->n1, it.p.field, it.lo, it.hi, it.log, it.p.cmap, false,
                                    q.detail, t);
            if (newer && newer->load()) {
                r.lines_pending = true;
                return r;                    // (left: another picture is asked for)
            }
            size_t bytes = 0;
            if (made->m) {
                const double s0 = TW / (part ? w[1] - w[0] : double(it.n0)), s1 = TH / (part ? w[3] - w[2] : double(it.n1));
                made->tile = ct::image_lines(*made->m, s0, s1);
                const double left = part ? w[0] * s0 : 0, top = part ? (double(it.of->n1) - w[3]) * s1 : 0;
                for (auto& lv : made->tile) {
                    if (!part) break;
                    for (auto& l : lv)
                        for (auto& p : l.pts) p[0] -= left, p[1] -= top;
                    lv = cut_to(lv, TW, TH);
                }
                for (const auto& l : made->m->labels) {
                    const double x = (l.i + 0.5) * s0 - left, y = (double(it.of->n1) - l.j - 0.5) * s1 - top;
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
            for (const auto& l : ln->tile[lv]) {
                if (l.pts.empty()) continue;
                L.path.moveTo(sp.x0 + l.pts[0][0], sp.y0 + l.pts[0][1]);
                for (size_t i = 1; i < l.pts.size(); i++) L.path.lineTo(sp.x0 + l.pts[i][0], sp.y0 + l.pts[i][1]);
                if (l.closed) L.path.closeSubpath();
            }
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
        sp.strokes_key = "strokes|" + it.lines_key + (it.vf ? "white" : it.p.cmap) + "|" + key_of({double(sp.x0), double(sp.y0)});
    }
    t_strokes = ms();
    r.stroked = prepare_canvas(r);
    t_strokes = ms() - t_strokes;
    if (times)
        std::fprintf(stderr, "figure grid: planes %.0f ms, ranges %.0f ms, lines %.0f ms (%d panels), drawn %.0f ms (%d), all "
                     "%.0f ms\n", t_planes, t_range, t_lines, r.traced, t_strokes, r.stroked, ms());
    return r;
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

json::array GridPanel::rows() const {
    json::array out;
    for (const auto& [i, r] : nested_ ? parked_ : rows_now())
        out.push_back(json::object{{"row", i}, {"root", r[0]}, {"field", r[1]}, {"component", r[2]}});
    return out;
}

void GridPanel::restore_rows(const json::array& d) {
    auto& to = nested_ == old_nested_ ? kept_ : parked_;
    for (const auto& v : d) {
        if (!v.is_object()) continue;
        const json::object& o = v.as_object();
        const json::value *i = o.if_contains("row"), *r = o.if_contains("root"), *f = o.if_contains("field"), *c = o.if_contains("component");
        if (i && i->is_int64() && r && r->is_string() && f && f->is_string() && c && c->is_string())
            to[int(i->as_int64())] = {std::string(r->as_string()), std::string(f->as_string()), std::string(c->as_string())};
    }
    sync_rows();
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
                text = (o->redshift ? fmt("z = %.2f ", *o->redshift) : std::string()) +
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
void GridPanel::follow(std::shared_ptr<const ex::OutputSet> old_out, const std::string& old_field,
                       const std::string& old_component) {
    const GridContext c = context_();
    if (!shown_ || !old_out || !c.current) return;
    outputs_ = c.outputs;
    if (nested_) map_was_ = {c.current->root, c.field, c.component};
    const bool hold = hold_;
    hold_ = true;
    const Shown old{old_field, old_component}, now{c.field, c.component};
    const bool to_output = old_out->root != c.current->root && follow_output(*old_out, c.current, old, now);
    const bool to_field = old != now && follow_field(old, now);
    if (!to_output && !to_field) {               // (no panel showed it)
        set_row(0, c.current, c.field, c.component);
        for (const char kind : {'s', 'z', 't', 'f'}) led_[kind] = {0};
    }
    hold_ = hold;
    update_merge();
    show(true);
}

// of the rows that show what the map showed, those that went along with its last change of this kind, if any
void GridPanel::lead(char kind, std::set<int>& rows) {
    std::set<int>& led = led_[kind];
    std::set<int> on;
    std::set_intersection(rows.begin(), rows.end(), led.begin(), led.end(), std::inserter(on, on.end()));
    if (!on.empty()) rows = on;
    led = rows;
}

bool GridPanel::follow_field(const Shown& old, const Shown& now) {
    std::set<int> rows;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i); p && Shown{p->field, p->shows()} == old) rows.insert(i);
    lead('f', rows);
    for (int i : rows) {
        const auto p = row(i);
        const auto names = p->out->field_names();
        if (std::find(names.begin(), names.end(), now[0]) != names.end()) set_row(i, p->out, now[0], now[1]);
    }
    return !rows.empty();
}

// Another simulation: its panels each at their own redshift there (the nearest it has); another redshift, or else type:
// the panels of the old one. What the map did not change stays the panel's own; one without such an output stays as it is
bool GridPanel::follow_output(const ex::OutputSet& old, std::shared_ptr<const ex::OutputSet> now, const Shown& old_field,
                              const Shown& now_field) {
    const auto type = [](const ex::OutputSet& o) { return std::pair(o.prefix, o.estimator_label()); };
    const char kind = group_of(old) != group_of(*now) ? 's' : snap_key(old) != snap_key(*now) ? 'z' : 't';
    std::set<int> rows;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i); p && group_of(*p->out) == group_of(old) &&
                                   (kind == 's' || (kind == 'z' ? snap_key(*p->out) == snap_key(old) : type(*p->out) == type(old))))
            rows.insert(i);
    lead(kind, rows);
    for (int i : rows) {
        const auto p = row(i);
        const ex::OutputSet& o = *p->out;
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
        const Shown shown{p->field, p->shows()};
        const auto names = to->field_names();
        const auto has = [&names](const std::string& f) { return std::find(names.begin(), names.end(), f) != names.end(); };
        if (has(p->field)) set_row(i, to, p->field, p->shows());
        else if (shown == old_field && has(now_field[0])) set_row(i, to, now_field[0], now_field[1]);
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
    q.cube_range = c.cube_range, q.cube_slow = c.cube_slow;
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
        state_->setText(QString::fromUtf8(why));
        if (nested_) gz_note_ = why, gz_say();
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

std::optional<GridPanelInfo> GridPanel::range_of(const std::string& field, const std::string& component) const {
    if (last_)
        for (const auto& p : last_->panels)
            if (p && p->field == field && p->component == component) return p;
    return std::nullopt;
}

void GridPanel::leave() {
    shown_ = false;
    if (nested_) swap(false);                    // (its panels wait for the next look)
    gz_say();
    left_ = serial_++;                           // a picture in flight is not shown
    last_.reset();
    if (on_leave) on_leave();
}

void GridPanel::submit(GridRequest q) {
    q.serial = ++serial_;
    q.geom = context_().geom;
    submitted_ = q.serial;
    {
        std::lock_guard<std::mutex> l(m_);
        pending_ = std::move(q);
        newer_ = true;
    }
    busy_ = true;
    cv_.notify_all();
}

void GridPanel::loop() {
    for (;;) {
        GridRequest q;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || pending_; });
            if (stop_) return;
            q = std::move(*pending_);
            pending_.reset();
            newer_ = false;
        }
        auto r = std::make_shared<GridResult>();
        try {
            // (without its lines while they are made; a nested zoom's squares are dragged on the whole picture)
            std::function<void(const GridResult&)> first;
            if (!q.zoom && !std::getenv("LAMINA_NO_QUICK_LINES"))
                first = [this](const GridResult& f) { show_picture(std::make_shared<GridResult>(f)); };
            if (q.cube_slow && q.cube_slow(q)) {       // (in the shown values' colours first)
                GridRequest now = q;
                now.cube_range = {}, now.contours = false;
                auto f = std::make_shared<GridResult>(make_grid(now));
                f->lines_pending = true;
                show_picture(f);
                if (newer_) continue;
            }
            *r = make_grid(q, first, &newer_);
        } catch (const std::exception& e) {
            r->req = q;
            r->error = e.what();
        }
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
                busy_ = more || r->req.serial < submitted_;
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
            state_->setText(qs(fmt("%d panel%s", n, n == 1 ? "" : "s") +
                               (r->req.position_text.empty() ? "" : " at " + r->req.position_text) + hi_text));
            if (on_result) on_result(r);
        },
        Qt::QueuedConnection);
}

std::string GridPanel::readout(int x, int y) const {
    if (!last_ || x < 0 || y < 0 || last_->tile <= 0) return "";
    const GridResult& r = *last_;
    const int col = x / (r.tile + r.gap), row = y / (r.tile_h + r.gap), px = x % (r.tile + r.gap), py = y % (r.tile_h + r.gap);
    const size_t k = size_t(row * r.req.cols + col);
    if (col >= r.req.cols || px >= r.tile || py >= r.tile_h || k >= r.save.size() || !r.save[k]) return "";
    const GridSavePanel& p = *r.save[k];
    const std::array<int64_t, 2> n{p.n0, p.n1}, at{int64_t(px) * p.n0 / r.tile, p.n1 - 1 - int64_t(py) * p.n1 / r.tile_h};
    const double v = (*p.plane)[size_t(at[0] * p.n1 + at[1])];
    std::array<double, 2> place{};
    std::array<int64_t, 3> cell{0, 0, 0};
    if (p.dim == 3) cell[size_t(r.req.axis)] = p.index;
    std::array<int64_t, 2> own{0, 0};
    for (size_t j = 0; j < 2; j++) {             // the centre of the plane's own cell there
        const double lo = p.of_ext[2 * j], len = p.of_ext[2 * j + 1] - lo;
        place[j] = p.ext[2 * j] + (double(at[j]) + 0.5) / double(n[j]) * (p.ext[2 * j + 1] - p.ext[2 * j]);
        if (!p.of_n[j]) continue;
        own[j] = std::clamp<int64_t>(int64_t(std::floor((place[j] - lo) / len * double(p.of_n[j]))), 0, p.of_n[j] - 1);
        place[j] = lo + (double(own[j]) + 0.5) * len / double(p.of_n[j]);
        cell[size_t(p.names[j][0] - 'x')] = own[j];
    }
    std::string where;
    if (p.of_n[0] && p.hires) where = fmt("stack cell (%lld, %lld)", (long long)own[0], (long long)own[1]);
    else if (p.of_n[0]) where = fmt("cell (%lld, %lld", (long long)cell[0], (long long)cell[1]) + (p.dim == 3 ? ", " + std::to_string(cell[2]) + ")" : ")");
    return readout_text(p.names[0][0], place[0], p.names[1][0], place[1], p.box, where,
                        value_text(v, r.panels[k]->component, p.dim, p.log));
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
            if (p->region) o["region"] = json::array{(*p->region)[0], (*p->region)[1], (*p->region)[2], (*p->region)[3]};
            if (p->cells) o["cells"] = json::array{(*p->cells)[0], (*p->cells)[1], (*p->cells)[2], (*p->cells)[3]};
            panels.push_back(o);
        }
        d["panels"] = panels;
        d["traced"] = r.traced;
        d["size"] = json::array{r.w, r.h, r.tile, r.gap};
        d["tile_h"] = r.tile_h;
        json::array labels;
        json::array bars;                         // each panel's own colour bar (null: none)
        for (const auto& l : r.labels) {
            labels.push_back(json::value(ss(l.text)));
            bars.push_back(l.cmap.empty() ? json::value(nullptr) : json::value(json::array{l.lo, l.hi, l.log, json::value(ss(l.unit))}));
        }
        d["labels"] = labels;
        d["bars"] = bars;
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
