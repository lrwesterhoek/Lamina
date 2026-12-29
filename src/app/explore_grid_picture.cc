#include "explore_grid_picture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>

#include <QColor>
#include <QElapsedTimer>
#include <QImage>
#include <QPainterPath>
#include <QPoint>
#include <QRect>
#include <QRectF>
#include <QRgb>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/vector_field.h"
#include "../analysis/explore/work_turns.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_grid_finder.h"
#include "text.h"
#include "vector_arrows.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;

namespace {

// ---- what differs between the panels, and a panel's label that says it
struct Diff {
    std::set<std::string> outs, sims, quantities;
    bool by_prefix = false;
};

std::string quantity(const GridPanelSpec& p, const std::string& gradient) {
    return p.out->field_key(p.field) + "|" + p.shows() + "|" + p.out->gradient_family(p.field, gradient);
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

// the arrows of a figure's panel along its longer side: fewer in its smaller tiles
int arrows_a_side(int rows, int cols) {
    const int n = std::max(rows, cols);
    return n <= 1 ? ex::kVectorsPerSide : n == 2 ? 40 : 28;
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

// a range as ex::colorize draws it: about 0 for a diverging field
static std::pair<double, double> as_drawn(std::pair<double, double> r, bool symmetric) {
    if (symmetric) {
        const double m = std::max(std::fabs(r.first), std::fabs(r.second));
        r = m > 0 ? std::pair<double, double>{-m, m} : std::pair<double, double>{-1.0, 1.0};
    }
    if (!(r.second > r.first)) r.second = r.first + 1.0;
    return r;
}

// a panel of a picture being made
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

// the colour range of some panels' values ('values': gathered only when it is not known yet)
std::pair<double, double> range_of(const std::vector<Item*>& its, bool log, bool sym, const auto& values) {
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
}

// A picture of a figure grid being made: its functions in the order in which draw_grid calls them
struct GridPicture {
    const GridRequest& q;
    const std::vector<FoundPanel>& found;
    const std::atomic<bool>* newer;
    const std::optional<GridZoom>& z = q.zoom;
    GridResult r = {};
    std::vector<std::optional<Item>> items = {};      // in reading order
    std::vector<ex::Square> regions = {};             // (nested zoom) each step's region, in fractions of its box
    Diff diff = {};
    int T = 0, TW = 0, TH = 0, gap = 0, W = 0;        // a tile (its longer side, wide, high), what is between two, the picture's width
    int64_t nodata = 0;
    std::vector<PanelLabel> still = {};               // the panels there is nothing of yet
    std::vector<std::shared_ptr<const PanelLines>> lines = {};
    double t_lines = 0;                               // (ms)

    void place_panels();
    Item placed(size_t k);
    void square_of_step(Item& it, size_t k);
    void about_place(Item& it, const PanelPlane* level) const;
    void part_of_slice(Item& it) const;
    void share_ranges();
    void lay_tiles();
    void draw_panel(size_t k);
    std::shared_ptr<const PanelTile> coloured(Item& it) const;
    std::optional<ex::Overlay> panel_voids(const Item& it, GridPanelInfo& info, int x0, int y0);
    GridSavePanel saved(const Item& it, const std::string& label, int x0, int y0) const;
    void zoom_links();
    void save_title();
    void arrows();
    void colour_bar();
    bool find_lines();
    bool contour_lines();
    void level_line(const Item& it, GridSavePanel& sp, GridPanelInfo& info);
    std::shared_ptr<const PanelLines> trace(const Item& it);
    void own_lines(const Item& it, const PanelLines& ln, GridSavePanel& sp);
};

void GridPicture::place_panels() {
    const bool evaluate = z && z->kind != "view";
    for (size_t k = 0; k < q.panels.size(); k++) {
        if (q.panels[k]) {
            items.push_back(placed(k));
            continue;
        }
        if (z)                              // an empty step: the square it would show, for the steps after it
            regions.push_back(k == 0     ? ex::kZoomFull
                              : evaluate ? z->regions.at(k)
                                         : ex::zoom_region(regions.back(), z->rel.at(k).value_or(ex::kZoomDefault)).region);
        items.emplace_back();
    }
    if (z) {                                // the steps into their cells: everything after works in reading order
        std::vector<std::optional<Item>> in_order(items.size());
        for (size_t k = 0; k < items.size(); k++) in_order[size_t(z->order.at(k))] = std::move(items[k]);
        items = std::move(in_order);
    }
}

// the panel k with its plane: what was found of it, or the part of that which it shows
Item GridPicture::placed(size_t k) {
    const auto& p = q.panels[k];
    Item it;
    it.p = *p;
    const ex::OutputSet& o = *p->out;
    const FoundPanel& f = found.at(k);
    it.idx = panel_index(q, *p);
    it.about = has_place(q, *p);
    it.rest = rest_of(o.dim == 2 ? 2 : q.axis, o.dim);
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
    if (!f.pl) return it;                   // (nothing of it yet)
    it.take(f.pl);
    it.plane_n = {it.n0, it.n1}, it.plane_ext = it.ext;
    it.take_vectors(it.pl);
    if (z) square_of_step(it, k);
    it.of = it.pl;
    if (it.about) about_place(it, f.level.get());
    else if (q.part && !z) part_of_slice(it);
    if (!it.lined) it.lined = it.of;
    if (!q.shared && !q.merged) {           // (else from all of the quantity's panels: share_ranges)
        const GridColours own = p->fixed ? p->fixed : it.cube;
        std::vector<double> room;
        std::tie(it.lo, it.hi) = own ? as_drawn(*own, it.sym)
                                     : range_of({&it}, it.log, it.sym, [&]() -> const std::vector<double>& { return it.values(room); });
    }
    it.finite = it.log ? it.of->positive : it.of->finite;
    if (it.stand_in != "coarse") it.side = std::max(it.n0, it.n1);
    return it;
}

// a nested zoom: the square of the step before, in whole cells of this plane
void GridPicture::square_of_step(Item& it, size_t k) {
    const auto& p = q.panels[k];
    const ex::OutputSet& o = *p->out;
    const bool coarse = it.stand_in == "coarse", evaluate = z->kind != "view";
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
    } else if (evaluate) {                  // the square as dragged: evaluated, or sampled until it is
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
    if (!p->evaluated || k == 0) {          // the square's own extent (its axes in a saved figure, its voids)
        const auto e = it.ext;
        const double w0 = e[1] - e[0], w1 = e[3] - e[2];
        const auto& u = regions.back();
        it.ext = {e[0] + u[0] * w0, e[0] + u[1] * w0, e[2] + u[2] * w1, e[2] + u[3] * w1};
    }
}

// a square about its own place, in whole cells ('level': the plane that its line of another field is of)
void GridPicture::about_place(Item& it, const PanelPlane* level) const {
    const auto& p = it.p;
    const std::shared_ptr<const PanelPlane> all = it.pl;
    const std::array<double, 2> n{double(all->n0), double(all->n1)};
    CellsAbout c;
    c.wraps = p.out->wraps();
    for (size_t j = 0; j < 2; j++) {
        const double lo = it.ext[2 * j], cell = (it.ext[2 * j + 1] - lo) / n[j], side = 2 * p.place->half / cell;
        const size_t a = size_t(it.rest[j]);
        c.count[j] = std::max<int64_t>(1, std::llround(side));
        c.step[j] = side / double(c.count[j]);
        c.start[j] = (p.place->centre[a] - p.place->half - lo) / cell;
        if (std::fabs(c.step[j] - 1) < 1e-6) c.step[j] = 1, c.start[j] = std::round(c.start[j]);
        c.frame[j] = p.vectors ? p.place->frame[a] : 0.0;
        it.origin[j] = lo + c.start[j] * cell + p.place->half;
    }
    const auto at = [](double x) { return int64_t(std::floor(x + 1e-9)); };
    it.cells = ex::Cells{at(c.start[0]), at(c.start[0] + double(c.count[0]) * c.step[0]), at(c.start[1]),
                         at(c.start[1] + double(c.count[1]) * c.step[1])};
    it.take(plane_about(*all, c));
    if (p.vectors) it.of = it.pl;           // (seen from its own frame: its colours are its own)
    it.take_vectors(it.pl);
    it.ext = {-p.place->half, p.place->half, -p.place->half, p.place->half};
    it.whole = false;
    it.window = {1, 1 + double(it.n0), 1, 1 + double(it.n1)};
    for (size_t j = 0; j < 2; j++) c.start[j] -= c.step[j], c.count[j] += 2;
    it.lined = plane_about(*all, c);
    if (level && p.level && level->n0 == all->n0 && level->n1 == all->n1) it.level = plane_about(*level, c);
}

// the same place and size in every panel; its colours are the whole slice's
void GridPicture::part_of_slice(Item& it) const {
    const std::array<double, 4> box_ext = plane_box(*it.p.out, q.axis);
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

// panels of one quantity share one range, made from all their values pooled and clipped once; in
// whole-cube colours the one that holds each panel's
void GridPicture::share_ranges() {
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

// the tiles: every panel coloured, resampled to one tile size (nearest), thin gaps unless merged (a nested
// zoom's: room for its lines)
void GridPicture::lay_tiles() {
    int64_t big = 0;
    for (const auto& it : items)
        if (it) big = std::max(big, it->side);
    // a small grid's tiles enlarged by a whole factor to at least 256 pixels (the gaps then stay thin on screen)
    const bool vectors = std::any_of(items.begin(), items.end(), [](const auto& it) { return it && (it->vf || it->about); });
    const int64_t least = q.enlarge ? 256 : vectors ? kFullVectorTile : 0, up = big > 0 && big < least ? (least - 1 + big) / big : 1;
    T = int(std::min<int64_t>(big * up, q.max_tile));
    // (a part of the slice in its own shape, its longer side a whole slice's)
    const double d0 = q.part && !z ? (*q.part)[1] - (*q.part)[0] : 1.0, d1 = q.part && !z ? (*q.part)[3] - (*q.part)[2] : 1.0;
    TW = d0 >= d1 ? T : std::max(1, int(std::lround(T * d0 / d1)));
    TH = d1 >= d0 ? T : std::max(1, int(std::lround(T * d1 / d0)));
    gap = ex::grid_gap(z.has_value(), q.merged, T);
    W = q.cols * TW + gap * (q.cols - 1);
    const int H = q.rows * TH + gap * (q.rows - 1);
    r.rgb.resize(size_t(W) * size_t(H) * 3);
    for (size_t i = 0; i < r.rgb.size(); i++) r.rgb[i] = q.ground[i % 3];
    r.w = W, r.h = H, r.tile = TW, r.tile_h = TH, r.gap = gap;
    std::vector<std::optional<GridPanelSpec>> specs;
    for (const auto& it : items) specs.push_back(it ? std::optional<GridPanelSpec>(it->p) : std::nullopt);
    diff = differences(specs, q.gradient);
}

// the tile of the panel k: its colours, its label, its voids, what is told and saved of it
void GridPicture::draw_panel(size_t k) {
    const int row = int(k) / q.cols, col = int(k) % q.cols;
    const int y0 = row * (TH + gap), x0 = col * (TW + gap);
    if (items[k] && !items[k]->pl) {
        still.push_back({double(x0), double(y0), qs(panel_label(items[k]->p, diff, q.gradient) + " · reading…"), double(TW), double(TH), {}, 0, 1, false, {}});
        r.shown++;
    }
    if (!items[k] || !items[k]->pl) {
        const auto shade = [white = q.ground[0] == 255](uint8_t c) { return uint8_t(white ? 238 : c + 17); };      // (just off the ground)
        for (int y = 0; y < TH; y++)
            for (int x = 0; x < TW; x++)
                for (int c = 0; c < 3; c++) r.rgb[(size_t(y0 + y) * size_t(W) + size_t(x0 + x)) * 3 + size_t(c)] = shade(q.ground[size_t(c)]);
        r.panels.emplace_back();
        r.save.emplace_back();
        return;
    }
    Item& it = *items[k];
    const auto c = coloured(it);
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
    auto mpc_voids = panel_voids(it, info, x0, y0);
    r.panels.push_back(info);
    r.shown++;
    r.save.push_back(saved(it, saved_label, x0, y0));
    r.save.back()->voids = std::move(mpc_voids);
}

// a panel's tile in its colours (null: its vectors are drawn over white); and the key of its contour lines
std::shared_ptr<const PanelTile> GridPicture::coloured(Item& it) const {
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
    return c;
}

// its voids over its tile, clipped to it; given in Mpc for a saved picture
std::optional<ex::Overlay> GridPicture::panel_voids(const Item& it, GridPanelInfo& info, int x0, int y0) {
    if (!it.p.voids || it.p.out->dim != 3 || it.stand_in == "before") return std::nullopt;
    const int axis = q.axis;
    const ex::OutputSet& o = *it.p.out;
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
    return ex::void_overlay(it.p.voids.get(), axis, pos, it.rest, {e[0], e[2]}, {e[1], e[3]}, e[1] - e[0], e[3] - e[2], half,
                            it.p.voids->periodic);
}

// what a saved picture draws of a panel
GridSavePanel GridPicture::saved(const Item& it, const std::string& label, int x0, int y0) const {
    const ex::OutputSet& o = *it.p.out;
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
    if (it.about) {                                                   // (axes from the place)
        sp.corner = {0, 0}, sp.origin = it.origin;
        for (std::string& a : sp.names) a += " − " + a + "ᵥ";
    }
    const std::string fam = o.gradient_family(it.p.field, q.gradient);
    const std::string flabel = o.field_label(it.p.field, fam), ctext = ex::component_suffix(it.p.shows());
    sp.title = flabel + ctext + "\n" + run_label(o) + (diff.by_prefix ? " · " + o.type_label() : "");
    sp.label = label;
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
    sp.void_line = it.p.void_line, sp.void_dark = it.vf && it.p.void_line > 1;
    sp.step = it.step;
    sp.zoom_shown = it.shown;
    sp.region = it.region;
    return sp;
}

// the squares of a nested zoom and the lines to the panels that show them
void GridPicture::zoom_links() {
    std::vector<std::optional<ex::Square>> regs(items.size());
    for (size_t k = 0; k < items.size(); k++)
        if (items[k]) regs[k] = items[k]->region;
    r.links = ex::grid_zoom_links(z->order, q.cols, T, gap, regs);
    r.pairs = ex::zoom_pairs(z->order, q.cols, regs);
}

// the saved figure's title: merged or a nested zoom, what every panel shares and the
// slice; else the slice alone ('' for 2D panels)
void GridPicture::save_title() {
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
void GridPicture::arrows() {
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
}

// one quantity, one range: its colour bar under the picture, as the single map has; or the key some panels share
void GridPicture::colour_bar() {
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
}

// each panel's contour lines on its final range, where they are kept; false: some are to be made
bool GridPicture::find_lines() {
    lines.resize(items.size());
    bool all_known = true;
    for (size_t k = 0; k < items.size(); k++)
        if (items[k] && !items[k]->lines_key.empty()) {
            lines[k] = g_grid_memo.get<PanelLines>(items[k]->lines_key);
            all_known = all_known && lines[k];
        }
    return all_known;
}

// ... all of them, scaled to its tile; false: left, as another picture is asked for
bool GridPicture::contour_lines() {
    for (size_t k = 0; k < items.size(); k++) {
        if (!items[k] || !items[k]->pl) continue;
        const Item& it = *items[k];
        GridSavePanel& sp = *r.save[k];
        sp.contours_begin = sp.contours_end = r.contours.size();
        if (it.level) level_line(it, sp, *r.panels[k]);
        if (it.lines_key.empty()) continue;
        auto& ln = lines[k];
        if (!ln) ln = g_grid_memo.get<PanelLines>(it.lines_key);      // (another panel's, traced just now)
        if (!ln) ln = trace(it);
        if (!ln) return false;
        if (ln->m) own_lines(it, *ln, sp);
    }
    return true;
}

// a panel's line of another field
void GridPicture::level_line(const Item& it, GridSavePanel& sp, GridPanelInfo& info) {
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
    info.level_lines = int(made->tile.size());
    r.contours.push_back(std::move(L));
    sp.levels.push_back(NAN);
    sp.contours_end = r.contours.size();
    sp.strokes_key = "strokes|" + key + key_of({at.width_pt, at.colour[0], at.colour[1], at.colour[2], double(sp.x0), double(sp.y0)});
}

// a panel's contour lines found, and kept (null: left)
std::shared_ptr<const PanelLines> GridPicture::trace(const Item& it) {
    QElapsedTimer clk;
    clk.start();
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
    if (newer && newer->load()) return nullptr;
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
    t_lines += double(clk.nsecsElapsed()) / 1e6;
    return g_grid_memo.put<PanelLines>(it.lines_key, made, bytes);
}

void GridPicture::own_lines(const Item& it, const PanelLines& ln, GridSavePanel& sp) {
    const ct::MapLines& m = *ln.m;
    auto colours = ct::colours(m.levels, it.lo, it.hi, it.p.cmap);
    if (it.vf) std::fill(colours.begin(), colours.end(), kLinesOnWhite);
    for (size_t lv = 0; lv < ln.tile.size(); lv++) {
        const auto& cc = colours[lv];
        ContourLayer L;
        L.colour = QColor::fromRgbF(float(cc[0]), float(cc[1]), float(cc[2]));
        L.width_pt = m.styles[lv].width;
        L.dashed = m.styles[lv].dashed;
        for (const auto& l : ln.tile[lv]) add_line(L.path, l, sp.x0, sp.y0);
        r.contours.push_back(std::move(L));
        sp.levels.push_back(m.levels[lv]);
    }
    for (const auto& l : ln.labels) {
        const size_t lv = size_t(l.level);
        const auto& cc = colours[lv];
        sp.labels.push_back({sp.x0 + l.x, sp.y0 + l.y, l.angle, l.text,
                             QColor::fromRgbF(float(cc[0]), float(cc[1]), float(cc[2])), m.levels[lv]});
    }
    sp.contours_end = r.contours.size();
    sp.strokes_key = (sp.strokes_key.empty() ? "strokes|" : sp.strokes_key) + it.lines_key + (it.vf ? "white" : it.p.cmap) + "|" + key_of({double(sp.x0), double(sp.y0)});
}

}  // namespace

std::vector<double> GridSavePanel::values() const { return plane ? turned(*plane, n0, n1, false) : std::vector<double>{}; }

GridResult draw_grid(const GridRequest& q, const std::vector<FoundPanel>& found,
                     const std::function<void(const GridResult&)>& before_lines, const std::atomic<bool>* newer) {
    static const bool times = Env::flag("LAMINA_STEP_TIMES");
    QElapsedTimer clk;
    clk.start();
    const auto ms = [&] { return double(clk.nsecsElapsed()) / 1e6; };
    GridPicture g{q, found, newer};
    GridResult& r = g.r;
    r.req = q;
    g.place_panels();
    const double t_planes = ms();
    if (q.shared || q.merged) g.share_ranges();
    const double t_range = ms() - t_planes;
    g.lay_tiles();
    for (size_t k = 0; k < g.items.size(); k++) g.draw_panel(k);
    if (q.zoom) g.zoom_links();
    g.save_title();
    g.arrows();
    g.colour_bar();
    if (!g.find_lines() && before_lines) {      // (shown without them meanwhile)
        r.lines_pending = true;
        prepare_canvas(r);
        before_lines(r);
        r.lines_pending = false;
    }
    if (!g.contour_lines()) {
        r.lines_pending = true;
        return std::move(r);
    }
    double t_strokes = ms();
    r.stroked = prepare_canvas(r);
    t_strokes = ms() - t_strokes;
    if (times)
        std::fprintf(stderr, "figure grid: panels %.0f ms, ranges %.0f ms, lines %.0f ms (%d panels), drawn %.0f ms (%d), all "
                     "%.0f ms\n", t_planes, t_range, g.t_lines, r.traced, t_strokes, r.stroked, ms());
    return std::move(r);
}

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

}  // namespace lamina::app
