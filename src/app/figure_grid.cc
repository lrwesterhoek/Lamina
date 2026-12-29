#include "figure_grid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <QBrush>
#include <QColor>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QString>

#include "../analysis/explore/explore_view.h"
#include "../analysis/base/json_get.h"
#include "explore_save.h"
#include "figure_overlays.h"
#include "figure_page.h"
#include "figure_panel.h"
#include "figure_strokes.h"
#include "figure_text.h"
#include "overlay_style.h"
#include "text.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;
namespace json = boost::json;

namespace {

// GridSpec.get_grid_positions: the cells' edges in figure fractions (y upward); ratios empty = equal
struct Cells {
    std::vector<double> bottom, top, left, right;
};

Cells grid_cells(int rows, int cols, double left, double right, double bottom, double top, double wspace,
                 double hspace, std::vector<double> wr = {}, std::vector<double> hr = {}) {
    if (wr.empty()) wr.assign(size_t(cols), 1.0);
    if (hr.empty()) hr.assign(size_t(rows), 1.0);
    Cells c;
    const double cell_h = (top - bottom) / (rows + hspace * (rows - 1)), sep_h = hspace * cell_h;
    double sum = 0;
    for (double r : hr) sum += r;
    double acc = 0;
    for (int i = 0; i < rows; i++) {
        if (i > 0) acc += sep_h;
        c.top.push_back(top - acc);
        acc += hr[size_t(i)] * cell_h * rows / sum;
        c.bottom.push_back(top - acc);
    }
    const double cell_w = (right - left) / (cols + wspace * (cols - 1)), sep_w = wspace * cell_w;
    sum = 0;
    for (double r : wr) sum += r;
    acc = 0;
    for (int i = 0; i < cols; i++) {
        if (i > 0) acc += sep_w;
        c.left.push_back(left + acc);
        acc += wr[size_t(i)] * cell_w * cols / sum;
        c.right.push_back(left + acc);
    }
    return c;
}

// The figure grid: the panels with their own axes and colour bars laid out by tight_layout, or tiled
// (merged axes, a nested zoom's panels with their squares and lines, a borderless figure) with the colour bars in one
// column at the right
class GridFigure : public FigurePage {
public:
    GridFigure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt)
        : FigurePage(folder, b, opts, fmt) {
        const json::array* ps = arr(b, "panels");
        if (!ps || ps->empty()) throw std::runtime_error("the figure grid has no panels");
        rows_ = int(num(b, "rows", 1));
        cols_ = int(num(b, "cols", 1));
        if (rows_ < 1 || cols_ < 1 || size_t(rows_ * cols_) < ps->size()) throw std::runtime_error("the grid's shape");
        merged_ = flag(b, "merged", false);
        const json::value* zv = b.if_contains("zoom");
        zoom_ = zv && !zv->is_null() && !merged_;
        bars_on_ = flag(o_, "colorbar", true) && !bare_;
        tile_ = merged_ || bare_ || zoom_;
        std::vector<const json::object*> live;
        for (const auto& pv : *ps)
            if (pv.is_object()) live.push_back(&pv.as_object());
        if (live.empty()) throw std::runtime_error("the figure grid has no panels");
        if (unit_ == "mpc_h")
            for (const auto* p : live)
                if (!truthy(p->if_contains("hubble"))) {
                    unit_ = "mpc";
                    note_ = "h not known for a panel: axes in Mpc";
                    break;
                }
        if (merged_) {                         // (merged panels have one box; in its own cells or h a panel's ticks would be another's)
            auto scale = [&](const json::object& p) { return unit_map(box_of(p), unit_, hubble_of(p, unit_)).first.k0; };
            for (const auto* p : live)
                if (std::abs(scale(*p) / scale(*live[0]) - 1.0) > 1e-5) {
                    note_ = std::string(unit_ == "cells" ? "panels of different grids" : "panels of different h") + " with merged axes: axes in Mpc";
                    unit_ = "mpc";
                    break;
                }
        }
        int k = 0;
        for (const auto& pv : *ps) {
            Panel P;
            P.r = k / cols_;
            P.c = k % cols_;
            k++;
            if (pv.is_object()) {
                P.p = &pv.as_object();
                auto [um, _n] = unit_map(box_of(*P.p), unit_, hubble_of(*P.p, unit_));
                P.um = um;
                const auto e = nums(P.p->at("ext"));
                if (e.size() < 4) throw std::runtime_error("a panel without an extent");
                P.e = um.ext({e[0], e[1], e[2], e[3]});
                P.lo = num(*P.p, "lo");
                P.hi = num(*P.p, "hi");
                if (!(P.hi > P.lo)) P.hi = P.lo + 1.0;
            }
            panels_.push_back(P);
        }
        while (int(panels_.size()) < rows_ * cols_) {       // (missing slots: empty)
            Panel P;
            P.r = int(panels_.size()) / cols_;
            P.c = int(panels_.size()) % cols_;
            panels_.push_back(P);
        }
        // the title (the slice's place in the axes' unit)
        const std::string autot = str(b, "title");
        std::string shown = autot;
        if (const json::object* sl = obj(b, "slice"); sl && unit_ != "mpc") shown = in_unit(autot, *sl, unit_, hubble_of(*live[0], unit_));
        if (bare_) {
        } else if (tile_) {
            if (flag(o_, "title", true) && (!autot.empty() || !str(o_, "title_text").empty()))
                title_ = title_text(o_, autot, shown);
        } else if (flag(o_, "title", true)) {
            title_ = title_text(o_, autot, shown);
        }
        // the colour bars: one per panel, or one per quantity and range in a column (merged, nested zoom)
        if (tile_ && bars_on_) {
            for (size_t i = 0; i < panels_.size(); i++) {
                const Panel& P = panels_[i];
                if (!P.p) continue;
                const std::string q = str(*P.p, "quantity");
                const double lo = num(*P.p, "lo"), hi = num(*P.p, "hi");
                bool seen = false;
                for (const auto& B : bars_)
                    if (B.quantity == q && B.lo == lo && B.hi == hi) seen = true;
                if (seen) continue;
                Bar B;
                B.panel = int(i);
                B.quantity = q;
                B.lo = lo;
                B.hi = hi;
                bars_.push_back(B);
            }
        } else if (bars_on_) {
            for (size_t i = 0; i < panels_.size(); i++)
                if (panels_[i].p) {
                    Bar B;
                    B.panel = int(i);
                    B.lo = panels_[i].lo;
                    B.hi = panels_[i].hi;
                    bars_.push_back(B);
                }
        }
        // the tiles' size (inches) and margins
        const auto e0 = live[0]->at("ext");
        const auto e = nums(e0);
        const double aspect = std::clamp((e.size() >= 4 && e[1] > e[0] && e[3] > e[2]) ? (e[3] - e[2]) / (e[1] - e[0]) : 1.0, 0.25, 4.0);
        if (tile_) {
            pw_ = 4.2;
            ph_ = 4.2 * aspect;
            if (bare_) {
                ml_ = mr_ = mb_ = mt_ = zoom_ ? 0.03 : 0.0;
            } else {
                ml_ = 0.75, mr_ = bars_on_ ? 1.3 : 0.2, mb_ = 0.6, mt_ = flag(o_, "title", true) ? 0.55 : 0.2;
            }
            gap_ = zoom_ ? (bare_ ? 0.22 : 0.34) : 0.0;
            const double Wi = pw_ * (cols_ + gap_ * (cols_ - 1)) + ml_ + mr_, Hi = ph_ * (rows_ + gap_ * (rows_ - 1)) + mb_ + mt_;
            W_ = Wi * 72, H_ = Hi * 72;
            // gridspec fractions, fixed at the figure's first size (they scale with it)
            gl_ = ml_ / Wi, gr_ = 1.0 - mr_ / Wi, gb_ = mb_ / Hi, gt_ = 1.0 - mt_ / Hi;
            cbx_ = gr_ + 0.12 / Wi, cbw_ = 0.16 / Wi;
            barsgap_ = bars_.size() > 1 ? 0.25 / Hi : 0.0;
            sup_y_ = 1.0 - 0.17 / Hi;            // (the title's place, a fraction of the figure's first size)
        } else {
            W_ = 4.8 * cols_ * 72, H_ = 4.2 * (std::abs(aspect - 1) > 1e-6 ? 0.2 + 0.8 * aspect : 1.0) * rows_ * 72;
        }
    }

    void save(const std::string& out) {
        const bool pixels = fmt_ == "png" || fmt_ == "tiff";
        const bool match = flag(o_, "match_data", false);
        {
            TextDpi td(dpi_);                    // (the layout measured at the figure's dpi, as matplotlib's Agg)
            layout();
            spread();
            fit_width();
        }
        double dpi = dpi_;
        if (match) {
            TextDpi td(kDpiMinF);
            dpi = match_dpi();
        }
        check_pixels(W_ / 72, H_ / 72, dpi);
        TextDpi td(pixels ? dpi : 0);            // the texts as wide as at the dpi drawn at (vectors: unhinted)
        layout();
        const QRectF crop = this->crop(dpi);
        for (auto& P : panels_)
            if (P.p) P.img = colour_map(folder_, *P.p, P.lo, P.hi);
        if (pixels) raster(out, crop, dpi);
        else vector(out, crop, dpi);
    }

private:
    struct Panel {
        const json::object* p = nullptr;      // null: an empty slot (no axes drawn)
        int r = 0, c = 0;
        UnitMap um;
        std::array<double, 4> e{};
        double lo = 0, hi = 1;
        QRectF slot, ax;                      // the cell, the axes drawn (points, y down)
        std::vector<Laid> texts;              // tick labels, axis names, title
        std::optional<Laid> label;            // a tile's panel label (with its box)
        std::vector<double> xt, yt;
        double tl = 0;
        bool axison = false, frame = false;
        int xname_i = -1, yname_i = -1, title_i = -1;   // (in texts: counted one pixel across by tight_layout)
        QImage img;
    };
    struct Bar {
        int panel = 0;
        std::string quantity;
        double lo = 0, hi = 1;
        QRectF cax;
        std::vector<Laid> texts;              // tick labels, then the label (last, if any)
        bool has_label = false;
        std::vector<double> ct;
    };

    QPointF fig(double fx, double fy) const { return {fx * W_, (1 - fy) * H_}; }
    QRectF frac_rect(double l, double b, double r, double t) const { return QRectF(l * W_, (1 - t) * H_, (r - l) * W_, (t - b) * H_); }
    // apply_aspect, 'box' adjustable: the box shrunk to 'ratio' (height / width) and anchored (cx, cy; y upward)
    static QRectF shrunk(const QRectF& box, double ratio, double cx, double cy) {
        double w = box.width(), h = w * ratio;
        if (h > box.height()) h = box.height(), w = h / ratio;
        const double left = box.left() + cx * (box.width() - w);
        const double bottom = box.bottom() - cy * (box.height() - h);
        return QRectF(left, bottom - h, w, h);
    }
    // one pixel, in points
    static double px1() { return TextDpi::per_point() > 0 ? 1.0 / TextDpi::per_point() : 1.0; }

    // ---- every rectangle and text at the figure's size and the subplot parameters
    void layout() override {
        const double ts = 7 * s_, ns = 8 * s_;
        if (tile_) {
            const Cells cl = grid_cells(rows_, cols_, gl_, gr_, gb_, gt_, gap_, gap_);
            for (auto& P : panels_) {
                P.slot = frac_rect(cl.left[size_t(P.c)], cl.bottom[size_t(P.r)], cl.right[size_t(P.c)], cl.top[size_t(P.r)]);
                P.ax = P.p ? shrunk(P.slot, (P.e[3] - P.e[2]) / (P.e[1] - P.e[0]), 0.5, 0.5) : P.slot;
            }
            const double n = std::max<double>(double(bars_.size()), 1.0), span = gt_ - gb_;
            const double hh = (span - barsgap_ * (n - 1)) / n;
            for (size_t i = 0; i < bars_.size(); i++) {
                const double b0 = gt_ - (i + 1) * hh - i * barsgap_;
                bars_[i].cax = frac_rect(cbx_, b0, cbx_ + cbw_, b0 + hh);
            }
        } else {
            const Cells cl = grid_cells(rows_, cols_, sp_[0], sp_[1], sp_[2], sp_[3], sp_[4], sp_[5]);
            const double fr = 0.046, pad = 0.03, wh = 2 * pad / (1 - pad);
            for (auto& P : panels_) {
                const double l = cl.left[size_t(P.c)], r = cl.right[size_t(P.c)], b = cl.bottom[size_t(P.r)], t = cl.top[size_t(P.r)];
                P.slot = frac_rect(l, b, r, t);
                if (!P.p) {
                    P.ax = P.slot;
                    continue;
                }
                const double ratio = (P.e[3] - P.e[2]) / (P.e[1] - P.e[0]);
                if (!bars_on_) {
                    P.ax = shrunk(P.slot, ratio, 0.5, 0.5);
                    continue;
                }
                // make_axes_gridspec: the panel's cell split in a sub-gridspec, the bar beside the map
                const Cells sub = grid_cells(3, 2, l, r, b, t, wh, 0.0, {1 - fr - pad, fr}, {0.0, 1.0, 0.0});
                const QRectF main = frac_rect(sub.left[0], sub.bottom[2], sub.right[0], sub.top[0]);
                P.ax = shrunk(main, ratio, 1.0, 0.5);
                for (auto& B : bars_)
                    if (&panels_[size_t(B.panel)] == &P)
                        B.cax = shrunk(frac_rect(sub.left[1], sub.bottom[1], sub.right[1], sub.top[1]), 20.0, 0.0, 0.5);
            }
        }
        // the axes' decorations
        const bool ticks = flag(o_, "ticks", true), tlabels = flag(o_, "tick_labels", true);
        std::vector<std::vector<bool>> drawn(size_t(rows_), std::vector<bool>(size_t(cols_), false));
        for (const auto& P : panels_) drawn[size_t(P.r)][size_t(P.c)] = P.p && !(bare_ && !zoom_);
        for (auto& P : panels_) {
            P.texts.clear();
            P.xt.clear();
            P.yt.clear();
            P.label.reset();
            P.xname_i = P.yname_i = P.title_i = -1;
            P.axison = P.p && !(bare_ && !zoom_);
            P.frame = P.axison && (bare_ || flag(o_, "frame", true));
            P.tl = 0;
            if (!P.p) continue;
            const bool ticked = P.axison && !bare_;             // (a bare nested zoom: no ticks, the frame only)
            P.tl = ticked && ticks ? kTickLen : 0.0;
            bool lb = ticked && tlabels, ll = ticked && tlabels, xn = ticked, yn = ticked;
            if (merged_ && !bare_) {
                bool lowest = true, leftmost = true;
                for (int rr = P.r + 1; rr < rows_; rr++)
                    if (drawn[size_t(rr)][size_t(P.c)]) lowest = false;
                for (int cc = 0; cc < P.c; cc++)
                    if (drawn[size_t(P.r)][size_t(cc)]) leftmost = false;
                lb = lb && lowest;
                ll = ll && leftmost;
                xn = xn && lowest;
                yn = yn && leftmost;
            }
            const DMap m{P.e[0], P.e[1], P.e[2], P.e[3], P.ax};
            double xbottom = P.ax.bottom() + P.tl, yleft = P.ax.left() - P.tl;
            std::optional<QRectF> yoff;
            if (ticked) {
                const auto xr = max_n_ticks(P.e[0], P.e[1], nbins_for(P.ax.width(), ts, true));
                const TickFmt xf = lb ? scalar_format(xr, P.e[0], P.e[1]) : TickFmt{std::vector<QString>(xr.size()), {}};
                double labels_bottom = -1;
                std::vector<Laid> named;
                const auto keep = [&](bool met) {         // (merged: the last label gives way to the next panel's first)
                    if (met && named.size() > 1) named.pop_back();
                    for (Laid& t : named) P.texts.push_back(std::move(t));
                    named.clear();
                };
                for (size_t i = 0; i < xr.size(); i++) {
                    if (!in_view(xr[i], P.e[0], P.e[1])) continue;
                    const double x = m.p(xr[i], P.e[2]).x();
                    P.xt.push_back(x);
                    if (!lb) continue;
                    Laid t = lay_out(xf.labels[i], ts, serif_, {x, P.ax.bottom() + P.tl + kTickPad}, 'c', 't');
                    xbottom = std::max(xbottom, t.box.bottom());
                    labels_bottom = std::max(labels_bottom, t.box.bottom());
                    named.push_back(std::move(t));
                }
                keep(merged_ && P.c + 1 < cols_ && drawn[size_t(P.r)][size_t(P.c + 1)] && !named.empty() &&
                     named.back().box.right() + kSeam > named.front().box.left() + P.ax.width());
                // an offset or a power of ten (the rc's tick label size, not the panel's)
                if (lb && !xf.offset.isEmpty())
                    P.texts.push_back(lay_out(xf.offset, 10 * s_, serif_,
                                              {P.ax.right(), (labels_bottom >= 0 ? labels_bottom : P.ax.bottom()) + kOffsetPad}, 'r', 't'));
                const auto yr = max_n_ticks(P.e[2], P.e[3], nbins_for(P.ax.height(), ts, false));
                const TickFmt yf = ll ? scalar_format(yr, P.e[2], P.e[3]) : TickFmt{std::vector<QString>(yr.size()), {}};
                for (size_t i = 0; i < yr.size(); i++) {
                    if (!in_view(yr[i], P.e[2], P.e[3])) continue;
                    const double y = m.p(P.e[0], yr[i]).y();
                    P.yt.push_back(y);
                    if (!ll) continue;
                    Laid t = lay_out(yf.labels[i], ts, serif_, {P.ax.left() - P.tl - kTickPad, y}, 'r', 'C');
                    yleft = std::min(yleft, t.box.left());
                    named.push_back(std::move(t));
                }
                keep(merged_ && P.r > 0 && drawn[size_t(P.r - 1)][size_t(P.c)] && !named.empty() &&
                     named.back().box.top() < named.front().box.bottom() - P.ax.height());
                if (ll && !yf.offset.isEmpty()) {
                    P.texts.push_back(lay_out(yf.offset, 10 * s_, serif_, {P.ax.left(), P.ax.top() - kOffsetPad}, 'l', 'B'));
                    yoff = P.texts.back().box;
                }
                if (const std::string n = xn ? axis_label(o_, *P.p, P.um, 0) : ""; !n.empty()) {
                    Laid t = lay_out(qs(n), ns, serif_, {P.ax.center().x(), xbottom + kLabelPad}, 'c', 't');
                    P.xname_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
                if (const std::string n = yn ? axis_label(o_, *P.p, P.um, 1) : ""; !n.empty()) {
                    Laid t = lay_out(qs(n), ns, serif_, {yleft - kLabelPad, P.ax.center().y()}, 'c', 'b', 90, true);
                    P.yname_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
            }
            if (flag(o_, "panel_titles", true)) {
                if (tile_) {
                    P.label = lay_out(qs(str(*P.p, "label")), ns, serif_,
                                      {P.ax.left() + 0.03 * P.ax.width(), P.ax.bottom() - 0.97 * P.ax.height()}, 'l', 't');
                } else {
                    Laid t = lay_out(qs(str(*P.p, "title")), 9 * s_, serif_, {P.ax.center().x(), P.ax.top() - kTitlePad}, 'c', 'B');
                    if (yoff && !t.box.isEmpty() && meets(*yoff, t.box))      // (over the y axis's offset text)
                        t = lay_out(qs(str(*P.p, "title")), 9 * s_, serif_, {P.ax.center().x(), yoff->top() - kTitlePad}, 'c', 'B');
                    P.title_i = int(P.texts.size());
                    P.texts.push_back(std::move(t));
                }
            }
        }
        // the colour bars' ticks and labels
        for (auto& B : bars_) {
            B.texts.clear();
            B.ct.clear();
            B.has_label = false;
            const Panel& P = panels_[size_t(B.panel)];
            double lsize = ns, tsize = ts;
            std::string label = str(*P.p, "bar_label");
            if (tile_) {
                lsize = 8 * s_ * std::clamp(B.cax.height() / 72 / 1.6, 0.6, 1.0);
                tsize = std::min(7 * s_, lsize);
                label = str(*P.p, "bar_label_merged");
            }
            const double lo = B.lo, hi = B.hi > B.lo ? B.hi : B.lo + 1.0;
            const auto cr = bar_ticks(*P.p, lo, hi, nbins_for(B.cax.height(), tsize, false));
            const TickFmt cf = bar_format(*P.p, cr, lo, hi);
            const auto& cs = cf.labels;
            double right = B.cax.right() + kTickLen;
            for (size_t i = 0; i < cr.size(); i++) {
                if (!in_view(cr[i], lo, hi)) continue;
                const double y = B.cax.bottom() - (cr[i] - lo) / (hi - lo) * B.cax.height();
                B.ct.push_back(y);
                Laid t = lay_out(cs[i], tsize, serif_, {B.cax.right() + kTickLen + kTickPad, y}, 'l', 'C');
                right = std::max(right, t.box.right());
                B.texts.push_back(std::move(t));
            }
            if (!cf.offset.isEmpty())
                B.texts.push_back(lay_out(cf.offset, 10 * s_, serif_, {B.cax.right(), B.cax.top() - kOffsetPad}, 'r', 'B'));
            if (flag(o_, "colorbar_label", true) && !label.empty()) {
                B.texts.push_back(lay_out(qs(label), lsize, serif_, {right + kLabelPad, B.cax.center().y()}, 'c', 't', 90, true));
                B.has_label = true;
            }
        }
        sup_.reset();
        if (!title_.empty()) {
            const double y = tile_ ? sup_y_ : 0.995;
            sup_ = lay_out(fitted_ ? wrapped(qs(title_), 9 * s_, serif_, W_) : qs(title_), 9 * s_, serif_, fig(0.5, y), 'c', 't');
        }
    }

    // ---- tight_layout (matplotlib _tight_layout.get_tight_layout_figure): the subplot parameters that fit each
    // cell's axes with their decorations (axis names and titles counted one pixel across), pad 1.08 font sizes
    bool spread() override {
        if (tile_) return false;
        layout();
        const double pad = 1.08 * 10 * s_;                       // points
        std::vector<std::vector<double>> hs(size_t(rows_), std::vector<double>(size_t(cols_ + 1), 0.0)),
            vs(size_t(rows_ + 1), std::vector<double>(size_t(cols_), 0.0));
        const Cells cl = grid_cells(rows_, cols_, sp_[0], sp_[1], sp_[2], sp_[3], sp_[4], sp_[5]);
        for (const auto& P : panels_) {
            const QRectF slot = frac_rect(cl.left[size_t(P.c)], cl.bottom[size_t(P.r)], cl.right[size_t(P.c)], cl.top[size_t(P.r)]);
            QRectF bb = layout_box(P);
            for (const auto& B : bars_)
                if (&panels_[size_t(B.panel)] == &P) {
                    bb |= B.cax;
                    for (size_t i = 0; i < B.texts.size(); i++) {
                        const bool lab = B.has_label && i + 1 == B.texts.size();
                        const QRectF t = B.texts[i].box;
                        bb |= lab ? QRectF(t.left(), t.center().y() - px1() / 2, t.width(), px1()) : t;
                    }
                }
            hs[size_t(P.r)][size_t(P.c)] += (slot.left() - bb.left()) / W_;
            hs[size_t(P.r)][size_t(P.c + 1)] += (bb.right() - slot.right()) / W_;
            vs[size_t(P.r)][size_t(P.c)] += (slot.top() - bb.top()) / H_;
            vs[size_t(P.r + 1)][size_t(P.c)] += (bb.bottom() - slot.bottom()) / H_;
        }
        double ml = 0, mr = 0, mt = 0, mb = 0;
        for (int r = 0; r < rows_; r++) ml = std::max(ml, hs[size_t(r)][0]), mr = std::max(mr, hs[size_t(r)][size_t(cols_)]);
        for (int c = 0; c < cols_; c++) mt = std::max(mt, vs[0][size_t(c)]), mb = std::max(mb, vs[size_t(rows_)][size_t(c)]);
        ml += pad / W_, mr += pad / W_, mt += pad / H_, mb += pad / H_;
        if (sup_) mt += sup_->box.height() / H_ + pad / H_;
        if (ml + mr >= 1 || mb + mt >= 1) return false;
        std::array<double, 6> np{ml, 1 - mr, mb, 1 - mt, sp_[4], sp_[5]};
        if (cols_ > 1) {
            double h = -1e300;
            for (int r = 0; r < rows_; r++)
                for (int c = 1; c < cols_; c++) h = std::max(h, hs[size_t(r)][size_t(c)]);
            h += pad / W_;
            const double axw = (1 - mr - ml - h * (cols_ - 1)) / cols_;
            if (axw < 0) return false;
            np[4] = h / axw;
        }
        if (rows_ > 1) {
            double v = -1e300;
            for (int r = 1; r < rows_; r++)
                for (int c = 0; c < cols_; c++) v = std::max(v, vs[size_t(r)][size_t(c)]);
            v += pad / H_;
            const double axh = (1 - mt - mb - v * (rows_ - 1)) / rows_;
            if (axh < 0) return false;
            np[5] = v / axh;
        }
        sp_ = np;
        layout();
        return true;
    }
    // a panel's axes as tight_layout sees them (_get_tightbbox_for_layout_only: the axis names and the title one
    // pixel across)
    QRectF layout_box(const Panel& P) const {
        QRectF bb = P.ax;
        if (!P.p) return bb;
        if (P.tl > 0 && !P.xt.empty()) bb |= QRectF(P.ax.left(), P.ax.bottom(), P.ax.width(), P.tl);
        if (P.tl > 0 && !P.yt.empty()) bb |= QRectF(P.ax.left() - P.tl, P.ax.top(), P.tl, P.ax.height());
        for (size_t i = 0; i < P.texts.size(); i++) {
            const QRectF r = P.texts[i].box;
            if (r.isEmpty()) continue;
            if (int(i) == P.xname_i) bb |= QRectF(r.center().x() - px1() / 2, r.top(), px1(), r.height());
            else if (int(i) == P.title_i) bb |= QRectF(r.center().x() - px1() / 2, r.top(), px1(), r.height());
            else if (int(i) == P.yname_i) bb |= QRectF(r.left(), r.center().y() - px1() / 2, r.width(), px1());
            else bb |= r;
        }
        if (P.label && !P.label->box.isEmpty()) bb |= P.label->box;
        return bb;
    }

    // the figure's tight box (points): every axes with its ticks and texts, the colour bars, the title
    QRectF tight() const override {
        QRectF bb;
        for (const auto& P : panels_) {
            bb |= P.ax;
            if (!P.p) continue;
            if (P.tl > 0 && !P.xt.empty()) bb |= QRectF(P.ax.left(), P.ax.bottom(), P.ax.width(), P.tl);
            if (P.tl > 0 && !P.yt.empty()) bb |= QRectF(P.ax.left() - P.tl, P.ax.top(), P.tl, P.ax.height());
            for (const auto& t : P.texts)
                if (!t.box.isEmpty()) bb |= t.box;
            if (P.label && !P.label->box.isEmpty()) bb |= P.label->box;
        }
        for (const auto& B : bars_) {
            bb |= B.cax;
            for (const auto& t : B.texts)
                if (!t.box.isEmpty()) bb |= t.box;
        }
        if (sup_ && !sup_->box.isEmpty()) bb |= sup_->box;
        return bb;
    }

    std::vector<std::pair<double, const QRectF*>> across() const override {
        std::vector<std::pair<double, const QRectF*>> all;
        for (const auto& P : panels_)
            if (P.p) all.emplace_back(data_across(*P.p), &P.ax);
        return all;
    }

    OverlayOpts overlay_opts() const {
        OverlayOpts oo;
        oo.arrows = false;
        oo.critical = false;
        oo.voids = flag(o_, "voids", true);
        oo.serif = serif_;
        oo.size = 5.0 * s_;
        return oo;
    }
    Scene scene(const Panel& P) const {
        Scene s = overlay_scene(obj(*P.p, "overlay"), P.um, DMap{P.e[0], P.e[1], P.e[2], P.e[3], P.ax}, P.ax, overlay_opts());
        s.over_vectors([this, &P](QPainter& g, const QRectF&) { draw_frame(g, P); });
        return s;
    }
    // the nested zoom's squares (on their panel, clipped to it) and the lines between the panels, with a white halo
    struct Link {
        int a = 0, b = 0;
        std::array<double, 4> sq{};
        std::string side;
    };
    std::vector<Link> links() const {
        std::vector<Link> out;
        if (!zoom_) return out;
        const json::object* z = obj(b_, "zoom");
        const json::array* ps = z ? arr(*z, "pairs") : nullptr;
        if (!ps) return out;
        for (const auto& pv : *ps) {
            if (!pv.is_array() || pv.as_array().size() < 4) continue;
            const auto& a = pv.as_array();
            Link l;
            l.a = int(num(a[0]));
            l.b = int(num(a[1]));
            const auto sq = nums(a[2]);
            if (sq.size() < 4 || !a[3].is_string()) continue;
            l.sq = {sq[0], sq[1], sq[2], sq[3]};
            l.side = std::string(a[3].as_string());
            if (l.a < 0 || l.b < 0 || size_t(l.a) >= panels_.size() || size_t(l.b) >= panels_.size()) continue;
            out.push_back(l);
        }
        return out;
    }
    static QPointF at_frac(const QRectF& ax, double fx, double fy) { return {ax.left() + fx * ax.width(), ax.bottom() - fy * ax.height()}; }
    void draw_square(QPainter& g, const Link& l) const {
        const double lw = 1.0 * s_;
        const QRectF& ax = panels_[size_t(l.a)].ax;
        const QRectF r = QRectF(at_frac(ax, l.sq[0], l.sq[3]), at_frac(ax, l.sq[1], l.sq[2]));
        g.save();
        g.setClipRect(ax);
        g.setBrush(Qt::NoBrush);
        g.setPen(QPen(QColor::fromRgbF(1, 1, 1, 0.85f), 2.6 * lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, r);
        g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, r);
        g.restore();
    }
    void draw_lines(QPainter& g, const Link& l) const {
        const double lw = 1.0 * s_;
        const QRectF &axa = panels_[size_t(l.a)].ax, &axb = panels_[size_t(l.b)].ax;
        const double x0 = l.sq[0], x1 = l.sq[1], y0 = l.sq[2], y1 = l.sq[3];
        std::vector<std::pair<QPointF, QPointF>> ends;            // the outer corners joined (explore_nested.h zoom_lines)
        auto add = [&](double ax_, double ay, double bx, double by) { ends.push_back({at_frac(axa, ax_, ay), at_frac(axb, bx, by)}); };
        if (l.side == "right") add(x1, y1, 0, 1), add(x1, y0, 0, 0);
        else if (l.side == "left") add(x0, y1, 1, 1), add(x0, y0, 1, 0);
        else if (l.side == "below") add(x0, y0, 0, 1), add(x1, y0, 1, 1);
        else if (l.side == "above") add(x0, y1, 0, 0), add(x1, y1, 1, 0);
        for (const auto& [p, q] : ends) {
            g.setPen(QPen(QColor::fromRgbF(1, 1, 1, 0.85f), 2.6 * lw, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            s_line(g, p, q);
            g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            s_line(g, p, q);
        }
    }
    void draw_marks(QPainter& g, const Bar& B) const {          // the contour lines' levels on the colour bar
        const Panel& P = panels_[size_t(B.panel)];
        const json::object* ov = obj(*P.p, "overlay");
        const json::array* cs = ov ? arr(*ov, "contours") : nullptr;
        if (!cs) return;
        const double lo = B.lo, hi = B.hi;
        g.save();
        g.setClipRect(B.cax);
        for (const auto& cv : *cs) {
            if (!cv.is_object()) continue;
            const auto& c = cv.as_object();
            const json::value* lv = c.if_contains("level");
            if (!lv || lv->is_null()) continue;
            const double l = num(*lv);
            if (!(lo < l && l < hi) || !any(&c, "lines")) continue;
            const double span = (B.hi > B.lo ? B.hi : B.lo + 1.0) - B.lo;
            const double y = B.cax.bottom() - (l - B.lo) / span * B.cax.height();
            g.setPen(QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::FlatCap));
            snap_line(g, QPointF(B.cax.left(), y), QPointF(B.cax.right(), y));
        }
        g.restore();
    }
    // everything but the maps and their overlays (points)
    void draw_axes_rest(QPainter& g, const Panel& P) const {
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        if (P.tl > 0) {
            for (double x : P.xt) tick_mark(g, QPointF(x, P.ax.bottom()), QPointF(0, P.tl));
            for (double y : P.yt) tick_mark(g, QPointF(P.ax.left(), y), QPointF(-P.tl, 0));
        }
        for (const auto& t : P.texts) draw_laid(g, t);
    }
    void draw_label(QPainter& g, const Panel& P) const {
        if (!P.label || P.label->lines.empty() || P.label->frame.width() <= 0) return;
        g.save();
        g.setPen(Qt::NoPen);
        g.setBrush(QColor::fromRgbF(0, 0, 0, 0.45f));
        g.drawRect(P.label->frame.adjusted(-2, -2, 2, 2));
        g.restore();
        draw_laid(g, *P.label, Qt::white);
    }
    void draw_bar(QPainter& g, const Bar& B) const {
        const Panel& P = panels_[size_t(B.panel)];
        QImage bar(1, 256, QImage::Format_RGB888);
        const auto t = lut_of(*P.p);
        for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), t.data() + 3 * i, 3);
        g.save();
        g.setRenderHint(QPainter::SmoothPixmapTransform, false);
        g.drawImage(B.cax, bar);
        g.restore();
        draw_marks(g, B);
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        snap_rect(g, B.cax);
        for (double y : B.ct) tick_mark(g, QPointF(B.cax.right(), y), QPointF(kTickLen, 0));
        for (const auto& tx : B.texts) draw_laid(g, tx);
    }
    // (resampled as a single map's: cell by cell for classes and "match the data", else as imshow does by itself)
    void draw_map(QPainter& g, const Panel& P, double ppt) const {
        const bool nearest = flag(o_, "match_data", false) || explore::named_colours(str(*P.p, "cmap")) ||
                             auto_nearest(g, P.img, P.ax, ppt);
        draw_axes_image(g, P.img, P.ax, P.ax, nearest, ppt);
    }
    void draw_frame(QPainter& g, const Panel& P) const {
        if (!P.frame) return;
        g.setBrush(Qt::NoBrush);
        g.setPen(QPen(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
        snap_rect(g, P.ax);
    }

    void raster(const std::string& out, const QRectF& crop, double dpi) {
        const double ppt = dpi / 72;
        const int Wp = std::max(1, int(crop.width() / 72 * dpi)), Hp = std::max(1, int(crop.height() / 72 * dpi));
        const bool transparent = flag(o_, "transparent", false);
        QImage img(Wp, Hp, transparent ? QImage::Format_ARGB32_Premultiplied : QImage::Format_RGB32);
        img.fill(transparent ? QColor(Qt::transparent) : QColor(Qt::white));
        img.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        img.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        const QPointF origin(-crop.left() * ppt, Hp - crop.bottom() * ppt);
        const auto ls = links();
        {
            QPainter g(&img);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            for (const auto& P : panels_) {
                if (!P.p) continue;
                g.resetTransform();
                g.translate(origin);
                g.scale(ppt, ppt);
                draw_map(g, P, ppt);
                draw_frame(g, P);
                const Scene sc = scene(P);
                QRect where;
                const QImage layer = overlay_picture(sc, P.ax, ppt, origin, where);
                g.resetTransform();
                g.drawImage(where.topLeft(), layer);
                g.translate(origin);
                g.scale(ppt, ppt);
                draw_label(g, P);
                for (const auto& l : ls)
                    if (&panels_[size_t(l.a)] == &P) draw_square(g, l);
                draw_axes_rest(g, P);
            }
            g.resetTransform();
            g.translate(origin);
            g.scale(ppt, ppt);
            for (const auto& B : bars_) draw_bar(g, B);
            if (sup_) draw_laid(g, *sup_);
            for (const auto& l : ls) draw_lines(g, l);
        }
        write_raster(img, out, fmt_, dpi);
    }

    void vector_body(QPainter& g, const QRectF& crop, double dpi) const {
        g.setRenderHint(QPainter::Antialiasing);
        g.translate(-crop.left(), -crop.top());
        if (!flag(o_, "transparent", false)) g.fillRect(crop, Qt::white);
        const auto ls = links();
        for (const auto& P : panels_) {
            if (!P.p) continue;
            draw_map(g, P, dpi / 72);
            draw_frame(g, P);
            g.save();
            g.setClipRect(P.ax);
            scene(P).draw(g, P.ax);
            g.restore();
            draw_label(g, P);
            for (const auto& l : ls)
                if (&panels_[size_t(l.a)] == &P) draw_square(g, l);
            draw_axes_rest(g, P);
        }
        for (const auto& B : bars_) draw_bar(g, B);
        if (sup_) draw_laid(g, *sup_);
        for (const auto& l : ls) draw_lines(g, l);
    }
    void vector(const std::string& out, const QRectF& crop, double dpi) {
        if (fmt_ == "pdf") {
            write_pdf(out, crop.size(), [&](QPainter& g) {
                g.setRenderHint(QPainter::LosslessImageRendering);
                vector_body(g, crop, dpi);
            });
        } else {
            write_svg(out, crop.size(), [&](QPainter& g) { vector_body(g, crop, dpi); });
        }
    }

    int rows_ = 1, cols_ = 1;
    bool merged_ = false, zoom_ = false, bars_on_ = true, tile_ = false;
    double pw_ = 4.2, ph_ = 4.2, ml_ = 0, mr_ = 0, mb_ = 0, mt_ = 0, gap_ = 0;
    double gl_ = 0, gr_ = 1, gb_ = 0, gt_ = 1, cbx_ = 0, cbw_ = 0, barsgap_ = 0, sup_y_ = 0.995;
    std::array<double, 6> sp_{0.125, 0.9, 0.11, 0.88, 0.2, 0.2};     // left right bottom top wspace hspace (rc)
    std::vector<Panel> panels_;
    std::vector<Bar> bars_;
    std::optional<Laid> sup_;
};

}  // namespace

std::string grid_figure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                        const std::string& out) {
    GridFigure g(folder, b, opts, fmt);
    g.save(out);
    return g.note();
}

void grid_pixels(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                 const std::string& out) {
    const bool vec = fmt == "pdf" || fmt == "svg";
    const Npy rgb = read_npy((fs::path(folder) / str(b, "rgb", "rgb.npy")).string());
    if (rgb.descr == "<f8" || rgb.shape.size() != 3 || rgb.shape[2] != 3) throw std::runtime_error("colours of another kind");
    const int ih = int(rgb.shape[0]), iw = int(rgb.shape[1]);
    QImage img = QImage(reinterpret_cast<const uchar*>(rgb.data.data()), iw, ih, iw * 3, QImage::Format_RGB888).copy();
    json::object ov;                                 // the panels' vectors and contour lines
    if (any(&b, "pixel_vectors")) ov["vectors"] = b.at("pixel_vectors");
    if (any(&b, "pixel_contours")) ov["contours"] = b.at("pixel_contours");
    const bool lines = !ov.empty();
    const json::object* pv = flag(opts, "voids", true) ? obj(b, "pixel_voids") : nullptr;
    const json::object* links = obj(b, "pixel_links");
    if (!lines && !(pv && !pv->empty()) && !(links && !links->empty())) {
        if (vec) pixels_vector(img, fmt, out, nullptr);
        else write_raster(img, out, fmt, kFullDpi);
        return;
    }
    const double ppt = kFullDpi / 72;
    const QRectF axes(0, 0, iw / ppt, ih / ppt);
    std::optional<Scene> contours;
    if (lines) {
        OverlayOpts oo;
        oo.arrows = oo.voids = oo.critical = false;
        contours = overlay_scene(&ov, UnitMap{}, DMap{0, double(iw), double(ih), 0, axes}, axes, oo);
    }
    // the voids, squares and lines in picture pixels (y down); 'snapped': Agg's pixel snapping of straight lines
    auto marks = [&](QPainter& g, bool snapped) {
        g.setRenderHint(QPainter::Antialiasing);
        const QRectF all(0, 0, iw, ih);
        if (pv) {                                      // the panels' voids, each clipped to its tile
            auto clip_of = [&](const json::value& v) {
                const auto c = nums(v);
                return c.size() >= 4 ? QRectF(c[0], c[1], c[2], c[3]).intersected(all) : all;
            };
            if (const json::array* rs = arr(*pv, "rings"))
                for (const auto& rv : *rs) {
                    if (!rv.is_array() || rv.as_array().size() < 7) continue;
                    const auto& r = rv.as_array();
                    const double x = num(r[0]), y = num(r[1]), rx = num(r[2]), ry = num(r[3]), a = num(r[4]);
                    const bool dashed = truthy(&r[5]), dark = r.size() > 8 && truthy(&r[8]);
                    const double width = r.size() > 7 ? num(r[7]) : 1;
                    g.save();
                    g.setClipRect(clip_of(r[6]), Qt::IntersectClip);
                    g.translate(x, y);
                    g.rotate(-a);
                    for (int pass = 0; pass < 2; pass++) {
                        QPen pen(pass ? QColor(dark ? Qt::black : Qt::white) : grey(dark ? 1 : 0, 0.65), (0.7 * width + (pass ? 0 : 0.9)) * ppt, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
                        if (dashed) pen.setDashPattern(look::dashes(look::kDash));
                        g.setPen(pen);
                        g.setBrush(Qt::NoBrush);
                        s_ellipse(g, QPointF(0, 0), rx, ry);
                    }
                    g.restore();
                }
            if (const json::array* ms = arr(*pv, "marks"))
                for (const auto& mv : *ms) {
                    if (!mv.is_array() || mv.as_array().size() < 4) continue;
                    const auto& m = mv.as_array();
                    const QPainterPath o = marker_path('o', look::kCentrePt * ppt);
                    const QPointF at(num(m[0]), num(m[1]));
                    g.save();
                    g.setClipRect(clip_of(m[3]), Qt::IntersectClip);
                    g.setBrush(truthy(&m[2]) ? QBrush(Qt::white) : QBrush());
                    g.setPen(QPen(grey(0, 0.65), 1.6 * ppt));
                    draw_marker(g, at, o, false);
                    g.setPen(QPen(Qt::white, 0.7 * ppt));
                    draw_marker(g, at, o, false);
                    g.restore();
                }
        }
        if (links) {                                   // the nested zoom's squares and lines
            const double lw = num(*links, "lw", 1.0) * ppt;
            const QColor halo = QColor::fromRgbF(1, 1, 1, 0.85f);
            // Agg's snapping of a path of straight horizontal and vertical pieces: each corner to a pixel's centre (an
            // odd line width) or edge (even) in the device's pixels, y down (the figure is (W + 1e-3) x
            // (H + 1e-3) pixels with the picture filling it, put at its top). A PDF or an SVG: not snapped.
            auto snap = [&](QPointF q, double w) {
                if (!snapped) return q;
                const double s = snap_of(w);
                const double x = q.x() * (iw + 1e-3) / iw, y = ih - (ih - q.y()) * (ih + 1e-3) / ih;
                return QPointF(std::floor(x + 0.5) + s, std::floor(y + 0.5) + s);
            };
            g.setBrush(Qt::NoBrush);
            if (const json::array* rs = arr(*links, "rects"))
                for (const auto& rv : *rs) {
                    const auto r = nums(rv);
                    if (r.size() < 4) continue;
                    for (int pass = 0; pass < 2; pass++) {
                        const double w = pass ? lw : 2.6 * lw;
                        g.setPen(QPen(pass ? QColor(Qt::black) : halo, w, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                        s_rect(g, QRectF(snap({r[0], r[1]}, w), snap({r[2], r[3]}, w)));
                    }
                }
            if (const json::array* ls = arr(*links, "lines"))
                for (const auto& lv : *ls) {
                    const auto l = nums(lv);
                    if (l.size() < 4) continue;
                    const bool straight = l[0] == l[2] || l[1] == l[3];
                    for (int pass = 0; pass < 2; pass++) {
                        const double w = pass ? lw : 2.6 * lw;
                        g.setPen(QPen(pass ? QColor(Qt::black) : halo, w, Qt::SolidLine, Qt::FlatCap, Qt::RoundJoin));
                        QPointF a(l[0], l[1]), b(l[2], l[3]);
                        if (straight) a = snap(a, w), b = snap(b, w);
                        s_line(g, a, b);
                    }
                }
        }
    };
    if (vec) {
        pixels_vector(img, fmt, out, [&](QPainter& g, const QRectF&, bool) {
            g.save();
            g.setClipRect(axes);
            if (contours) contours->draw(g, axes);
            g.scale(72 / kFullDpi, 72 / kFullDpi);
            marks(g, false);
            g.restore();
        });
        return;
    }
    img = img.convertToFormat(QImage::Format_RGB32);
    if (contours) {
        QRect where;
        const QImage layer = overlay_picture(*contours, axes, ppt, QPointF(0, 0), where);
        QPainter g(&img);
        g.drawImage(where.topLeft(), layer);
    }
    {
        QPainter g(&img);
        marks(g, true);
    }
    write_raster(img, out, fmt, kFullDpi);
}

}  // namespace lamina::app::save::drawing
