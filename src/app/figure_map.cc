#include "figure_map.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <QColor>
#include <QFont>
#include <QImage>
#include <QPainter>
#include <QPen>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QString>
#include <QStringList>

#include "../analysis/explore/explore_view.h"
#include "../analysis/base/json_get.h"
#include "explore_save.h"
#include "figure_overlays.h"
#include "figure_page.h"
#include "figure_panel.h"
#include "figure_strokes.h"
#include "figure_text.h"
#include "text.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;
namespace json = boost::json;

namespace {

// The chart under a map (the app's phase_chart.h): the velocity of every stream along the
// dashed line in it, at the map's horizontal scale. Two panels of one width with a bar beside each; inches at 7 wide
constexpr double kPhaseLeft = 0.125, kPhaseWide = 0.62, kPhaseBar = 0.78375, kPhaseBarWide = 0.023;     // of the width
constexpr const char* kMapAlone = "the map alone";          // ... without margins, or as the data's own pixels
constexpr double kPhaseTop = 0.72, kPhaseBottom = 0.66, kPhaseHigh = 2.2, kPhaseGap = 0.14;

// in a narrow figure, or one with large type, the type takes more of it: more room between the panels, a higher chart, shorter names
struct PhaseSize {
    double type = 1, gap = kPhaseGap, high = kPhaseHigh;
    explicit PhaseSize(const json::object& o) {
        const double w = num(o, "width", 0), in = str(o, "width_unit", "in") == "in" ? w : w / num(o, "dpi", 200);
        type = num(o, "font_scale", 1.0) * (in > 0 ? 7 / in : 1);
        gap *= std::max(1.0, type), high *= std::max(1.0, 0.8 * type);
    }
    double figure(double aspect) const { return kPhaseTop + 7 * kPhaseWide * aspect + gap + high + kPhaseBottom; }
};

class PhasePanel {
public:
    PhasePanel(const std::string& folder, const json::object& d, const json::object& opts, const UnitMap& um) : d_(d), o_(opts), um_(um) {
        const auto read = [&](const char* k) {
            const Npy n = read_npy((fs::path(folder) / str(d, k)).string());
            if (n.descr != "<f8") throw std::runtime_error("the chart's numbers are no doubles");
            std::vector<double> v(n.data.size() / sizeof(double));
            std::memcpy(v.data(), n.data.data(), n.data.size());
            return v;
        };
        x_ = read("x"), v_ = read("v"), rho_ = read("density");
        const auto s = nums(d.at("speeds"));
        if (s.size() < 2 || !(s[1] > s[0]) || v_.size() != x_.size() || rho_.size() != x_.size()) throw std::runtime_error("the chart has no range");
        v0_ = s[0], v1_ = s[1];
        lo_ = num(d, "lo"), hi_ = num(d, "hi", 1);
        fs_ = 10 * num(opts, "font_scale", 1.0);
        serif_ = flag(opts, "serif", false);
    }
    void layout(const QRectF& ax, const QRectF& cax, double x0, double x1) {
        ax_ = ax, cax_ = cax, x0_ = x0, x1_ = x1;
        xt_.clear(), yt_.clear(), ct_.clear(), texts_.clear();
        const bool labels = flag(o_, "tick_labels", true);
        tl_ = flag(o_, "ticks", true) ? kTickLen : 0.0;
        const auto put = [&](const QString& s, const QPointF& at, char ha, char va, double angle = 0) {
            texts_.push_back(lay_out(s, fs_, serif_, at, ha, va, angle));
            return texts_.back().box;
        };
        const auto inside = [](double v, double a, double b) { return v >= a - 1e-10 * (b - a) && v <= b + 1e-10 * (b - a); };
        double under = ax.bottom(), left = ax.left(), right = cax.right();
        const auto xr = max_n_ticks(x0, x1, nbins_for(ax.width(), fs_, true));
        const auto xs = scalar_format(xr, x0, x1).labels;
        for (size_t i = 0; i < xr.size(); i++) {
            if (!inside(xr[i], x0, x1)) continue;
            xt_.push_back(X(xr[i]));
            if (labels) under = std::max(under, put(xs[i], {xt_.back(), ax.bottom() + tl_ + kTickPad}, 'c', 't').bottom());
        }
        const auto yr = max_n_ticks(v0_, v1_, nbins_for(ax.height(), fs_, false));
        const auto ys = scalar_format(yr, v0_, v1_).labels;
        for (size_t i = 0; i < yr.size(); i++) {
            if (!inside(yr[i], v0_, v1_)) continue;
            yt_.push_back(Y(yr[i]));
            if (labels) left = std::min(left, put(ys[i], {ax.left() - tl_ - kTickPad, yt_.back()}, 'r', 'C').left());
        }
        if (flag(o_, "axis_names", true)) {
            const auto name = [&](const std::string& n, const std::string& unit) { return qs(flag(o_, "units", true) ? n + " [" + unit + "]" : n); };
            put(name(str(d_, "name"), um_.name), {ax.center().x(), under + kLabelPad}, 'c', 't');
            put(name(str(d_, PhaseSize(o_).type > 1.05 ? "ylabel_short" : "ylabel"), str(d_, "yunit")), {left - kLabelPad, ax.center().y()}, 'r', 'c', 90);
        }
        if (!flag(o_, "colorbar", true)) return;
        const auto cr = max_n_ticks(lo_, hi_, nbins_for(cax.height(), fs_, false));
        const auto cs = scalar_format(cr, lo_, hi_).labels;
        for (size_t i = 0; i < cr.size(); i++) {
            if (!inside(cr[i], lo_, hi_)) continue;
            ct_.push_back(cax.bottom() - (cr[i] - lo_) / (hi_ - lo_) * cax.height());
            right = std::max(right, put(cs[i], {cax.right() + kTickLen + kTickPad, ct_.back()}, 'l', 'C').right());
        }
        if (flag(o_, "colorbar_label", true)) put(qs(str(d_, PhaseSize(o_).type > 1.35 ? "bar_short" : "bar_label")), {right + kLabelPad, cax.center().y()}, 'l', 'c', 90);
    }
    QRectF tight() const {
        QRectF bb = ax_.adjusted(-tl_, 0, 0, tl_);
        if (flag(o_, "colorbar", true)) bb |= cax_.adjusted(0, 0, kTickLen, 0);
        for (const auto& t : texts_) bb |= t.box;
        return bb;
    }
    void draw(QPainter& g) const {
        const double k = ax_.width() / 72 / kFlowRefIn;        // (the marks grow with the figure)
        g.save();
        g.setClipRect(ax_);
        if (!flag(o_, "transparent", false)) g.fillRect(ax_, Qt::white);
        if (const json::array* f = arr(d_, "folded"))
            for (const auto& b : *f) {
                const auto e = nums(b);
                g.fillRect(QRectF(QPointF(X(um_.x(e.at(0))), ax_.top()), QPointF(X(um_.x(e.at(1))), ax_.bottom())), QColor(228, 228, 231));
            }
        QPen zero(QColor(150, 150, 155), 0.6 * k, Qt::CustomDashLine, Qt::FlatCap);
        zero.setDashPattern({6, 4});
        g.setPen(zero);
        g.drawLine(QPointF(ax_.left(), Y(0)), QPointF(ax_.right(), Y(0)));
        g.setPen(Qt::NoPen);
        const auto dot = [&](size_t i, double wide) { g.drawEllipse(QPointF(X(um_.x(x_[i])), Y(v_[i])), 0.5 * wide * k, 0.5 * wide * k); };
        g.setBrush(QColor(25, 20, 35));
        for (size_t i = 0; i < x_.size(); i++) dot(i, 2.2);
        const auto& lut = explore::lut(str(d_, "cmap"));
        int now = -1;
        for (size_t i = 0; i < x_.size(); i++) {
            const int j = rho_[i] > 0 ? std::clamp(int((std::log10(rho_[i]) - lo_) / (hi_ - lo_) * 256), 0, 255) : 0;
            if (j != now) g.setBrush(QColor(lut[size_t(3 * j)], lut[size_t(3 * j + 1)], lut[size_t(3 * j + 2)])), now = j;
            dot(i, 1.45);
        }
        const QColor dark(40, 40, 45);
        const auto say = [&](const char* key, const QPointF& at, char ha, char va) {      // (readable also over the curve)
            const Laid t = lay_out(qs(str(d_, key)), 0.8 * fs_, serif_, at, ha, va);
            if (!flag(o_, "transparent", false)) g.fillRect(t.box.adjusted(-1.5, -1.5, 1.5, 1.5), QColor(255, 255, 255, 200));
            draw_laid(g, t, dark);
        };
        if (const double w = num(d_, "spacing") * um_.k0; w > 0 && w < 0.5 * (x1_ - x0_)) {
            const double a = ax_.left() + 8, b = a + w / (x1_ - x0_) * ax_.width(), y = ax_.bottom() - 9;
            g.setPen(QPen(dark, 1.0, Qt::SolidLine, Qt::FlatCap));
            g.drawLine(QPointF(a, y), QPointF(b, y));
            for (const double x : {a, b}) g.drawLine(QPointF(x, y - 2.2), QPointF(x, y + 2.2));
            say("spacing_label", {b + 5, y}, 'l', 'C');
        }
        if (!str(d_, "note").empty()) say("note", {ax_.right() - 6, ax_.top() + 5}, 'r', 't');
        g.restore();
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        g.setBrush(Qt::NoBrush);
        if (flag(o_, "frame", true)) snap_rect(g, ax_);
        if (tl_ > 0) {
            for (double x : xt_) tick_mark(g, QPointF(x, ax_.bottom()), QPointF(0, tl_));
            for (double y : yt_) tick_mark(g, QPointF(ax_.left(), y), QPointF(-tl_, 0));
        }
        if (flag(o_, "colorbar", true)) {
            QImage bar(1, 256, QImage::Format_RGB888);
            for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), lut.data() + 3 * i, 3);
            g.save();
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(cax_, bar);
            g.restore();
            g.setPen(line);
            snap_rect(g, cax_);
            for (double y : ct_) tick_mark(g, QPointF(cax_.right(), y), QPointF(kTickLen, 0));
        }
        for (const auto& t : texts_) draw_laid(g, t);
    }

private:
    double X(double x) const { return ax_.left() + (x - x0_) / (x1_ - x0_) * ax_.width(); }
    double Y(double v) const { return ax_.bottom() - (v - v0_) / (v1_ - v0_) * ax_.height(); }
    const json::object& d_;
    const json::object& o_;
    const UnitMap& um_;
    std::vector<double> x_, v_, rho_;
    double v0_ = 0, v1_ = 1, lo_ = 0, hi_ = 1, x0_ = 0, x1_ = 1, fs_ = 10, tl_ = kTickLen;
    bool serif_ = false;
    QRectF ax_, cax_;
    std::vector<double> xt_, yt_, ct_;
    std::vector<Laid> texts_;
};

class MapFigure : public FigurePage {
public:
    MapFigure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt)
        : FigurePage(folder, b, opts, fmt) {
        const json::array* ps = arr(b, "panels");
        if (!ps || ps->empty() || !(*ps)[0].is_object()) throw std::runtime_error("the figure has no map");
        p_ = &(*ps)[0].as_object();
        ov_ = obj(*p_, "overlay");
        raw_ = obj(b, "options");
        auto [um, note] = unit_map(box_of(*p_), unit_, hubble_of(b, unit_));
        um_ = um;
        note_ = note;
        const auto e = nums(p_->at("ext"));
        if (e.size() < 4) throw std::runtime_error("the map has no extent");
        ext_ = um_.ext({e[0], e[1], e[2], e[3]});
        vext_ = ext_;
        if (const json::array* v = arr(b, "view"); v && v->size() >= 4) {
            const auto f = nums(*v);
            if (!(f[0] == 0 && f[1] == 0 && f[2] == 1 && f[3] == 1)) {
                const double x0 = ext_[0], x1 = ext_[1], y0 = ext_[2], y1 = ext_[3];
                vext_ = {x0 + f[0] * (x1 - x0), x0 + f[2] * (x1 - x0), y1 - f[3] * (y1 - y0), y1 - f[1] * (y1 - y0)};
            }
        }
        lo_ = num(*p_, "lo");
        hi_ = num(*p_, "hi");
        if (!(hi_ > lo_)) hi_ = lo_ + 1.0;           // (one value everywhere)
        fs_ = 10.0 * s_;
        if (const json::object* ph = obj(b, "phase")) {
            if (bare_) note_ = kMapAlone;
            else phase_.emplace(folder, *ph, o_, um_);
        }
        // the title: the map's own (its slice position in the axes' unit), the typed one, the overlays' words
        if (!bare_ && flag(o_, "title", true)) {
            const std::string autot = str(b, "title");
            std::string shown = autot;
            if (const json::object* sl = obj(b, "slice"); sl && unit_ != "mpc") shown = in_unit(autot, *sl, unit_, hubble_of(b, unit_));
            title_ = title_text(o_, autot, shown) + overlay_words();
        }
    }

    void save(const std::string& out) {
        const bool match = flag(o_, "match_data", false);
        W_ = 7 * 72.0;
        H_ = 6 * 72.0;
        if (bare_) {
            const double aspect = (vext_[1] > vext_[0] && vext_[3] > vext_[2]) ? (vext_[3] - vext_[2]) / (vext_[1] - vext_[0]) : 1.0;
            H_ = 7 * 72.0 * aspect;
        }
        if (phase_) H_ = 72 * PhaseSize(o_).figure((vext_[3] - vext_[2]) / (vext_[1] - vext_[0]));
        const bool pixels = fmt_ == "png" || fmt_ == "tiff";
        TextDpi text_dpi(pixels ? dpi_ : 72);
        layout();
        fit_width();
        double dpi = dpi_;
        if (match) dpi = match_dpi();
        if (pixels && dpi != dpi_) {                 // (the texts as wide as at the dpi drawn at)
            text_dpi.set(dpi);
            layout();
        } else if (!pixels) {                        // (a PDF or an SVG: matplotlib's vector renderers measure the
            text_dpi.set(0);                         // outlines' own advances, no hinting, no whole points)
            layout();
        }
        check_pixels(W_ / 72, H_ / 72, dpi);
        map_img_ = colour_map(folder_, *p_, lo_, hi_);
        const QRectF crop = this->crop(dpi);
        if (fmt_ == "png" || fmt_ == "tiff") raster(out, crop, dpi, match);
        else if (fmt_ == "pdf") vector_pdf(out, crop, dpi, match);
        else vector_svg(out, crop, dpi, match);
    }

private:
    std::string overlay_words() const {
        if (!flag(o_, "title_overlays", false)) return "";
        const bool arrows = flag(o_, "arrows", true), voids = flag(o_, "voids", true),
                   crit = raw_ ? flag(*raw_, "critical", true) : true;
        std::string out;
        if (const json::array* ws = arr(b_, "overlay_words"))
            for (const auto& w : *ws) {
                if (!w.is_array() || w.as_array().size() < 2) continue;
                const std::string k = w.as_array()[0].is_string() ? std::string(w.as_array()[0].as_string()) : "";
                const std::string t = w.as_array()[1].is_string() ? std::string(w.as_array()[1].as_string()) : "";
                const bool on = k == "arrows" ? arrows : k == "voids" ? voids : k == "critical" ? crit : true;
                if (on && !t.empty()) out += " \xC2\xB7 " + t;
            }
        return out;
    }

    // ---- the layout at the figure's size W_ x H_ (points): plt.subplots(figsize) and fig.colorbar(ax=ax)
    void layout() override {
        texts_.clear();
        xt_.clear();
        yt_.clear();
        ct_.clear();
        if (bare_) {
            ax_ = QRectF(0, 0, W_, H_);
            return;
        }
        const bool cbar = flag(o_, "colorbar", true);
        const QRectF box(0.125 * W_, (1 - 0.88) * H_, 0.775 * W_, 0.77 * H_);
        const QRectF pb1(box.left(), box.top(), box.width() * (cbar ? 0.8 : 1.0), box.height());
        const double aspect = (vext_[3] - vext_[2]) / (vext_[1] - vext_[0]);
        double w = pb1.width(), h = w * aspect;
        if (h > pb1.height()) h = pb1.height(), w = h / aspect;
        const double x0 = cbar ? pb1.right() - w : pb1.center().x() - w / 2;    // anchor (1, 0.5) with a colour bar
        ax_ = QRectF(x0, pb1.center().y() - h / 2, w, h);
        if (cbar) {
            const QRectF pbcb(box.left() + box.width() * 0.85, box.top(), box.width() * 0.15, box.height());
            double cw = pbcb.height() / 20, ch = pbcb.height();
            if (cw > pbcb.width()) cw = pbcb.width(), ch = 20 * cw;
            cax_ = QRectF(pbcb.left(), pbcb.center().y() - ch / 2, cw, ch);
            light_ = obj(*p_, "light_bar");
            if (light_) {                        // (the brightness's small one below it)
                cax_ = QRectF(pbcb.left(), pbcb.top(), cw, ch * (1 - kLightBar - kLightGap));
                low_ = QRectF(cax_.left(), cax_.top() + ch * (1 - kLightBar), cw, ch * kLightBar);
            }
        }
        if (phase_) {
            const PhaseSize size(o_);
            const double in = W_ / 7, base = H_ - kPhaseBottom * in, high = size.high * in, wide = kPhaseWide * W_, bar = kPhaseBarWide * W_;
            phase_->layout({kPhaseLeft * W_, base - high, wide, high}, {kPhaseBar * W_, base - high, bar, high}, vext_[0], vext_[1]);
            ax_ = QRectF(kPhaseLeft * W_, base - high - size.gap * in - wide * aspect, wide, wide * aspect);
            cax_ = QRectF(kPhaseBar * W_, ax_.top(), bar, ax_.height());
        }
        const bool ticks = flag(o_, "ticks", true), labels = flag(o_, "tick_labels", true);
        tl_ = ticks ? kTickLen : 0.0;
        const DMap m = dmap();
        // x ticks and their labels
        const auto xr = max_n_ticks(vext_[0], vext_[1], nbins_for(ax_.width(), fs_, true));
        const TickFmt xf = scalar_format(xr, vext_[0], vext_[1]);
        const auto& xs = xf.labels;
        double xlab_bottom = -1;
        for (size_t i = 0; i < xr.size(); i++) {
            if (!in_view(xr[i], vext_[0], vext_[1])) continue;
            const double x = m.p(xr[i], vext_[2]).x();
            xt_.push_back(x);
            if (!labels || phase_) continue;         // (the chart's serve both)
            TextItem t{xs[i], {}, 0, measure(xs[i], fs_, serif_)};
            const double top = ax_.bottom() + tl_ + kTickPad;
            t.base = QPointF(x - t.t.w / 2, top + t.t.h - t.t.d);
            xlab_bottom = std::max(xlab_bottom, top + t.t.h);
            texts_.push_back(t);
        }
        // an offset or a power of ten: right-aligned 3 points below the tick labels
        if (labels && !phase_ && !xf.offset.isEmpty())
            texts_.push_back(item_of(lay_out(xf.offset, fs_, serif_, {ax_.right(), (xlab_bottom >= 0 ? xlab_bottom : ax_.bottom()) + kOffsetPad}, 'r', 't')));
        const auto yr = max_n_ticks(vext_[2], vext_[3], nbins_for(ax_.height(), fs_, false));
        const TickFmt yf = scalar_format(yr, vext_[2], vext_[3]);
        const auto& ys = yf.labels;
        double ylab_left = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < yr.size(); i++) {
            if (!in_view(yr[i], vext_[2], vext_[3])) continue;
            const double y = m.p(vext_[0], yr[i]).y();
            yt_.push_back(y);
            if (!labels) continue;
            TextItem t{ys[i], {}, 0, measure(ys[i], fs_, serif_)};
            const double right = ax_.left() - tl_ - kTickPad;
            t.base = QPointF(right - t.t.w, y + (t.t.h - t.t.d) / 2);
            ylab_left = std::min(ylab_left, right - t.t.w);
            texts_.push_back(t);
        }
        // (the y axis's: over the axes' top left corner, 3 points up)
        std::optional<QRectF> yoff;
        if (labels && !yf.offset.isEmpty()) {
            texts_.push_back(item_of(lay_out(yf.offset, fs_, serif_, {ax_.left(), ax_.top() - kOffsetPad}, 'l', 'B')));
            yoff = texts_.back().box();
        }
        // the axis names: below the tick labels (or the axes), left of them; the labelpad 4 points
        if (const std::string xn = axis_label(o_, *p_, um_, 0); !xn.empty() && !phase_) {
            TextItem t{qs(xn), {}, 0, measure(qs(xn), fs_, serif_)};
            const double top = (xlab_bottom >= 0 ? xlab_bottom : ax_.bottom()) + kLabelPad;
            t.base = QPointF(ax_.center().x() - t.t.w / 2, top + t.t.h - t.t.d);
            texts_.push_back(t);
        }
        if (const std::string yn = axis_label(o_, *p_, um_, 1); !yn.empty()) {
            TextItem t{qs(yn), {}, 90, measure(qs(yn), fs_, serif_)};
            const double anchor = (std::isfinite(ylab_left) ? ylab_left : ax_.left()) - kLabelPad;
            t.base = QPointF(anchor - t.t.d, ax_.center().y() + t.t.w / 2);
            texts_.push_back(t);
        }
        // the title: its last line's baseline 6 points over the axes, lines broken at ' · ' to fit (fit_title)
        if (!title_.empty()) {
            std::vector<QString> lines = fit_title(qs(title_));
            if (num(o_, "width", 0) > 0 || s_ != 1.0 || flag(o_, "match_data", false)) {       // (and to the figure's own width)
                const double mid = ax_.center().x();
                std::vector<QString> all;
                for (const QString& l : lines)
                    for (const QString& w : wrapped(l, fs_, serif_, 2 * std::min(mid, W_ - mid)).split('\n')) all.push_back(w);
                lines = all;
            }
            // (matplotlib 3.11: a line's baseline sits its own ascent below the descent of the line above)
            double base = ax_.top() - kTitlePad;
            const bool multi = lines.size() > 1;
            const size_t first = texts_.size();
            QRectF tb;
            for (size_t i = lines.size(); i-- > 0;) {
                TextItem t{lines[i], {}, 0, measure(lines[i], fs_, serif_, multi)};
                t.base = QPointF(ax_.center().x() - t.t.w / 2, base);
                texts_.push_back(t);
                tb |= t.box();
                if (i > 0) base -= (t.t.h - t.t.d) + measure(lines[i - 1], fs_, serif_, multi).d;
            }
            // (_update_title_position: a title over the y axis's offset text goes up over it)
            if (yoff && meets(*yoff, tb))
                for (size_t i = first; i < texts_.size(); i++) texts_[i].base.ry() += yoff->top() - ax_.top();
        }
        // the colour bar: ticks at the right, their labels, the bar's label
        if (cbar) {
            const auto cr = bar_ticks(*p_, lo_, hi_, nbins_for(cax_.height(), fs_, false));
            const TickFmt cf = bar_format(*p_, cr, lo_, hi_);
            const auto& cs = cf.labels;
            if (!cf.offset.isEmpty())             // (the bar's: right-aligned over its top, 3 points up)
                texts_.push_back(item_of(lay_out(cf.offset, fs_, serif_, {cax_.right(), cax_.top() - kOffsetPad}, 'r', 'B')));
            const auto beside = [&](const QRectF& bar, const std::vector<double>& at, const std::vector<QString>& names, double lo, double hi,
                                    const QString& label) {
                double right = -1;
                for (size_t i = 0; i < at.size(); i++) {
                    if (!in_view(at[i], lo, hi)) continue;
                    const double y = bar.bottom() - (at[i] - lo) / (hi - lo) * bar.height();
                    ct_.push_back(y);
                    TextItem t{names[i], {}, 0, measure(names[i], fs_, serif_)};
                    t.base = QPointF(bar.right() + kTickLen + kTickPad, y + (t.t.h - t.t.d) / 2);
                    right = std::max(right, t.base.x() + t.t.w);
                    texts_.push_back(t);
                }
                if (!flag(o_, "colorbar_label", true) || label.isEmpty()) return;
                const double anchor = (right >= 0 ? right : bar.right()) + kLabelPad;
                // two bars, one above the other: a label longer than its own stops where that does, on the other's side
                const auto lines = light_ && &bar == &cax_ ? in_two(label, bar.height()) : std::vector<QString>{label};
                double wide = 0, middle = bar.center().y();
                for (const QString& line : lines) wide = std::max(wide, measure(line, fs_, serif_).w);
                if (light_ && wide > bar.height()) middle = &bar == &cax_ ? bar.bottom() - wide / 2 : bar.top() + wide / 2;
                for (size_t i = 0; i < lines.size(); i++) {
                    TextItem t{lines[i], {}, 90, measure(lines[i], fs_, serif_)};
                    t.base = QPointF(anchor + t.t.h - t.t.d + 1.2 * fs_ * double(i), middle + t.t.w / 2);
                    texts_.push_back(t);
                }
            };
            beside(cax_, cr, cs, lo_, hi_, qs(str(*p_, "bar_label")));
            if (light_) {
                std::vector<double> at;
                std::vector<QString> names;
                for (const auto& v : *arr(*light_, "ticks")) at.push_back(num(v.as_array().at(0))), names.push_back(qs(std::string(v.as_array().at(1).as_string())));
                beside(low_, at, names, 0, 1, qs(str(*light_, "label")));
            }
        }
    }
    // a colour bar's label in one line, or longer than 'room' in two: broken before what it has in brackets or its unit
    std::vector<QString> in_two(const QString& label, double room) const {
        std::vector<QString> best{label};
        double least = measure(label, fs_, serif_).w;
        if (least <= room) return best;
        for (const char* before : {" (", " ["})
            if (const auto i = label.indexOf(before); i > 0) {
                const QString a = label.left(i), b = label.mid(i + 1);
                if (const double w = std::max(measure(a, fs_, serif_).w, measure(b, fs_, serif_).w); w < least) least = w, best = {a, b};
            }
        return best;
    }
    DMap dmap() const { return DMap{vext_[0], vext_[1], vext_[2], vext_[3], ax_}; }
    // (the script breaks the title once, as the figure is made: against plt.subplots' axes at 7 inches, before the
    // colour bar and the map's aspect take their share, measured at matplotlib's 100 dpi)
    std::vector<QString> fit_title(const QString& text) const {
        const QStringList parts = text.split(QString::fromUtf8(" \xC2\xB7 "));
        if (parts.size() < 2 || text.contains('\n')) return {text};
        const double room = (phase_ ? kPhaseWide : 0.775) * 7 * 72;
        const TextDpi at(100);
        std::vector<QString> lines;
        if (measure(text, fs_, serif_).w <= room) {
            lines.push_back(text);
        } else {
            QString cur = parts[0];
            for (int i = 1; i < parts.size(); i++) {
                const QString t = cur + QString::fromUtf8(" \xC2\xB7 ") + parts[i];
                if (measure(t, fs_, serif_).w <= room) cur = t;
                else lines.push_back(cur), cur = parts[i];
            }
            lines.push_back(cur);
        }
        return lines;
    }
    // the figure's tight box (points): the axes with their ticks, every text, the colour bar
    QRectF tight() const override {
        QRectF bb = ax_;
        if (!bare_) {
            if (!xt_.empty()) bb |= QRectF(ax_.left(), ax_.bottom(), ax_.width(), tl_);
            if (!yt_.empty()) bb |= QRectF(ax_.left() - tl_, ax_.top(), tl_, ax_.height());
            if (flag(o_, "colorbar", true)) bb |= (light_ ? cax_ | low_ : cax_).adjusted(0, 0, ct_.empty() ? 0 : kTickLen, 0);
            for (const auto& t : texts_) bb |= t.box();
            if (phase_) bb |= phase_->tight();
        }
        return bb;
    }

    // ... across the part of the map shown
    std::vector<std::pair<double, const QRectF*>> across() const override {
        const double n = data_across(*p_), shown = ext_[1] > ext_[0] ? n * (vext_[1] - vext_[0]) / (ext_[1] - ext_[0]) : n;
        return {{std::max(1.0, double(std::llround(shown))), &ax_}};
    }

    OverlayOpts overlay_opts() const {
        OverlayOpts oo;
        oo.arrows = flag(o_, "arrows", true);
        oo.voids = flag(o_, "voids", true);
        oo.critical = raw_ ? flag(*raw_, "critical", true) : true;
        oo.serif = serif_;
        oo.size = 6.0 * s_;
        oo.flow_w = num(o_, "flow_width", 0.5);
        oo.flow_k = std::sqrt(std::max(ax_.width() / 72, 1e-6) * std::max(ax_.height() / 72, 1e-6)) / kFlowRefIn;
        return oo;
    }
    Scene scene() const {
        Scene s = overlay_scene(ov_, um_, dmap(), ax_, overlay_opts());
        s.over_vectors([this](QPainter& g, const QRectF&) { draw_frame(g); });
        return s;
    }

    // everything but the overlays, in points; 'map_drawn' = the map already in place
    void draw_frame(QPainter& g) const {
        if (bare_) return;
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setBrush(Qt::NoBrush);
        g.setPen(line);
        if (flag(o_, "frame", true)) snap_rect(g, ax_);
    }
    void draw_rest(QPainter& g) const {
        if (bare_) return;
        const QPen line(Qt::black, kSpineW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
        g.setPen(line);
        if (tl_ > 0) {
            for (double x : xt_) tick_mark(g, QPointF(x, ax_.bottom()), QPointF(0, tl_));
            for (double y : yt_) tick_mark(g, QPointF(ax_.left(), y), QPointF(-tl_, 0));
        }
        if (flag(o_, "colorbar", true)) {
            QImage bar(1, 256, QImage::Format_RGB888);
            const auto t = lut_of(*p_);
            for (int i = 0; i < 256; i++) std::memcpy(bar.scanLine(255 - i), t.data() + 3 * i, 3);
            g.save();
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(cax_, bar);
            g.setClipRect(cax_);
            if (ov_)
                if (const json::array* cs = arr(*ov_, "contours"))      // the contour lines' levels on the bar
                    for (const auto& cv : *cs) {
                        if (!cv.is_object()) continue;
                        const auto& c = cv.as_object();
                        const json::value* lv = c.if_contains("level");
                        if (!lv || lv->is_null()) continue;
                        const double l = num(*lv);
                        if (!(lo_ < l && l < hi_) || !any(&c, "lines")) continue;
                        const double y = cax_.bottom() - (l - lo_) / (hi_ - lo_) * cax_.height();
                        g.setPen(QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::FlatCap));
                        snap_line(g, QPointF(cax_.left(), y), QPointF(cax_.right(), y));
                    }
            g.restore();
            g.setPen(line);
            snap_rect(g, cax_);
            if (light_) {
                const std::vector<double> greys = nums(light_->at("greys"));
                QImage low(1, int(greys.size()), QImage::Format_RGB888);
                for (int i = 0; i < low.height(); i++) std::memset(low.scanLine(low.height() - 1 - i), int(std::lround(255 * std::clamp(greys[size_t(i)], 0.0, 1.0))), 3);
                g.save();
                g.setRenderHint(QPainter::SmoothPixmapTransform, false);
                g.drawImage(low_, low);
                g.restore();
                snap_rect(g, low_);
            }
            for (double y : ct_) tick_mark(g, QPointF(cax_.right(), y), QPointF(kTickLen, 0));
        }
        g.setPen(Qt::black);
        const QFont f = make_font(fs_, serif_);
        for (const auto& t : texts_) text_at(g, t.base, t.angle, t.s, f);
        if (phase_) phase_->draw(g);
    }

    // the map in the axes: the data picture's part the view shows, resampled to 'ppt' device pixels a point
    void draw_map(QPainter& g, double ppt, bool match) const {
        // the whole map's extent in points (the axes show vext_ of it)
        auto px = [&](double x) { return ax_.left() + (x - vext_[0]) / (vext_[1] - vext_[0]) * ax_.width(); };
        auto py = [&](double y) { return ax_.bottom() - (y - vext_[2]) / (vext_[3] - vext_[2]) * ax_.height(); };
        const QRectF ext(QPointF(px(ext_[0]), py(ext_[3])), QPointF(px(ext_[1]), py(ext_[2])));
        draw_axes_image(g, map_img_, ext, ax_, match || explore::named_colours(str(*p_, "cmap")) || auto_nearest(g, map_img_, ext, ppt), ppt);
    }

    void raster(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const double ppt = dpi / 72;
        const int Wp = std::max(1, int(crop.width() / 72 * dpi)), Hp = std::max(1, int(crop.height() / 72 * dpi));
        const bool transparent = flag(o_, "transparent", false);
        QImage img(Wp, Hp, transparent ? QImage::Format_ARGB32_Premultiplied : QImage::Format_RGB32);
        img.fill(transparent ? QColor(Qt::transparent) : QColor(Qt::white));
        img.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
        img.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
        // point (x, y) -> pixel ((x - crop.left) ppt, Hp + (y - crop.bottom) ppt): the crop's bottom-left corner kept
        const QPointF origin(-crop.left() * ppt, Hp - crop.bottom() * ppt);
        const Scene sc = scene();
        QRect where;
        const QImage layer = overlay_picture(sc, ax_, ppt, origin, where);
        {
            QPainter g(&img);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            g.translate(origin);
            g.scale(ppt, ppt);
            draw_map(g, ppt, match);
            draw_frame(g);
            g.resetTransform();
            g.drawImage(where.topLeft(), layer);
            g.translate(origin);
            g.scale(ppt, ppt);
            draw_rest(g);
        }
        write_raster(img, out, fmt_, dpi);
    }

    void vector_pdf(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const Scene sc = scene();
        // the flow lines (see-through: Qt's PDF writer would outline every one) as a picture at the figure's dpi
        const double ppt = dpi / 72;
        QRect where;
        QImage flow;
        if (sc.see_through) flow = overlay_picture(sc, ax_, ppt, QPointF(-ax_.left() * ppt, -ax_.top() * ppt), where, true, true);
        write_pdf(out, crop.size(), [&](QPainter& g) {
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::LosslessImageRendering);
            g.translate(-crop.left(), -crop.top());
            if (flag(o_, "transparent", false) == false) g.fillRect(crop, Qt::white);
            draw_map(g, ppt, match);
            draw_frame(g);
            g.save();
            g.setClipRect(ax_);
            if (flow.isNull()) {
                sc.draw(g, ax_);
            } else {
                Scene first = sc;                      // the overlays below the flow lines, the picture, the rest
                first.layers.resize(sc.flow_at);
                first.flow_lines.clear();
                first.draw(g, ax_);
                g.drawImage(ax_, flow);
                for (size_t i = sc.flow_at; i < sc.layers.size(); i++) sc.layers[i](g, ax_);
            }
            g.restore();
            draw_rest(g);
        });
    }

    void vector_svg(const std::string& out, const QRectF& crop, double dpi, bool match) {
        const Scene sc = scene();
        write_svg(out, crop.size(), [&](QPainter& g) {
            g.setRenderHint(QPainter::Antialiasing);
            g.translate(-crop.left(), -crop.top());
            if (!flag(o_, "transparent", false)) g.fillRect(crop, Qt::white);
            draw_map(g, dpi / 72, match);
            draw_frame(g);
            g.save();
            g.setClipRect(ax_);
            sc.draw(g, ax_);
            g.restore();
            draw_rest(g);
        });
    }

    const json::object* p_ = nullptr;
    const json::object* ov_ = nullptr;
    const json::object* raw_ = nullptr;
    UnitMap um_;
    std::array<double, 4> ext_{}, vext_{};
    double lo_ = 0, hi_ = 1, fs_ = 10, tl_ = kTickLen;
    QRectF ax_, cax_, low_;                      // the axes, the colour bar, the brightness's below it
    const json::object* light_ = nullptr;
    std::vector<TextItem> texts_;
    std::vector<double> xt_, yt_, ct_;
    QImage map_img_;
    std::optional<PhasePanel> phase_;          // the chart under it
};

}  // namespace

std::string map_figure(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                       const std::string& out) {
    MapFigure m(folder, b, opts, fmt);
    m.save(out);
    return m.note();
}

std::string full_pixels(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt,
                        const std::string& out) {
    const std::string note = b.contains("phase") ? kMapAlone : "";
    const bool vec = fmt == "pdf" || fmt == "svg";
    const json::array* ps = arr(b, "panels");
    if (!ps || ps->empty() || !(*ps)[0].is_object()) throw std::runtime_error("the figure has no map");
    const json::object& p = (*ps)[0].as_object();
    const Npy rgb = read_npy((fs::path(folder) / str(p, "rgb")).string());
    if (rgb.descr == "<f8" || rgb.shape.size() != 3 || rgb.shape[2] != 3) throw std::runtime_error("colours of another kind");
    int ih = int(rgb.shape[0]), iw = int(rgb.shape[1]);
    QImage img(reinterpret_cast<const uchar*>(rgb.data.data()), iw, ih, iw * 3, QImage::Format_RGB888);
    auto e = nums(p.at("ext"));
    if (e.size() < 4) throw std::runtime_error("the map has no extent");
    std::array<double, 4> ext{e[0], e[1], e[2], e[3]};
    if (const json::array* a = arr(p, "rgb_ext"); a && a->size() >= 4) {      // (a picture of the part shown alone)
        const auto f = nums(*a);
        ext = {f[0], f[1], f[2], f[3]};
    } else if (const json::array* v = arr(b, "view"); v && v->size() >= 4) {
        const auto f = nums(*v);
        if (!(f[0] == 0 && f[1] == 0 && f[2] == 1 && f[3] == 1)) {
            const int c0 = int(std::floor(f[0] * iw + 1e-9)), r0 = int(std::floor(f[1] * ih + 1e-9));
            const int c1 = int(std::ceil(f[2] * iw - 1e-9)), r1 = int(std::ceil(f[3] * ih - 1e-9));
            const auto [x0, x1, y0, y1] = ext;
            ext = {x0 + double(c0) / iw * (x1 - x0), x0 + double(c1) / iw * (x1 - x0), y1 - double(r1) / ih * (y1 - y0),
                   y1 - double(r0) / ih * (y1 - y0)};
            img = img.copy(c0, r0, c1 - c0, r1 - r0);
            iw = img.width();
            ih = img.height();
        }
    }
    img = img.copy();                                                  // (owns its pixels)
    const json::object* raw = obj(b, "options");
    const json::object* ov = obj(p, "overlay");
    const bool arrows = flag(opts, "arrows", true), voids = flag(opts, "voids", true),
               crit = raw ? flag(*raw, "critical", true) : true;
    const bool need = ov && (any(ov, "vectors") || any(ov, "contours") || any(ov, "marks") || (arrows && (any(ov, "arrows") || any(ov, "flow"))) ||
                             (voids && any(ov, "voids")) || (crit && any(ov, "critical")));
    if (need) {
        const double ppt = kFullDpi / 72;
        const QRectF axes(0, 0, iw / ppt, ih / ppt);
        OverlayOpts oo;
        oo.arrows = arrows;
        oo.voids = voids;
        oo.critical = crit;
        oo.serif = flag(opts, "serif", false);
        oo.size = 6.0;
        oo.flow_w = num(opts, "flow_width", 0.5);
        oo.flow_k = std::sqrt(std::max(iw / kFullDpi, 1e-6) * std::max(ih / kFullDpi, 1e-6)) / kFlowRefIn;
        oo.key_k = std::max(1.0, oo.flow_k);
        const Scene sc = overlay_scene(ov, UnitMap{}, DMap{ext[0], ext[1], ext[2], ext[3], axes}, axes, oo);
        if (vec) {
            pixels_vector(img, fmt, out, [&](QPainter& g, const QRectF&, bool pdf) {
                g.save();
                g.setClipRect(axes);
                if (pdf && sc.see_through) {   // (see-through lines: Qt's PDF writer would outline each one)
                    QRect where;
                    const QImage flow = overlay_picture(sc, axes, ppt, QPointF(0, 0), where, true, true);
                    Scene first = sc;
                    first.layers.resize(sc.flow_at);
                    first.flow_lines.clear();
                    first.draw(g, axes);
                    g.drawImage(axes, flow);
                    for (size_t i = sc.flow_at; i < sc.layers.size(); i++) sc.layers[i](g, axes);
                } else {
                    sc.draw(g, axes);
                }
                g.restore();
            });
            return note;
        }
        QRect where;
        const QImage layer = overlay_picture(sc, axes, ppt, QPointF(0, 0), where);
        img = img.convertToFormat(QImage::Format_RGB32);
        QPainter g(&img);
        g.drawImage(where.topLeft(), layer);
    }
    if (vec) pixels_vector(img, fmt, out, nullptr);
    else write_raster(img, out, fmt, kFullDpi);
    return note;
}

}  // namespace lamina::app::save::drawing
