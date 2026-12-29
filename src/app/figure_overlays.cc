#include "figure_overlays.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>

#include <QBrush>
#include <QColor>
#include <QFont>
#include <QPaintEngine>
#include <QPainterPath>
#include <QPen>
#include <QPolygonF>
#include <QRgb>
#include <QString>
#include <QTransform>

#include "../analysis/base/json_get.h"
#include "figure_strokes.h"
#include "figure_text.h"
#include "quiver.h"
#include "text.h"
#include "../env_knobs.h"

namespace lamina::app::save::drawing {

namespace json = boost::json;

namespace {

// an ellipse in axes of unequal scale
std::array<double, 3> scale_ellipse(double rx, double ry, double angle, double k0, double k1) {
    if (std::abs(k0 - k1) <= 1e-12 * std::max({std::abs(k0), std::abs(k1), 1e-300})) return {rx * k0, ry * k0, angle};
    const double t = angle * M_PI / 180.0, c = std::cos(t), s = std::sin(t);
    // M = D R diag(rx^2, ry^2) R^T D
    const double a = rx * rx, b = ry * ry;
    const double m00 = k0 * k0 * (c * c * a + s * s * b), m11 = k1 * k1 * (s * s * a + c * c * b),
                 m01 = k0 * k1 * (c * s * a - s * c * b);
    const double tr = m00 + m11, det = m00 * m11 - m01 * m01, disc = std::sqrt(std::max(tr * tr / 4 - det, 0.0));
    const double w1 = tr / 2 + disc, w0 = tr / 2 - disc;
    double vx, vy;                                                   // the eigenvector of w1
    if (std::abs(m01) > 1e-300) vx = w1 - m11, vy = m01;
    else if (m00 >= m11) vx = 1, vy = 0;
    else vx = 0, vy = 1;
    return {std::sqrt(std::max(w1, 0.0)), std::sqrt(std::max(w0, 0.0)), std::atan2(vy, vx) * 180.0 / M_PI};
}

class Overlays {
public:
    Overlays(const json::object* ov, const UnitMap& um, const DMap& m, const QRectF& axes, const OverlayOpts& o)
        : ov_(ov), um_(um), m_(m), axes_(axes), o_(o) {}

    Scene build() {
        Scene s;
        if (!ov_) return s;
        vectors(s);
        s.vectors = s.layers.size();
        contours(s);
        labels(s);
        if (o_.arrows) {
            const json::object* f = obj(*ov_, "flow");
            flow_geometry(f);
            s.flow_at = s.layers.size();          // (edges, then the velocity arrows, then the lines: their z-orders)
            arrows(s, f);
            flow_rest(s, f);
        } else {
            s.flow_at = s.layers.size();
        }
        marks(s);
        if (o_.voids) voids(s);
        if (o_.critical) critical(s);
        if (o_.arrows) flow_key(s, obj(*ov_, "flow"));
        mark_key(s);
        return s;
    }

private:
    QPointF P(double x, double y) const { return m_.p(um_.x(x), um_.y(y)); }

    // a map of vectors: filled arrows in their own colours
    void vectors(Scene& s) {
        const json::array* vs = arr(*ov_, "vectors");
        if (!vs) return;
        struct V {
            std::vector<Poly> shapes;
            std::vector<QColor> colours;
            std::optional<QRectF> clip;
        };
        for (const auto& value : *vs) {
            if (!value.is_object()) continue;
            const auto& a = value.as_object();
            const auto X = nums(a.at("x")), Y = nums(a.at("y")), U = nums(a.at("u")), V_ = nums(a.at("v")), C = nums(a.at("colours"));
            const double shaft = std::max(1e-9, num(a, "shaft") * std::abs(um_.k0 * m_.sx()));
            auto all = std::make_shared<V>();
            for (size_t i = 0; i < std::min({X.size(), Y.size(), U.size(), V_.size(), C.size()}); i++) {
                const double dx = U[i] * um_.k0 * m_.sx(), dy = -V_[i] * um_.k1 * m_.sy();
                all->shapes.push_back(poly_of(placed(arrow_poly(std::hypot(dx, dy) / shaft, 3, 5, 4.5, "middle"), P(X[i], Y[i]), dx, dy, shaft)));
                all->colours.push_back(QColor(QRgb(int64_t(C[i]))));
            }
            if (const json::array* c = arr(a, "clip"))
                if (const auto e = nums(*c); e.size() >= 4) all->clip = QRectF(P(e[0], e[3]), P(e[1], e[2])).normalized();
            s.layers.push_back([all](QPainter& g, const QRectF& clip) {
                g.save();
                if (all->clip) g.setClipRect(*all->clip, Qt::IntersectClip);
                g.setPen(Qt::NoPen);
                // (Qt writes no clipping in an SVG: the arrows themselves cut there)
                const bool cut = g.paintEngine() && g.paintEngine()->type() == QPaintEngine::SVG;
                const QRectF in = all->clip ? clip.intersected(*all->clip) : clip;
                for (size_t i = 0; i < all->shapes.size(); i++) {
                    const Poly& arrow = all->shapes[i];
                    if (!near(arrow.bb, in, cut ? 0 : 1)) continue;
                    g.setBrush(all->colours[i]);
                    g.drawPolygon(cut && !in.contains(arrow.bb) ? arrow.pts.intersected(QPolygonF(in)) : arrow.pts);
                }
                g.restore();
            });
        }
    }

    void contours(Scene& s) {
        const json::array* cs = arr(*ov_, "contours");
        if (!cs) return;
        struct C {
            QPen pen;
            std::vector<Poly> lines;
        };
        auto all = std::make_shared<std::vector<C>>();
        for (const auto& cv : *cs) {
            if (!cv.is_object()) continue;
            const auto& c = cv.as_object();
            C k;
            k.pen = QPen(colour(c.at("colour")), num(c, "width", 1.0), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
            if (flag(c, "dashed", false)) k.pen.setDashPattern(look::dashes(look::kDash));
            if (const auto* ls = arr(c, "lines"))
                for (const auto& lv : *ls) {
                    if (!lv.is_array() || lv.as_array().size() < 2) continue;
                    QPolygonF poly;
                    poly.reserve(int(lv.as_array().size()));
                    for (const auto& q : lv.as_array()) {
                        const auto xy = nums(q);
                        if (xy.size() >= 2) poly << P(xy[0], xy[1]);
                    }
                    if (poly.size() >= 2) k.lines.push_back(poly_of(std::move(poly)));
                }
            if (!k.lines.empty()) all->push_back(std::move(k));
        }
        if (all->empty()) return;
        s.layers.emplace_back([all](QPainter& g, const QRectF& clip) {
            g.setBrush(Qt::NoBrush);
            for (const auto& c : *all) {
                g.setPen(c.pen);
                const double m = c.pen.widthF() + 1;
                for (const auto& l : c.lines)
                    if (near(l.bb, clip, m)) s_polyline(g, l.pts);
            }
        }, [all](double ppt) {
            std::vector<StrokeSet> sets;
            for (const auto& c : *all) sets.push_back(strokes_of(c.pen, c.lines, ppt));
            return sets;
        });
    }

    void labels(Scene& s) {
        const json::array* ls = arr(*ov_, "labels");
        if (!ls || ls->empty()) return;
        struct L {
            QPointF base;
            double angle;
            QString text;
            QColor fill, halo;
            QRectF bb;
            QPainterPath path;            // the text at its place (its halo and its fill)
        };
        auto kept = std::make_shared<std::vector<L>>();
        // (the label's outlines at 72 dpi: a font with no device would take the platform's dpi)
        const QFont big(make_font(o_.size * 100, o_.serif), &device72());
        for (const auto& lv : *ls) {
            if (!lv.is_object()) continue;
            const auto& lb = lv.as_object();
            L l;
            l.text = qs(str(lb, "text"));
            l.fill = colour(lb.at("colour"));
            l.halo = light(l.fill) ? grey(0, 0.7) : grey(1, 0.8);
            l.angle = num(lb, "angle");
            const QPointF at = P(num(lb, "x"), num(lb, "y"));
            const TM t = measure(l.text, o_.size, o_.serif);
            // ha centre, va centre, rotated about the anchor: the baseline (h/2 - d) below the box's middle
            QTransform tr;
            tr.translate(at.x(), at.y());
            tr.rotate(-l.angle);
            l.base = tr.map(QPointF(-t.w / 2, t.h / 2 - t.d));
            l.bb = tr.mapRect(QRectF(-t.w / 2, -t.h / 2, t.w, t.h));
            // a label overlapping one kept before it is left out; a label off the axes is still
            // measured (clipped when drawn)
            if (std::any_of(kept->begin(), kept->end(), [&](const L& k) { return k.bb.intersects(l.bb); })) continue;
            QPainterPath path;
            path.addText(0, 0, big, l.text);
            QTransform pt;
            pt.translate(l.base.x(), l.base.y());
            pt.rotate(-l.angle);
            pt.scale(0.01, 0.01);
            l.path = pt.map(path);
            kept->push_back(std::move(l));
        }
        s.layers.push_back([kept](QPainter& g, const QRectF& clip) {
            for (const auto& l : *kept) {
                if (!near(l.bb, clip, 2)) continue;
                g.setBrush(Qt::NoBrush);
                g.setPen(QPen(l.halo, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
                const QPainterPath path = own(l.path);
                s_path(g, path);
                // the text as its outline too, as matplotlib draws text with a path effect (so in a PDF or an SVG the
                // labels are no text to copy or find, as in the script's)
                g.setRenderHint(QPainter::Antialiasing);
                g.fillPath(path, l.fill);
            }
        });
    }

    // the flow lines: each group's pieces, joined into runs as the screen joins them
    struct FlowGroup {
        std::vector<Poly> runs;
        QPen edge, line;
    };
    std::shared_ptr<std::vector<FlowGroup>> groups_;
    void flow_geometry(const json::object* f) {
        groups_ = std::make_shared<std::vector<FlowGroup>>();
        const json::array* gs = f ? arr(*f, "groups") : nullptr;
        if (!gs) return;
        const double w = o_.flow_w, k = o_.flow_k, bold = num(*f, "width", 1.0);      // (bold: these lines' own width, their dark edge as it is)
        for (const auto& gv : *gs) {
            if (!gv.is_object()) continue;
            const auto& gr = gv.as_object();
            const json::array* sg = arr(gr, "segs");
            if (!sg || sg->empty()) continue;
            std::vector<double> flat;
            for (const auto& q : *sg) {
                if (q.is_array())
                    for (const auto& x : q.as_array()) {
                        if (x.is_array())
                            for (const auto& y : x.as_array()) flat.push_back(num(y));
                        else flat.push_back(num(x));
                    }
                else flat.push_back(num(q));
            }
            FlowGroup G;
            QPolygonF run;
            for (size_t i = 0; i + 3 < flat.size(); i += 4) {
                const QPointF a = P(flat[i], flat[i + 1]), b = P(flat[i + 2], flat[i + 3]);
                if (!run.isEmpty() && run.back() == a) {
                    run << b;
                    continue;
                }
                if (!run.isEmpty()) G.runs.push_back(poly_of(std::move(run)));
                run = QPolygonF{a, b};
            }
            if (!run.isEmpty()) G.runs.push_back(poly_of(std::move(run)));
            const double a = num(gr, "alpha", 1.0);
            const auto c = nums(gr.at("colour"));
            const bool white = c.size() >= 3 && c[0] > 0.99 && c[1] > 0.99 && c[2] > 0.99;
            const Qt::PenJoinStyle join = Qt::RoundJoin;
            G.edge = QPen(grey(0, 0.55 * a), ((white ? 0.7 : 1.1) * bold + 0.9) * w * k, Qt::SolidLine, Qt::RoundCap, join);
            G.line = QPen(colour(gr.at("colour"), a), (white ? 0.7 : 1.1) * bold * w * k, Qt::SolidLine, Qt::RoundCap, join);
            groups_->push_back(std::move(G));
        }
    }
    static void stroke_runs(QPainter& g, const QRectF& clip, const std::vector<FlowGroup>& gs, bool edge) {
        g.setBrush(Qt::NoBrush);
        for (const auto& G : gs) {
            const QPen& pen = edge ? G.edge : G.line;
            g.setPen(pen);
            const double m = pen.widthF() + 1;
            for (const auto& r : G.runs)
                if (near(r.bb, clip, m)) {
                    if (r.pts.size() == 2) s_line(g, r.pts[0], r.pts[1]);
                    else s_polyline(g, r.pts);
                }
        }
    }

    static std::vector<StrokeSet> run_strokes(const std::vector<FlowGroup>& gs, bool edge, double ppt) {
        std::vector<StrokeSet> sets;
        for (const auto& G : gs) sets.push_back(strokes_of(edge ? G.edge : G.line, G.runs, ppt));
        return sets;
    }

    void arrows(Scene& s, const json::object* /*flow*/) {
        // the velocity arrows sit between the flow lines' edges and their colours (z-order 5)
        auto gs = groups_;
        s.see_through = !gs->empty();
        auto layer = [gs](bool edge) {
            return Layer([gs, edge](QPainter& g, const QRectF& clip) { stroke_runs(g, clip, *gs, edge); },
                         [gs, edge](double ppt) { return run_strokes(*gs, edge, ppt); });
        };
        if (!gs->empty()) s.flow_lines.push_back(layer(true));
        const json::object* a = obj(*ov_, "arrows");
        std::shared_ptr<std::vector<Poly>> quiv;
        if (a && any(a, "x")) {
            const auto X = nums(a->at("x")), Y = nums(a->at("y")), U = nums(a->at("u")), V = nums(a->at("v"));
            const double shaft = 0.003 * axes_.width();
            quiv = std::make_shared<std::vector<Poly>>();
            for (size_t i = 0; i < std::min({X.size(), Y.size(), U.size(), V.size()}); i++) {
                const double dx = U[i] * um_.k0 * m_.sx(), dy = -V[i] * um_.k1 * m_.sy();
                const double len = std::hypot(dx, dy);
                quiv->push_back(poly_of(placed(arrow_poly(len / shaft, 3, 5, 4.5, "middle"), P(X[i], Y[i]), dx, dy, shaft)));
            }
        }
        // (z 5: the arrows, then the flow lines' colours)
        if (quiv) {
            auto q = quiv;
            s.flow_lines.push_back([q](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, 0.3));
                g.setBrush(Qt::white);
                for (const auto& p : *q)
                    if (near(p.bb, clip, 1)) s_polygon(g, p.pts);
                g.setBrush(Qt::NoBrush);
            });
        }
        if (!gs->empty()) s.flow_lines.push_back(layer(false));
        // the arrows' key (quiverkey at 0.86, 0.05 of the axes, its label above; left of there where it would leave them), on a
        // dark ground: the arrows are white, a map may be too
        if (a && any(a, "x"))
            if (const json::object* key = obj(*a, "key")) {
                const double shaft = 0.003 * axes_.width();
                const double len = num(*key, "length") * um_.k0 * m_.sx();
                const QString text = qs(str(*key, "text"));
                const TM t = measure(text, o_.size, o_.serif);
                const double pad = 0.35 * o_.size, half = std::max(t.w, len) / 2 + pad;
                const QPointF at(axes_.left() + std::min(0.86 * axes_.width(), 0.98 * axes_.width() - half), axes_.bottom() - 0.05 * axes_.height());
                const QPolygonF kp = placed(arrow_poly(len / shaft, 3, 5, 4.5, "middle"), at, 1, 0, shaft);
                const QPointF base(at.x() - t.w / 2, at.y() - 7.2 - t.d);
                const QRectF ground(QPointF(at.x() - half, base.y() + t.d - t.h - pad), QPointF(at.x() + half, at.y() + 2.5 * shaft + pad));
                const QFont f = make_font(o_.size, o_.serif);
                key_layers_.push_back([kp, base, text, f, ground](QPainter& g, const QRectF&) {
                    g.setPen(Qt::NoPen);
                    g.setBrush(grey(0, 0.47));
                    g.drawRoundedRect(ground, 2, 2);
                    g.setPen(QPen(Qt::white, 0.3));
                    g.setBrush(Qt::white);
                    s_polygon(g, kp);
                    g.setBrush(Qt::NoBrush);
                    g.setPen(Qt::white);
                    text_at(g, base, 0, text, f);
                });
            }
    }
    std::vector<Layer> key_layers_;
    double key_bottom_ = 0.865;                 // of the flow lines' key, in the axes' fraction (flow_key)

    void flow_rest(Scene& s, const json::object* f) {
        for (auto& l : key_layers_) s.layers.push_back(std::move(l));    // (the arrows' key: z 6, before the heads)
        key_layers_.clear();
        if (!f) return;
        const double w = o_.flow_w, k = o_.flow_k;
        if (const json::array* hs = arr(*f, "heads"); hs && !hs->empty()) {
            auto heads = std::make_shared<std::vector<Poly>>();
            const double hw = std::sqrt(w), span = std::abs(m_.x1 - m_.x0);
            const double shaft = 0.0025 * w * axes_.width();
            for (const auto& hv : *hs) {
                const auto h = nums(hv);
                if (h.size() < 5) continue;
                const double dx0 = h[2] * um_.k0, dy0 = h[3] * um_.k1, nrm = std::hypot(dx0, dy0);
                if (!(nrm > 0)) continue;
                const double sz = std::min(0.012 * span * hw, 0.4 * h[4] * um_.k0);
                const double ux = dx0 / nrm * sz * m_.sx(), uy = -dy0 / nrm * sz * m_.sy();
                const double len = std::hypot(ux, uy);
                heads->push_back(poly_of(placed(arrow_poly(len / shaft, 4.5 / hw, 5 / hw, 4.5 / hw, "tip"),
                                                P(h[0], h[1]), ux, uy, shaft)));
            }
            const double lw = 0.3 * w * k;
            s.layers.push_back([heads, lw](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, lw, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                g.setBrush(Qt::white);
                for (const auto& p : *heads)
                    if (near(p.bb, clip, 1)) s_polygon(g, p.pts);
                g.setBrush(Qt::NoBrush);
            });
        }
        if (const json::array* ds = arr(*f, "dots"); ds && !ds->empty()) {
            auto dots = std::make_shared<std::vector<QPointF>>();
            for (const auto& dv : *ds) {
                const auto d = nums(dv);
                if (d.size() >= 2) dots->push_back(P(d[0], d[1]));
            }
            const double r = std::sqrt(5.0) * w * k / 2, lw = 0.3 * w * k;
            s.layers.push_back([dots, r, lw](QPainter& g, const QRectF& clip) {
                g.setPen(QPen(Qt::black, lw));
                g.setBrush(Qt::white);
                for (const auto& d : *dots)
                    if (near(QRectF(d.x() - r, d.y() - r, 2 * r, 2 * r), clip, 1)) s_ellipse(g, d, r, r);
                g.setBrush(Qt::NoBrush);
            });
        }
    }

    void flow_key(Scene& s, const json::object* f) {
        const json::object* key = f ? obj(*f, "key") : nullptr;
        if (!key) return;
        const QString lo = qs(str(*key, "lo")), hi = qs(str(*key, "hi")), label = qs(str(*key, "label"));
        const double sz = o_.size * o_.key_k;
        const bool serif = o_.serif;
        const TM tl = measure(lo, sz, serif), th = measure(hi, sz, serif), tt = measure(label, sz, serif);
        // a rounded box at (0.585, 0.865) of the axes, 0.385 x 0.125, black at 47 %; the colours' bar at (0.62, 0.925),
        // 0.3 x 0.025, white frame; lo and hi under its ends, the label above. Words that need more (a figure as wide as a
        // column) make the box wider and higher, its upper right corner where it is
        const QRectF& A = axes_;
        auto at = [&](double fx, double fy) { return QPointF(A.left() + fx * A.width(), A.bottom() - fy * A.height()); };
        constexpr double kRight = 0.97, kTop = 0.99, kEdge = 0.008;
        const double half = tt.w / 2 / A.width() + kEdge;
        double x1 = std::min(0.92, kRight - kEdge - th.w / 2 / A.width());
        x1 -= std::max(0.0, x1 - 0.15 + half - kRight);
        const double left = std::min({0.585, x1 - 0.15 - half, x1 - 0.3 - kEdge - tl.w / 2 / A.width()});
        const double y1 = std::min(0.95, kTop - (3 * o_.key_k + tt.h - tt.d) / A.height());
        key_bottom_ = std::min(0.865, y1 - 0.025 - (2 * o_.key_k + std::max(tl.h, th.h)) / A.height());
        const QRectF box(at(left, kTop), at(kRight, key_bottom_));
        const QRectF bar(at(x1 - 0.3, y1), at(x1, y1 - 0.025));
        QImage lut(256, 1, QImage::Format_RGB888);
        const auto L = nums(key->at("lut"));
        for (int i = 0; i < 256; i++)
            for (int c = 0; c < 3; c++)
                lut.scanLine(0)[3 * i + c] = uint8_t(size_t(3 * i + c) < L.size() ? std::clamp(L[size_t(3 * i + c)], 0.0, 255.0) : 0);
        // the ticks at the first and last colours' middles (imshow's -0.5 .. 255.5)
        const double x_lo = bar.left() + 0.5 / 256 * bar.width(), x_hi = bar.left() + 255.5 / 256 * bar.width();
        const double lab_top = bar.bottom() + 1.0 * o_.key_k;          // tick length 0, pad 1
        const QPointF b_lo(x_lo - tl.w / 2, lab_top + tl.h - tl.d), b_hi(x_hi - th.w / 2, lab_top + th.h - th.d);
        const QPointF b_t(bar.center().x() - tt.w / 2, bar.top() - 2.0 * o_.key_k); // the title 2 points above (va baseline)
        const QFont fnt = make_font(sz, serif);
        const double rr = 0.01;                                        // rounding_size in the axes' fraction
        const double rx = rr * A.width(), ry = rr * A.height();
        s.layers.push_back([=](QPainter& g, const QRectF&) {
            g.save();
            g.setClipping(false);
            g.setPen(Qt::NoPen);
            g.setBrush(grey(0, 0.47));
            g.drawRoundedRect(box, rx, ry);
            g.setBrush(Qt::NoBrush);
            g.setRenderHint(QPainter::SmoothPixmapTransform, false);
            g.drawImage(bar, lut);
            g.setPen(QPen(Qt::white, 0.5));
            snap_rect(g, bar);
            g.setPen(Qt::white);
            text_at(g, b_lo, 0, lo, fnt);
            text_at(g, b_hi, 0, hi, fnt);
            text_at(g, b_t, 0, label, fnt);
            g.restore();
        });
    }

    void voids(Scene& s) {
        const json::object* v = obj(*ov_, "voids");
        if (!v) return;
        struct R {
            QPainterPath path;
            QRectF bb;
            QColor colour;
            int style;                    // 0 solid, 1 dashed, 2 dotted
            double width = 1;             // of the usual line
        };
        auto rings = std::make_shared<std::vector<R>>();
        const QColor amber = look::amber();
        const QTransform dt = m_.t();
        for (int which = 0; which < 2; which++) {
            const json::array* rs = arr(*v, which == 0 ? "rings" : "regions");
            if (!rs) continue;
            for (const auto& rv : *rs) {
                const auto r = nums(rv);
                if (r.size() < 5) continue;
                const bool dashed = r.size() > 5 && r[5] != 0;
                const auto e = scale_ellipse(r[2], r[3], r[4], um_.k0, um_.k1);
                QPainterPath p;
                p.addEllipse(QPointF(0, 0), e[0], e[1]);
                QTransform tr;
                tr.translate(um_.x(r[0]), um_.y(r[1]));
                tr.rotate(e[2]);
                p = (tr * dt).map(p);
                rings->push_back({p, p.boundingRect(), which == 1 ? amber : QColor(r.size() > 7 && r[7] != 0 ? Qt::black : Qt::white), which == 1 ? 2 : dashed ? 1 : 0,
                                  r.size() > 6 ? r[6] : 1});
            }
        }
        struct M {
            QPointF at;
            bool own;
        };
        auto marks = std::make_shared<std::vector<M>>(), points = std::make_shared<std::vector<M>>();
        if (const json::array* ms = arr(*v, "marks"))
            for (const auto& mv : *ms) {
                const auto d = nums(mv);
                if (d.size() >= 3) marks->push_back({P(d[0], d[1]), d[2] != 0});
            }
        if (const json::array* ps = arr(*v, "points"))
            for (const auto& pv : *ps) {
                const auto d = nums(pv);
                if (d.size() >= 3) points->push_back({P(d[0], d[1]), d[2] != 0});
            }
        s.layers.push_back([rings, marks, points, amber](QPainter& g, const QRectF& clip) {
            g.setBrush(Qt::NoBrush);
            for (const auto& r : *rings) {
                if (!near(r.bb, clip, 2)) continue;
                for (int pass = 0; pass < 2; pass++) {
                    QPen pen(pass ? r.colour : grey(r.colour == QColor(Qt::black) ? 1 : 0, 0.65), 0.7 * r.width + (pass ? 0 : 0.9), Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin);
                    if (r.style == 1) pen.setDashPattern(look::dashes(look::kDash));
                    if (r.style == 2) pen.setDashPattern(look::dashes(look::kDots));
                    g.setPen(pen);
                    s_path(g, own(r.path));
                }
            }
            const QPainterPath o = marker_path('o', look::kCentrePt);
            for (const auto& m : *marks) {
                if (!near(QRectF(m.at, m.at), clip, 4)) continue;
                g.save();
                g.setBrush(m.own ? QBrush(Qt::white) : QBrush());
                g.setPen(QPen(grey(0, 0.65), 1.6));
                draw_marker(g, m.at, o, false);
                g.setPen(QPen(Qt::white, 0.7));
                draw_marker(g, m.at, o, false);
                g.restore();
            }
            for (const auto& m : *points) {
                if (!near(QRectF(m.at, m.at), clip, 6)) continue;
                const QPainterPath plus = marker_path('+', look::kExtremumPt.of(m.own));
                g.save();
                g.setBrush(Qt::NoBrush);
                g.setPen(QPen(grey(0, 0.65), 2.0, Qt::SolidLine, Qt::FlatCap));
                draw_marker(g, m.at, plus, true);
                g.setPen(QPen(amber, 0.9, Qt::SolidLine, Qt::FlatCap));
                draw_marker(g, m.at, plus, true);
                g.restore();
            }
        });
    }

    void critical(Scene& s) {
        const json::array* cs = arr(*ov_, "critical");
        if (!cs || cs->empty()) return;
        struct K {
            QPointF at;
            int kind;
            bool own;
        };
        auto pts = std::make_shared<std::vector<K>>();
        for (const auto& cv : *cs) {
            const auto c = nums(cv);
            if (c.size() >= 4) pts->push_back({P(c[0], c[1]), int(c[2]), c[3] != 0});
        }
        s.layers.push_back([pts](QPainter& g, const QRectF& clip) {
            g.setBrush(Qt::NoBrush);
            for (const auto& k : *pts) {
                if (!near(QRectF(k.at, k.at), clip, 6)) continue;
                const bool known = k.kind >= 0 && k.kind < 4;
                const QColor c = known ? look::critical(k.kind) : QColor(Qt::white);
                const char marker = known ? look::kCritical[size_t(k.kind)].marker : 'o';
                const QPainterPath p = marker_path(marker, look::kCriticalPt.of(k.own));
                const bool hv = marker == '+';
                g.save();
                g.setPen(QPen(grey(0, 0.7), k.own ? 2.2 : 1.6, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                draw_marker(g, k.at, p, hv);
                g.setPen(QPen(c, k.own ? 1.1 : 0.7, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                draw_marker(g, k.at, p, hv);
                g.restore();
            }
        });
    }

    // lines and dots over the map (MarkLayer), their widths and sizes at the map's own
    static constexpr double kMarkWidth = 0.7;
    void marks(Scene& s) {
        const json::array* ms = arr(*ov_, "marks");
        if (!ms) return;
        const double k = kMarkWidth * o_.flow_k;
        struct L {
            QPen edge, line;
            bool dark;
            std::vector<Poly> runs;
        };
        struct D {
            QColor colour;
            char shape;
            double size;
            std::vector<QPointF> at;
        };
        for (const auto& mv : *ms) {
            if (!mv.is_object()) continue;
            const auto& m = mv.as_object();
            auto lines = std::make_shared<std::vector<L>>();
            if (const auto* ls = arr(m, "lines"))
                for (const auto& lv : *ls) {
                    const auto& l = lv.as_object();
                    const double w = num(l, "width", 1.2) * k;
                    const bool dashed = flag(l, "dashed", false);
                    const Qt::PenCapStyle cap = dashed ? Qt::FlatCap : Qt::RoundCap;
                    L one{QPen(grey(0, 0.59), w + k, Qt::SolidLine, cap, Qt::RoundJoin), QPen(colour(l.at("colour")), w, Qt::SolidLine, cap, Qt::RoundJoin),
                          flag(l, "edge", true), {}};
                    if (dashed) {
                        one.line.setDashPattern(look::dashes(look::kDash));
                        one.edge.setDashPattern(look::dashes(look::kDash, w, w + k));
                    }
                    QPolygonF run;
                    const auto done = [&] {
                        if (run.size() > 1) one.runs.push_back(poly_of(std::move(run)));
                        run = QPolygonF();
                    };
                    std::array<double, 2> last{};
                    if (const auto* segs = arr(l, "segs"))
                        for (const auto& sv : *segs) {
                            const auto q = nums(sv);
                            if (q.size() < 4) continue;
                            if (run.isEmpty() || last[0] != q[0] || last[1] != q[1]) done(), run << P(q[0], q[1]);
                            run << P(q[2], q[3]);
                            last = {q[2], q[3]};
                        }
                    done();
                    lines->push_back(std::move(one));
                }
            if (!lines->empty())
                s.layers.emplace_back([lines](QPainter& g, const QRectF& clip) {
                    g.setBrush(Qt::NoBrush);
                    for (const bool edge : {true, false})
                        for (const auto& l : *lines) {
                            if (edge && !l.dark) continue;
                            g.setPen(edge ? l.edge : l.line);
                            for (const auto& r : l.runs)
                                if (near(r.bb, clip, l.edge.widthF())) s_polyline(g, r.pts);
                        }
                }, [lines](double ppt) {
                    std::vector<StrokeSet> sets;
                    for (const bool edge : {true, false})
                        for (const auto& l : *lines)
                            if (!edge || l.dark) sets.push_back(strokes_of(edge ? l.edge : l.line, l.runs, ppt));
                    return sets;
                });
            auto dots = std::make_shared<std::vector<D>>();
            if (const auto* ds = arr(m, "dots"))
                for (const auto& dv : *ds) {
                    const auto& d = dv.as_object();
                    D one{colour(d.at("colour")), (str(d, "shape") + "o")[0], num(d, "size", 5) * k, {}};
                    if (const auto* at = arr(d, "at"))
                        for (const auto& q : *at)
                            if (const auto xy = nums(q); xy.size() >= 2) one.at.push_back(P(xy[0], xy[1]));
                    dots->push_back(std::move(one));
                }
            if (!dots->empty())
                s.layers.push_back([dots, k](QPainter& g, const QRectF& clip) {
                    for (const auto& d : *dots)
                        for (const QPointF& at : d.at)
                            if (near(QRectF(at, at), clip, d.size)) mark_dot(g, at, d.shape, d.size, d.colour, k);
                });
        }
    }
    // o: filled with a white rim; x: a cross
    static void mark_dot(QPainter& g, const QPointF& at, char shape, double size, const QColor& c, double k) {
        g.save();
        const QPainterPath p = marker_path(shape == 'x' ? 'x' : 'o', size);
        if (shape == 'o') {
            g.setPen(QPen(Qt::white, 0.9 * k));
            g.setBrush(c);
            draw_marker(g, at, p, false);
        } else {
            g.setBrush(Qt::NoBrush);
            for (const QPen& pen : {QPen(grey(0, 0.67), 2.4 * k, Qt::SolidLine, Qt::RoundCap), QPen(c, 1.3 * k, Qt::SolidLine, Qt::RoundCap)}) {
                g.setPen(pen);
                draw_marker(g, at, p, false);
            }
        }
        g.restore();
    }
    // what the marks' colours are: the axes' top-right corner, under the flow lines' key
    void mark_key(Scene& s) {
        const json::array* ms = arr(*ov_, "marks");
        if (!ms) return;
        struct K {
            QColor colour;
            char shape;
            QString text;
            TM size;
            double half;                          // a line to scale: half its length
        };
        std::vector<K> key;
        double w = 0, half = 0.9 * o_.size;
        for (const auto& mv : *ms)
            if (const auto* ks = mv.is_object() ? arr(mv.as_object(), "key") : nullptr)
                for (const auto& kv : *ks) {
                    const auto& a = kv.as_array();
                    K one{colour(a[0]), (std::string(a[1].as_string()) + "-")[0], qs(std::string(a[2].as_string())), {},
                          a.size() > 3 ? 0.5 * (P(num(a[3]), 0).x() - P(0, 0).x()) : 0};
                    one.size = measure(one.text, o_.size, o_.serif);
                    w = std::max(w, one.size.w), half = std::max(half, one.half);
                    key.push_back(std::move(one));
                }
        if (key.empty()) return;
        const json::object* flow = obj(*ov_, "flow");
        const bool under = o_.arrows && flow && obj(*flow, "key");
        const double line = 1.6 * o_.size, right = axes_.right() - 0.03 * axes_.width(),
                     top = axes_.top() + (under ? 1.015 - key_bottom_ : 0.02) * axes_.height();
        w += 1.8 * o_.size + 2 * half;
        const QRectF box(right - w, top, w, line * double(key.size()) + 0.6 * o_.size);
        s.layers.push_back([key, box, line, half, size = o_.size, fnt = make_font(o_.size, o_.serif)](QPainter& g, const QRectF&) {
            g.save();
            g.setClipping(false);
            g.setPen(Qt::NoPen);
            g.setBrush(grey(0, 0.59));
            g.drawRoundedRect(box, 2, 2);
            for (size_t j = 0; j < key.size(); j++) {
                const QPointF c(box.left() + 0.7 * size + half, box.top() + 0.3 * size + line * (double(j) + 0.5));
                if (key[j].shape == '-') {
                    g.setPen(QPen(key[j].colour, 0.2 * size, Qt::SolidLine, Qt::RoundCap));
                    const double h = key[j].half > 0 ? key[j].half : 0.9 * size;
                    g.drawLine(c - QPointF(h, 0), c + QPointF(h, 0));
                } else {
                    mark_dot(g, c, key[j].shape, 0.6 * size, key[j].colour, 0.12 * size);
                }
                g.setPen(Qt::white);
                text_at(g, QPointF(box.left() + 1.3 * size + 2 * half, c.y() + 0.36 * size), 0, key[j].text, fnt);
            }
            g.restore();
        });
    }

    const json::object* ov_;
    UnitMap um_;
    DMap m_;
    QRectF axes_;
    OverlayOpts o_;
};

}  // namespace

Scene overlay_scene(const json::object* ov, const UnitMap& um, const DMap& m, const QRectF& axes, const OverlayOpts& o) {
    return Overlays(ov, um, m, axes, o).build();
}

QImage overlay_picture(const Scene& sc, const QRectF& axes, double ppt, const QPointF& origin, QRect& where,
                       bool with_flow, bool flow_only) {
    const QRectF dev(origin.x() + axes.left() * ppt, origin.y() + axes.top() * ppt, axes.width() * ppt, axes.height() * ppt);
    where = dev.toAlignedRect();
    QImage layer(where.size(), QImage::Format_ARGB32_Premultiplied);
    layer.fill(Qt::transparent);
    if (where.isEmpty()) return layer;
    const int bands = std::max(1, std::min(n_threads() * 2, where.height() / 16 + 1)), bh = (where.height() + bands - 1) / bands;
    std::vector<const Layer*> order, some;        // 'some': the layers the bands paint next
    if (flow_only)
        for (const auto& l : sc.flow_lines) order.push_back(&l);
    else order = sc.order(with_flow);
    auto paint = [&] {
        if (!some.empty()) parallel(bands, [&](int b0, int b1) {
        for (int bi = b0; bi < b1; bi++) {
            const int y0 = bi * bh, h = std::min(bh, where.height() - y0);
            if (h <= 0) continue;
            QImage band(layer.scanLine(y0), where.width(), h, layer.bytesPerLine(), QImage::Format_ARGB32_Premultiplied);
            band.setDotsPerMeterX(int(std::lround(72 / 0.0254)));
            band.setDotsPerMeterY(int(std::lround(72 / 0.0254)));
            QPainter g(&band);
            g.setRenderHint(QPainter::Antialiasing);
            g.setRenderHint(QPainter::TextAntialiasing);
            g.translate(-where.left() + origin.x(), -where.top() - y0 + origin.y());
            g.scale(ppt, ppt);
            // the band's rows in points, within the axes
            const double top_pt = (where.top() + y0 - origin.y()) / ppt, bot_pt = (where.top() + y0 + h - origin.y()) / ppt;
            const QRectF clip = QRectF(axes.left(), top_pt, axes.width(), bot_pt - top_pt).intersected(axes);
            g.setClipRect(clip);
            for (const Layer* l : some) (*l)(g, clip);
            g.end();
        }
        });
        some.clear();
    };
    QTransform to_device;
    to_device.translate(-where.left() + origin.x(), -where.top() + origin.y());
    to_device.scale(ppt, ppt);
    const QRect clip = painter_clip(to_device, axes);
    static const bool qt_strokes = Env::flag("LAMINA_QT_STROKES");        // (to compare the two)
    for (const Layer* l : order) {
        if (l->strokes && !qt_strokes) {
            const std::vector<StrokeSet> sets = l->strokes(ppt);
            if (std::all_of(sets.begin(), sets.end(), [&](const StrokeSet& s) { return fills_strokes(layer, to_device, s.pen, true); })) {
                paint();
                fill_strokes(layer, to_device, clip, sets, n_threads());
                continue;
            }
        }
        some.push_back(l);
    }
    paint();
    return layer;
}

}  // namespace lamina::app::save::drawing
