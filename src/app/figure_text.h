// The texts of a saved figure as matplotlib has them: ticks and their labels, DejaVu's widths with its kerning, a text's lines laid out
// and drawn.
#pragma once

#include <utility>
#include <vector>

#include <QColor>
#include <QFont>
#include <QImage>
#include <QPainter>
#include <QPointF>
#include <QRectF>
#include <QString>

#include "figure_io.h"

namespace lamina::app::save::drawing {

// matplotlib's MaxNLocator (nbins as AutoLocator's 'auto', steps 1 2 2.5 5 10, at least 2 ticks): every tick it
// returns, those just outside the view included (the formatter sees them all)
std::vector<double> max_n_ticks(double vmin, double vmax, int nbins);

// a tick at v between the ends a and b of its axis
bool in_view(double v, double a, double b);

// the tick space of an axis 'length_pt' long with labels of 'size_pt' (XAxis: 3 sizes a tick, YAxis: 2), as nbins
int nbins_for(double length_pt, double size_pt, bool x_axis);

// ScalarFormatter (useOffset, offset_threshold 4, powerlimits -5 6, no math text): the tick labels and the text
// beside the axis for an offset or a power of ten ('' for none)
struct TickFmt {
    std::vector<QString> labels;
    QString offset;
};

TickFmt scalar_format(const std::vector<double>& locs, double vmin, double vmax);
QFont make_font(double pt, bool serif);
void find_fonts();

// a line of text as matplotlib lays it out, in points: advance width, height and descent (at least those of "lp")
struct TM {
    double w = 0, h = 0, d = 0;
};

// the picture's pixels a point while a figure is laid out on this thread (0: none): matplotlib measures a text at the dpi it is
// drawn at (72 for a PDF or SVG), each glyph's advance a whole number of pixels (its hinting)
class TextDpi {
public:
    explicit TextDpi(double dpi);
    ~TextDpi();
    void set(double dpi);
    static double per_point();

private:
    double was_;
};

const QImage& device72();

// (multi: a line of a text of several lines, which matplotlib gives half the font's line gap above and below)
TM measure(const QString& s, double pt, bool serif, bool multi = false);

// Text._get_wrapped_text for the title, centred: its words in lines no wider than 'width' points (whole pixels)
QString wrapped(const QString& text, double pt, bool serif, double width);

// the box of a text drawn from 'base' (its baseline's start) at 'angle' degrees counter-clockwise
QRectF text_box(const QPointF& base, const TM& t, double angle);

void text_at(QPainter& g, const QPointF& base, double angle, const QString& s, const QFont& f);

struct TextItem {
    QString s;
    QPointF base;
    double angle = 0;
    TM t;
    QRectF box() const { return text_box(base, t, angle); }
};

// matplotlib's Text._get_layout: a text placed at 'at' (points, y down), its lines' baselines and its window extent.
// ha 'l' 'c' 'r' (the lines aligned the same way); va 'b' bottom, 't' top, 'c' center, 'B' baseline, 'C'
// center_baseline; 'anchor' = rotation_mode 'anchor' (else 'default'); angle in degrees counter-clockwise
struct Laid {
    std::vector<std::pair<QString, QPointF>> lines;
    QRectF box;                       // the window extent
    QRectF frame;                     // the text-aligned box (unrotated texts: a bbox patch's, before its pad)
    double angle = 0, pt = 10;
    bool serif = false;
};

Laid lay_out(const QString& text, double pt, bool serif, const QPointF& at, char ha, char va, double angle = 0,
             bool anchor = false);

void draw_laid(QPainter& g, const Laid& L, const QColor& colour = Qt::black);

// a one-line laid-out text as the map figure keeps its texts
TextItem item_of(const Laid& L);

// Bbox.intersection is not None: the boxes overlap or touch
bool meets(const QRectF& a, const QRectF& b);

}  // namespace lamina::app::save::drawing
