// Many antialiased strokes at once: contour lines, flow lines, particle paths.
//
// QPainter fills a stroke's outline with a rasterizer that keeps the cells an outline crosses in a sorted list per pixel
// row, in a pool of 8 kB that it halves and restarts from when it runs out: an outline of 10^5 to 10^6 segments is walked
// tens of times (a crowded map's contours took it seconds). fill_strokes makes the same pixels (checked by lamina-app
// --stroke-check), but for the dashes of a line that leaves the picture: Qt starts its dash pattern afresh where such a line
// comes back in (so a picture drawn in bands had other dashes in each band), and here a line keeps one pattern from its
// start to its end, the one Qt draws on a canvas that holds the whole line. Qt's own stroker outlines the lines,
// and the outlines' signed areas are summed straight into one cell per pixel, each segment once. The coverage
// of a pixel is a sum of whole numbers over the segments, so neither their order nor the thread that adds them changes
// a pixel; the arithmetic is that of Qt's rasterizer (FreeType's "smooth" one: 1/256 of a pixel, 256 levels).
#pragma once

#include <cstdint>
#include <vector>

#include <QImage>
#include <QPen>
#include <QPointF>
#include <QRect>
#include <QTransform>

namespace lamina::app {

// the lines of one pen, filled as one outline (a pixel two of them cross is painted once), as QPainter::drawPath does;
// 'each': every line on its own, one after the other, as drawPath of each line does; 'open': a line that ends where it
// begins gets its two caps and no join there, as drawPolyline has it
struct StrokeSet {
    QPen pen;
    bool each = false, open = false;
    std::vector<QPointF> pts;            // every line's points, one line after the other (logical coordinates)
    std::vector<size_t> ends;            // where each line ends in pts; a line whose last point is its first is closed
    void end_line() {
        if (ends.empty() ? !pts.empty() : pts.size() > ends.back()) ends.push_back(pts.size());
    }
};

// the pixels that QPainter::setClipRect(r) leaves open under this transform (scale and shift): both corners are mapped and
// rounded, so an edge on half a device pixel falls as the painter has it
QRect painter_clip(const QTransform& to_device, const QRectF& r);

// true when fill_strokes makes QPainter's pixels: a picture of 32 bits (premultiplied or without alpha), a plain colour,
// a pen of more than a device pixel (Qt draws thinner ones another way; 'thin': the caller wants those filled as their
// outlines too, as fillPath of QPainterPathStroker's stroke does), no rotation
bool fills_strokes(const QImage& img, const QTransform& to_device, const QPen& pen, bool thin = false);

// the sets drawn on 'img' in their order, inside 'clip' (device pixels), on 'threads' threads (0: all of the cores).
// 'at': the device pixel that the image's first one is (an image of a part of the canvas gets that part's pixels)
void fill_strokes(QImage& img, const QTransform& to_device, const QRect& clip, const std::vector<StrokeSet>& sets,
                  int threads = 0, QPoint at = {});

// lamina-app --stroke-check N (tests/py_lamina_strokes_test.py): N pictures of random lines drawn by QPainter and by
// fill_strokes, and N clip rectangles by both; prints how many differ, in how many pixels and by how much (of 255) at most
int stroke_check(int pictures);

}  // namespace lamina::app
