// The Explore tab's drawing widgets (tests/reference/gui/explore_canvas.py, reviewed): MapCanvas, the map -- an RGB picture
// scaled to fit, shrunk by area where it is larger than the screen (reviewed choice 22: no moire), with its axes, scale
// bar, contour lines (styles, labels), arrows with their key, and a view zoom (wheel, pinch) and pan (drag);
// ColorBar, the colour scale with its round ticks, the contour levels marked on it and the "no value" grey's key.
#pragma once
#include <QImage>
#include <QPainterPath>
#include <QPolygonF>
#include <QRgb>
#include <QWidget>

#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lamina::app {

struct ContourLayer {                      // one level's lines in IMAGE pixels
    QColor colour;
    double width_pt = 0.6;
    bool dashed = false;
    QPainterPath path;
};
struct ContourLabel {
    double x, y, angle;                    // image pixels, degrees
    QString text;
    QColor colour;
    double level = std::numeric_limits<double>::quiet_NaN();   // the level in the bar's units (log10 on a log map)
};
struct ArrowLayer {                        // explore::Arrows in image cells, the key
    std::vector<double> x, y, dx, dy;
    double spacing = 0;
    double key_speed = 0, key_length = 0;  // a round speed and its length in spacings (0: no key)
    QString unit;                          // the field's
    double length = 0.9;                   // a unit vector: this many spacings
    // a map of vectors (vector_arrows.h): filled arrows, each in its own colour; else white ones with dark edges
    bool painted = false;
    std::vector<QRgb> colours;
    QRectF clip = {};                      // drawn inside this part of the picture only (a grid panel's tile; null: all)
};
// the filled arrows' outlines for a picture's pixel of sx x sy: the k-th's, its middle at 'at'
QPolygonF painted_arrow(const ArrowLayer& a, size_t k, const QPointF& at, double sx);
struct VoidLayer {                         // explore::void_overlay + the field's extrema, in IMAGE pixels
    struct Ring {
        double x, y, rx, ry, angle;        // angle (degrees) turns an ellipsoid's section
        bool dashed;
        QRectF clip = {};                  // drawn inside this part of the picture only (a grid panel's tile; null: all)
        bool operator==(const Ring&) const = default;
    };
    struct Dot {
        double x, y;
        bool own;                          // on its own layer: filled
        QRectF clip = {};
        bool operator==(const Dot&) const = default;
    };
    std::vector<Ring> outlines;            // white over a dark edge
    std::vector<Dot> marks;                // the voids' centres
    std::vector<Ring> regions;             // the field's single-stream regions: dotted amber
    std::vector<Dot> points;               // the field's maxima: amber crosses
};
struct VoidMark {                          // the void chosen: its outlines thicker and its number, on the screen only
    std::vector<VoidLayer::Ring> outlines;
    std::vector<VoidLayer::Dot> marks;     // its centres
    QString text;
    bool operator==(const VoidMark&) const = default;
};
struct CritLayer {                         // the shown field's critical points, in IMAGE pixels
    struct Point {
        double x, y;
        int kind;                          // 0 minimum (circle), 1 1-saddle (cross), 2 2-saddle (triangle), 3 maximum (+)
        bool own;                          // on this slice's own layer: large and thick
        int64_t row;
    };
    std::vector<Point> points;
};
inline const std::array<std::array<int, 3>, 4> kCritColour{{{80, 150, 255}, {60, 200, 110}, {200, 110, 255},
                                                            {255, 90, 80}}};
struct FlowLayer {                         // explore_flow's lines, in FRACTIONS of the picture (y down)
    struct Group {                         // the pieces of one opacity and colour
        double alpha;
        QColor colour;                     // white, or the line's colour there
        std::vector<QLineF> segs;
    };
    std::vector<Group> groups;
    std::vector<std::array<double, 5>> heads;   // fx, fy, dfx, dfy, the line's length (fraction of the width)
    std::vector<QPointF> dots;             // a streakline's release point
    // the colour's key (top-right; empty label: none): the colour map's 256 RGB entries and the ends' texts
    QString key_label, key_lo, key_hi;
    std::array<uint8_t, 768> key_lut{};
};
struct Axes {                              // what the picture's two directions are
    QString x_name, y_name, unit;          // e.g. 'x', 'y', 'Mpc'
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1; // the picture's edges in those units (y0 at the bottom)
    bool none = false;                     // tiles of several frames (the figure grid): no axes, no scale bar
    double aspect = 1;                     // a pixel's height over its width on screen (a stack's cut: choice 38)
};
// the canvas's size and view, as a map worker sees it when the map is asked for: the worker shrinks the picture and
// strokes the contour layer for it, and the canvas uses them when it still has that size and view (else makes its own)
struct CanvasGeom {
    QSize size;                            // the widget (logical pixels; empty: none)
    double dpr = 1;                        // device pixels per logical pixel
    double pt = 1;                         // logical pixels per point (logicalDpiY / 72)
    std::array<double, 4> view{0, 0, 1, 1};
};
struct CanvasLayout {                      // where a w x h picture goes on a canvas of that geometry
    QRectF t;                              // the shown part's place (logical pixels)
    QRect src;                             // the shown part (picture pixels)
    QRectF f;                              // where the whole picture would lie
    QSize px;                              // the shown part's size on screen (device pixels)
};
CanvasLayout canvas_layout(const CanvasGeom& g, int w, int h, double aspect);
// the contour layer of these levels for a canvas of that geometry (its own picture of size * dpr device pixels), as
// MapCanvas strokes it: drawn in tiles on several threads, the same pixels as one drawPath per level
struct ContourKey {
    QSize dev;                             // the layer's device pixels
    double dpr = 0, pt = 0;
    QRectF t, f;
    int w = 0, h = 0;
    bool operator==(const ContourKey& o) const {
        return dev == o.dev && dpr == o.dpr && pt == o.pt && t == o.t && f == o.f && w == o.w && h == o.h;
    }
};
ContourKey contour_key(const CanvasGeom& g, int w, int h, double aspect);
// 'part': only these device pixels of the layer (null: all of it), the same as the whole layer has there
QImage stroke_contours(const std::vector<ContourLayer>& layers, const ContourKey& key, int threads = 0,
                       const QRect& part = {});
QImage stroke_arrows(const ArrowLayer& arrows, const ContourKey& key);      // the layer of the arrows, their key aside
QImage stroke_arrows(const std::vector<ArrowLayer>& painted, const ContourKey& key);
QImage clear_layer(QSize size);            // a layer without a stroke
// the shown part of an RGB picture shrunk by area to the screen's pixels (null: no shrinking needed)
QImage shrink_shown(const uint8_t* rgb, int w, int h, const QRect& src, QSize size);
struct CanvasPrep {                        // made by the map worker for the canvas
    QImage scaled;                         // the shown part shrunk (null: none)
    QRect src;
    QSize size;
    QImage contours;                       // the contour layer (null: none)
    ContourKey key;
    QImage arrows;                         // the arrows' layer (null: none)
    ContourKey arrows_key;
};

struct PanelLabel {                        // a figure grid panel's text, inside its tile's top-left corner (IMAGE px)
    double x, y;
    QString text;
    double w = 0, h = 0;                   // the tile's size
    // the panel's own colour bar, small, in the tile's bottom-left corner (no colour map: none)
    std::string cmap;
    double lo = 0, hi = 1;
    bool log = false;
    QString unit;
};

// a trackpad's two-finger scroll, which moves the picture; false: a mouse wheel, or a scroll with Ctrl, which zooms it
bool two_finger_scroll(const QWheelEvent& e);

class MapCanvas : public QWidget {
public:
    static constexpr int kMinViewPx = 8;                // the view zoom shows at least this many picture pixels
    explicit MapCanvas(QWidget* parent = nullptr);
    ~MapCanvas() override;
    // the picture: w x h RGB, rows top to bottom (x along the plane's first remaining axis, y its second, upward)
    // keep_view: the view zoom stays (as fractions of the picture) when the size is the same, or with any_size at all
    void set_image(std::vector<uint8_t> rgb, int w, int h, const Axes& axes, bool keep_view = true,
                   bool any_size = false);
    void clear(const QString& message = QString());
    void set_contours(std::vector<ContourLayer> layers, std::vector<ContourLabel> labels);
    // what a map worker made for this canvas (used where it matches the canvas's size and view)
    void set_prepared(const CanvasPrep& prep);
    // the contour layer for the canvas as it is, now (a picture of the window; else a thread strokes many lines again
    // when the canvas's size or view changes, the layer as it was shown stretched meanwhile)
    void finish_strokes();
    CanvasGeom geom() const;
    void set_arrows(std::optional<ArrowLayer> arrows, const CanvasPrep& prep = {});
    void set_panel_vectors(std::vector<ArrowLayer> panels, const CanvasPrep& prep = {});     // a figure grid's painted arrows
    // the arrows of a map of vectors: 'of' makes them for a part of the picture (view()'s fractions), 'made' those of
    // the part 'view'
    void set_vectors(std::function<ArrowLayer(const std::array<double, 4>&)> of, ArrowLayer made,
                     const std::array<double, 4>& view, const CanvasPrep& prep = {});
    void set_voids(std::optional<VoidLayer> voids);
    void set_void_mark(std::optional<VoidMark> mark);   // (drawn while there are voids)
    QImage picture();                                   // the canvas as an image to save: without the void's mark
    void set_critical(std::optional<CritLayer> crit);
    // the flow lines (fractions of the map's frame; 'own': of the picture itself -- a zoom's lines seeded over it)
    void set_flow(std::optional<FlowLayer> flow, bool own = false);
    bool flow_own_frame() const { return flow_own_; }
    void set_panel_labels(std::vector<PanelLabel> labels);
    // the figure grid's nested zoom: its squares and the lines to the panels that show them (image pixels, y down)
    // 'tiles' (x0, y0, w, h): the panels a square can be dragged on (a drag there is a square inside its panel)
    void set_links(std::vector<std::array<double, 4>> rects, std::vector<std::array<double, 4>> lines,
                   std::vector<std::array<int, 4>> tiles);
    bool has_flow() const { return flow_.has_value(); }
    // what is drawn (a saved figure's overlays)
    const std::vector<uint8_t>& rgb() const { return rgb_; }
    const std::vector<ContourLayer>& contour_layers() const { return contours_; }
    const std::vector<ContourLabel>& contour_labels() const { return labels_; }
    const std::vector<ArrowLayer>& panel_vectors() const { return panel_vectors_; }
    const std::optional<ArrowLayer>& arrow_layer() const { return const_cast<MapCanvas*>(this)->follow_vectors(), arrows_; }
    const std::optional<VoidLayer>& void_layer() const { return voids_; }
    const std::optional<VoidMark>& void_mark() const { return void_mark_; }
    const std::optional<CritLayer>& crit_layer() const { return crit_; }
    const std::optional<FlowLayer>& flow_layer() const { return flow_; }
    bool has_image() const { return w_ > 0; }
    int image_width() const { return w_; }
    int image_height() const { return h_; }
    // the target size the map is drawn at (device pixels): the contour tracer's resolution
    QSize target_pixels() const;

    void zoom_by(double factor, std::optional<QPointF> about = std::nullopt);
    void reset_view();
    void zoom_to(double x0, double y0, double x1, double y1);      // the view on a rectangle of the picture (image pixels)
    void set_view(std::array<double, 4> v);             // ... as fractions of the picture, from its top left
    bool view_zoomed() const { return view_ != std::array<double, 4>{0, 0, 1, 1}; }
    // the overlays (voids, critical points, flow lines) were made for another picture of w x h pixels that lies at
    // 'frame' in this one's pixels (a zoom's region shows part of the map; nullopt: the same picture)
    void set_overlay_frame(std::optional<QRectF> frame, int w = 0, int h = 0);
    // a rectangle dragged with the left button (image pixels: x0, y0, x1, y1 from the top-left); unset: the drag pans
    std::function<void(double, double, double, double)> on_rect;
    std::function<void(int, int)> on_hover;            // image pixel under the mouse (-1, -1: off the map)
    std::function<void(int, int)> on_click;
    std::function<void(double, double)> on_click_at;   // the click in image coordinates (not rounded to a pixel)
    std::function<void()> on_view_changed;             // the view zoom or pan moved
    std::function<void()> on_double;                   // a double click (unset: the whole picture)
    // where the shown picture was drawn (canvas coordinates), told on every paint: the colour bar keeps to its width
    std::function<void(const QRectF&)> on_target;
    // the height that shows the picture at the canvas's whole width (no more is of use; at least the minimum height)
    int fit_height() const;

    // the part shown, as fractions of the picture (x0, y0, x1, y1 from the top-left)
    std::array<double, 4> view() const { return view_; }

protected:
    void paintEvent(QPaintEvent*) override;
    void resizeEvent(QResizeEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void mousePressEvent(QMouseEvent*) override;
    void mouseReleaseEvent(QMouseEvent*) override;
    void mouseDoubleClickEvent(QMouseEvent*) override;
    void leaveEvent(QEvent*) override;
    void wheelEvent(QWheelEvent*) override;
    bool event(QEvent*) override;

private:
    QRectF target() const;                              // where the shown part of the picture goes
    QRect source() const;                               // the shown part, in picture pixels
    QRectF full(const QRectF& t) const;                 // where the WHOLE picture would lie
    QRectF ofull(const QRectF& t) const;                // ... the overlays' picture (the overlay frame)
    int ow() const;                                     // the overlays' picture's width in its pixels
    std::optional<QPoint> pixel(const QPointF& pos) const;
    const QImage& scaled_image(const QRect& src, QSize size);
    void draw_axes(QPainter& p, const QRectF& t);
    void draw_contours(QPainter& p, const QRectF& t);
    void draw_arrows(QPainter& p, const QRectF& t);
    void draw_arrow_key(QPainter& p, const QRectF& t);
    void draw_voids(QPainter& p, const QRectF& t);
    void draw_void_mark(QPainter& p, const QRectF& t);
    void draw_critical(QPainter& p, const QRectF& t);
    void draw_flow(QPainter& p, const QRectF& t);
    void draw_flow_now(QPainter& p, const QRectF& t, const QRectF& band);   // (the lines crossing 'band' only)
    void draw_panel_labels(QPainter& p, const QRectF& t);
    void draw_panel_bar(QPainter& p, const PanelLabel& l, const QRectF& tile, double under) const;
    void draw_links(QPainter& p, const QRectF& t);
    std::optional<QRectF> band_rect(const QPointF& pos) const;   // the rectangle dragged out to 'pos' (view coords)
    ContourKey stroke_key() const;                      // the contour layer's for the canvas as it is
    void follow_vectors();                              // a map of vectors: its arrows for the part shown now

    std::vector<uint8_t> rgb_;
    int w_ = 0, h_ = 0;
    QImage image_;                                      // the picture (RGB888 over rgb_)
    QImage scaled_;                                     // its area-shrunk copy for the current view and size
    QRect scaled_src_;
    QSize scaled_size_;
    Axes axes_;
    QString message_;
    std::vector<ContourLayer> contours_;
    std::vector<ContourLabel> labels_;
    QImage contour_layer_;                              // contours_ stroked for contour_key_
    ContourKey contour_key_;
    struct Stroker;                                     // the thread that strokes them again
    std::unique_ptr<Stroker> stroker_;
    size_t contour_points_ = 0;
    std::optional<ArrowLayer> arrows_;
    std::vector<ArrowLayer> panel_vectors_;
    std::function<ArrowLayer(const std::array<double, 4>&)> vectors_;     // ... of a map of vectors
    std::array<double, 4> vectors_view_{0, 0, 1, 1};                      // ... the part arrows_ was made for
    QImage arrow_pic_;                       // the arrows drawn for arrow_key_ (null: not yet)
    ContourKey arrow_key_;
    std::optional<VoidLayer> voids_;
    std::optional<VoidMark> void_mark_;
    bool no_mark_ = false;                              // (picture())
    std::optional<CritLayer> crit_;
    std::optional<FlowLayer> flow_;
    bool flow_own_ = false;
    // the flow lines as last drawn (a repaint with the same lines, map rectangle and size blits them)
    QImage flow_pic_;
    uint64_t flow_gen_ = 0, flow_pic_gen_ = ~uint64_t(0);
    QRectF flow_pic_t_, flow_pic_f_;
    std::vector<PanelLabel> panel_labels_;
    std::vector<std::array<double, 4>> link_rects_, link_lines_;
    std::vector<std::array<int, 4>> drag_tiles_;
    std::array<double, 4> view_{0, 0, 1, 1};
    std::optional<QPointF> drag_from_, pan_from_, band_from_, band_to_;
    std::optional<QRectF> overlay_frame_;
    int ow_ = 0, oh_ = 0;
    std::array<double, 4> drag_view_{0, 0, 1, 1};
};

class ColorBar : public QWidget {
public:
    explicit ColorBar(QWidget* parent = nullptr);
    // the colour map, the range in the bar's units (log10 on a log map), the quantity's label
    void set(const std::string& cmap, double lo, double hi, const QString& label, bool log,
             int64_t nodata_cells, std::vector<std::pair<double, QColor>> level_marks = {});
    void set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log);   // ... of these colours
    void clear();
    void show_label(bool on) { label_on_ = on, update(); }        // (off: a saved picture's bar without it)
    std::optional<std::pair<double, double>> range() const {      // ... as it stands on the bar
        return shown_ ? std::optional(std::pair(lo_, hi_)) : std::nullopt;
    }
    bool log() const { return log_; }
    // the bar's ends in this widget's coordinates (the map's left and right edge below it); left > right: the
    // widget's own margins
    void set_span(double left, double right);
    QSize sizeHint() const override { return {400, 58}; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    std::array<uint8_t, 768> lut_{};
    std::vector<std::string> names_;                 // of the values 0, 1, … (ex::named_colours)
    double lo_ = 0, hi_ = 1;
    QString label_;
    bool log_ = false, shown_ = false, label_on_ = true;
    int64_t nodata_ = 0;
    std::vector<std::pair<double, QColor>> marks_;
    double span_l_ = 1, span_r_ = 0;
};

}  // namespace lamina::app
