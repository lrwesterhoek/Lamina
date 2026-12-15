// The Explore tab's drawing widgets (python/gui/explore_canvas.py, reviewed): MapCanvas, the map -- an RGB picture
// scaled to fit, shrunk by area where it is larger than the screen (reviewed choice 22: no moire), with its axes, scale
// bar, contour lines (styles, labels), velocity arrows with their key, and a view zoom (wheel, pinch) and pan (drag);
// ColorBar, the colour scale with its round ticks, the contour levels marked on it and the "no value" grey's key.
#pragma once
#include <QImage>
#include <QPainterPath>
#include <QWidget>

#include <array>
#include <functional>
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
};
struct ArrowLayer {                        // explore::Arrows in image cells, the key
    std::vector<double> x, y, dx, dy;
    double spacing = 0;
    double key_speed = 0, key_length = 0;  // a round speed and its length in spacings (0: no key)
    QString unit = "km/s";
};
struct Axes {                              // what the picture's two directions are
    QString x_name, y_name, unit;          // e.g. 'x', 'y', 'Mpc'
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1; // the picture's edges in those units (y0 at the bottom)
};

class MapCanvas : public QWidget {
public:
    explicit MapCanvas(QWidget* parent = nullptr);
    // the picture: w x h RGB, rows top to bottom (x along the plane's first remaining axis, y its second, upward)
    void set_image(std::vector<uint8_t> rgb, int w, int h, const Axes& axes, bool keep_view = true);
    void clear(const QString& message = QString());
    void set_contours(std::vector<ContourLayer> layers, std::vector<ContourLabel> labels);
    void set_arrows(std::optional<ArrowLayer> arrows);
    bool has_image() const { return w_ > 0; }
    int image_width() const { return w_; }
    int image_height() const { return h_; }
    // the target size the map is drawn at (device pixels): the contour tracer's resolution
    QSize target_pixels() const;

    void zoom_by(double factor, std::optional<QPointF> about = std::nullopt);
    void reset_view();
    std::function<void(int, int)> on_hover;            // image pixel under the mouse (-1, -1: off the map)
    std::function<void(int, int)> on_click;
    std::function<void()> on_view_changed;             // the view zoom or pan moved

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
    std::optional<QPoint> pixel(const QPointF& pos) const;
    const QImage& scaled_image(const QRect& src, QSize size);
    void draw_axes(QPainter& p, const QRectF& t);
    void draw_contours(QPainter& p, const QRectF& t);
    void draw_arrows(QPainter& p, const QRectF& t);
    void set_view(std::array<double, 4> v);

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
    std::optional<ArrowLayer> arrows_;
    std::array<double, 4> view_{0, 0, 1, 1};
    std::optional<QPointF> drag_from_;
    std::array<double, 4> drag_view_{0, 0, 1, 1};
};

class ColorBar : public QWidget {
public:
    explicit ColorBar(QWidget* parent = nullptr);
    // the colour table (256 RGB), the range in the bar's units (log10 on a log map), the quantity's label
    void set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log,
             int64_t nodata_cells, std::vector<std::pair<double, QColor>> level_marks = {});
    void clear();
    QSize sizeHint() const override { return {400, 58}; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    std::array<uint8_t, 768> lut_{};
    double lo_ = 0, hi_ = 1;
    QString label_;
    bool log_ = false, shown_ = false;
    int64_t nodata_ = 0;
    std::vector<std::pair<double, QColor>> marks_;
};

}  // namespace lamina::app
