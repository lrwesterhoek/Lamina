// The colour scale under the map, with its round ticks, the contour levels marked on it and the "no value" grey's key.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QPaintEvent>
#include <QSize>
#include <QString>
#include <QWidget>

namespace lamina::app {

class ColorBar : public QWidget {
public:
    explicit ColorBar(QWidget* parent = nullptr);
    // the colour map, the range in the bar's units (log10 on a log map), the quantity's label
    void set(const std::string& cmap, double lo, double hi, const QString& label, bool log,
             int64_t nodata_cells, std::vector<std::pair<double, QColor>> level_marks = {});
    // ... of these colours; 'ticks': its own places (lo..hi) and texts, where the scale is neither linear nor log
    void set(const std::array<uint8_t, 768>& lut, double lo, double hi, const QString& label, bool log,
             std::vector<std::pair<double, std::string>> ticks = {});
    // the map set() is of has the density as its colours' brightness (log10 from lo to hi): a small bar of it beside the
    // colours, those at their brightest ('full'); 'floor': the brightness at its dark end (ex::lightness)
    void set_light(double lo, double hi, double floor, bool full);
    void clear();
    void show_label(bool on) { label_on_ = on, update(); }        // (off: a saved picture's bar without it)
    std::optional<std::pair<double, double>> range() const {      // ... as it stands on the bar
        return shown_ ? std::optional(std::pair(lo_, hi_)) : std::nullopt;
    }
    bool log() const { return log_; }
    // the bar's ends in this widget's coordinates (the map's left and right edge below it); left > right: the
    // widget's own margins
    void set_span(double left, double right);
    void set_whole(bool on) { whole_ = on, update(); }            // from edge to edge, whatever the span: under the 3D view
    QSize sizeHint() const override { return {400, 58}; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    std::array<uint8_t, 768> lut_{};
    std::vector<std::string> names_;                 // of the values 0, 1, … (ex::named_colours)
    std::vector<std::pair<double, std::string>> ticks_;      // the places given with the colours
    std::vector<std::pair<double, std::string>> bands_;      // ... of flat colours (ex::band_ticks)
    std::optional<std::array<double, 3>> light_;             // from, to, the brightness there at 'from'
    double lo_ = 0, hi_ = 1;
    QString label_;
    bool log_ = false, shown_ = false, label_on_ = true;
    int64_t nodata_ = 0;
    std::vector<std::pair<double, QColor>> marks_;
    double span_l_ = 1, span_r_ = 0;
    bool whole_ = false;
};

}  // namespace lamina::app
