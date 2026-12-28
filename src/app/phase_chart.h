// The chart under the map of "Wall in phase space" (explore_preset_phase.cc): along the dashed line in the map, at the same
// horizontal scale, the velocity of every stream, a dot in the colour of its density. Grey where there are three streams
// or more.
#pragma once
#include <QImage>
#include <QString>
#include <QWidget>

#include <array>
#include <memory>
#include <utility>
#include <vector>

namespace lamina::app {

struct PhaseCurve {
    std::vector<double> x, v, density;             // a dot each, in the order drawn: Mpc, km/s, over the mean density
    std::vector<std::array<double, 2>> folded;     // Mpc
    double lo = 0, hi = 1;                         // the colours' range (log10 of the density)
    double v0 = -1, v1 = 1;                        // the axis'
    double spacing = 0;                            // between the particles (Mpc; 0: not known)
    QString note;                                  // in the corner ('' nothing)
};
inline constexpr const char* kPhaseColours = "magma";
inline constexpr const char* kPhaseSpeed = "velocity along the line";      // [km/s]
inline constexpr const char* kPhaseSpacing = "particle spacing";

class PhaseChart : public QWidget {
public:
    explicit PhaseChart(QWidget* parent = nullptr);
    void set(std::shared_ptr<const PhaseCurve> c);         // null: no dots
    std::shared_ptr<const PhaseCurve> curve() const { return curve_; }
    void set_words(const QString& t);                      // in the middle while there are no dots
    QString words() const { return words_; }
    // the map's left and right edge above it (this widget's coordinates) and their places (Mpc)
    void set_span(double left, double right);
    void set_ends(double x0, double x1, const QString& name);      // ... and the name of the axis along the line: 'x'
    QRectF plot() const;                                   // where the dots go
    std::pair<double, double> ends() const { return {x0_, x1_}; }
    QString name() const { return name_; }

    QSize sizeHint() const override { return {400, 260}; }
    QSize minimumSizeHint() const override { return {200, 150}; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    double across(const QRectF& t, double x) const { return t.left() + (x - x0_) / (x1_ - x0_) * t.width(); }
    double up(const QRectF& t, double v) const { return t.bottom() - (v - curve_->v0) / (curve_->v1 - curve_->v0) * t.height(); }
    void draw_dots(QPainter& p, const QRectF& t) const;
    std::shared_ptr<const PhaseCurve> curve_;
    QString words_, name_;
    double left_ = 1, right_ = 0, x0_ = 0, x1_ = 1;
    QImage dots_;                                          // the dots as last drawn (for this size and these ends)
    std::array<double, 7> dots_key_{};
};

}  // namespace lamina::app
