// The page of a saved figure: matplotlib's sizes, the largest picture, a picture as a page of its own, and a page as
// wide as asked or with a data pixel on each of the picture's.
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <QImage>
#include <QPainter>
#include <QRectF>

#include <boost/json.hpp>

namespace lamina::app::save::drawing {

// a picture's limits and the standard figure's map (inches)
constexpr double kFullDpi = 100.0, kMaxSidePx = 16384.0, kFlowRefIn = 4.34, kDpiMinF = 72.0, kDpiMaxF = 1200.0;

// matplotlib's defaults (rcParams): tick length and pad, the axis names' and the title's pad, spine width, points
constexpr double kTickLen = 3.5, kTickPad = 3.5, kLabelPad = 4.0, kTitlePad = 6.0, kSpineW = 0.8, kOffsetPad = 3.0,
                 kSeam = 2.0;            // (between the tick labels of two merged panels)

void check_pixels(double w_in, double h_in, double dpi);

// A picture as a PDF or an SVG (matplotlib's figimage on a figure of 100 px an inch): a page of the picture's
// size at 100 dpi, the picture in it one image pixel per pixel, then 'over(g, page, pdf)' drawing the overlays as
// vectors in points
void pixels_vector(const QImage& img, const std::string& fmt, const std::string& out,
                   const std::function<void(QPainter&, const QRectF&, bool)>& over);

// A figure drawn on a page of W_ x H_ points, laid out again at every size: as wide as asked, or with a data pixel on each of the
// picture's, and the part of it that is saved. The map's and the figure grid's
class FigurePage {
public:
    const std::string& note() const { return note_; }           // for the status line ("": none)

protected:
    FigurePage(const std::string& folder, const boost::json::object& b, const boost::json::object& opts, const std::string& fmt);
    ~FigurePage() = default;

    virtual void layout() = 0;               // every rectangle and text at the page's size
    virtual bool spread() { return false; }  // ... then the panels' axes set apart by tight_layout; false: there is none, or no room
    virtual QRectF tight() const = 0;        // the box of all that is drawn (points)
    // the data pixels across each panel, and its axes (as they are laid out at any time)
    virtual std::vector<std::pair<double, const QRectF*>> across() const = 0;

    void fit_width();                        // the page scaled until the saved file is as wide as asked
    double match_dpi();                      // the dpi that puts one data pixel on one picture pixel
    QRectF crop(double dpi) const;           // tight() with its padding, widened to the width asked
    double data_across(const boost::json::object& p) const;     // the data pixels across a panel's own array

    std::string folder_;
    const boost::json::object& b_;
    boost::json::object o_;
    std::string fmt_, unit_, note_, title_;
    double s_, dpi_, W_ = 0, H_ = 0;         // the texts' scale, the dpi asked, the page
    bool serif_, bare_;                      // bare: no margins, the map alone
    bool fitted_ = false;                    // to a width asked

private:
    void set_size(double w, double h);
    double target_in_ = 0;                   // the width asked, inches
};

}  // namespace lamina::app::save::drawing
