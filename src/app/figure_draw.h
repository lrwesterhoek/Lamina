// The Explore tab's saved figures drawn in the app itself (the native drawer): the same figure folder the app writes
// for python/plot/plot_explore_figure.py (figure.json and .npy arrays), drawn with Qt's own painter in matplotlib's
// layout -- the 7 x 6 inch map figure, the colour bar's share and gap, AutoLocator's ticks and ScalarFormatter's
// labels (with an offset or a power of ten beside the axis), DejaVu text with the font's kerning, the tight crop --
// with every overlay the screen shows; and the figure grid: separate panels laid out as tight_layout lays them out,
// merged panels and a nested zoom tiled with one colour bar column, at full resolution the screen's picture with its
// lines (a PDF or an SVG: the picture at 100 dpi under vector lines). Several times faster than the Python figure
// script and no Python needed. What it does not draw (a .npy of another kind, SVG without Qt SVG, TIFF without Qt's
// TIFF writer) is answered 'unsupported', and the Python script draws it as before. On by default;
// LAMINA_NATIVE_FIGURES=0 has the Python script draw every save.
#pragma once
#include <string>

#include <QImage>

#include <boost/json.hpp>

namespace lamina::app::save {

struct NativeResult {
    enum class Status { written, failed, too_large, unsupported };
    Status status = Status::unsupported;
    std::string text;             // the file written, or why not
    std::string note;             // a note for the status line (a unit the axes could not use)
};

bool native_figures_on();         // unless LAMINA_NATIVE_FIGURES=0
// once, on the GUI thread before the first drawing: DejaVu Sans and Serif (matplotlib's fonts) known to Qt -- the
// system's, else $LAMINA_FIGURE_FONTS, else matplotlib's own files (the analysis Python's site-packages or the user site)
void prepare_native_fonts();
// the figure in 'folder' drawn into 'out' (the format its suffix names); safe on a worker thread. figure: its
// description in memory (else the folder's figure.json is read)
NativeResult draw_native(const std::string& folder, const std::string& out,
                         const boost::json::object* figure = nullptr);

// a picture as a PNG file, its rows packed on all of the cores (QImage::save's pixels, several times sooner)
bool save_png(const QImage& img, const std::string& path);

}  // namespace lamina::app::save
