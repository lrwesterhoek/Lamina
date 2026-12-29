// The Explore tab's Save (Luuk's choice 29, 15 Dec): the app writes what is on screen -- the map's values, colours and
// range, its contour lines and labels, arrows, flow lines, void outlines and critical points, or the figure grid's
// panels -- as data (figure.json and .npy arrays in a folder), and the app's own drawer (figure_draw.h) draws the figure
// in matplotlib's layout, or python/plot/plot_explore_figure.py with matplotlib (LAMINA_NATIVE_FIGURES=0, and what the
// drawer cannot draw), with the Save options of the launcher (tests/reference/gui/figsave.py: presets, title, axes, unit, colour
// bar, overlays, margins, dpi, width, full resolution, PNG/PDF/SVG/TIFF). A PNG as on screen, the values (.npy, .csv)
// and the voids' CSV are written here. This file: the options (figsave.options and friends), the file names a save
// offers (explore_save.map_stem / grid_stem), the .npy writer, the overlays in the data frame, the values' files, the
// Save options dialog and the helper process that draws.
#pragma once
#include <QDialog>
#include <QObject>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "explore_canvas.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QProcess;
class QPushButton;
class QRadioButton;
class QSpinBox;

namespace lamina::explore {
class OutputSet;
}

namespace lamina::app::save {

namespace json = boost::json;

// ---- the options (figsave.py)
constexpr int kDpiMin = 72, kDpiMax = 1200;
// (key, words): the formats in menu order with the file dialog's words, the units, the margins, the presets
extern const std::vector<std::array<std::string, 2>> kFormats, kUnits, kMargins, kPresetNames;
json::object defaults();
// figsave.options: unknown keys dropped, wrong types and values out of range replaced by the defaults, the session's
// typed title (title_text, title_for) kept as text. The app's own key: 'critical' (critical points, as on screen).
json::object options(const json::value& d = json::object());
json::object persistent(const json::object& o);    // without the session-only title
std::string dumps(const json::object& o);         // sorted keys, as figsave.dumps
json::object loads(const std::string& raw);
json::object preset(const std::string& name, const json::object* keep = nullptr);
std::string which_preset(const json::object& o);  // '' for none
std::string describe(const json::object& o);
std::string title_text(const json::object& o, const std::string& autot, const std::string& shown);
bool writes_pixels(const json::object& o);
std::string format_of(const std::string& path, const std::string& fallback = "png");
std::string with_format(const std::string& path, const std::string& fmt);
std::vector<std::pair<std::string, std::string>> file_filters();   // (format, the dialog's filter text)

// ---- file names (explore_save.py)
std::string piece(const std::string& text);
std::string num(double v, int decimals = 2);
std::string at_redshift(double z);                                 // "z = 0.50": a redshift wherever the app names one
// (simulation, 'z0.00' | 'snap099' | '', prefix, 'grid1024')
std::array<std::string, 4> output_pieces(const explore::OutputSet& o);
std::string field_piece(const explore::OutputSet& o, const std::string& field, const std::string& component,
                        const std::string& gradient);
struct MapName {                  // what tells a saved map from another
    const explore::OutputSet* out = nullptr;
    const explore::OutputSet* other = nullptr;    // a difference map's B
    std::string field, component, gradient = "stored", compare_mode = "diff";
    std::vector<std::string> preset;              // the 3D view's, in place of the field: its name, smoothing and void
    int axis = 2;
    int64_t index = 0, thickness = 1;
    double smooth_mpc = 0;
    bool smooth3d = false, log = false;
    std::vector<std::string> overlays;            // 'contours', 'arrows', 'streamlines', 'voids', 'critical-points'
    struct Zoom {                                 // a zoom's region (explore_save.map_stem's 'zoom-...' pieces)
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> lo{0, 0}, hi{1, 1};
        int64_t n0 = 0;
        bool exact = true;
        std::string family;                       // its derivatives' family (zoom_family: 'stream', 'mean' or '')
    };
    std::optional<Zoom> zoom;
    struct Hires {                                // a hi-res slice or a stack's plane: its own plane and points
        std::array<int, 2> rest{0, 1};
        int axis = 2;
        double center = 0;
        std::string piece;                        // 'hires4096x4096' | 'exact-stack4096x4096x1024-slice348'
    };
    std::optional<Hires> hires;
};
std::string map_stem(const MapName& m);
std::string view3d_stem(const MapName& m, int detail);    // the 3D view: a volume's detail, 0 for the planes
struct GridName {
    std::vector<std::optional<MapName>> panels;
    int rows = 1, cols = 2, axis = 2;
    double rel = 0.5, position = 0;
    double smooth_mpc = 0;
    bool smooth3d = false, contours = false;
    std::string gradient = "stored";
    std::optional<std::array<double, 4>> part;      // the part of the slice shown (fractions of the box; none: all)
    std::string about;                              // what a preset's panels show and where ('': their layout and slice)
    bool after_first = false;                       // ... of several outputs or fields: named after the first panel's output
};
std::string grid_stem(const GridName& g);

// ---- .npy (version 1.0, little-endian)
void write_npy(const std::string& path, const std::vector<double>& v, int64_t rows, int64_t cols);
void write_npy_rgb(const std::string& path, const std::vector<uint8_t>& rgb, int64_t h, int64_t w);

// ---- the overlays on screen, in a panel's DATA frame: the picture's w x h pixels (y down) span ext = [x0, x1, y0,
// y1] (y0 at the bottom); 'off' = the tile's top-left corner in the picture (a grid panel)
struct Frame {
    double w = 1, h = 1;
    std::array<double, 4> ext{0, 1, 0, 1};
    double ox = 0, oy = 0;
    double x(double px) const { return ext[0] + (px - ox) / w * (ext[1] - ext[0]); }
    double y(double py) const { return ext[3] - (py - oy) / h * (ext[3] - ext[2]); }
    double sx() const { return (ext[1] - ext[0]) / w; }
    double sy() const { return (ext[3] - ext[2]) / h; }
};
json::array contours_json(const std::vector<ContourLayer>& layers, const std::vector<double>& levels, const Frame& f,
                          const std::optional<std::array<double, 4>>& clip_px = std::nullopt);
// the labels' text in the colour bar's units (Luuk's choice 30): on a log map the level's log10, not 10^level
json::array labels_json(const std::vector<ContourLabel>& labels, const Frame& f, bool log = false);
json::object arrows_json(const ArrowLayer& a, const Frame& f);
// a map's vectors (painted arrows): each one's place, extent and colour, their shafts' width, the part they are cut to
json::object vectors_json(const ArrowLayer& a, const Frame& f);
json::object voids_json(const VoidLayer& v, const Frame& f);
json::array critical_json(const CritLayer& c, const Frame& f);
json::object flow_json(const FlowLayer& fl, const Frame& f);    // the flow layer is in fractions of the picture
json::object marks_json(const MarkLayer& m, const Frame& f);    // as the marks are
json::object style_json();                                     // the overlays' look (overlay_style.h) for the script

// ---- the values (explore_save.save_values): '.npy' values[iy, ix] from the bottom, float64; '.csv' 'x,y,value' at the
// cell centres. 'plane' n0 x n1, rows along the first in-plane axis. Returns the path written; throws on failure.
std::string save_values(const std::string& path, const std::vector<double>& plane, int64_t n0, int64_t n1,
                        const std::array<double, 2>& lo, const std::array<double, 2>& hi,
                        const std::array<std::string, 2>& names, const std::string& unit);

// ---- the Save options dialog (figsave.SaveOptionsDialog)
struct Context {                  // what is on screen
    bool grid = false, arrows = false, voids = false, critical = false, box = true;
    bool view3d = false;          // the 3D view: a picture of the screen, with only its title and colour bar to choose
    bool bar = true;              // (a preset may have no colour bar)
    std::optional<double> hubble;
    std::string auto_title;
    std::optional<std::pair<int64_t, int64_t>> pixels;
};
class OptionsDialog : public QDialog {
public:
    OptionsDialog(QWidget* parent, const json::object& opts, const Context& ctx, bool can_save);
    json::object options() const;
    bool save_now = false;
    QWidget* widget(const std::string& name) const;    // tests: preset, kind_full, format, dpi, match, ...
    std::string note_text() const;

private:
    void fill(const json::object& o);
    void select_preset();
    void preset_picked();
    void edited();
    bool data_width() const;
    void sync();

    Context ctx_;
    json::object opened_;
    bool filling_ = false;
    QComboBox *preset_ = nullptr, *format_ = nullptr, *width_unit_ = nullptr, *margins_ = nullptr, *unit_ = nullptr;
    QRadioButton *kind_figure_ = nullptr, *kind_full_ = nullptr;
    QSpinBox *dpi_ = nullptr, *font_scale_ = nullptr, *flow_width_ = nullptr;
    QDoubleSpinBox *width_ = nullptr, *pad_ = nullptr;
    QCheckBox *match_ = nullptr, *serif_ = nullptr, *transparent_ = nullptr, *colorbar_ = nullptr,
              *colorbar_label_ = nullptr, *arrows_ = nullptr, *voids_ = nullptr, *critical_ = nullptr,
              *title_overlays_ = nullptr,
              *title_ = nullptr, *panel_titles_ = nullptr, *frame_ = nullptr, *ticks_ = nullptr,
              *tick_labels_ = nullptr, *axis_names_ = nullptr, *units_ = nullptr;
    QLineEdit* title_edit_ = nullptr;
    QLabel* note_ = nullptr;
    QPushButton* save_btn_ = nullptr;
};

// ---- the helper that draws: python/plot/plot_explore_figure.py FOLDER OUT, one at a time
// writes a figure's data files into the folder given and returns its description (figure.json)
using Bundle = std::function<boost::json::object(const std::string& folder)>;

class Drawer : public QObject {
public:
    explicit Drawer(QObject* parent = nullptr);
    ~Drawer() override;
    // done(ok, the files written or the error, a note). The app draws the figure itself (unless LAMINA_NATIVE_FIGURES=0)
    // on a worker thread (figure_draw.h); what that drawer cannot draw, or a drawing that fails, goes to the script.
    // The figure's data are written by 'bundle' on that thread too, into a temporary folder: the native drawer reads the
    // description as it is given, the script from the folder's figure.json. A bundle that fails: the note is "no_data".
    // While a figure is being drawn another one is refused
    void start(const std::string& out, std::function<void(bool, const std::string&, const std::string&)> done, Bundle bundle);
    bool drawing() const { return proc_ != nullptr || native_busy_; }
    // some other file, written by 'file' on a thread of its own, one after the other: done(true, what it gives) or
    // done(false, why it threw)
    void write(std::function<std::string()> file, std::function<void(bool, const std::string&)> done);
    bool busy() const { return drawing() || writing_ > 0; }

private:
    void start_python(const std::string& out, const std::string& why_not_native);
    void finish(bool ok, const std::string& text, const std::string& note);
    QProcess* proc_ = nullptr;
    std::thread native_;              // the native drawer's worker (joined before the next one, and at the end)
    bool native_busy_ = false;
    std::thread writer_;              // the last write()'s, which joins the one before it
    int writing_ = 0;
    std::string folder_;
    std::function<void(bool, const std::string&, const std::string&)> done_;
};

// a new empty folder for a figure's data (under the system's temporary folder)
std::string bundle_folder();

}  // namespace lamina::app::save
