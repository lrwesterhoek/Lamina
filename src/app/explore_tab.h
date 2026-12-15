// The Explore tab (python/gui/explore.py, reviewed; the first part of the port, E4a): look at any run's grids. The
// left pane (ExploreControls): the output (simulation, redshift, prefix), the map (field, component, arrows, slice,
// slab thickness), Display (colours, log, the colour range of the whole cube or the slice, a fixed range, smoothing
// in Mpc, in 2D or 3D, a phase-space output's velocity derivatives), Overlays (contour lines and their level slider)
// and Compare (a difference map with another output, also of another resolution). The right pane (ExploreView): the
// map, its colour bar and the readout under the mouse. Maps are read and coloured on a worker thread that serves only
// the latest request. Still in the launcher: the figure grid, zooms, hi-res slices and stacks, voids, critical
// points, flow lines, Save, the 3D view.
#pragma once
#include <QWidget>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <boost/json.hpp>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QSettings;
class QSlider;
class QSpinBox;
class QTabWidget;

namespace lamina::explore {
class OutputSet;
}

namespace lamina::app {

class MapCanvas;
class ColorBar;
struct MapRequest;
struct MapResult;
class MapWorker;

class ExploreView : public QWidget {
public:
    explicit ExploreView(QWidget* parent = nullptr);
    QLabel* title = nullptr;
    MapCanvas* canvas = nullptr;
    ColorBar* colorbar = nullptr;
    QLabel* readout = nullptr;
    QLabel* busy = nullptr;            // the busy line over the map
};

class ExploreControls : public QWidget {
public:
    ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                    std::function<std::vector<std::string>()> custom_dirs, QSettings* settings = nullptr,
                    QWidget* parent = nullptr);
    ~ExploreControls() override;

    // look for outputs again; show 'select' (a root) when it is listed, else the one shown, else the latest snapshot
    void refresh_outputs(const std::string& select = "");
    bool select_root(const std::string& root);
    void step_slice(int delta);
    void step_field(int delta);
    bool has_outputs() const { return !outputs_.empty(); }
    std::function<void(const std::string&)> status;

    // tests: the controls and the last map as JSON ({request, range, nodata, contours, arrows, readout})
    boost::json::object dump() const;
    // tests: wait (processing events) until the map asked for last is drawn; false on a time-out
    bool wait_drawn(int ms = 60000);
    // tests: the widgets by name (field, component, axis, index, thickness, cmap, log, range_mode, smooth, ...)
    QWidget* widget(const std::string& name) const;

private:
    void build();
    void rebuild_sims();
    void rebuild_snaps();
    void rebuild_prefixes();
    void show_output(std::shared_ptr<explore::OutputSet> o);
    void field_changed();
    void component_changed();
    void sync_controls();
    void fill_compare();
    void render();
    void schedule_render(int ms = 0);
    void drawn(std::shared_ptr<MapResult> r);
    void failed(const std::string& why, uint64_t serial);
    void hover(int x, int y);
    std::shared_ptr<explore::OutputSet> current_output() const;
    double cell_mpc(const explore::OutputSet& o) const;     // the cell's side (Mpc; 1 without a box: cells)
    std::string gradient() const;

    ExploreView* view_;
    std::function<std::string()> data_root_;
    std::function<std::vector<std::string>()> custom_dirs_;
    QSettings* settings_;
    std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>> outputs_;
    std::shared_ptr<explore::OutputSet> current_;
    std::string pref_prefix_ = "ps_output";
    int keep_axis_ = 0;
    int hover_x_ = -1, hover_y_ = -1;             // the image pixel under the mouse (-1: off the map)
    double keep_frac_ = -1;                       // the slice's place in the box, kept across outputs
    std::string cmap_default_;                    // the colour map the field / component picked (a user's stays)

    // widgets
    QComboBox *sim_ = nullptr, *snap_ = nullptr, *prefix_ = nullptr;
    QLabel *info_ = nullptr, *position_ = nullptr, *slab_note_ = nullptr, *smooth_note_ = nullptr;
    QComboBox *field_ = nullptr, *component_ = nullptr, *axis_ = nullptr;
    QCheckBox* vectors_ = nullptr;
    QSpinBox *index_ = nullptr, *thickness_ = nullptr;
    QSlider* slider_ = nullptr;
    QComboBox *cmap_ = nullptr, *range_mode_ = nullptr, *ps_gradient_ = nullptr;
    QCheckBox *log_ = nullptr, *fixed_ = nullptr, *smooth3d_ = nullptr, *contours_ = nullptr;
    QDoubleSpinBox *clip_ = nullptr, *smooth_ = nullptr;
    QLineEdit *vmin_ = nullptr, *vmax_ = nullptr;
    QSlider* detail_ = nullptr;
    QLabel* contour_count_ = nullptr;
    QComboBox *compare_ = nullptr, *compare_mode_ = nullptr;
    QTabWidget* pages_ = nullptr;

    std::unique_ptr<MapWorker> worker_;
    std::shared_ptr<MapResult> shown_;            // the map on screen
    uint64_t serial_ = 0, drawn_serial_ = 0;
    bool render_pending_ = false;
    bool building_ = false;                       // several controls set at once: one map for the end result
    std::vector<double> view_last_;               // the canvas view the contours were traced for
};

}  // namespace lamina::app
