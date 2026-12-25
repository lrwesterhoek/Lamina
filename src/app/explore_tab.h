// The Explore tab (tests/reference/gui/explore.py, reviewed; the first part of the port, E4a): look at any run's grids. The
// left pane (ExploreControls): the output (simulation, redshift, prefix), the field and its slice (component, arrows,
// slab thickness), Map (colours, log, the colour range of the whole cube, the slice or a fixed one, smoothing
// in Mpc, in 2D or 3D, a phase-space output's velocity derivatives), Overlays (contour lines and their level slider)
// and Compare (a difference map with another output, also of another resolution). The right pane (ExploreView): the
// map, its colour bar and the readout under the mouse. Maps are read and coloured on a worker thread that serves only
// the latest request. Still in the launcher: the figure grid, zooms, hi-res slices and stacks, voids, critical
// points, flow lines, Save, the 3D view.
#pragma once

#include <chrono>
#include <QWidget>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <boost/json.hpp>

#include "explore_save.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QSettings;
class QSlider;
class QSpinBox;
class QTabWidget;
class QTableWidget;
class QToolButton;

namespace lamina {
struct PointFields;
}
namespace lamina::explore {
class OutputSet;
}

namespace lamina::app {

class MapCanvas;
class ColorBar;
struct MapRequest;
struct MapResult;
class MapWorker;
class StackAhead;
class RangeAhead;
class CritPanel;
class FlowPanel;
class GridPanel;
struct GridContext;
struct GridPanelSpec;
struct GridResult;
class VoidsPanel;
class ZoomPanel;
class ServerPanel;
struct ZoomShot;
class View3D;
class View3DPanel;

// the on-screen colour bar's label: a log map's 'log₁₀ X' as 'X (log scale)' (choice 37)
std::string screen_bar_label(const std::string& bar, bool log);

class ExploreView : public QWidget {
public:
    explicit ExploreView(QWidget* parent = nullptr);
    QLabel* title = nullptr;
    MapCanvas* canvas = nullptr;
    View3D* view3d = nullptr;          // the 3D view (explore_3d_ui), hidden until Show in 3D puts it in the map's place
    ColorBar* colorbar = nullptr;
    QLabel* readout = nullptr;
    QLabel* answer = nullptr;          // the click's answer (the streams at a point) or why there is none
    QTableWidget* streams = nullptr;   // ... its streams, while a tessellation is loaded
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
    // the outputs looked for again when one listed has lost its grids (explore.refresh_if_vanished: the Runs tab's
    // Move to Trash, the Finder); true when it did. The outputs opened by hand too (a rescan drops one that has gone)
    bool refresh_if_vanished();
    bool select_root(const std::string& root);
    // Open Output (explore.open_file, extended: Luuk's choice of 16 Dec): any grid file of an output, its settings
    // sidecar, or a folder (every output with a grid file in it; the first shown). An output listed already is shown
    // where it is; another is listed under 'Opened files' and remembered with the state. false: nothing readable there
    bool open_path(const std::string& path);
    void open_dialog(bool folder);                // the file (or folder) dialog, then open_path
    void open_output(const std::string& root);    // the map of that output, looked for when it is not listed
    std::vector<std::string> opened() const { return {opened_.begin(), opened_.end()}; }      // by hand: '<dir>/<prefix>'
    std::string shown_root() const;               // of the output on the map
    std::function<void()> on_all_runs;            // All runs…: the table of the runs (runs_tab.h), in a window
    // the outputs opened by hand in a remembered state ('opened'): listed again by the next refresh_outputs
    void remember_opened(const boost::json::object& d);
    // the Explore menu's items: each with whether it does something now
    void step_slice(int delta);
    void step_field(int delta);
    bool can_step_slice(int delta) const;
    bool can_step_field(int delta) const;
    bool can_magnify() const;                     // Zoom in: the canvas's zoom_by
    bool can_zoom_out() const;                    // Zoom out: the canvas's zoom_by
    bool has_outputs() const { return !outputs_.empty(); }
    // a job starts (the run panel; grids.cap_cubes): Explore's memory goes to it -- the cube cache, mean-field planes,
    // smoothed and 3D volumes, flow grids and the planes made ahead are let go (the run's auto-tuner budgets from the
    // memory free at its start), and while it runs the cube cache keeps at most 1 GB and the 3D view none. 'heavy' (a
    // grids, own-snapshot or pipeline job): the void-catalogue search stops too, and the searches ahead, and the zooms
    // kept for a second look go. Bytes freed
    int64_t job_started(bool heavy);
    void job_ended();                             // the caps lift
    // the machine runs short of memory (macOS's memory-pressure event; the window's handler): a warning lets go of what
    // the map on screen does not need (flow grids, 3D volumes, the zooms kept for a second look, the cube cache down to
    // its run-time cap); critical: all a job start lets go, and Back's zoom levels but the last. The map shown stays
    // drawn. Bytes freed
    int64_t memory_pressure(bool critical);
    bool grid_on() const;                         // the figure grid is on screen in place of the map
    std::function<void(const std::string&)> status;

    // what the window remembers of Explore across restarts (explore.py state): the output, its field, slice and range,
    // the voids' settings, and the settings kept for every output (gradient, 3D smoothing, contours, the page)
    boost::json::object state() const;
    // back to a remembered state: the settings for every output always (each field's colours, scale and fixed range
    // among them), the rest when its output is the one shown
    // (refresh_outputs(select = its root) first); true when the output matched
    bool restore_state(const boost::json::object& d);
    // tests: the controls and the last map as JSON ({request, range, nodata, contours, arrows, readout})
    boost::json::object dump() const;
    // a stack scrolled: what is on screen (the plane, whether it is the full one or its quick preview)
    boost::json::object scroll_state() const;
    // tests: wait (processing events) until the map asked for last is drawn; false on a time-out
    bool wait_drawn(int ms = 60000);
    // tests: when a map was first drawn in colours for now (the whole cube's range still coming), or with its quick
    // contour lines (the screen's detail still coming), since mark_first_look
    void mark_first_look() { first_look_.reset(); }
    std::optional<std::chrono::steady_clock::time_point> first_look() const { return first_look_; }
    void finish_lines();               // the shown map's contour lines, when still being traced, traced now (Save)
    // tests: maps drawn and contour lines put on them so far; the serials asked and drawn; lines still to come
    int64_t drawn_count() const { return drawn_count_; }
    int64_t lines_count() const { return lines_count_; }
    uint64_t serial() const { return serial_; }
    uint64_t drawn_serial() const { return drawn_serial_; }
    bool lines_pending() const;
    // tests: the widgets by name (field, component, axis, index, thickness, cmap, log, range_mode, smooth, ...)
    QWidget* widget(const std::string& name) const;

    // ---- Save (choice 29; explore_save.h)
    void save_image();                            // Save image…: what is on screen (map, figure grid, 3D), the file dialog
    bool open_save_options();                     // Save options…; false when cancelled
    bool can_save() const;
    bool can_save_options() const;                // (a 3D view is saved as it is)
    void set_save_options(const boost::json::object& o, bool remember = true);
    const boost::json::object& save_options() const { return save_options_; }
    save::Context save_context() const;
    std::string save_stem() const;                // the file name (without suffix) a save offers
    // write the picture on screen to 'path': 'how' = '' (by the suffix: a figure, or .npy / .csv values), 'screen' (a
    // PNG as on screen), 'voids' (the voids' CSV). A figure is drawn by the helper process: done(ok, message) then
    void save_to(const std::string& path, const std::string& how, std::function<void(bool, const std::string&)> done);
    // the figure's data for plot_explore_figure.py in 'folder' (tests): throws on nothing to save. figure.json is
    // written there unless 'figure' is given: the description is then left in it (the app's own drawer reads it so)
    void write_bundle(const std::string& folder, const boost::json::object& opts,
                      boost::json::object* figure = nullptr) const;
    std::function<int(save::OptionsDialog&)> on_options_dialog;   // tests: drive the dialog in place of exec()
    // tests: the file dialog's answer (the path it opens on, its filters)
    std::function<QString(const QString& start, const QString& filters, QString* chosen)> on_file_dialog;

    // ---- Zoom (explore_zoom_ui.h)
    // a rectangle dragged on the picture (image pixels from the top-left): Magnify, or the zoom's evaluation
    void dragged(double x0, double y0, double x1, double y1);
    void hires_dragged(const MapResult& r, double x0, double y0, double x1, double y1);   // ... on a hi-res slice
    void zoom_back();                             // Back: the view zoom before, else a zoom level up, else the slice
    bool zoomed_in() const;                       // whole_slice does something: magnified, or a zoom is on screen
    void whole_slice();                           // Whole slice
    ZoomPanel* zoom_panel() const { return zoom_; }
    VoidsPanel* voids_panel() const { return voids_; }
    ServerPanel* server_panel() const { return server_; }
    bool answering() const { return answering_; }     // the streams at a clicked point are being read
    View3DPanel* view3d_panel() const { return v3d_; }
    // the run queue (app_main): a job of 'kind' with its settings (Make column copy: kind 'columns'; Make fast-read copies: 'copies')
    std::function<void(const std::string&, const boost::json::object&)> queue_job;
    // tests: the stack planes made ahead and served from the window (explore_ahead's made / hits), its reach
    boost::json::object ahead_stats() const;

private:
    void build();
    void rebuild_sims();
    void rebuild_snaps();
    void rebuild_prefixes();
    void show_output(std::shared_ptr<explore::OutputSet> o);
    void field_changed();
    void fill_component();                        // the components of what is shown (a hi-res slice's shear: its magnitude)
    void component_changed();
    void sync_controls();
    void grey_in_3d();                            // the controls that do not act on the 3D view shown
    std::vector<QWidget*> greyed_;                // ... those greyed now
    void fill_compare();
    std::string compared_as() const;
    // what keeps its own look and fixed range: a field, a vector's components apart from its norm (a tensor's from its magnitude)
    static std::string look_key(const explore::OutputSet& o, const std::string& field, const std::string& component);
    std::string look_key() const;                 // ... of the field shown
    // a fixed range as typed, each field's own: the field's (of ""), its difference's ("diff"), its ratio's ("ratio")
    struct FixedRange {
        bool on = false;
        QString lo, hi;
        std::optional<std::pair<double, double>> use(bool log) const;     // in the colour bar's units; none: not usable
    };
    FixedRange fixed_range(const std::string& of) const;
    void show_fixed(const std::string& of);       // ... in the boxes
    void range_first();                           // a fixed range without numbers: from what is on screen
    void range_boxes();                           // the boxes of the Range chosen; a number that is none in red
    void range_from(double lo, double hi, bool log);      // the two numbers: a range in the colour bar's units
    void render();
    void schedule_render(int ms = 0);
    void lines_again();
    void drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    void lines_drawn(std::shared_ptr<MapResult> r, uint64_t serial);  // its contour lines, traced after it
    void show_lines(const MapResult& r);
    void failed(const std::string& why, bool no_columns, uint64_t serial);   // no_columns: the stack has no column copy
    void hover(int x, int y);
    void server_click(int x, int y);              // the streams at the clicked point (ServerMixin._click)
    void answered(std::vector<double> x, std::shared_ptr<PointFields> f);
    void answer_at(const std::string& place);
    void drop_answer();
    int64_t let_go_zooms(bool levels);            // the zooms and nested squares not shown; 'levels': Back's too, but the last
    std::shared_ptr<explore::OutputSet> current_output() const;
    std::vector<std::shared_ptr<const explore::OutputSet>> output_list() const;
    double cell_mpc(const explore::OutputSet& o) const;     // the cell's side (Mpc; 1 without a box: cells)
    double smoothing() const;                               // the smoothing's width (none in a box with unequal sides)
    std::shared_ptr<const explore::OutputSet> compared_output() const;      // the one compared with (null: none)
    int64_t map_cells() const;                              // the map's cells a side: beside a coarser output, that one's
    std::string gradient() const;

    ExploreView* view_;
    std::function<std::string()> data_root_;
    std::function<std::vector<std::string>()> custom_dirs_;
    QSettings* settings_;
    std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>> outputs_;
    std::shared_ptr<explore::OutputSet> current_;
    std::string pref_prefix_ = "ps_output", pref_root_;
    int keep_axis_ = 0;
    int hover_x_ = -1, hover_y_ = -1;             // the image pixel under the mouse (-1: off the map)
    double keep_frac_ = -1;                       // the slice's place in the box, kept across outputs
    // the colour map and log scale of each field (look_key), where they were picked by hand; those of the field shown
    struct Look {
        std::string cmap;
        bool log = false;
        bool operator==(const Look& o) const { return cmap == o.cmap && log == o.log; }
    };
    std::map<std::string, Look> looks_;
    std::string look_of_;
    Look look_own_;                               // ... what that field starts with
    static Look own_look(const explore::OutputSet& o, const std::string& field, const std::string& component);
    void keep_look(std::map<std::string, Look>& in) const;
    void take_look();
    void panel_look(GridPanelSpec& p) const;

    // widgets
    QComboBox *sim_ = nullptr, *snap_ = nullptr, *prefix_ = nullptr;
    QLabel *info_ = nullptr, *slab_note_ = nullptr, *smooth_note_ = nullptr;
    QComboBox *field_ = nullptr, *component_ = nullptr, *axis_ = nullptr;
    QString component_kept_;                      // the component picked, while a hi-res slice shows the magnitude
    QCheckBox* vectors_ = nullptr;
    QSpinBox *index_ = nullptr, *thickness_ = nullptr;
    QSlider* slider_ = nullptr;
    QComboBox *cmap_ = nullptr, *range_mode_ = nullptr, *ps_gradient_ = nullptr;
    QCheckBox *log_ = nullptr, *smooth3d_ = nullptr, *contours_ = nullptr;
    QDoubleSpinBox *clip_ = nullptr, *smooth_ = nullptr;
    QLineEdit *vmin_ = nullptr, *vmax_ = nullptr;
    QToolButton* take_range_ = nullptr;           // the map's range into the two
    std::string auto_range_ = "cube";             // the Range of the fields without a fixed one
    std::string fixed_of_;                        // what the fixed range in the boxes is of (fixed_key)
    std::map<std::string, FixedRange> fixed_kept_;    // ... those of the others
    std::string fixed_key(const std::string& of) const { return look_key() + (of.empty() ? "" : "|" + of); }
    bool range_fixed() const;
    QSlider* detail_ = nullptr;
    QLabel* contour_count_ = nullptr;
    std::vector<QWidget*> detail_row_;            // the slider and its labels
    QComboBox *compare_ = nullptr, *compare_mode_ = nullptr;
    QFormLayout *slice_form_ = nullptr, *map_form_ = nullptr, *compare_form_ = nullptr;
    QLayout* component_row_ = nullptr;
    QTabWidget* pages_ = nullptr;
    VoidsPanel* voids_ = nullptr;                 // the Overlays tab's voids (explore_voids_ui)
    CritPanel* crit_ = nullptr;                   // the Overlays tab's critical points (explore_critical_ui)
    FlowPanel* flow_ = nullptr;                   // the Compare tab's flow lines (explore_flow_ui)
    GridPanel* grid_ = nullptr;                   // the Compare tab's figure grid (explore_grid_ui)
    GridContext grid_context() const;             // what the map shows, for the grid's request
    std::string asked_title() const;              // of a map that could not be made: its field and slice
    struct GridFollow {                           // the map the nested zoom's panels follow (output, field, component)
        std::shared_ptr<const explore::OutputSet> out;
        std::string field, component;
    };
    std::optional<GridFollow> grid_follow_;
    std::string answer_place_;                    // where the click's answer under the map was asked
    uint64_t asked_ = 0;                          // the last click: an answer to an earlier one is dropped
    bool answering_ = false;
    std::set<std::string> opened_;                // outputs opened by hand (Open Output…): kept across rescans
    boost::json::object unshown_;                 // while no output is listed (a disk not mounted): the state to come back to
    // a zoom window carried to the next output (explore.py _keep['zoom'], _carry_zoom) and to the next slice
    struct KeptZoom {
        int axis = 2, res = 256, dim = 3;
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> a0{0, 1}, a1{0, 1};
        bool exact = false;
        std::string unit, from;                   // from: the output it was dragged on ('' this one, on another slice)
    };
    std::optional<KeptZoom> kept_zoom_;
    std::optional<std::array<double, 4>> carry_view_;   // the window as fractions of the next map, magnified once drawn
    std::array<double, 4> carried_frac_{};       // ... as magnified, with its line
    std::optional<std::array<double, 4>> grid_from_;    // the magnified map the figure grid took the place of
    std::string carried_note_;
    void keep_zoom(const ZoomShot& z, const std::string& from);
    void carry_zoom(bool evaluate_only = false);
    void magnify_carried(int w, int h);           // the picture just drawn (w x h) shows the carried window
    void slice_moved();                           // another slice or thickness: the carried window goes along
    void zoom_follow();                           // ... evaluated there, once the stepping has stopped
    void drop_kept_zoom();
    std::weak_ptr<const ZoomShot> zoom_drawn_;    // the zoom last on the map
    QTimer* zoom_follow_ = nullptr;
    // the map's whole grid loaded in the background (explore.py FullLoadWorker / _maybe_load_full)
    std::unique_ptr<class FullLoader> loader_;
    QLabel* load_note_ = nullptr;                 // '... planes loading… N%' beside the thickness
    void preload_next();                  // the output's other grids loaded ahead (while none loads)
    void maybe_load_full(const MapRequest& q);
    void load_note();
    void grid_shown(std::shared_ptr<GridResult> r);
    static std::string fmt_title(int rows, int cols, const std::string& pos);
    void voids_redraw();                          // the overlays of the map on screen: voids, critical points, flow
    ZoomPanel* zoom_ = nullptr;                   // the Zoom tab (explore_zoom_ui)
    View3DPanel* v3d_ = nullptr;                  // the 3D tab (explore_3d_ui): Show in 3D
    ServerPanel* server_ = nullptr;               // ... its Tessellation group (explore_server_ui)
    bool zoom_matches(const ZoomShot& z) const;   // the zoom belongs to the slice the controls show
    void view_note();                             // the magnified picture's line and the zoom's buttons
    void zoom_buttons();
    // a shown zoom: where the slice map's picture (o.n x o.n pixels) lies in the zoom's picture (image pixels)
    std::optional<std::array<double, 4>> map_frame(const MapResult& r) const;
    std::array<double, 2> to_map_px(double x, double y) const;   // the zoom's image pixel -> the map's

    // ---- Hi-res slices and slice stacks (explore_hires.h)
    QComboBox* hires_ = nullptr;                  // off, the output's point-evaluated planes, its snapshot's stacks
    QCheckBox* hires_central_ = nullptr;          // a slab file's middle plane only (else the planes' mean: choice 41)
    QLabel* hires_label_ = nullptr;
    QPushButton* columns_btn_ = nullptr;          // queue the stack's column copy (choice 43)
    std::string stack_shown_;                     // the stack the slice controls step through ('': the grid's cells)
    int stack_axis_ = -1;
    std::string columns_for_;                     // the stack whose copy the button makes
    QPushButton* copies_btn_ = nullptr;           // queue the output's fast-read copies, once a z-slice of it read slowly
    void copies_sync();
    std::string hires_data() const;
    void hires_fill();                            // the menu for the output shown
    void hires_sync();                            // the controls for what the menu shows
    void stack_controls(const std::string& data); // the slice spin box and slider over a stack's cells (or the grid's)
    std::unique_ptr<RangeAhead> range_ahead_;     // colour ranges found ahead (ranges_ahead)
    void ranges_ahead(const MapRequest& q, bool provisional = false);
    void provisional_found(bool ok);
    QTimer* overlays_ahead_ = nullptr;            // the voids and critical points found ahead (overlays_ahead)
    void overlays_ahead();
    // the map shown in its own colours until the whole cube's range is found (provisional_first); when it was drawn
    bool provisional_ = false;
    std::optional<std::chrono::steady_clock::time_point> first_look_;
    std::set<std::string> slow_outputs_, copies_queued_;     // a z-slice read a whole file; its fast-read copies queued
    std::unique_ptr<RangeAhead> range_now_;       // the range of the map shown in colours for now (provisional)
        std::unique_ptr<StackAhead> ahead_;           // a stack's neighbouring planes made in the background (choice 42)

    // Save
    boost::json::object save_options_;
    save::Drawer* drawer_ = nullptr;
    QPushButton *save_btn_ = nullptr, *save_opts_btn_ = nullptr;
    void save_tips();                             // the save buttons: what they do now
    QString save_folder_;                         // the folder saved in last
    QString save_folder(bool* made) const;        // where the file dialog opens: the last folder saved in, else 'explore'
                                                  // under the figures root ('made': made for it now)
    QString ask_save_path(const QString& name, const QString& filters, QString* chosen);
    void write_map_bundle(const std::string& folder, const boost::json::object& opts, boost::json::object* figure) const;
    void write_grid_bundle(const std::string& folder, const boost::json::object& opts, boost::json::object* figure) const;
    std::string plain_title() const;              // the map's own title (no markup)

    std::unique_ptr<MapWorker> worker_;
    // a stack's quick preview (explore.py _stack_preview): a plane not made ahead yet is drawn at once from a
    // block-averaged copy (kStackPreviewSide a side, the last map's colours) by a worker of its own, while the full one
    // is made; scrolling, a picture goes on screen only if it is no farther from the plane asked for last than the one
    // shown (stack_draws), so the map moves steadily towards the slider and never back
    std::unique_ptr<MapWorker> preview_worker_;
    struct StackShown {
        std::string key;                          // scroll_key: what the pictures of one scroll share
        int64_t k = 0;                            // the stack's plane
        bool full = false;                        // the plane itself (else its preview)
    };
    std::optional<StackShown> stack_want_, stack_drawn_;
    bool previewing_ = false;                     // a preview is on screen (no values, Save or zoom until the plane)
    int64_t coarse_n_ = 0;                        // ... a grid map's coarse copy: its cells a side (0: a stack's)
    std::optional<std::tuple<std::string, double, double>> stack_range_;   // the last stack map's colours (range key)
    void stack_preview(const MapRequest& q);
    bool wants_grid_preview(const MapRequest& q) const;
    void grid_preview(const MapRequest& q);
    void grid_preview_drawn(std::shared_ptr<MapResult> r);
    bool stack_draws(const MapRequest& q, bool full) const;
    void preview_drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    std::shared_ptr<MapResult> shown_;            // the map on screen
    std::string pic_key_;                         // the picture on screen: its output, axis, hi-res data and zoom
    int pic_w_ = 0, pic_h_ = 0;
    uint64_t serial_ = 0, drawn_serial_ = 0;
    int64_t drawn_count_ = 0, lines_count_ = 0;
    static constexpr int kLinesWait = 250;       // ms
    QTimer* lines_timer_ = nullptr;              // the contour lines asked for again (lines_again)
    bool lines_stale_ = false;
    bool render_pending_ = false;
    bool building_ = false;                       // several controls set at once: one map for the end result
    std::vector<double> view_last_;               // the canvas view the contours were traced for
};

}  // namespace lamina::app
