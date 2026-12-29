// The Explore tab (tests/reference/gui/explore.py, reviewed; the first part of the port, E4a): look at any run's grids. The
// left pane (ExploreControls): the output (simulation, redshift, prefix), the field and its slice (component,
// slab thickness), Map (colours, log, the colour range of the whole cube, the slice, the zoom or a fixed one, smoothing
// in Mpc, in 2D or 3D, a phase-space output's velocity derivatives), Overlays (contour lines and their level slider)
// and Compare (a difference map with another output, also of another resolution). The right pane (ExploreView): the
// map, its colour bar and the readout under the mouse. Maps are read and coloured on a worker thread that serves only
// the latest request.
#pragma once

#include <chrono>
#include <QElapsedTimer>
#include <QWidget>

#include <array>
#include <atomic>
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

#include "../analysis/explore_flow.h"
#include "explore_missing.h"
#include "explore_presets_ui.h"
#include "explore_tables.h"
#include "explore_save.h"
#include "shown_slice.h"
#include "view_line.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QRadioButton;
class QSettings;
class QSlider;
class QSpinBox;
class QTabWidget;
class QToolButton;

namespace lamina {
struct PointFields;
}
namespace lamina::explore {
class OutputSet;
struct GrowthTwin;
}

namespace lamina::app {

class AnswerStrip;
class MapCanvas;
class ColorBar;
class PhaseChart;
struct MapRequest;
struct MapResult;
class MapWorker;
class StackAhead;
class RangeWorker;
class KeptMaps;
class ArrowWorker;
class CritPanel;
class FlowPanel;
class MarksPanel;
class GridPanel;
struct GridContext;
struct GridPanelSpec;
struct GridResult;
class VoidsPanel;
class ZoomPanel;
class ServerPanel;
struct ZoomShot;
struct MarkLayer;
struct SliceGeom;
class View3D;
class View3DPanel;

// the on-screen colour bar's label: a log map's 'log₁₀ X' as 'X (log scale)' (choice 37)
std::string screen_bar_label(const std::string& bar, bool log);

class ExploreView : public QWidget {
public:
    explicit ExploreView(QWidget* parent = nullptr);
    ViewLine* line = nullptr;          // the four views, the title, the zoom's steps
    QLabel* title = nullptr;           // ... its title
    MapCanvas* canvas = nullptr;
    View3D* view3d = nullptr;          // the 3D view (explore_3d_ui), hidden until 3D puts it in the map's place
    ColorBar* colorbar = nullptr;
    PhaseChart* phase = nullptr;       // under the map: the streams along a line in it (explore_preset_phase.cc), and its bar
    ColorBar* phase_bar = nullptr;     // ... beside the map's
    QLabel* readout = nullptr;
    AnswerStrip* under = nullptr;      // what a click is answered with: the void chosen, the streams at the point
    QLabel* busy = nullptr;            // the busy line over the map
};

class ExploreControls : public QWidget {
public:
    ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                    std::function<std::vector<std::string>()> custom_dirs, QSettings* settings = nullptr,
                    QWidget* parent = nullptr);
    ~ExploreControls() override;

    // look for outputs again, on another thread; then show 'select' (a root) when it is listed, else the one shown, else
    // the latest snapshot. One that is not on screen yet is looked for in its own folder first and shown at once
    void refresh_outputs(const std::string& select = "");
    // the first time Explore is shown: the outputs, and the one of the remembered state as that state shows it
    void open_state(const boost::json::object& d);
    // a job that started at 'since' (seconds since the epoch) has ended: its outputs into the menus; what is on screen stays
    void list_outputs(double since);
    bool listing() const { return listed_ != listing_ || vanish_checks_ > 0; }       // still searching
    // the outputs looked for again when one listed has lost its grids (explore.refresh_if_vanished: the Runs tab's
    // Move to Trash, the Finder). The outputs opened by hand too (a rescan drops one that has gone)
    void refresh_if_vanished();
    bool select_root(const std::string& root);
    // Open Output (explore.open_file, extended: Luuk's choice of 16 Dec): any grid file of an output, its settings
    // sidecar, or a folder (every output with a grid file in it; the first shown). An output listed already is shown
    // where it is; another is listed under 'Opened files' and remembered with the state. false: nothing readable there
    void open_path(const std::string& path, std::function<void(bool)> done = nullptr);       // (whether something is there to see)
    void open_dialog(bool folder);                // the file (or folder) dialog, then open_path
    void open_output(const std::string& root);    // the map of that output, looked for when it is not listed
    std::vector<std::string> opened() const { return {opened_.begin(), opened_.end()}; }      // by hand: '<dir>/<prefix>'
    std::string shown_root() const;               // of the output on the map
    std::vector<std::shared_ptr<const explore::OutputSet>> near_outputs() const;     // a step of Redshift away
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
    // the machine runs short of memory (the window hears of it, MainWindow::memory_short): a warning lets go of what
    // the map on screen does not need (flow grids, 3D volumes, the zooms kept for a second look, the cube cache down to
    // its run-time cap); critical: all a job start lets go, and Back's zoom levels but the last. The map shown stays
    // drawn. Bytes freed
    int64_t memory_pressure(bool critical);
    // what the views keep for their next pictures: its bytes in all, and by cache (tests); let go of from the quickest to make
    // again on where all of it takes over kKeptShare of the memory (bytes freed)
    static constexpr double kKeptShare = 0.6;
    int64_t kept_bytes() const;
    boost::json::object kept_dump() const;
    int64_t limit_kept();
    bool grid_on() const;                         // the figure grid is on screen in place of the map
    ShownSlice shown_slice() const;               // the slice of the map and the part of it on screen (Grids: From Explore)
    std::function<void(const std::string&)> status;

    // what the window remembers of Explore across restarts (explore.py state): the output, its field, slice and range,
    // the voids' settings, and the settings kept for every output (gradient, 3D smoothing, contours, the page)
    boost::json::object state() const;
    boost::json::object controls_state() const;   // ... but the preset on
    // back to a remembered state: the settings for every output always (each field's colours, scale and fixed range
    // among them), the rest when its output is the one shown; true when it is. (open_state: the output looked for too)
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
    void finish_colours();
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
    void set_save_options(const boost::json::object& o, bool remember = true);
    const boost::json::object& save_options() const { return save_options_; }
    save::Context save_context() const;
    std::string save_stem() const;                // the file name (without suffix) a save offers
    // write the picture on screen to 'path': 'how' = '' (by the suffix: a figure, or .npy / .csv values), 'screen' (a
    // PNG as on screen), 'voids' (the voids' CSV). The file is made on another thread: done(ok, message) then
    void save_to(const std::string& path, const std::string& how, std::function<void(bool, const std::string&)> done);
    // the figure's data for plot_explore_figure.py in 'folder' (tests): throws on nothing to save
    void write_bundle(const std::string& folder, const boost::json::object& opts) const;
    std::function<int(save::OptionsDialog&)> on_options_dialog;   // tests: drive the dialog in place of exec()
    // tests: the file dialog's answer (the path it opens on, its filters)
    std::function<QString(const QString& start, const QString& filters, QString* chosen)> on_file_dialog;

    // ---- Zoom (explore_zoom_ui.h)
    // a rectangle dragged on the picture (image pixels from the top-left): Magnify, or the zoom's evaluation
    void dragged(double x0, double y0, double x1, double y1);
    void hires_dragged(const MapResult& r, double x0, double y0, double x1, double y1, int step = 0);   // ... on a hi-res slice
    bool zoomed_in() const;                       // whole_slice does something: magnified, or a zoom is on screen
    void whole_slice();                           // Whole slice
    // ---- what stands in the map's place, and the steps of its zoom (explore_steps.cc)
    Picture picture() const;
    std::string picture_why(Picture p) const;     // why it cannot be shown now ('': it can)
    void show_picture(Picture p);
    void go_step(int k);                          // a step of the zoom on the map (0: the whole slice)
    bool can_step_zoom(int delta) const;
    void step_zoom(int delta);                    // the step before (-1) or after the one shown
    ZoomPanel* zoom_panel() const { return zoom_; }
    bool zoom_planned() const;                    // no plan of an exact zoom, the map's or a nested square's, is being made
    VoidsPanel* voids_panel() const { return voids_; }
    VoidTables* void_tables() const { return tables_; }
    ServerPanel* server_panel() const { return server_; }
    bool answering() const { return answering_; }     // the streams at a clicked point are being read
    View3DPanel* view3d_panel() const { return v3d_; }
    // the run queue (app_main): a job of 'kind' with its settings (Make column copy: kind 'columns'; Make fast-read copies: 'copies')
    std::function<void(const std::string&, const boost::json::object&)> queue_job;
    // ... the run of this output again, with more fields ("Missing…", explore_missing.h)
    std::function<bool(const std::string& root, const std::vector<std::string>& more)> run_again;
    MissingPresets::Shown missing_shown() const;
    void add_preset(ViewPreset p);                // tests: one more in its menu
    // tests: the stack planes made ahead and served from the window (explore_ahead's made / hits), its reach
    boost::json::object ahead_stats() const;

private:
    void build();
    void rebuild_sims();
    void rebuild_snaps();
    void rebuild_prefixes();
    std::pair<std::vector<std::shared_ptr<explore::OutputSet>>, int> outputs_at(const QString& moment) const;
    int snap_at_ = -1, snap_step_ = 1;            // the Redshift menu's entry, and the way it was last stepped
    void show_output(std::shared_ptr<explore::OutputSet> o);
    Looks opener_, rest_;                         // files and folders opened by hand, and a folder's grids after its first
    int opening_ = 0;
    std::string opened_last_;                     // the output that the last of them put on screen
    bool opening_said_ = false;
    void open_rest(const std::string& of, const std::vector<std::string>& roots, size_t next);
    bool list_opened(const std::vector<std::shared_ptr<explore::OutputSet>>& sets);
    void menus_again();
    Looks files_look_;
    QElapsedTimer files_age_;
    std::string files_of_;                        // what the last look was at: the output, the initial conditions chosen by hand
    std::optional<std::string> files_found_;      // ... and what it found
    void look_files(bool again = false);
    void files_known();
    bool looking() const;
    void output_panels();                         // the output shown, for the voids, the tessellation and the flow
    void field_changed();
    int component_at(const std::vector<std::string>& all, const std::string& name, std::string* keep) const;
    void fill_component();                        // the components of what is shown (a hi-res slice's shear: its magnitude)
    void component_changed();
    void sync_controls();
    std::string away() const;                     // why what only the map has does nothing ('': the map is shown)
    void grey_away();                             // the controls that do not act on the view shown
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
        bool zoom = false;            // on, but a zoom shows its own range
        bool operator==(const FixedRange&) const = default;
        std::optional<std::pair<double, double>> use(bool log) const;     // in the colour bar's units; none: not usable
    };
    static FixedRange read_range(const boost::json::object& o, const char* on, const char* lo, const char* hi);
    FixedRange fixed_range(const std::string& of) const;
    FixedRange fixed_now() const;                 // ... of what the boxes are of
    void show_fixed(const std::string& of);       // ... in the boxes
    void range_first();                           // a fixed range without numbers: from what is on screen
    void range_boxes();                           // the boxes of the Range chosen; a number that is none in red
    bool map_zoomed() const;                      // the map is magnified, or an evaluated zoom is shown
    std::string range_mode() const { return range_mode(map_zoomed()); }     // the Range in use: cube, slice, zoom, fixed
    std::string range_mode(bool zoomed) const;
    using RangeOf = std::pair<std::string, std::array<double, 4>>;          // ... and the part of the picture it is of
    RangeOf range_now(bool new_picture = false) const;
    void range_follow();                          // the map was zoomed or moved: its Range and colours go along
    void range_from(double lo, double hi, bool log);      // the two numbers: a range in the colour bar's units
    void render();
    void schedule_render(int ms = 0);             // ... after this long without another change
    QTimer* render_timer_ = nullptr;
    static constexpr int kSmooth3dWait = 250;     // ms
    void lines_again();
    void drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    void lines_drawn(std::shared_ptr<MapResult> r, uint64_t serial);  // its contour lines, traced after it
    void show_lines(const MapResult& r);
    void failed(const std::string& why, bool no_columns, uint64_t serial);   // no_columns: the stack has no column copy
    void hover(int x, int y);
    void server_click(int x, int y, bool in_void);        // the streams at the clicked point (ServerMixin._click)
    void meet_need();                             // the tessellation waited for: loaded where it can be without asking
    void say_need();                              // ... its line, and the button that gets it
    void show_void();                             // the void chosen: marked on the map, its line under it
    int slices_axis();
    void void_centre();                           // the slice through its centre, along the map's axis
    void void_close_up();                         // ... and the map magnified around it
    void void_window(const std::array<double, 3>& from, const std::array<double, 3>& to);      // ... or over this part of the box
    void answered(std::vector<double> x, std::shared_ptr<PointFields> f);
    void answer_at(const std::string& place);
    void drop_answer();
    std::shared_ptr<explore::OutputSet> current_output() const;
    std::vector<std::shared_ptr<const explore::OutputSet>> output_list() const;
    double cell_mpc(const explore::OutputSet& o) const;     // the cell's side (Mpc; 1 without a box: cells)
    void show_bar(const MapResult& r);
    void show_arrows(const MapResult& r);
    int64_t grid_index() const;
    int64_t slab_grid_shown() const;                        // the cells a side the thickness counts
    int64_t slab_on(int64_t n) const;                       // the thickness in cells of a grid of n a side
    void thickness_follow();                                // ... as thick in Mpc on another grid
    void place_sync();                                      // the slice's place in Mpc, beside its cell
    void smooth_in_3d(bool on);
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
    using OutputList = decltype(outputs_);
    // a search for outputs, on a thread of its own (the headers it still needs are read on this one: HDF5 is used here only)
    struct Search {
        std::string select;                       // show this output ('': the one on screen, else as remembered, else the latest)
        double since = 1e300;                     // the outputs written after it were made again
        bool again = false;                       // the one shown is read and drawn again
        std::shared_ptr<explore::OutputSet> shown;        // ... that was on screen when the search was asked for
        int looks = 0;                            // how often its headers have been read
    };
    Search search_;
    void look_for(Search s);
    void read_headers(std::vector<std::function<void()>> of);
    // what the presets ask of the headers of every output's snapshot and initial conditions, read in the quiet after a list
    // came ('round': some headers are asked for only once others are known), one at a time between other events
    void learn_files(int round);
    int learning_ = 0;                            // ... the newest such pass
    void learn_next(std::vector<std::function<void()>> of, int round);
    void take_first(OutputList some);             // the output wanted, before all the others are found
    void take_list(OutputList found);
    void show_listed(const std::string& keep, const boost::json::object& before);
    std::string wanted(const boost::json::object& state) const;       // the output the search is to show ('': any)
    int listing_ = 0, listed_ = 0;                // the newest search for outputs, and the last one done
    std::shared_ptr<std::atomic<bool>> look_stop_;        // ... ends it: another one has begun
    int vanish_checks_ = 0;
    int held_ = 0;                                // while above 0 no map is asked for ...
    bool held_asked_ = false;                     // ... but noted: asked for when it is 0 again
    bool menus_only_ = false;                     // the output menus are filled again: the one shown stays
    std::string pref_prefix_ = "ps_output", pref_root_;
    int keep_axis_ = 0;
    int hover_x_ = -1, hover_y_ = -1;             // the image pixel under the mouse (-1: off the map)
    double keep_frac_ = -1;                       // the slice's place in the box, kept across outputs
    // the colour map, log scale and clipping of each field (look_key), where they were picked by hand; those of the field shown
    struct Look {
        std::string cmap;
        bool log = false;
        double clip = 0;                          // percent of the values left out at each end
        bool operator==(const Look& o) const { return cmap == o.cmap && log == o.log && clip == o.clip; }
    };
    std::map<std::string, Look> looks_;
    std::string look_of_;
    Look look_own_;                               // ... what that field starts with
    static Look own_look(const explore::OutputSet& o, const std::string& field, const std::string& component);
    void keep_look(std::map<std::string, Look>& in) const;
    Look look_kept(const explore::OutputSet& o, const std::string& field, const std::string& component) const;     // ... or as picked
    void take_look();
    void panel_look(GridPanelSpec& p) const;

    // ---- the presets of the map, the zooms and the figure grid (explore_presets_ui.cc)
    void add_overlay_presets(std::vector<ViewPreset>& to);   // explore_preset_overlays.cc
    void add_map_presets(std::vector<ViewPreset>& to);       // explore_preset_maps.cc
    void add_zoom_presets(std::vector<ViewPreset>& to);      // explore_preset_zooms.cc
    void add_phase_preset(std::vector<ViewPreset>& to);      // explore_preset_phase.cc
    void add_grid_presets(std::vector<ViewPreset>& to);      // explore_preset_grids.cc
    void add_page_presets(std::vector<ViewPreset>& to);      // explore_preset_pages.cc
    QLayout* preset_row(const std::string& menu);
    const ViewPreset* preset(const std::string& id) const;
    const ViewPreset* preset() const { return preset_on_ ? preset(preset_on_->id) : nullptr; }      // the one on (null: none)
    std::string preset_why(const ViewPreset& p) const;
    bool preset_with(const ViewPreset& p, const std::vector<std::string>& more);
    void list_presets();
    void choose_preset(const std::string& id);
    boost::json::object end_preset(bool back, bool next = false);       // what is remembered without it
    void preset_follow();
    void preset_place();
    void preset_placed(const std::string& why, bool coming = false);          // ... or why it could not be, in the status bar
    void preset_output(bool other);
    std::optional<int64_t> preset_void() const;
    boost::json::value preset_dump() const;
    void preset_state(boost::json::object& d) const;         // the preset on, in what is remembered
    void restore_preset(const boost::json::object& d, boost::json::object as_set);
    [[nodiscard]] std::shared_ptr<void> by_preset();         // while it is held, what is set is the preset's doing, not the user's
    // what the pages of panels need beyond the grids, found on a thread of its own (explore_preset_pages.cc)
    struct PageFinds;
    std::shared_ptr<PageFinds> finds_;
    bool preset_finding() const;
    std::string void_share(const explore::OutputSet& o, const std::string& field);     // "87% void" ('': not known yet)
    const explore::GrowthTwin* growth_twin();     // of the output shown (null: looked for)
    void preset_page(const std::string& layout, const boost::json::array& rows);
    void preset_again(const std::string& name, const boost::json::value& to);
    void restore_looks(const boost::json::object& d);        // each field's colours and range (state)
    std::vector<ViewPreset> presets_;
    bool preset_said_ = false;                    // the status bar's text is of the preset on
    // what a preset needs of a file: 'read' on a thread of its own (it throws nothing, and has nothing of this in it), then
    // 'done' on the window's, if this is still there
    void preset_read(std::function<void()> read, std::function<void()> done);
    int preset_reads_ = 0;                        // ... going on
    // whether emptied_divergence of the output shown opens no file; else its cosmology is read on a thread, and with
    // 'place' the preset on is placed again then
    bool cosmology_read(bool place = false);
    std::string divergence_reach();
    std::string cosmology_of_;                    // the output it was read for last (as well as it can be)
    std::map<std::string, QComboBox*> preset_menus_;
    std::map<std::string, MissingPresets*> missing_;          // beside each
    MissingPresets::Queue missing_queue() const { return {queue_job, run_again}; }
    struct GridStep {                             // one of grid_steps_
        std::array<double, 4> part;               // fractions of the box
        std::string text, tip;
    };
    struct PresetOn {
        std::string id;
        Picture view = Picture::map;              // what was shown before it
        boost::json::object before, set;          // the controls' values before it, and as it set them
        boost::json::object own, as_set;          // ... of everything remembered (controls_state)
        bool restored = false;                    // it was on when the last session ended
        bool left = false;                        // another view was opened by hand (that may have given way to the map since)
        bool waiting = false;                     // for the void catalogue, or for what its place() waits for (Placed::coming)
        std::string why;                          // it could not be placed
        std::optional<int64_t> chosen, picked;    // the void chosen before it, and as it left that (its own, or none: not among those it draws)
        std::string chosen_of;                    // ... of this catalogue
        double place = -1, place_set = -1;        // the slice's place along its axis (keep_frac_) before it, and as it set it
        int axis_own = 0, axis_set = 0;           // ... and that axis (keep_axis_)
        std::shared_ptr<const explore::OutputSet> out, last;     // the output shown when it was chosen, and the last one since
        std::map<char, std::set<int>> led = {};   // of the panels before it (GridPanel::Led)
        std::array<std::string, 2> shown = {};    // the field and component that those follow: the user's
        bool turned = false, squares_over = false;       // the axis was turned by hand since: the grid's steps and the nested squares went
        std::function<void(bool)> steps = {};     // puts the zoom steps back that were on its hi-res slice (null: none)
        std::optional<std::vector<GridStep>> grid_steps = {};      // the figure grid's, when it was the view before it
        int grid_at = 0, grid_axis = -1;
        int axis = -1;                            // the slices' axis it was placed on
        double sigma = 0;                         // the voids' smoothing it was placed at
    };
    std::optional<PresetOn> preset_on_;
    int preset_applying_ = 0;                     // its controls are being set
    // the list has only the outputs that were to be shown first (take_first): what a preset needs of the others is asked
    // again once they are there, and one remembered that needs them is put on then
    bool partial_ = false;
    std::optional<PresetOn> preset_waits_;        // ... the preset that was on in the last session, until then
    void put_on(PresetOn on);                     // ... or now
    bool preset_shown() const;                    // the view is the one it opened
    void panels_along(const std::shared_ptr<const explore::OutputSet>& from, const std::array<std::string, 2>& was);      // the panels shown before it, with the map
    void field_along();                           // ... with a field chosen by hand
    std::array<std::string, 2> own_shown() const; // ... the user's, not the preset's
    bool own_panels(const PresetOn& on) const;    // the figure grid on screen is the user's, shown by hand
    void squares_over(PresetOn& on);              // the squares before it start over, if they went with their axis
    void leave_panels();                          // for an output opened by hand: the map, also after the preset
    boost::json::object own_now(const PresetOn& on, boost::json::object now) const;      // the user's settings, with what was changed since
    void presets_listed();
    bool stack_coming() const;                    // a stack's slice is asked for, and none of it is on screen
    bool place_when_drawn_ = false;               // a preset waits for the map asked for now
    bool preset_back_ = false;                    // for leave(): what was there before it comes back
    bool preset_slice_ = false;                   // ... the slice too: it was not moved on by hand
    bool preset_turned_ = false;                  // ... not its zoom: the axis was turned by hand since
    bool preset_zoomed_ = false;                  // ... leave() kept its slice: a zoom made by hand since lies on it
    bool preset_new_ = false;                     // another one was just chosen in a menu (not the same again)
    // ---- a wall in phase space (explore_preset_phase.cc): its line, and the chart under the map (null: another preset, or none)
    struct Phase;
    std::shared_ptr<Phase> phase_;
    std::function<void(bool)> phase_before_;          // puts the slice and the zoom back as they were before it
    ViewPreset::Placed phase_place();
    void phase_again();
    void phase_show();                            // the slice and the window of the wall found
    void phase_leave();
    void phase_follow();                          // the map, its view, the line or the tessellation is another now
    void phase_ask();                             // the streams along the line
    void phase_failed(bool other_files = false);  // ... could not be read; or are another snapshot's from here on
    void phase_curve();                           // ... in the chart
    bool phase_busy() const;
    bool phase_close() const;                     // the wall's close-up is shown: no voids drawn over it
    boost::json::value phase_dump() const;
    bool phase_drawn() const;                     // its dots are on screen: a saved figure has them
    save::Bundle phase_bundle() const;            // for a saved figure, to be written by a thread (null: no chart)
    std::string phase_title(const std::string& where) const;
    QImage phase_under(QImage map) const;         // the picture on screen with the chart under it, if there is one
    QTimer* preset_later_ = nullptr;              // preset_follow, once what changes now has changed
    // the walls between voids one after another, and the nested zoom down to a fold (explore_preset_zooms.cc)
    struct ZoomPresets;
    std::shared_ptr<ZoomPresets> zoom_presets_;
    QWidget* wall_row();                          // Previous and Next, under the Zoom tab's Preset menu
    QWidget* wall_widget(const std::string& name) const;     // wall_previous, wall_next, wall_count
    std::string wall_title(int axis, double position, double half) const;       // of the wall this slice shows: its density
    std::string wall_title(const MapResult& r) const;
    std::string wall_line() const;                // ... for the line under the map
    bool fold_click(double x, double y);          // a click on the nested zoom's picture: the void there
    bool folds_busy() const;
    void zooms_wait(bool searching);              // one of these waits for the void catalogue: said under the menu
    void zooms_again();                           // the output's files were read again
    void zooms_before();                          // the nested zoom as it is, before a preset opens it
    void zooms_along(const std::shared_ptr<const explore::OutputSet>& from, const std::array<std::string, 2>& was);      // ... with the map (panels_along)
    void zooms_turned();                          // ... its squares start over
    // the slice and the map's zoom as they are: what it gives puts them back (another output by now: the same place in
    // it), with false the zoom alone
    std::function<void(bool)> slice_kept();
    boost::json::value zoom_presets_dump() const;
    // what lies over the map beside the voids, critical points and flow lines, by name: each gives its lines and dots
    // for the picture (in fractions of it), or none
    std::map<std::string, std::function<std::optional<MarkLayer>(const SliceGeom&)>> mark_sources_;
    void marks_redraw(const std::optional<SliceGeom>& g);
    static boost::json::value value_of(const QWidget* w);
    static void set_value(QWidget* w, const boost::json::value& v);

    // widgets
    QComboBox *sim_ = nullptr, *snap_ = nullptr, *prefix_ = nullptr;
    QLabel *info_ = nullptr, *slab_note_ = nullptr, *smooth_note_ = nullptr;
    QComboBox *field_ = nullptr, *component_ = nullptr, *axis_ = nullptr;
    // the component picked, while the menu lacks it (beside a hi-res slice, in 3D)
    QString component_kept_;
    std::set<std::string> lengths_picked_;        // the velocities shown as their length by choice, not as vectors
    std::string component_name() const;           // the grid's component that the map shows (vectors: their length)
    std::string grid_component() const;           // ... that a figure grid's panel of the same field shows
    QCheckBox* vectors_ = nullptr;                // Arrows, on the Overlays tab
    QComboBox* frame_ = nullptr;                  // ... the frame of them and of the streamlines: the box's, the chosen void's
    QLabel* frame_note_ = nullptr;
    QLayout* frame_row_ = nullptr;
    bool lit(const explore::OutputSet& o, const std::string& field, bool not_here) const;      // ... with the density's brightness
    std::optional<explore::flow::Frame> void_frame() const;      // the chosen void, where its frame is asked for
    void frame_sync();
    QSpinBox *index_ = nullptr, *thickness_ = nullptr;
    QDoubleSpinBox* position_ = nullptr;          // the slice's place in Mpc
    std::optional<std::pair<int, double>> plane_at_;     // a hi-res slice's own axis and place
    std::optional<double> slab_mpc_;              // the thickness chosen, in Mpc (none: one cell, or no box size)
    QSlider* slider_ = nullptr;
    QComboBox *cmap_ = nullptr, *range_mode_ = nullptr, *ps_gradient_ = nullptr;
    QCheckBox *log_ = nullptr, *contours_ = nullptr, *light_ = nullptr;
    QRadioButton *smooth2d_ = nullptr, *smooth3d_ = nullptr;
    bool smooth3d_chosen_ = false;                // ... also while 3D is not possible
    QDoubleSpinBox *clip_ = nullptr, *smooth_ = nullptr;
    QLineEdit *vmin_ = nullptr, *vmax_ = nullptr;
    QToolButton* take_range_ = nullptr;           // the map's range into the two
    std::string auto_range_ = "cube";             // the Range of the fields without a fixed one
    bool zoom_range_ = false;                     // ... while zoomed the zoom's own
    bool fixed_on_ = false, fixed_zoom_ = false;  // the fixed range in the boxes (FixedRange)
    RangeOf range_asked_{"cube", {0, 0, 1, 1}};   // of the map asked for last
    QTimer* range_timer_ = nullptr;               // the colours of a map being moved, once it stands still
    QTimer* seen_timer_ = nullptr;                // streamlines spread again over the part shown, once it is at rest
    std::string fixed_of_;                        // what the fixed range in the boxes is of (fixed_key)
    std::map<std::string, FixedRange> fixed_kept_;    // ... those of the others
    std::string fixed_key(const std::string& of) const { return look_key() + (of.empty() ? "" : "|" + of); }
    bool range_fixed() const { return range_mode() == "fixed"; }
    QSlider* detail_ = nullptr;
    QLabel* contour_count_ = nullptr;
    std::vector<QWidget*> detail_row_;            // the slider and its labels
    QComboBox *compare_ = nullptr, *compare_mode_ = nullptr;
    QFormLayout *slice_form_ = nullptr, *map_form_ = nullptr, *overlay_form_ = nullptr, *compare_form_ = nullptr;
    QLayout* component_row_ = nullptr;
    QTabWidget* pages_ = nullptr;
    VoidsPanel* voids_ = nullptr;                 // the Overlays tab's voids (explore_voids_ui)
    VoidTables* tables_ = nullptr;                // the trees and fates of the voids that presets read
    CritPanel* crit_ = nullptr;                   // the Overlays tab's critical points (explore_critical_ui)
    FlowPanel* flow_ = nullptr;                   // the Compare tab's flow lines (explore_flow_ui)
    MarksPanel* marks_ = nullptr;                 // the Overlays tab's caustic skeleton and tides (explore_marks_ui)
    std::shared_ptr<const SliceGeom> marks_of_;   // the map its marks were drawn for last
    bool marks_said_ = false;                    // the status line has the note of a preset's marks
    GridPanel* grid_ = nullptr;                   // the Compare tab's figure grid (explore_grid_ui)
    GridContext grid_context() const;             // what the map shows, for the grid's request
    int panels_axis() const;                      // ... the axis its slice is cut along (a hi-res slice's own)
    std::string asked_title() const;              // of a map that could not be made: its field and slice
    struct GridFollow {                           // the map its panels follow (output, field, component)
        std::shared_ptr<const explore::OutputSet> out;
        std::string field, component;
    };
    GridFollow map_now() const;
    std::optional<GridFollow> grid_follow_;
    bool grid_apart_ = false;                     // the map's field goes back to the user's, and the panels stay (end_preset)
    // the figure grid's part of the slice: the steps of the map's zoom when it was opened, the one shown (0: the whole
    // slice), the axis they lie across
    std::vector<GridStep> grid_steps_;
    int grid_at_ = 0, grid_axis_ = -1;
    void take_grid_steps();
    bool on_grid_steps() const;                   // the figure grid is shown, on their axis
    bool carry_later_ = false;                    // another output chosen behind the figure grid: its window waits for the map
    std::string answer_place_;                    // where the click's answer under the map was asked
    uint64_t asked_ = 0;                          // the last click: an answer to an earlier one is dropped
    bool answering_ = false;
    struct Need {                                 // what waits for the tessellation, on this output and slice
        std::shared_ptr<const explore::OutputSet> out;
        std::string at;                           // the point clicked and its value ('': a region of point values)
        std::function<void()> then;               // ... once it is loaded
        std::function<void()> region;             // ... and the region asked for before that click
        std::string failed;                       // why its last load did not work
    };
    std::optional<Need> need_;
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
    std::string carried_note_;                    // ... its line
    void keep_zoom(const ZoomShot& z, const std::string& from);
    void carry_zoom(bool evaluate_only = false);
    void magnify_carried();                       // the picture on screen shows the carried window
    void slice_moved();                           // another slice or thickness: the carried window goes along
    void zoom_follow();                           // ... evaluated there, once the stepping has stopped
    void drop_kept_zoom();
    void leave_carried();                         // the view has moved on from the carried window
    // the steps of the zoom (explore_steps.cc)
    void show_step();                             // the map shows the step the zoom is at
    void view_moved();                            // the view zoomed or moved by hand: the step shown follows
    void sync_line();                             // the line over the picture, and Evaluate
    void evaluate();                              // Evaluate: the region on screen, or the nested zoom's squares
    void evaluate_region(double x0, double y0, double x1, double y1, int step);      // of the picture (pixels)
    std::vector<std::array<double, 4>> zoomed_squares(bool cells = false) const;    // the steps' regions, as fractions of the
                                                  // box ('cells': a magnified one's in the whole cells it shows)
    std::string step_place(const std::array<double, 4>& at) const;    // 'x 3.00–9.00, y 1.00–7.00 Mpc'
    std::shared_ptr<const ZoomShot> drawn_zoom() const;               // the zoom on screen (null: the slice)
    std::array<double, 4> to_slice(const std::array<double, 4>& v) const;     // a part of the picture on screen, of the
                                                                              // slice's picture (fractions)
    struct SliceFrame {                           // the slice's picture: its axes, their ends (a hi-res plane: its own), its cells
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> e0{0, 1}, e1{0, 1};
        std::array<int64_t, 2> n{0, 0};
    };
    std::optional<SliceFrame> slice_frame() const;
    bool stepping_ = false;                       // the view is being set here, not moved by hand
    std::array<bool, 4> page_opened_{};           // the pages of the views opened in this session
    QTimer* run_wait_ = nullptr;                  // a zoom's progress takes the place of the steps after a moment
    bool run_shown_ = false;
    std::weak_ptr<const ZoomShot> zoom_drawn_;    // the zoom last on the map
    QTimer* zoom_follow_ = nullptr;
    // the map's whole grid loaded in the background (explore.py FullLoadWorker / _maybe_load_full)
    std::unique_ptr<class FullLoader> loader_;
    QLabel* load_note_ = nullptr;                 // '... planes loading… N%' beside the thickness
    void preload_next();                  // the output's other grids loaded ahead (while none loads)
    void maybe_load_full(const MapRequest& q);
    void load_note();
    void grid_shown(std::shared_ptr<GridResult> r);
    static std::string fmt_title(int rows, int cols, const std::string& pos, bool nested);
    void voids_redraw();                          // the overlays of the map on screen: voids, critical points, flow
    ZoomPanel* zoom_ = nullptr;                   // the Zoom page (explore_zoom_ui)
    View3DPanel* v3d_ = nullptr;                  // the 3D tab (explore_3d_ui)
    ServerPanel* server_ = nullptr;               // ... its Tessellation group (explore_server_ui)
    bool zoom_matches(const ZoomShot& z) const;   // the zoom belongs to the slice the controls show
    // a shown zoom: where the slice map's picture (o.n x o.n pixels) lies in the zoom's picture (image pixels)
    std::optional<std::array<double, 4>> map_frame(const MapResult& r) const;
    std::array<double, 2> to_map_px(double x, double y) const;   // the zoom's image pixel -> the map's

    // ---- Hi-res slices and slice stacks (explore_hires.h)
    QComboBox* hires_ = nullptr;                  // off, the output's point-evaluated planes, its snapshot's stacks
    QRadioButton *hires_mean_ = nullptr, *hires_central_ = nullptr;    // a slab file's planes: their mean, the middle one (choice 41)
    QLabel* hires_label_ = nullptr;
    QPushButton* columns_btn_ = nullptr;          // queue the stack's column copy (choice 43)
    std::string stack_shown_;                     // the stack the slice controls step through ('': the grid's cells)
    int stack_axis_ = -1;
    std::string columns_for_;                     // the stack whose copy the button makes
    QPushButton* copies_btn_ = nullptr;           // queue the output's fast-read copies, once a z-slice of it read slowly
    void copies_sync();
    std::string hires_data() const;
    struct HiresMenu;                             // the hi-res slices and stacks of an output
    std::map<std::string, std::shared_ptr<const HiresMenu>> hires_menus_;        // ... by its root, as last found
    int hires_looks_ = 0;                         // searches for them going on
    std::string hires_wait_;                      // the slice chosen on the output before, until those of this one are known
    void hires_fill(bool read = false);           // the menu for the output shown, as last found ('read': its files, here)
                                                  // else only when the one chosen is not known)
    void hires_look();                            // ... looked for again on another thread
    void hires_sync();                            // the controls for what the menu shows
    void stack_controls(const std::string& data); // the slice spin box and slider over a stack's cells (or the grid's)
    void range_wanted(const MapRequest& q);       // the range of a map shown in colours for now
    void provisional_found(bool ok);
    QTimer* overlays_ahead_ = nullptr;            // the voids and critical points found ahead (overlays_ahead)
    void overlays_ahead();
    // the map shown in its own colours until the whole cube's range is found (provisional_first); when it was drawn
    bool provisional_ = false;
    std::optional<std::chrono::steady_clock::time_point> first_look_;
    std::set<std::string> slow_outputs_, copies_queued_;     // a z-slice read a whole file; its fast-read copies queued
    std::unique_ptr<RangeWorker> range_now_;      // the range of the map shown in colours for now (provisional)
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
    save::Bundle bundle(const boost::json::object& opts) const;       // what is on screen now, for a thread to write
    save::Bundle map_bundle(const boost::json::object& opts) const;
    save::Bundle grid_bundle(const boost::json::object& opts) const;
    std::string plain_title() const;              // the map's own title (no markup)
    void say_title(const MapResult& r);           // ... over the map

    std::shared_ptr<KeptMaps> kept_maps_;         // the maps finished last and those made ahead (next_maps)
    struct KeptCache {
        const char* name;
        std::function<int64_t()> bytes;           // the app's own (not a mapped file's pages, which the system takes back itself)
        std::function<int64_t(bool all)> let_go;  // what the picture shown can do without, or all of it; the bytes freed
        bool of_a_run = false;                    // each made by a run of its own: a light job leaves them
    };
    std::vector<KeptCache> kept_;                 // every cache there is (register_caches)
    void register_caches();
    // the maps that one more click is likely to ask for after 'q': its axes, fields, components, redshifts, smoothings;
    // made on the quiet thread once the view has rested (quiet_work.h)
    std::vector<MapRequest> next_maps(const MapRequest& q) const;
    std::optional<MapRequest> in_field(const MapRequest& q, const std::string& name, const std::string* component) const;
    int slice_step_ = 1;                          // the way the slice was last stepped
    std::shared_ptr<const MapRequest> ahead_of_;  // the map whose next ones are made ahead ...
    bool stepped_ = false;                        // ... the next slice of the one before it
    void look_ahead();
    std::unique_ptr<ArrowWorker> arrow_worker_;
    int64_t arrows_late_ = 0;
    std::unique_ptr<MapWorker> worker_;
    // a stack's quick preview (explore.py _stack_preview): a plane not made ahead yet is drawn at once from a
    // block-averaged copy (kStackPreviewSide a side, the last map's colours) by a worker of its own, while the full one
    // is made; scrolling, a picture goes on screen only if it is no farther from the plane asked for last than the one
    // shown (stack_draws), so the map moves steadily towards the slider and never back
    std::atomic<uint64_t> coarse_for_{0};         // the map the preview worker last made a coarse one for
    std::unique_ptr<MapWorker> preview_worker_;
    static constexpr int kLateLookMs = 150;
    QTimer* late_look_ = nullptr;                 // a map not there by then: its coarse copy after all (late_for_)
    std::shared_ptr<MapRequest> late_for_;
    struct StackShown {
        std::string key;                          // scroll_key: what the pictures of one scroll share
        int64_t k = 0;                            // the stack's plane
        bool full = false;                        // the plane itself (else its preview)
    };
    std::optional<StackShown> stack_want_, stack_drawn_;
    bool previewing_ = false;                     // a preview is on screen (no values, Save or zoom until the plane)
    uint64_t preview_serial_ = 0;                 // ... of this map
    std::shared_ptr<const MapRequest> preview_map_;   // ... which is this one (null: a stack's plane, a zoom)
    bool coarse_shown() const { return previewing_ && preview_map_; }       // a grid map's coarse copy is on screen
    int64_t coarse_n_ = 0;                        // ... a grid map's coarse copy: its cells a side (0: a stack's)
    std::optional<std::tuple<std::string, double, double>> stack_range_;   // the last stack map's colours (range key)
    void stack_preview(const MapRequest& q);
    void grid_preview(const MapRequest& q);
    void grid_preview_drawn(std::shared_ptr<MapResult> r);
    bool stack_draws(const MapRequest& q, bool full) const;
    void preview_drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    void zoom_look(std::shared_ptr<const ZoomShot> z);           // a first look at a point zoom, in the map's place until it is there
    void zoom_look_drawn(std::shared_ptr<MapResult> r);
    std::shared_ptr<MapResult> look_;             // ... as it is on screen ('previewing_')
    std::shared_ptr<MapResult> pointed_at() const { return shown_ ? shown_ : previewing_ ? look_ : nullptr; }    // what a click or a drag is on
    std::shared_ptr<MapResult> shown_;            // the map on screen
    std::string pic_key_;                         // the picture on screen: its output, axis, hi-res data and zoom
    int pic_w_ = 0, pic_h_ = 0;
    uint64_t serial_ = 0, drawn_serial_ = 0;
    // over the picture: what it waits for, once that takes a moment ('': nothing)
    std::string waits_for();
    void say_waits();                             // ... asked every so often while it waits for anything
    QTimer* waits_ = nullptr;
    QElapsedTimer map_asked_;                     // when serial_'s map was asked for
    bool map_late_ = false, panels_late_ = false; // said already: until the newest is drawn
    int64_t drawn_count_ = 0, lines_count_ = 0;
    static constexpr int kLinesWait = 250;       // ms
    QTimer* lines_timer_ = nullptr;              // the contour lines asked for again (lines_again)
    bool lines_stale_ = false;
    bool render_pending_ = false;
    bool building_ = false;                       // several controls set at once: one map for the end result
};

}  // namespace lamina::app
