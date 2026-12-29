// The Explore tab: look at any run's grids. The
// left pane (ExploreControls): the output (simulation, redshift, prefix), the field and its slice (component,
// slab thickness), Map (colours, log, the colour range of the whole cube, the slice, the zoom or a fixed one, smoothing
// in Mpc, in 2D or 3D, a phase-space output's velocity derivatives), Overlays (contour lines and their level slider)
// and Compare (a difference map with another output, also of another resolution). The right pane (ExploreView): the
// map, its colour bar and the readout under the mouse. Maps are read and coloured on a worker thread that serves only
// the latest request.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <QElapsedTimer>
#include <QString>
#include <QWidget>

#include <boost/json.hpp>

#include "../analysis/explore/explore_flow.h"
#include "shown_slice.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLayout;
class QRadioButton;
class QSettings;
class QSlider;
class QSpinBox;
class QTabWidget;
class QTimer;

namespace lamina::explore {
class OutputSet;
struct VoidCatalogue;
}

namespace lamina::app {

class AnswerStrip;
class ArrowWorker;
class ColorBar;
class CritPanel;
class ExploreSaver;
class FlowPanel;
class GridPanel;
class KeptCaches;
class MapAnswers;
class MapCanvas;
class MapColours;
class MapPresets;
class MapPreviews;
class MapWorker;
class MapsAhead;
class MarksPanel;
class OutputMenus;
class PhaseChart;
class ServerPanel;
class StackMenu;
class View3D;
class View3DPanel;
class ViewLine;
class VoidTables;
class VoidsPanel;
class ZoomPanel;
class ZoomSteps;
struct GridContext;
struct GridResult;
struct MapResult;
struct MarkLayer;
struct SliceGeom;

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

    // the Explore menu's items: each with whether it does something now
    void step_slice(int delta);
    void step_field(int delta);
    bool can_step_slice(int delta) const;
    bool can_step_field(int delta) const;
    bool grid_on() const;                         // the figure grid is on screen in place of the map
    ShownSlice shown_slice() const;               // the slice of the map and the part of it on screen (Grids: From Explore)
    std::function<void(const std::string&)> status;

    // what the window remembers of Explore across restarts: the output, its field, slice and range,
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

    // the parts of the tab: each with its widgets, what it remembers and what it tells of itself
    OutputMenus* outputs() const { return outputs_.get(); }
    MapColours* colours() const { return colours_.get(); }
    StackMenu* stacks() const { return stacks_.get(); }
    ZoomSteps* steps() const { return steps_.get(); }
    MapAnswers* answers() const { return answers_.get(); }
    MapPresets* presets() const { return presets_.get(); }
    ExploreSaver* saver() const { return saver_.get(); }
    KeptCaches* caches() const { return caches_.get(); }
    ZoomPanel* zoom_panel() const { return zoom_; }
    VoidsPanel* voids_panel() const { return voids_; }
    VoidTables* void_tables() const { return tables_; }
    ServerPanel* server_panel() const { return server_; }
    View3DPanel* view3d_panel() const { return v3d_; }
    // the run queue (main_window): a job of 'kind' with its settings (Make column copy: kind 'columns'; Make fast-read copies: 'copies')
    std::function<void(const std::string&, const boost::json::object&)> queue_job;
    // ... the run of this output again, with more fields ("Missing…", explore_missing.h)
    std::function<bool(const std::string& root, const std::vector<std::string>& more)> run_again;

private:
    friend class OutputMenus;
    friend class MapColours;
    friend class StackMenu;
    friend class ZoomSteps;
    friend class MapAnswers;
    friend class MapPresets;
    friend class ExploreSaver;
    friend class KeptCaches;
    friend class MapsAhead;
    friend class MapPreviews;

    void build();                                 // the column's widgets, those of each part by its own function
    void wire_view();                             // what each panel asks of the others (explore_hooks.cc)
    void wire_zoom();
    void wire_server();
    void wire_voids();
    void wire_volume();
    void wire_grid();
    void wire_marks();
    static boost::json::value value_of(const QWidget* w);
    static void set_value(QWidget* w, const boost::json::value& v);

    ExploreView* view_;
    std::function<std::string()> data_root_;
    QSettings* settings_;
    QTabWidget* pages_ = nullptr;
    QFormLayout *slice_form_ = nullptr, *map_form_ = nullptr, *overlay_form_ = nullptr, *compare_form_ = nullptr;
    bool building_ = false;                       // several controls set at once: one map for the end result
    int held_ = 0;                                // while above 0 no map is asked for ...
    bool held_asked_ = false;                     // ... but noted: asked for when it is 0 again

    // ---- the output shown, its field and component
    std::shared_ptr<explore::OutputSet> current_;
    QComboBox *field_ = nullptr, *component_ = nullptr;
    QLayout* component_row_ = nullptr;
    // the component picked, while the menu lacks it (beside a hi-res slice, in 3D)
    QString component_kept_;
    std::set<std::string> lengths_picked_;        // the velocities shown as their length by choice, not as vectors
    std::shared_ptr<explore::OutputSet> current_output() const;
    double cell_mpc(const explore::OutputSet& o) const;     // the cell's side (Mpc; 1 without a box: cells)
    void show_output(std::shared_ptr<explore::OutputSet> o);
    void output_panels();                         // the output shown, for the voids, the tessellation and the flow
    void field_changed();
    int component_at(const std::vector<std::string>& all, const std::string& name, std::string* keep) const;
    void fill_component();                        // the components of what is shown (a hi-res slice's shear: its magnitude)
    void component_changed();
    std::string component_name() const;           // the grid's component that the map shows (vectors: their length)
    std::string grid_component() const;           // ... that a figure grid's panel of the same field shows

    // ---- the slice
    QComboBox* axis_ = nullptr;
    QSpinBox *index_ = nullptr, *thickness_ = nullptr;
    QDoubleSpinBox* position_ = nullptr;          // the slice's place in Mpc
    QSlider* slider_ = nullptr;
    QLabel* slab_note_ = nullptr;
    int keep_axis_ = 0;
    double keep_frac_ = -1;                       // the slice's place in the box, kept across outputs
    std::optional<std::pair<int, double>> plane_at_;     // a hi-res slice's own axis and place
    std::optional<double> slab_mpc_;              // the thickness chosen, in Mpc (none: one cell, or no box size)
    int64_t grid_index() const;
    int64_t slab_grid_shown() const;              // the cells a side the thickness counts
    int64_t slab_on(int64_t n) const;             // the thickness in cells of a grid of n a side
    void thickness_follow();                      // ... as thick in Mpc on another grid
    void place_sync();                            // the slice's place in Mpc, beside its cell
    bool stack_coming() const;                    // a stack's slice is asked for, and none of it is on screen

    // ---- what is made of the field: derivatives, smoothing, contour lines, arrows, the comparison
    QComboBox* ps_gradient_ = nullptr;
    QRadioButton *smooth2d_ = nullptr, *smooth3d_ = nullptr;
    bool smooth3d_chosen_ = false;                // ... also while 3D is not possible
    QDoubleSpinBox* smooth_ = nullptr;
    QLabel* smooth_note_ = nullptr;
    static constexpr int kSmooth3dWait = 250;     // ms
    std::string gradient() const;
    void smooth_in_3d(bool on);
    double smoothing() const;                     // the smoothing's width (none in a box with unequal sides)
    QCheckBox* contours_ = nullptr;
    QSlider* detail_ = nullptr;
    QLabel* contour_count_ = nullptr;
    void count_contours(const QString& text);                    // beside the slider ('' none: the row ends at the slider's words)
    std::vector<QWidget*> detail_row_;            // the slider and its labels
    QCheckBox* vectors_ = nullptr;                // Arrows, on the Overlays tab
    QComboBox* frame_ = nullptr;                  // ... the frame of them and of the streamlines: the box's, the chosen void's
    QLabel* frame_note_ = nullptr;
    QLayout* frame_row_ = nullptr;
    std::optional<explore::flow::Frame> void_frame() const;      // the chosen void, where its frame is asked for
    explore::flow::Spheres void_frames() const;
    mutable std::pair<std::shared_ptr<const explore::VoidCatalogue>, std::string> frames_of_;     // the last ones: of which voids
    mutable explore::flow::Spheres frames_;
    void frame_sync();
    QComboBox *compare_ = nullptr, *compare_mode_ = nullptr;
    void fill_compare();
    std::string compared_as() const;
    std::shared_ptr<const explore::OutputSet> compared_output() const;      // the one compared with (null: none)
    int64_t map_cells() const;                    // the map's cells a side: beside a coarser output, that one's
    void sync_controls();
    std::string away() const;                     // why what only the map has does nothing ('': the map is shown)
    void grey_away();                             // the controls that do not act on the view shown
    std::vector<QWidget*> greyed_;                // ... those greyed now

    // ---- the panels of the other tabs
    VoidsPanel* voids_ = nullptr;                 // the Overlays tab's voids (explore_voids_ui)
    VoidTables* tables_ = nullptr;                // the trees and fates of the voids that presets read
    CritPanel* crit_ = nullptr;                   // the Overlays tab's critical points (explore_critical_ui)
    FlowPanel* flow_ = nullptr;                   // the Compare tab's flow lines (explore_flow_ui)
    MarksPanel* marks_ = nullptr;                 // the Overlays tab's caustic skeleton and tides (explore_marks_ui)
    std::shared_ptr<const SliceGeom> marks_of_;   // the map its marks were drawn for last
    // what lies over the map beside the voids, critical points and flow lines, by name: each gives its lines and dots
    // for the picture (in fractions of it), or none
    std::map<std::string, std::function<std::optional<MarkLayer>(const SliceGeom&)>> mark_sources_;
    QTimer* seen_timer_ = nullptr;                // streamlines spread again over the part shown, once it is at rest
    void voids_redraw();                          // the overlays of the map on screen: voids, critical points, flow
    ZoomPanel* zoom_ = nullptr;                   // the Zoom page (explore_zoom_ui)
    // a shown zoom: where the slice map's picture (o.n x o.n pixels) lies in the zoom's picture (image pixels)
    std::optional<std::array<double, 4>> map_frame(const MapResult& r) const;
    std::array<double, 2> to_map_px(double x, double y) const;   // the zoom's image pixel -> the map's
    View3DPanel* v3d_ = nullptr;                  // the 3D tab (explore_3d_ui)
    ServerPanel* server_ = nullptr;               // ... its Tessellation group (explore_server_ui)
    GridPanel* grid_ = nullptr;                   // the Compare tab's figure grid (explore_grid_ui)
    struct GridFollow {                           // the map its panels follow (output, field, component)
        std::shared_ptr<const explore::OutputSet> out;
        std::string field, component;
    };
    std::optional<GridFollow> grid_follow_;
    GridFollow map_now() const;
    GridContext grid_context() const;             // what the map shows, for the grid's request
    int panels_axis() const;                      // ... the axis its slice is cut along (a hi-res slice's own)
    void grid_shown(std::shared_ptr<GridResult> r);
    static std::string fmt_title(int rows, int cols, const std::string& pos, bool nested);

    // ---- the parts (the workers end before what they fill)
    std::unique_ptr<OutputMenus> outputs_;
    std::unique_ptr<MapColours> colours_;
    std::unique_ptr<StackMenu> stacks_;
    std::unique_ptr<ZoomSteps> steps_;
    std::unique_ptr<MapAnswers> answers_;
    std::unique_ptr<MapPresets> presets_;
    std::unique_ptr<ExploreSaver> saver_;
    std::unique_ptr<KeptCaches> caches_;
    std::unique_ptr<MapsAhead> ahead_;
    std::unique_ptr<ArrowWorker> arrow_worker_;
    std::unique_ptr<MapWorker> worker_;
    std::unique_ptr<MapPreviews> previews_;

    // ---- the map asked for and the one on screen
    void render();
    void schedule_render(int ms = 0);             // ... after this long without another change
    QTimer* render_timer_ = nullptr;
    bool render_pending_ = false;
    void drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    void failed(const std::string& why, bool no_columns, uint64_t serial);   // no_columns: the stack has no column copy
    void lines_drawn(std::shared_ptr<MapResult> r, uint64_t serial);  // its contour lines, traced after it
    void show_lines(const MapResult& r);
    void lines_again();
    static constexpr int kLinesWait = 250;        // ms
    QTimer* lines_timer_ = nullptr;               // the contour lines asked for again (lines_again)
    bool lines_stale_ = false;
    void show_bar(const MapResult& r);
    void show_arrows(const MapResult& r);
    int64_t arrows_late_ = 0;
    void say_title(const MapResult& r);           // ... over the map
    std::string asked_title() const;              // of a map that could not be made: its field and slice
    std::shared_ptr<MapResult> shown_;            // the map on screen
    std::string pic_key_;                         // the picture on screen: its output, axis, hi-res data and zoom
    int pic_w_ = 0, pic_h_ = 0;
    uint64_t serial_ = 0, drawn_serial_ = 0;
    int64_t drawn_count_ = 0, lines_count_ = 0;
    // the map shown in its own colours until the whole cube's range is found (provisional_first); when it was drawn
    bool provisional_ = false;
    std::optional<std::chrono::steady_clock::time_point> first_look_;
    // over the picture: what it waits for, once that takes a moment ('': nothing)
    std::string waits_for();
    void say_waits();                             // ... asked every so often while it waits for anything
    QTimer* waits_ = nullptr;
    QElapsedTimer map_asked_;                     // when serial_'s map was asked for
    bool map_late_ = false, panels_late_ = false; // said already: until the newest is drawn
};

}  // namespace lamina::app
