// The Explore tab's figure grid: several maps composed as
// one picture -- a field at several redshifts, several fields of one snapshot, the outputs of one snapshot side by
// side. One table row per panel (simulation, redshift, type, field, component), the fill buttons, one colour range
// per field, merged axes. Every panel shows the slice through the map's own place in Mpc (the cell of
// each panel's grid that holds it), and panels of one quantity share one colour range made from all their values
// pooled and clipped once. The tiles are made off the GUI thread (only the latest request is served).
// A panel of the map's own output shows the map's hi-res slice stack when the map shows one (at the stack's cell), and
// each panel draws its own output's voids when the Overlays tab's voids are ticked (its catalogue is asked for, one at
// a time). The nested zoom (explore_nested.h): the panels in step order,
// each step a square of the panel before it, dragged on that panel, shown magnified, or evaluated again as point values
// or exact cell averages one square at a time (explore_nested_ui.cc).
// Its panels' planes: explore_grid_planes.h; the threads that find them: explore_grid_finder.h; the picture: explore_grid_picture.h.
#pragma once
#include <QElapsedTimer>
#include <QObject>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <list>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <array>
#include <atomic>
#include <thread>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/explore/explore_voids.h"
#include "explore_canvas_strokes.h"
#include "explore_grid_picture.h"
#include "panel_table.h"
#include "view_line.h"

class QCheckBox;
class QComboBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QRadioButton;

namespace lamina::explore {
struct ExactRun;
struct ZoomFields;
}

namespace lamina::app {

class ServerPanel;
class ZoomPanel;
struct ExactAsk;
struct ZoomShot;

// what the map shows now (ExploreControls fills it on asking)
struct GridContext {
    std::shared_ptr<const explore::OutputSet> current;
    std::vector<std::shared_ptr<const explore::OutputSet>> outputs;   // every output listed, in the menus' order
    std::string field, component, gradient = "stored", pref_prefix = "ps_output";
    bool smooth3d = false, contours = false;
    int axis = 0, detail = 0;
    int64_t index = 0;
    double smooth_mpc = 0;
    std::string position;              // the map's place as text ('x = 17.50 Mpc'; '' for a 2D output)
    int64_t thickness = 1;             // the map's slab, in its cells
    std::string slab;                  // ... as text ('x = 16.41–18.05 Mpc'; '' for one cell)
    std::function<void(GridPanelSpec&)> look;      // a panel's colour map, scale, clipping and fixed range: its field's on the map
    // GridRequest's, in whole-cube colours
    std::function<GridColours(const GridRequest&, const GridPanelSpec&, int64_t, bool)> cube_range;
    std::function<GridColours(const GridRequest&, const GridPanelSpec&)> cube_kept;
    std::function<std::shared_ptr<const explore::OutputSet>(const GridRequest&, const GridPanelSpec&, int64_t)> coarse;
    std::function<std::optional<int64_t>(const GridRequest&, const GridPanelSpec&, int64_t)> reads;
    // the map's hi-res slice stack ('' none) and the stack's cell shown; 'index' is then the grid's cell holding it
    std::string stack;
    int64_t stack_k = 0;
    double stack_pos = 0;              // the stack plane's place along the axis (Mpc)
    std::optional<explore::Square> part;      // the part of the slice the figure grid shows (GridRequest's)
    CanvasGeom geom;                   // the canvas's size
};

class GridPanel : public QObject {
public:
    GridPanel(QFormLayout* form, QWidget* owner, std::function<GridContext()> context);
    ~GridPanel() override;

    // a panel's voids: its own catalogue's, or null (off, not applicable, asked for)
    std::function<std::shared_ptr<const explore::VoidSet>(std::shared_ptr<const explore::OutputSet>)> panel_voids;
    // the figure grid, or the nested zoom, in the map's place. The nested zoom as it was left; 'zoomed' (the regions
    // zoomed on the map, in order) gives its squares when they are others than those it began with
    void open(bool nested, const std::vector<explore::Square>& zoomed = {});
    // ---- the nested zoom (explore_nested_ui.cc)
    // its panels, squares and layout as they stand, and set again as one (a preset's, and those before it)
    struct NestedLook {
        std::map<int, std::array<std::string, 3>> rows;       // output, field, component
        std::map<int, explore::Square> squares;               // by step, of the panel before
        int axis = -1;                                        // ... on the slices across it
        std::string layout;
        std::vector<explore::Square> taken;                   // the map's zooms they came from, and what the map showed then
        std::array<std::string, 3> map;
    };
    NestedLook nested_look() const;
    void set_nested(const NestedLook& l);
    void squares_over() { zoom_rel_.clear(); }          // its squares start over, as on another plane
    void build_zoom();                                  // its rows on the Zoom page (once 'zoom' and 'server' are set)
    bool zoom_on() const { return nested_; }            // its panels are the ones on the table
    // a rectangle dragged on the shown nested zoom (image pixels from the top-left): the next panel shows it
    void zoom_drag(double x0, double y0, double x1, double y1);
    // the map shows another field / component / output while its panels are shown: those that showed the old one show the
    // new one, the first one where none did
    void follow(std::shared_ptr<const explore::OutputSet> old_out, const std::string& old_field, const std::string& old_component);
    void zoom_clear();                                  // every square back to the middle third
    void zoom_choice();                                 // another kind or size chosen
    void zoom_evaluate();                               // Evaluate: the squares not made yet, in their order
    std::string evaluate_why() const;                   // why it does nothing ('': it does)
    void zoom_cancel();                                 // Cancel
    void zoom_next();                                   // the map's exact zoom ended: a square waiting starts
    void zoom_load_ended();                             // the tessellation was not loaded, or was let go
    std::optional<ViewLine::Run> zoom_run() const;      // the squares being evaluated, as the line over the picture says it
    std::function<void()> run_changed;
    bool zoom_exact_running() const;                    // a square's exact run is going (the map's zoom waits)
    bool zoom_planning() const { return gz_running_ && gz_running_->planning; }      // (its plan is still being made)
    double zoom_held() const;                           // the squares' evaluations in memory (bytes)
    double zoom_let_go(double bytes);                   // of the ones not shown the oldest, until 'bytes' are free: bytes freed
    bool zoom_busy() const;                             // a square is being evaluated, or its tessellation loads
    // what the squares' evaluations need: the tessellation, the map's zoom (one exact run at a time)
    ServerPanel* server = nullptr;
    ZoomPanel* zoom = nullptr;
    std::function<void(const std::string&)> status;

    boost::json::object state() const;                  // what is remembered: the layout, its ticks, the nested zoom's
    void restore_state(const boost::json::object& d);   // (starts nothing: neither the grid nor a square's run)

    bool shown() const { return shown_; }
    void sync_rows();                                   // the outputs listed changed: every row's menus again
    void refresh();                                     // shown: compose the panels again (the map's slice moved)
    bool any_panel(const std::function<bool(const GridPanelSpec&)>& can) const;       // in the colours it is drawn in
    // the range drawn of a field, the first panel's of it
    std::optional<GridPanelInfo> range_of(const std::string& field, const std::string& component) const;
    void leave();                                       // the map again
    bool busy() const { return busy_; }
    std::optional<double> waited() const;               // for how long, while the picture asked for last has not come (s)
    std::function<void()> asked;                        // ... one is asked for
    std::function<void(std::shared_ptr<GridResult>)> on_result;   // a picture to show
    std::function<void()> opening;                      // about to take the map's place (the 3D view leaves)
    std::function<void()> rows_changed;                 // shown: its panels are of other outputs or fields
    std::function<void()> on_shown;                     // it has taken the map's place (or the nested zoom's, or it this one's)
    std::function<void()> on_leave;                     // the grid gave way: show the map
    std::optional<GridRequest> save_request() const { return request(); }
    // the preset on (explore_presets_ui.h) may change what its panels show, on screen and in saved figures
    std::function<void(GridRequest&)> dress;
    void undress();                                     // it has gone
    std::shared_ptr<GridResult> last() const { return last_; }
    void finish_lines();                                // the picture shown, when its contour lines are still to come
    bool whole() const;                                 // every panel of it has its own plane and range
    // the place, cell and value at a pixel of the picture shown ('' between the panels)
    std::string readout(int x, int y) const;
    // ... the nested zoom's step there (-1: the figure grid) and the place (Mpc, along the slice's axes)
    std::optional<std::pair<int, std::array<double, 2>>> place_at(double x, double y) const;
    boost::json::array rows() const;                    // what is remembered of the figure grid: each row's output, field, component
    void restore_rows(const boost::json::array& d);     // ... each back once its row and output are there, unless filled by then
    void put_rows(const boost::json::array& d);         // these now, and no others; the picture follows when it is shown
    // ---- the panels go along with the map
    using Shown = std::array<std::string, 2>;           // a field and its component
    bool shows(const Shown& s) const;                   // whether a panel does
    // the rows that followed the map's last change of each kind (simulation, redshift, type, field): of the panels that
    // show what the map shows, those that go on with it (the others showed the same before)
    using Led = std::map<char, std::set<int>>;
    const Led& led() const { return led_; }
    void set_led(const Led& l) { led_ = l; }
    // the panels of the figure grid, or of the nested zoom, that are not on screen (where they stand, or as rows() and
    // nested_look() gave them), as if they had been when the map went over from one output to another, or to another field
    struct Step {
        std::shared_ptr<const explore::OutputSet> from, to;
        Shown was, now;                                 // the field chosen for the map (an output without it shows its first)
    };
    void go_along(bool nested, const Step& s, Led* led = nullptr);
    void go_along(boost::json::array& rows, const Step& s, Led& led);
    void go_along(NestedLook& look, const Step& s, Led& led);
    boost::json::object dump() const;
    boost::json::array standing_in() const;             // tests: what each panel on screen shows until its plane is there ('': it is)
    // grid_layout, grid_range_field, grid_range_panel, grid_merge, grid_fill_*, nested_layout, grid_zoom_reset
    QWidget* widget(const std::string& name) const;
    // tests: row i's cell c (0 sim, 1 redshift, 2 type, 3 field, 4 component)
    QComboBox* cell(int row, int col) const;

private:
    std::pair<int, int> dims() const;
    void make_row(int i);
    void row_sims(int i, const std::string& keep_root = "");
    void row_snaps(int i, const std::string& keep_root = "");
    void row_types(int i, const std::string& keep_root = "");
    void row_fields(int i, bool keep_field);
    void row_components(int i, bool keep_component);
    void show_components();
    void row_edited();
    void set_row(int i, std::shared_ptr<const explore::OutputSet> o, const std::string& field = "",
                 const std::string& component = "");
    std::optional<GridPanelSpec> row(int i) const;
    void fill(const std::string& mode);
    using Rows = std::map<int, std::array<std::string, 3>>;       // by row: output, field, component
    Rows table_rows() const;
    void set_rows(const Rows& was, const Rows& now);
    static Shown there(const explore::OutputSet& o, const Shown& own);
    static std::string component_there(const explore::OutputSet& o, const std::string& field, const std::string& component);
    void along(Rows& rows, Led& led, const explore::OutputSet& old_out, std::shared_ptr<const explore::OutputSet> now_out, const Shown& old,
               const Shown& now) const;
    Shown along(Rows& rows, Led& led, const Step& s) const;
    bool follow_output(Rows& all, Led& led, const explore::OutputSet& old, std::shared_ptr<const explore::OutputSet> now, const Shown& old_field,
                       const Shown& now_field) const;
    bool follow_field(Rows& all, Led& led, const Shown& old, const Shown& now) const;
    static void lead(Led& all, char kind, std::set<int>& rows);
    bool merge_applicable() const;
    void update_merge();
    void show(bool on);
    std::optional<GridRequest> request() const;
    void submit(GridRequest q);
    void loop();
    void show_picture(std::shared_ptr<GridResult> r);
    void look_ahead(const GridResult& now);
    std::shared_ptr<const explore::OutputSet> by_root(const std::string& root) const;

    // ---- the nested zoom (explore_nested_ui.cc)
    struct GzJob {                                      // a square's evaluation
        std::string key, place, kind;                   // place: the square, whatever its kind and size
        int step = 0, panels = 0;
        bool own_plane = false;                         // the panel shows a hi-res slice's plane, not the grid's
        std::shared_ptr<const explore::OutputSet> out;
        int axis = 0;
        int64_t index = 0;
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> a0{0, 1}, a1{0, 1};
        int res = 0;
        std::optional<double> pos;                      // the plane's place along the axis (point values)
        explore::ZoomRegion region() const {
            explore::ZoomRegion z;
            z.axis = axis, z.index = index, z.thickness = 1, z.rest = rest, z.a0 = a0, z.a1 = a1, z.res = res;
            return z;
        }
    };
    struct GzRun {
        GzJob job;
        std::chrono::steady_clock::time_point t0;
        std::optional<double> about, frac;
        std::optional<std::pair<double, std::chrono::steady_clock::time_point>> eta;
        bool planning = false;                          // an exact one: its plan is being made, no run yet
    };
    struct GzKept {                                     // a square's evaluation kept (its region as gridded)
        std::shared_ptr<const ZoomShot> shot;
        std::string place;
        double bytes = 0;
        // the plane last shown of it, "field|component": the same object while the panel shows that field, so that
        // what the figure made from it is found again
        std::string plane_of;
        std::shared_ptr<const GridEvaluated> plane;
    };
    std::map<int, std::array<std::string, 3>> rows_now() const;     // the table's, and those not back yet
    void swap(bool nested);
    void map_rows(bool all);
    void zoom_take(const std::vector<explore::Square>& zoomed);
    std::vector<std::optional<explore::Square>> zoom_rels(int n, int axis);
    void zoom_set(int step, const explore::Square& rel);
    std::optional<GridZoom> zoom_request(int rows, int cols, int axis) const;
    GzJob gz_job(const GridPanelSpec& p, const GridRequest& q, int k) const;
    void gz_attach(GridRequest& q);
    std::string gz_key(const GzJob& j, bool exact, int res) const;
    std::shared_ptr<GzKept> gz_find(const GzJob& j);
    std::shared_ptr<GzKept> gz_get(const std::string& key);
    void gz_put(const std::string& key, std::shared_ptr<GzKept> kept);
    void gz_trim();
    bool gz_shown(const GzKept& k) const { return shown_ && zoom_on() && gz_current_.count(k.place) > 0; }
    void gz_again();
    void gz_next();
    bool gz_start_point(const GzJob& j);
    bool gz_start_exact(const GzJob& j);
    void gz_planned(ExactAsk a);
    void gz_done(const std::string& key, std::shared_ptr<GzKept> kept);
    void gz_failed(const std::string& kind, const std::string& why);     // ('': cancelled)
    void gz_progress(const explore::ExactStep& s);
    void gz_say();
    void gz_join();

    bool nested_ = false;                               // the table and dims() are the nested zoom's
    std::map<int, std::array<std::string, 3>> parked_;  // the rows of the other one
    QComboBox* zoom_layout_ = nullptr;
    QPushButton* zoom_reset_ = nullptr;
    QLabel* zoom_line_ = nullptr;
    QTimer* gz_tick_ = nullptr;
    std::array<std::string, 3> map_was_;                // what the map showed when the nested zoom last followed it
    std::vector<explore::Square> taken_;                // the map's zooms its squares were taken from
    bool old_nested_ = false;                           // the state read back is an older version's nested zoom
    std::map<int, explore::Square> zoom_rel_;
    int zoom_axis_ = -1;
    std::list<std::pair<std::string, std::shared_ptr<GzKept>>> gz_store_;   // least recently used first
    std::set<std::string> gz_current_, gz_agreed_;      // the places of the squares shown; the long runs agreed to
    std::vector<GzJob> gz_queue_, gz_to_do_;            // asked for; the squares shown without the kind and size chosen
    int gz_magnified_ = 0, gz_no_field_ = 0, gz_new_ = 0;       // of those: without values, not of the field, not asked for
    bool gz_boxless_ = false, plain_ = false;           // plain: Magnify chosen in the nested zoom
    std::optional<GzRun> gz_running_;
    bool gz_cancelling_ = false;
    bool gz_asking_ = false;                            // the question before a long run is open
    std::string gz_note_;
    std::optional<std::pair<std::string, std::vector<double>>> gz_batch_;   // (kind and size, seconds each square of it took)
    std::shared_ptr<explore::ExactRun> gz_exact_;
    std::thread gz_thread_;
    std::shared_ptr<std::atomic<bool>> gz_point_cancel_;   // the point evaluation going
    bool gz_load_wait_ = false;                         // a tessellation load shows the squares again when it ends

    std::function<GridContext()> context_;
    QComboBox* layout_ = nullptr;
    PanelTable* table_ = nullptr;
    QPushButton *fill_z_ = nullptr, *fill_f_ = nullptr, *fill_t_ = nullptr;
    QFormLayout* form_;
    std::vector<int> own_;                              // the rows of the figure grid alone
    QRadioButton *per_field_ = nullptr, *per_panel_ = nullptr;      // whose colour range
    bool shared() const;
    QCheckBox* merge_ = nullptr;
    QLabel* state_ = nullptr;
    bool shown_ = false, hold_ = false, busy_ = false;
    bool rows_moved_ = false;                           // 'rows_changed' is due
    bool shown_nested_ = false;                         // ... as the nested zoom
    std::optional<bool> shared_user_;
    Led led_;
    std::vector<std::shared_ptr<const explore::OutputSet>> outputs_;
    std::map<int, std::array<std::string, 3>> kept_;         // the rows remembered, not back yet: (root, field, component)
    std::map<int, std::array<std::string, 3>> type_pref_;    // a row's chosen type: (prefix, estimator, root)
    uint64_t serial_ = 0;
    uint64_t submitted_ = 0;                            // the serial of the last request submitted
    QElapsedTimer submitted_at_;
    uint64_t left_ = 0;                                 // the last one's when the grid gave way: none up to it shows
    std::shared_ptr<GridResult> last_;

    std::mutex m_;
    std::condition_variable cv_;
    std::optional<GridRequest> pending_;
    std::atomic<bool> newer_{false};                    // one is pending: the lines being made are left
    bool moved_ = false;                                // something of the picture being made was found
    bool gone_ = false;                                 // the grid gave way: nothing is made
    bool stop_ = false;
    std::thread thread_;
    static constexpr int kQuietRank = 2;                // (QuietWork) after the map's own slices ahead
    std::optional<int64_t> came_from_;                  // the slice of the picture shown last
    int64_t stepped_ = 1;                               // ... and how far from the one before it
};

}  // namespace lamina::app
