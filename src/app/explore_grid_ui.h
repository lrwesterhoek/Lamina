// The Explore tab's figure grid (tests/reference/gui/explore_grid.py, reviewed with Luuk on 15 Dec): several maps composed as
// one picture -- a field at several redshifts, several fields of one snapshot, the outputs of one snapshot side by
// side. One table row per panel (simulation, redshift, type, field, component), the fill buttons, one colour range
// per field, merged axes. Every panel shows the slice through the map's own place in Mpc (choice 26: the cell of
// each panel's grid that holds it), and panels of one quantity share one colour range made from all their values
// pooled and clipped once (choice 27). The tiles are made off the GUI thread (only the latest request is served).
// A panel of the map's own output shows the map's hi-res slice stack when the map shows one (at the stack's cell), and
// each panel draws its own output's voids when the Overlays tab's voids are ticked (its catalogue is asked for, one at
// a time). The nested zoom (explore_grid.py, ported as the launcher has it; explore_nested.h): the panels in step order,
// each step a square of the panel before it, dragged on that panel, shown magnified, or evaluated again as point values
// or exact cell averages one square at a time (explore_nested_ui.cc).
#pragma once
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

#include "../analysis/explore_data.h"
#include "../analysis/explore_nested.h"
#include "../analysis/explore_zoom.h"
#include "../analysis/explore_voids.h"
#include "explore_canvas.h"

class QCheckBox;
class QComboBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTableWidget;
class QTimer;
class QVBoxLayout;

namespace lamina::explore {
struct ExactRun;
struct ZoomFields;
}

namespace lamina::app {

class ServerPanel;
class ZoomPanel;
struct ZoomShot;

struct GridRequest;
struct GridPanelSpec;
using GridColours = std::optional<std::pair<double, double>>;
// what the map shows now (ExploreControls fills it on asking)
struct GridContext {
    std::shared_ptr<const explore::OutputSet> current;
    std::vector<std::shared_ptr<const explore::OutputSet>> outputs;   // every output listed, in the menus' order
    std::string field, component, gradient = "stored", pref_prefix = "ps_output";
    bool smooth3d = false, contours = false;
    int axis = 0, detail = 0;
    int64_t index = 0;
    double clip = 0.0, smooth_mpc = 0;
    std::string position;              // the map's place as text ('x = 17.50 Mpc'; '' for a 2D output)
    int64_t thickness = 1;             // the map's slab, in its cells
    std::string slab;                  // ... as text ('x = 16.41–18.05 Mpc'; '' for one cell)
    std::function<void(GridPanelSpec&)> look;      // a panel's colour map, scale and fixed range: those its field has on the map
    // GridRequest's, in whole-cube colours
    std::function<GridColours(const GridRequest&, const GridPanelSpec&, int64_t, bool)> cube_range;
    std::function<bool(const GridRequest&)> cube_slow;
    // the map's hi-res slice stack ('' none) and the stack's cell shown; 'index' is then the grid's cell holding it
    std::string stack;
    int64_t stack_k = 0;
    double stack_pos = 0;              // the stack plane's place along the axis (Mpc)
    CanvasGeom geom;                   // the canvas's size
};

struct GridHires {                     // a panel on the map's slice stack: its menu data and cell along the axis
    std::string data;
    int64_t k = 0;
};
// a nested zoom square's evaluation of one panel's field: its plane (n0 x n1, rows along the first plane axis), the
// region it covers (Mpc and fractions of the box) and how it was made
struct GridEvaluated {
    std::vector<double> plane;
    int64_t n0 = 0, n1 = 0;
    std::array<double, 4> ext{0, 1, 0, 1};
    explore::Square region{0, 1, 0, 1};
    std::string kind;                  // 'point' | 'exact'
};
struct GridZoom {                      // the request's nested zoom (explore_grid._grid_zoom_request)
    std::vector<int> order;            // step k's cell
    std::vector<std::optional<explore::Square>> rel;   // step k's square of the panel before (nullopt: middle third)
    std::string kind = "view";         // view (magnified), point, exact
    int res = 4096;
    std::vector<explore::Square> regions;              // evaluated kinds: every step's region (fractions of the box)
};

struct GridPanelSpec {
    std::shared_ptr<const explore::OutputSet> out;
    std::string field, component, cmap;
    bool log = false;
    std::optional<GridHires> hires;                    // the map's slice stack (the map's own output, a field it holds)
    std::shared_ptr<const explore::VoidSet> voids;     // its own catalogue's voids as drawn (null: none)
    std::shared_ptr<const GridEvaluated> evaluated;    // a nested zoom square's evaluation
    bool zoom_wait = false;                            // ... on its way
    std::string zoom_why;                              // why it is shown magnified instead ('' none)
    int64_t thickness = 1;                             // the slab averaged along the axis, in its cells
    GridColours fixed;                                 // its colours' fixed range
};
struct GridRequest {
    uint64_t serial = 0;
    std::vector<std::optional<GridPanelSpec>> panels;
    int rows = 1, cols = 2, axis = 0, detail = 0;
    double position = 0, rel = 0.5;     // the map's slice: its place along the axis (Mpc), and as a fraction
    double clip = 0.0, smooth_mpc = 0;
    bool smooth3d = false, shared = true, merged = false, contours = false;
    std::string gradient = "stored", position_text;
    int64_t max_tile = 1024;
    bool enlarge = true;                // a small grid's tiles enlarged to >= 256 pixels (not in a full-resolution save)
    std::optional<GridZoom> zoom;       // the nested zoom (panels in step order)
    std::optional<double> at;           // the stack plane's place along the axis (Mpc) when the map shows a stack
    CanvasGeom geom;                    // the canvas it is for (empty: none, a saved figure)
    // whole-cube colours: the range a panel's output has on the map (its plane's cell along the axis; true: that plane
    // found in the same pass), nullopt where there is none. Unset: the colours are the shown values'
    std::function<GridColours(const GridRequest&, const GridPanelSpec&, int64_t, bool)> cube_range;
    std::function<bool(const GridRequest&)> cube_slow;   // a panel's range is to be found first, which takes long
};
struct GridPanelInfo {                  // per panel shown (tests, the readout)
    std::string root, field, component;
    int64_t index = 0, n = 0;
    double lo = 0, hi = 1;
    bool log = false;
    bool hires = false;                 // on the map's slice stack
    int64_t thickness = 1;              // its slab's cells
    int64_t n0 = 0, n1 = 0;             // its plane's cells (after a zoom's crop)
    int voids = 0;                      // outlines drawn (circles, ellipses, dashed)
    int step = -1;                      // a nested zoom's step
    std::string zoom_shown;             // point, exact, magnified, pending ('' the plain crop)
    std::optional<explore::Square> region;            // a nested zoom panel's region (fractions of the box)
    std::optional<std::array<int64_t, 4>> cells;      // ... its crop of the panel's plane
};
struct GridSavePanel {                 // what a saved figure draws of one panel (explore_save)
    std::shared_ptr<const std::vector<double>> plane;   // as drawn: n0 x n1, rows along the first plane axis
    std::vector<double> values() const; // [iy, ix] from the bottom, n1 x n0
    int64_t n0 = 0, n1 = 0, n = 0;
    double lo = 0, hi = 1;
    bool log = false, box = false;
    int dim = 3;
    std::string cmap, title, label, quantity, bar_label, bar_label_merged;
    std::array<double, 4> ext{0, 1, 0, 1};          // the panel's extent (Mpc, cells without a box)
    std::array<double, 2> corner{0, 0}, length{1, 1};
    std::array<std::string, 2> names{"x", "y"};
    std::optional<double> hubble;
    size_t contours_begin = 0, contours_end = 0;    // its contour layers in GridResult::contours
    std::optional<explore::Overlay> voids;          // its voids in the panel's own pixels (1 per Mpc of the extent)
    int step = -1;                                  // a nested zoom's step
    std::string zoom_shown;
    explore::Square region{0, 1, 0, 1};
    std::vector<double> levels;                     // their levels (the bar's units)
    std::vector<ContourLabel> labels;               // their labels (picture pixels; only the saved figure draws them)
    int x0 = 0, y0 = 0;                             // its tile's top-left corner in the picture
    std::string strokes_key;                        // what its contour layers are made from
};
struct GridResult {
    GridRequest req;
    std::vector<uint8_t> rgb;
    int w = 0, h = 0, tile = 0, gap = 0, shown = 0;
    std::vector<PanelLabel> labels;
    std::vector<std::optional<GridPanelInfo>> panels;
    // one quantity in every panel (and one range): its colour bar
    bool bar = false;
    std::string bar_cmap, bar_label;
    double bar_lo = 0, bar_hi = 1;
    bool bar_log = false;
    int64_t bar_nodata = 0;
    std::vector<ContourLayer> contours;
    std::vector<std::optional<GridSavePanel>> save;   // per panel, for a saved picture
    std::string save_title;                         // the saved figure's title (grid_suptitle)
    VoidLayer voids;                                // every panel's voids over the picture, each clipped to its tile
    std::optional<explore::ZoomLinks> links;        // the nested zoom's squares and lines (and the tiles: drags)
    std::vector<explore::ZoomPair> pairs;           // ... the squares per pair of panels (the saved figure)
    std::string error;
    bool lines_pending = false;                     // shown while its contour lines are made, or its colours found
    CanvasPrep prep;                                // what the canvas shows, made by the worker for its size
    int traced = 0, stroked = 0;                    // the panels whose contour lines were followed, drawn anew (tests)
};
// the grid's picture (runs on a worker thread; throws on a file that cannot be read)
// 'before_lines' gets the picture without its contour lines when some panel's are to be made
// (raised 'newer': left without them, lines_pending)
GridResult make_grid(const GridRequest& q, const std::function<void(const GridResult&)>& before_lines = {},
                     const std::atomic<bool>* newer = nullptr);
// what the last pictures' panels were made from is kept for the next one: let go of it (the bytes); 'on': keep nothing
int64_t drop_grid_memo();
void cap_grid_memo(bool on);
// the cell of a panel's grid holding the map's place (choice 26), or its relative place when the place lies outside
// that panel's box
int64_t grid_index(const explore::OutputSet& o, int axis, double position, double rel);

class GridPanel : public QObject {
public:
    GridPanel(QVBoxLayout* box, QWidget* owner, std::function<GridContext()> context);
    ~GridPanel() override;

    // a panel's voids (explore_voids._panel_voids): its own catalogue's, or null (off, not applicable, asked for)
    std::function<std::shared_ptr<const explore::VoidSet>(std::shared_ptr<const explore::OutputSet>)> panel_voids;
    // ---- the nested zoom (explore_nested_ui.cc)
    bool zoom_on() const;
    // a rectangle dragged on the shown nested zoom (image pixels from the top-left): the next panel shows it
    void zoom_drag(double x0, double y0, double x1, double y1);
    // the map shows another field / component / output while the nested zoom is shown: the panels that showed the
    // old one show the new one (false: none did, the map comes back)
    bool zoom_follow(std::shared_ptr<const explore::OutputSet> old_out, const std::string& old_field,
                     const std::string& old_component);
    void zoom_clear();                                  // every square back to the middle third
    void zoom_evaluate();                               // Evaluate
    void zoom_cancel();                                 // Cancel
    void zoom_next();                                   // the map's exact zoom ended: a square waiting starts
    bool zoom_exact_running() const;                    // a square's exact run is going (the map's zoom waits)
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
    void leave();                                       // the map again
    bool busy() const { return busy_; }
    std::function<void(std::shared_ptr<GridResult>)> on_result;   // a picture to show
    std::function<void()> opening;                      // about to take the map's place (the 3D view leaves)
    std::function<void()> on_leave;                     // the grid gave way: show the map
    std::optional<GridRequest> save_request() const { return request(); }
    std::shared_ptr<GridResult> last() const { return last_; }
    void finish_lines();                                // the picture shown, when its contour lines are still to come
    boost::json::array rows() const;                    // what is remembered of the table: each row's output, field, component
    void restore_rows(const boost::json::array& d);     // ... each back once its row and output are there, unless filled by then
    boost::json::object dump() const;
    // grid_layout, grid_toggle, grid_shared, grid_merge, grid_fill_*, grid_zoom, grid_zoom_reset, grid_zoom_kind,
    // grid_zoom_res, grid_zoom_run, grid_zoom_cancel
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
    void row_edited();
    void set_row(int i, std::shared_ptr<const explore::OutputSet> o, const std::string& field = "",
                 const std::string& component = "");
    std::optional<GridPanelSpec> row(int i) const;
    void fill(const std::string& mode);
    bool merge_applicable() const;
    void update_merge();
    void show(bool on);
    std::optional<GridRequest> request() const;
    void submit(GridRequest q);
    void loop();
    void show_picture(std::shared_ptr<GridResult> r);
    std::shared_ptr<const explore::OutputSet> by_root(const std::string& root) const;

    // ---- the nested zoom (explore_nested_ui.cc)
    struct GzJob {                                      // a square's evaluation
        std::string key, kind;
        int step = 0;
        std::shared_ptr<const explore::OutputSet> out;
        int axis = 0;
        int64_t index = 0;
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> a0{0, 1}, a1{0, 1};
        int res = 0;
        std::optional<double> pos;                      // the plane's place along the axis (point values)
    };
    struct GzRun {
        GzJob job;
        std::chrono::steady_clock::time_point t0;
        std::optional<double> about, frac;
        std::optional<std::pair<double, std::chrono::steady_clock::time_point>> eta;
    };
    struct GzKept {                                     // a square's evaluation kept (its region as gridded)
        std::shared_ptr<const ZoomShot> shot;
        double bytes = 0;
        // the plane last shown of it, "field|component": the same object while the panel shows that field, so that
        // what the figure made from it is found again
        std::string plane_of;
        std::shared_ptr<const GridEvaluated> plane;
    };
    void build_zoom(QVBoxLayout* v);
    std::vector<std::optional<explore::Square>> zoom_rels(int n, int axis);
    void zoom_set(int step, const explore::Square& rel);
    void zoom_toggled(bool on);
    void zoom_kind_changed();
    std::optional<GridZoom> zoom_request(int rows, int cols, int axis) const;
    void zoom_header();
    GzJob gz_job(const GridPanelSpec& p, const GridRequest& q, int k) const;
    void gz_attach(GridRequest& q);
    std::string gz_why(const GzJob& j);
    std::shared_ptr<GzKept> gz_get(const std::string& key);
    void gz_put(const std::string& key, std::shared_ptr<GzKept> kept);
    void gz_trim();
    bool gz_shown(const std::string& key) const { return shown_ && zoom_on() && gz_current_.count(key) > 0; }
    void gz_rearm();
    void gz_schedule(const GridRequest& q);
    void gz_next();
    bool gz_start_point(const GzJob& j);
    bool gz_start_exact(const GzJob& j);
    void gz_decline(const std::vector<GzJob>& jobs, const std::string& note);
    void gz_done(const std::string& key, std::shared_ptr<GzKept> kept, std::optional<double> seconds);
    void gz_failed(const std::string& kind, const std::string& why);
    void gz_progress(const explore::ExactStep& s);
    void gz_controls();
    void gz_update_state();
    void gz_join();

    QCheckBox* zoom_tick_ = nullptr;
    QLabel* zoom_squares_ = nullptr;
    QPushButton *zoom_reset_ = nullptr, *zoom_run_ = nullptr, *zoom_cancel_ = nullptr;
    QComboBox* zoom_kind_ = nullptr;
    QSpinBox* zoom_res_ = nullptr;
    QProgressBar* zoom_bar_ = nullptr;
    QLabel* zoom_time_ = nullptr;
    QTimer* gz_tick_ = nullptr;
    std::vector<std::optional<GridPanelSpec>> before_zoom_;   // the table's rows when the nested zoom was ticked
    std::map<int, explore::Square> zoom_rel_;
    int zoom_axis_ = -1;
    std::list<std::pair<std::string, std::shared_ptr<GzKept>>> gz_store_;   // least recently used first
    std::set<std::string> gz_current_, gz_skip_, gz_ran_, gz_allowed_, gz_agreed_;
    std::vector<GzJob> gz_queue_;
    std::optional<GzRun> gz_running_;
    std::map<std::string, int> gz_whys_;
    std::string gz_note_, gz_text_, gz_to_do_;         // to do: 'build' or 'load' the tessellation a square needs
    bool gz_armed_ = false;
    std::optional<std::pair<int, std::vector<double>>> gz_batch_;   // (done, seconds each)
    std::shared_ptr<explore::ExactRun> gz_exact_;
    std::thread gz_thread_;
    std::shared_ptr<std::atomic<bool>> gz_point_cancel_;   // the point evaluation going
    bool gz_load_wait_ = false;                         // a tessellation load shows the squares again when it ends

    std::function<GridContext()> context_;
    QComboBox* layout_ = nullptr;
    QTableWidget* table_ = nullptr;
    QPushButton *fill_z_ = nullptr, *fill_f_ = nullptr, *fill_t_ = nullptr, *toggle_ = nullptr;
    QCheckBox *shared_ = nullptr, *merge_ = nullptr;
    QLabel* state_ = nullptr;
    bool shown_ = false, hold_ = false, busy_ = false;
    std::optional<bool> shared_user_;
    std::vector<std::shared_ptr<const explore::OutputSet>> outputs_;
    std::map<int, std::array<std::string, 3>> kept_;         // the rows remembered, not back yet: (root, field, component)
    std::map<int, std::array<std::string, 3>> type_pref_;    // a row's chosen type: (prefix, estimator, root)
    uint64_t serial_ = 0;
    uint64_t submitted_ = 0;                            // the serial of the last request submitted
    uint64_t left_ = 0;                                 // the last one's when the grid gave way: none up to it shows
    std::shared_ptr<GridResult> last_;

    std::mutex m_;
    std::condition_variable cv_;
    std::optional<GridRequest> pending_;
    std::atomic<bool> newer_{false};                    // one is pending: the lines being made are left
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace lamina::app
