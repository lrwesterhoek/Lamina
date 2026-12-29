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

#include "../analysis/explore_data.h"
#include "../analysis/explore_nested.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/explore_zoom.h"
#include "../analysis/explore_voids.h"
#include "explore_canvas.h"
#include "view_line.h"

class QCheckBox;
class QComboBox;
class QLabel;
class QPushButton;
class QRadioButton;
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
struct ExactAsk;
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

struct GridHires {                     // a panel on the map's slice stack: its menu data and cell along the axis
    std::string data;
    int64_t k = 0;
};
// a nested zoom square's evaluation of one panel's field: its plane (n0 x n1, rows along the first plane axis), the
// region it covers (Mpc and fractions of the box) and how it was made
struct GridEvaluated {
    mutable std::vector<double> plane;
    mutable std::shared_ptr<const explore::VectorField> vectors;     // (a panel of vectors: them, 'plane' their length)
    // both taken out of the square's values by the first that asks for them (found(), on the thread that draws)
    mutable std::function<void(const GridEvaluated&)> take;
    mutable std::once_flag taken;
    const GridEvaluated& found() const {
        std::call_once(taken, [this] { std::exchange(take, nullptr)(*this); });
        return *this;
    }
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

// A panel with a place of its own: a square about a point, which may reach over a periodic box's edge
struct GridPlace {
    std::array<double, 3> centre{0, 0, 0};             // Mpc, in the box; along the slice's axis the slice's place
    double half = 0;                                   // half its side (Mpc); its cells are whole ones, the point in the middle one
    std::array<double, 3> frame{0, 0, 0};              // taken off a panel's vectors: the velocity they are seen from (their unit)
};
struct GridLevel {                                     // the line where another field has this value
    std::string field;
    double value = 0, width_pt = 0.6;
    std::array<double, 3> colour{1, 1, 1};
};

struct GridPanelSpec {
    std::shared_ptr<const explore::OutputSet> out;
    std::string field, component, cmap;
    bool vectors = false;                              // as arrows (vector_arrows.h; 'component': their length)
    bool log = false;
    double clip = 0;
    std::optional<GridHires> hires;                    // the map's slice stack (the map's own output, a field it holds)
    std::shared_ptr<const explore::VoidSet> voids;     // its own catalogue's voids as drawn (null: none)
    std::shared_ptr<const GridEvaluated> evaluated;    // a nested zoom square's evaluation
    bool zoom_wait = false;                            // ... on its way
    int64_t thickness = 1;                             // the slab averaged along the axis, in its cells
    GridColours fixed;                                 // its colours' fixed range
    std::string name;                                  // what a preset calls it, before its label ('': nothing)
    std::optional<GridPlace> place;                    // (none: the request's)
    std::optional<GridLevel> level;                    // a line on it
    std::string title;                                 // ('': what the panels differ in)
    double void_line = 1;                              // its voids' lines, of the usual width (wider ones are dark on arrows' white)
    // the difference of 'out' from this output (log10 of the ratio, both smoothed by at least 'least_mpc'; of the number of
    // streams, in which of the two matter has folded), and the key its colours share with others' (none: by its output and field)
    std::shared_ptr<const explore::OutputSet> versus;
    double least_mpc = 0;
    std::string key;
    std::string shows() const { return vectors ? explore::kVectors : component; }      // as the Component menu names it
    void streams_look() { cmap = "streams", log = false, fixed = explore::kStreamRange; }     // a flat colour for each count
};
struct GridRequest {
    uint64_t serial = 0;
    std::vector<std::optional<GridPanelSpec>> panels;
    int rows = 1, cols = 2, axis = 0, detail = 0;
    double position = 0, rel = 0.5;     // the map's slice: its place along the axis (Mpc), and as a fraction
    double smooth_mpc = 0;
    bool smooth3d = false, shared = true, merged = false, contours = false;
    std::string gradient = "stored", position_text;
    int64_t max_tile = 1024;
    bool enlarge = true;                // a small grid's tiles enlarged to >= 256 pixels (not in a full-resolution save: kFullVectorTile)
    std::optional<GridZoom> zoom;       // the nested zoom (panels in step order)
    std::optional<explore::Square> part;                // the figure grid: the part of the slice every panel shows
                                        // (fractions of the box; none: the whole slice)
    std::optional<double> at;           // the stack plane's place along the axis (Mpc) when the map shows a stack
    CanvasGeom geom;                    // the canvas it is for (empty: none, a saved figure)
    // whole-cube colours: the range a panel's output has on the map (its plane's cell along the axis; true: that plane
    // found in the same pass), nullopt where there is none. Unset: the colours are the shown values'
    std::function<GridColours(const GridRequest&, const GridPanelSpec&, int64_t, bool)> cube_range;
    std::function<GridColours(const GridRequest&, const GridPanelSpec&)> cube_kept;    // ... when it is known already
    // the coarse copy that a panel is shown from while its plane (its cell along the axis) is read, when that takes long
    std::function<std::shared_ptr<const explore::OutputSet>(const GridRequest&, const GridPanelSpec&, int64_t)> coarse;
    // ... and the bytes that its plane and colours take from files now (nullopt: a pass over a whole grid)
    std::function<std::optional<int64_t>(const GridRequest&, const GridPanelSpec&, int64_t)> reads;
    // the map's place, for the slices beside it: its output, its cell along the axis, its slice stack's
    std::shared_ptr<const explore::OutputSet> current;
    int64_t index = 0, stack_k = 0;
    std::string stack;
    std::string title;                  // over the picture and the saved figure ('': the layout, the slice)
    std::function<void(GridRequest&)> prepare;           // the worker's first step: what the panels show that takes a file to know
    std::string stem;                   // the saved figure's file name says this of it ('': the layout, the slice)
    bool after_first = false;           // ... after its first panel's output (several outputs or fields), and the slice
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
    std::string stand_in;               // its plane is still being read: 'coarse' (its coarse copy's shown), 'before' (the
                                        // plane its cell showed before); '' its own
    bool range_waits = false;                   // its cube's range is still being read: drawn in its slice's
    std::optional<explore::Square> region;            // the part shown (fractions of the box; the figure grid's none: all)
    std::optional<std::array<int64_t, 4>> cells;      // ... its crop of the panel's plane (none: evaluated or sampled)
    std::optional<GridPlace> place;     // its own place, its cells then counted on over a periodic box's edge
    int level_lines = 0;                // the pieces of its line of another field
    std::string versus;                 // a difference panel's other output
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
    std::array<double, 2> origin{0, 0};             // the place of 'ext''s 0 (a panel with a place: its axes count from it)
    std::array<std::string, 2> names{"x", "y"};
    std::optional<double> hubble;
    size_t contours_begin = 0, contours_end = 0;    // its contour layers in GridResult::contours
    int vectors = -1;                               // its arrows in GridResult::vectors
    std::optional<explore::Overlay> voids;          // its voids in the panel's own pixels (1 per Mpc of the extent)
    double void_line = 1;                           // ... their lines (GridPanelSpec's)
    bool void_dark = false;
    int step = -1;                                  // a nested zoom's step
    std::string zoom_shown;
    explore::Square region{0, 1, 0, 1};
    std::vector<double> levels;                     // their levels (the bar's units; NaN: another field's)
    std::vector<ContourLabel> labels;               // their labels (picture pixels; only the saved figure draws them)
    int x0 = 0, y0 = 0;                             // its tile's top-left corner in the picture
    // the plane it is a part of: its cells and extent along both axes (none: a square evaluated), its cell along the axis
    std::array<int64_t, 2> of_n{0, 0};
    std::array<double, 4> of_ext{0, 1, 0, 1};
    int64_t index = 0;
    bool hires = false;                             // ... a slice stack's
    std::string strokes_key;                        // what its contour layers are made from
};
struct GridResult {
    GridRequest req;
    std::vector<uint8_t> rgb;
    int w = 0, h = 0, tile = 0, tile_h = 0, gap = 0, shown = 0;    // (a tile is tile x tile_h pixels)
    std::vector<PanelLabel> labels;
    std::vector<std::optional<GridPanelInfo>> panels;
    // one quantity in every panel (and one range), or a key that several share: its colour bar
    bool bar = false;
    std::string bar_cmap, bar_label, bar_key;
    double bar_lo = 0, bar_hi = 1;
    bool bar_log = false;
    int64_t bar_nodata = 0;
    std::vector<ContourLayer> contours;
    std::vector<ArrowLayer> vectors;                // the panels of vectors' arrows, each clipped to its tile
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
constexpr int64_t kFullVectorTile = 1024;      // a full-resolution save with panels of vectors, or with places of their own: its tiles at least this wide
// the grid's picture (runs on a worker thread; throws on a file that cannot be read)
// 'before_lines' gets the picture without its contour lines when some panel's are to be made
// (raised 'newer': left without them, lines_pending)
GridResult make_grid(const GridRequest& q, const std::function<void(const GridResult&)>& before_lines = {},
                     const std::atomic<bool>* newer = nullptr);
// what the last pictures' panels were made from is kept for the next one: let go of it (the bytes); 'on': keep little
int64_t grid_memo_held();
int64_t drop_grid_memo();
void cap_grid_memo(bool on);
// the line under the picture: the place along its two axes, the cell ('': none) and the value there
std::string readout_text(char x, double at_x, char y, double at_y, bool box, const std::string& cell, const std::string& value);
std::string run_name(const explore::OutputSet& o);       // its simulation's, else its folder's
std::string run_label(const explore::OutputSet& o);      // ... with the redshift: "TNG100-1-Dark · z = 0.00"
std::string value_text(double v, const std::string& field, const std::string& component, int dim, bool log);
// the cell of a panel's grid holding the map's place (choice 26), or its relative place when the place lies outside
// that panel's box
int64_t grid_index(const explore::OutputSet& o, int axis, double position, double rel);

class GridPanel : public QObject {
public:
    GridPanel(QVBoxLayout* box, QWidget* owner, std::function<GridContext()> context);
    ~GridPanel() override;

    // a panel's voids (explore_voids._panel_voids): its own catalogue's, or null (off, not applicable, asked for)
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
    QTableWidget* table_ = nullptr;
    QPushButton *fill_z_ = nullptr, *fill_f_ = nullptr, *fill_t_ = nullptr;
    std::vector<QWidget*> own_;                         // the figure grid's alone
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
