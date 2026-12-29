// The Explore tab's zoom (tests/reference/gui/explore_zoom.py ZoomMixin, reviewed: choices 31-33 of 15 Dec): the Zoom page --
// what a rectangle dragged on the map does (Magnify the picture, or Exact cell averages: DTFE / PS-DTFE run again on
// the region, square cells (31), as thick as the map's slab (33)), the cells across, Evaluate and the state line, for the
// map and the nested zoom (explore_nested_ui.cc) alike -- the exact run's thread, the steps zoomed on the map with their
// values, the zooms kept for a second look and the zoom on screen. The map's colours stay on the zoom (32) unless
// the Range is 'this zoom'.
// Point values (choice 34): the loaded tessellation (explore_server_ui.h) evaluated at 2 x 2 points per pixel.
#pragma once
#include <QObject>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore_zoom.h"
#include "view_line.h"

class QButtonGroup;
class QLabel;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QLayout;
class QTimer;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class ServerPanel;

inline constexpr const char* kZoomViewText = "Magnify";
inline constexpr const char* kZoomPointText = "Point values";
inline constexpr const char* kZoomExactText = "Exact cell averages";
inline constexpr int kZoomResDefault = 4096;            // explore.ZOOM_RES_DEFAULT
// An exact zoom's plan and what it takes: files looked at, and the program asked for its memory. Found on any thread;
// 'missed' on one that is not the window's: a file is needed that only that one may open (HDF5), so it has to ask itself
struct ExactAsk {
    explore::PlanOptions options;
    explore::ExactPlan plan;                 // (no 'cmd': its 'note' says why)
    std::string key;                         // zoom_memo_key of what it makes
    std::optional<explore::ZoomEstimate> estimate;
    std::optional<double> memory_gb;
    bool missed = false;
};
// 'known': the keys of the zooms in memory, for which nothing more is asked; 'question': a question may come first
ExactAsk ask_exact(const explore::OutputSet& o, const explore::ZoomRegion& z, const std::function<explore::PlanOptions()>& options,
                   const std::set<std::string>& known, const std::function<bool()>& question, bool window);

double zoom_keep_bytes();                               // the memory the zooms and the nested zoom's squares may hold

// The one window before a long zoom or build (what it takes, a run going beside it), or one whose memory may not fit;
// true: start. 'memory': what the zoom's program plans with (without it the memory counts beside a run alone)
bool start_ok(QWidget* owner, const std::string& title, explore::Takes takes, bool is_long,
              const std::function<std::optional<double>()>& memory = {});

// the map's colours when the region was dragged (choice 32): the range in the bar's units and what it belongs to
struct ZoomColours {
    std::string field, component;
    bool log = false;
    std::pair<double, double> range{0, 1};
    std::string mode;                        // what the range was made with: 'cube', 'slice' or 'fixed', the clip, the
    double clip = 0, smooth_mpc = 0;         // smoothing. Another choice: the range the map has with it
};

// one evaluated zoom: its region and its fields
struct ZoomShot {
    std::shared_ptr<const explore::OutputSet> out;
    explore::ZoomRegion region;              // a0, a1: the region as gridded (Mpc; cells without a box)
    int64_t i0 = 0;                          // the slab's first cell along the axis (zoom_plane's centre: index - i0)
    int sub = 1;                             // a point zoom's points per pixel along each side (34)
    std::string thinned;                     // what a point zoom's cap took away
    bool exact = true, memo = false, mass_weighted_map = false, ps = false;
    bool other_cells = false;                // point values, of an output made with lattice cells
    std::array<int64_t, 2> look_at{0, 0};    // a first look at a zoom of so many pixels ('fields': some of them), not a zoom itself
    std::optional<double> seconds;
    std::optional<ZoomColours> colours;
    std::shared_ptr<const explore::ZoomFields> fields;
    std::string where() const;               // 'x 10.00–20.00, y 5.00–15.00 Mpc'
    int64_t n0() const;                      // the plane's rows (along rest[0]) and columns
    int64_t n1() const;
    std::array<double, 4> window() const;    // zoom_window of its region
};

// an exact zoom of output o as it is planned, its values still to come
std::shared_ptr<ZoomShot> exact_shot(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, const explore::ExactPlan& plan);
// ... its run and its values, on a thread of the caller's; the run's folder is made for it and goes after it. 'z': the region as
// it was asked for. Nothing where the values are there, else why not ('': cancelled)
std::optional<std::string> run_exact_zoom(ZoomShot& shot, const explore::ZoomRegion& z, explore::PlanOptions options, explore::ExactRun& run,
                                          const std::function<void(const explore::ExactStep&)>& step);

// a zoom's region as fractions of its slice's picture, from its top left
std::array<double, 4> zoom_window(const explore::OutputSet& o, const std::array<int, 2>& rest, const std::array<double, 2>& a0,
                                  const std::array<double, 2>& a1);
// a part of the slice's picture as fractions of the picture of zoom 'z' (null: of the slice's)
std::array<double, 4> in_picture(const std::array<double, 4>& at, const ZoomShot* z);

// one step of the zoom on the map: the part of the slice it shows, and its values where it was evaluated
struct ZoomStep {
    int id = 0;
    std::array<double, 4> at{0, 0, 1, 1};    // fractions of the slice's picture, from its top left
    std::shared_ptr<ZoomShot> shot;          // its own values (none: magnified)
    std::shared_ptr<ZoomShot> base;          // the evaluated step it magnifies (none: the slice)
};

class ZoomPanel : public QObject {
public:
    // the rows go on 'page' (the Zoom tab)
    ZoomPanel(QVBoxLayout* page, QWidget* owner);
    ~ZoomPanel() override;

    boost::json::object state() const;       // what is remembered: the kind, the cells per side
    void restore_state(const boost::json::object& d);
    std::string kind() const;                // 'view', 'point' or 'exact'
    void set_kind(const std::string& k);
    int res() const;
    // a rectangle dragged on the map or on the zoom shown: evaluate it ('view' is the caller's: the canvas magnifies),
    // at the cells per side asked for, at least 'least_res' (a hi-res slice's own side). 'step' (Evaluate): the values
    // are that step's, else a new step's
    void dragged(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z,
                 std::optional<ZoomColours> colours, int least_res = 0, int step = 0);
    // ---- the steps: 0 the whole slice, then steps()[k - 1]
    const std::vector<ZoomStep>& steps() const { return steps_; }
    int at() const { return at_; }
    ZoomStep* step() { return at_ > 0 ? &steps_[size_t(at_ - 1)] : nullptr; }         // the one shown (null: the whole slice)
    const ZoomStep* step() const { return at_ > 0 ? &steps_[size_t(at_ - 1)] : nullptr; }
    void add_step(const std::array<double, 4>& at, std::shared_ptr<ZoomShot> base);   // after the one shown: those after it go
    void drop_step();                        // the one shown goes, those after it stay
    void set_at(int k) { at_ = k; }
    // the zoom that has just ended: evaluated on the step shown now; else back to where the map was
    bool of_step_shown() const { return step() && before_ == step()->id; }
    void stand_back() { at_ = place(before_); }
    void set_steps(std::vector<ZoomStep> steps, int at) { steps_ = std::move(steps), at_ = at; }
    void clear_steps() { steps_.clear(), at_ = 0; }
    void stand_at(const std::array<double, 4>& at);    // on the step of this part of the slice (none has it: a new one)
    // the output read again: the values of its files as they were are this one's, others go
    void renew(const std::shared_ptr<const explore::OutputSet>& o);
    void forget_values();                    // of every step and of the zooms kept: their files are others now
    void show(std::shared_ptr<ZoomShot> shot, const std::string& text = "");         // this zoom on the map (null: the slice)
    // a zoom in memory of this output as it is on disk now, on this slice and region (null: none): of this kind and
    // size first, else of any
    std::shared_ptr<const ZoomShot> find(const explore::OutputSet& o, const explore::ZoomRegion& z, bool exact) const;
    bool holds(const explore::ZoomFields* f) const;    // the values are in held_bytes
    std::shared_ptr<const ZoomShot> shown() const { return shown_; }
    std::shared_ptr<ZoomShot> shown_shot() const { return shown_; }
    bool running() const { return running_; }
    bool planning() const { return planning_; }        // an exact zoom's plan is being made: no run yet
    std::optional<ViewLine::Run> run() const;          // what runs (or waits for its tessellation), as the line over the map says it
    void cancel();
    void load_ended();                       // the load a point zoom waited for failed or was cancelled
    // a zoom window carried from another output (explore_zoom._carry_zoom): shown on 'o' from memory (an exact zoom
    // first when 'exact_first'), else, with 'points', point values when its tessellation is loaded here; never an exact
    // run. false: neither (the caller magnifies the grid instead: Luuk's choice of 16 Dec)
    bool carry(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, bool exact_first, bool points = true,
               std::optional<ZoomColours> colours = std::nullopt);
    bool carrying() const { return running_ && carried_; }   // the point values of a carried window are on their way
    void drop_carried();                     // ... not wanted any more: ended without a word
    // whose line stands there: the panel's own, or that of a window kept from another output or slice
    enum class Line { own, kept };
    void set_state(const std::string& text, Line line = Line::own);
    void drop_kept_line();                         // a kept window's line goes, another stays
    void set_evaluate(const std::string& why);     // why Evaluate does nothing now ('': it does)
    void set_nested(bool on);                      // the nested zoom in the map's place: its rows, its own line
    void add_nested(QLayout* rows, QLabel* line);  // ... which GridPanel fills
    void set_away(const std::string& why);         // another view in the map's place: nothing to drag on ('': there is)
    void need_tessellation();                // Point values are chosen: its group opens where it does not load by itself
    void head_for();                         // this page is open with Point values chosen: a ready tessellation loaded ahead
    std::string state_text() const;
    QWidget* widget(const std::string& name) const;   // tests: kind_view, kind_point, kind_exact, res, ...
    void set_server(ServerPanel* s) { server_ = s; }
    double held_bytes() const;               // the zooms in memory: the one shown, the steps', those for a second look
    // of those for a second look that no step has, the oldest until 'bytes' are free; of the steps not shown the nearest
    // 'levels' keep their values. Bytes freed
    double let_go(double bytes, size_t levels = SIZE_MAX);
    std::function<double()> nested_held;     // the nested zoom's squares, under the same limit
    std::function<void(double)> nested_let_go;
    void drop_point_memo();                  // a new tessellation load: point zooms of the last one go (exact ones stay)
    // point values need the tessellation first: the line under the map has its button, 'again' evaluates them then
    std::function<void(std::function<void()> again)> wanting;

    std::function<void()> changed;           // the zoom shown changed (or went): draw the map
    // a first look at the point zoom going on (ZoomShot::look_at), to be shown until it has ended ('changed')
    std::function<void(std::shared_ptr<const ZoomShot>)> first_look;
    std::function<void()> run_changed;       // run() says something else
    std::function<void()> changed_steps;     // a step lost its values
    std::function<bool(const ZoomShot&)> fits;    // its region is a part of the slices on the map now (their box and axis)
    std::function<void()> on_evaluate;       // Evaluate pressed
    std::function<void()> on_choice;         // another kind or size
    std::function<void(const std::string&)> status;

private:
    void point(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, int step,
               std::optional<ZoomColours> colours);
    void exact(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, int step, std::optional<ZoomColours> colours);
    std::set<std::string> kept_keys() const;
    // the plan is there: from memory, or asked about and run
    void planned(ExactAsk a, std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, int step, std::optional<ZoomColours> colours);
    void stop_planning();
    void begin_progress();
    void say_run(const std::string& text);
    void finished(std::shared_ptr<ZoomShot> shot, const std::string& key, int step);
    void failed(const std::string& why);     // ('': cancelled)
    void ended_quietly();                    // a carried window's evaluation nobody wants any more has ended
    void progress(const explore::ExactStep& s);
    void show_shot(std::shared_ptr<ZoomShot> shot, int step);
    int place(int id) const;                 // of the step with this id: its place in at() (0: none has it)
    void sync_rows();                        // the rows of an evaluated zoom: where one is chosen
    void say_shown();
    void chosen();                           // another kind or size
    void drop_farthest();                    // the values of the step farthest from the one shown
    void end_progress();
    std::shared_ptr<ZoomShot> memo_get(const std::string& key);
    void memo_put(const std::string& key, std::shared_ptr<ZoomShot> shot);
    void trim();
    void join();

    QWidget* owner_;
    QRadioButton *view_ = nullptr, *point_ = nullptr, *exact_ = nullptr;
    QButtonGroup* kinds_ = nullptr;
    QSpinBox* res_ = nullptr;
    QPushButton* evaluate_ = nullptr;
    bool nested_ = false;
    std::string away_;
    std::string no_evaluate_;
    QLabel* state_ = nullptr;
    QWidget* nested_rows_ = nullptr;
    QLabel* nested_line_ = nullptr;
    QTimer* tick_ = nullptr;
    std::string run_text_;
    std::optional<double> run_about_;        // the seconds it was expected to take
    int run_done_ = 0, run_total_ = 0;
    bool cancelling_ = false;

    Line line_ = Line::own;
    std::shared_ptr<ZoomShot> shown_;
    std::vector<ZoomStep> steps_;
    int at_ = 0, ids_ = 0;
    int from_ = 0, before_ = 0;              // the step shown (its id): as the rectangle was dragged; as its zoom ended
    std::shared_ptr<const explore::OutputSet> read_;      // the output shown as last read (renew)
    std::list<std::pair<std::string, std::shared_ptr<ZoomShot>>> memo_;   // most recent first
    std::shared_ptr<explore::ExactRun> run_;
    ServerPanel* server_ = nullptr;
    bool point_running_ = false;
    bool planning_ = false;                  // running_, but only an exact zoom's plan is being made
    std::atomic<uint64_t> plan_no_{0};
    bool carried_ = false, dropped_ = false; // the point zoom going is a carried window's; it is dropped
    std::function<void()> next_;             // a rectangle dragged meanwhile: evaluated once that one has ended
    bool load_waiting_ = false;              // a point zoom waits for the tessellation's load
    int asked_ = 0;                          // the zooms asked for so far: only the last one waits
    bool asking_ = false;                    // the question before a long run is open
    std::shared_ptr<std::atomic<bool>> point_stop_;     // the point zoom going: its cancel flag
    std::thread thread_;
    bool running_ = false;
    std::chrono::steady_clock::time_point t0_;
};

// the key of a zoom kept in memory: the output AS IT IS ON DISK (its files' names, times, sizes and its sidecar), the
// slice, the region, the cells and the kind (explore_zoom._memo_key, _file_stamp), and the snapshot and the initial
// conditions chosen by hand (ServerPanel::chosen)
std::string zoom_memo_key(const explore::OutputSet& o, const explore::ZoomRegion& z, bool exact,
                          const std::pair<std::string, std::string>& chosen);
// the zoom's plane of a field in the map's layout (rows: rest[0]) and units (explore_zoom._zoom_plane): nullopt when
// the zoom has no such field
std::optional<explore::Plane> zoom_field_plane(const ZoomShot& s, const std::string& name, const std::string& component);

}  // namespace lamina::app
