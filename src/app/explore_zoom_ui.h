// The Explore tab's zoom (tests/reference/gui/explore_zoom.py ZoomMixin, reviewed: choices 31-33 of 15 Dec): the Zoom page --
// what a rectangle dragged on the map does (Magnify the picture, or Exact cell averages: DTFE / PS-DTFE run again on
// the region, square cells (31), as thick as the map's slab (33)), the cells across, Cancel, Back, Zoom out, the
// progress and the state line -- the exact run's thread, the zooms kept in memory (Back, a repeated drag) and the zoom
// on screen. The map's colours stay on the zoom (32) unless 'Stretch the colours to the zoom' is ticked.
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
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore_zoom.h"

class QButtonGroup;
class QCheckBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QTimer;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class ServerPanel;

inline constexpr const char* kZoomViewText = "Magnify";
inline constexpr const char* kZoomPointText = "Point values";
inline constexpr const char* kZoomExactText = "Exact cell averages";
inline constexpr int kZoomResDefault = 4096;            // explore.ZOOM_RES_DEFAULT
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
    int depth = 1;
    int sub = 1;                             // a point zoom's points per pixel along each side (34)
    std::string thinned;                     // what a point zoom's cap took away
    bool exact = true, memo = false, mass_weighted_map = false, ps = false;
    bool other_cells = false;                // point values, of an output made with lattice cells
    std::optional<double> seconds;
    std::optional<ZoomColours> colours;
    std::shared_ptr<const explore::ZoomFields> fields;
    std::string where() const;               // 'x 10.00–20.00, y 5.00–15.00 Mpc'
    int64_t n0() const;                      // the plane's rows (along rest[0]) and columns
    int64_t n1() const;
};

class ZoomPanel : public QObject {
public:
    // the rows go on 'page' (the Zoom tab)
    ZoomPanel(QVBoxLayout* page, QWidget* owner);
    ~ZoomPanel() override;

    boost::json::object state() const;       // what is remembered: the kind, the cells per side, the stretch
    void restore_state(const boost::json::object& d);
    std::string kind() const;                // 'view', 'point' or 'exact'
    void set_kind(const std::string& k);
    int res() const;
    int back_levels() const { return int(history_.size()); }
    bool stretch() const;                    // the zoom's own colour range (else the map's: choice 32)
    // a rectangle dragged on the map or on the zoom shown: evaluate it ('view' is the caller's: the canvas magnifies),
    // at the cells per side asked for, at least 'least_res' (a hi-res slice's own side)
    void dragged(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z,
                 std::optional<ZoomColours> colours, int least_res = 0);
    std::shared_ptr<const ZoomShot> shown() const { return shown_; }
    bool running() const { return running_; }
    void cancel();
    void load_ended();                       // the load a point zoom waited for failed or was cancelled
    // a zoom window carried from another output (explore_zoom._carry_zoom): shown on 'o' from memory (an exact zoom
    // first when 'exact_first'), else, with 'points', point values when its tessellation is loaded here; never an exact
    // run. false: neither (the caller magnifies the grid instead: Luuk's choice of 16 Dec)
    bool carry(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, bool exact_first, bool points = true,
               std::optional<ZoomColours> colours = std::nullopt);
    bool carrying() const { return running_ && carried_; }   // the point values of a carried window are on their way
    void drop_carried();                     // ... not wanted any more: ended without a word
    bool back();                             // one zoom level up, from memory (false: at the first level)
    void clear(const std::string& why = ""); // the slice again: the zoom (and its history) dropped, 'why' said
    // whose line stands there: the panel's own, the magnified picture's, or that of a window kept from another output
    enum class Line { own, magnified, kept, kept_magnified };
    void set_state(const std::string& text, Line line = Line::own);
    void set_view_note(const std::string& text, bool kept = false);   // the magnified picture's line ('' clears it)
    void drop_kept_line();                         // a kept window's line goes, another stays
    void set_buttons(bool back, bool whole);       // Back, Whole slice: whether each has something to leave
    void set_3d(bool on);                          // the 3D view in the map's place: nothing to drag on
    void set_own_range(const std::string& why);    // why a range of the zoom's own has no effect ('': it has)
    void need_tessellation();                // Point values are chosen: its group opens where it does not load by itself
    std::string state_text() const;
    QWidget* widget(const std::string& name) const;   // tests: kind_view, kind_point, kind_exact, res, stretch, ...
    void set_server(ServerPanel* s) { server_ = s; }
    double held_bytes() const;               // the zooms in memory: the one shown, Back's levels, those for a second look
    // of those for a second look that are neither shown nor a level of Back, the oldest until 'bytes' are free; Back
    // keeps its last 'levels'. Bytes freed
    double let_go(double bytes, size_t levels = SIZE_MAX);
    std::function<double()> nested_held;     // the nested zoom's squares, under the same limit
    std::function<void(double)> nested_let_go;
    void drop_point_memo();                  // a new tessellation load: point zooms of the last one go (exact ones stay)
    std::function<void(const std::string&)> answer;   // the line under the map (point values need the tessellation)

    std::function<void()> changed;           // the zoom shown changed (or went): draw the map
    std::function<void()> on_back;           // Back pressed (the canvas's view first, then a level up)
    std::function<void()> on_out;            // Whole slice pressed
    std::function<void(const std::string&)> status;

private:
    struct Job;
    void point(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, int depth,
               std::optional<ZoomColours> colours);
    void begin_progress();
    void finished(std::shared_ptr<ZoomShot> shot, const std::string& key);
    void failed(const std::string& why);
    void ended_quietly();                    // a carried window's evaluation nobody wants any more has ended
    void progress(const explore::ExactStep& s);
    void show_shot(std::shared_ptr<ZoomShot> shot);
    void sync_rows();                        // the rows of an evaluated zoom: where one is chosen or shown
    void say_level();
    void end_progress();
    std::shared_ptr<ZoomShot> memo_get(const std::string& key);
    void memo_put(const std::string& key, std::shared_ptr<ZoomShot> shot);
    void trim();
    void join();

    QWidget* owner_;
    QRadioButton *view_ = nullptr, *point_ = nullptr, *exact_ = nullptr;
    QButtonGroup* kinds_ = nullptr;
    QSpinBox* res_ = nullptr;
    QCheckBox* stretch_ = nullptr;
    QPushButton *cancel_ = nullptr, *back_ = nullptr, *out_ = nullptr;
    bool can_back_ = false, can_out_ = false, in_3d_ = false;
    std::string no_stretch_;
    QProgressBar* bar_ = nullptr;
    QLabel *time_ = nullptr, *state_ = nullptr;
    QTimer* tick_ = nullptr;

    Line line_ = Line::own;
    std::shared_ptr<ZoomShot> shown_;
    std::vector<std::shared_ptr<ZoomShot>> history_;     // Back returns through these
    std::list<std::pair<std::string, std::shared_ptr<ZoomShot>>> memo_;   // most recent first
    std::shared_ptr<explore::ExactRun> run_;
    ServerPanel* server_ = nullptr;
    bool point_running_ = false;
    bool carried_ = false, dropped_ = false; // the point zoom going is a carried window's; it is dropped
    std::function<void()> next_;             // a rectangle dragged meanwhile: evaluated once that one has ended
    bool load_waiting_ = false;              // a point zoom waits for the tessellation's load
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
