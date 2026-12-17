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
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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
inline constexpr double kZoomMemoBytes = 1.5e9;         // explore.ZOOM_MEMO_BYTES

// the map's colours when the region was dragged (choice 32): the range in the bar's units and what it belongs to
struct ZoomColours {
    std::string field, component;
    bool log = false;
    std::pair<double, double> range{0, 1};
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
    std::optional<double> seconds;
    std::optional<ZoomColours> colours;
    std::shared_ptr<const explore::ZoomFields> fields;
    std::string where() const;               // 'x 10.00–20.00, y 5.00–15.00 Mpc'
    int64_t n0() const;                      // the plane's rows (along rest[0]) and columns
    int64_t n1() const;
};

class ZoomPanel : public QObject {
public:
    // the rows go on 'page' (the Zoom tab); 'repo' where the DTFE binaries are, 'data_root' the data folder (the ICs)
    ZoomPanel(QVBoxLayout* page, QWidget* owner, std::string repo, std::function<std::string()> data_root);
    ~ZoomPanel() override;

    std::string kind() const;                // 'view', 'point' or 'exact'
    void set_kind(const std::string& k);
    int res() const;
    bool stretch() const;                    // the zoom's own colour range (else the map's: choice 32)
    // a rectangle dragged on the map or on the zoom shown: evaluate it ('view' is the caller's: the canvas magnifies),
    // at the cells per side asked for, at least 'least_res' (a hi-res slice's own side)
    void dragged(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z,
                 std::optional<ZoomColours> colours, int least_res = 0);
    std::shared_ptr<const ZoomShot> shown() const { return shown_; }
    bool running() const { return running_; }
    void cancel();
    void load_ended(const std::string& why);   // the load a point zoom waited for failed or was cancelled
    // a zoom window carried from another output (explore_zoom._carry_zoom): shown on 'o' from memory (an exact zoom
    // first when 'exact_first'), else point values when its tessellation is loaded here; never an exact run. false:
    // neither (the caller magnifies the grid instead: Luuk's choice of 16 Dec)
    bool carry(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, bool exact_first);
    bool back();                             // one zoom level up, from memory (false: at the first level)
    void clear(const std::string& why = ""); // the slice again: the zoom (and its history) dropped, 'why' said
    void set_state(const std::string& text);
    void set_view_note(const std::string& text);   // the magnified picture's line ('' clears it)
    void set_buttons(bool view_zoomed, bool view_back);
    std::string state_text() const;
    QWidget* widget(const std::string& name) const;   // tests: kind_view, kind_point, kind_exact, res, stretch, ...
    void set_server(ServerPanel* s) { server_ = s; }
    void drop_point_memo();                  // a new tessellation load: point zooms of the last one go (exact ones stay)
    std::function<void(const std::string&)> answer;   // the line under the map (point values need the tessellation)

    std::function<void()> changed;           // the zoom shown changed (or went): draw the map
    std::function<void()> on_back;           // Back pressed (the canvas's view first, then a level up)
    std::function<void()> on_out;            // Zoom out pressed
    std::function<void(const std::string&)> status;
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)
    std::function<bool(const std::string&)> confirm_long;   // an exact zoom of over a minute (default a dialog)

private:
    struct Job;
    void point(std::shared_ptr<const explore::OutputSet> o, const explore::ZoomRegion& z, int depth,
               std::optional<ZoomColours> colours);
    void begin_progress();
    void finished(std::shared_ptr<ZoomShot> shot, const std::string& key);
    void failed(const std::string& why);
    void progress(const std::string& text);
    void show_shot(std::shared_ptr<ZoomShot> shot);
    void end_progress();
    std::shared_ptr<ZoomShot> memo_get(const std::string& key);
    void memo_put(const std::string& key, std::shared_ptr<ZoomShot> shot);
    void join();

    QWidget* owner_;
    std::string repo_;
    std::function<std::string()> data_root_;
    QRadioButton *view_ = nullptr, *point_ = nullptr, *exact_ = nullptr;
    QButtonGroup* kinds_ = nullptr;
    QSpinBox* res_ = nullptr;
    QCheckBox* stretch_ = nullptr;
    QPushButton *cancel_ = nullptr, *back_ = nullptr, *out_ = nullptr;
    QProgressBar* bar_ = nullptr;
    QLabel *time_ = nullptr, *state_ = nullptr;
    QTimer* tick_ = nullptr;

    std::shared_ptr<ZoomShot> shown_;
    std::vector<std::shared_ptr<ZoomShot>> history_;     // Back returns through these
    std::list<std::pair<std::string, std::shared_ptr<ZoomShot>>> memo_;   // most recent first
    std::shared_ptr<explore::ExactRun> run_;
    ServerPanel* server_ = nullptr;
    bool point_running_ = false;
    bool load_waiting_ = false;              // a point zoom waits for the tessellation's load
    std::shared_ptr<std::atomic<bool>> point_stop_;     // the point zoom going: its cancel flag
    std::thread thread_;
    bool running_ = false;
    std::chrono::steady_clock::time_point t0_;
};

// the key of a zoom kept in memory: the output AS IT IS ON DISK (its files' names, times, sizes and its sidecar), the
// slice, the region, the cells and the kind (explore_zoom._memo_key, _file_stamp)
std::string zoom_memo_key(const explore::OutputSet& o, const explore::ZoomRegion& z, bool exact);
// the zoom's plane of a field in the map's layout (rows: rest[0]) and units (explore_zoom._zoom_plane): nullopt when
// the zoom has no such field
std::optional<explore::Plane> zoom_field_plane(const ZoomShot& s, const std::string& name, const std::string& component);

}  // namespace lamina::app
