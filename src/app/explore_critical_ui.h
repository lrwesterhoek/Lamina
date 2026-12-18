// The Explore tab's critical points (tests/reference/gui/explore_critical.py, designed with Luuk on 15 Dec): the Overlays rows
// that find the shown field's minima, 1-saddles, 2-saddles and maxima (lamina critical in a helper process, cached per
// output, field and smoothing: the map's own by default, the voids' σ when asked or the map is not smoothed), draw them with a marker per kind, filter them by persistence or by the void
// catalogue's footprint-box rule, name the one under the mouse, and show their distributions (PDF and CDF of nu).
#pragma once
#include <QObject>

#include <chrono>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "explore_canvas.h"
#include "explore_voids_ui.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QProcess;
class QPushButton;
class QTimer;
class QToolButton;

namespace lamina::app {

class CritDistDialog;

struct CritPoints {                      // one kind's points
    std::vector<std::array<double, 3>> pos, eig;
    std::vector<double> nu, persistence;
    std::vector<bool> box;
    std::vector<bool> split;             // one of the grid's split points (critical.h Point::split): hidden unless asked
};
struct CritResult {
    std::string field, unit;             // unit: 'ln(1+delta)' | 'nu'
    double sigma = 0, box = 0;
    bool periodic = true;
    int64_t euler = 0;
    std::array<CritPoints, 4> kinds;     // minima, saddle1, saddle2, maxima
};
// lamina critical's JSON as the overlay uses it (throws on a malformed one)
CritResult read_critical(const boost::json::object& j);
// the map's field -> the field lamina finds the critical points of ('' for none)
std::string crit_field(const std::string& map_field);

class CritPanel : public QObject {
public:
    CritPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir);
    ~CritPanel() override;

    // the map shown (its output, field, place and smoothing g.smooth_mpc) and the voids' committed sigma (0 =
    // production): the points are smoothed at the map's σ unless "the voids' σ" is chosen or the map is not smoothed
    std::optional<CritLayer> layer(std::shared_ptr<const explore::OutputSet> o, const SliceGeom& g, double voids_sigma);
    std::string hover_text(double x, double y) const;          // the point under image (x, y), or ''
    bool searching() const { return proc_ != nullptr && !ahead_; }     // (not a search ahead)
    // the shown map's critical points found ahead while they are not ticked (true: started); ahead_done follows it
    bool ahead();
    std::function<void()> ahead_done;
    bool running() const { return proc_ != nullptr; }          // a search, asked for or ahead
    void stop_ahead() {                                        // a heavy job starts: a search ahead stops
        if (proc_ && ahead_) stop();
    }
    std::function<void()> changed;
    std::function<void(const std::string&)> status;
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)
    boost::json::object dump() const;
    QWidget* widget(const std::string& name) const;   // crit, crit_minima.., crit_persist, crit_box, crit_dist, crit_smooth

private:
    struct Entry {
        std::shared_ptr<CritResult> res;
        std::string error;
    };
    std::string key_of(const explore::OutputSet& o, const std::string& fld, double sigma) const;
    const Entry* entry() const;
    std::string why_not() const;
    void request();
    void start_search(const std::string& fld, const std::string& key);
    void done(int code);
    void stop();
    void note();
    void read_progress();                      // the search's 'lamina critical: progress F step (s)' lines
    std::string progress_text() const;         // '42% (smoothing), about 12 s left'
    double pick_sigma() const;
    std::vector<int64_t> rows(const CritResult& r, int kind) const;
    void refresh_dist();

    QWidget* owner_;
    std::string lamina_, cache_dir_;
    QFormLayout* form_;
    QCheckBox *tick_ = nullptr, *box_ = nullptr, *split_ = nullptr;
    std::array<QToolButton*, 4> kind_{};
    QDoubleSpinBox* persist_ = nullptr;
    QPushButton* dist_btn_ = nullptr;
    QLabel* note_ = nullptr;
    QComboBox* smooth_ = nullptr;              // 0: the map's smoothing (default), 1: the voids' σ
    QTimer* ticker_ = nullptr;                 // the note's progress and ETA while a search runs
    CritDistDialog* dialog_ = nullptr;

    std::shared_ptr<const explore::OutputSet> out_;
    std::optional<SliceGeom> geom_;
    double sigma_ = 0, voids_sigma_ = 0, map_sigma_ = 0;
    std::map<std::string, Entry> cache_;
    QProcess* proc_ = nullptr;
    bool ahead_ = false;                       // the search running is one ahead (ahead())
    std::string proc_key_;
    std::shared_ptr<const explore::OutputSet> proc_out_;
    std::string err_buf_;                      // the search's stderr so far
    double prog_ = 0;                          // its last progress (0..1) and the step it finished
    std::string prog_step_;
    double read_f_ = -1, read_s_ = 0;          // the share and seconds at the end of the grid's read (the ETA leaves it out)
    std::chrono::steady_clock::time_point t0_;
    std::vector<CritLayer::Point> shown_;      // the points drawn (image pixels), with their kind and row
    double reach_ = 3.0;
};

}  // namespace lamina::app
