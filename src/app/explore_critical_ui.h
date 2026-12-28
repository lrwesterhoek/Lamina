// The Explore tab's critical points (tests/reference/gui/explore_critical.py, designed with Luuk on 15 Dec): the Overlays rows
// that find the shown field's minima, 1-saddles, 2-saddles and maxima (lamina critical in a helper process, cached per
// output, field and smoothing: the map's own by default, the voids' when asked or the map is not smoothed), draw them with a marker per kind, filter them by persistence or by the void
// catalogue's footprint-box rule, name the one under the mouse, and show their distributions (PDF and CDF of nu).
#pragma once
#include <QObject>

#include <chrono>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "explore_canvas.h"
#include "explore_voids_ui.h"
#include "overlay_search.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLayout;
class QPushButton;
class QTimer;
class QToolButton;

namespace lamina::app {

class CritDistDialog;

struct CritPoints {                      // one kind's points
    std::vector<std::array<double, 3>> pos, eig;
    std::vector<double> nu, persistence;
    std::vector<bool> box;
    std::vector<bool> split;             // one of the grid's split points (critical.h Point::split): not drawn
    std::array<std::vector<int32_t>, 3> along;     // the points in order of their position along each axis
    // the points within 'reach' of a plane (periodic in 'box', 0: not), in their own order
    std::vector<int64_t> within(int axis, double position, double reach, double box) const;
};
struct CritResult {
    std::string field, unit;             // unit: 'ln(1+delta)' | 'nu'
    double sigma = 0, box = 0;
    bool periodic = true;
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
    // the standard one): the points are smoothed as the map unless "the voids" is chosen or the map is not smoothed
    std::optional<CritLayer> layer(std::shared_ptr<const explore::OutputSet> o, const SliceGeom& g, double voids_sigma);
    std::string hover_text(double x, double y) const;          // the point under image (x, y), or ''
    bool searching() const { return search_ && !ahead_; }      // (not a search ahead)
    // the critical points likely asked for next, found ahead: not ticked, the shown map's; ticked, those one step of the
    // map's smoothing away ('step', Mpc) and those of 'next' (the output the next step of the Redshift menu shows, null:
    // none). True: some are searched for; ahead_done follows it
    bool ahead(std::shared_ptr<const explore::OutputSet> next, double step);
    std::function<void()> ahead_done;
    bool running() const { return search_ != nullptr; }        // a search, asked for or ahead
    void stop_ahead(bool memory = false);                      // a search ahead stops; 'memory': it is short, not again for a minute
    std::function<void()> asked;                               // a search the person waits for starts
    int64_t let_go();                                          // memory is short: the points not shown (bytes)
    void set_away(const std::string& why);                     // another view in the map's place, which draws none ('': the map)
    std::function<void()> changed;
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)
    boost::json::object state() const;                         // what is remembered: the tick, its options
    void restore_state(const boost::json::object& d, bool tick);      // 'tick': of the output remembered, so its tick too
    boost::json::object dump() const;
    QWidget* widget(const std::string& name) const;   // crit, crit_minima.., crit_persist, crit_box, crit_dist, crit_smooth

private:
    struct Entry {
        std::shared_ptr<CritResult> res;
        std::string error;
        double bytes = 0;
        int64_t used = 0;                      // when it was shown last (uses_)
    };
    struct Target {                            // a search: the grid of an output's field and its smoothing
        std::shared_ptr<const explore::OutputSet> out;
        std::string fld, grid;                 // grid: '' for the output's own of the field
        double sigma = 0;
        std::string why;                       // why it has no critical points ('' where it can)
        std::string key;
    };
    Target target(std::shared_ptr<const explore::OutputSet> o, double sigma) const;    // the shown map's field in o
    const Entry* entry() const;
    std::string why_not() const;
    void show_rows();                          // the tick; the options' rows: shown, enabled
    double need_gb(const Target& t) const;
    void request();
    void start_search(const Target& t, bool agreed = false);
    void ended(const std::shared_ptr<OverlaySearch>& s);
    void stop();
    void keep(const std::string& key, Entry e);
    void note();
    std::string progress_text() const;         // '42%, about 12 s left'
    double pick_sigma() const;
    void set_unit(const std::string& fld);     // the persistence limit of the field's unit
    bool kept_point(const CritPoints& p, int kind, size_t i) const;    // the rows' filter
    std::vector<int64_t> rows(const CritResult& r, int kind) const;
    const std::array<int64_t, 4>& counts(const std::shared_ptr<CritResult>& r) const;      // how many rows() has of each kind
    void refresh_dist();

    QWidget* owner_;
    std::string lamina_, cache_dir_;
    QFormLayout* form_;
    std::string away_;
    std::vector<QLayout*> rows_;               // the options' rows below the tick's own
    QCheckBox *tick_ = nullptr, *box_ = nullptr;
    std::array<QToolButton*, 4> kind_{};
    QDoubleSpinBox* persist_ = nullptr;
    int unit_ = 0;                             // persist_ is in 0: ln(1+δ), 1: σ
    std::array<double, 2> cut_{0, 0};          // the limit of the other unit (0: any)
    QPushButton* dist_btn_ = nullptr;
    QLabel* note_ = nullptr;
    QComboBox* smooth_ = nullptr;              // 0: the map's smoothing (default), 1: the voids'
    QTimer* ticker_ = nullptr;                 // the note's progress and ETA while a search runs
    CritDistDialog* dialog_ = nullptr;

    std::shared_ptr<const explore::OutputSet> out_;
    std::optional<SliceGeom> geom_;
    double sigma_ = 0, voids_sigma_ = 0, map_sigma_ = 0;
    int sigma_way_ = 1;                        // the way the map's smoothing was last stepped
    Target now_;                               // the shown map's, at sigma_
    std::map<std::string, Entry> cache_;
    int64_t uses_ = 0;
    std::map<std::string, double> ahead_not_;  // keys not tried ahead (again) before this time: one that failed never
    std::shared_ptr<OverlaySearch> search_;    // the search going, what it finds
    std::shared_ptr<Entry> found_;
    Target search_for_;
    bool ahead_ = false;                       // it is one ahead that nobody waits for
    double last_asked_ = -1e9;                 // when one was last asked for (a box held down asks for many)
    OverlaySearcher* searcher_ = nullptr;
    std::chrono::steady_clock::time_point t0_;
    std::optional<times::Expected> est_;
    struct Counted {                           // counts()' last answer and what it was for
        std::weak_ptr<CritResult> res;
        double cut = 0;
        bool box = false;
        std::array<int64_t, 4> n{};
    };
    mutable Counted counted_;
    std::string dist_of_;                      // what the distributions were last made of
    std::vector<CritLayer::Point> shown_;      // the points drawn (image pixels), with their kind and row
    double reach_ = 3.0;
};

}  // namespace lamina::app
