// The Explore tab's voids (tests/reference/gui/explore_voids.py, reviewed): the Overlays rows that find a 3D output's voids
// (lamina voids --json in a helper process, one at a time, cached per output, density file stamp and smoothing),
// choose which are drawn (ellipsoids, spheres of R_v or both, a size range and -- Luuk's choice 28
// -- a depth: only voids with delta_min at or below it) and give the map its outlines, the centres' marks and the shown
// field's own extrema (the catalogue's), and the void under a click.
#pragma once
#include <QApplication>
#include <QObject>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>

#include <boost/json.hpp>

#include "../analysis/explore_voids.h"
#include "explore_canvas.h"
#include "overlay_search.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLayout;
class QPushButton;
class QTimer;
class QWidget;

namespace lamina::app {

class VoidSigmaBox;
class VoidDepthBox;

// where the shown map lies: the plane's axis and position along it (Mpc), its two axes, their extent (Mpc), the
// picture's size (image pixels), half the slab along the normal, the field, and how the map is smoothed
struct SliceGeom {
    int axis = 0;
    double position = 0;
    std::array<int, 2> rest{1, 2};
    std::array<double, 2> lo{0, 0}, hi{1, 1};
    double n0 = 1, n1 = 1, half = 0.5;
    std::string field, family;       // the map's field and its derivatives' family ('mean', 'stream' or '')
    double smooth_mpc = 0;
    bool smooth3d = false, compared = false;
    std::optional<std::array<std::array<double, 2>, 2>> seen;      // the part on screen (Mpc, lowest and highest), where it is known
};

// explore.heavy_ok: a heavy action (a void or critical-point search) started beside a DTFE run can push the run into
// swap or get it killed (its auto-tuner budgets only from the memory free at its own start). True when no run is
// going, or need_gb fits the free memory with 4 GB to spare; else asks (confirm, default a dialog).
bool heavy_ok(QWidget* owner, const std::string& title, std::optional<double> need_gb,
              const std::function<bool(const std::string&, const std::string&)>& confirm);
// lamina-app --explore-steps sets this: it answers every heavy_ok question (title, text) in place of the hooks and the
// dialog, so a test run beside a real DTFE run never waits on a dialog nobody sees. Unset in the app
extern std::function<bool(const std::string&, const std::string&)> heavy_ok_test_answer;

// a search of whole_s seconds ahead of the tick, begun since_s ago, that is asked for now: whether one started again at
// the normal priority ends sooner
bool ahead_lags(double whole_s, double since_s);
// the answers of the searches kept by the overlays' panels, over their limit: the one used longest ago goes first
constexpr double kKeptSearchBytes = 256e6;
// what a row under Overlays says of one, for a preset: that one has no tick beside it ("...: tick again to start")
std::string preset_words(std::string row);

class VoidsPanel : public QObject {
public:
    // the rows go into 'form' (the Overlays tab); 'lamina' the program, 'cache_dir' its catalogues' folder
    VoidsPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir);
    ~VoidsPanel() override;

    void set_output(std::shared_ptr<explore::OutputSet> o);    // the output shown (a search when ticked)
    void set_compared(bool on);                                // the map shows a comparison: no voids on it
    // the overlay for this map (nullopt: off, not applicable, not found yet)
    std::optional<VoidLayer> layer(const SliceGeom& g);
    // a click at image (x, y): the void there is chosen, else none is (true when one was hit)
    bool click(double x, double y);
    std::string line() const;                                  // the void chosen: its line ('': none is)
    std::optional<VoidMark> mark() const;                      // ... and its outlines of the last layer()
    std::optional<std::array<double, 3>> picked_centre() const;         // ... and its centre (Mpc)
    std::string hover_text(double x, double y) const;          // the void under image (x, y), short, or ''
    double sigma_now() const { return sigma_now_; }            // the committed smoothing (0: production)
    bool searching() const;                                    // (not a search ahead)
    std::string search_text() const;                           // ... how far one is ('': none)
    // the catalogue likely asked for next, found ahead: not ticked, the shown output's; ticked, that of 'next' (the
    // output the next step of the Redshift menu shows, null: none). True: one is searched for; ahead_done follows it
    bool ahead(std::shared_ptr<const explore::OutputSet> next);
    std::function<void()> ahead_done;
    bool running() const { return search_ != nullptr; }        // a search, asked for or ahead
    // the search running stops where nobody waits for it; 'memory': it is short, not tried again for a minute
    void stop_ahead(bool memory = false);
    std::function<void()> asked;                               // a search the person waits for starts
    std::function<bool()> map_coming;                          // the output's map is drawn before its voids are searched for
    int64_t let_go();                                          // memory is short: the catalogues not shown (bytes)
    // a heavy job starts (explore_voids.stop_void_search: a catalogue search costs ~80 B per cell): the search stops and
    // the grid panels' queue is forgotten; the map's own search stopped is said under the rows (the next tick or output
    // change asks again)
    void stop_search();

    std::function<void()> changed;                             // the overlay changed: redraw
    std::function<void()> noted;                               // state_text() may have changed
    std::function<void()> picked;                              // another void is chosen, or none
    // the density smoothed in 3D at sigma: nullopt when it is the field shown, '' when it can be shown, else why not
    std::function<std::optional<std::string>(double sigma)> density_state;
    std::function<void(double sigma)> show_density;
    void density_button();                                     // (the settings of the map changed)
    std::function<bool(const std::string&)> confirm;           // a long search: ask (default a dialog)
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)

    // the voids drawn on the map now as a CSV table (tools/void_outlines.write_csv + the drawn ellipsoid's columns);
    // the path written; throws when no outline is drawn or the file cannot be written
    std::string write_csv(const std::string& path) const;
    bool outlines_shown() const;                               // outlines or marks on the map now
    boost::json::object dump() const;                          // tests
    QWidget* widget(const std::string& name) const;            // voids, shape, sigma, rmin, rmax, depth, density

    // the 3D view (explore_3d_ui): the catalogue the rows draw (null: off, not found yet), its key, its rows in the
    // Sizes range, how they are drawn, the inspected row
    std::shared_ptr<const explore::VoidCatalogue> shown_catalogue() const;
    // the catalogue is needed, ticked or not: by a 3D preset, or by a map's, which draws the void it is about itself
    enum Needs { solid = 1, map = 2 };
    void want(bool on, Needs by = solid);
    void try_again();                          // a search stopped, refused or failed before is made again
    bool needed(Needs by) const;                               // ticked, or needed by that one
    std::string shown_key() const;
    std::string state_text() const;                            // why no void is drawn ('' where some are)
    std::vector<int64_t> shown_rows() const;
    void hide(bool on) { hidden_ = on; }                       // the map draws none, and a click there chooses none
    std::string drawn_as() const;                              // 'ellipsoid', 'sphere' or 'largest' (void_set)
    bool ellipsoids() const { return drawn_as() == "ellipsoid"; }
    bool largest() const { return drawn_as() == "largest"; }
    bool dashed() const;                                       // R_v dashed beside the ellipsoids, R_eff beside R_v
    void restore_old(const boost::json::object& d);            // settings saved with the tick for the dashed radius
    std::optional<int64_t> picked_row() const;
    void pick_row(int64_t row);                                // inspect this row (as a click on its outline)
    void unpick();
    std::string info(int64_t row, bool short_text) const;      // void_info of the shown catalogue's row
    // a figure grid panel's voids (explore_voids._panel_voids): its own output's catalogue at the committed smoothing,
    // the rows in the Sizes range, the shape chosen; a catalogue not found yet is asked for (queued: one search at a
    // time, the map's own first; 'changed' follows its arrival). Null when off, not applicable or not found yet.
    std::shared_ptr<const explore::VoidSet> panel_set(std::shared_ptr<const explore::OutputSet> o);
    int queued() const { return int(queue_.size()); }          // tests: grid panels' catalogues waiting

private:
    struct Entry {
        std::shared_ptr<explore::VoidCatalogue> cat;
        std::string error;
        double bytes = 0;
        int64_t used = 0;                                      // when it was shown last (uses_)
    };
    std::string key_of(const explore::OutputSet& o, double sigma) const;
    const Entry* entry() const;                                // the shown output's, at the committed smoothing
    std::optional<int64_t> pick(double x, double y) const;     // the row under image (x, y): outlines, then marks
    void request();                                            // the shown output's catalogue
    // output o's catalogue; 'queued' (a grid panel's): waits for the search running instead of stopping it, and asks
    // nothing (the map's own search asked for this smoothing)
    void request_for(std::shared_ptr<const explore::OutputSet> o, bool queued);
    void next();                                               // the next catalogue a grid panel waits for
    double cells_of(const explore::OutputSet& o, double sigma) const;     // a smoothing (0: production) in cells of its grid
    void start_search(std::shared_ptr<const explore::OutputSet> o, const std::string& key, bool queued, double sigma,
                      bool agreed = false);
    void ended(const std::shared_ptr<OverlaySearch>& s);
    void stop();
    void keep(const std::string& key, Entry e);
    std::string why_not() const;                               // why this map can have no voids ('' when it can)
    void show_rows();                                          // the options' rows: shown, enabled
    void show_picked();
    void drop_hidden();                                        // a void chosen that the rows leave out now: chosen no more
    void sync();                                               // the rows, the tick's tip, the sigma box's grid
    void note();
    void count_note();
    void sigma_commit();
    std::vector<int64_t> rows(const explore::VoidCatalogue& c) const;
    const std::vector<bool>& sample(const explore::VoidCatalogue& c) const;    // the voids that shape draws, of every size

    QWidget* owner_;
    std::string lamina_, cache_dir_;
    std::vector<QLayout*> rows_;           // the options' rows below the tick's own
    QCheckBox* tick_ = nullptr;
    QComboBox* shape_ = nullptr;
    VoidSigmaBox* sigma_ = nullptr;
    QDoubleSpinBox *rmin_ = nullptr, *rmax_ = nullptr;
    VoidDepthBox* depth_ = nullptr;
    QPushButton* density_ = nullptr;
    QLabel *note_ = nullptr, *count_ = nullptr, *info_ = nullptr;
    QTimer *tick_timer_ = nullptr, *pause_ = nullptr;
    QFormLayout* form_;

    std::shared_ptr<explore::OutputSet> out_;
    bool compared_ = false, hidden_ = false;
    int wanted_ = 0;                           // (Needs)
    bool on() const;                                           // ticked, or wanted by a preset
    double sigma_now_ = 0, sigma_back_ = 0;                    // the committed smoothing (0: production)
    int sigma_way_ = 0;                                        // the way it was last stepped (0: typed)
    std::string refused_;
    bool asking_ = false;                                      // whether a long search may start: nothing ahead meanwhile
    std::map<std::string, Entry> cache_;
    int64_t uses_ = 0;
    std::map<std::string, double> ahead_not_;                  // keys not tried ahead (again) before this time: one that
                                                               // failed never, one that had no room a while later
    std::set<std::string> no_room_;                            // let go of for others (keep) while this map is shown: not
                                                               // found ahead again
    std::shared_ptr<OverlaySearch> search_;                    // the search going
    std::shared_ptr<Entry> found_;                             // what it finds
    std::string search_key_;
    std::shared_ptr<const explore::OutputSet> search_out_;
    bool search_queued_ = false;                               // it is a grid panel's
    double search_sigma_ = 0;                                  // its smoothing (0: production)
    double last_asked_ = -1e9;                                 // when one was last asked for (a box held down asks for many)
    OverlaySearcher* searcher_ = nullptr;
    bool map_first_ = false;                                   // the output's map is on its way: the search follows it
    QTimer* map_wait_ = nullptr;
    bool ahead_ = false;                                       // it is one ahead that nobody waits for
    std::vector<std::shared_ptr<const explore::OutputSet>> queue_;      // grid panels' outputs waiting, in order
    double t0_ = 0;
    std::optional<times::Expected> est_;
    // the last overlay: its outlines and marks (picks), the geometry it was made for
    std::optional<SliceGeom> geom_;
    explore::Overlay shown_;
    int64_t shown_w_ = 0;                                               // the picture's larger side (pick reach)
    std::optional<std::pair<std::string, int64_t>> picked_;             // (catalogue key, row)
};

}  // namespace lamina::app
