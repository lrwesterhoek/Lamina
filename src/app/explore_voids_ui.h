// The Explore tab's voids: the Overlays rows that find a 3D output's voids
// (lamina voids --json in a helper process, one at a time, cached per output, density file stamp and smoothing),
// choose which are drawn (a size range and a depth: only voids with delta_min at or below it) and how (each in its own
// shape, as its whole basin or as an ellipsoid; shaded by a property; with arrows), and give the map its shapes, the
// centres' marks and the shown field's own extrema (the catalogue's), and the void under a click.
#pragma once
#include <QApplication>
#include <QObject>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include <boost/json.hpp>

#include "../analysis/explore/explore_voids.h"
#include "explore_layers.h"
#include "explore_void_basins.h"
#include "explore_void_draw.h"
#include "overlay_search.h"
#include "slice_geom.h"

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

// a heavy action (a void or critical-point search) started beside a DTFE run can push the run into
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
// what a row under Overlays says of one, for a preset: that one has no tick beside it ("...: tick again to start")
std::string preset_words(std::string row);

class VoidsPanel : public QObject {
public:
    // the rows go into 'form' (the Overlays tab); 'lamina' the program, 'cache_dir' its catalogues' folder
    VoidsPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir);
    ~VoidsPanel() override;

    void set_output(std::shared_ptr<explore::OutputSet> o);    // the output shown (a search when ticked)
    void set_compared(bool on);                                // the map shows a comparison: no voids on it
    // the overlay for this map (nullopt: off, not applicable, not found yet); 'light': the map is light where it is empty
    std::optional<VoidLayer> layer(const SliceGeom& g, bool light);
    // a click at image (x, y): the void there is chosen, else none is (true when one was hit)
    bool click(double x, double y);
    std::string line() const;                                  // the void chosen: its line ('': none is)
    std::optional<VoidMark> mark() const;                      // ... and what the last layer() has of it
    std::optional<std::array<double, 3>> picked_centre() const;         // ... and its centre (Mpc)
    std::string hover_text(double x, double y) const;          // the void under image (x, y), short, or ''
    double sigma_now() const { return sigma_now_; }            // the committed smoothing (0: production)
    double sigma() const { return sigma_now_ > 0 || !out_ ? sigma_now_ : explore::standard_sigma(*out_); }           // ... in Mpc
    bool searching() const;                                    // (not a search ahead)
    std::string search_text() const;                           // ... how far one is ('': none)
    // the catalogue likely asked for next, found ahead: not ticked, the shown output's; ticked, that of 'next' (the
    // output the next step of the Redshift menu shows, null: none). True: one is searched for; ahead_done follows it
    bool ahead(std::shared_ptr<const explore::OutputSet> next);
    std::function<void()> ahead_done;
    bool running() const { return finds_.going() != nullptr; } // a search, asked for or ahead
    // the search running stops where nobody waits for it; 'memory': it is short, not tried again for a minute
    void stop_ahead(bool memory = false);
    std::function<void()> asked;                               // a search the person waits for starts
    std::function<bool()> map_coming;                          // the output's map is drawn before its voids are searched for
    int64_t held() const { return int64_t(finds_.held()) + basins_.held(); }      // the bytes of the catalogues and shapes kept
    int64_t let_go();                                          // memory is short: those not shown go (bytes)
    VoidBasins& basins() { return basins_; }                   // (its tables come from the tab)
    // a heavy job starts (a catalogue search costs ~80 B per cell): the search stops and
    // the grid panels' queue is forgotten; the map's own search stopped is said under the rows (the next tick or output
    // change asks again)
    void stop_search();

    std::function<void()> changed;                             // the overlay changed: redraw
    std::function<void()> noted;                               // state_text() may have changed
    std::function<bool()> about_one;                           // what is drawn is about the chosen void: it stays, whatever the Sizes
    std::function<void()> picked;                              // another void is chosen, or none
    // the density smoothed in 3D at sigma: nullopt when it is the field shown, '' when it can be shown, else why not
    std::function<std::optional<std::string>(double sigma)> density_state;
    std::function<void(double sigma)> show_density;
    void density_button();                                     // (the settings of the map changed)
    std::function<bool(const std::string&)> confirm;           // a long search: ask (default a dialog)
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)

    // the voids drawn on the map now as a CSV table, the drawn ellipsoid's columns last;
    // the path written; throws when no outline is drawn or the file cannot be written
    std::string write_csv(const std::string& path) const;
    bool outlines_shown() const;                               // outlines or marks on the map now
    boost::json::object dump() const;                          // tests
    QWidget* widget(const std::string& name) const;            // voids, shape, arrows, shade, sigma, rmin, rmax, depth, density

    // the 3D view (explore_3d_ui): the catalogue the rows draw (null: off, not found yet), its key, its rows in the
    // Sizes range, how they are drawn, the inspected row
    std::shared_ptr<const explore::VoidCatalogue> shown_catalogue() const;
    // the catalogue is needed, ticked or not: by a 3D preset, or by a map's, which draws the void it is about itself
    enum Needs { solid = 1, map = 2 };
    void want(bool on, Needs by = solid);
    void try_again();                          // a search stopped, refused or failed before is made again
    bool stopped() const;                                      // ... it was, and try_again() may find them
    bool needed(Needs by) const;                               // ticked, or needed by that one
    bool ticked() const;
    std::string shown_key() const;
    std::string state_text() const;                            // why no void is drawn ('' where some are)
    std::vector<int64_t> shown_rows() const;
    void hide(bool on) { hidden_ = on; }                       // the map draws none, and a click there chooses none
    // how they look now (null: off, not found yet); it stays the same object until something about it changes
    std::shared_ptr<const VoidLook> look() const;
    std::string sizes() const;                                 // how they are drawn and the Sizes, as a key
    void restore_old(const boost::json::object& d);            // settings saved with the spheres there were
    std::optional<int64_t> picked_row() const;
    void pick_row(int64_t row);                                // inspect this row (as a click on its outline)
    void unpick();
    std::string info(int64_t row, bool short_text) const;      // void_info of the shown catalogue's row
    // a figure grid panel's voids: its own output's catalogue at the committed smoothing,
    // the rows in the Sizes range, the look chosen; a catalogue not found yet is asked for (queued: one search at a
    // time, the map's own first; 'changed' follows its arrival). Null when off, not applicable or not found yet.
    std::shared_ptr<const VoidLook> panel_look(std::shared_ptr<const explore::OutputSet> o);
    VoidBasins::Have own_shapes();                             // the shown catalogue's voids'
    // one void of an output, in its own shape, as a preset draws it (null: not there yet)
    std::shared_ptr<const VoidLook> one_look(int64_t row);
    int queued() const { return int(queue_.size()); }          // tests: grid panels' catalogues waiting

private:
    using Entry = OverlayFinds<explore::VoidCatalogue>::Find;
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
    std::string why_not() const;                               // why this map can have no voids ('' when it can)
    void show_rows();                                          // the options' rows: shown, enabled
    void show_picked();
    void drop_hidden();                                        // a void chosen that the rows leave out now: chosen no more
    void sync();                                               // the rows, the tick's tip, the sigma box's grid
    void note();
    void count_note();
    void sigma_commit();
    VoidLook::As as() const;                                   // as the menu says
    // how the voids of this output's catalogue look; 'have': what there is of their shapes
    std::shared_ptr<const VoidLook> look_of(const std::shared_ptr<const explore::OutputSet>& o, const std::string& key,
                                            const std::shared_ptr<const explore::VoidCatalogue>& c, VoidBasins::Have* have = nullptr) const;

    QWidget* owner_;
    std::string lamina_, cache_dir_;
    std::vector<QLayout*> rows_;           // the options' rows below the tick's own
    QCheckBox* tick_ = nullptr;
    QComboBox *shape_ = nullptr, *arrows_ = nullptr, *shade_ = nullptr;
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
    OverlayFinds<explore::VoidCatalogue> finds_{[this] { return out_ ? key_of(*out_, sigma_now_) : std::string(); }};
    std::shared_ptr<const explore::OutputSet> search_out_;     // the search going is of
    bool search_queued_ = false;                               // it is a grid panel's
    double search_sigma_ = 0;                                  // its smoothing (0: production)
    OverlaySearcher* searcher_ = nullptr;
    bool map_first_ = false;                                   // the output's map is on its way: the search follows it
    QTimer* map_wait_ = nullptr;
    std::vector<std::shared_ptr<const explore::OutputSet>> queue_;      // grid panels' outputs waiting, in order
    double t0_ = 0;
    std::optional<times::Expected> est_;
    mutable VoidBasins basins_{this};
    struct Looked {
        std::string key;                       // the catalogue's and how they are drawn
        std::shared_ptr<const explore::VoidCatalogue> cat;
        std::shared_ptr<const VoidLook> look;
    };
    void forget_tables();                                               // tables on their way for what is not shown any more
    mutable std::vector<Looked> looks_;                                 // the last few
    // the last overlay: what the map shows, the geometry it was made for
    std::optional<SliceGeom> geom_;
    std::shared_ptr<const VoidLook> drawn_;
    bool drawn_light_ = false;
    VoidsOnMap shown_;
    int64_t shown_w_ = 0;                                               // the picture's larger side (pick reach)
    std::optional<std::pair<std::string, int64_t>> picked_;             // (catalogue key, row)
};

}  // namespace lamina::app
