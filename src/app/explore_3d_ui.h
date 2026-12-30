// The Explore tab's 3D page: View 3D puts the View3D widget in place of the
// map; the map's field as a volume (ray-marched, with a Shade tick, computed fields too) or on three planes,
// the voids at their true size (with their periodic images across the box's faces), a void's close-up.
#pragma once

#include <QObject>

#include <boost/json.hpp>

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/volume3d.h"
#include "explore_missing.h"
#include "view3d_ui.h"

class QImage;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QSlider;
class QSpinBox;
class QTimer;
class QWidget;

namespace lamina::app {

class ExploreView;
class VoidTables;
struct VoidLook;

// what the map shows, as the 3D view follows it
struct Ctx3D {
    std::shared_ptr<const explore::OutputSet> out;
    std::string field, component, gradient = "stored", cmap = "viridis";
    bool log = false, symmetric = false, smooth3d = false, contours = false;
    double clip = 0.0, smooth_mpc = 0;
    int contour_detail = 0;                               // the Contours slider (contours::kDetail)
    std::string scalar_dataset;                           // the run's scalar ('Potential': its shells)
    int axis = 0;
    int64_t index = 0;
    std::optional<std::pair<double, double>> fixed;       // the map's fixed range (bar units)
    std::string label;                                    // the field's label (map_labels)
};

// the voids the map's Overlays rows draw: the catalogue, its rows in the Sizes range, how they are drawn
struct VoidSource3D {
    std::shared_ptr<const VoidLook> look;                 // (never null)
    std::string key;                                      // the catalogue's (output, smoothing)
    bool ticked = true;                                   // else a preset has them found, and none is drawn
    std::optional<int64_t> picked;
};

class View3DPanel : public QObject {
public:
    View3DPanel(QFormLayout* page, ExploreView* view, QWidget* owner);
    ~View3DPanel() override;

    std::function<std::optional<Ctx3D>()> context;
    std::function<std::optional<VoidSource3D>()> voids;
    std::function<void(bool)> want_voids;                 // this view needs the void catalogue, ticked or not
    std::function<bool()> voids_wanted;                   // ... which it is: they are there, being found, or void_state says why not
    std::function<bool()> voids_stopped;                  // ... their search was stopped, refused or failed, as void_state says
    std::function<void()> find_voids;                     // ... it is made again
    // the initial conditions chosen for this output ('' its own) and the folders to look for them
    std::function<std::pair<std::string, std::vector<std::string>>(const explore::OutputSet&)> ics;
    std::function<VoidTables*()> tables;                  // the void tables some presets read
    std::function<std::vector<std::shared_ptr<const explore::OutputSet>>()> outputs;       // all there are
    std::function<void()> files_wanted;                   // a preset waits for them: files_known() when they are
    std::function<MissingPresets::Shown()> missing_shown; // the button "Missing…": the output, and the queue
    std::function<MissingPresets::Queue()> missing_queue;
    std::function<void(int64_t)> pick_void;               // inspect this row (the Overlays rows' inspector)
    std::function<void(int64_t)> unpick_void;             // ... and no longer
    std::function<std::string(int64_t, bool)> void_text;  // void_info(row, short)
    std::function<void()> opening;                        // about to take the map's place (the figure grid leaves)
    std::function<std::string()> void_state;              // why there are no voids to choose from ('' where there are)
    std::function<boost::json::object()> save_options;    // Save options: a saved picture's title and colour bar
    std::function<void()> map_left;                       // the view takes the map's place
    std::function<void()> map_back;                       // the map drawn again (the view left)
    std::function<void()> restyled;                       // another style or preset, a close-up begun or ended: other settings act on it
    std::function<void(const std::string&)> status;
    std::function<std::vector<Ctx3D>()> near;             // the map's field, then what a step of the redshift and the other fields show
    std::vector<int> preview_levels;                      // the coarse copies a volume is shown from until it is made ...
    int64_t preview_from = 0;                             // ... where that reads this much from files

    bool shown() const { return shown_; }
    bool volume() const { return shown_ && volume_style(); }          // ... as a volume, not planes
    bool closed_up() const { return shown_ && close_.has_value(); }
    bool fits(const std::shared_ptr<const explore::OutputSet>& o) const;      // the preset chosen can be made of this output
    bool preset_on() const { return shown_ && !preset().empty(); }    // ... of its own fields and colours
    bool needs_voids(const std::shared_ptr<const explore::OutputSet>& o) const;       // ... that voids are needed for
    // the picture on screen: what it is of, a volume's detail (0: the planes); none before the first one
    std::optional<std::pair<Ctx3D, int>> drawn() const;
    std::vector<std::string> preset_drawn() const;        // its name, smoothing and void, for a file name; none: a field
    void show(bool on);
    void look_ahead();                                    // the map or the volume has settled: what may be asked for next
    int64_t held() const;                                 // the bytes on the graphics card that no picture shown needs
    int64_t let_go();                                     // memory is short, or a run starts: they go, and what is kept while hidden; bytes freed
    void follow();                                        // the map changed: the planes / volume follow
    void sync();                                          // another output: a 2D one leaves the view
    void outputs_listed();                                // the outputs that outputs() gives are more than before
    bool looking() const { return missing_->looking(); }
    void files_known();                                   // ... the files beside its grids are looked for (files_wanted)
    void voids_changed();
    void voids_noted();                                   // void_state may have changed
    void tables_stopped();                                // ... for a job: a preset may wait for one
    static std::string applicable(const explore::OutputSet* o);   // '' when the view can show it
    static const char* tip();                             // how the view is turned

    std::string preset() const;                           // the preset shown ('': the map's field)
    boost::json::object state() const;
    void restore_state(const boost::json::object& d);
    boost::json::object dump() const;
    QWidget* widget(const std::string& name) const;       // reset, style, persp, detail, opacity, lo, hi,
                                                          // vol_opacity, shade, void, cluster, axis_x.._z
    bool wait_settled(int ms = 60000);                    // tests: the request served and the picture settled
    // the view as it is saved: the title, the picture at 'side' pixels on its longer side, the colour bar. What draws it (on
    // any thread) is handed out now, with a close-up's contours once those are found (null: the view was left before)
    std::function<QImage()> picture(int side = 0);
    void with_picture(std::function<void(std::function<QImage()>)> to);
    void save_png(const std::string& path, int side = 0);      // (tests)
    bool has_bar() const;                                 // a colour bar under the picture
    std::string save_title(bool html = false) const;      // a saved picture's own title: with the simulation and redshift
    View3D* view() const { return v3_; }
    bool close_up(std::optional<int64_t> row);            // on the void of this row, as chosen by hand
    std::optional<std::pair<view3d::V3, view3d::V3>> around(int64_t row) const;     // the window a close-up shows (Mpc)

private:
    void build();
    void buttons();
    void preset_changed();
    void list_presets(const std::shared_ptr<const explore::OutputSet>& o);     // which of them this output can show
    void leave_preset();                                  // the map's field again (nothing asked for)
    void drop_carried();
    bool clusters() const;                                // the preset chosen is about clusters: their menu in place of the voids'
    void want();                                          // the voids, where the preset or the void chosen needs them
    void keep_void();                                     // the void closed up on, in the window that the preset chosen gives it
    bool own_window() const;
    bool shape_window() const;
    bool make_window(int64_t row);                        // close_ is this void; false: it has no window
    bool go_to(int64_t row);                              // ... and shown
    void list_clusters(const std::string& of, const std::vector<std::string>& lines);       // the Cluster menu, of this output
    void choice_rows();                                   // the Void menu, or the Cluster menu
    // why the preset cannot be made of this output: presets3d.h's why_not, and what the run's other outputs lack
    std::string why_not(const std::string& id, const std::shared_ptr<const explore::OutputSet>& o) const;
    void find_run(const std::shared_ptr<const explore::OutputSet>& o);      // run_, and the later ones' menu
    // the preset's void table: true when it is there (q's 'table'), else why not, or what is being done, is said
    bool table_there(struct Request3D& q);
    void forget_table();                                  // the one waited for
    // the voids inside the one of this row (-1: the one with the most); null: being found, and the request comes again
    const explore::presets::Inside* group_there(const std::string& table, const std::shared_ptr<const explore::OutputSet>& o,
                                                const std::shared_ptr<const explore::VoidCatalogue>& cat, int64_t row);
    void own_look(bool keep);                             // the volume's settings outside the presets, kept or put back
    bool left_behind() const;
    bool ranged() const;                                  // a volume is there, and the range on the page is its own
    explore::presets::Request preset_request(const std::shared_ptr<const explore::OutputSet>& o) const;
    void style_changed();
    void planes_only(const Ctx3D& c, const std::string& why);
    void request();
    // request's parts: what a preset, the map's volume or the planes ask for goes into q. True: it is to be made; false: it is
    // there already ('back': from before the map was shown) or on its way, or it cannot be made, and the page says why
    bool preset_wanted(const explore::presets::Preset& p, struct Request3D& q, bool back);
    bool volume_wanted(struct Request3D& q, bool back);
    bool planes_wanted(struct Request3D& q);
    bool on_screen(const struct Request3D& q) const;
    bool under_way(const std::string& vkey) const;
    void start(std::shared_ptr<struct Request3D> q);
    void drop_request();
    void clear();
    void serve_now(std::shared_ptr<struct Result3D> r);
    static void take_colours(Ctx3D& to, const Ctx3D& now);
    void say_nothing(const std::string& why, const struct Request3D& q);
    std::string void_words() const;
    bool closed_named() const;
    void served(uint64_t serial, std::shared_ptr<struct Result3D> r);
    void failed(uint64_t serial, const std::string& why, bool cancelled);
    void volume_shown();
    void planes_shown();
    static constexpr const char* kNoRange = "Once the volume is drawn";       // the range's tooltips until then
    std::pair<double, double> span() const;
    void sliders();
    double opacity_value() const;
    static int opacity_position(double opacity);
    QString value_text(double s, bool top) const;
    std::optional<double> typed(const QLineEdit* box, bool top, std::string& why) const;
    void range_typed();
    void range_texts(bool anew);                          // the boxes as the range is; not over a number half typed, unless anew
    void tf_moved(QSlider* mover);
    void tf_default();
    void tf_whole();
    void apply_tf();
    void shells(std::vector<std::pair<double, QColor>>& marks);
    void ask_shells();
    void finish_shells();
    std::vector<std::function<void()>> with_shells_;      // ... to do once the shells asked for are there
    void state_line();
    void say(std::string t);
    void title(const Ctx3D& c, const std::string& planes);
    std::string title_words(const Ctx3D& c, bool html, bool output) const;
    std::string how_much() const;                         // how much of the volume is seen, and how coarsely
    void fill_list(bool now = false);                     // the Void menu, where it is on screen ('now': also where it is not)
    bool eventFilter(QObject* w, QEvent* e) override;
    bool list_late_ = false;                              // ... it has changed since
    void build_voids();
    void cut_planes(Voids3D& v, const std::shared_ptr<const VoidLook>& of, const VoidLook& look);
    struct PlaneCut {
        std::shared_ptr<const VoidLook> of;
        std::shared_ptr<const Plane3D> plane;
        std::vector<int64_t> rows;
        std::shared_ptr<const VoidLayer> layer;
    };
    std::array<PlaneCut, 3> cuts_;
    void select(int64_t row);
    void whole_box();
    void quiet_voids();                                   // a preset's own voids or clusters, for the mouse
    std::optional<int> row_at(double x, double y) const;  // the void or cluster there, of those that the menus list
    void pick_again();                                    // the void closed up on, once its details went with the view
    std::string window_of(int64_t row) const;             // 'inside': what the window around this void is made from
    void hover(double x, double y);
    std::pair<view3d::V3, view3d::V3> window(const explore::OutputSet& o) const;
    // the derivative a volume is made with ("": none can be) and why it is not the map's
    std::pair<std::string, std::string> derivative_for(const Ctx3D& c);
    std::pair<int, std::string> detail_for(const explore::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi);
    bool volume_style() const;

    ExploreView* view_;
    View3D* v3_;
    QWidget* owner_;
    QFormLayout* form_;
    std::vector<int> planes_rows_, volume_rows_;          // the rows of one style alone
    QPushButton *reset_ = nullptr, *default_ = nullptr;
    QComboBox *preset_ = nullptr, *style_ = nullptr, *detail_ = nullptr, *void_ = nullptr;
    MissingPresets* missing_ = nullptr;
    QCheckBox *persp_ = nullptr, *shade_ = nullptr;
    std::array<QCheckBox*, 3> axes_{};
    QSpinBox* plane_opacity_ = nullptr;
    QDoubleSpinBox* smoothing_ = nullptr;
    QComboBox* cluster_ = nullptr;
    QComboBox* later_ = nullptr;
    QSlider *lo_ = nullptr, *hi_ = nullptr, *opacity_ = nullptr;
    QLineEdit *lo_box_ = nullptr, *hi_box_ = nullptr;     // the range's ends in the field's unit
    QString lo_said_, hi_said_;                           // ... as last written there: another text was typed
    QLabel *seen_ = nullptr, *opacity_text_ = nullptr, *state_ = nullptr, *gpu_ = nullptr;
    QTimer *ticker_ = nullptr, *ahead_ = nullptr;

    bool shown_ = false, refit_ = false;
    bool resumed_ = false;                                  // shown again: res_ is what was shown before, until asked anew
    bool used_ = false;                                   // shown in this session
    std::shared_ptr<const explore::OutputSet> out_;       // the output the planes / index are of
    std::array<int64_t, 3> index_{0, 0, 0}, box_index_{0, 0, 0};
    struct Close {
        int64_t row;
        view3d::V3 centre, lo, hi;
        double small = 0;                                  // its smallest radius (the drawn ellipsoid's c, else R_v)
        std::string key;                                   // the catalogue 'row' is of
        bool one = false;                                  // the window is the preset's own
        std::string of;                                    // ... of this void table and place
        double box = 0;                                    // the side of the box it lies in
        bool carried = false;                              // of the output before, not found in this one yet
        bool shape = false;                                // the preset's own window, as wide as the void's own shape needs
    };
    std::optional<Close> close_;
    std::optional<Close> aside_;                           // the one before the preset about clusters
    struct Chose {                                         // the void a preset closed up on by itself
        int64_t row;
        bool picked;                                       // ... and picked: none was inspected
    };
    std::optional<Chose> chose_;
    std::string voids_of_;                                 // the output whose voids were needed: they stay at hand
    struct Tf {
        std::string of;
        double lo = 0, hi = 1;
    };
    std::optional<Tf> tf_;
    // ... over a first look: each end the look's own, set by hand, or set to the end of the values there are (the volume
    // itself brings those that were not set)
    enum class End { own, set, edge };
    bool tf_first_ = false;
    std::array<End, 2> tf_ends_{End::own, End::own};
    void tf_kept(End lo, End hi);                         // the ends that were set just now
    std::map<std::string, std::pair<double, double>> ranges_;      // the volume's ranges set by hand, by field (Tf::of)
    std::shared_ptr<struct Result3D> res_;                // what is shown
    std::string planes_said_;                             // ... its planes' places, as the title gives them
    // the contour shells: the plan drawn
    std::optional<explore::contours::ShellPlan> shells_;
    std::shared_ptr<const struct Shells3D> shells_found_;      // a close-up's, from the worker
    std::unique_ptr<struct ShellWork3D> shell_work_;
    bool shell_region_ = false;                           // the shells drawn within a close-up's basin
    // the worker: one request at a time, the latest wins; the next waits for the end of the one told to stop
    uint64_t serial_ = 0;
    bool running_ = false;
    std::shared_ptr<struct Request3D> waiting_;
    std::thread worker_;
    std::shared_ptr<explore::vol::Progress> progress_;
    std::shared_ptr<struct Request3D> inflight_;
    std::shared_ptr<const explore::OutputSet> presets_of_;                    // what the menu's grey entries are for
    std::string presets_ics_;
    bool presets_listed_ = false;
    std::string preset_why_;                              // why the preset last asked for could not be made ("…": its files are looked for)
    // the files beside its grids that a preset reads are known as of some look (presets::look)
    bool files_there(const std::shared_ptr<const explore::OutputSet>& o) const;
    std::string preset_was_;                              // the preset before the one chosen
    int changed_to_ = -1;                                 // the entry just changed to (its 'activated' follows)
    std::pair<std::string, bool> heavy_asked_;            // a skeleton beside a run: what was asked, and the answer
    struct Look {
        int opacity = 0;
        bool shade = false;
        std::optional<Tf> tf;
        bool first = false;                               // tf_first_, tf_ends_
        std::array<End, 2> ends{End::own, End::own};
    };
    std::optional<Look> own_;                             // the map's field's settings, while a preset is shown
    std::map<std::string, double> smooth_of_;             // a preset's smoothing where changed, Mpc
    int cluster_n_ = 0;                                   // the cluster asked for, by mass from 1 (0: the whole box)
    std::string cluster_of_;                              // the output whose clusters the menu lists
    QTimer* smooth_later_ = nullptr;                      // a smoothing that needs another table: once it stands still
    std::vector<std::shared_ptr<const explore::OutputSet>> run_;       // the output shown, then its run's others by redshift, the latest first
    std::vector<std::shared_ptr<const explore::OutputSet>> run_of(const std::shared_ptr<const explore::OutputSet>& o) const;
    std::string later_of_;                                // the later one chosen, by its moment ('': the latest)
    std::string table_asked_;                             // the void table waited for
    std::map<std::string, explore::presets::Inside> groups_;           // by table and void
    std::string finding_;                                 // the one being looked for
    std::thread finder_;
    bool busy_ = false;
    std::string style_note_, style_note_field_;   // why the view went to the Planes style by itself, and for which field
};

}  // namespace lamina::app
