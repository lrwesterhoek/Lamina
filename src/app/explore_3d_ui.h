// The Explore tab's 3D page (explore_3d.py's View3DMixin, reviewed): View 3D puts the View3D widget in place of the
// map; the map's field as a volume (choice 46's ray-march, 47's Shade tick, 48's computed fields) or on three planes,
// the voids at their true size (with their periodic images across the box's faces: choice 36), a void's close-up.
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

#include "../analysis/explore_contours.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_voids.h"
#include "../analysis/presets3d.h"
#include "../analysis/volume3d.h"
#include "view3d_ui.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSlider;
class QSpinBox;
class QTimer;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class ExploreView;

// what the map shows, as the 3D view follows it
struct Ctx3D {
    std::shared_ptr<explore::OutputSet> out;
    std::string field, component, gradient = "stored", cmap = "viridis";
    bool log = false, symmetric = false, smooth3d = false, contours = false;
    double clip = 0.0, smooth_mpc = 0;
    int contour_detail = 0;                               // the Contours slider (contours::kDetail)
    std::string scalar_dataset;                           // the run's scalar ('Potential': choice 51 shells)
    int axis = 0;
    int64_t index = 0;
    std::optional<std::pair<double, double>> fixed;       // the map's fixed range (bar units)
    std::string label;                                    // the field's label (map_labels)
};

// the voids the map's Overlays rows draw: the catalogue, its rows in the Sizes range, how they are drawn
struct VoidSource3D {
    std::shared_ptr<const explore::VoidCatalogue> cat;
    std::string key;                                      // the catalogue's (output, smoothing)
    std::vector<int64_t> rows;
    bool ellipsoids = true, dashed = false;
    std::optional<int64_t> picked;
};

class View3DPanel : public QObject {
public:
    View3DPanel(QVBoxLayout* page, ExploreView* view, QWidget* owner);
    ~View3DPanel() override;

    std::function<std::optional<Ctx3D>()> context;
    std::function<std::optional<VoidSource3D>()> voids;
    std::function<void(bool)> want_voids;                 // a preset needs the void catalogue, ticked or not
    // the initial conditions chosen for this output ('' its own) and the folders to look for them
    std::function<std::pair<std::string, std::vector<std::string>>(const explore::OutputSet&)> ics;
    std::function<void(int64_t)> pick_void;               // inspect this row (the Overlays rows' inspector)
    std::function<std::string(int64_t, bool)> void_text;  // void_info(row, short)
    std::function<void()> opening;                        // about to take the map's place (the figure grid leaves)
    std::function<std::string()> void_state;              // why there are no voids to choose from ('' where there are)
    std::function<boost::json::object()> save_options;    // Save options: a saved picture's title and colour bar
    std::function<void()> map_left;                       // the view takes the map's place
    std::function<void()> map_back;                       // the map drawn again (the view left)
    std::function<void()> restyled;                       // another style or preset, a close-up begun or ended: other settings act on it
    std::function<void(const std::string&)> status;

    bool shown() const { return shown_; }
    bool volume() const { return shown_ && volume_style(); }          // ... as a volume, not planes
    bool closed_up() const { return shown_ && close_.has_value(); }
    bool fits(const std::shared_ptr<const explore::OutputSet>& o) const;      // the preset chosen can be made of this output
    bool preset_on() const { return shown_ && !preset().empty(); }    // ... of its own fields and colours
    // the picture on screen: what it is of, a volume's detail (0: the planes); none before the first one
    std::optional<std::pair<Ctx3D, int>> drawn() const;
    std::vector<std::string> preset_drawn() const;        // its name, smoothing and void, for a file name; none: a field
    void show(bool on);
    void follow();                                        // the map changed: the planes / volume follow
    void sync();                                          // another output: a 2D one leaves the view
    void voids_changed();
    void voids_noted();                                   // void_state may have changed
    static std::string applicable(const explore::OutputSet* o);   // '' when the view can show it
    static const char* tip();                             // how the view is turned

    std::string preset() const;                           // the preset shown ('': the map's field)
    boost::json::object state() const;
    void restore_state(const boost::json::object& d);
    boost::json::object dump() const;
    QWidget* widget(const std::string& name) const;       // reset, style, persp, detail, opacity, lo, hi,
                                                          // vol_opacity, shade, void, close, back, axis_x.._z
    bool wait_settled(int ms = 60000);                    // tests: the request served and the picture settled
    // the view to a PNG: the title, the picture at 'side' pixels on its longer side, the colour bar
    void save_png(const std::string& path, int side = 0);
    bool has_bar() const;                                 // a colour bar under the picture
    std::string save_title(bool html = false) const;      // a saved picture's own title: with the simulation and redshift
    View3D* view() const { return v3_; }
    bool close_up(std::optional<int64_t> row);
    std::optional<std::pair<view3d::V3, view3d::V3>> around(int64_t row) const;     // the window a close-up shows (Mpc)

private:
    void build(QVBoxLayout* page);
    void buttons();
    void preset_changed();
    void list_presets(const std::shared_ptr<const explore::OutputSet>& o);     // which of them this output can show
    void leave_preset();                                  // the map's field again (nothing asked for)
    void own_look(bool keep);                             // the volume's settings outside the presets, kept or put back
    bool left_behind() const;
    bool ranged() const;                                  // a volume is there, and the range on the page is its own
    explore::presets::Request preset_request(const std::shared_ptr<const explore::OutputSet>& o) const;
    void style_changed();
    void planes_only(const Ctx3D& c, const std::string& why);
    void request();
    bool under_way(const std::string& vkey) const;
    void start(std::shared_ptr<struct Request3D> q);
    void drop_request();
    void say_nothing(const std::string& why, const struct Request3D& q);
    std::string void_words() const;
    bool closed_named() const;
    void served(uint64_t serial, std::shared_ptr<struct Result3D> r);
    void failed(uint64_t serial, const std::string& why, bool cancelled);
    void volume_shown();
    void planes_shown();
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
    void state_line();
    void say(std::string t);
    void title(const Ctx3D& c, const std::string& planes);
    std::string title_words(const Ctx3D& c, bool html, bool output) const;
    std::string how_much() const;                         // how much of the volume is seen, and how coarsely
    void fill_list();
    void build_voids();
    void select(int64_t row);
    void whole_box();
    void hover(double x, double y);
    std::pair<view3d::V3, view3d::V3> window(const explore::OutputSet& o) const;
    // the derivative a volume is made with ("": none can be) and why it is not the map's
    std::pair<std::string, std::string> derivative_for(const Ctx3D& c);
    std::pair<int, std::string> detail_for(const explore::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi);
    bool volume_style() const;

    ExploreView* view_;
    View3D* v3_;
    QWidget* owner_;
    QPushButton *reset_ = nullptr, *default_ = nullptr, *close_btn_ = nullptr, *back_ = nullptr;
    QComboBox *preset_ = nullptr, *style_ = nullptr, *detail_ = nullptr, *void_ = nullptr;
    QCheckBox *persp_ = nullptr, *shade_ = nullptr;
    std::array<QCheckBox*, 3> axes_{};
    QSpinBox* plane_opacity_ = nullptr;
    QDoubleSpinBox* smoothing_ = nullptr;
    QWidget *smoothing_box_ = nullptr, *planes_box_ = nullptr, *volume_box_ = nullptr;
    QSlider *lo_ = nullptr, *hi_ = nullptr, *opacity_ = nullptr;
    QLineEdit *lo_box_ = nullptr, *hi_box_ = nullptr;     // the range's ends in the field's unit
    QString lo_said_, hi_said_;                           // ... as last written there: another text was typed
    QLabel *seen_ = nullptr, *opacity_text_ = nullptr, *state_ = nullptr, *gpu_ = nullptr;
    QLabel* detail_label_ = nullptr;
    QTimer* ticker_ = nullptr;

    bool shown_ = false, refit_ = false;
    std::shared_ptr<const explore::OutputSet> out_;       // the output the planes / index are of
    std::array<int64_t, 3> index_{0, 0, 0}, box_index_{0, 0, 0};
    struct Close {
        int64_t row;
        view3d::V3 centre, lo, hi;
        double small = 0;                                  // its smallest radius (the drawn ellipsoid's c, else R_v)
        std::string key;                                   // the catalogue 'row' is of
        bool one = false;                                  // the window is the preset's own
    };
    std::optional<Close> close_;
    struct Tf {
        std::string of;
        double lo = 0, hi = 1;
    };
    std::optional<Tf> tf_;
    std::map<std::string, std::pair<double, double>> ranges_;      // the volume's ranges set by hand, by field (Tf::of)
    std::shared_ptr<struct Result3D> res_;                // what is shown
    std::string planes_said_;                             // ... its planes' places, as the title gives them
    // the contour shells (choices 49-51): the plan drawn, and what a close-up's basin needs, kept per volume
    std::optional<explore::contours::ShellPlan> shells_;
    struct ShellCache {
        const void* prep = nullptr;
        bool above = false;
        std::shared_ptr<const explore::vol::BlockLevels> blocks;
        std::string edge_of;
        std::optional<double> edge;
        std::map<double, std::shared_ptr<const explore::vol::BasinBlocks>> basins;   // per bound (null: none)
    } shell_cache_;
    bool shell_region_ = false;                           // the shells drawn within a close-up's basin
    // the worker: one request at a time, the latest wins; the next waits for the end of the one told to stop
    uint64_t serial_ = 0;
    bool running_ = false;
    std::shared_ptr<struct Request3D> waiting_;
    std::thread worker_;
    std::shared_ptr<explore::vol::Progress> progress_;
    std::shared_ptr<struct Request3D> inflight_;
    std::string list_key_;
    std::shared_ptr<const explore::OutputSet> presets_of_;                    // what the menu's grey entries are for
    std::string presets_ics_;
    bool presets_listed_ = false;
    std::string preset_was_;                              // the preset before the one chosen
    int changed_to_ = -1;                                 // the entry just changed to (its 'activated' follows)
    std::pair<std::string, bool> heavy_asked_;            // a skeleton beside a run: what was asked, and the answer
    struct Look {
        int opacity = 0;
        bool shade = false;
        std::optional<Tf> tf;
    };
    std::optional<Look> own_;                             // the map's field's settings, while a preset is shown
    std::map<std::string, double> smooth_of_;             // a preset's smoothing where changed, Mpc
    bool busy_ = false;
    std::string style_note_, style_note_field_;   // why the view went to the Planes style by itself, and for which field
};

}  // namespace lamina::app
