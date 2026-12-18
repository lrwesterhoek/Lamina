// The Explore tab's 3D page (explore_3d.py's View3DMixin, reviewed): Show in 3D puts the View3D widget in place of the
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
#include "../analysis/volume3d.h"
#include "view3d_ui.h"

class QCheckBox;
class QComboBox;
class QLabel;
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
    std::function<void(int64_t)> pick_void;               // inspect this row (the Overlays rows' inspector)
    std::function<std::string(int64_t, bool)> void_text;  // void_info(row, short)
    std::function<void()> map_back;                       // the map drawn again (the view left)
    std::function<void(const std::string&)> status;

    bool shown() const { return shown_; }
    void show(bool on);
    void follow();                                        // the map changed: the planes / volume follow
    void sync();                                          // another output: a 2D one leaves the view
    void voids_changed();
    static std::string applicable(const explore::OutputSet* o);   // '' when the view can show it

    boost::json::object state() const;
    void restore_state(const boost::json::object& d);
    boost::json::object dump() const;
    QWidget* widget(const std::string& name) const;       // toggle, reset, style, persp, detail, opacity, lo, hi,
                                                          // vol_opacity, shade, void, close, back, axis_x.._z
    bool wait_settled(int ms = 60000);                    // tests: the request served and the picture settled
    // the view to a PNG: the title, the picture at 'side' pixels on its longer side, the colour bar
    void save_png(const std::string& path, int side = 0);
    View3D* view() const { return v3_; }

private:
    void build(QVBoxLayout* page);
    void buttons();
    void style_changed();
    void request();
    void served(uint64_t serial, std::shared_ptr<struct Result3D> r);
    void failed(uint64_t serial, const std::string& why, bool cancelled);
    void volume_shown();
    void planes_shown();
    std::pair<double, double> span() const;
    void sliders();
    double opacity_value() const;
    static int opacity_position(double opacity);
    QString value_text(double s) const;
    void tf_moved(QSlider* mover);
    void tf_default();
    void apply_tf();
    void shells(std::vector<std::pair<double, QColor>>& marks);
    void state_line();
    void fill_list();
    void build_voids();
    void select(int64_t row);
    void close_up(std::optional<int64_t> row);
    void whole_box();
    void hover(double x, double y);
    std::pair<view3d::V3, view3d::V3> window(const explore::OutputSet& o) const;
    std::pair<int, std::string> detail_for(const explore::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi);
    bool volume_style() const;

    ExploreView* view_;
    View3D* v3_;
    QWidget* owner_;
    QPushButton *toggle_ = nullptr, *reset_ = nullptr, *default_ = nullptr, *close_btn_ = nullptr, *back_ = nullptr;
    QComboBox *style_ = nullptr, *detail_ = nullptr, *void_ = nullptr;
    QCheckBox *persp_ = nullptr, *shade_ = nullptr;
    std::array<QCheckBox*, 3> axes_{};
    QSpinBox* plane_opacity_ = nullptr;
    QWidget *planes_box_ = nullptr, *volume_box_ = nullptr;
    QSlider *lo_ = nullptr, *hi_ = nullptr, *opacity_ = nullptr;
    QLabel *lo_text_ = nullptr, *hi_text_ = nullptr, *opacity_text_ = nullptr, *state_ = nullptr, *gpu_ = nullptr;
    QTimer* ticker_ = nullptr;

    bool shown_ = false, refit_ = false;
    std::shared_ptr<const explore::OutputSet> out_;       // the output the planes / index are of
    std::array<int64_t, 3> index_{0, 0, 0}, box_index_{0, 0, 0};
    struct Close {
        int64_t row;
        view3d::V3 centre, lo, hi;
        double small = 0;                                  // its smallest radius (the drawn ellipsoid's c, else R_v)
    };
    std::optional<Close> close_;
    struct Tf {
        std::string of;
        double lo = 0, hi = 1;
    };
    std::optional<Tf> tf_;
    std::shared_ptr<struct Result3D> res_;                // what is shown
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
    // the worker: one request at a time, the latest wins
    uint64_t serial_ = 0;
    std::thread worker_;
    std::shared_ptr<explore::vol::Progress> progress_;
    std::shared_ptr<struct Request3D> inflight_;
    std::string list_key_;
    bool busy_ = false;
    std::string style_note_, style_note_field_;   // why the view went to the Planes style by itself, and for which field
};

}  // namespace lamina::app
