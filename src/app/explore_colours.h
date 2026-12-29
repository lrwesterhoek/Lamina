// The Explore tab's colours: each field's colour map, scale and clipping, and the range the colours span.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include <QString>

#include <boost/json.hpp>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLineEdit;
class QTimer;
class QToolButton;
class QWidget;

namespace lamina::explore {
class OutputSet;
}

namespace lamina::app {

class ExploreControls;
struct GridPanelSpec;
struct MapRequest;

constexpr const char* kClassColours = "Classes have their own colours";

class MapColours {
public:
    struct Look {
        std::string cmap;
        bool log = false;
        double clip = 0;                          // percent of the values left out at each end
        bool operator==(const Look& o) const { return cmap == o.cmap && log == o.log && clip == o.clip; }
    };
    // a fixed range as typed, each field's own: the field's (of ""), its difference's ("diff"), its ratio's ("ratio")
    struct FixedRange {
        bool on = false;
        QString lo, hi;
        bool zoom = false;            // on, but a zoom shows its own range
        bool operator==(const FixedRange&) const = default;
        std::optional<std::pair<double, double>> use(bool log) const;     // in the colour bar's units; none: not usable
    };
    explicit MapColours(ExploreControls& controls) : c_(controls) {}

    void build(QFormLayout* df);
    QWidget* widget(const std::string& name) const;
    void dump(boost::json::object& d) const;
    void state(boost::json::object& d) const;
    void restore(const boost::json::object& d);        // each field's colours and range (state)
    void restore_fixed(const boost::json::object& d);  // ... as older versions kept it: the range of the field shown only
    bool waiting() const;                         // for the map to stand still, to take its colours
    void sync(bool classes, bool compared, const std::string& no_light);

    std::string cmap() const;
    Look look_now() const;
    // what keeps its own look and fixed range: a field, a vector's components apart from its norm (a tensor's from its magnitude)
    static std::string look_key(const explore::OutputSet& o, const std::string& field, const std::string& component);
    std::string look_key() const;                 // ... of the field shown
    const std::string& look_of() const { return look_of_; }
    Look look_kept(const explore::OutputSet& o, const std::string& field, const std::string& component) const;     // ... or as picked
    void take_look();
    void panel_look(GridPanelSpec& p) const;
    bool lit(const explore::OutputSet& o, const std::string& field, bool not_here) const;      // ... with the density's brightness

    std::string range_mode() const { return range_mode(map_zoomed()); }     // the Range in use: cube, slice, zoom, fixed
    std::string range_mode(bool zoomed) const;
    const std::string& auto_range() const { return auto_range_; }
    void ask_range(MapRequest& q, const std::string& of);
    void range_follow();                          // the map was zoomed or moved: its Range and colours go along
    FixedRange fixed_range(const std::string& of) const;
    void show_fixed(const std::string& of);       // ... in the boxes
    void range_first();                           // a fixed range without numbers: from what is on screen
    void range_boxes();                           // the boxes of the Range chosen; a number that is none in red

private:
    using RangeOf = std::pair<std::string, std::array<double, 4>>;          // a Range, and the part of the picture it is of
    static Look own_look(const explore::OutputSet& o, const std::string& field, const std::string& component);
    void keep_look(std::map<std::string, Look>& in) const;
    static FixedRange read_range(const boost::json::object& o, const char* on, const char* lo, const char* hi);
    std::string fixed_key(const std::string& of) const { return look_key() + (of.empty() ? "" : "|" + of); }
    FixedRange fixed_now() const;                 // ... of what the boxes are of
    bool range_fixed() const { return range_mode() == "fixed"; }
    void range_from(double lo, double hi, bool log);      // the two numbers: a range in the colour bar's units
    bool map_zoomed() const;                      // the map is magnified, or an evaluated zoom is shown
    RangeOf range_now(bool new_picture = false) const;

    ExploreControls& c_;
    QComboBox *cmap_ = nullptr, *range_mode_ = nullptr;
    QCheckBox *log_ = nullptr, *light_ = nullptr;
    QDoubleSpinBox* clip_ = nullptr;
    QLineEdit *vmin_ = nullptr, *vmax_ = nullptr;
    QToolButton* take_range_ = nullptr;           // the map's range into the two
    // the colour map, log scale and clipping of each field (look_key), where they were picked by hand; those of the field shown
    std::map<std::string, Look> looks_;
    std::string look_of_;
    Look look_own_;                               // ... what that field starts with
    std::string auto_range_ = "cube";             // the Range of the fields without a fixed one
    bool zoom_range_ = false;                     // ... while zoomed the zoom's own
    bool fixed_on_ = false, fixed_zoom_ = false;  // the fixed range in the boxes (FixedRange)
    std::string fixed_of_;                        // what it is of (fixed_key)
    std::map<std::string, FixedRange> fixed_kept_;        // ... those of the others
    RangeOf range_asked_{"cube", {0, 0, 1, 1}};   // of the map asked for last
    QTimer* range_timer_ = nullptr;               // the colours of a map being moved, once it stands still
};

}  // namespace lamina::app
