// The Overlays rows that draw lines and dots over any map of a 3D box: the caustic skeleton cut by the slice, and the tides
// on it (slice_marks.h; explore_preset_overlays.cc). Each is made once for an output and a smoothing, on a thread of its own;
// a map of another slice, zoom or view then has its marks at once.
#pragma once
#include <QObject>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore/slice_marks.h"
#include "explore_layers.h"
#include "explore_voids_ui.h"

class QCheckBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QTimer;

namespace lamina::app {

class MarksPanel : public QObject {
public:
    MarksPanel(QFormLayout* form, QWidget* owner);
    ~MarksPanel() override;

    void set_output(std::shared_ptr<const explore::OutputSet> o);
    void set_away(const std::string& why);                       // another view in the map's place, which draws none ('': the map)
    void set_compared(bool on) {                                 // the map shown is a comparison: nothing is drawn
        if (std::exchange(compared_, on) != on) sync();
    }
    // what lies over the map shown (nullopt: off, not there, still being made); the skeleton's key and the bars for the part
    // of the picture on screen ('view': its fractions, as MapCanvas::view)
    std::optional<MarkLayer> skeleton(const SliceGeom& g, const std::array<double, 4>& view);
    std::optional<MarkLayer> tides(const SliceGeom& g, const std::array<double, 4>& view);
    bool follows_view() const;                                   // one is drawn: asked for again for another view
    bool busy() const;
    void forget();                                               // a job starts: what was made goes (the picture stays)
    void stop();                                                 // a heavy one: what is being made too, until it is ticked again
    bool again();                                                // one ticked was stopped, refused or failed: asked for again (its preset chosen again)
    void files_changed();                                        // the simulation's own files are others (initial conditions)
    void files_known();                                          // ... they are looked for (files_wanted)
    // why the output shown cannot have it ('': it can, or its files are still looked for)
    std::string skeleton_why() const;
    std::string tides_why() const { return explore::marks::tides_why(out_.get()); }

    double tides_smoothing() const;                              // Mpc, where none is typed: twice the void catalogue's

    std::function<void()> changed;                               // draw them again
    // a row's note is another: how far it is, why nothing is drawn ('': it is). 'row': "skeleton" or "tides"
    std::function<void(const std::string& row, const std::string& text)> said;
    std::string note(const std::string& row) const;
    std::function<void()> files_wanted;                          // the snapshot and the initial conditions looked for, on a thread
    std::function<double()> voids_smoothing;                     // the void catalogue's (Mpc; 0: the standard one)
    std::function<std::pair<std::string, std::vector<std::string>>(const explore::OutputSet&)> ics;      // as the 3D presets'
    boost::json::object state() const;                           // what is remembered: the ticks, the smoothing lengths typed
    void restore_state(const boost::json::object& d, bool ticks);         // 'ticks': of the output remembered, so its ticks too
    boost::json::object dump() const;                            // tests
    QWidget* widget(const std::string& name) const;              // skeleton, skeleton_smooth, tides, tides_smooth

private:
    struct Job;                                                  // one being made
    struct Row;                                                  // one of the two: its controls, what was made, its thread
    // as they were last found: none, and no 'why', while that is not known yet
    std::optional<explore::skel::Inputs> skeleton_inputs(std::string* why = nullptr) const;
    std::unique_ptr<Row> row(QFormLayout* form, const char* name, const char* tip);
    void sync();                                                 // the rows: what they can do, their smoothing
    const void* get(Row& r, const std::string& key, double need, const std::function<bool()>& kept,
                    std::function<std::shared_ptr<const void>(explore::vol::Progress*)> make);
    void start(Row& r, std::shared_ptr<Job> j);
    void made(Row& r);                                           // its thread has ended
    void say(Row& r, const std::string& text);
    void progress();
    explore::marks::Plane plane(const SliceGeom& g, const std::vector<double>& from) const;     // in fractions of the box from there (Mpc)

    QWidget* owner_;
    QFormLayout* form_;
    std::shared_ptr<const explore::OutputSet> out_;
    std::string away_;
    bool compared_ = false;
    std::unique_ptr<Row> skeleton_, tides_;
    QTimer* tick_ = nullptr;
};

}  // namespace lamina::app
