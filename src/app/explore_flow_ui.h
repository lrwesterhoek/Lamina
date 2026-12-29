// The Explore tab's flow lines: the Overlays page's 'Flow
// lines' rows -- evenly spaced streamlines of this snapshot, or path lines and streaklines across the redshifts of its
// simulation (explore_flow in the analysis library) -- the worker thread that makes them (only the latest request is
// served; one in flight for another map stops) and the canvas layer: the lines white or coloured by what each kind can
// show (kColours), spread over the map by mass or uniformly. The lines made last are kept (flow::kept_lines), and those of
// the next slices the way last stepped are made in the quiet (quiet_work.h) while flow lines are shown.
#pragma once
#include <QObject>

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore/explore_flow.h"
#include "explore_layers.h"
#include "explore_voids_ui.h"
#include "worker.h"

class QComboBox;
class QFormLayout;
class QHBoxLayout;
class QLabel;
class QLayout;
class QSpinBox;
class QTimer;

namespace lamina::app {

class FlowPanel : public QObject {
public:
    FlowPanel(QFormLayout* form, QWidget* owner);
    ~FlowPanel() override;

    // the output shown and every output listed (the other end's menu: the snapshots of its simulation)
    void set_output(std::shared_ptr<const explore::OutputSet> o, const explore::flow::Outputs& outputs);
    // the map on screen (nullopt: none, or no flow lines over it): asks for its lines; the layer to draw now (null: none),
    // which may be the last lines' still. 'slice': the place along the axis of the slice k steps on (nullopt: none there)
    std::shared_ptr<const FlowLayer> layer(const std::optional<SliceGeom>& g,
                                           const std::function<std::optional<double>(int)>& slice = {});
    void prefer(const boost::json::object& d);       // their number and colour (of state()), also where the menus do not offer them now
    void set_away(const std::string& why);                      // another view in the map's place, which draws none ('': the map)
    bool busy() const { return job_ != nullptr; }
    bool shows_lines() const { return res_ != nullptr; }        // lines on screen (maybe the last ones, while busy)
    std::string mode() const;                                   // "" (off), "stream", "path", "streak", "particles"
    std::function<void()> changed;                             // new lines (or none): redraw
    std::function<std::optional<explore::flow::Frame>()> frame;      // the void in whose frame streamlines are (none: the box's)
    std::function<explore::flow::Spheres()> voids;             // ... or those that have some, each in its own (none: that one)
    boost::json::object state() const;                         // what is remembered: the kind of lines, their options
    void restore_state(const boost::json::object& d, bool kind);      // 'kind': of the output remembered, so its lines too
    boost::json::object dump() const;                          // tests
    std::string title_words() const;   // the lines shown, for a saved figure's title: "streamlines", "path lines z = 1.00–0.00"
    QWidget* widget(const std::string& name) const;   // flow_mode, _from, _count, _colour, _spread, _res

private:
    struct Job;
    std::shared_ptr<Job> request() const;
    void ask(std::shared_ptr<Job> j);                          // of the worker
    void leave();                                              // nobody waits for the lines being made any more
    static std::string lines_of(Job& j, const std::atomic<bool>& halt);
    void finished(std::shared_ptr<Job> j, const std::string& error);
    void show(std::shared_ptr<Job> j);                         // its lines are the ones on screen from now on
    void ahead(const std::function<std::optional<double>(int)>& slice);
    void sync();
    std::string colour(const std::string& mode) const;         // the colour chosen, or the mode's own where it has it not
    void say(const std::string& text);
    void progress();
    void clear(bool keep_job);
    std::string text(const explore::flow::Result& r) const;
    const std::string& particles_why() const;                  // why the output shown has no particle paths ('' when it has)
    void reso_sizes();

    QFormLayout* form_;
    std::string away_;
    QComboBox *mode_ = nullptr, *from_ = nullptr, *colour_ = nullptr, *spread_ = nullptr, *reso_ = nullptr;
    QHBoxLayout* reso_row_ = nullptr;
    QLayout *colour_row_ = nullptr, *spread_row_ = nullptr;
    std::string colour_pref_ = "across";      // the colour chosen, for every kind of line that has it
    std::map<std::string, std::string> spread_pref_;      // per kind of line: "mass" or "area", where chosen
    bool reso_sized_ = false;                 // (its menu says how much memory each takes)
    int64_t reso_pref_ = 0;                   // the flow resolution chosen (0: the quick default)
    QSpinBox* count_ = nullptr;
    int count_pref_ = 32;                     // the lines a side chosen (clamped to the mode's maximum)
    QLabel* note_ = nullptr;
    QTimer* tick_ = nullptr;

    std::shared_ptr<const explore::OutputSet> out_;
    explore::flow::Outputs outputs_, chain_;
    std::string gap_;
    mutable std::optional<std::string> pwhy_;      // (particles_why: its snapshot's header read, once wanted)
    std::optional<double> z_pref_;
    std::optional<SliceGeom> geom_;

    // the request being made (job_), the lines on screen (key_, res_, res_job_)
    std::shared_ptr<Job> job_;
    std::string key_;
    std::shared_ptr<const explore::flow::Result> res_;
    std::shared_ptr<Job> res_job_;
    // the way the slices were stepped last, and the lines wanted ahead now (their keys)
    int way_ = 1;
    double made_s_ = 0;                       // (what the last lines made took)
    std::optional<std::pair<std::string, double>> last_slice_;
    std::vector<std::string> ahead_;
    Worker<std::shared_ptr<Job>, std::string> worker_;         // (what it makes: why there are no lines)
};

}  // namespace lamina::app
