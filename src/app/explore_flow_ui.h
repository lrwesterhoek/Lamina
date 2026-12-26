// The Explore tab's flow lines (tests/reference/gui/explore_flow.py, reviewed with Luuk on 15 Dec): the Overlays page's 'Flow
// lines' rows -- evenly spaced streamlines of this snapshot, or path lines and streaklines across the redshifts of its
// simulation (explore_flow in the analysis library) -- the worker thread that makes them (only the latest request is
// served; one in flight for another map stops) and the canvas layer: the lines white or coloured by what each kind can
// show (kColours), spread over the map by mass or uniformly.
#pragma once
#include <QObject>

#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <boost/json.hpp>

#include "../analysis/explore_flow.h"
#include "explore_canvas.h"
#include "explore_voids_ui.h"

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
    // the map on screen (nullopt: none, or no flow lines over it): asks for its lines; the layer to draw now
    std::optional<FlowLayer> layer(const std::optional<SliceGeom>& g);
    void set_away(const std::string& why);                      // another view in the map's place, which draws none ('': the map)
    bool busy() const { return job_ != nullptr; }
    bool shows_lines() const { return res_ != nullptr; }        // lines on screen (maybe the last ones, while busy)
    std::string mode() const;                                   // "" (off), "stream", "path", "streak", "particles"
    std::function<void()> changed;                             // new lines (or none): redraw
    boost::json::object state() const;                         // what is remembered: the kind of lines, their options
    void restore_state(const boost::json::object& d, bool kind);      // 'kind': of the output remembered, so its lines too
    boost::json::object dump() const;                          // tests
    std::string title_words() const;   // the lines shown, for a saved figure's title: "streamlines", "path lines z = 1.00–0.00"
    QWidget* widget(const std::string& name) const;   // flow_mode, _from, _count, _colour, _spread, _res

private:
    struct Job;
    std::shared_ptr<Job> request() const;
    void start(std::shared_ptr<Job> j);
    void loop();
    void finished(std::shared_ptr<Job> j, std::shared_ptr<explore::flow::Result> r, std::string error);
    void sync();
    std::string colour(const std::string& mode) const;         // the colour chosen, or the mode's own where it has it not
    void say(const std::string& text);
    void progress();
    void clear(bool keep_job);
    std::string text(const explore::flow::Result& r) const;
    std::optional<FlowLayer> build() const;                    // the canvas layer of the lines shown

    QFormLayout* form_;
    std::string away_;
    QComboBox *mode_ = nullptr, *from_ = nullptr, *colour_ = nullptr, *spread_ = nullptr, *reso_ = nullptr;
    QHBoxLayout* reso_row_ = nullptr;
    QLayout *colour_row_ = nullptr, *spread_row_ = nullptr;
    std::string colour_pref_ = "across";      // the colour chosen, for every kind of line that has it
    std::map<std::string, std::string> spread_pref_;      // per kind of line: "mass" or "area", where chosen
    int64_t reso_pref_ = 0;                   // the flow resolution chosen (0: the quick default)
    QSpinBox* count_ = nullptr;
    int count_pref_ = 32;                     // the lines a side chosen (clamped to the mode's maximum)
    QLabel* note_ = nullptr;
    QTimer* tick_ = nullptr;

    std::shared_ptr<const explore::OutputSet> out_;
    explore::flow::Outputs outputs_, chain_;
    std::string gap_;
    std::string pwhy_;                     // why the output shown has no particle paths ('' when it has)
    std::optional<double> z_pref_;
    std::optional<SliceGeom> geom_;

    // the worker: the request it makes (job_), the latest one waiting (next_), the lines on screen (key_, res_)
    std::shared_ptr<Job> job_, next_;
    std::string key_;
    std::shared_ptr<explore::flow::Result> res_;
    std::shared_ptr<Job> res_job_;
    std::mutex m_;
    std::condition_variable cv_;
    std::shared_ptr<Job> pending_;
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace lamina::app
