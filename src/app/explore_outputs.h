// The Explore tab's outputs: the search for them on a thread of its own, the menus of simulation, redshift and prefix,
// and the files and folders opened by hand.
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <QElapsedTimer>
#include <QString>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "looks.h"

class QComboBox;
class QLabel;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class ExploreControls;

std::string redshift_piece(const explore::OutputSet& o);
// two outputs in the same box: both in Mpc with the same corners, or both of unknown box on grids
// of the same size
bool same_box(const explore::OutputSet& a, const explore::OutputSet& b);

class OutputMenus {
public:
    using OutputList = std::vector<std::pair<std::string, std::shared_ptr<explore::OutputSet>>>;
    OutputMenus(ExploreControls& controls, std::function<std::vector<std::string>()> custom_dirs)
        : c_(controls), custom_dirs_(std::move(custom_dirs)) {}

    void build(QVBoxLayout* col);
    QWidget* widget(const std::string& name) const;
    void dump(boost::json::object& d) const;
    void stop();                                  // the search going on: nobody waits for it any more

    // look for outputs again, on another thread; then show 'select' (a root) when it is listed, else the one shown, else
    // the latest snapshot. One that is not on screen yet is looked for in its own folder first and shown at once
    void refresh(const std::string& select = "");
    // the first time Explore is shown: the outputs, and the one of the remembered state as that state shows it
    void open_state(const boost::json::object& d);
    // a job that started at 'since' (seconds since the epoch) has ended: its outputs into the menus; what is on screen stays
    void list_outputs(double since);
    bool listing() const { return listed_ != listing_ || vanish_checks_ > 0; }       // still searching
    // the outputs looked for again when one listed has lost its grids (the Runs tab's
    // Move to Trash, the Finder). The outputs opened by hand too (a rescan drops one that has gone)
    void refresh_if_vanished();

    bool select_root(const std::string& root);
    // Open Output: any grid file of an output, its settings
    // sidecar, or a folder (every output with a grid file in it; the first shown). An output listed already is shown
    // where it is; another is listed under 'Opened files' and remembered with the state. false: nothing readable there
    void open_path(const std::string& path, std::function<void(bool)> done = nullptr);       // (whether something is there to see)
    void open_dialog(bool folder);                // the file (or folder) dialog, then open_path
    void open_output(const std::string& root);    // the map of that output, looked for when it is not listed
    std::vector<std::string> opened() const { return {opened_.begin(), opened_.end()}; }      // by hand: '<dir>/<prefix>'
    // the outputs opened by hand in a remembered state ('opened'): listed again by the next refresh
    void remember_opened(const boost::json::object& d);
    void output_left() { opened_last_.clear(); }

    bool has_outputs() const { return !list_.empty(); }
    const OutputList& list() const { return list_; }
    std::vector<std::shared_ptr<const explore::OutputSet>> output_list() const;
    std::vector<std::shared_ptr<const explore::OutputSet>> near_outputs() const;     // a step of Redshift away
    // the list has only the outputs that were to be shown first (take_first): what a preset needs of the others is asked
    // again once they are there, and one remembered that needs them is put on then
    bool partial() const { return partial_; }
    std::string shown_root() const;               // of the output on the map
    const std::string& prefix() const { return pref_prefix_; }
    // while no output is listed (a disk not mounted): the state to come back to
    const boost::json::object& unshown() const { return unshown_; }
    void keep_unshown(const boost::json::object& d) { unshown_ = d; }

    std::string line() const;                     // under the menus: the output's grid, box and redshift
    void say(const explore::OutputSet& o);
    void look_files(bool again = false);          // the files that the presets and the skeleton read beside its grids
    bool looking() const;                         // ... or others are looked for (tests)

    std::function<void()> on_all_runs;            // All runs…: the table of the runs (runs_tab.h), in a window

private:
    // a search for outputs, on a thread of its own (the headers it still needs are read on this one: HDF5 is used here only)
    struct Search {
        std::string select;                       // show this output ('': the one on screen, else as remembered, else the latest)
        double since = 1e300;                     // the outputs written after it were made again
        bool again = false;                       // the one shown is read and drawn again
        std::shared_ptr<explore::OutputSet> shown;        // ... that was on screen when the search was asked for
        int looks = 0;                            // how often its headers have been read
    };
    void look_for(Search s);
    void read_headers(std::vector<std::function<void()>> of);
    void take_first(OutputList some);             // the output wanted, before all the others are found
    void take_list(OutputList found);
    void show_listed(const std::string& keep, const boost::json::object& before);
    std::string wanted(const boost::json::object& state) const;       // the output the search is to show ('': any)
    // what the presets ask of the headers of every output's snapshot and initial conditions, read in the quiet after a list
    // came ('round': some headers are asked for only once others are known), one at a time between other events
    void learn_files(int round);
    void learn_next(std::vector<std::function<void()>> of, int round);
    void files_known();
    void rebuild_sims();
    void rebuild_snaps();
    void rebuild_prefixes();
    void menus_again();
    std::pair<std::vector<std::shared_ptr<explore::OutputSet>>, int> outputs_at(const QString& moment) const;
    void open_rest(const std::string& of, const std::vector<std::string>& roots, size_t next);
    bool list_opened(const std::vector<std::shared_ptr<explore::OutputSet>>& sets);

    ExploreControls& c_;
    std::function<std::vector<std::string>()> custom_dirs_;
    QComboBox *sim_ = nullptr, *snap_ = nullptr, *prefix_ = nullptr;
    QLabel* info_ = nullptr;
    int snap_at_ = -1, snap_step_ = 1;            // the Redshift menu's entry, and the way it was last stepped
    std::string pref_prefix_ = "ps_output", pref_root_;
    bool menus_only_ = false;                     // the output menus are filled again: the one shown stays
    OutputList list_;
    bool partial_ = false;
    boost::json::object unshown_;
    Search search_;
    int listing_ = 0, listed_ = 0;                // the newest search for outputs, and the last one done
    std::shared_ptr<std::atomic<bool>> look_stop_;        // ... ends it: another one has begun
    int learning_ = 0;                            // the newest pass of learn_files
    int vanish_checks_ = 0;
    std::set<std::string> opened_;                // outputs opened by hand (Open Output…): kept across rescans
    Looks opener_, rest_;                         // files and folders opened by hand, and a folder's grids after its first
    int opening_ = 0;
    std::string opened_last_;                     // the output that the last of them put on screen
    bool opening_said_ = false;
    Looks files_look_;
    QElapsedTimer files_age_;
    std::string files_of_;                        // what the last look was at: the output, the initial conditions chosen by hand
    std::optional<std::string> files_found_;      // ... and what it found
};

}  // namespace lamina::app
