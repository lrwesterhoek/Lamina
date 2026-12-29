// The steps of --explore-steps: what they share, and the kinds of steps by their names.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <boost/json.hpp>

namespace lamina::app {
class ExploreControls;
class MainWindow;
}  // namespace lamina::app

namespace lamina::app::drive {

namespace json = boost::json;

// the window driven, the questions it asked during a step (answered here: the tests never wait on a dialog), and the waits
struct ExploreDrive {
    explicit ExploreDrive(MainWindow& window);
    ExploreDrive(const ExploreDrive&) = delete;
    ExploreDrive& operator=(const ExploreDrive&) = delete;

    MainWindow& w;
    ExploreControls* const x;
    std::string asked_long;                 // a void search's question (answered yes)
    std::string asked_heavy;                // heavy_ok's question beside a DTFE run (answered yes, or
    bool heavy_answer = true;               // as the last {"heavy": .., "open": ms} step says, the question open that long)
    int64_t heavy_open = 0;
    json::object zoom_look;                 // the coarse look that the last zoom showed while it ran ({}: none)

    void settle();                          // what the tabs ask of the disk, in threads: 2 min
    bool wait();                            // ... and the map asked for; false: not drawn in 2 min
    // what loads the tessellation or asks it (a click, a region of point values): its answer waited for (5 min)
    void wait_server();
    void zoom_ended();                      // the zoom started, waited for (5 min)
    // "no_wait": an exact zoom's plan alone is waited for ("plan": nor that)
    void zoom_planned(const json::object& step);
};

// one step: what its name holds, all of it, and what is printed of it
struct Ask {
    const json::value& value;
    const json::object& step;
    json::object& note;
    const bool no_wait;                     // (what shows while a search still runs)
};
struct StepKind {
    std::string_view name;
    void (*run)(ExploreDrive&, const Ask&);
    std::vector<std::string_view> with;     // what the step may hold beside its name, "dump" and "no_wait"
};
const std::vector<StepKind>& map_steps();
const std::vector<StepKind>& output_steps();
const std::vector<StepKind>& window_steps();

// a step that asks for what is not there: the driver says it and ends with 2
struct StepFault : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace lamina::app::drive
