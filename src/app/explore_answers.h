// What stands under the Explore tab's map: the readout under the mouse, the streams at a point clicked, read from the
// tessellation, and the void chosen with its slice and its close-up.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../analysis/explore/explore_data.h"

namespace lamina {
struct PointFields;
}

namespace lamina::app {

class ExploreControls;

class MapAnswers {
public:
    struct Need {                                 // what waits for the tessellation, on this output and slice
        std::shared_ptr<const explore::OutputSet> out;
        std::string at;                           // the point clicked and its value ('': a region of point values)
        std::function<void()> then;               // ... once it is loaded
        std::function<void()> region;             // ... and the region asked for before that click
        std::string failed;                       // why its last load did not work
    };
    explicit MapAnswers(ExploreControls& controls) : c_(controls) {}

    void hover(int x, int y);
    void hover_again(bool off_too = false);

    void server_click(int x, int y, bool in_void);        // the streams at the clicked point
    bool answering() const { return answering_; }         // ... are being read
    void answer_at(const std::string& place);
    void drop_answer();

    void need_loaded(std::function<void()> then);
    void drop_need();
    std::optional<Need> take_need();
    void need_again(Need n) { need_ = std::move(n); }
    bool needing() const { return need_.has_value(); }
    void say_need();                              // the line of what waits, and the button that gets it
    void meet_need();                             // the tessellation waited for: loaded where it can be without asking
    void need_looked();
    void need_failed(const std::string& why);

    void show_void();                             // the void chosen: marked on the map, its line under it
    void void_centre();                           // the slice through its centre, along the map's axis
    void void_close_up();                         // ... and the map magnified around it
    void void_window(const std::array<double, 3>& from, const std::array<double, 3>& to);      // ... or over this part of the box

private:
    void answered(std::vector<double> x, std::shared_ptr<PointFields> f);
    int slices_axis();

    ExploreControls& c_;
    int hover_x_ = -1, hover_y_ = -1;             // the image pixel under the mouse (-1: off the map)
    std::string answer_place_;                    // where the click's answer under the map was asked
    uint64_t asked_ = 0;                          // the last click: an answer to an earlier one is dropped
    bool answering_ = false;
    std::optional<Need> need_;
};

}  // namespace lamina::app
