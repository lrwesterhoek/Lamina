// What stands in the map's place in Explore (the map, the nested zoom, the figure grid or 3D) and the steps of the zoom on
// the map (explore_zoom_steps.cc), with the window of a zoom that goes along to another slice or output.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "view_line.h"

class QTimer;

namespace lamina::explore {
class OutputSet;
}

namespace lamina::app {

class ExploreControls;
struct MapResult;
struct ZoomShot;

class ZoomSteps {
public:
    struct GridStep {
        std::array<double, 4> part;               // fractions of the box
        std::string text, tip;
    };
    // the figure grid's part of the slice: the steps of the map's zoom when it was opened, the one shown (0: the whole
    // slice), the axis they lie across
    struct GridSteps {
        std::vector<GridStep> steps;
        int at = 0, axis = -1;
    };
    explicit ZoomSteps(ExploreControls& controls) : c_(controls) {}
    void build();                                 // the timers
    void dump(boost::json::object& d) const;

    Picture picture() const;
    std::string picture_why(Picture p) const;     // why it cannot be shown now ('': it can)
    void show_picture(Picture p);

    bool can_magnify() const;                     // Zoom in: the canvas's zoom_by
    bool can_zoom_out() const;                    // Zoom out: the canvas's zoom_by
    bool zoomed_in() const;                       // whole_slice does something: magnified, or a zoom is on screen
    void whole_slice();                           // Whole slice
    void map_whole();                             // ... of the map, also while another picture is in its place
    void go_step(int k);                          // a step of the zoom on the map (0: the whole slice)
    bool can_step_zoom(int delta) const;
    void step_zoom(int delta);                    // the step before (-1) or after the one shown
    void show_step();                             // the map shows the step the zoom is at
    void sync_line();                             // the line over the picture, and Evaluate
    // a rectangle dragged on the picture (image pixels from the top-left): Magnify, or the zoom's evaluation
    void dragged(double x0, double y0, double x1, double y1);
    void evaluate();                              // Evaluate: the region on screen, or the nested zoom's squares
    void view_moved();                            // the view zoomed or moved by hand: the step shown follows
    void set_view(const std::function<void()>& set);

    std::shared_ptr<const ZoomShot> drawn_zoom() const;               // the zoom on screen (null: the slice)
    bool zoom_matches(const ZoomShot& z) const;   // the zoom belongs to the slice the controls show
    bool zoom_planned() const;                    // no plan of an exact zoom, the map's or a nested square's, is being made
    void zoom_new();
    void zoom_drawn_now();
    bool zoom_was_drawn(const std::shared_ptr<const ZoomShot>& z) const { return z == zoom_drawn_.lock(); }

    const GridSteps& grid_steps() const { return grid_steps_; }
    void set_grid_steps(GridSteps s) { grid_steps_ = std::move(s); }
    void take_grid_steps();                       // ... those of the map now

    // the zoom's window on another slice or output
    void keep_zoom(const ZoomShot& z, const std::string& from);
    void carry_zoom(bool evaluate_only = false);
    void slice_moved();                           // another slice or thickness: the carried window goes along
    void drop_kept_zoom();
    bool following() const;                       // it is evaluated in a moment
    void leave_output(const explore::OutputSet& was, const explore::OutputSet& now);
    void carry_to_output(bool another);
    void carry_waited();
    void carry_step(const MapResult& r, bool same_picture);
    void carry_view(const std::array<double, 4>& at) { carry_view_ = at; }
    const std::optional<std::array<double, 4>>& carried() const { return carry_view_; }
    void forget();
    // the slice and the map's zoom as they are: what it gives puts them back (another output by now: the same place in
    // it), with false the zoom alone
    std::function<void(bool)> slice_kept();

private:
    struct KeptZoom {                             // a zoom's window, carried
        int axis = 2, res = 256, dim = 3;
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> a0{0, 1}, a1{0, 1};
        bool exact = false;
        std::string unit, from;                   // from: the output it was dragged on ('' this one, on another slice)
    };
    struct SliceFrame {                           // the slice's picture: its axes, their ends (a hi-res plane: its own), its cells
        std::array<int, 2> rest{0, 1};
        std::array<double, 2> e0{0, 1}, e1{0, 1};
        std::array<int64_t, 2> n{0, 0};
    };
    std::optional<SliceFrame> slice_frame() const;
    std::array<double, 4> to_slice(const std::array<double, 4>& v) const;     // a part of the picture on screen, of the
                                                                              // slice's picture (fractions)
    std::string step_place(const std::array<double, 4>& at) const;    // 'x 3.00–9.00, y 1.00–7.00 Mpc'
    std::vector<std::array<double, 4>> zoomed_squares(bool cells = false) const;    // the steps' regions, as fractions of the
                                                  // box ('cells': a magnified one's in the whole cells it shows)
    bool on_grid_steps() const;                   // the figure grid is shown, on their axis
    void hires_dragged(const MapResult& r, double x0, double y0, double x1, double y1, int step = 0);   // ... on a hi-res slice
    void evaluate_region(double x0, double y0, double x1, double y1, int step);      // of the picture (pixels)
    void magnify_carried();                       // the picture on screen shows the carried window
    void zoom_follow();                           // ... evaluated there, once the stepping has stopped
    void leave_carried();                         // the view has moved on from the carried window

    ExploreControls& c_;
    GridSteps grid_steps_;
    std::optional<KeptZoom> kept_zoom_;
    std::optional<std::array<double, 4>> carry_view_;     // the window as fractions of the next map, magnified once drawn
    std::string carried_note_;                    // ... its line
    bool carry_later_ = false;                    // another output chosen behind the figure grid: its window waits for the map
    QTimer* zoom_follow_ = nullptr;
    bool stepping_ = false;                       // the view is being set here, not moved by hand
    std::array<bool, 4> page_opened_{};           // the pages of the views opened in this session
    QTimer* run_wait_ = nullptr;                  // a zoom's progress takes the place of the steps after a moment
    bool run_shown_ = false;
    std::weak_ptr<const ZoomShot> zoom_drawn_;    // the zoom last on the map
};

}  // namespace lamina::app
