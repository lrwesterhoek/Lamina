// What Explore's map shows, for a new hi-res slice (ExploreControls::shown_slice to JobTabs::from_explore)
#pragma once
#include <array>
#include <string>

namespace lamina::app {

struct ShownSlice {
    std::string why;                              // why there is none; '' for a slice
    std::string sim;                              // its simulation
    int axis = 2;                                 // the slice's normal
    double position = 0;                          // its centre along it (Mpc)
    double thickness = 0;                         // of a slab (Mpc); 0: one plane
    bool whole = true;                            // the whole box is on screen
    std::array<std::array<double, 2>, 3> part{};  // ... else from where to where along each axis of the picture (Mpc)
};

}  // namespace lamina::app
