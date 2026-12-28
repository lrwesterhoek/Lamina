// The Preset menus of Explore's Display, Zoom and Compare tabs: each preset sets the controls for one picture (the 3D
// tab has its own menu, presets3d.h). A preset is a list of controls with their values, and what it does beyond them:
// which slice, which part of it, which panels. 'none' puts back the controls that still stand as the preset set them; a
// control the picture needs that is changed by hand ends the preset, with nothing put back.
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore_data.h"
#include "view_line.h"

namespace lamina::app {

struct ViewPreset {
    // '' or why it could not be placed; coming: it waits for a table, a file or a search, and place() is called again
    struct Placed {
        std::string why;
        bool coming = false;
        Placed(std::string w = "", bool c = false) : why(std::move(w)), coming(c) {}
        Placed(const char* w) : why(w) {}
    };
    std::string id, name;
    std::string menu;                                  // the tab whose menu lists it: "map", "zoom" or "grid"
    Picture view = Picture::map;                       // what it opens
    bool voids = false;                                // needs the void catalogue: place() waits for it, and follows the void clicked
    bool follows = false;                              // follows the void clicked (also without a catalogue) and the voids' smoothing
    std::vector<std::string> needs;                    // what makes it grey when it is not there (preset_needs.h)
    std::function<std::string()> why;                  // why the output shown cannot have it ('': it can), a few words
    std::function<boost::json::object()> settings;     // control -> value, set in this order; "~control": free to change after
    std::function<Placed()> place;                     // the slice, the part of it, the panels
    std::function<void()> leave;                       // what place() put on screen goes
};

// 1.5 f a H (km/s/Mpc): the velocity divergence that a void tends to as it empties (nullopt: no redshift)
std::optional<double> emptied_divergence(const explore::OutputSet& o);

}  // namespace lamina::app
