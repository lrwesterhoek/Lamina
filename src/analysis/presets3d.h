// The 3D view's presets: each shows one thing in the box, as a volume, shapes (scene3d.h), a key and a colour bar, whatever
// field the map shows.
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "caustic_skeleton.h"
#include "explore_data.h"
#include "explore_voids.h"
#include "scene3d.h"
#include "volume3d.h"

namespace lamina::explore::presets {

using view3d::V3;

struct Preset {
    const char* id;                              // in the saved settings
    const char* name;                            // in the menu
    bool voids;                                  // needs a void catalogue
    bool skeleton;                               // needs the caustic skeleton (and takes its smoothing)
    bool close_up;                               // the window is a close-up on one void
};
const std::vector<Preset>& all();
const Preset* find(const std::string& id);       // null: none of that id

struct Request {
    std::string id;
    std::shared_ptr<const OutputSet> out;
    V3 lo{0, 0, 0}, hi{0, 0, 0};                 // the window
    int detail = vol::kDefaultDetail;
    double smoothing = 0;                        // Mpc, the skeleton's and the voids' surfaces' (0: the default)
    std::shared_ptr<const VoidCatalogue> voids;
    int64_t row = -1;                            // the void shown close up
    std::string ics;                             // the initial conditions chosen, '' the output's own
    std::vector<std::string> ic_roots;
    bool walls = true;                           // false: 'one_void' without the skeleton
};
// '' when the preset can be made of this output, else the reason in a few words ("needs the initial conditions"); a
// missing void catalogue is no reason: the caller has one made
std::string why_not(const std::string& id, const std::shared_ptr<const OutputSet>& out, const std::string& ics,
                    const std::vector<std::string>& ic_roots);
// the smoothing's default and least value for the preset, Mpc; nullopt when it has none
struct Smoothing {
    double value = 0, least = 0;
};
std::optional<Smoothing> smoothing_of(const Request& q);
std::string smoothing_name(const std::string& id);     // what its smoothing is kept under: presets of one skeleton share it
std::string key_of(const Request& q);            // what makes a request's picture: its settings and the files it is read from
double need_bytes(const Request& q);             // the memory a skeleton not made yet takes; 0 where there is none to make

struct Look {                                    // how the volume is drawn: the 3D view's own settings
    double lo = 0, hi = 1, opacity = 0.3, gamma = vol::kDefaultGamma;   // lo, hi on the volume's scale (log10 when 'log')
    std::vector<std::array<uint8_t, 3>> colours; // 256
    bool shade = false;
};
struct Mark {                                    // a line of the key
    std::array<uint8_t, 3> rgb{0, 0, 0};
    std::string text;
};
struct Bar {
    std::string label;
    double lo = 0, hi = 1;                       // log10 when 'log'
    bool log = false;
    std::vector<std::array<uint8_t, 3>> colours;
};
struct Built {
    std::shared_ptr<const vol::Prepared> volume;
    std::string field;                           // what the volume holds: "Density", "Streams"…
    Look look;
    std::shared_ptr<const scene::Scene> scene;   // null: the volume alone
    std::vector<Mark> key;
    std::optional<Bar> bar;                      // the shapes' colours
    bool volume_bar = false;                     // the volume's own colours are the bar
    std::string note;                            // a word on what is shown ("the 4000 heaviest halos")
    double smoothing = 0;
};
std::shared_ptr<const Built> build(const Request& q, vol::Progress* progress = nullptr);     // (the last two are kept)
int64_t drop();                                  // forget them, and the skeletons in memory; the bytes freed

// the voids' spheres here: out to where the matter inside is a fifth of the mean density (the grid as it is, unsmoothed);
// a catalogue with hardly any of those (early times): the ellipsoids' mean radius, then R_v
std::vector<double> void_radii(const VoidCatalogue& c);
double void_radius(const VoidCatalogue& c, int64_t k);       // of one void: the first of the three it has
// the largest of those the map shows that hardly overlap, the largest first; 'first' (a row, where >= 0) before them
std::vector<int64_t> largest_voids(const VoidCatalogue& c, int most, int64_t first = -1);

// for the tests: {id, lo, hi, detail, [smoothing, ics, voids [[x, y, z, r]], row]}
Request request_of(const boost::json::object& j, const std::shared_ptr<const OutputSet>& out);
std::vector<std::array<uint8_t, 3>> ramp(const std::vector<std::pair<double, std::array<int, 3>>>& stops);
// the number of directions the matter of each cell has collapsed along (0 to 3, from the caustic class), averaged over the
// window's blocks
vol::Average collapse_window(const OutputSet& o, const V3& lo, const V3& hi, int detail, vol::Progress* progress = nullptr);

}  // namespace lamina::explore::presets
