// The 3D view's presets: each shows one thing in the box, as a volume, shapes (scene3d.h), a key and a colour bar, whatever
// field the map shows.
#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "caustic_skeleton.h"
#include "explore_data.h"
#include "explore_voids.h"
#include "scene3d.h"
#include "void_bodies.h"
#include "volume3d.h"

namespace lamina::explore::presets {

using view3d::V3;

// what the menu under the presets chooses for one: the whole box or one void of it ...
enum class Of : uint8_t {
    box,                                         // ... in the same picture, closed up on it
    one_void,                                    // ... in a picture of its own
    inside,                                      // always one void
    cluster,                                     // the whole box or one cluster: build() finds those there are, and its window
};
struct Preset {
    const char* id;                              // in the saved settings
    const char* name;                            // in the menu
    bool voids;                                  // needs a void catalogue
    bool skeleton;                               // needs the caustic skeleton (and takes its smoothing); 'one_void': of one alone
    Of of = Of::box;
    const char* table = "";                      // the void table it reads (void_tables.h): "tree" or "fates"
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
    int64_t row = -1;                            // the void chosen (-1: the whole box)
    std::string ics;                             // the initial conditions chosen, '' the output's own
    std::vector<std::string> ic_roots;
    bool walls = true;                           // false: one void without the skeleton
    int cluster = 0;                             // which of Built::clusters, from 1 (0: the whole box)
    std::string table;                           // the void table's file
    int later = 1;                               // which of a fates table's outputs, the first the shown one
};
bool own_window(const Request& q);               // a picture of one void, in a window of its own
bool with_skeleton(const Request& q);
// '' when the preset can be made of this output, else the reason in a few words ("needs the initial conditions"); a
// missing void catalogue is no reason: the caller has one made
std::string why_not(const std::string& id, const std::shared_ptr<const OutputSet>& out, const std::string& ics,
                    const std::vector<std::string>& ic_roots);
// Looks for what the presets read beside the grids (the files of the skeleton, the group catalogue); the words for what
// it found. Under a LastAnswers (util.h) these functions go by what the last look found, and never to the disk
std::string look(const OutputSet& o, const std::string& ics, const std::vector<std::string>& ic_roots);
// what makes it grey when it is not there, of preset_needs.h's keys (a table that the app makes itself does not)
std::vector<std::string> needs(const std::string& id);
// the smoothing's default and least value for the preset, Mpc; nullopt when it has none
struct Smoothing {
    double value = 0, least = 0;
};
std::optional<Smoothing> smoothing_of(const Request& q);
double table_smoothing(const Request& q);        // Mpc, what the preset's void table is asked for with; 0: it reads none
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
    std::vector<std::pair<double, std::string>> ticks;   // where the scale is neither linear nor log: its own (lo..hi)
};
struct Place {                                   // a void (its row) or a cluster (from 1), where the picture shows it
    int64_t row;
    V3 centre;
    double radius;
};
struct Built {
    std::shared_ptr<const vol::Prepared> volume;
    std::string field;                           // what the volume holds: "Density", "Streams"…
    Look look;
    std::shared_ptr<const scene::Scene> scene;   // null: the volume alone
    std::string head;                            // before the key
    std::vector<Mark> key;
    std::optional<double> later;                 // 'fates': the redshift the voids are followed to
    std::optional<Bar> bar;                      // the shapes' colours
    bool volume_bar = false;                     // the volume's own colours are the bar
    std::string note;                            // a word on what is shown ("the 4000 heaviest halos")
    double smoothing = 0;
    std::vector<std::string> clusters;           // those to choose from, the heaviest first, and the one shown, from 1
    int cluster = 0;                             // (0: the whole box, or another preset)
    std::vector<Place> places;                   // the voids or clusters that a picture of the whole box is about
    std::string subject;                         // what a picture is of, beside the preset's name ("M₂₀₀c = 1.3×10¹⁴ M☉")
};
// 'first' is handed the picture without its shapes as soon as the volume is there, where the shapes take a while more. The
// last few pictures are kept
std::shared_ptr<const Built> build(const Request& q, vol::Progress* progress = nullptr,
                                   const std::function<void(std::shared_ptr<const Built>)>& first = nullptr);
std::shared_ptr<const Built> kept(const Request& q);         // this request's, when it is kept (else null)
int64_t held();                                  // their bytes, and those of the skeletons in memory
int64_t drop();                                  // forget them; the bytes freed

// the voids' spheres here: out to where the matter inside is a fifth of the mean density (the grid as it is, unsmoothed);
// a catalogue with hardly any of those (early times): the ellipsoids' mean radius, then R_v
std::vector<double> void_radii(const VoidCatalogue& c);
double void_radius(const VoidCatalogue& c, int64_t k);       // of one void: the first of the three it has
std::string radius_name(const VoidCatalogue& c, int64_t k);  // ... and which of them that is
// the largest of those the map shows that hardly overlap, the largest first; 'first' (a row, where >= 0) before them; by
// void_radii, or by those given
std::vector<int64_t> largest_voids(const VoidCatalogue& c, int most, int64_t first = -1, const std::vector<double>* radii = nullptr);
// the smallest of the largest voids (c.r_largest) of which a slice cuts 'cut': one of radius R lies across 2 R / L of the
// slices (Mpc, half ones; infinite: there are none)
double least_radius(const VoidCatalogue& c, double cut);
// the void of this catalogue that one at 'at' (Mpc) in a box of side 'box' is, of another output or smoothing: the nearest with that
// place in its middle
std::optional<int64_t> void_at(const VoidCatalogue& c, const std::array<double, 3>& at, double box);
// all of these for the map's spheres of the largest voids (c.r_largest ..); while most voids are not yet as empty as a fifth
// of the mean, of the ellipsoids' mean radii
void add_largest(VoidCatalogue& c);

// the clusters of an output to choose from, the heaviest first: of its group catalogue, or the densest peaks of its density;
// kept for the last output asked for. Throws (lamina::Cancelled when 'progress' was)
struct Cluster {
    V3 centre{0, 0, 0};
    double radius = 0, mass = 0;                 // R200c (comoving Mpc) and M200c (Msun)
};
std::vector<Cluster> clusters(const std::shared_ptr<const OutputSet>& o, vol::Progress* progress = nullptr);
std::string cluster_line(const std::vector<Cluster>& all, size_t k);           // the k-th, as a menu says it

// what 'inside' shows of a void (row -1: of the one with the most voids inside it): its row, and the part of the box they
// take (lo = hi: none). Reads the void table: not on the window's thread
struct Inside {
    int64_t row = -1;
    V3 lo{0, 0, 0}, hi{0, 0, 0};
};
Inside inside(const std::string& table, const OutputSet& o, const VoidCatalogue& voids, int64_t row);

// for the tests: {id, lo, hi, detail, [smoothing, ics, voids [[x, y, z, r]], row, cluster, table, later]}
Request request_of(const boost::json::object& j, const std::shared_ptr<const OutputSet>& out);
std::vector<std::array<uint8_t, 3>> ramp(const std::vector<std::pair<double, std::array<int, 3>>>& stops);
// the number of directions the matter of each cell has collapsed along (0 to 3, from the caustic class), averaged over the
// window's blocks
vol::Average collapse_window(const OutputSet& o, const V3& lo, const V3& hi, int detail, vol::Progress* progress = nullptr);

}  // namespace lamina::explore::presets
