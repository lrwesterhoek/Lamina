// The Preset menus of Explore's Display, Zoom and Compare tabs: each preset sets the controls for one picture (the 3D
// tab has its own menu, presets3d.h). A preset is a list of controls with their values, and what it does beyond them:
// which slice, which part of it, which panels. 'none' puts back the controls that still stand as the preset set them; a
// control the picture needs that is changed by hand ends the preset, with nothing put back.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <QImage>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "explore_layers.h"
#include "explore_missing.h"
#include "explore_save.h"
#include "explore_zoom_steps.h"
#include "view_line.h"

class QComboBox;
class QFormLayout;
class QTimer;
class QWidget;

namespace lamina::explore {
struct GrowthMatch;
struct VoidCatalogue;
}

namespace lamina::app {

class ExploreControls;
struct GridRequest;
struct MapResult;
struct SliceGeom;
struct VoidLook;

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
    bool one_void = false;                             // ... its own menu under the presets': one of the voids,
    bool whole = false;                                // ... or the whole slice
    bool ground = false;                               // stands on void_ground: smoothed as the voids are, also when that changes
    bool follows = false;                              // follows the void clicked (also without a catalogue) and the voids' smoothing
    bool turns = false;                                // placed again on slices along another axis (one about voids is)
    std::vector<std::string> needs;                    // what makes it grey when it is not there (preset_needs.h)
    std::function<std::string()> why;                  // why the output shown cannot have it ('': it can), a few words
    std::function<boost::json::object()> settings;     // control -> value, set in this order; "~control": free to change after
    std::function<Placed()> place;                     // the slice, the part of it, the panels
    std::function<void()> leave;                       // what place() put on screen goes
};

// the density as the voids were found in it, light, with its contour lines: what their shapes follow ('sigma': Mpc)
boost::json::object void_ground(double sigma);
// all of them, as the menus under Voids have it
boost::json::object voids_drawn(const char* shape, const char* shade, const char* arrows);
boost::json::object joined(boost::json::object to, const boost::json::object& more);

// The presets of the map, the zooms and the figure grid, and the one that is on.
class MapPresets {
public:
    struct PresetOn {
        std::string id;
        Picture view = Picture::map;              // what was shown before it
        boost::json::object before, set;          // the controls' values before it, and as it set them
        boost::json::object own, as_set;          // ... of everything remembered (controls_state)
        bool restored = false;                    // it was on when the last session ended
        bool left = false;                        // another view was opened by hand (that may have given way to the map since)
        bool waiting = false;                     // for the void catalogue, or for what its place() waits for (Placed::coming)
        std::string why;                          // it could not be placed
        std::optional<int64_t> chosen, picked;    // the void chosen before it, and as it left that (its own, or none: not among those it draws)
        std::string chosen_of;                    // ... of this catalogue
        double place = -1, place_set = -1;        // the slice's place along its axis (keep_frac_) before it, and as it set it
        int axis_own = 0, axis_set = 0;           // ... and that axis (keep_axis_)
        std::shared_ptr<const explore::OutputSet> out, last;     // the output shown when it was chosen, and the last one since
        std::map<char, std::set<int>> led = {};   // of the panels before it (GridPanel::Led)
        std::array<std::string, 2> shown = {};    // the field and component that those follow: the user's
        bool turned = false, squares_over = false;       // the axis was turned by hand since: the grid's steps and the nested squares went
        std::function<void(bool)> steps = {};     // puts the zoom steps back that were on its hi-res slice (null: none)
        std::optional<ZoomSteps::GridSteps> grid_steps = {};      // the figure grid's, when it was the view before it
        int axis = -1;                            // the slices' axis it was placed on
        double sigma = 0;                         // the voids' smoothing it was placed at
        std::shared_ptr<const VoidLook> look = nullptr;          // ... and how they were drawn (a preset on their ground)
    };
    explicit MapPresets(ExploreControls& controls) : c_(controls) {}

    // ---- the menus, one on each of the tabs
    void add_menu(QFormLayout* form, const std::string& menu);
    void list_voids();                            // the Void menu, as the catalogue and the choice are now
    QWidget* widget(const std::string& name) const;
    void list_presets();
    void presets_listed();
    void preset_files();
    void add_preset(ViewPreset p);                // tests: one more in its menu
    std::string preset_why(const ViewPreset& p) const;
    MissingPresets::Shown missing_shown() const;  // what "Missing…" looks for, and its way to the run queue
    MissingPresets::Queue missing_queue() const;
    bool missing_looking() const;

    // ---- the preset that is on
    const PresetOn* preset_now() const { return preset_on_ ? &*preset_on_ : nullptr; }
    const ViewPreset* preset() const { return preset_on_ ? preset(preset_on_->id) : nullptr; }      // (null: none)
    const ViewPreset* preset(const std::string& id) const;
    bool preset_waiting() const { return preset_on_ && preset_on_->waiting; }
    bool about_one() const { return preset() && preset()->one_void && preset_on_->set.contains("void"); }        // (of its own menu)
    bool preset_applying() const { return preset_applying_ > 0; }
    bool busy() const;
    boost::json::object end_preset(bool back, bool next = false);       // what is remembered without it
    boost::json::value preset_dump() const;
    void preset_state(boost::json::object& d) const;         // the preset on, in what is remembered
    void restore_preset(const boost::json::object& d, boost::json::object as_set);
    void preset_forget_waits() { preset_waits_.reset(); }

    // ---- what the tab tells it: the preset follows, is placed again, or ends
    void preset_soon();
    void preset_place();
    void preset_waited();
    void preset_map_drawn();
    void preset_output(bool other);
    void preset_view(Picture p);
    void preset_turned_by_hand();
    bool preset_was_turned() const { return preset_turned_; }
    void field_along();                           // ... with a field chosen by hand
    bool own_panels(const PresetOn& on) const;    // the figure grid on screen is the user's, shown by hand
    bool panels_apart() const { return grid_apart_; }
    void leave_panels();                          // for an output opened by hand: the map, also after the preset
    // whether emptied_divergence of the output shown opens no file; else its cosmology is read on a thread, and with
    // 'place' the preset on is placed again then
    bool cosmology_read(bool place = false);
    void marks_say(const std::string& row, const std::string& text);
    void marks_redraw(const std::optional<SliceGeom>& g);

    // ---- a wall in phase space (explore_preset_phase.cc): its line, and the chart under the map
    bool phase_on() const { return phase_ != nullptr; }
    bool phase_drawn() const;                     // its dots are on screen: a saved figure has them
    bool phase_close() const;                     // the wall's close-up is shown: no voids drawn over it
    void phase_follow();                          // the map, its view, the line or the tessellation is another now
    void phase_failed(bool other_files = false);  // ... could not be read; or are another snapshot's from here on
    boost::json::value phase_dump() const;
    save::Bundle phase_bundle() const;            // for a saved figure, to be written by a thread (null: no chart)
    std::string phase_title(const std::string& where) const;
    QImage phase_under(QImage map) const;         // the picture on screen with the chart under it, if there is one

    // ---- the walls between voids one after another, and the nested zoom down to a fold (explore_preset_zooms.cc)
    QWidget* wall_row();                          // Previous and Next, under the Zoom tab's Preset menu
    std::string wall_title(const MapResult& r) const;
    std::string wall_line() const;                // ... for the line under the map
    std::optional<VoidLayer> wall_voids(const SliceGeom& g, bool light) const;        // the two voids it lies between
    bool fold_click(double x, double y);          // a click on the nested zoom's picture: the void there

private:
    struct Phase;
    struct ZoomPresets;
    // what the pages of panels need beyond the grids, found on a thread of its own (explore_preset_pages.cc)
    struct PageFinds;

    void add_overlay_presets(std::vector<ViewPreset>& to);   // explore_preset_overlays.cc
    void add_map_presets(std::vector<ViewPreset>& to);       // explore_preset_maps.cc
    void add_void_presets(std::vector<ViewPreset>& to);      // explore_preset_voids.cc
    struct OneVoid {
        std::optional<int64_t> row;               // (none: the whole slice)
        bool whole = false, was = false;          // asked for in the menu; it was about one void before
        bool asked = false;                       // chosen in the menu, or here of what is remembered
    };
    OneVoid one_void();
    // a page about one void (explore_preset_grids.cc)
    std::string page_why() const;
    std::optional<int64_t> page_void(const explore::VoidCatalogue& c) const;
    void page_about(const std::array<double, 3>& centre, double radius, std::optional<int64_t> row);
    bool page_turned(int axis, const GridRequest& q);
    bool voids_ticked() const;
    void add_zoom_presets(std::vector<ViewPreset>& to);      // explore_preset_zooms.cc
    void add_close_ups(std::vector<ViewPreset>& to);         // explore_preset_close_ups.cc
    void add_cluster_menu(QFormLayout* form);                // ... under the zooms' Preset menu
    void add_phase_preset(std::vector<ViewPreset>& to);      // explore_preset_phase.cc
    void add_grid_presets(std::vector<ViewPreset>& to);      // explore_preset_grids.cc
    void add_page_presets(std::vector<ViewPreset>& to);      // explore_preset_pages.cc
    void add_void_pages(std::vector<ViewPreset>& to);        // explore_preset_void_pages.cc

    bool preset_with(const ViewPreset& p, const std::vector<std::string>& more);
    void choose_preset(const std::string& id);
    void put_on(PresetOn on);                     // ... or now
    void preset_follow();
    void preset_placed(const std::string& why, bool coming = false);          // ... or why it could not be, in the status bar
    void preset_again(const std::string& name, const boost::json::value& to);
    void choose_void(int64_t row);                // in the Void menu (VoidMenu::kWhole: the whole slice)
    [[nodiscard]] std::shared_ptr<void> by_preset();         // while it is held, what is set is the preset's doing, not the user's
    bool preset_shown() const;                    // the view is the one it opened
    bool preset_finding() const;
    std::optional<int64_t> preset_void() const;
    boost::json::object own_now(const PresetOn& on, boost::json::object now) const;      // the user's settings, with what was changed since
    std::array<std::string, 2> own_shown() const; // ... the user's, not the preset's
    void panels_along(const std::shared_ptr<const explore::OutputSet>& from, const std::array<std::string, 2>& was);      // the panels shown before it, with the map
    void squares_over(PresetOn& on);              // the squares before it start over, if they went with their axis
    // what a preset needs of a file: 'read' on a thread of its own (it throws nothing, and has nothing of this in it), then
    // 'done' on the window's, if this is still there
    void preset_read(std::function<void()> read, std::function<void()> done);

    std::string divergence_reach();
    std::string void_share(const explore::OutputSet& o, const std::string& field);     // "87% void" ('': not known yet)
    const explore::GrowthMatch* growth_match();     // of the output shown (null: looked for)
    void preset_page(const std::string& layout, const boost::json::array& rows);

    ViewPreset::Placed phase_place();
    void phase_again();
    void phase_show();                            // the slice and the window of the wall found
    void phase_leave();
    void phase_ask();                             // the streams along the line
    void phase_curve();                           // ... in the chart
    bool phase_busy() const;

    QComboBox* zoom_cluster_box() const;
    QWidget* wall_widget(const std::string& name) const;     // wall_previous, wall_next, wall_count
    std::string wall_title(int axis, double position, double half) const;       // of the wall this slice shows: its density
    bool folds_busy() const;
    void zooms_wait(bool searching);              // one of these waits for the void catalogue: said under the menu
    void zooms_again();                           // the output's files were read again
    void zooms_before();                          // the nested zoom as it is, before a preset opens it
    void zooms_along(const std::shared_ptr<const explore::OutputSet>& from, const std::array<std::string, 2>& was);      // ... with the map (panels_along)
    void zooms_turned();                          // ... its squares start over
    boost::json::value zoom_presets_dump() const;

    ExploreControls& c_;
    std::vector<ViewPreset> all_;
    std::map<std::string, QComboBox*> preset_menus_;
    std::map<std::string, MissingPresets*> missing_;          // beside each
    struct VoidBox {
        QFormLayout* form = nullptr;
        QComboBox* box = nullptr;
    };
    std::map<std::string, VoidBox> void_menus_;   // under each
    std::optional<int64_t> void_shown_;           // the void that a page or a zoom is about, chosen or not
    std::shared_ptr<struct VoidSource3D> all_voids_;        // ... those it lists
    std::shared_ptr<const VoidLook> listed_of_;      // ... made of this look
    bool asked_void_ = false;                     // a void was chosen in the Void menu, not on the map
    bool whole_slice_ = false;                    // it was chosen there: no void is, and the view goes back to all of it
    std::optional<PresetOn> preset_on_;
    std::optional<PresetOn> preset_waits_;        // the one that was on in the last session, until the list of outputs is there
    int preset_applying_ = 0;                     // its controls are being set
    QTimer* preset_later_ = nullptr;              // preset_follow, once what changes now has changed
    int preset_reads_ = 0;                        // the preset_read's going on
    bool preset_said_ = false;                    // the status bar's text is of the preset on
    bool marks_said_ = false;                     // the status line has the note of a preset's marks
    bool place_when_drawn_ = false;               // a preset waits for the map asked for now
    bool preset_new_ = false;                     // another one was just chosen in a menu (not the same again)
    bool preset_back_ = false;                    // for leave(): what was there before it comes back
    bool preset_slice_ = false;                   // ... the slice too: it was not moved on by hand
    bool preset_turned_ = false;                  // ... not its zoom: the axis was turned by hand since
    bool preset_zoomed_ = false;                  // ... leave() kept its slice: a zoom made by hand since lies on it
    bool grid_apart_ = false;                     // the map's field goes back to the user's, and the panels stay (end_preset)
    std::string cosmology_of_;                    // the output it was read for last (as well as it can be)
    std::shared_ptr<PageFinds> finds_;
    std::shared_ptr<ZoomPresets> zoom_presets_;
    std::shared_ptr<Phase> phase_;
    std::function<void(bool)> phase_before_;      // puts the slice and the zoom back as they were before it
};

// 1.5 f a H (km/s/Mpc): the velocity divergence that a void tends to as it empties (nullopt: no redshift)
std::optional<double> emptied_divergence(const explore::OutputSet& o);

}  // namespace lamina::app
