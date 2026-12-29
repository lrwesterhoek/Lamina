// The jobs of the app's simulation windows (app/twin_dialog.cc, zoom_dialog.cc, quijote_dialog.cc) without Qt: their
// settings, the commands and checks these give, the words for them, and what a run's folder holds already. The run
// panel and its queue build them by kind ("twin", "zoom", "quijote"; jobqueue.h), the commands when the job starts: a
// run that stopped in the meantime then goes on.
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "jobs.h"
#include "../runs/quijote.h"
#include "../runs/run_layout.h"

namespace lamina::simjobs {

namespace json = boost::json;

// What 'folder' holds of a run of lamina twin or lamina zoom.
struct RunState {
    enum What { none, stopped, finished, running } what = none;
    int there = 0, wanted = 0;                 // the snapshots on the disk; those its settings ask for (0: not known)
    std::string kind;                          // 'twin' (lamina twin) or 'zoom' (lamina zoom); '' its settings are not there
    std::string code;                          // what a stopped run goes on with (pm, tree, gadget4; '' it cannot)
    std::string made_with;                     // the code its settings name
    std::string by;                            // the program that is running there now ("lamina twin, process 1234")
    std::vector<double> redshifts;             // of its settings, the earliest snapshot first
};
RunState run_state(const std::string& folder);
// what sets the run that twin.json in 'folder' describes apart from its box and particles: "seed 4242, w0 = -0.7, 40 steps"
// (the steps only of a run with this 'code'; '' any)
std::string own_words(const std::string& folder, const std::string& code = "");
// how far a run got that 'folder' keeps nothing of to go on from: 0 its settings are there, 1 its initial conditions, 2 it
// was stopped before its first restart file
int begun(const std::string& folder);
// whose settings 'folder' holds: 'twin' (a 1 Gpc box too), 'zoom', 'set', 'quijote'; '' none of these
std::string folder_kind(const std::string& folder);
std::vector<std::string> run_snapshots(const std::string& folder);    // <folder>/output/snapshot_*.hdf5, in order
bool program_found(const std::string& name_or_path);

class SimJob {
public:
    virtual ~SimJob() = default;
    virtual std::string kind() const = 0;
    virtual json::object to_dict() const = 0;                 // every setting, always
    virtual std::vector<jobs::Step> steps() const = 0;
    virtual jobs::Problems problems() const = 0;              // why it cannot run now (errors), in the windows' words
    virtual std::string summary() const = 0;                  // "Twin of TNG300, 624³ particles"
    virtual std::string run_folder() const = 0;               // two jobs of one folder must not run side by side
};
bool sim_kind(const std::string& kind);                       // twin, zoom, quijote
std::shared_ptr<SimJob> from_dict(const std::string& kind, const json::object& d);     // throws std::invalid_argument

// lamina twin <folder>, or lamina box-set <folder> for more than one box
struct TwinSettings : SimJob {
    std::string sim = "TNG300", folder, redshifts = "0", check, monofonic = "monofonIC", gadget = "Gadget4";
    std::string code = "pm";                   // pm (lamina's particle-mesh run), tree (its tree code) or gadget4
    int particles = 624;
    int boxes = 1;                             // more: a box set, each box with its own seed
    std::string keep = "snapshots";            // of a set: what stays of each box ("": the set's own choice)
    int grid = 0;                              // of a set: its density grid, cells per axis (0: the set's own, or set_grid's)
    bool no_dark_energy = false;               // of a set: its boxes also without dark energy, in a set beside it, and the two compared
    bool ics_only = false;
    bool set() const { return boxes > 1; }
    double box_mpc = 0;                        // a run with a size of its own (sim 'custom'), from its folder; not kept
    std::string universe;                      // of a set in another universe than TNG's ("no dark energy"), from its folder; not kept
    std::vector<std::string> argv(const std::string& lamina) const;    // without --continue
    bool paired() const { return set() && no_dark_energy; }
    std::string pair_folder() const;           // the set without dark energy: <folder>-no-dark-energy
    std::string pair_problem() const;          // why that cannot be made from this one, or not there; '' it can
    std::vector<std::string> pair_argv(const std::string& lamina) const;       // its command
    std::string figures_folder() const;        // of a set: whose figures show the most, the comparison's once there is one
    std::string folder_problem() const;        // why this run cannot use the folder; '' it can
    bool goes_on() const;                      // a run that stopped is in the folder, and this goes on with it
    double start() const;                      // the redshift that it starts at
    std::optional<json::object> settings_waiting() const;      // twin.json of this same run, written but not started yet
    bool ics_made() const;                     // its initial conditions are in the folder: no monofonIC needed (twin_ics.h)
    void add_gadget(std::vector<std::string>& argv) const;

    std::string kind() const override { return "twin"; }
    json::object to_dict() const override;
    std::vector<jobs::Step> steps() const override;
    jobs::Problems problems() const override;
    std::string summary() const override;
    std::string run_folder() const override;
    template <class F>
    static void each_option(F&& f) {
        f("sim", &TwinSettings::sim);
        f("particles", &TwinSettings::particles);
        f("folder", &TwinSettings::folder);
        f("redshifts", &TwinSettings::redshifts);
        f("code", &TwinSettings::code);
        f("boxes", &TwinSettings::boxes);
        f("keep", &TwinSettings::keep);
        f("grid", &TwinSettings::grid);
        f("no_dark_energy", &TwinSettings::no_dark_energy);
        f("check", &TwinSettings::check);
        f("ics_only", &TwinSettings::ics_only);
        f("monofonic", &TwinSettings::monofonic);
        f("gadget", &TwinSettings::gadget);
    }
    static TwinSettings from_dict(const json::object& d);
};
// what the run (twin.json) or the box set (set.json) in 'folder' was started with; nullopt: neither is there
std::optional<TwinSettings> settings_in(const std::string& folder);

// The box set in 'folder': how many boxes it was asked for and how many have their tables; 0 boxes: no set is there.
struct SetState {
    int boxes = 0, done = 0;
};
SetState set_state(const std::string& folder);
// of the boxes that a job asks for, how many are still to be made: in its own set and in the one without dark energy
struct ToDo {
    int own = 0, pair = 0;
};
ToDo to_do(const TwinSettings& t);
// what 'keep' leaves of a box, from the least (tables) to all; box-set removes the rest of the boxes that are done too
int keep_level(const std::string& keep);

// lamina zoom <twin> --halo N: one cluster of a finished twin again, with more particles
struct ZoomSettings : SimJob {
    std::string twin, folder, redshifts = "0";
    int halo = 1, refine = 4;                  // (halo 0: none chosen yet)
    int snapshot = -1;                         // of the twin, by number: the one 'halo' was counted in (-1: closest to z = 0)
    bool figures = false;                      // of a finished zoom: its profile and map only
    std::vector<std::string> argv(const std::string& lamina) const;

    std::string kind() const override { return "zoom"; }
    json::object to_dict() const override;
    std::vector<jobs::Step> steps() const override;
    jobs::Problems problems() const override;
    std::string summary() const override;
    std::string run_folder() const override;
    template <class F>
    static void each_option(F&& f) {
        f("twin", &ZoomSettings::twin);
        f("halo", &ZoomSettings::halo);
        f("snapshot", &ZoomSettings::snapshot);
        f("refine", &ZoomSettings::refine);
        f("folder", &ZoomSettings::folder);
        f("redshifts", &ZoomSettings::redshifts);
        f("figures", &ZoomSettings::figures);
    }
    static ZoomSettings from_dict(const json::object& d);
};
// what the zoom in 'folder' was started with (zoom.json); nullopt: none is there
std::optional<ZoomSettings> zoom_in(const std::string& folder);
inline constexpr int kZoomClusters = 50;       // in the window's table (lamina zoom --number)
// lamina zoom's own default, beside the twin: <twin>-zoom-halo1-4x
std::string zoom_folder_default(const std::string& twin, int halo, int refine);
// the finished runs of the data folder that a zoom can start from (<data root>/<box>/<run> with their initial
// conditions), as the menus order them
std::vector<std::shared_ptr<runs::Run>> zoom_parents(const std::string& data_root);
std::string cluster_snapshot(const std::string& twin);         // the snapshot its clusters are searched in: closest to z = 0
bool clusters_known(const std::string& twin);  // lamina zoom --list has been there before: it answers at once

// lamina quijote on a box that Globus has brought: as many of its snapshots as have arrived
struct QuijoteSettings : SimJob {
    std::string cosmology = "fiducial", realization = "0", into, data_root;
    std::vector<int> snaps = {4};              // to download, by Quijote's numbers (004: z = 0)
    bool delete_source = false;
    quijote::Download download() const { return quijote::download(cosmology, realization, snaps, false, into); }
    std::string sim() const { return quijote::sim_name(cosmology, realization); }

    std::string kind() const override { return "quijote"; }
    json::object to_dict() const override;
    std::vector<jobs::Step> steps() const override;
    jobs::Problems problems() const override;
    std::string summary() const override;
    std::string run_folder() const override;
    template <class F>
    static void each_option(F&& f) {
        f("cosmology", &QuijoteSettings::cosmology);
        f("realization", &QuijoteSettings::realization);
        f("into", &QuijoteSettings::into);
        f("data_root", &QuijoteSettings::data_root);
        f("delete_source", &QuijoteSettings::delete_source);
    }
    static QuijoteSettings from_dict(const json::object& d);
};

// "0, 0.5,1" -> {0, 0.5, 1}; throws std::invalid_argument with words for the user on anything else, and on a redshift
// that is not after 'start', where the simulation begins (0: not looked at)
std::vector<double> redshift_list(const std::string& text, double start = 0);
// the same as lamina's --redshifts takes it ("0,0.5,1"); the text without its spaces when it is no list
std::string redshift_arg(const std::string& text);

}  // namespace lamina::simjobs
