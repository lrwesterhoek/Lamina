// The Runs tab's Load settings (a run's options back into the Grids tab), the Grids tab set up for a simulation
// that the app has made (a lattice twin, a zoom), and its new hi-res slice as Explore's map shows it
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTabWidget>

#include "job_tabs.h"
#include "../analysis/launcher_text.h"
#include "../analysis/run_layout.h"
#include "../analysis/util.h"
#include "twin_dialog.h"
#include "widgets.h"

namespace lamina::app {

// ================================================================ Load settings
// what the settings beside a run leave out ('lamina runs grids' and 'box-set' write only what Explore reads): from its log
static void add_from_log(json::object& d, const runlog::RunRecord& rec) {
    const json::object keys = jobs::CustomSpec().to_dict();
    json::object log;
    for (const auto& kv : rec.settings())
        if (keys.contains(kv.key())) log[kv.key()] = kv.value();
    log["output_dir"] = std::filesystem::path(rec.path).parent_path().generic_string();
    log["output_name"] = rec.prefix;
    const std::vector<std::string> words = runlog::shlex_split(rec.command).value_or(std::vector<std::string>{});
    if (rec.smooth() && rec.has("--ps-starts-as-given")) log["starts_as_given"] = true;
    for (const auto& [option, key] : {std::pair{"--ps-lagrangian-input", "lagrangian_file"}, {"--ps-cell-streams", "cell_streams"},
                                      {"--ps-halo-release", "halo_release"}})
        if (const auto it = std::find(words.begin(), words.end(), option); it != words.end() && it + 1 != words.end()) log[key] = *(it + 1);
    if (log.contains("lagrangian_file")) log["lagrangian"] = "separate";
    if (rec.has("--ps-flat-tets")) log["flat_tets"] = true;
    log["stream_twins"] = rec.stream_twins();
    log["density_weighted"] = rec.density_weighted();
    for (const auto& kv : log)
        if (!d.contains(kv.key())) d[kv.key()] = kv.value();
}

// Is the settings file beside a log of its run? A run from another page leaves an earlier own-file run's where it was.
static bool settings_of(const json::object& side, const runlog::RunRecord& rec) {
    const jobs::CustomSpec c = jobs::CustomSpec::from_dict(side);
    runlog::RunRecord was;
    for (const std::string& w : c.own_command()) was.command += w + " ";
    const auto sorted = [](std::vector<std::string> v) {
        std::sort(v.begin(), v.end());
        return v;
    };
    // (the log's command has the words as given, without quotes: a path with spaces is looked for whole)
    return rec.command.find(" " + runlog::expand_user(c.input_file) + " ") != std::string::npos && c.estimator() == rec.estimator() &&
           was.grid() == rec.grid() && was.has("--exact") == rec.exact() && was.smooth() == rec.smooth() && sorted(was.fields()) == sorted(rec.fields());
}

void JobTabs::load_run_settings(const runlog::RunRecord& rec) {
    auto say = [this](const std::string& m) {
        if (status_message) status_message(m);
    };
    if (rec.command.empty()) {
        say(rec.prefix + ": no settings in its log");
        return;
    }
    if (rec.older()) {
        say(rec.prefix + ": too old, its settings cannot be read");
        return;
    }
    const auto loaded = [&](bool in_custom) {
        char n3[24] = "";
        if (rec.snap) std::snprintf(n3, sizeof n3, " %03lld", static_cast<long long>(*rec.snap));
        const char* left = in_custom ? ""
                           : rec.smooth() && rec.has("--ps-starts-as-given")      // (Grids has no Extra options)
                               ? ", but for its starting positions taken as given"
                           : rec.precision() == "double" && jobs::job_precision(spec) != "double"      // (not built here)
                               ? ", but for its double precision"
                               : "";
        say("Loaded the settings of " + (rec.sim.empty() ? rec.prefix : rec.sim + n3 + " (" + rec.prefix + ")") + left);
    };
    // a run on a file of one's own, wherever its outputs are: a twin's, a zoom's and a box's of a set too
    auto side = runlog::custom_settings(rec);
    const bool own = rec.sim.empty() || (rec.kind != "tng" && rec.kind != "quijote" && rec.kind != "other");
    if (side && !own && !settings_of(*side, rec)) side.reset();
    if (own || side) {
        if (!side) {
            say(rec.prefix + ": no settings file");
            return;
        }
        // the tab's machine use stays (it is about this machine now, not about the run)
        json::object d = *side;
        if (!rec.sim.empty()) add_from_log(d, rec);
        d["run_mode"] = custom.run_mode;
        d["start_over"] = false;
        custom = jobs::CustomSpec::from_dict(d);
        jobs::keep_run_count(custom, rec);      // (the sidecar holds no count; its log's command does)
        load_into_widgets();
        set_current_tab(OWN);
        changed();
        loaded(true);
        return;
    }
    // a run log does not say which of its flags were chosen: the loaded job is the run's on Automatic, but for double
    // precision and a sampled PS-DTFE run's count (keep_run_count)
    kept_ticks_[0][spec.sim] = spec.snapshots;
    json::object d = spec.to_dict();
    for (const auto& kv : rec.settings())      // (its 'quality': the log's cell average)
        if (d.contains(kv.key())) d[kv.key()] = kv.value();
    if (rec.estimator() == "ps") d["stream_twins"] = rec.stream_twins(), d["density_weighted"] = rec.density_weighted();
    d["advanced"] = rec.precision() == "double" ? json::object{{"precision", "double"}} : json::object();
    d["sim"] = rec.sim;
    d["snapshots"] = rec.snap ? json::array{json::value(*rec.snap)} : json::array{};
    d["output"] = "grids";                     // (a run log is a run of the grid files, never a slice stack)
    d["start_over"] = false;
    spec = jobs::RunSpec::from_dict(d);
    spec.plan_only = pipe.slice = false;       // (its slice, if it has one, is on disk)
    pipe.sims.clear();
    jobs::keep_run_count(spec, rec);
    sim = rec.sim;
    load_into_widgets();
    fill_sim_dependent();
    set_current_tab(GRIDS);
    changed();
    loaded(false);
}

// a twin's or zoom's length unit: 1 Mpc in its files' Mpc/h (its h), so its grids are in Mpc like every other simulation's
static double twin_unit(const std::string& snapshot) {
    const std::string folder = runs::marked_folder(snapshot);
    const double h = folder.empty() ? 0 : runs::read_run(folder)->h;
    return h > 0 ? h : 1.0;
}

// A lattice twin's snapshot (twin_dialog.cc's Use): the file page set for curved cells on it. The twin's snapshots
// hold Gadget-4's positions in Mpc/h and IDs in N-GenIC's lattice order, so the sites come from the IDs; the
// initial conditions monofonIC wrote are given too, so the run checks the IDs against them. The rest of the page
// stays as it was but what curved cells refuse (fields other than the density, velocity, its gradient and
// dispersion; sample points, cusps, halo release).
void JobTabs::use_twin_snapshot(const std::string& snapshot, const std::string& output_dir) {
    jobs::CustomSpec& c = custom;
    c.input_file = snapshot;
    c.input_type = 105;
    c.dim_ = 3;
    c.mpc_unit = twin_unit(snapshot);
    c.periodic = true;
    c.box.clear();
    c.estimator_ = "ps";
    c.quality = "exact";
    c.elements = "quadratic";
    c.lattice_sites = "ids";
    const std::filesystem::path ics = std::filesystem::path(snapshot).parent_path().parent_path() / "ics" / "ics.hdf5";
    std::error_code ec;
    if (std::filesystem::is_regular_file(ics, ec)) {
        c.lagrangian = "separate";
        c.lagrangian_file = ics.generic_string();
    }
    std::vector<std::string> kept;
    for (const auto& f : c.fields)
        for (const auto& [name, text] : texts::ps_fields())
            if (name == f) kept.push_back(f);
    for (const char* f : {"density_a", "velocity_a"})
        if (std::find(kept.begin(), kept.end(), f) == kept.end()) kept.push_back(f);
    c.fields = kept;
    c.sample_points.clear();
    if (!c.window.empty()) c.grid = jobs::CustomSpec().grid;     // (a size for the window alone, a zoom's: far too large here)
    c.window.clear();
    c.caustic_cusps = false;
    c.halo_release_ = 0.0;
    c.output_dir = output_dir;
    if (output_dir.empty()) {                    // (a folder without its twin.json: the snapshot's own number)
        const std::filesystem::path f(snapshot);
        const std::string own = f.stem().generic_string();
        c.output_dir = (f.parent_path().parent_path() / ("snapdir_" + own.substr(own.rfind('_') + 1))).generic_string();
    }
    c.output_name = "ps_output";
    c.normalise();
    load_into_widgets();
    set_current_tab(OWN);
    changed();
    if (status_message) status_message("Grids is set up for curved cells on " + std::filesystem::path(snapshot).filename().generic_string());
}

// A zoom simulation's last snapshot (zoom_dialog.cc's Use): PS-DTFE in the window around the cluster that 'lamina zoom'
// wrote into zoom.json. The snapshot carries its own initial positions, and PS-DTFE reads every particle size of a zoom
// and refines only the Delaunay cells (curved cells take one lattice).
bool JobTabs::use_zoom(const std::string& folder) {
    const auto j = read_json_file(folder + "/zoom.json");
    const auto snaps = simjobs::run_snapshots(folder);
    if (!j || !j->is_object() || snaps.empty()) return false;
    jobs::CustomSpec& c = custom;
    c.input_file = snaps.back();
    c.input_type = 105;
    c.dim_ = 3;
    c.mpc_unit = twin_unit(c.input_file);
    c.periodic = true;
    c.box.clear();
    c.estimator_ = "ps";
    c.quality = "exact";
    c.elements = "delaunay";
    c.lattice_sites = "positions";
    c.vertex_mass = false;
    const std::string ics = folder + "/ics/ics.hdf5";
    const bool own = jobs::hdf5_has(c.input_file, "InitialCoordinates").value_or(true);     // (Gadget-4's snapshots have none)
    c.lagrangian = own ? "file" : "separate";
    c.lagrangian_file = own ? "" : ics;
    c.window.clear();
    if (const json::value* w = j->as_object().if_contains("window"); w && w->is_object()) {
        c.grid = json_int(w->as_object().at("grid"));
        for (const json::value& v : w->as_object().at("mpc_h").as_array()) c.window.push_back(json_num(v) / c.mpc_unit);
        c.window = runs::cube_window(c.window, runs::read_run(folder)->box, c.grid);
    }
    for (const char* f : {"density_a", "velocity_a"})
        if (std::find(c.fields.begin(), c.fields.end(), f) == c.fields.end()) c.fields.push_back(f);
    c.sample_points.clear();
    c.output_dir = runs::grids_folder_of(c.input_file);
    c.output_name = "ps_output";
    c.normalise();
    load_into_widgets();
    set_current_tab(OWN);
    changed();
    if (status_message) status_message("Grids is set up for the zoom's cluster");
    return true;
}

// ================================================================ From Explore
// that map's slice, or why it is none of this simulation
static ShownSlice slice_of(const std::function<ShownSlice()>& explore, const std::string& sim) {
    ShownSlice s;
    s.why = "Explore shows no map";
    if (explore) s = explore();
    if (s.why.empty() && s.sim != sim) s.why = "Explore shows " + (s.sim.empty() ? std::string("another file") : s.sim);
    return s;
}

void JobTabs::sync_from_explore() {
    from_explore_->setVisible(plane_combo_->findData(kNewSlice) >= 0);
    const std::string why = slice_of(explore_slice, sim).why;
    from_explore_->setEnabled(why.empty());
    from_explore_->setToolTip(why.empty() ? QString("Its map's axis, position, thickness and window") : qs(why));
}

void JobTabs::from_explore() {
    const ShownSlice s = slice_of(explore_slice, sim);
    if (!s.why.empty() || plane_combo_->findData(kNewSlice) < 0) return sync_from_explore();
    const auto mpc = [](double x) {               // (four decimals: a thousandth of a cell and finer)
        QString t = QString::number(x, 'f', 4);
        while (t.endsWith('0')) t.chop(1);
        return t.endsWith('.') ? t.chopped(1) : t;
    };
    loading_ = true;
    plane_combo_->setCurrentIndex(plane_combo_->findData(kNewSlice));
    p_axis_->setCurrentIndex(s.axis);
    p_center_->setText(mpc(s.position));
    p_planes_->setValue(s.thickness > 0 ? std::max<int>(p_planes_->value(), jobs::kPlaneGhostingMin) : 1);
    if (s.thickness > 0) p_thick_->setValue(s.thickness);
    const std::string uv = jobs::slice_axes(std::string(1, "xyz"[s.axis]));
    QStringList window;
    for (const char a : uv)
        for (const double x : s.part[size_t(a - 'x')]) window << mpc(x);
    p_window_->setText(s.whole ? QString() : window.join(' '));
    loading_ = false;
    changed();
}

}  // namespace lamina::app
