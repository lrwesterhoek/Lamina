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
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/jobs/launcher_text.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/base/util.h"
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

// a run on a file of one's own, wherever its outputs are: a twin's, a zoom's and a box's of a set too
static bool own_file(const runlog::RunRecord& rec) { return rec.sim.empty() || (rec.kind != "tng" && rec.kind != "quijote" && rec.kind != "other"); }

// the settings file beside a run's log, where it is of this run
static std::optional<json::object> side_of(const runlog::RunRecord& rec) {
    auto side = runlog::custom_settings(rec);
    if (side && !own_file(rec) && !settings_of(*side, rec)) side.reset();
    return side;
}

// The settings of a run, in a job of the Grids tab: of a simulation ("grids": over those of 'on') or of a file of one's own
// ("custom"); nullopt and why where they cannot be read
std::optional<std::pair<std::string, json::object>> JobTabs::settings_of_run(const runlog::RunRecord& rec, const std::optional<json::object>& side,
                                                                             const jobs::RunSpec& on, std::string& why) const {
    if (rec.command.empty()) return why = "no settings in its log", std::nullopt;
    if (rec.older()) return why = "too old, its settings cannot be read", std::nullopt;
    const bool own = own_file(rec);
    if (own || side) {
        if (!side) return why = "no settings file", std::nullopt;
        // the tab's machine use stays (it is about this machine now, not about the run)
        json::object d = *side;
        if (!rec.sim.empty()) add_from_log(d, rec);
        d["run_mode"] = custom.run_mode;
        d["start_over"] = false;
        return std::pair{std::string("custom"), std::move(d)};
    }
    // a run log does not say which of its flags were chosen: the loaded job is the run's on Automatic, but for double
    // precision and a sampled PS-DTFE run's count (keep_run_count)
    json::object d = on.to_dict();
    for (const auto& kv : rec.settings())      // (its 'quality': the log's cell average)
        if (d.contains(kv.key())) d[kv.key()] = kv.value();
    if (rec.estimator() == "ps") d["stream_twins"] = rec.stream_twins(), d["density_weighted"] = rec.density_weighted();
    d["advanced"] = rec.precision() == "double" ? json::object{{"precision", "double"}} : json::object();
    d["sim"] = rec.sim;
    d["snapshots"] = rec.snap ? json::array{json::value(*rec.snap)} : json::array{};
    d["output"] = "grids";                     // (a run log is a run of the grid files, never a slice stack)
    d["start_over"] = false;
    return std::pair{std::string("grids"), std::move(d)};
}

void JobTabs::load_run_settings(const runlog::RunRecord& rec) {
    if (rec.command.empty() || rec.older()) return load_run_settings(rec, std::nullopt);       // (says why not)
    fetch([this, rec] { return [this, rec, side = side_of(rec)] { load_run_settings(rec, side); }; });
}

void JobTabs::load_run_settings(const runlog::RunRecord& rec, const std::optional<json::object>& side) {
    const auto say = [this](const std::string& m) {
        if (status_message) status_message(m);
    };
    std::string why;
    const auto set = settings_of_run(rec, side, spec, why);
    if (!set) return say(rec.prefix + ": " + why);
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
    if (set->first == "custom") {
        custom = jobs::CustomSpec::from_dict(set->second);
        jobs::keep_run_count(custom, rec);      // (the sidecar holds no count; its log's command does)
        load_into_widgets();
        set_current_tab(OWN);
        changed();
        loaded(true);
        return;
    }
    kept_ticks_[0][spec.sim] = spec.snapshots;
    spec = jobs::RunSpec::from_dict(set->second);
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

// a run again with its own settings and 'more': words of FIELDS, "caustics" (Explore's "Missing…"); nullopt and why
std::optional<jobqueue::Built> JobTabs::run_again(const runlog::RunRecord& rec, const std::vector<std::string>& more, std::string& why) const {
    jobs::RunSpec on;                          // (nothing of the page but the machine it runs on)
    on.data_root = spec.data_root, on.run_mode = spec.run_mode, on.scratch_dir = spec.scratch_dir, on.tess_folder = spec.tess_folder;
    on.slice_plane = rec.word_after("--sample-points");
    on.slice_vel_grad = rec.has("--pts-vel-grad");
    if (const auto f = rec.fields(); !f.empty()) on.fields = f;
    const auto set = settings_of_run(rec, side_of(rec), on, why);
    if (!set) return std::nullopt;
    // (its grids and no others: a simulation of that name can lie in several places)
    const std::string at = canonical_path(runlog::output_root(rec));
    const auto same = [&](const std::string& root) { return canonical_path(root) == at; };
    const auto add = [&](jobs::JobSpec& s) {
        jobs::keep_run_count(s, rec);
        for (const std::string& w : more) {
            const std::string plain = w.substr(0, w.size() - (ends_with(w, "_a") ? 2 : 0));
            if (w == "caustics") s.caustics = true;
            else if (!jobs::detail::contains(s.fields, w) && !jobs::detail::contains(s.fields, plain)) s.fields.push_back(w);
        }
        return jobqueue::Built::of(set->first, s.to_dict());
    };
    if (set->first == "custom") {
        jobs::CustomSpec s = jobs::CustomSpec::from_dict(set->second);
        if (!same(s.output_root())) return why = "its settings are of other grids", std::nullopt;
        return add(s);
    }
    jobs::RunSpec s = jobs::RunSpec::from_dict(set->second);
    const auto root = [&] {
        return s.snapshots.empty() ? "" : s.sim_path() + "/snapdir_" + jobs::detail::snap3(s.snapshots[0]) + "/" + (s.estimator() == "ps" ? s.output_prefix : "output");
    };
    if (!same(root())) s.data_root = std::filesystem::path(at).parent_path().parent_path().parent_path().generic_string();
    if (!same(root())) return why = "its simulation is not in the data folder", std::nullopt;
    return add(s);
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
    fetch([this, snapshot, output_dir] {
        const std::filesystem::path ics = std::filesystem::path(snapshot).parent_path().parent_path() / "ics" / "ics.hdf5";
        std::error_code ec;
        const std::string there = std::filesystem::is_regular_file(ics, ec) ? ics.generic_string() : "";
        return [this, snapshot, output_dir, there, unit = twin_unit(snapshot)] { use_twin_snapshot(snapshot, output_dir, there, unit); };
    });
}

void JobTabs::use_twin_snapshot(const std::string& snapshot, const std::string& output_dir, const std::string& ics, double unit) {
    jobs::CustomSpec& c = custom;
    c.input_file = snapshot;
    c.input_type = 105;
    c.dim_ = 3;
    c.mpc_unit = unit;
    c.periodic = true;
    c.box.clear();
    c.estimator_ = "ps";
    c.quality = "exact";
    c.elements = "quadratic";
    c.lattice_sites = "ids";
    if (!ics.empty()) {
        c.lagrangian = "separate";
        c.lagrangian_file = ics;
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
void JobTabs::use_zoom(const std::string& folder, const std::function<void(bool)>& done) {
    struct Zoom {
        std::string snapshot, output_dir;
        double unit = 1;
        bool own_starts = true;                    // the snapshot has its initial positions (Gadget-4's have none)
        int64_t grid = 0;
        std::vector<double> window;
    };
    fetch([this, folder, done]() -> Looks::Then {
        const auto j = read_json_file(folder + "/zoom.json");
        const auto snaps = simjobs::run_snapshots(folder);
        if (!j || !j->is_object() || snaps.empty())
            return [done] {
                if (done) done(false);
            };
        Zoom z{snaps.back(), runs::grids_folder_of(snaps.back()), twin_unit(snaps.back()), jobs::hdf5_has(snaps.back(), "InitialCoordinates").value_or(true), 0, {}};
        if (const json::value* w = j->as_object().if_contains("window"); w && w->is_object()) {
            z.grid = json_int(w->as_object().at("grid"));
            for (const json::value& v : w->as_object().at("mpc_h").as_array()) z.window.push_back(json_num(v) / z.unit);
            z.window = runs::cube_window(z.window, runs::read_run(folder)->box, z.grid);
        }
        return [this, z, folder, done] {
            jobs::CustomSpec& c = custom;
            c.input_file = z.snapshot;
            c.input_type = 105;
            c.dim_ = 3;
            c.mpc_unit = z.unit;
            c.periodic = true;
            c.box.clear();
            c.estimator_ = "ps";
            c.quality = "exact";
            c.elements = "delaunay";
            c.lattice_sites = "positions";
            c.vertex_mass = false;
            c.lagrangian = z.own_starts ? "file" : "separate";
            c.lagrangian_file = z.own_starts ? "" : folder + "/ics/ics.hdf5";
            c.window = z.window;
            if (z.grid > 0) c.grid = z.grid;
            for (const char* f : {"density_a", "velocity_a"})
                if (std::find(c.fields.begin(), c.fields.end(), f) == c.fields.end()) c.fields.push_back(f);
            c.sample_points.clear();
            c.output_dir = z.output_dir;
            c.output_name = "ps_output";
            c.normalise();
            load_into_widgets();
            set_current_tab(OWN);
            changed();
            if (status_message) status_message("Grids is set up for the zoom's cluster");
            if (done) done(true);
        };
    });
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
    if (tabs_->currentIndex() != GRIDS) return;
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
