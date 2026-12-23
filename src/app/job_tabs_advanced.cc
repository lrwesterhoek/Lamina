// The opt-in Advanced settings of the run pages (Grids on a TNG simulation or a file of one's own, Pipeline): the
// View menu's switch, off by default, and while it is on a folded group 'Advanced' on each run tab after the tab's own groups, a row per override
// key the tab's job takes, and a grey 'Advanced: ...' line under the tab's 'Runs on' line. The Qt port of
// tests/reference/gui/app_advanced.py (AdvancedMixin).
#include <algorithm>
#include <cstdio>
#include <filesystem>

#include <QComboBox>
#include <QFormLayout>
#include <QLabel>
#include <QLayout>
#include <QScrollArea>
#include <QSettings>
#include <QSpinBox>
#include <QTabWidget>

#include "job_tabs.h"
#include "../analysis/launcher_text.h"
#include "../analysis/run_layout.h"
#include "../analysis/util.h"
#include "twin_dialog.h"
#include "widgets.h"

namespace lamina::app {

namespace {
const char* const kRunTabs[] = {"grids", "custom", "pipeline"};
constexpr const char* kAdvancedSetting = "advanced_settings";
constexpr const char* kAdvancedIntro =
    "For tests and special cases. Automatic lets the code choose, which is right for almost every run.";

// ADVANCED_TIP: (the tooltip, the What's This text after it)
std::pair<std::string, std::string> advanced_tip(const std::string& key) {
    if (key == "gpu")
        return {"CPU, GPU, or CPU + GPU (PS-DTFE Exact: a split run's partitions shared between the two).\n"
                "Automatic: the program picks the device; 'Check memory' names its pick.",
                "Where the grid deposit (PS-DTFE) or the grid interpolation (standard DTFE) runs. Automatic: the program "
                "picks the device for the run; its memory check and its log say which. GPU: every partition on the GPU, "
                "in every Machine use. CPU + GPU: a PS-DTFE Exact run split into partitions deposits some of them on the "
                "CPU cores and the others on the GPU at the same time, at the program's own share for this machine, in "
                "every Machine use (on Automatic, a run the program puts on the GPU does so under Performance only); a "
                "small or unsplit run, or a Machine use that leaves too few cores beside the GPU, deposits on the GPU "
                "alone, and the program's log says which. The GPU is a choice only when the "
                "program this job runs is a GPU build (METAL=1 on a Mac); CPU + GPU only for PS-DTFE in single "
                "precision; the 2D programs run on the CPU."};
    if (key == "nsub")
        return {"Fast only: the sampled deposit's points per cell axis (nSub³ points per cell).\n"
                "More points: a smoother cell average, more time. Automatic: one. Exact uses no samples.",
                "Automatic is the Fast quality's own count, one point per cell axis: quick, with noisy per-cell values "
                "(smooth the grids before use; void catalogues at the usual smoothing come out nearly the same). Exact "
                "is the reference."};
    if (key == "face_gradient")
        return {"How the mean velocity's derivatives (divergence, shear, vorticity) are computed:\n"
                "exact face integrals, or the stream average of each stream's own gradient.",
                "The exact face integrals apply with Exact, in 3D and without the halo release; elsewhere the "
                "job keeps the stream average. Automatic takes the face integrals wherever they apply."};
    if (key == "partition")
        return {"The partitions per axis (p³ partitions, p² in 2D), each triangulated on its own.\n"
                "Automatic: the program's auto-tuner plans them for the memory budget.",
                ""};
    if (key == "max_concurrent")
        return {"How many triangulations are built at once (a cap on the peak memory).\n"
                "Automatic: the program's auto-tuner plans it for the memory budget.",
                ""};
    if (key == "mem_budget_gb")
        return {"The memory the auto-tuner plans the partitions and concurrency for (LAMINA_MEM_BUDGET_GB).\n"
                "Automatic: what is free when the run starts.",
                "Set it lower to leave room for other work, higher when you know the memory will be free (it "
                "may swap)."};
    if (key == "parallel_triangulation")
        return {"On: the parallel insert of the particles into the triangulation, at any size.\n"
                "Automatic: the program's own rule, the parallel insert for large tessellations only.",
                "Two identical runs with the parallel insert still write the same single-precision "
                "grids to the byte; a double-precision job and the point values differ at rounding "
                "(the stream counts do not). It needs a build with TBB."};
    if (key == "ordered_merge")
        return {"How the partitions' grids are added into the result. Automatic: in index order, so two\n"
                "identical runs give bit-identical grids; Completion order: as each partition finishes.",
                "Completion order keeps no staged sub-grids; with more than one concurrent triangulation two "
                "identical runs then differ in the last bits."};
    return {"Which pair of programs runs: single precision (the default), or the double-precision pair\n"
            "(float64 from the input read onward, about twice the memory). Setup builds the pair.",
            "The double-precision pair keeps every position, density and field in float64 from the input read "
            "onward and writes float64 grids."};
}

// ADVANCED_RANGE: the number rows' ranges (the rest are drop-downs)
std::optional<std::pair<int, int>> advanced_range(const std::string& key) {
    if (key == "nsub") return std::pair{1, 6};
    if (key == "partition") return std::pair{1, 8};
    if (key == "max_concurrent") return std::pair{1, 16};
    if (key == "mem_budget_gb") return std::pair{1, 4096};
    return std::nullopt;
}

int64_t override_count(const jobs::JobSpec& s) { return int64_t(jobs::job_advanced(s).size()); }
}  // namespace

QWidget* JobTabs::tab_page(const std::string& tab) const {
    const int index = tab == "grids" ? GRIDS : tab == "custom" ? OWN : PIPELINE;
    return static_cast<QScrollArea*>(tabs_->widget(index))->widget();
}

void JobTabs::advanced_toggled(bool on) {
    if (on == advanced_on_) return;
    read_widgets();                     // the rows' values into the jobs first: what goes back to Automatic
    int64_t cleared = 0;
    if (!on)
        for (const char* tab : kRunTabs) {
            jobs::JobSpec& s = tab_spec(tab);
            cleared += override_count(s);
            s.advanced = json::object();
        }
    set_advanced(on, true);
    refresh();
    if (on_save) on_save();
    if (cleared && status_message)
        status_message("Advanced settings off: " + std::to_string(cleared) + " setting" + (cleared != 1 ? "s" : "") +
                       " back to Automatic");
}

void JobTabs::set_advanced(bool on, bool open_now) {
    advanced_on_ = on;
    if (remember && settings_) settings_->setValue(kAdvancedSetting, on ? "true" : "false");
    if (on_advanced_switched) on_advanced_switched(on);
    if (on && adv_boxes_.empty()) {
        for (const char* tab : kRunTabs) build_advanced_tab(tab);
    } else if (!on) {
        for (const char* tab : kRunTabs)
            if (adv_boxes_.count(tab)) drop_advanced_tab(tab);
    }
    if (on && open_now)
        for (auto& [tab, g] : adv_boxes_) g->set_open(true);
}

void JobTabs::load_advanced() {
    advanced_loaded_ = 0;
    if (!advanced_on_) {
        int64_t n = 0;
        for (const char* tab : kRunTabs) n += override_count(tab_spec(tab));
        if (!n) return;
        advanced_loaded_ = n;
        set_advanced(true, true);
        if (status_message) status_message("Advanced settings on: the loaded job has " + jobs::advanced_count_text(n));
    } else if (adv_boxes_.empty()) {
        set_advanced(true);             // a window that starts with the switch on (remembered)
    }
    sync_advanced();
}

void JobTabs::read_advanced() {
    for (auto& [tab, rows] : adv_rows_) {
        json::object o;
        for (const auto& [key, row] : rows) {
            json::value v = row->value();
            if (!v.is_null()) o[key] = v;
        }
        tab_spec(tab).advanced = o;
    }
}

void JobTabs::build_advanced_tab(const std::string& tab) {
    auto* g = new Collapsible("Advanced", tab + ".advanced_settings", remember ? settings_ : nullptr,
                              [this, tab] { return advanced_summary(tab); }, true);
    g->form()->addRow(new FormNote(kAdvancedIntro));
    std::vector<std::pair<std::string, AutoRow*>> rows;
    jobs::JobSpec& s = tab_spec(tab);
    for (const std::string& key : s.advanced_keys()) {
        auto* row = new AutoRow(advanced_range(key));
        if (!row->is_number()) row->set_choices(jobs::advanced_choices(s, key));
        const auto [short_tip, more] = advanced_tip(key);
        set_tip(row, short_tip, more);
        row->on_changed.push_back([this] { changed(); });
        g->form()->addRow(qs(jobs::advanced_row(key)), row);
        if (QWidget* label = g->form()->labelForField(row)) set_tip(label, short_tip);
        rows.emplace_back(key, row);
    }
    int wide = 0;
    for (auto& [key, row] : rows) wide = std::max(wide, row->control()->sizeHint().width());
    for (auto& [key, row] : rows) row->control()->setMinimumWidth(wide);    // one column: the grey notes line up
    auto* col = static_cast<QBoxLayout*>(tab_page(tab)->layout());
    const int last = col->count() - 1;
    col->insertWidget(last >= 0 && col->itemAt(last)->spacerItem() ? last : col->count(), g);
    FormNote* runs_on = shared_[tab].runs_on;
    auto* form = static_cast<QFormLayout*>(runs_on->parentWidget()->layout());
    auto* line = new FormNote;
    line->setToolTip("Settings of the Advanced group that differ from Automatic (the group lists them all)");
    int r = -1;
    QFormLayout::ItemRole role;
    form->getWidgetPosition(runs_on, &r, &role);
    form->insertRow(r + 1, "", line);
    form->setRowVisible(line, false);
    fit_forms(g);
    grow_fields(g);
    g->update_summary();
    adv_boxes_[tab] = g;
    adv_rows_[tab] = rows;
    adv_lines_[tab] = line;
    advanced_focus(g);
}

void JobTabs::drop_advanced_tab(const std::string& tab) {
    Collapsible* g = adv_boxes_.at(tab);
    FormNote* line = adv_lines_.at(tab);
    adv_boxes_.erase(tab);
    adv_lines_.erase(tab);
    adv_rows_.erase(tab);
    static_cast<QFormLayout*>(line->parentWidget()->layout())->removeRow(line);   // (deletes the line and its label)
    tab_page(tab)->layout()->removeWidget(g);
    g->setParent(nullptr);
    g->deleteLater();
}

void JobTabs::advanced_focus(QWidget* g) {
    // Tab moves from the tab's last field into the group: built last, its fields would otherwise come after the
    // whole window's
    QWidget* page = g->parentWidget();
    std::vector<QWidget*> before, mine;
    QWidget* top = window();
    QWidget* w = top->nextInFocusChain();
    for (int n = 0; w && w != top && n < 20000; n++, w = w->nextInFocusChain()) {
        if (!(w->focusPolicy() & Qt::TabFocus)) continue;
        if (g->isAncestorOf(w)) mine.push_back(w);
        else if (page->isAncestorOf(w)) before.push_back(w);
    }
    if (before.empty() || mine.empty()) return;
    QWidget* prev = before.back();
    for (QWidget* x : mine) {
        QWidget::setTabOrder(prev, x);
        prev = x;
    }
}

std::string JobTabs::advanced_summary(const std::string& tab) {
    const std::string t = jobs::advanced_text(tab_spec(tab));
    return t.empty() ? "all Automatic" : t;
}

void JobTabs::sync_advanced() {
    for (const char* tab : kRunTabs)
        if (adv_boxes_.count(tab)) sync_advanced_tab(tab);
}

void JobTabs::sync_advanced_tab(const std::string& tab) {
    jobs::JobSpec& s = tab_spec(tab);
    Collapsible* g = adv_boxes_.at(tab);
    FormNote* line = adv_lines_.at(tab);
    const jobs::Advanced adv = jobs::job_advanced(s);
    auto held = [&](const std::string& key) -> const json::value* {
        for (const auto& [k, v] : adv)
            if (k == key) return &v;
        return nullptr;
    };
    const std::vector<std::string> rows_shown = jobs::advanced_rows(s);
    std::vector<std::pair<std::string, std::string>> refused;
    if (!adv.empty()) refused = jobs::advanced_refused(s);
    const bool exact = s.mode().deposit == "exact";
    for (auto& [key, row] : adv_rows_.at(tab)) {
        const json::value* v = held(key);
        const bool shown = v || std::find(rows_shown.begin(), rows_shown.end(), key) != rows_shown.end();
        g->form()->setRowVisible(row, shown);
        if (!shown) {
            // a hidden row holds no value (the job holds none for it), else the next read would put a cleared or
            // replaced job's old setting back into it
            row->set_value(nullptr);
            continue;
        }
        if (!row->is_number()) {
            auto choices = jobs::advanced_choices(s, key);
            if (v) {
                bool offered = false;
                for (const auto& [cv, text] : choices) {
                    const bool ci = cv.is_int64() || cv.is_uint64(), vi = v->is_int64() || v->is_uint64();
                    if (ci || vi ? ci && vi && cv == *v : cv.kind() == v->kind() && cv == *v) offered = true;
                }
                if (!offered) choices.emplace_back(*v, jobs::advanced_value_text(key, *v));   // (not on offer here)
            }
            row->set_choices(choices);
        }
        row->set_value(v ? *v : json::value(nullptr));
        std::string note;
        if (!v) {
            note = jobs::automatic_text(s, key, &mem_results);
        } else {
            for (const auto& [k, why] : refused)
                if (k == key) note = "Not passed: " + why;
        }
        row->set_note(qs(note));
        row->setEnabled(!(key == "nsub" && exact && !v));
    }
    const std::string text = jobs::advanced_text(s);
    line->setText(text.empty() ? QString() : qs("Advanced: " + text));
    static_cast<QFormLayout*>(line->parentWidget()->layout())->setRowVisible(line, !text.empty());
    g->update_summary();
}

// ================================================================ Load settings (app.py _load_run_settings)
void JobTabs::load_run_settings(const runlog::RunRecord& rec) {
    auto say = [this](const std::string& m) {
        if (status_message) status_message(m);
    };
    if (rec.command.empty()) {
        say(rec.prefix + ": its log holds no command, so there are no settings to load");
        return;
    }
    if (rec.older()) {
        say(rec.prefix + ": made by an older version of the programs, whose settings are not read here");
        return;
    }
    // what became of the Advanced settings: switched on for the run's; the tab's replaced by the run's, or back to
    // Automatic (the run had none)
    auto advanced_words = [this](const jobs::Advanced& had, const jobs::Advanced& now) -> std::string {
        if (advanced_loaded_) return " (Advanced settings on: " + jobs::advanced_count_text(advanced_loaded_) + ")";
        if (!had.empty() && !now.empty() && had != now) return "; the Advanced settings are the run's";
        if (!had.empty() && now.empty()) return "; the Advanced settings are back to Automatic";
        return "";
    };
    if (rec.sim.empty()) {
        const auto side = runlog::custom_settings(rec);
        if (!side) {
            say(rec.prefix + ": no settings file beside its log");
            return;
        }
        // the tab's machine use stays (it is about this machine now, not about the run)
        const jobs::Advanced had = jobs::job_advanced(custom);
        json::object d = *side;
        d["run_mode"] = custom.run_mode;
        custom = jobs::CustomSpec::from_dict(d);
        jobs::keep_run_count(custom, rec);      // (the sidecar holds no count; its log's command does)
        load_into_widgets();
        const jobs::Advanced now = jobs::job_advanced(custom);
        set_current_tab(OWN);
        changed();
        say("loaded the settings of the custom run " + rec.prefix + advanced_words(had, now));
        return;
    }
    // a run log names no Advanced settings (its flags are the run's, whoever chose them): the loaded job is the run's
    // on Automatic, not the tab's overrides on top of it, but for a sampled PS-DTFE run's count (keep_run_count)
    json::object d = spec.to_dict();
    for (const auto& kv : rec.settings())      // (its 'quality': the log's cell average)
        if (d.contains(kv.key())) d[kv.key()] = kv.value();
    const jobs::Advanced had = jobs::job_advanced(spec);
    d["advanced"] = json::object();
    d["sim"] = rec.sim;
    d["snapshots"] = rec.snap ? json::array{json::value(*rec.snap)} : json::array{};
    d["output"] = "grids";                     // (a run log is a run of the grid files, never a slice stack)
    spec = jobs::RunSpec::from_dict(d);
    jobs::keep_run_count(spec, rec);
    load_into_widgets();
    const jobs::Advanced now = jobs::job_advanced(spec);
    fill_sim_dependent();
    set_current_tab(GRIDS);
    changed();
    char n3[24] = "";
    if (rec.snap) std::snprintf(n3, sizeof n3, "%03lld", static_cast<long long>(*rec.snap));
    say((rec.snap ? "loaded the settings of " + rec.sim + " " + n3 + " (" + rec.prefix + ")"
                  : "loaded the settings of " + rec.prefix) +
        advanced_words(had, now));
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
    if (status_message) status_message("the Grids tab is set for curved cells on " + snapshot);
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
    if (status_message) status_message("the Grids tab is set for the density around the zoom's cluster");
    return true;
}

}  // namespace lamina::app
