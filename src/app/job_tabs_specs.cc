// The job tabs' jobs <-> widgets (job_tabs.h)
#include <cmath>
#include <cstdlib>
#include <set>

#include <QRegularExpression>

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QListWidget>
#include <QRadioButton>
#include <QSpinBox>
#include <QTableWidget>

#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/jobs/launcher_text.h"
#include "../analysis/grids/tng_columns.h"
#include "../analysis/base/util.h"
#include "folders.h"
#include "job_tabs.h"
#include "new_methods_ui.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;
using jobs::detail::one_of;

namespace {
using Ticks = std::vector<std::pair<std::string, QCheckBox*>>;
// a list of ticks as the driver's words (MEAN_FIELD_EXTRA, TNG_FIELDS, PS_STREAM_TWINS, PS_DENSITY_WEIGHTED; empty: none), and back
std::string words_of(const Ticks& ticks) {
    std::string out;
    for (const auto& [opt, cb] : ticks)
        if (cb->isChecked()) out += (out.empty() ? "" : " ") + opt;
    return out;
}
void set_words(const Ticks& ticks, const std::string& words) {
    std::string padded = " " + words + " ";
    for (char& c : padded)
        if (c == ',') c = ' ';
    for (const auto& [opt, cb] : ticks)
        cb->setChecked(padded.find(" " + opt + " ") != std::string::npos || padded.find(" all ") != std::string::npos);
}
}  // namespace


namespace {

std::string known_quality(const std::string& q) { return one_of(jobs::kQualities, q) ? q : jobs::kQualityDefault; }
std::string known_mode(const std::string& m) { return one_of(jobs::kRunModes, m) ? m : "balanced"; }

std::vector<std::string> checked_names(const std::map<std::string, QCheckBox*>& checks) {
    std::vector<std::string> out;
    for (const auto& [name, label] : tx::ps_fields())
        if (auto it = checks.find(name); it != checks.end() && it->second->isChecked()) out.push_back(name);
    return out;
}

void set_checks(const std::map<std::string, QCheckBox*>& checks, const std::vector<std::string>& on) {
    for (const auto& [name, cb] : checks) cb->setChecked(jobs::detail::contains(on, name));
}

std::vector<json::value> checked_data(QListWidget* lst) {
    std::vector<json::value> out;
    for (int i = 0; i < lst->count(); i++)
        if (lst->item(i)->checkState() == Qt::Checked) {
            const QVariant d = lst->item(i)->data(Qt::UserRole);
            if (d.typeId() == QMetaType::QString) out.emplace_back(ss(d.toString()));
            else out.emplace_back(int64_t(d.toLongLong()));
        }
    return out;
}

std::string text_of(QLineEdit* e) { return ss(e->text().trimmed()); }

// [float(t) for t in text.replace(',', ' ').split()], [nan] when one is not a number
std::vector<double> floats(const QString& text) {
    std::vector<double> out;
    for (const QString& t : QString(text).replace(",", " ").split(QRegularExpression("\\s+"), Qt::SkipEmptyParts)) {
        const std::string s = ss(t);
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0' || s.find_first_of("xX") != std::string::npos)
            return {std::nan("")};
        out.push_back(v);
    }
    return out;
}

std::string g_join(const std::vector<double>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); i++) out += (i ? " " : "") + jobs::g_text(v[i]);
    return out;
}

}  // namespace

// More's number rows of a job's page: those that its runs read
bool machine_row(const jobs::JobSpec& s, const std::string& key) {
    const auto* c = dynamic_cast<const jobs::CustomSpec*>(&s);
    const bool stack = s.output() == "stack";
    if (key == "nsub") return s.estimator() == "ps" && s.quality == "fast" && !stack;
    if (key == "smooth_sites") return s.smooth();
    if (s.smooth() && (key == "partition" || key == "max_concurrent")) return false;
    if (key == "partition") return !stack && !(c && c->lattice());
    if (key == "max_concurrent") return !(stack && static_cast<const jobs::RunSpec&>(s).stack_method != "exact") && !(c && c->lattice());
    return true;
}

// as chosen, whether its programs are built or not
std::string precision_of(const jobs::JobSpec& s) {
    if (const auto own = s.own_precision()) return *own;
    const json::object* set = s.advanced.if_object();
    return set && set->contains("precision") ? "double" : "single";
}

// ---- the rows that the Grids page and the own-file page share
void JobTabs::load_shared(const std::string& tab) {
    const jobs::JobSpec& s = tab_spec(tab);
    RunTabWidgets& w = shared_[tab];
    // (a slice stack's own is no choice of this row: that of the grid files stays)
    w.quality->set_value(known_quality(s.output() == "stack" && !grids_quality.empty() ? grids_quality : s.quality));
    set_checks(w.fields.checks, s.fields);
    w.caustics->set_value(!s.caustics ? "none" : s.caustic_cusps ? "cusps" : "folds");
    w.run_mode->setCurrentIndex(w.run_mode->findData(qs(known_mode(s.run_mode))));
    w.start_over->setChecked(s.start_over);
    w.keep_tess->setChecked(s.keep_tess);
    w.brick_grids->setChecked(s.brick_grids);
    set_words(w.mf_extra, s.mean_field_extra);
    set_words(w.tng, s.tng_fields);
    set_words(w.tables, s.tables);
    set_words(w.twins, s.stream_twins);
    set_words(w.rho, s.density_weighted);
    w.precision->setCurrentIndex(std::max(w.precision->findData(qs(precision_of(s))), 0));
    const json::object* set = s.advanced.if_object();
    for (auto& [key, row] : w.machine) {
        const json::value* v = set ? set->if_contains(key) : nullptr;
        if (key == "smooth_sites") row->set_choices(jobs::advanced_choices(s, key));
        row->set_value(v ? *v : json::value(nullptr));
    }
}

void JobTabs::read_shared(const std::string& tab) {
    jobs::JobSpec& s = tab_spec(tab);
    RunTabWidgets& w = shared_[tab];
    w.quality->offer("smooth", s.estimator() == "ps" && s.dim() == 3);
    if (tab == "grids") grids_quality = w.quality->value();
    s.quality = s.output() == "stack" ? "exact" : w.quality->value();      // (a stack: its two methods are that choice)
    s.fields = checked_names(w.fields.checks);
    const bool smooth = s.smooth();                                         // (the rows that Smooth hides count as off)
    w.caustics->offer("cusps", !smooth, "folds");
    s.caustics = w.caustics->value() != "none";
    s.caustic_cusps = w.caustics->value() == "cusps";
    s.run_mode = w.run_mode->currentData().toString().isEmpty() ? "balanced" : ss(w.run_mode->currentData().toString());
    s.start_over = w.start_over->isChecked();
    s.keep_tess = w.keep_tess->isChecked();
    s.brick_grids = w.brick_grids->isChecked();
    s.mean_field_grids = true;
    s.mean_field_extra = words_of(w.mf_extra);
    s.tng_fields = words_of(w.tng);
    s.tables = words_of(w.tables);
    s.stream_twins = smooth ? "" : words_of(w.twins);
    s.density_weighted = smooth ? "" : words_of(w.rho);
    json::object o;
    if (!s.own_precision() && s.output() != "stack" && w.precision->currentData().toString() == "double") o["precision"] = "double";
    for (const auto& [key, row] : w.machine)
        if (const json::value v = row->value(); !v.is_null() && machine_row(s, key)) o[key] = v;
    s.advanced = jobs::advanced_object(jobs::clean_advanced(o, s.advanced_keys()));
}

// (that version's: the rows of its slice, nothing switched on)
bool JobTabs::load_pipeline(const json::object& d) {
    pipe = jobs::PipelineSpec::from_dict(d);
    const bool older = !d.contains("maps") && !d.contains("slice");
    if (older) pipe.slice = false, pipe.sims.clear();
    return older;
}

void JobTabs::load_into_widgets() {
    loading_ = true;
    jobs::RunSpec& s = spec;
    jobs::PipelineSpec& p = pipe;
    root_ = s.data_root;
    jobs::DataSpec& d = data;
    if (sim.empty()) sim = !s.sim.empty() ? s.sim : !d.sim.empty() ? d.sim : plots.sim;
    d_snap_->setChecked(d.download_snapshots || d.merge_snapshots);
    d_fields_->setChecked(d.tng_fields);
    d_gc_->setChecked(d.download_groupcats || d.merge_groupcats);
    d_tree_->setChecked(d.download_trees || d.merge_trees);
    d_ics_->setChecked(d.download_ics || d.convert_ics);
    d_delete_->setChecked(d.delete_chunks);
    fill_sims();
    show_root_row();
    // Grids
    RunTabWidgets& g = shared_["grids"];
    (s.estimator() == "ps" ? ps_radio_ : dtfe_radio_)->setChecked(true);
    load_shared("grids");
    g.grid->setText(QString::number(s.grid));
    vg_check_->setChecked(s.slice_vel_grad);
    g.prefix->setText(qs(s.output_prefix));
    output_pair_->set_value(s.output());
    for (auto& [name, cb] : stack_checks_) cb->setChecked(jobs::detail::contains(s.stack_fields, name));
    stack_cols_->setChecked(s.stack_columns);
    stack_method_->set_value(s.stack_method);
    // ... its new hi-res slice
    p_nu_->setCurrentText(QString::number(p.nu));
    p_adaptive_->setChecked(p.adaptive);
    if (const int i = p_axis_->findData(qs(p.axis)); i >= 0) p_axis_->setCurrentIndex(i);
    p_center_->setText(qs(p.center));
    p_planes_->setValue(int(p.planes));
    p_thick_->setValue(p.thickness);
    p_super_->setValue(int(p.supersample));
    p_window_->setText(qs(p.window_));
    p_render_->setChecked(p.render);
    p_run_->set_value(p.own_snapshots ? "own" : "ticked");
    // Custom snapshot
    jobs::CustomSpec& c = custom;
    RunTabWidgets& ow = shared_["custom"];
    load_shared("custom");
    o_file_->setText(qs(c.input_file));
    o_type_->setCurrentIndex(std::max(o_type_->findData(qlonglong(c.input_type)), 0));
    o_dim_->setCurrentIndex(std::max(o_dim_->findData(int(c.dim_)), 0));
    o_unit_->setValue(c.mpc_unit);
    o_periodic_->setChecked(c.periodic);
    o_alpha_->setValue(c.alpha_shape);
    o_box_->setText(qs(g_join(c.box)));
    o_init_pos_->set_value(c.vertex_mass ? "perturbed" : "lattice");
    (c.estimator() == "ps" ? o_ps_ : o_dtfe_)->setChecked(true);
    (c.lagrangian == "separate" ? o_lag_sep_ : o_lag_file_)->setChecked(true);
    o_lag_path_->setText(qs(c.lagrangian_file));
    o_scalar_->setText(qs(c.scalar_dataset));
    ow.grid->setText(QString::number(c.grid));
    o_points_->setText(qs(c.sample_points));
    o_pvg_->setChecked(c.pts_vel_grad);
    QStringList window;                          // (to a small part of a cell of a fine grid)
    for (const double v : c.window) window << QString::number(v, 'g', 10);
    o_window_->setText(window.join(' '));
    o_pstream_->setChecked(c.per_stream);
    o_pids_->setChecked(c.per_stream_ids);
    o_halo_->setValue(c.halo_release());
    if (c.elements == newmethods::kStraightCells.data && o_cells_->findData(qs(c.elements)) < 0)
        o_cells_->addItem(newmethods::kStraightCells.text, newmethods::kStraightCells.data);
    o_cells_->setCurrentIndex(std::max(o_cells_->findData(qs(c.elements)), 0));
    o_subdiv_->setValue(int(std::clamp<int64_t>(c.subdivide, 1, 16)));
    o_sites_->setCurrentIndex(std::max(o_sites_->findData(qs(c.lattice_sites)), 0));
    o_cstreams_->setChecked(c.cell_streams > 0);
    o_cstreams_cap_->setValue(int(c.cell_streams > 0 ? std::clamp<int64_t>(c.cell_streams, 2, 1000) : jobs::kCellStreamsDefault));
    o_flat_->setChecked(c.flat_tets);
    o_extra_->setText(qs(c.extra_args));
    o_outdir_->setText(qs(c.output_dir));
    ow.prefix->setText(qs(c.output_name));
    if (const std::string f = text_of(o_file_); f != own_asked_ || !looks_.asked("own file")) {      // (else its rows are still to come)
        looks_.drop("own file");
        own_last_file_ = f;
    }
    load_plots();
    loading_ = false;
}

void JobTabs::read_widgets() {
    spec.data_root = plots.data_root = pipe.data_root = data.data_root = root_;
    share_sim();
    // (not there now, as on a disk that is unplugged, or not listed since it came back: the ticks and the hi-res slice stay)
    if (listed_) {
        std::vector<int64_t>& ticks = snaps_page_ == PLOTS ? plots.snapshots : spec.snapshots;
        ticks.clear();
        for (const auto& v : checked_data(snap_list_)) ticks.push_back(v.to_number<int64_t>());
    }
    // the folders of Settings (a grid run neither reads nor writes the tessellations kept for Explore)
    spec.scratch_dir = pipe.scratch_dir = custom.scratch_dir = folders().scratch;
    spec.tess_cache = pipe.tess_cache = custom.tess_cache = "";
    spec.tess_folder = pipe.tess_folder = custom.tess_folder = kept_tessellations();
    pipe.figures_root_ = plots.figures_root_ = figures_folder();
    // Data
    if (d_table_->rowCount()) data.snapshots.clear();     // (no rows: no data folder now)
    for (int r = 0; r < d_table_->rowCount(); r++)
        if (d_table_->item(r, 0)->checkState() == Qt::Checked)
            data.snapshots.push_back(d_table_->item(r, 0)->data(Qt::UserRole).toLongLong());
    data.download_snapshots = data.merge_snapshots = d_snap_->isChecked();
    data.tng_fields = d_fields_->isChecked();
    data.download_groupcats = data.merge_groupcats = d_gc_->isChecked();
    data.download_trees = data.merge_trees = d_tree_->isChecked();
    data.download_ics = data.convert_ics = d_ics_->isChecked();
    data.delete_chunks = d_delete_->isChecked();
    // Grids
    jobs::RunSpec& s = spec;
    RunTabWidgets& g = shared_["grids"];
    s.estimator_ = ps_radio_->isChecked() ? "ps" : "dtfe";
    s.output_ = s.estimator_ == "ps" ? output_pair_->value() : "grids";      // (a slice stack is PS-DTFE's)
    s.stack_fields.clear();
    for (const auto& sf : jobs::kStackFields)
        if (stack_checks_[sf.name]->isChecked()) s.stack_fields.push_back(sf.name);
    s.stack_columns = stack_cols_->isChecked();
    s.stack_method = stack_method_->value();
    read_shared("grids");
    s.grid = to_int(g.grid->text());
    s.output_prefix = text_of(g.prefix);
    jobs::prefix_of_quality(s.output_prefix, s);
    if (ss(g.prefix->text()) != s.output_prefix) g.prefix->setText(qs(s.output_prefix));
    s.plan_only = dry_run_;
    const QString plane = plane_combo_->currentData().toString();
    if (s.smooth()) s.slice_plane.clear();
    else if (listed_ || plane == kNewSlice) s.slice_plane = plane == kNewSlice ? "" : ss(plane);
    s.slice_vel_grad = vg_check_->isChecked();
    // ... as a Pipeline job
    jobs::PipelineSpec& p = pipe;
    static_cast<jobs::JobSpec&>(p) = s;
    if (no_sims_ || !sims_) std::erase(p.sims, sim);      // (none is there now, or they are not known yet: the others stay ticked)
    else {
        p.sims.clear();
        for (const auto& v : checked_data(p_sims_)) p.sims.emplace_back(v.as_string());
    }
    if (!sim.empty()) p.sims.insert(p.sims.begin(), sim);
    p.own_snapshots = p_run_->value() == "own" && p.sims.size() > 1;
    p.snapshots = p.own_snapshots ? std::vector<int64_t>{} : s.snapshots;
    if (p.own_snapshots) p.start_over = false;            // (what is missing, not what is there)
    p.grid = s.grid;
    p.output_prefix = s.output_prefix;
    p.vel_grad = s.slice_vel_grad;
    p.plan_only = s.plan_only;
    p.force = false;
    if (plane_combo_->findData(kNewSlice) >= 0) p.slice = plane == kNewSlice && !s.smooth();      // (not on offer: as it was)
    p.nu = to_int(p_nu_->currentText());
    p.adaptive = p_adaptive_->isChecked();
    p.axis = ss(p_axis_->currentData().toString());
    p.center = text_of(p_center_);
    p.planes = p_planes_->value();
    p.thickness = p_thick_->value();
    p.supersample = p_super_->value();
    p.window_ = text_of(p_window_);
    p.render = p_render_->isChecked();
    // (of TNG's own fields those that the simulations chosen have)
    Ticks tng;
    const auto [any, gas] = tng_has("grids");
    const Ticks& all = shared_["grids"].tng;
    for (size_t i = 0; i < all.size(); i++)
        if (any && (gas || tng_fields()[i].type != 0)) tng.push_back(all[i]);
    s.tng_fields = p.tng_fields = words_of(tng);
    // Custom snapshot
    jobs::CustomSpec& c = custom;
    RunTabWidgets& ow = shared_["custom"];
    c.estimator_ = o_ps_->isChecked() ? "ps" : "dtfe";
    c.elements = o_cells_->currentData().toString().isEmpty() ? "delaunay" : ss(o_cells_->currentData().toString());
    c.dim_ = o_dim_->currentData().toInt() ? o_dim_->currentData().toInt() : 3;
    read_shared("custom");
    c.input_file = text_of(o_file_);
    c.input_type = o_type_->currentData().toLongLong() ? o_type_->currentData().toLongLong() : 105;
    c.precision = ss(ow.precision->currentData().toString());
    c.mpc_unit = o_unit_->value();
    c.periodic = o_periodic_->isChecked();
    c.alpha_shape = o_alpha_->value();
    c.box = floats(o_box_->text());
    c.lagrangian = o_lag_sep_->isChecked() ? "separate" : "file";
    c.lagrangian_file = text_of(o_lag_path_);
    c.scalar_dataset = text_of(o_scalar_);
    c.grid = to_int(ow.grid->text());
    c.vertex_mass = o_init_pos_->value() == "perturbed";
    c.sample_points = text_of(o_points_);
    c.pts_vel_grad = o_pvg_->isChecked();
    c.per_stream = o_pstream_->isChecked();
    c.per_stream_ids = o_pids_->isChecked();
    c.halo_release_ = o_halo_->value();
    c.subdivide = o_subdiv_->value();
    c.lattice_sites = o_sites_->currentData().toString().isEmpty() ? "positions" : ss(o_sites_->currentData().toString());
    c.cell_streams = o_cstreams_->isChecked() ? o_cstreams_cap_->value() : 0;
    c.flat_tets = o_flat_->isChecked();
    c.window = floats(o_window_->text());
    c.extra_args = text_of(o_extra_);
    c.output_dir = text_of(o_outdir_);
    c.output_name = text_of(ow.prefix);
    jobs::prefix_of_quality(c.output_name, c);
    if (ss(ow.prefix->text()) != c.output_name) ow.prefix->setText(qs(c.output_name));
    if (c.smooth()) c.scalar_dataset.clear(), c.sample_points.clear(), c.halo_release_ = 0, c.flat_tets = false;      // (their rows are hidden)
    read_plots();
    pipe.maps = plots.options.as_object()[kSliceMaps];
}

}  // namespace lamina::app
