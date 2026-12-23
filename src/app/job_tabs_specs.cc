// The job tabs' jobs <-> widgets (job_tabs.h): tests/reference/gui/app_specs.py's SpecsMixin.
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

#include "../analysis/jobs_detail.h"
#include "../analysis/launcher_text.h"
#include "../analysis/util.h"
#include "job_tabs.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;
using jobs::detail::one_of;

namespace {
// the ticked optional mean-field fields as MEAN_FIELD_EXTRA's words, and back
std::string mf_extra_of(const RunTabWidgets& w) {
    std::string out;
    for (const auto& [opt, cb] : w.mf_extra)
        if (cb->isChecked()) out += (out.empty() ? "" : " ") + opt;
    return out;
}
void set_mf_extra(const RunTabWidgets& w, const std::string& words) {
    std::string padded = " " + words + " ";
    for (char& c : padded)
        if (c == ',') c = ' ';
    for (const auto& [opt, cb] : w.mf_extra)
        cb->setChecked(padded.find(" " + opt + " ") != std::string::npos || padded.find(" all ") != std::string::npos);
}
// the ticked stream-average twins as PS_STREAM_TWINS's words (empty: none), and back
std::string twins_of(const RunTabWidgets& w) {
    std::string out;
    for (const auto& [opt, cb] : w.twins)
        if (cb->isChecked()) out += (out.empty() ? "" : " ") + opt;
    return out;
}
void set_twins(const RunTabWidgets& w, const std::string& words) {
    std::string padded = " " + words + " ";
    for (char& c : padded)
        if (c == ',') c = ' ';
    for (const auto& [opt, cb] : w.twins)
        cb->setChecked(padded.find(" " + opt + " ") != std::string::npos || padded.find(" all ") != std::string::npos);
}
// the ticked density-weighted fields as PS_DENSITY_WEIGHTED's words (empty: none), and back
std::string rho_of(const RunTabWidgets& w) {
    std::string out;
    for (const auto& [opt, cb] : w.rho)
        if (cb->isChecked()) out += (out.empty() ? "" : " ") + opt;
    return out;
}
void set_rho(const RunTabWidgets& w, const std::string& words) {
    std::string padded = " " + words + " ";
    for (char& c : padded)
        if (c == ',') c = ' ';
    for (const auto& [opt, cb] : w.rho)
        cb->setChecked(padded.find(" " + opt + " ") != std::string::npos || padded.find(" all ") != std::string::npos);
}
}  // namespace


namespace {

std::string known_quality(const std::string& q) { return one_of(jobs::kQualities, q) ? q : jobs::kQualityDefault; }
std::string known_mode(const std::string& m) { return one_of(jobs::kRunModes, m) ? m : "balanced"; }

std::string py_str(const json::value& v) {     // str(value)
    if (v.is_string()) return std::string(v.as_string());
    if (v.is_bool()) return v.as_bool() ? "True" : "False";
    if (v.is_int64()) return std::to_string(v.as_int64());
    if (v.is_uint64()) return std::to_string(v.as_uint64());
    if (v.is_double()) return py_float_repr(v.as_double());
    if (v.is_null()) return "None";
    return json::serialize(v);
}

double py_float(const json::value& v) {         // float(value)
    if (v.is_number()) return v.to_number<double>();
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    if (v.is_string()) return std::strtod(std::string(v.as_string()).c_str(), nullptr);
    return 0.0;
}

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

void JobTabs::set_opt(const jobs::FigureOpt& o, QWidget* w, const json::value& v) {
    if (o.kind == "bool") qobject_cast<QCheckBox*>(w)->setChecked(jobs::detail::truthy(v));
    else if (o.kind == "int") qobject_cast<QSpinBox*>(w)->setValue(int(std::trunc(py_float(v))));
    else if (o.kind == "float") qobject_cast<QDoubleSpinBox*>(w)->setValue(py_float(v));
    else if (o.kind == "choice") qobject_cast<QComboBox*>(w)->setCurrentText(qs(py_str(v)));
    else if (o.kind == "plane") {
        auto* c = qobject_cast<QComboBox*>(w);
        c->setCurrentIndex(std::max(c->findData(qs(py_str(v))), 0));
    } else if (o.kind == "multi") {
        auto* lw = qobject_cast<QListWidget*>(w);
        std::set<QString> want;
        for (const QString& p : qs(py_str(v)).split(','))
            if (!p.trimmed().isEmpty()) want.insert(p.trimmed());
        for (int i = 0; i < lw->count(); i++)
            lw->item(i)->setCheckState(want.count(lw->item(i)->text()) ? Qt::Checked : Qt::Unchecked);
    } else {
        qobject_cast<QLineEdit*>(w)->setText(qs(py_str(v)));
    }
}

json::value JobTabs::get_opt(const jobs::FigureOpt& o, QWidget* w) const {
    if (o.kind == "bool") return qobject_cast<QCheckBox*>(w)->isChecked();
    if (o.kind == "int") return int64_t(qobject_cast<QSpinBox*>(w)->value());
    if (o.kind == "float") return qobject_cast<QDoubleSpinBox*>(w)->value();
    if (o.kind == "choice") return json::value(ss(qobject_cast<QComboBox*>(w)->currentText()));
    if (o.kind == "plane") return json::value(ss(qobject_cast<QComboBox*>(w)->currentData().toString()));
    if (o.kind == "multi") {
        auto* lw = qobject_cast<QListWidget*>(w);
        std::string out;
        for (int i = 0; i < lw->count(); i++)
            if (lw->item(i)->checkState() == Qt::Checked) out += (out.empty() ? "" : ",") + ss(lw->item(i)->text());
        return json::value(out);
    }
    return json::value(text_of(qobject_cast<QLineEdit*>(w)));
}

void JobTabs::load_into_widgets() {
    loading_ = true;
    jobs::RunSpec& s = spec;
    jobs::PipelineSpec& p = pipe;
    jobs::PlotSpec& pl = plots;
    root_edit_->setText(qs(s.data_root));
    jobs::DataSpec& d = data;
    if (d.sim.empty()) d.sim = s.sim;
    d_dl_snap_->setChecked(d.download_snapshots);
    d_dl_gc_->setChecked(d.download_groupcats);
    d_dl_tree_->setChecked(d.download_trees);
    d_dl_ics_->setChecked(d.download_ics);
    d_mg_snap_->setChecked(d.merge_snapshots);
    d_mg_gc_->setChecked(d.merge_groupcats);
    d_mg_tree_->setChecked(d.merge_trees);
    d_mg_ics_->setChecked(d.convert_ics);
    d_delete_->setChecked(d.delete_chunks);
    fill_sims();
    // Grids
    RunTabWidgets& g = shared_["grids"];
    (s.estimator() == "ps" ? ps_radio_ : dtfe_radio_)->setChecked(true);
    g.quality->set_value(known_quality(s.quality));
    g.favor->set_value(jobs::job_favor(s));
    g.grid->setCurrentText(QString::number(s.grid));
    set_checks(g.fields.checks, s.fields);
    g.caustics->setChecked(s.caustics);
    g.cusps->setChecked(s.caustic_cusps);
    vg_check_->setChecked(s.slice_vel_grad);
    g.scratch->setText(qs(s.scratch_dir));
    g.tess->setText(qs(s.tess_cache));
    if (g.keep_tess) g.keep_tess->setChecked(s.keep_tess);
    if (g.brick_grids) g.brick_grids->setChecked(s.brick_grids);
    if (g.mean_field_grids) g.mean_field_grids->setChecked(s.mean_field_grids);
    set_mf_extra(g, s.mean_field_extra);
    set_twins(g, s.stream_twins);
    set_rho(g, s.density_weighted);
    g.prefix->setText(qs(s.output_prefix));
    g.start_over->setChecked(s.start_over);
    g.run_mode->setCurrentIndex(g.run_mode->findData(qs(known_mode(s.run_mode))));
    output_pair_->set_value(s.output());
    for (auto& [name, cb] : stack_checks_) cb->setChecked(jobs::detail::contains(s.stack_fields, name));
    stack_cols_->setChecked(s.stack_columns);
    stack_method_->set_value(s.stack_method);
    // Pipeline
    RunTabWidgets& pw = shared_["pipeline"];
    p_nu_->setCurrentText(QString::number(p.nu));
    p_adaptive_->setChecked(p.adaptive);
    p_axis_->setCurrentText(qs(p.axis));
    p_center_->setText(qs(p.center));
    p_vg_->setChecked(p.vel_grad);
    p_planes_->setValue(int(p.planes));
    p_thick_->setValue(p.thickness);
    p_super_->setValue(int(p.supersample));
    p_window_->setText(qs(p.window_));
    pw.grid->setCurrentText(QString::number(p.grid));
    set_checks(pw.fields.checks, p.fields);
    pw.quality->set_value(known_quality(p.quality));
    pw.favor->set_value(jobs::job_favor(p));
    pw.caustics->setChecked(p.caustics);
    pw.cusps->setChecked(p.caustic_cusps);
    pw.start_over->setChecked(p.start_over);
    pw.scratch->setText(qs(p.scratch_dir));
    pw.tess->setText(qs(p.tess_cache));
    if (pw.keep_tess) pw.keep_tess->setChecked(p.keep_tess);
    if (pw.brick_grids) pw.brick_grids->setChecked(p.brick_grids);
    if (pw.mean_field_grids) pw.mean_field_grids->setChecked(p.mean_field_grids);
    set_mf_extra(pw, p.mean_field_extra);
    set_twins(pw, p.stream_twins);
    set_rho(pw, p.density_weighted);
    pw.prefix->setText(qs(p.output_prefix));
    pw.run_mode->setCurrentIndex(pw.run_mode->findData(qs(known_mode(p.run_mode))));
    p_force_->setChecked(p.force);
    p_plan_->setChecked(p.plan_only);
    p_render_->setChecked(p.render);
    p_rfields_->setText(qs(p.render_fields));
    p_froot_->setText(py_path(p.figures_root_) == py_path(jobs::figures_root()) ? QString() : qs(p.figures_root_));
    p_rproject_->setCurrentIndex(std::max(p_rproject_->findData(qs(p.render_project)), 0));
    p_rsmooth_->setValue(p.render_smooth);
    p_rsmoothd_->setValue(p.render_smooth_derivatives);
    p_rfixed_->setChecked(p.render_fixed_range);
    p_rforce_->setChecked(p.render_force);
    // Custom snapshot
    jobs::CustomSpec& c = custom;
    RunTabWidgets& ow = shared_["custom"];
    o_file_->setText(qs(c.input_file));
    o_type_->setCurrentIndex(std::max(o_type_->findData(qlonglong(c.input_type)), 0));
    o_dim_->setCurrentIndex(std::max(o_dim_->findData(int(c.dim_)), 0));
    o_prec_->setCurrentIndex(std::max(o_prec_->findData(qs(c.precision)), 0));
    o_unit_->setValue(c.mpc_unit);
    o_periodic_->setChecked(c.periodic);
    o_alpha_->setValue(c.alpha_shape);
    o_box_->setText(qs(g_join(c.box)));
    o_init_pos_->set_value(c.vertex_mass ? "perturbed" : "lattice");
    (c.estimator() == "ps" ? o_ps_ : o_dtfe_)->setChecked(true);
    (c.lagrangian == "separate" ? o_lag_sep_ : o_lag_file_)->setChecked(true);
    o_lag_path_->setText(qs(c.lagrangian_file));
    o_scalar_->setText(qs(c.scalar_dataset));
    ow.grid->setCurrentText(QString::number(c.grid));
    ow.quality->set_value(known_quality(c.quality));
    ow.favor->set_value(jobs::job_favor(c));
    ow.caustics->setChecked(c.caustics);
    ow.cusps->setChecked(c.caustic_cusps);
    o_points_->setText(qs(c.sample_points));
    o_pvg_->setChecked(c.pts_vel_grad);
    QStringList window;                          // (to a small part of a cell of a fine grid)
    for (const double v : c.window) window << QString::number(v, 'g', 10);
    o_window_->setText(window.join(' '));
    o_pstream_->setChecked(c.per_stream);
    o_pids_->setChecked(c.per_stream_ids);
    o_halo_->setValue(c.halo_release());
    o_cells_->setCurrentIndex(std::max(o_cells_->findData(qs(c.elements)), 0));
    o_subdiv_->setValue(int(std::clamp<int64_t>(c.subdivide, 1, 16)));
    o_sites_->setCurrentIndex(std::max(o_sites_->findData(qs(c.lattice_sites)), 0));
    o_cstreams_->setChecked(c.cell_streams > 0);
    o_cstreams_cap_->setValue(int(c.cell_streams > 0 ? std::clamp<int64_t>(c.cell_streams, 2, 1000) : jobs::kCellStreamsDefault));
    o_flat_->setChecked(c.flat_tets);
    set_checks(ow.fields.checks, c.fields);
    o_extra_->setText(qs(c.extra_args));
    o_outdir_->setText(qs(c.output_dir));
    o_name_->setText(qs(c.output_name));
    ow.scratch->setText(qs(c.scratch_dir));
    ow.tess->setText(qs(c.tess_cache));
    ow.run_mode->setCurrentIndex(ow.run_mode->findData(qs(known_mode(c.run_mode))));
    own_last_file_ = c.input_file;
    // Plots
    for (int i = 0; i < fig_list_->count(); i++) {
        QListWidgetItem* it = fig_list_->item(i);
        it->setCheckState(jobs::detail::contains(pl.sets, ss(it->data(Qt::UserRole).toString())) ? Qt::Checked
                                                                                                 : Qt::Unchecked);
    }
    fig_list_->setCurrentRow(0);
    pl_method_->setCurrentIndex(std::max(pl_method_->findData(qs(pl.method)), 0));
    pl_prefix_->setText(qs(pl.prefix));
    pl_smooth_->setValue(pl.smooth);
    pl_froot_->setText(py_path(pl.figures_root_) == py_path(jobs::figures_root()) ? QString() : qs(pl.figures_root_));
    for (auto& ow2 : opt_widgets_) set_opt(ow2.opt, ow2.w, pl.opt(ow2.set_key, ow2.opt.key));
    // the run tabs' Advanced overrides (job_tabs_advanced.cc): a job loaded with some turns the switch on
    load_advanced();
    loading_ = false;
}

void JobTabs::read_widgets() {
    const std::string root = text_of(root_edit_), sim = ss(sim_combo_->currentText());
    std::vector<int64_t> snaps;
    for (const auto& v : checked_data(snap_list_)) snaps.push_back(v.to_number<int64_t>());
    spec.data_root = root, spec.sim = sim, spec.snapshots = snaps;
    plots.data_root = root, plots.sim = sim, plots.snapshots = snaps;
    pipe.data_root = root;
    // Data
    data.data_root = root;
    data.sim = ss(d_sim_->currentText().trimmed());
    data.snapshots.clear();
    for (int r = 0; r < d_table_->rowCount(); r++)
        if (d_table_->item(r, 0)->checkState() == Qt::Checked)
            data.snapshots.push_back(d_table_->item(r, 0)->data(Qt::UserRole).toLongLong());
    data.download_snapshots = d_dl_snap_->isChecked();
    data.download_groupcats = d_dl_gc_->isChecked();
    data.download_trees = d_dl_tree_->isChecked();
    data.download_ics = d_dl_ics_->isChecked();
    data.merge_snapshots = d_mg_snap_->isChecked();
    data.merge_groupcats = d_mg_gc_->isChecked();
    data.merge_trees = d_mg_tree_->isChecked();
    data.convert_ics = d_mg_ics_->isChecked();
    data.delete_chunks = d_delete_->isChecked();
    // Grids
    jobs::RunSpec& s = spec;
    RunTabWidgets& g = shared_["grids"];
    s.estimator_ = ps_radio_->isChecked() ? "ps" : "dtfe";
    s.quality = g.quality->value();
    s.favor = g.favor->value();
    s.grid = to_int(g.grid->currentText());
    s.fields = checked_names(g.fields.checks);
    s.caustics = g.caustics->isChecked();
    s.caustic_cusps = g.cusps->isChecked() && g.caustics->isChecked();
    s.slice_plane = ss(plane_combo_->currentData().toString());
    s.slice_vel_grad = vg_check_->isChecked();
    s.scratch_dir = text_of(g.scratch);
    s.tess_cache = text_of(g.tess);
    s.keep_tess = !g.keep_tess || g.keep_tess->isChecked();
    s.brick_grids = !g.brick_grids || g.brick_grids->isChecked();
    s.mean_field_grids = !g.mean_field_grids || g.mean_field_grids->isChecked();
    s.mean_field_extra = mf_extra_of(g);
    s.stream_twins = twins_of(g);
    s.density_weighted = rho_of(g);
    s.output_prefix = text_of(g.prefix);
    s.start_over = g.start_over->isChecked();
    s.run_mode = g.run_mode->currentData().toString().isEmpty() ? "balanced" : ss(g.run_mode->currentData().toString());
    s.output_ = output_pair_->value();
    s.stack_fields.clear();
    for (const auto& sf : jobs::kStackFields)
        if (stack_checks_[sf.name]->isChecked()) s.stack_fields.push_back(sf.name);
    s.stack_columns = stack_cols_->isChecked();
    s.stack_method = stack_method_->value();
    // Pipeline
    jobs::PipelineSpec& p = pipe;
    RunTabWidgets& pw = shared_["pipeline"];
    p.sims.clear();
    for (const auto& v : checked_data(p_sims_)) p.sims.emplace_back(v.as_string());
    p.nu = to_int(p_nu_->currentText());
    p.adaptive = p_adaptive_->isChecked();
    p.axis = ss(p_axis_->currentText());
    p.center = text_of(p_center_);
    p.vel_grad = p_vg_->isChecked();
    p.planes = p_planes_->value();
    p.thickness = p_thick_->value();
    p.supersample = p_super_->value();
    p.window_ = text_of(p_window_);
    p.grid = to_int(pw.grid->currentText());
    p.fields = checked_names(pw.fields.checks);
    p.quality = pw.quality->value();
    p.favor = pw.favor->value();
    p.caustics = pw.caustics->isChecked();
    p.caustic_cusps = pw.cusps->isChecked() && pw.caustics->isChecked();
    p.start_over = pw.start_over->isChecked();
    p.scratch_dir = text_of(pw.scratch);
    p.tess_cache = text_of(pw.tess);
    p.keep_tess = !pw.keep_tess || pw.keep_tess->isChecked();
    p.brick_grids = !pw.brick_grids || pw.brick_grids->isChecked();
    p.mean_field_grids = !pw.mean_field_grids || pw.mean_field_grids->isChecked();
    p.mean_field_extra = mf_extra_of(pw);
    p.stream_twins = twins_of(pw);
    p.density_weighted = rho_of(pw);
    p.output_prefix = text_of(pw.prefix);
    p.run_mode = pw.run_mode->currentData().toString().isEmpty() ? "balanced" : ss(pw.run_mode->currentData().toString());
    p.force = p_force_->isChecked();
    p.plan_only = p_plan_->isChecked();
    p.render = p_render_->isChecked();
    p.render_fields = text_of(p_rfields_);
    p.figures_root_ = text_of(p_froot_).empty() ? jobs::figures_root() : text_of(p_froot_);
    p.render_project = p_rproject_->currentData().toString().isEmpty() ? "plane" : ss(p_rproject_->currentData().toString());
    p.render_smooth = p_rsmooth_->value();
    p.render_smooth_derivatives = p_rsmoothd_->value();
    p.render_fixed_range = p_rfixed_->isChecked();
    p.render_force = p_rforce_->isChecked();
    // Custom snapshot
    jobs::CustomSpec& c = custom;
    RunTabWidgets& ow = shared_["custom"];
    c.input_file = text_of(o_file_);
    c.input_type = o_type_->currentData().toLongLong() ? o_type_->currentData().toLongLong() : 105;
    c.dim_ = o_dim_->currentData().toInt() ? o_dim_->currentData().toInt() : 3;
    c.precision = o_prec_->currentData().toString().isEmpty() ? "single" : ss(o_prec_->currentData().toString());
    c.mpc_unit = o_unit_->value();
    c.periodic = o_periodic_->isChecked();
    c.alpha_shape = o_alpha_->value();
    c.box = floats(o_box_->text());
    c.estimator_ = o_ps_->isChecked() ? "ps" : "dtfe";
    c.lagrangian = o_lag_sep_->isChecked() ? "separate" : "file";
    c.lagrangian_file = text_of(o_lag_path_);
    c.scalar_dataset = text_of(o_scalar_);
    c.grid = to_int(ow.grid->currentText());
    c.quality = ow.quality->value();
    c.favor = ow.favor->value();
    c.vertex_mass = o_init_pos_->value() == "perturbed";
    c.caustics = ow.caustics->isChecked();
    c.caustic_cusps = ow.cusps->isChecked() && ow.caustics->isChecked();
    c.sample_points = text_of(o_points_);
    c.pts_vel_grad = o_pvg_->isChecked();
    c.per_stream = o_pstream_->isChecked();
    c.per_stream_ids = o_pids_->isChecked();
    c.halo_release_ = o_halo_->value();
    c.elements = o_cells_->currentData().toString().isEmpty() ? "delaunay" : ss(o_cells_->currentData().toString());
    c.subdivide = o_subdiv_->value();
    c.lattice_sites = o_sites_->currentData().toString().isEmpty() ? "positions" : ss(o_sites_->currentData().toString());
    c.cell_streams = o_cstreams_->isChecked() ? o_cstreams_cap_->value() : 0;
    c.flat_tets = o_flat_->isChecked();
    c.window = floats(o_window_->text());
    c.fields = checked_names(ow.fields.checks);
    c.extra_args = text_of(o_extra_);
    c.output_dir = text_of(o_outdir_);
    c.output_name = text_of(o_name_);
    c.scratch_dir = text_of(ow.scratch);
    c.tess_cache = text_of(ow.tess);
    c.run_mode = ow.run_mode->currentData().toString().isEmpty() ? "balanced" : ss(ow.run_mode->currentData().toString());
    // Plots
    plots.sets.clear();
    for (const auto& v : checked_data(fig_list_)) plots.sets.emplace_back(v.as_string());
    plots.method = pl_method_->currentData().toString().isEmpty() ? "auto" : ss(pl_method_->currentData().toString());
    plots.prefix = text_of(pl_prefix_);
    plots.smooth = pl_smooth_->value();
    plots.figures_root_ = text_of(pl_froot_).empty() ? jobs::figures_root() : text_of(pl_froot_);
    json::object opts;
    for (const auto& ow2 : opt_widgets_) {
        json::value& grp = opts[ow2.set_key];
        if (!grp.is_object()) grp = json::object();
        grp.as_object()[ow2.opt.key] = get_opt(ow2.opt, ow2.w);
    }
    plots.options = opts;
    read_advanced();                    // the run tabs' Advanced rows, while the switch is on
}

}  // namespace lamina::app
