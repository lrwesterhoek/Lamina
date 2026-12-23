// The job tabs (job_tabs.h): the left pane, what is on disk, the reactions to a change and the refresh, as
// tests/reference/gui/app.py and app_tabs.py do them.
#include "job_tabs.h"

#include "../posix_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <set>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QIntValidator>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QScrollArea>
#include <QSettings>
#include <QSpinBox>
#include <QHeaderView>
#include <QStackedWidget>
#include <QStyle>
#include <QTabBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QVBoxLayout>

#include "../analysis/jobqueue.h"
#include "../analysis/jobs_detail.h"
#include "../analysis/launcher_text.h"
#include "../analysis/run_layout.h"
#include "../analysis/util.h"
#include "run_panel.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;
const char* const kTabNames[6] = {"data", "grids", "custom", "pipeline", "plots", "explore"};

namespace {

QColor check_color(const std::string& level) {
    if (level == "error") return QColor("#c62828");
    if (level == "warning") return QColor("#b26a00");
    if (level == "ok") return QColor("#2e7d32");
    return QColor("gray");
}
const QColor kOkColor("#2e7d32"), kMergedColor("#2e7d32"), kChunksColor("#b26a00");

std::string f1(double v) {           // f'{v:.1f}'
    char b[64];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}
std::string f0(double v) {           // f'{v:.0f}'
    char b[64];
    std::snprintf(b, sizeof b, "%.0f", v);
    return b;
}
std::string n3(int64_t n) { return jobs::detail::snap3(n); }
std::string plural(int64_t n) { return n != 1 ? "s" : ""; }
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// ================================================================ the left pane
JobTabs::JobTabs(RunPanel* panel, QSettings* settings, QWidget* parent)
    : QWidget(parent), panel_(panel), settings_(settings) {
    remember = settings != nullptr;
    auto* lv = new QVBoxLayout(this);
    lv->setContentsMargins(0, 0, 0, 0);
    tab_bar_ = new QTabBar;
    tab_bar_->setDrawBase(false);
    const int align = style()->styleHint(QStyle::SH_TabBar_Alignment, nullptr, tab_bar_);
    lv->addWidget(tab_bar_, 0, Qt::Alignment(align) | Qt::AlignTop);
    data_box_ = build_data_panel();
    lv->addWidget(data_box_);             // (its rows' height at this width: the tabs under it take the rest)
    tabs_ = new QTabWidget;
    tabs_->addTab(app::scroll(build_data_tab()), "Data");
    tabs_->addTab(app::scroll(build_grids_tab()), "Grids");
    tabs_->addTab(app::scroll(build_own_tab()), "Custom snapshot");
    tabs_->addTab(app::scroll(build_pipeline_tab()), "Pipeline");
    tabs_->addTab(app::scroll(build_plots_tab()), "Plots");
    auto* explore = new QWidget;           // (the window puts the Explore controls here: set_explore)
    auto* ev = new QVBoxLayout(explore);
    ev->addWidget(note("Explore is not available in this window."));
    ev->addStretch(1);
    tabs_->addTab(app::scroll(explore), "Explore");
    tabs_->setTabToolTip(GRIDS, "Run DTFE / PS-DTFE: on an IllustrisTNG simulation's snapshots, or on a snapshot file of "
                                "your own (the switch at the top)");
    tabs_->setTabToolTip(OWN, tabs_->tabToolTip(GRIDS));
    tabs_->setTabToolTip(EXPLORE, "Look at any run's grids, and click to list the streams at a point");
    tabs_->tabBar()->hide();
    tabs_->setDocumentMode(true);
    for (int i = 0; i < tabs_->count(); i++) {
        if (i == OWN) continue;                 // (the Grids tab's other page)
        tab_bar_->addTab(tabs_->tabText(i));
        tab_bar_->setTabToolTip(tab_bar_->count() - 1, tabs_->tabToolTip(i));
    }
    connect(tab_bar_, &QTabBar::currentChanged, this, [this](int b) { tabs_->setCurrentIndex(page_of_bar(b)); });
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int page) {
        if (page == GRIDS || page == OWN) {
            own_page_ = page == OWN;
            source_->set_value(own_page_ ? "file" : "tng");      // (its on_changed asks for this page: no change)
        }
        const QSignalBlocker block(tab_bar_);
        tab_bar_->setCurrentIndex(bar_of_page(page));
    });
    source_->on_changed.push_back([this] { tabs_->setCurrentIndex(source_->value() == "file" ? OWN : GRIDS); });
    lv->addWidget(tabs_, 1);
    // (the reference app held this column at 690 px for its three columns of field ticks; here the widest page's own
    // minimum keeps them whole, and long rows and ticks wrap (wrap_row.h), so all pages share one narrow column)
}


int JobTabs::current_tab() const { return tabs_->currentIndex(); }
void JobTabs::set_current_tab(int tab) { tabs_->setCurrentIndex(tab); }
int JobTabs::bar_of_page(int page) { return page <= GRIDS ? page : page - 1; }
int JobTabs::page_of_bar(int bar) const {
    if (bar == bar_of_page(GRIDS)) return own_page_ ? OWN : GRIDS;
    return bar < GRIDS ? bar : bar + 1;
}

void JobTabs::set_explore(QWidget* controls) {
    const QString tip = tabs_->tabToolTip(EXPLORE);
    const QSignalBlocker block(tabs_);
    QWidget* old = tabs_->widget(EXPLORE);
    tabs_->removeTab(EXPLORE);
    delete old;
    tabs_->insertTab(EXPLORE, app::scroll(controls), "Explore");
    tabs_->setTabToolTip(EXPLORE, tip);
}

void JobTabs::start() {
    load_into_widgets();
    read_widgets();
    std::string name = "grids";
    if (remember && settings_) name = ss(settings_->value("tab_name", "grids").toString());
    int tab = GRIDS;
    for (int i = 0; i < 6; i++)
        if (name == kTabNames[i]) tab = i;
    tabs_->setCurrentIndex(tab);
    if (tabs_->currentIndex() != EXPLORE) panel_tab_ = tabs_->currentIndex();
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int i) { tab_changed(i); });
    tab_view(tabs_->currentIndex());
    checkable(snap_list_);
    checkable_view(d_table_);
    checkable(p_sims_);
    checkable(fig_list_);
    fit_forms(this);
    grow_fields(this);
    fill_snaps();
    refresh();
}

jobs::JobSpec& JobTabs::tab_spec(const std::string& tab) {
    if (tab == "custom") return custom;
    if (tab == "pipeline") return pipe;
    return spec;
}

RunTabWidgets& JobTabs::shared(const std::string& tab) { return shared_[tab]; }

// ================================================================ discovery
void JobTabs::fill_sims() {
    const bool was = loading_;
    loading_ = true;
    const std::vector<std::string> sims = jobs::simulations(ss(root_edit_->text().trimmed()));
    sim_combo_->clear();
    for (const auto& s : sims) sim_combo_->addItem(qs(s));
    if (std::find(sims.begin(), sims.end(), spec.sim) != sims.end()) sim_combo_->setCurrentText(qs(spec.sim));
    std::set<std::string> wanted(pipe.sims.begin(), pipe.sims.end());
    if (wanted.empty()) wanted.insert(ss(sim_combo_->currentText()));
    p_sims_->clear();
    std::vector<std::string> order, rest;
    for (const auto& s : pipe.sims)
        if (std::find(sims.begin(), sims.end(), s) != sims.end()) order.push_back(s);
    for (const auto& s : sims)
        if (std::find(pipe.sims.begin(), pipe.sims.end(), s) == pipe.sims.end()) rest.push_back(s);
    std::stable_sort(rest.begin(), rest.end(), jobs::sim_less);
    order.insert(order.end(), rest.begin(), rest.end());
    for (const auto& s : order) {
        auto* it = new QListWidgetItem(qs(s));
        it->setData(Qt::UserRole, qs(s));
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(wanted.count(s) ? Qt::Checked : Qt::Unchecked);
        p_sims_->addItem(it);
    }
    fit_rows(p_sims_, 2, 6);
    d_sim_->clear();
    std::set<std::string> all(sims.begin(), sims.end());
    for (const auto& s : jobs::tng_simulations()) all.insert(s);
    for (const auto& s : all) d_sim_->addItem(qs(s));
    d_sim_->setCurrentText(qs(!data.sim.empty() ? data.sim : ss(sim_combo_->currentText())));
    fill_data_table();
    loading_ = was;
    fill_sim_dependent();
}

std::string JobTabs::sim_path() const {
    const std::string sim = ss(sim_combo_->currentText());
    return sim.empty() ? "" : jobs::sim_dir(sim, ss(root_edit_->text().trimmed()));
}

void JobTabs::fill_sim_dependent() {
    const bool was = loading_;
    loading_ = true;
    fill_snaps();
    const std::string path = sim_path();
    const std::string current = spec.slice_plane;
    plane_combo_->clear();
    plane_combo_->addItem("none", QString(""));
    for (const auto& p : path.empty() ? std::vector<std::string>{} : jobs::planes(path))
        plane_combo_->addItem(qs(jobs::detail::name_of(p) + "  (" + f1(double(jobs::plane_points(p)) / 1e6) +
                                 "M points)"),
                              qs(p));
    plane_combo_->setCurrentIndex(std::max(plane_combo_->findData(qs(current)), 0));
    const std::vector<std::string> sidecars = path.empty() ? std::vector<std::string>{} : jobs::plane_sidecars(path);
    for (auto& ow : opt_widgets_) {
        if (ow.opt.kind != "plane") continue;
        const json::value cur = plots.opt(ow.set_key, ow.opt.key);
        auto* w = qobject_cast<QComboBox*>(ow.w);
        w->clear();
        w->addItem(ow.set_key == "pointeval" ? "auto: the first plane that fits" : "choose a plane", QString(""));
        for (const auto& sc : sidecars) {
            const std::string stem = jobs::detail::name_of(sc).substr(0, jobs::detail::name_of(sc).rfind('.'));
            const std::string bin = sc.substr(0, sc.rfind('.')) + ".bin";
            w->addItem(qs(stem + "  (" + f1(double(jobs::plane_points(bin)) / 1e6) + "M px)"), qs(sc));
        }
        const std::string cs = cur.is_string() ? std::string(cur.as_string()) : cur.is_null() ? "None" : json::serialize(cur);
        w->setCurrentIndex(std::max(w->findData(qs(cs)), 0));
    }
    loading_ = was;
}

std::tuple<std::function<bool(const std::string&)>, std::string, std::string> JobTabs::marks() const {
    const int tab = tabs_->currentIndex();
    if (tab == DATA || tab == OWN || tab == EXPLORE) return {[](const std::string&) { return false; }, "", "—"};
    if (tab == PIPELINE) {
        const std::string prefix = pipe.output_prefix.empty() ? "ps_output" : pipe.output_prefix;
        return {[prefix](const std::string& sd) { return jobs::detail::is_file(jobs::detail::join(sd, prefix + ".pts_den")); },
                "sliced", tx::ui("select_sliced")};
    }
    if (tab == PLOTS) {
        const std::string method = plots.method, prefix = plots.prefix;
        return {[method, prefix](const std::string& sd) { return jobs::has_grids(sd, method, prefix); }, "grids",
                tx::ui("select_with_grids")};
    }
    const std::string prefix = spec.output_prefix.empty() ? "ps_output" : spec.output_prefix, est = spec.estimator();
    return {[prefix, est](const std::string& sd) { return jobs::has_outputs(sd, prefix, est); }, "done",
            tx::ui("select_not_run")};
}

void JobTabs::fill_snaps() {
    const bool was = loading_;
    loading_ = true;
    const std::set<int64_t> wanted(spec.snapshots.begin(), spec.snapshots.end());
    auto [done, mark, button] = marks();
    mark_btn_->setText(qs(button));
    snap_list_->clear();
    const std::string path = sim_path();
    for (const auto& s : path.empty() ? std::vector<jobs::SnapInfo>{} : jobs::snapshots(path, done)) {
        char z[32];
        if (s.z) std::snprintf(z, sizeof z, "z = %6.2f", *s.z);
        else std::snprintf(z, sizeof z, "z =    ?  ");
        auto* it = new QListWidgetItem(qs(n3(s.n) + "   " + z + "   " + (s.done ? mark : "")));
        it->setData(Qt::UserRole, qlonglong(s.n));
        it->setData(Qt::UserRole + 1, s.done);
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(wanted.count(s.n) ? Qt::Checked : Qt::Unchecked);
        if (s.done) it->setForeground(tabs_->currentIndex() == GRIDS ? QColor("gray") : kOkColor);
        snap_list_->addItem(it);
    }
    fit_rows(snap_list_, 3, 8);         // (one snapshot no longer leaves an empty box over the settings)
    loading_ = was;
}

void JobTabs::select_snaps(const std::string& mode) {
    const bool want_done = tabs_->currentIndex() != GRIDS;
    loading_ = true;
    for (int i = 0; i < snap_list_->count(); i++) {
        QListWidgetItem* it = snap_list_->item(i);
        const bool on = mode == "all" || (mode == "mark" && it->data(Qt::UserRole + 1).toBool() == want_done);
        it->setCheckState(on ? Qt::Checked : Qt::Unchecked);
    }
    loading_ = false;
    changed();
}

// ================================================================ the Data tab's table
void JobTabs::data_sim_changed() {
    if (loading_) return;
    data.sim = ss(d_sim_->currentText().trimmed());
    data.snapshots.clear();
    fill_data_table();
    changed();
}

void JobTabs::fill_data_table() {
    const bool was = loading_;
    loading_ = true;
    const std::string sim = ss(d_sim_->currentText().trimmed()), root = ss(root_edit_->text().trimmed());
    const std::set<int64_t> wanted(data.snapshots.begin(), data.snapshots.end());
    d_table_->setRowCount(0);
    d_target_->setText("");
    d_whole_->setText("");
    if (!sim.empty() && jobs::root_ok(root)) {
        const std::string sp = jobs::sim_dir(sim, root);
        const auto n_part = jobs::dm_particles(sim);
        std::string size;
        if (n_part && *n_part)
            size = "  ·  " + std::to_string(int64_t(std::llround(std::cbrt(double(*n_part))))) +
                   "³ particles, " + f1(double(*n_part) * jobs::kMergedBytesPerParticle / 1e9) + " GB per snapshot";
        std::string where = sp;
        const std::string r = jobs::detail::expanded(root);
        // Path.relative_to: the path below the root, else the whole path
        if (sp.size() > r.size() && sp.compare(0, r.size(), r) == 0 && (r.back() == '/' || sp[r.size()] == '/'))
            where = sp.substr(r.size() + (r.back() == '/' ? 0 : 1));
        else if (sp == r)
            where = ".";
        d_target_->setText(qs(where + (!jobs::detail::is_dir(sp) ? "  (new folder)" : "") + size));
        d_target_->setToolTip(n_part && *n_part
                                  ? qs(sp + "\n~" + f1(double(*n_part) * jobs::kRawBytesPerParticle / 1e9) +
                                       " GB to download, " + f1(double(*n_part) * jobs::kMergedBytesPerParticle / 1e9) +
                                       " GB merged, per snapshot")
                                  : qs(sp));
        std::set<int64_t> ns(wanted);
        for (int64_t n : jobs::data_snapshots(sp)) ns.insert(n);
        for (int64_t n : ns) {
            const jobs::SnapshotState st = jobs::snapshot_state(sp, n);
            std::optional<double> z;
            for (const auto& [k, v] : jobs::snapshot_ladder())
                if (k == n) z = v;
            if (!z && st.merged)
                z = jobs::hdf5_redshift(jobs::detail::join(jobs::detail::join(sp, "snapdir_" + n3(n)), "combined_" + n3(n) + ".hdf5"));
            const int row = d_table_->rowCount();
            d_table_->insertRow(row);
            auto* first = new QTableWidgetItem(qs(n3(n)));
            first->setData(Qt::UserRole, qlonglong(n));
            first->setData(Qt::UserRole + 1, st.merged);
            first->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable);
            first->setCheckState(wanted.count(n) ? Qt::Checked : Qt::Unchecked);
            char zt[32];
            if (z) std::snprintf(zt, sizeof zt, "%.2f", *z);
            std::vector<QTableWidgetItem*> cells = {first, new QTableWidgetItem(z ? zt : "?"),
                                                    new QTableWidgetItem(qs(state_text(st.chunks, st.merged))),
                                                    new QTableWidgetItem(qs(state_text(st.gc_chunks, st.gc_merged)))};
            const std::pair<int64_t, bool> states[4] = {{0, false}, {0, false}, {st.chunks, st.merged},
                                                         {st.gc_chunks, st.gc_merged}};
            for (int c = 0; c < 4; c++) {
                if (c >= 2)
                    cells[size_t(c)]->setForeground(states[c].second ? kMergedColor
                                                    : states[c].first ? kChunksColor
                                                                      : QColor("gray"));
                if (c) cells[size_t(c)]->setFlags(Qt::ItemIsEnabled);
                d_table_->setItem(row, c, cells[size_t(c)]);
            }
        }
        const jobs::SimState w = jobs::sim_state(sp);
        d_whole_->setText(qs("Merger trees: " + state_text(w.tree_chunks, w.tree_merged) +
                             "   ·   Initial conditions: " +
                             (w.ics_converted ? "converted" : w.ics_raw ? "downloaded, not converted" : "—")));
    }
    // every row at once (at least 4): the page scrolls, not a table inside it
    const int rows = std::max(4, d_table_->rowCount());
    d_table_->setFixedHeight(rows * d_table_->verticalHeader()->defaultSectionSize() +
                             d_table_->horizontalHeader()->sizeHint().height() + 2 * d_table_->frameWidth() + 2);
    loading_ = was;
}

void JobTabs::select_data(const std::string& mode) {
    loading_ = true;
    for (int r = 0; r < d_table_->rowCount(); r++) {
        QTableWidgetItem* it = d_table_->item(r, 0);
        const bool on = mode == "all" || (mode == "missing" && !it->data(Qt::UserRole + 1).toBool());
        it->setCheckState(on ? Qt::Checked : Qt::Unchecked);
    }
    loading_ = false;
    changed();
}

void JobTabs::add_data_snapshots() {
    std::set<int64_t> extra;
    for (const QString& t : d_other_->text().replace(",", " ").split(' ', Qt::SkipEmptyParts)) {
        bool digits = !t.isEmpty();
        for (QChar c : t) digits = digits && c.isDigit();
        if (digits && t.toLongLong() <= 99) extra.insert(t.toLongLong());
    }
    if (extra.empty()) return;
    d_other_->clear();
    read_widgets();
    std::set<int64_t> all(data.snapshots.begin(), data.snapshots.end());
    all.insert(extra.begin(), extra.end());
    data.snapshots.assign(all.begin(), all.end());
    fill_data_table();
    changed();
}

// ================================================================ reactions
void JobTabs::root_changed() {
    spec.data_root = ss(root_edit_->text().trimmed());
    fill_sims();
    if (on_root_changed) on_root_changed();
    changed();
}

void JobTabs::sim_changed() {
    if (loading_) return;
    spec.snapshots.clear();
    fill_sim_dependent();
    changed();
}

void JobTabs::tab_changed(int i) {
    if (i != EXPLORE) panel_tab_ = i;
    fill_snaps();
    tab_view(i);
    refresh();
    if (on_save) on_save();
}

void JobTabs::tab_view(int tab) {
    const bool shared_rows = tab == GRIDS || tab == PLOTS;
    for (QWidget* field : std::vector<QWidget*>{sim_combo_, snap_list_}) data_form_->setRowVisible(field, shared_rows);
    data_form_->setRowVisible(snap_buttons_, shared_rows);
    // the Grids tab's input switch; a file of one's own in place of the data root
    data_form_->setRowVisible(source_, tab == GRIDS || tab == OWN);
    data_form_->setRowVisible(root_row_, tab != OWN);
    data_form_->setRowVisible(file_row_, tab == OWN);
    data_form_->setRowVisible(own_tng_, tab == OWN && own_tng_snap_.has_value());
    if (on_tab_view) on_tab_view(tab);
}

void JobTabs::own_file_changed() {
    const std::string f = ss(o_file_->text().trimmed());
    if (f.empty() || f == own_last_file_) return;
    const std::string before = own_last_file_;
    own_last_file_ = f;
    std::string suffix = ss(QFileInfo(qs(jobs::detail::name_of(f))).suffix().toLower());
    // pathlib's suffix: the part from the last dot of the name ('' for a name with none or a leading dot only)
    const std::string name = jobs::detail::name_of(f);
    const size_t dot = name.rfind('.');
    suffix = dot == std::string::npos || dot == 0 || dot + 1 == name.size() ? "" : name.substr(dot);
    for (char& c : suffix) c = char(std::tolower(static_cast<unsigned char>(c)));
    std::optional<int64_t> guess;
    if (suffix == ".hdf5" || suffix == ".h5" || suffix == ".hdf") guess = 105;
    else if (suffix == ".txt" || suffix == ".dat" || suffix == ".csv") guess = 111;
    if (guess) o_type_->setCurrentIndex(std::max(o_type_->findData(qlonglong(*guess)), 0));
    const auto dim = guess ? jobs::snapshot_dim(jobs::detail::expanded(f), *guess) : std::nullopt;
    if (dim) o_dim_->setCurrentIndex(std::max(o_dim_->findData(*dim), 0));
    // the output folder follows the file while nobody chose one: the snapshot's own run, else the data root's folder for
    // custom snapshots, where Explore looks
    const std::string root = data_root_text();
    const std::string mine = jobs::root_ok(root) ? jobs::detail::join(jobs::detail::expanded(root), "Custom") : jobs::custom_out_default();
    const std::string typed = ss(o_outdir_->text().trimmed()), out = jobs::detail::expanded(typed);
    if (typed.empty() || out == jobs::custom_out_default() || out == mine ||
        (!before.empty() && out == runs::grids_folder_of(jobs::detail::expanded(before)))) {
        const std::string run = runs::grids_folder_of(jobs::detail::expanded(f));
        o_outdir_->setText(qs(run.empty() ? mine : run));
    }
    changed();
}

// A file of one's own inside the data root's layout (<simulation>/snapdir_NNN/...) of a simulation listed there: the
// note says which, and its button runs it as that simulation's snapshot (stacks, planes and the Pipeline then apply).
// Looked at again only when the file or the data root changed.
void JobTabs::detect_tng_file() {
    const std::string f = ss(o_file_->text().trimmed()), root = ss(root_edit_->text().trimmed());
    const std::string key = f + '\x1f' + root;
    if (key == own_tng_key_) return;
    own_tng_key_ = key;
    own_tng_snap_.reset();
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!f.empty() && !root.empty()) {
        const fs::path file = fs::weakly_canonical(fs::path(jobs::detail::expanded(f)), ec);
        const std::string dir = file.parent_path().filename().generic_string();
        int64_t n = -1;
        if (!ec && dir.rfind("snapdir_", 0) == 0 && dir.size() > 8 &&
            std::all_of(dir.begin() + 8, dir.end(), [](char c) { return c >= '0' && c <= '9'; }))
            n = std::stoll(dir.substr(8));
        for (const auto& sim : n < 0 ? std::vector<std::string>{} : jobs::simulations(root)) {
            std::error_code e2;
            if (fs::weakly_canonical(fs::path(jobs::sim_dir(sim, root)), e2) == file.parent_path().parent_path() && !e2) {
                own_tng_snap_ = std::pair{sim, n};
                break;
            }
        }
    }
    if (own_tng_snap_)
        own_tng_note_->setText(qs("This is snapshot " + n3(own_tng_snap_->second) + " of " + own_tng_snap_->first +
                                  " in the data root."));
    data_form_->setRowVisible(own_tng_, tabs_->currentIndex() == OWN && own_tng_snap_.has_value());
}

void JobTabs::run_as_tng() {
    if (!own_tng_snap_) return;
    const auto [sim, n] = *own_tng_snap_;
    sim_combo_->setCurrentText(qs(sim));         // (sim_changed: the other simulation's ticks dropped)
    spec.snapshots = {n};
    set_current_tab(GRIDS);                      // (tab_changed: the list filled with that tick, a refresh)
    changed();
}

void JobTabs::use_simulation(const std::string& sim) {
    fill_sims();
    const auto snaps = jobs::snapshots(jobs::sim_dir(sim, data_root_text()), {}, "", "ps");
    if (snaps.empty()) return;
    sim_combo_->setCurrentText(qs(sim));
    spec.snapshots = {snaps.back().n};           // (after sim_changed, which drops the other simulation's ticks)
    fill_snaps();
    set_current_tab(GRIDS);
    changed();
}

void JobTabs::use_box_set(const std::string& folder) {
    read_widgets();
    plots.sets = {"boxset"};
    if (!plots.options.is_object()) plots.options = json::object();
    json::value& of_set = plots.options.as_object()["boxset"];
    if (!of_set.is_object()) of_set = json::object();
    of_set.as_object()["folder"] = folder;
    load_into_widgets();
    for (int i = 0; i < fig_list_->count(); i++)      // (its row, so that its options, the folder among them, are the ones shown)
        if (fig_list_->item(i)->data(Qt::UserRole).toString() == "boxset") fig_list_->setCurrentRow(i);
    set_current_tab(PLOTS);
    changed();
}

void JobTabs::set_data_root(const std::string& root) {
    root_edit_->setText(qs(root));
    root_changed();
}

std::string JobTabs::data_root_text() const { return ss(root_edit_->text().trimmed()); }

void JobTabs::load_demo(const jobs::CustomSpec& demo) {
    custom = demo;
    load_into_widgets();
    set_current_tab(OWN);
    read_widgets();
    refresh();
}

void JobTabs::after_job(const std::string& job_kind) {
    if (job_kind == "data" || job_kind == "quijote") fill_sims();
    fill_sim_dependent();
}

void JobTabs::banner_action(const std::string& job_kind, const std::string& action) {
    static const std::map<std::string, int> kTabOfKind = {
        {"data", DATA}, {"quijote", DATA}, {"grids", GRIDS}, {"custom", OWN}, {"pipeline", PIPELINE}, {"plots", PLOTS}};
    const auto it = kTabOfKind.find(job_kind);
    const int tab = it == kTabOfKind.end() ? GRIDS : it->second;
    const bool run_tab = tab == GRIDS || tab == PIPELINE || tab == OWN;
    if (action == "check_memory") {
        set_current_tab(run_tab ? tab : GRIDS);
        if (panel_->memory_button()->isEnabled()) check_memory();
    } else if (action == "scratch") {
        const int t = run_tab ? tab : GRIDS;
        set_current_tab(t);
        browse_scratch(shared(t == GRIDS ? "grids" : t == PIPELINE ? "pipeline" : "custom").scratch);
    } else if (action == "choose_root") {
        browse_root();
    } else if (action == "open_data") {
        set_current_tab(DATA);
    } else if (action == "build") {
        if (run_setup_page) run_setup_page(1);
    } else if (action == "start_over") {         // a refused resume: the tab's start-over tick
        const int t = tab == GRIDS || tab == PIPELINE ? tab : GRIDS;
        set_current_tab(t);
        shared(t == GRIDS ? "grids" : "pipeline").start_over->setChecked(true);
    }
}

void JobTabs::browse_root() {
    const QString d = QFileDialog::getExistingDirectory(this, "Data root", root_edit_->text());
    if (!d.isEmpty()) {
        root_edit_->setText(d);
        root_changed();
    }
}

void JobTabs::browse_scratch(QLineEdit* edit) {
    const QString d = QFileDialog::getExistingDirectory(this, "Scratch directory (local, not iCloud)",
                                                        edit->text().isEmpty() ? "/private/tmp" : edit->text());
    if (!d.isEmpty()) {
        edit->setText(d);
        changed();
    }
}

void JobTabs::browse_dir(QLineEdit* edit, const QString& title) {
    const QString d = QFileDialog::getExistingDirectory(this, title, edit->text().isEmpty() ? QDir::homePath() : edit->text());
    if (!d.isEmpty()) {
        edit->setText(d);
        changed();
    }
}

void JobTabs::browse_file(QLineEdit* edit, const QString& title) {
    const QString f = QFileDialog::getOpenFileName(this, title, edit->text().isEmpty() ? QDir::homePath() : edit->text());
    if (!f.isEmpty()) {
        edit->setText(f);
        changed();
    }
}

std::string JobTabs::marks_key() const {
    return spec.estimator() + "\x1f" + spec.output_prefix + "\x1f" + pipe.output_prefix + "\x1f" + plots.method +
           "\x1f" + plots.prefix;
}

void JobTabs::changed() {
    if (loading_) return;
    const std::string key = marks_key();
    read_widgets();
    if (marks_key() != key) fill_snaps();
    refresh();
    if (on_save) on_save();
}

// ================================================================ presets
void JobTabs::fill_presets(const std::string& target) {
    PresetWidgets& p = presets_.at(target);
    const QVariant keep = p.combo->currentData();
    p.combo->blockSignals(true);
    p.combo->clear();
    p.combo->addItem(qs(tx::ui("choose_preset")), QString(""));
    for (const auto& name : tx::preset_names(user_presets)) p.combo->addItem(qs(name), qs(name));
    p.combo->setCurrentIndex(std::max(p.combo->findData(keep), 0));
    p.combo->blockSignals(false);
    const std::string cur = ss(p.combo->currentData().toString());
    p.del->setEnabled(!cur.empty() && !tx::is_builtin(cur));
    p.about->setText("");
    p.about->hide();
}

void JobTabs::apply_preset(const std::string& target) {
    PresetWidgets& p = presets_.at(target);
    const std::string name = ss(p.combo->currentData().toString());
    p.del->setEnabled(!name.empty() && !tx::is_builtin(name));
    const auto found = name.empty() ? std::nullopt : tx::preset(name, user_presets);
    if (!found) {
        p.about->setText("");
        p.about->hide();
        return;
    }
    std::string text = found->about;
    read_widgets();
    const std::string sp = target == "grids" ? sim_path() : "";
    const std::vector<std::string> planes = sp.empty() ? std::vector<std::string>{} : jobs::planes(sp);
    json::object d = target == "grids" ? spec.to_dict() : custom.to_dict();
    const auto changed_keys = tx::apply_preset(d, found->settings, planes);
    if (target == "grids") spec = jobs::RunSpec::from_dict(d);
    else custom = jobs::CustomSpec::from_dict(d);
    const json::value* sl = found->settings.if_contains("slice_plane");
    if (target == "grids" && sl && sl->is_string() && sl->as_string() == "largest" && planes.empty())
        text += "  (no image plane for this simulation yet: make one with the Pipeline tab)";
    p.about->setText(qs(text));
    p.about->show();
    load_into_widgets();
    changed();
    if (status_message)
        status_message("preset '" + name + "': " + std::to_string(changed_keys.size()) + " setting" +
                       plural(int64_t(changed_keys.size())) + " changed");
}

void JobTabs::save_preset(const std::string& target) {
    bool ok = false;
    const std::string name =
        ss(QInputDialog::getText(this, "Save as preset", "Name for the current settings:", QLineEdit::Normal, "", &ok)
               .trimmed());
    if (!ok || name.empty()) return;
    if (tx::is_builtin(name)) {
        QMessageBox::information(this, "Save as preset", qs("'" + name + "' is a built-in preset; choose another name."));
        return;
    }
    read_widgets();
    user_presets[name] = tx::capture(target == "grids" ? spec.to_dict() : custom.to_dict());
    if (on_save) on_save();
    for (const char* t : {"grids", "custom"}) fill_presets(t);
    QComboBox* combo = presets_.at(target).combo;
    combo->setCurrentIndex(combo->findData(qs(name)));
    if (status_message) status_message("saved preset '" + name + "'");
}

void JobTabs::delete_preset(const std::string& target) {
    const std::string name = ss(presets_.at(target).combo->currentData().toString());
    if (!name.empty() && user_presets.contains(name)) {
        user_presets.erase(name);
        if (on_save) on_save();
        for (const char* t : {"grids", "custom"}) fill_presets(t);
    }
}

// ================================================================ the run tabs' grey lines and groups
void JobTabs::sync_quality(const std::string& tab) {
    const jobs::JobSpec& s = tab_spec(tab);
    RunTabWidgets& sh = shared_[tab];
    const std::string est = s.estimator();
    const std::string q = jobs::detail::one_of(jobs::kQualities, s.quality) ? s.quality : jobs::kQualityDefault;
    std::string text = tx::quality_text(est, q);
    if (est == "ps" && q == "fast" && s.mode().nsub != 1) text = tx::kQualityTextPsFastSamples;
    sh.quality_note->setText(qs(text));
    form_of(sh.favor->parentWidget())->setRowVisible(sh.favor, jobs::favor_applies(s));
    bool on_device_row = false;
    for (const auto& [k, v] : jobs::job_advanced(s))
        if (k == "gpu") on_device_row = true;
    for (const auto& [k, why] : jobs::advanced_refused(s))
        if (k == "gpu") on_device_row = false;
    sh.favor->setEnabled(!on_device_row);
    sh.favor->setToolTip(on_device_row ? "The Advanced Device row decides the device" : "");
    sh.runs_on->setText(qs(jobs::runs_on_text(s, &mem_results)));
    sh.runs_on->setToolTip(qs(jobs::runs_on_tip(s, &mem_results)));
}

void JobTabs::sync_output() {
    const bool stack = spec.is_stack();
    RunTabWidgets& sh = shared_["grids"];
    sh.fields.box->setVisible(!stack);
    sh.ps_group->setVisible(spec.estimator() == "ps" && !stack);
    slice_group_->setVisible(!stack);
    stack_box_->setVisible(stack);
    const bool point = spec.stack_method == "point";
    const std::string g = std::to_string(spec.grid);
    std::string text;
    if (stack)
        text = (point ? "PS-DTFE's point values at the pixel centres, " + g + " slices of " + g +
                            "² into pointeval_stack_" + tx::kStackAxis + g + "x" + g +
                            ", from the snapshot's tessellation (built once)"
                      : "PS-DTFE's exact cell averages, " + g + " slices of " + g + "² into exact_stack_" +
                            tx::kStackAxis + g + "x" + g + ", a few at a time") +
               " in each snapshot folder; a stopped stack continues where it was. Explore: Hi-res slice.";
    output_note_->setText(qs(text));
    grids_form_->setRowVisible(output_note_, stack);
    QFormLayout* more = sh.more->form();
    for (const char* label : {"Output prefix", "Scratch directory"})
        for (int r = 0; r < more->rowCount(); r++) {
            QLayoutItem* it = more->itemAt(r, QFormLayout::LabelRole);
            if (it && qobject_cast<QLabel*>(it->widget()) && qobject_cast<QLabel*>(it->widget())->text() == label)
                more->setRowVisible(r, !stack);
        }
    more->setRowVisible(sh.start_over, !stack);
    sh.tess->setPlaceholderText(stack ? "the stack tool's, beside the data (.dtfe-tessellation-cache)"
                                      : "none: triangulate every run");
}

std::string JobTabs::more_summary(const std::string& tab) const {
    const RunTabWidgets& sh = shared_.at(tab);
    auto text = [](QLineEdit* e) { return ss(e->text().trimmed()); };
    if (tab == "grids" && spec.is_stack())
        return !text(sh.tess).empty() ? "own tessellation cache" : "tessellation cache beside the data";
    const jobs::JobSpec& s = tab == "custom" ? static_cast<const jobs::JobSpec&>(custom)
                             : tab == "pipeline" ? static_cast<const jobs::JobSpec&>(pipe)
                                                 : static_cast<const jobs::JobSpec&>(spec);
    const bool ps = s.estimator() == "ps";
    std::vector<std::string> parts;
    if (sh.prefix && !text(sh.prefix).empty() && ps) parts.push_back("prefix " + text(sh.prefix));
    parts.push_back(!text(sh.scratch).empty() ? "grids on scratch disk" : "grids in RAM");
    if (!text(sh.tess).empty()) parts.push_back("tessellation cache");
    if (sh.start_over && sh.start_over->isChecked()) parts.push_back("start over");
    if (tab == "custom" && !text(o_extra_).empty()) parts.push_back("extra options");
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) out += (i ? " · " : "") + parts[i];
    return out;
}

void JobTabs::update_summaries() {
    for (const char* t : {"grids", "custom", "pipeline"}) shared_[t].more->update_summary();
}

// ================================================================ refresh
const std::vector<runlog::RunRecord>& JobTabs::runs() {
    if (now_s() - runs_scanned_ > 30) {
        runs_cache_ = runlog::scan_runs(ss(root_edit_->text().trimmed()),
                                        custom_output_dirs ? custom_output_dirs() : std::vector<std::string>{});
        runs_scanned_ = now_s();
    }
    return runs_cache_;
}

namespace {

std::string key_text(const std::string& sim, int64_t n, std::optional<int64_t> nu) {
    json::array a{json::value(sim), json::value(n)};
    a.push_back(nu ? json::value(*nu) : json::value(nullptr));
    return json::serialize(a);
}

const json::object* report(const json::object& mem, const std::string& key, const std::string& sub) {
    const json::value* r = mem.if_contains(key);
    if (!r || !r->is_object()) return nullptr;
    const json::value* v = r->as_object().if_contains(sub);
    return v && v->is_object() ? &v->as_object() : nullptr;
}

double num_of(const json::object& r, const char* k) {
    const json::value* v = r.if_contains(k);
    return v && v->is_number() ? v->to_number<double>() : 0.0;
}

bool over(const json::object& r) {
    const json::value* v = r.if_contains("over_budget");
    return v && jobs::detail::truthy(*v);
}

}  // namespace

std::vector<std::pair<std::string, std::string>> JobTabs::memory_lines(int tab) const {
    std::vector<std::pair<std::string, std::string>> out;
    if (tab == GRIDS && !spec.sim.empty() && !spec.is_stack()) {
        const std::string mk = spec.memory_key();
        std::vector<const json::object*> fits;
        std::vector<int64_t> unchecked;
        std::vector<int64_t> snaps = spec.snapshots;
        std::sort(snaps.begin(), snaps.end());
        for (int64_t n : snaps) {
            const json::object* r = report(mem_results, mk, key_text(spec.sim, n, std::nullopt));
            if (!r) unchecked.push_back(n);
            else if (over(*r))
                out.emplace_back("warning", "snapshot " + n3(n) + " needs ~" + f0(num_of(*r, "predicted_gb")) +
                                                " GB, over the " + f0(num_of(*r, "budget_gb")) +
                                                " GB budget: it will swap and slow the machine " +
                                                (spec.estimator() == "ps"
                                                     ? "(a smaller slice plane, no velocity gradient at the slice, "
                                                       "fewer fields or a scratch directory lower it)"
                                                     : "(fewer fields or a scratch directory lower it)"));
            else fits.push_back(r);
        }
        if (!fits.empty() && unchecked.empty()) {
            const json::object* big = *std::max_element(fits.begin(), fits.end(), [](auto a, auto b) {
                return num_of(*a, "predicted_gb") < num_of(*b, "predicted_gb");
            });
            out.emplace_back("ok", "memory: all " + std::to_string(fits.size()) + " snapshot" +
                                       plural(int64_t(fits.size())) + " fit (the largest needs ~" +
                                       f0(num_of(*big, "predicted_gb")) + " of its " + f0(num_of(*big, "budget_gb")) +
                                       " GB budget)");
        } else if (!unchecked.empty() && (!spec.slice_plane.empty() || spec.grid >= 512)) {
            std::string list;
            for (int64_t n : unchecked) list += " " + n3(n);
            out.emplace_back("info", "memory not checked for" + list + " yet ('Check memory')");
        }
    } else if (tab == OWN && !custom.input_file.empty()) {
        const json::object* r =
            report(mem_results, custom.memory_key(), key_text(jobs::detail::name_of(custom.input_file), 0, std::nullopt));
        if (!r) {
            if (custom.grid >= 512) out.emplace_back("info", "memory not checked yet ('Check memory')");
        } else if (!r->contains("predicted_gb")) {
            out.emplace_back("info", "the memory check gave no prediction for this run");
        } else if (over(*r)) {
            out.emplace_back("warning", "this run needs ~" + f0(num_of(*r, "predicted_gb")) + " GB, over the " +
                                            f0(num_of(*r, "budget_gb")) +
                                            " GB budget: it will swap and slow the machine (a smaller grid, fewer "
                                            "fields or a scratch directory lower it)");
        } else {
            out.emplace_back("ok", "memory: fits (~" + f0(num_of(*r, "predicted_gb")) + " of the " +
                                       f0(num_of(*r, "budget_gb")) + " GB budget; the auto-tuner plans " +
                                       jobs::report_split_text(*r, custom.estimator(), custom.dim()) + ")");
        }
    } else if (tab == PIPELINE) {
        const std::string mk = pipe.memory_key();
        const bool planned = pipe.adaptive && pipe.plan_key == mk;
        std::vector<const json::object*> fits;
        std::vector<std::string> unchecked;
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            for (int64_t n : pipe.stale(sim, pipe.nu).first) {
                int64_t nu = pipe.nu;
                if (planned) {
                    const auto pn = pipe.planned_nu(sim, n);
                    if (pn && *pn) nu = *pn;
                }
                const json::object* r = report(mem_results, mk, key_text(sim, n, nu));
                if (!r) {
                    unchecked.push_back(n3(n));
                    continue;
                }
                if (!over(*r)) {
                    fits.push_back(r);
                    continue;
                }
                // the smaller sizes checked for this snapshot that fit
                std::vector<std::pair<int64_t, const json::object*>> smaller;
                if (const json::value* all = mem_results.if_contains(mk); all && all->is_object())
                    for (const auto& kv : all->as_object()) {
                        json::value k;
                        try {
                            k = lamina::parse_json(std::string(kv.key()));
                        } catch (...) {
                            continue;
                        }
                        if (!k.is_array() || k.as_array().size() != 3 || !kv.value().is_object()) continue;
                        const auto& ka = k.as_array();
                        if (!ka[0].is_string() || ka[0].as_string() != sim || !ka[1].is_number() ||
                            ka[1].to_number<int64_t>() != n || !ka[2].is_number())
                            continue;
                        const int64_t knu = ka[2].to_number<int64_t>();
                        if (knu && knu < nu && !over(kv.value().as_object()))
                            smaller.emplace_back(knu, &kv.value().as_object());
                    }
                std::sort(smaller.begin(), smaller.end(), [](auto& a, auto& b) { return a.first < b.first; });
                const std::string hint =
                    !smaller.empty() ? std::to_string(smaller.back().first) + "² fits (~" +
                                           f0(num_of(*smaller.back().second, "predicted_gb")) + " GB)"
                    : nu <= jobs::kAdaptiveMinNu ? "not even 1024² fits"
                                                 : "check smaller sizes";
                out.emplace_back("warning", sim + " " + n3(n) + " at " + std::to_string(nu) + "² needs ~" +
                                                f0(num_of(*r, "predicted_gb")) + " GB, over the " +
                                                f0(num_of(*r, "budget_gb")) + " GB budget, so it will swap; " + hint +
                                                (pipe.adaptive ? "" : " (or tick 'Adaptive')"));
            }
        }
        if (!fits.empty() && unchecked.empty()) {
            const json::object* big = *std::max_element(fits.begin(), fits.end(), [](auto a, auto b) {
                return num_of(*a, "predicted_gb") < num_of(*b, "predicted_gb");
            });
            out.emplace_back("ok", "memory: every snapshot to compute fits (the largest needs ~" +
                                       f0(num_of(*big, "predicted_gb")) + " of its " + f0(num_of(*big, "budget_gb")) +
                                       " GB budget)");
        } else if (!unchecked.empty() && !pipe.plan_only) {
            std::string list;
            for (size_t i = 0; i < std::min<size_t>(12, unchecked.size()); i++) list += (i ? " " : "") + unchecked[i];
            out.emplace_back("info", "memory not checked yet for " + list + (unchecked.size() > 12 ? " …" : "") +
                                         " ('Check memory')");
        }
    }
    return out;
}

void JobTabs::refresh() {
    const int tab = tabs_->currentIndex();
    update_summaries();
    detect_tng_file();
    // ---- Grids tab
    const bool ps = spec.estimator() == "ps";
    RunTabWidgets& g = shared_["grids"];
    g.ps_group->setVisible(ps);
    g.prefix->setEnabled(ps);
    for (auto& [name, cb] : g.fields.checks)
        cb->setEnabled(ps || jobs::detail::contains(jobs::kDtfeAllowedFields, name));
    fields_note_->setText(ps ? "" : "Standard DTFE: the velocity dispersion is a phase-space field.");
    fields_note_->setVisible(!ps);
    g.cusps->setEnabled(spec.caustics);
    vg_check_->setEnabled(!spec.slice_plane.empty());
    sync_output();
    // ---- the Grids tab on a file of one's own (page OWN)
    const bool cps = custom.estimator() == "ps";
    const bool flat = custom.dim() == 2;
    RunTabWidgets& o = shared_["custom"];
    o.ps_group->setVisible(cps);
    o_snap_form_->setRowVisible(o_lag_box_, cps);
    o_window_->setEnabled(cps);
    for (QCheckBox* w : {o_pstream_, o_pids_}) w->setEnabled(cps && !custom.sample_points.empty());
    o.cusps->setEnabled(custom.caustics);
    o_subdiv_->setEnabled(custom.lattice());      // (the lattice's own rows while lattice cells are chosen)
    o_sites_->setEnabled(custom.lattice());
    o_cstreams_cap_->setEnabled(custom.cell_streams > 0);
    o_pvg_->setEnabled(!custom.sample_points.empty());
    for (auto& [name, cb] : o.fields.checks)
        cb->setEnabled(cps || jobs::detail::contains(jobs::kDtfeAllowedFields, name));
    o.grid_cells->setText(QString::fromUtf8(flat ? "² cells" : "³ cells"));
    if (auto* v = qobject_cast<const QIntValidator*>(o.grid->validator()))
        const_cast<QIntValidator*>(v)->setTop(flat || (cps && !custom.window.empty()) ? 65536 : 4096);
    o_box_->setToolTip(qs(std::string("Optional: xlo xhi ylo yhi") + (flat ? "" : " zlo zhi") +
                          " in the file's units (all >= 0)"));
    o_lag_path_->setEnabled(cps && custom.lagrangian == "separate");
    o_scalar_->setEnabled(custom.input_type == 105);
    o_snap_form_->setRowVisible(o_alpha_, cps && !custom.periodic);
    o_snap_form_->setRowVisible(o_init_pos_, cps);
    const bool dbl = jobs::binary_built("ps", "double", custom.dim()) && jobs::binary_built("dtfe", "double", custom.dim());
    o_snap_form_->setRowVisible(o_prec_, dbl || custom.precision == "double");
    o_prec_->setItemText(o_prec_->findData(QString("double")),
                         qs(tx::precision_text("double") + (dbl ? "" : " (not built: Setup builds the pair)")));
    // ---- Pipeline tab
    p_render_->setEnabled(!pipe.plan_only);
    p_render_box_->setEnabled(pipe.render && !pipe.plan_only);
    p_rproject_->setEnabled(pipe.planes > 1);
    p_thick_->setEnabled(pipe.planes > 1);
    p_super_note_->setText(qs("= " + std::to_string(pipe.supersample * pipe.supersample) + " sample point" +
                              plural(pipe.supersample > 1 ? 2 : 1) + " per pixel"));
    shared_["pipeline"].cusps->setEnabled(pipe.caustics);
    for (const char* t : {"grids", "custom", "pipeline"}) sync_quality(t);
    sync_advanced();                    // (the Advanced groups, while the switch is on)
    // ---- shared data panel
    for (QWidget* w : std::vector<QWidget*>{snap_list_, all_btn_, none_btn_, mark_btn_})
        w->setEnabled(tab != PIPELINE && tab != DATA && tab != OWN && tab != EXPLORE);
    if (!panel_) return;
    if (tab == EXPLORE) {
        panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running());
        return;
    }
    std::vector<jobs::Step> steps;
    jobs::Problems problems;
    bool root_ok = false;
    switch (tab) {
        case DATA:
            root_ok = jobs::root_ok(data.data_root);
            if (!data.sim.empty() && root_ok) steps = data.steps();
            problems = data.problems();
            break;
        case GRIDS:
            if (!spec.sim.empty() && jobs::root_ok(spec.data_root)) steps = spec.steps();
            problems = spec.problems();
            break;
        case OWN:
            if (!custom.input_file.empty()) steps = custom.steps();
            problems = custom.problems();
            break;
        case PIPELINE:
            if (jobs::root_ok(pipe.data_root)) steps = pipe.steps();
            problems = pipe.problems();
            break;
        case PLOTS:
            if (!plots.sim.empty() && jobs::root_ok(plots.data_root)) steps = plots.steps();
            problems = plots.problems();
            break;
    }
    const size_t n = steps.size();
    panel_->command_title()->setText(n <= 1 ? QString("Command") : QString("Commands (%1, run in order)").arg(n));
    panel_->command_view()->setPlainText(!steps.empty() ? qs(jobs::script_text(steps))
                                         : tab == OWN   ? QString("(choose your snapshot file)")
                                                        : QString("(choose a simulation)"));
    panel_->export_button()->setEnabled(!steps.empty());
    panel_->checks()->clear();
    if (steps.empty() && std::none_of(problems.begin(), problems.end(), [](auto& p) { return p.first == "error"; }))
        problems.emplace_back("error", "nothing to run");
    const bool blocked = std::any_of(problems.begin(), problems.end(), [](auto& p) { return p.first == "error"; });
    std::vector<std::pair<std::string, std::string>> lines;
    for (const auto& [level, msg] : problems) {
        std::string lv;
        std::string m = tx::hint(level, msg, &lv);
        lines.emplace_back(lv, m);
    }
    for (const auto& l : memory_lines(tab)) lines.push_back(l);
    for (const auto& [level, msg] : lines) {
        auto* it = new QListWidgetItem(qs(jobqueue::check_icon(level) + msg));
        it->setForeground(check_color(level));
        panel_->checks()->addItem(it);
    }
    if (std::none_of(lines.begin(), lines.end(), [](auto& l) {
            return l.first == "error" || l.first == "warning" || l.first == "hint";
        })) {
        auto* it = new QListWidgetItem(QString::fromUtf8("✔  ready to run"));
        it->setForeground(kOkColor);
        panel_->checks()->addItem(it);
    }
    panel_->estimate()->setText(qs(estimate(tab, steps)));
    panel_->run_button()->setEnabled(!panel_->running() && !blocked && !checking());
    panel_->queue_button()->setEnabled(!blocked);
    bool checkable_now = false;
    if (tab == GRIDS) checkable_now = !spec.snapshots.empty() && !spec.sim.empty() && jobs::root_ok(spec.data_root);
    else if (tab == PIPELINE) checkable_now = !pipe.sims.empty() && jobs::root_ok(pipe.data_root);
    else if (tab == OWN) checkable_now = custom_checkable();
    const bool mem_ok = checking() || (checkable_now && !panel_->running());
    panel_->memory_button()->setVisible((tab == GRIDS || tab == PIPELINE || tab == OWN) &&
                                        !(tab == GRIDS && spec.is_stack()));
    panel_->memory_button()->setText(checking() ? "Cancel check" : "Check memory");
    panel_->memory_button()->setEnabled(mem_ok);
    panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running());
    if (on_refreshed) on_refreshed();
}

std::optional<std::pair<double, int>> JobTabs::cpu_time_estimate() {
    if (tabs_->currentIndex() != GRIDS) return std::nullopt;
    const jobs::QualityMode m = spec.mode();
    runlog::EstimateQuery q;
    q.sim = spec.sim;
    q.grid = spec.grid;
    q.estimator = spec.estimator();
    q.gpu = false;
    q.sliced = !spec.slice_plane.empty();
    q.precision = jobs::job_precision(spec);
    q.exact = m.deposit == "exact";
    if (spec.estimator() == "ps" && m.deposit == "sampled") q.nsub = m.nsub;
    return runlog::time_estimate(runs(), q);
}

std::string JobTabs::estimate(int tab, const std::vector<jobs::Step>& steps) {
    if (tab == DATA) {
        if (data.sim.empty() || !jobs::root_ok(data.data_root) || steps.empty()) return "";
        const auto [raw, merged] = data.download_bytes();
        std::string free;
        struct statvfs st {};
        if (::statvfs(data.data_root.c_str(), &st) == 0)
            free = "   ·   " + f0(double(st.f_bavail) * double(st.f_frsize) / 1e9) + " GB free";
        const auto np = jobs::dm_particles(data.sim);
        const std::string size = np && *np && (raw || merged) ? "   ·   ≈ " + f1(double(raw) / 1e9) +
                                                                    " GB to download, " + f1(double(merged) / 1e9) +
                                                                    " GB merged"
                                                              : "";
        return std::to_string(steps.size()) + " step" + plural(int64_t(steps.size())) + size + free;
    }
    if (tab == GRIDS && spec.is_stack()) return spec.stack_estimate();
    if (tab == GRIDS) {
        const int64_t n = int64_t(spec.snapshots.size());
        std::string est = "full-resolution grids ≈ " + f1(spec.grid_gb()) + " GB" +
                          (jobs::job_precision(spec) == "double" ? "  (float64)" : "");
        if (spec.estimator() == "ps" && !spec.slice_plane.empty())
            est += "   ·   slice " + f1(double(jobs::plane_points(spec.slice_plane)) / 1e6) + "M points";
        const jobs::QualityMode m = spec.mode();
        runlog::EstimateQuery q;
        q.sim = spec.sim;
        q.grid = spec.grid;
        q.estimator = spec.estimator();
        q.gpu = m.gpu;
        q.sliced = !spec.slice_plane.empty();
        q.precision = jobs::job_precision(spec);
        q.run_mode = spec.run_mode;
        q.exact = m.deposit == "exact";
        if (spec.estimator() == "ps" && m.deposit == "sampled") q.nsub = m.nsub;
        const auto t = runlog::time_estimate(runs(), q);
        if (t && n)
            est += "   ·   ≈ " + runlog::format_duration(t->first) + " per snapshot (median of " +
                   std::to_string(t->second) + " earlier run" + plural(t->second) + "), ≈ " +
                   runlog::format_duration(t->first * double(n)) + " in all";
        return est + "   ·   " + std::to_string(n) + " snapshot" + plural(n) +
               (!spec.scratch_dir.empty() ? "   ·   grids on scratch disk" : "");
    }
    if (tab == OWN) {
        const double gb = jobs::grids_gb(custom.grid,
                                         custom.estimator() == "ps" ? custom.fields : jobs::dtfe_fields(custom.fields),
                                         custom.precision, 3, jobs::face_route_on(custom)) * jobs::window_share(custom);
        return "grids ≈ " + f1(gb) + " GB" + (custom.precision == "double" ? "  (float64)" : "") +
               "   ·   outputs: " + custom.output_root() + ".*";
    }
    if (tab == PIPELINE) {
        std::vector<std::string> parts;
        for (const auto& sim : pipe.sims)
            if (jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) {
                const auto [todo, total] = pipe.stale(sim);
                parts.push_back(sim + ": " + std::to_string(todo.size()) + " of " + std::to_string(total) +
                                " snapshots to compute");
            }
        if (pipe.adaptive && pipe.plan_key == pipe.memory_key()) {
            for (const auto& sim : pipe.sims) {
                const auto groups = pipe.adaptive_groups(sim);
                if (groups.empty()) continue;
                std::string s = "adaptive: ";
                for (size_t i = 0; i < groups.size(); i++) {
                    std::string ns;
                    for (size_t k = 0; k < groups[i].second.size(); k++) ns += (k ? " " : "") + n3(groups[i].second[k]);
                    s += (i ? ", " : "") + ns + " at " + std::to_string(groups[i].first) + "²";
                }
                parts.push_back(s);
            }
        } else {
            std::string shape = "plane " + std::to_string(pipe.nu) + "²" +
                                (pipe.planes > 1 ? " × " + std::to_string(pipe.planes) + " planes" : "") +
                                (pipe.supersample > 1 ? " × " + std::to_string(pipe.supersample) + "×" +
                                                            std::to_string(pipe.supersample) + " sub-samples"
                                                      : "") +
                                (!QString::fromStdString(pipe.window_).trimmed().isEmpty() ? " in a window" : "");
            parts.push_back(shape + " = " + f1(double(pipe.plane_points()) / 1e6) + "M points");
        }
        std::string out;
        for (size_t i = 0; i < parts.size(); i++) out += (i ? "   ·   " : "") + parts[i];
        return out;
    }
    return !steps.empty() ? std::to_string(steps.size()) + " script call" + plural(int64_t(steps.size())) : "";
}

}  // namespace lamina::app
