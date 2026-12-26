// The job tabs (job_tabs.h): the left pane, what is on disk, the reactions to a change and the refresh, as
// tests/reference/gui/app.py and app_tabs.py do them.
#include "job_tabs.h"

#include "../posix_compat.h"

#include <algorithm>
#include <chrono>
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
#include <QPointer>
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
#include <QTimer>
#include <QVBoxLayout>

#include "../analysis/ascii.h"
#include "../analysis/jobqueue.h"
#include "../analysis/jobs_detail.h"
#include "../analysis/launcher_text.h"
#include "../analysis/run_layout.h"
#include "../analysis/tng_columns.h"
#include "../analysis/util.h"
#include "folders.h"
#include "run_panel.h"
#include "setup_dialog.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;
const char* const kTabNames[5] = {"data", "grids", "custom", "plots", "explore"};

namespace {

QColor check_color(const std::string& level) {
    if (level == "error" || level == "later") return QColor("#c62828");
    if (level == "warning") return QColor("#b26a00");
    if (level == "ok") return QColor("#2e7d32");
    return QColor("gray");
}
const QColor kOkColor("#2e7d32"), kMergedColor("#2e7d32"), kChunksColor("#b26a00");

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
    ask = [this](const QString& title, const QString& text, const QString& yes) {
        QMessageBox box(QMessageBox::Question, title, text, QMessageBox::Cancel, this);
        const auto* go = box.addButton(yes, QMessageBox::AcceptRole);
        box.setDefaultButton(QMessageBox::Cancel);
        box.exec();
        return box.clickedButton() == go;
    };
    if (settings) no_ics_ = settings->value("no_initial_conditions").toStringList();
    pipe.slice = false;                                      // (the Grids page's start: no hi-res slice)
    jobs::count_in_background([self = QPointer<JobTabs>(this)] {
        QMetaObject::invokeMethod(qApp, [self] { if (self) self->counted(); }, Qt::QueuedConnection);
    });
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
    tabs_->addTab(app::scroll(build_own_tab()), "Own file");
    tabs_->addTab(app::scroll(build_plots_tab()), "Plots");
    auto* explore = new QWidget;           // (the window puts the Explore controls here: set_explore)
    auto* ev = new QVBoxLayout(explore);
    ev->addWidget(note("Explore is not available in this window"));
    ev->addStretch(1);
    tabs_->addTab(app::scroll(explore), "Explore");
    tabs_->tabBar()->hide();
    tabs_->setDocumentMode(true);
    for (int i = 0; i < tabs_->count(); i++) {
        if (i == OWN) continue;                 // (the Grids tab's other page)
        tab_bar_->addTab(tabs_->tabText(i));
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
    // (all pages share one narrow column: long rows and ticks wrap, wrap_row.h)
}


void JobTabs::counted() {
    if (tabs_->currentIndex() == GRIDS) refresh();
    if (panel_) panel_->counted();
}

int JobTabs::current_tab() const { return tabs_->currentIndex(); }
int JobTabs::shown_job() const { return tabs_->currentIndex() == GRIDS && pipelined() ? PIPELINE : tabs_->currentIndex(); }

bool JobTabs::pipelined() const {
    return spec.estimator() == "ps" && !spec.is_stack() && (pipe.slice || (spec.slice_plane.empty() && pipe.sims.size() > 1));
}

void JobTabs::job_taken() {
    const int tab = tabs_->currentIndex();
    if (tab == PLOTS) pl_redraw_->setChecked(false);
    if (tab != GRIDS && tab != OWN) return;
    shared_[tab == GRIDS ? "grids" : "custom"].start_over->setChecked(false);
}

bool JobTabs::each_its_own() const { return pipe.own_snapshots && shown_job() == PIPELINE; }
void JobTabs::set_current_tab(int tab) { tabs_->setCurrentIndex(tab); }
int JobTabs::bar_of_page(int page) { return page <= GRIDS ? page : page - 1; }
int JobTabs::page_of_bar(int bar) const {
    if (bar == bar_of_page(GRIDS)) return own_page_ ? OWN : GRIDS;
    return bar < GRIDS ? bar : bar + 1;
}

void JobTabs::set_explore(QWidget* controls) {
    const QSignalBlocker block(tabs_);
    QWidget* old = tabs_->widget(EXPLORE);
    tabs_->removeTab(EXPLORE);
    delete old;
    tabs_->insertTab(EXPLORE, app::scroll(controls), "Explore");
}

void JobTabs::start() {
    for (const char* t : {"grids", "custom"}) fill_presets(t);
    load_into_widgets();
    tick_ics();
    read_widgets();
    std::string name = "grids";
    if (remember && settings_) name = ss(settings_->value("tab_name", "grids").toString());
    int tab = GRIDS;
    for (int i = 0; i <= EXPLORE; i++)
        if (name == kTabNames[i]) tab = i;
    if (tab != OWN && tab != EXPLORE && jobs::simulations(root_).empty()) tab = DATA;
    tabs_->setCurrentIndex(tab);
    if (tabs_->currentIndex() != EXPLORE) panel_tab_ = tabs_->currentIndex();
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int i) { tab_changed(i); });
    on_folders_changed([self = QPointer<JobTabs>(this)] {
        if (self) self->changed();
    });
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
    return spec;
}
const jobs::JobSpec& JobTabs::tab_spec(const std::string& tab) const { return const_cast<JobTabs*>(this)->tab_spec(tab); }
const jobs::JobSpec& JobTabs::job_spec(int job) const {
    if (job == OWN) return custom;
    if (job == PIPELINE) return pipe;
    return spec;
}

// ================================================================ discovery
void JobTabs::fill_sims() {
    const bool was = loading_;
    loading_ = true;
    const std::vector<std::string> sims = jobs::simulations(root_);
    no_sims_ = sims.empty();
    if (sim.empty() && !sims.empty()) sim = sims[0];
    share_sim();
    sim_combo_->clear();
    for (const auto& s : sims) sim_combo_->addItem(qs(s));
    fill_more_sims();
    d_sim_->clear();
    std::vector<std::string> here = sims, others;             // those on the disk, a line, the rest
    for (const auto& s : jobs::tng_simulations())
        if (!jobs::detail::contains(sims, s)) (jobs::root_ok(root_) && jobs::detail::is_dir(jobs::sim_dir(s, root_)) ? here : others).push_back(s);
    for (auto* part : {&here, &others}) {
        std::sort(part->begin(), part->end(), jobs::sim_less);
        if (part == &others && !here.empty() && !others.empty()) d_sim_->insertSeparator(d_sim_->count());
        for (const auto& s : *part) d_sim_->addItem(qs(s));
    }
    show_sim();
    fill_data_table();
    loading_ = was;
    fill_sim_dependent();
}

// the ticked ones first, in their order, then the others
void JobTabs::fill_more_sims() {
    const bool was = loading_;
    loading_ = true;
    const std::vector<std::string> sims = jobs::simulations(root_);
    p_sims_->clear();
    std::vector<std::string> order;
    for (const auto& s : pipe.sims)
        if (s != sim && jobs::detail::contains(sims, s)) order.push_back(s);
    const size_t ticked = order.size();
    for (const auto& s : sims)
        if (s != sim && !jobs::detail::contains(order, s)) order.push_back(s);
    std::stable_sort(order.begin() + long(ticked), order.end(), jobs::sim_less);
    for (size_t i = 0; i < order.size(); i++) {
        auto* it = new QListWidgetItem(qs(order[i]));
        it->setData(Qt::UserRole, qs(order[i]));
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(i < ticked ? Qt::Checked : Qt::Unchecked);
        p_sims_->addItem(it);
    }
    fit_rows(p_sims_, 1, 6);
    loading_ = was;
}

void JobTabs::choose_sim(const std::string& name) {
    if (name.empty() || name == sim) return show_sim();
    std::erase(pipe.sims, sim);            // (the one before is no other simulation of this one, its hi-res slice not this one's)
    spec.slice_plane.clear();
    sim = name;
    share_sim();
    show_sim();
    tick_ics();
    fill_more_sims();
    fill_data_table();
    fill_sim_dependent();
    changed();
}

void JobTabs::share_sim() {
    const auto into = [this](std::string& of_job, std::vector<int64_t>& ticks, std::map<std::string, std::vector<int64_t>>& kept) {
        if (!of_job.empty() && of_job != sim) {
            kept[of_job] = ticks;
            ticks = kept[sim];
        }
        of_job = sim;
    };
    into(spec.sim, spec.snapshots, kept_ticks_[0]);
    into(plots.sim, plots.snapshots, kept_ticks_[1]);
    into(data.sim, data.snapshots, kept_ticks_[2]);
}

// a TNG simulation without its initial conditions: ticked, unless unticked by hand for it
void JobTabs::tick_ics() {
    const bool was = loading_;
    loading_ = true;
    const bool lacks = !jobs::sim_state(jobs::sim_dir(sim, root_)).ics_converted;
    data.download_ics = data.convert_ics = lacks && jobs::detail::contains(jobs::tng_simulations(), sim) && !no_ics_.contains(qs(sim));
    d_ics_->setChecked(data.convert_ics);
    loading_ = was;
}

void JobTabs::ics_ticked(bool on) {
    if (loading_ || sim.empty()) return;
    no_ics_.removeAll(qs(sim));
    if (!on) no_ics_.append(qs(sim));
    if (remember && settings_) settings_->setValue("no_initial_conditions", no_ics_);
}

void JobTabs::show_sim() {
    const bool was = loading_;
    loading_ = true;
    if (!sim.empty() && sim_combo_->findText(qs(sim)) < 0) sim_combo_->addItem(qs(sim));      // (not in the data folder yet)
    sim_combo_->setCurrentText(qs(sim));
    d_sim_->setCurrentText(qs(sim));
    loading_ = was;
}

std::string JobTabs::sim_path() const { return sim.empty() ? "" : jobs::sim_dir(sim, root_); }

void JobTabs::fill_sim_dependent() {
    const bool was = loading_;
    loading_ = true;
    fill_snaps();
    fill_slices();
    const std::string path = sim_path();
    fill_plot_choices();
    loading_ = was;
}

void JobTabs::fill_slices() {
    const bool was = loading_;
    loading_ = true;
    const std::string path = sim_path();
    const QString before = plane_combo_->currentData().toString();
    plane_combo_->clear();
    plane_combo_->addItem("none", QString(""));
    if (spec.estimator() == "ps") plane_combo_->addItem("New slice", kNewSlice);
    for (const auto& p : path.empty() ? std::vector<std::string>{} : jobs::planes(path))
        plane_combo_->addItem(qs(jobs::detail::name_of(p) + "  (" + jobs::plane_shape(p) + ")"), qs(p));
    const int made = plane_combo_->findData(kNewSlice), chosen = plane_combo_->findData(spec.smooth() ? before : qs(spec.slice_plane));
    // (Smooth hides the row: its choice comes back with another quality)
    plane_combo_->setCurrentIndex(pipe.slice && made >= 0 ? made : std::max(chosen, 0));
    loading_ = was;
}

// what of its output a snapshot has, and the button that ticks by it
std::pair<std::function<jobs::OnDisk(const std::string&)>, std::string> JobTabs::marks() const {
    const int tab = tabs_->currentIndex();
    if (tab != GRIDS && tab != PLOTS) return {[](const std::string&) { return jobs::OnDisk(); }, "—"};     // (no snapshot list)
    if (tab == PLOTS)
        return {[method = plots.method, prefix = plots.prefix](const std::string& sd) { return jobs::plot_grids_on_disk(sd, method, prefix); },
                tx::ui("select_with_grids")};
    if (spec.is_stack())
        return {[method = spec.stack_method, grid = spec.grid](const std::string& sd) { return jobs::stack_on_disk(sd, method, grid); },
                tx::ui("select_not_run")};
    const std::string prefix = spec.output_prefix.empty() ? "ps_output" : spec.output_prefix;
    return {[prefix, est = spec.estimator()](const std::string& sd) { return jobs::grids_on_disk(sd, prefix, est); }, tx::ui("select_not_run")};
}

void JobTabs::fill_snaps() {
    on_disk_key_ = cells_key_ = "\x1f";
    const bool was = loading_;
    loading_ = true;
    snaps_page_ = tabs_->currentIndex() == PLOTS ? PLOTS : GRIDS;
    std::vector<int64_t>& ticks = snaps_page_ == PLOTS ? plots.snapshots : spec.snapshots;
    const std::set<int64_t> wanted(ticks.begin(), ticks.end());
    const auto [there, button] = marks();
    mark_btn_->setText(qs(button));
    const std::string path = sim_path();
    const auto snaps = path.empty() ? std::vector<jobs::SnapInfo>{} : jobs::snapshots(path, [](const std::string&) { return false; });
    // (the same snapshots: their rows stay, also under the click that ended the typing of a prefix)
    bool same = size_t(snap_list_->count()) == snaps.size();
    for (size_t i = 0; same && i < snaps.size(); i++) same = snap_list_->item(int(i))->data(Qt::UserRole).toLongLong() == snaps[i].n;
    if (!same) snap_list_->clear();
    std::set<int64_t> here;
    for (const auto& s : snaps) {
        const jobs::OnDisk d = there(jobs::detail::join(path, "snapdir_" + n3(s.n)));
        char z[32];
        if (s.z) std::snprintf(z, sizeof z, "z = %5.2f", *s.z);
        else std::snprintf(z, sizeof z, "z =   ?  ");
        QListWidgetItem* it = same ? snap_list_->item(int(here.size())) : new QListWidgetItem;
        it->setText(qs(n3(s.n) + "  " + z + "  " + d.text));
        it->setData(Qt::UserRole, qlonglong(s.n));
        it->setData(Qt::UserRole + 1, d.there);
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(wanted.count(s.n) ? Qt::Checked : Qt::Unchecked);
        // (on Grids pale: nothing left to run at the size asked for)
        it->setData(Qt::ForegroundRole, QVariant());
        if (d.old) it->setForeground(kChunksColor);
        else if (d.there && snaps_page_ == PLOTS) it->setForeground(kOkColor);
        else if (d.there && (!d.side || d.side >= spec.grid)) it->setForeground(QColor("gray"));
        if (!same) snap_list_->addItem(it);
        here.insert(s.n);
    }
    listed_ = jobs::detail::is_dir(path);
    if (listed_) {                                           // (one that has gone meanwhile runs no more)
        const auto gone = [&](int64_t n) { return !here.count(n); };
        std::erase_if(ticks, gone);
        if (snaps_page_ == GRIDS) std::erase_if(pipe.snapshots, gone);
    }
    fit_rows(snap_list_, 3, 8);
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
void JobTabs::fill_data_table() {
    const bool was = loading_;
    loading_ = true;
    const std::string root = root_;
    const std::set<int64_t> wanted(data.snapshots.begin(), data.snapshots.end());
    d_table_->setRowCount(0);
    d_target_->setText("");
    for (QLabel* state : {d_snap_state_, d_fields_state_, d_gc_state_, d_tree_state_, d_ics_state_}) state->setText("—");
    if (!sim.empty() && jobs::root_ok(root)) {
        const std::string sp = jobs::sim_dir(sim, root);
        const auto n_part = jobs::dm_particles(sim);
        std::string size;
        if (n_part && *n_part)
            size = "\n" + std::to_string(int64_t(std::llround(std::cbrt(double(*n_part))))) + "³ particles, " +
                   gb::disk(double(*n_part) * jobs::kMergedBytesPerParticle) + " per snapshot";
        std::string where = sp;
        const std::string r = jobs::detail::expanded(root);
        // Path.relative_to: the path below the root, else the whole path
        if (sp.size() > r.size() && sp.compare(0, r.size(), r) == 0 && (r.back() == '/' || sp[r.size()] == '/'))
            where = sp.substr(r.size() + (r.back() == '/' ? 0 : 1));
        else if (sp == r)
            where = ".";
        d_target_->setText(qs(where + (!jobs::detail::is_dir(sp) ? "  (new folder)" : "") + size));
        d_target_->setToolTip(n_part && *n_part
                                  ? qs(sp + "\n~" + gb::disk(double(*n_part) * jobs::kRawBytesPerParticle) +
                                       " to download, " + gb::disk(double(*n_part) * jobs::kMergedBytesPerParticle) +
                                       " merged, per snapshot")
                                  : qs(sp));
        std::set<int64_t> ns(wanted);
        for (int64_t n : jobs::data_snapshots(sp)) ns.insert(n);
        int64_t merged = 0, gc_merged = 0, fields = 0;
        const bool tng = sim.rfind("TNG", 0) == 0;           // (the ladder of snapshots and redshifts is TNG's)
        for (int64_t n : ns) {
            const jobs::SnapshotState st = jobs::snapshot_state(sp, n);
            if (!tng && !wanted.count(n) && !st.merged && !st.chunks && !st.gc_merged && !st.gc_chunks) continue;
            merged += st.merged, gc_merged += st.gc_merged, fields += tng && jobs::all_tng_fields_there(sp, sim, n);
            std::optional<double> z;
            for (const auto& [k, v] : jobs::snapshot_ladder())
                if (tng && k == n) z = v;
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
                                                    new QTableWidgetItem(qs(state_text(st.chunks, st.merged, st.of))),
                                                    new QTableWidgetItem(qs(state_text(st.gc_chunks, st.gc_merged, st.gc_of)))};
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
        const auto count = [](int64_t n) { return n ? qs(std::to_string(n) + " merged") : QString("—"); };
        d_snap_state_->setText(count(merged));
        if (fields) d_fields_state_->setText(qs(std::to_string(fields) + " there"));
        d_gc_state_->setText(count(gc_merged));
        d_tree_state_->setText(qs(state_text(w.tree_chunks, w.tree_merged)));
        d_ics_state_->setText(w.ics_converted ? "merged" : w.ics_raw ? "not merged"
                              : n_part && *n_part ? qs("≈ " + gb::disk(double(*n_part) * jobs::kIcsBytesPerParticle)) : "—");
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
    QStringList refused;                          // (kept in the field)
    for (const QString& t : d_other_->text().replace(",", " ").split(' ', Qt::SkipEmptyParts)) {
        bool ok = false;
        const uint n = t.toUInt(&ok);
        if (ok && n <= 99) extra.insert(n);
        else refused << t;
    }
    if (!refused.isEmpty() && status_message) status_message("Snapshots go from 0 to 99");
    if (extra.empty()) return;
    d_other_->setText(refused.join(' '));
    read_widgets();
    std::set<int64_t> all(data.snapshots.begin(), data.snapshots.end());
    all.insert(extra.begin(), extra.end());
    data.snapshots.assign(all.begin(), all.end());
    fill_data_table();
    changed();
}

// ================================================================ reactions
void JobTabs::root_changed() {
    spec.data_root = root_;
    if (const auto sims = jobs::simulations(root_); !sims.empty() && !jobs::detail::contains(sims, sim)) sim = sims[0], pipe.sims.clear();
    fill_sims();
    tick_ics();
    show_root_row();
    if (on_root_changed) on_root_changed();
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
    for (QWidget* field : std::vector<QWidget*>{d_sim_, d_target_}) data_form_->setRowVisible(field, tab == DATA);
    // the Grids tab's input switch; a file of one's own in place of the data folder
    data_form_->setRowVisible(source_, tab == GRIDS || tab == OWN);
    data_form_->setRowVisible(file_row_, tab == OWN);
    data_form_->setRowVisible(own_tng_, tab == OWN && own_tng_snap_.has_value());
    show_root_row();
    if (on_tab_view) on_tab_view(tab);
}

// the data folder: always on the Data tab, elsewhere (but for a file of one's own) while it has no simulation
void JobTabs::show_root_row() {
    const int tab = tabs_->currentIndex();
    const bool shown = tab == DATA || (tab != OWN && no_sims_);
    root_name_->set_full_text(root_.empty() ? QString("none") : qs(root_));
    data_form_->setRowVisible(root_row_, shown);
    data_box_->setVisible(shown || tab != EXPLORE);      // (its only row)
}

void JobTabs::own_file_changed() {
    const std::string f = ss(o_file_->text().trimmed());
    if (f.empty() || f == own_last_file_) return;
    const std::string before = own_last_file_;
    own_last_file_ = f;
    // pathlib's suffix: the part from the last dot of the name ('' for a name with none or a leading dot only)
    const std::string name = jobs::detail::name_of(f), path = jobs::detail::expanded(f);
    const size_t dot = name.rfind('.');
    std::string suffix = dot == std::string::npos || dot == 0 || dot + 1 == name.size() ? "" : name.substr(dot);
    suffix = ascii::lower(suffix);
    const jobs::FileTells tells = jobs::file_tells(path);
    std::optional<int64_t> type = tells.input_type;
    if (!type && (suffix == ".hdf5" || suffix == ".h5" || suffix == ".hdf")) type = 105;
    else if (!type && (suffix == ".txt" || suffix == ".dat" || suffix == ".csv")) type = 111;
    if (type) o_type_->setCurrentIndex(std::max(o_type_->findData(qlonglong(*type)), 0));
    const auto dim = tells.dim ? tells.dim : type ? jobs::snapshot_dim(path, *type) : std::nullopt;
    if (dim) o_dim_->setCurrentIndex(std::max(o_dim_->findData(*dim), 0));
    if (tells.initial_positions) (*tells.initial_positions ? o_lag_file_ : o_lag_sep_)->setChecked(true);
    // the output folder follows the file while nobody chose one: the snapshot's own run, else the folder for one's own
    // files, where Explore looks
    const auto places = jobs::own_files_places(data_root_text());
    const std::string mine = jobs::own_files_folder(data_root_text());
    const std::string typed = ss(o_outdir_->text().trimmed()), out = jobs::detail::expanded(typed);
    if (typed.empty() || std::find(places.begin(), places.end(), out) != places.end() ||
        (!before.empty() && out == runs::grids_folder_of(jobs::detail::expanded(before)))) {
        const std::string run = runs::grids_folder_of(jobs::detail::expanded(f));
        o_outdir_->setText(qs(run.empty() ? mine : run));
    }
    changed();
}

// A file of one's own inside the data folder's layout (<simulation>/snapdir_NNN/...) of a simulation listed there: the
// note says which, and its button runs it as that simulation's snapshot (stacks and hi-res slices then apply).
// Looked at again only when the file or the data folder changed.
void JobTabs::detect_tng_file() {
    const std::string f = ss(o_file_->text().trimmed()), root = root_;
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
        own_tng_note_->setText(qs("Snapshot " + n3(own_tng_snap_->second) + " of " + own_tng_snap_->first));
    data_form_->setRowVisible(own_tng_, tabs_->currentIndex() == OWN && own_tng_snap_.has_value());
}

void JobTabs::run_as_tng() {
    if (!own_tng_snap_) return;
    choose_sim(own_tng_snap_->first);
    spec.snapshots = {own_tng_snap_->second};
    set_current_tab(GRIDS);                      // (tab_changed: the list filled with that tick, a refresh)
    changed();
}

void JobTabs::use_simulation(const std::string& name) {
    fill_sims();
    const auto snaps = jobs::snapshots(jobs::sim_dir(name, data_root_text()), {}, "", "ps");
    if (snaps.empty()) return;
    choose_sim(name);
    spec.snapshots = plots.snapshots = {snaps.back().n};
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
    show_figure_set("boxset");                        // (so that its options, the folder among them, are the ones shown)
    set_current_tab(PLOTS);
    changed();
}

void JobTabs::set_data_root(const std::string& root) {
    root_ = ss(qs(root).trimmed());
    root_changed();
}

std::string JobTabs::data_root_text() const { return root_; }

void JobTabs::load_demo(const jobs::CustomSpec& demo) {
    custom = demo;
    load_into_widgets();
    set_current_tab(OWN);
    read_widgets();
    refresh();
}

void JobTabs::after_job(const std::string& job_kind) {
    if (job_kind == "data" || job_kind == "quijote") fill_sims(), tick_ics();
    fill_sim_dependent();
}

void JobTabs::banner_action(const std::string& job_kind, const std::string& action) {
    static const std::map<std::string, int> kTabOfKind = {
        {"data", DATA}, {"quijote", DATA}, {"grids", GRIDS}, {"custom", OWN}, {"pipeline", GRIDS}, {"plots", PLOTS}};
    const auto it = kTabOfKind.find(job_kind);
    const int tab = it == kTabOfKind.end() ? GRIDS : it->second;
    const bool run_tab = tab == GRIDS || tab == OWN;
    if (action == "check_memory") {
        set_current_tab(run_tab ? tab : GRIDS);
        if (panel_->memory_button()->isEnabled()) check_memory();
    } else if (action == "scratch") {
        settings_at(SetupDialog::FOLDERS, "scratch_folder");
    } else if (action == "choose_root") {
        settings_at(SetupDialog::FOLDERS, "data_folder");
    } else if (action == "open_data") {
        set_current_tab(DATA);
    } else if (action == "build") {
        settings_at(SetupDialog::PROGRAMS);
    } else if (action == "start_over") {         // a refused resume: the tab's start-over tick
        set_current_tab(run_tab ? tab : GRIDS);
        const RunTabWidgets& sh = shared_.at(tab == OWN ? "custom" : "grids");
        sh.start_over->setChecked(true);
        sh.more->set_open(true);
        // (into view, once the page has its new height)
        QTimer::singleShot(0, sh.start_over, [this, tick = sh.start_over] {
            if (auto* page = qobject_cast<QScrollArea*>(tabs_->currentWidget())) page->ensureWidgetVisible(tick);
        });
    }
}

void JobTabs::open_place(const std::string& to, const std::string& line) {
    const size_t colon = to.find(':');
    const std::string place = to.substr(0, colon), what = colon == std::string::npos ? "" : to.substr(colon + 1);
    if (place == "settings") return settings_at(what == "key" ? SetupDialog::KEY : what == "programs" ? SetupDialog::PROGRAMS : SetupDialog::FOLDERS,
                                                what == "key" || what == "programs" ? "" : what);
    if (place == "prefix") return show_row(shared_.at(tabs_->currentIndex() == OWN ? "custom" : "grids").prefix);
    if (place == "zoom") {
        if (open_zoom) open_zoom();
        return;
    }
    if (place == "plots") {
        show_figure_set(kSliceMaps);
        return set_current_tab(PLOTS);
    }
    read_widgets();
    // the simulation and the snapshots that the line names, of those of the job
    const int job = shown_job();
    std::string name = sim;
    if (job == PIPELINE)
        for (const auto& s : pipe.sims)
            if (line.find(s + " ") != std::string::npos) name = s;
    const std::vector<int64_t> ticked = job == PLOTS ? plots.snapshots : spec.snapshots;
    std::vector<int64_t> named;
    for (const int64_t n : ticked)
        if (line.find(" " + n3(n)) != std::string::npos) named.push_back(n);
    if (named.empty() || line.find(" (+") != std::string::npos) named = ticked;            // (a long list is cut short)
    if (place == "grids") {
        use_snapshots(name, named);
        for (const auto& [est, words] : {std::pair("ps", "PS-DTFE grids"), std::pair("dtfe", "standard DTFE grids")})
            if (line.find(words) != std::string::npos) spec.estimator_ = est;
        if (!what.empty() || !plots.prefix.empty()) spec.estimator_ = "ps";
        spec.output_ = "grids";
        spec.output_prefix = plots.prefix.empty() ? "ps_output" : plots.prefix;            // (where the figures look for them)
        if (what == "caustics") spec.caustics = true;
        if (what == "slice" && spec.smooth()) spec.quality = "exact";
        load_into_widgets();
        changed();
        if (what == "slice") show_row(plane_combo_);
        if (what == "caustics") show_row(shared_.at("grids").caustics);
    } else if (place == "data") {
        set_current_tab(DATA);
        choose_sim(name);
        if (what.empty()) return;
        data.download_snapshots = data.merge_snapshots = what == "particles";
        data.tng_fields = what == "tng_fields";
        data.download_groupcats = data.merge_groupcats = what == "groups";
        data.download_trees = data.merge_trees = what == "trees";
        data.download_ics = data.convert_ics = what == "ics";
        if (what == "particles" || what == "tng_fields" || what == "groups") data.snapshots = named;
        load_into_widgets();
        fill_data_table();
        changed();
    }
}

void JobTabs::use_snapshots(const std::string& name, const std::vector<int64_t>& snaps) {
    if (tabs_->currentIndex() != GRIDS) set_current_tab(GRIDS);
    choose_sim(name);
    spec.snapshots = snaps;
    fill_snaps();
    changed();
}

void JobTabs::show_row(QWidget* row) {
    row->setFocus();
    if (auto* e = qobject_cast<QLineEdit*>(row)) e->selectAll();
    // (into view, once the page has its new height)
    QTimer::singleShot(0, row, [this, row] {
        if (auto* page = qobject_cast<QScrollArea*>(tabs_->currentWidget())) page->ensureWidgetVisible(row);
    });
}

void JobTabs::settings_at(int page, const std::string& row) {
    if (open_settings) open_settings(page, row);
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
    std::string key;
    for (const std::string& part : {spec.estimator(), spec.output(), spec.output_prefix, spec.stack_method, std::to_string(spec.grid), plots.method, plots.prefix})
        key += part + "\x1f";
    return key;
}

void JobTabs::changed() {
    if (loading_) return;
    const std::string key = marks_key();
    const std::string estimator = spec.estimator();
    read_widgets();
    if (!listed_ && jobs::detail::is_dir(sim_path())) fill_sims(), tick_ics();      // (on a disk that came back)
    else if (marks_key() != key) fill_snaps();
    if (spec.estimator() != estimator) fill_slices();
    for (const char* target : {"grids", "custom"}) leave_preset(target);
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
    for (const auto& name : tx::preset_names(user_presets))
        if (tx::preset_fits(name, target == "custom")) p.combo->addItem(qs(name), qs(name));
    p.combo->setCurrentIndex(std::max(p.combo->findData(keep), 0));
    p.combo->blockSignals(false);
    const std::string cur = ss(p.combo->currentData().toString());
    p.del->setEnabled(!cur.empty() && !tx::is_builtin(cur));
    p.about->setText("");
    p.about->hide();
}

json::object JobTabs::preset_dict(const std::string& target) const {
    json::object d = target == "grids" ? spec.to_dict() : custom.to_dict();
    const jobs::JobSpec& s = tab_spec(target);
    d["precision"] = precision_of(s);
    const json::object* set = s.advanced.if_object();
    for (const char* key : {"nsub", "smooth_sites"}) d[key] = set && set->contains(key) ? set->at(key) : json::value(nullptr);
    // (what a job's settings name only when set)
    d["keep_tess"] = s.keep_tess;
    d["brick_grids"] = s.brick_grids;
    d["mean_field_extra"] = s.mean_field_extra;
    d["stream_twins"] = s.stream_twins;
    d["density_weighted"] = s.density_weighted;
    if (target != "grids") {
        d["elements"] = custom.elements;
        d["lattice_sites"] = custom.lattice_sites;
        d["subdivide"] = custom.subdivide;
        d["cell_streams"] = custom.cell_streams;
        d["flat_tets"] = custom.flat_tets;
        return d;
    }
    d["quality"] = grids_quality;
    d["tng_fields"] = s.tng_fields;
    if (pipe.slice) d["slice_plane"] = kNewSlice;
    d["slice_nu"] = pipe.nu;
    d["slice_adaptive"] = pipe.adaptive;
    d["slice_axis"] = pipe.axis;
    d["slice_center"] = pipe.center;
    d["slice_planes"] = pipe.planes;
    d["slice_thickness"] = pipe.thickness;
    d["slice_supersample"] = pipe.supersample;
    d["slice_window"] = pipe.window_;
    d["slice_render"] = pipe.render;
    return d;
}

// preset_dict's settings into the page's jobs
void JobTabs::take_preset_dict(const std::string& target, json::object d) {
    json::object set;
    if (const json::value* v = d.if_contains("advanced"); v && v->is_object()) set = v->as_object();
    for (const char* key : {"precision", "nsub", "smooth_sites"}) {
        const json::value v = d[key];
        set.erase(key);
        if (!v.is_null() && !(std::string(key) == "precision" && (target != "grids" || v == json::value("single")))) set[key] = v;
    }
    d["advanced"] = set;
    if (target != "grids") {
        custom = jobs::CustomSpec::from_dict(d);
        return;
    }
    pipe.slice = d["slice_plane"] == json::value(kNewSlice);
    if (pipe.slice) d["slice_plane"] = "";
    json::object p = pipe.to_dict();
    for (const char* key : {"nu", "adaptive", "axis", "center", "planes", "thickness", "supersample", "window", "render"})
        p[key] = d["slice_" + std::string(key)];
    pipe = jobs::PipelineSpec::from_dict(p);
    spec = jobs::RunSpec::from_dict(d);
    grids_quality = json_str(d["quality"]);
}

// the chosen preset: what it sets, and whether it can be deleted
void JobTabs::show_preset(const std::string& target) {
    PresetWidgets& p = presets_.at(target);
    const std::string name = ss(p.combo->currentData().toString());
    p.del->setEnabled(!name.empty() && !tx::is_builtin(name));
    const auto found = name.empty() ? std::nullopt : tx::preset(name, user_presets);
    p.about->setText(found ? qs(found->about) : QString());
    p.about->setVisible(found && !found->about.empty());
}

void JobTabs::apply_preset(const std::string& target) {
    show_preset(target);
    PresetWidgets& p = presets_.at(target);
    const std::string name = ss(p.combo->currentData().toString());
    const auto found = name.empty() ? std::nullopt : tx::preset(name, user_presets);
    if (!found) return;
    read_widgets();
    const std::string sp = target == "grids" ? sim_path() : "";
    const std::vector<std::string> planes = sp.empty() ? std::vector<std::string>{} : jobs::planes(sp);
    json::object d = preset_dict(target);
    const auto changed_keys = tx::apply_preset(d, found->settings, planes);
    take_preset_dict(target, std::move(d));
    const json::value* sl = found->settings.if_contains("slice_plane");
    if (target == "grids" && sl && sl->is_string() && sl->as_string() == "largest" && planes.empty())
        p.about->setText(qs(found->about + " (none yet)"));
    load_into_widgets();
    changed();
    if (status_message)
        status_message("Preset '" + name + "': " + std::to_string(changed_keys.size()) + " setting" +
                       plural(int64_t(changed_keys.size())) + " changed");
}

void JobTabs::leave_preset(const std::string& target) {
    PresetWidgets& p = presets_.at(target);
    const std::string name = ss(p.combo->currentData().toString());
    const auto chosen = name.empty() ? std::nullopt : tx::preset(name, user_presets);
    if (!chosen) return;
    const std::string sp = target == "grids" ? sim_path() : "";
    json::object d = preset_dict(target);
    if (tx::apply_preset(d, chosen->settings, sp.empty() ? std::vector<std::string>{} : jobs::planes(sp)).empty()) return;
    p.combo->setCurrentIndex(0);                 // (no 'activated': nothing is applied)
    p.del->setEnabled(false);
    p.about->hide();
}

void JobTabs::choose_preset(const std::string& target, const std::string& name) {
    QComboBox* combo = presets_.at(target).combo;
    combo->setCurrentIndex(std::max(combo->findData(qs(name)), 0));
    apply_preset(target);
}

void JobTabs::save_preset(const std::string& target) {
    bool ok = false;
    const std::string name =
        ss(QInputDialog::getText(this, "Save as preset", "Name for the current settings:", QLineEdit::Normal, "", &ok)
               .trimmed());
    if (ok) save_preset_as(target, name);
}

void JobTabs::save_preset_as(const std::string& target, const std::string& name) {
    if (name.empty()) return;
    if (tx::is_builtin(name)) {
        QMessageBox::information(this, "Save as preset", qs("'" + name + "' is a built-in preset; choose another name"));
        return;
    }
    if (user_presets.contains(name) && !ask("Save as preset", qs("Replace the preset '" + name + "'?"), "Replace")) return;
    read_widgets();
    json::object d = preset_dict(target);
    if (target == "grids" && !pipe.slice)
        for (const auto& key : tx::preset_keys())
            if (key.rfind("slice_", 0) == 0 && key != "slice_plane" && key != "slice_vel_grad") d.erase(key);
    user_presets[name] = tx::capture(d);
    if (on_save) on_save();
    for (const char* t : {"grids", "custom"}) fill_presets(t);
    QComboBox* combo = presets_.at(target).combo;
    combo->setCurrentIndex(combo->findData(qs(name)));
    show_preset(target);
    if (status_message) status_message("Saved preset '" + name + "'");
}

void JobTabs::delete_preset(const std::string& target) {
    const std::string name = ss(presets_.at(target).combo->currentData().toString());
    if (name.empty() || !user_presets.contains(name) || !ask("Delete preset", qs("Delete the preset '" + name + "'?"), "Delete")) return;
    user_presets.erase(name);
    if (on_save) on_save();
    for (const char* t : {"grids", "custom"}) fill_presets(t);
}

// ================================================================ the run tabs' groups
namespace {
// the row of a form that holds a widget among others
QLayout* row_of(QFormLayout* f, QWidget* w) {
    for (int r = 0; r < f->rowCount(); r++)
        if (QLayoutItem* i = f->itemAt(r, QFormLayout::FieldRole); i && i->layout() && i->layout()->indexOf(w) >= 0) return i->layout();
    return nullptr;
}
// a run page's field ticks: those that its estimator computes
void sync_fields(const std::map<std::string, QCheckBox*>& checks, bool ps) {
    for (const auto& [name, cb] : checks)
        cb->setVisible(ps || jobs::detail::contains(jobs::kDtfeAllowedFields, name));
}
}  // namespace

void JobTabs::sync_grids_page() {
    const bool ps = spec.estimator() == "ps", stack = spec.is_stack(), smooth = spec.smooth();
    RunTabWidgets& g = shared_["grids"];
    g.quality_form->setRowVisible(g.quality, !stack);
    g.quality_form->setRowVisible(stack_method_, stack);
    g.quality_form->setRowVisible(output_pair_, ps);
    g.quality_form->setRowVisible(g.prefix, ps && !stack);
    g.fields.box->setVisible(!stack);
    sync_fields(g.fields.checks, ps);
    g.ps_group->setVisible(ps && !stack);
    stack_box_->setVisible(stack);
    slice_group_->setVisible(!stack && !smooth);
    auto* f = static_cast<QFormLayout*>(slice_group_->layout());
    const QString chosen = plane_combo_->currentData().toString();
    const bool made = chosen == kNewSlice;
    for (QWidget* w : std::vector<QWidget*>{p_axis_, p_center_, p_window_}) f->setRowVisible(w, made);
    for (QWidget* w : std::vector<QWidget*>{p_nu_, p_super_, p_planes_, p_render_}) f->setRowVisible(row_of(f, w), made);
    f->setRowVisible(vg_check_, !chosen.isEmpty());
    const std::string uv = jobs::slice_axes(pipe.axis);
    const QString u(uv[0]), v(uv[1]);
    p_window_->setPlaceholderText("whole box: " + u + "0 " + u + "1 " + v + "0 " + v + "1");
    p_window_->setToolTip(u + "0 " + u + "1 " + v + "0 " + v + "1: " + u + " horizontal, " + v + " vertical");
    sync_from_explore();
    p_thick_->setEnabled(pipe.planes > 1);
    p_super_note_->setText(qs("= " + std::to_string(pipe.supersample * pipe.supersample) + " sample point" +
                              plural(pipe.supersample > 1 ? 2 : 1) + " per pixel"));
    more_sims_group_->setVisible(ps && !stack && (made || chosen.isEmpty() || smooth) && p_sims_->count() > 0);     // (a slice is one simulation's)
    p_run_form_->setRowVisible(p_run_, pipe.sims.size() > 1);
}

void JobTabs::sync_own_page() {
    const jobs::CustomSpec& c = custom;
    const bool ps = c.estimator() == "ps", flat = c.dim() == 2, points = !c.sample_points.empty(), smooth = c.smooth();
    RunTabWidgets& o = shared_["custom"];
    // the snapshot: what the file itself says needs no row, unless the job says otherwise
    const jobs::FileTells tells = jobs::file_tells(c.input_file);
    o_snap_form_->setRowVisible(o_type_, tells.input_type != std::optional<int64_t>(c.input_type));
    o_snap_form_->setRowVisible(o_dim_, tells.dim != std::optional<int>(c.dim()));
    const double box = c.box_mpc();
    o_box_size_->setText(box > 0 ? qs("box " + jobs::mpc_text(box)) : QString());
    o_box_->setToolTip(qs(std::string("xlo xhi ylo yhi") + (flat ? "" : " zlo zhi") + " in the file's units, ≥ 0"));
    o_snap_form_->setRowVisible(o_alpha_, ps && !c.periodic);
    o_snap_form_->setRowVisible(o_init_pos_, ps && !smooth);
    o_snap_form_->setRowVisible(o_lag_box_, ps);
    o_lag_path_->setEnabled(c.lagrangian == "separate");
    o_snap_form_->setRowVisible(o_scalar_, c.input_type == 105 && !smooth);
    // the grid
    o.grid_cells->setText(QString::fromUtf8(flat ? "² cells" : "³ cells"));
    if (auto* v = qobject_cast<const QIntValidator*>(o.grid->validator()))
        const_cast<QIntValidator*>(v)->setTop(flat || (ps && !c.window.empty()) ? 65536 : 4096);
    o.quality_form->setRowVisible(o_window_, ps);
    o_window_->setPlaceholderText(flat ? "whole grid, or x0 x1 y0 y1" : "whole grid, or x0 x1 y0 y1 z0 z1");
    sync_fields(o.fields.checks, ps);
    // PS-DTFE
    o.ps_group->setVisible(ps);
    auto* options = static_cast<QFormLayout*>(o.ps_group->layout());
    for (QWidget* w : std::vector<QWidget*>{o_halo_, o_cells_}) options->setRowVisible(row_of(options, w), !smooth);
    options->setRowVisible(o_flat_, !smooth);
    o_subdiv_->setVisible(c.lattice() && !smooth);
    options->setRowVisible(o_sites_, c.lattice() && !smooth);
    o_cstreams_cap_->setEnabled(c.cell_streams > 0);
    // the sample points
    o_points_box_->setVisible(!smooth);
    o_points_form_->setRowVisible(o_pvg_, points);
    for (QCheckBox* w : {o_pstream_, o_pids_}) o_points_form_->setRowVisible(w, ps && points);
}

std::pair<bool, bool> JobTabs::tng_has(const std::string& tab) const {
    if (tab == "custom") return {true, true};            // (a file of one's own: anything)
    std::pair<bool, bool> has{false, false};
    for (const std::string& sim : pipelined() ? pipe.sims : std::vector<std::string>{spec.sim})
        if (sim.rfind("TNG", 0) == 0) has.first = true, has.second |= !ends_with(sim, "-Dark");
    return has;
}

// More's rows, of the page's job as it stands
void JobTabs::sync_more(const std::string& tab) {
    const bool own = tab == "custom";
    const jobs::JobSpec& s = own ? static_cast<const jobs::JobSpec&>(custom) : pipelined() ? static_cast<const jobs::JobSpec&>(pipe) : spec;
    RunTabWidgets& w = shared_[tab];
    QFormLayout* f = w.more->form();
    const bool ps = s.estimator() == "ps", three = s.dim() == 3, lattice = own && custom.lattice();
    const bool grids = s.output() != "stack", whole = !own || custom.whole_box();
    const bool cut = own && ps && !custom.window.empty();
    f->setRowVisible(w.start_over, grids);
    const bool missing = !own && each_its_own();
    w.start_over->setEnabled(!missing);
    w.start_over->setToolTip(missing ? "Each simulation runs its own missing snapshots" : "Also drops a stopped run's progress");
    f->setRowVisible(w.keep_tess, grids && three);
    f->setRowVisible(w.brick_grids, grids && three && !cut);
    f->setRowVisible(w.extra_box, grids && three && whole);
    if (w.tng_box) {
        const auto [tng, gas] = tng_has(tab);
        f->setRowVisible(w.tng_box, grids && three && tng);
        for (size_t i = 0; i < w.tng.size(); i++) {
            const bool none = !gas && tng_fields()[i].type == 0;
            w.tng[i].second->setEnabled(!none);
            w.tng[i].second->setProperty("tip", none ? "A -Dark run has no gas" : "");      // (sync_sizes writes it)
        }
    }
    for (QWidget* box : {w.twins_box, w.rho_box}) f->setRowVisible(box, grids && ps && three && !lattice && !s.smooth());
    const bool built = jobs::binary_built(s.estimator(), "double", s.dim()), twice = w.precision->currentData().toString() == "double";
    f->setRowVisible(w.precision, grids && (built || twice));
    w.precision->setItemText(w.precision->findData(QString("double")), built ? "Double" : "Double (not built)");
    const auto refused = jobs::advanced_refused(s);
    for (auto& [key, row] : w.machine) {
        const bool shown = machine_row(s, key);
        f->setRowVisible(row, shown);
        if (!shown) continue;
        const bool set = !row->value().is_null();
        std::string note = set ? "" : jobs::automatic_text(s, key, &mem_results);
        for (const auto& [k, why] : refused)
            if (set && k == key) note = "Ignored: " + why;
        row->set_note(qs(note));
        row->setEnabled(set || !(key == "max_concurrent" && jobs::one_run_stack(s)));
    }
    w.more->update_summary();
}

std::string JobTabs::more_summary(const std::string& tab) const {
    const RunTabWidgets& sh = shared_.at(tab);
    const jobs::JobSpec& s = tab_spec(tab);
    std::vector<std::string> parts;
    if (s.output() != "stack") {
        if (s.start_over && sh.start_over->isEnabled()) parts.push_back("make everything again");
        if (s.keep_tess) parts.push_back(s.smooth() ? "keep the smooth sheet" : "keep a tessellation");
        if (!s.brick_grids) parts.push_back("no fast-read copies");
        const bool ps = s.estimator() == "ps";
        if (const size_t n = jobs::words(s.mean_field_extra + " " + s.tng_fields + (ps ? " " + s.stream_twins + " " + s.density_weighted : "")).size(); n)
            parts.push_back(std::to_string(n) + " extra grid" + plural(int64_t(n)));
        if (s.own_precision() == std::optional<std::string>("double")) parts.push_back("Precision: double");
    }
    if (const std::string set = jobs::advanced_text(s); !set.empty()) parts.push_back(set);
    if (tab == "custom" && !custom.extra_args.empty()) parts.push_back("extra options");
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) out += (i ? " · " : "") + parts[i];
    return out;
}

// ================================================================ refresh
const std::vector<runlog::RunRecord>& JobTabs::runs() {
    const std::string root = root_;
    if (now_s() - runs_scanned_ > 30 || root != runs_root_) {
        runs_cache_ = runlog::scan_runs(root, custom_output_dirs ? custom_output_dirs() : std::vector<std::string>{});
        runs_scanned_ = now_s();
        runs_root_ = root;
    }
    return runs_cache_;
}

std::pair<std::vector<jobs::Step>, jobs::Problems> JobTabs::shown_steps() const {
    std::vector<jobs::Step> steps;
    jobs::Problems problems;
    const auto overwrites = [&](const std::string& of, const std::string& prefix, const jobs::ToCompute& c, bool named) {
        for (auto& p : jobs::overwrite_problems(of, root_, prefix, c, named)) problems.push_back(p);
    };
    switch (shown_job()) {
        case DATA:
            if (!data.sim.empty() && jobs::root_ok(data.data_root)) steps = data.steps();
            problems = data.problems();
            break;
        case GRIDS:
            if (!spec.sim.empty() && jobs::root_ok(spec.data_root)) steps = spec.steps();
            problems = spec.problems();
            if (!spec.is_stack() && !spec.plan_only && !steps.empty())
                overwrites(spec.sim, spec.estimator() == "ps" ? spec.output_prefix : "output", spec.to_compute(), false);
            break;
        case OWN:
            if (!custom.input_file.empty()) steps = custom.steps();
            problems = custom.problems();
            break;
        case PIPELINE:
            if (spec.snapshots.empty() && !pipe.own_snapshots) {       // (none named is all of them to the driver)
                problems = spec.problems();
                break;
            }
            if (jobs::root_ok(pipe.data_root)) steps = pipe.steps();
            problems = pipe.problems();
            for (const auto& s : pipe.plan_only ? std::vector<std::string>{} : pipe.sims) overwrites(s, pipe.output_prefix, pipe.to_compute(s), pipe.sims.size() > 1);
            break;
        case PLOTS:
            if (!plots.sim.empty() && jobs::root_ok(plots.data_root)) steps = plots.steps();
            problems = plots.problems();
            if (panel_ && !panel_->running() && !plots.coming.empty()) {       // (Run would draw before the jobs that wait)
                jobs::PlotSpec now = plots;
                now.coming.clear();
                if (now.problems() != problems) problems.emplace_back("warning", "What these need is still in the queue: use Add to queue");
            }
            break;
        default: break;
    }
    return {steps, problems};
}

void JobTabs::refresh() {
    const int tab = tabs_->currentIndex(), job = shown_job();
    detect_tng_file();
    sync_grids_page();
    sync_own_page();
    for (const char* t : {"grids", "custom"}) {
        sync_more(t);
        sync_sizes(t);
    }
    sync_plots();
    // ---- shared data panel
    const QString no_snaps = tab == PLOTS && !plots.uses("snapshots") ? "No ticked figure set uses them"
                             : each_its_own()                         ? "Each simulation runs its own missing snapshots"
                                                                      : "";
    for (QWidget* w : std::vector<QWidget*>{snap_list_, all_btn_, none_btn_, mark_btn_})
        w->setEnabled((tab == GRIDS || tab == PLOTS) && no_snaps.isEmpty());
    snap_list_->setToolTip(no_snaps);
    dry_ready_[0] = dry_ready_[1] = false;
    if (!panel_) return;
    if (tab == EXPLORE) {
        panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running() || checking());
        if (on_refreshed) on_refreshed();
        return;
    }
    auto [steps, problems] = shown_steps();
    if (tab == GRIDS && !spec.is_stack() && !steps.empty()) {      // (what is overwritten, and the disk: nothing to a dry run)
        dry_ready_[0] = !panel_->running() && !checking() && std::none_of(problems.begin(), problems.end(), jobs::stops);
        dry_ready_[1] = std::none_of(problems.begin(), problems.end(), jobs::stops_queue);
    }
    disk_problem(job, problems);
    const size_t n = steps.size();
    panel_->command_title()->setText(n <= 1 ? QString("Command") : QString("Commands (%1)").arg(n));
    panel_->command_view()->setPlainText(!steps.empty() ? qs(jobs::script_text(steps))
                                         : tab == OWN   ? QString("(choose a snapshot file)")
                                                        : QString("(choose a simulation)"));
    panel_->export_button()->setEnabled(!steps.empty());
    panel_->checks()->clear();
    if (steps.empty() && std::none_of(problems.begin(), problems.end(), jobs::stops)) problems.emplace_back("hint", "Nothing to run");
    const bool blocked = std::any_of(problems.begin(), problems.end(), jobs::stops);
    const bool queue_blocked = std::any_of(problems.begin(), problems.end(), jobs::stops_queue);
    jobs::Problems lines = problems;
    memory_levels_.clear();
    for (const auto& l : memory_lines(job)) lines.push_back(l), memory_levels_.push_back(l.first);
    const bool prefix_row = !shared_.at(tab == OWN ? "custom" : "grids").prefix->isHidden();
    for (const auto& [level, msg] : lines) {
        const QString text = qs(jobqueue::check_icon(level) + msg);
        auto link = check_link(text);
        if (link && link->to == "prefix" && !prefix_row) link.reset();
        panel_->checks()->add(text, check_color(level), link);
    }
    if (std::none_of(lines.begin(), lines.end(), [](auto& l) { return jobs::stops(l) || l.first == "warning"; })) {
        panel_->checks()->add(QString::fromUtf8("✔  Ready to run"), kOkColor);
    }
    panel_->estimate()->setText(qs(estimate(job, steps)));
    panel_->run_button()->setEnabled(!panel_->running() && !blocked && !checking());
    panel_->queue_button()->setEnabled(!queue_blocked);
    bool checkable_now = false;
    if (tab == GRIDS) checkable_now = (!spec.snapshots.empty() || each_its_own()) && !spec.sim.empty() && jobs::root_ok(spec.data_root);
    else if (tab == OWN) checkable_now = custom_checkable();
    panel_->memory_button()->setVisible((tab == GRIDS || tab == OWN) && !(tab == GRIDS && spec.is_stack()));
    panel_->memory_button()->setEnabled(checkable_now && !panel_->running() && !checking());
    panel_->memory_button()->setToolTip(checking() ? "Running: Stop ends it" : "Predicts each snapshot's memory without running it");
    panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running() || checking());
    plan_soon();
    if (on_refreshed) on_refreshed();
}

std::optional<times::Expected> JobTabs::cpu_time_estimate() {
    if (shown_job() != GRIDS || spec.is_stack()) return std::nullopt;
    auto q = jobs::earlier_runs_query(spec, spec.sim, spec.grid, double(jobs::plane_points(spec.slice_plane)));
    q.gpu = false;
    q.sliced = !spec.slice_plane.empty();
    q.run_mode = "";
    return runlog::time_estimate(runs(), q);
}

std::string JobTabs::job_kind() const {
    static const std::map<int, std::string> kKinds = {{DATA, "data"}, {OWN, "custom"}, {PIPELINE, "pipeline"}, {PLOTS, "plots"}};
    const auto it = kKinds.find(shown_job());
    return it != kKinds.end() ? it->second : spec.is_stack() ? "stack" : "grids";
}

std::string JobTabs::job_name() const {
    std::string name;
    switch (shown_job()) {
        case DATA: name = data.sim + "-data"; break;
        case OWN: name = jobs::detail::name_of(custom.output_root()) + "-" + std::to_string(custom.grid); break;
        case PIPELINE: name = (pipe.sims.empty() ? "" : pipe.sims[0]) + "-" + std::to_string(pipe.grid); break;
        case PLOTS: name = plots.sim + "-figures"; break;
        default: name = spec.sim + "-" + std::to_string(spec.grid);
    }
    for (char& c : name)
        if (ascii::space(c) || c == '"' || c == '\'' || c == '\\' || c == '/') c = '-';
    return name[0] == '-' ? "lamina" + name : name;
}

namespace {
// the time of n snapshots: "≈ 12 min per snapshot, 1.5 h in all"; rough: "~12 min per snapshot, 1.5 h in all, rough"
std::string time_text(const times::Expected& all, int64_t n) {
    if (n < 2) return times::about(all, "≈ ");
    return (all.rough ? "~" : "≈ ") + times::duration(all.seconds / double(n)) + " per snapshot, " + times::duration(all.seconds) +
           " in all" + (all.rough ? ", rough" : "");
}
std::string to_compute_text(const jobs::ToCompute& c) {
    if (c.asking) return "counting the snapshots to compute…";
    const int64_t n = int64_t(c.todo.size());
    if (n == c.total && c.unsure.empty()) return std::to_string(n) + " snapshot" + plural(n);
    return (c.unsure.empty() ? "" : "at most ") + std::to_string(n) +
           (n == c.total && !c.unsure.empty() ? "" : " of " + std::to_string(c.total)) + " snapshot" + plural(c.total) + " to compute";
}
std::string joined(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) out += (out.empty() ? "" : "   ·   ") + p;
    return out;
}
}  // namespace

std::string JobTabs::estimate(int job, const std::vector<jobs::Step>& steps) {
    if (job == DATA) {
        if (data.sim.empty() || !jobs::root_ok(data.data_root) || steps.empty()) return "";
        const auto [raw, merged] = data.download_bytes();
        std::string free;
        if (const double b = disk_free_bytes(data.data_root); b > 0)
            free = "   ·   " + gb::disk(b) + " free";
        const auto np = jobs::dm_particles(data.sim);
        std::string size;
        if (np && *np && raw) size = "   ·   ≈ " + gb::disk(double(raw)) + " to download" + (merged ? ", " + gb::disk(double(merged)) + " merged" : "");
        else if (np && *np && merged) size = "   ·   ≈ " + gb::disk(double(merged)) + " merged";
        return std::to_string(steps.size()) + " step" + plural(int64_t(steps.size())) + size + free;
    }
    if ((job == GRIDS || job == PIPELINE) && spec.snapshots.empty() && !each_its_own()) return "";
    if (job == GRIDS && spec.is_stack()) return spec.stack_estimate();
    if (job == GRIDS) {
        const auto c = spec.to_compute();
        std::vector<std::string> parts;
        if (const std::string d = disk_text(job); !d.empty()) parts.push_back(d);
        const double points = spec.slice_plane.empty() ? 0 : double(jobs::plane_points(spec.slice_plane));
        if (points > 0) parts.push_back("hi-res slice " + jobs::plane_shape(spec.slice_plane));
        const auto t = c.unsure.empty() && !spec.plan_only ? jobs::snapshots_time(spec, runs(), spec.sim, spec.data_root, c.todo, spec.grid, points) : std::nullopt;
        if (t) parts.push_back(time_text(*t, int64_t(c.todo.size())));
        parts.push_back(to_compute_text(c));
        return joined(parts);
    }
    if (job == OWN) {
        std::vector<std::string> parts;
        if (const std::string d = disk_text(job); !d.empty()) parts.push_back(d);
        const std::string input = jobs::detail::expanded(custom.input_file);
        auto q = runlog::query_of(custom.command(), custom.run_mode, custom.mode().gpu);
        q.sim = input;
        if (jobs::detail::is_file(input)) q.particles = jobs::particles_in(input);
        if (q.sliced) q.points = double(jobs::plane_points(custom.sample_points));
        if (const auto t = custom.grid > 0 ? runlog::time_estimate(runs(), q) : std::nullopt) parts.push_back(times::about(*t, "≈ "));
        parts.push_back(custom.output_root() + ".*");
        return joined(parts);
    }
    if (job == PIPELINE) {
        std::vector<std::string> counts, slices;
        times::Expected all;
        size_t snapshots = 0;
        bool known = !pipe.plan_only;                          // (every simulation has a time)
        const bool several = pipe.sims.size() > 1;
        for (const auto& sim : pipe.sims) {
            if (!jobs::detail::is_dir(jobs::sim_dir(sim, pipe.data_root))) continue;
            const auto c = pipe.to_compute(sim);
            std::map<int64_t, std::vector<int64_t>> sized;      // (each slice size's snapshots)
            for (const auto snap : c.todo) sized[plane_size(sim, snap)].push_back(snap);
            known = known && c.unsure.empty();
            for (const auto& [nu, snaps] : sized) {
                const auto t = known ? jobs::snapshots_time(pipe, runs(), sim, pipe.data_root, snaps, pipe.grid, nu ? double(pipe.plane_points(nu)) : 0)
                                     : std::nullopt;
                known = t.has_value();
                if (!t) break;
                all.seconds += t->seconds, all.rough = all.rough || t->rough, snapshots += snaps.size();
            }
            counts.push_back((several ? sim + ": " : "") + to_compute_text(c));
        }
        if (pipe.planned()) {
            for (const auto& sim : pipe.sims) {
                const auto groups = pipe.adaptive_groups(sim);
                if (groups.empty()) continue;
                std::string s = several ? sim + ": " : "";
                for (size_t i = 0; i < groups.size(); i++) {
                    std::string ns;
                    for (size_t k = 0; k < groups[i].second.size(); k++) ns += (k ? " " : "") + n3(groups[i].second[k]);
                    s += (i ? ", " : "") + ns + " at " + std::to_string(groups[i].first) + "²";
                }
                slices.push_back(s);
            }
        } else if (pipe.slice) {
            const int64_t samples = pipe.nu * pipe.planes * pipe.supersample * pipe.supersample;
            const int64_t nv = samples > 0 ? pipe.plane_points() / samples : 0;            // (a window's follows its shape)
            slices.push_back("hi-res slice " + std::to_string(pipe.nu) + (nv == pipe.nu ? "²" : " × " + std::to_string(nv)) + " pixels");
        }
        std::vector<std::string> parts;                        // (in the order of a Grids job's)
        if (const std::string d = disk_text(job); !d.empty()) parts.push_back(d);
        parts.insert(parts.end(), slices.begin(), slices.end());
        if (known && snapshots) parts.push_back(time_text(all, int64_t(snapshots)));
        parts.insert(parts.end(), counts.begin(), counts.end());
        return joined(parts);
    }
    return "";
}

}  // namespace lamina::app
