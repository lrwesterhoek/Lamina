// The job tabs (job_tabs.h): the left pane, what is on disk, the reactions to a change and the refresh.
#include "job_tabs.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <utility>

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
#include <QScrollBar>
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

#include "../analysis/jobs/jobqueue.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/jobs/launcher_text.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/grids/tng_columns.h"
#include "../analysis/base/util.h"
#include "folders.h"
#include "run_logs.h"
#include "run_panel.h"
#include "setup_dialog.h"
#include "app_style.h"
#include "view_line.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;
using jobs::detail::join;
const char* const kTabNames[5] = {"data", "grids", "custom", "plots", "explore"};

namespace {

QColor check_color(const std::string& level) {
    if (level == "error" || level == "later") return QColor(colours::kWrong);
    if (level == "warning") return QColor(colours::kLookOut);
    if (level == "ok") return QColor(colours::kDone);
    return QColor("gray");
}
const QColor kOkColor(colours::kDone), kMergedColor(colours::kDone), kChunksColor(colours::kLookOut);

std::string n3(int64_t n) { return jobs::detail::snap3(n); }
std::string plural(int64_t n) { return n != 1 ? "s" : ""; }
// the lists filled from the disk (DiskAnswers), those of the Plots tab apart
const std::vector<std::string> kLists = {"sims", "snaps", "slices", "data", "own"}, kPlotLists = {"choices", "cells", "figures", "other"};
// the words of a question to the disk (DiskAnswers)
std::string words(std::initializer_list<std::string> parts) {
    std::string out;
    for (const auto& p : parts) out += p + '\x1f';
    return out;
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
    lv->setSpacing(0);
    tab_bar_ = new QTabBar;
    tab_bar_->setDrawBase(false);
    auto* bar = beside();           // (beside the line over Explore's picture)
    bar->setContentsMargins(sizes::kInside, sizes::kInside, sizes::kInside, 0);
    bar->addWidget(tab_bar_);
    bar->addStretch(1);
    bar->addSpacerItem(new QSpacerItem(0, ViewLine::first_height(fontMetrics())));
    lv->addLayout(bar);
    data_box_ = build_data_panel();        // (its rows' height at this width: the tabs under it take the rest)
    data_room_ = new QWidget;
    auto* top = new QVBoxLayout(data_room_);
    top->addWidget(data_box_);
    lv->addWidget(data_room_);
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
    for (int i = 0; i < tabs_->count(); i++) follow_page(i);
    connect(tab_bar_, &QTabBar::currentChanged, this, [this](int b) { tabs_->setCurrentIndex(page_of_bar(b)); });
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int page) {
        if (page == GRIDS || page == OWN) {
            own_page_ = page == OWN;
            source_->set_value(own_page_ ? "file" : "tng");      // (its on_changed asks for this page: no change)
        }
        const QSignalBlocker block(tab_bar_);
        tab_bar_->setCurrentIndex(bar_of_page(page));
        line_up_top();
    });
    source_->on_changed.push_back([this] { tabs_->setCurrentIndex(source_->value() == "file" ? OWN : GRIDS); });
    lv->addWidget(tabs_, 1);
    // (all pages share one narrow column: long rows and ticks wrap, wrap_row.h)
    wait_timer_ = new QTimer(this);
    wait_timer_->setSingleShot(true);
    wait_timer_->setInterval(200);
    connect(wait_timer_, &QTimer::timeout, this, [this] { checks_wait(true); });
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

QCheckBox* JobTabs::once_only(int job) const {
    if (job == PLOTS) return pl_redraw_;
    return job == GRIDS || job == PIPELINE ? shared_.at("grids").start_over : job == OWN ? shared_.at("custom").start_over : nullptr;
}

void JobTabs::job_taken(const ShownJob& j) {
    if (QCheckBox* tick = once_only(j.job)) tick->setChecked(false);
}

void JobTabs::job_left(const ShownJob& j) {
    const char* key = j.job == PLOTS ? "redraw" : "start_over";
    const json::object was = j.settings();
    const json::value* on = was.if_contains(key);
    ShownJob is = j;
    is.spec = spec, is.pipe = pipe, is.custom = custom, is.plots = plots;
    json::object now = is.settings();
    now[key] = true;
    if (QCheckBox* tick = once_only(j.job); tick && on && *on == json::value(true) && now == was) tick->setChecked(true);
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
    follow_page(EXPLORE);
}

// The box over the tabs ends where the boxes of the page do: left of the page's scroll bar, while that takes room
void JobTabs::line_up_top() {
    const auto* page = qobject_cast<QScrollArea*>(tabs_->currentWidget());
    const QScrollBar* bar = page ? page->verticalScrollBar() : nullptr;
    const bool room = bar && bar->maximum() > bar->minimum() && !bar->style()->styleHint(QStyle::SH_ScrollBar_Transient, nullptr, bar);
    data_room_->layout()->setContentsMargins(sizes::kInside, sizes::kInside, sizes::kInside + (room ? bar->sizeHint().width() : 0),
                                             sizes::kBetween - sizes::kInside);
}
void JobTabs::follow_page(int page) {
    if (const auto* area = qobject_cast<QScrollArea*>(tabs_->widget(page))) connect(area->verticalScrollBar(), &QScrollBar::rangeChanged, this, [this] { line_up_top(); });
    line_up_top();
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
    first_tab_ = !sims_ && (tab == GRIDS || tab == PLOTS);
    if (no_sims_ && tab != OWN && tab != EXPLORE) tab = DATA;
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
    fit_forms(this);
    grow_fields(this);
    snap_list_->addItem("099");                              // (room for eight like it, until the disk has said which there are)
    fit_rows(snap_list_, 8, 8);
    fill_snaps();
    if (!Looks::at_once) checks_wait(true);                  // (nothing to run by until the first checks are there)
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
void JobTabs::look(bool again) {
    if (Looks::at_once) return;
    const int tab = tabs_->currentIndex();
    // (of those a thread is asked again what the tab shows; the rest when its own tab is shown)
    const std::vector<std::string> seen = tab == DATA ? std::vector<std::string>{"sims", "data"} : tab == GRIDS ? std::vector<std::string>{"sims", "snaps", "slices"}
                                          : tab == OWN ? std::vector<std::string>{"sims", "own"} : tab == PLOTS ? std::vector<std::string>{"sims", "snaps"} : std::vector<std::string>{};
    for (const bool plots_tab : {false, true}) {
        auto ask = again && (!plots_tab || tab == PLOTS) ? disk_.questions(plots_tab ? kPlotLists : seen, true) : DiskAnswers::Questions{};
        for (auto& due : disk_.questions(plots_tab ? kPlotLists : kLists, false)) ask.push_back(std::move(due));
        if (ask.empty()) continue;
        // (a redshift that is still to be read from its header may come later, but not into what the Plots tab chooses by it)
        looks_.ask("", [this, ask] {
            const auto told = DiskAnswers::answers(ask);
            return [this, told] { taken(told); };
        }, !plots_tab);
    }
}

namespace {
// a line of text in 'of' that is being written: read when it is finished
QLineEdit* being_written(const QWidget* of) {
    QWidget* w = of->window()->focusWidget();                 // (also while another program is in front)
    auto* e = qobject_cast<QLineEdit*>(w);
    if (const auto* box = qobject_cast<const QComboBox*>(w)) e = box->lineEdit();      // (it has the focus of its field)
    return e && of->isAncestorOf(e) && e->isModified() ? e : nullptr;
}
}  // namespace

KeepTyped::KeepTyped(QComboBox* box, const QString& chosen)
    : box_(box->window()->focusWidget() == box && box->currentText() != chosen ? box : nullptr) {
    if (!box_) return;
    const QLineEdit* e = box_->lineEdit();
    text_ = e->text();
    from_ = e->cursorPosition();
    if (e->hasSelectedText()) {
        const bool before = from_ != e->selectionStart();
        marked_ = int(e->selectedText().size()) * (before ? -1 : 1);
    }
    modified_ = e->isModified();
}

KeepTyped::~KeepTyped() {
    if (!box_) return;
    const QSignalBlocker quiet(box_);
    QLineEdit* e = box_->lineEdit();
    e->setText(text_);
    // (the cursor stands where a selection ends)
    if (marked_) e->setSelection(from_ + marked_, -marked_);
    else e->setCursorPosition(from_);
    e->setModified(modified_);
}

// the disk has answered: the lists that change are filled again, and the job checked once more
void JobTabs::taken(const DiskAnswers::Answers& a) {
    const std::set<std::string> other = disk_.take(a);
    const auto has = [&other](const char* list) { return other.count(list) > 0; };
    const bool was = loading_;
    loading_ = true;
    if (has("sims")) fill_sims();                 // (and all that hangs on the simulation)
    else {
        if (has("snaps")) fill_snaps();
        if (has("slices")) fill_slices();
        if (has("data")) fill_data_table();
        if (has("choices")) fill_plot_choices();
    }
    if (has("other")) other_sim_ = "\x1f";
    const bool ics = d_ics_->isChecked();
    if (has("data") || ics_due_) tick_ics();
    loading_ = was;
    if (first_tab_ && sims_) {
        first_tab_ = false;
        if (no_sims_) set_current_tab(DATA);
    }
    if (other.empty() && ics == d_ics_->isChecked()) return look(false);
    show_root_row();
    if (!being_written(this)) read_widgets();
    refresh();
    if (on_save) on_save();
}

void JobTabs::fill_sims() {
    const bool was = loading_;
    loading_ = true;
    const KeepTyped typed(d_sim_, qs(sim));
    disk_.begin("sims");
    sims_ = disk_.of<lists::Sims>("sims", words({"sims", root_}), [root = root_] { return lists::sims(root); });
    no_sims_ = sims_ && sims_->names.empty();
    if (sims_ && std::exchange(follow_root_, false) && !no_sims_ && !jobs::detail::contains(sims_->names, sim)) sim = sims_->names[0], pipe.sims.clear();
    if (sim.empty() && sims_ && !no_sims_) sim = sims_->names[0];
    // (until the disk has said what is there: the chosen one)
    const std::vector<std::string> sims = sims_ ? sims_->names : sim.empty() ? std::vector<std::string>{} : std::vector<std::string>{sim};
    share_sim();
    sim_combo_->clear();
    for (const auto& s : sims) sim_combo_->addItem(qs(s));
    fill_more_sims();
    d_sim_->clear();
    std::vector<std::string> here = sims, others;             // those on the disk, a line, the rest
    for (const auto& s : jobs::tng_simulations())
        if (!jobs::detail::contains(sims, s)) (sims_ && jobs::detail::contains(sims_->begun, s) ? here : others).push_back(s);
    for (auto* part : {&here, &others}) {
        std::sort(part->begin(), part->end(), sim_less);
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
    const std::vector<std::string> sims = sims_ ? sims_->names : std::vector<std::string>{};
    p_sims_->clear();
    std::vector<std::string> order;
    for (const auto& s : pipe.sims)
        if (s != sim && jobs::detail::contains(sims, s)) order.push_back(s);
    const size_t ticked = order.size();
    for (const auto& s : sims)
        if (s != sim && !jobs::detail::contains(order, s)) order.push_back(s);
    std::stable_sort(order.begin() + long(ticked), order.end(), sim_less);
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
    const auto there = data_known();
    ics_due_ = !there;                       // (as soon as its folder has been looked at)
    if (!there) return;
    const bool was = loading_;
    loading_ = true;
    const bool lacks = !there->whole.ics_converted;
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

void JobTabs::fill_sim_dependent() {
    const bool was = loading_;
    loading_ = true;
    fill_snaps();
    fill_slices();
    fill_plot_choices();
    loading_ = was;
}

void JobTabs::fill_slices() {
    const bool was = loading_;
    loading_ = true;
    disk_.begin("slices");
    slices_ = disk_.of<lists::Slices>("slices", words({"slices", sim, root_}), [sim = sim, root = root_] { return lists::slices(sim, root); });
    const QString before = plane_combo_->currentData().toString();
    plane_combo_->clear();
    plane_combo_->addItem("none", QString(""));
    if (spec.estimator() == "ps") plane_combo_->addItem("New slice", kNewSlice);
    if (slices_)
        for (const auto& [file, text] : *slices_) plane_combo_->addItem(qs(text), qs(file));
    else if (!spec.slice_plane.empty()) plane_combo_->addItem(qs(jobs::detail::name_of(spec.slice_plane)), qs(spec.slice_plane));      // (the chosen one, until then)
    const int made = plane_combo_->findData(kNewSlice), chosen = plane_combo_->findData(spec.smooth() ? before : qs(spec.slice_plane));
    // (Smooth hides the row: its choice comes back with another quality)
    plane_combo_->setCurrentIndex(pipe.slice && made >= 0 ? made : std::max(chosen, 0));
    loading_ = was;
}

// what of its output a snapshot has, and the button that ticks by it
JobTabs::Marked JobTabs::marks() const {
    const int tab = tabs_->currentIndex();
    if (tab != GRIDS && tab != PLOTS) return {"none", [](const std::string&) { return jobs::OnDisk(); }, "—"};     // (no snapshot list)
    if (tab == PLOTS)
        return {words({"plots", plots.method, plots.prefix}),
                [method = plots.method, prefix = plots.prefix](const std::string& sd) { return jobs::plot_grids_on_disk(sd, method, prefix); }, tx::ui("select_with_grids")};
    if (spec.is_stack())
        return {words({"stack", spec.stack_method, std::to_string(spec.grid)}),
                [method = spec.stack_method, grid = spec.grid](const std::string& sd) { return jobs::stack_on_disk(sd, method, grid); }, tx::ui("select_not_run")};
    const std::string prefix = spec.output_prefix.empty() ? "ps_output" : spec.output_prefix;
    return {words({"grids", prefix, spec.estimator()}), [prefix, est = spec.estimator()](const std::string& sd) { return jobs::grids_on_disk(sd, prefix, est); },
            tx::ui("select_not_run")};
}

void JobTabs::fill_snaps() {
    const bool was = loading_;
    loading_ = true;
    snaps_page_ = tabs_->currentIndex() == PLOTS ? PLOTS : GRIDS;
    std::vector<int64_t>& ticks = snaps_page_ == PLOTS ? plots.snapshots : spec.snapshots;
    const std::set<int64_t> wanted(ticks.begin(), ticks.end());
    const Marked mark = marks();
    mark_btn_->setText(qs(mark.button));
    disk_.begin("snaps");
    const auto folder = disk_.of<lists::Snaps>("snaps", words({"snaps", sim, root_}), [sim = sim, root = root_] { return lists::snaps(sim, root); });
    const auto there = disk_.of<lists::Marks>("snaps", words({"marks", sim, root_, mark.question}),
                                              [sim = sim, root = root_, of = mark.of] { return lists::marks(sim, root, of); });
    marked_ = there.has_value();
    const std::vector<jobs::SnapInfo> snaps = folder ? folder->snaps : std::vector<jobs::SnapInfo>{};
    // (the same snapshots: their rows stay, also under the click that ended the typing of a prefix)
    bool same = size_t(snap_list_->count()) == snaps.size();
    for (size_t i = 0; same && i < snaps.size(); i++) same = snap_list_->item(int(i))->data(Qt::UserRole).toLongLong() == snaps[i].n;
    if (!same) snap_list_->clear();
    std::set<int64_t> here;
    for (const auto& s : snaps) {
        const auto of = there ? there->find(s.n) : lists::Marks::const_iterator();
        const jobs::OnDisk d = there && of != there->end() ? of->second : jobs::OnDisk();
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
    listed_ = folder && folder->there;
    if (listed_) {                                           // (one that has gone meanwhile runs no more)
        const auto gone = [&](int64_t n) { return !here.count(n); };
        std::erase_if(ticks, gone);
        if (snaps_page_ == GRIDS) std::erase_if(pipe.snapshots, gone);
    }
    if (folder) fit_rows(snap_list_, 3, 8);                  // (its height stays until the disk has said how many there are)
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
std::optional<lists::Data> JobTabs::data_known() {
    return disk_.of<lists::Data>("data", words({"data", sim, root_}), [sim = sim, root = root_] { return lists::data(sim, root); });
}

void JobTabs::fill_data_table() {
    const bool was = loading_;
    loading_ = true;
    const std::set<int64_t> wanted(data.snapshots.begin(), data.snapshots.end());
    d_table_->setRowCount(0);
    d_target_->setText("");
    for (QLabel* state : {d_snap_state_, d_fields_state_, d_gc_state_, d_tree_state_, d_ics_state_}) state->setText("—");
    disk_.begin("data");
    const auto there = data_known();
    if (there && there->root) {
        const std::string& sp = there->path;
        const auto n_part = jobs::dm_particles(sim);
        std::string size;
        if (n_part && *n_part)
            size = "\n" + std::to_string(int64_t(std::llround(std::cbrt(double(*n_part))))) + "³ particles, " +
                   gb::disk(double(*n_part) * jobs::kMergedBytesPerParticle) + " per snapshot";
        std::string where = sp;
        const std::string r = jobs::detail::expanded(root_);
        // Path.relative_to: the path below the root, else the whole path
        if (sp.size() > r.size() && sp.compare(0, r.size(), r) == 0 && (r.back() == '/' || sp[r.size()] == '/'))
            where = sp.substr(r.size() + (r.back() == '/' ? 0 : 1));
        else if (sp == r)
            where = ".";
        d_target_->setText(qs(where + (!there->there ? "  (new folder)" : "") + size));
        d_target_->setToolTip(n_part && *n_part
                                  ? qs(sp + "\n~" + gb::disk(double(*n_part) * jobs::kRawBytesPerParticle) +
                                       " to download, " + gb::disk(double(*n_part) * jobs::kMergedBytesPerParticle) +
                                       " merged, per snapshot")
                                  : qs(sp));
        std::map<int64_t, const lists::Data::Row*> of;        // (nullptr: nothing of it on the disk)
        for (const int64_t n : wanted) of[n] = nullptr;
        for (const auto& row : there->rows) of[row.n] = &row;
        int64_t merged = 0, gc_merged = 0, fields = 0;
        const bool tng = sim.rfind("TNG", 0) == 0;           // (the ladder of snapshots and redshifts is TNG's)
        for (const auto& at : of) {
            const int64_t n = at.first;
            const jobs::SnapshotState st = at.second ? at.second->state : jobs::SnapshotState();
            if (!tng && !wanted.count(n) && !st.merged && !st.chunks && !st.gc_merged && !st.gc_chunks) continue;
            merged += st.merged, gc_merged += st.gc_merged, fields += at.second && at.second->fields;
            std::optional<double> z;
            for (const auto& [k, v] : jobs::snapshot_ladder())
                if (tng && k == n) z = v;
            if (!z && at.second) z = at.second->z;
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
            cells[1]->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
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
        const jobs::SimState& w = there->whole;
        const auto count = [](int64_t n) { return n ? qs(std::to_string(n) + " merged") : QString("—"); };
        d_snap_state_->setText(count(merged));
        if (fields) d_fields_state_->setText(qs(std::to_string(fields) + " there"));
        d_gc_state_->setText(count(gc_merged));
        d_tree_state_->setText(qs(state_text(w.tree_chunks, w.tree_merged)));
        d_ics_state_->setText(w.ics_converted ? "merged" : w.ics_raw ? "not merged"
                              : n_part && *n_part ? qs("≈ " + gb::disk(double(*n_part) * jobs::kIcsBytesPerParticle)) : "—");
    }
    // every row at once (at least 4): the page scrolls, not a table inside it (not known yet: its height stays)
    const int rows = std::max(4, d_table_->rowCount());
    if (there)
        d_table_->setFixedHeight(rows * d_table_->verticalHeader()->defaultSectionSize() + d_table_->horizontalHeader()->sizeHint().height() +
                                 2 * d_table_->frameWidth() + 2);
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
    follow_root_ = true;
    fill_sims();
    tick_ics();
    show_root_row();
    if (on_root_changed) on_root_changed();
    changed();
}

void JobTabs::tab_changed(int i) {
    if (i != EXPLORE) panel_tab_ = i;
    first_tab_ = false;
    fill_snaps();
    tab_view(i);
    look(true);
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
    data_room_->setVisible(shown || tab != EXPLORE);     // (its only row)
}

void JobTabs::own_file_changed() {
    const std::string f = ss(o_file_->text().trimmed());
    if (f.empty() || f == own_last_file_ || (f == own_asked_ && looks_.asked("own file"))) return;
    own_asked_ = f;
    looks_.ask("own file", [this, f, before = own_last_file_, root = data_root_text()] {
        return [this, f, t = lists::own_file(f, before, root)] {
            if (ss(o_file_->text().trimmed()) != f) return;            // (another one was chosen meanwhile)
            if (t.tells.unread) {                    // (asked again at the next click)
                if (status_message) status_message("Cannot read " + jobs::detail::name_of(f));
                return;
            }
            own_last_file_ = f;
            read_widgets();
            t.into(custom);
            const bool was = loading_;
            loading_ = true;
            o_type_->setCurrentIndex(std::max(o_type_->findData(qlonglong(custom.input_type)), 0));
            o_dim_->setCurrentIndex(std::max(o_dim_->findData(int(custom.dim_)), 0));
            (custom.lagrangian == "separate" ? o_lag_sep_ : o_lag_file_)->setChecked(true);
            if (const QString out = qs(custom.output_dir); out != o_outdir_->text().trimmed()) o_outdir_->setText(out);
            loading_ = was;
            changed();
        };
    });
    if (Looks::at_once) return;
    read_widgets();
    refresh();
}

// A file of one's own inside the data folder's layout (<simulation>/snapdir_NNN/...) of a simulation listed there: the
// note says which, and its button runs it as that simulation's snapshot (stacks and hi-res slices then apply).
void JobTabs::detect_tng_file() {
    const std::string f = ss(o_file_->text().trimmed());
    disk_.begin("own");
    own_tng_snap_.reset();
    if (!f.empty() && !root_.empty())
        own_tng_snap_ = disk_.of<lists::OwnTng>("own", words({"own", f, root_}), [f, root = root_] { return lists::tng_of(f, root); }).value_or(std::nullopt);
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
    list_again();
    fetch([this, name, root = data_root_text()]() -> Looks::Then {
        const auto snaps = jobs::snapshots(jobs::sim_dir(name, root), {}, "", "ps");
        return [this, name, snaps] {
            if (snaps.empty()) return;
            choose_sim(name);
            spec.snapshots = plots.snapshots = {snaps.back().n};
            fill_snaps();
            set_current_tab(GRIDS);
            changed();
        };
    });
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

// something else is on the disk now
void JobTabs::list_again() {
    if (Looks::at_once) return fill_sims();
    for (const auto* lists : {&kLists, &kPlotLists}) {
        // (the lists of the other tabs too: they are filled when their tab is shown)
        const auto ask = disk_.questions(*lists, true);
        looks_.ask("", [this, ask] {
            const auto told = DiskAnswers::answers(ask);
            return [this, told] { taken(told); };
        }, lists == &kLists);
    }
}

void JobTabs::after_job(const std::string& job_kind) {
    ics_due_ = ics_due_ || job_kind == "data" || job_kind == "quijote";
    list_again();
    if (Looks::at_once && ics_due_) tick_ics();
}

void JobTabs::banner_action(const std::string& job_kind, const std::string& action) {
    static const std::map<std::string, int> kTabOfKind = {
        {"data", DATA}, {"quijote", DATA}, {"grids", GRIDS}, {"custom", OWN}, {"pipeline", GRIDS}, {"plots", PLOTS}};
    const auto it = kTabOfKind.find(job_kind);
    const int tab = it == kTabOfKind.end() ? GRIDS : it->second;
    const bool run_tab = tab == GRIDS || tab == OWN;
    if (action == "check_memory") {
        set_current_tab(run_tab ? tab : GRIDS);
        check_memory();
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
    if (QLineEdit* e = being_written(this); e && e != d_sim_->lineEdit()) e->setModified(false);      // (it is read)
    const bool again = !listed_ && !looks_.asked("");        // (on a disk that came back?)
    if (again) list_again();
    if (again && listed_) tick_ics();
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
    d["tables"] = s.tables;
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
    if (!slices_ && looks_.asked("")) return fetch([this, target] { return [this, target] { apply_preset(target); }; });       // (which of them is the largest)
    read_widgets();
    const std::vector<std::string> planes = target == "grids" ? slice_files() : std::vector<std::string>{};
    json::object d = preset_dict(target);
    // (what a built-in preset switched on and this one does not name goes back to what it was, unless one changed it since)
    json::object before;
    for (const char* key : {"tables", "keep_tess", "estimator", "output"}) {
        if (!d.contains(key)) continue;
        const bool as_set = p.before.contains(key) && d[key] == p.by[key];
        if (found->settings.contains(key)) {
            if (tx::is_builtin(name)) before[key] = as_set ? p.before[key] : d[key];
        } else if (as_set)
            d[key] = p.before[key];
    }
    p.before = std::move(before);
    const auto changed_keys = tx::apply_preset(d, found->settings, planes);
    take_preset_dict(target, std::move(d));
    const json::value* sl = found->settings.if_contains("slice_plane");
    if (target == "grids" && sl && sl->is_string() && sl->as_string() == "largest" && planes.empty())
        p.about->setText(qs(found->about + " (none yet)"));
    load_into_widgets();
    p.by = preset_dict(target);
    changed();
    if (status_message)
        status_message("Preset '" + name + "': " + std::to_string(changed_keys.size()) + " setting" +
                       plural(int64_t(changed_keys.size())) + " changed");
}

void JobTabs::leave_preset(const std::string& target) {
    PresetWidgets& p = presets_.at(target);
    const std::string name = ss(p.combo->currentData().toString());
    const auto chosen = name.empty() ? std::nullopt : tx::preset(name, user_presets);
    if (!chosen || !slices_) return;
    json::object d = preset_dict(target);
    if (tx::apply_preset(d, chosen->settings, target == "grids" ? slice_files() : std::vector<std::string>{}).empty()) return;
    p.combo->setCurrentIndex(0);                 // (no 'activated': nothing is applied)
    p.del->setEnabled(false);
    p.about->hide();
}

std::vector<std::string> JobTabs::slice_files() const {
    std::vector<std::string> out;
    if (slices_)
        for (const auto& s : *slices_) out.push_back(s.first);
    return out;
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
    // the snapshot: what the file itself says needs no row, unless the job says otherwise (as far as it has been read)
    if (own_told_ == c.input_file) {
        const jobs::FileTells& tells = checked_.tells;
        o_snap_form_->setRowVisible(o_type_, tells.input_type != std::optional<int64_t>(c.input_type));
        o_snap_form_->setRowVisible(o_dim_, tells.dim != std::optional<int>(c.dim()));
        o_box_size_->setText(checked_.box_mpc > 0 ? qs("box " + jobs::mpc_text(checked_.box_mpc)) : QString());
    }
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
    f->setRowVisible(w.tables_box, grids);
    for (size_t i = 0; i < w.tables.size(); i++) {
        const std::string& t = w.tables[i].first;
        const std::string none = !three ? "Needs a 3D grid" : !whole ? "Needs the whole periodic box"
                                 : t == "fold_class" && !ps ? "Standard DTFE has no streams"
                                 : t == explore::needs::kFates && own ? "Needs the snapshots of a simulation" : "";
        w.tables[i].second->setEnabled(none.empty());
        w.tables[i].second->setProperty("tip", qs(none.empty() ? explore::needs::tables()[i].about : none));      // (sync_sizes writes it)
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
        if (const auto n = std::count_if(sh.tables.begin(), sh.tables.end(), [](const auto& t) { return t.second->isChecked() && t.second->isEnabled(); }); n)
            parts.push_back(std::to_string(n) + " table" + plural(int64_t(n)) + " for Explore");
        if (s.own_precision() == std::optional<std::string>("double")) parts.push_back("Precision: double");
    }
    if (const std::string set = jobs::advanced_text(s); !set.empty()) parts.push_back(set);
    if (tab == "custom" && !custom.extra_args.empty()) parts.push_back("extra options");
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) out += (i ? " · " : "") + parts[i];
    return out;
}

// ================================================================ refresh
RunRecords JobTabs::runs() {
    constexpr double kHalfMinute = 30;
    const std::string root = root_;
    const std::vector<std::string> dirs = custom_output_dirs ? custom_output_dirs() : std::vector<std::string>{};
    if (Looks::at_once) return RunLogs::read(root, dirs, kHalfMinute);
    const RunRecords last = RunLogs::last(root, dirs);
    if (RunLogs::age(root, dirs) > kHalfMinute && run_looks_.idle())
        run_looks_.ask("", [this, root, dirs, last] {
            const bool other = RunLogs::differ(last, RunLogs::read(root, dirs, kHalfMinute));
            return [this, other] {
                if (other) refresh();
            };
        });
    return last;
}

ShownJob JobTabs::shown() {
    ShownJob j;
    j.job = shown_job(), j.root = root_;
    j.spec = spec, j.pipe = pipe, j.plots = plots, j.data = data, j.custom = custom;
    j.mem_results = mem_results;
    j.plans = plans_made();
    j.runs = runs();
    j.panel = panel_ != nullptr, j.running = panel_ && panel_->running();
    if (!custom.input_file.empty() && custom.input_file != own_last_file_) j.own_before = own_last_file_;
    return j;
}

ShownJob JobTabs::take(bool dry) {
    if (tabs_->currentIndex() == OWN) own_file_changed();
    if (const std::string typed = ss(d_sim_->currentText().trimmed()); tabs_->currentIndex() == DATA && typed != sim) choose_sim(typed);
    dry_run_ = dry;
    read_widgets();
    ShownJob j = shown();
    dry_run_ = false;
    if (dry) read_widgets();
    return j;
}

void JobTabs::as_of_now(ShownJob& j) {
    j.plans = plans_made();
    j.runs = runs();
    j.running = panel_ && panel_->running();
    if (j.job == PLOTS) j.plots.coming = coming();
}

void JobTabs::fetch(Looks::Look look) {
    fetching_++;
    if (!Looks::at_once) checks_wait(true);
    looks_.ask("", [this, look = std::move(look)]() -> Looks::Then {
        Looks::Then then;
        try {
            then = look();
        } catch (const std::exception&) {          // (a folder that went while it was read)
        }
        return [this, then] {
            fetching_--;
            if (then) then();
            if (!Looks::at_once) refresh();
        };
    });
}

void JobTabs::refresh() {
    const int tab = tabs_->currentIndex();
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
        w->setEnabled((tab == GRIDS || tab == PLOTS) && no_snaps.isEmpty() && (w != mark_btn_ || marked_));
    snap_list_->setToolTip(no_snaps);
    look(false);
    if (!panel_) return;
    panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running() || checking());
    if (tab == EXPLORE) {
        dry_ready_[0] = dry_ready_[1] = false;
        looks_.drop("check");
        wait_timer_->stop();
        if (on_refreshed) on_refreshed();
        return;
    }
    if (panel_->running() || fetching_) panel_->run_button()->setEnabled(false);
    ask_checks(false);
}

void JobTabs::ask_checks(bool by_poll) {
    if (by_poll && looks_.asked("check")) return;
    if (!by_poll && !Looks::at_once && !wait_timer_->isActive()) wait_timer_->start();
    looks_.ask("check", [this, by_poll, job = std::make_shared<const ShownJob>(shown())] {
        const auto c = std::make_shared<const ShownJob::Checked>(ShownJob(*job).check());      // (a copy: it keeps what it counts)
        return [this, by_poll, c, file = job->custom.input_file] {
            if (by_poll && levels(c->memory) == memory_levels_) return plan_soon(c->to_plan, c->room);
            checked_ = *c;
            own_told_ = file;
            show_checks();
        };
    });
}

std::vector<std::string> JobTabs::levels(const jobs::Problems& lines) {
    std::vector<std::string> out;
    for (const auto& l : lines) out.push_back(l.first);
    return out;
}

// (the checks of an earlier moment stay for as long as the eye takes to see them go: grey after that, and nothing to run by them)
void JobTabs::checks_wait(bool wait) {
    wait_timer_->stop();
    if (!panel_) return;
    for (QWidget* w : std::initializer_list<QWidget*>{panel_->checks(), panel_->estimate(), panel_->command_view()}) w->setEnabled(!wait);
    if (!wait) return;
    dry_ready_[0] = dry_ready_[1] = false;
    for (QWidget* w : std::initializer_list<QWidget*>{panel_->run_button(), panel_->queue_button(), panel_->memory_button(), panel_->copy_button(), panel_->export_button()})
        w->setEnabled(false);
    if (on_refreshed) on_refreshed();
}

void JobTabs::show_checks() {
    const int tab = tabs_->currentIndex();
    if (!panel_ || tab == EXPLORE || fetching_) return;
    checks_wait(false);
    if (tab == OWN) sync_own_page();
    for (const char* t : {"grids", "custom"}) sync_sizes(t);
    const std::vector<jobs::Step>& steps = checked_.steps;
    dry_ready_[0] = !panel_->running() && !checking() && checked_.clear;
    dry_ready_[1] = checked_.clear_queue;
    const size_t n = steps.size();
    panel_->command_title()->setText(n <= 1 ? QString("Command") : QString("Commands (%1)").arg(n));
    if (const QString text = !steps.empty() ? qs(jobs::script_text(steps)) : tab == OWN ? QString("(choose a snapshot file)") : QString("(choose a simulation)");
        text != panel_->command_view()->toPlainText())
        panel_->command_view()->setPlainText(text);
    for (QPushButton* b : {panel_->copy_button(), panel_->export_button()}) b->setEnabled(!steps.empty());
    const bool blocked = std::any_of(checked_.problems.begin(), checked_.problems.end(), jobs::stops);
    const bool queue_blocked = std::any_of(checked_.problems.begin(), checked_.problems.end(), jobs::stops_queue);
    jobs::Problems lines = checked_.problems;
    lines.insert(lines.end(), checked_.memory.begin(), checked_.memory.end());
    memory_levels_ = levels(checked_.memory);
    const bool prefix_row = !shared_.at(tab == OWN ? "custom" : "grids").prefix->isHidden();
    panel_->checks()->clear();
    for (const auto& [level, msg] : lines) {
        const QString text = qs(jobqueue::check_icon(level) + msg);
        auto link = check_link(text);
        if (link && link->to == "prefix" && !prefix_row) link.reset();
        panel_->checks()->add(text, check_color(level), link);
    }
    if (std::none_of(lines.begin(), lines.end(), [](auto& l) { return jobs::stops(l) || l.first == "warning"; })) {
        panel_->checks()->add(QString::fromUtf8("✔  Ready to run"), kOkColor);
    }
    panel_->estimate()->setText(qs(checked_.estimate));
    panel_->run_button()->setEnabled(!panel_->running() && !blocked && !checking());
    panel_->queue_button()->setEnabled(!queue_blocked);
    panel_->memory_button()->setVisible((tab == GRIDS || tab == OWN) && !(tab == GRIDS && spec.is_stack()));
    panel_->memory_button()->setEnabled(checked_.checkable && !panel_->running() && !checking());
    panel_->memory_button()->setToolTip(checking() ? "Running: Stop ends it" : "Predicts each snapshot's memory without running it");
    panel_->stop_button()->setEnabled(panel_->running() || panel_->queue_running() || checking());
    plan_soon(checked_.to_plan, checked_.room);
    if (on_refreshed) on_refreshed();
}

}  // namespace lamina::app
