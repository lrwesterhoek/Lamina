// The Explore tab's outputs: the search for them, the menus of simulation, redshift and output, the files opened by hand.
#include "explore_tab.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <QApplication>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QMenu>
#include <QMetaObject>
#include <QPointer>
#include <QSpinBox>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QToolButton>
#include <QVariant>
#include <QWidget>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/base/json_get.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/runs/runlog.h"
#include "../analysis/base/util.h"
#include "../analysis/explore/whole_loads.h"
#include "app_style.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_colour_bar.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_marks_ui.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_runs.h"
#include "explore_save.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_voids_ui.h"
#include "explore_zoom_steps.h"
#include "explore_zoom_ui.h"
#include "figure_draw.h"
#include "looks.h"
#include "off_window.h"
#include "quiet_work.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

void OutputMenus::build(QVBoxLayout* col) {
    auto* og = new QGroupBox("Output");
    auto* of = new FormLayout(og);
    sim_ = new QComboBox;
    sim_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    sim_->setMinimumContentsLength(16);
    auto* search = new QToolButton;
    search->setText(QString::fromUtf8("↻"));
    search->setToolTip("Refresh");
    QObject::connect(search, &QToolButton::clicked, &c_, [this] { refresh(); });
    auto* open = new QToolButton;                 // (any output's grid file; here a folder too)
    open->setObjectName("open_output");
    open->setText(QString::fromUtf8("…"));
    open->setToolTip("Open an output that is not listed");
    open->setPopupMode(QToolButton::InstantPopup);
    auto* om = new QMenu(open);
    QObject::connect(om->addAction(QString::fromUtf8("Open grid file…")), &QAction::triggered, &c_, [this] { open_dialog(false); });
    QObject::connect(om->addAction(QString::fromUtf8("Open folder…")), &QAction::triggered, &c_, [this] { open_dialog(true); });
    open->setMenu(om);
    auto* srow = beside();
    srow->addWidget(sim_, 1);
    srow->addWidget(search);
    srow->addWidget(open);
    of->addRow("Simulation", srow);
    snap_ = new QComboBox;
    snap_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    snap_->setMinimumContentsLength(16);
    of->addRow("Redshift", snap_);
    prefix_ = new QComboBox;
    of->addRow("Output", prefix_);
    of->setRowVisible(prefix_, false);
    info_ = new QLabel;
    info_->setWordWrap(true);
    info_->setStyleSheet("color: gray");
    auto* all = new QPushButton(QString::fromUtf8("All runs…"));
    all->setObjectName("all_runs");
    QObject::connect(all, &QPushButton::clicked, &c_, [this] {
        if (on_all_runs) on_all_runs();
    });
    auto* irow = new WrapRow;
    irow->addWidget(info_, 1);
    irow->join();
    irow->addWidget(all);
    of->addRow(irow);
    col->addWidget(og);
    QObject::connect(sim_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this] {
        if (!c_.building_) rebuild_snaps();
    });
    QObject::connect(snap_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this](int i) {
        if (i >= 0 && !c_.building_) snap_step_ = i < snap_at_ ? -1 : 1;
        if (i >= 0) snap_at_ = i;
        if (!c_.building_) rebuild_prefixes();
    });
    QObject::connect(prefix_, qOverload<int>(&QComboBox::currentIndexChanged), &c_, [this] {
        if (c_.building_) return;
        const std::string root = ss(prefix_->currentData().toString());
        for (const auto& [t, o] : list_)
            if (o->root == root) {
                pref_prefix_ = o->prefix;
                c_.show_output(o);
            }
    });
}

void OutputMenus::refresh_if_vanished() {
    // (the outputs opened by hand too: a rescan reads them from their files again, and drops one that has gone)
    std::vector<std::string> files;
    for (const auto& [t, o] : list_)
        if (o && !o->files.empty()) files.push_back(o->files.front().path);
    if (files.empty()) return;
    vanish_checks_++;
    off_window(&c_, [files = std::move(files)] {
        return std::any_of(files.begin(), files.end(), [](const std::string& f) {
            std::error_code ec;
            return !std::filesystem::is_regular_file(f, ec);
        });
    }, [](ExploreControls& x, bool gone) {
        x.outputs_->vanish_checks_--;
        if (gone) x.outputs_->refresh();
    });
}

void OutputMenus::list_outputs(double since) {
    if (!c_.current_) {
        if (c_.isVisible()) refresh();
        return;
    }
    Search s;
    s.since = since;
    look_for(std::move(s));
}

void OutputMenus::refresh(const std::string& select) {
    Search s;
    s.select = select;
    s.again = true;
    look_for(std::move(s));
}

void OutputMenus::open_state(const json::object& d) {
    remember_opened(d);
    c_.grid_->sync_rows();
    if (!d.empty()) c_.restore_state(d);         // (no output yet: what is kept for every output; the rest comes with its output)
    refresh();
}

namespace {

using Outputs = std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>;

bool lists(const Outputs& outputs, const std::string& root) {
    return std::any_of(outputs.begin(), outputs.end(), [&](const auto& p) { return p.second->root == root; });
}

// the outputs opened by hand ('only' these of them) stay listed, read from their files again: but for one that the
// search has found where it is, and one whose grids have gone
void add_opened(Outputs& found, const std::set<std::string>& opened, const std::set<std::string>* only = nullptr) {
    for (const auto& root : opened) {
        if ((only && !only->count(root)) || lists(found, root)) continue;
        try {
            if (auto o = ex::opened_output(root); *o) found.emplace_back(o->title, o);
        } catch (const std::exception&) {
        }
    }
}

}  // namespace

// the output that is to be on screen after the search: the one asked for, but for another that was chosen meanwhile
std::string OutputMenus::wanted(const json::object& state) const {
    return !search_.select.empty() && c_.current_ == search_.shown ? search_.select : jget::str(state, "root");
}

void OutputMenus::look_for(Search s) {
    if (listed_ != listing_ && s.looks == 0 && c_.current_ == search_.shown) {       // (what the search still going was for, this one does)
        if (s.select.empty()) s.select = search_.select;
        s.again |= search_.again;
        s.since = std::min(s.since, search_.since);
    }
    s.shown = c_.current_;
    search_ = std::move(s);
    const json::object before = c_.state();
    if (!c_.current_) remember_opened(before);       // (their disk was away)
    // what is to be shown and is not on screen is found first, in its own folder: with what its state shows beside it
    std::set<std::string> first;
    if (const std::string want = wanted(before); !want.empty() && (!c_.current_ || c_.current_->root != want)) {
        first.insert(want);
        if (!c_.current_) {
            first.insert({jget::str(before, "root"), jget::str(before, "compare")});
            if (const json::value* rows = before.if_contains("grid_rows"); rows && rows->is_array())
                for (const auto& r : rows->as_array())
                    if (r.is_object()) first.insert(jget::str(r.as_object(), "root"));
        }
        first.erase("");
    }
    const int gen = ++listing_;
    if (list_.empty())
        QTimer::singleShot(300, &c_, [this, gen] {
            if (listed_ < gen && list_.empty()) c_.view_->canvas->clear("Looking for grids…");
        });
    if (look_stop_) *look_stop_ = true;
    look_stop_ = std::make_shared<std::atomic<bool>>(false);
    QPointer<ExploreControls> self(&c_);
    std::thread([self, gen, first = std::move(first), opened = opened_, stop = look_stop_, root = c_.data_root_ ? c_.data_root_() : std::string(),
                 dirs = custom_dirs_ ? custom_dirs_() : std::vector<std::string>{}] {
        const lamina::CancelScope scope(stop.get());
        const auto post = [&](std::function<void(ExploreControls&)> then) {
            QMetaObject::invokeMethod(qApp, [self, gen, then = std::move(then)] {
                if (self && gen == self->outputs_->listing_) then(*self);
            }, Qt::QueuedConnection);
        };
        const auto learn = [](const OutputList& found) {
            for (const auto& p : found) {
                lamina::stop_if_cancelled();
                p.second->learn();
            }
        };
        auto found = std::make_shared<OutputList>();
        std::vector<std::function<void()>> missing;      // the reads of headers that are not remembered yet
        std::string error;
        try {
            const lamina::RememberedOnly known;
            if (!first.empty()) {
                auto some = std::make_shared<OutputList>(ex::find_outputs(root, dirs, first));
                add_opened(*some, opened, &first);
                learn(*some);
                if (!known.missed() && !some->empty()) {
                    auto menus = std::make_shared<std::map<std::string, std::shared_ptr<const StackMenu::HiresMenu>>>();
                    for (const auto& p : *some) (*menus)[p.second->root] = StackMenu::HiresMenu::of(*p.second, root);
                    post([some, menus](ExploreControls& x) {
                        for (const auto& m : *menus) x.stacks_->known(m.first, m.second, true);
                        x.outputs_->take_first(std::move(*some));
                    });
                }
            }
            *found = ex::find_outputs(root, dirs);
            add_opened(*found, opened);
            learn(*found);
            missing = known.missed_reads();
        } catch (const lamina::Cancelled&) {
            return;
        } catch (const std::exception& e) {
            error = e.what();
        }
        post([=](ExploreControls& x) {
            if (!missing.empty() && x.outputs_->search_.looks < 4) return x.outputs_->read_headers(missing);
            std::string why = error;
            if (!missing.empty()) {              // (never remembered, or changing: all of it here, where they can be read)
                try {
                    *found = ex::find_outputs(root, dirs);
                    add_opened(*found, opened);
                } catch (const std::exception& e) {
                    why = e.what();
                }
            }
            if (!why.empty()) {
                found->clear();
                if (x.status) x.status("Outputs not listed: " + why);
            }
            // (one opened by hand since the search began: as it was read then)
            for (const auto& p : x.outputs_->list_)
                if (x.outputs_->opened_.count(p.second->root) && !opened.count(p.second->root) && !lists(*found, p.second->root)) found->push_back(p);
            x.outputs_->listed_ = gen;
            const auto as_before = [](const auto& a, const auto& b) { return ex::same_output(*a.second, *b.second); };
            const OutputList& before = x.outputs_->list_;
            const bool part = std::exchange(x.outputs_->partial_, false),
                       others = x.current_ && !std::equal(found->begin(), found->end(), before.begin(), before.end(), as_before);
            x.outputs_->take_list(std::move(*found));
            if (part || others) x.presets_->presets_listed();       // (what they lack may be there now: a second snapshot of the run)
            x.outputs_->learn_files(0);
        });
    }).detach();
}

// the headers the search is missing, one at a time between other events; then it is made again
void OutputMenus::read_headers(std::vector<std::function<void()>> of) {
    if (of.empty()) {
        Search again = search_;
        again.looks++;
        const auto shown = search_.shown;
        look_for(std::move(again));
        search_.shown = shown;
        return;
    }
    try {
        of.back()();
    } catch (const std::exception&) {             // (not readable now: the output is listed without it)
    }
    of.pop_back();
    QTimer::singleShot(0, &c_, [this, gen = listing_, of = std::move(of)]() mutable {
        if (gen == listing_) read_headers(std::move(of));
    });
}

void OutputMenus::learn_files(int round) {
    if (round == 0) learning_++;
    std::vector<std::shared_ptr<const ex::OutputSet>> all = near_outputs();
    for (const auto& p : list_) all.push_back(p.second);
    const std::string root = c_.data_root_ ? c_.data_root_() : std::string();
    QuietWork::app().want("files", {{std::to_string(learning_) + "|" + std::to_string(round),
                                     [self = QPointer<ExploreControls>(&c_), gen = listing_, pass = learning_, round, all = std::move(all), data = root,
                                      ics = c_.server_->ics_finder(), roots = ex::ic_search_roots(root)](const std::atomic<bool>& stop) {
        const lamina::RememberedOnly known;
        const lamina::OneLook once;
        auto menus = std::make_shared<std::map<std::string, std::shared_ptr<const StackMenu::HiresMenu>>>();
        for (const auto& o : all) {
            if (stop) return;
            if (round == 0 && !menus->count(o->root)) (*menus)[o->root] = StackMenu::HiresMenu::of(*o, data);
            const std::string chosen = ics(*o);
            ex::presets::look(*o, chosen, roots);
            ex::learn_grids(*o);
            o->learn_headers();
            ex::dark_particles(ex::needs::start_of(*o, {chosen, roots, {}}).snapshot);
        }
        QMetaObject::invokeMethod(qApp, [self, gen, pass, round, menus, of = known.missed_reads()]() mutable {
            if (!self || gen != self->outputs_->listing_ || pass != self->outputs_->learning_) return;
            for (const auto& [root, menu] : *menus)
                self->stacks_->known(root, menu, false);
            self->outputs_->learn_next(std::move(of), round);
        }, Qt::QueuedConnection);
    }}});
}

void OutputMenus::learn_next(std::vector<std::function<void()>> of, int round) {
    if (of.empty()) return;
    try {
        of.back()();
    } catch (const std::exception&) {             // (not readable now: asked again at the click)
    }
    of.pop_back();
    if (of.empty() && round >= 4) return;
    QTimer::singleShot(20, &c_, [this, gen = listing_, pass = learning_, round, of = std::move(of)]() mutable {
        if (gen != listing_ || pass != learning_) return;
        if (of.empty()) learn_files(round + 1);
        else learn_next(std::move(of), round);
    });
}

void OutputMenus::take_first(OutputList some) {
    const json::object before = c_.state();
    const std::string want = wanted(before);
    if ((c_.current_ && c_.current_->root == want) || !lists(some, want)) return;
    partial_ = partial_ || list_.empty();       // (until the whole list is there)
    for (const auto& p : some)
        if (!lists(list_, p.second->root)) list_.push_back(p);
    show_listed(want, before);
}

void OutputMenus::take_list(OutputList found) {
    const json::object before = c_.state();
    const std::string want = wanted(before);
    const bool again = search_.again && c_.current_ == search_.shown;       // (else it was found and shown meanwhile)
    list_ = std::move(found);
    const auto listed = [this](const std::string& root) {
        return std::find_if(list_.begin(), list_.end(), [&](const auto& p) { return p.second->root == root; });
    };
    std::erase_if(opened_, [&](const std::string& root) {                // (gone, or found where it is)
        const auto it = listed(root);
        return it == list_.end() || it->second->group != ex::kGroupOpened;
    });
    const auto it = listed(want);
    if (c_.current_ && c_.current_->root == want && it != list_.end() && !again && ex::same_output(*it->second, *c_.current_) &&
        ex::output_date(*it->second) < search_.since) {
        it->second = c_.current_;                    // what is on screen stays
        std::set<std::string> beside{ss(c_.compare_->currentData().toString())};       // the other outputs on screen
        if (c_.grid_->shown())
            for (const auto& r : c_.grid_->rows()) beside.insert(std::string(r.at("root").as_string()));
        const bool other = std::any_of(list_.begin(), list_.end(), [&](const auto& p) {
            return p.second->root != want && beside.count(p.second->root) && ex::output_date(*p.second) >= search_.since;
        });
        menus_again();
        if (other) c_.render();                      // (one that was made again: its new values)
        return;
    }
    if (!list_.empty()) return show_listed(want, before);
    if (c_.grid_->shown()) c_.grid_->leave();
    rebuild_sims();
    c_.grid_->sync_rows();
    rebuild_snaps();
    if (c_.v3d_->shown()) c_.v3d_->show(false);
    // (it is remembered with the rest, for when they are back; not a zoom's, which leaves what was set before it)
    const bool over = c_.presets_->preset_now() && !before.at("preset").is_object();
    c_.presets_->end_preset(false);
    c_.presets_->preset_forget_waits();
    c_.drawn_serial_ = ++c_.serial_;                    // (a map still being made is not shown)
    c_.provisional_ = false;
    c_.previews_->preview_gone();
    c_.view_->busy->hide();
    c_.view_->readout->setText(" ");
    c_.shown_.reset();
    c_.current_.reset();
    unshown_ = before;
    if (over) c_.restore_state(before);
    c_.presets_->list_presets();
    info_->clear();
    c_.view_->title->setText("<b>Explore</b>");
    c_.view_->canvas->clear("No grids yet: run a Grids job, or the demo in Settings");
    c_.view_->colorbar->clear();
    c_.zoom_->clear_steps();
    c_.zoom_->show(nullptr);
    c_.steps_->sync_line();
}

// the menus of the outputs listed, with 'want' on screen: the simulation shown last where it is not there, else the first.
// Where nothing was on screen (Explore opens, a disk is there again) the output of 'before' comes back as it was, in one map
void OutputMenus::show_listed(const std::string& want, const json::object& before) {
    const lamina::OneLook once;
    const std::string was = jget::str(before, "root");
    const bool back = !c_.current_ && !was.empty();
    // (the figure grid stays while the map's output is there; else the map, or the empty state)
    if (c_.grid_->shown() && (!lists(list_, was) || want != was)) c_.grid_->leave();
    rebuild_sims();
    c_.grid_->sync_rows();
    c_.held_ += back;
    unshown_.clear();
    const bool there = back && select_root(was);
    if (there) c_.restore_state(before);
    if (!(back && c_.current_ && c_.current_->root == want) && (want.empty() || !select_root(want))) rebuild_snaps();
    const json::value* on = before.if_contains("preset");         // (one of an output that has gone: the rest as it was before it)
    if (back && !there && c_.current_ && on && on->is_object()) c_.restore_state(before);
    c_.held_ -= back;
    if (!c_.held_ && std::exchange(c_.held_asked_, false)) c_.render();
}

namespace {

std::string group_of(const ex::OutputSet& o) { return ex::output_group(o); }

bool by_run(const std::string& grp) { return grp == ex::kGroupCustom || grp == ex::kGroupOpened; }

}  // namespace

std::string redshift_piece(const ex::OutputSet& o) {
    return o.redshift ? " · " + save::at_redshift(*o.redshift) : "";
}

std::vector<std::shared_ptr<const ex::OutputSet>> OutputMenus::output_list() const {
    std::vector<std::shared_ptr<const ex::OutputSet>> all;
    for (const auto& [t, o] : list_) all.push_back(o);
    return all;
}

void OutputMenus::rebuild_sims() {
    c_.building_ = true;
    const std::string keep = ss(sim_->currentData().toString());
    sim_->clear();
    fill_simulations(sim_, output_list(), keep);
    c_.building_ = false;
}

namespace {

// the Redshift menu's key of an output: its place among the run's snapshots, else (custom, opened) the output itself
QString moment_key(const ex::OutputSet& o) { return qs(o.sim.empty() ? o.root : ex::output_moment(o)); }

}  // namespace

void OutputMenus::rebuild_snaps() {
    c_.building_ = true;
    const std::string grp = ss(sim_->currentData().toString());
    const QVariant keep = snap_->currentData();
    snap_->clear();
    std::map<QString, std::shared_ptr<ex::OutputSet>> first;        // (by number or redshift: the earliest first)
    for (const auto& [t, o] : list_)
        if (group_of(*o) == grp) first.emplace(moment_key(*o), o);
    for (const auto& [k, o] : first) {
        if (by_run(grp)) {
            snap_->addItem(qs(o->prefix + "  (" + o->dir + ")"), k);
            continue;
        }
        const std::string z = o->redshift ? save::at_redshift(*o->redshift) + "   ·   " : "";
        char s[32];
        std::snprintf(s, sizeof s, "snapshot %03lld", (long long)o->snap.value_or(0));
        snap_->addItem(qs(z + (o->snap ? std::string(s) : std::filesystem::path(o->dir).filename().generic_string())), k);
        snap_->setItemData(snap_->count() - 1, qs(o->dir), Qt::ToolTipRole);
    }
    const int i = keep.isValid() ? snap_->findData(keep) : -1;
    snap_->setCurrentIndex(i >= 0 ? i : snap_->count() - 1);
    c_.building_ = false;
    rebuild_prefixes();
}

// the outputs of a run at one of its redshifts (a snap_ entry's key), as the Output menu lists them, and the one that menu
// starts on (-1: none)
std::pair<std::vector<std::shared_ptr<ex::OutputSet>>, int> OutputMenus::outputs_at(const QString& moment) const {
    const std::string grp = ss(sim_->currentData().toString());
    std::vector<std::shared_ptr<ex::OutputSet>> outs;
    for (const auto& [t, o] : list_)
        if (group_of(*o) == grp && moment_key(*o) == moment) outs.push_back(o);
    std::stable_sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return ex::output_less(*a, *b); });
    int pick = -1;
    auto prefer = [&](auto good) {
        for (int i = 0; i < int(outs.size()) && pick < 0; i++)
            if (good(*outs[size_t(i)])) pick = i;
    };
    prefer([&](const ex::OutputSet& o) { return o.root == pref_root_; });
    prefer([&](const ex::OutputSet& o) { return o.prefix == pref_prefix_; });
    prefer([&](const ex::OutputSet& o) { return o.prefix.rfind("ps", 0) == 0; });
    if (pick < 0 && !outs.empty()) pick = 0;
    return {std::move(outs), pick};
}

// the outputs that one step of the Redshift menu would show, the way last stepped first
std::vector<std::shared_ptr<const ex::OutputSet>> OutputMenus::near_outputs() const {
    std::vector<std::shared_ptr<const ex::OutputSet>> near;
    const int at = snap_->currentIndex();
    for (const int by : {snap_step_, -snap_step_}) {
        if (at < 0 || at + by < 0 || at + by >= snap_->count()) continue;
        const auto [outs, pick] = outputs_at(snap_->itemData(at + by).toString());
        if (pick >= 0 && outs[size_t(pick)] != c_.current_) near.push_back(outs[size_t(pick)]);
    }
    return near;
}

void OutputMenus::rebuild_prefixes() {
    const lamina::OneLook once;
    c_.building_ = true;
    const auto [outs, pick] = outputs_at(snap_->currentData().toString());
    prefix_->clear();
    for (const auto& o : outs) {
        // (one name in two folders of the run, a coarse and a fine set say: with the folder)
        const auto same = std::count_if(outs.begin(), outs.end(), [&](const auto& x) { return x->prefix == o->prefix; });
        const std::string dir = std::filesystem::path(o->dir).lexically_relative(o->run ? o->run->folder : o->dir).generic_string();
        prefix_->addItem(qs(o->prefix + (same > 1 ? "  (" + (dir.empty() || dir == "." ? o->dir : dir) + ")" : "")), qs(o->root));
        prefix_->setItemData(prefix_->count() - 1, qs(std::to_string(o->n) + (o->dim == 2 ? "²" : "³") + " grid, " +
                                                      ex::method_label(*o) + "\n" + o->root + ".*"), Qt::ToolTipRole);
    }
    auto* form = qobject_cast<QFormLayout*>(prefix_->parentWidget()->layout());
    if (form) form->setRowVisible(prefix_, outs.size() > 1);
    prefix_->setCurrentIndex(pick);
    c_.building_ = false;
    if (pick >= 0 && !menus_only_) c_.show_output(outs[size_t(pick)]);
}

void OutputMenus::open_output(const std::string& root) {
    c_.presets_->leave_panels();
    if (!select_root(root)) refresh(root);
}

std::string OutputMenus::shown_root() const { return c_.current_ ? c_.current_->root : ""; }

bool OutputMenus::select_root(const std::string& root) {
    for (const auto& [t, o] : list_) {
        if (o->root != root) continue;
        c_.building_ = true;
        sim_->setCurrentIndex(sim_->findData(qs(group_of(*o))));
        c_.building_ = false;
        pref_root_ = o->root;                    // (this one, whatever else its snapshot has of the name)
        const bool menus = std::exchange(menus_only_, true);        // (not what the simulation would start on)
        rebuild_snaps();
        menus_only_ = menus;
        c_.building_ = true;
        const int s = snap_->findData(moment_key(*o));
        if (s >= 0) snap_->setCurrentIndex(s);
        c_.building_ = false;
        pref_prefix_ = o->prefix;
        rebuild_prefixes();
        pref_root_.clear();
        return true;
    }
    return false;
}

namespace {

// what a file or folder opened by hand holds: the grids from the 'from'th on (all of them, or the first that is there)
struct Opened {
    std::vector<std::string> roots;              // the grids found, by name
    size_t next = 0;                             // the first of them not looked at yet
    std::string first;                           // ... that is listed already, or could be read
    std::vector<std::shared_ptr<ex::OutputSet>> sets;
};

void read_opened(Opened& f, const std::set<std::string>& listed, bool all) {
    f.sets.clear();
    while (f.next < f.roots.size()) {
        lamina::stop_if_cancelled();
        const std::string r = f.roots[f.next++];
        if (!listed.count(r)) {
            std::shared_ptr<ex::OutputSet> o;
            try {
                o = ex::opened_output(r);
                if (o && *o) o->learn();
            } catch (const lamina::Cancelled&) {
                throw;
            } catch (const std::exception&) {
            }
            if (!o || !*o) continue;
            f.sets.push_back(o);
        }
        if (f.first.empty()) f.first = r;
        if (!all) return;
    }
}

}  // namespace

// the first of its grids on screen; the others of a folder come into the menus after it (a folder may hold a hundred, and lie
// on a disk that sleeps)
void OutputMenus::open_path(const std::string& path, std::function<void(bool)> done) {
    const std::string p = lamina::runlog::expand_user(path);
    std::set<std::string> listed;
    for (const auto& q : list_) listed.insert(q.second->root);
    const int n = ++opening_;
    QTimer::singleShot(300, &c_, [this, n, p] {
        if (n != opening_ || !opener_.asked(p) || !c_.status) return;
        opening_said_ = true;
        c_.status("Looking for grids in " + p + "\u2026");
    });
    opener_.ask(p, [this, p, listed, was = shown_root(), grid = c_.grid_->shown(), done = std::move(done)]() -> Looks::Then {
        Opened f;
        std::error_code ec;
        const bool folder = std::filesystem::is_directory(p, ec);
        if (folder) f.roots = ex::output_roots_in(p);
        else if (std::filesystem::exists(p, ec)) f.roots = {ex::output_root_of(std::filesystem::absolute(p, ec).lexically_normal().generic_string())};
        if (folder)      // (absolute roots: a folder given relative to the working directory)
            for (auto& r : f.roots) r = std::filesystem::absolute(r, ec).lexically_normal().generic_string();
        read_opened(f, listed, false);
        return [this, p, folder, f, was, grid, done] {
            if (std::exchange(opening_said_, false) && c_.status) c_.status("");
            if (f.first.empty()) {
                if (c_.status) c_.status((folder ? "No grids found in " : "No grids found next to ") + p);
                if (done) done(false);
                return;
            }
            const bool added = list_opened(f.sets);
            bool ok = true;
            if (c_.current_ && ((c_.grid_->shown() && !grid) || (!was.empty() && shown_root() != was && shown_root() != opened_last_))) {
                if (added) menus_again();         // (another output was chosen since, or the figure grid)
                if (c_.status) c_.status(p + (added ? " is under Opened files" : " is in the menus already"));
            } else {
                if (added) {
                    rebuild_sims();
                    c_.grid_->sync_rows();   // the figure grid's menus list them too (as after a refresh)
                }
                c_.presets_->leave_panels();
                ok = select_root(f.first);
                opened_last_ = shown_root();
            }
            if (f.next < f.roots.size()) open_rest(p, f.roots, f.next);
            else if (added && c_.current_) c_.presets_->presets_listed(), learn_files(0);
            if (done) done(ok);
        };
    });
}

void OutputMenus::open_rest(const std::string& of, const std::vector<std::string>& roots, size_t next) {
    std::set<std::string> listed;
    for (const auto& q : list_) listed.insert(q.second->root);
    rest_.ask(of, [this, roots, next, listed]() -> Looks::Then {
        Opened f;
        f.roots = roots, f.next = next;
        read_opened(f, listed, true);
        return [this, f] {
            if (!list_opened(f.sets) || !c_.current_) return;
            menus_again();
            c_.presets_->presets_listed();
            learn_files(0);
        };
    });
}

// those that are not in the list yet put into it: whether there are any
bool OutputMenus::list_opened(const std::vector<std::shared_ptr<ex::OutputSet>>& sets) {
    bool added = false;
    for (const auto& o : sets) {
        if (lists(list_, o->root)) continue;
        list_.emplace_back(o->title, o);
        opened_.insert(o->root);
        added = true;
    }
    return added;
}

// every menu of outputs filled from the list again, what is on screen as it is
void OutputMenus::menus_again() {
    menus_only_ = true;
    rebuild_sims();
    pref_root_ = c_.current_->root;
    rebuild_snaps();
    pref_root_.clear();
    menus_only_ = false;
    c_.grid_->sync_rows();
    c_.fill_compare();
    c_.flow_->set_output(c_.current_, output_list());
}

void OutputMenus::open_dialog(bool folder) {
    const QString start = qs(c_.current_ ? c_.current_->dir : lamina::runlog::expand_user(c_.data_root_ ? c_.data_root_() : ""));
    QString f;
    if (folder) {
        f = QFileDialog::getExistingDirectory(&c_, "Open a folder of outputs", start);
    } else {
        QStringList pats;
        for (const auto& fd : ex::fields()) pats << qs("*.a_" + fd.suffix) << qs("*." + fd.suffix);
        pats << "*.gui.json";
        f = QFileDialog::getOpenFileName(&c_, "Open a grid file", start,
                                         "Grid files (" + pats.join(' ') + ");;All files (*)");
    }
    if (!f.isEmpty()) open_path(ss(f));
}

void OutputMenus::remember_opened(const json::object& d) {
    const json::value* v = d.if_contains("opened");
    if (!v || !v->is_array()) return;
    for (const auto& r : v->as_array())
        if (r.is_string() && !r.as_string().empty()) opened_.insert(std::string(r.as_string()));
}

bool same_box(const ex::OutputSet& a, const ex::OutputSet& b) {
    if (bool(a.box) != bool(b.box)) return false;
    if (!a.box) return a.n == b.n;
    const auto la = a.lo(), lb = b.lo(), na = a.length(), nb = b.length();
    for (int d = 0; d < std::min(a.dim, b.dim); d++)
        if (std::abs(la[size_t(d)] - lb[size_t(d)]) > 1e-6 + 1e-6 * std::abs(lb[size_t(d)]) ||
            std::abs(na[size_t(d)] - nb[size_t(d)]) > 1e-6 + 1e-6 * std::abs(nb[size_t(d)]))
            return false;
    return true;
}

// ... and what its presets and the caustic skeleton read beside its grids: the snapshot, the initial conditions, the group
// catalogue. What the last look found is told meanwhile (LastAnswers); 'again': now, else at most twice a second
void OutputMenus::look_files(bool again) {
    if (!c_.current_) return;
    const auto [chosen, roots] = c_.v3d_->ics(*c_.current_);
    std::string of = c_.current_->root + "|" + chosen + "|" + std::to_string(list_.size());
    for (const auto& r : roots) of += "|" + r;
    if (files_of_ != of) files_of_ = of, again = true;       // (another question)
    if (!again && (files_look_.asked("files") || (files_age_.isValid() && files_age_.elapsed() < 500))) return;
    if (again) files_found_.reset();
    files_age_.start();
    files_look_.ask("files", [this, o = std::shared_ptr<const ex::OutputSet>(c_.current_), all = output_list(), chosen = chosen, roots = roots]() -> Looks::Then {
        const std::string found = ex::presets::look(*o, chosen, roots) + ex::needs::look_run(o, all);
        return [this, o, found] {
            files_age_.start();
            if (o != c_.current_ || files_found_ == found) return;
            files_found_ = found;
            files_known();
        };
    });
}

void OutputMenus::files_known() {
    if (c_.v3d_->preset_on() && !c_.v3d_->fits(c_.current_)) c_.voids_->want(false);
    c_.v3d_->files_known();
    c_.marks_->files_known();
    c_.presets_->preset_files();
}

// a question about files is on its way to an answer (tests)
bool OutputMenus::looking() const {
    return !files_look_.idle() || !opener_.idle() || !rest_.idle() || c_.server_->looking() || c_.v3d_->looking() || c_.presets_->missing_looking();
}

QWidget* OutputMenus::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"sim", sim_}, {"snap", snap_}, {"prefix", prefix_}};
    const auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

void OutputMenus::dump(json::object& d) const {
    d["outputs"] = int64_t(list_.size());
    d["output"] = c_.current_ ? json::value(c_.current_->root) : json::value(nullptr);
    json::array groups;                           // the first menu's entries (simulations, then the groups)
    json::array menu;                             // ... with their kinds' headings, as the menu shows them
    for (int i = 0; i < sim_->count(); i++) {
        if (sim_->itemData(i).isValid()) groups.emplace_back(ss(sim_->itemData(i).toString()));
        menu.emplace_back((sim_->itemData(i).isValid() ? "" : "# ") + ss(sim_->itemText(i)));
    }
    d["groups"] = groups;
    d["simulation_menu"] = menu;
    json::array snaps, prefixes;                  // the other two menus' entries
    for (int i = 0; i < snap_->count(); i++) snaps.emplace_back(ss(snap_->itemText(i)));
    for (int i = 0; i < prefix_->count(); i++) prefixes.emplace_back(ss(prefix_->itemText(i)));
    d["snapshot_menu"] = snaps;
    d["output_menu"] = prefixes;
    d["group"] = ss(sim_->currentData().toString());
    d["output_title"] = c_.current_ ? json::value(c_.current_->title) : json::value(nullptr);
}

// the line under the menus
void OutputMenus::say(const ex::OutputSet& o) {
    const std::string box = o.box ? [&] {
        char b[96];
        const auto len = o.length();
        if (o.equal_sides()) std::snprintf(b, sizeof b, "box %.1f Mpc", len[0]);
        else if (o.dim == 2) std::snprintf(b, sizeof b, "box %.1f × %.1f Mpc", len[0], len[1]);
        else std::snprintf(b, sizeof b, "box %.1f × %.1f × %.1f Mpc", len[0], len[1], len[2]);
        return std::string(b);
    }() : std::string("box unknown");
    std::string text = std::to_string(o.n) + (o.dim == 2 ? "² grid" : "³ grid") + " · " + box;
    if (o.run && o.run->particles > 0) text += " · " + std::to_string(o.run->particles) + "³ particles";
    if (by_run(group_of(o))) text += redshift_piece(o);     // (else the menu above says it)
    info_->setText(qs(text));
    info_->setToolTip(qs(o.root + ".*"));
}

void OutputMenus::stop() {
    if (look_stop_) *look_stop_ = true;
}

std::string OutputMenus::line() const { return ss(info_->text()); }

}  // namespace lamina::app
