// The Explore tab's 3D page (explore_3d_ui.h): the presets, the outputs and void tables they need, and why one cannot be made.
#include "explore_3d_ui.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <QChar>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QMetaObject>
#include <QSignalBlocker>
#include <QSlider>
#include <QStandardItemModel>
#include <QString>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/base/util.h"
#include "../analysis/voids/void_tables.h"
#include "explore_3d_make.h"
#include "explore_missing.h"
#include "explore_save.h"
#include "explore_tables.h"
#include "explore_void_draw.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ps = lamina::explore::presets;

namespace {

// what the voids inside one are kept under: the table and the void's place
std::string group_key(const std::string& table, const ex::VoidCatalogue& c, int64_t row) {
    std::string k = table;
    for (size_t a = 0; a < 3 && row >= 0; a++) k += "|" + fmt("%.9g", c.centres[size_t(row)][a]);
    return k;
}

}  // namespace

std::string View3DPanel::preset() const { return ss(preset_->currentData().toString()); }

void View3DPanel::list_presets(const std::shared_ptr<const ex::OutputSet>& o) {
    const auto [chosen, roots] = o && ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    if (presets_listed_ && o == presets_of_ && chosen == presets_ics_) return;     // (a refresh makes new outputs)
    presets_listed_ = true, presets_of_ = o, presets_ics_ = chosen;
    const lamina::LastAnswers last;              // (the files beside the grids: as they were last found, a thread looks again)
    find_run(o);
    auto* model = qobject_cast<QStandardItemModel*>(preset_->model());
    std::vector<MissingPresets::Grey> grey;
    for (int j = 1; j < preset_->count(); j++) {
        const auto* p = ps::find(ss(preset_->itemData(j).toString()));
        const std::string why = why_not(p->id, o);
        preset_->setItemText(j, qs(p->name + (why.empty() ? "" : " (" + why + ")")));
        if (model && model->item(j)) model->item(j)->setEnabled(why.empty());
        if (!why.empty() && o) grey.push_back({p->name, ps::needs(p->id), [this, id = p->id, o](const auto& more) { return why_not(id, o->with(more)).empty(); }});
    }
    missing_->set(std::move(grey));
}

void View3DPanel::outputs_listed() {
    if (!presets_listed_) return;
    const size_t had = run_.size();
    presets_listed_ = false;
    missing_->forget();
    list_presets(presets_of_);
    const auto* p = ps::find(preset());
    if (shown_ && p && std::string(p->table) == "fates" && run_.size() != had) request();
    if (files_wanted) files_wanted();
}

bool View3DPanel::files_there(const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    const auto [chosen, roots] = ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    ps::look(*o, chosen, roots);
    if (const auto* p = ps::find(preset()); p && std::string(p->table) == "fates" && outputs) ex::needs::look_run(o, outputs());
    return !last.missed();
}

void View3DPanel::files_known() {
    if (!presets_listed_) return;
    const size_t had = run_.size();
    presets_listed_ = false;
    list_presets(presets_of_);
    if (shown_ && !preset().empty() && presets_of_ && (why_not(preset(), presets_of_) != preset_why_ || run_.size() != had)) request();
}

bool View3DPanel::fits(const std::shared_ptr<const ex::OutputSet>& o) const {
    return preset().empty() || why_not(preset(), o).empty();
}

std::string View3DPanel::why_not(const std::string& id, const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    const auto [chosen, roots] = o && ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    if (std::string why = ps::why_not(id, o, chosen, roots); !why.empty()) return why;
    const auto* p = ps::find(id);
    if (std::string(p->table) != "fates") return "";
    return ex::needs::no_later(o, outputs ? outputs() : std::vector<std::shared_ptr<const ex::OutputSet>>{});
}

std::vector<std::shared_ptr<const ex::OutputSet>> View3DPanel::run_of(const std::shared_ptr<const ex::OutputSet>& o) const {
    return ex::needs::run_of(o, outputs ? outputs() : std::vector<std::shared_ptr<const ex::OutputSet>>{});
}

void View3DPanel::find_run(const std::shared_ptr<const ex::OutputSet>& o) {
    run_ = run_of(o);
    const QSignalBlocker b(later_);
    later_->clear();
    auto z = [](const ex::OutputSet& x) { return save::at_redshift(*x.redshift); };
    for (const auto& x : run_)
        if (ex::later_than(*x, *o)) {
            const bool twice = std::count_if(run_.begin(), run_.end(), [&](const auto& y) { return z(*y) == z(*x); }) > 1;
            const QString number = twice && x->snap ? QString(" · snapshot %1").arg(qlonglong(*x->snap), 3, 10, QChar('0')) : QString();
            later_->addItem(qs(z(*x)) + number, qs(ex::output_moment(*x)));
        }
    later_->setCurrentIndex(std::max(0, later_of_.empty() ? 0 : later_->findData(qs(later_of_))));
}

void View3DPanel::forget_table() {
    const std::string file = std::exchange(table_asked_, "");
    if (!file.empty() && tables) tables()->forget(file);
}

bool View3DPanel::table_there(Request3D& q) {
    const auto* p = ps::find(q.preset.id);
    const double sigma = ps::table_smoothing(q.preset);
    VoidTables::Asked a;
    if (std::string(p->table) == "fates") {
        a = tables()->fates(run_, sigma, ex::tables::kCells);
        q.preset.later = 1 + std::max(0, later_->currentIndex());        // (the latest first, in the menu as in the table)
    } else {
        a = tables()->tree(q.c.out, sigma, ex::tables::kCells);
    }
    if (const std::string before = std::exchange(table_asked_, a.coming ? a.file : ""); !before.empty() && before != a.file) tables()->forget(before);
    q.preset.table = a.file;
    if (a.ready()) return true;
    drop_request();
    say_nothing(a.coming ? a.why + "…" : std::string(p->name) + ": " + a.why, q);
    return false;
}

const ps::Inside* View3DPanel::group_there(const std::string& table, const std::shared_ptr<const ex::OutputSet>& o,
                                           const std::shared_ptr<const ex::VoidCatalogue>& cat, int64_t row) {
    const std::string key = group_key(table, *cat, row);
    if (const auto it = groups_.find(key); it != groups_.end()) return &it->second;
    if (!finding_.empty()) return nullptr;       // (at its end the request comes again)
    finding_ = key;
    finder_ = std::thread([this, key, table, o, cat, row] {
        ps::Inside f;
        try {
            f = ps::inside(table, *o, *cat, row);
        } catch (const std::exception&) {        // (the picture is asked for all the same, and says why)
        }
        QMetaObject::invokeMethod(this, [this, key, table, cat, f] {
            finder_.join();                      // (at its end)
            finding_.clear();
            if (groups_.size() > 64) groups_.clear();
            groups_[key] = f;
            if (f.row >= 0) groups_[group_key(table, *cat, f.row)] = f;
            if (const auto* p = ps::find(preset()); p && std::string(p->table) == "tree" && shown_) request();
        }, Qt::QueuedConnection);
    });
    return nullptr;
}

// the preset's picture is still there, the sliders are the map's field's again
bool View3DPanel::left_behind() const { return shown_ && res_ && res_->built && !own_; }

bool View3DPanel::ranged() const { return shown_ && tf_ && res_ && res_->prep && !left_behind(); }

void View3DPanel::own_look(bool keep) {
    if (keep == own_.has_value()) return;
    if (keep) {
        own_ = Look{opacity_->value(), shade_->isChecked(), tf_, tf_first_, tf_ends_};
        return;
    }
    const QSignalBlocker a(opacity_), b(shade_);
    opacity_->setValue(own_->opacity);
    shade_->setChecked(own_->shade);
    tf_ = own_->tf, tf_first_ = own_->first, tf_ends_ = own_->ends;
    own_.reset();
    if (!shown_) apply_tf();
}

bool View3DPanel::clusters() const {
    const auto* p = ps::find(preset());
    return p && p->of == ps::Of::cluster;
}

void View3DPanel::choice_rows() {
    form_->setRowVisible(void_, !clusters()), form_->setRowVisible(cluster_, clusters());
}

void View3DPanel::list_clusters(const std::string& of, const std::vector<std::string>& lines) {
    cluster_of_ = of;
    const QSignalBlocker quiet(cluster_);
    while (cluster_->count() > 1) cluster_->removeItem(1);
    for (const auto& t : lines) cluster_->addItem(qs(t));
    while (cluster_->count() <= cluster_n_) cluster_->addItem(QString::number(cluster_->count()));       // (chosen before they are known)
    cluster_->setCurrentIndex(cluster_n_);
}

bool View3DPanel::needs_voids(const std::shared_ptr<const ex::OutputSet>& o) const {
    const auto* p = ps::find(preset());
    return shown_ && p && p->voids && why_not(p->id, o).empty();
}

// (once they are found for an output they are kept at hand: any preset can close up on one)
void View3DPanel::want() {
    if (!want_voids) return;
    const auto* p = ps::find(preset());
    const auto c = shown_ && context ? context() : std::nullopt;
    if (!c || !c->out) {
        want_voids(false);
        return;
    }
    const std::string& of = c->out->root;
    const bool now = (p && p->voids && why_not(p->id, c->out).empty()) || close_ || (aside_ && !clusters());
    if (now) voids_of_ = of;
    want_voids(now || voids_of_ == of);
}

// (only a preset about one void finds it in this output)
void View3DPanel::drop_carried() {
    if (close_ && close_->carried) close_.reset(), index_ = box_index_, refit_ = true;
}

void View3DPanel::leave_preset() {
    if (preset().empty()) return;
    refit_ = refit_ || (clusters() && cluster_n_ > 0);
    drop_carried();
    {
        const QSignalBlocker b(preset_);
        preset_->setCurrentIndex(0);
    }
    preset_was_.clear(), chose_.reset(), aside_.reset();     // (its close-up stays, and so does its void)
    own_look(false);
    choice_rows();
    form_->setRowVisible(smoothing_, false), form_->setRowVisible(later_, false);
    forget_table();
    want();
    if (restyled) restyled();
}

void View3DPanel::preset_changed() {
    const auto *p = ps::find(preset()), *was = ps::find(preset_was_);
    preset_was_ = preset();
    changed_to_ = preset_->currentIndex();
    heavy_asked_.first.clear();
    own_look(p != nullptr);
    if (!p || (p->of != ps::Of::one_void && p->of != ps::Of::inside)) drop_carried();
    if (!p) form_->setRowVisible(smoothing_, false);
    form_->setRowVisible(later_, false);
    choice_rows();
    smooth_later_->stop();
    forget_table();
    if (tables) tables()->again();               // (one refused or failed: a preset chosen tries again)
    std::erase_if(groups_, [](const auto& g) { return g.second.row < 0; });
    if (const auto its = std::exchange(chose_, std::nullopt)) {      // (one chosen by hand stays)
        if (close_) close_.reset(), index_ = box_index_, refit_ = true;
        if (its->picked && unpick_void) unpick_void(its->row);
    }
    if (was && was->of == ps::Of::cluster && cluster_n_ > 0) {
        const QSignalBlocker quiet(cluster_);
        cluster_->setCurrentIndex(cluster_n_ = 0), refit_ = true;
    }
    if (p && p->voids && voids_stopped && voids_stopped()) find_voids();         // (likewise)
    if (p && !volume_style()) {
        const QSignalBlocker b(style_);
        style_->setCurrentIndex(style_->findData("volume"));
        style_changed();
    }
    if (p && !shown_) {
        show(true);
        return;
    }
    if (restyled) restyled();
    request();
}

ps::Request View3DPanel::preset_request(const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    ps::Request r;
    r.id = preset();
    r.out = o;
    std::tie(r.lo, r.hi) = window(*o);
    r.cluster = cluster_n_;
    if (ics) std::tie(r.ics, r.ic_roots) = ics(*o);
    if (const auto it = smooth_of_.find(ps::smoothing_name(r.id)); it != smooth_of_.end()) r.smoothing = it->second;
    if (const auto* p = ps::find(r.id); p && p->voids)
        if (const auto vs = voids ? voids() : std::nullopt) {
            r.voids = vs->look->cat;
            if (close_ && close_->key == vs->key) r.row = close_->row;      // (a row of that catalogue)
        }
    if (r.smoothing > 0) {
        const auto range = ps::smoothing_of(r);
        r.smoothing = range ? std::max(r.smoothing, range->least) : 0;
    }
    return r;
}

std::string View3DPanel::window_of(int64_t row) const {
    const auto* p = ps::find(preset());
    const auto vs = voids ? voids() : std::nullopt;
    if (!p || std::string(p->table) != "tree" || !vs || row < 0 || size_t(row) >= vs->look->cat->size() || !out_) return "";
    ps::Request q = preset_request(out_);
    const ex::FieldFile* f = out_->file("density");
    if (!f) return "";
    return group_key(ex::tables::tree_file(f->path, ps::table_smoothing(q), ex::tables::kCells), *vs->look->cat, row);
}

}  // namespace lamina::app
