#include "explore_grid_ui.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <QAbstractItemView>
#include <QAbstractScrollArea>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMetaObject>
#include <QObject>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QString>
#include <QStringList>
#include <QTableWidget>
#include <QThread>
#include <QVBoxLayout>
#include <QWidget>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/grids/pointstack.h"
#include "../analysis/explore/smoothed_cube.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_grid_finder.h"
#include "explore_grid_picture.h"
#include "explore_grid_planes.h"
#include "explore_grid_request.h"
#include "explore_rows.h"
#include "explore_runs.h"
#include "explore_save.h"
#include "quiet_work.h"
#include "text.h"
#include "widgets.h"
#include "wrap_row.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {

const std::pair<int, int> kLayouts[] = {{1, 2}, {2, 1}, {2, 2}, {1, 3}, {3, 1}, {2, 3}, {3, 2}, {3, 3}};

const char* const kCols[] = {"Simulation", "Redshift", "Type", "Field", "Component"};

enum { C_SIM, C_SNAP, C_TYPE, C_FLD, C_CMP };

std::string group_of(const ex::OutputSet& o) { return ex::output_group(o); }

bool by_run(const std::string& g) { return g == ex::kGroupCustom || g == ex::kGroupOpened; }

// the Redshift menu's key: the snapshot number in a simulation (the redshift without one), else the folder
std::string snap_key(const ex::OutputSet& o) { return ex::output_moment(o); }

// the order of a moment's outputs in the Type menu: by estimator, the usual prefix first, then the preferred one
std::tuple<std::string, bool, bool, std::string> type_order(const ex::OutputSet& o, const std::string& pref) {
    const std::string lab = o.estimator_label();
    const std::string def = o.is_ps() ? "ps_output" : "output";
    return {lab, o.prefix != def, o.prefix != pref, o.prefix};
}

}  // namespace

GridPanel::GridPanel(QFormLayout* form, QWidget* owner, std::function<GridContext()> context)
    : QObject(owner), context_(std::move(context)), form_(form) {
    // (the table is the nested zoom's too)
    const auto own = [this] { own_.push_back(form_->rowCount() - 1); };
    layout_ = new QComboBox;
    for (const auto& [r, c] : kLayouts) layout_->addItem(qs(fmt("%d × %d", r, c)), qs(fmt("%dx%d", r, c)));
    form->addRow("Layout", wrap_row({layout_}));
    own();
    QStringList heads;
    for (const char* h : kCols) heads << h;
    table_ = new PanelTable(heads);
    table_->verticalHeader()->setVisible(false);
    table_->verticalHeader()->setDefaultSectionSize(26);
    table_->setSelectionMode(QAbstractItemView::NoSelection);
    table_->setToolTip("A row without a simulation leaves its panel blank");
    form->addRow(table_);
    auto* frow = new WrapRow;
    fill_z_ = new QPushButton("This field across redshifts");
    fill_f_ = new QPushButton("This snapshot across fields");
    fill_t_ = new QPushButton("This snapshot across outputs");
    // (as many a line as fit: the three side by side held the Explore column 670 px wide and the map small)
    for (auto* b : {fill_z_, fill_f_, fill_t_}) frow->addWidget(b);
    form->addRow(frow);
    own();
    per_field_ = new QRadioButton("per field");
    per_panel_ = new QRadioButton("per panel");
    per_field_->setToolTip("Panels of one field and component share a range");
    auto* range = new QButtonGroup(this);
    for (auto* b : {per_field_, per_panel_}) range->addButton(b);
    per_field_->setChecked(true);
    form->addRow("Colour range", wrap_row({per_field_, per_panel_}));
    own();
    merge_ = new WrapCheck("Merge the axes");
    form->addRow("", merge_);
    own();
    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setStyleSheet("color: gray");
    form->addRow(state_);
    own();

    connect(layout_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (nested_) return;
        sync_rows();
        if (shown_) show(true);
    });
    connect(fill_z_, &QPushButton::clicked, this, [this] { fill("redshifts"); });
    connect(fill_f_, &QPushButton::clicked, this, [this] { fill("fields"); });
    connect(fill_t_, &QPushButton::clicked, this, [this] { fill("types"); });
    connect(per_field_, &QRadioButton::toggled, this, [this] {
        if (shared_user_) shared_user_ = shared();        // (a preset's end, while merged panels force it: the choice after them)
        if (shown_) show(true);
    });
    connect(merge_, &QCheckBox::toggled, this, [this] {
        update_merge();
        if (shown_) show(true);
    });
    thread_ = std::thread([this] { loop(); });
}

GridPanel::~GridPanel() {
    if (gz_exact_ && gz_thread_.joinable()) {    // a square's exact run going: ended, not waited for
        gz_exact_->cancel = true;
        gz_exact_->kill();
    }
    if (gz_point_cancel_) *gz_point_cancel_ = true;
    gz_join();
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = newer_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

QWidget* GridPanel::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{{"grid_layout", layout_},
                                            {"grid_range_field", per_field_}, {"grid_range_panel", per_panel_},
                                            {"grid_merge", merge_},
                                            {"grid_fill_z", fill_z_}, {"grid_fill_f", fill_f_},
                                            {"grid_fill_t", fill_t_},
                                            {"nested_layout", zoom_layout_}, {"grid_zoom_reset", zoom_reset_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

QComboBox* GridPanel::cell(int row, int col) const {
    return row < table_->rowCount() ? qobject_cast<QComboBox*>(table_->cellWidget(row, col)) : nullptr;
}

std::pair<int, int> GridPanel::dims() const {
    const QString d = (nested_ ? zoom_layout_ : layout_)->currentData().toString();
    const auto parts = d.split('x');
    return {parts.value(0).toInt(), parts.value(1).toInt()};
}

std::shared_ptr<const ex::OutputSet> GridPanel::by_root(const std::string& root) const {
    for (const auto& o : outputs_)
        if (o->root == root) return o;
    return nullptr;
}

// ---- the table
void GridPanel::make_row(int i) {
    table_->insertRow(i);
    for (int c = 0; c < 5; c++) {
        auto* w = new QComboBox;
        w->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        w->setMinimumContentsLength(c < C_FLD ? 6 : 8);
        table_->setCellWidget(i, c, w);
        connect(w, &QComboBox::currentTextChanged, table_, [this] { table_->share_soon(); });
    }
    connect(cell(i, C_SIM), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_snaps(i); });
    connect(cell(i, C_SNAP), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_types(i); });
    connect(cell(i, C_TYPE), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] {
        if (auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString())))
            type_pref_[i] = {o->prefix, o->estimator_label(), o->root};
        row_fields(i, true);
    });
    connect(cell(i, C_FLD), qOverload<int>(&QComboBox::currentIndexChanged), this, [this, i] { row_components(i, false); });
    connect(cell(i, C_CMP), qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { row_edited(); });
}

void GridPanel::sync_rows() {
    const GridContext c = context_();
    outputs_ = c.outputs;
    const auto [rows, cols] = dims();
    const int want = rows * cols;
    while (table_->rowCount() < want) make_row(table_->rowCount());
    const bool hold = hold_;
    hold_ = true;
    for (int i = 0; i < table_->rowCount(); i++) {
        table_->setRowHidden(i, i >= want);
        row_sims(i, ss(cell(i, C_TYPE)->currentData().toString()));
        const auto it = kept_.find(i);
        if (it == kept_.end()) continue;
        const auto [root, field, component] = it->second;
        const bool filled = row(i).has_value();
        const auto o = by_root(root);
        if (!filled && !o) continue;
        kept_.erase(it);
        if (!filled) set_row(i, o, field, component);
    }
    hold_ = hold;
    // (no higher than its rows: what is under it stays in a low window's view)
    table_->setMaximumHeight(table_->horizontalHeader()->sizeHint().height() + want * 26 + 2 * table_->frameWidth());
    show_components();
    update_merge();
}

std::map<int, std::array<std::string, 3>> GridPanel::rows_now() const {
    std::map<int, std::array<std::string, 3>> all = kept_;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i)) all[i] = {p->out->root, p->field, p->shows()};
    return all;
}

namespace {

json::array rows_json(const std::map<int, std::array<std::string, 3>>& rows) {
    json::array out;
    for (const auto& [i, r] : rows) out.push_back(json::object{{"row", i}, {"root", r[0]}, {"field", r[1]}, {"component", r[2]}});
    return out;
}

std::map<int, std::array<std::string, 3>> read_rows(const json::array& d) {
    std::map<int, std::array<std::string, 3>> to;
    for (const auto& v : d) {
        if (!v.is_object()) continue;
        const json::object& o = v.as_object();
        const json::value *i = o.if_contains("row"), *r = o.if_contains("root"), *f = o.if_contains("field"), *c = o.if_contains("component");
        if (i && i->is_int64() && r && r->is_string() && f && f->is_string() && c && c->is_string())
            to[int(i->as_int64())] = {std::string(r->as_string()), std::string(f->as_string()), std::string(c->as_string())};
    }
    return to;
}

}  // namespace

json::array GridPanel::rows() const { return rows_json(nested_ ? parked_ : rows_now()); }

void GridPanel::restore_rows(const json::array& d) {
    auto& to = nested_ == old_nested_ ? kept_ : parked_;
    for (auto& [i, r] : read_rows(d)) to[i] = std::move(r);
    sync_rows();
}

void GridPanel::put_rows(const json::array& d) {
    if (nested_) {
        parked_ = read_rows(d);
        return;
    }
    const bool hold = std::exchange(hold_, true);
    kept_ = read_rows(d);
    led_.clear();
    for (int i = 0; i < table_->rowCount(); i++) set_row(i, nullptr);
    sync_rows();                                 // (takes each kept row whose output is listed)
    hold_ = hold;
    state_->clear();                             // (of the panels before)
    if (shown_ && rows_now().empty()) leave();
    else if (shown_) show(true);
}

void GridPanel::row_sims(int i, const std::string& keep_root) {
    QComboBox* sim = cell(i, C_SIM);
    std::string keep = ss(sim->currentData().toString());
    if (auto kept = by_root(keep_root)) keep = group_of(*kept);
    {
        const QSignalBlocker bl(sim);
        sim->clear();
        sim->addItem(QString::fromUtf8("—"), "");
        fill_simulations(sim, outputs_, keep);
        if (keep.empty() || ss(sim->currentData().toString()) != keep) sim->setCurrentIndex(0);
    }
    row_snaps(i, keep_root);
}

void GridPanel::row_snaps(int i, const std::string& keep_root) {
    QComboBox *sim = cell(i, C_SIM), *snap = cell(i, C_SNAP);
    const std::string grp = ss(sim->currentData().toString());
    auto kept = by_root(keep_root);
    const std::string want = kept ? snap_key(*kept) : ss(snap->currentData().toString());
    std::map<std::string, std::shared_ptr<const ex::OutputSet>> first;
    for (const auto& o : outputs_)
        if (!grp.empty() && group_of(*o) == grp) first.emplace(snap_key(*o), o);
    {
        const QSignalBlocker bl(snap);
        snap->clear();
        std::map<std::string, int> names;
        for (const auto& [k, o] : first) names[folder_name(*o)]++;
        for (const auto& [k, o] : first) {
            std::string text;
            if (by_run(grp)) {
                text = names[folder_name(*o)] > 1 ? o->dir : folder_name(*o);
            } else {
                text = (o->redshift ? save::at_redshift(*o->redshift) + " " : "") +
                       (o->snap ? fmt("(%03lld)", (long long)*o->snap) : "(" + folder_name(*o) + ")");
            }
            snap->addItem(qs(text), qs(k));
            snap->setItemData(snap->count() - 1, qs(o->dir), Qt::ToolTipRole);
        }
        int j = want.empty() ? -1 : snap->findData(qs(want));
        if (j < 0) j = snap->count() - 1;      // the default: the newest snapshot (today)
        snap->setCurrentIndex(j);
        snap->setEnabled(snap->count() > 0);
    }
    row_types(i, keep_root);
}

void GridPanel::row_types(int i, const std::string& keep_root) {
    QComboBox *sim = cell(i, C_SIM), *snap = cell(i, C_SNAP), *typ = cell(i, C_TYPE);
    const std::string grp = ss(sim->currentData().toString()), key = ss(snap->currentData().toString());
    std::array<std::string, 3> prev{"", "", ss(typ->currentData().toString())};
    if (auto it = type_pref_.find(i); it != type_pref_.end()) prev = it->second;
    std::vector<std::shared_ptr<const ex::OutputSet>> outs;
    for (const auto& o : outputs_)
        if (!grp.empty() && !key.empty() && group_of(*o) == grp && snap_key(*o) == key) outs.push_back(o);
    const std::string pref = context_().pref_prefix;
    std::stable_sort(outs.begin(), outs.end(),
                     [&](const auto& a, const auto& b) { return type_order(*a, pref) < type_order(*b, pref); });
    std::vector<std::string> labels;
    std::map<std::string, int> dup;
    for (const auto& o : outs) dup[o->type_label()]++;
    for (const auto& o : outs)
        labels.push_back(dup[o->type_label()] > 1 ? o->type_label() + " (" + folder_name(*o) + ")" : o->type_label());
    {
        const QSignalBlocker bl(typ);
        typ->clear();
        for (size_t k = 0; k < outs.size(); k++) {
            typ->addItem(qs(labels[k]), qs(outs[k]->root));
        }
        int j = keep_root.empty() ? -1 : typ->findData(qs(keep_root));
        if (j < 0 && !prev[2].empty()) j = typ->findData(qs(prev[2]));
        auto find = [&](auto pred) {
            for (size_t k = 0; k < outs.size(); k++)
                if (pred(*outs[k])) return int(k);
            return -1;
        };
        if (j < 0 && !prev[0].empty() && !prev[1].empty())
            j = find([&](const ex::OutputSet& o) { return o.prefix == prev[0] && o.estimator_label() == prev[1]; });
        if (j < 0 && !prev[1].empty()) j = find([&](const ex::OutputSet& o) { return o.estimator_label() == prev[1]; });
        if (j < 0 && !prev[0].empty()) j = find([&](const ex::OutputSet& o) { return o.prefix == prev[0]; });
        if (j < 0 && !outs.empty()) {           // the preferred prefix, else a PS-DTFE output, else the first
            j = find([&](const ex::OutputSet& o) { return o.prefix == pref; });
            if (j < 0) j = find([&](const ex::OutputSet& o) { return o.prefix == "ps_output"; });
            if (j < 0) j = find([&](const ex::OutputSet& o) { return o.prefix.rfind("ps", 0) == 0; });
            if (j < 0) j = 0;
        }
        typ->setCurrentIndex(j);
        typ->setEnabled(typ->count() > 1);
    }
    row_fields(i, true);
}

void GridPanel::row_fields(int i, bool keep_field) {
    QComboBox* fld = cell(i, C_FLD);
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const QString keep = keep_field ? fld->currentData().toString() : QString();
    {
        const QSignalBlocker bl(fld);
        fld->clear();
        if (o)
            for (const auto& name : o->field_names()) fld->addItem(qs(o->field_label(name)), qs(name));
        const int j = keep.isEmpty() ? -1 : fld->findData(keep);
        fld->setCurrentIndex(j >= 0 ? j : 0);
        fld->setEnabled(o != nullptr);
    }
    row_components(i, keep_field);
}

void GridPanel::row_components(int i, bool keep_component) {
    QComboBox* cmp = cell(i, C_CMP);
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const std::string name = ss(cell(i, C_FLD)->currentData().toString());
    const QString keep = keep_component ? cmp->currentData().toString() : QString();
    {
        const QSignalBlocker bl(cmp);
        cmp->clear();
        if (o && !name.empty())
            for (const auto& c : ex::map_components(*o, name)) cmp->addItem(qs(ex::component_text(c)), qs(c));
        if (!keep.isEmpty() && cmp->findData(keep) >= 0) cmp->setCurrentIndex(cmp->findData(keep));
        cmp->setEnabled(cmp->count() > 1);
    }
    show_components();
    row_edited();
}

// the column of the components, where a panel has one to choose
void GridPanel::show_components() {
    bool any = false;
    for (int k = 0; k < table_->rowCount(); k++) any |= !table_->isRowHidden(k) && cell(k, C_CMP)->count() > 1;
    table_->setColumnHidden(C_CMP, !any);
    table_->share_soon();
}

void GridPanel::row_edited() {
    for (int i = 0; i < table_->rowCount(); i++)
        for (int c = 0; c < 5; c++)
            if (QComboBox* w = cell(i, c)) w->setToolTip(w->currentText());                // (the column may cut it)
    if (hold_) return;
    led_.clear();
    update_merge();
    if (shown_) show(true);
}

std::optional<GridPanelSpec> GridPanel::row(int i) const {
    auto o = by_root(ss(cell(i, C_TYPE)->currentData().toString()));
    const std::string f = ss(cell(i, C_FLD)->currentData().toString());
    if (!o || f.empty()) return std::nullopt;
    GridPanelSpec p;
    p.out = o;
    p.field = f;
    p.component = cell(i, C_CMP)->currentIndex() < 0 ? "value" : ss(cell(i, C_CMP)->currentData().toString());
    p.vectors = p.component == ex::kVectors;
    if (p.vectors) p.component = "norm";
    return p;
}

void GridPanel::set_row(int i, std::shared_ptr<const ex::OutputSet> o, const std::string& field,
                        const std::string& component) {
    const bool hold = hold_;
    hold_ = true;
    if (o) type_pref_[i] = {o->prefix, o->estimator_label(), o->root};
    else type_pref_.erase(i);
    {
        QComboBox* sim = cell(i, C_SIM);
        const QSignalBlocker bl(sim);
        const int j = o ? sim->findData(qs(group_of(*o))) : 0;
        sim->setCurrentIndex(j >= 0 ? j : 0);
    }
    row_snaps(i, o ? o->root : "");
    QComboBox *fld = cell(i, C_FLD), *cmp = cell(i, C_CMP);
    if (!field.empty() && fld->findData(qs(field)) >= 0) {
        {
            const QSignalBlocker bl(fld);
            fld->setCurrentIndex(fld->findData(qs(field)));
        }
        row_components(i, false);
    }
    if (!component.empty() && cmp->findData(qs(component)) >= 0) {
        const QSignalBlocker bl(cmp);
        cmp->setCurrentIndex(cmp->findData(qs(component)));
        cmp->setToolTip(cmp->currentText());
    }
    hold_ = hold;
}

void GridPanel::fill(const std::string& mode) {
    const GridContext c = context_();
    const auto& o = c.current;
    if (!o || c.field.empty()) return;
    outputs_ = c.outputs;
    const auto [rows, cols] = dims();
    const size_t n = size_t(rows * cols);
    struct Plan {
        std::shared_ptr<const ex::OutputSet> o;
        std::string field, component;
    };
    std::vector<Plan> plan;
    auto has = [](const ex::OutputSet& x, const std::string& f) {
        const auto names = x.field_names();
        return std::find(names.begin(), names.end(), f) != names.end();
    };
    if (mode == "redshifts") {
        std::vector<std::shared_ptr<const ex::OutputSet>> sims, same;
        for (const auto& x : outputs_)
            if (group_of(*x) == group_of(*o) && has(*x, c.field)) sims.push_back(x);
        for (const auto& x : sims)
            if ((o->sim.empty() ? x->dir == o->dir : x->prefix == o->prefix) &&
                x->estimator_label() == o->estimator_label())
                same.push_back(x);
        if (same.size() > 1) sims = same;
        std::stable_sort(sims.begin(), sims.end(), [](const auto& a, const auto& b) {
            const std::string ka = a->sim.empty() ? "" : snap_key(*a), kb = b->sim.empty() ? "" : snap_key(*b);
            return std::tie(ka, a->root) < std::tie(kb, b->root);
        });
        const size_t from = sims.size() > n ? sims.size() - n : 0;
        for (size_t k = from; k < sims.size(); k++) plan.push_back({sims[k], c.field, c.component});
    } else if (mode == "fields") {
        auto fields = o->field_names();
        auto it = std::find(fields.begin(), fields.end(), c.field);
        if (it != fields.end()) std::rotate(fields.begin(), it, fields.end());
        for (size_t k = 0; k < std::min(n, fields.size()); k++) plan.push_back({o, fields[k], ""});
    } else if (mode == "types") {
        std::vector<std::shared_ptr<const ex::OutputSet>> outs;
        for (const auto& x : outputs_)
            if (group_of(*x) == group_of(*o) && snap_key(*x) == snap_key(*o) && has(*x, c.field)) outs.push_back(x);
        auto order = [&](const auto& a, const auto& b) {
            return type_order(*a, c.pref_prefix) < type_order(*b, c.pref_prefix);
        };
        std::stable_sort(outs.begin(), outs.end(), order);
        std::vector<std::shared_ptr<const ex::OutputSet>> pick;
        for (const auto& x : outs)
            if (x->root == o->root) pick.push_back(x);
        for (const auto& x : outs)
            if (x->estimator_label() != o->estimator_label()) {
                pick.push_back(x);
                break;
            }
        for (const auto& x : outs)
            if (std::find(pick.begin(), pick.end(), x) == pick.end()) pick.push_back(x);
        if (pick.size() > n) pick.resize(n);
        std::stable_sort(pick.begin(), pick.end(), order);
        for (const auto& x : pick) plan.push_back({x, c.field, c.component});
    }
    const bool hold = hold_;
    hold_ = true;
    kept_.clear();
    led_.clear();
    for (size_t i = 0; i < n; i++) {
        if (i < plan.size()) set_row(int(i), plan[i].o, plan[i].field, plan[i].component);
        else set_row(int(i), nullptr);
    }
    hold_ = hold;
    update_merge();
    show(true);
}

bool GridPanel::merge_applicable() const {
    const int axis = context_().axis;
    std::set<std::vector<double>> boxes;
    const auto [rows, cols] = dims();
    for (int i = 0; i < rows * cols; i++) {
        auto p = row(i);
        if (!p) continue;
        const ex::OutputSet& o = *p->out;
        std::array<int, 2> rest{0, 1};
        if (o.dim == 3)
            for (int a = 0, k = 0; a < 3; a++)
                if (a != axis) rest[size_t(k++)] = a;
        const auto lo = o.lo(), len = o.length();
        std::vector<double> b{double(o.dim)};
        for (int r : rest) b.push_back(std::round(lo[size_t(r)] * 1e6) / 1e6);
        for (int r : rest) b.push_back(std::round(len[size_t(r)] * 1e6) / 1e6);
        boxes.insert(b);
    }
    return boxes.size() == 1;
}

void GridPanel::update_merge() {
    rows_moved_ = true;
    // not with the nested zoom: its panels show different squares, apart for the lines
    const bool zoom = zoom_on();
    const bool ok = merge_applicable() && !zoom;
    merge_->setEnabled(ok);
    merge_->setToolTip(ok ? "" : zoom ? "Not with the nested zoom" : "Needs panels of one box size");
    const bool one = zoom || (ok && merge_->isChecked());     // (one colour bar serves the panels: one range)
    for (QWidget* w : {static_cast<QWidget*>(per_field_), static_cast<QWidget*>(per_panel_)})
        set_use(w, true, one ? "Merged panels share the range of their field" : "");
    const QSignalBlocker bl(per_field_);
    if (one && !shared_user_) {                // forced on meanwhile; the user's own choice comes back after
        shared_user_ = shared();
        per_field_->setChecked(true);
    } else if (!one && shared_user_) {
        (*shared_user_ ? per_field_ : per_panel_)->setChecked(true);
        shared_user_.reset();
    }
}

bool GridPanel::shared() const { return per_field_->isChecked(); }

// ---- the map's choices in its panels
// the rows of the table with an output listed, and those that are others now
GridPanel::Rows GridPanel::table_rows() const {
    Rows all;
    for (int i = 0; i < table_->rowCount(); i++)
        if (const auto p = row(i)) all[i] = {p->out->root, p->field, p->shows()};
    return all;
}

bool GridPanel::shows(const Shown& s) const {
    const Rows rows = table_rows();
    return std::any_of(rows.begin(), rows.end(), [&s](const auto& r) { return r.second[1] == s[0] && r.second[2] == s[1]; });
}

void GridPanel::set_rows(const Rows& was, const Rows& now) {
    const bool hold = std::exchange(hold_, true);
    for (const auto& [i, r] : now)
        if (const auto it = was.find(i); it == was.end() || it->second != r) set_row(i, by_root(r[0]), r[1], r[2]);
    hold_ = hold;
}

void GridPanel::follow(std::shared_ptr<const ex::OutputSet> old_out, const std::string& old_field,
                       const std::string& old_component) {
    const GridContext c = context_();
    if (!shown_ || !old_out || !c.current) return;
    outputs_ = c.outputs;
    if (nested_) map_was_ = {c.current->root, c.field, c.component};
    const Rows was = table_rows();
    Rows rows = was;
    along(rows, led_, *old_out, c.current, {old_field, old_component}, {c.field, c.component});
    set_rows(was, rows);
    update_merge();
    show(true);
}

// what the map shows of 'o' when the user chose this field and component: the first field where it lacks that one
GridPanel::Shown GridPanel::there(const ex::OutputSet& o, const Shown& own) {
    const auto names = o.field_names();
    if (names.empty()) return own;
    const std::string field = std::find(names.begin(), names.end(), own[0]) != names.end() ? own[0] : names[0];
    return {field, component_there(o, field, own[1])};
}

// (as a row's menu has it)
std::string GridPanel::component_there(const ex::OutputSet& o, const std::string& field, const std::string& component) {
    const auto all = ex::map_components(o, field);
    return all.empty() ? "value" : std::find(all.begin(), all.end(), component) != all.end() ? component : all[0];
}

GridPanel::Shown GridPanel::along(Rows& rows, Led& led, const Step& s) const {
    const Shown old = there(*s.from, s.was), now = there(*s.to, s.now);
    if (rows.empty()) return now;
    std::set<int> its;                           // (that show the map's field; where the next output has it again they show it again)
    for (const auto& [i, r] : rows)
        if (Shown{r[1], r[2]} == old) its.insert(i);
    along(rows, led, *s.from, s.to, old, now);
    if (old != now)
        for (int i : its)
            if (Shown{rows[i][1], rows[i][2]} == now) led['f'].insert(i);
    return now;
}

void GridPanel::go_along(bool nested, const Step& s, Led* led) {
    outputs_ = context_().outputs;
    const Rows was = nested == nested_ ? table_rows() : parked_;
    Rows rows = was;
    if (nested) {                                // (those that showed the map: the user's field, not the one it was opened with in between)
        const Shown shown = there(*s.from, s.was);
        for (auto& [i, r] : rows)
            if (r == map_was_) r = {s.from->root, shown[0], shown[1]};
    }
    const Shown now = along(rows, led ? *led : led_, s);
    if (nested) map_was_ = {s.to->root, now[0], now[1]};
    if (nested != nested_) {
        parked_ = std::move(rows);
        return;
    }
    set_rows(was, rows);
    update_merge();
}

void GridPanel::go_along(json::array& d, const Step& s, Led& led) {
    outputs_ = context_().outputs;
    Rows rows = read_rows(d);
    along(rows, led, s);
    d = rows_json(rows);
}

void GridPanel::go_along(NestedLook& l, const Step& s, Led& led) {
    outputs_ = context_().outputs;
    const Shown now = along(l.rows, led, s);
    l.map = {s.to->root, now[0], now[1]};
}

// The map went over from one output, field and component to others: the rows that showed it go along, the first one where
// none did
void GridPanel::along(Rows& rows, Led& led, const ex::OutputSet& old_out, std::shared_ptr<const ex::OutputSet> now_out, const Shown& old,
                      const Shown& now) const {
    const bool to_output = old_out.root != now_out->root && follow_output(rows, led, old_out, now_out, old, now);
    const bool to_field = old != now && follow_field(rows, led, old, now);
    if (to_output || to_field) return;
    rows[0] = {now_out->root, now[0], component_there(*now_out, now[0], now[1])};
    for (const char kind : {'s', 'z', 't', 'f'}) led[kind] = {0};
}

// of the rows that show what the map showed, those that went along with its last change of this kind, if any
void GridPanel::lead(Led& all, char kind, std::set<int>& rows) {
    std::set<int>& led = all[kind];
    std::set<int> on;
    std::set_intersection(rows.begin(), rows.end(), led.begin(), led.end(), std::inserter(on, on.end()));
    if (!on.empty()) rows = on;
    led = rows;
}

bool GridPanel::follow_field(Rows& all, Led& led, const Shown& old, const Shown& now) const {
    std::set<int> rows;
    for (const auto& [i, r] : all)
        if (Shown{r[1], r[2]} == old && by_root(r[0])) rows.insert(i);
    lead(led, 'f', rows);
    for (int i : rows) {
        auto& r = all[i];
        const auto out = by_root(r[0]);
        const auto names = out->field_names();
        if (std::find(names.begin(), names.end(), now[0]) != names.end()) r = {r[0], now[0], component_there(*out, now[0], now[1])};
    }
    return !rows.empty();
}

// Another simulation: its panels each at their own redshift there (the nearest it has); another redshift, or else type:
// the panels of the old one. What the map did not change stays the panel's own; one without such an output stays as it is
bool GridPanel::follow_output(Rows& all, Led& led, const ex::OutputSet& old, std::shared_ptr<const ex::OutputSet> now, const Shown& old_field,
                              const Shown& now_field) const {
    const auto type = [](const ex::OutputSet& o) { return std::pair(o.prefix, o.estimator_label()); };
    const char kind = group_of(old) != group_of(*now) ? 's' : snap_key(old) != snap_key(*now) ? 'z' : 't';
    std::set<int> rows;
    for (const auto& [i, r] : all)
        if (const auto o = by_root(r[0]); o && group_of(*o) == group_of(old) &&
                                          (kind == 's' || (kind == 'z' ? snap_key(*o) == snap_key(old) : type(*o) == type(old))))
            rows.insert(i);
    lead(led, kind, rows);
    for (int i : rows) {
        auto& r = all[i];
        const auto out = by_root(r[0]);
        const ex::OutputSet& o = *out;
        const bool with_map = snap_key(o) == snap_key(old);
        const auto want = type(o) == type(old) ? type(*now) : type(o);
        std::shared_ptr<const ex::OutputSet> to;
        double far = INFINITY;
        for (const auto& x : outputs_) {
            if (group_of(*x) != group_of(*now) || type(*x) != want) continue;
            const bool by_z = kind == 's' && !with_map && o.redshift && x->redshift;
            const double d = by_z ? std::fabs(*x->redshift - *o.redshift)
                             : snap_key(*x) == snap_key(with_map ? *now : o) ? 0.0 : INFINITY;
            if (d < far) to = x, far = d;
        }
        if (with_map && want == type(*now)) to = now;
        if (!to) continue;
        const Shown shown{r[1], r[2]};
        const auto names = to->field_names();
        const auto has = [&names](const std::string& f) { return std::find(names.begin(), names.end(), f) != names.end(); };
        if (has(shown[0])) r = {to->root, shown[0], component_there(*to, shown[0], shown[1])};
        else if (shown == old_field && has(now_field[0])) r = {to->root, now_field[0], component_there(*to, now_field[0], now_field[1])};
    }
    return !rows.empty();
}

// ---- showing it
std::optional<GridRequest> GridPanel::request() const {
    const GridContext c = context_();
    if (!c.current) return std::nullopt;
    GridRequest q;
    const auto [rows, cols] = dims();
    bool any = false;
    for (int i = 0; i < rows * cols; i++) {
        auto p = row(i);
        if (p) {
            if (c.look) c.look(*p);
            // a panel of the map's own output shows the map's slice stack at its cell, for a field the stack holds;
            // any other panel the grid's slice
            if (!c.stack.empty() && c.current->dim == 3 && p->out->root == c.current->root) {
                try {
                    const auto st = ex::open_stack(c.stack);
                    const std::string held = ex::stack_field_of(p->field);
                    if (!held.empty() && st->has(held)) p->hires = GridHires{c.stack, c.stack_k};
                } catch (const std::exception&) {
                }
            }
            if (panel_voids) p->voids = panel_voids(p->out);
            any = true;
        }
        q.panels.push_back(p);
    }
    if (!any) return std::nullopt;
    q.rows = rows, q.cols = cols;
    q.axis = c.axis;
    const ex::OutputSet& cur = *c.current;
    // (a stack shown: 'index' is the grid's cell holding the stack's plane, 'at' the plane's own place)
    q.rel = cur.n <= 1 || cur.dim == 2 ? 0.5 : double(c.index) / double(cur.n - 1);
    q.position = cur.dim == 3 ? cur.lo()[size_t(c.axis)] + (double(c.index) + 0.5) * cur.length()[size_t(c.axis)] /
                                                               double(cur.n)
                              : 0.0;
    if (!c.stack.empty() && cur.dim == 3) q.at = c.stack_pos;
    q.smooth_mpc = c.smooth_mpc;
    q.gradient = c.gradient;
    // in 3D only when every panel of the map's field can be (else all in 2D: one colour range, one smoothing)
    q.smooth3d = c.smooth3d;
    q.cube_range = c.cube_range, q.cube_kept = c.cube_kept, q.coarse = c.coarse, q.reads = c.reads;
    q.current = c.current, q.index = c.index, q.stack = c.stack, q.stack_k = c.stack_k;
    if (q.smooth3d)
        for (const auto& p : q.panels)
            if (p && p->field == c.field &&
                !ex::smooth3d_why(*p->out, p->field, c.gradient, false, p->out->smooth_cells(q.smooth_mpc), p->vectors ? 2 : 1).empty())
                q.smooth3d = false;
    q.shared = shared();
    q.zoom = zoom_request(rows, cols, q.axis);
    if (!q.zoom) q.part = c.part;
    q.merged = merge_->isChecked() && merge_->isEnabled() && !q.zoom;
    q.contours = c.contours;
    q.detail = c.detail;
    // the map's slab, as thick in Mpc on every panel's grid (a square's own evaluation is of one plane)
    q.position_text = c.position;
    if (c.thickness > 1 && cur.dim == 3 && !(q.zoom && q.zoom->kind != "view")) {
        const double part = double(c.thickness) / double(cur.n);          // ... in Mpc, or in parts of the box
        for (auto& p : q.panels) {
            if (!p || p->hires || p->out->dim != 3 || !ex::average_why_not(p->field).empty()) continue;
            const double of = cur.box && p->out->box ? part * cur.length()[size_t(q.axis)] / p->out->length()[size_t(q.axis)] : part;
            p->thickness = std::clamp<int64_t>(std::llround(of * double(p->out->n)), 1, p->out->n);
            q.position_text = c.slab;
        }
    }
    if (dress) dress(q);
    return q;
}

void GridPanel::show(bool on) {
    if (hold_) return;
    if (!on) {
        if (shown_) leave();
        return;
    }
    if (shown_ && std::exchange(rows_moved_, false) && rows_changed) rows_changed();
    const GridContext c = context_();
    if (!c.current) return;
    outputs_ = c.outputs;
    if (zoom_on()) {                             // another slice axis is another plane: its squares start over
        const auto [rows, cols] = dims();
        zoom_rels(rows * cols, c.axis);
    }
    auto q = request();
    if (!q) {
        const char* why = "⚠ No panel has an output: choose one in the table";
        if (nested_) gz_note_ = why, gz_say();
        else state_->setText(QString::fromUtf8(why));
        if (shown_) leave();
        return;
    }
    if (!shown_ || shown_nested_ != nested_) {
        if (!shown_ && opening) opening();
        shown_ = true;
        shown_nested_ = nested_;
        if (on_shown) on_shown();
        q = request();                           // (the controls are the grid's by now)
        if (!q) return;
    }
    if (q->zoom) {                               // the values its squares have, or wait for
        gz_attach(*q);
        gz_trim();
        gz_say();
    }
    submit(*q);
}

void GridPanel::refresh() {
    if (shown_) show(true);
}

bool GridPanel::any_panel(const std::function<bool(const GridPanelSpec&)>& can) const {
    const GridContext c = context_();
    const auto [rows, cols] = dims();
    for (int i = 0; i < rows * cols && i < table_->rowCount(); i++)
        if (auto p = row(i)) {
            if (c.look) c.look(*p);
            if (can(*p)) return true;
        }
    return false;
}

bool GridPanel::whole() const {
    if (!last_) return false;
    const auto there = [](const auto& of) { return std::count_if(of.begin(), of.end(), [](const auto& p) { return bool(p); }); };
    return there(last_->panels) >= there(last_->req.panels) &&        // (one still read is a cell without a panel)
           std::none_of(last_->panels.begin(), last_->panels.end(), [](const auto& p) { return p && (!p->stand_in.empty() || p->range_waits); });
}

std::optional<GridPanelInfo> GridPanel::range_of(const std::string& field, const std::string& component) const {
    if (whole())                                 // (else of a coarse panel, or a slice's where the cube's is on its way)
        for (const auto& p : last_->panels)
            if (p && p->field == field && p->component == component) return p;
    return std::nullopt;
}

void GridPanel::undress() {
    dress = {};
    refresh();
}

void GridPanel::leave() {
    shown_ = false;
    if (nested_) swap(false);                    // (its panels wait for the next look)
    gz_say();
    left_ = serial_++;                           // a picture in flight is not shown, nor made any further
    last_.reset();
    {
        std::lock_guard<std::mutex> l(m_);
        pending_.reset();
        newer_ = gone_ = true;
    }
    cv_.notify_all();
    busy_ = false;
    came_from_.reset();
    QuietWork::app().want("grid", {}, kQuietRank);
    if (on_leave) on_leave();
}

void GridPanel::submit(GridRequest q) {
    QuietWork::app().touched();
    q.serial = ++serial_;
    q.geom = context_().geom;
    if (const QColor window = QApplication::palette().color(QPalette::Active, QPalette::Window); window.lightness() < 128)
        q.ground = {uint8_t(window.red()), uint8_t(window.green()), uint8_t(window.blue())};
    submitted_ = q.serial;
    {
        std::lock_guard<std::mutex> l(m_);
        pending_ = std::move(q);
        newer_ = true;
        gone_ = false;
    }
    busy_ = true;
    submitted_at_.start();
    cv_.notify_all();
    if (asked) asked();
}

std::optional<double> GridPanel::waited() const {
    if (!shown_ || !busy_ || (last_ && last_->req.serial == submitted_)) return std::nullopt;
    return double(submitted_at_.elapsed()) / 1000;
}

namespace {

// the picture of the panels found so far; a cell without its own as in the picture before ('was', 'before'), if any
static std::optional<GridResult> so_far(const GridRequest& asked, std::vector<FoundPanel> found, const GridRequest* was,
                                        const std::vector<FoundPanel>& before) {
    GridRequest q = asked;
    q.contours = false;
    for (size_t k = 0; k < found.size(); k++) {
        if (!q.panels[k]) continue;
        q.panels[k]->lines = false;
        if (found[k].pl) {
            found[k].range_waits = q.cube_range && !q.panels[k]->fixed && !q.panels[k]->versus && !found[k].cube && found[k].stand_in.empty();
            continue;
        }
        found[k].stand_in = "nothing";
        found[k].ext = plane_box(*q.panels[k]->out, q.axis_of(*q.panels[k]));
        const auto& p = was && k < before.size() ? was->panels[k] : q.panels[k];
        if (!was || !p || k >= before.size() || !before[k].pl) {
            if (q.zoom) return std::nullopt;                      // (its squares are drawn on all of its panels)
            continue;
        }
        const bool same = p->out == q.panels[k]->out && p->field == q.panels[k]->field && p->shows() == q.panels[k]->shows() && p->versus == q.panels[k]->versus;
        if (q.zoom && !same) return std::nullopt;
        found[k] = before[k];
        found[k].stand_in = "before";
        if (!same) q.panels[k] = p;
        else if (!q.panels[k]->level || !p->level || q.panels[k]->level->field != p->level->field) found[k].level.reset();
    }
    GridResult r = draw_grid(q, found, {}, nullptr);
    r.req = asked;
    r.lines_pending = true;
    return r;
}

}  // namespace

// The worker: finds the panels of the request (PanelFinder) and draws them. A picture that takes longer than kPatience is shown as
// it comes: each panel once its plane is there, before that from its coarse copy, or as its cell was; the panels' labels
// say so, and its contour lines and its colours' whole-cube range come with the whole picture. A newer request takes
// over at once, one of another slice alone after kStep (the pictures of a key held show as they come).
void GridPanel::loop() {
    using clock = std::chrono::steady_clock;
    constexpr std::chrono::milliseconds kPatience{50}, kStep{250};
    PanelFinder finder([this] {
        {
            std::lock_guard<std::mutex> l(m_);
            moved_ = true;
        }
        cv_.notify_all();
    });
    std::shared_ptr<const GridRequest> was;          // the last picture's request and its panels
    std::vector<FoundPanel> before;
    clock::time_point waits{};                       // since when the person waits for a picture
    bool waiting = false;
    for (;;) {
        GridRequest next_one;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || pending_ || gone_; });
            if (stop_) return;
            if (!pending_) {                         // (the map took its place)
                gone_ = false;
                l.unlock();
                finder.want({});
                was.reset(), before.clear();
                waiting = false;
                continue;
            }
            next_one = std::move(*pending_);
            pending_.reset();
            newer_ = false;
        }
        const auto taken = clock::now();
        if (!waiting) waits = taken, waiting = true;
        auto r = std::make_shared<GridResult>();
        const std::string alike = but_slice(next_one);
        std::shared_ptr<const GridRequest> q;
        try {
            if (next_one.prepare) std::exchange(next_one.prepare, {})(next_one);
            q = std::make_shared<const GridRequest>(std::move(next_one));
            // ---- its panels
            auto own = panel_tasks(q), meanwhile = coarse_tasks(own);
            PanelFinder::Tasks all = own;
            all.insert(all.end(), meanwhile.begin(), meanwhile.end());
            finder.want(all);
            std::copy_n(all.begin(), own.size(), own.begin());
            std::copy_n(all.begin() + std::ptrdiff_t(own.size()), own.size(), meanwhile.begin());
            const bool same_cells = was && was->rows == q->rows && was->cols == q->cols && was->axis == q->axis && bool(was->zoom) == bool(q->zoom);
            std::vector<FoundPanel> found(own.size());
            std::vector<int> shown(own.size(), 0);   // what the picture on screen has of each: 1 its coarse copy, 2 its plane
            auto next = std::max(waits + kPatience, taken);
            bool left = false;
            for (;;) {
                bool all_done = true;
                std::vector<int> have(own.size(), 0);
                for (size_t k = 0; k < own.size(); k++) {
                    if (!own[k]) continue;
                    const auto s = finder.see(*own[k]);
                    if (s.error) std::rethrow_exception(s.error);
                    all_done = all_done && s.done;
                    if (s.found) found[k] = *s.found, have[k] = 2;
                    else if (meanwhile[k])
                        if (const auto c = finder.see(*meanwhile[k]); c.done && c.found && !c.error) found[k] = *c.found, have[k] = 1;
                }
                if (all_done) break;
                const bool more = have != shown;
                if (more && clock::now() >= next) {
                    if (auto now = so_far(*q, found, same_cells ? was.get() : nullptr, before))
                        show_picture(std::make_shared<GridResult>(std::move(*now)));
                    shown = have;
                    next = clock::now() + kPatience;
                    continue;
                }
                std::unique_lock<std::mutex> l(m_);
                const auto due = [this] { return stop_ || gone_ || pending_ || moved_; };
                if (pending_ && !stop_ && !gone_ && !q->zoom && clock::now() < taken + kStep && but_slice(*pending_) == alike) {
                    // (the slice is being stepped: this picture first when it is there soon)
                    const auto until = more ? std::min(next, taken + kStep) : taken + kStep;
                    cv_.wait_until(l, until, [this] { return stop_ || gone_ || moved_; });
                } else if (more) {
                    cv_.wait_until(l, next, due);
                } else {
                    cv_.wait(l, due);
                }
                moved_ = false;
                if (stop_) return;
                left = gone_ || (pending_ && (q->zoom || clock::now() >= taken + kStep || but_slice(*pending_) != alike));
                if (left) break;
            }
            if (left) continue;
            // ---- the picture (without its lines while they are made)
            std::function<void(const GridResult&)> first;
            if (!Env::flag("LAMINA_NO_QUICK_LINES"))
                first = [this](const GridResult& f) { show_picture(std::make_shared<GridResult>(f)); };
            *r = draw_grid(*q, found, first, &newer_);
            was = q, before = std::move(found);
        } catch (const std::exception& e) {
            r->req = q ? *q : next_one;
            r->error = e.what();
        }
        waiting = false;
        if (!r->lines_pending) show_picture(r);        // (else cut short for a newer one)
    }
}

// (the worker's thread) a picture made: shown by the screen's thread
void GridPanel::show_picture(std::shared_ptr<GridResult> r) {
    QMetaObject::invokeMethod(
        this,
        [this, r] {
            bool more;
            {
                std::lock_guard<std::mutex> l(m_);
                more = pending_.has_value();
            }
            if (r->req.serial != serial_) {          // a newer one follows (or the grid was left)
                // still busy while a newer request is on its way: the worker may have taken it already (no longer
                // pending), and a test reading the grid then saw this stale picture's panels with the newer
                // request's notes (the Linux CI's t_qt_grid_point: 'magnified' beside 'point values in 0.0 s')
                // (one asked for before the grid was left has no picture to come)
                busy_ = more || (submitted_ > left_ && r->req.serial < submitted_);
                // (while the slice is stepped each picture shows as it comes; not a nested zoom's, whose squares are
                // evaluated for the newest)
                if (!shown_ || r->req.serial <= left_ || r->req.zoom || !r->error.empty()) return;
            } else {
                busy_ = more || r->lines_pending;
                if (!shown_) return;
            }
            if (!r->error.empty()) {
                state_->setText(qs("⚠ Figure not made: " + r->error));
                leave();
                return;
            }
            last_ = r;
            const int n = r->shown;
            int hires = 0;
            std::string hi_text;
            for (const auto& p : r->panels)
                if (p && p->hires) hires++;
            if (hires) {
                for (const auto& p : r->req.panels)
                    if (p && p->hires) {
                        try {
                            const auto st = ex::open_stack(p->hires->data);
                            const std::string what =
                                fmt("%lld×%lld ", (long long)st->nu, (long long)st->nv) + ex::stack_kind(*st);
                            hi_text = hires < n ? fmt("; %d on the hi-res slice (", hires) + what + ")"
                                                : "; on the hi-res slice (" + what + ")";
                        } catch (const std::exception&) {
                        }
                        break;
                    }
            }
            // (panels that follow something each have a slice of their own)
            const bool apart = std::any_of(r->req.panels.begin(), r->req.panels.end(), [&](const auto& p) {
                return p && p->place && (r->req.axis_of(*p) != r->req.axis || std::fabs(p->place->centre[size_t(r->req.axis)] - r->req.position) > 0.51 * p->out->cell(r->req.axis));
            });
            if (!nested_)
                state_->setText(qs(fmt("%d panel%s", n, n == 1 ? "" : "s") +
                                   (apart || r->req.position_text.empty() ? "" : " at " + r->req.position_text) + hi_text));
            if (on_result) on_result(r);
            if (!busy_) look_ahead(*r);
        },
        Qt::QueuedConnection);
}

// The slices beside the one shown, made in the quiet into the memo (QuietWork): the next one the way the last step went,
// then the one on the other side
void GridPanel::look_ahead(const GridResult& now) {
    static constexpr int64_t kMostAhead = int64_t(7e8);            // what one of them may read (bytes)
    const GridRequest& q = now.req;
    std::vector<QuietWork::Job> jobs;
    const bool stack = !q.stack.empty();
    const int64_t at = stack ? q.stack_k : q.index;
    if (came_from_ && at != *came_from_ && std::llabs(at - *came_from_) <= 10) stepped_ = at - *came_from_;
    else if (!came_from_ || at != *came_from_) stepped_ = 1;
    came_from_ = at;
    // (not when three pictures' planes are more than is kept: the slice shown would go for them)
    double bytes = 0;
    for (const auto& p : now.save)
        if (p) bytes += double(std::max<int64_t>(p->of_n[0] * p->of_n[1], p->n0 * p->n1) + now.tile * now.tile_h) * sizeof(double);
    if (q.current && q.current->dim == 3 && 3 * bytes < g_grid_memo.room()) {
        const ex::OutputSet& o = *q.current;
        const size_t a = size_t(q.axis);
        for (const int64_t by : {stepped_, -stepped_}) {
            GridRequest b = q;
            try {
                if (stack) {
                    b.stack_k = q.stack_k + by;
                    const auto st = ex::open_stack(q.stack);
                    if (b.stack_k < 0 || b.stack_k >= st->slices) continue;
                    b.at = ex::stack_position(q.stack, b.stack_k, q.axis);
                    b.index = ex::stack_grid_index(o, q.stack, b.stack_k, q.axis);
                } else {
                    b.index = q.index + by;
                    if (b.index < 0 || b.index >= o.n) continue;
                }
            } catch (const std::exception&) {
                continue;
            }
            b.rel = o.n <= 1 ? 0.5 : double(b.index) / double(o.n - 1);
            b.position = o.lo()[a] + (double(b.index) + 0.5) * o.length()[a] / double(o.n);
            for (auto& p : b.panels) {
                if (!p) continue;
                if (p->hires) p->hires->k = b.stack_k;
                if (p->place && b.axis_of(*p) == b.axis) {   // (moves with the slice, a panel at another redshift too)
                    double& c = p->place->centre[a];
                    const double lo = p->out->lo()[a], len = p->out->length()[a];
                    c += b.position - q.position;
                    if (p->out->wraps() && len > 0) c -= len * std::floor((c - lo) / len);
                }
                p->evaluated.reset();                        // (this slice's own)
                p->voids.reset();
            }
            jobs.push_back({std::to_string(stack ? b.stack_k : b.index),
                            [b](const std::atomic<bool>& stop) {
                                int64_t bytes = 0;               // (a slice that takes a long read is not made ahead)
                                std::set<std::string> counted;   // (a plane that several panels show is read once)
                                for (const auto& p : b.panels) {
                                    if (!p || (p->hires && !has_place(b, *p)) || p->out->dim != 3 || !b.reads) continue;
                                    const int64_t idx = panel_index(b, *p);
                                    for (const GridPanelSpec& x : of_outputs(*p))
                                        if (const std::string key = grid_plane_key(b, x, idx); !g_grid_memo.get<PanelPlane>(key) && counted.insert(key).second) {
                                            const auto one = b.reads(b, x, idx);
                                            if (!one || (bytes += *one) > kMostAhead) return;
                                        }
                                }
                                for (const auto& p : b.panels)
                                    if (p && !stop) find_panel(b, *p);
                                if (!stop) make_grid(b, {}, &stop);
                            }});
        }
    }
    QuietWork::app().want("grid", std::move(jobs), kQuietRank);
}

std::string GridPanel::readout(int x, int y) const {
    if (!last_ || x < 0 || y < 0 || last_->tile <= 0) return "";
    const GridResult& r = *last_;
    const int col = x / (r.tile + r.gap), row = y / (r.tile_h + r.gap), px = x % (r.tile + r.gap), py = y % (r.tile_h + r.gap);
    const size_t k = size_t(row * r.req.cols + col);
    if (col >= r.req.cols || px >= r.tile || py >= r.tile_h || k >= r.save.size() || !r.save[k] || !r.panels[k]->stand_in.empty()) return "";
    const GridSavePanel& p = *r.save[k];
    const std::array<int64_t, 2> n{p.n0, p.n1}, at{int64_t(px) * p.n0 / r.tile, p.n1 - 1 - int64_t(py) * p.n1 / r.tile_h};
    const double v = (*p.plane)[size_t(at[0] * p.n1 + at[1])];
    std::array<double, 2> place{};
    std::array<int64_t, 3> cell{0, 0, 0};
    if (p.dim == 3) cell[size_t(3 - (p.names[0][0] - 'x') - (p.names[1][0] - 'x'))] = p.index;      // (the axis across it)
    std::array<int64_t, 2> own{0, 0};
    for (size_t j = 0; j < 2; j++) {             // the centre of the plane's own cell there
        const double lo = p.of_ext[2 * j], len = p.of_ext[2 * j + 1] - lo;
        place[j] = p.origin[j] + p.ext[2 * j] + (double(at[j]) + 0.5) / double(n[j]) * (p.ext[2 * j + 1] - p.ext[2 * j]);
        if (!p.of_n[j]) continue;
        if (r.panels[k]->place) place[j] -= len * std::floor((place[j] - lo) / len);      // (over the box's edge)
        own[j] = std::clamp<int64_t>(int64_t(std::floor((place[j] - lo) / len * double(p.of_n[j]))), 0, p.of_n[j] - 1);
        place[j] = lo + (double(own[j]) + 0.5) * len / double(p.of_n[j]);
        cell[size_t(p.names[j][0] - 'x')] = own[j];
    }
    std::string where;
    if (r.req.panels[k] && r.req.panels[k]->ground) where = "";         // (values between the cells)
    else if (p.of_n[0] && p.hires) where = fmt("stack cell (%lld, %lld)", (long long)own[0], (long long)own[1]);
    else if (p.of_n[0]) where = fmt("cell (%lld, %lld", (long long)cell[0], (long long)cell[1]) + (p.dim == 3 ? ", " + std::to_string(cell[2]) + ")" : ")");
    const GridPanelSpec* two = !r.req.zoom && r.req.panels[k] && r.req.panels[k]->versus ? &*r.req.panels[k] : nullptr;
    return readout_text(p.names[0][0], place[0], p.names[1][0], place[1], p.box, where,
                        two ? difference_text(*two, v) : value_text(v, r.panels[k]->field, r.panels[k]->component, p.dim, p.log));
}

std::optional<std::pair<int, std::array<double, 2>>> GridPanel::place_at(double x, double y) const {
    if (!last_ || !(x >= 0) || !(y >= 0) || last_->tile <= 0) return std::nullopt;
    const GridResult& r = *last_;
    const int col = int(x) / (r.tile + r.gap), row = int(y) / (r.tile_h + r.gap);
    const double u = (x - col * (r.tile + r.gap)) / r.tile, v = (y - row * (r.tile_h + r.gap)) / r.tile_h;
    const size_t k = size_t(row * r.req.cols + col);
    if (col >= r.req.cols || u >= 1 || v >= 1 || k >= r.save.size() || !r.save[k]) return std::nullopt;
    const auto& e = r.save[k]->ext;
    return std::pair{r.save[k]->step, std::array<double, 2>{e[0] + u * (e[1] - e[0]), e[3] - v * (e[3] - e[2])}};
}

// the lines of the picture shown, when still being made, waited for (a saved picture draws what is shown)
void GridPanel::finish_lines() {
    QElapsedTimer t;
    t.start();
    while (shown_ && busy_ && last_ && last_->lines_pending && t.elapsed() < 120000) {
        QApplication::processEvents(QEventLoop::AllEvents, 5);
        QThread::msleep(1);
    }
}

json::array GridPanel::standing_in() const {
    json::array out;
    if (last_ && shown_)
        for (const auto& p : last_->panels) out.emplace_back(p ? p->stand_in : std::string());
    return out;
}

json::object GridPanel::dump() const {
    json::object d;
    d["shown"] = shown_;
    d["busy"] = busy_;
    d["layout"] = ss(layout_->currentData().toString());
    d["state"] = ss(state_->text());
    d["shared"] = shared();
    d["merge"] = merge_->isChecked();
    d["merge_enabled"] = merge_->isEnabled();
    d["table_spare"] = table_->viewport()->height() - table_->verticalHeader()->length();
    d["zoom"] = zoom_on();
    d["nested_layout"] = ss(zoom_layout_->currentData().toString());
    d["zoom_rel"] = [&] {
        json::object o;
        for (const auto& [k, v] : zoom_rel_) o[std::to_string(k)] = json::array{v[0], v[1], v[2], v[3]};
        return o;
    }();
    d["zoom_queue"] = int64_t(gz_queue_.size());
    d["zoom_running"] = gz_running_ ? json::value(gz_running_->job.step) : json::value(nullptr);
    d["zoom_kept"] = int64_t(gz_store_.size());
    d["zoom_text"] = ss(zoom_line_->text());
    json::array rows;
    const auto [nr, nc] = dims();
    for (int i = 0; i < nr * nc && i < table_->rowCount(); i++) {
        json::array r;
        for (int c = 0; c < 5; c++) r.push_back(json::value(ss(cell(i, c)->currentText())));
        r.push_back(json::value(ss(cell(i, C_TYPE)->currentData().toString())));
        rows.push_back(r);
    }
    d["rows"] = rows;
    json::array sims;                             // the first row's Simulation menu
    if (table_->rowCount() > 0)
        for (int k = 0; k < cell(0, C_SIM)->count(); k++) sims.emplace_back(ss(cell(0, C_SIM)->itemText(k)));
    d["sims"] = sims;
    if (last_ && shown_) {
        const GridResult& r = *last_;
        json::array panels;
        for (const auto& p : r.panels) {
            if (!p) {
                panels.push_back(nullptr);
                continue;
            }
            json::object o{{"root", p->root},   {"field", p->field}, {"component", p->component},
                           {"index", p->index}, {"n", p->n},         {"lo", p->lo},
                           {"hi", p->hi},       {"log", p->log},     {"hires", p->hires},
                           {"thickness", p->thickness},
                           {"n0", p->n0},       {"n1", p->n1},       {"voids", p->voids},
                           {"step", p->step},   {"zoom_shown", p->zoom_shown}};
            if (!p->versus.empty()) o["versus"] = p->versus;
            if (p->region) o["region"] = json::array{(*p->region)[0], (*p->region)[1], (*p->region)[2], (*p->region)[3]};
            if (p->cells) o["cells"] = json::array{(*p->cells)[0], (*p->cells)[1], (*p->cells)[2], (*p->cells)[3]};
            if (p->place) {
                const GridPlace& at = *p->place;
                o["place"] = json::object{{"centre", json::array{at.centre[0], at.centre[1], at.centre[2]}}, {"half", at.half},
                                          {"frame", json::array{at.frame[0], at.frame[1], at.frame[2]}}, {"axis", at.axis}};
                o["level_lines"] = p->level_lines;
            }
            panels.push_back(o);
        }
        d["panels"] = panels;
        d["title"] = r.save_title;
        d["traced"] = r.traced;
        d["size"] = json::array{r.w, r.h, r.tile, r.gap};
        d["tile_h"] = r.tile_h;
        json::array labels;
        json::array bars, ticks;                  // each panel's own colour bar (null: none), and what is written under it
        for (const auto& l : r.labels) {
            labels.push_back(json::value(ss(l.text)));
            bars.push_back(l.cmap.empty() ? json::value(nullptr) : json::value(json::array{l.lo, l.hi, l.log, json::value(ss(l.unit))}));
            json::array texts;
            if (!l.cmap.empty())
                for (const auto& [_, text] : l.ticks()) texts.push_back(json::value(text));
            ticks.push_back(texts);
        }
        d["labels"] = labels;
        d["bars"] = bars, d["bar_ticks"] = ticks;
        d["bar"] = r.bar ? json::value(json::array{r.bar_lo, r.bar_hi, json::value(r.bar_label)}) : json::value(nullptr);
        d["contour_layers"] = int64_t(r.contours.size());
        json::array vectors;                      // each panel of vectors' arrows, how many and their blocks (picture pixels)
        for (const auto& a : r.vectors) vectors.push_back(json::array{int64_t(a.x.size()), a.spacing});
        d["vectors"] = vectors;
        d["void_shapes"] = int64_t(r.voids.shapes.size());
        d["void_marks"] = int64_t(r.voids.marks.size());
        if (r.links) {
            json::array rects, lines;
            for (const auto& x : r.links->rects) rects.push_back(json::array{x[0], x[1], x[2], x[3]});
            for (const auto& x : r.links->lines) lines.push_back(json::array{x[0], x[1], x[2], x[3]});
            d["links"] = json::object{{"rects", rects}, {"lines", lines}, {"T", r.links->T}, {"gap", r.links->gap}};
        }
        // the picture's pixels at each tile's centre (tests: the colours of the shown values)
        json::array centres;
        for (int k = 0; k < r.req.rows * r.req.cols; k++) {
            const int x = (k % r.req.cols) * (r.tile + r.gap) + r.tile / 2, y = (k / r.req.cols) * (r.tile_h + r.gap) + r.tile_h / 2;
            const size_t o = (size_t(y) * size_t(r.w) + size_t(x)) * 3;
            centres.push_back(json::array{r.rgb[o], r.rgb[o + 1], r.rgb[o + 2]});
        }
        d["centres"] = centres;
    }
    return d;
}

}  // namespace lamina::app
