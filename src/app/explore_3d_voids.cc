// The Explore tab's 3D page (explore_3d_ui.h): the voids: the menu, those drawn, the close-up on one.
#include "explore_3d_ui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QEvent>
#include <QFontMetrics>
#include <QLabel>
#include <QListView>
#include <QObject>
#include <QSignalBlocker>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/view3d.h"
#include "explore_3d_make.h"
#include "explore_3d_voids.h"
#include "explore_rows.h"
#include "explore_tab.h"
#include "text.h"
#include "view3d_draw.h"
#include "view3d_ui.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ps = lamina::explore::presets;

namespace {

constexpr double kMarkCells = 1.5;           // a void without an ellipsoid: a sphere of this many cells (its mark)
constexpr double kOneVoidReach = 1.75;       // the flow out of one void: the window's half side, in the void's radii

}  // namespace

QComboBox* VoidMenu::combo() {
    auto* box = new QComboBox;
    box->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    box->setMinimumContentsLength(18);
    box->setModel(new VoidMenu(box));
    if (auto* v = qobject_cast<QListView*>(box->view())) v->setUniformItemSizes(true);
    return box;
}

std::string VoidMenu::key(const std::vector<Line>& first, const VoidSource3D* of, std::optional<int64_t> also) {
    std::string key;
    if (of) {
        uint64_t rows = 1469598103934665603ULL;        // (of which voids, not only how many: FNV-1a)
        for (const int64_t k : of->rows) rows = (rows ^ uint64_t(k)) * 1099511628211ULL;
        key = of->key + "|" + (of->ellipsoids ? "e" : of->largest ? "l" : "s") + "|" + std::to_string(of->rows.size()) + "|" + std::to_string(rows);
        if (also && std::find(of->rows.begin(), of->rows.end(), *also) == of->rows.end()) key += "|" + std::to_string(*also);
    }
    for (const Line& l : first) key += "|" + ss(l.text);
    return key;
}

void VoidMenu::set(QComboBox* box, std::vector<Line> first, const VoidSource3D* of, std::optional<int64_t> also, const std::function<int()>& at) {
    const QSignalBlocker quiet(box);
    std::string now = key(first, of, also);
    if (now == key_) {
        box->setCurrentIndex(at());
        return;
    }
    beginResetModel();
    key_ = std::move(now);
    first_ = std::move(first), cat_ = of ? of->cat : nullptr, rows_ = of ? of->rows : std::vector<int64_t>();
    if (cat_ && also && std::find(rows_.begin(), rows_.end(), *also) == rows_.end()) rows_.push_back(*also);
    ellipsoids_ = of && of->ellipsoids, largest_ = of && of->largest, sorted_ = false;
    endResetModel();
    box->setCurrentIndex(at());
    const QFontMetrics fm = box->fontMetrics();      // (a line is read in full)
    int widest = fm.horizontalAdvance(qs(longest()));
    for (const Line& l : first_) widest = std::max(widest, fm.horizontalAdvance(l.text));
    box->setMinimumWidth(std::min(widest, 40 * fm.averageCharWidth()) + 40);
}

QVariant VoidMenu::data(const QModelIndex& at, int role) const {
    if (role == Qt::EditRole) role = Qt::DisplayRole;         // (macOS: its own menu asks for this one)
    if (!at.isValid() || at.row() >= rowCount()) return {};
    if (const size_t i = size_t(at.row()); i < first_.size())
        return role == Qt::DisplayRole ? QVariant(first_[i].text) : role == Qt::UserRole && first_[i].data ? QVariant(qlonglong(*first_[i].data)) : QVariant();
    in_order();
    const int64_t k = rows_[size_t(at.row()) - first_.size()];
    return role == Qt::DisplayRole ? QVariant(qs(line(k))) : role == Qt::UserRole ? QVariant(qlonglong(k)) : QVariant();
}

Qt::ItemFlags VoidMenu::flags(const QModelIndex& at) const {
    if (at.isValid() && size_t(at.row()) < first_.size() && !first_[size_t(at.row())].data) return Qt::NoItemFlags;
    return QAbstractListModel::flags(at);
}

int VoidMenu::place(int64_t k) const {                          // of a void in the menu (-1: not in it)
    in_order();
    const auto it = std::find(rows_.begin(), rows_.end(), k);
    return it == rows_.end() ? -1 : int(first_.size()) + int(it - rows_.begin());
}

std::string VoidMenu::longest() const {                         // the first of the lines with the most letters
    const auto digits = [](double v) { return v < 10 ? 1 : 1 + int(std::log10(v)); };
    int64_t at = -1;
    int most = 0;
    in_order();
    for (const int64_t k : rows_) {
        const double r = radius(k);
        const int n = digits(double(k)) + (std::isfinite(r) ? 20 + digits(r) : 12) + (std::isfinite(cat_->delta[size_t(k)]) ? 20 : 0) + (cat_->delta[size_t(k)] < 0 ? 3 : 0);
        if (n > most) most = n, at = k;
    }
    return at < 0 ? "" : line(at);
}

std::string VoidMenu::line(int64_t k) const {
    const double r = radius(k);
    char b[48];
    std::snprintf(b, sizeof b, "%s %.2f Mpc", ellipsoids_ ? "R_ell" : ex::sphere_name(*cat_, largest_).c_str(), r);
    std::string t = "void " + std::to_string(k) + " · " + (std::isfinite(r) ? b : ellipsoids_ ? "no ellipsoid" : "no " + ex::sphere_name(*cat_, largest_));
    if (std::isfinite(cat_->delta[size_t(k)])) t += " · " + ex::depth_text(cat_->delta[size_t(k)]);
    return t;
}

void VoidMenu::in_order() const {
    if (std::exchange(sorted_, true)) return;
    std::vector<std::pair<double, int64_t>> by;
    by.reserve(rows_.size());
    for (const int64_t k : rows_) by.emplace_back(std::isfinite(radius(k)) ? radius(k) : -1, k);
    std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < by.size(); i++) rows_[i] = by[i].second;
}

void View3DPanel::voids_changed() {
    if (const auto* p = ps::find(preset()); shown_ && ((p && (p->voids || *p->table)) || aside_)) request();     // (waiting for them)
    pick_again();
    if (shown_) build_voids();
    else fill_list();
}

void View3DPanel::pick_again() {
    const auto vs = shown_ && close_ && voids ? voids() : std::nullopt;
    if (vs && vs->key == close_->key && !vs->ticked && !vs->picked && pick_void) pick_void(close_->row);
}

void View3DPanel::voids_noted() {
    fill_list();
    if (const auto* p = ps::find(preset()); p && p->voids && shown_ && !busy_ && !res_ && void_state && !void_state().empty() &&
        fits(out_)) {
        v3_->message = qs(sentence(void_words()));
        v3_->update();
    }
}

void View3DPanel::tables_stopped() {
    if (table_asked_.empty() || !shown_ || res_) return;
    table_asked_.clear();
    v3_->message = "Stopped for the job: choose the preset again";
    v3_->update();
}

bool View3DPanel::eventFilter(QObject* w, QEvent* e) {
    if (w == void_ && e->type() == QEvent::Show && list_late_) fill_list(true);
    return QObject::eventFilter(w, e);
}

void View3DPanel::fill_list(bool now) {
    const auto vs = voids ? voids() : std::nullopt;
    const auto* p = shown_ ? ps::find(preset()) : nullptr;
    const bool any = vs && !vs->rows.empty(), one = p && p->of == ps::Of::inside, asked = !voids_wanted || voids_wanted();
    const std::string none = !any && asked && void_state ? void_state() : "";
    // the void closed up on (of voids found another way: none of the menu's)
    const bool here = close_ && vs && close_->key == vs->key;
    auto* menu = static_cast<VoidMenu*>(void_->model());
    std::vector<VoidMenu::Line> first;
    if (any && one) first.push_back({QString("%1 voids: choose one").arg(vs->rows.size()), std::nullopt});
    else first.push_back({"Whole box", VoidMenu::kWhole});
    if (asked && !none.empty()) first.push_back({qs(sentence(none.substr(0, none.find(": tick")))), std::nullopt});
    if (!asked || (!any && voids_stopped && voids_stopped())) first.push_back({"Find the voids", VoidMenu::kFind});
    const auto also = here ? std::optional(close_->row) : std::nullopt;
    const auto* of = vs ? &*vs : nullptr;
    list_late_ = of && !shown_ && !void_->isVisible() && !now && !menu->same(first, of, also);
    if (list_late_) return;                            // (nobody sees it: once it is seen)
    menu->set(void_, std::move(first), of, also, [&] { return here ? menu->place(close_->row) : close_ ? -1 : none.empty() ? 0 : 1; });
}

// the voids over the volume or the planes: as the map draws them (ellipsoids or spheres of R_v); in the whole box
// every periodic image that reaches into it, in a close-up those reaching into its cube at their image
// nearest the void looked at. Voids not ticked: that one alone
void View3DPanel::build_voids() {
    fill_list();
    const auto vs = shown_ && res_ && !res_->built && voids ? voids() : std::nullopt;     // (a preset has its own shapes)
    const bool here = vs && close_ && close_->key == vs->key;
    if (!vs || !(vs->ticked || here)) {
        v3_->selected.reset(), v3_->hover_row.reset();
        quiet_voids();
        buttons();
        return;
    }
    const auto& c = *vs->cat;
    std::vector<int64_t> rows = vs->ticked ? vs->rows : std::vector<int64_t>();
    if (here && std::find(rows.begin(), rows.end(), close_->row) == rows.end()) rows.push_back(close_->row);
    const double mark = kMarkCells * (c.cell > 0 ? c.cell : c.box / std::max<int64_t>(c.n_grid, 1));
    Voids3D v;
    v.box = c.box, v.periodic = c.periodic;
    std::vector<double> reach;
    std::vector<view3d::V3> centres;
    std::vector<view3d::M3> Ms;
    std::vector<std::string> labels;
    std::vector<double> reff;
    for (int64_t k : rows) {
        const size_t K = size_t(k);
        view3d::M3 M;
        double r;
        std::string label;
        if (!vs->ellipsoids) {
            r = ex::sphere_radii(c, vs->largest)[K];
            M = view3d::sphere_matrix(r);
            label = "void " + std::to_string(k) + " · " + ex::sphere_name(c, vs->largest) + " " + fmt("%.2f", r) + " Mpc";
        } else if (c.drawn.ok[K]) {
            const auto& m9 = c.drawn.M[K];
            M = {{{m9[0], m9[1], m9[2]}, {m9[3], m9[4], m9[5]}, {m9[6], m9[7], m9[8]}}};
            r = c.drawn.semi[K][0];
            label = "void " + std::to_string(k) + " · a, b, c = " + fmt("%.2f", c.drawn.semi[K][0]) + ", " +
                    fmt("%.2f", c.drawn.semi[K][1]) + ", " + fmt("%.2f", c.drawn.semi[K][2]) + " Mpc";
        } else {
            M = view3d::sphere_matrix(mark);
            r = mark;
            label = "void " + std::to_string(k) + " · no ellipsoid";
        }
        if (!std::isfinite(r)) continue;
        centres.push_back(c.centres[K]);
        Ms.push_back(M);
        reach.push_back(r);
        labels.push_back(label);
        v.rows.push_back(int(k));
        reff.push_back(vs->ellipsoids ? c.r_v[K] : c.r_eff[K]);
    }
    const auto lo = res_->lo, hi = res_->hi;
    if (close_ && v.periodic) centres = view3d::nearest_images(centres, close_->centre, v.box);
    // the images that reach into the window: in a close-up the nearest one; in the whole box every one
    std::vector<view3d::V3> shifts{{0, 0, 0}};
    if (!close_ && v.periodic && v.box > 0)
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
                for (int k = -1; k <= 1; k++)
                    if (i || j || k) shifts.push_back({i * v.box, j * v.box, k * v.box});
    std::vector<int> rows_out;
    std::vector<double> reff_out;
    for (const auto& s : shifts) {
        const bool home = s == view3d::V3{0, 0, 0};
        std::vector<view3d::V3> moved(centres.size());
        for (size_t i = 0; i < centres.size(); i++)
            for (int a = 0; a < 3; a++) moved[i][size_t(a)] = centres[i][size_t(a)] + s[size_t(a)];
        const auto keep = view3d::in_window(moved, reach, lo, hi);
        for (size_t i = 0; i < moved.size(); i++) {
            if (!keep[i] && !(home && !close_)) continue;    // the catalogue's own place always (whole box)
            v.centres.push_back(moved[i]);
            v.M.push_back(Ms[i]);
            v.labels.push_back(labels[i]);
            rows_out.push_back(v.rows[i]);
            reff_out.push_back(reff[i]);
        }
    }
    v.rows = rows_out;
    if (vs->dashed) v.r_eff = reff_out;
    v3_->selected = vs->picked ? std::optional<int>(int(*vs->picked)) : std::nullopt;
    v3_->focus = close_.has_value();
    v3_->set_voids(std::move(v));
    buttons();
}

// in the whole box's picture of a preset: the voids or clusters that it shows, not drawn, but outlined under the mouse
void View3DPanel::quiet_voids() {
    const auto b = shown_ && res_ && !close_ ? res_->built : nullptr;
    if (!b || b->places.empty()) {
        v3_->set_voids(std::nullopt);
        return;
    }
    Voids3D v;
    v.quiet = true, v.box = out_ ? out_->length()[0] : 0, v.periodic = out_ && out_->wraps();
    for (const auto& s : b->places) {
        v.centres.push_back(s.centre), v.M.push_back(view3d::sphere_matrix(s.radius));
        v.rows.push_back(int(s.row)), v.labels.emplace_back();
    }
    v3_->focus = false;
    v3_->set_voids(std::move(v));
}

// (the picture may be of the preset or the catalogue before)
std::optional<int> View3DPanel::row_at(double x, double y) const {
    const auto row = v3_->sphere_at(x, y);
    const auto& drawn = v3_->voids();
    if (!row || !drawn) return std::nullopt;              // (none now: of the picture that is about to go)
    if (!drawn->quiet) return row;
    if (!res_) return std::nullopt;
    const auto vs = voids ? voids() : std::nullopt;
    const auto& of = res_->req.preset;
    const bool its = of.id == preset() && out_ && of.out->root == out_->root &&
                     (clusters() ? *row < cluster_->count() : vs && of.voids && of.voids->sigma == vs->cat->sigma && of.voids->size() == vs->cat->size());
    return its ? row : std::nullopt;
}

void View3DPanel::select(int64_t row) {
    if (pick_void) pick_void(row);
    if (v3_->voids() && !v3_->voids()->quiet) v3_->selected = int(row);
    v3_->update();
    fill_list();
    buttons();
}

std::optional<std::pair<view3d::V3, view3d::V3>> View3DPanel::around(int64_t row) const {
    const auto vs = voids ? voids() : std::nullopt;
    const auto c = context ? context() : std::nullopt;
    if (!vs || row < 0 || size_t(row) >= vs->cat->size() || !c || !c->out) return std::nullopt;
    const auto& cat = *vs->cat;
    const size_t K = size_t(row);
    const ex::OutputSet& o = *c->out;
    const double ball = ex::sphere_radii(cat, vs->largest)[K];
    const double reach = vs->ellipsoids && cat.drawn.ok[K] ? cat.drawn.semi[K][0] : ball;
    const bool one = own_window();
    double r = one ? ps::void_radius(cat, row) : vs->ellipsoids ? cat.drawn.r[K] : ball;
    if (!std::isfinite(r)) r = reach;
    if (!std::isfinite(r)) return std::nullopt;
    const auto len = o.length(), L = o.lo();
    const double cell = std::min({len[0], len[1], len[2]}) / double(o.n);
    auto [lo, hi] = view3d::close_up_window(cat.centres[K], r, cell, cat.box, std::isfinite(reach) ? reach : 0.0);
    if (one) {
        const double half = std::min(kOneVoidReach * r, 0.5 * len[0]);
        for (size_t a = 0; a < 3; a++) lo[a] = cat.centres[K][a] - half, hi[a] = cat.centres[K][a] + half;
        if (const auto it = groups_.find(window_of(row)); it != groups_.end() && it->second.hi[0] > it->second.lo[0]) {
            const auto& g = it->second;          // (all of the void with those inside it)
            const double wide = std::min(1.05 * std::max({g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]}), len[0]);
            for (size_t a = 0; a < 3; a++) lo[a] = 0.5 * (g.lo[a] + g.hi[a] - wide), hi[a] = lo[a] + wide;
        }
    }
    if (!o.wraps())                                    // nothing lies beyond the box's faces
        for (size_t a = 0; a < 3; a++) lo[a] = std::max(lo[a], L[a]), hi[a] = std::min(hi[a], L[a] + len[a]);
    return std::pair{lo, hi};
}

// the preset on screen gives a void a window of its own
bool View3DPanel::own_window() const {
    const auto* p = shown_ ? ps::find(preset()) : nullptr;
    return p && (p->of == ps::Of::one_void || p->of == ps::Of::inside);
}

bool View3DPanel::close_up(std::optional<int64_t> row) {
    if (!row || !shown_) return false;
    if (clusters()) aside_.reset(), preset_->setCurrentIndex(0);     // (a void's window is not a cluster's)
    chose_.reset();
    return go_to(*row);
}

bool View3DPanel::make_window(int64_t row) {
    const auto window = around(row);
    if (!window) return false;
    const auto [lo, hi] = *window;
    const auto vs = voids();
    const auto& cat = *vs->cat;
    const size_t K = size_t(row);
    const auto c = context();
    const ex::OutputSet& o = *c->out;
    const auto len = o.length(), L = o.lo();
    const bool one = own_window();
    if (!close_) box_index_ = index_;
    double small = ex::sphere_radii(cat, vs->largest)[K];     // the void's smallest radius: where its shells start
    if (vs->ellipsoids && cat.drawn.ok[K])
        small = std::min({cat.drawn.semi[K][0], cat.drawn.semi[K][1], cat.drawn.semi[K][2]});
    close_ = Close{row, cat.centres[K], lo, hi, small, vs->key, one, one && groups_.count(window_of(row)) ? window_of(row) : "", cat.box};
    for (int a = 0; a < 3; a++) {
        const int64_t i = int64_t(std::floor((cat.centres[K][size_t(a)] - L[size_t(a)]) / (len[size_t(a)] / double(o.n))));
        index_[size_t(a)] = ((i % o.n) + o.n) % o.n;
    }
    return true;
}

bool View3DPanel::go_to(int64_t row) {
    if (!shown_ || !make_window(row)) return false;
    select(row);
    v3_->fly_to(close_->lo, close_->hi);
    request();
    buttons();
    if (restyled) restyled();
    return true;
}

void View3DPanel::keep_void() {
    const auto* p = ps::find(preset());
    if (clusters()) {
        if (close_) aside_ = std::exchange(close_, std::nullopt), index_ = box_index_, refit_ = true;
        return;
    }
    const bool back = !close_ && aside_;
    if (!close_ && !back) return;
    const Close c = close_ ? *close_ : *aside_;
    const bool inside = p && p->of == ps::Of::inside;        // (its window needs its table: preset_wanted)
    if (!back && c.one == own_window() && (inside || c.of.empty())) return;
    const auto vs = voids ? voids() : std::nullopt;
    if (!vs) return;                             // (being found: the request comes again)
    aside_.reset();
    if (vs->key == c.key && make_window(c.row)) v3_->fly_to(close_->lo, close_->hi);
}

void View3DPanel::whole_box() {
    if (clusters()) {
        cluster_->setCurrentIndex(0);
        return;
    }
    const auto c = context ? context() : std::nullopt;
    if (!close_ || !c || !c->out) return;
    close_.reset(), chose_.reset();
    index_ = box_index_;
    const auto [lo, hi] = window(*c->out);
    v3_->fly_to(lo, hi);
    request();
    buttons();
    if (restyled) restyled();
}

void View3DPanel::hover(double x, double y) {
    const auto row = x >= 0 ? row_at(x, y) : std::nullopt;
    if (row != v3_->hover_row) {
        v3_->hover_row = row;
        v3_->update();
    }
    if (x < 0) {
        view_->readout->setText(" ");
        return;
    }
    std::vector<std::string> parts;
    if (const auto pt = v3_->point_at(x, y)) {
        const auto c = context ? context() : std::nullopt;
        const std::string unit = c && c->out && c->out->box ? "Mpc" : "cells";
        parts.push_back("x = " + fmt("%.2f", pt->xyz[0]) + "   y = " + fmt("%.2f", pt->xyz[1]) + "   z = " + fmt("%.2f", pt->xyz[2]) + " " + unit);
        parts.push_back(!ex::class_cmap(res_->req.c.field, res_->req.c.component, 3).empty() && !res_->built
                            ? ex::class_words(pt->value, res_->req.c.field, res_->req.c.component, 3) : "value = " + fmt("%.5g", pt->value));
    }
    if (row && clusters() && res_->built && *row > 0 && size_t(*row) <= res_->built->clusters.size()) parts.push_back(res_->built->clusters[size_t(*row - 1)]);
    else if (row && void_text) parts.push_back(void_text(*row, true));
    std::string t;
    for (const auto& p : parts) t += (t.empty() ? "" : "      ") + p;
    view_->readout->setText(qs(t.empty() ? " " : t));
}

}  // namespace lamina::app
