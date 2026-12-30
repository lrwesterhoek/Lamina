// The Explore tab's 3D page (explore_3d_ui.h): the state kept between sessions, and what the tests read.
#include "explore_3d_ui.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>

#include <QApplication>
#include <QChar>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QLabel>
#include <QLineEdit>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QThread>
#include <QWidget>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/scene3d.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "app_style.h"
#include "explore_3d_make.h"
#include "explore_3d_shells.h"
#include "explore_tab.h"
#include "explore_void_draw.h"
#include "text.h"
#include "view3d_draw.h"
#include "view3d_ui.h"
#include "volume_rhi.h"

namespace lamina::app {

namespace json = boost::json;
namespace vol = lamina::explore::vol;

json::object View3DPanel::state() const {
    std::string planes;
    for (size_t a = 0; a < 3; a++)
        if (axes_[a]->isChecked()) planes += kAxes[a];
    json::object ranges, smooth;
    for (const auto& [of, r] : ranges_) ranges[of] = json::array{r.first, r.second};
    for (const auto& [k, v] : smooth_of_) smooth[k] = v;
    return {{"view3d_preset", preset()}, {"view3d_smoothing", smooth}, {"view3d_one_cluster", cluster_n_}, {"view3d_later", later_of_},
            {"view3d_style", ss(style_->currentData().toString())}, {"view3d_persp", persp_->isChecked()},
            {"view3d_opacity", plane_opacity_->value()}, {"view3d_detail", detail_->currentData().toInt()},
            {"view3d_planes", planes}, {"vol3d_opacity", own_ ? own_->opacity : opacity_->value()},
            {"vol3d_shade", own_ ? own_->shade : shade_->isChecked()}, {"vol3d_ranges", ranges}};
}

void View3DPanel::restore_state(const json::object& d) {
    auto num = [&](const char* k) -> std::optional<int> {
        const json::value* v = d.if_contains(k);
        if (!v) return std::nullopt;
        if (v->is_int64()) return int(v->as_int64());
        if (v->is_double()) return int(v->as_double());
        return std::nullopt;
    };
    leave_preset();
    const int before = style_->currentIndex();
    if (const json::value* v = d.if_contains("view3d_style"); v && v->is_string()) {
        const int j = style_->findData(qs(std::string(v->as_string())));
        if (j >= 0) {
            style_->blockSignals(true);
            style_->setCurrentIndex(j);
            style_->blockSignals(false);
        }
    }
    if (const json::value* v = d.if_contains("view3d_persp"); v && v->is_bool()) {
        persp_->blockSignals(true);
        persp_->setChecked(v->as_bool());
        persp_->blockSignals(false);
        v3_->cam.perspective = v->as_bool();
    }
    if (const json::value* v = d.if_contains("vol3d_shade"); v && v->is_bool()) {
        shade_->blockSignals(true);
        shade_->setChecked(v->as_bool());
        shade_->blockSignals(false);
    }
    if (auto o = num("view3d_opacity")) plane_opacity_->setValue(*o);
    if (auto o = num("view3d_detail"); o && detail_->findData(*o) >= 0) {
        detail_->blockSignals(true);
        detail_->setCurrentIndex(detail_->findData(*o));
        detail_->blockSignals(false);
    }
    if (auto o = num("vol3d_opacity")) {
        opacity_->blockSignals(true);
        opacity_->setValue(*o);
        opacity_->blockSignals(false);
    }
    if (const json::value* v = d.if_contains("view3d_planes"); v && v->is_string())
        for (size_t a = 0; a < 3; a++) {
            const QSignalBlocker quiet(axes_[a]);
            axes_[a]->setChecked(v->as_string().find(kAxes[a]) != json::string::npos);
        }
    if (const json::value* v = d.if_contains("vol3d_ranges"); v && v->is_object()) {
        ranges_.clear();
        for (const auto& [of, r] : v->as_object())
            if (r.is_array() && r.as_array().size() == 2 && r.at(0).is_number() && r.at(1).is_number())
                ranges_[std::string(of)] = {r.at(0).to_number<double>(), r.at(1).to_number<double>()};
        tf_.reset();
    }
    if (style_->currentIndex() != before) style_changed();
    if (const json::value* v = d.if_contains("view3d_smoothing"); v && v->is_object())
        for (const auto& [k, x] : v->as_object())
            if (x.is_number()) smooth_of_[std::string(k)] = x.to_number<double>();
    if (auto o = num("view3d_one_cluster")) cluster_n_ = std::max(0, *o);
    if (const json::value* v = d.if_contains("view3d_later"); v && v->is_string()) {
        const QSignalBlocker b(later_);
        later_of_ = std::string(v->as_string());
        if (later_->count()) later_->setCurrentIndex(std::max(0, later_of_.empty() ? 0 : later_->findData(qs(later_of_))));
    }
    if (const json::value* v = d.if_contains("view3d_preset"); v && v->is_string() && !v->as_string().empty() && volume_style()) {
        const std::string id(v->as_string());
        const int j = preset_->findData(qs(id == "one_void" ? "flow" : id));       // (as older sessions have it)
        const QSignalBlocker b(preset_);
        if (j > 0) {
            preset_->setCurrentIndex(j);
            preset_was_ = preset();
            own_look(true);
            choice_rows();
        }
    }
    list_clusters("", {});                       // (their names come with the picture)
    if (shown_) request();
    apply_tf();
}

QWidget* View3DPanel::widget(const std::string& name) const {
    if (name == "reset") return reset_;
    if (name == "style") return style_;
    if (name == "preset") return preset_;
    if (name == "missing") return missing_;
    if (name == "smoothing") return smoothing_;
    if (name == "cluster") return cluster_;
    if (name == "later") return later_;
    if (name == "persp") return persp_;
    if (name == "detail") return detail_;
    if (name == "opacity") return plane_opacity_;
    if (name == "lo") return lo_;
    if (name == "hi") return hi_;
    if (name == "lo_box") return lo_box_;
    if (name == "hi_box") return hi_box_;
    if (name == "vol_opacity") return opacity_;
    if (name == "shade") return shade_;
    if (name == "void") {
        if (list_late_) const_cast<View3DPanel*>(this)->fill_list(true);
        return void_;
    }
    if (name == "default") return default_;
    for (int a = 0; a < 3; a++)
        if (name == std::string("axis_") + kAxes[a]) return axes_[size_t(a)];
    if (name == "view") return v3_;
    return nullptr;
}

bool View3DPanel::wait_settled(int ms) {
    QElapsedTimer t;
    t.start();
    while (t.elapsed() < ms) {
        QApplication::processEvents(QEventLoop::AllEvents, 20);
        if (busy_ || shell_work_->newest || smooth_later_->isActive()) {
            QThread::msleep(5);
            continue;
        }
        if (!shown_) return true;
        if (!res_ && volume_style()) {
            // no volume: a message that says why (not 'averaging the grid…' before the request has started)
            if (!v3_->volume() && !v3_->message.isEmpty() && !v3_->message.endsWith(QChar(0x2026)) && !busy_ &&
                t.elapsed() > 200)
                return true;
            continue;
        }
        if (!res_) return false;
        v3_->repaint();
        if (v3_->settled()) return true;
        if (!volume_style() && std::none_of(res_->planes.begin(), res_->planes.end(), [](const auto& x) { return bool(x); }))
            return true;                         // (no plane ticked)
        QThread::msleep(5);
    }
    return false;
}

json::object View3DPanel::dump() const {
    const auto res = shown_ ? res_ : nullptr;
    json::object d{{"shown", shown_}, {"style", ss(style_->currentData().toString())}, {"busy", busy_}, {"first", res && res->first},
                   {"title", ss(view_->title->text())}, {"state", ss(state_->text())}, {"gpu_line", ss(gpu_->text())},
                   {"message", ss(v3_->message)}, {"drawn_by", v3_->drawn_by()}, {"close", close_.has_value()},
                   {"perspective", v3_->cam.perspective}, {"settled", shown_ && v3_->settled()},
                   {"unit", ss(v3_->unit)}, {"gpu_built", VolumeGpu::built()}, {"preset", preset()},
                   {"seen", !seen_->isHidden() ? ss(seen_->text()) : ""}, {"save_title", save_title()}};
    json::array boxes;                           // the range's: (text, taken, tooltip), the sliders' places
    for (const QLineEdit* e : {lo_box_, hi_box_}) boxes.push_back(json::array{ss(e->text()), !AppStyle::is_wrong(e), ss(e->toolTip())});
    d["range"] = json::object{{"boxes", boxes}, {"sliders", json::array{lo_->value(), hi_->value()}}, {"on", lo_box_->isEnabled()}};
    const auto& cam = v3_->cam;
    d["camera"] = json::object{{"target", json::array{cam.target[0], cam.target[1], cam.target[2]}}, {"scale", cam.scale},
                               {"yaw", cam.yaw}, {"pitch", cam.pitch}};
    if (const auto vs = voids ? voids() : std::nullopt; close_ && vs && size_t(close_->row) < vs->look->cat->size()) {
        const auto& x = vs->look->cat->centres[size_t(close_->row)];
        d["close_void"] = json::array{close_->row, x[0], x[1], x[2]};         // (where the voids shown now have that row)
    }
    json::array list;
    for (int j = 0; j < preset_->count(); j++) list.push_back(json::value(ss(preset_->itemText(j))));
    d["presets"] = list;
    if (!smoothing_->isHidden()) d["smoothing"] = json::array{smoothing_->value(), smoothing_->minimum()};
    if (!cluster_->isHidden()) d["cluster"] = ss(cluster_->currentText());
    if (!later_->isHidden()) {
        json::array all;
        for (int j = 0; j < later_->count(); j++) all.push_back(json::value(ss(later_->itemText(j))));
        d["later"] = json::object{{"all", all}, {"at", later_->currentIndex()}};
    }
    if (res && res->built) {
        const auto& b = *res->built;
        json::array key;
        for (const auto& m : b.key) key.push_back(json::value(m.text));
        json::object o{{"id", res->req.preset.id}, {"key", key}, {"head", b.head}, {"note", b.note}, {"field", b.field}};
        if (b.bar) o["bar"] = json::array{b.bar->label, b.bar->lo, b.bar->hi};
        if (b.bar && !b.bar->ticks.empty()) {
            json::array ticks;
            for (const auto& [at, text] : b.bar->ticks) ticks.push_back(json::value(text));
            o["ticks"] = ticks;
        }
        if (clusters()) o["cluster"] = b.cluster, o["clusters"] = json::value_from(b.clusters), o["subject"] = b.subject;
        if (b.scene)
            o["shapes"] = json::array{b.scene->mesh.triangles(), int64_t(b.scene->lines.size()), int64_t(b.scene->balls.size())};
        d["built"] = o;
    }
    if (res && res->prep) {
        const auto& p = *res->prep;
        d["volume"] = json::object{{"shape", json::array{p.shape[0], p.shape[1], p.shape[2]}},
                                   {"cells", json::array{p.cells[0], p.cells[1], p.cells[2]}},
                                   {"qrange", json::array{p.qrange.first, p.qrange.second}},
                                   {"detail", res->req.detail}, {"note", res->req.note},
                                   {"computed", vol::computed_field(*res->req.c.out, res->req.c.field, res->req.c.gradient)},
                                   {"last_ms", v3_->last_volume_ms()}};
    }
    if (res && res->prep && shells_) {
        const auto& sp = *shells_;
        json::object sh{{"side", sp.side}, {"levels", json::value_from(sp.levels)}, {"values", json::value_from(sp.values)},
                        {"alpha", json::value_from(sp.alpha)}, {"spacing", sp.spacing}, {"region", shell_region_}};
        if (const auto& sf = v3_->surfaces()) {
            json::array lv;
            for (const auto& f : sf->list) lv.push_back(double(f.level));
            sh["surface_levels"] = lv;
            int64_t on = 0;
            for (uint8_t b : sf->region) on += b ? 1 : 0;
            sh["region_blocks"] = on;
            sh["region_nb"] = json::array{sf->region_nb[0], sf->region_nb[1], sf->region_nb[2]};
            sh["region_f"] = sf->region_f;
        }
        if (close_ && shells_found_ && shells_found_->edge) sh["edge"] = *shells_found_->edge;
        if (const auto& k = v3_->shell_key) {
            json::array items;
            for (const auto& [c, t] : k->items) items.push_back(json::array{ss(t), ss(c.name())});
            sh["key"] = json::object{{"head", ss(k->head)}, {"items", items}};
        }
        d["shells"] = sh;
    }
    if (tf_) d["tf"] = json::object{{"lo", tf_->lo}, {"hi", tf_->hi}, {"opacity", opacity_value()}, {"shade", shade_->isChecked()}};
    if (res && !res->prep) {
        json::array pl;
        json::array lines;                                // per plane: per level (polylines, points)
        for (const auto& p : res->planes) {
            pl.push_back(p ? json::value(p->pos) : json::value(nullptr));
            json::array per;
            if (p)
                for (const auto& L : p->lines) {
                    int64_t pts = 0;
                    for (const auto& ln : L.polylines) pts += int64_t(ln.size());
                    per.push_back(json::array{int64_t(L.polylines.size()), pts, L.width, L.dashed});
                }
            lines.push_back(per);
        }
        d["planes"] = pl;
        d["plane_lines"] = lines;
        if (res->marks_of) d["plane_levels"] = json::value_from(*res->marks_of);
        d["vrange"] = json::array{res->vrange.first, res->vrange.second};
    }
    if (const auto& v = v3_->voids()) {
        d["voids"] = int64_t(v->centres.size());
        std::set<int> distinct(v->rows.begin(), v->rows.end());
        d["void_rows"] = int64_t(distinct.size());
        json::array places;                               // (row, x, y, z): every place a void is drawn
        for (size_t i = 0; i < v->centres.size() && i < v->rows.size(); i++)
            places.push_back(json::array{v->rows[i], v->centres[i][0], v->centres[i][1], v->centres[i][2]});
        d["void_places"] = places;
        json::array found;                                // (row, x, y): where the mouse finds them in the picture
        for (const auto& o : v3_->outlines()) found.push_back(json::array{o.row, o.cx, o.cy});
        d["void_outlines"] = found;
        d["window"] = json::array{json::array{res ? res->lo[0] : 0.0, res ? res->lo[1] : 0.0, res ? res->lo[2] : 0.0},
                                  json::array{res ? res->hi[0] : 0.0, res ? res->hi[1] : 0.0, res ? res->hi[2] : 0.0}};
    }
    if (v3_->selected) d["selected"] = *v3_->selected;
    if (list_late_) const_cast<View3DPanel*>(this)->fill_list(true);
    if (!void_->isHidden()) d["void"] = ss(void_->currentText()), d["void_first"] = json::array{ss(void_->itemText(0)), ss(void_->itemText(1))};
    d["lo"] = json::array{v3_->lo()[0], v3_->lo()[1], v3_->lo()[2]};
    d["hi"] = json::array{v3_->hi()[0], v3_->hi()[1], v3_->hi()[2]};
    return d;
}

}  // namespace lamina::app
