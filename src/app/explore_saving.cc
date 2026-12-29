// Save in the Explore tab (explore_save.h): what is on screen as a figure's data, the file's name and dialog.
#include "explore_tab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <QApplication>
#include <QDialog>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QImage>
#include <QString>
#include <QStringList>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/base/grid.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/base/util.h"
#include "explore_3d_ui.h"
#include "explore_canvas.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_arrows.h"
#include "explore_map_request.h"
#include "explore_map_titles.h"
#include "explore_presets_ui.h"
#include "explore_save.h"
#include "explore_saving.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "figure_draw.h"
#include "folders.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {

json::value opt_num(const std::optional<double>& v) { return v ? json::value(*v) : json::value(nullptr); }

void write_json(const std::string& path, const json::object& o) {
    std::ofstream f(path);
    f << py_json_dumps(o);
    if (!f) throw std::runtime_error("cannot write " + path);
}

bool values_suffix(const std::string& path) {
    const std::string e = std::filesystem::path(path).extension().generic_string();
    return e == ".npy" || e == ".NPY" || e == ".csv" || e == ".CSV";
}

const char* const kScreenFilter = "PNG as on screen (*.png)";

const char* const kNpyFilter = "NumPy array of the values (*.npy)";

const char* const kCsvFilter = "CSV table: x, y, value (*.csv)";

const char* const kVoidFilter = "CSV table of the voids outlined (*.csv)";

}  // namespace

void ExploreSaver::build(QFormLayout* mf) {
    save_options_ = save::loads(c_.settings_ ? ss(c_.settings_->value("explore/save_options", "").toString()) : "");
    if (c_.settings_) save_folder_ = c_.settings_->value("explore/save_folder", "").toString();
    drawer_ = new save::Drawer(&c_);
    // one dialog for every save: presets, title, axes, units, colour bar, overlays, margins, full resolution, format;
    // remembered between sessions
    save_btn_ = new QPushButton("Save image…");
    save_opts_btn_ = new QPushButton("Save options…");
    QObject::connect(save_btn_, &QPushButton::clicked, &c_, [this] { save_image(); });
    QObject::connect(save_opts_btn_, &QPushButton::clicked, &c_, [this] { open_save_options(); });
    auto* save_row = new WrapRow;
    save_row->addWidget(save_btn_);
    save_row->addWidget(save_opts_btn_);
    mf->addRow("", save_row);
}

std::string ExploreSaver::plain_title() const {
    if (!c_.shown_) return "";
    if (c_.presets_->phase_drawn()) return c_.presets_->phase_title(map_where(*c_.shown_));
    return map_title(*c_.shown_, false) + c_.presets_->wall_title(*c_.shown_);
}

void ExploreSaver::save_tips() {
    if (!save_btn_) return;
    const bool v3 = c_.v3d_->shown();
    save_btn_->setToolTip(v3 ? QString("PNG image") : qs(save::describe(save_options_)));
}

void ExploreSaver::set_save_options(const json::object& o, bool remember) {
    save_options_ = save::options(o);
    if (remember && c_.settings_) c_.settings_->setValue("explore/save_options", qs(save::dumps(save_options_)));
    save_tips();
}

bool ExploreSaver::can_save() const {
    return c_.v3d_->shown() ? c_.v3d_->drawn().has_value() : c_.grid_->shown() ? bool(c_.grid_->last()) : bool(c_.shown_);
}

namespace {

// arrows drawn over the map (a map of vectors is them)
bool arrows_over(const MapCanvas* c) { return c->arrow_layer() && !c->arrow_layer()->x.empty() && !c->arrow_layer()->painted; }

// a full-resolution picture of a map of vectors or of the flow about a void: the cells shown enlarged by a whole factor to at least this many pixels
constexpr int64_t kFullVectors = 2048;

int64_t times_to(int64_t cells, int64_t least) { return cells > 0 && cells < least ? (least + cells - 1) / cells : 1; }

struct FullVectors {
    int64_t c0 = 0, c1 = 0, r0 = 0, r1 = 0, k = 1;       // the picture's columns and rows shown, pixels a cell
    int64_t w() const { return (c1 - c0) * k; }
    int64_t h() const { return (r1 - r0) * k; }
};

FullVectors full_vectors(const MapResult& r, const std::array<double, 4>& view) {
    FullVectors f;
    f.c0 = int64_t(std::floor(view[0] * r.w + 1e-9)), f.r0 = int64_t(std::floor(view[1] * r.h + 1e-9));
    f.c1 = int64_t(std::ceil(view[2] * r.w - 1e-9)), f.r1 = int64_t(std::ceil(view[3] * r.h - 1e-9));
    f.k = times_to(std::max(f.c1 - f.c0, f.r1 - f.r0), kFullVectors);
    return f;
}

}  // namespace

save::Context ExploreSaver::save_context() const {
    save::Context c;
    if (c_.v3d_->shown()) {
        c.view3d = true;
        c.bar = c_.v3d_->has_bar();
        c.auto_title = c_.v3d_->save_title();
        return c;
    }
    if (c_.grid_->shown()) {
        c.grid = true;
        const auto last = c_.grid_->last();
        if (!last) return c;
        bool all_h = true, first = true;
        int64_t T = 0;                           // the longer side of a panel; its shape is the tile's
        for (const auto& p : last->save) {
            if (!p) continue;
            if (first) c.hubble = p->hubble;
            first = false;
            all_h = all_h && p->hubble.has_value();
            c.box = c.box && p->box;
            T = std::max({T, p->n0, p->n1});
        }
        const bool about = std::any_of(last->panels.begin(), last->panels.end(), [](const auto& p) { return p && p->place; });
        if (!last->vectors.empty() || about) T *= times_to(T, kFullVectorTile);
        if (!all_h) c.hubble.reset();
        c.auto_title = last->save_title;
        const int rows = last->req.rows, cols = last->req.cols, gap = last->req.merged ? 0 : 6;
        const double side = std::max(last->tile, last->tile_h);
        const int64_t w = std::llround(double(T) * last->tile / side), h = std::llround(double(T) * last->tile_h / side);
        c.pixels = std::pair<int64_t, int64_t>{cols * w + gap * (cols - 1), rows * h + gap * (rows - 1)};
        return c;
    }
    if (!c_.shown_) return c;
    const MapCanvas* cv = c_.view_->canvas;
    c.arrows = arrows_over(cv) || cv->has_flow() || c_.shown_->arrows_pending;       // (on their way)
    c.voids = c_.voids_->outlines_shown() && cv->void_layer();
    c.critical = cv->crit_layer() && !cv->crit_layer()->points.empty();
    c.hubble = c_.shown_->req.out->hubble();
    c.box = bool(c_.shown_->req.out->box);
    c.auto_title = plain_title();
    c.pixels = std::pair<int64_t, int64_t>{c_.shown_->w, c_.shown_->h};
    if (c_.shown_->vectors) {
        const FullVectors full = full_vectors(*c_.shown_, cv->view());
        c.pixels = std::pair{full.w(), full.h()};
    }
    return c;
}

bool ExploreSaver::open_save_options() {
    save::OptionsDialog dlg(&c_, save_options_, save_context(), can_save());
    const int code = on_options_dialog ? on_options_dialog(dlg) : dlg.exec();
    if (code != QDialog::Accepted) return false;
    set_save_options(dlg.options());
    if (dlg.save_now) save_image();
    return true;
}

std::string ExploreSaver::save_stem() const {
    try {
        if (c_.v3d_->shown()) {
            const auto d = c_.v3d_->drawn();
            if (!d) return "explore-3D";
            save::MapName m;
            m.out = d->first.out.get(), m.field = d->first.field, m.component = d->first.component;
            m.gradient = d->first.gradient, m.log = d->first.log;
            m.smooth_mpc = d->first.smooth_mpc, m.smooth3d = d->first.smooth3d;
            if (d->first.contours) m.overlays.push_back("contours");
            m.preset = c_.v3d_->preset_drawn();
            return save::view3d_stem(m, d->second);
        }
        if (c_.grid_->shown()) {
            const auto q = c_.grid_->save_request();
            if (!q) return "figure-grid";
            save::GridName g;
            for (const auto& p : q->panels) {
                if (!p) {
                    g.panels.emplace_back();
                    continue;
                }
                save::MapName m;
                m.out = p->out.get(), m.field = p->field, m.component = p->shows(), m.log = p->log;
                m.thickness = p->thickness;
                g.panels.push_back(m);
            }
            g.rows = q->rows, g.cols = q->cols, g.axis = q->axis, g.rel = q->rel, g.position = q->position;
            g.smooth_mpc = q->smooth_mpc, g.smooth3d = q->smooth3d, g.contours = q->contours, g.gradient = q->gradient;
            g.part = q->part;
            const GridRequest& seen = c_.grid_->last() ? c_.grid_->last()->req : *q;
            g.about = seen.stem, g.after_first = seen.after_first;
            return save::grid_stem(g);
        }
        if (!c_.shown_) return "explore";
        const MapResult& r = *c_.shown_;
        save::MapName m;
        m.out = r.req.out.get();
        m.other = r.compared ? r.req.other.get() : nullptr;
        m.field = r.req.field, m.component = shown_as(r.req), m.gradient = r.req.gradient;
        m.compare_mode = r.req.compare_mode;
        m.axis = r.req.axis, m.index = r.req.index, m.thickness = r.req.thickness;
        m.smooth_mpc = r.req.smooth_mpc, m.smooth3d = r.req.smooth3d, m.log = r.log_scale;
        if (const auto& g = r.hires) {
            save::MapName::Hires h;
            h.rest = g->rest, h.axis = g->axis, h.center = g->center, h.piece = ex::hires_stem(*g);
            m.hires = h;
        }
        if (const auto& z = r.req.zoom) {
            m.field = r.shown_field;
            if (r.shown_field != r.req.field) m.component.clear();
            save::MapName::Zoom mz;
            mz.rest = z->region.rest;
            mz.lo = {z->region.a0[0], z->region.a1[0]};
            mz.hi = {z->region.a0[1], z->region.a1[1]};
            mz.n0 = r.plane->n0;
            mz.exact = z->exact;
            mz.family = !ex::is_gradient_field(r.shown_field) ? ""
                        : z->ps && !(z->exact && ex::zoom_mean_field(*r.req.out)) ? "stream" : "mean";
            m.zoom = mz;
        }
        const json::object& o = save_options_;
        const MapCanvas* cv = c_.view_->canvas;
        if (!cv->contour_layers()->empty()) m.overlays.push_back("contours");
        if (o.at("arrows").as_bool() && arrows_over(cv)) m.overlays.push_back("arrows");
        if (o.at("arrows").as_bool() && cv->flow_layer()) m.overlays.push_back(c_.flow_->mode() == "particles" ? "particle-paths" : c_.flow_->mode() + "lines");
        if (o.at("voids").as_bool() && c_.voids_->outlines_shown()) m.overlays.push_back("voids");
        if (o.at("critical").as_bool() && cv->crit_layer() && !cv->crit_layer()->points.empty())
            m.overlays.push_back("critical-points");
        if (c_.presets_->phase_drawn()) m.overlays.push_back("phase-space");
        return save::map_stem(m);
    } catch (const std::exception&) {
        return c_.grid_->shown() ? "figure-grid" : "explore";
    }
}

namespace {

// the names and colours of a class map's values, for the figure (null: any other map)
static json::value named_json(const std::string& cmap) {
    const ex::NamedColours* c = ex::named_colours(cmap);
    if (!c) return nullptr;
    json::array a;
    for (size_t k = 0; k < c->names.size(); k++)
        a.push_back(json::array{c->names[k], json::array{c->rgb[k][0], c->rgb[k][1], c->rgb[k][2]}});
    return a;
}

}  // namespace

void ExploreSaver::write_bundle(const std::string& folder, const json::object& opts) const {
    write_json(folder + "/figure.json", bundle(opts)(folder));
}

namespace {

json::array ticks_json(const std::vector<std::pair<double, std::string>>& ticks) {
    json::array a;
    for (const auto& [v, text] : ticks) a.push_back(json::array{v, text});
    return a;
}

// the brightness of a map's colours: light.npy (as values.npy, 0 .. 1), the colours at their fullest or a class's own,
// and its small bar -- the greys from dark to light, a few densities at their place (0 .. 1) on it
void light_json(const std::string& folder, const MapResult& r, json::object& p) {
    const int64_t n0 = r.plane->n0, n1 = r.plane->n1;
    const MapLight& l = *r.light;
    const double floor = r.light_floor();
    std::vector<double> light(size_t(n0 * n1));
#pragma omp parallel for schedule(static) if (n0 * n1 > (1 << 16))
    for (int64_t iy = 0; iy < n1; iy++)
        for (int64_t ix = 0; ix < n0; ix++) light[size_t(iy * n0 + ix)] = l.at(size_t(ix * n1 + iy), floor);
    save::write_npy(folder + "/light.npy", light, n1, n0);
    json::array greys;
    for (int k = 0; k < 256; k++) greys.push_back(ex::lightness(std::pow(10.0, l.lo + (k + 0.5) / 256 * (l.hi - l.lo)), l.lo, l.hi, floor));
    std::vector<std::pair<double, std::string>> ticks = ex::light_ticks(l.lo, l.hi);
    for (auto& t : ticks) t.first = (t.first - l.lo) / (l.hi - l.lo);
    p["light"] = "light.npy";
    p["full_bright"] = !ex::named_colours(map_colours(r));
    p["light_bar"] = json::object{{"label", ex::field_label_base("density")}, {"greys", greys}, {"ticks", ticks_json(ticks)}, {"range", json::array{l.lo, l.hi}}};
}

}  // namespace

// what a figure of the picture on screen is made from is taken now, on the window's thread: the map or the figure grid
// (which nothing changes any more), copies of the overlays on it, the texts. The values, the pixels and the overlays'
// description, which take long for large pictures, are written by the thread that calls the bundle (of a contour line's
// path, which the canvas shares, it reads the points alone: Qt keeps the path's bounds in it when they are asked for)
save::Bundle ExploreSaver::bundle(const json::object& opts) const { return c_.grid_->shown() ? grid_bundle(opts) : map_bundle(opts); }

save::Bundle ExploreSaver::map_bundle(const json::object& opts_in) const {
    if (!c_.shown_) throw std::runtime_error("no map on screen");
    const json::object opts = save::options(opts_in);
    const std::shared_ptr<const MapResult> map = c_.shown_;
    const MapResult& r = *map;
    const ex::OutputSet& o = *r.req.out;
    const MapExtent part = map_extent(r);
    const auto &rest = part.rest;
    const auto &corner = part.corner, &length = part.length;
    const std::array<double, 4> ext = part.ext(), map_ext = box_extent(r).ext();   // (the voids stay in the map's frame)
    const std::string bar = map_labels(r).second;
    json::object p{{"values", "values.npy"},
                   {"log", r.log_scale},
                   {"cmap", map_colours(r)},
                   {"classes", named_json(map_colours(r))},
                   {"lo", r.lo},
                   {"hi", r.hi},
                   {"nodata", r.nodata},
                   {"ext", json::array{ext[0], ext[1], ext[2], ext[3]}},
                   {"names", json::array{std::string(1, "xyz"[rest[0]]), std::string(1, "xyz"[rest[1]])}},
                   {"box", bool(o.box)},
                   {"n", r.plane->n0},
                   {"corner", json::array{corner[0], corner[1]}},
                   {"length", json::array{length[0], length[1]}},
                   {"bar_label", bar},
                   {"bar_ticks", ticks_json(ex::band_ticks(map_colours(r), r.lo, r.hi, r.log_scale))},
                   {"dim", o.dim}};
    const MapCanvas* cv = c_.view_->canvas;
    std::optional<FullVectors> whole;
    if (save::writes_pixels(opts)) {
        if (r.vectors || (cv->flow_layer() && cv->flow_layer()->width != 1)) {      // of the part shown: white, or the few cells about a void
            const FullVectors full = full_vectors(r, cv->view());
            whole = full;
            const double dx = (ext[1] - ext[0]) / r.w, dy = (ext[3] - ext[2]) / r.h;
            p["rgb_ext"] = json::array{ext[0] + double(full.c0) * dx, ext[0] + double(full.c1) * dx,
                                       ext[3] - double(full.r1) * dy, ext[3] - double(full.r0) * dy};
        }
        p["rgb"] = "rgb.npy";
    }
    // the overlays as drawn, in the map's frame
    save::Frame f;
    f.w = r.w, f.h = r.h, f.ext = ext;
    save::Frame mf = f;                               // the voids', critical points' and flow lines' frame
    if (r.req.zoom || r.hires) mf.w = int(o.n), mf.h = int(o.n), mf.ext = map_ext;   // (voids, critical points)
    const bool over = arrows_over(cv), own_frame = cv->flow_own_frame();
    // what the overlays are, in words, for a title that names them (the save option 'title_overlays'; each kind
    // only where its own save option draws it)
    json::array words;
    if (!cv->contour_layers()->empty()) words.push_back(json::array{"contours", "contours"});
    if (arrows_over(cv))
        words.push_back(json::array{"arrows", arrows_of(o, r.req.field) == r.req.field ? "arrows" : "velocity arrows"});
    if (cv->flow_layer())
        if (const std::string w = c_.flow_->title_words(); !w.empty()) words.push_back(json::array{"arrows", w});
    if (cv->void_layer()) words.push_back(json::array{"voids", "void outlines"});
    if (cv->crit_layer()) words.push_back(json::array{"critical", "critical points"});
    for (const auto& m : *cv->mark_layers())
        if (!m.words.empty()) words.push_back(json::array{"marks", m.words});
    json::object b{{"kind", "map"},
                   {"options", opts},
                   {"title", plain_title()},
                   {"overlay_words", words},
                   {"hubble", opt_num(o.hubble())},
                   {"view", json::array{cv->view()[0], cv->view()[1], cv->view()[2], cv->view()[3]}},
                   {"panels", nullptr},
                   {"slice", nullptr}};
    if (o.dim == 3 && (r.hires || !(r.req.thickness > 1))) {
        const int a = r.hires ? r.hires->axis : r.req.axis;
        b["slice"] = json::object{{"name", std::string(1, "xyz"[a])},
                                  {"pos", r.hires ? r.hires->center : slice_centre(r)},
                                  {"text", map_where(r)},
                                  {"box", bool(o.box)},
                                  {"n", o.n},
                                  {"lo", o.box ? o.lo()[size_t(a)] : 0.0},
                                  {"length", o.box ? o.length()[size_t(a)] : double(o.n)}};
    }
    return [=, pixels = save::writes_pixels(opts), lines = r.lines, contours = cv->contour_layers(), labels = cv->contour_labels(),
            arrows = cv->arrow_layer(), flow = cv->flow_layer(), voids = cv->void_layer(),
            crit = cv->crit_layer(), marks = cv->mark_layers(), phase = c_.presets_->phase_bundle()](const std::string& folder) {
        const MapResult& r = *map;
        const int64_t n0 = r.plane->n0, n1 = r.plane->n1;
        std::vector<double> values(size_t(n0 * n1));
#pragma omp parallel for schedule(static) if (n0 * n1 >= 65536)
        for (int64_t iy = 0; iy < n1; iy++)
            for (int64_t ix = 0; ix < n0; ix++) values[size_t(iy * n0 + ix)] = r.plane->v[size_t(ix * n1 + iy)];
        save::write_npy(folder + "/values.npy", values, n1, n0);
        const std::string rgb = folder + "/rgb.npy";
        if (whole) {
            const FullVectors& full = *whole;
            std::vector<uint8_t> px(size_t(full.w() * full.h() * 3), 255);
            if (!r.vectors)
#pragma omp parallel for schedule(static)
                for (int64_t y = 0; y < full.h(); y++)
                    for (int64_t x = 0; x < full.w(); x++)
                        std::copy_n(r.rgb->data() + 3 * ((full.r0 + y / full.k) * r.w + full.c0 + x / full.k), 3, px.data() + 3 * (y * full.w() + x));
            save::write_npy_rgb(rgb, px, int(full.h()), int(full.w()));
        } else if (pixels) save::write_npy_rgb(rgb, *r.rgb, r.h, r.w);
        json::object ov;
        ov["contours"] = save::contours_json(*contours, lines ? lines->levels : std::vector<double>{}, f);
        ov["labels"] = save::labels_json(*labels, f, lines && lines->log);
        if (over) ov["arrows"] = save::arrows_json(*arrows, f);
        else if (r.vectors && arrows) ov["vectors"] = json::array{save::vectors_json(*arrows, f)};
        if (flow) ov["flow"] = save::flow_json(*flow, own_frame ? f : mf);
        if (voids) ov["voids"] = save::voids_json(*voids, mf);
        if (crit) ov["critical"] = save::critical_json(*crit, mf);
        if (!marks->empty()) {
            json::array over_it;
            for (const auto& m : *marks) over_it.push_back(save::marks_json(m, m.own ? f : mf));
            ov["marks"] = std::move(over_it);
        }
        json::object panel = p, figure = b;
        if (r.lit()) light_json(folder, r, panel);
        if (phase) figure["phase"] = phase(folder);
        panel["overlay"] = std::move(ov);
        figure["panels"] = json::array{std::move(panel)};
        return figure;
    };
}

namespace {

// a grid panel's voids (one pixel per unit of its extent, y down from its top) in its data frame, as voids_json
// gives the map's
json::object grid_voids_json(const ex::Overlay& ov, const std::array<double, 4>& e, double width, bool dark) {
    VoidLayer v;
    for (const auto& c : ov.circles) v.outlines.push_back({c.x, c.y, c.rx, c.ry, 0.0, false});
    for (const auto& c : ov.ellipses) v.outlines.push_back({c.x, c.y, c.rx, c.ry, c.angle, false});
    for (const auto& c : ov.dashed) v.outlines.push_back({c.x, c.y, c.rx, c.ry, 0.0, true});
    for (auto& r : v.outlines) r.width = width, r.dark = dark;
    for (const auto& m : ov.marks) v.marks.push_back({m.x, m.y, m.own});
    save::Frame f;
    f.w = std::max(e[1] - e[0], 1e-300), f.h = std::max(e[3] - e[2], 1e-300), f.ext = e;
    return save::voids_json(v, f);
}

json::object write_grid(const std::string& folder, const json::object& opts, const GridResult& g);

}  // namespace

save::Bundle ExploreSaver::grid_bundle(const json::object& opts) const {
    const auto last = c_.grid_->last();
    if (!last) throw std::runtime_error("no figure grid on screen");
    return [last, opts = save::options(opts)](const std::string& folder) { return write_grid(folder, opts, *last); };
}

namespace {

json::object write_grid(const std::string& folder, const json::object& opts, const GridResult& g) {
    json::object b{{"kind", "grid"},
                   {"options", opts},
                   {"rows", g.req.rows},
                   {"cols", g.req.cols},
                   {"merged", g.req.merged},
                   {"title", g.save_title},
                   {"slice", nullptr}};
    json::array panels;
    const GridSavePanel* first = nullptr;
    for (size_t k = 0; k < g.save.size(); k++) {
        if (!g.save[k]) {
            panels.push_back(nullptr);
            continue;
        }
        const GridSavePanel& sp = *g.save[k];
        if (!first) first = &sp;
        const std::string name = "panel" + std::to_string(k) + ".npy";
        save::write_npy(folder + "/" + name, sp.values(), sp.n1, sp.n0);
        save::Frame f;
        f.w = g.tile, f.h = g.tile_h, f.ox = sp.x0, f.oy = sp.y0, f.ext = sp.ext;
        const std::vector<ContourLayer> mine(g.contours.begin() + std::ptrdiff_t(sp.contours_begin),
                                             g.contours.begin() + std::ptrdiff_t(sp.contours_end));
        panels.push_back(json::object{
            {"values", name},
            {"log", sp.log},
            {"cmap", sp.cmap},
            {"classes", named_json(sp.cmap)},
            {"lo", sp.lo},
            {"hi", sp.hi},
            {"ext", json::array{sp.ext[0], sp.ext[1], sp.ext[2], sp.ext[3]}},
            {"names", json::array{sp.names[0], sp.names[1]}},
            {"box", sp.box},
            {"n", sp.n},
            {"corner", json::array{sp.corner[0], sp.corner[1]}},
            {"length", json::array{sp.length[0], sp.length[1]}},
            {"bar_label", sp.bar_label},
            {"bar_ticks", ticks_json(ex::band_ticks(sp.cmap, sp.lo, sp.hi, sp.log))},
            {"bar_label_merged", sp.bar_label_merged},
            {"title", sp.title},
            {"label", sp.label},
            {"quantity", sp.quantity},
            {"hubble", opt_num(sp.hubble)},
            {"dim", sp.dim},
            {"overlay", json::object{{"vectors", sp.vectors < 0 ? json::array{} : json::array{save::vectors_json(g.vectors[size_t(sp.vectors)], f)}},
                                     {"contours", save::contours_json(mine, sp.levels, f)},
                                     {"labels", save::labels_json(sp.labels, f, sp.log)},
                                     {"voids", sp.voids ? json::value(grid_voids_json(*sp.voids, sp.ext, sp.void_line, sp.void_dark))
                                                        : json::value(nullptr)}}},
            {"step", sp.step}});
    }
    b["panels"] = panels;
    // the nested zoom: per pair of panels the square on the first one (its
    // fractions, y upward) and where the second sits from it
    if (g.req.zoom && !g.pairs.empty()) {
        json::array pairs;
        for (const auto& pr : g.pairs)
            pairs.push_back(json::array{pr.a, pr.b, json::array{pr.sq[0], pr.sq[1], pr.sq[2], pr.sq[3]}, pr.side});
        b["zoom"] = json::object{{"pairs", pairs}};
    } else if (g.req.zoom) {
        b["zoom"] = json::object{{"pairs", json::array{}}};
    }
    const bool slab = std::any_of(g.req.panels.begin(), g.req.panels.end(), [](const auto& p) { return p && (p->thickness > 1 || p->place); });
    if (first && first->dim == 3 && !slab) {
        const int a = g.req.axis;
        // the slice's place converted with the first panel's box (its h, its cells)
        for (const auto& p : g.req.panels)
            if (p) {
                const ex::OutputSet& o = *p->out;
                b["slice"] = json::object{{"name", std::string(1, "xyz"[a])},
                                          {"pos", g.req.position},
                                          {"text", g.req.position_text},
                                          {"box", bool(o.box)},
                                          {"n", o.n},
                                          {"lo", o.box ? o.lo()[size_t(a)] : 0.0},
                                          {"length", o.box ? o.length()[size_t(a)] : double(o.n)}};
                break;
            }
    }
    if (save::writes_pixels(opts)) {
        // the panels at full resolution (each at the largest panel's own pixels, enlarged only beside arrows); a borderless
        // figure's panels touch, so its full-resolution twin is merged
        GridRequest q = g.req;
        q.max_tile = int64_t(1) << 30;
        q.enlarge = false;
        q.ground = {255, 255, 255};
        q.geom = {};
        if (opts.at("kind").as_string() != "full") q.merged = true;
        const GridResult full = make_grid(q);
        save::write_npy_rgb(folder + "/rgb.npy", full.rgb, full.h, full.w);
        b["rgb"] = "rgb.npy";
        save::Frame f;
        f.w = full.w, f.h = full.h, f.ext = {0, double(full.w), double(full.h), 0};
        b["pixel_contours"] = save::contours_json(full.contours, {}, f);
        if (!full.vectors.empty()) {
            json::array vectors;
            for (const auto& a : full.vectors) vectors.push_back(save::vectors_json(a, f));
            b["pixel_vectors"] = vectors;
        }
        // each panel's voids clipped to its tile, and the nested zoom's squares and lines (picture pixels, y down)
        if (!full.voids.outlines.empty() || !full.voids.marks.empty()) {
            json::array rings, marks;
            for (const auto& r : full.voids.outlines) {
                json::array to{r.x, r.y, r.rx, r.ry, r.angle, r.dashed, json::array{r.clip.x(), r.clip.y(), r.clip.width(), r.clip.height()}};
                if (r.width != 1 || r.dark) to.push_back(r.width), to.push_back(r.dark);
                rings.push_back(to);
            }
            for (const auto& d : full.voids.marks)
                marks.push_back(json::array{d.x, d.y, d.own,
                                            json::array{d.clip.x(), d.clip.y(), d.clip.width(), d.clip.height()}});
            b["pixel_voids"] = json::object{{"rings", rings}, {"marks", marks}};
        }
        if (full.links) {
            json::array rects, lines;
            for (const auto& r : full.links->rects) rects.push_back(json::array{r[0], r[1], r[2], r[3]});
            for (const auto& l : full.links->lines) lines.push_back(json::array{l[0], l[1], l[2], l[3]});
            b["pixel_links"] = json::object{{"rects", rects}, {"lines", lines},
                                            {"lw", std::max(1.0, double(full.tile) / 512.0)}};
        }
    }
    return b;
}

}  // namespace

void ExploreSaver::save_to(const std::string& path, const std::string& how,
                           std::function<void(bool, const std::string&)> done) {
    auto say = [this, done](bool ok, const std::string& m) {
        if (c_.status) c_.status(m);
        if (done) done(ok, m);
    };
    auto screen = [this](const std::string& p, std::function<void(bool, const std::string&)> then) {
        const bool busy = c_.view_->busy->isVisible();          // the busy line is not part of the picture
        c_.view_->busy->hide();
        c_.view_->canvas->finish_strokes();                     // (contour lines a thread still strokes)
        const QImage picture = c_.presets_->phase_under(c_.view_->canvas->picture());
        c_.view_->busy->setVisible(busy);
        drawer_->write([picture, p] {
            if (!save::save_png(picture, p)) throw std::runtime_error("cannot write " + p);
            return p;
        }, std::move(then));
    };
    // (a file written on the drawer's thread: 'as' after its name)
    auto saved = [say](const std::string& as) {
        return [say, as](bool ok, const std::string& text) { say(ok, ok ? "Saved " + text + as : "Not saved: " + text); };
    };
    if (c_.v3d_->shown()) {                             // the 3D view, a picture of pixels only
        const std::string png = save::format_of(path, "") == "png" ? path : path + ".png";
        if (!can_save()) {
            say(false, "Not saved: the 3D view is not drawn yet");
            return;
        }
        try {
            c_.v3d_->with_picture([this, png, say, saved](std::function<QImage()> picture) {
                if (!picture) {
                    say(false, "Not saved: the 3D view changed before its contours were there");
                    return;
                }
                drawer_->write([picture, png] {
                    if (!picture().save(qs(png))) throw std::runtime_error("cannot write " + png);
                    return png;
                }, saved(""));
            });
        } catch (const std::exception& e) {
            say(false, std::string("Not saved: ") + e.what());
        }
        return;
    }
    try {
        if (!can_save()) throw std::runtime_error(c_.grid_->shown() ? "no figure grid on screen" : "no map on screen");
        if (how == "voids") {
            say(true, "Saved " + c_.voids_->write_csv(path));
            return;
        }
        if (how == "screen") {
            screen(path, saved(" as on screen"));
            return;
        }
        if (!c_.grid_->shown() && values_suffix(path)) {
            drawer_->write([path, map = std::shared_ptr<const MapResult>(c_.shown_), e = map_extent(*c_.shown_)] {
                const auto x = e.ext();
                return save::save_values(path, map->plane->v, map->plane->n0, map->plane->n1, {x[0], x[2]}, {x[1], x[3]},
                                         {std::string(1, "xyz"[e.rest[0]]), std::string(1, "xyz"[e.rest[1]])},
                                         map->req.out->box ? "Mpc" : "cells");
            }, saved(""));
            return;
        }
        const json::object opts = save_options_;
        const std::string fmt_ = save::format_of(path, std::string(opts.at("format").as_string()));
        const bool grid = c_.grid_->shown();
        const std::shared_ptr<const MapResult> map = grid ? nullptr : c_.shown_;
        if (!drawer_->drawing()) {                    // (the map in its range's colours, not those for now; the lines on the
            c_.finish_colours();                         // screen once the worker has traced them: the figure's now)
            c_.finish_lines();
        }
        if (grid != c_.grid_->shown() || (map && map != c_.shown_ && (!c_.shown_ || !same_plane(map->req, c_.shown_->req))))
            throw std::runtime_error(grid ? "the figure grid was left" : "the map was left");
        if (map && c_.provisional_) throw std::runtime_error("the map's colour range is still being read: save it once it is there");
        if (grid && !c_.grid_->whole()) throw std::runtime_error("the figure is still being read: save it once all of its panels are there");
        save::Bundle data = drawer_->drawing() ? save::Bundle{} : bundle(opts);
        // the table of the voids drawn, as they are now: another slice may be on screen by the time the figure is drawn
        std::optional<std::string> csv;
        std::string no_csv;
        if (data && !grid && opts.at("voids").as_bool() && c_.voids_->outlines_shown()) {
            const std::string folder = save::bundle_folder();
            try {
                std::ifstream in(c_.voids_->write_csv(folder + "/voids.csv"), std::ios::binary);
                csv.emplace(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            } catch (const std::exception& e) {
                no_csv = e.what();
            }
            std::error_code ec;
            std::filesystem::remove_all(folder, ec);
        }
        drawer_->start(path, [path, fmt_, csv, no_csv, screen, say](bool ok, const std::string& written, const std::string& note) {
            if (ok) {
                std::string msg = "Saved " + written;
                std::string why = no_csv;
                if (csv) {                       // beside the map ('_voids' not said twice)
                    const std::filesystem::path p(path);
                    std::string stem = p.stem().generic_string();
                    if (stem.size() >= 6 && stem.compare(stem.size() - 6, 6, "_voids") == 0) stem.resize(stem.size() - 6);
                    const std::string table = (p.parent_path() / (stem + "_voids.csv")).generic_string();
                    std::ofstream out(table, std::ios::binary);
                    out << *csv;
                    out.close();
                    if (out) msg += ", " + table;
                    else why = "cannot write " + table;
                }
                if (!why.empty()) msg += " (void table not saved: " + why + ")";
                say(true, msg + (note.empty() ? "" : "; " + note));
            } else if (note != "too_large" && note != "no_data" && fmt_ == "png") {
                screen(path, [say, written](bool ok, const std::string& text) {
                    say(ok, ok ? "Saved " + text + " as on screen: " + written : "Not saved: " + written);
                });
            } else {
                say(false, "Not saved: " + written);
            }
        }, std::move(data));
    } catch (const std::exception& e) {
        say(false, std::string("Not saved: ") + e.what());
    }
}

QString ExploreSaver::save_folder(bool* made) const {
    *made = false;
    if (!save_folder_.isEmpty() && QDir(save_folder_).exists()) return save_folder_;
    const std::string own = kept_folders(c_.settings_).figures;
    const QString d = QDir(qs(own.empty() ? jobs::figures_root() : own)).filePath("explore");
    if (QDir(d).exists()) return d;
    *made = QDir().mkpath(d);
    return *made ? d : QDir::homePath();
}

QString ExploreSaver::ask_save_path(const QString& name, const QString& filters, QString* chosen) {
    bool made = false;
    const QString folder = save_folder(&made), start = QDir(folder).filePath(name);
    const QString f = on_file_dialog ? on_file_dialog(start, filters, chosen)
                                     : QFileDialog::getSaveFileName(&c_, "Save image", start, filters, chosen);
    const QString into = f.isEmpty() ? QString() : QFileInfo(f).absolutePath();
    if (made && into != QFileInfo(start).absolutePath()) QDir().rmdir(folder);      // (not used: gone again)
    if (f.isEmpty()) return f;
    save_folder_ = into;
    if (c_.settings_) c_.settings_->setValue("explore/save_folder", into);
    return f;
}

void ExploreSaver::save_image() {
    if (!can_save()) {
        if (c_.v3d_->shown() && c_.status) c_.status("Not saved: the 3D view is not drawn yet");
        return;
    }
    if (c_.v3d_->shown()) {
        const QString f = ask_save_path(qs(save_stem() + ".png"), "PNG image (*.png)", nullptr);
        if (f.isEmpty()) return;
        QApplication::setOverrideCursor(Qt::WaitCursor);
        save_to(ss(f), "", [](bool, const std::string&) { QApplication::restoreOverrideCursor(); });
        return;
    }
    const bool grid = c_.grid_->shown();
    const std::string fmt0(save_options_.at("format").as_string());
    const auto images = save::file_filters();
    QStringList order;
    for (const auto& [f, t] : images)
        if (f == fmt0) order << qs(t);
    for (const auto& [f, t] : images)
        if (f != fmt0) order << qs(t);
    if (!grid) {
        order << kScreenFilter << kNpyFilter << kCsvFilter;
        if (c_.voids_->outlines_shown()) order << kVoidFilter;
    }
    std::string ext0 = fmt0 == "tiff" ? "tif" : fmt0;
    QString chosen;
    const QString f = ask_save_path(qs(save_stem() + "." + ext0), order.join(";;"), &chosen);
    if (f.isEmpty()) return;
    std::string path = ss(f), how;
    if (chosen == kVoidFilter) {
        how = "voids";
    } else if (chosen == kScreenFilter) {
        how = "screen";
        path = save::with_format(path, "png");
    } else if (!values_suffix(path)) {
        std::string by_filter = fmt0;
        for (const auto& [k, t] : images)
            if (qs(t) == chosen) by_filter = k;
        const std::string fmt_ = save::format_of(path, by_filter);
        if (fmt_ != fmt0) {
            json::object o = save_options_;
            o["format"] = fmt_;
            set_save_options(o);
        }
        path = save::with_format(path, fmt_);
    }
    QApplication::setOverrideCursor(Qt::WaitCursor);
    save_to(path, how, [](bool, const std::string&) { QApplication::restoreOverrideCursor(); });
}

bool ExploreSaver::busy() const { return drawer_->busy(); }

QWidget* ExploreSaver::widget(const std::string& name) const {
    return name == "save_options" ? save_opts_btn_ : nullptr;
}

}  // namespace lamina::app
