// Explore's preset of a wall in phase space (explore_presets_ui.h, phase_chart.h): the number of streams around a wall of
// the chosen void, a dashed line straight through it, and under the map the velocity along that line of every stream on
// it, in the void's own frame. The wall is looked for in the grid of the streams, off this thread; the streams along the
// line come from the loaded tessellation, as a click's do (explore_server_ui.h). The line can be dragged.
#include "explore_presets_ui.h"

#include <QApplication>
#include <QComboBox>
#include <QLabel>
#include <QMetaObject>
#include <QPainter>
#include <QPointer>
#include <QSpinBox>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <thread>
#include <utility>

#include "../analysis/phase_line.h"
#include "../analysis/presets3d.h"
#include "../analysis/query_client.h"
#include "explore_canvas.h"
#include "explore_save.h"
#include "explore_server_ui.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "phase_chart.h"
#include "widgets.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;
namespace ph = lamina::explore::phase;

namespace {
constexpr const char* kId = "wall_phase_space";
constexpr const char* kName = "Wall in phase space";
constexpr const char* kReading = "Reading the streams";
constexpr int kPoints = 1600, kPointsDragged = 700;      // on the line at first; while it is dragged
constexpr size_t kPointsMore = 2400;                     // ... at the folds and where the velocity runs fast
constexpr int kRounds = 4;
constexpr size_t kDots = 60000;                          // no more points once there are so many streams (a line through a cluster)
constexpr double kShare = 0.004;                         // of the velocities' range: a dot's width
constexpr double kSquare = 70;                           // degrees: a wall crossed at less is said so
}  // namespace

struct ExploreControls::Phase {
    ~Phase() { stop(); }
    void stop() {                                        // the search for a wall: it ends by itself, waited for by nobody
        if (search) search->cancel = true;
        search.reset();
    }
    // the void, and the wall found
    std::shared_ptr<const ex::OutputSet> out;
    std::shared_ptr<const ex::VoidCatalogue> cat;
    int64_t row = -1;
    std::array<double, 3> centre{};
    double radius = 0;
    std::optional<ph::Wall> wall;
    std::shared_ptr<ex::vol::Progress> search;           // under way (null: done)
    // the line in the slice
    std::optional<SliceGeom> geom;                       // the picture on the map
    double y = 0;                                        // its place up the picture (Mpc)
    double drawn_y = 0;                                  // ... as drawn last
    bool dragging = false, moved = false;
    // its streams
    std::string want, asked;                             // the line on the map, and the one its streams were asked for
    uint64_t serial = 0;
    bool asking = false;
    std::optional<std::array<double, 3>> motion;         // the void's own (km/s)
    double spacing = 0;
    std::shared_ptr<const ph::Line> line;
    std::array<double, 2> line_at{};                     // ... of this slice and height (Mpc)
    int64_t row_ranged = -1;                             // the void the chart's range was last made for
    // the tessellation, and the map's own point values
    bool load_tried = false, values_asked = false;
    bool in = false;                                     // (phase_follow, not from within itself)
    int placed_axis = -1, placed_index = -1;
};

void ExploreControls::add_phase_preset(std::vector<ViewPreset>& to) {
    ViewPreset p;
    p.id = kId, p.name = kName;
    p.menu = "zoom";
    p.view = Picture::map;
    p.voids = true;
    p.needs = {"density", "streams"};
    p.why = [this]() -> std::string {
        const ex::OutputSet& o = *current_;
        if (o.dim != 3) return "needs a 3D output";
        if (!o.box) return "needs the box's size";
        if (!o.has("streams")) return "needs PS-DTFE's streams";
        if (!o.has("density")) return "needs the density";
        if (!o.wraps()) return "needs a whole periodic box";
        if (!o.equal_sides()) return "needs a cubic box";
        const std::string missing = server_->seen_missing(o);
        return missing.empty() ? "" : "needs the " + missing;
    };
    p.settings = [this] {
        phase_before_ = slice_kept();
        return json::object{{"compare", 0},      {"hires", 0},     {"field", "streams"}, {"thickness", 1},  {"smooth", 0.0},
                            {"cmap", "streams"}, {"log", false},   {"light", false},
                            {"~contours", false}, {"~vectors", false}, {"~voids", true}};
    };
    p.place = [this] { return phase_place(); };
    p.leave = [this] { phase_leave(); };
    to.push_back(std::move(p));
    // the line over the map; the map drawn tells it here which part of the box it shows
    mark_sources_["phase"] = [this](const SliceGeom& g) -> std::optional<MarkLayer> {
        if (!phase_) return std::nullopt;
        Phase& s = *phase_;
        s.geom = g;
        if (!s.wall || !shown_ || g.axis != s.wall->axis || g.field != "streams" || current_ != s.out) return std::nullopt;
        // (a window moved away takes the line along at its edge)
        const auto v = view_->canvas->view();
        const double high = g.hi[1] - g.lo[1], top = g.hi[1] - v[1] * high, bottom = g.hi[1] - v[3] * high, edge = 0.03 * (top - bottom);
        s.y = std::clamp(s.y, bottom + edge, top - edge);
        s.drawn_y = s.y;
        const double at = (g.hi[1] - s.y) / high;
        MarkLayer m;
        m.lines.push_back({.colour = Qt::white, .width_pt = 1.4, .dashed = true, .edge = true, .segs = {QLineF(0, at, 1, at)}});
        return m;
    };
    view_->canvas->on_line = [this](double y, bool done) {
        if (!phase_ || !phase_->geom) return;
        Phase& s = *phase_;
        const SliceGeom& g = *s.geom;
        s.y = g.hi[1] - y * (g.hi[1] - g.lo[1]);
        s.dragging = !done, s.moved = true;
        voids_redraw();
        phase_follow();
    };
}

// the same output, its files listed again: the wall and the line stay as long as its voids are the same
void ExploreControls::phase_again() {
    if (phase_->out == current_) return;
    if (phase_->cat && phase_->cat == voids_->shown_catalogue() && ex::same_output(*phase_->out, *current_)) {
        phase_->out = current_;
        voids_redraw();
        phase_follow();
    } else {
        preset_place();
    }
}

ViewPreset::Placed ExploreControls::phase_place() {
    const auto cat = voids_->shown_catalogue();
    const auto row = preset_void();
    if (!cat || !row || !current_) return "no voids here";
    if (!phase_) phase_ = std::make_shared<Phase>();
    Phase& s = *phase_;
    if (s.out == current_ && s.cat == cat && s.row == *row) {
        if (s.search) return {"", true};
        if (!s.wall) return "no wall found around this void";
        phase_show();                                    // (the same void clicked again: back to its wall)
        return {};
    }
    s.stop();
    if (s.out != current_) s.load_tried = false;
    s.out = current_, s.cat = cat, s.row = *row;
    s.centre = cat->centres[size_t(*row)], s.radius = ex::presets::void_radius(*cat, *row);
    s.wall.reset(), s.motion.reset(), s.line.reset();
    s.serial++, s.asking = false, s.asked.clear();
    view_->phase->set(nullptr);
    phase_follow();
    s.search = std::make_shared<ex::vol::Progress>();
    auto job = s.search;
    const std::string snapshot = server_->plan_options(current_).snapshot;
    const QPointer<ExploreControls> self(this);
    std::thread([self, job, out = s.out, centre = s.centre, radius = s.radius, snapshot] {
        std::optional<ph::Wall> wall;
        double spacing = 0;
        std::string why = "no wall found around this void";
        bool failed = false;
        try {
            wall = ph::find_wall(out, centre, radius, job.get());
            spacing = ph::particle_spacing(*out, snapshot);
        } catch (const std::exception& e) {
            why = e.what(), failed = true;
        }
        QMetaObject::invokeMethod(qApp, [self, job, wall, spacing, why, failed] {
            if (!self || !self->phase_ || self->phase_->search != job) return;      // (another void, or another preset, meanwhile)
            self->phase_->stop();
            self->phase_->wall = wall, self->phase_->spacing = spacing;
            if (failed) self->phase_->row = -1;          // (chosen again: searched again)
            self->preset_placed(wall ? "" : why);
            if (wall) self->phase_show();
            self->phase_follow();
        }, Qt::QueuedConnection);
    }).detach();
    return {"", true};
}

void ExploreControls::phase_show() {
    Phase& s = *phase_;
    const ph::Wall& w = *s.wall;
    const ph::Window at = ph::window_of(*s.out, w);
    const auto rest = ex::rest_axes(w.axis);
    const double cell = s.out->cell(w.axis);
    const auto its = by_preset();
    preset_applying_++;
    s.y = w.at[size_t(rest[1])], s.moved = false, s.values_asked = false;
    drop_kept_zoom();
    zoom_->cancel();
    zoom_->set_at(0);
    show_step();
    axis_->setCurrentIndex(w.axis);
    index_->setValue(int(std::floor((w.at[size_t(w.axis)] - s.out->lo()[size_t(w.axis)]) / cell)));
    s.placed_axis = axis_->currentIndex(), s.placed_index = index_->value();
    zoom_->add_step(zoom_window(*s.out, rest, at.x, at.y), nullptr);     // (the one step: another axis has none)
    show_step();
    preset_applying_--;
    phase_follow();
}

// the chart goes; with 'none' also the slice and the zoom as they were
void ExploreControls::phase_leave() {
    const auto before = std::exchange(phase_before_, nullptr);
    if (!phase_) return;
    const std::shared_ptr<Phase> s = std::exchange(phase_, nullptr);
    s->stop();
    if (need_ && need_->at.empty()) drop_answer();
    view_->phase->hide(), view_->phase_bar->hide();
    view_->phase->set(nullptr);
    view_->canvas->show_x_axis(true);
    view_->canvas->set_line(std::nullopt);
    if (before && preset_back_ && current_ && s->placed_axis >= 0) before(axis_->currentIndex() == s->placed_axis);
}

bool ExploreControls::phase_busy() const {
    return phase_ && (phase_->search || phase_->asking || (phase_->wall && server_->phase() == "starting" && need_));
}

bool ExploreControls::phase_close() const { return phase_ && phase_->wall && zoom_->step(); }

void ExploreControls::phase_failed(bool other_files) {
    if (!phase_) return;
    if (other_files) phase_->motion.reset(), phase_->line.reset();
    phase_->asking = false, phase_->serial++;
    phase_->asked.clear();
    phase_->load_tried = true;                           // (the button, from here on)
}

void ExploreControls::phase_follow() {
    if (!phase_ || phase_->in) return;
    const std::shared_ptr<Phase> held = phase_;          // (the preset may end in here)
    Phase& s = *held;
    s.in = true;
    struct Out {
        bool& in;
        ~Out() { in = false; }
    } out{s.in};
    PhaseChart* chart = view_->phase;
    const bool here = picture() == Picture::map;
    if (chart->isHidden() == here) {
        chart->setVisible(here), view_->phase_bar->setVisible(here);
        view_->canvas->show_x_axis(!here);
        if (!here) view_->canvas->set_line(std::nullopt);
    }
    if (!here) return;
    if (!s.wall) {
        chart->set_words(s.search ? "Finding a wall…" : "No wall found around this void");
        view_->canvas->set_line(std::nullopt);
        return;
    }
    if (!preset_applying_ && preset_on_ && current_->dim == 3 && axis_->currentIndex() != s.wall->axis) {      // the line is along another axis
        end_preset(false);
        return;
    }
    if (!s.geom || !shown_ || current_ != s.out || s.geom->axis != s.wall->axis || s.geom->field != "streams") return;
    // the line on the map as it is now, over the part shown
    const SliceGeom& g = *s.geom;
    const auto v = view_->canvas->view();
    const double wide = g.hi[0] - g.lo[0], high = g.hi[1] - g.lo[1];
    const double top = g.hi[1] - v[1] * high, bottom = g.hi[1] - v[3] * high;
    if (s.y != s.drawn_y || s.y < bottom || s.y > top || !view_->canvas->has_image()) voids_redraw();
    view_->canvas->set_line((g.hi[1] - s.y) / high);
    const double w = std::max(1, view_->canvas->image_width());
    const QRect shown = view_->canvas->source();         // (whole pixels of the picture are shown)
    const double x0 = g.lo[0] + wide * shown.left() / w, x1 = g.lo[0] + wide * (shown.left() + shown.width()) / w;
    chart->set_ends(x0, x1, QString(QChar("xyz"[g.rest[0]])));
    char b[200];
    std::snprintf(b, sizeof b, "%d %.9g %.9g %.9g %.9g %d", g.axis, g.position, s.y, x0, x1, int(s.dragging));
    s.want = b;
    if (server_->running_for(current_.get())) {
        if (s.want != s.asked) phase_ask();
        // the map itself: point values of the window in the place of the grid's cells
        const ZoomStep* step = zoom_->step();
        if (!s.values_asked && !s.asking && step && !step->shot && !zoom_->running() && drawn_serial_ == serial_ && !preset_applying_) {
            ex::ZoomRegion z;
            z.axis = g.axis, z.index = index_->value(), z.thickness = 1, z.rest = g.rest;
            const auto at = step->at;
            z.a0 = {g.lo[0] + at[0] * wide, g.lo[0] + at[2] * wide};
            z.a1 = {g.hi[1] - at[3] * high, g.hi[1] - at[1] * high};
            z.res = std::clamp(view_->canvas->target_pixels().width(), 800, 1600);
            s.values_asked = zoom_->carry(current_, z, false, true);
        }
        return;
    }
    // (the streams of another line, or of a part of this one, are no picture of it: they are back when the map is)
    const double little = 1e-6 * wide;
    if (!s.line || std::fabs(s.line_at[0] - g.position) > little || std::fabs(s.line_at[1] - s.y) > little ||
        s.line->x0() > x0 + little || s.line->x1() < x1 - little) {
        chart->set(nullptr);
        chart->set_words("The velocities need the tessellation");
    } else if (!chart->curve()) {
        phase_curve();
    }
    if (need_) return;
    need_ = Need{current_, "", [this] { phase_follow(); }, nullptr};
    if (!std::exchange(s.load_tried, true)) meet_need();
    else say_need();
}

void ExploreControls::phase_ask() {
    Phase& s = *phase_;
    if (s.asking) return;                                // (its answer asks again)
    const SliceGeom& g = *s.geom;
    const int along = g.rest[0], up = g.rest[1], axis = g.axis;
    const auto ends = view_->phase->ends();
    auto line = std::make_shared<ph::Line>(along, ends.first, ends.second);
    s.asking = true, s.asked = s.want;
    view_->phase->set_words(QString(kReading) + "…");      // (seen while there is no curve)
    const uint64_t serial = ++s.serial;
    const bool quick = s.dragging;
    std::array<double, 3> at{};
    at[size_t(up)] = s.y, at[size_t(axis)] = g.position;
    const std::array line_at{g.position, s.y};
    const auto points = [at, along](const std::vector<double>& x) {
        std::vector<double> p;
        p.reserve(3 * x.size() + 4500);
        for (double v : x) {
            auto q = at;
            q[size_t(along)] = v;
            p.insert(p.end(), q.begin(), q.end());
        }
        return p;
    };
    const auto x = line->first(quick ? kPointsDragged : kPoints);
    std::vector<double> first = points(x);
    const std::vector<double> ball = s.motion ? std::vector<double>() : ph::ball_points(*s.out, s.centre, 0.5 * s.radius);
    first.insert(first.end(), ball.begin(), ball.end());
    // the first points, then rounds of more where the streams turn
    auto round = std::make_shared<std::function<void(int, std::vector<double>, std::shared_ptr<PointFields>)>>();
    *round = [this, of = std::weak_ptr(phase_), serial, line, line_at, quick, points, n = ball.size() / 3,
              weak = std::weak_ptr(round)](int k, std::vector<double> x, std::shared_ptr<PointFields> f) {
        if (!phase_ || of.lock() != phase_ || phase_->serial != serial) return;
        Phase& s = *phase_;
        if (k == 0 && n) s.motion = ph::mean_velocity(*f, x.size(), n);
        line->add(x, *f);
        const bool stale = s.want != s.asked;
        const auto more = quick || stale || k >= kRounds || line->streams() > kDots ? std::vector<double>() : line->next(kShare, kPointsMore + kPoints - std::min(line->points(), kPointsMore + kPoints));
        if (k == 0 || more.empty()) {
            s.line = std::make_shared<ph::Line>(*line), s.line_at = line_at;
            phase_curve();
        }
        if (more.empty()) {
            s.asking = false;
            phase_follow();                              // (the line moved meanwhile, and the map's values wait)
            return;
        }
        server_->query(points(more), [self = weak.lock(), k, more](std::shared_ptr<PointFields> g) { (*self)(k + 1, more, g); }, kReading);
    };
    server_->query(first, [round, x](std::shared_ptr<PointFields> f) { (*round)(0, x, f); }, kReading);
}

void ExploreControls::phase_curve() {
    Phase& s = *phase_;
    if (!s.line || !s.motion || !s.wall) return;
    auto d = s.line->dots((*s.motion)[size_t(s.wall->along)]);
    auto c = std::make_shared<PhaseCurve>();
    c->folded = s.line->folded();
    std::tie(c->lo, c->hi) = ph::density_range(d.density);
    if (!d.v.empty()) {
        const auto [a, b] = std::minmax_element(d.v.begin(), d.v.end());
        const double low = std::min(0.0, *a), high = std::max(0.0, *b), room = 0.06 * std::max(1.0, high - low);
        c->v0 = low - room, c->v1 = high + room;
        // (while the line is dragged the axis stands still as long as the dots fill most of it)
        if (const auto was = view_->phase->curve(); was && s.dragging && s.row_ranged == s.row && was->v0 <= low && was->v1 >= high && c->v1 - c->v0 > 0.6 * (was->v1 - was->v0))
            c->v0 = was->v0, c->v1 = was->v1;
    }
    s.row_ranged = s.row;
    c->x = std::move(d.x), c->v = std::move(d.v), c->density = std::move(d.density);
    c->spacing = s.spacing;
    if (!ex::lattice_elements(*s.out).empty()) c->note = "from Delaunay cells";       // (the grids: of curved ones)
    if (!s.moved && index_->value() == s.placed_index && s.wall->angle < kSquare)
        c->note += QString(c->note.isEmpty() ? "" : " · ") + QString("wall at %1° to the line").arg(std::lround(s.wall->angle));
    view_->phase_bar->set(kPhaseColours, c->lo, c->hi, "ρ/ρ̄ of the stream (log scale)", true, 0);
    view_->phase->set(std::move(c));
}

namespace {
json::array list(const std::vector<double>& v) { return json::array(v.begin(), v.end()); }
json::array pairs(const std::vector<std::array<double, 2>>& v) {
    json::array a;
    for (const auto& p : v) a.push_back(json::array{p[0], p[1]});
    return a;
}
}  // namespace

json::value ExploreControls::phase_dump() const {
    if (!phase_) return nullptr;
    const Phase& s = *phase_;
    json::object d{{"shown", !view_->phase->isHidden()}, {"words", ss(view_->phase->words())}, {"void", s.row}, {"radius", s.radius}, {"spacing", s.spacing},
                   {"centre", json::array{s.centre[0], s.centre[1], s.centre[2]}}, {"y", s.y}, {"busy", phase_busy()}};
    if (const auto& w = s.wall)
        d["wall"] = json::object{{"along", w->along}, {"axis", w->axis}, {"at", json::array{w->at[0], w->at[1], w->at[2]}}, {"thick", w->thick},
                                 {"normal", json::array{w->normal[0], w->normal[1], w->normal[2]}}, {"angle", w->angle}};
    if (s.motion) d["motion"] = json::array{(*s.motion)[0], (*s.motion)[1], (*s.motion)[2]};
    if (s.geom) d["position"] = s.geom->position;
    if (const auto c = view_->phase->curve()) {
        d["x"] = list(c->x), d["v"] = list(c->v), d["density"] = list(c->density);
        d["folded"] = pairs(c->folded);
        d["range"] = json::array{c->lo, c->hi}, d["speeds"] = json::array{c->v0, c->v1};
        d["note"] = ss(c->note);
        const QRectF t = view_->phase->plot();
        const QPoint at = view_->phase->mapTo(view_, QPoint(0, 0));
        d["plot"] = json::array{t.left() + at.x(), t.top() + at.y(), t.width(), t.height()};
        const auto e = view_->phase->ends();
        d["ends"] = json::array{e.first, e.second};
    }
    if (s.line) {
        json::array n;
        for (const auto& [x, k] : s.line->counts()) n.push_back(json::array{x, k});
        d["streams"] = n;
    }
    return d;
}

bool ExploreControls::phase_drawn() const { return phase_ && view_->phase->curve() && !view_->phase->isHidden(); }

std::string ExploreControls::phase_title(const std::string& where) const { return std::string(kName) + (where.empty() ? "" : " · " + where); }

QImage ExploreControls::phase_under(QImage map) const {
    if (view_->phase->isHidden()) return map;
    const QImage chart = view_->phase->grab().toImage();
    QImage both(std::max(map.width(), chart.width()), map.height() + chart.height(), QImage::Format_ARGB32_Premultiplied);
    both.fill(view_->palette().color(QPalette::Window));
    both.setDevicePixelRatio(map.devicePixelRatio());
    QPainter p(&both);
    p.drawImage(QPointF(0, 0), map);
    p.drawImage(QPointF(0, map.height() / map.devicePixelRatio()), chart);
    return both;
}

save::Bundle ExploreControls::phase_bundle() const {
    if (!phase_drawn()) return nullptr;
    return [c = view_->phase->curve(), name = ss(view_->phase->name())](const std::string& folder) {
        const auto put = [&](const char* of, const std::vector<double>& v) {
            const std::string file = std::string("phase_") + of + ".npy";
            save::write_npy(folder + "/" + file, v, 1, int64_t(v.size()));
            return file;
        };
        return json::object{{"x", put("x", c->x)},
                            {"v", put("v", c->v)},
                            {"density", put("density", c->density)},
                            {"folded", pairs(c->folded)},
                            {"speeds", json::array{c->v0, c->v1}},
                            {"lo", c->lo},
                            {"hi", c->hi},
                            {"cmap", kPhaseColours},
                            {"bar_label", std::string(ex::kLog10) + "ρ/ρ̄ of the stream"},
                            {"bar_short", std::string(ex::kLog10) + "ρ/ρ̄"},
                            {"name", name},
                            {"ylabel", kPhaseSpeed},
                            {"ylabel_short", "velocity"},
                            {"yunit", "km/s"},
                            {"spacing", c->spacing},
                            {"spacing_label", kPhaseSpacing},
                            {"note", ss(c->note)}};
    };
}

}  // namespace lamina::app
