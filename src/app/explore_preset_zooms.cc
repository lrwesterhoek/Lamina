// Explore's presets for the zooms (explore_presets_ui.h): the walls between voids one after another on the map, the lowest
// first, and the nested zoom from the whole slice down to the fold at the edge of a wall inside a void. Where they look:
// analysis/explore/void_targets.h.
#include "../analysis/explore/explore_voids.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/voids/void_tables.h"
#include "../analysis/explore/void_targets.h"
#include "explore_layers.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_titles.h"
#include "explore_preset_zooms.h"
#include "explore_rows.h"
#include "explore_server_ui.h"
#include "explore_tab.h"
#include "explore_tables.h"
#include "explore_void_draw.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "text.h"
#include "wrap_row.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
constexpr double kWallHalf = 0.45;               // of the distance between two voids' centres: half the side of the wall's picture
constexpr double kOutOfSlice = 20;               // degrees: from here on the void line says it
}  // namespace

// ---- both
void MapPresets::ZoomPresets::put_back() {
    const auto b = std::exchange(before, std::nullopt);
    if (!b || !x.presets_->preset_back_ || !x.current_) return;
    const auto& steps = x.zoom_->steps();
    const bool zoomed_since = std::any_of(steps.begin(), steps.end(), [this](const ZoomStep& s) { return !known.count(s.id); });
    if (axis >= 0 && !zoomed_since) b->slice(x.presets_->preset_slice_);
    x.presets_->preset_zoomed_ = axis >= 0 && zoomed_since;
    if (!b->nested) return;
    GridPanel::NestedLook look = *b->nested;
    const bool flat = x.current_->dim != 3;      // (none there: kept for the next output with slices)
    // (squares of another slice axis would start over in the panels: those are left first, as they were not open before)
    if (x.steps_->picture() == Picture::nested && (flat || (!look.squares.empty() && look.axis != x.axis_->currentIndex()))) x.steps_->show_picture(Picture::map);
    x.grid_->set_nested(look);
}

// ---- the walls between voids
void MapPresets::ZoomPresets::read_table(const std::string& file) {
    read = {file, "", nullptr};
    const auto got = std::make_shared<Read>(read);
    x.presets_->preset_read([got] {
        try {
            got->tree = ex::tables::read_tree(got->file);
        } catch (const std::exception& e) {
            got->error = e.what();
        }
    }, [this, got] {
        if (read.file != got->file) return;
        read = *got;
        if (on_walls() && x.presets_->preset_on_->waiting) x.presets_->preset_place();
    });
}

ViewPreset::Placed MapPresets::ZoomPresets::place_wall() {
    if (x.steps_->picture() != (on(kWalls) ? Picture::map : Picture::nested)) return {"", true};               // (when it is back)
    const auto asked = this->asked();
    if (!table.empty() && (asked.file != table || of != x.current_)) {
        forget_walls();
        x.voids_redraw();                        // (the marks of another list)
        if (x.shown_) x.say_title(*x.shown_);
    }
    if (!asked.ready()) {
        say(asked.coming ? sentence(asked.why) + "…" : "");
        return {asked.why, asked.coming};
    }
    const auto pick = x.voids_->picked_row();
    if (table.empty()) {
        if (read.file != asked.file) read_table(asked.file);
        if (!read.error.empty()) {
            say();
            return std::exchange(read, {}).error;
        }
        if (!read.tree) {
            say("Reading the walls between the voids…");
            return {"", true};
        }
        const auto lo = x.current_->lo();
        walls = tg::walls(*read.tree, {lo[0], lo[1], lo[2]});
        table = asked.file, of = x.current_, picked = pick;
        if (walls.empty()) {
            say();
            return "no wall stands out from the noise";
        }
        go(0);
        return {};
    }
    if (!pick || pick == picked) return {};
    // another void is chosen: its own wall, else the lowest one it is on the other side of
    picked = pick;
    const auto centre = x.voids_->picked_centre();
    const auto chosen = centre ? tg::row_at(*read.tree, *centre) : std::nullopt;       // (the table's row: its grid may be coarser than the catalogue's)
    for (const bool own : {true, false})
        for (size_t k = 0; chosen && k < walls.size(); k++)
            if ((own ? walls[k].row : walls[k].other) == *chosen) {
                go(k);
                return {};
            }
    return "void " + std::to_string(*pick) + " has no such wall";
}

void MapPresets::ZoomPresets::go(size_t k) {
    const auto its = x.presets_->by_preset();
    at = k;
    const tg::Wall& w = walls[k];
    const double box = x.current_->length()[0];
    if (x.zoom_->running() && !x.zoom_->carrying()) x.zoom_->cancel();
    slice(w.axis, std::clamp<int64_t>(int64_t(std::floor(w.at[size_t(w.axis)] / box * double(x.current_->n))), 0, x.current_->n - 1));
    x.steps_->drop_kept_zoom();
    const ex::tables::Tree& t = *read.tree;
    const auto corner = x.current_->lo();
    const auto in_box = [&](int64_t b) {
        LoneVoid v{t.pos[size_t(b)], t.radius[size_t(b)], t.delta[size_t(b)]};
        for (size_t a = 0; a < 3; a++) v.centre[a] = corner[a] + std::fmod(std::fmod(v.centre[a] - corner[a], box) + box, box);
        return v;
    };
    pair = lone_voids(*x.current_, {in_box(w.row), in_box(w.other)}, ex::shapes::only(read.tree, {corner[0], corner[1], corner[2]}, {w.row, w.other}));
    const ex::Square q = tg::window(w, box);
    if (on(kIntoWall)) {
        tg::Vec there = w.at;
        for (size_t a = 0; a < 3; a++) there[a] += corner[a];
        void_of = of;
        say();
        const ex::Square wall = around(there, kWallHalf * w.apart);
        if (x.current_->has("streams")) nest({q, wall, wall}, {"density", "density", "density", "streams"}, {"box", "the two voids", "wall", "wall"});
        else nest({q, wall}, {"density", "density", "density"}, {"box", "the two voids", "wall"});
        if (x.zoom_->kind() == "point" && x.server_->at_hand(*x.current_)) x.grid_->zoom_evaluate();
        return;
    }
    x.zoom_->set_at(0);
    x.zoom_->add_step({q[0], 1 - q[3], q[1], 1 - q[2]}, nullptr);
    known.insert(x.zoom_->step()->id);
    x.steps_->show_step();
    say();
    x.voids_redraw();
    if (x.shown_ && !x.zoom_->shown()) x.say_title(*x.shown_);       // (the slice may be the one shown)
}

// the box and the two voids as the walls were found, smoothed; the wall itself at full detail, in colours of its own
void MapPresets::ZoomPresets::dress_wall(GridRequest& q) const {
    if (!q.zoom) return;
    for (size_t k = 0; k < std::min<size_t>(4, q.panels.size()); k++) {
        auto& p = q.panels[k];
        if (!p) continue;
        p->voids = nullptr, p->lines = false;
        if (p->field == "streams") p->streams_look(), p->clip = 0;
        if (p->field != "density") continue;
        if (k == 2) {
            p->key = "wall", p->cmap = "magma";
            continue;
        }
        p->cmap = "gray_r";
        if (k == 0) p->smooth = sigma(), p->title = "smoothed " + p->out->field_label("density");
        if (wall() && is_shown(p->out)) p->voids = pair;
    }
    name_panels(q);
}

// the files of the output shown were read again: with the same grids and voids what is shown stays
void MapPresets::ZoomPresets::again() {
    const auto same = [&](const std::shared_ptr<const ex::OutputSet>& o) { return o && o->root == x.current_->root; };
    if (on(kWalls) && same(of) && asked().file == table) {
        of = x.current_;
        x.voids_redraw();
        if (x.shown_) x.say_title(*x.shown_);
    } else if (on(kIntoWall) && same(of) && asked().file == table) {
        of = void_of = x.current_;
        x.grid_->refresh();
    } else if (on(kFold) && same(void_of) && x.voids_->shown_key() == void_key) {
        void_of = x.current_;
        x.grid_->refresh();
    } else {
        x.presets_->preset_place();
    }
}

std::optional<MarkLayer> MapPresets::ZoomPresets::marks(const SliceGeom& g) const {
    const tg::Wall* w = wall_on(g.axis, g.position, g.half);
    if (!w || g.compared) return std::nullopt;
    const auto lo = of->lo();
    const auto on = [&](const tg::Vec& p) {
        std::array<double, 2> f;
        for (size_t j = 0; j < 2; j++) f[j] = (p[size_t(g.rest[j])] + lo[size_t(g.rest[j])] - g.lo[j]) / (g.hi[j] - g.lo[j]);
        return QPointF(f[0], 1 - f[1]);
    };
    const QColor ink("#222222");
    MarkLayer m;
    m.lines.push_back({ink, 1.2, true, false, {QLineF(on(w->from), on(w->at)), QLineF(on(w->at), on(w->to))}});
    m.dots.push_back({ink, 6, 'o', {on(w->from), on(w->to)}});
    m.dots.push_back({QColor("#c2185b"), 17, 'x', {on(w->at)}});
    return m;
}

std::optional<VoidLayer> MapPresets::wall_voids(const SliceGeom& g, bool light) const {
    const auto& z = *zoom_presets_;
    if (!z.pair || g.compared || !z.wall_on(g.axis, g.position, g.half)) return std::nullopt;
    VoidLayer v = voids_on(*z.pair, g, light).layer;
    v.marks.clear();                             // (the wall's own marks show the centres)
    return v;
}

QWidget* MapPresets::wall_row() {
    auto& z = *zoom_presets_;
    z.row = new QWidget;
    auto* h = new WrapRow;
    h->setContentsMargins(0, 0, 0, 0);
    z.row->setLayout(h);
    z.previous = new QPushButton("Previous"), z.next = new QPushButton("Next");
    z.count = new QLabel;
    h->addWidget(z.previous);
    h->addWidget(z.next);
    h->addWidget(z.count);
    QObject::connect(z.previous, &QPushButton::clicked, &c_, [&z] { if (z.wall() && z.at > 0) z.go(z.at - 1); });
    QObject::connect(z.next, &QPushButton::clicked, &c_, [&z] { if (z.wall() && z.at + 1 < z.walls.size()) z.go(z.at + 1); });
    z.row->setVisible(false);
    return z.row;
}

QWidget* MapPresets::wall_widget(const std::string& name) const {
    const auto& z = *zoom_presets_;
    return name == "wall_previous" ? z.previous : name == "wall_next" ? z.next : name == "wall_count" ? static_cast<QWidget*>(z.count) : nullptr;
}

std::string MapPresets::wall_title(int axis, double position, double half) const {
    const tg::Wall* w = zoom_presets_->wall_on(axis, position, half);
    return w ? " · wall: " + number("%.3g", w->ratio) + " × centre, smoothed " + number("%.2g", zoom_presets_->sigma()) + " Mpc" : "";
}

std::string MapPresets::wall_title(const MapResult& r) const {
    return wall_title(r.req.axis, slice_centre(r), 0.5 * double(slab_cells(r)) * r.req.out->cell(r.req.axis, slab_grid(r)));
}

std::string MapPresets::wall_line() const {
    const tg::Wall* w = zoom_presets_->wall();
    return w && w->angle > kOutOfSlice ? "line of centres " + number("%.0f", w->angle) + "° out of the slice" : "";
}

// ---- the fold in a void
// the void chosen, else the largest ones that leave some of the box around them and do not lie across its edge: the first
// with a folded wall inside is shown
std::vector<int64_t> MapPresets::ZoomPresets::voids_of(const ex::VoidCatalogue& c) const {
    if (const auto row = x.voids_->picked_row()) return {*row};
    std::vector<int64_t> good;
    for (size_t k = 0; k < c.size(); k++) {
        const double r = reach(c, int64_t(k));
        if (!(r > 0) || r > c.box / 6 || k >= c.shown.size() || !c.shown[k] || (have.shapes && !have.shapes->has(int64_t(k)))) continue;
        bool inside = true;
        for (size_t a = 0; a < 3; a++) {
            const double p = c.centres[k][a] - (a < c.lo.size() ? c.lo[a] : 0);
            inside = inside && p > r && p < c.box - r;
        }
        if (inside) good.push_back(int64_t(k));
    }
    std::stable_sort(good.begin(), good.end(), [&](int64_t a, int64_t b) { return reach(c, a) > reach(c, b); });
    if (good.size() > 12) good.resize(12);
    if (const auto row = good.empty() ? x.presets_->preset_void() : std::nullopt) good.push_back(*row);
    return good;
}

ViewPreset::Placed MapPresets::ZoomPresets::place_fold() {
    if (x.steps_->picture() != Picture::nested) return {"", true};           // (when the nested zoom is back)
    const auto cat = x.voids_->shown_catalogue();
    have = x.voids_->own_shapes();
    if (!have.shapes && !have.coming.empty()) {
        say(sentence(have.coming) + "…");
        return {have.coming, true};
    }
    const auto rows = cat ? voids_of(*cat) : std::vector<int64_t>();
    if (rows.empty()) return "no voids here";
    if (!(reach(*cat, rows[0]) > 0)) return "void " + std::to_string(rows[0]) + " has no size";
    for (const int64_t row : rows) {
        const std::string key = x.voids_->shown_key() + "|" + std::to_string(row);
        const auto it = std::find_if(found.begin(), found.end(), [&](const Found& f) { return f.key == key; });
        if (it == found.end()) {
            find(key, cat->centres[size_t(row)], reach(*cat, row));
            const std::string what = "finding the walls inside void " + std::to_string(row);
            say(sentence(what) + "…");
            return {what, true};
        }
        if (it->why.empty() && !it->fold) continue;
        say();
        if (it->fold) show_fold(&*it->fold, *cat, row);
        return it->why;
    }
    say();
    show_fold(nullptr, *cat, rows[0]);
    return "no folded wall inside void " + std::to_string(rows[0]);
}

void MapPresets::ZoomPresets::find(const std::string& key, const std::array<double, 3>& centre, double radius) {
    if (!finding.empty()) {                      // (one at a time: the one going ends early, and this one is asked for again)
        if (finding != key) stop = true;
        return;
    }
    if (thread.joinable()) thread.join();
    stop = false;
    finding = key;
    const auto out = x.current_;
    const auto lo = out->lo();
    const tg::Vec at{centre[0] - lo[0], centre[1] - lo[1], centre[2] - lo[2]};
    const int64_t particles = out->run ? out->run->particles : 0;
    const double spacing = particles > 0 ? out->length()[0] / double(particles) : out->cell(0);
    thread = std::thread([this, out, at, radius, spacing, key] {
        Found f{key, std::nullopt, ""};
        try {
            f.fold = tg::find_fold(out, at, radius, spacing, stop);
        } catch (const std::exception& e) {
            f.why = e.what();
        }
        QMetaObject::invokeMethod(&x, [this, f] {
            finding.clear();
            if (!stop) found.push_front(f);
            if (found.size() > 64) found.pop_back();
            if (on(kFold) && x.presets_->preset_on_->waiting) x.presets_->preset_place();
        }, Qt::QueuedConnection);
    });
}

// the four panels: the whole slice, the void, the wall inside it, the fold at its edge ('fold' null: the void alone)
void MapPresets::ZoomPresets::show_fold(const tg::Fold* fold, const ex::VoidCatalogue& c, int64_t row) {
    void_shown = x.presets_->void_shown_ = row;
    void_of = x.current_, void_key = x.voids_->shown_key();
    std::vector<ex::Square> at;
    if (fold) {
        slice(fold->axis, fold->index);
        at.assign(fold->squares.begin(), fold->squares.end());
    } else {
        at = {around(c.centres[size_t(row)], 1.5 * reach(c, row))};
    }
    nest(at, {"density", "density", "streams", "density"}, {"box", "void " + std::to_string(row), "wall", "fold"});
    if (fold && x.zoom_->kind() == "point" && x.server_->at_hand(*x.current_)) x.grid_->zoom_evaluate();
}

// the slice through a place, along the axis of the slices shown, and the square of it about that ('half': Mpc)
ex::Square MapPresets::ZoomPresets::around(const std::array<double, 3>& place, double half) {
    const int a = x.axis_->currentIndex();
    const auto lo = x.current_->lo(), len = x.current_->length();
    const auto at = [&](int k) { const double f = (place[size_t(k)] - lo[size_t(k)]) / len[size_t(k)]; return f - std::floor(f); };
    slice(a, std::clamp<int64_t>(int64_t(std::floor(at(a) * double(x.current_->n))), 0, x.current_->n - 1));
    const auto rest = ex::rest_axes(a);
    const double u = at(rest[0]), v = at(rest[1]), h = half / len[size_t(rest[0])];
    return ex::zoom_square(u - h, u + h, v - h, v + h);
}

void MapPresets::ZoomPresets::nest(const std::vector<ex::Square>& at, const std::vector<const char*>& fields, std::vector<std::string> as) {
    GridPanel::NestedLook look = x.grid_->nested_look();
    look.layout = fields.size() > 3 ? "2x2" : fields.size() == 3 ? "1x3" : "1x2";
    look.squares.clear();
    const ex::Square* outer = &ex::kZoomFull;
    for (size_t k = 0; k < at.size(); k++) {
        const ex::Square &p = *outer, &s = at[k];
        const double w = p[1] - p[0], h = p[3] - p[2];
        look.squares[int(k) + 1] = {(s[0] - p[0]) / w, (s[1] - p[0]) / w, (s[2] - p[2]) / h, (s[3] - p[2]) / h};
        outer = &s;
    }
    look.axis = x.axis_->currentIndex();
    squares = look.squares, names = std::move(as);
    for (size_t k = 0; k < fields.size(); k++) look.rows[int(k)] = {x.current_->root, fields[k], ex::components(fields[k], 1).front()};
    x.grid_->set_nested(look);
}

void MapPresets::ZoomPresets::name_panels(GridRequest& q) const {
    const bool moved = x.axis_->currentIndex() != axis || x.index_->value() != index;
    for (size_t k = 0; k < std::min(names.size(), q.panels.size()); k++) {
        const auto s = squares.find(int(k));
        if (!void_of || (k > 0 && (moved || s == squares.end() || q.zoom->rel.at(k) != s->second))) break;
        if (q.panels[k]) q.panels[k]->name = names[k];
    }
}

// the streams in their own colours; the void's own shape on the first two panels, over the density it was found in
void MapPresets::ZoomPresets::dress(GridRequest& q) const {
    if (!q.zoom) return;                         // (the figure grid)
    for (size_t k = 0; k < q.panels.size(); k++) {
        auto& p = q.panels[k];
        if (!p) continue;
        if (p->field == "streams") p->streams_look(), p->clip = 0;
        p->voids = nullptr;
        if (k > 1 || p->field != "density") continue;
        p->smooth = x.voids_->sigma(), p->lines = k == 1, p->cmap = "gray_r";         // (too many lines for a small picture of the box)
        if (void_shown && is_shown(p->out) && x.voids_->shown_key() == void_key) p->ground = have.shapes, p->voids = x.voids_->one_look(*void_shown);
    }
    name_panels(q);
}

// a click on the box or the void of the nested zoom: the void there; without their shapes the smallest whose circle holds
// the place
bool MapPresets::fold_click(double x, double y) {
    const auto cat = c_.voids_->shown_catalogue();
    const auto place = c_.grid_->zoom_on() ? c_.grid_->place_at(x, y) : std::nullopt;
    if (!preset_on_ || !(preset_on_->id == kFold || preset_on_->id == kInto) || !cat || !place || place->first > 1 || !c_.current_) return false;
    const int axis = c_.panels_axis();
    const auto rest = ex::rest_axes(axis);
    std::array<double, 3> at{};
    at[size_t(axis)] = c_.current_->lo()[size_t(axis)] + (c_.index_->value() + 0.5) * c_.current_->cell(axis);
    at[size_t(rest[0])] = place->second[0], at[size_t(rest[1])] = place->second[1];
    std::optional<int64_t> best;
    const auto& own = zoom_presets_->have.shapes;
    if (const int64_t k = own ? ex::shapes::at(*own, at) : -1; k >= 0) best = k;
    for (size_t k = 0; !own && k < cat->size(); k++) {
        if (k >= cat->shown.size() || !cat->shown[k]) continue;
        double d2 = 0;
        for (size_t a = 0; a < 3; a++) d2 += std::pow(std::remainder(at[a] - cat->centres[k][a], cat->box), 2);
        if (d2 < cat->r_v[k] * cat->r_v[k] && (!best || cat->r_v[k] < cat->r_v[size_t(*best)])) best = int64_t(k);
    }
    if (best) c_.voids_->pick_row(*best);
    return best.has_value();
}

void MapPresets::zooms_again() { zoom_presets_->again(); }

// the nested zoom before the preset that has it now
void MapPresets::zooms_along(const std::shared_ptr<const ex::OutputSet>& from, const std::array<std::string, 2>& was) {
    if (auto& b = zoom_presets_->before; b && b->nested) c_.grid_->go_along(*b->nested, {from, c_.current_, was, preset_on_->shown}, preset_on_->led);
}

void MapPresets::zooms_turned() {
    if (auto& b = zoom_presets_->before; b && b->nested) b->nested->squares.clear();
}

void MapPresets::zooms_before() { zoom_presets_->opening = c_.grid_->nested_look(); }

void MapPresets::zooms_wait(bool searching) { zoom_presets_->say(searching ? "Finding the voids…" : ""); }

bool MapPresets::folds_busy() const { return !zoom_presets_->finding.empty(); }

json::value MapPresets::zoom_presets_dump() const {
    const auto& z = *zoom_presets_;
    json::object d{{"line", z.row->isHidden() ? "" : ss(z.count->text())}};
    const auto vec = [](const auto& v) {
        json::array a;
        for (double e : v) a.push_back(e);
        return a;
    };
    if (const tg::Wall* w = z.wall())
        d["wall"] = json::object{{"at", z.at}, {"of", z.walls.size()}, {"row", w->row}, {"other", w->other}, {"from", vec(w->from)},
                                 {"wall", vec(w->at)}, {"to", vec(w->to)}, {"ratio", w->ratio}, {"apart", w->apart}, {"axis", w->axis},
                                 {"angle", w->angle}, {"table", z.table}};
    if (preset_on_ && preset_on_->id == kFold && z.void_shown) {
        json::object f{{"void", *z.void_shown}};
        for (const auto& e : z.found)
            if (e.fold && e.key == c_.voids_->shown_key() + "|" + std::to_string(*z.void_shown)) {
                f["axis"] = e.fold->axis, f["index"] = e.fold->index, f["cells"] = e.fold->cells;
                f["wall"] = vec(e.fold->wall), f["edge"] = vec(e.fold->edge);
                f["squares"] = json::array{vec(e.fold->squares[0]), vec(e.fold->squares[1]), vec(e.fold->squares[2])};
            }
        d["fold"] = f;
    }
    return d;
}

void MapPresets::add_zoom_presets(std::vector<ViewPreset>& to) {
    zoom_presets_ = std::make_shared<ZoomPresets>(c_);
    ZoomPresets* z = zoom_presets_.get();
    c_.mark_sources_["wall between voids"] = [z](const SliceGeom& g) { return z->marks(g); };

    ViewPreset p;
    p.id = kWalls, p.name = "Lowest wall between voids", p.menu = "zoom", p.follows = p.ground = true;
    p.needs = {"density"};
    p.why = [this] { return box_why(*c_.current_); };
    p.settings = [this, z] {
        z->take_before(false);
        z->forget_walls();
        c_.tables_->again();
        return void_ground(c_.voids_->sigma());
    };
    p.place = [z] { return z->place_wall(); };
    p.leave = [this, z] {
        z->forget_walls();
        z->say();
        z->put_back();
        if (c_.shown_ && c_.steps_->picture() == Picture::map) c_.say_title(*c_.shown_);
    };
    to.push_back(p);

    p = ViewPreset();
    p.id = kIntoWall, p.name = "Into the lowest wall", p.menu = "zoom", p.view = Picture::nested, p.follows = true;
    p.needs = {"density"};
    p.why = [this] { return box_why(*c_.current_); };
    p.settings = [this, z] {
        z->take_before(true);
        z->forget_walls();
        z->void_of.reset();
        c_.tables_->again();
        c_.grid_->dress = [z](GridRequest& q) { z->dress_wall(q); };
        return z->zoomed("magma");
    };
    p.place = [z] { return z->place_wall(); };
    p.leave = [this, z] {
        z->forget_walls();
        c_.grid_->dress = nullptr;
        z->say();
        z->put_back();
        c_.grid_->refresh();
    };
    to.push_back(p);

    add_close_ups(to);
    p = ViewPreset();
    p.id = kFold, p.name = "Box, void, wall, fold", p.menu = "zoom", p.view = Picture::nested, p.voids = p.one_void = p.follows = true;
    p.needs = {"density", "streams"};
    p.why = [this] {
        const std::string why = box_why(*c_.current_);
        return !why.empty() ? why : c_.current_->has("streams") ? "" : "needs PS-DTFE's streams";
    };
    p.settings = [this, z] {
        z->take_before(true);
        z->void_of.reset(), z->void_shown.reset(), z->have = {};
        c_.grid_->dress = [z](GridRequest& q) { z->dress(q); };
        json::object s{{"hires", 0}, {"compare", 0}, {"field", "density"}, {"~cmap", "magma"},
                       {"~log", true}, {"~range_mode", "slice"}, {"~clip", 0.2}, {"voids", true}, {"~thickness", 1}, {"~smooth", 0.0}};
        if (c_.server_->why_not(*c_.current_).empty()) s["~zoom_kind_point"] = true;
        if (c_.zoom_->res() > kPanelSide) s["~zoom_res"] = kPanelSide;
        return s;
    };
    p.place = [z] { return z->place_fold(); };
    p.leave = [this, z] {
        z->stop = true;                          // (a search going ends by itself)
        z->have = {};
        c_.grid_->dress = nullptr;
        z->say();
        z->put_back();
        c_.grid_->refresh();
    };
    to.push_back(p);
}

}  // namespace lamina::app
