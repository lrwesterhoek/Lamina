// Explore's presets that go up close (explore_preset_zooms.h): one void on the map at full detail, and the nested zooms from
// the whole slice into the middle of a void and into the core of a cluster.
#include "explore_preset_zooms.h"

#include "../analysis/base/util.h"
#include "../analysis/explore/explore_voids.h"
#include "explore_map.h"
#include "explore_map_titles.h"
#include "explore_rows.h"
#include "explore_server_ui.h"

namespace lamina::app {

namespace {
constexpr double kAround = 1.7, kMiddle = 0.45;            // of a void's own radius: half the side of its picture, and of its middle's
constexpr double kNear[3] = {6, 1.8, 0.45};                // of a cluster's R200c: half the sides of its three squares
constexpr double kLeastCells = 6;                          // ... of the grid at least in the last ones, unless they are evaluated
}  // namespace

// what the zooms start from: the density as it is, over the whole range, its values made from the particles where they can be
json::object MapPresets::ZoomPresets::zoomed(const char* cmap, int side) const {
    json::object s{{"hires", 0}, {"compare", 0}, {"field", "density"}, {"~cmap", cmap}, {"~log", true}, {"~range_mode", "slice"}, {"~clip", 0.2},
                   {"~thickness", 1}, {"~smooth", 0.0}};
    if (x.server_->why_not(*x.current_).empty()) s["~zoom_kind_point"] = true;
    if (x.zoom_->res() > side) s["~zoom_res"] = side;
    return s;
}

// the void the preset is about: the one chosen, else the one it was about before, else the largest that lies whole inside
// the box. 'coming': their shapes are on their way
std::optional<int64_t> MapPresets::ZoomPresets::void_at(const ex::VoidCatalogue& c) {
    have = x.voids_->own_shapes();
    coming = !have.shapes ? have.coming : "";
    say(coming.empty() ? "" : sentence(coming) + "…");
    if (!coming.empty()) return std::nullopt;
    if (const auto row = x.presets_->page_void(c)) return row;
    const auto rows = voids_of(c);
    return rows.empty() ? std::nullopt : std::optional(rows[0]);
}

ViewPreset::Placed MapPresets::ZoomPresets::place_close() {
    if (x.steps_->picture() != Picture::map) return {"", true};              // (when the map is back)
    const auto cat = x.voids_->shown_catalogue();
    const auto row = void_at(*cat);
    if (!coming.empty()) return {coming, true};
    if (!row) return "no voids here";
    const double r = reach(*cat, *row) / kPast;
    if (!(r > 0)) return "void " + std::to_string(*row) + " has no size";
    const std::string key = x.voids_->shown_key() + "|" + std::to_string(*row) + "|" + std::to_string(x.axis_->currentIndex());
    const std::array<double, 3>& centre = cat->centres[size_t(*row)];
    if (key != near) {
        near = key, values = x.zoom_->kind() == "point" && x.server_->at_hand(*x.current_);
        void_shown = x.presets_->void_shown_ = row;
        x.presets_->preset_on_->set["void"] = json::object{{"at", json::array{centre[0], centre[1], centre[2]}}, {"radius", r}};
        if (x.voids_->picked_row() != row) x.voids_->pick_row(*row);
        if (x.zoom_->running() && !x.zoom_->carrying()) x.zoom_->cancel();
        const ex::Square q = around(centre, kAround * r);
        x.steps_->drop_kept_zoom();
        x.zoom_->set_at(0);
        x.zoom_->add_step({q[0], 1 - q[3], q[1], 1 - q[2]}, nullptr);
        known.insert(x.zoom_->step()->id);
        x.steps_->show_step();
        x.voids_redraw();
    }
    if (!values) return "";
    if (!x.shown_ || x.shown_->req.out != x.current_ || x.shown_->req.axis != axis || x.shown_->req.index != index) {
        x.presets_->place_when_drawn_ = true;    // (its values are made for the slice drawn)
        return {"", true};
    }
    values = false;
    if (x.zoom_->step() && known.count(x.zoom_->step()->id)) x.steps_->evaluate();
    return "";
}

ViewPreset::Placed MapPresets::ZoomPresets::place_into() {
    if (x.steps_->picture() != Picture::nested) return {"", true};           // (when the nested zoom is back)
    const auto cat = x.voids_->shown_catalogue();
    const auto row = void_at(*cat);
    if (!coming.empty()) return {coming, true};
    if (!row) return "no voids here";
    const double r = reach(*cat, *row) / kPast;
    if (!(r > 0)) return "void " + std::to_string(*row) + " has no size";
    const std::string key = x.voids_->shown_key() + "|" + std::to_string(*row) + "|" + std::to_string(x.axis_->currentIndex());
    void_of = x.current_, void_key = x.voids_->shown_key();
    if (key == near) {
        x.grid_->refresh();
        return "";
    }
    near = key, void_shown = x.presets_->void_shown_ = row;
    const std::array<double, 3>& centre = cat->centres[size_t(*row)];
    x.presets_->preset_on_->set["void"] = json::object{{"at", json::array{centre[0], centre[1], centre[2]}}, {"radius", r}};
    nest({around(centre, kAround * r), around(centre, kMiddle * r)}, {"density", "density", "density"}, {"box", "void " + std::to_string(*row), "its middle"});
    if (x.zoom_->kind() == "point" && x.server_->at_hand(*x.current_)) x.grid_->zoom_evaluate();
    return "";
}

// the box as the voids were found in it; the void at full detail; its middle in colours of its own
void MapPresets::ZoomPresets::dress_into(GridRequest& q) const {
    if (!q.zoom) return;
    for (size_t k = 0; k < std::min<size_t>(3, q.panels.size()); k++) {
        auto& p = q.panels[k];
        if (!p) continue;
        p->voids = nullptr, p->lines = false;
        if (p->field != "density") continue;
        if (k == 2) {
            p->key = "middle", p->cmap = "magma";
            continue;
        }
        p->cmap = "gray_r";
        if (!void_shown || !is_shown(p->out) || x.voids_->shown_key() != void_key) continue;
        p->voids = x.voids_->one_look(*void_shown);
        if (k == 0) p->smooth = x.voids_->sigma(), p->ground = have.shapes;
    }
    name_panels(q);
}

// ---- into a cluster
void MapPresets::ZoomPresets::list_clusters() {
    const bool there = on_cluster() && !clusters.list.empty() && x.current_ && clusters.root == x.current_->root;
    form->setRowVisible(cluster_box, there);
    if (!there) return;
    const QSignalBlocker quiet(cluster_box);
    cluster_box->clear();
    for (size_t k = 0; k < clusters.list.size(); k++) cluster_box->addItem(qs(ex::presets::cluster_line(clusters.list, k)));
    cluster_box->setCurrentIndex(int(cluster));
}

ViewPreset::Placed MapPresets::ZoomPresets::place_cluster() {
    if (x.steps_->picture() != Picture::nested) return {"", true};
    if (clusters.root != x.current_->root) {
        if (clusters.reading) clusters.reading->cancel = true;
        clusters = {x.current_->root, "", {}, std::make_shared<ex::vol::Progress>()}, cluster = 0;
        const auto got = std::make_shared<Clusters>(clusters);
        x.presets_->preset_read([got, out = x.current_] {
            try {
                got->list = ex::presets::clusters(out, got->reading.get());
            } catch (const std::exception& e) {
                got->error = e.what();
            }
        }, [this, got] {
            if (clusters.reading != got->reading) return;                 // (another output's since)
            clusters = *got, clusters.reading = nullptr;
            if (on_cluster() && x.presets_->preset_on_->waiting) x.presets_->preset_place();
        });
    }
    list_clusters();
    if (clusters.reading) {
        say("Finding the clusters…");
        return {"finding the clusters", true};
    }
    say();
    if (clusters.list.empty()) {
        const std::string why = clusters.error.empty() ? "no clusters here" : clusters.error;
        clusters = {};                           // (looked for again the next time)
        return why;
    }
    cluster = std::min(cluster, clusters.list.size() - 1);
    const bool sharp = x.zoom_->kind() == "point" && x.server_->at_hand(*x.current_);
    const std::string key = clusters.root + "|" + std::to_string(cluster) + "|" + std::to_string(x.axis_->currentIndex()) + (sharp ? "|sharp" : "");
    void_of = x.current_;
    if (key == near) {
        x.grid_->refresh();
        return "";
    }
    near = key;
    const auto& c = clusters.list[cluster];
    const double most = 0.45 * x.current_->length()[0];
    const bool streams = on(kStreams);
    std::vector<ex::Square> at;
    for (const double k : kNear)                 // (none of a few cells only, where the grid is all there is)
        if (streams && at.size() == 2) break;    // (its outskirts tell the most: the core is one mass of streams)
        else if (at.empty() || sharp || k * c.radius >= kLeastCells * x.current_->cell(0)) at.push_back(around(c.centre, std::min(k * c.radius, most)));
    const std::string its = "cluster " + std::to_string(cluster + 1);
    nest(at, std::vector<const char*>(at.size() + 1, streams ? "streams" : "density"), {"box", "around " + its, its, "its core"});
    if (sharp) x.grid_->zoom_evaluate();
    return "";
}

// (each square of the cluster in colours of its own: its core is a thousand times denser than what is around it)
void MapPresets::ZoomPresets::dress_cluster(GridRequest& q) const {
    if (!q.zoom) return;
    for (size_t k = 0; k < std::min<size_t>(4, q.panels.size()); k++) {
        auto& p = q.panels[k];
        if (!p) continue;
        p->voids = nullptr;
        if (p->field == "streams") p->cmap = "viridis", p->log = true, p->title = p->out->field_label("streams");
        if (k > 0) p->key = "square " + std::to_string(k);
    }
    name_panels(q);
}

void MapPresets::add_close_ups(std::vector<ViewPreset>& to) {
    ZoomPresets* z = zoom_presets_.get();

    ViewPreset p;
    p.id = kClose, p.name = "One void up close", p.menu = "zoom", p.voids = p.one_void = true;
    p.needs = {"density"};
    p.why = [this] { return box_why(*c_.current_); };
    p.settings = [z] {
        z->take_before(false);
        z->near.clear(), z->void_shown.reset(), z->have = {};
        return joined(joined(z->zoomed("gray_r"), voids_drawn("shape", "none", "none")), {{"~contours", false}});
    };
    p.place = [z] { return z->place_close(); };
    p.leave = [z] {
        z->near.clear(), z->have = {};
        z->say();
        z->put_back();
    };
    to.push_back(p);

    p = ViewPreset();
    p.id = kInto, p.name = "Into a void", p.menu = "zoom", p.view = Picture::nested, p.voids = p.one_void = true;
    p.needs = {"density"};
    p.why = [this] { return box_why(*c_.current_); };
    p.settings = [this, z] {
        z->take_before(true);
        z->near.clear(), z->void_of.reset(), z->void_shown.reset(), z->have = {};
        c_.grid_->dress = [z](GridRequest& q) { z->dress_into(q); };
        return joined(z->zoomed("magma"), {{"voids", true}});
    };
    p.place = [z] { return z->place_into(); };
    p.leave = [this, z] {
        z->near.clear(), z->have = {};
        c_.grid_->dress = nullptr;
        z->say();
        z->put_back();
        c_.grid_->refresh();
    };
    to.push_back(p);

    const auto cluster = [&](const char* id, const char* name, const char* field) {
        p = ViewPreset();
        p.id = id, p.name = name, p.menu = "zoom", p.view = Picture::nested, p.turns = true;
        p.needs = {field};
        const bool streams = p.needs[0] == "streams";
        p.why = [this, streams] {
            const std::string why = box_why(*c_.current_);
            return !why.empty() || !streams || c_.current_->has("streams") ? why : "needs PS-DTFE's streams";
        };
        p.settings = [this, z, streams] {
            z->take_before(true);
            z->near.clear(), z->void_of.reset();
            c_.grid_->dress = [z](GridRequest& q) { z->dress_cluster(q); };
            return z->zoomed("magma", streams ? kPanelSide : kCoreSide);
        };
        p.place = [z] { return z->place_cluster(); };
        p.leave = [this, z] {
            if (z->clusters.reading) z->clusters.reading->cancel = true, z->clusters = {};
            z->near.clear();
            c_.grid_->dress = nullptr;
            z->form->setRowVisible(z->cluster_box, false);
            z->say();
            z->put_back();
            c_.grid_->refresh();
        };
        to.push_back(p);
    };
    cluster(kCluster, "Into a cluster", "density");
    cluster(kStreams, "Streams in a cluster", "streams");
}

void MapPresets::add_cluster_menu(QFormLayout* form) {
    ZoomPresets* z = zoom_presets_.get();
    z->form = form, z->cluster_box = new QComboBox;
    QObject::connect(z->cluster_box, qOverload<int>(&QComboBox::activated), &c_, [this, z](int k) {
        z->cluster = size_t(std::max(k, 0));
        preset_place();
    });
    form->addRow("Cluster", z->cluster_box);
    form->setRowVisible(z->cluster_box, false);
}

QComboBox* MapPresets::zoom_cluster_box() const { return zoom_presets_->cluster_box; }

}  // namespace lamina::app
