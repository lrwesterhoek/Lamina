// Explore's presets for pages of the figure grid about the shapes of voids (explore_presets_ui.h): one void cut across each
// axis, the largest voids beside each other on one scale, the voids of a slice at four smoothings, and the smoothed density
// they were found in beside the full one.
#include "explore_presets_ui.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <QSpinBox>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/void_shapes.h"
#include "../analysis/voids/void_tables.h"
#include "explore_grid_ui.h"
#include "explore_preset_places.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "text.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;
namespace sh = lamina::explore::shapes;
using namespace places;

namespace {

constexpr size_t kSide = 6;                      // the voids beside each other
constexpr std::array<double, 4> kWider{1, 1.5, 2, 3};          // the smoothings, over the voids' own
constexpr double kAbout = 0.85;                  // of twice a void's radius: half a window's side

// a void's size: its own shape's, else its catalogue's
double size_of(const VoidLook& v, int64_t k) {
    const double r = v.radius[size_t(k)];
    return r > 0 ? r : ex::presets::void_radius(*v.cat, k);
}

std::shared_ptr<const VoidLook> with_chosen(const std::shared_ptr<const VoidLook>& of, std::optional<int64_t> row) {
    if (!of || of->chosen == row) return of;
    auto v = std::make_shared<VoidLook>(*of);
    v->chosen = row;
    if (row && std::find(v->rows.begin(), v->rows.end(), *row) == v->rows.end()) v->rows.push_back(*row);
    return v;
}

std::string depth_of(const ex::VoidCatalogue& c, int64_t k) { return ex::depth_text(c.delta[size_t(k)]); }

}  // namespace

void MapPresets::add_void_pages(std::vector<ViewPreset>& to) {
    const auto page = [this](const char* id, const char* name) {
        ViewPreset p;
        p.id = id, p.name = name, p.menu = "grid", p.view = Picture::grid, p.voids = p.ground = true;
        p.needs = {"density"};
        p.why = [this] { return page_why(); };
        p.leave = [this] { c_.grid_->undress(); };
        return p;
    };
    const auto density = [this](size_t n) {
        return panel_rows(std::vector<std::array<std::string, 3>>(n, {c_.current_->root, "density", "value"}));
    };
    const auto settings = [this, density](size_t n, const char* layout, bool merge) {
        return joined(joined(void_ground(c_.voids_->sigma()), voids_drawn("shape", "none", "none")),
                      {{"~index", c_.grid_index()}, {"~grid_range_field", true}, {"~grid_merge", merge}, {"grid_layout", layout}, {"grid_rows", density(n)}});
    };
    // the voids as the menus have them, once their shapes are there ('coming': they are not yet)
    const auto drawn = [this](bool& coming) {
        const auto look = c_.voids_->look();
        coming = look && look->coming;
        return look;
    };
    // a panel of the density that the voids were found in (a slab, or another smoothing: from the grid itself), else as it is
    const auto smoothed = [](const GridRequest& q, GridPanelSpec& p, const std::shared_ptr<const sh::Shapes>& s) {
        if (s && p.thickness <= 1 && std::fabs(q.smoothing(p) - s->sigma) < 0.006) p.ground = s;
    };
    const auto full = [](GridPanelSpec& p) { p.smooth = 0, p.lines = false; };

    // ---- one void cut across each axis: smoothed as it was found, and the full density
    ViewPreset sides = page("void_three_sides", "One void from three sides");
    sides.one_void = true;
    sides.settings = [settings] { return settings(6, "2x3", false); };
    sides.place = [=, this]() -> ViewPreset::Placed {
        const auto cat = c_.voids_->shown_catalogue();
        auto row = page_void(*cat);
        if (!row) row = preset_void();
        if (!row) return "no voids here";
        preset_page("2x3", density(6));
        bool coming = false;
        const auto look = with_chosen(drawn(coming), row);
        const V3 centre = inside(*c_.current_, cat->centres[size_t(*row)]);
        const double radius = look ? size_of(*look, *row) : ex::presets::void_radius(*cat, *row);
        page_about(centre, radius, row);
        const int axis = c_.panels_axis();
        const double half = window_half(*c_.current_, kAbout * radius);
        const std::string title = of_output(*c_.current_) + "void " + std::to_string(*row) + " · R " + fmt("%.1f", radius) + " Mpc · " + depth_of(*cat, *row);
        const std::string stem = "one-void-three-sides-at-" + fmt("%.1f-%.1f-%.1fMpc", centre[0], centre[1], centre[2]);
        c_.grid_->dress = [=, this](GridRequest& q) {
            if (q.zoom || q.panels.size() != 6) return;
            const bool again = page_turned(axis, q), ticked = voids_ticked();
            for (size_t i = 0; i < 6; i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                const int across = int(i % 3);
                V3 c = centre;
                if (!again && across == q.axis) c[size_t(across)] = q.position;       // (the slice moved by hand: that one)
                p->hires.reset(), p->place = GridPlace{c, half, {0, 0, 0}, across};
                const auto rest = ex::rest_axes(across);
                p->title = std::string(1, "xyz"[rest[0]]) + "–" + std::string(1, "xyz"[rest[1]]) + (i < 3 && q.smooth_mpc > 0 ? " plane, smoothed" : " plane, full density");
                p->voids = ticked ? look : nullptr;
                if (i < 3 && look) smoothed(q, *p, look->shapes);
                if (i >= 3) full(*p);
            }
            q.part.reset(), q.at.reset();
            q.title = title, q.stem = stem;
        };
        c_.grid_->refresh();
        return {"", coming};
    };
    to.push_back(std::move(sides));

    // ---- the largest voids, each about its centre, all to one scale
    ViewPreset largest = page("largest_voids", "Largest voids");
    largest.settings = [settings] { return settings(kSide, "2x3", true); };
    largest.place = [=, this]() -> ViewPreset::Placed {
        const auto cat = c_.voids_->shown_catalogue();
        bool coming = false;
        const auto look = drawn(coming);
        std::vector<int64_t> rows;
        if (look) {
            rows = look->rows;
            std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) { return size_of(*look, a) > size_of(*look, b); });
            if (rows.size() > kSide) rows.resize(kSide);
        }
        if (rows.empty()) return "no voids here";
        const std::string layout = rows.size() > 4 ? "2x3" : rows.size() == 4 ? "2x2" : rows.size() == 3 ? "1x3" : "1x2";
        preset_page(layout, density(rows.size()));
        const double half = window_half(*c_.current_, kAbout * size_of(*look, rows[0]));
        const std::string title = of_output(*c_.current_);
        c_.grid_->dress = [=, this](GridRequest& q) {
            if (q.zoom || q.panels.size() < rows.size()) return;
            const bool ticked = voids_ticked();
            for (size_t i = 0; i < rows.size(); i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                p->hires.reset(), p->place = GridPlace{inside(*p->out, cat->centres[size_t(rows[i])]), half, {0, 0, 0}, q.axis};
                p->title = "void " + std::to_string(rows[i]) + "\nR " + fmt("%.1f", size_of(*look, rows[i])) + " Mpc · " + depth_of(*cat, rows[i]);
                p->voids = ticked ? with_chosen(look, rows[i]) : nullptr;
                smoothed(q, *p, look->shapes);
            }
            q.part.reset(), q.at.reset();
            q.title = title + "across " + std::string(1, "xyz"[q.axis]), q.stem = "largest-voids";
        };
        c_.grid_->refresh();
        return {"", coming};
    };
    to.push_back(std::move(largest));

    // ---- the voids of the slice at four smoothings
    ViewPreset smoothings = page("void_smoothings", "Voids at four smoothings");
    smoothings.why = [this]() -> std::string {
        const std::string why = page_why();
        return !why.empty() || c_.current_->wraps() ? why : "needs a whole periodic box";
    };
    smoothings.leave = [this] {
        c_.voids_->basins().forget_but([](const std::string& key) { return !key.starts_with("each|"); });
        c_.grid_->undress();
    };
    smoothings.settings = [settings] { return settings(kWider.size(), "2x2", true); };
    smoothings.place = [=, this]() -> ViewPreset::Placed {
        preset_page("2x2", density(kWider.size()));
        const double sigma = c_.voids_->sigma();
        std::string coming, why;
        std::vector<VoidBasins::Have> have;
        for (const double w : kWider) {
            const double s = w * sigma;
            have.push_back(c_.voids_->basins().of(table_key(*c_.current_, s), c_.current_, s, nullptr, false, table_cells(*c_.current_, s)));
            if (!have.back().shapes && !have.back().coming.empty()) coming = have.back().coming;
            else if (!have.back().shapes) why = have.back().why;
        }
        std::vector<std::shared_ptr<const VoidLook>> looks;
        for (const auto& h : have) looks.push_back(h.shapes ? table_voids(*c_.current_, h.shapes) : nullptr);
        c_.grid_->dress = [=, this, title = of_output(*c_.current_)](GridRequest& q) {
            if (q.zoom || q.panels.size() != kWider.size()) return;
            const bool ticked = voids_ticked();
            for (size_t i = 0; i < kWider.size(); i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                p->hires.reset(), p->lines = false;
                const std::string much = short_number(kWider[i] * sigma) + " Mpc";
                p->voids = ticked ? looks[i] : nullptr;
                if (!looks[i] && !have[i].coming.empty()) {          // (as the first is: its own is not smoothed for these minutes)
                    p->title = much + " · " + have[i].coming;
                    continue;
                }
                p->title = "smoothed " + much + (looks[i] ? " · " + std::to_string(looks[i]->rows.size()) + " voids" : "");
                p->smooth = kWider[i] * sigma;
                smoothed(q, *p, have[i].shapes);
            }
            q.title = title + q.position_text, q.stem = "void-smoothings";
        };
        c_.grid_->refresh();
        return {coming.empty() ? why : coming, !coming.empty()};
    };
    to.push_back(std::move(smoothings));

    // ---- the density the voids were found in, and as it is
    ViewPreset both = page("smoothed_and_full", "Smoothed and full density");
    both.one_void = both.whole = true;
    both.settings = [settings] { return settings(2, "1x2", true); };
    both.place = [=, this]() -> ViewPreset::Placed {
        const auto cat = c_.voids_->shown_catalogue();
        preset_page("1x2", density(2));
        const OneVoid is = one_void();
        bool coming = false;
        const auto look = with_chosen(drawn(coming), is.row);
        std::optional<GridPlace> about;
        std::string whose;
        if (is.row) {
            const V3 centre = inside(*c_.current_, cat->centres[size_t(*is.row)]);
            const double radius = look ? size_of(*look, *is.row) : ex::presets::void_radius(*cat, *is.row);
            about = GridPlace{centre, window_half(*c_.current_, kAbout * radius), {0, 0, 0}};
            whose = "void " + std::to_string(*is.row) + " · ";
            if (is.asked) c_.set_value(c_.index_, cell_of(*c_.current_, size_t(c_.panels_axis()), centre[size_t(c_.panels_axis())]));
        }
        c_.grid_->dress = [=, this, title = of_output(*c_.current_) + whose](GridRequest& q) {
            if (q.zoom || q.panels.size() != 2) return;
            const bool ticked = voids_ticked();
            for (size_t i = 0; i < 2; i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                p->hires.reset();
                p->title = i || !(q.smooth_mpc > 0) ? "full density" : "smoothed " + short_number(q.smooth_mpc) + " Mpc";
                p->voids = ticked ? look : nullptr;
                if (i) full(*p);
                else if (look) smoothed(q, *p, look->shapes);
                if (!about) continue;
                p->place = about;
                p->place->centre[size_t(q.axis)] = q.position;
            }
            if (about) q.part.reset(), q.at.reset();
            q.title = title + q.position_text, q.stem = "smoothed-and-full-density";
        };
        c_.grid_->refresh();
        return {"", coming};
    };
    to.push_back(std::move(both));
}

}  // namespace lamina::app
