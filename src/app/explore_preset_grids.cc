// Explore's presets for the figure grid (explore_presets_ui.h): one void at every redshift of its run, and one void in six
// fields. Every panel has a place of its own (GridPlace): about the void, where it is at that panel's redshift.
#include "explore_presets_ui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <utility>

#include <QCheckBox>
#include <QSpinBox>
#include <QTimer>

#include "../analysis/base/expansion.h"
#include "../analysis/explore/explore_flow.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/voids/void_tables.h"
#include "explore_grid_ui.h"
#include "explore_outputs.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace tb = lamina::explore::tables;
namespace json = boost::json;

namespace {

using V3 = std::array<double, 3>;
using Output = std::shared_ptr<const ex::OutputSet>;

// a number to two decimals, without the zeros at its end
std::string short_number(double x) {
    std::string s = fmt("%.2f", x);
    while (s.back() == '0') s.pop_back();
    if (s.back() == '.') s.pop_back();
    return s == "-0" ? "0" : s;
}
std::string at_redshift(const ex::OutputSet& o) { return save::at_redshift(o.redshift.value_or(0)); }
double scale_factor(const ex::OutputSet& o) { return 1 / (1 + o.redshift.value_or(0)); }

double from_to(double from, double to, double box, bool wraps) {       // (the shorter way)
    const double d = to - from;
    return wraps ? d - box * std::nearbyint(d / box) : d;
}
V3 inside(const ex::OutputSet& o, V3 p) {
    const auto lo = o.lo(), len = o.length();
    for (size_t a = 0; a < 3; a++)
        if (o.wraps()) p[a] -= len[a] * std::floor((p[a] - lo[a]) / len[a]);
    return p;
}
int64_t cell_of(const ex::OutputSet& o, size_t axis, double x) {
    return std::clamp<int64_t>(int64_t(std::floor((x - o.lo()[axis]) / o.cell(int(axis)))), 0, o.n - 1);
}
double cell_centre(const ex::OutputSet& o, size_t axis, double x) {
    return o.lo()[axis] + (double(cell_of(o, axis, x)) + 0.5) * o.cell(int(axis));
}
// half a window's side, twice a void's radius: a cell in its middle and whole cells about it, no wider than the box
double window_half(const ex::OutputSet& o, double radius) {
    const double cell = o.cell(0);
    const int64_t most = std::max<int64_t>(0, (o.n - 1) / 2), side = std::clamp<int64_t>(std::llround(2 * radius / cell), std::min<int64_t>(8, most), most);
    return (double(side) + 0.5) * cell;
}

// a void's outline on a panel: the sphere's cut
std::shared_ptr<const ex::VoidSet> outline(const ex::OutputSet& o, const V3& centre, double radius) {
    if (!(radius > 0) || !std::isfinite(radius)) return nullptr;
    auto v = std::make_shared<ex::VoidSet>();
    v->rows = {0}, v->centres = {centre}, v->r_v = {radius};
    v->box = o.length()[0], v->cell = o.cell(0), v->shape = "sphere", v->periodic = o.wraps();
    return v;
}

// the outputs that o's voids can be followed to, o first, in the order their table is asked for in
std::vector<Output> run_of(const std::vector<std::pair<std::string, std::shared_ptr<ex::OutputSet>>>& all, const Output& o) {
    std::vector<Output> listed;
    for (const auto& [_, x] : all) listed.push_back(x);
    return ex::needs::run_of(o, listed);
}
// some of a run's outputs, early to late: at most six (four of four or five: no empty panels), spread evenly in the scale
// factor, with the first of 'run' among them
std::vector<Output> through_time(std::vector<Output> run) {
    const Output shown = run.front();
    std::stable_sort(run.begin(), run.end(), [](const Output& a, const Output& b) { return scale_factor(*a) < scale_factor(*b); });
    const size_t n = run.size() >= 6 ? 6 : run.size() >= 4 ? 4 : run.size();
    std::vector<size_t> at;
    const auto nearest = [&](double a, const auto& may) {
        size_t best = run.size();
        for (size_t i = 0; i < run.size(); i++)
            if (may(i) && (best == run.size() || std::fabs(scale_factor(*run[i]) - a) < std::fabs(scale_factor(*run[best]) - a))) best = i;
        return best;
    };
    const auto taken = [&](size_t i) { return std::find(at.begin(), at.end(), i) != at.end(); };
    const double a0 = scale_factor(*run.front()), a1 = scale_factor(*run.back());
    for (size_t k = 0; k < n; k++) at.push_back(nearest(n > 1 ? a0 + (a1 - a0) * double(k) / double(n - 1) : a1, [&](size_t i) { return !taken(i); }));
    if (const size_t s = size_t(std::find(run.begin(), run.end(), shown) - run.begin()); !taken(s))
        *std::find(at.begin(), at.end(), nearest(scale_factor(*shown), [&](size_t i) { return taken(i) && i > 0 && i + 1 < run.size(); })) = s;
    std::sort(at.begin(), at.end());
    std::vector<Output> out;
    for (const size_t i : at) out.push_back(run[i]);
    return out;
}
// the outputs that the table is of: all of the run, as the 3D presets' (and the Grids tab's), or of a longer run the ones
// shown when that table is not there: hours of outputs that no panel shows
std::vector<Output> to_follow(const std::vector<Output>& run, double sigma) {
    if (run.size() <= 6) return run;
    std::vector<std::string> densities;
    for (const Output& o : run) densities.push_back(o->file("density")->path);
    if (tb::kept(tb::fates_file(densities, sigma, tb::kCells))) return run;
    std::vector<Output> some = through_time(run), out;
    std::copy_if(run.begin(), run.end(), std::back_inserter(out), [&](const Output& o) { return std::find(some.begin(), some.end(), o) != some.end(); });
    return out;
}
std::string layout_of(size_t panels) { return panels >= 5 ? "2x3" : panels == 4 ? "2x2" : panels == 3 ? "1x3" : "1x2"; }

json::array panel_rows(const std::vector<std::array<std::string, 3>>& rows) {
    json::array out;
    for (size_t i = 0; i < rows.size(); i++)
        out.push_back(json::object{{"row", int64_t(i)}, {"root", rows[i][0]}, {"field", rows[i][1]}, {"component", rows[i][2]}});
    return out;
}

// ------------------------------------------------------------------------------------------------- a void through time
// One of the table's voids at one of its outputs
struct There {
    V3 centre{};                       // Mpc, in the box: its own, or where its core is once it is no void of its own
    std::optional<V3> outlined;        // the void there and its radius (none: no void, or nowhere as empty as a fifth of the mean)
    double radius = std::numeric_limits<double>::quiet_NaN();
    std::string fate;                  // "merged", "collapsed" ('': it lives)
    bool lives = false;
};
There there(const tb::Fates& t, size_t v, size_t s, const V3& lo) {
    const tb::Fates::Later& l = t.at[s];
    There r;
    const auto in_box = [&](V3 p) {
        for (size_t a = 0; a < 3; a++) p[a] += lo[a];
        return p;
    };
    const bool gone = l.fate[v] == tb::Fate::collapsed, some = l.heir[v] >= 0 && size_t(l.heir[v]) < l.pos.size();
    r.lives = some && !gone && l.lives_in[v] == int64_t(v);
    // (only what came after can have become of it: before, two voids of now may have been one)
    const bool later = l.a > t.at[0].a * (1 + 1e-9);
    r.fate = !later ? "" : gone ? "collapsed" : l.fate[v] == tb::Fate::merged ? "merged" : "";
    r.centre = in_box(r.lives ? l.pos[size_t(l.heir[v])] : std::isfinite(l.core_pos[v][0]) ? l.core_pos[v] : t.pos[v]);
    if (some && !gone) r.outlined = in_box(l.pos[size_t(l.heir[v])]), r.radius = l.r08[size_t(l.heir[v])];
    return r;
}
// the basin that holds a place (Mpc from the box's corner), and how far its centre is
std::pair<size_t, double> basin_at(const tb::Fates& t, const V3& p) {
    size_t c = 0;
    for (size_t a = 0; a < 3; a++) c = c * size_t(t.cells.m) + size_t(std::clamp<int64_t>(int64_t(p[a] / t.box * double(t.cells.m)), 0, t.cells.m - 1));
    const size_t v = size_t(t.cells.label[c]);
    double d2 = 0;
    for (size_t a = 0; a < 3; a++) d2 += std::pow(from_to(p[a], t.pos[v][a], t.box, true), 2);
    return {v, std::sqrt(d2)};
}
double own_radius(const tb::Fates& t, size_t v) {
    const double r = t.at[0].r08[size_t(t.at[0].heir[v] >= 0 ? t.at[0].heir[v] : int64_t(v))];
    return std::isfinite(r) && r > 0 ? r : t.radius[v];
}

// the table a page waits for, read on a thread of its own
struct Reading {
    std::string file, error, making;           // (making: the one a helper process makes for the page)
    std::weak_ptr<const tb::Fates> table;      // (kept by void_tables.h, until a job needs the memory)
    bool going = false;
};

// --------------------------------------------------------------------------------------------- one void in six fields
// What the six panels need to know of the void and the snapshot
struct Scales {
    V3 motion{0, 0, 0};                // the void's own: the mean velocity of the cells within half its radius (km/s)
    double most = 0;                   // emptied_divergence (0: not known)
};
Scales scales_of(const Output& o, const V3& centre, double radius) {
    Scales s;
    s.most = emptied_divergence(*o).value_or(0);
    s.motion = ex::flow::frame_motion(o, {centre, std::max(0.5 * radius, 1.5 * o->cell(0))});
    return s;
}
// its six fields as this output has them ('': none), the name each goes by when it is missing
struct SixFields {
    std::array<std::string, 6> field;
    std::string missing;
};
SixFields six_fields(const ex::OutputSet& o) {
    SixFields s;
    const auto names = o.field_names();
    const auto has = [&](const std::string& f) { return std::find(names.begin(), names.end(), f) != names.end(); };
    constexpr std::array<const char*, 6> kField{"density", "streams", "velocity", "divergence", "shear", "vorticity"},
        kCalled{"the density", "PS-DTFE's streams", "the velocity", "the divergence", "the shear", "the vorticity"};
    for (size_t i = 0; i < 6; i++) {
        s.field[i] = has(kField[i]) ? kField[i] : i > 2 && has(std::string(kField[i]) + "_streams") ? std::string(kField[i]) + "_streams" : "";
        if (s.field[i].empty() && s.missing.empty()) s.missing = kCalled[i];
    }
    return s;
}
constexpr std::array<const char*, 6> kSixTitles{"Density ρ/ρ̄", "Stream count", "Velocity in the void's frame", "Divergence", "Shear", "Vorticity"};

}  // namespace

std::optional<double> emptied_divergence(const ex::OutputSet& o) {
    if (!o.redshift) return std::nullopt;
    const theory::Cosmo c = ex::cosmology(o).c;
    const double a = scale_factor(o), om = c.omega_m, ol = c.omega_l;
    const double growth = growth_gp(a, om, ol, c.de) / (a * a * expansion_e(a, om, ol, c.de) * growth_d(a, om, ol, c.de));
    return 1.5 * growth * a * ex::flow::hubble_rate(a, c);
}

void MapPresets::add_grid_presets(std::vector<ViewPreset>& to) {
    // why the output shown has no void to show
    const auto no_voids = [this]() -> std::string {
        const ex::OutputSet& o = *c_.current_;
        if (o.dim != 3) return "needs a 3D output";
        if (!o.box) return "needs the box's size";
        if (!o.has("density")) return "needs the density";
        return ex::voids_applicable(c_.current_.get());
    };
    // the void a page is about: the one clicked, else where this output has the one it showed last (nullopt: its own choice)
    const auto chosen = [this](const ex::VoidCatalogue& c) -> std::optional<int64_t> {
        if (const auto row = c_.voids_->picked_row()) return row;
        const json::value* v = preset_on_->set.if_contains("void");
        if (!v || !v->is_object()) return std::nullopt;
        const json::array& at = v->as_object().at("at").as_array();
        const double size = v->as_object().at("radius").to_number<double>();
        std::optional<int64_t> best;                   // (the largest with its centre well inside the outline it had)
        double most = 0;
        for (size_t k = 0; k < c.size(); k++) {
            double d2 = 0;
            for (size_t a = 0; a < 3; a++) d2 += std::pow(from_to(at[a].to_number<double>(), c.centres[k][a], c.box, c.periodic), 2);
            if (d2 > 0.25 * size * size) continue;
            if (const double r = ex::presets::void_radius(c, int64_t(k)); r > most) best = int64_t(k), most = r;
        }
        return best;
    };
    // the void shown, kept with the preset; another one, or another axis: the slice goes to it
    const auto about = [this](const V3& centre, double radius) {
        const json::object now{{"at", json::array{centre[0], centre[1], centre[2]}}, {"radius", radius}, {"axis", c_.panels_axis()}, {"root", c_.current_->root}};
        const json::value* was = preset_on_->set.if_contains("void");
        if (was && *was == json::value(now)) return;
        preset_on_->set["void"] = now;
        c_.set_value(c_.index_, cell_of(*c_.current_, size_t(c_.panels_axis()), centre[size_t(c_.panels_axis())]));
        preset_on_->set["~index"] = c_.value_of(c_.index_);
    };
    const auto outlined = [this] {
        const auto* tick = qobject_cast<const QCheckBox*>(c_.widget("voids"));
        return tick && tick->isChecked();
    };
    // another slice axis: the slice goes through the void again
    const auto turned = [this](int axis, const GridRequest& q) {
        if (q.axis == axis) return false;
        QTimer::singleShot(0, &c_, [this] { preset_place(); });
        return true;
    };

    // ---- the void at each redshift
    ViewPreset time;
    time.id = "void_through_time", time.name = "Void through time", time.menu = "grid", time.view = Picture::grid;
    time.voids = true, time.needs = {"density"};
    time.why = [this, no_voids]() -> std::string {
        if (const std::string why = no_voids(); !why.empty()) return why;
        if (!c_.current_->wraps()) return "needs a whole periodic box";
        const bool alone = run_of(c_.outputs_->list(), c_.current_).size() < 2;
        const auto other = [&](const auto& x) { return !c_.current_->sim.empty() && x.second->sim == c_.current_->sim && ex::output_moment(*x.second) != ex::output_moment(*c_.current_); };
        if (alone && std::none_of(c_.outputs_->list().begin(), c_.outputs_->list().end(), other)) return "needs another snapshot";
        if (!tb::no_particles(c_.current_->file("density")->path).empty()) return "needs the snapshot's particles";
        return alone ? "needs another snapshot's particles" : "";
    };
    const auto time_rows = [this] {
        std::vector<std::array<std::string, 3>> rows;
        for (const Output& o : through_time(run_of(c_.outputs_->list(), c_.current_))) rows.push_back({o->root, "density", "value"});
        return rows;
    };
    time.settings = [this, time_rows] {
        c_.tables_->again();
        const auto rows = time_rows();
        return json::object{{"hires", 0}, {"field", "density"}, {"~cmap", "magma"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.5}, {"~voids", true},
                            {"~index", c_.grid_index()}, {"~grid_range_field", true}, {"~grid_merge", true}, {"grid_layout", layout_of(rows.size())},
                            {"grid_rows", panel_rows(rows)}};
    };
    const auto reading = std::make_shared<Reading>();
    // the table once it is in memory (null: read now, then the page is placed again, or it cannot be read)
    const auto table = [this, reading](const std::string& file) -> std::shared_ptr<const tb::Fates> {
        if (reading->file != file) reading->file = file, reading->error.clear(), reading->table.reset(), reading->going = false;
        if (auto t = reading->table.lock()) return t;
        if (reading->going || !reading->error.empty()) return nullptr;
        reading->going = true;
        const auto got = std::make_shared<std::pair<std::shared_ptr<const tb::Fates>, std::string>>();      // (or why not)
        preset_read([file, got] {
            try {
                got->first = tb::read_fates(file);
            } catch (const std::exception& e) {
                got->second = e.what();
            }
        }, [this, reading, file, got] {
            if (reading->file != file) return;
            reading->going = false, reading->table = got->first, reading->error = got->second;
            if (preset_on_ && preset_on_->waiting) preset_place();
        });
        return nullptr;
    };
    time.place = [=, this]() -> ViewPreset::Placed {
        const auto cat = c_.voids_->shown_catalogue();
        const double sigma = tb::fates_smoothing(c_.current_->length()[0]);
        const std::vector<Output> run = to_follow(run_of(c_.outputs_->list(), c_.current_), sigma);
        const auto rows = time_rows();
        preset_page(layout_of(rows.size()), panel_rows(rows));
        const auto asked = c_.tables_->fates(run, sigma, tb::kCells);
        if (const std::string before = std::exchange(reading->making, asked.coming ? asked.file : ""); !before.empty() && before != reading->making)
            c_.tables_->forget(before);
        const auto t = asked.ready() ? table(asked.file) : nullptr;
        const V3 lo{c_.current_->lo()[0], c_.current_->lo()[1], c_.current_->lo()[2]};
        const auto row = chosen(*cat);
        std::map<std::string, size_t> output;          // an output's place in the table
        for (size_t s = 0; s < run.size(); s++) output[run[s]->root] = s;
        const auto from_corner = [&](int64_t k) {
            V3 p = inside(*c_.current_, cat->centres[size_t(k)]);
            for (size_t a = 0; a < 3; a++) p[a] -= lo[a];
            return p;
        };
        std::string why = asked.why;
        std::optional<size_t> v;
        if (t && row) {
            const auto [b, off] = basin_at(*t, from_corner(*row));
            if (t->delta[b] < 0) v = b;
            if (!v) why = "no void at " + short_number(sigma) + " Mpc smoothing where the one chosen is";
            else if (off > 0.5 * own_radius(*t, b)) why = "the void chosen is a part of this one";
        } else if (t) {                                // a large one that lives on, seen as empty in as many panels as can be
            int most = -1;
            for (const int64_t k : ex::presets::largest_voids(*cat, 12)) {
                const auto [b, off] = basin_at(*t, from_corner(k));
                if (!(t->delta[b] < 0) || off > 0.5 * own_radius(*t, b)) continue;
                int n = 0;
                bool lives = true;
                for (const auto& r : rows) {
                    const There at = there(*t, b, output.at(r[0]), lo);
                    lives = lives && at.lives;
                    n += at.radius >= c_.current_->cell(0);
                }
                if (n = lives ? n + 1 : 0; n > most) v = b, most = n;
            }
            if (!v) why = "no void to follow";
        }
        // (without the table: the void where it is now)
        const auto first = row ? row : preset_void();
        if (!v && !first) return why.empty() ? "no voids here" : why;
        std::vector<There> at;
        for (const auto& r : rows) {
            if (v) {
                at.push_back(there(*t, *v, output.at(r[0]), lo));
            } else {
                There h;
                h.centre = inside(*c_.current_, cat->centres[size_t(*first)]);
                if (r[0] == c_.current_->root) h.outlined = h.centre, h.radius = ex::presets::void_radius(*cat, *first);
                at.push_back(h);
            }
        }
        const V3 centre = v ? there(*t, *v, 0, lo).centre : inside(*c_.current_, cat->centres[size_t(*first)]);
        // (the title's radius: at the output shown, else at the last where it is as empty as its outline tells)
        std::optional<size_t> told;
        for (size_t i = 0; i < at.size(); i++)
            if (at[i].radius >= c_.current_->cell(0) && at[i].fate.empty() && (!told || rows[*told][0] != c_.current_->root)) told = i;
        const double radius = told ? at[*told].radius : v ? t->radius[*v] : ex::presets::void_radius(*cat, *first);
        double widest = radius;                        // (the window holds it at every redshift)
        for (const There& h : at)
            if (h.lives && h.radius > widest) widest = h.radius;
        const bool coming = asked.coming || reading->going;
        const bool settled = v || !coming;             // (else the table may choose another void: the slice stays, the page is about this one)
        if (settled) about(centre, radius);
        const int axis = c_.panels_axis();
        const double cell = c_.current_->cell(axis), plane = cell_centre(*c_.current_, size_t(axis), centre[size_t(axis)]), half = window_half(*c_.current_, widest);
        const std::string whose = c_.current_->sim + " · ", title =
            whose + (coming ? "following the voids" : "void " + (told ? "of radius " + fmt("%.1f", radius) + " Mpc " : "") + "at " +
                                                           at_redshift(told ? *run[output.at(rows[*told][0])] : *c_.current_) + (v ? "" : ", not followed"));
        const bool lined = std::any_of(rows.begin(), rows.end(), [&](const auto& r) { return run[output.at(r[0])]->has("streams"); });
        const std::string axis_name(1, "xyz"[axis]);
        const std::string stem = "void-through-time-at-" + fmt("%.1f-%.1f-%.1fMpc", centre[0], centre[1], centre[2]);
        c_.grid_->dress = [=](GridRequest& q) {
            if (q.zoom || q.panels.size() < at.size()) return;
            const double off = turned(axis, q) || !settled ? 0 : q.position - plane;            // (the slice moved by hand: in every panel)
            const bool rings = outlined();
            for (size_t i = 0; i < at.size(); i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                V3 c = at[i].centre;
                c[size_t(q.axis)] += off;
                p->hires.reset(), p->place = GridPlace{inside(*p->out, c), half, {0, 0, 0}};
                p->level = GridLevel{"streams", 2, 1.0, {0.39, 0.90, 0.82}};
                p->title = at_redshift(*p->out) + (at[i].fate.empty() ? "" : " · " + at[i].fate), p->void_line = kVoidLine;
                p->voids = rings && at[i].outlined && at[i].radius >= cell ? outline(*p->out, inside(*p->out, *at[i].outlined), at[i].radius) : nullptr;
            }
            q.part.reset(), q.at.reset();
            q.title = title + (std::fabs(off) < 0.5 * cell ? "" : " · " + axis_name + " − " + axis_name + "ᵥ = " + fmt("%+.1f", off) + " Mpc") + (lined ? " · line at 2 streams" : "");
            q.stem = stem;
        };
        c_.grid_->refresh();
        return {coming ? "" : why, coming};
    };
    time.leave = [this, reading] {
        if (const std::string file = std::exchange(reading->making, ""); !file.empty()) c_.tables_->forget(file);
        c_.grid_->undress();
    };
    to.push_back(time);

    // ---- the void in six fields
    ViewPreset six;
    six.id = "one_void_six_fields", six.name = "One void, six fields", six.menu = "grid", six.view = Picture::grid;
    six.voids = true, six.needs = {"density", "streams", "velocity", "divergence", "shear", "vorticity"};
    six.why = [this, no_voids]() -> std::string {
        if (const std::string why = no_voids(); !why.empty()) return why;
        const std::string missing = six_fields(*c_.current_).missing;
        return missing.empty() ? "" : "needs " + missing;
    };
    const auto six_rows = [this] {
        std::vector<std::array<std::string, 3>> rows;
        for (const std::string& f : six_fields(*c_.current_).field) {
            const auto has = ex::map_components(*c_.current_, f);
            const auto may = [&](const std::string& c) { return f == "velocity" || c != ex::kVectors; };
            const auto c = std::find_if(has.begin(), has.end(), may);
            rows.push_back({c_.current_->root, f, c == has.end() ? "value" : *c});
        }
        return panel_rows(rows);
    };
    six.settings = [this, six_rows] {
        return json::object{{"hires", 0}, {"field", "density"}, {"~cmap", "magma"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.5}, {"~voids", true},
                            {"~index", c_.grid_index()}, {"~grid_merge", false}, {"grid_layout", "2x3"}, {"grid_rows", six_rows()}};
    };
    struct Known {                                     // the last void's, for the next picture of it
        std::mutex lock;
        std::string of;
        Scales is;
    };
    const auto known = std::make_shared<Known>();
    six.place = [=, this]() -> ViewPreset::Placed {
        const auto cat = c_.voids_->shown_catalogue();
        auto row = chosen(*cat);
        if (!row) row = preset_void();
        if (!row) return "no voids here";
        preset_page("2x3", six_rows());
        const V3 centre = inside(*c_.current_, cat->centres[size_t(*row)]);
        const double radius = ex::presets::void_radius(*cat, *row);
        about(centre, radius);
        const int axis = c_.panels_axis();
        const double half = window_half(*c_.current_, radius);
        const Output out = c_.current_;
        const std::string title = (out->sim.empty() ? "" : out->sim + " · ") + (out->redshift ? at_redshift(*out) + " · " : "") + "void of radius " +
                                  fmt("%.1f", radius) + " Mpc · ";
        const std::string stem = "one-void-six-fields-at-" + fmt("%.1f-%.1f-%.1fMpc", centre[0], centre[1], centre[2]);
        c_.grid_->dress = [=](GridRequest& q) {
            if (q.zoom || q.panels.size() != 6) return;
            const bool again = turned(axis, q), rings = outlined();
            for (size_t i = 0; i < 6; i++) {
                auto& p = q.panels[i];
                if (!p) continue;
                V3 c = centre;
                if (!again) c[size_t(q.axis)] = q.position;
                p->hires.reset(), p->place = GridPlace{c, half, {0, 0, 0}};
                p->title = kSixTitles[i], p->void_line = kVoidLine;
                p->voids = rings ? outline(*p->out, centre, radius) : nullptr;
                if (i > 0) p->clip = 0, p->fixed.reset();
                if (i == 1) p->streams_look();
                if (i == 2) p->cmap = "viridis", p->log = false;
                if (i == 3) p->cmap = "RdBu_r", p->log = false;
                if (i > 3) p->cmap = "plasma", p->log = true;
            }
            q.part.reset(), q.at.reset();
            q.title = title + q.position_text, q.stem = stem;
            q.prepare = [=](GridRequest& r) {
                const std::string key = out->root + fmt("|%.6f|%.6f|%.6f|%.6f", centre[0], centre[1], centre[2], radius);
                std::unique_lock<std::mutex> l(known->lock);
                if (known->of != key) known->is = scales_of(out, centre, radius), known->of = key;
                const Scales s = known->is;
                l.unlock();
                const auto fix = [&](size_t i, double lo, double hi) {
                    if (r.panels[i]) r.panels[i]->fixed = std::pair{lo, hi};        // (a row left empty has none)
                };
                if (r.panels[2]) r.panels[2]->place->frame = s.motion;
                if (!(s.most > 0)) return;
                fix(2, 0.0, 2 * radius * s.most / 3);       // (what an emptied void has at twice its radius)
                fix(3, -s.most, s.most);
                for (size_t i : {4, 5}) fix(i, std::log10(s.most) - 1.5, std::log10(s.most) + 1);
            };
        };
        c_.grid_->refresh();
        return "";
    };
    six.leave = [this] { c_.grid_->undress(); };
    to.push_back(six);
}

}  // namespace lamina::app
