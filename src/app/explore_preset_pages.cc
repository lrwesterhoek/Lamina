// Explore's presets for whole pages of the figure grid (explore_presets_ui.h): the definitions of the cosmic web beside each
// other, and two universes from the same initial conditions at equal linear growth. A page sets the grid's rows ('none' puts
// back those that were there), and GridPanel::dress gives its panels their titles, one key and the differences.
#include "explore_presets_ui.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/grid_reads.h"
#include "../analysis/explore/growth_match.h"
#include "../analysis/base/util.h"
#include "explore_grid_ui.h"
#include "explore_outputs.h"
#include "explore_rows.h"
#include "explore_tab.h"
#include "off_window.h"
#include "worker.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
constexpr const char *kWeb = "web_definitions", *kEqualGrowthPage = "equal_growth";
constexpr double kRatioSmoothing = 0.25;              // Mpc: the two densities before their ratio (or a cell, if that is more)
constexpr int kSharePlanes = 64;                      // a void share is from this many planes at most: to 0.2% (4 GB of a 4096^3 grid)

struct Left : std::runtime_error {                    // ended before it was done: nothing to remember
    Left() : std::runtime_error("left") {}
};
// the part of the box a grid of classes has in class 0: from every plane, or of a larger grid from some evenly through it
std::optional<double> read_share(const ex::OutputSet& o, const std::string& field, const std::atomic<bool>& stop) {
    const auto* f = o.file(field);
    if (!f) return std::nullopt;
    return remembered_value(f->path, "void-share:" + field, [&]() -> std::optional<double> {
        const std::string part = field == "caustic_class" ? "class" : "value";
        int64_t cells = 0, voids = 0;
        for (const int64_t i : ex::range_planes(o.n, kSharePlanes)) {
            if (stop) throw Left();
            for (const double v : ex::map_plane(o, field, 0, i, part).v)
                if (std::isfinite(v)) cells++, voids += v < 0.5;
        }
        return cells ? std::optional(double(voids) / double(cells)) : std::nullopt;
    });
}
}  // namespace

// Jobs that read files, one after the other away from the screen's thread, which gets each one's result ('done')
struct MapPresets::PageFinds {
    using Done = std::function<void()>;
    struct Job {
        std::string key;
        std::function<Done(const std::atomic<bool>& stop)> read;       // (one that throws, a file that has gone: as if it were not known)
    };
    explicit PageFinds(QObject* owner)
        : worker(back_to(owner), [](const Job& j, const std::atomic<bool>& stop) { return j.read(stop); }, [](const Job&, Done& done) {
              if (done) done();
          }) {}
    void ask(Job job) {                               // once, while it is not known
        if (!worker.any([&](const Job& j) { return j.key == job.key; })) worker.next(std::move(job));
    }
    std::map<std::string, std::optional<double>> shares;      // by file as it is now
    std::map<std::string, ex::GrowthMatch> matches;      // by root, among the outputs listed then
    std::string listed;
    Worker<Job, Done> worker;
};

bool MapPresets::preset_finding() const { return finds_ && finds_->worker.any(); }

std::string MapPresets::void_share(const ex::OutputSet& o, const std::string& field) {
    const auto* f = o.file(field);
    const auto id = f ? ex::file_identity(f->path) : std::nullopt;
    if (!id) return "";
    if (const auto at = finds_->shares.find(*id); at != finds_->shares.end())
        return at->second ? std::to_string(std::lround(100 * *at->second)) + "% void" : "";
    finds_->ask({"share|" + *id, [this, id = *id, out = std::make_shared<const ex::OutputSet>(o), field](const std::atomic<bool>& stop) -> PageFinds::Done {
        const auto share = read_share(*out, field, stop);
        return [this, id, share] {
            finds_->shares[id] = share;
            if (c_.grid_->shown()) c_.grid_->refresh();
        };
    }});
    return "";
}

const ex::GrowthMatch* MapPresets::growth_match() {
    std::string listed;
    std::vector<std::shared_ptr<const ex::OutputSet>> all;
    for (const auto& [_, o] : c_.outputs_->list()) all.push_back(o), listed += o->root + "|" + (o->redshift ? std::to_string(*o->redshift) : "") + "\n";
    if (std::exchange(finds_->listed, listed) != listed) finds_->matches.clear();
    if (const auto at = finds_->matches.find(c_.current_->root); at != finds_->matches.end()) return &at->second;
    finds_->ask({"matches|" + c_.current_->root + "\n" + listed, [this, out = c_.current_, all, listed](const std::atomic<bool>& stop) -> PageFinds::Done {
        std::map<std::string, ex::GrowthMatch> found;
        try {
            found = ex::growth_matches(out, all, {"density", "streams"}, stop);
        } catch (const std::exception&) {             // (a file that has gone: no match, rather than looking for ever)
            found[out->root].why = "needs another cosmology at equal growth";
        }
        return [this, found = std::move(found), listed] {
            if (finds_->listed != listed) return;
            for (const auto& [root, t] : found) finds_->matches[root] = t;
            if (preset_on_ && preset_on_->id == kEqualGrowthPage && preset_on_->waiting) preset_output(true);
            else list_presets();
        };
    }});
    return nullptr;
}

void MapPresets::add_page_presets(std::vector<ViewPreset>& to) {
    finds_ = std::make_shared<PageFinds>(&c_);
    const auto row = [](int i, const ex::OutputSet& o, const std::string& field) {
        return json::object{{"row", i}, {"root", o.root}, {"field", field}, {"component", field == "caustic_class" ? "class" : "value"}};
    };

    // ---- the definitions of the cosmic web: the density, and the classes there are
    const auto classes = [this] {
        std::vector<std::string> have;
        for (const char* f : {"caustic_class", "fold_class", "nexus_class"})
            if (c_.current_->has(f)) have.push_back(f);
        return have;
    };
    ViewPreset web;
    web.id = kWeb, web.name = "Cosmic web definitions", web.menu = "grid", web.view = Picture::grid;
    web.needs = {"density", "fold_class", "nexus_class"};
    web.why = [this, classes]() -> std::string {
        if (c_.current_->dim != 3) return "needs a 3D output";
        if (!c_.current_->has("density")) return "needs the density";
        const auto have = classes();
        if (have.size() > 1) return "";
        return have.empty() ? "needs the fold and NEXUS+ classes" : have[0] == "caustic_class" ? "needs the fold or NEXUS+ class"
                            : have[0] == "fold_class" ? "needs the NEXUS+ class" : "needs the fold class";
    };
    web.settings = [classes] {
        return json::object{{"field", "density"}, {"~cmap", "magma"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.5},
                            {"grid_layout", classes().size() > 2 ? "2x2" : "1x3"}, {"~grid_merge", true}};
    };
    web.place = [this, classes, row]() -> ViewPreset::Placed {
        const auto have = classes();
        json::array rows{row(0, *c_.current_, "density")};
        for (size_t k = 0; k < have.size(); k++) rows.push_back(row(int(k) + 1, *c_.current_, have[k]));
        c_.grid_->dress = [this](GridRequest& q) {
            if (q.zoom) return;
            const bool halos = std::any_of(q.panels.begin(), q.panels.end(), [](const auto& p) { return p && p->field == "fold_class"; });
            for (auto& p : q.panels) {
                if (!p) continue;
                p->hires.reset();                     // (no slice stack holds the classes: every panel on the grid's slice)
                p->title = sentence(ex::field_label_base(p->field));
                q.title = run_label(*p->out) + (q.position_text.empty() ? "" : " · " + q.position_text);
                q.stem = "cosmic-web-definitions", q.after_first = true;
                if (ex::class_cmap(p->field, p->component, 3).empty()) continue;
                p->key = kWeb, p->cmap = halos ? "web_halos" : "web", p->fixed = ex::named_colours(p->cmap)->range();
                if (const std::string share = void_share(*p->out, p->field); !share.empty()) p->title += ": " + share;
            }
        };
        preset_page(have.size() > 2 ? "2x2" : "1x3", rows);
        c_.grid_->refresh();                             // (dressed also when the panels were these already)
        return "";
    };
    web.leave = [this] { c_.grid_->undress(); };
    to.push_back(std::move(web));

    // ---- cosmologies at equal growth: the output, its match and the difference, in density and in streams
    ViewPreset matches;
    matches.id = kEqualGrowthPage, matches.name = "Cosmologies at equal growth", matches.menu = "grid", matches.view = Picture::grid;
    matches.why = [this]() -> std::string {
        if (c_.current_->dim != 3) return "needs a 3D output";
        if (!c_.current_->has("density")) return "needs the density";
        if (!c_.current_->has("streams")) return "needs PS-DTFE's streams";
        const auto* t = growth_match();
        if (!t) return preset_on_ && preset_on_->id == kEqualGrowthPage ? "" : "looking for another cosmology";        // (place waits for it)
        return t->why;
    };
    matches.settings = [] {
        return json::object{{"field", "density"}, {"~cmap", "magma"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.5},
                            {"grid_layout", "2x3"}, {"~grid_merge", true}};
    };
    matches.place = [this, row]() -> ViewPreset::Placed {
        const auto* t = growth_match();
        if (!t || !t->out) {
            c_.grid_->dress = {};
            return {t ? t->why : "", !t};
        }
        c_.grid_->dress = [off = 100 * std::fabs(t->off)](GridRequest& q) {
            if (q.zoom || q.cols != 3 || q.panels.size() != 6) return;
            q.title = "Linear growth equal within " + fmt_g(std::max(0.1, off), 2) + "%" + (q.position_text.empty() ? "" : " · " + q.position_text);
            q.stem = "equal-growth", q.after_first = true;
            for (size_t r = 0; r < 6; r += 3) {
                auto &a = q.panels[r], &b = q.panels[r + 1], &d = q.panels[r + 2];
                if (!a || !b || d) continue;
                const bool streams = a->field == "streams";
                for (auto* p : {&*a, &*b}) {
                    p->hires.reset();
                    if (streams) p->streams_look();
                }
                const std::string one = run_name(*a->out), other = run_name(*b->out);
                d = *b;
                d->versus = a->out, d->log = false, d->voids.reset(), d->fixed.reset();
                if (streams) d->cmap = ex::folded_cmap(one, other), d->title = "Folded in";
                else {
                    // (matter a cell off its place in the other run is no difference in density)
                    d->least_mpc = std::max(kRatioSmoothing, a->out->length()[0] / double(std::min(a->out->n, b->out->n)));
                    d->cmap = "RdBu_r", d->fixed = {-std::log10(2.0), std::log10(2.0)};
                    d->title = other + " / " + one + "\n" + ex::field_label_base(a->field);
                    if (d->least_mpc > q.smooth_mpc) d->title += " · smoothed " + fmt_g(d->least_mpc, 2) + " Mpc";
                }
            }
        };
        preset_page("2x3", {row(0, *c_.current_, "density"), row(1, *t->out, "density"), row(3, *c_.current_, "streams"), row(4, *t->out, "streams")});
        c_.grid_->refresh();
        return "";
    };
    matches.leave = [this] { c_.grid_->undress(); };
    to.push_back(std::move(matches));
}

}  // namespace lamina::app
