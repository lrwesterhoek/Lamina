// Explore's presets for whole pages of the figure grid (explore_presets_ui.h): the definitions of the cosmic web beside each
// other, and two universes from the same initial conditions at equal linear growth. A page sets the grid's rows ('none' puts
// back those that were there), and GridPanel::dress gives its panels their titles, one key and the differences.
#include "explore_presets_ui.h"

#include <QMetaObject>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "../analysis/explore_data.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/twin_match.h"
#include "../analysis/util.h"
#include "explore_grid_ui.h"
#include "explore_rows.h"
#include "explore_tab.h"

namespace lamina::app {

namespace json = boost::json;
namespace ex = lamina::explore;

namespace {
constexpr const char *kWeb = "web_definitions", *kTwins = "equal_growth";
constexpr double kRatioSmoothing = 0.25;              // Mpc: twins' densities before their ratio (or a cell, if that is more)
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
struct ExploreControls::PageFinds {
    using Done = std::function<void()>;
    using Job = std::function<Done(const std::atomic<bool>& stop)>;
    explicit PageFinds(QObject* owner) : owner_(owner), thread_([this] { loop(); }) {}
    ~PageFinds() {
        {
            std::lock_guard<std::mutex> l(m_);
            end_ = stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void ask(const std::string& key, Job job) {       // once, while it is not known
        if (!asked_.insert(key).second) return;
        going++;
        {
            std::lock_guard<std::mutex> l(m_);
            jobs_.emplace_back(key, std::move(job));
        }
        cv_.notify_all();
    }
    int going = 0;                                    // (the screen's thread) asked for, not taken yet
    std::map<std::string, std::optional<double>> shares;      // by file as it is now
    std::map<std::string, ex::GrowthTwin> twins;      // by root, among the outputs listed then
    std::string listed;

private:
    void loop() {
        for (;;) {
            Job job;
            std::string key;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [this] { return end_ || !jobs_.empty(); });
                if (end_) return;
                std::tie(key, job) = std::move(jobs_.front());
                jobs_.pop_front();
            }
            Done done;
            try {
                done = job(stop_);
            } catch (const std::exception&) {         // (a file that has gone: as if it were not known)
            }
            QMetaObject::invokeMethod(owner_, [this, done, key] {
                asked_.erase(key);
                if (done) done();
                going--;
            }, Qt::QueuedConnection);
        }
    }
    QObject* const owner_;
    std::set<std::string> asked_;
    std::mutex m_;
    std::condition_variable cv_;
    std::list<std::pair<std::string, Job>> jobs_;
    bool end_ = false;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

bool ExploreControls::preset_finding() const { return finds_ && finds_->going > 0; }

std::string ExploreControls::void_share(const ex::OutputSet& o, const std::string& field) {
    const auto* f = o.file(field);
    const auto id = f ? ex::file_identity(f->path) : std::nullopt;
    if (!id) return "";
    if (const auto at = finds_->shares.find(*id); at != finds_->shares.end())
        return at->second ? std::to_string(std::lround(100 * *at->second)) + "% void" : "";
    finds_->ask("share|" + *id, [this, id = *id, out = std::make_shared<const ex::OutputSet>(o), field](const std::atomic<bool>& stop) -> PageFinds::Done {
        const auto share = read_share(*out, field, stop);
        return [this, id, share] {
            finds_->shares[id] = share;
            if (grid_->shown()) grid_->refresh();
        };
    });
    return "";
}

const ex::GrowthTwin* ExploreControls::growth_twin() {
    std::string listed;
    std::vector<std::shared_ptr<const ex::OutputSet>> all;
    for (const auto& [_, o] : outputs_) all.push_back(o), listed += o->root + "|" + (o->redshift ? std::to_string(*o->redshift) : "") + "\n";
    if (std::exchange(finds_->listed, listed) != listed) finds_->twins.clear();
    if (const auto at = finds_->twins.find(current_->root); at != finds_->twins.end()) return &at->second;
    finds_->ask("twins|" + current_->root + "\n" + listed, [this, out = current_, all, listed](const std::atomic<bool>& stop) -> PageFinds::Done {
        std::map<std::string, ex::GrowthTwin> found;
        try {
            found = ex::growth_twins(out, all, {"density", "streams"}, stop);
        } catch (const std::exception&) {             // (a file that has gone: no twin, rather than looking for ever)
            found[out->root].why = "needs a twin at equal growth";
        }
        return [this, found = std::move(found), listed] {
            if (finds_->listed != listed) return;
            for (const auto& [root, t] : found) finds_->twins[root] = t;
            if (preset_on_ && preset_on_->id == kTwins && preset_on_->waiting) preset_output(true);
            else list_presets();
        };
    });
    return nullptr;
}

void ExploreControls::add_page_presets(std::vector<ViewPreset>& to) {
    finds_ = std::make_shared<PageFinds>(this);
    const auto row = [](int i, const ex::OutputSet& o, const std::string& field) {
        return json::object{{"row", i}, {"root", o.root}, {"field", field}, {"component", field == "caustic_class" ? "class" : "value"}};
    };

    // ---- the definitions of the cosmic web: the density, and the classes there are
    const auto classes = [this] {
        std::vector<std::string> have;
        for (const char* f : {"caustic_class", "fold_class", "nexus_class"})
            if (current_->has(f)) have.push_back(f);
        return have;
    };
    ViewPreset web;
    web.id = kWeb, web.name = "Cosmic web definitions", web.menu = "grid", web.view = Picture::grid;
    web.needs = {"density", "fold_class", "nexus_class"};
    web.why = [this, classes]() -> std::string {
        if (current_->dim != 3) return "needs a 3D output";
        if (!current_->has("density")) return "needs the density";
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
        json::array rows{row(0, *current_, "density")};
        for (size_t k = 0; k < have.size(); k++) rows.push_back(row(int(k) + 1, *current_, have[k]));
        grid_->dress = [this](GridRequest& q) {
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
        grid_->refresh();                             // (dressed also when the panels were these already)
        return "";
    };
    web.leave = [this] { grid_->undress(); };
    to.push_back(std::move(web));

    // ---- twins at equal growth: the output, its twin and the difference, in density and in the number of streams
    ViewPreset twins;
    twins.id = kTwins, twins.name = "Twins at equal growth", twins.menu = "grid", twins.view = Picture::grid;
    twins.why = [this]() -> std::string {
        if (current_->dim != 3) return "needs a 3D output";
        if (!current_->has("density")) return "needs the density";
        if (!current_->has("streams")) return "needs PS-DTFE's streams";
        const auto* t = growth_twin();
        if (!t) return preset_on_ && preset_on_->id == kTwins ? "" : "looking for a twin";        // (place waits for it)
        return t->why;
    };
    twins.settings = [] {
        return json::object{{"field", "density"}, {"~cmap", "magma"}, {"~log", true}, {"~range_mode", "cube"}, {"~clip", 0.5},
                            {"grid_layout", "2x3"}, {"~grid_merge", true}};
    };
    twins.place = [this, row]() -> ViewPreset::Placed {
        const auto* t = growth_twin();
        if (!t || !t->out) {
            grid_->dress = {};
            return {t ? t->why : "", !t};
        }
        grid_->dress = [off = 100 * std::fabs(t->off)](GridRequest& q) {
            if (q.zoom || q.cols != 3 || q.panels.size() != 6) return;
            q.title = "Linear growth equal within " + fmt_g(std::max(0.1, off), 2) + "%" + (q.position_text.empty() ? "" : " · " + q.position_text);
            q.stem = "twins-at-equal-growth", q.after_first = true;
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
                    // (matter a cell off its twin's place is no difference in density)
                    d->least_mpc = std::max(kRatioSmoothing, a->out->length()[0] / double(std::min(a->out->n, b->out->n)));
                    d->cmap = "RdBu_r", d->fixed = {-std::log10(2.0), std::log10(2.0)};
                    d->title = other + " / " + one + "\n" + ex::field_label_base(a->field);
                    if (d->least_mpc > q.smooth_mpc) d->title += " · smoothed " + fmt_g(d->least_mpc, 2) + " Mpc";
                }
            }
        };
        preset_page("2x3", {row(0, *current_, "density"), row(1, *t->out, "density"), row(3, *current_, "streams"), row(4, *t->out, "streams")});
        grid_->refresh();
        return "";
    };
    twins.leave = [this] { grid_->undress(); };
    to.push_back(std::move(twins));
}

}  // namespace lamina::app
