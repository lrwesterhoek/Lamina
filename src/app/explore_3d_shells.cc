#include "explore_3d_ui.h"

#include <cmath>
#include <exception>
#include <sstream>
#include <vector>

#include <QColor>
#include <QMetaObject>

#include "../analysis/base/cancel.h"
#include "explore_3d_make.h"
#include "explore_3d_shells.h"
#include "text.h"
#include "view3d_ui.h"

namespace lamina::app {

namespace ct = lamina::explore::contours;
namespace vol = lamina::explore::vol;

namespace {

// The Contours tick on the volume: the map's levels as lit surfaces on the side of the field where its
// voids lie (the density's minima; the velocity divergence's and the potential's maxima); in a close-up
// from the void's own extreme near its centre, only the shells that close around it within the close-up, each drawn
// only within the basin of the outermost one (the blocks joined to the centre's past it, one block more;
// a shell whose basin reaches the cube's faces runs on into the web, and the plan is made again inside it; when none
// closes, all over the close-up). The bar marks the shells within its range; the key at the top
// left names them all. A close-up's are found on a worker: those before them stay until they are there.
Shells3D find_shells(const ShellAsk& a, ShellCache& kept) {
    const auto& p = *a.prep;
    const bool above = a.side == "above";
    Shells3D r;
    r.of = a.of(), r.key = a.key();
    auto plan_for = [&](std::optional<double> bound = std::nullopt) {
        return ct::shell_plan(a.field, a.side, p.levels, p.counts, a.lo, a.log, a.cmap, r.edge, a.detail, bound);
    };
    if (a.close && kept.of != r.of) {
        kept = {};
        kept.edge = vol::void_edge(p, a.close->first, a.close->second, above);
        kept.of = r.of;
    }
    if (a.close) r.edge = kept.edge;
    // a close-up whose centre has no value near it: the whole cube's rule
    r.plan = plan_for();
    if (!r.edge || !r.plan) return r;
    // the shells that close around the void within the close-up: one whose basin (the cells joined to the
    // centre's past it) reaches a face of the cube is left out, and the plan made again inside it
    auto basin_at = [&](double bound) {
        const auto it = kept.basins.find(bound);
        if (it != kept.basins.end()) return it->second;
        if (!kept.blocks) kept.blocks = vol::block_levels(p, above);
        auto bb = vol::basin_blocks(p, a.close->first, bound, above, &*kept.blocks);
        auto b = bb ? std::make_shared<const vol::BasinBlocks>(std::move(*bb)) : nullptr;
        kept.basins[bound] = b;
        return b;
    };
    auto plan = r.plan;
    for (int it = 0; it < 64 && plan; it++) {
        const double bound = plan->levels.front();
        if (const auto bb = basin_at(bound); bb && !bb->open) {
            r.plan = plan, r.basin = bb;
            break;
        }
        plan = plan_for(bound);                  // (none closes: all over the close-up)
    }
    return r;
}

}  // namespace

void View3DPanel::ask_shells() {
    auto& w = *shell_work_;
    if (w.thread.joinable() || !w.waiting) return;
    w.waiting = false;
    const uint64_t serial = ++w.serial;
    w.thread = std::thread([this, &w, serial, ask = *w.newest] {
        auto r = std::make_shared<Shells3D>();
        r->of = ask.of(), r->key = ask.key();
        try {
            const lamina::CancelScope scope(&w.stop);
            *r = find_shells(ask, w.kept);
        } catch (const std::exception&) {        // (the app quits, or no memory: no shells)
        }
        QMetaObject::invokeMethod(this, [this, serial, r] {
            auto& w = *shell_work_;
            if (serial != w.serial) return;
            w.thread.join();                     // (at its end)
            shells_found_ = r;
            if (w.newest && w.newest->key() == r->key) w.newest.reset(), w.waiting = false;
            if (w.waiting) {
                ask_shells();
                return;
            }
            apply_tf();
            if (!w.newest)
                for (const auto& f : std::exchange(with_shells_, {})) f();
        }, Qt::QueuedConnection);
    });
}

// (a test's picture: its shells waited for)
void View3DPanel::finish_shells() {
    auto& w = *shell_work_;
    if (!w.newest) return;
    if (w.thread.joinable()) w.thread.join();
    ++w.serial;                                  // (what it says at its end comes too late)
    shells_found_ = std::make_shared<Shells3D>(find_shells(*w.newest, w.kept));
    w.newest.reset(), w.waiting = false;
    apply_tf();
    for (const auto& f : std::exchange(with_shells_, {})) f();
}

void View3DPanel::shells(std::vector<std::pair<double, QColor>>& marks) {
    shells_.reset();
    shell_region_ = false;
    const auto& q = res_->req;
    const auto& prep = res_->prep;
    const auto& p = *prep;
    const std::string side = q.c.contours ? ct::shell_side(q.c.field, q.c.scalar_dataset) : "";
    std::shared_ptr<const vol::BasinBlocks> shell_basin;
    if (!side.empty()) {
        ShellAsk a{prep, q.c.field, side, q.c.cmap, q.c.log, tf_->lo, q.c.contour_detail, std::nullopt};
        if (close_) a.close = {close_->centre, close_->small};
        std::shared_ptr<const Shells3D> found;
        if (!close_) {
            ShellCache none;
            found = std::make_shared<Shells3D>(find_shells(a, none));
        } else if (shells_found_ && shells_found_->key == a.key()) {
            found = shells_found_;
        } else {
            if (auto& w = *shell_work_; !w.newest || w.newest->key() != a.key()) {
                w.newest = a, w.waiting = true;
                ask_shells();
            }
            if (shells_found_ && shells_found_->of == a.of()) found = shells_found_;
        }
        if (found) shells_ = found->plan, shell_basin = found->basin;
    }
    if (!shells_) {
        v3_->set_surfaces(nullptr);
        v3_->shell_key.reset();
        return;
    }
    const auto& sp = *shells_;
    auto surf = std::make_shared<vol::Surfaces>();
    std::ostringstream key;
    key << static_cast<const void*>(prep.get()) << "|" << side;
    for (size_t i = 0; i < sp.levels.size(); i++) {
        const auto at = vol::level_position(p.levels, sp.levels[i]);
        if (!at) continue;
        vol::Surface f;
        f.level = *at;
        for (int c = 0; c < 3; c++) f.rgb[c] = float(sp.colours[i][size_t(c)]) / 255.0f;
        f.alpha = float(sp.alpha[i]);
        surf->list.push_back(f);
        key << "|" << f.level << ":" << f.alpha;
    }
    surf->full_shape = p.shape;
    if (const auto& bb = shell_basin) {
        surf->region = bb->region;
        surf->region_nb = bb->nb;
        surf->region_f = double(bb->f);
        shell_region_ = true;
        key << "|basin " << fmt("%.9g", sp.levels.front());
    }
    surf->key = key.str();
    v3_->set_surfaces(surf);
    View3D::ShellKey sk;
    sk.head = qs(std::string("contours, ") + (sp.field == "density" ? "ρ/ρ̄" : "value") + " =");
    for (size_t i = 0; i < sp.values.size(); i++) {
        const double v = sp.values[i];
        const QColor c(sp.colours[i][0], sp.colours[i][1], sp.colours[i][2]);
        sk.items.emplace_back(c, qs(std::abs(v) >= 99.5 ? fmt("%.0f", v) : fmt("%.2g", v)));
        const double at = sp.levels[i];
        const double lo = q.c.symmetric ? -tf_->hi : tf_->lo;
        if (at >= lo && at <= tf_->hi) marks.emplace_back(at, c);
    }
    v3_->shell_key = sk;
}

}  // namespace lamina::app
