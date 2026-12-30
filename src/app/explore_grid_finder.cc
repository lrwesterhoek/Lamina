#include "explore_grid_finder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/work_turns.h"
#include "explore_grid_request.h"

namespace lamina::app {

namespace ex = lamina::explore;

PanelFinder::~PanelFinder() {
    want({});
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        for (const auto& t : tasks_) t->cancel = true;
    }
    cv_.notify_all();
    for (auto& t : lanes_) t.join();
}

void PanelFinder::want(Tasks& now) {
    {
        std::lock_guard<std::mutex> l(m_);
        for (const auto& t : tasks_) t->wanted = false;
        std::set<std::string> windows;
        for (auto& t : now) {
            if (!t) continue;
            const auto on = std::find_if(tasks_.begin(), tasks_.end(), [&](const auto& x) { return !x->done && !x->cancel && x->key == t->key; });
            if (on != tasks_.end()) t = *on;
            else tasks_.push_back(t);
            t->wanted = true;
            if (!t->window.empty()) windows.insert(t->window);
        }
        for (const auto& t : tasks_)
            if (!t->wanted && !(t->taken && windows.count(t->window))) t->cancel = true;
        tasks_.remove_if([](const auto& t) { return !t->wanted && (!t->taken || t->done); });
        const size_t lanes = std::min(kLanes, tasks_.size());
        while (lanes_.size() < lanes) lanes_.emplace_back([this] { lane(); });
    }
    cv_.notify_all();
}

PanelFinder::Seen PanelFinder::see(const Task& t) {
    std::lock_guard<std::mutex> l(m_);
    return {t.found, t.done, t.error};
}

std::vector<FoundPanel> PanelFinder::all(Tasks& now) {
    want(now);
    std::vector<FoundPanel> found(now.size());
    std::unique_lock<std::mutex> l(m_);
    for (size_t k = 0; k < now.size(); k++) {
        if (!now[k]) continue;
        const Task& t = *now[k];
        ended_.wait(l, [&] { return t.done; });
        if (t.error) std::rethrow_exception(t.error);
        found[k] = *t.found;
    }
    return found;
}

void PanelFinder::lane() {
#ifdef _OPENMP
    const int cores = omp_get_max_threads();
#endif
    for (;;) {
        std::shared_ptr<Task> t;
        size_t beside = 0;                       // the files read, or to be: as many tasks at once
        {
            std::unique_lock<std::mutex> l(m_);
            for (;;) {
                if (stop_) return;
                std::set<std::string> read, all;
                for (const auto& x : tasks_) {
                    if (!x->done) all.insert(x->file);
                    if (x->taken && !x->done) read.insert(x->file);
                }
                beside = all.size();
                for (const bool coarse : {true, false})
                    for (const auto& x : tasks_)
                        if (!t && !x->taken && x->wanted && bool(x->coarse) == coarse && !read.count(x->file)) t = x;
                if (t) break;
                cv_.wait(l);
            }
            t->taken = true;
        }
#ifdef _OPENMP
        const int share = t->computes ? 1 : int(std::clamp<size_t>(beside, 1, kLanes));
        omp_set_num_threads(std::max(1, (cores + share - 1) / share));      // (this thread's own parallel regions only)
#endif
        FoundPanel f;
        std::exception_ptr error;
        try {
            const lamina::CancelScope scope(&t->cancel);
            const ex::ForegroundRead reading;           // (the loads and passes ahead wait meanwhile)
            const ex::ForegroundCompute computing;
            if (t->coarse) {
                GridRequest q = *t->q;
                q.cube_range = {};
                GridPanelSpec p = t->p;
                p.out = t->coarse, p.versus = t->coarse_versus;
                p.thickness = std::max<int64_t>(1, t->p.thickness * t->coarse->n / t->p.out->n);
                f = find_panel(q, p);
                f.stand_in = "coarse";
                if (t->q->cube_kept && !p.fixed && !p.versus) f.cube = t->q->cube_kept(*t->q, t->p);
            } else {
                f = find_panel(*t->q, t->p, !moved_ ? std::function<void(const FoundPanel&)>() : [&](const FoundPanel& now) {
                    {
                        std::lock_guard<std::mutex> l(m_);
                        t->found = now;
                    }
                    moved_();
                });
            }
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> l(m_);
            if (!error) t->found = std::move(f);
            t->error = error;
            t->done = true;
            if (!t->wanted) tasks_.remove(t);
        }
        cv_.notify_all();                        // (another one of its file may go)
        ended_.notify_all();
        if (moved_) moved_();
    }
}

namespace {

// what an output finds out about itself when first asked: asked here, before several threads ask at once
void know(const ex::OutputSet& o) {
    o.derived_fields(), o.is_ps(), o.mean_field_reason(), o.face_gradient(), o.elements();
}

}  // namespace

PanelFinder::Tasks panel_tasks(const std::shared_ptr<const GridRequest>& q) {
    PanelFinder::Tasks out;
    for (const auto& p : q->panels) {
        out.push_back(nullptr);
        if (!p) continue;
        const ex::OutputSet& o = *p->out;
        know(o);
        if (p->versus) know(*p->versus);
        const bool cube = q->cube_range && !p->fixed && !p->versus, stack = p->hires && !has_place(*q, *p);
        const int64_t at = panel_index(*q, *p);
        auto t = std::make_shared<PanelFinder::Task>();
        t->q = q, t->p = *p;
        t->key = address(p->out.get()) + p->field + "|" + p->shows() + "|" + q->gradient + "|" + (stack ? p->hires->data : "") + "|" +
                 key_of({double(stack ? p->hires->k : -1), double(at), double(q->axis_of(*p)), double(p->thickness), q->smoothing(*p),
                         double(q->in_3d(*p)), double(cube), cube ? p->clip : 0.0, double(cube && p->log)});
        if (stack && q->part) t->key += key_of({(*q->part)[0], (*q->part)[1], (*q->part)[2], (*q->part)[3]});
        if (p->versus) t->key += "|versus " + address(p->versus.get()) + key_of({p->least_mpc, double(folds(*p))});
        if (p->ground) t->key += "|table " + address(p->ground->cells.get());
        const std::string level = p->level && has_place(*q, *p) && o.has(p->level->field) ? p->level->field : "";
        if (!level.empty()) t->key += "|level " + level;
        try {
            for (const auto& f : stack ? ex::stack_files(p->hires->data, p->field) : ex::source_files(o, p->field, q->gradient)) t->file += f + "|";
            if (p->versus)
                for (const auto& f : ex::source_files(*p->versus, p->field, q->gradient)) t->file += f + "|";
        } catch (const std::exception&) {            // (a stack gone: find_panel says what is shown instead)
        }
        t->computes = !stack && (q->in_3d(*p) || p->thickness > 1 || o.computes_mean_field(p->field, q->gradient));
        if (!stack && !p->versus && level.empty() && o.dim == 3 && q->axis_of(*p) == 2 && !o.computes_mean_field(p->field, q->gradient)) t->window = t->file + std::to_string(at / 32);
        const auto same = std::find_if(out.begin(), out.end(), [&](const auto& x) { return x && x->key == t->key; });
        out.back() = same != out.end() ? *same : t;
    }
    return out;
}

PanelFinder::Tasks coarse_tasks(const PanelFinder::Tasks& own) {
    PanelFinder::Tasks out(own.size());
    for (size_t k = 0; k < own.size(); k++) {
        if (!own[k]) continue;
        const auto first = std::find(own.begin(), own.end(), own[k]) - own.begin();
        if (size_t(first) < k) {
            out[k] = out[size_t(first)];
            continue;
        }
        const GridRequest& q = *own[k]->q;
        const GridPanelSpec& p = own[k]->p;
        if (!q.coarse || (p.hires && !has_place(q, p)) || p.out->dim != 3) continue;
        const int64_t idx = panel_index(q, p);
        const auto two = of_outputs(p);
        if (std::all_of(two.begin(), two.end(), [&](const auto& x) { return bool(g_grid_memo.get<PanelPlane>(grid_plane_key(q, x, idx))); })) continue;
        auto t = std::make_shared<PanelFinder::Task>();
        t->q = own[k]->q, t->p = p;
        t->key = "coarse|" + own[k]->key;
        std::vector<std::shared_ptr<const ex::OutputSet>> copies;
        for (const auto& x : two) {
            copies.push_back(q.coarse(q, x, grid_index(*x.out, q.axis_of(x), has_place(q, x) ? x.place->centre[size_t(q.axis_of(x))] : q.position, q.rel)));
            if (!copies.back()) break;
            know(*copies.back());
            for (const auto& f : ex::source_files(*copies.back(), p.field, q.gradient)) t->file += f + "|";
        }
        if (!copies.back()) continue;
        t->coarse = copies[0];
        if (p.versus) t->coarse_versus = copies[1];
        out[k] = t;
    }
    return out;
}

std::string but_slice(const GridRequest& q) {
    std::string s = q.gradient + "|" + key_of({double(q.rows), double(q.cols), double(q.axis), double(q.detail), q.smooth_mpc, double(q.smooth3d),
                                               double(q.shared), double(q.merged), double(q.contours), double(bool(q.cube_range))});
    if (q.part) s += key_of({(*q.part)[0], (*q.part)[1], (*q.part)[2], (*q.part)[3]});
    for (const auto& p : q.panels) {
        if (!p) {
            s += "-|";
            continue;
        }
        s += address(p->out.get()) + p->field + "|" + p->shows() + "|" + p->cmap + "|" + (p->hires ? p->hires->data : "") + "|" +
             key_of({double(p->log), p->clip, double(p->thickness), p->fixed ? p->fixed->first : NAN, p->fixed ? p->fixed->second : NAN});
        if (p->ground) s += "table " + address(p->ground->cells.get());
        if (p->smooth) s += "smooth " + key_of({*p->smooth});
        if (p->lines) s += "lines " + key_of({double(*p->lines)});
        if (p->versus) s += "versus " + address(p->versus.get()) + key_of({p->least_mpc});
        if (p->level) s += "level " + p->level->field + key_of({p->level->value});
        if (has_place(q, *p)) {
            std::array<double, 3> c = p->place->centre;
            if (q.axis_of(*p) == q.axis) c[size_t(q.axis)] -= q.position;
            s += "place " + key_of({c[0], c[1], c[2], p->place->half, double(p->place->axis)});
        }
    }
    return s;
}

}  // namespace lamina::app
