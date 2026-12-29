#include "explore_map_ahead.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <type_traits>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/coarse_preview.h"
#include "../analysis/explore/derivative_planes.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/base/free_later.h"
#include "../analysis/explore/work_turns.h"
#include "explore_canvas_strokes.h"
#include "explore_map_arrows.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

bool KeptMaps::keeps(const MapRequest& q) {
    return q.out && !q.zoom && !q.preview && !q.preview_of && (q.hires.empty() || ex::is_stack(q.hires));
}

std::shared_ptr<MapResult> KeptMaps::get(const MapRequest& q) {
    const auto r = find(q, [&](const MapResult& o) { return same_drawing(o.req, q); });
    if (r && ((!r->vectors && r->arrows_from != arrow_sources(q)) || !light_current(*r, q))) return nullptr;
    if (r) hits_++;
    return r;
}

std::shared_ptr<const MapResult> KeptMaps::values(const MapRequest& q) {
    return find(q, [&](const MapResult& o) { return same_plane(q, o.req); });
}

int64_t KeptMaps::bytes(const std::shared_ptr<MapResult>& r) {
    int64_t n = 0;
    shared_parts(*r, [&](const void*, int64_t b) { n += b; });
    std::lock_guard<std::mutex> l(m_);
    for (const Kept& k : maps_)
        if (k.map == r) n += k.bytes;
    return n;
}

bool KeptMaps::has(const MapRequest& q) {
    std::lock_guard<std::mutex> l(m_);
    return std::any_of(maps_.begin(), maps_.end(), [&](const Kept& k) { return same_drawing(k.map->req, q); });
}

void KeptMaps::put(const std::shared_ptr<MapResult>& r) {
    if (!r || r->provisional || r->for_now || !keeps(r->req) || Env::flag("LAMINA_NO_KEPT_MAPS")) return;
    std::list<Kept> gone;
    std::lock_guard<std::mutex> l(m_);
    for (auto it = maps_.begin(); it != maps_.end(); ++it) {
        if (it->map == r) return maps_.splice(maps_.begin(), maps_, it);
        if (same_drawing(it->map->req, r->req)) {
            total_ -= it->bytes + shared(*it->map, -1);
            gone.splice(gone.end(), maps_, it);
            break;
        }
    }
    // (its contour lines still to come: about as much again as the picture on screen)
    const int64_t lines = r->contours_pending ? int64_t(r->prep.scaled.sizeInBytes()) + (1 << 21) : 0;
    if (capped_ || bytes_of(*r) + lines > most_ / 4) return;
    maps_.push_front({r, own_bytes(*r) + lines});
    total_ += maps_.front().bytes + shared(*r, 1);
    // (short of memory, less than a tenth free: half of them go, as StackAhead's planes do)
    const double avail = lamina::available_memory_bytes();
    const int64_t most = avail > 0 && avail < 0.1 * lamina::physical_memory_bytes() ? std::min(most_, total_ / 2) : most_;
    while (total_ > most && maps_.size() > 1) {
        total_ -= maps_.back().bytes + shared(*maps_.back().map, -1);
        gone.splice(gone.end(), maps_, std::prev(maps_.end()));
    }
    free_later(gone);
}

int64_t KeptMaps::held() {
    std::lock_guard<std::mutex> l(m_);
    return total_;
}

int64_t KeptMaps::clear() {
    std::lock_guard<std::mutex> l(m_);
    free_later(maps_);
    holders_.clear();
    return std::exchange(total_, 0);
}

json::object KeptMaps::stats() {
    std::lock_guard<std::mutex> l(m_);
    return {{"maps", int64_t(maps_.size())}, {"bytes", total_}, {"hits", hits_.load()}};
}

int64_t KeptMaps::shared(const MapResult& r, int by) {
    int64_t alone = 0;
    shared_parts(r, [&](const void* part, int64_t bytes) {
        int& n = holders_[part];
        if (std::max(n, n + by) == 1) alone += bytes;
        if ((n += by) == 0) holders_.erase(part);
    });
    return alone;
}

std::shared_ptr<MapResult> KeptMaps::find(const MapRequest& q, const std::function<bool(const MapResult&)>& fits) {
    if (!keeps(q)) return nullptr;
    std::shared_ptr<MapResult> r;
    {
        std::lock_guard<std::mutex> l(m_);
        const auto it = std::find_if(maps_.begin(), maps_.end(), [&](const Kept& k) { return fits(*k.map); });
        if (it == maps_.end()) return nullptr;
        r = it->map;
        maps_.splice(maps_.begin(), maps_, it);
    }
    return r->read_from == sources_of(q) ? r : nullptr;      // (its files as they were)
}

bool StackAhead::grid(const MapRequest& q) {
    return q.hires.empty() && !q.zoom && !q.other && !q.preview_of && !q.preview && q.out && q.out->dim == 3;
}

StackAhead::StackAhead(int workers, std::shared_ptr<KeptMaps> seen) : workers_(std::max(1, workers)), seen_(std::move(seen)) {
    full_budget_ = std::min(24e9, 0.25 * lamina::physical_memory_bytes());
    budget_ = most_ = full_budget_;
}

StackAhead::~StackAhead() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        *halt_ = *fetch_halt_ = *values_halt_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

std::string StackAhead::family(const MapRequest& q) {
    MapRequest f = q;
    f.index = f.stack_index = 0;
    f.serial = 0, f.light_now = f.late = false;
    f.geom = {};
    f.preview = false, f.max_side = 0, f.preview_range.reset();                 // (a quick preview: of the map it stands in for)
    f.preview_of.reset(), f.preview_other.reset(), f.preview_index = 0, f.preview_thickness = 1;
    if (!q.other) f.compare_mode.clear();
    if (q.fixed || q.range_mode != "zoom") f.range_view = {};
    if (!q.contours) f.detail = 0, f.target = 0, f.view = {};                    // (traced for the view shown, at its size)
    if (q.axis == stack_own_axis(q.hires)) f.written = 0;                        // (a cut alone changes with the slices written)
    return request_key(f);
}

std::string StackAhead::scroll_key(const MapRequest& q) {
    MapRequest c = q;
    c.contours = false;
    return family(c);
}

std::string StackAhead::range_key(const MapRequest& q) {
    char b[160];
    std::snprintf(b, sizeof b, "|%d|%d|%.9g|%d|%.9g", q.axis, int(q.log), q.clip, int(q.symmetric), q.smooth_mpc);
    return q.hires + '|' + q.field + '|' + shown_as(q) + '|' + q.cmap + b;
}

bool StackAhead::ready(const MapRequest& q) {
    const auto key = std::make_pair(family(q), place(q));
    std::lock_guard<std::mutex> l(m_);
    return kept_.count(key) > 0;
}

int StackAhead::stack_own_axis(const std::string& data) {
    try {
        return ex::stack_axis_of(data);
    } catch (const std::exception&) {
        return -1;
    }
}

std::shared_ptr<const MapResult> StackAhead::before(const MapRequest& q) {
    std::shared_ptr<const MapResult> r;
    {
        std::lock_guard<std::mutex> l(m_);
        if (const auto it = old_.find(place(q)); it != old_.end()) r = it->second.first;
    }
    return r && redoable(*r, q) ? r : nullptr;
}

std::shared_ptr<MapResult> StackAhead::make(const MapRequest& q) {
    const auto key = std::make_pair(family(q), place(q));
    {
        std::unique_lock<std::mutex> l(m_);
        {
            const ex::ForegroundRead::Pause pause;   // (the plane's maker may wait for a background grid load)
            wait_made(l, key);
        }
        auto it = kept_.find(key);
        if (it != kept_.end()) {         // (handed over as kept: the serial goes with it, never into it)
            hits_++;
            return it->second.first;
        }
        making_.insert(key);
    }
    std::shared_ptr<MapResult> r;
    try {
        const std::shared_ptr<const MapResult> from = before(q);
        r = from ? map_redone(*from, q) : make_map(q);
    } catch (...) {
        std::lock_guard<std::mutex> l(m_);
        making_.erase(key);
        cv_.notify_all();
        throw;
    }
    std::lock_guard<std::mutex> l(m_);
    keep(key, r, bytes_of(*r));
    making_.erase(key);
    cv_.notify_all();
    return r;
}

std::shared_ptr<MapResult> StackAhead::kept(const MapRequest& q) {
    const auto key = std::make_pair(family(q), place(q));
    std::unique_lock<std::mutex> l(m_);
    {
        const ex::ForegroundRead::Pause pause;
        wait_made(l, key);
    }
    auto it = kept_.find(key);
    if (it == kept_.end()) return nullptr;
    hits_++;
    return it->second.first;
}

void StackAhead::turn_to(const MapRequest& q) {
    const std::string fam = family(q);
    std::lock_guard<std::mutex> l(m_);
    if (fam != last_fam_) *halt_ = true;
    leave_for(q);
}

void StackAhead::want(const MapRequest& q) {
    const std::string fam = family(q);
    std::lock_guard<std::mutex> l(m_);
    const int64_t k = place(q);
    const int dir = last_fam_ != fam ? 0 : k > last_k_ ? 1 : k < last_k_ ? -1 : dir_;
    if (last_fam_ != fam || *halt_) {
        *halt_ = true;                        // (those of the family before)
        halt_ = std::make_shared<std::atomic<bool>>(false);
    }
    leave_for(q);
    for (auto* f : {&fetch_halt_, &values_halt_})
        if (**f) *f = std::make_shared<std::atomic<bool>>(false);
    dir_ = dir, last_fam_ = fam, last_k_ = k;
    away_ = false;
    grid_ = q.hires.empty();
    mf_ = grid_ && q.out && q.out->computes_mean_field(q.field, q.gradient);
    window_fetched_ = false;
    // another field or stack: a new window. Other colours or contour lines only: the planes made stay, and each is
    // drawn again from its values when its turn comes
    auto same = [&](const MapResult& r) {
        MapRequest t = q;
        t.index = r.req.index, t.stack_index = r.req.stack_index;
        return same_plane(r.req, t);
    };
    for (auto it = old_.begin(); it != old_.end();)
        if (!same(*it->second.first)) {
            total_ -= it->second.second;
            gone_.push_back(it->second.first);
            it = old_.erase(it);
        } else {
            ++it;
        }
    for (auto it = kept_.begin(); it != kept_.end();)
        if (it->first.first != fam) {
            if (!Env::flag("LAMINA_NO_RECOLOUR") && same(*it->second.first)) {
                drop_old(it->first.second);
                old_[it->first.second] = it->second;
            } else {
                total_ -= it->second.second;
                gone_.push_back(it->second.first);
            }
            it = kept_.erase(it);
        } else {
            ++it;
        }
    free_later(gone_);
    largest_ = 0;
    for (const auto& e : kept_) largest_ = std::max(largest_, e.second.second);
    for (auto it = failed_.begin(); it != failed_.end();) it = it->first != fam ? failed_.erase(it) : std::next(it);
    target_ = q;
    has_target_ = true;
    // a held key along z: the window of planes it reaches next is read before it gets there
    ahead_z_ = grid_ && !mf_ && q.axis == 2 && dir ? k + dir * kZAhead : -1;
    try {
        n_ = grid_ ? q.out->n : ex::stack_cells(q.hires, q.axis);
    } catch (const std::exception&) {
        n_ = 0;
    }
    while (int(threads_.size()) < workers_) threads_.emplace_back([this] { run(); });
    cv_.notify_all();
}

void StackAhead::stop() {
    std::lock_guard<std::mutex> l(m_);
    *halt_ = *fetch_halt_ = *values_halt_ = true;
}

int64_t StackAhead::clear() {                                // (the bytes let go)
    std::lock_guard<std::mutex> l(m_);
    free_later(kept_, old_);
    failed_.clear();
    plane_bytes_ = 0, largest_ = 0;
    has_target_ = false;
    last_fam_.clear();
    cv_.notify_all();
    return std::exchange(total_, 0);
}

json::object StackAhead::stats() {
    std::lock_guard<std::mutex> l(m_);
    return json::object{{"made", made_},     {"hits", hits_},   {"kept", int64_t(kept_.size())},
                        {"reach", reach()},  {"budget", budget_}, {"bytes", total_},
                        {"pressure", pressure_events_}, {"redone", redone_}, {"old", int64_t(old_.size())}};
}

int64_t StackAhead::pressure(bool critical) {
    std::lock_guard<std::mutex> l(m_);
    pressure_events_++;
    if (!plane_bytes_) return 0;                 // (none held)
    const double one = double(plane_bytes_);
    const int64_t before = total_;
    budget_ = critical ? 3 * one : std::max(3 * one, total_ / 2.0);
    trim();
    return before - total_;
}

void StackAhead::leave_room(double bytes) {
    std::lock_guard<std::mutex> l(m_);
    most_ = std::clamp(bytes, 0.0, full_budget_);
    if (budget_ > most_) trim();
}

int64_t StackAhead::held() {
    std::lock_guard<std::mutex> l(m_);
    return total_;
}

void StackAhead::wait_made(std::unique_lock<std::mutex>& l, const std::pair<std::string, int64_t>& key) {
    while (making_.count(key)) {
        cv_.wait_for(l, std::chrono::milliseconds(20));
        lamina::stop_if_cancelled();
    }
}

double StackAhead::room() const {
    return std::max(double(plane_bytes_), std::min(budget_, most_) - double(making_.size() + 2) * double(plane_bytes_));
}

int64_t StackAhead::reach() const {               // planes kept a side: as many as fit with the one shown, at most 256
    const int64_t most = mf_ ? kMfChunk : grid_ ? kGridReach : 256;     // (a grid's: kGridReach)
    if (plane_bytes_ <= 0) return std::min<int64_t>(16, most);
    // (with every thread making one: a reach counted while none does asks for planes that keep() then drops as
    // too many, made and dropped again and again while the memory is short; all as large as the largest: with
    // contour lines the planes differ in size)
    const double one = double(std::max(plane_bytes_, largest_)), free = std::min(budget_, most_) - double(workers_ + 3) * one;
    return std::max<int64_t>(1, std::min<int64_t>(most, (int64_t(free / one) - 1) / 2));
}

void StackAhead::drop_old(int64_t place) {
    const auto it = old_.find(place);
    if (it == old_.end()) return;
    total_ -= it->second.second;
    gone_.push_back(it->second.first);
    old_.erase(it);
}

void StackAhead::keep(const std::pair<std::string, int64_t>& key, const std::shared_ptr<MapResult>& r, int64_t nb) {
    if (key.first == last_fam_) drop_old(key.second);
    if (auto it = kept_.find(key); it != kept_.end()) total_ -= it->second.second;
    kept_[key] = {r, nb};
    total_ += nb;
    plane_bytes_ = nb;
    if (key.first == last_fam_) largest_ = std::max(largest_, nb);
    // short of memory (less than a tenth free): the window halves; plenty again (a quarter free): back to full
    const double avail = lamina::available_memory_bytes(), phys = lamina::physical_memory_bytes();
    if (avail > 0 && avail < 0.1 * phys) {
        budget_ = std::max(3.0 * double(nb), double(total_) / 2.0);
        pressure_events_++;
    } else if (avail > 0.25 * phys && budget_ < full_budget_) {
        budget_ = std::min(full_budget_, budget_ * 2);
    }
    trim();
}

void StackAhead::trim() {                         // the farthest from the plane shown go first
    while (double(total_) > room() && kept_.size() + old_.size() > 1) {
        auto far = kept_.end();
        int64_t fd = -1;
        for (auto it = kept_.begin(); it != kept_.end(); ++it) {
            const int64_t d = it->first.first != last_fam_ ? INT64_MAX : std::llabs(it->first.second - last_k_);
            if (d > fd) fd = d, far = it;
        }
        int64_t od = -1, op = 0;                 // (those in other colours first of two as far)
        for (const auto& e : old_)
            if (const int64_t d = std::llabs(e.first - last_k_); d > od) od = d, op = e.first;
        if (od >= fd) {
            drop_old(op);
            continue;
        }
        if (fd <= 1) break;
        total_ -= far->second.second;
        gone_.push_back(far->second.first);
        kept_.erase(far);
    }
    if (gone_.empty()) return;
    free_later(gone_);                // (the window waits for this lock)
    give_memory_back(false);          // (there is little of it)
}

bool StackAhead::same_values(const MapRequest& a, const MapRequest& b) {
    return a.out == b.out && a.field == b.field && a.component == b.component && a.vectors == b.vectors &&
           a.gradient == b.gradient && a.hires == b.hires;
}

void StackAhead::leave_for(const MapRequest& q) {
    if (!has_target_) return;
    if (!same_values(q, target_)) away_ = *values_halt_ = true;
    if (away_ || q.axis != target_.axis) *fetch_halt_ = true;
}

bool StackAhead::in_window(const std::pair<std::string, int64_t>& key) const {
    return has_target_ && key.first == last_fam_ && std::llabs(key.second - last_k_) <= reach();
}

void StackAhead::run() {
    const ex::BackgroundWork bg;        // (its passes over a velocity grid let the map being made read first)
    std::vector<int64_t> fetch;
    for (;;) {
        MapRequest q;
        std::pair<std::string, int64_t> key;
        std::shared_ptr<std::atomic<bool>> halt, fetch_halt, values_halt;
        {
            std::unique_lock<std::mutex> l(m_);
            for (;;) {
                if (stop_) return;
                bool found = false;
                if (ahead_z_ >= 0) {
                    const int64_t k = std::exchange(ahead_z_, -1);
                    const auto asked = std::make_pair(last_fam_, k / kZAhead);
                    if (asked != asked_z_) {
                        asked_z_ = asked;
                        const MapRequest t = target_;
                        const auto given_up = fetch_halt_;
                        l.unlock();
                        try {
                            const lamina::CancelScope scope(given_up.get());
                            ex::prefetch_z_planes(*t.out, t.field, t.component, t.gradient, k);
                            if (const std::string of = arrows_of(*t.out, t.field); t.arrows && !of.empty() && of != t.field)
                                ex::prefetch_z_planes(*t.out, of, "", "stored", k);
                            if (t.light) ex::prefetch_z_planes(*t.out, "density", "value", "stored", k);
                        } catch (const std::exception&) {
                        }
                        l.lock();
                        if (*given_up && asked_z_ == asked) asked_z_ = {std::string(), -1};
                        continue;
                    }
                }
                if (mf_ && fetching_) {              // (the values its planes come from are being found)
                    cv_.wait(l);
                    continue;
                }
                if (grid_ && !mf_ && fg_ > 0) {      // (a held key: its planes only; ahead once it stops)
                    cv_.wait(l);
                    continue;
                }
                if (grid_ && !mf_ && std::chrono::steady_clock::now() < fg_end_ + kQuiet) {
                    cv_.wait_until(l, fg_end_ + kQuiet);
                    continue;
                }
                if (has_target_ && n_ > 0 && !*halt_) {
                    const int64_t R = reach();
                    for (int64_t j = 1; j <= R && !found; j++)
                        for (int s : {dir_ >= 0 ? 1 : -1, dir_ >= 0 ? -1 : 1}) {
                            // (a mean-field derivative's plane costs a pass over the velocity grid: one behind)
                            if (mf_ && j > 1 && (dir_ ? s != dir_ : j > 2)) continue;
                            const int64_t k = last_k_ + s * j;
                            if (k < 0 || k >= n_) continue;
                            const auto kk = std::make_pair(last_fam_, k);
                            if (kept_.count(kk) || making_.count(kk) || failed_.count(kk)) continue;
                            key = kk;
                            found = true;
                            break;
                        }
                }
                if (found) break;
                cv_.wait(l);
            }
            making_.insert(key);
            q = target_;
            halt = halt_, fetch_halt = fetch_halt_, values_halt = values_halt_;
            if (mf_ && !window_fetched_) {       // a mean-field derivative's window: its gradients in one pass
                window_fetched_ = true;          // the next kMfChunk the way scrolled once the window nears them
                const int fwd = dir_ >= 0 ? 1 : -1;
                if (fetch_fam_ != last_fam_ || fetch_dir_ != fwd) fetch_fam_ = last_fam_, fetch_dir_ = fwd, fetched_to_ = last_k_;
                if ((fetched_to_ - last_k_) * fwd < reach()) {
                    int64_t from = (fwd > 0 ? std::max(fetched_to_, last_k_) : std::min(fetched_to_, last_k_)) + fwd;
                    if (!dir_) fetch.push_back(last_k_ - 1);
                    for (int64_t j = 0; j < kMfChunk; j++) fetch.push_back(from + fwd * j);
                    fetched_to_ = from + fwd * (kMfChunk - 1);
                    fetch.erase(std::remove_if(fetch.begin(), fetch.end(),
                                               [&](int64_t k) {
                                                   const auto kk = std::make_pair(last_fam_, k);
                                                   q.index = k;
                                                   return k < 0 || k >= n_ || kept_.count(kk) || failed_.count(kk) ||
                                                          old_.count(k) || (seen_ && seen_->has(q));
                                               }),
                                fetch.end());
                    fetching_ = !fetch.empty();
                }
            }
        }
        const lamina::CancelScope scope(halt.get());
        const bool first = !fetch.empty(), grid_map = q.hires.empty();
        if (first) {
            bool there = true;
            try {
                const lamina::CancelScope planes(fetch_halt.get());       // (they serve other colours too)
                if (q.out->computes_mean_field(q.field, q.gradient) &&
                    !ex::derived_kept(*q.out, q.field, q.component, q.gradient))
                    ex::prefetch_mean_field(*q.out, q.axis, fetch);
            } catch (const lamina::Cancelled&) {
                there = false;
            } catch (const std::exception&) {
            }
            fetch.clear();
            {
                std::lock_guard<std::mutex> l(m_);
                fetching_ = false;                   // (the other threads waited for the pass)
                if (!there && fetch_fam_ == key.first) fetch_fam_.clear(), window_fetched_ = false;
            }
            cv_.notify_all();
        }
        if (grid_map) {
            q.index = key.second;
        } else {
            q.stack_index = key.second;
            try {
                q.index = ex::stack_grid_index(*q.out, q.hires, key.second, q.axis);
            } catch (const std::exception&) {
            }
        }
        std::shared_ptr<MapResult> r = grid_map && seen_ ? seen_->get(q) : nullptr;
        const std::shared_ptr<const MapResult> from = r ? nullptr : before(q);
        const bool make = !r;
        try {
            if (make) r = from ? map_redone(*from, q, true, halt.get()) : make_map(q, true, halt.get());
        } catch (const std::exception&) {
        }
        const int64_t bytes = !r ? 0 : make ? bytes_of(*r) : seen_->bytes(r);
        if (make && grid_map && seen_ && !*halt) seen_->put(r);
        {
            std::lock_guard<std::mutex> l(m_);
            if (from && r) redone_++;
            const bool current = same_values(q, target_);      // (not of an output read again since: Refresh)
            if (*halt) {                       // (given up: what there is of it may be half made)
            } else if (!r || r->for_now) {     // (in colours of its own for now: made again when it is shown)
                if (current) failed_.insert(key);
            } else if (current && in_window(key)) {
                keep(key, r, bytes);
                made_ += make;
            }
            making_.erase(key);
            cv_.notify_all();
        }
        // a mean-field derivative's nearest planes are there: its values for every cell now, when they fit in
        // memory (the planes, averages and ranges after that are read off them), while its field is the one shown
        if (first) {
            try {
                const lamina::CancelScope values(values_halt.get());
                if (q.out->computes_mean_field(q.field, q.gradient))
                    ex::prefetch_derived(*q.out, q.field, q.component, q.gradient, [&] {
                        std::lock_guard<std::mutex> l(m_);
                        return !stop_ && has_target_ && !away_ && same_values(q, target_);
                    });
            } catch (const std::exception&) {
            }
        }
    }
}

}  // namespace lamina::app
