#include "explore_map_workers.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <utility>

#include <QMetaObject>
#include <QTimer>

#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/smoothed_cube.h"
#include "../analysis/explore/work_turns.h"
#include "explore_map_ranges.h"
#include "off_window.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;

RangeWorker::RangeWorker(QObject* context, std::function<void(const MapRequest&, bool)> found) : back_(back_to(context)), found_(std::move(found)),
      worker_(back_, [](const Job& j, const std::atomic<bool>&) { return find(j); }, [this](const Job& j, bool& ok) { found_(j.q, ok); }) {}

void RangeWorker::want(Job j) {
    if (!wants_own(j) && !light_wanted(j.q)) return back_([found = found_, q = j.q] { found(q, true); });
    worker_.turn([&](const Job& a, bool begun) { return begun && same_planes(a.q, j.q); });
    worker_.next(std::move(j));
}

void RangeWorker::turn_to(const MapRequest& q) {
    worker_.turn([&](const Job& a, bool) { return same_planes(a.q, q); });
}

bool RangeWorker::same_planes(const MapRequest& a, const MapRequest& q) {     // (of another scale, clip or smoothing: found from the same)
    return range_planes_of(a) == range_planes_of(q) && a.vectors == q.vectors && smoothed_cube(a) == smoothed_cube(q);
}

bool RangeWorker::wants_own(const Job& j) {
    return j.q.range_mode == "cube" && !j.q.fixed && !range_known(j.q, j.sigma);
}

bool RangeWorker::find(const Job& j) {
    const ex::BackgroundWork bg;            // (its passes over a velocity grid let the map being made read first)
    const ex::UrgentWork urgent;            // (the map shown waits for it: full speed)
    try {
        if (wants_own(j)) whole_cube_range(j.q, j.sigma, std::make_pair(j.q.axis, j.q.index));
        if (const auto d = light_wanted(j.q)) try {
                whole_cube_range(*d, j.sigma);
            } catch (const lamina::Cancelled&) {
                throw;
            } catch (const std::exception&) {
                no_light(j.q);
            }
    } catch (const std::exception& e) {
        if (Env::flag("LAMINA_RANGE_TIMES")) std::fprintf(stderr, "range %s: %s\n", j.q.field.c_str(), e.what());
        return false;
    }
    return true;
}

ArrowsMade ArrowWorker::make(const std::shared_ptr<MapResult>& r, const std::atomic<bool>&) {
    const ex::BackgroundWork bg;                    // (the map being made reads first)
    ArrowsMade a;                                   // (of a grid that cannot be read: none)
    a.arrows = arrows_for(r->req, true).value_or(nullptr);
    if (a.arrows && *a.arrows) a.prep = arrows_drawn(**a.arrows, *r, r->req);
    return a;
}

MapWorker::MapWorker(QObject* context, Done done, Failed failed, StackAhead* ahead, Done lines,
                     std::shared_ptr<KeptMaps> kept, First first) : context_(context), done_(std::move(done)), failed_(std::move(failed)), lines_(std::move(lines)),
      ahead_(ahead), kept_(std::move(kept)), first_(std::move(first)), thread_([this] { loop(); }) {}

MapWorker::~MapWorker() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        halt_ = cancel_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

void MapWorker::submit(MapRequest q) {
    std::optional<std::chrono::milliseconds> left;
    uint64_t of = 0;
    {
        std::lock_guard<std::mutex> l(m_);
        const auto now = std::chrono::steady_clock::now();
        if (making_ && !same_plane(q, *making_) && !same_map(q, *making_)) {      // (else drawn again off its values)
            const bool slice = StackAhead::scroll_key(*making_) == StackAhead::scroll_key(q);
            left = std::chrono::duration_cast<std::chrono::milliseconds>(making_since_ + (slice ? kLeaveSlice : kLeave) - now);
            of = making_->serial;
            if (left->count() <= 0) halt_ = true, left.reset();
        }
        pending_ = std::move(q);
        cancel_ = true;               // (contour lines being traced for an older map: cut short)
        quick_ = now - last_submit_ < kQuickGap;
        last_submit_ = now;
    }
    cv_.notify_all();
    if (left)
        QTimer::singleShot(int(left->count()) + 1, context_, [this, of] {
            std::lock_guard<std::mutex> l(m_);
            if (making_ && making_->serial == of && pending_) halt_ = true;
        });
}

uint64_t MapWorker::lines_coming() {
    std::lock_guard<std::mutex> l(m_);
    return pending_ ? 0 : lines_serial_.load();
}

void MapWorker::loop() {
    for (;;) {
        MapRequest q;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return stop_ || pending_.has_value(); });
            if (stop_) return;
            q = std::move(*pending_);
            pending_.reset();
            halt_ = false;
            making_ = q, making_since_ = std::chrono::steady_clock::now();
        }
        std::shared_ptr<MapResult> r;
        std::string why;
        bool no_columns = false, left = false;
        if (first_) {
            bool make = false;
            try {
                const lamina::CancelScope scope(&halt_);
                make = first_(q);
            } catch (const std::exception&) {       // (given up, or nothing to be made of it)
            }
            if (!make) {
                std::lock_guard<std::mutex> l(m_);
                making_.reset();
                if (stop_) return;
                continue;
            }
        }
        const bool stack = ahead_ && ex::is_stack(q.hires) && q.stack_index >= 0;
        const bool later = q.contours && !stack && lines_;      // the lines in a second step
        bool again = false;                     // the map made before (map_again): a switch, not a held key
        try {
            const ex::ForegroundRead first;     // (the background grid load waits meanwhile)
            const ex::ForegroundCompute computing;      // (the passes ahead on the CPU wait too)
            const lamina::CancelScope scope(&halt_);    // (given up once a newer map is asked for: submit)
            if (ahead_ && StackAhead::grid(q)) ahead_->turn_to(q);
            if (kept_) r = kept_->get(q);       // (seen before, or made ahead)
            if (!r && last_ && !last_->provisional && !last_->for_now && !Env::flag("LAMINA_NO_MAP_AGAIN") && same_map(q, last_->req) &&
                last_->read_from == sources_of(q) && light_current(*last_, q) &&
                (q.contours != last_->req.contours || q.detail != last_->req.detail || !same_picture(q, last_->req))) {
                r = map_again(*last_, q);       // (only its lines or the part shown change: the map as it was)
                again = true;
                if (q.contours && !later) trace_contours(*r, q)->apply(*r);
            }
            if (!r && !stack && ahead_ && StackAhead::grid(q)) r = ahead_->kept(q);     // (made ahead)
            // the same values as the last map (in colours for now until its range was found; or its colours changed),
            // or as a plane made ahead in the colours before: only drawn again
            std::shared_ptr<const MapResult> from;
            if (!r && !stack && !Env::flag("LAMINA_NO_RECOLOUR")) {
                if (last_ && redoable(*last_, q)) from = last_;
                else if (ahead_ && StackAhead::grid(q)) from = ahead_->before(q);
                if (!from && kept_) from = kept_->values(q);
            }
            auto make = [&](const MapRequest& w, bool lines) {
                return from ? map_redone(*from, w, lines) : make_map(w, lines);
            };
            std::optional<std::pair<double, double>> colours;
            if (!r && !stack && provisional_first(q, &colours)) {     // colours at hand first
                std::optional<StackAhead::Foreground> busy;
                if (ahead_) busy.emplace(*ahead_);
                MapRequest first = q;
                if (colours) first.preview_range = colours;
                else if (!q.fixed && q.range_mode == "cube") first.range_mode = "slice";
                first.light_now = true;
                r = make(first, false);
                r->req = q;
                r->provisional = true;
                r->range_note = "provisional";
            }
            if (!r && !stack && ahead_) {
                const StackAhead::Foreground busy(*ahead_);     // (the planes ahead wait: this one first)
                r = make(q, !later);
            }
            if (!r) r = stack ? ahead_->make(q) : make(q, !later);
        } catch (const lamina::Cancelled&) {
            left = true;
        } catch (const ex::Smooth3DRefused& e) {
            why = e.what();
        } catch (const std::exception& e) {
            no_columns = dynamic_cast<const ex::NoColumnCopy*>(&e) != nullptr;
            why = std::string("Map not made: ") + e.what();
        }
        {
            std::lock_guard<std::mutex> l(m_);
            making_.reset();
            if (stop_) return;
        }
        if (left || halt_) continue;            // (the newer map now; what was made of this one may be half of it)
        last_ = r;                              // (the picture for a contour switch next: map_again)
        if (kept_) kept_->put(r);
        if (r && later && r->contours_pending) lines_serial_ = q.serial;     // (before the map is on screen)
        if (r)
            QMetaObject::invokeMethod(context_, [d = done_, r, s = q.serial] { d(r, s); }, Qt::QueuedConnection);
        else
            QMetaObject::invokeMethod(context_, [f = failed_, why, no_columns, s = q.serial] { f(why, no_columns, s); },
                                      Qt::QueuedConnection);
        if (!r || !later || !r->contours_pending) continue;
        {
            std::unique_lock<std::mutex> l(m_);
            if (quick_ && !again)                // (maps asked for in quick succession: a held key's next)
                cv_.wait_for(l, kContourWait, [this] { return stop_ || pending_.has_value(); });
            if (stop_) return;
            if (pending_) {                      // the next map first (its own lines after it)
                lines_serial_ = 0;
                continue;
            }
            cancel_ = false;
        }
        // a quick look at the lines first when the screen's detail costs several times as much, then those
        const bool quick = quick_lines_first(*r, q);
        // (a map in colours for now: its quick lines only, the map in its own colours follows)
        for (int pass = quick ? 0 : 1; pass < (r->provisional && quick ? 1 : 2); pass++) {
            std::optional<ContourPart> part;
            try {
                std::optional<StackAhead::Foreground> busy;     // (the planes ahead wait: the lines shown first)
                if (ahead_) busy.emplace(*ahead_);
                const ex::ForegroundCompute tracing;            // (and the passes ahead on the CPU)
                part = trace_contours(*r, q, &cancel_, pass == 0 ? kQuickSide : 0);
            } catch (const std::exception&) {
                part.reset();
            }
            if (!part) {
                lines_serial_ = 0;
                break;
            }
            QMetaObject::invokeMethod(           // (put into the map on the screen's thread, which reads it)
                context_,
                [d = lines_, r, s = q.serial, pp = std::make_shared<ContourPart>(std::move(*part)), this] {
                    if (!pp->coarse) {
                        uint64_t mine = s;
                        lines_serial_.compare_exchange_strong(mine, 0);     // (on until they are in the map)
                    }
                    if (!r->contours_pending) return;          // (traced by finish_lines meanwhile)
                    pp->apply(*r);
                    d(r, s);
                },
                Qt::QueuedConnection);
            std::lock_guard<std::mutex> l(m_);
            if (stop_) return;
            if (pending_) {                      // a newer map asked for: the fine lines left (finish_lines)
                lines_serial_ = 0;
                break;
            }
        }
        if (r->provisional) {                    // (no more lines for it: the map in its own colours brings them)
            uint64_t mine = q.serial;
            lines_serial_.compare_exchange_strong(mine, 0);
        }
    }
}

}  // namespace lamina::app
