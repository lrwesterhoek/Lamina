#include "explore_full_load.h"

#include <chrono>
#include <cstdlib>
#include <exception>

#include <QMetaObject>

#include "../analysis/explore/explore_data.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;

FullLoader::~FullLoader() {
    shut_ = true;
    if (job_) job_->progress->cancel = true;
    if (next_) ex::end_loading(next_->plan);
    next_.reset();
    if (th_.joinable()) th_.join();
}

void FullLoader::want(std::optional<ex::FullLoadPlan> plan) {
    if (shut_) return;
    if (job_ && plan && job_->plan.key == plan->key) {
        if (next_) {                  // (asked for again while another was to follow: that one is not)
            ex::end_loading(next_->plan);
            next_.reset();
        }
        job_->progress->cancel = false;
        job_->preload = false;        // (a preload is now the map's own load)
        job_->progress->background = false;
        return;                       // this grid is loading already
    }
    if (next_) {
        if (plan && next_->plan.key == plan->key) return;
        ex::end_loading(next_->plan); // a load that was to follow is not wanted any more
        next_.reset();
    }
    if (!plan) {
        if (job_ && !job_->preload) {
            if (job_->plan.feeds_derived) {   // (the velocity the derived fields read whole: on, as a preload)
                job_->preload = true;
                job_->progress->background = true;
            } else {
                job_->progress->cancel = true;     // (a preload goes on)
            }
        }
        return;
    }
    Job j{std::move(*plan), std::make_shared<ex::LoadProgress>()};
    ex::begin_loading(j.plan, j.progress);    // from now on a z-plane of this grid waits for the load
    if (job_) {
        job_->progress->cancel = true;        // another map's: it stops, then this one starts (loaded)
        next_ = std::move(j);
        return;
    }
    start(std::move(j));
}

void FullLoader::preload(ex::FullLoadPlan plan) {
    if (shut_ || job_ || next_) return;
    Job j{std::move(plan), std::make_shared<ex::LoadProgress>(), true};
    j.progress->background = true;            // (it pauses while a map waits for another load)
    ex::begin_loading(j.plan, j.progress);
    start(std::move(j));
}

void FullLoader::forget_preloads() {
    if (job_ && job_->preload) job_->progress->cancel = true;
    preloaded_.clear();
}

void FullLoader::stop_preload(const std::string& root) {
    if (job_ && job_->preload && job_->plan.output && job_->plan.output->root != root) job_->progress->cancel = true;
}

void FullLoader::start(Job j) {
    if (th_.joinable()) th_.join();
    job_ = std::move(j);
    changed_();
    const ex::FullLoadPlan plan = job_->plan;
    const auto prog = job_->progress;
    th_ = std::thread([this, plan, prog] {
        std::string err;
        if (const char* e = Env::value("LAMINA_SLOW_FULL_LOAD"))     // (tests: a load that takes a while)
            std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(e)));
        try {
            ex::load_full(plan, *prog);
        } catch (const lamina::Cancelled&) {
        } catch (const std::exception& e) {         // a vanished disk: the planes read stay
            err = e.what();
        }
        QMetaObject::invokeMethod(ctx_, [this, err] { loaded(err); }, Qt::QueuedConnection);
    });
}

void FullLoader::loaded(const std::string& err) {
    if (th_.joinable()) th_.join();
    if (job_ && job_->preload) {
        if (!job_->progress->cancel) preloaded_.insert(job_->plan.key);     // (done or failed: not again)
    } else {
        last_error = err;
    }
    job_.reset();
    std::optional<Job> nxt = std::move(next_);
    next_.reset();
    if (nxt && !shut_) {
        start(std::move(*nxt));
        return;
    }
    if (nxt) ex::end_loading(nxt->plan);
    changed_();
}

}  // namespace lamina::app
