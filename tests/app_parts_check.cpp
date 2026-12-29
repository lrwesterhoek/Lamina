// Two parts of the app that several of its panels share, without Qt: the thread that makes the newest job (src/app/worker.h),
// and the finds of an overlay's searches with the one searched for ahead (src/app/overlay_finds.h).
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "overlay_finds.h"
#include "worker.h"

using namespace lamina::app;
using namespace std::chrono_literals;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("   %s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}

// the window's thread: what is handed over waits here until it is taken
struct Window {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::function<void()>> calls;
    std::function<void(std::function<void()>)> back() {
        return [this](std::function<void()> f) {
            {
                std::lock_guard<std::mutex> l(m);
                calls.push_back(std::move(f));
            }
            cv.notify_all();
        };
    }
    bool wait(size_t n) {                       // until so many wait
        std::unique_lock<std::mutex> l(m);
        return cv.wait_for(l, 20s, [&] { return calls.size() >= n; });
    }
    void take(size_t n) {
        for (; n > 0; n--) {
            wait(1);
            std::function<void()> f;
            {
                std::lock_guard<std::mutex> l(m);
                if (calls.empty()) return;
                f = std::move(calls.front());
                calls.pop_front();
            }
            f();
        }
    }
};

struct Job {
    int id = 0;
    bool long_one = false, fails = false;       // one that ends only when it is given up; one that throws
};

static void workers() {
    Window w;
    std::mutex m;
    std::vector<int> made, taken;
    std::atomic<bool> begun{false};
    const auto make = [&](const Job& j, const std::atomic<bool>& halt) {
        {
            std::lock_guard<std::mutex> l(m);
            made.push_back(j.id);
        }
        begun = true;
        for (const auto until = std::chrono::steady_clock::now() + 20s; j.long_one && std::chrono::steady_clock::now() < until;) {
            lamina::stop_if_cancelled();        // (what a read or a pass asks: cancel.h)
            std::this_thread::sleep_for(1ms);
        }
        if (j.fails) throw std::runtime_error("no such file");
        return halt ? -1 : 10 * j.id;
    };
    const auto take = [&](const Job& j, int& what) { taken.push_back(j.id), taken.push_back(what); };
    const auto wait_begun = [&] {
        while (!begun) std::this_thread::sleep_for(1ms);
        begun = false;
    };
    {
        Worker<Job, int> k(w.back(), make, take);
        check(!k.any(), "a worker without a job is idle");
        k.only({1, true});
        wait_begun();
        k.only({2});
        k.only({3});
        w.take(2);                              // (the given up one's end, and the newest's)
        check(taken == std::vector<int>{3, 30}, "the newest job alone is handed over; one being made stops");
        check(made == std::vector<int>{1, 3} && !k.any(), "a job that waited behind it was never made");

        taken.clear(), made.clear();
        k.only({4});
        w.wait(1);
        k.only({5});
        w.take(2);
        check(taken == std::vector<int>{5, 50}, "what was made of a job given up before it was handed over is dropped");

        taken.clear();
        k.next({6}), k.next({7, false, true}), k.next({8});
        check(k.any([](const Job& j) { return j.id == 8; }) && !k.any([](const Job& j) { return j.id == 9; }), "it says which jobs are to come");
        w.take(3);
        check(taken == std::vector<int>{6, 60, 7, 0, 8, 80}, "one after the other; a job that throws made the empty value");

        taken.clear(), made.clear();
        begun = false;
        k.next({9, true});
        wait_begun();
        k.next({9}), k.next({10}), k.next({11});
        k.turn([](const Job& j, bool begun) { return begun ? j.id == 9 : j.id == 11; });
        check(taken.empty() && k.any([](const Job& j) { return j.id == 9; }) && !k.any([](const Job& j) { return j.id == 10; }),
              "a turn elsewhere: the one being made goes on where it is of use, those waiting that are not go");
        k.turn([](const Job& j, bool) { return j.id == 11; });
        w.take(2);
        check(taken == std::vector<int>{11, 110} && made == std::vector<int>{9, 11}, "... and the rest is made");

        taken.clear();
        k.only({12});
        w.wait(1);
        begun = false;
        k.next({13, true}), k.next({14});
        wait_begun();
    }
    check(true, "a worker ends while it makes a job that others wait behind");
    while (!w.calls.empty()) w.take(1);
    check(taken.empty() && made.back() == 13, "... and nothing is handed over after that");
}

static void finds() {
    using Finds = OverlayFinds<int>;
    std::string shown = "map";
    Finds f([&] { return shown; });
    const auto find = [](int v, double bytes) { return Finds::Find{std::make_shared<int>(v), "", bytes}; };
    f.keep("map", find(1, 0.4 * kKeptSearchBytes));
    f.keep("a", find(2, 0.3 * kKeptSearchBytes));
    f.keep("b", find(3, 0.2 * kKeptSearchBytes));
    f.show("a");
    f.keep("c", find(4, 0.3 * kKeptSearchBytes));
    check(f.has("map") && f.has("a") && !f.has("b") && f.has("c") && f.held() <= kKeptSearchBytes, "over the limit the one shown longest ago goes, not the map's own");

    struct Want {
        std::string key;
    };
    std::vector<std::string> started;
    int stops = 0;
    const std::vector<Want> next{{"a"}, {"b"}, {"d"}, {"e"}};
    const auto search = std::make_shared<OverlaySearch>();
    const auto start = [&](const Want& w) { started.push_back(w.key), f.begin(search, w.key, std::make_shared<Finds::Find>()); };
    const auto stop = [&] { stops++, f.stop(); };
    check(f.look_ahead(next, stop, start) && started == std::vector<std::string>{"d"}, "ahead: the likeliest that is not there, nor went for another");
    check(f.look_ahead(next, stop, start) && started.size() == 1 && stops == 0, "... goes on while it is likely");
    check(f.look_ahead(std::vector<Want>{{"e"}}, stop, start) && started.back() == "e" && stops == 1 && search->stop, "... and stops for another map's");
    f.another_map();
    f.stop();
    check(f.look_ahead(next, stop, start) && started.back() == "b", "a new map: those let go of are looked for again");

    // the ways a search ends
    int again = 0;
    const auto over = [&](const std::shared_ptr<OverlaySearch>& s, const std::string& why = "") {
        return f.over(s, [&] { return why; }, [&](bool) { again++; });
    };
    check(!over(std::make_shared<OverlaySearch>()) && again == 0, "one that is not going any more says nothing");
    const auto fail = [&](const std::string& key, bool ahead, OverlaySearch::End end) {
        f.stop();
        const auto s = std::make_shared<OverlaySearch>();
        s->end = end, s->error = "why";
        if (ahead) f.look_ahead(std::vector<Want>{{key}}, stop, [&](const Want& w) { f.begin(s, w.key, std::make_shared<Finds::Find>()); });
        else f.begin(s, key, std::make_shared<Finds::Find>());
        return s;
    };
    if (over(fail("x", true, OverlaySearch::End::failed))) f.finish();
    check(!f.has("x") && !f.look_ahead(std::vector<Want>{{"x"}}, stop, start), "one ahead that failed says nothing, and is not tried ahead again");
    if (over(fail("x", false, OverlaySearch::End::failed))) f.finish();
    check(f.has("x") && f.get("x")->error == "why" && !f.going(), "one asked for that failed says why");
    f.forget_errors();
    check(!f.has("x") && f.has("map"), "... until it is asked for anew");
    if (over(fail("y", true, OverlaySearch::End::no_room))) f.finish();
    check(!f.has("y") && !f.look_ahead(std::vector<Want>{{"y"}}, stop, start), "one ahead without room is put off");
    const auto s = fail("z", true, OverlaySearch::End::no_room);
    f.ask_for_it();
    check(f.waited_for() && !over(s) && again == 1, "... and starts again once somebody asks for it");
    check(!over(fail("z", false, OverlaySearch::End::memory_short)) && again == 2, "memory short, and the person says yes: again");
    const auto no = fail("z", false, OverlaySearch::End::memory_short);
    check(over(no, "Not started") && again == 2 && no->error == "Not started", "... says no: why not");
    f.stop();

    const int64_t freed = f.let_go();
    check(f.has("map") && !f.has("a") && !f.has("c") && std::abs(double(freed) - 0.6 * kKeptSearchBytes) < 2, "short of memory: all but the map's own go");
}

int main() {
    workers();
    finds();
    if (fails) std::printf("%d failed\n", fails);
    return fails ? 1 : 0;
}
