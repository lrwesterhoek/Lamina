// The overlays' searches away from the window's thread: see overlay_search.h.
#include "overlay_search.h"

#include <QMessageBox>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>

#include "../posix_compat.h"
#ifndef _WIN32
#include <poll.h>
#include <unistd.h>
#endif

#include "../analysis/explore/explore_data.h"
#include "../analysis/runs/machine.h"
#include "../analysis/base/proc.h"
#include "../analysis/base/util.h"
#include "../memory_budget.h"
#include "explore_voids_ui.h"

namespace lamina::app {

namespace {
constexpr double kHeadroomGb = memory_budget::kHeadroom / gb::kMemory;
constexpr double kStatusS = 10;            // the longest a question about a kept result may take

// the last line that says something ('' for none)
std::string last_line(const std::string& s) {
    size_t e = s.size();
    while (e > 0 && (s[e - 1] == '\n' || s[e - 1] == '\r' || s[e - 1] == ' ')) e--;
    const size_t k = e ? s.rfind('\n', e - 1) : std::string::npos;
    return k == std::string::npos ? s.substr(0, e) : s.substr(k + 1, e - k - 1);
}
}  // namespace

std::string needs_text(double need_gb, double free_gb) {
    const std::string need = gb::memory(need_gb * gb::kMemory);
    return "This needs " + (need[0] == '<' ? "" : std::string("about ")) + need + " and " + gb::memory(free_gb * gb::kMemory) + " is free";
}

MemoryNow memory_now_with_runs() {
    MemoryNow m;
    if (const auto procs = machine::dtfe_processes(); !procs.runs.empty()) m.run = procs.runs.front().name;
    m.free_gb = machine::memory_status().free_gb;
    return m;
}

bool memory_fits(std::optional<double> need_gb, const MemoryNow& now, bool ahead) {
    return need_gb && now.free_gb && *need_gb <= *now.free_gb - (ahead || !now.run.empty() ? kHeadroomGb : 0.0);
}

std::string memory_question(QWidget* owner, const std::string& title, std::optional<double> need_gb, const MemoryNow& now,
                            const std::function<bool(const std::string&, const std::string&)>& confirm) {
    const bool beside = !now.run.empty(), known = need_gb && now.free_gb;
    if (memory_fits(need_gb, now) || (!beside && !known)) return "";
    std::string text = known ? needs_text(*need_gb, *now.free_gb) : "";
    if (beside) text = now.run + " is running" + (known ? ". " + text + "; the run may be killed." : " and may be killed if memory runs out.");
    else text += ".";
    text += " Start anyway?";
    const bool yes = heavy_ok_test_answer ? heavy_ok_test_answer(title, text)
                     : confirm            ? confirm(title, text)
                                          : QMessageBox::question(owner, QString::fromStdString(title),
                                                                  QString::fromStdString(text)) == QMessageBox::Yes;
    if (yes) return "";
    return beside ? "not started beside the run: tick again to start" : "not started, memory is short: tick again to start";
}

OverlaySearcher::~OverlaySearcher() {
    {
        std::lock_guard<std::mutex> l(m_);
        quit_ = true;
        asked_.clear();
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void OverlaySearcher::start(std::shared_ptr<OverlaySearch> s) {
    {
        std::lock_guard<std::mutex> l(m_);
        asked_.push_back(std::move(s));
        if (!th_.joinable()) th_ = std::thread([this] { loop(); });
    }
    cv_.notify_all();
}

void OverlaySearcher::loop() {
    for (;;) {
        std::shared_ptr<OverlaySearch> s;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return quit_ || !asked_.empty(); });
            if (quit_) return;
            s = std::move(asked_.front());
            asked_.pop_front();
        }
        if (s->stop) continue;
        const int before = s->ahead ? lower_thread_qos() : -1;
        try {
            run(*s);
        } catch (const std::exception& e) {
            s->end = OverlaySearch::End::failed;
            s->error = e.what();
        }
        restore_thread_qos(before);
        if (gone(*s)) continue;
        QMetaObject::invokeMethod(this, [this, s] {
            if (!s->stop && ended) ended(s);
        }, Qt::QueuedConnection);
    }
}

// argv run to its end: its exit status and stdout, its stderr's lines handed to 'said' as they come; nullopt when the
// search was stopped, or it took longer than most_s (0: any time): the program is killed then, and waited for
std::optional<int> OverlaySearcher::run_program(const OverlaySearch& s, const std::vector<std::string>& argv, std::string& out,
                                                const std::function<void(const std::string&)>& said, double most_s) {
    ChildSpec spec;
    spec.argv = argv;
    spec.env = &s.env;
    spec.search_path = true;
    spec.pipe_stdout = spec.pipe_stderr = true;
    Child c(spec);
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(most_s);
    std::string line;
    std::vector<char> b(1 << 18);
    struct pollfd fds[2];
    fds[0].fd = c.out_fd(), fds[1].fd = c.err_fd();
    bool open[2] = {true, true};
    while (open[0] || open[1]) {
        if (gone(s) || (most_s > 0 && std::chrono::steady_clock::now() > until)) {
            c.signal(SIGKILL);
            for (int i = 0; i < 600 && !quit_ && !c.wait_for(0.05); i++) {}   // (its memory is given back before the next one starts)
            return std::nullopt;
        }
        struct pollfd now[2];
        int which[2], n = 0;
        for (int i = 0; i < 2; i++)
            if (open[i]) now[n] = fds[i], now[n].events = POLLIN, now[n].revents = 0, which[n++] = i;
        if (::poll(now, static_cast<unsigned long>(n), 30) <= 0) continue;     // (30 ms: how soon a stop is seen)
        for (int i = 0; i < n; i++) {
            if (!now[i].revents) continue;
            const auto k = ::read(now[i].fd, b.data(), static_cast<unsigned>(b.size()));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) {
                open[which[i]] = false;
            } else if (which[i] == 0) {
                out.append(b.data(), size_t(k));
            } else {
                line.append(b.data(), size_t(k));
                size_t a = 0;
                for (size_t e; (e = line.find('\n', a)) != std::string::npos; a = e + 1)
                    if (said) said(line.substr(a, e - a));
                line.erase(0, a);
            }
        }
    }
    if (!line.empty() && said) said(line);
    return c.wait();
}

void OverlaySearcher::run(OverlaySearch& s) {
    std::optional<bool> kept;                  // whether its result is on disk (asked at most once)
    const auto on_disk = [&] {
        if (!kept) {
            std::vector<std::string> argv = s.argv;
            argv.push_back("--status");
            std::string out;
            const auto code = run_program(s, argv, out, nullptr, kStatusS);
            kept = code && out.find("\"cached\"") != std::string::npos;
        }
        return *kept;
    };
    if (!s.agreed) {
        s.memory = memory_now_with_runs();
        const bool fits = memory_fits(s.need_gb, s.memory, s.ahead), beside = !s.memory.run.empty();
        if (s.ahead ? beside || !fits : !fits && (beside || (s.need_gb && s.memory.free_gb)) && !on_disk()) {
            s.end = s.ahead ? OverlaySearch::End::no_room : OverlaySearch::End::memory_short;
            return;
        }
    }
    if (s.rest_ms > 0 && !gone(s) && !on_disk()) {
        const auto from = s.asked + std::chrono::milliseconds(s.rest_ms);
        while (!gone(s) && std::chrono::steady_clock::now() < from) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (gone(s)) return;
    const std::string tag = "lamina " + s.command + ": ", progress = tag + "progress ";
    std::string out, err;                      // (err: the last line that is no progress)
    std::optional<int> code;
    try {
        code = run_program(s, s.argv, out, [&](const std::string& line) {
            if (line.rfind(progress, 0) != 0) {
                if (!last_line(line).empty()) err = last_line(line);
                return;
            }
            double f = 0, secs = 0;
            char step[64] = {};
            const int n = std::sscanf(line.c_str() + progress.size(), "%lf %63s (%lf s)", &f, step, &secs);
            if (n >= 1) s.share = std::clamp(f, 0.0, 1.0);
            if (n == 3 && s.read_share < 0 && std::string(step) == "read") s.read_s = secs, s.read_share = f;
        }, 0);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("the search did not start: ") + e.what());
    }
    if (!code) return;
    if (*code != 0 || last_line(out).empty())
        throw std::runtime_error(err.empty() ? "the search failed (code " + std::to_string(std::abs(*code)) + ")"
                                             : err.rfind(tag, 0) == 0 ? err.substr(tag.size()) : err);
    {
        std::string line = last_line(out);     // (the whole answer: up to some 100 MB, held once)
        out = std::string();
        s.read(line);
    }
    s.end = OverlaySearch::End::read;
}

}  // namespace lamina::app
