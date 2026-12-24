// Which of a job's snapshots a run leaves as they are (see jobs.h): asked from its own driver in a dry run, one answer
// kept per question.
#include "../posix_compat.h"

#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#include "jobs.h"
#include "jobs_detail.h"
#include "proc.h"

#ifndef _WIN32
extern char** environ;
#endif

namespace lamina::jobs {

using namespace detail;

namespace {
constexpr double kAnswerSeconds = 60.0;                 // (a disk that sleeps takes a while)
constexpr std::chrono::seconds kAskAgain{30};           // after a dry run that failed
struct Question {
    std::string key, about;                             // all the answer depends on; the snapshots it is about
    std::vector<std::string> argv, env;
};
struct Answer {
    bool known = false;                                 // else the dry run failed or took too long
    std::set<int64_t> same;
    std::chrono::steady_clock::time_point at;
};
struct Answers {
    std::mutex guard;
    std::map<std::string, Answer> kept;
    std::deque<Question> waiting;
    std::string under_way;                              // the key of the question a thread is on
    bool thread = false;
    std::function<void()> told;                         // set: questions go to the thread, which calls this after each
};
Answers& answers() {
    static auto* const a = new Answers;                 // (never destroyed: the thread may outlive main)
    return *a;
}

Answer ask(const Question& q) {
    Answer a;
    const auto said = runlog::capture(q.argv, kAnswerSeconds, &q.env);
    a.known = said && said->first == 0;
    a.at = std::chrono::steady_clock::now();
    std::istringstream lines(a.known ? said->second : "");
    int64_t snap = -1;
    const auto starts = [](const std::string& line, const char* with) { return line.rfind(with, 0) == 0; };
    for (std::string line; std::getline(lines, line);) {
        // the pipeline: '-- snap 99: ... up to date ..., skipping compute'
        if (starts(line, "-- snap ") && line.find("skipping compute") != std::string::npos)
            a.same.insert(std::strtoll(line.c_str() + 8, nullptr, 10));
        // the grids: 'Processing snapshot 099...', then '  Up to date: ...'
        if (starts(line, "Processing snapshot ")) snap = std::strtoll(line.c_str() + 20, nullptr, 10);
        if (starts(line, "  Up to date: ") && snap >= 0) a.same.insert(snap);
    }
    return a;
}

void keep_answer(Answers& all, const std::string& key, Answer a) {   // (all.guard held)
    if (all.kept.size() > 200) all.kept.clear();
    all.kept[key] = std::move(a);
}

void answer_waiting() {
    Answers& all = answers();
    std::unique_lock<std::mutex> lock(all.guard);
    while (!all.waiting.empty()) {
        const Question q = std::move(all.waiting.front());
        all.waiting.pop_front();
        all.under_way = q.key;
        lock.unlock();
        Answer a;
        try {
            a = ask(q);
        } catch (...) {
            a.at = std::chrono::steady_clock::now();
        }
        lock.lock();
        keep_answer(all, q.key, std::move(a));
        all.under_way.clear();
        const auto told = all.told;
        lock.unlock();
        if (told) told();
        lock.lock();
    }
    all.thread = false;
}
}  // namespace

void count_in_background(std::function<void()> told) {
    const std::lock_guard<std::mutex> lock(answers().guard);
    answers().told = std::move(told);
}

UpToDate detail::ask_up_to_date(const std::string& about, const std::vector<std::string>& argv, Env env, const std::string& state) {
    env.set("DRY_RUN", "1");
    Question q;
    q.about = about;
    q.key = state;
    for (const auto& a : argv) q.key += '\n' + a;
    for (const auto& [k, v] : env.items()) q.key += '\n' + k + '=' + v;
    Answers& all = answers();
    std::unique_lock<std::mutex> lock(all.guard);
    if (const auto it = all.kept.find(q.key); it != all.kept.end())
        if (it->second.known || std::chrono::steady_clock::now() - it->second.at < kAskAgain)
            return {it->second.known, false, it->second.same};
    q.argv = argv;
    for (char** e = environ; e && *e; e++) {
        const std::string entry(*e);
        if (!env.has(entry.substr(0, entry.find('=')))) q.env.push_back(entry);
    }
    for (const auto& [k, v] : env.items()) q.env.push_back(k + "=" + v);
    if (!all.told) {
        lock.unlock();
        const Answer a = ask(q);
        lock.lock();
        keep_answer(all, q.key, a);
        return {a.known, false, a.same};
    }
    if (all.under_way == q.key) return {false, true, {}};
    // (settings that have changed since are not asked about any more)
    std::erase_if(all.waiting, [&](const Question& w) { return w.about == q.about; });
    all.waiting.push_back(std::move(q));
    if (!all.thread) {
        all.thread = true;
        std::thread(answer_waiting).detach();
    }
    return {false, true, {}};
}

std::string detail::file_stamp(const std::string& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) return "-";
    const auto when = std::filesystem::last_write_time(path, ec);
    return std::to_string(size) + "/" + std::to_string(static_cast<long long>(when.time_since_epoch().count()));
}

ToCompute RunSpec::to_compute() const {
    ToCompute out;
    const std::set<int64_t> all(snapshots.begin(), snapshots.end());
    out.total = int64_t(all.size());
    RunSpec done = *this;                               // (those a manifest records a run of)
    done.snapshots.clear();
    std::string state;
    if (!start_over && !is_stack())
        for (const int64_t n : all) {
            const std::string folder = join(sim_path(), "snapdir_" + snap3(n)), name = estimator_ == "ps" ? output_prefix : "output";
            if (!is_file(join(folder, name + ".manifest.json"))) continue;
            done.snapshots.push_back(n);
            state += file_stamp(join(folder, "combined_" + snap3(n) + ".hdf5")) + ' ';
            std::map<std::string, std::string> files;
            std::error_code ec;
            for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
                if (const std::string f = it->path().filename().generic_string(); f.rfind(name + ".", 0) == 0)
                    files[f] = file_stamp(it->path().generic_string());
            for (const auto& [f, stamp] : files) state += f + ' ' + stamp + ' ';
        }
    UpToDate said;
    if (!done.snapshots.empty()) {
        const std::string& repo = places().repo;
        for (const auto& p : {join(sim_path(), "combined_ics.hdf5"), slice_plane, join(repo, "lamina"),
                              join(repo, binary_name(estimator_, job_precision(*this), 3))})
            state += file_stamp(p) + ' ';
        const auto [argv, env] = done.command();
        said = ask_up_to_date("grids\n" + sim_path(), argv, env, state);
        if (!said.known) out.unsure.insert(done.snapshots.begin(), done.snapshots.end());
        out.asking = said.asking;
    }
    for (const int64_t n : all)
        if (!said.same.count(n)) out.todo.push_back(n);
    return out;
}

Problems overwrite_problems(const std::string& sim, const std::string& data_root, const std::string& root_name, const ToCompute& c,
                            bool named) {
    std::vector<int64_t> snaps;
    std::set<int64_t> sides;
    for (const int64_t n : c.todo) {
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(join(sim_dir(sim, data_root), "snapdir_" + snap3(n) + "/" + root_name + ".a_den"), ec);
        if (ec || !bytes || c.unsure.count(n)) continue;
        snaps.push_back(n);
        int64_t side = 0;                               // (single or double values; 0: no cube)
        for (const double value : {4., 8.})
            if (const int64_t k = std::llround(std::cbrt(double(bytes) / value)); double(k) * double(k) * double(k) * value == double(bytes)) side = k;
        sides.insert(side);
    }
    if (snaps.empty()) return {};
    const std::string size = sides.size() == 1 && *sides.begin() > 0 ? std::to_string(*sides.begin()) + kCube + " " : "";
    return {{"warning", (named ? sim + " " : snaps.size() == 1 ? "Snapshot " : "Snapshots ") + snaps_text(snaps) + ": the run overwrites " +
                            (snaps.size() == 1 ? "its " : "their ") + size + "grids"}};
}

}  // namespace lamina::jobs
