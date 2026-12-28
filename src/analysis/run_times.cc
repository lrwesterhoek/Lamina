#include "run_times.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>

#include <boost/json.hpp>

#include "../engine_note.h"
#include "../posix_compat.h"
#include "util.h"

namespace fs = std::filesystem;
namespace json = boost::json;

namespace lamina::times {

namespace {

constexpr double kSameSize = 0.1;        // sizes within 10% count as the same
constexpr double kLargestScale = 64;     // no time from a run more than this much smaller or larger
constexpr double kStartUp = 2;           // s: a shorter run is mostly start-up and says nothing about a larger one
constexpr size_t kRuns = 3;

std::string store_path() { return cache_root() + "/run-times.jsonl"; }

// the parts of "<processor>, <n> cores, <n> GB"
std::vector<std::string> parts_of(const std::string& machine) {
    std::vector<std::string> out;
    size_t a = 0;
    for (size_t b; (b = machine.find(", ", a)) != std::string::npos; a = b + 2) out.push_back(machine.substr(a, b - a));
    out.push_back(machine.substr(a));
    return out;
}

// (a run held to fewer cores counts only those: its run mode is one of its settings)
bool is_here(const std::string& machine) {
    const auto a = parts_of(machine), b = parts_of(this_machine());
    return a.size() == 3 && b.size() == 3 && a[0] == b[0] && a[2] == b[2] && std::atoi(a[1].c_str()) <= std::atoi(b[1].c_str());
}

// How much larger a is than b; both 0: 1. One not known: 1 for the same simulation, else 0 (no comparison).
double ratio(double a, double b, bool same_what) {
    if (a > 0 && b > 0) return a / b;
    return (a <= 0 && b <= 0) || same_what ? 1 : 0;
}

struct Similar {
    const Timing* run;
    double scale;       // the time wanted over this run's
    double distance;    // |ln| of the two size ratios
    bool same;
};

// The last runs an expected time comes from, oldest first; empty when none compares.
std::vector<Similar> similar(const std::vector<Timing>& runs, const Timing& wanted) {
    const std::set<std::string> fields(wanted.fields.begin(), wanted.fields.end());
    std::vector<const Timing*> pool;
    bool named = false;
    for (const auto& r : runs) {
        if (r.kind != wanted.kind || r.like != wanted.like || !(r.seconds > 0)) continue;
        if (!fields.empty() && std::set<std::string>(r.fields.begin(), r.fields.end()) != fields) continue;
        pool.push_back(&r);
        named = named || !r.engine.empty();
    }
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const Timing* r) {
        return (named && r->engine.empty()) || ((named || !r->machine.empty()) && !is_here(r->machine));
    }), pool.end());
    std::stable_sort(pool.begin(), pool.end(), [](const Timing* a, const Timing* b) { return a->when < b->when; });
    std::vector<Similar> out;
    double nearest = 0;
    for (const Timing* r : pool) {
        const bool what = !wanted.what.empty() && r->what == wanted.what;
        const double p = ratio(wanted.particles, r->particles, what), c = ratio(wanted.cells, r->cells, what);
        if (!(p > 0) || !(c > 0)) continue;
        // The time is taken as half for the particles (reading, the tessellation) and half for the cells (the
        // deposit, writing), each in proportion to their number; where one plays no part, the other alone.
        const bool by_p = wanted.particles > 0 || r->particles > 0, by_c = wanted.cells > 0 || r->cells > 0;
        const double scale = by_p && by_c ? (p + c) / 2 : by_p ? p : c;
        const bool same = std::fabs(std::log(p)) < kSameSize && std::fabs(std::log(c)) < kSameSize;
        if (!same && (scale > kLargestScale || scale < 1 / kLargestScale || (scale > 1 && r->seconds < kStartUp))) continue;
        out.push_back({r, scale, same ? 0 : std::fabs(std::log(p)) + std::fabs(std::log(c)), same});
        nearest = out.size() == 1 ? out.back().distance : std::min(nearest, out.back().distance);
    }
    const auto keep = [&out](auto&& wanted_run) {
        out.erase(std::remove_if(out.begin(), out.end(), [&](const Similar& s) { return !wanted_run(s); }), out.end());
    };
    keep([&](const Similar& s) { return s.distance <= nearest + 0.01; });
    const std::string engine = out.empty() ? "" : out.back().run->engine;       // (the newest run of that size)
    keep([&](const Similar& s) { return s.run->engine == engine; });
    if (out.size() > kRuns) out.erase(out.begin(), out.end() - long(kRuns));
    return out;
}

std::string text_of(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v && v->is_string() ? std::string(v->as_string()) : "";
}
double number_of(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v && v->is_number() ? v->to_number<double>() : 0;
}

}  // namespace

void Summary::read(const std::string& line) {
    const size_t a = line.find_first_not_of(" \t"), colon = line.find(':');
    if (a == std::string::npos || colon == std::string::npos) return;
    if (line.compare(a, 17, "peak memory (RSS)") == 0) peak_gb = std::max(peak_gb, std::atof(line.c_str() + colon + 1));
    if (line.compare(a, 7, "engine ") != 0) return;
    const size_t b = line.find_first_not_of(" \t", colon + 1), e = line.find_last_not_of(" \t\r\n");
    if (engine.empty() && b != std::string::npos && std::count(line.begin() + long(b), line.end(), ',') == 2) engine = line.substr(b, e + 1 - b);
}

const std::string& this_machine() {
    static const std::string m = engineNote::machine(usable_threads(), physical_memory_bytes());
    return m;
}

double own_peak_gb(bool children) {
    struct rusage ru {};
#ifdef RUSAGE_CHILDREN
    if (getrusage(children ? RUSAGE_CHILDREN : RUSAGE_SELF, &ru) != 0) return 0;
#else
    if (children || getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#endif
#ifdef __APPLE__
    return double(ru.ru_maxrss) / double(1 << 30);
#else
    return double(ru.ru_maxrss) / double(1 << 20);
#endif
}

void record(Timing t) {
    if (!(t.seconds > 0)) return;
    json::object o{{"kind", t.kind}, {"like", t.like}, {"what", t.what}, {"engine", t.engine}, {"machine", this_machine()},
                   {"particles", t.particles}, {"cells", t.cells}, {"seconds", std::max(0.01, std::round(t.seconds * 100) / 100)},
                   {"peak_gb", std::round(t.peak_gb * 1000) / 1000}, {"when", double(std::time(nullptr))}};
    json::array f;
    for (const auto& x : t.fields) f.emplace_back(x);
    o["fields"] = std::move(f);
    const std::string line = json::serialize(o) + "\n", path = store_path();
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return;
    [[maybe_unused]] const auto written = ::write(fd, line.data(), line.size());
    ::close(fd);
}

std::vector<Timing> recorded() {
    static std::mutex lock;
    static std::vector<Timing> kept;
    static std::string kept_path;
    static FileStamp kept_stamp;
    const std::string path = store_path();
    const FileStamp stamp = file_stamp(path);
    if (!stamp.ok()) return {};
    std::lock_guard<std::mutex> l(lock);
    if (path == kept_path && stamp.size == kept_stamp.size && stamp.mtime_ns == kept_stamp.mtime_ns) return kept;
    std::vector<Timing> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        boost::system::error_code bad;
        const json::value v = json::parse(line, bad);
        if (bad || !v.is_object()) continue;       // (a line cut short, or a later version's)
        const auto& o = v.get_object();
        Timing t;
        t.kind = text_of(o, "kind"), t.like = text_of(o, "like"), t.what = text_of(o, "what");
        t.engine = text_of(o, "engine"), t.machine = text_of(o, "machine");
        t.particles = number_of(o, "particles"), t.cells = number_of(o, "cells");
        t.seconds = number_of(o, "seconds"), t.peak_gb = number_of(o, "peak_gb"), t.when = number_of(o, "when");
        if (const json::value* f = o.if_contains("fields"); f && f->is_array())
            for (const auto& x : f->get_array())
                if (x.is_string()) t.fields.emplace_back(x.get_string());
        out.push_back(std::move(t));
    }
    kept = out, kept_path = path, kept_stamp = stamp;
    return out;
}

std::optional<Expected> expect(const std::vector<Timing>& runs, const Timing& wanted) {
    const auto used = similar(runs, wanted);
    if (used.empty()) return std::nullopt;
    Expected e;
    std::vector<double> s;
    for (const auto& u : used) {
        s.push_back(u.same ? u.run->seconds : u.run->seconds * u.scale);
        e.rough = e.rough || !u.same;
        e.peak_gb = std::max(e.peak_gb, u.run->peak_gb);
    }
    std::sort(s.begin(), s.end());
    const size_t m = s.size() / 2;
    e.seconds = s.size() % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
    e.runs = int(s.size());
    return e;
}

std::optional<Expected> expect(const Timing& wanted) { return expect(recorded(), wanted); }

std::optional<double> similar_peak_gb(const std::vector<Timing>& runs, const Timing& wanted) {
    double peak = 0;
    for (const auto& u : similar(runs, wanted))
        if (u.same) peak = std::max(peak, u.run->peak_gb);
    return peak > 0 ? std::optional<double>(peak) : std::nullopt;
}

std::string steps_after(bool mean_field, const std::string& extra, const std::string& coarse, const std::string& bricks, bool voids,
                        const std::string& tng, const std::string& tables) {
    std::string out;
    const auto add = [&](bool on, const std::string& step) {
        if (on) out += (out.empty() ? "" : ", ") + step;
    };
    add(mean_field, "mean-field grids");
    add(!extra.empty(), extra);
    add(coarse != "0", coarse == "rest" ? "their coarse copies" : "coarse copies");
    add(bricks != "0", bricks == "all" ? "fast-read copies of all" : bricks == "rest" ? "their fast-read copies" : "fast-read copies");
    add(voids, "voids");
    add(!tng.empty(), tng);
    add(!tables.empty(), tables);
    return out;
}

Timing smoothed_search(const std::string& kind, int64_t n, double sigma_cells, const std::string& how) {
    Timing t;
    t.kind = kind;
    t.like = how + (how.empty() ? "" : ", ") +
             (sigma_cells >= 8 ? "smoothed over 8 cells or more" : "smoothed over " + std::to_string(std::max(1L, std::lround(sigma_cells))) + " cells");
    t.cells = double(n) * double(n) * double(n);
    return t;
}

Timing simulation(const std::string& how, double particles, double mesh, double z) {
    Timing t;
    t.kind = "simulation";
    char end[32];
    std::snprintf(end, sizeof end, ", to z = %.2g", std::fabs(z) < 1e-6 ? 0. : z);
    t.like = how + end;
    t.particles = particles, t.cells = mesh * mesh * mesh;
    return t;
}

std::string stack_route(bool exact, bool one_sweep, bool gpu, const std::string& run_mode) {
    return std::string(!exact ? "points" : one_sweep ? "one sweep" : gpu ? "runs of slices, GPU" : "runs of slices") + ", " + run_mode;
}

std::string duration(double sec) {
    sec = std::max(0.0, sec);
    char b[64];
    if (sec < 90) std::snprintf(b, sizeof b, "%d s", sec < 10 ? std::max(1, int(std::nearbyint(sec))) : int(std::nearbyint(sec / 5)) * 5);
    else if (sec < 5400) std::snprintf(b, sizeof b, "%d min", int(std::nearbyint(sec / 60)));
    else if (sec < 36000) std::snprintf(b, sizeof b, "%.1f h", sec / 3600);
    else if (sec < 172800) std::snprintf(b, sizeof b, "%d h", int(std::nearbyint(sec / 3600)));
    else std::snprintf(b, sizeof b, "%.1f days", sec / 86400);
    return b;
}

std::string about(const Expected& e, const char* sign) {
    return e.rough ? "~" + duration(e.seconds) + ", rough" : sign + duration(e.seconds);
}

}  // namespace lamina::times
