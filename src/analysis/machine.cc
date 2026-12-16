// This machine now: memory, the DTFE binaries alive and the runs they are (see machine.h).
#include "machine.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

#include "util.h"
#include "../env_knobs.h"

namespace lamina::machine {

using runlog::py_space;
using runlog::py_strip;

namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return is_digit(c); });
}
// Python's \w for one byte of UTF-8 text: ASCII letters, digits, '_', and any byte of a non-ASCII character
bool word(char c) {
    const auto u = static_cast<unsigned char>(c);
    return u >= 0x80 || std::isalnum(u) || c == '_';
}

// str.split(None, maxsplit): the last part keeps its trailing whitespace
std::vector<std::string> split_max(const std::string& s, size_t maxsplit) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();
    while (true) {
        while (i < n && py_space(s[i])) i++;
        if (i >= n) break;
        if (out.size() == maxsplit) {
            out.push_back(s.substr(i));
            break;
        }
        size_t j = i;
        while (j < n && !py_space(s[j])) j++;
        out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

std::string text_of(const std::optional<std::pair<int, std::string>>& r) {
    return r ? runlog::utf8_replace(r->second) : std::string();
}

std::string join_pids(const std::vector<int64_t>& pids) {
    std::string s;
    for (size_t k = 0; k < pids.size(); k++) s += (k ? "," : "") + std::to_string(pids[k]);
    return s;
}

// a whole-word option: (^|\s)TOKEN(\s|$) anywhere in the line
bool has_token(const std::string& s, const std::string& token) {
    for (size_t k = s.find(token); k != std::string::npos; k = s.find(token, k + 1)) {
        const bool before = k == 0 || py_space(s[k - 1]);
        const size_t e = k + token.size();
        const bool after = e == s.size() || py_space(s[e]);
        if (before && after) return true;
    }
    return false;
}

// /dtfe-zoom-[^/\s]*/zoom(\s|$): the app's exact-zoom output root
bool has_zoom_root(const std::string& s) {
    static const std::string head = "/dtfe-zoom-";
    for (size_t k = s.find(head); k != std::string::npos; k = s.find(head, k + 1)) {
        size_t j = k + head.size();
        while (j < s.size() && s[j] != '/' && !py_space(s[j])) j++;
        if (s.compare(j, 5, "/zoom") != 0) continue;
        const size_t e = j + 5;
        if (e == s.size() || py_space(s[e])) return true;
    }
    return false;
}

// pathlib's name of a path string: its last part that is not '' or '.'
std::string path_name(const std::string& p) {
    std::string last;
    size_t i = 0;
    while (i <= p.size()) {
        size_t j = p.find('/', i);
        if (j == std::string::npos) j = p.size();
        const std::string part = p.substr(i, j - i);
        if (!part.empty() && part != ".") last = part;
        i = j + 1;
    }
    // a path that is only '/' parts has the name ''
    return last;
}

bool is_dir(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::vector<std::string> list_dir(const std::string& d) {
    std::vector<std::string> out;
    DIR* dir = ::opendir(d.c_str());
    if (!dir) return out;
    while (const dirent* e = ::readdir(dir)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") out.push_back(n);
    }
    ::closedir(dir);
    return out;
}

std::string join(const std::string& a, const std::string& b) { return a == "." ? b : a + "/" + b; }

// fnmatch of 'snapdir_*' / '*.runlog.progress' (pathlib: case-sensitive on POSIX, hidden names included)
bool ends_with_s(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

std::vector<std::string> path_parts(const std::string& p) {
    std::vector<std::string> out;
    size_t i = 0;
    while (true) {
        const size_t j = p.find('/', i);
        out.push_back(p.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

// (never destroyed: the app polls on detached threads that may still use them at exit)
std::mutex& g_cache_mutex = *new std::mutex;
double g_cache_time = -1e9;
Processes& g_cache = *new Processes;

double monotonic_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Processes classify(const std::vector<std::pair<int64_t, std::string>>& names, int64_t me) {
    Processes out;
    if (names.empty()) return out;
    std::vector<int64_t> pids;
    std::map<int64_t, std::string> by_pid;
    for (const auto& [pid, name] : names) {
        if (!by_pid.count(pid)) pids.push_back(pid);
        by_pid[pid] = name;
    }
    const auto r = runlog::capture({"ps", "-ww", "-o", "pid=,ppid=,rss=,args=", "-p", join_pids(pids)}, 5.0);
    if (!r) {
        for (const int64_t pid : pids) out.runs.push_back({pid, by_pid[pid], std::nullopt});
        return out;
    }
    for (const auto& line : runlog::py_splitlines(runlog::utf8_replace(r->second))) {
        const auto parts = split_max(line, 3);
        if (parts.size() < 3 || !all_digits(parts[0]) || !all_digits(parts[1]) || !all_digits(parts[2])) continue;
        const int64_t pid = std::stoll(parts[0]), ppid = std::stoll(parts[1]);
        const double rss_kb = double(std::stoll(parts[2]));
        const std::string args = parts.size() > 3 ? parts[3] : "";
        const auto it = by_pid.find(pid);
        if (it == by_pid.end()) continue;
        const std::string kind = process_kind(ppid, args, me);
        if (kind == "run") out.runs.push_back({pid, it->second, rss_kb / 1e6});
        else if (kind == "server") out.servers.push_back({pid, it->second, rss_kb / 1e6});
    }
    return out;
}

// _ARGV: ^(?P<exe>(?:.*?/)?(?:PS-)?DTFE(?:-[\w-]+)?)\s+(?P<input>.+?\.(?:hdf5|h5|hdf|bin|dat|txt|\d+))\s+
//        (?P<output>.+?)(?=\s+--|\s*$)
// matched as Python's backtracking engine does: each part's candidates in the engine's order, the first whole match
// wins ('.' is any character but '\n').
struct ArgvMatch {
    size_t exe_end, in_start, in_end, out_start, out_end;
};

std::vector<size_t> exe_ends(const std::string& s) {
    std::vector<size_t> out;
    auto from = [&](size_t start) {
        std::vector<size_t> ps;
        if (s.compare(start, 3, "PS-") == 0) ps.push_back(start + 3);
        ps.push_back(start);
        for (const size_t p : ps) {
            if (s.compare(p, 4, "DTFE") != 0) continue;
            const size_t q = p + 4;
            if (q < s.size() && s[q] == '-') {
                size_t e = q + 1;
                while (e < s.size() && (word(s[e]) || s[e] == '-')) e++;
                for (size_t k = e; k >= q + 2; k--) out.push_back(k);
            }
            out.push_back(q);
        }
    };
    for (size_t k = 0; k < s.size() && s[k] != '\n'; k++)     // (?:.*?/)? taken: each '/' from the left
        if (s[k] == '/') from(k + 1);
    from(0);                                                    // then not taken
    return out;
}

// \s+ (greedy) from i: the end positions, longest first
std::vector<size_t> spaces(const std::string& s, size_t i) {
    size_t e = i;
    while (e < s.size() && py_space(s[e])) e++;
    std::vector<size_t> out;
    for (size_t k = e; k > i; k--) out.push_back(k);
    return out;
}

// \.(?:hdf5|h5|hdf|bin|dat|txt|\d+) at the '.' position d: the end positions in the engine's order
std::vector<size_t> suffix_ends(const std::string& s, size_t d) {
    std::vector<size_t> out;
    const size_t a = d + 1;
    for (const char* alt : {"hdf5", "h5", "hdf", "bin", "dat", "txt"})
        if (s.compare(a, std::char_traits<char>::length(alt), alt) == 0) out.push_back(a + std::char_traits<char>::length(alt));
    size_t e = a;
    while (e < s.size() && is_digit(s[e])) e++;
    for (size_t k = e; k > a; k--) out.push_back(k);
    return out;
}

bool lookahead_ok(const std::string& s, size_t o) {
    size_t e = o;
    while (e < s.size() && py_space(s[e])) e++;
    if (e == s.size()) return true;                      // \s*$
    return e > o && s.compare(e, 2, "--") == 0;          // \s+--
}

std::optional<ArgvMatch> match_argv(const std::string& s) {
    for (const size_t x : exe_ends(s)) {
        for (const size_t i0 : spaces(s, x)) {
            for (size_t k = i0 + 1; k < s.size() && s[k - 1] != '\n'; k++) {     // .+? then '\.'
                if (s[k] != '.') continue;
                for (const size_t ie : suffix_ends(s, k)) {
                    for (const size_t o0 : spaces(s, ie)) {
                        for (size_t o = o0 + 1; o <= s.size() && s[o - 1] != '\n'; o++)
                            if (lookahead_ok(s, o)) return ArgvMatch{x, i0, ie, o0, o};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

// _SNAPDIR (?:^|/)snapdir_(\d{3})(?:/|$): (match start, snap)
std::optional<std::pair<size_t, int64_t>> snapdir(const std::string& p) {
    static const std::string word_ = "snapdir_";
    for (size_t k = 0; k < p.size(); k++) {
        size_t b;
        if (k == 0 && p.compare(0, word_.size(), word_) == 0) b = 0;          // '^'
        else if (p[k] == '/' && p.compare(k + 1, word_.size(), word_) == 0) b = k + 1;
        else continue;
        const size_t d = b + word_.size();
        if (d + 3 > p.size() || !is_digit(p[d]) || !is_digit(p[d + 1]) || !is_digit(p[d + 2])) {
            if (k == 0 && b == 0 && p[0] == '/') {}     // unreachable: '^' needs 'snapdir_' at 0
            continue;
        }
        const size_t e = d + 3;
        if (e == p.size() || p[e] == '/' || (e == p.size() - 1 && p[e] == '\n'))
            return std::make_pair(k, int64_t((p[d] - '0') * 100 + (p[d + 1] - '0') * 10 + (p[d + 2] - '0')));
    }
    return std::nullopt;
}

}  // namespace

std::string process_kind(int64_t ppid, const std::string& args, int64_t me) {
    if (has_token(args, "--serve")) return "server";
    if (has_token(args, "--auto-tune-report")) return "report";
    if (ppid == me && has_zoom_root(args)) return "own";
    return "run";
}

Processes dtfe_processes(double max_age, std::optional<int64_t> me) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    const double now = monotonic_s();
    if (now - g_cache_time > max_age) {
        // every set: PS-DTFE, DTFE-double, PS-DTFE-2d-double (Linux truncates the name to 15 characters)
        const auto r = runlog::capture({"pgrep", "-l", "^(PS-)?DTFE(-.*)?$"}, 5.0);
        std::vector<std::pair<int64_t, std::string>> names;
        for (const auto& ln : runlog::py_splitlines(text_of(r))) {
            if (ln.find(' ') == std::string::npos) continue;
            const auto parts = split_max(ln, 1);
            if (parts.size() != 2) continue;
            const auto pid = runlog::py_int_text(parts[0]);
            if (!pid) continue;
            names.emplace_back(*pid, parts[1]);
        }
        g_cache = classify(names, me ? *me : int64_t(::getpid()));
        g_cache_time = now;
    }
    return g_cache;
}

void forget_processes() {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    g_cache_time = -1e9;
    g_cache = {};
}

RunArgs parse_run_args(const std::string& args_in) {
    RunArgs d;
    const std::string s = py_strip(args_in);
    const auto m = match_argv(s);
    if (!m) return d;
    d.exe = path_name(s.substr(0, m->exe_end));
    d.input = s.substr(m->in_start, m->in_end - m->in_start);
    d.output = py_strip(s.substr(m->out_start, m->out_end - m->out_start));
    for (const std::string* path : {&d.output, &d.input}) {
        const auto sm = snapdir(*path);
        if (!sm) continue;
        d.snap = sm->second;
        const size_t start = sm->first;
        d.sim = path_name(path->substr(0, start + ((*path)[start] == '/' ? 1 : 0)));
        break;
    }
    return d;
}

std::optional<double> etime_seconds(const std::string& text) {
    std::string s = py_strip(text);
    int64_t dd = 0;
    const size_t dash = s.find('-');
    if (dash != std::string::npos) {
        const std::string head = s.substr(0, dash);
        if (!all_digits(head)) return std::nullopt;
        dd = std::stoll(head);
        s = s.substr(dash + 1);
    }
    std::vector<std::string> parts;
    size_t i = 0;
    while (true) {
        const size_t j = s.find(':', i);
        parts.push_back(s.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    if (parts.size() < 2 || parts.size() > 3) return std::nullopt;
    for (const auto& p : parts)
        if (!all_digits(p) || p.size() > 18) return std::nullopt;
    const int64_t hh = parts.size() == 3 ? std::stoll(parts[0]) : 0;
    const int64_t mm = std::stoll(parts[parts.size() - 2]), ss = std::stoll(parts.back());
    return double(((dd * 24 + hh) * 60 + mm) * 60 + ss);
}

json::object RunningEntry::to_json() const {
    json::object o;
    o["pid"] = pid;
    o["name"] = name;
    o["gb"] = gb ? json::value(*gb) : json::value(nullptr);
    o["elapsed_s"] = elapsed_s;
    o["sim"] = sim;
    o["snap"] = snap ? json::value(*snap) : json::value(nullptr);
    o["output"] = output;
    o["progress"] = progress ? json::value(*progress) : json::value(nullptr);
    o["state"] = state;
    return o;
}

std::vector<RunningEntry> running_now(const std::vector<std::string>& files, const Processes& procs) {
    std::vector<int64_t> pids;
    for (const auto& p : procs.runs) pids.push_back(p.pid);
    std::map<int64_t, std::pair<std::optional<double>, std::string>> info;
    if (!pids.empty()) {
        const auto r = runlog::capture({"ps", "-ww", "-o", "pid=,etime=,args=", "-p", join_pids(pids)}, 5.0);
        for (const auto& line : runlog::py_splitlines(text_of(r))) {
            const auto parts = split_max(line, 2);
            if (parts.size() >= 2 && all_digits(parts[0]))
                info[std::stoll(parts[0])] = {etime_seconds(parts[1]), parts.size() > 2 ? parts[2] : ""};
        }
    }
    std::vector<RunningEntry> out;
    std::set<std::string> seen;
    for (const auto& p : procs.runs) {
        const auto it = info.find(p.pid);
        RunningEntry e;
        std::string args;
        if (it != info.end()) {
            if (it->second.first) e.elapsed_s = *it->second.first;
            args = it->second.second;
        }
        const RunArgs d = parse_run_args(args);
        if (!d.output.empty()) {
            const std::string side = py_path(d.output + runlog::kProgressSuffix);
            seen.insert(side);
            e.progress = runlog::read_progress(side);
        }
        e.pid = p.pid;
        e.name = p.name;
        e.gb = p.gb;
        e.sim = d.sim;
        e.snap = d.snap;
        e.output = d.output;
        e.state = "running";
        out.push_back(std::move(e));
    }
    const std::string sfx = runlog::kProgressSuffix;
    for (const auto& f : files) {
        if (seen.count(f)) continue;
        auto prog = runlog::read_progress(f);
        if (!prog) continue;
        const json::value* st = prog->if_contains("state");
        if (st && st->is_string() && st->as_string() == "running") continue;   // its own process row shows it
        const std::string output = f.substr(0, f.size() - sfx.size());
        const RunArgs d = parse_run_args("DTFE x.hdf5 " + output);
        RunningEntry e;
        const json::value* pid = prog->if_contains("pid");
        const json::value* el = prog->if_contains("elapsed_s");
        e.pid = pid ? *pid : json::value(nullptr);
        e.elapsed_s = el ? *el : json::value(nullptr);
        e.sim = d.sim;
        e.snap = d.snap;
        e.output = output;
        e.progress = std::move(prog);
        e.state = "died";
        out.push_back(std::move(e));
    }
    return out;
}

std::vector<std::string> progress_files(const std::string& data_root, const std::vector<std::string>& extra_dirs) {
    std::set<std::string> found;
    const std::string sfx = runlog::kProgressSuffix;
    auto in_snapdirs = [&](const std::string& simdir) {      // <simdir>/snapdir_*/*.runlog.progress
        for (const auto& sd : list_dir(simdir)) {
            if (sd.compare(0, 8, "snapdir_") != 0) continue;
            const std::string sdp = join(simdir, sd);
            if (!is_dir(sdp)) continue;
            for (const auto& f : list_dir(sdp))
                if (ends_with_s(f, sfx)) found.insert(join(sdp, f));
        }
    };
    if (!py_strip(data_root).empty()) {
        const std::string root = py_path(runlog::expand_user(py_path(data_root)));
        if (is_dir(root)) {
            for (const auto& a : list_dir(root)) {
                const std::string ap = join(root, a);
                if (!is_dir(ap)) continue;
                in_snapdirs(ap);
                for (const auto& b : list_dir(ap)) {
                    const std::string bp = join(ap, b);
                    if (is_dir(bp)) in_snapdirs(bp);
                }
            }
        }
    }
    for (const auto& d0 : extra_dirs) {
        const std::string d = py_path(d0);
        if (!is_dir(d)) continue;
        for (const auto& f : list_dir(d))
            if (ends_with_s(f, sfx)) found.insert(join(d, f));
    }
    std::vector<std::string> out(found.begin(), found.end());
    std::stable_sort(out.begin(), out.end(),
                     [](const std::string& a, const std::string& b) { return path_parts(a) < path_parts(b); });
    return out;
}

json::object Memory::to_json() const {
    auto v = [](const std::optional<double>& x) { return x ? json::value(*x) : json::value(nullptr); };
    return {{"free_gb", v(free_gb)}, {"swap_used_gb", v(swap_used_gb)}, {"swap_total_gb", v(swap_total_gb)}};
}

Memory memory_status() {
    Memory out;
    if (const char* e = ::Env::value("LAMINA_FREE_GB"); e && *e)
        out.free_gb = runlog::py_float(json::value(e));
#ifdef __APPLE__
    {
        const auto r = runlog::capture({"vm_stat"}, 5.0);
        const std::string vm = text_of(r);
        // 'page size of (\d+) bytes', then '^Pages ([\w ]+):\s+(\d+)\.' per line
        const size_t k = r ? vm.find("page size of ") : std::string::npos;
        std::optional<double> page;
        if (k != std::string::npos) {
            size_t j = k + 13, e = j;
            while (e < vm.size() && is_digit(vm[e])) e++;
            if (e > j && vm.compare(e, 6, " bytes") == 0) page = double(std::stoll(vm.substr(j, e - j)));
        }
        if (page) {
            std::map<std::string, double> pages;
            for (const auto& line : runlog::py_splitlines(vm)) {
                if (line.compare(0, 6, "Pages ") != 0) continue;
                size_t j = 6;
                while (j < line.size() && (word(line[j]) || line[j] == ' ')) j++;
                // greedy [\w ]+ then ':' (the name holds no ':', so the first ':' after it)
                if (j == 6 || j >= line.size() || line[j] != ':') continue;
                size_t e = j + 1;
                if (e >= line.size() || !py_space(line[e])) continue;
                while (e < line.size() && py_space(line[e])) e++;
                size_t f = e;
                while (f < line.size() && is_digit(line[f])) f++;
                if (f == e || f >= line.size() || line[f] != '.') continue;
                pages[line.substr(6, j - 6)] = double(std::stoll(line.substr(e, f - e)));
            }
            if (!out.free_gb) {
                double sum = 0;
                for (const char* key : {"free", "inactive", "speculative", "purgeable"})
                    if (pages.count(key)) sum += pages[key];
                out.free_gb = *page * sum / 1e9;
            }
        }
    }
    {
        const auto r = runlog::capture({"sysctl", "-n", "vm.swapusage"}, 5.0);
        const std::string sw = text_of(r);
        // 'total = ([\d.]+)([MG])\s+used = ([\d.]+)([MG])'
        auto number_unit = [&](size_t& i, double& v, char& unit) {
            size_t e = i;
            while (e < sw.size() && (is_digit(sw[e]) || sw[e] == '.')) e++;
            if (e == i || e >= sw.size() || (sw[e] != 'M' && sw[e] != 'G')) return false;
            const auto f = runlog::py_float(json::value(sw.substr(i, e - i)));
            if (!f) return false;
            v = *f;
            unit = sw[e];
            i = e + 1;
            return true;
        };
        for (size_t k = sw.find("total = "); k != std::string::npos; k = sw.find("total = ", k + 1)) {
            size_t i = k + 8;
            double tot, used;
            char ut, uu;
            if (!number_unit(i, tot, ut)) continue;
            size_t j = i;
            while (j < sw.size() && py_space(sw[j])) j++;
            if (j == i || sw.compare(j, 7, "used = ") != 0) continue;
            j += 7;
            if (!number_unit(j, used, uu)) continue;
            auto scale = [](char u) { return u == 'M' ? double(1 << 20) / 1e9 : double(1 << 30) / 1e9; };
            out.swap_total_gb = tot * scale(ut);
            out.swap_used_gb = used * scale(uu);
            break;
        }
    }
#else
    std::ifstream f("/proc/meminfo");
    if (f) {
        std::map<std::string, double> info;
        std::string line;
        bool ok = true;
        while (std::getline(f, line)) {
            const size_t c = line.find(':');
            const std::string key = c == std::string::npos ? line : line.substr(0, c);
            const auto parts = runlog::py_split(c == std::string::npos ? std::string() : line.substr(c + 1));
            if (parts.empty()) {
                ok = false;
                break;
            }
            const auto v = runlog::py_float(json::value(parts[0]));
            if (!v) {
                ok = false;
                break;
            }
            info[key] = *v * 1024 / 1e9;
        }
        (void)ok;   // Python stops at the first line it cannot read, keeping what it has set
        if (!out.free_gb && info.count("MemAvailable")) out.free_gb = info["MemAvailable"];
        if (info.count("SwapTotal")) {
            out.swap_total_gb = info["SwapTotal"];
            out.swap_used_gb = info["SwapTotal"] - (info.count("SwapFree") ? info["SwapFree"] : 0.0);
        }
    }
#endif
    return out;
}

std::string memory_text(const Memory& mem, const Processes* procs) {
    std::vector<std::string> bits;
    char b[128];
    if (mem.free_gb) {
        std::snprintf(b, sizeof b, "free %.1f GB", *mem.free_gb);
        bits.push_back(b);
    }
    if (mem.swap_used_gb) {
        std::snprintf(b, sizeof b, "swap %.1f", *mem.swap_used_gb);
        std::string s = b;
        if (mem.swap_total_gb && *mem.swap_total_gb != 0) {
            std::snprintf(b, sizeof b, " of %.1f GB", *mem.swap_total_gb);
            s += b;
        } else {
            s += " GB";
        }
        bits.push_back(s);
    }
    if (procs) {
        for (const auto* list : {&procs->runs, &procs->servers}) {
            const char* what = list == &procs->runs ? "" : " tessellation";
            for (const auto& p : *list) {
                std::string s = p.name + what + " pid " + std::to_string(p.pid);
                if (p.gb) {
                    std::snprintf(b, sizeof b, ", %.1f GB", *p.gb);
                    s += b;
                }
                bits.push_back(s);
            }
        }
    }
    if (bits.empty()) return "memory: unknown";
    std::string out;
    for (size_t k = 0; k < bits.size(); k++) out += (k ? " \xC2\xB7 " : "") + bits[k];
    return out;
}

std::string py_str(const json::value& v) {
    if (v.is_string()) return std::string(v.as_string());
    if (v.is_int64()) return std::to_string(v.as_int64());
    if (v.is_uint64()) return std::to_string(v.as_uint64());
    if (v.is_double()) return py_float_repr(v.as_double());
    if (v.is_bool()) return v.as_bool() ? "True" : "False";
    if (v.is_null()) return "None";
    return py_json_dumps(v);
}

namespace {

bool truthy(const json::value* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return v->as_bool();
    if (v->is_int64()) return v->as_int64() != 0;
    if (v->is_uint64()) return v->as_uint64() != 0;
    if (v->is_double()) return v->as_double() != 0;
    if (v->is_string()) return !v->as_string().empty();
    if (v->is_array()) return !v->as_array().empty();
    return !v->as_object().empty();
}

std::optional<double> number_of(const json::value& v) {      // float(v) for a value round() accepts
    if (v.is_int64() || v.is_uint64() || v.is_double() || v.is_bool()) return runlog::py_float(v);
    return std::nullopt;
}

}  // namespace

std::vector<std::string> running_cells(const RunningEntry& e) {
    static const json::object none;
    const json::object& p = e.progress ? *e.progress : none;
    auto get = [&](const char* k) -> const json::value* { return p.if_contains(k); };
    const std::string dash = "\xE2\x80\x94";
    std::string done = dash;
    {
        const json::value *d = get("done"), *t = get("total");
        const auto di = d ? runlog::py_int(*d) : std::nullopt;
        const auto ti = t ? runlog::py_int(*t) : std::nullopt;
        if (di && ti) {
            const auto df = runlog::py_float(*d), tf = runlog::py_float(*t);
            if (df && tf) {
                done = std::to_string(*di) + "/" + std::to_string(*ti);
                if (*tf > 0) {
                    char b[64];
                    std::snprintf(b, sizeof b, " (%.0f%%)", 100.0 * *df / *tf);
                    done += b;
                }
            }
        }
    }
    std::string eta = dash;
    if (const json::value* v = get("eta_s"))
        if (const auto f = runlog::py_float(*v); f && *f >= 0) eta = runlog::format_duration(*f);
    std::optional<double> gb = e.gb;
    if (!gb)
        if (const json::value* v = get("rss_gb")) gb = runlog::py_float(*v);
    std::string state = e.state;
    if (state == "running" && p.empty()) state = "running (no progress file)";
    else if (state == "died") state = "died: the process is gone, its progress file left behind";
    const json::value* retries = get("gpu_retries");
    if (state.rfind("running", 0) == 0 && truthy(retries)) {
        if (const auto n = runlog::py_int(*retries)) state += ", " + runlog::retries_text(*n, get("gpu_retries_by_cause"));
        else state += ", " + py_str(*retries) + " GPU retries";
    }
    char snap[32] = "";
    if (e.snap) std::snprintf(snap, sizeof snap, "%03lld", static_cast<long long>(*e.snap));
    std::string mem = dash;
    if (gb) {
        char b[64];
        std::snprintf(b, sizeof b, "%.1f GB", *gb);
        mem = b;
    }
    const json::value* phase = get("phase");
    std::string elapsed = dash;
    if (!e.elapsed_s.is_null())
        if (const auto f = number_of(e.elapsed_s)) elapsed = runlog::format_duration(*f);
    return {e.sim.empty() ? "custom" : e.sim, snap, e.name, truthy(&e.pid) ? py_str(e.pid) : "",
            truthy(phase) ? py_str(*phase) : dash, done, eta, mem, elapsed, state};
}

std::string running_note(const std::vector<RunningEntry>& entries) {
    if (entries.empty()) return "No DTFE or PS-DTFE run is going on this machine.";
    size_t live = 0;
    for (const auto& e : entries) live += e.state == "running";
    const size_t died = entries.size() - live;
    std::string s = std::to_string(live) + " run" + (live != 1 ? "s" : "") + " going";
    if (died) s += ", " + std::to_string(died) + " died";
    return s + " (refreshed every few seconds)";
}

json::object processes_json(const Processes& p) {
    auto list = [](const std::vector<Process>& v) {
        json::array a;
        for (const auto& x : v)
            a.push_back(json::array{x.pid, json::value(x.name), x.gb ? json::value(*x.gb) : json::value(nullptr)});
        return a;
    };
    return {{"runs", list(p.runs)}, {"servers", list(p.servers)}};
}

}  // namespace lamina::machine
