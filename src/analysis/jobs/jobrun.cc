// A job of the app while it runs (see jobrun.h). The patterns of the progress lines are matched by hand (as runlog.cc does),
// each one's backtracking worked out.
#include "jobrun.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>

#include "../base/proc.h"
#include "../runs/run_times.h"
#include "../../gb_units.h"

namespace lamina::jobrun {

namespace fs = std::filesystem;

namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }
// Python's \s on str, as far as an ASCII log carries it
bool is_space(char c) {
    const auto u = static_cast<unsigned char>(c);
    return c == ' ' || (u >= 0x09 && u <= 0x0d) || (u >= 0x1c && u <= 0x1f);
}
bool starts_at(std::string_view s, size_t i, std::string_view lit) {
    return i <= s.size() && s.size() - i >= lit.size() && s.compare(i, lit.size(), lit) == 0;
}
// \d+ at i: its end (i when none)
size_t digits_end(std::string_view s, size_t i) {
    while (i < s.size() && is_digit(s[i])) i++;
    return i;
}
int64_t to_int(std::string_view s) {
    int64_t v = 0;
    for (char c : s) v = v * 10 + (c - '0');
    return v;
}

// str.splitlines() (no ends) of UTF-8 text
std::vector<std::string_view> splitlines(std::string_view s) {
    std::vector<std::string_view> out;
    size_t start = 0, i = 0;
    const size_t n = s.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        if (c == '\r') len = (i + 1 < n && s[i + 1] == '\n') ? 2 : 1;
        else if (c == '\n' || c == '\v' || c == '\f' || c == 0x1c || c == 0x1d || c == 0x1e) len = 1;
        else if (c == 0xC2 && i + 1 < n && static_cast<unsigned char>(s[i + 1]) == 0x85) len = 2;
        else if (c == 0xE2 && i + 2 < n && static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                 (static_cast<unsigned char>(s[i + 2]) == 0xA8 || static_cast<unsigned char>(s[i + 2]) == 0xA9))
            len = 3;
        if (len) {
            out.push_back(s.substr(start, i - start));
            start = i = i + len;
        } else {
            i++;
        }
    }
    if (start < n) out.push_back(s.substr(start));
    return out;
}

// '[partitions d/t | p%]' at i: its end, or npos
size_t partitions_token(std::string_view s, size_t i, int64_t* d = nullptr, int64_t* t = nullptr,
                        int64_t* p = nullptr) {
    if (!starts_at(s, i, "[partitions ")) return std::string_view::npos;
    size_t a = i + 12, b = digits_end(s, a);
    if (b == a || !starts_at(s, b, "/")) return std::string_view::npos;
    size_t c = b + 1, e = digits_end(s, c);
    if (e == c || !starts_at(s, e, " | ")) return std::string_view::npos;
    size_t f = e + 3, g = digits_end(s, f);
    if (g == f || !starts_at(s, g, "%]")) return std::string_view::npos;
    if (d) *d = to_int(s.substr(a, b - a));
    if (t) *t = to_int(s.substr(c, e - c));
    if (p) *p = to_int(s.substr(f, g - f));
    return g + 2;
}

// A partitioned run's progress at i (a '[partitions' position): its end, or npos
size_t parts_at(std::string_view s, size_t i, Progress& out) {
    int64_t d = 0, t = 0, p = 0;
    size_t k = partitions_token(s, i, &d, &t, &p);
    if (k == std::string_view::npos) return k;
    size_t w = k;
    while (w < s.size() && is_space(s[w])) w++;
    if (w == k || !starts_at(s, w, "elapsed ")) return std::string_view::npos;
    const size_t e0 = w + 8;
    const size_t comma = s.find(',', e0);
    if (comma == std::string_view::npos || comma == e0) return std::string_view::npos;
    size_t j = comma + 1;
    while (j < s.size() && is_space(s[j])) j++;
    std::string eta;
    size_t end = std::string_view::npos;
    if (starts_at(s, j, "ETA ")) {
        size_t a = j + 4;
        if (a < s.size() && s[a] == '~') a++;
        size_t b = digits_end(s, a);
        if (b > a && b < s.size()) {
            size_t x = std::string_view::npos;
            if (s[b] == 'h') {                                  // \d+h(?: \d+m)?(?: \d+s)?
                x = b + 1;
                auto opt = [&](char unit) {
                    if (starts_at(s, x, " ")) {
                        size_t y = digits_end(s, x + 1);
                        if (y > x + 1 && y < s.size() && s[y] == unit) x = y + 1;
                    }
                };
                opt('m');
                opt('s');
            } else if (s[b] == 'm') {                           // \d+m(?: \d+s)?
                x = b + 1;
                if (starts_at(s, x, " ")) {
                    size_t y = digits_end(s, x + 1);
                    if (y > x + 1 && y < s.size() && s[y] == 's') x = y + 1;
                }
            } else if (s[b] == 's') {
                x = b + 1;
            }
            if (x != std::string_view::npos) {
                eta = std::string(s.substr(a, x - a));
                end = x;
            }
        }
    }
    if (end == std::string_view::npos) {
        if (!starts_at(s, j, "done")) return std::string_view::npos;
        eta = "done";
        end = j + 4;
    }
    out.done = d;
    out.total = t;
    out.percent = p;
    out.elapsed = py_strip(s.substr(e0, comma - e0));
    out.eta = py_strip(eta);
    return end;
}

// wget's line of a finished .hdf5 file at i (a 'URL:' position)
bool wget_at(std::string_view s, size_t i, size_t* end, std::string* path, int64_t* bytes) {
    size_t a = i + 4, r = a;
    while (r < s.size() && !is_space(s[r])) r++;
    if (r == a || !starts_at(s, r, " [")) return false;
    size_t b = r + 2, c = digits_end(s, b);
    if (c == b) return false;
    size_t k = c;
    if (starts_at(s, k, "/")) {
        size_t y = digits_end(s, k + 1);
        if (y > k + 1) k = y;
    }
    if (!starts_at(s, k, "] -> \"")) return false;
    const size_t p0 = k + 6;
    const size_t q = s.find('"', p0);
    if (q == std::string_view::npos || q < p0 + 6) return false;
    const std::string_view run = s.substr(p0, q - p0);
    if (run.substr(run.size() - 5) != ".hdf5") return false;
    *end = q + 1;
    *path = std::string(run);
    *bytes = to_int(s.substr(b, c - b));
    return true;
}

// A run_ps_dtfe.sh command on a line: its snapshot count, or nullopt
std::optional<int64_t> plan_of(std::string_view line) {
    if (!starts_at(line, 0, "+ ")) return std::nullopt;
    static constexpr std::string_view kLit = "run_ps_dtfe.sh -s ";
    size_t pos = line.rfind(kLit);
    while (pos != std::string_view::npos && pos >= 2) {
        size_t a = pos + kLit.size(), r = a;
        while (r < line.size() && !is_space(line[r])) r++;
        bool ok = r > a && starts_at(line, r, " -g ");
        int64_t count = 0;
        if (ok) {
            size_t b = r + 4, c = digits_end(line, b);
            ok = c > b;
            size_t k = c;
            if (ok && starts_at(line, k, " -m")) k += 3;
            while (ok && k < line.size() && line[k] == ' ') {
                size_t y = digits_end(line, k + 1);
                if (y == k + 1) break;
                count++;
                k = y;
            }
            if (ok && count > 0) {
                size_t z = k;
                while (z < line.size() && is_space(line[z])) z++;
                if (z == line.size()) return count;
            }
        }
        if (pos == 0) break;
        pos = line.rfind(kLit, pos - 1);
    }
    return std::nullopt;
}

// 'lamina stack': 'slices N/M' (', sweep K/L'), a line of its own, or (--verbose) '| N/M written' somewhere in one; after both
// ', ETA 3 h 05 min (about 05:07)' while slices are left
bool stack_of(std::string_view line, Progress& out) {
    const auto rest_blank = [&](size_t z) {
        while (z < line.size() && is_space(line[z])) z++;
        return z == line.size();
    };
    const auto count_at = [&](size_t a, std::string_view word) {
        const size_t b = digits_end(line, a);
        if (b == a || !starts_at(line, b, "/")) return false;
        const size_t c = b + 1, e = digits_end(line, c);
        if (e == c || !starts_at(line, e, word)) return false;
        size_t w = e + word.size();
        if (word.empty() && starts_at(line, w, ", sweep "))
            if (const size_t s = digits_end(line, w + 8); starts_at(line, s, "/")) w = digits_end(line, s + 1);
        std::string eta;
        bool with = false;
        if (starts_at(line, w, ", ETA ")) {
            const size_t t0 = w + 6;
            const size_t j = line.find('(', t0);
            if (j != std::string_view::npos && j >= t0 + 2 && line[j - 1] == ' ' && starts_at(line, j, "(about ")) {
                size_t h0 = j + 7, h1 = h0;
                while (h1 < line.size() && h1 - h0 < 2 && is_digit(line[h1])) h1++;
                if (h1 > h0 && starts_at(line, h1, ":") && h1 + 3 <= line.size() && is_digit(line[h1 + 1]) &&
                    is_digit(line[h1 + 2]) && starts_at(line, h1 + 3, ")") && rest_blank(h1 + 4)) {
                    with = true;
                    eta = py_strip(line.substr(t0, j - 1 - t0)) + " (" + std::string(line.substr(h0, h1 + 3 - h0)) + ")";
                }
            }
        }
        if (!with && !rest_blank(w)) return false;
        out.slices = std::make_pair(to_int(line.substr(a, b - a)), to_int(line.substr(c, e - c)));
        out.slices_eta = with ? eta : "";
        out.has_slices_eta = true;
        return true;
    };
    if (starts_at(line, 0, "slices ") && count_at(7, "")) return out.only_slices = true;
    for (size_t p = line.find("| "); p != std::string_view::npos; p = line.find("| ", p + 1))
        if (count_at(p + 2, " written")) return true;
    return false;
}

std::string plural(int64_t n) { return n != 1 ? "s" : ""; }

}  // namespace

std::string py_strip(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return std::string(s.substr(a, b - a));
}

bool problem_line(std::string_view line) {
    for (std::string_view w : {"MISMATCH", "Problem: Can't find", "Error downloading", "Error: ", "FAILED",
                               "NOT deleting"})
        if (line.find(w) != std::string_view::npos) return true;
    return false;
}

Progress parse_progress(std::string_view text) {
    Progress info;
    for (size_t p = text.find("Processing snapshot "); p != std::string_view::npos;
         p = text.find("Processing snapshot ", p + 1)) {
        size_t a = p + 20, b = digits_end(text, a);
        if (b > a) {
            info.snapshot = to_int(text.substr(a, b - a));
            p = b - 1;
        }
    }
    for (size_t p = text.find("[partitions "); p != std::string_view::npos;) {
        const size_t end = parts_at(text, p, info);
        p = text.find("[partitions ", end == std::string_view::npos ? p + 1 : end);
    }
    if (text.find("processed successfully") != std::string_view::npos) info.snapshot_finished = true;
    for (size_t p = text.find("URL:"); p != std::string_view::npos;) {
        size_t end = 0;
        std::string path;
        int64_t bytes = 0;
        if (wget_at(text, p, &end, &path, &bytes)) {
            info.downloaded.emplace_back(path, bytes);
            p = text.find("URL:", end);
        } else {
            p = text.find("URL:", p + 1);
        }
    }
    for (std::string_view line : splitlines(text)) {
        size_t a = 0;
        while (a < line.size() && is_space(line[a])) a++;
        if (starts_at(line, a, "[")) {                              // '[k/n] ': a chunk
            size_t b = digits_end(line, a + 1);
            if (b > a + 1 && starts_at(line, b, "/")) {
                size_t c = digits_end(line, b + 1);
                if (c > b + 1 && starts_at(line, c, "] "))
                    info.chunk = std::make_pair(to_int(line.substr(a + 1, b - a - 1)), to_int(line.substr(b + 1, c - b - 1)));
            }
        }
        if (problem_line(line)) info.problem++;
        if (auto n = plan_of(line)) info.planned = info.planned.value_or(0) + *n;
        if (starts_at(line, 0, "== ")) {                            // '== <sim>: snapshots'
            size_t r = 3;
            while (r < line.size() && !is_space(line[r])) r++;
            if (r >= 5 && line[r - 1] == ':' && starts_at(line, r, " snapshots"))
                info.sim = std::string(line.substr(3, r - 1 - 3));
        }
        stack_of(line, info);
    }
    return info;
}

json::object progress_json(const Progress& p) {
    json::object o;
    if (p.snapshot) o["snapshot"] = *p.snapshot;
    if (p.total) {
        o["done"] = *p.done;
        o["total"] = *p.total;
        o["percent"] = *p.percent;
        o["elapsed"] = p.elapsed;
        o["eta"] = p.eta;
    }
    if (p.snapshot_finished) o["snapshot_finished"] = true;
    if (!p.downloaded.empty()) {
        json::array a;
        for (const auto& [path, n] : p.downloaded) a.push_back(json::array{json::value(path), json::value(n)});
        o["downloaded"] = a;
    }
    if (p.chunk) o["chunk"] = json::array{p.chunk->first, p.chunk->second};
    if (p.problem) o["problem"] = p.problem;
    if (p.planned) o["planned"] = *p.planned;
    if (p.sim) o["sim"] = *p.sim;
    if (p.slices) {
        o["slices"] = json::array{p.slices->first, p.slices->second};
        o["slices_eta"] = p.slices_eta;
    }
    return o;
}

std::string strip_progress(std::string_view s) {
    std::string out;
    size_t i = 0, copied = 0;
    while (i < s.size()) {
        size_t w = i;
        while (w < s.size() && is_space(s[w])) w++;
        const size_t k = partitions_token(s, w);
        if (k == std::string_view::npos) {
            i = w + 1;
            continue;
        }
        size_t e = k;
        while (e < s.size() && s[e] != '\n' && s[e] != '[') e++;
        out.append(s.substr(copied, i - copied));
        copied = i = e;
    }
    out.append(s.substr(std::min(copied, s.size())));
    return out;
}

std::string clock_text(double sec) {
    const int64_t t = static_cast<int64_t>(std::max(0.0, sec));
    const int64_t h = t / 3600, m = t % 3600 / 60, s = t % 60;
    char b[64];
    if (h) std::snprintf(b, sizeof b, "%lld:%02lld:%02lld", (long long)h, (long long)m, (long long)s);
    else std::snprintf(b, sizeof b, "%lld:%02lld", (long long)m, (long long)s);
    return b;
}

std::string took_text(double sec) { return runlog::format_duration(std::max(0.0, sec)); }

std::string hhmm_in(double seconds_from_now) {
    const std::time_t t = static_cast<std::time_t>(std::floor(static_cast<double>(std::time(nullptr)) + seconds_from_now));
    std::tm tm{};
    localtime_r(&t, &tm);
    char b[16];
    std::strftime(b, sizeof b, "%H:%M", &tm);
    return b;
}

bool self_caffeinated(const std::vector<std::string>& argv) {
    for (const auto& a : argv) {
        const std::string name = fs::path(a).filename().generic_string();
        if (name == "run_ps_dtfe.sh" || name == "run_dtfe.sh" || name == "run_ps_pipeline.sh") return true;
    }
    return argv.size() > 1 && fs::path(argv[0]).filename() == "lamina" && argv[1] == "stack";
}

std::vector<std::string> keep_awake_argv(const std::vector<std::string>& argv, int64_t pid) {
#ifdef __APPLE__
    if (!pid || self_caffeinated(argv)) return {};
    const std::string exe = which("caffeinate");
    if (exe.empty()) return {};
    return {exe, "-i", "-m", "-w", std::to_string(pid)};
#else
    (void)argv;
    (void)pid;
    return {};
#endif
}

// ---------------------------------------------------------------------------------------------------- the run
Run::Run(std::vector<jobs::Step> steps, std::string grids_sim, int64_t total_snaps, bool total_known,
         std::optional<double> per_snap_prior)
    : steps_(std::move(steps)), grids_sim_(std::move(grids_sim)), total_snaps_(total_snaps),
      total_known_(total_known), per_snap_prior_(per_snap_prior) {
    now = [] {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<double>(ts.tv_sec) + ts.tv_nsec * 1e-9;
    };
    bar_range = [this](int64_t lo, int64_t hi) {
        panel_.bar_min = lo;
        panel_.bar_max = std::max(lo, hi);
    };
    bar_value = [this](int64_t v) { panel_.bar_value = v; };
    bar_format = [this](const std::string& f) { panel_.bar_format = f; };
}

Run::~Run() {
    if (tee_) std::fclose(tee_);
}

void Run::begin() {
    job_t0_ = now();
    panel_.snap_label.clear();
    set_step_left();
    tick();
}

Next Run::next() {
    for (;;) {
        step_i_++;
        if (stopping_ || step_i_ >= static_cast<int>(steps_.size())) return {true, -1};
        const jobs::Step& st = steps_[step_i_];
        bool skip = false;
        if (!st.after.empty())
            for (const auto& [lbl, code] : results_)
                if (lbl == st.after && code != 0) skip = true;
        if (skip) {
            // a merge after a failed download, a render after a pipeline that computed nothing
            append_log("\n!! " + st.label + ": skipped, '" + st.after + "' failed");
            results_.emplace_back(st.label, 1);
            continue;
        }
        const int n = static_cast<int>(steps_.size());
        panel_.status = n > 1 ? "Step " + std::to_string(step_i_ + 1) + "/" + std::to_string(n) + ": " + st.label
                              : "Running " + st.label;
        append_log(std::string(step_i_ ? "\n" : "") + "$ " + st.line() + "\n");
        logs_ = {};
        if (!st.tee.empty()) {
            const std::string part = st.tee + ".partial";
#ifdef _WIN32
            // 'N': not inherited. QProcess starts the step with every inheritable handle, so a step's orphaned
            // children (a stopped bash's 'sleep') would hold the log open, and Windows renames or deletes no open file
            tee_ = std::fopen(part.c_str(), "wN");
#else
            tee_ = std::fopen(part.c_str(), "w");
#endif
            if (tee_) {
                tee_path_ = st.tee;
                last_log_path_ = part;
                if (log_path_changed) log_path_changed();
            } else {
                append_log("!! cannot write the run log " + part + ": " + std::strerror(errno));
            }
        }
        bar_range(0, 0);
        panel_.snap_label.clear();
        set_step_left();
        return {false, step_i_};
    }
}

void Run::output(std::string_view raw) {
    logs_.read(raw);
    const std::string text = runlog::strip_ansi(logs_.brief);
    if (tee_) {
        const std::string whole = runlog::strip_ansi(logs_.whole);
        if (std::fwrite(whole.data(), 1, whole.size(), tee_) != whole.size()) {
            append_log(std::string("!! cannot write the run log any more: ") + std::strerror(errno));
            close_tee(std::nullopt);
        }
    }
    job_text_ += text;
    if (job_text_.size() > 400000) job_text_.erase(0, job_text_.size() - 400000);
    for (char c : text) buffer_ += c == '\r' ? '\n' : c;
    std::vector<std::string> lines;
    size_t start = 0;
    for (size_t k = buffer_.find('\n'); k != std::string::npos; k = buffer_.find('\n', start)) {
        lines.push_back(buffer_.substr(start, k - start));
        start = k + 1;
    }
    buffer_.erase(0, start);
    consume(lines);
    tick();
}

// The lines of lamina's own N-body runs (dmo_pm.cc, treepm_run.cc) and of a set of boxes (tool_box_set.cc):
//   '  pm: step 12 of 80, a = 0.0183 (z = 53.7), 5 s so far, about 103 s left'
//   '  tree: step 12, z = 1.2, ... 45% of ln a'
//   'lamina box-set: box 3 of 8 (seed 1003)', 'lamina box-set: seed 1003, z = 0.00: the voids at 5.91 Mpc'
void Run::simulation_progress(const std::string& line) {
    long long at = 0, of = 0;
    double a = 0, so_far = 0, left = 0;
    char z[24] = "";
    const std::string box = boxes_ ? "box " + std::to_string(box_) + "/" + std::to_string(boxes_) + ", " : "";
    if (std::sscanf(line.c_str(), "  pm: step %lld of %lld, a = %lf (z = %23[^)]), %lf s so far, about %lf s left", &at, &of, &a, z, &so_far, &left) == 6) {
        bar_format("step %v/%m");
        bar_range(0, of);
        bar_value(at);
        panel_.snap_label = box + "z = " + z;
        set_step_left(at < of ? std::optional(left) : std::nullopt);
    } else if (std::sscanf(line.c_str(), "  tree: step %lld, z = %23[^,],", &at, z) == 2) {
        const size_t e = line.rfind("% of ln a"), b = e == std::string::npos ? e : line.rfind(' ', e);
        if (b == std::string::npos) return;
        bar_format("%p%");
        bar_range(0, 100);
        bar_value(std::atoll(line.c_str() + b));
        panel_.snap_label = box + "z = " + z;
        set_step_left();
    } else if (std::sscanf(line.c_str(), "lamina box-set: box %lld of %lld (", &at, &of) == 2) {
        box_ = at, boxes_ = of;
        panel_.snap_label = "box " + std::to_string(at) + "/" + std::to_string(of);
        bar_range(0, 0);
        set_step_left();
    } else if (boxes_ && std::sscanf(line.c_str(), "lamina box-set: seed %lld, z = %23[^:]:", &at, z) == 2) {
        panel_.snap_label = box + "z = " + z + (line.find(": the voids") != std::string::npos ? ": voids" : ": density");
        bar_range(0, 0);
        set_step_left();
    }
}

void Run::consume(const std::vector<std::string>& lines) {
    std::vector<std::string> keep;
    for (const std::string& line_in : lines) {
        const Progress info = parse_progress(line_in);
        if (info.planned && !total_known_) {
            total_snaps_ += *info.planned;
            panel_.snap_label = "snapshot " + std::to_string(snaps_started_) + "/" + std::to_string(total_snaps_);
        }
        if (info.sim) panel_.status = steps_[step_i_].label + ": " + *info.sim;
        if (info.snapshot) {
            snaps_started_++;
            snap_t0s_.push_back(now());
            if (total_snaps_)
                panel_.snap_label = "snapshot " + std::to_string(snaps_started_) + "/" + std::to_string(total_snaps_);
            char b[32];
            std::snprintf(b, sizeof b, "%03lld", static_cast<long long>(*info.snapshot));
            panel_.status = "Running " + (grids_sim_.empty() ? "" : grids_sim_ + " ") + "snapshot " + b;
            bar_range(0, 0);
            set_step_left();
        }
        if (info.total) {
            bar_format("partitions %v/%m");
            bar_range(0, *info.total);
            bar_value(*info.done);
            set_step_left(info.eta == "done" ? std::nullopt : runlog::parse_duration(info.eta));
        }
        for (const auto& d : info.downloaded) {
            dl_files_++;
            dl_bytes_ += d.second;
            panel_.snap_label = std::to_string(dl_files_) + " file" + plural(dl_files_) + ", " +
                                gb::disk(static_cast<double>(dl_bytes_)) + " downloaded";
        }
        if (info.slices) {
            bar_format("slices %v/%m");
            bar_range(0, info.slices->second);
            bar_value(info.slices->first);
            set_step_left(runlog::parse_duration(info.slices_eta));
        }
        if (info.chunk) {
            bar_format("chunks %v/%m");
            bar_range(0, info.chunk->second);
            bar_value(info.chunk->first);
        }
        if (steps_[step_i_].tee.empty() && line_in.rfind("   output            : ", 0) == 0) driver_root_ = py_strip(line_in.substr(line_in.find(':') + 1));
        simulation_progress(line_in);
        problems_ += info.problem;
        if (info.snapshot_finished) snaps_ok_++;
        if (!snap_t0s_.empty() && (line_in.rfind("  Skipping snapshot ", 0) == 0 ||
                                   (line_in.rfind("  Snapshot ", 0) == 0 && py_strip(line_in).ends_with(" up to date"))))
            snaps_skipped_.insert(snap_t0s_.size() - 1);
        const size_t pc = line_in.find("processing complete:");
        if (pc != std::string::npos) {
            summary_ = py_strip(std::string_view(line_in).substr(line_in.find(':') + 1));
            if (summary_.ends_with('.')) summary_.pop_back();
            sum_counts();
        }
        std::string line = info.only_slices ? std::string() : strip_progress(line_in);
        if (!py_strip(line).empty()) keep.push_back(std::move(line));
    }
    if (!keep.empty()) {
        std::string all;
        for (size_t i = 0; i < keep.size(); i++) all += (i ? "\n" : "") + keep[i];
        append_log(all);
    }
    find_driver_log();
}

// The driver of a job on a simulation keeps the whole log of each run itself, beside the grids ('<output>.runlog'; .partial while
// it runs, .failed after a run that did): the newest of the output that the log named last
void Run::find_driver_log() {
    if (driver_root_.empty()) return;
    std::string newest;
    fs::file_time_type at{};
    for (const char* suffix : runlog::kLogSuffixes) {
        std::error_code ec;
        const auto t = fs::last_write_time(driver_root_ + suffix, ec);
        if (!ec && (newest.empty() || t > at)) newest = driver_root_ + suffix, at = t;
    }
    if (newest.empty() || newest == last_log_path_) return;
    last_log_path_ = newest;
    if (log_path_changed) log_path_changed();
}

// summary_ ("2 processed, 0 skipped, 1 failed") with those of the job's earlier batches added: a job of several simulations,
// or of several slice sizes, has a batch for each
void Run::sum_counts() {
    auto all = counts_;
    std::string text;
    for (size_t at = 0; at <= summary_.size();) {
        const size_t end = std::min(summary_.find(", ", at), summary_.size());
        const std::string part = summary_.substr(at, end - at);
        const size_t digits = part.find_first_not_of("0123456789");
        if (digits == 0 || digits > 12 || part[digits] != ' ' || part.compare(digits, 4, " of ") == 0) return;
        const std::string what = part.substr(digits);
        auto it = std::find_if(all.begin(), all.end(), [&what](const auto& c) { return c.first == what; });
        if (it == all.end()) it = all.insert(it, {what, 0});
        it->second += std::stoll(part.substr(0, digits));
        at = end + 2;
    }
    counts_ = std::move(all);
    for (const auto& [what, n] : counts_) text += (text.empty() ? "" : ", ") + std::to_string(n) + what;
    summary_ = text;
}

void Run::failed_to_start(const std::string& error_string) {
    const jobs::Step& st = steps_[step_i_];
    append_log("!! could not start " + st.argv[0] + ": " + error_string);
    close_tee(127);
    results_.emplace_back(st.label, 127);
}

void Run::finished(int64_t code, bool normal_exit) {
    if (!py_strip(buffer_).empty()) consume({buffer_});
    buffer_.clear();
    const jobs::Step& st = steps_[step_i_];
    // (a stopped script may still end with 0: its last program has gone before it)
    if (!normal_exit || (stopping_ && code == 0)) code = -1;
    close_tee(code);
    find_driver_log();
    results_.emplace_back(st.label, code);
    if (code != 0 && !stopping_) append_log("!! " + st.label + ": exit " + std::to_string(code));
}

void Run::close_tee(std::optional<int64_t> code) {
    std::FILE* tee = tee_;
    tee_ = nullptr;
    if (tee && std::fclose(tee) != 0)
        append_log(std::string("!! the run log could not be closed (") + std::strerror(errno) + ")");
    if (!code || tee_path_.empty()) return;
    const std::string final_path = tee_path_;
    tee_path_.clear();
    const std::string dest = *code == 0 ? final_path : final_path + ".failed";
    std::error_code ec;
    if (lamina_rename((final_path + ".partial").c_str(), dest.c_str()) == 0) {
        if (*code == 0) fs::remove(final_path + ".failed", ec);
        last_log_path_ = dest;
    } else {
        append_log("!! the run log could not be renamed to " + fs::path(dest).filename().generic_string() + " (" +
                   std::strerror(errno) + ")");
    }
    if (log_path_changed) log_path_changed();
}

void Run::stop() {
    stopping_ = true;
    panel_.status = "Stopping…";
}

std::optional<double> Run::job_left(double t) const {
    const size_t started = snap_t0s_.size();
    if (!total_snaps_ || !started) return std::nullopt;
    const double waiting = double(std::max<int64_t>(0, total_snaps_ - int64_t(started)));
    // the pace of the snapshots computed so far, before one is done that of earlier runs
    double sum = 0, n = 0;
    for (size_t k = 0; k + 1 < started; k++)
        if (!snaps_skipped_.count(k)) sum += snap_t0s_[k + 1] - snap_t0s_[k], n++;
    if (!n && per_snap_prior_) sum = *per_snap_prior_, n = 1;
    if (!n && waiting) return std::nullopt;
    const double pace = n ? sum / n : 0, spent = t - snap_t0s_.back();
    double left = step_eta_ ? step_eta_->first - (t - step_eta_->second) : 0;
    if (left <= 0) left = pace - spent;
    if (snaps_skipped_.count(started - 1)) left = 0;
    if (left > 0) return left + waiting * pace;
    if (!waiting) return std::nullopt;                       // it takes longer than the others did
    return waiting * (left < 0 ? (sum + spent) / (n + 1) : pace);
}

void Run::set_step_left(std::optional<double> seconds) {
    step_eta_.reset();
    if (seconds) step_eta_ = std::make_pair(*seconds, now());
}

std::string Run::left_text(double t) const {
    auto left = job_left(t);
    const char* const part = left ? "" : boxes_ ? "this box " : total_snaps_ > 1 ? "this snapshot " : steps_.size() > 1 ? "this step " : "";
    if (!left && step_eta_) left = step_eta_->first - (t - step_eta_->second);
    if (!left || *left <= 0) return "";
    return part + ("~" + times::duration(*left)) + " left" + (*part ? "" : " (done ~" + hhmm_in(*left) + ")");
}

std::string Run::time_left() const {
    if (!job_t0_) return "";
    const double t = now();
    const std::string left = left_text(t);
    return left.empty() ? clock_text(t - *job_t0_) + " elapsed" : left.substr(0, left.find(" ("));
}

void Run::tick() {
    if (!job_t0_) return;
    const double t = now();
    const std::string left = left_text(t);
    panel_.clock = clock_text(t - *job_t0_) + (left.empty() ? "" : " · " + left);
}

Finish Run::finish() {
    Finish f;
    const int n = static_cast<int>(steps_.size());
    int ok = 0;
    for (const auto& r : results_)
        if (r.second == 0) ok++;
    f.steps = n;
    f.ok = ok;
    f.stopped = stopping_;
    f.took = job_t0_ ? took_text(now() - *job_t0_) : "";
    job_t0_.reset();
    panel_.clock = f.took.empty() ? "" : "took " + f.took;
    const std::string wrong = ok < n     ? n > 1 ? std::to_string(n - ok) + " of " + std::to_string(n) + " steps failed" : ""
                              : problems_ ? std::to_string(problems_) + " problem line" + plural(problems_) + " in the log"
                                          : "";
    if (stopping_) panel_.status = "Stopped";
    else if (ok == n) panel_.status = "Finished" + (wrong.empty() ? "" : " with " + wrong);
    else panel_.status = wrong.empty() ? "Failed" : wrong;
    panel_.snap_label = summary_;
    bar_range(0, std::max(n, 1));
    bar_value(ok);
    bar_format(n > 1 ? "%v/%m steps OK" : ok == n ? "done" : stopping_ ? "stopped" : "failed");
    for (const auto& r : results_)
        if (r.second != 0) f.failed_codes.push_back(r.second);
    if (!f.failed_codes.empty() && !stopping_) f.diagnoses = runlog::diagnose(job_text_, f.failed_codes);
    if (!stopping_) {
        f.notify_title = ok == n ? "Finished" : "Failed";
        f.notify_text = (wrong.empty() ? "" : ": " + wrong) + (f.took.empty() ? "" : ", took " + f.took);
    }
    return f;
}

}  // namespace lamina::jobrun
