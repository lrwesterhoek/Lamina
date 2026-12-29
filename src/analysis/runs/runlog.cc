// The run logs of earlier runs, read back (runlog.h). Each reader follows a regular expression,
// written out by hand: every one of them is deterministic (no choice a backtracking engine could undo), so a
// left-to-right scan finds the match Python's re finds.
#include "runlog.h"
#include "run_layout.h"

#include "../../field_table.h"
#include "../../posix_compat.h"
#include <signal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <locale>
#include <map>
#include <mutex>
#include <regex>
#ifndef _WIN32
#include <poll.h>
#endif
#include <set>
#include <sstream>
#include <unordered_map>

#include "../base/ascii.h"
#include "../base/proc.h"
#include "../base/util.h"

namespace lamina::runlog {

// ===================================================================================================== Python text
bool py_space(char c) {
    const auto u = static_cast<unsigned char>(c);
    return u == ' ' || (u >= '\t' && u <= '\r') || (u >= 0x1c && u <= 0x1f);
}

std::string py_strip(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && py_space(s[a])) a++;
    while (b > a && py_space(s[b - 1])) b--;
    return std::string(s.substr(a, b - a));
}

std::vector<std::string> py_split(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && py_space(s[i])) i++;
        size_t j = i;
        while (j < s.size() && !py_space(s[j])) j++;
        if (j > i) out.emplace_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

std::vector<std::string> words(std::string text) {
    std::replace(text.begin(), text.end(), ',', ' ');
    return py_split(text);
}

std::vector<std::string> py_splitlines(std::string_view s) {
    std::vector<std::string> out;
    size_t start = 0, i = 0;
    while (i < s.size()) {
        const auto u = static_cast<unsigned char>(s[i]);
        size_t len = 0;   // the line boundary's length at i
        if (u == '\n' || u == '\v' || u == '\f' || u == 0x1c || u == 0x1d || u == 0x1e) len = 1;
        else if (u == '\r') len = (i + 1 < s.size() && s[i + 1] == '\n') ? 2 : 1;
        else if (u == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x85) len = 2;   // U+0085
        else if (u == 0xE2 && i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                 (static_cast<unsigned char>(s[i + 2]) == 0xA8 || static_cast<unsigned char>(s[i + 2]) == 0xA9)) len = 3;
        if (len) {
            out.emplace_back(s.substr(start, i - start));
            i += len;
            start = i;
        } else {
            i++;
        }
    }
    if (start < s.size()) out.emplace_back(s.substr(start));
    return out;
}

// CPython's UTF-8 decoder with errors='replace': one U+FFFD for each maximal part of an ill-formed sequence.
std::string utf8_replace(std::string_view b) {
    static const char kRep[] = "\xEF\xBF\xBD";
    std::string out;
    out.reserve(b.size());
    size_t i = 0;
    const size_t n = b.size();
    auto byte = [&](size_t k) { return static_cast<unsigned char>(b[k]); };
    while (i < n) {
        const unsigned char c = byte(i);
        if (c < 0x80) {
            out.push_back(char(c));
            i++;
            continue;
        }
        int need = 0;
        unsigned char lo = 0x80, hi = 0xBF;   // the allowed range of the first continuation byte
        if (c >= 0xC2 && c <= 0xDF) need = 1;
        else if (c == 0xE0) need = 2, lo = 0xA0;
        else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) need = 2;
        else if (c == 0xED) need = 2, hi = 0x9F;
        else if (c == 0xF0) need = 3, lo = 0x90;
        else if (c >= 0xF1 && c <= 0xF3) need = 3;
        else if (c == 0xF4) need = 3, hi = 0x8F;
        if (need == 0) {
            out += kRep;
            i++;
            continue;
        }
        size_t k = 1;
        for (; k <= size_t(need); k++) {
            if (i + k >= n) break;
            const unsigned char d = byte(i + k);
            const unsigned char l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
            if (d < l || d > h) break;
        }
        if (k == size_t(need) + 1) {
            out.append(b.substr(i, k));
            i += k;
        } else {
            out += kRep;
            i += k;
        }
    }
    return out;
}

std::string universal_newlines(std::string_view t) {
    std::string out;
    out.reserve(t.size());
    for (size_t i = 0; i < t.size(); i++) {
        if (t[i] == '\r') {
            out.push_back('\n');
            if (i + 1 < t.size() && t[i + 1] == '\n') i++;
        } else {
            out.push_back(t[i]);
        }
    }
    return out;
}

namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// digitpart = digit (['_'] digit)*, from i; the end (i when none)
size_t digitpart(std::string_view s, size_t i) {
    if (i >= s.size() || !is_digit(s[i])) return i;
    size_t j = i + 1;
    while (j < s.size()) {
        if (is_digit(s[j])) j++;
        else if (s[j] == '_' && j + 1 < s.size() && is_digit(s[j + 1])) j += 2;
        else break;
    }
    return j;
}

std::string lower_ascii(std::string_view s) {
    return ascii::lower(std::string(s));
}

std::optional<double> float_text_(std::string_view raw) {
    const std::string s = py_strip(raw);
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
    const std::string rest = lower_ascii(std::string_view(s).substr(i));
    if (rest == "inf" || rest == "infinity") return neg ? -HUGE_VAL : HUGE_VAL;
    if (rest == "nan") return neg ? -std::nan("") : std::nan("");
    size_t j = digitpart(s, i);
    const bool int_digits = j > i;
    bool frac_digits = false;
    if (j < s.size() && s[j] == '.') {
        const size_t k = digitpart(s, j + 1);
        frac_digits = k > j + 1;
        j = k;
    }
    if (!int_digits && !frac_digits) return std::nullopt;
    if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
        size_t k = j + 1;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) k++;
        const size_t e = digitpart(s, k);
        if (e == k) return std::nullopt;
        j = e;
    }
    if (j != s.size()) return std::nullopt;
    std::string clean;
    for (char c : s) if (c != '_') clean.push_back(c);
    std::istringstream is(clean);
    is.imbue(std::locale::classic());
    double v = 0;
    is >> v;
    if (is.fail()) {   // out of range: Python gives inf or 0
        const auto e = clean.find_first_of("eE");
        const bool big = e == std::string::npos || clean.find('-', e) == std::string::npos;
        return big ? (neg ? -HUGE_VAL : HUGE_VAL) : (neg ? -0.0 : 0.0);
    }
    return v;
}

}  // namespace

std::optional<double> py_float_text(std::string_view s) { return float_text_(s); }

std::optional<int64_t> py_int_text(std::string_view raw) {
    const std::string s = py_strip(raw);
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
    const size_t j = digitpart(s, i);
    if (j == i || j != s.size()) return std::nullopt;
    int64_t v = 0;
    for (size_t k = i; k < j; k++) {
        if (s[k] == '_') continue;
        if (v > (INT64_MAX - (s[k] - '0')) / 10) return std::nullopt;
        v = v * 10 + (s[k] - '0');
    }
    return neg ? -v : v;
}

std::optional<double> py_float(const json::value& v) {
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_double()) return v.as_double();
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    if (v.is_string()) return float_text_(std::string_view(v.as_string()));
    return std::nullopt;
}

std::optional<int64_t> py_int(const json::value& v) {
    if (v.is_int64()) return v.as_int64();
    if (v.is_uint64()) return v.as_uint64() <= uint64_t(INT64_MAX) ? std::optional<int64_t>(int64_t(v.as_uint64())) : std::nullopt;
    if (v.is_double()) {
        const double d = v.as_double();
        if (!std::isfinite(d) || std::fabs(d) >= 9.2e18) return std::nullopt;
        return int64_t(std::trunc(d));
    }
    if (v.is_bool()) return v.as_bool() ? 1 : 0;
    if (v.is_string()) return py_int_text(std::string_view(v.as_string()));
    return std::nullopt;
}

// shlex.split(s) (posix, whitespace_split, no comments)
std::optional<std::vector<std::string>> shlex_split(std::string_view s) {
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    std::vector<std::string> out;
    size_t i = 0;
    for (;;) {
        std::string token;
        bool quoted = false;
        char state = ' ', escaped_state = 'a';
        bool eof_token = false;
        for (;;) {
            const bool end = i >= s.size();
            const char c = end ? '\0' : s[i++];
            if (state == ' ') {
                if (end) { eof_token = true; break; }
                if (ws(c)) {
                    if (!token.empty() || quoted) break;
                    continue;
                }
                if (c == '\\') { escaped_state = 'a'; state = c; }
                else if (c == '\'' || c == '"') state = c;
                else { token = std::string(1, c); state = 'a'; }
            } else if (state == '\'' || state == '"') {
                quoted = true;
                if (end) return std::nullopt;                       // No closing quotation
                if (c == state) state = 'a';
                else if (c == '\\' && state == '"') { escaped_state = state; state = c; }
                else token.push_back(c);
            } else if (state == '\\') {
                if (end) return std::nullopt;                       // No escaped character
                if ((escaped_state == '\'' || escaped_state == '"') && c != state && c != escaped_state)
                    token.push_back(state);
                token.push_back(c);
                state = escaped_state;
            } else {   // 'a'
                if (end) { eof_token = true; break; }
                if (ws(c)) {
                    state = ' ';
                    if (!token.empty() || quoted) break;
                    continue;
                }
                if (c == '\'' || c == '"') state = c;
                else if (c == '\\') { escaped_state = 'a'; state = c; }
                else token.push_back(c);
            }
        }
        if (token.empty() && !quoted) {
            if (eof_token || i >= s.size()) break;
            continue;
        }
        out.push_back(token);
        if (eof_token) break;
    }
    return out;
}

// ===================================================================================================== files
namespace {

std::string basename_of(const std::string& p) {
    const auto k = p.rfind('/');
    return k == std::string::npos ? p : p.substr(k + 1);
}

std::string parent_of(const std::string& p) {   // pathlib's parent of a normalised path
    const auto k = p.rfind('/');
    if (k == std::string::npos) return ".";
    if (k == 0) return "/";
    return lamina_folder(p.substr(0, k + 1));
}

std::string join(const std::string& a, const std::string& b) {
    if (a == ".") return py_path(b);
    return py_path(a + "/" + b);
}

bool stat_ok(const std::string& p, struct stat& st) { return ::stat(p.c_str(), &st) == 0; }

// os.stat's st_mtime as CPython computes it (seconds + nanoseconds * 1e-9 in double)
double mtime_of(const struct stat& st) {
#ifdef __APPLE__
    return double(st.st_mtimespec.tv_sec) + double(st.st_mtimespec.tv_nsec) * 1e-9;
#else
    return double(st.st_mtim.tv_sec) + double(st.st_mtim.tv_nsec) * 1e-9;
#endif
}
std::optional<double> mtime(const std::string& p) {
    struct stat st;
    if (!stat_ok(p, st)) return std::nullopt;
    return mtime_of(st);
}

std::optional<std::string> read_bytes(const std::string& p, int64_t offset = 0, int64_t count = -1) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::nullopt;
    if (offset > 0) f.seekg(offset);
    std::string out;
    if (count < 0) {
        std::ostringstream ss;
        ss << f.rdbuf();
        out = ss.str();
    } else {
        out.resize(size_t(count));
        f.read(out.data(), count);
        out.resize(size_t(f.gcount()));
    }
    if (f.bad()) return std::nullopt;
    return out;
}

// Python's `json.loads(Path(p).read_text())`: nullopt when unreadable, not UTF-8 or not JSON (NaN and Infinity read).
std::optional<json::value> load_json(const std::string& p) {
    const auto b = read_bytes(p);
    if (!b) return std::nullopt;
    boost::system::error_code ec;
    json::value v = parse_json(*b, ec);
    if (ec) return std::nullopt;
    return v;
}

bool truthy(const json::value* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return v->as_bool();
    if (v->is_int64()) return v->as_int64() != 0;
    if (v->is_uint64()) return v->as_uint64() != 0;
    if (v->is_double()) return v->as_double() != 0.0;
    if (v->is_string()) return !v->as_string().empty();
    if (v->is_array()) return !v->as_array().empty();
    return !v->as_object().empty();
}

// datetime.fromtimestamp(t) to the microsecond, as an integer (ROUND_HALF_EVEN on the fraction)
int64_t micro_key(double t) {
    double ip = 0;
    double frac = std::modf(t, &ip);
    double us = std::nearbyint(frac * 1e6);
    int64_t sec = int64_t(ip);
    if (us >= 1e6) { us -= 1e6; sec += 1; }
    if (us < 0) { us += 1e6; sec -= 1; }
    return sec * 1000000 + int64_t(us);
}

}  // namespace

std::string local_time_text(double t, const char* fmt) {
    const int64_t k = micro_key(t);
    time_t s = time_t(k >= 0 ? k / 1000000 : -((-k + 999999) / 1000000));
    struct tm tm {};
    localtime_r(&s, &tm);
    char buf[64];
    std::strftime(buf, sizeof buf, fmt, &tm);
    return buf;
}

std::optional<std::pair<int, std::string>> capture(const std::vector<std::string>& argv, double timeout,
                                                   const std::vector<std::string>* env) {
#ifdef _WIN32
    if (!argv.empty() && argv[0] == "ps") {               // (no ps on Windows: the process table, as ps prints it)
        std::string out;
        const int rc = ps_emulate(argv, out);
        return std::make_pair(rc, out);
    }
#endif
    try {
        ChildSpec spec;
        spec.argv = argv;
        spec.env = env;
        spec.search_path = true;
        spec.pipe_stdout = true;
        spec.stderr_devnull = true;
        Child c(spec);
        std::string out;
        const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
        char b[8192];
        for (;;) {
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count();
            if (left <= 0) {
                c.signal(SIGKILL);
                c.wait();
                return std::nullopt;
            }
            struct pollfd pf {c.out_fd(), POLLIN, 0};
            const int r = ::poll(&pf, 1, int(left));
            if (r < 0 && errno == EINTR) continue;
            if (r == 0) continue;
            const ssize_t k = ::read(c.out_fd(), b, sizeof b);
            if (k > 0) out.append(b, size_t(k));
            else if (k == 0 || errno != EINTR) break;
        }
        c.close_out();
        return std::make_pair(c.wait(), out);
    } catch (const Interrupted&) {
        throw;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

bool is_run_file(const std::string& name) {
    if (name.find(kProgressSuffix) != std::string::npos || name.find(kLockSuffix) != std::string::npos ||
        name.find(kCheckpointSuffix) != std::string::npos || ends_with(name, ".part.tmp"))
        return true;
    size_t k = name.size();   // '\.(part|unfinished)\.\d+$'
    while (k > 0 && is_digit(name[k - 1])) k--;
    const std::string stem = name.substr(0, k);
    return k < name.size() && (ends_with(stem, ".part.") || ends_with(stem, ".unfinished."));
}

std::string log_prefix(const std::string& name) {
    for (const char* sfx : kLogSuffixes)
        if (ends_with(name, sfx)) return name.substr(0, name.size() - std::strlen(sfx));
    return name;
}

std::vector<std::string> set_files(const std::string& dir, const std::string& prefix) {
    const std::string head = prefix + ".";
    std::set<std::string> names;
    for (const auto& name : list_dir(dir))
        if (starts_with(name, head)) names.insert(name);
    std::map<std::string, bool> known;         // is there a set of this longer prefix?
    const auto is_set = [&](const std::string& p) {
        const auto [it, fresh] = known.emplace(p, false);
        if (!fresh) return it->second;
        bool found = names.count(p + ".manifest.json") > 0;
        for (const char* sfx : kLogSuffixes) found = found || names.count(p + sfx) > 0;
        for (const auto& row : fieldtable::kRows)
            found = found || names.count(p + "." + row.suffix) > 0 || names.count(p + ".a_" + row.suffix) > 0;
        return it->second = found;
    };
    std::vector<std::string> out;
    for (const auto& name : names) {
        bool other = false;
        for (size_t k = name.find('.', head.size()); k != std::string::npos && !other; k = name.find('.', k + 1))
            other = is_set(name.substr(0, k));
        if (!other) out.push_back(name);
    }
    return out;
}

// ===================================================================================================== durations
std::optional<double> parse_duration(std::string_view t) {
    double total = 0;
    bool found = false;
    size_t i = 0;
    while (i < t.size()) {
        if (!(is_digit(t[i]) || t[i] == '.')) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < t.size() && (is_digit(t[j]) || t[j] == '.')) j++;
        size_t k = j;
        while (k < t.size() && py_space(t[k])) k++;
        if (k < t.size() && (t[k] == 'h' || t[k] == 'm' || t[k] == 's')) {
            const auto v = float_text_(t.substr(i, j - i));
            if (!v) return std::nullopt;   // Python raises here ('1.2.3')
            total += *v * (t[k] == 'h' ? 3600 : t[k] == 'm' ? 60 : 1);
            found = true;
            i = k + 1;
        } else {
            i = j;
        }
    }
    return found ? std::optional<double>(total) : std::nullopt;
}

std::string format_duration(std::optional<double> sec) {
    if (!sec) return "\xE2\x80\x94";
    const auto n = int64_t(std::nearbyint(*sec));
    auto fdiv = [](int64_t a, int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); };
    auto fmod_ = [&](int64_t a, int64_t b) { return a - fdiv(a, b) * b; };
    const int64_t h = fdiv(n, 3600), m = fdiv(fmod_(n, 3600), 60), s = fmod_(n, 60);
    char buf[64];
    if (h) std::snprintf(buf, sizeof buf, "%lld h %02lld min", (long long)h, (long long)m);
    else if (m) std::snprintf(buf, sizeof buf, "%lld min %02lld s", (long long)m, (long long)s);
    else std::snprintf(buf, sizeof buf, "%lld s", (long long)s);
    return buf;
}

// ===================================================================================================== processes
std::optional<bool> pid_alive(const json::value& v) {
    const auto pid = py_int(v);
    if (!pid || *pid <= 0 || *pid > INT_MAX) return std::nullopt;
    if (::kill(pid_t(*pid), 0) == 0) return true;
    if (errno == ESRCH) return false;
    if (errno == EPERM) return true;
    return std::nullopt;
}

std::optional<bool> dtfe_pid_alive(const json::value& v) {
    const auto alive = pid_alive(v);
    if (!alive || !*alive) return alive;
    const auto pr = capture({"ps", "-p", std::to_string(*py_int(v)), "-o", "comm="}, 5.0);
    if (!pr) return alive;
    std::string comm = py_strip(pr->second);
    if (pr->first != 0 || comm.empty()) return false;
    while (!comm.empty() && comm.back() == '/') comm.pop_back();
    const std::string name = basename_of(comm);
    return name == "DTFE" || name == "PS-DTFE" || starts_with(name, "DTFE-") || starts_with(name, "PS-DTFE-");
}

std::optional<json::object> read_progress(const std::string& path) {
    auto v = load_json(path);
    if (!v || !v->is_object()) return std::nullopt;
    json::object d = v->as_object();
    const json::value* pid = d.if_contains("pid");
    const auto alive = dtfe_pid_alive(pid ? *pid : json::value(nullptr));
    d["state"] = alive ? (*alive ? "running" : "died") : "unknown";
    return d;
}

namespace {

std::string fmt_fixed(double v, int digits) {
    if (std::isnan(v)) return "nan";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}

// str(value) as Python writes a JSON value it read
std::string py_str(const json::value& v) {
    if (v.is_string()) return std::string(v.as_string());
    if (v.is_bool()) return v.as_bool() ? "True" : "False";
    if (v.is_null()) return "None";
    if (v.is_int64()) return std::to_string(v.as_int64());
    if (v.is_uint64()) return std::to_string(v.as_uint64());
    if (v.is_double()) {
        const double d = v.as_double();
        if (std::isnan(d)) return "nan";
        if (std::isinf(d)) return d > 0 ? "inf" : "-inf";
        return py_float_repr(d);
    }
    return py_json_dumps(v);
}

}  // namespace

std::string progress_text(const json::object* d) {
    if (!d || d->empty()) return "";
    std::vector<std::string> bits;
    auto get = [&](const char* k) -> const json::value* { return d->if_contains(k); };
    const json::value* ph = get("phase");
    const std::string phase = truthy(ph) ? py_strip(py_str(*ph)) : "";
    std::string frac;
    const json::value* done = get("done");
    const json::value* total = get("total");
    if (done && total) {
        const auto di = py_int(*done), ti = py_int(*total);
        if (di && ti) {
            frac = std::to_string(*di) + "/" + std::to_string(*ti);
            const auto df = py_float(*done), tf = py_float(*total);
            if (df && tf && *tf > 0) frac += " (" + fmt_fixed(100.0 * *df / *tf, 0) + "%)";
        }
    }
    std::string head = phase;
    if (!frac.empty()) head += (head.empty() ? "" : " ") + frac;
    if (!head.empty()) bits.push_back(head);
    const json::value* st = get("state");
    if (st && st->is_string() && st->as_string() == "died") {
        bits.push_back("died");
    } else {
        for (const char* key : {"eta_s", "elapsed_s"}) {
            const json::value* x = get(key);
            const auto v = x ? py_float(*x) : std::nullopt;
            if (!v || *v < 0 || !std::isfinite(*v)) continue;
            bits.push_back(key[1] == 't' ? "~" + times::duration(*v) + " left" : "elapsed " + format_duration(*v));
            break;
        }
        if (const json::value* r = get("rss_gb")) {
            if (const auto v = py_float(*r)) bits.push_back(fmt_fixed(*v, 1) + " GB");
        }
    }
    std::string out;
    for (size_t k = 0; k < bits.size(); k++) out += (k ? ", " : "") + bits[k];
    return out;
}

// ===================================================================================================== header lines
namespace {

size_t skip_ws(std::string_view t, size_t i, size_t end) {
    while (i < end && py_space(t[i])) i++;
    return i;
}

bool at(std::string_view t, size_t i, size_t end, std::string_view lit) {
    return i + lit.size() <= end && t.compare(i, lit.size(), lit) == 0;
}

// The next line start at or after i (a line starts at 0 and after each '\n'), < end; npos when none.
size_t line_start_from(std::string_view t, size_t i, size_t end) {
    if (i == 0) return 0 < end ? 0 : std::string_view::npos;
    if (i <= end && i > 0 && t[i - 1] == '\n') return i < end ? i : std::string_view::npos;
    const size_t k = t.find('\n', i);
    if (k == std::string_view::npos || k + 1 >= end) return std::string_view::npos;
    return k + 1;
}

// `^\s*LABEL\s+:\s+` (ws in the sense of Python's \s; the \s* and \s+ may cross line ends, as re's do): where the value
// after it starts, or npos. 'labels' are alternatives.
size_t label_colon(std::string_view t, size_t p, size_t end, std::initializer_list<std::string_view> labels,
                    bool ws_before_colon_optional = false, bool ws_after_colon_optional = false) {
    const size_t q = skip_ws(t, p, end);
    for (auto lab : labels) {
        if (!at(t, q, end, lab)) continue;
        const size_t r = q + lab.size();
        const size_t r2 = skip_ws(t, r, end);
        if (r2 == r && !ws_before_colon_optional) return std::string_view::npos;
        if (r2 >= end || t[r2] != ':') return std::string_view::npos;
        const size_t r3 = skip_ws(t, r2 + 1, end);
        if (r3 == r2 + 1 && !ws_after_colon_optional) return std::string_view::npos;
        return r3;
    }
    return std::string_view::npos;
}

// The first line start in [pos, end) for which f(p) gives a value (not npos), and that value.
template <class F>
std::pair<size_t, size_t> first_line(std::string_view t, size_t pos, size_t end, F f) {
    for (size_t p = line_start_from(t, pos, end); p != std::string_view::npos; p = line_start_from(t, p + 1, end)) {
        const size_t v = f(p);
        if (v != std::string_view::npos) return {p, v};
    }
    return {std::string_view::npos, std::string_view::npos};
}

size_t eol(std::string_view t, size_t i, size_t end) {
    const size_t k = t.find('\n', i);
    return (k == std::string_view::npos || k > end) ? end : k;
}

size_t digits_end(std::string_view t, size_t i, size_t end) {
    while (i < end && is_digit(t[i])) i++;
    return i;
}

int64_t to_int(std::string_view s) {
    int64_t v = 0;
    for (char c : s) v = v * 10 + (c - '0');
    return v;
}

// The device that a run's header names in t[pos, end): 'cpu', 'gpu' (runs of older versions) or ''
std::string read_device(std::string_view t, size_t pos, size_t end) {
    if (t.substr(pos, end - pos).find("the GPU deposit was removed") != std::string_view::npos) return "cpu";   // (with --gpu)
    std::string val;
    bool any = false;
    size_t p = line_start_from(t, pos, end);
    while (p != std::string_view::npos) {
        const size_t v = label_colon(t, p, end, {"'_a' interpolation", "PS deposit"});
        if (v != std::string_view::npos) {
            const size_t e = eol(t, v, end);
            val = py_strip(t.substr(v, e - v));
            any = true;
            p = line_start_from(t, e, end);
            if (p != std::string_view::npos && p <= e) p = line_start_from(t, e + 1, end);
            continue;
        }
        p = line_start_from(t, p + 1, end);
    }
    if (!any) return "";
    if (starts_with(val, "CPU")) return "cpu";
    return val.find(" GPU") != std::string::npos ? "gpu" : "";
}

}  // namespace

// ===================================================================================================== records
bool RunRecord::older() const { return !command.empty() && header_run_mode.empty(); }

bool RunRecord::has(const std::string& flag) const {
    for (const auto& w : py_split(command))
        if (w == flag) return true;
    return false;
}

bool RunRecord::exact() const { return header_average.empty() ? has("--exact") : header_average == "exact"; }
bool RunRecord::face_gradient() const {
    return header_gradient.empty() ? has("--face-gradient") : header_gradient == "face";
}
bool RunRecord::volume_weighted() const {
    return header_moments.empty() ? has("--ps-volume-weighted") : header_moments == "volume";
}
std::string RunRecord::estimator() const {
    return starts_with(binary, "PS-DTFE") ? "ps" : starts_with(binary, "DTFE") ? "dtfe" : "";
}
std::string RunRecord::precision() const { return ends_with(binary, "-double") ? "double" : "single"; }
int RunRecord::dim() const { return binary.find("-2d") != std::string::npos ? 2 : 3; }

namespace {

// The first `<lit>(\d+)` in s ('lit' ends in a space): the number, or nullopt.
std::optional<int64_t> num_after(std::string_view s, std::string_view lit) {
    for (size_t k = s.find(lit); k != std::string_view::npos; k = s.find(lit, k + 1)) {
        const size_t a = k + lit.size(), b = digits_end(s, a, s.size());
        if (b > a) return to_int(s.substr(a, b - a));
    }
    return std::nullopt;
}

// `--partition (\d+) (\d+)(?: (\d+))?`
std::vector<int64_t> partition_groups(std::string_view s) {
    const std::string_view lit = "--partition ";
    for (size_t k = s.find(lit); k != std::string_view::npos; k = s.find(lit, k + 1)) {
        size_t a = k + lit.size(), b = digits_end(s, a, s.size());
        if (b == a) continue;
        std::vector<int64_t> g{to_int(s.substr(a, b - a))};
        if (b >= s.size() || s[b] != ' ') continue;
        const size_t c = b + 1, d = digits_end(s, c, s.size());
        if (d == c) continue;
        g.push_back(to_int(s.substr(c, d - c)));
        if (d < s.size() && s[d] == ' ') {
            const size_t e = digits_end(s, d + 1, s.size());
            if (e > d + 1) g.push_back(to_int(s.substr(d + 1, e - d - 1)));
        }
        return g;
    }
    return {};
}

// `(?:^|\s)<opt>` followed by sep: the positions after it
std::vector<size_t> option_at(std::string_view s, std::string_view opt) {
    std::vector<size_t> out;
    for (size_t k = s.find(opt); k != std::string_view::npos; k = s.find(opt, k + 1))
        if (k == 0 || py_space(s[k - 1])) out.push_back(k + opt.size());
    return out;
}

}  // namespace

std::optional<int64_t> RunRecord::grid() const { return num_after(command, "--grid "); }
int64_t RunRecord::partitions() const {
    const auto g = partition_groups(command);
    if (g.empty()) return 1;
    int64_t p = 1;
    for (auto v : g) p *= v;
    return p;
}
int64_t RunRecord::partition() const {
    const auto g = partition_groups(command);
    return g.empty() ? 0 : g[0];
}
int64_t RunRecord::max_concurrent() const { return num_after(command, "--max-concurrent ").value_or(0); }
std::optional<int64_t> RunRecord::nsub() const {
    const auto n = num_after(command, "--subsamples ");
    return n ? n : header_nsub;
}
bool RunRecord::gpu() const { return header_device.empty() ? has("--gpu") : header_device == "gpu"; }
bool RunRecord::sliced() const { return has("--sample-points"); }

std::vector<std::string> RunRecord::fields() const {   // `--field ((?:(?!--)\S+\s*)+)`
    const std::string_view s = command, lit = "--field ";
    for (size_t k = s.find(lit); k != std::string_view::npos; k = s.find(lit, k + 1)) {
        size_t i = k + lit.size(), reps = 0;
        while (i < s.size() && !at(s, i, s.size(), "--") && !py_space(s[i])) {
            while (i < s.size() && !py_space(s[i])) i++;
            while (i < s.size() && py_space(s[i])) i++;
            reps++;
        }
        if (reps) return py_split(s.substr(k + lit.size(), i - k - lit.size()));
    }
    return {};
}

std::string RunRecord::stream_twins() const {
    const std::vector<std::string> words = py_split(command);
    std::string twins;
    if (auto it = std::find(words.begin(), words.end(), "--ps-stream-twins"); it != words.end())
        while (++it != words.end() && it->rfind("--", 0) != 0) twins += (twins.empty() ? "" : " ") + *it;
    return !twins.empty() ? twins : has("--ps-no-stream-average") || has("--per-tet-gradient") ? "" : "all";
}

std::string RunRecord::density_weighted() const {
    const auto f = fields();
    std::string out;
    for (const char* name : {"velocity", "divergence", "shear", "vorticity"})
        if (std::find(f.begin(), f.end(), std::string(name) + "Rho_a") != f.end())
            out += (out.empty() ? "" : " ") + std::string(name);
    return out;
}

std::string RunRecord::merge() const {   // `(?:^|\s)--ps-merge[ =](\S+)`
    const std::string_view s = command;
    for (size_t a : option_at(s, "--ps-merge")) {
        if (a >= s.size() || (s[a] != ' ' && s[a] != '=')) continue;
        size_t b = a + 1;
        while (b < s.size() && !py_space(s[b])) b++;
        if (b > a + 1) return std::string(s.substr(a + 1, b - a - 1));
    }
    return "";
}

std::string RunRecord::run_mode() const { return header_run_mode.empty() ? "performance" : header_run_mode; }

std::string method_text(int64_t partitions, bool tessellation_cache, const std::vector<std::string>& others) {
    std::string out = partitions > 1 ? "split" : partitions == 1 ? "whole" : "";
    if (tessellation_cache) out += (out.empty() ? "" : " ") + std::string("--tessellation-cache");
    for (const auto& w : others) out += (out.empty() ? "" : " ") + w;
    return out;
}

std::string RunRecord::word_after(const std::string& option) const {
    const auto w = py_split(command);
    const auto at = std::find(w.begin(), w.end(), option);
    return at == w.end() || at + 1 == w.end() ? "" : *(at + 1);
}
bool RunRecord::smooth() const { return word_after("--ps-elements") == "smooth"; }

std::string RunRecord::method() const {
    std::vector<std::string> others;
    const auto w = py_split(command);
    for (size_t i = 0; i < w.size(); i++)
        for (const char* option : {"--ps-elements", "--ps-smooth-sites", "--ps-subdivide", "--ps-cell-streams", "--ps-per-stream", "--grid-window",
                                   "--interlace", "--ngp", "--cic", "--tsc", "--pcs", "--sph", "--voronoi"}) {
            if (w[i] != option) continue;
            others.push_back(w[i]);
            while (i + 1 < w.size() && !starts_with(w[i + 1], "--")) others.push_back(w[++i]);
            break;
        }
    // (a run that keeps its tessellation for Explore, '--flat-mesh', reads none: it goes as one without the folder, and so
    // does one that keeps its smooth sheet there)
    return method_text(partition_groups(command).empty() ? 0 : partitions(),
                       has("--tessellation-cache") && !has("--flat-mesh") && !smooth(), others);
}

std::string RunRecord::options_text() const {
    if (command.empty()) return "";
    if (older()) return "older version";
    std::vector<std::string> bits;
    const std::string est = estimator();
    if (est == "ps" || est == "dtfe") bits.push_back(smooth() ? "Smooth" : exact() ? "Exact" : "Sampled");
    if (est == "ps") {
        const auto n = nsub();
        if (!exact() && n && *n) bits.push_back(std::to_string(*n) + " sample" + (*n != 1 ? "s" : "") + " per cell axis");
        if (face_gradient()) bits.push_back("face integrals");
        if (has("--ps-vertex-mass")) bits.push_back("own tetrahedron masses");
        if (volume_weighted()) bits.push_back("volume-weighted");
        if (has("--ps-caustics")) bits.push_back("caustics");
        const std::string m = merge();
        if (m == "index-order") bits.push_back("ordered merge");
        else if (m == "completion-order") bits.push_back("completion-order merge");
    }
    if (gpu()) bits.push_back("GPU");
    if (precision() == "double") bits.push_back("double");
    if (partitions() > 1) bits.push_back(std::to_string(partition()) + (dim() == 2 ? "\xC2\xB2" : "\xC2\xB3") + " partitions");
    if (dim() == 2) bits.push_back("2D");
    if (sliced()) bits.push_back("slice");
    std::string out;
    for (size_t k = 0; k < bits.size(); k++) out += (k ? ", " : "") + bits[k];
    return out;
}

json::object RunRecord::settings() const {
    json::object d;
    if (command.empty() || older()) return d;
    const std::string est = estimator();
    d["estimator"] = est.empty() ? "ps" : est;
    d["gpu"] = gpu();
    d["precision"] = precision();
    if (const auto g = grid(); g && *g) d["grid"] = *g;
    if (est == "ps") {
        d["quality"] = smooth() ? "smooth" : exact() ? "exact" : "fast";
        d["face_gradient"] = !has("--per-tet-gradient");
        d["vertex_mass"] = has("--ps-vertex-mass");
        d["volume_weighted"] = volume_weighted();
        d["caustics"] = has("--ps-caustics");
        d["caustic_cusps"] = has("--ps-caustic-cusps");
        d["parallel_triangulation"] = has("--parallel-triangulation");
        d["ordered_merge"] = merge() != "completion-order";
        d["output_prefix"] = prefix.empty() ? "ps_output" : prefix;
        const std::string_view s = command;   // `(?:^|\s)--ps-alpha-shape\s+([0-9.]+)`
        for (size_t a : option_at(s, "--ps-alpha-shape")) {
            const size_t b = skip_ws(s, a, s.size());
            if (b == a) continue;
            size_t e = b;
            while (e < s.size() && (is_digit(s[e]) || s[e] == '.')) e++;
            if (e == b) continue;
            if (const auto v = float_text_(s.substr(b, e - b))) d["alpha_shape"] = *v;
            break;
        }
        if (const auto n = nsub(); n && *n) d["nsub"] = *n;
        const auto f = fields();
        if (!f.empty()) {
            json::array a;
            for (const auto& x : f) a.emplace_back(x);
            d["fields"] = std::move(a);
        }
    } else if (est == "dtfe") {
        d["quality"] = exact() ? "exact" : "fast";
    }
    return d;
}

std::string RunRecord::checkpoint_dir() const { return lamina_in(parent_of(path), prefix + kCheckpointSuffix); }

std::vector<std::string> RunRecord::log_files() const {
    std::vector<std::string> out;
    const std::string base = join(parent_of(path), prefix);
    for (const char* sfx : kLogSuffixes)
        if (is_file(base + sfx)) out.push_back(base + sfx);
    return out;
}

int64_t RunRecord::size_bytes() const {
    int64_t total = 0;
    for (const auto& p : outputs) {
        struct stat st;
        if (stat_ok(p, st)) total += int64_t(st.st_size);
    }
    return total;
}

// ===================================================================================================== parsing
namespace {

// datetime.fromisoformat(ts.replace('Z', '+00:00')).astimezone().replace(tzinfo=None), as ISO 8601
std::optional<std::string> build_time_of(const std::string& ts) {
    std::string s = ts;
    bool utc = false;
    if (!s.empty() && s.back() == 'Z') utc = true, s.pop_back();
    if (s.find('Z') != std::string::npos) return std::nullopt;
    const auto tpos = s.find('T');
    const std::string date = s.substr(0, tpos), time = tpos == std::string::npos ? "" : s.substr(tpos + 1);
    if (tpos != std::string::npos && time.empty()) return std::nullopt;
    auto num = [](const std::string& x, size_t a, size_t n, int& out) {
        if (a + n > x.size()) return false;
        out = 0;
        for (size_t k = a; k < a + n; k++) {
            if (!is_digit(x[k])) return false;
            out = out * 10 + (x[k] - '0');
        }
        return true;
    };
    int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
    if (date.size() == 10 && date[4] == '-' && date[7] == '-') {
        if (!num(date, 0, 4, Y) || !num(date, 5, 2, M) || !num(date, 8, 2, D)) return std::nullopt;
    } else if (date.size() == 8) {
        if (!num(date, 0, 4, Y) || !num(date, 4, 2, M) || !num(date, 6, 2, D)) return std::nullopt;
    } else {
        return std::nullopt;
    }
    if (!time.empty()) {
        const bool colons = time.find(':') != std::string::npos;
        if (colons) {
            if (time.size() == 2) { if (!num(time, 0, 2, h)) return std::nullopt; }
            else if (time.size() == 5 && time[2] == ':') { if (!num(time, 0, 2, h) || !num(time, 3, 2, m)) return std::nullopt; }
            else if (time.size() == 8 && time[2] == ':' && time[5] == ':') {
                if (!num(time, 0, 2, h) || !num(time, 3, 2, m) || !num(time, 6, 2, sec)) return std::nullopt;
            } else return std::nullopt;
        } else {
            if (time.size() == 2) { if (!num(time, 0, 2, h)) return std::nullopt; }
            else if (time.size() == 4) { if (!num(time, 0, 2, h) || !num(time, 2, 2, m)) return std::nullopt; }
            else if (time.size() == 6) { if (!num(time, 0, 2, h) || !num(time, 2, 2, m) || !num(time, 4, 2, sec)) return std::nullopt; }
            else return std::nullopt;
        }
    }
    static const int mdays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = (Y % 4 == 0 && Y % 100 != 0) || Y % 400 == 0;
    if (Y < 1 || M < 1 || M > 12 || D < 1 || D > mdays[M - 1] + (M == 2 && leap) || h > 23 || m > 59 || sec > 59)
        return std::nullopt;
    struct tm tm {};
    tm.tm_year = Y - 1900, tm.tm_mon = M - 1, tm.tm_mday = D, tm.tm_hour = h, tm.tm_min = m, tm.tm_sec = sec;
    char buf[32];
    if (utc) {
        const time_t t = timegm(&tm);
        struct tm lt {};
        localtime_r(&t, &lt);
        std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", &lt);
    } else {
        std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d", Y, M, D, h, m, sec);
    }
    return std::string(buf);
}

// the text-derived fields of a log; 'name' decides 'ok'
void parse_text(RunRecord& rec, std::string_view t) {
    const size_t n = t.size(), npos = std::string_view::npos;
    // ^Build: (\S+) (\S+) \(built ([0-9T:\-]+Z?)\)
    first_line(t, 0, n, [&](size_t p) -> size_t {
        if (!at(t, p, n, "Build: ")) return npos;
        size_t a = p + 7, b = a;
        while (b < n && !py_space(t[b])) b++;
        if (b == a || b >= n || t[b] != ' ') return npos;
        size_t c = b + 1, d = c;
        while (d < n && !py_space(t[d])) d++;
        if (d == c || !at(t, d, n, " (built ")) return npos;
        size_t e = d + 8, f = e;
        while (f < n && (is_digit(t[f]) || t[f] == 'T' || t[f] == ':' || t[f] == '-')) f++;
        if (f == e) return npos;
        size_t g = f;
        if (g < n && t[g] == 'Z') g++;
        if (g >= n || t[g] != ')') return npos;
        rec.binary = std::string(t.substr(a, b - a));
        rec.build_rev = std::string(t.substr(c, d - c));
        rec.build_time = build_time_of(std::string(t.substr(e, g - e)));
        return g;
    });
    // ^RUNNING: (.*)$ and the header of that command, up to the next one
    const auto running = [&](size_t from) {
        return first_line(t, from, n, [&](size_t p) -> size_t { return at(t, p, n, "RUNNING: ") ? p : npos; }).first;
    };
    const size_t r = running(0);
    if (r != npos) {
        const size_t e = eol(t, r, n);
        rec.command = py_strip(t.substr(r + 9, e - r - 9));
        const auto words = py_split(rec.command);
        const std::string exe = words.empty() ? "" : words[0];
        if (rec.binary.empty()) {
            for (const char* name : {"PS-DTFE-2d-double", "DTFE-2d-double", "PS-DTFE-2d", "DTFE-2d", "PS-DTFE-double",
                                     "DTFE-double", "PS-DTFE", "DTFE"})
                if (ends_with(exe, name)) {
                    rec.binary = name;
                    break;
                }
        }
        const size_t nx = running(e);
        const size_t hend = nx == npos ? n : nx;
        // volume averaging / grid deposit : EXACT ... | SAMPLED\b
        first_line(t, e, hend, [&](size_t p) -> size_t {
            const size_t v = label_colon(t, p, hend, {"volume averaging", "grid deposit"});
            if (v == npos) return npos;
            if (at(t, v, hend, "EXACT cell-tetrahedron integration") ||
                at(t, v, hend, "EXACT tetrahedron-cell intersection moments")) {
                rec.header_average = "exact";
                return v;
            }
            if (at(t, v, hend, "SAMPLED") && (v + 7 >= hend || !ascii::word(t[v + 7]))) {
                rec.header_average = "sampled";
                return v;
            }
            return npos;
        });
        first_line(t, e, hend, [&](size_t p) -> size_t {
            const size_t v = label_colon(t, p, hend, {"velocity gradient"});
            if (v == npos) return npos;
            rec.header_gradient = at(t, v, hend, "from EXACT FACE") ? "face" : "per-tet";
            return v;
        });
        first_line(t, e, hend, [&](size_t p) -> size_t {
            const size_t v = label_colon(t, p, hend, {"avg sub-samples (nSub)"}, true, true);
            if (v == npos) return npos;
            const size_t d = digits_end(t, v, hend);
            if (d == v) return npos;
            rec.header_nsub = to_int(t.substr(v, d - v));
            return v;
        });
        first_line(t, e, hend, [&](size_t p) -> size_t {
            const size_t v = label_colon(t, p, hend, {"velocity moments"});
            if (v == npos) return npos;
            rec.header_moments = at(t, v, hend, "volume-weighted") ? "volume" : "other";
            return v;
        });
        rec.header_device = read_device(t, e, hend);
        first_line(t, e, hend, [&](size_t p) -> size_t {
            const size_t v = label_colon(t, p, hend, {"run mode"});
            if (v == npos) return npos;
            for (const char* mode : {"gentle", "balanced", "performance"}) {
                const size_t l = std::strlen(mode);
                if (at(t, v, hend, mode) && (v + l >= hend || !ascii::word(t[v + l]))) {
                    rec.header_run_mode = mode;
                    return v;
                }
            }
            return npos;
        });
    }
    // ^GPU deposit retries: (\d+) \(innocent (\d+), timeout (\d+), oom (\d+), other (\d+)\) -- the last one
    for (size_t p = line_start_from(t, 0, n); p != npos; p = line_start_from(t, p + 1, n)) {
        if (!at(t, p, n, "GPU deposit retries: ")) continue;
        size_t i = p + 21;
        std::vector<int64_t> v;
        bool good = true;
        for (const char* lit : {"", " (innocent ", ", timeout ", ", oom ", ", other "}) {
            if (!at(t, i, n, lit)) { good = false; break; }
            i += std::strlen(lit);
            const size_t d = digits_end(t, i, n);
            if (d == i) { good = false; break; }
            v.push_back(to_int(t.substr(i, d - i)));
            i = d;
        }
        if (!good || !at(t, i, n, ")")) continue;
        rec.gpu_retries = v[0];
        rec.gpu_retries_by_cause.clear();
        for (int k = 0; k < 4; k++) rec.gpu_retries_by_cause.emplace_back(kGpuRetryCauses[k], v[size_t(k) + 1]);
    }
    // total wall time\s*:\s*((?:\d+h\s*)?(?:\d+m\s*)?(?:[\d.]+s)?)
    rec.wall_seconds.reset();
    for (size_t k = t.find("total wall time"); k != npos; k = t.find("total wall time", k + 1)) {
        size_t i = skip_ws(t, k + 15, n);
        if (i >= n || t[i] != ':') continue;
        i = skip_ws(t, i + 1, n);
        const size_t g0 = i;
        for (char unit : {'h', 'm'}) {
            const size_t d = digits_end(t, i, n);
            if (d > i && d < n && t[d] == unit) i = skip_ws(t, d + 1, n);
        }
        size_t d = i;
        while (d < n && (is_digit(t[d]) || t[d] == '.')) d++;
        if (d > i && d < n && t[d] == 's') i = d + 1;
        rec.wall_seconds = parse_duration(t.substr(g0, i - g0));
        break;
    }
    // the summary's 'engine' and 'machine' lines: three parts each -- the last ones
    rec.engine.clear(), rec.machine.clear();
    for (size_t p = line_start_from(t, 0, n); p != npos; p = line_start_from(t, p + 1, n))
        for (std::string* to : {&rec.engine, &rec.machine})
            if (const size_t v = label_colon(t, p, eol(t, p, n), {to == &rec.engine ? "engine" : "machine"}); v != npos) {
                const std::string said = py_strip(t.substr(v, eol(t, v, n) - v));
                if (std::count(said.begin(), said.end(), ',') == 2) *to = said;
            }
    // 'Reading <N> particle data', '<N> particles from', 'the list of <N> particles'; 'at <N> sample points from'
    const auto number_before = [&](std::string_view words) -> int64_t {
        for (size_t k = t.find(words); k != npos; k = t.find(words, k + 1)) {
            size_t a = k;
            while (a > 0 && is_digit(t[a - 1])) a--;
            if (a < k) return to_int(t.substr(a, k - a));
        }
        return 0;
    };
    rec.particles = 0;
    for (const char* words : {" particle data from the input file", " particles from '", " particles ("})
        if (!rec.particles) rec.particles = number_before(words);
    rec.points = number_before(" sample points from '");
    rec.shortened = t.find("partitions are already in the checkpoint") != npos || t.find("--tessellation-cache hit") != npos ||
                    t.find("Lattice cached:") != npos;
    // peak memory \(RSS\)\s*:\s*([\d.]+)\s*GB
    bool rss = false;
    rec.peak_rss_gb.reset();
    for (size_t k = t.find("peak memory (RSS)"); k != npos; k = t.find("peak memory (RSS)", k + 1)) {
        size_t i = skip_ws(t, k + 17, n);
        if (i >= n || t[i] != ':') continue;
        i = skip_ws(t, i + 1, n);
        size_t d = i;
        while (d < n && (is_digit(t[d]) || t[d] == '.')) d++;
        if (d == i || !at(t, skip_ws(t, d, n), n, "GB")) continue;
        rss = true;
        rec.peak_rss_gb = float_text_(t.substr(i, d - i));
        break;
    }
    // 'memory model : <X> GB predicted (auto-tune)', in the short log 'peak memory (RSS) : ... GB, <X> GB planned' -- the last one
    rec.planned_gb.reset();
    for (const char* words : {" GB predicted (auto-tune)", " GB planned\n"}) {
        const size_t k = t.rfind(words);
        if (rec.planned_gb || k == npos) continue;
        size_t a = k;
        while (a > 0 && (is_digit(t[a - 1]) || t[a - 1] == '.')) a--;
        if (a < k) rec.planned_gb = float_text_(t.substr(a, k - a));
        // (an older log's line counts in 1e9 bytes and says so)
        if (rec.planned_gb && t.substr(k, eol(t, k, n) - k).find("(GB of 1e9 B)") != npos) *rec.planned_gb *= gb::kDisk / gb::kMemory;
    }
    // ^\s*(\d+)\s+peak memory footprint -- the last one
    rec.footprint_gb.reset();
    for (size_t p = line_start_from(t, 0, n); p != npos;) {
        const size_t q = skip_ws(t, p, n), d = digits_end(t, q, n);
        if (d > q) {
            const size_t w = skip_ws(t, d, n);
            if (w > d && at(t, w, n, "peak memory footprint")) {
                rec.footprint_gb = double(to_int(t.substr(q, d - q))) / double(int64_t(1) << 30);
                p = line_start_from(t, w + 21, n);
                continue;
            }
        }
        p = line_start_from(t, p + 1, n);
    }
    rec.ok = (rss || rec.wall_seconds.has_value()) && t.find("~~~ ERROR ~~~") == npos &&
             ends_with(basename_of(rec.path), ".runlog");
}

struct CachedFields {
    int64_t size = -1, mtime_ns = 0;
    RunRecord fields;
};
// (never destroyed: the app's scans run on detached threads that may still use them at exit)
std::mutex& g_cache_mu = *new std::mutex;
std::unordered_map<std::string, CachedFields>& g_log_cache = *new std::unordered_map<std::string, CachedFields>;
std::unordered_map<std::string, std::tuple<int64_t, int64_t, bool>>& g_older_cache =
    *new std::unordered_map<std::string, std::tuple<int64_t, int64_t, bool>>;

int64_t mtime_ns_of(const struct stat& st) {
#ifdef __APPLE__
    return int64_t(st.st_mtimespec.tv_sec) * 1000000000 + st.st_mtimespec.tv_nsec;
#else
    return int64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec;
#endif
}

void copy_text_fields(RunRecord& to, const RunRecord& from) {
    to.binary = from.binary, to.build_rev = from.build_rev, to.build_time = from.build_time;
    to.command = from.command, to.header_average = from.header_average, to.header_gradient = from.header_gradient;
    to.header_nsub = from.header_nsub, to.header_moments = from.header_moments, to.header_device = from.header_device;
    to.header_run_mode = from.header_run_mode, to.gpu_retries = from.gpu_retries;
    to.gpu_retries_by_cause = from.gpu_retries_by_cause, to.wall_seconds = from.wall_seconds;
    to.peak_rss_gb = from.peak_rss_gb, to.footprint_gb = from.footprint_gb, to.planned_gb = from.planned_gb, to.ok = from.ok;
    to.shortened = from.shortened, to.engine = from.engine, to.machine = from.machine;
    to.particles = from.particles, to.points = from.points;
}

std::string pathlib_suffix(const std::string& name) {
    const auto i = name.rfind('.');
    if (i == std::string::npos || i == 0 || i == name.size() - 1) return "";
    return name.substr(i);
}

}  // namespace

std::vector<std::string> run_inputs(const RunRecord& rec) {
    std::vector<std::string> words;
    if (auto w = shlex_split(rec.command)) words = std::move(*w);
    else words = py_split(rec.command);
    // `--(?:sample-points|ps-lagrangian-input|scalar-file)\s+(.+?)(?=\s--|$)`: the unquoted path up to the next ' --'
    const std::string_view s = rec.command;
    size_t i = 0;
    while (i < s.size()) {
        size_t best = std::string_view::npos, blen = 0;
        for (std::string_view opt : {"--sample-points", "--ps-lagrangian-input", "--scalar-file"}) {
            const size_t k = s.find(opt, i);
            if (k < best) best = k, blen = opt.size();
        }
        if (best == std::string_view::npos) break;
        const size_t a = best + blen, b = skip_ws(s, a, s.size());
        if (b == a) { i = best + 1; continue; }
        size_t start = b;
        if (b >= s.size()) start = b - 1;        // the last blank is the value then (re backtracks into \s+)
        size_t e = start + 1;
        while (e < s.size() && !(py_space(s[e]) && at(s, e + 1, s.size(), "--"))) e++;
        words.push_back(py_strip(s.substr(start, e - start)));
        i = e;
    }
    const std::string dir = parent_of(rec.path);
    if (auto sd = load_json(join(dir, rec.prefix) + ".gui.json"); sd && sd->is_object()) {
        for (const char* key : {"input_file", "sample_points", "lagrangian_file"}) {
            const json::value* v = sd->as_object().if_contains(key);
            if (truthy(v)) words.push_back(py_str(*v));
        }
    }
    std::set<std::string> found;
    for (const auto& w : words) {
        std::string f = py_path(expand_user(py_path(w)));
        if (!lamina_is_abs(f)) f = join(dir, f);
        if (is_file(f)) found.insert(canonical_path(f));
    }
    return {found.begin(), found.end()};
}

RunRecord parse_runlog(const std::string& path_in, const std::string& sim, std::optional<int64_t> snap, const std::string& kind) {
    RunRecord rec;
    rec.path = py_path(path_in);
    rec.sim = sim;
    rec.kind = kind.empty() && !sim.empty() ? runs::kind_key(runs::kind_of(rec.path, sim)) : kind;
    rec.snap = snap;
    rec.prefix = log_prefix(basename_of(rec.path));
    struct stat st;
    if (!stat_ok(rec.path, st)) return rec;
    rec.finished = mtime_of(st);
    const int64_t size = int64_t(st.st_size), mns = mtime_ns_of(st);
    bool hit = false;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        const auto it = g_log_cache.find(rec.path);
        if (it != g_log_cache.end() && it->second.size == size && it->second.mtime_ns == mns) {
            copy_text_fields(rec, it->second.fields);
            hit = true;
        }
    }
    if (!hit) {
        const auto bytes = read_bytes(rec.path);
        if (!bytes) return rec;
        parse_text(rec, universal_newlines(utf8_replace(*bytes)));
        std::lock_guard<std::mutex> lk(g_cache_mu);
        auto& c = g_log_cache[rec.path];
        c.size = size, c.mtime_ns = mns;
        copy_text_fields(c.fields, rec);
    }
    const auto inputs_v = run_inputs(rec);
    const std::set<std::string> inputs(inputs_v.begin(), inputs_v.end());
    const std::string dir = parent_of(rec.path), log = rec.prefix + ".runlog";
    for (const auto& name : set_files(dir, rec.prefix)) {
        const std::string p = join(dir, name), sfx = pathlib_suffix(name);
        if (!is_file(p) || sfx == ".runlog" || sfx == ".json" || starts_with(name, log) || is_run_file(name)) continue;
        const std::string low = lower_ascii(sfx);
        if (low == ".hdf5" || low == ".h5" || low == ".hdf") continue;
        if (inputs.count(canonical_path(p))) continue;
        rec.outputs.push_back(p);
    }
    std::sort(rec.outputs.begin(), rec.outputs.end());
    return rec;
}

bool older_log(const std::string& path, size_t nbytes) {
    struct stat st;
    if (!stat_ok(path, st)) return false;
    const int64_t size = int64_t(st.st_size), mns = mtime_ns_of(st);
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        const auto it = g_older_cache.find(path);
        if (it != g_older_cache.end() && std::get<0>(it->second) == size && std::get<1>(it->second) == mns)
            return std::get<2>(it->second);
    }
    const auto b = read_bytes(path, 0, int64_t(nbytes));
    if (!b) return false;
    const std::string t = utf8_replace(*b);
    bool found = false;
    first_line(t, 0, t.size(), [&](size_t p) -> size_t {
        const size_t v = label_colon(t, p, t.size(), {"run mode"});
        if (v == std::string::npos) return v;
        for (const char* mode : {"gentle", "balanced", "performance"}) {
            const size_t l = std::strlen(mode);
            if (at(t, v, t.size(), mode) && (v + l >= t.size() || !ascii::word(t[v + l]))) {
                found = true;
                return v;
            }
        }
        return std::string::npos;
    });
    std::lock_guard<std::mutex> lk(g_cache_mu);
    g_older_cache[path] = {size, mns, !found};
    return !found;
}

std::optional<json::object> custom_settings(const RunRecord& rec) {
    auto v = load_json(join(parent_of(rec.path), rec.prefix) + ".gui.json");
    if (!v || !v->is_object() || !truthy(v->as_object().if_contains("input_file"))) return std::nullopt;
    return v->as_object();
}

bool void_candidate(const RunRecord& rec) {
    if (rec.sim.empty() || !rec.snap || !rec.ok || rec.dim() != 3) return false;
    const std::string est = rec.estimator();
    if (est != "ps" && est != "dtfe") return false;
    for (const auto& p : rec.outputs)
        if (ends_with(p, ".a_den") || ends_with(p, ".den")) return true;
    return false;
}

bool meanfield_candidate(const RunRecord& rec) {
    if (!rec.ok || rec.dim() != 3) return false;     // standard DTFE too: its optional fields (lamina meanfield --extra)
    for (const auto& p : rec.outputs)
        if (ends_with(p, ".a_vel") || ends_with(p, ".vel")) return true;
    return false;
}

bool copies_candidate(const RunRecord& rec) {
    if (!rec.ok || rec.dim() != 3) return false;
    for (const auto& p : rec.outputs)
        if (ends_with(p, ".a_den") || ends_with(p, ".den")) return true;
    return false;
}

std::string output_root(const RunRecord& rec) { return join(parent_of(rec.path), rec.prefix); }

// ===================================================================================================== scanning
namespace {

std::string tail_of(const std::string& p, int64_t nbytes = 65536) {
    struct stat st;
    if (!stat_ok(p, st)) return "";
    const int64_t off = std::max<int64_t>(0, int64_t(st.st_size) - nbytes);
    const auto b = read_bytes(p, off, -1);
    return b ? utf8_replace(*b) : "";
}

struct Group {
    std::vector<std::pair<std::string, std::string>> logs;   // (suffix, path), in the order found
    std::string sim, kind;
    std::optional<int64_t> snap;
};

std::optional<RunRecord> read_run(const Group& g) {
    std::optional<std::string> record;
    for (const auto& [sfx, p] : g.logs)
        if (sfx == ".runlog") record = p;
    const std::optional<double> t0 = record ? mtime(*record) : std::nullopt;
    struct Att {
        double t;
        std::string sfx, p;
    };
    std::optional<Att> best;
    for (const auto& [sfx, p] : g.logs) {
        if (sfx == ".runlog") continue;
        const auto t = mtime(p);
        if (!t || (t0 && !(*t > *t0))) continue;
        const Att a{*t, sfx, p};
        if (!best || std::tie(a.t, a.sfx, a.p) > std::tie(best->t, best->sfx, best->p)) best = a;
    }
    if (!record && !best) return std::nullopt;
    RunRecord rec = parse_runlog(record ? *record : best->p, g.sim, g.snap, g.kind);
    if (best) {
        rec.attempt = best->sfx == ".runlog.failed" ? "failed" : "partial";
        rec.attempt_log = best->p;
        rec.attempt_time = best->t;
        const std::string tail = tail_of(best->p);
        std::string cause;
        for (const auto& d : diagnose(tail)) cause += (cause.empty() ? "" : ", ") + d.title;
        rec.attempt_cause = cause;
        // '--resume'(?::|\s+refused|\s+cannot|\s+continues a partitioned run)
        for (size_t k = tail.find("'--resume'"); k != std::string::npos; k = tail.find("'--resume'", k + 1)) {
            const size_t a = k + 10;
            if (a < tail.size() && tail[a] == ':') { rec.attempt_resume_refused = true; break; }
            const size_t b = skip_ws(tail, a, tail.size());
            if (b > a && (at(tail, b, tail.size(), "refused") || at(tail, b, tail.size(), "cannot") ||
                          at(tail, b, tail.size(), "continues a partitioned run"))) {
                rec.attempt_resume_refused = true;
                break;
            }
        }
        if (t0) {
            for (const auto& q : rec.outputs)
                if (mtime(q).value_or(0.0) > *t0 + 5.0) rec.attempt_rewrote++;
        }
        if (best->sfx == ".runlog.partial")
            rec.progress = read_progress(best->p.substr(0, best->p.size() - 8) + ".progress");
    }
    return rec;
}

// Of these output roots, the ones a live process names on its command line; nullopt when ps cannot say.
std::optional<std::set<std::string>> live_roots(const std::vector<std::string>& roots) {
    const auto pr = capture({"ps", "-A", "-ww", "-o", "args="}, 5.0);
    if (!pr) return std::nullopt;
    const std::string& text = pr->second;
    std::set<std::string> out;
    for (const auto& r : roots) {
        for (size_t k = text.find(r); k != std::string::npos; k = text.find(r, k + 1)) {
            const size_t e = k + r.size();
            if (e >= text.size() || py_space(text[e]) || text[e] == '.') {
                out.insert(r);
                break;
            }
        }
    }
    return out;
}

}  // namespace

std::vector<RunRecord> scan_runs(const std::string& root_in, const std::vector<std::string>& extra_dirs) {
    std::vector<Group> groups;
    std::unordered_map<std::string, size_t> index;
    auto add = [&](const std::string& log, const std::string& sim, std::optional<int64_t> snap, const std::string& kind = "") {
        const std::string name = basename_of(log);
        const char* sfx = nullptr;
        for (const char* s : kLogSuffixes)
            if (ends_with(name, s)) { sfx = s; break; }
        if (!sfx || !is_file(log)) return;
        const std::string key = join(parent_of(log), log_prefix(name));
        auto it = index.find(key);
        if (it == index.end()) {
            it = index.emplace(key, groups.size()).first;
            groups.push_back(Group{{}, sim, kind, snap});
        }
        auto& logs = groups[it->second].logs;
        bool replaced = false;
        for (auto& [s, p] : logs)
            if (s == sfx) p = log, replaced = true;
        if (!replaced) logs.emplace_back(sfx, log);
    };
    auto is_log = [](const std::string& name) { return name.find(".runlog") != std::string::npos; };
    std::map<std::string, std::shared_ptr<runs::Run>> known;
    // the logs of simulations: the one a folder belongs to and its snapshot (snapdir_NNN)
    auto simulation = [&](const runs::Found& f) {
        if (f.dir == f.run) return;              // (the solver's own log: twin.runlog, zoom.runlog)
        auto& run = known[f.run];
        if (!run) run = runs::read_run(f.run);
        std::optional<int64_t> snap;
        if (f.snapdir) snap = py_int_text(basename_of(f.dir).substr(8));
        if (snap && run->marked && !run->redshifts.empty())
            if (const auto own = runs::own_number(*run, int(*snap))) snap = runs::grid_number(*run, *own);
        for (const auto& name : f.files) add(join(f.dir, name), run->name, snap, runs::kind_key(run->kind));
    };
    if (!py_strip(root_in).empty()) {
        auto found = runs::search(root_in, runs::kSearchDepth, is_log);
        std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.level < b.level; });
        for (const auto& f : found)
            if (f.marked || f.snapdir) simulation(f);
            else
                for (const auto& name : f.files) add(join(f.dir, name), "", std::nullopt);
    }
    for (const auto& d : extra_dirs)
        for (const auto& f : runs::search(d, 3, is_log)) {
            if (f.marked || f.snapdir) simulation(f);
            else
                for (const auto& name : f.files) add(join(f.dir, name), "", std::nullopt);
        }
    std::vector<RunRecord> out;
    for (const auto& g : groups)
        if (auto r = read_run(g)) out.push_back(std::move(*r));
    std::vector<std::string> partial_roots;
    for (const auto& r : out)
        if (r.attempt == "partial") partial_roots.push_back(join(parent_of(r.path), r.prefix));
    std::optional<std::set<std::string>> live = std::set<std::string>{};
    if (!partial_roots.empty()) live = live_roots(partial_roots);
    for (auto& r : out) {
        if (r.attempt != "partial") continue;
        const json::value* st = r.progress ? r.progress->if_contains("state") : nullptr;
        const std::string state = st && st->is_string() ? std::string(st->as_string()) : "";
        if (state == "running" || state == "died") r.attempt = state == "running" ? "running" : "killed";
        else if (live) r.attempt = live->count(join(parent_of(r.path), r.prefix)) ? "running" : "killed";
    }
    for (auto& r : out) {
        const std::string est = r.estimator();
        if ((r.attempt == "failed" || r.attempt == "killed") && is_dir(r.checkpoint_dir()) &&
            (est == "ps" || est == "dtfe") && !r.attempt_resume_refused)
            r.attempt = "resumable";
    }
    std::stable_sort(out.begin(), out.end(), [](const RunRecord& a, const RunRecord& b) {
        const int64_t ka = a.finished ? micro_key(*a.finished) : INT64_MIN;
        const int64_t kb = b.finished ? micro_key(*b.finished) : INT64_MIN;
        return ka > kb;
    });
    return out;
}

// ===================================================================================================== notes
std::optional<Note> attempt_note(const RunRecord& rec) {
    if (rec.attempt.empty() || !rec.attempt_log) return std::nullopt;
    const std::string cause = rec.attempt_cause.empty() ? "" : " (" + rec.attempt_cause + ")";
    const std::string when = rec.attempt_time ? local_time_text(*rec.attempt_time, "%Y-%m-%d %H:%M") : "";
    const std::string on = when.empty() ? "" : " on " + when;
    std::string prog = rec.attempt == "running" && rec.progress ? progress_text(&*rec.progress) : "";
    if (!prog.empty()) prog = " (" + prog + ")";
    const bool self = rec.path == *rec.attempt_log;
    const std::string n = std::to_string(rec.attempt_rewrote);
    if (rec.attempt == "failed" && rec.attempt_resume_refused)
        return Note{"warning", "Could not be continued" + on + ": run it with Make everything again ticked" +
                                   (self ? "" : rec.attempt_rewrote ? "; " + n + " of the outputs rewritten"
                                                                    : "; the outputs are still this run's")};
    if (self) {
        if (rec.attempt == "failed") return Note{"warning", "Failed" + cause + ": run it again"};
        if (rec.attempt == "running") return Note{"info", "Still running" + prog};
        if (rec.attempt == "killed")
            return Note{"warning", "Killed" + cause + ": the outputs may be incomplete, run it again"};
        if (rec.attempt == "resumable")
            return Note{"warning", "Stopped before the end" + cause + ": running it again continues it"};
        return Note{"warning", "Killed, or still running"};
    }
    if (rec.attempt == "running")
        return Note{"info", "Running again" + prog + (rec.attempt_rewrote ? "; " + n + " of the outputs already rewritten"
                                                                          : "; the outputs are still this run's")};
    const std::string what = rec.attempt == "failed"      ? "failed" + on + cause
                             : rec.attempt == "killed"    ? "was killed" + on + cause
                             : rec.attempt == "resumable" ? "stopped" + on + cause
                                                          : "was killed or is still running";
    if (rec.attempt_rewrote)
        return Note{"warning", "A later run " + what + " and rewrote " + n + " of the outputs: " +
                                   (rec.attempt == "resumable" ? "running it again continues it" : "run it again")};
    return Note{"info", "A later run " + what + (rec.attempt == "resumable" ? ": running it again continues it"
                                                                            : "; the outputs are still this run's")};
}

std::vector<Note> stale_reasons(const RunRecord& rec) {
    std::vector<Note> out;
    if (auto n = attempt_note(rec)) out.push_back(*n);
    if (rec.older())
        out.emplace_back("warning", "Made by an older version: its settings cannot be read, run it again");
    if (rec.estimator() == "ps" && rec.kind == "tng" && !rec.command.empty() && !rec.has("--ps-vertex-mass") && !rec.smooth())
        out.emplace_back("warning", "Made without the particles' own tetrahedron masses: its density contrast is too low, run it again");
    return out;
}

EstimateQuery query_of(const std::vector<std::string>& argv, const std::string& run_mode) {
    RunRecord r;
    if (!argv.empty()) r.binary = basename_of(argv[0]);
    for (const auto& a : argv) r.command += (r.command.empty() ? "" : " ") + a;
    EstimateQuery q;
    q.grid = r.grid().value_or(0);
    q.estimator = r.estimator();
    q.sliced = r.sliced();
    q.precision = r.precision();
    q.dim = r.dim();
    q.run_mode = run_mode;
    q.exact = r.exact();
    if (r.estimator() == "ps" && !r.exact()) q.nsub = r.nsub();
    q.method = r.method();
    q.fields = r.fields();
    return q;
}

namespace {

double cells_of(int64_t grid, int dim, double points) { return std::pow(double(grid), dim) + points; }

// the simulation, for an own file the input file of the command
std::string input_of(const RunRecord& r) {
    if (!r.sim.empty()) return r.sim;
    const auto words = shlex_split(r.command).value_or(std::vector<std::string>{});
    return words.size() > 1 ? words[1] : "";
}

// The records with the query's settings, and the run looked for, as run_times.h compares them
std::pair<std::vector<times::Timing>, times::Timing> grid_timings(const std::vector<RunRecord>& records, const EstimateQuery& q) {
    std::vector<times::Timing> runs;
    for (const auto& r : records) {
        if (!r.ok || r.shortened || r.older() || !r.wall_seconds || !r.grid() || r.estimator() != q.estimator ||
            r.gpu() || r.sliced() != q.sliced || r.precision() != q.precision || r.dim() != q.dim ||
            (!q.run_mode.empty() && r.run_mode() != q.run_mode) || (q.exact && r.exact() != *q.exact) ||
            (q.nsub && r.nsub() != q.nsub) || r.method() != q.method)
            continue;
        times::Timing t;
        t.kind = "grids", t.what = input_of(r), t.fields = r.fields(), t.engine = r.engine, t.machine = r.machine;
        t.particles = double(r.particles), t.cells = cells_of(*r.grid(), r.dim(), double(r.points));
        t.seconds = *r.wall_seconds, t.when = r.finished.value_or(0);
        t.peak_gb = r.footprint_gb && *r.footprint_gb > 0 ? *r.footprint_gb : r.peak_rss_gb.value_or(0);
        runs.push_back(std::move(t));
    }
    times::Timing want;
    want.kind = "grids", want.what = q.sim, want.fields = q.fields, want.particles = q.particles;
    want.cells = cells_of(q.grid, q.dim, q.points);
    if (!(want.particles > 0) && !q.sim.empty()) {
        double when = -1;
        for (const auto& r : runs)
            if (r.what == q.sim && r.particles > 0 && r.when > when) want.particles = r.particles, when = r.when;
    }
    return {std::move(runs), std::move(want)};
}

}  // namespace

std::optional<times::Expected> time_estimate(const std::vector<RunRecord>& records, const EstimateQuery& q) {
    const auto [runs, want] = grid_timings(records, q);
    return times::expect(runs, want);
}

std::optional<double> peak_estimate_gb(const std::vector<RunRecord>& records, const EstimateQuery& q) {
    const auto [runs, want] = grid_timings(records, q);
    return times::similar_peak_gb(runs, want);
}

// ===================================================================================================== diagnosis
std::vector<Diagnosis> diagnose(std::string_view log, const std::vector<int64_t>& codes) {
    const auto lines = py_splitlines(log);
    std::string tail;
    for (size_t k = lines.size() > 400 ? lines.size() - 400 : 0; k < lines.size(); k++)
        tail += (tail.empty() && k == (lines.size() > 400 ? lines.size() - 400 : 0) ? "" : "\n") + lines[k];
    const std::string low = lower_ascii(tail);
    auto has = [&](std::string_view s) { return tail.find(s) != std::string::npos; };
    auto has_i = [&](std::string_view s) { return low.find(s) != std::string::npos; };
    // 'a.*b' on one line (lower case)
    auto same_line_i = [&](std::string_view a, std::initializer_list<std::string_view> bs) {
        for (size_t k = low.find(a); k != std::string::npos; k = low.find(a, k + 1)) {
            const size_t e = eol(low, k + a.size(), low.size());
            for (auto b : bs) {
                const size_t j = low.find(b, k + a.size());
                if (j != std::string::npos && j + b.size() <= e) return true;
            }
        }
        return false;
    };
    bool any_code = false;
    for (auto c : codes) any_code = any_code || c != 0;
    std::vector<Diagnosis> out;
    bool oom_code = false;
    for (auto c : codes) oom_code = oom_code || c == 137 || c == -9 || c == 9;
    if (has_i("std::bad_alloc") || has_i("cannot allocate memory") || has_i("out of memory") || has_i("killed: 9") ||
        has_i("memoryerror") || oom_code)
        out.push_back({"Out of memory", "Use a scratch folder, a smaller grid or fewer fields.", "check_memory"});
    if (has("no snapshots under") || has("data root not found") || has("no data root") || has("no data folder") ||
        has("No such file or directory: /Volumes/") || has("No such file or directory: '/Volumes/"))
        out.push_back({"The data folder is missing", "Is its disk connected?", "choose_root"});
    if ((has_i("no 'initialcoordinates'") || same_line_i("neither", {"initialcoordinates"}) ||
         same_line_i("lagrangian", {"not found", "cannot open"})) &&
        !codes.empty() && any_code)
        out.push_back({"Initial positions missing", "Download the initial conditions on the Data tab.", "open_data"});
    bool ambiguous = false;   // option '[^'\n]*' is ambiguous
    for (size_t k = tail.find("option '"); k != std::string::npos && !ambiguous; k = tail.find("option '", k + 1)) {
        size_t j = k + 8;
        while (j < tail.size() && tail[j] != '\'' && tail[j] != '\n') j++;
        ambiguous = j < tail.size() && tail[j] == '\'' && at(tail, j, tail.size(), "' is ambiguous");
    }
    if (has("unrecognised option") || has("unrecognized option") || ambiguous)
        out.push_back({"Unknown option", "Check Extra options, or build the programs again.", "build"});
    if (has("points into iCloud") || has("iCloud Drive")) {
        // the program's line names the option: '--tessellation-cache <folder>' is on iCloud Drive
        const size_t end = std::min(tail.find("' is on iCloud Drive"), tail.size()), start = tail.rfind('\n', end) + 1;
        const bool tessellation = tail.substr(start, end - start).find("'--tessellation-cache ") != std::string::npos;
        out.push_back({std::string(tessellation ? "The tessellation folder" : "The scratch folder") + " is on iCloud Drive",
                       "Choose a folder on a local disk.", tessellation ? "" : "scratch"});
    }
    if (has("Operation not permitted") || has("Permission denied"))
#ifdef __APPLE__
        out.push_back({"No permission for a file", "Give Lamina Full Disk Access in System Settings > Privacy & Security.", ""});
#else
        out.push_back({"No permission for a file", "See the log.", ""});
#endif
    bool refused = false;
    for (size_t k = tail.find("'--resume'"); k != std::string::npos && !refused; k = tail.find("'--resume'", k + 1)) {
        const size_t a = k + 10;
        if (a < tail.size() && tail[a] == ':') refused = true;
        const size_t b = skip_ws(tail, a, tail.size());
        if (b > a && (at(tail, b, tail.size(), "refused") || at(tail, b, tail.size(), "cannot") ||
                      at(tail, b, tail.size(), "continues a partitioned run")))
            refused = true;
    }
    if (refused)
        out.push_back({"The stopped run cannot be continued with these settings", "Make everything again replaces it.", "start_over"});
    if ((has("OVER BUDGET") || has("over the memory budget") || has("exceed the memory budget")) && out.empty())
        out.push_back({"This run does not fit in memory", "Use a smaller grid, fewer fields or a scratch folder.", "check_memory"});
    if (out.empty() && any_code)
        out.push_back({"The run failed", "See the end of the log.", ""});
    return out;
}

// ===================================================================================================== JSON
json::object RunRecord::to_json() const {
    json::object o;
    auto opt_num = [](const std::optional<double>& v) { return v ? json::value(*v) : json::value(nullptr); };
    auto opt_int = [](const std::optional<int64_t>& v) { return v ? json::value(*v) : json::value(nullptr); };
    auto strs = [](const std::vector<std::string>& v) {
        json::array a;
        for (const auto& s : v) a.emplace_back(s);
        return a;
    };
    o["path"] = path;
    o["sim"] = sim;
    o["snap"] = opt_int(snap);
    o["prefix"] = prefix;
    o["binary"] = binary;
    o["command"] = command;
    o["header_average"] = header_average;
    o["header_gradient"] = header_gradient;
    o["header_nsub"] = opt_int(header_nsub);
    o["header_moments"] = header_moments;
    o["header_device"] = header_device;
    o["header_run_mode"] = header_run_mode;
    o["build_rev"] = build_rev;
    o["build_time"] = build_time ? json::value(*build_time) : json::value(nullptr);
    o["finished"] = opt_num(finished);
    o["finished_text"] = finished ? json::value(local_time_text(*finished, "%Y-%m-%d %H:%M")) : json::value(nullptr);
    o["gpu_retries"] = gpu_retries;
    json::object bc;
    for (const auto& [k, v] : gpu_retries_by_cause) bc[k] = v;
    o["gpu_retries_by_cause"] = std::move(bc);
    o["wall_seconds"] = opt_num(wall_seconds);
    o["peak_rss_gb"] = opt_num(peak_rss_gb);
    o["footprint_gb"] = opt_num(footprint_gb);
    o["ok"] = ok;
    o["outputs"] = strs(outputs);
    o["attempt"] = attempt;
    o["attempt_log"] = attempt_log ? json::value(*attempt_log) : json::value(nullptr);
    o["attempt_time"] = opt_num(attempt_time);
    o["attempt_cause"] = attempt_cause;
    o["attempt_resume_refused"] = attempt_resume_refused;
    o["attempt_rewrote"] = attempt_rewrote;
    o["progress"] = progress ? json::value(*progress) : json::value(nullptr);
    o["progress_text"] = progress ? progress_text(&*progress) : "";
    o["older"] = older();
    o["exact"] = exact();
    o["face_gradient"] = face_gradient();
    o["volume_weighted"] = volume_weighted();
    o["estimator"] = estimator();
    o["precision"] = precision();
    o["dim"] = dim();
    o["grid"] = opt_int(grid());
    o["partitions"] = partitions();
    o["partition"] = partition();
    o["max_concurrent"] = max_concurrent();
    o["nsub"] = opt_int(nsub());
    o["gpu"] = gpu();
    o["sliced"] = sliced();
    o["fields"] = strs(fields());
    o["merge"] = merge();
    o["run_mode"] = run_mode();
    o["options_text"] = options_text();
    o["settings"] = settings();
    o["size_bytes"] = size_bytes();
    o["log_files"] = strs(log_files());
    o["checkpoint_dir"] = checkpoint_dir();
    o["void_candidate"] = void_candidate(*this);
    json::array notes;
    for (const auto& [lvl, msg] : stale_reasons(*this)) notes.emplace_back(json::array{json::value(lvl), json::value(msg)});
    o["stale_reasons"] = std::move(notes);
    const auto cs = custom_settings(*this);
    o["custom_settings"] = cs ? json::value(*cs) : json::value(nullptr);
    return o;
}

std::string density_output(const RunRecord& rec) {
    auto ends = [](const std::string& s, const std::string& t) {
        return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
    };
    for (const auto& p : rec.outputs) {
        const std::string name = p.substr(p.find_last_of('/') + 1);
        if (ends(name, ".a_den") || ends(name, ".den")) return p;
    }
    return "";
}

void finish_runlog(const std::string& part, int rc) {
    if (!is_file(part)) return;
    const std::string log = part.substr(0, part.size() - std::string(".partial").size());
    static const std::regex ansi("\x1b\\[[0-9;]*m");
    {
        const std::string text = std::regex_replace(read_text(part), ansi, "");
        std::ofstream o(part + ".tmp", std::ios::binary | std::ios::trunc);
        o << text;
        o.close();
        if (o) lamina_rename((part + ".tmp").c_str(), part.c_str());
        else std::remove((part + ".tmp").c_str());
    }
    if (rc == 0) {
        if (lamina_rename(part.c_str(), log.c_str()) == 0) std::remove((log + ".failed").c_str());
    } else {
        lamina_rename(part.c_str(), (log + ".failed").c_str());
    }
}

// ------------------------------------------------------------------------------------------------ memory checks
std::string strip_ansi(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            size_t j = i + 2;
            while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == ';')) j++;
            if (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j])) &&
                static_cast<unsigned char>(s[j]) < 0x80) {
                i = j + 1;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

namespace {
// str.splitlines(keepends=True) in UTF-8 text: the lines with their ends
std::vector<std::string> splitlines_keep(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0, i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t end = 0;
        if (c == '\r') end = (i + 1 < n && s[i + 1] == '\n') ? i + 2 : i + 1;
        else if (c == '\n' || c == '\v' || c == '\f' || c == 0x1c || c == 0x1d || c == 0x1e) end = i + 1;
        else if (c == 0xC2 && i + 1 < n && static_cast<unsigned char>(s[i + 1]) == 0x85) end = i + 2;
        else if (c == 0xE2 && i + 2 < n && static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                 (static_cast<unsigned char>(s[i + 2]) == 0xA8 || static_cast<unsigned char>(s[i + 2]) == 0xA9))
            end = i + 3;
        if (end) {
            out.push_back(s.substr(start, end - start));
            start = i = end;
        } else {
            i++;
        }
    }
    if (start < n) out.push_back(s.substr(start));
    return out;
}
// \w+= at i
bool word_eq_at(const std::string& s, size_t i) {
    size_t j = i;
    while (j < s.size() && ascii::word(s[j])) j++;
    return j > i && j < s.size() && s[j] == '=';
}
}  // namespace

std::vector<std::pair<int64_t, json::object>> parse_reports(const std::string& text_in) {
    const std::string text = strip_ansi(text_in);
    std::vector<std::pair<int64_t, json::object>> out;
    auto put = [&](int64_t k, json::object rec) {
        for (auto& kv : out)
            if (kv.first == k) {
                kv.second = std::move(rec);
                return;
            }
        out.emplace_back(k, std::move(rec));
    };
    for (const auto& line_k : splitlines_keep(text)) {
        std::string line = line_k;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        // AUTO-TUNE-REPORT (?:snap=(\d+) )?(\w+=.*)$  (search; '.' stops at a line end inside the line)
        std::optional<int64_t> snap;
        std::optional<std::string> body;
        const std::string head = "AUTO-TUNE-REPORT ";
        for (size_t k = line.find(head); k != std::string::npos && !body; k = line.find(head, k + 1)) {
            const size_t p = k + head.size();
            std::string rest = line.substr(p);
            if (rest.find('\n') != std::string::npos) continue;
            if (rest.compare(0, 5, "snap=") == 0) {
                size_t j = 5;
                while (j < rest.size() && std::isdigit(static_cast<unsigned char>(rest[j]))) j++;
                if (j > 5 && j < rest.size() && rest[j] == ' ' && word_eq_at(rest, j + 1)) {
                    snap = std::stoll(rest.substr(5, j - 5));
                    body = rest.substr(j + 1);
                    break;
                }
            }
            if (word_eq_at(rest, 0)) body = rest;
        }
        if (!body) continue;
        json::object rec;
        for (const auto& kv : py_split(*body)) {
            const auto eq = kv.find('=');
            const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (k == "slower") {
                rec[k] = v;
            } else if (k == "partition" || k == "mc" || k == "over_budget") {
                if (const auto i = py_int_text(v)) rec[k] = *i;
            } else if (const auto f = py_float(json::value(v))) {
                rec[k] = *f;
            }
        }
        put(snap ? *snap : 0, std::move(rec));
    }
    return out;
}

}  // namespace lamina::runlog
