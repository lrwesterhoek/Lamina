#include "util.h"
#include "../../env_knobs.h"
#include "../../free_memory.h"
#include "../../machine_limits.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include "../../posix_compat.h"
#include "../../file_stamp.h"
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include <chrono>

#include <hdf5.h>

#include "ascii.h"
#include "h5util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

int64_t ns_of(const struct timespec& t) { return int64_t(t.tv_sec) * 1000000000LL + int64_t(t.tv_nsec); }

#ifdef __APPLE__
const struct timespec& mtime_of(const struct stat& st) { return st.st_mtimespec; }
const struct timespec& atime_of(const struct stat& st) { return st.st_atimespec; }
#else
const struct timespec& mtime_of(const struct stat& st) { return st.st_mtim; }
const struct timespec& atime_of(const struct stat& st) { return st.st_atim; }
#endif

void put_json_string(std::string& out, const std::string& s) {
    out += '"';
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) {
                        char b[8];
                        std::snprintf(b, sizeof b, "\\u%04x", c);
                        out += b;
                    } else {
                        out += char(c);
                    }
            }
            i++;
            continue;
        }
        // UTF-8 -> code point -> \uXXXX (a surrogate pair above U+FFFF), as ensure_ascii does
        uint32_t cp = 0;
        int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
        cp = extra == 3 ? (c & 0x07) : extra == 2 ? (c & 0x0F) : extra == 1 ? (c & 0x1F) : c;
        size_t j = i + 1;
        for (int k = 0; k < extra && j < s.size(); k++, j++) cp = (cp << 6) | ((unsigned char)s[j] & 0x3F);
        i = j;
        auto u = [&](uint32_t v) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", v);
            out += b;
        };
        if (cp >= 0x10000) {
            cp -= 0x10000;
            u(0xD800 + (cp >> 10));
            u(0xDC00 + (cp & 0x3FF));
        } else {
            u(cp);
        }
    }
    out += '"';
}

void dump(std::string& out, const json::value& v, int indent, int level) {
    auto nl = [&](int lv) {
        out += '\n';
        out.append(size_t(indent * lv), ' ');
    };
    switch (v.kind()) {
        case json::kind::null: out += "null"; break;
        case json::kind::bool_: out += v.get_bool() ? "true" : "false"; break;
        case json::kind::int64: out += std::to_string(v.get_int64()); break;
        case json::kind::uint64: out += std::to_string(v.get_uint64()); break;
        case json::kind::double_: append_py_float(out, v.get_double()); break;
        case json::kind::string: put_json_string(out, std::string(v.get_string())); break;
        case json::kind::array: {
            const auto& a = v.get_array();
            if (a.empty()) {
                out += "[]";
                break;
            }
            out += '[';
            bool first = true;
            for (const auto& x : a) {
                if (!first) out += indent >= 0 ? "," : ", ";
                first = false;
                if (indent >= 0) nl(level + 1);
                dump(out, x, indent, level + 1);
            }
            if (indent >= 0) nl(level);
            out += ']';
            break;
        }
        case json::kind::object: {
            const auto& o = v.get_object();
            if (o.empty()) {
                out += "{}";
                break;
            }
            out += '{';
            bool first = true;
            for (const auto& kv : o) {
                if (!first) out += indent >= 0 ? "," : ", ";
                first = false;
                if (indent >= 0) nl(level + 1);
                put_json_string(out, std::string(kv.key()));
                out += ": ";
                dump(out, kv.value(), indent, level + 1);
            }
            if (indent >= 0) nl(level);
            out += '}';
            break;
        }
    }
}

}  // namespace

int lower_thread_qos() {
#ifdef __APPLE__
    qos_class_t was = QOS_CLASS_UNSPECIFIED;
    int rel = 0;
    if (pthread_get_qos_class_np(pthread_self(), &was, &rel) != 0) return -1;
    if (was == QOS_CLASS_UTILITY || was == QOS_CLASS_BACKGROUND) return -1;       // (already as low)
    return pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0 ? int(was) : -1;
#else
    return -1;
#endif
}

void restore_thread_qos(int before) {
#ifdef __APPLE__
    if (before >= 0)
        pthread_set_qos_class_self_np(before == int(QOS_CLASS_UNSPECIFIED) ? QOS_CLASS_DEFAULT : qos_class_t(before), 0);
#else
    (void)before;
#endif
}

void default_thread_qos() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);
#endif
}

void background_process_qos() {
    if (!Env::flag("LAMINA_BACKGROUND")) return;
    (void)lower_thread_qos();
    (void)setpriority(PRIO_PROCESS, 0, 10);
}

// lamina's cache root (declared in util.h): LAMINA_CACHE_DIR, else the platform's user cache
std::string cache_root() {
    if (const char* e = Env::value("LAMINA_CACHE_DIR")) return e;
#ifdef __APPLE__
    if (const char* h = std::getenv("HOME")) return (fs::path(h) / "Library" / "Caches" / "lamina").generic_string();
#endif
    if (const char* x = std::getenv("XDG_CACHE_HOME")) return (fs::path(x) / "lamina").generic_string();
    if (const char* h = std::getenv("HOME")) return (fs::path(h) / ".cache" / "lamina").generic_string();
    return (fs::temp_directory_path() / "lamina").generic_string();
}

namespace {
std::mutex g_value_lock;
std::map<std::string, std::optional<double>> g_values;      // "path|size|mtime|what" -> value
bool g_values_loaded = false;
std::map<std::string, std::chrono::steady_clock::time_point> g_unread;      // the reads left to HDF5's thread that failed, and when
thread_local bool t_remembered_only = false;
thread_local std::map<std::string, std::function<void()>> t_missed;      // per file and question

void load_values_locked(const std::string& memo) {
    g_values_loaded = true;
    std::ifstream in(memo);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        size_t a = 0;
        for (size_t b; (b = line.find('\t', a)) != std::string::npos; a = b + 1) f.push_back(line.substr(a, b - a));
        f.push_back(line.substr(a));
        if (f.size() != 5) continue;
        std::optional<double> v;
        if (f[4] != "-") {
            char* end = nullptr;
            const double d = std::strtod(f[4].c_str(), &end);
            if (!end || *end) continue;
            v = d;
        }
        g_values[f[0] + "|" + f[1] + "|" + f[2] + "|" + f[3]] = v;
    }
}
}  // namespace

std::optional<double> remembered_value(const std::string& file, const std::string& what,
                                       const std::function<std::optional<double>()>& read, bool hdf5) {
    const FileStamp st = file_stamp(file);
    if (!st.ok()) return std::nullopt;
    const std::string memo = cache_root() + "/explore/values-v1.tsv";
    if (file.find_first_of("\t\n") != std::string::npos || what.find_first_of("\t\n") != std::string::npos) {
        if (hdf5 && RememberedOnly::leaves(file + "|" + what, [file, what, read] { (void)remembered_value(file, what, read); })) return std::nullopt;
        try {
            return read();
        } catch (const Unread&) {
            return std::nullopt;
        }
    }
    const std::string size = std::to_string(st.size), mtime = std::to_string(st.mtime_ns);
    const std::string key = file + "|" + size + "|" + mtime + "|" + what;
    {
        std::lock_guard<std::mutex> l(g_value_lock);
        if (!g_values_loaded) load_values_locked(memo);
        if (auto it = g_values.find(key); it != g_values.end()) return it->second;
        // (a file that could not be read a moment ago is not asked for again and again)
        if (const auto it = g_unread.find(key); t_remembered_only && it != g_unread.end() &&
                                                std::chrono::steady_clock::now() - it->second < std::chrono::seconds(30))
            return std::nullopt;
    }
    if (hdf5 && RememberedOnly::leaves(key, [file, what, read, key] {
            try {
                (void)remembered_value(file, what, read);
            } catch (...) {
                std::lock_guard<std::mutex> l(g_value_lock);
                g_unread[key] = std::chrono::steady_clock::now();
            }
        }))
        return std::nullopt;
    std::optional<double> v;
    try {
        v = read();
    } catch (const Unread&) {
        std::lock_guard<std::mutex> l(g_value_lock);
        g_unread[key] = std::chrono::steady_clock::now();
        return std::nullopt;
    }
    std::lock_guard<std::mutex> l(g_value_lock);
    g_values[key] = v;
    std::error_code ec;
    fs::create_directories(fs::path(memo).parent_path(), ec);
    if (FILE* out = std::fopen(memo.c_str(), "a")) {
        char val[40] = "-";
        if (v) std::snprintf(val, sizeof val, "%.17g", *v);
        std::fprintf(out, "%s\t%s\t%s\t%s\t%s\n", file.c_str(), size.c_str(), mtime.c_str(), what.c_str(), val);
        std::fclose(out);
    }
    return v;
}

RememberedOnly::RememberedOnly() {
    t_remembered_only = true;
    t_missed.clear();
}
RememberedOnly::~RememberedOnly() {
    t_remembered_only = false;
    t_missed.clear();
}
bool RememberedOnly::missed() const { return !t_missed.empty(); }
std::vector<std::function<void()>> RememberedOnly::missed_reads() const {
    std::vector<std::function<void()>> out;
    for (const auto& kv : t_missed) out.push_back(kv.second);
    return out;
}
bool RememberedOnly::left() { return !t_missed.empty(); }
bool RememberedOnly::leaves(const std::string& key, std::function<void()> read) {
    if (t_remembered_only) t_missed.emplace(key, std::move(read));
    return t_remembered_only;
}

namespace {
thread_local bool t_last_answers = false, t_no_answer = false;
std::mutex g_answers_lock;
std::map<std::string, std::any>& g_answers = *new std::map<std::string, std::any>;       // (threads may outlive main)
}  // namespace
LastAnswers::LastAnswers() : was_on_(std::exchange(t_last_answers, true)), had_missed_(std::exchange(t_no_answer, false)) {}
LastAnswers::~LastAnswers() {
    t_last_answers = was_on_;
    t_no_answer = t_no_answer || had_missed_;
}
bool LastAnswers::missed() const { return t_no_answer; }
std::any last_answer_any(const std::string& question, const std::function<std::any()>& ask, const std::any& unknown) {
    if (t_last_answers) {
        std::lock_guard<std::mutex> l(g_answers_lock);
        if (const auto it = g_answers.find(question); it != g_answers.end()) return it->second;
        t_no_answer = true;
        return unknown;
    }
    std::any a = ask();
    if (RememberedOnly::left()) return a;        // (not the whole answer)
    std::lock_guard<std::mutex> l(g_answers_lock);
    if (g_answers.size() > 20000) g_answers.clear();
    g_answers[question] = a;
    return a;
}

std::string legacy_cache_dir() {
    const char* h = std::getenv("HOME");
    if (!h || !*h) return "";
    std::vector<fs::path> c;
#ifdef __APPLE__
    c.push_back(fs::path(h) / "Library" / "Caches" / "DTFE");
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) c.push_back(fs::path(x) / "dtfe");
    c.push_back(fs::path(h) / ".cache" / "dtfe");
    c.push_back(fs::path(h) / ".cache" / "DTFE");
#endif
    for (const auto& d : c) {
        std::error_code ec;
        if (fs::is_directory(d, ec)) return d.generic_string();
    }
    return "";
}

std::string local_cache_dir() {
    const std::string old = legacy_cache_dir();
    return old.empty() ? cache_root() : old;
}

std::string binary_name(const std::string& estimator, const std::string& precision, int dim) {
    return std::string(estimator == "ps" ? "PS-DTFE" : "DTFE") + (dim == 2 ? "-2d" : "") + (precision == "double" ? "-double" : "");
}

bool sim_less(const std::string& a, const std::string& b) {
    // (split at the digit runs)
    auto parts = [](const std::string& s) {
        std::vector<std::string> p{""};
        bool digit = false;
        for (char ch : s) {
            const bool d = std::isdigit(static_cast<unsigned char>(ch));
            if (d != digit) {
                p.emplace_back();
                digit = d;
            }
            p.back().push_back(ascii::lower(ch));
        }
        return p;
    };
    auto num_cmp = [](std::string x, std::string y) {
        x.erase(0, std::min(x.find_first_not_of('0'), x.size()));
        y.erase(0, std::min(y.find_first_not_of('0'), y.size()));
        if (x.size() != y.size()) return x.size() < y.size() ? -1 : 1;
        return x.compare(y) < 0 ? -1 : x.compare(y) > 0 ? 1 : 0;
    };
    const auto pa = parts(a), pb = parts(b);
    for (size_t i = 0; i < std::min(pa.size(), pb.size()); i++) {
        const int c = i % 2 ? num_cmp(pa[i], pb[i]) : (pa[i] < pb[i] ? -1 : pa[i] > pb[i] ? 1 : 0);
        if (c) return c < 0;
    }
    return pa.size() < pb.size();
}

namespace {
thread_local int t_looks = 0;
std::unordered_map<std::string, std::any>& looked() {
    thread_local std::unordered_map<std::string, std::any> m;
    return m;
}
}  // namespace
OneLook::OneLook() { t_looks++; }
OneLook::~OneLook() {
    if (--t_looks == 0) looked().clear();
}
std::unordered_map<std::string, std::any>* OneLook::answers() { return t_looks > 0 ? &looked() : nullptr; }

FileStamp file_stamp(const std::string& path) {
    return OneLook::once<FileStamp>("stamp|", path, [&]() -> FileStamp {
        struct stat st {};
        if (stat(path.c_str(), &st) != 0) return {};
        return {int64_t(st.st_size), ns_of(mtime_of(st))};
    });
}

int64_t file_atime_ns(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return 0;
    return ns_of(atime_of(st));
}

bool set_file_times(const std::string& path, int64_t atime_ns, int64_t mtime_ns) {
    struct timespec ts[2];
    ts[0].tv_sec = time_t(atime_ns / 1000000000LL);
    ts[0].tv_nsec = long(atime_ns % 1000000000LL);
    ts[1].tv_sec = time_t(mtime_ns / 1000000000LL);
    ts[1].tv_nsec = long(mtime_ns % 1000000000LL);
    return utimensat(AT_FDCWD, path.c_str(), ts, 0) == 0;
}

std::string cache_file_stamp(const std::string& path) { return path.empty() ? "missing" : cacheFileStamp(path); }

std::string canonical_path(const std::string& path) {
    std::string p = path;
    if (!p.empty() && p[0] == '~') {
        if (const char* h = std::getenv("HOME")) p = std::string(h) + p.substr(1);
    }
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf)) return buf;
    return path;
}

// (no string built per number: a figure's data holds a million of them)
void append_py_float(std::string& out, double v) {
    if (std::isnan(v)) {
        out += "NaN";
        return;
    }
    if (std::isinf(v)) {
        out += v > 0 ? "Infinity" : "-Infinity";
        return;
    }
    if (v == 0.0) {
        out += std::signbit(v) ? "-0.0" : "0.0";
        return;
    }
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);   // shortest round trip
    const char* p = buf;
    char o[64];
    int n = 0;
    if (*p == '-') o[n++] = '-', p++;
    const char* e = std::find(p, static_cast<const char*>(r.ptr), 'e');
    char digits[32];
    int nd = 0;
    for (const char* c = p; c < e; c++)
        if (*c != '.') digits[nd++] = *c;
    while (nd > 1 && digits[nd - 1] == '0') nd--;
    int exp10 = 0;
    const char* x = e + 1;
    const bool neg = x < r.ptr && *x == '-';
    if (x < r.ptr && (*x == '-' || *x == '+')) x++;
    for (; x < r.ptr; x++) exp10 = exp10 * 10 + (*x - '0');
    if (neg) exp10 = -exp10;
    const int decpt = exp10 + 1;                     // value = 0.<digits> x 10^decpt
    if (decpt <= -4 || decpt > 16) {                 // Python's repr: exponent form
        o[n++] = digits[0];
        if (nd > 1) {
            o[n++] = '.';
            for (int i = 1; i < nd; i++) o[n++] = digits[i];
        }
        int ex = decpt - 1;
        o[n++] = 'e';
        o[n++] = ex < 0 ? '-' : '+';
        ex = std::abs(ex);
        if (ex >= 100) o[n++] = char('0' + ex / 100);
        o[n++] = char('0' + ex / 10 % 10);
        o[n++] = char('0' + ex % 10);
    } else if (decpt <= 0) {
        o[n++] = '0';
        o[n++] = '.';
        for (int i = 0; i < -decpt; i++) o[n++] = '0';
        for (int i = 0; i < nd; i++) o[n++] = digits[i];
    } else if (decpt >= nd) {
        for (int i = 0; i < nd; i++) o[n++] = digits[i];
        for (int i = 0; i < decpt - nd; i++) o[n++] = '0';
        o[n++] = '.';
        o[n++] = '0';
    } else {
        for (int i = 0; i < decpt; i++) o[n++] = digits[i];
        o[n++] = '.';
        for (int i = decpt; i < nd; i++) o[n++] = digits[i];
    }
    out.append(o, size_t(n));
}

std::string py_float_repr(double v) {
    std::string s;
    append_py_float(s, v);
    return s;
}

std::string py_json_dumps(const json::value& v, int indent) {
    std::string out;
    dump(out, v, indent, 0);
    return out;
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

json::parse_options py_json_options() {
    json::parse_options po;
    po.numbers = json::number_precision::precise;
    po.allow_infinity_and_nan = true;
    return po;
}
json::value parse_json(std::string_view text) { return json::parse(text, {}, py_json_options()); }
json::value parse_json(std::string_view text, boost::system::error_code& ec) {
    return json::parse(text, ec, {}, py_json_options());
}

std::optional<json::value> read_json_file(const std::string& path) {
    return OneLook::once<std::optional<json::value>>("json|", path, [&]() -> std::optional<json::value> {
        std::ifstream f(path, std::ios::binary);
        if (!f) return std::nullopt;
        std::stringstream ss;
        ss << f.rdbuf();
        boost::system::error_code ec;
        json::value v = parse_json(ss.str(), ec);
        if (ec) return std::nullopt;
        return v;
    });
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << text;
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

void write_text_atomic(const std::string& path, const std::string& text, const std::string& tmp_suffix) {
    const std::string tmp = path + "." + tmp_suffix;
    write_text(tmp, text);
    try {
        put_in_place(tmp, path);
    } catch (...) {
        std::error_code ec;
        fs::remove(tmp, ec);
        throw;
    }
}

void put_in_place(const std::string& tmp, const std::string& path) {
    if (lamina_rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("cannot put " + path + " in place: " + std::strerror(errno));
}

double json_num(const json::value& v) {
    if (v.is_double()) return v.get_double();
    if (v.is_int64()) return double(v.get_int64());
    if (v.is_uint64()) return double(v.get_uint64());
    throw std::runtime_error("a number was expected");
}

// An integer exactly: a file's mtime in ns (~1.8e18) does not survive a trip through a double (53 bits).
int64_t json_int(const json::value& v) {
    if (v.is_int64()) return v.get_int64();
    if (v.is_uint64()) return int64_t(v.get_uint64());
    if (v.is_double()) return int64_t(v.get_double());
    throw std::runtime_error("a number was expected");
}

std::string json_str(const json::value& v) {
    if (!v.is_string()) throw std::runtime_error("a string was expected");
    return std::string(v.get_string());
}

void full_flush(int fd) {
#ifdef F_FULLFSYNC
    if (fcntl(fd, F_FULLFSYNC) == 0) return;
#endif
    fsync(fd);
}

void full_flush(FILE* f) {
    std::fflush(f);
    full_flush(fileno(f));
}

void full_flush_path(const std::string& path) {
#ifdef _WIN32
    const int fd = open(path.c_str(), O_RDWR | O_BINARY);   // (_commit needs write access; a folder: not opened)
#else
    const int fd = open(path.c_str(), O_RDONLY);
#endif
    if (fd < 0) return;
    full_flush(fd);
    close(fd);
}

std::string fmt_g(double v, int digits) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    return b;
}

std::string duration_text(double seconds) {
    const long s = std::lround(seconds);
    const long h = (s / 60) / 60, m = (s / 60) % 60;
    char b[64];
    if (h) std::snprintf(b, sizeof b, "%ld h %02ld min", h, m);
    else if (m) std::snprintf(b, sizeof b, "%ld min %02ld s", m, s % 60);
    else std::snprintf(b, sizeof b, "%ld s", s);
    return b;
}

std::string now_text() {
    const std::time_t t = std::time(nullptr);
    std::tm tm {};
    localtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", &tm);
    return b;
}

double available_memory_bytes() { return std::max(0.0, memory_now::available()); }

double physical_memory_bytes() {
    const double all = memory_now::installed();
    return all > 0 ? all : 16 * gb::kMemory;
}

int blocks_that_fit(const GridPlan& p, double room, int most) {
    for (int k = 1; k <= most && p.n % k == 0; k *= 2)
        if (p.per_cell * std::pow(double(p.n / k), p.dim) + p.beside <= room) return k;
    return 0;
}

int blocks_or_refuse(const GridPlan& p, double room, int most, const std::string& instead) {
    if (const int k = blocks_that_fit(p, room, most)) return k;
    throw std::runtime_error(p.what + " " + gb::memory(p.per_cell * std::pow(double(p.n), p.dim) + p.beside) + " of memory for a " +
                             std::to_string(p.n) + (p.dim == 3 ? "^3" : "^2") + " grid, " + gb::memory(std::max(0.0, room)) +
                             " is available" + (instead.empty() ? "" : " (" + instead + ")"));
}

double free_memory_room() {
    const double free = available_memory_bytes();
    return free > 0 ? free : std::numeric_limits<double>::infinity();
}

int usable_threads() { return machine_limits::usable_cpus(int(std::max(1u, std::thread::hardware_concurrency()))); }

double disk_free_bytes(const std::string& path) {
    if (const char* e = ::Env::value("LAMINA_FREE_DISK_GB")) return std::atof(e) * 1e9;     // (tests)
    struct statvfs s {};
    if (statvfs(path.c_str(), &s) != 0) return 0.0;
    return double(s.f_bavail) * double(s.f_frsize);
}

std::string keep_free_gb() {
    char b[32];
    std::snprintf(b, sizeof b, "%g", kKeepFreeBytes / 1e9);
    return b;
}

double keep_free_bytes(const std::string& folder) {
    const char* share = Env::value("LAMINA_KEEP_TESS_FREE");
    struct statvfs s {};
    if (!share || statvfs(folder.c_str(), &s) != 0) return kKeepFreeBytes;
    return std::atof(share) * double(s.f_blocks) * double(s.f_frsize);
}

std::string nearest_folder(const std::string& path) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::absolute(path, ec);
    while (!std::filesystem::is_directory(p, ec) && p != p.parent_path()) p = p.parent_path();
    return p.string();
}

std::string real_path(const std::string& path) {
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(path, ec);
    return ec ? "" : p.generic_string();
}
bool in_temp_folder(const std::string& path) {
    return real_path(path).rfind(real_path(fs::temp_directory_path().string()) + "/", 0) == 0;
}

// (src/partition_checkpoint.h directoryFor; tests/lib.sh ps_checkpoint_dir)
std::string checkpoint_dir(std::string out, std::string scratch) {
    if (scratch.empty()) return out + ".runlog.checkpoint";
    out = lamina_slashes(out);
    if (!lamina_is_abs(out)) {
        char b[PATH_MAX], r[PATH_MAX];
        const char* here = getcwd(b, sizeof b) ? realpath(b, r) ? r : b : ".";
        out = std::string(here) + "/" + out;
    }
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : out) h = (h ^ c) * 1099511628211ull;
    while (scratch != "/" && !scratch.empty() && scratch.back() == '/') scratch.pop_back();
    char hex[20];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    return scratch + "/" + out.substr(out.rfind('/') + 1) + "." + hex + ".runlog.checkpoint";
}

bool same_disk(const std::string& a, const std::string& b) {
    struct stat x {}, y {};
    return ::stat(nearest_folder(a).c_str(), &x) == 0 && ::stat(nearest_folder(b).c_str(), &y) == 0 && x.st_dev == y.st_dev;
}

H5Quiet::H5Quiet() {
    H5E_auto2_t fn;
    H5Eget_auto2(H5E_DEFAULT, &fn, &data_);
    fn_ = reinterpret_cast<void*>(fn);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
}

H5Quiet::~H5Quiet() { H5Eset_auto2(H5E_DEFAULT, reinterpret_cast<H5E_auto2_t>(fn_), data_); }

std::optional<std::vector<double>> h5_attr(const std::string& file, const std::string& group, const std::string& name) {
    const h5::Gate gate;
    H5Quiet q;
    std::optional<std::vector<double>> out;
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) return out;
    if (H5Lexists(f, group.c_str(), H5P_DEFAULT) > 0 && H5Aexists_by_name(f, group.c_str(), name.c_str(), H5P_DEFAULT) > 0) {
        const hid_t a = H5Aopen_by_name(f, group.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT);
        const hid_t sp = H5Aget_space(a);
        const hssize_t n = H5Sget_simple_extent_npoints(sp);
        std::vector<double> v(size_t(std::max<hssize_t>(n, 1)));
        if (H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) >= 0) out = v;
        H5Sclose(sp);
        H5Aclose(a);
    }
    H5Fclose(f);
    return out;
}

bool h5_opens(const std::string& file) {
    const h5::Gate gate;
    H5Quiet q;
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f >= 0) H5Fclose(f);
    return f >= 0;
}

bool h5_attr_exists(const std::string& file, const std::string& group, const std::string& name) {
    const h5::Gate gate;
    H5Quiet q;
    bool out = false;
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) return false;
    out = H5Lexists(f, group.c_str(), H5P_DEFAULT) > 0 && H5Aexists_by_name(f, group.c_str(), name.c_str(), H5P_DEFAULT) > 0;
    H5Fclose(f);
    return out;
}

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

bool starts_with(const std::string& s, const std::string& head) { return s.rfind(head, 0) == 0; }
std::string joined(const std::vector<std::string>& v, const std::string& between) {
    std::string out;
    for (size_t k = 0; k < v.size(); k++) out += (k ? between : "") + v[k];
    return out;
}

}  // namespace lamina

namespace lamina {

std::string py_path(const std::string& p) {
    if (p.empty()) return ".";
    std::string lead;
    size_t i = 0;
    if (p[0] == '/') {
        // POSIX keeps exactly two leading slashes; one or three and more read as one
        lead = (p.size() > 1 && p[1] == '/' && (p.size() == 2 || p[2] != '/')) ? "//" : "/";
        while (i < p.size() && p[i] == '/') i++;
    }
    std::string out;
    while (i < p.size()) {
        size_t j = p.find('/', i);
        if (j == std::string::npos) j = p.size();
        const std::string part = p.substr(i, j - i);
        if (!part.empty() && part != ".") out += (out.empty() ? "" : "/") + part;
        i = j + 1;
    }
#ifdef _WIN32
    if (out.size() == 2 && out[1] == ':' && p.size() > 2) out += '/';     // ('D:/', a drive's root, stays one)
#endif
    if (lead.empty()) return out.empty() ? "." : out;
    return lead + out;
}

int64_t snap_number(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; })) return -1;
    return std::stoll(s);
}
std::string name_of(const std::string& p) {
    const std::string whole = py_path(p), name = whole.substr(whole.rfind('/') + 1);     // (npos + 1: 0)
    return name == "." ? "" : name;
}

std::string expand_user(const std::string& p_in) {
#ifdef _WIN32
    // one separator, '/', as on Linux and macOS: the paths are joined, split and compared as text
    std::string p = p_in;
    for (char& c : p)
        if (c == '\\') c = '/';
#else
    const std::string& p = p_in;
#endif
    if (p.empty() || p[0] != '~') return p;
    size_t i = p.find('/', 1);
    if (i == std::string::npos) i = p.size();
    std::string home;
    if (i == 1) {
        const char* h = std::getenv("HOME");
        if (h) home = h;
        else if (const passwd* pw = getpwuid(getuid())) home = pw->pw_dir;
        else return p;
    } else {
        const passwd* pw = getpwnam(p.substr(1, i - 1).c_str());
        if (!pw) return p;
        home = pw->pw_dir;
    }
    while (!home.empty() && home.back() == '/') home.pop_back();
    const std::string r = home + p.substr(i);
    return r.empty() ? "/" : r;
}

bool is_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}
bool is_dir(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}
fs::path dmo_settings(const fs::path& folder) {
    const fs::path file = folder / "dmo.json", old = folder / "twin.json";
    return !is_file(file) && is_file(old) ? old : file;
}
bool is_program(const std::string& p) {
#ifdef _WIN32
    if (is_file(p + ".exe")) return true;
#endif
    return is_file(p);
}
std::vector<std::string> list_dir(const std::string& folder) {
    std::vector<std::string> out;
    DIR* dir = ::opendir(folder.c_str());
    if (!dir) return out;
    while (const dirent* e = ::readdir(dir)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") out.push_back(n);
    }
    ::closedir(dir);
    return out;
}

namespace {
double clock_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

StageClock::StageClock() : on_(Env::flag("LAMINA_TIMING")), last_(0) {
    if (on_) last_ = clock_seconds();
}

void StageClock::mark(const char* what) {
    if (!on_) return;
    const double now = clock_seconds();
    std::fprintf(stderr, "timing %s %.3f\n", what, now - last_);
    last_ = now;
}

}  // namespace lamina
