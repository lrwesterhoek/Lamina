// lamina run ps|dtfe: the batch drivers, which scripts/run_ps_dtfe.sh and scripts/run_dtfe.sh hand their arguments
// to (they were bash until the rewrite's R4; their steps, once shared in scripts/config.sh, live here now). It reads
// their options and knobs, plans a batch (DRY_RUN=1, or --dry-run: the refusals, banner, per-snapshot lines and
// expanded commands, the exit status) and runs it: a snapshot whose manifest records the very run it would start is
// up to date and not run again (FORCE=1 runs it; the steps after it still make what is missing), the free-space
// preflight, the single-instance lock
// '<prefix>.runlog.lock', the run log (.runlog.partial while it runs, then .runlog or .runlog.failed, de-ANSI'd),
// superseding the earlier run's leftovers, the coarse and fast-read copies, the void catalogue, the peak-memory line (through
// /usr/bin/time, so the run logs stay as they were), keeping the Mac awake, and a stop (INT, TERM, HUP) that waits for
// the binary, files its log and exits 128 + the signal. What the bash drivers printed and wrote is recorded in
// tests/golden/ (tests/_golden.py): tests/py_lamina_run_test.py compares the dry runs over the options and knobs,
// tests/py_lamina_driver_parity_test.py real runs; tests/run_scripts_check.sh runs the drivers' whole contract.
// lamina run pipeline is scripts/run_ps_pipeline.sh's the same way: SIMS (or all) discovered, one image plane per
// simulation ('lamina plane', remade when its geometry changes), and run_ps_dtfe.sh on the snapshots whose slice is
// missing, stale, of another plane or made with other settings (its own dry run says what it would run); compared
// with the bash pipeline's recorded output by tests/py_lamina_pipeline_test.py.
//
// The knobs are read as the bash drivers read them: an empty value is an unset one, a switch is off for 0, false, no or off
// (any case) and on for anything else. Unquoted expansions (GRID_SIZE, PADDING, PARTITION, FIELDS) are
// split into words at blanks as bash splits them; bash would also expand a word with * ? [ against the repository's
// files, which this does not.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <ctime>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../posix_compat.h"
#ifndef _WIN32
#include <spawn.h>
#endif
#ifndef _WIN32
#include <sys/wait.h>
#endif

#ifndef _WIN32
extern char** environ;   // (Windows: the C runtime's, a macro)
#endif

#include <hdf5.h>

#include "ascii.h"
#include "bricks.h"
#include "proc.h"
#include "tools.h"
#include "tess_cache.h"
#include "disk_plan.h"
#include "explore_zoom.h"
#include "jobs.h"
#include "manifest.h"
#include "preset_needs.h"
#include "run_times.h"
#include "tng_columns.h"
#include "../split_log.h"
#include "runlog.h"
#include "explore_zoom.h"
#include "fieldset.h"
#include "tess_cache.h"
#include "util.h"
#include "../env_knobs.h"
#include "../field_table.h"

namespace lamina {

namespace {

struct Stop {
    int code;
};

void out(const std::string& s) { std::cout << s << '\n' << std::flush; }
void err(const std::string& s) { std::cerr << s << '\n' << std::flush; }

std::string env(const char* k) {      // (a renamed DTFE_* variable under its old name too: env_knobs.h)
    const char* v = ::Env::value(k);
    return v ? v : "";
}
std::string envd(const char* k, const std::string& d) {  // "${K:-d}"
    const std::string v = env(k);
    return v.empty() ? d : v;
}

bool is_dir(const std::string& p) {
    struct stat st {};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool is_file(const std::string& p) {
    struct stat st {};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
#ifdef _WIN32
bool is_exec(const std::string& p) { return !p.empty() && !spawn_resolve(p, false).empty(); }   // p or p.exe
#else
bool is_exec(const std::string& p) { return !p.empty() && access(p.c_str(), X_OK) == 0; }
#endif

// knob_on / knob_bool: the switch rule (the binaries' own, src/env_knobs.h)
bool knob_on(const std::string& v) {
    if (v.empty() || v == "0") return false;
    const std::string l = ascii::lower(v);
    return !(l == "false" || l == "no" || l == "off");
}
void knob_bool(std::string& v) {
    if (!v.empty()) v = knob_on(v) ? "1" : "0";
}

std::string join_words(const std::vector<std::string>& w) {  // "$*"
    std::string s;
    for (size_t i = 0; i < w.size(); i++) s += (i ? " " : "") + w[i];
    return s;
}
// bash's word splitting of an unquoted expansion (the default IFS)
std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> w;
    std::string cur;
    bool in = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\n') {
            if (in) w.push_back(cur), cur.clear(), in = false;
        } else {
            cur += c;
            in = true;
        }
    }
    if (in) w.push_back(cur);
    return w;
}

// bash 5's printf %q: '' for an empty word; $'...' when a character does not print in the locale; else backslashes
// before the shell's special characters, a leading '#', and a '~' at the start or after ':' or '='
std::string shell_q(const std::string& s) {
    if (s.empty()) return "''";
#ifdef _WIN32
    // the C locale of the Windows runtime reads each byte as a character; POSIX's (bash's under LC_ALL=C) has none
    // above 0x7f, so those bytes go as octal escapes there
    const bool bytes_only = MB_CUR_MAX == 1;
#else
    const bool bytes_only = false;
#endif
    std::mbstate_t st {};
    bool ansic = false;
    for (size_t i = 0; i < s.size() && !ansic;) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if (!std::isprint(c)) ansic = true;
            i++;
            continue;
        }
        wchar_t wc;
        const size_t n = bytes_only ? size_t(-1) : std::mbrtowc(&wc, s.data() + i, s.size() - i, &st);
        if (n == size_t(-1) || n == size_t(-2) || n == 0 || !std::iswprint(wint_t(wc))) {
            ansic = true;
            break;
        }
        i += n;
    }
    std::string r;
    if (ansic) {
        r = "$'";
        st = {};
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c >= 0x80 && !bytes_only) {
                wchar_t wc;
                const size_t n = std::mbrtowc(&wc, s.data() + i, s.size() - i, &st);
                if (n != size_t(-1) && n != size_t(-2) && n > 0 && std::iswprint(wint_t(wc))) {
                    r.append(s, i, n);
                    i += n;
                    continue;
                }
                st = {};
            }
            switch (c) {
                case 0x1b: r += "\\E"; break;
                case '\a': r += "\\a"; break;
                case '\b': r += "\\b"; break;
                case '\f': r += "\\f"; break;
                case '\n': r += "\\n"; break;
                case '\r': r += "\\r"; break;
                case '\t': r += "\\t"; break;
                case '\v': r += "\\v"; break;
                case '\\': r += "\\\\"; break;
                case '\'': r += "\\'"; break;
                default:
                    if (c >= 0x80 || !std::isprint(c)) {
                        char b[8];
                        std::snprintf(b, sizeof b, "\\%03o", unsigned(c));
                        r += b;
                    } else {
                        r += char(c);
                    }
            }
            i++;
        }
        return r + "'";
    }
    static const std::string special = "\t\n !\"$&'()*,;<>?[\\]^`{|}";
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (special.find(c) != std::string::npos) r += '\\';
        else if (c == '#' && i == 0) r += '\\';
        else if (c == '~' && (i == 0 || s[i - 1] == ':' || s[i - 1] == '=')) r += '\\';
        r += c;
    }
    return r;
}

// the 'dirname' command
std::string dir_name(std::string p) {
    if (p.empty()) return ".";
    size_t e = p.size();
    while (e > 1 && p[e - 1] == '/') e--;
    p.resize(e);
    const size_t k = p.rfind('/');
    if (k == std::string::npos) return ".";
    size_t j = k;
    while (j > 0 && p[j - 1] == '/') j--;
    return j == 0 ? "/" : p.substr(0, j);
}

std::string after_last_slash(const std::string& p) {  // ${p##*/}
    const size_t k = p.rfind('/');
    return k == std::string::npos ? p : p.substr(k + 1);
}

// Does a snapshot carry its own Lagrangian positions? 'yes', 'no', or 'unknown' when the file cannot be read (as the
// driver's h5py probe answers)
std::string has_initial_coords(const std::string& file) {
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) return "unknown";
    H5G_info_t gi;
    std::string ans = "no";
    if (H5Gget_info(f, &gi) < 0) ans = "unknown";
    for (hsize_t i = 0; ans == "no" && i < gi.nlinks; i++) {
        const ssize_t len = H5Lget_name_by_idx(f, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        if (len < 0) continue;
        std::string n(size_t(len) + 1, '\0');
        H5Lget_name_by_idx(f, ".", H5_INDEX_NAME, H5_ITER_INC, i, n.data(), n.size(), H5P_DEFAULT);
        n.resize(size_t(len));
        if (n.rfind("PartType", 0) != 0) continue;
        const hid_t o = H5Oopen(f, n.c_str(), H5P_DEFAULT);
        const bool group = o >= 0 && H5Iget_type(o) == H5I_GROUP;
        if (o >= 0) H5Oclose(o);
        if (!group) continue;  // (h5py's 'in' iterates a dataset's values: never the name)
        if (H5Lexists(f, (n + "/InitialCoordinates").c_str(), H5P_DEFAULT) > 0) ans = "yes";
    }
    H5Fclose(f);
    return ans;
}

std::string cwd_physical() {
    char b[PATH_MAX];
    if (!getcwd(b, sizeof b)) return ".";
    char r[PATH_MAX];
    return realpath(b, r) ? std::string(r) : std::string(b);
}

// ---------------------------------------------------------------- a real run's steps

volatile std::sig_atomic_t g_stop = 0;  // the first SIGINT / SIGTERM / SIGHUP: handled once the binary has ended
void on_signal(int s) {
    if (!g_stop) g_stop = s;
}

// a child with its stdout into out_fd (-1: ours), its stderr into err_fd (-2: out_fd's, -1: ours) and its stdin from
// in_fd (-1: ours), the default signal handling restored
pid_t spawn(const std::vector<std::string>& argv, int out_fd, bool search = false, int in_fd = -1, int err_fd = -2) {
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&fa);
    posix_spawnattr_init(&attr);
    if (err_fd == -2) err_fd = out_fd;
    if (in_fd >= 0) posix_spawn_file_actions_adddup2(&fa, in_fd, 0);
    if (out_fd >= 0) posix_spawn_file_actions_adddup2(&fa, out_fd, 1);
    if (err_fd >= 0) posix_spawn_file_actions_adddup2(&fa, err_fd, 2);
    sigset_t def, none;
    sigemptyset(&def);
    for (int s : {SIGPIPE, SIGINT, SIGTERM, SIGHUP}) sigaddset(&def, s);
    sigemptyset(&none);
    posix_spawnattr_setsigdefault(&attr, &def);
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK);
    std::vector<char*> av;
    for (const auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int rc = search ? posix_spawnp(&pid, av[0], &fa, &attr, av.data(), environ)
                          : posix_spawn(&pid, av[0], &fa, &attr, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    if (rc != 0) {
        err(argv[0] + ": " + std::strerror(rc));
        return -1;
    }
    return pid;
}

// the shell's exit status of a child: its code, or 128 + the signal that ended it
int wait_rc(pid_t pid) {
    if (pid < 0) return 127;
    int st = 0;
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) return 127;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

bool write_all(int fd, const char* p, size_t n) {
    while (n > 0) {
        const ssize_t k = ::write(fd, p, n);
        if (k < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += k;
        n -= size_t(k);
    }
    return true;
}

// 'argv 2>&1 | tee log' (log '': none), or with 'indent' '| sed "s/^/<indent>/"'; the child's status. 'split': the
// program's whole log goes into the file and its short one on the screen ('lamina split-log' for the tee). With a log
// the tee is its own process, as in the scripts: a driver killed outright leaves the binary and its tee running, so
// the binary is not cut off at its next line (SIGPIPE), its log keeps growing in the .partial, and the next driver
// finds the tee naming the snapshot (Driver::lock_live_process) and keeps the lock.
int run_piped(const std::vector<std::string>& argv, const std::string& log, const std::string& indent = "", bool split = false) {
    const std::string self = self_exe_path();
    split = split && !log.empty() && !self.empty();
    int p[2];
    if (pipe(p) != 0) return 127;
    fcntl(p[0], F_SETFD, FD_CLOEXEC);
    fcntl(p[1], F_SETFD, FD_CLOEXEC);
    // (Windows: no tee program, and a driver killed outright takes its pipe with it: the copy below, in this process)
#ifndef _WIN32
    if (!log.empty() && indent.empty()) {
        if (split) setenv("LAMINA_SPLIT_LOG", "1", 1);
        const pid_t pid = spawn(argv, p[1]);
        unsetenv("LAMINA_SPLIT_LOG");
        ::close(p[1]);
        const pid_t tee = split ? spawn({self, "split-log", log}, -1, false, p[0]) : spawn({"tee", log}, -1, true, p[0]);
        ::close(p[0]);
        const int rc = wait_rc(pid);
        wait_rc(tee);
        return rc;
    }
#endif
    int logfd = -1;
    if (!log.empty()) {
        logfd = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        if (logfd < 0) err("tee: " + log + ": " + std::strerror(errno));
    }
    if (split) setenv("LAMINA_SPLIT_LOG", "1", 1);
    const pid_t pid = spawn(argv, p[1]);
    unsetenv("LAMINA_SPLIT_LOG");
    ::close(p[1]);
    char buf[65536];
    bool line_start = true;
    splitLog::Reader logs;
    for (;;) {
        const ssize_t n = ::read(p[0], buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        logs.read({buf, size_t(n)});
        if (indent.empty()) {
            write_all(1, logs.brief.data(), logs.brief.size());
        } else {
            std::string o;
            for (ssize_t i = 0; i < n; i++) {
                if (line_start) o += indent;
                o += buf[i];
                line_start = buf[i] == '\n';
            }
            write_all(1, o.data(), o.size());
        }
        if (logfd >= 0) write_all(logfd, logs.whole.data(), logs.whole.size());
    }
    if (!indent.empty() && !line_start) write_all(1, "\n", 1);
    ::close(p[0]);
#ifdef _WIN32
    // no /usr/bin/time: the program's peak working set goes into its log as GNU time words it (peak_memory_text)
    const int rc = wait_rc(pid);
    if (logfd >= 0 && indent.empty()) {
        if (const long kb = lamina_last_waited_maxrss_kb(); kb > 0) {
            const std::string l = "\tMaximum resident set size (kbytes): " + std::to_string(kb) + "\n";
            write_all(logfd, l.data(), l.size());
        }
    }
    if (logfd >= 0) ::close(logfd);
    return rc;
#else
    if (logfd >= 0) ::close(logfd);
    return wait_rc(pid);
#endif
}

// ... of a step with another one at work beside it ('beside', -1: none): a stop of this program stops both, so that neither is left behind
int wait_beside(pid_t pid, pid_t beside) {
    if (pid < 0) return 127;
    int st = 0;
    for (bool told = false;;) {
        const pid_t got = waitpid(pid, &st, WNOHANG);
        if (got == pid) break;
        if (got < 0 && errno != EINTR) return 127;
        if (g_stop && !told) {
            for (pid_t p : {pid, beside})
                if (p > 0) kill(p, SIGTERM);
            told = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// what program 'pid' writes into 'fd', each line after 'indent', until it ends; a stop of this program stops it
void show_indented(pid_t pid, int fd, const std::string& indent) {
    std::atomic<bool> over{false};
    std::thread watch([&] {
        while (!over && !g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (!over && pid > 0) kill(pid, SIGTERM);
    });
    char buf[65536];
    bool line_start = true;
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        std::string o;
        for (ssize_t i = 0; i < n; i++) {
            if (line_start) o += indent;
            o += buf[i];
            line_start = buf[i] == '\n';
        }
        write_all(1, o.data(), o.size());
    }
    over = true;
    watch.join();
    if (!line_start) write_all(1, "\n", 1);
}

int run_quiet(const std::vector<std::string>& argv) {
    const int dn = ::open(LAMINA_DEVNULL, O_WRONLY | O_CLOEXEC);
    const int rc = wait_rc(spawn(argv, dn));
    if (dn >= 0) ::close(dn);
    return rc;
}

std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream o;
    o << f.rdbuf();
    return o.str();
}
std::string chomp(std::string s) {  // $(...) drops the trailing newlines
    while (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}
std::string temp_file(const std::string& name) {  // mktemp "${TMPDIR:-/tmp}/<name>.XXXXXX"
    std::string t = lamina_temp_folder() + "/" + name + ".XXXXXX";
    std::vector<char> b(t.begin(), t.end());
    b.push_back('\0');
    const int fd = mkstemp(b.data());
    if (fd < 0) return "";
    ::close(fd);
    return std::string(b.data());
}
bool copy_preserving(const std::string& from, const std::string& to) {  // cp -p
    std::error_code ec;
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) return false;
    struct stat st {};
    if (stat(from.c_str(), &st) == 0) {
        chmod(to.c_str(), st.st_mode & 07777);
#ifdef __APPLE__
        const struct timespec ts[2] = {st.st_atimespec, st.st_mtimespec};
#else
        const struct timespec ts[2] = {st.st_atim, st.st_mtim};
#endif
        utimensat(AT_FDCWD, to.c_str(), ts, 0);
    }
    return true;
}
struct timespec mtime_of(const struct stat& st) {
#ifdef __APPLE__
    return st.st_mtimespec;
#else
    return st.st_mtim;
#endif
}

// expected_output_bytes
int64_t expected_output_bytes(int64_t g, int64_t b, const std::vector<std::string>& fields) {
    int64_t n = 2;
    for (auto f : fields) {
        if (f.size() >= 2 && f.compare(f.size() - 2, 2, "_a") == 0) f.resize(f.size() - 2);
        if (f == "density" || f == "divergence") n += 1;
        else if (f == "velocity" || f == "vorticity") n += 3;
        else if (f == "gradient") n += 9;
        else if (f == "shear") n += 5;
        else if (f == "dispersion") n += 7;
        else n += 1;
    }
    return g * g * g * b * n * 11 / 10;
}

std::string gb1(double bytes) {
    char b[64];
    std::snprintf(b, sizeof b, "%.1f", bytes);
    return b;
}

// peak_memory_text: '<F> GB footprint, <R> GB resident' or '<R> GB resident' from the time wrapper's lines
std::string peak_memory_text(const std::string& log) {
    std::istringstream in(read_file(log));
    std::string line, peak, fp;
    bool have_peak = false, have_fp = false;
    double peak_bytes = 0, fp_bytes = 0;
    while (std::getline(in, line)) {
        const std::string l = ascii::lower(line);
        if (!have_peak && l.find("maximum resident set size") != std::string::npos) {
            const auto w = words(line);
            if (l.find("kbytes") != std::string::npos) {
                std::string digits;
                for (char c : w.back())
                    if (c >= '0' && c <= '9') digits += c;
                peak_bytes = std::strtod(digits.c_str(), nullptr) * 1024;
            } else {
                peak_bytes = std::strtod(w.empty() ? "" : w[0].c_str(), nullptr);
            }
            have_peak = true;
        }
        if (!have_fp && l.find("peak memory footprint") != std::string::npos) {
            const auto w = words(line);
            fp_bytes = std::strtod(w.empty() ? "" : w[0].c_str(), nullptr);
            have_fp = true;
        }
    }
    if (!have_peak) return "";
    const std::string r = gb1(peak_bytes / 1073741824.0) + " GB resident";
    return have_fp ? gb1(fp_bytes / 1073741824.0) + " GB footprint, " + r : r;
}

bool integer_ge(const std::string& v, long long bound) {  // [ "$v" -ge bound ] 2>/dev/null
    size_t a = v.find_first_not_of(" \t\n"), b = v.find_last_not_of(" \t\n");
    if (a == std::string::npos) return false;
    std::string t = v.substr(a, b - a + 1);
    size_t i = (t[0] == '-' || t[0] == '+') ? 1 : 0;
    if (i >= t.size()) return false;
    for (size_t k = i; k < t.size(); k++)
        if (t[k] < '0' || t[k] > '9') return false;
    return std::strtoll(t.c_str(), nullptr, 10) >= bound;
}

// The drivers' headers (line 2 to the first blank line, '# ' stripped), for --help without --as
const char* kHeaderPs =
    "Batch-run PS-DTFE over TNG snapshots: each particle needs its position and its initial (Lagrangian) position\n"
    "(Gadget HDF5: the snapshot's own or combined_ics.hdf5). Needs LAMINA_DATA_ROOT (or -d, one simulation's folder) and\n"
    "the simulation (-s or LAMINA_SIM); the knobs are run_ps_dtfe.sh's (docs/tng.md's knob table).\n";
const char* kHeaderDtfe =
    "Batch-run standard DTFE over TNG snapshots. Needs LAMINA_DATA_ROOT (or -d, one simulation's folder) and the\n"
    "simulation (-s or LAMINA_SIM); the knobs are run_dtfe.sh's (docs/tng.md's knob table).\n";

struct Driver {
    bool ps = true;
    std::string as;            // $0: the name the usage line and getopts' messages give
    std::string repo;          // REPO_ROOT

    // the shared settings
    std::string DATA_ROOT, SIMULATION, CALLER_PADDING, GRID_SIZE, PADDING;
    std::vector<std::string> SNAPSHOTS{"99"};
    // the drivers'
    std::string PARTITION, MAX_CONCURRENT, SUBSAMPLES, THREADS, SCRATCH_DIR, SAMPLE_POINTS, PTS_VEL_GRAD, GPU_SHARE,
        PARTICLE_STORE, PS_MERGE, LAMINA_RESUME, AUTO_TUNE_REPORT, PS_VERTEX_MASS, PS_CAUSTICS, PS_CAUSTIC_CUSPS, PS_MASS_FLUX,
        PS_STREAM_AVERAGE, PS_STREAM_TWINS, PS_DENSITY_WEIGHTED, MEAN_FIELD_GRIDS, MEAN_FIELD_EXTRA, TNG_FIELDS, EXPLORE_TABLES, COARSE_GRIDS, BRICK_GRIDS, VOIDS, KEEP_TESSELLATION, TESSELLATION_FOLDER, TESSELLATION_CACHE, caller_exact, LAMINA_EXACT_AVERAGE, FACE_GRADIENT,
        DATA_DIR, PARALLEL_TRIANGULATION, PS_LAGRANGIAN_PADDING, PS_ELEMENTS, PS_SMOOTH_SITES, PS_STARTS_AS_GIVEN, OUTPUT_PREFIX, DRY_RUN, FIELDS, SCALAR_DATASET,
        LAMINA_PRECISION, PS_LAGRANGIAN_INPUT, BIN, DTFE_GPU, OMP, FORCE;
    std::string MPC_UNIT = "1000";
    std::vector<std::string> scalar_args, run_mode_args, exact_extras_args, exact_extras_added, density_weighted_added;
    std::string avg_flag, average_src;
    bool gpu_flag = false, run_mode_given_set = false;
    std::string SPACE_CHECK;
    // a real run's state (runlog_contract_start)
    std::vector<std::string> TIME_WRAP;
    std::string live_log, live_rc, live_lock, sup_marker, sup_oldlog, sup_list, cur_n;
    time_t seconds0 = 0;
    std::string pid_text() const { return std::to_string(getpid()); }

    void usage() const {
        out("Usage: " + as + " [-d DATA_DIR] [-s SIMULATION] [-g GRID_SIZE] [-n SUBSAMPLES] [-m] [-e | --sampled] "
            "[--run-mode MODE] [snapshot ...]");
    }

    // driver_help_version
    void help_version(const std::string& first) const {
        if (first == "-h" || first == "--help") {
            std::string text;
            const std::string script = read_text(as);
            if (!script.empty()) {
                // sed -n '2,/^$/p' | sed -e 's/^# \{0,1\}//'
                size_t pos = script.find('\n');
                while (pos != std::string::npos && pos + 1 <= script.size()) {
                    const size_t e = script.find('\n', pos + 1);
                    std::string line = script.substr(pos + 1, e == std::string::npos ? std::string::npos : e - pos - 1);
                    if (e == std::string::npos && line.empty()) break;
                    std::string shown = line;
                    if (shown.rfind("# ", 0) == 0) shown = shown.substr(2);
                    else if (shown.rfind("#", 0) == 0) shown = shown.substr(1);
                    text += shown + "\n";
                    if (line.empty()) break;
                    pos = e;
                }
            } else {
                text = std::string(ps ? kHeaderPs : kHeaderDtfe) + "\n";
            }
            std::cout << text << std::flush;
            usage();
            throw Stop{0};
        }
        if (first == "--version") {
            const auto v = run_capture({"git", "-C", repo, "describe", "--always", "--dirty"}, 30.0);
            std::cout << (v ? *v : std::string("unknown\n")) << std::flush;
            throw Stop{0};
        }
    }

    // driver_long_options: each long option spelled as its letter, token for token
    std::vector<std::string> long_options(const std::string& spec, const std::vector<std::string>& a) const {
        std::vector<std::string> r;
        bool want = false, stop = false;
        for (const auto& t : a) {
            if (stop || want) {
                r.push_back(t);
                want = false;
                continue;
            }
            if (t == "--") {
                r.push_back(t);
                stop = true;
            } else if (t.rfind("--", 0) == 0) {
                const size_t eq = t.find('=');
                const std::string name = t.substr(0, eq);
                const std::string val = eq == std::string::npos ? "" : t.substr(eq + 1);
                std::string letter;
                static const std::pair<const char*, const char*> table[] = {
                    {"--sim", "s"}, {"--sim-dir", "d"}, {"--grid", "g"}, {"--gpu", "m"}, {"--exact", "e"},
                    {"--sampled", "S"}, {"--subsamples", "n"}, {"--help", "h"}, {"--run-mode", "R"},
                    {"--groupcats", "c"}, {"--trees", "t"}, {"--ics", "i"}, {"--tng-fields", "f"}, {"--api-key", "k"}};
                for (const auto& [n, l] : table)
                    if (name == n) letter = l;
                if (spec.find(letter) == std::string::npos) letter.clear();
                if (letter.empty()) {
                    err("Error: unknown option '" + name + "'.");
                    usage();
                    throw Stop{1};
                }
                if (spec.find(letter + ":") != std::string::npos) {
                    if (t == name) r.push_back("-" + letter), want = true;
                    else if (!val.empty()) r.push_back("-" + letter + val);
                    else {
                        err("Error: option '" + name + "' needs a value.");
                        usage();
                        throw Stop{1};
                    }
                } else {
                    if (t != name) {
                        err("Error: option '" + name + "' takes no value.");
                        usage();
                        throw Stop{1};
                    }
                    r.push_back("-" + letter);
                }
            } else if (t.size() >= 2 && t[0] == '-') {
                r.push_back(t);
                for (size_t i = 1; i < t.size(); i++) {
                    if (spec.find(std::string(1, t[i]) + ":") != std::string::npos) {
                        if (i == t.size() - 1) want = true;
                        break;
                    }
                }
            } else {
                r.push_back(t);
                stop = true;
            }
        }
        return r;
    }

    void average_option(char c) {
        const std::string f = c == 'e' ? "-e" : "--sampled";
        if (!avg_flag.empty() && avg_flag != f) {
            avg_flag = "both";
        } else {
            avg_flag = f;
            LAMINA_EXACT_AVERAGE = c == 'e' ? "1" : "0";
        }
    }

    // driver_options (bash getopts over the translated arguments); returns the index of the first operand
    size_t options(const std::vector<std::string>& a) {
        const std::string spec = "d:s:g:n:meSR:h";
        const std::vector<std::string> t = long_options(spec, a);
        size_t ind = 0, sp = 1;
        while (ind < t.size()) {
            const std::string& tok = t[ind];
            if (sp == 1) {
                if (tok.size() < 2 || tok[0] != '-') break;
                if (tok == "--") {
                    ind++;
                    break;
                }
            }
            const char c = tok[sp];
            const size_t k = spec.find(c);
            if (c == ':' || k == std::string::npos) {
                err(as + ": illegal option -- " + std::string(1, c));
                usage();
                throw Stop{1};
            }
            std::string arg;
            if (k + 1 < spec.size() && spec[k + 1] == ':') {
                if (sp + 1 < tok.size()) {
                    arg = tok.substr(sp + 1);
                    ind++;
                    sp = 1;
                } else {
                    ind++;
                    sp = 1;
                    if (ind >= t.size()) {
                        err(as + ": option requires an argument -- " + std::string(1, c));
                        usage();
                        throw Stop{1};
                    }
                    arg = t[ind++];
                }
            } else if (++sp >= tok.size()) {
                ind++;
                sp = 1;
            }
            switch (c) {
                case 'd': DATA_DIR = arg; break;
                case 's': SIMULATION = arg; break;
                case 'h': usage(); throw Stop{0};
                case 'g': GRID_SIZE = arg; break;
                case 'n': SUBSAMPLES = arg; break;
                case 'm':
                    gpu_flag = true;
                    DTFE_GPU = "1";
                    setenv("LAMINA_GPU", "1", 1);
                    break;
                case 'e':
                case 'S': average_option(c); break;
                case 'R':
                    if (arg == "auto") run_mode_args.clear();
                    else run_mode_args = {"--run-mode", arg};
                    break;
            }
        }
        if (DATA_DIR.empty() && DATA_ROOT.empty()) {
            err("Error: no data folder: set LAMINA_DATA_ROOT to the folder that holds the simulations (e.g. "
                "LAMINA_DATA_ROOT=~/IllustrisTNG).");
            throw Stop{2};
        }
        if (SIMULATION.empty()) {
            err("Error: no simulation given: pass -s SIMULATION (or set LAMINA_SIM), e.g. -s TNG100-3-Dark.");
            throw Stop{2};
        }
        return ind;
    }

    // average_resolve
    void average_resolve(const std::string& what) {
        if (ascii::lower(caller_exact) == "auto") caller_exact.clear();
        if (avg_flag == "both") {
            err("Error: '-e' ('--exact') and '--sampled' exclude each other: the '_a' cell averages are integrated "
                "exactly or sampled.");
            usage();
            throw Stop{1};
        } else if (!avg_flag.empty()) {
            average_src = avg_flag;
        } else if (!caller_exact.empty()) {
            knob_bool(LAMINA_EXACT_AVERAGE);
            average_src = "LAMINA_EXACT_AVERAGE=" + LAMINA_EXACT_AVERAGE;
        } else if (!SUBSAMPLES.empty()) {
            LAMINA_EXACT_AVERAGE = "0";
            average_src = "SUBSAMPLES=" + SUBSAMPLES;
        } else {
            LAMINA_EXACT_AVERAGE = "1";
            average_src = "the default";
        }
        if (!what.empty() && LAMINA_EXACT_AVERAGE == "1" && !SUBSAMPLES.empty())
            out("Note: SUBSAMPLES=" + SUBSAMPLES + " is ignored: " + average_src + " asks for the exact " + what);
    }

    // scalar_dataset_resolve
    void scalar_dataset_resolve() {
        bool has_den = false, has_scalar = false;
        scalar_args.clear();
        for (const auto& f : words(FIELDS)) {
            if (!f.empty() && f[0] == '-') {
                err("Error: FIELDS names fields, not options (got '" + f +
                    "'); a particle value to grid is SCALAR_DATASET=NAME.");
                throw Stop{2};
            }
            if (f == "density" || f == "density_a") has_den = true;
            if (f == "scalar" || f == "scalar_a" || f == "scalarGradient" || f == "scalarGradient_a") has_scalar = true;
        }
        if (SCALAR_DATASET.empty()) {
            if (has_scalar) {
                err("Error: FIELDS names a scalar field but SCALAR_DATASET is not set: the program would read no");
                err("       particle value and write zeros. Name the dataset, e.g. SCALAR_DATASET=Potential.");
                throw Stop{2};
            }
            return;
        }
        if (SCALAR_DATASET.find('/') != std::string::npos || SCALAR_DATASET.find(' ') != std::string::npos ||
            SCALAR_DATASET[0] == '-') {
            err("Error: SCALAR_DATASET must be the NAME of a per-particle dataset, e.g. Potential (got '" +
                SCALAR_DATASET + "').");
            throw Stop{2};
        }
        const std::string padded = " " + FIELDS + " ";
        if (padded.find(" scalar ") == std::string::npos && padded.find(" scalar_a ") == std::string::npos)
            FIELDS += " scalar_a";
        if (!has_den) FIELDS = "density_a " + FIELDS;
        scalar_args = {"--scalar-dataset", SCALAR_DATASET};
    }

    // snapshot_args
    void snapshot_args(const std::vector<std::string>& a) {
        if (!a.empty()) SNAPSHOTS = a;
        for (auto& s : SNAPSHOTS) {
            bool num = !s.empty();
            for (char c : s) num = num && c >= '0' && c <= '9';
            if (!num) {
                err("Error: snapshot '" + s + "' is not a number.");
                throw Stop{2};
            }
            const size_t nz = s.find_first_not_of('0');
            s = nz == std::string::npos ? "0" : s.substr(nz);
        }
    }

    std::string sim_dir(const std::string& sim) const {
        const std::string fam = sim.substr(0, sim.find('-'));
        if (is_dir(DATA_ROOT + "/" + sim)) return DATA_ROOT + "/" + sim;
        if (fam != sim && is_dir(DATA_ROOT + "/" + fam)) return DATA_ROOT + "/" + fam + "/" + sim;
        return DATA_ROOT + "/" + sim;
    }

    void data_root_problem(const std::string& dir) const {
        if (is_dir(dir)) return;
        std::string root = DATA_ROOT;
        if (!(dir == root || dir.rfind(root + "/", 0) == 0)) root = dir_name(dir);
        if (is_dir(root)) return;
        err("Error: the data folder '" + root + "' does not exist: is the data disk mounted?");
        err("       Set LAMINA_DATA_ROOT (or -d DATA_DIR) to where the snapshots are.");
        throw Stop{2};
    }

    // driver_binary
    void driver_binary(const std::string& name) {
        if (LAMINA_PRECISION == "single") BIN = "./" + name;
        else if (LAMINA_PRECISION == "double") BIN = "./" + name + "-double";
        else {
            err("Error: LAMINA_PRECISION must be 'single' or 'double' (got '" + LAMINA_PRECISION + "').");
            throw Stop{1};
        }
        if (!is_exec(BIN)) {
            if (LAMINA_PRECISION == "double")
                err("Error: " + BIN + " is not built: use Lamina's Settings, or 'make DTFE PS-DTFE DOUBLE=1'.");
            else
                err("Error: " + BIN + " is not built: use Lamina's Settings, or 'make " + name + "'.");
            throw Stop{1};
        }
    }

    std::string device_given() const {
        if (gpu_flag) return "the GPU (-m)";
        if (!DTFE_GPU.empty()) return "LAMINA_GPU=" + DTFE_GPU;
        return "the program's pick";
    }
    std::string run_mode_given() const {
        if (!run_mode_args.empty()) return run_mode_args[0] + " " + run_mode_args[1];
        const std::string m = env("LAMINA_RUN_MODE");
        if (!m.empty()) return "LAMINA_RUN_MODE=" + m;
        return "the program's default";
    }

    // AUTO_TUNE_REPORT=1: the memory a run needs, from the particles it would read; plan: from the file's header alone,
    // with the bytes the run writes
    bool reporting() const { return AUTO_TUNE_REPORT != "0"; }
    void auto_tune_report_check() {
        if (ascii::lower(AUTO_TUNE_REPORT) == "plan") AUTO_TUNE_REPORT = "plan";
        else knob_bool(AUTO_TUNE_REPORT);
    }
    std::vector<std::string> report_args() const {
        if (!reporting()) return {};
        if (AUTO_TUNE_REPORT == "plan") return {"--auto-tune-report", "--auto-tune-plan"};
        return {"--auto-tune-report"};
    }

    std::vector<std::string> resume_args_for(const std::string& root) const {
        const std::string ck = checkpoint_dir(root, SCRATCH_DIR);
        if (!reporting() && is_file(ck + "/checkpoint")) {
            if (LAMINA_RESUME == "0") {
                out("  Starting over: this run replaces a killed run's checkpoint in " + ck);
            } else {
                out("  Resuming: a killed run's checkpoint is in " + ck);
                return {"--resume"};
            }
        }
        return {};
    }

    static void dry_run_print(const std::string& input, const std::string& root, const std::string& log,
                              const std::vector<std::string>& cmd) {
        out("  DRY RUN -- would run:");
        std::string line;
        for (const auto& a : cmd) line += "    " + shell_q(a);
        out(line);
        out("  input:   " + input + " (exists)");
        out("  outputs: " + root + ".* and the run log " + log);
    }

    // a snapshot whose manifest records this very run (the same binary build, arguments and input files, every file
    // as the run left it: manifest.h run_record_holds) is not run again; FORCE=1 runs it, a killed run's checkpoint
    // is taken up or replaced, an auto-tune report always runs. A dry run plans it and says so (the command is still
    // printed after 'would run:', which the pipeline reads). cmd: the run's command without --resume.
    bool up_to_date(const std::vector<std::string>& cmd, const std::string& input, const std::string& root,
                    const std::string& log) const {
        std::string why;
        if (FORCE == "1" || reporting() || is_file(checkpoint_dir(root, SCRATCH_DIR) + "/checkpoint"))
            return false;
        // the run recorded without the MEAN_FIELD_EXTRA fields exact_extras_resolve adds (or with them, now not asked
        // for) serves too: the mean-field step makes what it did not deposit (run_record_holds_but_extras)
        bool plain = false;
        if (!run_record_holds(cmd, why)) {
            bool record_had = false;
            if (!run_record_holds_but_extras(cmd, why, record_had)) return false;
            plain = !exact_extras_added.empty() && !record_had;
        }
        out("  Up to date: " + after_last_slash(root) + ".*");
        if (plain) out("    (that run did not deposit " + join_words(exact_extras_added) + ")");
        if (DRY_RUN == "1") {
            out("  DRY RUN -- would run: nothing; again with FORCE=1:");
            std::string line;
            for (const auto& a : cmd) line += "    " + shell_q(a);
            out(line);
            out("  input:   " + input + " (exists)");
            out("  outputs: " + root + ".* and the run log " + log + " (all there)");
        }
        return true;
    }

    static std::string up_to_date_count(int current) {
        return current > 0 ? ", " + std::to_string(current) + " up to date" : std::string();
    }

    int dry_run_exit(int planned, int skipped, int current = 0) const {
        out("DRY RUN: " + std::to_string(planned) + " snapshot(s) planned" +
            (current > 0 ? " (" + std::to_string(current) + " of them up to date)" : std::string()) + ", " +
            std::to_string(skipped) + " skipped for missing inputs; nothing was run.");
        if (planned > 0) return 0;
        err("ERROR: nothing to run (looked under '" + DATA_DIR + "').");
        return 1;
    }

    static std::string n_str_of(const std::string& s) {
        if (s.size() >= 3) return s;
        return std::string(3 - s.size(), '0') + s;
    }

    static void add(std::vector<std::string>& v, const std::vector<std::string>& w) { v.insert(v.end(), w.begin(), w.end()); }


    // ---------------------------------------------------------------- a real run
    void time_wrap_resolve() {
        TIME_WRAP.clear();
        if (!is_exec("/usr/bin/time")) return;
        if (run_quiet({"/usr/bin/time", "-l", "true"}) == 0) TIME_WRAP = {"/usr/bin/time", "-l"};
        else if (run_quiet({"/usr/bin/time", "-v", "true"}) == 0) TIME_WRAP = {"/usr/bin/time", "-v"};
    }
    void keep_awake() const {  // caffeinate follows this program's pid
        if (DRY_RUN == "1" || which("caffeinate").empty()) return;
        spawn({"caffeinate", "-i", "-m", "-w", pid_text()}, -1, true);
    }
    void contract_start() {
        struct sigaction sa {};
        sa.sa_handler = on_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        for (int sg : {SIGINT, SIGTERM, SIGHUP}) sigaction(sg, &sa, nullptr);
    }
    void sup_clean() {
        if (!sup_marker.empty()) std::remove(sup_marker.c_str());
        if (!sup_oldlog.empty()) std::remove(sup_oldlog.c_str());
        sup_marker.clear();
        sup_oldlog.clear();
    }
    void lock_release(const std::string& lock) const {
        if (lock.empty() || !is_dir(lock)) return;
        if (chomp(read_file(lock + "/pid")) == pid_text()) {
            std::error_code ec;
            std::filesystem::remove_all(lock, ec);
        }
    }
    // the EXIT trap
    void at_exit() {
        lock_release(live_lock);
        sup_clean();
    }
    // on_stop: the attempt's log becomes '.runlog.failed', the lock and temp files go, the signal is raised again
    [[noreturn]] void on_stop(int sg) {
        const std::string rc = live_rc.empty() ? "1" : live_rc;
        if (!live_log.empty() && is_file(live_log)) {
            runlog::finish_runlog(live_log, std::atoi(rc.c_str()));
            if (rc != "0")
                out("  Stopped: snapshot " + cur_n + " did not finish; its log is " +
                    live_log.substr(0, live_log.size() - 8) + ".failed");
        }
        lock_release(live_lock);
        sup_clean();
#ifndef _WIN32
        std::signal(sg, SIG_DFL);
        std::raise(sg);
#endif
        std::_Exit(128 + sg);   // (Windows: the status the shells report for the signal)
    }
    void check_stop() {
        if (g_stop) on_stop(g_stop);
    }

    // run_lock_live_process: 'pid args' of a live process naming the output root on its command line
    std::string lock_live_process(const std::string& root) const {
        if (root.empty()) return "";
        const auto ps_out = run_capture({"ps", "-A", "-ww", "-o", "pid=,args="}, 30.0);
        if (!ps_out) return "";
        std::istringstream in(*ps_out);
        std::string line;
        while (std::getline(in, line)) {
            const size_t a = line.find_first_not_of(" \t");
            if (a == std::string::npos) continue;
            line = line.substr(a);
            const size_t sp = line.find(' ');
            const std::string pid = line.substr(0, sp), args = sp == std::string::npos ? line : line.substr(sp + 1);
            if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos) continue;
            if (pid == pid_text()) continue;
            const std::string padded = " " + args + " ";
            if (padded.find(" " + root + " ") != std::string::npos || padded.find(" " + root + ".") != std::string::npos)
                return pid + " " + args;
        }
        return "";
    }
    // run_lock_take: the single-instance lock '<prefix>.runlog.lock', a folder holding the driver's pid
    bool lock_take(const std::string& lock) const {
        std::string root = lock;
        if (ends_with(root, ".runlog.lock")) root.resize(root.size() - std::string(".runlog.lock").size());
        for (int tries = 0; tries < 2; tries++) {
            if (mkdir(lock.c_str(), 0777) == 0) {
                std::ofstream(lock + "/pid") << pid_text() << "\n";
                return true;
            }
            if (!is_dir(lock)) {
                err("  Error: cannot create the lock '" + lock + "' (is the output folder writable?)");
                return false;
            }
            std::string pid = chomp(read_file(lock + "/pid"));
            if (pid.empty()) {
                sleep(1);
                pid = chomp(read_file(lock + "/pid"));
            }
            std::string cmd;
            if (!pid.empty() && pid.find_first_not_of("0123456789") == std::string::npos &&
                kill(pid_t(std::atoll(pid.c_str())), 0) == 0) {
                const auto o = run_capture({"ps", "-o", "args=", "-p", pid}, 30.0);
                cmd = o ? chomp(*o) : "";
            }
            if (cmd.find("run_dtfe.sh") != std::string::npos || cmd.find("run_ps_dtfe.sh") != std::string::npos ||
                cmd.find("lamina run") != std::string::npos) {
                err("  Error: another driver (pid " + pid + ") is running this snapshot into the same output:");
                err("         " + lock);
                err("         Wait for it, or stop it");
                return false;
            }
            if (root != lock) {
                const std::string live = lock_live_process(root);
                if (!live.empty()) {
                    const size_t sp = live.find(' ');
                    err("  Error: the driver that locked this snapshot (pid " + (pid.empty() ? "unknown" : pid) +
                        ") is gone, but a process still");
                    err("         works on it (pid " + live.substr(0, sp) + "): " + live.substr(sp + 1));
                    err("         Wait for it, or stop it (kill " + live.substr(0, sp) + "). The lock stays: " + lock);
                    return false;
                }
            }
            out("  Note: removing a stale lock (pid " + (pid.empty() ? "unknown" : pid) + " is no longer running): " + lock);
            std::error_code ec;
            std::filesystem::remove_all(lock, ec);
        }
        err("  Error: could not take the lock '" + lock + "'");
        return false;
    }

    // output_space_problem: false (with the reason) when the folder is not writable or too full for the grids
    bool space_ok(const std::string& dir, int64_t need) const {
        if (access(dir.c_str(), W_OK) != 0) {
            err("  Error: the output folder '" + dir + "' is not writable");
            return false;
        }
        if (SPACE_CHECK == "0") return true;
        struct statvfs v {};
        if (statvfs(dir.c_str(), &v) != 0) return true;
        const double avail = double(v.f_bavail) * double(v.f_frsize);
        if (avail < double(need)) {
            err("  Error: " + dir + " has " + gb::disk(avail) + " free; this run needs about " + gb::disk(double(need)));
            return false;
        }
        return true;
    }
    // snapshot_preflight: room for the grids, then the lock (held in live_lock). The room: what the binary lists for
    // 'cmd' ('--list-outputs') and what the after-steps make of it (disk_plan.h), on each file system; a binary that
    // gives no plan (a stand-in) leaves the estimate from GRID_SIZE and FIELDS (expected_output_bytes)
    bool preflight(const std::string& input_dir, const std::string& run_log, const std::vector<std::string>& cmd,
                   const AfterSteps& after) {
        bool room = true;
        if (smooth_sheet()) sheet_floor(DiskPlan{});
        if (access(input_dir.c_str(), W_OK) != 0 || SPACE_CHECK == "0") {
            room = space_ok(input_dir, 0);
        } else {
            const DiskPlan plan = disk_plan(cmd, after);
            if (smooth_sheet()) sheet_floor(plan);
            if (plan.error.empty()) {
                const std::string problem = disk_plan_problem(plan);
                if (!problem.empty()) err(problem.substr(0, problem.size() - 1));   // (out/err add the newline)
                room = problem.empty();
            } else {
                const int64_t bpv = LAMINA_PRECISION == "double" ? 8 : 4;
                const std::string g0 = GRID_SIZE.substr(0, GRID_SIZE.find(' '));
                room = space_ok(input_dir, expected_output_bytes(std::strtoll(g0.c_str(), nullptr, 10), bpv, words(FIELDS)));
            }
        }
        if (!room) {
            out("  Error processing snapshot " + cur_n + ": no room for its grids (nothing was run)");
            return false;
        }
        if (!lock_take(run_log + ".lock")) {
            out("  Error processing snapshot " + cur_n + ": refused, another run holds it (nothing was run)");
            return false;
        }
        live_lock = run_log + ".lock";
        return true;
    }

    // the settings beside an earlier run on a file of one's own (the app's, 'lamina runs grids'): they name its input
    static bool run_settings_file(const std::string& path) {
        const auto j = read_json_file(path);
        const json::value* f = j && j->is_object() ? j->as_object().if_contains("input_file") : nullptr;
        return f && f->is_string() && !f->as_string().empty();
    }
    // supersede_snapshot: '<inode> <name>' of each file '<root>.*' an earlier run left (not its logs, another GUI state
    // or a write in progress), in the shell's glob order
    static std::string supersede_snapshot(const std::string& root) {
        const size_t k = root.rfind('/');
        const std::string dir = k == std::string::npos ? "." : (k == 0 ? "/" : root.substr(0, k));
        const std::string base = k == std::string::npos ? root : root.substr(k + 1);
        std::vector<std::string> names = runlog::set_files(dir, base);
        std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
            return std::strcoll(a.c_str(), b.c_str()) < 0;
        });
        static const std::regex part_n(".*\\.part\\.[0-9].*");
        std::string list;
        for (const auto& n : names) {
            const std::string f = (k == std::string::npos ? n : root.substr(0, k + 1) + n);
            struct stat st {}, lst {};
            if (stat(f.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            if (lstat(f.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) continue;
            const std::string suf = n.substr(base.size());
            if (suf == ".runlog" || suf.rfind(".runlog.", 0) == 0 || (suf == ".gui.json" && !run_settings_file(f)) ||
                std::regex_match(suf, part_n))
                continue;
            list += std::to_string((unsigned long long)st.st_ino) + " " + n + "\n";
        }
        return list;
    }
    // sup_record: before a run, what an earlier one left, the start marker and a copy of the old run log
    void sup_record(const std::string& root, const std::string& run_log) {
        sup_clean();
        sup_marker = temp_file("lamina-run-start");
        sup_list = supersede_snapshot(root);
        if (!sup_list.empty() && is_file(run_log)) {
            sup_oldlog = temp_file("lamina-old-runlog");
            if (!sup_oldlog.empty() && !copy_preserving(run_log, sup_oldlog)) sup_oldlog.clear();
        }
    }
    // supersede_extras: after exit 0, the recorded files this run did not write move to '<root>.superseded/<stamp>/'
    void supersede_extras(const std::string& root, const std::string& list, const std::string& marker,
                          const std::string& oldlog) const {
        if (list.empty()) return;
        const size_t k = root.rfind('/');
        const std::string dir = k == std::string::npos ? root : root.substr(0, k);
        const std::string pfx = k == std::string::npos ? root : root.substr(k + 1);
        struct stat mst {};
        const bool have_marker = !marker.empty() && stat(marker.c_str(), &mst) == 0;
        std::string dest;
        int moved = 0;
        std::istringstream in(list);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const size_t sp = line.find(' ');
            const std::string ino = line.substr(0, sp), n = line.substr(sp + 1), f = dir + "/" + n;
            struct stat st {};
            if (stat(f.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            if (std::to_string((unsigned long long)st.st_ino) != ino) continue;
            if (have_marker) {
                const timespec a = mtime_of(st), b = mtime_of(mst);
                if (a.tv_sec > b.tv_sec || (a.tv_sec == b.tv_sec && a.tv_nsec > b.tv_nsec)) continue;
            }
            if (dest.empty()) {
                time_t t = have_marker ? mtime_of(mst).tv_sec : std::time(nullptr);
                char stamp[64];
                std::strftime(stamp, sizeof stamp, "%Y-%m-%d_%H%M%S", std::localtime(&t));
                dest = root + ".superseded/" + stamp;
                struct stat dst {};
                if (stat(dest.c_str(), &dst) == 0) dest += "-" + pid_text();
                std::error_code ec;
                std::filesystem::create_directories(dest, ec);
                if (!is_dir(dest)) {
                    err("  Warning: cannot create '" + dest +
                        "': an earlier run's files stay beside the new grids");
                    return;
                }
            }
            const std::string to = dest + "/" + n;
            struct stat tst {};
            if (lstat(to.c_str(), &tst) == 0 || lamina_rename(f.c_str(), to.c_str()) != 0 || stat(f.c_str(), &tst) == 0) {
                err("  Warning: could not move '" + n + "' into " + dest + " (left in place)");
                continue;
            }
            out("  Superseded: " + n);
            moved++;
        }
        struct stat tst {};
        if (moved > 0 && !oldlog.empty() && is_file(oldlog) && lstat((dest + "/" + pfx + ".runlog").c_str(), &tst) != 0)
            copy_preserving(oldlog, dest + "/" + pfx + ".runlog");
        if (moved > 0)
            out("  " + std::to_string(moved) + " file(s) of an earlier run moved to " + dest);
        if (!dest.empty() && moved == 0) {
            ::rmdir(dest.c_str());
            ::rmdir((root + ".superseded").c_str());
        }
    }
    // supersede_earlier: a run of the program itself recorded nothing before it, so of the files a run or a step after it
    // makes, those that this one did not write and that are older than all it wrote are an earlier run's
    void supersede_earlier(const std::string& root) const {
        const std::string log = read_file(root + ".runlog"), name = root.substr(root.rfind('/') + 1);
        size_t a = log.rfind("   files written ");
        if (a == std::string::npos) return;
        const std::string line = log.substr(a, log.find('\n', a) - a);
        a = line.rfind(name + ".");
        if (a == std::string::npos) return;
        std::set<std::string> written;                     // ('<root>.a_den, .a_vel')
        for (auto w : words(line.substr(a + name.size()))) {
            if (w.back() == ',') w.pop_back();
            written.insert(w);
        }
        auto age = [&](const std::string& sfx) -> std::optional<std::pair<int64_t, int64_t>> {
            struct stat st {};
            if (stat((root + sfx).c_str(), &st) != 0) return std::nullopt;
            const timespec t = mtime_of(st);
            return std::make_pair(int64_t(t.tv_sec), int64_t(t.tv_nsec));
        };
        std::optional<std::pair<int64_t, int64_t>> first;
        for (const auto& w : written)
            if (const auto t = age(w); t && (!first || *t < *first)) first = t;
        if (!first) return;
        auto made = [](const std::string& sfx) {
            if (sfx == ".manifest.json") return true;
            for (const char* p : {".pts_", ".a_stream_", ".voids_"})
                if (sfx.rfind(p, 0) == 0) return true;
            for (const auto& r : fieldtable::kRows)
                if (sfx == std::string(".") + r.suffix || sfx == std::string(".a_") + r.suffix) return true;
            return false;
        };
        std::string earlier;
        std::istringstream in(supersede_snapshot(root));
        for (std::string l; std::getline(in, l);) {
            const std::string sfx = l.substr(l.find(' ') + 1 + name.size());
            if (made(sfx) && !written.count(sfx) && age(sfx) < first) earlier += l + "\n";
        }
        supersede_extras(root, earlier, "", "");
    }
    // record_run: after a run that exited 0, the "run" section of '<prefix>.manifest.json' (its files as
    // the run left them, checked against the binary's own list); quiet when the binary lists none (an older build)
    void record_run_after(const std::vector<std::string>& cmd) const {
        std::string why;
        if (record_run(cmd, why) == RunRecord::mismatch)
            out("  WARNING: the run's record was not written to its manifest: " + why);
    }
    // run_finish: the log's final name, the earlier run's leftovers moved aside on exit 0, the lock released
    void run_finish(int rc, const std::string& root) {
        runlog::finish_runlog(live_log, rc);
        live_log.clear();
        if (rc == 0) supersede_extras(root, sup_list, sup_marker, sup_oldlog);
        sup_clean();
        lock_release(live_lock);
        live_lock.clear();
    }
    // ' run_b=... meanfield_b=...': the bytes the run and each after-step would write (disk_plan.h), every step planned
    // whether it is switched on or not; '' without a plan
    std::string planned_bytes(std::vector<std::string> cmd, bool ps) const {
        for (const auto& a : report_args()) cmd.erase(std::remove(cmd.begin(), cmd.end(), a), cmd.end());
        AfterSteps after;
        if (ps) after.meanfield = mean_field_wanted(words(FIELDS));
        after.meanfield_extra = MEAN_FIELD_EXTRA;
        after.tng_fields = tng_fields_of(TNG_FIELDS);
        after.coarse = ps && integer_ge(GRID_SIZE, 512);
        after.bricks = after.bricks_all = integer_ge(GRID_SIZE, 512);
        after.tessellation = true;
        after.tables = explore::needs::tables_of("all");
        after.tessellation_dir = env("TESSELLATION_FOLDER").empty() ? env("TESSELLATION_CACHE") : env("TESSELLATION_FOLDER");
        const DiskPlan plan = disk_plan(cmd, after);
        if (!plan.error.empty()) return "";
        std::map<std::string, int64_t> sum{{"run", 0}, {"meanfield", 0}, {"meanfield-extra", 0}, {"meanfield-stage", 0},
                                           {"coarse", 0}, {"bricks", 0}, {"bricks-extra", 0}, {"tessellation", 0}};
        for (const auto& f : plan.files) sum[f.step] += f.bytes;
        std::string text;
        for (const auto& [step, bytes] : sum) {
            std::string key = step;
            std::replace(key.begin(), key.end(), '-', '_');
            text += " " + key + "_b=" + std::to_string(bytes);
        }
        for (const auto& f : plan.files)
            if (f.memory > 0) text += " " + f.step + "_memory=" + std::to_string(int64_t(f.memory));
        return text;
    }
    // auto_tune_report_line: the report's line from the temp log (removed); false when there is none
    bool report_line(const std::string& log, int rc, const std::vector<std::string>& cmd, bool ps) const {
        std::istringstream in(read_file(log));
        std::remove(log.c_str());
        std::string line, report;
        while (std::getline(in, line))
            if (line.rfind("AUTO-TUNE-REPORT", 0) == 0) {
                report = line;
                break;
            }
        if (rc == 0 && !report.empty()) {
            const std::string rest = report.rfind("AUTO-TUNE-REPORT ", 0) == 0 ? report.substr(17) : report;
            out("  AUTO-TUNE-REPORT snap=" + cur_n + " " + rest + (AUTO_TUNE_REPORT == "plan" ? planned_bytes(cmd, ps) : ""));
            return true;
        }
        out("  Error: no auto-tune report for snapshot " + cur_n + " (exit " + std::to_string(rc) + ")");
        return false;
    }
    std::string report_temp() const {  // mktemp -t lamina-auto-tune-report.XXXXXX
        return temp_file("lamina-auto-tune-report");
    }
    // mean_field_extra_check: MEAN_FIELD_EXTRA's words are lamina meanfield --extra options, or 'all'
    // stream_twins_check: PS_STREAM_TWINS's words are twins, or 'all' or 'none' alone
    void stream_twins_check() const {
        std::string spaced = PS_STREAM_TWINS;
        std::replace(spaced.begin(), spaced.end(), ',', ' ');
        const auto w = words(spaced);
        if (w.empty()) {
            err("Error: PS_STREAM_TWINS is empty (divergence, gradient, shear, vorticity, all or none)");
            throw Stop{2};
        }
        for (const auto& t : w) {
            if (t != "divergence" && t != "gradient" && t != "shear" && t != "vorticity" && t != "all" && t != "none") {
                err("Error: unknown PS_STREAM_TWINS '" + t + "' (divergence, gradient, shear, vorticity, or all or none)");
                throw Stop{2};
            }
            if ((t == "all" || t == "none") && w.size() > 1) {
                err("Error: PS_STREAM_TWINS '" + t + "' stands alone (got '" + PS_STREAM_TWINS + "')");
                throw Stop{2};
            }
        }
    }

    // density_weighted_check: PS_DENSITY_WEIGHTED's words are the density-weighted fields, or 'all' or 'none' alone
    void density_weighted_check() const {
        std::string spaced = PS_DENSITY_WEIGHTED;
        std::replace(spaced.begin(), spaced.end(), ',', ' ');
        const auto w = words(spaced);
        if (w.empty()) {
            err("Error: PS_DENSITY_WEIGHTED is empty (velocity, divergence, shear, vorticity, all or none)");
            throw Stop{2};
        }
        for (const auto& t : w) {
            if (t != "velocity" && t != "divergence" && t != "shear" && t != "vorticity" && t != "all" && t != "none") {
                err("Error: unknown PS_DENSITY_WEIGHTED '" + t + "' (velocity, divergence, shear, vorticity, or all or none)");
                throw Stop{2};
            }
            if ((t == "all" || t == "none") && w.size() > 1) {
                err("Error: PS_DENSITY_WEIGHTED '" + t + "' stands alone (got '" + PS_DENSITY_WEIGHTED + "')");
                throw Stop{2};
            }
        }
    }
    // density_weighted_resolve (PS-DTFE, after FIELDS and exact_extras_resolve): PS_DENSITY_WEIGHTED's fields, the
    // density-weighted velocity sum_s rho_s v_s / sum_s rho_s (Hahn, Angulo & Abel 2015) and its derivatives, join FIELDS
    // as 'velocityRho_a' ... with '--exact-extras-cpu-only': the program makes them where its exact CPU deposit runs
    // and leaves them out with a note where it cannot (a GPU deposit, the sampled one, the derivatives without the face
    // sums). A FIELDS that names one itself is the caller's: it stays as given. No other step makes them, so a snapshot
    // recorded without them is run again when they are asked for (FORCE is not needed).
    void density_weighted_resolve() {
        density_weighted_added.clear();
        std::string spaced = PS_DENSITY_WEIGHTED;
        std::replace(spaced.begin(), spaced.end(), ',', ' ');
        const auto w = words(spaced);
        if (w.empty() || (w.size() == 1 && w[0] == "none")) return;
        const std::string padded = " " + FIELDS + " ";
        for (const char* own : {"velocityRho_a", "divergenceRho_a", "shearRho_a", "vorticityRho_a"})
            if (padded.find(std::string(" ") + own + " ") != std::string::npos) return;
        const bool all = w.size() == 1 && w[0] == "all";
        for (const auto& [name, word] : {std::pair<const char*, const char*>{"velocity", "velocityRho_a"},
                                         {"divergence", "divergenceRho_a"}, {"shear", "shearRho_a"},
                                         {"vorticity", "vorticityRho_a"}})
            if (all || std::find(w.begin(), w.end(), name) != w.end()) density_weighted_added.push_back(word);
        if (density_weighted_added.empty()) return;
        FIELDS += " " + join_words(density_weighted_added);
        exact_extras_args = {"--exact-extras-cpu-only"};
    }

    // stream_twins_args
    std::vector<std::string> stream_twins_args() const {
        std::string spaced = PS_STREAM_TWINS;
        std::replace(spaced.begin(), spaced.end(), ',', ' ');
        const auto w = words(spaced);
        if (PS_STREAM_AVERAGE == "0" || (w.size() == 1 && w[0] == "none")) return {"--ps-no-stream-average"};
        if (w.size() == 1 && w[0] == "all") return {};
        std::vector<std::string> out{"--ps-stream-twins"};
        out.insert(out.end(), w.begin(), w.end());
        return out;
    }

    void mean_field_extra_check() const {
        try {
            (void)extra_fields_of(MEAN_FIELD_EXTRA);
        } catch (const std::exception&) {
            std::string names;
            for (const auto& [opt, _] : extra_options()) names += (names.empty() ? "" : ", ") + opt;
            std::string spaced = MEAN_FIELD_EXTRA;
            std::replace(spaced.begin(), spaced.end(), ',', ' ');
            for (const auto& w : words(spaced)) {
                bool ok = w == "all";
                for (const auto& [opt, _] : extra_options()) ok = ok || w == opt;
                if (!ok) {
                    err("Error: unknown MEAN_FIELD_EXTRA '" + w + "' (one of " + names + ", or all)");
                    throw Stop{2};
                }
            }
        }
    }
    // tng_fields_check: TNG_FIELDS's words are fields of lamina tng-fields, or 'all'
    void tng_fields_check() const {
        try {
            (void)tng_fields_of(TNG_FIELDS);
        } catch (const std::exception& e) {
            err(std::string("Error: TNG_FIELDS: ") + e.what());
            throw Stop{2};
        }
    }
    // explore_tables_check: EXPLORE_TABLES's words are tables of 'lamina explore tables', or 'all'
    void explore_tables_check() const {
        try {
            (void)explore::needs::tables_of(EXPLORE_TABLES);
        } catch (const std::exception& e) {
            err(std::string("Error: EXPLORE_TABLES: ") + e.what());
            throw Stop{2};
        }
    }
    // exact_extras_resolve (both drivers, after FIELDS): the MEAN_FIELD_EXTRA fields the run can deposit exactly itself,
    // 'momentum_a' and 'densityGradient_a', join FIELDS with '--exact-extras-cpu-only': the program makes them where its
    // exact CPU deposit runs and leaves them out (a note) where the deposit runs on the GPU or cannot make them (sampled;
    // PS-DTFE's density gradient without the face sums); the mean-field step then makes only what the run left out. A
    // FIELDS that names either itself is the caller's: it stays as given (strict, no flag). A snapshot whose manifest
    // records the same run without them stays up to date (up_to_date): the mean-field step makes them from its grids.
    void exact_extras_resolve() {
        exact_extras_args.clear();
        exact_extras_added.clear();
        if (MEAN_FIELD_EXTRA.empty()) return;
        if (smooth_sheet()) return;  // (its deposit writes neither: lamina meanfield does)
        std::vector<std::string> asked;
        try {
            asked = extra_fields_of(MEAN_FIELD_EXTRA);
        } catch (const std::exception&) {
            return;  // (mean_field_extra_check refused it already)
        }
        const std::string padded = " " + FIELDS + " ";
        if (padded.find(" momentum_a ") != std::string::npos || padded.find(" densityGradient_a ") != std::string::npos)
            return;
        for (const auto& [name, word] : {std::pair<const char*, const char*>{"momentum", "momentum_a"},
                                         {"density_gradient", "densityGradient_a"}})
            if (std::find(asked.begin(), asked.end(), name) != asked.end()) exact_extras_added.push_back(word);
        if (exact_extras_added.empty()) return;
        FIELDS += " " + join_words(exact_extras_added);
        exact_extras_args = {"--exact-extras-cpu-only"};
    }
    // the after-steps a good run takes (the disk preflight counts their files): PS-DTFE's mean-field grids
    // (MEAN_FIELD_GRIDS, MEAN_FIELD_EXTRA) and coarse copies (COARSE_GRIDS, a grid of 512 and up); standard DTFE's
    // optional mean-field fields; TNG's own fields (TNG_FIELDS). None without ./lamina (the steps then only say so).
    AfterSteps ps_after_steps() const {
        AfterSteps a;
        if (!is_exec(repo + "/lamina")) return a;
        if (MEAN_FIELD_GRIDS == "1") a.meanfield = mean_field_wanted(words(FIELDS));
        a.meanfield_extra = MEAN_FIELD_EXTRA;
        a.tng_fields = tng_fields_of(TNG_FIELDS);
        a.coarse = COARSE_GRIDS == "1" && integer_ge(GRID_SIZE, 512);
        return a;
    }
    AfterSteps dtfe_after_steps() const {
        AfterSteps a;
        if (!is_exec(repo + "/lamina")) return a;
        a.meanfield_extra = MEAN_FIELD_EXTRA;
        a.tng_fields = tng_fields_of(TNG_FIELDS);
        return a;
    }
    // mean_field_grids (both drivers): after a run, './lamina meanfield <root>' for the velocity derivatives FIELDS
    // names when 'derivatives' (MEAN_FIELD_GRIDS, PS-DTFE) and the optional fields MEAN_FIELD_EXTRA names
    void mean_field_grids(const std::string& root, bool derivatives) const {
        const std::vector<std::string> wanted = derivatives ? mean_field_wanted(words(FIELDS)) : std::vector<std::string>{};
        if (wanted.empty() && MEAN_FIELD_EXTRA.empty()) return;
        std::vector<std::string> a{root};
        if (!MEAN_FIELD_EXTRA.empty()) a.insert(a.end(), {"--extra", MEAN_FIELD_EXTRA});
        if (wanted.empty()) a.push_back("--no-defaults");
        else if (wanted.size() < mean_field_defaults().size()) a.insert(a.end(), {"--fields", join_words(wanted)});
        const std::string lam = repo + "/lamina";
        if (!is_exec(lam)) {
            out("  Note: no mean-field grids: lamina is not built");
            return;
        }
        std::vector<std::string> cmd{lam, "meanfield"};
        cmd.insert(cmd.end(), a.begin(), a.end());
        if (wait_beside(spawn(cmd, -1), -1) != 0 && !g_stop) out("  WARNING: the mean-field grids were not written");
    }
    // tng_command: './lamina tng-fields <root>' for the fields that TNG_FIELDS names ({}: none). All of them: those whose
    // columns are there; a -Dark simulation is not asked for gas, which would keep it from the others
    std::vector<std::string> tng_command(const std::string& root) const {
        const std::vector<std::string> asked = tng_fields_of(TNG_FIELDS);
        if (asked.empty()) return {};
        std::vector<std::string> cmd{repo + "/lamina", "tng-fields", root};
        if (asked.size() == tng_fields().size()) return cmd;
        const std::string sim = std::filesystem::path(dir_name(dir_name(root))).filename().generic_string();
        std::string named;
        bool gas = false;
        for (const TngField& f : tng_fields()) {
            if (std::find(asked.begin(), asked.end(), f.name) == asked.end()) continue;
            if (f.type == 0 && ends_with(sim, "-Dark")) gas = true;
            else named += (named.empty() ? "" : ",") + std::string(f.name);
        }
        if (gas) out("  Note: " + sim + " has no gas");
        if (named.empty()) return {};
        cmd.insert(cmd.end(), {"--fields", named});
        return cmd;
    }
    // tng_grids (both drivers): TNG's own fields after a run, from the columns beside the snapshot
    void tng_grids(const std::string& root) const {
        const std::vector<std::string> cmd = tng_command(root);
        if (cmd.empty() || g_stop) return;
        if (!is_exec(cmd[0])) {
            out("  Note: none of TNG's own fields: lamina is not built");
            return;
        }
        if (wait_beside(spawn(cmd, -1), -1) != 0 && !g_stop) out("  WARNING: not all of TNG's own fields were written (see the log)");
    }
    // void_catalogue: './lamina voids <root>' after a run that wrote the density
    // It is computing for the most part and the copies are reading and writing, so it goes beside them: it starts here ('copying':
    // they are still to be made, which slows it down: its time says nothing of other searches) ...
    struct VoidSearch {
        pid_t pid = -1;
        int from = -1;                  // its output
        bool wanted = false;
    };
    VoidSearch void_catalogue_begin(const std::string& root, bool copying) const {
        VoidSearch v;
        v.wanted = VOIDS == "1" && is_file(root + ".a_den") && !g_stop;
        const std::string lam = repo + "/lamina";
        if (!v.wanted || !is_exec(lam)) return v;
        int p[2];
        if (pipe(p) != 0) return v;
        fcntl(p[0], F_SETFD, FD_CLOEXEC);
        fcntl(p[1], F_SETFD, FD_CLOEXEC);
        if (copying) setenv("LAMINA_BESIDE", "1", 1);
        v.pid = spawn({lam, "voids", root}, p[1]);
        unsetenv("LAMINA_BESIDE");
        ::close(p[1]);
        v.from = p[0];
        return v;
    }
    // ... and its lines come out here, after theirs
    void void_catalogue_end(const std::string& root, const VoidSearch& v) const {
        if (!v.wanted) return;
        if (!is_exec(repo + "/lamina")) {
            out("  Note: no void catalogue: lamina is not built");
            return;
        }
        if (!g_stop) out("  Void catalogue of " + root);
        if (v.from >= 0) {
            show_indented(v.pid, v.from, "    ");
            ::close(v.from);
        }
        if (wait_beside(v.pid, -1) != 0 && !g_stop) out("  WARNING: the void catalogue was not written");
    }
    // tables_command: './lamina explore tables': what Explore's presets read besides the grids, those that EXPLORE_TABLES
    // names ({}: none), where they look for it. The void fates ('fates') follow the voids through all of a run's
    // snapshots, so they are made once those are done; the rest after each
    std::vector<std::string> tables_command(const std::vector<std::string>& roots, bool fates) const {
        std::vector<std::string> make;
        for (const std::string& t : explore::needs::tables_of(EXPLORE_TABLES))
            if ((t == explore::needs::kFates) == fates) make.push_back(t);
        if (make.empty() || roots.empty()) return {};
        std::vector<std::string> cmd{repo + "/lamina", "explore", "tables"};
        cmd.insert(cmd.end(), roots.begin(), roots.end());
        cmd.insert(cmd.end(), {"--root", data_root(), "--make", join_words(make)});
        if (is_file(PS_LAGRANGIAN_INPUT)) cmd.insert(cmd.end(), {"--ics", PS_LAGRANGIAN_INPUT});
        return cmd;
    }
    // explore_tables (both drivers): none of them stops the run
    void explore_tables(const std::vector<std::string>& roots, bool fates = false) const {
        const std::vector<std::string> cmd = tables_command(roots, fates);
        if (cmd.empty()) return;
        if (!is_exec(cmd[0])) {
            out("  Note: no tables for Explore: lamina is not built");
            return;
        }
        if (fates && roots.size() > 1) out("Void fates over " + std::to_string(roots.size()) + " snapshots...");
        if (wait_rc(spawn(cmd, -1)) != 0 && !g_stop) out("  WARNING: not all tables for Explore were made (see above)");
        if (fates) out("");
    }
    // keep_tessellation (both drivers; Luuk's choice 16 Dec): after a run, the tessellation Explore's zoom
    // and point values load, built where the app looks for it, in TESSELLATION_FOLDER or in the run's own TESSELLATION_CACHE
    // ('./lamina explore keep-tessellation': not when it is there already or would leave less than kKeepFreeBytes of its disk), so the app never waits for it
    void keep_tessellation(const std::string& root) const {
        if (KEEP_TESSELLATION != "1") return;
        const std::string lam = repo + "/lamina";
        if (!is_exec(lam)) {
            out("  Note: the tessellation is not kept: lamina is not built");
            return;
        }
        std::vector<std::string> cmd{lam, "explore", "keep-tessellation", root, "--root", data_root()};
        const std::string& chosen = TESSELLATION_FOLDER.empty() ? TESSELLATION_CACHE : TESSELLATION_FOLDER;
        if (!chosen.empty()) cmd.insert(cmd.end(), {"--cache", chosen});
        if (run_piped(cmd, "") != 0) out("  WARNING: the tessellation was not kept");
    }
    std::string data_root() const {
        const char* dr = std::getenv("LAMINA_DATA_ROOT");
        return dr && *dr ? std::string(dr) : std::filesystem::path(DATA_DIR).parent_path().generic_string();
    }
    // keep_flat_args: a PS-DTFE run whose tessellation is to be kept (KEEP_TESSELLATION) keeps it itself, each partition as a
    // compact copy ('--flat-mesh') in TESSELLATION_FOLDER or where the app looks, so the keep step after it only finds it there and nothing is
    // tessellated twice. {} (the keep step then does it as it always could) where one is ready, in a folder of the user's
    // own (TESSELLATION_CACHE), with a padding the app's server does not use, with a SCALAR_DATASET (part of a cache file's
    // identity, and that server reads none: it would tessellate again), or where the grids, the steps after them, the
    // fast-read copies and the tessellation would leave less than kKeepFreeBytes of that disk. cmd: the run's command without it.
    // A memory check has these options too: they take memory, and the run goes in partitions with them
    std::vector<std::string> keep_flat_args(const std::string& input_dir, const std::string& input_file,
                                            const std::string& lagrangian, std::vector<std::string> cmd) const {
        if (smooth_sheet() || KEEP_TESSELLATION != "1" || !TESSELLATION_CACHE.empty() || LAMINA_PRECISION != "single" ||
            !SCALAR_DATASET.empty() || !(PS_LAGRANGIAN_PADDING.empty() || PS_LAGRANGIAN_PADDING == "8") ||
            env("LAMINA_FLAT_MESH") == "0" || !is_exec(repo + "/lamina"))
            return {};
        const std::string cache = TESSELLATION_FOLDER.empty() ? lamina::explore::default_cache_dir(input_dir) : TESSELLATION_FOLDER;
        if (cache.find("Mobile Documents") != std::string::npos || cache.find("com~apple~CloudDocs") != std::string::npos) return {};
        TessRun run;
        run.snapshot = input_file, run.lagrangian = lagrangian;
        const std::string kept = explore::kept_cache_dir(run, input_dir, {TESSELLATION_FOLDER, SCRATCH_DIR}, explore::ic_search_roots(data_root()));
        if (tessellation_state(kept, input_file, lagrangian, true).ready) return {};
        const auto cost = server_cost(input_file);
        for (const auto& a : report_args()) cmd.erase(std::remove(cmd.begin(), cmd.end(), a), cmd.end());
        const DiskPlan plan = disk_plan(cmd, ps_after_steps());
        if (!cost || !plan.error.empty()) return {};
        double need = cost->flat_gb * gb::kDisk;
        const std::string at = nearest_folder(cache);
        struct stat here {}, there {};
        if (stat(at.c_str(), &here) != 0) return {};
        for (const auto& n : plan.needs())
            if (stat(n.dir.c_str(), &there) == 0 && there.st_dev == here.st_dev) need += double(n.bytes);
        if (BRICK_GRIDS != "0" && integer_ge(GRID_SIZE, 512))
            for (const auto& f : plan.files) {
                const auto dot = f.path.rfind('.');
                const std::string sfx = dot == std::string::npos ? "" : f.path.substr(dot);
                if (BRICK_GRIDS == "all" || ((sfx == ".a_den" || sfx == ".a_vel" || sfx == ".den" || sfx == ".vel") && f.step == "run"))
                    need += double(f.bytes);
            }
        if (disk_free_bytes(at) - need < keep_free_bytes(at)) return {};
        return {"--tessellation-cache", cache, "--flat-mesh"};
    }
    // sheet_folder: where a smooth-sheet run keeps its sheet, so that Explore's zoom cuts it again instead of making
    // it: with KEEP_TESSELLATION, in TESSELLATION_FOLDER or Explore's own folder beside the grids (explore_zoom.cc,
    // default_cache_dir); TESSELLATION_CACHE names one that is used either way
    std::string sheet_folder(const std::string& input_dir) const {
        const bool keep = smooth_sheet() && KEEP_TESSELLATION == "1";
        if (keep && !TESSELLATION_FOLDER.empty()) return TESSELLATION_FOLDER;
        if (!TESSELLATION_CACHE.empty()) return TESSELLATION_CACHE;
        return keep ? explore::default_cache_dir(input_dir) : "";
    }
    // sheet_floor: the sheet is not kept where it would leave too little of its disk free, as keep_tessellation.
    // PS-DTFE writes it before the grids, so what the plan has still to come counts too (the caller's own value stays)
    void sheet_floor(const DiskPlan& plan) const {
        if (sheet_floor_given) return;
        const std::string folder = sheet_folder(DATA_DIR + "/snapdir_" + cur_n);
        if (folder.empty()) return;
        const std::string on = nearest_folder(folder);
        double floor = keep_free_bytes(on) / 1e9;
        struct stat at {}, st {};
        if (stat(on.c_str(), &at) == 0)
            for (const auto& need : plan.needs())
                if (stat(need.dir.c_str(), &st) == 0 && st.st_dev == at.st_dev) floor += double(need.bytes) / 1e9;
        char b[32];
        std::snprintf(b, sizeof b, "%.3f", floor);
        setenv("LAMINA_LATTICE_CACHE_MIN_GB", b, 1);
    }
    bool sheet_floor_given = std::getenv("LAMINA_LATTICE_CACHE_MIN_GB") != nullptr;
    // sheet_kept: says so where the sheet is not there after the run
    void sheet_kept(const std::string& root) const {
        const std::string dir = root.substr(0, root.rfind('/')), folder = sheet_folder(dir),
                          ics = is_file(PS_LAGRANGIAN_INPUT) ? PS_LAGRANGIAN_INPUT : "";
        const double sites = PS_SMOOTH_SITES.empty() ? 2. : std::strtod(PS_SMOOTH_SITES.c_str(), nullptr);
        if (!lattice_cached(folder, dir + "/combined_" + cur_n + ".hdf5", ics, false, sites, PS_STARTS_AS_GIVEN == "1"))
            out("  Note: the smooth sheet is not kept in " + folder + ": Explore's first exact zoom solves for it again");
    }
    // smooth_sheet_check: PS_ELEMENTS and PS_SMOOTH_SITES, and what the smooth sheet does not go with (PS-DTFE refuses
    // the rest itself; here the knobs that a batch would otherwise start snapshot after snapshot with)
    bool smooth_sheet() const { return PS_ELEMENTS == "smooth"; }
    void smooth_sheet_check() {
        auto refuse = [&](const std::string& s) {
            err("Error: " + s);
            throw Stop{2};
        };
        if (PS_ELEMENTS != "delaunay" && !smooth_sheet())
            refuse("PS_ELEMENTS must be 'delaunay' or 'smooth' (got '" + PS_ELEMENTS + "').");
        if (!smooth_sheet()) {
            if (!PS_SMOOTH_SITES.empty()) refuse("PS_SMOOTH_SITES goes with PS_ELEMENTS=smooth.");
            if (PS_STARTS_AS_GIVEN == "1") refuse("PS_STARTS_AS_GIVEN goes with PS_ELEMENTS=smooth.");
            return;
        }
        if (LAMINA_EXACT_AVERAGE != "1")
            refuse("PS_ELEMENTS=smooth needs the exact deposit (the default): " + average_src + " asks for the sampled one.");
        const std::pair<bool, const char*> no[] = {{!SAMPLE_POINTS.empty(), "SAMPLE_POINTS"},
                                                   {!PARTITION.empty(), "PARTITION"},
                                                   {PS_CAUSTIC_CUSPS == "1", "PS_CAUSTIC_CUSPS=1"},
                                                   {FACE_GRADIENT == "1", "FACE_GRADIENT=1"},
                                                   {!env("SCALAR_DATASET").empty(), "SCALAR_DATASET"},
                                                   {PS_DENSITY_WEIGHTED != "none", "PS_DENSITY_WEIGHTED"}};
        for (const auto& [on, name] : no)
            if (on) refuse(std::string("PS_ELEMENTS=smooth does not take ") + name + ".");
    }
    // brick_grids_check: BRICK_GRIDS is a switch (src/env_knobs.h's words) or 'all'
    void brick_grids_check() {
        if (ascii::lower(BRICK_GRIDS) == "all") BRICK_GRIDS = "all";
        else knob_bool(BRICK_GRIDS);
    }
    // fast_read_copies (both drivers; Luuk 17 Dec): after a run of 512^3 or more, './lamina bricks <root>': the density
    // and velocity grids as 32^3 bricks, from which Explore reads any x, y or z plane in a fraction of a second
    // (BRICK_GRIDS=all: every grid; 0: none). Not where they would leave less than kKeepFreeBytes of their disk (the step
    // says so and the run goes on), so the disk preflight does not count them.
    void fast_read_copies(const std::string& root, pid_t beside = -1) const {
        if (BRICK_GRIDS == "0" || !integer_ge(GRID_SIZE, 512) || g_stop) return;
        const std::string lam = repo + "/lamina";
        if (!is_exec(lam)) {
            out("  Note: no fast-read copies: lamina is not built");
            return;
        }
        std::vector<std::string> cmd{lam, "bricks", root, "--keep-free-gb", keep_free_gb()};
        if (BRICK_GRIDS == "all") cmd.push_back("--all");
        if (wait_beside(spawn(cmd, -1), beside) != 0 && !g_stop)
            out("  WARNING: the fast-read copies were not written");
    }
    // copies_args (both drivers): the run makes the coarse copies (PS-DTFE) and the fast-read copies with its grids, so that no step has
    // to read them again; the steps after it then enter these in the manifest, and make those of the grids that they write themselves.
    // {} for a grid without copies and for a program that does not know the options. They change no grid: the run's record is
    // without them.
    std::vector<std::string> copies_args(std::vector<std::string> cmd, bool coarse) const {
        if (!integer_ge(GRID_SIZE, 512) || !is_exec(repo + "/lamina")) return {};
        const std::vector<std::string> args = jobs::copies_args(coarse && COARSE_GRIDS == "1", BRICK_GRIDS);
        if (args.empty()) return {};
        for (const auto& a : report_args()) cmd.erase(std::remove(cmd.begin(), cmd.end(), a), cmd.end());
        return disk_plan(joined(cmd, args), AfterSteps{}).error.empty() ? args : std::vector<std::string>{};
    }
    // the steps after a good PS-DTFE run, in order: the mean-field grids (MEAN_FIELD_GRIDS, MEAN_FIELD_EXTRA), TNG's own
    // fields (TNG_FIELDS), the coarse copies Explore previews (COARSE_GRIDS, a grid of 512 and up), the fast-read copies
    // (BRICK_GRIDS, 512 and up), the void catalogue, the tables of Explore's presets (EXPLORE_TABLES) and the kept
    // tessellation. Each makes only what is not up to date, so
    // they also run after a snapshot that was up to date ('timed': after a run, so all of them are made: run_times.h keeps
    // their time). A stop (g_stop) ends them where they are.
    void ps_after(const std::string& root, bool timed = false) const {
        const auto t0 = std::chrono::steady_clock::now();
        const Missing own = copies_missing(root, true);
        mean_field_grids(root, MEAN_FIELD_GRIDS == "1");
        tng_grids(root);
        const Missing left = copies_missing(root, true);
        const std::string steps = "ps: " + steps_text(MEAN_FIELD_GRIDS == "1", own, left);
        const VoidSearch voids = void_catalogue_begin(root, left.coarse || left.bricks);
        if (COARSE_GRIDS == "1" && integer_ge(GRID_SIZE, 512) && !g_stop) {
            const std::string lam = repo + "/lamina";
            if (is_exec(lam)) {
                if (wait_beside(spawn({lam, "coarse", root}, -1), voids.pid) != 0 && !g_stop)
                    out("  WARNING: the coarse copies were not written");
            } else {
                out("  Note: no coarse copies: lamina is not built");
            }
        }
        fast_read_copies(root, voids.pid);
        void_catalogue_end(root, voids);
        if (!g_stop) explore_tables({root});
        if (g_stop) return;
        if (timed) keep_time(steps, t0);
        if (!smooth_sheet()) keep_tessellation(root);
        else if (KEEP_TESSELLATION == "1") sheet_kept(root);
    }
    // The copies of the grids there are now that the steps after a run have still to make: a run makes those of its own grids with them
    // (copies_args), the mean-field grids and TNG's fields come after it
    struct Missing {
        bool coarse = false, bricks = false;
    };
    Missing copies_missing(const std::string& root, bool coarse) const {
        Missing m;
        if (!integer_ge(GRID_SIZE, 512)) return m;
        m.coarse = coarse && COARSE_GRIDS == "1" && coarse_copies_missing(root);
        m.bricks = BRICK_GRIDS != "0" && bricks_missing(root, BRICK_GRIDS == "all" ? brick_all_suffixes(root) : brick_default_suffixes(),
                                                        std::atof(keep_free_gb().c_str()) * 1e9);
        return m;
    }
    // ('own': those missing after the run; 'left': after the grids that came then)
    std::string steps_text(bool mean_field, const Missing& own, const Missing& left) const {
        return times::steps_after(mean_field, MEAN_FIELD_EXTRA, !left.coarse ? "0" : own.coarse ? "1" : "rest",
                                  !left.bricks ? "0" : own.bricks ? BRICK_GRIDS : "rest", VOIDS == "1", TNG_FIELDS,
                                  explore::needs::without(EXPLORE_TABLES, explore::needs::kFates));
    }
    void keep_time(const std::string& steps, std::chrono::steady_clock::time_point t0) const {
        times::Timing t;
        t.kind = "after grids", t.like = steps, t.what = std::filesystem::path(DATA_DIR).filename().generic_string(), t.engine = "CPU";
        t.cells = std::pow(std::atof(GRID_SIZE.c_str()), 3);
        t.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), t.peak_gb = times::own_peak_gb(true);
        times::record(t);
    }
    // the same after a good standard DTFE run: its optional mean-field fields, TNG's own fields, the fast-read copies, the
    // void catalogue, the tables of Explore's presets, the tessellation
    void dtfe_after(const std::string& root, bool timed = false) const {
        const auto t0 = std::chrono::steady_clock::now();
        const Missing own = copies_missing(root, false);
        mean_field_grids(root, false);
        tng_grids(root);
        const Missing left = copies_missing(root, false);
        const std::string steps = "dtfe: " + steps_text(false, own, left);
        const VoidSearch voids = void_catalogue_begin(root, left.bricks);
        fast_read_copies(root, voids.pid);
        void_catalogue_end(root, voids);
        if (!g_stop) explore_tables({root});
        if (g_stop) return;
        if (timed) keep_time(steps, t0);
        keep_tessellation(root);
    }
    // snapshot_outcome: the wall time and the snapshot's line; true when it was processed
    bool outcome(int rc, const std::string& log) const {
        const long secs = long(std::time(nullptr) - seconds0);
        out("  Wall time: " + std::to_string(secs / 60) + " min " + std::to_string(secs % 60) + " s");
        if (rc == 0) {
            out("  Snapshot " + cur_n + " processed successfully");
            return true;
        }
        out("  Error processing snapshot " + cur_n + " (its log: " + log + ")");
        if (rc == 3)
            out("  The grids are in the rescue folder: see OUTPUT RESCUE in " + log);
        return false;
    }
    static std::vector<std::string> joined(const std::vector<std::string>& a, const std::vector<std::string>& b) {
        std::vector<std::string> r = a;
        r.insert(r.end(), b.begin(), b.end());
        return r;
    }

    // ------------------------------------------------------------------ run_ps_dtfe.sh
    int run_ps(const std::vector<std::string>& args) {
        PARTITION = env("PARTITION");
        MAX_CONCURRENT = env("MAX_CONCURRENT");
        SUBSAMPLES = env("SUBSAMPLES");
        THREADS = env("THREADS");
        SCRATCH_DIR = env("SCRATCH_DIR");
        PARTICLE_STORE = envd("PARTICLE_STORE", "auto");
        SAMPLE_POINTS = env("SAMPLE_POINTS");
        PTS_VEL_GRAD = envd("PTS_VEL_GRAD", "0");
        GPU_SHARE = envd("GPU_SHARE", "auto");
        PS_MERGE = envd("PS_MERGE", "index-order");
        LAMINA_RESUME = envd("LAMINA_RESUME", "1");
        AUTO_TUNE_REPORT = envd("AUTO_TUNE_REPORT", "0");
        PS_VERTEX_MASS = envd("PS_VERTEX_MASS", "1");
        PS_CAUSTICS = envd("PS_CAUSTICS", "1");
        PS_CAUSTIC_CUSPS = envd("PS_CAUSTIC_CUSPS", "0");
        PS_MASS_FLUX = envd("PS_MASS_FLUX", "1");
        PS_STREAM_AVERAGE = envd("PS_STREAM_AVERAGE", "1");
        PS_STREAM_TWINS = envd("PS_STREAM_TWINS", "none");
        PS_DENSITY_WEIGHTED = envd("PS_DENSITY_WEIGHTED", "none");
        MEAN_FIELD_GRIDS = envd("MEAN_FIELD_GRIDS", "1");
        MEAN_FIELD_EXTRA = env("MEAN_FIELD_EXTRA");
        TNG_FIELDS = env("TNG_FIELDS");
        EXPLORE_TABLES = env("EXPLORE_TABLES");
        COARSE_GRIDS = envd("COARSE_GRIDS", "1");
        BRICK_GRIDS = envd("BRICK_GRIDS", "1");
        VOIDS = envd("VOIDS", "1");
        KEEP_TESSELLATION = envd("KEEP_TESSELLATION", "0");
        TESSELLATION_FOLDER = env("TESSELLATION_FOLDER");
        TESSELLATION_CACHE = env("TESSELLATION_CACHE");
        caller_exact = env("LAMINA_EXACT_AVERAGE");
        LAMINA_EXACT_AVERAGE = envd("LAMINA_EXACT_AVERAGE", "1");
        FACE_GRADIENT = env("FACE_GRADIENT");
        PARALLEL_TRIANGULATION = envd("PARALLEL_TRIANGULATION", "0");
        PS_LAGRANGIAN_PADDING = env("PS_LAGRANGIAN_PADDING");
        PS_ELEMENTS = ascii::lower(envd("PS_ELEMENTS", "delaunay"));
        PS_SMOOTH_SITES = env("PS_SMOOTH_SITES");
        PS_STARTS_AS_GIVEN = envd("PS_STARTS_AS_GIVEN", "0");
        OUTPUT_PREFIX = envd("OUTPUT_PREFIX", "ps_output");
        if (smooth_sheet() && env("OUTPUT_PREFIX").empty()) OUTPUT_PREFIX = "ps_smooth";   // (beside the others)
        FORCE = envd("FORCE", "0");

        help_version(args.empty() ? "" : args[0]);

        DRY_RUN = envd("DRY_RUN", "0");
        for (std::string* k : {&DRY_RUN, &PTS_VEL_GRAD, &LAMINA_RESUME, &PS_VERTEX_MASS, &PS_CAUSTICS,
                               &PS_CAUSTIC_CUSPS, &PS_MASS_FLUX, &PS_STREAM_AVERAGE, &MEAN_FIELD_GRIDS, &COARSE_GRIDS, &VOIDS, &KEEP_TESSELLATION,
                               &LAMINA_EXACT_AVERAGE, &FACE_GRADIENT, &PARALLEL_TRIANGULATION, &PS_STARTS_AS_GIVEN, &FORCE})
            knob_bool(*k);
        auto_tune_report_check();
        mean_field_extra_check();
        tng_fields_check();
        explore_tables_check();
        stream_twins_check();
        density_weighted_check();
        brick_grids_check();
        const size_t first = options(args);
        average_resolve("deposit");
        snapshot_args(std::vector<std::string>(args.begin() + long(first), args.end()));
        if (PS_MERGE != "index-order" && PS_MERGE != "completion-order") {
            err("Error: PS_MERGE must be 'index-order' or 'completion-order' (got '" + PS_MERGE + "').");
            throw Stop{2};
        }
        smooth_sheet_check();
        if (DATA_DIR.empty()) DATA_DIR = sim_dir(SIMULATION);
        data_root_problem(DATA_DIR);
        const char* lag = std::getenv("PS_LAGRANGIAN_INPUT");  // ${VAR-default}: an empty one stays empty
        PS_LAGRANGIAN_INPUT = lag ? std::string(lag) : DATA_DIR + "/combined_ics.hdf5";
        FIELDS = envd("FIELDS", "density_a velocity_a gradient_a divergence_a shear_a vorticity_a");
        SCALAR_DATASET = env("SCALAR_DATASET");
        scalar_dataset_resolve();
        exact_extras_resolve();
        density_weighted_resolve();
        if (chdir(repo.c_str()) != 0) throw Stop{1};
        LAMINA_PRECISION = envd("LAMINA_PRECISION", "single");
        driver_binary("PS-DTFE");
        if (FACE_GRADIENT == "1" && LAMINA_EXACT_AVERAGE != "1") {
            err("Error: FACE_GRADIENT=1 needs the exact deposit (the default): " + average_src +
                " asks for the sampled one.");
            throw Stop{2};
        }
        time_wrap_resolve();
        if (!THREADS.empty()) setenv("OMP_NUM_THREADS", THREADS.c_str(), 1);
        OMP = env("OMP_NUM_THREADS");
        keep_awake();
        contract_start();

        out("Starting PS-DTFE processing...");
        out("Data folder: " + DATA_DIR);
        out("Grid size: " + GRID_SIZE + "   Partition: [" + (PARTITION.empty() ? "auto" : PARTITION) +
            "]   Fields: " + FIELDS);
        if (!SCALAR_DATASET.empty())
            out("Particle value: " + SCALAR_DATASET);
        if (LAMINA_EXACT_AVERAGE == "1")
            out("Cell averages: exact");
        else
            out("Cell averages: sampled" + (SUBSAMPLES.empty() ? "" : ", " + SUBSAMPLES + "^3 points per cell"));
        if (smooth_sheet())
            out("Cells: smooth sheet" + (PS_SMOOTH_SITES.empty() ? "" : ", " + PS_SMOOTH_SITES + " sites per spacing") +
                (PS_STARTS_AS_GIVEN == "1" ? ", starts as given" : ""));
        out("Deposit: " + device_given() + "   caustics: " + PS_CAUSTICS + "   face gradient: " +
            (FACE_GRADIENT.empty() ? "default" : FACE_GRADIENT) + "   prefix: " + OUTPUT_PREFIX);
        out("Run mode: " + run_mode_given() +
            (OMP.empty() ? "" : " (OMP_NUM_THREADS=" + OMP + ")"));
        out("");

        int planned = 0, skipped = 0, ok = 0, failed = 0, current = 0;
        std::vector<std::string> with_grids;    // the outputs whose voids are followed at the end
        for (const auto& snap : SNAPSHOTS) {
            check_stop();
            const std::string n = n_str_of(snap);
            cur_n = n;
            const std::string input_dir = DATA_DIR + "/snapdir_" + n;
            const std::string input_file = input_dir + "/combined_" + n + ".hdf5";
            const std::string root = input_dir + "/" + OUTPUT_PREFIX;
            out("Processing snapshot " + n + "...");
            if (!is_file(input_file)) {
                out("  Warning: Input file not found: " + input_file);
                out("  Skipping snapshot " + n);
                skipped++;
                continue;
            }
            std::vector<std::string> caustic, tess, exact{"--exact"}, elements, vmass, grad, ptri, sp, lagr, part, report;
            if (PS_CAUSTICS == "1") caustic = {"--ps-caustics"};
            if (PS_CAUSTICS == "1" && PS_CAUSTIC_CUSPS == "1") caustic.push_back("--ps-caustic-cusps");
            if (const std::string folder = sheet_folder(input_dir); !folder.empty()) {
                if (DRY_RUN != "1" && !reporting()) {  // (they create nothing)
                    std::error_code ec;
                    std::filesystem::create_directories(folder, ec);
                }
                tess = {"--tessellation-cache", folder};
            }
            if (LAMINA_EXACT_AVERAGE != "1") {
                exact = {"--sampled"};
                if (!SUBSAMPLES.empty()) add(exact, {"--subsamples", SUBSAMPLES});
            }
            if (smooth_sheet()) {
                elements = {"--ps-elements", "smooth"};
                if (!PS_SMOOTH_SITES.empty()) add(elements, {"--ps-smooth-sites", PS_SMOOTH_SITES});
                if (PS_STARTS_AS_GIVEN == "1") elements.push_back("--ps-starts-as-given");
            } else if (PS_VERTEX_MASS == "1") {
                vmass = {"--ps-vertex-mass"};
            }
            if (FACE_GRADIENT == "1") grad.push_back("--face-gradient");
            if (FACE_GRADIENT == "0") grad.push_back("--per-tet-gradient");
            if (PS_MASS_FLUX == "0") grad.push_back("--ps-no-mass-flux");
            add(grad, stream_twins_args());
            if (PARALLEL_TRIANGULATION == "1") ptri = {"--parallel-triangulation"};
            if (!PS_LAGRANGIAN_PADDING.empty()) add(ptri, {"--ps-lagrangian-padding", PS_LAGRANGIAN_PADDING});
            if (!SAMPLE_POINTS.empty()) sp = {"--sample-points", SAMPLE_POINTS};
            if (!SAMPLE_POINTS.empty() && PTS_VEL_GRAD == "1") sp.push_back("--pts-vel-grad");
            if (!PS_LAGRANGIAN_INPUT.empty() && is_file(PS_LAGRANGIAN_INPUT)) {
                lagr = {"--ps-lagrangian-input", PS_LAGRANGIAN_INPUT};
            } else {
                const std::string has = has_initial_coords(input_file);
                if (has == "yes") {
                    out("  Initial positions: the snapshot's own");
                } else if (has == "no") {
                    out("  Warning: snapshot " + n + " has no initial positions: no 'InitialCoordinates' in it" +
                        (PS_LAGRANGIAN_INPUT.empty() ? "" : ", and no " + PS_LAGRANGIAN_INPUT));
                    out("  Skipping snapshot " + n);
                    skipped++;
                    continue;
                } else {
                    out("  Note: cannot check the snapshot's initial positions (no h5py)");
                }
            }
            if (isatty(1)) setenv("CLICOLOR_FORCE", "1", 1);
            std::string run_log = input_dir + "/" + OUTPUT_PREFIX + ".runlog";
            if (reporting() && DRY_RUN != "1") run_log = report_temp();  // a report writes nothing beside the data
            seconds0 = std::time(nullptr);
            report = report_args();
            if (!PARTITION.empty()) {
                part.push_back("--partition");
                add(part, words(PARTITION));
            }
            if (!MAX_CONCURRENT.empty()) add(part, {"--max-concurrent", MAX_CONCURRENT});
            if (!SCRATCH_DIR.empty()) add(part, {"--scratch-dir", SCRATCH_DIR});
            if (PARTICLE_STORE != "auto" && !smooth_sheet()) add(part, {"--particle-store", PARTICLE_STORE});
            add(part, {"--ps-merge", PS_MERGE});
            add(part, run_mode_args);
            if (GPU_SHARE != "auto") add(part, {"--gpu-share", GPU_SHARE});
            auto command = [&](const std::vector<std::string>& resume) {
                std::vector<std::string> cmd{BIN, input_file, root, "--grid"};
                add(cmd, words(GRID_SIZE));
                cmd.push_back("--padding");
                add(cmd, words(PADDING));
                cmd.push_back("--periodic");
                add(cmd, part);
                add(cmd, {"--input-format", "105", "--mpc-unit"});
                add(cmd, words(MPC_UNIT));
                cmd.push_back("--field");
                add(cmd, words(FIELDS));
                for (const std::vector<std::string>* v : std::initializer_list<const std::vector<std::string>*>{&scalar_args, &exact_extras_args, &exact, &elements, &vmass, &ptri, &grad, &sp, &caustic, &tess, &report, &resume, &lagr})
                    add(cmd, *v);
                return cmd;
            };
            const bool current_run = up_to_date(command({}), input_file, root, run_log);
            // (keep: the options with which the run keeps its tessellation for Explore. They change no grid, so the record of
            // the run is without them: another answer of the disk rule is no reason to run again)
            std::vector<std::string> cmd, keep, copies;
            if (!current_run) {
                out("  Running PS-DTFE on " + input_file + "...");
                cmd = command(resume_args_for(root));
                keep = keep_flat_args(input_dir, input_file, lagr.empty() ? "" : lagr[1], cmd);
                if (!reporting()) copies = copies_args(cmd, true);
            }
            if (DRY_RUN == "1") {
                if (current_run) current++;
                else dry_run_print(input_file, root, run_log, joined(joined(cmd, keep), copies));
                planned++;
                out("");
                continue;
            }
            if (current_run) {  // the steps after the run only, each of which skips what is up to date
                ps_after(root);
                with_grids.push_back(root);
                check_stop();
                out("  Snapshot " + n + " up to date");
                current++;
                out("");
                continue;
            }
            // a real run: room and the lock (a report takes neither), the run log, the earlier run's files recorded
            if (!reporting() && !preflight(input_dir, run_log, cmd, ps_after_steps())) {
                failed++;
                out("");
                continue;
            }
            sup_list.clear();
            std::string tee_log;
            if (reporting()) {
                tee_log = run_log;
            } else {
                tee_log = run_log + ".partial";
                live_log = tee_log;
                live_rc.clear();
                sup_record(root, run_log);
            }
            if (!keep.empty() && !reporting()) {
                std::error_code ec;
                std::filesystem::create_directories(keep[1], ec);
                if (!is_dir(keep[1])) keep.clear();
                else out("  Tessellation: kept in " + keep[1] + ", a run in partitions writes it as it goes");
            }
            const int rc = run_piped(joined(TIME_WRAP, joined(joined(cmd, keep), copies)), tee_log, "", !reporting());
            check_stop();
            live_rc = std::to_string(rc);
            if (reporting()) {
                if (report_line(run_log, rc, cmd, true)) ok++;
                else failed++;
                continue;
            }
            run_finish(rc, root);
            if (rc == 0) record_run_after(cmd);
            const std::string log = rc == 0 ? run_log : run_log + ".failed";
            if (rc == 0) ps_after(root, true), with_grids.push_back(root);
            check_stop();
            std::string peak = peak_memory_text(log);
            if (!peak.empty()) {
                std::string budget;
                static const std::regex bre("^.*memory budget: ([0-9.]*) GB.*$");
                std::istringstream in(read_file(log));
                std::string line;
                std::smatch m;
                while (std::getline(in, line))
                    if (std::regex_match(line, m, bre)) {
                        budget = m[1];
                        break;
                    }
                if (!PARTITION.empty() && !MAX_CONCURRENT.empty()) peak += "; partitions set by hand";
                else if (!budget.empty()) peak += "; auto-tune budget " + budget + " GB";      // (not in the log of every small run)
                out("  Peak memory: " + peak);
            }
            if (outcome(rc, log)) ok++;
            else failed++;
            out("");
        }
        check_stop();
        if (DRY_RUN == "1") return dry_run_exit(planned, skipped, current);
        explore_tables(with_grids, true);
        check_stop();
        out("PS-DTFE processing complete: " + std::to_string(ok) + " processed, " + std::to_string(skipped) +
            " skipped, " + std::to_string(failed) + " failed" + up_to_date_count(current) + ".");
        if (failed > 0) {
            err("ERROR: " + std::to_string(failed) +
                " snapshot(s) failed; see the messages above and their .runlog.failed files.");
            return 1;
        }
        if (ok == 0 && current == 0) {
            err("ERROR: no snapshot was processed: " + std::to_string(skipped) + " skipped for missing inputs under '" + DATA_DIR + "'.");
            return 1;
        }
        return 0;
    }

    // ------------------------------------------------------------------ run_dtfe.sh
    int run_dtfe(const std::vector<std::string>& args) {
        PADDING = CALLER_PADDING.empty() ? "15" : CALLER_PADDING;
        PARTITION = env("PARTITION");
        MAX_CONCURRENT = env("MAX_CONCURRENT");
        caller_exact = env("LAMINA_EXACT_AVERAGE");
        LAMINA_EXACT_AVERAGE = envd("LAMINA_EXACT_AVERAGE", "1");
        SUBSAMPLES = env("SUBSAMPLES");
        THREADS = env("THREADS");
        FACE_GRADIENT = env("FACE_GRADIENT");
        DRY_RUN = envd("DRY_RUN", "0");
        AUTO_TUNE_REPORT = envd("AUTO_TUNE_REPORT", "0");
        LAMINA_PRECISION = envd("LAMINA_PRECISION", "single");
        SCRATCH_DIR = env("SCRATCH_DIR");
        PARTICLE_STORE = envd("PARTICLE_STORE", "auto");
        SAMPLE_POINTS = env("SAMPLE_POINTS");
        PTS_VEL_GRAD = envd("PTS_VEL_GRAD", "0");
        TESSELLATION_CACHE = env("TESSELLATION_CACHE");
        LAMINA_RESUME = envd("LAMINA_RESUME", "1");
        OUTPUT_PREFIX = envd("OUTPUT_PREFIX", "output");
        FIELDS = envd("FIELDS", "density_a velocity_a gradient_a divergence_a shear_a vorticity_a");
        if ((" " + FIELDS + " ").find(" dispersion") != std::string::npos) {
            out("Note: no velocity dispersion: PS-DTFE only");
            std::string kept;
            for (const auto& w : words(FIELDS))
                if (w.rfind("dispersion", 0) != 0) kept += w + " ";
            FIELDS = kept;
        }
        std::string nospace;
        for (char c : FIELDS)
            if (c != ' ') nospace += c;
        if (nospace.empty()) {
            err("Error: no field standard DTFE computes in FIELDS (the velocity dispersion is a PS-DTFE field)");
            throw Stop{2};
        }
        SCALAR_DATASET = env("SCALAR_DATASET");
        MEAN_FIELD_EXTRA = env("MEAN_FIELD_EXTRA");
        TNG_FIELDS = env("TNG_FIELDS");
        EXPLORE_TABLES = env("EXPLORE_TABLES");
        BRICK_GRIDS = envd("BRICK_GRIDS", "1");
        VOIDS = envd("VOIDS", "1");
        KEEP_TESSELLATION = envd("KEEP_TESSELLATION", "0");
        TESSELLATION_FOLDER = env("TESSELLATION_FOLDER");
        FORCE = envd("FORCE", "0");
        for (std::string* k : {&LAMINA_EXACT_AVERAGE, &FACE_GRADIENT, &DRY_RUN, &PTS_VEL_GRAD,
                               &LAMINA_RESUME, &VOIDS, &KEEP_TESSELLATION, &FORCE})
            knob_bool(*k);
        auto_tune_report_check();
        mean_field_extra_check();
        tng_fields_check();
        explore_tables_check();
        brick_grids_check();

        help_version(args.empty() ? "" : args[0]);
        scalar_dataset_resolve();
        exact_extras_resolve();
        if (OUTPUT_PREFIX.empty() || OUTPUT_PREFIX.find('/') != std::string::npos ||
            OUTPUT_PREFIX.find(' ') != std::string::npos || OUTPUT_PREFIX[0] == '.') {
            err("Error: OUTPUT_PREFIX must be one word without '/' or spaces (got '" + OUTPUT_PREFIX + "').");
            throw Stop{2};
        }
        if (OUTPUT_PREFIX.rfind("ps_", 0) == 0) {
            err("Error: OUTPUT_PREFIX='" + OUTPUT_PREFIX +
                "' is PS-DTFE's naming: use another prefix (default 'output').");
            throw Stop{2};
        }
        const size_t first = options(args);
        average_resolve("cell average");
        snapshot_args(std::vector<std::string>(args.begin() + long(first), args.end()));
        if (DATA_DIR.empty()) DATA_DIR = sim_dir(SIMULATION);
        data_root_problem(DATA_DIR);
        if (chdir(repo.c_str()) != 0) throw Stop{1};
        driver_binary("DTFE");
        time_wrap_resolve();
        if (!THREADS.empty()) setenv("OMP_NUM_THREADS", THREADS.c_str(), 1);
        OMP = env("OMP_NUM_THREADS");
        keep_awake();
        contract_start();

        out("Starting DTFE processing...");
        out("Data folder: " + DATA_DIR);
        out("Grid size: " + GRID_SIZE + "   Fields: " + FIELDS + "   Output prefix: " + OUTPUT_PREFIX);
        if (!SCALAR_DATASET.empty())
            out("Particle value: " + SCALAR_DATASET);
        if (LAMINA_EXACT_AVERAGE == "1")
            out("Cell averages: exact");
        else
            out("Cell averages: sampled" + (SUBSAMPLES.empty() ? "" : ", " + SUBSAMPLES + "^3 points per cell"));
        out("'_a' interpolation: " + device_given());
        out("Run mode: " + run_mode_given() +
            (OMP.empty() ? "" : " (OMP_NUM_THREADS=" + OMP + ")"));
        if (!SCRATCH_DIR.empty()) out("Scratch folder: " + SCRATCH_DIR);
        out("");

        int planned = 0, skipped = 0, ok = 0, failed = 0, current = 0;
        std::vector<std::string> with_grids;    // the outputs whose voids are followed at the end
        for (const auto& snap : SNAPSHOTS) {
            check_stop();
            const std::string n = n_str_of(snap);
            cur_n = n;
            const std::string input_dir = DATA_DIR + "/snapdir_" + n;
            const std::string input_file = input_dir + "/combined_" + n + ".hdf5";
            const std::string root = input_dir + "/" + OUTPUT_PREFIX;
            out("Processing snapshot " + n + "...");
            if (!is_file(input_file)) {
                out("  Warning: Input file not found: " + input_file);
                out("  Skipping snapshot " + n);
                skipped++;
                continue;
            }
            std::vector<std::string> exact{"--exact"}, part, scratch, sp, tess, report;
            if (LAMINA_EXACT_AVERAGE != "1") {
                exact = {"--sampled"};
                if (!SUBSAMPLES.empty()) add(exact, {"--subsamples", SUBSAMPLES});
            }
            if (FACE_GRADIENT == "1") exact.push_back("--face-gradient");
            if (FACE_GRADIENT == "0") exact.push_back("--per-tet-gradient");
            if (!PARTITION.empty()) {
                part.push_back("--partition");
                add(part, words(PARTITION));
            }
            if (!MAX_CONCURRENT.empty()) add(part, {"--max-concurrent", MAX_CONCURRENT});
            add(part, run_mode_args);
            if (!SCRATCH_DIR.empty()) scratch = {"--scratch-dir", SCRATCH_DIR};
            if (PARTICLE_STORE != "auto") add(scratch, {"--particle-store", PARTICLE_STORE});
            if (!SAMPLE_POINTS.empty()) sp = {"--sample-points", SAMPLE_POINTS};
            if (!SAMPLE_POINTS.empty() && PTS_VEL_GRAD == "1") sp.push_back("--pts-vel-grad");
            if (!TESSELLATION_CACHE.empty()) {
                if (DRY_RUN != "1") {  // (a dry run creates nothing)
                    std::error_code ec;
                    std::filesystem::create_directories(TESSELLATION_CACHE, ec);
                }
                tess = {"--tessellation-cache", TESSELLATION_CACHE};
            }
            if (isatty(1)) setenv("CLICOLOR_FORCE", "1", 1);
            std::string run_log = root + ".runlog";
            if (reporting() && DRY_RUN != "1") run_log = report_temp();  // a report writes nothing beside the data
            report = report_args();
            seconds0 = std::time(nullptr);
            auto command = [&](const std::vector<std::string>& resume) {
                std::vector<std::string> cmd{BIN, input_file, root, "--grid"};
                add(cmd, words(GRID_SIZE));
                cmd.push_back("--padding");
                add(cmd, words(PADDING));
                cmd.push_back("--periodic");
                add(cmd, part);
                cmd.push_back("--field");
                add(cmd, words(FIELDS));
                for (const std::vector<std::string>* v : std::initializer_list<const std::vector<std::string>*>{&scalar_args, &exact_extras_args, &scratch, &tess, &sp, &exact, &report, &resume}) add(cmd, *v);
                return cmd;
            };
            const bool current_run = up_to_date(command({}), input_file, root, run_log);
            std::vector<std::string> cmd, copies;
            if (!current_run) {
                cmd = command(resume_args_for(root));
                if (!reporting()) copies = copies_args(cmd, false);
                out("  Running DTFE on " + input_file + "...");
            }
            if (DRY_RUN == "1") {
                if (current_run) current++;
                else dry_run_print(input_file, root, run_log, joined(cmd, copies));
                planned++;
                out("");
                continue;
            }
            if (current_run) {  // the steps after the run only, each of which skips what is up to date
                dtfe_after(root);
                with_grids.push_back(root);
                check_stop();
                out("  Snapshot " + n + " up to date");
                current++;
                out("");
                continue;
            }
            if (reporting()) {  // the binary's one line, from a temp log: no lock, no run-log contract
                const int rc = run_piped(cmd, run_log);
                check_stop();
                if (report_line(run_log, rc, cmd, false)) ok++;
                else failed++;
                out("");
                continue;
            }
            if (!preflight(input_dir, run_log, cmd, dtfe_after_steps())) {
                failed++;
                out("");
                continue;
            }
            sup_record(root, run_log);
            live_log = run_log + ".partial";
            live_rc.clear();
            const int rc = run_piped(joined(TIME_WRAP, joined(cmd, copies)), live_log, "", true);
            check_stop();
            live_rc = std::to_string(rc);
            run_finish(rc, root);
            if (rc == 0) record_run_after(cmd);
            const std::string log = rc == 0 ? run_log : run_log + ".failed";
            if (rc == 0) dtfe_after(root, true), with_grids.push_back(root);
            check_stop();
            const std::string peak = peak_memory_text(log);
            if (!peak.empty()) out("  Peak memory: " + peak);
            if (outcome(rc, log)) ok++;
            else failed++;
            out("");
        }
        check_stop();
        if (DRY_RUN == "1") return dry_run_exit(planned, skipped, current);
        explore_tables(with_grids, true);
        check_stop();
        out("DTFE processing complete: " + std::to_string(ok) + " processed, " + std::to_string(skipped) +
            " skipped, " + std::to_string(failed) + " failed" + up_to_date_count(current) + ".");
        if (failed > 0) {
            err("ERROR: " + std::to_string(failed) +
                " snapshot(s) failed; see the messages above and their .runlog.failed files.");
            return 1;
        }
        if (ok == 0 && current == 0) {
            err("ERROR: no snapshot was processed: " + std::to_string(skipped) + " skipped for missing inputs under '" + DATA_DIR + "'.");
            return 1;
        }
        return 0;
    }
};

// ---- lamina run pipeline: scripts/run_ps_pipeline.sh ------------------------------------------------------------

const char* kHeaderPipeline =
    "COMPUTE ONLY: for every snapshot of every simulation in SIMS, run run_ps_dtfe.sh with a hi-res slice across the\n"
    "box. The variables it takes are in docs/tng.md's pipeline table.\n";

// bash's SIGINT rule for a script without a trap: while a child runs, wait for it and die of SIGINT only when it did
// (it may have handled the signal, as the drivers do); with none running, die at once. TERM and HUP: the default.
volatile sig_atomic_t g_child_running = 0;
void pipeline_on_int(int) {
    if (!g_child_running) {
        signal(SIGINT, SIG_DFL);
        raise(SIGINT);
    }
}
int pipeline_wait(pid_t pid) {
    int st = 0;
    bool ok = pid > 0;
    while (ok && waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) ok = false;
    g_child_running = 0;
    if (!ok) return 127;
    if (WIFSIGNALED(st) && WTERMSIG(st) == SIGINT) {
        signal(SIGINT, SIG_DFL);
        raise(SIGINT);
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
// a child with our stdout and stderr; its status
int pipeline_run(const std::vector<std::string>& argv, bool search = false) {
    std::cout << std::flush;
    g_child_running = 1;
    return pipeline_wait(spawn(argv, -1, search));
}
// $(argv) with the stream 'which' (1: stdout, the stderr to /dev/null; 2: stderr, the stdout to /dev/null); its text
// with the trailing newlines dropped, the status in rc
std::string pipeline_capture(const std::vector<std::string>& argv, int which, int& rc, bool search = false) {
    std::cout << std::flush;
    int p[2];
    rc = 127;
    if (pipe(p) != 0) return "";
    fcntl(p[0], F_SETFD, FD_CLOEXEC);
    fcntl(p[1], F_SETFD, FD_CLOEXEC);
    const int dn = ::open(LAMINA_DEVNULL, O_WRONLY | O_CLOEXEC);
    g_child_running = 1;
    const pid_t pid = which == 1 ? spawn(argv, p[1], search, -1, dn) : spawn(argv, dn, search, -1, p[1]);
    ::close(p[1]);
    if (dn >= 0) ::close(dn);
    std::string text;
    char buf[65536];
    for (;;) {
        const ssize_t n = ::read(p[0], buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text.append(buf, size_t(n));
    }
    ::close(p[0]);
    rc = pipeline_wait(pid);
    return chomp(text);
}

std::vector<std::string> split_lines(const std::string& s) {  // printf '%s\n' "$s" | <a line tool>: its lines
    std::vector<std::string> l;
    size_t b = 0;
    for (;;) {
        const size_t e = s.find('\n', b);
        if (e == std::string::npos) {
            l.push_back(s.substr(b));
            return l;
        }
        l.push_back(s.substr(b, e - b));
        b = e + 1;
    }
}
std::string join_lines(const std::vector<std::string>& l) {  // $(... | <lines>): joined, trailing newlines dropped
    std::string s;
    for (const auto& x : l) s += x + "\n";
    return chomp(s);
}
// sort / comm order: the locale's collation, bytes on a tie (sort's last-resort comparison)
bool coll_less(const std::string& a, const std::string& b) {
    const int c = strcoll(a.c_str(), b.c_str());
    return c != 0 ? c < 0 : a < b;
}

// a directory's entries, '.' and '..' left out
std::vector<std::string> dir_entries(const std::string& dir) {
    std::vector<std::string> n;
    DIR* d = opendir(dir.empty() ? "." : dir.c_str());
    if (!d) return n;
    while (const dirent* e = readdir(d)) {
        const std::string s = e->d_name;
        if (s != "." && s != "..") n.push_back(s);
    }
    closedir(d);
    return n;
}
bool combined_name(const std::string& s) {  // combined_[0-9][0-9][0-9].hdf5
    if (s.size() != 17 || s.compare(0, 9, "combined_") != 0 || s.compare(12, 5, ".hdf5") != 0) return false;
    for (size_t i = 9; i < 12; i++)
        if (s[i] < '0' || s[i] > '9') return false;
    return true;
}
// "<dir>/snapdir_*/combined_[0-9][0-9][0-9].hdf5" as bash expands it: the matches, sorted
std::vector<std::string> combined_files(const std::string& dir) {
    std::vector<std::string> m;
    for (const auto& s : dir_entries(dir)) {
        if (s.rfind("snapdir_", 0) != 0) continue;
        for (const auto& c : dir_entries(dir + "/" + s))
            if (combined_name(c)) m.push_back(dir + "/" + s + "/" + c);
    }
    std::sort(m.begin(), m.end(), coll_less);
    return m;
}
// "<root>/*/" and "<root>/*/*/" as bash expands them (folders, not hidden; links to folders too), each sorted
std::vector<std::string> sub_dirs(const std::string& root, int depth) {
    std::vector<std::string> m;
    for (const auto& a : dir_entries(root)) {
        if (a[0] == '.' || !is_dir(root + "/" + a)) continue;
        if (depth == 1) {
            m.push_back(root + "/" + a + "/");
            continue;
        }
        for (const auto& b : dir_entries(root + "/" + a))
            if (b[0] != '.' && is_dir(root + "/" + a + "/" + b)) m.push_back(root + "/" + a + "/" + b + "/");
    }
    std::sort(m.begin(), m.end(), coll_less);
    return m;
}
std::string base_name(std::string p) {  // basename
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    const size_t k = p.rfind('/');
    return (k == std::string::npos || p == "/") ? p : p.substr(k + 1);
}
std::string pad3(long long n) {  // printf "%03d"
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", n);
    return b;
}
// [ t -nt p ]: modification times to the nanosecond (bash 5's test)
bool newer_than(const std::string& t, const std::string& p) {
    struct stat a {}, b {};
    if (stat(t.c_str(), &a) != 0 || stat(p.c_str(), &b) != 0) return false;
    const struct timespec x = mtime_of(a), y = mtime_of(b);
    return x.tv_sec != y.tv_sec ? x.tv_sec > y.tv_sec : x.tv_nsec > y.tv_nsec;
}
bool path_exists(const std::string& p) {
    struct stat st {};
    return !p.empty() && stat(p.c_str(), &st) == 0;
}
int64_t file_bytes(const std::string& p) {  // wc -c <
    struct stat st {};
    return stat(p.c_str(), &st) == 0 ? int64_t(st.st_size) : 0;
}

// Python's int() of a JSON value; nullopt where it raises
std::optional<long long> py_int(const json::value& v) {
    if (v.is_int64()) return v.as_int64();
    if (v.is_uint64()) return (long long)v.as_uint64();
    if (v.is_bool()) return v.as_bool() ? 1 : 0;
    if (v.is_double()) {
        const double d = v.as_double();
        if (!std::isfinite(d)) return std::nullopt;
        return (long long)std::trunc(d);
    }
    if (v.is_string()) {
        std::string t(v.as_string().c_str());
        const size_t a = t.find_first_not_of(" \t\n\r\f\v"), b = t.find_last_not_of(" \t\n\r\f\v");
        if (a == std::string::npos) return std::nullopt;
        t = t.substr(a, b - a + 1);
        size_t i = (t[0] == '+' || t[0] == '-') ? 1 : 0;
        if (i >= t.size()) return std::nullopt;
        for (size_t k = i; k < t.size(); k++)
            if (t[k] < '0' || t[k] > '9') return std::nullopt;
        return std::strtoll(t.c_str(), nullptr, 10);
    }
    return std::nullopt;
}
// the points a plane's slice holds, from its sidecar: planes x nv x nu x supersample^2 (the script's python one-liner)
std::string plane_points(const std::string& sidecar) {
    const auto j = read_json_file(sidecar);
    if (!j || !j->is_object()) return "";
    const auto& o = j->as_object();
    auto key = [&](const char* k, long long dflt, bool need) -> std::optional<long long> {
        const auto* v = o.if_contains(k);
        if (!v) return need ? std::nullopt : std::optional<long long>(dflt);
        return py_int(*v);
    };
    const auto planes = key("planes", 1, false), nv = key("nv", 0, true), nu = key("nu", 0, true),
               k = key("supersample", 1, false);
    if (!planes || !nv || !nu || !k) return "";
    return std::to_string(*planes * *nv * *nu * *k * *k);
}

// run_ps_pipeline.sh run_settings: a command's grid-changing options, one per line, sorted
std::string run_settings(const std::string& cmd) {
    static const std::vector<std::string> val = {"--grid", "--padding", "--subsamples", "--field",
                                                 "--scalar-dataset", "--ps-lagrangian-padding", "--ps-alpha-shape",
                                                 "--ps-halo-release", "--ps-elements", "--ps-smooth-sites"};
    static const std::vector<std::string> flag = {"--periodic", "--ps-vertex-mass", "--exact", "--ps-caustics",
                                                  "--ps-caustic-cusps", "--pts-vel-grad", "--face-gradient",
                                                  "--per-tet-gradient", "--ps-no-mass-flux",
                                                  "--ps-no-stream-average", "--ps-starts-as-given"};
    auto in = [](const std::vector<std::string>& v, const std::string& t) {
        return std::find(v.begin(), v.end(), t) != v.end();
    };
    std::vector<std::string> o;
    for (const auto& rec : split_lines(cmd)) {
        const auto f = words(rec);  // awk's fields
        size_t i = 0;
        if (!f.empty() && f[0] == "RUNNING:") i = 1;
        std::string bin = i < f.size() ? f[i] : "";
        const size_t sl = bin.rfind('/');
        if (sl != std::string::npos) bin = bin.substr(sl + 1);
        o.push_back("binary " + bin);
        std::string cur, line, subs;
        bool exact = false;
        auto out_line = [&](const std::string& l) {
            if (l.rfind("--subsamples", 0) == 0 && (l.size() == 12 || l[12] == ' ')) subs = l;
            else o.push_back(l);
        };
        for (size_t k = i + 1; k < f.size(); k++) {
            const std::string& t = f[k];
            if (t.rfind("--", 0) == 0) {
                if (!line.empty()) out_line(line);
                line.clear();
                cur.clear();
                if (in(val, t)) {
                    cur = t;
                    line = t;
                } else if (in(flag, t)) {
                    o.push_back(t);
                    if (t == "--exact") exact = true;
                }
            } else if (!cur.empty()) {
                line += " " + t;
            }
        }
        if (!line.empty()) out_line(line);
        if (!exact) o.push_back(subs.empty() ? "--subsamples 1" : subs);
    }
    std::sort(o.begin(), o.end(), coll_less);
    return join_lines(o);
}

// run_ps_pipeline.sh same_settings
bool same_settings(const std::string& have, const std::string& want) {
    const auto hl = split_lines(have), wl = split_lines(want);
    auto is_opt = [](const std::string& l) { return l == "--ps-no-mass-flux" || l == "--ps-no-stream-average"; };
    auto is_skip = [](const std::string& l) {
        return l.rfind("--field ", 0) == 0 || l.rfind("--scalar-dataset ", 0) == 0;
    };
    for (const auto& l : hl)
        if (is_opt(l) && std::find(wl.begin(), wl.end(), l) == wl.end()) return false;
    auto rest = [&](const std::vector<std::string>& v) {
        std::vector<std::string> r;
        for (const auto& l : v)
            if (!is_opt(l) && !is_skip(l)) r.push_back(l);
        return join_lines(r);
    };
    if (rest(hl) != rest(wl)) return false;
    auto ds = [](const std::vector<std::string>& v) {
        std::vector<std::string> r;
        for (const auto& l : v)
            if (l.rfind("--scalar-dataset ", 0) == 0) r.push_back(l);
        return join_lines(r);
    };
    const std::string want_ds = ds(wl);
    if (!want_ds.empty() && want_ds != ds(hl)) return false;
    auto fields = [](const std::vector<std::string>& v) {
        std::vector<std::string> r;
        for (const auto& l : v)
            if (l.rfind("--field ", 0) == 0) r.push_back(l.substr(8));
        return join_lines(r);
    };
    // (the gradient and vorticity joined the default FIELDS on 17 Dec: grids made without them still serve, the
    // mean-field step, lamina meanfield, writes them beside the output; so do the momentum and the density gradient that
    // MEAN_FIELD_EXTRA adds, exact_extras_resolve)
    const std::string have_f = " " + fields(hl) + " ";
    for (const auto& f : words(fields(wl)))
        if (f != "gradient_a" && f != "vorticity_a" && f != "momentum_a" && f != "densityGradient_a" &&
            have_f.find(" " + f + " ") == std::string::npos)
            return false;
    return true;
}

// run_ps_pipeline.sh older_log: no header 'run mode' line (grep -E '^[[:blank:]]*run mode[[:blank:]]+:[[:blank:]]+
// (gentle|balanced|performance)([^[:alnum:]_]|$)')
bool older_log(const std::string& log) {
    const std::string text = read_file(log);
    auto blank = [](char c) { return c == ' ' || c == '\t'; };
    for (const auto& l : split_lines(text)) {
        size_t i = 0;
        while (i < l.size() && blank(l[i])) i++;
        if (l.compare(i, 8, "run mode") != 0) continue;
        i += 8;
        size_t j = i;
        while (j < l.size() && blank(l[j])) j++;
        if (j == i || j >= l.size() || l[j] != ':') continue;
        size_t k = ++j;
        while (k < l.size() && blank(l[k])) k++;
        if (k == j) continue;
        for (const char* m : {"gentle", "balanced", "performance"}) {
            const size_t n = std::strlen(m);
            if (l.compare(k, n, m) != 0) continue;
            if (k + n == l.size()) return false;
            const unsigned char c = static_cast<unsigned char>(l[k + n]);
            if (!(std::isalnum(c) || c == '_')) return false;
        }
    }
    return true;
}

// grep -a -m1 PATTERN: the first line starting with 'prefix'
std::string first_line_starting(const std::string& text, const std::string& prefix) {
    for (const auto& l : split_lines(text))
        if (l.rfind(prefix, 0) == 0) return l;
    return "";
}
// grep -a -m1 -o 'avg sub-samples (nSub) : [0-9]*' | sed 's/.*: /--subsamples /'
std::string log_subsamples(const std::string& text) {
    static const std::string pat = "avg sub-samples (nSub) : ";
    for (const auto& l : split_lines(text)) {
        if (l.find(pat) == std::string::npos) continue;
        std::vector<std::string> m;
        size_t p = 0;
        while ((p = l.find(pat, p)) != std::string::npos) {
            size_t e = p + pat.size();
            while (e < l.size() && l[e] >= '0' && l[e] <= '9') e++;
            m.push_back("--subsamples " + l.substr(p + pat.size(), e - p - pat.size()));
            p = e;
        }
        return join_lines(m);
    }
    return "";
}

// comm -23 a b (which 1) or comm -13 a b (which 2) of sorted line lists
std::vector<std::string> comm_only(const std::vector<std::string>& a, const std::vector<std::string>& b, int which) {
    std::vector<std::string> r;
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (j >= b.size() || (i < a.size() && coll_less(a[i], b[j]))) {
            if (which == 1) r.push_back(a[i]);
            i++;
        } else if (i >= a.size() || coll_less(b[j], a[i])) {
            if (which == 2) r.push_back(b[j]);
            j++;
        } else {
            i++;
            j++;
        }
    }
    return r;
}

// SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" for the script 'as' names: its folder, absolute and with
// '.' and '..' taken out as text (cd's logical rule); the repository's scripts/ when 'as' is no path
std::string script_dir_of(const std::string& as, const std::string& repo) {
    if (as.find('/') == std::string::npos) return repo + "/scripts";
    std::string dir = lamina_slashes(dir_name(as));
    if (!lamina_is_abs(dir)) {
#ifdef _WIN32
        const std::string pwd = cwd_physical();   // (no inode numbers to check $PWD by; no symbolic links to keep)
#else
        std::string pwd = env("PWD");
        struct stat a {}, b {};
        if (pwd.empty() || pwd[0] != '/' || stat(pwd.c_str(), &a) != 0 || stat(".", &b) != 0 || a.st_dev != b.st_dev ||
            a.st_ino != b.st_ino)
            pwd = cwd_physical();
#endif
        dir = pwd + "/" + dir;
    }
    const std::string drive = lamina_drive(dir);   // (Windows: 'C:' stays in front)
    dir = dir.substr(drive.size());
    std::vector<std::string> parts;
    std::string cur;
    for (size_t i = 0; i <= dir.size(); i++) {
        if (i == dir.size() || dir[i] == '/') {
            if (cur == "..") {
                if (!parts.empty()) parts.pop_back();
            } else if (!cur.empty() && cur != ".") {
                parts.push_back(cur);
            }
            cur.clear();
        } else {
            cur += dir[i];
        }
    }
    std::string r;
    for (const auto& x : parts) r += "/" + x;
    return drive + (r.empty() ? "/" : r);
}

struct Pipeline {
    Driver d;  // the drivers' shared steps (average_resolve, device_given, run_mode_given, sim_dir)
    std::string as, script_dir;

    void say(const std::string& s) const { out(s); }
    // run(): '+ <command>', then the command unless DRY_RUN=1; its status (0 for a dry run)
    int run(const std::vector<std::string>& argv, bool search = false) const {
        say("+ " + join_words(argv));
        if (d.DRY_RUN == "1") return 0;
        return pipeline_run(argv, search);
    }

    int pipeline_run_said(std::vector<std::string> argv, const std::vector<std::string>& more) const {
        argv.insert(argv.end(), more.begin(), more.end());
        say("+ " + join_words(argv));
        return pipeline_run(argv, true);                     // (a dry run too: it says what it would do)
    }

    // set_aside: the slice was made anew, so the point values that its earlier file gave and that this run does not make
    // again move to '<root>.superseded/<stamp>/'; false when another run holds them
    bool set_aside(const std::string& simdir, const std::string& bin, const std::vector<long long>& snaps, const std::string& prefix) const {
        bool ok = true;
        for (const auto& [n, root] : jobs::values_of_slice(simdir, bin)) {
            const std::string name = base_name(root);
            if (name == prefix && std::find(snaps.begin(), snaps.end(), n) != snaps.end()) continue;
            say("-- snap " + std::to_string(n) + ": " + name + ".pts_* are of the earlier slice, moving them to " + name + ".superseded");
            if (d.DRY_RUN == "1") continue;
            const std::string lock = root + ".runlog.lock";
            if (!d.lock_take(lock)) {
                ok = false;
                continue;
            }
            std::string values;
            for (const auto& l : split_lines(Driver::supersede_snapshot(root)))
                if (l.find(" " + name + ".pts_") != std::string::npos) values += l + "\n";
            d.supersede_extras(root, values, "", root + ".runlog");
            d.lock_release(lock);
        }
        return ok;
    }

    // changed_since: what the times of a snapshot's point values do not say, from the record of its run: a file of it that
    // 'want' (the planned command; '' unknown) makes too is gone, that run would come out otherwise now, or the initial
    // positions are others. '' when none. Without a record the initial positions count by their time (a snapshot that
    // holds its own needs none).
    std::string changed_since(const std::string& root, const std::string& snapshot, const std::string& simdir, const std::string& want,
                              bool vel_grad) const {
        const auto run = manifest_section(root, "run");
        const json::value* files = run ? run->if_contains("files") : nullptr;
        std::string fields;
        for (const auto& l : split_lines(run_settings(want)))
            if (l.rfind("--field ", 0) == 0) fields = l.substr(7) + " ";
        const auto asked = [&](const std::string& sfx) {
            for (const auto& r : fieldtable::kRows)
                if (const bool a = sfx == std::string("a_") + r.suffix; (a || sfx == r.suffix) && *r.word && !fields.empty())
                    return fields.find(" " + std::string(r.word) + (a ? "_a " : " ")) != std::string::npos;
            return sfx != "pts_velGrad" || vel_grad;
        };
        if (files && files->is_object())
            for (const auto& kv : files->as_object())
                if (const std::string sfx(kv.key()); asked(sfx) && file_stamp(root + "." + sfx).size != json_int(kv.value().at("size")))
                    return base_name(root) + "." + sfx + " is gone or cut short";
        std::string why;
        if (recorded_run_differs(root, d.repo + "/PS-DTFE" + (env("LAMINA_PRECISION") == "double" ? "-double" : ""), asked, why)) return why;
        const char* lag = std::getenv("PS_LAGRANGIAN_INPUT");
        const std::string ics = lag ? std::string(lag) : simdir + "/combined_ics.hdf5";
        if (!is_file(ics) || has_initial_coords(snapshot) == "yes") return "";
        const FileStamp now = file_stamp(ics);
        bool same = newer_than(root + ".pts_den", ics);
        if (const json::value* in = run ? run->if_contains("inputs") : nullptr; in && in->is_object())
            for (const auto& kv : in->as_object())
                if (const json::object* o = kv.value().if_object();
                    base_name(std::string(kv.key())) == base_name(ics) && o && o->contains("size") && o->contains("mtime_ns"))
                    same = json_int(o->at("size")) == now.size &&     // (a copy on another disk may have whole seconds)
                           std::llabs(json_int(o->at("mtime_ns")) - now.mtime_ns) < 2000000000;
        return same ? "" : base_name(ics) + " is not the one its grids were made from";
    }

    int main(const std::vector<std::string>& a) {
        const std::string first = a.empty() ? "" : a[0];
        if (first == "-h" || first == "--help") {
            const std::string script = read_text(as);
            std::string text;
            if (!script.empty()) {
                size_t pos = script.find('\n');
                while (pos != std::string::npos) {
                    const size_t e = script.find('\n', pos + 1);
                    const std::string line =
                        script.substr(pos + 1, e == std::string::npos ? std::string::npos : e - pos - 1);
                    if (e == std::string::npos && line.empty()) break;
                    std::string shown = line;
                    if (shown.rfind("# ", 0) == 0) shown = shown.substr(2);
                    else if (shown.rfind("#", 0) == 0) shown = shown.substr(1);
                    text += shown + "\n";
                    if (line.empty()) break;
                    pos = e;
                }
            } else {
                text = std::string(kHeaderPipeline) + "\n";
            }
            std::cout << text << std::flush;
            return 0;
        }
        if (first == "--version") {
            const auto v = run_capture({"git", "-C", d.repo, "describe", "--always", "--dirty"}, 30.0);
            std::cout << (v ? *v : std::string("unknown\n")) << std::flush;
            return 0;
        }
        if (!first.empty()) {
            err("Error: run_ps_pipeline.sh takes no arguments (its knobs are environment variables; --help lists them)");
            return 2;
        }
        // the data root (require_data_root)
        d.DATA_ROOT = env("LAMINA_DATA_ROOT");
        if (d.DATA_ROOT.empty()) {
            err("Error: no data folder: set LAMINA_DATA_ROOT to the folder that holds the simulations (e.g. "
                "LAMINA_DATA_ROOT=~/IllustrisTNG).");
            return 2;
        }
        const std::string NU = envd("NU", "8192"), AXIS = envd("AXIS", "z"), CENTER = env("CENTER");
        const std::string GRID_SIZE = envd("GRID_SIZE", "512");
        std::string PTS_VEL_GRAD = envd("PTS_VEL_GRAD", "1");
        const std::string PLANES = envd("PLANES", "1"), THICKNESS = envd("THICKNESS", "2"),
                          SUPERSAMPLE = envd("SUPERSAMPLE", "1"), PLANE_WINDOW = env("PLANE_WINDOW");
        std::string FORCE = envd("FORCE", "0");
        d.DRY_RUN = envd("DRY_RUN", "0");
        const bool smooth = ascii::lower(env("PS_ELEMENTS")) == "smooth";
        const std::string PREFIX = envd("OUTPUT_PREFIX", smooth ? "ps_smooth" : "ps_output");
        knob_bool(PTS_VEL_GRAD);
        knob_bool(FORCE);
        knob_bool(d.DRY_RUN);
        const std::string merge = env("PS_MERGE");
        if (!merge.empty() && merge != "index-order" && merge != "completion-order") {
            err("Error: PS_MERGE must be 'index-order' or 'completion-order' (got '" + merge + "').");
            return 2;
        }
        std::vector<std::string> plane_args = {"--axis",      AXIS,        "--nu",         NU, "--planes", PLANES,
                                               "--thickness", THICKNESS,   "--supersample", SUPERSAMPLE};
        if (!CENTER.empty()) plane_args.insert(plane_args.end(), {"--center", CENTER});
        if (!PLANE_WINDOW.empty()) {
            // read -r w_u0 w_u1 w_v0 w_v1 w_more <<< "${PLANE_WINDOW}": its first line, the fifth takes the rest
            const std::string l = PLANE_WINDOW.substr(0, PLANE_WINDOW.find('\n'));
            const auto w = words(l);
            if (w.size() != 4) {
                err("!! PLANE_WINDOW must be four numbers 'u0 u1 v0 v1' (Mpc), got '" + PLANE_WINDOW + "'");
                return 2;
            }
            plane_args.insert(plane_args.end(), {"--plane-window", w[0], w[1], w[2], w[3]});
        }
        d.caller_exact = env("LAMINA_EXACT_AVERAGE");
        d.LAMINA_EXACT_AVERAGE = env("LAMINA_EXACT_AVERAGE");
        d.SUBSAMPLES = env("SUBSAMPLES");
        d.average_resolve("");
        d.TNG_FIELDS = env("TNG_FIELDS");
        d.tng_fields_check();
        d.EXPLORE_TABLES = env("EXPLORE_TABLES");
        d.explore_tables_check();
        if (smooth && NU != "0") {
            err("Error: PS_ELEMENTS=smooth makes no image planes (points are evaluated on the particles' tetrahedra): "
                "set NU=0 for its grids alone.");
            return 2;
        }
        const std::string lamina_bin = d.repo + "/lamina";
        if (!is_exec(lamina_bin)) {
            err("Error: ./lamina is not built: use Lamina's Settings, or 'make lamina'.");
            return 2;
        }
        std::string SIMS = env("SIMS");
        if (SIMS.empty()) {
            err("Error: no simulation given: set SIMS to the simulations to process (e.g. SIMS=\"TNG100-3-Dark\"), "
                "or SIMS=all for every simulation under " + d.DATA_ROOT + ".");
            return 2;
        }
        if (SIMS == "all") {
            SIMS.clear();
            for (int depth : {1, 2}) {
                for (const auto& dir : sub_dirs(d.DATA_ROOT, depth)) {
                    bool any = false;
                    for (const auto& s : dir_entries(dir))
                        if (s.rfind("snapdir_", 0) == 0)
                            for (const auto& c : dir_entries(dir + s))
                                any = any || combined_name(c);
                    if (!any) continue;
                    const std::string b = base_name(dir);
                    if ((" " + SIMS + " ").find(" " + b + " ") == std::string::npos) SIMS += " " + b;
                }
            }
        }
        say("Simulations:" + SIMS);
        const bool slice = NU != "0";
        if (!slice) say("Slice: none   Grid: " + GRID_SIZE + "^3   GPU: " + d.device_given() + "   deposit: " +
                        (d.LAMINA_EXACT_AVERAGE == "1" ? "exact" : "sampled") + "   force: " + FORCE);
        else say("Slice: axis " + AXIS + ", " + NU + " px, centre " + (CENTER.empty() ? "box/2" : CENTER) + ", planes " +
            PLANES + (PLANES != "1" ? chomp(" over " + THICKNESS + " Mpc") : "") + ", " + SUPERSAMPLE + "x" +
            SUPERSAMPLE + " sub-samples" + (PLANE_WINDOW.empty() ? "" : ", window " + PLANE_WINDOW) + "   Grid: " +
            GRID_SIZE + "^3   GPU: " + d.device_given() +
            "   deposit: " + (d.LAMINA_EXACT_AVERAGE == "1" ? "exact" : "sampled") +
            "   vel-grad: " + PTS_VEL_GRAD + "   force: " + FORCE);
        say("Run mode: " + d.run_mode_given());

        const std::string run_ps = script_dir + "/run_ps_dtfe.sh";
        int overall_rc = 0;
        long long n_found = 0;
        for (const auto& sim : words(SIMS)) {
            const std::string simdir = d.sim_dir(sim);
            const std::string SNAPS = env("SNAPS");
            std::vector<long long> snaps;
            for (const auto& f : combined_files(simdir)) {
                if (!path_exists(f)) continue;
                const std::string name = base_name(f);
                const long long n = std::strtoll(name.substr(9, 3).c_str(), nullptr, 10);
                if (!SNAPS.empty()) {
                    const std::string s = " " + SNAPS + " ";
                    if (s.find(" " + std::to_string(n) + " ") == std::string::npos &&
                        s.find(" " + pad3(n) + " ") == std::string::npos)
                        continue;
                }
                snaps.push_back(n);
            }
            if (snaps.empty()) {
                say("-- " + sim + ": no combined snapshots" + (SNAPS.empty() ? "" : " numbered " + SNAPS) +
                    ", skipping");
                continue;
            }
            n_found += (long long)snaps.size();
            std::vector<std::string> snap_words;
            for (long long n : snaps) snap_words.push_back(std::to_string(n));
            say("");
            say("== " + sim + ": snapshots " + join_words(snap_words));

            if (!slice) {                                    // the driver leaves out what is up to date itself
                if (pipeline_run_said({"env", "LAMINA_EXACT_AVERAGE=" + d.LAMINA_EXACT_AVERAGE, run_ps, "-s", sim, "-g", GRID_SIZE}, snap_words) != 0) {
                    say("!! " + sim + ": the run failed (see above)");
                    overall_rc = 1;
                }
                continue;
            }

            // ---- one plane file per simulation
            const std::string plane = simdir + "/hires_plane_" + AXIS + NU;
            bool plane_new = false;
            if (is_file(plane + ".json")) {
                std::vector<std::string> same = {lamina_bin, "plane", "--same-as", plane + ".json"};
                same.insert(same.end(), plane_args.begin(), plane_args.end());
                int same_rc = 0;
                const std::string same_err = pipeline_capture(same, 2, same_rc);
                if (same_rc == 3) {
                    say("-- " + sim + ": the existing slice has other settings, making it again");
                    run({"rm", "-f", plane + ".bin", plane + ".json"}, true);
                    plane_new = true;
                } else if (same_rc != 0) {
                    say("!! " + sim + ": the existing slice cannot be read (exit code " + std::to_string(same_rc) +
                        "), skipping the simulation");
                    if (!same_err.empty())
                        for (const auto& l : split_lines(same_err)) say("   " + l);
                    overall_rc = 1;
                    continue;
                }
            }
            if (plane_new || !is_file(plane + ".bin") || !is_file(plane + ".json")) {
                const std::string f = pad3(snaps[0]);
                std::vector<std::string> gen = {lamina_bin, "plane", "--combined",
                                                simdir + "/snapdir_" + f + "/combined_" + f + ".hdf5"};
                gen.insert(gen.end(), plane_args.begin(), plane_args.end());
                gen.insert(gen.end(), {"-o", plane});
                if (run(gen) != 0) {
                    say("!! " + sim + ": the slice was not made");
                    overall_rc = 1;
                    continue;
                }
                plane_new = true;
                if (!set_aside(simdir, plane + ".bin", snaps, PREFIX)) overall_rc = 1;
            } else {
                say("-- reusing " + plane + ".bin");
            }
            std::string plane_pts;
            if (!plane_new) {
                plane_pts = plane_points(plane + ".json");
                if (plane_pts.empty()) plane_pts = std::to_string(file_bytes(plane + ".bin") / 24);
            }

            // ---- grids + point evaluation, one triangulation per snapshot
            std::vector<std::string> env_args = {"SAMPLE_POINTS=" + plane + ".bin", "PTS_VEL_GRAD=" + PTS_VEL_GRAD,
                                                 "LAMINA_EXACT_AVERAGE=" + d.LAMINA_EXACT_AVERAGE};
            if (!env("FIELDS").empty()) env_args.push_back("FIELDS=" + env("FIELDS"));
            // the settings each snapshot would run with, from run_ps_dtfe.sh's own dry run
            std::vector<std::pair<std::string, std::string>> planned;
            if (FORCE != "1" && !plane_new) {
                std::vector<std::string> plan = {"env"};
                plan.insert(plan.end(), env_args.begin(), env_args.end());
                plan.insert(plan.end(), {"DRY_RUN=1", run_ps, "-s", sim, "-g", GRID_SIZE});
                plan.insert(plan.end(), snap_words.begin(), snap_words.end());
                int prc = 0;
                const std::string text = pipeline_capture(plan, 1, prc, true);
                std::string s;
                bool want = false;
                for (auto l : split_lines(text)) {
                    if (l.rfind("Processing snapshot ", 0) == 0) {
                        const auto f = words(l);
                        s = f.size() > 2 ? f[2] : "";
                        while (!s.empty() && s.back() == '.') s.pop_back();
                    }
                    if (l.find("DRY RUN -- would run:") != std::string::npos) {
                        want = true;
                        continue;
                    }
                    if (want) {
                        const size_t k = l.find_first_not_of(' ');
                        l = k == std::string::npos ? "" : l.substr(k);
                        planned.emplace_back(s, l.substr(0, l.find('\t')));
                        want = false;
                    }
                }
            }
            auto planned_for = [&](const std::string& s) -> std::string {
                auto digits = [](const std::string& x) {
                    return !x.empty() && x.find_first_not_of("0123456789") == std::string::npos;
                };
                for (const auto& [k, v] : planned) {
                    if (k == s || (digits(k) && digits(s) && std::strtoll(k.c_str(), nullptr, 10) ==
                                                                 std::strtoll(s.c_str(), nullptr, 10)))
                        return v;
                }
                return "";
            };
            std::vector<std::string> compute;
            for (long long n : snaps) {
                const std::string ns = std::to_string(n);
                const std::string sd = simdir + "/snapdir_" + pad3(n);
                const std::string cf = sd + "/combined_" + pad3(n) + ".hdf5";
                const bool vg_ok = !(PTS_VEL_GRAD == "1" && !is_file(sd + "/" + PREFIX + ".pts_velGrad"));
                const std::string den = sd + "/" + PREFIX + ".pts_den";
                const bool fresh = path_exists(den) && path_exists(cf) && newer_than(den, cf) &&
                                   path_exists(plane + ".bin") && newer_than(den, plane + ".bin");
                if (!(FORCE != "1" && !plane_new && vg_ok && fresh)) {
                    compute.push_back(ns);
                    continue;
                }
                const std::string have_pts = std::to_string(file_bytes(den) / 8);
                if (have_pts != plane_pts) {
                    say("-- snap " + ns + ": " + PREFIX + ".pts_den holds " + have_pts + " points, the slice " +
                        plane_pts + ": recomputing");
                    compute.push_back(ns);
                    continue;
                }
                const std::string rl = sd + "/" + PREFIX + ".runlog";
                const std::string want = planned_for(pad3(n));
                if (const std::string why = changed_since(sd + "/" + PREFIX, cf, simdir, want, PTS_VEL_GRAD == "1"); !why.empty()) {
                    say("-- snap " + ns + ": " + why + ", recomputing");
                    compute.push_back(ns);
                    continue;
                }
                if (!is_file(rl)) {
                    say("-- snap " + ns + ": " + PREFIX + ".pts_den up to date by file times (no " + PREFIX +
                        ".runlog), skipping compute");
                } else if (older_log(rl)) {
                    say("-- snap " + ns + ": " + PREFIX + ".runlog is of an older version, recomputing");
                    compute.push_back(ns);
                } else if (want.empty()) {
                    say("-- snap " + ns + ": " + PREFIX + ".pts_den up to date by file times (settings not compared), "
                        "skipping compute");
                } else {
                    std::string log = read_file(rl);
#ifdef _WIN32
                    log.erase(std::remove(log.begin(), log.end(), '\r'), log.end());   // (a log saved with CRLF)
#endif
                    const std::string have_s =
                        run_settings(first_line_starting(log, "RUNNING:") + " " + log_subsamples(log));
                    const std::string want_s = run_settings(want);
                    if (same_settings(have_s, want_s)) {
                        say("-- snap " + ns + ": " + PREFIX + ".pts_den up to date (same settings), skipping compute");
                    } else {
                        say("-- snap " + ns + ": settings differ from its " + PREFIX + ".runlog, recomputing");
                        const auto hl = split_lines(have_s), wl = split_lines(want_s);
                        for (const auto& l : comm_only(hl, wl, 1)) say("     was: " + l);
                        for (const auto& l : comm_only(hl, wl, 2)) say("     now: " + l);
                        compute.push_back(ns);
                    }
                }
            }
            if (!compute.empty()) {
                std::vector<std::string> cmd = {"env"};
                cmd.insert(cmd.end(), env_args.begin(), env_args.end());
                cmd.insert(cmd.end(), {run_ps, "-s", sim, "-g", GRID_SIZE});
                cmd.insert(cmd.end(), compute.begin(), compute.end());
                if (run(cmd, true) != 0) {
                    say("!! " + sim + ": the run failed (see above)");
                    overall_rc = 1;
                }
            } else {
                say("-- " + sim + ": all snapshots up to date");
            }
            // (the drivers make them for the snapshots computed)
            std::vector<std::string> there;
            for (long long n : snaps) {
                if (std::find(compute.begin(), compute.end(), std::to_string(n)) != compute.end()) continue;
                there.push_back(simdir + "/snapdir_" + pad3(n) + "/" + PREFIX);
                const auto tng = d.tng_command(there.back());
                if (!tng.empty() && run(tng) != 0) say("  WARNING: not all of TNG's own fields were written (see the log)");
            }
            for (const bool fates : {false, true})
                if (const auto tables = d.tables_command(there, fates); !tables.empty() && run(tables) != 0)
                    say("  WARNING: not all tables for Explore were made (see the log)");
        }

        say("");
        if (n_found == 0) {
            const std::string SNAPS = env("SNAPS");
            std::string no_space;
            for (char c : SIMS)
                if (c != ' ') no_space += c;
            say("!! nothing to compute: no combined snapshot" + (SNAPS.empty() ? "" : " numbered " + SNAPS) + " of " +
                (!no_space.empty() ? join_words(words(SIMS)) : std::string("any simulation")) + " under '" +
                d.DATA_ROOT + "'");
            if (!is_dir(d.DATA_ROOT)) say("   That folder does not exist: is the data drive mounted?");
            else say("   Check SIMS, SNAPS and the data folder (LAMINA_DATA_ROOT).");
            overall_rc = 1;
        }
        say(overall_rc == 0 ? "ALL DONE"
                            : "DONE WITH FAILURES (see !! lines above)");
        return overall_rc;
    }
};

}  // namespace

// '<root>.gui.json' of a run of the program itself, from its run log, unless the one there names the same particles: the
// steps after it (and Explore, Load settings) read the snapshot and the box there. The app writes its own, with more
void describe_own_run(const std::string& root) {
    const runlog::RunRecord rec = runlog::parse_runlog(root + ".runlog");
    if (rec.command.empty()) return;
    const std::string log = read_file(root + ".runlog");
    std::string input;
    for (const auto& l : split_lines(log)) {
        const size_t c = l.find(" : ");
        const std::string name = c == std::string::npos ? "" : runlog::py_strip(l.substr(0, c));
        if (name != "input" && name != "input data file") continue;          // (the second: with LAMINA_VERBOSE)
        input = runlog::py_strip(l.substr(c + 3));
        break;
    }
    if (input.empty()) return;
    const std::vector<std::string> w = words(rec.command);
    auto after = [&](const std::string& option) {                    // the option's words
        std::vector<std::string> v;
        const auto it = std::find(w.begin(), w.end(), option);
        if (it == w.end()) return v;
        for (auto k = it + 1; k != w.end() && k->rfind("--", 0) != 0; ++k) v.push_back(*k);
        return v;
    };
    auto numbers = [&](const std::string& option) {
        json::array v;
        for (const auto& t : after(option)) v.emplace_back(std::strtod(t.c_str(), nullptr));
        return v;
    };
    json::object d = rec.settings();
    const std::filesystem::path out = std::filesystem::absolute(root);
    d["input_file"] = std::filesystem::absolute(input).generic_string();
    d["output_dir"] = out.parent_path().generic_string();
    d["output_name"] = out.filename().generic_string();
    if (const auto v = after("--ps-lagrangian-input"); !v.empty()) {
        std::string file;                                            // (a path with blanks)
        for (const auto& t : v) file += (file.empty() ? "" : " ") + t;
        d["lagrangian"] = "separate";
        d["lagrangian_file"] = std::filesystem::absolute(file).generic_string();
    }
    d["stream_twins"] = rec.stream_twins();
    d["density_weighted"] = rec.density_weighted();
    d["dim"] = rec.dim();
    d["periodic"] = std::find(w.begin(), w.end(), "--periodic") != w.end();
    if (const auto v = numbers("--input-format"); v.size() == 1) d["input_type"] = int64_t(v[0].as_double());
    if (const auto v = numbers("--mpc-unit"); v.size() == 1) d["mpc_unit"] = v[0];
    for (const auto& [option, key] : {std::pair<const char*, const char*>{"--box", "box"}, {"--grid-window", "window"}})
        if (const auto v = numbers(option); !v.empty()) d[key] = v;
    if (const auto v = after("--ps-elements"); v.size() == 1) d["elements"] = v[0];
    if (std::find(w.begin(), w.end(), "--ps-lattice-ids") != w.end()) d["lattice_sites"] = "ids";
    for (const auto& [option, key] : {std::pair<const char*, const char*>{"--ps-lattice-tiles", "lattice_tiles"}, {"--ps-subdivide", "subdivide"}})
        if (const auto v = numbers(option); v.size() == 1) d[key] = int64_t(v[0].as_double());
    if (const auto v = numbers("--ps-smooth-sites"); v.size() == 1) d["smooth_sites"] = v[0];
    if (rec.has("--ps-starts-as-given")) d["starts_as_given"] = true;
    try {
        const json::object now = jobs::CustomSpec::from_dict(d).settings_sidecar();
        const auto there = runlog::custom_settings(rec);
        bool same = bool(there);
        for (const char* k : {"input_file", "mpc_unit", "box_mpc", "window", "dim"}) {
            const json::value *a = now.if_contains(k), *b = there ? there->if_contains(k) : nullptr;
            same = same && a && b && *a == *b;
        }
        for (const char* k : {"elements", "smooth_sites", "starts_as_given"}) {      // (the same particles, cut in another way)
            const json::value *a = now.if_contains(k), *b = there ? there->if_contains(k) : nullptr;
            same = same && (a && b ? *a == *b : !a && !b);
        }
        if (!same) write_text_atomic(root + ".gui.json", py_json_dumps(now, 1) + "\n");
    } catch (const std::exception& e) {
        std::cerr << "Warning: " << root << ".gui.json not written: " << e.what() << std::endl;
    }
}

void supersede_earlier_run(const std::string& root) { Driver().supersede_earlier(root); }

// the steps after a good run of the program itself (an own file: CustomSpec::steps), with the drivers' knobs
int run_after(const std::string& repo, const std::vector<std::string>& a) {
    if (a.size() != 2 || (a[0] != "ps" && a[0] != "dtfe")) {
        std::cerr << "usage: lamina run after ps|dtfe OUTPUT_ROOT\n";
        return 2;
    }
    Driver d;
    d.repo = repo;
    d.ps = a[0] == "ps";
    d.DATA_DIR = dir_name(a[1]);
    d.GRID_SIZE = envd("GRID_SIZE", "512");
    d.FIELDS = env("FIELDS");
    d.MEAN_FIELD_GRIDS = envd("MEAN_FIELD_GRIDS", "1");
    d.MEAN_FIELD_EXTRA = env("MEAN_FIELD_EXTRA");
    d.TNG_FIELDS = env("TNG_FIELDS");
    d.EXPLORE_TABLES = env("EXPLORE_TABLES");
    d.COARSE_GRIDS = envd("COARSE_GRIDS", "1");
    d.BRICK_GRIDS = envd("BRICK_GRIDS", "1");
    d.VOIDS = envd("VOIDS", "1");
    d.KEEP_TESSELLATION = envd("KEEP_TESSELLATION", "0");
    d.TESSELLATION_FOLDER = env("TESSELLATION_FOLDER");
    for (std::string* k : {&d.MEAN_FIELD_GRIDS, &d.COARSE_GRIDS, &d.VOIDS, &d.KEEP_TESSELLATION}) knob_bool(*k);
    try {
        d.mean_field_extra_check();
        d.tng_fields_check();
        d.explore_tables_check();
        d.brick_grids_check();
        const bool timed = integer_ge(d.GRID_SIZE, 1);
        describe_own_run(a[1]);
        d.supersede_earlier(a[1]);
        d.contract_start();
        if (d.ps) d.ps_after(a[1], timed);
        else d.dtfe_after(a[1], timed);
        d.check_stop();
    } catch (const Stop& s) {
        return s.code;
    }
    return 0;
}

// 'program 2>&1 | lamina split-log FILE', the program with LAMINA_SPLIT_LOG=1: its whole log into FILE, the short one on
// the screen
int run_split_log(int argc, char** argv) {
    if (argc != 2 || argv[1][0] == '-') {
        const std::string opt = argc == 2 ? argv[1] : "";
        const bool help = opt == "-h" || opt == "--help";
        (help ? std::cout : std::cerr) << "lamina split-log FILE\n\n"
                                          "The end of a run's pipe: its short log on the screen, the whole one in FILE:\n"
                                          "LAMINA_SPLIT_LOG=1 ./PS-DTFE ... 2>&1 | ./lamina split-log FILE" << std::endl;
        return help ? 0 : 2;
    }
    const int log = ::open(argv[1], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    bool ok = true;                 // (as tee: the screen goes on without a file that cannot be written)
    const auto check = [&](bool done) {
        if (ok && !done) err(std::string("lamina split-log: ") + argv[1] + ": " + std::strerror(errno));
        ok = ok && done;
    };
    check(log >= 0);
    splitLog::Reader logs;
    char buf[65536];
    for (ssize_t n; (n = ::read(0, buf, sizeof buf)) > 0 || (n < 0 && errno == EINTR);) {
        if (n < 0) continue;
        logs.read({buf, size_t(n)});
        if (ok) check(write_all(log, logs.whole.data(), logs.whole.size()));
        write_all(1, logs.brief.data(), logs.brief.size());
    }
    if (log >= 0) check(::close(log) == 0);
    return ok ? 0 : 1;
}

int run_run(int argc, char** argv) {
    lamina_setlocale_env(LC_CTYPE);
    lamina_setlocale_env(LC_COLLATE);
    const std::string help =
        "lamina run ps|dtfe [--as NAME] [--dry-run] [--] [driver options] [snapshot ...]\n"
        "lamina run pipeline [--as NAME] [--dry-run]\n"
        "lamina run after ps|dtfe OUTPUT_ROOT   (the steps after a run, for a run of the program itself; knobs: GRID_SIZE,\n"
        "                                       FIELDS and those of the steps)\n"
        "lamina run settings CMD | same-settings HAVE WANT   (the pipeline's settings test, for the checks)\n\n"
        "The batch drivers scripts/run_ps_dtfe.sh (ps) and scripts/run_dtfe.sh (dtfe), with their options and knobs\n"
        "('lamina run ps --help' lists the options), and scripts/run_ps_pipeline.sh (pipeline; its knobs are\n"
        "environment variables): runs a batch, or plans it as a dry run (DRY_RUN=1, or --dry-run). The scripts\n"
        "are wrappers of this: they hand it their arguments.\n\n"
        "  --as NAME   the script this stands in for: the name its usage line and option errors give, its --help\n"
        "  --dry-run   the same as DRY_RUN=1\n"
        "  --          ends these options (the rest is the driver's)";
    std::vector<std::string> a(argv + 1, argv + argc);
    if (a.empty() || a[0] == "-h" || a[0] == "--help") {
        (a.empty() ? std::cerr : std::cout) << help << std::endl;
        return a.empty() ? 2 : 0;
    }
    // the pipeline's test of a run log's command against a planned one, on its own (tests/run_scripts_check.sh):
    // 'settings CMD' prints the command's grid-changing options, one per line; 'same-settings HAVE WANT' exits 0
    // when grids made with the settings HAVE serve the settings WANT, 1 when not
    if (a[0] == "settings" && a.size() == 2) {
        std::cout << run_settings(a[1]) << '\n';
        return 0;
    }
    if (a[0] == "same-settings" && a.size() == 3) return same_settings(a[1], a[2]) ? 0 : 1;
    const std::string self = self_exe_path();
    const std::string repo = env("LAMINA_REPO").empty() ? (self.empty() ? std::string(".") : dir_name(self)) : env("LAMINA_REPO");
    if (a[0] == "after") return run_after(repo, {a.begin() + 1, a.end()});
    Driver d;
    const bool pipeline = a[0] == "pipeline";
    if (a[0] == "ps") d.ps = true;
    else if (a[0] == "dtfe") d.ps = false;
    else if (!pipeline) {
        std::cerr << "lamina run: unknown driver '" << a[0] << "' (ps, dtfe, pipeline or after)\n" << help << std::endl;
        return 2;
    }
    size_t i = 1;
    d.as = "lamina run " + a[0];
    for (;;) {
        if (i + 1 < a.size() && a[i] == "--as") {
            d.as = a[i + 1];
            i += 2;
        } else if (i < a.size() && a[i] == "--dry-run") {
            setenv("DRY_RUN", "1", 1);
            i++;
        } else if (i < a.size() && a[i] == "--") {
            i++;
            break;
        } else {
            break;
        }
    }
    d.repo = repo;
    d.DATA_ROOT = env("LAMINA_DATA_ROOT");
    d.SIMULATION = env("LAMINA_SIM");
    d.CALLER_PADDING = env("PADDING");
    d.GRID_SIZE = envd("GRID_SIZE", "512");
    d.PADDING = envd("PADDING", "50");
    d.DTFE_GPU = env("LAMINA_GPU");
    d.SPACE_CHECK = envd("SPACE_CHECK", "1");
    knob_bool(d.SPACE_CHECK);
    const std::vector<std::string> rest(a.begin() + long(i), a.end());
    if (pipeline) {
        Pipeline p;
        p.d = d;
        p.as = d.as;
        p.script_dir = script_dir_of(d.as, d.repo);
        struct sigaction sa {};
        sa.sa_handler = pipeline_on_int;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGINT, &sa, nullptr);
        try {
            return p.main(rest);
        } catch (const Stop& s) {
            return s.code;
        }
    }
    int rc;
    try {
        rc = d.ps ? d.run_ps(rest) : d.run_dtfe(rest);
    } catch (const Stop& s) {
        rc = s.code;
    }
    d.at_exit();
    return rc;
}

}  // namespace lamina
