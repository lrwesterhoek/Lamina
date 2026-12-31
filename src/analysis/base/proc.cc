#include "proc.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include "../../posix_compat.h"
#include "../../env_knobs.h"
#ifndef _WIN32
#include <poll.h>
#endif
#ifndef _WIN32
#include <spawn.h>
#endif
#ifndef _WIN32
#include <sys/wait.h>
#endif
#include <thread>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef _WIN32
extern char** environ;   // (Windows: the C runtime's, a macro)
#endif

namespace lamina {

volatile std::sig_atomic_t g_interrupted = 0;

namespace {

void on_sigint(int) { g_interrupted = 1; }
bool g_flagged = false;                       // install_interrupt_flag() ran

// Before a read that may block: until there is something to read, or a Ctrl-C. One that comes while no call is blocked (between
// two lines, say) only sets the flag: a read after it would wait for the child's next output, or never look at the flag
void wait_to_read(int fd) {
    while (g_flagged && fd >= 0) {
        if (g_interrupted) throw Interrupted();
        struct pollfd pf {fd, POLLIN, 0};
        const int r = ::poll(&pf, 1, 200);
        if (r > 0 || (r < 0 && errno != EINTR)) return;
    }
}

// One child is started at a time: started between another's pipe() and its fcntl(), it would inherit the pipe, and the end
// of the other's output would be seen only once both have ended
std::mutex g_starting;

void cloexec_pipe(int fds[2]) {
    if (pipe(fds) != 0) throw std::runtime_error(std::string("cannot make a pipe: ") + std::strerror(errno));
    for (int i = 0; i < 2; i++) fcntl(fds[i], F_SETFD, FD_CLOEXEC);
}

int returncode_of(int status) {
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return -WTERMSIG(status);
    return status;
}

}  // namespace

void install_interrupt_flag() {
    struct sigaction sa {};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;                       // no SA_RESTART: a blocked call returns EINTR
    sigaction(SIGINT, &sa, nullptr);
    g_flagged = true;
#ifdef _WIN32
    set_waitpid_interrupt(&g_interrupted);   // (Windows interrupts no blocked call)
#endif
}

void ignore_sigpipe() {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);           // (Windows has no SIGPIPE: a write to a closed pipe fails)
#endif
}

Child::Child(const ChildSpec& spec) {
    std::lock_guard<std::mutex> one(g_starting);
    int in_p[2] = {-1, -1}, out_p[2] = {-1, -1}, err_p[2] = {-1, -1};
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&fa);
    posix_spawnattr_init(&attr);
    auto cleanup = [&] {
        posix_spawn_file_actions_destroy(&fa);
        posix_spawnattr_destroy(&attr);
    };
    try {
        if (spec.pipe_stdin) {
            cloexec_pipe(in_p);
            posix_spawn_file_actions_adddup2(&fa, in_p[0], 0);
        }
        if (spec.pipe_stdout) {
            cloexec_pipe(out_p);
            posix_spawn_file_actions_adddup2(&fa, out_p[1], 1);
        } else if (spec.stdout_devnull) {
            posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
        }
        if (spec.pipe_stderr) {
            cloexec_pipe(err_p);
            posix_spawn_file_actions_adddup2(&fa, err_p[1], 2);
        } else if (spec.stderr_to_stdout && spec.pipe_stdout) posix_spawn_file_actions_adddup2(&fa, out_p[1], 2);
        else if (spec.stderr_fd >= 0) posix_spawn_file_actions_adddup2(&fa, spec.stderr_fd, 2);
        else if (spec.stderr_devnull) posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
        // the child starts with every signal at its default and none blocked (Python's restore_signals)
        sigset_t def, none;
        sigemptyset(&def);
        for (int s : {SIGPIPE, SIGINT, SIGTERM, SIGHUP, SIGXFSZ, SIGQUIT}) sigaddset(&def, s);
        sigemptyset(&none);
        posix_spawnattr_setsigdefault(&attr, &def);
        posix_spawnattr_setsigmask(&attr, &none);
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK);

        std::vector<char*> av;
        for (const auto& a : spec.argv) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        std::vector<char*> ev;
        char** envp = environ;
        if (spec.env) {
            for (const auto& e : *spec.env) ev.push_back(const_cast<char*>(e.c_str()));
            ev.push_back(nullptr);
            envp = ev.data();
        }
        const int rc = spec.search_path ? posix_spawnp(&pid_, av[0], &fa, &attr, av.data(), envp)
                                        : posix_spawn(&pid_, av[0], &fa, &attr, av.data(), envp);
        if (rc != 0) {
            pid_ = -1;
            throw std::runtime_error("[Errno " + std::to_string(rc) + "] " + std::strerror(rc) + ": '" + spec.argv[0] + "'");
        }
    } catch (...) {
        for (int fd : {in_p[0], in_p[1], out_p[0], out_p[1], err_p[0], err_p[1]})
            if (fd >= 0) ::close(fd);
        cleanup();
        throw;
    }
    cleanup();
    if (spec.pipe_stdin) {
        ::close(in_p[0]);
        in_ = in_p[1];
    }
    if (spec.pipe_stdout) {
        ::close(out_p[1]);
        out_ = out_p[0];
    }
    if (spec.pipe_stderr) {
        ::close(err_p[1]);
        err_ = err_p[0];
    }
}

Child::Child(Child&& o) noexcept { *this = std::move(o); }

Child& Child::operator=(Child&& o) noexcept {
    if (this != &o) {
        close_in();
        close_out();
        close_err();
        pid_ = o.pid_;
        in_ = o.in_;
        out_ = o.out_;
        err_ = o.err_;
        rc_ = o.rc_;
        buf_ = std::move(o.buf_);
        pos_ = o.pos_;
        eof_ = o.eof_;
        pending_cr_ = o.pending_cr_;
        o.pid_ = -1;
        o.in_ = o.out_ = o.err_ = -1;
    }
    return *this;
}

Child::~Child() {
    close_in();
    close_out();
    close_err();
}

void Child::close_in() {
    if (in_ >= 0) ::close(in_);
    in_ = -1;
}

void Child::close_out() {
    if (out_ >= 0) ::close(out_);
    out_ = -1;
}

void Child::close_err() {
    if (err_ >= 0) ::close(err_);
    err_ = -1;
}

std::optional<int> Child::poll() {
    if (rc_ || pid_ < 0) return rc_;
    int st = 0;
    const pid_t r = waitpid(pid_, &st, WNOHANG);
    if (r == pid_) rc_ = returncode_of(st);
    return rc_;
}

int Child::wait() {
    if (rc_ || pid_ < 0) return rc_.value_or(0);
    for (;;) {
        int st = 0;
        const pid_t r = waitpid(pid_, &st, 0);
        if (r == pid_) {
            rc_ = returncode_of(st);
            return *rc_;
        }
        if (r < 0 && errno == EINTR) {
            if (g_interrupted) throw Interrupted();
            continue;
        }
        rc_ = -1;
        return *rc_;
    }
}

std::optional<int> Child::wait_for(double seconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!poll()) {
        if (std::chrono::steady_clock::now() >= end) return std::nullopt;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return rc_;
}

void Child::signal(int sig) {
    if (pid_ > 0 && !poll()) ::kill(pid_, sig);
}

bool Child::read_exact(void* buf, size_t n, size_t* got_out) {
    char* p = static_cast<char*>(buf);
    size_t got = 0;
    // what read_line() buffered comes first
    while (got < n && pos_ < buf_.size()) p[got++] = buf_[pos_++];
    while (got < n) {
        wait_to_read(out_);
        const ssize_t k = ::read(out_, p + got, n - got);
        if (k > 0) {
            got += size_t(k);
            continue;
        }
        if (k < 0 && errno == EINTR) {
            if (g_interrupted) throw Interrupted();
            continue;
        }
        break;
    }
    if (got_out) *got_out = got;
    return got == n;
}

bool Child::write_all(const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n) {
        const ssize_t k = ::write(in_, p, n);
        if (k > 0) {
            p += k;
            n -= size_t(k);
            continue;
        }
        if (k < 0 && errno == EINTR) {
            if (g_interrupted) throw Interrupted();
            continue;
        }
        return false;
    }
    return true;
}

bool Child::read_line(std::string& line) {
    line.clear();
    for (;;) {
        while (pos_ < buf_.size()) {
            const char c = buf_[pos_++];
            if (pending_cr_) {
                pending_cr_ = false;
                if (c == '\n') continue;           // the '\n' of a '\r\n' that ended the last line
            }
            if (c == '\r') {
                pending_cr_ = true;
                line += '\n';
                return true;
            }
            line += c;
            if (c == '\n') return true;
        }
        if (eof_) return !line.empty();
        wait_to_read(out_);
        buf_.assign(65536, '\0');
        pos_ = 0;
        ssize_t k;
        for (;;) {
            k = ::read(out_, buf_.data(), buf_.size());
            if (k < 0 && errno == EINTR) {
                if (g_interrupted) {
                    buf_.clear();
                    throw Interrupted();
                }
                continue;
            }
            break;
        }
        if (k <= 0) {
            eof_ = true;
            buf_.clear();
        } else {
            buf_.resize(size_t(k));
        }
    }
}

std::string which(const std::string& name) {
#ifdef _WIN32
    return spawn_resolve(name, true);                   // %PATH% (';'), '.exe' added
#else
    if (name.find('/') != std::string::npos) {
        struct stat st {};
        return stat(name.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(name.c_str(), X_OK) == 0 ? name : "";
    }
    const char* path = std::getenv("PATH");
    std::string p = path ? path : "/usr/bin:/bin";
    size_t i = 0;
    while (i <= p.size()) {
        size_t j = p.find(':', i);
        if (j == std::string::npos) j = p.size();
        const std::string dir = j > i ? p.substr(i, j - i) : ".";
        const std::string cand = dir + "/" + name;
        struct stat st {};
        if (stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(cand.c_str(), X_OK) == 0) return cand;
        i = j + 1;
    }
    return "";
#endif
}

std::string self_exe_path() {
    char buf[PATH_MAX];
#ifdef _WIN32
    (void)buf;
    return windows_self_exe();
#elif defined(__APPLE__)
    uint32_t size = sizeof buf;
    if (_NSGetExecutablePath(buf, &size) != 0) return "";
    char real[PATH_MAX];
    return realpath(buf, real) ? std::string(real) : std::string(buf);
#else
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return "";
    buf[n] = 0;
    return buf;
#endif
}

bool in_appimage() {
    const char* dir = std::getenv("APPDIR");
    if (!std::getenv("APPIMAGE") || !dir || !*dir) return false;
    std::error_code ec;
    const std::string top = std::filesystem::canonical(dir, ec).generic_string() + "/";
    return !ec && self_exe_path().rfind(top, 0) == 0;
}

std::optional<std::string> run_capture(const std::vector<std::string>& argv, double timeout, bool any_exit) {
#ifdef _WIN32
    if (!argv.empty() && argv[0] == "ps") {               // (no ps on Windows: the process table, as ps prints it)
        std::string out;
        return ps_emulate(argv, out) == 0 ? std::optional<std::string>(out) : std::nullopt;
    }
#endif
    // LAMINA_DEBUG_CAPTURE=1: one stderr line per call (how it ended, the exit status, the bytes read; tests)
    static const bool debug = Env::flag("LAMINA_DEBUG_CAPTURE");
    const auto t0 = std::chrono::steady_clock::now();
    auto note = [&](const char* how, int status, size_t bytes, int err) {
        if (!debug) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "run_capture: %s: %s, status %d, %zu bytes, errno %d, %.0f ms\n",
                     argv.empty() ? "" : argv[0].c_str(), how, status, bytes, err, ms);
    };
    try {
        ChildSpec spec;
        spec.argv = argv;
        spec.search_path = true;
        spec.pipe_stdout = true;
        spec.stderr_devnull = true;
        Child c(spec);
        std::string out;
        const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
        char b[4096];
        const char* how = "end of output";
        int read_errno = 0;
        for (;;) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count();
            if (left <= 0) {
                c.signal(SIGKILL);
                c.wait();
                note("timed out", -1, out.size(), 0);
                return std::nullopt;
            }
            struct pollfd pf {c.out_fd(), POLLIN, 0};
            const int r = ::poll(&pf, 1, int(left));
            if (r < 0 && errno == EINTR) {
                if (g_interrupted) {
                    c.signal(SIGKILL);
                    c.wait();
                    throw Interrupted();
                }
                continue;
            }
            if (r == 0) continue;
            const ssize_t k = ::read(c.out_fd(), b, sizeof b);
            if (k > 0) out.append(b, size_t(k));
            else if (k == 0 || errno != EINTR) {
                if (k < 0) how = "read error", read_errno = errno;
                break;
            }
        }
        c.close_out();
        const int status = c.wait();
        note(how, status, out.size(), read_errno);
        if (status != 0 && !any_exit) return std::nullopt;
        return out;
    } catch (const Interrupted&) {
        throw;
    } catch (const std::exception& e) {
        if (debug) std::fprintf(stderr, "run_capture: %s: could not start (%s)\n", argv.empty() ? "" : argv[0].c_str(), e.what());
        return std::nullopt;
    }
}

}  // namespace lamina
