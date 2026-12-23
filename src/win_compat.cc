// Windows (MinGW-w64) implementations of the POSIX calls declared in posix_compat.h, linked into every program
// (DTFE, PS-DTFE, libDTFE, lamina, lamina-app) on Windows only. Paths are UTF-8 (the programs' manifest sets the
// UTF-8 code page; the wide Win32 calls here convert explicitly, so they hold on older Windows as well).
//
// At start-up (before main) every program also: puts stdin, stdout and stderr in binary mode and makes binary the
// default of open() and fopen() (as on Unix: '\n' stays '\n'), writes UTF-8 to a console, and listens for the stop
// requests kill() sends (an event per signal named for the pid: Local\lamina-sig<N>-<pid>), so the Stop of the app
// or of 'lamina run' runs the program's SIGTERM / SIGINT handler exactly as the Unix signal would.
#ifdef _WIN32

#include "posix_compat.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <map>
#include <mutex>
#include <vector>
#include <string>

namespace {

std::wstring wide(const char* s) {
    if (!s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    w.resize(size_t(n - 1));
    return w;
}

std::string narrow(const wchar_t* w) {
    if (!w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.resize(size_t(n - 1));
    return s;
}

void set_errno_from_win(DWORD e) {
    switch (e) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND: errno = ENOENT; break;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION: errno = EACCES; break;
        case ERROR_INVALID_HANDLE: errno = EBADF; break;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY: errno = ENOMEM; break;
        case ERROR_HANDLE_EOF: errno = 0; break;
        case ERROR_DISK_FULL: errno = ENOSPC; break;
        case ERROR_LOCK_VIOLATION: errno = EWOULDBLOCK; break;
        case ERROR_INVALID_PARAMETER: errno = EINVAL; break;
        default: errno = EIO; break;
    }
}

HANDLE os_handle(int fd) {
    const intptr_t h = _get_osfhandle(fd);
    return h == -1 ? INVALID_HANDLE_VALUE : reinterpret_cast<HANDLE>(h);
}

// ---- signals: the handlers sigaction() set (by number); the C runtime keeps its own for SIGINT / SIGTERM too
constexpr int kMaxSig = 32;
std::atomic<void (*)(int)> g_handlers[kMaxSig];

std::wstring sig_event_name(int sig, unsigned long pid) {
    return L"Local\\lamina-sig" + std::to_wstring(sig) + L"-" + std::to_wstring(pid);
}

void run_handler(int sig) {
    void (*h)(int) = (sig > 0 && sig < kMaxSig) ? g_handlers[sig].load() : nullptr;
    if (!h && (sig == SIGINT || sig == SIGTERM)) {
        // a handler set with std::signal(): read it by swapping it out and back
        h = std::signal(sig, SIG_IGN);
        if (h != SIG_IGN && h != SIG_ERR) std::signal(sig, h);
    }
    if (h == SIG_IGN) return;
    if (!h || h == SIG_DFL || h == SIG_ERR) {
        std::fflush(nullptr);
        TerminateProcess(GetCurrentProcess(), UINT(128 + sig));
        return;
    }
    h(sig);
}

// Waits for a stop signal of another Lamina program. A plain Windows thread, not a std::thread, that does nothing but wait: a very
// short run (--version) can end while the thread is still starting, and Windows then kills it; a std::thread was at that moment
// registering itself with winpthreads, whose lock it left behind, and the end of the program (libgomp) waited for that lock forever.
HANDLE g_stop_event[3];
const int g_stop_sig[3] = {SIGINT, SIGTERM, SIGHUP};

DWORD WINAPI stop_listener(LPVOID) {
    for (;;) {
        const DWORD r = WaitForMultipleObjects(3, g_stop_event, FALSE, INFINITE);
        if (r < WAIT_OBJECT_0 + 3) run_handler(g_stop_sig[r - WAIT_OBJECT_0]);
        else return 0;
    }
}

void start_stop_listener() {
    for (int i = 0; i < 3; i++) {
        g_stop_event[i] = CreateEventW(nullptr, FALSE, FALSE, sig_event_name(g_stop_sig[i], GetCurrentProcessId()).c_str());
        if (!g_stop_event[i]) return;
    }
    if (HANDLE t = CreateThread(nullptr, 0, stop_listener, nullptr, 0, nullptr)) CloseHandle(t);
}

struct WinStart {
    WinStart() {
#ifdef __AVX2__
        // a build for x86-64-v3 (the release's) on a processor without AVX2 would die on its first AVX2 instruction
        // with no word; say why instead (Windows 10 and later report the feature as 40)
        if (!IsProcessorFeaturePresent(40)) {
            const char* msg = "Lamina needs a processor with AVX2 (an x86 PC from about 2015 or later); this one has none.";
            std::fputs(msg, stderr);
            std::fputs("\n", stderr);
            if (!GetConsoleWindow()) MessageBoxA(nullptr, msg, "Lamina", MB_OK | MB_ICONERROR);
            ExitProcess(1);
        }
#endif
        _setmode(0, _O_BINARY);
        _setmode(1, _O_BINARY);
        _setmode(2, _O_BINARY);
        _fmode = _O_BINARY;
        SetConsoleOutputCP(CP_UTF8);
        // HOME: what the code (and every program it starts) takes as the home folder, with '/' separators (as every
        // path lamina prints); Windows sets USERPROFILE, MSYS2's or Git's bash HOME as well
        {
            const wchar_t* hv = _wgetenv(L"HOME");
            const wchar_t* up = _wgetenv(L"USERPROFILE");
            std::wstring h = hv && *hv ? hv : up && *up ? up : L"";
            if (!h.empty()) {
                for (wchar_t& c : h)
                    if (c == L'\\') c = L'/';
                _wputenv_s(L"HOME", h.c_str());
            }
        }
        start_stop_listener();
    }
};
WinStart g_win_start __attribute__((init_priority(101)));

// ---- children: the process handle of each pid posix_spawn started (for waitpid), and the signal kill() ended one with
std::mutex g_child_mu;
std::map<long, HANDLE> g_children;
std::map<long, int> g_killed;
volatile std::sig_atomic_t* g_wait_interrupt = nullptr;

std::wstring quote_arg(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) return a;
    std::wstring r = L"\"";
    for (auto it = a.begin();; ++it) {
        size_t bs = 0;
        while (it != a.end() && *it == L'\\') {
            ++it;
            ++bs;
        }
        if (it == a.end()) {
            r.append(bs * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            r.append(bs * 2 + 1, L'\\');
            r.push_back(L'"');
        } else {
            r.append(bs, L'\\');
            r.push_back(*it);
        }
    }
    r.push_back(L'"');
    return r;
}

bool is_regular_file(const std::string& p) {
    const DWORD a = GetFileAttributesW(wide(p.c_str()).c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool ends_with_ci(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; i++)
        if (std::tolower((unsigned char)s[s.size() - n + i]) != std::tolower((unsigned char)suf[i])) return false;
    return true;
}

std::string dir_of(const std::string& p) {
    const size_t c = p.find_last_of("/\\");
    return c == std::string::npos ? std::string(".") : p.substr(0, c);
}

// 'exec "${LAMINA_BIN}" run <kind> --as "$0"' in a scripts/run_*.sh wrapper: <kind>, else ''
std::string wrapper_kind(const std::string& script) {
    FILE* f = _wfopen(wide(script.c_str()).c_str(), L"rb");
    if (!f) return "";
    std::string text(65536, '\0');
    text.resize(std::fread(text.data(), 1, text.size(), f));
    std::fclose(f);
    const std::string key = "exec \"${LAMINA_BIN}\" run ";
    const size_t at = text.find(key);
    if (at == std::string::npos) return "";
    size_t e = at + key.size();
    std::string kind;
    while (e < text.size() && (std::isalnum((unsigned char)text[e]) || text[e] == '_' || text[e] == '-')) kind += text[e++];
    return text.compare(e, 9, " --as \"$0") == 0 ? kind : "";
}

}  // namespace

extern "C++" {

std::string spawn_resolve(const std::string& file, bool search) {
    auto pick = [](const std::string& c) -> std::string {
        if (is_regular_file(c)) return c;
        if (!ends_with_ci(c, ".exe") && is_regular_file(c + ".exe")) return c + ".exe";
        return "";
    };
    if (file.find_first_of("/\\:") != std::string::npos || !search) return pick(file);
    std::string path;
    if (const char* p = std::getenv("PATH")) path = p;
    size_t i = 0;
    while (i <= path.size()) {
        size_t j = path.find(';', i);
        if (j == std::string::npos) j = path.size();
        if (j > i) {
            const std::string r = pick(path.substr(i, j - i) + "/" + file);
            if (!r.empty()) return r;
        }
        i = j + 1;
    }
    return "";
}

void set_waitpid_interrupt(volatile std::sig_atomic_t* flag) { g_wait_interrupt = flag; }

int posix_spawn_file_actions_init(posix_spawn_file_actions_t* fa) {
    for (int i = 0; i < 3; i++) fa->fd_from[i] = -1, fa->devnull[i] = 0;
    return 0;
}

int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* fa, int fd, int newfd) {
    if (newfd < 0 || newfd > 2) return EINVAL;
    fa->fd_from[newfd] = fd;
    fa->devnull[newfd] = 0;
    return 0;
}

int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t* fa, int newfd, const char* path, int, int) {
    if (newfd < 0 || newfd > 2) return EINVAL;
    if (std::strcmp(path, "/dev/null") != 0 && _stricmp(path, "NUL") != 0) return ENOTSUP;
    fa->devnull[newfd] = 1;
    fa->fd_from[newfd] = -1;
    return 0;
}

namespace {
int spawn_impl(pid_t* pid, const char* file, bool search, const posix_spawn_file_actions_t* fa, char* const argv[],
               char* const envp[]) {
    std::vector<std::string> args;
    for (char* const* a = argv; a && *a; ++a) args.emplace_back(*a);
    if (args.empty()) return EINVAL;
    std::string exe = spawn_resolve(file, search);
    if (exe.empty()) return ENOENT;
    std::vector<std::pair<std::string, std::string>> env_set;
    // a '#!' script under another name (a stand-in program): bash runs it, as exec would elsewhere
    auto shebang = [](const std::string& f) {
        char two[2] = {0, 0};
        if (FILE* fp = _wfopen(wide(f.c_str()).c_str(), L"rb")) {
            const size_t n = std::fread(two, 1, 2, fp);
            std::fclose(fp);
            return n == 2 && two[0] == '#' && two[1] == '!';
        }
        return false;
    };
    if (ends_with_ci(exe, ".sh") || (!ends_with_ci(exe, ".exe") && shebang(exe))) {
        const std::string kind = wrapper_kind(exe);
        if (!kind.empty()) {
            const std::string repo = dir_of(dir_of(exe));
            const char* lb = std::getenv("LAMINA_BIN");
            const std::string lamina = spawn_resolve(lb && *lb ? lb : repo + "/lamina", false);
            if (lamina.empty()) return ENOENT;
            std::vector<std::string> n = {lamina, "run", kind, "--as", args[0], "--"};
            n.insert(n.end(), args.begin() + 1, args.end());
            args = n;
            exe = lamina;
            env_set.emplace_back("LAMINA_REPO", repo);
        } else {
            const std::string bash = spawn_resolve("bash", true);
            if (bash.empty()) return ENOEXEC;   // a bash script, and no bash (Git for Windows) on the PATH
            args.insert(args.begin(), bash);
            exe = bash;
        }
    }
    std::wstring cmd;
    for (size_t i = 0; i < args.size(); i++) cmd += (i ? L" " : L"") + quote_arg(wide(args[i].c_str()));

    // the environment block: envp (or ours), with env_set on top
    std::vector<std::string> env;
    if (envp) {
        for (char* const* e = envp; *e; ++e) env.emplace_back(*e);
    } else {
        wchar_t* blk = GetEnvironmentStringsW();
        for (wchar_t* e = blk; e && *e; e += wcslen(e) + 1) env.push_back(narrow(e));
        if (blk) FreeEnvironmentStringsW(blk);
    }
    for (const auto& [k, v] : env_set) {
        bool done = false;
        for (auto& e : env)
            if (_strnicmp(e.c_str(), (k + "=").c_str(), k.size() + 1) == 0) e = k + "=" + v, done = true;
        if (!done) env.push_back(k + "=" + v);
    }
    std::wstring block;
    for (const auto& e : env) {
        block += wide(e.c_str());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');

    // the three standard handles, inheritable duplicates (and only those are inherited)
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE std3[3] = {nullptr, nullptr, nullptr};
    const DWORD which[3] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
    auto cleanup = [&] {
        for (HANDLE& h : std3)
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h), h = nullptr;
    };
    for (int i = 0; i < 3; i++) {
        HANDLE src = INVALID_HANDLE_VALUE;
        if (fa && fa->fd_from[i] >= 0) src = os_handle(fa->fd_from[i]);
        else if (!(fa && fa->devnull[i])) src = GetStdHandle(which[i]);
        if (src && src != INVALID_HANDLE_VALUE &&
            DuplicateHandle(GetCurrentProcess(), src, GetCurrentProcess(), &std3[i], 0, TRUE, DUPLICATE_SAME_ACCESS))
            continue;
        std3[i] = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0,
                              nullptr);
    }
    SIZE_T sz = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &sz);
    std::vector<char> attr_buf(sz);
    auto* al = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    InitializeProcThreadAttributeList(al, 1, 0, &sz);
    HANDLE list[3];
    int nl = 0;
    for (HANDLE h : std3)
        if (h && h != INVALID_HANDLE_VALUE) list[nl++] = h;
    UpdateProcThreadAttribute(al, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, list, nl * sizeof(HANDLE), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = std3[0];
    si.StartupInfo.hStdOutput = std3[1];
    si.StartupInfo.hStdError = std3[2];
    si.lpAttributeList = al;
    PROCESS_INFORMATION pi{};
    // a console program started from the app (which has no console) gets none of its own, so no window opens
    const DWORD flags = CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | (GetConsoleWindow() ? 0 : CREATE_NO_WINDOW);
    std::wstring cmd_mut = cmd;
    const BOOL ok = CreateProcessW(wide(exe.c_str()).c_str(), cmd_mut.data(), nullptr, nullptr, TRUE, flags, block.data(),
                                   nullptr, &si.StartupInfo, &pi);
    const DWORD err = GetLastError();
    DeleteProcThreadAttributeList(al);
    cleanup();
    if (!ok) {
        set_errno_from_win(err);
        return errno ? errno : ENOEXEC;
    }
    CloseHandle(pi.hThread);
    {
        std::lock_guard<std::mutex> lk(g_child_mu);
        g_children[long(pi.dwProcessId)] = pi.hProcess;
    }
    if (pid) *pid = pid_t(pi.dwProcessId);
    return 0;
}
}  // namespace

int posix_spawn(pid_t* pid, const char* path, const posix_spawn_file_actions_t* fa, const posix_spawnattr_t*,
                char* const argv[], char* const envp[]) {
    return spawn_impl(pid, path, false, fa, argv, envp);
}

int posix_spawnp(pid_t* pid, const char* file, const posix_spawn_file_actions_t* fa, const posix_spawnattr_t*,
                 char* const argv[], char* const envp[]) {
    return spawn_impl(pid, file, true, fa, argv, envp);
}

namespace {
thread_local long t_last_waited_kb = -1;
}

long lamina_last_waited_maxrss_kb() { return t_last_waited_kb; }

pid_t waitpid(pid_t pid, int* status, int options) {
    HANDLE h = nullptr;
    bool ours = false;
    {
        std::lock_guard<std::mutex> lk(g_child_mu);
        auto it = g_children.find(long(pid));
        if (it != g_children.end()) h = it->second, ours = true;
    }
    if (!h) h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
    if (!h) {
        errno = ECHILD;
        return -1;
    }
    for (;;) {
        const DWORD r = WaitForSingleObject(h, (options & WNOHANG) ? 0 : 100);
        if (r == WAIT_OBJECT_0) break;
        if (r == WAIT_TIMEOUT) {
            if (options & WNOHANG) {
                if (!ours) CloseHandle(h);
                return 0;
            }
            if (g_wait_interrupt && *g_wait_interrupt) {
                if (!ours) CloseHandle(h);
                errno = EINTR;
                return -1;
            }
            continue;
        }
        if (!ours) CloseHandle(h);
        errno = ECHILD;
        return -1;
    }
    DWORD code = 0;
    GetExitCodeProcess(h, &code);
    {   // the child's peak working set, for lamina_last_waited_maxrss_kb (GNU time's 'Maximum resident set size')
        PROCESS_MEMORY_COUNTERS pmc;
        t_last_waited_kb = K32GetProcessMemoryInfo(h, &pmc, sizeof pmc) ? long(pmc.PeakWorkingSetSize / 1024) : -1;
    }
    int killed = 0;
    {
        std::lock_guard<std::mutex> lk(g_child_mu);
        g_children.erase(long(pid));
        if (auto k = g_killed.find(long(pid)); k != g_killed.end()) killed = k->second, g_killed.erase(k);
    }
    CloseHandle(h);
    int st;
    if (killed && code == DWORD(128 + killed)) st = killed;
    else if (code >= 0xC0000000u) st = code == 0xC0000409u ? SIGABRT : SIGSEGV;
    else st = int(code & 0xff) << 8;
    if (status) *status = st;
    return pid;
}

int poll(struct pollfd* fds, unsigned long n, int timeout_ms) {
    const ULONGLONG end = GetTickCount64() + ULONGLONG(timeout_ms < 0 ? 0 : timeout_ms);
    for (;;) {
        int ready = 0;
        for (unsigned long i = 0; i < n; i++) {
            fds[i].revents = 0;
            HANDLE h = os_handle(fds[i].fd);
            DWORD avail = 0;
            if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) fds[i].revents = POLLHUP | (fds[i].events & POLLIN);
            else if (avail > 0) fds[i].revents = fds[i].events & POLLIN;
            if (fds[i].revents) ready++;
        }
        if (ready) return ready;
        if (timeout_ms >= 0 && GetTickCount64() >= end) return 0;
        if (g_wait_interrupt && *g_wait_interrupt) {
            errno = EINTR;
            return -1;
        }
        Sleep(5);
    }
}

namespace {
struct timespec ts_of(const FILETIME& f);

struct PsRow {
    long pid = 0, ppid = 0;
    std::string comm, args;
    long long rss_kb = -1;
    int64_t start_unix = 0;
};

std::string unix_path(std::string p) {
    for (char& c : p)
        if (c == '\\') c = '/';
    if (ends_with_ci(p, ".exe")) p.resize(p.size() - 4);
    return p;
}

// the command line of another process (Windows 8.1+: ProcessCommandLineInformation)
std::string command_line_of(HANDLE h) {
    using NtQIP = LONG(WINAPI*)(HANDLE, int, PVOID, ULONG, PULONG);
    static NtQIP q = reinterpret_cast<NtQIP>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationProcess")));
    if (!q) return "";
    ULONG need = 0;
    q(h, 60, nullptr, 0, &need);
    if (!need) return "";
    std::vector<char> buf(need + 16);
    if (q(h, 60, buf.data(), ULONG(buf.size()), &need) != 0) return "";
    struct US {
        USHORT Length, MaximumLength;
        PWSTR Buffer;
    };
    const US* us = reinterpret_cast<const US*>(buf.data());
    if (!us->Buffer || !us->Length) return "";
    const std::wstring cl(us->Buffer, us->Length / sizeof(wchar_t));
    int argc = 0;
    LPWSTR* av = CommandLineToArgvW(cl.c_str(), &argc);
    if (!av) return narrow(cl.c_str());
    std::string out;
    for (int i = 0; i < argc; i++) {
        std::string a = narrow(av[i]);
        if (i == 0) a = unix_path(a);
        out += (i ? " " : "") + a;
    }
    LocalFree(av);
    return out;
}

std::vector<PsRow> process_table() {
    std::vector<PsRow> rows;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return rows;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
        PsRow r;
        r.pid = long(pe.th32ProcessID);
        r.ppid = long(pe.th32ParentProcessID);
        r.comm = unix_path(narrow(pe.szExeFile));
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, FALSE, pe.th32ProcessID);
        if (!h) h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
        if (h) {
            wchar_t path[32768];
            DWORD n = DWORD(sizeof path / sizeof path[0]);
            if (QueryFullProcessImageNameW(h, 0, path, &n)) r.comm = unix_path(narrow(path));
            r.args = command_line_of(h);
            PROCESS_MEMORY_COUNTERS pmc;
            if (K32GetProcessMemoryInfo(h, &pmc, sizeof pmc)) r.rss_kb = (long long)(pmc.WorkingSetSize / 1024);
            FILETIME c, e, k, u;
            if (GetProcessTimes(h, &c, &e, &k, &u)) r.start_unix = int64_t(ts_of(c).tv_sec);
            CloseHandle(h);
        }
        if (r.args.empty()) r.args = r.comm;
        rows.push_back(std::move(r));
    }
    CloseHandle(snap);
    return rows;
}
}  // namespace

int ps_emulate(const std::vector<std::string>& argv, std::string& out) {
    out.clear();
    bool all = false;
    std::vector<long> pids;
    std::vector<std::string> fields;
    auto add_list = [](const std::string& s, auto&& f) {
        size_t i = 0;
        while (i <= s.size()) {
            size_t j = s.find_first_of(", ", i);
            if (j == std::string::npos) j = s.size();
            if (j > i) f(s.substr(i, j - i));
            i = j + 1;
        }
    };
    for (size_t i = 1; i < argv.size(); i++) {
        const std::string& a = argv[i];
        if (a == "-A" || a == "-e" || a == "ax") all = true;
        else if ((a == "-p" || a == "-o") && i + 1 < argv.size()) {
            const std::string v = argv[++i];
            if (a == "-p") add_list(v, [&](const std::string& x) { pids.push_back(std::atol(x.c_str())); });
            else add_list(v, [&](std::string x) {
                     if (!x.empty() && x.back() == '=') x.pop_back();
                     fields.push_back(x);
                 });
        }
    }
    if (fields.empty()) fields = {"pid", "args"};
    const int64_t now = int64_t(std::time(nullptr));
    int matched = 0;
    for (const PsRow& r : process_table()) {
        if (!all && !pids.empty() && std::find(pids.begin(), pids.end(), r.pid) == pids.end()) continue;
        if (!all && pids.empty() && r.pid != long(GetCurrentProcessId())) continue;
        matched++;
        std::string line;
        for (size_t f = 0; f < fields.size(); f++) {
            std::string v;
            const std::string& k = fields[f];
            if (k == "pid") v = std::to_string(r.pid);
            else if (k == "ppid") v = std::to_string(r.ppid);
            else if (k == "rss") v = std::to_string(r.rss_kb < 0 ? 0 : r.rss_kb);
            else if (k == "comm") v = r.comm;
            else if (k == "args" || k == "command") v = r.args;
            else if (k == "etime") {
                int64_t t = r.start_unix ? std::max<int64_t>(0, now - r.start_unix) : 0;
                const int64_t d = t / 86400, h = t / 3600 % 24, m = t / 60 % 60, sec = t % 60;
                char b[48];
                if (d) std::snprintf(b, sizeof b, "%lld-%02lld:%02lld:%02lld", (long long)d, (long long)h, (long long)m, (long long)sec);
                else if (h) std::snprintf(b, sizeof b, "%02lld:%02lld:%02lld", (long long)h, (long long)m, (long long)sec);
                else std::snprintf(b, sizeof b, "%02lld:%02lld", (long long)m, (long long)sec);
                v = b;
            } else if (k == "lstart") {
                const time_t t = time_t(r.start_unix);
                struct tm tm;
                localtime_s(&tm, &t);
                char b[64];
                std::strftime(b, sizeof b, "%a %b %d %H:%M:%S %Y", &tm);
                if (b[8] == '0') b[8] = ' ';   // %e
                v = b;
            }
            line += (f ? " " : "") + v;
        }
        out += line + "\n";
    }
    return (!all && !pids.empty() && matched == 0) ? 1 : 0;
}

std::string windows_self_exe() {
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(nullptr, buf, DWORD(sizeof buf / sizeof buf[0]));
    if (n == 0 || n >= sizeof buf / sizeof buf[0]) return "";
    std::string s = narrow(buf);
    for (char& c : s)
        if (c == '\\') c = '/';
    return s;
}

int sigaction(int sig, const struct sigaction* act, struct sigaction* old) {
    if (sig <= 0 || sig >= kMaxSig) {
        errno = EINVAL;
        return -1;
    }
    void (*prev)(int) = g_handlers[sig].load();
    if (act) {
        g_handlers[sig] = act->sa_handler;
        if (sig == SIGINT || sig == SIGTERM || sig == SIGABRT) {
            void (*crt)(int) = std::signal(sig, act->sa_handler);
            if (!prev) prev = crt;
        }
    }
    if (old) {
        old->sa_handler = prev ? prev : SIG_DFL;
        old->sa_mask = 0;
        old->sa_flags = 0;
    }
    return 0;
}

int kill(pid_t pid, int sig) {
    if (pid <= 0) {
        errno = EINVAL;
        return -1;
    }
    const DWORD id = DWORD(pid);
    if (sig == 0) {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id);
        if (!h) {
            errno = GetLastError() == ERROR_ACCESS_DENIED ? EPERM : ESRCH;
            return -1;
        }
        DWORD code = 0;
        const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
        CloseHandle(h);
        if (alive) return 0;
        errno = ESRCH;
        return -1;
    }
    if (sig != SIGKILL) {
        if (HANDLE ev = OpenEventW(EVENT_MODIFY_STATE, FALSE, sig_event_name(sig, id).c_str())) {
            const BOOL ok = SetEvent(ev);
            CloseHandle(ev);
            if (ok) return 0;
        }
    }
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, id);
    if (!h) {
        errno = GetLastError() == ERROR_ACCESS_DENIED ? EPERM : ESRCH;
        return -1;
    }
    {
        std::lock_guard<std::mutex> lk(g_child_mu);
        if (g_children.count(long(pid))) g_killed[long(pid)] = sig;
    }
    const BOOL ok = TerminateProcess(h, UINT(128 + sig));
    CloseHandle(h);
    if (!ok) {
        errno = EPERM;
        return -1;
    }
    return 0;
}

long parent_pid_of(long pid) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return -1;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    long ppid = -1;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe))
        if (long(pe.th32ProcessID) == pid) {
            ppid = long(pe.th32ParentProcessID);
            break;
        }
    CloseHandle(snap);
    return ppid;
}

// ---- files

namespace {
struct timespec ts_of(const FILETIME& f) {
    // 100 ns ticks since 1601-01-01 -> the Unix epoch
    const int64_t t = int64_t((uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime) - 116444736000000000LL;
    struct timespec ts;
    ts.tv_sec = time_t(t >= 0 ? t / 10000000 : -((-t + 9999999) / 10000000));
    ts.tv_nsec = long((t - int64_t(ts.tv_sec) * 10000000) * 100);
    return ts;
}
FILETIME filetime_of(const struct timespec& ts) {
    const uint64_t t = uint64_t(int64_t(ts.tv_sec) * 10000000 + ts.tv_nsec / 100 + 116444736000000000LL);
    FILETIME f;
    f.dwLowDateTime = DWORD(t & 0xffffffffu);
    f.dwHighDateTime = DWORD(t >> 32);
    return f;
}
void fill_from(struct lamina_stat* st, const struct _stat64& c) {
    st->st_dev = c.st_dev;
    st->st_ino = c.st_ino;
    st->st_mode = c.st_mode;
    st->st_nlink = c.st_nlink;
    st->st_uid = c.st_uid;
    st->st_gid = c.st_gid;
    st->st_rdev = c.st_rdev;
    st->st_size = c.st_size;
}
}  // namespace

int lamina_stat(const char* path, struct lamina_stat* st) {
    const std::wstring w = wide(path);
    struct _stat64 c;
    if (_wstat64(w.c_str(), &c) != 0) return -1;
    std::memset(st, 0, sizeof *st);
    fill_from(st, c);
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (GetFileAttributesExW(w.c_str(), GetFileExInfoStandard, &a)) {
        st->st_atim = ts_of(a.ftLastAccessTime);
        st->st_mtim = ts_of(a.ftLastWriteTime);
        st->st_ctim = ts_of(a.ftCreationTime);
    }
    return 0;
}

int lamina_fstat(int fd, struct lamina_stat* st) {
    struct _stat64 c;
    if (_fstat64(fd, &c) != 0) return -1;
    std::memset(st, 0, sizeof *st);
    fill_from(st, c);
    FILETIME cr, ac, wr;
    if (GetFileTime(os_handle(fd), &cr, &ac, &wr)) {
        st->st_atim = ts_of(ac);
        st->st_mtim = ts_of(wr);
        st->st_ctim = ts_of(cr);
    }
    return 0;
}

int utimensat(int, const char* path, const struct timespec times[2], int) {
    HANDLE h = CreateFileW(wide(path).c_str(), FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_errno_from_win(GetLastError());
        return -1;
    }
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    FILETIME a = now, m = now;
    const FILETIME* pa = &a;
    const FILETIME* pm = &m;
    if (times) {
        if (times[0].tv_nsec == UTIME_OMIT) pa = nullptr;
        else if (times[0].tv_nsec != UTIME_NOW) a = filetime_of(times[0]);
        if (times[1].tv_nsec == UTIME_OMIT) pm = nullptr;
        else if (times[1].tv_nsec != UTIME_NOW) m = filetime_of(times[1]);
    }
    const BOOL ok = SetFileTime(h, nullptr, pa, pm);
    CloseHandle(h);
    if (!ok) {
        set_errno_from_win(GetLastError());
        return -1;
    }
    return 0;
}

ssize_t pread(int fd, void* buf, size_t n, off_t offset) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    char* p = static_cast<char*>(buf);
    size_t got = 0;
    while (got < n) {
        const DWORD want = DWORD(std::min<size_t>(n - got, size_t(1) << 30));
        OVERLAPPED ov{};
        const uint64_t at = uint64_t(offset) + got;
        ov.Offset = DWORD(at & 0xffffffffu);
        ov.OffsetHigh = DWORD(at >> 32);
        DWORD k = 0;
        if (!ReadFile(h, p + got, want, &k, &ov)) {
            const DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) break;
            if (got) break;
            set_errno_from_win(e);
            return -1;
        }
        if (k == 0) break;
        got += k;
        if (k < want) break;
    }
    return ssize_t(got);
}

ssize_t pwrite(int fd, const void* buf, size_t n, off_t offset) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    const char* p = static_cast<const char*>(buf);
    size_t put = 0;
    while (put < n) {
        const DWORD want = DWORD(std::min<size_t>(n - put, size_t(1) << 30));
        OVERLAPPED ov{};
        const uint64_t at = uint64_t(offset) + put;
        ov.Offset = DWORD(at & 0xffffffffu);
        ov.OffsetHigh = DWORD(at >> 32);
        DWORD k = 0;
        if (!WriteFile(h, p + put, want, &k, &ov)) {
            if (put) break;
            set_errno_from_win(GetLastError());
            return -1;
        }
        put += k;
        if (k < want) break;
    }
    return ssize_t(put);
}

char* realpath(const char* path, char* resolved) {
    const std::wstring w = wide(path);
    HANDLE h = CreateFileW(w.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_errno_from_win(GetLastError());
        return nullptr;
    }
    wchar_t buf[32768];
    const DWORD n = GetFinalPathNameByHandleW(h, buf, DWORD(sizeof buf / sizeof buf[0]), FILE_NAME_NORMALIZED);
    CloseHandle(h);
    if (n == 0 || n >= sizeof buf / sizeof buf[0]) {
        errno = ENAMETOOLONG;
        return nullptr;
    }
    std::wstring r(buf, n);
    if (r.rfind(L"\\\\?\\UNC\\", 0) == 0) r = L"\\\\" + r.substr(8);
    else if (r.rfind(L"\\\\?\\", 0) == 0) r = r.substr(4);
    std::string s = narrow(r.c_str());
    for (char& c : s)
        if (c == '\\') c = '/';
    if (!resolved) return _strdup(s.c_str());
    if (s.size() >= PATH_MAX) {
        errno = ENAMETOOLONG;
        return nullptr;
    }
    std::memcpy(resolved, s.c_str(), s.size() + 1);
    return resolved;
}

namespace {
// fills the trailing 'XXXXXX' (before a suffix of 'suffixlen' bytes) with random letters
bool fill_template(char* tmpl, int suffixlen) {
    const size_t len = std::strlen(tmpl);
    if (len < size_t(6 + suffixlen)) return false;
    char* x = tmpl + len - suffixlen - 6;
    if (std::strncmp(x, "XXXXXX", 6) != 0) return false;
    static const char abc[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    static std::atomic<unsigned long long> counter{GetTickCount64() ^ (unsigned long long)GetCurrentProcessId() << 32};
    unsigned long long v = counter.fetch_add(0x9E3779B97F4A7C15ull) * 6364136223846793005ull + 1442695040888963407ull;
    for (int i = 0; i < 6; i++) {
        x[i] = abc[v % 62];
        v /= 62;
    }
    return true;
}
}  // namespace

char* mkdtemp(char* tmpl) {
    for (int tries = 0; tries < 100; tries++) {
        if (!fill_template(tmpl, 0)) {
            errno = EINVAL;
            return nullptr;
        }
        if (::_mkdir(tmpl) == 0) return tmpl;
        if (errno != EEXIST) return nullptr;
        std::memcpy(tmpl + std::strlen(tmpl) - 6, "XXXXXX", 6);
    }
    return nullptr;
}

static int open_template(char* tmpl, int suffixlen, int flags) {
    const size_t len = std::strlen(tmpl);
    for (int tries = 0; tries < 100; tries++) {
        if (!fill_template(tmpl, suffixlen)) {
            errno = EINVAL;
            return -1;
        }
        const int fd = ::_open(tmpl, _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY | flags, _S_IREAD | _S_IWRITE);
        if (fd >= 0) return fd;
        if (errno != EEXIST) return -1;
        std::memcpy(tmpl + len - suffixlen - 6, "XXXXXX", 6);
    }
    return -1;
}

int mkstemps(char* tmpl, int suffixlen) { return open_template(tmpl, suffixlen, 0); }

int lamina_mkstemp_unlinked(char* tmpl) { return open_template(tmpl, 0, _O_TEMPORARY); }   // (deleted on close)

ssize_t readlink(const char*, char*, size_t) {
    errno = EINVAL;
    return -1;
}

int flock(int fd, int op) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    OVERLAPPED ov{};
    if (op & LOCK_UN) {
        if (UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov)) return 0;
        set_errno_from_win(GetLastError());
        return -1;
    }
    DWORD flags = (op & LOCK_EX) ? LOCKFILE_EXCLUSIVE_LOCK : 0;
    if (op & LOCK_NB) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (LockFileEx(h, flags, 0, MAXDWORD, MAXDWORD, &ov)) return 0;
    const DWORD e = GetLastError();
    errno = (e == ERROR_LOCK_VIOLATION || e == ERROR_IO_PENDING) ? EWOULDBLOCK : EIO;
    return -1;
}

void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t offset) {
    if (len == 0 || (flags & MAP_FIXED) || addr) {
        errno = (len == 0) ? EINVAL : ENOTSUP;
        return MAP_FAILED;
    }
    if (flags & MAP_ANON) {
        void* p = VirtualAlloc(nullptr, len, MEM_RESERVE | MEM_COMMIT, (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY);
        if (!p) {
            errno = ENOMEM;
            return MAP_FAILED;
        }
        return p;
    }
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return MAP_FAILED;
    }
    const bool write = prot & PROT_WRITE, priv = flags & MAP_PRIVATE;
    const DWORD page = write ? (priv ? PAGE_WRITECOPY : PAGE_READWRITE) : PAGE_READONLY;
    const DWORD access = write ? (priv ? FILE_MAP_COPY : FILE_MAP_WRITE) : FILE_MAP_READ;
    HANDLE m = CreateFileMappingW(h, nullptr, page, 0, 0, nullptr);
    if (!m) {
        set_errno_from_win(GetLastError());
        return MAP_FAILED;
    }
    const uint64_t off = uint64_t(offset);
    void* p = MapViewOfFile(m, access, DWORD(off >> 32), DWORD(off & 0xffffffffu), len);
    const DWORD e = GetLastError();
    CloseHandle(m);   // the view keeps the mapping alive
    if (!p) {
        set_errno_from_win(e);
        return MAP_FAILED;
    }
    return p;
}

int munmap(void* addr, size_t) {
    if (UnmapViewOfFile(addr)) return 0;
    if (VirtualFree(addr, 0, MEM_RELEASE)) return 0;
    errno = EINVAL;
    return -1;
}

int statvfs(const char* path, struct statvfs* out) {
    std::wstring w = wide(path);
    ULARGE_INTEGER avail{}, total{}, free{};
    // GetDiskFreeSpaceEx wants a folder: a file's folder, or the nearest one that exists, answers for it
    for (;;) {
        if (GetDiskFreeSpaceExW(w.c_str(), &avail, &total, &free)) break;
        const size_t cut = w.find_last_of(L"/\\");
        if (cut == std::wstring::npos || cut == 0) {
            set_errno_from_win(GetLastError());
            return -1;
        }
        w.resize(cut == 2 && w[1] == L':' ? 3 : cut);   // keep 'C:\'
    }
    std::memset(out, 0, sizeof *out);
    out->f_bsize = out->f_frsize = 1;
    out->f_blocks = total.QuadPart;
    out->f_bfree = free.QuadPart;
    out->f_bavail = avail.QuadPart;
    out->f_namemax = 255;
    return 0;
}

long sysconf(int name) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    switch (name) {
        case _SC_PAGESIZE: return long(si.dwPageSize);
        case _SC_NPROCESSORS_CONF:
        case _SC_NPROCESSORS_ONLN: return long(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
        case _SC_PHYS_PAGES: {
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof ms;
            if (!GlobalMemoryStatusEx(&ms)) return -1;
            return long(ms.ullTotalPhys / si.dwPageSize);
        }
        default: errno = EINVAL; return -1;
    }
}

int getrusage(int who, struct rusage* ru) {
    std::memset(ru, 0, sizeof *ru);
    if (who != RUSAGE_SELF) return 0;
    FILETIME c, e, k, u;
    if (GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) {
        auto tv = [](const FILETIME& f, struct timeval& t) {
            const uint64_t v = (uint64_t(f.dwHighDateTime) << 32 | f.dwLowDateTime) / 10;   // microseconds
            t.tv_sec = long(v / 1000000);
            t.tv_usec = long(v % 1000000);
        };
        tv(u, ru->ru_utime);
        tv(k, ru->ru_stime);
    }
    PROCESS_MEMORY_COUNTERS pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) ru->ru_maxrss = long(pmc.PeakWorkingSetSize / 1024);
    return 0;
}

double resident_bytes_self() {
    PROCESS_MEMORY_COUNTERS pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return double(pmc.WorkingSetSize);
    return -1.;
}

double available_physical_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? double(ms.ullAvailPhys) : -1.;
}

int setpriority(int, int, int prio) {
    const DWORD cls = prio >= 15 ? IDLE_PRIORITY_CLASS : prio > 0 ? BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS;
    if (SetPriorityClass(GetCurrentProcess(), cls)) return 0;
    errno = EPERM;
    return -1;
}

int setenv(const char* name, const char* value, int overwrite) {
    if (!name || !*name || std::strchr(name, '=')) {
        errno = EINVAL;
        return -1;
    }
    if (!overwrite && std::getenv(name)) return 0;
    // (an empty value removes the name: Windows keeps no empty variables in the C runtime's table)
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}

int unsetenv(const char* name) { return _putenv_s(name, "") == 0 ? 0 : -1; }

time_t timegm(struct tm* tm) { return _mkgmtime(tm); }

int lamina_rename(const char* from, const char* to) {
    const std::wstring a = wide(from), b = wide(to);
    for (int attempt = 0;; attempt++) {
        if (MoveFileExW(a.c_str(), b.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) return 0;
        const DWORD e = GetLastError();
        // a scanner or indexer holding 'to' for a moment: try again for up to ~1 s, as a POSIX rename never fails so
        if ((e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION) && attempt < 50) {
            Sleep(20);
            continue;
        }
        set_errno_from_win(e);
        return -1;
    }
}

int lamina_remove(const char* path) {
    const std::wstring w = wide(path);
    for (int attempt = 0;; attempt++) {
        if (DeleteFileW(w.c_str())) return 0;
        const DWORD e = GetLastError();
        if ((e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION) && attempt < 50) {
            Sleep(20);
            continue;
        }
        set_errno_from_win(e);
        return -1;
    }
}

void* lamina_map_scratch(const char* path, size_t size, void** handle) {
    const std::wstring w = wide(path);
    HANDLE fh = CreateFileW(w.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        set_errno_from_win(GetLastError());
        return nullptr;
    }
    const uint64_t s64 = size;
    HANDLE section = CreateFileMappingW(fh, nullptr, PAGE_READWRITE, DWORD(s64 >> 32), DWORD(s64 & 0xffffffffu), nullptr);
    void* p = section ? MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, size) : nullptr;
    if (!p) set_errno_from_win(GetLastError());
    if (section) CloseHandle(section);   // (the view keeps it)
    if (!p) {
        CloseHandle(fh);
        return nullptr;
    }
    *handle = fh;
    return p;
}

void lamina_unmap_scratch(void* p, void* handle) {
    UnmapViewOfFile(p);
    if (handle) CloseHandle(HANDLE(handle));
}

char* getcwd(char* buf, size_t size) {
    wchar_t w[32768];
    if (!_wgetcwd(w, int(sizeof w / sizeof w[0]))) return nullptr;
    std::string s = narrow(w);
    for (char& c : s)
        if (c == '\\') c = '/';
    if (!buf) return _strdup(s.c_str());
    if (s.size() + 1 > size) {
        errno = ERANGE;
        return nullptr;
    }
    std::memcpy(buf, s.c_str(), s.size() + 1);
    return buf;
}

const char* setlocale_from_env(int category) {
    const char* names[] = {"LC_ALL", category == LC_COLLATE ? "LC_COLLATE" : "LC_CTYPE", "LANG"};
    std::string v;
    for (const char* n : names)
        if (const char* e = std::getenv(n); e && *e) {
            v = e;
            break;
        }
    std::string low;
    for (char c : v) low += char(std::tolower(static_cast<unsigned char>(c)));
    if (low.find("utf-8") != std::string::npos || low.find("utf8") != std::string::npos)
        return std::setlocale(category, ".UTF-8");
    // C, POSIX, unset, or a name the runtime has no use for: the C locale (POSIX's own when nothing is set)
    return std::setlocale(category, "C");
}

const struct passwd* getpwuid(int) {
    static std::string home;
    static struct passwd pw;
    if (home.empty()) {
        if (const char* h = std::getenv("USERPROFILE"); h && *h) home = h;
        else {
            const char* d = std::getenv("HOMEDRIVE");
            const char* p = std::getenv("HOMEPATH");
            home = std::string(d ? d : "C:") + (p ? p : "\\");
        }
        for (char& c : home)
            if (c == '\\') c = '/';
    }
    pw.pw_dir = home.c_str();
    return &pw;
}

}  // extern "C++"

#endif  // _WIN32
