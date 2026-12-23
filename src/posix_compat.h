// The POSIX calls Lamina's programs use, on every platform. On macOS and Linux this header only includes the
// system's own headers. On Windows (MinGW-w64 GCC, MSYS2's UCRT64 toolchain) it declares what the C runtime lacks,
// implemented in src/win_compat.cc with the Win32 API: positioned reads and writes, read-only file mappings, file
// locks, free disk space, memory and processor counts, environment edits, process checks and stops, and the
// sigaction subset the programs set (a plain signal() underneath). The builds define _FILE_OFFSET_BITS=64, so off_t,
// lseek and stat are 64-bit there as well.
#pragma once

// the null device, for open()
#ifdef _WIN32
#define LAMINA_DEVNULL "NUL"
#else
#define LAMINA_DEVNULL "/dev/null"
#endif

#ifndef _WIN32

#include <pwd.h>
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#else  // _WIN32

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <direct.h>
#include <dirent.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

// names a MinGW runtime may declare too (mingw-w64 12 has mkdtemp and mkstemp in stdlib.h): ours go by a prefix, so
// either runtime builds (the runtime's headers are in by now, so they keep their own declarations)
#define pread lamina_pread
#define pwrite lamina_pwrite
#define realpath lamina_realpath
#define mkdtemp lamina_mkdtemp
#define mkstemps lamina_mkstemps
#define setenv lamina_setenv
#define unsetenv lamina_unsetenv
#define timegm lamina_timegm
#define getcwd lamina_getcwd

#ifndef _SIGSET_T_DEFINED_LAMINA
#define _SIGSET_T_DEFINED_LAMINA
typedef _sigset_t sigset_t;
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 0                     // handles are not inherited unless asked (CreateProcess bInheritHandles)
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef F_SETFD
#define F_SETFD 2
#endif
#ifndef FD_CLOEXEC
#define FD_CLOEXEC 1
#endif
#ifndef S_ISLNK
#define S_ISLNK(m) 0
#endif

// signals Windows does not have: the Linux numbers, so the 128 + N exit codes and messages read the same. Windows
// never raises them; kill() with SIGTERM or SIGKILL stops a process (see below).
#ifndef SIGHUP
#define SIGHUP 1
#endif
#ifndef SIGQUIT
#define SIGQUIT 3
#endif
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifndef SIGUSR1
#define SIGUSR1 10
#endif
#ifndef SIGUSR2
#define SIGUSR2 12
#endif
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGALRM
#define SIGALRM 14
#endif
#ifndef SIGXFSZ
#define SIGXFSZ 25
#endif
#ifndef SIGTRAP
#define SIGTRAP 5
#endif
#ifndef SIGBUS
#define SIGBUS 7
#endif
#ifndef SIGXCPU
#define SIGXCPU 24
#endif

extern "C++" {

// ---- sigaction: the handler only (no masks, no SA_* flags; a blocked call is not interrupted on Windows)
struct sigaction {
    void (*sa_handler)(int);
    sigset_t sa_mask;
    int sa_flags;
};
inline int sigemptyset(sigset_t* s) { *s = 0; return 0; }
inline int sigaddset(sigset_t* s, int n) { *s |= sigset_t(1) << n; return 0; }
int sigaction(int sig, const struct sigaction* act, struct sigaction* old);

// ---- stat with nanosecond times (st_mtim / st_atim / st_ctim, and st_mtime as their seconds, as glibc has them):
// 'struct stat', stat() and fstat() name these on Windows (the C runtime's own count seconds only)
#undef stat
#undef fstat
struct lamina_stat {
    _dev_t st_dev;
    _ino_t st_ino;
    unsigned short st_mode;
    short st_nlink;
    short st_uid;
    short st_gid;
    _dev_t st_rdev;
    int64_t st_size;
    struct timespec st_atim, st_mtim, st_ctim;
};
int lamina_stat(const char* path, struct lamina_stat* st);
int lamina_fstat(int fd, struct lamina_stat* st);
#define stat lamina_stat
#define fstat lamina_fstat
#define st_atime st_atim.tv_sec
#define st_mtime st_mtim.tv_sec
#define st_ctime st_ctim.tv_sec
#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif
#ifndef UTIME_OMIT
#define UTIME_NOW ((1l << 30) - 1l)
#define UTIME_OMIT ((1l << 30) - 2l)
#endif
int utimensat(int dirfd, const char* path, const struct timespec times[2], int flags);   // dirfd: AT_FDCWD only

// ---- processes. kill(pid, 0): 0 when the process lives (errno ESRCH when not). kill(pid, SIGTERM / SIGINT /
// SIGHUP): a Lamina program (DTFE, PS-DTFE, lamina, lamina-app) gets the signal's handler run, as on Unix (it
// listens on an event named for its pid, win_compat.cc); any other program is stopped (TerminateProcess, exit code
// 128 + sig). SIGKILL always terminates.
int kill(pid_t pid, int sig);
// the process id of the parent of 'pid' (-1 when gone), and whether 'pid' lives
long parent_pid_of(long pid);

// ---- posix_spawn / waitpid, as the programs use them: the child's stdin, stdout and stderr dup2'd from our
// descriptors or opened on /dev/null (NUL), every other handle left out; argv[0] searched in %PATH% by posix_spawnp,
// '.exe' added where the name has none, and Lamina's scripts/run_*.sh wrappers ('exec lamina run <kind> --as "$0"')
// started as that lamina command (no bash on Windows). The signal attributes are accepted and do nothing.
// waitpid's status reads as on Linux: WIFEXITED with the exit code, or WIFSIGNALED when kill() terminated it or it
// crashed (an NTSTATUS exit code: SIGSEGV, SIGABRT for a fast-fail).
struct posix_spawn_file_actions_t {
    int fd_from[3];      // per child fd 0..2: our descriptor to dup2 (-1: none)
    int devnull[3];      // 1: open /dev/null there
};
struct posix_spawnattr_t {
    int flags;
};
#define POSIX_SPAWN_SETSIGDEF 0x04
#define POSIX_SPAWN_SETSIGMASK 0x08
int posix_spawn_file_actions_init(posix_spawn_file_actions_t* fa);
inline int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t*) { return 0; }
int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* fa, int fd, int newfd);
int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t* fa, int newfd, const char* path, int oflag, int mode);
inline int posix_spawnattr_init(posix_spawnattr_t* a) { a->flags = 0; return 0; }
inline int posix_spawnattr_destroy(posix_spawnattr_t*) { return 0; }
inline int posix_spawnattr_setsigdefault(posix_spawnattr_t*, const sigset_t*) { return 0; }
inline int posix_spawnattr_setsigmask(posix_spawnattr_t*, const sigset_t*) { return 0; }
inline int posix_spawnattr_setflags(posix_spawnattr_t* a, short f) { a->flags = f; return 0; }
int posix_spawn(pid_t* pid, const char* path, const posix_spawn_file_actions_t* fa, const posix_spawnattr_t* attr,
                char* const argv[], char* const envp[]);
int posix_spawnp(pid_t* pid, const char* file, const posix_spawn_file_actions_t* fa, const posix_spawnattr_t* attr,
                 char* const argv[], char* const envp[]);
#define WNOHANG 1
#define WIFEXITED(s) (((s) & 0x7f) == 0)
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
#define WIFSIGNALED(s) (((s) & 0x7f) != 0)
#define WTERMSIG(s) ((s) & 0x7f)
pid_t waitpid(pid_t pid, int* status, int options);
// the program posix_spawnp would start for 'file' ('' when none): %PATH%, '.exe'
std::string spawn_resolve(const std::string& file, bool search);
// a blocking waitpid returns -1 / EINTR once *flag is set (Windows interrupts no call on Ctrl-C: proc.cc sets it)
void set_waitpid_interrupt(volatile std::sig_atomic_t* flag);

// 'ps' (Windows has none): the output of 'ps [-A] [-ww] [-p PID[,PID...]] -o FIELD=[,FIELD=...]' for the fields
// pid, ppid, rss (KB), etime, lstart, comm and args, from the process table; the exit status as ps's (1: no -p match)
int ps_emulate(const std::vector<std::string>& argv, std::string& out);

// poll() on pipe descriptors (POLLIN only): readable when bytes wait or the writer has closed
#define POLLIN 0x0001
#define POLLHUP 0x0010
struct pollfd {
    int fd;
    short events;
    short revents;
};
int poll(struct pollfd* fds, unsigned long n, int timeout_ms);

// pipe(): CRT descriptors, binary, not inherited; fcntl(F_SETFD, FD_CLOEXEC) is then a no-op
inline int pipe(int fds[2]) { return _pipe(fds, 1 << 16, _O_BINARY | _O_NOINHERIT); }
inline int fcntl(int, int, ...) { return 0; }

// access(X_OK): Windows has no execute bit and the C runtime rejects the mode; X_OK asks that the file exists
#undef X_OK
#define X_OK 0

// this program's own path (GetModuleFileName), '/' separators
std::string windows_self_exe();

// ---- files
ssize_t pread(int fd, void* buf, size_t n, off_t offset);
ssize_t pwrite(int fd, const void* buf, size_t n, off_t offset);
inline int fsync(int fd) { return _commit(fd); }
inline int mkdir(const char* path, int /*mode*/) { return ::_mkdir(path); }
char* realpath(const char* path, char* resolved);   // resolved: PATH_MAX bytes, or nullptr (malloc'd)
char* mkdtemp(char* tmpl);
int mkstemps(char* tmpl, int suffixlen);
inline int lstat(const char* path, struct stat* st) { return stat(path, st); }
ssize_t readlink(const char* path, char* buf, size_t n);  // -1, EINVAL: Windows links are not followed here

#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
int flock(int fd, int op);

// read-only (PROT_READ) mappings of a file: MAP_SHARED and MAP_PRIVATE map the same view. Anonymous and
// MAP_FIXED mappings are not supported (MAP_FAILED, errno ENOTSUP).
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_SHARED 1
#define MAP_PRIVATE 2
#define MAP_FIXED 0x10
#define MAP_ANON 0x20
#define MAP_ANONYMOUS MAP_ANON
#define MAP_FAILED (reinterpret_cast<void*>(-1))
#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t offset);
int munmap(void* addr, size_t len);
inline int madvise(void*, size_t, int) { return 0; }
// which pages of a mapping are in memory: not known on Windows (-1, ENOSYS)
inline int mincore(void*, size_t, unsigned char*) { errno = ENOSYS; return -1; }
inline int posix_fadvise(int, off_t, off_t, int) { return 0; }

// ---- the file system's free space (GetDiskFreeSpaceEx; f_frsize = f_bsize = 1, so blocks count bytes)
struct statvfs {
    unsigned long long f_bsize, f_frsize, f_blocks, f_bfree, f_bavail, f_files, f_ffree, f_favail;
    unsigned long f_fsid, f_flag, f_namemax;
};
int statvfs(const char* path, struct statvfs* out);

// ---- the machine
#define _SC_PAGESIZE 30
#define _SC_PAGE_SIZE _SC_PAGESIZE
#define _SC_PHYS_PAGES 85
#define _SC_NPROCESSORS_CONF 83
#define _SC_NPROCESSORS_ONLN 84
long sysconf(int name);

// getrusage(RUSAGE_SELF): user and system CPU time, ru_maxrss = the peak working set in KB (as Linux counts it)
#define RUSAGE_SELF 0
#define RUSAGE_CHILDREN (-1)
struct rusage {
    struct timeval ru_utime, ru_stime;
    long ru_maxrss;
};
int getrusage(int who, struct rusage* ru);
// the peak working set (kB) of the child this thread's last waitpid reaped, -1 when unknown (no /usr/bin/time here)
long lamina_last_waited_maxrss_kb();
// the resident set (working set) of this process in bytes, -1 when unknown
double resident_bytes_self();
// the bytes free for new allocations right now (GlobalMemoryStatusEx's available physical memory: Linux's
// MemAvailable), -1 when unknown
double available_physical_bytes();

#define PRIO_PROCESS 0
int setpriority(int which, int who, int prio);    // prio > 0: below-normal priority class (nice)
inline int nice(int inc) { return setpriority(PRIO_PROCESS, 0, inc); }

// ---- environment and users
int setenv(const char* name, const char* value, int overwrite);
int unsetenv(const char* name);
time_t timegm(struct tm* tm);
char* getcwd(char* buf, size_t size);
// --scratch-dir (scratch_alloc.cc): a new file at 'path' that deletes itself once *handle is closed, 'size' bytes
// mapped read-write (nullptr on failure); lamina_unmap_scratch unmaps it and closes the handle
void* lamina_map_scratch(const char* path, size_t size, void** handle);
void lamina_unmap_scratch(void* p, void* handle);             // with '/' between the parts, as every path Lamina writes
// LC_CTYPE / LC_COLLATE from LC_ALL, LC_<category> and LANG as POSIX reads them (the C runtime's setlocale(cat, "")
// takes the system's own locale whatever they say): C / POSIX / unset is the C locale (strcmp order, one byte a
// character), a name with UTF-8 in it the UTF-8 code page
const char* setlocale_from_env(int category);
inline int getuid() { return 0; }
struct passwd {
    const char* pw_dir;
};
const struct passwd* getpwuid(int uid);           // pw_dir: %USERPROFILE%
inline const struct passwd* getpwnam(const char*) { return nullptr; }   // (~user: not on Windows)

}  // extern "C++"

#endif  // _WIN32

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <ios>
#include <string>

// rename(2), which replaces an existing 'to' (Windows: MoveFileExW; the C runtime's rename refuses an existing 'to')
#ifdef _WIN32
int lamina_rename(const char* from, const char* to);
#else
inline int lamina_rename(const char* from, const char* to) { return std::rename(from, to); }
#endif

// remove(3) of a file (Windows: a reader holding it open for a moment, the app polling a progress sidecar or a
// virus scan, makes DeleteFile fail; tried again for up to ~1 s, as an unlink never fails so elsewhere)
#ifdef _WIN32
int lamina_remove(const char* path);
#else
inline int lamina_remove(const char* path) { return std::remove(path); }
#endif

// mkstemp(3) of a file already gone from its folder: the descriptor keeps it until it is closed or the process ends
// (Windows: _O_TEMPORARY, since an open file cannot be unlinked there); -1 and errno on failure
#ifdef _WIN32
int lamina_mkstemp_unlinked(char* tmpl);
#else
inline int lamina_mkstemp_unlinked(char* tmpl) {
    const int fd = ::mkstemp(tmpl);
    if (fd >= 0) ::unlink(tmpl);
    return fd;
}
#endif

// whether a path names its place from the root: '/...'; on Windows also 'C:/...', 'C:\...' and '\\server\...'
inline bool lamina_is_abs(const std::string& p) {
    if (!p.empty() && p[0] == '/') return true;
#ifdef _WIN32
    if (!p.empty() && p[0] == '\\') return true;
    if (p.size() >= 3 && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':' &&
        (p[2] == '/' || p[2] == '\\'))
        return true;
#endif
    return false;
}

// a path with '/' between its parts (Windows takes either; outputs, keys and messages use '/'); unchanged elsewhere
inline std::string lamina_slashes(std::string p) {
#ifdef _WIN32
    for (char& c : p)
        if (c == '\\') c = '/';
#endif
    return p;
}

// the folder for temporary files: $TMPDIR, else /tmp (on Windows %TEMP%)
inline std::string lamina_temp_folder() {
    if (const char* t = std::getenv("TMPDIR"); t && *t) return lamina_slashes(t);
#ifdef _WIN32
    if (const char* t = std::getenv("TEMP"); t && *t) return lamina_slashes(t);
#endif
    return "/tmp";
}

// a read or write of any size: on Windows a single one stops, or never returns, above 2 GB
template <class Stream>
void lamina_read(Stream& f, void* to, size_t bytes) {
    for (size_t at = 0; at < bytes && f; at += size_t(1) << 30)
        f.read(static_cast<char*>(to) + at, std::streamsize(bytes - at < (size_t(1) << 30) ? bytes - at : size_t(1) << 30));
}
template <class Stream>
void lamina_write(Stream& f, const void* from, size_t bytes) {
    for (size_t at = 0; at < bytes && f; at += size_t(1) << 30)
        f.write(static_cast<const char*>(from) + at, std::streamsize(bytes - at < (size_t(1) << 30) ? bytes - at : size_t(1) << 30));
}

// a folder without the '/' at its end, which a root keeps: '/', and on Windows 'D:/' ('D:' is the folder last used there)
inline std::string lamina_folder(std::string p) {
    while (p.size() > 1 && p.back() == '/' && !(p.size() == 3 && lamina_is_abs(p) && p[1] == ':')) p.pop_back();
    return p;
}
// a name in a folder, with one '/' between them after a root too
inline std::string lamina_in(const std::string& folder, const std::string& name) {
    return !folder.empty() && folder.back() == '/' ? folder + name : folder + "/" + name;
}

// the drive of a Windows path ('C:' of 'C:/x'), empty for any other path and elsewhere
inline std::string lamina_drive(const std::string& p) {
#ifdef _WIN32
    if (lamina_is_abs(p) && p.size() >= 2 && p[1] == ':') return p.substr(0, 2);
#endif
    (void)p;
    return {};
}

// setlocale(category, "") as POSIX reads the environment (on Windows: setlocale_from_env above)
inline const char* lamina_setlocale_env(int category) {
#ifdef _WIN32
    return setlocale_from_env(category);
#else
    return std::setlocale(category, "");
#endif
}
