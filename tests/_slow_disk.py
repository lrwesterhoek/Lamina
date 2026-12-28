"""A data disk that sleeps or fails, for lamina-app alone (a C library loaded before it; Linux with a C compiler). While the
file 'asleep' is there, at most 'longest' seconds, every file call below 'below' waits, but on the window's thread: that one is noted
instead, as the window may ask that disk nothing. Every opening of the file 'fails' gives an input/output error."""
import shutil
import subprocess
import sys
from pathlib import Path

from _harness import Skip

SOURCE = r"""#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
static const char *below, *asleep, *noted, *fails;
static size_t n_below;
static int longest;
extern char* program_invocation_short_name;
__attribute__((constructor)) static void start(void) {
    if (strcmp(program_invocation_short_name, "lamina-app")) return;
    fails = getenv("DISK_FAILS"), asleep = getenv("DISK_ASLEEP"), noted = getenv("DISK_NOTED"), below = getenv("DISK_BELOW");
    n_below = below ? strlen(below) : 0;
    longest = getenv("DISK_LONGEST") ? atoi(getenv("DISK_LONGEST")) : 0;
}
static int sleeps(void) {
    struct stat st;
    return syscall(SYS_newfstatat, AT_FDCWD, asleep, &st, 0) == 0 && time(NULL) - st.st_ctime < longest;
}
static void ask(const char* call, const char* path) {
    const int before = errno;
    if (n_below && path && !strncmp(path, below, n_below) && sleeps()) {
        if (syscall(SYS_gettid) == getpid()) {
            char line[4400];
            const int n = snprintf(line, sizeof line, "%s %s\n", call, path);
            const int f = (int)syscall(SYS_openat, AT_FDCWD, noted, O_WRONLY | O_CREAT | O_APPEND, 0644);
            if (f >= 0 && write(f, line, (size_t)n) < 0) {}
            if (f >= 0) close(f);
        } else while (sleeps()) usleep(10000);
    }
    errno = before;
}
static int failing(const char* path) {
    if (!fails || !path || strcmp(path, fails)) return 0;
    errno = EIO;
    return 1;
}
#define REAL(type, name, ...) type (*real)(__VA_ARGS__) = (type (*)(__VA_ARGS__))dlsym(RTLD_NEXT, #name)
#define OPEN(name) \
    int name(const char* p, int flags, ...) { \
        va_list a; va_start(a, flags); const int mode = flags & (O_CREAT | O_TMPFILE) ? va_arg(a, int) : 0; va_end(a); \
        REAL(int, name, const char*, int, ...); \
        ask(#name, p); \
        return failing(p) ? -1 : real(p, flags, mode); \
    }
#define OPENAT(name) \
    int name(int d, const char* p, int flags, ...) { \
        va_list a; va_start(a, flags); const int mode = flags & (O_CREAT | O_TMPFILE) ? va_arg(a, int) : 0; va_end(a); \
        REAL(int, name, int, const char*, int, ...); \
        ask(#name, p); \
        return failing(p) ? -1 : real(d, p, flags, mode); \
    }
#define FOPEN(name) \
    FILE* name(const char* p, const char* mode) { \
        REAL(FILE*, name, const char*, const char*); \
        ask(#name, p); \
        return failing(p) ? NULL : real(p, mode); \
    }
#define STAT(name, buf) \
    int name(const char* p, struct buf* st) { \
        REAL(int, name, const char*, struct buf*); \
        ask(#name, p); \
        return real(p, st); \
    }
#define STATAT(name, buf) \
    int name(int d, const char* p, struct buf* st, int flags) { \
        REAL(int, name, int, const char*, struct buf*, int); \
        ask(#name, p); \
        return real(d, p, st, flags); \
    }
OPEN(open)
OPEN(open64)
OPENAT(openat)
OPENAT(openat64)
FOPEN(fopen)
FOPEN(fopen64)
STAT(stat, stat)
STAT(stat64, stat64)
STAT(lstat, stat)
STAT(lstat64, stat64)
STAT(statvfs, statvfs)
STAT(statvfs64, statvfs64)
STATAT(fstatat, stat)
STATAT(fstatat64, stat64)
int statx(int d, const char* restrict p, int flags, unsigned mask, struct statx* restrict st) {
    REAL(int, statx, int, const char*, int, unsigned, struct statx*);
    ask("statx", p);
    return real(d, p, flags, mask, st);
}
int access(const char* p, int mode) {
    REAL(int, access, const char*, int);
    ask("access", p);
    return real(p, mode);
}
DIR* opendir(const char* p) {
    REAL(DIR*, opendir, const char*);
    ask("opendir", p);
    return real(p);
}
char* realpath(const char* restrict p, char* restrict to) {
    REAL(char*, realpath, const char*, char*);
    ask("realpath", p);
    return real(p, to);
}
"""


class SlowDisk:
    """env(): what the app starts with; asleep: the file that makes the disk sleep, 'awake' the name it has until then; noted():
    the calls that the window's thread made meanwhile."""

    def __init__(self, tmp, below, fails=None, longest=40):
        if not sys.platform.startswith("linux") or not shutil.which("cc"):
            raise Skip("a slow disk: Linux with a C compiler")
        tmp = Path(tmp)
        assert not set(" :") & set(str(tmp)), "LD_PRELOAD takes no such path"
        tmp.mkdir(parents=True, exist_ok=True)
        self.so, self.below, self.fails, self.longest = tmp / "slow_disk.so", below, fails, longest
        self.asleep, self.awake, self._noted = tmp / "asleep", tmp / "awake", tmp / "noted"
        (tmp / "slow_disk.c").write_text(SOURCE)
        subprocess.run(["cc", "-O1", "-shared", "-fPIC", "-U_FORTIFY_SOURCE", str(tmp / "slow_disk.c"), "-o", str(self.so), "-ldl"], check=True,
                       capture_output=True)
        self.reset()

    def reset(self):
        for f in (self.asleep, self._noted):
            f.unlink(missing_ok=True)
        self.awake.write_text("")

    def env(self, env):
        more = {"LD_PRELOAD": ":".join(x for x in (str(self.so), env.get("LD_PRELOAD", "")) if x)}
        if self.fails:
            more["DISK_FAILS"] = str(self.fails)
        if self.below:
            more.update(DISK_BELOW=f"{self.below}/", DISK_ASLEEP=str(self.asleep), DISK_NOTED=str(self._noted), DISK_LONGEST=str(self.longest))
        return {**env, **more}

    def sleep(self):
        """The step of --explore-steps ("job_tabs") after which the disk sleeps ..."""
        return {"rename": [str(self.awake), str(self.asleep)]}

    def wake(self):
        return {"rename": [str(self.asleep), str(self.awake)]}

    def noted(self):
        return self._noted.read_text().splitlines() if self._noted.exists() else []
