/* What this process may use of the machine: CPUs and memory. On a laptop that is the whole machine; in a Slurm job
   or a container it is what the job reserved, which a shared cluster node enforces (a job that grows past its memory
   is killed, threads past its CPUs only share them). Read from, smallest wins:
     CPUs:   std::thread::hardware_concurrency (the caller's count), the CPU affinity mask (Linux), the cgroup CPU quota
             (cpu.max, or cpu.cfs_quota_us / cpu.cfs_period_us), SLURM_CPUS_ON_NODE in a Slurm job
     memory: the physical memory (the caller's figure), the cgroup limit (memory.max, or memory.limit_in_bytes, the
             smallest on the way up the cgroup tree), SLURM_MEM_PER_NODE or SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE
   Free memory inside a cgroup limit: the limit less the cgroup's use (memory.current less its inactive file cache).
   Tests point the readers elsewhere with LAMINA_CGROUP_ROOT (default /sys/fs/cgroup) and LAMINA_PROC_SELF_CGROUP
   (default /proc/self/cgroup). Plain C++17, header only (the DTFE programs and lamina both include it). */
#ifndef LAMINA_MACHINE_LIMITS_H
#define LAMINA_MACHINE_LIMITS_H

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#include <sys/stat.h>
#endif

namespace machine_limits {

// what bounds the CPUs and the memory, for logs ('lamina resources', the twin's plan)
struct Limits {
    int hardware = 0;           // the caller's count (hardware_concurrency)
    int affinity = 0;           // CPUs in this process's affinity mask (0: unknown)
    double quota = 0.;          // cgroup CPU quota in CPUs (0: none)
    int slurm_cpus = 0;         // SLURM_CPUS_ON_NODE (0: not in a Slurm job)
    int cpus = 1;               // the smallest of the above
    std::string cpus_by;        // what set cpus: "machine", "affinity", "cgroup", "Slurm"
    double cgroup_memory = 0.;  // bytes (0: no limit)
    double slurm_memory = 0.;   // bytes (0: none)
    std::string cgroup_dir;     // the cgroup folder whose memory limit binds ("" if none)
    int cgroup_version = 0;     // 1, 2 (0: none found)
};

namespace detail {

inline std::string env(const char* k) {
    const char* v = std::getenv(k);
    return v ? std::string(v) : std::string();
}

inline bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return true;
}

// the first number in a file ("max" and unreadable files: -1)
inline double read_number(const std::string& path) {
    std::string t;
    if (!read_file(path, t)) return -1.;
    std::istringstream s(t);
    std::string w;
    if (!(s >> w) || w == "max") return -1.;
    char* end = nullptr;
    const double v = std::strtod(w.c_str(), &end);
    return end && end != w.c_str() ? v : -1.;
}

// a key's value in a "key value" file (memory.stat); -1 if absent
inline double read_key(const std::string& path, const std::string& key) {
    std::ifstream f(path);
    std::string k;
    double v;
    while (f >> k >> v)
        if (k == key) return v;
    return -1.;
}

inline bool is_dir(const std::string& p) {
#if defined(__linux__)
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#else
    (void)p;
    return false;
#endif
}

// a whole number from the environment, 0 if unset or not a number ("64(x2)" reads 64)
inline long env_long(const char* k) {
    const std::string v = env(k);
    if (v.empty()) return 0;
    char* end = nullptr;
    const long n = std::strtol(v.c_str(), &end, 10);
    return end && end != v.c_str() && n > 0 ? n : 0;
}

// the process's cgroup paths: the v2 one ("0::/path") and the v1 memory and cpu controllers' ones
struct Paths {
    std::string v2, mem_v1, cpu_v1;
    bool has_v2 = false, has_mem_v1 = false, has_cpu_v1 = false;
};

inline Paths cgroup_paths() {
    Paths p;
    const std::string file = env("LAMINA_PROC_SELF_CGROUP").empty() ? "/proc/self/cgroup" : env("LAMINA_PROC_SELF_CGROUP");
    std::ifstream f(file);
    std::string line;
    while (std::getline(f, line)) {
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? std::string::npos : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string id = line.substr(0, a), ctl = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
        if (id == "0" && ctl.empty()) {
            p.v2 = path, p.has_v2 = true;
            continue;
        }
        std::istringstream cs(ctl);
        std::string c;
        while (std::getline(cs, c, ',')) {
            if (c == "memory") p.mem_v1 = path, p.has_mem_v1 = true;
            if (c == "cpu") p.cpu_v1 = path, p.has_cpu_v1 = true;
        }
    }
    return p;
}

inline std::string cgroup_root() {
    const std::string r = env("LAMINA_CGROUP_ROOT");
    return r.empty() ? "/sys/fs/cgroup" : r;
}

// the folders from the process's own cgroup up to the mount's root (those that exist here: in a container the
// path names the host's tree and only the root is mounted)
inline std::vector<std::string> walk_up(const std::string& mount, std::string path) {
    std::vector<std::string> out;
    while (!path.empty() && path.back() == '/') path.pop_back();
    for (;;) {
        const std::string d = mount + path;
        if (is_dir(d)) out.push_back(d);
        if (path.empty()) break;
        const size_t s = path.rfind('/');
        path = s == std::string::npos ? std::string() : path.substr(0, s);
    }
    if (out.empty() || out.back() != mount) out.push_back(mount);
    return out;
}

inline bool usable_limit(double v) { return v > 0. && v < 1.e18; }   // (v1 writes ~9.2e18 for 'no limit')

}  // namespace detail

// the CPUs in the affinity mask (Linux; 0 elsewhere or when unknown)
inline int affinity_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) return CPU_COUNT(&set);
#endif
    return 0;
}

// the limits as they are now (reads a few small files: call it once per decision, not in a loop)
inline Limits limits(int hardware) {
    using namespace detail;
    Limits L;
    L.hardware = std::max(1, hardware);
    L.cpus = L.hardware;
    L.cpus_by = "machine";
#if defined(__linux__)
    L.affinity = affinity_cpus();
    const Paths p = cgroup_paths();
    const std::string root = cgroup_root();
    double best = 0.;
    if (p.has_v2) {
        for (const std::string& d : walk_up(root, p.v2)) {
            const double m = read_number(d + "/memory.max");
            if (usable_limit(m) && (best == 0. || m < best)) best = m, L.cgroup_dir = d, L.cgroup_version = 2;
            std::string cpu;
            if (read_file(d + "/cpu.max", cpu)) {
                std::istringstream s(cpu);
                std::string q;
                double period = 0.;
                if (s >> q >> period && q != "max" && period > 0.) {
                    const double c = std::atof(q.c_str()) / period;
                    if (c > 0. && (L.quota == 0. || c < L.quota)) L.quota = c;
                }
            }
        }
    }
    if (p.has_mem_v1) {
        for (const char* sub : {"/memory"}) {
            for (const std::string& d : walk_up(root + sub, p.mem_v1)) {
                const double m = read_number(d + "/memory.limit_in_bytes");
                if (usable_limit(m) && (best == 0. || m < best)) best = m, L.cgroup_dir = d, L.cgroup_version = 1;
            }
        }
    }
    if (p.has_cpu_v1) {
        for (const char* sub : {"/cpu", "/cpu,cpuacct", "/cpuacct,cpu"}) {
            if (!is_dir(root + sub)) continue;
            for (const std::string& d : walk_up(root + sub, p.cpu_v1)) {
                const double q = read_number(d + "/cpu.cfs_quota_us"), per = read_number(d + "/cpu.cfs_period_us");
                if (q > 0. && per > 0. && (L.quota == 0. || q / per < L.quota)) L.quota = q / per;
            }
            break;
        }
    }
    L.cgroup_memory = best;
#endif
    if (!env("SLURM_JOB_ID").empty()) {
        L.slurm_cpus = int(env_long("SLURM_CPUS_ON_NODE"));
        if (const long mb = env_long("SLURM_MEM_PER_NODE"); mb > 0)
            L.slurm_memory = double(mb) * 1048576.;
        else if (const long per = env_long("SLURM_MEM_PER_CPU"); per > 0 && L.slurm_cpus > 0)
            L.slurm_memory = double(per) * 1048576. * L.slurm_cpus;
    }
    auto lower = [&](int c, const char* by) {
        if (c > 0 && c < L.cpus) L.cpus = c, L.cpus_by = by;
    };
    lower(L.affinity, "affinity");
    if (L.quota > 0.) lower(std::max(1, int(std::ceil(L.quota - 1e-9))), "cgroup");
    lower(L.slurm_cpus, "Slurm");
    return L;
}

// the CPUs this process should use: the smallest of hardware (the caller's count) and the limits above, at least 1
inline int usable_cpus(int hardware) {
    static const int cached = limits(int(std::thread::hardware_concurrency())).cpus;   // (fixed for the process)
    return std::max(1, std::min(std::max(1, hardware), cached));
}

// the memory this process may use, in bytes: physical (the caller's figure) or a smaller cgroup or Slurm limit
inline double memory_limit_bytes(double physical) {
    static const Limits L = limits(int(std::thread::hardware_concurrency()));
    double m = physical > 0. ? physical : 0.;
    for (double v : {L.cgroup_memory, L.slurm_memory})
        if (v > 0. && (m <= 0. || v < m)) m = v;
    return m;
}

// free memory now inside the limit: the system's figure (system_available; < 0 = unknown) capped by the cgroup
// limit less the cgroup's use (its inactive file cache counts as free, as MemAvailable counts it)
inline double limited_available_bytes(double system_available) {
    static const Limits L = limits(int(std::thread::hardware_concurrency()));
    double avail = system_available;
    if (L.cgroup_memory > 0. && !L.cgroup_dir.empty()) {
        double used = -1., inactive = 0.;
        if (L.cgroup_version == 2) {
            used = detail::read_number(L.cgroup_dir + "/memory.current");
            inactive = std::max(0., detail::read_key(L.cgroup_dir + "/memory.stat", "inactive_file"));
        } else {
            used = detail::read_number(L.cgroup_dir + "/memory.usage_in_bytes");
            inactive = std::max(0., detail::read_key(L.cgroup_dir + "/memory.stat", "total_inactive_file"));
        }
        if (used >= 0.) {
            const double in_limit = std::max(0., L.cgroup_memory - std::max(0., used - inactive));
            avail = avail < 0. ? in_limit : std::min(avail, in_limit);
        }
    }
    return avail;
}

}  // namespace machine_limits

#endif
