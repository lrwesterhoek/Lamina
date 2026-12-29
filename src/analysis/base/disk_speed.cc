// What of a file is in memory now, and how fast its disk reads: see disk_speed.h.
#include "disk_speed.h"

#include "../../posix_compat.h"
#ifdef __APPLE__
#include <sys/mount.h>
#include <sys/param.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

#include "util.h"
#include "../../env_knobs.h"

namespace lamina::explore {

namespace fs = std::filesystem;
using namespace grids;

namespace {

// what is known of the disks, by their device numbers
struct Disks {
    std::mutex lock;
    // ---- how many reads side by side pay on the disk a file is on: worked out by the first whole-file read there (an
    // internal SSD gains from 4, a USB disk may lose)
    std::map<uint64_t, int> readers;
    // ---- how fast a whole-file read went on the disk (bytes/s; the last one measured: not in the file cache before, no
    // other whole-file read beside it, pauses for maps left out). A slow disk (under 1.5 GB/s: a USB disk such as the T7,
    // ~0.9 GB/s; an internal SSD reads 5+) gets no preload of grids nothing needs whole (preload_next); LAMINA_SLOW_DISK=1
    // calls every disk slow, =0 none
    std::map<uint64_t, double> rates;
};
Disks& disks() {                 // (never destroyed: loads may still run at exit)
    static Disks& d = *new Disks;
    return d;
}
std::optional<uint64_t> disk_of(int fd) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) return std::nullopt;
    return uint64_t(st.st_dev);
}
// ---- what was learnt of each disk, kept between sessions ('<lamina cache>/explore/disks-v2.tsv': the disk -- its
// mount point on macOS, else its device number -- the readers its probe chose and its last measured read rate), so a
// new session neither probes a known disk again nor preloads more than a slow one wants before it has measured it
// (the Mac: reopened with the velocity in the file cache, the T7 gave no rate and one more 4.3 GB grid was preloaded).
// LAMINA_NO_DISK_MEMORY=1: neither read nor kept
struct DiskMemo {
    int readers = 0;
    double rate = 0;
};
std::string disk_name(int fd) {
#ifdef __APPLE__
    struct statfs sf {};
    if (::fstatfs(fd, &sf) == 0 && sf.f_mntonname[0]) return std::string("mount:") + sf.f_mntonname;
#endif
    const auto d = disk_of(fd);
    return d ? "dev:" + std::to_string(*d) : std::string();
}
std::string disk_memo_path() {
    if (Env::flag("LAMINA_NO_DISK_MEMORY")) return "";
    return cache_root() + "/explore/disks-v2.tsv";     // (v1: chosen by the probe's earlier rule, 1 for the T7)
}
std::map<std::string, DiskMemo>& disk_memo_locked() {     // (read once, under disks().lock)
    static auto* m = [] {
        auto* r = new std::map<std::string, DiskMemo>();
        const std::string p = disk_memo_path();
        if (p.empty()) return r;
        std::ifstream in(p);
        std::string line;
        while (std::getline(in, line)) {
            const auto a = line.find('\t'), b = a == std::string::npos ? a : line.find('\t', a + 1);
            if (b == std::string::npos) continue;
            DiskMemo d;
            d.readers = std::clamp(std::atoi(line.substr(a + 1, b - a - 1).c_str()), 0, 16);
            d.rate = std::atof(line.substr(b + 1).c_str());
            (*r)[line.substr(0, a)] = d;
        }
        return r;
    }();
    return *m;
}
void save_disk_memo_locked() {
    const std::string p = disk_memo_path();
    if (p.empty()) return;
    std::error_code ec;
    fs::create_directories(fs::path(p).parent_path(), ec);
    const std::string tmp = p + ".tmp" + std::to_string(::getpid());
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        char b[64];
        for (const auto& [name, d] : disk_memo_locked()) {
            std::snprintf(b, sizeof b, "\t%d\t%.6g\n", d.readers, d.rate);
            out << name << b;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) fs::remove(tmp, ec);
}

}  // namespace

namespace grids {

double resident_share(const char* base, int64_t off, int64_t len) {
    constexpr int64_t kPieces = 256, kPiece = int64_t(64) * 16384;
    if (!base || len < 4 * kPieces * kPiece) return resident_part(base, off, len);
    double sum = 0;
    for (int64_t k = 0; k < kPieces; k++) {
        const double part = resident_part(base, off + (len - kPiece) / (kPieces - 1) * k, kPiece);
        if (part < 0) return -1.0;
        sum += part;
    }
    return sum / double(kPieces);
}
double resident_part(const char* base, int64_t off, int64_t len) {
    const long page = ::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096;
    const int64_t a = off / page * page, b = off + len;
    if (!base || b <= a) return -1.0;
    const size_t pages = size_t((b - a + page - 1) / page);
#ifdef __APPLE__
    std::vector<char> v(pages);
#else
    std::vector<unsigned char> v(pages);
#endif
    if (::mincore(const_cast<char*>(base) + a, size_t(b - a), v.data()) != 0) return -1.0;
    size_t in = 0;
    for (const auto x : v) in += (x & 1) ? 1 : 0;
    return double(in) / double(pages);
}
int known_readers(int fd) {
    const auto d = disk_of(fd);
    if (!d) return 0;
    const std::string name = disk_name(fd);
    std::lock_guard<std::mutex> l(disks().lock);
    const auto it = disks().readers.find(*d);
    if (it != disks().readers.end()) return it->second;
    const auto m = disk_memo_locked().find(name);
    if (name.empty() || m == disk_memo_locked().end() || m->second.readers <= 0) return 0;
    disks().readers[*d] = m->second.readers;
    return m->second.readers;
}
void note_readers(int fd, int k) {
    if (const auto d = disk_of(fd)) {
        const std::string name = disk_name(fd);
        std::lock_guard<std::mutex> l(disks().lock);
        disks().readers[*d] = k;
        if (!name.empty()) {
            disk_memo_locked()[name].readers = k;
            save_disk_memo_locked();
        }
    }
}
void note_rate(int fd, double bps) {
    if (const auto d = disk_of(fd)) {
        const std::string name = disk_name(fd);
        std::lock_guard<std::mutex> l(disks().lock);
        disks().rates[*d] = bps;
        if (!name.empty()) {
            disk_memo_locked()[name].rate = bps;
            save_disk_memo_locked();
        }
    }
}
double disk_rate_of(const std::string& path) {
    static auto& seen = *new std::map<uint64_t, std::string>;       // (under disks().lock) the disks' names
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return 0;
    const auto d = uint64_t(st.st_dev);
    std::optional<std::string> name;
    {
        std::lock_guard<std::mutex> l(disks().lock);
        if (const auto it = disks().rates.find(d); it != disks().rates.end()) return it->second;
        if (const auto it = seen.find(d); it != seen.end()) name = it->second;
    }
    if (!name) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return 0;
        name = disk_name(fd);
        ::close(fd);
    }
    std::lock_guard<std::mutex> l(disks().lock);
    seen[d] = *name;
    const auto m = disk_memo_locked().find(*name);        // (a rate measured in an earlier session)
    if (name->empty() || m == disk_memo_locked().end() || !(m->second.rate > 0)) return 0;
    return disks().rates[d] = m->second.rate;
}

}  // namespace grids

bool slow_disk(const std::string& path) {
    if (Env::isSet("LAMINA_SLOW_DISK")) return Env::flag("LAMINA_SLOW_DISK");
    const double rate = disk_rate_of(path);
    return rate > 0 && rate < 1.5e9;
}

}  // namespace lamina::explore
