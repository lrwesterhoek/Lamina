// A grid file as it is on disk now: what it is known by, its reads in pieces, and what is said of one that fails.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../posix_compat.h"
#include "explore_data.h"
#include "work_turns.h"

namespace lamina::explore {

// a file's identity for cache keys: 'canonical path|mtime ns|size'; nullopt when it is missing
std::optional<std::string> file_identity(const std::string& path);

// ---- for the parts that read grids
namespace grids {

struct CubeKey {
    std::string path;
    int64_t mtime_ns = 0, size = 0;
    bool operator==(const CubeKey& o) const { return path == o.path && mtime_ns == o.mtime_ns && size == o.size; }
};
std::optional<CubeKey> cube_key(const std::string& path);          // (none: no such file)

// what is said of a grid file that fails
std::string unread(const std::string& path);
std::string cut_short(const std::string& path);
std::string disk_gone(const std::string& path);
// a grid file larger than its output was listed with (made again with more cells since) is not read: what is read of it
// by the old size would be kept as the new file's
void as_listed(const std::string& path, int64_t size, int64_t listed);
void as_listed(const OutputSet& o, const std::string& name);
// ... and not cut short either, before its cells are kept
void check_size(const std::string& path, const CubeKey& now, int64_t nbytes);
// the bytes of an output's grid
int64_t file_bytes(const OutputSet& o, const FieldFile& f);
int64_t file_bytes(const OutputSet& o, const std::string& name);        // (0: it has none of that name)

// ---- every read of a grid file goes in pieces of some milliseconds each, and between() is called before each of them:
// it throws when nobody wants the bytes any more, or waits while something else goes first
constexpr int64_t kReadPiece = int64_t(8) << 20;
template <class F>
void read_pieces(int fd, const std::string& path, char* dst, int64_t count, int64_t offset, const F& between) {
    while (count > 0) {
        between();
        const ssize_t r = ::pread(fd, dst, size_t(std::min(count, kReadPiece)), off_t(offset));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) throw std::runtime_error(r == 0 ? cut_short(path) : unread(path));
        dst += r, count -= r, offset += r;
    }
}

// a grid file opened for preads (closed with it)
struct ReadFd {
    int fd;
    std::string path;
    const ReadTurn turn;
    explicit ReadFd(const std::string& p, const std::atomic<int>* wanted = nullptr)
        : fd(::open(p.c_str(), O_RDONLY | O_CLOEXEC)), path(p), turn(wanted) {
        if (fd < 0) throw std::runtime_error(unread(p));
    }
    ~ReadFd() { ::close(fd); }
    ReadFd(const ReadFd&) = delete;
    ReadFd& operator=(const ReadFd&) = delete;
    // 'count' bytes at 'offset' (short reads and interrupts retried); throws past the end of the file
    void read(char* dst, int64_t count, int64_t offset) const { read_pieces(fd, path, dst, count, offset, turn); }
};
constexpr int kReaders = 16;            // reads of planes at a time
// parts of a file read side by side, in the order they lie in it
struct FilePart {
    int64_t at = 0, bytes = 0;
    char* to = nullptr;
};
void read_parts(const ReadFd& in, const std::vector<FilePart>& parts);
std::vector<char> read_bytes(const std::string& path, int64_t offset, int64_t count, const std::atomic<int>* wanted = nullptr);
constexpr int64_t kReadChunk = int64_t(64) << 20;     // a long read goes in pieces of this many bytes

inline double value_at(const char* base, int64_t i, int bytes) {
    if (bytes == 4) {
        float f;
        std::memcpy(&f, base + i * 4, 4);
        return f;
    }
    double d;
    std::memcpy(&d, base + i * 8, 8);
    return d;
}

}  // namespace grids

}  // namespace lamina::explore
