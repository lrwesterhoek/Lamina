// Grid files read and written by many threads at once, and the loop over their layers.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include "../../posix_compat.h"

#include "../base/util.h"

namespace lamina {

// A grid file that threads read or write at places of their own.
class GridFile {
public:
    GridFile() = default;
    GridFile(const std::string& path, bool write)   // (write: a new file)
        : path_(path), fd_(write ? ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644)
                                 : ::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0) throw std::runtime_error((write ? "cannot write " : "cannot read ") + path);
    }
    GridFile(GridFile&& o) noexcept : path_(std::move(o.path_)), fd_(std::exchange(o.fd_, -1)) {}
    GridFile(const GridFile&) = delete;
    GridFile& operator=(const GridFile&) = delete;
    ~GridFile() {
        if (fd_ >= 0) ::close(fd_);
    }
    void read(void* to, size_t bytes, size_t at) const {
        char* p = static_cast<char*>(to);
        while (bytes > 0) {
            const ssize_t r = ::pread(fd_, p, std::min(bytes, size_t(1) << 26), off_t(at));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("cannot read " + path_ + (r == 0 ? " (shorter than its grid)" : ""));
            p += r, at += size_t(r), bytes -= size_t(r);
        }
    }
    void write(const void* from, size_t bytes, size_t at) const {
        const char* p = static_cast<const char*>(from);
        while (bytes > 0) {
            const ssize_t r = ::pwrite(fd_, p, std::min(bytes, size_t(1) << 26), off_t(at));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("cannot write " + path_ + " (disk full?)");
            p += r, at += size_t(r), bytes -= size_t(r);
        }
    }
    void close() {
        if (::close(std::exchange(fd_, -1)) != 0) throw std::runtime_error("cannot write " + path_);
    }
    // the written file, whole and on the disk
    void finish() {
        full_flush(fd_);
        close();
    }

private:
    std::string path_;
    int fd_ = -1;
};

// body(i) of i = 0 .. n - 1 inside a parallel region, some at a time; the first error is kept and ends the others early
class ForEach {
public:
    template <class Body>
    void run(int64_t n, Body&& body) {
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < n; i++) {
            if (failed_.load(std::memory_order_relaxed)) continue;
            try {
                body(i);
            } catch (...) {
#pragma omp critical(lamina_meanfield_error)
                if (!error_) error_ = std::current_exception();
                failed_.store(true);
            }
        }
    }
    void check() const {
        if (error_) std::rethrow_exception(error_);
    }

private:
    std::atomic<bool> failed_{false};
    std::exception_ptr error_;
};

}  // namespace lamina
