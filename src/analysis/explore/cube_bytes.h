// A whole grid file in memory: mapped, or a copy of its bytes.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::explore {

// A whole grid file in memory (raw bytes as stored). The file is mapped read-only and read through once, so the
// system's file cache holds its pages and no private copy is made. A page that can no longer be read (the disk went
// away) is zeros instead of a crash (SIGBUS), and lost() says so; bytes made in memory (a computed field) are kept as
// they are.
class CubeBytes {
public:
    explicit CubeBytes(std::vector<char> v);
    CubeBytes(std::shared_ptr<const std::vector<char>> v);
    ~CubeBytes();
    CubeBytes(const CubeBytes&) = delete;
    CubeBytes& operator=(const CubeBytes&) = delete;
    // the first 'nbytes' of the file mapped (none read yet); null when it cannot be mapped. Throws when the file is
    // shorter than that or cannot be opened.
    static std::shared_ptr<CubeBytes> map(const std::string& path, int64_t nbytes);
    // the same bytes in memory of their own
    static std::shared_ptr<const CubeBytes> copy_of(const CubeBytes& of);
    const char* data() const { return p_; }
    size_t size() const { return n_; }
    bool mapped() const { return slot_ >= 0; }
    bool lost() const;
    // a file read through just now, its pages all in the file cache (watch), still has them there: looked at 64 of them,
    // four times a second at most
    void watch();
    bool in_memory() const;

private:
    CubeBytes() = default;
    double sample() const;
    bool watched_ = false;
    mutable std::atomic<int64_t> looked_{0};
    std::vector<char> own_;
    std::shared_ptr<const std::vector<char>> shared_;
    std::unique_ptr<char[]> copy_;
    const char* p_ = nullptr;
    size_t n_ = 0, len_ = 0;
    int slot_ = -1;
};

}  // namespace lamina::explore
