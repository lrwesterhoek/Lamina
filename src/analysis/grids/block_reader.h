// The parts of a large grid file that a calculation is about to touch, read into the system's file cache first, many
// small reads side by side: flow lines at a grid's own cells pass through a few hundred MB of a 12.9 GB velocity grid,
// and a mapped file read one page fault at a time gives an SSD one small read at a time. A hint only: what is not read
// here (or was dropped from the cache since) is read by the mapping's own page fault, so no value depends on it. A file
// that cannot be read (its disk unplugged) is told here first (failed), before the mapping's pages are touched.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lamina {

class BlockReader {
public:
    static constexpr int64_t kBlock = int64_t(32) << 10, kRun = int64_t(1) << 20;     // a block; one read at most
    static constexpr int kReaders = 16;
    // null when the file cannot be opened
    static std::unique_ptr<BlockReader> open(const std::string& path, int64_t nbytes);
    ~BlockReader();
    BlockReader(const BlockReader&) = delete;
    BlockReader& operator=(const BlockReader&) = delete;
    // the block of a byte is still to be read (many threads at once)
    bool wanted(int64_t offset) const {
        return !done_[size_t(offset / kBlock)].load(std::memory_order_relaxed);
    }
    // their blocks, those read before left out; returns once they are there, or soon after 'cancel' (none given: the calling
    // thread's CancelScope) is set
    void read(std::vector<int64_t> offsets, const std::atomic<bool>* cancel = nullptr);
    bool failed() const { return failed_.load(); }       // a read of the file did not give its bytes (for good)
    void forget();                                // read them again when asked for (they may have left the file cache)
    int64_t bytes_read() const { return bytes_.load(); }

private:
    BlockReader(int fd, int64_t nbytes);
    void work();
    void read_runs();
    int fd_;
    int64_t size_;
    std::vector<std::atomic<uint8_t>> done_;
    std::atomic<int64_t> bytes_{0};
    std::mutex one_;                               // one read() at a time
    std::vector<std::pair<int64_t, int64_t>> runs_;     // (offset, bytes) of the read() under way
    std::atomic<size_t> next_{0};
    const std::atomic<bool>* cancel_ = nullptr;    // of the read() under way
    std::atomic<bool> failed_{false};
    std::mutex m_;
    std::condition_variable go_, ready_;
    uint64_t round_ = 0;
    int busy_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;             // (started with the first read worth more than a few of them)
};

}  // namespace lamina
