#include "block_reader.h"

#include "../base/cancel.h"

#include "../../posix_compat.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>

namespace lamina {

std::unique_ptr<BlockReader> BlockReader::open(const std::string& path, int64_t nbytes) {
    if (nbytes <= 0) return nullptr;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return nullptr;
#ifdef POSIX_FADV_RANDOM
    (void)::posix_fadvise(fd, 0, off_t(nbytes), POSIX_FADV_RANDOM);      // (no reading on past a block)
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    return std::unique_ptr<BlockReader>(new BlockReader(fd, nbytes));
}

BlockReader::BlockReader(int fd, int64_t nbytes)
    : fd_(fd), size_(nbytes), done_(size_t((nbytes + kBlock - 1) / kBlock)) {}

BlockReader::~BlockReader() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
    }
    go_.notify_all();
    for (auto& t : threads_) t.join();
    ::close(fd_);
}

void BlockReader::forget() {
    std::lock_guard<std::mutex> one(one_);
    for (auto& d : done_) d.store(0, std::memory_order_relaxed);
}

void BlockReader::read(std::vector<int64_t> offsets, const std::atomic<bool>* cancel) {
    std::lock_guard<std::mutex> one(one_);
    cancel_ = cancel ? cancel : cancel_flag();
    for (int64_t& o : offsets) o /= kBlock;
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    runs_.clear();
    for (const int64_t b : offsets) {
        if (b < 0 || b >= int64_t(done_.size()) || done_[size_t(b)].exchange(1)) continue;
        const int64_t at = b * kBlock, n = std::min(kBlock, size_ - at);
        if (!runs_.empty() && runs_.back().first + runs_.back().second == at && runs_.back().second + n <= kRun)
            runs_.back().second += n;
        else runs_.emplace_back(at, n);
    }
    if (runs_.empty()) return;
    next_ = 0;
    if (runs_.size() <= 2) {
        read_runs();
        return;
    }
    {
        std::lock_guard<std::mutex> l(m_);
        try {
            while (int(threads_.size()) < kReaders - 1) threads_.emplace_back([this] { work(); });
        } catch (const std::exception&) {           // (no more threads to be had: those there are)
        }
        round_++;
        busy_ = int(threads_.size());
    }
    go_.notify_all();
    read_runs();
    std::unique_lock<std::mutex> l(m_);
    ready_.wait(l, [this] { return busy_ == 0; });
}

void BlockReader::work() {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> l(m_);
            go_.wait(l, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
        }
        read_runs();
        {
            std::lock_guard<std::mutex> l(m_);
            if (--busy_ == 0) ready_.notify_all();
        }
    }
}

void BlockReader::read_runs() {
    thread_local std::vector<char> buf;
    for (;;) {
        const size_t i = next_.fetch_add(1);
        if (i >= runs_.size()) return;
        const auto [at, n] = runs_[i];
        int64_t got = 0;
        if (!failed_.load() && !(cancel_ && cancel_->load())) {
            if (int64_t(buf.size()) < n) buf.resize(size_t(n));
            while (got < n) {
                const ssize_t r = ::pread(fd_, buf.data() + got, size_t(n - got), off_t(at + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    failed_ = true;
                    break;
                }
                got += r;
                bytes_ += r;
            }
        }
        if (got < n)                                // (not read: still to be read, should the grid be used again)
            for (int64_t b = at / kBlock; b * kBlock < at + n; b++) done_[size_t(b)].store(0, std::memory_order_relaxed);
    }
}

}  // namespace lamina
