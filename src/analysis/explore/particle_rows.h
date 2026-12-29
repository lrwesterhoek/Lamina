// What Explore's particle paths need of a snapshot file again and again, kept in memory between two slices: the row of
// each particle ID, and per axis the rows of thin slabs of the box, each slab's in the order the paths' sample is drawn
// in. The first request of a snapshot reads every particle (as before) and leaves these behind; the next slices then
// read their own particles only.
#pragma once
#include <cstdint>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../base/h5util.h"

namespace lamina::explore::flow {

// A dataset stored in one uncompressed piece, read by positioned reads side by side (HDF5 reads on one thread).
class RawColumn {
public:
    // nullopt: chunked, compressed, in another file, or not little-endian float32/float64 (uint32/uint64 with 'ids')
    static std::optional<RawColumn> of(hid_t dset, const std::string& path, bool ids);
    int64_t rows() const { return n_; }
    // rows r0 .. r0 + m, every column, as double / uint64
    void read(int64_t r0, int64_t m, double* out) const;
    void read(int64_t r0, int64_t m, uint64_t* out) const;
    // the listed rows, in the list's order
    void read(const std::vector<int64_t>& rows, double* out) const;
    void read(const std::vector<int64_t>& rows, uint64_t* out) const;

private:
    struct File;
    std::shared_ptr<File> file_;
    int64_t at_ = 0, n_ = 0;
    int cols_ = 1, bytes_ = 8;
    template <class T>
    void range(int64_t r0, int64_t m, T* out) const;
    template <class T>
    void list(const std::vector<int64_t>& rows, T* out) const;
};

// memory whose pages come when first written (zero until then)
template <class T>
class Pages {
public:
    explicit Pages(int64_t n) : p_(static_cast<T*>(std::calloc(size_t(n > 0 ? n : 1), sizeof(T)))), n_(n) {
        if (!p_) throw std::bad_alloc();
    }
    ~Pages() { std::free(p_); }
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    T& operator[](int64_t i) { return p_[i]; }
    const T& operator[](int64_t i) const { return p_[i]; }
    int64_t size() const { return n_; }

private:
    T* p_;
    int64_t n_;
};

// The row of each particle ID of a snapshot file whose IDs are numbers up to about its particle count (TNG's, and
// lamina's own runs').
class IdRows {
public:
    explicit IdRows(int64_t n) : row1_(2 * n + 2) {}
    // the IDs of rows r0 .. r0 + m; false once one is too large for the table (it is of no use then)
    bool put(const uint64_t* id, int64_t r0, int64_t m);
    int64_t row(uint64_t id) const { return id < uint64_t(row1_.size()) ? int64_t(row1_[int64_t(id)]) - 1 : -1; }
    int64_t bytes() const { return (most_ + 1) * 4; }       // (the pages written: up to the largest ID)
    // an empty table of n particles; null when it is of no use for this file or there is no room for it
    static std::shared_ptr<IdRows> make(const std::string& path, int64_t n);

private:
    Pages<uint32_t> row1_;                   // the row + 1, 0: no such ID
    int64_t most_ = 0;                       // the largest ID
};
// One request for paths starts: what it and the one before it use is not let go of for another table (a request over
// more snapshots than there is room for would push out each table just before its next use)
void begin_rows_request();
// What names a file's contents now (its path, size and time; "" unknown): asked for before the file is read, so that
// the rows of a file replaced meanwhile are not taken for the new one's
std::string rows_identity(const std::string& path);
std::shared_ptr<const IdRows> kept_id_rows(const std::string& path);
void keep_id_rows(const std::string& path, const std::string& read_as, std::shared_ptr<const IdRows> r);
bool ids_too_large(const std::string& path);         // a table was tried for this file and given up
void note_ids_too_large(const std::string& path);

// The rows of a snapshot's particles by thin slab across an axis (kSlabs of them, by the particle's fraction of the
// box), each slab's by rising sample key.
class SlabRows {
public:
    static constexpr int kSlabs = 4096;
    static int slab_of(double fraction) {    // of a fraction in [0, 1)
        const int s = int(fraction * kSlabs);
        return s < 0 ? 0 : s >= kSlabs ? kSlabs - 1 : s;
    }
    // the rows to be read one by one for 'want' of them inside a window that 'share' of a slab's particles lie in, off
    // the slabs s0 .. s1 (they go round the box)
    double rows_to_read(int64_t s0, int64_t s1, int64_t want, double share) const;
    int64_t begin(int s) const { return start_[size_t(s)]; }
    int64_t end(int s) const { return start_[size_t(s) + 1]; }
    int64_t row(int64_t i) const { return int64_t((*rows_)[i]); }
    int64_t bytes() const { return rows_ ? rows_->size() * 4 : 0; }

private:
    friend struct SlabParts;
    std::vector<int64_t> start_;
    std::unique_ptr<Pages<uint32_t>> rows_;
};
// each particle's slab and key, set while the first request reads them all
struct SlabParts {
    explicit SlabParts(int64_t n) : slab(n), key(n) {}
    Pages<uint16_t> slab;
    Pages<uint64_t> key;
    static std::shared_ptr<SlabParts> make(int64_t n);       // null: more rows than 32 bits, or no room for them
    std::shared_ptr<const SlabRows> sorted(const std::atomic<bool>& stop) const;     // null once 'stop' is set
};
// sorted on threads of its own and kept once done; a request for it meanwhile waits (it takes less than another read),
// calling 'check' (which may throw: cancelled) now and then
void keep_slab_rows(const std::string& path, const std::string& read_as, int axis, std::shared_ptr<const SlabParts> parts);
std::shared_ptr<const SlabRows> kept_slab_rows(const std::string& path, int axis, const std::function<void()>& check);

int64_t particle_rows_held();                // the bytes kept
int64_t drop_particle_rows();                // all of it let go of (a sort under way stops); the bytes given back

}  // namespace lamina::explore::flow
