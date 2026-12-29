// See particle_rows.h.
#include "particle_rows.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <exception>
#include <future>
#include <list>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "cube_cache.h"
#include "../base/free_later.h"
#include "../../posix_compat.h"
#include "grid_reads.h"
#include "../base/util.h"

namespace lamina::explore::flow {

// ------------------------------------------------------------------------------------------------ a dataset's bytes
struct RawColumn::File {
    int fd = -1;
    std::string path;
    ~File() {
        if (fd >= 0) ::close(fd);
    }
    void read(char* dst, int64_t count, int64_t offset) const {
        while (count > 0) {
            const ssize_t r = ::pread(fd, dst, size_t(std::min<int64_t>(count, int64_t(1) << 30)), off_t(offset));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error(path + ": cannot be read to the end of its particles");
            dst += r, count -= r, offset += r;
        }
    }
};

namespace {
// the file 'file' names is the one at 'path'
bool same_file(hid_t file, const std::string& path) {
    const ssize_t len = H5Fget_name(file, nullptr, 0);
    if (len <= 0) return false;
    std::string name(size_t(len) + 1, '\0');
    if (H5Fget_name(file, name.data(), name.size()) != len) return false;
    name.resize(size_t(len));
    if (name == path) return true;
#ifdef _WIN32
    return false;
#else
    struct stat a, b;
    return ::stat(name.c_str(), &a) == 0 && ::stat(path.c_str(), &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
#endif
}
}  // namespace

std::optional<RawColumn> RawColumn::of(hid_t dset, const std::string& path, bool ids) {
    const h5::Gate gate;
    const h5::Id plist(H5Dget_create_plist(dset));
    if (!plist.ok() || H5Pget_layout(plist) != H5D_CONTIGUOUS || H5Pget_external_count(plist) != 0) return std::nullopt;
    const haddr_t at = H5Dget_offset(dset);
    if (at == HADDR_UNDEF) return std::nullopt;
    // (a user block in front of the file: its offsets do not count it)
    const h5::Id file(H5Iget_file_id(dset));
    if (!file.ok() || !same_file(file, path)) return std::nullopt;       // (an external link: another file's bytes)
    const h5::Id made(file.ok() ? H5Fget_create_plist(file) : hid_t(-1));
    hsize_t block = 0;
    if (!made.ok() || H5Pget_userblock(made, &block) < 0 || block != 0) return std::nullopt;
    const h5::Id type(H5Dget_type(dset));
    if (!type.ok()) return std::nullopt;
    RawColumn c;
    if (ids ? H5Tequal(type, H5T_NATIVE_UINT64) > 0 : H5Tequal(type, H5T_NATIVE_DOUBLE) > 0) c.bytes_ = 8;
    else if (ids ? H5Tequal(type, H5T_NATIVE_UINT32) > 0 : H5Tequal(type, H5T_NATIVE_FLOAT) > 0) c.bytes_ = 4;
    else return std::nullopt;
    const auto sh = h5::shape_of(dset);
    if (sh.dims.empty() || sh.dims.size() > 2) return std::nullopt;
    c.n_ = int64_t(sh.dims[0]);
    c.cols_ = sh.dims.size() == 2 ? int(sh.dims[1]) : 1;
    c.at_ = int64_t(at);
    c.file_ = std::make_shared<File>();
    c.file_->path = path;
    c.file_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (c.file_->fd < 0) return std::nullopt;
    // (a file driver that puts the data elsewhere, a user block: the file must reach to the dataset's end at least)
    const off_t end = ::lseek(c.file_->fd, 0, SEEK_END);
    if (int64_t(end) < c.at_ + c.n_ * c.cols_ * c.bytes_) return std::nullopt;
    return c;
}

namespace {
// 'count' values of 'bytes' each as T (float32 -> double and uint32 -> uint64 are exact)
template <class T>
void widen(const char* from, int bytes, int64_t count, T* out) {
    if (bytes == int(sizeof(T))) {
        std::memcpy(out, from, size_t(count) * sizeof(T));
    } else if constexpr (std::is_same_v<T, double>) {
        for (int64_t i = 0; i < count; i++) {
            float f;
            std::memcpy(&f, from + i * 4, 4);
            out[i] = f;
        }
    } else {
        for (int64_t i = 0; i < count; i++) {
            uint32_t u;
            std::memcpy(&u, from + i * 4, 4);
            out[i] = u;
        }
    }
}
// body(i) for i in [0, n) on the OpenMP threads, the first exception rethrown; what one thread would do alone is done
// here (a slice's thin slabs are read a few rows at a time: starting and joining the threads takes longer than the rows)
template <class F>
void on_threads(int64_t n, int64_t chunk, const F& body) {
    std::exception_ptr err;
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(dynamic, chunk) if (n > chunk)
    for (int64_t i = 0; i < n; i++) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
            body(i);
        } catch (...) {
#pragma omp critical(lamina_particle_rows)
            if (!err) err = std::current_exception();
            failed.store(true);
        }
    }
    if (err) std::rethrow_exception(err);
}
}  // namespace

template <class T>
void RawColumn::range(int64_t r0, int64_t m, T* out) const {
    if (r0 < 0 || m < 0 || r0 + m > n_) throw std::runtime_error(file_->path + ": particles past the dataset's end");
    const int64_t row = int64_t(cols_) * bytes_, piece = std::max<int64_t>(1, (int64_t(1) << 20) / row);
    on_threads((m + piece - 1) / piece, 1, [&](int64_t p) {
        const int64_t a = p * piece, k = std::min(piece, m - a);
        if (bytes_ == int(sizeof(T))) {
            file_->read(reinterpret_cast<char*>(out + a * cols_), k * row, at_ + (r0 + a) * row);
            return;
        }
        thread_local std::vector<char> b;
        b.resize(size_t(k * row));
        file_->read(b.data(), k * row, at_ + (r0 + a) * row);
        widen(b.data(), bytes_, k * cols_, out + a * cols_);
    });
}

template <class T>
void RawColumn::list(const std::vector<int64_t>& rows, T* out) const {
    const int64_t m = int64_t(rows.size()), row = int64_t(cols_) * bytes_;
    if (!m) return;
    std::vector<int64_t> order(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; i++) {
        if (rows[size_t(i)] < 0 || rows[size_t(i)] >= n_)
            throw std::runtime_error(file_->path + ": particles past the dataset's end");
        order[size_t(i)] = i;
    }
    if (!std::is_sorted(rows.begin(), rows.end()))
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return rows[size_t(a)] < rows[size_t(b)]; });
    // rows less than a page apart are read together
    std::vector<int64_t> group{0};
    for (int64_t i = 1; i < m; i++) {
        const int64_t r = rows[size_t(order[size_t(i)])];
        if ((r - rows[size_t(order[size_t(i) - 1])]) * row > 4096 ||
            (r - rows[size_t(order[size_t(group.back())])]) * row > (int64_t(1) << 20))
            group.push_back(i);
    }
    group.push_back(m);
    on_threads(int64_t(group.size()) - 1, 32, [&](int64_t g) {
        const int64_t a = group[size_t(g)], b = group[size_t(g) + 1];
        const int64_t first = rows[size_t(order[size_t(a)])], last = rows[size_t(order[size_t(b) - 1])];
        thread_local std::vector<char> buf;
        buf.resize(size_t((last - first + 1) * row));
        file_->read(buf.data(), (last - first + 1) * row, at_ + first * row);
        for (int64_t i = a; i < b; i++)
            widen(buf.data() + (rows[size_t(order[size_t(i)])] - first) * row, bytes_, cols_, out + order[size_t(i)] * cols_);
    });
}

void RawColumn::read(int64_t r0, int64_t m, double* out) const { range(r0, m, out); }
void RawColumn::read(int64_t r0, int64_t m, uint64_t* out) const { range(r0, m, out); }
void RawColumn::read(const std::vector<int64_t>& rows, double* out) const { list(rows, out); }
void RawColumn::read(const std::vector<int64_t>& rows, uint64_t* out) const { list(rows, out); }

// ------------------------------------------------------------------------------------------------ the row of each ID
bool IdRows::put(const uint64_t* id, int64_t r0, int64_t m) {
    const uint64_t most = uint64_t(row1_.size());
    uint64_t top = 0;
#pragma omp parallel for schedule(static) reduction(max : top) if (m > 4096)
    for (int64_t i = 0; i < m; i++) {
        if (id[i] < most) row1_[int64_t(id[i])] = uint32_t(r0 + i + 1);       // (the IDs are unique)
        top = std::max(top, id[i]);
    }
    if (top >= most) return false;
    most_ = std::max(most_, int64_t(top));
    return true;
}

namespace {
bool room_for(int64_t bytes);                // among the tables kept (below)
bool memory_for(double bytes) {
    const double free = available_memory_bytes();
    return free <= 0 || bytes < 0.5 * free;
}
}  // namespace
std::shared_ptr<IdRows> IdRows::make(const std::string& path, int64_t n) {
#ifdef _WIN32
    constexpr double kEach = 8;                // (the whole table counts there, elsewhere the pages written)
#else
    constexpr double kEach = 4;
#endif
    if (n <= 0 || n >= int64_t(UINT32_MAX) - 1 || !memory_for(double(n) * kEach)) return nullptr;
    if (ids_too_large(path) || !room_for(n * 4)) return nullptr;
    try {
        return std::make_shared<IdRows>(n);
    } catch (const std::bad_alloc&) {          // (the paths are drawn without it)
        return nullptr;
    }
}
std::shared_ptr<SlabParts> SlabParts::make(int64_t n) {
    if (n <= 0 || n >= int64_t(UINT32_MAX) - 1 || !memory_for(double(n) * 14) || !room_for(n * 4)) return nullptr;
    try {
        return std::make_shared<SlabParts>(n);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

// ------------------------------------------------------------------------------------------------ the slabs
namespace {
// f(k) for k in [0, n) on 'threads' plain threads (a detached sort may still run when the program ends: OpenMP's own
// threads are not to be taken down under it); the first exception is thrown again here, once they are all done
template <class F>
void plain_threads(int threads, int64_t n, const std::atomic<bool>& stop, const F& f) {
    std::atomic<int64_t> next{0};
    std::mutex m;
    std::exception_ptr err;
    auto work = [&] {
        try {
            for (int64_t k; !stop.load(std::memory_order_relaxed) && (k = next.fetch_add(1)) < n;) f(k);
        } catch (...) {
            next.store(n);
            std::lock_guard<std::mutex> l(m);
            if (!err) err = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(size_t(std::max(threads, 1)));
    try {
        for (int t = 1; t < threads; t++) pool.emplace_back(work);
    } catch (const std::system_error&) {       // (no more threads to be had: those there are do it)
    }
    work();
    for (auto& t : pool) t.join();
    if (err) std::rethrow_exception(err);
}
constexpr int64_t kStopRows = int64_t(1) << 20;        // rows between two looks at a stop
}  // namespace

double SlabRows::rows_to_read(int64_t s0, int64_t s1, int64_t want, double share) const {
    double rows = 0;
    const double each = std::max(4096.0, 1.5 * double(want) / std::max(share, 1e-12));
    for (int64_t s = s0; s <= std::min(s1, s0 + kSlabs - 1); s++) {
        const int slab = int(((s % kSlabs) + kSlabs) % kSlabs);
        rows += std::min(each, double(end(slab) - begin(slab)));
    }
    return rows;
}

std::shared_ptr<const SlabRows> SlabParts::sorted(const std::atomic<bool>& stop) const {
    const int64_t n = slab.size();
    const int S = SlabRows::kSlabs, T = std::max(1, int(std::thread::hardware_concurrency()) / 2);
    auto out = std::make_shared<SlabRows>();
    // a counting sort by slab, in T parts of the rows, then each slab by key
    std::vector<std::vector<int64_t>> count(static_cast<size_t>(T), std::vector<int64_t>(size_t(S), 0));
    auto part = [&](int64_t t) { return n / T * t + std::min<int64_t>(t, n % T); };
    // the rows of part t, a stretch at a time while nobody stops it
    auto rows_of = [&](int64_t t, const auto& each) {
        for (int64_t a = part(t), b = part(t + 1); a < b && !stop.load(std::memory_order_relaxed); a += kStopRows)
            for (int64_t i = a; i < std::min(b, a + kStopRows); i++) each(i);
    };
    plain_threads(T, T, stop, [&](int64_t t) {
        auto& c = count[size_t(t)];
        rows_of(t, [&](int64_t i) { c[slab[i]]++; });
    });
    if (stop) return nullptr;
    out->start_.assign(size_t(S) + 1, 0);
    int64_t at = 0;
    for (int s = 0; s < S; s++) {
        out->start_[size_t(s)] = at;
        for (auto& c : count) at += std::exchange(c[size_t(s)], at);
    }
    out->start_[size_t(S)] = at;
    out->rows_ = std::make_unique<Pages<uint32_t>>(n);
    auto& rows = *out->rows_;
    plain_threads(T, T, stop, [&](int64_t t) {
        auto& c = count[size_t(t)];
        rows_of(t, [&](int64_t i) { rows[c[slab[i]]++] = uint32_t(i); });
    });
    if (stop) return nullptr;
    plain_threads(T, S, stop, [&](int64_t s) {
        const int64_t a = out->start_[size_t(s)], b = out->start_[size_t(s) + 1];
        std::vector<std::pair<uint64_t, uint32_t>> v(static_cast<size_t>(b - a));
        for (int64_t i = a; i < b; i++) v[size_t(i - a)] = {key[int64_t(rows[i])], rows[i]};
        std::sort(v.begin(), v.end());
        for (int64_t i = a; i < b; i++) rows[i] = v[size_t(i - a)].second;
    });
    if (stop) return nullptr;
    return out;
}

// ------------------------------------------------------------------------------------------------ kept
namespace {
// (made once and never destroyed: a sort may still be running at exit)
struct Kept {
    std::string id;                          // the file and its size and time
    int axis = -1;                           // -1: the rows of the IDs
    int64_t bytes = 0;
    uint64_t used = 0;                       // the request that used it last
    std::shared_ptr<const IdRows> ids;
    std::shared_future<std::shared_ptr<const SlabRows>> slabs;
    std::shared_ptr<std::atomic<bool>> stop;       // ... their sort is not to go on
    bool done() const { return !slabs.valid() || slabs.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }
};
std::mutex& g_rows_lock = *new std::mutex;
std::list<Kept>& g_rows = *new std::list<Kept>;             // the one used last at the end
std::set<std::string>& g_large = *new std::set<std::string>;
uint64_t g_request = 0;

// up to a quarter of the memory (at most 16 GB), nothing while a job runs (cap_cubes)
int64_t rows_budget() { return cubes_capped() ? 0 : int64_t(std::min(0.25 * physical_memory_bytes(), 16e9)); }
int64_t rows_held() {                        // (under g_rows_lock)
    int64_t used = 0;
    for (const auto& x : g_rows) used += x.bytes;
    return used;
}
void let_go(Kept& k) {
    if (k.stop) k.stop->store(true);
}
// under g_rows_lock: the least recently used let go of until 'bytes' more fit, but not what this request or the one
// before it used; false when they do not fit so
bool make_room(int64_t bytes, bool try_only) {
    int64_t used = rows_held();
    for (auto it = g_rows.begin(); it != g_rows.end() && used + bytes > rows_budget();) {
        if (it->used + 1 >= g_request) {
            ++it;
            continue;
        }
        used -= it->bytes;
        if (try_only) {
            ++it;
        } else {
            let_go(*it);
            it = g_rows.erase(it);
        }
    }
    return used + bytes <= rows_budget();
}
bool keep(Kept k, const std::string& path, const std::string& read_as) {
    k.id = read_as;
    if (k.id.empty() || rows_identity(path) != read_as) return false;       // (another file by now)
    std::lock_guard<std::mutex> l(g_rows_lock);
    g_rows.remove_if([&](Kept& x) {
        if (x.id != k.id || x.axis != k.axis) return false;
        let_go(x);
        return true;
    });
    if (!make_room(k.bytes, false)) return false;
    k.used = g_request;
    g_rows.push_back(std::move(k));
    return true;
}
std::optional<Kept> find(const std::string& path, int axis) {
    const std::string id = rows_identity(path);
    if (id.empty()) return std::nullopt;
    std::lock_guard<std::mutex> l(g_rows_lock);
    for (auto it = g_rows.begin(); it != g_rows.end(); ++it)
        if (it->id == id && it->axis == axis) {
            it->used = g_request;
            g_rows.splice(g_rows.end(), g_rows, it);
            return g_rows.back();
        }
    return std::nullopt;
}
bool room_for(int64_t bytes) {
    std::lock_guard<std::mutex> l(g_rows_lock);
    return make_room(bytes, true);
}
}  // namespace

std::string rows_identity(const std::string& path) {
    const auto id = file_identity(path);
    return id ? path + "|" + *id : "";
}
void begin_rows_request() {
    std::lock_guard<std::mutex> l(g_rows_lock);
    g_request++;
}

std::shared_ptr<const IdRows> kept_id_rows(const std::string& path) {
    const auto k = find(path, -1);
    return k ? k->ids : nullptr;
}
void keep_id_rows(const std::string& path, const std::string& read_as, std::shared_ptr<const IdRows> r) {
    Kept k;
    k.bytes = r->bytes();
    k.ids = std::move(r);
    keep(std::move(k), path, read_as);
}
bool ids_too_large(const std::string& path) {
    const std::string id = rows_identity(path);
    std::lock_guard<std::mutex> l(g_rows_lock);
    return g_large.count(id) > 0;
}
void note_ids_too_large(const std::string& path) {
    const std::string id = rows_identity(path);
    std::lock_guard<std::mutex> l(g_rows_lock);
    g_large.insert(id);
}

void keep_slab_rows(const std::string& path, const std::string& read_as, int axis, std::shared_ptr<const SlabParts> parts) {
    Kept k;
    k.axis = axis;
    k.bytes = parts->slab.size() * 4;
    std::promise<std::shared_ptr<const SlabRows>> done;
    k.slabs = done.get_future().share();
    k.stop = std::make_shared<std::atomic<bool>>(false);
    const auto stop = k.stop;
    if (!keep(std::move(k), path, read_as)) return;
    try {
        std::thread([parts = std::move(parts), done = std::move(done), stop]() mutable {
            std::shared_ptr<const SlabRows> r;
            try {
                r = parts->sorted(*stop);
            } catch (const std::exception&) {      // (no memory for it: every particle is read again)
            }
            parts.reset();
            done.set_value(std::move(r));
        }).detach();
    } catch (const std::system_error&) {           // (no thread to be had: the promise is gone, and so is the entry)
        std::lock_guard<std::mutex> l(g_rows_lock);
        g_rows.remove_if([&](const Kept& x) { return x.stop == stop; });
    }
}
std::shared_ptr<const SlabRows> kept_slab_rows(const std::string& path, int axis, const std::function<void()>& check) {
    const auto k = find(path, axis);
    if (!k) return nullptr;
    while (k->slabs.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) check();
    try {
        return k->slabs.get();
    } catch (const std::future_error&) {
        return nullptr;
    }
}

int64_t particle_rows_held() {
    std::lock_guard<std::mutex> l(g_rows_lock);
    return rows_held();
}

int64_t drop_particle_rows() {
    std::lock_guard<std::mutex> l(g_rows_lock);
    int64_t freed = 0;
    for (auto& k : g_rows) {
        if (k.done()) freed += k.bytes;            // (a sort under way gives its memory back once it has stopped)
        let_go(k);
    }
    free_later(g_rows);
    return freed;
}

}  // namespace lamina::explore::flow
