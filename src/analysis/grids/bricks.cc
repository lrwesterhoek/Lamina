// The fast-read copies of a 3D output's grids (bricks.h: the format, the record, the reads); the command is
// tool_bricks.cc.
#include "bricks.h"

#include "../../posix_compat.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "../../field_table.h"
#include "../base/copy_kernels.h"
#include "fieldset.h"
#include "../runs/manifest.h"
#include "../base/util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

const char* const kSection = "bricks";

// reads 'len' bytes at 'off' of an open file, whole (a short file throws)
void read_at(int fd, unsigned char* dst, int64_t len, int64_t off, const std::string& path) {
    int64_t got = 0;
    while (got < len) {
        const ssize_t r = ::pread(fd, dst + got, size_t(std::min<int64_t>(len - got, int64_t(1) << 30)), off_t(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) throw std::runtime_error(fs::path(path).filename().generic_string() + (r == 0 ? ": shorter than its record" : ": cannot be read"));
        got += r;
    }
}

int threads_of(int threads) {
    if (threads > 0) return threads;
    return 8;   // (a disk's queue: more reads in flight than cores is what an SSD wants; 8 is ample)
}

// the density's n and bytes a value: the cube every brick copy of the output shares
std::pair<int64_t, int> output_shape(const std::string& root) {
    for (const char* sfx : {"a_den", "den"}) {
        const std::string p = root + "." + sfx;
        if (!fs::is_regular_file(p)) continue;
        const auto [n, item] = grid_shape_of(p, 1);
        if (n > 0) return {n, item};
    }
    return {0, 0};
}

// the table's components of a grid suffix in 3D ('a_' or none, then a row's suffix), 0 when no row has it
int table_ncomp(const std::string& sfx) {
    const std::string s = starts_with(sfx, "a_") ? sfx.substr(2) : sfx;
    for (const auto& r : fieldtable::kRows)
        if (s == r.suffix) return r.ncomp;
    return 0;
}

}  // namespace

// ------------------------------------------------------------------------------------------------- names and sizes

std::string bricks_dir(const std::string& root) {
    const fs::path p(root);
    return (p.parent_path() / "bricks").generic_string();
}

std::string bricks_path(const std::string& root, const std::string& suffix) {
    return (fs::path(bricks_dir(root)) / (fs::path(root).filename().generic_string() + "." + suffix)).generic_string();
}

std::string bricks_stamp_path(const std::string& root) { return bricks_path(root, "bricks.json"); }

std::optional<json::object> bricks_record(const std::string& root) {
    const auto sec = manifest_section(root, kSection);
    const auto own = read_json_file(bricks_stamp_path(root));
    if (!own || !own->is_object()) return sec;
    return sec ? newer_copies_record(*sec, own->as_object()) : own->as_object();
}

int64_t bricks_bytes(int64_t n, int64_t cell_bytes, int brick) {
    const int64_t nb = (n + brick - 1) / brick;
    return nb * nb * nb * int64_t(brick) * brick * brick * cell_bytes;
}

std::vector<std::string> brick_default_suffixes() { return {"a_den", "a_vel", "den", "vel"}; }

std::vector<std::string> brick_all_suffixes(const std::string& root) {
    std::set<std::string> out;
    for (const auto& r : fieldtable::kRows)
        for (const char* p : {"a_", ""}) {
            const std::string s = std::string(p) + r.suffix;
            if (fs::is_regular_file(root + "." + s)) out.insert(s);
        }
    return {out.begin(), out.end()};
}

// ------------------------------------------------------------------------------------------------- reading

struct BrickedGrid::File {
    int fd = -1;
    std::string path;
    ~File() {
        if (fd >= 0) ::close(fd);
    }
};

std::optional<BrickedGrid> bricked_grid(const std::string& root, const std::string& suffix) {
    std::string why;
    return bricked_grid(root, suffix, why);
}

std::optional<BrickedGrid> bricked_grid(const std::string& root_in, const std::string& suffix, std::string& why) {
    std::string root = root_in;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    try {
        const auto sec = bricks_record(root);
        if (!sec) {
            why = "no bricks record";
            return std::nullopt;
        }
        if (json_str(sec->at("format")) != kBricksFormat) {
            why = "the record is of another format (" + json_str(sec->at("format")) + ")";
            return std::nullopt;
        }
        const auto* files = sec->if_contains("files");
        const auto* rec = files && files->is_object() ? files->as_object().if_contains(suffix) : nullptr;
        if (!rec || !rec->is_object()) {
            why = "no copy of '" + suffix + "' is recorded";
            return std::nullopt;
        }
        const auto& r = rec->as_object();
        const std::string grid = root + "." + suffix;
        const FileStamp gs = file_stamp(grid);
        if (!gs.ok() || gs.size != json_int(r.at("size")) || gs.mtime_ns != json_int(r.at("mtime_ns"))) {
            why = "'" + fs::path(grid).filename().generic_string() + "' changed since its copy was made";
            return std::nullopt;
        }
        BrickedGrid g;
        g.path = bricks_path(root, suffix);
        g.grid = grid;
        g.n = json_int(sec->at("n"));
        g.brick = int(json_int(sec->at("brick")));
        g.ncomp = int(json_int(r.at("ncomp")));
        g.itemsize = int(json_int(r.at("itemsize")));
        if (g.n <= 0 || g.brick <= 0 || g.ncomp <= 0 || g.itemsize <= 0 ||
            gs.size != g.n * g.n * g.n * g.cell_bytes()) {
            why = "the record does not describe '" + fs::path(grid).filename().generic_string() + "'";
            return std::nullopt;
        }
        g.nb = (g.n + g.brick - 1) / g.brick;
        const FileStamp bs = file_stamp(g.path);
        const int64_t bytes = json_int(r.at("bytes"));
        if (!bs.ok() || bs.size != bytes || bytes != bricks_bytes(g.n, g.cell_bytes(), g.brick)) {
            why = "the copy '" + g.path + "' is missing or not of its recorded size";
            return std::nullopt;
        }
        auto f = std::make_shared<BrickedGrid::File>();
        f->path = g.path;
        f->fd = ::open(g.path.c_str(), O_RDONLY);
        if (f->fd < 0) {
            why = "cannot open " + g.path;
            return std::nullopt;
        }
        g.file_ = f;
        return g;
    } catch (const std::exception& e) {
        why = std::string("the bricks record cannot be read: ") + e.what();
        return std::nullopt;
    }
}

void BrickedGrid::read_box(const int64_t lo[3], const int64_t hi[3], std::vector<unsigned char>& out, int threads) const {
    int64_t cells = 1;
    for (int a = 0; a < 3; a++) cells *= std::max<int64_t>(0, std::min(hi[a], n) - std::max<int64_t>(lo[a], 0));
    out.resize(size_t(cells * cell_bytes()));
    read_box(lo, hi, out.data(), threads);
}

void BrickedGrid::read_box(const int64_t lo[3], const int64_t hi[3], unsigned char* out, int threads) const {
    for (int a = 0; a < 3; a++)
        if (lo[a] < 0 || hi[a] > n || lo[a] >= hi[a])
            throw std::runtime_error("bricks: the box [" + std::to_string(lo[a]) + ", " + std::to_string(hi[a]) +
                                     ") along axis " + std::to_string(a) + " is not within 0.." + std::to_string(n));
    const int64_t B = brick, cb = cell_bytes(), B3 = B * B * B;
    const int64_t h1 = hi[1] - lo[1], h2 = hi[2] - lo[2];
    // per brick the one byte range holding its cells of the box (file order: bricks in C order, ranges rising)
    struct Seg {
        int64_t off, len, start;   // file offset, bytes, offset within its brick
        int64_t b[3], l0[3], l1[3];
    };
    std::vector<Seg> segs;
    for (int64_t bx = lo[0] / B; bx <= (hi[0] - 1) / B; bx++)
        for (int64_t by = lo[1] / B; by <= (hi[1] - 1) / B; by++)
            for (int64_t bz = lo[2] / B; bz <= (hi[2] - 1) / B; bz++) {
                Seg s;
                const int64_t b[3] = {bx, by, bz};
                for (int a = 0; a < 3; a++) {
                    s.b[a] = b[a];
                    s.l0[a] = std::max(lo[a], b[a] * B) - b[a] * B;
                    s.l1[a] = std::min(hi[a], b[a] * B + B) - b[a] * B;
                }
                s.start = ((s.l0[0] * B + s.l0[1]) * B + s.l0[2]) * cb;
                const int64_t end = (((s.l1[0] - 1) * B + (s.l1[1] - 1)) * B + (s.l1[2] - 1) + 1) * cb;
                s.off = ((bx * nb + by) * nb + bz) * B3 * cb + s.start;
                s.len = end - s.start;
                segs.push_back(s);
            }
    // reads: segments close together (a gap up to 256 KB) as one
    struct Read {
        int64_t off, len;
        size_t first, last;   // segs [first, last)
    };
    constexpr int64_t kGap = int64_t(256) << 10;
    constexpr int64_t kMaxRead = int64_t(64) << 20;
    std::vector<Read> reads;
    for (size_t i = 0; i < segs.size(); i++) {
        if (!reads.empty()) {
            Read& r = reads.back();
            const int64_t gap = segs[i].off - (r.off + r.len);
            if (gap >= 0 && gap <= kGap && segs[i].off + segs[i].len - r.off <= kMaxRead) {
                r.len = segs[i].off + segs[i].len - r.off;
                r.last = i + 1;
                continue;
            }
        }
        reads.push_back({segs[i].off, segs[i].len, i, i + 1});
    }
    std::atomic<size_t> next{0};
    std::mutex err_lock;
    std::string err;
    auto work = [&] {
        std::vector<unsigned char> buf;
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= reads.size()) return;
            const Read& r = reads[k];
            try {
                buf.resize(size_t(r.len));
                read_at(file_->fd, buf.data(), r.len, r.off, path);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> l(err_lock);
                if (err.empty()) err = e.what();
                return;
            }
            for (size_t i = r.first; i < r.last; i++) {
                const Seg& s = segs[i];
                const unsigned char* base = buf.data() + (s.off - r.off) - s.start;   // the brick's first byte
                const int64_t run = (s.l1[2] - s.l0[2]) * cb;
                for (int64_t lx = s.l0[0]; lx < s.l1[0]; lx++)
                    for (int64_t ly = s.l0[1]; ly < s.l1[1]; ly++) {
                        const int64_t gx = s.b[0] * B + lx, gy = s.b[1] * B + ly, gz = s.b[2] * B + s.l0[2];
                        const unsigned char* src = base + ((lx * B + ly) * B + s.l0[2]) * cb;
                        unsigned char* dst = out + (((gx - lo[0]) * h1 + (gy - lo[1])) * h2 + (gz - lo[2])) * cb;
                        std::memcpy(dst, src, size_t(run));
                    }
            }
        }
    };
    const int nt = int(std::min<size_t>(size_t(threads_of(threads)), reads.size()));
    std::vector<std::thread> pool;
    for (int t = 1; t < nt; t++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    if (!err.empty()) throw std::runtime_error(err);
}

void BrickedGrid::read_slab(int axis, int64_t first, int64_t last, std::vector<unsigned char>& out, int threads) const {
    if (axis < 0 || axis > 2) throw std::runtime_error("bricks: axis " + std::to_string(axis) + " is not 0, 1 or 2");
    int64_t lo[3] = {0, 0, 0}, hi[3] = {n, n, n};
    lo[axis] = first;
    hi[axis] = last;
    read_box(lo, hi, out, threads);
}

void BrickedGrid::read_plane(int axis, int64_t index, std::vector<unsigned char>& out, int threads) const {
    read_slab(axis, index, index + 1, out, threads);
}

void BrickedGrid::read_plane_component(int axis, int64_t index, int c, std::vector<float>& out, int threads) const {
    if (c < 0 || c >= ncomp) throw std::runtime_error("bricks: component " + std::to_string(c) + " of " + std::to_string(ncomp));
    std::vector<unsigned char> raw;
    read_plane(axis, index, raw, threads);
    const size_t cells = size_t(n * n);
    out.resize(cells);
    for (size_t i = 0; i < cells; i++) {
        const unsigned char* p = raw.data() + (i * size_t(ncomp) + size_t(c)) * size_t(itemsize);
        if (itemsize == 4) {
            float v;
            std::memcpy(&v, p, 4);
            out[i] = v;
        } else if (itemsize == 8) {
            double v;
            std::memcpy(&v, p, 8);
            out[i] = float(v);
        } else {
            throw std::runtime_error("bricks: values of " + std::to_string(itemsize) + " bytes are not float32 or float64");
        }
    }
}

// ------------------------------------------------------------------------------------------------- writing

namespace {

// One pass over the grid file in x-slabs of B layers, each slab becoming one row of bricks (written in order); the next
// slab read while this one is rearranged and written.
void brick_file(const std::string& src, const std::string& dst, int64_t n, int64_t cb, int B) {
    const int64_t nb = (n + B - 1) / B, B3 = int64_t(B) * B * B;
    FILE* in = std::fopen(src.c_str(), "rb");
    if (!in) throw std::runtime_error("cannot open " + src);
    FILE* out = std::fopen(dst.c_str(), "wb");
    if (!out) {
        std::fclose(in);
        throw std::runtime_error("cannot write " + dst);
    }
    const int64_t layer = n * n * cb;
    auto read_slab = [&](int64_t bx, std::vector<unsigned char>& slab) {
        const int64_t nx = std::min<int64_t>(B, n - bx * B);
        slab.resize(size_t(nx * layer));
        if (std::fread(slab.data(), 1, slab.size(), in) != slab.size())
            throw std::runtime_error(src + ": shorter than " + std::to_string(n) + "^3 cells of " + std::to_string(cb) + " bytes");
    };
    try {
        std::vector<unsigned char> cur, nxt, row(size_t(nb * nb * B3 * cb));
        read_slab(0, cur);
        for (int64_t bx = 0; bx < nb; bx++) {
            std::future<void> ahead;
            if (bx + 1 < nb) ahead = std::async(std::launch::async, [&, bx] { read_slab(bx + 1, nxt); });
            const int64_t nx = std::min<int64_t>(B, n - bx * B);
            if (n % B != 0) std::fill(row.begin(), row.end(), 0);      // (the padding)
#pragma omp parallel for schedule(static)
            for (int64_t by = 0; by < nb; by++) {
                const int64_t ny = std::min<int64_t>(B, n - by * B);
                for (int64_t lx = 0; lx < nx; lx++)
                    brick_cells(row.data(), cur.data() + (lx * n + by * B) * n * cb, n, cb, B, lx, by * B * n, ny * n);
            }
            if (std::fwrite(row.data(), 1, row.size(), out) != row.size()) throw std::runtime_error("cannot write " + dst);
            if (ahead.valid()) {
                ahead.get();
                cur.swap(nxt);
            }
        }
        std::fflush(out);
        full_flush(out);
    } catch (...) {
        std::fclose(in);
        std::fclose(out);
        std::remove(dst.c_str());
        throw;
    }
    std::fclose(in);
    if (std::fclose(out) != 0) {
        std::remove(dst.c_str());
        throw std::runtime_error("cannot write " + dst);
    }
}

// The copies to make: of whole n^3 cubes; those the record vouches for stay (unless force)
struct Job {
    std::string sfx, path;
    FileStamp st;
    int64_t cb;
    int ncomp, itemsize;
};
struct Work {
    std::vector<Job> todo;
    int kept = 0;
    double need = 0, peak = 0;                  // the disk they take; ... at most meanwhile (an older copy goes once the new one is complete)
};
Work work_of(const std::string& root, const std::vector<std::string>& suffixes, int64_t n, int item, bool force) {
    Work w;
    std::set<std::string> seen;
    for (const auto& sfx : suffixes) {
        if (!seen.insert(sfx).second) continue;
        const std::string p = root + "." + sfx;
        if (!fs::is_regular_file(p)) continue;
        const FileStamp st = file_stamp(p);
        const int64_t cube = n * n * n;
        if (st.size <= 0 || st.size % cube != 0) continue;
        const int64_t cb = st.size / cube;
        int ncomp = table_ncomp(sfx), itemsize = 0;
        if (ncomp > 0 && cb % ncomp == 0) itemsize = int(cb / ncomp);
        else if (cb % item == 0) ncomp = int(cb / item), itemsize = item;
        else ncomp = 1, itemsize = int(cb);
        if (!force && bricked_grid(root, sfx)) {
            w.kept++;
            continue;
        }
        w.todo.push_back({sfx, p, st, cb, ncomp, itemsize});
    }
    for (const auto& j : w.todo) {
        std::error_code ec;
        const auto old_size = fs::file_size(bricks_path(root, j.sfx), ec);
        const double fresh = double(bricks_bytes(n, j.cb, kBrick));
        w.peak = std::max(w.peak, w.need + fresh);
        w.need += fresh - (ec ? 0.0 : double(old_size));
    }
    return w;
}

}  // namespace

bool bricks_missing(const std::string& root, const std::vector<std::string>& suffixes, double keep_free_bytes) {
    const auto [n, item] = output_shape(root);
    if (!n) return false;
    const Work w = work_of(root, suffixes, n, item, false);
    const std::string parent = fs::path(root).parent_path().generic_string();
    return !w.todo.empty() && (keep_free_bytes <= 0 || disk_free_bytes(parent.empty() ? "." : parent) - w.need >= keep_free_bytes);
}

std::string write_bricks(const std::string& root_in, const std::vector<std::string>& suffixes, bool force, double keep_free,
                         double keep_free_bytes) {
    std::string root = root_in;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    const auto shape = output_shape(root);
    const int64_t n = shape.first;
    const int item = shape.second;
    if (!n) return root + ": no 3D density grid: nothing to do";
    const int B = kBrick;
    // the copies a run made with its grids: on the disk for good, then in the manifest
    if (const std::string stamp = bricks_stamp_path(root); fs::is_regular_file(stamp)) {
        if (const auto own = read_json_file(stamp); own && own->is_object())
            if (const auto* f = own->as_object().if_contains("files"); f && f->is_object())
                for (const auto& kv : f->as_object()) full_flush_path(bricks_path(root, std::string(kv.key())));
        update_manifest(root, [&](json::object& m) {
            if (const auto all = bricks_record(root)) m[kSection] = *all;
        });
        std::error_code ec;
        fs::remove(stamp, ec);
    }
    const Work work = work_of(root, suffixes, n, item, force);
    const std::vector<Job>& todo = work.todo;
    const int kept = work.kept;
    const double need = work.need, peak = work.peak;
    if (todo.empty())
        return root + ": " + (kept ? "up to date (" + std::to_string(kept) + " grids)" : std::string("no grid to copy"));
    const std::string dir = bricks_dir(root);
    const std::string parent = fs::path(root).parent_path().generic_string();
    const std::string where = parent.empty() ? "." : parent;
    const double free_now = disk_free_bytes(where);
    if (keep_free > 0 || keep_free_bytes > 0) {
        std::error_code ec;
        const auto space = fs::space(where, ec);
        const double share = !ec && space.capacity > 0 ? keep_free * double(space.capacity) : 0.0;
        const double floor = std::max(share, keep_free_bytes);
        if (floor > 0 && free_now - need < floor)
            return root + ": no fast-read copies: " +
                   (need > 0 ? gb::disk(need) + " would leave less than " : std::string("less than ")) +
                   (share >= keep_free_bytes ? std::to_string(int(std::lround(keep_free * 100))) + "% of " + where
                                             : gb::disk(keep_free_bytes) + " of " + where) +
                   " free (" + gb::disk(free_now) + " free now; 'lamina bricks " + root + "' makes them anyway)";
    }
    if (free_now > 0 && free_now < peak + 1e9)
        throw std::runtime_error(root + ": " + where + " needs " + gb::disk(peak) + " free for the fast-read copies");
    fs::create_directories(dir);
    const auto t0 = std::chrono::steady_clock::now();
    int written = 0;
    double bytes = 0;
    for (const auto& j : todo) {
        const std::string final = bricks_path(root, j.sfx);
        const std::string part = final + ".partial";
        brick_file(j.path, part, n, j.cb, B);
        if (!(file_stamp(j.path) == j.st)) {      // written meanwhile: not vouched for
            std::remove(part.c_str());
            continue;
        }
        // the record goes first out of the way of the new copy, then in once it is in place
        update_manifest(root, [&](json::object& m) {
            if (auto* s = m.if_contains(kSection); s && s->is_object())
                if (auto* f = s->as_object().if_contains("files"); f && f->is_object()) f->as_object().erase(j.sfx);
        });
        put_in_place(part, final);
        update_manifest(root, [&](json::object& m) {
            json::object sec;
            if (auto* s = m.if_contains(kSection); s && s->is_object()) sec = s->as_object();
            const bool same = sec.contains("format") && json_str(sec.at("format")) == kBricksFormat && sec.contains("n") &&
                              json_int(sec.at("n")) == n && sec.contains("brick") && json_int(sec.at("brick")) == B;
            json::object files;
            if (same && sec.contains("files") && sec.at("files").is_object()) files = sec.at("files").as_object();
            json::object rec;
            rec["size"] = j.st.size;
            rec["mtime_ns"] = j.st.mtime_ns;
            rec["ncomp"] = j.ncomp;
            rec["itemsize"] = j.itemsize;
            rec["bytes"] = bricks_bytes(n, j.cb, B);
            files[j.sfx] = rec;
            json::object out;
            out["format"] = kBricksFormat;
            out["prefix"] = fs::path(root).filename().generic_string();
            out["n"] = n;
            out["brick"] = B;
            out["files"] = files;
            m[kSection] = out;
        });
        written++;
        bytes += double(bricks_bytes(n, j.cb, B));
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char b[96];
    std::snprintf(b, sizeof b, " (%s) in %.0f s", gb::disk(bytes).c_str(), secs);
    return root + ": " + std::to_string(written) + " fast-read copies of " + std::to_string(n) + "^3 grids" + b +
           (kept ? ", " + std::to_string(kept) + " up to date" : std::string());
}

}  // namespace lamina
