#include "explore_map_ranges.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <vector>

#include <QElapsedTimer>

#include "../posix_compat.h"
#include "../analysis/base/cancel.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/base/free_later.h"
#include "../analysis/base/grid.h"
#include "../analysis/explore/grid_planes.h"
#include "../analysis/explore/smoothed_cube.h"
#include "../analysis/base/util.h"
#include "../analysis/explore/vector_field.h"
#include "vector_arrows.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;

namespace {

// the axis a slab map's range is averaged along: x, the quickest to read, unless the component of a vector or tensor is
// shown, which averages out differently along each
int slab_range_axis(const MapRequest& q) {
    return q.vectors || (!q.component.empty() && q.component.find_first_not_of("xyz") == std::string::npos) ? q.axis : 0;
}

// the colour range of a field over the whole cube: 16 x-planes, smoothed as the map is; of a slab
// map 16 slabs, of a map smoothed in 3D 16 planes of the smoothed cube
class RangeCache {
public:
    std::optional<std::pair<double, double>> get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        auto it = map_.find(key);
        if (it == map_.end()) return std::nullopt;
        return it->second;
    }
    void put(const std::string& key, std::pair<double, double> v) {
        std::lock_guard<std::mutex> l(m_);
        if (map_.size() > 20000) map_.clear();         // (some hundred bytes each)
        map_[key] = v;
    }
    // the range kept under 'prefix' + a smoothing (the key's last part) nearest to 'sigma'
    std::optional<std::pair<double, double>> nearest(const std::string& prefix, double sigma) {
        std::lock_guard<std::mutex> l(m_);
        std::optional<std::pair<double, double>> best;
        double gap = 0;
        for (auto it = map_.lower_bound(prefix); it != map_.end() && it->first.compare(0, prefix.size(), prefix) == 0;
             ++it) {
            const std::string tail = it->first.substr(prefix.size());
            if (tail.find('|') != std::string::npos) continue;
            const double d = std::fabs(std::atof(tail.c_str()) - sigma);
            if (!best || d < gap) best = it->second, gap = d;
        }
        return best;
    }

private:
    std::mutex m_;
    std::map<std::string, std::pair<double, double>> map_;
};

RangeCache& g_ranges = *new RangeCache;

std::string kept_key(const MapRequest& q, double sigma);

// The whole-cube ranges kept between sessions: each range found is appended to
// '<lamina cache>/explore/ranges-v1.tsv' with the identity of the files it was read from and of this program, and a
// later session takes it from there while those are unchanged instead of reading its 16 planes again (a 1024^3
// mean-field derivative's are a pass over the 12.9 GB velocity grid). The values are kept to the last bit (the same
// colours). LAMINA_NO_KEPT_RANGES: neither read nor written.
class KeptRanges {
public:
    // the ranges kept for this map's field (at every smoothing) into g_ranges: once per field and session
    void load(const MapRequest& q) {
        if (off()) return;
        const std::string prefix = prefix_of(q), now = files_key(q) + prefix;
        {
            std::lock_guard<std::mutex> l(m_);
            if (loaded_.count(now)) return;
            if (!read_) read_locked();
        }
        const std::string ident = identity(q);
        std::lock_guard<std::mutex> l(m_);
        if (!loaded_.insert(now).second) return;
        if (ident.empty()) return;
        auto [a, b] = disk_.equal_range(prefix);
        for (auto it = a; it != b; ++it)
            if (it->second.ident == ident && !g_ranges.get(now + it->second.sigma))
                g_ranges.put(now + it->second.sigma, {it->second.lo, it->second.hi});
    }
    // a range just found, kept for the next sessions
    void keep(const MapRequest& q, double sigma, std::pair<double, double> r) {
        if (off()) return;
        const std::string key = kept_key(q, sigma), prefix = prefix_of(q), ident = identity(q);
        if (ident.empty() || key.size() <= prefix.size()) return;
        const std::string line = prefix + '\t' + key.substr(prefix.size()) + '\t' + ident + '\t' + num(r.first) +
                                 '\t' + num(r.second);
        if (std::count(line.begin(), line.end(), '\t') != 4 || line.find('\n') != std::string::npos) return;
        const std::string text = line + "\n";
        std::lock_guard<std::mutex> l(m_);
        std::error_code ec;
        fs::create_directories(fs::path(path()).parent_path(), ec);
        const int fd = ::open(path().c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) return;
        const ssize_t w = ::write(fd, text.data(), text.size());      // (one write: whole lines beside other sessions)
        (void)w;
        ::close(fd);
    }

private:
    static bool off() {
        static const bool v = Env::flag("LAMINA_NO_KEPT_RANGES");
        return v;
    }
    static std::string path() {
        static const std::string p = lamina::cache_root() + "/explore/ranges-v1.tsv";
        return p;
    }
    static std::string num(double v) {
        char b[40];
        std::snprintf(b, sizeof b, "%.17g", v);
        return b;
    }
    static std::string prefix_of(const MapRequest& q) {
        std::string k = kept_key(q, 0.0);
        k.resize(k.rfind('|') + 1);
        return k;
    }
    // the files the range is read from and the range code's version, as they are now ('' when one cannot be read).
    // The version, not the app's binary: an app update that leaves the ranges alone keeps them (Mac round 4: every
    // update made every output a first visit again, ~1.9 GB and seconds of planes each). BUMP kRangeCode when
    // whole_cube_range, its planes, smoothing or clipping change what a range comes out as (tests/py_lamina_explore_tab_test.py
    // t_kept_ranges holds the fixture's density range and fails until the new one is recorded there).
    static constexpr const char* kRangeCode = "range-code-1";
    static std::string identity(const MapRequest& q) {
        const std::string files = files_key(q);
        return files.empty() ? "" : kRangeCode + std::string(Env::flag("LAMINA_NO_RANGE_FFT") ? ";nofft" : "") + files;
    }
    // the kept ranges, once a session; a file grown past 4 MB keeps its last 20000 lines
    void read_locked() {
        read_ = true;
        std::ifstream in(path());
        if (!in) return;
        std::vector<std::string> lines;
        for (std::string line; std::getline(in, line);) lines.push_back(std::move(line));
        in.close();
        for (const std::string& line : lines) {
            std::array<std::string, 5> f;
            size_t at = 0, k = 0;
            for (; k < 5; k++) {
                const size_t tab = line.find('\t', at);
                f[k] = line.substr(at, tab == std::string::npos ? std::string::npos : tab - at);
                if (tab == std::string::npos) break;
                at = tab + 1;
            }
            if (k != 4) continue;
            char* end = nullptr;
            const double lo = std::strtod(f[3].c_str(), &end);
            if (end == f[3].c_str()) continue;
            const double hi = std::strtod(f[4].c_str(), &end);
            if (end == f[4].c_str()) continue;
            disk_.emplace(f[0], Entry{f[1], f[2], lo, hi});
        }
        std::error_code ec;
        if (fs::file_size(path(), ec) > (4u << 20) && !ec && lines.size() > 20000) {
            const std::string tmp = path() + "." + std::to_string(::getpid()) + ".tmp";
            {
                std::ofstream out(tmp, std::ios::trunc);
                for (size_t i = lines.size() - 20000; i < lines.size(); i++) out << lines[i] << "\n";
            }
            fs::rename(tmp, path(), ec);
            if (ec) fs::remove(tmp, ec);
        }
    }
    struct Entry {
        std::string sigma, ident;
        double lo, hi;
    };
    std::mutex m_;
    bool read_ = false;
    std::set<std::string> loaded_;                     // the fields (their files' and kept keys) taken from the file
    std::multimap<std::string, Entry> disk_;
};

KeptRanges& g_kept_ranges = *new KeptRanges;

// the whole-cube range's planes of a field as read (unsmoothed), the last few (at most kRangePlaneBytes)
class RangePlanes {
public:
    using Planes = std::shared_ptr<const std::vector<ex::Plane>>;
    Planes get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        for (auto it = kept_.begin(); it != kept_.end(); ++it)
            if (it->first == key) {
                kept_.splice(kept_.end(), kept_, it);
                return kept_.back().second;
            }
        return nullptr;
    }
    void put(const std::string& key, Planes p) {
        static constexpr int64_t kRangePlaneBytes = int64_t(2e9);
        static constexpr int64_t kRangePlaneBytesCapped = int64_t(300e6);     // a job runs: about two fields' planes
        const int64_t limit = capped_ ? kRangePlaneBytesCapped : kRangePlaneBytes;
        auto bytes = [](const Planes& q) {
            int64_t b = 0;
            for (const auto& x : *q) b += int64_t(x.v.size() * sizeof(double));
            return b;
        };
        std::lock_guard<std::mutex> l(m_);
        int64_t used = bytes(p);
        if (used > limit) return;
        for (const auto& e : kept_) used += bytes(e.second);
        while (!kept_.empty() && used > limit) {
            used -= bytes(kept_.front().second);
            kept_.pop_front();
        }
        kept_.emplace_back(key, std::move(p));
    }
    // the last maps' planes as their ranges take them, smoothed, one after the other: another clip or scale of the same
    // map only counts them again (key: the planes' and the smoothing; not kept while a job runs)
    struct Smoothed {
        std::shared_ptr<const double[]> v;
        size_t n = 0;
    };
    Smoothed smoothed(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        for (auto it = smoothed_.begin(); it != smoothed_.end(); ++it)
            if (it->first == key) {
                smoothed_.splice(smoothed_.end(), smoothed_, it);
                return smoothed_.back().second;
            }
        return {};
    }
    void put_smoothed(const std::string& key, const Smoothed& s) {
        static constexpr size_t kSmoothedBytes = size_t(1e9);
        std::lock_guard<std::mutex> l(m_);
        size_t used = s.n * sizeof(double);
        for (const auto& e : smoothed_) used += e.second.n * sizeof(double);
        while (!smoothed_.empty() && (capped_ || used > kSmoothedBytes)) {
            used -= smoothed_.front().second.n * sizeof(double);
            smoothed_.pop_front();
        }
        if (!capped_ && used <= kSmoothedBytes) smoothed_.emplace_back(key, s);
    }
    // a job's start, memory pressure: let go of them all; the bytes held (what a range pass still using one keeps
    // stays until it is done)
    void cap(bool on) { capped_ = on; }      // a job runs (job_started .. job_ended): the smaller limit
    int64_t held() {
        std::lock_guard<std::mutex> l(m_);
        return held_locked();
    }
    int64_t clear() {
        std::lock_guard<std::mutex> l(m_);
        const int64_t b = held_locked();
        free_later(kept_, smoothed_);
        return b;
    }

private:
    int64_t held_locked() const {
        int64_t b = 0;
        for (const auto& e : kept_)
            for (const auto& x : *e.second) b += int64_t(x.v.size() * sizeof(double));
        for (const auto& e : smoothed_) b += int64_t(e.second.n * sizeof(double));
        return b;
    }
    std::mutex m_;
    std::atomic<bool> capped_{false};
    std::list<std::pair<std::string, Planes>> kept_;
    std::list<std::pair<std::string, Smoothed>> smoothed_;
};

RangePlanes& g_range_planes = *new RangePlanes;

std::string kept_key(const MapRequest& q, double sigma) {
    std::string of;                      // the map's values where they are not the grid's own cells
    if (q.thickness > 1) of = std::to_string(q.thickness) + "xyz"[slab_range_axis(q)] + "|";
    else if (smoothed_cube(q)) of = "3d|";
    // (vectors: those in the planes along this axis, whose blocks of cells the arrows stand for)
    const std::string component = q.vectors ? std::string(ex::kVectors) + "xyz"[q.axis] : q.component;
    char key[512];
    std::snprintf(key, sizeof key, "%s|%s|%s|%s|%d|%.6g|%d|%s%.6g", q.out->root.c_str(), q.field.c_str(),
                  component.c_str(), q.gradient.c_str(), int(q.log), q.clip, int(q.symmetric), of.c_str(), sigma);
    return key;
}

}  // namespace

std::string range_key(const MapRequest& q, double sigma) { return files_key(q) + kept_key(q, sigma); }

std::string range_key(const MapRequest& q) {
    return range_key(q, q.out->smooth_cells(q.smooth_mpc));
}

std::optional<std::pair<double, double>> nearest_cube_range(const MapRequest& q) {
    if (!q.out || q.range_mode != "cube" || q.fixed) return std::nullopt;
    g_kept_ranges.load(q);
    std::string key = range_key(q, 0.0);
    key.resize(key.rfind('|') + 1);
    return g_ranges.nearest(key, q.out->smooth_cells(q.smooth_mpc));
}

std::optional<std::pair<double, double>> kept_cube_range(const MapRequest& q) {
    if (!q.out || q.range_mode != "cube" || q.fixed) return std::nullopt;
    g_kept_ranges.load(q);
    return g_ranges.get(range_key(q));
}

namespace {

// the slabs or planes a whole-cube range is found from (thick slabs: fewer, at most twice the grid's cells)
int range_slabs(const ex::OutputSet& o, int64_t thickness) {
    return thickness > 1 ? int(std::clamp<int64_t>(2 * o.n / thickness, 1, 16)) : 16;
}

}  // namespace

std::array<std::string, 2> vector_parts(int dim, int axis) {
    const auto rest = rest_of(dim == 2 ? 2 : axis);
    return {std::string(1, "xyz"[rest[0]]), std::string(1, "xyz"[rest[1]])};
}

namespace {

// is the cube smoothed in 3D that a map is of (of vectors: both) in memory
bool smoothed_ready(const MapRequest& q, double sigma) {
    if (!q.vectors) return ex::smoothed3d_kept(*q.out, q.field, q.component, sigma);
    const auto parts = vector_parts(q.out->dim, q.axis);
    return std::all_of(parts.begin(), parts.end(), [&](const auto& c) { return ex::smoothed3d_kept(*q.out, q.field, c, sigma); });
}

// the whole cube's range of a map of vectors: the speeds of the arrows on planes or slabs through it
std::pair<double, double> vectors_cube_range(const MapRequest& q, double sigma) {
    const ex::OutputSet& o = *q.out;
    // the last maps' speeds are kept: another clip or scale only counts them again
    constexpr size_t kKept = 8;
    static std::mutex m;
    static std::list<std::pair<std::string, std::vector<double>>> kept;
    MapRequest any = q;
    any.log = false, any.clip = 0;
    const std::string of = range_key(any, sigma);
    std::vector<double> speeds;
    {
        std::lock_guard<std::mutex> g(m);
        const auto at = std::find_if(kept.begin(), kept.end(), [&](const auto& k) { return k.first == of; });
        if (at != kept.end()) kept.splice(kept.begin(), kept, at), speeds = at->second;
    }
    if (speeds.empty()) {
        const bool cube3 = smoothed_cube(q);          // (off the cubes the map keeps in memory, never made for this)
        if (cube3 && !smoothed_ready(q, sigma)) throw ex::Smooth3DRefused("the smoothed cube is gone");
        const auto planes = o.dim == 2 ? std::vector<int64_t>{0} : ex::range_planes(o.n, range_slabs(o, q.thickness));
        const int across = o.dim == 2 ? 2 : q.thickness > 1 ? q.axis : 0;       // (x-planes are the quickest to read)
        const auto rest = rest_of(o.dim == 2 ? 2 : q.axis);
        // (side by side, a plane a thread: each is read, smoothed and added up on one)
        const int64_t count = int64_t(planes.size());
        std::vector<std::vector<double>> found(static_cast<size_t>(count));
        std::vector<std::exception_ptr> wrong(static_cast<size_t>(count));
        const std::atomic<bool>* const flag = lamina::cancel_flag();
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t k = 0; k < count; k++) {
            try {
                const lamina::CancelScope scope(flag);
                const ex::PlanesPassing passing;
                lamina::stop_if_cancelled();
                const auto f = ex::vector_field(o, q.field, across, planes[size_t(k)], sigma, q.gradient, q.thickness, rest, cube3);
                if (!f) throw std::runtime_error("no vectors in " + q.field);
                found[size_t(k)] = blocks_shown(*f, {}, ex::kVectorsPerSide).speed;
            } catch (...) {
                wrong[size_t(k)] = std::current_exception();
            }
        }
        for (const auto& w : wrong)
            if (w) std::rethrow_exception(w);
        for (const auto& b : found) speeds.insert(speeds.end(), b.begin(), b.end());
        std::lock_guard<std::mutex> g(m);
        kept.emplace_front(of, speeds);
        if (kept.size() > kKept) kept.pop_back();
    }
    const auto v = ex::value_range(speeds, q.log, q.clip, 100.0 - q.clip);
    g_ranges.put(range_key(q, sigma), v);
    g_kept_ranges.keep(q, sigma, v);
    return v;
}

}  // namespace

std::string range_planes_of(const MapRequest& q) {
    std::string s = q.out->root + "|" + q.field + "|" + q.component + "|" + q.gradient;
    if (q.thickness > 1) s += "|" + std::to_string(q.thickness) + "xyz"[slab_range_axis(q)];
    return s;
}

namespace {

std::string range_planes_key(const MapRequest& q) { return range_planes_of(q) + files_key(q); }     // (a rewritten grid: read again)

}  // namespace

std::pair<double, double> whole_cube_range(const MapRequest& q, double sigma,
                                           std::optional<std::pair<int, int64_t>> also) {
    const ex::OutputSet& o = *q.out;
    const std::string key = range_key(q, sigma);
    g_kept_ranges.load(q);
    if (auto v = g_ranges.get(key)) return *v;
    if (q.vectors) return vectors_cube_range(q, sigma);
    static const bool times = Env::flag("LAMINA_RANGE_TIMES");     // (timing checks)
    QElapsedTimer clk;
    clk.start();
    // the range's planes as read (before the smoothing): kept, so another smoothing of the same field reads nothing
    // (thick slabs: fewer, at most twice the grid's cells)
    const bool slab = q.thickness > 1, cube3 = smoothed_cube(q);
    const auto planes = o.dim == 2 ? std::vector<int64_t>{0}
                                   : ex::range_planes(o.n, range_slabs(o, q.thickness));
    const std::string pkey = range_planes_key(q);
    char width[40];
    std::snprintf(width, sizeof width, "|%.17g", sigma);
    RangePlanes::Smoothed all = cube3 ? RangePlanes::Smoothed{} : g_range_planes.smoothed(pkey + width);
    qint64 t_read = 0;
    if (!all.v) {
        std::shared_ptr<const std::vector<ex::Plane>> got = cube3 ? nullptr : g_range_planes.get(pkey);
        if (cube3) {                         // (off the smoothed cube the map keeps in memory, never made for this)
            if (!smoothed_ready(q, sigma)) throw ex::Smooth3DRefused("the smoothed cube is gone");
            std::vector<ex::Plane> p;
            for (int64_t i : planes) p.push_back(ex::map_plane(o, q.field, 0, i, q.component, q.gradient, sigma, true));
            got = std::make_shared<const std::vector<ex::Plane>>(std::move(p));
        } else if (!got) {
            got = std::make_shared<const std::vector<ex::Plane>>(
                slab ? ex::slab_planes(o, q.field, slab_range_axis(q), planes, q.thickness, q.component, q.gradient)
                     : ex::slices(o, q.field, o.dim == 2 ? 2 : 0, planes, q.component, q.gradient, true, also));
            g_range_planes.put(pkey, got);
        }
        t_read = clk.elapsed();
        std::vector<size_t> at;
        for (const ex::Plane& p : *got) at.push_back(all.n), all.n += p.v.size();
        // (not zero-filled first: every value is written below, the pages touched by the threads that write them)
        const std::shared_ptr<double[]> to(new double[all.n]);
        // the planes smoothed side by side (one a thread), each into its place: a whole periodic plane above a few cells
        // by FFT (its cost does not grow with the width; the range differs at rounding level from the direct sums')
        const bool fft = sigma > ex::kRangeFftAbove && o.wraps() && !Env::flag("LAMINA_NO_RANGE_FFT");
#pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < got->size(); k++) {
            const ex::Plane& src = (*got)[k];
            double* dst = to.get() + at[k];
            if (!(sigma > 0) || cube3) {
                std::copy(src.v.begin(), src.v.end(), dst);
                continue;
            }
            if (fft && ex::smooth_periodic_fft(src.v.data(), src.n0, src.n1, sigma, dst)) continue;
            ex::Plane p = src;
            ex::smooth(p, sigma, o.wraps());
            std::copy(p.v.begin(), p.v.end(), dst);
        }
        all.v = to;
        if (!cube3) g_range_planes.put_smoothed(pkey + width, all);
    }
    const qint64 t_smooth = clk.elapsed();
    const auto r = ex::value_range(all.v.get(), int64_t(all.n), q.log, q.clip, 100.0 - q.clip, q.symmetric, true);
    if (times)
        std::fprintf(stderr, "range %s: planes %lld ms, smoothed %lld ms, range %lld ms\n", q.field.c_str(),
                     (long long)t_read, (long long)(t_smooth - t_read), (long long)(clk.elapsed() - t_smooth));
    g_ranges.put(key, r);
    g_kept_ranges.keep(q, sigma, r);
    return r;
}

namespace {

// a range of more cells than this is found after the map is drawn (provisional_first), a slab's from fewer of them
constexpr double kRangeAtOnce = 1 << 24;

}  // namespace

MapRequest light_map(const MapRequest& q) {
    MapRequest d = q;
    d.field = "density", d.component = "value", d.gradient = "stored";
    d.log = true, d.symmetric = d.vectors = d.light = d.arrows = d.contours = false;
    d.range_mode = "cube", d.clip = ex::kLightClip;
    d.fixed.reset(), d.preview_range.reset(), d.other.reset();
    if (q.zoom || !q.hires.empty()) d.thickness = 1, d.smooth3d = false;
    d.zoom.reset(), d.hires.clear();
    const ex::OutputSet& o = *q.out;
    if (d.thickness > 1 && range_slabs(o, d.thickness) * double(o.n) * double(o.n) * double(d.thickness) > kRangeAtOnce) d.thickness = 1;
    return d;
}

ex::MapCost range_cost(const MapRequest& q) {
    if (!q.out || q.out->dim != 3 || q.other || q.range_mode != "cube" || q.fixed || kept_cube_range(q)) return {};
    ex::MapAsk a = map_ask(q);
    if (a.smooth3d || g_range_planes.get(range_planes_key(q))) return {};
    const bool slab = q.thickness > 1;
    a.axis = !slab ? 0 : q.vectors ? q.axis : slab_range_axis(q);
    const auto planes = ex::range_planes(q.out->n, range_slabs(*q.out, q.thickness));
    a.index = planes.front();                    // (all of them are read, or found, together)
    ex::MapCost cost = ex::map_cost(*q.out, a);
    cost.read = std::min(cost.read * int64_t(planes.size()), cost.most);      // (a small file is read whole for one)
    return cost;
}

ex::MapCost whole_cost(const MapRequest& q) {
    const ex::MapCost range = range_cost(q);
    ex::MapCost all = range;
    const auto add = [&](const ex::OutputSet& o, const ex::MapAsk& a) {
        const ex::MapCost one = ex::map_cost(o, a);
        all.pass |= one.pass, all.read += one.read, all.most += one.most;
    };
    const ex::MapAsk a = map_ask(q);
    add(*q.out, a);
    if (q.other) {
        ex::MapAsk b = a;
        b.index = std::min(q.other->n - 1, a.index * q.other->n / std::max<int64_t>(1, q.out->n));
        b.thickness = std::max<int64_t>(1, a.thickness * q.other->n / std::max<int64_t>(1, q.out->n));
        add(*q.other, b);
    } else {
        all.most = std::max<int64_t>(range.most, all.most - range.most);        // (the range's files are the map's)
        all.read = std::min(all.read, all.most);
        if (q.light && q.field != "density") {
            const ex::MapCost of = range_cost(light_map(q));
            add(*q.out, light_ask(q));
            all.read += of.read, all.most += of.most;
        }
    }
    return all;
}

namespace {

// a map in whole-cube colours whose range is not known yet is drawn first in colours at hand and again once RangeWorker
// has found the range: a smoothing change in the range at the nearest smoothing found (its 16 planes smoothed again
// cost several times the map), a mean-field derivative in the plane's own colours (the range's
// pass over the velocity grid takes several times the plane's, ~3 s for 16 planes on an M1 Max), and so a
// slab map or one smoothed in 3D whose range reads more than kRangeAtOnce cells, and any map whose range takes more than
// range_read() bytes from the disk.
// The colours to draw it in first (nullopt: the plane's own); false: the map drawn as asked at once
double range_read() {                               // (LAMINA_PROVISIONAL_BYTES: tests, small grids too)
    static const double v = std::max(0.0, Env::real("LAMINA_PROVISIONAL_BYTES", 5e7));
    return v;
}

bool range_takes_long(const MapRequest& q) {
    const double cells = 16.0 * double(q.out->n) * double(q.out->n) * double(q.thickness);
    return ((q.thickness > 1 || smoothed_cube(q)) && cells > kRangeAtOnce) || double(range_cost(q).read) > range_read();
}

// the density files that no range could be found of: the map without its brightness, not looked for again
class NoLight {
public:
    void add(const std::string& files) {
        std::lock_guard<std::mutex> l(m_);
        files_.insert(files);
    }
    bool has(const std::string& files) {
        std::lock_guard<std::mutex> l(m_);
        return files_.count(files) > 0;
    }

private:
    std::mutex m_;
    std::set<std::string> files_;
};

NoLight& g_no_light = *new NoLight;

}  // namespace

void no_light(const MapRequest& q) { g_no_light.add(light_files(q)); }

std::optional<MapRequest> light_wanted(const MapRequest& q) {
    if (!q.light || q.other || q.field == "density" || !q.out || q.out->dim != 3) return std::nullopt;
    MapRequest d = light_map(q);
    if (kept_cube_range(d)) return std::nullopt;
    if (smoothed_cube(d) && !smoothed_ready(d, d.out->smooth_cells(d.smooth_mpc))) d.smooth3d = false;
    if (kept_cube_range(d) || g_no_light.has(light_files(q))) return std::nullopt;
    return d;
}

bool provisional_first(const MapRequest& q, std::optional<std::pair<double, double>>* colours) {
    if (!q.out || q.preview_range || q.zoom || q.other || !q.hires.empty() || q.preview || q.preview_of || q.out->dim != 3 ||
        Env::flag("LAMINA_NO_PROVISIONAL") || Env::flag("LAMINA_NO_RANGE_AHEAD"))
        return false;
    const auto kept = kept_cube_range(q);
    if (const auto d = light_wanted(q); d && range_takes_long(*d)) {       // (the brightness by a range at hand)
        if (colours) *colours = kept ? kept : nearest_cube_range(q);
        return true;
    }
    if (q.fixed || q.range_mode != "cube" || kept) return false;
    const auto near = nearest_cube_range(q);
    if (colours) *colours = near;
    return near || q.out->computes_mean_field(q.field, q.gradient) || range_takes_long(q);
}

bool range_known(const MapRequest& q, double sigma) { return g_ranges.get(range_key(q, sigma)).has_value(); }

int64_t range_planes_held() { return g_range_planes.held(); }

int64_t drop_range_planes() { return g_range_planes.clear(); }

void cap_range_planes(bool on) { g_range_planes.cap(on); }

std::pair<double, double> slice_range(const MapRequest& q, double sigma) {
    const ex::OutputSet& o = *q.out;
    ex::Plane p;
    if (q.thickness > 1 && o.dim == 3) {
        p = ex::slab_plane(o, q.field, q.axis, q.index, q.thickness, q.component, q.gradient);
        ex::smooth(p, sigma, o.wraps());
    } else {
        p = ex::map_plane(o, q.field, q.axis, q.index, q.component, q.gradient, sigma, q.smooth3d);
    }
    return ex::value_range(p.v, q.log, q.clip, 100.0 - q.clip, q.symmetric);
}

std::pair<double, double> part_range(const ex::Plane& p, const std::array<double, 4>& v, bool log, double clip, bool symmetric) {
    const int64_t n0 = p.n0, n1 = p.n1;
    const auto first = [](double f, int64_t n) { return std::max<int64_t>(0, int64_t(std::floor(f * double(n) + 1e-6))); };
    const auto last = [](double f, int64_t n) { return std::min<int64_t>(n, int64_t(std::ceil(f * double(n) - 1e-6))); };
    const int64_t r0 = first(v[0], n0), r1 = last(v[2], n0), c0 = n1 - last(v[3], n1), c1 = n1 - first(v[1], n1);
    if (r1 - r0 >= n0 && c1 - c0 >= n1) return ex::value_range(p.v, log, clip, 100.0 - clip, symmetric);
    std::vector<double> part;
    part.reserve(size_t(std::max<int64_t>(0, (r1 - r0) * (c1 - c0))));
    for (int64_t r = r0; r < r1; r++) part.insert(part.end(), p.v.begin() + r * n1 + c0, p.v.begin() + r * n1 + c1);
    return ex::value_range(part, log, clip, 100.0 - clip, symmetric);
}

}  // namespace lamina::app
