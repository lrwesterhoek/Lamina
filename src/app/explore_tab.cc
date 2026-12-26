#include "explore_tab.h"

#include <QAbstractButton>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMetaObject>
#include <QPointer>
#include <QPushButton>
#include <QRadioButton>
#include <QButtonGroup>
#include <QStandardItemModel>
#include <QSettings>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QPainter>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <chrono>
#include <thread>
#include <set>
#include <sstream>
#include <utility>

#include "../posix_compat.h"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#endif

#include "explore_answer_ui.h"
#include "explore_canvas.h"
#include "explore_critical_ui.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_rows.h"
#include "explore_runs.h"
#include "figure_draw.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "explore_server_ui.h"
#include "explore_3d_ui.h"
#include "view3d_ui.h"
#include "../analysis/query_client.h"
#include "../analysis/explore_server.h"
#include "../analysis/jobs.h"
#include "../analysis/explore_contours.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_hires.h"
#include "../analysis/runlog.h"
#include "../analysis/util.h"
#include "../analysis/explore_view.h"
#include "widgets.h"
#include "folders.h"
#include "vector_arrows.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;
namespace ct = lamina::explore::contours;
namespace json = boost::json;

// ------------------------------------------------------------------------------------------------ the map's making
struct MapRequest {
    uint64_t serial = 0;
    std::shared_ptr<const ex::OutputSet> out, other;      // other: the difference map's B
    std::string field, component, gradient = "stored", cmap = "viridis", compare_mode = "diff", range_mode = "cube";
    int axis = 0;
    int64_t index = 0, thickness = 1;
    double smooth_mpc = 0, clip = 0.0;
    bool smooth3d = false, log = false, symmetric = false, arrows = false, contours = false;
    bool vectors = false;                                 // the vectors in the slice's plane as arrows ('component': their length)
    std::optional<std::pair<double, double>> fixed;       // a fixed range in the bar's units
    int detail = ct::kDetail;
    int64_t target = 1024;                                // the map's larger side on screen (device pixels)
    std::array<double, 4> view{0, 0, 1, 1};               // the canvas's view zoom (fractions of the picture)
    std::shared_ptr<const ZoomShot> zoom;                 // a zoom's region in place of the slice (explore_zoom_ui)
    std::array<double, 4> range_view{0, 0, 1, 1};         // range_mode 'zoom': the part of the picture it is of
    std::string hires;                                    // a hi-res plane's sidecar or a stack ('stack:' + folder)
    int64_t stack_index = -1;                             // ... the stack's cell along the axis ('index': the grid's)
    bool hires_central = false;                           // ... a slab file's middle plane only
    int64_t written = -1;                                 // ... the stack's slices written when asked (a cut changes)
    CanvasGeom geom;                                      // the canvas when asked: the picture is shrunk and the
                                                          // contours stroked for it here (empty: not)
    bool preview = false;                                 // a stack plane's quick preview (stack_preview)
    int64_t max_side = 0;                                 // ... block-averaged to this many pixels (0: kHiresMaxSide)
    std::optional<std::pair<double, double>> preview_range;   // ... the last stack map's colours
    std::shared_ptr<const ex::OutputSet> preview_of;      // a grid map's coarse preview: the output it stands in for
    int64_t preview_index = 0, preview_thickness = 1;     // ... and that map's own plane and thickness (its cells)
};

constexpr int64_t kStackPreviewSide = 1024;              // explore.py STACK_PREVIEW_SIDE
// a hi-res plane's Gaussian wider than this many cells is applied by FFT (the same filter, rounding-level differences;
// 0: scipy's direct sums at any width, whose cost grows with it)

struct MapResult {
    MapRequest req;
    ex::Plane plane;                    // n0 x n1 (rows: the first remaining axis)
    std::vector<uint8_t> rgb;           // the picture: plane.T[::-1]
    int w = 0, h = 0;
    double lo = 0, hi = 1;
    int64_t nodata = 0;
    bool compared = false, cube_range = false;
    double cell = 1;                    // the plane's cell side (Mpc, or cells without a box): its rows'
    std::string shown_field;            // the field drawn (a zoom without the field asked for: density)
    std::optional<ex::HiresGeom> hires; // a hi-res plane's geometry (its own frame, cells, title)
    double cell1 = 0;                   // ... its columns' (0: as the rows')
    std::string range_note;             // where the colours come from when not the plane's own
    // drawn first with this plane's own colours while the whole cube's range (a pass over the velocity grid) is found
    // in the background (provisional_first); the map is drawn again once it is known
    bool provisional = false;
    std::string read_from;              // the grid files the plane was read from, as they were then (sources_of)
    std::optional<ex::Arrows> arrows;
    std::atomic<bool> arrows_pending{false};            // still to come: their planes take a long read (ArrowWorker)
    std::shared_ptr<const ex::VectorField> vectors;     // a map of vectors: them ('plane': their length)
    ArrowLayer vector_arrows;                           // ... the arrows of the part shown
    std::optional<ct::MapLines> lines;
    std::vector<ContourLayer> layers;   // the contour lines: per level a path in image pixels, its colour, width, dash
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;       // the levels on the colour bar
    CanvasPrep prep;                    // the picture shrunk and the contours stroked for the canvas asking
    std::string note;                   // said under the map (a refusal's reason, a slab's)
    bool log_scale = false, sym = false;    // the colour scale the contour levels follow
    // the contour lines asked for but still being traced (the map is drawn first: MapWorker); add_contours fills them
    std::atomic<bool> contours_pending{false};
};

// the on-screen colour bar of a log map shows rho/rho-bar values on a log axis, so its label says 'log scale' (a saved
// figure's bar shows log10 values under 'log10 ...', choice 30's contour labels match it)
std::string screen_bar_label(const std::string& bar, bool log) {
    const std::string head = ex::kLog10;
    if (!log || bar.rfind(head, 0) != 0) return bar;
    return bar.substr(head.size()) + " (log scale)";
}

namespace {

std::array<int, 2> rest_of(int axis) {
    std::array<int, 2> rest{0, 1};
    for (int a = 0, k = 0; a < 3 && k < 2; a++)
        if (a != axis) rest[size_t(k++)] = a;
    return rest;
}

// a place along an axis: 'z = 55.52 Mpc'
std::string at_text(int axis, double at, const char* unit) {
    char b[96];
    std::snprintf(b, sizeof b, "%c = %.2f %s", "xyz"[axis], at, unit);
    return b;
}

// a slab of k of the m cells along an axis around the grid's cell 'index': 'x = 16.41–18.05 Mpc'
std::string slab_text(const ex::OutputSet& o, int64_t m, int axis, int64_t index, int64_t k) {
    const double cell = o.cell(axis, m), lo = o.lo()[size_t(axis)];
    const int64_t a0 = o.slab_first(index, k, m);
    char b[160];
    std::snprintf(b, sizeof b, "%c = %.2f–%.2f %s", "xyz"[axis], lo + double(a0) * cell, lo + double(a0 + k) * cell,
                  o.box ? "Mpc" : "cells");
    return b;
}

// the slice of a cube smoothed in 3D (a width of 0 smooths nothing)
bool smoothed_cube(const MapRequest& q) { return q.smooth3d && q.smooth_mpc > 0 && q.out && q.out->dim == 3; }

// the axis a slab map's range is averaged along: x, the quickest to read, unless the component of a vector or tensor is
// shown, which averages out differently along each
int slab_range_axis(const MapRequest& q) {
    return q.vectors || (!q.component.empty() && q.component.find_first_not_of("xyz") == std::string::npos) ? q.axis : 0;
}

// what a map shows of its field, as the Component menu names it
std::string shown_as(const MapRequest& q) { return q.vectors ? ex::kVectors : q.component; }

// the files a map of 'o' is read from (a mean over cells of some is weighted by the mass in them)
std::vector<std::string> map_files(const ex::OutputSet& o, const MapRequest& q) {
    auto files = ex::source_files(o, q.field, q.gradient);
    if ((q.thickness > 1 || q.vectors || (q.other && q.out->n != q.other->n)) && ex::mass_weighted(o, q.field))
        for (const auto& f : ex::source_files(o, ex::weight_of(o, q.field))) files.push_back(f);
    return files;
}
// ... as they are now ('' when one cannot be read)
std::string files_key(const MapRequest& q) {
    std::string s;
    for (const std::string& f : map_files(*q.out, q)) {
        const auto id = ex::file_identity(f);
        if (!id) return "";
        s += ";" + *id;
    }
    return s;
}

// the colour range of a field over the whole cube (reviewed choice 20): 16 x-planes, smoothed as the map is; of a slab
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
        if (map_.size() > 256) map_.clear();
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

// The whole-cube ranges kept between sessions (Luuk's choice of 17 Dec): each range found is appended to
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
        static const bool v = std::getenv("LAMINA_NO_KEPT_RANGES") != nullptr;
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
        return files.empty() ? "" : kRangeCode + std::string(std::getenv("LAMINA_NO_RANGE_FFT") ? ";nofft" : "") + files;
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
    // the last map's planes as its range takes them, smoothed, one after the other: another clip or scale of the same
    // map only counts them again (key: the planes' and the smoothing; not kept while a job runs)
    struct Smoothed {
        std::shared_ptr<const double[]> v;
        size_t n = 0;
    };
    Smoothed smoothed(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        return key == smoothed_key_ ? smoothed_ : Smoothed{};
    }
    void put_smoothed(const std::string& key, const Smoothed& s) {
        std::lock_guard<std::mutex> l(m_);
        if (capped_ || int64_t(s.n * sizeof(double)) > int64_t(1e9)) smoothed_ = {}, smoothed_key_.clear();
        else smoothed_ = s, smoothed_key_ = key;
    }
    // a job's start, memory pressure: let go of them all; the bytes held (what a range pass still using one keeps
    // stays until it is done)
    void cap(bool on) { capped_ = on; }      // a job runs (job_started .. job_ended): the smaller limit
    int64_t clear() {
        std::lock_guard<std::mutex> l(m_);
        int64_t b = 0;
        for (const auto& e : kept_)
            for (const auto& x : *e.second) b += int64_t(x.v.size() * sizeof(double));
        b += int64_t(smoothed_.n * sizeof(double));
        kept_.clear();
        smoothed_ = {}, smoothed_key_.clear();
        return b;
    }

private:
    std::mutex m_;
    std::atomic<bool> capped_{false};
    std::list<std::pair<std::string, Planes>> kept_;
    Smoothed smoothed_;
    std::string smoothed_key_;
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

// ... of the files as they are now
std::string range_key(const MapRequest& q, double sigma) { return files_key(q) + kept_key(q, sigma); }

// ... at the map's own smoothing
std::string range_key(const MapRequest& q) {
    return range_key(q, q.out->smooth_cells(q.smooth_mpc));
}

// the whole cube's range of the same map at the nearest other smoothing already found (a smoothing change's colours
// while its own range is found)
std::optional<std::pair<double, double>> nearest_cube_range(const MapRequest& q) {
    if (!q.out || q.range_mode != "cube" || q.fixed) return std::nullopt;
    g_kept_ranges.load(q);
    std::string key = range_key(q, 0.0);
    key.resize(key.rfind('|') + 1);
    return g_ranges.nearest(key, q.out->smooth_cells(q.smooth_mpc));
}

// the whole cube's range of a map's field when it was found already (a coarse preview takes the full map's colours)
std::optional<std::pair<double, double>> kept_cube_range(const MapRequest& q) {
    if (!q.out || q.range_mode != "cube" || q.fixed) return std::nullopt;
    g_kept_ranges.load(q);
    return g_ranges.get(range_key(q));
}

// the slabs or planes a whole-cube range is found from (thick slabs: fewer, at most twice the grid's cells)
int range_slabs(const ex::OutputSet& o, int64_t thickness) {
    return thickness > 1 ? int(std::clamp<int64_t>(2 * o.n / thickness, 1, 16)) : 16;
}
// the two components of a map of vectors
std::array<std::string, 2> vector_parts(int dim, int axis) {
    const auto rest = rest_of(dim == 2 ? 2 : axis);
    return {std::string(1, "xyz"[rest[0]]), std::string(1, "xyz"[rest[1]])};
}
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
        const ex::PlanesPassing passing;
        for (int64_t i : planes) {
            const auto f = ex::vector_field(o, q.field, across, i, sigma, q.gradient, q.thickness, rest, cube3);
            if (!f) throw std::runtime_error("no vectors in " + q.field);
            const auto b = blocks_shown(*f, {}, ex::kVectorsPerSide);
            speeds.insert(speeds.end(), b.speed.begin(), b.speed.end());
        }
        std::lock_guard<std::mutex> g(m);
        kept.emplace_front(of, speeds);
        if (kept.size() > kKept) kept.pop_back();
    }
    const auto v = ex::value_range(speeds, q.log, q.clip, 100.0 - q.clip);
    g_ranges.put(range_key(q, sigma), v);
    g_kept_ranges.keep(q, sigma, v);
    return v;
}

// 'also' (axis, index): a mean-field derivative's map plane found in the same pass over the velocity grid (kept for
// the map_plane after it)
std::pair<double, double> whole_cube_range(const MapRequest& q, double sigma,
                                           std::optional<std::pair<int, int64_t>> also = std::nullopt) {
    const ex::OutputSet& o = *q.out;
    const std::string key = range_key(q, sigma);
    g_kept_ranges.load(q);
    if (auto v = g_ranges.get(key)) return *v;
    if (q.vectors) return vectors_cube_range(q, sigma);
    static const bool times = std::getenv("LAMINA_RANGE_TIMES") != nullptr;     // (timing checks)
    QElapsedTimer clk;
    clk.start();
    // the range's planes as read (before the smoothing): kept, so another smoothing of the same field reads nothing
    // (thick slabs: fewer, at most twice the grid's cells)
    const bool slab = q.thickness > 1, cube3 = smoothed_cube(q);
    const auto planes = o.dim == 2 ? std::vector<int64_t>{0}
                                   : ex::range_planes(o.n, range_slabs(o, q.thickness));
    std::string pkey = o.root + "|" + q.field + "|" + q.component + "|" + q.gradient;
    if (slab) pkey += "|" + std::to_string(q.thickness) + "xyz"[slab_range_axis(q)];
    pkey += files_key(q);                       // (a rewritten grid: read again)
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
        const bool fft = sigma > ex::kRangeFftAbove && o.wraps() && !std::getenv("LAMINA_NO_RANGE_FFT");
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

// a map in whole-cube colours whose range is not known yet is drawn first in colours at hand and again once RangeAhead
// has found the range: a smoothing change in the range at the nearest smoothing found (its 16 planes smoothed again
// cost several times the map), a mean-field derivative in the plane's own colours (as the Python app always drew it:
// the range's pass over the velocity grid takes several times the plane's, ~3 s for 16 planes on an M1 Max), and so a
// slab map or one smoothed in 3D whose range reads more than kRangeAtOnce cells.
// The colours to draw it in first (nullopt: the plane's own); false: the map drawn as asked at once
constexpr double kRangeAtOnce = 1 << 24;
bool provisional_first(const MapRequest& q, std::optional<std::pair<double, double>>* colours = nullptr) {
    if (!q.out || q.fixed || q.preview_range || q.range_mode != "cube" ||
        q.zoom || q.other || !q.hires.empty() || q.preview || q.preview_of ||
        std::getenv("LAMINA_NO_PROVISIONAL") || std::getenv("LAMINA_NO_RANGE_AHEAD"))
        return false;
    const ex::OutputSet& o = *q.out;
    if (o.dim != 3 || kept_cube_range(q)) return false;
    const auto near = nearest_cube_range(q);
    if (colours) *colours = near;
    const double cells = 16.0 * double(o.n) * double(o.n) * double(q.thickness);
    return near || o.computes_mean_field(q.field, q.gradient) ||
           ((q.thickness > 1 || smoothed_cube(q)) && cells > kRangeAtOnce);
}

// a figure grid panel as the map of its own output
MapRequest panel_map(const GridRequest& q, const GridPanelSpec& p, int64_t index) {
    MapRequest m;
    m.out = p.out, m.field = p.field, m.component = p.component, m.vectors = p.vectors, m.gradient = q.gradient;
    m.axis = p.out->dim == 2 ? 2 : q.axis, m.index = index, m.thickness = p.thickness;
    if (!ex::is_class_field(p.field)) m.smooth_mpc = q.smooth_mpc, m.smooth3d = q.smooth3d && p.thickness <= 1;
    m.log = p.log, m.symmetric = p.out->diverging(p.field, p.component);
    m.clip = p.clip, m.range_mode = "cube";
    return m;
}
bool in_grids(const GridPanelSpec& p) {
    const auto names = p.out->field_names();
    return std::find(names.begin(), names.end(), p.field) != names.end();
}
GridColours panel_cube_range(const GridRequest& q, const GridPanelSpec& p, int64_t index, bool with_plane) {
    if (!in_grids(p)) return std::nullopt;
    const MapRequest m = panel_map(q, p, index);
    try {
        return whole_cube_range(m, m.out->smooth_cells(m.smooth_mpc),
                                with_plane ? std::make_optional(std::make_pair(m.axis, index)) : std::nullopt);
    } catch (const std::exception&) {             // (a smoothed cube let go of, a grid that cannot be read)
        return std::nullopt;
    }
}
bool panel_ranges_slow(const GridRequest& q) {
    double cells = 0;
    for (const auto& p : q.panels) {
        if (!p || p->fixed || !in_grids(*p)) continue;
        const MapRequest m = panel_map(q, *p, 0);
        if (kept_cube_range(m)) continue;
        if (p->out->computes_mean_field(p->field, q.gradient)) return true;
        cells += 16.0 * double(p->out->n) * double(p->out->n) * double(p->thickness);
    }
    return cells > kRangeAtOnce;
}

// a map's contour lines, made apart from it (trace_contours) and put into it on the screen's thread (apply)
struct ContourPart {
    std::optional<ct::MapLines> lines;
    std::vector<ContourLayer> layers;
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;
    QImage stroked;
    ContourKey key;
    bool coarse = false;                // a quick first look (kQuickSide): the lines at the screen's detail still come
    void apply(MapResult& r) {
        r.lines = std::move(lines);
        r.layers = std::move(layers);
        r.labels = std::move(labels);
        r.marks = std::move(marks);
        if (!stroked.isNull()) r.prep.key = key, r.prep.contours = std::move(stroked);
        if (!coarse) r.contours_pending = false;
    }
};
std::optional<ContourPart> trace_contours(const MapResult& r, const MapRequest& q, const std::atomic<bool>* cancel = nullptr,
                                          int64_t max_side = 0);
// a map's lines first traced on at most this many blocks a side (the Python app's MAX_SIDE, all it ever drew) when
// that is at most a quarter of the cells the screen's detail traces: shown within a few tens of ms, the full lines after
constexpr int64_t kQuickSide = 256;
bool quick_lines_first(const MapResult& r, const MapRequest& q) {
    const int64_t n0 = r.plane.n0, n1 = r.plane.n1;
    const int64_t side = std::max(int64_t(std::ceil(q.view[2] * n0)) - int64_t(std::floor(q.view[0] * n0)),
                                  int64_t(std::ceil(q.view[3] * n1)) - int64_t(std::floor(q.view[1] * n1)));
    const int64_t full = std::max<int64_t>(1, side / std::max<int64_t>(1, q.target));
    return !std::getenv("LAMINA_NO_QUICK_LINES") && (side + kQuickSide - 1) / kQuickSide >= 2 * full;
}

// two requests for the same picture, contour lines aside (on/off, their detail): the map is made once
bool same_picture(const MapRequest& a, const MapRequest& b) {
    const auto geom = [](const CanvasGeom& x, const CanvasGeom& y) {
        return x.size == y.size && x.dpr == y.dpr && x.pt == y.pt && x.view == y.view;
    };
    return a.out == b.out && a.other == b.other && a.field == b.field && a.component == b.component &&
           a.gradient == b.gradient && a.cmap == b.cmap && a.compare_mode == b.compare_mode &&
           a.range_mode == b.range_mode && a.axis == b.axis && a.index == b.index && a.thickness == b.thickness &&
           a.smooth_mpc == b.smooth_mpc && a.clip == b.clip && a.smooth3d == b.smooth3d && a.log == b.log &&
           a.symmetric == b.symmetric && a.arrows == b.arrows && a.vectors == b.vectors && a.fixed == b.fixed && a.target == b.target &&
           a.view == b.view && a.zoom == b.zoom && a.range_view == b.range_view && a.hires == b.hires &&
           a.stack_index == b.stack_index && a.hires_central == b.hires_central && a.written == b.written &&
           geom(a.geom, b.geom) && a.preview == b.preview && a.max_side == b.max_side &&
           a.preview_range == b.preview_range && a.preview_of == b.preview_of && a.preview_index == b.preview_index &&
           a.preview_thickness == b.preview_thickness;
}

// ... the part of it shown and the canvas's size aside (the view zoomed or moved)
bool same_map(const MapRequest& a, const MapRequest& b) {
    MapRequest c = b;
    c.view = a.view, c.geom = a.geom, c.target = a.target;
    return same_picture(a, c);
}

// ... its colours, range and arrows aside too: the two maps are made from one plane of values. (Not a single hi-res
// plane: whether its points file changed since is looked at each time)
bool same_plane(const MapRequest& a, const MapRequest& b) {
    if (!a.hires.empty() && !ex::is_stack(a.hires)) return false;
    MapRequest c = b;
    c.cmap = a.cmap, c.range_mode = a.range_mode, c.clip = a.clip, c.log = a.log, c.symmetric = a.symmetric;
    c.arrows = a.arrows, c.fixed = a.fixed, c.range_view = a.range_view, c.preview_range = a.preview_range;
    return same_map(a, c);
}

// the files a map's values come from, as they are now (a hi-res plane, a zoom: '', known by their own)
std::string sources_of(const MapRequest& q) {
    std::string s;
    if (ex::is_stack(q.hires))
        for (const std::string& f : ex::stack_files(q.hires, q.field)) s += ex::file_identity(f).value_or(f + ": gone") + ";";
    if (!q.out || !q.hires.empty() || q.zoom) return s;
    for (const ex::OutputSet* o : {q.out.get(), q.other.get()})
        if (o)
            for (const std::string& f : map_files(*o, q))
                s += ex::file_identity(f).value_or(f + ": gone") + ";";
    return s;
}
// the map 'o' can be drawn again as 'q' off the values it was made from (map_redone)
bool redoable(const MapResult& o, const MapRequest& q) { return same_plane(q, o.req) && o.read_from == sources_of(q); }

// what a map's arrows are of: the vector field shown, else the velocity ('': neither)
std::string arrows_of(const ex::OutputSet& o, const std::string& field) {
    if (ex::is_vector_field(field) && o.ncomp(field) == o.dim) return field;
    const ex::FieldFile* v = o.file("velocity");
    return v && v->ncomp == o.dim ? "velocity" : "";
}

int64_t preview_min_bytes() {                       // (LAMINA_PREVIEW_MIN_BYTES: tests, small grids previewed)
    static const int64_t v = [] {
        const char* e = std::getenv("LAMINA_PREVIEW_MIN_BYTES");
        return e && *e ? std::max<int64_t>(0, std::atoll(e)) : ex::kPreviewMinBytes;
    }();
    return v;
}

// the arrows of the last maps, by their files, plane and smoothing
class KeptArrows {
public:
    using Made = std::shared_ptr<const std::optional<ex::Arrows>>;
    Made get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        const auto it = map_.find(key);
        return it == map_.end() ? nullptr : it->second;
    }
    void put(const std::string& key, Made a) {
        std::lock_guard<std::mutex> l(m_);
        if (map_.size() > 256) map_.clear();
        map_[key] = std::move(a);
    }

private:
    std::mutex m_;
    std::map<std::string, Made> map_;
};
KeptArrows& g_arrows = *new KeptArrows;

// a map's arrows, kept or made here. Not made (nullopt) without 'wait' where their planes take a long read that the
// map's own did not
std::optional<KeptArrows::Made> arrows_for(const MapRequest& q, bool wait) {
    const ex::OutputSet& o = *q.out;
    const std::string of = arrows_of(o, q.field);
    if (of.empty()) return nullptr;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const std::string gradient = of == q.field ? q.gradient : "stored";
    std::string key;
    std::vector<std::string> files = ex::source_files(o, of, gradient);
    for (const std::string& f : ex::source_files(o, "density")) files.push_back(f);
    for (const std::string& f : files) key += ex::file_identity(f).value_or(f + ": gone") + ";";
    char b[160];
    std::snprintf(b, sizeof b, "|%d|%lld|%lld|%.9g|", q.axis, (long long)q.index, (long long)q.thickness, sigma);
    key += o.root + b + of + "|" + gradient;
    if (auto kept = g_arrows.get(key)) return kept;
    if (!wait && (of == q.field ? o.computes_mean_field(of, gradient)
                                : !ex::plane_ready(o, of, q.axis, q.index, gradient, preview_min_bytes(), "")))
        return std::nullopt;
    ex::ArrowOptions ao;
    ao.thickness = q.thickness;
    auto made = std::make_shared<const std::optional<ex::Arrows>>(ex::arrow_field(o, of, q.axis, q.index, 32, sigma, gradient, ao));
    g_arrows.put(key, made);
    return made;
}
ArrowLayer arrow_layer(const ex::Arrows& s, const MapRequest& q) {
    ArrowLayer a;
    a.x = s.x, a.y = s.y, a.dx = s.dx, a.dy = s.dy;
    a.spacing = s.spacing;
    a.key_speed = s.key_speed;
    a.key_length = s.key_length;
    a.unit = qs(ex::field_unit(arrows_of(*q.out, q.field)));
    return a;
}
// ... stroked for the canvas that the map 'r' was asked for
CanvasPrep arrows_drawn(const ex::Arrows& a, const MapResult& r, const MapRequest& q) {
    CanvasPrep p;
    if (q.geom.size.isEmpty() || a.x.empty()) return p;
    p.arrows_key = contour_key(q.geom, r.w, r.h, r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0);
    p.arrows = stroke_arrows(arrow_layer(a, q), p.arrows_key);
    return p;
}
VectorView vector_view(const MapResult& r, const std::array<double, 4>& view) {
    return {r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0, view};
}
// the arrows of a map of vectors for the part 'view' of it
std::function<ArrowLayer(const std::array<double, 4>&)> vectors_of(const MapResult& r) {
    const VectorLook look{r.req.cmap, r.lo, r.hi, r.log_scale, ex::kVectorsPerSide};
    return [f = r.vectors, at = vector_view(r, {}), look](const std::array<double, 4>& view) {
        VectorView v = at;
        v.view = view;
        return vector_layer(*f, v, look);
    };
}
void take_arrows(MapResult& r, const MapRequest& q) {
    if (r.vectors) {
        r.vector_arrows = vectors_of(r)(q.view);
        if (q.geom.size.isEmpty()) return;
        r.prep.arrows_key = contour_key(q.geom, r.w, r.h, vector_view(r, q.view).aspect);
        r.prep.arrows = stroke_arrows(r.vector_arrows, r.prep.arrows_key);
        return;
    }
    if (!q.arrows || r.compared || q.zoom || !q.hires.empty()) return;
    const auto a = arrows_for(q, false);
    if (!a) r.arrows_pending = true;
    if (!a || !*a || !**a) return;
    r.arrows = **a;
    const CanvasPrep p = arrows_drawn(*r.arrows, r, q);
    r.prep.arrows = p.arrows, r.prep.arrows_key = p.arrows_key;
}

// the picture's shown part shrunk by area to its pixels on the canvas
void shrink_for(MapResult& r, const CanvasGeom& geom) {
    if (geom.size.isEmpty()) return;
    const double aspect = r.cell1 > 0 && r.cell > 0 ? r.cell1 / r.cell : 1.0;
    const CanvasLayout L = canvas_layout(geom, r.w, r.h, aspect);
    r.prep.src = L.src, r.prep.size = L.px;
    r.prep.scaled = shrink_shown(r.rgb.data(), r.w, r.h, L.src, L.px);
}

// a map made before for the same map (same_map), its contour lines left out: the request's own lines are traced
// afresh (contours switched on, another part shown) or none drawn (off) without making the map again. Reads only what
// the screen's thread never changes in a shown map (ContourPart::apply writes the lines, the stroked layer)
std::shared_ptr<MapResult> map_again(const MapResult& o, const MapRequest& q) {
    auto r = std::make_shared<MapResult>();
    r->req = q;
    r->plane = o.plane;
    r->rgb = o.rgb;
    r->w = o.w, r->h = o.h, r->lo = o.lo, r->hi = o.hi, r->nodata = o.nodata;
    r->compared = o.compared, r->cube_range = o.cube_range, r->cell = o.cell, r->shown_field = o.shown_field;
    r->hires = o.hires, r->cell1 = o.cell1, r->range_note = o.range_note, r->note = o.note;
    r->log_scale = o.log_scale, r->sym = o.sym, r->read_from = o.read_from;
    r->vectors = o.vectors;
    if (same_picture(o.req, q)) r->prep.scaled = o.prep.scaled, r->prep.src = o.prep.src, r->prep.size = o.prep.size;
    else shrink_for(*r, q.geom);
    take_arrows(*r, q);
    r->contours_pending = q.contours;
    return r;
}

bool picture_of(const std::shared_ptr<MapResult>& r, const MapRequest& q, bool with_contours,
                const std::atomic<bool>* halt = nullptr);

// a map in other colours than one made before from the same plane (same_plane), read and smoothed once: the final
// picture of a map first drawn in provisional colours (provisional_first), or a change of its colours
std::shared_ptr<MapResult> map_recoloured(const MapResult& o, const MapRequest& q, bool with_contours,
                                          const std::atomic<bool>* halt = nullptr) {
    auto r = std::make_shared<MapResult>();
    r->req = q;
    r->plane = o.plane;
    r->cell = o.cell, r->cell1 = o.cell1, r->hires = o.hires, r->note = o.note, r->compared = o.compared;
    r->shown_field = o.shown_field, r->read_from = o.read_from, r->vectors = o.vectors;
    if (!picture_of(r, q, with_contours, halt)) return nullptr;
    return r;
}

// the map of a request; with_contours false: its contour lines left out (add_contours makes them afterwards);
// null: 'halt' was raised meanwhile (a plane made ahead that nobody will ask for any more)
std::shared_ptr<MapResult> make_map(const MapRequest& q, bool with_contours = true,
                                    const std::atomic<bool>* halt = nullptr) {
    static const bool times = std::getenv("LAMINA_MAP_TIMES") != nullptr;     // (timing checks)
    QElapsedTimer clk;
    clk.start();
    auto r = std::make_shared<MapResult>();
    r->req = q;
    r->shown_field = q.field;
    r->read_from = sources_of(q);
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const bool slab = q.thickness > 1 && o.dim == 3 && q.hires.empty();
    auto cells_of = [&](int64_t m) {
        const auto rest = rest_of(o.dim == 2 ? 2 : q.axis);
        r->cell = o.cell(rest[0], m), r->cell1 = o.cell(rest[1], m);
    };
    // a map of vectors: the two components in the slice's plane, its values their length
    const auto along = vector_parts(o.dim, q.axis);
    auto take_vectors = [&](std::optional<ex::VectorField> f) {
        if (!f) throw std::runtime_error("no vectors in this field");
        r->plane = f->speed();
        r->vectors = std::make_shared<const ex::VectorField>(std::move(*f));
    };
    if (!q.hires.empty()) {             // a hi-res plane or a stack's (explore_hires): its own frame and cells
        if (ex::is_stack(q.hires) && !q.preview) {
            static const char* slow = std::getenv("LAMINA_SLOW_STACK_PLANE");   // (tests: a plane takes this long)
            if (slow && std::atoi(slow) > 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(slow)));
        }
        auto read = [&](const std::string& field, const std::string& component) {
            return ex::is_stack(q.hires) ? ex::stack_plane(q.hires, q.stack_index, field, component, q.axis,
                                                           q.max_side > 0 ? q.max_side : ex::kHiresMaxSide)
                                         : ex::pts_plane(o, q.hires, field, component, q.hires_central);
        };
        ex::HiresPlane h = read(q.field, q.vectors ? along[0] : q.component);
        r->plane = std::move(h.plane);
        const ex::HiresGeom& g = h.geom;
        const double c0 = (g.e0[1] - g.e0[0]) / double(std::max<int64_t>(1, r->plane.n0));
        const double c1 = (g.e1[1] - g.e1[0]) / double(std::max<int64_t>(1, r->plane.n1));
        std::function<void(ex::Plane&)> smooth;
        if (q.smooth_mpc > 0 && c0 > 0 && c1 > 0) {   // one length in Mpc on every grid (21); wraps only a whole box (10)
            const auto lo = o.lo(), len = o.length();
            auto whole = [&](int a, const std::array<double, 2>& e) {
                const double L = len[size_t(a)];
                return o.box && std::abs(e[0] - lo[size_t(a)]) < 1e-6 * L && std::abs(e[1] - lo[size_t(a)] - L) < 1e-6 * L;
            };
            smooth = [s0 = q.smooth_mpc / c0, s1 = q.smooth_mpc / c1,
                      wrap = o.wraps() && whole(g.rest[0], g.e0) && whole(g.rest[1], g.e1)](ex::Plane& p) {
                ex::smooth2_fft(p, s0, s1, wrap, ex::kSmoothFftAbove);
            };
        }
        if (q.vectors) {
            std::optional<ex::Plane> density;
            if (ex::mass_weighted(o, q.field)) try {
                    density = read("density", "value").plane;
                } catch (const std::exception&) {     // (a slice without it: plain means)
                }
            take_vectors(hires_vectors(std::move(r->plane), read(q.field, along[1]).plane, std::move(density), smooth));
        } else if (smooth) {
            smooth(r->plane);
        }
        r->cell = c0;
        r->cell1 = c1;
        r->hires = g;
        if (g.stale) r->note = "out of date";
    } else if (q.zoom) {                        // the zoom's region (explore_zoom._render_zoom): the comparison shows A alone
        auto p = zoom_field_plane(*q.zoom, q.field, q.vectors ? along[0] : q.component);
        if (p && q.vectors)
            if (const auto second = zoom_field_plane(*q.zoom, q.field, along[1])) {
                const auto rho = ex::mass_weighted(o, q.field) ? zoom_field_plane(*q.zoom, "density", "") : std::nullopt;
                take_vectors(ex::vector_field(*p, *second, rho ? &*rho : nullptr));
                *p = std::move(r->plane);
            }
        if (!p) {
            p = zoom_field_plane(*q.zoom, "density", "");
            r->shown_field = "density";
            r->note = "this field is not in the zoom: density shown";
        }
        if (!p) throw std::runtime_error("the zoom has no density");
        r->plane = std::move(*p);
        r->cell = (q.zoom->region.a0[1] - q.zoom->region.a0[0]) / double(std::max<int64_t>(1, r->plane.n0));
        auto also = [&](const char* text) { r->note += std::string(r->note.empty() ? "" : " · ") + text; };
        if (q.smooth_mpc > 0) also("not smoothed");
        if (q.other) also("comparison not applied to the zoom");
        if (q.zoom->ps && ex::is_gradient_field(q.field) && (!q.zoom->exact || !ex::zoom_mean_field(o)))
            also("velocity derivatives: stream average");
        if (q.zoom->mass_weighted_map) also("zoom velocities weighted by volume, this output's by mass");
    } else if (q.other) {                       // a difference map (choice 23: across resolutions on the coarser cells)
        const ex::OutputSet& b = *q.other;
        const int64_t m = std::min(o.n, b.n);
        const int64_t ic = q.index * m / o.n;
        const double sm = o.smooth_cells(q.smooth_mpc, m);
        auto plane_of = [&](const ex::OutputSet& s) {
            ex::Plane p = ex::matched_plane(s, m, q.field, q.axis, ic, q.component, q.gradient, slab ? q.thickness : 1,
                                            o.wraps());
            ex::smooth(p, sm, o.wraps());
            return p;
        };
        r->plane = plane_of(o);
        const ex::Plane bb = plane_of(b);
        const bool ratio = q.compare_mode == "ratio";
        double* const a = r->plane.v.data();
        const double* const y = bb.v.data();
        const int64_t cells = int64_t(r->plane.v.size());
#pragma omp parallel for schedule(static) if (cells > (1 << 16))
        for (int64_t k = 0; k < cells; k++)
            a[k] = ratio ? (a[k] > 0 && y[k] > 0 ? std::log10(a[k] / y[k]) : std::numeric_limits<double>::quiet_NaN())
                         : a[k] - y[k];
        r->compared = true;
        cells_of(m);
        if (o.n != b.n)
            r->note = "the " + std::to_string(std::max(o.n, b.n)) + "³ grid averaged onto the " + std::to_string(m) +
                      "³ cells";
    } else if (q.vectors) {
        take_vectors(ex::vector_field(o, q.field, q.axis, q.index, sigma, q.gradient, slab ? q.thickness : 1, std::nullopt, q.smooth3d));
        cells_of(o.n);
    } else if (slab) {                   // choice 24: k cells averaged along the axis
        r->plane = ex::slab_plane(o, q.field, q.axis, q.index, q.thickness, q.component, q.gradient);
        ex::smooth(r->plane, sigma, o.wraps());
        cells_of(o.n);
    } else {
        // a mean-field derivative's whole-cube colour range first when it is wanted and not known: its pass over the
        // velocity grid finds the map's plane too (one pass for both, not two)
        if (!q.fixed && !q.preview_range && q.range_mode == "cube" && !q.smooth3d &&
            o.dim == 3 && o.computes_mean_field(q.field, q.gradient))
            whole_cube_range(q, sigma, std::make_pair(q.axis, q.index));
        r->plane = ex::map_plane(o, q.field, q.axis, q.index, q.component, q.gradient, sigma, q.smooth3d);
        cells_of(o.n);
    }
    const qint64 t_plane = clk.elapsed();
    if (halt && halt->load()) return nullptr;
    if (!picture_of(r, q, with_contours, halt)) return nullptr;
    if (times)
        std::fprintf(stderr, "map %s %c %lld%s: plane %lld ms, picture %lld ms\n", q.field.c_str(), "xyz"[q.axis],
                     (long long)q.index, q.preview_of ? " (coarse)" : "", (long long)t_plane,
                     (long long)(clk.elapsed() - t_plane));
    return r;
}

// the range of the grid map's own plane (a zoom of it takes the map's colours)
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

// the range of the part 'v' of a picture (fractions from its top left)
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

// a caustic class is drawn in its own colours: no other, no log scale, range or smoothing (a comparison's range stays);
// a field of classes is not smoothed
template <class Request>
void class_look(Request& q, bool compared) {
    if (ex::is_class_field(q.field)) q.smooth3d = false, q.smooth_mpc = 0;
    const std::string cmap = ex::class_cmap(q.component, q.out->dim);
    if (cmap.empty()) return;
    q.cmap = cmap, q.log = q.symmetric = q.contours = q.smooth3d = false, q.smooth_mpc = 0;
    if (!compared) q.fixed = ex::named_colours(cmap)->range();
}
// the colour map a map is drawn in (a zoom without the classes shows its density)
std::string map_colours(const MapResult& r) {
    if (r.compared) return "RdBu_r";
    return r.shown_field != r.req.field && ex::is_class_part(r.req.component) ? "magma" : r.req.cmap;
}

// the colour range of a map of vectors: of the arrows drawn
std::pair<double, double> range_of_vectors(MapResult& r, const MapRequest& q) {
    const auto of = [&q](const ex::VectorField& f, const VectorView& v) { return speed_range(f, v, q.log, q.clip); };
    if (q.fixed) return *q.fixed;
    if (q.range_mode == "zoom") return of(*r.vectors, vector_view(r, q.range_view));
    if (q.preview_range) return *q.preview_range;
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    if (q.range_mode == "slice" && q.zoom && !smoothed_cube(q))        // (the map's colours)
        if (const auto f = ex::vector_field(o, q.field, q.axis, q.index, sigma, q.gradient, q.thickness)) return of(*f, {});
    if (q.range_mode == "cube") {
        MapRequest m = q;                         // the output's own map (of a zoom, a hi-res slice)
        m.zoom.reset(), m.other.reset();
        if (!q.hires.empty()) m.hires.clear(), m.thickness = 1;
        try {
            const auto v = whole_cube_range(m, sigma);
            r.cube_range = true;
            return v;
        } catch (const std::exception&) {         // (the field is not among the output's grids: the slice's own)
        }
    }
    if (q.zoom)                                   // (the map's colours as dragged)
        if (const auto& c = q.zoom->colours; c && c->field == q.field && c->component == shown_as(q) && c->log == q.log) return c->range;
    return of(*r.vectors, vector_view(r, {0, 0, 1, 1}));
}

// a map's picture from its plane (made by make_map): colours, the shown part shrunk to the canvas, arrows, contour
// lines (with_contours; false: 'halt' was raised before they were done)
bool picture_of(const std::shared_ptr<MapResult>& r, const MapRequest& q, bool with_contours,
                const std::atomic<bool>* halt) {
    const ex::OutputSet& o = *q.out;
    const double sigma = o.smooth_cells(q.smooth_mpc);
    const int64_t n0 = r->plane.n0, n1 = r->plane.n1;
    const bool vectors = bool(r->vectors);                // arrows on white
    // the picture: x along the plane's rows, y its columns, upward
    std::vector<double> img(vectors ? 0 : size_t(n0 * n1));
    if (!vectors) {
        constexpr int64_t T = 64;                        // in tiles (a column of the plane is a row of the picture)
        const int64_t ty = (n1 + T - 1) / T, tx = (n0 + T - 1) / T;
        const double* pv = r->plane.v.data();
#pragma omp parallel for schedule(static) if (n0 * n1 > (1 << 16))
        for (int64_t t = 0; t < ty * tx; t++) {
            const int64_t y0 = (t / tx) * T, x0 = (t % tx) * T;
            const int64_t y1 = std::min(n1, y0 + T), x1 = std::min(n0, x0 + T);
            for (int64_t x = x0; x < x1; x++)
                for (int64_t y = y0; y < y1; y++) img[size_t(y * n0 + x)] = pv[size_t(x * n1 + (n1 - 1 - y))];
        }
    }
    const bool stand_in = r->shown_field != q.field && ex::is_class_part(q.component);
    const bool log = (q.log || stand_in) && !r->compared;
    const bool sym = r->compared || q.symmetric;
    std::optional<std::pair<double, double>> vr = q.fixed && !stand_in ? q.fixed : q.preview_range;
    if (vectors) vr = range_of_vectors(*r, q);
    if (!vr && q.range_mode == "zoom") vr = part_range(r->plane, q.range_view, log, q.clip, sym);
    if (!vr && q.zoom && q.range_mode != "zoom") {   // choice 32: the map's colours (the field's, as dragged)
        const auto& c = q.zoom->colours;
        const bool own = r->shown_field == q.field;
        const bool dragged = c && c->field == r->shown_field && c->component == (own ? q.component : "") && c->log == log;
        if (dragged && c->mode == q.range_mode && c->clip == q.clip && c->smooth_mpc == q.smooth_mpc)
            vr = c->range;
        else if (const auto kept = own ? kept_cube_range(q) : std::nullopt)
            vr = kept, r->cube_range = true;
        else if (own && q.range_mode == "cube" && !smoothed_cube(q))
            vr = whole_cube_range(q, sigma), r->cube_range = true;
        else if (own && q.range_mode == "slice" && !smoothed_cube(q))
            vr = slice_range(q, sigma);
        else if (dragged)
            vr = c->range;
    }
    if (!vr && r->hires && q.range_mode == "cube") {
        // choice 40: the grid map's colours (the whole cube's range of the same field, smoothed by the same length),
        // so the colours hold while stepping and between the grid and the hi-res plane; a field the grid lacks: a
        // stack's range sampled through it, a single plane its own
        const auto names = o.field_names();
        if (std::find(names.begin(), names.end(), q.field) != names.end() && o.dim == 3) {
            try {
                vr = whole_cube_range(q, sigma);
                r->cube_range = true;
            } catch (const std::exception&) {
            }
        }
        if (!vr && ex::is_stack(q.hires)) {
            static std::mutex m;
            static std::map<std::string, std::optional<std::pair<double, double>>> kept;
            char key[640];
            std::snprintf(key, sizeof key, "%s|%s|%s|%d|%.6g|%d|%lld", q.hires.c_str(), q.field.c_str(),
                          q.component.c_str(), int(q.log), q.clip, int(q.symmetric), (long long)q.written);
            std::unique_lock<std::mutex> l(m);
            auto it = kept.find(key);
            if (it == kept.end()) {
                l.unlock();
                const auto v = ex::stack_range(q.hires, q.field, q.component, q.log, q.clip, q.symmetric);
                l.lock();
                if (kept.size() > 64) kept.clear();
                it = kept.emplace(key, v).first;
            }
            vr = it->second;
            if (vr) r->range_note = "the stack's range";
        }
    }
    if (!vr && !q.zoom && q.hires.empty() && q.range_mode == "cube" && !r->compared) {
        try {
            vr = whole_cube_range(q, sigma);
            r->cube_range = true;
        } catch (const ex::Smooth3DRefused&) {         // (the smoothed cube let go of meanwhile: its own colours)
        }
    }
    // (a comparison's typed range as typed, not made symmetric about 0)
    ex::Colored c;
    if (vectors) c.vmin = vr->first, c.vmax = vr->second, c.rgb.assign(size_t(n0 * n1 * 3), 255);
    else c = ex::colorize(std::move(img), map_colours(*r), log, q.clip, 100.0 - q.clip,
                          sym && !(r->compared && q.fixed), vr, true);
    r->rgb = std::move(c.rgb);
    r->w = int(n0), r->h = int(n1);
    r->lo = c.vmin, r->hi = c.vmax;
    r->nodata = c.nodata;
    r->log_scale = log, r->sym = sym;
    take_arrows(*r, q);
    ex::ForegroundRead::reads_done();          // (read all it needs: a background grid load goes on while it computes)
    // what the canvas would do when it draws the map, done here (off the screen's thread): the shown part shrunk by
    // area to its pixels (and add_contours strokes the contour layer)
    shrink_for(*r, q.geom);
    if (q.contours) {
        r->contours_pending = true;
        if (with_contours) {
            auto part = trace_contours(*r, q, halt);
            if (!part) return false;
            part->apply(*r);
        }
    }
    return true;
}

// The contour lines of a map made by make_map: traced, as image-pixel paths, their labels and colour-bar marks, and
// stroked for the canvas (nullopt: a cancel raised meanwhile, a newer map asked for). Reads the map only.
std::optional<ContourPart> trace_contours(const MapResult& rr, const MapRequest& q, const std::atomic<bool>* cancel,
                                          int64_t max_side) {
    const MapResult* r = &rr;
    const ex::OutputSet& o = *q.out;
    const int64_t n0 = r->plane.n0, n1 = r->plane.n1;
    ct::TraceOptions t;
    // the window shown (choice 6: traced at the screen's resolution): image fractions -> plane rows / columns
    t.window.r0 = int64_t(std::floor(q.view[0] * n0));
    t.window.r1 = int64_t(std::ceil(q.view[2] * n0));
    t.window.c0 = n1 - int64_t(std::ceil(q.view[3] * n1));
    t.window.c1 = n1 - int64_t(std::floor(q.view[1] * n1));
    t.target = q.target;
    t.periodic = o.wraps() && !r->compared && !q.zoom && q.hires.empty() && n0 == o.n;
    t.diverging = r->sym;
    t.min_px = 6.0;                  // choice 25: crowded levels thinned below 6 screen pixels apart
    t.cancel = cancel;
    t.max_side = max_side;
    ContourPart out;
    out.coarse = max_side > 0;
    auto& lines = out.lines;
    auto& layers = out.layers;
    auto& labels = out.labels;
    auto& marks = out.marks;
    static const bool times = std::getenv("LAMINA_CONTOUR_TIMES") != nullptr;    // (timing checks)
    QElapsedTimer clk;
    clk.start();
    lines = ct::map_lines(r->plane.v, n0, n1, r->shown_field, r->lo, r->hi, r->log_scale,
                          map_colours(*r), r->compared, q.detail, t);
    const qint64 t_lines = clk.elapsed();
    if (cancel && cancel->load()) return std::nullopt;
    if (lines && r->vectors)
        std::fill(lines->colours.begin(), lines->colours.end(), kLinesOnWhite);
    if (lines) {
        const auto& m = *lines;
        const auto image_lines = ct::image_lines(m);
        layers.resize(image_lines.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = 0; k < image_lines.size(); k++) {
            const auto& c = m.colours[k];
            ContourLayer& L = layers[k];
            L.colour = QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2]));
            L.width_pt = m.styles[k].width;
            L.dashed = m.styles[k].dashed;
            size_t n = 0;
            for (const auto& ln : image_lines[k]) n += ln.pts.size() + 1;
            L.path.reserve(int(n));
            for (const auto& ln : image_lines[k]) {
                if (ln.pts.empty()) continue;
                L.path.moveTo(ln.pts[0][0], ln.pts[0][1]);
                for (size_t i = 1; i < ln.pts.size(); i++) L.path.lineTo(ln.pts[i][0], ln.pts[i][1]);
                if (ln.closed) L.path.closeSubpath();
            }
        }
        for (size_t k = 0; k < layers.size(); k++) marks.emplace_back(m.levels[k], layers[k].colour);
        for (const auto& l : m.labels) {
            const auto& c = m.colours[l.level];
            labels.push_back({l.i + 0.5, double(m.cols) - l.j - 0.5, l.angle, qs(l.text),
                              QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2])), m.levels[l.level]});
        }
    }
    if (!q.geom.size.isEmpty() && !layers.empty()) {
        const double aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
        out.key = contour_key(q.geom, r->w, r->h, aspect);
        out.stroked = stroke_contours(layers, out.key);
    }
    if (times) std::fprintf(stderr, "contours: lines %lld ms, paths+stroke %lld ms\n", (long long)t_lines,
                            (long long)(clk.elapsed() - t_lines));
    if (cancel && cancel->load()) return std::nullopt;
    return out;
}

// a map made from one drawn before off the same plane (same_plane): as it was with its own lines, or in its colours
// (null: 'halt' was raised meanwhile)
std::shared_ptr<MapResult> map_redone(const MapResult& o, const MapRequest& q, bool with_contours = true,
                                      const std::atomic<bool>* halt = nullptr) {
    if (o.provisional || !same_map(q, o.req)) return map_recoloured(o, q, with_contours, halt);
    auto r = map_again(o, q);
    if (q.contours && with_contours) {
        auto part = trace_contours(*r, q, halt);
        if (!part) return nullptr;
        part->apply(*r);
    }
    return r;
}

// a map's colours, for a zoom of it (provisional ones are no range's)
ZoomColours colours_of(const MapResult& r) {
    const MapRequest& q = r.req;
    return {q.field, shown_as(q), q.log, {r.lo, r.hi}, r.provisional ? "" : q.fixed ? "fixed" : q.range_mode, q.clip, q.smooth_mpc};
}

}  // namespace


// RENDER-AHEAD for slice stacks (explore_ahead.py, reviewed): while a stack's plane is shown, background threads make
// its neighbours along the axis shown -- first in the direction last stepped, as many a side as fit in the budget
// (a quarter of the memory, at most 24 GB, at most 256 a side) -- so the next steps draw at once. The planes kept are
// exactly the map worker's (make_map). Reviewed (choice 42): the window shrinks when the machine runs short of memory
// (macOS's memory-pressure warning, or less than a tenth of it free when a plane is kept) and grows back once it is
// free again; a stack still being written drops only its cuts across the slices when a slice is added.
// Grid maps too (Luuk's choice of 16 Dec, "slices ahead"): once a grid map is drawn, its next planes along the axis
// (kGridReach a side, the direction last stepped first) are made the same way; a mean-field derivative's are found in
// one pass over the velocity grid for all of them. The map worker takes a grid map from here when it is kept or being
// made, and makes it itself (lines after the map) otherwise.
class StackAhead {
public:
    static constexpr int64_t kGridReach = 4;
    static constexpr int64_t kMfChunk = 8;     // a mean-field derivative's planes found ahead in one pass (and its reach)
    // a grid map whose neighbours are made ahead: a plane of the grid itself (no zoom, comparison, hi-res or preview)
    static bool grid(const MapRequest& q) {
        return q.hires.empty() && !q.zoom && !q.other && !q.preview_of && !q.preview && q.out && q.out->dim == 3;
    }
    // the plane's place along the axis: a stack's cell, or the grid's plane
    static int64_t place(const MapRequest& q) { return q.hires.empty() ? q.index : q.stack_index; }
    explicit StackAhead(int workers) : workers_(std::max(1, workers)) {
        full_budget_ = std::min(24e9, 0.25 * lamina::physical_memory_bytes());
        budget_ = full_budget_;
#ifdef __APPLE__
        src_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                      DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                                      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (src_) {
            dispatch_set_context(src_, this);
            dispatch_source_set_event_handler_f(src_, [](void* ctx) {
                auto* self = static_cast<StackAhead*>(ctx);
                const unsigned long level = dispatch_source_get_data(self->src_);
                self->pressure((level & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0);
            });
            dispatch_resume(src_);
        }
#endif
    }
    ~StackAhead() {
#ifdef __APPLE__
        if (src_) {
            dispatch_source_cancel(src_);
            dispatch_release(src_);
        }
#endif
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }

    static std::string family(const MapRequest& q) {
        std::string f;
        auto add = [&](const std::string& x) { f += x + '|'; };
        char b[128];
        add(q.out ? q.out->root : "");
        add(q.hires), add(q.field), add(shown_as(q)), add(q.gradient), add(q.cmap), add(q.range_mode);
        std::snprintf(b, sizeof b, "%d|%.9g|%.9g|%d|%d|%d|%d", q.axis, q.smooth_mpc, q.clip, int(q.log),
                      int(q.symmetric), int(q.hires_central), int(q.smooth3d));
        add(b);
        add("t" + std::to_string(q.thickness) + (q.arrows ? "a" : ""));      // a slab's cells, the arrows over it
        if (q.fixed) {
            std::snprintf(b, sizeof b, "%.12g,%.12g", q.fixed->first, q.fixed->second);
            add(b);
        } else if (q.range_mode == "zoom") {
            std::snprintf(b, sizeof b, "%.6g,%.6g,%.6g,%.6g", q.range_view[0], q.range_view[1], q.range_view[2], q.range_view[3]);
            add(b);
        }
        if (q.contours) {                 // traced for the view shown, at its size
            std::snprintf(b, sizeof b, "c%d|%lld|%.6g,%.6g,%.6g,%.6g", q.detail, (long long)q.target, q.view[0],
                          q.view[1], q.view[2], q.view[3]);
            add(b);
        }
        if (q.axis != stack_own_axis(q.hires)) add("w" + std::to_string(q.written));   // a cut: the slices written
        return f;
    }
    // what the pictures of one scroll through a stack share (the plane aside): its family without the contours
    static std::string scroll_key(const MapRequest& q) {
        MapRequest c = q;
        c.contours = false;
        return family(c);
    }
    // the maps whose colours a stack's quick preview may borrow: the same stack, axis, field and scale
    static std::string range_key(const MapRequest& q) {
        char b[160];
        std::snprintf(b, sizeof b, "|%d|%d|%.9g|%d|%.9g", q.axis, int(q.log), q.clip, int(q.symmetric), q.smooth_mpc);
        return q.hires + '|' + q.field + '|' + shown_as(q) + '|' + q.cmap + b;
    }
    // the plane of 'q' is kept (drawn at once: no quick preview needed; one being made still gets its preview)
    bool ready(const MapRequest& q) {
        const auto key = std::make_pair(family(q), place(q));
        std::lock_guard<std::mutex> l(m_);
        return kept_.count(key) > 0;
    }
    static int stack_own_axis(const std::string& data) {
        try {
            return ex::stack_axis_of(data);
        } catch (const std::exception&) {
            return -1;
        }
    }

    // the plane of 'q' as made before in other colours, or with other contour lines (want() keeps them): null without one
    std::shared_ptr<const MapResult> before(const MapRequest& q) {
        std::shared_ptr<const MapResult> r;
        {
            std::lock_guard<std::mutex> l(m_);
            if (const auto it = old_.find(place(q)); it != old_.end()) r = it->second.first;
        }
        return r && redoable(*r, q) ? r : nullptr;
    }

    // the worker's map: from the window (waiting while a thread makes it), else made here and kept
    std::shared_ptr<MapResult> make(const MapRequest& q) {
        const auto key = std::make_pair(family(q), place(q));
        {
            std::unique_lock<std::mutex> l(m_);
            {
                const ex::ForegroundRead::Pause pause;   // (the plane's maker may wait for a background grid load)
                cv_.wait(l, [&] { return !making_.count(key); });
            }
            auto it = kept_.find(key);
            if (it != kept_.end()) {         // (handed over as kept: the serial goes with it, never into it)
                hits_++;
                return it->second.first;
            }
            making_.insert(key);
        }
        std::shared_ptr<MapResult> r;
        try {
            const std::shared_ptr<const MapResult> from = before(q);
            r = from ? map_redone(*from, q) : make_map(q);
        } catch (...) {
            std::lock_guard<std::mutex> l(m_);
            making_.erase(key);
            cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> l(m_);
        keep(key, r);
        making_.erase(key);
        cv_.notify_all();
        return r;
    }

    // a grid map made ahead (or being made: waited for), else none: the map worker makes it itself
    std::shared_ptr<MapResult> kept(const MapRequest& q) {
        const auto key = std::make_pair(family(q), place(q));
        std::unique_lock<std::mutex> l(m_);
        {
            const ex::ForegroundRead::Pause pause;
            cv_.wait(l, [&] { return !making_.count(key); });
        }
        auto it = kept_.find(key);
        if (it == kept_.end()) return nullptr;
        hits_++;
        return it->second.first;
    }

    // the map worker makes a map of its own: a grid's planes ahead wait meanwhile (a held key's planes come first;
    // a mean-field derivative's pass goes on: it serves the planes asked for next)
    struct Foreground {
        explicit Foreground(StackAhead& a) : a_(a) {
            std::lock_guard<std::mutex> l(a_.m_);
            a_.fg_++;
        }
        ~Foreground() {
            {
                std::lock_guard<std::mutex> l(a_.m_);
                a_.fg_--;
                a_.fg_end_ = std::chrono::steady_clock::now();
            }
            a_.cv_.notify_all();
        }
        Foreground(const Foreground&) = delete;
        Foreground& operator=(const Foreground&) = delete;
        StackAhead& a_;
    };

    // the map of 'q' is asked for: the planes being made ahead for another field, colours or view (with contours) are
    // of no use any more, and their threads are the map's (a zoom's steps, one after the other)
    void turn_to(const MapRequest& q) {
        const std::string fam = family(q);
        std::lock_guard<std::mutex> l(m_);
        if (fam != last_fam_) *halt_ = true;
        if (has_target_ && !same_values(q, target_)) away_ = true;
    }

    // the plane of 'q' is shown: make its neighbours (the direction from the last plane asked for first)
    void want(const MapRequest& q) {
        const std::string fam = family(q);
        std::lock_guard<std::mutex> l(m_);
        const int64_t k = place(q);
        const int dir = last_fam_ != fam ? 0 : k > last_k_ ? 1 : k < last_k_ ? -1 : dir_;
        if (last_fam_ != fam || *halt_) {
            *halt_ = true;                        // (those of the family before)
            halt_ = std::make_shared<std::atomic<bool>>(false);
        }
        dir_ = dir, last_fam_ = fam, last_k_ = k;
        away_ = false;
        grid_ = q.hires.empty();
        mf_ = grid_ && q.out && q.out->computes_mean_field(q.field, q.gradient);
        window_fetched_ = false;
        // another field or stack: a new window. Other colours or contour lines only: the planes made stay, and each is
        // drawn again from its values when its turn comes
        auto same = [&](const MapResult& r) {
            MapRequest t = q;
            t.index = r.req.index, t.stack_index = r.req.stack_index;
            return same_plane(r.req, t);
        };
        for (auto it = old_.begin(); it != old_.end();)
            if (!same(*it->second.first)) {
                total_ -= it->second.second;
                it = old_.erase(it);
            } else {
                ++it;
            }
        for (auto it = kept_.begin(); it != kept_.end();)
            if (it->first.first != fam) {
                if (!std::getenv("LAMINA_NO_RECOLOUR") && same(*it->second.first)) {
                    drop_old(it->first.second);
                    old_[it->first.second] = it->second;
                } else {
                    total_ -= it->second.second;
                }
                it = kept_.erase(it);
            } else {
                ++it;
            }
        largest_ = 0;
        for (const auto& e : kept_) largest_ = std::max(largest_, e.second.second);
        for (auto it = failed_.begin(); it != failed_.end();) it = it->first != fam ? failed_.erase(it) : std::next(it);
        target_ = q;
        has_target_ = true;
        // a held key along z: the window of planes it reaches next is read before it gets there
        ahead_z_ = grid_ && !mf_ && q.axis == 2 && dir ? k + dir * kZAhead : -1;
        try {
            n_ = grid_ ? q.out->n : ex::stack_cells(q.hires, q.axis);
        } catch (const std::exception&) {
            n_ = 0;
        }
        while (int(threads_.size()) < workers_) threads_.emplace_back([this] { run(); });
        cv_.notify_all();
    }

    void clear() {
        std::lock_guard<std::mutex> l(m_);
        kept_.clear(), old_.clear(), failed_.clear();
        total_ = 0, plane_bytes_ = 0, largest_ = 0;
        has_target_ = false;
        last_fam_.clear();
        cv_.notify_all();
    }

    json::object stats() {
        std::lock_guard<std::mutex> l(m_);
        return json::object{{"made", made_},     {"hits", hits_},   {"kept", int64_t(kept_.size())},
                            {"reach", reach()},  {"budget", budget_}, {"bytes", total_},
                            {"pressure", pressure_events_}, {"redone", redone_}, {"old", int64_t(old_.size())}};
    }

    // macOS's memory-pressure event (choice 42): half the window on a warning, the nearest planes only when critical
    void pressure(bool critical) {
        std::lock_guard<std::mutex> l(m_);
        pressure_events_++;
        const double one = std::max(1.0, double(plane_bytes_));
        budget_ = critical ? 3 * one : std::max(3 * one, total_ / 2.0);
        trim();
    }

private:
    // the budget left for the planes kept: the maps being made (here and by the map worker) and two more (the quick
    // preview's, the one shown) hold their full-size arrays meanwhile, so the whole stays near the budget
    double room() const {
        return std::max(double(plane_bytes_), budget_ - double(making_.size() + 2) * double(plane_bytes_));
    }
    int64_t reach() const {               // planes kept a side: as many as fit with the one shown, at most 256
        const int64_t most = mf_ ? kMfChunk : grid_ ? kGridReach : 256;     // (a grid's: kGridReach)
        if (plane_bytes_ <= 0) return std::min<int64_t>(16, most);
        // (with every thread making one: a reach counted while none does asks for planes that keep() then drops as
        // too many, made and dropped again and again while the memory is short; all as large as the largest: with
        // contour lines the planes differ in size)
        const double one = double(std::max(plane_bytes_, largest_)), free = budget_ - double(workers_ + 3) * one;
        return std::max<int64_t>(1, std::min<int64_t>(most, (int64_t(free / one) - 1) / 2));
    }
    static int64_t bytes_of(const MapResult& r) {
        int64_t n = int64_t(r.plane.v.size() * 8 + r.rgb.size());
        n += int64_t(r.prep.scaled.sizeInBytes() + r.prep.contours.sizeInBytes() + r.prep.arrows.sizeInBytes());
        for (const auto& L : r.layers) n += int64_t(L.path.elementCount()) * 24;
        if (r.vectors) n += int64_t(r.vectors->u.size() + r.vectors->v.size() + r.vectors->w.size()) * 4;
        n += int64_t(r.vector_arrows.x.size()) * 36;
        return n;
    }
    void drop_old(int64_t place) {
        const auto it = old_.find(place);
        if (it == old_.end()) return;
        total_ -= it->second.second;
        old_.erase(it);
    }
    void keep(const std::pair<std::string, int64_t>& key, const std::shared_ptr<MapResult>& r) {
        const int64_t nb = bytes_of(*r);
        if (key.first == last_fam_) drop_old(key.second);
        if (auto it = kept_.find(key); it != kept_.end()) total_ -= it->second.second;
        kept_[key] = {r, nb};
        total_ += nb;
        plane_bytes_ = nb;
        if (key.first == last_fam_) largest_ = std::max(largest_, nb);
        // short of memory (less than a tenth free): the window halves; plenty again (a quarter free): back to full
        const double avail = lamina::available_memory_bytes(), phys = lamina::physical_memory_bytes();
        if (avail > 0 && avail < 0.1 * phys) {
            budget_ = std::max(3.0 * double(nb), double(total_) / 2.0);
            pressure_events_++;
        } else if (avail > 0.25 * phys && budget_ < full_budget_) {
            budget_ = std::min(full_budget_, budget_ * 2);
        }
        trim();
    }
    void trim() {                         // the farthest from the plane shown go first
        bool dropped = false;
        while (double(total_) > room() && kept_.size() + old_.size() > 1) {
            auto far = kept_.end();
            int64_t fd = -1;
            for (auto it = kept_.begin(); it != kept_.end(); ++it) {
                const int64_t d = it->first.first != last_fam_ ? INT64_MAX : std::llabs(it->first.second - last_k_);
                if (d > fd) fd = d, far = it;
            }
            int64_t od = -1, op = 0;                 // (those in other colours first of two as far)
            for (const auto& e : old_)
                if (const int64_t d = std::llabs(e.first - last_k_); d > od) od = d, op = e.first;
            if (od >= fd) {
                drop_old(op);
                dropped = true;
                continue;
            }
            if (fd <= 1) break;
            total_ -= far->second.second;
            kept_.erase(far);
            dropped = true;
        }
#ifdef __APPLE__
        // macOS keeps freed large blocks for reuse, counted as the app's memory until the system asks: give them back
        if (dropped) malloc_zone_pressure_relief(nullptr, 0);
#else
        (void)dropped;
#endif
    }
    // the two maps show the same values of the same field (whatever their plane and colours)
    static bool same_values(const MapRequest& a, const MapRequest& b) {
        return a.out == b.out && a.field == b.field && a.component == b.component && a.vectors == b.vectors &&
               a.gradient == b.gradient && a.hires == b.hires;
    }
    bool in_window(const std::pair<std::string, int64_t>& key) const {
        return has_target_ && key.first == last_fam_ && std::llabs(key.second - last_k_) <= reach();
    }
    void run() {
        const ex::BackgroundWork bg;        // (its passes over a velocity grid let the map being made read first)
        std::vector<int64_t> fetch;
        for (;;) {
            MapRequest q;
            std::pair<std::string, int64_t> key;
            std::shared_ptr<std::atomic<bool>> halt;
            {
                std::unique_lock<std::mutex> l(m_);
                for (;;) {
                    if (stop_) return;
                    bool found = false;
                    if (ahead_z_ >= 0) {
                        const int64_t k = std::exchange(ahead_z_, -1);
                        const auto asked = std::make_pair(last_fam_, k / kZAhead);
                        if (asked != asked_z_) {
                            asked_z_ = asked;
                            const MapRequest t = target_;
                            l.unlock();
                            try {
                                ex::prefetch_z_planes(*t.out, t.field, t.component, t.gradient, k);
                                if (const std::string of = arrows_of(*t.out, t.field); t.arrows && !of.empty() && of != t.field)
                                    ex::prefetch_z_planes(*t.out, of, "", "stored", k);
                            } catch (const std::exception&) {
                            }
                            l.lock();
                            continue;
                        }
                    }
                    if (mf_ && fetching_) {              // (the values its planes come from are being found)
                        cv_.wait(l);
                        continue;
                    }
                    if (grid_ && !mf_ && fg_ > 0) {      // (a held key: its planes only; ahead once it stops)
                        cv_.wait(l);
                        continue;
                    }
                    if (grid_ && !mf_ && std::chrono::steady_clock::now() < fg_end_ + kQuiet) {
                        cv_.wait_until(l, fg_end_ + kQuiet);
                        continue;
                    }
                    if (has_target_ && n_ > 0 && !*halt_) {
                        const int64_t R = reach();
                        for (int64_t j = 1; j <= R && !found; j++)
                            for (int s : {dir_ >= 0 ? 1 : -1, dir_ >= 0 ? -1 : 1}) {
                                // (a mean-field derivative's plane costs a pass over the velocity grid: one behind)
                                if (mf_ && j > 1 && (dir_ ? s != dir_ : j > 2)) continue;
                                const int64_t k = last_k_ + s * j;
                                if (k < 0 || k >= n_) continue;
                                const auto kk = std::make_pair(last_fam_, k);
                                if (kept_.count(kk) || making_.count(kk) || failed_.count(kk)) continue;
                                key = kk;
                                found = true;
                                break;
                            }
                    }
                    if (found) break;
                    cv_.wait(l);
                }
                making_.insert(key);
                q = target_;
                halt = halt_;
                if (mf_ && !window_fetched_) {       // a mean-field derivative's window: its gradients in one pass
                    window_fetched_ = true;          // the next kMfChunk the way scrolled once the window nears them
                    const int fwd = dir_ >= 0 ? 1 : -1;
                    if (fetch_fam_ != last_fam_ || fetch_dir_ != fwd) fetch_fam_ = last_fam_, fetch_dir_ = fwd, fetched_to_ = last_k_;
                    if ((fetched_to_ - last_k_) * fwd < reach()) {
                        int64_t from = (fwd > 0 ? std::max(fetched_to_, last_k_) : std::min(fetched_to_, last_k_)) + fwd;
                        if (!dir_) fetch.push_back(last_k_ - 1);
                        for (int64_t j = 0; j < kMfChunk; j++) fetch.push_back(from + fwd * j);
                        fetched_to_ = from + fwd * (kMfChunk - 1);
                        fetch.erase(std::remove_if(fetch.begin(), fetch.end(),
                                                   [&](int64_t k) {
                                                       const auto kk = std::make_pair(last_fam_, k);
                                                       return k < 0 || k >= n_ || kept_.count(kk) || failed_.count(kk) ||
                                                              old_.count(k);
                                                   }),
                                    fetch.end());
                        fetching_ = !fetch.empty();
                    }
                }
            }
            const bool first = !fetch.empty();
            if (first) {
                try {
                    if (q.out->computes_mean_field(q.field, q.gradient) &&
                        !ex::derived_kept(*q.out, q.field, q.component, q.gradient))
                        ex::prefetch_mean_field(*q.out, q.axis, fetch);
                } catch (const std::exception&) {
                }
                fetch.clear();
                {
                    std::lock_guard<std::mutex> l(m_);
                    fetching_ = false;                   // (the other threads waited for the pass)
                }
                cv_.notify_all();
            }
            if (grid_) {
                q.index = key.second;
            } else {
                q.stack_index = key.second;
                try {
                    q.index = ex::stack_grid_index(*q.out, q.hires, key.second, q.axis);
                } catch (const std::exception&) {
                }
            }
            std::shared_ptr<MapResult> r;
            const std::shared_ptr<const MapResult> from = before(q);
            try {
                r = from ? map_redone(*from, q, true, halt.get()) : make_map(q, true, halt.get());
            } catch (const std::exception&) {
            }
            {
                std::lock_guard<std::mutex> l(m_);
                if (from && r) redone_++;
                const bool current = same_values(q, target_);      // (not of an output read again since: Refresh)
                if (!r && *halt) {
                } else if (!r) {
                    if (current) failed_.insert(key);
                } else if (current && in_window(key)) {
                    keep(key, r);
                    made_++;
                }
                making_.erase(key);
                cv_.notify_all();
            }
            // a mean-field derivative's nearest planes are there: its values for every cell now, when they fit in
            // memory (the planes, averages and ranges after that are read off them), while its field is the one shown
            if (first) {
                try {
                    if (q.out->computes_mean_field(q.field, q.gradient))
                        ex::prefetch_derived(*q.out, q.field, q.component, q.gradient, [&] {
                            std::lock_guard<std::mutex> l(m_);
                            return !stop_ && has_target_ && !away_ && same_values(q, target_);
                        });
                } catch (const std::exception&) {
                }
            }
        }
    }

    static constexpr int64_t kZAhead = 16;           // the planes of the smallest window (explore_slice quick_window)
    int workers_;
    std::mutex m_;
    std::condition_variable cv_;
    std::shared_ptr<std::atomic<bool>> halt_ = std::make_shared<std::atomic<bool>>(false);   // raised: the planes being
                                                     // made ahead are of another family than the map asked for (turn_to)
    bool away_ = false;                              // a map of another field asked for (its values ahead: no more)
    int64_t ahead_z_ = -1;                           // a z-plane whose window is to be read ahead (-1: none)
    std::pair<std::string, int64_t> asked_z_{"", -1};                    // ... the last one asked for
    std::map<std::pair<std::string, int64_t>, std::pair<std::shared_ptr<MapResult>, int64_t>> kept_;
    std::map<int64_t, std::pair<std::shared_ptr<MapResult>, int64_t>> old_;     // by place: the same values in the colours
                                                     // (or with the contour lines) shown before, until made anew
    std::set<std::pair<std::string, int64_t>> making_, failed_;
    MapRequest target_;
    bool has_target_ = false, stop_ = false;
    bool grid_ = false, mf_ = false, window_fetched_ = false, fetching_ = false;
    std::string fetch_fam_;                          // the mean-field gradients asked for ahead: up to this plane
    int fetch_dir_ = 0;
    int64_t fetched_to_ = 0;
    int fg_ = 0;                                     // maps the map worker is making (Foreground), the last's end
    std::chrono::steady_clock::time_point fg_end_{};
    static constexpr std::chrono::milliseconds kQuiet{60};     // a grid map's window; its gradients asked for in one pass
    std::string last_fam_;
    int64_t last_k_ = 0, n_ = 0;
    int dir_ = 0;
    int64_t total_ = 0, made_ = 0, redone_ = 0, hits_ = 0, pressure_events_ = 0;
    int64_t plane_bytes_ = 0, largest_ = 0;          // the last plane kept; the largest since the window last moved
    double budget_ = 0, full_budget_ = 0;
    std::vector<std::thread> threads_;
#ifdef __APPLE__
    dispatch_source_t src_ = nullptr;
#endif
};


// ---- colour ranges found ahead (Luuk's choice, 16 Dec): the whole-cube ranges a map is likely to ask for next, one at
// a time on a thread of their own while the map shown stays: the velocity derivatives' (their pass over the velocity
// grid finds the plane shown too) and the field's at the smoothing widths a step either side. A new list replaces the
// old; a range found already is skipped, and the map worker's own range waits for a pass already under way
class RangeAhead {
public:
    struct Job {
        MapRequest q;
        double sigma = 0;
        bool also = false;                // the plane shown found in the same pass
        // the range of the map shown in its own colours for now (provisional_first): first, without the settling, and
        // 'done' called (on this thread) when it is known or could not be found
        bool urgent = false;
        std::function<void(bool)> done;
    };
    RangeAhead() : th_([this] { run(); }) {}
    ~RangeAhead() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
            jobs_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    RangeAhead(const RangeAhead&) = delete;
    RangeAhead& operator=(const RangeAhead&) = delete;
    void want(std::vector<Job> jobs) {
        {
            std::lock_guard<std::mutex> l(m_);
            jobs_.clear();
            for (auto& j : jobs) {
                if (!g_ranges.get(range_key(j.q, j.sigma))) jobs_.push_back(std::move(j));
                else if (j.done) j.done(true);
            }
            asked_ = std::chrono::steady_clock::now();
            if (jobs_.empty()) return;
        }
        cv_.notify_all();
    }
    int64_t found() const { return found_.load(); }

private:
    void run() {
        const ex::BackgroundWork bg;        // (its passes over a velocity grid let the map being made read first)
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [this] { return stop_ || !jobs_.empty(); });
                if (stop_) return;
                // the view settled first (a second without another map): the plane a pass finds is the one shown
                if (!jobs_.front().urgent && std::chrono::steady_clock::now() < asked_ + kSettle) {
                    cv_.wait_until(l, asked_ + kSettle);
                    continue;
                }
                j = std::move(jobs_.front());
                jobs_.pop_front();
            }
            try {
                std::optional<ex::UrgentWork> urgent;   // (the map shown waits for it: full speed, gui-speed-13's QoS off)
                if (j.urgent) urgent.emplace();
                if (!g_ranges.get(range_key(j.q, j.sigma))) {
                    whole_cube_range(j.q, j.sigma, j.also ? std::optional<std::pair<int, int64_t>>(
                                                                std::make_pair(j.q.axis, j.q.index))
                                                          : std::nullopt);
                    found_++;
                }
                if (j.done) j.done(true);
            } catch (const std::exception& e) {
                if (std::getenv("LAMINA_RANGE_TIMES"))
                    std::fprintf(stderr, "range ahead %s: %s\n", j.q.field.c_str(), e.what());
                if (j.done) j.done(false);
            }
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::chrono::steady_clock::time_point asked_{};
    static constexpr std::chrono::milliseconds kSettle{1000};
    bool stop_ = false;
    std::atomic<int64_t> found_{0};
    std::thread th_;
};

// the arrows of a map whose planes take a long read (arrows_for), made after the map on a thread of their own: those of
// the last map asked for
class ArrowWorker {
public:
    using Done = std::function<void(std::shared_ptr<MapResult>, std::shared_ptr<const std::optional<ex::Arrows>>, CanvasPrep)>;
    ArrowWorker(QObject* context, Done done) : context_(context), done_(std::move(done)), thread_([this] { loop(); }) {}
    ~ArrowWorker() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void submit(std::shared_ptr<MapResult> r) {
        {
            std::lock_guard<std::mutex> l(m_);
            pending_ = std::move(r);
        }
        cv_.notify_all();
    }

private:
    void loop() {
        const ex::BackgroundWork bg;                    // (the map being made reads first)
        for (;;) {
            std::shared_ptr<MapResult> r;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [this] { return stop_ || pending_; });
                if (stop_) return;
                r = std::exchange(pending_, nullptr);
            }
            std::shared_ptr<const std::optional<ex::Arrows>> a;
            CanvasPrep p;
            try {
                a = arrows_for(r->req, true).value_or(nullptr);
                if (a && *a) p = arrows_drawn(**a, *r, r->req);
            } catch (const std::exception&) {           // (a grid that cannot be read: no arrows)
            }
            QMetaObject::invokeMethod(context_, [d = done_, r, a, p] { d(r, a, p); }, Qt::QueuedConnection);
        }
    }
    QObject* context_;
    Done done_;
    std::mutex m_;
    std::condition_variable cv_;
    std::shared_ptr<MapResult> pending_;
    bool stop_ = false;
    std::thread thread_;
};

// one map at a time on its own thread; a request waiting is replaced by a newer one (only the latest is served)
// The map worker: the latest request only. A grid map with contour lines is drawn in two steps: the map at once, then
// (unless a newer map is asked for within kContourWait) its lines traced and handed over by 'lines' for the same map;
// a newer request cuts the tracing short. Scrolling through slices with contours on so draws every map as fast as
// without, the lines following once the scrolling pauses (they cost several times the map: ~170 ms a 1024² plane on
// an M1 Max, and the map waited for them).
class MapWorker {
public:
    using Done = std::function<void(std::shared_ptr<MapResult>, uint64_t)>;   // the map and the serial asked
    using Failed = std::function<void(std::string why, bool no_columns, uint64_t serial)>;
    // a map asked for within kQuickGap of the one before (a key held, a slider dragged): its contour lines wait
    // kContourWait for the next map before they are traced; a map asked for alone has them traced at once
    static constexpr std::chrono::milliseconds kContourWait{30}, kQuickGap{100};
    MapWorker(QObject* context, Done done, Failed failed, StackAhead* ahead = nullptr, Done lines = nullptr)
        : context_(context), done_(std::move(done)), failed_(std::move(failed)), lines_(std::move(lines)),
          ahead_(ahead), thread_([this] { loop(); }) {}
    ~MapWorker() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void submit(MapRequest q) {
        {
            std::lock_guard<std::mutex> l(m_);
            pending_ = std::move(q);
            cancel_ = true;               // (contour lines being traced for an older map: cut short)
            const auto now = std::chrono::steady_clock::now();
            quick_ = now - last_submit_ < kQuickGap;
            last_submit_ = now;
        }
        cv_.notify_all();
    }
    // the serial of the map whose contour lines this worker is about to trace or tracing (0: none), while no newer
    // map is asked for: finish_lines waits for them instead of tracing them a second time
    uint64_t lines_coming() {
        std::lock_guard<std::mutex> l(m_);
        return pending_ ? 0 : lines_serial_.load();
    }

private:
    void loop() {
        for (;;) {
            MapRequest q;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [this] { return stop_ || pending_.has_value(); });
                if (stop_) return;
                q = std::move(*pending_);
                pending_.reset();
            }
            std::shared_ptr<MapResult> r;
            std::string why;
            bool no_columns = false;
            const bool stack = ahead_ && ex::is_stack(q.hires) && q.stack_index >= 0;
            const bool later = q.contours && !stack && lines_;      // the lines in a second step
            bool again = false;                     // the map made before (map_again): a switch, not a held key
            try {
                const ex::ForegroundRead first;     // (the background grid load waits meanwhile)
                const ex::ForegroundCompute computing;      // (the passes ahead on the CPU wait too)
                if (ahead_ && StackAhead::grid(q)) ahead_->turn_to(q);
                if (last_ && !last_->provisional && !std::getenv("LAMINA_NO_MAP_AGAIN") && same_map(q, last_->req) &&
                    last_->read_from == sources_of(q) &&
                    (q.contours != last_->req.contours || q.detail != last_->req.detail || !same_picture(q, last_->req))) {
                    r = map_again(*last_, q);       // (only its lines or the part shown change: the map as it was)
                    again = true;
                    if (q.contours && !later) trace_contours(*r, q)->apply(*r);
                }
                if (!r && !stack && ahead_ && StackAhead::grid(q)) r = ahead_->kept(q);     // (made ahead)
                // the same values as the last map (in colours for now until its range was found; or its colours changed),
                // or as a plane made ahead in the colours before: only drawn again
                std::shared_ptr<const MapResult> from;
                if (!r && !stack && !std::getenv("LAMINA_NO_RECOLOUR")) {
                    if (last_ && redoable(*last_, q)) from = last_;
                    else if (ahead_ && StackAhead::grid(q)) from = ahead_->before(q);
                }
                auto make = [&](const MapRequest& w, bool lines) {
                    return from ? map_redone(*from, w, lines) : make_map(w, lines);
                };
                std::optional<std::pair<double, double>> colours;
                if (!r && !stack && provisional_first(q, &colours)) {     // colours at hand first
                    std::optional<StackAhead::Foreground> busy;
                    if (ahead_) busy.emplace(*ahead_);
                    MapRequest first = q;
                    if (colours) first.preview_range = colours;
                    else first.range_mode = "slice";
                    r = make(first, false);
                    r->req = q;
                    r->provisional = true;
                    r->range_note = "provisional";
                }
                if (!r && !stack && ahead_) {
                    const StackAhead::Foreground busy(*ahead_);     // (the planes ahead wait: this one first)
                    r = make(q, !later);
                }
                if (!r) r = stack ? ahead_->make(q) : make(q, !later);
            } catch (const ex::Smooth3DRefused& e) {
                why = e.what();
            } catch (const std::exception& e) {
                no_columns = dynamic_cast<const ex::NoColumnCopy*>(&e) != nullptr;
                why = std::string("Map not made: ") + e.what();
            }
            last_ = r;                              // (the picture for a contour switch next: map_again)
            if (r && later && r->contours_pending) lines_serial_ = q.serial;     // (before the map is on screen)
            if (r)
                QMetaObject::invokeMethod(context_, [d = done_, r, s = q.serial] { d(r, s); }, Qt::QueuedConnection);
            else
                QMetaObject::invokeMethod(context_, [f = failed_, why, no_columns, s = q.serial] { f(why, no_columns, s); },
                                          Qt::QueuedConnection);
            if (!r || !later || !r->contours_pending) continue;
            {
                std::unique_lock<std::mutex> l(m_);
                if (quick_ && !again)                // (maps asked for in quick succession: a held key's next)
                    cv_.wait_for(l, kContourWait, [this] { return stop_ || pending_.has_value(); });
                if (stop_) return;
                if (pending_) {                      // the next map first (its own lines after it)
                    lines_serial_ = 0;
                    continue;
                }
                cancel_ = false;
            }
            // a quick look at the lines first when the screen's detail costs several times as much, then those
            const bool quick = quick_lines_first(*r, q);
            // (a map in colours for now: its quick lines only, the map in its own colours follows)
            for (int pass = quick ? 0 : 1; pass < (r->provisional && quick ? 1 : 2); pass++) {
                std::optional<ContourPart> part;
                try {
                    std::optional<StackAhead::Foreground> busy;     // (the planes ahead wait: the lines shown first)
                    if (ahead_) busy.emplace(*ahead_);
                    const ex::ForegroundCompute tracing;            // (and the passes ahead on the CPU)
                    part = trace_contours(*r, q, &cancel_, pass == 0 ? kQuickSide : 0);
                } catch (const std::exception&) {
                    part.reset();
                }
                if (!part) {
                    lines_serial_ = 0;
                    break;
                }
                QMetaObject::invokeMethod(           // (put into the map on the screen's thread, which reads it)
                    context_,
                    [d = lines_, r, s = q.serial, pp = std::make_shared<ContourPart>(std::move(*part)), this] {
                        if (!pp->coarse) {
                            uint64_t mine = s;
                            lines_serial_.compare_exchange_strong(mine, 0);     // (on until they are in the map)
                        }
                        if (!r->contours_pending) return;          // (traced by finish_lines meanwhile)
                        pp->apply(*r);
                        d(r, s);
                    },
                    Qt::QueuedConnection);
                std::lock_guard<std::mutex> l(m_);
                if (stop_) return;
                if (pending_) {                      // a newer map asked for: the fine lines left (finish_lines)
                    lines_serial_ = 0;
                    break;
                }
            }
            if (r->provisional) {                    // (no more lines for it: the map in its own colours brings them)
                uint64_t mine = q.serial;
                lines_serial_.compare_exchange_strong(mine, 0);
            }
        }
    }
    std::shared_ptr<MapResult> last_;       // the last map made (worker thread only)
    QObject* context_;
    Done done_;
    Failed failed_;
    Done lines_;
    StackAhead* ahead_ = nullptr;
    std::mutex m_;
    std::condition_variable cv_;
    std::optional<MapRequest> pending_;
    std::atomic<bool> cancel_{false};
    std::atomic<uint64_t> lines_serial_{0};
    std::chrono::steady_clock::time_point last_submit_{};
    bool quick_ = false;                  // (under m_)
    bool stop_ = false;
    std::thread thread_;
};

// ------------------------------------------------------------------------------------------------ ExploreView
ExploreView::ExploreView(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    line = new ViewLine;
    title = line->title();
    title->setText("<b>Explore</b>");
    v->addWidget(line);
    canvas = new MapCanvas;
    v->addWidget(canvas, 1000);
    view3d = new View3D;
    view3d->setVisible(false);
    v->addWidget(view3d, 1000);
    busy = new QLabel(canvas);
    busy->setStyleSheet("background: rgba(32, 32, 32, 200); color: white; border-radius: 4px; padding: 4px 8px;");
    busy->setAttribute(Qt::WA_TransparentForMouseEvents);
    busy->move(8, 8);
    busy->hide();
    colorbar = new ColorBar;
    v->addWidget(colorbar);
    readout = new QLabel(" ");
    readout->setTextInteractionFlags(Qt::TextSelectableByMouse);
    v->addWidget(readout);
    under = new AnswerStrip;
    v->addWidget(under);
    // the colour bar right under the map and as wide as it: the canvas no taller than the picture at its width needs
    // (the room left over goes below everything), the bar's ends at the picture's edges
    v->addStretch(1);
    canvas->on_target = [this](const QRectF& t) {
        const int x = canvas->mapTo(this, QPoint(0, 0)).x() - colorbar->x();
        colorbar->set_span(t.left() + x, t.right() + x);
        const int fit = canvas->fit_height();
        if (fit != canvas->maximumHeight())
            QMetaObject::invokeMethod(this, [this] { canvas->setMaximumHeight(canvas->fit_height()); },
                                      Qt::QueuedConnection);
    };
}

// ------------------------------------------------------------------------------------------------ ExploreControls
namespace { bool same_box(const ex::OutputSet& a, const ex::OutputSet& b); }

ExploreControls::ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                                 std::function<std::vector<std::string>()> custom_dirs, QSettings* settings,
                                 QWidget* parent)
    : QWidget(parent), view_(view), data_root_(std::move(data_root)), custom_dirs_(std::move(custom_dirs)),
      settings_(settings) {
    save_options_ = save::loads(settings_ ? ss(settings_->value("explore/save_options", "").toString()) : "");
    if (settings_) save_folder_ = settings_->value("explore/save_folder", "").toString();
    build();
    // fields fill their row on every platform (macOS's style keeps them at their size hint, so a long snapshot name or
    // a wide combo pushed the row's buttons past the column's edge)
    fit_forms(this);
    // a combo's width is its column's, never its longest entry's (an output's long name or the PS derivatives' choice
    // made the column 700 px wide and the map small); the list it opens still shows every entry whole
    for (QComboBox* cb : findChildren<QComboBox*>()) {
        cb->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        cb->setMinimumContentsLength(10);
        QEvent style(QEvent::StyleChange);   // (the minimum size it worked out already forgotten: only this resets it)
        QApplication::sendEvent(cb, &style);
    }
    drawer_ = new save::Drawer(this);
    save_tips();
    {
        const char* e = std::getenv("LAMINA_STACK_WORKERS");
        ahead_ = std::make_unique<StackAhead>(e && std::atoi(e) > 0 ? std::atoi(e) : 3);
    }
    worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r, uint64_t serial) { drawn(std::move(r), serial); },
        [this](std::string why, bool no_columns, uint64_t s) { failed(why, no_columns, s); }, ahead_.get(),
        [this](std::shared_ptr<MapResult> r, uint64_t serial) { lines_drawn(std::move(r), serial); });
    arrow_worker_ = std::make_unique<ArrowWorker>(this, [this](std::shared_ptr<MapResult> r, auto made, CanvasPrep p) {
        if (!r->arrows_pending) return;
        if (made) r->arrows = *made;
        r->prep.arrows = p.arrows, r->prep.arrows_key = p.arrows_key;
        r->arrows_pending = false;
        arrows_late_++;
        if (r == shown_ && !grid_->shown() && !v3d_->shown()) show_arrows(*r);
    });
    preview_worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r, uint64_t serial) { preview_drawn(std::move(r), serial); },
        [](std::string, bool, uint64_t) {});        // (the full map's own making says what is wrong, if anything is)
    view_->canvas->on_hover = [this](int x, int y) { hover(x, y); };
    view_->canvas->on_click_at = [this](double x, double y) {
        if (grid_->shown()) return;                  // (its panels are not the map the outlines are of)
        const auto m = to_map_px(x, y);
        const bool in_void = voids_->click(m[0], m[1]);
        server_click(int(std::floor(x)), int(std::floor(y)), in_void);
    };
    view_->canvas->on_rect = [this](double x0, double y0, double x1, double y1) {
        if (grid_->shown()) {                        // the nested zoom: the next panel shows the square
            if (grid_->zoom_on()) grid_->zoom_drag(x0, y0, x1, y1);
            return;
        }
        dragged(x0, y0, x1, y1);
    };
    zoom_->changed = [this] {
        if (zoom_->shown()) carried_note_.clear();
        sync_controls();
        render();
        grid_->zoom_next();                          // a nested zoom's exact square waiting for the map's zoom
    };
    view_->under->on_go = [this] { void_centre(); };
    view_->under->on_close_up = [this] { void_close_up(); };
    view_->under->on_button = [this] {
        server_->press();
        if (need_ && server_->phase() == "starting") say_need();
    };
    voids_->picked = [this] { show_void(); };
    zoom_->wanting = [this](std::function<void()> again) {
        drop_answer();
        need_ = Need{current_, "", std::move(again), nullptr};
        say_need();
    };
    zoom_->run_changed = zoom_->changed_steps = grid_->run_changed = [this] { sync_line(); };
    zoom_->on_evaluate = [this] { evaluate(); };
    zoom_->fits = [this](const ZoomShot& z) {
        return current_ && hires_data().empty() && z.out->dim == current_->dim && same_box(*z.out, *current_) &&
               (current_->dim == 2 || z.region.axis == axis_->currentIndex());
    };
    zoom_->on_choice = [this] {
        if (need_ && need_->at.empty() && zoom_->kind() != "point") drop_answer();     // (it waited for the tessellation)
        if (picture() == Picture::nested) sync_controls();
        grid_->zoom_choice();
        sync_line();
    };
    view_->line->on_view = [this](Picture p) { show_picture(p); };
    view_->line->on_step = [this](int k) { go_step(k); };
    view_->line->widget("view_3d")->setToolTip(View3DPanel::tip());
    view_->line->on_cancel = [this] {
        if (zoom_->run()) zoom_->cancel();
        else grid_->zoom_cancel();
    };
    run_wait_ = new QTimer(this);
    run_wait_->setSingleShot(true);
    run_wait_->setInterval(300);
    connect(run_wait_, &QTimer::timeout, this, [this] {
        run_shown_ = true;
        sync_line();
    });
    server_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    server_->on_load_start = [this] { zoom_->drop_point_memo(); };
    server_->progressed = [this] {
        if (need_) say_need();
    };
    server_->started = [this] {
        carry_zoom(true);                 // a zoom window kept from another output: evaluated here now
        if (need_) meet_need();
    };
    server_->stopped = [this] {
        auto need = std::exchange(need_, std::nullopt);
        drop_answer();
        view_->under->fold();
        if (need) {                       // (its build was cancelled: the button again)
            need_ = std::move(need);
            say_need();
        }
        zoom_->load_ended();
        grid_->zoom_load_ended();
    };
    server_->files_changed = [this] {
        auto need = std::exchange(need_, std::nullopt);
        drop_answer();
        zoom_->cancel();
        zoom_->forget_values();
        zoom_->show(nullptr, "Another file was chosen: evaluate the zoom again");
        if (grid_->shown() && grid_->zoom_on()) grid_->refresh();
        v3d_->sync();                     // (a preset may need the initial conditions)
        v3d_->follow();
        if (need) {
            need_ = std::move(need);
            meet_need();
        }
    };
    server_->failed = [this](const std::string& why) {   // (a point zoom's own failure goes to its own line)
        auto need = std::exchange(need_, std::nullopt);
        drop_answer();
        need_ = std::move(need);
        view_->under->say(qs("⚠ " + why), need_ ? qs(server_->remedy(*need_->out).button) : QString());
        zoom_->load_ended();
        grid_->zoom_load_ended();
    };
    zoom_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    voids_->changed = [this] {
        voids_redraw();
        v3d_->voids_changed();
        if (grid_->shown()) grid_->refresh();        // each panel's own voids (a catalogue arrived, or another look)
    };
    v3d_->context = [this]() -> std::optional<Ctx3D> {
        if (!current_ || field_->count() == 0) return std::nullopt;
        Ctx3D c;
        c.out = current_;
        c.field = ss(field_->currentData().toString());
        c.component = component_name();
        c.gradient = gradient();
        c.cmap = ss(cmap_->currentData().toString());
        c.log = log_->isChecked();
        c.symmetric = current_->diverging(c.field, c.component);
        c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
        c.contours = contours_->isEnabled() && contours_->isChecked();
        c.contour_detail = detail_->value();
        c.scalar_dataset = current_->scalar_dataset();
        c.clip = clip_->value();
        c.smooth_mpc = smoothing();
        c.axis = current_->dim == 2 ? 2 : axis_->currentIndex();
        c.index = grid_index();
        c.fixed = fixed_range("").use(c.log);
        c.label = current_->field_label(c.field, current_->gradient_family(c.field, c.gradient));
        class_look(c, false);
        return c;
    };
    v3d_->voids = [this]() -> std::optional<VoidSource3D> {
        auto cat = voids_->shown_catalogue();
        if (!cat) return std::nullopt;
        VoidSource3D v;
        v.cat = cat;
        v.key = voids_->shown_key();
        v.rows = voids_->shown_rows();
        v.ellipsoids = voids_->ellipsoids();
        v.dashed = voids_->dashed();
        v.picked = voids_->picked_row();
        return v;
    };
    v3d_->want_voids = [this](bool on) { voids_->want(on); };
    v3d_->ics = [this](const ex::OutputSet& o) {
        return std::pair{server_->chosen(o).second, ex::ic_search_roots(data_root_ ? data_root_() : std::string())};
    };
    v3d_->pick_void = [this](int64_t row) { voids_->pick_row(row); };
    v3d_->void_text = [this](int64_t row, bool short_text) { return voids_->info(row, short_text); };
    v3d_->void_state = [this] { return voids_->state_text(); };
    voids_->noted = [this] { v3d_->voids_noted(); };
    v3d_->save_options = [this] { return save_options_; };
    v3d_->map_left = [this] {
        answer_at("3d");
        voids_->set_compared(false);                                   // (the 3D view and the grid draw the voids)
        fill_component();                                              // (3D shows the grid, never a hi-res slice's magnitude)
        take_look();
        show_fixed("");                                                // (the field itself, also beside a comparison)
        sync_controls();
        save_tips();
    };
    v3d_->map_back = [this] {
        fill_component();
        take_look();
        sync_controls();
        render();
    };
    v3d_->restyled = [this] {
        if (v3d_->shown()) sync_controls();
    };
    v3d_->opening = [this] {
        if (grid_->shown()) grid_->leave();
    };
    grid_->opening = [this] {
        if (!grid_->zoom_on()) take_grid_steps();
        if (v3d_->shown()) v3d_->show(false);
        show_fixed("");                                                // (the field itself, as in 3D)
    };
    v3d_->status = [this](const std::string& t) {
        if (status) status(t);
    };
    crit_->changed = [this] { voids_redraw(); };
    // item 4 (Luuk, 16 Dec): the voids and the critical points of the map shown found ahead once the view has settled
    overlays_ahead_ = new QTimer(this);
    overlays_ahead_->setSingleShot(true);
    overlays_ahead_->setInterval(2000);
    connect(overlays_ahead_, &QTimer::timeout, this, [this] { overlays_ahead(); });
    crit_->ahead_done = [this] { overlays_ahead_->start(500); };
    voids_->ahead_done = [this] { overlays_ahead_->start(500); };
    flow_->changed = [this] { voids_redraw(); };
    grid_->on_result = [this](std::shared_ptr<GridResult> r) { grid_shown(std::move(r)); };
    // each panel's own voids (explore_voids._panel_voids); the nested zoom's squares evaluated as the map's zoom is
    grid_->panel_voids = [this](std::shared_ptr<const ex::OutputSet> o) { return voids_->panel_set(std::move(o)); };
    zoom_->nested_held = [this] { return grid_->zoom_held(); };
    zoom_->nested_let_go = [this](double bytes) { grid_->zoom_let_go(bytes); };
    grid_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    grid_->rows_changed = [this] { sync_controls(); };
    grid_->on_shown = [this] {
        grid_follow_ = map_now();
        sync_controls();
    };
    grid_->on_leave = [this] {
        grid_follow_.reset();
        sync_controls();
        view_->canvas->set_panel_labels({});
        view_->canvas->set_links({}, {}, {});
        view_->canvas->set_contours({}, {});     // (else drawn once more for the canvas beside the bar)
        view_->colorbar->show();
        shown_.reset();                          // the map again, drawn anew (at the step it was)
        previewing_ = false;
        pic_key_.clear();
        render();
        if (std::exchange(carry_later_, false)) carry_zoom();
        sync_line();
    };
    voids_->density_state = [this](double sigma) -> std::optional<std::string> {
        if (!current_ || !current_->box) return std::nullopt;
        if (v3d_->volume()) return "not in a volume";
        // (the box holds hundredths of a Mpc)
        const bool near = !zoom_->shown() &&
                          std::fabs(smooth_->value() - sigma) <= std::max(0.05 * cell_mpc(*current_), 0.005) + 1e-9;
        if (near && ss(field_->currentData().toString()) == "density" && compare_->currentIndex() <= 0 && hires_data().empty() &&
            smooth3d_->isEnabled() && smooth3d_->isChecked())
            return std::nullopt;
        return ex::smooth3d_why(*current_, "density", gradient(), false, sigma / cell_mpc(*current_));
    };
    voids_->show_density = [this](double sigma) {
        if (zoom_->shown() && zoom_->step()) {   // (its values are not smoothed: its window, magnified)
            zoom_->add_step(std::array<double, 4>(zoom_->step()->at), nullptr);
            show_step();
        }
        compare_->setCurrentIndex(0);
        if (!hires_data().empty()) hires_->setCurrentIndex(0);
        thickness_->setValue(1);
        field_->setCurrentIndex(field_->findData("density"));
        smooth_->setValue(sigma);
        smooth_in_3d(true);
    };
    zoom_follow_ = new QTimer(this);
    zoom_follow_->setSingleShot(true);
    zoom_follow_->setInterval(300);
    connect(zoom_follow_, &QTimer::timeout, this, [this] { zoom_follow(); });
    lines_timer_ = new QTimer(this);
    lines_timer_->setSingleShot(true);
    connect(lines_timer_, &QTimer::timeout, this, [this] {
        if (lines_stale_) render();
    });
    range_timer_ = new QTimer(this);
    range_timer_->setSingleShot(true);
    connect(range_timer_, &QTimer::timeout, this, [this] {
        if (range_now() != range_asked_) render();
    });
    view_->canvas->on_double = [this] {
        if (picture() != Picture::map) view_->canvas->reset_view();
        else if (zoom_->at() > 0) go_step(zoom_->at() - 1);
    };
    view_->canvas->on_view_changed = [this] {
        view_moved();
        range_follow();
        if (contours_->isChecked()) lines_again();
    };
}

// ---- the map's whole grid in the background (explore.py FullLoadWorker, _maybe_load_full, _full_loaded): one load at
// a time; a load another map no longer wants stops first, then the latest starts
class FullLoader {
public:
    struct Job {
        ex::FullLoadPlan plan;
        std::shared_ptr<ex::LoadProgress> progress;
        bool preload = false;             // another grid of the output shown, loaded while nothing else loads
    };
    FullLoader(QObject* ctx, std::function<void()> changed) : ctx_(ctx), changed_(std::move(changed)) {}
    ~FullLoader() {
        shut_ = true;
        if (job_) job_->progress->cancel = true;
        if (next_) ex::end_loading(next_->plan);
        next_.reset();
        if (th_.joinable()) th_.join();
    }
    // a map is asked for: its plan (nullopt: nothing to load for it)
    void want(std::optional<ex::FullLoadPlan> plan) {
        if (shut_) return;
        if (job_ && plan && job_->plan.key == plan->key) {
            if (next_) {                  // (asked for again while another was to follow: that one is not)
                ex::end_loading(next_->plan);
                next_.reset();
            }
            job_->progress->cancel = false;
            job_->preload = false;        // (a preload is now the map's own load)
            job_->progress->background = false;
            return;                       // this grid is loading already
        }
        if (next_) {
            if (plan && next_->plan.key == plan->key) return;
            ex::end_loading(next_->plan); // a load that was to follow is not wanted any more
            next_.reset();
        }
        if (!plan) {
            if (job_ && !job_->preload) {
                if (job_->plan.feeds_derived) {   // (the velocity the derived fields read whole: on, as a preload)
                    job_->preload = true;
                    job_->progress->background = true;
                } else {
                    job_->progress->cancel = true;     // (a preload goes on)
                }
            }
            return;
        }
        Job j{std::move(*plan), std::make_shared<ex::LoadProgress>()};
        ex::begin_loading(j.plan, j.progress);    // from now on a z-plane of this grid waits for the load
        if (job_) {
            job_->progress->cancel = true;        // another map's: it stops, then this one starts (loaded)
            next_ = std::move(j);
            return;
        }
        start(std::move(j));
    }
    // a grid of the output shown loaded ahead while nothing else loads (a map's own load stops it, and it is tried
    // again once idle); never one that would push a kept grid out of the budget (the caller checks)
    void preload(ex::FullLoadPlan plan) {
        if (shut_ || job_ || next_) return;
        Job j{std::move(plan), std::make_shared<ex::LoadProgress>(), true};
        j.progress->background = true;            // (it pauses while a map waits for another load)
        ex::begin_loading(j.plan, j.progress);
        start(std::move(j));
    }
    // a job starts (its memory caps drop the cubes): a running preload stops, and every grid may be preloaded again
    // once the job ends (they were marked done for good, and Explore never preloaded the output again after a job)
    void forget_preloads() {
        if (job_ && job_->preload) job_->progress->cancel = true;
        preloaded_.clear();
    }
    // a preload of another output stops (the output shown changed)
    void stop_preload(const std::string& root) {
        if (job_ && job_->preload && job_->plan.output && job_->plan.output->root != root) job_->progress->cancel = true;
    }
    bool idle() const { return !job_ && !next_; }
    bool preloaded(const std::string& key) const { return preloaded_.count(key) > 0; }
    const Job* running() const { return job_ ? &*job_ : nullptr; }
    const Job* waiting() const { return next_ ? &*next_ : nullptr; }
    std::string last_error;

private:
    void start(Job j) {
        if (th_.joinable()) th_.join();
        job_ = std::move(j);
        changed_();
        const ex::FullLoadPlan plan = job_->plan;
        const auto prog = job_->progress;
        th_ = std::thread([this, plan, prog] {
            std::string err;
            if (const char* e = std::getenv("LAMINA_SLOW_FULL_LOAD"); e && *e)     // (tests: a load that takes a while)
                std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(e)));
            try {
                ex::load_full(plan, *prog);
            } catch (const ex::LoadCancelled&) {
            } catch (const std::exception& e) {         // a vanished disk: the planes read stay
                err = e.what();
            }
            QMetaObject::invokeMethod(ctx_, [this, err] { loaded(err); }, Qt::QueuedConnection);
        });
    }
    void loaded(const std::string& err) {
        if (th_.joinable()) th_.join();
        if (job_ && job_->preload) {
            if (!job_->progress->cancel) preloaded_.insert(job_->plan.key);     // (done or failed: not again)
        } else {
            last_error = err;
        }
        job_.reset();
        std::optional<Job> nxt = std::move(next_);
        next_.reset();
        if (nxt && !shut_) {
            start(std::move(*nxt));
            return;
        }
        if (nxt) ex::end_loading(nxt->plan);
        changed_();
    }
    QObject* ctx_;
    std::function<void()> changed_;
    std::optional<Job> job_, next_;
    std::thread th_;
    bool shut_ = false;
    std::set<std::string> preloaded_;
};

ExploreControls::~ExploreControls() {
    loader_.reset();                      // (first: a z-plane read may wait for its load)
    arrow_worker_.reset();
    worker_.reset();
}

// the whole-cube colour ranges a map of 'q' is likely to want next, found in the background: every velocity
// derivative's (with the field's own colours: its first component, log and symmetry; the first's pass finds the plane
// shown too) and the field's at the smoothing a step either side. LAMINA_NO_RANGE_AHEAD=1: none
void ExploreControls::ranges_ahead(const MapRequest& q, bool provisional) {
    if (!q.out || q.range_mode != "cube" || q.zoom || q.other || !q.hires.empty() || q.fixed ||
        q.preview || q.preview_of || std::getenv("LAMINA_NO_RANGE_AHEAD"))
        return;
    const ex::OutputSet& o = *q.out;
    if (o.dim != 3) return;
    if (!range_ahead_) range_ahead_ = std::make_unique<RangeAhead>();
    auto sigma_of = [&](double mpc) { return o.smooth_cells(mpc); };
    std::vector<RangeAhead::Job> jobs;
    if (provisional) {        // the map shown in colours for now: its range on a thread of its own (not behind those)
        if (!range_now_) range_now_ = std::make_unique<RangeAhead>();
        RangeAhead::Job j{q, sigma_of(q.smooth_mpc), true};
        j.urgent = true;
        j.done = [this, key = range_key(q)](bool ok) {
            QMetaObject::invokeMethod(this, [this, ok, key] {
                // (another map's range not found: this one's is still coming)
                if (ok || !shown_ || range_key(shown_->req) == key) provisional_found(ok);
            }, Qt::QueuedConnection);
        };
        std::vector<RangeAhead::Job> now;
        now.push_back(std::move(j));
        range_now_->want(std::move(now));
    }
    // (a slab map's others once its own is found: they share its planes; none of a map smoothed in 3D, a cube each)
    const bool slab = q.thickness > 1, cube3 = smoothed_cube(q);
    if (!cube3 && !(slab && provisional)) {           // the smoothing a step either side
        const double step = smooth_->singleStep() * (o.box ? 1.0 : cell_mpc(o));
        for (double mpc : {q.smooth_mpc + step, q.smooth_mpc - step}) {
            if (mpc < -1e-12 || mpc > smooth_->maximum() * (o.box ? 1.0 : cell_mpc(o)) + 1e-9) continue;
            MapRequest v = q;
            v.smooth_mpc = std::max(0.0, mpc);
            jobs.push_back({v, sigma_of(v.smooth_mpc), false});
        }
    }
    bool first = true;
    if (!cube3 && !slab && o.box && o.file("velocity"))
        for (const auto& name : o.field_names()) {
            if (name == q.field) continue;
            const std::string grad = o.is_ps() && ex::is_gradient_field(name)
                                         ? ss(ps_gradient_->currentData().toString())     // (gradient() for it)
                                         : std::string("stored");
            if (!o.computes_mean_field(name, grad)) continue;
            const auto comps = ex::components(name, o.ncomp(name), o.dim);
            MapRequest v = q;
            v.field = name, v.vectors = false;
            v.gradient = grad;
            v.component = comps.empty() ? std::string() : comps.front();
            v.symmetric = o.diverging(name, v.component);
            const Look l = look_kept(o, name, v.component);
            v.cmap = l.cmap, v.log = l.log, v.clip = l.clip;
            jobs.push_back({v, sigma_of(v.smooth_mpc), first && !o.computes_mean_field(q.field, q.gradient)});
            first = false;
        }
    range_ahead_->want(std::move(jobs));
}

// the overlays not ticked found ahead for the map shown, one search at a time, the critical points first (the
// quicker search: the Mac's 5 s against the 1024^3 voids' 66 s, so the first tick is ready soonest; each search's end
// comes back here for the next): only while the view has settled, no map is coming and no grid loads. The searches
// themselves wait for no DTFE run and enough free memory (VoidsPanel::ahead, CritPanel::ahead)
void ExploreControls::overlays_ahead() {
    if (!shown_ || drawn_serial_ != serial_ || provisional_ || render_pending_ || lines_stale_ || previewing_ || grid_->shown() ||
        v3d_->shown() || (loader_ && !loader_->idle()))
        return;
    if (voids_->running() || crit_->running()) return;
    if (!crit_->ahead()) voids_->ahead();
}

// the whole cube's range of the map shown in its own colours for now (provisional) found: the map drawn again in it
// (nothing newer asked for: that one takes the range itself); not found: the map keeps its own colours
void ExploreControls::provisional_found(bool ok) {
    if (!provisional_ || !shown_ || !shown_->provisional) return;
    if (!ok) {
        provisional_ = false;
        return;
    }
    if (!kept_cube_range(shown_->req)) return;     // (another map's range: this one's is still coming)
    if (drawn_serial_ == serial_ && !render_pending_ && !lines_stale_) render();
}

// the output's other grids loaded ahead, one at a time while nothing else loads, in its fields' order: each only while
// it fits the room left in the cube budget (a preload never pushes a kept grid out); LAMINA_NO_PRELOAD=1: none
void ExploreControls::preload_next() {
    if (!loader_ || !current_ || current_->dim != 3) return;
    loader_->stop_preload(current_->root);
    if (!loader_->idle() || std::getenv("LAMINA_NO_PRELOAD")) return;
    const int64_t n = current_->n;
    for (const auto& f : current_->files) {
        std::optional<ex::FullLoadPlan> plan;
        try {
            const auto comps = ex::components(f.name, current_->ncomp(f.name), current_->dim);
            plan = ex::full_load_plan(current_, f.name, comps.empty() ? std::string("norm") : comps.front());
        } catch (const std::exception&) {
            plan.reset();
        }
        if (!plan || loader_->preloaded(plan->key)) continue;
        // a slow disk (a USB disk such as the T7): only the velocity grid the derived fields read whole; the others are
        // read when a map asks (the Mac's T7: ~34 GB, ~40 s of reads ahead otherwise, in the way of the maps' own)
        if (plan->slow_disk && !plan->feeds_derived) continue;
        const int64_t keeps = plan->kind == "cube" ? plan->bytes : n * n * n * 4;
        if (keeps > ex::cube_room()) continue;
        loader_->preload(std::move(*plan));
        return;
    }
}

void ExploreControls::maybe_load_full(const MapRequest& q) {
    std::optional<ex::FullLoadPlan> plan;
    if (q.hires.empty() && !q.other && q.out) {
        try {
            plan = ex::full_load_plan(q.out, q.field, q.component, q.gradient);
            if (plan && q.vectors && plan->kind == "component") plan.reset();       // (it takes two of them)
        } catch (const std::exception&) {
            plan.reset();
        }
    }
    loader_->want(std::move(plan));
}

void ExploreControls::load_note() {
    const FullLoader::Job* job = loader_ ? loader_->running() : nullptr;
    if (!job) {
        load_note_->setText("");
        load_note_->setVisible(false);
        return;
    }
    const int64_t done = job->progress->done.load(), total = job->progress->total.load();
    const int64_t all = total > 0 ? total : std::max<int64_t>(1, job->plan.bytes);
    const int axis = axis_->currentIndex();
    std::string other;
    for (int i = 0; i < 3; i++)
        if (i != axis) other += std::string(other.empty() ? "" : " and ") + "xyz"[i];
    char b[160];
    const int pct = int(std::min<int64_t>(100, 100 * done / all));
    if (job->preload) std::snprintf(b, sizeof b, "%s loading ahead: %d%%", job->plan.label.c_str(), pct);
    else if (job->plan.for_derived) std::snprintf(b, sizeof b, "velocity grid loading: %d%%", pct);
    else std::snprintf(b, sizeof b, "%s planes loading: %d%%", other.c_str(), pct);
    load_note_->setText(b);
    load_note_->setVisible(true);
}

json::object ExploreControls::ahead_stats() const { return ahead_->stats(); }

namespace {
void give_back() {
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);    // (macOS keeps freed large blocks as the app's until the system asks)
#endif
}
}  // namespace

int64_t ExploreControls::job_started(bool heavy) {
    // the caps first: a reader or 3D worker that finishes in between stores nothing uncapped
    ex::vol::cap_volumes(true);
    g_range_planes.cap(true);
    cap_grid_memo(true);
    int64_t freed = ex::cap_cubes(true);            // (drops every cube, the GPU's kept grids too)
    freed += ex::vol::drop_volumes() + ex::presets::drop();
    freed += ex::flow::drop_flow_grids();
    freed += g_range_planes.clear() + drop_grid_memo();
    if (ahead_) ahead_->clear();
    if (heavy && voids_) voids_->stop_search();
    if (heavy && crit_) crit_->stop_ahead();
    if (heavy) freed += let_go_zooms(false);
    if (loader_) loader_->forget_preloads();
    give_back();
    return freed;
}

int64_t ExploreControls::let_go_zooms(bool levels) {
    const double all = std::numeric_limits<double>::infinity();
    return int64_t(zoom_->let_go(all, levels ? 1 : SIZE_MAX) + grid_->zoom_let_go(all));
}

void ExploreControls::job_ended() {
    for (const std::string& root : copies_queued_) slow_outputs_.erase(root);      // (made now, or found slow again)
    copies_sync();
    ex::cap_cubes(false);
    ex::vol::cap_volumes(false);
    g_range_planes.cap(false);
    cap_grid_memo(false);
    // the output's grids loaded ahead again, now that they fit (nothing else would start it before the next map)
    QTimer::singleShot(0, this, [this] {
        if (loader_ && loader_->idle()) preload_next();
    });
}

int64_t ExploreControls::memory_pressure(bool critical) {
    int64_t freed = ex::flow::drop_flow_grids() + ex::vol::drop_volumes() + ex::presets::drop() + g_range_planes.clear() +
                    drop_grid_memo() + let_go_zooms(critical);
    if (critical) {
        freed += ex::drop_cubes();
        if (ahead_) ahead_->clear();
    } else {
        freed += ex::trim_cubes();
    }
    give_back();
    return freed;
}

namespace {
// a slice's place in Mpc: its arrows and keys go from cell to cell
class PlaceBox : public QDoubleSpinBox {
public:
    explicit PlaceBox(QSpinBox* cells) : cells_(cells) {
        setSuffix(" Mpc");
        setKeyboardTracking(false);
    }
    void stepBy(int steps) override {
        interpretText();                  // (from what is typed)
        cells_->stepBy(steps);
    }

protected:
    StepEnabled stepEnabled() const override {
        return StepEnabled(cells_->value() > cells_->minimum() ? StepDownEnabled : StepNone) |
               StepEnabled(cells_->value() < cells_->maximum() ? StepUpEnabled : StepNone);
    }

private:
    QSpinBox* cells_;
};
}  // namespace

std::shared_ptr<ex::OutputSet> ExploreControls::current_output() const { return current_; }

double ExploreControls::cell_mpc(const ex::OutputSet& o) const { return o.cell(0); }

double ExploreControls::smoothing() const { return current_->equal_sides() ? smooth_->value() : 0.0; }

std::string ExploreControls::gradient() const {
    return ps_gradient_->isEnabled() ? ss(ps_gradient_->currentData().toString()) : std::string("stored");
}

void ExploreControls::build() {
    auto* col = new QVBoxLayout(this);
    col->setContentsMargins(0, 0, 0, 0);
    // ---- Output
    auto* og = new QGroupBox("Output");
    auto* of = new FormLayout(og);
    sim_ = new QComboBox;
    sim_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    sim_->setMinimumContentsLength(16);
    auto* refresh = new QToolButton;
    refresh->setText(QString::fromUtf8("↻"));
    refresh->setToolTip("Refresh");
    connect(refresh, &QToolButton::clicked, this, [this] { refresh_outputs(); });
    auto* open = new QToolButton;                 // (explore.py's '…': any output's grid file; here a folder too)
    open->setObjectName("open_output");
    open->setText(QString::fromUtf8("…"));
    open->setToolTip("Open an output that is not listed");
    open->setPopupMode(QToolButton::InstantPopup);
    auto* om = new QMenu(open);
    connect(om->addAction(QString::fromUtf8("Open grid file…")), &QAction::triggered, this, [this] { open_dialog(false); });
    connect(om->addAction(QString::fromUtf8("Open folder…")), &QAction::triggered, this, [this] { open_dialog(true); });
    open->setMenu(om);
    auto* srow = new QHBoxLayout;
    srow->addWidget(sim_, 1);
    srow->addWidget(refresh);
    srow->addWidget(open);
    of->addRow("Simulation", srow);
    snap_ = new QComboBox;
    snap_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    snap_->setMinimumContentsLength(16);
    of->addRow("Redshift", snap_);
    prefix_ = new QComboBox;
    of->addRow("Output", prefix_);
    of->setRowVisible(prefix_, false);
    info_ = new QLabel;
    info_->setWordWrap(true);
    info_->setStyleSheet("color: gray");
    auto* all = new QPushButton(QString::fromUtf8("All runs…"));
    all->setObjectName("all_runs");
    connect(all, &QPushButton::clicked, this, [this] {
        if (on_all_runs) on_all_runs();
    });
    auto* irow = new QHBoxLayout;
    irow->addWidget(info_, 1);
    irow->addWidget(all, 0, Qt::AlignTop);
    of->addRow("", irow);
    col->addWidget(og);
    connect(sim_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (!building_) rebuild_snaps();
    });
    connect(snap_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (!building_) rebuild_prefixes();
    });
    connect(prefix_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (building_) return;
        const std::string root = ss(prefix_->currentData().toString());
        for (const auto& [t, o] : outputs_)
            if (o->root == root) {
                pref_prefix_ = o->prefix;
                show_output(o);
            }
    });
    // ---- Map
    auto* mg = new QGroupBox("Field and slice");
    auto* mf = new FormLayout(mg);
    field_ = new QComboBox;
    mf->addRow("Field", field_);
    component_ = new QComboBox;
    auto* crow = new QHBoxLayout;
    crow->addWidget(component_, 1);
    mf->addRow("Component", crow);
    slice_form_ = mf, component_row_ = crow;
    hires_ = new QComboBox;
    hires_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    hires_->setMinimumContentsLength(12);
    hires_mean_ = new WrapRadio("mean of the slab");
    hires_central_ = new WrapRadio("central plane");
    hires_mean_->setChecked(true);
    auto* hrow = new QVBoxLayout;
    hrow->addWidget(hires_);
    auto* choice = new WrapRow;
    hrow->addLayout(choice);
    auto* slab = new QButtonGroup(this);
    for (QRadioButton* b : {hires_mean_, hires_central_}) slab->addButton(b), choice->addWidget(b);
    hires_label_ = new QLabel("Hi-res slice");
    mf->addRow(hires_label_, hrow);
    hires_label_->setVisible(false);
    for (QWidget* w : {static_cast<QWidget*>(hires_), static_cast<QWidget*>(hires_mean_), static_cast<QWidget*>(hires_central_)})
        w->setVisible(false);
    columns_btn_ = new QPushButton("Make column copy");
    columns_btn_->setToolTip("Queues a copy that makes cuts across the slices fast");
    columns_btn_->setVisible(false);
    connect(columns_btn_, &QPushButton::clicked, this, [this] {
        if (columns_for_.empty() || !queue_job) return;
        queue_job("columns", json::object{{"path", columns_for_}, {"fields", json::array{}}});
        columns_btn_->setText("Column copy queued");
        columns_btn_->setEnabled(false);
    });
    copies_btn_ = new QPushButton("Make fast-read copies");
    copies_btn_->setVisible(false);
    connect(copies_btn_, &QPushButton::clicked, this, [this] {
        if (!current_ || !queue_job || !copies_queued_.insert(current_->root).second) return;
        const ex::OutputSet& o = *current_;
        std::string title = o.sim.empty() ? o.prefix : o.sim;
        if (o.snap) {
            char b[24];
            std::snprintf(b, sizeof b, " %03lld", static_cast<long long>(*o.snap));
            title += b;
        }
        if (!o.sim.empty()) title += " (" + o.prefix + ")";
        queue_job("copies", json::object{{"root", o.root}, {"title", title}});
        copies_sync();
    });
    connect(hires_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (building_) return;
        drop_kept_zoom();                        // another picture
        zoom_->clear_steps();
        zoom_->show(nullptr);
        view_->canvas->reset_view();
        hires_sync();
        fill_component();
        component_changed();
    });
    connect(hires_central_, &QRadioButton::toggled, this, [this] { render(); });
    axis_ = new QComboBox;
    for (const char* a : {"x (normal)", "y (normal)", "z (normal)"}) axis_->addItem(a);
    index_ = new QSpinBox;
    position_ = new PlaceBox(index_);
    auto* arow = new WrapRow;
    arow->addWidget(axis_, 1);
    arow->addWidget(position_);
    arow->join();
    arow->addWidget(index_);
    mf->addRow("Slice", arow);
    slider_ = new QSlider(Qt::Horizontal);
    mf->addRow("", slider_);
    load_note_ = new QLabel;
    load_note_->setStyleSheet("color: gray; font-size: 10px");
    load_note_->setVisible(false);
    auto* load_tick = new QTimer(this);
    load_tick->setInterval(500);
    connect(load_tick, &QTimer::timeout, this, [this] { load_note(); });
    loader_ = std::make_unique<FullLoader>(this, [this, load_tick] {
        load_note();
        if (loader_ && loader_->running()) load_tick->start();
        else load_tick->stop();
        if (loader_ && loader_->idle())   // (after the call: preload_next starts a load, which calls back)
            QTimer::singleShot(0, this, [this] {
                preload_next();
                // nothing more to load: the overlays' search ahead, which waited for the loads, may go now (its
                // timer ran out during them and nothing else would start it again)
                if (overlays_ahead_ && loader_ && loader_->idle() && !overlays_ahead_->isActive())
                    overlays_ahead_->start(2000);
            });
    });
    mf->addRow("", columns_btn_);
    mf->addRow("", copies_btn_);
    thickness_ = new QSpinBox;
    thickness_->setRange(1, 256);
    thickness_->setSuffix(" cells");
    thickness_->setMinimumWidth(thickness_->sizeHint().width());
    thickness_->setSuffix(" cell");
    thickness_->setToolTip("Mean along the axis; velocity, temperature and metallicity by mass");
    slab_note_ = new QLabel;
    slab_note_->setStyleSheet("color: gray");
    auto* trow = new WrapRow;
    trow->addWidget(thickness_);
    trow->addWidget(slab_note_, 1);
    trow->addWidget(load_note_);
    mf->addRow("Thickness", trow);
    // one dialog for every save: presets, title, axes, units, colour bar, overlays, margins, full resolution, format;
    // remembered between sessions
    save_btn_ = new QPushButton("Save image…");
    save_opts_btn_ = new QPushButton("Save options…");
    connect(save_btn_, &QPushButton::clicked, this, [this] { save_image(); });
    connect(save_opts_btn_, &QPushButton::clicked, this, [this] { open_save_options(); });
    auto* save_row = new WrapRow;
    save_row->addWidget(save_btn_);
    save_row->addWidget(save_opts_btn_);
    mf->addRow("", save_row);
    col->addWidget(mg);
    connect(field_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (!building_) field_changed();
    });
    connect(component_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (building_) return;
        const std::string name = ss(field_->currentData().toString());
        const QString picked = component_->currentData().toString();
        component_kept_.clear();
        if (picked == "norm") lengths_picked_.insert(name);
        else if (picked == ex::kVectors) lengths_picked_.erase(name);
        component_changed();
    });
    connect(axis_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int a) {
        if (building_ || !current_) return;
        keep_axis_ = a;
        drop_kept_zoom();                 // (the zooms go with the old slice)
        carry_view_.reset();
        zoom_->clear_steps();
        grid_steps_.clear(), grid_at_ = 0;
        sync_line();
        if (ex::is_stack(hires_data())) stack_controls(hires_data());     // the stack's cells along the new axis
        sync_controls();                  // (the place in Mpc; the cells of a box with unequal sides)
        render();
    });
    connect(index_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int i) {
        slider_->blockSignals(true);
        slider_->setValue(i);
        slider_->blockSignals(false);
        if (!stack_shown_.empty()) {
            try {
                keep_frac_ = ex::stack_fraction(stack_shown_, i, stack_axis_);
            } catch (const std::exception&) {
            }
        } else if (current_ && current_->n > 0) {
            keep_frac_ = (i + 0.5) / double(current_->n);
        }
        place_sync();
        if (!building_) slice_moved();
    });
    connect(slider_, &QSlider::valueChanged, this, [this](int i) { index_->setValue(i); });
    connect(position_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double at) {
        if (!current_ || !current_->box) return;
        const int a = axis_->currentIndex();
        index_->setValue(int(!stack_shown_.empty() ? ex::stack_index_at(stack_shown_, at, a)
                                                   : int64_t(std::floor((at - current_->lo()[size_t(a)]) / current_->cell(a)))));
        place_sync();                     // (as typed until now)
    });
    connect(thickness_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int cells) {
        thickness_->setSuffix(cells == 1 ? " cell" : " cells");
        slab_mpc_.reset();
        if (cells > 1 && current_ && current_->box) slab_mpc_ = cells * current_->cell(axis_->currentIndex(), slab_grid_shown());
        sync_controls();
        slice_moved();
    });
    // ---- the tabs
    pages_ = new QTabWidget;
    auto* disp = new QWidget;
    auto* df = new FormLayout(disp);
    map_form_ = df;
    cmap_ = new QComboBox;
    for (const auto& c : ex::cmap_names()) cmap_->addItem(qs(c), qs(c));
    log_ = new QCheckBox(QString::fromUtf8("log₁₀"));
    auto* cm = new QHBoxLayout;
    cm->addWidget(cmap_);
    cm->addWidget(log_);
    df->addRow("Colours", cm);
    range_mode_ = new QComboBox;
    range_mode_->addItem("whole cube", "cube");
    range_mode_->addItem("this slice", "slice");
    range_mode_->addItem("this zoom", "zoom");
    range_mode_->addItem("fixed", "fixed");
    clip_ = new QDoubleSpinBox;
    clip_->setRange(0.0, 20.0);
    clip_->setDecimals(1);
    clip_->setSingleStep(0.5);
    clip_->setValue(0.0);
    clip_->setSuffix(" % clipped each end");
    vmin_ = new QLineEdit;
    vmin_->setPlaceholderText("min");
    vmax_ = new QLineEdit;
    vmax_->setPlaceholderText("max");
    for (auto* e : {vmin_, vmax_}) e->setMaximumWidth(90);
    take_range_ = new QToolButton;
    take_range_->setText("This map's");
    auto* rg = new WrapRow;
    rg->addWidget(range_mode_, 1);
    rg->addWidget(clip_);
    rg->addWidget(vmin_);
    rg->join();
    rg->addWidget(vmax_);
    rg->addWidget(take_range_);
    df->addRow("Range", rg);
    for (QWidget* w : {static_cast<QWidget*>(vmin_), static_cast<QWidget*>(vmax_), static_cast<QWidget*>(take_range_)})
        w->setVisible(false);
    smooth_ = new QDoubleSpinBox;
    smooth_->setRange(0.0, 100.0);
    smooth_->setDecimals(2);
    smooth_->setSingleStep(0.25);
    smooth_->setSuffix(" Mpc");
    smooth_->setToolTip("Gaussian σ");
    smooth2d_ = new WrapRadio("in 2D");
    smooth3d_ = new WrapRadio("in 3D");
    smooth2d_->setChecked(true);
    smooth_note_ = new QLabel;
    smooth_note_->setStyleSheet("color: gray");
    auto* sm = new WrapRow;
    sm->addWidget(smooth_);
    auto* smoothed = new QButtonGroup(this);
    for (QRadioButton* b : {smooth2d_, smooth3d_}) smoothed->addButton(b), sm->addWidget(b);
    sm->addWidget(smooth_note_, 1);
    df->addRow("Smoothing", sm);
    ps_gradient_ = new QComboBox;
    ps_gradient_->addItem(QString::fromUtf8("mean field ∇⟨v⟩"), "mean-field");
    ps_gradient_->addItem(QString::fromUtf8("stream average ⟨∇v⟩"), "stored");
    df->addRow("PS derivatives", ps_gradient_);
    pages_->addTab(disp, "Display");
    auto* ov = new QWidget;
    auto* ovf = new FormLayout(ov);
    contours_ = new QCheckBox("Contours");
    detail_ = new QSlider(Qt::Horizontal);
    detail_->setRange(ct::kDetailMin, ct::kDetailMax);
    detail_->setValue(ct::kDetail);
    contour_count_ = new QLabel;
    contour_count_->setStyleSheet("color: gray");
    auto* lrow = new QHBoxLayout;
    for (QWidget* w : {static_cast<QWidget*>(new QLabel("fewer")), static_cast<QWidget*>(detail_),
                       static_cast<QWidget*>(new QLabel("more")), static_cast<QWidget*>(contour_count_)}) {
        lrow->addWidget(w, w == detail_ ? 1 : 0);
        detail_row_.push_back(w);
    }
    ovf->addRow(contours_, lrow);
    voids_ = new VoidsPanel(ovf, this, jobs::places().repo + "/lamina", jobs::void_cache_dir());
    crit_ = new CritPanel(ovf, this, jobs::places().repo + "/lamina", jobs::lamina_cache_dir());
    flow_ = new FlowPanel(ovf, this);
    vectors_ = new WrapCheck("Arrows");
    vectors_->setToolTip("Of the vector field shown, otherwise of the velocity");
    ovf->addRow(vectors_);
    connect(vectors_, &QCheckBox::toggled, this, [this] { render(); });
    pages_->addTab(ov, "Overlays");
    auto* cp = new QWidget;
    auto* cpf = new FormLayout(cp);
    compare_form_ = cpf;
    compare_ = new QComboBox;
    compare_mode_ = new QComboBox;
    compare_mode_->addItem(QString::fromUtf8("A − B"), "diff");
    compare_mode_->addItem(QString::fromUtf8("log₁₀ A/B"), "ratio");
    cpf->addRow("Compare with", compare_);
    cpf->addRow("Shown as", compare_mode_);
    auto* gbox = new QGroupBox("Figure grid");
    auto* gv = new QVBoxLayout(gbox);
    grid_ = new GridPanel(gv, this, [this] { return grid_context(); });
    cpf->addRow(gbox);
    pages_->addTab(cp, "Compare");
    auto* zp = new QWidget;
    auto* zv = new QVBoxLayout(zp);
    zoom_ = new ZoomPanel(zv, this);
    server_ = new ServerPanel(zv, this, jobs::places().repo, data_root_);
    zoom_->set_server(server_);
    grid_->zoom = zoom_, grid_->server = server_;
    grid_->build_zoom();
    zv->addStretch(1);
    pages_->addTab(zp, "Zoom");
    auto* tp = new QWidget;
    auto* tv = new QVBoxLayout(tp);
    v3d_ = new View3DPanel(tv, view_, this);
    tv->addStretch(1);
    pages_->addTab(tp, "3D");
    // (the pages by name: what the session remembers)
    disp->setObjectName("display"), ov->setObjectName("overlays"), cp->setObjectName("compare"), zp->setObjectName("zoom"), tp->setObjectName("3d");
    col->addWidget(pages_);
    col->addStretch(1);
    for (auto* c : {ps_gradient_, compare_})      // (first: what is greyed decides the map)
        connect(c, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { sync_controls(); });
    for (auto* c : {cmap_, ps_gradient_, compare_, compare_mode_})
        connect(c, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
            if (!building_) render();
        });
    connect(contours_, &QCheckBox::toggled, this, [this] { sync_controls(); });
    connect(smooth3d_, &QRadioButton::toggled, this, [this](bool on) { smooth_in_3d(on); });
    for (auto* b : {log_, contours_}) connect(b, &QCheckBox::toggled, this, [this] { render(); });
    connect(clip_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { render(); });
    connect(smooth_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        sync_controls();
        render();
    });
    connect(detail_, &QSlider::valueChanged, this, [this] {
        if (contours_->isChecked()) lines_again();
        else schedule_render(60);
    });
    for (auto* e : {vmin_, vmax_})
        connect(e, &QLineEdit::editingFinished, this, [this] {
            if (range_fixed()) render();
        });
    connect(range_mode_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        const std::string to = ss(range_mode_->currentData().toString());
        const bool zoomed = map_zoomed();
        if (to == "zoom") zoom_range_ = true, fixed_zoom_ = fixed_on_;
        else if (to == "fixed") fixed_on_ = true, fixed_zoom_ = false, range_first();
        else auto_range_ = to, fixed_on_ = false, zoom_range_ = zoom_range_ && !zoomed;    // (the next zoom takes it again)
        range_timer_->stop();
        range_boxes();
        if (!building_) render();
    });
    connect(take_range_, &QToolButton::clicked, this, [this] {
        if (!shown_ || v3d_->shown() || grid_->shown()) return;
        const bool lg = shown_->log_scale;
        const auto view = view_->canvas->view();
        const auto r = !shown_->req.fixed && !view_->canvas->view_zoomed() ? std::pair(shown_->lo, shown_->hi)
                       : shown_->vectors ? speed_range(*shown_->vectors, vector_view(*shown_, view), lg, clip_->value())
                                         : part_range(shown_->plane, view, lg, clip_->value(), shown_->sym);      // (of what is on screen)
        range_from(r.first, r.second, lg);
        range_mode_->setCurrentIndex(range_mode_->findData("fixed"));
        render();
    });
}

bool ExploreControls::refresh_if_vanished() {
    // (the outputs opened by hand too: a rescan reads them from their files again, and drops one that has gone)
    for (const auto& [t, o] : outputs_) {
        if (!o || o->files.empty()) continue;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(o->files.front().path, ec)) {
            refresh_outputs();
            return true;
        }
    }
    return false;
}

void ExploreControls::list_outputs(double since, bool headers_read) {
    if (!current_) {
        if (isVisible()) refresh_outputs();
        return;
    }
    const std::string root = data_root_ ? data_root_() : "";
    const auto dirs = custom_dirs_ ? custom_dirs_() : std::vector<std::string>{};
    QPointer<ExploreControls> self(this);
    std::thread([self, root, dirs, since, headers_read, gen = ++listing_] {
        OutputList found;
        std::set<std::string> made;         // the job's folders, when a header in them has not been read yet
        bool missed = false;
        try {
            const RememberedOnly known;
            found = ex::find_outputs(root, dirs);
            missed = known.missed();
            if (missed && !headers_read)
                for (const auto& [_, o] : found)
                    if (ex::output_date(*o) >= since) made.insert(o->dir);
        } catch (const std::exception&) {
            missed = true;
        }
        QMetaObject::invokeMethod(
            qApp,
            [self, root, dirs, since, gen, missed, made = std::move(made), found = std::move(found)]() mutable {
                if (!self || gen != self->listing_) return;
                if (!made.empty()) {                 // (HDF5 is this thread's; the folders are searched again on the other)
                    for (const auto& d : made) ex::remember_headers(d);
                    return self->list_outputs(since, true);
                }
                self->listed_ = gen;
                try {
                    if (missed) found = ex::find_outputs(root, dirs);        // (another header, or none could be read)
                } catch (const std::exception&) {
                    return;
                }
                if (self->current_) self->take_list(std::move(found), since);
            },
            Qt::QueuedConnection);
    }).detach();
}

void ExploreControls::take_list(OutputList found, double since) {
    const std::string root = current_->root;
    outputs_ = std::move(found);
    list_opened();
    const auto it = std::find_if(outputs_.begin(), outputs_.end(), [&](const auto& p) { return p.second->root == root; });
    if (it == outputs_.end()) return refresh_outputs();
    const auto shown = it->second;
    const bool rewritten = shown->n != current_->n || shown->files.size() != current_->files.size() || ex::output_date(*shown) >= since;
    if (!rewritten) it->second = current_;
    std::set<std::string> beside{ss(compare_->currentData().toString())};       // the other outputs on screen
    if (grid_->shown())
        for (const auto& r : grid_->rows()) beside.insert(std::string(r.at("root").as_string()));
    const bool other = std::any_of(outputs_.begin(), outputs_.end(), [&](const auto& p) {
        return p.second->root != root && beside.count(p.second->root) && ex::output_date(*p.second) >= since;
    });
    menus_only_ = true;
    rebuild_sims();
    pref_root_ = root;
    rebuild_snaps();
    pref_root_.clear();
    menus_only_ = false;
    grid_->sync_rows();
    fill_compare();
    ex::flow::Outputs all;
    for (const auto& [_, b] : outputs_) all.push_back(b);
    flow_->set_output(current_, all);
    // (an output that was made again: its new values, at the same place, in the view that is on)
    if (rewritten) show_output(shown);
    else if (other) render();
}

void ExploreControls::refresh_outputs(const std::string& select) {
    listed_ = ++listing_;                    // (a search still going is older than this one)
    json::object before = state();
    const json::value* root = before.if_contains("root");
    const std::string was = root && root->is_string() ? std::string(root->as_string()) : std::string();
    const std::string keep = !select.empty() ? select : was;
    const bool back = !current_ && !was.empty();     // (its disk was away)
    if (back) remember_opened(before);
    try {
        outputs_ = ex::find_outputs(data_root_ ? data_root_() : "", custom_dirs_ ? custom_dirs_() : std::vector<std::string>{});
    } catch (const std::exception& e) {
        outputs_.clear();
        if (status) status(std::string("Outputs not listed: ") + e.what());
    }
    list_opened();
    // (the figure grid stays while the map's output is there; else the map, or the empty state)
    const bool there = std::any_of(outputs_.begin(), outputs_.end(), [&](const auto& p) { return p.second->root == was; });
    if (grid_->shown() && (!there || keep != was)) grid_->leave();
    rebuild_sims();
    grid_->sync_rows();
    if (outputs_.empty()) {
        rebuild_snaps();
        if (v3d_->shown()) v3d_->show(false);
        drawn_serial_ = ++serial_;               // (a map still being made is not shown)
        provisional_ = previewing_ = false;
        view_->busy->hide();
        view_->readout->setText(" ");
        shown_.reset();
        current_.reset();
        unshown_ = std::move(before);
        info_->clear();
        view_->title->setText("<b>Explore</b>");
        view_->canvas->clear("No grids yet: run a Grids job, or the demo in Settings");
        view_->colorbar->clear();
        zoom_->clear_steps();
        zoom_->show(nullptr);
        sync_line();
        return;
    }
    unshown_.clear();
    if (keep.empty() || !select_root(keep)) rebuild_snaps();      // (the simulation shown last, else the first)
    if (back && current_ && current_->root == was) restore_state(before);
}

void ExploreControls::list_opened() {
    // the outputs opened by hand stay listed (explore.refresh_outputs), read again from their files: one listed by the
    // search now is shown where it is found, one whose grids have gone is dropped (and no longer remembered)
    for (auto it = opened_.begin(); it != opened_.end();) {
        const bool found = std::any_of(outputs_.begin(), outputs_.end(), [&](const auto& p) { return p.second->root == *it; });
        std::shared_ptr<ex::OutputSet> o;
        if (!found) {
            try {
                o = ex::opened_output(*it);
            } catch (const std::exception&) {
            }
        }
        if (found || !o || !*o) {
            it = opened_.erase(it);
            continue;
        }
        outputs_.emplace_back(o->title, o);
        ++it;
    }
}

namespace {
std::string group_of(const ex::OutputSet& o) { return ex::output_group(o); }
bool by_run(const std::string& grp) { return grp == ex::kGroupCustom || grp == ex::kGroupOpened; }
std::string redshift_piece(const ex::OutputSet& o) {
    char z[32];
    std::snprintf(z, sizeof z, " · z = %.2f", o.redshift.value_or(0.0));
    return o.redshift ? z : "";
}
}  // namespace

std::vector<std::shared_ptr<const ex::OutputSet>> ExploreControls::output_list() const {
    std::vector<std::shared_ptr<const ex::OutputSet>> all;
    for (const auto& [t, o] : outputs_) all.push_back(o);
    return all;
}

void ExploreControls::rebuild_sims() {
    building_ = true;
    const std::string keep = ss(sim_->currentData().toString());
    sim_->clear();
    fill_simulations(sim_, output_list(), keep);
    building_ = false;
}

namespace {
// the Redshift menu's key of an output: its place among the run's snapshots, else (custom, opened) the output itself
QString moment_key(const ex::OutputSet& o) { return qs(o.sim.empty() ? o.root : ex::output_moment(o)); }
}  // namespace

void ExploreControls::rebuild_snaps() {
    building_ = true;
    const std::string grp = ss(sim_->currentData().toString());
    const QVariant keep = snap_->currentData();
    snap_->clear();
    std::map<QString, std::shared_ptr<ex::OutputSet>> first;        // (by number or redshift: the earliest first)
    for (const auto& [t, o] : outputs_)
        if (group_of(*o) == grp) first.emplace(moment_key(*o), o);
    for (const auto& [k, o] : first) {
        if (by_run(grp)) {
            snap_->addItem(qs(o->prefix + "  (" + o->dir + ")"), k);
            continue;
        }
        char z[64] = "", s[32];
        if (o->redshift) std::snprintf(z, sizeof z, "z = %.2f   ·   ", *o->redshift);
        std::snprintf(s, sizeof s, "snapshot %03lld", (long long)o->snap.value_or(0));
        snap_->addItem(qs(z + (o->snap ? std::string(s) : std::filesystem::path(o->dir).filename().generic_string())), k);
        snap_->setItemData(snap_->count() - 1, qs(o->dir), Qt::ToolTipRole);
    }
    const int i = keep.isValid() ? snap_->findData(keep) : -1;
    snap_->setCurrentIndex(i >= 0 ? i : snap_->count() - 1);
    building_ = false;
    rebuild_prefixes();
}

void ExploreControls::rebuild_prefixes() {
    building_ = true;
    const std::string grp = ss(sim_->currentData().toString());
    std::vector<std::shared_ptr<ex::OutputSet>> outs;
    for (const auto& [t, o] : outputs_)
        if (group_of(*o) == grp && moment_key(*o) == snap_->currentData().toString()) outs.push_back(o);
    std::stable_sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return ex::output_less(*a, *b); });
    prefix_->clear();
    for (const auto& o : outs) {
        // (one name in two folders of the run, a coarse and a fine set say: with the folder)
        const auto same = std::count_if(outs.begin(), outs.end(), [&](const auto& x) { return x->prefix == o->prefix; });
        const std::string dir = std::filesystem::path(o->dir).lexically_relative(o->run ? o->run->folder : o->dir).generic_string();
        prefix_->addItem(qs(o->prefix + (same > 1 ? "  (" + (dir.empty() || dir == "." ? o->dir : dir) + ")" : "")), qs(o->root));
        prefix_->setItemData(prefix_->count() - 1, qs(std::to_string(o->n) + (o->dim == 2 ? "²" : "³") + " grid, " +
                                                      ex::method_label(*o) + "\n" + o->root + ".*"), Qt::ToolTipRole);
    }
    auto* form = qobject_cast<QFormLayout*>(prefix_->parentWidget()->layout());
    if (form) form->setRowVisible(prefix_, outs.size() > 1);
    int pick = -1;
    auto prefer = [&](auto good) {
        for (int i = 0; i < int(outs.size()) && pick < 0; i++)
            if (good(*outs[size_t(i)])) pick = i;
    };
    prefer([&](const ex::OutputSet& o) { return o.root == pref_root_; });
    prefer([&](const ex::OutputSet& o) { return o.prefix == pref_prefix_; });
    prefer([&](const ex::OutputSet& o) { return o.prefix.rfind("ps", 0) == 0; });
    if (pick < 0 && !outs.empty()) pick = 0;
    prefix_->setCurrentIndex(pick);
    building_ = false;
    if (pick >= 0 && !menus_only_) show_output(outs[size_t(pick)]);
}

void ExploreControls::open_output(const std::string& root) {
    if (grid_->shown()) grid_->leave();
    if (!select_root(root)) refresh_outputs(root);
}

std::string ExploreControls::shown_root() const { return current_ ? current_->root : ""; }

bool ExploreControls::select_root(const std::string& root) {
    for (const auto& [t, o] : outputs_) {
        if (o->root != root) continue;
        building_ = true;
        sim_->setCurrentIndex(sim_->findData(qs(group_of(*o))));
        building_ = false;
        pref_root_ = o->root;                    // (this one, whatever else its snapshot has of the name)
        rebuild_snaps();
        building_ = true;
        const int s = snap_->findData(moment_key(*o));
        if (s >= 0) snap_->setCurrentIndex(s);
        building_ = false;
        pref_prefix_ = o->prefix;
        rebuild_prefixes();
        pref_root_.clear();
        return true;
    }
    return false;
}

bool ExploreControls::open_path(const std::string& path) {
    const std::string p = lamina::runlog::expand_user(path);
    std::error_code ec;
    const bool folder = std::filesystem::is_directory(p, ec);
    std::vector<std::string> roots;
    if (folder) {
        roots = ex::output_roots_in(p);
    } else if (std::filesystem::exists(p, ec)) {
        roots = {ex::output_root_of(std::filesystem::absolute(p, ec).lexically_normal().generic_string())};
    }
    if (folder) {   // (absolute roots: a folder given relative to the working directory)
        for (auto& r : roots) r = std::filesystem::absolute(r, ec).lexically_normal().generic_string();
    }
    auto listed = [&](const std::string& r) {
        return std::any_of(outputs_.begin(), outputs_.end(), [&](const auto& q) { return q.second->root == r; });
    };
    std::string first;
    bool added = false;
    for (const auto& r : roots) {
        if (listed(r)) {
            if (first.empty()) first = r;
            continue;
        }
        std::shared_ptr<ex::OutputSet> o;
        try {
            o = ex::opened_output(r);
        } catch (const std::exception&) {
        }
        if (!o || !*o) continue;
        outputs_.emplace_back(o->title, o);
        opened_.insert(o->root);
        added = true;
        if (first.empty()) first = r;
    }
    if (first.empty()) {
        if (status)
            status((folder ? "No grids found in " : "No grids found next to ") + p);
        return false;
    }
    if (added) {
        rebuild_sims();
        grid_->sync_rows();       // the figure grid's menus list them too (as after a refresh)
    }
    if (grid_->shown()) grid_->leave();
    return select_root(first);
}

void ExploreControls::open_dialog(bool folder) {
    const QString start = qs(current_ ? current_->dir : lamina::runlog::expand_user(data_root_ ? data_root_() : ""));
    QString f;
    if (folder) {
        f = QFileDialog::getExistingDirectory(this, "Open a folder of outputs", start);
    } else {
        QStringList pats;
        for (const auto& fd : ex::fields()) pats << qs("*.a_" + fd.suffix) << qs("*." + fd.suffix);
        pats << "*.gui.json";
        f = QFileDialog::getOpenFileName(this, "Open a grid file", start,
                                         "Grid files (" + pats.join(' ') + ");;All files (*)");
    }
    if (!f.isEmpty()) open_path(ss(f));
}

void ExploreControls::remember_opened(const json::object& d) {
    const json::value* v = d.if_contains("opened");
    if (!v || !v->is_array()) return;
    for (const auto& r : v->as_array())
        if (r.is_string() && !r.as_string().empty()) opened_.insert(std::string(r.as_string()));
}

namespace {
// two outputs in the same box (explore._same_box): both in Mpc with the same corners, or both of unknown box on grids
// of the same size
bool same_box(const ex::OutputSet& a, const ex::OutputSet& b) {
    if (bool(a.box) != bool(b.box)) return false;
    if (!a.box) return a.n == b.n;
    const auto la = a.lo(), lb = b.lo(), na = a.length(), nb = b.length();
    for (int d = 0; d < std::min(a.dim, b.dim); d++)
        if (std::abs(la[size_t(d)] - lb[size_t(d)]) > 1e-6 + 1e-6 * std::abs(lb[size_t(d)]) ||
            std::abs(na[size_t(d)] - nb[size_t(d)]) > 1e-6 + 1e-6 * std::abs(nb[size_t(d)]))
            return false;
    return true;
}
}  // namespace

void ExploreControls::keep_zoom(const ZoomShot& z, const std::string& from) {
    KeptZoom k;
    k.axis = z.region.axis, k.res = z.region.res, k.dim = z.out->dim;
    k.rest = z.region.rest, k.a0 = z.region.a0, k.a1 = z.region.a1;
    k.exact = z.exact;
    k.unit = z.out->box ? "Mpc" : "cells";
    k.from = from;
    kept_zoom_ = k;
}

void ExploreControls::slice_moved() {
    if (kept_zoom_ && !zoom_->shown()) {          // (a zoom shown: render)
        if (carried_note_.empty() && !zoom_->carrying()) drop_kept_zoom();     // (the view has moved on from it)
        else zoom_follow_->start();
    }
    render();
}

void ExploreControls::zoom_follow() {
    if (!kept_zoom_ || zoom_->shown() || grid_->shown() || v3d_->shown()) return;
    if (zoom_->carrying()) {                      // the values of the slice before
        zoom_->drop_carried();
        zoom_follow_->start();
    } else if (drawn_serial_ < serial_) {         // (the map first: the zoom takes its colours)
        zoom_follow_->start();
    } else {
        carry_zoom(true);
    }
}

void ExploreControls::drop_kept_zoom() {
    if (!kept_zoom_) return;
    zoom_follow_->stop();
    zoom_->drop_carried();
    kept_zoom_.reset();
    carry_view_.reset();
    zoom_->drop_kept_line();
    carried_note_.clear();                // (a magnified window stays magnified)
}

void ExploreControls::leave_carried() {
    if (carried_note_.empty()) return;
    zoom_follow_->stop();
    zoom_->drop_carried();
    if (kept_zoom_ && kept_zoom_->from.empty()) kept_zoom_.reset(), carry_view_.reset();
    carried_note_.clear();
    zoom_->drop_kept_line();
}

void ExploreControls::carry_zoom(bool evaluate_only) {
    if (!kept_zoom_ || !current_ || zoom_->shown() || (zoom_->running() && !zoom_->carrying())) return;
    const KeptZoom& w = *kept_zoom_;
    const ex::OutputSet& o = *current_;
    const int axis = o.dim == 2 ? 2 : axis_->currentIndex();
    char where[160];
    std::snprintf(where, sizeof where, "%c %.2f–%.2f, %c %.2f–%.2f %s", "xyz"[w.rest[0]], w.a0[0], w.a0[1],
                  "xyz"[w.rest[1]], w.a1[0], w.a1[1], w.unit.c_str());
    std::string why;
    if (o.dim != w.dim)
        why = o.dim == 2 ? "2D output" : "made on a 2D output";
    else if (w.unit != (o.box ? "Mpc" : "cells"))
        why = "box size not known";
    else if (axis != w.axis)
        why = "another slice axis";
    else if (!hires_data().empty())
        why = "hi-res slice shown";
    if (why.empty()) {
        ex::ZoomRegion z;
        z.axis = axis;
        z.index = index_->value();
        z.thickness = o.dim == 3 && thickness_->isEnabled() ? slab_on(o.n) : 1;
        z.rest = w.rest;
        z.a0 = w.a0, z.a1 = w.a1;
        z.res = w.res;
        // from memory, or point values from this output's tessellation; never an exact run (choosing an output must
        // not start a run over the whole snapshot, nor ask about one)
        // another slice of the same output: its colours, as a rectangle dragged there; an exact zoom's stays magnified
        std::optional<ZoomColours> colours;
        if (w.from.empty() && shown_ && !shown_->compared && !shown_->req.zoom)
            colours = colours_of(*shown_);
        if (zoom_->carrying() || (w.from.empty() && !evaluate_only)) {
            zoom_follow_->start();                // magnified first
        } else if (zoom_->carry(current_, z, w.exact, !w.exact || !w.from.empty(), colours)) {
            carry_view_.reset();
            return;
        }
        if (evaluate_only) return;
        // Luuk's choice of 16 Dec: not dropped but shown, magnified from this output's own grid cells (labelled)
        carry_view_ = zoom_window(o, w.rest, w.a0, w.a1);
        zoom_->stand_at(*carry_view_);
        const bool here = w.from.empty() || w.from == (o.title.empty() ? o.prefix : o.title);
        const bool coming = w.from.empty() && !w.exact && server_->running_for(current_.get());     // (zoom_follow)
        const auto& v = *carry_view_;
        const bool narrow = std::min(v[2] - v[0], v[3] - v[1]) * double(map_cells()) < MapCanvas::kMinViewPx - 1e-6;
        carried_note_ = std::string("Zoom window ") + where + (here ? "" : " from " + w.from) +
                        (coming ? "" : narrow ? ": its surroundings magnified, not evaluated here" : ": magnified, not evaluated here");
        zoom_->set_state(carried_note_, ZoomPanel::Line::kept);
        if (status && !w.from.empty()) status(carried_note_);
        sync_line();
        return;
    }
    if (evaluate_only) return;
    carry_view_.reset();
    zoom_->set_at(0);
    const std::string text = std::string("Zoom window ") + where + " kept, not shown: " + why;
    zoom_->set_state(text, ZoomPanel::Line::kept);
    if (status) status(text);
}

void ExploreControls::show_output(std::shared_ptr<ex::OutputSet> o) {
    const auto prev = current_;
    const bool same_grid = prev && prev->root == o->root && prev->n == o->n;
    const bool other = prev && prev->root != o->root;
    if (other) {                              // the zoom shown on the output left: its window goes along
        const std::string from = prev->title.empty() ? prev->prefix : prev->title;
        zoom_follow_->stop();
        zoom_->drop_carried();
        const auto z = zoom_->shown();
        const bool carried = z ? z->out && z->out->root == prev->root : !carried_note_.empty();
        if (z && carried) keep_zoom(*z, from);
        else if (kept_zoom_ && kept_zoom_->from.empty()) kept_zoom_->from = from;
        if (!same_box(*prev, *o)) drop_kept_zoom(), zoom_->clear_steps();
        else if (!carried) zoom_->set_at(0);
        carry_view_.reset();
        carried_note_.clear();
    }
    const bool zoomed = !other && zoom_->shown();
    zoom_->renew(o);
    if (zoomed && !zoom_->shown() && zoom_->step()) carry_view_ = zoom_->step()->at;       // (its files are others: magnified)
    const int64_t grid_now = prev ? grid_index() : index_->value();
    stack_shown_.clear();
    stack_axis_ = -1;
    current_ = o;
    if (v3d_->preset_on() && !v3d_->fits(o)) voids_->want(false);
    voids_->set_output(o);
    server_->set_output(o);
    {
        ex::flow::Outputs all;
        for (const auto& [_, b] : outputs_) all.push_back(b);
        flow_->set_output(o, all);
    }
    building_ = true;
    const QString keep_field = field_->currentData().toString();
    field_->clear();
    for (const auto& name : o->field_names()) {
        field_->addItem(qs(o->field_label(name)), qs(name));
        const std::string help = ex::field_help(name);
        if (!help.empty()) field_->setItemData(field_->count() - 1, qs(help), Qt::ToolTipRole);
    }
    const int fi = field_->findData(keep_field);
    field_->setCurrentIndex(fi >= 0 ? fi : 0);
    const std::string box = o->box ? [&] {
        char b[96];
        const auto len = o->length();
        if (o->equal_sides()) std::snprintf(b, sizeof b, "box %.1f Mpc", len[0]);
        else if (o->dim == 2) std::snprintf(b, sizeof b, "box %.1f × %.1f Mpc", len[0], len[1]);
        else std::snprintf(b, sizeof b, "box %.1f × %.1f × %.1f Mpc", len[0], len[1], len[2]);
        return std::string(b);
    }() : std::string("box unknown");
    std::string text = std::to_string(o->n) + (o->dim == 2 ? "² grid" : "³ grid") + " · " + box;
    if (o->run && o->run->particles > 0) text += " · " + std::to_string(o->run->particles) + "³ particles";
    if (by_run(group_of(*o))) text += redshift_piece(*o);     // (else the menu above says it)
    info_->setText(qs(text));
    info_->setToolTip(qs(o->root + ".*"));
    const bool flat = o->dim == 2;
    axis_->setCurrentIndex(flat ? 2 : keep_axis_);
    axis_->setEnabled(!flat);
    const int64_t index = flat ? 0 : same_grid ? std::min<int64_t>(grid_now, o->n - 1)
                                   : keep_frac_ >= 0 ? std::min<int64_t>(o->n - 1, int64_t(keep_frac_ * double(o->n)))
                                                     : o->n / 2;
    const double frac = keep_frac_;
    for (QWidget* w : {static_cast<QWidget*>(index_), static_cast<QWidget*>(slider_)}) w->setEnabled(!flat);
    index_->setRange(0, flat ? 0 : int(o->n - 1));
    slider_->setRange(0, flat ? 0 : int(o->n - 1));
    index_->setValue(int(index));
    slider_->setValue(int(index));
    if (frac >= 0) keep_frac_ = frac;             // (the place chosen, not this grid's cell of it)
    else if (keep_frac_ < 0 && !flat) keep_frac_ = (double(index) + 0.5) / double(o->n);
    smooth_->setSuffix(o->box ? " Mpc" : " cells");
    hires_fill();                                 // BEFORE the field's map: it reads the menu
    building_ = false;
    if (prev && (!same_grid || prev->dim != o->dim)) {
        stepping_ = true;
        view_->canvas->reset_view();
        stepping_ = false;
    }
    v3d_->sync();                                 // a 2D output leaves the 3D view
    field_changed();
    carry_later_ = other && grid_->shown();
    if (other && !carry_later_) carry_zoom();     // AFTER the render: it dropped the other output's zoom
}

std::string ExploreControls::hires_data() const {
    return hires_ && hires_->currentIndex() > 0 ? ss(hires_->currentData().toString()) : std::string();
}

void ExploreControls::hires_fill() {
    const QString keep = hires_->currentData().toString();
    const bool was = building_;
    building_ = true;
    hires_->clear();
    hires_->addItem("off", "");
    std::vector<ex::PtsEntry> planes;
    std::vector<std::pair<std::string, std::string>> stacks;
    if (current_) {
        try {
            planes = ex::find_pts_planes(*current_);
        } catch (const std::exception&) {
        }
        try {
            stacks = ex::stack_entries(*current_, ex::ic_search_roots(data_root_ ? data_root_() : std::string()));
        } catch (const std::exception&) {
        }
    }
    for (const auto& e : planes) {
        hires_->addItem(qs(e.label), qs(e.sidecar));
        if (e.stale) hires_->setItemData(hires_->count() - 1, "Run the hi-res slice again", Qt::ToolTipRole);
    }
    for (const auto& [label, data] : stacks) hires_->addItem(qs(label), qs(data));
    const int j = keep.isEmpty() ? 0 : hires_->findData(keep);
    hires_->setCurrentIndex(std::max(j, 0));
    hires_->setVisible(hires_->count() > 1);
    hires_label_->setVisible(hires_->count() > 1);
    building_ = was;
    hires_sync();
}

void ExploreControls::hires_sync() {
    const std::string data = hires_data();
    const bool on = !data.empty(), stack = ex::is_stack(data);
    const bool flat = current_ && current_->dim == 2;
    stack_controls(stack && !flat ? data : std::string());
    int64_t planes = 1;
    plane_at_.reset();
    if (on && !stack) {
        if (auto v = read_json_file(data); v && v->is_object()) {
            const auto& d = v->as_object();
            if (const auto* p = d.if_contains("planes"); p && p->is_number()) planes = json_int(*p);
            const std::string ax = d.contains("axis") ? json_str(d.at("axis")) : "z";
            if (const auto* c = d.if_contains("center"); c && c->is_number()) plane_at_ = {ax == "x" ? 0 : ax == "y" ? 1 : 2, json_num(*c)};
        }
    }
    for (QRadioButton* b : {hires_mean_, hires_central_}) b->setVisible(on && !stack && planes > 1);
    columns_btn_->setVisible(false);
    columns_btn_->setEnabled(true);
    columns_btn_->setText("Make column copy");
    if (!stack) ahead_->clear();                  // the planes made ahead: their memory goes
}

void ExploreControls::stack_controls(const std::string& data) {
    // the slice spin box and slider over a stack's cells along the axis shown (its slices along its own) or the
    // grid's, at the place shown before (explore._stack_controls)
    if (!current_) return;
    const ex::OutputSet& o = *current_;
    const int a = axis_->currentIndex();
    if (data == stack_shown_ && (data.empty() || a == stack_axis_)) return;
    const auto lo = o.lo(), len = o.length();
    int64_t top = o.n - 1, value = std::min<int64_t>(index_->value(), o.n - 1);
    std::string use = data;
    try {
        double pos = !stack_shown_.empty() ? ex::stack_position(stack_shown_, index_->value(), stack_axis_)
                                           : lo[size_t(a)] + (index_->value() + 0.5) * len[size_t(a)] / double(o.n);
        const int was = !stack_shown_.empty() ? stack_axis_ : a;
        if (was != a)                             // the axis changed: the same fraction of the box
            pos = lo[size_t(a)] + (pos - lo[size_t(was)]) / len[size_t(was)] * len[size_t(a)];
        if (!data.empty()) {
            top = ex::stack_cells(data, a) - 1;
            value = ex::stack_index_at(data, pos, a);
        } else {
            value = std::clamp<int64_t>(int64_t(std::floor((pos - lo[size_t(a)]) / len[size_t(a)] * double(o.n))), 0, top);
        }
    } catch (const std::exception& e) {          // a stack folder gone or unreadable: the grid's controls
        if (status) status(std::string("Slice stack not read: ") + e.what());
        use.clear();
        top = o.n - 1;
    }
    for (QWidget* w : {static_cast<QWidget*>(index_), static_cast<QWidget*>(slider_)}) w->blockSignals(true);
    index_->setRange(0, int(top));
    slider_->setRange(0, int(top));
    index_->setValue(int(value));
    slider_->setValue(int(value));
    for (QWidget* w : {static_cast<QWidget*>(index_), static_cast<QWidget*>(slider_)}) w->blockSignals(false);
    stack_shown_ = use;
    stack_axis_ = use.empty() ? -1 : a;
}

void ExploreControls::field_changed() {
    if (!current_) return;
    fill_component();
    component_changed();
}

void ExploreControls::fill_component() {
    if (!current_) return;
    const std::string name = ss(field_->currentData().toString());
    const bool was = building_;
    building_ = true;
    // what comes back where the menu has it again: beside a hi-res slice (its shear and vorticity are magnitudes) and in
    // 3D (no arrows)
    QString keep = component_kept_.isEmpty() ? component_->currentData().toString() : component_kept_;
    const bool magnitude = !hires_data().empty() && !v3d_->shown() && (name == "shear" || name == "vorticity");
    component_->clear();
    if (magnitude) component_->addItem("magnitude", "magnitude");
    else
        for (const auto& c : v3d_->shown() ? ex::shown_components(*current_, name) : ex::map_components(*current_, name))
            component_->addItem(qs(ex::component_text(c)), qs(c));
    if (component_->findData(ex::kVectors) >= 0) {       // arrows, or their length where that was picked for this field
        if (!lengths_picked_.count(name)) keep = keep == "norm" ? ex::kVectors : keep;
        else if (keep == ex::kVectors || component_->findData(keep) < 0) keep = "norm";
    }
    const int ci = component_->findData(keep);
    component_kept_ = ci < 0 && (magnitude || (v3d_->shown() && keep == ex::kVectors)) ? keep : QString();
    component_->setCurrentIndex(ci >= 0 ? ci : 0);
    slice_form_->setRowVisible(component_row_, component_->count() > 1 || magnitude);
    building_ = was;
}

std::string ExploreControls::component_name() const {
    const std::string c = ss(component_->currentData().toString());
    return c == ex::kVectors ? "norm" : c;
}

std::string ExploreControls::grid_component() const {
    const std::string name = ss(field_->currentData().toString()), c = ss(component_->currentData().toString()), kept = ss(component_kept_);
    if (current_ && !kept.empty()) {
        const auto all = ex::map_components(*current_, name);
        if (std::find(all.begin(), all.end(), kept) != all.end()) return kept;
    }
    return c == "magnitude" && !ex::is_shear_field(name) ? "norm" : c;
}

void ExploreControls::component_changed() {
    if (!current_) return;
    take_look();
    fill_compare();
    sync_controls();
    render();
}

void ExploreControls::keep_look(std::map<std::string, Look>& in) const {
    if (look_of_.empty()) return;
    const Look now{ss(cmap_->currentData().toString()), log_->isChecked(), clip_->value()};
    if (now == look_own_) in.erase(look_of_);
    else in[look_of_] = now;
}

namespace {
// percent of the values left out of the colour range at each end: a signed field of velocity derivatives (a few cells in
// clusters hold values many times those of the cosmic web) and what is never negative
constexpr double kClipSigned = 2.0, kClipTails = 0.5;
}

ExploreControls::Look ExploreControls::own_look(const ex::OutputSet& o, const std::string& name, const std::string& comp) {
    const bool sym = o.diverging(name, comp), shear = comp == "magnitude" && ex::is_shear_field(name);
    const bool dark = name == "density" || name == "dispersion" || name == "gas_density" || name == "tng_dispersion";
    return {sym ? "RdBu_r" : shear ? "plasma" : dark ? "magma" : name == "gas_temperature" ? "inferno" : "viridis",
            o.log_default(name, comp) && !sym, sym && ex::field_unit(name) == "km/s/Mpc" ? kClipSigned : shear || comp == ex::kVectors ? kClipTails : 0.0};
}

ExploreControls::Look ExploreControls::look_kept(const ex::OutputSet& o, const std::string& name, const std::string& comp) const {
    const Look own = own_look(o, name, comp);
    const auto it = looks_.find(look_key(o, name, comp));
    if (it == looks_.end()) return own;
    Look l = it->second;
    if (l.clip < 0) l.clip = own.clip;
    return l;
}

void ExploreControls::take_look() {
    const std::string key = look_key();
    if (key == look_of_) return;
    keep_look(looks_);
    look_of_ = key;
    look_own_ = own_look(*current_, ss(field_->currentData().toString()), ss(component_->currentData().toString()));
    const Look l = look_kept(*current_, ss(field_->currentData().toString()), ss(component_->currentData().toString()));
    const bool was = building_;
    building_ = true;
    if (const int i = cmap_->findData(qs(l.cmap)); i >= 0) cmap_->setCurrentIndex(i);
    log_->setChecked(l.log);
    clip_->setValue(l.clip);
    building_ = was;
}

namespace { constexpr const char* kClassColours = "Classes have their own colours"; }

// the grid cell of the slice row's place (a stack's cells are its own)
int64_t ExploreControls::grid_index() const {
    try {
        if (!stack_shown_.empty()) return ex::stack_grid_index(*current_, stack_shown_, index_->value(), stack_axis_);
    } catch (const std::exception&) {
    }
    return index_->value();
}

int64_t ExploreControls::slab_grid_shown() const {
    const bool compared = !v3d_->shown() && !grid_->shown() && !zoom_->shown() && hires_data().empty();
    return compared ? map_cells() : current_->n;
}

int64_t ExploreControls::slab_on(int64_t n) const {
    if (!slab_mpc_ || !current_->box || current_->dim != 3) return thickness_->value();
    return std::clamp<int64_t>(std::llround(*slab_mpc_ / current_->cell(axis_->currentIndex(), n)), 1, thickness_->maximum());
}

void ExploreControls::thickness_follow() {
    const int cells = int(slab_on(slab_grid_shown()));
    if (cells == thickness_->value()) return;
    const QSignalBlocker quiet(thickness_);
    thickness_->setValue(cells);
    thickness_->setSuffix(cells == 1 ? " cell" : " cells");
}

void ExploreControls::place_sync() {
    const bool on = current_ && current_->box && current_->dim == 3;
    position_->setVisible(on);
    if (!on) return;
    const bool own = plane_at_ && !v3d_->shown();      // (a hi-res slice's plane; 3D draws the grid)
    const int a = own ? plane_at_->first : axis_->currentIndex();
    double lo = current_->lo()[size_t(a)], hi = lo + current_->length()[size_t(a)], cell = current_->cell(a);
    double at = own ? plane_at_->second : lo + (index_->value() + 0.5) * cell;
    if (!own && !stack_shown_.empty()) {
        try {
            const double first = ex::stack_position(stack_shown_, 0, a), last = ex::stack_position(stack_shown_, index_->maximum(), a);
            at = ex::stack_position(stack_shown_, index_->value(), a);
            lo = std::min(lo, first), hi = std::max(hi, last);
            if (index_->maximum() > 0) cell = std::fabs(last - first) / index_->maximum();
        } catch (const std::exception&) {
        }
    }
    const QSignalBlocker quiet(position_);
    position_->setPrefix(own ? QString("%1 = ").arg(QChar("xyz"[a])) : QString());
    position_->setDecimals(std::clamp(int(std::ceil(-std::log10(cell))), 2, 6));      // (each cell its own number)
    position_->setRange(lo, hi);
    position_->setValue(at);
}

void ExploreControls::smooth_in_3d(bool on) {
    smooth3d_chosen_ = on;
    sync_controls();
    render();
}

void ExploreControls::sync_controls() {
    if (!current_) return;
    thickness_follow();
    place_sync();
    for (QWidget* w : greyed_) set_use(w, true);
    greyed_.clear();
    const ex::OutputSet& o = *current_;
    const std::string name = ss(field_->currentData().toString()), comp = ss(component_->currentData().toString());
    const bool ps = o.is_ps() && ex::is_gradient_field(name);
    const std::string chosen = ss(ps_gradient_->currentData().toString());
    const bool grid = grid_->shown();
    const auto other = v3d_->shown() || grid || !hires_data().empty() ? nullptr : compared_output();
    set_use(ps_gradient_, ps, ps && other && o.shared_gradient(*other, name, chosen) != chosen ? "The mean field: both outputs have it" : "");
    map_form_->setRowVisible(ps_gradient_, ps && o.gradient_family(name, "mean-field") != o.gradient_family(name, "stored"));
    const bool hires = !hires_data().empty(), chosen_b = compare_->currentIndex() > 0 && !hires, compared = chosen_b && !grid;
    const bool classes = ex::is_class_part(comp);
    compare_form_->setRowVisible(compare_mode_, chosen_b && !classes);
    // what does nothing here, greyed with the reason
    set_use(component_, true, hires && !v3d_->shown() && comp == "magnitude" ? "A hi-res slice holds the magnitude" : "");
    const std::string own = classes ? kClassColours : "";
    set_use(cmap_, true, own);
    set_use(log_, true, own);
    for (QWidget* w : std::initializer_list<QWidget*>{range_mode_, clip_, vmin_, vmax_, take_range_}) set_use(w, true, compared ? "" : own);
    range_boxes();
    const bool numbered = ex::is_class_field(name);
    // (what the map's field cannot have, a panel beside it may)
    const auto unless = [&](bool (*can)(const GridPanelSpec&), const std::string& why) { return grid && !why.empty() && grid_->any_panel(can) ? "" : why; };
    const auto smooths = [](const GridPanelSpec& p) { return !ex::is_class_part(p.component) && !ex::is_class_field(p.field) && p.out->equal_sides(); };
    for (QWidget* w : {static_cast<QWidget*>(smooth_), static_cast<QWidget*>(smooth2d_)})
        set_use(w, true, unless(smooths, classes ? "Not for flags" : numbered ? "Not for classes"
                         : !o.equal_sides() ? "Not in a box with unequal sides" : ""));
    const std::string on_hires = hires ? "Not on a hi-res slice" : "", flat = o.dim != 3 ? "Not in a 2D output" : "";
    for (QWidget* w : std::initializer_list<QWidget*>{axis_, position_, index_, slider_})
        set_use(w, true, !flat.empty() ? flat : hires && !ex::is_stack(hires_data()) ? "Set by the hi-res slice" : "");
    set_use(compare_, true, on_hires);
    set_use(vectors_, true, arrows_of(o, name).empty() ? "No velocity grid" : hires ? on_hires : zoom_->shown() ? "Not in a zoom"
                            : compared ? "Not in a comparison" : comp == ex::kVectors && !grid ? "The map is arrows already" : "");
    const std::string why_avg = unless([](const GridPanelSpec& p) { return p.out->dim == 3 && ex::average_why_not(p.field).empty(); }, ex::average_why_not(name));
    const bool squares = grid && grid_->zoom_on() && zoom_->kind() != "view";
    set_use(thickness_, true, !flat.empty() ? flat : hires ? on_hires : !why_avg.empty() ? (numbered ? "Not for classes" : "Not for flags")
                              : squares ? "Evaluated squares are of one plane" : "");
    char b[96];
    if (thickness_->isEnabled() && o.box) {
        std::snprintf(b, sizeof b, "%.2f Mpc", o.cell(axis_->currentIndex(), slab_grid_shown()) * thickness_->value());
        slab_note_->setText(b);
    } else slab_note_->clear();
    if (smoothing() > 0 && o.box) {
        std::snprintf(b, sizeof b, "%.2f cells", o.smooth_cells(smoothing()));
        smooth_note_->setText(QString::fromUtf8(b));
    } else smooth_note_->clear();
    std::string why3d = ex::smooth3d_why(o, name, gradient(), hires, o.smooth_cells(smoothing()), comp == ex::kVectors ? 2 : 1);
    if (why3d.empty() && thickness_->isEnabled() && thickness_->value() > 1) why3d = "thicker than 1 cell";
    if (why3d.empty() && compared) why3d = "a comparison";
    if (classes) why3d = "flags";
    set_use(smooth3d_, true, why3d.empty() ? "" : "Not in 3D: " + why3d);
    {
        const QSignalBlocker quiet2(smooth2d_), quiet3(smooth3d_);
        (smooth3d_chosen_ && why3d.empty() ? smooth3d_ : smooth2d_)->setChecked(true);
    }
    const std::string why_ct = ct::why_not(name, ss(cmap_->currentData().toString()), compare_->currentIndex() > 0 && !grid);
    set_use(contours_, true, unless([](const GridPanelSpec& p) { return ct::why_not(p.field, p.cmap).empty(); }, why_ct));
    grey_away();
    for (QWidget* w : detail_row_) w->setEnabled(contours_->isEnabled() && contours_->isChecked());
    voids_->density_button();
}

std::shared_ptr<const ex::OutputSet> ExploreControls::compared_output() const {
    const std::string other = ss(compare_->currentData().toString());
    for (const auto& [t, p] : outputs_)
        if (!other.empty() && p->root == other) return p;
    return nullptr;
}

int64_t ExploreControls::map_cells() const {
    const auto other = compared_output();
    return other ? std::min(current_->n, other->n) : current_->n;
}

std::string ExploreControls::away() const {
    return v3d_->shown() ? "not in 3D" : !grid_->shown() ? "" : grid_->zoom_on() ? "not in the nested zoom" : "not in the figure grid";
}

void ExploreControls::grey_away() {
    const bool v3 = v3d_->shown(), volume = v3d_->volume();
    const std::string why = away();
    crit_->set_away(why);
    flow_->set_away(why);
    zoom_->set_away(grid_->zoom_on() ? "" : why);
    sync_line();
    if (why.empty()) return;
    auto grey = [this](const std::vector<QWidget*>& ws, const std::string& why) {
        for (QWidget* w : ws)
            if (w) set_use(w, false, why), greyed_.push_back(w);
    };
    grey({vectors_, compare_, compare_mode_, hires_mean_, hires_central_}, why);
    if (!v3) return;                              // (a hi-res slice stack: the panels of its output show it)
    grey({hires_}, why);
    if (volume)
        for (const char* n : {"smooth", "smooth2d", "smooth3d", "range_mode", "clip", "vmin", "vmax", "take_range"})
            grey({widget(n)}, "not in a volume");
    if (volume && ct::shell_side(ss(field_->currentData().toString()), current_->scalar_dataset()).empty()) grey({contours_}, ct::kNoShells);
    if (v3d_->preset_on()) grey({field_, component_, ps_gradient_, cmap_, log_, contours_}, "set by the preset");
    grey({thickness_}, volume ? "not in a volume" : "not on the planes");
    if (volume || v3d_->closed_up()) grey({axis_, position_, index_, slider_, widget("void_go")}, volume ? "not in a volume" : "not in a close-up");
}

void ExploreControls::fill_compare() {
    building_ = true;
    const QString keep = compare_->currentData().toString();
    compare_->clear();
    compare_->addItem("off", "");
    const std::string name = ss(field_->currentData().toString());
    if (current_)
        for (const auto& [t, o] : outputs_)
            if (ex::comparable_across(*current_, *o, name) && (o->n == current_->n || ex::average_why_not(name).empty())) {
                std::string label = o->prefix + " · " + (o->sim.empty() ? o->dir : o->sim) + redshift_piece(*o) +
                                    " · " + std::to_string(o->n) + "³";
                compare_->addItem(qs(label), qs(o->root));
            }
    const int i = compare_->findData(keep);
    compare_->setCurrentIndex(i >= 0 ? i : 0);
    building_ = false;
}

std::optional<std::pair<double, double>> ExploreControls::FixedRange::use(bool log) const {
    bool a = false, b = false;
    const double x = lo.toDouble(&a), y = hi.toDouble(&b);
    if (!on || !a || !b || !(y > x) || (log && !(x > 0))) return std::nullopt;
    return log ? std::pair<double, double>{std::log10(x), std::log10(y)} : std::pair<double, double>{x, y};
}

// what a comparison shows: of a class the difference only
std::string ExploreControls::compared_as() const {
    return ex::is_class_part(ss(component_->currentData().toString())) ? "diff" : ss(compare_mode_->currentData().toString());
}

std::string ExploreControls::look_key(const ex::OutputSet& o, const std::string& name, const std::string& comp) {
    const auto all = ex::components(name, o.ncomp(name), o.dim);
    const bool one = comp != "norm" && comp != "magnitude" && comp != ex::kVectors && std::find(all.begin(), all.end(), "norm") != all.end();
    return name + (name == "scalar" ? ":" + o.scalar_dataset() : "") +
           (one ? "|component" : comp == ex::kVectors ? "|vectors" : comp == "magnitude" && ex::is_shear_field(name) ? "|magnitude" : "");
}

std::string ExploreControls::look_key() const {
    const std::string name = ss(field_->currentData().toString());
    return current_ && !name.empty() ? look_key(*current_, name, ss(component_->currentData().toString())) : name;
}

// a figure grid's panel in the colours, scale and fixed range of its own field, as the map shows that field
void ExploreControls::panel_look(GridPanelSpec& p) const {
    const std::string component = p.vectors ? ex::kVectors : p.component, key = look_key(*p.out, p.field, component);
    const Look l = key == look_of_ ? Look{ss(cmap_->currentData().toString()), log_->isChecked(), clip_->value()}
                                   : look_kept(*p.out, p.field, component);
    const auto range = fixed_kept_.find(key);
    const FixedRange f = key == fixed_of_ ? fixed_now()
                         : range != fixed_kept_.end() ? range->second : FixedRange{};
    p.cmap = l.cmap, p.log = l.log, p.clip = l.clip, p.fixed = f.use(l.log);
    if (const std::string own = ex::class_cmap(p.component, p.out->dim); !own.empty())
        p.cmap = own, p.log = false, p.fixed = ex::named_colours(own)->range();
}

bool ExploreControls::map_zoomed() const { return !grid_->shown() && zoomed_in(); }

std::string ExploreControls::range_mode(bool zoomed) const {
    if (fixed_on_ && !(zoomed && fixed_zoom_)) return "fixed";
    return zoomed && (fixed_on_ || zoom_range_) ? "zoom" : auto_range_;
}

ExploreControls::RangeOf ExploreControls::range_now(bool new_picture) const {
    const auto z = zoom_->shown();
    const std::array<double, 4> whole{0, 0, 1, 1};
    std::array<double, 4> view = whole;               // (a carried zoom window is magnified once its map is drawn)
    const ZoomStep* s = zoom_->step();
    if (carry_view_ && hires_data().empty()) view = in_picture(*carry_view_, z.get());
    else if (!new_picture && z == drawn_zoom()) view = view_->canvas->view();
    else if (s && !(z && s->shot == z)) view = in_picture(s->at, z.get());
    for (double& x : view) x = std::round(x * 1e12) / 1e12;       // (of the slice or of a zoom: the same part)
    const std::string mode = range_mode(!grid_->shown() && !v3d_->shown() && (z || view != whole));
    return {mode, mode == "zoom" ? view : whole};
}

void ExploreControls::range_follow() {
    if (grid_->shown() || v3d_->shown() || !current_) return;
    const std::string mode = range_mode();
    if (mode != ss(range_mode_->currentData().toString()) || (map_zoomed() != range_mode_->itemData(range_mode_->findData("zoom"), Qt::ToolTipRole).isNull()))
        range_boxes();
    if (range_now() == range_asked_) range_timer_->stop();
    else range_timer_->start(mode == "zoom" ? 150 : 0);
}

ExploreControls::FixedRange ExploreControls::fixed_now() const { return {fixed_on_, vmin_->text(), vmax_->text(), fixed_zoom_}; }

ExploreControls::FixedRange ExploreControls::fixed_range(const std::string& of) const {
    const std::string key = fixed_key(of);
    if (key == fixed_of_) return fixed_now();
    const auto it = fixed_kept_.find(key);
    return it == fixed_kept_.end() ? FixedRange{} : it->second;
}

void ExploreControls::show_fixed(const std::string& of) {
    const std::string key = fixed_key(of);
    if (key == fixed_of_) return;
    const FixedRange r = fixed_range(of);
    fixed_kept_[fixed_of_] = fixed_now();
    fixed_of_ = key;
    fixed_on_ = r.on, fixed_zoom_ = r.zoom;
    vmin_->setText(r.lo);
    vmax_->setText(r.hi);
    range_boxes();
}

void ExploreControls::range_first() {
    if (!range_fixed() || !vmin_->text().isEmpty() || !vmax_->text().isEmpty()) return;
    if (!v3d_->shown() && (drawn_serial_ < serial_ || provisional_)) return;      // (once the map is drawn)
    if (grid_->shown()) {                         // (the bar under its panels: maybe of none of them)
        const auto now = map_now();
        if (const auto r = grid_->range_of(now.field, now.component)) range_from(r->lo, r->hi, r->log);
    } else if (const auto r = view_->colorbar->range()) range_from(r->first, r->second, view_->colorbar->log());
}

void ExploreControls::range_boxes() {
    {
        const QSignalBlocker quiet(range_mode_);
        const int zoom = range_mode_->findData("zoom");
        const bool zoomed = map_zoomed();
        if (auto* m = qobject_cast<QStandardItemModel*>(range_mode_->model())) m->item(zoom)->setEnabled(zoomed);
        QString why = away().empty() ? "Zoom in first" : qs(away());
        why[0] = why[0].toUpper();
        range_mode_->setItemData(zoom, zoomed ? QVariant() : QVariant(why), Qt::ToolTipRole);
        range_mode_->setCurrentIndex(range_mode_->findData(qs(range_mode())));
    }
    const bool on = range_fixed();
    clip_->setVisible(!on);
    if (range_mode_->isEnabled())
        set_use(take_range_, shown_ != nullptr, away());
    for (QWidget* w : {static_cast<QWidget*>(vmin_), static_cast<QWidget*>(vmax_), static_cast<QWidget*>(take_range_)})
        w->setVisible(on);
    bool a = false, b = false;
    const double lo = vmin_->text().toDouble(&a), hi = vmax_->text().toDouble(&b);
    const bool log = log_->isChecked() && fixed_of_ == fixed_key("");
    const bool order = a && b && !(hi > lo);
    vmin_->setStyleSheet(!a || (log && !(lo > 0)) ? "color: #c62828" : "");
    vmax_->setStyleSheet(!b || order || (log && !(hi > 0)) ? "color: #c62828" : "");
}

void ExploreControls::range_from(double lo, double hi, bool log) {
    auto text = [&](double v) { return QString::number(log ? std::pow(10.0, v) : v, 'g', 6); };
    vmin_->setText(text(lo));
    vmax_->setText(text(hi));
}

void ExploreControls::schedule_render(int ms) {
    if (render_pending_) return;
    render_pending_ = true;
    QTimer::singleShot(ms, this, [this] {
        render_pending_ = false;
        render();
    });
}

// Make fast-read copies: beside the z-slices of an output one of which had to read a whole grid file
void ExploreControls::copies_sync() {
    const bool queued = current_ && copies_queued_.count(current_->root);
    copies_btn_->setText(queued ? "Fast-read copies queued" : "Make fast-read copies");
    copies_btn_->setEnabled(!queued);
    copies_btn_->setVisible(queue_job && current_ && slow_outputs_.count(current_->root) && current_->has("density") &&
                            axis_->currentIndex() == 2 && hires_data().empty());
}

// the contour lines traced again (another part of the map shown, more or fewer levels): at once, or when those asked
// for before are drawn (a wheel's steps follow each other faster than some maps' lines are traced); those are given up
// when they take longer than kLinesWait
void ExploreControls::lines_again() {
    lines_stale_ = true;
    if (!lines_timer_->isActive()) lines_timer_->start(drawn_serial_ < serial_ || lines_pending() ? kLinesWait : 10);
}

namespace { std::string pic_key(const MapRequest& q); }

void ExploreControls::render() {
    lines_stale_ = false;
    lines_timer_->stop();
    if (building_ || !current_ || field_->count() == 0) return;
    thickness_follow();
    // the Range of the field shown, or of its comparison
    const bool compared = !v3d_->shown() && !grid_->shown() && !zoom_->shown() && hires_data().empty() &&
                          compare_->currentIndex() > 0;
    const std::string range_of = compared ? compared_as() : std::string();
    show_fixed(range_of);
    range_boxes();
    save_tips();
    copies_sync();
    if (v3d_->shown()) {                  // the 3D view in the map's place: its planes / volume follow the controls
        answer_at("3d");
        v3d_->follow();
        return;
    }
    if (grid_->shown()) {                 // its panels: at this slice, in these colours, range and smoothing
        const GridFollow now = map_now(), was = grid_follow_.value_or(now);
        grid_follow_ = now;
        if (was.out->root == now.out->root && was.field == now.field && was.component == now.component) grid_->refresh();
        else grid_->follow(was.out, was.field, was.component);
        return;
    }
    answer_at(current_->root + "|" + std::to_string(axis_->currentIndex()) + "|" + std::to_string(index_->value()) + "|" +
              hires_data());
    const ZoomStep* step = zoom_->step();
    if (const auto z = zoom_->shown(); z && !zoom_matches(*z)) {
        const bool drawn = z == zoom_drawn_.lock(), own = step && step->shot == z;       // (not drawn: it has just ended)
        const bool along = (drawn || zoom_->of_step_shown()) && z->out == current_ && z->region.axis == axis_->currentIndex() &&
                           hires_data().empty();
        if (along && own) keep_zoom(*z, "");      // another slice of the output: the window stays
        else if (!drawn && own) zoom_->stand_back();
        zoom_->show(nullptr, along ? "" : "Zoom left: the output or slice changed");
        if (along && own) carry_zoom();
        return;                           // (show has drawn the slice)
    }
    if (step && !step->shot && step->base && !zoom_->shown() && hires_data().empty() && zoom_matches(*step->base)) {
        zoom_->show(step->base);          // a part of an evaluated zoom, on its slice again
        return;
    }
    zoom_drawn_ = zoom_->shown();
    MapRequest q;
    q.serial = ++serial_;
    q.out = current_;
    q.zoom = zoom_->shown();
    q.field = ss(field_->currentData().toString());
    q.component = component_name();
    q.gradient = gradient();
    q.axis = current_->dim == 2 ? 2 : axis_->currentIndex();
    q.index = index_->value();
    q.thickness = thickness_->isEnabled() ? thickness_->value() : 1;
    q.smooth_mpc = smoothing();
    q.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
    q.cmap = ss(cmap_->currentData().toString());
    q.log = log_->isChecked();
    q.symmetric = current_->diverging(q.field, q.component);
    q.clip = clip_->value();
    q.arrows = vectors_->isEnabled() && vectors_->isChecked();
    q.contours = contours_->isEnabled() && contours_->isChecked();
    q.detail = detail_->value();
    const QSize px = view_->canvas->target_pixels();
    q.target = std::max<int64_t>(64, std::max(px.width(), px.height()));
    const auto v = view_->canvas->view();
    q.view = {v[0], v[1], v[2], v[3]};
    q.geom = view_->canvas->geom();
    q.other = compared_output();
    q.compare_mode = compared_as();
    q.hires = hires_data();
    if (!q.hires.empty()) {
        q.other.reset();
        q.zoom.reset();
        q.arrows = false;
        q.thickness = 1;
        q.smooth3d = false;
        q.hires_central = !hires_central_->isHidden() && hires_central_->isChecked();
        if (ex::is_stack(q.hires) && current_->dim == 3) {      // the stack's plane; 'index' the grid cell holding it
            try {
                q.stack_index = index_->value();
                q.index = ex::stack_grid_index(*current_, q.hires, q.stack_index, q.axis);
                int64_t n = 0;
                for (auto b : ex::open_stack(q.hires)->done()) n += b;
                q.written = n;
            } catch (const std::exception&) {
            }
        } else {                                 // the grid cell holding the plane (the overlays' slice)
            try {
                const auto v = read_json_file(q.hires);
                if (v && v->is_object()) {
                    const auto& d = v->as_object();
                    const std::string ax = d.contains("axis") ? json_str(d.at("axis")) : "z";
                    q.axis = ax == "x" ? 0 : ax == "y" ? 1 : 2;
                    const double c = d.contains("center") ? json_num(d.at("center")) : 0.0;
                    const auto lo = current_->lo(), len = current_->length();
                    q.index = std::clamp<int64_t>(int64_t(std::floor((c - lo[size_t(q.axis)]) / len[size_t(q.axis)] *
                                                                     double(current_->n))), 0, current_->n - 1);
                }
            } catch (const std::exception&) {
            }
        }
    }
    if (q.other && !q.zoom) q.gradient = current_->shared_gradient(*q.other, q.field, q.gradient);
    q.vectors = component_->currentData().toString() == ex::kVectors && !(q.other && !q.zoom);      // (a comparison: of their length)
    if (q.vectors) q.arrows = false;
    if (!range_timer_->isActive()) range_asked_ = range_now(pic_key(q) != pic_key_);      // (a map being moved keeps its colours)
    q.range_mode = range_asked_.first == "fixed" ? auto_range_ : range_asked_.first;
    q.range_view = range_asked_.second;
    if (range_asked_.first == "fixed") q.fixed = fixed_range(range_of).use(q.log && !compared);
    class_look(q, compared);
    // whether the plane is a long read: asked BEFORE the background load starts (which makes it count as quick)
    const bool coarse_first = q.hires.empty() && wants_grid_preview(q) && !(StackAhead::grid(q) && ahead_->ready(q));
    maybe_load_full(q);                   // BEFORE the map's own read: a z-plane of it then waits for this load
    worker_->submit(q);
    stack_want_.reset();
    if (ex::is_stack(q.hires) && q.stack_index >= 0) stack_preview(q);
    else if (coarse_first) grid_preview(q);
    // the busy line, once the map takes a moment
    const uint64_t s = q.serial;
    QTimer::singleShot(300, this, [this, s] {
        if (drawn_serial_ < s && serial_ == s) {
            view_->busy->setText("Reading the map…");
            view_->busy->adjustSize();
            view_->busy->show();
        }
    });
}

namespace {
std::pair<std::string, std::string> map_labels(const MapResult& r);
std::string map_family(const MapResult& r);
int64_t slab_grid(const MapResult& r);
int64_t slab_cells(const MapResult& r);
double slice_centre(const MapResult& r);
std::string map_title(const MapResult& r, bool html);
}

void ExploreControls::voids_redraw() {
    if (!shown_ || grid_->shown()) return;
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    // on a zoom the overlays are made for the slice map's picture, placed where it lies in the zoom's
    const auto frame = map_frame(r);
    if (frame)
        view_->canvas->set_overlay_frame(QRectF((*frame)[0], (*frame)[1], (*frame)[2], (*frame)[3]), int(o.n), int(o.n));
    else
        view_->canvas->set_overlay_frame(std::nullopt);
    const double mw = frame ? double(o.n) : double(r.w), mh = frame ? double(o.n) : double(r.h);
    voids_->set_compared(r.compared && !v3d_->shown());
    if (o.dim != 3 || !o.box) {
        view_->canvas->set_voids(std::nullopt);
        show_void();
        view_->canvas->set_critical(crit_->layer(r.req.out, SliceGeom{}, voids_->sigma_now()));      // (none: says why)
        std::optional<SliceGeom> g2;
        if (o.box && o.dim == 2) {               // a 2D run's flow lines: its plane
            SliceGeom g;
            g.axis = 2;
            g.rest = {0, 1};
            const auto lo = o.lo(), len = o.length();
            for (int j = 0; j < 2; j++) g.lo[size_t(j)] = lo[size_t(j)], g.hi[size_t(j)] = lo[size_t(j)] + len[size_t(j)];
            g.n0 = mw, g.n1 = mh;
            g.field = r.req.field;
            g2 = g;
        }
        view_->canvas->set_flow(flow_->layer(g2));
        return;
    }
    SliceGeom g;
    g.axis = r.req.axis;
    for (int a = 0, k = 0; a < 3; a++)
        if (a != g.axis) g.rest[size_t(k++)] = a;
    const auto lo = o.lo(), len = o.length();
    g.position = slice_centre(r);
    g.half = 0.5 * double(slab_cells(r)) * o.cell(g.axis, slab_grid(r));
    for (int j = 0; j < 2; j++) {
        g.lo[size_t(j)] = lo[size_t(g.rest[size_t(j)])];
        g.hi[size_t(j)] = lo[size_t(g.rest[size_t(j)])] + len[size_t(g.rest[size_t(j)])];
    }
    g.n0 = mw, g.n1 = mh;
    g.field = r.req.field, g.family = map_family(r);
    g.smooth_mpc = r.req.smooth_mpc;
    g.smooth3d = r.req.smooth3d;
    g.compared = r.compared;
    view_->canvas->set_voids(voids_->layer(g));
    show_void();
    view_->canvas->set_critical(crit_->layer(r.req.out, g, voids_->sigma_now()));   // at the map's smoothing (g.smooth_mpc)
    if (frame) {
        // a zoom or a hi-res plane: its flow lines seeded over what it shows (explore._geometry), in its own frame
        SliceGeom gf = g;
        std::array<double, 2> a0, a1;
        if (r.hires) gf.rest = r.hires->rest, a0 = r.hires->e0, a1 = r.hires->e1;
        else gf.rest = r.req.zoom->region.rest, a0 = r.req.zoom->region.a0, a1 = r.req.zoom->region.a1;
        gf.lo = {a0[0], a1[0]};
        gf.hi = {a0[1], a1[1]};
        gf.n0 = double(r.w), gf.n1 = double(r.h);
        view_->canvas->set_flow(flow_->layer(gf), true);
    } else {
        view_->canvas->set_flow(flow_->layer(g));
    }
    if (flow_->busy() && flow_->shows_lines() && !first_look_)
        first_look_ = std::chrono::steady_clock::now();     // (the last flow lines over it while its own are made)
}

namespace {
std::string pic_key(const MapRequest& q) {       // a picture's frame: the view zoom's fractions carry over within it
    char b[64];
    std::snprintf(b, sizeof b, "|%d|%p", q.axis, static_cast<const void*>(q.zoom.get()));
    return (q.out ? q.out->root : std::string()) + '|' + q.hires + b;
}
std::string pic_key(const MapResult& r) {
    return pic_key(r.req);
}
}  // namespace

// whether a stack picture of 'q' (a quick preview, or 'full') goes on screen while the slices are scrolled: only if it
// is no farther from the plane asked for last than the one shown (a full one replaces the same plane's preview)
bool ExploreControls::stack_draws(const MapRequest& q, bool full) const {
    const std::string key = StackAhead::scroll_key(q);
    const int64_t j = q.stack_index;
    if (!stack_want_ || stack_want_->key != key) return full && !previewing_;   // not the stack scrolled now
    if (!stack_drawn_ || stack_drawn_->key != key) return true;
    const int64_t t = stack_want_->k, s = stack_drawn_->k;
    if (std::llabs(j - t) != std::llabs(s - t)) return std::llabs(j - t) < std::llabs(s - t);
    return j == s && full && !stack_drawn_->full;
}

// a stack's plane asked for: the read-ahead window moves to it at once, and when it is not made yet a quick
// block-averaged picture of it is made by the preview worker while the full one is
void ExploreControls::stack_preview(const MapRequest& q) {
    ahead_->want(q);
    if (q.zoom || q.other || grid_->shown() || v3d_->shown()) return;
    stack_want_ = StackShown{StackAhead::scroll_key(q), q.stack_index, false};
    if (ahead_->ready(q)) return;
    MapRequest p = q;
    p.preview = true;
    p.max_side = kStackPreviewSide;
    p.arrows = p.contours = false;
    if (stack_range_ && std::get<0>(*stack_range_) == StackAhead::range_key(q))
        p.preview_range = std::pair<double, double>{std::get<1>(*stack_range_), std::get<2>(*stack_range_)};
    preview_worker_->submit(p);
}

namespace {
// the coarse levels a preview may come from (LAMINA_PREVIEW_LEVELS, comma-separated: tests, tiny grids' copies)
const std::vector<int>& preview_levels() {
    static const std::vector<int>* v = [] {
        auto* out = new std::vector<int>();
        if (const char* e = std::getenv("LAMINA_PREVIEW_LEVELS"); e && *e) {
            std::stringstream ss(e);
            for (std::string t; std::getline(ss, t, ',');)
                if (!t.empty()) out->push_back(std::atoi(t.c_str()));
        }
        if (out->empty()) *out = kCoarseLevels;
        return out;
    }();
    return *v;
}
}  // namespace

// a grid map whose full plane is a long read (ex::plane_ready: a z-plane of a large grid that no cache holds) and that
// has a coarse copy (ex::preview_output): a plain map only (explore.py _maybe_preview)
bool ExploreControls::wants_grid_preview(const MapRequest& q) const {
    if (!q.out || q.other || q.zoom || (q.smooth3d && q.smooth_mpc > 0) || grid_->shown() || v3d_->shown() ||
        zoom_->shown())
        return false;
    const int64_t min_bytes = preview_min_bytes();
    try {
        const auto ready = [&](const std::string& field, const std::string& gradient, const std::string& component) {
            return ex::plane_ready(*q.out, field, q.axis, q.index, gradient, min_bytes, component);
        };
        if (q.vectors ? ready(q.field, q.gradient, "") && (!ex::mass_weighted(*q.out, q.field) || ready("density", "stored", ""))
                      : ready(q.field, q.gradient, q.component))
            return false;
        const auto c = ex::preview_output(q.out, q.field, q.gradient, preview_levels());
        return c && (min_bytes < ex::kPreviewMinBytes || ex::preview_sooner(*q.out, *c, q.field, q.gradient));
    } catch (const std::exception&) {
        return false;
    }
}

// ... drawn meanwhile from the coarse copy by the preview worker (its plane and slab scaled to the copy's cells, no
// arrows over it or contours, the full map's colours when its range is known already)
void ExploreControls::grid_preview(const MapRequest& q) {
    std::shared_ptr<const ex::OutputSet> c;
    try {
        c = ex::preview_output(q.out, q.field, q.gradient, preview_levels());
    } catch (const std::exception&) {
        return;
    }
    if (!c || c->n <= 0 || q.out->n <= 0) return;
    MapRequest p = q;
    p.out = c;
    p.preview_of = q.out;
    p.preview_index = q.index, p.preview_thickness = q.thickness;
    p.index = q.index * c->n / q.out->n;
    p.thickness = std::max<int64_t>(1, q.thickness * c->n / q.out->n);
    p.arrows = p.contours = false;
    if (auto v = kept_cube_range(q)) p.preview_range = v;
    preview_worker_->submit(p);
}

// a grid map's coarse preview in: drawn while the map it stands in for is still being read (and nothing newer took the
// view meanwhile); the picture only: the readout, Save and zoom wait for the full plane
void ExploreControls::grid_preview_drawn(std::shared_ptr<MapResult> r) {
    const MapRequest& q = r->req;
    if (q.serial != serial_ || drawn_serial_ >= q.serial || grid_->shown() || v3d_->shown() || zoom_->shown()) return;
    const ex::OutputSet& o = *q.preview_of;
    const ex::OutputSet& c = *q.out;
    MapRequest full = q;
    full.out = q.preview_of;
    full.index = q.preview_index, full.thickness = q.preview_thickness;
    const std::string pk = pic_key(full);
    const bool keep = pk == pic_key_ && (shown_ || previewing_);
    previewing_ = true;
    if (!first_look_) first_look_ = std::chrono::steady_clock::now();
    coarse_n_ = c.n;
    stack_drawn_.reset();
    shown_.reset();
    int rest[2] = {0, 1};
    for (int a = 0, k = 0; a < 3; a++)
        if (a != q.axis) rest[k++] = a;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[rest[0]]));
    axes.y_name = QString(QChar("xyz"[rest[1]]));
    if (c.box) {
        const auto lo = c.lo(), len = c.length();
        axes.unit = "Mpc";
        axes.x0 = lo[size_t(rest[0])], axes.x1 = lo[size_t(rest[0])] + len[size_t(rest[0])];
        axes.y0 = lo[size_t(rest[1])], axes.y1 = lo[size_t(rest[1])] + len[size_t(rest[1])];
    } else {
        axes.unit = "cells";
        axes.x0 = 0, axes.x1 = double(o.n), axes.y0 = 0, axes.y1 = double(o.n);
    }
    axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep, true);
    pic_key_ = pk, pic_w_ = r->w, pic_h_ = r->h;
    if (!keep && !carry_view_ && zoom_->step()) carry_view_ = zoom_->step()->at;
    if (carry_view_ && q.preview_of == current_) magnify_carried();
    view_->canvas->set_contours({}, {});
    view_->canvas->set_prepared(r->prep);
    show_arrows(*r);
    view_->canvas->set_overlay_frame(std::nullopt);
    view_->canvas->set_voids(std::nullopt);
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    contour_count_->clear();
    const std::string bar = map_labels(*r).second;
    const bool log = q.log;
    view_->colorbar->set(q.cmap, r->lo, r->hi, qs(screen_bar_label(bar, log)), log, r->nodata);
    MapResult whole;                             // (the map it stands in for)
    whole.req = full;
    whole.shown_field = r->shown_field;
    view_->title->setText(qs(map_title(whole, true) + " · <i>coarse preview</i>"));
    view_->readout->setText(" ");
}

// a stack's quick preview in: the picture and where it is; values, Save and zoom wait for the full plane
void ExploreControls::preview_drawn(std::shared_ptr<MapResult> r, uint64_t) {
    if (r->req.preview_of) {
        grid_preview_drawn(std::move(r));
        return;
    }
    if (grid_->shown() || v3d_->shown() || zoom_->shown() || !r->hires) return;
    if (!stack_draws(r->req, false)) return;     // scrolling fast: the slider has moved on meanwhile
    const std::string pk = pic_key(*r);
    const bool keep = pk == pic_key_ && (shown_ || previewing_);
    previewing_ = true;
    coarse_n_ = 0;
    stack_drawn_ = StackShown{StackAhead::scroll_key(r->req), r->req.stack_index, false};
    shown_.reset();
    const auto& g = *r->hires;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[g.rest[0]]));
    axes.y_name = QString(QChar("xyz"[g.rest[1]]));
    axes.unit = "Mpc";
    axes.x0 = g.e0[0], axes.x1 = g.e0[1], axes.y0 = g.e1[0], axes.y1 = g.e1[1];
    axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep, true);
    pic_key_ = pk, pic_w_ = r->w, pic_h_ = r->h;
    view_->canvas->set_contours({}, {});
    view_->canvas->set_prepared(r->prep);
    show_arrows(*r);
    view_->canvas->set_overlay_frame(std::nullopt);
    view_->canvas->set_voids(std::nullopt);
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    contour_count_->clear();
    const std::string bar = map_labels(*r).second;
    const bool log = r->req.log;
    view_->colorbar->set(r->req.cmap, r->lo, r->hi, qs(screen_bar_label(bar, log)), log, r->nodata);
    view_->title->setText(qs(map_title(*r, true) + " · <i>coarse preview</i>"));
    view_->readout->setText(" ");
}

void ExploreControls::show_lines(const MapResult& r) {
    view_->canvas->set_contours(r.layers, r.labels);
    view_->canvas->set_prepared(r.prep);
    if (r.lines)
        contour_count_->setText(QString::number(r.lines->levels.size()) + (r.lines->levels.size() == 1 ? " line" : " lines"));
    else if (r.contours_pending)
        contour_count_->setText("tracing…");
    else
        contour_count_->clear();
}

// the contour lines of the map shown, traced after it (MapWorker): onto the canvas and the colour bar's marks
void ExploreControls::lines_drawn(std::shared_ptr<MapResult> r, uint64_t serial) {
    (void)serial;
    if (r != shown_ || grid_->shown() || v3d_->shown()) return;    // another picture on the screen by now
    show_lines(*r);
    lines_count_++;
    if (r->contours_pending && !first_look_) first_look_ = std::chrono::steady_clock::now();     // (the quick lines)
    if (lines_stale_) lines_timer_->start(0);      // (the view has moved on since: the lines of what it shows now)
    const std::string bar = map_labels(*r).second;
    const bool log = r->log_scale;
    view_->colorbar->set(map_colours(*r), r->lo, r->hi, qs(screen_bar_label(bar, log)), log,
                         r->nodata, r->marks);
}

bool ExploreControls::lines_pending() const { return shown_ && shown_->contours_pending; }

// the map shown with its contour lines still to come, as a saved figure or a test needs them: traced here, now
void ExploreControls::finish_lines() {
    if (grid_->shown()) grid_->finish_lines();
    QElapsedTimer t;
    for (t.start(); shown_ && shown_->arrows_pending && !v3d_->shown() && t.elapsed() < 60000; QThread::msleep(1))
        QApplication::processEvents(QEventLoop::AllEvents, 5);
    if (!shown_ || !shown_->contours_pending || v3d_->shown()) return;
    // the worker traces them when no newer map was asked for: its lines waited for, not traced a second time here
    t.start();
    while (shown_ && shown_->contours_pending && t.elapsed() < 60000 &&
           (worker_->lines_coming() == drawn_serial_ || t.elapsed() < 2)) {
        QApplication::processEvents(QEventLoop::AllEvents, 5);
        QThread::msleep(1);
    }
    if (!shown_ || !shown_->contours_pending) return;
    static const bool times = std::getenv("LAMINA_CONTOUR_TIMES") != nullptr;
    if (times) std::fprintf(stderr, "contours: traced by finish_lines (coming %llu, drawn %llu, asked %llu)\n", (unsigned long long)worker_->lines_coming(), (unsigned long long)drawn_serial_, (unsigned long long)serial_);
    if (auto part = trace_contours(*shown_, shown_->req)) part->apply(*shown_);
    lines_drawn(shown_, drawn_serial_);
}

void ExploreControls::show_arrows(const MapResult& r) {
    if (r.vectors) view_->canvas->set_vectors(vectors_of(r), r.vector_arrows, r.req.view, r.prep);
    else if (r.arrows) view_->canvas->set_arrows(arrow_layer(*r.arrows, r.req), r.prep);
    else view_->canvas->set_arrows(std::nullopt);
}

void ExploreControls::drawn(std::shared_ptr<MapResult> r, uint64_t serial) {
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    provisional_ = false;
    if (drawn_serial_ == serial_) view_->busy->hide();
    if (grid_->shown() || v3d_->shown()) return;   // a map in flight when the grid or 3D was shown: they keep the picture
    const bool stack = ex::is_stack(r->req.hires) && r->req.stack_index >= 0;
    if (serial < serial_ && (stack ? !stack_draws(r->req, true) : previewing_))
        return;                           // the preview of a newer plane (or one nearer it) stays
    const bool was_preview = previewing_;
    previewing_ = false;
    if (stack) {
        stack_drawn_ = StackShown{StackAhead::scroll_key(r->req), r->req.stack_index, true};
        stack_range_ = std::make_tuple(StackAhead::range_key(r->req), r->lo, r->hi);
    } else {
        stack_drawn_.reset();
        // a plane of the grid itself: its neighbours made ahead (the window moves with it; another field, colours or
        // axis starts a new one)
        // (a map in its own colours for now: not until it is drawn in the cube's, which the planes ahead take)
        if (StackAhead::grid(r->req) && !v3d_->shown() && !r->provisional && !std::getenv("LAMINA_NO_GRID_AHEAD"))
            ahead_->want(r->req);
    }
    if (loader_ && loader_->idle()) preload_next();
    if (r->provisional) {
        provisional_ = true;
        if (!first_look_) first_look_ = std::chrono::steady_clock::now();
    }
    ranges_ahead(r->req, r->provisional);
    if (!r->provisional) overlays_ahead_->start(2000);
    for (const auto& root : ex::take_whole_reads()) slow_outputs_.insert(root);
    copies_sync();
    const std::string pk = pic_key(*r);
    const bool keep_view = (shown_ || was_preview) && pk == pic_key_ && ((pic_w_ == r->w && pic_h_ == r->h) || was_preview);
    pic_key_ = pk, pic_w_ = r->w, pic_h_ = r->h;
    // the same map, its view moved: the lines on it stay until those for the part shown now are traced
    const std::shared_ptr<MapResult> before =
        shown_ && keep_view && r->contours_pending && shown_->req.contours && !shown_->provisional && !r->provisional &&
                same_map(r->req, shown_->req) ? shown_ : nullptr;
    if (before) r->marks = before->marks;
    shown_ = r;
    const ex::OutputSet& o = *r->req.out;
    int rest[2] = {0, 1};
    if (o.dim == 3)
        for (int a = 0, k = 0; a < 3; a++)
            if (a != r->req.axis) rest[k++] = a;
    Axes axes;
    axes.x_name = QString(QChar("xyz"[rest[0]]));
    axes.y_name = QString(QChar("xyz"[rest[1]]));
    if (o.box) {
        const auto lo = o.lo(), len = o.length();
        axes.unit = "Mpc";
        axes.x0 = lo[size_t(rest[0])], axes.x1 = lo[size_t(rest[0])] + len[size_t(rest[0])];
        axes.y0 = lo[size_t(rest[1])], axes.y1 = lo[size_t(rest[1])] + len[size_t(rest[1])];
    } else {
        axes.unit = "cells";
        axes.x0 = 0, axes.x1 = double(o.n), axes.y0 = 0, axes.y1 = double(o.n);
    }
    axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    if (const auto& z = r->req.zoom) {               // the zoom's region
        axes.x0 = z->region.a0[0], axes.x1 = z->region.a0[1];
        axes.y0 = z->region.a1[0], axes.y1 = z->region.a1[1];
    }
    if (const auto& g = r->hires) {                  // the hi-res plane's own frame, its cells as they are (38)
        axes.x_name = QString(QChar("xyz"[g->rest[0]]));
        axes.y_name = QString(QChar("xyz"[g->rest[1]]));
        axes.unit = "Mpc";
        axes.x0 = g->e0[0], axes.x1 = g->e0[1], axes.y0 = g->e1[0], axes.y1 = g->e1[1];
    }
    if (!before) view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep_view, true);
    drawn_count_++;
    // the part of it that the zoom's step shows
    if (const ZoomStep* s = zoom_->step(); s && !keep_view && !carry_view_ && !(s->shot && s->shot == zoom_->shown())) carry_view_ = s->at;
    if (carry_view_ && r->req.out == current_ && r->req.zoom == zoom_->shown()) magnify_carried();
    // the contour lines (made by the worker; or still to come: lines_drawn) and, where they fit the canvas still, the
    // picture shrunk and the lines stroked there
    if (before) view_->canvas->set_prepared(r->prep);
    else show_lines(*r);
    const auto& marks = r->marks;
    show_arrows(*r);
    if (r->arrows_pending) arrow_worker_->submit(r);
    voids_redraw();
    const std::string bar = map_labels(*r).second;
    const bool log = r->log_scale;
    view_->colorbar->set(map_colours(*r), r->lo, r->hi, qs(screen_bar_label(bar, log)), log,
                         r->nodata, marks);
    range_first();
    range_boxes();
    if (hover_x_ >= 0) hover(hover_x_, hover_y_);      // the readout of the new map where the mouse is
    std::string title = map_title(*r, true);
    // where the colours do not follow the Range setting
    if (!r->range_note.empty()) title += " · <span style='color:gray'>colours: " + r->range_note + "</span>";
    else if (r->req.range_mode == "cube" && !r->cube_range && !r->req.fixed && !r->req.zoom)
        title += " · <span style='color:gray'>colours: this slice's range</span>";
    if (!r->note.empty()) title += " · <span style='color:gray'>" + r->note + "</span>";
    view_->title->setText(qs(title));
    if (serial == serial_) range_follow();
    if (!keep_view) sync_line();
}

std::shared_ptr<const ZoomShot> ExploreControls::drawn_zoom() const { return shown_ ? shown_->req.zoom : nullptr; }

std::optional<ExploreControls::SliceFrame> ExploreControls::slice_frame() const {
    if (!current_) return std::nullopt;
    SliceFrame f;
    if (!hires_data().empty()) {
        if (!shown_ || !shown_->hires) return std::nullopt;
        f.rest = shown_->hires->rest, f.e0 = shown_->hires->e0, f.e1 = shown_->hires->e1;
        f.n = {shown_->w, shown_->h};
        return f;
    }
    const bool drawn = shown_ && shown_->req.out == current_ && !shown_->req.zoom && !shown_->hires;
    f.n = drawn ? std::array<int64_t, 2>{shown_->w, shown_->h} : std::array<int64_t, 2>{map_cells(), map_cells()};
    if (current_->dim == 3) f.rest = rest_of(axis_->currentIndex());
    const auto lo = current_->lo(), len = current_->length();
    const auto ends = [&](int a) {
        const double l = current_->box ? lo[size_t(a)] : 0.0;
        return std::array<double, 2>{l, l + (current_->box ? len[size_t(a)] : double(current_->n))};
    };
    f.e0 = ends(f.rest[0]), f.e1 = ends(f.rest[1]);
    return f;
}

void ExploreControls::failed(const std::string& why, bool no_columns, uint64_t serial) {
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    if (serial == serial_) view_->busy->hide();
    shown_.reset();
    previewing_ = false;
    pic_key_.clear();
    if (!grid_->shown() && !v3d_->shown()) view_->title->setText(qs(asked_title()));
    view_->readout->setText(" ");
    view_->canvas->clear(qs(why));
    view_->colorbar->clear();
    if (status) status(why);
    // a cut that needs the stack's column copy: the button that queues it (choice 43)
    const std::string data = hires_data();
    if (ex::is_stack(data) && no_columns) {
        columns_for_ = data.substr(std::string(ex::kStackPrefix).size());
        columns_btn_->setVisible(bool(queue_job));
    }
}

void ExploreControls::hover(int x, int y) {
    hover_x_ = x, hover_y_ = y;
    if (grid_->shown()) {
        const std::string t = grid_->readout(x, y);
        view_->readout->setText(t.empty() ? " " : qs(t));
        return;
    }
    const int64_t n1 = shown_ ? shown_->plane.n1 : 0;
    if (!shown_ || x < 0 || y < 0 || x >= shown_->plane.n0 || y >= n1) {
        view_->readout->setText(" ");
        return;
    }
    const auto& r = *shown_;
    const int64_t i = x, j = n1 - 1 - y;
    const double v = r.plane.v[size_t(i * n1 + j)];
    const ex::OutputSet& o = *r.req.out;
    int rest[2] = {0, 1};
    if (o.dim == 3)
        for (int a = 0, k = 0; a < 3; a++)
            if (a != r.req.axis) rest[k++] = a;
    double lo0 = o.box ? o.lo()[size_t(rest[0])] : 0.0, lo1 = o.box ? o.lo()[size_t(rest[1])] : 0.0;
    if (r.req.zoom) lo0 = r.req.zoom->region.a0[0], lo1 = r.req.zoom->region.a1[0];
    const double cell1 = r.cell1 > 0 ? r.cell1 : r.cell;
    if (r.hires) lo0 = r.hires->e0[0], lo1 = r.hires->e1[0], rest[0] = r.hires->rest[0], rest[1] = r.hires->rest[1];
    char b[256];
    const bool named = ex::is_class_part(r.req.component) && r.shown_field == r.req.field && !r.compared;
    std::string cell;
    if (r.hires) {
        std::snprintf(b, sizeof b, "%s (%lld, %lld)", r.hires->stack.empty() ? "hi-res pixel" : "stack cell", (long long)i, (long long)j);
        cell = b;
    } else if (r.plane.n0 == o.n && n1 == o.n && !r.req.zoom) {  // the output's own cells (not a coarser map, nor a zoom)
        int64_t ijk[3] = {i, j, 0};
        if (o.dim == 3) ijk[r.req.axis] = r.req.index, ijk[rest[0]] = i, ijk[rest[1]] = j;
        std::snprintf(b, sizeof b, "cell (%lld, %lld%s", (long long)ijk[0], (long long)ijk[1],
                      o.dim == 3 ? (", " + std::to_string(ijk[2]) + ")").c_str() : ")");
        cell = b;
    }
    std::string t = readout_text("xyz"[rest[0]], lo0 + (double(i) + 0.5) * r.cell, "xyz"[rest[1]], lo1 + (double(j) + 0.5) * cell1,
                                 bool(o.box), cell, value_text(v, named ? r.req.component : "", o.dim, r.log_scale));
    // the void and the critical point under the mouse (image pixel centres, as the overlays are drawn)
    const auto mp = to_map_px(x + 0.5, y + 0.5);
    for (const std::string& extra : {voids_->hover_text(mp[0], mp[1]), crit_->hover_text(mp[0], mp[1])})
        if (!extra.empty()) t += "      " + extra;
    view_->readout->setText(qs(t));
}

void ExploreControls::server_click(int x, int y, bool in_void) {
    const int64_t n1 = shown_ ? shown_->plane.n1 : 0;
    if (!shown_ || grid_->shown() || x < 0 || y < 0 || x >= shown_->plane.n0 || y >= n1) return;
    const auto& r = *shown_;
    const auto o = r.req.out;
    if (!o->box) return;                            // (no position in Mpc to ask about)
    const auto region = !need_ ? nullptr : need_->at.empty() ? need_->then : need_->region;       // (it waits on)
    if (in_void && !server_->has(o.get())) {        // (the void alone is meant: no tessellation is asked for)
        drop_answer();
        if (region) need_ = Need{o, "", region, nullptr}, say_need();
        return;
    }
    const int64_t i = x, j = n1 - 1 - y;
    const double v = r.plane.v[size_t(i * n1 + j)];
    int rest[2] = {0, 1};
    if (o->dim == 3)
        for (int a = 0, k = 0; a < 3; a++)
            if (a != r.req.axis) rest[k++] = a;
    double lo0 = o->lo()[size_t(rest[0])], lo1 = o->lo()[size_t(rest[1])];
    if (r.req.zoom) lo0 = r.req.zoom->region.a0[0], lo1 = r.req.zoom->region.a1[0];
    if (r.hires) lo0 = r.hires->e0[0], lo1 = r.hires->e1[0], rest[0] = r.hires->rest[0], rest[1] = r.hires->rest[1];
    const double cell1 = r.cell1 > 0 ? r.cell1 : r.cell;
    std::vector<double> pt(size_t(o->dim));
    if (o->dim == 3) {
        pt[size_t(r.req.axis)] = r.hires ? r.hires->center      // the hi-res plane's own position
                                         : slice_centre(r);
        pt[size_t(rest[0])] = lo0 + (double(i) + 0.5) * r.cell;
        pt[size_t(rest[1])] = lo1 + (double(j) + 0.5) * cell1;
    } else {
        pt[0] = lo0 + (double(i) + 0.5) * r.cell, pt[1] = lo1 + (double(j) + 0.5) * cell1;
    }
    std::string what;
    if (r.hires) {
        what = std::string(r.hires->stack.empty() ? "hi-res pixel" : "stack cell") + " (" + std::to_string(i) + ", " +
               std::to_string(j) + ")";
    } else if (r.req.zoom) {
        what = std::string(r.req.zoom->exact ? "zoom cell" : "zoom pixel") + " (" + std::to_string(i) + ", " + std::to_string(j) + ")";
    } else {
        int64_t ijk[3] = {i, j, 0};
        if (o->dim == 3) ijk[r.req.axis] = r.req.index * slab_grid(r) / o->n, ijk[rest[0]] = i, ijk[rest[1]] = j;
        what = "cell (" + std::to_string(ijk[0]) + ", " + std::to_string(ijk[1]) +
               (o->dim == 3 ? ", " + std::to_string(ijk[2]) : std::string()) + ")";
    }
    const std::string val = ex::is_class_part(r.req.component) && r.shown_field == r.req.field && !r.compared
                                ? ex::class_words(v, r.req.component, o->dim) : QString::number(v, 'g', 5).toStdString();
    asked_++;
    need_ = Need{o, "<b>" + what + "</b>: " + val + ". ", [this, pt] {
        answering_ = true;
        const uint64_t asked = ++asked_;
        view_->under->say("Reading the streams…");
        server_->query(pt, [this, pt, asked](std::shared_ptr<PointFields> f) {
            if (asked == asked_) answered(pt, f);
        });
    }, region};
    meet_need();
}

void ExploreControls::meet_need() {
    if (server_->running_for(need_->out.get())) {
        const auto then = need_->then, region = std::exchange(need_->region, nullptr);
        if (need_->at.empty()) drop_answer();        // (a zoom says how it goes itself)
        then();
        if (region) region();
        return;
    }
    say_need();
    if (!server_->load_then(need_->out, [] {}) && server_->phase() != "starting") server_->open_group();
    else if (need_) say_need();                     // (server_->started, when it is loaded: here again)
}

void ExploreControls::say_need() {
    const ex::OutputSet& o = *need_->out;
    const auto r = server_->remedy(o);
    const bool streams = !need_->at.empty();
    std::string line;
    if (server_->phase() == "starting") {
        line = server_->has(&o) ? server_->state_text() : "Loading…";
        line[0] = char(std::tolower(static_cast<unsigned char>(line[0])));
        line = "Tessellation: " + line;
    } else if (!r.missing.empty()) {
        line = (streams ? "No streams here: " : "No point values: ") + r.missing + " not found";
    } else {
        line = std::string(streams ? "The streams here need" : "Point values need") + " the tessellation";
    }
    view_->under->say(qs(need_->at + line), qs(r.button));
}

void ExploreControls::show_void() {
    const bool grid = grid_->shown();
    view_->canvas->set_void_mark(shown_ && !grid && !v3d_->shown() ? voids_->mark() : std::nullopt);
    view_->under->set_void(grid ? QString() : qs(voids_->line()));
}

// the axis of the slices to go through; one hi-res plane is left for the grid's slices along its own
int ExploreControls::slices_axis() {
    if (stack_shown_.empty() && !hires_data().empty() && shown_) {
        const int axis = shown_->req.axis;
        hires_->setCurrentIndex(0);
        axis_->setCurrentIndex(axis);
    }
    return axis_->currentIndex();
}

void ExploreControls::void_centre() {
    const auto centre = voids_->picked_centre();
    if (!centre || !current_ || current_->dim != 3) return;
    const int axis = slices_axis();
    const double mpc = (*centre)[size_t(axis)];
    if (!stack_shown_.empty()) {
        index_->setValue(int(ex::stack_index_at(stack_shown_, mpc, axis)));
        return;
    }
    const double cell = current_->length()[size_t(axis)] / double(current_->n);
    int64_t i = int64_t(std::floor((mpc - current_->lo()[size_t(axis)]) / cell)) % current_->n;
    if (i < 0) i += current_->n;
    index_->setValue(int(i));
}

void ExploreControls::void_close_up() {
    const auto row = voids_->picked_row();
    if (!row || !current_ || !shown_) return;
    if (v3d_->shown()) {
        v3d_->close_up(row);
        return;
    }
    const auto window = v3d_->around(*row);
    if (!window) return;
    const bool stack = !stack_shown_.empty() && shown_->hires, plane = stack_shown_.empty() && !hires_data().empty();
    const auto rest = ex::rest_axes(slices_axis());
    std::array<double, 2> lo, len;                   // the frame of the picture the slice is shown in (Mpc)
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(rest[j]);
        lo[j] = current_->lo()[a], len[j] = current_->length()[a];
        if (!stack) continue;
        const auto& e = j ? shown_->hires->e1 : shown_->hires->e0;
        lo[j] = e[0], len[j] = e[1] - e[0];
    }
    std::array<double, 4> view;                      // moved into the picture where the void lies at its edge
    for (size_t j = 0; j < 2; j++) {
        const size_t a = size_t(rest[j]);
        const double w = std::min(1.0, (window->second[a] - window->first[a]) / len[j]);
        const double at = std::clamp((window->first[a] - lo[j]) / len[j], 0.0, 1.0 - w);
        if (j == 0) view[0] = at, view[2] = at + w;
        else view[1] = 1.0 - at - w, view[3] = 1.0 - at;
    }
    drop_kept_zoom();
    if (std::min(view[2] - view[0], view[3] - view[1]) > 0.95) {     // (a void about as large as its box)
        if (zoom_->at() > 0) go_step(0);
        else view_->canvas->reset_view();
        void_centre();
        return;
    }
    int k = zoom_->at();                             // a step of its own, after the last evaluated one
    while (k > 0 && !zoom_->steps()[size_t(k - 1)].shot) k--;
    zoom_->set_at(k);
    zoom_->add_step(view, nullptr);
    if (plane) {                                     // (another picture: magnified once it is drawn)
        carry_view_ = view;
        sync_line();
    } else show_step();
    void_centre();
}

// the answer under the map belongs to the output and the plane it was asked on: at another place it goes
void ExploreControls::answer_at(const std::string& place) {
    if (place == answer_place_) return;
    answer_place_ = place;
    drop_answer();
    if (place == "3d" || place == "grid") view_->under->fold();
    show_void();
}

void ExploreControls::drop_answer() {
    asked_++;
    answering_ = false;
    need_.reset();
    view_->under->drop_streams();
}

void ExploreControls::answered(std::vector<double> x, std::shared_ptr<PointFields> f) {
    answering_ = false;
    need_.reset();
    const ex::ClickAnswer a = ex::click_answer(x, *f);
    const bool other_cells = current_ && !ex::lattice_elements(*current_).empty();
    view_->under->show_streams(qs(a.title + (other_cells ? " · from Delaunay cells" : "")), a.rows);
}

bool ExploreControls::zoom_matches(const ZoomShot& z) const {
    if (!current_ || z.out != current_) return false;
    const int axis = current_->dim == 2 ? 2 : axis_->currentIndex();
    const int64_t k = thickness_->isEnabled() ? slab_on(current_->n) : 1;
    return current_->dim == 2 || (z.region.axis == axis && z.region.index == index_->value() && z.region.thickness == k);
}

std::optional<std::array<double, 4>> ExploreControls::map_frame(const MapResult& r) const {
    if (!r.req.zoom && !r.hires) return std::nullopt;
    const ex::OutputSet& o = *r.req.out;
    std::array<int, 2> rest;
    std::array<double, 2> a0, a1;
    if (r.hires) rest = r.hires->rest, a0 = r.hires->e0, a1 = r.hires->e1;    // the hi-res plane's own frame
    else rest = r.req.zoom->region.rest, a0 = r.req.zoom->region.a0, a1 = r.req.zoom->region.a1;
    const auto lo = o.lo(), len = o.length();
    const double L0 = o.box ? len[size_t(rest[0])] : double(o.n), L1 = o.box ? len[size_t(rest[1])] : double(o.n);
    const double l0 = o.box ? lo[size_t(rest[0])] : 0.0, l1 = o.box ? lo[size_t(rest[1])] : 0.0;
    const double s0 = a0[1] - a0[0], s1 = a1[1] - a1[0];
    if (!(s0 > 0) || !(s1 > 0)) return std::nullopt;
    // x: rest[0] upward from a0[0]; y: rest[1] downward from a1[1]
    return std::array<double, 4>{(l0 - a0[0]) / s0 * r.w, (a1[1] - (l1 + L1)) / s1 * r.h, L0 / s0 * r.w,
                                 L1 / s1 * r.h};
}

std::array<double, 2> ExploreControls::to_map_px(double x, double y) const {
    if (!shown_) return {x, y};
    const auto f = map_frame(*shown_);
    if (!f) return {x, y};
    const double n = double(shown_->req.out->n);
    return {(x - (*f)[0]) / (*f)[2] * n, (y - (*f)[1]) / (*f)[3] * n};
}

void ExploreControls::dragged(double x0, double y0, double x1, double y1) {
    if (!shown_ || grid_->shown()) return;
    if (zoom_->kind() != "view") {
        evaluate_region(x0, y0, x1, y1, 0);
        return;
    }
    leave_carried();                                // the picture magnified: nothing evaluated again
    stepping_ = true;
    view_->canvas->zoom_to(x0, y0, x1, y1);
    stepping_ = false;
    if (!view_->canvas->view_zoomed()) return view_moved();
    zoom_->add_step(to_slice(view_->canvas->view()), shown_->req.zoom ? zoom_->shown_shot() : nullptr);
    sync_line();
}

void ExploreControls::evaluate_region(double x0, double y0, double x1, double y1, int step) {
    if (!shown_) return;
    if (zoom_->kind() == "exact" && grid_->zoom_exact_running()) {
        zoom_->set_state("A nested zoom is running: cancel it first");
        return;
    }
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    if (r.hires) {                                  // the hi-res slice's region evaluated again, at its own side or more
        hires_dragged(r, x0, y0, x1, y1, step);
        return;
    }
    // whole picture pixels (explore_zoom._dragged): image columns = plane rows, image rows (downward) = plane columns
    const int64_t w = r.w, h = r.h;
    const int64_t c0 = std::clamp<int64_t>(int64_t(std::floor(x0)), 0, w - 1);
    const int64_t c1 = std::clamp<int64_t>(int64_t(std::ceil(x1)) - 1, c0, w - 1);
    const int64_t i0 = std::clamp<int64_t>(int64_t(std::floor(y0)), 0, h - 1);
    const int64_t i1 = std::clamp<int64_t>(int64_t(std::ceil(y1)) - 1, i0, h - 1);
    ex::ZoomRegion z;
    z.axis = o.dim == 2 ? 2 : r.req.axis;
    z.index = r.req.index;
    z.thickness = o.dim != 3 ? 1 : !r.compared ? r.req.thickness : thickness_->isEnabled() ? slab_on(o.n) : 1;     // choice 33: the map's slab
    double lo[2], hi[2];
    if (r.req.zoom) {
        z.rest = r.req.zoom->region.rest;
        lo[0] = r.req.zoom->region.a0[0], hi[0] = r.req.zoom->region.a0[1];
        lo[1] = r.req.zoom->region.a1[0], hi[1] = r.req.zoom->region.a1[1];
    } else {
        if (o.dim == 3)
            for (int a = 0, k = 0; a < 3; a++)
                if (a != z.axis) z.rest[size_t(k++)] = a;
        const auto l = o.lo(), len = o.length();
        for (int j = 0; j < 2; j++) {
            lo[j] = o.box ? l[size_t(z.rest[size_t(j)])] : 0.0;
            hi[j] = lo[j] + (o.box ? len[size_t(z.rest[size_t(j)])] : double(o.n));
        }
    }
    const int64_t r0 = c0, r1 = c1, k0 = h - 1 - i1, k1 = h - 1 - i0;
    z.a0 = {lo[0] + double(r0) / double(w) * (hi[0] - lo[0]), lo[0] + double(r1 + 1) / double(w) * (hi[0] - lo[0])};
    z.a1 = {lo[1] + double(k0) / double(h) * (hi[1] - lo[1]), lo[1] + double(k1 + 1) / double(h) * (hi[1] - lo[1])};
    z.res = zoom_->res();
    // choice 32: the colours of the map as it is drawn (a deeper zoom keeps the first one's)
    std::optional<ZoomColours> colours;
    if (r.req.zoom && r.req.zoom->colours) colours = r.req.zoom->colours;
    else if (!r.req.zoom && !r.compared) colours = colours_of(r);
    zoom_->dragged(r.req.out, z, colours, 0, step);
}

// A rectangle dragged on a hi-res slice (a point-evaluated plane or a stack's): the same zoom as on the grid slice
// holding the plane (exact cell averages or points, at least the slice's own side, up to 4096 per side), shown in
// place of the slice: the menu goes back to the grid slice, at the plane's axis and cell
void ExploreControls::hires_dragged(const MapResult& r, double x0, double y0, double x1, double y1, int step) {
    const ex::OutputSet& o = *r.req.out;
    const ex::HiresGeom& g = *r.hires;
    if (o.dim != 3 || g.axis < 0 || g.axis > 2 || r.compared) {
        if (status) status("This slice can only be magnified: choose Magnify");
        return;
    }
    const int64_t w = r.w, h = r.h;
    if (w <= 0 || h <= 0) return;
    const int64_t c0 = std::clamp<int64_t>(int64_t(std::floor(x0)), 0, w - 1);
    const int64_t c1 = std::clamp<int64_t>(int64_t(std::ceil(x1)) - 1, c0, w - 1);
    const int64_t i0 = std::clamp<int64_t>(int64_t(std::floor(y0)), 0, h - 1);
    const int64_t i1 = std::clamp<int64_t>(int64_t(std::ceil(y1)) - 1, i0, h - 1);
    ex::ZoomRegion z;
    z.axis = g.axis;
    z.rest = g.rest;
    z.thickness = 1;
    const auto l = o.lo(), len = o.length();
    const double L = o.box ? len[size_t(g.axis)] : double(o.n), l0 = o.box ? l[size_t(g.axis)] : 0.0;
    z.index = std::clamp<int64_t>(int64_t(std::floor((g.center - l0) / L * double(o.n))), 0, o.n - 1);
    // image columns = the plane's rows (rest[0], upward from e0[0]); image rows downward = its columns (rest[1])
    const int64_t k0 = h - 1 - i1, k1 = h - 1 - i0;
    const double s0 = g.e0[1] - g.e0[0], s1 = g.e1[1] - g.e1[0];
    z.a0 = {g.e0[0] + double(c0) / double(w) * s0, g.e0[0] + double(c1 + 1) / double(w) * s0};
    z.a1 = {g.e1[0] + double(k0) / double(h) * s1, g.e1[0] + double(k1 + 1) / double(h) * s1};
    const int side = int(std::min<int64_t>(ex::kHiresMaxSide, std::max(g.n0, g.n1)));
    const std::optional<ZoomColours> colours = colours_of(r);
    const std::shared_ptr<const ex::OutputSet> out = r.req.out;     // ('r' may be replaced as the controls change)
    std::vector<ZoomStep> steps = zoom_->steps();   // the zooms so far, as parts of that slice
    const int at = zoom_->at();
    const auto part = [&](double u, double a, double b, size_t k) {
        const size_t d = size_t(g.rest[k]);
        return std::clamp((a + u * (b - a) - (o.box ? l[d] : 0.0)) / (o.box ? len[d] : double(o.n)), 0.0, 1.0);
    };
    for (ZoomStep& s : steps)
        s.at = {part(s.at[0], g.e0[0], g.e0[1], 0), 1 - part(1 - s.at[1], g.e1[0], g.e1[1], 1), part(s.at[2], g.e0[0], g.e0[1], 0),
                1 - part(1 - s.at[3], g.e1[0], g.e1[1], 1)};
    // the controls on the grid slice holding the plane (the zoom is shown only for the slice it was dragged on)
    if (hires_->currentIndex() != 0) hires_->setCurrentIndex(0);
    if (axis_->currentIndex() != z.axis) axis_->setCurrentIndex(z.axis);
    if (index_->value() != z.index) index_->setValue(int(z.index));
    if (thickness_->isEnabled() && thickness_->value() != 1) thickness_->setValue(1);
    zoom_->set_steps(std::move(steps), at);
    sync_line();
    zoom_->dragged(out, z, colours, side, step);
}

bool ExploreControls::zoomed_in() const {
    return !v3d_->shown() && (view_->canvas->view_zoomed() || (grid_->shown() ? on_grid_steps() && grid_at_ > 0 : zoom_->shown() != nullptr));
}

void ExploreControls::whole_slice() {
    if (grid_->shown()) {                        // (the map's own zoom stays behind the figure grid)
        view_->canvas->reset_view();
        go_step(0);
        return;
    }
    drop_kept_zoom();
    if (!zoom_->carrying()) zoom_->cancel();     // (one on its way: it would come back into view)
    if (zoom_->at() > 0) go_step(0);
    else view_->canvas->reset_view();
}

bool ExploreControls::can_step_slice(int delta) const {
    return current_ && current_->dim == 3 && index_->isEnabled() &&
           (delta < 0 ? index_->value() > 0 : index_->value() < index_->maximum());
}

bool ExploreControls::can_step_field(int delta) const {
    const int i = field_->currentIndex() + delta;
    return field_->isEnabled() && field_->currentIndex() >= 0 && i >= 0 && i < field_->count();
}

bool ExploreControls::can_magnify() const { return shown_ && !grid_->shown() && !v3d_->shown(); }

bool ExploreControls::can_zoom_out() const { return can_magnify() && view_->canvas->view_zoomed(); }

void ExploreControls::step_slice(int delta) {
    if (can_step_slice(delta)) index_->setValue(std::clamp(index_->value() + delta, 0, index_->maximum()));
}

void ExploreControls::step_field(int delta) {
    if (can_step_field(delta)) field_->setCurrentIndex(field_->currentIndex() + delta);
}

QWidget* ExploreControls::widget(const std::string& name) const {
    if (name == "zoom_cancel") return view_->line->widget("cancel");
    if (name.rfind("view_", 0) == 0 || name.rfind("step_", 0) == 0) return view_->line->widget(name);
    if (name.rfind("zoom_", 0) == 0) return zoom_->widget(name.substr(5));
    if (name.rfind("view3d_", 0) == 0) return v3d_->widget(name.substr(7));
    if (name.rfind("server_", 0) == 0) return server_->widget(name.substr(7));
    const std::map<std::string, QWidget*> w{
        {"sim", sim_},         {"snap", snap_},         {"prefix", prefix_},       {"field", field_},
        {"component", component_}, {"vectors", vectors_}, {"axis", axis_},       {"index", index_},
        {"position", position_}, {"thickness", thickness_}, {"cmap", cmap_},       {"log", log_},           {"range_mode", range_mode_},
        {"clip", clip_},       {"vmin", vmin_},         {"vmax", vmax_},
        {"take_range", take_range_},
        {"smooth", smooth_},   {"smooth2d", smooth2d_}, {"smooth3d", smooth3d_}, {"ps_gradient", ps_gradient_}, {"contours", contours_},
        {"detail", detail_},   {"compare", compare_},   {"compare_mode", compare_mode_},
        {"hires", hires_},     {"hires_mean", hires_mean_}, {"hires_central", hires_central_}, {"columns", columns_btn_},
        {"copies", copies_btn_}};
    auto it = w.find(name);
    if (it != w.end()) return it->second;
    if (QWidget* v = view_->under->widget(name)) return v;
    if (QWidget* v = voids_->widget(name)) return v;
    if (QWidget* v = flow_->widget(name)) return v;
    if (QWidget* v = grid_->widget(name)) return v;
    if (name.rfind("grid_", 0) == 0) {           // grid_R_C: the table's row R, column C
        int r = -1, c = -1;
        if (std::sscanf(name.c_str(), "grid_%d_%d", &r, &c) == 2 && c >= 0 && c < 5) return grid_->cell(r, c);
    }
    return crit_->widget(name);
}

json::object ExploreControls::scroll_state() const {
    json::object d{{"previewing", previewing_}, {"asked", stack_want_ ? stack_want_->k : -1}};
    d["coarse"] = previewing_ ? coarse_n_ : 0;     // a grid map's coarse preview on screen: the copy's cells a side
    d["drawn"] = stack_drawn_ ? json::value(stack_drawn_->k) : json::value(nullptr);
    d["full"] = stack_drawn_ && stack_drawn_->full;
    d["title"] = ss(view_->title->text());          // (what the preview or the full map says, as it is on screen)
    d["readout"] = ss(view_->readout->text());
    return d;
}

bool ExploreControls::wait_drawn(int ms) {
    QElapsedTimer t;
    t.start();
    QTimer tick;                        // (woken by the next event, a worker's result, or this at the latest: a state
    tick.start(5);                      // that changes without one)
    while (drawn_serial_ < serial_ || zoom_follow_->isActive() || range_timer_->isActive() || zoom_->carrying() || provisional_ || render_pending_ || lines_stale_ || voids_->searching() || crit_->searching() ||
           flow_->busy() || grid_->busy() || grid_->zoom_busy() || drawer_->busy()) {
        if (t.elapsed() > ms) return false;
        QApplication::processEvents(ms > 0 ? QEventLoop::WaitForMoreEvents : QEventLoop::AllEvents);
    }
    finish_lines();                     // (the map's contour lines as a test reads them: not left to the worker)
    view_->canvas->finish_strokes();
    return true;
}

namespace {
// explore.py state(): kept for every output, and kept with its output (the voids' tick last: its catalogue is asked
// for once, at the remembered smoothing)
const char* const kStateEvery[] = {"smooth", "ps_gradient", "vectors", "contours", "detail", "compare_mode", "void_shape"};
const char* const kStateOutput[] = {"field",      "component",  "hires",     "hires_central", "axis",
                                    "index",      "compare",    "thickness", "void_sigma",    "void_rmin",
                                    "void_rmax",  "void_depth", "voids"};

json::value value_of(const QWidget* w) {
    if (const auto* c = qobject_cast<const QComboBox*>(w)) {
        const QVariant d = c->currentData();        // its choice's data, else its place (the axis, as explore.py)
        if (!d.isValid() || d.toString().isEmpty()) return int64_t(c->currentIndex());
        const std::string t = ss(d.toString());
        return json::value(t);
    }
    if (const auto* b = qobject_cast<const QAbstractButton*>(w)) return b->isChecked();
    if (const auto* sp = qobject_cast<const QSpinBox*>(w)) return int64_t(sp->value());
    if (const auto* dsp = qobject_cast<const QDoubleSpinBox*>(w)) return dsp->value();
    if (const auto* e = qobject_cast<const QLineEdit*>(w)) {
        const std::string t = ss(e->text());
        return json::value(t);
    }
    if (const auto* sl = qobject_cast<const QAbstractSlider*>(w)) return int64_t(sl->value());
    return nullptr;
}

// a remembered value back into its widget (a value of another kind, or a choice no longer offered: left as it is)
void set_value(QWidget* w, const json::value& v) {
    if (auto* c = qobject_cast<QComboBox*>(w)) {
        if (v.is_int64() && c->isEnabled() && v.as_int64() >= 0 && v.as_int64() < c->count()) {
            if (int(v.as_int64()) != c->currentIndex()) c->setCurrentIndex(int(v.as_int64()));
            return;
        }
        if (!v.is_string()) return;
        const QString t = QString::fromStdString(std::string(v.as_string()));
        int i = c->findData(t);
        if (i < 0) i = c->findText(t);
        if (i >= 0 && i != c->currentIndex()) c->setCurrentIndex(i);
    } else if (auto* b = qobject_cast<QAbstractButton*>(w)) {
        if (!v.is_bool() || !b->isCheckable() || !b->isEnabled()) return;
        if (const auto* g = v.as_bool() || !b->isChecked() ? nullptr : b->group(); g && g->exclusive()) {
            for (QAbstractButton* other : g->buttons())       // (one of two choices: not this one is the other)
                if (other != b) other->setChecked(true);
        } else {
            b->setChecked(v.as_bool());
        }
    } else if (auto* sp = qobject_cast<QSpinBox*>(w)) {
        if (v.is_number() && sp->isEnabled()) {
            sp->setValue(int(v.to_number<double>()));
            emit sp->editingFinished();          // (as typed: a spin box acting on editing finished acts)
        }
    } else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(w)) {
        if (v.is_number()) dsp->setValue(v.to_number<double>());
    } else if (auto* e = qobject_cast<QLineEdit*>(w)) {
        if (v.is_string()) {
            e->setText(QString::fromStdString(std::string(v.as_string())));
            emit e->editingFinished();
        }
    } else if (auto* sl = qobject_cast<QAbstractSlider*>(w)) {
        if (v.is_number()) sl->setValue(int(v.to_number<double>()));
    }
}
}  // namespace

json::object ExploreControls::state() const {
    json::object d = current_ ? json::object() : unshown_;
    if (current_) {
        d["root"] = current_->root;
        json::array opened;                       // (Open Output…: listed again in the next session)
        for (const auto& r : opened_) opened.emplace_back(r);
        d["opened"] = opened;
        d["critical"] = crit_->state();
        d["flow"] = flow_->state();
        d["grid_rows"] = grid_->rows();
        for (const char* k : kStateOutput)
            if (const QWidget* w = widget(k)) d[k] = value_of(w);
        if (!component_kept_.isEmpty()) d["component"] = ss(component_kept_);
        if (slab_mpc_) d["thickness_mpc"] = *slab_mpc_;
    }
    d["page"] = ss(pages_->currentWidget()->objectName());
    for (const char* k : kStateEvery)
        if (const QWidget* w = widget(k)) d[k] = value_of(w);
    d["smooth3d"] = smooth3d_chosen_;
    std::map<std::string, Look> looks = looks_;
    keep_look(looks);
    json::object lk;                              // the colours and scale picked, by field
    for (const auto& [k, l] : looks) {
        lk[k] = json::object{{"cmap", l.cmap}, {"log", l.log}};
        if (l.clip >= 0) lk[k].as_object()["clip"] = l.clip;
    }
    d["looks"] = lk;
    d["range_mode"] = auto_range_;
    d["range_zoom"] = zoom_range_;
    std::map<std::string, FixedRange> fixed = fixed_kept_;
    fixed[fixed_of_] = fixed_now();
    json::object ranges;                          // the fixed ranges, by field
    for (const auto& [k, f] : fixed) {
        if (k.empty() || (!f.on && f.lo.isEmpty() && f.hi.isEmpty())) continue;
        json::object r{{"on", f.on}, {"min", ss(f.lo)}, {"max", ss(f.hi)}};
        if (f.zoom) r["zoom"] = true;
        ranges[k] = r;
    }
    d["ranges"] = ranges;
    for (const auto& [k, v] : v3d_->state()) d[k] = v;
    d["tessellation"] = server_->state();
    d["zoom"] = zoom_->state();
    d["grid"] = grid_->state();
    return d;
}

bool ExploreControls::restore_state(const json::object& d) {
    auto read_range = [](const json::object& o, const char* on, const char* lo, const char* hi) {
        auto text = [&](const char* k) {
            const json::value* v = o.if_contains(k);
            return v && v->is_string() ? qs(std::string(v->as_string())) : QString();
        };
        const json::value *v = o.if_contains(on), *z = o.if_contains("zoom");
        return FixedRange{v && v->is_bool() && v->as_bool(), text(lo), text(hi), z && z->is_bool() && z->as_bool()};
    };
    if (const json::value* v = d.if_contains("looks"); v && v->is_object()) {
        looks_.clear();
        for (const auto& [k, f] : v->as_object()) {
            if (!f.is_object()) continue;
            const json::value *c = f.as_object().if_contains("cmap"), *l = f.as_object().if_contains("log"), *p = f.as_object().if_contains("clip");
            if (c && c->is_string() && l && l->is_bool() && cmap_->findData(qs(std::string(c->as_string()))) >= 0)
                looks_[std::string(k)] = {std::string(c->as_string()), l->as_bool(), p && p->is_number() ? p->to_number<double>() : -1.0};
        }
        look_of_.clear();                         // (the field's shown, taken afresh)
        take_look();
    }
    if (const json::value* v = d.if_contains("range_mode"); v && v->is_string() && (*v == "cube" || *v == "slice")) {
        auto_range_ = std::string(v->as_string());
        range_boxes();
    }
    {
        const json::value *v = d.if_contains("range_zoom"), *z = d.if_contains("zoom");
        if (!v && z && z->is_object()) v = z->as_object().if_contains("stretch");      // (older versions: a tick on the Zoom page)
        if (v && v->is_bool()) zoom_range_ = v->as_bool();
    }
    if (const json::value* v = d.if_contains("smooth3d"); v && v->is_bool()) smooth_in_3d(v->as_bool());
    if (const json::value* v = d.if_contains("ranges"); v && v->is_object()) {
        fixed_kept_.clear();
        for (const auto& [k, f] : v->as_object())
            if (f.is_object()) fixed_kept_[std::string(k)] = read_range(f.as_object(), "on", "min", "max");
        fixed_of_.clear();                        // (the boxes: the field's shown, taken afresh)
        show_fixed("");
    }
    v3d_->restore_state(d);
    if (const json::value* t = d.if_contains("tessellation"); t && t->is_object()) server_->restore_state(t->as_object());
    v3d_->sync();                                 // (the initial conditions a preset needs)
    if (const json::value* z = d.if_contains("zoom"); z && z->is_object()) zoom_->restore_state(z->as_object());
    if (const json::value* g = d.if_contains("grid"); g && g->is_object()) grid_->restore_state(g->as_object());
    for (const char* k : kStateEvery)
        if (const json::value* v = d.if_contains(k)) {
            QWidget* w = widget(k);
            if (auto* b = qobject_cast<QCheckBox*>(w); b && v->is_bool()) b->setChecked(v->as_bool());    // (greyed ones too)
            else if (w) set_value(w, *v);
        }
    if (const json::value* p = d.if_contains("page"); p && p->is_string())
        for (int i = 0; i < pages_->count(); i++)
            if (pages_->widget(i)->objectName() == qs(std::string(p->as_string())).toLower()) pages_->setCurrentIndex(i);
    const json::value* root = d.if_contains("root");
    auto overlays = [&](bool shown) {             // (whether they are shown: with the output they were shown on)
        if (const json::value* v = d.if_contains("critical"); v && v->is_object()) crit_->restore_state(v->as_object(), shown);
        if (const json::value* v = d.if_contains("flow"); v && v->is_object()) flow_->restore_state(v->as_object(), shown);
    };
    overlays(false);
    if (const json::value* v = d.if_contains("grid_rows"); v && v->is_array()) grid_->restore_rows(v->as_array());
    if (!current_) unshown_ = d;
    if (!current_ || !root || !root->is_string() || std::string(root->as_string()) != current_->root) return false;
    const json::value* hires = d.if_contains("hires");
    const bool older = d.contains("clip");        // (one clipping for all fields: a version whose maps had no vectors or shear magnitude)
    for (const char* k : kStateOutput) {
        if (std::string(k) == "index" && hires && hires->is_string() && hires_data() != std::string(hires->as_string()))
            continue;                             // (a cell of a hi-res slice that has gone)
        const json::value* v = d.if_contains(k);
        // (what the arrows and the shear's magnitude now come before)
        const QString first = component_->currentData().toString();
        if (older && v && std::string(k) == "component" && ((*v == "norm" && first == ex::kVectors) || (*v == "xx" && first == "magnitude"))) continue;
        QWidget* w = widget(k);
        const bool grey = w && !w->isEnabled() && current_->dim == 3 && (w == axis_ || w == index_ || w == thickness_);
        if (grey) w->setEnabled(true);            // (under a hi-res slice: the grid's, there again after it)
        if (v && w) set_value(w, *v);
        if (grey) sync_controls();
    }
    if (const json::value* v = d.if_contains("thickness_mpc"); v && v->is_number()) {
        const auto typed = std::exchange(slab_mpc_, v->to_number<double>());
        if (slab_on(slab_grid_shown()) != thickness_->value()) slab_mpc_ = typed;      // (another grid under the same name)
    }
    if (d.contains("fixed")) {                    // (as older versions kept it: the field's only)
        show_fixed("");
        fixed_kept_[fixed_of_] = read_range(d, "fixed", "vmin", "vmax");
        fixed_of_.clear();
        render();
    }
    voids_->restore_old(d);
    overlays(true);
    return true;
}

// The page's controls that lie on another one (rows of a form that fell together)
static json::array covered(const QWidget* page) {
    std::vector<std::pair<const QWidget*, QRect>> on;
    for (const QWidget* w : page->findChildren<QWidget*>())
        if ((qobject_cast<const QComboBox*>(w) || qobject_cast<const QAbstractButton*>(w) || qobject_cast<const QAbstractSpinBox*>(w)) &&
            w->isVisible())
            on.emplace_back(w, QRect(w->mapTo(page, QPoint(0, 0)), w->size()));
    json::array out;
    for (size_t i = 0; i < on.size(); i++)
        for (size_t k = 0; k < i; k++)
            if (on[i].second.intersects(on[k].second) && !on[k].first->isAncestorOf(on[i].first) &&
                !on[i].first->isAncestorOf(on[k].first))
                out.emplace_back(ss(on[i].first->objectName()) + " on " + ss(on[k].first->objectName()));
    return out;
}

json::object ExploreControls::dump() const {
    json::object d;
    d["outputs"] = int64_t(outputs_.size());
    d["output"] = current_ ? json::value(current_->root) : json::value(nullptr);
    json::array groups;                           // the first menu's entries (simulations, then the groups)
    json::array menu;                             // ... with their kinds' headings, as the menu shows them
    for (int i = 0; i < sim_->count(); i++) {
        if (sim_->itemData(i).isValid()) groups.emplace_back(ss(sim_->itemData(i).toString()));
        menu.emplace_back((sim_->itemData(i).isValid() ? "" : "# ") + ss(sim_->itemText(i)));
    }
    d["groups"] = groups;
    d["simulation_menu"] = menu;
    json::array snaps, prefixes;                  // the other two menus' entries
    for (int i = 0; i < snap_->count(); i++) snaps.emplace_back(ss(snap_->itemText(i)));
    for (int i = 0; i < prefix_->count(); i++) prefixes.emplace_back(ss(prefix_->itemText(i)));
    d["snapshot_menu"] = snaps;
    d["output_menu"] = prefixes;
    d["group"] = ss(sim_->currentData().toString());
    d["output_title"] = current_ ? json::value(current_->title) : json::value(nullptr);
    const FullLoader::Job* j = loader_ ? loader_->running() : nullptr;
    auto load_of = [&](const FullLoader::Job& job) {
        return json::object{{"kind", job.plan.kind}, {"key", job.plan.key}, {"bytes", job.plan.bytes},
                            {"done", job.progress->done.load()}, {"note", ss(load_note_->text())},
                            {"waiting", loader_->waiting() != nullptr}};
    };
    d["full_load"] = j && !j->preload ? json::value(load_of(*j)) : json::value(nullptr);     // (the map's own)
    d["preload"] = j && j->preload ? json::value(load_of(*j)) : json::value(nullptr);       // (another grid's, ahead)
    d["full_load_error"] = loader_ ? loader_->last_error : std::string();
    if (kept_zoom_)
        d["kept_zoom"] = json::object{{"axis", kept_zoom_->axis}, {"a0", json::array{kept_zoom_->a0[0], kept_zoom_->a0[1]}},
                                      {"a1", json::array{kept_zoom_->a1[0], kept_zoom_->a1[1]}},
                                      {"exact", kept_zoom_->exact}, {"from", kept_zoom_->from}};
    else
        d["kept_zoom"] = nullptr;
    d["carried_note"] = carried_note_;
    {
        const auto v = view_->canvas->view();
        d["view"] = json::array{v[0], v[1], v[2], v[3]};
    }
    d["info"] = ss(info_->text());
    d["position"] = position_->isHidden() ? json::value(nullptr) : json::value(ss(position_->text()));
    d["thickness"] = thickness_->value();
    d["slab_note"] = ss(slab_note_->text());
    d["smooth_note"] = ss(smooth_note_->text());
    d["title"] = ss(view_->title->text());
    json::array bad;                              // the numbers shown red
    if (range_fixed()) {
        if (!vmin_->styleSheet().isEmpty()) bad.emplace_back("min");
        if (!vmax_->styleSheet().isEmpty()) bad.emplace_back("max");
    }
    d["range"] = json::object{{"mode", ss(range_mode_->currentData().toString())}, {"min", ss(vmin_->text())},
                              {"max", ss(vmax_->text())}, {"numbers", !vmin_->isHidden()}, {"clip", !clip_->isHidden()},
                              {"bad", bad}};
    d["zoom_range_why"] = ss(range_mode_->itemData(range_mode_->findData("zoom"), Qt::ToolTipRole).toString());
    json::array fields;
    for (int i = 0; i < field_->count(); i++) fields.emplace_back(ss(field_->itemData(i).toString()));
    d["fields"] = fields;
    json::array components;
    for (int i = 0; i < component_->count(); i++) components.emplace_back(ss(component_->itemText(i)));
    d["components"] = components;
    json::array cmp;
    for (int i = 1; i < compare_->count(); i++) cmp.emplace_back(ss(compare_->itemData(i).toString()));
    d["compare"] = cmp;
    {
        json::array items;
        for (int i = 1; i < hires_->count(); i++)
            items.push_back(json::array{ss(hires_->itemText(i)), ss(hires_->itemData(i).toString())});
        json::object h{{"items", items}, {"data", hires_data()}, {"visible", !hires_->isHidden()},
                       {"central_visible", !hires_central_->isHidden()}, {"index_max", index_->maximum()},
                       {"index", index_->value()}, {"columns_button", !columns_btn_->isHidden()},
                       {"ahead", ahead_->stats()}};
        if (shown_ && shown_->hires) {
            const auto& g = *shown_->hires;
            h["where"] = ex::hires_where(g);
            h["n0"] = shown_->plane.n0, h["n1"] = shown_->plane.n1;
            h["factor"] = g.factor;
            h["rest"] = json::array{g.rest[0], g.rest[1]};
            h["e0"] = json::array{g.e0[0], g.e0[1]};
            h["e1"] = json::array{g.e1[0], g.e1[1]};
            h["center"] = g.center;
            h["aspect"] = shown_->cell1 > 0 ? shown_->cell1 / shown_->cell : 1.0;
            h["range_note"] = shown_->range_note;
            h["stack_index"] = shown_->req.stack_index;
            h["layers"] = int64_t(shown_->layers.size());
            h["prepared"] = !shown_->prep.contours.isNull() || !shown_->prep.scaled.isNull();
            h["grid_index"] = shown_->req.index;
        }
        d["hires"] = h;
    }
    json::object grey;                            // the controls greyed, with why
    for (const auto& [k, w] : std::vector<std::pair<const char*, const QWidget*>>{
             {"component", component_}, {"vectors", vectors_}, {"cmap", cmap_}, {"log", log_}, {"range_mode", range_mode_},
             {"smooth", smooth_}, {"axis", axis_}, {"index", index_}, {"thickness", thickness_},
             {"smooth2d", smooth2d_}, {"smooth3d", smooth3d_}, {"compare", compare_}, {"take_range", take_range_}, {"save_options", save_opts_btn_}})
        if (!w->isEnabled()) grey[k] = ss(w->toolTip());
    if (!ps_gradient_->isHidden() && !ps_gradient_->isEnabled()) grey["ps_gradient"] = ss(ps_gradient_->toolTip());
    if (!position_->isHidden() && !position_->isEnabled()) grey["position"] = ss(position_->toolTip());
    d["greyed"] = grey;
    d["copies_button"] = copies_btn_->isHidden() ? json::value(nullptr) : json::value(ss(copies_btn_->text()));
    json::array hidden;                           // the rows that would do nothing
    if (component_->isHidden()) hidden.emplace_back("component");
    if (ps_gradient_->isHidden()) hidden.emplace_back("ps_gradient");
    if (compare_mode_->isHidden()) hidden.emplace_back("compare_mode");
    d["hidden_rows"] = hidden;
    d["covered"] = covered(pages_->currentWidget());
    d["can"] = json::object{{"previous_slice", can_step_slice(-1)}, {"next_slice", can_step_slice(1)},
                            {"previous_field", can_step_field(-1)}, {"next_field", can_step_field(1)},
                            {"zoom_in", can_magnify()}, {"zoom_out", can_zoom_out()}, {"whole_slice", zoomed_in()},
                            {"step_back", can_step_zoom(-1)}, {"step_forward", can_step_zoom(1)},
                            {"save", can_save()}};
    d["line"] = view_->line->dump();
    d["page"] = ss(pages_->currentWidget()->objectName());
    d["view3d"] = v3d_->dump();
    d["thickness_enabled"] = thickness_->isEnabled();
    d["contours_enabled"] = contours_->isEnabled();
    {
        json::object z{{"kind", zoom_->kind()}, {"res", zoom_->res()},
                       {"running", zoom_->running()}, {"state", zoom_->state_text()},
                       {"at", zoom_->at()}, {"evaluate", zoom_->widget("run")->isEnabled() ? "" : ss(zoom_->widget("run")->toolTip())},
                       {"rows", !zoom_->widget("res")->isHidden() && !zoom_->widget("run")->isHidden()}};
        json::array steps;
        for (const ZoomStep& s : zoom_->steps())
            steps.push_back(json::object{{"at", json::array{s.at[0], s.at[1], s.at[2], s.at[3]}},
                                         {"values", s.shot ? json::value(s.shot->exact ? "exact" : "point") : json::value(nullptr)}});
        z["steps"] = steps;
        const auto v = view_->canvas->view();
        z["view"] = json::array{v[0], v[1], v[2], v[3]};
        if (const auto s = zoom_->shown()) {
            z["shown"] = json::object{{"exact", s->exact}, {"memo", s->memo},
                                      {"n0", s->n0()}, {"n1", s->n1()}, {"axis", s->region.axis},
                                      {"index", s->region.index}, {"thickness", s->region.thickness},
                                      {"a0", json::array{s->region.a0[0], s->region.a0[1]}},
                                      {"a1", json::array{s->region.a1[0], s->region.a1[1]}},
                                      {"i0", s->i0}, {"ps", s->ps}, {"sub", s->sub}, {"thinned", s->thinned}};
        }
        d["zoom"] = z;
        json::array rows;
        for (const auto& r : view_->under->rows()) {
            json::array row;
            for (const auto& cell : r) row.emplace_back(cell);
            rows.push_back(row);
        }
        d["server"] = json::object{{"phase", server_->phase()}, {"state", server_->state_text()}, {"open", server_->group_open()},
                                   {"button", server_->button_text()}, {"snapshot", server_->snapshot_path()}, {"ics", server_->ics_text()}, {"partitions", server_->n_partitions()},
                                   {"answer", ss(view_->under->text())}, {"answer_button", ss(view_->under->button_text())}, {"streams", rows},
                                   {"streams_visible", view_->under->table_open()}};
        json::object chosen{{"line", ss(view_->under->void_text())}, {"mark", ""}, {"outlines", 0}, {"canvas_height", view_->canvas->height()}};
        if (const auto& m = view_->canvas->void_mark()) chosen["mark"] = ss(m->text), chosen["outlines"] = int64_t(m->outlines.size());
        d["void_chosen"] = chosen;
    }
    if (!shown_) {
        d["map"] = nullptr;
        return d;
    }
    const auto& r = *shown_;
    json::object m;
    d["arrows_late"] = arrows_late_;               // the maps whose arrows came after them
    m["field"] = r.req.field;
    m["component"] = shown_as(r.req);
    m["axis"] = r.req.axis;
    m["index"] = r.req.index;
    m["thickness"] = r.req.thickness;
    m["smooth_mpc"] = r.req.smooth_mpc;
    m["cmap"] = r.req.cmap;
    m["smooth3d"] = r.req.smooth3d;
    m["log"] = r.req.log;
    m["clip"] = r.req.clip;
    m["range_mode"] = r.req.range_mode;
    m["cube_range"] = r.cube_range;
    m["compared"] = r.compared;
    m["lo"] = r.lo;
    m["hi"] = r.hi;
    m["nodata"] = r.nodata;
    m["w"] = r.w;
    m["h"] = r.h;
    m["cell"] = r.cell;
    m["note"] = r.note;
    m["shown_field"] = r.shown_field;
    m["zoomed"] = bool(r.req.zoom);
    if (const auto f = map_frame(r)) m["map_frame"] = json::array{(*f)[0], (*f)[1], (*f)[2], (*f)[3]};
    json::array plane;
    for (double v : r.plane.v) plane.emplace_back(std::isfinite(v) ? json::value(v) : json::value(nullptr));
    m["plane"] = plane;
    json::array rgb;
    for (uint8_t b : r.rgb) rgb.emplace_back(int(b));
    m["rgb"] = rgb;
    if (r.lines) {
        json::array lv, widths, dashed;
        int64_t lines = 0, points = 0;
        for (size_t k = 0; k < r.lines->levels.size(); k++) {
            lv.emplace_back(r.lines->levels[k]);
            widths.emplace_back(r.lines->styles[k].width);
            dashed.emplace_back(r.lines->styles[k].dashed);
            lines += int64_t(r.lines->lines[k].size());
            points += k < r.layers.size() ? int64_t(r.layers[k].path.elementCount()) : 0;
        }
        m["contours"] = json::object{{"levels", lv},     {"widths", widths}, {"dashed", dashed}, {"lines", lines}, {"points", points},
                                     {"labels", int64_t(r.lines->labels.size())}, {"factor", r.lines->factor}};
    }
    if (r.arrows)
        m["arrows"] = json::object{{"of", arrows_of(*r.req.out, r.req.field)}, {"count", int64_t(r.arrows->x.size())}, {"weighting", r.arrows->weighting},
                                   {"ref", r.arrows->ref},             {"key_speed", r.arrows->key_speed}};
    if (const auto& a = view_->canvas->arrow_layer(); r.vectors && a && a->painted) {
        json::array x, y, dx, dy, colours;           // (as drawn, in the picture's cells, lengths in blocks)
        for (size_t k = 0; k < a->x.size(); k++) {
            x.emplace_back(a->x[k]), y.emplace_back(a->y[k]), dx.emplace_back(a->dx[k]), dy.emplace_back(a->dy[k]);
            colours.push_back(int64_t(a->colours[k] & 0xffffff));
        }
        m["vectors"] = json::object{{"spacing", a->spacing}, {"x", x}, {"y", y}, {"dx", dx}, {"dy", dy}, {"colours", colours}};
    }
    d["map"] = m;
    d["readout"] = ss(view_->readout->text());
    d["voids"] = voids_->dump();
    d["critical"] = crit_->dump();
    d["flow"] = flow_->dump();
    d["grid"] = grid_->dump();
    return d;
}

}  // namespace lamina::app

namespace lamina::app {

bool ExploreControls::grid_on() const { return grid_ && grid_->shown(); }

ShownSlice ExploreControls::shown_slice() const {
    ShownSlice s;
    if (v3d_ && v3d_->shown()) s.why = "Explore is in 3D";
    else if (grid_on()) s.why = "Explore shows several maps";
    else if (!shown_ || !shown_->req.out) s.why = "Explore shows no map";
    else if (shown_->req.out->dim != 3 || !shown_->req.out->box) s.why = "This map has no box in Mpc";
    if (!s.why.empty()) return s;
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    const auto lo = o.lo(), len = o.length();
    s.sim = o.sim;
    // the picture's own frame: a hi-res slice's, a zoom's region, else the whole slice
    std::array<int, 2> rest = rest_of(r.req.axis);
    std::array<std::array<double, 2>, 2> frame;
    for (size_t j = 0; j < 2; j++) frame[j] = {lo[size_t(rest[j])], lo[size_t(rest[j])] + len[size_t(rest[j])]};
    if (r.hires) {
        s.axis = r.hires->axis, s.position = r.hires->center;
        s.thickness = r.hires->slab ? r.hires->thickness : 0;
        rest = r.hires->rest, frame = {r.hires->e0, r.hires->e1};
    } else {
        const int64_t m = slab_grid(r), k = slab_cells(r);
        const double cell = o.cell(r.req.axis, m);
        s.axis = r.req.axis;
        s.thickness = k > 1 ? double(k) * cell : 0;
        s.position = k > 1 ? lo[size_t(s.axis)] + (double(o.slab_first(r.req.index, k, m)) + 0.5 * double(k)) * cell : slice_centre(r);
        if (r.req.zoom) rest = r.req.zoom->region.rest, frame = {r.req.zoom->region.a0, r.req.zoom->region.a1};
    }
    const auto box = [&](int axis) { return o.wraps() ? len[size_t(axis)] : ex::simulation_box(o); };
    s.position -= box(s.axis) * std::floor(s.position / box(s.axis));
    const auto v = view_->canvas->view();                  // (fractions from the top left: rest[0] to the right, rest[1] upwards)
    const std::array<std::array<double, 2>, 2> on{{{v[0], v[2]}, {1 - v[3], 1 - v[1]}}};
    for (size_t j = 0; j < 2; j++) {
        auto& part = s.part[size_t(rest[j])];
        const double side = box(rest[j]);
        for (size_t e = 0; e < 2; e++) part[e] = std::clamp(frame[j][0] + on[j][e] * (frame[j][1] - frame[j][0]), 0.0, side);
        s.whole = s.whole && part[0] <= 1e-6 * side && part[1] >= (1 - 1e-6) * side;
    }
    return s;
}

int ExploreControls::panels_axis() const {
    return current_ && current_->dim == 2 ? 2 : plane_at_ ? plane_at_->first : axis_->currentIndex();
}

GridContext ExploreControls::grid_context() const {
    GridContext c;
    c.geom = view_->canvas->geom();
    c.current = current_;
    for (const auto& [t, o] : outputs_) c.outputs.push_back(o);
    c.field = ss(field_->currentData().toString());
    c.component = grid_component();
    c.gradient = gradient();
    c.pref_prefix = pref_prefix_;
    c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
    c.contours = contours_->isEnabled() && contours_->isChecked();
    c.detail = detail_->value();
    c.axis = panels_axis();
    c.index = index_->value();
    if (plane_at_ && current_ && current_->dim == 3)      // (the grid's slice through the hi-res one)
        c.index = lamina::app::grid_index(*current_, c.axis, plane_at_->second, 0.5);
    // a hi-res stack shown: the slice controls step through its cells; the grid's cell holding its plane for the
    // other panels (explore_grid.grid_request)
    if (current_ && current_->dim == 3 && !stack_shown_.empty() && stack_axis_ == c.axis) {
        try {
            const int64_t k = index_->value();
            const int64_t g = ex::stack_grid_index(*current_, stack_shown_, k, c.axis);
            const double pos = ex::stack_position(stack_shown_, k, c.axis);
            c.stack = stack_shown_, c.stack_k = k, c.stack_pos = pos;
            c.index = g;
        } catch (const std::exception&) {
        }
    }
    if (grid_at_ > 0 && grid_axis_ == c.axis) c.part = grid_steps_[size_t(grid_at_ - 1)].part;
    c.thickness = current_ && c.stack.empty() && thickness_->isEnabled() ? slab_on(current_->n) : 1;
    c.look = [this](GridPanelSpec& p) { panel_look(p); };
    if (auto_range_ == "cube") c.cube_range = panel_cube_range, c.cube_slow = panel_ranges_slow;
    if (current_) {
        c.smooth_mpc = smoothing();
        if (current_->dim == 3) {
            const double lo = current_->box ? current_->lo()[size_t(c.axis)] : 0.0;
            c.position = at_text(c.axis, c.stack.empty() ? lo + (double(c.index) + 0.5) * current_->cell(c.axis) : c.stack_pos,
                                 current_->box ? "Mpc" : "cells");
            if (c.thickness > 1) c.slab = slab_text(*current_, current_->n, c.axis, c.index, c.thickness);
        }
    }
    return c;
}

ExploreControls::GridFollow ExploreControls::map_now() const {
    return {current_, ss(field_->currentData().toString()), grid_component()};
}

std::string ExploreControls::asked_title() const {
    if (!current_) return "";
    const GridContext c = grid_context();
    const bool plane = !hires_data().empty() && c.stack.empty();       // (a hi-res slice's own place: its menu says it)
    return "<b>" + current_->field_label(c.field, current_->gradient_family(c.field, c.gradient)) + ex::component_suffix(c.component) +
           "</b>" + (plane || c.position.empty() ? "" : " · " + (c.slab.empty() ? c.position : c.slab));
}

// the figure grid's picture in place of the map: the tiles, each panel's label and contour lines, one colour bar when
// every panel shows one quantity on one range (the map's own overlays are the map's alone)
void ExploreControls::grid_shown(std::shared_ptr<GridResult> r) {
    Axes axes;
    axes.none = true;
    previewing_ = false;
    pic_key_.clear();
    answer_at("grid");
    voids_->set_compared(false);
    if (!r->lines_pending) range_first();
    range_boxes();
    save_tips();
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, false);
    view_->canvas->set_contours(r->contours, {});
    view_->canvas->set_prepared(r->prep);
    if (r->lines_pending && !first_look_) first_look_ = std::chrono::steady_clock::now();
    view_->canvas->set_panel_vectors(r->vectors, r->prep);
    view_->canvas->set_overlay_frame(std::nullopt);
    if (r->voids.outlines.empty() && r->voids.marks.empty()) view_->canvas->set_voids(std::nullopt);
    else view_->canvas->set_voids(r->voids);     // each panel's own, clipped to its tile
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    if (r->links) view_->canvas->set_links(r->links->rects, r->links->lines, r->links->tiles);
    else view_->canvas->set_links({}, {}, {});
    view_->canvas->set_panel_labels(r->labels);
    hover(hover_x_, hover_y_);                  // (the pixel under the mouse is the same one as long as the picture's size is)
    if (r->bar) {
        view_->colorbar->set(r->bar_cmap, r->bar_lo, r->bar_hi, qs(screen_bar_label(r->bar_label, r->bar_log)),
                             r->bar_log, r->bar_nodata, {});
        view_->colorbar->show();
    } else {                                    // several quantities or ranges: a bar in each panel
        view_->colorbar->hide();
    }
    view_->title->setText(qs(fmt_title(r->req.rows, r->req.cols, r->req.position_text, bool(r->req.zoom))));
}

std::string ExploreControls::fmt_title(int rows, int cols, const std::string& pos, bool nested) {
    return (nested ? "<b>Nested zoom</b>" : "<b>Figure grid</b> " + std::to_string(rows) + " × " + std::to_string(cols)) + (pos.empty() ? "" : " · " + pos);
}

}  // namespace lamina::app

// ------------------------------------------------------------------------------------------------ Save (choice 29)
namespace lamina::app {

namespace {
// the family of the map's derivatives. A zoom (explore_save.zoom_family): a phase-space output's the stream average,
// but the mean field in an exact zoom of an output that stored it
std::string map_family(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    return r.req.zoom ? (!ex::is_gradient_field(r.shown_field) ? std::string()
                         : r.req.zoom->ps && !(r.req.zoom->exact && ex::zoom_mean_field(o)) ? std::string("stream")
                                                                                            : std::string("mean"))
                      : o.gradient_family(r.req.field, r.req.gradient);
}
// what a comparison shows of its field ('' for a map of one output)
std::string compare_words(const MapResult& r) {
    return !r.compared ? "" : r.req.compare_mode == "ratio" ? std::string(ex::kLog10) + "A/B of " : "A − B of ";
}
// the map's field label and its colour bar's (as drawn() sets them)
std::pair<std::string, std::string> map_labels(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    const std::string label = r.compared && r.req.other
                                  ? ex::compared_label(o, *r.req.other, r.shown_field, r.req.gradient)
                                  : o.field_label(r.shown_field, map_family(r));
    const bool log = r.log_scale;
    const std::string comp = r.shown_field == r.req.field ? shown_as(r.req) : "";
    const bool ratio = r.compared && r.req.compare_mode == "ratio";       // (a ratio has no unit)
    const std::string bar = ratio ? label + ex::component_suffix(comp) : ex::colourbar_label(label, r.shown_field, comp, log);
    return {label, compare_words(r) + bar};
}
// how a zoom was evaluated and where (' · point values, 512 × 512 on x 3.00–9.00, y 1.00–7.00 Mpc'; '' without one);
// on screen without where: its step says it
std::string zoom_words(const MapResult& r, bool where) {
    const auto& z = r.req.zoom;
    if (!z) return "";
    return std::string(z->exact ? " · exact cell averages, " : z->other_cells ? " · point values from Delaunay cells, " : " · point values, ") + std::to_string(r.w) + " × " +
           std::to_string(r.h) + (where ? " on " + z->where() : "");
}
// the cells a map's slab counts in: a comparison's are the coarser grid's
int64_t slab_grid(const MapResult& r) {
    return r.compared && r.req.other ? std::min(r.req.out->n, r.req.other->n) : r.req.out->n;
}
// ... and how many it takes: a zoom's as it was computed
int64_t slab_cells(const MapResult& r) {
    if (r.req.zoom && r.req.zoom->fields && r.req.out->dim == 3) return r.req.zoom->fields->shape[size_t(r.req.axis)];
    return std::clamp<int64_t>(r.req.thickness, 1, slab_grid(r));
}
// the centre of the grid's cell that a 3D map's slice is, along its axis (a comparison's: the coarser grid's cell)
double slice_centre(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    const size_t a = size_t(r.req.axis);
    const int64_t m = slab_grid(r);
    return o.lo()[a] + (double(r.req.index * m / o.n) + 0.5) * o.cell(int(a), m);
}
// the slice's place as the title says it ('z = 55.52 Mpc'; a hi-res plane's own; a slab's range; '' in 2D)
std::string map_where(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    if (o.dim != 3) return "";
    if (r.hires) return at_text(r.hires->axis, r.hires->center, "Mpc");
    const int64_t m = slab_grid(r), k = slab_cells(r);
    if (k > 1) return slab_text(o, m, r.req.axis, r.req.index, k) + " (" + std::to_string(k) + " cells)";
    return at_text(r.req.axis, slice_centre(r), o.box ? "Mpc" : "cells");
}

// a map's title, the same on screen (html: what it shows in bold) and on a saved figure
std::string map_title(const MapResult& r, bool html) {
    const std::string comp = r.shown_field == r.req.field ? shown_as(r.req) : "";
    const std::string what = compare_words(r) + map_labels(r).first + ex::component_suffix(comp);
    std::string t = html ? "<b>" + what + "</b>" : what;
    if (r.compared && r.req.other) t += " (B: " + r.req.other->title + ")";
    const std::string where = r.hires ? ex::hires_where(*r.hires) : map_where(r);
    return t + zoom_words(r, !html) + (where.empty() ? "" : " · " + where);
}
// the part of its plane a map shows, rows then columns: a zoom's region, a hi-res plane's own extent, else the whole box
struct MapExtent {
    std::array<int, 2> rest{0, 1};
    std::array<double, 2> corner{0, 0}, length{1, 1};
    std::array<double, 4> ext() const { return {corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]}; }
};
MapExtent box_extent(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    MapExtent e;
    if (o.dim == 3) e.rest = rest_of(r.req.axis);
    const auto lo = o.lo(), len = o.length();
    for (size_t k = 0; k < 2; k++) {
        const size_t a = size_t(e.rest[k]);
        e.corner[k] = o.box ? lo[a] : 0.0, e.length[k] = o.box ? len[a] : double(o.n);
    }
    return e;
}
MapExtent map_extent(const MapResult& r) {
    MapExtent e = box_extent(r);
    auto part = [&](const std::array<int, 2>& rest, const std::array<double, 2>& a0, const std::array<double, 2>& a1) {
        e.rest = rest, e.corner = {a0[0], a1[0]}, e.length = {a0[1] - a0[0], a1[1] - a1[0]};
    };
    if (const auto& z = r.req.zoom) part(z->region.rest, z->region.a0, z->region.a1);
    else if (r.hires && r.req.out->box) part(r.hires->rest, r.hires->e0, r.hires->e1);
    return e;
}
json::value opt_num(const std::optional<double>& v) { return v ? json::value(*v) : json::value(nullptr); }
void write_json(const std::string& path, const json::object& o) {
    std::ofstream f(path);
    f << py_json_dumps(o);
    if (!f) throw std::runtime_error("cannot write " + path);
}
bool values_suffix(const std::string& path) {
    const std::string e = std::filesystem::path(path).extension().generic_string();
    return e == ".npy" || e == ".NPY" || e == ".csv" || e == ".CSV";
}
const char* const kScreenFilter = "PNG as on screen (*.png)";
const char* const kNpyFilter = "NumPy array of the values (*.npy)";
const char* const kCsvFilter = "CSV table: x, y, value (*.csv)";
const char* const kVoidFilter = "CSV table of the voids outlined (*.csv)";
}  // namespace

std::string ExploreControls::plain_title() const {
    if (!shown_) return "";
    return map_title(*shown_, false);
}

void ExploreControls::save_tips() {
    if (!save_btn_) return;
    const bool v3 = v3d_->shown();
    save_btn_->setToolTip(v3 ? QString("PNG image") : qs(save::describe(save_options_)));
}

void ExploreControls::set_save_options(const json::object& o, bool remember) {
    save_options_ = save::options(o);
    if (remember && settings_) settings_->setValue("explore/save_options", qs(save::dumps(save_options_)));
    save_tips();
}

bool ExploreControls::can_save() const {
    return v3d_->shown() ? v3d_->drawn().has_value() : grid_->shown() ? bool(grid_->last()) : bool(shown_);
}

namespace {
// arrows drawn over the map (a map of vectors is them)
bool arrows_over(const MapCanvas* c) { return c->arrow_layer() && !c->arrow_layer()->x.empty() && !c->arrow_layer()->painted; }
// a full-resolution picture of a map of vectors: the cells shown enlarged by a whole factor to at least this many pixels
constexpr int64_t kFullVectors = 2048;
int64_t times_to(int64_t cells, int64_t least) { return cells > 0 && cells < least ? (least + cells - 1) / cells : 1; }
struct FullVectors {
    int64_t c0 = 0, c1 = 0, r0 = 0, r1 = 0, k = 1;       // the picture's columns and rows shown, pixels a cell
    int64_t w() const { return (c1 - c0) * k; }
    int64_t h() const { return (r1 - r0) * k; }
};
FullVectors full_vectors(const MapResult& r, const std::array<double, 4>& view) {
    FullVectors f;
    f.c0 = int64_t(std::floor(view[0] * r.w + 1e-9)), f.r0 = int64_t(std::floor(view[1] * r.h + 1e-9));
    f.c1 = int64_t(std::ceil(view[2] * r.w - 1e-9)), f.r1 = int64_t(std::ceil(view[3] * r.h - 1e-9));
    f.k = times_to(std::max(f.c1 - f.c0, f.r1 - f.r0), kFullVectors);
    return f;
}
}  // namespace

save::Context ExploreControls::save_context() const {
    save::Context c;
    if (v3d_->shown()) {
        c.view3d = true;
        c.bar = v3d_->has_bar();
        c.auto_title = v3d_->save_title();
        return c;
    }
    if (grid_->shown()) {
        c.grid = true;
        const auto last = grid_->last();
        if (!last) return c;
        bool all_h = true, first = true;
        int64_t T = 0;                           // the longer side of a panel; its shape is the tile's
        for (const auto& p : last->save) {
            if (!p) continue;
            if (first) c.hubble = p->hubble;
            first = false;
            all_h = all_h && p->hubble.has_value();
            c.box = c.box && p->box;
            T = std::max({T, p->n0, p->n1});
        }
        if (!last->vectors.empty()) T *= times_to(T, kFullVectorTile);
        if (!all_h) c.hubble.reset();
        c.auto_title = last->save_title;
        const int rows = last->req.rows, cols = last->req.cols, gap = last->req.merged ? 0 : 6;
        const double side = std::max(last->tile, last->tile_h);
        const int64_t w = std::llround(double(T) * last->tile / side), h = std::llround(double(T) * last->tile_h / side);
        c.pixels = std::pair<int64_t, int64_t>{cols * w + gap * (cols - 1), rows * h + gap * (rows - 1)};
        return c;
    }
    if (!shown_) return c;
    const MapCanvas* cv = view_->canvas;
    c.arrows = arrows_over(cv) || cv->flow_layer().has_value();
    c.voids = voids_->outlines_shown() && cv->void_layer().has_value();
    c.critical = cv->crit_layer() && !cv->crit_layer()->points.empty();
    c.hubble = shown_->req.out->hubble();
    c.box = bool(shown_->req.out->box);
    c.auto_title = plain_title();
    c.pixels = std::pair<int64_t, int64_t>{shown_->w, shown_->h};
    if (shown_->vectors) {
        const FullVectors full = full_vectors(*shown_, cv->view());
        c.pixels = std::pair{full.w(), full.h()};
    }
    return c;
}

bool ExploreControls::open_save_options() {
    finish_lines();
    save::OptionsDialog dlg(this, save_options_, save_context(), can_save());
    const int code = on_options_dialog ? on_options_dialog(dlg) : dlg.exec();
    if (code != QDialog::Accepted) return false;
    set_save_options(dlg.options());
    if (dlg.save_now) save_image();
    return true;
}

std::string ExploreControls::save_stem() const {
    try {
        if (v3d_->shown()) {
            const auto d = v3d_->drawn();
            if (!d) return "explore-3D";
            save::MapName m;
            m.out = d->first.out.get(), m.field = d->first.field, m.component = d->first.component;
            m.gradient = d->first.gradient, m.log = d->first.log;
            m.smooth_mpc = d->first.smooth_mpc, m.smooth3d = d->first.smooth3d;
            if (d->first.contours) m.overlays.push_back("contours");
            m.preset = v3d_->preset_drawn();
            return save::view3d_stem(m, d->second);
        }
        if (grid_->shown()) {
            const auto q = grid_->save_request();
            if (!q) return "figure-grid";
            save::GridName g;
            for (const auto& p : q->panels) {
                if (!p) {
                    g.panels.emplace_back();
                    continue;
                }
                save::MapName m;
                m.out = p->out.get(), m.field = p->field, m.component = p->shows(), m.log = p->log;
                m.thickness = p->thickness;
                g.panels.push_back(m);
            }
            g.rows = q->rows, g.cols = q->cols, g.axis = q->axis, g.rel = q->rel, g.position = q->position;
            g.smooth_mpc = q->smooth_mpc, g.smooth3d = q->smooth3d, g.contours = q->contours, g.gradient = q->gradient;
            g.part = q->part;
            return save::grid_stem(g);
        }
        if (!shown_) return "explore";
        const MapResult& r = *shown_;
        save::MapName m;
        m.out = r.req.out.get();
        m.other = r.compared ? r.req.other.get() : nullptr;
        m.field = r.req.field, m.component = shown_as(r.req), m.gradient = r.req.gradient;
        m.compare_mode = r.req.compare_mode;
        m.axis = r.req.axis, m.index = r.req.index, m.thickness = r.req.thickness;
        m.smooth_mpc = r.req.smooth_mpc, m.smooth3d = r.req.smooth3d, m.log = r.log_scale;
        if (const auto& g = r.hires) {
            save::MapName::Hires h;
            h.rest = g->rest, h.axis = g->axis, h.center = g->center, h.piece = ex::hires_stem(*g);
            m.hires = h;
        }
        if (const auto& z = r.req.zoom) {
            m.field = r.shown_field;
            if (r.shown_field != r.req.field) m.component.clear();
            save::MapName::Zoom mz;
            mz.rest = z->region.rest;
            mz.lo = {z->region.a0[0], z->region.a1[0]};
            mz.hi = {z->region.a0[1], z->region.a1[1]};
            mz.n0 = r.plane.n0;
            mz.exact = z->exact;
            mz.family = !ex::is_gradient_field(r.shown_field) ? ""
                        : z->ps && !(z->exact && ex::zoom_mean_field(*r.req.out)) ? "stream" : "mean";
            m.zoom = mz;
        }
        const json::object& o = save_options_;
        const MapCanvas* cv = view_->canvas;
        if (!cv->contour_layers().empty()) m.overlays.push_back("contours");
        if (o.at("arrows").as_bool() && arrows_over(cv)) m.overlays.push_back("arrows");
        if (o.at("arrows").as_bool() && cv->flow_layer()) m.overlays.push_back(flow_->mode() == "particles" ? "particle-paths" : flow_->mode() + "lines");
        if (o.at("voids").as_bool() && voids_->outlines_shown()) m.overlays.push_back("voids");
        if (o.at("critical").as_bool() && cv->crit_layer() && !cv->crit_layer()->points.empty())
            m.overlays.push_back("critical-points");
        return save::map_stem(m);
    } catch (const std::exception&) {
        return grid_->shown() ? "figure-grid" : "explore";
    }
}

// the names and colours of a class map's values, for the figure's script (null: any other map)
static json::value named_json(const std::string& cmap) {
    const ex::NamedColours* c = ex::named_colours(cmap);
    if (!c) return nullptr;
    json::array a;
    for (size_t k = 0; k < c->names.size(); k++)
        a.push_back(json::array{c->names[k], json::array{c->rgb[k][0], c->rgb[k][1], c->rgb[k][2]}});
    return a;
}

void ExploreControls::write_bundle(const std::string& folder, const json::object& opts, json::object* figure) const {
    if (grid_->shown()) write_grid_bundle(folder, opts, figure);
    else write_map_bundle(folder, opts, figure);
}

void ExploreControls::write_map_bundle(const std::string& folder, const json::object& opts_in, json::object* figure) const {
    if (!shown_) throw std::runtime_error("no map on screen");
    const json::object opts = save::options(opts_in);
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    const MapExtent part = map_extent(r);
    const auto &rest = part.rest;
    const auto &corner = part.corner, &length = part.length;
    const std::array<double, 4> ext = part.ext(), map_ext = box_extent(r).ext();   // (the voids stay in the map's frame)
    const int64_t n0 = r.plane.n0, n1 = r.plane.n1;
    std::vector<double> values(size_t(n0 * n1));
    for (int64_t iy = 0; iy < n1; iy++)
        for (int64_t ix = 0; ix < n0; ix++) values[size_t(iy * n0 + ix)] = r.plane.v[size_t(ix * n1 + iy)];
    save::write_npy(folder + "/values.npy", values, n1, n0);
    const auto [label, bar] = map_labels(r);
    json::object p{{"values", "values.npy"},
                   {"log", r.log_scale},
                   {"cmap", map_colours(r)},
                   {"classes", named_json(map_colours(r))},
                   {"lo", r.lo},
                   {"hi", r.hi},
                   {"nodata", r.nodata},
                   {"ext", json::array{ext[0], ext[1], ext[2], ext[3]}},
                   {"names", json::array{std::string(1, "xyz"[rest[0]]), std::string(1, "xyz"[rest[1]])}},
                   {"box", bool(o.box)},
                   {"n", n0},
                   {"corner", json::array{corner[0], corner[1]}},
                   {"length", json::array{length[0], length[1]}},
                   {"bar_label", bar},
                   {"dim", o.dim}};
    if (save::writes_pixels(opts)) {
        if (r.vectors) {                      // white, of the part shown
            const FullVectors full = full_vectors(r, view_->canvas->view());
            save::write_npy_rgb(folder + "/rgb.npy", std::vector<uint8_t>(size_t(full.w() * full.h() * 3), 255), int(full.h()), int(full.w()));
            const double dx = (ext[1] - ext[0]) / r.w, dy = (ext[3] - ext[2]) / r.h;
            p["rgb_ext"] = json::array{ext[0] + double(full.c0) * dx, ext[0] + double(full.c1) * dx,
                                       ext[3] - double(full.r1) * dy, ext[3] - double(full.r0) * dy};
        } else {
            save::write_npy_rgb(folder + "/rgb.npy", r.rgb, r.h, r.w);
        }
        p["rgb"] = "rgb.npy";
    }
    // the overlays as drawn, in the map's frame
    const MapCanvas* cv = view_->canvas;
    save::Frame f;
    f.w = r.w, f.h = r.h, f.ext = ext;
    json::object ov;
    ov["contours"] = save::contours_json(cv->contour_layers(), r.lines ? r.lines->levels : std::vector<double>{}, f);
    ov["labels"] = save::labels_json(cv->contour_labels(), f, r.lines && r.lines->log);
    if (arrows_over(cv)) ov["arrows"] = save::arrows_json(*cv->arrow_layer(), f);
    else if (r.vectors && cv->arrow_layer()) ov["vectors"] = json::array{save::vectors_json(*cv->arrow_layer(), f)};
    save::Frame mf = f;                               // the voids', critical points' and flow lines' frame
    if (r.req.zoom || r.hires) mf.w = int(o.n), mf.h = int(o.n), mf.ext = map_ext;   // (voids, critical points)
    if (cv->flow_layer()) ov["flow"] = save::flow_json(*cv->flow_layer(), cv->flow_own_frame() ? f : mf);
    if (cv->void_layer()) ov["voids"] = save::voids_json(*cv->void_layer(), mf);
    if (cv->crit_layer()) ov["critical"] = save::critical_json(*cv->crit_layer(), mf);
    p["overlay"] = ov;
    // what the overlays are, in words, for a title that names them (the save option 'title_overlays'; each kind
    // only where its own save option draws it)
    json::array words;
    if (!cv->contour_layers().empty()) words.push_back(json::array{"contours", "contours"});
    if (arrows_over(cv))
        words.push_back(json::array{"arrows", arrows_of(o, r.req.field) == r.req.field ? "arrows" : "velocity arrows"});
    if (cv->flow_layer())
        if (const std::string w = flow_->title_words(); !w.empty()) words.push_back(json::array{"arrows", w});
    if (cv->void_layer()) words.push_back(json::array{"voids", "void outlines"});
    if (cv->crit_layer()) words.push_back(json::array{"critical", "critical points"});
    json::object b{{"kind", "map"},
                   {"options", opts},
                   {"title", plain_title()},
                   {"overlay_words", words},
                   {"hubble", opt_num(o.hubble())},
                   {"view", json::array{cv->view()[0], cv->view()[1], cv->view()[2], cv->view()[3]}},
                   {"panels", json::array{p}},
                   {"slice", nullptr}};
    if (o.dim == 3 && (r.hires || !(r.req.thickness > 1))) {
        const int a = r.hires ? r.hires->axis : r.req.axis;
        b["slice"] = json::object{{"name", std::string(1, "xyz"[a])},
                                  {"pos", r.hires ? r.hires->center : slice_centre(r)},
                                  {"text", map_where(r)},
                                  {"box", bool(o.box)},
                                  {"n", o.n},
                                  {"lo", o.box ? o.lo()[size_t(a)] : 0.0},
                                  {"length", o.box ? o.length()[size_t(a)] : double(o.n)}};
    }
    if (figure) *figure = std::move(b);
    else write_json(folder + "/figure.json", b);
}

namespace {
// a grid panel's voids (one pixel per unit of its extent, y down from its top) in its data frame, as voids_json gives
// the map's (explore_grid.grid_figure's panel_overlay drawn on the panel's axes)
json::object grid_voids_json(const ex::Overlay& ov, const std::array<double, 4>& e) {
    VoidLayer v;
    for (const auto& c : ov.circles) v.outlines.push_back({c.x, c.y, c.rx, c.ry, 0.0, false});
    for (const auto& c : ov.ellipses) v.outlines.push_back({c.x, c.y, c.rx, c.ry, c.angle, false});
    for (const auto& c : ov.dashed) v.outlines.push_back({c.x, c.y, c.rx, c.ry, 0.0, true});
    for (const auto& m : ov.marks) v.marks.push_back({m.x, m.y, m.own});
    save::Frame f;
    f.w = std::max(e[1] - e[0], 1e-300), f.h = std::max(e[3] - e[2], 1e-300), f.ext = e;
    return save::voids_json(v, f);
}
}  // namespace

void ExploreControls::write_grid_bundle(const std::string& folder, const json::object& opts_in,
                                        json::object* figure) const {
    const auto last = grid_->last();
    if (!last) throw std::runtime_error("no figure grid on screen");
    const json::object opts = save::options(opts_in);
    const GridResult& g = *last;
    json::object b{{"kind", "grid"},
                   {"options", opts},
                   {"rows", g.req.rows},
                   {"cols", g.req.cols},
                   {"merged", g.req.merged},
                   {"title", g.save_title},
                   {"slice", nullptr}};
    json::array panels;
    const GridSavePanel* first = nullptr;
    for (size_t k = 0; k < g.save.size(); k++) {
        if (!g.save[k]) {
            panels.push_back(nullptr);
            continue;
        }
        const GridSavePanel& sp = *g.save[k];
        if (!first) first = &sp;
        const std::string name = "panel" + std::to_string(k) + ".npy";
        save::write_npy(folder + "/" + name, sp.values(), sp.n1, sp.n0);
        save::Frame f;
        f.w = g.tile, f.h = g.tile_h, f.ox = sp.x0, f.oy = sp.y0, f.ext = sp.ext;
        const std::vector<ContourLayer> mine(g.contours.begin() + std::ptrdiff_t(sp.contours_begin),
                                             g.contours.begin() + std::ptrdiff_t(sp.contours_end));
        panels.push_back(json::object{
            {"values", name},
            {"log", sp.log},
            {"cmap", sp.cmap},
            {"classes", named_json(sp.cmap)},
            {"lo", sp.lo},
            {"hi", sp.hi},
            {"ext", json::array{sp.ext[0], sp.ext[1], sp.ext[2], sp.ext[3]}},
            {"names", json::array{sp.names[0], sp.names[1]}},
            {"box", sp.box},
            {"n", sp.n},
            {"corner", json::array{sp.corner[0], sp.corner[1]}},
            {"length", json::array{sp.length[0], sp.length[1]}},
            {"bar_label", sp.bar_label},
            {"bar_label_merged", sp.bar_label_merged},
            {"title", sp.title},
            {"label", sp.label},
            {"quantity", sp.quantity},
            {"hubble", opt_num(sp.hubble)},
            {"dim", sp.dim},
            {"overlay", json::object{{"vectors", sp.vectors < 0 ? json::array{} : json::array{save::vectors_json(g.vectors[size_t(sp.vectors)], f)}},
                                     {"contours", save::contours_json(mine, sp.levels, f)},
                                     {"labels", save::labels_json(sp.labels, f, sp.log)},
                                     {"voids", sp.voids ? json::value(grid_voids_json(*sp.voids, sp.ext))
                                                        : json::value(nullptr)}}},
            {"step", sp.step}});
    }
    b["panels"] = panels;
    // the nested zoom (explore_grid.draw_zoom_links_mpl): per pair of panels the square on the first one (its
    // fractions, y upward) and where the second sits from it
    if (g.req.zoom && !g.pairs.empty()) {
        json::array pairs;
        for (const auto& pr : g.pairs)
            pairs.push_back(json::array{pr.a, pr.b, json::array{pr.sq[0], pr.sq[1], pr.sq[2], pr.sq[3]}, pr.side});
        b["zoom"] = json::object{{"pairs", pairs}};
    } else if (g.req.zoom) {
        b["zoom"] = json::object{{"pairs", json::array{}}};
    }
    const bool slab = std::any_of(g.req.panels.begin(), g.req.panels.end(), [](const auto& p) { return p && p->thickness > 1; });
    if (first && first->dim == 3 && !slab) {
        const int a = g.req.axis;
        // the slice's place converted with the first panel's box (explore_grid: its h, its cells)
        for (const auto& p : g.req.panels)
            if (p) {
                const ex::OutputSet& o = *p->out;
                b["slice"] = json::object{{"name", std::string(1, "xyz"[a])},
                                          {"pos", g.req.position},
                                          {"text", g.req.position_text},
                                          {"box", bool(o.box)},
                                          {"n", o.n},
                                          {"lo", o.box ? o.lo()[size_t(a)] : 0.0},
                                          {"length", o.box ? o.length()[size_t(a)] : double(o.n)}};
                break;
            }
    }
    if (save::writes_pixels(opts)) {
        // the panels at full resolution (each at the largest panel's own pixels, enlarged only beside arrows); a borderless
        // figure's panels touch, so its full-resolution twin is merged
        GridRequest q = g.req;
        q.max_tile = int64_t(1) << 30;
        q.enlarge = false;
        q.geom = {};
        if (opts.at("kind").as_string() != "full") q.merged = true;
        const GridResult full = make_grid(q);
        save::write_npy_rgb(folder + "/rgb.npy", full.rgb, full.h, full.w);
        b["rgb"] = "rgb.npy";
        save::Frame f;
        f.w = full.w, f.h = full.h, f.ext = {0, double(full.w), double(full.h), 0};
        b["pixel_contours"] = save::contours_json(full.contours, {}, f);
        if (!full.vectors.empty()) {
            json::array vectors;
            for (const auto& a : full.vectors) vectors.push_back(save::vectors_json(a, f));
            b["pixel_vectors"] = vectors;
        }
        // each panel's voids clipped to its tile, and the nested zoom's squares and lines (picture pixels, y down)
        if (!full.voids.outlines.empty() || !full.voids.marks.empty()) {
            json::array rings, marks;
            for (const auto& r : full.voids.outlines)
                rings.push_back(json::array{r.x, r.y, r.rx, r.ry, r.angle, r.dashed,
                                            json::array{r.clip.x(), r.clip.y(), r.clip.width(), r.clip.height()}});
            for (const auto& d : full.voids.marks)
                marks.push_back(json::array{d.x, d.y, d.own,
                                            json::array{d.clip.x(), d.clip.y(), d.clip.width(), d.clip.height()}});
            b["pixel_voids"] = json::object{{"rings", rings}, {"marks", marks}};
        }
        if (full.links) {
            json::array rects, lines;
            for (const auto& r : full.links->rects) rects.push_back(json::array{r[0], r[1], r[2], r[3]});
            for (const auto& l : full.links->lines) lines.push_back(json::array{l[0], l[1], l[2], l[3]});
            b["pixel_links"] = json::object{{"rects", rects}, {"lines", lines},
                                            {"lw", std::max(1.0, double(full.tile) / 512.0)}};
        }
    }
    if (figure) *figure = std::move(b);
    else write_json(folder + "/figure.json", b);
}

void ExploreControls::save_to(const std::string& path, const std::string& how,
                              std::function<void(bool, const std::string&)> done) {
    auto say = [this, done](bool ok, const std::string& m) {
        if (status) status(m);
        if (done) done(ok, m);
    };
    auto screen = [this](const std::string& p) {
        const bool busy = view_->busy->isVisible();          // the busy line is not part of the picture
        view_->busy->hide();
        view_->canvas->finish_strokes();                     // (contour lines a thread still strokes)
        const bool ok = save::save_png(view_->canvas->picture(), p);
        view_->busy->setVisible(busy);
        return ok;
    };
    if (v3d_->shown()) {                             // the 3D view, a picture of pixels only
        const std::string png = save::format_of(path, "") == "png" ? path : path + ".png";
        try {
            if (!can_save()) throw std::runtime_error("the 3D view is not drawn yet");
            v3d_->save_png(png);
            say(true, "Saved " + png);
        } catch (const std::exception& e) {
            say(false, std::string("Not saved: ") + e.what());
        }
        return;
    }
    try {
        if (!can_save()) throw std::runtime_error(grid_->shown() ? "no figure grid on screen" : "no map on screen");
        if (how == "voids") {
            say(true, "Saved " + voids_->write_csv(path));
            return;
        }
        if (how == "screen") {
            if (!screen(path)) throw std::runtime_error("cannot write " + path);
            say(true, "Saved " + path + " as on screen");
            return;
        }
        if (!grid_->shown() && values_suffix(path)) {
            const MapResult& r = *shown_;
            const ex::OutputSet& o = *r.req.out;
            const MapExtent e = map_extent(r);
            const auto x = e.ext();
            say(true, "Saved " + save::save_values(path, r.plane.v, r.plane.n0, r.plane.n1, {x[0], x[2]}, {x[1], x[3]},
                                                   {std::string(1, "xyz"[e.rest[0]]), std::string(1, "xyz"[e.rest[1]])},
                                                   o.box ? "Mpc" : "cells"));
            return;
        }
        const json::object opts = save_options_;
        const std::string fmt_ = save::format_of(path, std::string(opts.at("format").as_string()));
        const std::string folder = save::bundle_folder();
        finish_lines();                 // (the lines on the screen once the worker has traced them: the figure's now)
        const bool grid = grid_->shown();
        // the app's own drawer takes the figure's description as it is (no figure.json written and read back)
        auto figure = save::native_figures_on() ? std::make_shared<json::object>() : nullptr;
        try {
            write_bundle(folder, opts, figure.get());
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove_all(folder, ec);
            throw;
        }
        const bool csv = !grid && opts.at("voids").as_bool() && voids_->outlines_shown();
        drawer_->start(folder, path, [this, path, fmt_, csv, screen, say](bool ok, const std::string& written,
                                                                                 const std::string& note) {
            if (ok) {
                std::string msg = "Saved " + written;
                if (csv) {                       // the voids drawn, beside the map ('_voids' not said twice)
                    const std::filesystem::path p(path);
                    std::string stem = p.stem().generic_string();
                    if (stem.size() >= 6 && stem.compare(stem.size() - 6, 6, "_voids") == 0) stem.resize(stem.size() - 6);
                    try {
                        msg += ", " + voids_->write_csv((p.parent_path() / (stem + "_voids.csv")).generic_string());
                    } catch (const std::exception& e) {
                        msg += std::string(" (void table not saved: ") + e.what() + ")";
                    }
                }
                say(true, msg + (note.empty() ? "" : "; " + note));
            } else if (note != "too_large" && (fmt_ == "png" || fmt_ == "tiff") && screen(path)) {
                say(true, "Saved " + path + " as on screen: " + written);
            } else {
                say(false, "Not saved: " + written);
            }
        }, figure);
    } catch (const std::exception& e) {
        say(false, std::string("Not saved: ") + e.what());
    }
}

QString ExploreControls::save_folder(bool* made) const {
    *made = false;
    if (!save_folder_.isEmpty() && QDir(save_folder_).exists()) return save_folder_;
    const std::string own = kept_folders(settings_).figures;
    const QString d = QDir(qs(own.empty() ? jobs::figures_root() : own)).filePath("explore");
    if (QDir(d).exists()) return d;
    *made = QDir().mkpath(d);
    return *made ? d : QDir::homePath();
}

QString ExploreControls::ask_save_path(const QString& name, const QString& filters, QString* chosen) {
    bool made = false;
    const QString folder = save_folder(&made), start = QDir(folder).filePath(name);
    const QString f = on_file_dialog ? on_file_dialog(start, filters, chosen)
                                     : QFileDialog::getSaveFileName(this, "Save image", start, filters, chosen);
    const QString into = f.isEmpty() ? QString() : QFileInfo(f).absolutePath();
    if (made && into != QFileInfo(start).absolutePath()) QDir().rmdir(folder);      // (not used: gone again)
    if (f.isEmpty()) return f;
    save_folder_ = into;
    if (settings_) settings_->setValue("explore/save_folder", into);
    return f;
}

void ExploreControls::save_image() {
    if (!can_save()) {
        if (v3d_->shown() && status) status("Not saved: the 3D view is not drawn yet");
        return;
    }
    if (v3d_->shown()) {
        const QString f = ask_save_path(qs(save_stem() + ".png"), "PNG image (*.png)", nullptr);
        if (f.isEmpty()) return;
        QApplication::setOverrideCursor(Qt::WaitCursor);
        save_to(ss(f), "", [](bool, const std::string&) { QApplication::restoreOverrideCursor(); });
        return;
    }
    const bool grid = grid_->shown();
    const std::string fmt0(save_options_.at("format").as_string());
    const auto images = save::file_filters();
    QStringList order;
    for (const auto& [f, t] : images)
        if (f == fmt0) order << qs(t);
    for (const auto& [f, t] : images)
        if (f != fmt0) order << qs(t);
    if (!grid) {
        order << kScreenFilter << kNpyFilter << kCsvFilter;
        if (voids_->outlines_shown()) order << kVoidFilter;
    }
    std::string ext0 = fmt0 == "tiff" ? "tif" : fmt0;
    QString chosen;
    const QString f = ask_save_path(qs(save_stem() + "." + ext0), order.join(";;"), &chosen);
    if (f.isEmpty()) return;
    std::string path = ss(f), how;
    if (chosen == kVoidFilter) {
        how = "voids";
    } else if (chosen == kScreenFilter) {
        how = "screen";
        path = save::with_format(path, "png");
    } else if (!values_suffix(path)) {
        std::string by_filter = fmt0;
        for (const auto& [k, t] : images)
            if (qs(t) == chosen) by_filter = k;
        const std::string fmt_ = save::format_of(path, by_filter);
        if (fmt_ != fmt0) {
            json::object o = save_options_;
            o["format"] = fmt_;
            set_save_options(o);
        }
        path = save::with_format(path, fmt_);
    }
    QApplication::setOverrideCursor(Qt::WaitCursor);
    save_to(path, how, [](bool, const std::string&) { QApplication::restoreOverrideCursor(); });
}

}  // namespace lamina::app
