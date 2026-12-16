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
#include <QSettings>
#include <QDir>
#include <QFileDialog>
#include <QPainter>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QTableWidget>
#include <QHeaderView>
#include <QAbstractItemView>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <map>
#include <mutex>
#include <optional>
#include <chrono>
#include <thread>
#include <set>
#include <sstream>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#endif

#include "explore_canvas.h"
#include "explore_critical_ui.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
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

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;
namespace json = boost::json;

// ------------------------------------------------------------------------------------------------ the map's making
struct MapRequest {
    uint64_t serial = 0;
    std::shared_ptr<const ex::OutputSet> out, other;      // other: the difference map's B
    std::string field, component, gradient = "stored", cmap = "viridis", compare_mode = "diff", range_mode = "cube";
    int axis = 0;
    int64_t index = 0, thickness = 1;
    double smooth_mpc = 0, clip = 1.0;
    bool smooth3d = false, log = false, symmetric = false, arrows = false, contours = false;
    std::optional<std::pair<double, double>> fixed;       // a fixed range in the bar's units
    int detail = ct::kDetail;
    int64_t target = 1024;                                // the map's larger side on screen (device pixels)
    std::array<double, 4> view{0, 0, 1, 1};               // the canvas's view zoom (fractions of the picture)
    std::shared_ptr<const ZoomShot> zoom;                 // a zoom's region in place of the slice (explore_zoom_ui)
    bool zoom_stretch = false;                            // ... its own colour range (else the map's: choice 32)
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
    double cell = 1;                    // the plane's cell side (Mpc, or cells without a box)
    std::string shown_field;            // the field drawn (a zoom without the field asked for: density)
    std::optional<ex::HiresGeom> hires; // a hi-res plane's geometry (its own frame, cells, title)
    double cell1 = 0;                   // the column cells' side when they differ from the rows' (a stack's cut)
    std::string range_note;             // where the colours come from when not the plane's own
    std::optional<ex::Arrows> arrows;
    std::optional<ct::MapLines> lines;
    std::vector<ContourLayer> layers;   // the contour lines: per level a path in image pixels, its colour, width, dash
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;       // the levels on the colour bar
    CanvasPrep prep;                    // the picture shrunk and the contours stroked for the canvas asking
    std::string note;                   // said under the map (a refusal's reason, a slab's)
};

// the on-screen colour bar of a log map shows rho/rho-bar values on a log axis, so its label says 'log scale' (a saved
// figure's bar shows log10 values under 'log10 ...', choice 30's contour labels match it)
std::string screen_bar_label(const std::string& bar, bool log) {
    const std::string head = "log₁₀ ";
    if (!log || bar.rfind(head, 0) != 0) return bar;
    return bar.substr(head.size()) + " (log scale)";
}

namespace {

double cell_of(const ex::OutputSet& o, int64_t n) {
    if (!o.box || n <= 0) return double(o.n) / double(std::max<int64_t>(1, n));
    return o.length()[0] / double(n);
}

// the colour range of a field over the whole cube (reviewed choice 20): 16 x-planes, smoothed as the map is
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

private:
    std::mutex m_;
    std::map<std::string, std::pair<double, double>> map_;
};
RangeCache g_ranges;

std::string range_key(const MapRequest& q, double sigma) {
    char key[512];
    std::snprintf(key, sizeof key, "%s|%s|%s|%s|%d|%.6g|%d|%.6g", q.out->root.c_str(), q.field.c_str(),
                  q.component.c_str(), q.gradient.c_str(), int(q.log), q.clip, int(q.symmetric), sigma);
    return key;
}

// the whole cube's range of a map's field when it was found already (a coarse preview takes the full map's colours)
std::optional<std::pair<double, double>> kept_cube_range(const MapRequest& q) {
    if (!q.out || q.range_mode != "cube" || q.smooth3d || q.fixed) return std::nullopt;
    return g_ranges.get(range_key(q, q.smooth_mpc > 0 ? q.smooth_mpc / cell_of(*q.out, q.out->n) : 0.0));
}

std::pair<double, double> whole_cube_range(const MapRequest& q, double sigma) {
    const ex::OutputSet& o = *q.out;
    const std::string key = range_key(q, sigma);
    if (auto v = g_ranges.get(key)) return *v;
    std::vector<double> all;
    const auto planes = o.dim == 2 ? std::vector<int64_t>{0} : ex::range_planes(o.n, 16);
    for (ex::Plane& p : ex::slices(o, q.field, o.dim == 2 ? 2 : 0, planes, q.component, q.gradient)) {
        ex::smooth(p, sigma, o.wraps());
        all.insert(all.end(), p.v.begin(), p.v.end());
    }
    const auto r = ex::value_range(all, q.log, q.clip, 100.0 - q.clip, q.symmetric, true);
    g_ranges.put(key, r);
    return r;
}

std::shared_ptr<MapResult> make_map(const MapRequest& q) {
    auto r = std::make_shared<MapResult>();
    r->req = q;
    r->shown_field = q.field;
    const ex::OutputSet& o = *q.out;
    const double sigma = q.smooth_mpc > 0 ? q.smooth_mpc / cell_of(o, o.n) : 0.0;
    const bool slab = q.thickness > 1 && o.dim == 3 && q.hires.empty();
    if (!q.hires.empty()) {             // a hi-res plane or a stack's (explore_hires): its own frame and cells
        if (ex::is_stack(q.hires) && !q.preview) {
            static const char* slow = std::getenv("LAMINA_SLOW_STACK_PLANE");   // (tests: a plane takes this long)
            if (slow && std::atoi(slow) > 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(slow)));
        }
        ex::HiresPlane h = ex::is_stack(q.hires)
                               ? ex::stack_plane(q.hires, q.stack_index, q.field, q.component, q.axis,
                                                 q.max_side > 0 ? q.max_side : ex::kHiresMaxSide)
                               : ex::pts_plane(o, q.hires, q.field, q.component, q.hires_central);
        r->plane = std::move(h.plane);
        const ex::HiresGeom& g = h.geom;
        const double c0 = (g.e0[1] - g.e0[0]) / double(std::max<int64_t>(1, r->plane.n0));
        const double c1 = (g.e1[1] - g.e1[0]) / double(std::max<int64_t>(1, r->plane.n1));
        if (q.smooth_mpc > 0 && c0 > 0 && c1 > 0) {   // one length in Mpc on every grid (21); wraps only a whole box (10)
            const auto lo = o.lo(), len = o.length();
            auto whole = [&](int a, const std::array<double, 2>& e) {
                const double L = len[size_t(a)];
                return o.box && std::abs(e[0] - lo[size_t(a)]) < 1e-6 * L && std::abs(e[1] - lo[size_t(a)] - L) < 1e-6 * L;
            };
            ex::smooth2_fft(r->plane, q.smooth_mpc / c0, q.smooth_mpc / c1,
                            o.wraps() && whole(g.rest[0], g.e0) && whole(g.rest[1], g.e1), ex::kSmoothFftAbove);
        }
        r->cell = c0;
        r->cell1 = c1;
        r->hires = g;
        if (g.stale) r->note = "its points file changed after this run";
    } else if (q.zoom) {                        // the zoom's region (explore_zoom._render_zoom): the comparison shows A alone
        auto p = zoom_field_plane(*q.zoom, q.field, q.component);
        if (!p) {
            p = zoom_field_plane(*q.zoom, "density", "");
            r->shown_field = "density";
            r->note = "this field is not in the zoom: density shown";
        }
        if (!p) throw std::runtime_error("the zoom has no density");
        r->plane = std::move(*p);
        r->cell = (q.zoom->region.a0[1] - q.zoom->region.a0[0]) / double(std::max<int64_t>(1, r->plane.n0));
        if (q.other) r->note += std::string(r->note.empty() ? "" : " · ") + "the comparison applies to the slice map: "
                                "the zoom shows A";
        if (q.zoom->ps && ex::is_gradient_field(q.field) && !q.zoom->exact)
            r->note += std::string(r->note.empty() ? "" : " · ") + "its velocity derivatives are the stream average "
                       "(a point evaluation has no mean field)";
        else if (q.zoom->ps && ex::is_gradient_field(q.field) && !ex::zoom_mean_field(o))
            r->note += std::string(r->note.empty() ? "" : " · ") + "its velocity derivatives are the stream average "
                       "(this output's run stored the stream average)";
        if (q.zoom->mass_weighted_map)
            r->note += std::string(r->note.empty() ? "" : " · ") + "the zoom's velocities are volume-weighted, this "
                       "older output's mass-weighted";
    } else if (q.other) {                       // a difference map (choice 23: across resolutions on the coarser cells)
        const ex::OutputSet& b = *q.other;
        const int64_t m = std::min(o.n, b.n);
        const int64_t ic = q.index * m / o.n;
        const double sm = q.smooth_mpc > 0 ? q.smooth_mpc / cell_of(o, m) : 0.0;
        auto plane_of = [&](const ex::OutputSet& s) {
            ex::Plane p = s.n > m ? ex::matched_plane(s, m, q.field, q.axis, ic, q.component, q.gradient)
                                  : slab ? ex::slab_plane(s, q.field, q.axis, ic, q.thickness, q.component, q.gradient)
                                         : ex::slice(s, q.field, q.axis, ic, q.component, q.gradient);
            ex::smooth(p, sm, o.wraps());
            return p;
        };
        const ex::Plane a = plane_of(o), bb = plane_of(b);
        r->plane = a;
        for (size_t k = 0; k < a.v.size(); k++) {
            const double x = a.v[k], y = bb.v[k];
            r->plane.v[k] = q.compare_mode == "ratio"
                                ? (x > 0 && y > 0 ? std::log10(x / y) : std::numeric_limits<double>::quiet_NaN())
                                : x - y;
        }
        r->compared = true;
        r->cell = cell_of(o, m);
        if (o.n != b.n)
            r->note = "the " + std::to_string(std::max(o.n, b.n)) + "³ grid averaged onto the " + std::to_string(m) +
                      "³ cells";
    } else if (slab) {                   // choice 24: k cells averaged along the axis
        r->plane = ex::slab_plane(o, q.field, q.axis, q.index, q.thickness, q.component, q.gradient);
        ex::smooth(r->plane, sigma, o.wraps());
        r->cell = cell_of(o, o.n);
    } else {
        r->plane = ex::map_plane(o, q.field, q.axis, q.index, q.component, q.gradient, sigma, q.smooth3d);
        r->cell = cell_of(o, o.n);
    }
    const int64_t n0 = r->plane.n0, n1 = r->plane.n1;
    // the picture: x along the plane's rows, y its columns, upward
    std::vector<double> img(size_t(n0 * n1));
    {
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
    const bool log = q.log && !r->compared;
    const bool sym = r->compared || q.symmetric;
    std::optional<std::pair<double, double>> vr = q.fixed ? q.fixed : q.preview_range;
    if (!vr && q.zoom && !q.zoom_stretch) {          // choice 32: the map's colours (the field's, as dragged)
        const auto& c = q.zoom->colours;
        if (c && c->field == r->shown_field && c->component == (r->shown_field == q.field ? q.component : "") &&
            c->log == log)
            vr = c->range;
        else if (q.range_mode == "cube" && !q.smooth3d && q.cmap != ex::kWebCmap && r->shown_field == q.field)
            vr = whole_cube_range(q, sigma), r->cube_range = true;
    }
    if (!vr && r->hires && q.range_mode == "cube" && q.cmap != ex::kWebCmap) {
        // choice 40: the grid map's colours (the whole cube's range of the same field, smoothed by the same length),
        // so the colours hold while stepping and between the grid and the hi-res plane; a field the grid lacks: a
        // stack's range sampled through it, a single plane its own
        const auto names = o.field_names();
        if (std::find(names.begin(), names.end(), q.field) != names.end() && o.dim == 3) {
            try {
                vr = whole_cube_range(q, sigma);
                r->cube_range = true;
                r->range_note = "the grid's range";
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
    if (!vr && !q.zoom && q.hires.empty() && q.range_mode == "cube" && !r->compared && !slab && !q.smooth3d &&
        q.cmap != ex::kWebCmap) {
        vr = whole_cube_range(q, sigma);
        r->cube_range = true;
    }
    auto c = ex::colorize(std::move(img), r->compared ? "RdBu_r" : q.cmap, log, q.clip, 100.0 - q.clip, sym, vr, true);
    r->rgb = std::move(c.rgb);
    r->w = int(n0), r->h = int(n1);
    r->lo = c.vmin, r->hi = c.vmax;
    r->nodata = c.nodata;
    if (q.arrows && !r->compared && !q.zoom && q.hires.empty() && ex::is_vector_field(q.field))
        r->arrows = ex::arrow_field(o, q.field, q.axis, q.index, 32, sigma, q.gradient);
    ex::ForegroundRead::reads_done();          // (read all it needs: a background grid load goes on while it computes)
    if (q.contours) {
        ct::TraceOptions t;
        // the window shown (choice 6: traced at the screen's resolution): image fractions -> plane rows / columns
        t.window.r0 = int64_t(std::floor(q.view[0] * n0));
        t.window.r1 = int64_t(std::ceil(q.view[2] * n0));
        t.window.c0 = n1 - int64_t(std::ceil(q.view[3] * n1));
        t.window.c1 = n1 - int64_t(std::floor(q.view[1] * n1));
        t.target = q.target;
        t.periodic = o.wraps() && !r->compared && !q.zoom && q.hires.empty() && n0 == o.n;
        t.diverging = sym;
        t.min_px = 6.0;                  // choice 25: crowded levels thinned below 6 screen pixels apart
        r->lines = ct::map_lines(r->plane.v, n0, n1, r->shown_field, r->lo, r->hi, log, r->compared ? "RdBu_r" : q.cmap,
                                 r->compared, q.detail, t);
        if (r->lines) {
            const auto& m = *r->lines;
            const auto image_lines = ct::image_lines(m);
            for (size_t k = 0; k < image_lines.size(); k++) {
                const auto& c = m.colours[k];
                ContourLayer L;
                L.colour = QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2]));
                L.width_pt = m.styles[k].width;
                L.dashed = m.styles[k].dashed;
                for (const auto& ln : image_lines[k]) {
                    if (ln.pts.empty()) continue;
                    L.path.moveTo(ln.pts[0][0], ln.pts[0][1]);
                    for (size_t i = 1; i < ln.pts.size(); i++) L.path.lineTo(ln.pts[i][0], ln.pts[i][1]);
                    if (ln.closed) L.path.closeSubpath();
                }
                r->marks.emplace_back(m.levels[k], L.colour);
                r->layers.push_back(std::move(L));
            }
            for (const auto& l : m.labels) {
                const auto& c = m.colours[l.level];
                r->labels.push_back({l.i + 0.5, double(m.cols) - l.j - 0.5, l.angle, qs(l.text),
                                     QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2])), m.levels[l.level]});
            }
        }
    }
    // what the canvas would do when it draws the map, done here (off the screen's thread): the shown part shrunk by
    // area to its pixels, the contour layer stroked
    if (!q.geom.size.isEmpty()) {
        const double aspect = r->hires && r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
        const CanvasLayout L = canvas_layout(q.geom, r->w, r->h, aspect);
        r->prep.src = L.src, r->prep.size = L.px;
        r->prep.scaled = shrink_shown(r->rgb.data(), r->w, r->h, L.src, L.px);
        if (!r->layers.empty()) {
            r->prep.key = contour_key(q.geom, r->w, r->h, aspect);
            r->prep.contours = stroke_contours(r->layers, r->prep.key);
        }
    }
    return r;
}

}  // namespace


// RENDER-AHEAD for slice stacks (explore_ahead.py, reviewed): while a stack's plane is shown, background threads make
// its neighbours along the axis shown -- first in the direction last stepped, as many a side as fit in the budget
// (a quarter of the memory, at most 24 GB, at most 256 a side) -- so the next steps draw at once. The planes kept are
// exactly the map worker's (make_map). Reviewed (choice 42): the window shrinks when the machine runs short of memory
// (macOS's memory-pressure warning, or less than a tenth of it free when a plane is kept) and grows back once it is
// free again; a stack still being written drops only its cuts across the slices when a slice is added.
class StackAhead {
public:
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
        add(q.hires), add(q.field), add(q.component), add(q.gradient), add(q.cmap), add(q.range_mode);
        std::snprintf(b, sizeof b, "%d|%.9g|%.9g|%d|%d|%d|%d", q.axis, q.smooth_mpc, q.clip, int(q.log),
                      int(q.symmetric), int(q.hires_central), int(q.smooth3d));
        add(b);
        if (q.fixed) {
            std::snprintf(b, sizeof b, "%.12g,%.12g", q.fixed->first, q.fixed->second);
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
        return q.hires + '|' + q.field + '|' + q.component + '|' + q.cmap + b;
    }
    // the plane of 'q' is kept (drawn at once: no quick preview needed; one being made still gets its preview)
    bool ready(const MapRequest& q) {
        const auto key = std::make_pair(family(q), q.stack_index);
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

    // the worker's map: from the window (waiting while a thread makes it), else made here and kept
    std::shared_ptr<MapResult> make(const MapRequest& q) {
        const auto key = std::make_pair(family(q), q.stack_index);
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
            r = make_map(q);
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

    // the plane of 'q' is shown: make its neighbours (the direction from the last plane asked for first)
    void want(const MapRequest& q) {
        const std::string fam = family(q);
        std::lock_guard<std::mutex> l(m_);
        const int dir = last_fam_ != fam ? 0 : q.stack_index > last_k_ ? 1 : q.stack_index < last_k_ ? -1 : dir_;
        dir_ = dir, last_fam_ = fam, last_k_ = q.stack_index;
        for (auto it = kept_.begin(); it != kept_.end();)          // another field, colours, stack: a new window
            if (it->first.first != fam) {
                total_ -= it->second.second;
                it = kept_.erase(it);
            } else {
                ++it;
            }
        for (auto it = failed_.begin(); it != failed_.end();) it = it->first != fam ? failed_.erase(it) : std::next(it);
        target_ = q;
        has_target_ = true;
        try {
            n_ = ex::stack_cells(q.hires, q.axis);
        } catch (const std::exception&) {
            n_ = 0;
        }
        while (int(threads_.size()) < workers_) threads_.emplace_back([this] { run(); });
        cv_.notify_all();
    }

    void clear() {
        std::lock_guard<std::mutex> l(m_);
        kept_.clear(), failed_.clear();
        total_ = 0, plane_bytes_ = 0;
        has_target_ = false;
        last_fam_.clear();
        cv_.notify_all();
    }

    json::object stats() {
        std::lock_guard<std::mutex> l(m_);
        return json::object{{"made", made_},     {"hits", hits_},   {"kept", int64_t(kept_.size())},
                            {"reach", reach()},  {"budget", budget_}, {"bytes", total_},
                            {"pressure", pressure_events_}};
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
        if (plane_bytes_ <= 0) return 16;
        return std::max<int64_t>(1, std::min<int64_t>(256, (int64_t(room() / double(plane_bytes_)) - 1) / 2));
    }
    static int64_t bytes_of(const MapResult& r) {
        int64_t n = int64_t(r.plane.v.size() * 8 + r.rgb.size());
        n += int64_t(r.prep.scaled.sizeInBytes() + r.prep.contours.sizeInBytes());
        for (const auto& L : r.layers) n += int64_t(L.path.elementCount()) * 24;
        return n;
    }
    void keep(const std::pair<std::string, int64_t>& key, const std::shared_ptr<MapResult>& r) {
        const int64_t nb = bytes_of(*r);
        if (auto it = kept_.find(key); it != kept_.end()) total_ -= it->second.second;
        kept_[key] = {r, nb};
        total_ += nb;
        plane_bytes_ = nb;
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
        while (double(total_) > room() && kept_.size() > 1) {
            auto far = kept_.end();
            int64_t fd = -1;
            for (auto it = kept_.begin(); it != kept_.end(); ++it) {
                const int64_t d = it->first.first != last_fam_ ? INT64_MAX : std::llabs(it->first.second - last_k_);
                if (d > fd) fd = d, far = it;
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
    bool in_window(const std::pair<std::string, int64_t>& key) const {
        return has_target_ && key.first == last_fam_ && std::llabs(key.second - last_k_) <= reach();
    }
    void run() {
        for (;;) {
            MapRequest q;
            std::pair<std::string, int64_t> key;
            {
                std::unique_lock<std::mutex> l(m_);
                for (;;) {
                    if (stop_) return;
                    bool found = false;
                    if (has_target_ && n_ > 0) {
                        const int64_t R = reach();
                        for (int64_t j = 1; j <= R && !found; j++)
                            for (int s : {dir_ >= 0 ? 1 : -1, dir_ >= 0 ? -1 : 1}) {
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
            }
            q.stack_index = key.second;
            try {
                q.index = ex::stack_grid_index(*q.out, q.hires, key.second, q.axis);
            } catch (const std::exception&) {
            }
            std::shared_ptr<MapResult> r;
            try {
                r = make_map(q);
            } catch (const std::exception&) {
            }
            std::lock_guard<std::mutex> l(m_);
            if (!r) failed_.insert(key);
            else if (in_window(key)) {
                keep(key, r);
                made_++;
            }
            making_.erase(key);
            cv_.notify_all();
        }
    }

    int workers_;
    std::mutex m_;
    std::condition_variable cv_;
    std::map<std::pair<std::string, int64_t>, std::pair<std::shared_ptr<MapResult>, int64_t>> kept_;
    std::set<std::pair<std::string, int64_t>> making_, failed_;
    MapRequest target_;
    bool has_target_ = false, stop_ = false;
    std::string last_fam_;
    int64_t last_k_ = 0, n_ = 0;
    int dir_ = 0;
    int64_t total_ = 0, plane_bytes_ = 0, made_ = 0, hits_ = 0, pressure_events_ = 0;
    double budget_ = 0, full_budget_ = 0;
    std::vector<std::thread> threads_;
#ifdef __APPLE__
    dispatch_source_t src_ = nullptr;
#endif
};


// one map at a time on its own thread; a request waiting is replaced by a newer one (only the latest is served)
class MapWorker {
public:
    using Done = std::function<void(std::shared_ptr<MapResult>, uint64_t)>;   // the map and the serial asked
    using Failed = std::function<void(std::string, uint64_t)>;
    MapWorker(QObject* context, Done done, Failed failed, StackAhead* ahead = nullptr)
        : context_(context), done_(std::move(done)), failed_(std::move(failed)), ahead_(ahead),
          thread_([this] { loop(); }) {}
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
        }
        cv_.notify_all();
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
            const bool stack = ahead_ && ex::is_stack(q.hires) && q.stack_index >= 0;
            try {
                const ex::ForegroundRead first;     // (the background grid load waits meanwhile)
                r = stack ? ahead_->make(q) : make_map(q);
            } catch (const ex::Smooth3DRefused& e) {
                why = e.what();
            } catch (const std::exception& e) {
                why = std::string("The map could not be made: ") + e.what();
            }
            if (r)
                QMetaObject::invokeMethod(context_, [d = done_, r, s = q.serial] { d(r, s); }, Qt::QueuedConnection);
            else
                QMetaObject::invokeMethod(context_, [f = failed_, why, s = q.serial] { f(why, s); },
                                          Qt::QueuedConnection);
        }
    }
    QObject* context_;
    Done done_;
    Failed failed_;
    StackAhead* ahead_ = nullptr;
    std::mutex m_;
    std::condition_variable cv_;
    std::optional<MapRequest> pending_;
    bool stop_ = false;
    std::thread thread_;
};

// ------------------------------------------------------------------------------------------------ ExploreView
ExploreView::ExploreView(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    title = new QLabel("<b>Explore</b>");
    title->setWordWrap(true);
    v->addWidget(title);
    canvas = new MapCanvas;
    v->addWidget(canvas, 1);
    view3d = new View3D;
    view3d->setVisible(false);
    v->addWidget(view3d, 1);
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
    answer = new QLabel("");
    answer->setWordWrap(true);
    v->addWidget(answer);
    streams = new QTableWidget(0, 6);
    streams->setHorizontalHeaderLabels({"stream", QString::fromUtf8("ρ/ρ̄"), "v (km/s)", "|v|", "came from q (Mpc)",
                                        "value"});
    streams->verticalHeader()->setVisible(false);
    streams->setEditTriggers(QAbstractItemView::NoEditTriggers);
    auto* hdr = streams->horizontalHeader();
    hdr->setSectionResizeMode(QHeaderView::ResizeToContents);
    hdr->setSectionResizeMode(4, QHeaderView::Stretch);      // 'came from q': three coordinates
    const QFontMetrics fm = hdr->fontMetrics();
    hdr->setMinimumSectionSize(fm.horizontalAdvance(QString::fromUtf8("ρ/ρ̄")) + 3 * fm.averageCharWidth());
    streams->setMaximumHeight(170);
    streams->setVisible(false);                  // while a tessellation is loaded (or it still holds an answer)
    v->addWidget(streams);
}

// ------------------------------------------------------------------------------------------------ ExploreControls
ExploreControls::ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                                 std::function<std::vector<std::string>()> custom_dirs, QSettings* settings,
                                 QWidget* parent)
    : QWidget(parent), view_(view), data_root_(std::move(data_root)), custom_dirs_(std::move(custom_dirs)),
      settings_(settings) {
    save_options_ = save::loads(settings_ ? ss(settings_->value("explore/save_options", "").toString()) : "");
    build();
    // fields fill their row on every platform (macOS's style keeps them at their size hint, so a long snapshot name or
    // a wide combo pushed the row's buttons past the column's edge)
    for (QFormLayout* f : findChildren<QFormLayout*>())
        f->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    drawer_ = new save::Drawer(this);
    save_tips();
    {
        const char* e = std::getenv("LAMINA_STACK_WORKERS");
        ahead_ = std::make_unique<StackAhead>(e && std::atoi(e) > 0 ? std::atoi(e) : 3);
    }
    worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r, uint64_t serial) { drawn(std::move(r), serial); },
        [this](std::string why, uint64_t s) { failed(why, s); }, ahead_.get());
    preview_worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r, uint64_t serial) { preview_drawn(std::move(r), serial); },
        [](std::string, uint64_t) {});        // (the full map's own making says what is wrong, if anything is)
    view_->canvas->on_hover = [this](int x, int y) { hover(x, y); };
    view_->canvas->on_click_at = [this](double x, double y) {
        const auto m = to_map_px(x, y);
        voids_->click(m[0], m[1]);
        server_click(int(std::floor(x)), int(std::floor(y)));
    };
    view_->canvas->on_rect = [this](double x0, double y0, double x1, double y1) {
        if (grid_->shown()) {                        // the nested zoom: the next panel shows the square
            if (grid_->zoom_on()) grid_->zoom_drag(x0, y0, x1, y1);
            return;
        }
        dragged(x0, y0, x1, y1);
    };
    zoom_->changed = [this] {
        view_note();
        render();
        grid_->zoom_next();                          // a nested zoom's exact square waiting for the map's zoom
    };
    zoom_->on_back = [this] { zoom_back(); };
    zoom_->answer = [this](const std::string& t) { view_->answer->setText(qs(t)); };
    server_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    server_->on_load_start = [this] { zoom_->drop_point_memo(); };
    auto streams_shown = [this] {
        view_->streams->setVisible(server_->phase() == "running" || view_->streams->rowCount() > 0);
    };
    server_->started = [this, streams_shown] {
        streams_shown();
        carry_zoom(true);                 // a zoom window kept from another output: evaluated here now
    };
    server_->stopped = streams_shown;
    server_->failed = [this](const std::string& why) {   // (a point zoom's own failure goes to its own line)
        view_->answer->setText(qs("⚠ " + why));
        if (grid_->shown() && grid_->zoom_on()) grid_->refresh();   // squares waiting on a load: magnified, why
    };
    zoom_->on_out = [this] { zoom_out(); };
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
        c.component = ss(component_->currentText());
        c.gradient = gradient();
        c.cmap = ss(cmap_->currentText());
        c.log = log_->isChecked() && c.cmap != ex::kWebCmap;
        c.symmetric = current_->diverging(c.field, c.component);
        c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
        c.contours = contours_->isEnabled() && contours_->isChecked();
        c.contour_detail = detail_->value();
        c.scalar_dataset = current_->scalar_dataset();
        c.clip = clip_->value();
        c.smooth_mpc = current_->box ? smooth_->value() : smooth_->value() * cell_mpc(*current_);
        c.axis = current_->dim == 2 ? 2 : axis_->currentIndex();
        c.index = index_->value();
        if (fixed_->isChecked()) {
            bool a = false, b = false;
            const double lo = vmin_->text().toDouble(&a), hi = vmax_->text().toDouble(&b);
            if (a && b && hi > lo && (!c.log || lo > 0))
                c.fixed = std::pair<double, double>{c.log ? std::log10(lo) : lo, c.log ? std::log10(hi) : hi};
        }
        c.label = current_->field_label(c.field, current_->gradient_family(c.field, c.gradient));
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
    v3d_->pick_void = [this](int64_t row) { voids_->pick_row(row); };
    v3d_->void_text = [this](int64_t row, bool short_text) { return voids_->info(row, short_text); };
    v3d_->map_back = [this] { render(); };
    v3d_->status = [this](const std::string& t) {
        if (status) status(t);
    };
    crit_->changed = [this] { voids_redraw(); };
    flow_->changed = [this] { voids_redraw(); };
    grid_->on_result = [this](std::shared_ptr<GridResult> r) { grid_shown(std::move(r)); };
    // each panel's own voids (explore_voids._panel_voids); the nested zoom's squares evaluated as the map's zoom is
    grid_->panel_voids = [this](std::shared_ptr<const ex::OutputSet> o) { return voids_->panel_set(std::move(o)); };
    grid_->server = server_;
    grid_->zoom = zoom_;
    grid_->repo = jobs::places().repo;
    grid_->data_root = data_root_;
    grid_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    grid_->on_save = [this] { save_image(); };
    grid_->on_options = [this] { open_save_options(); };
    grid_->on_leave = [this] {
        grid_follow_.reset();
        view_->canvas->set_panel_labels({});
        view_->canvas->set_links({}, {}, {});
        view_->colorbar->show();
        shown_.reset();                          // the map again, drawn anew
        previewing_ = false;
        pic_key_.clear();
        render();
    };
    crit_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    voids_->status = [this](const std::string& m) {
        if (status) status(m);
    };
    voids_->go_to = [this](int axis, double mpc) {         // the slice through a void's centre, along the map's axis
        if (!current_ || current_->dim != 3 || axis != axis_->currentIndex()) return;
        const double cell = current_->length()[size_t(axis)] / double(current_->n);
        int64_t i = int64_t(std::floor((mpc - current_->lo()[size_t(axis)]) / cell)) % current_->n;
        if (i < 0) i += current_->n;
        index_->setValue(int(i));
    };
    view_->canvas->on_view_changed = [this] {
        view_note();
        if (contours_->isChecked()) schedule_render(250);     // the lines traced again for the part shown
    };
}

// ---- the map's whole grid in the background (explore.py FullLoadWorker, _maybe_load_full, _full_loaded): one load at
// a time; a load another map no longer wants stops first, then the latest starts
class FullLoader {
public:
    struct Job {
        ex::FullLoadPlan plan;
        std::shared_ptr<ex::LoadProgress> progress;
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
            return;                       // this grid is loading already
        }
        if (next_) {
            if (plan && next_->plan.key == plan->key) return;
            ex::end_loading(next_->plan); // a load that was to follow is not wanted any more
            next_.reset();
        }
        if (!plan) {
            if (job_) job_->progress->cancel = true;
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
        last_error = err;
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
};

ExploreControls::~ExploreControls() {
    loader_.reset();                      // (first: a z-plane read may wait for its load)
    worker_.reset();
}

void ExploreControls::maybe_load_full(const MapRequest& q) {
    std::optional<ex::FullLoadPlan> plan;
    if (q.hires.empty() && !q.other && q.out) {
        try {
            plan = ex::full_load_plan(q.out, q.field, q.component, q.gradient);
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
        load_note_->setToolTip("");
        load_note_->setVisible(false);
        return;
    }
    const int64_t done = job->progress->done.load(), total = job->progress->total.load();
    const int64_t all = total > 0 ? total : std::max<int64_t>(1, job->plan.bytes);
    const int axis = axis_->currentIndex();
    std::string other;
    for (int i = 0; i < 3; i++)
        if (i != axis) other += std::string(other.empty() ? "" : " and ") + "xyz"[i];
    char b[96];
    std::snprintf(b, sizeof b, "%s planes loading… %d%%", other.c_str(),
                  int(std::min<int64_t>(100, 100 * done / all)));
    load_note_->setText(b);
    char t[256];
    std::snprintf(t, sizeof t, "%s: the whole grid is read in the background (%.1f GB), so that every plane along every "
                  "axis shows at once", job->plan.label.c_str(), double(job->plan.bytes) / 1e9);
    load_note_->setToolTip(t);
    load_note_->setVisible(true);
}

json::object ExploreControls::ahead_stats() const { return ahead_->stats(); }

std::shared_ptr<ex::OutputSet> ExploreControls::current_output() const { return current_; }

double ExploreControls::cell_mpc(const ex::OutputSet& o) const { return cell_of(o, o.n); }

std::string ExploreControls::gradient() const {
    return ps_gradient_->isEnabled() ? ss(ps_gradient_->currentData().toString()) : std::string("stored");
}

void ExploreControls::build() {
    auto* col = new QVBoxLayout(this);
    col->setContentsMargins(0, 0, 0, 0);
    // ---- Output
    auto* og = new QGroupBox("Output");
    auto* of = new QFormLayout(og);
    sim_ = new QComboBox;
    sim_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    sim_->setMinimumContentsLength(16);
    sim_->setToolTip("The simulation whose outputs to show; the custom snapshots and the files opened by hand have "
                     "entries of their own");
    auto* refresh = new QToolButton;
    refresh->setText(QString::fromUtf8("↻"));
    refresh->setToolTip("Look for outputs again");
    connect(refresh, &QToolButton::clicked, this, [this] { refresh_outputs(); });
    auto* open = new QToolButton;                 // (explore.py's '…': any output's grid file; here a folder too)
    open->setObjectName("open_output");
    open->setText(QString::fromUtf8("…"));
    open->setToolTip("Open an output that is not listed: one of its grid files, or a folder of outputs. It is listed "
                     "under 'Opened files' and kept there in the next session");
    open->setPopupMode(QToolButton::InstantPopup);
    auto* om = new QMenu(open);
    connect(om->addAction(QString::fromUtf8("Grid File…")), &QAction::triggered, this, [this] { open_dialog(false); });
    connect(om->addAction(QString::fromUtf8("Folder…")), &QAction::triggered, this, [this] { open_dialog(true); });
    open->setMenu(om);
    auto* srow = new QHBoxLayout;
    srow->addWidget(sim_, 1);
    srow->addWidget(refresh);
    srow->addWidget(open);
    of->addRow("Simulation", srow);
    snap_ = new QComboBox;
    snap_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    snap_->setMinimumContentsLength(16);
    snap_->setToolTip("The snapshot, by redshift (earliest first, today last); a custom run by its name");
    of->addRow("Redshift", snap_);
    prefix_ = new QComboBox;
    prefix_->setToolTip("This snapshot has several outputs (their file prefixes): which one to show");
    of->addRow("Output", prefix_);
    of->setRowVisible(prefix_, false);
    info_ = new QLabel;
    info_->setWordWrap(true);
    info_->setStyleSheet("color: gray");
    of->addRow("", info_);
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
    auto* mg = new QGroupBox("Map");
    auto* mf = new QFormLayout(mg);
    field_ = new QComboBox;
    mf->addRow("Field", field_);
    component_ = new QComboBox;
    vectors_ = new QCheckBox("vectors");
    vectors_->setToolTip("Arrows of the in-plane velocity over the map: each block's mean by mass, scaled to the "
                         "95th percentile of the block speeds, with a key in km/s");
    auto* crow = new QHBoxLayout;
    crow->addWidget(component_, 1);
    crow->addWidget(vectors_);
    mf->addRow("Component", crow);
    hires_ = new QComboBox;
    hires_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    hires_->setMinimumContentsLength(12);
    hires_->setToolTip("Show a hi-res slice in place of the grid's: the point-evaluated plane of this output (the "
                       "Pipeline's hi-res slice, the plane its run names), or a slice stack of this snapshot "
                       "('lamina stack', point or exact; also one on a scratch disk) -- whose cells the slice controls "
                       "then step through, along any axis");
    hires_central_ = new QCheckBox("middle plane");
    hires_central_->setToolTip("This hi-res file holds several planes across a slab: show only the middle one (a "
                               "zero-thickness cut) instead of their mean (the slab's average)");
    auto* hrow = new QHBoxLayout;
    hrow->addWidget(hires_, 1);
    hrow->addWidget(hires_central_);
    mf->addRow("Hi-res slice", hrow);
    hires_->setVisible(false);
    hires_central_->setVisible(false);
    columns_btn_ = new QPushButton("Make column copy");
    columns_btn_->setToolTip("Queue 'lamina columns' for this stack (Queue tab): a copy of its fields ordered by "
                             "column, so planes across its slices along this axis read in one go. It is current while "
                             "no slice is added");
    columns_btn_->setVisible(false);
    connect(columns_btn_, &QPushButton::clicked, this, [this] {
        if (columns_for_.empty() || !queue_job) return;
        queue_job("columns", json::object{{"path", columns_for_}, {"fields", json::array{}}});
        columns_btn_->setText("Column copy queued");
        columns_btn_->setEnabled(false);
    });
    connect(hires_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (building_) return;
        view_->canvas->reset_view();             // another picture
        if (hires_data().size() && zoom_->shown()) zoom_->clear();
        hires_sync();
        sync_controls();
        render();
    });
    connect(hires_central_, &QCheckBox::toggled, this, [this] { render(); });
    axis_ = new QComboBox;
    for (const char* a : {"x (normal)", "y (normal)", "z (normal)"}) axis_->addItem(a);
    index_ = new QSpinBox;
    auto* arow = new QHBoxLayout;
    arow->addWidget(axis_);
    arow->addWidget(index_);
    mf->addRow("Slice", arow);
    slider_ = new QSlider(Qt::Horizontal);
    mf->addRow("", slider_);
    position_ = new QLabel;
    position_->setStyleSheet("color: gray");
    load_note_ = new QLabel;
    load_note_->setStyleSheet("color: gray; font-size: 10px");
    load_note_->setVisible(false);
    auto* prow = new QHBoxLayout;
    prow->addWidget(position_, 1);
    prow->addWidget(load_note_);
    mf->addRow("", prow);
    auto* load_tick = new QTimer(this);
    load_tick->setInterval(500);
    connect(load_tick, &QTimer::timeout, this, [this] { load_note(); });
    loader_ = std::make_unique<FullLoader>(this, [this, load_tick] {
        load_note();
        if (loader_ && loader_->running()) load_tick->start();
        else load_tick->stop();
    });
    mf->addRow("", columns_btn_);
    thickness_ = new QSpinBox;
    thickness_->setRange(1, 256);
    thickness_->setSuffix(" cells");
    thickness_->setToolTip("A slab map: this many cells averaged along the axis, centred on the slice (1: the slice "
                           "itself). Thin slabs show the cosmic web more clearly than one-cell planes. The velocity "
                           "is averaged by mass; class and flag maps show one plane");
    slab_note_ = new QLabel;
    slab_note_->setStyleSheet("color: gray");
    auto* trow = new QHBoxLayout;
    trow->addWidget(thickness_);
    trow->addWidget(slab_note_, 1);
    mf->addRow("Thickness", trow);
    // one dialog for every save: presets, title, axes, units, colour bar, overlays, margins, full resolution, format;
    // remembered between sessions
    save_btn_ = new QPushButton("Save image…");
    save_opts_btn_ = new QPushButton("Save options…");
    save_opts_btn_->setToolTip("How Save image and Save figure write the picture: a preset or each option. The presets: "
                               "Standard, Publication, Bare image, Slide, your last choice; the options: title, frame, "
                               "ticks, axis names and unit, colour bar, arrows, void outlines and critical points, "
                               "margins, dpi, width, full resolution, PNG, PDF, SVG or TIFF");
    connect(save_btn_, &QPushButton::clicked, this, [this] { save_image(); });
    connect(save_opts_btn_, &QPushButton::clicked, this, [this] { open_save_options(); });
    auto* save_row = new QHBoxLayout;
    save_row->addWidget(save_btn_);
    save_row->addWidget(save_opts_btn_);
    save_row->addStretch(1);
    mf->addRow("", save_row);
    col->addWidget(mg);
    connect(field_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (!building_) field_changed();
    });
    connect(component_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (!building_) component_changed();
    });
    connect(vectors_, &QCheckBox::toggled, this, [this] { render(); });
    connect(axis_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int a) {
        if (building_ || !current_) return;
        keep_axis_ = a;
        drop_kept_zoom();                 // (a window carried from another output goes with the old slice)
        if (ex::is_stack(hires_data())) stack_controls(hires_data());     // the stack's cells along the new axis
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
        if (!building_) {
            drop_kept_zoom();
            render();
        }
    });
    connect(slider_, &QSlider::valueChanged, this, [this](int i) { index_->setValue(i); });
    connect(thickness_, qOverload<int>(&QSpinBox::valueChanged), this, [this] {
        sync_controls();
        render();
    });
    // ---- the tabs: Display, Overlays, Compare
    pages_ = new QTabWidget;
    auto* disp = new QWidget;
    auto* df = new QFormLayout(disp);
    cmap_ = new QComboBox;
    for (const auto& c : ex::cmap_names()) cmap_->addItem(qs(c));
    log_ = new QCheckBox(QString::fromUtf8("log₁₀"));
    log_->setToolTip("A log scale: cells <= 0 have no value there (drawn grey, left out of the range)");
    auto* cm = new QHBoxLayout;
    cm->addWidget(cmap_);
    cm->addWidget(log_);
    df->addRow("Colours", cm);
    range_mode_ = new QComboBox;
    range_mode_->addItem("of the whole cube", "cube");
    range_mode_->addItem("of this slice", "slice");
    range_mode_->setToolTip("The colour range: the field's over the whole cube (16 planes through it, smoothed as the "
                            "map is), so stepping through the slices keeps the colours; or each slice's own");
    clip_ = new QDoubleSpinBox;
    clip_->setRange(0.0, 20.0);
    clip_->setDecimals(1);
    clip_->setSingleStep(0.5);
    clip_->setValue(1.0);
    clip_->setSuffix(" % clipped at each end");
    auto* rg = new QHBoxLayout;
    rg->addWidget(range_mode_);
    rg->addWidget(clip_);
    df->addRow("Range", rg);
    fixed_ = new QCheckBox("fixed");
    fixed_->setToolTip("Colour every map on this range (the field's own values; a log map takes positive ones): the "
                       "colours then compare between snapshots, outputs and slices");
    vmin_ = new QLineEdit;
    vmin_->setPlaceholderText("min");
    vmax_ = new QLineEdit;
    vmax_->setPlaceholderText("max");
    for (auto* e : {vmin_, vmax_}) e->setMaximumWidth(90);
    auto* take = new QToolButton;
    take->setText("this map's");
    take->setToolTip("Fill in the range of the map on screen and fix it");
    auto* fx = new QHBoxLayout;
    fx->addWidget(fixed_);
    fx->addWidget(vmin_);
    fx->addWidget(vmax_);
    fx->addWidget(take);
    fx->addStretch(1);
    df->addRow("", fx);
    smooth_ = new QDoubleSpinBox;
    smooth_->setRange(0.0, 100.0);
    smooth_->setDecimals(2);
    smooth_->setSingleStep(0.25);
    smooth_->setSuffix(" Mpc");
    smooth_->setToolTip("A Gaussian of this width (σ, in Mpc: the same physical scale on every grid). It wraps at the "
                        "edges of a whole periodic box and mirrors at the edges of an open one");
    smooth3d_ = new QCheckBox("3D");
    smooth3d_->setToolTip("Smooth the whole cube in 3D (the voids' own field) instead of the plane in 2D");
    smooth_note_ = new QLabel;
    smooth_note_->setStyleSheet("color: gray");
    auto* sm = new QHBoxLayout;
    sm->addWidget(smooth_);
    sm->addWidget(smooth3d_);
    sm->addWidget(smooth_note_, 1);
    df->addRow("Smoothing", sm);
    ps_gradient_ = new QComboBox;
    ps_gradient_->addItem(QString::fromUtf8("mean field ∇⟨v⟩: from the mean velocity, as standard DTFE"), "mean-field");
    ps_gradient_->addItem(QString::fromUtf8("stored grids: the stream average ⟨∇v⟩"), "stored");
    df->addRow("PS derivatives", ps_gradient_);
    pages_->addTab(disp, "Display");
    auto* ov = new QWidget;
    auto* ovf = new QFormLayout(ov);
    contours_ = new QCheckBox("Contours");
    contours_->setToolTip("Contour lines at the colour bar's round values, traced at the screen's resolution (zoomed "
                          "in: every cell), labelled; the mean density's line (0 on a signed map) thicker, the levels "
                          "below it dashed");
    detail_ = new QSlider(Qt::Horizontal);
    detail_->setRange(ct::kDetailMin, ct::kDetailMax);
    detail_->setValue(ct::kDetail);
    contour_count_ = new QLabel;
    contour_count_->setStyleSheet("color: gray");
    auto* lrow = new QHBoxLayout;
    lrow->addWidget(new QLabel("fewer"));
    lrow->addWidget(detail_, 1);
    lrow->addWidget(new QLabel("more"));
    lrow->addWidget(contour_count_);
    ovf->addRow(contours_, lrow);
    voids_ = new VoidsPanel(ovf, this, jobs::places().repo + "/lamina", jobs::void_cache_dir());
    crit_ = new CritPanel(ovf, this, jobs::places().repo + "/lamina", jobs::lamina_cache_dir());
    pages_->addTab(ov, "Overlays");
    auto* cp = new QWidget;
    auto* cpf = new QFormLayout(cp);
    compare_ = new QComboBox;
    compare_->setToolTip("This map minus another output's: one of the same box, also of another resolution (the finer "
                         "grid averaged onto the coarser one's cells, the velocity by mass)");
    compare_mode_ = new QComboBox;
    compare_mode_->addItem(QString::fromUtf8("A − B"), "diff");
    compare_mode_->addItem(QString::fromUtf8("log₁₀ A/B"), "ratio");
    cpf->addRow("Compare with", compare_);
    cpf->addRow("Shown as", compare_mode_);
    flow_ = new FlowPanel(cpf, this);
    auto* gbox = new QGroupBox("Figure grid");
    auto* gv = new QVBoxLayout(gbox);
    grid_ = new GridPanel(gv, this, [this] { return grid_context(); });
    cpf->addRow(gbox);
    pages_->addTab(cp, "Compare");
    auto* zp = new QWidget;
    auto* zv = new QVBoxLayout(zp);
    server_ = new ServerPanel(zv, this, jobs::places().repo, data_root_);
    zoom_ = new ZoomPanel(zv, this, jobs::places().repo, data_root_);
    zoom_->set_server(server_);
    zv->addStretch(1);
    pages_->addTab(zp, "Zoom");
    auto* tp = new QWidget;
    auto* tv = new QVBoxLayout(tp);
    v3d_ = new View3DPanel(tv, view_, this);
    tv->addStretch(1);
    pages_->addTab(tp, "3D");
    col->addWidget(pages_);
    col->addStretch(1);
    for (auto* c : {cmap_, range_mode_, ps_gradient_, compare_, compare_mode_})
        connect(c, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
            if (!building_) render();
        });
    connect(ps_gradient_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { sync_controls(); });
    for (auto* b : {log_, fixed_, smooth3d_, contours_}) connect(b, &QCheckBox::toggled, this, [this] { render(); });
    connect(clip_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { render(); });
    connect(smooth_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        sync_controls();
        render();
    });
    connect(detail_, &QSlider::valueChanged, this, [this] { schedule_render(60); });
    for (auto* e : {vmin_, vmax_})
        connect(e, &QLineEdit::editingFinished, this, [this] {
            if (fixed_->isChecked()) render();
        });
    connect(take, &QToolButton::clicked, this, [this] {
        if (!shown_) return;
        const bool lg = shown_->req.log && !shown_->compared;
        auto lin = [&](double v) { return lg ? std::pow(10.0, v) : v; };
        vmin_->setText(QString::number(lin(shown_->lo), 'g', 6));
        vmax_->setText(QString::number(lin(shown_->hi), 'g', 6));
        fixed_->setChecked(true);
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

void ExploreControls::refresh_outputs(const std::string& select) {
    const std::string keep = !select.empty() ? select : current_ ? current_->root : "";
    try {
        outputs_ = ex::find_outputs(data_root_ ? data_root_() : "", custom_dirs_ ? custom_dirs_() : std::vector<std::string>{});
    } catch (const std::exception& e) {
        outputs_.clear();
        if (status) status(std::string("Explore: ") + e.what());
    }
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
    if (grid_->shown()) grid_->leave();      // the map comes back below (or the empty state): not a stale picture
    rebuild_sims();
    grid_->sync_rows();
    if (outputs_.empty()) {
        current_.reset();
        info_->setText("No grids yet: run the demo (Setup), a Grids job or a Custom snapshot job first.");
        view_->canvas->clear("No grids to show yet.");
        view_->colorbar->clear();
        return;
    }
    if (keep.empty() || !select_root(keep)) {
        building_ = true;
        sim_->setCurrentIndex(0);
        building_ = false;
        rebuild_snaps();
    }
}

namespace {
std::string group_of(const ex::OutputSet& o) { return ex::output_group(o); }
bool by_run(const std::string& grp) { return grp == ex::kGroupCustom || grp == ex::kGroupOpened; }
}  // namespace

void ExploreControls::rebuild_sims() {
    building_ = true;
    const QString keep = sim_->currentText();
    sim_->clear();
    std::vector<std::string> sims;
    std::set<std::string> groups;
    for (const auto& [t, o] : outputs_) {
        if (o->sim.empty()) groups.insert(group_of(*o));
        else if (std::find(sims.begin(), sims.end(), o->sim) == sims.end()) sims.push_back(o->sim);
    }
    std::sort(sims.begin(), sims.end(), ex::sim_less);
    for (const auto& s : sims) sim_->addItem(qs(s), qs(s));
    for (const char* g : {ex::kGroupCustom, ex::kGroupOpened})
        if (groups.count(g)) sim_->addItem(g, g);
    const int i = sim_->findText(keep);
    sim_->setCurrentIndex(i >= 0 ? i : 0);
    building_ = false;
}

void ExploreControls::rebuild_snaps() {
    building_ = true;
    const std::string grp = ss(sim_->currentData().toString());
    const QVariant keep = snap_->currentData();
    snap_->clear();
    std::map<int64_t, std::shared_ptr<ex::OutputSet>> by_snap;
    std::vector<std::shared_ptr<ex::OutputSet>> custom;
    for (const auto& [t, o] : outputs_) {
        if (group_of(*o) != grp) continue;
        if (o->sim.empty()) custom.push_back(o);
        else by_snap.emplace(o->snap.value_or(-1), o);
    }
    if (by_run(grp)) {
        std::sort(custom.begin(), custom.end(), [](const auto& a, const auto& b) { return a->root < b->root; });
        for (const auto& o : custom) snap_->addItem(qs(o->prefix + "  (" + o->dir + ")"), qs(o->root));
    } else {
        for (const auto& [k, o] : by_snap) {
            char z[64] = "";
            if (o->redshift) std::snprintf(z, sizeof z, "z = %.2f   ·   ", *o->redshift);
            char s[32];
            std::snprintf(s, sizeof s, k >= 0 ? "snapshot %03lld" : "snapshot ?", (long long)k);
            snap_->addItem(qs(std::string(z) + s), QVariant::fromValue(qlonglong(k)));
        }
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
    for (const auto& [t, o] : outputs_) {
        if (group_of(*o) != grp) continue;
        if (by_run(grp)) {
            if (o->root == ss(snap_->currentData().toString())) outs.push_back(o);
        } else if (QVariant::fromValue(qlonglong(o->snap.value_or(-1))) == snap_->currentData()) {
            outs.push_back(o);
        }
    }
    prefix_->clear();
    for (const auto& o : outs) prefix_->addItem(qs(o->prefix), qs(o->root));
    auto* form = qobject_cast<QFormLayout*>(prefix_->parentWidget()->layout());
    if (form) form->setRowVisible(prefix_, outs.size() > 1);
    int pick = -1;
    for (int i = 0; i < int(outs.size()); i++)
        if (outs[size_t(i)]->prefix == pref_prefix_) pick = i;
    if (pick < 0)
        for (int i = 0; i < int(outs.size()) && pick < 0; i++)
            if (outs[size_t(i)]->prefix.rfind("ps", 0) == 0) pick = i;
    if (pick < 0 && !outs.empty()) pick = 0;
    prefix_->setCurrentIndex(pick);
    building_ = false;
    if (pick >= 0) show_output(outs[size_t(pick)]);
}

bool ExploreControls::select_root(const std::string& root) {
    for (const auto& [t, o] : outputs_) {
        if (o->root != root) continue;
        building_ = true;
        sim_->setCurrentIndex(sim_->findData(qs(group_of(*o))));
        building_ = false;
        rebuild_snaps();
        building_ = true;
        const int s = o->sim.empty() ? snap_->findData(qs(o->root))
                                     : snap_->findData(QVariant::fromValue(qlonglong(o->snap.value_or(-1))));
        if (s >= 0) snap_->setCurrentIndex(s);
        building_ = false;
        pref_prefix_ = o->prefix;
        rebuild_prefixes();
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
        roots = {ex::output_root_of(std::filesystem::absolute(p, ec).lexically_normal().string())};
    }
    if (folder) {   // (absolute roots: a folder given relative to the working directory)
        for (auto& r : roots) r = std::filesystem::absolute(r, ec).lexically_normal().string();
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
            status(folder ? "no readable grids in " + p : "no readable grids next to " + p);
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
        f = QFileDialog::getExistingDirectory(this, "Open the outputs in a folder", start);
    } else {
        QStringList pats;
        for (const auto& fd : ex::fields()) pats << qs("*.a_" + fd.suffix) << qs("*." + fd.suffix);
        pats << "*.gui.json";
        f = QFileDialog::getOpenFileName(this, "Open an output: choose one of its grid files", start,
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

void ExploreControls::drop_kept_zoom() {
    if (!kept_zoom_) return;
    kept_zoom_.reset();
    carry_view_.reset();
    if (zoom_->state_text().rfind("zoom window ", 0) == 0) zoom_->set_state("");
    if (!carried_note_.empty()) {         // (a magnified window stays magnified: the picture's own line now)
        carried_note_.clear();
        view_note();
    }
}

void ExploreControls::carry_zoom(bool server_started) {
    if (!kept_zoom_ || !current_ || zoom_->shown() || zoom_->running()) return;
    const KeptZoom& w = *kept_zoom_;
    const ex::OutputSet& o = *current_;
    const int axis = o.dim == 2 ? 2 : axis_->currentIndex();
    char where[160];
    std::snprintf(where, sizeof where, "%c %.2f–%.2f, %c %.2f–%.2f %s", "xyz"[w.rest[0]], w.a0[0], w.a0[1],
                  "xyz"[w.rest[1]], w.a1[0], w.a1[1], w.unit.c_str());
    std::string why;
    if (o.dim != w.dim)
        why = o.dim == 2 ? "a 2D output shows its whole plane; the window comes back on the next 3D output"
                         : "the window was made on a 2D output's plane";
    else if (w.unit != (o.box ? "Mpc" : "cells"))
        why = "this output's box is not known in the window's units";
    else if (axis != w.axis)
        why = "the slice axis is another one here";
    else if (!hires_data().empty())
        why = "the hi-res slice is shown (choose 'off: the grid slice' and this output again)";
    if (why.empty()) {
        ex::ZoomRegion z;
        z.axis = axis;
        z.index = index_->value();
        z.thickness = o.dim == 3 && thickness_->isEnabled() ? thickness_->value() : 1;
        z.rest = w.rest;
        z.a0 = w.a0, z.a1 = w.a1;
        z.res = w.res;
        // from memory, or point values from this output's tessellation; never an exact run (choosing an output must
        // not start a run over the whole snapshot, nor ask about one)
        if (zoom_->carry(current_, z, w.exact)) {
            carry_view_.reset();
            return;
        }
        if (server_started) return;
        // Luuk's choice of 16 Dec: not dropped but shown, magnified from this output's own grid cells (labelled)
        const auto lo = o.lo(), len = o.length();
        double l[2], n[2];
        for (int j = 0; j < 2; j++) {
            l[j] = o.box ? lo[size_t(w.rest[size_t(j)])] : 0.0;
            n[j] = o.box ? len[size_t(w.rest[size_t(j)])] : double(o.n);
        }
        auto cl = [](double v) { return std::clamp(v, 0.0, 1.0); };
        carry_view_ = std::array<double, 4>{cl((w.a0[0] - l[0]) / n[0]), cl(1.0 - (w.a1[1] - l[1]) / n[1]),
                                            cl((w.a0[1] - l[0]) / n[0]), cl(1.0 - (w.a1[0] - l[1]) / n[1])};
        carried_note_ = std::string("zoom window ") + where + " kept from " + w.from +
                        ": magnified from this output's grid cells, not evaluated (" +
                        (zoom_->kind() == "exact" ? "drag it again for exact cell averages"
                                                  : "load its tessellation for point values, or drag it again") + ")";
        zoom_->set_state(carried_note_);
        if (status) status(carried_note_);
        return;
    }
    carry_view_.reset();
    const std::string text = std::string("zoom window ") + where + " kept, not shown on this output: " + why;
    zoom_->set_state(text);
    if (status) status(text);
}

void ExploreControls::show_output(std::shared_ptr<ex::OutputSet> o) {
    const auto prev = current_;
    const bool same_grid = prev && prev->root == o->root && prev->n == o->n;
    const bool other = prev && prev->root != o->root;
    if (other) {                              // the zoom shown on the output left: its window goes along
        if (const auto z = zoom_->shown(); z && z->out && z->out->root == prev->root) {
            KeptZoom k;
            k.axis = z->region.axis, k.res = z->region.res, k.dim = prev->dim;
            k.rest = z->region.rest, k.a0 = z->region.a0, k.a1 = z->region.a1;
            k.exact = z->exact;
            k.unit = prev->box ? "Mpc" : "cells";
            k.from = prev->title.empty() ? prev->prefix : prev->title;
            kept_zoom_ = k;
        }
        if (kept_zoom_ && !same_box(*prev, *o)) drop_kept_zoom();
        carry_view_.reset();
        carried_note_.clear();
    }
    int64_t grid_now = index_->value();          // a stack's cell shown: the grid cell that holds it
    if (!stack_shown_.empty() && prev) {
        try {
            grid_now = ex::stack_grid_index(*prev, stack_shown_, index_->value(), stack_axis_);
        } catch (const std::exception&) {
        }
    }
    stack_shown_.clear();
    stack_axis_ = -1;
    current_ = o;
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
        char b[64];
        std::snprintf(b, sizeof b, "box %.1f Mpc", o->length()[0]);
        return std::string(b);
    }() : std::string("box unknown");
    std::string text = std::to_string(o->n) + (o->dim == 2 ? "² grid (2D)" : "³ grid") + " · " + box;
    if (o->redshift) {
        char z[32];
        std::snprintf(z, sizeof z, " · z = %.2f", *o->redshift);
        text += z;
    }
    info_->setText(qs(text));
    info_->setToolTip(qs(o->root + ".*"));
    const bool flat = o->dim == 2;
    axis_->setCurrentIndex(flat ? 2 : keep_axis_);
    axis_->setEnabled(!flat);
    const int64_t index = flat ? 0 : same_grid ? std::min<int64_t>(grid_now, o->n - 1)
                                   : keep_frac_ >= 0 ? std::min<int64_t>(o->n - 1, int64_t(keep_frac_ * double(o->n)))
                                                     : o->n / 2;
    for (QWidget* w : {static_cast<QWidget*>(index_), static_cast<QWidget*>(slider_)}) w->setEnabled(!flat);
    index_->setRange(0, flat ? 0 : int(o->n - 1));
    slider_->setRange(0, flat ? 0 : int(o->n - 1));
    index_->setValue(int(index));
    slider_->setValue(int(index));
    if (keep_frac_ < 0 && !flat) keep_frac_ = (double(index) + 0.5) / double(o->n);
    smooth_->setSuffix(o->box ? " Mpc" : " cells");
    hires_fill();                                 // BEFORE the field's map: it reads the menu
    building_ = false;
    if (prev && (!same_grid || prev->dim != o->dim)) view_->canvas->reset_view();
    v3d_->sync();                                 // a 2D output leaves the 3D view
    field_changed();
    if (other) carry_zoom();                      // AFTER the render: it dropped the other output's zoom
}

std::string ExploreControls::hires_data() const {
    return hires_ && hires_->currentIndex() > 0 ? ss(hires_->currentData().toString()) : std::string();
}

void ExploreControls::hires_fill() {
    const QString keep = hires_->currentData().toString();
    const bool was = building_;
    building_ = true;
    hires_->clear();
    hires_->addItem("off: the grid slice", "");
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
        if (e.stale)
            hires_->setItemData(hires_->count() - 1, "Its plane file was written after this run's values: run the "
                                "hi-res slice again for the plane it describes now", Qt::ToolTipRole);
    }
    for (const auto& [label, data] : stacks) hires_->addItem(qs(label), qs(data));
    const int j = keep.isEmpty() ? 0 : hires_->findData(keep);
    hires_->setCurrentIndex(std::max(j, 0));
    hires_->setVisible(hires_->count() > 1);
    building_ = was;
    hires_sync();
}

void ExploreControls::hires_sync() {
    const std::string data = hires_data();
    const bool on = !data.empty(), stack = ex::is_stack(data);
    const bool flat = current_ && current_->dim == 2;
    stack_controls(stack && !flat ? data : std::string());
    axis_->setEnabled((!on || stack) && !flat);
    index_->setEnabled((!on || stack) && !flat);
    slider_->setEnabled((!on || stack) && !flat);
    int64_t planes = 1;
    if (on && !stack) {
        if (auto v = read_json_file(data); v && v->is_object())
            if (const auto* p = v->as_object().if_contains("planes"); p && p->is_number()) planes = json_int(*p);
    }
    hires_central_->setVisible(on && !stack && planes > 1);
    compare_->setEnabled(!on);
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
        if (status) status(std::string("The stack cannot be read: ") + e.what());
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
    const std::string name = ss(field_->currentData().toString());
    building_ = true;
    const QString keep = component_->currentText();
    component_->clear();
    for (const auto& c : ex::components(name, current_->ncomp(name), current_->dim)) component_->addItem(qs(c));
    const int ci = component_->findText(keep);
    component_->setCurrentIndex(ci >= 0 ? ci : 0);
    log_->setChecked(current_->log_default(name) && !current_->diverging(name, ss(component_->currentText())));
    building_ = false;
    component_changed();
}

void ExploreControls::component_changed() {
    if (!current_) return;
    const std::string name = ss(field_->currentData().toString()), comp = ss(component_->currentText());
    const std::string want = current_->diverging(name, comp) ? "RdBu_r"
                             : ex::is_web_field(name)        ? ex::kWebCmap
                             : (name == "density" || name == "dispersion") ? "magma"
                                                                           : "viridis";
    // the field's default colours, unless the user picked others
    if (cmap_default_.empty() || ss(cmap_->currentText()) == cmap_default_) {
        building_ = true;
        const int i = cmap_->findText(qs(want));
        if (i >= 0) cmap_->setCurrentIndex(i);
        building_ = false;
    }
    cmap_default_ = want;
    vectors_->setEnabled(ex::is_vector_field(name));
    sync_controls();
    fill_compare();
    render();
}

void ExploreControls::sync_controls() {
    if (!current_) return;
    const ex::OutputSet& o = *current_;
    const std::string name = ss(field_->currentData().toString()), comp = ss(component_->currentText());
    const bool ps = o.estimator_label() == "PS-DTFE" && ex::is_gradient_field(name);
    ps_gradient_->setEnabled(ps);
    const bool hires = !hires_data().empty();
    const std::string why_avg = hires ? "a hi-res plane is its own slice" : ex::average_why_not(name, comp);
    thickness_->setEnabled(o.dim == 3 && why_avg.empty());
    const double cell = cell_mpc(o);
    char b[96];
    if (o.dim != 3) slab_note_->setText("a 2D grid is its one plane");
    else if (!why_avg.empty()) slab_note_->setText(qs(why_avg));
    else if (thickness_->value() > 1 && o.box) {
        std::snprintf(b, sizeof b, "%.2f Mpc", cell * thickness_->value());
        slab_note_->setText(b);
    } else slab_note_->clear();
    if (smooth_->value() > 0 && o.box) {
        std::snprintf(b, sizeof b, "σ = %.2f cells", smooth_->value() / cell);
        smooth_note_->setText(QString::fromUtf8(b));
    } else smooth_note_->clear();
    const std::string why3d = ex::smooth3d_why(o, name, gradient(), hires);
    smooth3d_->setEnabled(why3d.empty() && thickness_->value() <= 1);
    smooth3d_->setToolTip(qs(why3d.empty() ? "Smooth the whole cube in 3D (the voids' own field) instead of the plane "
                                             "in 2D" : "Smoothing in 3D: " + why3d + "."));
    const std::string why_ct = ct::why_not(name, ss(cmap_->currentText()), compare_->currentIndex() > 0);
    contours_->setEnabled(why_ct.empty());
    contours_->setToolTip(qs(why_ct.empty() ? "Contour lines at the colour bar's round values" : why_ct));
}

void ExploreControls::fill_compare() {
    building_ = true;
    const QString keep = compare_->currentData().toString();
    compare_->clear();
    compare_->addItem("off", "");
    const std::string name = ss(field_->currentData().toString());
    if (current_)
        for (const auto& [t, o] : outputs_)
            if (ex::comparable_across(*current_, *o, name)) {
                std::string label = o->prefix + " · " + (o->sim.empty() ? o->dir : o->sim) + " · " + std::to_string(o->n) + "³";
                compare_->addItem(qs(label), qs(o->root));
            }
    const int i = compare_->findData(keep);
    compare_->setCurrentIndex(i >= 0 ? i : 0);
    building_ = false;
}

void ExploreControls::schedule_render(int ms) {
    if (render_pending_) return;
    render_pending_ = true;
    QTimer::singleShot(ms, this, [this] {
        render_pending_ = false;
        render();
    });
}

void ExploreControls::render() {
    if (building_ || !current_ || field_->count() == 0) return;
    if (v3d_->shown()) {                  // the 3D view in the map's place: its planes / volume follow the controls
        position_->setText(qs(grid_context().position));
        v3d_->follow();
        return;
    }
    if (grid_->shown()) {
        const GridFollow now{current_, ss(field_->currentData().toString()), ss(component_->currentText())};
        std::optional<GridFollow> prev = grid_follow_;
        if (!prev && shown_) prev = GridFollow{shown_->req.out, shown_->req.field, shown_->req.component};
        const bool same = prev && prev->out == now.out && prev->field == now.field && prev->component == now.component;
        if (same) {                       // the slice (arrow keys, slider), colours, range, smoothing: the grid follows
            position_->setText(qs(grid_context().position));
            grid_->refresh();
        } else if (prev && grid_->zoom_follow(prev->out, prev->field, prev->component)) {
            grid_follow_ = now;           // the nested zoom: its panels of the map follow it
            position_->setText(qs(grid_context().position));
        } else {
            grid_->leave();               // (its on_leave draws the map)
        }
        return;
    }
    if (const auto z = zoom_->shown(); z && !zoom_matches(*z)) {
        zoom_->clear("zoom left: the output, the slice or its axis changed (an exact zoom is kept in memory: drag the "
                     "same region again to see it)");
        return;                           // (clear draws the slice)
    }
    MapRequest q;
    q.serial = ++serial_;
    q.out = current_;
    q.zoom = zoom_->shown();
    q.zoom_stretch = zoom_->stretch();
    q.field = ss(field_->currentData().toString());
    q.component = ss(component_->currentText());
    q.gradient = gradient();
    q.axis = current_->dim == 2 ? 2 : axis_->currentIndex();
    q.index = index_->value();
    q.thickness = thickness_->isEnabled() ? thickness_->value() : 1;
    q.smooth_mpc = current_->box ? smooth_->value() : smooth_->value() * cell_mpc(*current_);
    q.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
    q.cmap = ss(cmap_->currentText());
    q.log = log_->isChecked() && q.cmap != ex::kWebCmap;
    q.symmetric = current_->diverging(q.field, q.component);
    q.clip = clip_->value();
    q.range_mode = ss(range_mode_->currentData().toString());
    q.arrows = vectors_->isEnabled() && vectors_->isChecked();
    q.contours = contours_->isEnabled() && contours_->isChecked();
    q.detail = detail_->value();
    const QSize px = view_->canvas->target_pixels();
    q.target = std::max<int64_t>(64, std::max(px.width(), px.height()));
    const auto v = view_->canvas->view();
    q.view = {v[0], v[1], v[2], v[3]};
    q.geom = view_->canvas->geom();
    if (fixed_->isChecked()) {
        bool a = false, b = false;
        const double lo = vmin_->text().toDouble(&a), hi = vmax_->text().toDouble(&b);
        if (a && b && hi > lo && (!q.log || lo > 0)) q.fixed = std::pair<double, double>{q.log ? std::log10(lo) : lo,
                                                                                          q.log ? std::log10(hi) : hi};
    }
    const std::string other = ss(compare_->currentData().toString());
    if (!other.empty())
        for (const auto& [t, o] : outputs_)
            if (o->root == other) q.other = o;
    q.compare_mode = ss(compare_mode_->currentData().toString());
    q.hires = hires_data();
    if (!q.hires.empty()) {
        q.other.reset();
        q.zoom.reset();
        q.arrows = false;
        q.thickness = 1;
        q.smooth3d = false;
        q.hires_central = hires_central_->isVisible() && hires_central_->isChecked();
        if (q.field == "shear" || q.field == "vorticity") {     // the hi-res slice holds their magnitudes (>= 0)
            q.component = "magnitude";
            q.symmetric = false;
            if (q.cmap == "RdBu_r") q.cmap = "viridis";
        }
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
    // whether the plane is a long read: asked BEFORE the background load starts (which makes it count as quick)
    const bool coarse_first = q.hires.empty() && wants_grid_preview(q);
    maybe_load_full(q);                   // BEFORE the map's own read: a z-plane of it then waits for this load
    worker_->submit(q);
    stack_want_.reset();
    if (ex::is_stack(q.hires) && q.stack_index >= 0) stack_preview(q);
    else if (coarse_first) grid_preview(q);
    // the busy line, once the map takes a moment
    const uint64_t s = q.serial;
    QTimer::singleShot(300, this, [this, s] {
        if (drawn_serial_ < s && serial_ == s) {
            view_->busy->setText("Reading and colouring the map…");
            view_->busy->adjustSize();
            view_->busy->show();
        }
    });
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
    if (o.dim != 3 || !o.box) {
        view_->canvas->set_voids(std::nullopt);
        view_->canvas->set_critical(std::nullopt);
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
    const double cell = len[size_t(g.axis)] / double(o.n);
    g.position = lo[size_t(g.axis)] + (double(r.req.index) + 0.5) * cell;
    const int64_t k = r.req.thickness > 1 && !r.compared ? r.req.thickness : 1;
    g.half = 0.5 * double(k) * cell;
    for (int j = 0; j < 2; j++) {
        g.lo[size_t(j)] = lo[size_t(g.rest[size_t(j)])];
        g.hi[size_t(j)] = lo[size_t(g.rest[size_t(j)])] + len[size_t(g.rest[size_t(j)])];
    }
    g.n0 = mw, g.n1 = mh;
    g.field = r.req.field;
    g.smooth_mpc = r.req.smooth_mpc;
    g.smooth3d = r.req.smooth3d;
    g.compared = r.compared;
    view_->canvas->set_voids(voids_->layer(g));
    view_->canvas->set_critical(crit_->layer(r.req.out, g, voids_->sigma_now()));   // smoothed as the voids are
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
}

namespace {
std::pair<std::string, std::string> map_labels(const MapResult& r);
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
    static const int64_t min_bytes = [] {           // (LAMINA_PREVIEW_MIN_BYTES: tests, small grids previewed)
        const char* e = std::getenv("LAMINA_PREVIEW_MIN_BYTES");
        return e && *e ? std::max<int64_t>(0, std::atoll(e)) : ex::kPreviewMinBytes;
    }();
    try {
        return !ex::plane_ready(*q.out, q.field, q.axis, q.index, q.gradient, min_bytes, q.component) &&
               ex::preview_output(q.out, q.field, q.gradient, preview_levels()) != nullptr;
    } catch (const std::exception&) {
        return false;
    }
}

// ... drawn meanwhile from the coarse copy by the preview worker (its plane and slab scaled to the copy's cells, no
// arrows or contours, the full map's colours when its range is known already)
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
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep, true);
    pic_key_ = pk, pic_w_ = r->w, pic_h_ = r->h;
    view_->canvas->set_contours({}, {});
    view_->canvas->set_prepared(r->prep);
    view_->canvas->set_arrows(std::nullopt);
    view_->canvas->set_overlay_frame(std::nullopt);
    view_->canvas->set_voids(std::nullopt);
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    contour_count_->clear();
    auto [label, bar] = map_labels(*r);
    const bool log = q.log;
    view_->colorbar->set(ex::lut(q.cmap), r->lo, r->hi, qs(screen_bar_label(bar, log)), log, r->nodata);
    const double cell = cell_mpc(o);
    const double lo = o.box ? o.lo()[size_t(q.axis)] : 0.0;
    char b[160];
    std::snprintf(b, sizeof b, "%c = %.2f %s", "xyz"[q.axis], lo + (double(full.index) + 0.5) * cell,
                  o.box ? "Mpc" : "cells");
    position_->setText(qs(b));
    const std::string cn = std::to_string(c.n), on = std::to_string(o.n);
    view_->title->setText(qs("<b>" + label + "</b> · " + b + " · <i>coarse " + cn + "³ preview while the full grid is read</i>"));
    view_->readout->setText(qs("coarse " + cn + "³ preview: values, Save and zoom once the full " + on + "³ plane is read"));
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
    view_->canvas->set_arrows(std::nullopt);
    view_->canvas->set_overlay_frame(std::nullopt);
    view_->canvas->set_voids(std::nullopt);
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    contour_count_->clear();
    auto [label, bar] = map_labels(*r);
    const bool log = r->req.log;
    view_->colorbar->set(ex::lut(r->req.cmap), r->lo, r->hi, qs(screen_bar_label(bar, log)), log, r->nodata);
    char b[96];
    std::snprintf(b, sizeof b, "%c = %.2f Mpc", "xyz"[g.axis], g.center);
    position_->setText(qs(b));
    view_->title->setText(qs("<b>" + label + "</b> · " + ex::hires_where(g) + " · <i>quick " + std::to_string(r->w) +
                             "×" + std::to_string(r->h) + " preview while the full slice is made</i>"));
    view_->readout->setText("quick preview: values, Save and zoom once the full slice is in");
}

void ExploreControls::drawn(std::shared_ptr<MapResult> r, uint64_t serial) {
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    if (drawn_serial_ == serial_) view_->busy->hide();
    if (grid_->shown()) return;           // a map in flight when the grid was shown: the grid keeps the picture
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
    }
    const std::string pk = pic_key(*r);
    const bool keep_view = (shown_ || was_preview) && pk == pic_key_ && ((pic_w_ == r->w && pic_h_ == r->h) || was_preview);
    pic_key_ = pk, pic_w_ = r->w, pic_h_ = r->h;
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
    if (const auto& z = r->req.zoom) {               // the zoom's region
        axes.x0 = z->region.a0[0], axes.x1 = z->region.a0[1];
        axes.y0 = z->region.a1[0], axes.y1 = z->region.a1[1];
    }
    if (const auto& g = r->hires) {                  // the hi-res plane's own frame, its cells as they are (38)
        axes.x_name = QString(QChar("xyz"[g->rest[0]]));
        axes.y_name = QString(QChar("xyz"[g->rest[1]]));
        axes.unit = "Mpc";
        axes.x0 = g->e0[0], axes.x1 = g->e0[1], axes.y0 = g->e1[0], axes.y1 = g->e1[1];
        axes.aspect = r->cell1 > 0 && r->cell > 0 ? r->cell1 / r->cell : 1.0;
    }
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep_view, true);
    if (carry_view_ && r->req.out == current_ && !r->req.zoom && !r->hires) {    // a carried zoom window: magnified
        const auto f = *carry_view_;
        carry_view_.reset();
        if (f[2] > f[0] && f[3] > f[1]) {
            const std::string note = carried_note_;    // (the view's own change clears it: put back below)
            view_->canvas->zoom_to(f[0] * r->w, f[1] * r->h, f[2] * r->w, f[3] * r->h);
            carried_frac_ = view_->canvas->view();
            carried_note_ = note;
            view_note();
        }
    }
    // the contour lines (made by the worker) and, where they fit the canvas still, the picture shrunk and the lines
    // stroked there
    view_->canvas->set_contours(r->layers, r->labels);
    view_->canvas->set_prepared(r->prep);
    if (r->lines)
        contour_count_->setText(QString::number(r->lines->levels.size()) + " lines");
    else
        contour_count_->clear();
    const auto& marks = r->marks;
    if (r->arrows) {
        ArrowLayer a;
        a.x = r->arrows->x, a.y = r->arrows->y, a.dx = r->arrows->dx, a.dy = r->arrows->dy;
        a.spacing = r->arrows->spacing;
        a.key_speed = r->arrows->key_speed;
        a.key_length = r->arrows->key_length;
        view_->canvas->set_arrows(a);
    } else {
        view_->canvas->set_arrows(std::nullopt);
    }
    voids_redraw();
    auto [label, bar] = map_labels(*r);
    const bool log = r->req.log && !r->compared;
    view_->colorbar->set(ex::lut(r->compared ? "RdBu_r" : r->req.cmap), r->lo, r->hi, qs(screen_bar_label(bar, log)), log,
                         r->nodata, marks);
    if (hover_x_ >= 0) hover(hover_x_, hover_y_);      // the readout of the new map where the mouse is
    else if (was_preview) view_->readout->setText(" ");  // (the preview's note goes with it)
    // the title: the field and where the slice lies
    std::string where;
    if (o.dim == 3) {
        const double cell = cell_mpc(o);
        const double lo = o.box ? o.lo()[size_t(r->req.axis)] : 0.0;
        char b[160];
        const char an = "xyz"[r->req.axis];
        if (r->req.thickness > 1 && !r->compared) {
            const int64_t a0 = r->req.index - (r->req.thickness - 1) / 2;
            std::snprintf(b, sizeof b, "%c = %.2f – %.2f %s (%lld cells)", an, lo + double(a0) * cell,
                          lo + double(a0 + r->req.thickness) * cell, o.box ? "Mpc" : "cells", (long long)r->req.thickness);
        } else {
            std::snprintf(b, sizeof b, "%c = %.2f %s", an, lo + (double(r->req.index) + 0.5) * cell, o.box ? "Mpc" : "cells");
        }
        where = b;
    }
    if (r->hires) {
        char b[96];
        std::snprintf(b, sizeof b, "%c = %.2f Mpc", "xyz"[r->hires->axis], r->hires->center);
        where = b;
    }
    position_->setText(qs(where));
    std::string title = "<b>" + label + "</b>" + (where.empty() ? "" : " · " + where);
    if (r->hires) title = "<b>" + label + "</b> · " + ex::hires_where(*r->hires);
    if (const auto& z = r->req.zoom)
        title = "<b>" + label + "</b> · " + (z->exact ? "exact zoom " : "zoom ") + std::to_string(r->w) + " × " +
                std::to_string(r->h) + " on " + z->where() + (where.empty() ? "" : " · " + where);
    if (r->req.zoom && !r->req.zoom_stretch && !r->req.fixed)
        title += " · <span style='color:gray'>colours: the map's range</span>";
    else if (!r->range_note.empty()) title += " · <span style='color:gray'>colours: " + r->range_note + "</span>";
    else if (r->cube_range) title += " · <span style='color:gray'>colours: the whole cube's range</span>";
    if (!r->note.empty()) title += " · <span style='color:gray'>" + r->note + "</span>";
    view_->title->setText(qs(title));
    const auto v = view_->canvas->view();
    view_last_ = {v[0], v[1], v[2], v[3]};
}

void ExploreControls::failed(const std::string& why, uint64_t serial) {
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    if (serial == serial_) view_->busy->hide();
    shown_.reset();
    previewing_ = false;
    pic_key_.clear();
    view_->canvas->clear(qs(why));
    view_->colorbar->clear();
    if (status) status(why);
    // a cut that needs the stack's column copy: the button that queues it (choice 43)
    const std::string data = hires_data();
    if (ex::is_stack(data) && why.find("without its column copy") != std::string::npos) {
        columns_for_ = data.substr(std::string(ex::kStackPrefix).size());
        columns_btn_->setVisible(bool(queue_job));
    }
}

void ExploreControls::hover(int x, int y) {
    hover_x_ = x, hover_y_ = y;
    if (previewing_ && !shown_) return;          // (a stack's quick preview: its line stays)
    const int64_t n1 = shown_ ? shown_->plane.n1 : 0;
    if (!shown_ || grid_->shown() || x < 0 || y < 0 || x >= shown_->plane.n0 || y >= n1) {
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
    const bool none = !std::isfinite(v) || (r.req.log && !r.compared && !(v > 0));
    std::snprintf(b, sizeof b, "%c = %.3f, %c = %.3f %s", "xyz"[rest[0]], lo0 + (double(i) + 0.5) * r.cell,
                  "xyz"[rest[1]], lo1 + (double(j) + 0.5) * cell1, o.box ? "Mpc" : "cells");
    std::string t = b;
    if (r.hires) {
        std::snprintf(b, sizeof b, "   ·   %s (%lld, %lld)", r.hires->stack.empty() ? "hi-res point" : "stack cell",
                      (long long)i, (long long)j);
        t += b;
    } else if (r.plane.n0 == o.n && n1 == o.n && !r.req.zoom) {  // the output's own cells (not a coarser map, nor a zoom)
        int64_t ijk[3] = {i, j, 0};
        if (o.dim == 3) ijk[r.req.axis] = r.req.index, ijk[rest[0]] = i, ijk[rest[1]] = j;
        std::snprintf(b, sizeof b, "   ·   cell (%lld, %lld%s", (long long)ijk[0], (long long)ijk[1],
                      o.dim == 3 ? (", " + std::to_string(ijk[2]) + ")").c_str() : ")");
        t += b;
    }
    t += "   ·   " + (none ? std::string("no value") : QString::number(v, 'g', 5).toStdString());
    // the void and the critical point under the mouse (image pixel centres, as the overlays are drawn)
    const auto mp = to_map_px(x + 0.5, y + 0.5);
    for (const std::string& extra : {voids_->hover_text(mp[0], mp[1]), crit_->hover_text(mp[0], mp[1])})
        if (!extra.empty()) t += "      " + extra;
    view_->readout->setText(qs(t));
}

void ExploreControls::server_click(int x, int y) {
    const int64_t n1 = shown_ ? shown_->plane.n1 : 0;
    if (!shown_ || grid_->shown() || x < 0 || y < 0 || x >= shown_->plane.n0 || y >= n1) return;
    const auto& r = *shown_;
    const auto o = r.req.out;
    if (!o->box) return;                            // (no position in Mpc to ask about)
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
                                         : o->lo()[size_t(r.req.axis)] + (double(r.req.index) + 0.5) *
                                                                             o->length()[size_t(r.req.axis)] / double(o->n);
        pt[size_t(rest[0])] = lo0 + (double(i) + 0.5) * r.cell;
        pt[size_t(rest[1])] = lo1 + (double(j) + 0.5) * cell1;
    } else {
        pt[0] = lo0 + (double(i) + 0.5) * r.cell, pt[1] = lo1 + (double(j) + 0.5) * r.cell;
    }
    std::string what;
    if (r.hires) {
        what = std::string(r.hires->stack.empty() ? "hi-res point" : "stack cell") + " (" + std::to_string(i) + ", " +
               std::to_string(j) + ")";
    } else if (r.req.zoom) {
        what = "zoom point (" + std::to_string(i) + ", " + std::to_string(j) + ")";
    } else {
        int64_t ijk[3] = {i, j, 0};
        if (o->dim == 3) ijk[r.req.axis] = r.req.index, ijk[rest[0]] = i, ijk[rest[1]] = j;
        what = "cell (" + std::to_string(ijk[0]) + ", " + std::to_string(ijk[1]) +
               (o->dim == 3 ? ", " + std::to_string(ijk[2]) : std::string()) + ")";
    }
    const std::string val = QString::number(v, 'g', 5).toStdString();
    auto ask = [this, pt] {
        view_->answer->setText("asking…");
        server_->query(pt, [this, pt](std::shared_ptr<PointFields> f) { answered(pt, f); });
    };
    if (server_->running_for(o.get())) {
        ask();
        return;
    }
    view_->streams->setRowCount(0);
    if (server_->load_then(o, ask)) {
        view_->answer->setText(qs("<b>" + what + "</b>: " + val + ". Loading the tessellation for the streams at this "
                                  "point…"));
        return;
    }
    const std::string why = server_->why_not(*o);
    view_->answer->setText(qs("<b>" + what + "</b>: " + val + ". " +
                              (!why.empty() ? "No streams here: " + why
                                            : std::string("The streams at this point need the tessellation: Build "
                                                          "tessellation (Zoom tab, Source), once."))));
}

void ExploreControls::answered(std::vector<double> x, std::shared_ptr<PointFields> f) {
    const ex::ClickAnswer a = ex::click_answer(x, *f);
    view_->answer->setText(qs(a.title));
    auto* t = view_->streams;
    t->setRowCount(0);
    for (size_t k = 0; k < a.rows.size(); k++) {
        t->insertRow(int(k));
        for (int c = 0; c < 6; c++) t->setItem(int(k), c, new QTableWidgetItem(qs(a.rows[k][size_t(c)])));
    }
    t->setVisible(server_->phase() == "running" || t->rowCount() > 0);
}

bool ExploreControls::zoom_matches(const ZoomShot& z) const {
    if (!current_ || z.out != current_) return false;
    const int axis = current_->dim == 2 ? 2 : axis_->currentIndex();
    const int64_t k = thickness_->isEnabled() ? thickness_->value() : 1;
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
    const std::string kind = zoom_->kind();
    if (kind == "view") {                           // the picture magnified: nothing evaluated again
        view_->canvas->zoom_to(x0, y0, x1, y1);
        return;
    }
    if (kind == "exact" && grid_->zoom_exact_running()) {
        zoom_->set_state("a nested zoom square's exact run is going (Compare tab): wait for it, or Cancel it there");
        return;
    }
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    if (r.hires) {
        if (status) status("the hi-res slice is already at its own resolution: magnify it ('Magnify'), or zoom on the "
                           "grid slice");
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
    z.thickness = o.dim == 3 && !r.compared ? r.req.thickness : 1;     // choice 33: the map's slab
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
    else if (!r.req.zoom && !r.compared) colours = ZoomColours{r.req.field, r.req.component, r.req.log, {r.lo, r.hi}};
    zoom_->dragged(r.req.out, z, colours);
}

void ExploreControls::zoom_back() {
    if (view_->canvas->view_back()) return;
    if (zoom_->back()) return;
    zoom_out();
}

void ExploreControls::zoom_out() {
    view_->canvas->reset_view();
    zoom_->clear();
    view_note();
}

void ExploreControls::view_note() {
    auto* c = view_->canvas;
    zoom_->set_buttons(c->view_zoomed(), c->has_view_back());
    if (!c->view_zoomed() || !shown_) {
        zoom_->set_view_note("");
        return;
    }
    const auto v = c->view();
    char b[256];
    std::snprintf(b, sizeof b, "magnified ×%.1f (nothing evaluated again; Back or Zoom out to return)",
                  1.0 / std::max(v[2] - v[0], v[3] - v[1]));
    if (!carried_note_.empty() && v == carried_frac_) {      // a window carried from the last output: its own line
        zoom_->set_view_note(carried_note_);
        return;
    }
    carried_note_.clear();
    zoom_->set_view_note(b);
}

void ExploreControls::step_slice(int delta) {
    if (current_ && current_->dim == 3 && index_->isEnabled())
        index_->setValue(std::clamp(index_->value() + delta, 0, index_->maximum()));
}

void ExploreControls::step_field(int delta) {
    const int i = field_->currentIndex() + delta;
    if (i >= 0 && i < field_->count()) field_->setCurrentIndex(i);
}

QWidget* ExploreControls::widget(const std::string& name) const {
    if (name.rfind("zoom_", 0) == 0) return zoom_->widget(name.substr(5));
    if (name.rfind("view3d_", 0) == 0) return v3d_->widget(name.substr(7));
    if (name.rfind("server_", 0) == 0) return server_->widget(name.substr(7));
    const std::map<std::string, QWidget*> w{
        {"sim", sim_},         {"snap", snap_},         {"prefix", prefix_},       {"field", field_},
        {"component", component_}, {"vectors", vectors_}, {"axis", axis_},       {"index", index_},
        {"thickness", thickness_}, {"cmap", cmap_},       {"log", log_},           {"range_mode", range_mode_},
        {"clip", clip_},       {"fixed", fixed_},       {"vmin", vmin_},           {"vmax", vmax_},
        {"smooth", smooth_},   {"smooth3d", smooth3d_}, {"ps_gradient", ps_gradient_}, {"contours", contours_},
        {"detail", detail_},   {"compare", compare_},   {"compare_mode", compare_mode_},
        {"hires", hires_},     {"hires_central", hires_central_}, {"columns", columns_btn_}};
    auto it = w.find(name);
    if (it != w.end()) return it->second;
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
    while (drawn_serial_ < serial_ || render_pending_ || voids_->searching() || crit_->searching() ||
           flow_->busy() || grid_->busy() || grid_->zoom_busy() || drawer_->busy()) {
        if (t.elapsed() > ms) return false;
        QApplication::processEvents(QEventLoop::AllEvents, 50);
        QThread::msleep(5);
    }
    return true;
}

namespace {
// explore.py state(): kept for every output, and kept with its output (the voids' tick last: its catalogue is asked
// for once, at the remembered smoothing)
const char* const kStateEvery[] = {"ps_gradient", "smooth3d", "contours", "detail", "void_shape"};
const char* const kStateOutput[] = {"field",     "component", "axis",      "index",      "thickness",
                                    "vmin",      "vmax",      "fixed",     "void_sigma", "void_rmin",
                                    "void_rmax", "void_depth", "void_dashed", "voids"};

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
        if (v.is_bool() && b->isCheckable() && b->isEnabled()) b->setChecked(v.as_bool());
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
    json::object d;
    d["root"] = current_ ? current_->root : std::string();
    json::array opened;                           // (Open Output…: listed again in the next session)
    for (const auto& r : opened_) opened.emplace_back(r);
    d["opened"] = opened;
    d["page"] = ss(pages_->tabText(pages_->currentIndex()));
    for (const char* k : kStateEvery)
        if (const QWidget* w = widget(k)) d[k] = value_of(w);
    for (const char* k : kStateOutput)
        if (const QWidget* w = widget(k)) d[k] = value_of(w);
    for (const auto& [k, v] : v3d_->state()) d[k] = v;
    return d;
}

bool ExploreControls::restore_state(const json::object& d) {
    v3d_->restore_state(d);
    for (const char* k : kStateEvery)
        if (const json::value* v = d.if_contains(k))
            if (QWidget* w = widget(k)) set_value(w, *v);
    if (const json::value* p = d.if_contains("page"); p && p->is_string())
        for (int i = 0; i < pages_->count(); i++)
            if (pages_->tabText(i) == QString::fromStdString(std::string(p->as_string()))) pages_->setCurrentIndex(i);
    const json::value* root = d.if_contains("root");
    if (!current_ || !root || !root->is_string() || std::string(root->as_string()) != current_->root) return false;
    for (const char* k : kStateOutput)
        if (const json::value* v = d.if_contains(k))
            if (QWidget* w = widget(k)) set_value(w, *v);
    return true;
}

json::object ExploreControls::dump() const {
    json::object d;
    d["outputs"] = int64_t(outputs_.size());
    d["output"] = current_ ? json::value(current_->root) : json::value(nullptr);
    json::array groups;                           // the first menu's entries (simulations, then the groups)
    for (int i = 0; i < sim_->count(); i++) groups.emplace_back(ss(sim_->itemData(i).toString()));
    d["groups"] = groups;
    d["group"] = ss(sim_->currentData().toString());
    d["output_title"] = current_ ? json::value(current_->title) : json::value(nullptr);
    if (const FullLoader::Job* j = loader_ ? loader_->running() : nullptr)
        d["full_load"] = json::object{{"kind", j->plan.kind}, {"key", j->plan.key}, {"bytes", j->plan.bytes},
                                      {"done", j->progress->done.load()}, {"note", ss(load_note_->text())},
                                      {"waiting", loader_->waiting() != nullptr}};
    else
        d["full_load"] = nullptr;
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
    d["position"] = ss(position_->text());
    d["slab_note"] = ss(slab_note_->text());
    d["smooth_note"] = ss(smooth_note_->text());
    d["title"] = ss(view_->title->text());
    json::array fields;
    for (int i = 0; i < field_->count(); i++) fields.emplace_back(ss(field_->itemData(i).toString()));
    d["fields"] = fields;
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
    d["view3d"] = v3d_->dump();
    d["thickness_enabled"] = thickness_->isEnabled();
    d["contours_enabled"] = contours_->isEnabled();
    {
        json::object z{{"kind", zoom_->kind()}, {"res", zoom_->res()}, {"stretch", zoom_->stretch()},
                       {"running", zoom_->running()}, {"state", zoom_->state_text()}};
        const auto v = view_->canvas->view();
        z["view"] = json::array{v[0], v[1], v[2], v[3]};
        if (const auto s = zoom_->shown()) {
            z["shown"] = json::object{{"depth", s->depth}, {"exact", s->exact}, {"memo", s->memo},
                                      {"n0", s->n0()}, {"n1", s->n1()}, {"axis", s->region.axis},
                                      {"index", s->region.index}, {"thickness", s->region.thickness},
                                      {"a0", json::array{s->region.a0[0], s->region.a0[1]}},
                                      {"a1", json::array{s->region.a1[0], s->region.a1[1]}},
                                      {"i0", s->i0}, {"ps", s->ps}, {"sub", s->sub}, {"thinned", s->thinned}};
        }
        d["zoom"] = z;
        json::array rows;
        for (int k = 0; k < view_->streams->rowCount(); k++) {
            json::array row;
            for (int c = 0; c < 6; c++) row.emplace_back(view_->streams->item(k, c) ? ss(view_->streams->item(k, c)->text()) : "");
            rows.push_back(row);
        }
        d["server"] = json::object{{"phase", server_->phase()}, {"state", server_->state_text()},
                                   {"button", server_->button_text()}, {"partitions", server_->n_partitions()},
                                   {"answer", ss(view_->answer->text())}, {"streams", rows},
                                   {"streams_visible", !view_->streams->isHidden()}};
    }
    if (!shown_) {
        d["map"] = nullptr;
        return d;
    }
    const auto& r = *shown_;
    json::object m;
    m["field"] = r.req.field;
    m["component"] = r.req.component;
    m["axis"] = r.req.axis;
    m["index"] = r.req.index;
    m["thickness"] = r.req.thickness;
    m["smooth_mpc"] = r.req.smooth_mpc;
    m["cmap"] = r.req.cmap;
    m["log"] = r.req.log;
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
        int64_t lines = 0;
        for (size_t k = 0; k < r.lines->levels.size(); k++) {
            lv.emplace_back(r.lines->levels[k]);
            widths.emplace_back(r.lines->styles[k].width);
            dashed.emplace_back(r.lines->styles[k].dashed);
            lines += int64_t(r.lines->lines[k].size());
        }
        m["contours"] = json::object{{"levels", lv},     {"widths", widths}, {"dashed", dashed}, {"lines", lines},
                                     {"labels", int64_t(r.lines->labels.size())}, {"factor", r.lines->factor}};
    }
    if (r.arrows)
        m["arrows"] = json::object{{"count", int64_t(r.arrows->x.size())}, {"weighting", r.arrows->weighting},
                                   {"ref", r.arrows->ref},             {"key_speed", r.arrows->key_speed}};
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

GridContext ExploreControls::grid_context() const {
    GridContext c;
    c.current = current_;
    for (const auto& [t, o] : outputs_) c.outputs.push_back(o);
    c.field = ss(field_->currentData().toString());
    c.component = ss(component_->currentText());
    c.cmap = ss(cmap_->currentText());
    c.gradient = gradient();
    c.pref_prefix = pref_prefix_;
    c.log = log_->isChecked() && c.cmap != ex::kWebCmap;
    c.smooth3d = smooth3d_->isEnabled() && smooth3d_->isChecked();
    c.contours = contours_->isEnabled() && contours_->isChecked();
    c.detail = detail_->value();
    c.axis = current_ && current_->dim == 2 ? 2 : axis_->currentIndex();
    c.index = index_->value();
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
    c.clip = clip_->value();
    if (current_) {
        c.smooth_mpc = current_->box ? smooth_->value() : smooth_->value() * cell_mpc(*current_);
        if (current_->dim == 3) {
            const double lo = current_->box ? current_->lo()[size_t(c.axis)] : 0.0;
            char b[96];
            std::snprintf(b, sizeof b, "%c = %.2f %s", "xyz"[c.axis],
                          c.stack.empty() ? lo + (double(c.index) + 0.5) * cell_mpc(*current_) : c.stack_pos,
                          current_->box ? "Mpc" : "cells");
            c.position = b;
        }
    }
    return c;
}

// the figure grid's picture in place of the map: the tiles, each panel's label and contour lines, one colour bar when
// every panel shows one quantity on one range (the map's own overlays are the map's alone)
void ExploreControls::grid_shown(std::shared_ptr<GridResult> r) {
    Axes axes;
    axes.none = true;
    previewing_ = false;
    pic_key_.clear();
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, false);
    view_->canvas->set_contours(r->contours, {});
    view_->canvas->set_arrows(std::nullopt);
    view_->canvas->set_overlay_frame(std::nullopt);
    if (r->voids.outlines.empty() && r->voids.marks.empty()) view_->canvas->set_voids(std::nullopt);
    else view_->canvas->set_voids(r->voids);     // each panel's own, clipped to its tile
    view_->canvas->set_critical(std::nullopt);
    view_->canvas->set_flow(std::nullopt);
    if (r->links) view_->canvas->set_links(r->links->rects, r->links->lines, r->links->tiles);
    else view_->canvas->set_links({}, {}, {});
    view_->canvas->set_panel_labels(r->labels);
    view_->readout->setText(" ");
    if (r->bar) {
        view_->colorbar->set(ex::lut(r->bar_cmap), r->bar_lo, r->bar_hi, qs(screen_bar_label(r->bar_label, r->bar_log)),
                             r->bar_log, r->bar_nodata, {});
        view_->colorbar->show();
    } else {                                    // several quantities: a bar each is the saved figure's
        view_->colorbar->hide();
    }
    const int n = r->shown;
    std::string title = fmt_title(r->req.rows, r->req.cols, n, r->req.position_text);
    view_->title->setText(qs(title));
}

std::string ExploreControls::fmt_title(int rows, int cols, int n, const std::string& pos) {
    char b[200];
    std::snprintf(b, sizeof b, "<b>Figure grid</b> %d × %d — %d panel%s", rows, cols, n, n == 1 ? "" : "s");
    return std::string(b) + (pos.empty() ? "" : " — " + pos);
}

}  // namespace lamina::app

// ------------------------------------------------------------------------------------------------ Save (choice 29)
namespace lamina::app {

namespace {
// the map's field label and its colour bar's (as drawn() sets them)
std::pair<std::string, std::string> map_labels(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    // a zoom (explore_save.zoom_family): a phase-space output's derivatives the stream average, but the mean field in
    // an exact zoom of an output that stored it
    const std::string fam = r.req.zoom ? (!ex::is_gradient_field(r.shown_field) ? std::string()
                                          : r.req.zoom->ps && !(r.req.zoom->exact && ex::zoom_mean_field(o))
                                              ? std::string("stream")
                                              : std::string("mean"))
                                       : o.gradient_family(r.req.field, r.req.gradient);
    const std::string label = o.field_label(r.shown_field, fam);
    const bool log = r.req.log && !r.compared;
    const std::string bar = r.compared ? (r.req.compare_mode == "ratio" ? "log₁₀ A/B of " : "A − B of ") + label
                                       : ex::colourbar_label(label, r.shown_field,
                                                             r.shown_field == r.req.field ? r.req.component : "", log);
    return {label, bar};
}
// the slice's place as the title says it ('z = 55.52 Mpc'; a slab's range; '' in 2D)
std::string map_where(const MapResult& r) {
    const ex::OutputSet& o = *r.req.out;
    if (o.dim != 3) return "";
    const double cell = cell_of(o, o.n);
    const double lo = o.box ? o.lo()[size_t(r.req.axis)] : 0.0;
    const char an = "xyz"[r.req.axis];
    char b[160];
    if (r.req.thickness > 1 && !r.compared) {
        const int64_t a0 = r.req.index - (r.req.thickness - 1) / 2;
        std::snprintf(b, sizeof b, "%c = %.2f – %.2f %s (%lld cells)", an, lo + double(a0) * cell,
                      lo + double(a0 + r.req.thickness) * cell, o.box ? "Mpc" : "cells", (long long)r.req.thickness);
    } else {
        std::snprintf(b, sizeof b, "%c = %.2f %s", an, lo + (double(r.req.index) + 0.5) * cell, o.box ? "Mpc" : "cells");
    }
    return b;
}
std::array<int, 2> rest_of(int axis) {
    std::array<int, 2> rest{0, 1};
    for (int a = 0, k = 0; a < 3 && k < 2; a++)
        if (a != axis) rest[size_t(k++)] = a;
    return rest;
}
json::value opt_num(const std::optional<double>& v) { return v ? json::value(*v) : json::value(nullptr); }
void write_json(const std::string& path, const json::object& o) {
    std::ofstream f(path);
    f << py_json_dumps(o);
    if (!f) throw std::runtime_error("cannot write " + path);
}
bool values_suffix(const std::string& path) {
    const std::string e = std::filesystem::path(path).extension().string();
    return e == ".npy" || e == ".NPY" || e == ".csv" || e == ".CSV";
}
const char* const kScreenFilter = "PNG as on screen (*.png)";
const char* const kNpyFilter = "NumPy array of the values (*.npy)";
const char* const kCsvFilter = "CSV table: x, y, value (*.csv)";
const char* const kVoidFilter = "CSV table of the voids outlined (*.csv)";
}  // namespace

std::string ExploreControls::plain_title() const {
    if (!shown_) return "";
    const MapResult& r = *shown_;
    const auto [label0, bar] = map_labels(r);
    const std::string label = label0 + ex::component_suffix(r.req.component);
    std::string t = label;
    if (r.compared && r.req.other)
        t = (r.req.compare_mode == "ratio" ? "log₁₀ A/B of " : "A − B of ") + label + " (B: " + r.req.other->title + ")";
    const std::string where = map_where(r);
    if (const auto& z = r.req.zoom)                   // explore_zoom._title_make
        return t + " · " + (z->exact ? "exact zoom " : "zoom ") + std::to_string(r.w) + " × " + std::to_string(r.h) +
               " on " + z->where() + (where.empty() ? "" : " · " + where);
    return t + (where.empty() ? "" : " · " + where);
}

void ExploreControls::save_tips() {
    const std::string d = save::describe(save_options_);
    if (save_btn_)
        save_btn_->setToolTip(qs("Save the map (" + d + "; Save options… to change), as on screen, its values as .npy "
                                 "or .csv, or the voids outlined as a table"));
    if (QWidget* b = grid_ ? grid_->widget("grid_save") : nullptr)
        b->setToolTip(qs("Write the composed figure (" + d + "; Options… to change)"));
}

void ExploreControls::set_save_options(const json::object& o, bool remember) {
    save_options_ = save::options(o);
    if (remember && settings_) settings_->setValue("explore/save_options", qs(save::dumps(save_options_)));
    save_tips();
}

bool ExploreControls::can_save() const { return grid_->shown() ? bool(grid_->last()) : bool(shown_); }

save::Context ExploreControls::save_context() const {
    save::Context c;
    if (grid_->shown()) {
        c.grid = true;
        const auto last = grid_->last();
        if (!last) return c;
        bool all_h = true, first = true;
        int64_t T = 0;
        for (const auto& p : last->save) {
            if (!p) continue;
            if (first) c.hubble = p->hubble;
            first = false;
            all_h = all_h && p->hubble.has_value();
            c.box = c.box && p->box;
            T = std::max({T, p->n0, p->n1});
        }
        if (!all_h) c.hubble.reset();
        c.auto_title = last->save_title;
        const int rows = last->req.rows, cols = last->req.cols, gap = last->req.merged ? 0 : 6;
        c.pixels = std::pair<int64_t, int64_t>{cols * T + gap * (cols - 1), rows * T + gap * (rows - 1)};
        return c;
    }
    if (!shown_) return c;
    const MapCanvas* cv = view_->canvas;
    c.arrows = (cv->arrow_layer() && !cv->arrow_layer()->x.empty()) || cv->flow_layer().has_value();
    c.voids = voids_->outlines_shown() && cv->void_layer().has_value();
    c.critical = cv->crit_layer() && !cv->crit_layer()->points.empty();
    c.hubble = shown_->req.out->hubble();
    c.box = bool(shown_->req.out->box);
    c.auto_title = plain_title();
    c.pixels = std::pair<int64_t, int64_t>{shown_->w, shown_->h};
    return c;
}

bool ExploreControls::open_save_options() {
    save::OptionsDialog dlg(this, save_options_, save_context(), can_save());
    const int code = on_options_dialog ? on_options_dialog(dlg) : dlg.exec();
    if (code != QDialog::Accepted) return false;
    set_save_options(dlg.options());
    if (dlg.save_now) save_image();
    return true;
}

std::string ExploreControls::save_stem() const {
    try {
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
                m.out = p->out.get(), m.field = p->field, m.component = p->component, m.log = p->log;
                g.panels.push_back(m);
            }
            g.rows = q->rows, g.cols = q->cols, g.axis = q->axis, g.rel = q->rel, g.position = q->position;
            g.smooth_mpc = q->smooth_mpc, g.smooth3d = q->smooth3d, g.contours = q->contours, g.gradient = q->gradient;
            return save::grid_stem(g);
        }
        if (!shown_) return "explore";
        const MapResult& r = *shown_;
        save::MapName m;
        m.out = r.req.out.get();
        m.other = r.compared ? r.req.other.get() : nullptr;
        m.field = r.req.field, m.component = r.req.component, m.gradient = r.req.gradient;
        m.compare_mode = r.req.compare_mode;
        m.axis = r.req.axis, m.index = r.req.index, m.thickness = r.req.thickness;
        m.smooth_mpc = r.req.smooth_mpc, m.smooth3d = r.req.smooth3d, m.log = r.req.log && !r.compared;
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
        if (o.at("arrows").as_bool() && cv->arrow_layer() && !cv->arrow_layer()->x.empty()) m.overlays.push_back("arrows");
        if (o.at("arrows").as_bool() && cv->flow_layer()) m.overlays.push_back(flow_->mode() == "particles" ? "particle-paths" : flow_->mode() + "lines");
        if (o.at("voids").as_bool() && voids_->outlines_shown()) m.overlays.push_back("voids");
        if (o.at("critical").as_bool() && cv->crit_layer() && !cv->crit_layer()->points.empty())
            m.overlays.push_back("critical-points");
        return save::map_stem(m);
    } catch (const std::exception&) {
        return grid_->shown() ? "figure-grid" : "explore";
    }
}

void ExploreControls::write_bundle(const std::string& folder, const json::object& opts) const {
    if (grid_->shown()) write_grid_bundle(folder, opts);
    else write_map_bundle(folder, opts);
}

void ExploreControls::write_map_bundle(const std::string& folder, const json::object& opts_in) const {
    if (!shown_) throw std::runtime_error("no map on screen");
    const json::object opts = save::options(opts_in);
    const MapResult& r = *shown_;
    const ex::OutputSet& o = *r.req.out;
    const auto rest = o.dim == 3 ? rest_of(r.req.axis) : std::array<int, 2>{0, 1};
    std::array<double, 4> ext{0, double(o.n), 0, double(o.n)};
    std::array<double, 2> corner{0, 0}, length{double(o.n), double(o.n)};
    if (o.box) {
        const auto lo = o.lo(), len = o.length();
        corner = {lo[size_t(rest[0])], lo[size_t(rest[1])]};
        length = {len[size_t(rest[0])], len[size_t(rest[1])]};
        ext = {corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]};
    }
    const std::array<double, 4> map_ext = ext;
    if (const auto& z = r.req.zoom) {                 // a zoom: its region (the overlays stay in the map's frame)
        corner = {z->region.a0[0], z->region.a1[0]};
        length = {z->region.a0[1] - z->region.a0[0], z->region.a1[1] - z->region.a1[0]};
        ext = {corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]};
    } else if (r.hires && o.box) {                    // a hi-res plane: its own extent (a point-evaluated plane's part)
        corner = {r.hires->e0[0], r.hires->e1[0]};
        length = {r.hires->e0[1] - r.hires->e0[0], r.hires->e1[1] - r.hires->e1[0]};
        ext = {corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]};
    }
    const int64_t n0 = r.plane.n0, n1 = r.plane.n1;
    std::vector<double> values(size_t(n0 * n1));
    for (int64_t iy = 0; iy < n1; iy++)
        for (int64_t ix = 0; ix < n0; ix++) values[size_t(iy * n0 + ix)] = r.plane.v[size_t(ix * n1 + iy)];
    save::write_npy(folder + "/values.npy", values, n1, n0);
    const auto [label, bar] = map_labels(r);
    json::object p{{"values", "values.npy"},
                   {"log", r.req.log && !r.compared},
                   {"cmap", r.compared ? "RdBu_r" : r.req.cmap},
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
        save::write_npy_rgb(folder + "/rgb.npy", r.rgb, r.h, r.w);
        p["rgb"] = "rgb.npy";
    }
    // the overlays as drawn, in the map's frame
    const MapCanvas* cv = view_->canvas;
    save::Frame f;
    f.w = r.w, f.h = r.h, f.ext = ext;
    json::object ov;
    ov["contours"] = save::contours_json(cv->contour_layers(), r.lines ? r.lines->levels : std::vector<double>{}, f);
    ov["labels"] = save::labels_json(cv->contour_labels(), f, r.lines && r.lines->log);
    if (cv->arrow_layer() && !cv->arrow_layer()->x.empty()) ov["arrows"] = save::arrows_json(*cv->arrow_layer(), f);
    save::Frame mf = f;                               // the voids', critical points' and flow lines' frame
    if (r.req.zoom || r.hires) mf.w = int(o.n), mf.h = int(o.n), mf.ext = map_ext;   // (voids, critical points)
    if (cv->flow_layer()) ov["flow"] = save::flow_json(*cv->flow_layer(), cv->flow_own_frame() ? f : mf);
    if (cv->void_layer()) ov["voids"] = save::voids_json(*cv->void_layer(), mf);
    if (cv->crit_layer()) ov["critical"] = save::critical_json(*cv->crit_layer(), mf);
    p["overlay"] = ov;
    json::object b{{"kind", "map"},
                   {"options", opts},
                   {"title", plain_title()},
                   {"hubble", opt_num(o.hubble())},
                   {"view", json::array{cv->view()[0], cv->view()[1], cv->view()[2], cv->view()[3]}},
                   {"panels", json::array{p}},
                   {"slice", nullptr}};
    if (o.dim == 3 && !(r.req.thickness > 1 && !r.compared)) {
        const int a = r.req.axis;
        b["slice"] = json::object{{"name", std::string(1, "xyz"[a])},
                                  {"pos", (o.box ? o.lo()[size_t(a)] : 0.0) + (double(r.req.index) + 0.5) * cell_of(o, o.n)},
                                  {"text", map_where(r)},
                                  {"box", bool(o.box)},
                                  {"n", o.n},
                                  {"lo", o.box ? o.lo()[size_t(a)] : 0.0},
                                  {"length", o.box ? o.length()[size_t(a)] : double(o.n)}};
    }
    write_json(folder + "/figure.json", b);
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

void ExploreControls::write_grid_bundle(const std::string& folder, const json::object& opts_in) const {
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
        save::write_npy(folder + "/" + name, sp.values, sp.n1, sp.n0);
        save::Frame f;
        f.w = g.tile, f.h = g.tile, f.ox = sp.x0, f.oy = sp.y0, f.ext = sp.ext;
        const std::vector<ContourLayer> mine(g.contours.begin() + std::ptrdiff_t(sp.contours_begin),
                                             g.contours.begin() + std::ptrdiff_t(sp.contours_end));
        panels.push_back(json::object{
            {"values", name},
            {"log", sp.log},
            {"cmap", sp.cmap},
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
            {"overlay", json::object{{"contours", save::contours_json(mine, sp.levels, f)},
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
    if (first && first->dim == 3) {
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
        // the panels at full resolution (each at the largest panel's own pixels, not enlarged); a borderless figure's
        // panels touch, so its full-resolution twin is merged
        GridRequest q = g.req;
        q.max_tile = int64_t(1) << 30;
        q.enlarge = false;
        if (opts.at("kind").as_string() != "full") q.merged = true;
        const GridResult full = make_grid(q);
        save::write_npy_rgb(folder + "/rgb.npy", full.rgb, full.h, full.w);
        b["rgb"] = "rgb.npy";
        save::Frame f;
        f.w = full.w, f.h = full.h, f.ext = {0, double(full.w), double(full.h), 0};
        b["pixel_contours"] = save::contours_json(full.contours, {}, f);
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
    write_json(folder + "/figure.json", b);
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
        const bool ok = view_->canvas->grab().save(qs(p), "PNG");
        view_->busy->setVisible(busy);
        return ok;
    };
    try {
        if (!can_save()) throw std::runtime_error(grid_->shown() ? "no figure grid on screen" : "no map on screen");
        if (how == "voids") {
            say(true, "saved " + voids_->write_csv(path));
            return;
        }
        if (how == "screen") {
            if (!screen(path)) throw std::runtime_error("cannot write " + path);
            say(true, "saved " + path + " as the screen shows it");
            return;
        }
        if (!grid_->shown() && values_suffix(path)) {
            const MapResult& r = *shown_;
            const ex::OutputSet& o = *r.req.out;
            const auto rest = o.dim == 3 ? rest_of(r.req.axis) : std::array<int, 2>{0, 1};
            std::array<double, 2> lo{0, 0}, hi{double(o.n), double(o.n)};
            if (o.box) {
                const auto l = o.lo(), len = o.length();
                lo = {l[size_t(rest[0])], l[size_t(rest[1])]};
                hi = {lo[0] + len[size_t(rest[0])], lo[1] + len[size_t(rest[1])]};
            }
            say(true, "saved " + save::save_values(path, r.plane.v, r.plane.n0, r.plane.n1, lo, hi,
                                                   {std::string(1, "xyz"[rest[0]]), std::string(1, "xyz"[rest[1]])},
                                                   o.box ? "Mpc" : "cells"));
            return;
        }
        const json::object opts = save_options_;
        const std::string fmt_ = save::format_of(path, std::string(opts.at("format").as_string()));
        const std::string folder = save::bundle_folder();
        try {
            write_bundle(folder, opts);
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove_all(folder, ec);
            throw;
        }
        const bool grid = grid_->shown();
        const bool csv = !grid && opts.at("voids").as_bool() && voids_->outlines_shown();
        drawer_->start(folder, path, [this, path, fmt_, opts, csv, screen, say](bool ok, const std::string& written,
                                                                                 const std::string& note) {
            if (ok) {
                std::string msg = "saved " + written;
                if (csv) {                       // the voids drawn, beside the map ('_voids' not said twice)
                    const std::filesystem::path p(path);
                    std::string stem = p.stem().string();
                    if (stem.size() >= 6 && stem.compare(stem.size() - 6, 6, "_voids") == 0) stem.resize(stem.size() - 6);
                    try {
                        msg += ", " + voids_->write_csv((p.parent_path() / (stem + "_voids.csv")).string());
                    } catch (const std::exception& e) {
                        msg += std::string(" (the voids' table: ") + e.what() + ")";
                    }
                }
                json::object as_saved = opts;            // the format the file's name asked for
                as_saved["format"] = fmt_;
                msg += " (" + save::describe(as_saved) + ")" + (note.empty() ? "" : "; " + note);
                say(true, msg);
            } else if (note != "too_large" && (fmt_ == "png" || fmt_ == "tiff") && screen(path)) {
                say(true, "saved " + path + " as the screen shows it (the figure failed: " + written + ")");
            } else {
                say(false, "could not save " + path + ": " + written);
            }
        });
    } catch (const std::exception& e) {
        say(false, "could not save " + path + ": " + e.what());
    }
}

void ExploreControls::save_image() {
    if (!can_save()) return;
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
    const QString f = QFileDialog::getSaveFileName(
        this, grid ? "Save the figure grid" : "Save the map",
        QDir::home().filePath(qs(save_stem() + "." + ext0)), order.join(";;"), &chosen);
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
