#include "explore_tab.h"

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
#include <QMetaObject>
#include <QPointer>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

#include "explore_canvas.h"
#include "../analysis/explore_contours.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_slice.h"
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
};

struct MapResult {
    MapRequest req;
    ex::Plane plane;                    // n0 x n1 (rows: the first remaining axis)
    std::vector<uint8_t> rgb;           // the picture: plane.T[::-1]
    int w = 0, h = 0;
    double lo = 0, hi = 1;
    int64_t nodata = 0;
    bool compared = false, cube_range = false;
    double cell = 1;                    // the plane's cell side (Mpc, or cells without a box)
    std::optional<ex::Arrows> arrows;
    std::optional<ct::MapLines> lines;
    std::vector<std::vector<ct::Polyline>> image_lines;
    std::string note;                   // said under the map (a refusal's reason, a slab's)
};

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

std::pair<double, double> whole_cube_range(const MapRequest& q, double sigma) {
    const ex::OutputSet& o = *q.out;
    char key[512];
    std::snprintf(key, sizeof key, "%s|%s|%s|%s|%d|%.6g|%d|%.6g", o.root.c_str(), q.field.c_str(), q.component.c_str(),
                  q.gradient.c_str(), int(q.log), q.clip, int(q.symmetric), sigma);
    if (auto v = g_ranges.get(key)) return *v;
    std::vector<double> all;
    const auto planes = o.dim == 2 ? std::vector<int64_t>{0} : ex::range_planes(o.n, 16);
    for (int64_t i : planes) {
        ex::Plane p = ex::slice(o, q.field, o.dim == 2 ? 2 : 0, i, q.component, q.gradient);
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
    const ex::OutputSet& o = *q.out;
    const double sigma = q.smooth_mpc > 0 ? q.smooth_mpc / cell_of(o, o.n) : 0.0;
    const bool slab = q.thickness > 1 && o.dim == 3;
    if (q.other) {                       // a difference map (choice 23: across resolutions on the coarser cells)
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
    for (int64_t y = 0; y < n1; y++)
        for (int64_t x = 0; x < n0; x++) img[size_t(y * n0 + x)] = r->plane.v[size_t(x * n1 + (n1 - 1 - y))];
    const bool log = q.log && !r->compared;
    const bool sym = r->compared || q.symmetric;
    std::optional<std::pair<double, double>> vr = q.fixed;
    if (!vr && q.range_mode == "cube" && !r->compared && !slab && !q.smooth3d && q.cmap != ex::kWebCmap) {
        vr = whole_cube_range(q, sigma);
        r->cube_range = true;
    }
    const auto c = ex::colorize(img, r->compared ? "RdBu_r" : q.cmap, log, q.clip, 100.0 - q.clip, sym, vr, true);
    r->rgb = c.rgb;
    r->w = int(n0), r->h = int(n1);
    r->lo = c.vmin, r->hi = c.vmax;
    r->nodata = c.nodata;
    if (q.arrows && !r->compared && ex::is_vector_field(q.field))
        r->arrows = ex::arrow_field(o, q.field, q.axis, q.index, 32, sigma, q.gradient);
    if (q.contours) {
        ct::TraceOptions t;
        // the window shown (choice 6: traced at the screen's resolution): image fractions -> plane rows / columns
        t.window.r0 = int64_t(std::floor(q.view[0] * n0));
        t.window.r1 = int64_t(std::ceil(q.view[2] * n0));
        t.window.c0 = n1 - int64_t(std::ceil(q.view[3] * n1));
        t.window.c1 = n1 - int64_t(std::floor(q.view[1] * n1));
        t.target = q.target;
        t.periodic = o.wraps() && !r->compared && n0 == o.n;
        t.diverging = sym;
        t.min_px = 6.0;                  // choice 25: crowded levels thinned below 6 screen pixels apart
        r->lines = ct::map_lines(r->plane.v, n0, n1, q.field, r->lo, r->hi, log, r->compared ? "RdBu_r" : q.cmap,
                                 r->compared, q.detail, t);
        if (r->lines) r->image_lines = ct::image_lines(*r->lines);
    }
    return r;
}

}  // namespace

// one map at a time on its own thread; a request waiting is replaced by a newer one (only the latest is served)
class MapWorker {
public:
    using Done = std::function<void(std::shared_ptr<MapResult>)>;
    using Failed = std::function<void(std::string, uint64_t)>;
    MapWorker(QObject* context, Done done, Failed failed)
        : context_(context), done_(std::move(done)), failed_(std::move(failed)), thread_([this] { loop(); }) {}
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
            try {
                r = make_map(q);
            } catch (const ex::Smooth3DRefused& e) {
                why = e.what();
            } catch (const std::exception& e) {
                why = std::string("The map could not be made: ") + e.what();
            }
            if (r)
                QMetaObject::invokeMethod(context_, [d = done_, r] { d(r); }, Qt::QueuedConnection);
            else
                QMetaObject::invokeMethod(context_, [f = failed_, why, s = q.serial] { f(why, s); },
                                          Qt::QueuedConnection);
        }
    }
    QObject* context_;
    Done done_;
    Failed failed_;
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
}

// ------------------------------------------------------------------------------------------------ ExploreControls
ExploreControls::ExploreControls(ExploreView* view, std::function<std::string()> data_root,
                                 std::function<std::vector<std::string>()> custom_dirs, QSettings* settings,
                                 QWidget* parent)
    : QWidget(parent), view_(view), data_root_(std::move(data_root)), custom_dirs_(std::move(custom_dirs)),
      settings_(settings) {
    build();
    worker_ = std::make_unique<MapWorker>(
        this, [this](std::shared_ptr<MapResult> r) { drawn(std::move(r)); },
        [this](std::string why, uint64_t s) { failed(why, s); });
    view_->canvas->on_hover = [this](int x, int y) { hover(x, y); };
    view_->canvas->on_view_changed = [this] {
        if (contours_->isChecked()) schedule_render(250);     // the lines traced again for the part shown
    };
}

ExploreControls::~ExploreControls() { worker_.reset(); }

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
    sim_->setToolTip("The simulation whose outputs to show; the custom snapshots have an entry of their own");
    auto* refresh = new QToolButton;
    refresh->setText(QString::fromUtf8("↻"));
    refresh->setToolTip("Look for outputs again");
    connect(refresh, &QToolButton::clicked, this, [this] { refresh_outputs(); });
    auto* srow = new QHBoxLayout;
    srow->addWidget(sim_, 1);
    srow->addWidget(refresh);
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
    mf->addRow("", position_);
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
        render();
    });
    connect(index_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int i) {
        slider_->blockSignals(true);
        slider_->setValue(i);
        slider_->blockSignals(false);
        if (current_ && current_->n > 0) keep_frac_ = (i + 0.5) / double(current_->n);
        if (!building_) render();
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
    pages_->addTab(cp, "Compare");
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

void ExploreControls::refresh_outputs(const std::string& select) {
    const std::string keep = !select.empty() ? select : current_ ? current_->root : "";
    try {
        outputs_ = ex::find_outputs(data_root_ ? data_root_() : "", custom_dirs_ ? custom_dirs_() : std::vector<std::string>{});
    } catch (const std::exception& e) {
        outputs_.clear();
        if (status) status(std::string("Explore: ") + e.what());
    }
    rebuild_sims();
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
std::string group_of(const ex::OutputSet& o) { return o.sim.empty() ? std::string("Custom snapshots") : o.sim; }
}  // namespace

void ExploreControls::rebuild_sims() {
    building_ = true;
    const QString keep = sim_->currentText();
    sim_->clear();
    std::vector<std::string> sims;
    bool custom = false;
    for (const auto& [t, o] : outputs_) {
        if (o->sim.empty()) custom = true;
        else if (std::find(sims.begin(), sims.end(), o->sim) == sims.end()) sims.push_back(o->sim);
    }
    std::sort(sims.begin(), sims.end(), ex::sim_less);
    for (const auto& s : sims) sim_->addItem(qs(s), qs(s));
    if (custom) sim_->addItem("Custom snapshots", "Custom snapshots");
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
    if (grp == "Custom snapshots") {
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
        if (grp == "Custom snapshots") {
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

void ExploreControls::show_output(std::shared_ptr<ex::OutputSet> o) {
    const auto prev = current_;
    const bool same_grid = prev && prev->root == o->root && prev->n == o->n;
    current_ = o;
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
    const int64_t index = flat ? 0 : same_grid ? index_->value()
                                   : keep_frac_ >= 0 ? std::min<int64_t>(o->n - 1, int64_t(keep_frac_ * double(o->n)))
                                                     : o->n / 2;
    for (QWidget* w : {static_cast<QWidget*>(index_), static_cast<QWidget*>(slider_)}) w->setEnabled(!flat);
    index_->setRange(0, flat ? 0 : int(o->n - 1));
    slider_->setRange(0, flat ? 0 : int(o->n - 1));
    index_->setValue(int(index));
    slider_->setValue(int(index));
    if (keep_frac_ < 0 && !flat) keep_frac_ = (double(index) + 0.5) / double(o->n);
    smooth_->setSuffix(o->box ? " Mpc" : " cells");
    building_ = false;
    if (prev && (!same_grid || prev->dim != o->dim)) view_->canvas->reset_view();
    field_changed();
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
    const std::string why_avg = ex::average_why_not(name, comp);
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
    const std::string why3d = ex::smooth3d_why(o, name, gradient());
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
    MapRequest q;
    q.serial = ++serial_;
    q.out = current_;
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
    worker_->submit(q);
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

void ExploreControls::drawn(std::shared_ptr<MapResult> r) {
    if (r->req.serial < drawn_serial_) return;
    drawn_serial_ = r->req.serial;
    if (drawn_serial_ == serial_) view_->busy->hide();
    const bool keep_view = shown_ && shown_->req.out == r->req.out && shown_->req.axis == r->req.axis &&
                           shown_->w == r->w && shown_->h == r->h;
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
    view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep_view);
    // the contour lines: per level a path in image pixels, its colour, width and dash; the labels
    std::vector<ContourLayer> layers;
    std::vector<ContourLabel> labels;
    std::vector<std::pair<double, QColor>> marks;
    if (r->lines) {
        const auto& m = *r->lines;
        for (size_t k = 0; k < r->image_lines.size(); k++) {
            const auto& c = m.colours[k];
            ContourLayer L;
            L.colour = QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2]));
            L.width_pt = m.styles[k].width;
            L.dashed = m.styles[k].dashed;
            for (const auto& ln : r->image_lines[k]) {
                if (ln.pts.empty()) continue;
                L.path.moveTo(ln.pts[0][0], ln.pts[0][1]);
                for (size_t i = 1; i < ln.pts.size(); i++) L.path.lineTo(ln.pts[i][0], ln.pts[i][1]);
                if (ln.closed) L.path.closeSubpath();
            }
            marks.emplace_back(m.levels[k], L.colour);
            layers.push_back(std::move(L));
        }
        for (const auto& l : m.labels) {
            const auto& c = m.colours[l.level];
            labels.push_back({l.i + 0.5, double(m.cols) - l.j - 0.5, l.angle, qs(l.text),
                              QColor::fromRgbF(float(c[0]), float(c[1]), float(c[2]))});
        }
        contour_count_->setText(QString::number(m.levels.size()) + " lines");
    } else {
        contour_count_->clear();
    }
    view_->canvas->set_contours(std::move(layers), std::move(labels));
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
    const std::string fam = o.gradient_family(r->req.field, r->req.gradient);
    std::string label = o.field_label(r->req.field, fam);
    const bool log = r->req.log && !r->compared;
    std::string bar = r->compared ? (r->req.compare_mode == "ratio" ? "log₁₀ A/B of " : "A − B of ") + label
                                  : ex::colourbar_label(label, r->req.field, r->req.component, log);
    view_->colorbar->set(ex::lut(r->compared ? "RdBu_r" : r->req.cmap), r->lo, r->hi, qs(bar), log, r->nodata, marks);
    if (hover_x_ >= 0) hover(hover_x_, hover_y_);      // the readout of the new map where the mouse is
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
    position_->setText(qs(where));
    std::string title = "<b>" + label + "</b>" + (where.empty() ? "" : " · " + where);
    if (r->cube_range) title += " · <span style='color:gray'>colours: the whole cube's range</span>";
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
    view_->canvas->clear(qs(why));
    view_->colorbar->clear();
    if (status) status(why);
}

void ExploreControls::hover(int x, int y) {
    hover_x_ = x, hover_y_ = y;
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
    const double lo0 = o.box ? o.lo()[size_t(rest[0])] : 0.0, lo1 = o.box ? o.lo()[size_t(rest[1])] : 0.0;
    char b[256];
    const bool none = !std::isfinite(v) || (r.req.log && !r.compared && !(v > 0));
    std::snprintf(b, sizeof b, "%c = %.3f, %c = %.3f %s   ·   %s", "xyz"[rest[0]], lo0 + (double(i) + 0.5) * r.cell,
                  "xyz"[rest[1]], lo1 + (double(j) + 0.5) * r.cell, o.box ? "Mpc" : "cells",
                  none ? "no value" : QString::number(v, 'g', 5).toStdString().c_str());
    view_->readout->setText(qs(b));
}

void ExploreControls::step_slice(int delta) {
    if (current_ && current_->dim == 3) index_->setValue(std::clamp(index_->value() + delta, 0, int(current_->n - 1)));
}

void ExploreControls::step_field(int delta) {
    const int i = field_->currentIndex() + delta;
    if (i >= 0 && i < field_->count()) field_->setCurrentIndex(i);
}

QWidget* ExploreControls::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{
        {"sim", sim_},         {"snap", snap_},         {"prefix", prefix_},       {"field", field_},
        {"component", component_}, {"vectors", vectors_}, {"axis", axis_},       {"index", index_},
        {"thickness", thickness_}, {"cmap", cmap_},       {"log", log_},           {"range_mode", range_mode_},
        {"clip", clip_},       {"fixed", fixed_},       {"vmin", vmin_},           {"vmax", vmax_},
        {"smooth", smooth_},   {"smooth3d", smooth3d_}, {"ps_gradient", ps_gradient_}, {"contours", contours_},
        {"detail", detail_},   {"compare", compare_},   {"compare_mode", compare_mode_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

bool ExploreControls::wait_drawn(int ms) {
    QElapsedTimer t;
    t.start();
    while (drawn_serial_ < serial_ || render_pending_) {
        if (t.elapsed() > ms) return false;
        QApplication::processEvents(QEventLoop::AllEvents, 50);
        QThread::msleep(5);
    }
    return true;
}

json::object ExploreControls::dump() const {
    json::object d;
    d["outputs"] = int64_t(outputs_.size());
    d["output"] = current_ ? json::value(current_->root) : json::value(nullptr);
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
    d["thickness_enabled"] = thickness_->isEnabled();
    d["contours_enabled"] = contours_->isEnabled();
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
    return d;
}

}  // namespace lamina::app
