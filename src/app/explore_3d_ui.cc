// The Explore tab's 3D page (explore_3d_ui.h; explore_3d.py's View3DMixin).
#include "explore_3d_ui.h"

#include <QAbstractListModel>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QListView>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QThread>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>

#include "../analysis/cancel.h"
#include "../analysis/explore_contours.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/machine.h"
#include "../analysis/util.h"
#include "../memory_budget.h"
#include "explore_canvas.h"
#include "explore_rows.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "explore_tables.h"
#include "quiet_work.h"
#include "volume_rhi.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = explore;
namespace vol = explore::vol;
namespace ct = explore::contours;
namespace json = boost::json;
namespace ps = explore::presets;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
const char* const kAxes[3] = {"x", "y", "z"};
constexpr double kMarkCells = 1.5;           // a void without an ellipsoid: a sphere of this many cells (its mark)
constexpr double kOneVoidReach = 1.75;       // "Inside one void": the window's half side, in the void's radii
constexpr int kSaveSide = 3000, kSaveMax = 8192;
// work ahead: what a volume may take of memory, and read from files: of a field of the menu, of an output a step of the
// redshift away (and of the map's field once 3D was used)
constexpr double kAheadBytes = 1e9, kAheadRead = 2.5e8, kAheadStep = 6e8;
constexpr int kFieldsAhead = 6;

// the Void menu: a line of its own first, then the voids, the largest first. There may be 10^5 of them, and the menu follows
// every step of their Sizes: a line is worded when it is looked at, and they are sorted when one is
class VoidMenu : public QAbstractListModel {
public:
    using QAbstractListModel::QAbstractListModel;
    void set(const QString& first, const VoidSource3D* of) {
        beginResetModel();
        first_ = first, cat_ = of ? of->cat : nullptr, rows_ = of ? of->rows : std::vector<int64_t>();
        ellipsoids_ = of && of->ellipsoids, largest_ = of && of->largest, sorted_ = false;
        endResetModel();
    }
    int rowCount(const QModelIndex& in = {}) const override { return in.isValid() ? 0 : 1 + int(rows_.size()); }
    QVariant data(const QModelIndex& at, int role) const override {
        if (role == Qt::EditRole) role = Qt::DisplayRole;         // (macOS: its own menu asks for this one)
        if (!at.isValid() || at.row() > int(rows_.size())) return {};
        if (at.row() == 0) return role == Qt::DisplayRole ? QVariant(first_) : QVariant();
        in_order();
        const int64_t k = rows_[size_t(at.row() - 1)];
        return role == Qt::DisplayRole ? QVariant(qs(line(k))) : role == Qt::UserRole ? QVariant(qlonglong(k)) : QVariant();
    }
    int place(int64_t k) const {                          // of a void in the menu (0: not in it)
        in_order();
        const auto it = std::find(rows_.begin(), rows_.end(), k);
        return it == rows_.end() ? 0 : 1 + int(it - rows_.begin());
    }
    std::string longest() const {                         // the first of the lines with the most letters
        const auto digits = [](double v) { return v < 10 ? 1 : 1 + int(std::log10(v)); };
        int64_t at = -1;
        int most = 0;
        in_order();
        for (const int64_t k : rows_) {
            const double r = radius(k);
            const int n = digits(double(k)) + (std::isfinite(r) ? 20 + digits(r) : 12) + (std::isfinite(cat_->delta[size_t(k)]) ? 20 : 0) + (cat_->delta[size_t(k)] < 0 ? 3 : 0);
            if (n > most) most = n, at = k;
        }
        return at < 0 ? "" : line(at);
    }

private:
    double radius(int64_t k) const { return (ellipsoids_ ? cat_->drawn.r : ex::sphere_radii(*cat_, largest_))[size_t(k)]; }
    std::string line(int64_t k) const {
        const double r = radius(k);
        char b[48];
        std::snprintf(b, sizeof b, "%s %.2f Mpc", ellipsoids_ ? "R_ell" : ex::sphere_name(*cat_, largest_).c_str(), r);
        std::string t = "void " + std::to_string(k) + " · " + (std::isfinite(r) ? b : "no ellipsoid");
        if (std::isfinite(cat_->delta[size_t(k)])) t += " · " + ex::depth_text(cat_->delta[size_t(k)]);
        return t;
    }
    void in_order() const {
        if (std::exchange(sorted_, true)) return;
        std::vector<std::pair<double, int64_t>> by;
        by.reserve(rows_.size());
        for (const int64_t k : rows_) by.emplace_back(std::isfinite(radius(k)) ? radius(k) : -1, k);
        std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < by.size(); i++) rows_[i] = by[i].second;
    }
    QString first_;
    std::shared_ptr<const ex::VoidCatalogue> cat_;
    mutable std::vector<int64_t> rows_;
    bool ellipsoids_ = true, largest_ = false;
    mutable bool sorted_ = false;
};

const char* kViewTip = "Drag turns, wheel or pinch zooms, two fingers move; double-click approaches a void";
const char* kStyleTip = "Planes: the map's slice and two planes across it";
const char* kRangeTip = "Transparent below the low end";
const char* kNoRange = "Once the volume is drawn";
const char* kResetTip = "Also resets the opacity";
const char* kOpacityTip = "Opacity at the high end of the range";

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

// a value s on the volume's scale (a slider's; an end of the range at the start) as the shortest number of the field's unit
// within a tenth of 'step', the slider's: the box says what is drawn
double short_value(double s, double step, bool log) {
    const double v = log ? std::pow(10.0, s) : s, room = 0.1 * step * (log ? std::log(10.0) * v : 1.0);
    if (!log && std::abs(v) <= room) return 0.0;
    for (int digits = 1; digits <= 15; digits++)
        if (const double t = QString::number(v, 'g', digits).toDouble(); std::abs(t - v) <= room) return log ? std::log10(t) : t;
    return s;
}
// what the voids inside one are kept under: the table and the void's place
std::string group_key(const std::string& table, const ex::VoidCatalogue& c, int64_t row) {
    std::string k = table;
    for (size_t a = 0; a < 3 && row >= 0; a++) k += "|" + fmt("%.9g", c.centres[size_t(row)][a]);
    return k;
}
bool later_than(const ex::OutputSet& a, const ex::OutputSet& b) { return *a.redshift < *b.redshift - 1e-4; }
}  // namespace

// one plane's values as they were read: coloured again without reading
struct RawPlane3D {
    std::string key;                     // what they are
    std::vector<double> vals;            // (w, h): vals[c * h + j]
    int64_t w = 0, h = 0, s = 1;         // ... one cell in s
};
using RawPlanes3D = std::array<std::shared_ptr<const RawPlane3D>, 3>;

struct Request3D {
    Ctx3D c;
    std::string style;
    int detail = vol::kDefaultDetail, want = vol::kDefaultDetail;
    std::string note;
    std::string asked, stored_why;       // the map's derivative; why the volume is of the stored one instead
    view3d::V3 lo{}, hi{};
    std::array<int64_t, 3> index{};
    std::array<bool, 3> shown{true, true, true};
    std::string vkey;                    // names the volume, or the planes with their colours
    std::string values_key;              // the planes' values, but for their places
    RawPlanes3D had;                     // ... those shown before
    ps::Request preset;                  // (id '': the map's field)
    std::optional<std::pair<int64_t, std::string>> closed;       // the void closed up on, of which catalogue
    std::vector<int> first_levels;       // the coarse copies a first look may come from, and what the volume must have to
    double first_from = 0;               // read (bytes) for one
};

struct Result3D {
    Request3D req;
    bool first = false;                          // shown until the volume asked for is there: the field from its coarse copy, or
                                                 // a preset without its shapes
    std::shared_ptr<const ps::Built> built;      // a preset's
    std::shared_ptr<const vol::Prepared> prep;
    std::array<std::shared_ptr<Plane3D>, 3> planes;
    RawPlanes3D raw;
    view3d::V3 lo{}, hi{};
    std::pair<double, double> vrange{0, 1};
    int64_t nodata = 0;
    std::optional<std::vector<double>> marks_of;          // the planes' contour levels (the bar's marks)
    std::vector<std::array<double, 3>> mark_rgb;
};

namespace {
// the planes as planes3d reads them: the map's slices (smoothed as the map), cut to the window, strided, coloured on
// one range (the map's fixed range, else the clip percentiles of all three)
std::shared_ptr<Result3D> read_planes(const Request3D& q) {
    auto r = std::make_shared<Result3D>();
    r->req = q;
    const ex::OutputSet& o = *q.c.out;
    const int64_t n = o.n;
    const auto L = o.lo(), len = o.length();
    const view3d::V3 origin{L[0], L[1], L[2]}, cell{len[0] / n, len[1] / n, len[2] / n};
    const auto w = view3d::cell_window(q.lo, q.hi, origin, cell, n);
    r->lo = w.lo, r->hi = w.hi;
    const double sigma = o.smooth_cells(q.c.smooth_mpc);
    auto& raw = r->raw;
    std::vector<double> all;
    for (int a = 0; a < 3; a++) {
        if (!q.shown[size_t(a)]) continue;
        const std::string key = q.values_key + "|" + kAxes[a] + std::to_string(q.index[size_t(a)]);
        if (const auto& had = q.had[size_t(a)]; had && had->key == key) {
            raw[size_t(a)] = had;
            all.insert(all.end(), had->vals.begin(), had->vals.end());
            continue;
        }
        const auto plane = ex::map_plane(o, q.c.field, a, q.index[size_t(a)], q.c.component, q.c.gradient, sigma,
                                         q.c.smooth3d);
        const auto ra = view3d::rest_axes(a);
        const auto& I0 = w.idx[size_t(ra[0])];
        const auto& I1 = w.idx[size_t(ra[1])];
        const int s = view3d::stride_for(int64_t(I0.size()), int64_t(I1.size()));
        RawPlane3D rw;
        rw.key = key;
        rw.s = s;
        rw.w = int64_t(I0.size()) / s, rw.h = int64_t(I1.size()) / s;
        rw.vals.resize(size_t(rw.w * rw.h));
        for (int64_t c = 0; c < rw.w; c++)
            for (int64_t j = 0; j < rw.h; j++)
                rw.vals[size_t(c * rw.h + j)] = plane.v[size_t(I0[size_t(c * s)] * plane.n1 + I1[size_t(j * s)])];
        all.insert(all.end(), rw.vals.begin(), rw.vals.end());
        raw[size_t(a)] = std::make_shared<const RawPlane3D>(std::move(rw));
    }
    r->vrange = q.c.fixed ? *q.c.fixed
                          : ex::value_range(all.empty() ? std::vector<double>{0.0} : all, q.c.log, q.c.clip,
                                            100.0 - q.c.clip, q.c.symmetric);
    for (int a = 0; a < 3; a++) {
        if (!raw[size_t(a)]) continue;
        const RawPlane3D& rw = *raw[size_t(a)];
        const auto ra = view3d::rest_axes(a);
        std::vector<double> img(size_t(rw.w * rw.h));    // columns along r0, rows r1 downward
        for (int64_t row = 0; row < rw.h; row++)
            for (int64_t c = 0; c < rw.w; c++) img[size_t(row * rw.w + c)] = rw.vals[size_t(c * rw.h + (rw.h - 1 - row))];
        const auto col = ex::colorize(img, q.c.cmap, q.c.log, q.c.clip, 100.0 - q.c.clip, q.c.symmetric, r->vrange);
        r->nodata += col.nodata;
        auto pl = std::make_shared<Plane3D>();
        pl->img = QImage(col.rgb.data(), int(rw.w), int(rw.h), int(rw.w * 3), QImage::Format_RGB888).copy();
        pl->values = rw.vals;
        pl->vw = int(rw.w), pl->vh = int(rw.h), pl->stride = int(rw.s);
        pl->lo2 = {w.lo[size_t(ra[0])], w.lo[size_t(ra[1])]};
        pl->hi2 = {pl->lo2[0] + double(rw.w * rw.s) * cell[size_t(ra[0])], pl->lo2[1] + double(rw.h * rw.s) * cell[size_t(ra[1])]};
        pl->pos = view3d::plane_position(q.index[size_t(a)], origin[size_t(a)], cell[size_t(a)], w.lo[size_t(a)],
                                         w.hi[size_t(a)], len[size_t(a)]);
        if (q.c.contours) {                  // the map's lines on this plane, in its texture's pixels (styles 8-9)
            ct::TraceOptions t;
            t.target = std::max<int64_t>(rw.w, rw.h);
            t.diverging = q.c.symmetric;
            t.labels = false;
            t.periodic = o.wraps() && rw.s == 1 && rw.w == n && rw.h == n;
            const auto m = ct::map_lines(rw.vals, rw.w, rw.h, q.c.field, r->vrange.first, r->vrange.second, q.c.log,
                                         q.c.cmap, false, q.c.contour_detail, t);
            if (m) {
                const auto il = ct::image_lines(*m);
                const auto solid = ct::solid_colours(m->levels, r->vrange.first, r->vrange.second, q.c.cmap);
                for (size_t k = 0; k < il.size(); k++) {
                    Plane3D::Level L;
                    L.colour = QColor::fromRgbF(float(solid[k][0]), float(solid[k][1]), float(solid[k][2]));
                    L.width = m->styles[k].width;
                    L.dashed = m->styles[k].dashed;
                    for (const auto& ln : il[k]) {
                        std::vector<view3d::V2> pts;
                        for (const auto& p : ln.pts) pts.push_back({p[0], p[1]});
                        if (ln.closed && !pts.empty()) pts.push_back(pts.front());
                        if (pts.size() > 1) L.polylines.push_back(std::move(pts));
                    }
                    pl->lines.push_back(std::move(L));
                }
                if (!r->marks_of) r->marks_of = m->levels, r->mark_rgb = solid;
            }
        }
        r->planes[size_t(a)] = pl;
    }
    return r;
}
}  // namespace

namespace {
std::shared_ptr<Result3D> volume_result(const Request3D& q, std::shared_ptr<const vol::Prepared> p) {
    auto r = std::make_shared<Result3D>();
    r->req = q;
    r->lo = p->lo, r->hi = p->hi;
    r->prep = std::move(p);
    return r;
}
std::shared_ptr<Result3D> preset_result(const Request3D& q, std::shared_ptr<const ps::Built> b) {
    auto r = volume_result(q, b->volume);
    r->req.c.log = b->volume->log;
    r->built = std::move(b);
    return r;
}
bool fitted(const Request3D& q) { return !ex::named_colours(q.c.cmap); }
std::shared_ptr<const vol::Prepared> kept_volume(const Request3D& q) {
    return vol::prepared_hit(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.log, q.c.gradient, fitted(q));
}

// The volume to show until q's is made, where that reads a lot: a kept one of another detail, else one of a coarse copy
// (at the menu's lowest detail). Null: none, or q's own is soon there
std::shared_ptr<const vol::Prepared> first_volume(const Request3D& q, vol::Progress* progress) {
    const double need = vol::read_bytes(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.gradient);
    if (need < q.first_from) return nullptr;
    for (auto d = std::rbegin(vol::kDetails); d != std::rend(vol::kDetails); ++d) {
        Request3D other = q;
        other.detail = *d;
        if (auto p = *d != q.detail ? kept_volume(other) : nullptr) return p;
    }
    const int detail = std::min(q.detail, vol::kDefaultDetail);
    std::shared_ptr<const ex::OutputSet> from = q.c.out;       // (at the lower detail its own average may read a coarse copy)
    if (const double low = vol::read_bytes(from, q.c.field, q.c.component, q.lo, q.hi, detail, q.c.gradient);
        !std::isfinite(low) || 3 * low > need)                 // (not finite: computed from the velocity)
        from = vol::first_look(q.c.out, q.c.field, q.c.gradient, q.first_levels);
    // (a copy as large as what the volume itself reads: no help; not finite: computed from the copy's small velocity grid)
    if (!from) return nullptr;
    if (const double less = from == q.c.out ? 0 : vol::read_bytes(from, q.c.field, q.c.component, q.lo, q.hi, detail, q.c.gradient);
        std::isfinite(less) && 2 * less > need) return nullptr;
    auto avg = vol::average_window(from, q.c.field, q.c.component, q.lo, q.hi, detail, progress, q.c.gradient);
    avg.cells = vol::window_shape(*q.c.out, q.lo, q.hi, int(q.c.out->n));       // (the asked grid's, also of a copy)
    return vol::prepare(avg, q.c.log, progress, fitted(q));
}
}  // namespace

// --------------------------------------------------------------------------------------------------------- build
View3DPanel::View3DPanel(QVBoxLayout* page, ExploreView* view, QWidget* owner)
    : QObject(owner), view_(view), v3_(view->view3d), owner_(owner), shell_work_(std::make_unique<ShellWork3D>()) {
    build(page);
    v3_->on_hover = [this](double x, double y) { hover(x, y); };
    v3_->on_click = [this](double x, double y) {
        if (auto row = v3_->sphere_at(x, y)) select(*row);
    };
    v3_->on_double = [this](double x, double y) {
        if (auto row = v3_->sphere_at(x, y)) close_up(*row);
    };
    v3_->on_drawn_by = [this] { buttons(); };
    v3_->cam.perspective = persp_->isChecked();
    style_changed();
    apply_tf();
    buttons();
}

View3DPanel::~View3DPanel() {
    if (progress_) progress_->cancel = true;
    if (worker_.joinable()) worker_.join();
    if (finder_.joinable()) finder_.join();
}

void View3DPanel::build(QVBoxLayout* v) {
    auto* row = new WrapRow;
    reset_ = new QPushButton("Reset view");
    connect(reset_, &QPushButton::clicked, this, [this] { v3_->reset_view(); });
    style_ = new QComboBox;
    style_->addItem("volume", "volume");
    style_->addItem("planes", "planes");
    style_->setToolTip(kStyleTip);
    connect(style_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { style_changed(); });
    persp_ = new QCheckBox("Perspective");
    persp_->setChecked(true);
    connect(persp_, &QCheckBox::toggled, this, [this](bool on) { v3_->set_perspective(on); });
    for (auto* w : std::initializer_list<QWidget*>{reset_, style_}) row->addWidget(w);
    v->addLayout(row);
    row = new WrapRow;
    row->addWidget(new QLabel("Preset"));
    row->join();
    preset_ = new QComboBox;
    preset_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    preset_->setMinimumContentsLength(18);
    preset_->addItem("The map's field", QString());
    for (const auto& p : ps::all()) preset_->addItem(p.name, p.id);
    connect(preset_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { preset_changed(); });
    connect(preset_, qOverload<int>(&QComboBox::activated), this, [this](int j) {
        if (std::exchange(changed_to_, -1) == j || preset().empty()) return;
        heavy_asked_.first.clear();              // (a No holds until a preset is chosen again)
        if (!shown_ || (res_ && !(res_->built && !res_->req.preset.walls)) || busy_) return;
        if (want_voids) want_voids(false);       // the same one again, which could not be shown: tried again
        if (tables) tables()->again();
        groups_.clear();
        request();
    });
    row->addWidget(preset_, 1);
    missing_ = new MissingPresets("view3d", [this] { return missing_shown ? missing_shown() : MissingPresets::Shown{}; },
                                  [this] { return missing_queue ? missing_queue() : MissingPresets::Queue{}; });
    row->addWidget(missing_);
    v->addLayout(row);
    smoothing_box_ = new QWidget;
    auto* sr = new QHBoxLayout(smoothing_box_);
    sr->setContentsMargins(0, 0, 0, 0);
    sr->addWidget(new QLabel("Smoothing"));
    smoothing_ = new QDoubleSpinBox;
    smoothing_->setDecimals(1);
    smoothing_->setSingleStep(0.5);
    smoothing_->setRange(0.1, 100);
    smoothing_->setSuffix(" Mpc");
    smoothing_->setKeyboardTracking(false);
    connect(smoothing_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double mpc) {
        smooth_of_[ps::smoothing_name(preset())] = mpc;
        if (const auto* p = ps::find(preset()); p && *p->table) smooth_later_->start();
        else request();
    });
    smooth_later_ = new QTimer(this);
    smooth_later_->setSingleShot(true);
    smooth_later_->setInterval(600);
    connect(smooth_later_, &QTimer::timeout, this, [this] { request(); });
    sr->addWidget(smoothing_);
    sr->addStretch(1);
    smoothing_box_->setVisible(false);
    v->addWidget(smoothing_box_);
    cluster_box_ = new QWidget;
    auto* cr = new QHBoxLayout(cluster_box_);
    cr->setContentsMargins(0, 0, 0, 0);
    cr->addWidget(new QLabel("Cluster"));
    cluster_ = new QComboBox;
    cluster_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    cluster_->setMinimumContentsLength(18);
    connect(cluster_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int j) {
        cluster_n_ = std::max(j, 0);
        request();
    });
    cr->addWidget(cluster_, 1);
    cluster_box_->setVisible(false);
    v->addWidget(cluster_box_);
    later_box_ = new QWidget;
    auto* lr = new QHBoxLayout(later_box_);
    lr->setContentsMargins(0, 0, 0, 0);
    lr->addWidget(new QLabel("Later"));
    later_ = new QComboBox;
    connect(later_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int j) {
        later_of_ = j == 0 ? "" : ss(later_->currentData().toString());
        request();
    });
    lr->addWidget(later_);
    lr->addStretch(1);
    later_box_->setVisible(false);
    v->addWidget(later_box_);
    row = new WrapRow;                    // (the perspective tick below: one row held the column wide)
    row->addWidget(persp_);
    v->addLayout(row);

    row = new WrapRow;
    planes_box_ = new QWidget;
    auto* pr = new QHBoxLayout(planes_box_);
    pr->setContentsMargins(0, 0, 0, 0);
    pr->addWidget(new QLabel("Normal to"));
    for (int a = 0; a < 3; a++) {
        axes_[size_t(a)] = new QCheckBox(kAxes[a]);
        axes_[size_t(a)]->setChecked(true);
        connect(axes_[size_t(a)], &QCheckBox::toggled, this, [this] { request(); });
        pr->addWidget(axes_[size_t(a)]);
    }
    plane_opacity_ = new QSpinBox;
    plane_opacity_->setRange(10, 100);
    plane_opacity_->setSingleStep(10);
    plane_opacity_->setValue(90);
    plane_opacity_->setSuffix("%");
    connect(plane_opacity_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int val) {
        v3_->plane_opacity = val / 100.0;
        v3_->update();
    });
    pr->addWidget(new QLabel("Opacity"));
    pr->addWidget(plane_opacity_);
    row->addWidget(planes_box_);
    detail_label_ = new QLabel("Detail");
    row->addWidget(detail_label_);
    row->join();
    detail_ = new QComboBox;
    for (int d : vol::kDetails) detail_->addItem(QString::number(d) + QString::fromUtf8("³"), d);
    detail_->setCurrentIndex(detail_->findData(vol::kDefaultDetail));
    connect(detail_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { request(); });
    row->addWidget(detail_);
    v->addLayout(row);

    volume_box_ = new QWidget;
    auto* vb = new QVBoxLayout(volume_box_);
    vb->setContentsMargins(0, 0, 0, 0);
    lo_ = new QSlider(Qt::Horizontal), hi_ = new QSlider(Qt::Horizontal);
    lo_box_ = new QLineEdit, hi_box_ = new QLineEdit;
    auto *from = new QLabel("Range from"), *to = new QLabel("to");
    to->setMinimumWidth(from->sizeHint().width());
    to->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    for (const bool top : {false, true}) {
        QSlider* s = top ? hi_ : lo_;
        QLineEdit* box = top ? hi_box_ : lo_box_;
        s->setRange(0, 1000);
        s->setValue(top ? 1000 : 0);
        s->setToolTip(kRangeTip);
        box->setFixedWidth(QFontMetrics(box->font()).horizontalAdvance("-0.00000e+00") + 14);
        connect(s, &QSlider::valueChanged, this, [this, s] { tf_moved(s); });
        connect(box, &QLineEdit::editingFinished, this, [this] { range_typed(); });
        row = new WrapRow;
        row->addWidget(top ? to : from);
        row->join();
        row->addWidget(s, 1);
        row->join();
        row->addWidget(box);
        vb->addLayout(row);
    }
    row = new WrapRow;
    row->addWidget(new QLabel("Opacity"));
    row->join();
    opacity_ = new QSlider(Qt::Horizontal);
    opacity_->setRange(0, 100);
    opacity_->setValue(opacity_position(vol::kDefaultOpacity));
    opacity_->setToolTip(kOpacityTip);
    connect(opacity_, &QSlider::valueChanged, this, [this] {
        apply_tf();
    });
    opacity_text_ = new QLabel;
    opacity_text_->setMinimumWidth(QFontMetrics(opacity_text_->font()).horizontalAdvance("100%") + 4);
    row->addWidget(opacity_, 1);
    row->join();
    row->addWidget(opacity_text_);
    shade_ = new QCheckBox("Shading");
    connect(shade_, &QCheckBox::toggled, this, [this] { apply_tf(); });
    row->addWidget(shade_);
    default_ = new QPushButton("Reset range");
    default_->setToolTip(kResetTip);
    connect(default_, &QPushButton::clicked, this, [this] { tf_default(); });
    row->addWidget(default_);
    vb->addLayout(row);
    seen_ = new QLabel;
    seen_->setWordWrap(true);
    seen_->setStyleSheet("color: gray;");
    seen_->setVisible(false);
    vb->addWidget(seen_);
    v->addWidget(volume_box_);

    row = new WrapRow;
    row->addWidget(new QLabel("Void"));
    row->join();
    void_ = new QComboBox;
    void_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    void_->setMinimumContentsLength(18);
    void_->setModel(new VoidMenu(void_));
    void_->installEventFilter(this);
    if (auto* v = qobject_cast<QListView*>(void_->view())) v->setUniformItemSizes(true);
    connect(void_, qOverload<int>(&QComboBox::activated), this, [this](int j) {
        const QVariant d = void_->itemData(j);
        if (d.isValid()) select(d.toLongLong());
    });
    row->addWidget(void_, 1);
    close_btn_ = new QPushButton("Close up");
    connect(close_btn_, &QPushButton::clicked, this, [this] {
        const QVariant d = void_->currentData();
        close_up(d.isValid() ? std::optional<int64_t>(d.toLongLong()) : std::nullopt);
    });
    back_ = new QPushButton("Whole box");
    connect(back_, &QPushButton::clicked, this, [this] { whole_box(); });
    row->addWidget(close_btn_);
    row->addWidget(back_);
    v->addLayout(row);
    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setVisible(false);
    v->addWidget(state_);
    gpu_ = new QLabel("Drawn by the processor: the GPU could not");
    gpu_->setWordWrap(true);
    gpu_->setStyleSheet("color: gray;");
    gpu_->setVisible(false);
    v->addWidget(gpu_);
    ahead_ = new QTimer(this);
    ahead_->setSingleShot(true);
    ahead_->setInterval(1000);
    connect(ahead_, &QTimer::timeout, this, [this] {
        if (shown_ && !busy_ && res_) look_ahead();
    });
    ticker_ = new QTimer(this);
    ticker_->setInterval(200);
    connect(ticker_, &QTimer::timeout, this, [this] {
        if (!busy_ || !progress_) {
            ticker_->stop();
            return;
        }
        QuietWork::app().touched();              // (nothing ahead beside what was asked for)
        const int64_t total = progress_->total, done = progress_->done;
        const std::string stage = progress_->get_stage();
        const bool made = inflight_ && !inflight_->preset.id.empty() && !stage.empty() && stage != "averaging" && stage != "colouring";
        if (stage != "colouring" && !made && total <= 0) return;
        const std::string pct = total > 0 ? fmt("%.0f%%", 100.0 * double(done) / double(total)) : "";
        const std::string text = made ? sentence(stage) + (pct.empty() ? "…" : ": " + pct)       // (a preset's own steps)
                                 : stage == "colouring" ? "Colouring the volume…"
                                 : stage == "computing" ? "Computing the field: " + pct : "Reading the grid: " + pct;
        if (v3_->volume()) {
            say(text);
        } else {                              // (nothing drawn yet: said in the picture's place)
            v3_->message = qs(text);
            v3_->update();
        }
    });
}

// the line under the controls: only what is wrong or reduced, and a new volume's progress while the one before is shown
void View3DPanel::say(std::string t) {
    t = sentence(t);
    state_->setText(qs(t));
    state_->setVisible(!t.empty());
}

std::string View3DPanel::applicable(const ex::OutputSet* o) {
    if (!o) return "no output shown";
    if (o->dim != 3) return "needs a 3D output";
    return "";
}

bool View3DPanel::volume_style() const { return style_->currentData().toString() == "volume"; }

const char* View3DPanel::tip() { return kViewTip; }

void View3DPanel::buttons() {
    close_btn_->setEnabled(shown_ && void_->currentData().isValid());
    back_->setEnabled(shown_ && (close_.has_value() || finds()));
    reset_->setEnabled(shown_);
    if (const bool on = ranged(); lo_box_->isEnabled() != on) {
        for (QWidget* w : std::initializer_list<QWidget*>{lo_, hi_, lo_box_, hi_box_, default_}) w->setEnabled(on);
        for (QSlider* s : {lo_, hi_}) s->setToolTip(on ? kRangeTip : kNoRange);
        default_->setToolTip(on ? kResetTip : kNoRange);
        range_texts(true);
    }
    seen_->setVisible(ranged());
    const bool gpu = VolumeGpu::built() && v3_->gpu_note().empty();
    if (shown_ && !VolumeGpu::built()) gpu_->setText("Drawn by the processor: this build has no GPU drawing");
    gpu_->setVisible(shown_ && volume_style() && !gpu);
}

void View3DPanel::sync() {
    const auto c = context ? context() : std::nullopt;
    list_presets(c ? c->out : nullptr);
    if (shown_ && !applicable(c ? c->out.get() : nullptr).empty()) {
        show(false);
        if (status) status("Back to the map: this output is not 3D");
    }
    buttons();
}

void View3DPanel::show(bool on) {
    const auto c = context ? context() : std::nullopt;
    if (on && !applicable(c ? c->out.get() : nullptr).empty()) on = false;
    if (on != shown_) {
        if (on) {
            if (opening) opening();
            shown_ = true;
            resumed_ = bool(res_);
            refit_ = true;
            view_->canvas->setVisible(false);
            v3_->setVisible(true);
            view_->readout->setText(" ");
            v3_->message = volume_style() ? "Reading the grid…" : "Reading the planes…";
            if (map_left) map_left();
            follow();
            used_ = true;
        } else {
            shown_ = false;
            if (want_voids) want_voids(false);
            forget_table();
            drop_request();
            // (the picture stays, hidden, with its volume on the GPU: 3D again is there at once. Not one that is less than
            // was asked for: tried again then)
            if (res_ && (res_->first || !res_->req.note.empty() || !res_->req.stored_why.empty())) clear();
            say("");
            v3_->setVisible(false);
            view_->canvas->setVisible(true);
            view_->readout->setText(" ");
            if (map_back) map_back();
        }
    }
    if (shown_ && list_late_) fill_list();
    buttons();
}

// nothing of the last picture any more
void View3DPanel::clear() {
    v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
    v3_->set_scene({}, v3_->lo(), v3_->hi());
    res_.reset();
    resumed_ = false;
}

int64_t View3DPanel::let_go() {
    int64_t n = v3_->gpu_bytes();
    if (!shown_) clear();
    else if (v3_->volume()) n = 0;
    if (!v3_->volume()) v3_->drop();
    return n;
}

std::optional<std::pair<Ctx3D, int>> View3DPanel::drawn() const {
    if (!shown_ || !res_ || res_->first) return std::nullopt;
    return std::pair{res_->req.c, res_->prep ? res_->req.detail : 0};
}

std::vector<std::string> View3DPanel::preset_drawn() const {
    const auto* p = shown_ && res_ && !res_->first && res_->built ? ps::find(res_->req.preset.id) : nullptr;
    if (!p) return {};
    std::string name = p->name;
    name.erase(std::remove(name.begin(), name.end(), ','), name.end());
    std::vector<std::string> out{name};
    if (res_->built->smoothing > 0) out.push_back("smooth" + fmt("%.4g", res_->built->smoothing) + "Mpc");
    if (res_->built->later) out.push_back("until-z" + save::num(*res_->built->later));
    if (const auto& c = res_->req.closed) {
        const auto vs = voids ? voids() : std::nullopt;
        out.push_back(!vs || vs->key == c->second ? "void" + std::to_string(c->first) : "close-up");
    }
    if (res_->built->cluster >= 0) out.push_back("cluster" + std::to_string(res_->built->cluster + 1));
    return out;
}

// the close-up's void is still a row of the voids shown (another smoothing's have other rows)
bool View3DPanel::closed_named() const {
    const auto vs = voids ? voids() : std::nullopt;
    return close_ && (!vs || vs->key == close_->key);
}

std::pair<view3d::V3, view3d::V3> View3DPanel::window(const ex::OutputSet& o) const {
    if (close_) return {close_->lo, close_->hi};
    const auto l = o.lo(), len = o.length();
    return {{l[0], l[1], l[2]}, {l[0] + len[0], l[1] + len[1], l[2] + len[2]}};
}

// ------------------------------------------------------------------------------------------------- the presets
std::string View3DPanel::preset() const { return ss(preset_->currentData().toString()); }

void View3DPanel::list_presets(const std::shared_ptr<const ex::OutputSet>& o) {
    const auto [chosen, roots] = o && ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    if (presets_listed_ && o == presets_of_ && chosen == presets_ics_) return;     // (a refresh makes new outputs)
    presets_listed_ = true, presets_of_ = o, presets_ics_ = chosen;
    find_run(o);
    const lamina::LastAnswers last;              // (the files beside the grids: as they were last found, a thread looks again)
    auto* model = qobject_cast<QStandardItemModel*>(preset_->model());
    std::vector<MissingPresets::Grey> grey;
    for (int j = 1; j < preset_->count(); j++) {
        const auto* p = ps::find(ss(preset_->itemData(j).toString()));
        const std::string why = why_not(p->id, o);
        preset_->setItemText(j, qs(p->name + (why.empty() ? "" : " (" + why + ")")));
        if (model && model->item(j)) model->item(j)->setEnabled(why.empty());
        if (!why.empty() && o) grey.push_back({p->name, ps::needs(p->id), [this, id = p->id, o](const auto& more) { return why_not(id, o->with(more)).empty(); }});
    }
    missing_->set(std::move(grey));
}

void View3DPanel::outputs_listed() {
    if (!presets_listed_) return;
    const size_t had = run_.size();
    presets_listed_ = false;
    missing_->forget();
    list_presets(presets_of_);
    const auto* p = ps::find(preset());
    if (shown_ && p && std::string(p->table) == "fates" && run_.size() != had) request();
}

bool View3DPanel::files_there(const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    const auto [chosen, roots] = ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    ps::look(*o, chosen, roots);
    return !last.missed();
}

void View3DPanel::files_known() {
    if (!presets_listed_) return;
    presets_listed_ = false;
    list_presets(presets_of_);
    if (shown_ && !preset().empty() && presets_of_ && why_not(preset(), presets_of_) != preset_why_) request();
}

bool View3DPanel::fits(const std::shared_ptr<const ex::OutputSet>& o) const {
    return preset().empty() || why_not(preset(), o).empty();
}

std::string View3DPanel::why_not(const std::string& id, const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    const auto [chosen, roots] = o && ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    if (std::string why = ps::why_not(id, o, chosen, roots); !why.empty()) return why;
    const auto* p = ps::find(id);
    if (std::string(p->table) != "fates") return "";
    const auto run = o == presets_of_ ? run_ : run_of(o);
    return run.size() > 1 && later_than(*run[1], *o) ? "" : "needs a later snapshot";
}

std::vector<std::shared_ptr<const ex::OutputSet>> View3DPanel::run_of(const std::shared_ptr<const ex::OutputSet>& o) const {
    return ex::needs::run_of(o, outputs ? outputs() : std::vector<std::shared_ptr<const ex::OutputSet>>{});
}

void View3DPanel::find_run(const std::shared_ptr<const ex::OutputSet>& o) {
    run_ = run_of(o);
    const QSignalBlocker b(later_);
    later_->clear();
    auto z = [](const ex::OutputSet& x) { return save::at_redshift(*x.redshift); };
    for (const auto& x : run_)
        if (later_than(*x, *o)) {
            const bool twice = std::count_if(run_.begin(), run_.end(), [&](const auto& y) { return z(*y) == z(*x); }) > 1;
            const QString number = twice && x->snap ? QString(" · snapshot %1").arg(qlonglong(*x->snap), 3, 10, QChar('0')) : QString();
            later_->addItem(qs(z(*x)) + number, qs(ex::output_moment(*x)));
        }
    later_->setCurrentIndex(std::max(0, later_of_.empty() ? 0 : later_->findData(qs(later_of_))));
}

void View3DPanel::forget_table() {
    const std::string file = std::exchange(table_asked_, "");
    if (!file.empty() && tables) tables()->forget(file);
}

bool View3DPanel::table_there(Request3D& q) {
    const auto* p = ps::find(q.preset.id);
    const double sigma = ps::table_smoothing(q.preset);
    VoidTables::Asked a;
    if (std::string(p->table) == "fates") {
        a = tables()->fates(run_, sigma, ex::tables::kCells);
        q.preset.later = 1 + std::max(0, later_->currentIndex());        // (the latest first, in the menu as in the table)
    } else {
        a = tables()->tree(q.c.out, sigma, ex::tables::kCells);
    }
    if (const std::string before = std::exchange(table_asked_, a.coming ? a.file : ""); !before.empty() && before != a.file) tables()->forget(before);
    q.preset.table = a.file;
    if (a.ready()) return true;
    drop_request();
    say_nothing(a.coming ? a.why + "…" : std::string(p->name) + ": " + a.why, q);
    return false;
}

const ps::Inside* View3DPanel::group_there(const std::string& table, const std::shared_ptr<const ex::OutputSet>& o,
                                           const std::shared_ptr<const ex::VoidCatalogue>& cat, int64_t row) {
    const std::string key = group_key(table, *cat, row);
    if (const auto it = groups_.find(key); it != groups_.end()) return &it->second;
    if (!finding_.empty()) return nullptr;       // (at its end the request comes again)
    finding_ = key;
    finder_ = std::thread([this, key, table, o, cat, row] {
        ps::Inside f;
        try {
            f = ps::inside(table, *o, *cat, row);
        } catch (const std::exception&) {        // (the picture is asked for all the same, and says why)
        }
        QMetaObject::invokeMethod(this, [this, key, table, cat, f] {
            finder_.join();                      // (at its end)
            finding_.clear();
            if (groups_.size() > 64) groups_.clear();
            groups_[key] = f;
            if (f.row >= 0) groups_[group_key(table, *cat, f.row)] = f;
            if (const auto* p = ps::find(preset()); p && std::string(p->table) == "tree" && shown_) request();
        }, Qt::QueuedConnection);
    });
    return nullptr;
}

// the preset's picture is still there, the sliders are the map's field's again
bool View3DPanel::left_behind() const { return shown_ && res_ && res_->built && !own_; }

bool View3DPanel::ranged() const { return shown_ && tf_ && res_ && res_->prep && !left_behind(); }

void View3DPanel::own_look(bool keep) {
    if (keep == own_.has_value()) return;
    if (keep) {
        own_ = Look{opacity_->value(), shade_->isChecked(), tf_, tf_first_, tf_ends_};
        return;
    }
    const QSignalBlocker a(opacity_), b(shade_);
    opacity_->setValue(own_->opacity);
    shade_->setChecked(own_->shade);
    tf_ = own_->tf, tf_first_ = own_->first, tf_ends_ = own_->ends;
    own_.reset();
    if (!shown_) apply_tf();
}

bool View3DPanel::finds() const {
    const auto* p = ps::find(preset());
    return p && p->finds;
}

void View3DPanel::leave_preset() {
    if (preset().empty()) return;
    refit_ = refit_ || finds();
    {
        const QSignalBlocker b(preset_);
        preset_->setCurrentIndex(0);
    }
    preset_was_.clear(), chose_.reset();         // (its close-up stays, and so does its void)
    own_look(false);
    smoothing_box_->setVisible(false), cluster_box_->setVisible(false);
    later_box_->setVisible(false);
    forget_table();
    if (want_voids) want_voids(false);
    if (restyled) restyled();
}

void View3DPanel::preset_changed() {
    const auto *p = ps::find(preset()), *was = ps::find(preset_was_);
    preset_was_ = preset();
    changed_to_ = preset_->currentIndex();
    heavy_asked_.first.clear();
    own_look(p != nullptr);
    if (!p) smoothing_box_->setVisible(false);
    later_box_->setVisible(false);
    smooth_later_->stop();
    forget_table();
    if (tables) tables()->again();               // (one refused or failed: a preset chosen tries again)
    std::erase_if(groups_, [](const auto& g) { return g.second.row < 0; });
    if (was && was->close_up && close_) {        // back from its close-up
        close_.reset();
        index_ = box_index_;
        refit_ = true;
    }
    if (was && was->finds) refit_ = true;
    if (const auto row = p ? std::nullopt : std::exchange(chose_, std::nullopt); row && unpick_void) unpick_void(*row);
    if (p && !volume_style()) {
        const QSignalBlocker b(style_);
        style_->setCurrentIndex(style_->findData("volume"));
        style_changed();
    }
    if (p && !shown_) {
        show(true);
        return;
    }
    if (want_voids) want_voids(shown_ && p && p->voids);
    if (restyled) restyled();
    request();
}

ps::Request View3DPanel::preset_request(const std::shared_ptr<const ex::OutputSet>& o) const {
    const lamina::LastAnswers last;
    ps::Request r;
    r.id = preset();
    r.out = o;
    std::tie(r.lo, r.hi) = window(*o);
    r.cluster = cluster_n_;
    if (ics) std::tie(r.ics, r.ic_roots) = ics(*o);
    if (const auto it = smooth_of_.find(ps::smoothing_name(r.id)); it != smooth_of_.end()) r.smoothing = it->second;
    if (const auto* p = ps::find(r.id); p && p->voids)
        if (const auto vs = voids ? voids() : std::nullopt) {
            r.voids = vs->cat;
            if (close_ && close_->key == vs->key) r.row = close_->row;      // (a row of that catalogue)
        }
    if (r.smoothing > 0)
        if (const auto range = ps::smoothing_of(r)) r.smoothing = std::max(r.smoothing, range->least);
    return r;
}

void View3DPanel::follow() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out) return;
    list_presets(c->out);
    if (!out_ || out_->root != c->out->root || out_->n != c->out->n) {
        out_ = c->out;
        v3_->unit = out_->box ? "Mpc" : "cells";
        close_.reset();
        index_ = {c->out->n / 2, c->out->n / 2, c->out->n / 2};
        refit_ = true;
        if (restyled) restyled();
    }
    out_ = c->out;                               // (read again by a refresh: with the grids it has now)
    if (!close_) index_[size_t(c->axis)] = c->index;
    request();
}

std::pair<std::string, std::string> View3DPanel::derivative_for(const Ctx3D& c) {
    // (decided once for the field shown: a change of colours or a turn asks nothing again)
    for (const Request3D* q : {waiting_.get(), busy_ ? inflight_.get() : nullptr, res_ ? &res_->req : nullptr})
        if (q && q->style == "volume" && q->c.out == c.out && q->c.field == c.field && q->c.component == c.component &&
            q->asked == c.gradient)
            return {q->c.gradient, q->stored_why};
    const ex::OutputSet& o = *c.out;
    if (!vol::computed_field(o, c.field, c.gradient)) return {c.gradient, ""};
    std::string why = vol::computed_why_not(o, c.field, c.component, c.gradient);
    const double need = vol::computed_bytes(o, c.field);
    if (why.empty() && !vol::computed_kept(o, c.field, c.component) &&
        need > available_memory_bytes() + vol::computed_freed() - memory_budget::kHeadroom &&
        !heavy_ok(owner_, "3D volume", need / gb::kMemory, nullptr))
        why = "not computed beside the run";
    if (why.empty()) return {c.gradient, ""};
    return {o.has(c.field) ? "stored" : "", why};
}

std::pair<int, std::string> View3DPanel::detail_for(const ex::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi) {
    const int want = detail_->currentData().toInt();
    for (const Request3D* q : {waiting_.get(), busy_ ? inflight_.get() : nullptr, res_ ? &res_->req : nullptr})
        if (q && q->style == "volume" && q->want == want && q->c.out.get() == &o && q->lo == lo && q->hi == hi)
            return {q->detail, q->note};
    const double need = vol::need_bytes(vol::window_shape(o, lo, hi, want)) + double(v3_->gpu_bytes());
    if (need <= 1e9) return {want, ""};
    auto fitting = [&](double room) {
        int best = vol::kDetails[0];
        for (int d : vol::kDetails)
            if (d < want && vol::need_bytes(vol::window_shape(o, lo, hi, d)) <= room) best = std::max(best, d);
        return best;
    };
    const double free = available_memory_bytes();
    const double held = res_ && res_->prep ? double(res_->prep->bytes()) : 0.0;
    auto instead = [&](int d, const char* why) {
        return std::pair{d, std::to_string(d) + "³ instead of " + std::to_string(want) + "³" + why};
    };
    if (free > 0 && need > free - 2e9 + held) return instead(fitting(free - 2e9 + held), ": memory is short");
    if (!heavy_ok(owner_, "3D volume", need / gb::kMemory, nullptr)) return instead(fitting(1e9), " beside the run");
    return {want, ""};
}

// the Planes style switched to by the view itself, the reason said beside the planes (a 1024³ divergence showed nothing
// but a message before)
void View3DPanel::planes_only(const Ctx3D& c, const std::string& why) {
    style_->blockSignals(true);
    style_->setCurrentIndex(style_->findData("planes"));
    style_->blockSignals(false);
    style_changed();
    style_note_ = "planes only: " + why;
    style_note_field_ = c.field;
}

// the request under way is no longer wanted
void View3DPanel::drop_request() {
    if (progress_) progress_->cancel = true;
    ++serial_;
    busy_ = false;
    waiting_.reset();
    ticker_->stop();
}

// nothing to show: said in the view's place, under the preset's name
void View3DPanel::say_nothing(const std::string& why, const Request3D& q) {
    clear();
    v3_->message = qs(sentence(why));
    cluster_box_->setVisible(false);
    say("");
    if (const auto* p = ps::find(q.preset.id.empty() ? preset() : q.preset.id); p && q.c.out) {
        Ctx3D c = q.c;
        c.label = p->name, c.component.clear();
        title(c, "");
        view_->colorbar->clear();
        view_->colorbar->setToolTip(QString());
    }
    buttons();
    v3_->update();
}

// why there are no voids yet, in the words of the 3D view: there is no tick here
std::string View3DPanel::void_words() const {
    const std::string t = void_state ? void_state() : "";
    return t.empty() ? "finding the voids…" : preset_words(t);
}

void View3DPanel::request() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out || c->field.empty()) return;
    if (close_ && finds()) close_.reset(), index_ = box_index_;
    const lamina::LastAnswers last;              // (of a preset's files beside the grids)
    auto q = std::make_shared<Request3D>();
    q->c = *c;
    q->style = volume_style() ? "volume" : "planes";
    std::tie(q->lo, q->hi) = window(*c->out);
    if (close_) q->closed = {close_->row, close_->key};
    q->index = index_;
    for (int a = 0; a < 3; a++) q->shown[size_t(a)] = axes_[size_t(a)]->isChecked();
    q->first_levels = preview_levels, q->first_from = double(preview_from);
    // what is there from before the map was shown stays only if it is what is asked for now
    const bool back = std::exchange(resumed_, false) && res_;
    auto kept = [&] { return res_ && !res_->first && res_->req.vkey == q->vkey && res_->req.style == q->style; };
    auto gone = [&] {
        if (back) clear();
    };
    const auto* p = ps::find(preset());
    if (!p || !p->finds) cluster_box_->setVisible(false);
    auto cannot = [&](const std::string& why) {
        drop_request();
        say_nothing(why, *q);
    };
    if (p) {
        q->preset = preset_request(c->out);
        list_presets(c->out);                    // (the run's other outputs are known by it)
        if ((p->skeleton || p->finds || p->close_up || q->preset.id == "halos") && !files_there(c->out)) {      // (files_known asks again)
            preset_why_ = "…";
            if (files_wanted) files_wanted();
            cannot("looking for the preset's files…");
            return;
        }
        const std::string why_not = preset_why_ = this->why_not(p->id, c->out);
        later_box_->setVisible(why_not.empty() && std::string(p->table) == "fates");
        const auto range = why_not.empty() ? ps::smoothing_of(q->preset) : std::nullopt;
        smoothing_box_->setVisible(range.has_value());
        if (range) {
            const QSignalBlocker b(smoothing_);
            smoothing_->setMinimum(range->least);
            smoothing_->setValue(q->preset.smoothing > 0 ? q->preset.smoothing : range->value);
        }
        if (!why_not.empty()) {
            cannot(std::string(p->name) + ": " + why_not);
            return;
        }
        if (want_voids) want_voids(p->voids);
        if (p->voids && !q->preset.voids) q->preset = preset_request(c->out);        // (kept: there at once)
        if (p->voids && !q->preset.voids) {
            cannot(void_words());
            return;                              // voids_changed asks again
        }
        if (*p->table && !table_there(*q)) return;       // voids_changed asks again
        const bool inside = std::string(p->table) == "tree";
        if (p->close_up) {                       // the void closed up on, else the one inspected, else the largest
            const auto vs = voids();
            std::optional<int64_t> row;
            if (close_ && close_->key == vs->key) {
                if (!close_->one) row = close_->row;         // (in the preset's own window)
            } else {
                if (close_) index_ = box_index_, close_.reset();     // (of another catalogue)
                row = vs->picked;
                if (!row && inside) {            // (the one with the most voids inside)
                    const auto* g = group_there(q->preset.table, c->out, vs->cat, -1);
                    if (!g) {
                        cannot("finding the voids inside…");
                        return;                  // group_there asks again
                    }
                    if (g->row >= 0) row = g->row;
                }
                if (!row)
                    if (const auto top = ps::largest_voids(*vs->cat, 1); !top.empty()) row = top[0];
                if (!row) {
                    cannot("no voids here");
                    return;
                }
            }
            if (inside) {                        // its window is that of the voids inside it
                const auto at = row ? row : std::optional<int64_t>(close_->row);
                if (!group_there(q->preset.table, c->out, vs->cat, *at)) {
                    cannot("finding the voids inside…");
                    return;
                }
                if (close_ && close_->of != window_of(*at)) row = at;
            }
            if (row) {
                resumed_ = back;
                if (!vs->picked) chose_ = row;
                if (!close_up(row)) cannot("no voids here");         // (else it has asked again, with its window)
                return;
            }
        }
        q->want = detail_->currentData().toInt();
        std::tie(q->detail, q->note) = detail_for(*c->out, q->lo, q->hi);
        q->preset.detail = q->detail;
        q->c.label = p->name, q->c.component.clear(), q->c.cmap.clear(), q->c.gradient = "stored";
        q->c.symmetric = q->c.contours = false, q->c.log = true;
        auto there = [&] {                       // shown, on its way, or kept
            q->vkey = ps::key_of(q->preset);
            if (kept()) {
                if (busy_) drop_request();
                if (back || !tf_ || tf_->of != "preset|" + q->preset.id) volume_shown();     // (back before the map's field was there)
                else apply_tf();
                return true;
            }
            if (under_way(q->vkey)) return true;
            const auto b = ps::kept(q->preset);
            if (b) gone(), serve_now(preset_result(*q, b));
            return bool(b);
        };
        if (there()) return;
        if (const double need = ps::need_bytes(q->preset); need > 0) {
            // (asked once for each choice of a preset; a No ends with the run)
            const std::string of = ps::smoothing_name(p->id) + "|" + c->out->root + "|" + fmt("%g", q->preset.smoothing);
            if (heavy_asked_.first != of || (!heavy_asked_.second && machine::dtfe_processes().runs.empty())) {
                const bool yes = heavy_ok(owner_, "Caustic skeleton", need / gb::kMemory, nullptr);
                heavy_asked_ = {of, yes};
            }
            if (!heavy_asked_.second && !p->close_up) {
                cannot(std::string(p->name) + ": not made beside the run");
                return;
            }
            q->preset.walls = heavy_asked_.second;
            if (!q->preset.walls && there()) return;
        }
    } else if (q->style == "volume") {
        smoothing_box_->setVisible(false);
        const auto [gradient, why] = derivative_for(*c);
        if (gradient.empty()) {          // the planes show it: switched to by itself, the reason said beside them
            planes_only(*c, why);
            return;
        }
        q->asked = c->gradient, q->stored_why = why;
        const std::string family = c->out->gradient_family(c->field, gradient);
        if (gradient != c->gradient) q->c.gradient = gradient, q->c.label = c->out->field_label(c->field, family);
        q->want = detail_->currentData().toInt();
        std::tie(q->detail, q->note) = detail_for(*c->out, q->lo, q->hi);
        std::ostringstream k;
        k << c->out->root << "|" << c->field << "|" << family << "|" << c->component << "|" << c->log << "|" << q->lo[0] << "," << q->lo[1]
          << "," << q->lo[2] << "|" << q->hi[0] << "," << q->hi[1] << "," << q->hi[2] << "|" << q->detail << "|";
        const std::string view = k.str();
        for (const auto& f : ex::source_files(*c->out, c->field, gradient))
            k << ex::file_identity(f).value_or(f + ": gone") << "|";
        q->vkey = k.str();
        if (tf_ && !ranges_.count(tf_->of) && res_ && res_->req.vkey != q->vkey && res_->req.vkey.rfind(view, 0) == 0)
            tf_.reset();                 // the files are others now: their own range, unless one was set by hand
        if (kept()) {                    // the volume shown: recoloured only
            take_colours(res_->req.c, *c);
            res_->req.note = q->note;
            res_->req.asked = q->asked, res_->req.stored_why = why;
            if (busy_) drop_request();
            if (back) volume_shown();
            else apply_tf();
            return;
        }
        if (under_way(q->vkey)) {
            if (res_ && res_->first && res_->req.vkey == q->vkey) take_colours(res_->req.c, *c), apply_tf();
            return;
        }
        if (const auto p = kept_volume(*q)) {
            gone();
            serve_now(volume_result(*q, p));
            return;
        }
    } else {
        std::ostringstream k;
        k.precision(17);
        k << "planes|" << c->out->root << "|" << c->field << "|" << c->out->gradient_family(c->field, c->gradient) << "|" << c->component << "|"
          << c->smooth_mpc << "|" << c->smooth3d;
        for (const auto& e : {q->lo, q->hi})
            for (const double v : e) k << "|" << v;
        for (const auto& f : ex::source_files(*c->out, c->field, c->gradient)) k << "|" << ex::file_identity(f).value_or(f + ": gone");
        q->values_key = k.str();
        for (size_t a = 0; a < 3; a++) k << "|" << (q->shown[a] ? std::to_string(q->index[a]) : "-");
        k << "|" << c->cmap << "|" << c->log << "|" << c->symmetric << "|" << c->clip << "|" << c->contours << "|" << c->contour_detail << "|" << c->label;
        if (c->fixed) k << "|" << c->fixed->first << "," << c->fixed->second;
        q->vkey = k.str();
        if (kept()) {                            // as they are drawn already
            if (busy_) drop_request();
            planes_shown();
            return;
        }
        if (res_ && !res_->prep) q->had = res_->raw;
    }
    gone();
    if (!res_ && q->style == "volume") {         // (no picture yet: the name of what is being made)
        title(q->c, "");
        view_->colorbar->clear();
        view_->colorbar->setToolTip(QString());
    }
    // one worker at a time: the one under way is told to stop, and this starts when it has (waiting for it here would
    // hold the window)
    if (running_) {
        progress_->cancel = true;
        ++serial_;
        busy_ = true;
        waiting_ = q;
        return;
    }
    start(q);
}

// the colours and contours of the map's field as they are chosen now
void View3DPanel::take_colours(Ctx3D& to, const Ctx3D& now) {
    to.cmap = now.cmap, to.contours = now.contours, to.contour_detail = now.contour_detail, to.scalar_dataset = now.scalar_dataset;
}

// the volume of this key is being made, or is next
bool View3DPanel::under_way(const std::string& vkey) const {
    const Request3D* q = waiting_ ? waiting_.get() : inflight_.get();
    return busy_ && q && q->style == "volume" && q->vkey == vkey;
}

void View3DPanel::start(std::shared_ptr<Request3D> q) {
    QuietWork::app().touched();
    const uint64_t serial = ++serial_;
    auto prog = std::make_shared<vol::Progress>();
    progress_ = prog;
    inflight_ = q;
    busy_ = true;
    if (q->style == "volume") ticker_->start();
    running_ = true;
    worker_ = std::thread([this, q, prog, serial] {
        const lamina::CancelScope scope(&prog->cancel);
        std::shared_ptr<Result3D> r;
        std::string why;
        bool cancelled = false;
        auto first = [&](std::shared_ptr<Result3D> f) {
            f->first = true;
            QMetaObject::invokeMethod(this, [this, serial, f] { served(serial, f); }, Qt::QueuedConnection);
        };
        try {
            if (!q->preset.id.empty()) {
                r = preset_result(*q, ps::build(q->preset, prog.get(), [&](std::shared_ptr<const ps::Built> b) { first(preset_result(*q, b)); }));
            } else if (q->style == "volume") {
                auto p = kept_volume(*q);
                if (!p) {
                    try {
                        if (const auto f = first_volume(*q, prog.get())) first(volume_result(*q, f));
                    } catch (const vol::Cancelled&) {
                        throw;
                    } catch (const std::exception&) {        // (a copy that cannot be read: the volume itself says why)
                    }
                    prog->set_stage("");
                    const auto avg = vol::average_window(q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, prog.get(),
                                                         q->c.gradient);
                    prog->set_stage("colouring");
                    p = vol::prepare(avg, q->c.log, prog.get(), fitted(*q));
                }
                r = volume_result(*q, p);
            } else {
                r = read_planes(*q);
            }
        } catch (const lamina::Cancelled&) {
            cancelled = true;
        } catch (const vol::Cancelled&) {
            cancelled = true;
        } catch (const std::exception& e) {
            why = e.what();
        }
        if (prog->cancel) cancelled = true;
        QMetaObject::invokeMethod(this, [this, serial, r, why, cancelled] {
            running_ = false;
            worker_.join();                      // (at its end)
            if (auto next = std::exchange(waiting_, nullptr)) {
                start(next);
                return;
            }
            if (r && why.empty() && !cancelled) served(serial, r);
            else failed(serial, why, cancelled);
        }, Qt::QueuedConnection);
    });
}

void View3DPanel::failed(uint64_t serial, const std::string& why, bool cancelled) {
    if (serial != serial_) return;
    busy_ = false;
    ticker_->stop();
    if (cancelled || !shown_) return;
    const bool volume = inflight_ && inflight_->style == "volume";
    const auto* p = inflight_ ? ps::find(inflight_->preset.id) : nullptr;
    if (p) {
        say_nothing(std::string(p->name) + ": " + why, *inflight_);
        if (p->finds && cluster_of_ == inflight_->c.out->root) cluster_box_->setVisible(true);       // (another can be chosen)
        else cluster_n_ = 0;
        return;
    }
    v3_->message = qs("Could not read the " + std::string(volume ? "volume" : "planes") + ": " + why);
    if (volume) {
        clear();
    } else {
        v3_->set_scene({}, v3_->lo(), v3_->hi());
    }
    say("");
}

namespace {
// a volume of the same field or preset, output and window
bool same_view(const Request3D& a, const Request3D& b) {
    return a.style == b.style && a.preset.id == b.preset.id && a.c.out->root == b.c.out->root && a.lo == b.lo && a.hi == b.hi &&
           (!a.preset.id.empty() || (a.c.field == b.c.field && a.c.component == b.c.component && a.c.gradient == b.c.gradient && a.c.log == b.c.log));
}
}  // namespace

// at hand: shown in place of what is being made
void View3DPanel::serve_now(std::shared_ptr<Result3D> r) {
    drop_request();
    served(serial_, std::move(r));
}

// (a first look: what was asked for is still being made)
void View3DPanel::served(uint64_t serial, std::shared_ptr<Result3D> r) {
    if (serial != serial_) return;
    if (!r->first) {
        busy_ = false;
        ticker_->stop();
    }
    const auto c = context ? context() : std::nullopt;
    if (!shown_ || !c || !c->out || c->out->root != r->req.c.out->root || r->req.style != (volume_style() ? "volume" : "planes") ||
        r->req.preset.id != preset() || (r->req.preset.id.empty() && r->req.c.field != c->field))
        return;
    if (r->first && res_ && !res_->first && same_view(res_->req, r->req)) return;      // (at another detail or smoothing: it stays)
    // (the colours chosen meanwhile)
    if (r->req.style == "volume" && r->req.preset.id.empty()) take_colours(r->req.c, *c);
    res_ = r;
    if (r->req.style == "volume") volume_shown();
    else planes_shown();
}

void View3DPanel::planes_shown() {
    const auto& r = *res_;
    v3_->set_scene(r.planes, r.lo, r.hi);
    v3_->plane_opacity = plane_opacity_->value() / 100.0;
    if (refit_) {
        refit_ = false;
        v3_->fit();
    }
    const auto& q = r.req;
    const ex::OutputSet& o = *q.c.out;
    const std::string bar = ex::colourbar_label(q.c.label, q.c.field, q.c.component, q.c.log);
    std::vector<std::pair<double, QColor>> marks;
    if (r.marks_of)
        for (size_t k = 0; k < r.marks_of->size() && k < r.mark_rgb.size(); k++)
            marks.emplace_back((*r.marks_of)[k], QColor::fromRgbF(float(r.mark_rgb[k][0]), float(r.mark_rgb[k][1]),
                                                                  float(r.mark_rgb[k][2])));
    view_->colorbar->set(q.c.cmap, r.vrange.first, r.vrange.second, qs(screen_bar_label(bar, q.c.log)), q.c.log,
                         r.nodata, marks);
    std::string planes, note;
    int stride = 1;
    for (int a = 0; a < 3; a++)
        if (const auto& pl = r.planes[size_t(a)]) {
            planes += (planes.empty() ? "" : ", ") + std::string(kAxes[a]) + " = " + fmt("%.2f", pl->pos);
            stride = std::max(stride, pl->stride);
        }
    title(q.c, planes.empty() ? "" : planes + (o.box ? " Mpc" : " cells"));
    auto add = [&](const std::string& t) { note += (note.empty() ? "" : " · ") + t; };
    if (planes.empty()) add("no plane ticked");
    if (stride > 1) add("one cell in " + std::to_string(stride) + " drawn");
    if (!style_note_.empty() && style_note_field_ == q.c.field) add(style_note_);
    say(note);
    build_voids();
}

void View3DPanel::title(const Ctx3D& c, const std::string& planes) {
    planes_said_ = planes;
    view_->title->setText(qs(title_words(c, true, false) + (res_ && res_->first && !res_->built ? " · <i>coarse preview</i>" : "")));
}

std::string View3DPanel::title_words(const Ctx3D& c, bool html, bool output) const {
    std::string t = c.label + ex::component_suffix(c.component);
    if (html) t = "<b>" + t + "</b>";
    if (output && c.out) {                       // (as the figure grid names its panels)
        const ex::OutputSet& o = *c.out;
        const QString who = qs(o.sim.empty() ? std::filesystem::path(o.dir).filename().generic_string() : o.sim);
        t += " · " + ss(html ? who.toHtmlEscaped() : who);
        if (o.redshift) t += " · " + save::at_redshift(*o.redshift);
    }
    return t + " · 3D" + (closed_named() ? " · void " + std::to_string(close_->row) : close_ ? " · close-up" : "") +
           (res_ && res_->built && !res_->built->subject.empty() ? " · " + res_->built->subject : "") +
           (planes_said_.empty() ? "" : " · " + planes_said_);
}

std::string View3DPanel::save_title(bool html) const { return shown_ && res_ ? title_words(res_->req.c, html, true) : ""; }

void View3DPanel::volume_shown() {
    const auto& r = *res_;
    const auto& q = r.req;
    const ps::Built* b = r.built.get();
    const bool moved = b && b->cluster >= 0 && (v3_->lo() != r.lo || v3_->hi() != r.hi);
    v3_->set_shapes(b ? b->scene : nullptr);
    v3_->set_volume(r.prep, r.lo, r.hi);
    if (b && b->cluster >= 0) {                  // (its window is known only now)
        const QSignalBlocker quiet(cluster_);
        cluster_->clear();
        for (const auto& t : b->clusters) cluster_->addItem(qs(t));
        cluster_->setCurrentIndex(b->cluster);
        cluster_of_ = q.c.out->root;
        cluster_box_->setVisible(true);
        if (moved && !refit_) v3_->fly_to(r.lo, r.hi, 0);       // (far from the last one: no flight)
    }
    bool fresh = false;                          // (a range of its own: what is typed in the boxes was of another)
    const std::string of = b ? "preset|" + q.preset.id : q.c.field + "|" + q.c.out->gradient_family(q.c.field, q.c.gradient) + "|" + q.c.component + "|" + (q.c.log ? "log" : "lin") + "|" + (q.c.symmetric ? "sym" : "");
    if (!tf_ || tf_->of != of) {
        const auto kept = ranges_.find(of);
        tf_ = Tf{of, 0, 1};
        fresh = true;
        const End set = kept != ranges_.end() ? End::set : End::own;
        if (set == End::set) std::tie(tf_->lo, tf_->hi) = kept->second;
        else tf_whole();
        tf_ends_ = {set, set};
        if (b) {
            const QSignalBlocker s1(opacity_), s2(shade_);
            opacity_->setValue(opacity_position(b->look.opacity));
            shade_->setChecked(b->look.shade);
        }
    } else if (!b && tf_first_) {                // over a first look: its own ends give way to this volume's
        const Tf was = *tf_;
        const auto ends = span();
        tf_whole();
        if (tf_ends_[0] != End::own) tf_->lo = tf_ends_[0] == End::set ? was.lo : ends.first;
        if (tf_ends_[1] != End::own) tf_->hi = tf_ends_[1] == End::set ? was.hi : ends.second;
        if (!(tf_->hi > tf_->lo)) *tf_ = was;
        if (!r.first && tf_ends_ != std::array{End::own, End::own}) ranges_[of] = {tf_->lo, tf_->hi};
    }
    tf_first_ = r.first && !b && (fresh || tf_first_);       // (a range held from the volume before stays)
    sliders();
    range_texts(fresh || !(lo_box_->hasFocus() || hi_box_->hasFocus()));
    apply_tf();
    if (refit_) {
        refit_ = false;
        v3_->fit();
    }
    build_voids();
    if (!r.first) ahead_->start();
}

// The volumes that the next click is likely to ask for, made in the quiet with the same steps and kept: with the map on
// screen that of its field, so that 3D is there at once; with a volume on screen those a step of the redshift away and of
// the other fields. Only where little is read for it: from a coarse copy, a grid in memory or a small one; more for the
// map's field once 3D was used
void View3DPanel::look_ahead() {
    std::vector<QuietWork::Job> jobs;
    const bool volumes = near && volume_style() && preset().empty() && !busy_ && !close_ && !vol::volumes_capped();
    const auto all = volumes ? near() : std::vector<Ctx3D>{};
    const int detail = detail_->currentData().toInt();
    int fields = 0;
    for (const Ctx3D& c : all) {
        if (!c.out || !applicable(c.out.get()).empty() || c.field.rfind("scalar", 0) == 0) continue;       // (a scalar's unit is read with HDF5)
        const bool own = all.front().out && c.out->root == all.front().out->root;
        if (shown_ ? &c == &all.front() : &c != &all.front()) continue;
        if (shown_ && own && ++fields > kFieldsAhead) break;
        Request3D q;
        q.c = c, q.detail = detail;
        const auto l = c.out->lo(), n = c.out->length();
        for (size_t a = 0; a < 3; a++) q.lo[a] = l[a], q.hi[a] = l[a] + n[a];
        if (vol::need_bytes(vol::window_shape(*c.out, q.lo, q.hi, detail)) > kAheadBytes) continue;
        jobs.push_back({c.out->root + "|" + c.field + "|" + c.component + "|" + c.gradient + (c.log ? "|log|" : "|") + std::to_string(detail),
                        [q, most = shown_ ? own ? kAheadRead : kAheadStep : used_ ? kAheadStep : kAheadRead](const std::atomic<bool>&) {
                            if (kept_volume(q) || vol::read_bytes(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.gradient) > most)
                                return;
                            const auto avg = vol::average_window(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, nullptr, q.c.gradient);
                            vol::prepare(avg, q.c.log, nullptr, fitted(q));
                        }});
    }
    QuietWork::app().want("3d", std::move(jobs), 2);
#ifndef __APPLE__
    if (!used_ && !shown_) return;               // (Vulkan and OpenGL start on the window's own thread: only once 3D was used)
#endif
    if (!vol::volumes_capped() && volume_style()) v3_->warm(used_);
}

// ------------------------------------------------------------------------------------------- the transfer function
std::pair<double, double> View3DPanel::span() const {
    if (!res_ || !res_->prep) return {0.0, 1.0};
    const auto [a, b] = res_->prep->qrange;
    if (res_->req.c.symmetric) return {0.0, std::max({std::abs(a), std::abs(b), 1e-30})};
    if (const auto* named = ex::named_colours(res_->req.c.cmap)) return named->range();
    return {a, b};
}

void View3DPanel::sliders() {
    if (!tf_) return;
    const auto [a, b] = span();
    for (auto [sl, val] : {std::pair<QSlider*, double>{lo_, tf_->lo}, {hi_, tf_->hi}}) {
        sl->blockSignals(true);
        sl->setValue(int(std::lround(std::clamp((val - a) / (b - a), 0.0, 1.0) * sl->maximum())));
        sl->blockSignals(false);
    }
}

int View3DPanel::opacity_position(double opacity) {
    const double lo = vol::kOpacityMin, hi = vol::kOpacityMax;
    return int(std::lround(100.0 * std::log(std::clamp(opacity, lo, hi) / lo) / std::log(hi / lo)));
}

double View3DPanel::opacity_value() const {
    const double lo = vol::kOpacityMin, hi = vol::kOpacityMax;
    return lo * std::pow(hi / lo, opacity_->value() / 100.0);
}

// an end of the range in the field's own unit: a number as it was typed, any other to six digits; of a class map the first
// or the last class shown
QString View3DPanel::value_text(double s, bool top) const {
    if (const auto* named = res_ ? ex::named_colours(res_->req.c.cmap) : nullptr)
        return QString::number(std::clamp<int>(int(top ? std::ceil(s - 0.5) : std::floor(s + 0.5)), 0, int(named->names.size()) - 1));
    const double v = res_ && res_->req.c.log ? std::pow(10.0, s) : s;
    for (int digits = 6; digits <= 9; digits++)
        if (const QString t = QString::number(v, 'g', digits); std::abs(t.toDouble() - v) <= 1e-12 * std::abs(v)) return t;
    return QString::number(v, 'g', 6);
}

// what is typed in a box, on the volume's scale; none, and why, when it will not do
std::optional<double> View3DPanel::typed(const QLineEdit* box, bool top, std::string& why) const {
    bool number = false;
    const double v = box->text().trimmed().toDouble(&number);
    const Ctx3D& c = res_->req.c;
    if (const auto* named = ex::named_colours(c.cmap)) {
        const int last = int(named->names.size()) - 1;
        if (number && v == std::floor(v) && v >= 0 && v <= last) return v + (top ? 0.5 : -0.5);
        why = "Type 0 to " + std::to_string(last);
    } else if (!number || !std::isfinite(v)) {
        why = "Type a number";
    } else if (c.log && !(v > 0)) {
        why = "Type a number above 0: the scale is logarithmic";
    } else if (c.symmetric && v < 0) {
        why = "Type 0 or more: |value| is shown";
    } else {
        return c.log ? std::log10(v) : v;
    }
    return std::nullopt;
}

// a number typed in either box: taken when both will do. One beyond the values there are holds, its slider at its end
void View3DPanel::range_typed() {
    if (!ranged()) return;
    const bool new_lo = lo_box_->text() != lo_said_, new_hi = hi_box_->text() != hi_said_;
    std::string bad_lo, bad_hi;
    const std::optional<double> lo = new_lo ? typed(lo_box_, false, bad_lo) : tf_->lo;
    const std::optional<double> hi = new_hi ? typed(hi_box_, true, bad_hi) : tf_->hi;
    if (lo && hi && !(*hi > *lo)) {
        if (new_lo && !new_hi) bad_lo = "Must be below the high end";
        else bad_hi = "Must be above the low end";
    }
    for (const bool top : {false, true}) {
        const std::string& bad = top ? bad_hi : bad_lo;
        QLineEdit* box = top ? hi_box_ : lo_box_;
        box->setStyleSheet(bad.empty() ? "" : "color: #c62828");
        box->setToolTip(qs(bad));
    }
    if (!bad_lo.empty() || !bad_hi.empty()) return;
    if (new_lo || new_hi) {
        tf_->lo = *lo, tf_->hi = *hi;
        tf_kept(new_lo ? End::set : End::own, new_hi ? End::set : End::own);
        sliders();
    }
    range_texts(true);
    if (new_lo || new_hi) apply_tf();
}

void View3DPanel::range_texts(bool anew) {
    if (!anew && (lo_box_->text() != lo_said_ || hi_box_->text() != hi_said_)) return;
    const bool there = ranged();
    const auto* named = there ? ex::named_colours(res_->req.c.cmap) : nullptr;
    for (const bool top : {false, true}) {
        QLineEdit* box = top ? hi_box_ : lo_box_;
        const QString t = there ? value_text(top ? tf_->hi : tf_->lo, top) : QString();
        (top ? hi_said_ : lo_said_) = t;
        if (box->text() != t) box->setText(t);
        if (!box->styleSheet().isEmpty()) box->setStyleSheet("");
        box->setToolTip(!there ? QString(kNoRange) : named ? qs(named->names[size_t(t.toInt())])
                        : res_->built ? qs(sentence(res_->built->field)) : QString());       // (a preset's own field)
    }
}

void View3DPanel::tf_moved(QSlider* mover) {
    if (left_behind()) return;
    if (!shown_ || !tf_ || !res_ || !res_->prep) {
        apply_tf();
        return;
    }
    const auto ends = span();
    const double a = ends.first, b = ends.second;
    int lk = lo_->value(), hk = hi_->value();
    const bool beyond = mover == hi_ ? tf_->lo < a : tf_->hi > b;       // (the other end, typed: past the sliders' reach)
    const bool pushed = lk >= hk && !beyond;
    if (pushed) {                                // pushed against each other: the one not moved gives way
        if (mover == hi_) {
            hk = std::max(1, hk);
            lk = hk - 1;
        } else {
            hk = std::min(hi_->maximum(), lk + 1);
            lk = hk - 1;
        }
        for (auto [sl, k] : {std::pair<QSlider*, int>{lo_, lk}, {hi_, hk}}) {
            sl->blockSignals(true);
            sl->setValue(k);
            sl->blockSignals(false);
        }
    }
    const bool named = ex::named_colours(res_->req.c.cmap) != nullptr;
    auto value = [&](int k, QSlider* sl) {
        const double s = a + double(k) / sl->maximum() * (b - a);
        return named || k <= 0 || k >= sl->maximum() ? s : short_value(s, (b - a) / sl->maximum(), res_->req.c.log);
    };
    if (mover != hi_ || pushed) tf_->lo = value(lk, lo_);
    if (mover == hi_ || pushed) tf_->hi = value(hk, hi_);
    tf_kept(mover != hi_ || pushed ? lk <= 0 ? End::edge : End::set : End::own,
            mover == hi_ || pushed ? hk >= hi_->maximum() ? End::edge : End::set : End::own);
    range_texts(true);
    apply_tf();
}

void View3DPanel::tf_kept(End lo, End hi) {
    if (res_->built) return;                     // (a preset starts with its own)
    if (tf_first_) {                             // (kept once the volume itself is there)
        if (lo != End::own) tf_ends_[0] = lo;
        if (hi != End::own) tf_ends_[1] = hi;
        if (tf_ends_ != std::array{End::set, End::set}) return;
    }
    ranges_[tf_->of] = {tf_->lo, tf_->hi};
}

// the transfer function's range at the start: a preset's, a class map's whole range, else the volume's own
void View3DPanel::tf_whole() {
    if (const ps::Built* b = res_->built.get()) {
        tf_->lo = b->look.lo, tf_->hi = b->look.hi;
        return;
    }
    const Ctx3D& c = res_->req.c;
    if (const auto* named = ex::named_colours(c.cmap)) {
        std::tie(tf_->lo, tf_->hi) = named->range();
        return;
    }
    const auto [lo, hi] = vol::default_range(*res_->prep, c.field, c.symmetric);
    const auto ends = span();
    const double step = std::min((ends.second - ends.first) / lo_->maximum(), 0.01 * (hi - lo));
    tf_->lo = short_value(lo, step, c.log), tf_->hi = short_value(hi, step, c.log);
}

void View3DPanel::tf_default() {
    if (left_behind()) return;
    if (!shown_ || !res_ || !res_->prep || !tf_) return;
    const ps::Built* b = res_->built.get();
    tf_whole();
    tf_ends_ = {End::own, End::own};
    ranges_.erase(tf_->of);
    sliders();
    range_texts(true);
    opacity_->blockSignals(true);
    opacity_->setValue(opacity_position(b ? b->look.opacity : vol::kDefaultOpacity));
    opacity_->blockSignals(false);
    apply_tf();
}

void View3DPanel::apply_tf() {
    const double opacity = opacity_value(), pct = 100.0 * opacity;
    opacity_text_->setText(qs(pct >= 10 ? fmt("%.0f%%", pct) : fmt("%.2g%%", pct)));
    if (!shown_ || !res_ || !res_->prep || !tf_) return;
    if (own_ && !res_->built) own_ = Look{opacity_->value(), shade_->isChecked(), tf_, tf_first_, tf_ends_};   // (a preset chosen, not there yet)
    const auto& q = res_->req;
    Transfer3D t;
    t.lo = tf_->lo, t.hi = tf_->hi, t.opacity = opacity, t.cmap = q.c.cmap, t.symmetric = q.c.symmetric, t.shade = shade_->isChecked();
    const ps::Built* b = res_->built.get();
    if (b) {
        t.gamma = b->look.gamma, t.colours = b->look.colours;
        t.opacity = opacity_->value() == opacity_position(b->look.opacity) ? b->look.opacity : opacity;
    }
    v3_->set_transfer(t);
    range_texts(false);
    const double vlo = q.c.symmetric ? -tf_->hi : tf_->lo;
    std::vector<std::pair<double, QColor>> marks;
    shells(marks);
    if (b) {
        View3D::ShellKey k;
        k.head = qs(b->head);
        for (const auto& m : b->key) k.items.emplace_back(QColor(m.rgb[0], m.rgb[1], m.rgb[2]), qs(m.text));
        if (!k.items.empty()) v3_->shell_key = k;
        std::array<uint8_t, 768> lut{};
        auto fill = [&](const std::vector<std::array<uint8_t, 3>>& c) {
            for (size_t i = 0; i < 768; i++) lut[i] = c[i / 3][i % 3];
        };
        if (b->bar) {
            fill(b->bar->colours);
            view_->colorbar->set(lut, b->bar->lo, b->bar->hi, qs(screen_bar_label(b->bar->label, b->bar->log)), b->bar->log, b->bar->ticks);
        } else if (b->volume_bar) {
            fill(b->look.colours);
            const std::string label = ex::colourbar_label(q.c.out->field_label(b->field, ""), b->field, "", q.c.log);
            view_->colorbar->set(lut, tf_->lo, tf_->hi, qs(screen_bar_label(label, q.c.log)), q.c.log);
        } else {
            view_->colorbar->clear();
        }
        state_line();
        return;
    }
    const std::string bar = ex::colourbar_label(q.c.label, q.c.field, q.c.component, q.c.log) + (q.c.symmetric ? " (|value| shown)" : "");
    view_->colorbar->set(q.c.cmap, vlo, tf_->hi, qs(screen_bar_label(bar, q.c.log)), q.c.log, 0, marks);
    state_line();
}

// The Contours tick on the volume: the map's levels as lit surfaces (choice 49) on the side of the field where its
// voids lie (the density's minima; choice 51: the velocity divergence's and the potential's maxima); in a close-up
// from the void's own extreme near its centre, only the shells that close around it within the close-up, each drawn
// only within the basin of the outermost one (choice 50: the blocks joined to the centre's past it, one block more;
// a shell whose basin reaches the cube's faces runs on into the web, and the plan is made again inside it; when none
// closes, all over the close-up). The bar marks the shells within its range; the key at the top
// left names them all. A close-up's are found on a worker: those before them stay until they are there.
namespace {
struct ShellAsk {
    std::shared_ptr<const vol::Prepared> prep;
    std::string field, side, cmap;
    bool log = false;
    double lo = 0;                               // the transfer function's low end
    int detail = 0;
    std::optional<std::pair<view3d::V3, double>> close;      // a close-up's void: its centre and smallest radius
    std::string of() const {                     // ... of which volume and void
        std::string k = prep->key + "|" + std::to_string(reinterpret_cast<uintptr_t>(prep.get())) + "|" + side;
        if (close) k += "|" + fmt("%.9g", close->first[0]) + "|" + fmt("%.9g", close->first[1]) + "|" + fmt("%.9g", close->first[2]) + "|" + fmt("%.9g", close->second);
        return k;
    }
    std::string key() const { return of() + "|" + field + "|" + cmap + (log ? "|log|" : "|lin|") + fmt("%.17g", lo) + "|" + std::to_string(detail); }
};

// what a close-up's shells take, kept for the volume and the void they are of
struct ShellCache {
    std::string of;
    std::optional<double> edge;
    std::optional<vol::BlockLevels> blocks;
    std::map<double, std::shared_ptr<const vol::BasinBlocks>> basins;        // per bound (null: none)
};
}  // namespace

struct Shells3D {                                // the shells of an ask
    std::string of, key;
    std::optional<ct::ShellPlan> plan;
    std::shared_ptr<const vol::BasinBlocks> basin;           // null: all over the volume
    std::optional<double> edge;
};

namespace {
Shells3D find_shells(const ShellAsk& a, ShellCache& kept) {
    const auto& p = *a.prep;
    const bool above = a.side == "above";
    Shells3D r;
    r.of = a.of(), r.key = a.key();
    auto plan_for = [&](std::optional<double> bound = std::nullopt) {
        return ct::shell_plan(a.field, a.side, p.levels, p.counts, a.lo, a.log, a.cmap, r.edge, a.detail, bound);
    };
    if (a.close && kept.of != r.of) {
        kept = {};
        kept.edge = vol::void_edge(p, a.close->first, a.close->second, above);
        kept.of = r.of;
    }
    if (a.close) r.edge = kept.edge;
    // a close-up whose centre has no value near it: the whole cube's rule
    r.plan = plan_for();
    if (!r.edge || !r.plan) return r;
    // the shells that close around the void within the close-up: one whose basin (the cells joined to the
    // centre's past it) reaches a face of the cube is left out, and the plan made again inside it
    auto basin_at = [&](double bound) {
        const auto it = kept.basins.find(bound);
        if (it != kept.basins.end()) return it->second;
        if (!kept.blocks) kept.blocks = vol::block_levels(p, above);
        auto bb = vol::basin_blocks(p, a.close->first, bound, above, &*kept.blocks);
        auto b = bb ? std::make_shared<const vol::BasinBlocks>(std::move(*bb)) : nullptr;
        kept.basins[bound] = b;
        return b;
    };
    auto plan = r.plan;
    for (int it = 0; it < 64 && plan; it++) {
        const double bound = plan->levels.front();
        if (const auto bb = basin_at(bound); bb && !bb->open) {
            r.plan = plan, r.basin = bb;
            break;
        }
        plan = plan_for(bound);                  // (none closes: all over the close-up)
    }
    return r;
}
}  // namespace

// The worker that finds a close-up's shells: one ask at a time, the newest next
struct ShellWork3D {
    std::thread thread;
    std::atomic<bool> stop{false};
    ShellCache kept;                             // (the thread's own while it runs)
    std::optional<ShellAsk> newest;              // until it is answered
    bool waiting = false;                        // ... and not begun
    uint64_t serial = 0;
    ~ShellWork3D() {
        stop = true;
        if (thread.joinable()) thread.join();
    }
};

void View3DPanel::ask_shells() {
    auto& w = *shell_work_;
    if (w.thread.joinable() || !w.waiting) return;
    w.waiting = false;
    const uint64_t serial = ++w.serial;
    w.thread = std::thread([this, &w, serial, ask = *w.newest] {
        auto r = std::make_shared<Shells3D>();
        r->of = ask.of(), r->key = ask.key();
        try {
            const lamina::CancelScope scope(&w.stop);
            *r = find_shells(ask, w.kept);
        } catch (const std::exception&) {        // (the app quits, or no memory: no shells)
        }
        QMetaObject::invokeMethod(this, [this, serial, r] {
            auto& w = *shell_work_;
            if (serial != w.serial) return;
            w.thread.join();                     // (at its end)
            shells_found_ = r;
            if (w.newest && w.newest->key() == r->key) w.newest.reset(), w.waiting = false;
            if (w.waiting) {
                ask_shells();
                return;
            }
            apply_tf();
            if (!w.newest)
                for (const auto& f : std::exchange(with_shells_, {})) f();
        }, Qt::QueuedConnection);
    });
}

// (a test's picture: its shells waited for)
void View3DPanel::finish_shells() {
    auto& w = *shell_work_;
    if (!w.newest) return;
    if (w.thread.joinable()) w.thread.join();
    ++w.serial;                                  // (what it says at its end comes too late)
    shells_found_ = std::make_shared<Shells3D>(find_shells(*w.newest, w.kept));
    w.newest.reset(), w.waiting = false;
    apply_tf();
    for (const auto& f : std::exchange(with_shells_, {})) f();
}

void View3DPanel::shells(std::vector<std::pair<double, QColor>>& marks) {
    shells_.reset();
    shell_region_ = false;
    const auto& q = res_->req;
    const auto& prep = res_->prep;
    const auto& p = *prep;
    const std::string side = q.c.contours ? ct::shell_side(q.c.field, q.c.scalar_dataset) : "";
    std::shared_ptr<const vol::BasinBlocks> shell_basin;
    if (!side.empty()) {
        ShellAsk a{prep, q.c.field, side, q.c.cmap, q.c.log, tf_->lo, q.c.contour_detail, std::nullopt};
        if (close_) a.close = {close_->centre, close_->small};
        std::shared_ptr<const Shells3D> found;
        if (!close_) {
            ShellCache none;
            found = std::make_shared<Shells3D>(find_shells(a, none));
        } else if (shells_found_ && shells_found_->key == a.key()) {
            found = shells_found_;
        } else {
            if (auto& w = *shell_work_; !w.newest || w.newest->key() != a.key()) {
                w.newest = a, w.waiting = true;
                ask_shells();
            }
            if (shells_found_ && shells_found_->of == a.of()) found = shells_found_;
        }
        if (found) shells_ = found->plan, shell_basin = found->basin;
    }
    if (!shells_) {
        v3_->set_surfaces(nullptr);
        v3_->shell_key.reset();
        return;
    }
    const auto& sp = *shells_;
    auto surf = std::make_shared<vol::Surfaces>();
    std::ostringstream key;
    key << static_cast<const void*>(prep.get()) << "|" << side;
    for (size_t i = 0; i < sp.levels.size(); i++) {
        const auto at = vol::level_position(p.levels, sp.levels[i]);
        if (!at) continue;
        vol::Surface f;
        f.level = *at;
        for (int c = 0; c < 3; c++) f.rgb[c] = float(sp.colours[i][size_t(c)]) / 255.0f;
        f.alpha = float(sp.alpha[i]);
        surf->list.push_back(f);
        key << "|" << f.level << ":" << f.alpha;
    }
    surf->full_shape = p.shape;
    if (const auto& bb = shell_basin) {
        surf->region = bb->region;
        surf->region_nb = bb->nb;
        surf->region_f = double(bb->f);
        shell_region_ = true;
        key << "|basin " << fmt("%.9g", sp.levels.front());
    }
    surf->key = key.str();
    v3_->set_surfaces(surf);
    View3D::ShellKey sk;
    sk.head = qs(std::string("contours, ") + (sp.field == "density" ? "ρ/ρ̄" : "value") + " =");
    for (size_t i = 0; i < sp.values.size(); i++) {
        const double v = sp.values[i];
        const QColor c(sp.colours[i][0], sp.colours[i][1], sp.colours[i][2]);
        sk.items.emplace_back(c, qs(std::abs(v) >= 99.5 ? fmt("%.0f", v) : fmt("%.2g", v)));
        const double at = sp.levels[i];
        const double lo = q.c.symmetric ? -tf_->hi : tf_->lo;
        if (at >= lo && at <= tf_->hi) marks.emplace_back(at, c);
    }
    v3_->shell_key = sk;
}

std::string View3DPanel::how_much() const {
    const auto& p = *res_->prep;
    const ps::Built* b = res_->built.get();
    std::string t;
    if (res_->req.preset.id != "folds") {        // (its streams are left out where no void is)
        const double pct = 100.0 * vol::share_above(p, tf_->lo, res_->req.c.symmetric);
        t = (pct > 0 && pct < 0.01 ? "under 0.01%" : pct < 100 && pct > 99.9 ? "over 99.9%" : fmt("%.3g%%", pct)) +
            " of the volume" + (b ? " with " + b->field : "") + " above the low end";
    }
    std::array<double, 3> each{};
    for (size_t a = 0; a < 3; a++) each[a] = double(p.cells[a]) / double(std::max<int64_t>(p.shape[a], 1));
    if (*std::max_element(each.begin(), each.end()) > 1.0 + 1e-9)
        t += (t.empty() ? "each" : " · each") + std::string(" cell averages ") +
             (each[0] == each[1] && each[1] == each[2] ? fmt("%.3g³", each[0])
                                                       : fmt("%.3g", each[0]) + "×" + fmt("%.3g", each[1]) + "×" + fmt("%.3g", each[2])) +
             " grid cells";
    return sentence(t);
}

void View3DPanel::state_line() {
    buttons();
    if (!res_ || !res_->prep) return;
    if (ranged()) seen_->setText(qs(how_much()));
    const auto& q = res_->req;
    title(q.c, "");
    std::string note = q.note;
    auto add = [&](const std::string& t) { note += (note.empty() || t.empty() ? "" : " · ") + t; };
    if (res_->built) add(res_->built->note);
    if (!q.stored_why.empty()) add("no mean field: " + q.stored_why);
    say(note);
}

void View3DPanel::style_changed() {
    style_note_.clear();                    // (a style picked: no note of a switch made by itself)
    const bool volume = volume_style();
    if (!volume) leave_preset();
    planes_box_->setVisible(!volume);
    volume_box_->setVisible(volume);
    detail_label_->setVisible(volume);
    detail_->setVisible(volume);
    v3_->style = volume ? "volume" : "planes";
    if (!volume) v3_->set_shapes(nullptr), v3_->shell_key.reset();
    if (!volume && v3_->volume()) v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
    if (volume) v3_->set_scene({}, v3_->lo(), v3_->hi());
    if (restyled) restyled();
    res_.reset();
    resumed_ = false;
    if (shown_) {
        v3_->message = volume ? "Reading the grid…" : "Reading the planes…";
        request();
    }
    v3_->update();
}

// ---------------------------------------------------------------------------------------------------- the voids
void View3DPanel::voids_changed() {
    if (const auto* p = ps::find(preset()); p && (p->voids || *p->table) && shown_) request();     // (a preset waiting for them)
    if (shown_) build_voids();
    else fill_list();
}

void View3DPanel::voids_noted() {
    fill_list();
    if (const auto* p = ps::find(preset()); p && p->voids && shown_ && !busy_ && !res_ && void_state && !void_state().empty() &&
        fits(out_)) {
        v3_->message = qs(sentence(void_words()));
        v3_->update();
    }
}

void View3DPanel::tables_stopped() {
    if (table_asked_.empty() || !shown_ || res_) return;
    table_asked_.clear();
    v3_->message = "Stopped for the job: choose the preset again";
    v3_->update();
}

bool View3DPanel::eventFilter(QObject* w, QEvent* e) {
    if (w == void_ && e->type() == QEvent::Show && list_late_) fill_list(true);
    return QObject::eventFilter(w, e);
}

void View3DPanel::fill_list(bool now) {
    const auto vs = voids ? voids() : std::nullopt;
    const std::string none = !(vs && !vs->rows.empty()) && void_state ? void_state() : "";
    std::string key;
    if (vs) {
        uint64_t rows = 1469598103934665603ULL;        // (of which voids, not only how many: FNV-1a)
        for (const int64_t k : vs->rows) rows = (rows ^ uint64_t(k)) * 1099511628211ULL;
        key = vs->key + "|" + (vs->ellipsoids ? "e" : vs->largest ? "l" : "s") + "|" + std::to_string(vs->rows.size()) + "|" + std::to_string(rows);
    }
    key += "|" + none;
    auto* menu = static_cast<VoidMenu*>(void_->model());
    if (key == list_key_ && void_->count()) {
        list_late_ = false;
        void_->setCurrentIndex(vs && vs->picked ? menu->place(*vs->picked) : 0);
        return;
    }
    if (vs && !shown_ && !void_->isVisible() && !now) {
        list_late_ = true;                             // (nobody sees it: once it is seen)
        return;
    }
    list_late_ = false, list_key_ = key;
    void_->blockSignals(true);
    menu->set(vs && !vs->rows.empty() ? QString("%1 voids: choose one").arg(vs->rows.size()) : qs(none), vs ? &*vs : nullptr);
    void_->setCurrentIndex(vs && vs->picked ? menu->place(*vs->picked) : 0);
    std::string longest = menu->longest();
    if (longest.size() < none.size()) longest = none;
    const QFontMetrics fm = void_->fontMetrics();      // a line read in full (the buttons wrap to the next line)
    void_->setMinimumWidth(std::min(fm.horizontalAdvance(qs(longest)), 40 * fm.averageCharWidth()) + 40);
    void_->blockSignals(false);
}

// the voids over the volume or the planes: as the map draws them (ellipsoids or spheres of R_v); in the whole box
// every periodic image that reaches into it (choice 36), in a close-up those reaching into its cube at their image
// nearest the void looked at
void View3DPanel::build_voids() {
    fill_list();
    const auto vs = shown_ && res_ && !res_->built && voids ? voids() : std::nullopt;     // (a preset has its own shapes)
    if (!vs) {
        v3_->selected.reset(), v3_->hover_row.reset();
        v3_->set_voids(std::nullopt);
        buttons();
        return;
    }
    const auto& c = *vs->cat;
    std::vector<int64_t> rows = vs->rows;
    if (close_ && close_->key == vs->key && std::find(rows.begin(), rows.end(), close_->row) == rows.end()) rows.push_back(close_->row);
    const double mark = kMarkCells * (c.cell > 0 ? c.cell : c.box / std::max<int64_t>(c.n_grid, 1));
    Voids3D v;
    v.box = c.box, v.periodic = c.periodic;
    std::vector<double> reach;
    std::vector<view3d::V3> centres;
    std::vector<view3d::M3> Ms;
    std::vector<std::string> labels;
    std::vector<double> reff;
    for (int64_t k : rows) {
        const size_t K = size_t(k);
        view3d::M3 M;
        double r;
        std::string label;
        if (!vs->ellipsoids) {
            r = ex::sphere_radii(c, vs->largest)[K];
            M = view3d::sphere_matrix(r);
            label = "void " + std::to_string(k) + " · " + ex::sphere_name(c, vs->largest) + " " + fmt("%.2f", r) + " Mpc";
        } else if (c.drawn.ok[K]) {
            const auto& m9 = c.drawn.M[K];
            M = {{{m9[0], m9[1], m9[2]}, {m9[3], m9[4], m9[5]}, {m9[6], m9[7], m9[8]}}};
            r = c.drawn.semi[K][0];
            label = "void " + std::to_string(k) + " · a, b, c = " + fmt("%.2f", c.drawn.semi[K][0]) + ", " +
                    fmt("%.2f", c.drawn.semi[K][1]) + ", " + fmt("%.2f", c.drawn.semi[K][2]) + " Mpc";
        } else {
            M = view3d::sphere_matrix(mark);
            r = mark;
            label = "void " + std::to_string(k) + " · no ellipsoid";
        }
        if (!std::isfinite(r)) continue;
        centres.push_back(c.centres[K]);
        Ms.push_back(M);
        reach.push_back(r);
        labels.push_back(label);
        v.rows.push_back(int(k));
        reff.push_back(vs->ellipsoids ? c.r_v[K] : c.r_eff[K]);
    }
    const auto lo = res_->lo, hi = res_->hi;
    if (close_ && v.periodic) centres = view3d::nearest_images(centres, close_->centre, v.box);
    // the images that reach into the window: in a close-up the nearest one; in the whole box every one (36)
    std::vector<view3d::V3> shifts{{0, 0, 0}};
    if (!close_ && v.periodic && v.box > 0)
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
                for (int k = -1; k <= 1; k++)
                    if (i || j || k) shifts.push_back({i * v.box, j * v.box, k * v.box});
    std::vector<int> rows_out;
    std::vector<double> reff_out;
    for (const auto& s : shifts) {
        const bool home = s == view3d::V3{0, 0, 0};
        std::vector<view3d::V3> moved(centres.size());
        for (size_t i = 0; i < centres.size(); i++)
            for (int a = 0; a < 3; a++) moved[i][size_t(a)] = centres[i][size_t(a)] + s[size_t(a)];
        const auto keep = view3d::in_window(moved, reach, lo, hi);
        for (size_t i = 0; i < moved.size(); i++) {
            if (!keep[i] && !(home && !close_)) continue;    // the catalogue's own place always (whole box)
            v.centres.push_back(moved[i]);
            v.M.push_back(Ms[i]);
            v.labels.push_back(labels[i]);
            rows_out.push_back(v.rows[i]);
            reff_out.push_back(reff[i]);
        }
    }
    v.rows = rows_out;
    if (vs->dashed) v.r_eff = reff_out;
    v3_->selected = vs->picked ? std::optional<int>(int(*vs->picked)) : std::nullopt;
    v3_->focus = close_.has_value();
    v3_->set_voids(std::move(v));
    buttons();
}

void View3DPanel::select(int64_t row) {
    if (pick_void) pick_void(row);
    if (const auto* p = ps::find(preset()); p && p->close_up && shown_ && close_ && close_->row != row) {
        close_up(row);
        return;
    }
    v3_->selected = int(row);
    v3_->update();
    fill_list();
    buttons();
}

std::optional<std::pair<view3d::V3, view3d::V3>> View3DPanel::around(int64_t row) const {
    const auto vs = voids ? voids() : std::nullopt;
    const auto c = context ? context() : std::nullopt;
    if (!vs || row < 0 || size_t(row) >= vs->cat->size() || !c || !c->out) return std::nullopt;
    const auto& cat = *vs->cat;
    const size_t K = size_t(row);
    const ex::OutputSet& o = *c->out;
    const double ball = ex::sphere_radii(cat, vs->largest)[K];
    const double reach = vs->ellipsoids && cat.drawn.ok[K] ? cat.drawn.semi[K][0] : ball;
    const auto* p = shown_ ? ps::find(preset()) : nullptr;
    const bool one = p && p->close_up;
    double r = one ? ps::void_radius(cat, row) : vs->ellipsoids ? cat.drawn.r[K] : ball;
    if (!std::isfinite(r)) r = reach;
    if (!std::isfinite(r)) return std::nullopt;
    const auto len = o.length(), L = o.lo();
    const double cell = std::min({len[0], len[1], len[2]}) / double(o.n);
    auto [lo, hi] = view3d::close_up_window(cat.centres[K], r, cell, cat.box, std::isfinite(reach) ? reach : 0.0);
    if (one) {
        const double half = std::min(kOneVoidReach * r, 0.5 * len[0]);
        for (size_t a = 0; a < 3; a++) lo[a] = cat.centres[K][a] - half, hi[a] = cat.centres[K][a] + half;
        if (const auto it = groups_.find(window_of(row)); it != groups_.end() && it->second.hi[0] > it->second.lo[0]) {
            const auto& g = it->second;          // (all of the void with those inside it)
            const double wide = std::min(1.05 * std::max({g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]}), len[0]);
            for (size_t a = 0; a < 3; a++) lo[a] = 0.5 * (g.lo[a] + g.hi[a] - wide), hi[a] = lo[a] + wide;
        }
    }
    if (!o.wraps())                                    // nothing lies beyond the box's faces
        for (size_t a = 0; a < 3; a++) lo[a] = std::max(lo[a], L[a]), hi[a] = std::min(hi[a], L[a] + len[a]);
    return std::pair{lo, hi};
}

std::string View3DPanel::window_of(int64_t row) const {
    const auto* p = ps::find(preset());
    const auto vs = voids ? voids() : std::nullopt;
    if (!p || std::string(p->table) != "tree" || !vs || row < 0 || size_t(row) >= vs->cat->size() || !out_) return "";
    ps::Request q = preset_request(out_);
    const ex::FieldFile* f = out_->file("density");
    if (!f) return "";
    return group_key(ex::tables::tree_file(f->path, ps::table_smoothing(q), ex::tables::kCells), *vs->cat, row);
}

bool View3DPanel::close_up(std::optional<int64_t> row) {
    if (row && shown_ && finds()) preset_->setCurrentIndex(0);       // (a void's window is not a cluster's)
    const auto window = row && shown_ ? around(*row) : std::nullopt;
    if (!window) return false;
    const auto [lo, hi] = *window;
    const auto vs = voids();
    const auto& cat = *vs->cat;
    const size_t K = size_t(*row);
    const auto c = context();
    const ex::OutputSet& o = *c->out;
    const auto len = o.length(), L = o.lo();
    const auto* p = ps::find(preset());
    const bool one = p && p->close_up;
    if (!close_) box_index_ = index_;
    double small = ex::sphere_radii(cat, vs->largest)[K];     // the void's smallest radius: where its shells start
    if (vs->ellipsoids && cat.drawn.ok[K])
        small = std::min({cat.drawn.semi[K][0], cat.drawn.semi[K][1], cat.drawn.semi[K][2]});
    close_ = Close{*row, cat.centres[K], lo, hi, small, vs->key, one, one && groups_.count(window_of(*row)) ? window_of(*row) : ""};
    for (int a = 0; a < 3; a++) {
        const int64_t i = int64_t(std::floor((cat.centres[K][size_t(a)] - L[size_t(a)]) / (len[size_t(a)] / double(o.n))));
        index_[size_t(a)] = ((i % o.n) + o.n) % o.n;
    }
    select(*row);
    v3_->fly_to(lo, hi);
    request();
    buttons();
    if (restyled) restyled();
    return true;
}

void View3DPanel::whole_box() {
    if (finds()) {
        preset_->setCurrentIndex(0);
        return;
    }
    const auto c = context ? context() : std::nullopt;
    if (!close_ || !c || !c->out) return;
    if (const auto* p = ps::find(preset()); p && p->close_up) {
        preset_->setCurrentIndex(0);             // (preset_changed goes back)
        return;
    }
    close_.reset();
    index_ = box_index_;
    const auto [lo, hi] = window(*c->out);
    v3_->fly_to(lo, hi);
    request();
    buttons();
    if (restyled) restyled();
}

void View3DPanel::hover(double x, double y) {
    const auto row = x >= 0 ? v3_->sphere_at(x, y) : std::nullopt;
    if (row != v3_->hover_row) {
        v3_->hover_row = row;
        v3_->update();
    }
    if (x < 0) {
        view_->readout->setText(" ");
        return;
    }
    std::vector<std::string> parts;
    if (const auto pt = v3_->point_at(x, y)) {
        const auto c = context ? context() : std::nullopt;
        const std::string unit = c && c->out && c->out->box ? "Mpc" : "cells";
        parts.push_back("x = " + fmt("%.2f", pt->xyz[0]) + "   y = " + fmt("%.2f", pt->xyz[1]) + "   z = " + fmt("%.2f", pt->xyz[2]) + " " + unit);
        parts.push_back(!ex::class_cmap(res_->req.c.field, res_->req.c.component, 3).empty() && !res_->built
                            ? ex::class_words(pt->value, res_->req.c.field, res_->req.c.component, 3) : "value = " + fmt("%.5g", pt->value));
    }
    if (row && void_text) parts.push_back(void_text(*row, true));
    std::string t;
    for (const auto& p : parts) t += (t.empty() ? "" : "      ") + p;
    view_->readout->setText(qs(t.empty() ? " " : t));
}

// ------------------------------------------------------------------------------------------------- state, tests
json::object View3DPanel::state() const {
    std::string planes;
    for (size_t a = 0; a < 3; a++)
        if (axes_[a]->isChecked()) planes += kAxes[a];
    json::object ranges, smooth;
    for (const auto& [of, r] : ranges_) ranges[of] = json::array{r.first, r.second};
    for (const auto& [k, v] : smooth_of_) smooth[k] = v;
    return {{"view3d_preset", preset()}, {"view3d_smoothing", smooth}, {"view3d_cluster", cluster_n_}, {"view3d_later", later_of_},
            {"view3d_style", ss(style_->currentData().toString())}, {"view3d_persp", persp_->isChecked()},
            {"view3d_opacity", plane_opacity_->value()}, {"view3d_detail", detail_->currentData().toInt()},
            {"view3d_planes", planes}, {"vol3d_opacity", own_ ? own_->opacity : opacity_->value()},
            {"vol3d_shade", own_ ? own_->shade : shade_->isChecked()}, {"vol3d_ranges", ranges}};
}

void View3DPanel::restore_state(const json::object& d) {
    auto num = [&](const char* k) -> std::optional<int> {
        const json::value* v = d.if_contains(k);
        if (!v) return std::nullopt;
        if (v->is_int64()) return int(v->as_int64());
        if (v->is_double()) return int(v->as_double());
        return std::nullopt;
    };
    leave_preset();
    const int before = style_->currentIndex();
    if (const json::value* v = d.if_contains("view3d_style"); v && v->is_string()) {
        const int j = style_->findData(qs(std::string(v->as_string())));
        if (j >= 0) {
            style_->blockSignals(true);
            style_->setCurrentIndex(j);
            style_->blockSignals(false);
        }
    }
    if (const json::value* v = d.if_contains("view3d_persp"); v && v->is_bool()) {
        persp_->blockSignals(true);
        persp_->setChecked(v->as_bool());
        persp_->blockSignals(false);
        v3_->cam.perspective = v->as_bool();
    }
    if (const json::value* v = d.if_contains("vol3d_shade"); v && v->is_bool()) {
        shade_->blockSignals(true);
        shade_->setChecked(v->as_bool());
        shade_->blockSignals(false);
    }
    if (auto o = num("view3d_opacity")) plane_opacity_->setValue(*o);
    if (auto o = num("view3d_detail"); o && detail_->findData(*o) >= 0) {
        detail_->blockSignals(true);
        detail_->setCurrentIndex(detail_->findData(*o));
        detail_->blockSignals(false);
    }
    if (auto o = num("vol3d_opacity")) {
        opacity_->blockSignals(true);
        opacity_->setValue(*o);
        opacity_->blockSignals(false);
    }
    if (const json::value* v = d.if_contains("view3d_planes"); v && v->is_string())
        for (size_t a = 0; a < 3; a++) {
            const QSignalBlocker quiet(axes_[a]);
            axes_[a]->setChecked(v->as_string().find(kAxes[a]) != json::string::npos);
        }
    if (const json::value* v = d.if_contains("vol3d_ranges"); v && v->is_object()) {
        ranges_.clear();
        for (const auto& [of, r] : v->as_object())
            if (r.is_array() && r.as_array().size() == 2 && r.at(0).is_number() && r.at(1).is_number())
                ranges_[std::string(of)] = {r.at(0).to_number<double>(), r.at(1).to_number<double>()};
        tf_.reset();
    }
    if (style_->currentIndex() != before) style_changed();
    if (const json::value* v = d.if_contains("view3d_smoothing"); v && v->is_object())
        for (const auto& [k, x] : v->as_object())
            if (x.is_number()) smooth_of_[std::string(k)] = x.to_number<double>();
    if (auto o = num("view3d_cluster")) cluster_n_ = std::max(0, *o);
    if (const json::value* v = d.if_contains("view3d_later"); v && v->is_string()) {
        const QSignalBlocker b(later_);
        later_of_ = std::string(v->as_string());
        if (later_->count()) later_->setCurrentIndex(std::max(0, later_of_.empty() ? 0 : later_->findData(qs(later_of_))));
    }
    if (const json::value* v = d.if_contains("view3d_preset"); v && v->is_string() && !v->as_string().empty() && volume_style()) {
        const int j = preset_->findData(qs(std::string(v->as_string())));
        const QSignalBlocker b(preset_);
        if (j > 0) {
            preset_->setCurrentIndex(j);
            preset_was_ = preset();
            own_look(true);
        }
    }
    if (shown_) request();
    apply_tf();
}

QWidget* View3DPanel::widget(const std::string& name) const {
    if (name == "reset") return reset_;
    if (name == "style") return style_;
    if (name == "preset") return preset_;
    if (name == "missing") return missing_;
    if (name == "smoothing") return smoothing_;
    if (name == "cluster") return cluster_;
    if (name == "later") return later_;
    if (name == "persp") return persp_;
    if (name == "detail") return detail_;
    if (name == "opacity") return plane_opacity_;
    if (name == "lo") return lo_;
    if (name == "hi") return hi_;
    if (name == "lo_box") return lo_box_;
    if (name == "hi_box") return hi_box_;
    if (name == "vol_opacity") return opacity_;
    if (name == "shade") return shade_;
    if (name == "void") {
        if (list_late_) const_cast<View3DPanel*>(this)->fill_list(true);
        return void_;
    }
    if (name == "close") return close_btn_;
    if (name == "back") return back_;
    if (name == "default") return default_;
    for (int a = 0; a < 3; a++)
        if (name == std::string("axis_") + kAxes[a]) return axes_[size_t(a)];
    if (name == "view") return v3_;
    return nullptr;
}

bool View3DPanel::wait_settled(int ms) {
    QElapsedTimer t;
    t.start();
    while (t.elapsed() < ms) {
        QApplication::processEvents(QEventLoop::AllEvents, 20);
        if (busy_ || shell_work_->newest || smooth_later_->isActive()) {
            QThread::msleep(5);
            continue;
        }
        if (!shown_) return true;
        if (!res_ && volume_style()) {
            // no volume: a message that says why (not 'averaging the grid…' before the request has started)
            if (!v3_->volume() && !v3_->message.isEmpty() && !v3_->message.endsWith(QChar(0x2026)) && !busy_ &&
                t.elapsed() > 200)
                return true;
            continue;
        }
        if (!res_) return false;
        v3_->repaint();
        if (v3_->settled()) return true;
        if (!volume_style() && std::none_of(res_->planes.begin(), res_->planes.end(), [](const auto& x) { return bool(x); }))
            return true;                         // (no plane ticked)
        QThread::msleep(5);
    }
    return false;
}

json::object View3DPanel::dump() const {
    const auto res = shown_ ? res_ : nullptr;
    json::object d{{"shown", shown_}, {"style", ss(style_->currentData().toString())}, {"busy", busy_}, {"first", res && res->first},
                   {"title", ss(view_->title->text())}, {"state", ss(state_->text())}, {"gpu_line", ss(gpu_->text())},
                   {"message", ss(v3_->message)}, {"drawn_by", v3_->drawn_by()}, {"close", close_.has_value()},
                   {"perspective", v3_->cam.perspective}, {"settled", shown_ && v3_->settled()},
                   {"unit", ss(v3_->unit)}, {"gpu_built", VolumeGpu::built()}, {"preset", preset()},
                   {"seen", seen_->isVisibleTo(volume_box_) ? ss(seen_->text()) : ""}, {"save_title", save_title()}};
    json::array boxes;                           // the range's: (text, taken, tooltip), the sliders' places
    for (const QLineEdit* e : {lo_box_, hi_box_}) boxes.push_back(json::array{ss(e->text()), e->styleSheet().isEmpty(), ss(e->toolTip())});
    d["range"] = json::object{{"boxes", boxes}, {"sliders", json::array{lo_->value(), hi_->value()}}, {"on", lo_box_->isEnabled()}};
    const auto& cam = v3_->cam;
    d["camera"] = json::object{{"target", json::array{cam.target[0], cam.target[1], cam.target[2]}}, {"scale", cam.scale},
                               {"yaw", cam.yaw}, {"pitch", cam.pitch}};
    if (const auto vs = voids ? voids() : std::nullopt; close_ && vs && size_t(close_->row) < vs->cat->size()) {
        const auto& x = vs->cat->centres[size_t(close_->row)];
        d["close_void"] = json::array{close_->row, x[0], x[1], x[2]};         // (where the voids shown now have that row)
    }
    json::array list;
    for (int j = 0; j < preset_->count(); j++) list.push_back(json::value(ss(preset_->itemText(j))));
    d["presets"] = list;
    if (smoothing_box_->isVisibleTo(smoothing_box_->parentWidget())) d["smoothing"] = json::array{smoothing_->value(), smoothing_->minimum()};
    if (cluster_box_->isVisibleTo(cluster_box_->parentWidget())) d["cluster"] = ss(cluster_->currentText());
    if (later_box_->isVisibleTo(later_box_->parentWidget())) {
        json::array all;
        for (int j = 0; j < later_->count(); j++) all.push_back(json::value(ss(later_->itemText(j))));
        d["later"] = json::object{{"all", all}, {"at", later_->currentIndex()}};
    }
    if (res && res->built) {
        const auto& b = *res->built;
        json::array key;
        for (const auto& m : b.key) key.push_back(json::value(m.text));
        json::object o{{"id", res->req.preset.id}, {"key", key}, {"head", b.head}, {"note", b.note}, {"field", b.field}};
        if (b.bar) o["bar"] = json::array{b.bar->label, b.bar->lo, b.bar->hi};
        if (b.bar && !b.bar->ticks.empty()) {
            json::array ticks;
            for (const auto& [at, text] : b.bar->ticks) ticks.push_back(json::value(text));
            o["ticks"] = ticks;
        }
        if (b.cluster >= 0) o["cluster"] = b.cluster, o["clusters"] = json::value_from(b.clusters), o["subject"] = b.subject;
        if (b.scene)
            o["shapes"] = json::array{b.scene->mesh.triangles(), int64_t(b.scene->lines.size()), int64_t(b.scene->balls.size())};
        d["built"] = o;
    }
    if (res && res->prep) {
        const auto& p = *res->prep;
        d["volume"] = json::object{{"shape", json::array{p.shape[0], p.shape[1], p.shape[2]}},
                                   {"cells", json::array{p.cells[0], p.cells[1], p.cells[2]}},
                                   {"qrange", json::array{p.qrange.first, p.qrange.second}},
                                   {"detail", res->req.detail}, {"note", res->req.note},
                                   {"computed", vol::computed_field(*res->req.c.out, res->req.c.field, res->req.c.gradient)},
                                   {"last_ms", v3_->last_volume_ms()}};
    }
    if (res && res->prep && shells_) {
        const auto& sp = *shells_;
        json::object sh{{"side", sp.side}, {"levels", json::value_from(sp.levels)}, {"values", json::value_from(sp.values)},
                        {"alpha", json::value_from(sp.alpha)}, {"spacing", sp.spacing}, {"region", shell_region_}};
        if (const auto& sf = v3_->surfaces()) {
            json::array lv;
            for (const auto& f : sf->list) lv.push_back(double(f.level));
            sh["surface_levels"] = lv;
            int64_t on = 0;
            for (uint8_t b : sf->region) on += b ? 1 : 0;
            sh["region_blocks"] = on;
            sh["region_nb"] = json::array{sf->region_nb[0], sf->region_nb[1], sf->region_nb[2]};
            sh["region_f"] = sf->region_f;
        }
        if (close_ && shells_found_ && shells_found_->edge) sh["edge"] = *shells_found_->edge;
        if (const auto& k = v3_->shell_key) {
            json::array items;
            for (const auto& [c, t] : k->items) items.push_back(json::array{ss(t), ss(c.name())});
            sh["key"] = json::object{{"head", ss(k->head)}, {"items", items}};
        }
        d["shells"] = sh;
    }
    if (tf_) d["tf"] = json::object{{"lo", tf_->lo}, {"hi", tf_->hi}, {"opacity", opacity_value()}, {"shade", shade_->isChecked()}};
    if (res && !res->prep) {
        json::array pl;
        json::array lines;                                // per plane: per level (polylines, points)
        for (const auto& p : res->planes) {
            pl.push_back(p ? json::value(p->pos) : json::value(nullptr));
            json::array per;
            if (p)
                for (const auto& L : p->lines) {
                    int64_t pts = 0;
                    for (const auto& ln : L.polylines) pts += int64_t(ln.size());
                    per.push_back(json::array{int64_t(L.polylines.size()), pts, L.width, L.dashed});
                }
            lines.push_back(per);
        }
        d["planes"] = pl;
        d["plane_lines"] = lines;
        if (res->marks_of) d["plane_levels"] = json::value_from(*res->marks_of);
        d["vrange"] = json::array{res->vrange.first, res->vrange.second};
    }
    if (const auto& v = v3_->voids()) {
        d["voids"] = int64_t(v->centres.size());
        std::set<int> distinct(v->rows.begin(), v->rows.end());
        d["void_rows"] = int64_t(distinct.size());
        json::array places;                               // (row, x, y, z): every place a void is drawn
        for (size_t i = 0; i < v->centres.size() && i < v->rows.size(); i++)
            places.push_back(json::array{v->rows[i], v->centres[i][0], v->centres[i][1], v->centres[i][2]});
        d["void_places"] = places;
        d["window"] = json::array{json::array{res ? res->lo[0] : 0.0, res ? res->lo[1] : 0.0, res ? res->lo[2] : 0.0},
                                  json::array{res ? res->hi[0] : 0.0, res ? res->hi[1] : 0.0, res ? res->hi[2] : 0.0}};
    }
    if (v3_->selected) d["selected"] = *v3_->selected;
    if (list_late_) const_cast<View3DPanel*>(this)->fill_list(true);
    d["void_first"] = ss(void_->itemText(0));
    d["lo"] = json::array{v3_->lo()[0], v3_->lo()[1], v3_->lo()[2]};
    d["hi"] = json::array{v3_->hi()[0], v3_->hi()[1], v3_->hi()[2]};
    return d;
}

bool View3DPanel::has_bar() const { return !view_->colorbar->isHidden() && view_->colorbar->range(); }

void View3DPanel::with_picture(std::function<void(std::function<QImage()>)> to) {
    if (!shell_work_->newest) {
        to(picture(0));
        return;
    }
    // (as it was when it was asked for: from where it was seen, the void chosen; another range or volume: no picture)
    with_shells_.push_back([this, to = std::move(to), of = res_, look = v3_->transfer(), detail = res_->req.c.contour_detail,
                            contours = res_->req.c.contours, cam = v3_->cam,
                            selected = v3_->selected] {
        if (!shown_ || !res_ || res_ != of || v3_->transfer() != look || res_->req.c.contour_detail != detail ||
            res_->req.c.contours != contours) {
            to(nullptr);
            return;
        }
        const auto now = std::exchange(v3_->cam, cam);
        const auto chosen = std::exchange(v3_->selected, selected), under = std::exchange(v3_->hover_row, std::nullopt);
        const auto file = picture(0);
        v3_->cam = now, v3_->selected = chosen, v3_->hover_row = under;
        to(file);
    });
}

std::function<QImage()> View3DPanel::picture(int side) {
    if (side <= 0) side = kSaveSide;
    const double k = std::max(1.0, std::min<double>(side, kSaveMax) / std::max({v3_->width(), v3_->height(), 1}));
    std::vector<QImage> above, below;
    auto grab = [&](QWidget* w) {
        QImage img(int(std::lround(w->width() * k)), int(std::lround(w->height() * k)), QImage::Format_ARGB32_Premultiplied);
        img.setDevicePixelRatio(k);
        img.fill(view_->palette().window().color());
        w->render(&img);
        return img;
    };
    const json::object o = save::options(save_options ? save_options() : json::object());
    if (o.at("title").as_bool() && res_) {
        const std::string own = save::title_text(o, save_title(), "");
        std::string words;
        if (o.at("title_overlays").as_bool()) {
            if (shells_ || res_->marks_of) words += " · contours";
            if (v3_->voids() && !v3_->voids()->centres.empty()) words += " · voids";
        }
        QLabel head;
        head.setFont(view_->title->font());
        head.setPalette(view_->title->palette());
        head.setWordWrap(true);
        head.setTextFormat(own.empty() ? Qt::RichText : Qt::PlainText);
        head.setText(qs((own.empty() ? save_title(true) : own) + words));
        head.resize(v3_->width(), head.heightForWidth(v3_->width()));
        above.push_back(grab(&head));
    }
    auto view = v3_->picture_of(k);
    if (o.at("colorbar").as_bool() && has_bar()) {
        view_->colorbar->show_label(o.at("colorbar_label").as_bool());
        below.push_back(grab(view_->colorbar));
        view_->colorbar->show_label(true);
    }
    return [view = std::move(view), above, below, back = view_->palette().window().color()] {
        std::vector<QImage> parts = above;
        parts.push_back(view());
        parts.insert(parts.end(), below.begin(), below.end());
        int W = 0, H = 0;
        for (auto& im : parts) {
            im.setDevicePixelRatio(1.0);
            W = std::max(W, im.width()), H += im.height();
        }
        QImage out(W, H, QImage::Format_ARGB32_Premultiplied);
        out.fill(back);
        QPainter p(&out);
        int y = 0;
        for (const auto& im : parts) {
            p.drawImage(0, y, im);
            y += im.height();
        }
        p.end();
        return out;
    };
}

void View3DPanel::save_png(const std::string& path, int side) {
    finish_shells();
    if (!picture(side)().save(qs(path))) throw std::runtime_error("cannot write " + path);
}

}  // namespace lamina::app
