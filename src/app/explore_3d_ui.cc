// The Explore tab's 3D page (explore_3d_ui.h; explore_3d.py's View3DMixin).
#include "explore_3d_ui.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QThread>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "../analysis/explore_contours.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/util.h"
#include "explore_canvas.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
#include "volume_rhi.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = explore;
namespace vol = explore::vol;
namespace ct = explore::contours;
namespace json = boost::json;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
const char* const kAxes[3] = {"x", "y", "z"};
constexpr double kMarkCells = 1.5;           // a void without an ellipsoid: a sphere of this many cells (its mark)
constexpr int kSaveSide = 3000, kSaveMax = 8192;

const char* kViewTip =
    "Show the map's field in 3D: the whole box as a translucent volume (or on three planes), with the voids at their "
    "true size. Drag to turn it, right-drag (or shift-drag) to move it, scroll to zoom. Click a void to inspect it; "
    "double-click it (or Close up) to look at it from near.";
const char* kStyleTip =
    "Volume: the field as a translucent cloud, ray-marched: every ray samples the field once per cell length along "
    "its own path, so the opacity is the same at every detail, angle and perspective. Planes: the map's slice and the "
    "middle of the other two axes, at the grid's own resolution.";
const char* kDetailTip =
    "The volume's cells a side, at most: the grid is averaged over blocks of its cells (a 1024³ grid in blocks of 4³ "
    "at 256³). A close-up's cube is read again at this detail. Drawn on the GPU where there is one (said below): at "
    "rest every pixel, while turning the cube's half on a smaller picture.";
const char* kPerspTip =
    "Perspective: the box seen from an eye at a finite distance, its near side larger. Zooming in moves the eye into "
    "the box toward what is under the cursor. Off: a parallel projection, every void a circle of its true size.";
const char* kRangeTip =
    "The shown range on the map's scale: below its low end a cell is transparent, from there the opacity rises to its "
    "high end; the colour spans the same range. A density's range opens at ρ/ρ̄ = 1. A diverging field is shown by "
    "|value|.";
const char* kOpacityTip =
    "How opaque the densest cells are: the opacity of a cell at the high end of the range, 1/128 of the window's side "
    "thick. Each ray takes it over its own path: the same look at every detail, close-up and turn.";
const char* kShadeTip =
    "Light the volume by the field's gradient (a headlight): surfaces of equal value read as shapes. Off: the colours "
    "as the transfer function gives them.";
const char* kCloseTip =
    "Look at the chosen void from near: the camera flies to it and the three planes pass through its centre, cut to a "
    "cube around it at the grid's full resolution, read periodically across the box's faces.";

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
}  // namespace

struct Request3D {
    Ctx3D c;
    std::string style;
    int detail = vol::kDefaultDetail, want = vol::kDefaultDetail;
    std::string note;
    view3d::V3 lo{}, hi{};
    std::array<int64_t, 3> index{};
    std::array<bool, 3> shown{true, true, true};
    std::string vkey;
};

struct Result3D {
    Request3D req;
    std::shared_ptr<const vol::Prepared> prep;
    std::array<std::shared_ptr<Plane3D>, 3> planes;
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
    const double sigma = q.c.smooth_mpc > 0 ? q.c.smooth_mpc / cell[0] : 0.0;
    struct Raw {
        std::vector<double> vals;            // (w, h): vals[c * h + j]
        int64_t w = 0, h = 0, s = 1;
    };
    std::array<std::optional<Raw>, 3> raw;
    std::vector<double> all;
    for (int a = 0; a < 3; a++) {
        if (!q.shown[size_t(a)]) continue;
        const auto plane = ex::map_plane(o, q.c.field, a, q.index[size_t(a)], q.c.component, q.c.gradient, sigma,
                                         q.c.smooth3d);
        const auto ra = view3d::rest_axes(a);
        const auto& I0 = w.idx[size_t(ra[0])];
        const auto& I1 = w.idx[size_t(ra[1])];
        const int s = view3d::stride_for(int64_t(I0.size()), int64_t(I1.size()));
        Raw rw;
        rw.s = s;
        rw.w = int64_t(I0.size()) / s, rw.h = int64_t(I1.size()) / s;
        rw.vals.resize(size_t(rw.w * rw.h));
        for (int64_t c = 0; c < rw.w; c++)
            for (int64_t j = 0; j < rw.h; j++)
                rw.vals[size_t(c * rw.h + j)] = plane.v[size_t(I0[size_t(c * s)] * plane.n1 + I1[size_t(j * s)])];
        all.insert(all.end(), rw.vals.begin(), rw.vals.end());
        raw[size_t(a)] = std::move(rw);
    }
    r->vrange = q.c.fixed ? *q.c.fixed
                          : ex::value_range(all.empty() ? std::vector<double>{0.0} : all, q.c.log, q.c.clip,
                                            100.0 - q.c.clip, q.c.symmetric);
    for (int a = 0; a < 3; a++) {
        if (!raw[size_t(a)]) continue;
        const Raw& rw = *raw[size_t(a)];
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

// --------------------------------------------------------------------------------------------------------- build
View3DPanel::View3DPanel(QVBoxLayout* page, ExploreView* view, QWidget* owner) : QObject(owner), view_(view), v3_(view->view3d), owner_(owner) {
    build(page);
    v3_->on_hover = [this](double x, double y) { hover(x, y); };
    v3_->on_click = [this](double x, double y) {
        if (auto row = v3_->sphere_at(x, y)) select(*row);
    };
    v3_->on_double = [this](double x, double y) {
        if (auto row = v3_->sphere_at(x, y)) close_up(*row);
    };
    v3_->on_volume_drawn = [this] { state_line(); };
    v3_->cam.perspective = persp_->isChecked();
    style_changed();
    apply_tf();
    buttons();
}

View3DPanel::~View3DPanel() {
    if (progress_) progress_->cancel = true;
    if (worker_.joinable()) worker_.join();
}

void View3DPanel::build(QVBoxLayout* v) {
    auto* note = new QLabel(kViewTip);
    note->setWordWrap(true);
    v->addWidget(note);
    auto* row = new WrapRow;
    toggle_ = new QPushButton("Show in 3D");
    toggle_->setCheckable(true);
    toggle_->setToolTip(kViewTip);
    connect(toggle_, &QPushButton::toggled, this, [this](bool on) { show(on); });
    reset_ = new QPushButton("Reset view");
    reset_->setToolTip("The first oblique look, the whole window in view");
    connect(reset_, &QPushButton::clicked, this, [this] { v3_->reset_view(); });
    style_ = new QComboBox;
    style_->addItem("volume", "volume");
    style_->addItem("planes", "planes");
    style_->setToolTip(kStyleTip);
    connect(style_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { style_changed(); });
    persp_ = new QCheckBox("perspective");
    persp_->setChecked(true);
    persp_->setToolTip(kPerspTip);
    connect(persp_, &QCheckBox::toggled, this, [this](bool on) { v3_->set_perspective(on); });
    for (auto* w : std::initializer_list<QWidget*>{toggle_, reset_, style_}) row->addWidget(w);
    v->addLayout(row);
    row = new WrapRow;                    // (the perspective tick below: one row held the column wide)
    row->addWidget(persp_);
    v->addLayout(row);

    row = new WrapRow;
    planes_box_ = new QWidget;
    auto* pr = new QHBoxLayout(planes_box_);
    pr->setContentsMargins(0, 0, 0, 0);
    for (int a = 0; a < 3; a++) {
        axes_[size_t(a)] = new QCheckBox(kAxes[a]);
        axes_[size_t(a)]->setChecked(true);
        axes_[size_t(a)]->setToolTip(QString("The plane normal to ") + kAxes[a]);
        connect(axes_[size_t(a)], &QCheckBox::toggled, this, [this] { request(); });
        pr->addWidget(axes_[size_t(a)]);
    }
    plane_opacity_ = new QSpinBox;
    plane_opacity_->setRange(10, 100);
    plane_opacity_->setSingleStep(10);
    plane_opacity_->setValue(90);
    plane_opacity_->setSuffix(" % opaque");
    plane_opacity_->setToolTip("The planes' opacity: below 100 % a sphere behind a plane shows through it");
    connect(plane_opacity_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int val) {
        v3_->plane_opacity = val / 100.0;
        v3_->update();
    });
    pr->addWidget(plane_opacity_);
    row->addWidget(planes_box_);
    detail_ = new QComboBox;
    for (int d : vol::kDetails) detail_->addItem(QString::number(d) + QString::fromUtf8("³ cells"), d);
    detail_->setCurrentIndex(detail_->findData(vol::kDefaultDetail));
    detail_->setToolTip(kDetailTip);
    connect(detail_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { request(); });
    row->addWidget(detail_);
    v->addLayout(row);

    volume_box_ = new QWidget;
    auto* vb = new QVBoxLayout(volume_box_);
    vb->setContentsMargins(0, 0, 0, 0);
    row = new WrapRow;
    row->addWidget(new QLabel("Shown from"));
    row->join();
    lo_ = new QSlider(Qt::Horizontal);
    hi_ = new QSlider(Qt::Horizontal);
    for (auto* s : {lo_, hi_}) {
        s->setRange(0, 1000);
        s->setToolTip(kRangeTip);
    }
    hi_->setValue(1000);
    connect(lo_, &QSlider::valueChanged, this, [this] { tf_moved(lo_); });
    connect(hi_, &QSlider::valueChanged, this, [this] { tf_moved(hi_); });
    lo_text_ = new QLabel, hi_text_ = new QLabel;
    for (auto* l : {lo_text_, hi_text_}) l->setMinimumWidth(QFontMetrics(l->font()).horizontalAdvance("0.000e+00") + 4);
    row->addWidget(lo_, 1);
    row->join();
    row->addWidget(lo_text_);
    row->addWidget(new QLabel("to"));
    row->join();
    row->addWidget(hi_, 1);
    row->join();
    row->addWidget(hi_text_);
    vb->addLayout(row);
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
    opacity_text_->setMinimumWidth(QFontMetrics(opacity_text_->font()).horizontalAdvance("100 %") + 4);
    row->addWidget(opacity_, 1);
    row->join();
    row->addWidget(opacity_text_);
    shade_ = new QCheckBox("Shade");
    shade_->setToolTip(kShadeTip);
    connect(shade_, &QCheckBox::toggled, this, [this] { apply_tf(); });
    row->addWidget(shade_);
    default_ = new QPushButton("Default range");
    default_->setToolTip("Back to the range the volume opened with (a density: from ρ/ρ̄ = 1 to its 99.9th percentile) "
                         "and the default opacity");
    connect(default_, &QPushButton::clicked, this, [this] { tf_default(); });
    row->addWidget(default_);
    vb->addLayout(row);
    v->addWidget(volume_box_);

    row = new WrapRow;
    row->addWidget(new QLabel("Void"));
    row->join();
    void_ = new QComboBox;
    void_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    void_->setMinimumContentsLength(18);
    void_->setToolTip("The voids drawn, the largest first: choose one to inspect it");
    connect(void_, qOverload<int>(&QComboBox::activated), this, [this](int j) {
        const QVariant d = void_->itemData(j);
        if (d.isValid()) select(d.toLongLong());
    });
    row->addWidget(void_, 1);
    close_btn_ = new QPushButton("Close up");
    close_btn_->setToolTip(kCloseTip);
    connect(close_btn_, &QPushButton::clicked, this, [this] {
        const QVariant d = void_->currentData();
        close_up(d.isValid() ? std::optional<int64_t>(d.toLongLong()) : std::nullopt);
    });
    back_ = new QPushButton("Whole box");
    back_->setToolTip("Back from the close-up to the whole box (its planes where they were)");
    connect(back_, &QPushButton::clicked, this, [this] { whole_box(); });
    row->addWidget(close_btn_);
    row->addWidget(back_);
    v->addLayout(row);
    state_ = new QLabel;
    state_->setWordWrap(true);
    v->addWidget(state_);
    gpu_ = new QLabel;
    gpu_->setWordWrap(true);
    gpu_->setStyleSheet("color: gray;");
    v->addWidget(gpu_);
    ticker_ = new QTimer(this);
    ticker_->setInterval(200);
    connect(ticker_, &QTimer::timeout, this, [this] {
        if (!busy_ || !progress_) {
            ticker_->stop();
            return;
        }
        const int64_t total = progress_->total, done = progress_->done;
        const std::string stage = progress_->get_stage();
        std::string text;
        if (stage == "colouring") text = "colouring the volume…";
        else if (stage == "computing") text = "computing the field from the velocity: " + std::to_string(done) + " of " + std::to_string(total);
        else if (stage == "reading" && total > 0) text = "reading the mean-field grid: " + fmt("%.0f", 100.0 * double(done) / double(total)) + " %";
        else if (total > 0) text = "averaging the grid to the volume: " + fmt("%.0f", 100.0 * double(done) / double(total)) + " %";
        if (text.empty()) return;
        if (close_) text += " (the close-up's cube)";
        state_->setText(qs(text));
        if (!v3_->volume()) {
            v3_->message = qs(text);
            v3_->update();
        }
    });
}

std::string View3DPanel::applicable(const ex::OutputSet* o) {
    if (!o) return "no output shown";
    if (o->dim != 3) return "only for 3D grids";
    return "";
}

bool View3DPanel::volume_style() const { return style_->currentData().toString() == "volume"; }

void View3DPanel::buttons() {
    const auto c = context ? context() : std::nullopt;
    const std::string why = applicable(c ? c->out.get() : nullptr);
    toggle_->setEnabled(why.empty() || shown_);
    toggle_->setToolTip(why.empty() ? kViewTip : qs("The 3D view: " + why + "."));
    const auto vs = voids ? voids() : std::nullopt;
    close_btn_->setEnabled(shown_ && void_->currentData().isValid());
    back_->setEnabled(shown_ && close_.has_value());
    reset_->setEnabled(shown_);
    std::string g;
    if (VolumeGpu* gpu = VolumeGpu::get()) g = "the volume is drawn on the GPU (" + gpu->backend() + ", " + gpu->device() + ")";
    else g = "the volume is drawn by the CPU: " + VolumeGpu::why_not();
    if (!v3_->gpu_note().empty()) g = "the volume is drawn by the CPU: " + v3_->gpu_note();
    gpu_->setText(qs(g));
    (void)vs;
}

void View3DPanel::sync() {
    const auto c = context ? context() : std::nullopt;
    if (shown_ && !applicable(c ? c->out.get() : nullptr).empty()) {
        show(false);
        if (status) status("the 3D view is for 3D grids: back to the map");
    }
    buttons();
}

void View3DPanel::show(bool on) {
    const auto c = context ? context() : std::nullopt;
    if (on && !applicable(c ? c->out.get() : nullptr).empty()) on = false;
    if (on != shown_) {
        if (on) {
            shown_ = true;
            refit_ = true;
            view_->canvas->setVisible(false);
            v3_->setVisible(true);
            view_->streams->setVisible(false);
            view_->answer->setText("");
            view_->readout->setText(" ");
            v3_->message = volume_style() ? "averaging the grid…" : "reading the planes…";
            follow();
        } else {
            shown_ = false;
            if (progress_) progress_->cancel = true;
            v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
            res_.reset();
            v3_->setVisible(false);
            view_->canvas->setVisible(true);
            view_->readout->setText(" ");
            if (map_back) map_back();
        }
    }
    toggle_->blockSignals(true);
    toggle_->setChecked(shown_);
    toggle_->setText(shown_ ? "Back to the map" : "Show in 3D");
    toggle_->blockSignals(false);
    buttons();
}

std::pair<view3d::V3, view3d::V3> View3DPanel::window(const ex::OutputSet& o) const {
    if (close_) return {close_->lo, close_->hi};
    const auto l = o.lo(), len = o.length();
    return {{l[0], l[1], l[2]}, {l[0] + len[0], l[1] + len[1], l[2] + len[2]}};
}

void View3DPanel::follow() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out) return;
    if (!out_ || out_->root != c->out->root || out_->n != c->out->n) {
        out_ = c->out;
        close_.reset();
        index_ = {c->out->n / 2, c->out->n / 2, c->out->n / 2};
        refit_ = true;
    }
    if (!close_) index_[size_t(c->axis)] = c->index;
    request();
}

std::pair<int, std::string> View3DPanel::detail_for(const ex::OutputSet& o, const view3d::V3& lo, const view3d::V3& hi) {
    const int want = detail_->currentData().toInt();
    if (res_ && res_->req.style == "volume" && res_->req.want == want && res_->req.c.out.get() == &o &&
        res_->req.lo == lo && res_->req.hi == hi)
        return {res_->req.detail, res_->req.note};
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
    if (free > 0 && need > free - 2e9 + held) {
        const int d = fitting(free - 2e9 + held);
        return {d, std::to_string(want) + "³ would need " + fmt("%.1f", need / 1e9) + " GB with " + fmt("%.1f", free / 1e9) +
                       " GB free: " + std::to_string(d) + "³ instead"};
    }
    if (!heavy_ok(owner_, "3D volume", "A " + std::to_string(want) + "³ volume in the 3D view", need / 1e9, nullptr, status)) {
        const int d = fitting(1e9);
        return {d, "a DTFE run is going: " + std::to_string(d) + "³ instead of " + std::to_string(want) + "³"};
    }
    return {want, ""};
}

void View3DPanel::request() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out || c->field.empty()) return;
    auto q = std::make_shared<Request3D>();
    q->c = *c;
    q->style = volume_style() ? "volume" : "planes";
    std::tie(q->lo, q->hi) = window(*c->out);
    q->index = index_;
    for (int a = 0; a < 3; a++) q->shown[size_t(a)] = axes_[size_t(a)]->isChecked();
    if (q->style == "volume") {
        if (const std::string why = vol::computed_why_not(*c->out, c->field); !why.empty()) {   // choice 48's limits
            // the Planes style shows it: switched to by itself, the reason said beside the planes (a 1024³ divergence
            // showed nothing but a message before)
            if (const int j = style_->findData("planes"); j >= 0) {
                style_->blockSignals(true);
                style_->setCurrentIndex(j);
                style_->blockSignals(false);
                style_changed();
                std::string w = why;                // (the Planes style is on now: not "the Planes style shows it")
                if (const auto at = w.find(" (the Planes style shows it)"); at != std::string::npos) w.erase(at);
                style_note_ = "no volume of " + c->label + ": " + w;
                style_note_field_ = c->field;
                return;
            }
            if (progress_) progress_->cancel = true;
            res_.reset();
            v3_->set_volume(nullptr, q->lo, q->hi);
            v3_->message = qs("No volume of this field: " + why + ".");
            v3_->update();
            state_->setText("");
            view_->title->setText(qs("<b>" + c->label + "</b> — " + c->out->title + " — 3D: no volume of this field"));
            return;
        }
        q->want = detail_->currentData().toInt();
        std::tie(q->detail, q->note) = detail_for(*c->out, q->lo, q->hi);
        std::ostringstream k;
        k << c->out->root << "|" << c->field << "|" << c->component << "|" << c->log << "|" << q->lo[0] << "," << q->lo[1]
          << "," << q->lo[2] << "|" << q->hi[0] << "," << q->hi[1] << "," << q->hi[2] << "|" << q->detail;
        q->vkey = k.str();
        if (res_ && res_->req.vkey == q->vkey && res_->prep) {      // the volume shown: recoloured only
            res_->req.c.cmap = c->cmap;
            res_->req.c.contours = c->contours;
            res_->req.c.contour_detail = c->contour_detail;
            res_->req.c.scalar_dataset = c->scalar_dataset;
            res_->req.note = q->note;
            apply_tf();
            return;
        }
        if (busy_ && inflight_ && inflight_->vkey == q->vkey) return;
        if (vol::computed_field(*c->out, c->field) && !vol::computed_kept(*c->out, c->field, c->component)) {
            const double gb = vol::computed_bytes(*c->out, c->field) / 1e9;
            if (!heavy_ok(owner_, "3D volume", "Computing " + c->label + " over the whole grid for the 3D view", gb, nullptr, status))
                return;
        }
    }
    // the worker: the one before cancelled and joined (it stops within a row), this one started
    if (progress_) progress_->cancel = true;
    if (worker_.joinable()) worker_.join();
    const uint64_t serial = ++serial_;
    auto prog = std::make_shared<vol::Progress>();
    progress_ = prog;
    inflight_ = q;
    busy_ = true;
    if (q->style == "volume") ticker_->start();
    worker_ = std::thread([this, q, prog, serial] {
        std::shared_ptr<Result3D> r;
        std::string why;
        bool cancelled = false;
        try {
            if (q->style == "volume") {
                r = std::make_shared<Result3D>();
                r->req = *q;
                auto p = vol::prepared_hit(*q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, q->c.log);
                if (!p) {
                    const auto avg = vol::average_window(q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, prog.get());
                    prog->set_stage("colouring");
                    p = vol::prepare(avg, q->c.log, prog.get());
                }
                r->prep = p;
                r->lo = p->lo, r->hi = p->hi;
            } else {
                r = read_planes(*q);
            }
        } catch (const vol::Cancelled&) {
            cancelled = true;
        } catch (const std::exception& e) {
            why = e.what();
        }
        if (prog->cancel) cancelled = true;
        QMetaObject::invokeMethod(this, [this, serial, r, why, cancelled] {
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
    v3_->message = qs("Could not read the " + std::string(volume ? "volume" : "planes") + ": " + why);
    if (volume) {
        v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
        res_.reset();
    } else {
        v3_->set_scene({}, v3_->lo(), v3_->hi());
    }
    state_->setText(v3_->message);
}

void View3DPanel::served(uint64_t serial, std::shared_ptr<Result3D> r) {
    if (serial != serial_) return;
    busy_ = false;
    ticker_->stop();
    const auto c = context ? context() : std::nullopt;
    if (!shown_ || !c || !c->out || c->out->root != r->req.c.out->root || r->req.style != (volume_style() ? "volume" : "planes") ||
        r->req.c.field != c->field)
        return;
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
    view_->colorbar->set(ex::lut(q.c.cmap), r.vrange.first, r.vrange.second, qs(screen_bar_label(bar, q.c.log)), q.c.log,
                         r.nodata, marks);
    view_->colorbar->setToolTip(QString());
    const std::string unit = o.box ? "Mpc" : "cells";
    std::string planes;
    int stride = 1;
    for (int a = 0; a < 3; a++)
        if (const auto& pl = r.planes[size_t(a)]) {
            planes += (planes.empty() ? "" : ", ") + std::string(kAxes[a]) + " = " + fmt("%.2f", pl->pos);
            stride = std::max(stride, pl->stride);
        }
    const std::string where = close_ ? "close-up on void " + std::to_string(close_->row) : "the whole box";
    view_->title->setText(qs("<b>" + q.c.label + ex::component_suffix(q.c.component) + "</b> — " + o.title + " — 3D, " +
                             where + (planes.empty() ? ": no plane shown" : ": planes " + planes + " " + unit)));
    state_->setText(qs((planes.empty() ? std::string("no plane ticked") : "planes " + planes + " " + unit) +
                       (stride > 1 ? " · every " + std::to_string(stride) + "th cell shown" : "") +
                       (!style_note_.empty() && style_note_field_ == q.c.field ? " · " + style_note_ : "")));
    build_voids();
}

void View3DPanel::volume_shown() {
    const auto& r = *res_;
    const auto& q = r.req;
    v3_->set_volume(r.prep, r.lo, r.hi);
    const std::string of = q.c.field + "|" + q.c.component + "|" + (q.c.log ? "log" : "lin") + "|" + (q.c.symmetric ? "sym" : "");
    if (!tf_ || tf_->of != of) {
        const auto [lo, hi] = vol::default_range(*r.prep, q.c.field, q.c.symmetric);
        tf_ = Tf{of, lo, hi};
    }
    sliders();
    apply_tf();
    if (refit_) {
        refit_ = false;
        v3_->fit();
    }
    build_voids();
}

// ------------------------------------------------------------------------------------------- the transfer function
std::pair<double, double> View3DPanel::span() const {
    if (!res_ || !res_->prep) return {0.0, 1.0};
    const auto [a, b] = res_->prep->qrange;
    if (res_->req.c.symmetric) return {0.0, std::max({std::abs(a), std::abs(b), 1e-30})};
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

QString View3DPanel::value_text(double s) const {
    const bool log = res_ && res_->req.c.log;
    return qs(fmt("%.3g", log ? std::pow(10.0, s) : s));
}

void View3DPanel::tf_moved(QSlider* mover) {
    if (!tf_ || !res_ || !res_->prep) {
        apply_tf();
        return;
    }
    const auto [a, b] = span();
    int lk = lo_->value(), hk = hi_->value();
    const bool pushed = lk >= hk;
    if (pushed) {                                // pushed against each other: the one not moved gives way
        if (mover == hi_) lk = std::max(0, hk - 1);
        else {
            hk = std::min(hi_->maximum(), lk + 1);
            lk = hk - 1;
        }
        for (auto [sl, k] : {std::pair<QSlider*, int>{lo_, lk}, {hi_, hk}}) {
            sl->blockSignals(true);
            sl->setValue(k);
            sl->blockSignals(false);
        }
    }
    auto value = [&](int k, QSlider* sl) { return a + double(k) / sl->maximum() * (b - a); };
    if (mover != hi_ || pushed) tf_->lo = value(lk, lo_);
    if (mover == hi_ || pushed) tf_->hi = value(hk, hi_);
    apply_tf();
}

void View3DPanel::tf_default() {
    if (!res_ || !res_->prep) return;
    const auto [lo, hi] = vol::default_range(*res_->prep, res_->req.c.field, res_->req.c.symmetric);
    tf_->lo = lo, tf_->hi = hi;
    sliders();
    opacity_->blockSignals(true);
    opacity_->setValue(opacity_position(vol::kDefaultOpacity));
    opacity_->blockSignals(false);
    apply_tf();
}

void View3DPanel::apply_tf() {
    const double opacity = opacity_value(), pct = 100.0 * opacity;
    opacity_text_->setText(qs(pct >= 10 ? fmt("%.0f %%", pct) : fmt("%.2g %%", pct)));
    if (!res_ || !res_->prep || !tf_) return;
    const auto& q = res_->req;
    Transfer3D t;
    t.lo = tf_->lo, t.hi = tf_->hi, t.opacity = opacity, t.cmap = q.c.cmap, t.symmetric = q.c.symmetric, t.shade = shade_->isChecked();
    v3_->set_transfer(t);
    lo_text_->setText(value_text(tf_->lo));
    hi_text_->setText(value_text(tf_->hi));
    const double vlo = q.c.symmetric ? -tf_->hi : tf_->lo;
    std::vector<std::pair<double, QColor>> marks;
    shells(marks);
    const std::string bar = ex::colourbar_label(q.c.label, q.c.field, q.c.component, q.c.log) + (q.c.symmetric ? " (|value| shown)" : "");
    view_->colorbar->set(ex::lut(q.c.cmap), vlo, tf_->hi, qs(screen_bar_label(bar, q.c.log)), q.c.log, 0, marks);
    state_line();
}

// The Contours tick on the volume: the map's levels as lit surfaces (choice 49) on the side of the field where its
// voids lie (the density's minima; choice 51: the velocity divergence's and the potential's maxima); in a close-up
// from the void's own extreme near its centre, only the shells that close around it within the close-up, each drawn
// only within the basin of the outermost one (choice 50: the blocks joined to the centre's past it, one block more;
// a shell whose basin reaches the cube's faces runs on into the web, and the plan is made again inside it; when none
// closes, all over the close-up). The bar marks the shells within its range; the key at the top
// left names them all.
void View3DPanel::shells(std::vector<std::pair<double, QColor>>& marks) {
    shells_.reset();
    shell_region_ = false;
    const auto& q = res_->req;
    const auto& prep = res_->prep;
    const auto& p = *prep;
    const std::string side = q.c.contours ? ct::shell_side(q.c.field, q.c.scalar_dataset) : "";
    const bool above = side == "above";
    std::shared_ptr<const vol::BasinBlocks> shell_basin;
    if (!side.empty()) {
        if (shell_cache_.prep != prep.get() || shell_cache_.above != above) shell_cache_ = ShellCache{prep.get(), above};
        std::optional<double> edge;
        if (close_) {
            const std::string of = fmt("%.9g", close_->centre[0]) + "|" + fmt("%.9g", close_->centre[1]) + "|" + fmt("%.9g", close_->centre[2]) + "|" + fmt("%.9g", close_->small);
            if (shell_cache_.edge_of != of) {
                shell_cache_.edge_of = of;
                shell_cache_.edge = vol::void_edge(p, close_->centre, close_->small, above);
                shell_cache_.basins.clear();
            }
            edge = shell_cache_.edge;
        }
        // a close-up whose centre has no value near it: the whole cube's rule
        shells_ = ct::shell_plan(q.c.field, side, p.levels, p.counts, tf_->lo, q.c.log, q.c.cmap, edge, q.c.contour_detail);
        if (close_ && edge && shells_) {
            // the shells that close around the void within the close-up: one whose basin (the cells joined to the
            // centre's past it) reaches a face of the cube is left out, and the plan made again inside it
            auto basin_at = [&](double bound) {
                auto it = shell_cache_.basins.find(bound);
                if (it != shell_cache_.basins.end()) return it->second;
                if (!shell_cache_.blocks)
                    shell_cache_.blocks = std::make_shared<const vol::BlockLevels>(vol::block_levels(p, above));
                auto bb = vol::basin_blocks(p, close_->centre, bound, above, shell_cache_.blocks.get());
                auto r = bb ? std::make_shared<const vol::BasinBlocks>(std::move(*bb)) : nullptr;
                shell_cache_.basins[bound] = r;
                return r;
            };
            auto plan = shells_;
            std::shared_ptr<const vol::BasinBlocks> basin;
            for (int it = 0; it < 64 && plan; it++) {
                const double bound = plan->levels.front();
                if (const auto bb = basin_at(bound); bb && !bb->open) {
                    basin = bb;
                    break;
                }
                plan = ct::shell_plan(q.c.field, side, p.levels, p.counts, tf_->lo, q.c.log, q.c.cmap, edge,
                                      q.c.contour_detail, bound);
            }
            if (basin && plan) shells_ = plan, shell_basin = basin;   // none closes: all over the close-up
        }
    }
    if (!shells_) {
        v3_->set_surfaces(nullptr);
        v3_->shell_key.reset();
        view_->colorbar->setToolTip(q.c.contours && side.empty() ? qs(ct::kNoShells) : QString());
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
    sk.head = qs(std::string("contour shells, ") + (sp.field == "density" ? "ρ/ρ̄" : "value") + " =");
    for (size_t i = 0; i < sp.values.size(); i++) {
        const double v = sp.values[i];
        const QColor c(sp.colours[i][0], sp.colours[i][1], sp.colours[i][2]);
        sk.items.emplace_back(c, qs(std::abs(v) >= 100 ? fmt("%.0f", v) : fmt("%.2g", v)));
        const double at = sp.levels[i];
        const double lo = q.c.symmetric ? -tf_->hi : tf_->lo;
        if (at >= lo && at <= tf_->hi) marks.emplace_back(at, c);
    }
    v3_->shell_key = sk;
    view_->colorbar->setToolTip(qs(ct::describe_shells(&sp)));
}

void View3DPanel::state_line() {
    buttons();
    if (!res_ || !res_->prep) return;
    const auto& p = *res_->prep;
    const auto& q = res_->req;
    const ex::OutputSet& o = *q.c.out;
    const auto m = p.shape;
    const std::string cells = m[0] == m[1] && m[1] == m[2] ? std::to_string(m[0]) + "³"
                                                           : std::to_string(m[0]) + "×" + std::to_string(m[1]) + "×" + std::to_string(m[2]);
    const std::string where = close_ ? "close-up on void " + std::to_string(close_->row) : "the whole box";
    const bool computed = vol::computed_field(o, q.c.field) && o.mean_field_file(q.c.field).empty();
    view_->title->setText(qs("<b>" + q.c.label + ex::component_suffix(q.c.component) + "</b> — " + o.title + " — 3D, " +
                             where + ": a volume of " + cells + " cells" + (computed ? " (computed from the velocity)" : "")));
    double bmax = 0;
    std::array<double, 3> block{};
    for (int a = 0; a < 3; a++) block[size_t(a)] = double(p.cells[size_t(a)]) / double(m[size_t(a)]), bmax = std::max(bmax, block[size_t(a)]);
    std::string each = "the grid's own cells";
    if (bmax > 1.0 + 1e-9) {
        const bool same = std::abs(block[0] - std::round(block[0])) < 1e-9 && block[0] == block[1] && block[1] == block[2];
        each = "each the mean of " + (same ? fmt("%.0f", block[0]) + "³" : fmt("%.2g", block[0]) + "×" + fmt("%.2g", block[1]) + "×" + fmt("%.2g", block[2])) + " grid cells";
    }
    const double frac = tf_ ? vol::visible_fraction(p, tf_->lo, q.c.symmetric) : 0.0;
    std::string ms;
    if (v3_->last_volume_ms() > 0) ms = " · " + fmt("%.0f", v3_->last_volume_ms()) + " ms a settled picture";
    state_->setText(qs("volume " + cells + ", " + each + " · " + fmt("%.3g", 100.0 * frac) + " % of them above the low end" +
                       ms + (q.note.empty() ? "" : " · " + q.note)));
}

void View3DPanel::style_changed() {
    style_note_.clear();                    // (a style picked: no note of a switch made by itself)
    const bool volume = volume_style();
    planes_box_->setVisible(!volume);
    volume_box_->setVisible(volume);
    detail_->setVisible(volume);
    v3_->style = volume ? "volume" : "planes";
    if (!volume && v3_->volume()) v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
    if (volume) v3_->set_scene({}, v3_->lo(), v3_->hi());
    if (shown_) {
        v3_->message = volume ? "averaging the grid…" : "reading the planes…";
        res_.reset();
        request();
    }
    v3_->update();
}

// ---------------------------------------------------------------------------------------------------- the voids
void View3DPanel::voids_changed() {
    if (shown_) build_voids();
    else fill_list();
}

void View3DPanel::fill_list() {
    const auto vs = voids ? voids() : std::nullopt;
    std::string key = vs ? vs->key + "|" + (vs->ellipsoids ? "e" : "s") + "|" + std::to_string(vs->rows.size()) : "";
    if (key == list_key_ && void_->count()) {
        const int j = vs && vs->picked ? void_->findData(qlonglong(*vs->picked)) : 0;
        void_->setCurrentIndex(std::max(j, 0));
        return;
    }
    list_key_ = key;
    void_->blockSignals(true);
    void_->clear();
    if (!vs) {
        void_->addItem("tick 'Voids' on the Overlays page");
    } else {
        const auto& c = *vs->cat;
        const auto& radius = vs->ellipsoids ? c.drawn.r : c.r_v;
        const std::string name = vs->ellipsoids ? "R_ell" : "R_v";
        std::vector<int64_t> rows = vs->rows;
        std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) {
            const double ra = std::isfinite(radius[size_t(a)]) ? radius[size_t(a)] : -1, rb = std::isfinite(radius[size_t(b)]) ? radius[size_t(b)] : -1;
            return ra > rb;
        });
        void_->addItem(rows.empty() ? QString("no void in the Sizes range") : QString("%1 voids: choose one").arg(rows.size()));
        for (int64_t k : rows) {
            const double r = radius[size_t(k)];
            std::string t = "void " + std::to_string(k) + " · " + (std::isfinite(r) ? name + " " + fmt("%.2f", r) + " Mpc" : "no ellipsoid");
            if (std::isfinite(c.delta[size_t(k)])) t += " · δ " + fmt("%.2f", c.delta[size_t(k)]);
            void_->addItem(qs(t), qlonglong(k));
        }
        const int j = vs->picked ? void_->findData(qlonglong(*vs->picked)) : 0;
        void_->setCurrentIndex(std::max(j, 0));
    }
    void_->blockSignals(false);
}

// the voids over the volume or the planes: as the map draws them (ellipsoids or spheres of R_v); in the whole box
// every periodic image that reaches into it (choice 36), in a close-up those reaching into its cube at their image
// nearest the void looked at
void View3DPanel::build_voids() {
    fill_list();
    const auto vs = shown_ && res_ && voids ? voids() : std::nullopt;
    if (!vs) {
        v3_->selected.reset(), v3_->hover_row.reset();
        v3_->set_voids(std::nullopt);
        buttons();
        return;
    }
    const auto& c = *vs->cat;
    std::vector<int64_t> rows = vs->rows;
    if (close_ && std::find(rows.begin(), rows.end(), close_->row) == rows.end()) rows.push_back(close_->row);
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
            r = c.r_v[K];
            M = view3d::sphere_matrix(r);
            label = "void " + std::to_string(k) + " · R_v " + fmt("%.2f", r) + " Mpc";
        } else if (c.drawn.ok[K]) {
            const auto& m9 = c.drawn.M[K];
            M = {{{m9[0], m9[1], m9[2]}, {m9[3], m9[4], m9[5]}, {m9[6], m9[7], m9[8]}}};
            r = c.drawn.semi[K][0];
            label = "void " + std::to_string(k) + " · a, b, c = " + fmt("%.2f", c.drawn.semi[K][0]) + ", " +
                    fmt("%.2f", c.drawn.semi[K][1]) + ", " + fmt("%.2f", c.drawn.semi[K][2]) + " Mpc";
        } else {
            M = view3d::sphere_matrix(mark);
            r = mark;
            label = "void " + std::to_string(k) + " · no ellipsoid (its centre)";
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
    v3_->selected = int(row);
    v3_->update();
    fill_list();
    buttons();
}

void View3DPanel::close_up(std::optional<int64_t> row) {
    const auto vs = voids ? voids() : std::nullopt;
    const auto c = context ? context() : std::nullopt;
    if (!vs || !row || !shown_ || !c || !c->out) return;
    const auto& cat = *vs->cat;
    const size_t K = size_t(*row);
    if (K >= cat.size()) return;
    const ex::OutputSet& o = *c->out;
    const double reach = vs->ellipsoids && cat.drawn.ok[K] ? cat.drawn.semi[K][0] : cat.r_v[K];
    double r = vs->ellipsoids ? cat.drawn.r[K] : cat.r_v[K];
    if (!std::isfinite(r)) r = reach;
    if (!std::isfinite(r)) return;
    const auto len = o.length(), L = o.lo();
    const double cell = std::min({len[0], len[1], len[2]}) / double(o.n);
    const auto [lo, hi] = view3d::close_up_window(cat.centres[K], r, cell, cat.box, std::isfinite(reach) ? reach : 0.0);
    if (!close_) box_index_ = index_;
    double small = cat.r_v[K];                         // the void's smallest radius: where its shells start
    if (vs->ellipsoids && cat.drawn.ok[K])
        small = std::min({cat.drawn.semi[K][0], cat.drawn.semi[K][1], cat.drawn.semi[K][2]});
    close_ = Close{*row, cat.centres[K], lo, hi, small};
    for (int a = 0; a < 3; a++) {
        const int64_t i = int64_t(std::floor((cat.centres[K][size_t(a)] - L[size_t(a)]) / (len[size_t(a)] / double(o.n))));
        index_[size_t(a)] = ((i % o.n) + o.n) % o.n;
    }
    select(*row);
    v3_->fly_to(lo, hi);
    request();
    buttons();
}

void View3DPanel::whole_box() {
    const auto c = context ? context() : std::nullopt;
    if (!close_ || !c || !c->out) return;
    close_.reset();
    index_ = box_index_;
    const auto [lo, hi] = window(*c->out);
    v3_->fly_to(lo, hi);
    request();
    buttons();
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
        parts.push_back("value = " + fmt("%.5g", pt->value));
    }
    if (row && void_text) parts.push_back(void_text(*row, true));
    std::string t;
    for (const auto& p : parts) t += (t.empty() ? "" : "      ") + p;
    view_->readout->setText(qs(t.empty() ? " " : t));
}

// ------------------------------------------------------------------------------------------------- state, tests
json::object View3DPanel::state() const {
    return {{"view3d_style", ss(style_->currentData().toString())}, {"view3d_persp", persp_->isChecked()},
            {"view3d_opacity", plane_opacity_->value()}, {"view3d_detail", detail_->currentData().toInt()},
            {"vol3d_opacity", opacity_->value()}, {"vol3d_shade", shade_->isChecked()}};
}

void View3DPanel::restore_state(const json::object& d) {
    auto num = [&](const char* k) -> std::optional<int> {
        const json::value* v = d.if_contains(k);
        if (!v) return std::nullopt;
        if (v->is_int64()) return int(v->as_int64());
        if (v->is_double()) return int(v->as_double());
        return std::nullopt;
    };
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
    if (style_->currentIndex() != before) style_changed();
    apply_tf();
}

QWidget* View3DPanel::widget(const std::string& name) const {
    if (name == "toggle") return toggle_;
    if (name == "reset") return reset_;
    if (name == "style") return style_;
    if (name == "persp") return persp_;
    if (name == "detail") return detail_;
    if (name == "opacity") return plane_opacity_;
    if (name == "lo") return lo_;
    if (name == "hi") return hi_;
    if (name == "vol_opacity") return opacity_;
    if (name == "shade") return shade_;
    if (name == "void") return void_;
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
        if (busy_) {
            QThread::msleep(5);
            continue;
        }
        if (!shown_) return true;
        if (!volume_style()) return res_ != nullptr;
        if (!res_) {
            // no volume: a message that says why (not 'averaging the grid…' before the request has started)
            if (!v3_->volume() && !v3_->message.isEmpty() && !v3_->message.endsWith(QChar(0x2026)) && !busy_ &&
                t.elapsed() > 200)
                return true;
            continue;
        }
        v3_->repaint();
        if (v3_->volume_settled()) return true;
        QThread::msleep(5);
    }
    return false;
}

json::object View3DPanel::dump() const {
    json::object d{{"shown", shown_}, {"style", ss(style_->currentData().toString())}, {"busy", busy_},
                   {"title", ss(view_->title->text())}, {"state", ss(state_->text())}, {"gpu_line", ss(gpu_->text())},
                   {"message", ss(v3_->message)}, {"drawn_by", v3_->drawn_by()}, {"close", close_.has_value()},
                   {"perspective", v3_->cam.perspective}, {"settled", v3_->volume_settled()}};
    if (res_ && res_->prep) {
        const auto& p = *res_->prep;
        d["volume"] = json::object{{"shape", json::array{p.shape[0], p.shape[1], p.shape[2]}},
                                   {"cells", json::array{p.cells[0], p.cells[1], p.cells[2]}},
                                   {"qrange", json::array{p.qrange.first, p.qrange.second}},
                                   {"detail", res_->req.detail}, {"note", res_->req.note},
                                   {"computed", vol::computed_field(*res_->req.c.out, res_->req.c.field)},
                                   {"last_ms", v3_->last_volume_ms()}};
    }
    if (res_ && res_->prep && shells_) {
        const auto& sp = *shells_;
        json::object sh{{"side", sp.side}, {"levels", json::value_from(sp.levels)}, {"values", json::value_from(sp.values)},
                        {"alpha", json::value_from(sp.alpha)}, {"spacing", sp.spacing}, {"region", shell_region_},
                        {"tooltip", ss(view_->colorbar->toolTip())}};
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
        if (close_ && shell_cache_.edge) sh["edge"] = *shell_cache_.edge;
        if (const auto& k = v3_->shell_key) {
            json::array items;
            for (const auto& [c, t] : k->items) items.push_back(json::array{ss(t), ss(c.name())});
            sh["key"] = json::object{{"head", ss(k->head)}, {"items", items}};
        }
        d["shells"] = sh;
    } else if (res_ && res_->prep) {
        d["shells_tooltip"] = ss(view_->colorbar->toolTip());
    }
    if (tf_) d["tf"] = json::object{{"lo", tf_->lo}, {"hi", tf_->hi}, {"opacity", opacity_value()}, {"shade", shade_->isChecked()}};
    if (res_ && !res_->prep) {
        json::array pl;
        json::array lines;                                // per plane: per level (polylines, points)
        for (const auto& p : res_->planes) {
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
        if (res_->marks_of) d["plane_levels"] = json::value_from(*res_->marks_of);
        d["vrange"] = json::array{res_->vrange.first, res_->vrange.second};
    }
    if (const auto& v = v3_->voids()) {
        d["voids"] = int64_t(v->centres.size());
        std::set<int> distinct(v->rows.begin(), v->rows.end());
        d["void_rows"] = int64_t(distinct.size());
        json::array places;                               // (row, x, y, z): every place a void is drawn
        for (size_t i = 0; i < v->centres.size() && i < v->rows.size(); i++)
            places.push_back(json::array{v->rows[i], v->centres[i][0], v->centres[i][1], v->centres[i][2]});
        d["void_places"] = places;
        d["window"] = json::array{json::array{res_ ? res_->lo[0] : 0.0, res_ ? res_->lo[1] : 0.0, res_ ? res_->lo[2] : 0.0},
                                  json::array{res_ ? res_->hi[0] : 0.0, res_ ? res_->hi[1] : 0.0, res_ ? res_->hi[2] : 0.0}};
    }
    if (v3_->selected) d["selected"] = *v3_->selected;
    d["lo"] = json::array{v3_->lo()[0], v3_->lo()[1], v3_->lo()[2]};
    d["hi"] = json::array{v3_->hi()[0], v3_->hi()[1], v3_->hi()[2]};
    return d;
}

void View3DPanel::save_png(const std::string& path, int side) {
    if (side <= 0) side = kSaveSide;
    const double k = std::max(1.0, std::min<double>(side, kSaveMax) / std::max({v3_->width(), v3_->height(), 1}));
    std::vector<QImage> parts;
    auto grab = [&](QWidget* w) {
        QImage img(int(std::lround(w->width() * k)), int(std::lround(w->height() * k)), QImage::Format_ARGB32_Premultiplied);
        img.setDevicePixelRatio(k);
        img.fill(view_->palette().window().color());
        w->render(&img);
        return img;
    };
    if (!view_->title->isHidden()) parts.push_back(grab(view_->title));
    parts.push_back(v3_->render_at(k));
    if (!view_->colorbar->isHidden()) parts.push_back(grab(view_->colorbar));
    int W = 0, H = 0;
    for (auto& im : parts) {
        im.setDevicePixelRatio(1.0);
        W = std::max(W, im.width()), H += im.height();
    }
    QImage out(W, H, QImage::Format_ARGB32_Premultiplied);
    out.fill(view_->palette().window().color());
    QPainter p(&out);
    int y = 0;
    for (const auto& im : parts) {
        p.drawImage(0, y, im);
        y += im.height();
    }
    p.end();
    if (!out.save(qs(path))) throw std::runtime_error("could not write " + path);
}

}  // namespace lamina::app
