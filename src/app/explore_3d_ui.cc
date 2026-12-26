// The Explore tab's 3D page (explore_3d_ui.h; explore_3d.py's View3DMixin).
#include "explore_3d_ui.h"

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

#include "../analysis/explore_contours.h"
#include "../analysis/explore_slice.h"
#include "../analysis/explore_view.h"
#include "../analysis/machine.h"
#include "../analysis/util.h"
#include "../memory_budget.h"
#include "explore_canvas.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "explore_voids_ui.h"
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

std::string sentence(std::string t) {
    if (!t.empty() && t[0] >= 'a' && t[0] <= 'z') t[0] = char(t[0] - 'a' + 'A');
    return t;
}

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
}  // namespace

struct Request3D {
    Ctx3D c;
    std::string style;
    int detail = vol::kDefaultDetail, want = vol::kDefaultDetail;
    std::string note;
    std::string asked, stored_why;       // the map's derivative; why the volume is of the stored one instead
    view3d::V3 lo{}, hi{};
    std::array<int64_t, 3> index{};
    std::array<bool, 3> shown{true, true, true};
    std::string vkey;
    ps::Request preset;                  // (id '': the map's field)
    std::optional<std::pair<int64_t, std::string>> closed;       // the void closed up on, of which catalogue
};

struct Result3D {
    Request3D req;
    std::shared_ptr<const ps::Built> built;      // a preset's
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
    const double sigma = o.smooth_cells(q.c.smooth_mpc);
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
        if ((res_ && !(res_->built && !res_->req.preset.walls)) || busy_) return;
        if (want_voids) want_voids(false);       // the same one again, which could not be shown: tried again
        request();
    });
    row->addWidget(preset_, 1);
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
        request();
    });
    sr->addWidget(smoothing_);
    sr->addStretch(1);
    smoothing_box_->setVisible(false);
    v->addWidget(smoothing_box_);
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
    ticker_ = new QTimer(this);
    ticker_->setInterval(200);
    connect(ticker_, &QTimer::timeout, this, [this] {
        if (!busy_ || !progress_) {
            ticker_->stop();
            return;
        }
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
    back_->setEnabled(shown_ && close_.has_value());
    reset_->setEnabled(shown_);
    if (const bool on = ranged(); lo_box_->isEnabled() != on) {
        for (QWidget* w : std::initializer_list<QWidget*>{lo_, hi_, lo_box_, hi_box_, default_}) w->setEnabled(on);
        for (QSlider* s : {lo_, hi_}) s->setToolTip(on ? kRangeTip : kNoRange);
        default_->setToolTip(on ? kResetTip : kNoRange);
        range_texts(true);
    }
    seen_->setVisible(ranged());
    const bool gpu = VolumeGpu::get() && v3_->gpu_note().empty();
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
            refit_ = true;
            view_->canvas->setVisible(false);
            v3_->setVisible(true);
            view_->readout->setText(" ");
            v3_->message = volume_style() ? "Reading the grid…" : "Reading the planes…";
            if (map_left) map_left();
            follow();
        } else {
            shown_ = false;
            if (want_voids) want_voids(false);
            drop_request();
            v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
            res_.reset();
            say("");
            v3_->setVisible(false);
            view_->canvas->setVisible(true);
            view_->readout->setText(" ");
            if (map_back) map_back();
        }
    }
    buttons();
}

std::optional<std::pair<Ctx3D, int>> View3DPanel::drawn() const {
    if (!shown_ || !res_) return std::nullopt;
    return std::pair{res_->req.c, res_->prep ? res_->req.detail : 0};
}

std::vector<std::string> View3DPanel::preset_drawn() const {
    const auto* p = shown_ && res_ && res_->built ? ps::find(res_->req.preset.id) : nullptr;
    if (!p) return {};
    std::string name = p->name;
    name.erase(std::remove(name.begin(), name.end(), ','), name.end());
    std::vector<std::string> out{name};
    if (res_->built->smoothing > 0) out.push_back("smooth" + fmt("%g", res_->built->smoothing) + "Mpc");
    if (const auto& c = res_->req.closed) {
        const auto vs = voids ? voids() : std::nullopt;
        out.push_back(!vs || vs->key == c->second ? "void" + std::to_string(c->first) : "close-up");
    }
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
    auto* model = qobject_cast<QStandardItemModel*>(preset_->model());
    for (int j = 1; j < preset_->count(); j++) {
        const auto* p = ps::find(ss(preset_->itemData(j).toString()));
        const std::string why = ps::why_not(p->id, o, chosen, roots);
        preset_->setItemText(j, qs(p->name + (why.empty() ? "" : " (" + why + ")")));
        if (model && model->item(j)) model->item(j)->setEnabled(why.empty());
    }
}

bool View3DPanel::fits(const std::shared_ptr<const ex::OutputSet>& o) const {
    const auto [chosen, roots] = o && ics ? ics(*o) : std::pair<std::string, std::vector<std::string>>{};
    return preset().empty() || ps::why_not(preset(), o, chosen, roots).empty();
}

// the preset's picture is still there, the sliders are the map's field's again
bool View3DPanel::left_behind() const { return res_ && res_->built && !own_; }

bool View3DPanel::ranged() const { return shown_ && tf_ && res_ && res_->prep && !left_behind(); }

void View3DPanel::own_look(bool keep) {
    if (keep == own_.has_value()) return;
    if (keep) {
        own_ = Look{opacity_->value(), shade_->isChecked(), tf_};
        return;
    }
    const QSignalBlocker a(opacity_), b(shade_);
    opacity_->setValue(own_->opacity);
    shade_->setChecked(own_->shade);
    tf_ = own_->tf;
    own_.reset();
    if (!shown_) apply_tf();
}

void View3DPanel::leave_preset() {
    if (preset().empty()) return;
    {
        const QSignalBlocker b(preset_);
        preset_->setCurrentIndex(0);
    }
    preset_was_.clear();
    own_look(false);
    smoothing_box_->setVisible(false);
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
    if (was && was->close_up && close_) {        // back from its close-up
        close_.reset();
        index_ = box_index_;
        refit_ = true;
    }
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
    ps::Request r;
    r.id = preset();
    r.out = o;
    std::tie(r.lo, r.hi) = window(*o);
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
    v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
    res_.reset();
    v3_->message = qs(sentence(why));
    say("");
    if (const auto* p = ps::find(q.preset.id.empty() ? preset() : q.preset.id); p && q.c.out) {
        Ctx3D c = q.c;
        c.label = p->name, c.component.clear();
        title(c, "");
        view_->colorbar->clear();
        view_->colorbar->setToolTip(QString());
    }
    v3_->update();
}

// why there are no voids yet, in the words of the 3D view: there is no tick here
std::string View3DPanel::void_words() const {
    std::string t = void_state ? void_state() : "";
    if (t.empty()) return "finding the voids…";
    if (const size_t at = t.find(": tick"); at != std::string::npos) t = t.substr(0, at) + ": choose the preset again";
    return t;
}

void View3DPanel::request() {
    if (!shown_ || !context) return;
    const auto c = context();
    if (!c || !c->out || c->field.empty()) return;
    auto q = std::make_shared<Request3D>();
    q->c = *c;
    q->style = volume_style() ? "volume" : "planes";
    std::tie(q->lo, q->hi) = window(*c->out);
    if (close_) q->closed = {close_->row, close_->key};
    q->index = index_;
    for (int a = 0; a < 3; a++) q->shown[size_t(a)] = axes_[size_t(a)]->isChecked();
    const auto* p = ps::find(preset());
    auto cannot = [&](const std::string& why) {
        drop_request();
        say_nothing(why, *q);
    };
    if (p) {
        q->preset = preset_request(c->out);
        const std::string why_not = ps::why_not(p->id, c->out, q->preset.ics, q->preset.ic_roots);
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
        if (p->close_up) {                       // the void closed up on, else the one inspected, else the largest
            const auto vs = voids();
            std::optional<int64_t> row;
            if (close_ && close_->key == vs->key) {
                if (!close_->one) row = close_->row;         // (in the preset's own window)
            } else {
                if (close_) index_ = box_index_, close_.reset();     // (of another catalogue)
                row = vs->picked;
                if (!row)
                    if (const auto top = ps::largest_voids(*vs->cat, 1); !top.empty()) row = top[0];
                if (!row) {
                    cannot("no voids here");
                    return;
                }
            }
            if (row) {
                if (!close_up(row)) cannot("no voids here");         // (else it has asked again, with its window)
                return;
            }
        }
        q->want = detail_->currentData().toInt();
        std::tie(q->detail, q->note) = detail_for(*c->out, q->lo, q->hi);
        q->preset.detail = q->detail;
        q->c.label = p->name, q->c.component.clear(), q->c.cmap.clear(), q->c.gradient = "stored";
        q->c.symmetric = q->c.contours = false, q->c.log = true;
        auto there = [&] {                       // shown or on its way
            q->vkey = ps::key_of(q->preset);
            if (res_ && res_->req.vkey == q->vkey && res_->prep) {
                if (busy_) drop_request();
                if (!tf_ || tf_->of != "preset|" + q->preset.id) volume_shown();     // (back before the map's field was there)
                else apply_tf();
                return true;
            }
            return under_way(q->vkey);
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
        if (res_ && res_->req.vkey == q->vkey && res_->prep) {      // the volume shown: recoloured only
            res_->req.c.cmap = c->cmap;
            res_->req.c.contours = c->contours;
            res_->req.c.contour_detail = c->contour_detail;
            res_->req.c.scalar_dataset = c->scalar_dataset;
            res_->req.note = q->note;
            res_->req.asked = q->asked, res_->req.stored_why = why;
            if (busy_) drop_request();
            apply_tf();
            return;
        }
        if (under_way(q->vkey)) return;
    }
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

// the volume of this key is being made, or is next
bool View3DPanel::under_way(const std::string& vkey) const {
    const Request3D* q = waiting_ ? waiting_.get() : inflight_.get();
    return busy_ && q && q->style == "volume" && q->vkey == vkey;
}

void View3DPanel::start(std::shared_ptr<Request3D> q) {
    const uint64_t serial = ++serial_;
    auto prog = std::make_shared<vol::Progress>();
    progress_ = prog;
    inflight_ = q;
    busy_ = true;
    if (q->style == "volume") ticker_->start();
    running_ = true;
    worker_ = std::thread([this, q, prog, serial] {
        std::shared_ptr<Result3D> r;
        std::string why;
        bool cancelled = false;
        try {
            if (!q->preset.id.empty()) {
                r = std::make_shared<Result3D>();
                r->req = *q;
                r->built = ps::build(q->preset, prog.get());
                r->prep = r->built->volume;
                r->req.c.log = r->prep->log;
                r->lo = r->prep->lo, r->hi = r->prep->hi;
            } else if (q->style == "volume") {
                r = std::make_shared<Result3D>();
                r->req = *q;
                const bool fitted = !ex::named_colours(q->c.cmap);
                auto p = vol::prepared_hit(*q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, q->c.log,
                                           q->c.gradient, fitted);
                if (!p) {
                    const auto avg = vol::average_window(q->c.out, q->c.field, q->c.component, q->lo, q->hi, q->detail, prog.get(),
                                                         q->c.gradient);
                    prog->set_stage("colouring");
                    p = vol::prepare(avg, q->c.log, prog.get(), fitted);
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
        return;
    }
    v3_->message = qs("Could not read the " + std::string(volume ? "volume" : "planes") + ": " + why);
    if (volume) {
        v3_->set_volume(nullptr, v3_->lo(), v3_->hi());
        res_.reset();
    } else {
        v3_->set_scene({}, v3_->lo(), v3_->hi());
    }
    say("");
}

void View3DPanel::served(uint64_t serial, std::shared_ptr<Result3D> r) {
    if (serial != serial_) return;
    busy_ = false;
    ticker_->stop();
    const auto c = context ? context() : std::nullopt;
    if (!shown_ || !c || !c->out || c->out->root != r->req.c.out->root || r->req.style != (volume_style() ? "volume" : "planes") ||
        r->req.preset.id != preset() || (r->req.preset.id.empty() && r->req.c.field != c->field))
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
    view_->title->setText(qs(title_words(c, true, false)));
}

std::string View3DPanel::title_words(const Ctx3D& c, bool html, bool output) const {
    std::string t = c.label + ex::component_suffix(c.component);
    if (html) t = "<b>" + t + "</b>";
    if (output && c.out) {                       // (as the figure grid names its panels)
        const ex::OutputSet& o = *c.out;
        const QString who = qs(o.sim.empty() ? std::filesystem::path(o.dir).filename().generic_string() : o.sim);
        t += " · " + ss(html ? who.toHtmlEscaped() : who);
        if (o.redshift) t += " · z = " + save::num(*o.redshift);
    }
    return t + " · 3D" + (closed_named() ? " · void " + std::to_string(close_->row) : close_ ? " · close-up" : "") +
           (planes_said_.empty() ? "" : " · " + planes_said_);
}

std::string View3DPanel::save_title(bool html) const { return res_ ? title_words(res_->req.c, html, true) : ""; }

void View3DPanel::volume_shown() {
    const auto& r = *res_;
    const auto& q = r.req;
    const ps::Built* b = r.built.get();
    v3_->set_shapes(b ? b->scene : nullptr);
    v3_->set_volume(r.prep, r.lo, r.hi);
    bool fresh = false;                          // (a range of its own: what is typed in the boxes was of another)
    const std::string of = b ? "preset|" + q.preset.id : q.c.field + "|" + q.c.out->gradient_family(q.c.field, q.c.gradient) + "|" + q.c.component + "|" + (q.c.log ? "log" : "lin") + "|" + (q.c.symmetric ? "sym" : "");
    if (!tf_ || tf_->of != of) {
        const auto kept = ranges_.find(of);
        tf_ = Tf{of, 0, 1};
        fresh = true;
        if (kept != ranges_.end()) std::tie(tf_->lo, tf_->hi) = kept->second;
        else tf_whole();
        if (b) {
            const QSignalBlocker s1(opacity_), s2(shade_);
            opacity_->setValue(opacity_position(b->look.opacity));
            shade_->setChecked(b->look.shade);
        }
    }
    sliders();
    range_texts(fresh || !(lo_box_->hasFocus() || hi_box_->hasFocus()));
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
        if (!res_->built) ranges_[tf_->of] = {tf_->lo, tf_->hi};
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
    if (!tf_ || !res_ || !res_->prep) {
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
    if (!res_->built) ranges_[tf_->of] = {tf_->lo, tf_->hi};        // (a preset starts with its own)
    range_texts(true);
    apply_tf();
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
    if (!res_ || !res_->prep || !tf_) return;
    const ps::Built* b = res_->built.get();
    tf_whole();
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
    if (!res_ || !res_->prep || !tf_) return;
    if (own_ && !res_->built) own_ = Look{opacity_->value(), shade_->isChecked(), tf_};   // (a preset chosen, not there yet)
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
        for (const auto& m : b->key) k.items.emplace_back(QColor(m.rgb[0], m.rgb[1], m.rgb[2]), qs(m.text));
        if (!k.items.empty()) v3_->shell_key = k;
        std::array<uint8_t, 768> lut{};
        auto fill = [&](const std::vector<std::array<uint8_t, 3>>& c) {
            for (size_t i = 0; i < 768; i++) lut[i] = c[i / 3][i % 3];
        };
        if (b->bar) {
            fill(b->bar->colours);
            view_->colorbar->set(lut, b->bar->lo, b->bar->hi, qs(screen_bar_label(b->bar->label, b->bar->log)), b->bar->log);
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
    if (shown_) {
        v3_->message = volume ? "Reading the grid…" : "Reading the planes…";
        res_.reset();
        request();
    }
    v3_->update();
}

// ---------------------------------------------------------------------------------------------------- the voids
void View3DPanel::voids_changed() {
    if (const auto* p = ps::find(preset()); p && p->voids && shown_) request();     // (a preset waiting for them)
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

void View3DPanel::fill_list() {
    const auto vs = voids ? voids() : std::nullopt;
    const std::string none = !(vs && !vs->rows.empty()) && void_state ? void_state() : "";
    std::string key = vs ? vs->key + "|" + (vs->ellipsoids ? "e" : "s") + "|" + std::to_string(vs->rows.size()) : "";
    key += "|" + none;
    if (key == list_key_ && void_->count()) {
        const int j = vs && vs->picked ? void_->findData(qlonglong(*vs->picked)) : 0;
        void_->setCurrentIndex(std::max(j, 0));
        return;
    }
    list_key_ = key;
    std::string longest = none;
    void_->blockSignals(true);
    void_->clear();
    if (!vs) {
        void_->addItem(qs(none));
    } else {
        const auto& c = *vs->cat;
        const auto& radius = vs->ellipsoids ? c.drawn.r : c.r_v;
        const std::string name = vs->ellipsoids ? "R_ell" : "R_v";
        std::vector<int64_t> rows = vs->rows;
        std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) {
            const double ra = std::isfinite(radius[size_t(a)]) ? radius[size_t(a)] : -1, rb = std::isfinite(radius[size_t(b)]) ? radius[size_t(b)] : -1;
            return ra > rb;
        });
        void_->addItem(rows.empty() ? qs(none) : QString("%1 voids: choose one").arg(rows.size()));
        for (int64_t k : rows) {
            const double r = radius[size_t(k)];
            std::string t = "void " + std::to_string(k) + " · " + (std::isfinite(r) ? name + " " + fmt("%.2f", r) + " Mpc" : "no ellipsoid");
            if (std::isfinite(c.delta[size_t(k)])) t += " · " + ex::depth_text(c.delta[size_t(k)]);
            void_->addItem(qs(t), qlonglong(k));
            if (t.size() > longest.size()) longest = t;
        }
        const int j = vs->picked ? void_->findData(qlonglong(*vs->picked)) : 0;
        void_->setCurrentIndex(std::max(j, 0));
    }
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
    const double reach = vs->ellipsoids && cat.drawn.ok[K] ? cat.drawn.semi[K][0] : cat.r_v[K];
    const auto* p = shown_ ? ps::find(preset()) : nullptr;
    const bool one = p && p->close_up;
    double r = one ? ps::void_radius(cat, row) : vs->ellipsoids ? cat.drawn.r[K] : cat.r_v[K];
    if (!std::isfinite(r)) r = reach;
    if (!std::isfinite(r)) return std::nullopt;
    const auto len = o.length(), L = o.lo();
    const double cell = std::min({len[0], len[1], len[2]}) / double(o.n);
    auto [lo, hi] = view3d::close_up_window(cat.centres[K], r, cell, cat.box, std::isfinite(reach) ? reach : 0.0);
    if (one) {
        const double half = std::min(kOneVoidReach * r, 0.5 * len[0]);
        for (size_t a = 0; a < 3; a++) lo[a] = cat.centres[K][a] - half, hi[a] = cat.centres[K][a] + half;
    }
    if (!o.wraps())                                    // nothing lies beyond the box's faces
        for (size_t a = 0; a < 3; a++) lo[a] = std::max(lo[a], L[a]), hi[a] = std::min(hi[a], L[a] + len[a]);
    return std::pair{lo, hi};
}

bool View3DPanel::close_up(std::optional<int64_t> row) {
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
    double small = cat.r_v[K];                         // the void's smallest radius: where its shells start
    if (vs->ellipsoids && cat.drawn.ok[K])
        small = std::min({cat.drawn.semi[K][0], cat.drawn.semi[K][1], cat.drawn.semi[K][2]});
    close_ = Close{*row, cat.centres[K], lo, hi, small, vs->key, one};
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
        parts.push_back(ex::is_class_part(res_->req.c.component)
                            ? ex::class_words(pt->value, res_->req.c.component, 3) : "value = " + fmt("%.5g", pt->value));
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
    return {{"view3d_preset", preset()}, {"view3d_smoothing", smooth},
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
    if (name == "smoothing") return smoothing_;
    if (name == "persp") return persp_;
    if (name == "detail") return detail_;
    if (name == "opacity") return plane_opacity_;
    if (name == "lo") return lo_;
    if (name == "hi") return hi_;
    if (name == "lo_box") return lo_box_;
    if (name == "hi_box") return hi_box_;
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
                   {"perspective", v3_->cam.perspective}, {"settled", v3_->volume_settled()},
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
    if (res_ && res_->built) {
        const auto& b = *res_->built;
        json::array key;
        for (const auto& m : b.key) key.push_back(json::value(m.text));
        json::object o{{"id", res_->req.preset.id}, {"key", key}, {"note", b.note}, {"field", b.field}};
        if (b.bar) o["bar"] = json::array{b.bar->label, b.bar->lo, b.bar->hi};
        if (b.scene)
            o["shapes"] = json::array{b.scene->mesh.triangles(), int64_t(b.scene->lines.size()), int64_t(b.scene->balls.size())};
        d["built"] = o;
    }
    if (res_ && res_->prep) {
        const auto& p = *res_->prep;
        d["volume"] = json::object{{"shape", json::array{p.shape[0], p.shape[1], p.shape[2]}},
                                   {"cells", json::array{p.cells[0], p.cells[1], p.cells[2]}},
                                   {"qrange", json::array{p.qrange.first, p.qrange.second}},
                                   {"detail", res_->req.detail}, {"note", res_->req.note},
                                   {"computed", vol::computed_field(*res_->req.c.out, res_->req.c.field, res_->req.c.gradient)},
                                   {"last_ms", v3_->last_volume_ms()}};
    }
    if (res_ && res_->prep && shells_) {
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
        if (close_ && shell_cache_.edge) sh["edge"] = *shell_cache_.edge;
        if (const auto& k = v3_->shell_key) {
            json::array items;
            for (const auto& [c, t] : k->items) items.push_back(json::array{ss(t), ss(c.name())});
            sh["key"] = json::object{{"head", ss(k->head)}, {"items", items}};
        }
        d["shells"] = sh;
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
    d["void_first"] = ss(void_->itemText(0));
    d["lo"] = json::array{v3_->lo()[0], v3_->lo()[1], v3_->lo()[2]};
    d["hi"] = json::array{v3_->hi()[0], v3_->hi()[1], v3_->hi()[2]};
    return d;
}

bool View3DPanel::has_bar() const { return !view_->colorbar->isHidden() && view_->colorbar->range(); }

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
        parts.push_back(grab(&head));
    }
    parts.push_back(v3_->render_at(k));
    if (o.at("colorbar").as_bool() && has_bar()) {
        view_->colorbar->show_label(o.at("colorbar_label").as_bool());
        parts.push_back(grab(view_->colorbar));
        view_->colorbar->show_label(true);
    }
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
    if (!out.save(qs(path))) throw std::runtime_error("cannot write " + path);
}

}  // namespace lamina::app
