// The Explore tab's 3D page (explore_3d_ui.h): its rows, shown and left, and what it says.
#include "explore_3d_ui.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QObject>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QString>
#include <QTimer>
#include <QVBoxLayout>
#include <QVariant>
#include <QWidget>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "app_style.h"
#include "explore_3d_make.h"
#include "explore_3d_shells.h"
#include "explore_3d_voids.h"
#include "explore_canvas.h"
#include "explore_colour_bar.h"
#include "explore_missing.h"
#include "explore_rows.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "explore_tables.h"
#include "quiet_work.h"
#include "text.h"
#include "view3d_ui.h"
#include "volume_rhi.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace vol = lamina::explore::vol;
namespace ps = lamina::explore::presets;

namespace {

const char* kViewTip = "Drag turns, wheel or pinch zooms, two fingers move; double-click approaches a void or cluster";
const char* kStyleTip = "Planes: the map's slice and two planes across it";
const char* kRangeTip = "Transparent below the low end";
const char* kResetTip = "Also resets the opacity";
const char* kOpacityTip = "Opacity at the high end of the range";

}  // namespace

View3DPanel::View3DPanel(QFormLayout* page, ExploreView* view, QWidget* owner)
    : QObject(owner), view_(view), v3_(view->view3d), owner_(owner), form_(page), shell_work_(std::make_unique<ShellWork3D>()) {
    build();
    v3_->on_hover = [this](double x, double y) { hover(x, y); };
    v3_->on_click = [this](double x, double y) {
        if (auto row = row_at(x, y); row && !clusters()) select(*row);
    };
    v3_->on_double = [this](double x, double y) {
        const auto row = row_at(x, y);
        if (row && clusters()) cluster_->setCurrentIndex(*row);
        else if (row) close_up(*row);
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

void View3DPanel::build() {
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
    form_->addRow("Shown as", wrap_row({style_, reset_}));
    form_->addRow("", persp_);
    auto* row = new WrapRow;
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
    for (QPushButton* b : {reset_, static_cast<QPushButton*>(missing_)}) b->setMinimumWidth(std::max(reset_->sizeHint().width(), missing_->sizeHint().width()));
    form_->addRow("Preset", row);
    void_ = VoidMenu::combo();
    void_->setPlaceholderText("Close-up");       // (on a void of another catalogue than the menu's)
    void_->installEventFilter(this);
    connect(void_, qOverload<int>(&QComboBox::activated), this, [this](int j) {
        const QVariant d = void_->itemData(j);
        const int64_t k = d.toLongLong();
        if (d.isValid() && k == VoidMenu::kWhole) {
            whole_box();
        } else if (d.isValid()) {
            if (const auto c = context ? context() : std::nullopt; c && c->out) voids_of_ = c->out->root;       // (whatever the preset)
            if (!shown_) show(true);
            if (k == VoidMenu::kFind) {
                if (voids_stopped && voids_stopped()) find_voids();
                want();
                voids_noted();
            } else {
                close_up(k);
            }
        }
        fill_list();
    });
    form_->addRow("Void", void_);
    cluster_ = new QComboBox;
    cluster_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    cluster_->setMinimumContentsLength(18);
    cluster_->addItem("Whole box");
    connect(cluster_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int j) {
        cluster_n_ = std::max(j, 0);
        request();
    });
    form_->addRow("Cluster", cluster_);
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
    form_->addRow("Smoothing", smoothing_);
    later_ = new QComboBox;
    connect(later_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int j) {
        later_of_ = j == 0 ? "" : ss(later_->currentData().toString());
        request();
    });
    form_->addRow("Later", later_);
    for (QWidget* w : std::initializer_list<QWidget*>{smoothing_, cluster_, later_}) form_->setRowVisible(w, false);

    const auto rows = [this](std::vector<int>& of, const QString& label, auto* field) {
        form_->addRow(label, field);
        of.push_back(form_->rowCount() - 1);
    };
    row = new WrapRow;
    for (int a = 0; a < 3; a++) {
        axes_[size_t(a)] = new QCheckBox(kAxes[a]);
        axes_[size_t(a)]->setChecked(true);
        connect(axes_[size_t(a)], &QCheckBox::toggled, this, [this] { request(); });
        row->addWidget(axes_[size_t(a)]);
    }
    rows(planes_rows_, "Normal to", row);
    plane_opacity_ = new QSpinBox;
    plane_opacity_->setRange(10, 100);
    plane_opacity_->setSingleStep(10);
    plane_opacity_->setValue(90);
    plane_opacity_->setSuffix("%");
    connect(plane_opacity_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int val) {
        v3_->plane_opacity = val / 100.0;
        v3_->update();
    });
    rows(planes_rows_, "Opacity", plane_opacity_);
    detail_ = new QComboBox;
    for (int d : vol::kDetails) detail_->addItem(QString::number(d) + QString::fromUtf8("³"), d);
    detail_->setCurrentIndex(detail_->findData(vol::kDefaultDetail));
    connect(detail_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { request(); });
    rows(volume_rows_, "Detail", detail_);

    lo_ = new QSlider(Qt::Horizontal), hi_ = new QSlider(Qt::Horizontal);
    lo_box_ = new QLineEdit, hi_box_ = new QLineEdit;
    for (const bool top : {false, true}) {
        QSlider* s = top ? hi_ : lo_;
        QLineEdit* box = top ? hi_box_ : lo_box_;
        s->setRange(0, 1000);
        s->setValue(top ? 1000 : 0);
        s->setToolTip(kRangeTip);
        box->setFixedWidth(QFontMetrics(box->font()).horizontalAdvance("-0.00000e+00") + 2 * sizes::kField + 4);
        connect(s, &QSlider::valueChanged, this, [this, s] { tf_moved(s); });
        connect(box, &QLineEdit::editingFinished, this, [this] { range_typed(); });
        row = new WrapRow;
        row->addWidget(s, 1);
        row->join();
        row->addWidget(box);
        rows(volume_rows_, top ? "Range to" : "Range from", row);
    }
    row = new WrapRow;
    opacity_ = new QSlider(Qt::Horizontal);
    opacity_->setRange(0, 100);
    opacity_->setValue(opacity_position(vol::kDefaultOpacity));
    opacity_->setToolTip(kOpacityTip);
    connect(opacity_, &QSlider::valueChanged, this, [this] {
        apply_tf();
    });
    opacity_text_ = new QLabel;
    opacity_text_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    opacity_text_->setFixedWidth(lo_box_->width());              // (the three sliders end under each other)
    row->addWidget(opacity_, 1);
    row->join();
    row->addWidget(opacity_text_);
    rows(volume_rows_, "Opacity", row);
    row = new WrapRow;
    shade_ = new QCheckBox("Shading");
    connect(shade_, &QCheckBox::toggled, this, [this] { apply_tf(); });
    row->addWidget(shade_);
    default_ = new QPushButton("Reset range");
    default_->setToolTip(kResetTip);
    connect(default_, &QPushButton::clicked, this, [this] { tf_default(); });
    row->addWidget(default_);
    rows(volume_rows_, "", row);
    seen_ = new QLabel;
    seen_->setWordWrap(true);
    seen_->setStyleSheet("color: gray;");
    seen_->setVisible(false);
    form_->addRow("", seen_);

    state_ = new QLabel;
    state_->setWordWrap(true);
    state_->setVisible(false);
    form_->addRow(state_);
    gpu_ = new QLabel("Drawn by the processor: the GPU could not");
    gpu_->setWordWrap(true);
    gpu_->setStyleSheet("color: gray;");
    gpu_->setVisible(false);
    form_->addRow(gpu_);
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
    reset_->setEnabled(shown_);
    if (const bool on = ranged(); lo_box_->isEnabled() != on) {
        for (QWidget* w : std::initializer_list<QWidget*>{lo_, hi_, lo_box_, hi_box_, default_}) w->setEnabled(on);
        for (QSlider* s : {lo_, hi_}) s->setToolTip(on ? kRangeTip : kNoRange);
        default_->setToolTip(on ? kResetTip : kNoRange);
        range_texts(true);
    }
    seen_->setVisible(volume_style() && ranged());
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
            view_->colorbar->set_whole(true);
            view_->readout->setText(" ");
            v3_->message = volume_style() ? "Reading the grid…" : "Reading the planes…";
            if (map_left) map_left();
            follow();
            pick_again();
            used_ = true;
        } else {
            shown_ = false;
            want();
            forget_table();
            drop_request();
            // (the picture stays, hidden, with its volume on the GPU: 3D again is there at once. Not one that is less than
            // was asked for: tried again then)
            if (res_ && (res_->first || !res_->req.note.empty() || !res_->req.stored_why.empty())) clear();
            say("");
            v3_->setVisible(false);
            view_->canvas->setVisible(true);
            view_->colorbar->set_whole(false);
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

int64_t View3DPanel::held() const { return shown_ && v3_->volume() ? 0 : v3_->gpu_bytes(); }

int64_t View3DPanel::let_go() {
    const int64_t n = held();
    if (!shown_) clear();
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
    if (res_->built->cluster > 0) out.push_back("cluster" + std::to_string(res_->built->cluster));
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

void View3DPanel::style_changed() {
    style_note_.clear();                    // (a style picked: no note of a switch made by itself)
    const bool volume = volume_style();
    if (!volume) leave_preset();
    for (int row : planes_rows_) form_->setRowVisible(row, !volume);
    for (int row : volume_rows_) form_->setRowVisible(row, volume);
    seen_->setVisible(volume && ranged());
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

}  // namespace lamina::app
