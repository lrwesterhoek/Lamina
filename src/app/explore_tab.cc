#include "explore_tab.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <QAction>
#include <QApplication>
#include <QButtonGroup>
#include <QChar>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMetaObject>
#include <QPushButton>
#include <QRadioButton>
#include <QRectF>
#include <QSignalBlocker>
#include <QSize>
#include <QSlider>
#include <QSpinBox>
#include <QString>
#include <QTabWidget>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidget>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_flow.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/explore_zoom.h"
#include "../analysis/jobs/jobs.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/explore/presets3d.h"
#include "../analysis/explore/smoothed_cube.h"
#include "../analysis/base/util.h"
#include "app_style.h"
#include "explore_3d_ui.h"
#include "explore_ahead.h"
#include "explore_answer_ui.h"
#include "explore_answers.h"
#include "explore_caches.h"
#include "explore_canvas.h"
#include "explore_canvas_strokes.h"
#include "explore_layers.h"
#include "explore_colour_bar.h"
#include "explore_colours.h"
#include "explore_critical_ui.h"
#include "explore_flow_ui.h"
#include "explore_grid_ui.h"
#include "explore_map.h"
#include "explore_map_arrows.h"
#include "explore_map_request.h"
#include "explore_map_titles.h"
#include "explore_map_workers.h"
#include "explore_marks_ui.h"
#include "explore_outputs.h"
#include "explore_presets_ui.h"
#include "explore_previews.h"
#include "explore_rows.h"
#include "explore_saving.h"
#include "explore_server_ui.h"
#include "explore_stacks.h"
#include "explore_tables.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "phase_chart.h"
#include "quiet_work.h"
#include "text.h"
#include "view3d_ui.h"
#include "view_line.h"
#include "widgets.h"
#include "worker.h"
#include "wrap_row.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;
namespace json = boost::json;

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
    phase = new PhaseChart;
    v->addWidget(phase, 820);
    phase->hide();
    colorbar = new ColorBar;
    phase_bar = new ColorBar;
    phase_bar->hide();
    auto* bars = new QHBoxLayout;
    bars->setSpacing(0);
    bars->addWidget(colorbar, 1);
    bars->addWidget(phase_bar, 1);
    v->addLayout(bars);
    readout = new QLabel(" ");
    readout->setTextInteractionFlags(Qt::TextSelectableByMouse);
    v->addWidget(readout);
    under = new AnswerStrip;
    v->addWidget(under);
    // the colour bar right under the map and as wide as it: the canvas no taller than the picture at its width needs
    // (the room left over goes below everything), the bar's ends at the picture's edges
    v->addStretch(1);
    canvas->on_target = [this](const QRectF& t) {
        const auto span = [this](auto* w, double from, double to) { w->set_span(from + canvas->x() - w->x(), to + canvas->x() - w->x()); };
        const double wide = phase->isHidden() ? t.width() : 0.5 * t.width() - 36;      // (beside the chart's)
        span(colorbar, t.left(), t.left() + wide);
        if (!phase->isHidden()) span(phase_bar, t.right() - wide, t.right()), span(phase, t.left(), t.right());
        const int fit = canvas->fit_height();
        if (fit != canvas->maximumHeight())
            QMetaObject::invokeMethod(this, [this] { canvas->setMaximumHeight(canvas->fit_height()); },
                                      Qt::QueuedConnection);
    };
}

ExploreControls::~ExploreControls() {
    outputs_->stop();
    ahead_->end_loads();                          // (first: a z-plane read may wait for its load)
    arrow_worker_.reset();
    worker_.reset();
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
    auto* col = boxes(this);
    outputs_->build(col);
    // ---- Map
    auto* mg = new QGroupBox("Field and slice");
    auto* mf = new FormLayout(mg);
    field_ = new QComboBox;
    mf->addRow("Field", field_);
    component_ = new QComboBox;
    auto* crow = beside();
    crow->addWidget(component_, 1);
    mf->addRow("Component", crow);
    slice_form_ = mf, component_row_ = crow;
    stacks_->build(mf);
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
    waits_ = new QTimer(this);
    waits_->setInterval(100);
    connect(waits_, &QTimer::timeout, this, [this] { say_waits(); });
    stacks_->build_copies(mf);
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
    ahead_->build(trow);
    mf->addRow("Thickness", trow);
    saver_->build(mf);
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
        steps_->forget();
        presets_->preset_turned_by_hand();
        steps_->sync_line();
        if (ex::is_stack(stacks_->chosen())) stacks_->slices(stacks_->chosen());     // the stack's cells along the new axis
        sync_controls();                  // (the place in Mpc; the cells of a box with unequal sides)
        render();
    });
    connect(index_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int i) {
        if (i != slider_->value()) ahead_->slice_went(i < slider_->value() ? -1 : 1);
        slider_->blockSignals(true);
        slider_->setValue(i);
        slider_->blockSignals(false);
        if (!stacks_->shown().empty()) {
            try {
                keep_frac_ = ex::stack_fraction(stacks_->shown(), i, stacks_->axis());
            } catch (const std::exception&) {
            }
        } else if (current_ && current_->n > 0) {
            keep_frac_ = (i + 0.5) / double(current_->n);
        }
        place_sync();
        if (!building_) steps_->slice_moved();
    });
    connect(slider_, &QSlider::valueChanged, this, [this](int i) {
        if (i != index_->value()) ahead_->slice_went(i < index_->value() ? -1 : 1);
        index_->setValue(i);
    });
    connect(position_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double at) {
        if (!current_ || !current_->box) return;
        const int a = axis_->currentIndex();
        index_->setValue(int(!stacks_->shown().empty() ? ex::stack_index_at(stacks_->shown(), at, a)
                                                   : int64_t(std::floor((at - current_->lo()[size_t(a)]) / current_->cell(a)))));
        place_sync();                     // (as typed until now)
    });
    connect(thickness_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int cells) {
        thickness_->setSuffix(cells == 1 ? " cell" : " cells");
        slab_mpc_.reset();
        if (cells > 1 && current_ && current_->box) slab_mpc_ = cells * current_->cell(axis_->currentIndex(), slab_grid_shown());
        sync_controls();
        steps_->slice_moved();
    });
    // ---- the tabs
    pages_ = new PagesBox;
    auto* disp = new QWidget;
    auto* df = new FormLayout(disp);
    map_form_ = df;
    presets_->add_menu(df, "map");
    colours_->build(df);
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
    overlay_form_ = ovf;
    contours_ = new WrapCheck("Contours");
    detail_ = new QSlider(Qt::Horizontal);
    detail_->setRange(ct::kDetailMin, ct::kDetailMax);
    detail_->setValue(ct::kDetail);
    contour_count_ = new QLabel;
    contour_count_->setStyleSheet("color: gray");
    contour_count_->hide();
    auto* lrow = beside();
    for (QWidget* w : {static_cast<QWidget*>(new QLabel("fewer")), static_cast<QWidget*>(detail_),
                       static_cast<QWidget*>(new QLabel("more")), static_cast<QWidget*>(contour_count_)}) {
        lrow->addWidget(w, w == detail_ ? 1 : 0);
        detail_row_.push_back(w);
    }
    ovf->addRow(contours_, lrow);
    voids_ = new VoidsPanel(ovf, this, jobs::places().repo + "/lamina", jobs::void_cache_dir());
    tables_ = new VoidTables(this, jobs::places().repo + "/lamina");
    crit_ = new CritPanel(ovf, this, jobs::places().repo + "/lamina", jobs::lamina_cache_dir());
    flow_ = new FlowPanel(ovf, this);
    marks_ = new MarksPanel(ovf, this);
    vectors_ = new WrapCheck("Arrows");
    vectors_->setToolTip("Of the vector field shown, otherwise of the velocity");
    ovf->addRow(vectors_);
    frame_ = new QComboBox;
    frame_->addItem("box", "box");
    frame_->addItem("chosen void", "void");
    frame_->addItem("each void", "voids");
    frame_->setToolTip("A void's own motion is taken off; each void: only inside those shown");
    frame_note_ = new QLabel;
    frame_note_->setStyleSheet("color: gray");
    auto* frow = new WrapRow;
    frow->addWidget(frame_);
    frow->addWidget(frame_note_, 1);
    ovf->addRow("Velocity frame", frow);
    frame_row_ = frow;
    flow_->frame = [this] { return void_frame(); };
    flow_->voids = [this] { return void_frames(); };
    connect(vectors_, &QCheckBox::toggled, this, [this] { render(); });
    connect(frame_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        frame_sync();
        if (!building_) render();
    });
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
    auto* gf = new FormLayout(gbox);
    presets_->add_menu(gf, "grid");
    grid_ = new GridPanel(gf, this, [this] { return grid_context(); });
    cpf->addRow(gbox);
    pages_->addTab(cp, "Compare");
    auto* zp = new QWidget;
    auto* zv = new QVBoxLayout(zp);
    auto* zf = new FormLayout;
    zv->addLayout(zf);
    presets_->add_menu(zf, "zoom");
    zf->addRow("", presets_->wall_row());
    zoom_ = new ZoomPanel(zf, this);
    server_ = new ServerPanel(zv, this, jobs::places().repo, data_root_);
    zoom_->set_server(server_);
    grid_->zoom = zoom_, grid_->server = server_;
    grid_->build_zoom();
    zv->addStretch(1);
    pages_->addTab(zp, "Zoom");
    auto* tp = new QWidget;
    v3d_ = new View3DPanel(new FormLayout(tp), view_, this);
    pages_->addTab(tp, "3D");
    // (the pages by name: what the session remembers)
    disp->setObjectName("display"), ov->setObjectName("overlays"), cp->setObjectName("compare"), zp->setObjectName("zoom"), tp->setObjectName("3d");
    col->addWidget(pages_);
    col->addStretch(1);
    for (auto* c : {ps_gradient_, compare_})      // (first: what is greyed decides the map)
        connect(c, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { sync_controls(); });
    for (auto* c : {ps_gradient_, compare_, compare_mode_})
        connect(c, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
            if (!building_) render();
        });
    connect(contours_, &QCheckBox::toggled, this, [this] {
        sync_controls();
        render();
    });
    connect(smooth3d_, &QRadioButton::toggled, this, [this](bool on) { smooth_in_3d(on); });
    connect(smooth_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        sync_controls();
        // (in 3D each width smooths the whole cube: once the typing or the arrows have stopped for a moment)
        if (smooth3d_->isEnabled() && smooth3d_->isChecked() && !building_) schedule_render(kSmooth3dWait);
        else render();
    });
    connect(detail_, &QSlider::valueChanged, this, [this] {
        if (contours_->isChecked()) lines_again();
        else schedule_render(60);
    });
}

void ExploreControls::field_changed() {
    const lamina::OneLook once;
    if (!current_) return;
    fill_component();
    component_changed();
}

// the entry that the Component menu 'all' of a field starts on after 'keep' was shown (-1: its first, 'keep' is not there):
// arrows, or their length where that was picked for this field
int ExploreControls::component_at(const std::vector<std::string>& all, const std::string& name, std::string* keep) const {
    const auto at = [&](const std::string& c) { return int(std::find(all.begin(), all.end(), c) - all.begin()); };
    const int n = int(all.size());
    if (at(ex::kVectors) < n) {
        if (!lengths_picked_.count(name)) *keep = *keep == "norm" ? ex::kVectors : *keep;
        else if (*keep == ex::kVectors || at(*keep) == n) *keep = "norm";
    }
    const int i = at(*keep);
    return i < n ? i : -1;
}

void ExploreControls::fill_component() {
    if (!current_) return;
    const std::string name = ss(field_->currentData().toString());
    const bool was = building_;
    building_ = true;
    // what comes back where the menu has it again: beside a hi-res slice (its shear and vorticity are magnitudes) and in
    // 3D (no arrows)
    std::string kept = ss(component_kept_.isEmpty() ? component_->currentData().toString() : component_kept_);
    const bool magnitude = !stacks_->chosen().empty() && !v3d_->shown() && (name == "shear" || name == "vorticity");
    const std::vector<std::string> all = magnitude ? std::vector<std::string>{"magnitude"}
                                         : v3d_->shown() ? ex::shown_components(*current_, name) : ex::map_components(*current_, name);
    component_->clear();
    for (const auto& c : all) component_->addItem(qs(magnitude ? c : ex::component_text(c)), qs(c));
    const int ci = component_at(all, name, &kept);
    const QString keep = qs(kept);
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
    const lamina::OneLook once;
    if (!current_) return;
    colours_->take_look();
    fill_compare();
    sync_controls();
    render();
}

// the grid cell of the slice row's place (a stack's cells are its own)
int64_t ExploreControls::grid_index() const {
    try {
        if (!stacks_->shown().empty()) return ex::stack_grid_index(*current_, stacks_->shown(), index_->value(), stacks_->axis());
    } catch (const std::exception&) {
    }
    return index_->value();
}

int64_t ExploreControls::slab_grid_shown() const {
    const bool compared = !v3d_->shown() && !grid_->shown() && !zoom_->shown() && stacks_->chosen().empty();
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
    if (!own && !stacks_->shown().empty()) {
        try {
            const double first = ex::stack_position(stacks_->shown(), 0, a), last = ex::stack_position(stacks_->shown(), index_->maximum(), a);
            at = ex::stack_position(stacks_->shown(), index_->value(), a);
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
    const lamina::OneLook once;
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
    const auto other = v3d_->shown() || grid || !stacks_->chosen().empty() ? nullptr : compared_output();
    set_use(ps_gradient_, ps, ps && other && o.shared_gradient(*other, name, chosen) != chosen ? "The mean field: both outputs have it" : "");
    map_form_->setRowVisible(ps_gradient_, ps && o.gradient_family(name, "mean-field") != o.gradient_family(name, "stored"));
    const bool hires = !stacks_->chosen().empty(), chosen_b = compare_->currentIndex() > 0 && !hires, compared = chosen_b && !grid;
    const bool numbered = ex::is_class_field(name), classes = numbered || ex::is_class_part(comp);
    compare_form_->setRowVisible(compare_mode_, chosen_b && !classes);
    // what does nothing here, greyed with the reason
    set_use(component_, true, hires && !v3d_->shown() && comp == "magnitude" ? "A hi-res slice holds the magnitude" : "");
    colours_->sync(classes, compared, compared ? "Not in a comparison" : comp == ex::kVectors && !grid ? "The map is arrows" : "");
    // (what the map's field cannot have, a panel beside it may)
    const auto unless = [&](bool (*can)(const GridPanelSpec&), const std::string& why) { return grid && !why.empty() && grid_->any_panel(can) ? "" : why; };
    const auto smooths = [](const GridPanelSpec& p) { return !ex::is_class_part(p.component) && !ex::is_class_field(p.field) && p.out->equal_sides(); };
    for (QWidget* w : {static_cast<QWidget*>(smooth_), static_cast<QWidget*>(smooth2d_)})
        set_use(w, true, unless(smooths, numbered ? "Not for classes" : classes ? "Not for flags"
                         : !o.equal_sides() ? "Not in a box with unequal sides" : ""));
    const std::string on_hires = hires ? "Not on a hi-res slice" : "", flat = o.dim != 3 ? "Not in a 2D output" : "";
    for (QWidget* w : std::initializer_list<QWidget*>{axis_, position_, index_, slider_})
        set_use(w, true, !flat.empty() ? flat : hires && !ex::is_stack(stacks_->chosen()) ? "Set by the hi-res slice" : "");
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
    if (classes) why3d = numbered ? "classes" : "flags";
    set_use(smooth3d_, true, why3d.empty() ? "" : "Not in 3D: " + why3d);
    {
        const QSignalBlocker quiet2(smooth2d_), quiet3(smooth3d_);
        (smooth3d_chosen_ && why3d.empty() ? smooth3d_ : smooth2d_)->setChecked(true);
    }
    const std::string why_ct = ct::why_not(name, colours_->cmap(), compare_->currentIndex() > 0 && !grid);
    set_use(contours_, true, unless([](const GridPanelSpec& p) { return ct::why_not(p.field, p.cmap).empty(); }, why_ct));
    grey_away();
    frame_sync();
    for (QWidget* w : detail_row_) w->setEnabled(contours_->isEnabled() && contours_->isChecked());
    voids_->density_button();
}

std::shared_ptr<const ex::OutputSet> ExploreControls::compared_output() const {
    const std::string other = ss(compare_->currentData().toString());
    for (const auto& [t, p] : outputs_->list())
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
    marks_->set_away(why);
    zoom_->set_away(grid_->zoom_on() ? "" : why);
    steps_->sync_line();
    if (why.empty()) return;
    auto grey = [this](std::initializer_list<const char*> names, const std::string& why) {
        for (const char* n : names)
            if (QWidget* w = widget(n)) set_use(w, false, why), greyed_.push_back(w);
    };
    grey({"vectors", "light", "compare", "compare_mode", "hires_mean", "hires_central"}, why);
    if (!v3) return;                              // (a hi-res slice stack: the panels of its output show it)
    grey({"hires"}, why);
    if (volume) grey({"smooth", "smooth2d", "smooth3d", "range_mode", "clip", "vmin", "vmax", "take_range"}, "not in a volume");
    if (volume && ct::shell_side(ss(field_->currentData().toString()), current_->scalar_dataset()).empty()) grey({"contours"}, ct::kNoShells);
    if (v3d_->preset_on()) grey({"field", "component", "ps_gradient", "cmap", "log", "contours"}, "set by the preset");
    grey({"thickness"}, volume ? "not in a volume" : "not on the planes");
    slab_note_->clear();
    if (volume || v3d_->closed_up()) grey({"axis", "position", "index", "slider", "void_go"}, volume ? "not in a volume" : "not in a close-up");
}

void ExploreControls::fill_compare() {
    building_ = true;
    const QString keep = compare_->currentData().toString();
    compare_->clear();
    compare_->addItem("off", "");
    const std::string name = ss(field_->currentData().toString());
    if (current_)
        for (const auto& [t, o] : outputs_->list())
            if (ex::comparable_across(*current_, *o, name) && (o->n == current_->n || ex::average_why_not(name).empty())) {
                std::string label = o->prefix + " · " + (o->sim.empty() ? o->dir : o->sim) + redshift_piece(*o) +
                                    " · " + std::to_string(o->n) + "³";
                compare_->addItem(qs(label), qs(o->root));
            }
    const int i = compare_->findData(keep);
    compare_->setCurrentIndex(i >= 0 ? i : 0);
    building_ = false;
}

// what a comparison shows: of a class the difference only
std::string ExploreControls::compared_as() const {
    const bool classes = !ex::class_cmap(ss(field_->currentData().toString()), ss(component_->currentData().toString()), 3).empty();
    return classes ? "diff" : ss(compare_mode_->currentData().toString());
}

void ExploreControls::schedule_render(int ms) {
    if (!render_timer_) {
        render_timer_ = new QTimer(this);
        render_timer_->setSingleShot(true);
        connect(render_timer_, &QTimer::timeout, this, [this] {
            if (std::exchange(render_pending_, false)) render();
        });
    }
    // (a short wait goes on: a control held down draws on its way; a long one starts again at every change)
    if (render_pending_ && ms < kSmooth3dWait && render_timer_->remainingTime() <= ms) return;
    render_pending_ = true;
    render_timer_->start(ms);
}

// the contour lines traced again (another part of the map shown, more or fewer levels): at once, or when those asked
// for before are drawn (a wheel's steps follow each other faster than some maps' lines are traced); those are given up
// when they take longer than kLinesWait
void ExploreControls::lines_again() {
    lines_stale_ = true;
    if (!lines_timer_->isActive()) lines_timer_->start(drawn_serial_ < serial_ || lines_pending() ? kLinesWait : 10);
}

void ExploreControls::render() {
    const lamina::OneLook once;
    lines_stale_ = false;
    lines_timer_->stop();
    if (building_ || !current_ || field_->count() == 0) return;
    render_pending_ = false;
    if (held_) {
        held_asked_ = true;
        return;
    }
    presets_->preset_soon();
    QuietWork::app().touched();
    thickness_follow();
    // the Range of the field shown, or of its comparison
    const bool compared = !v3d_->shown() && !grid_->shown() && !zoom_->shown() && stacks_->chosen().empty() &&
                          compare_->currentIndex() > 0;
    const std::string range_of = compared ? compared_as() : std::string();
    colours_->show_fixed(range_of);
    colours_->range_boxes();
    saver_->save_tips();
    stacks_->copies_sync();
    if (v3d_->shown()) {                  // the 3D view in the map's place: its planes / volume follow the controls
        answers_->answer_at("3d");
        ahead_->look_ahead();                     // (no maps meanwhile)
        v3d_->follow();
        return;
    }
    if (grid_->shown()) {                 // its panels: at this slice, in these colours, range and smoothing
        const GridFollow now = map_now(), was = grid_follow_.value_or(now);
        grid_follow_ = now;
        ahead_->look_ahead();
        // (a preset's panels are its own: another output shown, it chooses them anew)
        const auto* p = presets_->preset();
        const auto* on = presets_->preset_now();
        const bool own = p && steps_->picture() == p->view && on->set.contains("grid_rows") && was.field == now.field && was.component == now.component;
        if (own || presets_->panels_apart() || (was.out->root == now.out->root && was.field == now.field && was.component == now.component)) {
            grid_->refresh();
        } else if (p && presets_->own_panels(*on)) {       // (they go with the user's field, not with the preset's)
            if (was.out->root != now.out->root) grid_->go_along(false, {was.out, now.out, on->shown, on->shown});
            else presets_->field_along();
            grid_->refresh();
        } else {
            grid_->follow(was.out, was.field, was.component);
        }
        return;
    }
    answers_->answer_at(current_->root + "|" + std::to_string(axis_->currentIndex()) + "|" + std::to_string(index_->value()) + "|" +
                        stacks_->chosen());
    const ZoomStep* step = zoom_->step();
    if (const auto z = zoom_->shown(); z && !steps_->zoom_matches(*z)) {
        const bool drawn = steps_->zoom_was_drawn(z), own = step && step->shot == z;       // (not drawn: it has just ended)
        const bool along = (drawn || zoom_->of_step_shown()) && z->out == current_ && z->region.axis == axis_->currentIndex() &&
                           stacks_->chosen().empty();
        if (along && own) steps_->keep_zoom(*z, "");      // another slice of the output: the window stays
        else if (!drawn && own) zoom_->stand_back();
        zoom_->show(nullptr, along ? "" : "Zoom left: the output or slice changed");
        if (along && own) steps_->carry_zoom();
        return;                           // (show has drawn the slice)
    }
    if (step && !step->shot && step->base && !zoom_->shown() && stacks_->chosen().empty() && steps_->zoom_matches(*step->base)) {
        zoom_->show(step->base);          // a part of an evaluated zoom, on its slice again
        return;
    }
    steps_->zoom_drawn_now();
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
    const auto look = colours_->look_now();
    q.cmap = look.cmap, q.log = look.log, q.clip = look.clip;
    q.symmetric = current_->diverging(q.field, q.component);
    q.arrows = vectors_->isEnabled() && vectors_->isChecked();
    q.light = colours_->lit(*current_, q.field, !widget("light")->isEnabled());
    q.contours = contours_->isEnabled() && contours_->isChecked();
    q.detail = detail_->value();
    const QSize px = view_->canvas->target_pixels();
    q.target = std::max<int64_t>(64, std::max(px.width(), px.height()));
    const auto v = view_->canvas->view();
    q.view = {v[0], v[1], v[2], v[3]};
    q.geom = view_->canvas->geom();
    q.other = compared_output();
    q.compare_mode = compared_as();
    q.hires = stacks_->chosen();
    if (!q.hires.empty()) {
        q.other.reset();
        q.zoom.reset();
        q.arrows = false;
        q.thickness = 1;
        q.smooth3d = false;
        q.hires_central = stacks_->central();
        if (ex::is_stack(q.hires) && current_->dim == 3) {      // the stack's plane; 'index' the grid cell holding it
            try {
                q.stack_index = index_->value();
                q.index = ex::stack_grid_index(*current_, q.hires, q.stack_index, q.axis);
                q.written = slices_written(q.hires);
            } catch (const std::exception&) {
            }
        } else {                                 // the grid cell holding the plane (the overlays' slice)
            try {
                if (const auto side = plane_side(q.hires)) {
                    const auto& d = *side;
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
    if (!compared) voids_->set_compared(false);          // (the arrows ask for them before the map is drawn)
    if (const std::string of = q.arrows ? arrows_of(*current_, q.field) : ""; of == "velocity" || of == "velocity_rho") q.frame = void_frame(), q.voids = void_frames();
    colours_->ask_range(q, range_of);
    class_look(q, compared);
    ahead_->range_turns_to(q);
    ahead_->maybe_load_full(q);                   // BEFORE the map's own read: a z-plane of it then waits for this load
    worker_->submit(q);
    previews_->preview(q);
    map_asked_.start();
    if (!waits_->isActive()) waits_->start();
}

std::string ExploreControls::waits_for() {
    constexpr double kMoment = 0.3;                // (s)
    const auto grid = grid_->shown() ? grid_->waited() : std::nullopt;
    panels_late_ = grid && (panels_late_ || *grid > kMoment);
    map_late_ = !grid_->shown() && drawn_serial_ < serial_ && (map_late_ || double(map_asked_.elapsed()) / 1000 > kMoment);
    if (v3d_->shown()) return "";                  // (the 3D view says so itself)
    if (panels_late_ || map_late_) return map_late_ ? "Reading the map…" : "Reading the panels…";
    return presets_->preset_waiting() && voids_->searching() ? voids_->search_text() : "";
}

void ExploreControls::say_waits() {
    const std::string t = waits_for();
    view_->busy->setText(qs(t));
    view_->busy->adjustSize();
    view_->busy->setVisible(!t.empty());
    if (drawn_serial_ >= serial_ && !grid_->busy() && !voids_->searching()) waits_->stop();
    else if (!waits_->isActive()) waits_->start();
}

namespace {

// the part of the plane that a map spans, as FlowLayer::part has it
std::array<double, 4> plane_part(const SliceGeom& g) { return {g.lo[0], -g.hi[1], g.hi[0], -g.lo[1]}; }

}  // namespace

std::optional<ex::flow::Frame> ExploreControls::void_frame() const {
    if (frame_->currentData().toString() != "void" || !current_ || current_->dim != 3 || !current_->box) return std::nullopt;
    const auto cat = voids_->shown_catalogue();
    const auto row = cat ? voids_->picked_row() : std::nullopt;
    const double r = row ? ex::presets::void_radius(*cat, *row) : 0;
    if (!(r > 0)) return std::nullopt;
    return ex::flow::Frame{cat->centres[size_t(*row)], 0.5 * r};
}

// ... those shown (or those a preset has found), where each has its own
ex::flow::Spheres ExploreControls::void_frames() const {
    if (frame_->currentData().toString() != "voids" || !current_ || current_->dim != 3 || !current_->box) return {};
    const auto look = voids_->look();
    if (!look) return {};
    if (look != frames_of_) {                            // (each map made ahead asks for them)
        std::vector<ex::flow::Sphere> all;
        ex::flow::Spheres::Own own{.shapes = look->as == VoidLook::As::ellipsoid ? nullptr : look->shapes,
                                   .edge = look->as == VoidLook::As::basin ? ex::shapes::Edge::wall : ex::shapes::Edge::half};
        for (const int64_t k : look->rows)
            if (const double r = look->radius[size_t(k)]; r > 0) all.push_back({look->cat->centres[size_t(k)], r}), own.rows.push_back(k);
        frames_of_ = look, frames_ = ex::flow::Spheres(std::move(all), std::move(own));
    }
    return frames_;
}

void ExploreControls::frame_sync() {
    const bool on = flow_->mode() == "stream" || (vectors_->isEnabled() && vectors_->isChecked());
    overlay_form_->setRowVisible(frame_row_, on && current_ && current_->dim == 3);
    const QString of = frame_->currentData().toString();
    frame_note_->setText(of == "void" && !void_frame() ? "no void chosen" : of == "voids" && void_frames().empty() ? "no voids shown" : "");
}

void ExploreControls::voids_redraw() {
    const lamina::OneLook once;
    frame_sync();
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
        answers_->show_void();
        view_->canvas->set_critical(crit_->layer(r.req.out, SliceGeom{}, voids_->sigma_now()));      // (none: says why)
        presets_->marks_redraw(std::nullopt);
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
        view_->canvas->set_flow(flow_->layer(g2), false, g2 ? plane_part(*g2) : std::array<double, 4>{0, 0, 1, 1});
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
    voids_->hide(presets_->phase_close());
    auto drawn = voids_->layer(g, light_ground(r));
    view_->canvas->set_voids(drawn ? std::move(drawn) : presets_->wall_voids(g, light_ground(r)));
    answers_->show_void();
    view_->canvas->set_critical(crit_->layer(r.req.out, g, voids_->sigma_now()));   // at the map's smoothing (g.smooth_mpc)
    // where the slices k on lie (the flow lines of the next ones: none beside a zoom's or hi-res plane's)
    const auto slice = [&](int k) -> std::optional<double> {
        if (frame || r.req.index + k < 0 || r.req.index + k >= o.n) return std::nullopt;
        return slice_centre(r, r.req.index + k);
    };
    const bool lines = !presets_->preset_waiting() || frame_->currentData().toString() == "box";       // (their void is yet to be found)
    const auto seen = [this](const SliceGeom& s) -> decltype(s.seen) {
        if (!view_->canvas->view_zoomed()) return std::nullopt;
        const auto v = view_->canvas->view();
        const double w = s.hi[0] - s.lo[0], h = s.hi[1] - s.lo[1];
        return {{{{s.lo[0] + v[0] * w, s.hi[1] - v[3] * h}, {s.lo[0] + v[2] * w, s.hi[1] - v[1] * h}}}};
    };
    if (frame) {
        // a zoom or a hi-res plane: its flow lines seeded over what it shows, in its own frame
        SliceGeom gf = g;
        std::array<double, 2> a0, a1;
        if (r.hires) gf.rest = r.hires->rest, a0 = r.hires->e0, a1 = r.hires->e1;
        else gf.rest = r.req.zoom->region.rest, a0 = r.req.zoom->region.a0, a1 = r.req.zoom->region.a1;
        gf.lo = {a0[0], a1[0]};
        gf.hi = {a0[1], a1[1]};
        gf.n0 = double(r.w), gf.n1 = double(r.h);
        gf.seen = seen(gf);
        view_->canvas->set_flow(lines ? flow_->layer(gf, slice) : nullptr, true, plane_part(gf));
        presets_->marks_redraw(gf);
    } else {
        g.seen = seen(g);
        view_->canvas->set_flow(lines ? flow_->layer(g, slice) : nullptr, false, plane_part(g));
        presets_->marks_redraw(g);
    }
    if (flow_->busy() && flow_->shows_lines() && !first_look_)
        first_look_ = std::chrono::steady_clock::now();     // (the last flow lines over it while its own are made)
}

void ExploreControls::show_lines(const MapResult& r) {
    view_->canvas->set_contours(r.layers, r.labels);
    view_->canvas->set_prepared(r.prep);
    if (r.lines)
        count_contours(QString::number(r.lines->levels.size()) + (r.lines->levels.size() == 1 ? " line" : " lines"));
    else if (r.contours_pending)
        count_contours("tracing…");
    else
        count_contours({});
}

void ExploreControls::count_contours(const QString& text) {
    contour_count_->setText(text);
    contour_count_->setVisible(!text.isEmpty());
}

// the contour lines of the map shown, traced after it (MapWorker): onto the canvas and the colour bar's marks
void ExploreControls::lines_drawn(std::shared_ptr<MapResult> r, uint64_t serial) {
    (void)serial;
    if (r != shown_ || grid_->shown() || v3d_->shown()) return;    // another picture on the screen by now
    show_lines(*r);
    lines_count_++;
    if (r->contours_pending && !first_look_) first_look_ = std::chrono::steady_clock::now();     // (the quick lines)
    if (lines_stale_) lines_timer_->start(0);      // (the view has moved on since: the lines of what it shows now)
    show_bar(*r);
}

// the colour bar under the map: its colours, its range, the levels of its contour lines, its brightness
void ExploreControls::show_bar(const MapResult& r) {
    const std::string cmap = map_colours(r);
    view_->colorbar->set(cmap, r.lo, r.hi, qs(screen_bar_label(map_labels(r).second, r.log_scale)), r.log_scale, r.nodata, r.marks);
    if (r.lit()) view_->colorbar->set_light(r.light->lo, r.light->hi, r.light_floor(), !ex::named_colours(cmap));
}

bool ExploreControls::lines_pending() const { return shown_ && shown_->contours_pending; }

// the map shown with its contour lines still to come, as a saved figure or a test needs them: traced here, now
// a map drawn in colours for now: waited for until it is in its own (provisional_found)
void ExploreControls::finish_colours() {
    QElapsedTimer t;
    for (t.start(); provisional_ && shown_ && shown_->provisional && !grid_->shown() && !v3d_->shown() && t.elapsed() < 120000; QThread::msleep(1))
        QApplication::processEvents(QEventLoop::AllEvents, 5);
}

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
    static const bool times = Env::flag("LAMINA_CONTOUR_TIMES");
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
    const lamina::OneLook once;
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    provisional_ = false;
    if (drawn_serial_ == serial_) say_waits();
    if (grid_->shown() || v3d_->shown()) return;   // a map in flight when the grid or 3D was shown: they keep the picture
    if (serial < serial_ && previews_->preview_stays(*r, serial)) return;
    const bool was_preview = previews_->full_drawn(*r);
    ahead_->neighbours_ahead(*r);
    if (ahead_->loads_idle()) ahead_->preload_next();
    if (r->provisional) {
        provisional_ = true;
        if (!first_look_) first_look_ = std::chrono::steady_clock::now();
    }
    if (r->provisional) ahead_->range_wanted(r->req);
    if (!r->provisional) ahead_->overlays_soon(2000);
    stacks_->note_slow();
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
    axes.light = light_ground(*r);
    if (const auto& z = r->req.zoom) {               // the zoom's region
        axes.x0 = z->region.a0[0], axes.x1 = z->region.a0[1];
        axes.y0 = z->region.a1[0], axes.y1 = z->region.a1[1];
    }
    if (const auto& g = r->hires) {                  // the hi-res plane's own frame, its cells as they are
        axes.x_name = QString(QChar("xyz"[g->rest[0]]));
        axes.y_name = QString(QChar("xyz"[g->rest[1]]));
        axes.unit = "Mpc";
        axes.x0 = g->e0[0], axes.x1 = g->e0[1], axes.y0 = g->e1[0], axes.y1 = g->e1[1];
    }
    if (!before) view_->canvas->set_image(r->rgb, r->w, r->h, axes, keep_view, true);
    drawn_count_++;
    steps_->carry_step(*r, keep_view);
    // the contour lines (made by the worker; or still to come: lines_drawn) and, where they fit the canvas still, the
    // picture shrunk and the lines stroked there
    if (before) view_->canvas->set_prepared(r->prep);
    else show_lines(*r);
    show_arrows(*r);
    if (r->arrows_pending) arrow_worker_->only(r);
    voids_redraw();
    show_bar(*r);
    colours_->range_first();
    colours_->range_boxes();
    answers_->hover_again();                                     // the readout of the new map where the mouse is
    say_title(*r);
    if (serial == serial_) colours_->range_follow();
    if (!keep_view) steps_->sync_line();
    ahead_->look_ahead();
    presets_->phase_follow();
    presets_->preset_map_drawn();
}

void ExploreControls::say_title(const MapResult& r) {
    std::string title = map_title(r, true) + presets_->wall_title(r);
    // where the colours do not follow the Range setting
    if (!r.range_note.empty()) title += " · <span style='color:gray'>colours: " + r.range_note + "</span>";
    else if (r.req.range_mode == "cube" && !r.cube_range && !r.req.fixed && !r.req.zoom)
        title += " · <span style='color:gray'>colours: this slice's range</span>";
    if (!r.note.empty()) title += " · <span style='color:gray'>" + r.note + "</span>";
    view_->title->setText(qs(title));
}

void ExploreControls::failed(const std::string& why, bool no_columns, uint64_t serial) {
    if (serial < drawn_serial_) return;
    drawn_serial_ = serial;
    if (serial == serial_) say_waits();
    shown_.reset();
    previews_->look_gone(), previews_->preview_gone();
    pic_key_.clear();
    if (!grid_->shown() && !v3d_->shown()) view_->title->setText(qs(asked_title()));
    view_->readout->setText(" ");
    view_->canvas->clear(qs(why));
    view_->colorbar->clear();
    if (status) status(why);
    if (const std::string data = stacks_->chosen(); ex::is_stack(data) && no_columns) stacks_->offer_columns(data);
}

bool ExploreControls::stack_coming() const {
    return !stacks_->shown().empty() && !(shown_ && shown_->hires) && drawn_serial_ < serial_;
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

bool ExploreControls::can_step_slice(int delta) const {
    return current_ && current_->dim == 3 && index_->isEnabled() &&
           (delta < 0 ? index_->value() > 0 : index_->value() < index_->maximum());
}

bool ExploreControls::can_step_field(int delta) const {
    const int i = field_->currentIndex() + delta;
    return field_->isEnabled() && field_->currentIndex() >= 0 && i >= 0 && i < field_->count();
}

void ExploreControls::step_slice(int delta) {
    if (can_step_slice(delta)) index_->setValue(std::clamp(index_->value() + delta, 0, index_->maximum()));
}

void ExploreControls::step_field(int delta) {
    if (can_step_field(delta)) field_->setCurrentIndex(field_->currentIndex() + delta);
}

void ExploreControls::show_output(std::shared_ptr<ex::OutputSet> o) {
    const lamina::OneLook once;
    const auto prev = current_;
    const bool same_grid = prev && prev->root == o->root && prev->n == o->n;
    const bool other = prev && prev->root != o->root;
    if (other) {
        outputs_->output_left();
        steps_->leave_output(*prev, *o);
    }
    const bool zoomed = !other && zoom_->shown();
    zoom_->renew(o);
    if (zoomed && !zoom_->shown() && zoom_->step()) steps_->carry_view(zoom_->step()->at);       // (its files are others: magnified)
    const int64_t grid_now = prev ? grid_index() : index_->value();
    stacks_->left();
    current_ = o;
    if ((v3d_->preset_on() && !v3d_->fits(o)) || (other && v3d_->shown() && !v3d_->needs_voids(o))) voids_->want(false);
    // (what these look for in the files does not hold the map up, unless the map or its preset asks them for a void)
    const bool map_first = !v3d_->shown() && !presets_->preset_now() && frame_->currentData().toString() == "box";
    if (!map_first) output_panels();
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
    outputs_->say(*o);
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
    stacks_->keep();                                 // BEFORE the field's map: it reads the menu
    building_ = false;
    if (prev && (!same_grid || prev->dim != o->dim)) steps_->set_view([this] { view_->canvas->reset_view(); });
    v3d_->sync();                                 // a 2D output leaves the 3D view
    presets_->cosmology_read();
    field_changed();
    if (map_first) output_panels();
    steps_->carry_to_output(other);                       // AFTER the render: it dropped the other output's zoom
    presets_->preset_output(!prev || other);
}

void ExploreControls::output_panels() {
    outputs_->look_files(true);
    stacks_->look();
    voids_->set_output(current_);
    server_->set_output(current_);
    zoom_->head_for();
    flow_->set_output(current_, outputs_->output_list());
    marks_->set_output(current_);
}

}  // namespace lamina::app
