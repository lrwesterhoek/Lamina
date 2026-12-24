// The figure grid's nested zoom (tests/reference/gui/explore_grid.py GridMixin, the nested zoom and its squares evaluated
// again): the controls (the tick, Reset, how the squares are shown, their resolution, Evaluate, Cancel, the bar and
// the line under it), the squares dragged on the panels, the panels that follow the map, and the evaluations of the
// squares -- point values from the loaded tessellation or exact cell averages from a run of the program on the
// square -- one after the other in step order, kept in their own store (the squares shown are never dropped). An
// exact run starts only on a request for it (choosing it, a drag, Reset, Evaluate): stepping the slice or the redshift
// shows the squares magnified and starts none, as choosing an output never starts the map's exact zoom.
#include "explore_grid_ui.h"

#include <QCheckBox>
#include <QComboBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <regex>

#include "../analysis/explore_server.h"
#include "explore_server_ui.h"
#include "explore_voids_ui.h"
#include "explore_zoom_ui.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

std::string pf(const char* f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

double shot_bytes(const ZoomShot& s) {
    double b = 0;
    if (s.fields)
        for (const auto& [k, v] : s.fields->data) b += double(v.size()) * sizeof(double);
    return b;
}

constexpr const char* kGridZoomTip =
    "Nested zoom: the first panel shows the whole slice and every next panel a square of the panel before it, "
    "magnified, with the square drawn on that panel and lines from it to the panel that shows it. Drag a square on a "
    "panel to choose what the next one shows (a square not chosen yet is the middle third); the squares after it move "
    "along. The panels run around the grid: the first row left to right, the next one right to left (2 × 2: clockwise "
    "from the top left), so each sits beside the one it magnifies. Ticking it puts the map in every panel; a row of "
    "the table then sets another field, component or output at that step, and another field or redshift on the map "
    "changes every panel that showed the map. A panel shows its own grid's cells (at least 4 across): the deeper the "
    "zoom, the coarser it looks (or evaluate the squares again: below). Save figure… draws the squares and lines too, "
    "each panel with its own axes.";
constexpr const char* kGridZoomKindTip =
    "What a zoomed panel shows of its square. Magnify: the panel's own grid (or hi-res slice) cells, instant. Point "
    "values: the fields at every point of the square, at the resolution beside, from the output's tessellation (built "
    "once on the Zoom tab, then loaded when needed). Exact cell averages: the program runs again on the square, one "
    "slice cell thick, every cell its exact average. Each square is evaluated once per output, every field at once, "
    "one square after the other; a panel shows its square magnified until its evaluation arrives. Evaluations are "
    "kept in memory (the same square again: at once); a long exact run is asked about first, once for all the "
    "squares. Cancel stops the exact run going and the squares after it.";

}  // namespace

// ------------------------------------------------------------------------------------------------ the controls
void GridPanel::build_zoom(QVBoxLayout* v) {
    auto* zrow = new WrapRow;
    zoom_tick_ = new WrapCheck("nested zoom: a square dragged on a panel");
    zoom_tick_->setToolTip(kGridZoomTip);
    zrow->addWidget(zoom_tick_);
    v->addLayout(zrow);
    zrow = new WrapRow;                   // (the button below the tick: side by side they held the column wide)
    zoom_reset_ = new QPushButton("Reset the squares");
    zoom_reset_->setToolTip("Every square back to the middle third of the panel before it");
    zoom_reset_->setEnabled(false);
    zrow->addWidget(zoom_reset_);
    v->addLayout(zrow);
    auto* erow = new WrapRow;
    erow->addWidget(new QLabel("squares"));
    erow->join();
    zoom_kind_ = new QComboBox;
    zoom_kind_->addItem(kZoomViewText, "view");
    zoom_kind_->addItem(kZoomPointText, "point");
    zoom_kind_->addItem(kZoomExactText, "exact");
    zoom_kind_->setToolTip(kGridZoomKindTip);
    erow->addWidget(zoom_kind_);
    zoom_res_ = new QSpinBox;
    zoom_res_->setRange(64, 4096);
    zoom_res_->setSingleStep(64);
    zoom_res_->setValue(kZoomResDefault);
    zoom_res_->setSuffix(" per side");
    zoom_res_->setToolTip("Points along each side of an evaluated square (exact cell averages: cells); Magnify shows "
                          "the panels' own cells");
    erow->addWidget(zoom_res_);
    v->addLayout(erow);
    auto* rrow = new QHBoxLayout;                // (a row of their own: the pane's width)
    zoom_run_ = new QPushButton("Evaluate");
    zoom_run_->setToolTip("Evaluate the squares not evaluated yet. Exact runs start only on a request: choosing "
                          "them, a drag, Reset, this button; stepping the slice or the redshift shows the squares "
                          "magnified and starts none.");
    rrow->addWidget(zoom_run_);
    zoom_cancel_ = new QPushButton("Cancel");
    zoom_cancel_->setToolTip("Stop the exact run going and the squares waiting after it");
    rrow->addWidget(zoom_cancel_);
    // the square being evaluated: its progress (the run's partitions, the points done; the time its estimate gives
    // until they show), and under it which panel, how long it has run, about how long it still takes, the ones after
    zoom_bar_ = new QProgressBar;
    zoom_bar_->setRange(0, 1000);
    zoom_bar_->setTextVisible(false);
    zoom_bar_->setVisible(false);
    rrow->addWidget(zoom_bar_, 1);
    v->addLayout(rrow);
    for (QWidget* w : std::initializer_list<QWidget*>{zoom_kind_, zoom_res_, zoom_run_, zoom_cancel_})
        w->setEnabled(false);
    zoom_time_ = new QLabel;
    zoom_time_->setWordWrap(true);
    zoom_time_->setStyleSheet("color: gray");
    zoom_time_->setVisible(false);
    v->addWidget(zoom_time_);
    gz_tick_ = new QTimer(this);
    gz_tick_->setInterval(500);
    connect(gz_tick_, &QTimer::timeout, this, [this] {
        if (!gz_running_) gz_tick_->stop();
        gz_update_state();
    });
    connect(zoom_tick_, &QCheckBox::toggled, this, [this](bool on) { zoom_toggled(on); });
    connect(zoom_reset_, &QPushButton::clicked, this, [this] { zoom_clear(); });
    connect(zoom_kind_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { zoom_kind_changed(); });
    connect(zoom_res_, &QSpinBox::editingFinished, this, [this] { zoom_kind_changed(); });
    connect(zoom_run_, &QPushButton::clicked, this, [this] { zoom_evaluate(); });
    connect(zoom_cancel_, &QPushButton::clicked, this, [this] { zoom_cancel(); });
}

bool GridPanel::zoom_on() const { return zoom_tick_ && zoom_tick_->isChecked(); }

bool GridPanel::zoom_exact_running() const { return gz_running_ && gz_running_->job.kind == "exact"; }

bool GridPanel::zoom_busy() const {
    return gz_running_.has_value() || (gz_load_wait_ && server && server->phase() == "starting");
}

void GridPanel::zoom_header() {
    // the table's row numbers while the nested zoom is on: its steps, as numbered on the panels (they run around the
    // grid, not in reading order)
    table_->verticalHeader()->setVisible(zoom_on());
}

std::vector<std::optional<ex::Square>> GridPanel::zoom_rels(int n, int axis) {
    if (zoom_axis_ != axis) {                    // another slice axis is another plane: its squares start over
        zoom_rel_.clear();
        zoom_axis_ = axis;
    }
    std::vector<std::optional<ex::Square>> r(size_t(std::max(n, 1)));
    for (int k = 1; k < n; k++)
        if (auto it = zoom_rel_.find(k); it != zoom_rel_.end()) r[size_t(k)] = it->second;
    return r;
}

void GridPanel::zoom_toggled(bool on) {
    // ticked: the map in every panel, shown as the nested zoom; unticked: the grid as it was
    zoom_reset_->setEnabled(on);
    zoom_kind_->setEnabled(on);
    gz_controls();
    if (!on) gz_queue_.clear();
    else gz_rearm();                             // exact runs: ticked with them chosen is asking for them
    update_merge();
    zoom_header();
    if (on && context_().current) {
        fill("map");                             // (shows it when the grid is shown already)
        if (!shown_) show(true);
    } else if (shown_) {
        show(true);
    }
    gz_update_state();
}

void GridPanel::zoom_clear() {
    zoom_rel_.clear();
    gz_rearm();
    if (shown_) show(true);
}

void GridPanel::zoom_set(int step, const ex::Square& rel) {
    const auto [rows, cols] = dims();
    zoom_rels(rows * cols, context_().axis);
    zoom_rel_[step] = ex::zoom_square(rel[0], rel[1], rel[2], rel[3]);
    gz_rearm();                                  // new squares: evaluated (an exact run asked about first)
    if (shown_) show(true);
}

void GridPanel::zoom_drag(double x0, double y0, double x1, double y1) {
    // (Python's integer corners r0..r1, c0..c1 are the pixels the band covers: here the band's own edges)
    if (!shown_ || !zoom_on() || !last_ || !last_->links) return;
    const auto [rows, cols] = dims();
    const int T = last_->links->T, gap = last_->links->gap;
    if (T <= 0) return;
    const double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
    const int col = int(std::floor(cx / (T + gap))), row = int(std::floor(cy / (T + gap)));
    const double ox = col * (T + gap), oy = row * (T + gap);
    if (!(row >= 0 && row < rows && col >= 0 && col < cols && cx < ox + T && cy < oy + T)) return;   // in a gap
    const auto order = ex::zoom_order(rows, cols);
    const auto it = std::find(order.begin(), order.end(), row * cols + col);
    if (it == order.end()) return;
    const int step = int(it - order.begin());
    if (step + 1 >= int(order.size())) {
        state_->setText("the last panel: no panel after it shows a square of it (a larger layout has more steps)");
        return;
    }
    auto clamp = [](double f) { return std::min(std::max(f, 0.0), 1.0); };
    const double a0 = clamp((std::min(x0, x1) - ox) / T), a1 = clamp((std::max(x0, x1) - ox) / T);
    const double b0 = clamp(1.0 - (std::max(y0, y1) - oy) / T), b1 = clamp(1.0 - (std::min(y0, y1) - oy) / T);
    if (!(a1 > a0) || !(b1 > b0)) return;
    zoom_set(step + 1, {a0, a1, b0, b1});
}

bool GridPanel::zoom_follow(std::shared_ptr<const ex::OutputSet> old_out, const std::string& old_field,
                            const std::string& old_component) {
    // the map shows another field, component or output while the nested zoom is shown: every panel that showed the
    // map's (output, field, component) shows the new one, the squares kept
    if (!shown_ || !zoom_on() || !old_out) return false;
    const GridContext c = context_();
    if (!c.current) return false;
    outputs_ = c.outputs;
    const auto [rows, cols] = dims();
    std::vector<int> hits;
    for (int i = 0; i < rows * cols; i++) {
        const auto p = row(i);
        if (p && p->out->root == old_out->root && p->field == old_field && p->component == old_component)
            hits.push_back(i);
    }
    if (hits.empty()) return false;
    const bool hold = hold_;
    hold_ = true;
    for (int i : hits) set_row(i, c.current, c.field, c.component);
    hold_ = hold;
    update_merge();
    show(true);
    return true;
}

void GridPanel::zoom_kind_changed() {
    // another way to show the squares, or another resolution: the grid again (an exact run asked about)
    gz_controls();
    gz_rearm();
    if (shown_ && zoom_on()) show(true);
    else gz_update_state();
}

void GridPanel::zoom_evaluate() {
    gz_rearm();                                  // the ones skipped or not asked for too
    if (shown_ && zoom_on()) show(true);
}

void GridPanel::zoom_cancel() {
    // the squares waiting, the exact run going and the point evaluation going (its answer is dropped)
    gz_decline(gz_queue_, "cancelled: the squares not evaluated show the panel before, magnified");
    if (gz_running_) {
        if (gz_running_->job.kind == "exact" && gz_exact_) {
            gz_exact_->cancel = true;
            gz_exact_->kill();                   // (its failure, 'cancelled', comes back to gz_failed)
        } else if (gz_point_cancel_) {
            *gz_point_cancel_ = true;
        }
        gz_note_ = "cancelling…";
    }
    if (shown_ && zoom_on()) show(true);
    else gz_update_state();
}

void GridPanel::zoom_next() { gz_next(); }

void GridPanel::gz_controls() {
    const bool on = zoom_on();
    const std::string kind = ss(zoom_kind_->currentData().toString());
    zoom_res_->setEnabled(on);                   // (chosen before the squares are evaluated: no run at another size)
    zoom_run_->setEnabled(on && kind != "view");
}

// ------------------------------------------------------------------------------------------------ the request
std::optional<GridZoom> GridPanel::zoom_request(int rows, int cols, int axis) const {
    if (!zoom_on()) return std::nullopt;
    GridZoom z;
    z.order = ex::zoom_order(rows, cols);
    z.rel.assign(size_t(rows * cols), std::nullopt);
    if (zoom_axis_ == axis)                      // (another axis: the squares start over, zoom_rels)
        for (const auto& [k, r] : zoom_rel_)
            if (k > 0 && k < rows * cols) z.rel[size_t(k)] = r;
    z.kind = ss(zoom_kind_->currentData().toString());
    if (z.kind.empty()) z.kind = "view";
    z.res = zoom_res_->value();
    if (z.kind != "view") z.regions = ex::zoom_regions(z.rel);
    return z;
}

GridPanel::GzJob GridPanel::gz_job(const GridPanelSpec& p, const GridRequest& q, int k) const {
    // step k's evaluation of panel p: its output, the slice the panel shows (choice 26), the region (Mpc) and its key
    const ex::OutputSet& o = *p.out;
    const GridZoom& z = *q.zoom;
    GzJob j;
    j.kind = z.kind;
    j.step = k;
    j.out = p.out;
    j.axis = o.dim == 2 ? 2 : q.axis;
    j.rest = o.dim == 3 ? (j.axis == 0 ? std::array<int, 2>{1, 2} : j.axis == 1 ? std::array<int, 2>{0, 2}
                                                                                : std::array<int, 2>{0, 1})
                        : std::array<int, 2>{0, 1};
    j.index = o.dim == 2 ? 0 : grid_index(o, q.axis, q.position, q.rel);
    j.res = z.res;
    const auto& reg = z.regions.at(size_t(k));
    const auto lo = o.lo(), len = o.length();
    const size_t r0 = size_t(j.rest[0]), r1 = size_t(j.rest[1]);
    j.a0 = {lo[r0] + reg[0] * len[r0], lo[r0] + reg[1] * len[r0]};
    j.a1 = {lo[r1] + reg[2] * len[r1], lo[r1] + reg[3] * len[r1]};
    ex::ZoomRegion zr;
    zr.axis = j.axis, zr.index = j.index, zr.thickness = 1, zr.rest = j.rest, zr.a0 = j.a0, zr.a1 = j.a1, zr.res = j.res;
    j.key = zoom_memo_key(o, zr, j.kind == "exact");
    if (o.dim == 3) {                            // point values on the plane the panel shows: the hi-res slice's own
        j.pos = p.hires && q.at ? *q.at
                                : lo[size_t(j.axis)] + (double(j.index) + 0.5) * len[size_t(j.axis)] / double(o.n);
        if (j.kind == "point" && p.hires && q.at) j.key = pf("at|%.9f|", *j.pos) + j.key;
    }
    return j;
}

void GridPanel::gz_attach(GridRequest& q) {
    // each zoomed step's evaluation from the store ('evaluated': its plane of the panel's field, the region it covers,
    // its extent), else whether it is on the way ('zoom_wait') and why not ('zoom_why')
    gz_current_.clear();
    for (size_t k = 1; k < q.panels.size(); k++) {
        auto& p = q.panels[k];
        if (!p) continue;
        const GzJob j = gz_job(*p, q, int(k));
        gz_current_.insert(j.key);
        if (auto hit = gz_get(j.key)) {
            const ZoomShot& s = *hit->shot;
            const std::string plane_of = p->field + "|" + p->component;
            if (hit->plane && hit->plane_of == plane_of) {
                p->evaluated = hit->plane;
                continue;
            }
            if (auto plane = zoom_field_plane(s, p->field, p->component)) {
                const ex::OutputSet& o = *s.out;
                const auto lo = o.lo(), len = o.length();
                const auto& r = s.region;
                auto frac = [&](double v, int a) { return (v - lo[size_t(a)]) / len[size_t(a)]; };
                auto ev = std::make_shared<GridEvaluated>();
                ev->n0 = plane->n0, ev->n1 = plane->n1;
                ev->plane = std::move(plane->v);
                ev->ext = {r.a0[0], r.a0[1], r.a1[0], r.a1[1]};
                ev->region = {frac(r.a0[0], r.rest[0]), frac(r.a0[1], r.rest[0]), frac(r.a1[0], r.rest[1]),
                              frac(r.a1[1], r.rest[1])};
                ev->kind = s.exact ? "exact" : "point";
                hit->plane_of = plane_of, hit->plane = std::move(ev);
                p->evaluated = hit->plane;
                continue;
            }
            p->zoom_wait = false;                // its evaluation has no values of this field: the square magnified
            p->zoom_why = "field";
            continue;
        }
        p->zoom_why = gz_why(j);
        p->zoom_wait = p->zoom_why.empty();
    }
}

std::string GridPanel::gz_why(const GzJob& j) {
    // why step j.step is not evaluated now ('': it is, or is waiting its turn)
    if (gz_running_ && gz_running_->job.key == j.key) return "";
    if (gz_skip_.count(j.key)) return "skipped";
    if (gz_ran_.count(j.key) && !gz_armed_ && !gz_allowed_.count(j.key))
        return "dropped";                        // evaluated before, no longer kept: again only on a request
    const ex::OutputSet& o = *j.out;
    if (j.kind == "point") {
        if (!server) return "server";
        if (server->running_for(&o)) return "";
        if (server->phase() == "starting" && gz_load_wait_) return "loading";
        // the map's own output, built already (or small): load it, as a click or a point zoom does; a load that
        // failed is not tried again by the squares (the Source line says why; its button retries)
        if (!server->note().empty()) return "server";
        QPointer<GridPanel> self(this);
        if (server->load_then(j.out, [self] {
                if (!self) return;
                self->gz_load_wait_ = false;
                if (self->shown_ && self->zoom_on()) self->show(true);
            })) {
            gz_load_wait_ = true;
            return server->running_for(&o) ? "" : "loading";
        }
        return "server";
    }
    if (!o.box) return "box";
    if (!gz_armed_ && !gz_allowed_.count(j.key)) return "unasked";
    return "";
}

// ------------------------------------------------------------------------------------------------ the store
std::shared_ptr<GridPanel::GzKept> GridPanel::gz_get(const std::string& key) {
    for (auto it = gz_store_.begin(); it != gz_store_.end(); ++it)
        if (it->first == key) {
            gz_store_.splice(gz_store_.end(), gz_store_, it);    // the most recently used last
            return gz_store_.back().second;
        }
    return nullptr;
}

void GridPanel::gz_put(const std::string& key, std::shared_ptr<GzKept> kept) {
    for (auto it = gz_store_.begin(); it != gz_store_.end(); ++it)
        if (it->first == key) {
            gz_store_.erase(it);
            break;
        }
    gz_store_.emplace_back(key, std::move(kept));
    gz_trim();
}

void GridPanel::gz_trim() {
    // the oldest evaluations of squares not shown now dropped while they hold more than kGzKeepBytes (the squares of
    // the nested zoom shown are kept whatever their size)
    const bool keep_current = shown_ && zoom_on();
    double held = 0;
    for (const auto& [k, v] : gz_store_)
        if (!(keep_current && gz_current_.count(k))) v->plane.reset(), held += v->bytes;
    for (auto it = gz_store_.begin(); it != gz_store_.end() && held > ex::kGzKeepBytes;) {
        if (keep_current && gz_current_.count(it->first)) {
            ++it;
            continue;
        }
        held -= it->second->bytes;
        it = gz_store_.erase(it);
    }
}

void GridPanel::gz_rearm() {
    // an explicit request for the squares (a drag, Reset, the kind or resolution chosen, Evaluate): the ones that
    // failed or were declined are tried again, and the next request's exact runs may start
    gz_skip_.clear();
    gz_note_.clear();
    gz_armed_ = true;
}

// ------------------------------------------------------------------------------------------------ the runs
void GridPanel::gz_schedule(const GridRequest& q) {
    // the squares of the request still to evaluate, in step order (the one running not again); the next starts
    if (!q.zoom || q.zoom->kind == "view") {
        gz_queue_.clear();
        gz_armed_ = false;
        gz_current_.clear();
        gz_whys_.clear();
        gz_trim();
        gz_update_state();
        return;
    }
    const std::string run = gz_running_ ? gz_running_->job.key : std::string();
    std::vector<GzJob> jobs;
    std::set<std::string> seen;
    std::map<std::string, int> whys;
    for (size_t k = 1; k < q.panels.size(); k++) {
        const auto& p = q.panels[k];
        if (!p) continue;
        if (!p->zoom_why.empty()) whys[p->zoom_why]++;
        if (p->evaluated || !p->zoom_wait) continue;
        GzJob j = gz_job(*p, q, int(k));
        if (seen.count(j.key) || j.key == run) continue;
        seen.insert(j.key);
        jobs.push_back(std::move(j));
    }
    gz_trim();                                   // (the squares shown now kept, older ones up to kGzKeepBytes)
    if (gz_armed_) {                             // the runs this request asked for (each starts once)
        gz_allowed_.clear();
        for (const auto& j : jobs) gz_allowed_.insert(j.key);
    }
    gz_armed_ = false;
    gz_queue_ = std::move(jobs);
    gz_whys_ = std::move(whys);
    gz_next();
    gz_update_state();
}

void GridPanel::gz_next() {
    // the next square waiting starts (none while one runs; an exact one waits for the map's zoom)
    if (gz_running_) return;
    while (!gz_queue_.empty()) {
        const GzJob j = gz_queue_.front();
        if (j.kind == "exact" && zoom && zoom->running()) break;   // after it (zoom_next)
        gz_queue_.erase(gz_queue_.begin());
        if (!gz_batch_) gz_batch_ = std::make_pair(0, std::vector<double>{});
        if (j.kind == "point" ? gz_start_point(j) : gz_start_exact(j)) {
            gz_tick_->start();
            break;
        }
    }
    gz_update_state();
}

bool GridPanel::gz_start_point(const GzJob& j) {
    if (!server || !server->running_for(j.out.get())) return false;
    ex::ZoomRegion zr;
    zr.axis = j.axis, zr.index = j.index, zr.thickness = 1, zr.rest = j.rest, zr.a0 = j.a0, zr.a1 = j.a1, zr.res = j.res;
    ex::PointZoomPlan plan = ex::point_zoom_plan(*j.out, zr, 1);   // one point per pixel, on the panel's plane
    if (!plan.note.empty()) {
        gz_skip_.insert(j.key);
        gz_note_ = "⚠ point values: " + plan.note;
        return false;
    }
    if (j.out->dim == 3 && j.pos) plan.along = {*j.pos};
    auto shot = std::make_shared<ZoomShot>();
    shot->out = j.out;
    shot->region = zr;
    shot->region.a0 = plan.e0, shot->region.a1 = plan.e1;
    shot->i0 = plan.i0;
    shot->exact = false;
    shot->sub = plan.sub;
    shot->ps = j.out->estimator_label() == "PS-DTFE";
    gz_running_ = GzRun{j, clk::now(), std::nullopt, std::nullopt, std::nullopt};
    gz_ran_.insert(j.key);
    gz_allowed_.erase(j.key);
    QPointer<GridPanel> self(this);
    const std::string key = j.key;
    gz_point_cancel_ = server->point_zoom(
        plan,
        [self, key](uint64_t a, uint64_t b) {
            if (!self || !self->gz_running_ || self->gz_running_->job.key != key || b == 0) return;
            self->gz_running_->frac = std::min(1.0, double(a) / double(b));
            self->gz_update_state();
        },
        [self, key, shot](std::shared_ptr<ex::ZoomFields> f) {
            if (!self) return;
            shot->fields = std::move(f);
            auto kept = std::make_shared<GzKept>();
            kept->bytes = shot_bytes(*shot);
            kept->shot = shot;
            self->gz_done(key, kept, std::nullopt);
        },
        [self, key](const std::string& why) {
            if (!self || !self->gz_running_ || self->gz_running_->job.key != key) return;
            self->gz_failed("point", why);
        });
    return true;
}

bool GridPanel::gz_start_exact(const GzJob& j) {
    const auto o = j.out;
    ex::ZoomRegion zr;
    zr.axis = j.axis, zr.index = j.index, zr.thickness = 1, zr.rest = j.rest, zr.a0 = j.a0, zr.a1 = j.a1, zr.res = j.res;
    ex::PlanOptions po;
    po.repo = repo;
    po.ic_roots = ex::ic_search_roots(data_root ? data_root() : std::string());
    if (server && server->running_for(o.get())) po.server_partitions = server->n_partitions();   // its cache
    if (server) po.cache_dir = server->cache_dir_for(*o);   // the Tessellation folder chosen there
    po.make_dir = false;                         // first the plan alone (the question before a long one)
    ex::ExactPlan plan;
    try {
        plan = ex::exact_zoom_plan(*o, zr, po);
    } catch (const std::exception& e) {
        plan.note = e.what();
    }
    if (plan.cmd.empty()) {
        gz_skip_.insert(j.key);
        gz_note_ = "⚠ exact cell averages: " + plan.note;
        return false;
    }
    std::vector<GzJob> same{j};
    for (const auto& q : gz_queue_)
        if (q.kind == "exact" && q.out->root == o->root) same.push_back(q);
    QWidget* owner = qobject_cast<QWidget*>(parent());
    if (!heavy_ok(owner, "Exact zoom",
                  plan.ps ? "An exact zoom runs PS-DTFE over the whole snapshot again; it"
                          : "An exact zoom runs DTFE on the region; it",
                  std::nullopt, confirm_heavy ? confirm_heavy : zoom ? zoom->confirm_heavy : nullptr, status)) {
        gz_decline(same, "exact cell averages not started: a DTFE run is going");
        return false;
    }
    const auto est = ex::exact_zoom_estimate(plan);
    if (est && est->seconds > ex::kExactConfirmSeconds && !gz_agreed_.count(j.key)) {
        const std::string text = ex::exact_confirm_text(*est, int(same.size()));
        // (the map's zoom's question when none of its own is set: the same dialog, the tests' answer)
        const auto& ask = confirm_long ? confirm_long : zoom ? zoom->confirm_long : confirm_long;
        const bool go = ask ? ask(text) : QMessageBox::question(owner, "Exact zoom", qs(text)) == QMessageBox::Yes;
        if (!go) {
            gz_decline(same, "exact cell averages not started (Evaluate asks again)");
            return false;
        }
    }
    for (const auto& s : same) gz_agreed_.insert(s.key);
    po.make_dir = true;
    try {
        plan = ex::exact_zoom_plan(*o, zr, po);
    } catch (const std::exception& e) {
        plan.cmd.clear();
        plan.note = e.what();
    }
    if (plan.cmd.empty()) {
        gz_skip_.insert(j.key);
        gz_note_ = "⚠ exact cell averages: " + plan.note;
        return false;
    }
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = zr;
    shot->region.a0 = plan.e0, shot->region.a1 = plan.e1;   // the region as the run grids it
    shot->i0 = plan.i0;
    shot->exact = true;
    shot->ps = plan.ps;
    shot->mass_weighted_map = plan.mass_weighted_map;
    gz_running_ = GzRun{j, clk::now(), est ? std::optional<double>(est->seconds) : std::nullopt, std::nullopt,
                        std::nullopt};
    gz_ran_.insert(j.key);                       // (a run, once: again only on a request)
    gz_allowed_.erase(j.key);
    gz_join();
    gz_exact_ = std::make_shared<ex::ExactRun>();
    auto run = gz_exact_;
    const std::string key = j.key;
    gz_thread_ = std::thread([this, plan, run, shot, key] {
        std::string why;
        try {
            ex::run_exact(plan, *run, [this](const std::string& s) {
                QMetaObject::invokeMethod(this, [this, s] { gz_progress(s); }, Qt::QueuedConnection);
            });
            shot->fields = std::make_shared<ex::ZoomFields>(ex::load_exact_fields(plan.root, plan.grid, shot->out->redshift));
        } catch (const std::exception& e) {
            why = e.what();
        }
        std::error_code ec;
        fs::remove_all(plan.out_dir, ec);
        if (why.empty()) {
            auto kept = std::make_shared<GzKept>();
            kept->bytes = shot_bytes(*shot);
            kept->shot = shot;
            QMetaObject::invokeMethod(this, [this, key, kept] { gz_done(key, kept, std::nullopt); },
                                      Qt::QueuedConnection);
        } else {
            QMetaObject::invokeMethod(this, [this, key, why] {
                if (gz_running_ && gz_running_->job.key == key) gz_failed("exact", why);
            }, Qt::QueuedConnection);
        }
    });
    return true;
}

void GridPanel::gz_decline(const std::vector<GzJob>& jobs, const std::string& note) {
    std::set<std::string> keys;
    for (const auto& j : jobs) {
        gz_skip_.insert(j.key);
        keys.insert(j.key);
    }
    gz_queue_.erase(std::remove_if(gz_queue_.begin(), gz_queue_.end(), [&](const GzJob& j) { return keys.count(j.key) > 0; }),
                    gz_queue_.end());
    gz_note_ = note;
}

void GridPanel::gz_done(const std::string& key, std::shared_ptr<GzKept> kept, std::optional<double>) {
    // a square's evaluation arrived: into the store, the grid again, the next one
    std::optional<double> sec;
    std::optional<GzRun> run;
    if (gz_running_ && gz_running_->job.key == key) {
        run = gz_running_;
        sec = since(gz_running_->t0);
        if (gz_running_->job.kind == "exact") gz_join();
        gz_running_.reset();
        gz_point_cancel_.reset();
    }
    gz_put(key, std::move(kept));
    if (sec) {
        gz_note_ = pf("square %d: %s in %.1f s", run->job.step + 1,
                      run->job.kind == "exact" ? "exact cell averages" : "point values", *sec);
        if (gz_batch_) {
            gz_batch_->first++;
            gz_batch_->second.push_back(*sec);
        }
    }
    if (zoom && run && run->job.kind == "exact") zoom->set_state(zoom->state_text());   // (nothing of the map's)
    if (shown_ && zoom_on()) show(true);         // (schedules the next)
    else gz_next();
}

void GridPanel::gz_failed(const std::string& kind, const std::string& why) {
    // the square running failed (kind 'point': the point evaluator, 'exact': the exact run)
    if (!gz_running_ || gz_running_->job.kind != kind) return;
    const GzRun run = *gz_running_;
    if (kind == "exact") gz_join();
    gz_running_.reset();
    gz_point_cancel_.reset();
    gz_skip_.insert(run.job.key);
    if (why == "cancelled") gz_decline(gz_queue_, pf("cancelled at square %d", run.job.step + 1));
    else gz_note_ = pf("⚠ square %d: ", run.job.step + 1) + why;
    if (shown_ && zoom_on()) show(true);         // its label: magnified, not evaluating
    else gz_next();
}

void GridPanel::gz_progress(const std::string& text) {
    // the exact run's progress line: its partitions, the program's own time left
    if (!gz_running_ || gz_running_->job.kind != "exact") return;
    static const std::regex part(R"(partition (\d+) of (\d+))");
    static const std::regex eta(R"(about ((?:\d+h\s*)?(?:\d+m\s*)?(?:\d+s)?) left)");
    std::smatch m;
    if (std::regex_search(text, m, part) && std::stoll(m[2].str()) > 0)
        gz_running_->frac = std::min(1.0, double(std::stoll(m[1].str())) / double(std::stoll(m[2].str())));
    if (std::regex_search(text, m, eta)) {
        const std::string t = m[1].str();
        double s = 0;
        bool any = false;
        for (const auto& [u, f] : std::initializer_list<std::pair<const char*, double>>{{"h", 3600}, {"m", 60}, {"s", 1}}) {
            std::smatch g;
            if (std::regex_search(t, g, std::regex(std::string(R"((\d+))") + u))) {
                s += std::stod(g[1].str()) * f;
                any = true;
            }
        }
        if (any) gz_running_->eta = std::make_pair(s, clk::now());
    }
    gz_update_state();
}

void GridPanel::gz_join() {
    // (called on a finished run, before the next, and on closing: the run is then ended first, by the destructor)
    if (gz_thread_.joinable()) gz_thread_.join();
}

void GridPanel::gz_update_state() {
    // the bar beside Evaluate and the line under it while a square is evaluated: which panel (and which of the
    // squares asked for), how long it has run, about how long it still takes, the ones after it; why other squares
    // are shown magnified and the last outcome go to the tooltips and the status line
    if (!zoom_kind_) return;
    const std::string kind = ss(zoom_kind_->currentData().toString());
    const bool on = zoom_on() && shown_ && kind != "view";
    zoom_cancel_->setEnabled(!gz_queue_.empty() || gz_running_.has_value());
    if (!gz_running_ && gz_queue_.empty()) gz_batch_.reset();
    if (gz_running_) {
        const GzRun& run = *gz_running_;
        const int done = gz_batch_ ? gz_batch_->first : 0;
        const std::vector<double> secs = gz_batch_ ? gz_batch_->second : std::vector<double>{};
        const int i = done + 1, total = done + 1 + int(gz_queue_.size());
        const double el = since(run.t0);
        std::optional<double> left;
        if (run.eta)                             // the program's own estimate, counted down
            left = std::max(run.eta->first - since(run.eta->second), 0.0);
        else if (run.frac && *run.frac >= 0.05)  // the partitions (points) done so far: the pace
            left = el * (1.0 - *run.frac) / *run.frac;
        else if (run.about)                      // the run's estimate (exact_zoom_estimate)
            left = std::max(*run.about - el, 0.0);
        else if (!secs.empty()) {                // as long as the squares before it took
            double s = 0;
            for (double v : secs) s += v;
            left = std::max(s / double(secs.size()) - el, 0.0);
        }
        if (run.frac) {
            zoom_bar_->setRange(0, 1000);
            zoom_bar_->setValue(int(std::lround(1000 * *run.frac)));
        } else if (left && el + *left > 0) {
            zoom_bar_->setRange(0, 1000);
            zoom_bar_->setValue(int(std::lround(1000 * std::min(el / (el + *left), 0.99))));
        } else {
            zoom_bar_->setRange(0, 0);           // busy: nothing to measure by yet
        }
        const char* what = run.job.kind == "exact" ? "exact cell averages" : "point values";
        std::string text = pf("Panel %d (%d of %d), %s: %d:%02d", run.job.step + 1, i, total, what, int(el) / 60,
                              int(el) % 60);
        if (left) text += ", about " + ex::fmt_duration(*left) + " left";
        const size_t n = gz_queue_.size();
        if (n) {
            // each as long as the ones done took, else as this one will (its pace, its estimate)
            std::optional<double> each;
            if (!secs.empty()) {
                double s = 0;
                for (double v : secs) s += v;
                each = s / double(secs.size());
            } else if (left) {
                each = el + *left;
            } else {
                each = run.about;
            }
            text += pf("; then %zu more", n) + (each && *each > 0 ? ", about " + ex::fmt_duration(*each * double(n)) : "");
        }
        zoom_time_->setText(qs(text));
    }
    zoom_bar_->setVisible(gz_running_.has_value());
    zoom_time_->setVisible(gz_running_.has_value());
    std::vector<std::string> parts;
    static const std::map<std::string, std::string> names = {
        {"server", "point values need this output's tessellation (Zoom tab, Source: build or load it)"},
        {"loading", "the tessellation is loading"},
        {"unasked", "press Evaluate for exact cell averages (stepping the slice or redshift starts no run)"},
        {"box", "the output's box is unknown"},
        {"field", "the evaluation has no values of this field"},
        {"skipped", "not evaluated (Evaluate tries again)"},
        {"dropped", "evaluated before, no longer kept in memory (Evaluate runs them again)"}};
    if (on)
        for (const auto& [why, n] : gz_whys_)
            if (auto it = names.find(why); it != names.end())
                parts.push_back(pf("%d square%s magnified: ", n, n != 1 ? "s" : "") + it->second);
    if (!gz_note_.empty()) parts.push_back(gz_note_);
    std::string text;
    if (on)
        for (size_t k = 0; k < parts.size(); k++) text += (k ? "; " : "") + parts[k];
    if (text != gz_text_) {
        gz_text_ = text;
        if (!text.empty() && status) status("nested zoom: " + text);
    }
    const QString tip = qs(text.empty() ? std::string("Evaluate the squares not evaluated yet") : text);
    zoom_bar_->setToolTip(tip);
    zoom_time_->setToolTip(tip);
}

}  // namespace lamina::app
