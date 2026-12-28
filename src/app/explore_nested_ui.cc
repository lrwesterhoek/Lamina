// The nested zoom (tests/reference/gui/explore_grid.py GridMixin, the nested zoom and its squares evaluated again): its rows on
// the Zoom page (Layout, Reset the squares, the line under them), its own panels beside the figure grid's, the squares
// taken from the map's zooms or dragged on the panels, the panels that follow the map, and the evaluations of the squares
// -- point values from the loaded tessellation or exact cell averages from a run of the program on the square -- one after
// the other in step order, kept in their own store (the squares shown are never dropped). Nothing is evaluated without
// Evaluate; what is asked for goes on when another picture is shown.
#include "explore_grid_ui.h"

#include <QComboBox>
#include <QGroupBox>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <tuple>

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

// a region as fractions of the one around it, and back
ex::Square inside(const ex::Square& p, const ex::Square& r) {
    const double w = p[1] - p[0], h = p[3] - p[2];
    return {(r[0] - p[0]) / w, (r[1] - p[0]) / w, (r[2] - p[2]) / h, (r[3] - p[2]) / h};
}
ex::Square outside(const ex::Square& p, const ex::Square& rel) {
    const double w = p[1] - p[0], h = p[3] - p[2];
    return {p[0] + rel[0] * w, p[0] + rel[1] * w, p[2] + rel[2] * h, p[2] + rel[3] * h};
}

double shot_bytes(const ZoomShot& s) {
    double b = 0;
    if (s.fields)
        for (const auto& [k, v] : s.fields->data) b += double(v.size()) * sizeof(double);
    return b;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the controls
void GridPanel::build_zoom() {
    auto* row = new WrapRow;
    row->addWidget(new QLabel("Layout"));
    row->join();
    zoom_layout_ = new QComboBox;
    for (int i = 0; i < layout_->count(); i++) zoom_layout_->addItem(layout_->itemText(i), layout_->itemData(i));
    zoom_layout_->setCurrentIndex(zoom_layout_->findData("2x2"));
    row->addWidget(zoom_layout_);
    zoom_reset_ = new QPushButton("Reset the squares");
    row->addWidget(zoom_reset_);
    zoom_line_ = new QLabel;
    zoom_line_->setWordWrap(true);
    zoom_line_->setStyleSheet("color: gray");
    zoom->add_nested(row, zoom_line_);
    gz_tick_ = new QTimer(this);
    gz_tick_->setInterval(500);
    connect(gz_tick_, &QTimer::timeout, this, [this] {
        if (!gz_running_) gz_tick_->stop();
        if (run_changed) run_changed();
    });
    connect(zoom_layout_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (hold_ || !nested_) return;
        sync_rows();
        map_rows(false);
        if (shown_) show(true);
    });
    connect(zoom_reset_, &QPushButton::clicked, this, [this] { zoom_clear(); });
}

boost::json::object GridPanel::state() const {
    return {{"layout", layout_->currentData().toString().toStdString()},
            {"shared", shared_user_ ? *shared_user_ : shared()},
            {"merge", merge_->isChecked()},
            {"nested_layout", zoom_layout_->currentData().toString().toStdString()}};
}

void GridPanel::restore_state(const boost::json::object& d) {
    auto ticked = [&](const char* k, QCheckBox* b) {
        if (const auto* v = d.if_contains(k); v && v->is_bool()) b->setChecked(v->as_bool());
    };
    auto choose = [&](const char* k, QComboBox* b) {
        const auto* v = d.if_contains(k);
        const int i = v && v->is_string() ? b->findData(QString::fromStdString(std::string(v->as_string()))) : -1;
        if (i >= 0) b->setCurrentIndex(i);
    };
    const QSignalBlocker b0(per_field_), b1(merge_), b2(zoom_layout_);
    choose("layout", layout_);
    if (const auto* v = d.if_contains("shared"); v && v->is_bool()) (v->as_bool() ? per_field_ : per_panel_)->setChecked(true);
    ticked("merge", merge_);
    choose("nested_layout", zoom_layout_);
    const auto* old = d.if_contains("nested");   // (older versions: a tick that made the grid the nested zoom)
    old_nested_ = old && old->is_bool() && old->as_bool();
    if (old_nested_) choose("layout", zoom_layout_);
    update_merge();
}

bool GridPanel::zoom_exact_running() const { return gz_running_ && gz_running_->job.kind == "exact"; }

bool GridPanel::zoom_busy() const {
    return gz_running_ || !gz_queue_.empty() || (gz_load_wait_ && server && server->phase() == "starting");
}

// ---- the figure grid's panels and the nested zoom's take turns on the table
void GridPanel::swap(bool nested) {
    const bool hold = hold_;
    hold_ = true;
    auto now = rows_now();
    for (int i = 0; i < table_->rowCount(); i++) set_row(i, nullptr);
    kept_ = std::exchange(parked_, std::move(now));
    nested_ = nested;
    sync_rows();
    hold_ = hold;
    for (QWidget* w : own_) w->setVisible(!nested);
    table_->verticalHeader()->setVisible(nested);     // (its steps as numbered on the panels, around the grid)
    if (auto* box = qobject_cast<QGroupBox*>(table_->parentWidget())) box->setTitle(nested ? "Nested zoom" : "Figure grid");
    update_merge();
}

// the map in the panels: in every one ('all') or in those with nothing chosen
void GridPanel::map_rows(bool all) {
    const GridContext c = context_();
    if (!c.current) return;
    const auto [rows, cols] = dims();
    const bool hold = hold_;
    hold_ = true;
    for (int i = 0; i < rows * cols; i++)
        if (all || !row(i)) set_row(i, c.current, c.field, c.component);
    hold_ = hold;
    update_merge();
}

void GridPanel::open(bool nested, const std::vector<ex::Square>& zoomed) {
    const GridContext c = context_();
    if (!c.current) return;
    const bool was = shown_ && nested_;
    if (nested != nested_) swap(nested);
    if (nested && !was) {
        plain_ = false;
        gz_note_.clear();
        const std::array<std::string, 3> now{c.current->root, c.field, c.component};
        outputs_ = c.outputs;
        const auto [rows, cols] = dims();
        const bool hold = hold_;
        hold_ = true;
        for (int i = 0; i < rows * cols; i++)          // those that showed the map show it still
            if (const auto p = row(i); p && std::array<std::string, 3>{p->out->root, p->field, p->shows()} == map_was_)
                set_row(i, c.current, c.field, c.component);
        hold_ = hold;
        map_was_ = now;
        zoom_rels(rows * cols, c.axis);
        zoom_take(zoomed);
        map_rows(false);
    }
    bool any = false;
    const auto [nr, nc] = dims();
    for (int i = 0; i < nr * nc && !any; i++) any = row(i).has_value();
    if (!any) map_rows(true);                    // nothing chosen: the map in every panel
    show(true);
}

GridPanel::NestedLook GridPanel::nested_look() const {
    return {nested_ ? rows_now() : parked_, zoom_rel_, zoom_axis_, zoom_layout_->currentData().toString().toStdString(), taken_, map_was_};
}

void GridPanel::set_nested(const NestedLook& l) {
    zoom_rel_ = l.squares, zoom_axis_ = l.axis, taken_ = l.taken, map_was_ = l.map;
    gz_note_.clear();
    const bool hold = hold_;
    hold_ = true;
    if (const int i = zoom_layout_->findData(QString::fromStdString(l.layout)); i >= 0) zoom_layout_->setCurrentIndex(i);
    if (nested_) {
        for (int i = 0; i < table_->rowCount(); i++) set_row(i, nullptr);
        kept_ = l.rows;
        sync_rows();
    } else {
        parked_ = l.rows;
    }
    hold_ = hold;
    update_merge();
    if (shown_ && nested_) show(true);
}

void GridPanel::zoom_take(const std::vector<ex::Square>& zoomed) {
    const auto same = [&] {
        if (zoomed.size() != taken_.size()) return false;
        for (size_t k = 0; k < zoomed.size(); k++)
            for (size_t j = 0; j < 4; j++) {
                const size_t a = j < 2 ? 0 : 2;
                if (std::fabs(zoomed[k][j] - taken_[k][j]) > 0.03 * (zoomed[k][a + 1] - zoomed[k][a])) return false;
            }
        return true;
    };
    if (zoomed.empty() || same()) return;
    taken_ = zoomed;
    // the square around each inside the square before it; one that lies elsewhere starts from the last that holds it
    std::vector<ex::Square> chain;
    for (const auto& z : zoomed)
        for (;;) {
            const ex::Square parent = chain.empty() ? ex::kZoomFull : chain.back();
            const ex::Square r = inside(parent, z);
            if (!chain.empty() && std::min({r[0], r[2], 1 - r[1], 1 - r[3]}) < -0.02) {
                chain.pop_back();
                continue;
            }
            const ex::Square sq = ex::zoom_square(r[0], r[1], r[2], r[3]);
            if (sq[1] - sq[0] < 0.98) chain.push_back(outside(parent, sq));
            break;
        }
    if (chain.empty()) return;
    const int most = 8;                                // (the largest layout, less the whole slice)
    if (int(chain.size()) > most) chain.erase(chain.begin(), chain.end() - most);
    zoom_rel_.clear();
    for (size_t k = 0; k < chain.size(); k++) zoom_rel_[int(k) + 1] = inside(k ? chain[k - 1] : ex::kZoomFull, chain[k]);
    const auto [rows, cols] = dims();
    const int need = int(chain.size()) + 1;
    if (rows * cols == need) return;
    int best = -1, panels = 0;
    for (int i = 0; i < zoom_layout_->count(); i++) {
        const auto d = zoom_layout_->itemData(i).toString().split('x');
        const int n = d.value(0).toInt() * d.value(1).toInt();
        if (n >= need && (best < 0 || n < panels)) best = i, panels = n;
    }
    const bool hold = hold_;
    hold_ = true;
    zoom_layout_->setCurrentIndex(best);
    sync_rows();
    hold_ = hold;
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

void GridPanel::zoom_clear() {
    zoom_rel_.clear();
    gz_note_.clear();
    if (shown_ && nested_) show(true);
}

void GridPanel::zoom_set(int step, const ex::Square& rel) {
    const auto [rows, cols] = dims();
    zoom_rels(rows * cols, context_().axis);
    zoom_rel_[step] = ex::zoom_square(rel[0], rel[1], rel[2], rel[3]);
    gz_note_.clear();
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
        gz_note_ = "No panel after this one: choose a larger layout";
        gz_say();
        return;
    }
    auto clamp = [](double f) { return std::min(std::max(f, 0.0), 1.0); };
    const double a0 = clamp((std::min(x0, x1) - ox) / T), a1 = clamp((std::max(x0, x1) - ox) / T);
    const double b0 = clamp(1.0 - (std::max(y0, y1) - oy) / T), b1 = clamp(1.0 - (std::min(y0, y1) - oy) / T);
    if (!(a1 > a0) || !(b1 > b0)) return;
    zoom_set(step + 1, {a0, a1, b0, b1});
}

// another kind or size: starts nothing, the squares evaluated so are shown (Magnify: all of them magnified)
void GridPanel::zoom_choice() {
    if (!shown_ || !zoom_on()) return;
    plain_ = zoom->kind() == "view";
    gz_note_.clear();
    show(true);
}

void GridPanel::zoom_evaluate() {
    if (!shown_ || !zoom_on() || zoom->kind() == "view") return;
    auto q = request();
    if (!q) return;
    gz_attach(*q);
    gz_note_.clear();
    std::vector<GzJob> jobs;
    for (const auto& j : gz_to_do_)
        if (!(gz_running_ && gz_running_->job.key == j.key) &&
            std::none_of(jobs.begin(), jobs.end(), [&](const GzJob& x) { return x.key == j.key; }))
            jobs.push_back(j);
    gz_queue_ = std::move(jobs);
    gz_load_wait_ = false;
    gz_agreed_.clear();                          // (a long one is asked about again)
    gz_next();
    show(true);
}

void GridPanel::zoom_cancel() {
    // the squares waiting, the load they wait for, the exact run going and the point evaluation going (its answer is dropped)
    gz_queue_.clear();
    if (std::exchange(gz_load_wait_, false) && server) server->cancel_load();
    if (gz_running_) {
        if (gz_running_->job.kind == "exact" && gz_exact_) {
            gz_exact_->cancel = true;
            gz_exact_->kill();                   // (its failure, 'cancelled', comes back to gz_failed)
        } else if (gz_point_cancel_) {
            *gz_point_cancel_ = true;
        }
        gz_cancelling_ = true;
    } else {
        gz_note_ = "Cancelled";
    }
    gz_again();
}

void GridPanel::zoom_next() { gz_next(); }

// the tessellation the squares wait for was not loaded
void GridPanel::zoom_load_ended() {
    if (std::exchange(gz_load_wait_, false)) {
        gz_queue_.erase(std::remove_if(gz_queue_.begin(), gz_queue_.end(), [](const GzJob& j) { return j.kind == "point"; }), gz_queue_.end());
        gz_note_ = "Tessellation not loaded";
    }
    gz_again();
}

std::string GridPanel::evaluate_why() const {
    if (gz_new_ > 0) return "";
    return gz_running_ || !gz_queue_.empty() ? "A zoom is running" : gz_boxless_ ? "The box size is unknown" : "All squares are evaluated";
}

std::optional<ViewLine::Run> GridPanel::zoom_run() const {
    if (!gz_running_ && gz_queue_.empty()) return std::nullopt;
    ViewLine::Run r;
    if (gz_cancelling_) {
        r.text = "Cancelling…", r.can_cancel = false;
        return r;
    }
    if (!gz_running_) {
        r.text = gz_load_wait_ ? "Loading the tessellation…" : "Waiting for the zoom that runs";
        return r;
    }
    const GzRun& run = *gz_running_;
    const std::vector<double> secs = gz_batch_ ? gz_batch_->second : std::vector<double>{};
    const double el = since(run.t0);
    double mean = 0;
    for (double v : secs) mean += v / double(secs.size());
    std::optional<double> left;
    if (run.eta)                                 // the program's own estimate, counted down
        left = std::max(run.eta->first - since(run.eta->second), 0.0);
    else if (run.frac && *run.frac >= 0.05)      // the partitions (points) done so far: the pace
        left = el * (1.0 - *run.frac) / *run.frac;
    else if (run.about)                          // the run's estimate (exact_zoom_estimate)
        left = std::max(*run.about - el, 0.0);
    else if (!secs.empty())                      // as long as the squares before it took
        left = std::max(mean - el, 0.0);
    if (run.frac) r.total = 1000, r.done = int(std::lround(1000 * *run.frac));
    else if (left && el + *left > 0) r.total = 1000, r.done = int(std::lround(1000 * std::min(el / (el + *left), 0.99)));
    r.text = pf("Panel %d of %d", run.job.step + 1, run.job.panels);
    if (left) r.text += ", about " + times::duration(*left) + " left";
    // the squares after it: each as long as those done took, else as this one will (of another kind or size: unknown)
    const bool alike = std::all_of(gz_queue_.begin(), gz_queue_.end(), [&](const GzJob& j) { return j.kind == run.job.kind && j.res == run.job.res; });
    if (const size_t n = gz_queue_.size(); left && n && alike)
        r.text += ", " + times::duration(*left + double(n) * (secs.empty() ? el + *left : mean)) + " in all";
    return r;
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
    z.kind = zoom->kind();
    z.res = zoom->res();
    z.regions = ex::zoom_regions(z.rel);
    return z;
}

GridPanel::GzJob GridPanel::gz_job(const GridPanelSpec& p, const GridRequest& q, int k) const {
    // step k's evaluation of panel p: its output, the slice the panel shows (choice 26), the region (Mpc) and its key
    const ex::OutputSet& o = *p.out;
    const GridZoom& z = *q.zoom;
    GzJob j;
    j.kind = z.kind;
    j.step = k, j.panels = int(q.panels.size());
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
    if (o.dim == 3)                              // point values on the plane the panel shows: the hi-res slice's own
        j.pos = p.hires && q.at ? *q.at
                                : lo[size_t(j.axis)] + (double(j.index) + 0.5) * len[size_t(j.axis)] / double(o.n);
    j.own_plane = o.dim == 3 && p.hires && q.at;
    j.key = gz_key(j, j.kind == "exact", j.res);
    j.place = pf("%d|%lld|%.9f|%.9f|%.9f|%.9f|%.9f|", j.axis, (long long)j.index, j.a0[0], j.a0[1], j.a1[0], j.a1[1],
                 j.own_plane ? *j.pos : 0.0) + o.root;
    return j;
}

std::string GridPanel::gz_key(const GzJob& j, bool exact, int res) const {
    ex::ZoomRegion zr = j.region();
    zr.res = res;
    const auto key = zoom_memo_key(*j.out, zr, exact, server ? server->chosen(*j.out) : std::pair<std::string, std::string>());
    return j.own_plane && !exact ? pf("at|%.9f|", *j.pos) + key : key;
}

// the square's values in memory: of the kind and size asked for, else of that kind, else of another; the map's zooms too
std::shared_ptr<GridPanel::GzKept> GridPanel::gz_find(const GzJob& j) {
    if (auto hit = gz_get(j.key)) return hit;
    std::string best;
    for (const auto& [key, kept] : gz_store_)
        if (kept->place == j.place && key == gz_key(j, kept->shot->exact, kept->shot->region.res) &&
            (best.empty() || kept->shot->exact == (j.kind == "exact")))
            best = key;
    const auto other = best.empty() ? nullptr : gz_get(best);
    const auto of_map = zoom->find(*j.out, j.region(), j.kind == "exact");
    if (of_map && !(j.own_plane && !of_map->exact)) {
        const bool kind = of_map->exact == (j.kind == "exact");
        if (!other || (kind && (of_map->region.res == j.res || other->shot->exact != of_map->exact))) {
            auto kept = std::make_shared<GzKept>();
            kept->shot = of_map, kept->bytes = shot_bytes(*of_map), kept->place = j.place;
            gz_put(gz_key(j, of_map->exact, of_map->region.res), kept);
            return kept;
        }
    }
    return other;
}

void GridPanel::gz_attach(GridRequest& q) {
    // each zoomed step's values in memory ('evaluated': its plane of the panel's field, the region it covers, its
    // extent), else whether they are on the way ('zoom_wait'); the squares Evaluate would make
    gz_current_.clear(), gz_to_do_.clear();
    gz_magnified_ = gz_no_field_ = gz_new_ = 0;
    gz_boxless_ = false;
    GridZoom& z = *q.zoom;
    const std::string kind = z.kind;
    std::vector<std::optional<GzJob>> jobs(q.panels.size());
    for (size_t k = 1; k < jobs.size(); k++)
        if (q.panels[k]) jobs[k] = gz_job(*q.panels[k], q, int(k)), gz_current_.insert(jobs[k]->place);
    gz_queue_.erase(std::remove_if(gz_queue_.begin(), gz_queue_.end(), [this](const GzJob& j) { return !gz_current_.count(j.place); }),
                    gz_queue_.end());            // (its square is another one now)
    const auto coming = [this](const GzJob& j) {
        return (gz_running_ && gz_running_->job.place == j.place) ||
               std::any_of(gz_queue_.begin(), gz_queue_.end(), [&](const GzJob& x) { return x.place == j.place; });
    };
    for (size_t k = 1; k < q.panels.size(); k++) {
        auto& p = q.panels[k];
        if (!p || (kind == "view" && (plain_ || p->thickness > 1))) continue;
        const GzJob& j = *jobs[k];
        const auto hit = gz_find(j);
        const bool made = hit && hit->shot->exact == (kind == "exact") && hit->shot->region.res == j.res;
        if (kind != "view" && !made) {
            if (kind == "exact" && !j.out->box) {
                gz_boxless_ = true;
            } else {
                gz_to_do_.push_back(j);
                const auto asked = [&](const GzJob& x) { return x.key == j.key; };
                if (!(gz_running_ && asked(gz_running_->job)) && std::none_of(gz_queue_.begin(), gz_queue_.end(), asked)) gz_new_++;
            }
        }
        if (hit) {
            const ZoomShot& s = *hit->shot;
            const std::string plane_of = p->field + "|" + p->shows();
            if (hit->plane && hit->plane_of == plane_of) {
                p->evaluated = hit->plane;
                continue;
            }
            const auto along = [&](int a) { return std::string(1, "xyz"[s.region.rest[size_t(a)]]); };
            const std::string first = p->vectors ? along(0) : p->component, second = p->vectors ? along(1) : std::string();
            if (s.fields && ex::zoom_has_plane(*s.fields, p->field, first)) {
                const ex::OutputSet& o = *s.out;
                const auto lo = o.lo(), len = o.length();
                const auto& r = s.region;
                auto frac = [&](double v, int a) { return (v - lo[size_t(a)]) / len[size_t(a)]; };
                auto ev = std::make_shared<GridEvaluated>();
                const auto cells = s.fields->shape;
                ev->n0 = cells[size_t(s.fields->dim == 2 ? 0 : r.rest[0])], ev->n1 = cells[size_t(s.fields->dim == 2 ? 1 : r.rest[1])];
                ev->take = [shot = hit->shot, field = p->field, first, second, weighted = p->vectors && ex::mass_weighted(*p->out, p->field)](
                               const GridEvaluated& to) {
                    auto plane = zoom_field_plane(*shot, field, first);
                    if (const auto other = second.empty() ? std::nullopt : zoom_field_plane(*shot, field, second)) {
                        const auto rho = weighted ? zoom_field_plane(*shot, "density", "") : std::nullopt;
                        to.vectors = std::make_shared<const ex::VectorField>(ex::vector_field(*plane, *other, rho ? &*rho : nullptr));
                        *plane = to.vectors->speed();
                    }
                    to.plane = std::move(plane->v);
                };
                ev->ext = {r.a0[0], r.a0[1], r.a1[0], r.a1[1]};
                ev->region = {frac(r.a0[0], r.rest[0]), frac(r.a0[1], r.rest[0]), frac(r.a1[0], r.rest[1]),
                              frac(r.a1[1], r.rest[1])};
                ev->kind = s.exact ? "exact" : "point";
                hit->plane_of = plane_of, hit->plane = std::move(ev);
                p->evaluated = hit->plane;
                continue;
            }
            gz_no_field_++;                      // no values of this field: the square magnified
            p->zoom_wait = !made && coming(j);
            continue;
        }
        p->zoom_wait = coming(j);
        if (!p->zoom_wait) gz_magnified_++;
    }
    if (kind == "view")
        for (const auto& p : q.panels)
            if (p && p->evaluated) z.kind = p->evaluated->kind;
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

double GridPanel::zoom_held() const {
    double b = 0;
    for (const auto& [k, v] : gz_store_)
        if (!zoom || !zoom->holds(v->shot->fields.get())) b += v->bytes;        // (the map's own count there)
    return b;
}

double GridPanel::zoom_let_go(double bytes) {
    double freed = 0;
    std::vector<std::shared_ptr<const ex::ZoomFields>> gone;
    for (auto it = gz_store_.begin(); it != gz_store_.end() && freed < bytes;) {
        if (gz_shown(*it->second)) {
            ++it;
            continue;
        }
        freed += it->second->bytes;
        gone.push_back(it->second->shot->fields);
        it = gz_store_.erase(it);
    }
    // (GB of values: given back on a thread, 0.3 s here)
    if (freed > 64e6) std::thread([g = std::move(gone)]() mutable { g.clear(); }).detach();
    return freed;
}

void GridPanel::gz_trim() {
    // the squares and the map's zooms down to zoom_keep_bytes(): the map's kept for a second look go first, then the
    // oldest squares not shown (the squares of the nested zoom shown are kept whatever their size)
    for (const auto& [k, v] : gz_store_)
        if (!gz_shown(*v)) v->plane.reset();
    const auto over = [this] { return zoom_held() + (zoom ? zoom->held_bytes() : 0) - zoom_keep_bytes(); };
    if (over() > 0 && zoom) zoom->let_go(over());
    if (over() > 0) zoom_let_go(over());
}

// ------------------------------------------------------------------------------------------------ the runs
// the picture again with what has come or gone (the nested zoom shown), else the line that says what runs
void GridPanel::gz_again() {
    if (shown_ && zoom_on()) show(true);
    else gz_say();
}

void GridPanel::gz_next() {
    // the next square waiting starts (none while one runs; an exact one waits for the map's zoom)
    if (gz_asking_) return;
    while (!gz_running_ && !gz_queue_.empty()) {
        const GzJob j = gz_queue_.front();
        if (j.kind == "exact" && zoom->running()) break;           // after it (zoom_next)
        if (j.kind == "point" && !server->running_for(j.out.get())) {
            QPointer<GridPanel> self(this);
            const auto not_loaded = [self, o = j.out] {
                if (!self || !std::exchange(self->gz_load_wait_, false)) return;
                auto& queue = self->gz_queue_;
                queue.erase(std::remove_if(queue.begin(), queue.end(), [](const GzJob& x) { return x.kind == "point"; }), queue.end());
                const std::string b = self->server->remedy(*o).button;
                const std::string todo = b == ex::kTessLoadText ? "load" : b == ex::kTessBuildText ? "build" : "";
                self->gz_note_ = "Point values need the tessellation" + (todo.empty() ? "" : ": " + todo + " it first");
                self->server->open_group();
            };
            const auto again = [self] {
                if (!self) return;
                self->gz_next();
                self->gz_again();
            };
            gz_load_wait_ = true;
            if (server->load_then(j.out, [self, again] {
                    if (self && std::exchange(self->gz_load_wait_, false)) again();
                }, [not_loaded, again] { not_loaded(), again(); }, true))
                break;                           // (loaded first; its failure or end: zoom_load_ended)
            not_loaded();
            continue;
        }
        gz_queue_.erase(gz_queue_.begin());
        if (const std::string of = j.kind + std::to_string(j.res); !gz_batch_ || gz_batch_->first != of) gz_batch_ = std::make_pair(of, std::vector<double>{});
        gz_cancelling_ = false;
        if (j.kind == "point" ? gz_start_point(j) : gz_start_exact(j)) gz_tick_->start();
    }
    if (!gz_running_ && gz_queue_.empty()) gz_batch_.reset();
    gz_say();
}

bool GridPanel::gz_start_point(const GzJob& j) {
    const ex::ZoomRegion zr = j.region();
    ex::PointZoomPlan plan = ex::point_zoom_plan(*j.out, zr, 1);   // one point per pixel, on the panel's plane
    if (!plan.note.empty()) {
        gz_note_ = "⚠ " + plan.note;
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
    shot->ps = j.out->is_ps();
    gz_running_ = GzRun{j, clk::now(), std::nullopt, std::nullopt, std::nullopt};
    QPointer<GridPanel> self(this);
    const std::string key = j.key, place = j.place;
    gz_point_cancel_ = server->point_zoom(
        plan,
        [self, key](uint64_t a, uint64_t b) {
            if (!self || !self->gz_running_ || self->gz_running_->job.key != key || b == 0) return;
            self->gz_running_->frac = std::min(1.0, double(a) / double(b));
            if (self->run_changed) self->run_changed();
        },
        [self, key, place, shot](std::shared_ptr<ex::ZoomFields> f) {
            if (!self) return;
            shot->fields = std::move(f);
            auto kept = std::make_shared<GzKept>();
            kept->bytes = shot_bytes(*shot);
            kept->shot = shot, kept->place = place;
            self->gz_done(key, kept);
        },
        [self, key](const std::string& why) {
            if (!self || !self->gz_running_ || self->gz_running_->job.key != key) return;
            self->gz_failed("point", why);
        });
    return true;
}

// an exact square: its plan first, off the window's thread (gz_planned then)
bool GridPanel::gz_start_exact(const GzJob& j) {
    gz_running_ = GzRun{j, clk::now(), std::nullopt, std::nullopt, std::nullopt, true};
    gz_join();
    gz_exact_ = std::make_shared<ex::ExactRun>();
    gz_thread_ = std::thread([this, j, options = server->plan_finder(j.out), agreed = gz_agreed_.count(j.key) > 0, run = gz_exact_] {
        const auto question = [&] { return !agreed && !run->cancel; };
        const auto a = std::make_shared<ExactAsk>(ask_exact(*j.out, j.region(), options, {}, question, false));
        QMetaObject::invokeMethod(this, [this, key = j.key, a] {
            if (gz_running_ && gz_running_->job.key == key) gz_planned(std::move(*a));
        }, Qt::QueuedConnection);
    });
    return true;
}

void GridPanel::gz_planned(ExactAsk a) {
    if (gz_exact_->cancel) {
        gz_failed("exact", ex::kCancelled);
        return;
    }
    const GzJob j = gz_running_->job;
    gz_running_.reset();
    gz_join();
    const auto o = j.out;
    const ex::ZoomRegion zr = j.region();
    if (a.missed) a = ask_exact(*o, zr, server->plan_finder(o), {}, [&] { return !gz_agreed_.count(j.key); }, true);
    const ex::ExactPlan& plan = a.plan;
    const auto not_run = [this](const std::string& why) {
        gz_note_ = why;
        gz_next();
        gz_again();
    };
    if (plan.cmd.empty()) {
        if (plan.note == server->why_not(*o)) server->open_group();
        not_run("⚠ " + plan.note);
        return;
    }
    std::vector<GzJob> same{j};
    for (const auto& q : gz_queue_)
        if (q.kind == "exact" && q.out->root == o->root) same.push_back(q);
    QWidget* owner = qobject_cast<QWidget*>(parent());
    const auto& est = a.estimate;
    const ex::Takes takes = est ? ex::exact_zoom_takes(*est, int(same.size())) : ex::Takes();
    gz_asking_ = true;                           // (events go on under the question)
    const bool go = gz_agreed_.count(j.key) ||   // (asked once for all its squares)
                    start_ok(owner, kZoomExactText, takes, takes.is_long(), [&] { return a.memory_gb; });
    gz_asking_ = false;
    if (!go) {
        gz_queue_.erase(std::remove_if(gz_queue_.begin(), gz_queue_.end(), [&](const GzJob& q) { return q.kind == "exact" && q.out->root == o->root; }),
                        gz_queue_.end());
        not_run("Not started");
        return;
    }
    for (const auto& s : same) gz_agreed_.insert(s.key);
    // (its folder made with the run; where the window's thread had to look, it plans that too)
    ex::PlanOptions po = a.options;
    po.make_dir = true;
    std::optional<ex::ExactPlan> whole;
    if (a.missed) {
        try {
            whole = ex::exact_zoom_plan(*o, zr, po);
        } catch (const std::exception& e) {
            not_run(std::string("⚠ ") + e.what());
            return;
        }
    }
    auto shot = std::make_shared<ZoomShot>();
    shot->out = o;
    shot->region = zr;
    shot->region.a0 = plan.e0, shot->region.a1 = plan.e1;   // the region as the run grids it
    shot->i0 = plan.i0;
    shot->exact = true;
    shot->ps = plan.ps;
    shot->mass_weighted_map = plan.mass_weighted_map;
    gz_running_ = GzRun{j, clk::now(), est && est->time ? std::optional<double>(est->time->seconds) : std::nullopt, std::nullopt,
                        std::nullopt};
    gz_join();
    gz_exact_ = std::make_shared<ex::ExactRun>();
    auto run = gz_exact_;
    const std::string key = j.key, place = j.place;
    gz_thread_ = std::thread([this, whole, zr, po, run, shot, key, place] {
        std::string why;
        ex::ExactPlan plan;
        try {
            if (whole) {
                plan = *whole;
            } else {
                const RememberedOnly known;
                plan = ex::exact_zoom_plan(*shot->out, zr, po);
            }
            if (plan.cmd.empty()) throw std::runtime_error(plan.note);
            ex::run_exact(plan, *run, [this](const ex::ExactStep& s) {
                QMetaObject::invokeMethod(this, [this, s] { gz_progress(s); }, Qt::QueuedConnection);
            });
            shot->fields = std::make_shared<ex::ZoomFields>(ex::load_exact_fields(plan.root, plan.grid, shot->out->redshift));
        } catch (const std::exception& e) {
            why = e.what();
        }
        std::error_code ec;
        if (!plan.out_dir.empty()) fs::remove_all(plan.out_dir, ec);
        if (why.empty()) {
            auto kept = std::make_shared<GzKept>();
            kept->bytes = shot_bytes(*shot);
            kept->shot = shot, kept->place = place;
            QMetaObject::invokeMethod(this, [this, key, kept] { gz_done(key, kept); }, Qt::QueuedConnection);
        } else {
            QMetaObject::invokeMethod(this, [this, key, why] {
                if (gz_running_ && gz_running_->job.key == key) gz_failed("exact", why);
            }, Qt::QueuedConnection);
        }
    });
    gz_tick_->start();
    gz_say();
}

void GridPanel::gz_done(const std::string& key, std::shared_ptr<GzKept> kept) {
    // a square's values arrived: into the store, the picture again, the next one
    if (gz_running_ && gz_running_->job.key == key) {
        const double sec = since(gz_running_->t0);
        if (gz_running_->job.kind == "exact") {
            gz_join();
            if (server) server->refresh();       // (it keeps the tessellation it has made)
        }
        gz_running_.reset();
        gz_point_cancel_.reset();
        gz_cancelling_ = false;
        if (gz_batch_) gz_batch_->second.push_back(sec);
    }
    gz_put(key, std::move(kept));
    gz_next();
    gz_again();
}

void GridPanel::gz_failed(const std::string& kind, const std::string& why) {
    // the square running failed (kind 'point': the point evaluator, 'exact': the exact run)
    if (!gz_running_ || gz_running_->job.kind != kind) return;
    const GzRun run = *gz_running_;
    if (kind == "exact") {
        gz_join();
        if (server) server->refresh();
    }
    gz_running_.reset();
    gz_point_cancel_.reset();
    gz_cancelling_ = false;
    if (why == ex::kCancelled) gz_note_ = pf("Cancelled at panel %d", run.job.step + 1);
    else gz_note_ = pf("⚠ Panel %d: ", run.job.step + 1) + why;
    gz_next();
    gz_again();
}

void GridPanel::gz_progress(const ex::ExactStep& s) {
    // the exact run's partitions and the program's own time left
    if (!gz_running_ || gz_running_->job.kind != "exact") return;
    if (s.total > 0) gz_running_->frac = std::min(1.0, double(s.done) / double(s.total));
    if (s.left) gz_running_->eta = std::make_pair(*s.left, clk::now());
    if (run_changed) run_changed();
}

void GridPanel::gz_join() {
    // (called on a finished run, before the next, and on closing: the run is then ended first, by the destructor)
    if (gz_thread_.joinable()) gz_thread_.join();
}

// the line under the nested zoom's rows: what went wrong, else what the squares shown magnified need
void GridPanel::gz_say() {
    std::string t = gz_note_;
    if (t.empty() && shown_ && zoom_on() && zoom->kind() != "view" && !gz_running_ && gz_queue_.empty()) {
        if (gz_magnified_) t = pf("%d panel%s magnified: press Evaluate", gz_magnified_, gz_magnified_ != 1 ? "s" : "");
        else if (gz_no_field_) t = pf("%d panel%s magnified: field not evaluated", gz_no_field_, gz_no_field_ != 1 ? "s" : "");
    }
    zoom_line_->setText(qs(t));
    if (run_changed) run_changed();
}

}  // namespace lamina::app
