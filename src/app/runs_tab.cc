#include "runs_tab.h"

#include "../posix_compat.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include <QAbstractItemView>
#include <QApplication>
#include <QColor>
#include <QDesktopServices>
#include <QFile>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QItemSelection>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QScreen>
#include <QScrollBar>
#include <QShowEvent>
#include <QSplitter>
#include <QTableWidget>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/ascii.h"
#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/run_layout.h"
#include "../analysis/run_plan.h"
#include "../analysis/util.h"
#include "missing_files.h"
#include "wrap_row.h"

namespace lamina::app {

namespace rl = lamina::runlog;
namespace jobs = lamina::jobs;
namespace fs = std::filesystem;
namespace ex = lamina::explore;
namespace runs = lamina::runs;

namespace {

std::string dash() { return "\xE2\x80\x94"; }

std::string peak_text(std::optional<double> x) { return x ? gb::memory(*x * gb::kMemory) : dash(); }

std::optional<double> peak_gb(const rl::RunRecord& r) { return r.footprint_gb && *r.footprint_gb != 0.0 ? r.footprint_gb : r.peak_rss_gb; }

std::string snap3(int64_t s) {
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", (long long)s);
    return b;
}

std::string cube(int64_t n, int dim) { return std::to_string(n) + (dim == 2 ? "\xC2\xB2" : "\xC2\xB3"); }

std::string parent_of(const std::string& p) { return fs::path(p).parent_path().generic_string(); }

QString q(const std::string& s) { return QString::fromStdString(s); }

}  // namespace

RunState run_state(const rl::RunRecord& r) {
    if (r.attempt == "running") return RunState::running;
    if (r.attempt == "resumable") return RunState::resumable;
    if (!r.ok) return RunState::failed;
    for (const auto& [level, text] : rl::stale_reasons(r))
        if (level == "warning") return RunState::out_of_date;
    return RunState::ok;
}

namespace {
struct StateLook {
    const char *text, *colour;
};
constexpr StateLook kStates[] = {{"✔ ok", "#2e7d32"}, {"⚠ out of date", "#b26a00"}, {"✖ failed", "#c62828"}, {"⏸ resumable", "#b26a00"},
                                 {"▶ running", "#2e7d32"}};       // (in the order of RunState)

// 'PS-DTFE Exact, curved cells, per-stream, window, slice, caustics, GPU, double': from the command of its log, else as far as
// the settings file beside the grids tells
std::string method_of(const rl::RunRecord* r, const ex::OutputSet& o) {
    const bool logged = r && !r->command.empty();
    const std::string est = logged ? r->estimator() : o.is_ps() ? "ps" : "dtfe";
    const std::string name = est == "dtfe" ? "Standard DTFE" : "PS-DTFE";
    if (logged && r->older()) return name + ", older version";
    const rl::json::object side = logged ? rl::json::object{} : o.sidecar().value_or(rl::json::object{});
    auto text = [&side](const char* k) {
        const rl::json::value* v = side.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    auto number = [&side](const char* k) {
        const rl::json::value* v = side.if_contains(k);
        return v && v->is_bool() ? double(v->as_bool()) : v && v->is_number() ? v->to_number<double>() : 0.0;
    };
    const std::string quality = !logged ? (text("elements") == "smooth" ? "smooth" : text("quality")) : r->smooth() ? "smooth" : r->exact() ? "exact" : "fast";
    std::vector<std::string> bits{name + (quality.empty() ? "" : " " + jobs::quality_name(quality))};
    if (est != "dtfe") {
        std::string elements = text("elements");
        if (logged) {
            const auto w = rl::py_split(r->command);
            for (size_t i = 0; i + 1 < w.size(); i++)
                if (w[i] == "--ps-elements") elements = w[i + 1];
            const auto n = r->nsub();
            if (!r->exact() && n && *n) bits.push_back(std::to_string(*n) + " sample" + (*n != 1 ? "s" : "") + " per cell axis");
        }
        if (elements == "quadratic") bits.emplace_back("curved cells");
        else if (elements == "lattice-linear") bits.emplace_back("straight cells");
        if (logged ? r->has("--ps-cell-streams") || r->has("--ps-per-stream") : number("cell_streams") > 0 || number("per_stream") > 0)
            bits.emplace_back("per-stream");
    }
    const rl::json::value* window = side.if_contains("window");
    if (logged ? r->has("--grid-window") : window && window->is_array() && !window->as_array().empty()) bits.emplace_back("window");
    if (logged && r->sliced()) bits.emplace_back("slice");
    if (est != "dtfe") {
        if (logged && r->has("--ps-vertex-mass")) bits.emplace_back("own tetrahedron masses");
        if (logged && r->volume_weighted()) bits.emplace_back("volume-weighted");
        if (logged ? r->has("--ps-caustics") : number("caustics") > 0) bits.emplace_back("caustics");
    }
    if (logged && r->gpu()) bits.emplace_back("GPU");
    if (logged ? r->precision() == "double" : text("precision") == "double") bits.emplace_back("double");
    std::string out;
    for (const auto& b : bits) out += (out.empty() ? "" : ", ") + b;
    return out;
}

// what the run's folder tells of an output without grids that can be shown
std::shared_ptr<ex::OutputSet> place_of(const rl::RunRecord& r, const std::string& root) {
    const std::string dir = parent_of(root);
    auto o = std::make_shared<ex::OutputSet>(root, std::nullopt, std::nullopt, "", r.dim(), r.sim, r.snap);
    o->files.clear();
    if (r.sim.empty()) return o;
    const std::string marked = runs::marked_folder(dir);
    const auto run = runs::read_run(marked.empty() ? parent_of(dir) : marked);
    o->run = run;
    double box = run->box;
    if (r.snap) {
        const std::string file = dir + "/combined_" + snap3(*r.snap) + ".hdf5";
        o->redshift = ex::header_value(file, "Redshift");
        if (const auto b = box > 0 ? std::nullopt : ex::header_value(file, "BoxSize")) box = *b / 1000;
    }
    if (box > 0) o->box = ex::Box{{0, 0, 0}, {box, box, box}};
    return o;
}

const char* kind_of(const RunRow& r) { return runs::kind_name(ex::output_kind(*r.set)); }
}  // namespace

std::string RunRow::log_path() const {
    if (log) return log->path;
    std::error_code ec;
    const std::string p = root + ".runlog";
    return fs::is_regular_file(p, ec) ? p : "";
}

std::vector<RunRow> run_rows(std::vector<rl::RunRecord> logs, const std::vector<std::shared_ptr<ex::OutputSet>>& sets) {
    auto clean = [](const std::string& p) { return fs::path(p).lexically_normal().generic_string(); };
    std::map<std::string, std::shared_ptr<ex::OutputSet>> grids;
    for (const auto& o : sets) grids.emplace(clean(o->root), o);
    std::vector<RunRow> rows;
    std::vector<std::shared_ptr<ex::OutputSet>> places;            // (rows' sets, still to be completed)
    for (auto& l : logs) {
        const std::string root = clean(rl::output_root(l));
        const auto it = grids.find(root);
        places.push_back(it != grids.end() ? it->second : place_of(l, root));
        if (it != grids.end()) grids.erase(it);
        rows.push_back({places.back()->root, std::move(l), places.back(), {}, {}, {}, ""});
    }
    for (const auto& o : sets)
        if (grids.count(clean(o->root))) {
            places.push_back(o);
            rows.push_back({o->root, std::nullopt, o, {}, {}, {}, ""});
        }
    // a run without grids has its box and redshift from the others of the simulation
    std::map<std::string, double> particles;
    for (const auto& o : places)
        if (o->run && o->run->particles > 0) particles.emplace(ex::output_group(*o), double(o->run->particles));
    for (const auto& o : places)
        for (const auto& x : places) {
            if (o->sim.empty() || (o->box && o->redshift) || ex::output_group(*o) != ex::output_group(*x)) continue;
            if (!o->box) o->box = x->box;
            if (!o->redshift && o->snap && o->snap == x->snap) o->redshift = x->redshift;
        }
    std::vector<size_t> order(rows.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ex::output_less(*rows[a].set, *rows[b].set); });
    for (size_t k = 0; k < order.size(); k++) rows[order[k]].key[C_SIM] = double(k);      // (as Explore's menus list them)

    for (auto& row : rows) {
        const ex::OutputSet& o = *row.set;
        const rl::RunRecord* r = row.log ? &*row.log : nullptr;
        auto put = [&row](RunsColumn c, std::optional<double> key, const std::string& text) {
            row.key[c] = key;
            row.text[c] = key ? text : dash();
        };
        row.text[C_SIM] = o.sim.empty() ? "Own file \xC2\xB7 " + fs::path(o.dir).filename().generic_string() : ex::output_group(o);
        const double box = o.box ? o.length()[0] : 0;
        put(C_BOX, box > 0 ? std::optional(box) : std::nullopt, QString::number(box, 'f', 1).toStdString());
        const auto p = particles.find(ex::output_group(o));
        put(C_PARTICLES, o.run && p != particles.end() ? std::optional(p->second) : std::nullopt, p != particles.end() ? cube(int64_t(p->second), 3) : "");
        put(C_Z, o.redshift, QString::number(o.redshift.value_or(0), 'f', 2).toStdString());
        put(C_SNAP, o.snap ? std::optional(double(*o.snap)) : std::nullopt, snap3(o.snap.value_or(0)));
        row.text[C_OUTPUT] = o.prefix;
        const int64_t n = r && r->grid().value_or(0) ? *r->grid() : o.n;
        put(C_GRID, n ? std::optional(double(n)) : std::nullopt, cube(n, r && !r->command.empty() ? r->dim() : o.dim));
        row.text[C_METHOD] = method_of(r, o);
        const double written = r ? 0 : ex::output_date(o);
        const auto finished = r ? r->finished : written > 0 ? std::optional(written) : std::nullopt;
        put(C_FINISHED, finished, finished ? rl::local_time_text(*finished) : "");
        put(C_TIME, r ? r->wall_seconds : std::nullopt, r ? rl::format_duration(r->wall_seconds) : "");
        put(C_MEMORY, r ? peak_gb(*r) : std::nullopt, r ? peak_text(peak_gb(*r)) : "");
        const double bytes = r ? double(r->size_bytes()) : double(ex::output_bytes(o));
        put(C_SIZE, bytes, gb::disk(bytes));
        if (r) row.state = run_state(*r);
        row.then_failed = r && r->ok && (r->attempt == "failed" || r->attempt == "killed") && r->attempt_log && *r->attempt_log != r->path;
        row.text[C_STATUS] = row.state ? std::string(kStates[int(*row.state)].text) + (row.then_failed ? ", then failed" : "") : dash();
        if (r && (*row.state != RunState::ok || row.then_failed))
            for (const auto& note : rl::stale_reasons(*r)) row.notes += (row.notes.empty() ? "" : "\n") + note.second;
    }
    return rows;
}

std::string runs_detail(const RunRow& row, const std::pair<std::string, std::string>& voids) {
    std::vector<std::string> lines;
    auto add = [&lines](const char* name, const std::string& text) { lines.push_back(std::string(name) + "\t" + text); };
    const std::string void_line = voids.first.empty() ? "" : void_text(voids.first) + (voids.first == "cached" || voids.second.empty() ? "" : " (" + voids.second + ")");
    if (!row.log) {
        const ex::OutputSet& o = *row.set;
        lines = {row.root + ".*", ""};
        if (row.log_path().empty()) lines.insert(lines.end(), {"ℹ No run log", ""});
        add("Kind", kind_of(row));
        add("Written", row.text[C_FINISHED]);
        add("Outputs", std::to_string(o.files.size()) + (o.files.size() == 1 ? " file, " : " files, ") + row.text[C_SIZE]);
        add("Settings", row.text[C_METHOD]);
    } else {
        const rl::RunRecord& r = *row.log;
        lines = {r.path, ""};
        const auto notes = rl::stale_reasons(r);
        const bool failed = row.state == RunState::failed;
        if (failed) lines.push_back("✖ This run did not finish");
        for (const auto& [lv, m] : notes) lines.push_back((lv == "warning" ? "⚠ " : "ℹ ") + m);
        if (!notes.empty() || failed) lines.push_back("");
        std::string build = r.binary.empty() ? "not recorded" : r.binary + " (build not recorded)";
        if (r.build_time) {
            std::string t = r.build_time->substr(0, 16);
            if (t.size() > 10) t[10] = ' ';
            build = r.binary + " " + r.build_rev + ", built " + t;
        }
        add("Kind", kind_of(row));
        add("Build", build);
        add(r.ok ? "Finished" : "Stopped", row.text[C_FINISHED]);
        add("Time", rl::format_duration(r.wall_seconds));
        add("Memory", peak_text(peak_gb(r)) + (r.planned_gb ? " (" + peak_text(r.planned_gb) + " planned)" : ""));
        add("Outputs", std::to_string(r.outputs.size()) + (r.outputs.size() == 1 ? " file, " : " files, ") + gb::disk(double(r.size_bytes())));
        const std::string opts = r.options_text();
        const auto g = r.grid();
        add("Settings", (opts.empty() ? dash() : opts) + (g && *g && !r.older() ? ", " + cube(*g, r.dim()) + " grid" : ""));
        if (r.gpu_retries) add("GPU retries", std::to_string(r.gpu_retries));
        if (r.progress && !r.progress->empty()) add("Progress", rl::progress_text(&*r.progress));
    }
    if (!void_line.empty()) add("Voids", void_line);
    std::string text;
    for (size_t k = 0; k < lines.size(); k++) text += (k ? "\n" : "") + lines[k];
    return text;
}

std::string void_text(const std::string& state) {
    return state == "cached" ? "made" : state == "stale" ? "out of date" : state == "absent" ? "none" : state == "error" ? "—" : "";
}

std::pair<std::string, std::string> void_state_of(const std::string& density, const std::string& cache_dir) {
    const std::string lamina = jobs::places().repo + "/lamina";
    const auto out = run_capture({lamina, "voids", density, "--status", "--cache-dir", cache_dir}, 120.0);
    if (out) {
        try {
            const std::string text = *out;
            const size_t a = text.rfind('{');
            const rl::json::value v = lamina::parse_json(a == std::string::npos ? text : text.substr(a));
            const auto& o = v.as_object();
            return {std::string(o.at("state").as_string()), std::string(o.at("why").as_string())};
        } catch (const std::exception&) {
        }
    }
    return {"error", "Could not be read"};
}

// the state again only when the grid, the folder beside it or the catalogue cache changed: the rescan otherwise starts
// one 'lamina voids --status' process per run every time (DJ-6)
std::mutex g_void_memo_lock;
std::map<std::string, std::pair<std::string, std::pair<std::string, std::string>>> g_void_memo;   // key -> (stamp, state)

std::string void_stamp(const std::string& density, const std::string& cache_dir) {
    auto one = [](const fs::path& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return std::string("-");
        const auto size = fs::is_regular_file(p, ec) ? fs::file_size(p, ec) : 0;
        return std::to_string(static_cast<long long>(t.time_since_epoch().count())) + ":" + std::to_string(size);
    };
    return one(density) + "|" + one(fs::path(density).parent_path()) + "|" + one(cache_dir);
}

std::pair<std::string, std::string> void_state_memo(const std::string& density, const std::string& cache_dir) {
    const std::string key = density + "|" + cache_dir, stamp = void_stamp(density, cache_dir);
    {
        std::lock_guard<std::mutex> l(g_void_memo_lock);
        if (auto it = g_void_memo.find(key); it != g_void_memo.end() && it->second.first == stamp) return it->second.second;
    }
    auto st = void_state_of(density, cache_dir);
    if (st.first != "error") {
        std::lock_guard<std::mutex> l(g_void_memo_lock);
        g_void_memo[key] = {stamp, st};
    }
    return st;
}

bool runs_match(const RunRow& r, const std::string& filter, const std::string& void_state, const std::string& top) {
    const bool below = !top.empty() && r.root.rfind(top, 0) == 0;
    std::string hay = r.root.substr(below ? top.size() : 0) + " " + kind_of(r) + " voids " + void_text(void_state);
    for (const std::string& cell : r.text) hay += " " + cell;
    auto plain = [](const std::string& s) {
        return q(ascii::lower(s)).replace(QString::fromUtf8("³"), "^3").replace(QString::fromUtf8("²"), "^2");
    };
    const QString all = plain(hay);
    for (const auto& w : rl::py_split(filter))
        if (!all.contains(plain(w))) return false;
    return true;
}

namespace {
constexpr int kKey = Qt::UserRole, kOrder = Qt::UserRole + 1, kRow = Qt::UserRole + 2;     // (kRow: into rows_)

// a cell sorted by its number (or its text), equal ones as Explore's menus list them
class Cell : public QTableWidgetItem {
public:
    using QTableWidgetItem::QTableWidgetItem;
    bool operator<(const QTableWidgetItem& o) const override {
        const QVariant a = data(kKey), b = o.data(kKey);
        if (a.isValid() && b.isValid() && a.toDouble() != b.toDouble()) return a.toDouble() < b.toDouble();
        if (a.isValid() != b.isValid()) return !a.isValid();            // (an unknown number before the known)
        if (!a.isValid())
            if (const int c = QString::localeAwareCompare(text(), o.text()); c != 0) return c < 0;
        return data(kOrder).toInt() < o.data(kOrder).toInt();
    }
};

// the logs and the outputs of the folders; HDF5 files are read only on the main thread (missed: one not read yet)
std::vector<RunRow> find_rows(const std::string& root, const std::vector<std::string>& dirs, const std::vector<std::string>& opened) {
    std::vector<std::shared_ptr<ex::OutputSet>> sets;
    try {
        for (auto& [title, o] : ex::find_outputs(root, dirs)) sets.push_back(o);
    } catch (const std::exception&) {          // (a folder that cannot be read: its logs only)
    }
    for (const auto& p : opened) {
        if (std::any_of(sets.begin(), sets.end(), [&p](const auto& o) { return o->root == p; })) continue;
        try {
            if (auto o = ex::opened_output(p); o && *o) sets.push_back(o);
        } catch (const std::exception&) {
        }
    }
    return run_rows(rl::scan_runs(root, dirs), sets);
}
}  // namespace

RunsTab::RunsTab(std::function<std::string()> data_root, Folders extra_dirs, Folders opened, QWidget* parent)
    : QWidget(parent), data_root_(std::move(data_root)), extra_dirs_(std::move(extra_dirs)), opened_(std::move(opened)) {
    auto* v = new QVBoxLayout(this);
    auto* top = new QHBoxLayout;
    filter_ = new QLineEdit;
    filter_->setPlaceholderText("Filter, e.g. twin 1024 curved");
    filter_->setClearButtonEnabled(true);
    connect(filter_, &QLineEdit::textChanged, this, [this] { fill(); });
    filter_->installEventFilter(this);
    top->addWidget(filter_, 1);
    v->addLayout(top);

    table_ = new QTableWidget(0, C_N);
    QStringList heads;
    for (const char* c : kRunsColumns) heads << c;
    table_->setHorizontalHeaderLabels(heads);
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setStretchLastSection(true);
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { show_detail(); });
    connect(table_, &QTableWidget::cellDoubleClicked, this, [this] { open_chosen(); });
    table_->installEventFilter(this);
    table_->horizontalHeader()->setSortIndicator(C_FINISHED, Qt::DescendingOrder);
    table_->setWordWrap(false);
    detail_ = new QPlainTextEdit;
    detail_->setTabStopDistance(detail_->fontMetrics().horizontalAdvance("GPU retries   "));
    detail_->setReadOnly(true);
    auto* split = new QSplitter(Qt::Vertical);
    split->addWidget(table_);
    split->addWidget(detail_);
    split->setStretchFactor(0, 3);
    split->setStretchFactor(1, 2);
    v->addWidget(split, 1);

    auto* btns = new WrapRow;
    b_log_ = new QPushButton("Open log");
    connect(b_log_, &QPushButton::clicked, this, [this] { open_log(); });
#ifdef __APPLE__
    b_reveal_ = new QPushButton("Show in Finder");
#else
    b_reveal_ = new QPushButton("Show folder");
#endif
    connect(b_reveal_, &QPushButton::clicked, this, [this] { reveal(); });
    b_trash_ = new QPushButton("Move to Trash\xE2\x80\xA6");
    connect(b_trash_, &QPushButton::clicked, this, [this] { trash(); });
    b_load_ = new QPushButton("Load settings");
    b_load_->setToolTip("Puts this run's settings on the Grids tab");
    connect(b_load_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && r->log && on_load_settings) on_load_settings(*r->log);
    });
    b_explore_ = new QPushButton("Open in Explore");
    connect(b_explore_, &QPushButton::clicked, this, [this] { open_in_explore(); });
    b_missing_ = new QPushButton("Make missing files…");
    connect(b_missing_, &QPushButton::clicked, this, [this] { make_missing(); });
    for (auto* b : {b_log_, b_load_, b_explore_, b_missing_, b_reveal_, b_trash_}) b->setAutoDefault(false);
    for (auto* b : {b_log_, b_load_, b_explore_, b_missing_, b_reveal_, b_trash_}) btns->addWidget(b);
    summary_ = new QLabel;
    summary_->setStyleSheet("color: gray");
    btns->addWidget(summary_);
    v->addLayout(btns);

    // a rescan, off this thread, every 30 s while the table is shown, when it is shown and at a job's end
    timer_ = new QTimer(this);
    timer_->setInterval(30000);
    connect(timer_, &QTimer::timeout, this, [this] {
        if (isVisible()) reload();
    });
    timer_->start();
    show_detail();
}

void RunsTab::showEvent(QShowEvent* e) {
    QWidget::showEvent(e);
    reload();
}

void RunsTab::root_changed() {
    if (data_root_() == root_) return;
    set_rows({});
    ++generation_;                      // (a scan of the folder before is dropped)
    if (isVisible()) reload();
}

void RunsTab::reload_now() {
    root_ = data_root_();
    set_rows(find_rows(root_, extra_dirs_(), opened_()));
    start_void_status();
    if (on_rescanned) on_rescanned();
}

// whether each run's catalogue is there, in a thread (a newer scan's answer wins)
void RunsTab::start_void_status() {
    if (!void_status) return;
    const int gen = ++void_gen_;
    std::vector<std::pair<std::string, std::string>> todo;     // (record path, density grid)
    for (const auto& r : rows_)
        if (r.log && rl::void_candidate(*r.log)) todo.emplace_back(r.log->path, rl::density_output(*r.log));
    if (todo.empty()) return;
    const std::string cache = jobs::void_cache_dir();
    QPointer<RunsTab> self(this);
    std::thread([self, gen, todo, cache] {
        std::map<std::string, std::pair<std::string, std::string>> res;
        for (const auto& [path, density] : todo) res[path] = void_state_memo(density, cache);
        QMetaObject::invokeMethod(
            qApp,
            [self, gen, res = std::move(res)]() mutable {
                if (!self || gen != self->void_gen_) return;
                self->void_states_ = std::move(res);
                self->fill();
            },
            Qt::QueuedConnection);
    }).detach();
}

std::pair<std::string, std::string> RunsTab::void_state(const RunRow& r) const {
    const auto it = r.log ? void_states_.find(r.log->path) : void_states_.end();
    return it == void_states_.end() ? std::pair<std::string, std::string>{} : it->second;
}

void RunsTab::void_status_now() {
    ++void_gen_;
    void_states_.clear();
    const std::string cache = jobs::void_cache_dir();
    for (const auto& r : rows_)
        if (r.log && rl::void_candidate(*r.log)) void_states_[r.log->path] = void_state_of(rl::density_output(*r.log), cache);
    fill();
}

void RunsTab::reload() {
    const int gen = ++generation_;
    const std::string root = root_ = data_root_();
    const auto dirs = extra_dirs_(), opened = opened_();
    QPointer<RunsTab> self(this);
    std::thread([self, gen, root, dirs, opened] {
        std::vector<RunRow> rows;
        bool missed = false;
        {
            const RememberedOnly known;
            rows = find_rows(root, dirs, opened);
            missed = known.missed();
        }
        QMetaObject::invokeMethod(
            qApp,
            [self, gen, missed, rows = std::move(rows)]() mutable {
                if (!self || gen != self->generation_) return;     // a newer scan's answer wins
                if (missed) return self->reload_now();             // (a new snapshot: its header is read once, here)
                self->set_rows(std::move(rows));
                self->start_void_status();
                if (self->on_rescanned) self->on_rescanned();
            },
            Qt::QueuedConnection);
    }).detach();
}

std::vector<const RunRow*> RunsTab::chosen() const {
    std::vector<const RunRow*> out;
    if (!table_->selectionModel()) return out;
    for (int row = 0; row < table_->rowCount(); row++) {
        const auto* it = table_->item(row, 0);
        const size_t k = it ? size_t(it->data(kRow).toInt()) : rows_.size();
        if (k < rows_.size() && table_->selectionModel()->isRowSelected(row)) out.push_back(&rows_[k]);
    }
    return out;
}

const RunRow* RunsTab::selected() const {
    const auto rows = chosen();
    return rows.size() == 1 ? rows.front() : nullptr;
}

std::vector<std::string> RunsTab::chosen_roots() const {
    std::vector<std::string> out;
    for (const RunRow* r : chosen()) out.push_back(r->root);
    return out;
}

void RunsTab::set_rows(std::vector<RunRow> rows) {
    const auto keep = chosen_roots();
    const int at = table_->verticalScrollBar()->value();
    table_->setRowCount(0);
    rows_ = std::move(rows);
    fill();
    select(keep);
    table_->verticalScrollBar()->setValue(at);
}

void RunsTab::show_rows_of(const RunsTab& other) {
    void_states_ = other.void_states_;
    root_ = other.root_;
    set_rows(other.rows_);
}

void RunsTab::select(const std::vector<std::string>& roots) {
    QItemSelection rows;
    const QTableWidgetItem* first = nullptr;
    for (int row = 0; row < table_->rowCount(); row++) {
        const QTableWidgetItem* it = table_->item(row, 0);
        if (std::find(roots.begin(), roots.end(), rows_[size_t(it->data(kRow).toInt())].root) == roots.end()) continue;
        rows.select(table_->model()->index(row, 0), table_->model()->index(row, C_N - 1));
        if (!first) first = it;
    }
    if (!first) return;
    if (roots.size() == 1) table_->setCurrentCell(first->row(), 0);
    table_->selectionModel()->select(rows, QItemSelectionModel::ClearAndSelect);
    table_->scrollToItem(first);
}

void RunsTab::fill() {
    const auto keep = chosen_roots();
    const std::string words = filter_->text().toStdString();
    std::vector<size_t> shown;
    for (size_t k = 0; k < rows_.size(); k++)
        if (runs_match(rows_[k], words, void_state(rows_[k]).first, root_)) shown.push_back(k);
    table_->blockSignals(true);
    table_->setSortingEnabled(false);
    table_->setRowCount(0);
    table_->setRowCount(int(shown.size()));
    int n_old = 0;
    double bytes = 0;
    std::set<std::string> sims;
    for (size_t row = 0; row < shown.size(); row++) {
        const RunRow& r = rows_[shown[row]];
        n_old += r.state == RunState::out_of_date;
        bytes += r.bytes();
        sims.insert(r.text[C_SIM]);
        const auto [vstate, vwhy] = void_state(r);
        for (int c = 0; c < C_N; c++) {
            auto* it = new Cell(q(c != C_VOIDS ? r.text[size_t(c)] : !vstate.empty() ? void_text(vstate)
                                  : r.log && rl::void_candidate(*r.log) && void_gen_ ? "\xE2\x80\xA6" : ""));
            if (r.key[size_t(c)]) it->setData(kKey, *r.key[size_t(c)]);
            it->setData(kOrder, *r.key[C_SIM]);
            it->setData(kRow, int(shown[row]));
            if (c == C_BOX || c == C_PARTICLES || c == C_Z || c == C_SNAP || c == C_GRID || c == C_TIME || c == C_MEMORY || c == C_SIZE)
                it->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
            if (c == C_VOIDS && !vstate.empty()) {
                it->setForeground(QColor(vstate == "cached" ? "#2e7d32" : vstate == "stale" ? "#b26a00" : "gray"));
                it->setToolTip(q(vwhy));
            }
            if (c == C_STATUS && r.state) {
                it->setForeground(QColor(kStates[int(r.then_failed ? RunState::out_of_date : *r.state)].colour));
                it->setToolTip(q(r.notes));
            }
            table_->setItem(int(row), c, it);
        }
    }
    table_->setSortingEnabled(true);
    table_->blockSignals(false);
    auto count = [](size_t n, const char* what) { return std::to_string(n) + " " + what + (n != 1 ? "s" : ""); };
    summary_->setText(q(count(shown.size(), "run") + (shown.empty() ? "" : " \xC2\xB7 " + count(sims.size(), "simulation") + " \xC2\xB7 " + gb::disk(bytes)) +
                        (n_old ? " \xC2\xB7 " + std::to_string(n_old) + " out of date" : "")));
    select(keep);
    show_detail();
}

void RunsTab::show_detail() {
    const RunRow* row = selected();
    const rl::RunRecord* r = row && row->log ? &*row->log : nullptr;
    b_log_->setEnabled(row && !row->log_path().empty());
    b_load_->setEnabled(r);
    b_trash_->setEnabled(r);
    b_reveal_->setEnabled(row);
    b_explore_->setEnabled(row && row->grids());
    const auto rows = chosen();
    b_missing_->setEnabled(std::any_of(rows.begin(), rows.end(), [this](const RunRow* x) {
        return x->log && !missing_files(*x->log, void_state(*x).first, true).empty();
    }));
    detail_->setPlainText(row            ? q(runs_detail(*row, void_state(*row)))
                          : rows.empty() ? QString("Select a run for its details")
                                         : QString::number(rows.size()) + " runs selected");
}

void RunsTab::make_missing() {
    struct Run {
        rl::RunRecord record;
        std::string title, root;
        std::vector<MissingFile> missing;
    };
    std::vector<Run> todo;
    std::vector<std::vector<MissingFile>> lists;
    double free = std::numeric_limits<double>::infinity();
    for (const RunRow* row : chosen()) {
        if (!row->log) continue;
        const rl::RunRecord& r = *row->log;
        auto missing = missing_files(r, void_state(*row).first);
        if (missing.empty()) continue;
        std::string title = r.sim.empty() ? r.prefix : r.sim;
        if (r.snap) title += " snapshot " + snap3(*r.snap);
        if (!r.sim.empty()) title += " (" + r.prefix + ")";
        const std::string root = rl::output_root(r);
        free = std::min(free, disk_free_bytes(nearest_folder(root)));
        lists.push_back(missing);
        todo.push_back({r, title, root, std::move(missing)});
    }
    if (todo.empty() || !queue_job) return;
    MissingFilesDialog dlg(todo.size() == 1 ? todo.front().title : std::to_string(todo.size()) + " runs", missing_files(lists), free, this);
    if (dlg.exec() != QDialog::Accepted) return;
    const auto ticked = dlg.ticked();
    for (const Run& run : todo) {
        const rl::RunRecord& r = run.record;
        bool fields = false, coarse = false, bricks = false;
        std::string extra, tng;
        for (const auto& m : run.missing) {
            if (std::none_of(ticked.begin(), ticked.end(), [&m](const MissingFile& t) { return t.place() == m.place(); })) continue;
            if (m.what == MissingFile::voids)
                queue_job("voids", {{"data_root", root_},
                                    {"sim", r.sim},
                                    {"snap", *r.snap},
                                    {"method", r.estimator()},
                                    {"prefix", r.prefix},
                                    {"density", rl::density_output(r)},
                                    {"cache_dir", jobs::void_cache_dir()}});
            fields |= m.what == MissingFile::mean_field;
            if (m.what == MissingFile::extra_field) extra += (extra.empty() ? "" : " ") + m.option;
            if (m.what == MissingFile::tng_field) tng += (tng.empty() ? "" : " ") + m.option;
            coarse |= m.what == MissingFile::coarse;
            bricks |= m.what == MissingFile::bricks;
        }
        if (fields || !extra.empty() || !tng.empty()) {
            rl::json::object spec{{"root", run.root}, {"title", run.title}};
            if (!extra.empty()) spec["extra"] = extra;
            if (!fields) spec["defaults"] = false;
            if (!tng.empty()) spec["tng"] = tng;
            queue_job("meanfield", spec);
        }
        if (coarse || bricks) {
            rl::json::object spec{{"root", run.root}, {"title", run.title}};
            if (!coarse) spec["coarse"] = false;
            if (!bricks) spec["bricks"] = false;
            queue_job("copies", spec);
        }
    }
}

// Enter in the table or the filter; the down arrow goes from the filter into the table
bool RunsTab::eventFilter(QObject* o, QEvent* e) {
    if ((o == table_ || o == filter_) && e->type() == QEvent::KeyPress) {
        const auto* k = static_cast<QKeyEvent*>(e);
        const bool plain = !(k->modifiers() & ~Qt::KeypadModifier);
        if (plain && (k->key() == Qt::Key_Return || k->key() == Qt::Key_Enter)) {
            open_chosen();
            return true;
        }
        if (plain && o == filter_ && k->key() == Qt::Key_Down && table_->rowCount()) {
            if (chosen().empty()) table_->selectRow(0);
            table_->setFocus();
            return true;
        }
    }
    return QWidget::eventFilter(o, e);
}

void RunsTab::open_chosen() { b_explore_->isEnabled() ? open_in_explore() : open_log(); }

void RunsTab::open_in_explore() {
    if (const auto* r = selected(); r && r->grids() && on_explore) on_explore(r->root);
}

void RunsTab::open_log() {
    if (const auto* r = selected(); r && !r->log_path().empty()) QDesktopServices::openUrl(QUrl::fromLocalFile(q(r->log_path())));
}

void RunsTab::reveal() {
    const auto* r = selected();
    if (!r) return;
#ifdef __APPLE__
    const std::string file = r->grids() ? r->set->files.front().path : r->log_path();
    QProcess::startDetached("open", {"-R", q(file)});
#else
    QDesktopServices::openUrl(QUrl::fromLocalFile(q(parent_of(r->root))));
#endif
}

void RunsTab::trash() {
    const RunRow* row = selected();
    if (!row || !row->log) return;
    const rl::RunRecord* r = &*row->log;
    // every log of the set, or a left-behind attempt log shows up as a failed run once the outputs are gone
    std::vector<std::string> files;
    struct stat st;
    for (const auto& p : r->outputs)
        if (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.push_back(p);
    files.push_back(r->path);
    for (const auto& p : r->log_files())
        if (p != r->path) files.push_back(p);
    const auto k = r->path.rfind('/');
    for (const char* tail : {".gui.json", ".extent.json"}) {
        const std::string side = (k == std::string::npos ? "" : r->path.substr(0, k + 1)) + r->prefix + tail;
        if (::stat(side.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.push_back(side);
    }
    double total = 0;
    std::string names;
    for (size_t i = 0; i < files.size(); i++) {
        if (::stat(files[i].c_str(), &st) == 0) total += double(st.st_size);
        if (i < 14) names += (names.empty() ? "" : "\n") + files[i].substr(files[i].rfind('/') + 1);
    }
    if (files.size() > 14) names += "\n\xE2\x80\xA6";
    char head[64];
    std::snprintf(head, sizeof head, "%zu file%s (%s)", files.size(), files.size() == 1 ? "" : "s", gb::disk(total).c_str());
    const std::string dir = k == std::string::npos ? "." : r->path.substr(0, k);
    if (QMessageBox::question(this, "Move to Trash",
                              q("Move " + std::string(head) + " of " + r->prefix + " in\n" + dir +
                                "\nto the Trash?\n\n" + names)) != QMessageBox::Yes)
        return;
    size_t failed = 0;
    for (const auto& f : files)
        if (QFile::exists(q(f)) && !QFile::moveToTrash(q(f))) failed++;
    if (on_message)
        on_message("Moved " + std::to_string(files.size() - failed) + (files.size() - failed == 1 ? " file" : " files") + " to the Trash" +
                   (failed ? "; " + std::to_string(failed) + " could not be moved" : ""));
    reload();
}

RunsWindow::RunsWindow(RunsTab* table, QWidget* parent) : QDialog(parent), table_(table) {
    setWindowTitle("All runs");
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
    v->addWidget(table);
    const int room = screen() ? screen()->availableGeometry().width() * 95 / 100 : 1400;
    resize(std::min(1400, room), 640);
}

}  // namespace lamina::app
