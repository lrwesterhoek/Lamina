#include "runs_tab.h"

#include "../posix_compat.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

#include <iterator>

#include <QAbstractItemView>
#include <QApplication>
#include <QColor>
#include <QDesktopServices>
#include <QFile>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QShowEvent>
#include <QSplitter>
#include <QTableWidget>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/util.h"

namespace lamina::app {

namespace rl = lamina::runlog;
namespace jobs = lamina::jobs;
namespace fs = std::filesystem;

namespace {

std::string gb(std::optional<double> x) {
    if (!x) return "\xE2\x80\x94";
    char b[48];
    std::snprintf(b, sizeof b, "%.1f GB", *x);
    return b;
}

std::string snap3(const std::optional<int64_t>& s) {
    if (!s) return "";
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", (long long)*s);
    return b;
}

std::string lower(std::string s) {
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const char* cube(int dim) { return dim == 2 ? "\xC2\xB2" : "\xC2\xB3"; }

std::string worst_level(const std::vector<rl::Note>& stale) {
    for (const char* lv : {"warning", "info"})
        for (const auto& n : stale)
            if (n.first == lv) return lv;
    return "";
}

QString q(const std::string& s) { return QString::fromStdString(s); }

QColor level_color(const std::string& level) {
    if (level == "error") return QColor("#c62828");
    if (level == "warning") return QColor("#b26a00");
    if (level == "info") return QColor("gray");
    return QColor("#2e7d32");
}

}  // namespace

std::vector<std::string> runs_row(const rl::RunRecord& r, std::string* level) {
    const auto stale = rl::stale_reasons(r);
    const std::string worst = worst_level(stale);
    std::string status = !r.ok ? "\xE2\x9C\x96 failed"
                         : worst == "warning" ? "\xE2\x9A\xA0 stale"
                         : worst == "info"    ? "\xE2\x84\xB9 note"
                                              : "\xE2\x9C\x94 ok";
    if (r.attempt == "running" && r.progress && !r.progress->empty()) {
        const std::string p = rl::progress_text(&*r.progress);
        status = "\xE2\x96\xB6 " + (p.empty() ? std::string("running") : p);
    } else if (r.attempt == "resumable") {
        status = "\xE2\x8F\xB8 resumable";
    } else if (r.gpu_retries) {
        rl::json::object by;
        for (const auto& [k, v] : r.gpu_retries_by_cause) by[k] = v;
        const rl::json::value bv(by);
        status += ", " + rl::retries_text(r.gpu_retries, &bv);
    }
    if (level) *level = r.attempt == "resumable" ? "warning" : !r.ok ? "error" : worst.empty() ? "ok" : worst;
    const auto g = r.grid();
    char size[48];
    std::snprintf(size, sizeof size, "%.1f GB", double(r.size_bytes()) / 1e9);
    const std::optional<double> peak = (r.footprint_gb && *r.footprint_gb != 0.0) ? r.footprint_gb : r.peak_rss_gb;
    return {r.sim.empty() ? "custom" : r.sim,
            snap3(r.snap),
            r.prefix,
            g && *g ? std::to_string(*g) + cube(r.dim()) : "\xE2\x80\x94",
            r.options_text(),
            r.finished ? rl::local_time_text(*r.finished) : "\xE2\x80\x94",
            rl::format_duration(r.wall_seconds),
            gb(peak),
            size,
            status};
}

std::string runs_detail(const rl::RunRecord& r) {
    std::vector<std::string> lines{r.path, ""};
    const auto stale = rl::stale_reasons(r);
    if (!r.ok) lines.push_back("\xE2\x9C\x96 this run did not finish (no summary, or an ERROR block in its log)");
    for (const auto& [lv, m] : stale) lines.push_back((lv == "warning" ? "\xE2\x9A\xA0 " : "\xE2\x84\xB9 ") + m);
    if (!stale.empty() || !r.ok) lines.push_back("");
    std::string build;
    if (r.build_time) {
        std::string t = r.build_time->substr(0, 16);
        if (t.size() > 10) t[10] = ' ';
        build = r.binary + " " + r.build_rev + ", built " + t;
    } else {
        build = (r.binary.empty() ? std::string("binary") : r.binary) + " (build not recorded)";
    }
    lines.push_back("build     " + build);
    lines.push_back(r.finished ? "finished  " + rl::local_time_text(*r.finished) : "finished  \xE2\x80\x94");
    lines.push_back("wall      " + rl::format_duration(r.wall_seconds) + "    peak memory " + gb(r.footprint_gb) +
                    " footprint, " + gb(r.peak_rss_gb) + " resident");
    char out[96];
    std::snprintf(out, sizeof out, "outputs   %zu files, %.2f GB", r.outputs.size(), double(r.size_bytes()) / 1e9);
    lines.push_back(out);
    const std::string opts = r.options_text();
    const auto g = r.grid();
    lines.push_back("settings  " + (opts.empty() ? std::string("\xE2\x80\x94") : opts) +
                    (g && *g && !r.older() ? ", " + std::to_string(*g) + cube(r.dim()) + " grid" : ""));
    if (r.gpu_retries) {
        rl::json::object by;
        for (const auto& [k, v] : r.gpu_retries_by_cause) by[k] = v;
        const rl::json::value bv(by);
        lines.push_back("retries   " + rl::retries_text(r.gpu_retries, &bv) + " of the deposit");
    }
    if (r.progress && !r.progress->empty()) lines.push_back("progress  " + rl::progress_text(&*r.progress));
    std::string text;
    for (size_t k = 0; k < lines.size(); k++) text += (k ? "\n" : "") + lines[k];
    return text;
}

std::string void_text(const std::string& state) {
    if (state == "cached" || state == "stale" || state == "absent") return state;
    if (state == "error") return "\xE2\x80\x94";
    return "";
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
    return {"error", "the status helper failed"};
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

bool runs_match(const rl::RunRecord& r, const std::string& filter, const std::string& void_state) {
    const auto stale = rl::stale_reasons(r);
    const std::string hay = lower(r.sim + " " + snap3(r.snap) + " " + r.prefix + " " + r.path + " " +
                                  (stale.empty() ? "" : "stale") + " " + (r.ok ? "" : "failed") + " " + r.attempt +
                                  " " + r.options_text() + " voids " + void_state);
    for (const auto& w : rl::py_split(lower(filter)))
        if (hay.find(w) == std::string::npos) return false;
    return true;
}

RunsTab::RunsTab(std::function<std::string()> data_root, Folders extra_dirs, QWidget* parent)
    : QWidget(parent), data_root_(std::move(data_root)), extra_dirs_(std::move(extra_dirs)) {
    auto* v = new QVBoxLayout(this);
    auto* top = new QHBoxLayout;
    filter_ = new QLineEdit;
    filter_->setPlaceholderText("filter: simulation, snapshot, output name, 'stale', 'failed'");
    connect(filter_, &QLineEdit::textChanged, this, [this] { fill(); });
    top->addWidget(filter_, 1);
    b_refresh_ = new QPushButton("Refresh");
    connect(b_refresh_, &QPushButton::clicked, this, [this] { reload(); });
    top->addWidget(b_refresh_);
    v->addLayout(top);

    table_ = new QTableWidget(0, int(std::size(kRunsColumns)));
    QStringList heads;
    for (const char* c : kRunsColumns) heads << c;
    table_->setHorizontalHeaderLabels(heads);
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setStretchLastSection(true);
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { show_detail(); });
    connect(table_, &QTableWidget::cellDoubleClicked, this, [this] { open_log(); });
    detail_ = new QPlainTextEdit;
    detail_->setReadOnly(true);
    auto* split = new QSplitter(Qt::Vertical);
    split->addWidget(table_);
    split->addWidget(detail_);
    split->setStretchFactor(0, 3);
    split->setStretchFactor(1, 2);
    v->addWidget(split, 1);

    auto* btns = new QHBoxLayout;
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
    b_load_->setToolTip("Put this run's settings into the Grids tab (a custom-snapshot run: the Custom tab), to run it "
                        "again");
    connect(b_load_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && on_load_settings) on_load_settings(*r);
    });
    b_explore_ = new QPushButton("Explore");
    connect(b_explore_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && on_explore) on_explore((std::filesystem::path(r->path).parent_path() / r->prefix).generic_string());
    });
    b_voids_ = new QPushButton("Build void catalogue");
    b_voids_->setToolTip("Queue a job that builds this run's void catalogue (lamina voids) into lamina's cache, for "
                         "the void figures and the Explore outlines");
    connect(b_voids_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && on_build_voids) on_build_voids(*r);
    });
    b_meanfield_ = new QPushButton("Write mean-field grids");
    b_meanfield_->setToolTip("Queue a job that writes this run's mean-field grids beside its velocity: a PS-DTFE run's "
                             "divergence, shear, vorticity and gradient, and any of the optional fields (potential, "
                             "Q-criterion, helicity, Helmholtz split, tidal tensor, acceleration, linear velocity, "
                             "momentum, density gradient), chosen when queued (lamina meanfield; a run writes them "
                             "itself: MEAN_FIELD_GRIDS, MEAN_FIELD_EXTRA), so Explore reads them");
    connect(b_meanfield_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && on_build_meanfield) on_build_meanfield(*r);
    });
    b_copies_ = new QPushButton("Make fast-read copies");
    b_copies_->setToolTip("Queue a job that writes this run's coarse copies (512³ and 256³: Explore's quick preview, the 3D "
                          "view and flow lines) and fast-read copies of its density and velocity (32³ bricks: a z-slice "
                          "without reading the whole file), only those missing (lamina coarse, lamina bricks; a run "
                          "makes them itself: COARSE_GRIDS, BRICK_GRIDS). The fast-read copies keep 100 GB of the disk "
                          "free; about 17 GB at 1024³");
    connect(b_copies_, &QPushButton::clicked, this, [this] {
        if (const auto* r = selected(); r && on_build_copies) on_build_copies(*r);
    });
    for (auto* b : {b_log_, b_load_, b_explore_, b_voids_, b_meanfield_, b_copies_, b_reveal_, b_trash_}) btns->addWidget(b);
    btns->addStretch(1);
    summary_ = new QLabel;
    summary_->setStyleSheet("color: gray");
    btns->addWidget(summary_);
    v->addLayout(btns);

    // the launcher rescans every 30 s; the scan runs off this thread. Not while the tab is hidden: it rescans when it
    // is shown again (a job's end and Refresh still rescan at once)
    timer_ = new QTimer(this);
    timer_->setInterval(30000);
    connect(timer_, &QTimer::timeout, this, [this] {
        if (isVisible()) reload();
        else stale_ = true;
    });
    timer_->start();
    show_detail();
}

void RunsTab::showEvent(QShowEvent* e) {
    QWidget::showEvent(e);
    if (stale_) {
        stale_ = false;
        reload();
    }
}

void RunsTab::reload_now() {
    records_ = rl::scan_runs(data_root_(), extra_dirs_());
    fill();
    start_void_status();
    if (on_rescanned) on_rescanned();
}

// whether each run's catalogue is there, in a thread (a newer scan's answer wins)
void RunsTab::start_void_status() {
    if (!void_status) return;
    const int gen = ++void_gen_;
    std::vector<std::pair<std::string, std::string>> todo;     // (record path, density grid)
    for (const auto& r : records_)
        if (rl::void_candidate(r)) todo.emplace_back(r.path, rl::density_output(r));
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

std::pair<std::string, std::string> RunsTab::void_state(const rl::RunRecord& r) const {
    const auto it = void_states_.find(r.path);
    return it == void_states_.end() ? std::pair<std::string, std::string>{} : it->second;
}

void RunsTab::void_status_now() {
    ++void_gen_;
    void_states_.clear();
    const std::string cache = jobs::void_cache_dir();
    for (const auto& r : records_)
        if (rl::void_candidate(r)) void_states_[r.path] = void_state_of(rl::density_output(r), cache);
    fill();
}

void RunsTab::reload() {
    const int gen = ++generation_;
    const std::string root = data_root_();
    const auto dirs = extra_dirs_();
    QPointer<RunsTab> self(this);
    std::thread([self, gen, root, dirs] {
        auto recs = rl::scan_runs(root, dirs);
        QMetaObject::invokeMethod(
            qApp,
            [self, gen, recs = std::move(recs)]() mutable {
                if (!self || gen != self->generation_) return;     // a newer scan's answer wins
                self->records_ = std::move(recs);
                self->fill();
                self->start_void_status();
                if (self->on_rescanned) self->on_rescanned();
            },
            Qt::QueuedConnection);
    }).detach();
}

const rl::RunRecord* RunsTab::selected() const {
    const auto rows = table_->selectionModel() ? table_->selectionModel()->selectedRows() : QModelIndexList{};
    if (rows.isEmpty()) return nullptr;
    const int k = rows.first().row();
    return (k >= 0 && size_t(k) < rows_.size()) ? &records_[rows_[size_t(k)]] : nullptr;
}

void RunsTab::fill() {
    const rl::RunRecord* keep = selected();
    const std::string keep_path = keep ? keep->path : "";
    const std::string words = filter_->text().toStdString();
    rows_.clear();
    for (size_t k = 0; k < records_.size(); k++)
        if (runs_match(records_[k], words, void_state(records_[k]).first)) rows_.push_back(k);
    table_->blockSignals(true);
    table_->setRowCount(0);
    int n_stale = 0;
    table_->setRowCount(int(rows_.size()));
    for (size_t row = 0; row < rows_.size(); row++) {
        const auto& r = records_[rows_[row]];
        const auto stale = rl::stale_reasons(r);
        n_stale += !stale.empty();
        std::string level;
        auto cells = runs_row(r, &level);
        const auto [vstate, vwhy] = void_state(r);
        cells.insert(cells.begin() + kVoidsColumn,
                     !vstate.empty() ? void_text(vstate) : rl::void_candidate(r) && void_gen_ ? "\xE2\x80\xA6" : "");
        for (size_t c = 0; c < cells.size(); c++) {
            auto* it = new QTableWidgetItem(q(cells[c]));
            if (int(c) == kVoidsColumn && !vstate.empty()) {
                it->setForeground(QColor(vstate == "cached" ? "#2e7d32" : vstate == "stale" ? "#b26a00" : "gray"));
                it->setToolTip(q(vwhy));
            }
            if (c + 1 == cells.size()) {
                it->setForeground(level_color(level));
                if (!stale.empty()) {
                    std::string tip;
                    for (const auto& n : stale) tip += (tip.empty() ? "" : "\n") + n.second;
                    it->setToolTip(q(tip));
                }
            }
            table_->setItem(int(row), int(c), it);
        }
    }
    table_->blockSignals(false);
    const size_t n = rows_.size();
    summary_->setText(q(std::to_string(n) + " run" + (n != 1 ? "s" : "") +
                        (n_stale ? " \xC2\xB7 " + std::to_string(n_stale) + " with outdated outputs" : "")));
    for (size_t row = 0; row < rows_.size() && !keep_path.empty(); row++)
        if (records_[rows_[row]].path == keep_path) table_->selectRow(int(row));
    show_detail();
}

void RunsTab::show_detail() {
    const rl::RunRecord* r = selected();
    for (auto* b : {b_log_, b_load_, b_explore_, b_reveal_, b_trash_}) b->setEnabled(r != nullptr);
    if (r) {        // (a run with a density grid: the map Explore opens on)
        bool den = false;
        for (const auto& p : r->outputs) {
            const std::string n = std::filesystem::path(p).filename().generic_string();
            den = den || (n.size() >= 6 && n.compare(n.size() - 6, 6, ".a_den") == 0) ||
                  (n.size() >= 4 && n.compare(n.size() - 4, 4, ".den") == 0);
        }
        b_explore_->setEnabled(den);
    }
    b_voids_->setEnabled(r != nullptr && rl::void_candidate(*r));
    b_meanfield_->setEnabled(r != nullptr && rl::meanfield_candidate(*r));
    b_copies_->setEnabled(r != nullptr && rl::copies_candidate(*r));
    if (!r) {
        detail_->setPlainText("Every run with a log on disk: TNG runs under the data root and custom-snapshot runs in "
                              "their output folders. Select one for its details.");
        return;
    }
    detail_->setPlainText(q(runs_detail(*r)));
}

void RunsTab::open_log() {
    if (const auto* r = selected()) QDesktopServices::openUrl(QUrl::fromLocalFile(q(r->path)));
}

void RunsTab::reveal() {
    const auto* r = selected();
    if (!r) return;
#ifdef __APPLE__
    QProcess::startDetached("open", {"-R", q(r->path)});
#else
    const auto k = r->path.rfind('/');
    QDesktopServices::openUrl(QUrl::fromLocalFile(q(k == std::string::npos ? "." : r->path.substr(0, k))));
#endif
}

void RunsTab::trash() {
    const auto* r = selected();
    if (!r) return;
    // every log of the set, or a left-behind attempt log shows up as a failed run once the outputs are gone
    std::vector<std::string> files;
    struct stat st;
    for (const auto& p : r->outputs)
        if (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.push_back(p);
    files.push_back(r->path);
    for (const auto& p : r->log_files())
        if (p != r->path) files.push_back(p);
    const auto k = r->path.rfind('/');
    const std::string side = (k == std::string::npos ? "" : r->path.substr(0, k + 1)) + r->prefix + ".gui.json";
    if (::stat(side.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.push_back(side);
    double total = 0;
    std::string names;
    for (size_t i = 0; i < files.size(); i++) {
        if (::stat(files[i].c_str(), &st) == 0) total += double(st.st_size);
        if (i < 14) names += (names.empty() ? "" : "\n") + files[i].substr(files[i].rfind('/') + 1);
    }
    if (files.size() > 14) names += "\n\xE2\x80\xA6";
    char head[64];
    std::snprintf(head, sizeof head, "%zu files (%.1f GB)", files.size(), total / 1e9);
    const std::string dir = k == std::string::npos ? "." : r->path.substr(0, k);
    if (QMessageBox::question(this, "Move to Trash",
                              q("Move these " + std::string(head) + " of " + r->prefix + " in\n" + dir +
                                "\nto the Trash?\n\n" + names)) != QMessageBox::Yes)
        return;
    size_t failed = 0;
    for (const auto& f : files)
        if (QFile::exists(q(f)) && !QFile::moveToTrash(q(f))) failed++;
    if (on_message)
        on_message("moved " + std::to_string(files.size() - failed) + " files to the Trash" +
                   (failed ? "; " + std::to_string(failed) + " could not be moved" : ""));
    reload();
}

}  // namespace lamina::app
