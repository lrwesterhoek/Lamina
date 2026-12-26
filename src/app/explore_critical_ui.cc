#include "explore_critical_ui.h"
#include "explore_rows.h"
#include "wrap_row.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>

#include "../analysis/critical.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_view.h"
#include "../analysis/npstats.h"
#include "../analysis/util.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }

const char* const kKinds[4] = {"minima", "saddle1", "saddle2", "maxima"};
const char* const kKindName[4] = {"minimum", "1-saddle", "2-saddle", "maximum"};
const char* const kKindLabel[4] = {"minima", "1-saddles", "2-saddles", "maxima"};
const char* const kKindGlyph[4] = {"○", "×", "△", "+"};
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string field_text(const std::string& f) {
    static const std::map<std::string, std::string> t = {
        {"density", "density contrast"},           {"divergence", "velocity divergence"},
        {"dispersion", "velocity dispersion"},     {"mass_flux_divergence", "mass flux divergence"},
        {"scalar", "scalar"},                      {"potential", "gravitational potential"}};
    auto it = t.find(f);
    return it == t.end() ? f : it->second;
}

std::string mpc_text(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g Mpc", v);
    return b;
}

double num(const json::value& v) {
    if (v.is_null()) return kNaN;
    if (v.is_string()) {
        const auto& s = v.as_string();
        if (s == "NaN" || s == "nan") return kNaN;
        if (s == "Infinity" || s == "inf") return INFINITY;
        if (s == "-Infinity" || s == "-inf") return -INFINITY;
    }
    return v.to_number<double>();
}
std::vector<double> nums(const json::object& o, const char* k) {
    std::vector<double> out;
    if (const json::value* v = o.if_contains(k); v && v->is_array())
        for (const auto& x : v->as_array()) out.push_back(num(x));
    return out;
}

const char* const kUnit[2] = {" ln(1+δ)", " σ"};
const char* const kTip = "Filled on this slice, thin within one smoothing length of it";
}  // namespace

CritResult read_critical(const json::object& j) {
    CritResult r;
    r.field = std::string(j.at("field").as_string());
    if (const json::value* u = j.if_contains("persistence_unit"); u && u->is_string()) r.unit = std::string(u->as_string());
    r.sigma = num(j.at("sigma_mpc"));
    r.box = num(j.at("box_mpc"));
    if (const json::value* p = j.if_contains("periodic"); p && p->is_bool()) r.periodic = p->as_bool();
    const json::object& pts = j.at("points").as_object();
    for (int t = 0; t < 4; t++) {
        const json::object& k = pts.at(kKinds[t]).as_object();
        CritPoints& c = r.kinds[size_t(t)];
        const auto pos = nums(k, "pos_mpc"), eig = nums(k, "eig_mpc2");
        c.nu = nums(k, "nu");
        c.persistence = nums(k, "persistence");
        const auto box = nums(k, "box_extremum");
        auto split = nums(k, "split");           // (lamina-critical-3 on)
        const size_t n = c.nu.size();
        if (split.empty()) split.assign(n, 0.0);
        if (pos.size() != 3 * n || eig.size() != 3 * n || c.persistence.size() != n || box.size() != n ||
            split.size() != n)
            throw std::invalid_argument(ex::kUnreadable);
        for (size_t i = 0; i < n; i++) {
            c.pos.push_back({pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]});
            c.eig.push_back({eig[3 * i], eig[3 * i + 1], eig[3 * i + 2]});
            c.box.push_back(box[i] != 0);
            c.split.push_back(split[i] != 0);
        }
    }
    return r;
}

std::string crit_field(const std::string& f) {
    static const std::map<std::string, std::string> m = {
        {"density", "density"},       {"divergence", "divergence"},   {"divergence_streams", "divergence"},
        {"dispersion", "dispersion"}, {"mass_flux_divergence", "mass_flux_divergence"}, {"scalar", "scalar"},
        {"potential", "potential"}};
    auto it = m.find(f);
    return it == m.end() ? "" : it->second;
}

// ---------------------------------------------------------------------------------------------- the distributions
// The PDF and CDF of nu per kind of the points drawn (explore_critical.CritDistDialog), painted: 40 bins over the
// 0.5-99.5 percentiles (padded 5%), a CDF step per kind, a legend with the counts and means.
class DistPlot : public QWidget {
public:
    std::map<int, std::vector<double>> data;
    QSize sizeHint() const override { return {880, 360}; }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.fillRect(rect(), Qt::white);
        p.setRenderHint(QPainter::Antialiasing, true);
        std::vector<double> all;
        for (const auto& [k, v] : data) all.insert(all.end(), v.begin(), v.end());
        const int legend_h = 22 * int((data.size() + 1) / 2) + 8;
        const QRectF area(0, 0, width(), height() - legend_h);
        const QRectF pdf_r(area.left() + 56, area.top() + 10, area.width() / 2 - 76, area.height() - 50);
        const QRectF cdf_r(area.width() / 2 + 56, area.top() + 10, area.width() / 2 - 76, area.height() - 50);
        double lo = 0, hi = 1;
        if (!all.empty()) {
            std::sort(all.begin(), all.end());
            if (all.size() > 20) {
                const auto q = lamina::np_percentiles(all, {0.5, 99.5});
                lo = q[0], hi = q[1];
            } else {
                lo = all.front(), hi = all.back();
            }
            const double pad = 0.05 * (hi - lo + 1e-9);
            lo -= pad, hi += pad;
        }
        // the PDFs (histograms, density=True) and their largest value
        std::map<int, std::vector<double>> hist;
        double ymax = 0;
        const int nb = 40;
        for (const auto& [k, v] : data) {
            if (v.empty()) continue;
            std::vector<double> h(nb, 0.0);
            int64_t inside = 0;
            for (double x : v) {
                if (x < lo || x > hi) continue;
                const int b = std::min(nb - 1, int((x - lo) / (hi - lo) * nb));
                h[size_t(b)] += 1, inside++;
            }
            const double w = (hi - lo) / nb;
            for (double& y : h) {
                y = inside ? y / (double(inside) * w) : 0.0;
                ymax = std::max(ymax, y);
            }
            hist[k] = h;
        }
        if (ymax <= 0) ymax = 1;
        auto frame = [&](const QRectF& r, const QString& xl, const QString& yl, double y1) {
            p.setPen(QPen(QColor(0, 0, 0, 40), 1));
            for (double t : ex::nice_ticks(lo, hi, 6, false)) {
                const double x = r.left() + (t - lo) / (hi - lo) * r.width();
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()));
            }
            p.setPen(QPen(Qt::black, 1));
            p.drawRect(r);
            QFont f = font();
            f.setPointSizeF(8.5);
            p.setFont(f);
            for (double t : ex::nice_ticks(lo, hi, 6, false)) {
                const double x = r.left() + (t - lo) / (hi - lo) * r.width();
                p.drawText(QRectF(x - 30, r.bottom() + 3, 60, 14), Qt::AlignCenter, QString::number(t, 'g', 4));
            }
            for (double t : ex::nice_ticks(0, y1, 5, false)) {
                const double y = r.bottom() - t / y1 * r.height();
                p.drawText(QRectF(r.left() - 52, y - 7, 48, 14), Qt::AlignRight | Qt::AlignVCenter,
                           QString::number(t, 'g', 3));
            }
            p.drawText(QRectF(r.left(), r.bottom() + 18, r.width(), 16), Qt::AlignCenter, xl);
            p.save();
            p.translate(r.left() - 52, r.center().y());
            p.rotate(-90);
            p.drawText(QRectF(-60, 0, 120, 14), Qt::AlignCenter, yl);
            p.restore();
        };
        frame(pdf_r, QString::fromUtf8("ν = (value − mean) / σ"), "PDF", ymax * 1.05);
        frame(cdf_r, QString::fromUtf8("ν"), "CDF", 1.0);
        int li = 0;
        for (const auto& [k, v] : data) {
            if (v.empty()) continue;
            const auto& c = kCritColour[size_t(k)];
            const QPen pen(QColor(c[0], c[1], c[2]), 1.6);
            p.setPen(pen);
            p.save();
            p.setClipRect(pdf_r);
            QPainterPath path;
            const auto& h = hist[k];
            for (int b = 0; b < nb; b++) {
                const double x0 = pdf_r.left() + double(b) / nb * pdf_r.width();
                const double x1 = pdf_r.left() + double(b + 1) / nb * pdf_r.width();
                const double y = pdf_r.bottom() - h[size_t(b)] / (ymax * 1.05) * pdf_r.height();
                if (b == 0) path.moveTo(x0, pdf_r.bottom());
                path.lineTo(x0, y);
                path.lineTo(x1, y);
            }
            path.lineTo(pdf_r.right(), pdf_r.bottom());
            p.drawPath(path);
            p.setClipRect(cdf_r);
            std::vector<double> s = v;
            std::sort(s.begin(), s.end());
            QPainterPath cdf;
            cdf.moveTo(cdf_r.left(), cdf_r.bottom());
            double prev = 0;
            for (size_t i = 0; i < s.size(); i++) {
                const double x = cdf_r.left() + (s[i] - lo) / (hi - lo) * cdf_r.width();
                const double y = double(i + 1) / double(s.size());
                cdf.lineTo(x, cdf_r.bottom() - prev * cdf_r.height());
                cdf.lineTo(x, cdf_r.bottom() - y * cdf_r.height());
                prev = y;
            }
            cdf.lineTo(cdf_r.right(), cdf_r.bottom() - prev * cdf_r.height());
            p.drawPath(cdf);
            p.restore();
            double mean = 0;
            for (double x : v) mean += x;
            mean /= double(v.size());
            const double lx = 60 + (li % 2) * width() / 2.0, ly = height() - legend_h + 6 + (li / 2) * 22;
            p.drawLine(QPointF(lx, ly + 8), QPointF(lx + 24, ly + 8));
            p.setPen(Qt::black);
            p.drawText(QPointF(lx + 30, ly + 12),
                       QString::fromUtf8("%1 %2 (N %3, mean ν %4)")
                           .arg(QString::fromUtf8(kKindGlyph[k]), kKindLabel[k])
                           .arg(v.size())
                           .arg(mean, 0, 'f', 2));
            li++;
        }
    }
};

class CritDistDialog : public QDialog {
public:
    explicit CritDistDialog(QWidget* parent) : QDialog(parent) {
        setWindowTitle("Critical points: distributions");
        resize(900, 440);
        auto* v = new QVBoxLayout(this);
        title = new QLabel;
        title->setWordWrap(true);
        v->addWidget(title);
        plot = new DistPlot;
        v->addWidget(plot, 1);
    }
    void show_data(const QString& t, std::map<int, std::vector<double>> d) {
        title->setText(t);
        plot->data = std::move(d);
        plot->update();
    }
    QLabel* title;
    DistPlot* plot;
};

// ------------------------------------------------------------------------------------------------ the panel
CritPanel::CritPanel(QFormLayout* form, QWidget* owner, std::string lamina, std::string cache_dir)
    : QObject(owner), owner_(owner), lamina_(std::move(lamina)), cache_dir_(std::move(cache_dir)), form_(form) {
    tick_ = new QCheckBox("Critical points");
    tick_->setToolTip(kTip);
    auto* row = new WrapRow;
    for (int k = 0; k < 4; k++) {
        auto* b = new QToolButton;
        b->setText(QString::fromUtf8(kKindGlyph[k]) + " " + kKindLabel[k]);
        b->setCheckable(true);
        b->setChecked(true);
        const auto& c = kCritColour[size_t(k)];
        b->setStyleSheet(QString("QToolButton:checked { font-weight: bold } QToolButton:checked:enabled { color: rgb(%1,%2,%3) }")
                             .arg(c[0])
                             .arg(c[1])
                             .arg(c[2]));
        row->addWidget(b);
        kind_[size_t(k)] = b;
    }
    form->addRow(tick_, row);
    auto* krow = new WrapRow;
    krow->addWidget(new QLabel(QString::fromUtf8("persistence ≥")));
    krow->join();
    persist_ = new QDoubleSpinBox;
    persist_->setRange(0.0, 20.0);
    persist_->setDecimals(2);
    persist_->setSingleStep(0.1);
    persist_->setSuffix(QString::fromUtf8(kUnit[unit_]));
    persist_->setSpecialValueText("any");
    persist_->setKeyboardTracking(false);
    persist_->setToolTip("Hides basins shallower and peaks lower than this");
    krow->addWidget(persist_);
    box_ = new QCheckBox("The voids' rule only");
    box_->setToolTip("The lowest or highest point of the cells around it");
    krow->addWidget(box_);
    form->addRow("Keep", krow);
    rows_.push_back(krow);
    krow = new WrapRow;                   // (the distributions' button below: one row held the column wide)
    dist_btn_ = new QPushButton(QString::fromUtf8("Distributions…"));
    krow->addWidget(dist_btn_);
    krow->addWidget(new QLabel("Smoothing"));
    krow->join();
    smooth_ = new QComboBox;
    smooth_->addItem("the map");
    smooth_->addItem("the voids");
    smooth_->setToolTip("An unsmoothed map uses the voids' smoothing");
    krow->addWidget(smooth_);
    form->addRow("", krow);
    rows_.push_back(krow);
    note_ = new QLabel;
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    form->addRow("", note_);
    form->setRowVisible(note_, false);
    show_rows();
    auto redraw = [this] {
        note();
        refresh_dist();
        if (changed) changed();
    };
    connect(tick_, &QCheckBox::toggled, this, [this, redraw](bool on) {
        show_rows();
        if (on)
            for (auto it = cache_.begin(); it != cache_.end();)
                it = it->second.error.empty() ? std::next(it) : cache_.erase(it);
        request();
        redraw();
    });
    for (auto* b : kind_) connect(b, &QToolButton::toggled, this, redraw);
    connect(box_, &QCheckBox::toggled, this, redraw);
    connect(persist_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, redraw);
    connect(smooth_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, redraw] {
        sigma_ = pick_sigma();
        request();
        redraw();
    });
    ticker_ = new QTimer(this);
    ticker_->setInterval(500);
    connect(ticker_, &QTimer::timeout, this, [this] {
        if (!proc_) {
            ticker_->stop();
            return;
        }
        read_progress();
        if (!ahead_) note();                  // (a search ahead is said nowhere)
    });
    connect(dist_btn_, &QPushButton::clicked, this, [this] {
        if (!dialog_) dialog_ = new CritDistDialog(owner_);
        dialog_->show();
        dialog_->raise();
        refresh_dist();
    });
}

CritPanel::~CritPanel() { stop(); }

QWidget* CritPanel::widget(const std::string& name) const {
    if (name == "crit") return tick_;
    for (int k = 0; k < 4; k++)
        if (name == std::string("crit_") + kKinds[k]) return kind_[size_t(k)];
    if (name == "crit_persist") return persist_;
    if (name == "crit_box") return box_;
    if (name == "crit_dist") return dist_btn_;
    if (name == "crit_smooth") return smooth_;
    if (name == "crit_note") return note_;
    return nullptr;
}

std::string CritPanel::key_of(const ex::OutputSet& o, const std::string& fld, double sigma) const {
    const ex::FieldFile* f = o.file("density");
    std::string stamp = "?";
    std::error_code ec;
    if (f) {
        const auto t = std::filesystem::last_write_time(f->path, ec);
        if (!ec) stamp = std::to_string(static_cast<long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()));
    }
    char s[64];
    std::snprintf(s, sizeof s, "%.6f", sigma);
    return o.root + "|" + std::to_string(o.n) + "|" + stamp + "|" + fld + "|" + grid_ + "|" + s;
}

std::string CritPanel::why_not() const {
    if (!out_ || !geom_) return "no output shown";
    if (geom_->compared) return "not on a comparison";
    if (out_->dim != 3) return "they need a 3D output";
    if (!out_->box) return "the box size of this output is unknown";
    if (!out_->equal_sides()) return "the box is not a cube";
    if (out_->n > critical::kMaxGrid) return "grids over " + std::to_string(critical::kMaxGrid) + "³ are not supported";
    if (!out_->has("density")) return "this output has no density grid";
    const std::string fld = crit_field(geom_->field);
    if (fld.empty()) return "not for this field";
    if (!grid_why_.empty()) return grid_why_;
    if (grid_.empty() && fld != "potential" && !out_->file(fld)) return "this field has no grid";
    return "";
}

// the options of points that are not drawn: none; where they cannot be drawn: greyed
void CritPanel::show_rows() {
    const bool on = tick_->isChecked();
    const std::string why = !away_.empty() ? away_ : out_ && geom_ ? why_not() : "";
    set_use(tick_, true, why.empty() || !away_.empty() ? why : "No critical points: " + why);
    for (auto* b : kind_) set_use(b, on, on ? why : "");
    for (QWidget* w : {static_cast<QWidget*>(persist_), static_cast<QWidget*>(box_), static_cast<QWidget*>(dist_btn_),
                       static_cast<QWidget*>(smooth_)})
        set_use(w, on, why);
    for (QLayout* r : rows_) form_->setRowVisible(r, on);
}

void CritPanel::set_away(const std::string& why) {
    if (why == away_) return;
    away_ = why;
    show_rows();
}

// the points are those of the grid the map shows: the divergence's mean field or stream average, the potential written
void CritPanel::pick_grid() {
    grid_.clear(), grid_why_.clear();
    const std::string& f = geom_->field;
    const ex::FieldFile* own = out_->file(f);
    if (f == "divergence" && geom_->family == "mean" && out_->from_velocity(f, "mean-field")) {
        grid_ = out_->mean_field_file(f);
        if (grid_.empty()) grid_why_ = "write the mean-field grids first (Runs tab)";
    } else if (f == "divergence" && !own) {
        grid_why_ = "this output has no stream average of the divergence";
    } else if ((f == "divergence_streams" || f == "potential") && own) {
        grid_ = own->path;
    }
}

// the search's peak memory; the smoothing 0 is the standard one, as in lamina
double CritPanel::need_gb(const std::string& fld) const {
    const double sigma = sigma_ > 0 ? sigma_ : ex::standard_sigma(*out_);
    return critical::find_bytes(double(out_->n), sigma * double(out_->n) / out_->length()[0],
                                fld == "potential" && grid_.empty()) / gb::kMemory;
}

const CritPanel::Entry* CritPanel::entry() const {
    if (!tick_->isChecked() || !why_not().empty()) return nullptr;
    auto it = cache_.find(key_of(*out_, crit_field(geom_->field), sigma_));
    return it == cache_.end() ? nullptr : &it->second;
}

void CritPanel::request() {
    if (!tick_->isChecked() || !why_not().empty()) return;
    const std::string fld = crit_field(geom_->field);
    const std::string key = key_of(*out_, fld, sigma_);
    if (proc_ && ahead_ && proc_key_ == key) {    // found ahead meanwhile: now asked for
        ahead_ = false;
        note();
        return;
    }
    if (cache_.count(key) || (proc_ && proc_key_ == key)) return;
    stop();
    const std::string why = memory_refused(
        owner_, "Find the critical points", need_gb(fld),
        [&] { return search_kept(lamina_, search_args(fld), QProcessEnvironment::systemEnvironment()); }, confirm_heavy);
    if (!why.empty()) {
        cache_[key] = Entry{nullptr, why};
        note();
        return;
    }
    start_search(fld, key);
}

// Luuk's choice of 16 Dec (item 4): the critical points of the map shown (its field, at the voids' smoothing) found
// while they are not ticked, on a lower priority, so that ticking them draws at once (lamina critical keeps them on
// disk too). Only when nothing else searches, no DTFE run is going and they fit the free memory with room to spare.
bool CritPanel::ahead() {
    if (proc_ || tick_->isChecked() || !why_not().empty() || std::getenv("LAMINA_NO_OVERLAYS_AHEAD")) return false;
    const std::string fld = crit_field(geom_->field);
    const std::string key = key_of(*out_, fld, sigma_);
    if (cache_.count(key) || ahead_failed_.count(key)) return false;
    if (!ahead_room(need_gb(fld))) return false;
    ahead_ = true;
    start_search(fld, key);
    return true;
}

QStringList CritPanel::search_args(const std::string& fld) const {
    QStringList args = {"critical", qs(out_->file("density")->path), "--field", qs(fld)};
    if (sigma_ > 0) args << "--smooth-mpc" << QString::number(sigma_, 'g', 17);
    if (!grid_.empty()) args << "--grid" << qs(grid_);
    return args << "--cache-dir" << qs(cache_dir_);
}

void CritPanel::start_search(const std::string& fld, const std::string& key) {
    proc_ = new QProcess(this);
    if (ahead_) nice_child(proc_);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("CLICOLOR_FORCE");
    if (ahead_) env.insert("LAMINA_BACKGROUND", "1");   // (macOS: the utility QoS class, util.h)
    proc_->setProcessEnvironment(env);
    proc_key_ = key;
    proc_out_ = out_;
    err_buf_.clear();
    prog_ = 0;
    read_f_ = -1;
    read_s_ = 0;
    t0_ = std::chrono::steady_clock::now();
    const double cell = out_->length()[0] / double(out_->n);
    est_ = times::expect(times::smoothed_search("critical points", out_->n, sigma_ > 0 ? sigma_ / cell : ex::standard_sigma(*out_) / cell, fld));
    ticker_->start();
    QProcess* p = proc_;
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus) {
        if (p == proc_) done(code);
        else p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || p != proc_) return;
        cache_[proc_key_] = Entry{nullptr, not_started(*p)};
        proc_ = nullptr;
        ahead_ = false;
        p->deleteLater();
        note();
        if (changed) changed();
    });
    p->start(qs(lamina_), search_args(fld));
    note();
}

void CritPanel::stop() {
    ahead_ = false;
    if (!proc_) return;
    QProcess* p = proc_;
    proc_ = nullptr;
    proc_key_.clear();
    p->disconnect(this);
    p->kill();
    p->waitForFinished(2000);
    p->deleteLater();
}

void CritPanel::done(int code) {
    const bool quiet = ahead_;                // a search ahead: kept, said nowhere
    ahead_ = false;
    QProcess* p = proc_;
    const std::string key = proc_key_;
    auto o = proc_out_;
    proc_ = nullptr;
    proc_key_.clear();
    proc_out_.reset();
    std::string out = p->readAllStandardOutput().toStdString();
    std::string err = err_buf_ + p->readAllStandardError().toStdString();
    err_buf_.clear();
    p->deleteLater();
    {                                          // (the progress lines are not the error)
        std::string kept;
        size_t a = 0;
        while (a < err.size()) {
            size_t b = err.find('\n', a);
            if (b == std::string::npos) b = err.size();
            const std::string line = err.substr(a, b - a);
            if (line.rfind("lamina critical: progress ", 0) != 0) kept += line + "\n";
            a = b + 1;
        }
        err = kept;
    }
    try {
        if (code != 0 || last_line(out).empty()) throw std::runtime_error(search_error("critical", err, code));
        json::object j;
        std::shared_ptr<CritResult> r;
        try {
            j = lamina::parse_json(last_line(out)).as_object();
            r = std::make_shared<CritResult>(read_critical(j));
        } catch (const std::exception&) {
            throw std::runtime_error(ex::kUnreadable);
        }
        if (o && o->box) {
            const auto lo = o->lo(), len = o->length();
            const json::array& jl = j.at("lo_mpc").as_array();
            bool same = std::fabs(r->box - len[0]) <= 1e-6 * len[0];
            for (size_t a = 0; a < 3 && a < jl.size(); a++) same = same && std::fabs(num(jl[a]) - lo[a]) <= 1e-6 * len[0];
            if (!same) throw std::runtime_error(ex::kOtherBox);
        }
        cache_[key] = Entry{r, ""};
    } catch (const std::exception& e) {
        if (quiet) cache_.erase(key), ahead_failed_.insert(key);        // (asked for later: tried again, and said then)
        else cache_[key] = Entry{nullptr, e.what()};
    }
    note();
    refresh_dist();
    if (changed && !quiet) changed();
    request();
    if (quiet && ahead_done) ahead_done();
}

std::vector<int64_t> CritPanel::rows(const CritResult& r, int kind) const {
    const CritPoints& p = r.kinds[size_t(kind)];
    std::vector<int64_t> out;
    const double cut = persist_->value();
    for (size_t i = 0; i < p.nu.size(); i++) {
        if (cut > 0 && !(p.persistence[i] >= cut)) continue;        // NaN (a saddle paired with a saddle) is not kept
        if (box_->isChecked() && (kind == 0 || kind == 3) && !p.box[i]) continue;
        if (i < p.split.size() && p.split[i]) continue;             // the grid's own duplicates of a point
        out.push_back(int64_t(i));
    }
    return out;
}

// the persistence is in ln(1+δ) for the density, in standard deviations for the other fields: a limit of each
void CritPanel::set_unit(const std::string& fld) {
    const int u = fld.empty() ? unit_ : fld == "density" ? 0 : 1;
    if (u == unit_) return;
    cut_[size_t(unit_)] = persist_->value();
    unit_ = u;
    const QSignalBlocker quiet(persist_);
    persist_->setSuffix(QString::fromUtf8(kUnit[u]));
    persist_->setValue(cut_[size_t(u)]);
}

json::object CritPanel::state() const {
    auto cut = cut_;
    cut[size_t(unit_)] = persist_->value();
    json::array kinds;
    for (size_t k = 0; k < 4; k++)
        if (kind_[k]->isChecked()) kinds.emplace_back(kKinds[k]);
    return {{"on", tick_->isChecked()}, {"kinds", kinds}, {"persistence_ln", cut[0]}, {"persistence_sigma", cut[1]},
            {"voids_rule", box_->isChecked()}, {"smoothing", smooth_->currentIndex() == 1 ? "voids" : "map"}};
}

void CritPanel::restore_state(const json::object& d, bool tick) {
    auto ticked = [&](const char* k) {
        const json::value* v = d.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    auto limit = [&](const char* k) {
        const json::value* v = d.if_contains(k);
        return v && v->is_number() ? v->to_number<double>() : 0.0;
    };
    cut_ = {limit("persistence_ln"), limit("persistence_sigma")};
    {
        const QSignalBlocker b0(persist_), b1(box_), b2(smooth_);
        persist_->setValue(cut_[size_t(unit_)]);
        box_->setChecked(ticked("voids_rule"));
        const json::value* s = d.if_contains("smoothing");
        smooth_->setCurrentIndex(s && s->is_string() && s->as_string() == "voids" ? 1 : 0);
    }
    if (const json::value* v = d.if_contains("kinds"); v && v->is_array())
        for (size_t k = 0; k < 4; k++) {
            const QSignalBlocker quiet(kind_[k]);
            kind_[k]->setChecked(std::find(v->as_array().begin(), v->as_array().end(), json::value(kKinds[k])) != v->as_array().end());
        }
    if (tick && ticked("on") && !tick_->isChecked()) tick_->setChecked(true);
    else if (changed) changed();
}

double CritPanel::pick_sigma() const {
    return smooth_->currentIndex() == 1 || !(map_sigma_ > 0) ? voids_sigma_ : map_sigma_;
}

std::optional<CritLayer> CritPanel::layer(std::shared_ptr<const ex::OutputSet> o, const SliceGeom& g,
                                          double voids_sigma) {
    out_ = std::move(o);
    geom_ = g;
    pick_grid();
    voids_sigma_ = voids_sigma;
    map_sigma_ = g.smooth_mpc;
    sigma_ = pick_sigma();
    set_unit(crit_field(g.field));
    shown_.clear();
    reach_ = std::max(3.0, 0.012 * std::max(g.n0, g.n1));
    show_rows();
    request();
    const Entry* e = entry();
    note();
    refresh_dist();
    if (!e || !e->res) return std::nullopt;
    const CritResult& r = *e->res;
    CritLayer L;
    for (int k = 0; k < 4; k++) {
        if (!kind_[size_t(k)]->isChecked()) continue;
        const auto rw = rows(r, k);
        if (rw.empty()) continue;
        std::vector<ex::Vec3> c;
        for (int64_t i : rw) c.push_back(r.kinds[size_t(k)].pos[size_t(i)]);
        for (const auto& m : ex::void_marks(c, std::vector<double>(rw.size(), r.sigma), r.box, g.axis, g.position,
                                           g.rest, g.lo, g.hi, g.n0, g.n1, g.half, r.periodic))
            L.points.push_back({m.x, m.y, k, m.own, rw[size_t(m.k)]});
    }
    shown_ = L.points;
    return L;
}

std::string CritPanel::hover_text(double x, double y) const {
    const CritLayer::Point* best = nullptr;
    double bd = reach_;
    for (const auto& p : shown_) {
        const double d = std::hypot(p.x - x, p.y - y);
        if (d <= bd) best = &p, bd = d;
    }
    if (!best) return "";                      // the hit test first: the result's key stats the density file
    const Entry* e = entry();
    if (!e || !e->res) return "";
    const CritPoints& p = e->res->kinds[size_t(best->kind)];
    const size_t i = size_t(best->row);
    char b[320];
    std::string pers;
    if (std::isfinite(p.persistence[i])) {
        char q[80];
        std::snprintf(q, sizeof q, ", persistence %.2f%s", p.persistence[i],
                      e->res->unit == "ln(1+delta)" ? " in ln(1+δ)" : " σ");
        pers = q;
    }
    // the curvature in the map's own unit (the grid's times its scale factor) per Mpc²
    const std::string& f = geom_->field;
    std::string unit = f == "scalar" ? out_->scalar_units().second : ex::field_unit(f);
    if (unit.empty()) unit = "Mpc⁻²";
    else unit += unit.size() > 4 && unit.compare(unit.size() - 4, 4, "/Mpc") == 0 ? "³" : "/Mpc²";
    const double k = out_->velocity_factor(f);
    std::snprintf(b, sizeof b, "%s: ν %.2f%s, λ (%.3g, %.3g, %.3g) %s", kKindName[best->kind], p.nu[i], pers.c_str(),
                  k * p.eig[i][0], k * p.eig[i][1], k * p.eig[i][2], unit.c_str());
    return b;
}

void CritPanel::note() {
    std::string t;
    if (tick_->isChecked()) {
        if (!why_not().empty()) {
        } else if (proc_ && proc_key_ == key_of(*out_, crit_field(geom_->field), sigma_)) {
            t = "Finding the critical points: " + progress_text();
        } else if (const Entry* e = entry()) {
            if (!e->res) {
                t = "No critical points: " + e->error;
            } else {
                for (int k = 0; k < 4; k++)
                    if (kind_[size_t(k)]->isChecked())
                        t += (t.empty() ? "" : ", ") + std::to_string(rows(*e->res, k).size()) + " " + kKindLabel[k];
                if (!t.empty()) t += " in the box · smoothed at " + mpc_text(e->res->sigma);
            }
        }
    }
    note_->setText(qs(t));
    form_->setRowVisible(note_, !t.empty());
}

void CritPanel::read_progress() {
    if (!proc_) return;
    err_buf_ += proc_->readAllStandardError().toStdString();
    size_t end = err_buf_.rfind('\n');
    if (end == std::string::npos) return;
    const std::string tag = "lamina critical: progress ";
    for (size_t at = err_buf_.rfind(tag, end); at != std::string::npos && at < end;) {
        if (at == 0 || err_buf_[at - 1] == '\n') {
            double f = 0;
            if (std::sscanf(err_buf_.c_str() + at + tag.size(), "%lf", &f) == 1) prog_ = std::clamp(f, 0.0, 1.0);
            if (read_f_ < 0) {                    // the read's own line (its time is the disk's, not the work's)
                const size_t r = err_buf_.find(tag);
                for (size_t a = r; a != std::string::npos && a < end; a = err_buf_.find(tag, a + 1)) {
                    double rf = 0, rs = 0;
                    char st[64] = {};
                    if (std::sscanf(err_buf_.c_str() + a + tag.size(), "%lf %63s (%lf s)", &rf, st, &rs) == 3 &&
                        std::string(st) == "read") {
                        read_f_ = rf;
                        read_s_ = rs;
                        break;
                    }
                }
            }
            break;
        }
        if (at == 0) break;
        at = err_buf_.rfind(tag, at - 1);
    }
}

std::string CritPanel::progress_text() const {
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    char b[64];
    if (prog_ <= 0) {
        std::snprintf(b, sizeof b, "%.0f s ", secs);
        return b + (est_ ? "of " + times::about(*est_) : "so far");
    }
    // the rate since the grid was read (a slow disk's read said nothing about the rest)
    const bool past_read = read_f_ > 0 && prog_ > read_f_ + 1e-6 && secs > read_s_;
    const double left = past_read ? (secs - read_s_) * (1.0 - prog_) / (prog_ - read_f_) : secs * (1.0 - prog_) / prog_;
    std::snprintf(b, sizeof b, "%.0f%%, about ", 100.0 * prog_);
    return b + times::duration(std::max(1.0, left)) + " left";
}

void CritPanel::refresh_dist() {
    if (!dialog_ || !dialog_->isVisible()) return;
    const Entry* e = entry();
    if (!e || !e->res) {
        dialog_->show_data("No critical points on the map", {});
        return;
    }
    std::map<int, std::vector<double>> d;
    for (int k = 0; k < 4; k++) {
        if (!kind_[size_t(k)]->isChecked()) continue;
        std::vector<double> v;
        for (int64_t i : rows(*e->res, k)) v.push_back(e->res->kinds[size_t(k)].nu[size_t(i)]);
        d[k] = std::move(v);
    }
    std::string t = out_->title + ": " + field_text(e->res->field) + ", smoothed at " + mpc_text(e->res->sigma) + ", whole box";
    if (persist_->value() > 0) {
        char q[80];
        std::snprintf(q, sizeof q, ", persistence ≥ %g%s", persist_->value(),
                      e->res->unit == "ln(1+delta)" ? " in ln(1+δ)" : " σ");
        t += q;
    }
    if (box_->isChecked()) t += ", the voids' rule only";
    dialog_->show_data(qs(t), std::move(d));
}

json::object CritPanel::dump() const {
    json::object d;
    d["ticked"] = tick_->isChecked();
    d["enabled"] = tick_->isEnabled();
    d["searching"] = searching();
    d["note"] = note_->text().toStdString();
    d["tip"] = tick_->toolTip().toStdString();
    d["smooth"] = smooth_->currentIndex() == 1 ? "voids" : "map";
    d["sigma"] = sigma_;
    d["progress"] = prog_;
    d["persist"] = persist_->text().toStdString();
    d["suffix"] = persist_->suffix().toStdString();
    const Entry* e = entry();
    d["error"] = e && !e->res ? json::value(e->error) : json::value(nullptr);
    json::array rws;
    if (e && e->res)
        for (int k = 0; k < 4; k++) {
            json::array a;
            if (kind_[size_t(k)]->isChecked())
                for (int64_t i : rows(*e->res, k)) a.push_back(i);
            rws.push_back(a);
        }
    d["rows"] = rws;
    json::array pts;
    for (const auto& p : shown_) pts.push_back(json::array{p.x, p.y, p.kind, p.own, p.row});
    d["points"] = pts;
    d["dialog"] = dialog_ && dialog_->isVisible();
    return d;
}

}  // namespace lamina::app
