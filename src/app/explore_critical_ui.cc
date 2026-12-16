#include "explore_critical_ui.h"

#include <QCheckBox>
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
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>

#include "../analysis/explore_data.h"
#include "../analysis/explore_view.h"
#include "../analysis/npstats.h"
#include "../analysis/util.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace json = boost::json;

namespace {
constexpr double kCritBytesPerCell = 16.0;   // lamina critical: the grid, its smoothing, the basin labels (f32 + i32)
QString qs(const std::string& s) { return QString::fromStdString(s); }

const char* const kKinds[4] = {"minima", "saddle1", "saddle2", "maxima"};
const char* const kKindName[4] = {"minimum", "1-saddle", "2-saddle", "maximum"};
const char* const kKindLabel[4] = {"minima", "1-saddles", "2-saddles", "maxima"};
const char* const kKindGlyph[4] = {"○", "×", "△", "+"};
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string field_text(const std::string& f) {
    static const std::map<std::string, std::string> t = {
        {"density", "the density contrast"},           {"divergence", "the velocity divergence"},
        {"dispersion", "the velocity dispersion"},     {"mass_flux_divergence", "the mass-flux divergence"},
        {"scalar", "the scalar"},                      {"potential", "the gravitational potential"}};
    auto it = t.find(f);
    return it == t.end() ? f : it->second;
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

const char* kTip =
    "Draw the shown field's critical points, smoothed in 3D at the voids' σ: minima ○, 1-saddles ×, 2-saddles △ and "
    "maxima +, large and filled on this slice's own layer, thin within σ of it. All four are found by one rule (each "
    "grid point against its 14 neighbours of the grid's triangulation), so on a periodic box minima − 1-saddles + "
    "2-saddles − maxima = 0 exactly; each position is refined below a cell. In the density, 1-saddles sit in the walls "
    "between two voids and 2-saddles on the filaments between two clusters. Fields: density, velocity divergence, "
    "dispersion, mass-flux divergence, a custom scalar, and the potential for the T-web";
const char* kPersistTip =
    "Hide the minor points: a minimum's persistence is how far its basin fills before it spills over a 1-saddle into a "
    "deeper one, a maximum's how far its peak drops before joining a higher one. For the density it is measured in "
    "ln(1 + δ) (0.1 = a basin 10% emptier than its rim); for the other fields in units of the field's spread σ (ν). "
    "The saddle that closes such a pair takes its persistence; saddles paired with another saddle have none and are "
    "hidden while a cut is set. Unlike a box of cells, the cut means the same on every grid";
const char* kBoxTip =
    "Only the minima and maxima that are also the extremum of their footprint box: the void catalogue's own rule (the "
    "thesis's), so the minima drawn are the catalogue's voids";
}  // namespace

CritResult read_critical(const json::object& j) {
    CritResult r;
    r.field = std::string(j.at("field").as_string());
    if (const json::value* u = j.if_contains("persistence_unit"); u && u->is_string()) r.unit = std::string(u->as_string());
    r.sigma = num(j.at("sigma_mpc"));
    r.box = num(j.at("box_mpc"));
    if (const json::value* p = j.if_contains("periodic"); p && p->is_bool()) r.periodic = p->as_bool();
    r.euler = j.at("euler").to_number<int64_t>();
    const json::object& pts = j.at("points").as_object();
    for (int t = 0; t < 4; t++) {
        const json::object& k = pts.at(kKinds[t]).as_object();
        CritPoints& c = r.kinds[size_t(t)];
        const auto pos = nums(k, "pos_mpc"), eig = nums(k, "eig_mpc2");
        c.nu = nums(k, "nu");
        c.persistence = nums(k, "persistence");
        const auto box = nums(k, "box_extremum");
        const size_t n = c.nu.size();
        if (pos.size() != 3 * n || eig.size() != 3 * n || c.persistence.size() != n || box.size() != n)
            throw std::invalid_argument("lamina critical's points are malformed");
        for (size_t i = 0; i < n; i++) {
            c.pos.push_back({pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]});
            c.eig.push_back({eig[3 * i], eig[3 * i + 1], eig[3 * i + 2]});
            c.box.push_back(box[i] != 0);
        }
    }
    return r;
}

std::string crit_field(const std::string& f) {
    static const std::map<std::string, std::string> m = {
        {"density", "density"},       {"divergence", "divergence"},   {"divergence_streams", "divergence"},
        {"dispersion", "dispersion"}, {"mass_flux_divergence", "mass_flux_divergence"}, {"scalar", "scalar"},
        {"tweb", "potential"},        {"tweb_eigenvalues", "potential"}};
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
    auto* row = new QHBoxLayout;
    for (int k = 0; k < 4; k++) {
        auto* b = new QToolButton;
        b->setText(QString::fromUtf8(kKindGlyph[k]) + " " + kKindLabel[k]);
        b->setCheckable(true);
        b->setChecked(true);
        const auto& c = kCritColour[size_t(k)];
        b->setStyleSheet(QString("QToolButton:checked { color: rgb(%1,%2,%3); font-weight: bold }")
                             .arg(c[0])
                             .arg(c[1])
                             .arg(c[2]));
        b->setToolTip(QString("Draw the ") + kKindLabel[k]);
        row->addWidget(b);
        kind_[size_t(k)] = b;
    }
    row->addStretch(1);
    form->addRow(tick_, row);
    auto* krow = new QHBoxLayout;
    krow->addWidget(new QLabel(QString::fromUtf8("persistence ≥")));
    persist_ = new QDoubleSpinBox;
    persist_->setRange(0.0, 20.0);
    persist_->setDecimals(2);
    persist_->setSingleStep(0.1);
    persist_->setSuffix(QString::fromUtf8(" σ"));
    persist_->setSpecialValueText("any");
    persist_->setKeyboardTracking(false);
    persist_->setToolTip(kPersistTip);
    krow->addWidget(persist_);
    box_ = new QCheckBox("box extrema only");
    box_->setToolTip(kBoxTip);
    krow->addWidget(box_);
    dist_btn_ = new QPushButton(QString::fromUtf8("PDF / CDF…"));
    dist_btn_->setToolTip(QString::fromUtf8("The distributions of ν = (value − mean) / σ of the points drawn, per kind"));
    krow->addWidget(dist_btn_);
    krow->addStretch(1);
    form->addRow("Keep", krow);
    note_ = new QLabel;
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    form->addRow("", note_);
    form->setRowVisible(note_, false);
    auto enable = [this] {
        const bool on = tick_->isChecked();
        for (auto* b : kind_) b->setEnabled(on);
        for (QWidget* w : {static_cast<QWidget*>(persist_), static_cast<QWidget*>(box_),
                           static_cast<QWidget*>(dist_btn_)})
            w->setEnabled(on);
    };
    enable();
    auto redraw = [this] {
        note();
        refresh_dist();
        if (changed) changed();
    };
    connect(tick_, &QCheckBox::toggled, this, [this, enable, redraw](bool on) {
        enable();
        if (on)
            for (auto it = cache_.begin(); it != cache_.end();)
                it = it->second.error.empty() ? std::next(it) : cache_.erase(it);
        request();
        redraw();
    });
    for (auto* b : kind_) connect(b, &QToolButton::toggled, this, redraw);
    connect(box_, &QCheckBox::toggled, this, redraw);
    connect(persist_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, redraw);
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
    return o.root + "|" + std::to_string(o.n) + "|" + stamp + "|" + fld + "|" + s;
}

std::string CritPanel::why_not() const {
    if (!out_ || !geom_) return "no output shown";
    if (out_->dim != 3) return "they need a 3D output";
    if (!out_->has("density")) return "this output has no density grid";
    if (crit_field(geom_->field).empty())
        return "the " + geom_->field + " field has none worth drawing (they are drawn for the density, the velocity "
               "divergence, the dispersion, a scalar and the T-web's potential)";
    return "";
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
    if (cache_.count(key) || (proc_ && proc_key_ == key)) return;
    stop();
    const ex::FieldFile* f = out_->file("density");
    const double n = double(out_->n);
    if (!heavy_ok(owner_, "Find the critical points",
                  "Finding the critical points of " + out_->title + " reads and smooths the whole grid; that",
                  kCritBytesPerCell * n * n * n / 1e9, confirm_heavy, status)) {
        cache_[key] = Entry{nullptr, "not started while a DTFE run is going (tick again to retry)"};
        note();
        return;
    }
    QStringList args = {"critical", qs(f->path), "--field", qs(fld)};
    if (sigma_ > 0) args << "--smooth-mpc" << QString::number(sigma_, 'g', 17);
    args << "--cache-dir" << qs(cache_dir_);
    proc_ = new QProcess(this);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("CLICOLOR_FORCE");
    proc_->setProcessEnvironment(env);
    proc_key_ = key;
    proc_out_ = out_;
    QProcess* p = proc_;
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus) {
        if (p == proc_) done(code);
        else p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || p != proc_) return;
        cache_[proc_key_] = Entry{nullptr, "could not start lamina: " + p->errorString().toStdString()};
        proc_ = nullptr;
        p->deleteLater();
        note();
        if (changed) changed();
    });
    p->start(qs(lamina_), args);
    note();
}

void CritPanel::stop() {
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
    QProcess* p = proc_;
    const std::string key = proc_key_;
    auto o = proc_out_;
    proc_ = nullptr;
    proc_key_.clear();
    proc_out_.reset();
    std::string out = p->readAllStandardOutput().toStdString(), err = p->readAllStandardError().toStdString();
    p->deleteLater();
    auto last_line = [](std::string s) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        const size_t k = s.rfind('\n');
        return k == std::string::npos ? s : s.substr(k + 1);
    };
    try {
        if (code != 0 || last_line(out).empty()) {
            std::string e = last_line(err);
            if (e.rfind("lamina critical: ", 0) == 0) e = e.substr(17);
            throw std::runtime_error(e.empty() ? "lamina exited with " + std::to_string(code) : e);
        }
        const json::object j = lamina::parse_json(last_line(out)).as_object();
        auto r = std::make_shared<CritResult>(read_critical(j));
        if (o && o->box) {
            const auto lo = o->lo(), len = o->length();
            const json::array& jl = j.at("lo_mpc").as_array();
            bool same = std::fabs(r->box - len[0]) <= 1e-6 * len[0];
            for (size_t a = 0; a < 3 && a < jl.size(); a++) same = same && std::fabs(num(jl[a]) - lo[a]) <= 1e-6 * len[0];
            if (!same) throw std::runtime_error("the points' box is not the map's");
        }
        cache_[key] = Entry{r, ""};
        std::string msg = "critical points of " + field_text(r->field) + ": ";
        for (int k = 0; k < 4; k++)
            msg += (k ? ", " : "") + std::to_string(r->kinds[size_t(k)].nu.size()) + " " + kKindLabel[k];
        char b[64];
        std::snprintf(b, sizeof b, " (σ %.3g Mpc)", r->sigma);
        if (status) status(msg + b);
    } catch (const std::exception& e) {
        cache_[key] = Entry{nullptr, e.what()};
    }
    note();
    refresh_dist();
    if (changed) changed();
    request();
}

std::vector<int64_t> CritPanel::rows(const CritResult& r, int kind) const {
    const CritPoints& p = r.kinds[size_t(kind)];
    std::vector<int64_t> out;
    const double cut = persist_->value();
    for (size_t i = 0; i < p.nu.size(); i++) {
        if (cut > 0 && !(p.persistence[i] >= cut)) continue;        // NaN (a saddle paired with a saddle) is not kept
        if (box_->isChecked() && (kind == 0 || kind == 3) && !p.box[i]) continue;
        out.push_back(int64_t(i));
    }
    return out;
}

std::optional<CritLayer> CritPanel::layer(std::shared_ptr<const ex::OutputSet> o, const SliceGeom& g, double sigma) {
    out_ = std::move(o);
    geom_ = g;
    sigma_ = sigma;
    shown_.clear();
    reach_ = std::max(3.0, 0.012 * std::max(g.n0, g.n1));
    request();
    const Entry* e = entry();
    const QString unit = QString::fromUtf8(e && e->res && e->res->unit == "ln(1+delta)" ? " ln(1+δ)" : " σ");
    if (persist_->suffix() != unit) persist_->setSuffix(unit);
    note();
    refresh_dist();
    if (!e || !e->res || g.compared) return std::nullopt;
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
    const bool ext = best->kind == 0 || best->kind == 3;
    std::string pers;
    if (std::isfinite(p.persistence[i])) {
        char q[80];
        std::snprintf(q, sizeof q, ", persistence %.2f%s", p.persistence[i],
                      e->res->unit == "ln(1+delta)" ? " in ln(1+δ)" : "σ");
        pers = q;
    }
    std::snprintf(b, sizeof b, "%s%s: ν %.2f%s, λ (%.3g, %.3g, %.3g) Mpc⁻²", kKindName[best->kind],
                  ext && p.box[i] ? " (box extremum)" : "", p.nu[i], pers.c_str(), p.eig[i][0], p.eig[i][1],
                  p.eig[i][2]);
    return b;
}

void CritPanel::note() {
    std::string t;
    if (tick_->isChecked()) {
        const std::string why = why_not();
        if (!why.empty()) {
            t = "no critical points: " + why;
        } else if (proc_ && proc_key_ == key_of(*out_, crit_field(geom_->field), sigma_)) {
            t = "finding the critical points of " + field_text(crit_field(geom_->field)) + " (a kept result takes a second)";
        } else if (const Entry* e = entry()) {
            if (!e->res) {
                t = "no critical points: " + e->error;
            } else {
                char b[96];
                std::snprintf(b, sizeof b, " smoothed at σ %.3g Mpc: ", e->res->sigma);
                t = "of " + field_text(e->res->field) + b;
                bool first = true;
                for (int k = 0; k < 4; k++) {
                    if (!kind_[size_t(k)]->isChecked()) continue;
                    t += (first ? "" : ", ") + std::to_string(rows(*e->res, k).size()) + " " + kKindLabel[k];
                    first = false;
                }
                t += " in the box; Euler sum " + std::to_string(e->res->euler);
            }
        }
    }
    note_->setText(qs(t));
    form_->setRowVisible(note_, !t.empty());
}

void CritPanel::refresh_dist() {
    if (!dialog_ || !dialog_->isVisible()) return;
    const Entry* e = entry();
    if (!e || !e->res) {
        dialog_->show_data("No critical points for the map now (tick Critical points; the field must have them).", {});
        return;
    }
    std::map<int, std::vector<double>> d;
    for (int k = 0; k < 4; k++) {
        if (!kind_[size_t(k)]->isChecked()) continue;
        std::vector<double> v;
        for (int64_t i : rows(*e->res, k)) v.push_back(e->res->kinds[size_t(k)].nu[size_t(i)]);
        d[k] = std::move(v);
    }
    char b[96];
    std::snprintf(b, sizeof b, " at σ %.3g Mpc, the whole box", e->res->sigma);
    std::string t = out_->title + ": " + field_text(e->res->field) + b;
    if (persist_->value() > 0) {
        char q[80];
        std::snprintf(q, sizeof q, ", persistence ≥ %g%s", persist_->value(),
                      e->res->unit == "ln(1+delta)" ? " in ln(1+δ)" : "σ");
        t += q;
    }
    if (box_->isChecked()) t += ", box extrema only";
    dialog_->show_data(qs(t), std::move(d));
}

json::object CritPanel::dump() const {
    json::object d;
    d["ticked"] = tick_->isChecked();
    d["searching"] = searching();
    d["note"] = note_->text().toStdString();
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
