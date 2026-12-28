#include "explore_critical_ui.h"
#include "explore_rows.h"
#include "wrap_row.h"

#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QThreadPool>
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
#include "../analysis/free_later.h"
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

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr double kHurryS = 0.6;            // a search asked for this soon after another: a box or a menu held down
constexpr int kHurryMs = 400;              // ... starts once nothing else is asked for this long (what is on disk at once)
constexpr double kNoRoomS = 60;            // no room for a search ahead: tried again after this
constexpr double kManyAhead = 1e5;         // the points of a box: more are not searched for ahead of a smoothing or a redshift
constexpr size_t kManyValues = 20000;      // the distributions of more points are made off the window's thread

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
        for (int a = 0; a < 3; a++) {
            auto& order = c.along[size_t(a)];
            for (size_t i = 0; i < n; i++)
                if (std::isfinite(c.pos[i][size_t(a)])) order.push_back(int32_t(i));
            std::sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return c.pos[size_t(x)][size_t(a)] < c.pos[size_t(y)][size_t(a)]; });
        }
    }
    return r;
}

std::vector<int64_t> CritPoints::within(int axis, double position, double reach, double box) const {
    const auto& order = along[size_t(axis)];
    std::vector<int64_t> out;
    if (order.empty()) return out;
    const double wide = reach * (1 + 1e-9) + 1e-9 * std::fabs(box);      // (void_marks has the last word)
    const auto at = [&](int32_t i) { return pos[size_t(i)][size_t(axis)]; };
    if (!std::isfinite(position) || !std::isfinite(wide) || (box > 0 && 2 * wide >= box)) {
        out.assign(order.begin(), order.end());
    } else {
        const double lo = at(order.front()), hi = at(order.back());
        const double first = box > 0 ? std::floor((lo - position - wide) / box) : 0, last = box > 0 ? std::ceil((hi - position + wide) / box) : 0;
        for (double k = first; k <= last; k++) {
            const double p = position + k * (box > 0 ? box : 0);
            auto it = std::lower_bound(order.begin(), order.end(), p - wide, [&](int32_t i, double v) { return at(i) < v; });
            for (; it != order.end() && at(*it) <= p + wide; ++it) out.push_back(*it);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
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
struct Distributions {
    struct Kind {
        std::vector<double> sorted, hist;
        double mean = 0;
    };
    std::map<int, Kind> kinds;
    double lo = 0, hi = 1, top = 1;                // the values shown, the PDFs' largest
};
constexpr int kDistBins = 40;

Distributions distributions(std::map<int, std::vector<double>> data) {
    Distributions d;
    std::vector<double> all;
    for (const auto& [k, v] : data) all.insert(all.end(), v.begin(), v.end());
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
    double ymax = 0;
    for (auto& [k, v] : data) {
        Distributions::Kind& of = d.kinds[k];
        if (v.empty()) continue;
        std::vector<double> h(kDistBins, 0.0);
        int64_t inside = 0;
        for (double x : v) {
            if (x < lo || x > hi) continue;
            const int b = std::min(kDistBins - 1, int((x - lo) / (hi - lo) * kDistBins));
            h[size_t(b)] += 1, inside++;
        }
        const double w = (hi - lo) / kDistBins;
        for (double& y : h) {
            y = inside ? y / (double(inside) * w) : 0.0;
            ymax = std::max(ymax, y);
        }
        of.hist = std::move(h);
        for (double x : v) of.mean += x;
        of.mean /= double(v.size());
        of.sorted = std::move(v);
        std::sort(of.sorted.begin(), of.sorted.end());
    }
    d.lo = lo, d.hi = hi, d.top = ymax > 0 ? ymax : 1;
    return d;
}

void paint_distributions(QPainter& p, const Distributions& d, QSize size, const QFont& font) {
    p.fillRect(QRect(QPoint(0, 0), size), Qt::white);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setFont(font);
    const double lo = d.lo, hi = d.hi;
    const int legend_h = 22 * int((d.kinds.size() + 1) / 2) + 8;
    const QRectF area(0, 0, size.width(), size.height() - legend_h);
    const QRectF pdf_r(area.left() + 56, area.top() + 10, area.width() / 2 - 76, area.height() - 50);
    const QRectF cdf_r(area.width() / 2 + 56, area.top() + 10, area.width() / 2 - 76, area.height() - 50);
    auto frame = [&](const QRectF& r, const QString& xl, const QString& yl, double y1) {
        p.setPen(QPen(QColor(0, 0, 0, 40), 1));
        for (double t : ex::nice_ticks(lo, hi, 6, false)) {
            const double x = r.left() + (t - lo) / (hi - lo) * r.width();
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()));
        }
        p.setPen(QPen(Qt::black, 1));
        p.drawRect(r);
        QFont f = font;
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
    frame(pdf_r, QString::fromUtf8("ν = (value − mean) / σ"), "PDF", d.top * 1.05);
    frame(cdf_r, QString::fromUtf8("ν"), "CDF", 1.0);
    int li = 0;
    for (const auto& [k, v] : d.kinds) {
        const std::vector<double>& s = v.sorted;
        if (s.empty()) continue;
        const auto& c = kCritColour[size_t(k)];
        const QPen pen(QColor(c[0], c[1], c[2]), 1.6);
        p.setPen(pen);
        p.save();
        p.setClipRect(pdf_r);
        QPainterPath path;
        for (int b = 0; b < kDistBins; b++) {
            const double x0 = pdf_r.left() + double(b) / kDistBins * pdf_r.width();
            const double x1 = pdf_r.left() + double(b + 1) / kDistBins * pdf_r.width();
            const double y = pdf_r.bottom() - v.hist[size_t(b)] / (d.top * 1.05) * pdf_r.height();
            if (b == 0) path.moveTo(x0, pdf_r.bottom());
            path.lineTo(x0, y);
            path.lineTo(x1, y);
        }
        path.lineTo(pdf_r.right(), pdf_r.bottom());
        p.drawPath(path);
        p.setClipRect(cdf_r);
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
        const double lx = 60 + (li % 2) * size.width() / 2.0, ly = size.height() - legend_h + 6 + (li / 2) * 22;
        p.drawLine(QPointF(lx, ly + 8), QPointF(lx + 24, ly + 8));
        p.setPen(Qt::black);
        p.drawText(QPointF(lx + 30, ly + 12),
                   QString::fromUtf8("%1 %2 (N %3, mean ν %4)")
                       .arg(QString::fromUtf8(kKindGlyph[k]), kKindLabel[k])
                       .arg(s.size())
                       .arg(v.mean, 0, 'f', 2));
        li++;
    }
}

class DistPlot : public QWidget {
public:
    QSize sizeHint() const override { return {880, 360}; }
    void set(std::map<int, std::vector<double>> data) {
        size_t n = 0;
        for (const auto& [k, v] : data) n += v.size();
        many_ = n > kManyValues;
        if (many_) {
            make([data = std::move(data)] { return std::make_shared<const Distributions>(distributions(data)); });
            return;
        }
        serial_++;                                 // (a picture on its way is not taken any more)
        shape_ = std::make_shared<const Distributions>(distributions(std::move(data)));
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        if (!many_) {
            paint_distributions(p, *shape_, size(), font());
            return;
        }
        p.fillRect(rect(), Qt::white);
        p.drawImage(QPointF(0, 0), picture_);      // (many points: the last picture until this one's is painted)
        if (!making_ && shape_ && (picture_.size() != size() * devicePixelRatio()))
            make([shape = shape_] { return shape; });
    }

private:
    // the distributions and their picture made on a thread
    void make(std::function<std::shared_ptr<const Distributions>()> of) {
        making_ = true;
        const int64_t serial = ++serial_;
        QThreadPool::globalInstance()->start([self = QPointer<DistPlot>(this), of = std::move(of), serial, size = size(),
                                              ratio = devicePixelRatio(), font = font()] {
            const auto shape = of();
            QImage pic(size * ratio, QImage::Format_RGB32);
            pic.setDevicePixelRatio(ratio);
            if (!pic.isNull()) {
                QPainter p(&pic);
                paint_distributions(p, *shape, size, font);
            }
            if (!QCoreApplication::instance()) return;
            QMetaObject::invokeMethod(QCoreApplication::instance(), [self, shape, pic, serial] {
                if (!self || self->serial_ != serial) return;
                self->making_ = false;
                self->shape_ = shape;
                self->picture_ = pic;
                self->update();
            }, Qt::QueuedConnection);
        });
    }
    std::shared_ptr<const Distributions> shape_ = std::make_shared<const Distributions>();
    QImage picture_;
    int64_t serial_ = 0;
    bool many_ = false, making_ = false;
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
        plot->set(std::move(d));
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
        if (out_) now_ = target(out_, sigma_);
        request();
        redraw();
    });
    ticker_ = new QTimer(this);
    ticker_->setInterval(500);
    connect(ticker_, &QTimer::timeout, this, [this] { note(); });
    searcher_ = new OverlaySearcher(this);
    searcher_->ended = [this](const std::shared_ptr<OverlaySearch>& s) { ended(s); };
    connect(dist_btn_, &QPushButton::clicked, this, [this] {
        if (!dialog_) dialog_ = new CritDistDialog(owner_);
        dialog_->show();
        dialog_->raise();
        refresh_dist();
    });
}

CritPanel::~CritPanel() = default;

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

// the points are those of the grid the map shows: the divergence's mean field or stream average, the potential written
CritPanel::Target CritPanel::target(std::shared_ptr<const ex::OutputSet> op, double sigma) const {
    Target t;
    t.out = std::move(op);
    t.sigma = sigma;
    if (!t.out || !geom_) {
        t.why = "no output shown";
        return t;
    }
    const ex::OutputSet& o = *t.out;
    const std::string& f = geom_->field;
    t.fld = crit_field(f);
    const ex::FieldFile* own = o.file(f);
    std::string grid_why;                      // why there is no grid to search
    if (f == "divergence" && geom_->family == "mean" && o.from_velocity(f, "mean-field")) {
        t.grid = o.mean_field_file(f);
        if (t.grid.empty()) grid_why = "write the mean-field grids first (Runs tab)";
    } else if (f == "divergence" && !own) {
        grid_why = "this output has no stream average of the divergence";
    } else if ((f == "divergence_streams" || f == "potential") && own) {
        t.grid = own->path;
    }
    t.why = geom_->compared                    ? "not on a comparison"
            : o.dim != 3                       ? "they need a 3D output"
            : !o.box                           ? "the box size of this output is unknown"
            : !o.equal_sides()                 ? "the box is not a cube"
            : o.n > critical::kMaxGrid         ? "grids over " + std::to_string(critical::kMaxGrid) + "³ are not supported"
            : !o.has("density")                ? "this output has no density grid"
            : t.fld.empty()                    ? "not for this field"
            : !grid_why.empty()                ? grid_why
            : t.grid.empty() && t.fld != "potential" && !o.file(t.fld) ? "this field has no grid"
                                                                       : "";
    if (!t.why.empty()) return t;
    std::string stamp = "?";
    std::error_code ec;
    if (const ex::FieldFile* d = o.file("density")) {
        const auto when = std::filesystem::last_write_time(d->path, ec);
        if (!ec) stamp = std::to_string(static_cast<long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(when.time_since_epoch()).count()));
    }
    char s[64];
    std::snprintf(s, sizeof s, "%.6f", sigma);
    t.key = o.root + "|" + std::to_string(o.n) + "|" + stamp + "|" + t.fld + "|" + t.grid + "|" + s;
    return t;
}

std::string CritPanel::why_not() const { return out_ && geom_ ? now_.why : "no output shown"; }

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

// the search's peak memory; the smoothing 0 is the standard one, as in lamina
double CritPanel::need_gb(const Target& t) const {
    const double sigma = t.sigma > 0 ? t.sigma : ex::standard_sigma(*t.out);
    return critical::find_bytes(double(t.out->n), sigma * double(t.out->n) / t.out->length()[0],
                                t.fld == "potential" && t.grid.empty()) / gb::kMemory;
}

const CritPanel::Entry* CritPanel::entry() const {
    if (!tick_->isChecked() || !why_not().empty()) return nullptr;
    auto it = cache_.find(now_.key);
    return it == cache_.end() ? nullptr : &it->second;
}

void CritPanel::request() {
    if (!tick_->isChecked() || !why_not().empty() || cache_.count(now_.key)) return;
    if (search_ && search_for_.key == now_.key) {
        if (!ahead_) return;
        const double since = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        if (!ahead_lags(est_ ? est_->seconds : 0, since)) {     // found ahead meanwhile: now asked for
            ahead_ = false;
            ticker_->start();
            if (asked) asked();
            note();
            return;
        }
    }
    stop();
    start_search(now_);
}

// Luuk's choice of 16 Dec (item 4): the critical points of the map shown (its field, at the voids' smoothing) found
// while they are not ticked, so that ticking them draws at once (lamina critical keeps them on disk too); while they are
// ticked, those of the map's next smoothing the way it was last stepped, of the next output and of the smoothing on the
// other side. On a lower priority, only when nothing else searches, no DTFE run is going and they fit the free memory
// with room to spare.
bool CritPanel::ahead(std::shared_ptr<const ex::OutputSet> next, double step) {
    if (!out_ || !why_not().empty() || std::getenv("LAMINA_NO_OVERLAYS_AHEAD")) return false;
    std::vector<Target> wanted;
    if (!tick_->isChecked()) {
        wanted.push_back(now_);
    } else {
        const auto few = [](const Target& t) {
            const double sigma = t.sigma > 0 ? t.sigma : ex::standard_sigma(*t.out);
            return 0.05 * std::pow(t.out->length()[0] / sigma, 3) < kManyAhead;       // (a Gaussian field's count, about)
        };
        const auto add = [&](std::shared_ptr<const ex::OutputSet> o, double sigma) {
            Target t = target(std::move(o), sigma);
            if (t.why.empty() && few(t)) wanted.push_back(std::move(t));
        };
        const bool stepped = smooth_->currentIndex() == 0 && map_sigma_ > 0 && step > 0;     // (they follow the map's smoothing)
        if (stepped && sigma_ + sigma_way_ * step > 0) add(out_, sigma_ + sigma_way_ * step);
        if (next) add(std::move(next), sigma_);
        if (stepped && sigma_ - sigma_way_ * step > 0) add(out_, sigma_ - sigma_way_ * step);
    }
    if (search_) {
        const bool likely = std::any_of(wanted.begin(), wanted.end(), [&](const Target& t) { return t.key == search_for_.key; });
        if (!ahead_ || likely) return ahead_;
        stop();                                // (one ahead that is not the next any more)
    }
    for (const Target& t : wanted) {
        if (cache_.count(t.key)) continue;
        if (const auto it = ahead_not_.find(t.key); it != ahead_not_.end() && now_s() < it->second) continue;
        ahead_ = true;
        start_search(t);
        return true;
    }
    return false;
}

void CritPanel::start_search(const Target& t, bool agreed) {
    const ex::OutputSet& o = *t.out;
    auto s = std::make_shared<OverlaySearch>();
    s->command = "critical";
    s->argv = {lamina_, "critical", o.file("density")->path, "--field", t.fld};
    if (t.sigma > 0) s->argv.insert(s->argv.end(), {"--smooth-mpc", QString::number(t.sigma, 'g', 17).toStdString()});
    if (!t.grid.empty()) s->argv.insert(s->argv.end(), {"--grid", t.grid});
    s->argv.insert(s->argv.end(), {"--cache-dir", cache_dir_});
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.remove("CLICOLOR_FORCE");
    if (ahead_) env.insert("LAMINA_BACKGROUND", "1");   // (a few threads on a lower priority, util.h)
    for (const QString& e : env.toStringList()) s->env.push_back(e.toStdString());
    s->need_gb = need_gb(t);
    s->ahead = ahead_;
    s->agreed = agreed;
    auto e = std::make_shared<Entry>();
    s->read = [e, op = t.out](const std::string& line) {           // (on the search's thread)
        std::array<double, 3> at{NAN, NAN, NAN};
        size_t axes = 0;
        try {
            const json::value v = lamina::parse_json(line);
            const json::object& j = v.as_object();
            e->res = std::make_shared<CritResult>(read_critical(j));
            if (op->box) {
                const json::array& lo = j.at("lo_mpc").as_array();
                for (axes = 0; axes < 3 && axes < lo.size(); axes++) at[axes] = num(lo[axes]);
            }
        } catch (const std::exception&) {
            throw std::runtime_error(ex::kUnreadable);
        }
        for (const CritPoints& p : e->res->kinds) e->bytes += double(p.nu.size()) * 80;
        if (!op->box) return;
        const auto lo = op->lo(), len = op->length();
        bool same = std::fabs(e->res->box - len[0]) <= 1e-6 * len[0];
        for (size_t a = 0; a < axes; a++) same = same && std::fabs(at[a] - lo[a]) <= 1e-6 * len[0];
        if (!same) throw std::runtime_error(ex::kOtherBox);
    };
    search_ = s;
    found_ = e;
    search_for_ = t;
    if (!agreed) {
        t0_ = std::chrono::steady_clock::now();
        const double cell = o.length()[0] / double(o.n);
        est_ = times::expect(times::smoothed_search("critical points", o.n, t.sigma > 0 ? t.sigma / cell : ex::standard_sigma(o) / cell, t.fld));
    }
    if (!ahead_) {
        if (now_s() - last_asked_ < kHurryS) s->rest_ms = kHurryMs;
        last_asked_ = now_s();
        if (asked) asked();
        ticker_->start();
    }
    searcher_->start(std::move(s));
    if (!ahead_) note();                       // (one ahead is said nowhere)
}

void CritPanel::stop_ahead(bool memory) {
    if (!search_ || !ahead_) return;
    if (memory) ahead_not_[search_for_.key] = now_s() + kNoRoomS;
    stop();
}

void CritPanel::stop() {
    ahead_ = false;
    ticker_->stop();
    if (!search_) return;
    search_->stop = true;                      // (its thread ends the program and waits until its memory is given back)
    search_.reset();
    found_.reset();
    search_for_ = Target{};
}

// points or an error found; the points over the limit go, those shown longest ago first
void CritPanel::keep(const std::string& key, Entry e) {
    e.used = ++uses_;
    cache_[key] = std::move(e);
    double all = 0;
    for (const auto& [k, v] : cache_) all += v.bytes;
    while (all > kKeptSearchBytes) {
        auto old = cache_.end();
        for (auto it = cache_.begin(); it != cache_.end(); ++it)
            if (it->second.res && it->first != now_.key && it->first != key && (old == cache_.end() || it->second.used < old->second.used)) old = it;
        if (old == cache_.end()) break;
        all -= old->second.bytes;
        cache_.erase(old);
    }
}

int64_t CritPanel::let_go() {
    double freed = 0;
    std::vector<std::shared_ptr<const void>> gone;
    for (auto it = cache_.begin(); it != cache_.end();) {
        if (!it->second.res || it->first == now_.key) {
            ++it;
            continue;
        }
        freed += it->second.bytes;
        gone.push_back(it->second.res);
        it = cache_.erase(it);
    }
    free_later(gone);
    return int64_t(freed);
}

void CritPanel::ended(const std::shared_ptr<OverlaySearch>& s) {
    if (s != search_) return;
    const Target t = search_for_;
    if (!ahead_ && s->end == OverlaySearch::End::no_room) {      // asked for since: the person may be asked
        start_search(t);
        return;
    }
    std::string error = s->error;
    if (s->end == OverlaySearch::End::memory_short) {
        error = memory_question(owner_, "Find the critical points", s->need_gb, s->memory, confirm_heavy);
        if (s != search_) return;              // (something else was asked for meanwhile)
        if (error.empty()) {
            start_search(t, true);
            return;
        }
    }
    const bool quiet = ahead_;                 // a search ahead: kept, said nowhere
    const auto found = found_;
    stop();
    if (s->end == OverlaySearch::End::read) keep(t.key, *found);
    else if (!quiet) keep(t.key, Entry{nullptr, error});
    else ahead_not_[t.key] = s->end == OverlaySearch::End::no_room ? now_s() + kNoRoomS : INFINITY;     // (asked for later: tried
    note();                                                                                             // again, and said then)
    refresh_dist();
    if (changed && !quiet) changed();
    request();
    if (quiet && ahead_done) ahead_done();
}

bool CritPanel::kept_point(const CritPoints& p, int kind, size_t i) const {
    const double cut = persist_->value();
    if (cut > 0 && !(p.persistence[i] >= cut)) return false;        // NaN (a saddle paired with a saddle) is not kept
    if (box_->isChecked() && (kind == 0 || kind == 3) && !p.box[i]) return false;
    return !(i < p.split.size() && p.split[i]);                     // (the grid's own duplicates of a point)
}

std::vector<int64_t> CritPanel::rows(const CritResult& r, int kind) const {
    const CritPoints& p = r.kinds[size_t(kind)];
    std::vector<int64_t> out;
    for (size_t i = 0; i < p.nu.size(); i++)
        if (kept_point(p, kind, i)) out.push_back(int64_t(i));
    return out;
}

const std::array<int64_t, 4>& CritPanel::counts(const std::shared_ptr<CritResult>& r) const {
    const double cut = persist_->value();
    const bool box = box_->isChecked();
    if (counted_.res.lock() != r || counted_.cut != cut || counted_.box != box) {
        counted_ = Counted{r, cut, box, {}};
        for (int k = 0; k < 4; k++) {
            const CritPoints& p = r->kinds[size_t(k)];
            for (size_t i = 0; i < p.nu.size(); i++) counted_.n[size_t(k)] += kept_point(p, k, i);
        }
    }
    return counted_.n;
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
    voids_sigma_ = voids_sigma;
    if (g.smooth_mpc != map_sigma_ && g.smooth_mpc > 0 && map_sigma_ > 0) sigma_way_ = g.smooth_mpc > map_sigma_ ? 1 : -1;
    map_sigma_ = g.smooth_mpc;
    sigma_ = pick_sigma();
    now_ = target(out_, sigma_);
    set_unit(crit_field(g.field));
    shown_.clear();
    reach_ = std::max(3.0, 0.012 * std::max(g.n0, g.n1));
    show_rows();
    request();
    const Entry* e = entry();
    note();
    refresh_dist();
    if (!e || !e->res) return std::nullopt;
    cache_[now_.key].used = ++uses_;
    const CritResult& r = *e->res;
    CritLayer L;
    for (int k = 0; k < 4; k++) {
        if (!kind_[size_t(k)]->isChecked()) continue;
        const CritPoints& p = r.kinds[size_t(k)];
        std::vector<int64_t> rw;
        std::vector<ex::Vec3> c;
        for (int64_t i : p.within(g.axis, g.position, std::max(r.sigma, g.half), r.periodic ? r.box : 0.0))
            if (kept_point(p, k, size_t(i))) rw.push_back(i), c.push_back(p.pos[size_t(i)]);
        if (rw.empty()) continue;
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
        } else if (search_ && !ahead_ && search_for_.key == now_.key) {
            t = "Finding the critical points: " + progress_text();
        } else if (const Entry* e = entry()) {
            if (!e->res) {
                t = "No critical points: " + e->error;
            } else {
                for (int k = 0; k < 4; k++)
                    if (kind_[size_t(k)]->isChecked())
                        t += (t.empty() ? "" : ", ") + std::to_string(counts(e->res)[size_t(k)]) + " " + kKindLabel[k];
                if (!t.empty()) t += " in the box · smoothed at " + mpc_text(e->res->sigma);
            }
        }
    }
    note_->setText(qs(t));
    form_->setRowVisible(note_, !t.empty());
}

std::string CritPanel::progress_text() const {
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    const double prog = search_ ? search_->share.load() : 0, read_f = search_ ? search_->read_share.load() : -1;
    const double read_s = search_ ? search_->read_s.load() : 0;
    char b[64];
    if (prog <= 0) {
        std::snprintf(b, sizeof b, "%.0f s ", secs);
        return b + (est_ ? "of " + times::about(*est_) : "so far");
    }
    // the rate since the grid was read (a slow disk's read said nothing about the rest)
    const bool past_read = read_f > 0 && prog > read_f + 1e-6 && secs > read_s;
    const double left = past_read ? (secs - read_s) * (1.0 - prog) / (prog - read_f) : secs * (1.0 - prog) / prog;
    std::snprintf(b, sizeof b, "%.0f%%, about ", 100.0 * prog);
    return b + times::duration(std::max(1.0, left)) + " left";
}

void CritPanel::refresh_dist() {
    if (!dialog_ || !dialog_->isVisible()) {
        dist_of_.clear();
        return;
    }
    const Entry* e = entry();
    const bool any = e && e->res;
    // (each map drawn comes here: made again only of other points)
    char of[128] = "none";
    if (any)
        std::snprintf(of, sizeof of, "%p %.17g %d %d%d%d%d ", static_cast<const void*>(e->res.get()), persist_->value(), int(box_->isChecked()),
                      int(kind_[0]->isChecked()), int(kind_[1]->isChecked()), int(kind_[2]->isChecked()), int(kind_[3]->isChecked()));
    if (dist_of_ == of + (any ? now_.key : "")) return;
    dist_of_ = of + (any ? now_.key : "");
    if (!any) {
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
    d["progress"] = search_ ? search_->share.load() : 0.0;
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
