// The Plots tab: the figure sets with their options, the rows they share, and the job they make (jobs::PlotSpec).
#include <cmath>
#include <cstdlib>
#include <functional>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFont>
#include <QGroupBox>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPainter>
#include <QPointer>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStyledItemDelegate>
#include <QVBoxLayout>

#include "../analysis/jobs/jobqueue.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/runs/machine.h"
#include "../analysis/base/util.h"
#include "app_style.h"
#include "folders.h"
#include "job_tabs.h"
#include "run_panel.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace {
using jobs::detail::join;
using jobs::detail::name_of;
using machine::py_str;

const char* const kBrowse = "\x1f";      // the entry of a list of folders that opens the system's window

double number_of(const json::value& v) {
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    if (v.is_string()) return std::strtod(std::string(v.as_string()).c_str(), nullptr);
    return v.is_number() ? v.to_number<double>() : 0.0;
}
std::string text_of(const QLineEdit* e) { return ss(e->text().trimmed()); }

// a length without the zeros a fixed number of decimals would end it with
class LengthBox : public QDoubleSpinBox {
public:
    QString textFromValue(double v) const override { return QString::number(v, 'g', 6); }
};

// an output prefix: the usual grids (nothing in the box), one of those there are, or one typed in
QComboBox* prefix_box(const QString& usual, QObject* of, const std::function<void()>& changed) {
    auto* c = new QComboBox;
    c->setEditable(true);
    c->setInsertPolicy(QComboBox::NoInsert);
    c->setCompleter(nullptr);
    c->addItem(usual, QString(""));
    c->lineEdit()->setPlaceholderText(usual);
    c->clearEditText();
    QObject::connect(c, &QComboBox::activated, of, [c, changed](int i) {
        if (i == 0) c->clearEditText();
        changed();
    });
    QObject::connect(c->lineEdit(), &QLineEdit::editingFinished, of, changed);
    return c;
}
std::string prefix_of(const QComboBox* c) {
    const QString text = c->currentText().trimmed();
    return text == c->itemText(0) ? "" : ss(text);
}
void set_prefix(QComboBox* c, const std::string& prefix) {
    const QSignalBlocker quiet(c);
    c->setCurrentIndex(prefix.empty() ? 0 : c->findText(qs(prefix)));
    c->setEditText(qs(prefix));
}
void fill_prefixes(QComboBox* c, const std::vector<std::string>& there) {
    const std::string now = prefix_of(c);
    const KeepTyped typed(c, "");
    const QSignalBlocker quiet(c);
    while (c->count() > 1) c->removeItem(1);
    for (const auto& p : there) c->addItem(qs(p), qs(p));
    set_prefix(c, now);
}

constexpr int kGroupRole = Qt::UserRole + 1;      // a heading's group

// a list whose headings the keys fold too: Left and Right, and the ones that tick a set
class FoldList : public QListWidget {
public:
    std::function<void(QListWidgetItem*, std::optional<bool>)> fold;      // (open, shut or the other way)

protected:
    void keyPressEvent(QKeyEvent* e) override {
        QListWidgetItem* it = currentItem();
        const bool head = it && !it->data(kGroupRole).toString().isEmpty();
        if (const int k = e->key(); head && (k == Qt::Key_Left || k == Qt::Key_Right)) fold(it, k == Qt::Key_Right);
        else if (head && (k == Qt::Key_Space || k == Qt::Key_Return || k == Qt::Key_Enter)) fold(it, std::nullopt);
        else QListWidget::keyPressEvent(e);
    }
};

// The headings with the arrow of the app's other sections in place of the text's own ('▾ ', '▸ '), laid out as the rows with a tick
class FoldRows : public CheckDelegate {
public:
    using CheckDelegate::CheckDelegate;
    void paint(QPainter* p, const QStyleOptionViewItem& option, const QModelIndex& ix) const override {
        if (ix.data(kGroupRole).toString().isEmpty()) return CheckDelegate::paint(p, option, ix);
        QStyleOptionViewItem o = option;
        initStyleOption(&o, ix);
        const QStyle* style = o.widget ? o.widget->style() : QApplication::style();
        const QRect arrow = style->subElementRect(QStyle::SE_ItemViewItemCheckIndicator, &o, o.widget);
        const int margin = style->pixelMetric(QStyle::PM_FocusFrameHMargin, nullptr, o.widget) + 1;
        const QRect room = style->subElementRect(QStyle::SE_ItemViewItemText, &o, o.widget).adjusted(margin, 0, -margin, 0);
        const QString text = o.fontMetrics.elidedText(o.text, Qt::ElideRight, room.width());
        o.text.clear();                                          // (the row's own look: focused)
        o.features &= ~QStyleOptionViewItem::ViewItemFeatures(QStyleOptionViewItem::HasCheckIndicator);
        style->drawControl(QStyle::CE_ItemViewItem, &o, p, o.widget);
        const QColor ink = o.palette.color(QPalette::Active, QPalette::Text);
        AppStyle::chevron(p, QRectF(arrow).center(), ix.data().toString().startsWith(QString::fromUtf8("▾")) ? AppStyle::Way::down : AppStyle::Way::right, ink);
        p->save();
        p->setFont(o.font);
        p->setPen(ink);
        p->drawText(room, Qt::AlignLeft | Qt::AlignVCenter, text);
        p->restore();
    }

protected:
    void initStyleOption(QStyleOptionViewItem* o, const QModelIndex& ix) const override {
        CheckDelegate::initStyleOption(o, ix);
        if (ix.data(kGroupRole).toString().isEmpty()) return;
        o->text = o->text.mid(2);
        o->features |= QStyleOptionViewItem::HasCheckIndicator;
    }
};
}  // namespace

QWidget* JobTabs::build_plots_tab() {
    auto* col = boxes();
    auto* g = new QGroupBox("Figure sets");
    auto* v = new QVBoxLayout(g);
    auto* list = new FoldList;
    fig_list_ = list;
    fig_list_->setObjectName("figure_sets");
    fig_list_->setTextElideMode(Qt::ElideRight);
    fig_list_->setItemDelegate(new FoldRows(fig_list_));
    const auto& table = jobs::figure_table();
    std::string group;
    for (const auto& fs : table.sets) {
        if (fs.old) continue;
        if (fs.group != group) {
            auto* head = new QListWidgetItem(qs(group = fs.group));
            head->setFlags(Qt::ItemIsEnabled);
            head->setData(kGroupRole, head->text());
            QFont bold = head->font();
            bold.setBold(true);
            head->setFont(bold);
            fig_list_->addItem(head);
        }
        auto* it = new QListWidgetItem(qs(fs.title));
        it->setData(Qt::UserRole, qs(fs.key));
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(Qt::Unchecked);
        fig_list_->addItem(it);
    }
    connect(fig_list_, &QListWidget::itemChanged, this, [this](QListWidgetItem* it) {
        if (!loading_ && it->checkState() == Qt::Checked) fig_list_->setCurrentItem(it);
        changed();
    });
    list->fold = [this](QListWidgetItem* it, std::optional<bool> open) {
        if (const std::string of = ss(it->data(kGroupRole).toString()); !of.empty()) open_figure_group(of, open.value_or(!fig_open_[of]), true);
    };
    connect(fig_list_, &QListWidget::itemClicked, this, [list](QListWidgetItem* it) { list->fold(it, std::nullopt); });
    v->addWidget(fig_list_);
    col->addWidget(g);
    auto* of_set = new QGroupBox;            // (its title: the chosen set's)
    of_set->setObjectName("figure_options");
    v = new QVBoxLayout(of_set);
    flush(v);
    fig_stack_ = new PageStack;            // (the chosen set's options only: no empty room under a short page)
    for (const auto& fs : table.sets) fig_stack_->addWidget(figure_page(fs));
    connect(fig_list_, &QListWidget::currentItemChanged, fig_stack_, [this, of_set](QListWidgetItem* it) {
        const auto& sets = jobs::figure_table().sets;
        for (size_t k = 0; it && k < sets.size(); k++)
            if (it->data(Qt::UserRole).toString() == qs(sets[k].key)) fig_stack_->setCurrentIndex(int(k)), of_set->setTitle(qs(sets[k].title));
    });
    v->addWidget(fig_stack_);
    col->addWidget(of_set);

    pl_box_ = new QGroupBox("Shared options");
    auto* f = new FormLayout(pl_box_);
    pl_method_ = new QComboBox;
    for (const auto& [key, label] : std::vector<std::pair<const char*, const char*>>{
             {"auto", "PS-DTFE, else standard DTFE"}, {"ps", "PS-DTFE"}, {"dtfe", "Standard DTFE"}})
        pl_method_->addItem(label, QString(key));
    connect(pl_method_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Estimator", pl_method_);
    pl_prefix_ = prefix_box("the usual grids", this, [this] { changed(); });
    pl_prefix_->lineEdit()->setObjectName("plots_prefix");
    f->addRow("Output prefix", pl_prefix_);
    pl_smooth_row_ = new WrapRow;
    auto length = [this](const char* name, const char* zero) {
        SmoothBox s{new QLabel(name), new LengthBox, note()};
        s.box->setDecimals(4);
        s.box->setRange(0.0, 1000.0);
        s.box->setSingleStep(0.5);
        s.box->setSuffix(" Mpc");
        s.box->setSpecialValueText(zero);
        connect(s.box, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
        for (QWidget* w : std::initializer_list<QWidget*>{s.label, s.box}) pl_smooth_row_->addWidget(w), pl_smooth_row_->join();
        pl_smooth_row_->addWidget(s.cells);
        return s;
    };
    pl_smooth_maps_ = length("maps", "none");
    pl_smooth_ = length("voids", "automatic");
    f->addRow("Smoothing", pl_smooth_row_);
    auto number = [this](const char* name, QSpinBox*& box, QLabel*& lab, int least) {
        box = new QSpinBox;
        box->setRange(least, 1000000);
        connect(box, &QSpinBox::valueChanged, this, [this](int) { changed(); });
        lab = new QLabel(name);
        pl_stats_row_->addWidget(lab);
        pl_stats_row_->join();
        pl_stats_row_->addWidget(box);
    };
    pl_stats_row_ = new WrapRow;
    number("bootstrap", pl_boot_, pl_boot_label_, 1);
    number("least per bin", pl_least_, pl_least_label_, 0);
    number("seed", pl_seed_, pl_seed_label_, 0);
    pl_least_->setSpecialValueText("automatic");
    f->addRow("Statistics", pl_stats_row_);
    pl_redraw_ = new WrapCheck("Redraw all");
    connect(pl_redraw_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", pl_redraw_);
    for (const auto& [w, name] : std::vector<std::pair<QWidget*, const char*>>{{pl_method_, "plots_estimator"}, {pl_prefix_, "plots_prefix"},
             {pl_smooth_maps_.box, "plots_smoothing_maps"}, {pl_smooth_.box, "plots_smoothing"}, {pl_boot_, "plots_bootstrap"}, {pl_least_, "plots_least"}, {pl_seed_, "plots_seed"}, {pl_redraw_, "plots_redraw"}})
        w->setObjectName(name);
    col->addWidget(pl_box_);
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

QWidget* JobTabs::figure_control(const jobs::FigureSet& fs, const jobs::FigureOpt& o) {
    const auto shown = [&o](const std::string& value) { return qs(o.names.count(value) ? o.names.at(value) : value); };
    QWidget* w;
    if (o.kind == "bool" && !o.names.empty()) {
        auto* two = new ChoiceRadios({{"false", shown("false"), ""}, {"true", shown("true"), ""}});
        two->on_changed.push_back([this] { changed(); });
        w = two;
    } else if (o.kind == "bool") {
        auto* cb = new WrapCheck(qs(o.label));
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        w = cb;
    } else if (o.kind == "int") {
        auto* sb = new QSpinBox;
        if (o.limits.size() == 2) sb->setRange(int(o.limits[0]), int(o.limits[1]));
        else sb->setRange(0, 1000000);
        sb->setSpecialValueText(qs(o.zero));
        connect(sb, &QSpinBox::valueChanged, this, [this](int) { changed(); });
        w = sb;
    } else if (o.kind == "float") {
        const double lo = o.limits.size() == 3 ? o.limits[0] : 0.0, hi = o.limits.size() == 3 ? o.limits[1] : 1000.0;
        const int dec = o.limits.size() == 3 ? int(o.limits[2]) : 2;
        auto* sb = new QDoubleSpinBox;
        sb->setDecimals(dec);
        sb->setSingleStep(0.5);
        sb->setRange(lo, hi);
        sb->setSpecialValueText(qs(o.zero));
        connect(sb, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
        w = sb;
    } else if (o.kind == "choice" || o.kind == "plane" || o.kind == "snapshot" || o.kind == "simulation") {
        auto* c = new QComboBox;
        for (const auto& ch : o.choices) {
            c->addItem(shown(ch), qs(ch));
            if (o.tips.count(ch)) c->setItemData(c->count() - 1, qs(o.tips.at(ch)), Qt::ToolTipRole);
        }
        if (o.kind == "plane") {               // (a long name does not widen the page)
            c->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
            c->setMinimumContentsLength(10);
        }
        connect(c, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
        w = c;
    } else if (o.kind == "run" || o.kind == "box_set") {
        auto* c = new QComboBox;
        c->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        c->setMinimumContentsLength(10);
        connect(c, &QComboBox::currentIndexChanged, this, [this, c](int i) {
            if (c->itemData(i).toString() != kBrowse) c->setProperty("chosen", i), changed();
        });
        connect(c, &QComboBox::activated, this, [this, c, title = qs(o.label)](int i) {
            if (c->itemData(i).toString() != kBrowse) return;
            const QString now = c->itemData(c->property("chosen").toInt()).toString();
            const QString d = QFileDialog::getExistingDirectory(this, title, now.isEmpty() ? qs(jobs::detail::expanded(data_root_text())) : now);
            c->setCurrentIndex(c->property("chosen").toInt());
            if (d.isEmpty()) return;
            if (c->findData(d) < 0) c->insertItem(c->count() - 1, qs(name_of(ss(d))), d);
            c->setCurrentIndex(c->findData(d));
        });
        w = c;
    } else if (o.kind == "multi" || o.kind == "sims" || o.kind == "snapshots") {
        auto* lw = new QListWidget;
        for (const auto& ch : o.choices) {
            auto* it = new QListWidgetItem(shown(ch));
            it->setData(Qt::UserRole, qs(ch));
            it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
            it->setCheckState(Qt::Unchecked);
            lw->addItem(it);
        }
        fit_rows(lw, 1, 12);
        connect(lw, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
        checkable(lw);
        w = lw;
    } else if (o.outputs) {
        w = prefix_box(qs(o.help), this, [this] { changed(); });
    } else {
        auto* e = new QLineEdit;
        connect(e, &QLineEdit::editingFinished, this, [this] { changed(); });
        w = e;
    }
    w->setObjectName(qs(fs.key + "_" + o.key));
    return w;
}

QWidget* JobTabs::figure_page(const jobs::FigureSet& fs) {
    auto* page = new QWidget;
    auto* f = new FormLayout(page);
    auto* about = new QLabel(qs(fs.about));
    about->setWordWrap(true);
    f->addRow(about);
    fig_abouts_.emplace_back(about, &fs);
    Collapsible* more = nullptr;
    if (std::any_of(fs.opts.begin(), fs.opts.end(), [](const jobs::FigureOpt& o) { return o.more && !o.old; })) {
        more = new Collapsible("More", "plots." + fs.key + ".more", remember ? settings_ : nullptr, [this, key = fs.key] { return figure_summary(key); });
        fig_more_.push_back(more);
    }
    std::vector<std::tuple<QFormLayout*, std::string, WrapRow*>> rows;
    std::set<std::string> above;
    for (const auto& o : fs.opts) {
        if (o.old) continue;
        above.insert(o.key);
        QFormLayout* in = o.more ? more->form() : f;
        QWidget* w = figure_control(fs, o);
        // a box on a line of its own that starts empty says it itself
        const bool starts_empty = o.dflt.is_string() && o.dflt.as_string().empty();
        auto* edit = qobject_cast<QLineEdit*>(w);
        if (edit && o.row.empty() && starts_empty) edit->setPlaceholderText(qs(o.help));
        else if (const auto at = o.help.find("lank: "); edit && starts_empty && at != std::string::npos) edit->setPlaceholderText(qs(o.help.substr(at + 6))), w->setToolTip(qs(o.help));
        else if (o.kind != "simulation" && o.kind != "run" && o.kind != "box_set" && !o.outputs) w->setToolTip(qs(o.help));    // (theirs: the first entry)
        OptWidget ow{fs.key, o, w, in, w, nullptr, {w}};
        ow.tip = w->toolTip();
        for (const auto& [key, value] : o.when)
            if (key.find('|') == std::string::npos && !above.count(key)) {
                ow.hides = false;
                for (const auto& other : fs.opts)
                    if (other.key == key) ow.why = "Not with " + qs(other.label);
            }
        if (o.row.empty()) {
            if (o.kind == "bool" && o.names.empty()) in->addRow("", w);
            else if (auto* list = qobject_cast<QListWidget*>(w); list && o.kind == "multi" && o.choices.size() > 3) {
                auto* both = new QWidget;
                auto* v = new QVBoxLayout(both);
                flush(v);
                v->addWidget(list);
                std::vector<QWidget*> buttons;
                for (const Qt::CheckState to : {Qt::Checked, Qt::Unchecked}) {
                    buttons.push_back(new QPushButton(to == Qt::Checked ? "All" : "None"));
                    buttons.back()->setObjectName(w->objectName() + (to == Qt::Checked ? "_all" : "_none"));
                    connect(static_cast<QPushButton*>(buttons.back()), &QPushButton::clicked, this, [this, list, to] {
                        const bool was = std::exchange(loading_, true);
                        for (int i = 0; i < list->count(); i++) list->item(i)->setCheckState(to);
                        loading_ = was;
                        changed();
                    });
                }
                v->addLayout(wrap_row(buttons));
                in->addRow(qs(o.label), both);
                ow.field = both;
            }
            else if (o.kind == "file") {
                QHBoxLayout* line = dir_row(edit, [this, edit, title = qs(o.label)] { browse_file(edit, title); });
                in->addRow(qs(o.label), line);
                ow.field = nullptr, ow.line = line;
            } else in->addRow(qs(o.label), w);
            opt_widgets_.push_back(ow);
            continue;
        }
        WrapRow* line = nullptr;
        for (auto& [form, title, l] : rows)
            if (form == in && title == o.row) line = l;
        if (!line) {
            line = new WrapRow;
            rows.emplace_back(in, o.row, line);
            in->addRow(new QLabel(qs(o.row)), line);
        }
        if (o.kind != "bool" && !o.label.empty()) {
            auto* lab = new QLabel(qs(o.label));
            lab->setToolTip(qs(o.help));
            line->addWidget(lab);
            line->join();
            ow.parts.push_back(lab);
        }
        if (o.kind == "text") {                // (as wide as what it starts with)
            const int need = w->fontMetrics().horizontalAdvance(qs(py_str(o.dflt))) + 18;
            w->setMinimumWidth(std::clamp(need, 60, 240));
            w->setMaximumWidth(std::max(need, 90));
        }
        line->addWidget(w, o.kind == "text" ? 1 : 0);
        ow.field = nullptr, ow.line = line;
        opt_widgets_.push_back(ow);
    }
    if (more) f->addRow(more);
    return page;
}

// what is set under More otherwise than usual
std::string JobTabs::figure_summary(const std::string& set_key) const {
    std::string out;
    for (const auto& ow : opt_widgets_) {
        if (ow.set_key != set_key || !ow.opt.more || !plots.holds(set_key, ow.opt.when)) continue;
        const json::value v = plots.opt(set_key, ow.opt.key);
        if (py_str(v) == py_str(ow.opt.dflt) || (v.is_number() && number_of(v) == number_of(ow.opt.dflt))) continue;
        const std::string name = ow.opt.label.empty() ? ow.opt.row : ow.opt.label;
        const std::string value = v.is_bool() ? (v.as_bool() ? "" : " off")
                                  : v.is_number() && number_of(v) == 0 && !ow.opt.zero.empty() ? " " + ow.opt.zero : " " + (ow.opt.names.count(py_str(v)) ? ow.opt.names.at(py_str(v)) : py_str(v));
        out += (out.empty() ? "" : " · ") + name + value;
    }
    return out;
}

void JobTabs::set_opt(const jobs::FigureOpt& o, QWidget* w, const json::value& v) {
    if (auto* two = dynamic_cast<ChoiceRadios*>(w)) two->set_value(jobs::detail::truthy(v) ? "true" : "false");
    else if (o.outputs) set_prefix(static_cast<QComboBox*>(w), py_str(v));
    else if (o.kind == "bool") qobject_cast<QCheckBox*>(w)->setChecked(jobs::detail::truthy(v));
    else if (o.kind == "int") qobject_cast<QSpinBox*>(w)->setValue(int(std::trunc(number_of(v))));
    else if (o.kind == "float") qobject_cast<QDoubleSpinBox*>(w)->setValue(number_of(v));
    else if (o.kind == "choice") {
        auto* c = qobject_cast<QComboBox*>(w);
        const QString value = qs(py_str(v));
        if (const int i = c->findData(value) >= 0 ? c->findData(value) : c->findText(value); i >= 0) c->setCurrentIndex(i);
    } else if (o.kind == "plane") {
        auto* c = qobject_cast<QComboBox*>(w);
        c->setCurrentIndex(std::max(c->findData(qs(py_str(v))), 0));
    } else if (o.kind == "snapshot") {
        auto* c = qobject_cast<QComboBox*>(w);
        const qlonglong n = qlonglong(number_of(v));
        int i = c->findData(n);
        if (i < 0 && (c->count() == 0 || v != o.dflt)) c->addItem(qs(jobs::detail::snap3(n)), n), i = c->count() - 1;      // (not on disk)
        c->setCurrentIndex(i >= 0 ? i : usual_snapshot(c, o));
    } else if (o.kind == "simulation" || o.kind == "run" || o.kind == "box_set") {
        auto* c = qobject_cast<QComboBox*>(w);
        const QString value = qs(py_str(v)).trimmed();
        if (c->findData(value) < 0) c->insertItem(std::max(o.kind == "simulation" ? c->count() : c->count() - 1, 0), qs(name_of(ss(value))), value);
        c->setCurrentIndex(c->findData(value));
    } else if (o.kind == "multi" || o.kind == "sims" || o.kind == "snapshots") {
        auto* lw = qobject_cast<QListWidget*>(w);
        std::set<QString> want;
        for (const std::string& p : jobs::words(py_str(v))) want.insert(qs(p));
        const bool all = o.kind == "multi" && want.empty();
        bool any = false;
        for (int i = 0; i < lw->count(); i++) {
            const bool on = all || want.erase(lw->item(i)->data(Qt::UserRole).toString()) + want.erase(lw->item(i)->text()) > 0;
            lw->item(i)->setCheckState(on ? Qt::Checked : Qt::Unchecked);
            any = any || on;
        }
        if (o.kind != "multi") {                 // the usual ones that are here, else the chosen simulation; others stay, to be named
            const bool usual = py_str(v) == py_str(o.dflt);
            if (!usual || o.kind == "snapshots")
                for (const QString& name : want) {
                    auto* it = new QListWidgetItem(name);
                    it->setData(Qt::UserRole, name);
                    it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
                    it->setCheckState(Qt::Checked);
                    lw->addItem(it);
                }
            else if (!any)
                for (int i = 0; i < lw->count(); i++)
                    if (lw->item(i)->text() == sim_combo_->currentText()) lw->item(i)->setCheckState(Qt::Checked);
            fit_rows(lw, 1, 8);
        }
    } else {
        qobject_cast<QLineEdit*>(w)->setText(qs(py_str(v)));
    }
}

json::value JobTabs::get_opt(const jobs::FigureOpt& o, QWidget* w) const {
    if (const auto* two = dynamic_cast<const ChoiceRadios*>(w)) return two->value() == "true";
    if (o.outputs) return json::value(prefix_of(static_cast<const QComboBox*>(w)));
    if (o.kind == "bool") return qobject_cast<QCheckBox*>(w)->isChecked();
    if (o.kind == "int") return int64_t(qobject_cast<QSpinBox*>(w)->value());
    if (o.kind == "float") return qobject_cast<QDoubleSpinBox*>(w)->value();
    if (o.kind == "snapshot") {
        const auto* c = qobject_cast<QComboBox*>(w);
        return c->count() ? json::value(int64_t(c->currentData().toLongLong())) : o.dflt;
    }
    if (auto* c = qobject_cast<QComboBox*>(w)) {
        const QString v = c->currentData().toString();
        return json::value(ss(v == kBrowse ? c->itemData(c->property("chosen").toInt()).toString() : v));
    }
    if (o.kind == "multi" || o.kind == "sims" || o.kind == "snapshots") {
        auto* lw = qobject_cast<QListWidget*>(w);
        std::string out;
        int ticked = 0;
        for (int i = 0; i < lw->count(); i++)
            if (lw->item(i)->checkState() == Qt::Checked)
                ticked++, out += (out.empty() ? "" : o.kind == "multi" ? "," : " ") + ss(lw->item(i)->data(Qt::UserRole).toString());
        if (o.kind == "multi" && !ticked) return json::value(jobs::kNoneTicked);
        if (o.kind == "multi" && ticked == lw->count() && o.dflt == "") return o.dflt;
        return lw->count() || o.kind != "sims" ? json::value(out) : o.dflt;
    }
    return json::value(text_of(qobject_cast<QLineEdit*>(w)));
}

void JobTabs::show_figure_set(const std::string& key) {
    if (const jobs::FigureSet* fs = jobs::figure_table().find(key); fs && !fig_open_[fs->group]) open_figure_group(fs->group, true, false);
    choose_figure_set(key);
}

void JobTabs::choose_figure_set(const std::string& key) {
    for (int i = 0; i < fig_list_->count(); i++)
        if (fig_list_->item(i)->data(Qt::UserRole).toString() == qs(key)) fig_list_->setCurrentRow(i);
}

void JobTabs::open_figure_group(const std::string& group, bool open, bool keep) {
    fig_open_[group] = open;
    if (keep) keep_section(remember ? settings_ : nullptr, "plots.sets." + group, open);
    fold_figure_sets();
}

// the headings, each with an arrow (a folded one: how many of its sets are ticked), and the rows of the open ones
void JobTabs::fold_figure_sets() {
    const QSignalBlocker quiet(fig_list_);
    QListWidgetItem* head = nullptr;
    bool open = true;
    int ticked = 0;
    for (int i = 0; i <= fig_list_->count(); i++) {
        QListWidgetItem* it = fig_list_->item(i);
        if (const QString of = it ? it->data(kGroupRole).toString() : QString(); !it || !of.isEmpty()) {
            if (head) {
                const QString name = head->data(kGroupRole).toString();
                head->setText((open ? "▾ " : "▸ ") + name + (open || !ticked ? QString() : QString("   %1 ticked").arg(ticked)));
            }
            head = it, ticked = 0, open = fig_open_[ss(of)];
            continue;
        }
        ticked += it->checkState() == Qt::Checked;
        it->setHidden(!open);
    }
    fit_rows(fig_list_, 3, 40);              // (every set at once: no list scrolling inside the page)
}

// the snapshot of the list nearest in redshift to the one that is usual in TNG
int JobTabs::usual_snapshot(const QComboBox* c, const jobs::FigureOpt& o) const {
    const int64_t want = int64_t(number_of(o.dflt));
    double z = 0;
    for (const auto& [n, at] : jobs::snapshot_ladder())
        if (n == want) z = at;
    int best = c->count() - 1;
    double off = 1e9;
    for (int i = 0; i < c->count(); i++) {
        const QVariant at = c->itemData(i, Qt::UserRole + 1);
        if (at.isValid() && std::abs(at.toDouble() - z) < off) off = std::abs(at.toDouble() - z), best = i;
    }
    return best;
}

namespace {
// as much of the job as says which of the simulation's output it draws
jobs::PlotSpec output_of(const jobs::PlotSpec& p) {
    jobs::PlotSpec out;
    out.data_root = p.data_root, out.sim = p.sim, out.snapshots = p.snapshots, out.method = p.method, out.prefix = p.prefix;
    return out;
}
std::string output_words(const jobs::PlotSpec& p) { return p.data_root + "\x1f" + p.sim + "\x1f" + p.method + "\x1f" + p.prefix; }
}  // namespace

// of the ticked snapshots; until they are known those of the snapshots ticked before
lists::Cells JobTabs::plot_cells() {
    const std::string of = output_words(plots);
    std::string question = "cells\x1f" + of;
    for (const auto n : plots.snapshots) question += " " + std::to_string(n);
    disk_.begin("cells");
    const auto known = disk_.of<lists::Cells>("cells", question, [p = output_of(plots)] { return lists::cells(p); });
    if (known) cells_ = *known;
    else if (of != cells_of_) cells_ = {};
    cells_of_ = of;
    return cells_;
}

void JobTabs::load_plots() {
    const lists::Cells grids = plot_cells();
    plots.renew(grids.cell, grids.cell_512);
    for (int i = 0; i < fig_list_->count(); i++) {
        QListWidgetItem* it = fig_list_->item(i);
        if (const std::string key = ss(it->data(Qt::UserRole).toString()); !key.empty())
            it->setCheckState(jobs::detail::contains(plots.sets, key) ? Qt::Checked : Qt::Unchecked);
    }
    if (const auto& all = jobs::figure_table().sets; !all.empty()) {
        const std::string first = plots.sets.empty() ? all.front().key : plots.sets.front();
        std::set<std::string> in_use;
        for (const auto& fs : all)
            if (fs.key == first || jobs::detail::contains(plots.sets, fs.key)) in_use.insert(fs.group);
        for (const auto& fs : all) fig_open_[fs.group] = section_open(remember ? settings_ : nullptr, "plots.sets." + fs.group, in_use.count(fs.group) > 0);
        choose_figure_set(first);
        fold_figure_sets();
    }
    pl_method_->setCurrentIndex(std::max(pl_method_->findData(qs(plots.method)), 0));
    set_prefix(pl_prefix_, plots.prefix);
    pl_smooth_maps_.box->setValue(plots.smooth_maps_mpc);
    pl_smooth_.box->setValue(plots.smooth_mpc);
    pl_boot_->setValue(plots.n_boot > 0 ? int(plots.n_boot) : 200);
    pl_least_->setValue(int(plots.min_count));
    pl_seed_->setValue(int(plots.seed));
    pl_redraw_->setChecked(plots.redraw);
    for (auto& ow : opt_widgets_)
        if (!ow.waits) set_opt(ow.opt, ow.w, plots.opt(ow.set_key, ow.opt.key));
}

void JobTabs::read_plots() {
    plots.sets.clear();
    for (int i = 0; i < fig_list_->count(); i++)
        if (const QListWidgetItem* it = fig_list_->item(i); !it->data(Qt::UserRole).toString().isEmpty() && it->checkState() == Qt::Checked)
            plots.sets.push_back(ss(it->data(Qt::UserRole).toString()));
    plots.method = pl_method_->currentData().toString().isEmpty() ? "auto" : ss(pl_method_->currentData().toString());
    plots.prefix = prefix_of(pl_prefix_);
    plots.smooth_maps_mpc = pl_smooth_maps_.box->value();
    plots.smooth_mpc = pl_smooth_.box->value();
    plots.n_boot = pl_boot_->value();
    plots.min_count = pl_least_->value();
    plots.seed = pl_seed_->value();
    plots.redraw = pl_redraw_->isChecked();
    json::object opts;
    for (const auto& ow : opt_widgets_) {
        json::value& grp = opts[ow.set_key];
        if (!grp.is_object()) grp = json::object();
        grp.as_object()[ow.opt.key] = ow.waits ? plots.opt(ow.set_key, ow.opt.key) : get_opt(ow.opt, ow.w);
    }
    if (json::value* v = opts.if_contains("panels"))                      // (only the panel whose tick is grey)
        if (json::object& p = v->as_object(); p["panels"] == "sheet" && p["image"] == false) p["panels"] = jobs::kNoneTicked;
    plots.options = opts;
    if (plots.smooth > 0) {                 // an older job's cells, until the size of one is known or a length is given
        const lists::Cells grids = plot_cells();
        plots.renew(grids.cell, grids.cell_512);
        const QSignalBlocker quiet(pl_smooth_.box), too(pl_smooth_maps_.box);
        pl_smooth_.box->setValue(plots.smooth_mpc);
        pl_smooth_maps_.box->setValue(plots.smooth_maps_mpc);
    }
}

namespace {
std::string choices_of(const std::string& sim, const std::string& root) { return "choices\x1f" + sim + "\x1f" + root; }
}  // namespace

// the lists of what the chosen simulation and the data folder have; an option whose list is not known yet waits for it
void JobTabs::fill_plot_choices() {
    const std::string root = data_root_text();
    disk_.begin("choices");
    const auto there = disk_.of<lists::PlotChoices>("choices", choices_of(sim, root), [sim = sim, root] { return lists::plot_choices(sim, root); });
    const auto folders_of = [&](bool box_sets) {
        return disk_.of<std::vector<std::string>>("choices", (box_sets ? "box sets\x1f" : "runs\x1f") + root, [root, box_sets] { return lists::run_folders(root, box_sets); });
    };
    std::vector<std::string> sims = sims_ ? sims_->names : std::vector<std::string>{};
    std::sort(sims.begin(), sims.end(), sim_less);
    if (there) fill_prefixes(pl_prefix_, there->prefixes);
    std::optional<std::optional<std::vector<std::string>>> run_dirs, set_dirs;
    const bool moved = !choices_root_.empty() && choices_root_ != root && !sims.empty();      // another data folder: its own simulations
    if (!root.empty() && sims_) choices_root_ = root;
    auto none_here = [&](const std::vector<std::string>& names) {
        return std::none_of(names.begin(), names.end(), [&](const std::string& s) { return jobs::detail::contains(sims, s); });
    };
    const std::vector<jobs::SnapInfo> none;
    for (auto& ow : opt_widgets_) {
        const std::string& kind = ow.opt.kind;
        auto& dirs = kind == "run" ? run_dirs : set_dirs;
        if ((kind == "run" || kind == "box_set") && !dirs) dirs = folders_of(kind == "box_set");
        ow.waits = kind == "plane" || kind == "snapshot" ? !there : kind == "simulation" || kind == "sims" ? !sims_ : kind == "run" || kind == "box_set" ? !*dirs : false;
        if (ow.waits) continue;
        const std::vector<jobs::SnapInfo>& snaps = there ? there->snaps : none;
        json::value now = plots.opt(ow.set_key, ow.opt.key);
        if ((kind == "snapshot" && !snaps.empty() && now != 0 && std::none_of(snaps.begin(), snaps.end(), [&](const auto& s) { return double(s.n) == number_of(now); })) ||
            (moved && (kind == "simulation" || kind == "sims") && none_here(jobs::words(py_str(now)))))
            now = ow.opt.dflt;
        const QSignalBlocker quiet(ow.w);
        auto* c = qobject_cast<QComboBox*>(ow.w);
        if (kind == "plane") {
            c->clear();
            c->addItem(ow.set_key == "pointeval" ? "the first that fits" : "choose a slice", QString(""));
            for (const auto& sl : there->slices) {
                c->addItem(qs(sl.text), qs(sl.sidecar));
                c->setItemData(c->count() - 1, sl.planes, Qt::UserRole + 1);
            }
        } else if (kind == "snapshot") {
            c->clear();
            if (ow.opt.dflt == 0 && !snaps.empty()) c->addItem(qs(ow.opt.help), qlonglong(0));
            for (const auto& s : snaps) {
                c->addItem(qs(jobs::detail::snap3(s.n) + (s.z ? jobs::detail::fmt("   z = %.2f", *s.z) : "")), qlonglong(s.n));
                if (s.z) c->setItemData(c->count() - 1, *s.z, Qt::UserRole + 1);
            }
        } else if (kind == "simulation") {
            c->clear();
            c->addItem(qs(ow.opt.help), QString(""));
            for (const auto& s : sims) c->addItem(qs(s), qs(s));
        } else if (kind == "run" || kind == "box_set") {
            c->clear();
            c->addItem(qs(ow.opt.help), QString(""));
            for (const auto& d : **dirs) c->addItem(qs(name_of(d)), qs(d));
            c->addItem("Other folder…", QString(kBrowse));
        } else if (kind == "sims") {
            auto* lw = qobject_cast<QListWidget*>(ow.w);
            lw->clear();
            for (const auto& s : sims) {
                auto* it = new QListWidgetItem(qs(s));
                it->setData(Qt::UserRole, qs(s));
                it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
                it->setCheckState(Qt::Unchecked);
                lw->addItem(it);
            }
        } else {
            continue;
        }
        set_opt(ow.opt, ow.w, now);
        if (c) c->setProperty("chosen", c->currentIndex());
    }
    other_sim_ = "\x1f";
}

// the snapshots and output prefixes of a set's second simulation ("other")
void JobTabs::fill_other_snaps() {
    disk_.begin("other");
    for (auto& ow : opt_widgets_) {
        if (ow.opt.kind != "snapshots" && !ow.opt.outputs) continue;
        const std::string other = py_str(plots.opt(ow.set_key, "other")), sim = other.empty() ? plots.sim : other;
        const std::string of = choices_of(sim, plots.data_root);
        const auto there = disk_.of<lists::PlotChoices>("other", of, [sim, root = plots.data_root] { return lists::plot_choices(sim, root); });
        if (!there || of == other_sim_) return;
        if (ow.opt.outputs) {
            fill_prefixes(static_cast<QComboBox*>(ow.w), there->prefixes);
            continue;
        }
        auto* lw = qobject_cast<QListWidget*>(ow.w);
        const QSignalBlocker quiet(lw);
        json::value now = plots.opt(ow.set_key, ow.opt.key);
        std::string kept;
        lw->clear();
        for (const auto& s : there->snaps) {
            auto* it = new QListWidgetItem(qs(jobs::detail::snap3(s.n) + (s.z ? jobs::detail::fmt("   z = %.2f", *s.z) : "")));
            it->setData(Qt::UserRole, qs(std::to_string(s.n)));
            it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
            it->setCheckState(Qt::Unchecked);
            lw->addItem(it);
            for (const auto& w : jobs::words(py_str(now)))
                if (std::atoll(w.c_str()) == s.n) kept += (kept.empty() ? "" : " ") + std::to_string(s.n);
        }
        if (other_sim_ != "\x1f" && lw->count()) now = kept;        // (another simulation: what it has of them)
        set_opt(ow.opt, lw, now);
        if (plots.options.is_object())
            if (json::value* g = plots.options.as_object().if_contains(ow.set_key); g && g->is_object()) g->as_object()[ow.opt.key] = get_opt(ow.opt, lw);
        other_sim_ = of;
    }
}

std::vector<jobs::Coming> JobTabs::coming() const {
    std::vector<jobs::Coming> out;
    if (!panel_) return out;
    const auto add = [&out](const std::string& kind, const json::value& of) {
        for (auto& c : jobqueue::will_make(kind, of)) out.push_back(std::move(c));
    };
    if (panel_->running()) add(panel_->last_job().kind, panel_->last_job().spec);
    for (const auto& j : panel_->queue())
        if (j->state == "waiting") add(j->kind, j->spec);
    return out;
}

// what the tab's own rows say of the job as it is now, and which of them it takes
void JobTabs::sync_plots() {
    plots.coming = tabs_->currentIndex() == PLOTS ? coming() : std::vector<jobs::Coming>{};
    for (const auto& [about, fs] : fig_abouts_) {
        about->setText(qs(plots.about(*fs)));
        if (fs->output.front() != '(') about->setToolTip(qs("→  " + join(plots.figures_folder(), fs->output)));       // ('(no figures)')
    }
    fill_other_snaps();
    // the options without an effect: gone, or grey above what rules them out
    std::map<QLayout*, bool> lines;
    for (auto& ow : opt_widgets_) {
        const bool on = plots.holds(ow.set_key, ow.opt.when);
        if (const auto* c = qobject_cast<const QComboBox*>(ow.w); c && !ow.opt.tips.empty()) {      // (the chosen entry's)
            const QString tip = c->currentData(Qt::ToolTipRole).toString();
            ow.w->setToolTip(tip.isEmpty() ? ow.tip : tip);
        }
        if (!ow.hides) {
            (ow.field ? ow.field : ow.w)->setEnabled(on);
            if (ow.opt.kind != "file") ow.w->setToolTip(on ? ow.tip : ow.why);
        }
        if (!ow.hides) continue;
        if (ow.line) lines[ow.line] = lines[ow.line] || on;
        if (on == ow.shown) continue;
        ow.shown = on;
        if (ow.field) ow.form->setRowVisible(ow.field, on);
        if (ow.field != ow.w)
            for (QWidget* p : ow.parts) p->setVisible(on);
    }
    for (auto& ow : opt_widgets_)
        if (ow.line && lines.count(ow.line)) {
            if (ow.form->isRowVisible(ow.line) != lines[ow.line]) ow.form->setRowVisible(ow.line, lines[ow.line]);
            lines.erase(ow.line);
        }
    for (auto& ow : opt_widgets_)            // a slice of one plane has nothing to average over
        if (ow.opt.key == "project") {
            const QComboBox* plane = nullptr;
            for (const auto& other : opt_widgets_)
                if (other.set_key == ow.set_key && other.opt.kind == "plane") plane = qobject_cast<QComboBox*>(other.w);
            const bool one = plane && plane->currentData(Qt::UserRole + 1).toInt() == 1;
            ow.w->setEnabled(!one);
            ow.w->setToolTip(one ? "The slice has one plane" : ow.tip);
        }
    if (const auto* image = findChild<QCheckBox*>("panels_image"))       // the dark-on-white map: a PNG per panel only
        if (auto* list = findChild<QListWidget*>("panels_panels")) {
            const QSignalBlocker quiet(list);
            for (int i = 0; i < list->count(); i++)
                if (QListWidgetItem* it = list->item(i); it->data(Qt::UserRole) == "sheet") it->setFlags(it->flags().setFlag(Qt::ItemIsEnabled, image->isChecked()));
        }
    if (tabs_->currentIndex() == PLOTS) plot_cells();
    if (auto* list = findChild<QListWidget*>("fields_maps")) {           // the fields these grids hold
        const QSignalBlocker quiet(list);
        const bool any = cells_.fields.empty() || plots.grids_coming();
        for (int i = 0; i < list->count(); i++) {
            QListWidgetItem* it = list->item(i);
            const bool there = any || cells_.fields.count(ss(it->data(Qt::UserRole).toString())) > 0;
            it->setFlags(it->flags().setFlag(Qt::ItemIsEnabled, there));
            it->setToolTip(there ? list->toolTip() : "Not in these grids");
        }
    }
    for (Collapsible* m : fig_more_) m->update_summary();
    // the shared rows: those a ticked set uses
    auto* f = qobject_cast<QFormLayout*>(pl_box_->layout());
    auto row = [&](auto* field, bool on) {
        if (f->isRowVisible(field) != on) f->setRowVisible(field, on);
    };
    row(pl_method_, plots.uses("estimator"));
    row(pl_prefix_, plots.uses("prefix"));
    const bool of_maps = plots.smooths(true), of_voids = plots.smooths(false);
    row(pl_smooth_row_, of_maps || of_voids);
    const double cell = (of_maps && plots.smooth_maps_mpc > 0) || (of_voids && plots.smooth_mpc > 0) ? plot_cells().cell : 0;
    for (const auto& [s, on, mpc] : {std::tuple{&pl_smooth_maps_, of_maps, plots.smooth_maps_mpc}, std::tuple{&pl_smooth_, of_voids, plots.smooth_mpc}}) {
        for (QWidget* w : std::initializer_list<QWidget*>{s->label, s->box, s->cells}) w->setVisible(on);
        s->cells->setText(plots.smooth > 0      ? qs("= " + jobs::g_text(plots.smooth) + " cells")
                          : cell > 0 && mpc > 0 ? qs(jobs::detail::fmt("= %.3g cells", mpc / cell))
                                                : QString());
    }
    std::string tip = "Automatic: 10 cells of a 512³ grid";
    if (const auto* boxes = jobs::figure_table().find("crossbox"); boxes && jobs::detail::contains(plots.sets, boxes->key))
        for (const auto& o : boxes->opts)
            if (o.key == "smooth_mpc") tip += ", " + jobs::g_text(number_of(o.dflt)) + " Mpc for several simulations";
    pl_smooth_.box->setToolTip(qs(tip));
    const bool boot = plots.uses("bootstrap"), least = plots.uses("least"), seed = plots.uses("seed");
    row(pl_stats_row_, boot || least || seed);
    for (QWidget* w : std::initializer_list<QWidget*>{pl_least_, pl_least_label_}) w->setVisible(least);
    for (QWidget* w : std::initializer_list<QWidget*>{pl_seed_, pl_seed_label_}) w->setVisible(seed);
    row(pl_redraw_, plots.uses("redraw"));
    pl_box_->setVisible(plots.uses("estimator") || plots.uses("prefix") || plots.uses("smoothing") || boot || least || seed || plots.uses("redraw"));
    // the sets this simulation has no data for yet: grey, with what is missing
    disk_.begin("figures");
    std::optional<std::set<std::string>> on_disk;
    if (tabs_->currentIndex() == PLOTS)
        on_disk = disk_.of<std::set<std::string>>("figures", "figures\x1f" + output_words(plots), [p = output_of(plots)] { return p.on_disk(); });
    const QSignalBlocker quiet(fig_list_);
    for (int i = 0; i < fig_list_->count(); i++) {
        QListWidgetItem* it = fig_list_->item(i);
        const jobs::FigureSet* fs = jobs::figure_table().find(ss(it->data(Qt::UserRole).toString()));
        if (!fs) continue;
        const std::string why = plots.sim.empty() || !on_disk ? "" : plots.cannot(*fs, *on_disk);
        it->setText(qs(fs->title + (why.empty() ? "" : "   (" + why + ")")));
        it->setData(Qt::ForegroundRole, why.empty() ? QVariant() : QVariant(QColor("gray")));
    }
    fold_figure_sets();
}

}  // namespace lamina::app
