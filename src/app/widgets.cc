// The app's own small widgets (widgets.h): tests/reference/gui/app_widgets.py in Qt C++.
#include "widgets.h"

#include <algorithm>

#include <QAbstractSpinBox>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QIntValidator>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineEdit>
#include <QListWidget>
#include <QPainter>
#include <QRadioButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QTabWidget>
#include <QScrollBar>
#include <QSettings>
#include <QSpinBox>
#include <QStyle>
#include <QStyleFactory>
#include <QStyleOptionButton>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/launcher_text.h"
#include "wrap_row.h"

namespace lamina::app {

void emit_all(const Callbacks& cbs) {
    for (const auto& f : cbs)
        if (f) f();
}

QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }

QLayout* flush(QLayout* layout) {
    layout->setContentsMargins(0, 0, 0, 0);
    return layout;
}

QGroupBox* group(const QString& title) {
    auto* g = new QGroupBox(title);
    new FormLayout(g);
    return g;
}

QFormLayout* form_of(QWidget* w) { return w ? qobject_cast<QFormLayout*>(w->layout()) : nullptr; }

void set_tip(QWidget* w, const std::string& short_text, const std::string& more) {
    w->setToolTip(qs(short_text));
    if (!more.empty()) w->setWhatsThis(qs(short_text + "\n\n" + more));
}

void option_tip(QWidget* w, const std::string& key, const std::string& binary, const std::string& more) {
    w->setToolTip(qs(texts::short_tooltip(key, binary)));
    w->setWhatsThis(qs(texts::tooltip(key, binary) + more));
}

void tip_auto(QWidget* w, const std::string& text) {
    if (texts::tip_lines(text) <= 2) {
        w->setToolTip(qs(text));
    } else {
        w->setToolTip(qs(texts::shorten(text, texts::kTipWidth)));
        w->setWhatsThis(qs(text));
    }
}

FieldGrid field_grid(const std::vector<std::pair<std::string, std::string>>& names_labels, int columns,
                     const std::function<void()>& changed) {
    FieldGrid fg{new QGridLayout, {}};
    for (size_t i = 0; i < names_labels.size(); i++) {
        auto* cb = new WrapCheck(qs(names_labels[i].second));
        if (changed) QObject::connect(cb, &QCheckBox::toggled, cb, [changed](bool) { changed(); });
        fg.checks[names_labels[i].first] = cb;
        fg.grid->addWidget(cb, int(i) / columns, int(i) % columns);
    }
    for (int c = 0; c < columns; c++) fg.grid->setColumnStretch(c, 1);
    return fg;
}

QComboBox* grid_combo(QWidget* parent) {
    auto* c = new QComboBox;
    c->setEditable(true);
    c->addItems({"128", "256", "512", "1024", "2048", "4096"});
    c->setValidator(new QIntValidator(8, 4096, parent));
    return c;
}

GridRow grid_row(QWidget* parent, const std::function<void()>& changed, const QString& cells) {
    GridRow r{new WrapRow, grid_combo(parent), nullptr, {}};
    QComboBox* combo = r.combo;
    auto buttons = std::make_shared<std::vector<QToolButton*>>();
    auto b_sync = [buttons](const QString& text) {
        for (size_t i = 0; i < buttons->size(); i++)
            (*buttons)[i]->setChecked(text.trimmed() == QString::number(kGridPresets[i]));
    };
    for (int n : kGridPresets) {
        auto* b = new QToolButton;
        b->setText(QString::number(n));
        b->setCheckable(true);
        b->setToolTip(QString("A %1-cell grid per axis").arg(n));
        QObject::connect(b, &QToolButton::clicked, b, [combo, n, b_sync](bool) {
            combo->setCurrentText(QString::number(n));
            b_sync(combo->currentText());
        });
        r.row->addWidget(b);
        buttons->push_back(b);
    }
    QObject::connect(combo, &QComboBox::currentTextChanged, combo, b_sync);
    if (changed) QObject::connect(combo, &QComboBox::currentTextChanged, combo, [changed](const QString&) { changed(); });
    r.presets = *buttons;
    b_sync(combo->currentText());
    r.label = new QLabel(cells);
    r.row->addSpacing(8);
    r.row->addWidget(combo);
    r.row->join();
    r.row->addWidget(r.label);
    return r;
}

QHBoxLayout* button_row(const std::vector<QWidget*>& buttons, bool stretch, QWidget* field) {
    auto* row = new QHBoxLayout;
    for (QWidget* b : buttons) row->addWidget(b);
    if (field) row->addWidget(field, 1);
    else if (stretch) row->addStretch(1);
    return row;
}

WrapRow* wrap_row(const std::vector<QWidget*>& controls, QWidget* field) {
    auto* row = new WrapRow;
    for (QWidget* c : controls) row->addWidget(c);
    if (field) row->addWidget(field, 1);
    return row;
}

QHBoxLayout* dir_row(QLineEdit* edit, const std::function<void()>& on_browse) {
    auto* row = new QHBoxLayout;
    auto* b = new QToolButton;
    b->setText(QString::fromUtf8("…"));
    QObject::connect(b, &QToolButton::clicked, b, [on_browse](bool) {
        if (on_browse) on_browse();
    });
    row->addWidget(edit);
    row->addWidget(b);
    return row;
}

QFont mono() {
    QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    f.setPointSize(11);
    return f;
}

QLabel* note(const QString& text) {
    auto* lab = new QLabel(text);
    lab->setWordWrap(true);
    lab->setStyleSheet("color: gray");
    return lab;
}

namespace {
// A scroll area that never cuts its page at the side: at least as wide as the page's minimum (and its vertical scroll
// bar), so a splitter or a narrow window cannot clip the rightmost buttons (horizontal scrolling stays off)
class FitScroll : public QScrollArea {
public:
    QSize minimumSizeHint() const override {
        QSize s = QScrollArea::minimumSizeHint();
        if (const QWidget* w = widget())
            s.setWidth(std::max(s.width(), w->minimumSizeHint().width() + verticalScrollBar()->sizeHint().width() +
                                               2 * frameWidth()));
        return s;
    }
    bool eventFilter(QObject* o, QEvent* e) override {
        if (o == widget() && e->type() == QEvent::LayoutRequest) updateGeometry();   // the page's minimum changed
        return QScrollArea::eventFilter(o, e);
    }
};
}  // namespace

QScrollArea* scroll(QWidget* inner) {
    auto* s = new FitScroll;
    s->setWidget(inner);
    s->setWidgetResizable(true);
    s->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    return s;
}

namespace {
void pages_by_current(QWidget* owner, int count, int current, const std::function<QWidget*(int)>& page) {
    for (int i = 0; i < count; i++) {
        const auto p = i == current ? QSizePolicy::Preferred : QSizePolicy::Ignored;
        page(i)->setSizePolicy(p, p);
    }
    owner->updateGeometry();
}
}  // namespace

void size_by_current_page(QTabWidget* tabs) {
    auto apply = [tabs] { pages_by_current(tabs, tabs->count(), tabs->currentIndex(), [tabs](int i) { return tabs->widget(i); }); };
    QObject::connect(tabs, &QTabWidget::currentChanged, tabs, apply);
    apply();
}

PageStack::PageStack(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
}

void PageStack::addWidget(QWidget* page) {
    pages_.push_back(page);
    layout()->addWidget(page);
    if (current_ < 0) current_ = 0;
    page->setVisible(count() - 1 == current_);
}

void PageStack::setCurrentIndex(int i) {
    if (i < 0 || i >= count() || i == current_) return;
    pages_[size_t(current_)]->hide();
    current_ = i;
    pages_[size_t(i)]->show();
}

void fit_rows(QListWidget* list, int least, int most) {
    const int row = list->count() ? list->sizeHintForRow(0) : list->fontMetrics().height() + 4;
    list->setFixedHeight(std::clamp(list->count(), least, most) * row + 2 * list->frameWidth() + 4);
}

void fit_forms(QWidget* root) {
    for (QFormLayout* f : root->findChildren<QFormLayout*>()) {
        f->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        f->setRowWrapPolicy(QFormLayout::WrapLongRows);
    }
}

void grow_fields(QWidget* root) {
    for (QFormLayout* f : root->findChildren<QFormLayout*>()) f->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    for (QAbstractSpinBox* sb : root->findChildren<QAbstractSpinBox*>())
        sb->setSizePolicy(QSizePolicy::Fixed, sb->sizePolicy().verticalPolicy());
    for (QComboBox* cb : root->findChildren<QComboBox*>())
        if (cb->sizeAdjustPolicy() == QComboBox::AdjustToContentsOnFirstShow && cb->sizeHint().width() > kWideComboPx) {
            cb->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
            cb->setMinimumContentsLength(24);
            QEvent style(QEvent::StyleChange);   // (the size it worked out already forgotten: only this resets it)
            QApplication::sendEvent(cb, &style);
        }
    forget_sizes(root);
}

void forget_sizes(QWidget* root) {
    for (QWidget* w : root->findChildren<QWidget*>()) w->updateGeometry();
    for (QLayout* l : root->findChildren<QLayout*>()) l->invalidate();
}

QListWidget* checkable(QListWidget* view) {
    view->setItemDelegate(new CheckDelegate(view));
    return view;
}

void checkable_view(QWidget* view) {
    if (auto* v = qobject_cast<QAbstractItemView*>(view)) v->setItemDelegate(new CheckDelegate(v));
}

std::string state_text(int64_t chunks, bool merged) {
    if (merged) return "merged" + (chunks ? " (+" + std::to_string(chunks) + " chunks)" : std::string());
    return chunks ? std::to_string(chunks) + " chunks" : "—";
}

int64_t to_int(const QString& text) {
    // Python's int(text): optional spaces and sign, digits (underscores between digits)
    const QString t = text.trimmed();
    QString digits;
    int i = 0;
    if (i < t.size() && (t[i] == '+' || t[i] == '-')) digits += t[i++];
    if (i >= t.size()) return 0;
    bool last_digit = false;
    for (; i < t.size(); i++) {
        if (t[i].isDigit() && t[i].unicode() < 128) {
            digits += t[i];
            last_digit = true;
        } else if (t[i] == '_' && last_digit && i + 1 < t.size() && t[i + 1].isDigit()) {
            last_digit = false;
        } else {
            return 0;
        }
    }
    bool ok = false;
    const qlonglong v = digits.toLongLong(&ok);
    return ok ? int64_t(v) : 0;
}

// ---------------------------------------------------------------- ChoiceRadios
ChoiceRadios::ChoiceRadios(const std::vector<Choice>& choices, bool vertical) {
    QLayout* lay = vertical ? static_cast<QLayout*>(new QVBoxLayout(this)) : new WrapRow(this);
    flush(lay);
    group_ = new QButtonGroup(this);
    for (const auto& c : choices) {
        auto* b = new WrapRadio(c.text);
        if (!c.tip.isEmpty()) b->setToolTip(c.tip);
        group_->addButton(b);
        lay->addWidget(b);
        radios_.push_back(b);
        keys_.push_back(c.key);
    }
    radios_[0]->setChecked(true);
    QObject::connect(group_, &QButtonGroup::buttonToggled, this, [this](QAbstractButton*, bool on) {
        if (on) emit_all(on_changed);
    });
}

std::string ChoiceRadios::value() const {
    for (size_t i = 0; i < radios_.size(); i++)
        if (radios_[i]->isChecked()) return keys_[i];
    return keys_[0];
}

void ChoiceRadios::set_value(const std::string& key) {
    size_t i = 0;
    for (size_t k = 0; k < keys_.size(); k++)
        if (keys_[k] == key) {
            i = k;
            break;
        }
    radios_[i]->setChecked(true);
}

QRadioButton* ChoiceRadios::button(const std::string& key) const {
    for (size_t k = 0; k < keys_.size(); k++)
        if (keys_[k] == key) return radios_[k];
    return nullptr;
}

// ---------------------------------------------------------------- ElidedLabel
ElidedLabel::ElidedLabel(const QString& text) {
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    setStyleSheet("color: gray");
    set_full_text(text);
}

void ElidedLabel::set_full_text(const QString& text) {
    full_ = text;
    setToolTip(text);
    elide();
}

void ElidedLabel::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    elide();
}

void ElidedLabel::mousePressEvent(QMouseEvent* e) {
    QLabel::mousePressEvent(e);
    emit_all(on_clicked);
}

void ElidedLabel::elide() { setText(fontMetrics().elidedText(full_, Qt::ElideRight, std::max(width(), 1))); }

// ---------------------------------------------------------------- Collapsible
Collapsible::Collapsible(const QString& title, const std::string& key, QSettings* settings,
                         std::function<std::string()> summary, bool start_open)
    : QGroupBox(title), key_(key), settings_(settings), summary_(std::move(summary)) {
    arrow_ = new QToolButton;
    arrow_->setAutoRaise(true);
    arrow_->setCheckable(true);
    arrow_->setToolTip("Show or hide these options");
    summary_label_ = new ElidedLabel;
    summary_label_->on_clicked.push_back([this] { arrow_->toggle(); });
    auto* head = new QHBoxLayout;
    flush(head);
    head->addWidget(arrow_);
    head->addWidget(summary_label_, 1);
    body_ = new QWidget;
    form_ = new FormLayout(body_);
    flush(form_);
    auto* v = new QVBoxLayout(this);
    v->addLayout(head);
    v->addWidget(body_);
    arrow_->setChecked(remembered(start_open));
    show_body(arrow_->isChecked());
    QObject::connect(arrow_, &QToolButton::toggled, this, [this](bool on) { toggled(on); });
}

bool Collapsible::remembered(bool dflt) const {
    if (!settings_) return dflt;
    const QJsonDocument d = QJsonDocument::fromJson(settings_->value(kOpenKey, "").toString().toUtf8());
    if (!d.isObject() || !d.object().contains(qs(key_))) return dflt;
    const QJsonValue v = d.object().value(qs(key_));
    // bool(json value): Python's truthiness of what was saved
    if (v.isBool()) return v.toBool();
    if (v.isDouble()) return v.toDouble() != 0;
    if (v.isString()) return !v.toString().isEmpty();
    if (v.isArray()) return !v.toArray().isEmpty();
    if (v.isObject()) return !v.toObject().isEmpty();
    return false;
}

void Collapsible::show_body(bool on) {
    body_->setVisible(on);
    arrow_->setArrowType(on ? Qt::DownArrow : Qt::RightArrow);
    summary_label_->set_full_text(on ? QString() : qs(summary_text_));
}

void Collapsible::toggled(bool on) {
    show_body(on);
    if (settings_) {
        QJsonDocument d = QJsonDocument::fromJson(settings_->value(kOpenKey, "").toString().toUtf8());
        QJsonObject state = d.isObject() ? d.object() : QJsonObject();
        state[qs(key_)] = on;
        settings_->setValue(kOpenKey, QString::fromUtf8(QJsonDocument(state).toJson(QJsonDocument::Compact)));
    }
    for (const auto& f : on_opened)
        if (f) f(on);
}

bool Collapsible::is_open() const { return arrow_->isChecked(); }
void Collapsible::set_open(bool on) { arrow_->setChecked(on); }

void Collapsible::update_summary() {
    if (summary_) {
        summary_text_ = summary_();
        if (!is_open()) summary_label_->set_full_text(qs(summary_text_));
    }
}

// ---------------------------------------------------------------- FormNote
FormNote::FormNote(const QString& text) : QLabel(text) {
    setWordWrap(true);
    setStyleSheet("color: gray");
}

QSize FormNote::sizeHint() const {
    const QSize hint = QLabel::sizeHint();
    return QSize(hint.width(), width() > 1 ? heightForWidth(width()) : hint.height());
}

void FormNote::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    if (e->size().width() != width_) {
        width_ = e->size().width();
        updateGeometry();
    }
}

// ---------------------------------------------------------------- CheckDelegate
void CheckDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QStyledItemDelegate::paint(painter, option, index);
    const QVariant state = index.data(Qt::CheckStateRole);
    if (!state.isValid() || !(index.flags() & Qt::ItemIsUserCheckable)) return;
    QStyleOptionViewItem opt(option);
    initStyleOption(&opt, index);
    const QWidget* widget = option.widget;
    QStyle* style = widget ? widget->style() : QApplication::style();
    const QRect area = style->subElementRect(QStyle::SE_ItemViewItemCheckIndicator, &opt, widget);
    const int side = std::min({14, area.width(), area.height()});
    if (side <= 0) return;
    static QStyle* fusion = QStyleFactory::create("Fusion");
    QStyleOptionButton box;
    box.rect = QRect(area.x() + (area.width() - side) / 2, area.y() + (area.height() - side) / 2, side, side);
    box.palette = option.palette;
    box.state = Qt::CheckState(state.toInt()) == Qt::Checked ? QStyle::State_On : QStyle::State_Off;
    if (option.state & QStyle::State_Enabled) box.state |= QStyle::State_Enabled;
    painter->save();
    const QRect text = style->subElementRect(QStyle::SE_ItemViewItemText, &opt, widget);
    const QRect strip(option.rect.left(), option.rect.top(), std::max(text.left() - option.rect.left(), area.width()),
                      option.rect.height());
    painter->fillRect(strip, option.state & QStyle::State_Selected ? option.palette.highlight() : option.palette.base());
    if (fusion) fusion->drawPrimitive(QStyle::PE_IndicatorCheckBox, &box, painter, nullptr);
    painter->restore();
}

}  // namespace lamina::app

// ================================================================ AutoRow
namespace lamina::app {

namespace {
// Python's 'v == value and type(v) is type(value)': a number of the other kind (int against float) or a bool against
// a number is another value
bool same_value(const boost::json::value& a, const boost::json::value& b) {
    const bool ai = a.is_int64() || a.is_uint64(), bi = b.is_int64() || b.is_uint64();
    if (ai || bi) return ai && bi && a == b;
    return a.kind() == b.kind() && a == b;
}
}  // namespace

AutoRow::AutoRow(std::optional<std::pair<int, int>> number) {
    auto* row = new QHBoxLayout(this);
    flush(row);
    if (number) {
        spin_ = new QSpinBox;
        spin_->setMinimum(number->first - 1);
        spin_->setMaximum(number->second);
        spin_->setSpecialValueText("Automatic");
        spin_->setMinimumWidth(spin_->sizeHint().width() + 8);    // (macOS draws the word against the left edge)
        QObject::connect(spin_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { emit_all(on_changed); });
        row->addWidget(spin_);
    } else {
        combo_ = new QComboBox;
        combo_->setSizeAdjustPolicy(QComboBox::AdjustToContents);   // (its choices change with the job: never cut)
        combo_->addItem("Automatic");
        QObject::connect(combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
                         [this](int) { emit_all(on_changed); });
        row->addWidget(combo_);
    }
    note_ = new FormNote;
    row->addWidget(note_, 1);
}

QWidget* AutoRow::control() const { return spin_ ? static_cast<QWidget*>(spin_) : combo_; }

boost::json::value AutoRow::value() const {
    if (spin_) return spin_->value() == spin_->minimum() ? boost::json::value(nullptr) : boost::json::value(int64_t(spin_->value()));
    const int i = combo_->currentIndex();
    return 0 <= i && i < int(values_.size()) ? values_[size_t(i)] : boost::json::value(nullptr);
}

void AutoRow::set_value(const boost::json::value& v) {
    if (spin_) {
        int target = spin_->minimum();
        if (!v.is_null()) target = v.is_double() ? int(v.as_double()) : int(v.to_number<int64_t>());
        if (spin_->value() == target) return;
        QSignalBlocker block(spin_);
        spin_->setValue(target);
        return;
    }
    int i = 0;
    for (size_t k = 0; k < values_.size(); k++)
        if (same_value(values_[k], v)) {
            i = int(k);
            break;
        }
    if (combo_->currentIndex() == i) return;
    QSignalBlocker block(combo_);
    combo_->setCurrentIndex(i);
}

void AutoRow::set_choices(const std::vector<std::pair<boost::json::value, std::string>>& choices) {
    if (spin_) return;
    bool same = choices.size() == values_.size();
    for (size_t i = 0; same && i < choices.size(); i++)
        same = same_value(values_[i], choices[i].first) && ss(combo_->itemText(int(i))) == choices[i].second;
    if (same) return;
    const boost::json::value keep = value();
    {
        QSignalBlocker block(combo_);
        combo_->clear();
        values_.clear();
        for (const auto& [v, text] : choices) {
            values_.push_back(v);
            combo_->addItem(qs(text));
        }
    }
    set_value(keep);
}

void AutoRow::set_note(const QString& text) { note_->setText(text); }

}  // namespace lamina::app
