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
#include <QMouseEvent>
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

void set_tip(QWidget* w, const std::string& text) { w->setToolTip(qs(text)); }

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

GridRow grid_row(QWidget* parent, const std::function<void()>& changed, const QString& cells) {
    GridRow r{new WrapRow, new QLineEdit, nullptr, {}};
    QLineEdit* size = r.size;
    size->setValidator(new QIntValidator(8, 4096, parent));
    size->setMaximumWidth(size->fontMetrics().horizontalAdvance("00000000"));
    auto buttons = std::make_shared<std::vector<QToolButton*>>();
    auto b_sync = [buttons](const QString& text) {
        for (size_t i = 0; i < buttons->size(); i++)
            (*buttons)[i]->setChecked(text.trimmed() == QString::number(kGridPresets[i]));
    };
    for (int n : kGridPresets) {
        auto* b = new QToolButton;
        b->setText(QString::number(n));
        b->setCheckable(true);
        QObject::connect(b, &QToolButton::clicked, b, [size, n, b_sync](bool) {
            size->setText(QString::number(n));
            b_sync(size->text());
        });
        r.row->addWidget(b);
        buttons->push_back(b);
    }
    QObject::connect(size, &QLineEdit::textChanged, size, b_sync);
    if (changed) QObject::connect(size, &QLineEdit::textChanged, size, [changed](const QString&) { changed(); });
    r.presets = *buttons;
    r.label = new QLabel(cells);
    r.row->addSpacing(8);
    r.row->addWidget(size);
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
    int shown = 0;
    for (int i = 0; i < list->count(); i++) shown += !list->item(i)->isHidden();
    list->setFixedHeight(std::clamp(shown, least, most) * row + 2 * list->frameWidth() + 4);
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

std::string state_text(int64_t chunks, bool merged, int64_t of) {
    const bool part = !merged && of > chunks;
    const std::string n = std::to_string(chunks) + (part ? " of " + std::to_string(of) : "") + ((part ? of : chunks) == 1 ? " chunk" : " chunks");
    if (merged) return "merged" + (chunks ? " (+" + n + ")" : "");
    return chunks ? n : "—";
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
        if (!on) return;
        withdrawn_.clear();
        emit_all(on_changed);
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
    withdrawn_.clear();
}

void ChoiceRadios::offer(const std::string& key, bool on, const std::string& instead) {
    QRadioButton* b = button(key);
    if (!b) return;
    b->setVisible(on);
    QRadioButton* other = button(instead);
    const bool back = on && other && withdrawn_ == key && other->isChecked();
    if (on) withdrawn_.clear();
    if (!back && (on || !b->isChecked())) return;
    QSignalBlocker block(group_);
    if (!on && other) withdrawn_ = key;
    (back ? b : other ? other : radios_[0])->setChecked(true);
}

QRadioButton* ChoiceRadios::button(const std::string& key) const {
    for (size_t k = 0; k < keys_.size(); k++)
        if (keys_[k] == key) return radios_[k];
    return nullptr;
}

// ---------------------------------------------------------------- ElidedLabel
ElidedLabel::ElidedLabel(const QString& text, Qt::TextElideMode where) : where_(where) {
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    setStyleSheet("color: gray");
    set_full_text(text);
}

void ElidedLabel::set_full_text(const QString& text) {
    full_ = text;
    setToolTip("");
    elide();
}

void ElidedLabel::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    elide();
}

// the whole text is the tooltip where it is cut, unless a tooltip was set since
void ElidedLabel::elide() {
    const bool ours = toolTip().isEmpty() || toolTip() == full_;
    setText(fontMetrics().elidedText(full_, where_, std::max(width(), 1)));
    if (ours) setToolTip(text() == full_ ? QString() : full_);
}

// ---------------------------------------------------------------- Collapsible
Collapsible::Collapsible(const QString& title, const std::string& key, QSettings* settings,
                         std::function<std::string()> summary, bool start_open)
    : QGroupBox(title), key_(key), settings_(settings), summary_(std::move(summary)) {
    arrow_ = new QToolButton;
    arrow_->setAutoRaise(true);
    arrow_->setCheckable(true);
    arrow_->setText(title);
    arrow_->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    arrow_->setStyleSheet("QToolButton { border: none; }");
    summary_label_ = new ElidedLabel;
    auto* head = new QHBoxLayout;
    flush(head);
    head->addWidget(arrow_);
    head->addWidget(summary_label_, 1);
    body_ = new QGroupBox;
    form_ = new FormLayout(body_);
    auto* v = new QVBoxLayout(this);
    flush(v);
    v->setSpacing(kGap);
    v->addLayout(head);
    v->addWidget(body_);
    setContentsMargins(0, 0, 0, 0);
    arrow_->setChecked(section_open(settings_, key_, start_open));
    show_body(arrow_->isChecked());
    QObject::connect(arrow_, &QToolButton::toggled, this, [this](bool on) { toggled(on); });
}

// (beside the arrow's button: the summary lets the click through)
void Collapsible::mousePressEvent(QMouseEvent* e) {
    if (e->button() == Qt::LeftButton && e->position().y() <= arrow_->geometry().bottom()) arrow_->toggle();
}

bool section_open(QSettings* settings, const std::string& key, bool dflt) {
    if (!settings) return dflt;
    const QJsonDocument d = QJsonDocument::fromJson(settings->value(kOpenKey, "").toString().toUtf8());
    if (!d.isObject() || !d.object().contains(qs(key))) return dflt;
    const QJsonValue v = d.object().value(qs(key));
    // bool(json value): Python's truthiness of what was saved
    if (v.isBool()) return v.toBool();
    if (v.isDouble()) return v.toDouble() != 0;
    if (v.isString()) return !v.toString().isEmpty();
    if (v.isArray()) return !v.toArray().isEmpty();
    if (v.isObject()) return !v.toObject().isEmpty();
    return false;
}

void keep_section(QSettings* settings, const std::string& key, bool open) {
    if (!settings) return;
    const QJsonDocument d = QJsonDocument::fromJson(settings->value(kOpenKey, "").toString().toUtf8());
    QJsonObject state = d.isObject() ? d.object() : QJsonObject();
    state[qs(key)] = open;
    settings->setValue(kOpenKey, QString::fromUtf8(QJsonDocument(state).toJson(QJsonDocument::Compact)));
}

void Collapsible::show_body(bool on) {
    body_->setVisible(on);
    arrow_->setArrowType(on ? Qt::DownArrow : Qt::RightArrow);
    summary_label_->set_full_text(on ? QString() : qs(summary_text_));
}

void Collapsible::toggled(bool on) {
    show_body(on);
    keep_section(settings_, key_, on);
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
// (a greyed list: its coloured rows grey too)
void CheckDelegate::initStyleOption(QStyleOptionViewItem* option, const QModelIndex& index) const {
    QStyledItemDelegate::initStyleOption(option, index);
    if (option->widget && !option->widget->isEnabled())
        option->palette.setBrush(QPalette::Text, option->widget->palette().brush(QPalette::Disabled, QPalette::Text));
}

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

// ================================================================ AutoRow

static bool same_value(const boost::json::value& a, const boost::json::value& b) {      // (3 and 3.0 are the same)
    return a.is_number() && b.is_number() ? a.to_number<double>() == b.to_number<double>() : a == b;
}

AutoRow::AutoRow(int least, int most) : spin_(new QSpinBox), note_(new FormNote) {
    auto* row = new QHBoxLayout(this);
    flush(row);
    spin_->setRange(least - 1, most);
    spin_->setSpecialValueText("automatic");
    spin_->setMinimumWidth(spin_->sizeHint().width() + 8);    // (macOS draws the word against the left edge)
    QObject::connect(spin_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { emit_all(on_changed); });
    row->addWidget(spin_);
    row->addWidget(note_, 1);
}

AutoRow::AutoRow() : combo_(new QComboBox), note_(new FormNote) {
    auto* row = new QHBoxLayout(this);
    flush(row);
    combo_->addItem("automatic");
    QObject::connect(combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { emit_all(on_changed); });
    row->addWidget(combo_);
    row->addWidget(note_, 1);
}

QWidget* AutoRow::control() const { return spin_ ? static_cast<QWidget*>(spin_) : combo_; }

boost::json::value AutoRow::value() const {
    if (combo_) {
        const int i = combo_->currentIndex();
        return 0 <= i && i < int(values_.size()) ? values_[size_t(i)] : boost::json::value(nullptr);
    }
    return spin_->value() == spin_->minimum() ? boost::json::value(nullptr) : boost::json::value(int64_t(spin_->value()));
}

void AutoRow::set_value(const boost::json::value& v) {
    if (combo_) {
        const auto it = std::find_if(values_.begin(), values_.end(), [&v](const auto& own) { return same_value(own, v); });
        QSignalBlocker block(combo_);
        combo_->setCurrentIndex(it == values_.end() ? 0 : int(it - values_.begin()));
        return;
    }
    const int target = v.is_null() ? spin_->minimum() : v.is_double() ? int(v.as_double()) : int(v.to_number<int64_t>());
    if (spin_->value() == target) return;
    QSignalBlocker block(spin_);
    spin_->setValue(target);
}

void AutoRow::set_choices(const std::vector<std::pair<boost::json::value, std::string>>& choices) {
    bool same = choices.size() == values_.size();
    for (size_t i = 0; same && i < choices.size(); i++) same = same_value(values_[i], choices[i].first);
    if (same) return;
    const boost::json::value keep = value();
    {
        QSignalBlocker block(combo_);
        combo_->clear();
        values_.clear();
        for (const auto& [v, text] : choices) values_.push_back(v), combo_->addItem(qs(text));
    }
    set_value(keep);
}

void AutoRow::set_note(const QString& text) { note_->setText(text); }

}  // namespace lamina::app
