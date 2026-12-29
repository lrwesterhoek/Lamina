// The app's own small widgets (widgets.h).
#include "widgets.h"

#include <algorithm>

#include <QAbstractSpinBox>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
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
#include <QPushButton>
#include <QRadioButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QTabWidget>
#include <QScrollBar>
#include <QSettings>
#include <QSpinBox>
#include <QStyle>
#include <QStyleOptionButton>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "app_style.h"
#include "wrap_row.h"

namespace lamina::app {

void emit_all(const Callbacks& cbs) {
    for (const auto& f : cbs)
        if (f) f();
}

namespace {
// (away: left without either, where that is another answer than 'no')
std::optional<bool> asked(QWidget* owner, const QString& title, const QString& text, const QString& yes, Return presses, const QString& no, bool away) {
    QDialog window(owner);
    window.setWindowTitle(title);
    window.setAccessibleDescription(text);
    auto* col = new QVBoxLayout(&window);
    col->setSizeConstraint(QLayout::SetFixedSize);
    auto* words = new QLabel(text);
    words->setTextFormat(Qt::PlainText);
    words->setTextInteractionFlags(Qt::TextSelectableByMouse);
    words->setWordWrap(true);
    words->setMinimumWidth(std::clamp(words->fontMetrics().size(0, text).width() + 2, 240, 480));
    col->addWidget(words);
    col->addSpacing(sizes::kBetween - sizes::kRow);
    auto* buttons = new QDialogButtonBox;
    if (away) buttons->addButton(QDialogButtonBox::Cancel);
    QPushButton* go = buttons->addButton(yes, QDialogButtonBox::YesRole);
    QPushButton* back = no.isEmpty() ? go : buttons->addButton(no, away ? QDialogButtonBox::NoRole : QDialogButtonBox::RejectRole);
    col->addWidget(buttons);
    QPushButton* first = presses == Return::yes ? go : back;
    first->setDefault(true), first->setFocus();      // (the one with the focus is what Return presses)
    std::optional<bool> answer;
    if (!away) answer = false;
    QObject::connect(buttons, &QDialogButtonBox::clicked, &window, [&](QAbstractButton* b) {
        if (b == go) answer = true;
        else if (b == back) answer = false;
        window.done(b == go);
    });
    window.exec();
    return answer;
}
}  // namespace

bool question(QWidget* owner, const QString& title, const QString& text, const QString& yes, Return presses, const QString& no) {
    return *asked(owner, title, text, yes, presses, no, false);
}

std::optional<bool> question_or_cancel(QWidget* owner, const QString& title, const QString& text, const QString& yes, Return presses, const QString& no) {
    return asked(owner, title, text, yes, presses, no, true);
}

void tell(QWidget* owner, const QString& title, const QString& text) { asked(owner, title, text, "OK", Return::yes, "", false); }

QString ask_text(QWidget* owner, const QString& title, const QString& what, const QString& yes) {
    QDialog window(owner);
    window.setWindowTitle(title);
    auto* col = new QVBoxLayout(&window);
    col->setSizeConstraint(QLayout::SetFixedSize);
    auto* text = new QLineEdit;
    text->setMinimumWidth(320);
    text->setAccessibleName(what);
    col->addWidget(new QLabel(what));
    col->addWidget(text);
    col->addSpacing(sizes::kBetween - sizes::kRow);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
    QPushButton* go = buttons->addButton(yes, QDialogButtonBox::AcceptRole);
    go->setDefault(true), go->setEnabled(false);
    col->addWidget(buttons);
    QObject::connect(text, &QLineEdit::textChanged, go, [go](const QString& t) { go->setEnabled(!t.trimmed().isEmpty()); });
    QObject::connect(buttons, &QDialogButtonBox::accepted, &window, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &window, &QDialog::reject);
    return window.exec() == QDialog::Accepted ? text->text().trimmed() : QString();
}

QLayout* flush(QLayout* layout) {
    layout->setContentsMargins(0, 0, 0, 0);
    return layout;
}

QVBoxLayout* boxes(QWidget* parent) {
    auto* col = new QVBoxLayout(parent);
    col->setSpacing(sizes::kBetween);
    return col;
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
    fg.grid->setHorizontalSpacing(sizes::kBeside), fg.grid->setVerticalSpacing(sizes::kRow);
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
    size->setMaximumWidth(size->fontMetrics().horizontalAdvance("000000") + 2 * sizes::kField + 4);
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
    auto* row = beside();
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
    auto* row = beside();
    auto* b = new QToolButton;
    b->setText(QString::fromUtf8("…"));
    QObject::connect(b, &QToolButton::clicked, b, [on_browse](bool) {
        if (on_browse) on_browse();
    });
    row->addWidget(edit);
    row->addWidget(b);
    grey_with(b, edit);
    return row;
}

QFont mono() {
    QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    f.setPointSizeF(std::min(11.0, QApplication::font().pointSizeF()));       // (no larger than the letters beside them)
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
    s->setFrameShape(QFrame::NoFrame);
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

PagesBox::PagesBox(QWidget* parent) : QTabWidget(parent) {
    connect(this, &QTabWidget::currentChanged, this, [this] { updateGeometry(); });
}

int PagesBox::heightForWidth(int width) const {
    const QWidget* page = currentWidget();
    const int bar = tabBar()->sizeHint().height() + sizes::kBeside;
    return bar + (!page ? 0 : page->hasHeightForWidth() ? page->heightForWidth(width) : page->sizeHint().height());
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
    const int row = list->count() ? list->sizeHintForRow(0) : AppStyle::row_height(list->fontMetrics());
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

void line_up_right(QTableWidget* table, const std::vector<int>& columns) {
    for (const int c : columns) table->horizontalHeaderItem(c)->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
}

void checkable_view(QWidget* view) {
    if (auto* v = qobject_cast<QAbstractItemView*>(view)) v->setItemDelegate(new CheckDelegate(v));
}

void say_empty(QListWidget* list, const QString& text) {
    auto* says = new QLabel(text);
    says->setStyleSheet("color: gray");
    says->setAlignment(Qt::AlignCenter);
    says->setAttribute(Qt::WA_TransparentForMouseEvents);
    flush(new QVBoxLayout(list->viewport()))->addWidget(says);
    const auto sync = [list, says] { says->setVisible(!list->count()); };
    for (const auto change : {&QAbstractItemModel::rowsInserted, &QAbstractItemModel::rowsRemoved}) QObject::connect(list->model(), change, says, sync);
    QObject::connect(list->model(), &QAbstractItemModel::modelReset, says, sync);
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
ElidedLabel::ElidedLabel(const QString& text, Qt::TextElideMode where, bool grey) : where_(where) {
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    if (grey) setStyleSheet("color: gray");
    set_full_text(text);
}

void ElidedLabel::set_full_text(const QString& text) {
    full_ = text;
    link_.clear();
    setToolTip("");
    elide();
}

void ElidedLabel::set_link(const QString& to) {
    link_ = to;
    elide();
}

void ElidedLabel::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    elide();
}

// the whole text is the tooltip where it is cut, unless a tooltip was set since
void ElidedLabel::elide() {
    const bool ours = toolTip().isEmpty() || toolTip() == full_;
    const QString cut = fontMetrics().elidedText(full_, where_, std::max(width(), 1));
    setText(link_.isEmpty() ? cut : "<a href=\"" + link_ + "\">" + cut.toHtmlEscaped() + "</a>");
    if (ours) setToolTip(cut == full_ ? QString() : full_);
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
    summary_label_ = new ElidedLabel;
    auto* head = beside();
    flush(head);
    head->addWidget(arrow_);
    head->addWidget(summary_label_, 1);
    body_ = new QGroupBox;
    form_ = new FormLayout(body_);
    auto* v = new QVBoxLayout(this);
    flush(v);
    v->setSpacing(sizes::kUnderTitle / 2);           // (the title's own room is the other half)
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

void SnapRows::paint(QPainter* p, const QStyleOptionViewItem& option, const QModelIndex& ix) const {
    QStyleOptionViewItem o = option;
    initStyleOption(&o, ix);
    o.text.clear();                                              // (the row's own look: ticked, selected, focused)
    const QStyle* style = o.widget ? o.widget->style() : QApplication::style();
    style->drawControl(QStyle::CE_ItemViewItem, &o, p, o.widget);
    o.features |= QStyleOptionViewItem::HasDisplay;
    const QStringList parts = ix.data(kParts).toStringList();
    if (parts.size() != 3) return;
    const QFontMetrics& fm = o.fontMetrics;
    QRect r = style->subElementRect(QStyle::SE_ItemViewItemText, &o, o.widget).adjusted(AppStyle::cell_margin(), 0, -AppStyle::cell_margin(), 0);
    const int gap = 2 * sizes::kBeside, z = fm.horizontalAdvance("z = "), number = fm.horizontalAdvance("00.00");
    p->save();
    p->setFont(o.font), p->setPen(AppStyle::row_text(o));
    p->drawText(r, Qt::AlignLeft | Qt::AlignVCenter, parts[0]);
    r.setLeft(r.left() + std::max(fm.horizontalAdvance("000"), fm.horizontalAdvance(parts[0])) + gap);
    p->drawText(r, Qt::AlignLeft | Qt::AlignVCenter, "z = ");
    p->drawText(QRect(r.left() + z, r.top(), number, r.height()), Qt::AlignRight | Qt::AlignVCenter, parts[1]);
    r.setLeft(r.left() + z + number + gap);
    p->drawText(r, Qt::AlignLeft | Qt::AlignVCenter, fm.elidedText(parts[2], Qt::ElideRight, r.width()));
    p->restore();
}

// ================================================================ AutoRow

static bool same_value(const boost::json::value& a, const boost::json::value& b) {      // (3 and 3.0 are the same)
    return a.is_number() && b.is_number() ? a.to_number<double>() == b.to_number<double>() : a == b;
}

AutoRow::AutoRow(int least, int most) : spin_(new QSpinBox), note_(new FormNote) {
    auto* row = new WrapRow(this);
    spin_->setRange(least - 1, most);
    spin_->setSpecialValueText("automatic");
    QObject::connect(spin_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { emit_all(on_changed); });
    row->addWidget(spin_);
    row->join();
    row->addWidget(note_, 1);
}

AutoRow::AutoRow() : combo_(new QComboBox), note_(new FormNote) {
    auto* row = new WrapRow(this);
    combo_->addItem("automatic");
    QObject::connect(combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { emit_all(on_changed); });
    row->addWidget(combo_);
    row->join();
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
