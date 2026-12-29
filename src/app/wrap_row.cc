// Rows and ticks that wrap (wrap_row.h).
#include "wrap_row.h"

#include <algorithm>
#include <type_traits>
#include <utility>

#include <QApplication>
#include <QBoxLayout>
#include <QGroupBox>
#include <QLabel>
#include <QListWidget>
#include <QPointer>
#include <QStyle>
#include <QStylePainter>
#include <QTabWidget>
#include <QWidget>

#include "app_style.h"
#include "widgets.h"

namespace lamina::app {

namespace {
bool says_nothing(const QLayoutItem* it) {           // a label without a text or a picture now
    const auto* text = it ? qobject_cast<const QLabel*>(const_cast<QLayoutItem*>(it)->widget()) : nullptr;
    return text && text->text().isEmpty() && text->pixmap().isNull();
}
bool takes_room(const QLayoutItem* it) { return it && !it->isEmpty() && !says_nothing(it); }
}  // namespace

void grey_with(QWidget* w, QWidget* control) {
    struct With : QObject {
        QPointer<QWidget> w, control;
        With(QWidget* a, QWidget* b) : QObject(b), w(a), control(b) {}
        void follow() const {
            if (w && control) w->setEnabled(control->isEnabledTo(control->parentWidget()));
        }
        bool eventFilter(QObject*, QEvent* e) override {      // (of either: one greyed while the whole page was says so later)
            if (e->type() == QEvent::EnabledChange) follow();
            return false;
        }
    };
    auto* with = new With(w, control);
    w->installEventFilter(with);
    control->installEventFilter(with);
    with->follow();
}

// ---------------------------------------------------------------- WrapRow
WrapRow::WrapRow(QWidget* parent) : QLayout(parent) { setContentsMargins(0, 0, 0, 0); }

WrapRow::~WrapRow() {
    while (QLayoutItem* it = takeAt(0)) delete it;
}

void WrapRow::addItem(QLayoutItem* item) {
    cells_.push_back({item, 0, std::exchange(spacing_next_, 0)});
    invalidate();
}

void WrapRow::addWidget(QWidget* w, int stretch) {
    if (auto* text = !cells_.empty() && cells_.back().joined ? qobject_cast<QLabel*>(cells_.back().item->widget()) : nullptr; text && !text->wordWrap()) grey_with(text, w);
    QLayout::addWidget(w);
    cells_.back().stretch = stretch;
}

void WrapRow::join() {
    if (!cells_.empty()) cells_.back().joined = true;
}

QLayoutItem* WrapRow::takeAt(int i) {
    if (i < 0 || i >= count()) return nullptr;
    QLayoutItem* it = cells_[size_t(i)].item;
    cells_.erase(cells_.begin() + i);
    invalidate();
    return it;
}

int WrapRow::gap(const Cell& next, Qt::Orientation o) const { return o == Qt::Horizontal ? sizes::kBeside + next.before : sizes::kRow; }

int WrapRow::wanted(const Cell& c) const {
    const int least = c.item->minimumSize().width();
    return c.stretch > 0 ? least : std::max(least, std::min(c.item->sizeHint().width(), c.item->maximumSize().width()));
}

int WrapRow::arrange(const QRect& rect, bool place, int* first) const {
    const QMargins m = contentsMargins();
    const QRect r = rect.marginsRemoved(m);
    std::vector<const Cell*> on;                     // the cells shown (a hidden control takes no room, nor does an empty text)
    for (const Cell& c : cells_)
        if (takes_room(c.item)) on.push_back(&c);
        else if (place && says_nothing(c.item)) c.item->setGeometry(QRect(r.topLeft(), QSize(0, 0)));
    int y = r.y();
    for (size_t i = 0; i < on.size();) {
        // a line: groups of joined cells while they fit (one group at least)
        size_t end = i;
        int used = 0;
        while (end < on.size()) {
            size_t k = end;
            int w = used;
            for (bool more = true; more && k < on.size(); k++) {
                w += (k > i ? gap(*on[k], Qt::Horizontal) : 0) + wanted(*on[k]);
                more = on[k]->joined;
            }
            if (end > i && w > r.width()) break;
            used = w, end = k;
        }
        int stretch = 0;
        for (size_t k = i; k < end; k++) stretch += on[k]->stretch;
        int spare = r.width() - used;                // to the stretched cells; missing (one group too wide): off its cells
        std::vector<int> width(end - i);
        for (size_t k = i; k < end; k++) {
            int& w = width[k - i];
            w = wanted(*on[k]);
            if (spare > 0 && on[k]->stretch > 0) {
                const int more = std::min(spare * on[k]->stretch / stretch, on[k]->item->maximumSize().width() - w);
                w += std::max(0, more);
            }
        }
        for (size_t k = end; spare < 0 && k-- > i;) {
            const int less = std::min(-spare, std::max(0, width[k - i] - on[k]->item->minimumSize().width()));
            width[k - i] -= less, spare += less;
        }
        // (the middles of their first lines beside each other)
        int h = 0, line = 0;
        std::vector<int> down(end - i), high(end - i);
        for (size_t k = i; k < end; k++) line = std::max(line, down[k - i] = first_line(on[k]->item, width[k - i]));
        for (size_t k = i; k < end; k++) {
            QLayoutItem* it = on[k]->item;
            down[k - i] = (line - down[k - i]) / 2;
            high[k - i] = it->hasHeightForWidth() ? it->heightForWidth(width[k - i]) : it->sizeHint().height();
            h = std::max(h, down[k - i] + high[k - i]);
        }
        if (first && !i) *first = line;
        if (place) {
            int x = r.x();
            for (size_t k = i; k < end; k++) {
                if (k > i) x += gap(*on[k], Qt::Horizontal);
                on[k]->item->setGeometry(QRect(x, y + down[k - i], width[k - i], high[k - i]));
                x += width[k - i];
            }
        }
        y += h;
        if (end < on.size()) y += gap(*on[end], Qt::Vertical);
        i = end;
    }
    return y - r.y() + m.top() + m.bottom();
}

int WrapRow::heightForWidth(int width) const { return arrange(QRect(0, 0, width, 0), false); }

int WrapRow::first_height(int width) const {
    int line = 0;
    arrange(QRect(0, 0, width, 0), false, &line);
    return line;
}

void WrapRow::setGeometry(const QRect& r) {
    QLayout::setGeometry(r);
    arrange(r, true);
}

QSize WrapRow::sizeHint() const {                    // all on one line
    const QMargins m = contentsMargins();
    int w = 0, h = 0;
    const Cell* last = nullptr;
    for (const Cell& c : cells_) {
        if (!takes_room(c.item)) continue;
        const QSize s = c.item->sizeHint();
        w += (last ? gap(c, Qt::Horizontal) : 0) + std::min(s.width(), c.item->maximumSize().width());
        h = std::max(h, s.height());
        last = &c;
    }
    return QSize(w + m.left() + m.right(), h + m.top() + m.bottom());
}

QSize WrapRow::minimumSize() const {                 // the widest group of joined cells
    const QMargins m = contentsMargins();
    int widest = 0, w = 0, h = 0;
    const Cell* last = nullptr;
    for (const Cell& c : cells_) {
        if (!takes_room(c.item)) continue;
        const QSize s = c.item->minimumSize();
        w = last && last->joined ? w + gap(c, Qt::Horizontal) + s.width() : s.width();
        widest = std::max(widest, w);
        h = std::max(h, s.height());
        last = &c;
    }
    return QSize(widest + m.left() + m.right(), h + m.top() + m.bottom());
}

// ---------------------------------------------------------------- FormLayout
int first_line(QLayoutItem* row, int width) {
    if (!row || row->isEmpty()) return 0;
    if (QWidget* w = row->widget()) {
        if (const auto* text = qobject_cast<const QLabel*>(w)) return text->wordWrap() ? text->fontMetrics().height() : text->sizeHint().height();
        if (const auto* list = qobject_cast<const QListWidget*>(w); list && list->count() > 0) return 2 * list->frameWidth() + list->sizeHintForRow(0);
        if (w->layout() && !qobject_cast<QGroupBox*>(w)) return w->layout()->contentsMargins().top() + first_line(w->layout(), width);
        return row->sizeHint().height();
    }
    QLayout* l = row->layout();
    if (!l) return 0;
    if (const auto* wrap = dynamic_cast<const WrapRow*>(l)) return wrap->first_height(width);
    const auto* box = qobject_cast<const QBoxLayout*>(l);
    const bool across = box && (box->direction() == QBoxLayout::LeftToRight || box->direction() == QBoxLayout::RightToLeft);
    int most = 0;
    for (int i = 0; i < l->count(); i++) {
        most = std::max(most, first_line(l->itemAt(i), width));
        if (most > 0 && !across) break;
    }
    return most;
}

FormLayout::FormLayout(QWidget* parent) : QFormLayout(parent) {
    setHorizontalSpacing(sizes::kBeside), setVerticalSpacing(sizes::kRow);
}

void FormLayout::invalidate() {
    hint_ = least_ = QSize();
    heights_.clear();
    QFormLayout::invalidate();
}

QFontMetrics FormLayout::letters() const {
    const QWidget* w = parentWidget();
    return w ? w->fontMetrics() : QFontMetrics(QApplication::font());
}

int FormLayout::column() const {
    int boxes = 0;
    for (const QWidget* w = parentWidget(); w && !w->isWindow(); w = w->parentWidget()) {
        const auto* pages = qobject_cast<const QTabWidget*>(w);
        boxes += pages ? !pages->documentMode() : qobject_cast<const QGroupBox*>(w) && !dynamic_cast<const Collapsible*>(w);
    }
    return AppStyle::label_width(letters()) + sizes::kInside * (1 - boxes);
}

std::vector<FormLayout::Row> FormLayout::rows() const {
    std::vector<Row> out;
    for (int i = 0; i < rowCount(); i++) {
        if (!isRowVisible(i)) continue;
        const auto shown = [&](ItemRole role) {
            QLayoutItem* it = itemAt(i, role);
            return takes_room(it) ? it : nullptr;
        };
        const bool whole = itemAt(i, SpanningRole);
        Row r{shown(LabelRole), shown(whole ? SpanningRole : FieldRole), whole};
        if (!r.label && !r.field) continue;
        if (auto* text = r.label ? qobject_cast<QLabel*>(r.label->widget()) : nullptr; text && !text->wordWrap()) text->setWordWrap(true);
        out.push_back(r);
    }
    return out;
}

// what can be of more than one height (a list): the room left over goes to it, and what is missing is taken off it
static bool bends(const QLayoutItem* field) { return field && (field->expandingDirections() & Qt::Vertical); }

int FormLayout::arrange(const QRect& rect, bool place) const {
    const QFontMetrics fm = letters();
    const QRect r = rect.marginsRemoved(contentsMargins());
    const int line = AppStyle::control_height(fm), column = this->column(), beside = column + sizes::kBeside;
    const int gap = verticalSpacing();
    int y = r.y();
    const auto all = rows();
    const int bend = int(std::count_if(all.begin(), all.end(), [](const Row& row) { return bends(row.field); }));
    const int more = place && bend ? (rect.height() - heightForWidth(rect.width())) / bend : 0;      // for each of these
    if (place)                                       // (a text that says nothing now takes no room: rows())
        for (int i = 0; i < count(); i++)
            if (says_nothing(itemAt(i))) itemAt(i)->setGeometry(QRect(r.topLeft(), QSize(0, 0)));
    const auto put = [&](QLayoutItem* it, int x, int top, int width, bool grows, int taller = 0) {
        const int wide = std::min({width, it->maximumSize().width(), grows ? width : std::max(it->sizeHint().width(), it->minimumSize().width())});
        int high = it->hasHeightForWidth() ? it->heightForWidth(wide) : it->sizeHint().height();
        high = std::min(std::max(high + taller, it->minimumSize().height()), it->maximumSize().height());
        if (place) it->setGeometry(QRect(r.x() + x, top, wide, high));
        return high;
    };
    for (size_t i = 0; i < all.size(); i++) {
        const Row& row = all[i];
        if (i) y += gap;
        int high = 0;
        const bool under = row.label && row.field && rowWrapPolicy() != DontWrapRows && beside + row.field->minimumSize().width() > r.width();
        if (row.label) {
            // (as if a control stood beside it)
            const int room = row.field && !under ? column : r.width(), of = first_line(row.label, room);
            high = std::max(line, (line - of) / 2 + put(row.label, 0, y + (line - of) / 2, room, true));
            if (under) y += high + gap / 2, high = 0;
        }
        if (row.field) {
            const int x = row.whole || under ? 0 : beside;
            const auto growth = fieldGrowthPolicy();
            const bool grows = row.whole || (growth == AllNonFixedFieldsGrow && !(row.field->widget() && row.field->widget()->sizePolicy().horizontalPolicy() == QSizePolicy::Fixed)) ||
                               (growth == ExpandingFieldsGrow && (row.field->expandingDirections() & Qt::Horizontal));
            const int down = row.label && !under ? std::max(0, (line - first_line(row.field, r.width() - x)) / 2) : 0;
            high = std::max(high, 2 * down + put(row.field, x, y + down, std::max(0, r.width() - x), grows, bends(row.field) ? more : 0));
        }
        y += high;
    }
    return y - rect.y() + contentsMargins().bottom();
}

int FormLayout::heightForWidth(int width) const {
    const auto known = heights_.find(width);
    if (known != heights_.end()) return known->second;
    const int h = arrange(QRect(0, 0, width, 0), false);
    return heights_[width] = h;
}

QSize FormLayout::sizeHint() const {
    if (hint_.isValid()) return hint_;
    const int beside = column() + sizes::kBeside;
    const QMargins m = contentsMargins();
    int w = 0;
    for (const Row& r : rows()) {
        const int field = r.field ? std::min(r.field->sizeHint().width(), r.field->maximumSize().width()) : 0;
        w = std::max(w, r.field ? (r.whole ? 0 : beside) + field : std::min(r.label->sizeHint().width(), beside));
    }
    w += m.left() + m.right();
    return hint_ = QSize(w, heightForWidth(w));
}

QSize FormLayout::minimumSize() const {
    if (least_.isValid()) return least_;
    const int beside = column() + sizes::kBeside;
    const QMargins m = contentsMargins();
    int w = 0;
    for (const Row& r : rows()) {
        if (r.field) w = std::max(w, r.field->minimumSize().width() + (r.whole || (r.label && rowWrapPolicy() != DontWrapRows) ? 0 : beside));
        if (r.label) w = std::max(w, r.label->minimumSize().width());
    }
    int h = heightForWidth(1 << 14);                 // (of its rows on one line each: at its own width it says the rest)
    for (const Row& r : rows())
        if (bends(r.field)) h -= std::max(0, r.field->sizeHint().height() - r.field->minimumSize().height());
    return least_ = QSize(w + m.left() + m.right(), h);
}

void FormLayout::setGeometry(const QRect& r) {
    QLayout::setGeometry(r);
    arrange(r, true);
}

// ---------------------------------------------------------------- WrapText
namespace {
constexpr int kLeastChars = 24;                      // a wrapped text's narrowest line, in average characters
constexpr int kTextFlags = Qt::AlignLeft | Qt::AlignTop | Qt::TextWordWrap | Qt::TextShowMnemonic;
constexpr int kNoBottom = 1 << 20;
template <class Button>
constexpr bool kIsRadio = std::is_base_of_v<QRadioButton, Button>;
}  // namespace

template <class Button>
WrapText<Button>::WrapText(const QString& text) : Button(text) {
    QSizePolicy p(QSizePolicy::Preferred, QSizePolicy::Preferred, this->sizePolicy().controlType());
    p.setHeightForWidth(true);
    this->setSizePolicy(p);
}

template <class Button>
QStyleOptionButton WrapText<Button>::option() const {
    QStyleOptionButton o;
    this->initStyleOption(&o);
    return o;
}

template <class Button>
int WrapText<Button>::text_left() const {
    const QStyleOptionButton o = option();
    return this->style()->subElementRect(kIsRadio<Button> ? QStyle::SE_RadioButtonContents : QStyle::SE_CheckBoxContents,
                                         &o, this).left();
}

template <class Button>
int WrapText<Button>::text_height(int width) const {
    const int w = std::max(1, width - text_left());
    return this->fontMetrics().boundingRect(QRect(0, 0, w, kNoBottom), kTextFlags, this->text()).height();
}

template <class Button>
QSize WrapText<Button>::minimumSizeHint() const {
    const QSize all = Button::sizeHint();
    return QSize(std::min(all.width(), text_left() + kLeastChars * this->fontMetrics().averageCharWidth()), all.height());
}

template <class Button>
int WrapText<Button>::heightForWidth(int width) const {
    const int line = Button::sizeHint().height();
    if (one_line(width)) return line;
    return line + std::max(0, text_height(width) - this->fontMetrics().height());
}

template <class Button>
bool WrapText<Button>::hitButton(const QPoint& at) const {
    return one_line(this->width()) ? Button::hitButton(at) : this->rect().contains(at);
}

template <class Button>
void WrapText<Button>::paintEvent(QPaintEvent* e) {
    if (one_line(this->width())) {
        Button::paintEvent(e);
        return;
    }
    // the box and the first line as the style draws a button of one line, the text under it wrapped
    QStylePainter p(this);
    QStyleOptionButton box = option();
    const int line = Button::sizeHint().height(), text = text_height(this->width());
    const int first = this->fontMetrics().height();
    const int top = std::max(0, (this->height() - (line + text - first)) / 2);
    const int left = text_left();
    box.text.clear();
    box.rect = QRect(0, top, this->width(), line);
    p.drawControl(kIsRadio<Button> ? QStyle::CE_RadioButton : QStyle::CE_CheckBox, box);
    this->style()->drawItemText(&p, QRect(left, top + (line - first) / 2, this->width() - left, text), kTextFlags,
                                box.palette, this->isEnabled(), this->text(), this->foregroundRole());
}

template class WrapText<QCheckBox>;
template class WrapText<QRadioButton>;

}  // namespace lamina::app
