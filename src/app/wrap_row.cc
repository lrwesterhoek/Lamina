// Rows and ticks that wrap (wrap_row.h).
#include "wrap_row.h"

#include <algorithm>
#include <type_traits>
#include <utility>

#include <QFontMetrics>
#include <QLibraryInfo>
#include <QStyle>
#include <QStylePainter>
#include <QVersionNumber>
#include <QWidget>

namespace lamina::app {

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

// the style's room between two controls, as a box layout takes it (macOS's depends on the two kinds)
int WrapRow::gap(const Cell& a, const Cell& b, Qt::Orientation o) const {
    const int more = o == Qt::Horizontal ? b.before : 0;
    if (spacing() >= 0) return spacing() + more;
    const QWidget* w = parentWidget();
    if (!w) return 6 + more;
    const int g = w->style()->pixelMetric(
        o == Qt::Horizontal ? QStyle::PM_LayoutHorizontalSpacing : QStyle::PM_LayoutVerticalSpacing, nullptr, w);
    if (g >= 0) return g + more;
    return more + std::max(0, w->style()->combinedLayoutSpacing(a.item->controlTypes(), b.item->controlTypes(), o, nullptr,
                                                                const_cast<QWidget*>(w)));
}

int WrapRow::wanted(const Cell& c) const {
    const int least = c.item->minimumSize().width();
    return c.stretch > 0 ? least : std::max(least, std::min(c.item->sizeHint().width(), c.item->maximumSize().width()));
}

int WrapRow::arrange(const QRect& rect, bool place) const {
    const QMargins m = contentsMargins();
    const QRect r = rect.marginsRemoved(m);
    std::vector<const Cell*> on;                     // the cells shown (a hidden control takes no room)
    for (const Cell& c : cells_)
        if (!c.item->isEmpty()) on.push_back(&c);
    int y = r.y();
    for (size_t i = 0; i < on.size();) {
        // a line: groups of joined cells while they fit (one group at least)
        size_t end = i;
        int used = 0;
        while (end < on.size()) {
            size_t k = end;
            int w = used;
            for (bool more = true; more && k < on.size(); k++) {
                w += (k > i ? gap(*on[k - 1], *on[k], Qt::Horizontal) : 0) + wanted(*on[k]);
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
        int h = 0;
        for (size_t k = i; k < end; k++) {
            QLayoutItem* it = on[k]->item;
            h = std::max(h, it->hasHeightForWidth() ? it->heightForWidth(width[k - i]) : it->sizeHint().height());
        }
        if (place) {
            int x = r.x();
            for (size_t k = i; k < end; k++) {
                if (k > i) x += gap(*on[k - 1], *on[k], Qt::Horizontal);
                on[k]->item->setGeometry(QRect(x, y, width[k - i], h));
                x += width[k - i];
            }
        }
        y += h;
        if (end < on.size()) y += gap(*on[end - 1], *on[end], Qt::Vertical);
        i = end;
    }
    return y - r.y() + m.top() + m.bottom();
}

int WrapRow::heightForWidth(int width) const { return arrange(QRect(0, 0, width, 0), false); }

void WrapRow::setGeometry(const QRect& r) {
    QLayout::setGeometry(r);
    arrange(r, true);
}

QSize WrapRow::sizeHint() const {                    // all on one line
    const QMargins m = contentsMargins();
    int w = 0, h = 0;
    const Cell* last = nullptr;
    for (const Cell& c : cells_) {
        if (c.item->isEmpty()) continue;
        const QSize s = c.item->sizeHint();
        w += (last ? gap(*last, c, Qt::Horizontal) : 0) + std::min(s.width(), c.item->maximumSize().width());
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
        if (c.item->isEmpty()) continue;
        const QSize s = c.item->minimumSize();
        w = last && last->joined ? w + gap(*last, c, Qt::Horizontal) + s.width() : s.width();
        widest = std::max(widest, w);
        h = std::max(h, s.height());
        last = &c;
    }
    return QSize(widest + m.left() + m.right(), h + m.top() + m.bottom());
}

// ---------------------------------------------------------------- FormLayout
void FormLayout::invalidate() {
    changed_ = true;                                 // (not mended here: a row can be half hidden still)
    QFormLayout::invalidate();
}

void FormLayout::renew() const {
    static const bool mended = QLibraryInfo::version() >= QVersionNumber(6, 8, 3);     // (the first seen with Qt's own mend)
    if (mended || !changed_) return;
    auto* form = const_cast<FormLayout*>(this);
    std::set<const QLayoutItem*> hidden;
    for (int row = 0; row < rowCount(); row++) {
        if (isRowVisible(row)) continue;
        bool holds_row = false;
        for (ItemRole role : {LabelRole, itemAt(row, SpanningRole) ? SpanningRole : FieldRole}) {
            QLayoutItem* item = itemAt(row, role);
            if (!item) continue;
            hidden.insert(item);
            if (hidden_.count(item)) continue;
            form->takeAt(indexOf(item));
            form->setItem(row, role, item);
            if (QLayout* l = item->layout()) form->addChildLayout(l), holds_row = true;
        }
        if (holds_row) form->setRowVisible(row, false);     // (a layout put in counts as shown; a widget knows that it is hidden)
    }
    hidden_ = std::move(hidden);
    changed_ = false;                                // (set by what was done here)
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
