// Rows and ticks that wrap (wrap_row.h).
#include "wrap_row.h"

#include <algorithm>
#include <type_traits>
#include <utility>

#include <QApplication>
#include <QBoxLayout>
#include <QComboBox>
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

namespace {
// the controls that a row shows, without its texts
void controls_of(const QLayoutItem* it, std::vector<QWidget*>& out) {
    QWidget* w = it ? const_cast<QLayoutItem*>(it)->widget() : nullptr;
    if (qobject_cast<QLabel*>(w) || (w && w->isHidden())) return;
    const QLayout* inside = w ? w->layout() : it ? const_cast<QLayoutItem*>(it)->layout() : nullptr;
    if (w && !inside) out.push_back(w);
    for (int i = 0; inside && i < inside->count(); i++) controls_of(inside->itemAt(i), out);
}

// a form's label: greyed while no control of its row can be used (the whole page greyed is another matter)
struct RowLabel : QObject {
    QLabel* label;
    std::vector<QPointer<QWidget>> controls;
    explicit RowLabel(QLabel* l) : QObject(l), label(l) { l->installEventFilter(this); }
    void of(const QLayoutItem* row) {
        std::vector<QWidget*> now;
        controls_of(row, now);
        if (std::equal(now.begin(), now.end(), controls.begin(), controls.end())) return;
        controls.assign(now.begin(), now.end());
        for (QWidget* w : now) w->installEventFilter(this);
        follow();
    }
    void follow() const {
        const QWidget* page = label->parentWidget();
        const auto can = [&](const QPointer<QWidget>& w) { return w && page && w->isEnabledTo(page); };
        label->setEnabled(controls.empty() || std::any_of(controls.begin(), controls.end(), can));
    }
    bool eventFilter(QObject*, QEvent* e) override {
        if (e->type() == QEvent::EnabledChange) follow();
        return false;
    }
};
}  // namespace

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

// a menu goes on to the end of its line, as in the rows of one control (but for one of a fixed width, or to type a number into)
bool WrapRow::fills(const Cell& c) {
    const auto* menu = qobject_cast<const QComboBox*>(c.item->widget());
    return menu && !menu->isEditable() && menu->sizePolicy().horizontalPolicy() != QSizePolicy::Fixed;
}

int WrapRow::wanted(const Cell& c) const {
    const int least = c.item->minimumSize().width();
    return c.stretch > 0 ? least : std::max(least, std::min(c.item->sizeHint().width(), c.item->maximumSize().width()));
}

int WrapRow::arrange(const QRect& rect, bool place, int* first) const {
    const QMargins m = contentsMargins();
    const QRect r = rect.marginsRemoved(m);
    std::vector<const Cell*> on;                     // the cells shown (a hidden control takes no room, nor does an empty text)
    std::vector<bool> tied;                          // kept with the next one shown
    for (const Cell& c : cells_)
        if (takes_room(c.item)) {
            on.push_back(&c), tied.push_back(c.joined);
        } else {
            if (!tied.empty()) tied.back() = tied.back() && c.joined;
            if (place && says_nothing(c.item)) c.item->setGeometry(QRect(r.topLeft(), QSize(0, 0)));
        }
    // the lines: groups of joined cells while they fit (one group at least)
    struct Line {
        size_t from, end;
        int used;
    };
    std::vector<Line> lines;
    // the controls of lines that start with a label stand under each other, but for a line without the room for it: the longest label
    // makes the lines anew
    const auto named = [&](size_t i) { return tied[i] && qobject_cast<QLabel*>(on[i]->item->widget()); };
    int first_label = 0;
    for (bool again = true; again;) {
        lines.clear();
        for (size_t i = 0; i < on.size(); i = lines.back().end) {
            Line l{i, i, 0};
            int shift = named(i) ? std::max(0, first_label - wanted(*on[i])) : 0;
            while (l.end < on.size()) {
                size_t k = l.end;
                int w = l.used;
                for (bool more = true; more && k < on.size(); k++) {
                    w += (k > i ? gap(*on[k], Qt::Horizontal) : 0) + wanted(*on[k]);
                    more = tied[k];
                }
                if (l.end > i && w + shift > r.width()) break;
                if (l.end == i && w + shift > r.width()) shift = 0;
                l.used = w, l.end = k;
            }
            lines.push_back(l);
        }
        int longest = first_label;
        for (const Line& l : lines)
            if (named(l.from)) longest = std::max(longest, wanted(*on[l.from]));
        again = longest > first_label, first_label = longest;
    }
    int y = r.y();
    for (auto [i, end, used] : lines) {
        const int own = wanted(*on[i]), label = named(i) && used + first_label - own <= r.width() ? first_label : own;
        used += label - own;
        int spare = r.width() - used;                // to the stretched cells, what they can't take to the menus; missing (one group too wide): off its cells
        std::vector<int> width(end - i);
        for (size_t k = i; k < end; k++) width[k - i] = k == i ? label : wanted(*on[k]);
        const auto share = [&](auto part) {          // (up to the last point: the ends of lines are under each other)
            int all = 0, seen = 0;
            const int over = std::max(0, spare);
            for (size_t k = i; k < end; k++) all += part(*on[k]);
            for (size_t k = i; k < end; k++) {
                const int from = seen, to = seen += part(*on[k]);
                if (from == to) continue;
                const int more = std::clamp(on[k]->item->maximumSize().width() - width[k - i], 0, over * to / all - over * from / all);
                width[k - i] += more, spare -= more;
            }
        };
        share([](const Cell& c) { return c.stretch; });
        share([](const Cell& c) { return int(c.stretch <= 0 && fills(c)); });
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
    bool tied = false;
    for (const Cell& c : cells_) {
        if (!takes_room(c.item)) {
            tied = tied && c.joined;
            continue;
        }
        const QSize s = c.item->minimumSize();
        w = tied ? w + gap(c, Qt::Horizontal) + s.width() : s.width();
        widest = std::max(widest, w);
        h = std::max(h, s.height());
        tied = c.joined;
    }
    return QSize(widest + m.left() + m.right(), h + m.top() + m.bottom());
}

// ---------------------------------------------------------------- FormLayout
int first_line(QLayoutItem* row, int width) {
    if (!row || row->isEmpty()) return 0;
    if (QWidget* w = row->widget()) {
        if (const auto* text = qobject_cast<const QLabel*>(w)) return text->wordWrap() ? text->fontMetrics().height() : text->sizeHint().height();
        if (const auto* list = qobject_cast<const QListWidget*>(w)) return 2 * list->frameWidth() + (list->count() ? list->sizeHintForRow(0) : AppStyle::row_height(list->fontMetrics()));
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

// a label beside a text that says nothing now, or a control that is hidden
bool FormLayout::lone_label(int row) const {
    const QLayoutItem *label = itemAt(row, LabelRole), *field = itemAt(row, FieldRole);
    return label && field && !takes_room(field) && qobject_cast<QLabel*>(const_cast<QLayoutItem*>(label)->widget());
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
        if ((!r.label && !r.field) || lone_label(i)) continue;
        if (auto* text = r.label ? qobject_cast<QLabel*>(r.label->widget()) : nullptr) {
            if (!text->wordWrap()) text->setWordWrap(true);
            if (r.field) {
                auto* with = text->findChild<QObject*>("row_label", Qt::FindDirectChildrenOnly);
                if (!with) with = new RowLabel(text), with->setObjectName("row_label");
                static_cast<RowLabel*>(with)->of(r.field);
            }
        }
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
    const auto away = [&](QLayoutItem* it) { it->setGeometry(QRect(r.topLeft(), QSize(0, 0))); };
    for (int i = 0; place && i < count(); i++)       // (a text that says nothing now takes no room: rows())
        if (says_nothing(itemAt(i))) away(itemAt(i));
    for (int i = 0; place && i < rowCount(); i++)
        if (isRowVisible(i) && lone_label(i)) away(itemAt(i, LabelRole));
    const auto put = [&](QLayoutItem* it, int x, int top, int width, bool grows, int taller = 0) {
        const int wide = std::min({width, it->maximumSize().width(), grows ? width : std::max(it->sizeHint().width(), it->minimumSize().width())});
        int high = it->hasHeightForWidth() ? it->heightForWidth(wide) : it->sizeHint().height();
        high = std::min(std::max(high + taller, it->minimumSize().height()), it->maximumSize().height());
        if (place) it->setGeometry(QRect(r.x() + x, top, wide, high));
        return high;
    };
    for (size_t i = 0; i < all.size(); i++) {
        const Row& row = all[i];
        const QWidget* w = row.field ? row.field->widget() : nullptr;
        if (i) y += qobject_cast<const QGroupBox*>(w) && !dynamic_cast<const Collapsible*>(w) ? sizes::kBetween : gap;      // (a titled box in a form)
        int high = 0;
        const bool under = row.label && row.field && rowWrapPolicy() != DontWrapRows && beside + row.field->minimumSize().width() > r.width();
        if (row.label) {
            // (as if a control stood beside it; a list's first row, in its frame, is a little higher than one)
            const int room = row.field && !under ? column : r.width(), of = first_line(row.label, room), first = row.field && !under ? first_line(row.field, r.width() - beside) : 0;
            const int down = ((first > line && first < line + sizes::kInside ? first : line) - of) / 2;
            high = std::max(line, down + put(row.label, 0, y + down, room, true));
            if (under) y += high + gap / 2, high = 0;
        }
        if (row.field) {
            const int x = row.whole || under ? 0 : beside;
            const auto growth = fieldGrowthPolicy();
            const bool grows = row.whole || (growth == AllNonFixedFieldsGrow && !(row.field->widget() && row.field->widget()->sizePolicy().horizontalPolicy() == QSizePolicy::Fixed)) ||
                               (growth == ExpandingFieldsGrow && (row.field->expandingDirections() & Qt::Horizontal));
            const bool tick = !row.label && (qobject_cast<QCheckBox*>(row.field->widget()) || qobject_cast<QRadioButton*>(row.field->widget()));      // (as high as the other rows)
            const int down = tick || (row.label && !under) ? std::max(0, (line - first_line(row.field, r.width() - x)) / 2) : 0;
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
                                AppStyle::letters(box.palette), this->isEnabled(), this->text(), QPalette::WindowText);
}

template class WrapText<QCheckBox>;
template class WrapText<QRadioButton>;

}  // namespace lamina::app
