// The look of the app's controls (app_style.h).
#include "app_style.h"
#include "text.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <QAbstractItemView>
#include <QAbstractScrollArea>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QBoxLayout>
#include <QComboBox>
#include <QDateTime>
#include <QDialogButtonBox>
#include <QFocusFrame>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHeaderView>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QSet>
#include <QStyleOption>
#include <QTabBar>
#include <QTableView>
#include <QTimer>
#include <QToolButton>

namespace lamina::app {

using namespace sizes;

namespace {

using Way = AppStyle::Way;
constexpr double kGreyed = 0.4;                                  // of the letters' colour: the words of what cannot be used now

QColor thin(QColor c, double by) {
    c.setAlphaF(float(c.alphaF() * by));
    return c;
}

// the letters of a label, for the words of every control (macOS gives each kind a white of its own)
QPalette of_labels() { return QApplication::palette("QLabel"); }
QColor ink() { return of_labels().color(QPalette::Active, QPalette::WindowText); }

bool folds(const QStyleOption* o) {                              // a section's title, with the arrow that opens it
    const auto* t = qstyleoption_cast<const QStyleOptionToolButton*>(o);
    return t && (t->state & QStyle::State_AutoRaise) && (t->features & QStyleOptionToolButton::Arrow) && !t->text.isEmpty();
}
bool plain_tool(const QStyleOption* o) {                         // a tool button that looks as any other button
    const auto* t = qstyleoption_cast<const QStyleOptionToolButton*>(o);
    return t && !(t->features & QStyleOptionToolButton::Arrow);
}

bool framed(const QStyleOption* o, const QWidget* w) {
    const auto* f = qstyleoption_cast<const QStyleOptionFrame*>(o);
    return qobject_cast<const QAbstractScrollArea*>(w) && !w->isWindow() && (!f || f->frameShape == QFrame::StyledPanel);
}

bool in_cell(const QWidget* w) {                                 // of a table
    const QWidget* view = w && w->parentWidget() ? w->parentWidget()->parentWidget() : nullptr;
    return qobject_cast<const QAbstractItemView*>(view);
}

Face face_of(const QStyleOption* o) {
    Face f;
    f.on = o->state & QStyle::State_On;
    f.down = o->state & QStyle::State_Sunken;
    f.hover = o->state & QStyle::State_MouseOver;
    f.off = !(o->state & QStyle::State_Enabled);
    f.focus = (o->state & QStyle::State_HasFocus) && (o->state & QStyle::State_KeyboardFocusChange);
    return f;
}

void field(QPainter* p, const QRect& r, const QPalette& pal, bool focus, bool on) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setBrush(on ? pal.brush(QPalette::Active, QPalette::Base) : QBrush(Qt::NoBrush));
    p->setPen(QPen(focus && on ? AppStyle::accent(pal) : thin(ink(), on ? 0.24 : 0.12), focus && on ? 2 : 1));
    const double in = focus && on ? 1 : 0.5;
    p->drawRoundedRect(QRectF(r).adjusted(in, in, -in, -in), kRound - in, kRound - in);
    p->restore();
}

// the frame of a titled group and of the pages of a tab bar
void box(QPainter* p, const QRect& r) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setPen(QPen(thin(ink(), 0.10), 1)), p->setBrush(thin(ink(), 0.03));
    p->drawRoundedRect(QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5), kBoxRound, kBoxRound);
    p->restore();
}

// a tick box or a radio button
void mark(QPainter* p, const QRect& r, const QStyleOption* o, bool round) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    const Face f = face_of(o);
    const bool part = o->state & QStyle::State_NoChange, on = f.on || part;
    const double side = std::min(r.width(), r.height());
    QRectF box(r.x() + (r.width() - side) / 2 + 0.5, r.y() + (r.height() - side) / 2 + 0.5, side - 1, side - 1);
    double corner = round ? side / 2 : 3.5;
    if (f.focus) {                                               // a ring on its edge, and the mark inside it
        p->setPen(QPen(AppStyle::accent(o->palette), 2)), p->setBrush(on ? QBrush(Qt::NoBrush) : o->palette.brush(QPalette::Active, QPalette::Base));
        p->drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), corner, corner);
        if (!on) return p->restore();
        box.adjust(2.5, 2.5, -2.5, -2.5), corner -= 2;
    }
    const QColor fill = on ? thin(AppStyle::accent(o->palette), f.off ? 0.4 : 1) : f.off ? QColor(Qt::transparent) : o->palette.color(QPalette::Active, QPalette::Base);
    p->setBrush(on && f.down ? fill.darker(120) : fill);
    if (on && (o->state & QStyle::State_Selected)) p->setPen(QPen(AppStyle::on_accent(o->palette), 1));
    else if (on) p->setPen(Qt::NoPen);
    else p->setPen(QPen(thin(ink(), f.off ? 0.18 : f.hover ? 0.55 : 0.38), 1));
    p->drawRoundedRect(on ? box.adjusted(-0.5, -0.5, 0.5, 0.5) : box, corner, corner);
    const QColor c = thin(AppStyle::on_accent(o->palette), f.off ? 0.7 : 1);
    if (on && round) {
        p->setPen(Qt::NoPen), p->setBrush(c);
        p->drawEllipse(box.center(), side * 0.19, side * 0.19);
    } else if (on) {
        p->setPen(QPen(c, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->setBrush(Qt::NoBrush);
        const auto at = [&](double x, double y) { return QPointF(box.x() + x * box.width(), box.y() + y * box.height()); };
        p->drawPolyline(part ? QPolygonF{at(0.25, 0.5), at(0.75, 0.5)} : QPolygonF{at(0.24, 0.53), at(0.43, 0.72), at(0.77, 0.29)});
    }
    p->restore();
}

void bar(QPainter* p, const QStyleOptionProgressBar& o, const QWidget* w) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setPen(Qt::NoPen);
    const double h = std::min(kBar, o.rect.height());
    const QRectF all(o.rect.x(), o.rect.y() + (o.rect.height() - h) / 2, o.rect.width(), h);
    QPainterPath shape;
    shape.addRoundedRect(all, h / 2, h / 2);
    p->fillPath(shape, thin(ink(), 0.12));
    p->setClipPath(shape);
    QRectF done = all;
    if (o.maximum <= o.minimum) {                                // nothing to measure by: a part that goes round
        const double at = double(QDateTime::currentMSecsSinceEpoch() % 1600) / 1600;
        done.setWidth(all.width() * 0.3);
        done.moveLeft(all.x() - done.width() + at * (all.width() + done.width()));
        static QSet<const QWidget*> waits;                       // (one wait at a time for a bar, however often it is painted)
        if (w && w->isVisible() && !waits.contains(w)) {
            waits.insert(w);
            QTimer::singleShot(30, qApp, [w, of = QPointer<QWidget>(const_cast<QWidget*>(w))] {
                waits.remove(w);
                if (of) of->update();
            });
        }
    } else {
        done.setWidth(all.width() * std::clamp(double(o.progress - o.minimum) / double(o.maximum - o.minimum), 0.0, 1.0));
    }
    if (o.maximum <= o.minimum || o.progress > o.minimum) {
        QPainterPath part;
        part.addRoundedRect(done, h / 2, h / 2);
        p->fillPath(part, thin(AppStyle::accent(o.palette), o.state & QStyle::State_Enabled ? 1 : 0.4));
    }
    p->restore();
}

// where a slider's knob may stand, and stands
QRect slider_part(const QStyleOptionSlider& s, QStyle::SubControl part) {
    const QRect r = s.rect;
    if (part == QStyle::SC_SliderGroove) return QRect(r.x(), r.y() + (r.height() - kKnob) / 2, r.width(), kKnob);
    const int x = QStyle::sliderPositionFromValue(s.minimum, s.maximum, s.sliderPosition, r.width() - kKnob, s.upsideDown);
    return QRect(r.x() + x, r.y() + (r.height() - kKnob) / 2, kKnob, kKnob);
}

void slider(QPainter* p, const QStyleOptionSlider& s) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setPen(Qt::NoPen);
    const bool off = !(s.state & QStyle::State_Enabled);
    const QRectF knob = slider_part(s, QStyle::SC_SliderHandle);
    QRectF line(s.rect.x() + 1, s.rect.y() + (s.rect.height() - kGroove) / 2.0, s.rect.width() - 2, kGroove);
    p->setBrush(thin(ink(), off ? 0.08 : 0.18));
    p->drawRoundedRect(line, kGroove / 2.0, kGroove / 2.0);
    if (s.upsideDown) line.setLeft(knob.center().x());
    else line.setRight(knob.center().x());
    p->setBrush(thin(AppStyle::accent(s.palette), off ? 0.35 : 1));
    if (s.sliderPosition > s.minimum) p->drawRoundedRect(line, kGroove / 2.0, kGroove / 2.0);
    const bool focus = (s.state & QStyle::State_HasFocus) && (s.state & QStyle::State_KeyboardFocusChange);
    p->setPen(QPen(focus ? AppStyle::accent(s.palette) : thin(QColor(Qt::black), off ? 0.12 : 0.3), focus ? 2 : 1));
    const int white = (s.state & QStyle::State_Sunken) ? 0xe4 : 0xff;
    const QColor under = s.palette.color(QPalette::Active, QPalette::Window);
    const auto faded = [](int c) { return (4 * 255 + 6 * c) / 10; };
    p->setBrush(off ? QColor(faded(under.red()), faded(under.green()), faded(under.blue())) : QColor(white, white, white));
    p->drawEllipse(knob.adjusted(1.5, 1.5, -1.5, -1.5));
    p->restore();
}

// A heading of a table's column, over the texts of the column: where they start, or end if they are lined up at the right
constexpr int kSortRoom = 14;
void heading(QPainter* p, const QStyleOptionHeader& h, const QWidget* w) {
    const auto* head = qobject_cast<const QHeaderView*>(w);
    const bool across = h.orientation == Qt::Horizontal;
    Qt::Alignment side = Qt::AlignHCenter;
    int in = AppStyle::cell_margin();
    if (head && across && head->model()) {
        const auto first = head->model()->index(0, h.section);
        const int has = (first.isValid() ? first.data(Qt::TextAlignmentRole)          // (an empty table: line_up_right)
                                         : head->model()->headerData(h.section, h.orientation, Qt::TextAlignmentRole)).toInt();
        side = has & Qt::AlignRight ? Qt::AlignRight : Qt::AlignLeft;
        if (const auto* view = qobject_cast<const QAbstractItemView*>(head->parentWidget()); view && view->indexWidget(first)) in = kField;
    }
    p->save();
    p->fillRect(h.rect, h.palette.brush(QPalette::Active, QPalette::Base));
    p->fillRect(h.rect, thin(ink(), 0.05));
    const QColor line = thin(ink(), 0.14);
    if (across) p->fillRect(QRect(h.rect.x(), h.rect.bottom(), h.rect.width(), 1), line);
    const bool last = h.position == QStyleOptionHeader::End || h.position == QStyleOptionHeader::OnlyOneSection;
    if (across && head && !last) p->fillRect(QRect(h.rect.right(), h.rect.y() + 5, 1, h.rect.height() - 10), line);
    const auto* cells = head ? qobject_cast<const QTableView*>(head->parentWidget()) : nullptr;
    QRect r = h.rect.adjusted(in, 0, -in - (across && cells && cells->showGrid() ? 1 : 0), 0);      // (a cell ends at its line)
    if (h.sortIndicator != QStyleOptionHeader::None) {
        // (Qt's 'down' is the smallest one first)
        AppStyle::chevron(p, QPointF(r.right() + 1 - kSortRoom / 2.0 + 2, r.y() + r.height() / 2.0), h.sortIndicator == QStyleOptionHeader::SortDown ? Way::up : Way::down, thin(ink(), 0.8), 3);
        r.setRight(r.right() - kSortRoom);
    }
    p->setPen(thin(ink(), h.state & QStyle::State_Enabled ? 1 : kGreyed));
    p->drawText(r, Qt::AlignVCenter | side, h.fontMetrics.elidedText(drawn(h.text), Qt::ElideRight, r.width()));
    p->restore();
}

bool level(const QStyleOptionComplex* o) {                       // (a slider that stands up is the platform's own)
    const auto* s = qstyleoption_cast<const QStyleOptionSlider*>(o);
    return s && s->orientation == Qt::Horizontal && s->tickPosition == QSlider::NoTicks;
}

}  // namespace

QHBoxLayout* beside(QWidget* parent) {
    auto* row = new QHBoxLayout(parent);
    row->setSpacing(kBeside);
    return row;
}

QVBoxLayout* below(QWidget* parent) {
    auto* col = new QVBoxLayout(parent);
    col->setSpacing(kRow);
    return col;
}

// macOS has smaller letters for some of these, and a palette of its own for each
static void one_font() {
    for (const char* kind : {"QToolButton", "QTabBar", "QPushButton", "QCheckBox", "QRadioButton", "QComboBox", "QAbstractSpinBox", "QLineEdit", "QHeaderView",
                             "QAbstractItemView", "QListView"})
        if (QApplication::font(kind) != QApplication::font()) QApplication::setFont(QApplication::font(), kind);
}

void AppStyle::put_on(QApplication& app) {
    app.setStyle(new AppStyle);
    one_font();
    for (const char* kind : {"QToolButton", "QAbstractButton", "QCheckBox", "QRadioButton", "QHeaderView", "QAbstractItemView", "QTabBar", "QLabel", "QGroupBox", "QTextEdit",
                             "QTextControl", "QLineEdit"})
        if (const QPalette own = QApplication::palette(kind); own != QApplication::palette()) QApplication::setPalette(own, kind);      // (with polish)
}

QFont AppStyle::title_font() {
    QFont f = QApplication::font();
    f.setWeight(QFont::DemiBold);
    return f;
}

QColor AppStyle::accent(const QPalette& p) {
#if QT_VERSION >= QT_VERSION_CHECK(6, 6, 0)
    return p.color(QPalette::Active, QPalette::Accent);
#else
    return p.color(QPalette::Active, QPalette::Highlight);
#endif
}

QColor AppStyle::words(const QColor& c, const QPalette& p) {
    static const std::pair<QColor, QColor> kLighter[] = {{colours::kDone, "#66bb6a"}, {colours::kLookOut, "#f0a33c"}, {colours::kWrong, "#ff7369"}, {colours::kGoing, "#64a8f5"}};
    if (p.color(QPalette::Active, QPalette::Base).lightness() >= 128) return c;
    for (const auto& [on_light, on_dark] : kLighter)
        if (c == on_light) return on_dark;
    return c;
}

QPalette AppStyle::letters(QPalette p) {
    for (const auto group : {QPalette::Active, QPalette::Inactive, QPalette::Disabled}) p.setColor(group, QPalette::WindowText, of_labels().color(group, QPalette::WindowText));
    return p;
}

QColor AppStyle::row_text(const QStyleOptionViewItem& o) {
    const auto group = !(o.state & State_Enabled) ? QPalette::Disabled : (o.state & State_Active) ? QPalette::Normal : QPalette::Inactive;
    if (!(o.state & State_Selected)) return words(o.palette.color(group, QPalette::Text), o.palette);
    const QColor c = o.palette.color(group, QPalette::HighlightedText);
    return o.index.data(Qt::ForegroundRole).value<QColor>() == QColor("gray") ? thin(c, 0.6) : c;       // (paler than the others still)
}

QString AppStyle::words_sheet(const char* colour) { return "color: " + words(QColor(colour), QApplication::palette()).name(); }

void AppStyle::mark_wrong(QWidget* field, bool wrong) {      // (no style sheet: the field would keep the other colours of now when the window turns dark)
    if (wrong == is_wrong(field)) return;
    QPalette p;
    if (wrong) p.setColor(QPalette::Text, words(QColor(colours::kWrong), QApplication::palette()));
    field->setProperty("wrong", wrong);
    field->setPalette(p);
}

bool AppStyle::is_wrong(const QWidget* field) { return field->property("wrong").toBool(); }

QColor AppStyle::on_accent(const QPalette& p) {
    const QColor c = accent(p);
    return 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() > 175 ? QColor(Qt::black) : QColor(Qt::white);
}

QColor AppStyle::button_text(const QPalette& pal, const Face& f) {
    const QColor c = f.on ? on_accent(pal) : ink();
    return f.off ? thin(c, f.on ? 0.7 : kGreyed) : f.pale ? thin(c, 0.55) : c;
}

void AppStyle::paint_button(QPainter* p, const QRectF& r, const QPalette& pal, const Face& f) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setClipRect(r, Qt::IntersectClip);
    // (drawn beyond the edge that joins the next one)
    QPainterPath shape;
    shape.addRoundedRect(r.adjusted(f.joined_left ? -2 * kRound : 0, 0, f.joined_right ? 2 * kRound : 0, 0), kRound, kRound);
    QColor fill = f.on ? accent(pal) : thin(ink(), f.off ? 0.05 : f.down ? 0.24 : f.hover ? 0.15 : f.pale ? 0.06 : 0.10);
    if (f.on && f.off) fill = thin(fill, 0.45);
    else if (f.on && (f.down || f.hover)) fill = fill.darker(f.down ? 125 : 108);
    p->fillPath(shape, fill);
    if (f.joined_left && !f.on && !f.after_on) p->fillRect(QRectF(r.x(), r.y() + 5, 1, r.height() - 10), thin(ink(), 0.14));
    if (f.focus) {
        p->setPen(QPen(f.on ? on_accent(pal) : accent(pal), 2));
        p->setBrush(Qt::NoBrush);
        const double in = f.on ? 2.5 : 1;
        p->drawRoundedRect(r.adjusted(in, in, -in, -in), kRound - in, kRound - in);
    }
    p->restore();
}

void AppStyle::chevron(QPainter* p, const QPointF& at, Way way, const QColor& c, double half) {
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setPen(QPen(c, 1.6, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p->setBrush(Qt::NoBrush);
    const double h = half / 2;
    QPolygonF l;
    if (way == Way::down) l << at + QPointF(-half, -h) << at + QPointF(0, h) << at + QPointF(half, -h);
    else if (way == Way::up) l << at + QPointF(-half, h) << at + QPointF(0, -h) << at + QPointF(half, h);
    else l << at + QPointF(-h, -half) << at + QPointF(h, 0) << at + QPointF(-h, half);
    p->drawPolyline(l);
    p->restore();
}

void AppStyle::polish(QPalette& p) {
    QProxyStyle::polish(p);
    for (const auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) p.setColor(QPalette::Disabled, role, thin(p.color(QPalette::Active, role), kGreyed));
    // (what an empty field asks for, in a field that cannot be used: macOS greys the field only)
    p.setColor(QPalette::Disabled, QPalette::PlaceholderText, thin(p.color(QPalette::Active, QPalette::PlaceholderText), 0.5));
    // (a window that turns dark or light gets macOS's fonts back, and its colours, which come by here)
    static bool waits = false;
    if (!qApp || std::exchange(waits, true)) return;
    QTimer::singleShot(0, qApp, [] {
        waits = false;
        one_font();
    });
}

void AppStyle::polish(QWidget* w) {
    QProxyStyle::polish(w);
    // (drawn again when the mouse comes and goes: macOS's style does not ask for that)
    if (qobject_cast<QAbstractButton*>(w) || qobject_cast<QComboBox*>(w) || qobject_cast<QAbstractSpinBox*>(w) || qobject_cast<QTabBar*>(w)) w->setAttribute(Qt::WA_Hover);
}

void AppStyle::drawItemText(QPainter* p, const QRect& r, int flags, const QPalette& pal, bool on, const QString& text, QPalette::ColorRole ink) const {
    QProxyStyle::drawItemText(p, r, flags, pal, on, drawn(text), ink);
}

void AppStyle::drawPrimitive(PrimitiveElement e, const QStyleOption* o, QPainter* p, const QWidget* w) const {
    switch (e) {
        case PE_IndicatorCheckBox:
        case PE_IndicatorRadioButton: return mark(p, o->rect, o, e == PE_IndicatorRadioButton);
        case PE_IndicatorItemViewItemCheck: {
            QStyleOption box(*o);
            box.rect = QRect(o->rect.x() + (o->rect.width() - kTick) / 2, o->rect.y() + (o->rect.height() - kTick) / 2, kTick, kTick);
            return mark(p, box.rect, &box, false);
        }
        case PE_PanelLineEdit:
            if (const auto* f = qstyleoption_cast<const QStyleOptionFrame*>(o)) {
                if (f->lineWidth > 0) return field(p, o->rect, o->palette, o->state & State_HasFocus, o->state & State_Enabled);
                if (w && (qobject_cast<const QAbstractSpinBox*>(w->parentWidget()) || qobject_cast<const QComboBox*>(w->parentWidget()))) return;
            }
            break;
        case PE_FrameLineEdit: return field(p, o->rect, o->palette, o->state & State_HasFocus, o->state & State_Enabled);
        case PE_FrameTabWidget: return box(p, o->rect);
        case PE_FrameTabBarBase:
        case PE_PanelStatusBar:                                  // (macOS: a bright line over it)
        case PE_FrameStatusBarItem: return;
        case PE_FrameFocusRect:                                  // (each control shows it on its own edge, but for the current row of a list)
            if (qobject_cast<const QAbstractItemView*>(w) && !(o->state & State_Selected)) {
                p->save();
                p->setRenderHint(QPainter::Antialiasing);
                p->setPen(QPen(accent(o->palette), 1));
                p->setBrush(Qt::NoBrush);
                p->drawRoundedRect(QRectF(o->rect).adjusted(0.5, 0.5, -0.5, -0.5), kRound - 0.5, kRound - 0.5);
                p->restore();
            }
            return;
        default: break;
    }
    QProxyStyle::drawPrimitive(e, o, p, w);
}

void AppStyle::drawControl(ControlElement e, const QStyleOption* o, QPainter* p, const QWidget* w) const {
    switch (e) {
        case CE_PushButton:
            if (const auto* b = qstyleoption_cast<const QStyleOptionButton*>(o)) {
                Face f = face_of(o);
                f.on = f.on || (((b->features & QStyleOptionButton::DefaultButton) || (w && w->property(kMain).toBool())) && !f.off);
                if (!(b->features & QStyleOptionButton::Flat) || f.on || f.down || f.hover || f.focus) paint_button(p, o->rect, o->palette, f);
                const bool menu = b->features & QStyleOptionButton::HasMenu;
                const QRect in = o->rect.adjusted(2, 0, menu ? 4 - kChevron : -2, 0);
                const QColor c = button_text(o->palette, f);
                p->save();
                p->setPen(c);
                if (!b->icon.isNull()) {
                    const QSize s = b->iconSize;
                    const int words = b->text.isEmpty() ? 0 : 4 + o->fontMetrics.size(Qt::TextShowMnemonic, b->text).width();
                    const int x = in.x() + (in.width() - s.width() - words) / 2;
                    b->icon.paint(p, QRect(x, in.y() + (in.height() - s.height()) / 2, s.width(), s.height()), Qt::AlignCenter, f.off ? QIcon::Disabled : QIcon::Normal);
                    p->drawText(QRect(x + s.width() + 4, in.y(), words, in.height()), Qt::AlignVCenter | Qt::AlignLeft | Qt::TextShowMnemonic, drawn(b->text));
                } else if (b->text == QString::fromUtf8("▲") || b->text == QString::fromUtf8("▼")) {      // (as every other arrow)
                    chevron(p, QRectF(in).center(), b->text == QString::fromUtf8("▲") ? Way::up : Way::down, c, 4);
                } else {
                    p->drawText(in, Qt::AlignCenter | Qt::TextShowMnemonic, drawn(b->text));
                }
                p->restore();
                if (menu) chevron(p, QPointF(o->rect.right() + 1 - kChevron / 2.0 - 2, o->rect.y() + o->rect.height() / 2.0), Way::down, thin(c, f.on ? 1 : 0.8));
                return;
            }
            break;
        case CE_CheckBox:
        case CE_RadioButton:
            if (const auto* b = qstyleoption_cast<const QStyleOptionButton*>(o)) {
                const bool round = e == CE_RadioButton;
                QStyleOptionButton box(*b);
                box.rect = subElementRect(round ? SE_RadioButtonIndicator : SE_CheckBoxIndicator, b, w);
                mark(p, box.rect, &box, round);
                QPalette inks = letters(b->palette);
                if (const QVariant ink = w ? w->property(kInk) : QVariant(); ink.isValid() && (b->state & State_Enabled) && (b->state & State_On)) inks.setColor(QPalette::WindowText, ink.value<QColor>());
                drawItemText(p, subElementRect(round ? SE_RadioButtonContents : SE_CheckBoxContents, b, w), Qt::AlignVCenter | Qt::AlignLeft | Qt::TextShowMnemonic,
                             inks, b->state & State_Enabled, b->text, QPalette::WindowText);
                return;
            }
            break;
        case CE_ComboBoxLabel:
            if (const auto* c = qstyleoption_cast<const QStyleOptionComboBox*>(o); c && !c->editable) {
                QRect r = subControlRect(CC_ComboBox, c, SC_ComboBoxEditField, w);
                if (!c->currentIcon.isNull()) {
                    c->currentIcon.paint(p, QRect(r.topLeft() + QPoint(0, (r.height() - c->iconSize.height()) / 2), c->iconSize));
                    r.setLeft(r.left() + c->iconSize.width() + 4);
                }
                p->save();
                Face f = face_of(c);
                const auto* menu = qobject_cast<const QComboBox*>(w);
                f.pale = menu && menu->currentIndex() < 0;       // (what it says while it has nothing to choose)
                p->setPen(button_text(c->palette, f));
                p->drawText(r, Qt::AlignVCenter | Qt::AlignLeft, c->fontMetrics.elidedText(drawn(c->currentText), Qt::ElideRight, r.width()));
                p->restore();
                return;
            }
            break;
        case CE_TabBarTabShape:
            if (const auto* t = qstyleoption_cast<const QStyleOptionTab*>(o)) {
                Face f = face_of(o);
                f.on = o->state & State_Selected, f.down = false, f.hover = f.hover && !f.on;
                f.joined_left = t->position == QStyleOptionTab::Middle || t->position == QStyleOptionTab::End;
                f.joined_right = t->position == QStyleOptionTab::Middle || t->position == QStyleOptionTab::Beginning;
                f.after_on = t->selectedPosition == QStyleOptionTab::PreviousIsSelected;
                return paint_button(p, o->rect, o->palette, f);
            }
            break;
        case CE_TabBarTabLabel:
            if (const auto* t = qstyleoption_cast<const QStyleOptionTab*>(o)) {
                Face f = face_of(o);
                f.on = o->state & State_Selected;
                p->save();
                p->setPen(button_text(o->palette, f));
                p->drawText(o->rect, Qt::AlignCenter | Qt::TextShowMnemonic, drawn(t->text));
                p->restore();
                return;
            }
            break;
        case CE_ProgressBar:
            if (const auto* b = qstyleoption_cast<const QStyleOptionProgressBar*>(o)) return bar(p, *b, w);
            break;
        case CE_Header:
            if (const auto* h = qstyleoption_cast<const QStyleOptionHeader*>(o)) return heading(p, *h, w);
            break;
        case CE_HeaderEmptyArea: {
            QStyleOptionHeader none;
            none.QStyleOption::operator=(*o);
            none.position = QStyleOptionHeader::End;
            return heading(p, none, nullptr);
        }
        case CE_ItemViewItem:                                    // (its own colour, if it has one, as this ground wants it)
            if (const auto* v = qstyleoption_cast<const QStyleOptionViewItem*>(o)) {
                const QColor c = row_text(*v);
                QStyleOptionViewItem item(*v);
                item.palette.setColor(v->state & State_Selected ? QPalette::HighlightedText : QPalette::Text, c);
                item.text = drawn(v->text);
                QProxyStyle::drawControl(e, &item, p, w);
                return;
            }
            break;
        case CE_MenuItem:                                        // (a menu's choices, opened)
            if (const auto* m = qstyleoption_cast<const QStyleOptionMenuItem*>(o)) {
                QStyleOptionMenuItem item(*m);
                item.text = drawn(m->text);
                return QProxyStyle::drawControl(e, &item, p, w);
            }
            break;
        case CE_ShapedFrame:                                     // of a list, a table or a longer text: a field's
            if (framed(o, w)) return field(p, o->rect, o->palette, false, true);
            break;
        case CE_FocusFrame:                                      // (macOS's ring: around lists only)
            if (const auto* f = qobject_cast<const QFocusFrame*>(w); f && f->widget()) {
                const QWidget* of = f->widget();
                if (qobject_cast<const QAbstractButton*>(of) || qobject_cast<const QComboBox*>(of) || of->inherits("QLineEdit") || of->inherits("QAbstractSpinBox")) return;
            }
            break;
        default: break;
    }
    QProxyStyle::drawControl(e, o, p, w);
}

void AppStyle::drawComplexControl(ComplexControl c, const QStyleOptionComplex* o, QPainter* p, const QWidget* w) const {
    if (c == CC_ToolButton) {
        const auto* t = qstyleoption_cast<const QStyleOptionToolButton*>(o);
        if (folds(o)) {
            const QRect r = o->rect;
            const bool on = o->state & State_Enabled;
            const QColor text = thin(ink(), on ? 1 : kGreyed);
            chevron(p, QPointF(r.x() + kTickText + 0.5, r.y() + r.height() / 2.0), t->arrowType == Qt::DownArrow ? Way::down : Way::right, text);
            p->save();
            p->setFont(title_font()), p->setPen(text);
            p->drawText(r.adjusted(kTick + 2, 0, 0, 0), Qt::AlignVCenter | Qt::AlignLeft | Qt::TextShowMnemonic, drawn(t->text));
            p->restore();
            if ((o->state & State_HasFocus) && (o->state & State_KeyboardFocusChange)) {
                p->save();
                p->setRenderHint(QPainter::Antialiasing);
                p->setPen(QPen(accent(o->palette), 2)), p->setBrush(Qt::NoBrush);
                p->drawRoundedRect(QRectF(r).adjusted(1, 1, -1, -1), kRound - 1, kRound - 1);
                p->restore();
            }
            return;
        }
        if (plain_tool(o)) {
            QStyleOptionButton b;
            b.QStyleOption::operator=(*o);
            b.text = t->text, b.icon = t->icon, b.iconSize = t->iconSize;
            if (t->features & QStyleOptionToolButton::HasMenu) b.features |= QStyleOptionButton::HasMenu;
            if (o->state & State_AutoRaise) b.features |= QStyleOptionButton::Flat;
            return drawControl(CE_PushButton, &b, p, w);
        }
    } else if (c == CC_ComboBox) {
        if (const auto* b = qstyleoption_cast<const QStyleOptionComboBox*>(o)) {
            const bool on = o->state & State_Enabled;
            if (b->editable) {
                field(p, o->rect, o->palette, o->state & State_HasFocus, on);
            } else {
                Face f = face_of(o);
                f.on = false, f.down = f.down && !(o->state & State_On);
                paint_button(p, o->rect, o->palette, f);
            }
            const QRectF a = subControlRect(CC_ComboBox, o, SC_ComboBoxArrow, w);
            chevron(p, a.center(), Way::down, thin(ink(), on ? 0.8 : 0.3));
            return;
        }
    } else if (c == CC_SpinBox) {
        if (const auto* s = qstyleoption_cast<const QStyleOptionSpinBox*>(o)) {
            const bool on = o->state & State_Enabled;
            field(p, o->rect, o->palette, o->state & State_HasFocus, on);
            if (s->buttonSymbols == QAbstractSpinBox::NoButtons) return;
            for (const SubControl part : {SC_SpinBoxUp, SC_SpinBoxDown}) {
                const QRect r = subControlRect(CC_SpinBox, o, part, w);
                const bool up = part == SC_SpinBoxUp, can = on && (s->stepEnabled & (up ? QAbstractSpinBox::StepUpEnabled : QAbstractSpinBox::StepDownEnabled));
                const bool here = can && (o->activeSubControls & part);
                if (here && (o->state & (State_Sunken | State_MouseOver))) {
                    p->save();
                    p->setRenderHint(QPainter::Antialiasing);
                    p->setPen(Qt::NoPen), p->setBrush(thin(ink(), o->state & State_Sunken ? 0.24 : 0.10));
                    p->drawRoundedRect(QRectF(r).adjusted(1, up ? 1 : 0, -1, up ? 0 : -1), 3, 3);
                    p->restore();
                }
                chevron(p, QRectF(r).center() + QPointF(0, up ? 0.8 : -0.8), up ? Way::up : Way::down, thin(ink(), can ? 0.8 : 0.3), 2.8);
            }
            return;
        }
    } else if (c == CC_GroupBox) {
        if (const auto* g = qstyleoption_cast<const QStyleOptionGroupBox*>(o)) {
            box(p, subControlRect(CC_GroupBox, o, SC_GroupBoxFrame, w));
            if (!g->text.isEmpty()) {
                p->save();
                p->setFont(title_font()), p->setPen(thin(ink(), o->state & State_Enabled ? 1 : kGreyed));
                p->drawText(subControlRect(CC_GroupBox, o, SC_GroupBoxLabel, w), Qt::AlignVCenter | Qt::AlignLeft | Qt::TextShowMnemonic, drawn(g->text));
                p->restore();
            }
            if (g->subControls & SC_GroupBoxCheckBox) {
                QStyleOption tick(*o);
                tick.rect = subControlRect(CC_GroupBox, o, SC_GroupBoxCheckBox, w);
                mark(p, tick.rect, &tick, false);
            }
            return;
        }
    } else if (c == CC_Slider && level(o)) {
        return slider(p, *qstyleoption_cast<const QStyleOptionSlider*>(o));
    }
    QProxyStyle::drawComplexControl(c, o, p, w);
}

QSize AppStyle::sizeFromContents(ContentsType t, const QStyleOption* o, const QSize& s, const QWidget* w) const {
    const int h = o ? control_height(o->fontMetrics) : s.height() + 8;
    const auto button = [&](const QString& text, bool icon, bool menu) {
        int width = text.isEmpty() ? 0 : o->fontMetrics.size(Qt::TextShowMnemonic, text).width();
        if (icon) width += 16 + (text.isEmpty() ? 0 : 4);
        // (a sign is a button as wide as it is high, and some)
        return QSize(std::max(h + 4, width + (text.size() <= 1 && !menu ? kText : 2 * kText) + (menu ? kChevron - kText + 2 : 0)), h);
    };
    switch (t) {
        case CT_PushButton:
            if (const auto* b = qstyleoption_cast<const QStyleOptionButton*>(o))
                return button(b->text, !b->icon.isNull(), b->features & QStyleOptionButton::HasMenu);
            break;
        case CT_ToolButton:
            if (folds(o)) {
                const QFontMetrics fm(title_font());
                return {kTick + 2 + fm.size(Qt::TextShowMnemonic, qstyleoption_cast<const QStyleOptionToolButton*>(o)->text).width() + 4, fm.height() + 4};
            }
            if (plain_tool(o)) {
                const auto* b = qstyleoption_cast<const QStyleOptionToolButton*>(o);
                return button(b->text, !b->icon.isNull(), b->features & QStyleOptionToolButton::HasMenu);
            }
            break;
        case CT_ComboBox: return {s.width() + kField + kChevron + 7, h};     // (Qt measures the ink, which is a little narrower)
        case CT_LineEdit: return {s.width() + 2 * kField, h};
        case CT_SpinBox: {
            const auto* b = qstyleoption_cast<const QStyleOptionSpinBox*>(o);
            return {s.width() + 2 * kField + 4 + (b && b->buttonSymbols == QAbstractSpinBox::NoButtons ? 0 : kSteps), h};
        }
        case CT_CheckBox:
        case CT_RadioButton: {                                   // (one line: so high that its middle is the other controls')
            const int text = s.height() > 3 * o->fontMetrics.height() / 2 ? s.height() + 4 : h - 4;
            return {kTick + (s.width() > 0 ? kTickText + s.width() + 1 : 0), std::max(kTick, text)};
        }
        case CT_TabBarTab:
            if (const auto* b = qstyleoption_cast<const QStyleOptionTab*>(o)) return {b->fontMetrics.size(Qt::TextShowMnemonic, b->text).width() + 2 * kJoined, h};
            break;
        case CT_ProgressBar: return {s.width(), h};
        case CT_ItemViewItem: {
            const QSize own = QProxyStyle::sizeFromContents(t, o, s, w);
            return {own.width(), std::max(own.height(), row_height(o ? o->fontMetrics : QFontMetrics(QApplication::font())))};      // (as a table's)
        }
        case CT_HeaderSection:
            if (const auto* h = qstyleoption_cast<const QStyleOptionHeader*>(o))
                return {h->fontMetrics.horizontalAdvance(h->text) + 2 * kField + (h->sortIndicator != QStyleOptionHeader::None ? kSortRoom : 0), control_height(h->fontMetrics) - 4};      // (and the frame: in line with a control)
            break;
        case CT_Slider:
            if (const auto* c = qstyleoption_cast<const QStyleOptionSlider*>(o); c && level(c)) return {s.width(), h};
            break;
        default: break;
    }
    return QProxyStyle::sizeFromContents(t, o, s, w);
}

QRect AppStyle::subElementRect(SubElement e, const QStyleOption* o, const QWidget* w) const {
    const QRect r = o ? o->rect : QRect();
    switch (e) {
        // the layouts line up the controls themselves (macOS leaves a margin around each, another one for each kind)
        case SE_CheckBoxLayoutItem:
        case SE_ComboBoxLayoutItem:
        case SE_DateTimeEditLayoutItem:
        case SE_LabelLayoutItem:
        case SE_ProgressBarLayoutItem:
        case SE_PushButtonLayoutItem:
        case SE_RadioButtonLayoutItem:
        case SE_SliderLayoutItem:
        case SE_SpinBoxLayoutItem:
        case SE_ToolButtonLayoutItem:
        case SE_FrameLayoutItem:
        case SE_GroupBoxLayoutItem:
        case SE_TabWidgetLayoutItem: return r;
        case SE_PushButtonContents:
        case SE_PushButtonFocusRect:
        case SE_PushButtonBevel: return r;
        case SE_CheckBoxIndicator:
        case SE_RadioButtonIndicator: return {r.x(), r.y() + (r.height() - kTick) / 2, kTick, kTick};
        case SE_CheckBoxContents:
        case SE_RadioButtonContents: return r.adjusted(kTick + kTickText, 0, 0, 0);
        case SE_CheckBoxFocusRect:
        case SE_RadioButtonFocusRect: return r;
        case SE_CheckBoxClickRect:
        case SE_RadioButtonClickRect:                            // (not the empty room beside its text)
            if (const auto* b = qstyleoption_cast<const QStyleOptionButton*>(o)) {
                const int text = b->text.isEmpty() ? 0 : kTickText + b->fontMetrics.size(Qt::TextShowMnemonic, b->text).width() + 1;
                return {r.x(), r.y(), std::min(r.width(), kTick + text), r.height()};
            }
            return r;
        case SE_LineEditContents:
            if (const auto* f = qstyleoption_cast<const QStyleOptionFrame*>(o)) return f->lineWidth > 0 ? r.adjusted(kField - 2, 1, 2 - kField, -1) : r;
            break;
        case SE_ProgressBarGroove:
        case SE_ProgressBarContents: return r;
        case SE_TabWidgetTabBar:
            if (const auto* t = qstyleoption_cast<const QStyleOptionTabWidgetFrame*>(o)) return {r.topLeft(), QSize(std::min(t->tabBarSize.width(), r.width()), t->tabBarSize.height())};
            break;
        case SE_TabWidgetTabPane:
        case SE_TabWidgetTabContents:
            if (const auto* t = qstyleoption_cast<const QStyleOptionTabWidgetFrame*>(o))
                return r.adjusted(0, t->tabBarSize.height() > 0 ? t->tabBarSize.height() + kBeside : 0, 0, 0);
            break;
        case SE_TabBarTabText: return r;
        default: break;
    }
    return QProxyStyle::subElementRect(e, o, w);
}

QRect AppStyle::subControlRect(ComplexControl c, const QStyleOptionComplex* o, SubControl s, const QWidget* w) const {
    const QRect r = o ? o->rect : QRect();
    if (c == CC_ComboBox) {
        const auto* b = qstyleoption_cast<const QStyleOptionComboBox*>(o);
        const bool typed = b && b->editable, cell = in_cell(w);
        const int arrow = cell ? kCellChevron : kChevron;
        if (s == SC_ComboBoxArrow) return {r.right() + 1 - arrow - 2, r.y(), arrow, r.height()};
        if (s == SC_ComboBoxEditField) return typed ? r.adjusted(kField - 2, 1, -arrow - 2, -1) : r.adjusted(cell ? kCell : kField, 0, -arrow - 4, 0);
        if (s == SC_ComboBoxFrame) return r;
    } else if (c == CC_SpinBox) {
        const auto* b = qstyleoption_cast<const QStyleOptionSpinBox*>(o);
        const int steps = b && b->buttonSymbols == QAbstractSpinBox::NoButtons ? 0 : kSteps, half = r.height() / 2;
        if (s == SC_SpinBoxFrame) return r;
        if (s == SC_SpinBoxEditField) return r.adjusted(kField - 2, 1, -steps - 2, -1);
        if (s == SC_SpinBoxUp) return steps ? QRect(r.right() - steps, r.y() + 1, steps, half - 1) : QRect();
        if (s == SC_SpinBoxDown) return steps ? QRect(r.right() - steps, r.y() + half, steps, r.height() - half - 1) : QRect();
    } else if (c == CC_GroupBox) {
        const auto* g = qstyleoption_cast<const QStyleOptionGroupBox*>(o);
        const bool tick = g && (g->subControls & SC_GroupBoxCheckBox), titled = g && (tick || !g->text.isEmpty());
        const QFontMetrics fm(title_font());
        const int h = titled ? fm.height() : 0;
        if (s == SC_GroupBoxCheckBox) return {r.x() + kTitleIn, r.y() + (h - kTick) / 2, kTick, kTick};
        if (s == SC_GroupBoxLabel) return {r.x() + kTitleIn + (tick ? kTick + kTickText : 0), r.y(), g ? fm.size(Qt::TextShowMnemonic, g->text).width() + 2 : 0, h};
        return r.adjusted(0, titled ? h + kUnderTitle : 0, 0, 0);
    } else if (c == CC_Slider && level(o)) {
        if (s == SC_SliderGroove || s == SC_SliderHandle) return slider_part(*qstyleoption_cast<const QStyleOptionSlider*>(o), s);
        return {};
    } else if (c == CC_ToolButton && (folds(o) || plain_tool(o))) {
        return s == SC_ToolButtonMenu ? QRect() : r;
    }
    return QProxyStyle::subControlRect(c, o, s, w);
}

QStyle::SubControl AppStyle::hitTestComplexControl(ComplexControl c, const QStyleOptionComplex* o, const QPoint& at, const QWidget* w) const {
    if (c == CC_ComboBox) {
        const auto* b = qstyleoption_cast<const QStyleOptionComboBox*>(o);
        if (!o->rect.contains(at)) return SC_None;
        return b && b->editable && subControlRect(c, o, SC_ComboBoxEditField, w).contains(at) ? SC_ComboBoxEditField : SC_ComboBoxArrow;
    }
    if (c == CC_SpinBox) {
        for (const SubControl s : {SC_SpinBoxUp, SC_SpinBoxDown, SC_SpinBoxEditField, SC_SpinBoxFrame})
            if (subControlRect(c, o, s, w).contains(at)) return s;
        return SC_None;
    }
    if (c == CC_Slider && level(o)) {
        for (const SubControl s : {SC_SliderHandle, SC_SliderGroove})
            if (subControlRect(c, o, s, w).contains(at)) return s;
        return SC_None;
    }
    if (c == CC_GroupBox) {
        for (const SubControl s : {SC_GroupBoxCheckBox, SC_GroupBoxLabel})
            if ((o->subControls & s) && subControlRect(c, o, s, w).contains(at)) return s;
        return SC_None;
    }
    return QProxyStyle::hitTestComplexControl(c, o, at, w);
}

int AppStyle::pixelMetric(PixelMetric m, const QStyleOption* o, const QWidget* w) const {
    switch (m) {
        case PM_DefaultFrameWidth:                               // (the corners of what is in it stay inside the round ones)
            if (qobject_cast<const QFrame*>(w)) return 3;       // (a list asks while it is being made, and is no more than a frame then)
            break;
        case PM_FocusFrameHMargin: return cell_margin() - 1;     // (Qt adds one)
        case PM_LayoutHorizontalSpacing: return kBeside;
        case PM_LayoutVerticalSpacing: return kRow;
        case PM_LayoutLeftMargin:
        case PM_LayoutTopMargin:
        case PM_LayoutRightMargin:
        case PM_LayoutBottomMargin: return (o ? bool(o->state & State_Window) : w && w->isWindow()) ? kWindow : kInside;
        case PM_IndicatorWidth:
        case PM_IndicatorHeight:
        case PM_ExclusiveIndicatorWidth:
        case PM_ExclusiveIndicatorHeight: return kTick;
        case PM_CheckBoxLabelSpacing:
        case PM_RadioButtonLabelSpacing: return kTickText;
        case PM_ButtonShiftHorizontal:
        case PM_ButtonShiftVertical:
        case PM_TabBarTabShiftHorizontal:
        case PM_TabBarTabShiftVertical:
        case PM_TabBarTabOverlap:
        case PM_TabBarBaseOverlap:
        case PM_TabBarBaseHeight: return 0;
        case PM_HeaderMargin: return 2;                          // (macOS: 4, more than a row's height leaves)
        case PM_HeaderDefaultSectionSizeVertical: return row_height(w ? w->fontMetrics() : QFontMetrics(QApplication::font()));
        case PM_SliderLength:
        case PM_SliderThickness: return kKnob;
        default: break;
    }
    return QProxyStyle::pixelMetric(m, o, w);
}

// the cross that empties a field, on every platform and in both modes the same
QIcon AppStyle::standardIcon(StandardPixmap which, const QStyleOption* o, const QWidget* w) const {
    if (which != SP_LineEditClearButton) return QProxyStyle::standardIcon(which, o, w);
    QIcon icon;
    for (const int scale : {1, 2, 3}) {
        QPixmap cross(16 * scale, 16 * scale);
        cross.setDevicePixelRatio(scale);
        cross.fill(Qt::transparent);
        QPainter p(&cross);
        p.setRenderHint(QPainter::Antialiasing);
        p.setPen(QPen(QColor(0x88, 0x88, 0x88), 1.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(4.8, 4.8), QPointF(11.2, 11.2)), p.drawLine(QPointF(11.2, 4.8), QPointF(4.8, 11.2));
        icon.addPixmap(cross);
    }
    return icon;
}

int AppStyle::styleHint(StyleHint h, const QStyleOption* o, const QWidget* w, QStyleHintReturn* r) const {
    switch (h) {
        case SH_TabBar_Alignment: return Qt::AlignLeft;
        case SH_FormLayoutFormAlignment: return Qt::AlignLeft | Qt::AlignTop;
        case SH_FormLayoutLabelAlignment: return Qt::AlignLeft;
        case SH_FormLayoutFieldGrowthPolicy: return QFormLayout::AllNonFixedFieldsGrow;
        case SH_SpinBox_ButtonsInsideFrame: return 1;
        case SH_DialogButtonLayout: return QDialogButtonBox::MacLayout;      // Cancel, then what it is about, at the right
        default: return QProxyStyle::styleHint(h, o, w, r);
    }
}

int AppStyle::layoutSpacing(QSizePolicy::ControlType, QSizePolicy::ControlType, Qt::Orientation o, const QStyleOption*, const QWidget*) const {
    return o == Qt::Horizontal ? kBeside : kRow;
}

}  // namespace lamina::app
