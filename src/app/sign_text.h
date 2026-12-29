// Messages that start with a sign ('✖  …', jobqueue::check_icon): the signs under each other and the texts too, however
// wide a sign is, and what does not fit on a line goes on under the text. In a label (SignLabel) and in a list (SignRows).
#pragma once
#include <algorithm>
#include <cmath>

#include <QApplication>
#include <QEvent>
#include <QLabel>
#include <QPainter>
#include <QStyledItemDelegate>
#include <QTextLayout>

#include "app_style.h"

namespace lamina::app {

inline const QString& all_signs() {
    static const QString signs = QString::fromUtf8("✖✔⚠ℹ→○▶■⤼");
    return signs;
}
// the letters before the text ('✖  ' 3, '○ ' 2); 0: the line has no sign
inline int sign_length(const QString& line) {
    if (line.size() < 2 || line[1] != ' ' || !all_signs().contains(line[0])) return 0;
    int n = 2;
    while (n < line.size() && line[n] == ' ') n++;
    return n;
}
inline int widest_sign(const QFontMetrics& fm) {
    int widest = 0;
    for (const QChar c : all_signs()) widest = std::max(widest, fm.horizontalAdvance(c));
    return widest;
}
inline int sign_width(const QFontMetrics& fm) { return widest_sign(fm) + sizes::kTickText; }

// a line's colour, as the Checks list has it
inline QColor sign_colour(const QChar sign) {
    const QString known = QString::fromUtf8("✖⚠✔");
    const char* const colour[] = {colours::kWrong, colours::kLookOut, colours::kDone};
    const auto at = known.indexOf(sign);
    return at < 0 ? QColor("gray") : QColor(colour[at]);
}

class SignLabel : public QLabel {
public:
    void say(const QString& lines) {
        said_ = lines;
        const QStringList all = lines.split('\n');
        if (std::none_of(all.begin(), all.end(), [](const QString& l) { return sign_length(l) > 0; })) {
            setTextFormat(Qt::PlainText);
            return setText(lines);
        }
        // (a line without a sign beside the table: in it, its words would push the texts away from the signs)
        const QString open = "<table width=\"100%\" cellspacing=\"0\" cellpadding=\"0\">";
        QString html;
        bool in = false;
        for (const QString& l : all) {
            const int n = sign_length(l);
            if (n > 0 && !in) html += open;
            if (!n && in) html += "</table>";
            in = n > 0;
            html += in ? QString("<tr style=\"color: %4\"><td width=\"%1\" align=\"center\">%2</td><td style=\"padding-left: %5px\">%3</td></tr>")
                             .arg(QString::number(widest_sign(fontMetrics())), QString(l[0]), l.mid(n).toHtmlEscaped(), AppStyle::words(sign_colour(l[0]), QApplication::palette()).name(),
                                  QString::number(sizes::kTickText))
                       : open + "<tr><td>" + l.toHtmlEscaped() + "</td></tr></table>";
        }
        setTextFormat(Qt::RichText);
        setText(html + (in ? "</table>" : ""));
    }
    const QString& said() const { return said_; }

protected:
    void changeEvent(QEvent* e) override {
        QLabel::changeEvent(e);
        if (e->type() == QEvent::PaletteChange && !said_.isEmpty()) say(QString(said_));      // (the window turned dark or light)
    }

private:
    QString said_;
};
// what a label says, without how it is laid out
inline QString said(const QLabel* l) {
    const auto* signs = dynamic_cast<const SignLabel*>(l);
    return signs ? signs->said() : l->text();
}

// The rows of a list; some words of a row can be a link (check_list.h)
class SignRows : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;
    static constexpr int kLinkAt = Qt::UserRole, kLinkLength = Qt::UserRole + 1, kLinkTo = Qt::UserRole + 2;

    // a row's text as it is drawn, at 'at' of the viewport (the first 'sign' letters stand before it)
    struct Laid {
        int sign;
        QTextLayout text;
        QPointF at;
        double height = 0;
        explicit Laid(const QStyleOptionViewItem& o) : sign(sign_length(o.text)), text(o.text.mid(sign), o.font) {
            const QWidget* w = o.widget;
            const QStyle* style = w ? w->style() : QApplication::style();
            const int margin = style->pixelMetric(QStyle::PM_FocusFrameHMargin, nullptr, w) + 1;
            const QRectF room = style->subElementRect(QStyle::SE_ItemViewItemText, &o, w).adjusted(margin + (sign ? sign_width(o.fontMetrics) : 0), 0, -margin, 0);
            QTextOption opt(Qt::AlignLeft);
            opt.setWrapMode(o.features & QStyleOptionViewItem::WrapText ? QTextOption::WordWrap : QTextOption::ManualWrap);
            text.setTextOption(opt);
            text.beginLayout();
            for (QTextLine line = text.createLine(); line.isValid(); line = text.createLine()) {
                line.setLineWidth(std::max(1.0, room.width()));
                line.setPosition({0, height});
                height += line.height();
            }
            text.endLayout();
            at = {room.left(), room.top() + std::max(0.0, (room.height() - height) / 2)};
        }
    };
    QStyleOptionViewItem ready(const QStyleOptionViewItem& option, const QModelIndex& ix) const {
        QStyleOptionViewItem o = option;
        initStyleOption(&o, ix);
        return o;
    }
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& ix) const override {
        const QStyleOptionViewItem o = ready(option, ix);
        QSize s = QStyledItemDelegate::sizeHint(option, ix);
        if (const int sign = sign_length(o.text)) s.rwidth() += std::max(0, sign_width(o.fontMetrics) - o.fontMetrics.horizontalAdvance(o.text.left(sign))) + 1;
        // (without a width to wrap at: on one line)
        if ((o.features & QStyleOptionViewItem::WrapText) && o.rect.isValid()) s.setHeight(std::max(s.height(), int(std::ceil(Laid(o).height))));
        return s;
    }
    void paint(QPainter* p, const QStyleOptionViewItem& option, const QModelIndex& ix) const override {
        QStyleOptionViewItem o = ready(option, ix);
        const Laid l(o);
        const QString sign = o.text.left(l.sign ? 1 : 0);
        o.text.clear();                                          // (the row's own look: selected, focused)
        (o.widget ? o.widget->style() : QApplication::style())->drawControl(QStyle::CE_ItemViewItem, &o, p, o.widget);
        const bool chosen = o.state & QStyle::State_Selected;
        QList<QTextLayout::FormatRange> links;
        if (!ix.data(kLinkTo).toString().isEmpty()) {
            QTextLayout::FormatRange link;
            link.start = ix.data(kLinkAt).toInt() - l.sign, link.length = ix.data(kLinkLength).toInt();
            link.format.setFontUnderline(true);
            // (macOS gives lists, and windows behind another one, a blue that is hard to read on black)
            if (!chosen) link.format.setForeground(QApplication::palette().brush(QPalette::Active, QPalette::Link));
            links << link;
        }
        p->save();
        p->setFont(o.font);
        p->setPen(AppStyle::row_text(o));
        if (l.sign && l.text.lineCount())                        // (the signs over each other's middle)
            p->drawText(l.at + QPointF((widest_sign(o.fontMetrics) - o.fontMetrics.horizontalAdvance(sign)) / 2.0 - sign_width(o.fontMetrics), l.text.lineAt(0).ascent()), sign);
        l.text.draw(p, l.at, links);
        p->restore();
    }
};

}  // namespace lamina::app
