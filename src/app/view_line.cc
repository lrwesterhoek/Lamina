#include "view_line.h"

#include <QAbstractTextDocumentLayout>
#include <QEvent>
#include <QHelpEvent>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QProgressBar>
#include <QPushButton>
#include <QTextBlock>
#include <QTextCursor>
#include <QTextDocument>
#include <QTextLayout>
#include <QToolTip>

#include <algorithm>

#include "explore_rows.h"
#include "widgets.h"

namespace lamina::app {

namespace {
constexpr int kBeside = 12, kArrow = 16;                      // between the line's parts; the room of a "›"
constexpr int kRunWidth = 420;                             // the progress, its text and Cancel, at most

QColor faded(QColor c, double by) {
    c.setAlphaF(float(c.alphaF() * by));
    return c;
}

// The title: rich text on as many lines as its height holds, the rest cut to "…" with the whole text as the tooltip
class Title : public QLabel {
public:
    using QLabel::QLabel;
    QSize minimumSizeHint() const override { return {0, fontMetrics().lineSpacing()}; }

protected:
    void paintEvent(QPaintEvent*) override {
        QTextDocument doc;
        lay(doc);
        QPainter p(this);
        p.translate(0, std::max(0.0, (height() - doc.size().height()) / 2));
        QAbstractTextDocumentLayout::PaintContext c;
        c.palette.setColor(QPalette::Text, palette().color(QPalette::WindowText));
        doc.documentLayout()->draw(&p, c);
    }
    bool event(QEvent* e) override {
        if (e->type() == QEvent::ToolTip) {
            QTextDocument doc;
            if (lay(doc)) QToolTip::showText(static_cast<QHelpEvent*>(e)->globalPos(), text(), this);
            else QToolTip::hideText();
            return true;
        }
        return QLabel::event(e);
    }

private:
    bool lay(QTextDocument& doc) const {                   // true: cut
        doc.setDefaultFont(font());
        doc.setDocumentMargin(0);
        doc.setHtml(text());
        doc.setTextWidth(width());
        const int lines = std::max(1, height() / fontMetrics().lineSpacing());
        const auto end_of_last = [&]() -> int {            // the last line's end (-1: all of it fits)
            const QTextLayout* l = doc.firstBlock().layout();
            doc.size();                                    // (laid out now)
            if (l->lineCount() <= lines) return -1;
            const QTextLine last = l->lineAt(lines - 1);
            return last.textStart() + last.textLength();
        };
        int at = end_of_last();
        if (at < 0) return false;
        for (; at > 0; at--) {
            QTextCursor c(&doc);
            c.setPosition(at);
            c.movePosition(QTextCursor::End, QTextCursor::KeepAnchor);
            c.removeSelectedText();
            c.insertText(QString::fromUtf8("…"));
            if (end_of_last() < 0) break;
        }
        return true;
    }
};
}  // namespace

// A button of the line, drawn alike on every platform: alone, or joined to the ones beside it
class LineButton : public QPushButton {
public:
    LineButton(const QString& text, QWidget* parent) : QPushButton(text, parent) {
        setFocusPolicy(Qt::TabFocus);                      // (a click leaves the arrow keys to the slices)
        setAttribute(Qt::WA_Hover);
    }
    bool first = true, last = true;
    bool here = false;                                     // the step shown: bold, no button
    bool pale = false;
    QSize sizeHint() const override {
        QFont f = font();
        f.setBold(f.bold() || here);
        const QFontMetrics fm(f);
        return {fm.horizontalAdvance(text()) + (here ? 2 : 20), fm.height() + 10};
    }
    QSize minimumSizeHint() const override { return sizeHint(); }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QPalette& pal = palette();
        QColor ink = pal.color(QPalette::ButtonText);
        if (here) {
            QFont f = font();
            f.setBold(true);
            p.setFont(f);
            p.setPen(pal.color(QPalette::Active, QPalette::WindowText));
            p.drawText(rect(), Qt::AlignCenter, text());
            return;
        }
        const QColor edge = faded(pal.color(QPalette::Active, QPalette::WindowText), pale ? 0.2 : 0.4);
        QRectF r = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
        if (!first) r.setLeft(-12);                        // (drawn beyond the edge that joins the next one)
        if (!last) r.setRight(width() + 12);
        QPainterPath path;
        path.addRoundedRect(r, 5, 5);
        QColor fill = isChecked() ? pal.color(QPalette::Highlight) : pal.color(QPalette::Active, QPalette::Button);
        if (!isChecked() && isEnabled() && isDown()) fill = fill.darker(125);
        else if (!isChecked() && isEnabled() && underMouse()) fill = fill.lighter(fill.lightness() > 128 ? 104 : 125);
        p.fillPath(path, fill);
        p.setPen(QPen(edge, 1));
        p.drawPath(path);
        if (!first) p.drawLine(QPointF(0.5, 1), QPointF(0.5, height() - 1));
        if (hasFocus()) {
            p.setPen(QPen(isChecked() ? pal.color(QPalette::HighlightedText) : pal.color(QPalette::Highlight), 1.5));
            p.drawRoundedRect(QRectF(rect()).adjusted(3, 3, -3, -3), 3, 3);
        }
        if (isChecked()) ink = pal.color(QPalette::HighlightedText);
        p.setPen(pale ? faded(ink, 0.55) : ink);
        p.drawText(rect(), Qt::AlignCenter, text());
    }
};

ViewLine::ViewLine(QWidget* parent) : QWidget(parent) {
    QSizePolicy sp(QSizePolicy::Preferred, QSizePolicy::Fixed);
    sp.setHeightForWidth(true);
    setSizePolicy(sp);
    for (size_t k = 0; k < views_.size(); k++) {
        auto* b = views_[k] = new LineButton(kPictureNames[k], this);
        b->setCheckable(true);
        b->first = k == 0, b->last = k + 1 == views_.size();
        connect(b, &QPushButton::clicked, this, [this, b, k] {
            b->setChecked(!b->isChecked());                // (set_shown says which one is down)
            if (on_view) on_view(Picture(k));
        });
    }
    views_[0]->setChecked(true);
    title_ = new Title("", this);
    title_->setTextFormat(Qt::RichText);
    more_ = new LineButton(QString::fromUtf8("…"), this);
    menu_ = new QMenu(more_);
    more_->setMenu(menu_);
    more_->hide();
    bar_ = new QProgressBar(this);
    bar_->setTextVisible(false);
    bar_->setMaximumHeight(10);
    text_ = new ElidedLabel;
    text_->setParent(this);
    cancel_ = new QPushButton("Cancel", this);
    cancel_->setFocusPolicy(Qt::TabFocus);
    connect(cancel_, &QPushButton::clicked, this, [this] {
        if (on_cancel) on_cancel();
    });
    for (QWidget* w : std::initializer_list<QWidget*>{bar_, text_, cancel_}) w->hide();
}

void ViewLine::set_shown(Picture p) {
    for (size_t k = 0; k < views_.size(); k++) views_[k]->setChecked(k == size_t(p));
}

void ViewLine::set_why(Picture p, const std::string& why) { set_use(views_[size_t(p)], true, why); }

void ViewLine::set_steps(const std::vector<Step>& steps, int at) {
    if (steps == steps_ && at == at_) return;
    steps_ = steps, at_ = at;
    while (step_buttons_.size() < steps_.size()) {
        const int k = int(step_buttons_.size());
        auto* b = new LineButton("", this);
        connect(b, &QPushButton::clicked, this, [this, k] {
            if (on_step) on_step(k);
        });
        b->hide();
        step_buttons_.push_back(b);
    }
    for (size_t k = 0; k < step_buttons_.size(); k++) {
        auto* b = step_buttons_[k];
        const bool is = k < steps_.size();
        b->here = int(k) == at_, b->pale = int(k) > at_;
        b->setText(is ? qs(steps_[k].text) : "");
        b->setToolTip(is ? qs(steps_[k].tip) : "");
        b->setEnabled(is && !b->here);
        b->update();
    }
    arrange();
}

void ViewLine::set_run(const std::optional<Run>& r) {
    const bool was = run_.has_value();
    run_ = r;
    if (run_) {
        text_->set_full_text(qs(run_->text));
        bar_->setRange(0, std::max(0, run_->total));
        if (run_->total > 0) bar_->setValue(run_->done);
        cancel_->setEnabled(run_->can_cancel);
    } else {
        cancel_->setEnabled(false);
    }
    if (was != run_.has_value()) arrange();
}

QWidget* ViewLine::widget(const std::string& name) const {
    for (size_t k = 0; k < views_.size(); k++)
        if (name == std::string("view_") + kPictureKeys[k]) return views_[k];
    if (name == "cancel") return cancel_;
    if (name.rfind("step_", 0) == 0) {
        const size_t k = size_t(std::atoi(name.c_str() + 5));
        return k < steps_.size() ? step_buttons_[k] : nullptr;
    }
    return nullptr;
}

boost::json::object ViewLine::dump() const {
    boost::json::object d, grey;
    boost::json::array views;
    for (size_t k = 0; k < views_.size(); k++) {
        views.push_back(boost::json::array{ss(views_[k]->text()), ss(views_[k]->toolTip())});
        if (views_[k]->isChecked()) d["view"] = kPictureKeys[k];
        if (!views_[k]->isEnabled()) grey[kPictureKeys[k]] = ss(views_[k]->toolTip());
    }
    d["views"] = views, d["greyed"] = grey;
    boost::json::array steps, tips, line, menu;
    for (const auto& s : steps_) steps.emplace_back(s.text), tips.emplace_back(s.tip);
    for (const auto& s : on_line_) line.emplace_back(s);
    for (const QAction* a : menu_->actions()) menu.emplace_back(ss(a->text()));
    d["steps"] = steps, d["tips"] = tips, d["at"] = steps_.empty() ? 0 : at_;
    d["line"] = line, d["menu"] = menu;
    d["run"] = run_ ? boost::json::value(run_->text) : boost::json::value(nullptr);
    d["one_row"] = one_row(width()), d["height"] = height(), d["least"] = minimumSizeHint().width();
    return d;
}

int ViewLine::buttons_width() const {
    int w = 0;
    for (const auto* b : views_) w += b->sizeHint().width();
    return w;
}

int ViewLine::button_height() const { return std::max(views_[0]->sizeHint().height(), cancel_->sizeHint().height()); }

int ViewLine::least_steps() const {
    QFont f = font();
    f.setBold(true);
    return more_->sizeHint().width() + kArrow + QFontMetrics(f).horizontalAdvance(QString::fromUtf8("points ×88.8")) + 2;
}

QSize ViewLine::minimumSizeHint() const {
    const int w = buttons_width() + kBeside + least_steps();
    return {w, heightForWidth(w)};
}

// room for four steps and some words of the title beside the buttons
bool ViewLine::one_row(int w) const {
    return w >= buttons_width() + 2 * kBeside + fontMetrics().averageCharWidth() * 75;
}

int ViewLine::heightForWidth(int w) const {
    const int text = fontMetrics().lineSpacing();
    return one_row(w) ? std::max(button_height(), 2 * text) : button_height() + 4 + text;
}

void ViewLine::resizeEvent(QResizeEvent*) { arrange(); }

void ViewLine::changeEvent(QEvent* e) {
    QWidget::changeEvent(e);
    if (e->type() == QEvent::FontChange || e->type() == QEvent::StyleChange) updateGeometry(), arrange();
}

void ViewLine::arrange() {
    if (!cancel_) return;
    const bool one = one_row(width());
    const int h = one ? height() : button_height(), left = buttons_width() + kBeside;
    int x = 0;
    for (auto* b : views_) {
        const QSize s = b->sizeHint();
        b->setGeometry(x, (h - s.height()) / 2, s.width(), s.height());
        x += s.width();
    }
    for (QWidget* w : std::initializer_list<QWidget*>{bar_, text_, cancel_}) w->setVisible(run_.has_value());
    const int most = std::max(0, width() - left - (one ? kBeside + fontMetrics().averageCharWidth() * 25 : 0));
    int taken = 0;                                         // by what stands at the right
    if (run_) {
        for (auto* b : step_buttons_) b->hide();
        more_->hide();
        arrows_.clear(), on_line_.clear();
        taken = std::min(most, kRunWidth);
        const QSize c = cancel_->sizeHint();
        const int from = width() - taken, bar = std::clamp((taken - c.width()) / 4, 24, 90);
        cancel_->setGeometry(width() - c.width(), (h - c.height()) / 2, c.width(), c.height());
        bar_->setGeometry(from, (h - 10) / 2, bar, 10);
        text_->setGeometry(from + bar + 8, 0, std::max(0, taken - bar - c.width() - 16), h);
    } else {
        place_steps(QRect(width() - most, 0, most, h));
        if (!on_line_.empty()) {
            int first = width();
            for (auto* b : step_buttons_)
                if (!b->isHidden()) first = std::min(first, b->x());
            if (!more_->isHidden()) first = std::min(first, more_->x());
            taken = width() - first;
        }
    }
    if (one) title_->setGeometry(left, 0, std::max(0, width() - left - (taken ? taken + kBeside : 0)), height());
    else title_->setGeometry(0, h + 4, width(), std::max(0, height() - h - 4));
    update();
}

void ViewLine::place_steps(const QRect& r) {
    arrows_.clear(), on_line_.clear();
    const int n = int(steps_.size());
    // the steps on the line (-1: the menu of the others): all of up to four, else the ends and the one shown, fewer
    // where they do not fit
    std::vector<std::vector<int>> ways;
    if (n > 0) {
        std::vector<int> all;
        for (int k = 0; k < n; k++) all.push_back(k);
        if (n <= 4) ways.push_back(all);
        for (const std::vector<int>& keep : std::vector<std::vector<int>>{{0, at_ - 1, at_, n - 1}, {0, at_, n - 1}, {0, at_}, {at_}}) {
            std::vector<int> way;
            for (int k = 0; k < n; k++) {
                if (std::find(keep.begin(), keep.end(), k) != keep.end()) way.push_back(k);
                else if (way.empty() || way.back() != -1) way.push_back(-1);
            }
            if (std::count(way.begin(), way.end(), -1) > 1) {      // one "…": before the step shown
                std::vector<int> once;
                for (int k : way)
                    if (k != -1 || std::find(once.begin(), once.end(), -1) == once.end()) once.push_back(k);
                way = once;
            }
            ways.push_back(way);
        }
    }
    auto size_of = [&](int k) { return (k < 0 ? more_ : step_buttons_[size_t(k)])->sizeHint(); };
    auto wide = [&](const std::vector<int>& way) {
        int w = way.empty() ? 0 : kArrow * int(way.size() - 1);
        for (int k : way) w += size_of(k).width();
        return w;
    };
    std::vector<int> way;
    for (const auto& w : ways) {
        way = w;
        if (wide(w) <= r.width()) break;
    }
    for (auto* b : step_buttons_) b->hide();
    more_->setVisible(std::find(way.begin(), way.end(), -1) != way.end());
    menu_->clear();
    for (int k = 0; k < n; k++)
        if (std::find(way.begin(), way.end(), k) == way.end()) {
            QAction* a = menu_->addAction(qs(steps_[size_t(k)].text));
            a->setToolTip(qs(steps_[size_t(k)].tip));
            connect(a, &QAction::triggered, this, [this, k] {
                if (on_step) on_step(k);
            });
        }
    menu_->setToolTipsVisible(true);
    int x = r.right() + 1 - wide(way);
    for (size_t i = 0; i < way.size(); i++) {
        LineButton* b = way[i] < 0 ? more_ : step_buttons_[size_t(way[i])];
        const QSize s = size_of(way[i]);
        if (i) arrows_.push_back(QPoint(x - kArrow, r.top()));
        b->setGeometry(x, r.top() + (r.height() - s.height()) / 2, s.width(), s.height());
        b->show();
        on_line_.push_back(ss(b->text()));
        x += s.width() + kArrow;
    }
}

void ViewLine::paintEvent(QPaintEvent*) {
    if (arrows_.empty()) return;
    QPainter p(this);
    p.setPen(faded(palette().color(QPalette::WindowText), 0.6));
    const int h = one_row(width()) ? height() : button_height();
    for (const QPoint& a : arrows_) p.drawText(QRect(a, QSize(kArrow, h)), Qt::AlignCenter, QString::fromUtf8("›"));
}

}  // namespace lamina::app
