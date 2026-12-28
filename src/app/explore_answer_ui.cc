#include "explore_answer_ui.h"

#include <QFontMetrics>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QResizeEvent>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>

namespace lamina::app {

namespace {
constexpr int kRowsShown = 3;                           // of the table; more of them scroll
}

AnswerStrip::AnswerStrip(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(4);
    auto line = [&](QWidget*& row, QLabel*& text) {
        row = new QWidget;
        auto* h = new QHBoxLayout(row);
        h->setContentsMargins(0, 0, 0, 0);
        text = new QLabel;
        text->setWordWrap(true);
        h->addWidget(text, 1);
        v->addWidget(row);
        return h;
    };
    auto* h = line(void_row_, void_);
    go_ = new QPushButton("Go to its centre");
    close_up_ = new QPushButton("Close up");
    h->addWidget(go_);
    h->addWidget(close_up_);
    h = line(row_, text_);
    button_ = new QPushButton;
    show_ = new QPushButton("Show table");
    cross_ = new QToolButton;
    cross_->setText(QString::fromUtf8("✕"));
    cross_->setToolTip("Close the table");
    cross_->setAutoRaise(true);
    h->addWidget(button_);
    h->addWidget(show_);
    h->addWidget(cross_);
    for (QWidget* w : {static_cast<QWidget*>(go_), static_cast<QWidget*>(close_up_), static_cast<QWidget*>(button_),
                       static_cast<QWidget*>(show_), static_cast<QWidget*>(cross_)})
        w->setFocusPolicy(Qt::TabFocus);                // (the arrow keys stay the map's after a press)
    const int least = go_->sizeHint().height();         // (a line is as high with its buttons as without)
    void_row_->setMinimumHeight(least);
    row_->setMinimumHeight(least);

    table_ = new QTableWidget(0, 5);
    table_->setHorizontalHeaderLabels({"stream", QString::fromUtf8("ρ/ρ̄"), "v (km/s)", "|v|", "came from q (Mpc)"});
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    auto* hdr = table_->horizontalHeader();
    hdr->setSectionResizeMode(QHeaderView::ResizeToContents);
    hdr->setSectionResizeMode(4, QHeaderView::Stretch);      // 'came from q': three coordinates
    const QFontMetrics fm = hdr->fontMetrics();
    hdr->setMinimumSectionSize(fm.horizontalAdvance(QString::fromUtf8("ρ/ρ̄")) + 3 * fm.averageCharWidth());
    const int row = fm.height() + 8;
    table_->verticalHeader()->setMinimumSectionSize(row);
    table_->verticalHeader()->setDefaultSectionSize(row);
    table_->setFixedHeight(hdr->sizeHint().height() + kRowsShown * row + 2 * table_->frameWidth());
    v->addWidget(table_);
    v->addStretch(1);

    connect(go_, &QPushButton::clicked, this, [this] { if (on_go) on_go(); });
    connect(close_up_, &QPushButton::clicked, this, [this] { if (on_close_up) on_close_up(); });
    connect(button_, &QPushButton::clicked, this, [this] { if (on_button) on_button(); });
    connect(cross_, &QToolButton::clicked, this, [this] {
        by_hand_ = true;
        fold();
    });
    connect(show_, &QPushButton::clicked, this, [this] {
        by_hand_ = false;
        open_ = true;
        arrange();
    });
    set_void("");
    say("");
}

void AnswerStrip::set_void(const QString& html, bool chosen) {
    void_->setText(html);
    go_->setVisible(chosen), close_up_->setVisible(chosen);
    arrange();
}

void AnswerStrip::say(const QString& html, const QString& button) {
    text_->setText(html);
    button_->setText(button);
    table_->setRowCount(0);
    arrange();
}

void AnswerStrip::show_streams(const QString& html, const std::vector<Row>& rows) {
    say(html);
    for (size_t k = 0; k < rows.size(); k++) {
        table_->insertRow(int(k));
        for (size_t c = 0; c < rows[k].size(); c++)
            table_->setItem(int(k), int(c), new QTableWidgetItem(QString::fromStdString(rows[k][c])));
    }
    if (rows.empty()) {
        fold();
        return;
    }
    open_ = open_ || !by_hand_;
    arrange();
}

void AnswerStrip::drop_streams() { say(""); }

void AnswerStrip::fold() {
    open_ = false;
    arrange(true);
}

// The rows that say something, and one in any case: the map keeps its height at the first click. A line that goes
// leaves its room, so that clicks inside and beside a void do not make the map jump, until the table closes ('let_go')
void AnswerStrip::arrange(bool let_go) {
    const bool has_void = !void_->text().isEmpty(), asked = !button_->text().isEmpty();
    void_row_->setVisible(has_void);
    button_->setVisible(asked);
    show_->setVisible(!open_ && table_->rowCount() > 0);
    cross_->setVisible(open_);
    table_->setVisible(open_);
    row_->setVisible(open_ || asked || !text_->text().isEmpty() || !has_void);
    layout()->activate();
    const int need = layout()->hasHeightForWidth() ? layout()->heightForWidth(width()) : layout()->sizeHint().height();
    setMinimumHeight(let_go ? need : std::max(minimumHeight(), need));
}

void AnswerStrip::resizeEvent(QResizeEvent* e) {
    QWidget::resizeEvent(e);
    if (e->size().width() != e->oldSize().width()) arrange(true);      // (the lines wrap at another place)
}

QString AnswerStrip::text() const { return text_->text(); }
QString AnswerStrip::void_text() const { return void_->text(); }
QString AnswerStrip::button_text() const { return button_->text(); }

std::vector<AnswerStrip::Row> AnswerStrip::rows() const {
    std::vector<Row> out(size_t(table_->rowCount()));
    for (size_t k = 0; k < out.size(); k++)
        for (size_t c = 0; c < out[k].size(); c++) out[k][c] = table_->item(int(k), int(c))->text().toStdString();
    return out;
}

QWidget* AnswerStrip::widget(const std::string& name) const {
    if (name == "void_go") return go_;
    if (name == "void_close_up") return close_up_;
    if (name == "answer_button") return button_;
    if (name == "streams_close") return cross_;
    if (name == "streams_show") return show_;
    return nullptr;
}

}  // namespace lamina::app
