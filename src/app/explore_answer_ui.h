// What a click on Explore's map is answered with, under the map: the line of the void chosen with the ways to it, and
// the streams at the point: their line, with the button for what they still need at its end, and their table.
#pragma once
#include <array>
#include <functional>
#include <string>
#include <vector>

#include <QWidget>

class QLabel;
class QPushButton;
class QTableWidget;
class QToolButton;

namespace lamina::app {

class AnswerStrip : public QWidget {
public:
    using Row = std::array<std::string, 5>;             // explore::ClickAnswer's

    explicit AnswerStrip(QWidget* parent = nullptr);
    void set_void(const QString& html, bool chosen = true);      // the void's line ('': none is chosen); not 'chosen': without its buttons
    // the streams' line; 'button': what gets them, at its end ('': nothing to do)
    void say(const QString& html, const QString& button = QString());
    // the answer: the table opens with it, unless it was closed by its cross. No rows (an output without streams): it closes
    void show_streams(const QString& html, const std::vector<Row>& rows);
    void drop_streams();                                // the line and the rows go; an open table stays, so the map keeps its size
    void fold();                                        // the table closes until the next answer (no map on screen, nothing loaded)

    QString text() const;                               // tests: the lines, the button, the rows, whether the table is open
    QString void_text() const;
    QString button_text() const;                        // '' none
    std::vector<Row> rows() const;
    bool table_open() const { return open_; }
    QWidget* widget(const std::string& name) const;     // void_go, void_close_up, answer_button, streams_close, streams_show

    std::function<void()> on_go, on_close_up, on_button;

protected:
    void resizeEvent(QResizeEvent* e) override;

private:
    void arrange(bool let_go = false);

    QWidget *void_row_, *row_;
    QLabel *void_, *text_;
    QPushButton *go_, *close_up_, *button_, *show_;
    QToolButton* cross_;
    QTableWidget* table_;
    bool open_ = false, by_hand_ = false;               // the table; closed by its cross
};

}  // namespace lamina::app
