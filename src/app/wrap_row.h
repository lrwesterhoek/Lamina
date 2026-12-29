// Rows and ticks that go on on a next line where their column is too narrow for them, so the narrowest column of a tab
// is its widest single control and not its longest row. Where there is room they look as a QHBoxLayout and a QCheckBox do.
// The form they stand in: FormLayout.
#pragma once
#include <map>
#include <vector>

#include <QCheckBox>
#include <QFontMetrics>
#include <QFormLayout>
#include <QLayout>
#include <QRadioButton>
#include <QStyleOptionButton>

namespace lamina::app {

void grey_with(QWidget* w, QWidget* control);        // 'w' (its label, its … button) is greyed whenever 'control' is

// A row of controls (a QHBoxLayout's calls): as many on a line as fit at the size they ask for, the rest under them. Its menus
// go on to the end of their line, and the controls of lines that start with a label stand under each other
class WrapRow : public QLayout {
public:
    explicit WrapRow(QWidget* parent = nullptr);
    ~WrapRow() override;
    void addWidget(QWidget* w, int stretch = 0);     // stretch > 0: takes the room left on its line
    void addStretch(int = 0) {}                      // (a line starts at the left: the room left over is at its end)
    void addSpacing(int px) { spacing_next_ = px; }  // more room before the next control, where they share a line
    void join();                                     // the control added last stays on a line with the next one (a label and its box: greyed with it)

    void addItem(QLayoutItem* item) override;
    int count() const override { return int(cells_.size()); }
    QLayoutItem* itemAt(int i) const override { return i >= 0 && i < count() ? cells_[size_t(i)].item : nullptr; }
    QLayoutItem* takeAt(int i) override;
    Qt::Orientations expandingDirections() const override { return Qt::Horizontal; }
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize sizeHint() const override;
    QSize minimumSize() const override;
    void setGeometry(const QRect& r) override;
    int first_height(int width) const;               // of its first line

private:
    struct Cell {
        QLayoutItem* item;
        int stretch = 0, before = 0;
        bool joined = false;                         // kept with the next cell
    };
    int gap(const Cell& next, Qt::Orientation o) const;     // before it
    int wanted(const Cell& c) const;                 // the width it asks for (a stretched one: its least)
    static bool fills(const Cell& c);                // a menu: to the end of its line, where nothing is stretched
    int arrange(const QRect& r, bool place, int* first = nullptr) const;     // the height the cells take in r's width
    std::vector<Cell> cells_;
    int spacing_next_ = 0;
};

// The height of the first line of controls of a row (a label's: of its text)
int first_line(QLayoutItem* row, int width);

// The app's form. Its labels stand in one column (AppStyle::label_width), narrower inside a box than beside it, so the fields
// of all boxes and pages start in one line; a longer label goes on on a next line. The middle of a label's first line is that of its
// field's first line, whatever the two are, and it is greyed while no control of its row can be used. A field too wide to stand
// beside its label goes under it
class FormLayout : public QFormLayout {
public:
    explicit FormLayout(QWidget* parent = nullptr);
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize sizeHint() const override;
    QSize minimumSize() const override;
    void setGeometry(const QRect& r) override;
    void invalidate() override;

private:
    struct Row {
        QLayoutItem *label = nullptr, *field = nullptr;          // (null: hidden or none)
        bool whole = false;                                      // the field has no label's column beside it
    };
    std::vector<Row> rows() const;
    bool lone_label(int row) const;
    int arrange(const QRect& r, bool place) const;               // the height the rows take in r's width
    QFontMetrics letters() const;
    int column() const;                                          // the labels' width
    mutable QSize hint_, least_;                                 // (what was worked out since the last change)
    mutable std::map<int, int> heights_;
};

// A tick or a radio button whose text wraps where its column is narrower than the text
template <class Button>
class WrapText : public Button {
public:
    explicit WrapText(const QString& text);
    QSize minimumSizeHint() const override;
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;

protected:
    bool hitButton(const QPoint& at) const override;
    void paintEvent(QPaintEvent* e) override;

private:
    QStyleOptionButton option() const;
    int text_left() const;                           // where the text starts, right of the box
    int text_height(int width) const;
    bool one_line(int width) const { return width >= this->sizeHint().width(); }
};
using WrapCheck = WrapText<QCheckBox>;
using WrapRadio = WrapText<QRadioButton>;

}  // namespace lamina::app
