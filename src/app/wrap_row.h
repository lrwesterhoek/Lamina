// Rows and ticks that go on on a next line where their column is too narrow for them, so the narrowest column of a tab
// is its widest single control and not its longest row. Where there is room they look as a QHBoxLayout and a QCheckBox do.
// The form they stand in: FormLayout.
#pragma once
#include <set>
#include <vector>

#include <QCheckBox>
#include <QFormLayout>
#include <QLayout>
#include <QRadioButton>
#include <QStyleOptionButton>

namespace lamina::app {

// A row of controls (a QHBoxLayout's calls): as many on a line as fit at the size they ask for, the rest under them
class WrapRow : public QLayout {
public:
    explicit WrapRow(QWidget* parent = nullptr);
    ~WrapRow() override;
    void addWidget(QWidget* w, int stretch = 0);     // stretch > 0: takes the room left on its line
    void addStretch(int = 0) {}                      // (a line starts at the left: the room left over is at its end)
    void addSpacing(int px) { spacing_next_ = px; }  // more room before the next control, where they share a line
    void join();                                     // the control added last stays on a line with the next one (a label and its box)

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

private:
    struct Cell {
        QLayoutItem* item;
        int stretch = 0, before = 0;
        bool joined = false;                         // kept with the next cell
    };
    int gap(const Cell& a, const Cell& b, Qt::Orientation o) const;
    int wanted(const Cell& c) const;                 // the width it asks for (a stretched one: its least)
    int arrange(const QRect& r, bool place) const;   // the height the cells take in r's width
    std::vector<Cell> cells_;
    int spacing_next_ = 0;
};

// A form whose rows keep their height when others are hidden. Before Qt 6.8 (Ubuntu 24.04 has 6.4.2) a hidden row kept its
// old place in a form that holds anything that wraps, and gave its height, none, to the row that stands there now: that row
// was gone from the window. Qt also keeps the height for the width of the size hint apart from the one for any other width,
// but the rows' heights only of the last: the hint's own width is never asked
class FormLayout : public QFormLayout {
public:
    using QFormLayout::QFormLayout;
    int heightForWidth(int width) const override { return renew(), QFormLayout::heightForWidth(other(width)); }
    QSize sizeHint() const override { return renew(), QFormLayout::sizeHint(); }
    QSize minimumSize() const override { return renew(), QFormLayout::minimumSize(); }
    void setGeometry(const QRect& r) override {
        renew();
        QFormLayout::setGeometry(QRect(r.x(), r.y(), other(r.width()), r.height()));
    }
    void invalidate() override;

private:
    int other(int width) const { return width == QFormLayout::sizeHint().width() ? width + 1 : width; }
    void renew() const;                              // the rows hidden since the last time: put in afresh, with no place
    mutable bool changed_ = true;
    mutable std::set<const QLayoutItem*> hidden_;    // what the hidden rows hold, put in afresh already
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
