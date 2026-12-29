// The look of the app's controls: every button, menu, field, tick, slider, bar, tab and titled box is drawn and measured
// here, and the headings of tables, over the platform's own style (which keeps the rest: scroll bars, pop-up menus, cells). One height, one shape and
// one set of gaps on every platform, in the platform's own colours, light and dark, so whatever stands in one row lines up.
#pragma once
#include <QFontMetrics>
#include <QIcon>
#include <QProxyStyle>

class QApplication;
class QHBoxLayout;
class QRectF;
class QStyleOptionViewItem;
class QVBoxLayout;

namespace lamina::app {

// points; what depends on the letters goes with their height (control_height)
namespace sizes {
inline constexpr int kBeside = 8, kRow = 6;                      // between two controls of a row; between two rows
inline constexpr int kWindow = 14, kInside = 10;                 // the margins of a window; inside a box or a page
inline constexpr int kBetween = 12;                              // between two boxes
inline constexpr int kUnderTitle = 4, kTitleIn = 2;              // from a box's title to its box; where the title starts
inline constexpr int kRound = 6, kBoxRound = 8;                  // corners
inline constexpr int kText = 10, kChevron = 20;                  // from a button's edge to its text; the room of its arrow
inline constexpr int kJoined = 13;                               // from the edge to the text of joined buttons (tabs)
inline constexpr int kCell = 6, kCellChevron = 14;               // in a table's cell: to a menu's text; the room of its arrow
inline constexpr int kField = 8, kSteps = 18;                    // from the edge of a field or a menu to its text; a number's two steps
inline constexpr int kTick = 14, kTickText = 6;                  // a tick or radio button, and from it to its text
inline constexpr int kBar = 8, kGroove = 4, kKnob = 16;          // the thickness of a bar and of a slider's line; its knob
}  // namespace sizes

// The colours of words: what is done, to look out for, wrong or going on. Shown on a dark ground, they are lighter (AppStyle::words)
namespace colours {
inline constexpr char kDone[] = "#2e7d32", kLookOut[] = "#b26a00", kWrong[] = "#c62828", kGoing[] = "#1565c0";
}

// Controls beside each other and under each other, with these gaps wherever they are put (a layout in another one takes over
// that one's gap, across for down).
QHBoxLayout* beside(QWidget* parent = nullptr);
QVBoxLayout* below(QWidget* parent = nullptr);

// how a button stands now
struct Face {
    bool on = false, down = false, hover = false, off = false, focus = false, pale = false;
    bool joined_left = false, joined_right = false;              // to a button of the same row
    bool after_on = false;                                       // the one it joins at its left is on
};

class AppStyle : public QProxyStyle {
public:
    static void put_on(QApplication& app);                       // before the first widget
    static int control_height(const QFontMetrics& fm) { return fm.height() + 8; }
    static int row_height(const QFontMetrics& fm) { return fm.height() + 6; }      // of the rows of tables and lists
    // the labels' column of every form (FormLayout): the longest one behind a tick; a longer label goes on on a next line
    static int label_width(const QFontMetrics& fm) { return sizes::kTick + sizes::kTickText + fm.size(Qt::TextShowMnemonic, "Caustic skeleton").width() + 2; }
    // so wide shows a menu in a table's cell its text (closer to the edge and the arrow than elsewhere)
    static int cell_width(const QFontMetrics& fm, const QString& text) { return fm.horizontalAdvance(text) + sizes::kCell + sizes::kCellChevron + 6; }
    static int cell_margin() { return 4; }                       // from a cell's edge to its text
    static QFont title_font();                                   // of a box's title, and of what else heads something
    static QColor accent(const QPalette& p);                     // what is on or chosen
    static QColor on_accent(const QPalette& p);                  // the text on it
    static void paint_button(QPainter* p, const QRectF& r, const QPalette& pal, const Face& f);
    enum class Way { up, down, right };
    static void chevron(QPainter* p, const QPointF& at, Way way, const QColor& c, double half = 3.5);
    static QColor button_text(const QPalette& pal, const Face& f);
    static QColor words(const QColor& c, const QPalette& p);     // one of the colours above as it reads on this ground (another one: as it is)
    static QPalette letters(QPalette p);                         // ... with a label's colours for words
    static QColor row_text(const QStyleOptionViewItem& o);       // ... in a list's or a table's row, chosen or not
    static QString words_sheet(const char* colour);              // ... as the style sheet of a text
    static void mark_wrong(QWidget* field, bool wrong);          // a field whose text cannot be taken: red
    static bool is_wrong(const QWidget* field);
    static constexpr char kInk[] = "ink";                        // a tick's property: the colour of its words while it is on
    static constexpr char kMain[] = "main";                      // a button's: what its window is for (as the one that Return presses)

    using QProxyStyle::polish;
    void polish(QWidget* w) override;
    void polish(QPalette& p) override;
    void drawItemText(QPainter* p, const QRect& r, int flags, const QPalette& pal, bool on, const QString& text, QPalette::ColorRole ink = QPalette::NoRole) const override;
    void drawPrimitive(PrimitiveElement e, const QStyleOption* o, QPainter* p, const QWidget* w = nullptr) const override;
    void drawControl(ControlElement e, const QStyleOption* o, QPainter* p, const QWidget* w = nullptr) const override;
    void drawComplexControl(ComplexControl c, const QStyleOptionComplex* o, QPainter* p, const QWidget* w = nullptr) const override;
    QSize sizeFromContents(ContentsType t, const QStyleOption* o, const QSize& s, const QWidget* w = nullptr) const override;
    QRect subElementRect(SubElement e, const QStyleOption* o, const QWidget* w = nullptr) const override;
    QRect subControlRect(ComplexControl c, const QStyleOptionComplex* o, SubControl s, const QWidget* w = nullptr) const override;
    SubControl hitTestComplexControl(ComplexControl c, const QStyleOptionComplex* o, const QPoint& at, const QWidget* w = nullptr) const override;
    int pixelMetric(PixelMetric m, const QStyleOption* o = nullptr, const QWidget* w = nullptr) const override;
    int styleHint(StyleHint h, const QStyleOption* o = nullptr, const QWidget* w = nullptr, QStyleHintReturn* r = nullptr) const override;
    QIcon standardIcon(StandardPixmap which, const QStyleOption* o = nullptr, const QWidget* w = nullptr) const override;
    int layoutSpacing(QSizePolicy::ControlType a, QSizePolicy::ControlType b, Qt::Orientation o, const QStyleOption* opt = nullptr,
                      const QWidget* w = nullptr) const override;
};

}  // namespace lamina::app
