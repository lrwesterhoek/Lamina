// The app's own small widgets and widget helpers: the run tabs' choice
// rows, folding groups, grey notes, the tick-box delegate and the form helpers. No moc: a widget's "signal" is a list
// of callbacks (on_changed, on_opened).
#pragma once
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QGroupBox>
#include <QLabel>
#include <QStyledItemDelegate>
#include <QTabWidget>
#include <QWidget>

#include <boost/json.hpp>

#include "text.h"

class QButtonGroup;
class QComboBox;
class QFormLayout;
class QGridLayout;
class QHBoxLayout;
class QVBoxLayout;
class QLayout;
class QLineEdit;
class QListWidget;
class QRadioButton;
class QScrollArea;
class QSettings;
class QCheckBox;
class QSpinBox;
class QTableWidget;
class QToolButton;

namespace lamina::app {

class WrapRow;                                          // (wrap_row.h)
using Callbacks = std::vector<std::function<void()>>;
void emit_all(const Callbacks& cbs);

inline constexpr int kWideComboPx = 300;
inline constexpr const char* kOpenKey = "open_sections";
// a section's state among those the settings keep, by its key; without settings: dflt
bool section_open(QSettings* settings, const std::string& key, bool dflt);
void keep_section(QSettings* settings, const std::string& key, bool open);
inline const int kGridPresets[] = {512, 1024, 2048, 4096};

// A question in a window with the app's own buttons; 'yes' says what it does. Return presses the other one where something
// would be lost
enum class Return { yes, no };
bool question(QWidget* owner, const QString& title, const QString& text, const QString& yes, Return presses, const QString& no = "Cancel");
// ... where Cancel (none) is another answer than 'no'
std::optional<bool> question_or_cancel(QWidget* owner, const QString& title, const QString& text, const QString& yes, Return presses, const QString& no);
void tell(QWidget* owner, const QString& title, const QString& text);       // ... with nothing to choose
QString ask_text(QWidget* owner, const QString& title, const QString& what, const QString& yes);       // a name, say; "": cancelled

QLayout* flush(QLayout* layout);
QVBoxLayout* boxes(QWidget* parent = nullptr);          // a page: its boxes under each other
QGroupBox* group(const QString& title);                 // a titled group with a form (form_of)
QFormLayout* form_of(QWidget* w);
void set_tip(QWidget* w, const std::string& text);

struct FieldGrid {
    QGridLayout* grid;
    std::map<std::string, QCheckBox*> checks;
};
FieldGrid field_grid(const std::vector<std::pair<std::string, std::string>>& names_labels, int columns,
                     const std::function<void()>& changed);

struct GridRow {
    WrapRow* row;
    QLineEdit* size;
    QLabel* label;
    std::vector<QToolButton*> presets;
};
GridRow grid_row(QWidget* parent, const std::function<void()>& changed, const QString& cells = QString::fromUtf8("³ cells"));

QHBoxLayout* button_row(const std::vector<QWidget*>& buttons, bool stretch = true, QWidget* field = nullptr);
WrapRow* wrap_row(const std::vector<QWidget*>& controls, QWidget* field = nullptr);    // as button_row, on more lines if need be
QHBoxLayout* dir_row(QLineEdit* edit, const std::function<void()>& on_browse);
QFont mono();
QLabel* note(const QString& text = QString());
QScrollArea* scroll(QWidget* inner);
// only the page shown counts for the tab widget's size (otherwise its widest and tallest page's)
void size_by_current_page(QTabWidget* tabs);
// The pages of a tab bar in a box as high as the page shown (Qt's is as high as the highest)
class PagesBox : public QTabWidget {
public:
    explicit PagesBox(QWidget* parent = nullptr);
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
};
// a list as tall as its rows, from 'least' to 'most' rows (more scroll)
void fit_rows(QListWidget* list, int least, int most);
// the left panel's forms: the fields fill their row on every platform, and one too wide to stand beside its label goes
// under it (a window of its own is wide enough: its forms only grow, with grow_fields)
void fit_forms(QWidget* root);
void grow_fields(QWidget* root);
// the sizes worked out so far forgotten, down to the last control: a page not shown yet keeps the ones it was built with
// (Qt lays out only what is shown), and the tabs share the widest page's minimum
void forget_sizes(QWidget* root);
QListWidget* checkable(QListWidget* view);
void checkable_view(QWidget* view);                     // a list or table: CheckDelegate
void say_empty(QListWidget* list, const QString& text); // grey, in the middle, while it has no rows
void line_up_right(QTableWidget* table, const std::vector<int>& columns);        // the headings of these while the table is empty
std::string state_text(int64_t chunks, bool merged, int64_t of = 0);      // of: how many chunks there are to be
int64_t to_int(const QString& text);                    // 0 when not a number

// One choice among a few, as radio buttons in a row (or a column); the first ticked at the start.
class ChoiceRadios : public QWidget {
public:
    struct Choice {
        std::string key;
        QString text, tip;
    };
    explicit ChoiceRadios(const std::vector<Choice>& choices, bool vertical = false);
    std::string value() const;
    void set_value(const std::string& key);
    QRadioButton* button(const std::string& key) const;
    // a choice of some jobs only: hidden for the others, which fall back to the first, or to 'instead' until it is back
    void offer(const std::string& key, bool on, const std::string& instead = "");
    const std::vector<QRadioButton*>& radios() const { return radios_; }
    Callbacks on_changed;

private:
    QButtonGroup* group_;
    std::vector<QRadioButton*> radios_;
    std::vector<std::string> keys_;
    std::string withdrawn_;            // the choice that 'instead' stands for
};

// A one-line label that never widens its form: its text cut with '…' at the width it is given (the whole text its
// tooltip).
class ElidedLabel : public QLabel {
public:
    explicit ElidedLabel(const QString& text = QString(), Qt::TextElideMode where = Qt::ElideRight, bool grey = true);
    void set_full_text(const QString& text);
    const QString& full_text() const { return full_; }
    void set_link(const QString& to);                // the text is a link until it says something else
    bool is_link() const { return !link_.isEmpty(); }

protected:
    void resizeEvent(QResizeEvent* e) override;

private:
    void elide();
    QString full_, link_;
    Qt::TextElideMode where_;
};

// A group that folds to one line: an arrow, its title and a summary of what it holds; a click anywhere on that line opens it.
// The frame is that of its body: none while it is folded.
class Collapsible : public QGroupBox {
public:
    Collapsible(const QString& title, const std::string& key, QSettings* settings,
                std::function<std::string()> summary, bool start_open = false);
    bool is_open() const;
    void set_open(bool on);
    void update_summary();
    std::string summary_text() const { return summary_text_; }
    QFormLayout* form() const { return form_; }
    QWidget* body() const { return body_; }
    QToolButton* arrow() const { return arrow_; }
    std::vector<std::function<void(bool)>> on_opened;
    QSize minimumSizeHint() const override { return QWidget::minimumSizeHint(); }

protected:
    // (a group box that draws no frame and keeps no room for its title)
    void paintEvent(QPaintEvent*) override {}
    void resizeEvent(QResizeEvent* e) override { QWidget::resizeEvent(e); }
    void changeEvent(QEvent* e) override { QWidget::changeEvent(e); }
    void mousePressEvent(QMouseEvent* e) override;

private:
    void show_body(bool on);
    void toggled(bool on);
    std::string key_;
    QSettings* settings_;
    std::function<std::string()> summary_;
    std::string summary_text_;
    QToolButton* arrow_;
    ElidedLabel* summary_label_;
    QWidget* body_;
    QFormLayout* form_;
};

// A grey note that wraps, as a form row of its own: exactly the height of its lines at the width it is given.
class FormNote : public QLabel {
public:
    explicit FormNote(const QString& text = QString());
    QSize sizeHint() const override;

protected:
    void resizeEvent(QResizeEvent* e) override;

private:
    int width_ = -1;
};

// A number whose lowest setting is Automatic, and beside it a grey note (what Automatic gives the job now, or why the
// value is not passed). Values are json (null: Automatic), as the job's overrides hold them.
class AutoRow : public QWidget {
public:
    AutoRow(int least, int most);
    AutoRow();                                      // a few choices instead of a number: set_choices
    QWidget* control() const;
    boost::json::value value() const;
    void set_value(const boost::json::value& v);    // the value shown already leaves the box alone
    void set_choices(const std::vector<std::pair<boost::json::value, std::string>>& choices);    // (the first is Automatic)
    void set_note(const QString& text);
    Callbacks on_changed;

private:
    QSpinBox* spin_ = nullptr;
    QComboBox* combo_ = nullptr;
    FormNote* note_;
    std::vector<boost::json::value> values_{nullptr};
};

// The rows of a checkable list or table: its coloured ones greyed with the list
class CheckDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

protected:
    void initStyleOption(QStyleOptionViewItem* option, const QModelIndex& index) const override;
};

// ... with what a row says in columns: a snapshot's number, its redshift (right-aligned) and what it has on the disk
class SnapRows : public CheckDelegate {
public:
    using CheckDelegate::CheckDelegate;
    static constexpr int kParts = Qt::UserRole + 2;       // the three of them, a list of texts
    void paint(QPainter* p, const QStyleOptionViewItem& option, const QModelIndex& ix) const override;
};

// a stack of pages as big as the page shown: the others hidden in a column (a QStackedWidget is as big as its biggest
// page: its layout's height for a width asks every page, whatever their size policies), so a short page leaves no empty
// room under it
class PageStack : public QWidget {
public:
    explicit PageStack(QWidget* parent = nullptr);
    void addWidget(QWidget* page);
    void setCurrentIndex(int i);
    int currentIndex() const { return current_; }
    int count() const { return int(pages_.size()); }
    QWidget* widget(int i) const { return i >= 0 && i < count() ? pages_[size_t(i)] : nullptr; }

private:
    std::vector<QWidget*> pages_;
    int current_ = -1;
};

}  // namespace lamina::app
