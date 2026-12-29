// The line over Explore's picture: four joined buttons for what is shown (the map, the nested zoom, the figure grid, 3D),
// the picture's title, and at the right the steps of the zoom or, while one runs, its progress and Cancel. In a narrow
// window the title goes to a line of its own; the height depends on the width alone, so the picture never jumps.
#pragma once
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <QLabel>
#include <QWidget>

#include <boost/json.hpp>

class QMenu;
class QProgressBar;
class QPushButton;

namespace lamina::app {

class ElidedLabel;
class LineButton;

enum class Picture { map, nested, grid, d3 };
inline constexpr std::array<const char*, 4> kPictureNames{"Map", "Nested zoom", "Figure grid", "3D"};
inline constexpr std::array<const char*, 4> kPictureKeys{"map", "nested", "grid", "3d"};      // tests

class ViewLine : public QWidget {
public:
    explicit ViewLine(QWidget* parent = nullptr);
    QLabel* title() const { return title_; }

    void set_shown(Picture p);
    void set_why(Picture p, const std::string& why);      // greyed for this reason ('': it can be shown)
    std::function<void(Picture)> on_view;

    // the zoom's steps, the whole slice first (none: nothing stands there); 'at' the one shown, those after it paler
    struct Step {
        std::string text, tip;
        bool operator==(const Step& o) const { return text == o.text && tip == o.tip; }
    };
    void set_steps(const std::vector<Step>& steps, int at);
    std::function<void(int)> on_step;

    struct Run {
        std::string text;
        int done = 0, total = 0;                           // total 0: nothing to measure by yet
        bool can_cancel = true;
    };
    void set_run(const std::optional<Run>& r);            // in the place of the steps
    std::function<void()> on_cancel;

    QWidget* widget(const std::string& name) const;       // tests: view_map ..., step_0 ..., cancel
    boost::json::object dump() const;

    static int first_height(const QFontMetrics& fm);       // of its buttons' row
    QSize sizeHint() const override { return minimumSizeHint(); }
    QSize minimumSizeHint() const override;
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int w) const override;

protected:
    void resizeEvent(QResizeEvent* e) override;
    void changeEvent(QEvent* e) override;
    void paintEvent(QPaintEvent* e) override;

private:
    bool one_row(int w) const;
    int buttons_width() const;
    int least_steps() const;                               // the narrowest the steps can be
    int row_height() const { return first_height(fontMetrics()); }
    void arrange();
    void place_steps(const QRect& r);
    std::array<LineButton*, 4> views_{};
    QLabel* title_ = nullptr;
    std::vector<Step> steps_;
    int at_ = 0;
    std::vector<LineButton*> step_buttons_;                // one a step, the hidden ones in the menu
    LineButton* more_ = nullptr;                           // "…"
    QMenu* menu_ = nullptr;
    std::vector<QPoint> arrows_;                           // where the "›" stand
    std::vector<std::string> on_line_;
    std::optional<Run> run_;
    QProgressBar* bar_ = nullptr;
    ElidedLabel* text_ = nullptr;
    QPushButton* cancel_ = nullptr;
};

}  // namespace lamina::app
