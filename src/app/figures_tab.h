// The Figures tab: the figures under the figures root that the last run wrote, or all of them, with a preview. The Qt
// port of tests/reference/gui/app_widgets.py's FigureBrowser.
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <QWidget>

class QComboBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QListWidgetItem;
class QPushButton;

namespace lamina::app {

class FiguresTab : public QWidget {
public:
    explicit FiguresTab(QWidget* parent = nullptr);
    // list what a run started at 'since' (seconds since the epoch) wrote; returns how many figures that is
    int show_run(double since, const std::vector<std::string>& extra_roots = {});
    int reload();
    void open_current();
    void reveal_current();
    QComboBox* mode() const { return mode_; }
    QListWidget* list() const { return list_; }
    QPushButton* refresh_button() const { return refresh_btn_; }
    QPushButton* open_button() const { return open_btn_; }
    QPushButton* reveal_button() const { return reveal_btn_; }
    std::vector<std::function<void()>> on_changed;   // the selection (Open / Show in Finder): the menu bar follows

protected:
    void resizeEvent(QResizeEvent* e) override;

private:
    void show_item(QListWidgetItem* item);
    void render_preview();

    std::vector<std::string> roots_;
    std::optional<double> since_;
    std::string current_;
    QComboBox* mode_;
    QLineEdit* filter_;
    QPushButton *refresh_btn_, *open_btn_, *reveal_btn_;
    QListWidget* list_;
    QLabel *preview_, *path_label_;
};

}  // namespace lamina::app
