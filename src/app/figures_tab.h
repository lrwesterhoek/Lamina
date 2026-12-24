// The Figures tab: the figures under the figures root that the last run wrote, or all of them, with a preview, and their
// export to another folder, one or all of them. Grown from tests/reference/gui/app_widgets.py's FigureBrowser. A figure
// saved as a PNG and a PDF is one line in the list.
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
    // the chosen figures (one: into a file of its own name; several: into a folder), or with 'all' every listed one, copied
    // where the user says
    void export_figures(bool all);
    std::vector<std::string> chosen(bool all) const;
    // the export itself, without a question; what it did in one line
    std::string export_to(const std::vector<std::string>& figures, const std::string& to, bool one_file, bool replace);
    QComboBox* mode() const { return mode_; }
    QListWidget* list() const { return list_; }
    QLabel* preview() const { return preview_; }
    QPushButton* open_button() const { return open_btn_; }
    QPushButton* reveal_button() const { return reveal_btn_; }
    QPushButton* export_button() const { return export_btn_; }
    QPushButton* export_all_button() const { return export_all_btn_; }
    QComboBox* export_format() const { return format_; }
    std::vector<std::function<void()>> on_changed;   // the selection (Open / Show in Finder): the menu bar follows

protected:
    void resizeEvent(QResizeEvent* e) override;
    void showEvent(QShowEvent* e) override;         // lists the figures there are

private:
    void show_item(QListWidgetItem* item);
    void render_preview();

    std::vector<std::string> extra_roots_;
    std::optional<double> since_;
    std::string current_;
    QComboBox* mode_;
    QLineEdit* filter_;
    QPushButton *open_btn_, *reveal_btn_, *export_btn_, *export_all_btn_;
    QComboBox* format_;
    QListWidget* list_;
    QLabel *preview_, *path_label_, *export_note_;
};

}  // namespace lamina::app
