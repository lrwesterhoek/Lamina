// The Figures tab: the figures under the figures root that the last run wrote, or all of them, with a preview, and their
// export to another folder, one or all of them. Grown from tests/reference/gui/app_widgets.py's FigureBrowser. A figure
// saved as a PNG and a PDF is one line in the list.
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <QWidget>

#include "folders.h"

class QComboBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QListWidgetItem;
class QPushButton;
class QTimer;

namespace lamina::app {

class FiguresTab : public QWidget {
public:
    explicit FiguresTab(QSettings* settings = nullptr, QWidget* parent = nullptr);
    // a job started at 'since' (seconds since the epoch): what it has drawn so far, every few seconds while the tab is shown
    void follow_run(double since, const std::vector<std::string>& extra_roots = {});
    void look_every(int ms);                         // (tests)
    // its end: list what it wrote; returns how many figures that is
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
    struct Figure {
        std::string path, name;                     // name: below its folder of figures
        double time = 0;
        bool operator==(const Figure& o) const { return path == o.path && time == o.time; }
    };
    static std::vector<Figure> find(const std::vector<std::string>& roots, std::optional<double> since);     // the newest first
    std::vector<std::string> roots(const std::vector<std::string>& extra) const;
    int fill(std::vector<Figure> figures);          // the chosen ones and the list's place stay
    void look();                                    // for a running job's figures, off this thread
    void found(std::vector<Figure> figures);
    void show_item(QListWidgetItem* item);
    void show_chosen_count();                       // on the export button
    void render_preview();

    LastFolder export_folder_;
    std::vector<std::string> extra_roots_;
    std::optional<double> since_;
    struct Run {
        double since;
        std::vector<std::string> extra_roots;
    };
    std::optional<Run> running_;
    std::vector<Figure> figures_;                   // the list's, before the filter
    int generation_ = 0;                            // (a search that is no longer the newest is dropped)
    bool looking_ = false;
    QTimer* timer_;
    std::string current_;
    double current_time_ = 0;
    QComboBox* mode_;
    QLineEdit* filter_;
    QPushButton *open_btn_, *reveal_btn_, *export_btn_, *export_all_btn_;
    QComboBox* format_;
    QListWidget* list_;
    QLabel *preview_, *path_label_, *export_note_;
};

}  // namespace lamina::app
