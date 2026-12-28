// The Figures tab: the figures under the figures root that the last run wrote, or all of them, with a preview, and their
// export to another folder, one or all of them. Grown from tests/reference/gui/app_widgets.py's FigureBrowser. A figure
// saved as a PNG and a PDF is one line in the list.
#pragma once
#include <functional>
#include <list>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <QImage>
#include <QSize>
#include <QWidget>

#include "figure_export.h"
#include "folders.h"
#include "looks.h"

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
    ~FiguresTab() override;                          // (an export goes on to its end)
    // a job started at 'since' (seconds since the epoch): what it has drawn so far, every few seconds while the tab is shown
    void follow_run(double since, const std::vector<std::string>& extra_roots = {});
    void look_every(int ms);                         // (tests)
    // its end: list what it wrote; 'said' is told how many figures that is
    void show_run(double since, const std::vector<std::string>& extra_roots = {}, std::function<void(int)> said = {});
    void reload();                                   // the folders read again, in a thread
    void let_go();                                   // memory is short: the pictures kept for the next clicks go
    bool settled() const { return finds_.idle() && decodes_.idle() && !exporting_; }     // nothing being read or written (tests)
    void open_current();
    void reveal_current();
    // the chosen figures (one: into a file of its own name; several: into a folder), or with 'all' every listed one, copied
    // where the user says
    void export_figures(bool all);
    std::vector<std::string> chosen(bool all) const;
    // the export itself, without a question, before it returns (tests); what it did in one line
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
    void hideEvent(QHideEvent* e) override;

private:
    struct Figure {
        std::string path, name;                     // name: below its folder of figures
        double time = 0;
        bool operator==(const Figure& o) const { return path == o.path && time == o.time; }
    };
    static std::vector<Figure> find(const std::vector<std::string>& roots, std::optional<double> since);     // the newest first
    std::vector<std::string> roots(const std::vector<std::string>& extra) const;
    std::vector<std::string> words() const;         // of the filter
    static bool fits(const Figure& f, const std::vector<std::string>& words);
    void fill(std::vector<Figure> figures);         // the chosen ones and the list's place stay
    void look();                                    // for a running job's figures
    void found(std::vector<Figure> figures);
    void show_item(QListWidgetItem* item);
    void show_chosen_count();                       // on the export button
    void allow_export();
    void say_export(const std::string& s);
    ExportFormat chosen_format() const;
    void start_export(const std::vector<std::string>& figures, const std::string& to, bool one_file, bool replace);     // in a thread
    // a figure decoded at the size of the preview
    struct Picture {
        std::string path;
        std::string stamp;                          // the file's (explore::file_identity) when it was read
        QSize box;
        QImage image;
        QString text;                               // why there is no image
    };
    static Picture decoded(const std::string& path, QSize box);
    QSize box() const;                              // the preview's
    const Picture* kept(const std::string& path);
    void keep(Picture p);
    void render_preview();
    void show_picture(const Picture& p);
    void neighbours_ahead();                        // the figures beside the chosen one decoded in the quiet

    LastFolder export_folder_;
    std::vector<std::string> extra_roots_;
    std::optional<double> since_;
    struct Run {
        double since;
        std::vector<std::string> extra_roots;
    };
    std::optional<Run> running_;
    std::vector<Figure> figures_;                   // the list's, before the filter
    Looks finds_{this}, decodes_{this};             // (a slow picture does not hold the list)
    std::list<Picture> pictures_;                   // decoded lately, the last used first
    Picture shown_;
    std::thread export_;
    bool exporting_ = false;
    QTimer *timer_, *resized_, *blank_;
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
