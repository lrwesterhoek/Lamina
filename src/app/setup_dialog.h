// The Settings window: the folders (folders.h), the programs (what is built, Build), the TNG API key. At the first start
// it goes through what a new user needs, step by step: the data folder (and the analysis caches out of iCloud Drive), the
// programs, the key, the demo.
#pragma once
#include <optional>
#include <string>

#include <QDialog>

#include "folders.h"
#include "sign_text.h"

class QCheckBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProcess;
class QPushButton;
class QStackedWidget;
class QTabWidget;
class QWidget;

namespace lamina::app {

// what the window sets besides the data folder, the key and the cache folder
struct AppSettings {
    Folders folders;
    std::string monofonic;             // the program New simulation makes initial conditions with; '' monofonIC
    bool notify = true;
    bool operator==(const AppSettings& o) const {
        return folders == o.folders && monofonic == o.monofonic && notify == o.notify;
    }
};

class SetupDialog : public QDialog {
public:
    enum Page { FOLDERS = 0, PROGRAMS, KEY, DEMO };   // (DEMO: a step of the first start only)
    // first: the steps of the first start; else the pages, with Cancel and OK
    explicit SetupDialog(QWidget* parent = nullptr, const std::string& data_root = "", bool first = true,
                         const AppSettings& now = {});
    ~SetupDialog() override;

    void go(int delta);                // Back / Next (Finish past the last page); a key typed in is saved on the way
    void show_page(int i);
    void focus_row(const std::string& name);   // a row of the Folders page, by its field's name
    AppSettings settings() const;      // as the rows have it (the first start: as given)
    std::string data_root() const;     // the folder chosen, ~ expanded
    bool run_demo = false;             // Finish with 'Run the demo' ticked
    QString said() const;              // why OK did not close the window
    // tests: the programs page's status, now rather than in a thread
    void programs_now();
    bool counting() const { return !sims_of_.empty() && !sims_; }     // (the data folder's simulations)
    QStackedWidget* pages() const { return pages_; }
    QTabWidget* tabs() const { return tabs_; }         // (null at the first start)

    void accept() override;            // the pages' OK: what was typed is made and saved, or the window stays and says why
    void reject() override;

private:
    QWidget* build_root_page(const std::string& data_root);
    QWidget* build_folders_page(const std::string& data_root);
    void folder_notes();
    void count_sims(const std::string& root);
    bool make_folders();
    QWidget* build_programs_page();
    QWidget* build_key_page();
    QWidget* build_demo_page();
    void root_note();
    void move_cache();
    void cache_done(int code);
    void programs();
    void show_programs(const std::string& text, bool built, bool doubles, bool two_d);
    std::vector<std::vector<std::string>> build_commands() const;
    void start_build();
    void run_next_build();
    void build_ended();
    void busy();
    int page() const;
    bool save_key();
    void finish();
    void kill_build();

    bool first_;
    AppSettings was_;
    std::string cache_was_;
    QLabel *step_ = nullptr, *root_info_ = nullptr, *cache_info_, *key_state_, *busy_;
    SignLabel* prog_info_;
    QStackedWidget* pages_ = nullptr;
    QTabWidget* tabs_ = nullptr;
    QPushButton *skip_, *back_ = nullptr, *next_, *cache_btn_ = nullptr, *build_btn_, *demo_btn_ = nullptr;
    QLineEdit *root_, *cache_dir_, *key_;
    QLineEdit *scratch_ = nullptr, *tess_ = nullptr, *figures_ = nullptr, *monofonic_ = nullptr;
    QWidget* cache_box_ = nullptr;
    QCheckBox *build_double_, *build_2d_, *demo_ = nullptr, *notify_ = nullptr;
    struct FolderRow {
        QLineEdit* edit;
        QLabel* state;                 // its disk's free space, or what is wrong
        std::string was;
        QString name;
    };
    std::vector<FolderRow> rows_;
    std::optional<std::vector<std::string>> sims_;     // the simulations of the data folder 'sims_of_' (nullopt: being counted)
    std::string sims_of_;
    QPlainTextEdit* build_log_;
    QProcess *cache_proc_ = nullptr, *build_ = nullptr;
    std::vector<std::vector<std::string>> build_queue_;
    std::vector<std::string> cache_out_;
    int programs_gen_ = 0;
};

}  // namespace lamina::app
