// First-run setup (setup_wizard.py): the four things a new user needs before the app is any use: the data folder
// (and the analysis caches out of iCloud Drive), the programs (what is built, Build), the TNG API key, the demo.
#pragma once
#include <string>

#include <QDialog>

class QCheckBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProcess;
class QPushButton;
class QStackedWidget;
class QWidget;

namespace lamina::app {

class SetupDialog : public QDialog {
public:
    explicit SetupDialog(QWidget* parent = nullptr, const std::string& data_root = "");
    ~SetupDialog() override;

    void go(int delta);                // Back / Next (Finish past the last page)
    std::string data_root() const;     // the folder chosen, ~ expanded
    bool run_demo = false;             // Finish with 'Run the demo' ticked
    // tests: the programs page's status, now rather than in a thread
    void programs_now();
    QStackedWidget* pages() const { return pages_; }

    void reject() override;

private:
    QWidget* build_root_page(const std::string& data_root);
    QWidget* build_programs_page();
    QWidget* build_key_page();
    QWidget* build_demo_page();
    void root_note();
    void move_cache();
    void cache_done(int code);
    void build_note();
    void programs();
    void show_programs(const std::string& text, bool built, bool doubles, bool two_d);
    std::vector<std::vector<std::string>> build_commands() const;
    void start_build();
    void run_next_build();
    void save_key();
    void finish();
    void kill_build();

    QLabel *step_, *root_info_, *cache_info_, *prog_info_, *build_note_, *key_state_;
    QStackedWidget* pages_;
    QPushButton *skip_, *back_, *next_, *cache_btn_, *build_btn_, *key_btn_;
    QLineEdit *root_, *cache_dir_, *key_;
    QWidget* cache_box_;
    QCheckBox *build_double_, *build_2d_, *demo_;
    QPlainTextEdit* build_log_;
    QProcess *cache_proc_ = nullptr, *build_ = nullptr;
    std::vector<std::vector<std::string>> build_queue_;
    std::vector<std::string> cache_out_;
    int programs_gen_ = 0;
};

}  // namespace lamina::app
