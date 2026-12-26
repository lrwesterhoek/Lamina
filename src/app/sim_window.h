// What the simulation windows (twin_dialog.h, zoom_dialog.h, quijote_dialog.h) have in common: their job (analysis/
// sim_jobs.h) to the run panel with the same two buttons, Run and Add to queue; one line that says what the folder holds,
// or what is still missing; and the finished run's next steps. The windows stay open beside the main one and keep what was
// filled in. Return in a field presses no button.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <QDialog>
#include <QLabel>

#include "../analysis/jobqueue.h"
#include "../analysis/sim_jobs.h"

class QFormLayout;
class QLineEdit;
class QProcess;
class QPushButton;
class QVBoxLayout;

namespace lamina::app {

// lamina asked something in the background ('--plan', '--list'): one question at a time, a new one drops the last
class Ask : public QObject {
public:
    using Done = std::function<void(int code, const std::string& out, const QString& err)>;    // code -2: lamina did not start
    explicit Ask(QObject* parent) : QObject(parent) {}
    ~Ask() override;
    void start(const std::vector<std::string>& args, Done done);
    void start(const jobs::Step& step, Done done);
    void stop();
    bool going() const { return proc_ != nullptr; }
    void wait();                                     // tests: until it has answered

private:
    void launch(const std::string& program, const std::vector<std::string>& args, Done done, const jobs::Env* env = nullptr);
    void ended(int code);
    QProcess* proc_ = nullptr;
    Done done_;
};

// what lamina says that a run takes ('--plan', '--write-only') for a reader who has rows and not options, one fact a line
QString needs_text(const QString& said);
QString refusal(const QString& said);                // why it will not run, as the line under the rows says a mistake

// The text of a form's row, as high as it needs at its width. (Not a QLabel that says so itself: a QFormLayout of Qt 6 with
// such a row gives another row no height once rows have been hidden.)
class RowText : public QLabel {
public:
    explicit RowText(const char* name);
    void set(const QString& text);
    bool hasHeightForWidth() const override { return false; }
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override { return {80, sizeHint().height()}; }

protected:
    void resizeEvent(QResizeEvent* e) override;
};

class SimWindow : public QDialog {
public:
    // the run panel's side (app_main.cc); 'going': 'running' or 'waiting' (in the queue) for a run's folder, else ''
    std::function<bool(const jobqueue::Built&)> start_job;
    std::function<void(const jobqueue::Built&)> queue_job;
    std::function<bool()> busy;
    std::function<std::string(const std::string& run_folder)> going;

    virtual std::shared_ptr<simjobs::SimJob> job() const = 0;
    virtual void set_data_root(const std::string& root) = 0;
    virtual void runs_changed() { look_again(), refresh(); }     // a job of the run panel has started or ended
    virtual void wait() {}                           // tests: until what it asked lamina is answered
    void refresh();                                  // the rows, the line and the buttons, for what is filled in now
    QPushButton* button(const char* name) const;     // by its object name: run, queue, close, use, ...

protected:
    struct Found {                                   // what the run's folder holds
        QString text;
        bool finished = false;
        bool again = false;                          // a finished one may still be run once more
        bool more = false;                           // ... and this job adds to it: what is missing for that is said too
        std::vector<QPushButton*> next;              // the next steps of a finished one (none given: all the window has; {nullptr}: none)
    };
    SimWindow(QWidget* parent, const QString& title);
    virtual Found found(const simjobs::SimJob& job) const = 0;
    virtual void update_rows() {}
    virtual void before_job() {}                     // what is being typed is taken in first
    virtual bool refused() const { return false; }   // lamina has said that it will not run this (in the window's Needs row)
    virtual void look_again() {}                     // the user is back at the window, or a job has ended: the disk may have changed
    // before_job(); false: that led to a folder that holds a run already, which the user has not seen yet
    bool take_in();

    QFormLayout* add_form(const QString& title = {});                // a form, in a group with this title
    QLabel* add_text();                                              // a line of its own above the form
    // the line and the buttons at the bottom: 'left' the window's own, of which 'finished' show for a finished run only
    void add_footer(const std::vector<QPushButton*>& left, const std::vector<QPushButton*>& finished);
    QPushButton* make_button(const char* name, const QString& text, const QString& tip, std::function<void()> pressed);
    void hand_over(const jobqueue::Built& b);        // another job of the window's: run now, or queued behind the one that is going
    void changed();                                  // something was filled in: the last message goes
    // under the line, until something is filled in or 'holds' is no longer true
    void say(const QString& message, std::function<bool()> holds = nullptr);
    void say_queued(const jobqueue::Built& b);
    void fit(bool shrink = false);                   // as high as its texts need
    bool event(QEvent* e) override;
    void showEvent(QShowEvent* e) override;

    QVBoxLayout* column_;

private:
    jobqueue::Built built() const;
    QLabel* line_ = nullptr;
    QPushButton *run_ = nullptr, *queue_ = nullptr;
    std::vector<QPushButton*> left_, finished_only_;
    QString message_;
    std::function<bool()> message_holds_;
};

// a path with its '…' button; 'pick' gives the path chosen ('' none)
void path_row(QFormLayout* form, const QString& label, QLineEdit* edit, const std::function<QString()>& pick);

}  // namespace lamina::app
