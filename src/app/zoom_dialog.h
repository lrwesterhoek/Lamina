// The twin dialog's "Zoom in on a cluster...": 'lamina zoom' made from a form. It lists a finished twin's clusters
// ('lamina zoom <twin> --list --json', in the background), says what a zoom of the chosen one takes ('--write-only') and
// hands the run to the run panel, and a finished zoom to the Grids tab, set for the density around the cluster.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QDialog>

#include "run_panel.h"

class QComboBox;
class QLabel;
class QLineEdit;
class QProcess;
class QPushButton;
class QTableWidget;

namespace lamina::app {

struct ZoomSettings {
    std::string twin, folder, redshifts = "0";
    int halo = 1, refine = 4;
    std::vector<std::string> argv(const std::string& lamina) const;    // lamina zoom <twin> --halo ...
};
std::string zoom_folder_default(const std::string& twin, int halo, int refine);   // lamina zoom's own, beside the twin: <twin>-zoom-halo1-4x
JobToRun zoom_job(const ZoomSettings& z, const std::string& lamina);              // goes on with a run that stopped

class ZoomDialog : public QDialog {
public:
    ZoomDialog(QWidget* parent, const std::string& twin);
    ~ZoomDialog() override;

    std::function<bool(JobToRun)> start_job;       // the run panel's start
    std::function<void(const std::string&)> use_zoom;      // a finished zoom's folder, to the Grids tab
    std::function<void(bool)> searching;           // a cluster search starts / has ended (it needs memory)
    ZoomSettings settings() const;
    void find_clusters();                          // in the background; the table when it is done
    void estimate();
    void wait();                                   // for the tests: until the background program has ended

private:
    void refresh();
    void run(const std::vector<std::string>& args, bool list);
    void ended(int code, bool list);
    void show_clusters(const std::string& text);

    QLineEdit *twin_, *folder_, *redshifts_;
    QComboBox* refine_;
    QTableWidget* table_;
    QLabel* result_;
    QPushButton *find_, *estimate_, *run_, *use_;
    QProcess* proc_ = nullptr;
    bool folder_edited_ = false;
};

}  // namespace lamina::app
