// The Grids tab's Lattice twin of a TNG box... (on a file of one's own, beside the Cells row): 'lamina twin' made
// from a form. A twin is a TNG box rebuilt from its own GenIC seed on a cubic lattice by monofonIC (a separate
// program) and evolved by lamina's own particle-mesh code (hours), its tree code (slower, haloes resolved) or Gadget-4
// (days; also separate), whose snapshots PS-DTFE's curved cells can run on (TNG itself starts from a glass). The dialog
// writes the settings, hands the run to the run panel (its log, Stop and the queue), puts a finished twin's snapshot on
// the Grids tab with curved cells, and opens the zoom simulation of one of its clusters (zoom_dialog.h).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QDialog>

#include "run_panel.h"

class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;

namespace lamina::app {

struct TwinSettings {
    std::string sim = "TNG300", folder, redshifts = "0", check, monofonic = "monofonIC", gadget = "Gadget4";
    std::string code = "pm";   // pm (lamina's particle-mesh run), tree (its tree code) or gadget4
    int particles = 624;
    int boxes = 1;             // more: a set of boxes of that size with seeds of their own (lamina box-set)
    std::string keep = "snapshots";   // of a set: what stays of each box ("": the set's own choice, not said again)
    bool ics_only = false;
    bool set() const { return boxes > 1; }
    std::vector<std::string> argv(const std::string& lamina) const;   // lamina twin <folder> ... (box-set for a set)
};
int twin_particles_default(const std::string& choice);    // the -3 run's count, rounded to even (lamina twin's presets)
std::string twin_sim_of(const std::string& choice);       // --sim of a choice in the list ("Gpc-910" is Gpc at 910^3)
// beside the box it is a twin of: <data root>/TNG300/TNG300-twin-624, Gpc/Gpc-910, a set TNG300/TNG300-box-set-624
// (run_layout.h; ~/DTFE-output/<name> without a data root)
std::string twin_folder_default(const std::string& data_root, const std::string& sim, int particles, int boxes = 1);
std::string twin_ics_guess(const std::string& data_root, const std::string& sim);   // the -3-Dark run's ICs, if found
std::vector<std::string> twin_snapshots(const std::string& folder);   // <folder>/output/snapshot_*.hdf5, in order
JobToRun twin_job(const TwinSettings& t, const std::string& lamina);

class TwinDialog : public QDialog {
public:
    TwinDialog(QWidget* parent, const std::string& data_root);

    std::function<bool(JobToRun)> start_job;                                      // the run panel's start
    std::function<void(const std::string&, const std::string&)> use_snapshot;    // (snapshot, output folder)
    std::function<void(const std::string&)> open_zoom;                           // (the finished twin's folder)
    TwinSettings settings() const;
    void write_settings();             // lamina twin --write-only, now (its words under the buttons)

private:
    void sim_changed();
    void refresh();

    std::string data_root_;
    QComboBox *sim_, *code_, *keep_;
    QSpinBox *particles_, *boxes_;
    QLineEdit *redshifts_, *folder_, *check_, *monofonic_, *gadget_;
    QCheckBox* ics_only_;
    QLabel *programs_, *result_, *set_note_;
    QPushButton *write_, *run_, *use_, *zoom_;
    bool folder_edited_ = false, keep_edited_ = false, filling_keep_ = false;
    std::string check_guess_;          // the check file sim_changed filled in
};

}  // namespace lamina::app
