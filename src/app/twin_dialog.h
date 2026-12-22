// The Grids tab's Lattice twin of a TNG box... (on a file of one's own, beside the Cells row): 'lamina twin' made
// from a form. A twin is a TNG box rebuilt from its own GenIC seed on a cubic lattice by monofonIC (a separate
// program) and evolved by lamina's own particle-mesh code (hours) or Gadget-4 (days; also separate), whose snapshots
// PS-DTFE's curved cells can run on (TNG itself starts from a glass). The dialog writes the settings, hands the run to the run panel (its log, Stop and the queue), and puts a
// finished twin's snapshot on the Grids tab with curved cells.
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
    std::string code = "pm";   // pm (lamina's particle-mesh run) or gadget4
    int particles = 624;
    bool ics_only = false;
    std::vector<std::string> argv(const std::string& lamina) const;   // lamina twin <folder> ...
};
int twin_particles_default(const std::string& sim);       // the -3 run's count, rounded to even (lamina twin's presets)
std::string twin_folder_default(const std::string& sim, int particles);   // ~/DTFE-output/twin-<sim>-<n>
std::string twin_ics_guess(const std::string& data_root, const std::string& sim);   // the -3-Dark run's ICs, if found
std::vector<std::string> twin_snapshots(const std::string& folder);   // <folder>/output/snapshot_*.hdf5, in order
JobToRun twin_job(const TwinSettings& t, const std::string& lamina);

class TwinDialog : public QDialog {
public:
    TwinDialog(QWidget* parent, const std::string& data_root);

    std::function<bool(JobToRun)> start_job;                                      // the run panel's start
    std::function<void(const std::string&, const std::string&)> use_snapshot;    // (snapshot, output folder)
    TwinSettings settings() const;
    void write_settings();             // lamina twin --write-only, now (its words under the buttons)

private:
    void sim_changed();
    void refresh();

    std::string data_root_;
    QComboBox *sim_, *code_;
    QSpinBox* particles_;
    QLineEdit *redshifts_, *folder_, *check_, *monofonic_, *gadget_;
    QCheckBox* ics_only_;
    QLabel *programs_, *result_;
    QPushButton *write_, *run_, *use_;
    bool folder_edited_ = false;
};

}  // namespace lamina::app
