// The Data tab's Quijote box...: a box of the Quijote simulations (analysis/quijote.h) from Globus to the Grids tab. The
// window says what to download and into which folder and opens it on Globus (which wants the user's own sign-in); it
// then hands 'lamina quijote' on the download to the run panel, and puts the box it made on the Grids tab.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QDialog>

#include "../analysis/quijote.h"
#include "run_panel.h"

class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;

namespace lamina::app {

inline constexpr const char* kQuijoteText = "Quijote box…";
inline constexpr const char* kQuijoteTip =
    "A 1000 Mpc/h box of the Quijote simulations: what to download from Globus, and its set-up as a simulation here";

struct QuijoteSettings {
    std::string cosmology = "fiducial", realization = "0", into, data_root;
    std::vector<int> snaps = {4};                // Quijote's numbers (004: z = 0)
    bool ics = false, delete_source = false;
    quijote::Download download() const { return quijote::download(cosmology, realization, snaps, ics, into); }
    std::string sim() const { return quijote::sim_name(cosmology, realization); }
};
JobToRun quijote_job(const QuijoteSettings& q, const std::string& lamina);

class QuijoteDialog : public QDialog {
public:
    QuijoteDialog(QWidget* parent, const std::string& data_root);

    std::function<bool(JobToRun)> start_job;                    // the run panel's start
    std::function<void(const std::string&)> use_simulation;    // the Grids tab on this simulation
    QuijoteSettings settings() const;

protected:
    bool event(QEvent* e) override;      // back from the browser: is the download there?

private:
    void refresh();

    std::string data_root_;
    QComboBox* set_;
    QLineEdit *run_no_, *into_;
    std::vector<QCheckBox*> snaps_;      // by Quijote's number
    QCheckBox *ics_, *delete_;
    QLabel *needs_, *found_, *result_;
    QPushButton *globus_, *copy_, *run_, *use_;
};

}  // namespace lamina::app
