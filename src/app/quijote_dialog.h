// The Quijote box window: a box of the Quijote simulations (analysis/quijote.h) from Globus to the Grids tab, in three steps:
// choose it; download it (the window says which folders into which, and opens them on Globus, which wants the user's own
// sign-in); set it up here with 'lamina quijote', in the run panel. Opened from the Simulations menu and the Data tab.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "sim_window.h"

class QCheckBox;
class QComboBox;

namespace lamina::app {

inline constexpr const char* kQuijoteText = "Quijote box…";
inline constexpr const char* kQuijoteTip =
    "A 1000 Mpc/h box of the Quijote simulations: what to download from Globus, and its set-up as a simulation here";

class QuijoteDialog : public SimWindow {
public:
    QuijoteDialog(QWidget* parent, const std::string& data_root);

    std::function<void(const std::string&)> use_simulation;    // the Grids tab on this simulation
    simjobs::QuijoteSettings settings() const;

    std::shared_ptr<simjobs::SimJob> job() const override { return std::make_shared<simjobs::QuijoteSettings>(settings()); }
    void set_data_root(const std::string& root) override;

private:
    Found found(const simjobs::SimJob& job) const override;
    void update_rows() override;

    std::string data_root_;
    QComboBox* set_;
    QLineEdit *run_no_, *into_;
    std::vector<QCheckBox*> snaps_;      // by Quijote's number
    QCheckBox *ics_, *delete_;
    QLabel *needs_, *found_, *goes_;
    QPushButton *globus_, *copy_, *use_;
    bool into_edited_ = false;
};

}  // namespace lamina::app
