// The Quijote box window: a box of the Quijote simulations (analysis/runs/quijote.h) from Globus to the Grids tab, in three steps:
// choose it; download it (the window says which folders into which, and opens them on Globus, which wants the user's own
// sign-in); set it up here with 'lamina quijote', in the run panel. Opened from the Simulations menu and the Data tab.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "sim_window.h"

class QCheckBox;
class QComboBox;
class QTemporaryDir;

namespace lamina::app {

inline constexpr const char* kQuijoteText = "Quijote box…";

class QuijoteDialog : public SimWindow {
public:
    QuijoteDialog(QWidget* parent, const std::string& data_root);
    ~QuijoteDialog() override;

    std::function<void(const std::string&)> use_simulation;    // the Grids tab on this simulation
    simjobs::QuijoteSettings settings() const;
    void wait() override;

    std::shared_ptr<simjobs::SimJob> job() const override { return std::make_shared<simjobs::QuijoteSettings>(settings()); }
    void set_data_root(const std::string& root) override;

private:
    Found found(const simjobs::SimJob& job) const override;
    void update_rows() override;

    void ask_memory(int n);
    std::string data_root_;
    Ask* ask_;
    std::unique_ptr<QTemporaryDir> plan_files_;
    std::map<int, double> memory_;       // GB that PS-DTFE needs for n^3 particles (0: not known)
    int asked_ = 0;                      // the n that is being worked out
    QComboBox* set_;
    QLineEdit *run_no_, *into_;
    std::vector<QCheckBox*> snaps_;      // by Quijote's number
    QCheckBox* delete_;
    QLabel *runs_, *memory_text_, *needs_, *found_, *goes_;
    QPushButton *globus_, *copy_, *use_;
    bool into_edited_ = false;
};

}  // namespace lamina::app
