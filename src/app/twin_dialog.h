// The New simulation window: a twin of a TNG box, a 1 Gpc box or a set of boxes, made with 'lamina twin' and 'lamina box-set'.
// They start from a cubic lattice (monofonIC, a separate program, makes the initial conditions), which PS-DTFE's curved cells
// need and TNG does not have, and are evolved by lamina's particle-mesh code (hours), its tree code (slower, haloes resolved)
// or Gadget-4 (days; also separate). The window shows the rows that go with what is made, says what the run needs before it
// starts, and hands a finished run to the Grids tab and to the zoom window (zoom_dialog.h). Opened from the Simulations menu,
// the Data tab and beside the Grids tab's Cells row.
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "sim_window.h"

class QCheckBox;
class QComboBox;
class QSpinBox;
class QTimer;

namespace lamina::app {

class ChoiceRadios;

inline constexpr const char* kNewSimText = "New simulation…";
inline constexpr const char* kNewSimTip =
    "A twin of a TNG box, a 1 Gpc box or a set of boxes of your own, run on this computer from initial conditions on a "
    "regular grid, as curved cells need";

class TwinDialog : public SimWindow {
public:
    TwinDialog(QWidget* parent, const std::string& data_root);

    std::function<void(const std::string&, const std::string&)> use_snapshot;    // (snapshot, output folder)
    std::function<void(const std::string&)> open_zoom;                           // (the finished run's folder)
    std::function<void(const std::string&)> open_plots;                          // (the finished set's folder)
    void choose(const std::string& what);      // twin, gpc or set; or a box: TNG300, TNG100, TNG50, Gpc, Gpc-910
    void set_programs(const std::string& monofonic, const std::string& gadget);
    simjobs::TwinSettings settings() const;
    void write_settings();                     // lamina twin --write-only, now

    std::shared_ptr<simjobs::SimJob> job() const override { return std::make_shared<simjobs::TwinSettings>(settings()); }
    void set_data_root(const std::string& root) override;
    void wait() override;

private:
    Found found(const simjobs::SimJob& job) const override;
    void update_rows() override;
    void before_job() override;
    void look_again() override;
    bool refused() const override { return refused_; }
    void make_changed();
    void box_changed();
    void fill_boxes();
    void show_box(const std::string& sim, double mpc);      // ('custom': a run with a size of its own, as an extra choice)
    void guess_check();
    void default_folder();
    void folder_changed();                     // the settings of a run that is there already come with its folder, and go with it
    void ask_needs();
    std::string make() const;
    std::string sim() const;

    std::string data_root_;
    ChoiceRadios* make_;
    QLabel *about_, *particles_note_, *monofonic_word_, *gadget_word_;
    RowText* needs_;
    QFormLayout* form_;
    QComboBox *sim_, *code_, *keep_;
    QSpinBox *particles_, *boxes_;
    QLineEdit *redshifts_, *folder_, *check_, *monofonic_, *gadget_;
    QCheckBox* ics_only_;
    QPushButton *use_, *zoom_, *plots_, *write_;
    Ask *ask_, *write_ask_;
    QTimer* ask_soon_;
    struct {
        int box = 0, boxes = 0, keep = 0, code = 0, check = 0, gadget = 0, ics_only = 0, needs = 0;
    } rows_;
    bool folder_edited_ = false, filling_ = false, refused_ = false;
    std::string check_guess_;                  // the check file box_changed filled in
    std::string asked_;                        // the settings the needs shown are of
    std::string kind_;                         // what the folder held when its settings were last looked at (simjobs::folder_kind)
    struct Own {                               // what the user chose, for a folder with no run in it
        std::string sim = "TNG300", code = "pm", keep = "snapshots", redshifts = "0";
        int particles = 624, boxes = 8;
    } own_;
};

}  // namespace lamina::app
