// The New simulation window: a DMO run of a TNG box, a 1 Gpc box or a box set, made with 'lamina dmo' and 'lamina
// box-set'. They start from a cubic lattice (monofonIC, a separate program, makes the initial conditions), which
// PS-DTFE's curved cells need and TNG does not have, and are evolved by lamina's particle-mesh code or its tree code
// (slower, halos resolved); Gadget-4 only goes on here with a folder whose settings name it. The window shows the rows
// that go with what is made, says what the run needs before it starts, and hands a finished run to the Grids tab and to
// the zoom window (zoom_dialog.h).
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

class DmoDialog : public SimWindow {
public:
    DmoDialog(QWidget* parent, const std::string& data_root);

    std::function<void(const std::string&, const std::string&)> use_snapshot;    // (snapshot, output folder)
    std::function<void(const std::string&)> open_zoom;                           // (the finished run's folder)
    std::function<void(const std::string&)> open_plots;                          // (the finished set's folder)
    void choose(const std::string& what);      // dmo, gpc or set; or a box: TNG300, TNG100, TNG50, Gpc
    void set_programs(const std::string& monofonic, const std::string& gadget);
    simjobs::DmoSettings settings() const;

    std::shared_ptr<simjobs::SimJob> job() const override { return std::make_shared<simjobs::DmoSettings>(settings()); }
    void set_data_root(const std::string& root) override;
    void wait() override;

private:
    Found found(const simjobs::SimJob& job) const override;
    void update_rows() override;
    void before_job() override;
    void look_again() override;
    bool refused() const override { return refused_; }
    void showEvent(QShowEvent* e) override;
    void make_changed();
    void box_changed();
    void fill_boxes();
    void show_box(const std::string& sim, double mpc);      // ('custom': a run with a size of its own, as an extra choice)
    void show_grid(int cells);                              // (any that a folder's set has, as an extra choice)
    void show_code(const std::string& code);                // ('gadget4': a folder's own, as an extra choice)
    void guess_check();
    void defaults();                           // the density grid and the folder that go with the box and its particles
    void folder_changed();                     // the settings of a run that is there already come with its folder, and go with it
    void ask_needs();
    std::string make() const;
    std::string sim() const;

    std::string data_root_;
    ChoiceRadios* make_;
    RowText* needs_;
    QFormLayout* form_;
    QComboBox *sim_, *grid_, *code_, *keep_;
    QSpinBox *particles_, *boxes_;
    QLineEdit *redshifts_, *folder_, *check_, *monofonic_, *gadget_;
    QCheckBox *ics_only_, *no_dark_energy_;
    QPushButton *use_, *zoom_, *plots_;
    Ask* ask_;
    QTimer* ask_soon_;
    struct {
        int box = 0, boxes = 0, no_dark_energy = 0, grid = 0, keep = 0, code = 0, redshifts = 0, check = 0, monofonic = 0, gadget = 0, ics_only = 0, needs = 0;
    } rows_;
    bool folder_edited_ = false, filling_ = false, refused_ = false;
    bool monofonic_missing_ = false, gadget_missing_ = false;      // when the window opened, or since
    std::string check_guess_;                  // the check file box_changed filled in
    std::string asked_;                        // the settings the needs shown are of
    std::string universe_;                     // the folder's set is in another universe than TNG's: how
    std::string kind_;                         // what the folder held when its settings were last looked at (simjobs::folder_kind)
    struct Own {                               // what the user chose, for a folder with no run in it
        std::string sim = "TNG300", code = "pm", keep = "snapshots", redshifts = "0";
        int particles = 624, boxes = 8, grid = 0;      // (grid 0: as the particles need)
        bool no_dark_energy = false;
    } own_;
};

}  // namespace lamina::app
