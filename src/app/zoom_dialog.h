// The Zoom in on a cluster window: 'lamina zoom' made from a form, on a finished twin or 1 Gpc box (twin_dialog.h). It lists the
// box's clusters ('lamina zoom <run> --list --json', in the background; at once when they have been searched before), says what a
// zoom on the chosen one needs ('--write-only', which traces its matter back) and hands a finished zoom to the Grids tab,
// set for the density around the cluster. Opened from the Simulations menu, the Data tab and the New simulation window.
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "sim_window.h"

class QComboBox;
class QTableWidget;

namespace lamina::app {

class ZoomDialog : public SimWindow {
public:
    ZoomDialog(QWidget* parent, const std::string& data_root, const std::string& twin = "");
    ~ZoomDialog() override;

    std::function<void(const std::string&)> use_zoom;      // a finished zoom's folder, to the Grids tab
    std::function<void(bool)> searching;           // a cluster search starts / has ended (it needs memory)
    void choose_twin(const std::string& folder);
    simjobs::ZoomSettings settings() const;
    void find_clusters();                          // in the background; the table when it is done
    void estimate();

    std::shared_ptr<simjobs::SimJob> job() const override { return std::make_shared<simjobs::ZoomSettings>(settings()); }
    void set_data_root(const std::string& root) override;
    void runs_changed() override;
    void wait() override { ask_->wait(); }

private:
    Found found(const simjobs::SimJob& job) const override;
    void update_rows() override;
    bool refused() const override { return refused_; }
    void fill_twins(const std::string& keep);
    void twin_changed();
    void default_folder();
    void show_clusters(const std::string& text);
    void end_search();
    void drop_estimate();                          // of another cluster, refinement, redshift or folder
    std::string twin() const;
    std::string snapshot_now() const;              // the file its clusters are in, with its stamp

    std::string data_root_;
    QComboBox *twin_, *refine_;
    QLineEdit *folder_, *redshifts_;
    QTableWidget* table_;
    QLabel *table_note_;
    RowText* needs_;
    QPushButton *find_, *estimate_, *use_, *draw_;
    Ask* ask_;
    bool folder_edited_ = false, filling_ = false, searching_ = false, estimating_ = false, refused_ = false;
    bool runs_changed_ = false;                    // while lamina was asked something: the list is made again after that
    int snapshot_ = -1;                            // the one the table's clusters are counted in, by number
    std::string listed_;                           // snapshot_now() of the table
    QString at_z_, said_;                          // its redshift; why there is no table
};

}  // namespace lamina::app
