// Explore's Simulation menus, grouped by kind of simulation, and the table of every run (Luuk's choices of 23 Dec):
// a heading per kind (TNG, twins, 1 Gpc boxes, ...), its runs below it by box and particles, finest first; the table
// has a row per set of grids, sorted by any column and filtered by words.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <QDialog>

#include "../analysis/explore_data.h"

class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;

namespace lamina::app {

using RunList = std::vector<std::shared_ptr<const explore::OutputSet>>;

// 'menu' filled with the simulations of 'outputs' (item data: explore::output_group; the headings cannot be chosen),
// after what it has already; 'keep' selected when it is there, else the first simulation. Signals are not held back
void fill_simulations(QComboBox* menu, const RunList& outputs, const std::string& keep);

class RunsDialog : public QDialog {
public:
    explicit RunsDialog(QWidget* parent = nullptr);
    // the rows; 'data_root' shortens the folders below it, the output 'shown' in Explore is selected when no other is
    void set_runs(const RunList& runs, const std::string& data_root = "", const std::string& shown = "");
    std::function<void(const std::string& root)> on_show;       // Show in Explore, a double click
    std::function<void()> on_refresh;                           // look for the runs again, then set_runs

    QTableWidget* table() const { return table_; }              // tests: the parts by hand
    QLineEdit* filter() const { return filter_; }
    QLabel* summary() const { return summary_; }
    std::string selected() const;                               // the row's output root ('' none)
    void show_selected();

private:
    void refilter();
    void fit_columns();
    void sync_buttons();
    QTableWidget* table_ = nullptr;
    QLineEdit* filter_ = nullptr;
    QLabel* summary_ = nullptr;
    QPushButton *show_ = nullptr, *folder_ = nullptr;
};

}  // namespace lamina::app
