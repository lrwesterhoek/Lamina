// --dump-runs, --dump-voids and --dump-running: the Runs and Running now tables as text.
#include "drive.h"

#include <iostream>

#include <QLabel>
#include <QPlainTextEdit>
#include <QTableWidget>

#include "../main_window.h"
#include "../running_tab.h"
#include "../runs_tab.h"

namespace lamina::app::drive {

int dump_runs(MainWindow& w, bool voids) {
    RunsTab* t = w.runs();
    t->void_status = false;
    t->reload_now();
    if (voids) {
        // each void candidate's catalogue state (lamina voids --status), then the Voids cells
        t->void_status_now();
        for (const auto& [path, st] : t->void_states())
            std::cout << "voids\t" << path << "\t" << st.first << "\t" << st.second << "\n";
    }
    QTableWidget* tab = t->table();
    for (int r = 0; r < tab->rowCount(); r++) {
        std::string line;
        bool first = true;
        for (int c = 0; c < tab->columnCount(); c++) {
            if (c == lamina::app::C_VOIDS && !voids) continue;     // (the launcher's own cache: not compared)
            line += (first ? "" : "\t") + (tab->item(r, c) ? tab->item(r, c)->text().toStdString() : "");
            first = false;
        }
        std::cout << "row\t" << line << "\n";
        tab->selectRow(r);
        std::cout << "detail\t" << t->detail()->toPlainText().toStdString() << "\n\x1e\n";
    }
    std::cout.flush();
    return 0;
}

int dump_running(MainWindow& w) {
    RunningTab* t = w.running();
    t->poll_now();
    QTableWidget* tab = t->table();
    for (int r = 0; r < tab->rowCount(); r++) {
        std::string line = t->entries()[size_t(r)].output;
        for (int c = 0; c < tab->columnCount(); c++)
            line += "\t" + (tab->item(r, c) ? tab->item(r, c)->text().toStdString() : "");
        std::cout << "row\t" << line << "\n";
    }
    std::cout << "note\t" << t->note()->text().toStdString() << "\n";
    std::cout << "memory\t" << w.mem_strip()->text().toStdString() << std::endl;
    return 0;
}

}  // namespace lamina::app::drive
