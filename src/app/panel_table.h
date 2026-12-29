// The table of the figure grid's and the nested zoom's panels: a row a panel, a menu in each cell.
#pragma once
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QHeaderView>
#include <QTableWidget>
#include <QTimer>

#include "app_style.h"

namespace lamina::app {

// Each column as wide as what its menus show, and what is missing for that taken off the widest
class PanelTable : public QTableWidget {
public:
    explicit PanelTable(const QStringList& heads) : QTableWidget(0, int(heads.size())) {
        setHorizontalHeaderLabels(heads);
        horizontalHeader()->setSectionResizeMode(QHeaderView::Fixed);
        horizontalHeader()->setMinimumSectionSize(10);
    }
    void share_soon() {
        if (std::exchange(due_, true)) return;
        QTimer::singleShot(0, this, [this] { share(); });
    }

protected:
    void resizeEvent(QResizeEvent* e) override {
        QTableWidget::resizeEvent(e);
        share();
    }

private:
    void share() {
        due_ = false;
        std::vector<int> cols, wide;
        for (int c = 0; c < columnCount(); c++)
            if (!isColumnHidden(c)) cols.push_back(c);
        for (const int c : cols) {
            int most = horizontalHeader()->sectionSizeHint(c);
            for (int i = 0; i < rowCount(); i++)
                if (const auto* menu = isRowHidden(i) ? nullptr : qobject_cast<const QComboBox*>(cellWidget(i, c)))
                    most = std::max(most, AppStyle::cell_width(menu->fontMetrics(), menu->currentText()));
            wide.push_back(most);
        }
        int spare = viewport()->width() - std::accumulate(wide.begin(), wide.end(), 0);
        for (; spare < 0; spare++) --*std::max_element(wide.begin(), wide.end());
        for (size_t k = 0; k < cols.size(); k++) {
            const int more = spare / int(cols.size() - k);
            setColumnWidth(cols[k], wide[k] + more), spare -= more;
        }
    }
    bool due_ = false;
};

}  // namespace lamina::app
