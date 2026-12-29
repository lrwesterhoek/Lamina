// Explore's grouped Simulation menus (explore_runs.h).
#include "explore_runs.h"

#include <algorithm>
#include <set>

#include <QComboBox>
#include <QStandardItemModel>

#include "../analysis/runs/run_layout.h"
#include "widgets.h"

namespace lamina::app {

namespace ex = lamina::explore;
using lamina::runs::Kind;

void fill_simulations(QComboBox* menu, const RunList& outputs, const std::string& keep) {
    const auto sims = ex::output_sims(outputs);
    auto grouped = [](Kind k) { return k != Kind::custom && k != Kind::opened; };     // (one entry each: its own heading)
    std::set<Kind> kinds;
    for (const auto& o : sims) kinds.insert(ex::output_kind(*o));
    const bool headings = std::count_if(kinds.begin(), kinds.end(), grouped) > 1;
    auto* items = qobject_cast<QStandardItemModel*>(menu->model());
    int first = -1;
    bool any = false, ruled = false;
    Kind last = Kind::opened;
    for (const auto& o : sims) {
        const Kind k = ex::output_kind(*o);
        if (headings && grouped(k) && (!any || k != last)) {
            menu->addItem(QString::fromUtf8(runs::kind_title(k)));
            if (auto* head = items ? items->item(menu->count() - 1) : nullptr) {
                head->setFlags(Qt::NoItemFlags);
                QFont f = menu->font();
                f.setBold(true);
                head->setFont(f);
            }
        }
        if (!grouped(k) && any && !ruled) {
            menu->insertSeparator(menu->count());
            ruled = true;
        }
        any = true;
        last = k;
        const std::string name = ex::output_group(*o);
        menu->addItem(qs(name), qs(name));
        if (first < 0) first = menu->count() - 1;
        if (o->run && grouped(k)) {
            const std::string size = o->run->size_text();
            menu->setItemData(menu->count() - 1, qs((size.empty() ? "" : size + "\n") + o->run->folder), Qt::ToolTipRole);
        }
    }
    const int at = keep.empty() ? -1 : menu->findData(qs(keep));
    menu->setCurrentIndex(at >= 0 ? at : first);
}

}  // namespace lamina::app
