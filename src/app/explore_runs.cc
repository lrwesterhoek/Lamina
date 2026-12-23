// Explore's grouped Simulation menus and its table of every run (explore_runs.h).
#include "explore_runs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <set>

#include <QAbstractItemView>
#include <QComboBox>
#include <QDateTime>
#include <QDesktopServices>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QProcess>
#include <QPushButton>
#include <QScreen>
#include <QScrollBar>
#include <QStandardItemModel>
#include <QTableWidget>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/run_layout.h"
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

namespace {

enum Col { C_KIND, C_SIM, C_BOX, C_PARTICLES, C_Z, C_SNAP, C_GRID, C_METHOD, C_OUTPUT, C_SIZE, C_DATE, C_FOLDER, C_N };
const char* const kHeads[C_N] = {"Kind",   "Simulation", "Box (Mpc)", "Particles", "Redshift", "Snapshot",
                                 "Grid",   "Method",     "Output",    "Size",      "Written",  "Folder"};
constexpr int kKey = Qt::UserRole, kOrder = Qt::UserRole + 1, kRoot = Qt::UserRole + 2;

// a cell sorted by its number (or its text), equal ones as the menus order them
class Cell : public QTableWidgetItem {
public:
    using QTableWidgetItem::QTableWidgetItem;
    bool operator<(const QTableWidgetItem& o) const override {
        const QVariant a = data(kKey), b = o.data(kKey);
        if (a.isValid() && b.isValid() && a.toDouble() != b.toDouble()) return a.toDouble() < b.toDouble();
        if (a.isValid() != b.isValid()) return !a.isValid();            // (an unknown number before the known)
        if (!a.isValid())
            if (const int c = QString::localeAwareCompare(text(), o.text()); c != 0) return c < 0;
        return data(kOrder).toInt() < o.data(kOrder).toInt();
    }
};

QString bytes_text(int64_t n) {
    if (n >= 1000000000) return QString::number(double(n) * 1e-9, 'f', n >= 100000000000 ? 0 : 1) + " GB";
    return QString::number(double(n) * 1e-6, 'f', n >= 100000000 ? 0 : 1) + " MB";
}

QString cube(int64_t n, int dim) { return QString::number(n) + QString::fromUtf8(dim == 2 ? "²" : "³"); }

}  // namespace

RunsDialog::RunsDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle("All runs");
    auto* col = new QVBoxLayout(this);
    auto* top = new QHBoxLayout;
    filter_ = new QLineEdit;
    filter_->setClearButtonEnabled(true);
    filter_->setPlaceholderText("Filter: words from any column, for example twin 1024 curved");
    top->addWidget(filter_, 1);
    auto* again = new QPushButton("Refresh");
    again->setToolTip("Look for runs again, in the data folder and the output folders of the custom snapshots");
    again->setAutoDefault(false);
    top->addWidget(again);
    col->addLayout(top);
    table_ = new QTableWidget(0, C_N);
    QStringList heads;
    for (const char* h : kHeads) heads << h;
    table_->setHorizontalHeaderLabels(heads);
    table_->horizontalHeaderItem(C_FOLDER)->setTextAlignment(Qt::AlignLeft | Qt::AlignVCenter);     // (the widest column)
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->setAlternatingRowColors(true);
    table_->setWordWrap(false);
    table_->setShowGrid(false);
    table_->setTextElideMode(Qt::ElideMiddle);
    table_->horizontalHeader()->setHighlightSections(false);
    table_->horizontalHeader()->setStretchLastSection(true);
    table_->setSortingEnabled(false);
    col->addWidget(table_, 1);
    auto* row = new QHBoxLayout;
    summary_ = note();
    row->addWidget(summary_, 1);
#ifdef __APPLE__
    folder_ = new QPushButton("Show in Finder");
#else
    folder_ = new QPushButton("Show folder");
#endif
    folder_->setAutoDefault(false);
    show_ = new QPushButton("Show in Explore");
    show_->setDefault(true);
    auto* close = new QPushButton("Close");
    close->setAutoDefault(false);
    connect(close, &QPushButton::clicked, this, [this](bool) { reject(); });
    row->addWidget(folder_);
    row->addWidget(close);
    row->addWidget(show_);
    col->addLayout(row);
    connect(filter_, &QLineEdit::textChanged, this, [this] { refilter(); });
    connect(again, &QPushButton::clicked, this, [this] {
        if (on_refresh) on_refresh();
    });
    connect(show_, &QPushButton::clicked, this, [this] { show_selected(); });
    connect(table_, &QTableWidget::cellDoubleClicked, this, [this] { show_selected(); });
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { sync_buttons(); });
    connect(folder_, &QPushButton::clicked, this, [this] {
        const std::string root = selected();
        if (root.empty()) return;
#ifdef __APPLE__
        std::string file;                        // (the density when there, else any file of the output)
        for (const auto& o : ex::output_roots_in(std::filesystem::path(root).parent_path().generic_string()))
            if (o == root)
                for (const auto& f : ex::fields())
                    for (const std::string& s : {root + ".a_" + f.suffix, root + "." + f.suffix})
                        if (std::error_code ec; file.empty() && std::filesystem::exists(s, ec)) file = s;
        if (!file.empty()) {
            QProcess::startDetached("open", {"-R", qs(file)});
            return;
        }
#endif
        QDesktopServices::openUrl(QUrl::fromLocalFile(qs(std::filesystem::path(root).parent_path().generic_string())));
    });
    resize(1180, 560);
    sync_buttons();
}

std::string RunsDialog::selected() const {
    const auto rows = table_->selectionModel() ? table_->selectionModel()->selectedRows() : QModelIndexList{};
    if (rows.isEmpty() || table_->isRowHidden(rows.first().row())) return "";
    return ss(table_->item(rows.first().row(), C_KIND)->data(kRoot).toString());
}

void RunsDialog::show_selected() {
    const std::string root = selected();
    if (!root.empty() && on_show) on_show(root);
}

void RunsDialog::sync_buttons() {
    const bool on = !selected().empty();
    show_->setEnabled(on);
    folder_->setEnabled(on);
}

void RunsDialog::set_runs(const RunList& runs_in, const std::string& data_root, const std::string& shown) {
    RunList rows = runs_in;
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return ex::output_less(*a, *b); });
    std::string keep = selected();
    if (keep.empty()) keep = shown;
    std::string top = data_root;
    while (!top.empty() && top.back() == '/') top.pop_back();
    const bool first = table_->rowCount() == 0;
    const int by = table_->isSortingEnabled() ? table_->horizontalHeader()->sortIndicatorSection() : -1;
    const Qt::SortOrder order = table_->horizontalHeader()->sortIndicatorOrder();
    table_->setSortingEnabled(false);
    table_->blockSignals(true);
    table_->setRowCount(0);
    table_->setRowCount(int(rows.size()));
    for (int r = 0; r < int(rows.size()); r++) {
        const ex::OutputSet& o = *rows[size_t(r)];
        const Kind kind = ex::output_kind(o);
        std::array<QString, C_N> text;
        std::array<QVariant, C_N> key;
        text[C_KIND] = QString::fromUtf8(runs::kind_name(kind));
        key[C_KIND] = r;                         // (the menus' order: by kind, box, particles, redshift, grid)
        text[C_SIM] = qs(o.sim.empty() ? std::filesystem::path(o.dir).filename().generic_string() : ex::output_group(o));
        if (o.box) {
            text[C_BOX] = QString::number(o.length()[0], 'f', 1);
            key[C_BOX] = o.length()[0];
        }
        if (o.run && o.run->particles > 0) {
            text[C_PARTICLES] = cube(o.run->particles, 3);
            key[C_PARTICLES] = double(o.run->particles);
        }
        if (o.redshift) {
            text[C_Z] = QString::number(*o.redshift, 'f', 2);
            key[C_Z] = *o.redshift;
        }
        if (o.snap) {
            text[C_SNAP] = QString("%1").arg(qlonglong(*o.snap), 3, 10, QChar('0'));
            key[C_SNAP] = double(*o.snap);
        }
        text[C_GRID] = cube(o.n, o.dim);
        key[C_GRID] = double(o.n);
        text[C_METHOD] = qs(ex::method_label(o));
        text[C_OUTPUT] = qs(o.prefix);
        const int64_t bytes = ex::output_bytes(o);
        text[C_SIZE] = bytes_text(bytes);
        key[C_SIZE] = double(bytes);
        if (const double t = ex::output_date(o); t > 0) {
            text[C_DATE] = QDateTime::fromSecsSinceEpoch(qint64(t)).toString("yyyy-MM-dd HH:mm");
            key[C_DATE] = t;
        }
        text[C_FOLDER] = qs(!top.empty() && o.dir.rfind(top + "/", 0) == 0 ? o.dir.substr(top.size() + 1) : o.dir);
        for (int c = 0; c < C_N; c++) {
            auto* it = new Cell(text[size_t(c)]);
            if (key[size_t(c)].isValid()) it->setData(kKey, key[size_t(c)]);
            it->setData(kOrder, r);
            it->setData(kRoot, qs(o.root));
            if (c == C_BOX || c == C_PARTICLES || c == C_Z || c == C_SNAP || c == C_GRID || c == C_SIZE)
                it->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
            if (c == C_FOLDER || c == C_OUTPUT) it->setToolTip(qs(o.root + ".*"));
            table_->setItem(r, c, it);
        }
    }
    table_->setSortingEnabled(true);
    table_->sortByColumn(by >= 0 ? by : int(C_KIND), by >= 0 ? order : Qt::AscendingOrder);
    if (first && !rows.empty()) fit_columns();
    table_->clearSelection();
    for (int r = 0; r < table_->rowCount(); r++)
        if (ss(table_->item(r, C_KIND)->data(kRoot).toString()) == keep) {
            table_->selectRow(r);
            table_->scrollToItem(table_->item(r, C_KIND), QAbstractItemView::PositionAtCenter);
        }
    table_->blockSignals(false);
    refilter();
}

// every column as wide as its texts, and the window as wide as the columns where the screen has the room; the folder,
// the longest, gets what is left of that ("TNG300/TNG30…/snapdir_099", whole in its tooltip)
void RunsDialog::fit_columns() {
    table_->horizontalHeader()->setStretchLastSection(false);     // (else the last one counts as wide as it is now)
    table_->resizeColumnsToContents();
    const int frame = table_->verticalScrollBar()->sizeHint().width() + 2 * table_->frameWidth() +
                      layout()->contentsMargins().left() + layout()->contentsMargins().right() + 2;
    const int room = (screen() ? screen()->availableGeometry().width() * 95 / 100 : width()) - frame;
    int others = 0;
    for (int c = 0; c < C_FOLDER; c++) {
        table_->setColumnWidth(c, table_->columnWidth(c) + 10);
        others += table_->columnWidth(c);
    }
    const int folder = std::max(160, std::min({table_->columnWidth(C_FOLDER) + 10, 340, room - others}));
    table_->setColumnWidth(C_FOLDER, folder);
    table_->horizontalHeader()->setStretchLastSection(true);
    resize(std::min(others + folder, room) + frame, height());
}

void RunsDialog::refilter() {
    const QStringList words = filter_->text().split(' ', Qt::SkipEmptyParts);
    std::set<QString> sims;
    int shown = 0;
    double bytes = 0;
    for (int r = 0; r < table_->rowCount(); r++) {
        QString all;
        for (int c = 0; c < C_N; c++) {
            // (a typed 1024^3 or 0.5 finds what the table writes 1024³, 0.50)
            all += table_->item(r, c)->text() + ' ';
        }
        all.replace(QString::fromUtf8("³"), "^3").replace(QString::fromUtf8("²"), "^2");
        bool on = true;
        for (QString w : words) {
            w.replace(QString::fromUtf8("³"), "^3").replace(QString::fromUtf8("²"), "^2");
            on = on && all.contains(w, Qt::CaseInsensitive);
        }
        table_->setRowHidden(r, !on);
        if (!on) continue;
        shown++;
        bytes += table_->item(r, C_SIZE)->data(kKey).toDouble();
        sims.insert(table_->item(r, C_KIND)->text() + '/' + table_->item(r, C_SIM)->text());
    }
    QString s = QString::number(shown) + (shown == 1 ? " set of grids of " : " sets of grids of ") +
                QString::number(sims.size()) + (sims.size() == 1 ? " simulation, " : " simulations, ") +
                bytes_text(int64_t(bytes));
    if (shown < table_->rowCount()) s += QString(" (%1 more hidden by the filter)").arg(table_->rowCount() - shown);
    if (table_->rowCount() == 0) s = "No grids yet: run the demo (Setup) or a Grids job first.";
    summary_->setText(s);
    sync_buttons();
}

}  // namespace lamina::app
