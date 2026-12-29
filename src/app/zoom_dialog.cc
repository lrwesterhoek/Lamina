// The Zoom in on a cluster window (zoom_dialog.h).
#include "zoom_dialog.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include <QAbstractItemView>
#include <QComboBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/runs/runlog.h"
#include "../analysis/base/util.h"
#include "../analysis/sim/zoom_ics.h"
#include "app_style.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace fs = std::filesystem;
using simjobs::kZoomClusters;
using simjobs::RunState;
using simjobs::ZoomSettings;

namespace {
std::string trimmed(const QLineEdit* e) { return e->text().trimmed().toStdString(); }
std::string text_of(const char* f, double v) {
    char b[48];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
}  // namespace

ZoomDialog::ZoomDialog(QWidget* parent, const std::string& data_root, const std::string& dmo)
    : SimWindow(parent, "Zoom in on a cluster"), data_root_(data_root) {
    QFormLayout* f = add_form();
    dmo_ = new QComboBox;
    dmo_->setObjectName("dmo");
    dmo_->setPlaceholderText("no finished simulation in the data folder");
    dmo_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    connect(dmo_, &QComboBox::currentIndexChanged, this, [this](int) {
        if (!filling_) dmo_changed();
    });
    auto* other = new QToolButton;
    other->setText("…");
    other->setToolTip("Another finished run's folder");
    connect(other, &QToolButton::clicked, this, [this](bool) {
        const QString d = QFileDialog::getExistingDirectory(this, "A finished run's folder", dmo_->currentData().toString());
        if (!d.isEmpty()) choose_dmo(ss(d));
    });
    auto* tr = beside();
    tr->addWidget(dmo_, 1);
    tr->addWidget(other);
    f->addRow("Simulation", tr);

    table_ = new QTableWidget(0, 5);
    table_->setObjectName("clusters");
    table_->setHorizontalHeaderLabels({"M200c (M⊙)", "R200c (Mpc)", "FoF particles", "Position (Mpc)", "Nearest heavier (Mpc)"});
    line_up_right(table_, {0, 1, 2, 3, 4});
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->horizontalHeader()->setHighlightSections(false);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    for (int c : {3, 4}) table_->horizontalHeader()->setSectionResizeMode(c, QHeaderView::ResizeToContents);
    table_->setMinimumHeight(210);
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] {
        if (filling_) return;
        drop_estimate();
        default_folder();
        changed();
    });
    find_ = make_button("find", "Find clusters", "The " + QString::number(kZoomClusters) + " most massive, at the snapshot nearest z = 0",
                        [this] { find_clusters(); });
    table_note_ = note();
    table_note_->setObjectName("found_clusters");
    auto* cl = below();
    cl->addWidget(table_, 1);
    auto* under = beside();
    under->addWidget(find_);
    under->addWidget(table_note_, 1);
    cl->addLayout(under);
    f->addRow("Clusters", cl);

    refine_ = new QComboBox;
    refine_->setObjectName("refine");
    for (int m : {2, 4, 8}) refine_->addItem(qs(std::to_string(m) + "× per axis (particles " + std::to_string(m * m * m) + "× lighter)"), m);
    refine_->setCurrentIndex(1);
    connect(refine_, &QComboBox::currentIndexChanged, this, [this](int) {
        drop_estimate();
        default_folder();
        changed();
    });
    f->addRow("Refine", refine_);
    redshifts_ = new QLineEdit("0");
    redshifts_->setObjectName("redshifts");
    redshifts_->setPlaceholderText("0, 0.5, 1");
    redshifts_->setToolTip("Below 0 is the future, down to -0.99");
    connect(redshifts_, &QLineEdit::textChanged, this, [this](const QString&) {
        drop_estimate();
        changed();
    });
    f->addRow("Snapshots at z =", redshifts_);
    folder_ = new QLineEdit;
    folder_->setObjectName("folder");
    connect(folder_, &QLineEdit::textEdited, this, [this](const QString&) {
        folder_edited_ = !folder_->text().trimmed().isEmpty();
        drop_estimate();
        changed();
    });
    path_row(f, "Folder", folder_, [this] { return QFileDialog::getExistingDirectory(this, "The zoom's folder", folder_->text()); });
    needs_ = new RowText("needs");
    estimate_ = make_button("estimate", "Work it out", "", [this] { estimate(); });
    auto* nr = new WrapRow;
    nr->addWidget(estimate_);
    nr->join();
    nr->addWidget(needs_, 1);
    f->addRow("Needs", nr);
    ask_ = new Ask(this);

    use_ = make_button("use", "Use on the Grids tab", "Its last snapshot, in a window around the cluster", [this] {
        if (!use_zoom) return;
        use_zoom(runlog::expand_user(trimmed(folder_)));
        accept();
    });
    draw_ = make_button("draw", "Draw its figures", "Density profile and map, for the Figures tab", [this] {
        ZoomSettings z = settings();
        z.figures = true;
        hand_over(jobqueue::Built::of(z.kind(), z.to_dict()));
    });
    add_footer({use_, draw_}, {use_, draw_});
    resize(760, 200);
    fill_dmos(dmo);
    dmo_changed();
}

ZoomDialog::~ZoomDialog() { searching = nullptr; }      // (the app quits: nobody wants to hear of it)

void ZoomDialog::end_search() {
    if (!searching_) return;
    searching_ = false;
    if (searching) searching(false);
}

void ZoomDialog::drop_estimate() {
    if (estimating_) ask_->stop(), estimating_ = false;
    refused_ = false;
    needs_->say("");
}

std::string ZoomDialog::dmo() const { return ss(dmo_->currentData().toString()); }

std::string ZoomDialog::snapshot_now() const {
    const std::string file = simjobs::cluster_snapshot(dmo());
    return file.empty() ? "" : file + " " + cache_file_stamp(file);
}

// the finished runs of the data folder, and 'keep' wherever it is
void ZoomDialog::fill_dmos(const std::string& keep) {
    filling_ = true;
    dmo_->clear();
    auto add = [&](const std::string& folder, const runs::Run* r) {
        const std::string size = r ? r->size_text() : "";
        dmo_->addItem(qs(name_of(folder) + (size.empty() ? "" : "  (" + size + ")")), qs(folder));
        dmo_->setItemData(dmo_->count() - 1, qs(folder), Qt::ToolTipRole);
    };
    for (const auto& r : simjobs::zoom_parents(data_root_)) add(r->folder, r.get());
    if (!keep.empty() && dmo_->findData(qs(keep)) < 0) add(keep, runs::read_run(keep).get());
    dmo_->setCurrentIndex(keep.empty() ? (dmo_->count() ? 0 : -1) : dmo_->findData(qs(keep)));
    filling_ = false;
}

void ZoomDialog::choose_dmo(const std::string& folder) {
    std::string at = runlog::expand_user(folder);
    while (at.size() > 1 && at.back() == '/') at.pop_back();
    const std::string was = dmo();
    fill_dmos(at.empty() ? was : at);             // (the runs that have finished since are in the list too)
    // (another run, or the same one with other snapshots than the table was made from)
    if (dmo() != was || (!listed_.empty() && listed_ != snapshot_now())) dmo_changed();
    else refresh();
}

void ZoomDialog::runs_changed() {
    runs_changed_ = ask_->going();
    if (runs_changed_) refresh();
    else choose_dmo("");
}

void ZoomDialog::set_data_root(const std::string& root) {
    const std::string was = runlog::expand_user(data_root_), now = runlog::expand_user(root);
    data_root_ = root;
    if (now != was && !was.empty() && !dmo().empty() && (dmo() + "/").rfind(was + (was.back() == '/' ? "" : "/"), 0) == 0) {
        fill_dmos("");                            // (a run of the other data folder: this one has its own)
        dmo_changed();
    } else {
        runs_changed();
    }
}

void ZoomDialog::dmo_changed() {
    end_search();
    ask_->stop();
    filling_ = true;
    table_->setRowCount(0);
    filling_ = false;
    listed_.clear(), said_.clear(), snapshot_ = -1;
    drop_estimate();
    folder_edited_ = false;
    default_folder();
    changed();
    if (simjobs::clusters_known(dmo())) find_clusters();
}

void ZoomDialog::default_folder() {
    if (folder_edited_) return;
    const ZoomSettings z = settings();
    folder_->setText(z.halo && !z.dmo.empty() ? qs(simjobs::zoom_folder_default(z.dmo, z.halo, z.refine)) : QString());
}

ZoomSettings ZoomDialog::settings() const {
    ZoomSettings z;
    z.dmo = dmo();
    z.halo = table_->rowCount() ? table_->currentRow() + 1 : 0;
    z.snapshot = z.halo ? snapshot_ : -1;
    z.refine = refine_->currentData().toInt();
    z.redshifts = simjobs::redshift_arg(trimmed(redshifts_));
    z.folder = trimmed(folder_);
    return z;
}

SimWindow::Found ZoomDialog::found(const simjobs::SimJob& job) const {
    const std::string& folder = static_cast<const ZoomSettings&>(job).folder;
    const RunState st = simjobs::run_state(folder);
    if (simjobs::folder_kind(folder) != "zoom") return {};
    if (st.what == RunState::finished)
        return {"Finished: " + QString::number(st.there) + (st.there == 1 ? " snapshot" : " snapshots"), true};
    if (st.what == RunState::stopped && !st.code.empty()) {
        // (which one: the rows above can say another cluster)
        const auto z = simjobs::zoom_in(folder);
        const QString what = z && z->halo ? "Cluster " + QString::number(z->halo) + " of " + qs(name_of(z->dmo)) + " at " + QString::number(z->refine) + "× stopped" : QString("Stopped");
        return {what + (st.wanted ? " after " + QString::number(st.there) + " of " + QString::number(st.wanted) + (st.wanted == 1 ? " snapshot" : " snapshots") + (z ? " (z = " + qs(z->redshifts) + ")" : QString()) : QString()) +
                ": Run continues it"};
    }
    return {};
}

void ZoomDialog::update_rows() {
    const ZoomSettings z = settings();
    if (simjobs::run_state(z.folder).what != RunState::none) drop_estimate();       // (what is there is not what was worked out)
    const bool asked = ask_->going();
    find_->setEnabled(!asked && !z.dmo.empty() && simjobs::run_state(z.dmo).what == RunState::finished);
    estimate_->setEnabled(!asked && z.halo > 0 && simjobs::run_state(z.folder).what == RunState::none);
    use_->setEnabled(static_cast<bool>(use_zoom));
    if (!searching_) table_note_->setText(table_->rowCount() ? QString::number(table_->rowCount()) + (table_->rowCount() == 1 ? " cluster" : " clusters") + " at z = " + at_z_ : said_);
}

void ZoomDialog::find_clusters() {
    const std::string of = dmo();
    if (of.empty() || ask_->going()) return;
    const bool known = simjobs::clusters_known(of);
    said_.clear();
    drop_estimate();                                 // (the table starts at its first cluster again)
    if (!known) {
        searching_ = true;
        if (searching) searching(true);
        table_note_->setText("Looking for clusters…");
    }
    ask_->start({"zoom", of, "--list", "--json", "--number", std::to_string(kZoomClusters)}, [this](int code, const std::string& out, const QString& err) {
        end_search();
        said_ = code == 0 ? QString("No cluster of 100 particles or more") : refusal(err);
        filling_ = true;
        table_->setRowCount(0);                     // (an earlier search's, when this one has failed)
        filling_ = false;
        if (code == 0) {
            try {
                show_clusters(out);
            } catch (const std::exception& e) {
                said_ = e.what();
            }
        }
        default_folder();
        changed();
        if (runs_changed_) runs_changed();
    });
    refresh();
}

void ZoomDialog::estimate() {
    if (ask_->going()) return;
    ZoomSettings z = settings();
    if (z.folder.empty()) z.folder = simjobs::zoom_folder_default(z.dmo, z.halo, z.refine);
    std::vector<std::string> a = z.argv("lamina");
    a.erase(a.begin());
    a.push_back("--write-only");
    refused_ = false;
    needs_->say("Working it out…");
    estimating_ = true;
    ask_->start(a, [this](int code, const std::string&, const QString& err) {
        estimating_ = false;
        refused_ = code != 0;
        // (the line on the region and its lattice sites is for the log)
        QStringList l = err.split('\n');
        l.removeIf([](const QString& s) { return s.contains(kZoomSites); });
        needs_->say(code == 0 ? needs_text(l.join('\n')) : refusal(err));
        refresh();
        if (runs_changed_) runs_changed();
    });
    refresh();
}

void ZoomDialog::show_clusters(const std::string& text) {
    const json::value v = parse_json(text);
    const json::array& l = v.as_object().at("clusters").as_array();
    const double h = json_num(v.as_object().at("h"));      // (the list has masses in Msun and lengths in Mpc/h)
    listed_ = snapshot_now();
    snapshot_ = std::atoi(fs::path(json_str(v.as_object().at("snapshot"))).stem().generic_string().substr(9).c_str());        // (snapshot_NNN)
    at_z_ = QString::number(json_num(v.as_object().at("redshift")), 'g', 3);
    filling_ = true;
    table_->setRowCount(int(l.size()));
    for (int i = 0; i < int(l.size()); ++i) {
        const json::object& c = l[size_t(i)].as_object();
        const json::array& x = c.at("x_mpc_h").as_array();
        const json::value* next = c.if_contains("next_heavier_mpc_h");
        const std::string cells[] = {text_of("%.2e", json_num(c.at("m200c_msun"))), text_of("%.2f", json_num(c.at("r200c_mpc_h")) / h),
                                     ss(QLocale(QLocale::English).toString(qlonglong(json_int(c.at("fof_particles"))))),
                                     text_of("%.1f, ", json_num(x.at(0)) / h) + text_of("%.1f, ", json_num(x.at(1)) / h) + text_of("%.1f", json_num(x.at(2)) / h),
                                     next ? text_of("%.1f", json_num(*next) / h) : "–"};
        for (int k = 0; k < 5; ++k) {
            auto* it = new QTableWidgetItem(qs(cells[k]));
            it->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
            table_->setItem(i, k, it);
        }
    }
    if (!l.empty()) table_->selectRow(0);
    filling_ = false;
}

}  // namespace lamina::app
