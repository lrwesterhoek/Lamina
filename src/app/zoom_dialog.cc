// The twin dialog's "Zoom in on a cluster..." (zoom_dialog.h).
#include "zoom_dialog.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include <QAbstractItemView>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QProcess>
#include <QPushButton>
#include <QTableWidget>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/runlog.h"
#include "../analysis/util.h"
#include "twin_dialog.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;

namespace {
constexpr int kClusters = 50;       // in the table
std::string trimmed(const QLineEdit* e) { return e->text().trimmed().toStdString(); }
std::string text_of(const char* f, double v) {
    char b[48];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
}  // namespace

std::string zoom_folder_default(const std::string& twin, int halo, int refine) {
    const std::string t = twin.substr(0, twin.find_last_not_of('/') + 1);
    return t + "-zoom-halo" + std::to_string(halo) + "-" + std::to_string(refine) + "x";
}

std::vector<std::string> ZoomSettings::argv(const std::string& lamina) const {
    return {lamina,     "zoom", runlog::expand_user(twin), "--halo", std::to_string(halo), "--number", std::to_string(kClusters), "--refine",
            std::to_string(refine), "--redshifts", redshifts, "--out", runlog::expand_user(folder)};
}

JobToRun zoom_job(const ZoomSettings& z, const std::string& lamina) {
    JobToRun job;
    const std::string folder = runlog::expand_user(z.folder);
    const bool resume = fs::exists(folder + "/tree/restart.hdf5");
    const std::vector<std::string> argv = resume ? std::vector<std::string>{lamina, "zoom", folder, "--continue"} : z.argv(lamina);
    job.steps.push_back(jobs::Step{"create the zoom's folder", {"mkdir", "-p", folder}, jobs::Env{}, "", ""});
    job.steps.push_back(jobs::Step{"lamina zoom on cluster " + std::to_string(z.halo) + ", " + std::to_string(z.refine) + "\xC3\x97 the particles per axis" +
                                       (resume ? " (going on with a stopped run)" : ""),
                                   argv, jobs::Env{}, folder + "/zoom.runlog", ""});
    job.steps.push_back(jobs::Step{"the cluster's density profile and a map of it",
                                   {jobs::analysis_python(), jobs::places().repo + "/python/plot/plot_zoom.py", folder, "--map"}, jobs::Env{}, "", ""});
    job.kind = "zoom";
    job.spec = json::object{{"twin", z.twin}, {"halo", z.halo}, {"refine", z.refine}, {"folder", folder}, {"redshifts", z.redshifts}};
    return job;
}

ZoomDialog::ZoomDialog(QWidget* parent, const std::string& twin) : QDialog(parent) {
    setWindowTitle("Zoom simulation of a cluster");
    auto* col = new QVBoxLayout(this);
    auto* intro = new QLabel("Simulates one cluster of a finished lattice twin again with more particles; the rest of the box "
                             "stays, in larger particles. The run is lamina's own: no other program is needed.");
    intro->setWordWrap(true);
    col->addWidget(intro);
    auto* f = new QFormLayout;
    twin_ = new QLineEdit(qs(twin));
    twin_->setObjectName("twin");
    twin_->setPlaceholderText("the folder of a finished lattice twin");
    connect(twin_, &QLineEdit::textChanged, this, [this](const QString&) {
        table_->setRowCount(0);
        refresh();
    });
    f->addRow("Lattice twin", dir_row(twin_, [this] {
                  const QString d = QFileDialog::getExistingDirectory(this, "The lattice twin's folder", twin_->text());
                  if (!d.isEmpty()) twin_->setText(d);
              }));
    table_ = new QTableWidget(0, 5);
    table_->setObjectName("clusters");
    table_->setHorizontalHeaderLabels({"M200c [M⊙]", "R200c [Mpc]", "particles", "place [Mpc/h]", "nearest heavier one [Mpc]"});
    table_->verticalHeader()->setVisible(true);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setStretchLastSection(true);
    table_->setMinimumHeight(200);
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { refresh(); });
    f->addRow("Clusters", table_);
    refine_ = new QComboBox;
    refine_->setObjectName("refine");
    for (int m : {2, 4, 8}) refine_->addItem(qs(std::to_string(m) + "\xC3\x97 the particles per axis (" + std::to_string(m * m * m) + "\xC3\x97 finer in mass)"), m);
    refine_->setCurrentIndex(1);
    connect(refine_, &QComboBox::currentIndexChanged, this, [this](int) { refresh(); });
    f->addRow("Refine", refine_);
    redshifts_ = new QLineEdit("0");
    redshifts_->setObjectName("redshifts");
    redshifts_->setPlaceholderText("comma separated, e.g. 0,0.5,1,2");
    redshifts_->setToolTip("The redshifts the run writes a snapshot at");
    f->addRow("Output redshifts", redshifts_);
    folder_ = new QLineEdit;
    folder_->setObjectName("folder");
    connect(folder_, &QLineEdit::textEdited, this, [this](const QString&) {
        folder_edited_ = true;
        refresh();
    });
    f->addRow("Folder", dir_row(folder_, [this] {
                  const QString d = QFileDialog::getExistingDirectory(this, "The zoom's folder", folder_->text());
                  if (d.isEmpty()) return;
                  folder_->setText(d);
                  folder_edited_ = true;
                  refresh();
              }));
    col->addLayout(f);
    auto* buttons = new QHBoxLayout;
    find_ = new QPushButton("Find clusters");
    find_->setToolTip("The most massive clusters of the twin's snapshot closest to redshift 0 (kept in its folder)");
    connect(find_, &QPushButton::clicked, this, [this](bool) { find_clusters(); });
    estimate_ = new QPushButton("What it takes");
    estimate_->setToolTip("The particles, memory and disk of this zoom; writes nothing");
    connect(estimate_, &QPushButton::clicked, this, [this](bool) { estimate(); });
    run_ = new QPushButton("Run in the run panel");
    run_->setToolTip("lamina zoom in the run panel: initial conditions, then the run (its log, Stop). A run that was stopped goes on "
                     "from its last restart file");
    connect(run_, &QPushButton::clicked, this, [this](bool) {
        if (start_job && start_job(zoom_job(settings(), jobs::places().repo + "/lamina"))) accept();
        else result_->setText("The run panel is busy: try again when its job has finished.");
    });
    use_ = new QPushButton("Use its last snapshot on the Grids tab");
    use_->setToolTip("The Grids tab on this zoom: PS-DTFE in a window around the cluster, every particle size read, its output "
                     "in the zoom's folder");
    connect(use_, &QPushButton::clicked, this, [this](bool) {
        if (!use_zoom) return;
        use_zoom(runlog::expand_user(trimmed(folder_)));
        accept();
    });
    for (QPushButton* b : {find_, estimate_, run_, use_}) buttons->addWidget(b);
    buttons->addStretch(1);
    col->addLayout(buttons);
    result_ = new QLabel;
    result_->setObjectName("result");
    result_->setWordWrap(true);
    result_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    col->addWidget(result_);
    auto* close = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(close, &QDialogButtonBox::rejected, this, &QDialog::reject);
    col->addWidget(close);
    refresh();
    resize(760, sizeHint().height());
}

ZoomDialog::~ZoomDialog() {
    if (!proc_) return;
    proc_->disconnect(this);
    proc_->kill();
    proc_->waitForFinished(2000);
    if (searching) searching(false);
}

ZoomSettings ZoomDialog::settings() const {
    ZoomSettings z;
    z.twin = trimmed(twin_);
    z.halo = std::max(0, table_->currentRow()) + 1;
    z.refine = refine_->currentData().toInt();
    std::string r = trimmed(redshifts_);
    r.erase(std::remove(r.begin(), r.end(), ' '), r.end());
    z.redshifts = r.empty() ? "0" : r;
    z.folder = trimmed(folder_);
    return z;
}

void ZoomDialog::refresh() {
    const std::string twin = trimmed(twin_);
    const bool chosen = table_->currentRow() >= 0 && table_->rowCount() > 0, ready = !twin_snapshots(twin).empty();
    if (!folder_edited_) folder_->setText(chosen && !twin.empty() ? qs(zoom_folder_default(twin, settings().halo, settings().refine)) : QString());
    const std::string folder = trimmed(folder_);
    std::error_code ec;
    const bool stopped = !folder.empty() && fs::exists(runlog::expand_user(folder) + "/tree/restart.hdf5", ec);
    const bool finished = !stopped && !folder.empty() && !twin_snapshots(folder).empty();
    find_->setEnabled(!proc_ && ready);
    estimate_->setEnabled(!proc_ && chosen);
    run_->setEnabled(!proc_ && !folder.empty() && (stopped || (chosen && !finished)));
    use_->setEnabled(!proc_ && finished && static_cast<bool>(use_zoom));
    if (proc_) return;
    if (!twin.empty() && !ready) result_->setText("No snapshots in this folder: the twin has to be finished first.");
    else if (stopped) result_->setText("This zoom's run stopped: Run goes on with it.");
    else if (finished) result_->setText("This zoom is done.");
    else result_->setText(chosen ? "" : "Find the twin's clusters, then choose one.");
}

void ZoomDialog::run(const std::vector<std::string>& args, bool list) {
    if (proc_) return;
    proc_ = new QProcess(this);
    connect(proc_, &QProcess::finished, this, [this, list](int code, QProcess::ExitStatus how) { ended(how == QProcess::NormalExit ? code : -1, list); });
    connect(proc_, &QProcess::errorOccurred, this, [this, list](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) ended(-2, list);
    });
    QStringList a;
    for (const std::string& s : args) a << qs(s);
    refresh();
    proc_->start(qs(jobs::places().repo + "/lamina"), a);
}

void ZoomDialog::find_clusters() {
    if (proc_) return;
    if (searching) searching(true);
    result_->setText("Looking for the twin's clusters (minutes for a large twin, the first time)...");
    run({"zoom", runlog::expand_user(trimmed(twin_)), "--list", "--json", "--number", std::to_string(kClusters)}, true);
}

void ZoomDialog::estimate() {
    std::vector<std::string> a = settings().argv("");
    a.erase(a.begin());
    a.push_back("--write-only");
    result_->setText("Tracing the cluster's matter back...");
    run(a, false);
}

void ZoomDialog::wait() {
    if (QProcess* p = proc_) p->waitForFinished(-1);
}

void ZoomDialog::ended(int code, bool list) {
    QProcess* p = proc_;
    if (!p) return;
    proc_ = nullptr;
    const std::string out = p->readAllStandardOutput().toStdString();
    const QString err = QString::fromUtf8(p->readAllStandardError()).trimmed();
    p->deleteLater();
    if (list && searching) searching(false);
    QString words = code == -2 ? QString("lamina did not start: build it with make lamina") : err;
    if (list && code == 0) {
        try {
            show_clusters(out);
            words = table_->rowCount() ? "" : "No cluster of 100 particles or more in this twin.";
        } catch (const std::exception& e) {
            words = e.what();
        }
    }
    refresh();
    if (!words.isEmpty()) result_->setText(words);
}

void ZoomDialog::show_clusters(const std::string& text) {
    const json::value v = parse_json(text);
    const json::array& l = v.as_object().at("clusters").as_array();
    const double h = json_num(v.as_object().at("h"));      // (the list has masses in Msun and lengths in Mpc/h)
    table_->blockSignals(true);
    table_->setRowCount(int(l.size()));
    for (int i = 0; i < int(l.size()); ++i) {
        const json::object& c = l[size_t(i)].as_object();
        const json::array& x = c.at("x_mpc_h").as_array();
        const json::value* next = c.if_contains("next_heavier_mpc_h");
        const std::string cells[] = {text_of("%.2e", json_num(c.at("m200c_msun"))), text_of("%.2f", json_num(c.at("r200c_mpc_h")) / h),
                                     std::to_string(json_int(c.at("fof_particles"))),
                                     text_of("%.1f, ", json_num(x.at(0))) + text_of("%.1f, ", json_num(x.at(1))) + text_of("%.1f", json_num(x.at(2))),
                                     next ? text_of("%.1f", json_num(*next) / h) : "\xE2\x80\x93"};
        for (int k = 0; k < 5; ++k) table_->setItem(i, k, new QTableWidgetItem(qs(cells[k])));
    }
    table_->blockSignals(false);
    if (!l.empty()) table_->selectRow(0);
}

}  // namespace lamina::app
