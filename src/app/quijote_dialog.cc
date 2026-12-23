// The Data tab's Quijote box... (quijote_dialog.h).
#include "quijote_dialog.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QEvent>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRegularExpressionValidator>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/runlog.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;

namespace {
std::string snapdir(int n) {
    char b[24];
    std::snprintf(b, sizeof b, "snapdir_%03d", n);
    return b;
}
std::string gb(double v) {
    char b[32];
    std::snprintf(b, sizeof b, v < 10 ? "%.1f GB" : "%.0f GB", v);
    return b;
}
std::string set_text(const quijote::Set& s) {
    std::string t = std::string(s.name) + "  (" + std::to_string(s.n) + "³";
    if (*s.about) t += ", " + std::string(s.about);
    return t + ")";
}
// what is in a folder of a download: its files and their size
std::pair<int, double> files_in(const fs::path& dir) {
    int n = 0;
    double bytes = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.is_regular_file(ec) && e.path().filename().string()[0] != '.') n++, bytes += double(e.file_size(ec));
    return {n, bytes};
}
}  // namespace

JobToRun quijote_job(const QuijoteSettings& q, const std::string& lamina) {
    JobToRun job;
    const std::string sim = q.sim(), root = runlog::expand_user(q.data_root), folder = root + "/Quijote/" + sim;
    // every snapshot that has arrived (the ticks say what to download); the names, as the folder may be a link to another disk
    std::vector<std::string> argv = {lamina, "quijote", q.download().into, "--out", root, "--cosmology", q.cosmology, "--realization", q.realization};
    if (q.delete_source) argv.push_back("--delete-source");
    job.steps.push_back(jobs::Step{"create the simulation's folder", {"mkdir", "-p", folder}, jobs::Env{}, "", ""});
    job.steps.push_back(jobs::Step{"set up " + sim, argv, jobs::Env{}, folder + "/quijote.runlog", ""});
    job.kind = "quijote";
    job.spec = json::object{{"sim", sim}, {"folder", folder}};
    return job;
}

QuijoteDialog::QuijoteDialog(QWidget* parent, const std::string& data_root) : QDialog(parent), data_root_(data_root) {
    setWindowTitle("Quijote box");
    auto* col = new QVBoxLayout(this);
    auto* intro = new QLabel(qs(
        "The <a href=\"" + std::string(quijote::kDocs) + "\">Quijote simulations</a>: thousands of dark matter boxes of "
        "1000 Mpc/h (1.5 Gpc) a side, larger than TNG-Cluster's 1 Gpc, each with other initial conditions or another "
        "cosmology. They download through Globus: a free account (a Google, ORCID or university sign-in will do) and "
        "<a href=\"https://www.globus.org/globus-connect-personal\">Globus Connect Personal</a> running on this computer, "
        "with an external disk ticked under its Preferences, Access."));
    intro->setWordWrap(true);
    intro->setOpenExternalLinks(true);
    col->addWidget(intro);
    auto* f = new QFormLayout;
    set_ = new QComboBox;
    set_->setObjectName("set");
    for (const auto& s : quijote::sets()) set_->addItem(qs(set_text(s)), QString(s.name));
    set_tip(set_, "The set: which cosmology, start and particle count. 'lamina quijote --list' has the parameters");
    connect(set_, &QComboBox::currentIndexChanged, this, [this](int) { refresh(); });
    f->addRow("Set", set_);
    run_no_ = new QLineEdit("0");
    run_no_->setObjectName("run");
    run_no_->setValidator(new QRegularExpressionValidator(QRegularExpression("[A-Za-z0-9_]+"), run_no_));
    set_tip(run_no_, "The box's folder in its set: a number from 0, or a paired fixed run's name (they begin with NCV). Each has initial "
                     "conditions of its own");
    connect(run_no_, &QLineEdit::textChanged, this, [this](const QString&) { refresh(); });
    f->addRow("Box", run_no_);
    auto* zs = new QHBoxLayout;
    for (const auto& [n, z] : quijote::snapshots()) {
        auto* cb = new QCheckBox("z = " + QString::number(z));
        cb->setObjectName(qs(snapdir(n)));
        cb->setChecked(n == 4);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { refresh(); });
        zs->addWidget(cb);
        snaps_.push_back(cb);
    }
    zs->addStretch(1);
    f->addRow("Snapshots", zs);
    ics_ = new QCheckBox("Initial conditions too");
    ics_->setObjectName("ics");
    set_tip(ics_, "Not needed: the boxes start on a regular grid, and each particle's place on it follows from its ID. With "
                  "them the initial positions are those at z = 127");
    connect(ics_, &QCheckBox::toggled, this, [this](bool) { refresh(); });
    f->addRow("", ics_);
    into_ = new QLineEdit(data_root_.empty() ? QString() : qs(quijote::download_folder(runlog::expand_user(data_root_))));
    into_->setObjectName("into");
    connect(into_, &QLineEdit::textChanged, this, [this](const QString&) { refresh(); });
    f->addRow("Download into", dir_row(into_, [this] {
                  const QString d = QFileDialog::getExistingDirectory(this, "The folder for Quijote's downloads", into_->text());
                  if (!d.isEmpty()) into_->setText(d);
              }));
    needs_ = new QLabel;
    needs_->setObjectName("needs");
    needs_->setWordWrap(true);
    needs_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    f->addRow("On Globus", needs_);
    globus_ = new QPushButton("Open on Globus");
    globus_->setToolTip("The box's folder in Globus' web app: sign in, tick the folders named above, choose this computer and "
                        "the folder to download into on the other side, and press Start");
    connect(globus_, &QPushButton::clicked, this, [this](bool) { QDesktopServices::openUrl(QUrl(qs(settings().download().url))); });
    copy_ = new QPushButton("Copy as commands");
#ifdef _WIN32
    const char* terminal = "PowerShell";
#else
    const char* terminal = "a terminal";
#endif
    copy_->setToolTip(QString("The same transfer for ") + terminal + " with Globus' own program (pip install globus-cli, then once: globus "
                      "login)");
    connect(copy_, &QPushButton::clicked, this, [this](bool) {
        QString text;
        for (const auto& c : settings().download().commands) text += qs(c) + "\n";
        QApplication::clipboard()->setText(text);
        result_->setText("Copied.");
    });
    f->addRow("", button_row({globus_, copy_}));
    found_ = new QLabel;
    found_->setObjectName("found");
    found_->setWordWrap(true);
    f->addRow("Downloaded", found_);
    delete_ = new QCheckBox("Delete the download once the box is set up and checked");
    delete_->setObjectName("delete_source");
    f->addRow("", delete_);
    run_ = new QPushButton("Set it up in the run panel");
    run_->setToolTip("lamina quijote: checks the files, writes the box into the data root as one file per snapshot, with the "
                     "initial positions, numbered as TNG's snapshots at the same redshifts (z = 0: 099)");
    connect(run_, &QPushButton::clicked, this, [this](bool) {
        if (start_job && start_job(quijote_job(settings(), jobs::places().repo + "/lamina"))) accept();
        else result_->setText("The run panel is busy: try again when its job has finished.");
    });
    use_ = new QPushButton("Use it on the Grids tab");
    use_->setToolTip("The Grids tab on this box, once it is set up");
    connect(use_, &QPushButton::clicked, this, [this](bool) {
        if (!use_simulation) return;
        use_simulation(settings().sim());
        accept();
    });
    f->addRow("", button_row({run_, use_}));
    col->addLayout(f);
    result_ = new QLabel;
    result_->setObjectName("result");
    result_->setWordWrap(true);
    col->addWidget(result_);
    auto* close = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(close, &QDialogButtonBox::rejected, this, &QDialog::reject);
    col->addWidget(close);
    resize(720, sizeHint().height());
    refresh();
}

bool QuijoteDialog::event(QEvent* e) {
    if (e->type() == QEvent::WindowActivate) refresh();
    return QDialog::event(e);
}

QuijoteSettings QuijoteDialog::settings() const {
    QuijoteSettings q;
    q.cosmology = ss(set_->currentData().toString());
    q.realization = ss(run_no_->text());
    q.into = runlog::expand_user(ss(into_->text().trimmed()));
    q.data_root = data_root_;
    q.snaps.clear();
    for (size_t n = 0; n < snaps_.size(); n++)
        if (snaps_[n]->isChecked()) q.snaps.push_back(int(n));
    q.ics = ics_->isChecked();
    q.delete_source = delete_->isChecked();
    return q;
}

void QuijoteDialog::refresh() {
    const QuijoteSettings q = settings();
    const quijote::Set* set = quijote::find_set(q.cosmology);
    const bool standard = quijote::standard_snapshots(q.cosmology), named = !q.realization.empty();
    for (auto* cb : snaps_) cb->setEnabled(standard);
    const quijote::Download d = q.download();
    const std::string into = q.into.empty() ? ". Choose the folder to download into first." : ", into " + quijote::globus_path(d.into);
    std::string what;
    for (const auto& folder : d.folders) what += (what.empty() ? "" : ", ") + folder.substr(0, folder.size() - 1);
    if (!standard)
        what = "/Snapshots/" + q.cosmology + "/" + q.realization + ": this set numbers its snapshots differently (" + set->about +
               "). Download the ones you want" + into;
    else if (what.empty()) what = "tick a snapshot.";
    else what += ": about " + gb(d.gb) + into;
    if (set && set->n > 512)
        what += std::string(what.back() == '.' ? "" : ".") + " A " + std::to_string(set->n) + "³ box has 8 times the particles: PS-DTFE then needs more than 64 GB of memory.";
    needs_->setText(qs(what));

    // what has arrived: the snapshots' folders, or the files themselves
    std::string there;
    bool some = false;
    std::error_code ec;
    if (named && !q.into.empty())
        for (const auto& e : fs::directory_iterator(d.into, ec)) {
            const std::string n = e.path().filename().string();
            if (n.rfind("snapdir_", 0) != 0 && n != "ICs" && n.rfind("snap_", 0) != 0) continue;
            const auto [files, bytes] = e.is_directory(ec) ? files_in(e.path()) : std::pair{1, double(e.file_size(ec))};
            if (!files) continue;
            there += (there.empty() ? "" : ", ") + n + " (" + std::to_string(files) + (files == 1 ? " file, " : " files, ") + gb(bytes / 1e9) + ")";
            some = some || n != "ICs";
        }
    found_->setText(there.empty() ? "nothing in that folder yet" : qs(there));
    const std::string sim = data_root_.empty() ? "" : jobs::sim_dir(q.sim(), runlog::expand_user(data_root_));
    // quijote.json is written last, once the snapshots and the initial positions are there
    const bool begun = !sim.empty() && fs::is_directory(sim, ec) && !fs::is_empty(sim, ec);
    const bool made = begun && fs::exists(fs::path(sim) / "quijote.json", ec) && fs::exists(fs::path(sim) / "combined_ics.hdf5", ec);
    globus_->setEnabled(named);
    copy_->setEnabled(named && !q.into.empty() && !d.folders.empty());
    run_->setEnabled(named && some && jobs::root_ok(data_root_));
    use_->setEnabled(made && static_cast<bool>(use_simulation));
    result_->setText(!jobs::root_ok(data_root_) ? "Choose the data folder first (the Data tab's Data root): the box goes in there."
                     : made ? qs(q.sim() + " is set up in " + sim + ".")
                     : begun && some ? qs(q.sim() + "'s set-up has not finished: its log is " + sim + "/quijote.runlog.")
                                     : QString());
    // the texts wrap, and take more lines or fewer
    layout()->activate();
    if (const int h = layout()->totalHeightForWidth(width()); h > height()) resize(width(), h);
}

}  // namespace lamina::app
