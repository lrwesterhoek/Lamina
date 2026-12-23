// The Quijote box window (quijote_dialog.h).
#include "quijote_dialog.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDesktopServices>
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
using simjobs::QuijoteSettings;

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
        if (e.is_regular_file(ec) && e.path().filename().generic_string()[0] != '.') n++, bytes += double(e.file_size(ec));
    return {n, bytes};
}
}  // namespace

QuijoteDialog::QuijoteDialog(QWidget* parent, const std::string& data_root) : SimWindow(parent, "Quijote box"), data_root_(data_root) {
    QLabel* intro = add_text();
    intro->setText(qs("The <a href=\"" + std::string(quijote::kDocs) + "\">Quijote simulations</a> are thousands of dark matter boxes of 1000 Mpc/h (1.5 Gpc) a "
                      "side, each with other initial conditions or another cosmology."));
    intro->setOpenExternalLinks(true);

    QFormLayout* f = add_form("1. Choose a box");
    set_ = new QComboBox;
    set_->setObjectName("set");
    for (const auto& s : quijote::sets()) set_->addItem(qs(set_text(s)), QString(s.name));
    set_tip(set_, "The set: which cosmology, start and particle count. 'lamina quijote --list' has the parameters");
    connect(set_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Set", set_);
    run_no_ = new QLineEdit("0");
    run_no_->setObjectName("run_no");
    run_no_->setValidator(new QRegularExpressionValidator(QRegularExpression("[A-Za-z0-9_]+"), run_no_));
    set_tip(run_no_, "The box's folder in its set: a number from 0, or a paired fixed run's name (they begin with NCV). Each has initial "
                     "conditions of its own");
    connect(run_no_, &QLineEdit::textChanged, this, [this](const QString&) { changed(); });
    f->addRow("Box number", run_no_);
    auto* zs = new QHBoxLayout;
    for (const auto& [n, z] : quijote::snapshots()) {
        auto* cb = new QCheckBox("z = " + QString::number(z));
        cb->setObjectName(qs(snapdir(n)));
        cb->setChecked(n == 4);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        zs->addWidget(cb);
        snaps_.push_back(cb);
    }
    zs->addStretch(1);
    f->addRow("Snapshots", zs);
    ics_ = new QCheckBox("The initial conditions too");
    ics_->setObjectName("ics");
    set_tip(ics_, "Not needed: the boxes start on a regular grid, and each particle's place on it follows from its ID. With "
                  "them the initial positions are those at z = 127");
    connect(ics_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", ics_);

    f = add_form("2. Download it with Globus");
    auto* how = note(qs("Globus asks for a free account (a Google, ORCID or university sign-in will do) and for "
                        "<a href=\"https://www.globus.org/globus-connect-personal\">Globus Connect Personal</a>, running on this computer. An external "
                        "disk has to be ticked under its Preferences, Access."));
    how->setOpenExternalLinks(true);
    f->addRow(how);
    into_ = new QLineEdit(data_root_.empty() ? QString() : qs(quijote::download_folder(runlog::expand_user(data_root_))));
    into_->setObjectName("into");
    connect(into_, &QLineEdit::textEdited, this, [this](const QString&) { into_edited_ = !into_->text().trimmed().isEmpty(); });
    connect(into_, &QLineEdit::textChanged, this, [this](const QString&) { changed(); });
    path_row(f, "Into", into_, [this] { return QFileDialog::getExistingDirectory(this, "The folder for Quijote's downloads", into_->text()); });
    needs_ = new QLabel;
    needs_->setObjectName("needs");
    needs_->setWordWrap(true);
    needs_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    f->addRow("Choose there", needs_);
    globus_ = make_button("globus", "Open on Globus", "The box's folder in Globus' web app: sign in, tick the folders named above, choose this computer and "
                                                      "the folder to download into on the other side, and press Start",
                          [this] { QDesktopServices::openUrl(QUrl(qs(settings().download().url))); });
#ifdef _WIN32
    const char* same = "The same download for PowerShell, with Globus' own program (pip install globus-cli, then once: globus login)";
#else
    const char* same = "The same download for a terminal, with Globus' own program (pip install globus-cli, then once: globus login)";
#endif
    copy_ = make_button("copy", "Copy as commands", same, [this] {
        QString text;
        for (const auto& c : settings().download().commands) text += qs(c) + "\n";
        QApplication::clipboard()->setText(text);
        say("The commands are on the clipboard: paste them in a terminal.");
    });
    f->addRow("", button_row({globus_, copy_}));

    f = add_form("3. Set it up as a simulation here");
    found_ = new QLabel;
    found_->setObjectName("found");
    found_->setWordWrap(true);
    f->addRow("Downloaded", found_);
    goes_ = new QLabel;
    goes_->setObjectName("goes");
    goes_->setWordWrap(true);
    goes_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    f->addRow("Goes into", goes_);
    delete_ = new QCheckBox("Delete the download once the box is set up and checked");
    delete_->setObjectName("delete_source");
    set_tip(delete_, "The set-up makes one file per snapshot in the data folder, with the initial positions, numbered as TNG's snapshots at the same "
                     "redshifts (z = 0: 099). The download is not needed after that");
    f->addRow("", delete_);

    use_ = make_button("use", "Use on the Grids tab", "The Grids tab on this box", [this] {
        if (!use_simulation) return;
        use_simulation(settings().sim());
        accept();
    });
    add_footer({use_}, {use_});
    resize(720, 200);
    refresh();
    fit(true);
}

void QuijoteDialog::set_data_root(const std::string& root) {
    if (root == data_root_) return;
    data_root_ = root;
    if (!into_edited_) into_->setText(root.empty() ? QString() : qs(quijote::download_folder(runlog::expand_user(root))));
    changed();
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

SimWindow::Found QuijoteDialog::found(const simjobs::SimJob& job) const {
    const auto& q = static_cast<const QuijoteSettings&>(job);
    if (!jobs::root_ok(data_root_)) return {};
    std::error_code ec;
    const std::string sim = q.sim(), folder = jobs::sim_dir(sim, runlog::expand_user(data_root_));
    // quijote.json is written last, once the snapshots and the initial positions are there
    const bool begun = fs::is_directory(folder, ec) && !fs::is_empty(folder, ec);
    const bool made = begun && fs::exists(fs::path(folder) / "quijote.json", ec) && fs::exists(fs::path(folder) / "combined_ics.hdf5", ec);
    if (made) return {qs(sim + " is set up in " + folder + "."), true, true};
    if (begun && q.problems().empty()) return {qs(sim + "'s set-up has not finished: Run starts it again. The log of the last time is quijote.runlog in " + folder + ".")};
    return {};
}

void QuijoteDialog::update_rows() {
    const QuijoteSettings q = settings();
    const quijote::Set* set = quijote::find_set(q.cosmology);
    const bool standard = quijote::standard_snapshots(q.cosmology), named = !q.realization.empty();
    for (auto* cb : snaps_) cb->setEnabled(standard);
    const quijote::Download d = q.download();
    const std::string into = q.into.empty() ? ". Choose the folder to download into first." : ", into " + quijote::globus_path(d.into);
    std::string what;
    for (const auto& folder : d.folders) what += (what.empty() ? "" : ", ") + folder.substr(0, folder.size() - 1);
    if (!named) what = "Give the box's number first.";
    else if (!standard)
        what = "/Snapshots/" + q.cosmology + "/" + q.realization + ": this set numbers its snapshots differently (" + set->about +
               "). Download the ones you want" + into;
    else if (what.empty()) what = "Tick a snapshot first.";
    else what += ": about " + gb(d.gb) + into;
    if (set && set->n > 512)
        what += std::string(what.back() == '.' ? "" : ".") + " A " + std::to_string(set->n) + "³ box has 8 times the particles: PS-DTFE then needs more than 64 GB of memory.";
    needs_->setText(qs(what));

    // what has arrived: the snapshots' folders, or the files themselves
    std::string there;
    std::error_code ec;
    if (named && !q.into.empty())
        for (const auto& e : fs::directory_iterator(d.into, ec)) {
            const std::string n = e.path().filename().generic_string();
            if (n.rfind("snapdir_", 0) != 0 && n != "ICs" && n.rfind("snap_", 0) != 0) continue;
            const auto [files, bytes] = e.is_directory(ec) ? files_in(e.path()) : std::pair{1, double(e.file_size(ec))};
            if (!files) continue;
            there += (there.empty() ? "" : ", ") + n + " (" + std::to_string(files) + (files == 1 ? " file, " : " files, ") + gb(bytes / 1e9) + ")";
        }
    found_->setText(!named ? QString("–") : there.empty() ? "nothing in that folder yet" : qs(there));
    goes_->setText(data_root_.empty() ? QString("the data folder: choose it on the Data tab first") : named ? qs(q.run_folder()) : QString("–"));
    globus_->setEnabled(named);
    copy_->setEnabled(named && !q.into.empty() && !d.folders.empty());
}

}  // namespace lamina::app
