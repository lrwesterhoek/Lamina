// The Quijote box window (quijote_dialog.h).
#include "quijote_dialog.h"

#include <algorithm>
#include <map>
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
#include <QLocale>
#include <QPushButton>
#include <QRegularExpression>
#include <QRegularExpressionValidator>
#include <QTemporaryDir>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/jobqueue.h"
#include "../analysis/jobs.h"
#include "../analysis/run_plan.h"
#include "../analysis/runlog.h"
#include "../analysis/util.h"
#include "folders.h"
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
// "Om_p  (512³, Ωm = 0.3275)": the parameter that differs from the fiducial set's
QString set_text(const quijote::Set& s) {
    QString t = qs(std::string(s.name) + "  (" + std::to_string(s.n) + "³"), about = qs(s.about);
    const quijote::Params fid = quijote::find_set("fiducial")->p;
    auto differs = [&](const char* name, double v, double usual, const char* unit = "") {
        if (v != usual && !s.varies) t += QString::fromUtf8(", %1 = %2%3").arg(QString::fromUtf8(name), QString::number(v), unit);
    };
    differs("Ωm", s.p.omega_m, fid.omega_m), differs("Ωb", s.p.omega_b, fid.omega_b), differs("h", s.p.h, fid.h), differs("n_s", s.p.n_s, fid.n_s);
    differs("σ8", s.p.sigma8, fid.sigma8), differs("Mν", s.p.m_nu, fid.m_nu, " eV"), differs("w", s.p.w, fid.w);
    for (const auto& [a, b] : std::initializer_list<std::pair<const char*, const char*>>{
             {"^3", "³"}, {"Om,", "Ωm,"}, {"Ob,", "Ωb,"}, {"ns,", "n_s,"}, {"s8", "σ8"}, {"Mnu", "Mν"}})
        about.replace(QString::fromUtf8(a), QString::fromUtf8(b));
    return t + (about.isEmpty() ? "" : ", ") + about + ")";
}
// "500, and 500 paired fixed" of the sets' table: "500 boxes, and 500 paired fixed"
QString runs_text(const quijote::Set& s) {
    const QString t = QString(s.runs);
    static const QRegularExpression first("^(\\d+)(?=,|$)"), large("\\d{4,}");
    QString out = QString(t).replace(first, "\\1 boxes");
    if (out == t) out += " boxes";
    for (auto m = large.match(out); m.hasMatch(); m = large.match(out)) out.replace(m.capturedStart(), m.capturedLength(), QLocale(QLocale::English).toString(m.captured().toInt()));
    return out;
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
    intro->setText(qs("<a href=\"" + std::string(quijote::kDocs) + "\">Quijote documentation</a>"));
    intro->setOpenExternalLinks(true);

    QFormLayout* f = add_form("1. Choose a box");
    set_ = new QComboBox;
    set_->setObjectName("set");
    for (const auto& s : quijote::sets()) set_->addItem(set_text(s), QString(s.name));
    connect(set_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Set", set_);
    run_no_ = new QLineEdit("0");
    run_no_->setObjectName("run_no");
    run_no_->setValidator(new QRegularExpressionValidator(QRegularExpression("[A-Za-z0-9_]+"), run_no_));
    set_tip(run_no_, "From 0, or a paired fixed run's name (NCV…)");
    connect(run_no_, &QLineEdit::textChanged, this, [this](const QString&) { changed(); });
    runs_ = new QLabel;
    runs_->setObjectName("runs");
    f->addRow("Box number", button_row({run_no_, runs_}));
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
    memory_text_ = new QLabel;
    memory_text_->setObjectName("memory");
    f->addRow("Memory", memory_text_);
    ask_ = new Ask(this);

    f = add_form("2. Download it with Globus");
    auto* how = note("Needs a free Globus account and <a href=\"https://www.globus.org/globus-connect-personal\">Globus Connect Personal</a>; "
                     "allow external disks in its Preferences");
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
    f->addRow("To download", needs_);
    globus_ = make_button("globus", "Open on Globus", "Tick the folders named above, choose this computer and folder, press Start",
                          [this] { QDesktopServices::openUrl(QUrl(qs(settings().download().url))); });
#ifdef _WIN32
    const char* where = "For PowerShell; needs globus-cli, signed in";
#else
    const char* where = "For a terminal; needs globus-cli, signed in";
#endif
    copy_ = make_button("copy", "Copy as commands", where, [this] {
        QString text;
        for (const auto& c : settings().download().commands) text += qs(c) + "\n";
        QApplication::clipboard()->setText(text);
        say("Copied");
    });
    f->addRow("", button_row({globus_, copy_}));

    f = add_form("3. Set it up");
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
    f->addRow("", delete_);

    use_ = make_button("use", "Use on the Grids tab", "", [this] {
        if (!use_simulation) return;
        use_simulation(settings().sim());
        accept();
    });
    add_footer({use_}, {use_});
    resize(720, 200);
    refresh();
    fit(true);
}

QuijoteDialog::~QuijoteDialog() = default;
void QuijoteDialog::wait() { ask_->wait(); }

// the Grids tab's own planner, on a box of n^3 particles that is not here yet
void QuijoteDialog::ask_memory(int n) {
    if (memory_.count(n) || asked_ == n) return;
    asked_ = n;
    std::vector<jobs::Step> steps;
    try {
        plan_files_ = std::make_unique<QTemporaryDir>();
        jobs::RunSpec like;
        like.scratch_dir = folders().scratch;
        steps = jobs::plan_box_steps(like, n, 1000 / quijote::find_set("fiducial")->p.h, ss(plan_files_->path()));
    } catch (const std::exception&) {
        memory_[n] = asked_ = 0;
        return;
    }
    // (the memory of this computer with nothing else running; and the disk the box will be on, where its particles may go)
    steps[0].env.set("LAMINA_FREE_GB", std::to_string(physical_memory_bytes() / gb::kMemory));
    if (const std::string root = runlog::expand_user(data_root_); jobs::root_ok(root)) steps[0].env.set("TMPDIR", root);
    ask_->start(steps[0], [this, n](int, const std::string& out, const QString&) {
        const json::object plan = jobs::plan_answer(out, jobs::kBoxSnap);
        const json::value* gb = plan.if_contains("predicted_gb");
        memory_[n] = gb && gb->is_number() ? gb->to_number<double>() : 0;
        asked_ = 0;
        plan_files_.reset();
        refresh();
    });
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
    if (made) return {qs(sim + " is set up in " + folder), true, true};
    if (begun && q.problems().empty()) return {qs(sim + "'s set-up has not finished: Run starts it again (log: " + folder + "/quijote.runlog)")};
    return {};
}

void QuijoteDialog::update_rows() {
    const QuijoteSettings q = settings();
    const quijote::Set* set = quijote::find_set(q.cosmology);
    const bool standard = quijote::standard_snapshots(q.cosmology), named = !q.realization.empty();
    runs_->setText(set ? runs_text(*set) : QString());
    for (auto* cb : snaps_) cb->setEnabled(standard);
    if (set) ask_memory(set->n);
    const auto known = set ? memory_.find(set->n) : memory_.end();
    const double need = known == memory_.end() ? 0 : known->second, room = jobs::memory_room_gb(jobs::RunSpec(), true);
    memory_text_->setText(need > 0 ? qs((need > room ? jobqueue::check_icon("warn") : "") + "~" + gb::memory(need * gb::kMemory) + " of " +
                                        gb::memory(room * gb::kMemory) + " for PS-DTFE on a " + std::to_string(jobs::RunSpec().grid) + "³ grid")
                          : known == memory_.end() && set ? QString("…") : QString("—"));
    const quijote::Download d = q.download();
    const std::string into = q.into.empty() ? ". Choose the folder to download into first." : ", into " + quijote::globus_path(d.into);
    std::string what;
    for (const auto& folder : d.folders) what += (what.empty() ? "" : ", ") + folder.substr(0, folder.size() - 1);
    if (!named) what = "Give the box's number";
    else if (!standard)
        what = "/Snapshots/" + q.cosmology + "/" + q.realization + ": other snapshot numbers; choose the ones you want" + into;
    else if (what.empty()) what = "Tick a snapshot first";
    else what += ": about " + gb::disk(d.gb * gb::kDisk) + into;
    needs_->setText(qs(what));

    // what has arrived: the snapshots' folders, or the files themselves
    std::string there;
    std::error_code ec;
    std::map<std::string, fs::directory_entry> by_name;            // (a disk's own order differs)
    if (named && !q.into.empty())
        for (const auto& e : fs::directory_iterator(d.into, ec)) by_name.emplace(e.path().filename().generic_string(), e);
    for (const auto& [n, e] : by_name) {
        if (n.rfind("snapdir_", 0) != 0 && n != "ICs" && n.rfind("snap_", 0) != 0) continue;
        const auto [files, bytes] = e.is_directory(ec) ? files_in(e.path()) : std::pair{1, double(e.file_size(ec))};
        if (!files) continue;
        there += (there.empty() ? "" : ", ") + n + " (" + std::to_string(files) + (files == 1 ? " file, " : " files, ") + gb::disk(double(bytes)) + ")";
    }
    found_->setText(!named ? QString("–") : there.empty() ? "nothing yet" : qs(there));
    goes_->setText(!data_root_.empty() && named ? qs(q.run_folder()) : QString("–"));
    globus_->setEnabled(named);
    copy_->setEnabled(named && !q.into.empty() && !d.folders.empty());
}

}  // namespace lamina::app
