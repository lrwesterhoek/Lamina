// The Grids tab's Lattice twin of a TNG box... (twin_dialog.h).
#include "twin_dialog.h"

#include <algorithm>
#include <filesystem>

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QProcess>
#include <QPushButton>
#include <QSpinBox>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/runlog.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;

namespace {
struct Preset {
    const char *name, *text;
    int particles;
};
// lamina twin's presets (src/analysis/tool_twin.cc kPresets): the box, its GenIC seed, the -3 run's count to even
constexpr Preset kPresets[] = {{"TNG300", "TNG300 (205 Mpc/h, seed 2695896)", 624},
                               {"TNG100", "TNG100 (75 Mpc/h, seed 5463)", 456},
                               {"TNG50", "TNG50 (35 Mpc/h, seed 8458657)", 540}};
std::string trimmed(const QLineEdit* e) { return e->text().trimmed().toStdString(); }
QHBoxLayout* with_browse(QLineEdit* e, std::function<void()> browse) {
    auto* row = new QHBoxLayout;
    row->addWidget(e, 1);
    auto* b = new QPushButton("Browse…");
    QObject::connect(b, &QPushButton::clicked, b, [browse](bool) { browse(); });
    row->addWidget(b);
    return row;
}
}  // namespace

int twin_particles_default(const std::string& sim) {
    for (const auto& p : kPresets)
        if (sim == p.name) return p.particles;
    return 624;
}

std::string twin_folder_default(const std::string& sim, int particles) {
    return runlog::expand_user("~") + "/DTFE-output/twin-" + sim + "-" + std::to_string(particles);
}

std::string twin_ics_guess(const std::string& data_root, const std::string& sim) {
    if (data_root.empty()) return "";
    std::error_code ec;
    const fs::path dir = fs::path(runlog::expand_user(data_root)) / sim / (sim + "-3-Dark");
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (e.is_regular_file(ec) && n.find("ics") != std::string::npos && n.size() > 5 &&
            n.compare(n.size() - 5, 5, ".hdf5") == 0)
            found.push_back(e.path().string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}

std::vector<std::string> twin_snapshots(const std::string& folder) {
    std::vector<std::string> out;
    std::error_code ec;
    const fs::path dir = fs::path(runlog::expand_user(folder)) / "output";
    if (folder.empty() || !fs::is_directory(dir, ec)) return out;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (e.is_regular_file(ec) && n.rfind("snapshot_", 0) == 0 && n.size() > 5 && n.compare(n.size() - 5, 5, ".hdf5") == 0)
            out.push_back(e.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> TwinSettings::argv(const std::string& lamina) const {
    std::vector<std::string> a = {lamina, "twin", runlog::expand_user(folder), "--sim", sim, "--particles",
                                  std::to_string(particles), "--redshifts", redshifts};
    if (!check.empty()) a.insert(a.end(), {"--check", runlog::expand_user(check)});
    if (ics_only) a.push_back("--ics-only");
    if (code == "pm") a.insert(a.end(), {"--code", "pm"});
    if (!monofonic.empty() && monofonic != "monofonIC") a.insert(a.end(), {"--monofonic", runlog::expand_user(monofonic)});
    if (code == "gadget4" && !gadget.empty() && gadget != "Gadget4")
        a.insert(a.end(), {"--gadget4", runlog::expand_user(gadget)});
    return a;
}

JobToRun twin_job(const TwinSettings& t, const std::string& lamina) {
    JobToRun job;
    const std::string folder = runlog::expand_user(t.folder);
    std::vector<std::string> argv = t.argv(lamina);
    // a stopped particle-mesh run left its restart file: go on with it (lamina twin refuses other settings then)
    const bool resume = t.code == "pm" && !t.ics_only && std::filesystem::exists(folder + "/pm/restart.hdf5");
    if (resume) argv.push_back("--continue");
    job.steps.push_back(jobs::Step{"create the twin's folder", {"mkdir", "-p", folder}, jobs::Env{}, "", ""});
    job.steps.push_back(jobs::Step{"lamina twin " + t.sim + " on a " + std::to_string(t.particles) + "\xC2\xB3 lattice" +
                                       (t.ics_only ? " (initial conditions)" : resume ? " (going on with a stopped run)" : ""),
                                   argv, jobs::Env{}, folder + "/twin.runlog", ""});
    job.kind = "twin";
    job.spec = json::object{{"sim", t.sim}, {"particles", t.particles}, {"folder", folder}, {"redshifts", t.redshifts},
                            {"code", t.code}};
    return job;
}

TwinDialog::TwinDialog(QWidget* parent, const std::string& data_root) : QDialog(parent), data_root_(data_root) {
    setWindowTitle("Lattice twin of a TNG box");
    auto* col = new QVBoxLayout(this);
    auto* intro = new QLabel(
        "Curved cells need a simulation that started on a cubic lattice; TNG started from a glass. A twin rebuilds a "
        "TNG box's initial perturbations from its own seed on a lattice (monofonIC, a separate program: install it "
        "first) and evolves them to the redshifts you ask for. TNG300's own initial field is matched on large scales "
        "(cross-correlation 1.00), at an even particle count only.");
    intro->setWordWrap(true);
    col->addWidget(intro);
    auto* f = new QFormLayout;
    sim_ = new QComboBox;
    sim_->setObjectName("sim");
    for (const auto& p : kPresets) sim_->addItem(qs(p.text), QString(p.name));
    connect(sim_, &QComboBox::currentIndexChanged, this, [this](int) { sim_changed(); });
    f->addRow("Simulation", sim_);
    particles_ = new QSpinBox;
    particles_->setObjectName("particles");
    particles_->setRange(8, 4096);
    particles_->setSingleStep(2);
    particles_->setValue(624);
    particles_->setSuffix("\xC2\xB3 particles");
    set_tip(particles_, "Particles per axis, even (monofonIC's field matches TNG's only at even counts). The -3 run's "
                        "count by default; half of it runs in about a night on a 10-core Mac, the full count in days.");
    connect(particles_, &QSpinBox::valueChanged, this, [this](int v) {
        if (v % 2) particles_->setValue(v + 1);
        if (!folder_edited_) folder_->setText(qs(twin_folder_default(ss(sim_->currentData().toString()), particles_->value())));
        refresh();
    });
    f->addRow("Lattice", particles_);
    code_ = new QComboBox;
    code_->setObjectName("code");
    code_->addItem("lamina's particle-mesh code (624\xC2\xB3 in about 1.5 hours on a 64 GB Mac)", QString("pm"));
    code_->addItem("Gadget-4 (6 to 10 days at 624\xC2\xB3; a separate program)", QString("gadget4"));
    code_->setToolTip("The particle-mesh code (--code pm) came within 0.8% of a high-accuracy Gadget-4 run in the density "
                      "smoothed over 1 Mpc/h and within 0.1 points in the multi-stream volume; halo centres are softer "
                      "and 9% of the smallest haloes are missing. Gadget-4 (TreePM) resolves the haloes");
    connect(code_, &QComboBox::currentIndexChanged, this, [this](int) { refresh(); });
    f->addRow("Evolve with", code_);
    redshifts_ = new QLineEdit("0");
    redshifts_->setObjectName("redshifts");
    redshifts_->setPlaceholderText("comma separated, e.g. 0,0.5,1,2");
    redshifts_->setToolTip("The redshifts the run writes a snapshot at");
    connect(redshifts_, &QLineEdit::textChanged, this, [this](const QString&) { refresh(); });
    f->addRow("Output redshifts", redshifts_);
    folder_ = new QLineEdit;
    folder_->setObjectName("folder");
    connect(folder_, &QLineEdit::textEdited, this, [this](const QString&) {
        folder_edited_ = true;
        refresh();
    });
    f->addRow("Folder", with_browse(folder_, [this] {
                  const QString d = QFileDialog::getExistingDirectory(this, "The twin's folder", folder_->text());
                  if (d.isEmpty()) return;
                  folder_->setText(d);
                  folder_edited_ = true;
                  refresh();
              }));
    check_ = new QLineEdit;
    check_->setObjectName("check");
    check_->setPlaceholderText("optional: TNG's own initial conditions, to check the twin's field against");
    check_->setToolTip("Before the run starts, the twin's initial density is cross-correlated with these, band by band "
                       "in |k|; below 0.9 on large scales the run stops");
    f->addRow("Check against", with_browse(check_, [this] {
                  const QString p = QFileDialog::getOpenFileName(this, "TNG's initial conditions", check_->text(),
                                                                 "HDF5 (*.hdf5 *.h5);;All files (*)");
                  if (!p.isEmpty()) check_->setText(p);
              }));
    monofonic_ = new QLineEdit("monofonIC");
    monofonic_->setObjectName("monofonic");
    monofonic_->setToolTip("The monofonIC program: a name on PATH, or its path");
    gadget_ = new QLineEdit("Gadget4");
    gadget_->setObjectName("gadget");
    gadget_->setToolTip("The Gadget-4 program, built with the twin's gadget4/Config.sh: a name on PATH, or its path");
    for (QLineEdit* e : {monofonic_, gadget_})
        connect(e, &QLineEdit::textChanged, this, [this](const QString&) { refresh(); });
    auto* progs = new QHBoxLayout;
    progs->addWidget(monofonic_);
    progs->addWidget(gadget_);
    f->addRow("Programs", progs);
    programs_ = new QLabel;
    programs_->setObjectName("programs");
    programs_->setWordWrap(true);
    f->addRow("", programs_);
    ics_only_ = new QCheckBox("Initial conditions only (and the check): no N-body run");
    ics_only_->setObjectName("ics_only");
    connect(ics_only_, &QCheckBox::toggled, this, [this](bool) { refresh(); });
    f->addRow("", ics_only_);
    col->addLayout(f);
    auto* buttons = new QHBoxLayout;
    write_ = new QPushButton("Write the settings");
    write_->setToolTip("Writes twin.json, the monofonIC and N-body settings and run_twin.sh into the folder, and runs "
                       "nothing");
    connect(write_, &QPushButton::clicked, this, [this](bool) { write_settings(); });
    run_ = new QPushButton("Run in the run panel");
    run_->setToolTip("lamina twin in the run panel: monofonIC, the check, then the N-body run (its log, Stop)");
    connect(run_, &QPushButton::clicked, this, [this](bool) {
        if (start_job && start_job(twin_job(settings(), jobs::places().repo + "/lamina"))) accept();
        else result_->setText("The run panel is busy: try again when its job has finished.");
    });
    use_ = new QPushButton("Use its last snapshot on the Grids tab");
    use_->setToolTip("The Grids tab on this snapshot with curved cells, the lattice sites from the IDs, its output "
                     "beside the twin");
    connect(use_, &QPushButton::clicked, this, [this](bool) {
        const auto snaps = twin_snapshots(trimmed(folder_));
        if (snaps.empty() || !use_snapshot) return;
        use_snapshot(snaps.back(), runlog::expand_user(trimmed(folder_)) + "/lamina");
        accept();
    });
    buttons->addWidget(write_);
    buttons->addWidget(run_);
    buttons->addWidget(use_);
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
    sim_changed();
    resize(720, sizeHint().height());
}

void TwinDialog::sim_changed() {
    const std::string sim = ss(sim_->currentData().toString());
    particles_->setValue(twin_particles_default(sim));
    if (!folder_edited_) folder_->setText(qs(twin_folder_default(sim, particles_->value())));
    const std::string ics = twin_ics_guess(data_root_, sim);
    if (!ics.empty() && check_->text().isEmpty()) check_->setText(qs(ics));
    refresh();
}

TwinSettings TwinDialog::settings() const {
    TwinSettings t;
    t.sim = ss(sim_->currentData().toString());
    t.particles = particles_->value();
    t.folder = trimmed(folder_);
    std::string z = trimmed(redshifts_);
    z.erase(std::remove(z.begin(), z.end(), ' '), z.end());
    t.redshifts = z.empty() ? "0" : z;
    t.check = trimmed(check_);
    t.monofonic = trimmed(monofonic_);
    t.gadget = trimmed(gadget_);
    t.ics_only = ics_only_->isChecked();
    t.code = ss(code_->currentData().toString());
    return t;
}

void TwinDialog::refresh() {
    const TwinSettings t = settings();
    auto found = [](const std::string& p) {
        if (p.empty()) return false;
        if (p.find('/') != std::string::npos) return fs::exists(runlog::expand_user(p));
        return !which(p).empty();
    };
    const bool need_gadget = t.code == "gadget4" && !t.ics_only;
    const bool mono = found(t.monofonic), gad = found(t.gadget), mpi = !which("mpirun").empty();
    std::string words = std::string(mono ? "monofonIC found" : "monofonIC NOT found") + ", " +
                        (!need_gadget ? "Gadget-4 not needed" : gad ? "Gadget-4 found" : "Gadget-4 NOT found") +
                        (!need_gadget || mpi ? "" : ", mpirun NOT found") + ".";
    if (!mono)
        words += " Install monofonIC (bitbucket.org/ohahn/monofonic), or give its path.";
    if (need_gadget && (!gad || !mpi))
        words += " Install Gadget-4 (wwwmpa.mpa-garching.mpg.de/gadget4, built with the twin's gadget4/Config.sh) and "
                 "Open MPI, or give its path.";
    programs_->setText(qs(words));
    gadget_->setEnabled(t.code == "gadget4");
    run_->setEnabled(!t.folder.empty() && mono && (!need_gadget || (gad && mpi)));
    write_->setEnabled(!t.folder.empty());
    use_->setEnabled(!twin_snapshots(t.folder).empty() && static_cast<bool>(use_snapshot));
}

void TwinDialog::write_settings() {
    TwinSettings t = settings();
    std::vector<std::string> a = t.argv(jobs::places().repo + "/lamina");
    a.push_back("--write-only");
    QProcess p;
    QStringList args;
    for (size_t i = 1; i < a.size(); i++) args << qs(a[i]);
    p.start(qs(a[0]), args);
    if (!p.waitForFinished(60000)) {
        p.kill();
        result_->setText("lamina twin did not finish.");
        return;
    }
    const QString out = QString::fromUtf8(p.readAllStandardError() + p.readAllStandardOutput()).trimmed();
    result_->setText(p.exitCode() == 0 ? out + "\nRun it here, or by hand with run_twin.sh in that folder." : out);
    refresh();
}

}  // namespace lamina::app
