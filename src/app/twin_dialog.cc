// The Grids tab's Lattice twin of a TNG box... (twin_dialog.h).
#include "twin_dialog.h"

#include <algorithm>
#include <cmath>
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
#include "../analysis/run_layout.h"
#include "../analysis/runlog.h"
#include "../analysis/twin_presets.h"
#include "../analysis/util.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;

namespace {
struct Preset {
    const char *name, *sim, *text;   // (name: the choice's own, two of them may be one --sim)
    int particles;
};
// lamina twin's presets (src/analysis/twin_presets.h): the box, its GenIC seed, the -3 run's count to even
constexpr Preset kPresets[] = {
    {"TNG300", "TNG300", "TNG300 (205 Mpc/h, seed 2695896)", 624},
    {"TNG100", "TNG100", "TNG100 (75 Mpc/h, seed 5463)", 456},
    {"TNG50", "TNG50", "TNG50 (35 Mpc/h, seed 8458657)", 540},
    {"Gpc", "Gpc", "1 Gpc box (680 Mpc/h, TNG-Cluster's size, a seed of its own), 624\xC2\xB3 particles", 624},
    {"Gpc-910", "Gpc", "1 Gpc box with 910\xC2\xB3 particles (the most a 64 GB Mac holds)", 910}};
double twin_box_mpc(const std::string& sim) {
    const lamina::TwinPreset* p = lamina::twin_preset(sim);
    return (p ? p->box : 205.) / 0.6774;       // (h of TNG's cosmology)
}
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

std::string twin_sim_of(const std::string& choice) {
    for (const auto& p : kPresets)
        if (choice == p.name) return p.sim;
    return choice;
}

std::string twin_folder_default(const std::string& data_root, const std::string& sim, int particles, int boxes) {
    const std::string what = boxes > 1 ? "-box-set-" : sim == "Gpc" ? "-" : "-twin-";
    return runs::new_run_folder(data_root, sim, sim + what + std::to_string(particles));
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
            found.push_back(e.path().generic_string());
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
            out.push_back(e.path().generic_string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

// what stays of each box of the set in this folder (its set.json; "": no set there)
static std::string twin_set_keep(const std::string& folder) {
    const auto v = folder.empty() ? std::nullopt : read_json_file(runlog::expand_user(folder) + "/set.json");
    const json::object* o = v ? v->if_object() : nullptr;
    const json::value* k = o ? o->if_contains("keep") : nullptr;
    return k && k->is_string() ? json::value_to<std::string>(*k) : "";
}

std::vector<std::string> TwinSettings::argv(const std::string& lamina) const {
    if (set()) {
        std::vector<std::string> a = {lamina, "box-set", runlog::expand_user(folder), "--boxes", std::to_string(boxes), "--sim", sim,
                                      "--particles", std::to_string(particles), "--redshifts", redshifts};
        if (!keep.empty()) a.insert(a.end(), {"--keep", keep});
        if (!monofonic.empty() && monofonic != "monofonIC") a.insert(a.end(), {"--monofonic", runlog::expand_user(monofonic)});
        return a;
    }
    std::vector<std::string> a = {lamina, "twin", runlog::expand_user(folder), "--sim", sim, "--particles",
                                  std::to_string(particles), "--redshifts", redshifts};
    if (!check.empty()) a.insert(a.end(), {"--check", runlog::expand_user(check)});
    if (ics_only) a.push_back("--ics-only");
    a.insert(a.end(), {"--code", code});   // (its default is not the same for every box)
    if (!monofonic.empty() && monofonic != "monofonIC") a.insert(a.end(), {"--monofonic", runlog::expand_user(monofonic)});
    if (code == "gadget4" && !gadget.empty() && gadget != "Gadget4")
        a.insert(a.end(), {"--gadget4", runlog::expand_user(gadget)});
    return a;
}

JobToRun twin_job(const TwinSettings& t, const std::string& lamina) {
    JobToRun job;
    const std::string folder = runlog::expand_user(t.folder);
    std::vector<std::string> argv = t.argv(lamina);
    // a stopped run of lamina's own left its restart file: go on with it (lamina twin refuses other settings then)
    const bool resume = !t.set() && t.code != "gadget4" && !t.ics_only && std::filesystem::exists(folder + "/" + t.code + "/restart.hdf5");
    if (resume) argv.push_back("--continue");
    job.steps.push_back(jobs::Step{"create the twin's folder", {"mkdir", "-p", folder}, jobs::Env{}, "", ""});
    const std::string what = t.set() ? "lamina box-set: " + std::to_string(t.boxes) + " boxes of " + t.sim + "'s size, " + std::to_string(t.particles) + "\xC2\xB3 particles each"
                                     : "lamina twin " + t.sim + " on a " + std::to_string(t.particles) + "\xC2\xB3 lattice" +
                                           (t.ics_only ? " (initial conditions)" : resume ? " (going on with a stopped run)" : "");
    job.steps.push_back(jobs::Step{what, argv, jobs::Env{}, folder + (t.set() ? "/set.runlog" : "/twin.runlog"), ""});
    job.kind = "twin";
    job.spec = json::object{{"sim", t.sim}, {"particles", t.particles}, {"folder", folder}, {"redshifts", t.redshifts},
                            {"code", t.set() ? "pm" : t.code}, {"boxes", t.boxes}};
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
                        "count by default. The particle-mesh code needs about half an hour at 624\xC2\xB3 on a 64 GB Mac; 910\xC2\xB3 is the most "
                        "its memory holds. Gadget-4 takes days.");
    connect(particles_, &QSpinBox::valueChanged, this, [this](int v) {
        if (v % 2) particles_->setValue(v + 1);
        if (!folder_edited_) folder_->setText(qs(twin_folder_default(data_root_, settings().sim, particles_->value(), boxes_->value())));
        refresh();
    });
    f->addRow("Lattice", particles_);
    boxes_ = new QSpinBox;
    boxes_->setObjectName("boxes");
    boxes_->setRange(1, 999);
    boxes_->setPrefix("\xC3\x97 ");
    set_tip(boxes_, "More than 1: a set of boxes of this size, each with a seed of its own (none of them TNG's), made one "
                    "after the other with curved-cell grids and void catalogues, and all their voids combined with errors "
                    "from the scatter between the boxes. A set that was stopped goes on; a larger number adds boxes to it");
    keep_ = new QComboBox;
    keep_->setObjectName("keep");
    keep_->addItem("keep the particles and the tables", QString("snapshots"));
    keep_->addItem("keep only the tables (a few MB a box)", QString("tables"));
    keep_->addItem("keep the grids too", QString("grids"));
    keep_->addItem("keep everything (the initial conditions too)", QString("all"));
    set_tip(keep_, "What of each box stays on the disk once its voids are measured; the same seed makes the rest again. A "
                   "624\xC2\xB3 box is 3 GB of particles an output, and its 1024\xC2\xB3 grids 21 GB");
    auto* many = new QHBoxLayout;
    many->addWidget(boxes_);
    many->addWidget(keep_, 1);
    connect(boxes_, &QSpinBox::valueChanged, this, [this](int) {
        if (!folder_edited_) folder_->setText(qs(twin_folder_default(data_root_, settings().sim, particles_->value(), boxes_->value())));
        refresh();
    });
    connect(keep_, &QComboBox::activated, this, [this](int) { keep_edited_ = true, refresh(); });
    connect(keep_, &QComboBox::currentIndexChanged, this, [this](int) {
        if (filling_keep_) return;
        keep_edited_ = true;
        refresh();
    });
    f->addRow("Boxes", many);
    set_note_ = new QLabel;
    set_note_->setObjectName("set_note");
    set_note_->setWordWrap(true);
    f->addRow("", set_note_);
    code_ = new QComboBox;
    code_->setObjectName("code");
    code_->addItem("lamina's particle-mesh code (624\xC2\xB3 in about half an hour on a 64 GB Mac)", QString("pm"));
    code_->addItem("lamina's tree code (slower; the haloes resolved as in Gadget-4)", QString("tree"));
    code_->addItem("Gadget-4 (6 to 10 days at 624\xC2\xB3; a separate program)", QString("gadget4"));
    code_->setToolTip("The particle-mesh code (--code pm) came within 0.8% of a high-accuracy Gadget-4 run in the density "
                      "smoothed over 1 Mpc/h and within 0.1 points in the multi-stream volume; halo centres are softer "
                      "and 9% of the smallest haloes are missing. The tree code (--code tree) and Gadget-4 resolve the haloes");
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
                     "in the twin's snapdir_NNN, where Explore finds it");
    connect(use_, &QPushButton::clicked, this, [this](bool) {
        const auto snaps = twin_snapshots(trimmed(folder_));
        if (snaps.empty() || !use_snapshot) return;
        use_snapshot(snaps.back(), runs::grids_folder_of(snaps.back()));
        accept();
    });
    zoom_ = new QPushButton("Zoom in on a cluster…");
    zoom_->setToolTip("Simulate one cluster of this finished twin again with more particles, the rest of the box in larger ones");
    connect(zoom_, &QPushButton::clicked, this, [this](bool) {
        if (!open_zoom) return;
        const std::string twin = runlog::expand_user(trimmed(folder_));
        accept();
        open_zoom(twin);
    });
    for (QPushButton* b : {write_, run_, use_, zoom_}) buttons->addWidget(b);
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
    const std::string choice = ss(sim_->currentData().toString()), sim = twin_sim_of(choice);
    particles_->setValue(twin_particles_default(choice));
    if (!folder_edited_) folder_->setText(qs(twin_folder_default(data_root_, sim, particles_->value(), boxes_->value())));
    // (the last guess goes with its box: the initial conditions of another one never match)
    const std::string ics = twin_ics_guess(data_root_, sim);
    if (check_->text().isEmpty() || trimmed(check_) == check_guess_) check_->setText(qs(ics));
    check_guess_ = ics;
    refresh();
}

TwinSettings TwinDialog::settings() const {
    TwinSettings t;
    t.sim = twin_sim_of(ss(sim_->currentData().toString()));
    t.particles = particles_->value();
    t.boxes = boxes_->value();
    t.folder = trimmed(folder_);
    std::error_code ec;
    if (keep_edited_ || !fs::exists(runlog::expand_user(t.folder) + "/set.json", ec)) t.keep = ss(keep_->currentData().toString());
    else t.keep = "";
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
    // a set that is there already keeps to its own choice until another is made here: a smaller one removes files
    if (!keep_edited_ && boxes_->value() > 1) {
        filling_keep_ = true;
        keep_->setCurrentIndex(std::max(0, keep_->findData(qs(twin_set_keep(trimmed(folder_))))));
        filling_keep_ = false;
    }
    const TwinSettings t = settings();
    auto found = [](const std::string& p) {
        if (p.empty()) return false;
        if (p.find('/') != std::string::npos) return fs::exists(runlog::expand_user(p));
        return !which(p).empty();
    };
    const bool need_gadget = t.code == "gadget4" && !t.ics_only && !t.set();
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
    gadget_->setEnabled(t.code == "gadget4" && !t.set());
    // a set: lamina's own particle-mesh code, no TNG box to check against
    for (QWidget* w : {static_cast<QWidget*>(code_), static_cast<QWidget*>(check_), static_cast<QWidget*>(ics_only_)}) w->setEnabled(!t.set());
    keep_->setEnabled(t.set());
    const double n = twin_box_mpc(t.sim) * std::cbrt(double(t.boxes));
    set_note_->setText(t.set() ? qs(std::to_string(t.boxes) + " boxes with seeds of their own, together the volume of one box of " +
                                    std::to_string(int(std::lround(n))) + " Mpc. Their figures: the Plots tab's Voids of a box set.")
                               : QString());
    set_note_->setVisible(t.set());
    write_->setText(t.set() ? "What it needs" : "Write the settings");
    run_->setEnabled(!t.folder.empty() && mono && (!need_gadget || (gad && mpi)));
    write_->setEnabled(!t.folder.empty());
    const bool finished = !t.set() && !twin_snapshots(t.folder).empty();
    use_->setEnabled(finished && static_cast<bool>(use_snapshot));
    zoom_->setEnabled(finished && static_cast<bool>(open_zoom));
    // the notes wrap: the window grows with them (else the form cuts their lines off)
    layout()->activate();
    if (const int h = layout()->totalHeightForWidth(width()); h > height()) resize(width(), h);
}

void TwinDialog::write_settings() {
    TwinSettings t = settings();
    std::vector<std::string> a = t.argv(jobs::places().repo + "/lamina");
    a.push_back(t.set() ? "--plan" : "--write-only");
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
    const bool image = std::getenv("APPIMAGE") && t.code != "gadget4";       // (its own lamina is gone once the app closes)
    result_->setText(p.exitCode() != 0 || t.set() ? out
                     : out + "\nRun it here, or by hand with " + (image ? "LAMINA=<a lamina program outside the AppImage> " : "") +
                           "run_twin.sh in that folder.");
    refresh();
}

}  // namespace lamina::app
