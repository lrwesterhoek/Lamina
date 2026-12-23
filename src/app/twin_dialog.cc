// The New simulation window (twin_dialog.h).
#include "twin_dialog.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <QCheckBox>
#include <QComboBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QProcess>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>

#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/run_layout.h"
#include "../analysis/runlog.h"
#include "../analysis/twin_presets.h"
#include "../analysis/util.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;
using simjobs::RunState;
using simjobs::TwinSettings;

namespace {
struct Box {
    const char* sim;
    const char* name;
    int particles;             // the TNG -3 run's count, made even (lamina twin's presets)
};
constexpr Box kBoxes[] = {{"TNG300", "TNG300", 624}, {"TNG100", "TNG100", 456}, {"TNG50", "TNG50", 540}, {"Gpc", "1 Gpc", 624}};

double box_mpc(const std::string& sim) {
    const lamina::TwinPreset* p = lamina::twin_preset(sim);
    return (p ? p->box : 205.) / 0.6774;       // (h of TNG's cosmology)
}
std::string trimmed(const QLineEdit* e) { return e->text().trimmed().toStdString(); }

int particles_default(const std::string& sim) {
    for (const auto& b : kBoxes)
        if (sim == b.sim) return b.particles;
    return 624;
}

// beside the box it is a twin of: <data root>/TNG300/TNG300-twin-624, Gpc/Gpc-910, a set TNG300/TNG300-box-set-624
std::string folder_for(const std::string& data_root, const std::string& make, const std::string& sim, int particles) {
    const char* what = make == "set" ? "-box-set-" : sim == "Gpc" ? "-" : "-twin-";
    return runs::new_run_folder(data_root, sim, sim + what + std::to_string(particles));
}

// the -3-Dark run's initial conditions, where they are on the disk
std::string tng_ics(const std::string& data_root, const std::string& sim) {
    if (data_root.empty()) return "";
    std::error_code ec;
    const fs::path dir = fs::path(runlog::expand_user(data_root)) / sim / (sim + "-3-Dark");
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (e.is_regular_file(ec) && n.find("ics") != std::string::npos && e.path().extension() == ".hdf5") found.push_back(e.path().generic_string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}
}  // namespace

TwinDialog::TwinDialog(QWidget* parent, const std::string& data_root) : SimWindow(parent, "New simulation"), data_root_(data_root) {
    make_ = new ChoiceRadios({{"twin", "Twin of a TNG box", "A TNG box from its own seed, started on a regular grid"},
                              {"gpc", "1 Gpc box", "TNG-Cluster's size, with a seed of its own"},
                              {"set", "Set of boxes", "Boxes of one size with other seeds: error bars from the scatter between them"}});
    make_->setObjectName("make");
    make_->on_changed.push_back([this] { make_changed(); });
    column_->addWidget(make_);
    about_ = add_text();
    form_ = add_form();
    sim_ = new QComboBox;
    sim_->setObjectName("sim");
    connect(sim_, &QComboBox::currentIndexChanged, this, [this](int) {
        if (!filling_) box_changed();
    });
    form_->addRow("Box", sim_);
    rows_.box = form_->rowCount() - 1;
    particles_ = new QSpinBox;
    particles_->setObjectName("particles");
    particles_->setRange(8, 4096);
    particles_->setSingleStep(2);
    particles_->setSuffix("³");
    particles_->setKeyboardTracking(false);             // (what is typed counts when it is typed out: 9, 91, 910)
    set_tip(particles_, "Particles along one side, an even number: monofonIC's field matches TNG's only at even counts. A TNG box starts at its "
                        "-3 run's count, made even");
    connect(particles_, &QSpinBox::valueChanged, this, [this](int v) {
        if (v % 2) return particles_->setValue(v + 1);
        if (filling_) return;
        own_.particles = v;
        default_folder();
        changed();
    });
    particles_note_ = note();
    particles_note_->setWordWrap(false);
    form_->addRow("Particles", button_row({particles_, particles_note_}));
    boxes_ = new QSpinBox;
    boxes_->setObjectName("boxes");
    boxes_->setRange(2, 999);
    boxes_->setValue(8);
    boxes_->setKeyboardTracking(false);
    set_tip(boxes_, "Each box has a seed of its own (1001, 1002, ...; none of them TNG's). They are made one after the other, with curved-cell "
                    "grids and void catalogues. A set that stopped goes on, and a larger number adds boxes to it");
    connect(boxes_, &QSpinBox::valueChanged, this, [this](int v) {
        if (filling_) return;
        own_.boxes = v;
        changed();
    });
    form_->addRow("Boxes", button_row({boxes_}));
    rows_.boxes = form_->rowCount() - 1;
    keep_ = new QComboBox;
    keep_->setObjectName("keep");
    keep_->addItem("the particles and the tables", QString("snapshots"));
    keep_->addItem("only the tables (a few MB a box)", QString("tables"));
    keep_->addItem("the grids too", QString("grids"));
    keep_->addItem("everything, the initial conditions too", QString("all"));
    set_tip(keep_, "What of each box stays on the disk once its voids are measured; the same seed makes the rest again. A 624³ box is 3 GB of "
                   "particles a snapshot, and its 1024³ grids 21 GB");
    form_->addRow("Keep of each box", keep_);
    rows_.keep = form_->rowCount() - 1;
    code_ = new QComboBox;
    code_->setObjectName("code");
    code_->addItem("Lamina's particle-mesh code: fast (624³ in half an hour on a 64 GB Mac)", QString("pm"));
    code_->addItem("Lamina's tree code: slower, with the haloes resolved as in Gadget-4", QString("tree"));
    code_->addItem("Gadget-4, a separate program: 6 to 10 days at 624³", QString("gadget4"));
    set_tip(code_, "The particle-mesh code came within 0.8% of a high-accuracy Gadget-4 run in the density smoothed over 1 Mpc/h and within 0.1 "
                   "points in the multi-stream volume; its halo centres are softer and 9% of the smallest haloes are missing. The tree code and "
                   "Gadget-4 resolve the haloes");
    for (QComboBox* c : {keep_, code_})
        connect(c, &QComboBox::currentIndexChanged, this, [this, c](int) {
            if (filling_) return;
            (c == keep_ ? own_.keep : own_.code) = ss(c->currentData().toString());
            changed();
        });
    form_->addRow("Evolve with", code_);
    rows_.code = form_->rowCount() - 1;
    redshifts_ = new QLineEdit("0");
    redshifts_->setObjectName("redshifts");
    redshifts_->setPlaceholderText("numbers with commas between them, for example 0, 0.5, 1");
    redshifts_->setToolTip("The redshifts at which the run writes a snapshot");
    connect(redshifts_, &QLineEdit::textChanged, this, [this](const QString& t) {
        if (filling_) return;
        own_.redshifts = ss(t);
        changed();
    });
    form_->addRow("Snapshots at z =", redshifts_);
    folder_ = new QLineEdit;
    folder_->setObjectName("folder");
    connect(folder_, &QLineEdit::textEdited, this, [this](const QString&) {
        folder_edited_ = !folder_->text().trimmed().isEmpty();     // (emptied: the default again with the next choice)
        folder_changed();
        changed();
    });
    path_row(form_, "Folder", folder_, [this] { return QFileDialog::getExistingDirectory(this, "The run's folder", folder_->text()); });
    check_ = new QLineEdit;
    check_->setObjectName("check");
    check_->setPlaceholderText("optional: TNG's own initial conditions");
    check_->setToolTip("Before the run starts, its initial density is compared with TNG's own, scale by scale; it stops when the two do not match "
                       "(a correlation below 0.9 on large scales)");
    connect(check_, &QLineEdit::textChanged, this, [this](const QString&) {
        if (!filling_) changed();
    });
    path_row(form_, "Check against", check_, [this] {
        return QFileDialog::getOpenFileName(this, "TNG's initial conditions", check_->text(), "HDF5 (*.hdf5 *.h5);;All files (*)");
    });
    rows_.check = form_->rowCount() - 1;
    monofonic_ = new QLineEdit("monofonIC");
    monofonic_->setObjectName("monofonic");
    monofonic_->setToolTip("The program that makes the initial conditions (bitbucket.org/ohahn/monofonic): its name on PATH, or its place");
    gadget_ = new QLineEdit("Gadget4");
    gadget_->setObjectName("gadget");
    gadget_->setToolTip("The Gadget-4 program, built with the run's gadget4/Config.sh: its name on PATH, or its place");
    for (QLineEdit* e : {monofonic_, gadget_})
        connect(e, &QLineEdit::textChanged, this, [this](const QString&) { changed(); });
    monofonic_word_ = path_row(form_, "monofonIC", monofonic_, [this] { return QFileDialog::getOpenFileName(this, "The monofonIC program", monofonic_->text()); }, true);
    gadget_word_ = path_row(form_, "Gadget-4", gadget_, [this] { return QFileDialog::getOpenFileName(this, "The Gadget-4 program", gadget_->text()); }, true);
    rows_.gadget = form_->rowCount() - 1;
    ics_only_ = new QCheckBox("Make only the initial conditions");
    ics_only_->setObjectName("ics_only");
    connect(ics_only_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    form_->addRow("", ics_only_);
    rows_.ics_only = form_->rowCount() - 1;
    needs_ = new RowText("needs");
    form_->addRow("Needs", needs_);
    rows_.needs = form_->rowCount() - 1;
    ask_ = new Ask(this), write_ask_ = new Ask(this);
    ask_soon_ = new QTimer(this);
    ask_soon_->setSingleShot(true);
    ask_soon_->setInterval(300);
    connect(ask_soon_, &QTimer::timeout, this, [this] { ask_needs(); });

    write_ = make_button("write", "Write the settings only", "Writes the settings of the initial conditions and the run, and run_twin.sh, into the folder and runs nothing: for a "
                                                             "run by hand, or on another computer",
                         [this] {
                             if (take_in() && write_->isEnabled() && !write_->isHidden()) write_settings();
                         });
    use_ = make_button("use", "Use on the Grids tab", "Its last snapshot on the Grids tab, with curved cells; the grids go into the run's own folder, where Explore finds them", [this] {
        const auto snaps = simjobs::run_snapshots(trimmed(folder_));
        if (snaps.empty() || !use_snapshot) return;
        use_snapshot(snaps.back(), runs::grids_folder_of(snaps.back()));
        accept();
    });
    zoom_ = make_button("zoom", "Zoom in on a cluster…", "Simulate one of its clusters again with more particles, the rest of the box in larger ones", [this] {
        if (!open_zoom) return;
        const std::string run = runlog::expand_user(trimmed(folder_));
        accept();
        open_zoom(run);
    });
    plots_ = make_button("plots", "Open it on the Plots tab", "The set's figures: how many voids of each size, how far one box alone is off, and the density and the outflow around them", [this] {
        if (!open_plots) return;
        open_plots(runlog::expand_user(trimmed(folder_)));
        accept();
    });
    add_footer({write_, use_, zoom_, plots_}, {use_, zoom_, plots_});
    resize(720, 200);
    fill_boxes();
    make_changed();
}

std::string TwinDialog::make() const { return make_->value(); }
std::string TwinDialog::sim() const { return make() == "gpc" ? "Gpc" : ss(sim_->currentData().toString()); }

// the boxes to choose from: TNG's, and for a set the 1 Gpc size too
void TwinDialog::fill_boxes() {
    const std::string was = own_.sim;
    const bool fill = filling_;
    filling_ = true;
    sim_->clear();
    for (const auto& b : kBoxes)
        if (make() == "set" || std::string(b.sim) != "Gpc")
            sim_->addItem(qs(std::string(make() == "set" && std::string(b.sim) != "Gpc" ? "as " : "") + b.name + ", " + std::to_string(int(std::lround(box_mpc(b.sim)))) + " Mpc a side"),
                          QString(b.sim));
    sim_->setCurrentIndex(std::max(0, sim_->findData(qs(was))));
    own_.sim = ss(sim_->currentData().toString());
    filling_ = fill;
}

void TwinDialog::show_box(const std::string& sim, double mpc) {
    const int extra = sim_->findData(QString("custom"));
    if (sim != "custom") {
        if (extra >= 0) sim_->removeItem(extra);
    } else if (const QString text = "its own size, " + QString::number(mpc, 'g', 4) + " Mpc a side"; extra >= 0) {
        sim_->setItemText(extra, text);
    } else {
        sim_->addItem(text, QString("custom"));
    }
    if (const int i = sim_->findData(qs(sim)); i >= 0) sim_->setCurrentIndex(i);
}

void TwinDialog::choose(const std::string& what) {
    if (what == "twin" || what == "gpc" || what == "set") return make_->set_value(what);
    const bool gpc = what.rfind("Gpc", 0) == 0;
    if (make() != "set") make_->set_value(gpc ? "gpc" : "twin");
    if (const int i = sim_->findData(gpc ? QString("Gpc") : qs(what)); i >= 0) sim_->setCurrentIndex(i);
    if (what == "Gpc-910") particles_->setValue(910);
}

void TwinDialog::set_programs(const std::string& monofonic, const std::string& gadget) {
    if (!monofonic.empty()) monofonic_->setText(qs(monofonic));
    if (!gadget.empty()) gadget_->setText(qs(gadget));
}

void TwinDialog::set_data_root(const std::string& root) {
    if (root == data_root_) return;
    data_root_ = root;
    guess_check();
    default_folder();
    changed();
}

void TwinDialog::make_changed() {
    fill_boxes();
    const std::string m = make();
    about_->setText(m == "twin" ? "A TNG box once more, from its own seed but with the particles starting on a regular grid. Curved cells need such a start; TNG's own particles "
                                  "do not have it."
                    : m == "gpc" ? "A box as large as TNG-Cluster's (1004 Mpc a side) with a seed of its own, for large voids and massive clusters. Its particles start on a "
                                   "regular grid, as curved cells need."
                                 : "Boxes of one size, each with a seed of its own, made one after the other. Their void catalogues are put together, and the scatter between the "
                                   "boxes gives the error bars. The figures: Plots tab, Voids of a box set.");
    box_changed();
    if (folder_edited_) folder_changed(), changed();         // (a set's settings, now that sets are what this is about)
    fit(true);
}

void TwinDialog::box_changed() {
    filling_ = true;
    if (make() != "gpc" && sim() != "custom") own_.sim = sim();
    particles_->setValue(own_.particles = particles_default(sim()));
    filling_ = false;
    guess_check();
    default_folder();
    changed();
}

// (the last guess goes with its box: the initial conditions of another one never match)
void TwinDialog::guess_check() {
    const std::string ics = make() == "twin" ? tng_ics(data_root_, sim()) : "";
    const bool fill = filling_;
    filling_ = true;
    if (check_->text().isEmpty() || trimmed(check_) == check_guess_) check_->setText(qs(ics));
    check_guess_ = ics;
    filling_ = fill;
}

void TwinDialog::default_folder() {
    if (folder_edited_) return;
    folder_->setText(qs(folder_for(data_root_, make(), sim(), particles_->value())));
    folder_changed();
}

void TwinDialog::folder_changed() {
    kind_ = simjobs::folder_kind(trimmed(folder_));
    const auto had = simjobs::settings_in(trimmed(folder_));
    // (only what this choice can show: a set is not a twin, nor is a 1 Gpc box one of TNG)
    const bool here = had && had->particles && had->set() == (make() == "set") && (had->set() || (had->sim == "Gpc") == (make() == "gpc"));
    auto pick = [](QComboBox* c, const std::string& v) {
        if (const int i = c->findData(qs(v)); i >= 0) c->setCurrentIndex(i);
    };
    const std::string was = sim();
    filling_ = true;
    if (make() != "gpc") show_box(here ? had->sim : own_.sim, here ? had->box_mpc : 0);
    particles_->setValue(here ? had->particles : own_.particles);
    boxes_->setValue(here && had->set() ? had->boxes : own_.boxes);
    pick(code_, here && !had->set() ? had->code : own_.code);
    pick(keep_, here && had->set() ? had->keep : own_.keep);
    redshifts_->setText(here && !had->redshifts.empty() ? qs(had->redshifts) : qs(own_.redshifts));
    filling_ = false;
    if (sim() != was) guess_check();
}

void TwinDialog::look_again() {
    asked_.clear();                            // (the free memory and disk are other ones now)
    if (simjobs::folder_kind(trimmed(folder_)) != kind_) folder_changed();
}

TwinSettings TwinDialog::settings() const {
    TwinSettings t;
    t.sim = sim();
    t.particles = particles_->value();
    t.boxes = make() == "set" ? boxes_->value() : 1;
    t.folder = trimmed(folder_);
    t.redshifts = simjobs::redshift_arg(trimmed(redshifts_));
    t.keep = ss(keep_->currentData().toString());
    if (t.set())                       // (a set that is there keeps to its own choice: said only when it is to change)
        if (const auto had = simjobs::settings_in(t.folder); had && had->set() && had->keep == t.keep) t.keep.clear();
    t.check = make() == "twin" ? trimmed(check_) : "";
    t.monofonic = trimmed(monofonic_);
    t.gadget = trimmed(gadget_);
    t.ics_only = !t.set() && ics_only_->isChecked();
    t.code = ss(code_->currentData().toString());
    return t;
}

void TwinDialog::before_job() {
    for (QSpinBox* s : {particles_, boxes_}) s->interpretText();
}

SimWindow::Found TwinDialog::found(const simjobs::SimJob& job) const {
    const auto& t = static_cast<const TwinSettings&>(job);
    if (t.set()) {
        const simjobs::SetState st = simjobs::set_state(t.folder);
        if (!st.boxes || !t.folder_problem().empty()) return {};
        const auto had = simjobs::settings_in(t.folder);
        const QString n = QString::number(st.boxes);
        const bool all = st.done >= st.boxes, more = t.boxes > st.boxes;
        const bool less = st.done && !t.keep.empty() && simjobs::keep_level(t.keep) < simjobs::keep_level(had->keep);
        const bool one = st.boxes == 1;
        QString text = all ? (one ? QString("Finished: the one box of this set is done.") : "Finished: all " + n + " boxes of this set are done.")
                     : one ? QString("A set of one box is in this folder, not done yet.")
                           : "A set of " + n + " boxes is in this folder, " + (st.done ? QString::number(st.done) : QString("none")) + " of them done.";
        if (more) text += " Run adds " + QString::number(t.boxes - st.boxes) + (all ? "." : " and makes the rest.");
        else text += all ? " A larger number adds boxes." : " Run makes the rest. A larger number adds boxes.";
        QStringList gone;
        const int from = simjobs::keep_level(had->keep), to = simjobs::keep_level(t.keep);
        if (from > 2 && to < 3) gone << "the initial conditions";
        if (from > 0 && to < 1) gone << "the particles";
        if (from > 1 && to < 2) gone << "the grids";
        const QString last = gone.isEmpty() ? QString() : gone.takeLast();
        if (less) text += qs("\n" + std::string(jobqueue::check_icon("warn"))) + "Run also deletes what is no longer to be kept (" + gone.join(", ") +
                          (gone.isEmpty() ? "" : " and ") + last + ") of the " + (st.done == 1 ? "box that is" : QString::number(st.done) + " boxes that are") + " done.";
        return {text, all, false, more || less, {plots_}};
    }
    if (const std::string kind = simjobs::folder_kind(t.folder); kind != "twin") return {};
    const RunState st = simjobs::run_state(t.folder);
    if (st.what == RunState::finished) {
        QString z;
        for (double v : st.redshifts) z += (z.isEmpty() ? "z = " : ", ") + QString::number(v);
        return {"Finished: " + QString::number(st.there) + (st.there == 1 ? " snapshot" : " snapshots") + (z.isEmpty() ? "" : " (" + z + ")") +
                    ". A new run goes into another folder.",
                true, false, false, {use_, zoom_}};
    }
    if (t.goes_on() && t.folder_problem().empty())
        return {"A run stopped in this folder" + (st.wanted ? " with " + QString::number(st.there) + " of its " + QString::number(st.wanted) + (st.wanted == 1 ? " snapshot" : " snapshots") : QString()) +
                " written: Run goes on with it, with the settings it was started with."};
    if (const auto own = t.settings_waiting(); own && t.folder_problem().empty()) {
        const std::string words = simjobs::own_words(t.folder, t.code);
        const QString with = words.empty() ? QString() : " (" + qs(words) + ")";
        const int begun = simjobs::begun(t.folder);
        if (begun == 2) return {"A run stopped in this folder before anything of it was kept" + with + ": Run starts it again from the beginning."};
        if (begun == 1) return {"The initial conditions of this run are in this folder" + with + (t.ics_only ? ": Run makes them again." : ", its simulation has not run yet: Run makes both.")};
        return {"The settings of this run are in this folder, not started yet" + with + ": Run starts it with them."};
    }
    return {};
}

void TwinDialog::update_rows() {
    const TwinSettings t = settings();
    const std::string m = make();
    const RunState::What what = t.set() ? RunState::none : simjobs::run_state(t.folder).what;
    const Found f = found(t);
    form_->setRowVisible(rows_.box, m != "gpc");
    form_->setRowVisible(rows_.boxes, m == "set");
    form_->setRowVisible(rows_.keep, m == "set");
    form_->setRowVisible(rows_.code, m != "set");
    form_->setRowVisible(rows_.check, m == "twin");
    form_->setRowVisible(rows_.gadget, m != "set" && t.code == "gadget4");
    form_->setRowVisible(rows_.ics_only, m != "set");
    particles_note_->setText(m == "gpc" && t.code == "pm" ? "910³ is the most that 64 GB of memory holds, its grids included" : "");
    monofonic_word_->setText(simjobs::program_found(t.monofonic) ? "found" : "not found");
    gadget_word_->setText(simjobs::program_found(t.gadget) ? "found" : "not found");
    write_->setVisible(m != "set" && what == RunState::none);
    bool z_ok = true;
    try {
        simjobs::redshift_list(t.redshifts);
    } catch (const std::exception&) {
        z_ok = false;
    }
    write_->setEnabled(!t.folder.empty() && z_ok && t.folder_problem().empty());
    const bool ask = what == RunState::none && z_ok && !(f.finished && !f.more) && t.folder_problem().empty();      // (a mistake is said once: in the line)
    form_->setRowVisible(rows_.needs, ask);
    if (ask) ask_soon_->start();
    else ask_soon_->stop(), asked_.clear(), refused_ = false;
}

// 'lamina twin ... --plan' in the background: the memory and the disk that this run takes
void TwinDialog::ask_needs() {
    const TwinSettings t = settings();
    std::vector<std::string> a = t.argv("lamina");
    a.erase(a.begin());
    a.push_back("--plan");
    std::string key;
    for (const auto& w : a) key += w + "\n";
    if (key == asked_) return;                               // (answered, or being answered)
    asked_ = key;
    refused_ = false;
    if (t.folder.empty()) return ask_->stop(), needs_->set("");
    if (needs_->text().isEmpty()) needs_->set("…");
    ask_->start(a, [this](int code, const std::string&, const QString& err) {
        needs_->set(code == 0 ? needs_text(err) : refusal(err));
        refused_ = code != 0;
        refresh();
    });
}

void TwinDialog::wait() {
    if (ask_soon_->isActive()) ask_soon_->stop(), ask_needs();
    ask_->wait();
    write_ask_->wait();
}

void TwinDialog::write_settings() {
    std::vector<std::string> a = settings().argv("lamina");
    a.erase(a.begin());
    a.push_back("--write-only");
    const QString folder = folder_->text().trimmed();
    const bool image = in_appimage() && settings().code != "gadget4";       // (its own lamina is gone once the app closes)
    write_ask_->start(a, [this, folder, image](int code, const std::string&, const QString& err) {
        folder_changed();
        refresh();
        say(code != 0 ? refusal(err)
                      : "Written into " + folder + ". run_twin.sh there does the run by hand" +
                            (image ? ", with LAMINA=<a lamina program outside the AppImage> before it." : "."));
    });
}

}  // namespace lamina::app
