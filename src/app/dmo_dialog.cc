// The New simulation window (dmo_dialog.h).
#include "dmo_dialog.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <QCheckBox>
#include <QComboBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>

#include "../analysis/jobs/jobs.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/runs/runlog.h"
#include "../analysis/runs/dmo_presets.h"
#include "../analysis/base/util.h"
#include "widgets.h"

namespace lamina::app {

namespace fs = std::filesystem;
using simjobs::RunState;
using simjobs::DmoSettings;

namespace {
constexpr int kSetGrids[] = {256, 512, 1024};
std::string trimmed(const QLineEdit* e) { return e->text().trimmed().toStdString(); }

int particles_default(const std::string& sim) {
    const lamina::DmoPreset* p = lamina::dmo_preset(sim);
    return p ? p->particles : 624;
}

// beside the box it is a run of: <data root>/TNG300/TNG300-DMO-624, Gpc/Gpc-910, a set TNG300/TNG300-box-set-624
std::string folder_for(const std::string& data_root, const std::string& make, const std::string& sim, int particles) {
    const char* what = make == "set" ? "-box-set-" : sim == "Gpc" ? "-" : "-DMO-";
    const std::string n = std::to_string(particles), folder = runs::new_run_folder(data_root, sim, sim + what + n);
    if (make != "dmo" || sim == "Gpc" || is_dir(folder)) return folder;
    const std::string old = runs::new_run_folder(data_root, sim, sim + "-twin-" + n);      // (made before 2027)
    return is_dir(old) ? old : folder;
}

// the -3-Dark run's initial conditions, where they are on the disk
std::string tng_ics(const std::string& data_root, const std::string& sim) {
    if (data_root.empty()) return "";
    return runs::ics_file((fs::path(runlog::expand_user(data_root)) / sim / (sim + "-3-Dark")).generic_string());
}
}  // namespace

DmoDialog::DmoDialog(QWidget* parent, const std::string& data_root) : SimWindow(parent, "New simulation"), data_root_(data_root) {
    make_ = new ChoiceRadios({{"dmo", "DMO of a TNG box", "Dark matter only, from TNG's own seed, with particles started on a regular grid"},
                              {"gpc", "1 Gpc box", ""},
                              {"set", "Box set", "Boxes of one size, each with its own seed, for error bars"}});
    make_->setObjectName("make");
    make_->on_changed.push_back([this] { make_changed(); });
    form_ = add_form();
    form_->addRow("Kind", make_);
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
    set_tip(particles_, "Even numbers only");          // (monofonIC's field matches TNG's only at even counts)
    connect(particles_, &QSpinBox::valueChanged, this, [this](int v) {
        if (v % 2) return particles_->setValue(v + 1);
        if (filling_) return;
        own_.particles = v;
        defaults();
        changed();
    });
    form_->addRow("Particles", button_row({particles_}));
    boxes_ = new QSpinBox;
    boxes_->setObjectName("boxes");
    boxes_->setRange(2, 999);
    boxes_->setValue(8);
    boxes_->setKeyboardTracking(false);
    connect(boxes_, &QSpinBox::valueChanged, this, [this](int v) {
        if (filling_) return;
        own_.boxes = v;
        changed();
    });
    boxes_->setMinimumWidth(particles_->sizeHint().width());
    form_->addRow("Boxes", button_row({boxes_}));
    rows_.boxes = form_->rowCount() - 1;
    no_dark_energy_ = new QCheckBox("Also without dark energy");
    no_dark_energy_->setObjectName("no_dark_energy");
    no_dark_energy_->setToolTip("The same boxes from the same starts, compared at equal growth");
    connect(no_dark_energy_, &QCheckBox::toggled, this, [this](bool on) {
        if (filling_) return;
        own_.no_dark_energy = on;
        changed();
    });
    form_->addRow("", no_dark_energy_);
    rows_.no_dark_energy = form_->rowCount() - 1;
    grid_ = new QComboBox;
    grid_->setObjectName("grid");
    for (int n : kSetGrids) grid_->addItem(QString::number(n) + "³", n);
    connect(grid_, &QComboBox::currentIndexChanged, this, [this](int) {
        if (filling_) return;
        own_.grid = grid_->currentData().toInt();
        changed();
    });
    form_->addRow("Density grid", grid_);
    rows_.grid = form_->rowCount() - 1;
    keep_ = new QComboBox;
    keep_->setObjectName("keep");
    keep_->addItem("Particles and tables", QString("snapshots"));
    keep_->addItem("Tables only", QString("tables"));
    keep_->addItem("Particles, tables and grids", QString("grids"));
    keep_->addItem("Everything", QString("all"));
    set_tip(keep_, "The rest is deleted once the box's voids are measured");
    form_->addRow("Keep per box", keep_);
    rows_.keep = form_->rowCount() - 1;
    ics_only_ = new QCheckBox("Initial conditions only");
    ics_only_->setObjectName("ics_only");
    connect(ics_only_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    form_->addRow("", ics_only_);
    rows_.ics_only = form_->rowCount() - 1;
    code_ = new QComboBox;
    code_->setObjectName("code");
    code_->addItem("Particle mesh (fast)", QString("pm"));
    code_->addItem("Tree (slower, resolves the halos)", QString("tree"));
    set_tip(code_, "Particle mesh: softer halo centres, fewer small halos");
    for (QComboBox* c : {keep_, code_})
        connect(c, &QComboBox::currentIndexChanged, this, [this, c](int) {
            if (filling_) return;
            const std::string v = ss(c->currentData().toString());
            if (c == keep_) own_.keep = v;
            else if (v != "gadget4") own_.code = v;          // (a folder's, not the user's for the next one)
            changed();
        });
    form_->addRow("Evolve with", code_);
    rows_.code = form_->rowCount() - 1;
    redshifts_ = new QLineEdit("0");
    redshifts_->setObjectName("redshifts");
    redshifts_->setPlaceholderText("0, 0.5, 1");
    redshifts_->setToolTip("Below 0 is the future, down to -0.99");
    connect(redshifts_, &QLineEdit::textChanged, this, [this](const QString& t) {
        if (filling_) return;
        own_.redshifts = ss(t);
        changed();
    });
    form_->addRow("Snapshots at z =", redshifts_);
    rows_.redshifts = form_->rowCount() - 1;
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
    check_->setToolTip("The run stops when its start does not match TNG's");
    connect(check_, &QLineEdit::textChanged, this, [this](const QString&) {
        if (!filling_) changed();
    });
    path_row(form_, "Check against", check_, [this] {
        return QFileDialog::getOpenFileName(this, "TNG's initial conditions", check_->text(), "HDF5 (*.hdf5 *.h5);;All files (*)");
    });
    rows_.check = form_->rowCount() - 1;
    monofonic_ = new QLineEdit("monofonIC");
    monofonic_->setObjectName("monofonic");
    monofonic_->setToolTip("The program that makes the initial conditions");
    gadget_ = new QLineEdit("Gadget4");
    gadget_->setObjectName("gadget");
    for (QLineEdit* e : {monofonic_, gadget_})
        connect(e, &QLineEdit::textChanged, this, [this](const QString&) { changed(); });
    path_row(form_, "monofonIC", monofonic_, [this] { return QFileDialog::getOpenFileName(this, "The monofonIC program", monofonic_->text()); });
    rows_.monofonic = form_->rowCount() - 1;
    path_row(form_, "Gadget-4", gadget_, [this] { return QFileDialog::getOpenFileName(this, "The Gadget-4 program", gadget_->text()); });
    rows_.gadget = form_->rowCount() - 1;
    needs_ = new RowText("needs");
    form_->addRow("Needs", needs_);
    rows_.needs = form_->rowCount() - 1;
    ask_ = new Ask(this);
    ask_soon_ = new QTimer(this);
    ask_soon_->setSingleShot(true);
    ask_soon_->setInterval(300);
    connect(ask_soon_, &QTimer::timeout, this, [this] { ask_needs(); });

    use_ = make_button("use", "Use on the Grids tab", "Its last snapshot, with curved cells", [this] {
        const auto snaps = simjobs::run_snapshots(trimmed(folder_));
        if (snaps.empty() || !use_snapshot) return;
        use_snapshot(snaps.back(), runs::grids_folder_of(snaps.back()));
        accept();
    });
    zoom_ = make_button("zoom", "Zoom in on a cluster…", "", [this] {
        if (!open_zoom) return;
        const std::string run = runlog::expand_user(trimmed(folder_));
        accept();
        open_zoom(run);
    });
    plots_ = make_button("plots", "Open on the Plots tab", "", [this] {
        if (!open_plots) return;
        open_plots(settings().figures_folder());
        accept();
    });
    add_footer({use_, zoom_, plots_}, {use_, zoom_, plots_});
    resize(720, 200);
    fill_boxes();
    make_changed();
}

std::string DmoDialog::make() const { return make_->value(); }
std::string DmoDialog::sim() const { return make() == "gpc" ? "Gpc" : ss(sim_->currentData().toString()); }

// the boxes to choose from: TNG's, and for a set the 1 Gpc size too
void DmoDialog::fill_boxes() {
    const std::string was = own_.sim;
    const bool fill = filling_;
    filling_ = true;
    sim_->clear();
    for (const auto& p : lamina::kDmoPresets)
        if (const std::string name = p.name; make() == "set" || name != "Gpc")
            sim_->addItem(qs((name == "Gpc" ? "1 Gpc" : name) + ", " + std::to_string(std::lround(p.box / lamina::kTngH)) + " Mpc"), QString(p.name));
    sim_->setCurrentIndex(std::max(0, sim_->findData(qs(was))));
    own_.sim = ss(sim_->currentData().toString());
    filling_ = fill;
}

void DmoDialog::show_box(const std::string& sim, double mpc) {
    const int extra = sim_->findData(QString("custom"));
    if (sim != "custom") {
        if (extra >= 0) sim_->removeItem(extra);
    } else if (const QString text = QString::number(mpc, 'g', 4) + " Mpc"; extra >= 0) {
        sim_->setItemText(extra, text);
    } else {
        sim_->addItem(text, QString("custom"));
    }
    if (const int i = sim_->findData(qs(sim)); i >= 0) sim_->setCurrentIndex(i);
}

void DmoDialog::show_grid(int cells) {
    if (const int i = grid_->count() - 1; i >= int(std::size(kSetGrids)) && grid_->itemData(i).toInt() != cells) grid_->removeItem(i);
    if (grid_->findData(cells) < 0) grid_->addItem(QString::number(cells) + "³", cells);
    grid_->setCurrentIndex(grid_->findData(cells));
}

void DmoDialog::show_code(const std::string& code) {
    const int extra = code_->findData(QString("gadget4"));
    if (code == "gadget4" && extra < 0) code_->addItem("Gadget-4", QString("gadget4"));
    else if (code != "gadget4" && extra >= 0) code_->removeItem(extra);
    if (const int i = code_->findData(qs(code)); i >= 0) code_->setCurrentIndex(i);
}

void DmoDialog::choose(const std::string& what) {
    if (what == "dmo" || what == "gpc" || what == "set") return make_->set_value(what);
    const bool gpc = what == "Gpc";
    if (make() != "set") make_->set_value(gpc ? "gpc" : "dmo");
    if (const int i = sim_->findData(qs(what)); i >= 0) sim_->setCurrentIndex(i);
}

void DmoDialog::set_programs(const std::string& monofonic, const std::string& gadget) {
    monofonic_missing_ = gadget_missing_ = false;
    if (!monofonic.empty()) monofonic_->setText(qs(monofonic));
    if (!gadget.empty()) gadget_->setText(qs(gadget));
}

void DmoDialog::set_data_root(const std::string& root) {
    if (root == data_root_) return;
    data_root_ = root;
    guess_check();
    defaults();
    changed();
}

void DmoDialog::make_changed() {
    fill_boxes();
    box_changed();
    if (folder_edited_) folder_changed(), changed();         // (a set's settings, now that sets are what this is about)
    fit(true);
}

void DmoDialog::box_changed() {
    filling_ = true;
    if (make() != "gpc" && sim() != "custom") own_.sim = sim();
    particles_->setValue(own_.particles = particles_default(sim()));
    filling_ = false;
    guess_check();
    defaults();
    changed();
}

// (the last guess goes with its box: the initial conditions of another one never match)
void DmoDialog::guess_check() {
    const std::string ics = make() == "dmo" ? tng_ics(data_root_, sim()) : "";
    const bool fill = filling_;
    filling_ = true;
    if (check_->text().isEmpty() || trimmed(check_) == check_guess_) check_->setText(qs(ics));
    check_guess_ = ics;
    filling_ = fill;
}

void DmoDialog::defaults() {
    if (!own_.grid && kind_ != "set") {
        filling_ = true;
        show_grid(lamina::set_grid(particles_->value()));
        filling_ = false;
    }
    if (folder_edited_) return;
    folder_->setText(qs(folder_for(data_root_, make(), sim(), particles_->value())));
    folder_changed();
}

void DmoDialog::folder_changed() {
    kind_ = simjobs::folder_kind(trimmed(folder_));
    const auto had = simjobs::settings_in(trimmed(folder_));
    // (only what this choice can show: a set is not a DMO run, nor is a 1 Gpc box one of TNG)
    const bool here = had && had->particles && had->set() == (make() == "set") && (had->set() || (had->sim == "Gpc") == (make() == "gpc"));
    auto pick = [](QComboBox* c, const std::string& v) {
        if (const int i = c->findData(qs(v)); i >= 0) c->setCurrentIndex(i);
    };
    const std::string was = sim();
    filling_ = true;
    if (make() != "gpc") show_box(here ? had->sim : own_.sim, here ? had->box_mpc : 0);
    particles_->setValue(here ? had->particles : own_.particles);
    boxes_->setValue(here && had->set() ? had->boxes : own_.boxes);
    universe_ = here ? had->universe : "";
    no_dark_energy_->setChecked(universe_.empty() && (own_.no_dark_energy || (here && had->set() && simjobs::set_state(had->pair_folder()).boxes)));
    show_grid(here && had->grid ? had->grid : own_.grid ? own_.grid : lamina::set_grid(particles_->value()));
    show_code(here && !had->set() ? had->code : own_.code);
    pick(keep_, here && had->set() ? had->keep : own_.keep);
    redshifts_->setText(here && !had->redshifts.empty() ? qs(had->redshifts) : qs(own_.redshifts));
    filling_ = false;
    if (sim() != was) guess_check();
}

void DmoDialog::showEvent(QShowEvent* e) {
    monofonic_missing_ = gadget_missing_ = false;
    SimWindow::showEvent(e);
}

void DmoDialog::look_again() {
    asked_.clear();                            // (the free memory and disk are other ones now)
    if (simjobs::folder_kind(trimmed(folder_)) != kind_) folder_changed();
}

DmoSettings DmoDialog::settings() const {
    DmoSettings t;
    t.sim = sim();
    t.particles = particles_->value();
    t.boxes = make() == "set" ? boxes_->value() : 1;
    t.folder = trimmed(folder_);
    t.redshifts = simjobs::redshift_arg(trimmed(redshifts_));
    t.grid = t.set() ? grid_->currentData().toInt() : 0;
    t.no_dark_energy = t.set() && no_dark_energy_->isChecked();
    t.keep = ss(keep_->currentData().toString());
    if (t.set())                       // (a set that is there keeps to its own choice: said only when it is to change)
        if (const auto had = simjobs::settings_in(t.folder); had && had->set() && had->keep == t.keep) t.keep.clear();
    t.check = make() == "dmo" ? trimmed(check_) : "";
    t.monofonic = trimmed(monofonic_);
    t.gadget = trimmed(gadget_);
    t.ics_only = !t.set() && ics_only_->isChecked();
    t.code = ss(code_->currentData().toString());
    if (t.ics_only) {                  // (a mistake in the row that is hidden then is none)
        try {
            simjobs::redshift_list(t.redshifts, t.start());
        } catch (const std::exception&) {
            t.redshifts = "0";
        }
    }
    return t;
}

void DmoDialog::before_job() {
    for (QSpinBox* s : {particles_, boxes_}) s->interpretText();
}

SimWindow::Found DmoDialog::found(const simjobs::SimJob& job) const {
    const auto& t = static_cast<const DmoSettings&>(job);
    if (t.set()) {
        const simjobs::SetState st = simjobs::set_state(t.folder);
        if (!st.boxes || !t.folder_problem().empty()) return {};
        const auto had = simjobs::settings_in(t.folder);
        const QString n = QString::number(st.boxes);
        const bool all = st.done >= st.boxes, adds = t.boxes > st.boxes;
        const simjobs::ToDo left = simjobs::to_do(t);
        const int pairs = t.paired() ? std::max(t.boxes, st.boxes) - left.pair : 0;
        const bool pairs_too = left.pair > 0, more = adds || pairs_too;
        // what a smaller choice removes, from the boxes of both sets
        int from = 0, cut = 0;
        const int to = simjobs::keep_level(t.keep);
        for (const std::string& f : {t.folder, t.paired() ? t.pair_folder() : std::string()}) {
            const auto of = f.empty() || t.keep.empty() ? std::nullopt : simjobs::settings_in(f);
            const int done = of && of->set() ? simjobs::set_state(f).done : 0;
            if (done && to < simjobs::keep_level(of->keep)) from = std::max(from, simjobs::keep_level(of->keep)), cut += done;
        }
        const bool less = cut > 0;
        const bool one = st.boxes == 1;
        QString text = all ? "Finished: " + n + (one ? " box" : " boxes") + (t.paired() && pairs ? " (" + (pairs < st.boxes ? QString::number(pairs) + " also " : QString("also ")) + "without dark energy)"
                                                 : had->universe.empty() ? QString() : " (" + qs(had->universe) + ")") + "."
                     : one ? QString("This set has 1 box, not done yet.")
                           : "This set has " + n + " boxes, " + (st.done ? QString::number(st.done) : QString("none")) + " done.";
        if (adds) text += " Run adds " + QString::number(t.boxes - st.boxes) + (all ? "." : st.done ? " and makes the rest." : " and makes them all.");
        else if (all && pairs_too) text += " Run makes " + QString(pairs ? "the rest" : one ? "it" : "them") + " without dark energy.";
        else text += all ? " A larger number adds boxes." : st.done ? " Run makes the rest." : one ? " Run makes it." : " Run makes them.";
        QStringList gone;
        if (from > 2 && to < 3) gone << "the initial conditions";
        if (from > 0 && to < 1) gone << "the particles";
        if (from > 1 && to < 2) gone << "the grids";
        const QString last = gone.isEmpty() ? QString() : gone.takeLast();
        if (less) text += qs("\n" + std::string(jobqueue::check_icon("warn"))) + "Run also deletes " + gone.join(", ") + (gone.isEmpty() ? "" : " and ") + last + " of the " +
                          (cut == 1 ? "finished box" : QString::number(cut) + " finished boxes");
        return {text, all, false, more || less, {plots_}};
    }
    if (const std::string kind = simjobs::folder_kind(t.folder); kind != "dmo") return {};
    const RunState st = simjobs::run_state(t.folder);
    if (st.what == RunState::finished) {
        QString z;
        for (double v : st.redshifts) z += (z.isEmpty() ? "z = " : ", ") + QString::number(v);
        return {"Finished: " + QString::number(st.there) + (st.there == 1 ? " snapshot" : " snapshots") + (z.isEmpty() ? "" : " (" + z + ")"),
                true, false, false, {use_, zoom_}};
    }
    if (t.goes_on() && t.folder_problem().empty())
        return {"Stopped" + (st.wanted ? " after " + QString::number(st.there) + " of " + QString::number(st.wanted) + (st.wanted == 1 ? " snapshot" : " snapshots") : QString()) +
                ": Run continues it with its own settings"};
    if (const auto own = t.settings_waiting(); own && t.folder_problem().empty()) {
        const std::string words = simjobs::own_words(t.folder, t.code);
        const QString with = words.empty() ? QString() : " (" + qs(words) + ")";
        const int begun = simjobs::begun(t.folder);
        if (begun == 2) return {"Stopped before anything was saved" + with + ": Run starts it again"};
        if (begun == 1 && t.ics_made())
            return t.ics_only ? Found{"Its initial conditions are here" + with, true, false, false, {nullptr}} : Found{"Only its initial conditions are here" + with + ": Run starts from them"};
        if (begun == 1) return {t.ics_only ? "Its initial conditions are here" + with + ": Run makes them again" : "Only its initial conditions are here" + with + ": Run starts it from the beginning"};
        return {"Settings written, not started" + with + ": Run starts it"};
    }
    return {};
}

void DmoDialog::update_rows() {
    const DmoSettings t = settings();
    const std::string m = make();
    const RunState::What what = t.set() ? RunState::none : simjobs::run_state(t.folder).what;
    const Found f = found(t);
    form_->setRowVisible(rows_.box, m != "gpc");
    form_->setRowVisible(rows_.boxes, m == "set");
    form_->setRowVisible(rows_.no_dark_energy, m == "set" && universe_.empty());
    form_->setRowVisible(rows_.grid, m == "set");
    form_->setRowVisible(rows_.keep, m == "set");
    form_->setRowVisible(rows_.code, m != "set");
    form_->setRowVisible(rows_.check, m == "dmo");
    // (a program's row shows while the program is missing, and stays until the window opens again)
    auto program_row = [this](int row, const std::string& program, bool needed, bool& missing) {
        missing = missing || (needed && !simjobs::program_found(program));
        form_->setRowVisible(row, needed && missing);
    };
    program_row(rows_.monofonic, t.monofonic, !(f.finished && !f.more) && !t.goes_on() && !t.ics_made(), monofonic_missing_);
    program_row(rows_.gadget, t.gadget, m != "set" && t.code == "gadget4", gadget_missing_);
    form_->setRowVisible(rows_.ics_only, m != "set");
    form_->setRowVisible(rows_.redshifts, !t.ics_only);
    bool z_ok = true;
    try {
        simjobs::redshift_list(t.redshifts, t.start());
    } catch (const std::exception&) {
        z_ok = false;
    }
    const bool ask = what == RunState::none && z_ok && !(f.finished && !f.more) && t.folder_problem().empty();      // (a mistake is said once: in the line)
    form_->setRowVisible(rows_.needs, ask);
    if (ask) ask_soon_->start();
    else ask_soon_->stop(), asked_.clear(), refused_ = false;
}

// 'lamina dmo ... --plan' in the background: the memory and the disk that this run takes
void DmoDialog::ask_needs() {
    const DmoSettings t = settings();
    // (of a set and the one without dark energy: the boxes still to be made in both)
    const simjobs::ToDo left = t.paired() ? simjobs::to_do(t) : simjobs::ToDo{};
    const bool second = t.paired() && !left.own;
    std::vector<std::string> a = second ? t.pair_argv("lamina") : t.argv("lamina");
    a.erase(a.begin());
    a.push_back("--plan");
    if (!second && left.pair) a.insert(a.end(), {"--and-boxes", std::to_string(left.pair)});
    std::string key;
    for (const auto& w : a) key += w + "\n";
    if (key == asked_) return;                               // (answered, or being answered)
    asked_ = key;
    refused_ = false;
    if (t.folder.empty()) return ask_->stop(), needs_->say("");
    if (needs_->said().isEmpty()) needs_->say("…");
    ask_->start(a, [this](int code, const std::string&, const QString& err) {
        needs_->say(code == 0 ? needs_text(err) : refusal(err));
        refused_ = code != 0;
        refresh();
    });
}

void DmoDialog::wait() {
    if (ask_soon_->isActive()) ask_soon_->stop(), ask_needs();
    ask_->wait();
}

}  // namespace lamina::app
