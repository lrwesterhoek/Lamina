// The job tabs' widgets (job_tabs.h): the data panel and the five tabs, as tests/reference/gui/app_tabs.py builds them.
#include <QAbstractItemView>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QIntValidator>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/jobs_detail.h"
#include "../analysis/launcher_text.h"
#include "job_tabs.h"
#include "widgets.h"

namespace lamina::app {

namespace tx = texts;

namespace {
QString L(const char* key) { return qs(tx::ui(key)); }
}  // namespace

// ================================================================ shared data panel
QWidget* JobTabs::build_data_panel() {
    auto* g = new QGroupBox;
    auto* f = new QFormLayout(g);
    data_form_ = f;
    root_edit_ = new QLineEdit;
    connect(root_edit_, &QLineEdit::editingFinished, this, [this] { root_changed(); });
    QHBoxLayout* root = dir_row(root_edit_, [this] { browse_root(); });
    setup_btn_ = new QPushButton(L("setup"));
    setup_btn_->setToolTip("Data folder, building the programs, the TNG API key, and the demo");
    connect(setup_btn_, &QPushButton::clicked, this, [this] { if (run_setup) run_setup(); });
    root->addWidget(setup_btn_);
    f->addRow("Data root", root);
    sim_combo_ = new QComboBox;
    connect(sim_combo_, &QComboBox::currentTextChanged, this, [this](const QString&) { sim_changed(); });
    f->addRow("Simulation", sim_combo_);
    snap_list_ = new QListWidget;
    snap_list_->setFont(mono());
    snap_list_->setMinimumHeight(150);
    snap_list_->setMaximumHeight(190);
    connect(snap_list_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
    f->addRow("Snapshots", snap_list_);
    all_btn_ = new QPushButton(L("select_all"));
    none_btn_ = new QPushButton(L("select_none"));
    mark_btn_ = new QPushButton;
    connect(all_btn_, &QPushButton::clicked, this, [this] { select_snaps("all"); });
    connect(none_btn_, &QPushButton::clicked, this, [this] { select_snaps("none"); });
    connect(mark_btn_, &QPushButton::clicked, this, [this] { select_snaps("mark"); });
    QHBoxLayout* row = button_row({all_btn_, none_btn_, mark_btn_});
    f->addRow("", row);
    return g;
}

// ================================================================ Data tab
QWidget* JobTabs::build_data_tab() {
    auto* col = new QVBoxLayout;
    auto* g = new QGroupBox("Simulation");
    auto* f = new QFormLayout(g);
    d_sim_ = new QComboBox;
    d_sim_->setEditable(true);
    d_sim_->setInsertPolicy(QComboBox::NoInsert);
    connect(d_sim_, &QComboBox::activated, this, [this](int) { data_sim_changed(); });
    connect(d_sim_->lineEdit(), &QLineEdit::editingFinished, this, [this] { data_sim_changed(); });
    f->addRow("Name", d_sim_);
    d_target_ = note();
    f->addRow("", d_target_);
    col->addWidget(g);

    g = new QGroupBox("Snapshots");
    auto* v = new QVBoxLayout(g);
    d_table_ = new QTableWidget(0, 4);
    d_table_->setHorizontalHeaderLabels({"Snapshot", "z", "Particles", "Group catalogue"});
    d_table_->verticalHeader()->setVisible(false);
    d_table_->verticalHeader()->setDefaultSectionSize(22);
    d_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    d_table_->setSelectionMode(QAbstractItemView::NoSelection);
    QHeaderView* head = d_table_->horizontalHeader();
    head->setSectionResizeMode(QHeaderView::Stretch);
    for (int c : {0, 1}) head->setSectionResizeMode(c, QHeaderView::ResizeToContents);
    d_table_->setMinimumHeight(230);
    connect(d_table_, &QTableWidget::itemChanged, this, [this](QTableWidgetItem*) { changed(); });
    v->addWidget(d_table_, 1);
    std::vector<QWidget*> buttons;
    for (const auto& [key, mode] : std::vector<std::pair<const char*, std::string>>{
             {"select_all", "all"}, {"select_none", "none"}, {"select_not_merged", "missing"}}) {
        auto* b = new QPushButton(L(key));
        connect(b, &QPushButton::clicked, this, [this, m = mode] { select_data(m); });
        buttons.push_back(b);
    }
    d_other_ = new QLineEdit;
    d_other_->setPlaceholderText("add snapshots, e.g. 59 72");
    connect(d_other_, &QLineEdit::editingFinished, this, [this] { add_data_snapshots(); });
    v->addLayout(button_row(buttons, true, d_other_));
    d_whole_ = note();
    v->addWidget(d_whole_);
    col->addWidget(g, 1);

    g = new QGroupBox("Download from the TNG API");
    v = new QVBoxLayout(g);
    d_dl_snap_ = new QCheckBox("Particle snapshots");
    d_dl_gc_ = new QCheckBox("Group catalogues");
    d_dl_tree_ = new QCheckBox("Merger trees (whole simulation)");
    d_dl_ics_ = new QCheckBox("Initial conditions (whole simulation)");
    for (const auto& [cb, text] : std::vector<std::pair<QCheckBox*, const char*>>{
             {d_dl_snap_, "For the ticked snapshots"},
             {d_dl_gc_, "For the ticked snapshots"},
             {d_dl_tree_, "One set for the whole simulation"},
             {d_dl_ics_, "One set for the whole simulation"}}) {
        cb->setToolTip(text);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        v->addWidget(cb);
    }
    col->addWidget(g);

    g = new QGroupBox("Merge into combined files");
    v = new QVBoxLayout(g);
    d_mg_snap_ = new QCheckBox("Snapshots");
    d_mg_gc_ = new QCheckBox("Group catalogues");
    d_mg_tree_ = new QCheckBox("Merger trees");
    d_mg_ics_ = new QCheckBox("Initial conditions");
    d_delete_ = new QCheckBox("Delete the raw chunks after a verified merge");
    for (const auto& [cb, text] : std::vector<std::pair<QCheckBox*, const char*>>{
             {d_mg_snap_, "Writes combined_NNN.hdf5 (h-free units)"},
             {d_mg_gc_, "Writes combined_fof_subhalo_tab_NNN.hdf5"},
             {d_mg_tree_, "Writes combined_tree_extended.hdf5"},
             {d_mg_ics_, "Writes combined_ics.hdf5"},
             {d_delete_, "The chunks are the only copy of what a merged snapshot does not keep: the positions in "
                         "double precision, a full-physics run's gas and stars"}}) {
        cb->setToolTip(text);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        v->addWidget(cb);
    }
    col->addWidget(g);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// ================================================================ presets
QGroupBox* JobTabs::preset_group(const std::string& target) {
    auto* g = new QGroupBox(L("preset"));
    auto* v = new QVBoxLayout(g);
    auto* row = new QHBoxLayout;
    auto* combo = new QComboBox;
    combo->setToolTip("Sets the quality, grid, fields and phase-space options below (never the machine use);\n"
                      "everything stays editable");
    auto* save = new QPushButton(L("save_preset"));
    auto* del = new QPushButton(L("delete_preset"));
    row->addWidget(combo, 1);
    row->addWidget(save);
    row->addWidget(del);
    v->addLayout(row);
    QLabel* about = note();
    about->hide();
    v->addWidget(about);
    connect(combo, &QComboBox::activated, this, [this, target](int) { apply_preset(target); });
    connect(save, &QPushButton::clicked, this, [this, target] { save_preset(target); });
    connect(del, &QPushButton::clicked, this, [this, target] { delete_preset(target); });
    presets_[target] = {combo, del, about};
    fill_presets(target);
    return g;
}

// ================================================================ the run tabs' shared groups
QGroupBox* JobTabs::quality_group(const std::string& tab, const QString& title, const QString& first_label,
                                  QLayout* first_row) {
    QGroupBox* g = group(title);
    QFormLayout* form = form_of(g);
    if (first_row) form->addRow(first_label, first_row);
    RunTabWidgets& sh = shared_[tab];
    std::vector<ChoiceRadios::Choice> qc;
    for (const char* q : jobs::kQualities) qc.push_back({q, qs(jobs::quality_name(q)), qs(tx::quality_tip(q))});
    auto* pair = new ChoiceRadios(qc);
    pair->on_changed.push_back([this] { changed(); });
    auto* qnote = new FormNote;
    std::vector<ChoiceRadios::Choice> fc;
    for (const char* f : jobs::kFavors)
        fc.push_back({f, qs(jobs::favor_name(f) + (std::string(f) == "speed" ? " (CPU + GPU)" : " (CPU, exact)")),
                      qs(tx::favor_tip(f))});
    auto* favor = new ChoiceRadios(fc);
    favor->on_changed.push_back([this] { changed(); });
    GridRow gr = grid_row(this, [this] { changed(); });
    auto* mode = new QComboBox;
    mode->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    mode->setMinimumContentsLength(24);
    for (const char* key : jobs::kRunModes) {
        const auto [text, tip] = tx::run_mode_text(key);
        mode->addItem(qs(text), QString(key));
        mode->setItemData(mode->count() - 1, qs(tip), Qt::ToolTipRole);
    }
    option_tip(mode, "run_mode");
    connect(mode, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    auto* runs_on = new FormNote;
    form->addRow(L("quality"), pair);
    form->addRow("", qnote);
    form->addRow("Exact deposit", favor);
    form->addRow("Grid", gr.row);
    form->addRow(qs(tx::label("run_mode")), mode);
    form->addRow("", runs_on);
    sh.quality = pair;
    sh.quality_note = qnote;
    sh.favor = favor;
    sh.grid = gr.combo;
    sh.grid_cells = gr.label;
    sh.run_mode = mode;
    sh.runs_on = runs_on;
    return g;
}

QGroupBox* JobTabs::ps_options_group(const std::string& tab, const QString& label, QLayout* row) {
    auto* g = new QGroupBox(L("ps_options"));
    auto* f = new QFormLayout(g);
    RunTabWidgets& sh = shared_[tab];
    for (const char* key : {"caustics", "caustic_cusps"}) {
        auto* cb = new QCheckBox(qs(tx::label(key)));
        option_tip(cb, key);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        f->addRow(cb);
        (std::string(key) == "caustics" ? sh.caustics : sh.cusps) = cb;
    }
    if (row) f->addRow(label, row);
    sh.ps_group = g;
    return g;
}

FieldsBox JobTabs::fields_group() {
    FieldsBox fb;
    fb.box = new QGroupBox(L("fields"));
    std::vector<std::pair<std::string, std::string>> nl;
    for (const auto& [name, label] : tx::ps_fields()) nl.emplace_back(name, tx::field_label(name, label));
    FieldGrid grid = field_grid(nl, 3, [this] { changed(); });
    fb.box->setLayout(grid.grid);
    fb.checks = grid.checks;
    auto* row = new QHBoxLayout;
    auto* lam = new QDoubleSpinBox;
    lam->setDecimals(2);
    lam->setMinimum(0.0);
    lam->setMaximum(10.0);
    lam->setSingleStep(0.05);
    lam->setValue(jobs::kLambdaThDefault);
    set_tip(lam,
            "λ_th of the T-web / V-web classes: an eigenvalue above it counts as collapsing.\n"
            "0.3 is the default of the scripts and of the programs themselves.",
            "A void has no eigenvalue above λ_th, a wall one, a filament two, a node three.");
    connect(lam, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    row->addWidget(new QLabel(QString::fromUtf8("T-web / V-web threshold λ_th")));
    row->addWidget(lam);
    row->addStretch(1);
    grid.grid->addLayout(row, int(tx::ps_fields().size() + 2) / 3, 0, 1, 3);
    fb.lambda = lam;
    for (const char* w : tx::kWebFields)
        connect(fb.checks[w], &QCheckBox::toggled, this, [fb](bool) { fb.sync_lambda(); });
    fb.sync_lambda();
    return fb;
}

void FieldsBox::sync_lambda() const {
    bool on = false;
    for (const char* w : texts::kWebFields) {
        auto it = checks.find(w);
        if (it != checks.end() && it->second->isChecked() && it->second->isEnabled()) on = true;
    }
    lambda->setEnabled(on);
}

Collapsible* JobTabs::more_group(const std::string& tab, QLineEdit* extra) {
    auto* g = new Collapsible(L("more"), tab + ".more", remember ? settings_ : nullptr,
                              [this, tab] { return more_summary(tab); });
    QFormLayout* f = g->form();
    RunTabWidgets& sh = shared_[tab];
    if (tab != "custom") {
        auto* prefix = new QLineEdit;
        prefix->setToolTip("The output files' name in each snapshot folder (PS-DTFE): one word");
        connect(prefix, &QLineEdit::editingFinished, this, [this] { changed(); });
        f->addRow("Output prefix", prefix);
        sh.prefix = prefix;
        auto* start_over = new QCheckBox("Start over: do not resume a killed run's checkpoint");
        set_tip(start_over,
                "Ticked, the run starts from the beginning and replaces the checkpoint of a killed run\n"
                "(LAMINA_RESUME=0, both run scripts).",
                "A partitioned run that was killed keeps a checkpoint of its finished partitions, and the next run of "
                "the same job continues from it. Starting over is needed when the settings changed since, as the "
                "program then refuses to resume.");
        connect(start_over, &QCheckBox::toggled, this, [this](bool) { changed(); });
        f->addRow("", start_over);
        sh.start_over = start_over;
    }
    auto* scratch = new QLineEdit;
    scratch->setPlaceholderText("none: grids in RAM");
    scratch->setToolTip("A LOCAL folder for the full-resolution grids (iCloud is refused): the same results, the grids "
                        "on disk");
    connect(scratch, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Scratch directory", dir_row(scratch, [this, scratch] { browse_scratch(scratch); }));
    auto* tess = new QLineEdit;
    tess->setPlaceholderText("none: triangulate every run");
    set_tip(tess,
            "Reuse the Delaunay tessellation of an identical earlier run (the tessellation cache):\n"
            "a LOCAL folder (iCloud is refused).",
            "The tessellation is the dominant fixed cost of a rerun with other fields, grids or sample points.");
    connect(tess, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Tessellation cache", dir_row(tess, [this, tess] { browse_dir(tess, "Tessellation cache folder"); }));
    if (extra) f->addRow("Extra options", extra);
    sh.scratch = scratch;
    sh.tess = tess;
    sh.more = g;
    return g;
}

// ================================================================ Grids tab
QWidget* JobTabs::build_grids_tab() {
    auto* col = new QVBoxLayout;
    col->addWidget(preset_group("grids"));
    auto* est = new QHBoxLayout;
    ps_radio_ = new QRadioButton("PS-DTFE (phase space)");
    dtfe_radio_ = new QRadioButton("Standard DTFE");
    auto* grp = new QButtonGroup(this);
    grp->addButton(ps_radio_);
    grp->addButton(dtfe_radio_);
    est->addWidget(ps_radio_);
    est->addWidget(dtfe_radio_);
    est->addStretch(1);
    QGroupBox* qg = quality_group("grids", L("estimator_quality"), "Estimator", est);
    std::vector<ChoiceRadios::Choice> oc;
    for (const char* o : jobs::kOutputs) oc.push_back({o, qs(tx::output_name(o)), qs(tx::output_tip(o))});
    output_pair_ = new ChoiceRadios(oc);
    output_pair_->on_changed.push_back([this] { changed(); });
    output_note_ = new FormNote;
    QFormLayout* qf = form_of(qg);
    int r = -1;
    for (int k = 0; k < qf->rowCount(); k++) {
        QLayoutItem* it = qf->itemAt(k, QFormLayout::LabelRole);
        if (it && it->widget() && qobject_cast<QLabel*>(it->widget()) &&
            qobject_cast<QLabel*>(it->widget())->text() == "Grid") {
            r = k;
            break;
        }
    }
    qf->insertRow(r + 1, "Output", output_pair_);
    qf->insertRow(r + 2, "", output_note_);
    grids_form_ = qf;
    col->addWidget(qg);
    connect(ps_radio_, &QRadioButton::toggled, this, [this](bool) { changed(); });

    FieldsBox fb = fields_group();
    shared_["grids"].fields = fb;
    fields_note_ = note();
    auto* gl = qobject_cast<QGridLayout*>(fb.box->layout());
    gl->addWidget(fields_note_, gl->rowCount(), 0, 1, 3);
    col->addWidget(fb.box);
    col->addWidget(ps_options_group("grids"));
    col->addWidget(stack_group());

    slice_group_ = new QGroupBox(L("slice"));
    auto* f = new QFormLayout(slice_group_);
    plane_combo_ = new QComboBox;
    connect(plane_combo_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Sample points", plane_combo_);
    vg_check_ = new QCheckBox(qs(tx::label("slice_vel_grad")));
    option_tip(vg_check_, "slice_vel_grad");
    connect(vg_check_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", vg_check_);
    col->addWidget(slice_group_);

    col->addWidget(more_group("grids"));
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

QGroupBox* JobTabs::stack_group() {
    auto* g = new QGroupBox("Stack fields");
    std::vector<std::pair<std::string, std::string>> nl;
    for (const auto& sf : jobs::kStackFields) nl.emplace_back(sf.name, sf.label);
    FieldGrid grid = field_grid(nl, 3, [this] { changed(); });
    stack_checks_ = grid.checks;
    std::vector<ChoiceRadios::Choice> mc;
    for (const auto& m : tx::stack_methods()) mc.push_back({m.key, qs(m.text), qs(m.tip)});
    stack_method_ = new ChoiceRadios(mc);
    stack_method_->on_changed.push_back([this] { changed(); });
    const int n = int(jobs::kStackFields.size());
    grid.grid->addWidget(stack_method_, (n + 2) / 3 + 1, 0, 1, 3);
    for (const auto& sf : jobs::kStackFields) {
        const int b = sf.bytes;
        stack_checks_[sf.name]->setToolTip(QString("%1 byte%2 per cell: %3 GiB at 4096³")
                                               .arg(b)
                                               .arg(b != 1 ? "s" : "")
                                               .arg(qs(jobs::g_text(b * 64))));
    }
    stack_cols_ = new QCheckBox("Column copy for fast x- and y-planes (as big as the stack again)");
    set_tip(stack_cols_, "After each stack, 'lamina columns' writes every field again in column order",
            "A plane across the slices reads one value of every row of every slice, the whole field file; the column "
            "copy makes it one contiguous read. Explore uses it for the x- and y-planes of a z-stack.");
    connect(stack_cols_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    grid.grid->addWidget(stack_cols_, (n + 2) / 3, 0, 1, 3);
    g->setLayout(grid.grid);
    stack_box_ = g;
    return g;
}

// ================================================================ Custom snapshot tab
QWidget* JobTabs::build_own_tab() {
    auto* col = new QVBoxLayout;
    auto* g = new QGroupBox("Snapshot");
    auto* f = new QFormLayout(g);
    o_file_ = new QLineEdit;
    o_file_->setPlaceholderText("choose a snapshot file");
    connect(o_file_, &QLineEdit::editingFinished, this, [this] { own_file_changed(); });
    f->addRow("File", dir_row(o_file_, [this] {
                  browse_file(o_file_, "Your snapshot file");
                  own_file_changed();
              }));
    o_type_ = new QComboBox;
    for (const auto& [t, text] : tx::input_types()) o_type_->addItem(qs(text), qlonglong(t));
    connect(o_type_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Format", o_type_);
    o_dim_ = new QComboBox;
    for (int d : {3, 2}) o_dim_->addItem(qs(tx::dim_text(d)), d);
    set_tip(o_dim_,
            "3D, or 2D for a snapshot in a plane (its coordinates have two columns).\n"
            "Set from the file when you choose one (HDF5 and text files say which).",
            "The 2D programs DTFE-2d and PS-DTFE-2d run a 2D snapshot, on the CPU, with every field (the 2D T-web "
            "classes: 0 void, 1 filament, 2 node).");
    connect(o_dim_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Dimensions", o_dim_);
    o_prec_ = new QComboBox;
    o_prec_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    o_prec_->setMinimumContentsLength(24);
    for (const char* key : {"single", "double"}) o_prec_->addItem(qs(tx::precision_text(key)), QString(key));
    set_tip(o_prec_,
            "Which pair of programs runs: single precision (the default), or the double-precision pair\n"
            "(float64 from the input read onward, about twice the memory). Setup builds the pair.",
            "The double-precision pair keeps every position, density and field in float64 from the input read "
            "onward and writes float64 grids.");
    connect(o_prec_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Precision", o_prec_);
    auto* un = new QHBoxLayout;
    o_unit_ = new QDoubleSpinBox;
    o_unit_->setDecimals(4);
    o_unit_->setMinimum(1e-6);
    o_unit_->setMaximum(1e9);
    o_unit_->setValue(1.0);
    o_unit_->setToolTip("How many of the file's length units make one Mpc: 1 when the coordinates are in Mpc, 1000 in "
                        "kpc (e.g. Gadget's usual kpc/h: 1000, and h then stays in the lengths)");
    connect(o_unit_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    un->addWidget(new QLabel("1 Mpc ="));
    un->addWidget(o_unit_);
    un->addWidget(new QLabel("file units"));
    for (const auto& [text, value] : std::vector<std::pair<const char*, double>>{{"Mpc", 1.0}, {"kpc", 1000.0}}) {
        auto* b = new QToolButton;
        b->setText(text);
        connect(b, &QToolButton::clicked, this, [this, v = value](bool) { o_unit_->setValue(v); });
        un->addWidget(b);
    }
    un->addStretch(1);
    f->addRow("Length unit", un);
    o_periodic_ = new QCheckBox(qs(tx::label("periodic")));
    option_tip(o_periodic_, "periodic", "DTFE");
    connect(o_periodic_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", o_periodic_);
    o_alpha_ = new QDoubleSpinBox;
    o_alpha_->setDecimals(1);
    o_alpha_->setMinimum(0.0);
    o_alpha_->setMaximum(50.0);
    o_alpha_->setSingleStep(0.5);
    o_alpha_->setValue(3.0);
    o_alpha_->setSuffix(" mean particle spacings");
    o_alpha_->setSpecialValueText("whole convex hull");
    option_tip(o_alpha_, "alpha_shape");
    connect(o_alpha_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    f->addRow("Alpha shape", o_alpha_);
    o_snap_form_ = f;
    o_box_ = new QLineEdit;
    o_box_->setPlaceholderText("from the file header (Gadget BoxSize)");
    o_box_->setToolTip("Optional: xlo xhi ylo yhi zlo zhi in the file's units (all >= 0)");
    connect(o_box_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Box", o_box_);
    o_init_pos_ = new ChoiceRadios(
        {{"perturbed", "perturbed initial conditions (masses from the particles)",
          "Each tetrahedron's mass from its particles' masses, as perturbed initial positions need"},
         {"lattice", "an unperturbed lattice", "Each tetrahedron's mass from its Lagrangian volume (the default)"}},
        true);
    o_init_pos_->setWhatsThis(qs(tx::tooltip("vertex_mass")));
    o_init_pos_->on_changed.push_back([this] { changed(); });
    f->addRow("Initial positions", o_init_pos_);
    col->addWidget(g);

    g = new QGroupBox("Estimator");
    f = new QFormLayout(g);
    auto* est = new QHBoxLayout;
    o_ps_ = new QRadioButton("PS-DTFE (phase space: streams, caustics)");
    o_dtfe_ = new QRadioButton("Standard DTFE");
    auto* grp = new QButtonGroup(this);
    grp->addButton(o_ps_);
    grp->addButton(o_dtfe_);
    connect(o_ps_, &QRadioButton::toggled, this, [this](bool) { changed(); });
    est->addWidget(o_ps_);
    est->addWidget(o_dtfe_);
    est->addStretch(1);
    f->addRow("", est);
    auto* lg = new QVBoxLayout;
    o_lag_file_ = new QRadioButton("Initial positions stored in the snapshot ('InitialCoordinates')");
    o_lag_sep_ = new QRadioButton("Initial positions in a separate snapshot (matched by particle ID):");
    auto* grp2 = new QButtonGroup(this);
    grp2->addButton(o_lag_file_);
    grp2->addButton(o_lag_sep_);
    connect(o_lag_file_, &QRadioButton::toggled, this, [this](bool) { changed(); });
    lg->addWidget(o_lag_file_);
    lg->addWidget(o_lag_sep_);
    o_lag_path_ = new QLineEdit;
    o_lag_path_->setPlaceholderText("the initial-conditions snapshot (Gadget HDF5)");
    connect(o_lag_path_, &QLineEdit::editingFinished, this, [this] { changed(); });
    lg->addLayout(dir_row(o_lag_path_, [this] { browse_file(o_lag_path_, "Initial conditions"); }));
    o_lag_box_ = new QWidget;
    o_lag_box_->setLayout(lg);
    f->addRow("Lagrangian", o_lag_box_);
    o_scalar_ = new QLineEdit;
    o_scalar_->setPlaceholderText("none (e.g. Potential)");
    option_tip(o_scalar_, "scalar");
    connect(o_scalar_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Per-particle value", o_scalar_);
    col->addWidget(g);

    col->addWidget(preset_group("custom"));
    col->addWidget(quality_group("custom", L("quality_grid")));
    auto* hr = new QHBoxLayout;
    o_halo_ = new QDoubleSpinBox;
    o_halo_->setDecimals(0);
    o_halo_->setMinimum(0.0);
    o_halo_->setMaximum(1e7);
    o_halo_->setSingleStep(100.0);
    o_halo_->setSpecialValueText("off");
    option_tip(o_halo_, "halo_release");
    connect(o_halo_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    hr->addWidget(o_halo_);
    hr->addStretch(1);
    col->addWidget(ps_options_group("custom", QString::fromUtf8("Halo release (ρ/ρ̄)"), hr));
    g = new QGroupBox("Points and window");
    f = new QFormLayout(g);
    o_points_ = new QLineEdit;
    o_points_->setPlaceholderText("none: the grid only");
    option_tip(o_points_, "sample_points");
    connect(o_points_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Sample points", dir_row(o_points_, [this] {
                  browse_file(o_points_, "Sample points file");
                  changed();
              }));
    o_pvg_ = new QCheckBox(qs(tx::label("slice_vel_grad")));
    option_tip(o_pvg_, "slice_vel_grad");
    connect(o_pvg_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", o_pvg_);
    o_pstream_ = new QCheckBox(qs(tx::label("per_stream")));
    option_tip(o_pstream_, "per_stream");
    o_pids_ = new QCheckBox(qs(tx::label("per_stream_ids")));
    option_tip(o_pids_, "per_stream_ids");
    for (QCheckBox* cb : {o_pstream_, o_pids_}) {
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        f->addRow("", cb);
    }
    o_window_ = new QLineEdit;
    o_window_->setPlaceholderText("none: the whole grid");
    option_tip(o_window_, "window", "PS-DTFE", "\n\nGive x0 x1 y0 y1 z0 z1 in Mpc (2D: four numbers).");
    connect(o_window_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Grid window (Mpc)", o_window_);
    o_points_box_ = g;
    col->addWidget(g);
    FieldsBox fb = fields_group();
    shared_["custom"].fields = fb;
    col->addWidget(fb.box);

    g = new QGroupBox("Output");
    f = new QFormLayout(g);
    o_outdir_ = new QLineEdit;
    connect(o_outdir_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Folder", dir_row(o_outdir_, [this] { browse_dir(o_outdir_, "Output folder"); }));
    o_name_ = new QLineEdit;
    o_name_->setPlaceholderText("the snapshot's file name");
    connect(o_name_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Name", o_name_);
    col->addWidget(g);
    o_extra_ = new QLineEdit;
    o_extra_->setPlaceholderText("for experts: the program's own options, as on a command line");
    set_tip(o_extra_,
            "For experts: any of the program's options the tab has no control for, typed as on a\n"
            "command line (see the program's help); they go after the tab's own.",
            "An option the tab sets already is reported, not passed twice.");
    connect(o_extra_, &QLineEdit::editingFinished, this, [this] { changed(); });
    col->addWidget(more_group("custom", o_extra_));
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// ================================================================ Pipeline tab
QWidget* JobTabs::build_pipeline_tab() {
    auto* col = new QVBoxLayout;
    auto* g = new QGroupBox("Simulations");
    auto* v = new QVBoxLayout(g);
    p_sims_ = new QListWidget;
    p_sims_->setMaximumHeight(100);
    connect(p_sims_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
    p_sims_->setDragDropMode(QAbstractItemView::InternalMove);
    p_sims_->setToolTip("Tick the simulations to run. They run from the top down: drag one to change the order");
    connect(p_sims_->model(), &QAbstractItemModel::rowsMoved, this, [this] { changed(); });
    v->addWidget(p_sims_);
    v->addWidget(note("Computes every snapshot whose slice is missing or out of date, or whose run log an older "
                      "version of the programs wrote."));
    col->addWidget(g);

    g = new QGroupBox("Image plane");
    g->setToolTip("A full-box slice, evaluated at every pixel (point evaluation)");
    auto* f = new QFormLayout(g);
    p_nu_ = new QComboBox;
    p_nu_->setEditable(true);
    p_nu_->addItems({"2048", "4096", "8192", "16384"});
    p_nu_->setValidator(new QIntValidator(16, 65536, this));
    connect(p_nu_, &QComboBox::currentTextChanged, this, [this](const QString&) { changed(); });
    f->addRow("Pixels across the box", p_nu_);
    auto* sub = new QHBoxLayout;
    p_super_ = new QSpinBox;
    p_super_->setMinimum(1);
    p_super_->setMaximum(8);
    set_tip(p_super_,
            "K: evaluate K×K sample points per pixel and average them (costs K² points):\n"
            "the pixel's mean, as the deposit grid reports it, without aliasing.",
            "The supersample option of 'lamina plane'. The map then estimates the pixel-AREA mean instead of a point "
            "sample: no aliasing where structure is finer than a pixel (halo cores, thin caustics).");
    connect(p_super_, &QSpinBox::valueChanged, this, [this](int) { changed(); });
    p_super_note_ = new QLabel;
    sub->addWidget(p_super_);
    sub->addWidget(p_super_note_);
    sub->addStretch(1);
    f->addRow("Sub-samples per pixel axis", sub);
    p_adaptive_ = new QCheckBox("Adaptive: the largest size that fits, per snapshot");
    p_adaptive_->setToolTip("Needs 'Check memory': it asks the binary what each snapshot needs at each size (halving "
                            "down to 1024²) and plans the pipeline accordingly.");
    connect(p_adaptive_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", p_adaptive_);
    p_axis_ = new QComboBox;
    p_axis_->addItems({"x", "y", "z"});
    connect(p_axis_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Normal axis", p_axis_);
    p_center_ = new QLineEdit;
    p_center_->setPlaceholderText("box centre");
    connect(p_center_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Position (Mpc)", p_center_);
    p_vg_ = new QCheckBox("Velocity gradient at each point");
    p_vg_->setToolTip("Also evaluate the velocity gradient at every sample point: the divergence, shear and vorticity "
                      "maps (PTS_VEL_GRAD)");
    connect(p_vg_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", p_vg_);
    auto* slab = new QHBoxLayout;
    p_planes_ = new QSpinBox;
    p_planes_->setMinimum(1);
    p_planes_->setMaximum(256);
    set_tip(p_planes_,
            "Sampling planes spread across a slab, which the figures' 'slab' projection averages.\n"
            "1 = one crisp cross-section; else at least " + std::to_string(jobs::kPlaneGhostingMin) +
                " for a smooth projection.",
            "The planes option of 'lamina plane'. One plane is a zero-thickness cross-section. A handful of planes "
            "ghosts every inclined structure (one displaced copy per plane).");
    connect(p_planes_, &QSpinBox::valueChanged, this, [this](int) { changed(); });
    p_thick_ = new QDoubleSpinBox;
    p_thick_->setDecimals(2);
    p_thick_->setMinimum(0.01);
    p_thick_->setMaximum(1000.0);
    p_thick_->setSingleStep(0.5);
    p_thick_->setSuffix(" Mpc");
    p_thick_->setToolTip("The slab's depth along the normal axis, over which the planes are spread (the thickness "
                         "option of 'lamina plane'; one plane has no thickness)");
    connect(p_thick_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    slab->addWidget(p_planes_);
    slab->addWidget(new QLabel("planes across"));
    slab->addWidget(p_thick_);
    slab->addStretch(1);
    f->addRow("Slab", slab);
    p_window_ = new QLineEdit;
    p_window_->setPlaceholderText("whole box: u0 u1 v0 v1");
    set_tip(p_window_,
            "Image only this part of the plane: horizontal u0..u1 and vertical v0..v1 in Mpc;\n"
            "blank = the whole box.",
            "The plane window of 'lamina plane' (PLANE_WINDOW). Pixels stay square, so the vertical pixel count "
            "follows the window's aspect.");
    connect(p_window_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Plane window (Mpc)", p_window_);
    col->addWidget(g);

    const QString tip_short = "run_ps_pipeline.sh hands these to run_ps_dtfe.sh exactly as a Grids job does.";
    g = quality_group("pipeline", L("quality_grid"));
    g->setToolTip(tip_short);
    col->addWidget(g);
    FieldsBox fb = fields_group();
    shared_["pipeline"].fields = fb;
    fb.box->setToolTip(tip_short);
    col->addWidget(fb.box);
    col->addWidget(ps_options_group("pipeline"));

    g = new QGroupBox("Run");
    v = new QVBoxLayout(g);
    p_force_ = new QCheckBox("Recompute every snapshot, up to date or not");
    p_plan_ = new QCheckBox("Plan only: show what would run");
    p_render_ = new QCheckBox("Then render the point-evaluated figures");
    p_force_->setToolTip("Ignore every freshness check: recompute even snapshots whose grids are newer than their inputs");
    p_plan_->setToolTip("Print what would run for each snapshot, and compute nothing");
    p_render_->setToolTip("plot_pointeval.py, on this pipeline's own image plane, with the options below");
    for (QCheckBox* cb : {p_force_, p_plan_, p_render_}) {
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        v->addWidget(cb);
    }
    p_render_box_ = new QWidget;
    auto* rf = new QFormLayout(p_render_box_);
    rf->setContentsMargins(kIndent, 0, 0, 0);
    std::string all;
    for (const char* pf : jobs::kPointevalFields) all += (all.empty() ? "" : ", ") + std::string(pf);
    p_rfields_ = new QLineEdit;
    p_rfields_->setPlaceholderText(qs("all the run wrote: " + all));
    p_rfields_->setToolTip("A subset of the point-evaluated fields, separated by spaces (the maps option of "
                           "plot_pointeval.py); blank = every field the run wrote");
    connect(p_rfields_, &QLineEdit::editingFinished, this, [this] { changed(); });
    rf->addRow("Fields", p_rfields_);
    p_froot_ = new QLineEdit;
    p_froot_->setPlaceholderText(qs("default: " + jobs::figures_root()));
    p_froot_->setToolTip("Where the rendered figures go");
    connect(p_froot_, &QLineEdit::editingFinished, this, [this] { changed(); });
    rf->addRow("Figures folder", dir_row(p_froot_, [this] {
                   browse_dir(p_froot_, "Figures folder");
                   changed();
               }));
    p_rproject_ = new QComboBox;
    p_rproject_->addItem("the central plane: a zero-thickness cross-section", "plane");
    p_rproject_->addItem("slab: the mean over every plane of the slab", "slab");
    p_rproject_->setToolTip("The projection option of plot_pointeval.py; 'slab' needs several planes across the slab "
                            "(above)");
    connect(p_rproject_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    rf->addRow("Projection", p_rproject_);
    p_rsmooth_ = new QDoubleSpinBox;
    p_rsmooth_->setDecimals(1);
    p_rsmooth_->setMinimum(0.0);
    p_rsmooth_->setMaximum(1000.0);
    p_rsmooth_->setSingleStep(0.5);
    connect(p_rsmooth_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    p_rsmooth_->setSuffix(" px");
    set_tip(p_rsmooth_,
            "Gaussian smoothing of every map in output pixels (plot_pointeval.py's smooth); 0 = none.\n"
            "It also suppresses the smoothed gradient companions below.");
    rf->addRow("Smoothing", p_rsmooth_);
    p_rsmoothd_ = new QDoubleSpinBox;
    p_rsmoothd_->setDecimals(1);
    p_rsmoothd_->setMinimum(0.0);
    p_rsmoothd_->setMaximum(1000.0);
    p_rsmoothd_->setSingleStep(1.0);
    p_rsmoothd_->setSuffix(" px");
    set_tip(p_rsmoothd_,
            "Each gradient map also gets a Gaussian-smoothed companion figure at this width;\n0 = none.",
            "The gradient maps (divergence, shear, vorticity, density gradient) are piecewise constant per tetrahedron "
            "and look faceted. The smooth-derivatives option of plot_pointeval.py.");
    connect(p_rsmoothd_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    rf->addRow("Gradient maps also smoothed at", p_rsmoothd_);
    p_rfixed_ = new QCheckBox("Fixed density range of the grid maps (0.1 .. 1e4)");
    p_rfixed_->setToolTip("The fixed-range option of plot_pointeval.py: comparable side by side with the grid maps; the "
                          "faintest regions of a map clip to its darkest colour");
    p_rforce_ = new QCheckBox("Re-render figures newer than their data");
    p_rforce_->setToolTip("The force option of plot_pointeval.py");
    for (QCheckBox* cb : {p_rfixed_, p_rforce_}) {
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        rf->addRow(cb);
    }
    v->addWidget(p_render_box_);
    col->addWidget(g);
    col->addWidget(more_group("pipeline"));
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// ================================================================ Plots tab
QWidget* JobTabs::build_plots_tab() {
    auto* col = new QVBoxLayout;
    auto* g = new QGroupBox("Figure sets");
    auto* v = new QVBoxLayout(g);
    fig_list_ = new QListWidget;
    fig_list_->setMaximumHeight(200);
    const auto& table = jobs::figure_table();
    for (const auto& fs : table.sets) {
        auto* it = new QListWidgetItem(qs(fs.title));
        it->setData(Qt::UserRole, qs(fs.key));
        it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
        it->setCheckState(Qt::Unchecked);
        fig_list_->addItem(it);
    }
    connect(fig_list_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
    v->addWidget(fig_list_);
    fig_stack_ = new QStackedWidget;
    for (const auto& fs : table.sets) fig_stack_->addWidget(figure_page(fs));
    connect(fig_list_, &QListWidget::currentRowChanged, fig_stack_, &QStackedWidget::setCurrentIndex);
    v->addWidget(fig_stack_);
    col->addWidget(g);

    g = new QGroupBox("Grids to plot");
    auto* f = new QFormLayout(g);
    pl_method_ = new QComboBox;
    for (const auto& [key, label] : std::vector<std::pair<const char*, const char*>>{
             {"auto", "Auto: PS-DTFE where present, else DTFE"}, {"ps", "PS-DTFE"}, {"dtfe", "Standard DTFE"}})
        pl_method_->addItem(label, QString(key));
    connect(pl_method_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Estimator", pl_method_);
    pl_prefix_ = new QLineEdit;
    pl_prefix_->setPlaceholderText("default (ps_output)");
    connect(pl_prefix_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Grid prefix", pl_prefix_);
    pl_smooth_ = new QDoubleSpinBox;
    pl_smooth_->setDecimals(1);
    pl_smooth_->setMinimum(0.0);
    pl_smooth_->setMaximum(50.0);
    pl_smooth_->setSingleStep(0.5);
    connect(pl_smooth_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    pl_smooth_->setSuffix(" cells");
    f->addRow("Smoothing", pl_smooth_);
    pl_froot_ = new QLineEdit;
    pl_froot_->setPlaceholderText(qs("default: " + jobs::figures_root()));
    pl_froot_->setToolTip(qs("Where the point-evaluated maps go (the other figure sets write under\n" +
                             jobs::figures_root() + ")"));
    connect(pl_froot_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Figures folder", dir_row(pl_froot_, [this] {
                  browse_dir(pl_froot_, "Figures folder");
                  changed();
              }));
    col->addWidget(g);
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

QWidget* JobTabs::figure_page(const jobs::FigureSet& fs) {
    auto* page = new QWidget;
    auto* f = new QFormLayout(page);
    f->setContentsMargins(kGroupMargin, kGroupMargin, kGroupMargin, kGroupMargin);
    auto* about = new QLabel(qs(fs.about));
    about->setWordWrap(true);
    about->setToolTip(qs((jobs::is_lamina(fs) ? "" : "python/") + fs.script + ", " + tx::per_text(fs.per) + "\n→  " +
                         jobs::detail::join(jobs::figures_root(), fs.output)));
    f->addRow(about);
    std::vector<std::pair<std::string, QHBoxLayout*>> rows;
    for (const auto& o : fs.opts) {
        QWidget* w;
        if (o.kind == "bool") {
            auto* cb = new QCheckBox(qs(o.label));
            connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
            w = cb;
        } else if (o.kind == "int") {
            auto* sb = new QSpinBox;
            sb->setMinimum(0);
            sb->setMaximum(1000000);
            connect(sb, &QSpinBox::valueChanged, this, [this](int) { changed(); });
            w = sb;
        } else if (o.kind == "float") {
            const double lo = o.limits.size() == 3 ? o.limits[0] : 0.0, hi = o.limits.size() == 3 ? o.limits[1] : 1000.0;
            const int dec = o.limits.size() == 3 ? int(o.limits[2]) : 2;
            auto* sb = new QDoubleSpinBox;
            sb->setDecimals(dec);
            sb->setSingleStep(0.5);
            sb->setRange(lo, hi);
            connect(sb, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
            w = sb;
        } else if (o.kind == "choice") {
            auto* c = new QComboBox;
            for (const auto& ch : o.choices) c->addItem(qs(ch));
            connect(c, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
            w = c;
        } else if (o.kind == "plane") {
            auto* c = new QComboBox;
            connect(c, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
            w = c;
        } else if (o.kind == "multi") {
            auto* lw = new QListWidget;
            for (const auto& ch : o.choices) {
                auto* it = new QListWidgetItem(qs(ch));
                it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
                it->setCheckState(Qt::Unchecked);
                lw->addItem(it);
            }
            lw->setMaximumHeight(std::min<int>(int(o.choices.size()), 8) * 20 + 8);
            connect(lw, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
            checkable(lw);
            w = lw;
        } else {
            auto* e = new QLineEdit;
            e->setPlaceholderText(qs(o.help));
            connect(e, &QLineEdit::editingFinished, this, [this] { changed(); });
            w = e;
        }
        if (!o.help.empty()) tip_auto(w, o.help);
        opt_widgets_.push_back({fs.key, o, w});
        if (o.row.empty()) {
            if (o.kind == "bool") f->addRow(w);
            else f->addRow(qs(o.label), w);
            continue;
        }
        QHBoxLayout* line = nullptr;
        for (auto& [title, l] : rows)
            if (title == o.row) line = l;
        if (!line) {
            line = new QHBoxLayout;
            flush(line);
            rows.emplace_back(o.row, line);
            f->addRow(new QLabel(qs(o.row)), line);
        }
        if (o.kind != "bool") {
            auto* lab = new QLabel(qs(o.label));
            tip_auto(lab, o.help);
            line->addWidget(lab);
        }
        if (o.kind == "text") {
            auto* e = qobject_cast<QLineEdit*>(w);
            e->setPlaceholderText("");
            e->setMaximumWidth(90);
        }
        line->addWidget(w, o.kind == "text" ? 1 : 0);
    }
    for (auto& [title, l] : rows) l->addStretch(1);
    return page;
}

}  // namespace lamina::app
