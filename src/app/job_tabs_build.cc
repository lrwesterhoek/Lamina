// The job tabs' widgets (job_tabs.h): the data panel and the tabs' pages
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

#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/jobs/launcher_text.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/grids/tng_columns.h"
#include "app_style.h"
#include "job_tabs.h"
#include "mean_field_extras.h"
#include "new_methods_ui.h"
#include "quijote_dialog.h"
#include "setup_dialog.h"
#include "twin_dialog.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace tx = texts;

namespace {
QString L(const char* key) { return qs(tx::ui(key)); }
constexpr const char* kVelGradText = "Velocity gradient (for divergence, shear and vorticity)";

// two decimals, or up to four where the value has them
class ThicknessBox : public QDoubleSpinBox {
public:
    QString textFromValue(double v) const override {
        QString t = QDoubleSpinBox::textFromValue(v);
        for (int k = 2; k < decimals() && t.endsWith('0'); k++) t.chop(1);
        return t;
    }
};
}  // namespace

// ================================================================ shared data panel
QWidget* JobTabs::build_data_panel() {
    auto* g = new QGroupBox;
    auto* f = new FormLayout(g);
    data_form_ = f;
    // the Grids tab's input: a simulation of the data folder (the GRIDS page) or a file of one's own (OWN)
    source_ = new ChoiceRadios({{"tng", "Simulation", ""}, {"file", "Own file", ""}});
    f->addRow("Input", source_);
    root_name_ = new ElidedLabel("", Qt::ElideMiddle, false);
    auto* settings = new QPushButton(L("setup"));
    settings->setObjectName("settings");
    connect(settings, &QPushButton::clicked, this, [this] { settings_at(SetupDialog::FOLDERS, "data_folder"); });
    auto* root = beside();
    root->addWidget(root_name_, 1);
    root->addWidget(settings);
    f->addRow("Data folder", root);
    root_row_ = root;
    sim_combo_ = new QComboBox;
    sim_combo_->setObjectName("simulation");
    connect(sim_combo_, &QComboBox::currentTextChanged, this, [this](const QString& name) {
        if (!loading_) choose_sim(ss(name));
    });
    f->addRow("Simulation", sim_combo_);
    d_sim_ = new QComboBox;
    d_sim_->setEditable(true);
    d_sim_->lineEdit()->setObjectName("data_simulation");
    d_sim_->setInsertPolicy(QComboBox::NoInsert);
    connect(d_sim_, &QComboBox::activated, this, [this](int) { choose_sim(ss(d_sim_->currentText().trimmed())); });
    connect(d_sim_->lineEdit(), &QLineEdit::editingFinished, this, [this] { choose_sim(ss(d_sim_->currentText().trimmed())); });
    f->addRow("Simulation", d_sim_);
    d_target_ = note();
    f->addRow("", d_target_);
    snap_list_ = new QListWidget;
    snap_list_->setObjectName("snapshots");
    snap_list_->setFixedHeight(150);              // (fill_snaps fits it to its rows)
    connect(snap_list_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
    f->addRow("Snapshots", snap_list_);
    all_btn_ = new QPushButton(L("select_all"));
    none_btn_ = new QPushButton(L("select_none"));
    mark_btn_ = new QPushButton;
    mark_btn_->setObjectName("mark");
    connect(all_btn_, &QPushButton::clicked, this, [this] { select_snaps("all"); });
    connect(none_btn_, &QPushButton::clicked, this, [this] { select_snaps("none"); });
    connect(mark_btn_, &QPushButton::clicked, this, [this] { select_snaps("mark"); });
    WrapRow* row = wrap_row({all_btn_, none_btn_, mark_btn_});
    f->addRow("", row);
    snap_buttons_ = row;
    o_file_ = new QLineEdit;
    o_file_->setObjectName("own_file");
    o_file_->setPlaceholderText("Choose a snapshot file");
    connect(o_file_, &QLineEdit::editingFinished, this, [this] { own_file_changed(); });
    file_row_ = dir_row(o_file_, [this] {
        browse_file(o_file_, "Snapshot file");
        own_file_changed();
    });
    f->addRow("File", file_row_);
    // a file that is a snapshot of a simulation in the data folder: said, with the way to the simulation's own page
    own_tng_ = new QWidget;
    auto* tl = new WrapRow(own_tng_);
    own_tng_note_ = note();
    own_tng_note_->setWordWrap(true);
    auto* use = new QPushButton("Use the simulation");
    use->setObjectName("use_simulation");
    connect(use, &QPushButton::clicked, this, [this] { run_as_tng(); });
    tl->addWidget(own_tng_note_, 1);
    tl->join();
    tl->addWidget(use);
    f->addRow("", own_tng_);
    return g;
}

// ================================================================ Data tab
QWidget* JobTabs::build_data_tab() {
    auto* col = boxes();
    auto* g = new QGroupBox("Snapshots");
    auto* v = new QVBoxLayout(g);
    d_table_ = new QTableWidget(0, 4);
    d_table_->setHorizontalHeaderLabels({"Snapshot", "z", "Particles", "Group catalogue"});
    line_up_right(d_table_, {1});
    d_table_->verticalHeader()->setVisible(false);
    d_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    d_table_->setSelectionMode(QAbstractItemView::NoSelection);
    QHeaderView* head = d_table_->horizontalHeader();
    head->setSectionResizeMode(QHeaderView::Stretch);
    for (int c : {0, 1}) head->setSectionResizeMode(c, QHeaderView::ResizeToContents);
    d_table_->setMinimumHeight(230);              // (fill_data_table fits it to its rows)
    d_table_->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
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
    d_other_->setObjectName("add_snapshots");
    d_other_->setPlaceholderText("Add, e.g. 59 72");
    connect(d_other_, &QLineEdit::editingFinished, this, [this] { add_data_snapshots(); });
    v->addLayout(wrap_row(buttons, d_other_));
    col->addWidget(g);

    g = new QGroupBox("Get");
    auto* items = new QGridLayout(g);
    items->setColumnStretch(0, 1);
    const auto item = [this, items](const char* name, const char* text) {
        auto* tick = new WrapCheck(text);
        tick->setObjectName(name);
        connect(tick, &QCheckBox::toggled, this, [this](bool) { changed(); });
        QLabel* state = note();
        state->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        const int row = items->rowCount();
        items->addWidget(tick, row, 0);
        items->addWidget(state, row, 1);
        return std::pair<QCheckBox*, QLabel*>(tick, state);
    };
    std::tie(d_snap_, d_snap_state_) = item("get_particles", "Particles");
    std::tie(d_fields_, d_fields_state_) = item("get_tng_fields", "TNG's own fields");
    d_fields_->setToolTip("TNG's potential, velocity dispersion and gas, for grids beside an output's own");
    std::tie(d_gc_, d_gc_state_) = item("get_groupcats", "Group catalogues");
    std::tie(d_tree_, d_tree_state_) = item("get_trees", "Merger trees (whole simulation)");
    std::tie(d_ics_, d_ics_state_) = item("get_ics", "Initial conditions (whole simulation)");
    connect(d_ics_, &QCheckBox::toggled, this, [this](bool on) { ics_ticked(on); });
    d_delete_ = new WrapCheck("Delete the chunks after the merge");
    d_delete_->setToolTip("The merged files keep no gas, stars or double-precision positions");
    connect(d_delete_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    items->addWidget(d_delete_, items->rowCount(), 0, 1, 2);
    col->addWidget(g);

    g = new QGroupBox("Other simulations");
    v = new QVBoxLayout(g);
    auto* quijote = new QPushButton(qs(kQuijoteText));
    connect(quijote, &QPushButton::clicked, this, [this](bool) {
        if (run_quijote) run_quijote();
    });
    auto* fresh = new QPushButton(qs(kNewSimText));
    connect(fresh, &QPushButton::clicked, this, [this](bool) {
        if (run_twin) run_twin();
    });
    auto* zoom = new QPushButton("Zoom in on a cluster…");
    connect(zoom, &QPushButton::clicked, this, [this](bool) {
        if (run_zoom) run_zoom();
    });
    fresh->setObjectName("new_simulation"), zoom->setObjectName("zoom_simulation"), quijote->setObjectName("quijote_box");
    v->addLayout(wrap_row({fresh, zoom, quijote}));
    col->addWidget(g);
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// ================================================================ presets
QGroupBox* JobTabs::preset_group(const std::string& target) {
    auto* g = new QGroupBox(L("preset"));
    auto* v = new QVBoxLayout(g);
    auto* row = beside();
    auto* combo = new QComboBox;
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
    pair->setObjectName(qs(tab + "_quality"));
    pair->on_changed.push_back([this] { changed(); });
    GridRow gr = grid_row(this, [this] { changed(); });
    auto* mode = new QComboBox;
    for (const auto& m : tx::run_modes()) {
        mode->addItem(qs(m.text), qs(m.key));
        mode->setItemData(mode->count() - 1, qs(m.tip), Qt::ToolTipRole);
    }
    connect(mode, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    gr.size->setObjectName(qs(tab + "_grid"));
    sh.prefix = new QLineEdit;                                 // (its row: each page's own)
    sh.prefix->setObjectName(qs(tab + "_prefix"));
    connect(sh.prefix, &QLineEdit::editingFinished, this, [this] { changed(); });
    form->addRow(L("quality"), pair);
    form->addRow("Grid", gr.row);
    form->addRow("Machine use", mode);
    sh.quality = pair;
    sh.grid_row = gr.row;
    sh.quality_form = form;
    sh.grid = gr.size;
    sh.grid_cells = gr.label;
    sh.run_mode = mode;
    return g;
}

QGroupBox* JobTabs::ps_options_group(const std::string& tab, const QString& label, QLayout* row) {
    auto* g = new QGroupBox(L("ps_options"));
    auto* f = new FormLayout(g);
    RunTabWidgets& sh = shared_[tab];
    sh.caustics = new ChoiceRadios({{"none", "none", ""},
                                    {"folds", "folds", "Marks folds and how many axes collapsed"},
                                    {"cusps", "cusps and swallowtails too (slower)", ""}});
    sh.caustics->setObjectName(qs(tab + "_caustics"));
    sh.caustics->on_changed.push_back([this] { changed(); });
    f->addRow("Caustics", sh.caustics);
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
    return fb;
}

Collapsible* JobTabs::more_group(const std::string& tab, QLineEdit* extra) {
    auto* g = new Collapsible(L("more"), tab + ".more", remember ? settings_ : nullptr,
                              [this, tab] { return more_summary(tab); });
    QFormLayout* f = g->form();
    RunTabWidgets& sh = shared_[tab];
    const auto tick = [this](const QString& text, const QString& tip = QString()) {
        auto* cb = new WrapCheck(text);
        cb->setToolTip(tip);
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        return cb;
    };
    sh.start_over = tick("Make everything again");             // (its tip: sync_more)
    sh.start_over->setObjectName(qs(tab + "_again"));
    f->addRow("", sh.start_over);
    sh.keep_tess = tick("Keep a tessellation for zooms");
    f->addRow("", sh.keep_tess);
    sh.brick_grids = tick("Keep fast-read copies for Explore");          // (sync_sizes writes the two ticks' sizes and tips)
    f->addRow("", sh.brick_grids);
    const auto two_across = [](QWidget* box, auto& ticks, const std::string& option, QCheckBox* cb) {     // (three would widen the whole panel)
        auto* grid = static_cast<QGridLayout*>(box->layout());
        if (!grid) {
            grid = new QGridLayout(box);
            grid->setContentsMargins(0, 0, 0, 0);
            for (int half : {0, 1}) grid->setColumnStretch(half, 1), grid->setColumnMinimumWidth(half, 1);
        }
        grid->addWidget(cb, int(ticks.size()) / 2, int(ticks.size()) % 2);
        ticks.emplace_back(option, cb);
    };
    sh.extra_box = new QWidget;
    for (const auto& x : kMeanFieldExtras) two_across(sh.extra_box, sh.mf_extra, x.option, tick(qs(extra_label(x.option)), QString::fromUtf8(x.tip)));
    f->addRow("Extra mean-field grids", sh.extra_box);
    if (tab == "grids") {
        sh.tng_box = new QWidget;
        for (const auto& x : tng_fields()) two_across(sh.tng_box, sh.tng, x.name, tick(qs(tx::tng_label(x.name))));
        f->addRow("TNG's own fields", sh.tng_box);
    }
    // (what the presets of Explore and the 3D view read besides the grids: preset_needs.h)
    sh.tables_box = new QWidget;
    for (const auto& x : explore::needs::tables()) {
        QCheckBox* cb = tick(QString::fromUtf8(x.label));
        cb->setObjectName(qs(tab + "_table_" + x.name));
        two_across(sh.tables_box, sh.tables, x.name, cb);
    }
    f->addRow("For Explore's presets", sh.tables_box);
    sh.twins_box = new QWidget;
    for (const auto& x : kStreamTwins) two_across(sh.twins_box, sh.twins, x.option, tick(qs(base_label(x.option)), QString::fromUtf8(x.tip)));
    f->addRow("Stream-averaged derivatives", sh.twins_box);
    sh.rho_box = new QWidget;
    for (const auto& x : kDensityWeighted) two_across(sh.rho_box, sh.rho, x.option, tick(qs(base_label(x.option)), QString::fromUtf8(x.tip)));
    f->addRow("Density-weighted", sh.rho_box);
    sh.precision = new QComboBox;
    sh.precision->addItem("Single", QString("single"));
    sh.precision->addItem("Double", QString("double"));       // (or not built: sync_more)
    connect(sh.precision, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow(qs(jobs::advanced_row("precision")), sh.precision);
    struct Number {
        const char *key, *tip;
        int most;
    };
    int wide = 0;
    for (const Number& n : {Number{"mem_budget_gb", "", 4096},
                            Number{"partition", "More partitions: less memory, more time", 8},
                            Number{"max_concurrent", "Fewer at once: less memory, more time", 16}, Number{"nsub", "", 6}}) {
        auto* row = new AutoRow(1, n.most);
        set_tip(row, n.tip);
        row->on_changed.push_back([this] { changed(); });
        f->addRow(qs(jobs::advanced_row(n.key)), row);
        if (QWidget* label = f->labelForField(row)) set_tip(label, n.tip);
        wide = std::max(wide, row->control()->sizeHint().width());
        sh.machine.emplace_back(n.key, row);
    }
    auto* sites = new AutoRow;
    sites->set_choices(jobs::advanced_choices(spec, "smooth_sites"));
    const char* more_sites = "More: a finer sheet, more memory";
    set_tip(sites, more_sites);
    sites->on_changed.push_back([this] { changed(); });
    f->addRow(qs(jobs::advanced_row("smooth_sites")), sites);
    if (QWidget* label = f->labelForField(sites)) set_tip(label, more_sites);
    sh.machine.emplace_back("smooth_sites", sites);
    for (auto& [key, row] : sh.machine) row->control()->setMinimumWidth(wide);    // one column: the grey notes line up
    if (extra) f->addRow("Extra options", extra);
    sh.more = g;
    return g;
}

// ================================================================ Grids tab
QWidget* JobTabs::build_grids_tab() {
    auto* col = boxes();
    col->addWidget(preset_group("grids"));
    auto* est = new WrapRow;
    ps_radio_ = new WrapRadio("PS-DTFE (phase space)");
    dtfe_radio_ = new WrapRadio("Standard DTFE");
    auto* grp = new QButtonGroup(this);
    grp->addButton(ps_radio_);
    grp->addButton(dtfe_radio_);
    est->addWidget(ps_radio_);
    est->addWidget(dtfe_radio_);
    QGroupBox* qg = quality_group("grids", L("estimator_quality"), "Estimator", est);
    std::vector<ChoiceRadios::Choice> oc;
    for (const auto& o : tx::outputs()) oc.push_back({o.key, qs(o.text), qs(o.tip)});
    output_pair_ = new ChoiceRadios(oc);
    output_pair_->setObjectName("output");
    output_pair_->on_changed.push_back([this] { changed(); });
    std::vector<ChoiceRadios::Choice> mc;
    for (const auto& m : tx::stack_methods()) mc.push_back({m.key, qs(m.text), qs(m.tip)});
    stack_method_ = new ChoiceRadios(mc);
    stack_method_->setObjectName("stack_method");
    stack_method_->on_changed.push_back([this] { changed(); });
    RunTabWidgets& sh = shared_["grids"];
    int r = -1;
    sh.quality_form->getWidgetPosition(sh.quality, &r, nullptr);
    sh.quality_form->insertRow(r, "Output", output_pair_);
    sh.quality_form->insertRow(r + 1, "Output prefix", sh.prefix);
    sh.quality_form->insertRow(r + 3, L("quality"), stack_method_);      // (a slice stack's, in the place of the other)
    col->addWidget(qg);
    connect(ps_radio_, &QRadioButton::toggled, this, [this](bool) { changed(); });

    FieldsBox fb = fields_group();
    shared_["grids"].fields = fb;
    col->addWidget(fb.box);
    col->addWidget(ps_options_group("grids"));
    col->addWidget(stack_group());

    slice_group_ = slice_group();
    col->addWidget(slice_group_);
    more_sims_group_ = more_sims_group();
    col->addWidget(more_sims_group_);
    col->addWidget(more_group("grids"));
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// The hi-res slice whose points a run samples too: one of the simulation's, or a new one with the rows under it
QGroupBox* JobTabs::slice_group() {
    auto* g = new QGroupBox(L("slice"));
    auto* f = new FormLayout(g);
    plane_combo_ = new QComboBox;
    plane_combo_->setObjectName("slice");
    connect(plane_combo_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    from_explore_ = new QPushButton("From Explore");
    from_explore_->setObjectName("from_explore");
    connect(from_explore_, &QPushButton::clicked, this, [this] { from_explore(); });
    auto* which = new WrapRow;
    which->addWidget(plane_combo_, 1);
    which->addWidget(from_explore_);
    f->addRow("Slice", which);
    p_nu_ = new QComboBox;
    p_nu_->setEditable(true);
    p_nu_->addItems({"2048", "4096", "8192", "16384"});
    p_nu_->setValidator(new QIntValidator(16, 65536, this));
    connect(p_nu_, &QComboBox::currentTextChanged, this, [this](const QString&) { changed(); });
    p_adaptive_ = new WrapCheck("Largest size that fits");
    p_adaptive_->setToolTip("Per snapshot");
    connect(p_adaptive_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    auto* pixels = new WrapRow;
    pixels->addWidget(p_nu_);
    pixels->addWidget(p_adaptive_);
    f->addRow("Pixels per side", pixels);
    auto* sub = new WrapRow;
    p_super_ = new QSpinBox;
    p_super_->setMinimum(1);
    p_super_->setMaximum(8);
    connect(p_super_, &QSpinBox::valueChanged, this, [this](int) { changed(); });
    p_super_note_ = new QLabel;
    sub->addWidget(p_super_);
    sub->addWidget(p_super_note_);
    f->addRow("Sub-samples per axis", sub);
    p_axis_ = new QComboBox;
    for (const char* a : {"x", "y", "z"}) p_axis_->addItem(a, a);
    p_axis_->setObjectName("normal_axis");
    connect(p_axis_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Normal axis", p_axis_);
    p_center_ = new QLineEdit;
    p_center_->setPlaceholderText("box centre");
    connect(p_center_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Position (Mpc)", p_center_);
    auto* slab = new WrapRow;
    p_planes_ = new QSpinBox;
    p_planes_->setMinimum(1);
    p_planes_->setMaximum(256);
    p_planes_->setToolTip(qs("1: a cross-section; a smooth projection needs " + std::to_string(jobs::kPlaneGhostingMin) +
                             " or more"));
    connect(p_planes_, &QSpinBox::valueChanged, this, [this](int) { changed(); });
    p_thick_ = new ThicknessBox;
    p_thick_->setDecimals(4);
    p_thick_->setMinimum(0.01);
    p_thick_->setMaximum(1000.0);
    p_thick_->setSingleStep(0.5);
    p_thick_->setSuffix(" Mpc");
    connect(p_thick_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    slab->addWidget(p_planes_);
    slab->addWidget(new QLabel("planes across"));
    slab->join();
    slab->addWidget(p_thick_);
    f->addRow("Slab", slab);
    p_window_ = new QLineEdit;
    connect(p_window_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Plane window (Mpc)", p_window_);
    vg_check_ = new WrapCheck(kVelGradText);
    connect(vg_check_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", vg_check_);
    p_render_ = new WrapCheck("Then draw the maps");
    const jobs::FigureSet* maps = jobs::figure_table().find(kSliceMaps);
    if (maps) p_render_->setToolTip(qs("As '" + maps->title + "' is set on the Plots tab"));
    connect(p_render_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    map_options_ = new QPushButton("Map options…");
    map_options_->setObjectName("map_options");
    connect(map_options_, &QPushButton::clicked, this, [this] {
        show_figure_set(kSliceMaps);
        set_current_tab(PLOTS);
    });
    auto* maps_row = new WrapRow;
    maps_row->addWidget(p_render_);
    maps_row->addWidget(map_options_);
    f->addRow("", maps_row);
    return g;
}

QGroupBox* JobTabs::more_sims_group() {
    auto* g = new QGroupBox("More simulations");
    auto* v = new QVBoxLayout(g);
    p_sims_ = new QListWidget;
    p_sims_->setObjectName("more_simulations");
    p_sims_->setFixedHeight(60);                  // (fill_more_sims fits it to its rows)
    connect(p_sims_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { changed(); });
    p_sims_->setDragDropMode(QAbstractItemView::InternalMove);
    p_sims_->setToolTip("Run from the top down; drag to reorder");
    connect(p_sims_->model(), &QAbstractItemModel::rowsMoved, this, [this] { changed(); });
    v->addWidget(p_sims_);
    p_run_ = new ChoiceRadios({{"ticked", "the ticked snapshots", ""},
                               {"own", "each one's own missing snapshots", "Also those that are out of date"}},
                              true);
    p_run_->setObjectName("which_snapshots");
    p_run_->on_changed.push_back([this] { changed(); });
    p_run_form_ = new FormLayout;
    p_run_form_->addRow("Run", p_run_);
    v->addLayout(p_run_form_);
    return g;
}

QGroupBox* JobTabs::stack_group() {
    auto* g = new QGroupBox("Stack fields");
    std::vector<std::pair<std::string, std::string>> nl;
    for (const auto& sf : jobs::kStackFields) nl.emplace_back(sf.name, sf.label);
    FieldGrid grid = field_grid(nl, 3, [this] { changed(); });
    stack_checks_ = grid.checks;
    const int n = int(jobs::kStackFields.size());
    stack_cols_ = new WrapCheck("Column copy for fast x- and y-planes (doubles the size)");
    connect(stack_cols_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    grid.grid->addWidget(stack_cols_, (n + 2) / 3, 0, 1, 3);
    g->setLayout(grid.grid);
    stack_box_ = g;
    return g;
}

// ================================================================ the Grids tab on a file of one's own (page OWN)
// The file itself is chosen in the data panel (its File row); this page holds what the file needs said about it
// (format, units, box, initial positions) and then the groups of the Grids page in the same order.
QWidget* JobTabs::build_own_tab() {
    auto* col = boxes();
    col->addWidget(preset_group("custom"));
    auto* g = new QGroupBox("Snapshot");
    auto* f = new FormLayout(g);
    o_type_ = new QComboBox;
    for (const auto& [t, text] : tx::input_types()) o_type_->addItem(qs(text), qlonglong(t));
    connect(o_type_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Format", o_type_);
    o_dim_ = new QComboBox;
    for (int d : {3, 2}) o_dim_->addItem(QString::number(d) + "D", d);
    connect(o_dim_, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
    f->addRow("Dimensions", o_dim_);
    auto* un = new WrapRow;
    o_unit_ = new QDoubleSpinBox;
    o_unit_->setDecimals(4);
    o_unit_->setMinimum(1e-6);
    o_unit_->setMaximum(1e9);
    o_unit_->setValue(1.0);
    o_unit_->setToolTip("A file in kpc/h gives lengths in Mpc/h");
    connect(o_unit_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    un->addWidget(new QLabel("1 Mpc ="));
    un->join();
    un->addWidget(o_unit_);
    un->join();
    un->addWidget(new QLabel("file units"));
    for (const auto& [text, value] : std::vector<std::pair<const char*, double>>{{"Mpc", 1.0}, {"kpc", 1000.0}}) {
        auto* b = new QToolButton;
        b->setText(text);
        b->setCheckable(true);
        const auto sync = [b, v = value](double now) { b->setChecked(now == v); };
        connect(b, &QToolButton::clicked, this, [this, sync, v = value](bool) {
            o_unit_->setValue(v);
            sync(v);
        });
        connect(o_unit_, &QDoubleSpinBox::valueChanged, b, sync);
        sync(o_unit_->value());
        un->addWidget(b);
        un->join();
    }
    o_box_size_ = new QLabel;                                  // (the box with that unit: sync_own_page)
    un->addWidget(o_box_size_);
    f->addRow("Length unit", un);
    o_periodic_ = new WrapCheck("Periodic box");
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
    o_alpha_->setToolTip("Drops tetrahedra wider than this at the edge");
    connect(o_alpha_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    f->addRow("Alpha shape", o_alpha_);
    o_snap_form_ = f;
    o_box_ = new QLineEdit;
    o_box_->setPlaceholderText("from the file");             // (its tip: sync_own_page)
    connect(o_box_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Box", o_box_);
    o_init_pos_ = new ChoiceRadios(
        {{"perturbed", "from the particles' masses",
          "For initial conditions that are already perturbed, such as TNG's"},
         {"lattice", "from the volumes", "For a start on an unperturbed lattice"}},
        true);
    o_init_pos_->on_changed.push_back([this] { changed(); });
    f->addRow("Tetrahedron mass", o_init_pos_);
    auto* est = new WrapRow;
    o_ps_ = new WrapRadio("PS-DTFE (phase space)");
    o_dtfe_ = new WrapRadio("Standard DTFE");
    auto* grp = new QButtonGroup(this);
    grp->addButton(o_ps_);
    grp->addButton(o_dtfe_);
    connect(o_ps_, &QRadioButton::toggled, this, [this](bool) { changed(); });
    est->addWidget(o_ps_);
    est->addWidget(o_dtfe_);
    auto* lg = below();
    flush(lg);
    o_lag_file_ = new WrapRadio("in the snapshot");
    o_lag_sep_ = new WrapRadio("in another file, matched by particle ID:");
    auto* grp2 = new QButtonGroup(this);
    grp2->addButton(o_lag_file_);
    grp2->addButton(o_lag_sep_);
    connect(o_lag_file_, &QRadioButton::toggled, this, [this](bool) { changed(); });
    lg->addWidget(o_lag_file_);
    lg->addWidget(o_lag_sep_);
    o_lag_path_ = new QLineEdit;
    o_lag_path_->setPlaceholderText("Gadget HDF5 or binary");
    connect(o_lag_path_, &QLineEdit::editingFinished, this, [this] { changed(); });
    lg->addLayout(dir_row(o_lag_path_, [this] { browse_file(o_lag_path_, "Initial positions"); }));
    o_lag_box_ = new QWidget;
    o_lag_box_->setLayout(lg);
    f->addRow("Initial positions", o_lag_box_);
    o_scalar_ = new QLineEdit;
    o_scalar_->setPlaceholderText("none (e.g. Potential)");
    connect(o_scalar_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Per-particle value", o_scalar_);
    col->addWidget(g);

    QGroupBox* qg = quality_group("custom", L("estimator_quality"), "Estimator", est);
    o_window_ = new QLineEdit;
    o_window_->setToolTip("Widened to whole cells");         // (its placeholder: sync_own_page)
    connect(o_window_, &QLineEdit::editingFinished, this, [this] { changed(); });
    RunTabWidgets& sh = shared_["custom"];
    int r = -1;
    sh.quality_form->getLayoutPosition(sh.grid_row, &r, nullptr);
    sh.quality_form->insertRow(r + 1, "Window (Mpc)", o_window_);
    col->addWidget(qg);
    FieldsBox fb = fields_group();
    shared_["custom"].fields = fb;
    col->addWidget(fb.box);
    auto* hr = new WrapRow;
    o_halo_ = new QDoubleSpinBox;
    o_halo_->setDecimals(0);
    o_halo_->setMinimum(0.0);
    o_halo_->setMaximum(1e7);
    o_halo_->setSingleStep(100.0);
    o_halo_->setSpecialValueText("off");
    o_halo_->setToolTip("Denser tetrahedra go whole into one cell");
    connect(o_halo_, &QDoubleSpinBox::valueChanged, this, [this](double) { changed(); });
    hr->addWidget(o_halo_);
    QGroupBox* psg = ps_options_group("custom", QString::fromUtf8("Halo release (ρ/ρ̄)"), hr);
    new_method_rows(qobject_cast<QFormLayout*>(psg->layout()));
    col->addWidget(psg);
    g = new QGroupBox(L("slice"));
    f = new FormLayout(g);
    o_points_form_ = f;
    o_points_ = new QLineEdit;
    o_points_->setPlaceholderText("none: the grid only");
    o_points_->setToolTip("One x y z per line in Mpc, or raw float64");
    connect(o_points_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Sample points file", dir_row(o_points_, [this] {
                  browse_file(o_points_, "Sample points file");
                  changed();
              }));
    o_pvg_ = new WrapCheck(kVelGradText);
    connect(o_pvg_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", o_pvg_);
    o_pstream_ = new WrapCheck("Each stream's values at the points");
    o_pids_ = new WrapCheck("Particle IDs of each stream's tetrahedron");
    for (QCheckBox* cb : {o_pstream_, o_pids_}) {
        connect(cb, &QCheckBox::toggled, this, [this](bool) { changed(); });
        f->addRow("", cb);
    }
    o_points_box_ = g;
    col->addWidget(g);

    g = new QGroupBox("Output");
    f = new FormLayout(g);
    o_outdir_ = new QLineEdit;
    connect(o_outdir_, &QLineEdit::editingFinished, this, [this] { changed(); });
    f->addRow("Folder", dir_row(o_outdir_, [this] { browse_dir(o_outdir_, "Output folder"); }));
    sh.prefix->setPlaceholderText("the snapshot's file name");
    f->addRow("Output prefix", sh.prefix);
    col->addWidget(g);
    o_extra_ = new QLineEdit;
    o_extra_->setPlaceholderText("as on the program's command line");
    connect(o_extra_, &QLineEdit::editingFinished, this, [this] { changed(); });
    col->addWidget(more_group("custom", o_extra_));
    col->addStretch(1);
    auto* w = new QWidget;
    w->setLayout(col);
    return w;
}

// The cells and per-stream values (new_methods_ui.h), under the halo release in the file page's PS-DTFE group:
// the Cells row (with the subdivision), the lattice sites, the per-stream values with their cap, the flat tetrahedra
void JobTabs::new_method_rows(QFormLayout* f) {
    namespace nm = newmethods;
    auto combo = [this](const auto& choices) {
        auto* c = new QComboBox;
        for (const auto& ch : choices) {
            c->addItem(qs(ch.text), QString(ch.data));
            c->setItemData(c->count() - 1, qs(ch.tip), Qt::ToolTipRole);
        }
        connect(c, &QComboBox::currentIndexChanged, this, [this](int) { changed(); });
        return c;
    };
    auto spin = [this](int lo, int hi, int value, const char* suffix, const char* tip) {
        auto* s = new QSpinBox;
        s->setMinimum(lo);
        s->setMaximum(hi);
        s->setValue(value);
        s->setSuffix(suffix);
        s->setToolTip(tip);
        connect(s, &QSpinBox::valueChanged, this, [this](int) { changed(); });
        return s;
    };
    o_cells_ = combo(nm::kCells);
    o_subdiv_ = spin(1, 16, 2, nm::kSubdivideSuffix, "");
    auto* cr = new WrapRow;
    cr->addWidget(o_cells_);
    cr->addWidget(o_subdiv_);
    f->addRow("Cells", cr);
    o_sites_ = combo(nm::kSites);
    f->addRow("Lattice sites", o_sites_);
    o_cstreams_ = new WrapCheck(qs(nm::kStreamsText));
    o_cstreams_->setObjectName("cell_streams");
    o_cstreams_->setToolTip(nm::kStreamsTip);
    connect(o_cstreams_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    o_cstreams_cap_ = spin(2, 1000, int(jobs::kCellStreamsDefault), nm::kCapSuffix, nm::kCapTip);
    auto* sr = new WrapRow;
    sr->addWidget(o_cstreams_);
    sr->addWidget(o_cstreams_cap_);
    f->addRow("Per-stream values", sr);
    o_flat_ = new WrapCheck(qs(nm::kFlatText));
    o_flat_->setObjectName("flat_tets");
    connect(o_flat_, &QCheckBox::toggled, this, [this](bool) { changed(); });
    f->addRow("", o_flat_);
}

}  // namespace lamina::app
