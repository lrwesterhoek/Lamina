#include "explore_missing.h"

#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QGridLayout>
#include <QLabel>
#include <QVBoxLayout>

#include <algorithm>
#include <cstdio>
#include <map>

#include "../analysis/grids/fieldset.h"
#include "../analysis/runs/run_times.h"
#include "../analysis/grids/tng_columns.h"
#include "../analysis/base/util.h"
#include "../gb_units.h"
#include "app_style.h"
#include "folders.h"
#include "widgets.h"

namespace lamina::app {

namespace json = boost::json;
namespace needs = explore::needs;

namespace {
std::string title_of(const explore::OutputSet& o) {
    std::string t = o.sim.empty() ? o.prefix : o.sim;
    if (o.snap) {
        char b[24];
        std::snprintf(b, sizeof b, " snapshot %03lld", static_cast<long long>(*o.snap));
        t += b;
    }
    return o.sim.empty() ? t : t + " (" + o.prefix + ")";
}
}  // namespace

MissingPresets::MissingPresets(const std::string& menu, std::function<Shown()> shown, std::function<Queue()> queue)
    : QPushButton("Missing…"), shown_(std::move(shown)), queue_(std::move(queue)) {
    setObjectName(qs("missing_" + menu));
    setToolTip("Files that grey presets need");
    setVisible(false);
    connect(this, &QPushButton::clicked, this, [this] { open(); });
}

void MissingPresets::set(std::vector<Grey> grey) {
    const Shown s = shown_();
    const auto same = [](const Grey& a, const Grey& b) { return a.name == b.name && a.needs == b.needs; };
    // (asked again and again while one output is shown: its files are looked at once; a refresh makes new outputs)
    if (s.out == of_ && s.at.ics == ics_ && std::equal(grey.begin(), grey.end(), grey_.begin(), grey_.end(), same)) return;
    of_ = s.out, ics_ = s.at.ics, grey_ = std::move(grey);
    items_.clear();
    open_ = false;
    if (window_) window_->close();
    looks_.drop("lacks");
    if (!s.out || grey_.empty()) return found({});
    std::vector<std::vector<std::string>> of;
    for (const Grey& g : grey_) of.push_back(g.needs);
    looks_.ask("lacks", [this, s, of]() -> Looks::Then {
        const OneLook once;
        std::vector<std::vector<needs::Missing>> lacks;
        for (const auto& keys : of) lacks.push_back(needs::missing(s.out, keys, s.all, s.at));
        return [this, lacks] { found(lacks); };
    });
}

void MissingPresets::found(const std::vector<std::vector<needs::Missing>>& all) {
    if (of_)
        for (size_t k = 0; k < grey_.size() && k < all.size(); k++) {
            const Grey& g = grey_[k];
            const auto& lacks = all[k];
            // (not where the preset stays grey with all of them made: no twin, a window, one that cannot be made)
            std::vector<std::string> fields;
            bool some = false, others = false;
            for (const auto& m : lacks) {
                if (!m.why.empty()) continue;
                some = true;
                const std::string field = m.key == "caustics" ? "caustic_class" : m.key;
                if (explore::field(field)) fields.push_back(field);
                else others = true;                        // (a table: no output holds it)
            }
            if (!some || (!others && g.enough && !g.enough(fields))) continue;
            for (const auto& m : lacks) items_.push_back({g.name, m});
        }
    setVisible(!items_.empty());
    if (std::exchange(open_, false)) open();
}

json::value MissingPresets::dump() const {
    if (isHidden()) return nullptr;
    json::array a;
    for (const Item& i : items_) a.push_back(json::array{i.preset, i.what.key, i.what.job, i.what.why});
    return a;
}

void MissingPresets::open() {
    open_ = looking();
    if (open_ || window_ || !of_ || items_.empty()) return;
    auto* d = new QDialog(QPushButton::window());
    window_ = d;
    d->setAttribute(Qt::WA_DeleteOnClose);
    d->setWindowTitle("Missing for presets");
    auto* col = new QVBoxLayout(d);
    auto* name = new QLabel(qs(title_of(*of_)));
    name->setFont(AppStyle::title_font());
    col->addWidget(name);
    auto* grid = new QGridLayout;
    grid->setColumnMinimumWidth(0, sizes::kTickText);        // (the ticks stand in under their preset)
    grid->setColumnStretch(1, 1);
    grid->setHorizontalSpacing(sizes::kBeside);
    col->addLayout(grid);
    // (a file that two presets need has a tick under each, which go together)
    auto ticks = std::make_shared<std::map<std::string, std::vector<QCheckBox*>>>();
    auto what = std::make_shared<std::vector<needs::Missing>>();
    auto* total = new QLabel;
    total->setStyleSheet("color: gray");
    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    QPushButton* ok = bb->button(QDialogButtonBox::Ok);
    ok->setText("Make");
    const double free = disk_free_bytes(nearest_folder(of_->root));
    auto ticked = [ticks, what] {
        std::vector<needs::Missing> out;
        for (const auto& m : *what)
            if (ticks->at(m.key).front()->isChecked()) out.push_back(m);
        return out;
    };
    auto sum = [ticked, total, ok, free] {
        double bytes = 0;
        for (const auto& m : ticked()) bytes += m.bytes;
        ok->setEnabled(!ticked().empty());
        const std::string left = gb::disk(free) + " free";
        total->setText(qs(bytes > 0 ? gb::disk(bytes) + " (" + left + ")" : left));
    };
    std::string of;
    int row = 0;
    for (const Item& i : items_) {
        if (i.preset != of) {
            if (row) grid->setRowMinimumHeight(row++, sizes::kRow);
            grid->addWidget(new QLabel(qs(of = i.preset)), row++, 0, 1, 3);
        }
        const needs::Missing& m = i.what;
        auto* tick = new QCheckBox(qs(m.label));
        // (else the job makes none)
        const double keep = m.key == "tessellation" ? kKeepFreeBytes : m.job == "tables" ? needs::keep_free(m.bytes) : 0;
        const bool room = free - m.bytes >= keep;
        tick->setEnabled(m.why.empty() && room);
        if (m.job == "grids") tick->setToolTip("The grids are replaced once the new ones are done");
        else if (m.why.empty() && !room) tick->setToolTip(qs("Would leave less than " + gb::disk(keep) + " free"));
        auto& same = (*ticks)[m.key];
        same.push_back(tick);
        if (same.size() == 1) what->push_back(m);
        connect(tick, &QCheckBox::toggled, d, [ticks, sum, key = m.key](bool on) {
            for (QCheckBox* t : ticks->at(key)) t->setChecked(on);
            sum();
        });
        grid->addWidget(tick, row, 1);
        const std::string run = std::string("runs the grids again") + (m.seconds > 0 ? ", about " + times::duration(m.seconds) : "");
        auto* note = new QLabel(qs(!m.why.empty() ? m.why : m.job == "grids" ? run : m.bytes > 0 ? gb::disk(m.bytes) : ""));
        note->setStyleSheet("color: gray");
        grid->addWidget(note, row++, 2, Qt::AlignRight | Qt::AlignVCenter);
    }
    col->addSpacing(sizes::kBetween - sizes::kRow);
    col->addWidget(total);
    col->addWidget(bb);
    connect(bb, &QDialogButtonBox::accepted, d, &QDialog::accept);
    connect(bb, &QDialogButtonBox::rejected, d, &QDialog::reject);
    connect(d, &QDialog::accepted, this, [this, ticked] { make(ticked()); });
    sum();
    d->open();
}

void MissingPresets::make(const std::vector<needs::Missing>& what) {
    if (!of_ || what.empty()) return;
    const Queue q = queue_();
    const std::string title = title_of(*of_);
    std::vector<std::string> more, extra, tables, tng;
    bool tessellation = false;
    for (const auto& m : what) {
        if (m.job == "grids") more.push_back(m.word);
        else if (m.job == "meanfield") extra.push_back(m.word);
        else if (m.key == "tessellation") tessellation = true;
        else tables.push_back(m.word);
    }
    const auto joined = [](const std::vector<std::string>& v) {
        std::string s;
        for (const auto& x : v)
            if ((" " + s + " ").find(" " + x + " ") == std::string::npos) s += (s.empty() ? "" : " ") + x;
        return s;
    };
    const Shown s = shown_();
    // (new grids first: the rest is made from them, and what was made from the old ones again)
    if (!more.empty() && q.again) {
        for (const auto& t : needs::tables())
            if (const auto now = needs::state_of(t.name, of_, s.all, s.at); now.why.empty() && now.todo.empty()) tables.push_back(t.name);
        for (const auto& [option, made] : extra_options())
            if (std::any_of(made.begin(), made.end(), [this](const std::string& f) { return of_->has(f); })) extra.push_back(option);
        for (const auto& t : tng_fields())
            if (of_->has(t.name)) tng.push_back(t.name);
        if (!q.again(of_->root, more)) return;
    }
    if (!q.job) return;
    if (!extra.empty() || !tng.empty()) {
        json::object spec{{"root", of_->root}, {"title", title}, {"extra", joined(extra)}, {"defaults", false}};
        if (!tng.empty()) spec["tng"] = joined(tng);
        q.job("meanfield", spec);
    }
    if (!tables.empty() || tessellation) {
        json::object spec{{"root", of_->root}, {"title", title}, {"data_root", s.data_root}, {"tables", joined(tables)}};
        if (!s.at.ics.empty()) spec["ics"] = s.at.ics;
        if (tessellation) spec["tessellation"] = true, spec["tess_folder"] = kept_tessellations();
        q.job("tables", spec);
    }
}

}  // namespace lamina::app
