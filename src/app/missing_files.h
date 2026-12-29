// The window 'Make missing files': what finished runs lack (void catalogues, mean-field grids, copies for Explore),
// each with its size, to tick for the queue.
#pragma once
#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QGridLayout>
#include <QGroupBox>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

#include "../analysis/explore/explore_zoom.h"
#include "../analysis/jobs/jobqueue.h"
#include "../analysis/jobs/preset_needs.h"
#include "../analysis/jobs/run_plan.h"
#include "../analysis/runs/runlog.h"
#include "../analysis/grids/tng_columns.h"
#include "../gb_units.h"
#include "app_style.h"
#include "mean_field_extras.h"
#include "widgets.h"

namespace lamina::app {

struct MissingFile {
    enum What { voids, mean_field, extra_field, tng_field, table, coarse, bricks } what;
    std::string option;                        // of an extra field: 'lamina meanfield --extra'; one of TNG's own, a table: its name
    QString label, tip;
    jobs::NewFiles files;                      // (0 bytes: not known before)

    std::pair<int, size_t> place() const {     // in the window; the same kind of file has the same one
        size_t k = 0;
        if (what == tng_field)
            while (k < tng_fields().size() && tng_fields()[k].name != option) k++;
        else if (what == table)
            while (k < explore::needs::tables().size() && explore::needs::tables()[k].name != option) k++;
        else
            while (k < std::size(kMeanFieldExtras) && kMeanFieldExtras[k].option != option) k++;
        return {int(what), k};
    }
};

// voids: the state of its catalogue ('lamina voids --status'; '' not known yet). any: only whether there are some (TNG's
// columns are looked for in the snapshot's files last)
inline std::vector<MissingFile> missing_files(const runlog::RunRecord& r, const std::string& voids, bool any = false) {
    std::vector<MissingFile> out;
    if (runlog::void_candidate(r) && (voids == "absent" || voids == "stale"))
        out.push_back({MissingFile::voids, "", voids == "stale" ? "Void catalogue (out of date)" : "Void catalogue", "", {1, 0}});
    auto add = [&out](MissingFile m) {
        if (m.files.files > 0) out.push_back(std::move(m));
    };
    if (runlog::meanfield_candidate(r)) {
        if (r.estimator() == "ps")
            add({MissingFile::mean_field, "", "Divergence, shear, vorticity and gradient", "", jobs::mean_field_to_make(r, true, "")});
        for (const auto& x : kMeanFieldExtras)
            add({MissingFile::extra_field, x.option, QString::fromStdString(extra_label(x.option)), QString::fromUtf8(x.tip),
                 jobs::mean_field_to_make(r, false, x.option)});
    }
    if (runlog::copies_candidate(r)) {
        add({MissingFile::coarse, "", "Coarse", "", jobs::copies_to_make(r, true, false)});
        add({MissingFile::bricks, "", "Fast-read", "", jobs::copies_to_make(r, false, true)});
    }
    if (any && !out.empty()) return out;
    for (const auto& [field, files] : jobs::tng_fields_to_make(r))
        add({MissingFile::tng_field, field, QString::fromStdString(texts::tng_label(field)), "", files});
    return out;
}

// The tables of Explore's presets (preset_needs.h) that an output lacks and that can be made; all: the outputs listed
inline std::vector<MissingFile> missing_tables(const explore::needs::Output& o, const std::vector<explore::needs::Output>& all,
                                               const std::string& data_root, bool any = false) {
    std::vector<MissingFile> out;
    if (!o || !*o || o->dim != 3) return out;
    const explore::needs::Places at{"", explore::ic_search_roots(data_root), {}};
    for (const auto& t : explore::needs::tables()) {
        const auto s = explore::needs::state_of(t.name, o, all, at);
        if (s.why.empty() && !s.todo.empty())
            out.push_back({MissingFile::table, t.name, QString::fromUtf8(t.label), QString::fromUtf8(t.about), {int(s.todo.size()), s.bytes}});
        if (any && !out.empty()) break;
    }
    return out;
}

// what any of these runs lacks, with the size of all together
inline std::vector<MissingFile> missing_files(const std::vector<std::vector<MissingFile>>& runs) {
    std::vector<MissingFile> out;
    for (const auto& run : runs)
        for (const auto& m : run) {
            const auto at = std::lower_bound(out.begin(), out.end(), m, [](const MissingFile& a, const MissingFile& b) { return a.place() < b.place(); });
            if (at == out.end() || at->place() != m.place()) {
                out.insert(at, m);
                continue;
            }
            at->files.files += m.files.files, at->files.bytes += m.files.bytes;
            if (at->label != m.label) at->label = "Void catalogue";        // (out of date for some of them)
        }
    return out;
}

class MissingFilesDialog : public QDialog {
public:
    MissingFilesDialog(const std::string& run, const std::vector<MissingFile>& missing, double free, QWidget* parent)
        : QDialog(parent), missing_(missing) {
        setWindowTitle("Make missing files");
        auto* col = boxes(this);
        auto* name = new QLabel(QString::fromStdString(run));
        name->setFont(AppStyle::title_font());
        col->addWidget(name);
        auto part = [&](const char* title, const std::function<bool(MissingFile::What)>& in) {
            QGridLayout* grid = nullptr;
            for (const auto& m : missing_) {
                if (!in(m.what)) continue;
                if (!grid) {
                    QWidget* box = *title ? new QGroupBox(title) : new QWidget;
                    grid = new QGridLayout(box);
                    grid->setColumnStretch(0, 1);
                    col->addWidget(box);
                }
                auto* tick = new QCheckBox(m.label);
                tick->setToolTip(m.tip);
                const double keep = m.what == MissingFile::table ? explore::needs::keep_free(m.files.bytes) : kKeepFreeBytes;       // (else the job writes none)
                if ((m.what == MissingFile::bricks || m.what == MissingFile::table) && free - m.files.bytes < keep) {
                    tick->setEnabled(false);
                    tick->setToolTip(QString::fromStdString("Would leave less than " + gb::disk(keep) + " free"));
                }
                connect(tick, &QCheckBox::toggled, this, [this] { sum(); });
                const int row = int(grid->count()) / 2;
                grid->addWidget(tick, row, 0);
                auto* size = new QLabel(m.files.bytes > 0 ? QString::fromStdString(gb::disk(m.files.bytes)) : QString());
                size->setStyleSheet("color: gray");
                grid->addWidget(size, row, 1, Qt::AlignRight | Qt::AlignVCenter);
                ticks_.push_back(tick);
            }
        };
        // (in the order of missing_files, so that ticks_ goes with missing_)
        part("", [](MissingFile::What w) { return w == MissingFile::voids; });
        part("Mean-field grids", [](MissingFile::What w) { return w == MissingFile::mean_field || w == MissingFile::extra_field; });
        part("TNG's own fields", [](MissingFile::What w) { return w == MissingFile::tng_field; });
        part("For Explore's presets", [](MissingFile::What w) { return w == MissingFile::table; });
        part("Copies for Explore", [](MissingFile::What w) { return w == MissingFile::coarse || w == MissingFile::bricks; });
        free_ = free;
        total_ = new QLabel;
        total_->setStyleSheet("color: gray");
        col->addWidget(total_);
        auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        ok_ = bb->button(QDialogButtonBox::Ok);
        ok_->setText("Add to queue");
        col->addWidget(bb);
        connect(bb, &QDialogButtonBox::accepted, this, &QDialog::accept);
        connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
        sum();
    }
    std::vector<MissingFile> ticked() const {
        std::vector<MissingFile> out;
        for (size_t i = 0; i < ticks_.size(); i++)
            if (ticks_[i]->isChecked()) out.push_back(missing_[i]);
        return out;
    }

private:
    void sum() {
        double bytes = 0;
        for (const auto& m : ticked()) bytes += m.files.bytes;
        ok_->setEnabled(!ticked().empty());
        const std::string free = gb::disk(free_) + " free";
        total_->setText(QString::fromStdString(bytes > 0 ? gb::disk(bytes) + " (" + free + ")" : free));
    }

    std::vector<MissingFile> missing_;
    std::vector<QCheckBox*> ticks_;
    QLabel* total_;
    QPushButton* ok_;
    double free_;
};

}  // namespace lamina::app
