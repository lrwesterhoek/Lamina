// File > Export commands…: the job as a bash script or a SLURM job. A SLURM job's memory and time start from the job's
// own estimates, else from plain values; what the user changes is kept per kind of job, a limit below the job's estimate
// left out.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QLineEdit>
#include <QRegularExpression>
#include <QSettings>
#include <QSpinBox>

#include "../analysis/base/util.h"
#include "app_style.h"
#include "job_tabs.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

class ExportDialog : public QDialog {
public:
    ExportDialog(const std::string& kind, const std::string& job_name, const JobNeeds& needs, const QString& note_text,
                 QSettings* settings, QWidget* parent = nullptr)
        : QDialog(parent), settings_(settings), key_(QString::fromStdString("export_" + kind)) {
        setWindowTitle("Export commands");
        auto* f = new FormLayout(this);
        as_->addItems({"Bash script", "SLURM job"});
        f->addRow("As", as_);
        cpus_->setRange(1, 256);
        mail_->setPlaceholderText("optional");
        // room above the estimates: they hold for this computer
        const int hours = needs.seconds > 0 ? std::max(1, int(std::ceil(2 * needs.seconds / 3600))) : 24;
        const int gb = needs.memory_gb > 0 ? std::max(4, int(std::ceil(1.25 * needs.memory_gb))) : 64;
        start_ = {{"time", QString("%1:00:00").arg(hours, 2, 10, QChar('0'))}, {"mem", QString("%1G").arg(gb)},
                  {"partition", "regular"}, {"mail", ""}};
        fields_ = {{"time", time_}, {"mem", mem_}, {"partition", partition_}, {"mail", mail_}};
        json::object kept;
        try {
            if (settings_) kept = lamina::parse_json(settings_->value(key_, "{}").toString().toStdString()).as_object();
        } catch (const std::exception&) {
        }
        name_->setText(QString::fromStdString(job_name));
        for (const auto& [k, w] : fields_) {
            const json::value* v = kept.if_contains(k);
            const QString typed = v && v->is_string() ? QString::fromStdString(std::string(v->as_string())) : start_.at(k);
            const bool small = (w == mem_ && gigabytes(typed) < needs.memory_gb) || (w == time_ && seconds(typed) < needs.seconds);
            w->setText(small ? start_.at(k) : typed);
        }
        const json::value* n = kept.if_contains("cpus");
        cpus_->setValue(n && n->is_int64() ? int(n->as_int64()) : kCpus);
        as_->setCurrentIndex(kept.contains("slurm"));
        const std::vector<std::pair<const char*, QWidget*>> rows{{"Job name", name_}, {"Time limit", time_}, {"CPUs", cpus_},
                                                                 {"Memory", mem_}, {"Partition", partition_}, {"E-mail", mail_}};
        for (const auto& [label, w] : rows) f->addRow(label, w);
        f->addRow(note(note_text));
        auto sync = [this, f, rows](int i) {
            for (const auto& row : rows) f->setRowVisible(row.second, i == 1);
            f->activate();                                   // (else the rows just hidden still hold the window's height)
            resize(width(), f->totalHeightForWidth(width()));
        };
        connect(as_, qOverload<int>(&QComboBox::currentIndexChanged), this, sync);
        sync(as_->currentIndex());
        auto* bb = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
        bb->setContentsMargins(0, sizes::kBetween - sizes::kRow, 0, 0);
        connect(bb, &QDialogButtonBox::accepted, this, &QDialog::accept);
        connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
        connect(this, &QDialog::accepted, this, [this] { remember(); });
        f->addRow(bb);
        for (const auto& [k, w] : fields_) w->setObjectName(k);
        as_->setObjectName("as");
        name_->setObjectName("name");
        cpus_->setObjectName("cpus");
        grow_fields(this);
        f->activate();
        resize(520, f->totalHeightForWidth(520));
    }

    // export_script's options (nullopt: a bash script)
    std::optional<json::object> slurm() const {
        if (as_->currentIndex() != 1) return std::nullopt;
        json::object s{{"job_name", text(name_)}, {"cpus", cpus_->value()}};
        for (const auto& [k, w] : fields_) s[k] = text(w);
        return s;
    }

private:
    static constexpr int kCpus = 16;
    static std::string text(const QLineEdit* w) { return w->text().trimmed().toStdString(); }

    // SLURM's '200G' or '1T', and its '[days-]hours:minutes:seconds' (another way to write it: as large as it needs to be)
    static double gigabytes(const QString& s) {
        const auto m = QRegularExpression("^(\\d+)([GT])$").match(s);
        return m.hasMatch() ? m.captured(1).toDouble() * (m.captured(2) == "T" ? 1024 : 1) : INFINITY;
    }
    static double seconds(const QString& s) {
        const auto m = QRegularExpression("^(?:(\\d+)-)?(\\d+):(\\d+):(\\d+)$").match(s);
        if (!m.hasMatch()) return INFINITY;
        return ((m.captured(1).toDouble() * 24 + m.captured(2).toDouble()) * 60 + m.captured(3).toDouble()) * 60 + m.captured(4).toDouble();
    }

    // what differs from the values the window starts with: the others follow the next job's estimates
    void remember() {
        if (!settings_) return;
        json::object d;
        if (as_->currentIndex() == 1) d["slurm"] = true;
        for (const auto& [k, w] : fields_)
            if (w->text().trimmed() != start_.at(k)) d[k] = text(w);
        if (cpus_->value() != kCpus) d["cpus"] = cpus_->value();
        settings_->setValue(key_, QString::fromStdString(lamina::py_json_dumps(d)));
    }

    QSettings* settings_;
    QString key_;
    QComboBox* as_ = new QComboBox;
    QSpinBox* cpus_ = new QSpinBox;
    QLineEdit *name_ = new QLineEdit, *time_ = new QLineEdit, *mem_ = new QLineEdit, *partition_ = new QLineEdit,
              *mail_ = new QLineEdit;
    std::map<std::string, QString> start_;
    std::vector<std::pair<const char*, QLineEdit*>> fields_;
};

}  // namespace lamina::app
