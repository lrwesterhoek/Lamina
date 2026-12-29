// The running job in the status bar, on every tab: its name, its progress bar, the time left and Stop.
#pragma once
#include <algorithm>
#include <functional>

#include <QHBoxLayout>
#include <QLabel>
#include <QProgressBar>
#include <QToolButton>
#include <QWidget>

#include "app_style.h"
#include "widgets.h"

namespace lamina::app {

class JobStrip : public QWidget {
public:
    explicit JobStrip(std::function<void()> on_stop) {
        auto* h = beside(this);
        h->setContentsMargins(0, 0, 0, 0);
        setSizePolicy(QSizePolicy::Maximum, QSizePolicy::Preferred);
        name_ = new ElidedLabel;
        name_->setMinimumWidth(kLeast);
        name_->setMaximumWidth(kMost);
        bar_ = new QProgressBar;
        bar_->setTextVisible(false);
        bar_->setFixedWidth(110);
        time_ = new QLabel;
        time_->setStyleSheet("color: gray");
        stop_ = new QToolButton;
        stop_->setText("Stop");
        connect(stop_, &QToolButton::clicked, this, [on_stop] { on_stop(); });
        h->addWidget(name_, 1);
        for (QWidget* w : {static_cast<QWidget*>(bar_), static_cast<QWidget*>(time_), static_cast<QWidget*>(stop_)}) h->addWidget(w);
        hide();
    }
    // bar: the run panel's own
    void show_job(const QString& name, const QProgressBar& bar, const QString& time, bool can_stop) {
        name_->set_full_text(name);
        bar_->setRange(bar.minimum(), bar.maximum());
        bar_->setValue(bar.value());
        time_->setText(time);
        stop_->setEnabled(can_stop);
        updateGeometry();
        show();
    }
    // as wide as the name asks, where the window has the room
    QSize sizeHint() const override {
        QSize s = QWidget::sizeHint();
        s.rwidth() += std::clamp(name_->fontMetrics().horizontalAdvance(name_->full_text()) + 4, kLeast, kMost) - kLeast;
        return s;
    }
    ElidedLabel* name() const { return name_; }
    QProgressBar* bar() const { return bar_; }
    QLabel* time() const { return time_; }
    QToolButton* stop_button() const { return stop_; }

private:
    static constexpr int kLeast = 60, kMost = 340;
    ElidedLabel* name_;
    QProgressBar* bar_;
    QLabel* time_;
    QToolButton* stop_;
};

}  // namespace lamina::app
