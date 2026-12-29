// The left panel (the tabs' controls) and the view beside it. The panel has one width, whichever tab is shown: narrow at
// first (the maps get the rest of the window), then where a drag of its edge leaves it. Only a page that needs more than
// that, or a window too narrow for it, moves the edge, and it comes back after.
#pragma once
#include <algorithm>
#include <functional>

#include <QEvent>
#include <QList>
#include <QResizeEvent>
#include <QSplitter>

namespace lamina::app {

class PanelSplitter : public QSplitter {
public:
    static constexpr int kLeft = 480;                // the panel at first: every tab's rows whole, the longest on two lines
    std::function<void(int)> on_dragged;             // the width a drag gave it
    PanelSplitter() {
        setChildrenCollapsible(false);               // (a drag stops at the narrowest width that cuts nothing off)
        connect(this, &QSplitter::splitterMoved, this, [this](int, int) {
            left_ = sizes().value(0);
            if (on_dragged) on_dragged(left_);
        });
    }
    void set_left(int width) {
        left_ = width;
        place();
    }
    void drag_to(int x) { moveSplitter(x, 1); }      // (tests: as the mouse does)

protected:
    // Qt's splitter moves no handle when a side's minimum grows after it is shown (the Explore controls, filled in, need
    // more than they had), and a resize shares the room out anew: the panel is put back each time
    bool event(QEvent* e) override {
        const bool r = QSplitter::event(e);
        if (e->type() == QEvent::LayoutRequest) place();
        return r;
    }
    void resizeEvent(QResizeEvent* e) override {
        QSplitter::resizeEvent(e);
        place();
    }

private:
    void place() {
        const QList<int> now = sizes();
        const int total = now.value(0) + now.value(1);
        if (count() != 2 || total <= 0) return;
        auto least = [this](int i) { return std::max(widget(i)->minimumWidth(), widget(i)->minimumSizeHint().width()); };
        const int left = std::max(least(0), std::min(left_, total - least(1)));
        if (left != now[0]) setSizes({left, total - left});
    }
    int left_ = kLeft;
};

}  // namespace lamina::app
