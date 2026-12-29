// The Explore tab's hi-res slices and slice stacks: their menu, and the slice controls over a stack's cells.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_hires.h"
#include "../analysis/explore/explore_zoom.h"

class QComboBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QRadioButton;
class QWidget;

namespace lamina::app {

class ExploreControls;

class StackMenu {
public:
    struct HiresMenu;
    explicit StackMenu(ExploreControls& controls) : c_(controls) {}

    void build(QFormLayout* mf);
    void build_copies(QFormLayout* mf);           // the buttons that queue copies, under the slice's row
    QWidget* widget(const std::string& name) const;
    boost::json::object dump() const;

    std::string chosen() const;                   // the slice or stack in the menu ('': off)
    bool central() const;                         // of a slab file's planes the middle one, not their mean
    bool listed(const std::string& data) const;
    bool looking() const { return looks_ > 0; }
    void off();
    void again(const boost::json::value& data);
    void keep();
    void wait_off() { wait_.clear(); }
    void fill(bool read = false);                 // the menu for the output shown, as last found ('read': its files, here)
    void look();                                  // ... looked for again on another thread
    void known(const std::string& root, std::shared_ptr<const HiresMenu> menu, bool again);

    void slices(const std::string& data);         // the slice spin box and slider over a stack's cells (or the grid's)
    const std::string& shown() const { return shown_; }
    int axis() const { return axis_; }
    void left();                                  // another output: the slice controls are set for it

    void offer_columns(const std::string& data);
    void note_slow();
    void copies_made();
    void copies_sync();

private:
    void sync();                                  // the controls for what the menu shows

    ExploreControls& c_;
    QComboBox* menu_ = nullptr;                   // off, the output's point-evaluated planes, its snapshot's stacks
    QRadioButton *mean_ = nullptr, *central_ = nullptr;   // a slab file's planes: their mean, the middle one
    QLabel* label_ = nullptr;
    std::string shown_;                           // the stack the slice controls step through ('': the grid's cells)
    int axis_ = -1;                               // ... and along which axis
    std::map<std::string, std::shared_ptr<const HiresMenu>> menus_;       // each output's by its root, as last found
    int looks_ = 0;                               // searches for them going on
    std::string wait_;                            // the slice chosen on the output before, until those of this one are known
    QPushButton* columns_btn_ = nullptr;          // queue the stack's column copy
    std::string columns_for_;                     // the stack whose copy the button makes
    QPushButton* copies_btn_ = nullptr;           // queue the output's fast-read copies, once a z-slice of it read slowly
    std::set<std::string> slow_outputs_, copies_queued_;     // a z-slice read a whole file; its fast-read copies queued
};

// the hi-res slices and stacks that the Hi-res menu offers for an output
struct StackMenu::HiresMenu {
    std::vector<explore::PtsEntry> planes;
    std::vector<std::pair<std::string, std::string>> stacks;
    static std::shared_ptr<const HiresMenu> of(const explore::OutputSet& o, const std::string& data_root) {
        auto m = std::make_shared<HiresMenu>();
        try {
            m->planes = explore::find_pts_planes(o);
        } catch (const std::exception&) {
        }
        try {
            m->stacks = explore::stack_entries(o, explore::ic_search_roots(data_root));
        } catch (const std::exception&) {
        }
        return m;
    }
    bool has(const std::string& data) const {
        return std::any_of(planes.begin(), planes.end(), [&](const auto& e) { return e.sidecar == data; }) ||
               std::any_of(stacks.begin(), stacks.end(), [&](const auto& e) { return e.second == data; });
    }
    bool same(const HiresMenu& b) const {
        const auto one = [](const explore::PtsEntry& x, const explore::PtsEntry& y) {
            return x.sidecar == y.sidecar && x.label == y.label && x.stale == y.stale;
        };
        return stacks == b.stacks && std::equal(planes.begin(), planes.end(), b.planes.begin(), b.planes.end(), one);
    }
};

// (every step of the slice row asks for these two: the files are read again only when they have changed)
std::shared_ptr<const boost::json::object> plane_side(const std::string& data);

int64_t slices_written(const std::string& stack);

}  // namespace lamina::app
