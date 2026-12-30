// The shapes of catalogues' voids for the maps (analysis/explore/void_shapes.h), and how their matter moves: made off the
// window's thread from the tables of their walls (explore_tables.h), the last few kept.
#pragma once
#include <QObject>

#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_voids.h"
#include "../analysis/explore/void_shapes.h"
#include "explore_tables.h"

namespace lamina::app {

class VoidBasins : public QObject {
public:
    using Output = std::shared_ptr<const explore::OutputSet>;
    struct Have {
        std::shared_ptr<const explore::shapes::Shapes> shapes;             // (null: not there)
        std::shared_ptr<const std::vector<explore::Mat3>> flow;
        std::string coming;                    // what is being done for them; 'made' is called then
        std::string why;                       // ... or why there are none
        std::string flow_why;                  // why it is not known how their matter moves
    };
    explicit VoidBasins(QObject* owner) : QObject(owner) {}
    // the voids of the catalogue 'key' (found with this smoothing) of an output (none: every basin a void of its own), on so
    // many cells a side; 'flow': how they move too
    Have of(const std::string& key, const Output& o, double sigma, const std::shared_ptr<const explore::VoidCatalogue>& c, bool flow,
            int cells = explore::tables::kCells);
    std::function<VoidTables::Asked(const Output&, double sigma, int cells)> table;
    std::function<void()> made;
    std::function<void()> again;               // tables that failed or were not started may be made after all
    void try_again();
    bool busy() const;                         // something is being read (a table being made: VoidTables::busy)
    bool has(const explore::shapes::Shapes* s) const;       // still among those kept
    // of the tables on their way only those of these keys are wanted still: the others are not made
    void forget_but(const std::function<bool(const std::string& key)>& wanted);
    std::function<void(const std::string& file)> forget;
    int64_t held() const;
    int64_t let_go(const std::string& but);    // all but this one's: the bytes

private:
    struct Entry {
        std::string key, file;                 // file: the table asked for and on its way
        Have have;
        bool reading = false, moving = false, bad = false;
    };
    Entry& entry(const std::string& key);
    std::list<Entry> kept_;                    // the last one used first
};

}  // namespace lamina::app
