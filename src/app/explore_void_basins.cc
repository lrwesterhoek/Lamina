#include "explore_void_basins.h"

#include <algorithm>
#include <exception>
#include <iterator>
#include <utility>

#include "../analysis/explore/explore_flow.h"
#include "../analysis/voids/void_tables.h"
#include "off_window.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace sh = lamina::explore::shapes;

namespace {
constexpr size_t kMost = 14;                   // catalogues' (one of 256^3 cells: 0.13 GB): nine panels', the map's, a page's four
}  // namespace

VoidBasins::Entry& VoidBasins::entry(const std::string& key) {
    for (auto it = kept_.begin(); it != kept_.end(); ++it)
        if (it->key == key) {
            kept_.splice(kept_.begin(), kept_, it);
            return kept_.front();
        }
    kept_.push_front(Entry{key, "", {}});
    for (auto it = std::prev(kept_.end()); kept_.size() > kMost && it != kept_.begin(); --it)
        if (!it->reading && !it->moving) {
            kept_.erase(it);
            break;
        }
    return kept_.front();
}

VoidBasins::Have VoidBasins::of(const std::string& key, const Output& o, double sigma, const std::shared_ptr<const ex::VoidCatalogue>& c, bool flow, int cells) {
    if (!table || !o) return {};
    Entry& e = entry(key);
    if (!e.have.shapes && !e.reading && !e.bad) {
        const VoidTables::Asked asked = table(o, sigma, cells);
        e.have.coming = asked.coming ? asked.why : "", e.have.why = asked.coming ? "" : asked.why;
        e.file = asked.coming ? asked.file : "";
        if (asked.ready()) {
            struct Read {
                std::shared_ptr<const sh::Shapes> shapes;
                std::string why;
            };
            e.reading = true, e.have.coming = "reading the voids' walls";
            off_window(this, [file = asked.file, c, o] {
                Read r;
                try {
                    const auto tree = ex::tables::read_tree(file);
                    const auto lo = o->lo();
                    r.shapes = c ? sh::shapes(*c, tree) : sh::shapes(tree, {lo[0], lo[1], lo[2]});
                } catch (const std::exception& x) {
                    r.why = x.what();
                }
                return r;
            }, [key](VoidBasins& x, Read r) {
                const auto e = std::find_if(x.kept_.begin(), x.kept_.end(), [&](const Entry& k) { return k.key == key; });
                if (e == x.kept_.end()) return;
                e->reading = false, e->bad = !r.shapes, e->have.shapes = r.shapes, e->have.coming = "";
                e->have.why = r.shapes ? "" : r.why.empty() ? "their walls could not be read" : r.why;
                if (x.made) x.made();
            });
        }
    }
    if (flow && e.have.shapes && !e.have.flow && !e.moving && e.have.flow_why.empty()) {
        if (e.have.flow_why = ex::flow::flow_why(o.get()); e.have.flow_why.empty()) {
            struct Moves {
                std::vector<ex::Mat3> of;
                std::string why;
            };
            e.moving = true;
            off_window(this, [o, s = e.have.shapes] {
                Moves m;
                try {
                    const auto g = ex::flow::flow_grid(o);
                    if (g) m.of = sh::stretching(*s, *g);
                    else m.why = "no velocity";
                } catch (const std::exception& x) {
                    m.why = x.what();
                }
                return m;
            }, [key](VoidBasins& x, Moves m) {
                const auto e = std::find_if(x.kept_.begin(), x.kept_.end(), [&](const Entry& k) { return k.key == key; });
                if (e == x.kept_.end()) return;
                e->moving = false, e->have.flow_why = m.why.empty() && m.of.empty() ? "no velocity" : m.why;
                if (!m.of.empty()) e->have.flow = std::make_shared<const std::vector<ex::Mat3>>(std::move(m.of));
                if (x.made) x.made();
            });
        }
    }
    Have h = e.have;
    if (flow && e.moving) h.coming = "reading how the voids expand";
    return h;
}

void VoidBasins::try_again() {
    if (again) again();
    for (Entry& e : kept_) e.bad = false, e.have.flow_why.clear();
}

bool VoidBasins::busy() const {
    return std::any_of(kept_.begin(), kept_.end(), [](const Entry& e) { return e.reading || e.moving; });
}

bool VoidBasins::has(const sh::Shapes* s) const {
    return std::any_of(kept_.begin(), kept_.end(), [&](const Entry& e) { return e.have.shapes.get() == s; });
}

void VoidBasins::forget_but(const std::function<bool(const std::string&)>& wanted) {
    std::vector<std::string> files, kept;
    for (Entry& e : kept_) {
        if (e.file.empty()) continue;
        if (wanted(e.key)) kept.push_back(e.file);
        else files.push_back(std::exchange(e.file, "")), e.have.coming = "";
    }
    // (whoever listens comes back here: the list is read before)
    for (const std::string& f : files)
        if (forget && std::find(kept.begin(), kept.end(), f) == kept.end()) forget(f);
}

int64_t VoidBasins::held() const {
    int64_t n = 0;
    for (const Entry& e : kept_) n += e.have.shapes ? e.have.shapes->bytes() : 0;
    return n;
}

int64_t VoidBasins::let_go(const std::string& but) {
    const int64_t had = held();
    kept_.remove_if([&](const Entry& e) { return e.key != but && !e.reading && !e.moving; });
    return had - held();
}

}  // namespace lamina::app
