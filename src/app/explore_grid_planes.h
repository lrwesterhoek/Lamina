// The planes of values that the panels of a figure grid show: read, smoothed, cut to a part or laid about a place, and kept for
// the next picture.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_nested.h"
#include "../analysis/base/util.h"
#include "../analysis/explore/vector_field.h"
#include "explore_grid_request.h"
#include "../env_knobs.h"

namespace lamina::app {

std::array<int, 2> rest_of(int axis, int dim);

// a hi-res panel at least twice the tile: its block means by the whole factor first, so the tile shows the plane's
// mean, not every n-th pixel (the partial edge blocks averaged as the map's are; a
// mask's maximum). 'img' rows x cols.
void shrink(std::vector<double>& img, int64_t& rows, int64_t& cols, int TW, int TH, bool mask);

// a plane (n0 x n1, rows the first axis) turned into a picture's rows, y up from the first row or ('flip') down
std::vector<double> turned(const std::vector<double>& plane, int64_t n0, int64_t n1, bool flip);

// What the figure's panels were made from, kept for the next picture: a change of one panel (of the colours, the range,
// the contour lines' detail) makes again only what depends on it, and panels of one plane (a nested zoom's steps) read
// and smooth it once. Shared with a saved picture's thread; the longest unused goes first. A key begins with the kind of
// thing it names (plane|, range|, tile|, rgb|, lines|), always of one type.
class GridMemo {
public:
    template <class T>
    std::shared_ptr<const T> get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        const auto it = at_.find(key);
        if (it == at_.end()) return nullptr;
        kept_.splice(kept_.begin(), kept_, it->second);
        return std::static_pointer_cast<const T>(it->second->what);
    }
    template <class T>
    std::shared_ptr<const T> put(const std::string& key, std::shared_ptr<const T> what, size_t bytes) {
        std::lock_guard<std::mutex> l(m_);
        static const bool off = Env::flag("LAMINA_NO_GRID_MEMO");
        if (off) return what;
        if (const auto it = at_.find(key); it != at_.end()) drop(it->second);
        kept_.push_front({key, what, int64_t(bytes + key.size()) + 256});
        at_[key] = kept_.begin();
        total_ += kept_.front().bytes;
        while (double(total_) > most() && !kept_.empty()) drop(std::prev(kept_.end()));
        return what;
    }
    void cap(bool on);
    double room();
    int64_t held();
    int64_t clear();

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const void> what;
        int64_t bytes = 0;
    };
    double most() const { return std::min(capped_ ? 2e8 : 2e9, lamina::physical_memory_bytes() / 32.0); }
    void drop(std::list<Entry>::iterator it);
    std::mutex m_;
    std::list<Entry> kept_;                          // the last used first
    std::map<std::string, std::list<Entry>::iterator> at_;
    int64_t total_ = 0;
    bool capped_ = false;                            // a job runs: little is kept (the picture's tiles, some planes)
};

extern GridMemo& g_grid_memo;
// what the last pictures' panels were made from is kept for the next one: let go of it (the bytes); 'on': keep little
int64_t grid_memo_held();
int64_t drop_grid_memo();
void cap_grid_memo(bool on);

// a panel's plane of values, as read and smoothed, or a square cut from one
struct PanelPlane {
    std::string id;                                  // its own, never given again: what is made from it goes by it
    std::shared_ptr<const std::vector<double>> v;    // n0 x n1 (rows the first rest axis)
    int64_t n0 = 0, n1 = 0;
    std::array<double, 4> ext{0, 1, 0, 1};           // (a stack's plane: its extent, Mpc)
    bool finite = false, positive = false;           // a finite value; one above zero
    std::shared_ptr<const explore::VectorField> vectors;  // the vectors whose lengths the values are (a panel of vectors)
    std::shared_ptr<const void> of;                  // what its key names by address, kept from being another's
};

std::shared_ptr<const PanelPlane> keep_plane(const std::string& key, std::shared_ptr<const std::vector<double>> v,
                                             int64_t n0, int64_t n1, const std::array<double, 4>& ext,
                                             std::shared_ptr<const void> of,
                                             std::shared_ptr<const explore::VectorField> vectors = {});

std::shared_ptr<const std::vector<double>> held(std::vector<double>&& v);

// numbers and names as one key (a number to its last bit)
std::string key_of(std::initializer_list<double> x);

std::string address(const void* p);
bool folds(const GridPanelSpec& p);              // a difference panel of where matter has folded, not of a ratio

// a value of a difference panel as the readout says it
std::string difference_text(const GridPanelSpec& p, double v);

// some of a plane's cells (rows from..to, columns from..to)
std::shared_ptr<const PanelPlane> cropped(const PanelPlane& from, const explore::Cells& c);

// The part of a plane between 'w' (rows from..to, columns from..to, in its cells) as it lies: whole cells as they are
// ('cells' says which); edges inside cells: the cells in points of which a whole number fits between them, or 1024
std::shared_ptr<const PanelPlane> part_plane(const PanelPlane& from, const std::array<double, 4>& w,
                                             std::optional<explore::Cells>& cells);

// Cells of a plane about a panel's own place: along both axes 'count' of them from 'start' on (in cells, below 0 and past
// its end too), 'step' apart. Past an edge a periodic plane goes on at its other side, another has no values. 'frame' is
// taken off its vectors
struct CellsAbout {
    std::array<double, 2> start{0, 0}, step{1, 1};
    std::array<int64_t, 2> count{0, 0};
    bool wraps = true;
    std::array<double, 2> frame{0, 0};
};

std::shared_ptr<const PanelPlane> plane_about(const PanelPlane& from, const CellsAbout& c);

// A panel's whole plane as found for a picture, or what stands in its place until it is
struct FoundPanel {
    std::shared_ptr<const PanelPlane> pl;            // (null: nothing yet)
    std::array<double, 4> ext{0, 1, 0, 1};           // its extent (Mpc; cells without a box)
    std::shared_ptr<const PanelPlane> level;         // the plane that its line of another field is of
    bool hires = false;                              // of the map's slice stack
    GridColours cube;                                // the whole cube's range
    // '' itself; 'coarse': its coarse copy's plane; 'before': what its cell showed in the picture before; 'nothing'
    std::string stand_in;
    bool range_waits = false;                        // drawn in its slice's colours until the cube's range is there
};

std::array<double, 4> plane_box(const explore::OutputSet& o, int axis);

// whether it shows a square about a place of its own
bool has_place(const GridRequest& q, const GridPanelSpec& p);

// its cell along the slice's axis (a difference panel's: of the coarser of the two grids)
int64_t panel_index(const GridRequest& q, const GridPanelSpec& p);

// a panel's own output, and for a difference the other one: as panels of their grids' planes
std::vector<GridPanelSpec> of_outputs(const GridPanelSpec& p);

// what a plane of a panel's output's grid is kept by
std::string grid_plane_key(const GridRequest& q, const GridPanelSpec& p, int64_t idx);

// A panel's plane, as read and smoothed, and its whole cube's range. 'plane': given the plane before its range is
// looked for (without it a mean-field derivative's plane comes with its range: one pass over the velocity grid)
FoundPanel find_panel(const GridRequest& q, const GridPanelSpec& p, const std::function<void(const FoundPanel&)>& plane = {});

}  // namespace lamina::app
