// SubLink merger trees, as dtfelib/trees.py's TreeSet reads them: the tree_extended.N.hdf5 chunks of a simulation, or
// the merged combined_tree_extended.hdf5 ('lamina merge --trees', whose floats are h-free: each such dataset's
// divided_by_h attribute restores the raw TNG units, ckpc/h and 1e10 Msun/h). A subhalo is found by its
// SubhaloIDRaw = SnapNum * 10^12 + SubfindID; a link (FirstProgenitorID) is followed by row arithmetic within its tree,
// whose rows are stored together.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace lamina {

constexpr int64_t kSubLinkRawFactor = 1'000'000'000'000;   // SubhaloIDRaw = SnapNum * 10^12 + SubfindID

class SubLinkTrees {
public:
    // The folder of the trees of the simulation folder 'sim_root' ('Merger Trees/', else
    // 'postprocessing/trees/SubLink/', the first that holds them). Throws std::runtime_error naming both.
    static std::string find_dir(const std::string& sim_root);

    // The chunks of 'dir' (the merged file when there is one, else tree_extended.N.hdf5 by N). Throws when none.
    explicit SubLinkTrees(const std::string& dir);
    const std::vector<std::string>& paths() const { return paths_; }

    struct Node {
        int chunk = -1;
        int64_t row = -1;
    };
    // The node of each of 'raw_ids' that is in the trees (the first in chunk order, as TreeSet.find).
    std::unordered_map<int64_t, Node> find(const std::vector<int64_t>& raw_ids) const;

    // Every tree subhalo at 'snap' with SubhaloMass >= min_mass (TreeSet.positions_at): SubfindID, SubhaloPos (ckpc/h)
    // and SubhaloMass, in chunk and row order. Throws std::out_of_range when the trees have no subhalo at 'snap'.
    struct Pool {
        std::vector<int64_t> subfind_id;
        std::vector<std::array<double, 3>> pos_ckpc_h;
        std::vector<double> mass;
    };
    Pool positions_at(int64_t snap, double min_mass) const;

    // The main progenitor branch of a node, from it back in time: SnapNum and SubhaloPos (ckpc/h).
    struct Branch {
        std::vector<int64_t> snap;
        std::vector<std::array<double, 3>> pos;
    };
    Branch main_branch(const Node& node) const;

    // TreeSet.subhalos_at(snap, n=n) (central_only, by SubhaloMass): the SubfindIDs of the n most massive FoF centrals at
    // 'snap', the largest first (equal masses: the later tree row first). Empty when the trees have subhalos at 'snap' but
    // no central; throws std::out_of_range when they have none at all.
    std::vector<int64_t> subhalos_at(int64_t snap, int64_t n) const;

    // Columns of every tree subhalo at 'snap', in chunk and row order, all as float64 (floats times divided_by_h where a
    // merged file has it, so raw TNG units; integers exactly, as the trees' IDs stay below 2^53): name -> values
    // (row-major, 'width' per row). Throws std::out_of_range when the trees have no subhalo at 'snap' and
    // std::runtime_error naming a column a chunk does not have.
    struct SnapColumns {
        int64_t n = 0;
        std::map<std::string, std::vector<double>> v;
        std::map<std::string, int64_t> width;
    };
    SnapColumns columns_at(int64_t snap, const std::vector<std::string>& names) const;

    // Rows [lo, lo + n) of a chunk's columns, as TreeSet._read gives them: integers as int64, floats as double (times
    // divided_by_h where a merged file has it). f32: stored as float32 without that factor, the case where numpy goes on
    // computing in float32.
    struct Rows {
        int64_t lo = 0, n = 0;
        struct Col {
            bool is_float = false, f32 = false;
            int64_t width = 1;
            std::vector<int64_t> i;
            std::vector<double> f;
        };
        std::map<std::string, Col> cols;
        const Col& at(const std::string& name) const;   // throws std::out_of_range when not read
        bool holds(int64_t row) const { return row >= lo && row < lo + n; }
    };
    // Throws std::runtime_error naming a column the chunk does not have.
    Rows read_rows(int chunk, int64_t lo, int64_t n, const std::vector<std::string>& names) const;
    int64_t chunk_rows(int chunk) const;
    // The rows of a node's subtree (it and all its progenitors, stored together after it, depth first) as [lo, lo + n):
    // from LastProgenitorID when the trees have it, else the whole chunk.
    std::pair<int64_t, int64_t> subtree_rows(const Node& node) const;

private:
    std::vector<std::string> paths_;
};

}  // namespace lamina
