#include "sublink.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <unordered_set>

#include <hdf5.h>

#include "h5util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr hsize_t kBlock = hsize_t(1) << 22;   // rows read at a time when a column is streamed

// One column of a chunk: its dataset, rows, width (values per row) and the divided_by_h factor of a merged file.
struct Column {
    h5::Id d;
    hsize_t rows = 0, width = 1;
    bool has_factor = false, f32 = false;
    double factor = 1.0;
};

Column open_column(hid_t file, const std::string& name) {
    Column c;
    if (!h5::is_dataset(file, name)) throw std::runtime_error("no dataset " + name);
    c.d = h5::open_dataset(file, name);
    const h5::Shape s = h5::shape_of(c.d);
    c.rows = s.rows();
    c.width = s.row_elems();
    const h5::Id t = h5::type_of(c.d);
    c.f32 = h5::is_float(t) && h5::type_size(t) == 4;
    if (h5::has_attr(c.d, "divided_by_h")) {
        const std::vector<double> f = h5::attr_doubles(c.d, "divided_by_h");
        if (!f.empty()) {
            c.has_factor = true;
            c.factor = f[0];
        }
    }
    return c;
}

std::vector<int64_t> read_i64(const Column& c, hsize_t lo, hsize_t n) {
    std::vector<int64_t> v(size_t(n * c.width));
    if (n) h5::read_rows(c.d, lo, n, H5T_NATIVE_INT64, v.data());
    return v;
}

// Floats as TreeSet._raw gives them: the stored values, times divided_by_h where the file has it (in float64).
std::vector<double> read_f64(const Column& c, hsize_t lo, hsize_t n) {
    std::vector<double> v(size_t(n * c.width));
    if (n) h5::read_rows(c.d, lo, n, H5T_NATIVE_DOUBLE, v.data());
    if (c.has_factor)
        for (double& x : v) x *= c.factor;
    return v;
}

int64_t chunk_number(const fs::path& p) {
    const std::string stem = p.stem().generic_string();   // tree_extended.N
    const size_t dot = stem.rfind('.');
    if (dot == std::string::npos) return -1;
    const std::string part = stem.substr(dot + 1);
    if (part.empty() || !std::all_of(part.begin(), part.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) return -1;
    return std::stoll(part);
}

bool holds_trees(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    if (fs::exists(dir / "combined_tree_extended.hdf5", ec)) return true;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (n.rfind("tree_extended.", 0) == 0 && e.path().extension() == ".hdf5") return true;
    }
    return false;
}

}  // namespace

std::string SubLinkTrees::find_dir(const std::string& sim_root) {
    const fs::path root(sim_root);
    for (const fs::path& cand : {root / "Merger Trees", root / "postprocessing" / "trees" / "SubLink"})
        if (holds_trees(cand)) return cand.generic_string();
    throw std::runtime_error("no SubLink tree_extended.*.hdf5 (or combined_tree_extended.hdf5) found under " +
                             root.generic_string() + " (looked in 'Merger Trees/' and 'postprocessing/trees/SubLink/')");
}

SubLinkTrees::SubLinkTrees(const std::string& dir) {
    const fs::path d(dir);
    std::error_code ec;
    if (fs::exists(d / "combined_tree_extended.hdf5", ec)) {
        paths_.push_back((d / "combined_tree_extended.hdf5").generic_string());
        return;
    }
    std::vector<std::pair<int64_t, std::string>> found;
    for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (n.rfind("tree_extended.", 0) != 0 || e.path().extension() != ".hdf5") continue;
        const int64_t k = chunk_number(e.path());
        if (k >= 0) found.emplace_back(k, e.path().generic_string());
    }
    std::sort(found.begin(), found.end());
    for (auto& f : found) paths_.push_back(f.second);
    if (paths_.empty()) throw std::runtime_error("no SubLink tree files in " + dir);
}

std::unordered_map<int64_t, SubLinkTrees::Node> SubLinkTrees::find(const std::vector<int64_t>& raw_ids) const {
    std::unordered_map<int64_t, Node> out;
    const std::unordered_set<int64_t> want(raw_ids.begin(), raw_ids.end());
    for (size_t c = 0; c < paths_.size() && out.size() < want.size(); c++) {
        const h5::Id f = h5::open_file(paths_[c]);
        const Column col = open_column(f, "SubhaloIDRaw");
        for (hsize_t lo = 0; lo < col.rows && out.size() < want.size(); lo += kBlock) {
            const hsize_t n = std::min(kBlock, col.rows - lo);
            const std::vector<int64_t> ids = read_i64(col, lo, n);
            for (hsize_t i = 0; i < n; i++)
                if (want.count(ids[i]) && !out.count(ids[i])) out[ids[i]] = Node{int(c), int64_t(lo + i)};
        }
    }
    return out;
}

SubLinkTrees::Pool SubLinkTrees::positions_at(int64_t snap, double min_mass) const {
    Pool p;
    bool any = false;
    for (const std::string& path : paths_) {
        const h5::Id f = h5::open_file(path);
        const Column sn = open_column(f, "SnapNum");
        const Column mass = open_column(f, "SubhaloMass");
        const Column sid = open_column(f, "SubfindID");
        const Column pos = open_column(f, "SubhaloPos");
        // as TreeSet: a float32 mass column compared with the float32 of min_mass (numpy), a restored one in float64
        const bool cmp32 = mass.f32 && !mass.has_factor;
        const float min32 = float(min_mass);
        for (hsize_t lo = 0; lo < sn.rows; lo += kBlock) {
            const hsize_t n = std::min(kBlock, sn.rows - lo);
            const std::vector<int64_t> s = read_i64(sn, lo, n);
            std::vector<hsize_t> rows;
            for (hsize_t i = 0; i < n; i++)
                if (s[i] == snap) rows.push_back(i);
            if (rows.empty()) continue;
            any = true;
            const std::vector<double> m = read_f64(mass, lo, n);
            const std::vector<int64_t> id = read_i64(sid, lo, n);
            const std::vector<double> x = read_f64(pos, lo, n);
            for (hsize_t i : rows) {
                const bool keep = cmp32 ? float(m[i]) >= min32 : m[i] >= min_mass;
                if (!keep) continue;
                p.subfind_id.push_back(id[i]);
                p.pos_ckpc_h.push_back({x[3 * i], x[3 * i + 1], x[3 * i + 2]});
                p.mass.push_back(m[i]);
            }
        }
    }
    if (!any) throw std::out_of_range("no subhalos at snapshot " + std::to_string(snap) + " in the trees");
    return p;
}

SubLinkTrees::Branch SubLinkTrees::main_branch(const Node& node) const {
    const h5::Id f = h5::open_file(paths_.at(size_t(node.chunk)));
    const Column sid = open_column(f, "SubhaloID");
    const Column fprog = open_column(f, "FirstProgenitorID");
    // the walk: r -> r + (FirstProgenitorID - SubhaloID), over a window of rows read at a time
    constexpr hsize_t kWin = 512;
    hsize_t wlo = 0, wn = 0;
    std::vector<int64_t> ws, wf;
    std::vector<int64_t> rows{node.row};
    int64_t r = node.row;
    for (int hop = 0;; hop++) {
        if (r < 0 || hsize_t(r) >= sid.rows || hop > 1'000'000)
            throw std::runtime_error("a SubLink main branch left its tree (row " + std::to_string(r) + ")");
        if (hsize_t(r) < wlo || hsize_t(r) >= wlo + wn) {
            wlo = hsize_t(r);
            wn = std::min(kWin, sid.rows - wlo);
            ws = read_i64(sid, wlo, wn);
            wf = read_i64(fprog, wlo, wn);
        }
        const int64_t nxt = wf[size_t(hsize_t(r) - wlo)];
        if (nxt == -1) break;
        r = r + (nxt - ws[size_t(hsize_t(r) - wlo)]);
        rows.push_back(r);
    }
    Branch b;
    const Column sn = open_column(f, "SnapNum");
    const Column pos = open_column(f, "SubhaloPos");
    const auto [lo_it, hi_it] = std::minmax_element(rows.begin(), rows.end());
    const hsize_t lo = hsize_t(*lo_it), span = hsize_t(*hi_it) - lo + 1;
    if (span <= std::max<hsize_t>(4096, 8 * rows.size())) {   // the usual case: the branch's rows lie together
        const std::vector<int64_t> s = read_i64(sn, lo, span);
        const std::vector<double> x = read_f64(pos, lo, span);
        for (int64_t q : rows) {
            const size_t i = size_t(hsize_t(q) - lo);
            b.snap.push_back(s[i]);
            b.pos.push_back({x[3 * i], x[3 * i + 1], x[3 * i + 2]});
        }
    } else {
        for (int64_t q : rows) {
            const std::vector<int64_t> s = read_i64(sn, hsize_t(q), 1);
            const std::vector<double> x = read_f64(pos, hsize_t(q), 1);
            b.snap.push_back(s[0]);
            b.pos.push_back({x[0], x[1], x[2]});
        }
    }
    return b;
}

std::vector<int64_t> SubLinkTrees::subhalos_at(int64_t snap, int64_t n) const {
    struct Entry {
        double v;
        int64_t sid, order;
    };
    std::vector<Entry> all;
    bool any = false;
    int64_t order = 0;
    for (const std::string& path : paths_) {
        const h5::Id f = h5::open_file(path);
        const Column sn = open_column(f, "SnapNum");
        const Column fof = open_column(f, "FirstSubhaloInFOFGroupID");
        const Column id = open_column(f, "SubhaloID");
        const Column mass = open_column(f, "SubhaloMass");
        const Column sub = open_column(f, "SubfindID");
        for (hsize_t lo = 0; lo < sn.rows; lo += kBlock) {
            const hsize_t m = std::min(kBlock, sn.rows - lo);
            const std::vector<int64_t> s = read_i64(sn, lo, m);
            std::vector<hsize_t> rows;
            for (hsize_t i = 0; i < m; i++)
                if (s[i] == snap) rows.push_back(i);
            if (rows.empty()) continue;
            any = true;
            const std::vector<int64_t> a = read_i64(fof, lo, m), b = read_i64(id, lo, m), sf = read_i64(sub, lo, m);
            const std::vector<double> v = read_f64(mass, lo, m);
            for (hsize_t i : rows)
                if (a[i] == b[i]) all.push_back({v[i], sf[i], order++});
        }
    }
    if (!any) throw std::out_of_range("no subhalos at snapshot " + std::to_string(snap) + " in the trees");
    // np.argsort(values)[::-1]: ascending (NaN last), then reversed
    std::sort(all.begin(), all.end(), [](const Entry& x, const Entry& y) {
        const bool xn = std::isnan(x.v), yn = std::isnan(y.v);
        if (xn != yn) return yn;
        if (!xn && x.v != y.v) return x.v < y.v;
        return x.order < y.order;
    });
    std::vector<int64_t> out;
    for (auto it = all.rbegin(); it != all.rend() && int64_t(out.size()) < n; ++it) out.push_back(it->sid);
    return out;
}

SubLinkTrees::SnapColumns SubLinkTrees::columns_at(int64_t snap, const std::vector<std::string>& names) const {
    SnapColumns out;
    bool any = false;
    for (const std::string& path : paths_) {
        const h5::Id f = h5::open_file(path);
        const Column sn = open_column(f, "SnapNum");
        std::vector<Column> cols;
        for (const std::string& name : names) {
            try {
                cols.push_back(open_column(f, name));
            } catch (const std::runtime_error&) {
                throw std::runtime_error("no " + name + " in the trees (" + path + ")");
            }
            if (cols.back().rows != sn.rows)
                throw std::runtime_error(path + ": " + name + " has " + std::to_string(cols.back().rows) + " rows, SnapNum " +
                                         std::to_string(sn.rows));
            out.width[name] = int64_t(cols.back().width);
        }
        for (hsize_t lo = 0; lo < sn.rows; lo += kBlock) {
            const hsize_t m = std::min(kBlock, sn.rows - lo);
            const std::vector<int64_t> s = read_i64(sn, lo, m);
            std::vector<hsize_t> rows;
            for (hsize_t i = 0; i < m; i++)
                if (s[i] == snap) rows.push_back(i);
            if (rows.empty()) continue;
            any = true;
            for (size_t c = 0; c < cols.size(); c++) {
                const std::vector<double> v = read_f64(cols[c], lo, m);
                const size_t w = size_t(cols[c].width);
                std::vector<double>& dst = out.v[names[c]];
                for (hsize_t i : rows) dst.insert(dst.end(), v.begin() + long(i * w), v.begin() + long((i + 1) * w));
            }
            out.n += int64_t(rows.size());
        }
    }
    if (!any) throw std::out_of_range("no subhalos at snapshot " + std::to_string(snap) + " in the trees");
    return out;
}

const SubLinkTrees::Rows::Col& SubLinkTrees::Rows::at(const std::string& name) const {
    const auto it = cols.find(name);
    if (it == cols.end()) throw std::out_of_range("tree column " + name + " was not read");
    return it->second;
}

SubLinkTrees::Rows SubLinkTrees::read_rows(int chunk, int64_t lo, int64_t n, const std::vector<std::string>& names) const {
    const std::string& path = paths_.at(size_t(chunk));
    const h5::Id f = h5::open_file(path);
    Rows r;
    r.lo = lo;
    r.n = n;
    for (const std::string& name : names) {
        if (r.cols.count(name)) continue;
        Column c;
        try {
            c = open_column(f, name);
        } catch (const std::exception&) {
            throw std::runtime_error("no " + name + " in the trees (" + path + ")");
        }
        if (lo < 0 || n < 0 || hsize_t(lo + n) > c.rows)
            throw std::runtime_error("rows " + std::to_string(lo) + ".." + std::to_string(lo + n) + " outside " + name +
                                     " of " + path);
        Rows::Col col;
        col.is_float = h5::is_float(h5::type_of(c.d));
        col.f32 = c.f32 && !c.has_factor;
        col.width = int64_t(c.width);
        if (col.is_float) col.f = read_f64(c, hsize_t(lo), hsize_t(n));
        else col.i = read_i64(c, hsize_t(lo), hsize_t(n));
        r.cols.emplace(name, std::move(col));
    }
    return r;
}

int64_t SubLinkTrees::chunk_rows(int chunk) const {
    const h5::Id f = h5::open_file(paths_.at(size_t(chunk)));
    return int64_t(open_column(f, "SubhaloID").rows);
}

std::pair<int64_t, int64_t> SubLinkTrees::subtree_rows(const Node& node) const {
    const h5::Id f = h5::open_file(paths_.at(size_t(node.chunk)));
    const Column sid = open_column(f, "SubhaloID");
    const int64_t rows = int64_t(sid.rows);
    if (h5::is_dataset(f, "LastProgenitorID")) {
        const Column last = open_column(f, "LastProgenitorID");
        const int64_t a = read_i64(sid, hsize_t(node.row), 1).at(0), b = read_i64(last, hsize_t(node.row), 1).at(0);
        const int64_t n = b - a + 1;
        if (n >= 1 && node.row + n <= rows) return {node.row, n};
    }
    return {0, rows};
}

}  // namespace lamina
