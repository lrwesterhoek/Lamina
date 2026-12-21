#include "halo_branches.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include <omp.h>

namespace lamina {

BranchSet walk_branches(const SubLinkTrees& trees, int64_t snap, const std::vector<int64_t>& subfind, double min_ratio,
                        bool want_m200m) {
    const size_t n = subfind.size();
    BranchSet b;
    b.found.assign(n, 0);
    b.snap.resize(n);
    b.mass.resize(n);
    b.mergers.resize(n);
    if (want_m200m) b.m200m.resize(n);
    std::vector<int64_t> raw;
    for (int64_t s : subfind)
        if (s >= 0) raw.push_back(snap * kSubLinkRawFactor + s);
    const auto nodes = trees.find(raw);
    std::map<int, std::vector<std::pair<size_t, int64_t>>> by_chunk;   // chunk -> (asked index, row)
    for (size_t q = 0; q < n; q++) {
        if (subfind[q] < 0) continue;
        const auto it = nodes.find(snap * kSubLinkRawFactor + subfind[q]);
        if (it != nodes.end()) by_chunk[it->second.chunk].push_back({q, it->second.row});
    }
    std::vector<std::string> cols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum", "SubhaloMass"};
    if (want_m200m) cols.insert(cols.end(), {"Group_M_Mean200", "FirstSubhaloInFOFGroupID"});
    for (const auto& entry : by_chunk) {      // no structured binding: clang cannot capture one in OpenMP
        const int chunk = entry.first;
        const auto& list = entry.second;
        const int64_t rows = trees.chunk_rows(chunk);
        const SubLinkTrees::Rows R = trees.read_rows(chunk, 0, rows, cols);
        const auto& sid = R.at("SubhaloID").i;
        const auto& fprog = R.at("FirstProgenitorID").i;
        const auto& nprog = R.at("NextProgenitorID").i;
        const auto& snapn = R.at("SnapNum").i;
        const auto& mass = R.at("SubhaloMass").f;
        const std::vector<double>* gm200 = want_m200m ? &R.at("Group_M_Mean200").f : nullptr;
        const std::vector<int64_t>* first_sub = want_m200m ? &R.at("FirstSubhaloInFOFGroupID").i : nullptr;
        auto prog_row = [&](int64_t r, int64_t id) { return r + (id - sid[size_t(r)]); };
        // the largest mass along each row's main branch (the latest snapshot among equal masses) and its snapshot:
        // progenitors are stored after their descendant (depth first), so from the last row up
        std::vector<double> peak(static_cast<size_t>(rows));
        std::vector<int64_t> peak_snap(static_cast<size_t>(rows));
        for (int64_t r = rows - 1; r >= 0; r--) {
            peak[size_t(r)] = mass[size_t(r)];
            peak_snap[size_t(r)] = snapn[size_t(r)];
            const int64_t p = fprog[size_t(r)];
            if (p == -1) continue;
            const int64_t pr = prog_row(r, p);
            if (pr <= r || pr >= rows) throw std::runtime_error("a SubLink main-progenitor link leaves its tree (chunk " +
                                                                std::to_string(chunk) + ", row " + std::to_string(r) + ")");
            if (!(mass[size_t(r)] >= peak[size_t(pr)])) {
                peak[size_t(r)] = peak[size_t(pr)];
                peak_snap[size_t(r)] = peak_snap[size_t(pr)];
            }
        }
        std::vector<std::string> errors(list.size());
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t t = 0; t < list.size(); t++) {
            const auto [q, row] = list[t];
            std::vector<int64_t>& bs = b.snap[q];
            std::vector<double>& bm = b.mass[q];
            std::map<int64_t, double> main_at;
            for (int64_t r = row;;) {
                bs.push_back(snapn[size_t(r)]);
                bm.push_back(mass[size_t(r)]);
                if (gm200)
                    b.m200m[q].push_back((*first_sub)[size_t(r)] == sid[size_t(r)] ? (*gm200)[size_t(r)] : std::nan(""));
                main_at[snapn[size_t(r)]] = mass[size_t(r)];
                const int64_t p = fprog[size_t(r)];
                if (p == -1) break;
                r = prog_row(r, p);
            }
            for (int64_t r = row;;) {
                const int64_t p = fprog[size_t(r)];
                if (p == -1) break;
                const int64_t pr = prog_row(r, p);
                for (int64_t s = nprog[size_t(pr)], k = 0; s != -1; k++) {
                    const int64_t srow = prog_row(r, s);
                    if (srow <= r || srow >= rows || k > rows) {
                        errors[t] = "a SubLink next-progenitor link leaves its tree (chunk " + std::to_string(chunk) + ")";
                        break;
                    }
                    const auto it = main_at.find(peak_snap[size_t(srow)]);
                    const double m_main = it != main_at.end() ? it->second : mass[size_t(pr)];
                    const double ratio = m_main > 0 ? peak[size_t(srow)] / m_main : std::nan("");
                    if (std::isfinite(ratio) && ratio >= min_ratio) b.mergers[q].push_back({snapn[size_t(r)], ratio});
                    s = nprog[size_t(srow)];
                }
                r = pr;
            }
            b.found[q] = 1;
        }
        for (const std::string& e : errors)
            if (!e.empty()) throw std::runtime_error(e);
    }
    return b;
}

double accretion_rate(const std::vector<double>& lna, const std::vector<double>& m, double lna0, double dlna) {
    const size_t L = std::min(lna.size(), m.size());
    if (L == 0 || !(m[0] > 0)) return std::nan("");
    const double target_lna = lna0 - dlna;
    size_t j = 1;
    while (j < L && lna[j] > target_lna) j++;
    if (!(j < L && m[j] > 0 && m[j - 1] > 0)) return std::nan("");
    const double t = (lna[j - 1] - target_lna) / (lna[j - 1] - lna[j]);
    const double lm = std::log(m[j - 1]) + t * (std::log(m[j]) - std::log(m[j - 1]));
    return (std::log(m[0]) - lm) / dlna;
}

}  // namespace lamina
