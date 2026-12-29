// The void abundance of a radius sample (catalog.void_abundance / void_dn_dlnr): n(> R) and dn/dlnR per Mpc^3 with
// their Poisson errors, for lamina population and lamina convergence.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "figstats.h"

namespace lamina {

// catalog.void_abundance: n(> R) per Mpc^3 at each radius, its Poisson error and the counts (finite radii only)
struct Abundance {
    std::vector<double> n, err;
    std::vector<int64_t> count;
};
inline Abundance void_abundance(const std::vector<double>& r, double box, const std::vector<double>& radii) {
    Abundance a;
    const double vol = std::pow(box, 3.0);
    for (double R : radii) {
        int64_t c = 0;
        for (double x : r) c += std::isfinite(x) && x > R;
        a.count.push_back(c);
        a.n.push_back(double(c) / vol);
        a.err.push_back(std::sqrt(double(c)) / vol);
    }
    return a;
}

// catalog.void_dn_dlnr: counts / (V dlnR) per bin, its Poisson error and the counts
inline Abundance void_dn_dlnr(const std::vector<double>& r, double box, const std::vector<double>& edges) {
    Abundance a;
    a.count = figstats::histogram(r, edges);
    const double vol = std::pow(box, 3.0);
    for (size_t i = 0; i + 1 < edges.size(); i++) {
        const double dln = std::log(edges[i + 1] / edges[i]);
        a.n.push_back(double(a.count[i]) / (vol * dln));
        a.err.push_back(std::sqrt(double(a.count[i])) / (vol * dln));
    }
    return a;
}

}  // namespace lamina
