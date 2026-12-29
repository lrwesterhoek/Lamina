// The same universe with another cosmology, at the same stage: two runs from the same initial conditions, and which of their
// outputs have had as much linear growth since the start, each in its own cosmology (a universe without dark energy gets
// there at an earlier redshift).
#pragma once
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "explore_data.h"

namespace lamina::explore {

inline constexpr double kEqualGrowth = 0.02;          // growth this close is equal

struct GrowthMatch {
    std::shared_ptr<const OutputSet> out;             // null: none, and why, in a few words
    double off = 0;                                   // its growth over the other's, less 1
    std::string why;
};

// The matches, by root, of all the outputs of o's run: outputs of another run with the same box, particles, program and
// initial conditions in another cosmology, with a grid that can be compared and all of 'fields'. Reads dmo.json files,
// headers and some rows of the initial conditions ('stop' ends it).
std::map<std::string, GrowthMatch> growth_matches(const std::shared_ptr<const OutputSet>& o,
                                                  const std::vector<std::shared_ptr<const OutputSet>>& all,
                                                  const std::vector<std::string>& fields, const std::atomic<bool>& stop);

// Whether two files of initial conditions have the same particles in the same places: 64 of them, compared by their IDs
// (rows in another order: looked for in part of the second file); nullopt: it cannot tell. 'box' in Mpc
std::optional<bool> same_starts(const std::string& a, const std::string& b, double box, const std::atomic<bool>& stop);

}  // namespace lamina::explore
