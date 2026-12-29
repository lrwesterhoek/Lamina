// Two box sets that start from the same fields in two universes (lamina box-set --pair): what changes between the boxes of one
// seed. A pair shares its cosmic variance, so the scatter of a change between the pairs is far smaller than that between the
// boxes themselves.
#pragma once
#include <cmath>
#include <string>
#include <vector>

#include "set_model.h"

namespace lamina {

// The mean over the boxes of a quantity measured in each, and the error of that mean from the scatter between them.
struct MeanErr {
    double mean = NAN, err = NAN, scatter = NAN;
};
MeanErr over_boxes(const std::vector<double>& v);
// the error of a number that every box together gives, from its values with one box left out at a time (jackknife)
double left_out_error(const std::vector<double>& without_one);

// One output of a set and of the set it is paired with, at one smoothing: the tables of the boxes both have, seed by seed
struct PairedTables {
    std::string population, profiles, voids, streams;          // (streams: '' where they were not counted)
};
struct SetPair {
    std::vector<long> seeds;
    std::vector<PairedTables> of, with;                // the set's boxes, and its partner's
    SetModel model, model_with;
    double z = 0, z_with = 0, sigma_mpc = 0;           // (redshifts as the sets' settings name them)
    std::string match;                                 // growth or redshift: what the two outputs have in common
    std::string folder_with;
};
// The change from the partner to the set, as fractions, with its error from the scatter between the pairs, written to
// 'out' (format lamina-box-set-pairs-1); returns the main numbers as a line of the log.
std::string compare_sets(const SetPair& p, const std::string& out);

}  // namespace lamina
