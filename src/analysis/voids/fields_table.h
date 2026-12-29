// The table 'lamina fields' writes (critical points, the Hessian's eigenvalues and the contrast and potential on the
// middle slices, the potential's maxima, the tidal frame at the voids), built or reused, for the tools that read it
// ('lamina fieldstats').
#pragma once
#include <string>

#include "../base/cli.h"
#include "../grids/grid_input.h"
#include "void_source.h"

namespace lamina {

struct FieldsRequest {
    std::string path, out, estimator;     // the output; the table (empty: next to the grids, else the cache folder)
    double box_mpc = 0, grad_threshold = 0.1;   // grad_threshold: config.GRADIENT_THRESHOLD
    bool tidal = false;
    CatalogueOptions o;
    InputOverrides ov;
};

// The options of 'lamina fields' beside -o and --threads: --tidal, --gradient-threshold, --force and the catalogue's.
void add_fields_options(po::options_description& opts, FieldsRequest& r);

// What is wrong with the request ('' when nothing), in lamina fields' words.
std::string fields_request_problem(const FieldsRequest& r);

// The table's file, built when no matching one is there (progress lines on stderr). Throws CatalogueRefused or
// std::exception.
std::string fields_table(const FieldsRequest& r);

}  // namespace lamina
