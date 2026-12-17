#ifndef OUTPUT_PLAN_H
#define OUTPUT_PLAN_H

/* '--list-outputs' (both binaries): the files a run will write, from its options alone, before any input is read. The
   drivers' disk check (lamina run's preflight, 'lamina diskplan') asks the binary instead of keeping a list of its
   own. KEEP IN STEP with writeOutputData (input_output.cc) and psPointEvalWriteOutputs (ps_point_eval.cc):
   tests/output_plan_check.sh compares the plan with the files real runs write, name by name and byte by byte.

   One line per file on stdout, then one total:
       OUTPUT-PLAN <bytes> <suffix> <values per cell> <cells> sure|maybe [why]
       OUTPUT-PLAN-ROUTE velocity-gradient face|per-tet|none
       OUTPUT-PLAN-TOTAL <bytes> <files>
   'maybe' marks a file the run may leave out (the caustic strata, found only in the data) or whose size is an estimate
   (a text format, a '--grid-window' whose box comes from the input, the per-stream point records); the total counts
   every listed file, so it is an upper bound wherever a line says 'maybe'. */

#include <cstdint>
#include <string>
#include <vector>

#include "user_options.h"

struct OutputPlanFile
{
    std::string suffix;      // appended to the output name, e.g. '.a_den'
    size_t      values = 0;  // per cell ('.pts_*': per point; the per-stream records: per stream)
    uint64_t    cells = 0;   // cells, points or stream records the file holds
    uint64_t    bytes = 0;   // the file's size in bytes
    bool        sure = true; // false: the run may leave it out, or its size is an estimate (why)
    std::string why;
};

// the files, in the order writeOutputData writes them
std::vector<OutputPlanFile> outputPlan(User_options const &userOptions);

// the 'OUTPUT-PLAN' lines on stdout (above)
void printOutputPlan(User_options const &userOptions);

#endif
