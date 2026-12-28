// The run logs of the data folder (runlog::scan_runs), read in threads and kept for all who can use them some seconds
// old: the job tabs' estimates and the tables of the runs. Never read on the window's thread.
#pragma once
#include <string>
#include <vector>

#include "shown_job.h"

namespace lamina::app {

class RunLogs {
public:
    static RunRecords last(const std::string& root, const std::vector<std::string>& dirs);        // null: not read yet
    static double age(const std::string& root, const std::vector<std::string>& dirs);             // ... in seconds
    // read again when the last reading is older than max_age (one thread at a time, the others take what it read)
    static RunRecords read(const std::string& root, const std::vector<std::string>& dirs, double max_age);
    static bool differ(const RunRecords& a, const RunRecords& b);
};

}  // namespace lamina::app
