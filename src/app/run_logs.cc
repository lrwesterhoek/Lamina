#include "run_logs.h"

#include <chrono>
#include <map>
#include <mutex>

#include "../analysis/base/util.h"

namespace lamina::app {

namespace {
struct Reading {
    RunRecords records;
    double when = -1e9;
};
struct Readings {
    std::mutex lock, reading;                      // (reading: held by the thread that reads)
    std::string of;                                // the folders looked through
    Reading last;
};
Readings& readings() {
    static auto* const r = new Readings;           // (never destroyed: a thread may outlive main)
    return *r;
}
double seconds_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string folders_text(const std::string& root, const std::vector<std::string>& dirs) {
    std::string out = root;
    for (const auto& d : dirs) out += "\x1f" + d;
    return out;
}
Reading last_of(const std::string& folders) {
    Readings& r = readings();
    const std::lock_guard<std::mutex> l(r.lock);
    return r.of == folders ? r.last : Reading();
}
}  // namespace

RunRecords RunLogs::last(const std::string& root, const std::vector<std::string>& dirs) { return last_of(folders_text(root, dirs)).records; }

double RunLogs::age(const std::string& root, const std::vector<std::string>& dirs) { return seconds_now() - last_of(folders_text(root, dirs)).when; }

RunRecords RunLogs::read(const std::string& root, const std::vector<std::string>& dirs, double max_age) {
    Readings& r = readings();
    const std::string folders = folders_text(root, dirs);
    const std::lock_guard<std::mutex> alone(r.reading);
    if (const Reading had = last_of(folders); had.records && seconds_now() - had.when <= max_age) return had.records;
    const double when = seconds_now();
    auto records = std::make_shared<const std::vector<runlog::RunRecord>>(runlog::scan_runs(root, dirs));
    if (!RememberedOnly::left()) {                 // (a header that is still to be read: it is not the whole list)
        const std::lock_guard<std::mutex> l(r.lock);
        r.of = folders;
        r.last = {records, when};
    }
    return records;
}

bool RunLogs::differ(const RunRecords& a, const RunRecords& b) {
    if (!a || !b || a->size() != b->size()) return a != b;
    for (size_t i = 0; i < a->size(); i++)
        if ((*a)[i].to_json() != (*b)[i].to_json()) return true;
    return false;
}

}  // namespace lamina::app
