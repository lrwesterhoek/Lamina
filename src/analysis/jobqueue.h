// The launcher's queue without Qt: a job frozen when it is queued (its settings, not its commands: those are worked
// out when it starts), its line and details in the Queue tab, the queue as the settings keep it. The Qt app's run
// panel runs it; tests/reference/gui/runspec.py (QueuedJob) and app_run.py (the queue) do the same until the app replaces them,
// and tests/py_lamina_jobrun_test.py holds the two to the same queue.
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "jobs.h"

namespace lamina::jobqueue {

namespace json = boost::json;

inline const char* const kKinds[] = {"data", "grids", "pipeline", "plots", "custom"};   // JOB_KINDS
bool known_kind(const std::string& kind);         // JOB_KINDS, and the app's own voids kind
bool heavy_kind(const std::string& kind);         // HEAVY_KINDS: never started next to another DTFE run

// The Runs tab's 'Build void catalogue' (the Qt app only): lamina voids on one run's density grid, its catalogue in the
// analysis cache's lamina folder, where Explore reads it (the launcher queues a Plots job of the Python pipeline's
// 'voidcat' set instead).
struct VoidsJob {
    std::string data_root, sim, method = "ps", prefix, density, cache_dir;
    int64_t snap = 0;
    static VoidsJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// Explore's 'Make column copy' (choice 43): lamina columns on a slice stack, so its cuts at fixed u read fast
struct ColumnsJob {
    std::string path;                  // the stack's folder
    std::vector<std::string> fields;   // empty: all it holds
    static ColumnsJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// The Runs tab's 'Write mean-field grids': lamina meanfield on one PS-DTFE output written before the pipeline wrote
// them itself (MEAN_FIELD_GRIDS), so Explore and the analysis read them instead of computing them
struct MeanFieldJob {
    std::string root, title;           // the output '<dir>/<prefix>'; the run's name for the queue
    std::string extra;                 // the optional fields too (lamina meanfield --extra; '' none)
    bool defaults = true;              // the default four (false: --no-defaults, only the extras)
    static MeanFieldJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// One job of any kind built from its settings.
class Built {
public:
    static Built of(const std::string& kind, const json::object& spec);   // throws std::exception on bad settings
    const std::string& kind() const { return kind_; }
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;                   // job_summary
    json::object to_dict() const;
    std::string advanced_text() const;             // '' for a Data or Plots job
    const jobs::JobSpec* run_spec() const { return run_.get(); }          // Grids, Pipeline, Custom
    const jobs::DataSpec* data() const { return data_ ? &*data_ : nullptr; }
    const jobs::PlotSpec* plots() const { return plots_ ? &*plots_ : nullptr; }
    const VoidsJob* voids() const { return voids_ ? &*voids_ : nullptr; }
    const ColumnsJob* columns() const { return columns_ ? &*columns_ : nullptr; }
    const MeanFieldJob* meanfield() const { return meanfield_ ? &*meanfield_ : nullptr; }

private:
    std::string kind_;
    std::shared_ptr<jobs::JobSpec> run_;
    std::optional<jobs::DataSpec> data_;
    std::optional<jobs::PlotSpec> plots_;
    std::optional<VoidsJob> voids_;
    std::optional<ColumnsJob> columns_;
    std::optional<MeanFieldJob> meanfield_;
};

struct QueuedJob {
    std::string kind;
    json::value spec;                  // the settings as queued (a dict; anything else cannot be built)
    std::string title, state = "waiting", note;
    static QueuedJob of(const Built& b);
    static QueuedJob from_dict(const json::object& d);   // a saved entry; throws std::invalid_argument
    json::object to_dict() const;
    Built build() const;               // throws on unreadable settings
};

std::optional<size_t> next_waiting(const std::vector<QueuedJob>& q);
std::string state_icon(const std::string& state);         // QUEUE_ICON
std::string queued_advanced(const QueuedJob& j);          // its Advanced settings on one line, '' for none
std::string queue_line(const QueuedJob& j, size_t k);     // the Queue list's row (k from 1)
std::string queue_tip(const QueuedJob& j);
std::string queue_detail(const QueuedJob& j);             // the pane under the list
std::string state_counts(const std::vector<QueuedJob>& q);   // '2 done, 1 failed' (first-seen order)
std::string check_icon(const std::string& level);         // CHECK_ICON ('✖  ', '⚠  ', ...)

std::vector<QueuedJob> restore(const json::value& saved);  // the settings' list; entries that cannot be read are dropped
json::array save(const std::vector<QueuedJob>& q);

}  // namespace lamina::jobqueue
