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
#include "sim_jobs.h"

namespace lamina::jobqueue {

namespace json = boost::json;

inline const char* const kKinds[] = {"data", "grids", "pipeline", "plots", "custom"};   // JOB_KINDS
bool known_kind(const std::string& kind);         // JOB_KINDS, and the app's own: voids, columns, ..., the simulations (sim_jobs.h)
bool heavy_kind(const std::string& kind);         // HEAVY_KINDS and the simulations: never started next to another DTFE run

// The Runs tab's 'Make missing files…' (the Qt app only): lamina voids on one run's density grid, its catalogue in the
// analysis cache's lamina folder, where Explore reads it (the launcher queues a Plots job of the Python pipeline's
// 'voidcat' set instead).
struct VoidsJob {
    std::string data_root, sim, method = "ps", prefix, density, cache_dir;
    int64_t snap = 0;
    template <class F>
    static void each_option(F&& f) {
        f("data_root", &VoidsJob::data_root);
        f("sim", &VoidsJob::sim);
        f("snap", &VoidsJob::snap);
        f("method", &VoidsJob::method);
        f("prefix", &VoidsJob::prefix);
        f("density", &VoidsJob::density);
        f("cache_dir", &VoidsJob::cache_dir);
    }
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
    template <class F>
    static void each_option(F&& f) {
        f("path", &ColumnsJob::path);
        f("fields", &ColumnsJob::fields);
    }
    static ColumnsJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// The Runs tab's 'Make missing files…': lamina meanfield on one PS-DTFE output written before the pipeline wrote
// them itself (MEAN_FIELD_GRIDS), so Explore and the analysis read them instead of computing them; and lamina tng-fields
struct MeanFieldJob {
    std::string root, title;           // the output '<dir>/<prefix>'; the run's name for the queue
    std::string extra;                 // the optional fields too (lamina meanfield --extra; '' none)
    bool defaults = true;              // the default four (false: --no-defaults, only the extras)
    std::string tng;                   // TNG's own fields beside them (lamina tng-fields --fields; '' none)
    template <class F>
    static void each_option(F&& f) {
        f("root", &MeanFieldJob::root);
        f("title", &MeanFieldJob::title);
        f("extra", &MeanFieldJob::extra, jobs::kWhenSet);
        f("defaults", &MeanFieldJob::defaults, jobs::kWhenSet);
        f("tng", &MeanFieldJob::tng, jobs::kWhenSet);
    }
    static MeanFieldJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// The Runs tab's 'Make missing files…': for an output written before the pipeline made them (or with COARSE_GRIDS /
// BRICK_GRIDS off), lamina coarse (the 512^3 / 256^3 copies Explore previews and the 3D view read) and lamina bricks
// (the density and velocity as 32^3 bricks: z-planes without a whole-file read), leaving kKeepFreeBytes (util.h) free
struct CopiesJob {
    std::string root, title;           // the output '<dir>/<prefix>'; the run's name for the queue
    bool coarse = true, bricks = true;
    template <class F>
    static void each_option(F&& f) {
        f("root", &CopiesJob::root);
        f("title", &CopiesJob::title);
        f("coarse", &CopiesJob::coarse);
        f("bricks", &CopiesJob::bricks);
    }
    static CopiesJob from_dict(const json::object& d);
    json::object to_dict() const;
    std::vector<jobs::Step> steps() const;
    jobs::Problems problems() const;
    std::string summary() const;
};

// What Explore's presets read besides the grids ('Make missing files…', and 'Missing…' beside a menu of presets): lamina
// explore tables on one output, and the tessellation kept for its zooms
struct TablesJob {
    std::string root, title;           // the output '<dir>/<prefix>'; the run's name for the queue
    std::string data_root;             // the data folder: the other snapshots of its run
    std::string tables;                // 'lamina explore tables' words
    std::string ics;                   // the initial conditions chosen in Explore ('' the output's own)
    bool tessellation = false;         // lamina explore keep-tessellation, in 'tess_folder' ('' beside the data)
    std::string tess_folder;
    template <class F>
    static void each_option(F&& f) {
        f("root", &TablesJob::root);
        f("title", &TablesJob::title);
        f("data_root", &TablesJob::data_root);
        f("tables", &TablesJob::tables);
        f("ics", &TablesJob::ics, jobs::kWhenSet);
        f("tessellation", &TablesJob::tessellation, jobs::kWhenSet);
        f("tess_folder", &TablesJob::tess_folder, jobs::kWhenSet);
    }
    static TablesJob from_dict(const json::object& d);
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
    void expect(const std::vector<jobs::Coming>& coming) { if (plots_) plots_->coming = coming; }
    const VoidsJob* voids() const { return voids_ ? &*voids_ : nullptr; }
    const ColumnsJob* columns() const { return columns_ ? &*columns_ : nullptr; }
    const MeanFieldJob* meanfield() const { return meanfield_ ? &*meanfield_ : nullptr; }
    const CopiesJob* copies() const { return copies_ ? &*copies_ : nullptr; }
    const TablesJob* tables() const { return tables_ ? &*tables_ : nullptr; }
    const simjobs::SimJob* sim() const { return sim_.get(); }             // twin, zoom, quijote

private:
    std::string kind_;
    std::shared_ptr<jobs::JobSpec> run_;
    std::optional<jobs::DataSpec> data_;
    std::optional<jobs::PlotSpec> plots_;
    std::optional<VoidsJob> voids_;
    std::optional<ColumnsJob> columns_;
    std::optional<MeanFieldJob> meanfield_;
    std::optional<CopiesJob> copies_;
    std::optional<TablesJob> tables_;
    std::shared_ptr<const simjobs::SimJob> sim_;
};

// what a Data, Grids or Pipeline job puts on the disk that a figure set may need (settings that cannot be read: nothing)
std::vector<jobs::Coming> will_make(const Built& b);
std::vector<jobs::Coming> will_make(const std::string& kind, const json::value& spec);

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
std::string queue_tip(const QueuedJob& j);                 // what its row leaves out: the settings under More
std::string queue_detail(const QueuedJob& j, const std::vector<jobs::Coming>& before = {});      // the pane under the list; before: by the jobs above it
std::string state_counts(const std::vector<QueuedJob>& q);   // '2 done, 1 failed' (first-seen order)
std::string check_icon(const std::string& level);         // CHECK_ICON ('✖  ', '⚠  ', ...)

std::vector<QueuedJob> restore(const json::value& saved);  // the settings' list; entries that cannot be read are dropped
json::array save(const std::vector<QueuedJob>& q);

}  // namespace lamina::jobqueue
