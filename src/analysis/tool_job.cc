// lamina job: the launcher's run jobs (jobs.h) worked out without the launcher: what a job's settings say it runs, the
// checks before it runs, its steps and its line in the queue. The Qt app uses jobs.h directly; this command is for
// scripts and for the tests that hold jobs.h to the launcher's Python (tests/py_lamina_jobs_test.py).
//   lamina job grids [--python PY] [--now TEXT] < specs.json      a Grids job: one spec object, or a list of them
//   lamina job pipeline [--python PY] [--now TEXT] < specs.json   a Pipeline job, the same way
//   lamina job custom [--python PY] [--now TEXT] < specs.json     a Custom job (the program on one snapshot file)
//   lamina job data [--python PY] < specs.json                    a Data job (downloads and merges)
//   lamina job plots [--python PY] [--now TEXT] < specs.json      a Plots job (the figure scripts over saved grids)
//   lamina job figure-sets                                        the Plots tab's figure table (figure_sets.json)
//   lamina job progress < texts.json                              the run panel's reading of output lines (jobrun.h)
//   lamina job queue < entries.json                               saved queue entries read back (jobqueue.h)
//   lamina job texts < requests.json                              the run tabs' words: wrapping, help, presets
#include <ctime>
#include <stdexcept>
#include <iostream>
#include <iterator>
#include <string>

#include "jobqueue.h"
#include "jobrun.h"
#include "launcher_text.h"
#include "jobs.h"
#include "proc.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace jb = jobs;
namespace json = boost::json;

const char* kUsage =
    "usage: lamina job grids|pipeline|custom|data|plots [--python PY] [--now TEXT] < SPEC.json\n\n"
    "A Grids, Pipeline, Custom, Data or Plots job as the launcher's tabs save it (one JSON object, or a list of them) read from stdin, and for\n"
    "each what the launcher works out from it, printed as one JSON list: the settings as kept, the checks before it\n"
    "runs, its command and steps (as shell lines too), the memory key its checks are kept under, its queue line, the\n"
    "Advanced overrides as shown and, for a slice stack, the stack's plan, checks and estimate; for a pipeline, per\n"
    "simulation its image plane on disk, the snapshots it would compute and its memory check; for a custom run, its\n"
    "program call and environment, the steps (the demo snapshot first when it is due) and its settings sidecar; for\n"
    "a data job, what is on disk and the download and merge steps still to do; for a plots job, the figure scripts\n"
    "it runs, their checks and steps. 'lamina job figure-sets' prints the Plots tab's table of figure sets;\n"
    "'lamina job progress' reads a JSON list of output texts (and numbers of seconds) and prints how the run panel\n"
    "reads each: its progress, the line as the log keeps it (and the clock texts); 'lamina job queue' reads a JSON\n"
    "list of saved queue entries and prints each as the Queue tab shows it (its line, tooltip and details);\n"
    "'lamina job texts' reads {wrap: [[text, width, hyphens]], shorten: [[text, width, lines]], first_sentence,\n"
    "plain_help, parse_help, tip_lines: [texts], tooltip: [[key, binary]], presets: [{spec, settings, planes}]} and\n"
    "prints the run tabs' words for each (launcher_text.h).\n\n"
    "  --python PY   the analysis Python the commands name (default: python3 on PATH)\n"
    "  --now TEXT    the time an exported script says it was exported at (default: now)";

json::array problems_json(const jb::Problems& ps) {
    json::array a;
    for (const auto& [lvl, msg] : ps) a.push_back(json::array{json::value(lvl), json::value(msg)});
    return a;
}

json::array steps_json(const std::vector<jb::Step>& steps) {
    json::array a;
    for (const auto& st : steps) a.push_back(st.to_json());
    return a;
}

json::array strs(const std::vector<std::string>& v) {
    json::array a;
    for (const auto& s : v) a.emplace_back(s);
    return a;
}

json::object grids_report(const json::object& d, const std::string& now) {
    const jb::RunSpec s = jb::RunSpec::from_dict(d);
    json::object r;
    r["dict"] = s.to_dict();
    r["memory_key"] = s.memory_key();
    r["problems"] = problems_json(s.problems());
    r["grid_gb"] = s.grid_gb();
    const auto [argv, env] = s.command();
    r["command"] = json::object{{"argv", strs(argv)}, {"env", env.to_json()}};
    r["shell_line"] = s.shell_line();
    const auto steps = s.steps();
    r["steps"] = steps_json(steps);
    r["script"] = jb::export_script(steps, s.summary(), nullptr, now);
    r["summary"] = s.summary();
    r["precision"] = jb::job_precision(s);
    r["favor"] = jb::job_favor(s);
    r["mixes"] = jb::job_mixes(s);
    r["partition"] = jb::job_partition(s);
    r["concurrency"] = jb::job_concurrency(s);
    r["memory_budget"] = jb::job_memory_budget(s);
    json::array refused;
    for (const auto& [k, why] : jb::advanced_refused(s)) refused.push_back(json::array{json::value(k), json::value(why)});
    r["advanced_refused"] = refused;
    r["advanced_rows"] = strs(jb::advanced_rows(s));
    r["advanced_text"] = jb::advanced_text(s);
    r["advanced_problems"] = problems_json(jb::advanced_problems(s));
    r["runs_on_text"] = jb::runs_on_text(s);
    r["runs_on_tip"] = jb::runs_on_tip(s);
    if (s.is_stack()) {
        json::array plan;
        for (const auto& row : s.stack_plan()) {
            json::object o{{"snap", row.snap}, {"dir", row.dir}, {"status", row.status}, {"left", row.left},
                           {"columns", row.columns}};
            plan.push_back(o);
        }
        r["stack_plan"] = plan;
        r["stack_bytes"] = s.stack_bytes();
        r["stack_slices_per_run"] = s.stack_slices_per_run();
        r["stack_run_bytes"] = s.stack_run_bytes();
        r["stack_problems"] = problems_json(s.stack_problems());
        r["stack_estimate"] = s.stack_estimate();
    }
    return r;
}

json::object pipeline_report(const json::object& d, const std::string& now) {
    const jb::PipelineSpec s = jb::PipelineSpec::from_dict(d);
    json::object r;
    r["dict"] = s.to_dict();
    r["memory_key"] = s.memory_key();
    r["problems"] = problems_json(s.problems());
    const auto [argv, env] = s.command();
    r["command"] = json::object{{"argv", strs(argv)}, {"env", env.to_json()}};
    const auto steps = s.steps();
    r["steps"] = steps_json(steps);
    r["script"] = jb::export_script(steps, s.summary(), nullptr, now);
    r["summary"] = s.summary();
    json::array sizes;
    for (const auto n : s.adaptive_sizes()) sizes.emplace_back(n);
    r["adaptive_sizes"] = sizes;
    r["plane_points"] = s.plane_points();
    r["advanced_text"] = jb::advanced_text(s);
    r["runs_on_text"] = jb::runs_on_text(s);
    // per simulation: the plane on disk, the snapshots the pipeline would compute, the memory check's step, the plan
    json::object per;
    for (const auto& sim : s.sims) {
        json::object o;
        const auto m = s.plane_matches(sim);
        o["plane_json"] = s.plane_json(sim);
        o["plane_matches"] = m ? json::value(*m) : json::value(nullptr);
        const auto [todo, total] = s.stale(sim);
        json::array t;
        for (const auto n : todo) t.emplace_back(n);
        o["stale"] = json::array{t, json::value(total)};
        o["check_step"] = s.check_step(sim, todo, s.nu).to_json();
        json::array groups;
        for (const auto& [n, snaps] : s.adaptive_groups(sim)) {
            json::array g;
            for (const auto x : snaps) g.emplace_back(x);
            groups.push_back(json::array{json::value(n), g});
        }
        o["adaptive_groups"] = groups;
        json::array planned;
        for (const int64_t snap : {4, 33, 99}) {
            const auto p = s.planned_nu(sim, snap);
            planned.push_back(p ? json::value(*p) : json::value(nullptr));
        }
        o["planned_nu_4_33_99"] = planned;
        per[sim] = o;
    }
    r["sims"] = per;
    return r;
}

json::object custom_report(const json::object& d, const std::string& now) {
    const jb::CustomSpec s = jb::CustomSpec::from_dict(d);
    json::object r;
    r["dict"] = s.to_dict();
    r["memory_key"] = s.memory_key();
    r["problems"] = problems_json(s.problems());
    r["command"] = strs(s.command());
    r["run_env"] = s.run_env().to_json();
    r["check_step"] = s.check_step().to_json();
    const auto steps = s.steps();
    r["steps"] = steps_json(steps);
    r["script"] = jb::export_script(steps, s.summary(), nullptr, now);
    r["summary"] = s.summary();
    r["output_root"] = s.output_root();
    r["demo_pending"] = s.demo_pending();
    r["sidecar"] = s.settings_sidecar();
    r["advanced_rows"] = strs(jb::advanced_rows(s));
    r["advanced_text"] = jb::advanced_text(s);
    r["runs_on_text"] = jb::runs_on_text(s);
    r["runs_on_tip"] = jb::runs_on_tip(s);
    return r;
}

json::object data_report(const json::object& d) {
    const jb::DataSpec s = jb::DataSpec::from_dict(d);
    json::object r;
    r["dict"] = s.to_dict();
    r["problems"] = problems_json(s.problems());
    r["steps"] = steps_json(s.steps());
    r["stale_partials"] = strs(s.stale_partials());
    const auto [raw, merged] = s.download_bytes();
    r["download_bytes"] = json::array{json::value(raw), json::value(merged)};
    r["summary"] = s.summary();
    json::array snaps;
    for (const auto n : jb::data_snapshots(s.sim_path())) snaps.emplace_back(n);
    r["data_snapshots"] = snaps;
    json::object states;
    for (const auto& [n, st] : s.todo().states)
        states[std::to_string(n)] = json::object{{"chunks", st.chunks}, {"merged", st.merged},
                                                 {"gc_chunks", st.gc_chunks}, {"gc_merged", st.gc_merged}};
    r["states"] = states;
    const jb::SimState w = jb::sim_state(s.sim_path());
    r["sim_state"] = json::object{{"tree_chunks", w.tree_chunks}, {"tree_merged", w.tree_merged},
                                  {"ics_raw", w.ics_raw}, {"ics_converted", w.ics_converted}};
    return r;
}

json::object plots_report(const json::object& d, const std::string& now) {
    const jb::PlotSpec s = jb::PlotSpec::from_dict(d);
    json::object r;
    r["dict"] = s.to_dict();
    r["problems"] = problems_json(s.problems());
    const auto steps = s.steps();
    r["steps"] = steps_json(steps);
    r["script"] = jb::export_script(steps, s.summary(), nullptr, now);
    r["summary"] = s.summary();
    r["plane_sidecars"] = strs(jb::plane_sidecars(s.sim_path()));
    return r;
}

}  // namespace

int run_job(int argc, char** argv) {
    // argv[0] is 'job'
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        std::cout << kUsage << std::endl;
        return argc < 2 ? 2 : 0;
    }
    const std::string kind = argv[1];
    jb::Places places;
    std::string now;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if ((a == "--python" || a == "--now") && i + 1 < argc) {
            (a == "--python" ? places.python : now) = argv[++i];
        } else {
            std::cerr << "lamina job: unknown option " << a << "\n" << kUsage << std::endl;
            return 2;
        }
    }
    if (now.empty()) {
        char buf[32];
        const std::time_t t = std::time(nullptr);
        std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M", std::localtime(&t));
        now = buf;
    }
    if (kind != "grids" && kind != "pipeline" && kind != "custom" && kind != "data" &&
        kind != "plots" && kind != "figure-sets" && kind != "progress" && kind != "queue" &&
        kind != "texts") {
        std::cerr << "lamina job: unknown job kind '" << kind << "' (grids, pipeline, custom, data, plots)" << std::endl;
        return 2;
    }
    if (const char* r = std::getenv("LAMINA_REPO"); r && *r) places.repo = r;
    else {
        const std::string self = self_exe_path();
        places.repo = self.empty() ? "." : self.substr(0, self.rfind('/'));
    }
    jb::set_places(places);
    if (kind == "figure-sets") {
        const auto& t = jb::figure_table();
        if (!t.error.empty()) {
            std::cerr << "lamina job: " << t.error << std::endl;
            return 1;
        }
        std::cout << read_text(jb::figure_table_path()) << std::flush;
        return 0;
    }
    const std::string text{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
    json::value in;
    try {
        in = parse_json(text);
    } catch (const std::exception& e) {
        std::cerr << "lamina job: stdin is not JSON: " << e.what() << std::endl;
        return 2;
    }
    json::array out;
    if (kind == "progress") {
        if (!in.is_array()) {
            std::cerr << "lamina job progress: stdin must be a JSON list" << std::endl;
            return 2;
        }
        for (const auto& v : in.as_array()) {
            if (v.is_string()) {
                const std::string t(v.as_string());
                out.push_back(json::object{{"info", jobrun::progress_json(jobrun::parse_progress(t))},
                                           {"strip", jobrun::strip_progress(t)},
                                           {"blank", jobrun::py_strip(jobrun::strip_progress(t)).empty()}});
            } else {
                const double sec = v.to_number<double>();
                out.push_back(json::array{json::value(jobrun::clock_text(sec)), json::value(jobrun::took_text(sec))});
            }
        }
        std::cout << py_json_dumps(out) << std::endl;
        return 0;
    }
    if (kind == "texts") {
        if (!in.is_object()) {
            std::cerr << "lamina job texts: stdin must be a JSON object" << std::endl;
            return 2;
        }
        namespace tx = texts;
        const json::object& r = in.as_object();
        auto list = [&](const char* key) -> json::array {
            const json::value* v = r.if_contains(key);
            return v && v->is_array() ? v->as_array() : json::array{};
        };
        auto str = [](const json::value& v) { return std::string(v.as_string()); };
        auto strs_of = [](const std::vector<std::string>& v) {
            json::array a;
            for (const auto& s : v) a.emplace_back(s);
            return a;
        };
        json::object o;
        json::array a;
        for (const auto& v : list("wrap"))
            a.push_back(strs_of(tx::wrap(str(v.at(0)), int(v.at(1).to_number<int64_t>()), v.at(2).as_bool())));
        o["wrap"] = a;
        a = {};
        for (const auto& v : list("shorten"))
            a.emplace_back(tx::shorten(str(v.at(0)), int(v.at(1).to_number<int64_t>()), int(v.at(2).to_number<int64_t>())));
        o["shorten"] = a;
        a = {};
        for (const auto& v : list("first_sentence")) a.emplace_back(tx::first_sentence(str(v)));
        o["first_sentence"] = a;
        a = {};
        for (const auto& v : list("plain_help")) a.emplace_back(tx::plain_help(str(v)));
        o["plain_help"] = a;
        a = {};
        for (const auto& v : list("parse_help")) {
            json::object h;
            for (const auto& [k, d] : tx::parse_help(str(v))) h[k] = d;
            a.push_back(h);
        }
        o["parse_help"] = a;
        a = {};
        for (const auto& v : list("tip_lines")) a.emplace_back(int64_t(tx::tip_lines(str(v))));
        o["tip_lines"] = a;
        a = {};
        for (const auto& v : list("tooltip"))
            a.push_back(json::array{json::value(tx::tooltip(str(v.at(0)), str(v.at(1)))),
                                    json::value(tx::short_tooltip(str(v.at(0)), str(v.at(1))))});
        o["tooltip"] = a;
        a = {};
        for (const auto& v : list("presets")) {
            const json::object& p = v.as_object();
            json::object spec = p.at("spec").as_object();
            std::vector<std::string> planes;
            for (const auto& pl : p.at("planes").as_array()) planes.push_back(str(pl));
            const auto changed = tx::apply_preset(spec, p.at("settings").as_object(), planes);
            a.push_back(json::object{{"spec", spec}, {"changed", strs_of(changed)},
                                     {"capture", tx::capture(p.at("spec").as_object())},
                                     {"names", strs_of(tx::preset_names(p.at("settings").as_object()))}});
        }
        o["presets"] = a;
        std::cout << py_json_dumps(o) << std::endl;
        return 0;
    }
    if (kind == "queue") {
        if (!in.is_array()) {
            std::cerr << "lamina job queue: stdin must be a JSON list" << std::endl;
            return 2;
        }
        std::vector<jobqueue::QueuedJob> read;
        json::array entries;
        for (const auto& v : in.as_array()) {
            json::object e;
            try {
                if (!v.is_object()) throw std::invalid_argument("not a dict");
                const jobqueue::QueuedJob j = jobqueue::QueuedJob::from_dict(v.as_object());
                read.push_back(j);
                e = {{"ok", true}, {"dict", j.to_dict()}, {"line", jobqueue::queue_line(j, read.size())},
                     {"tip", jobqueue::queue_tip(j)}, {"detail", jobqueue::queue_detail(j)}};
            } catch (const std::exception&) {
                e = {{"ok", false}};
            }
            entries.push_back(e);
        }
        const auto nw = jobqueue::next_waiting(read);
        json::object o{{"entries", entries}, {"counts", jobqueue::state_counts(read)}};
        o["next_waiting"] = nw ? json::value(int64_t(*nw)) : json::value(nullptr);
        std::cout << py_json_dumps(o) << std::endl;
        return 0;
    }
    auto one = [&](const json::value& v) -> bool {
        if (!v.is_object()) {
            std::cerr << "lamina job: a spec must be a JSON object" << std::endl;
            return false;
        }
        out.push_back(kind == "grids"      ? grids_report(v.as_object(), now)
                      : kind == "pipeline" ? pipeline_report(v.as_object(), now)
                      : kind == "custom"   ? custom_report(v.as_object(), now)
                      : kind == "plots"    ? plots_report(v.as_object(), now)
                                           : data_report(v.as_object()));
        return true;
    };
    if (in.is_array()) {
        for (const auto& v : in.as_array())
            if (!one(v)) return 2;
    } else if (!one(in)) {
        return 2;
    }
    std::cout << py_json_dumps(out) << std::endl;
    return 0;
}

}  // namespace lamina
