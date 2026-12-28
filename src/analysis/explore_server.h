// The Explore tab's tessellation server (tests/reference/gui/explore_server.py ServerMixin and the point zoom of
// explore_zoom.py), Qt-free: the query server's options for an output (server_kwargs), the Tessellation group's line
// (tessellation_text, tess_quick), the progress of a build from its log (_poll_build), why a load failed
// (failure_reason), the answer to a click (_answered: the streams at a point) and the point zoom (choice 34: every
// pixel the mean of 2 x 2 points, as thick as the map's slab like the exact zoom (33), evaluated in chunks so only the
// pixels' fields are held, never the per-stream rows of millions of points).
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "explore_zoom.h"
#include "query_client.h"

namespace lamina::explore {

inline constexpr const char* kTessBuildText = "Build";
inline constexpr const char* kTessLoadText = "Load";
inline constexpr const char* kTessUnloadText = "Unload";
inline constexpr const char* kTessCancelText = "Cancel";

std::string commas_text(int64_t v);              // f'{v:,}'

// What the Tessellation group chose for an output: its snapshot and ICs (chosen by hand, else found), the folders of
// the settings ('cache_dir': this folder instead), a split forced by a test (0: the binary's)
struct ServerInputs {
    std::string repo, snapshot, ics, cache_dir;
    std::vector<std::string> ic_roots;
    TessFolders folders;
    int partition = 0;
    bool flat_mesh = true;                   // LAMINA_FLAT_MESH != 0
};
struct ServerPlan {
    std::optional<ServerSettings> kw;        // grids.server_settings (nullopt: no snapshot known)
    std::string problem;                     // ics_problem ('' when it can start)
    std::string cache_dir;
    QueryServerOptions opts;                 // ServerMixin.server_kwargs as the query client takes them
    std::vector<std::string> env;            // the program's environment (LAMINA_GPU=auto over ours)
    bool ok() const { return kw && problem.empty(); }
    QueryServerOptions options() const;      // opts with env (valid while this plan lives)
};
ServerPlan server_plan(const OutputSet& o, const ServerInputs& in);
// the folder's tessellation this plan's server would load
TessState tess_state(const ServerPlan& p);
// built already, or small enough to build in memory: loaded without asking (ServerMixin.tess_quick)
bool tess_quick(const ServerPlan& p, double ram_bytes = 0);
bool tess_quick(const ServerPlan& p, const TessState& now, double ram_bytes = 0);          // (its state asked for already)
// Building a plan's tessellation, as run_times.h keeps its time; record_build adds one that built all of it ('before':
// what was there)
times::Timing build_work(const ServerPlan& p);
void record_build(const ServerPlan& p, const TessState& before, double seconds, double peak_gb = 0);
// the size of the cache this plan's server fills, from an empty folder (GB of files)
double cache_need_gb(const ServerPlan& p, const ServerCost& cost);
// the group's line while nothing runs on the output (ServerMixin.tessellation_text)
std::string tessellation_text(const ServerPlan& p, double ram_bytes = 0);
std::string tessellation_text(const ServerPlan& p, const TessState& now, double ram_bytes = 0);
std::string loaded_text(const QueryServer& s);       // 'N vertices'
// a load's or build's line from its log so far (ServerMixin._poll_build)
std::string build_progress(const std::string& log_tail, double elapsed, bool ready);
// the one line on why the tessellation did not load or answer (explore_server.failure_reason)
std::string failure_reason(const std::string& text);

// ---- a click: the streams at a point (ServerMixin._answered)
struct ClickAnswer {
    std::string title;                       // rich text: '<b>(x, y, z) Mpc</b>: 3 streams · ρ/ρ̄ = … · σ = …'
    std::vector<std::array<std::string, 5>> rows;   // stream, ρ/ρ̄, v, |v|, came from q
};
ClickAnswer click_answer(const std::vector<double>& x, const PointFields& f);
// point i's mass-weighted mean velocity over its streams, sum rho_s v_s / sum rho_s (choice 45; the server's own
// 'velocity' is the plain stream mean under PS-DTFE rules, its dispersion already about this mean); false when the
// answer has no per-stream rows or no mass there
bool mass_velocity(const PointFields& f, size_t i, int dim, double* out);

// ---- the point zoom
inline constexpr int64_t kPointZoomMax = int64_t(4096) * 4096;     // points per zoom (a 4096² hi-res slice's)
struct PointZoomPlan {
    int dim = 3, axis = 2;
    std::array<int, 2> rest{0, 1};
    int64_t n0 = 1, n1 = 1, k = 1, i0 = 0;  // the pixels (square: choice 31), the slab's cells from i0
    int sub = 2;                             // points per pixel along each side (34); 1 when that would pass the cap
    std::array<double, 2> e0{0, 0}, e1{0, 0};  // the region evaluated (Mpc): the dragged one, square pixels about its centre
    std::vector<double> along;               // the slab's cell centres along the axis (Mpc)
    std::string note;                        // why it cannot be made ('' when it can)
    std::string thinned;                     // what the cap took away ('' when nothing)
    uint64_t points() const { return uint64_t(n0 * sub) * uint64_t(n1 * sub) * uint64_t(k); }
};
// 'sub' 2 (choice 34) or 1 (explore_zoom._point_zoom's one point per pixel)
PointZoomPlan point_zoom_plan(const OutputSet& o, const ZoomRegion& z, int sub = 2);
// evaluate it on the server: every pixel the plain mean of its sub x sub points (density, gradients, streams, scalar);
// the velocity mass-weighted (choice 45: each point's sum rho_s v_s / sum rho_s, the pixel's sum rho V / sum rho) and the
// dispersion the pixel's mass-weighted second moment about that mean (the points' own dispersions plus their spread);
// the fold class OR-ed (a caustic through any of its points marks the pixel).
// In requests of about kPartSeconds each; 'progress(done, total)' between them, false cancels (throws "cancelled").
// 'coarse': given a first picture of the region, of at most kCoarsePoints points on pixels spread evenly over it (the
// whole zoom's values there), where the zoom has several times as many. 'between': called where no request is out, so
// that another one may go to the server
struct PointZoomCalls {
    std::function<bool(uint64_t, uint64_t)> progress;
    std::function<void(ZoomFields)> coarse;
    std::function<void()> between;
};
inline constexpr double kPartSeconds = 0.15;
inline constexpr uint64_t kCoarsePoints = uint64_t(1) << 17;
ZoomFields point_zoom_eval(const PointZoomPlan& p, QueryServer& s, const PointZoomCalls& calls = {});

}  // namespace lamina::explore
