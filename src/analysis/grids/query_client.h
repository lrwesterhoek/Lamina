// A client of PS-DTFE / DTFE '--serve' (src/CGAL_triangulation/ps_serve.cc), as python/dtfelib/estimator.py speaks to it:
// the program is started on the snapshot with stdin/stdout as the protocol channel and its log in a file, greets with
// "DTFESRV2" and what it holds, and answers each request of n points with the '.pts_*' arrays. The answers are the
// batch '--sample-points' ones, bit for bit; the velocities are left in the program's units (the caller scales them).
#pragma once
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../base/proc.h"

namespace lamina {

struct QueryServerOptions {
    std::string binary, snapshot, log_path;   // log_path: the program's stderr (truncated at the start)
    std::string lagrangian_input, tessellation_cache, run_mode, mpc_unit;   // '' = left out (mpc_unit as passed)
    bool periodic = true, caustics = false, velocity_gradient = false, progress = false;
    bool flat_mesh = false;                    // '--flat-mesh' (with a tessellation cache): partitions from their flat meshes
    int input_type = 105, verbose = 0, partition = 0;
    std::string padding;                       // '--padding' value ('' = left out)
    std::vector<std::string> options;          // passed through at the end
    // ---- Explore's query server (dtfelib.Estimator's other arguments)
    bool phase_space = true;                   // false: a standard DTFE binary (its default --padding 15)
    int dim = 3;                               // 2: a 2D build (points of two coordinates)
    bool per_stream = false, per_stream_ids = false, density_gradient = false, scalars = false;
    bool lagrangian_positions = false;         // '--ps-per-stream-lagrangian'
    std::string scalar_dataset;
    int resident = -1, max_concurrent = -1;    // -1: left out
    std::vector<int> partitions;               // per axis (overrides 'partition')
    bool peculiar = true;                      // evaluate(): velocities scaled by the snapshot's sqrt(a)
    std::function<void(int)> on_spawn;         // the program's pid, once started (a long build can be killed)
};

// Every field at a set of points (dtfelib.PointFields), dimension 'dim': per point density, velocity (dim),
// dispersion (packed symmetric tensor: 6 or 3), streams; caustic, the density / velocity gradients
// ([d][j] = dv_j/dx_d), the scalar(s) when the server has them; the per-stream rows (point i owns offsets[i] ..
// offsets[i+1], densest stream first) when it was started with per_stream.
struct PointFields {
    int dim = 3;
    uint64_t n = 0;
    std::vector<double> density, velocity, dispersion, density_gradient, velocity_gradient, scalar;
    std::vector<int32_t> streams, caustic;
    std::vector<uint64_t> offsets, stream_ids;
    std::vector<double> stream_density, stream_velocity, stream_density_gradient, stream_scalar, stream_lagrangian;
    bool has_caustic = false, has_velocity_gradient = false, has_density_gradient = false, has_scalar = false;
    bool per_stream = false, has_ids = false, has_lagrangian = false;
    uint32_t n_scalar = 0;
};

// the program's command line, with 'workdir' its work folder (dtfelib.Estimator's order)
std::vector<std::string> server_command(const QueryServerOptions& o, const std::string& workdir);

// One section of a reply, in chunks of points: the per-point arrays the stack tool reads.
enum class ReplyPart { Density, Velocity, Dispersion, Streams, Caustic, VelocityGradient };

class QueryServer {
public:
    // Starts the server and reads its greeting; throws std::runtime_error with dtfelib's message (the command and the
    // log's last 25 lines) when it does not come up, and Interrupted on a Ctrl-C.
    explicit QueryServer(const QueryServerOptions& o);
    ~QueryServer();
    void close();

    std::vector<std::string> command;
    uint32_t flags = 0, n_scalar = 0, n_partitions = 1, resident = 1;
    uint64_t n_vertices = 0;
    double region[6] = {0, 0, 0, 0, 0, 0};

    // Request n points: 'fill(i0, count, xyz)' writes points i0.. as x y z doubles; each reply array is handed to
    // 'take(part, data, i0, count)' in chunks (doubles, or int32 for streams and caustic; vectors and tensors with
    // their components per point). Throws std::runtime_error (a failed or rejected request) or Interrupted.
    void query(uint64_t n, const std::function<void(uint64_t, uint64_t, double*)>& fill,
               const std::function<void(ReplyPart, const void*, uint64_t, uint64_t)>& take);
    // dtfelib.Estimator.__call__: every field at the n points 'pts' (n x dim coordinates), velocities scaled
    // (peculiar), the per-stream rows too
    PointFields evaluate(const std::vector<double>& pts);
    // ... in two halves: the request handed over, its answer read (one at a time; the caller is free while the server works)
    void ask(const std::vector<double>& pts);
    // 'places' false: without the streams' vertices and initial places (gigabytes where there are thousands of streams)
    PointFields answer(bool places = true);
    int dim = 3;
    bool phase_space = true;
    double scale_factor = 1.0;                 // the snapshot's a (Header/Time) for evaluate(); 1 without one
    bool running();                            // the program is still alive
    int pid() const;

private:
    std::runtime_error failure(const std::string& what);
    void read_or_fail(void* buf, size_t n, const char* what);
    void skip(uint64_t bytes);
    Child proc_;
    std::string workdir_;
    int log_fd_ = -1;
    uint64_t asked_ = 0;                       // the points of the request whose answer is still to be read
    bool closed_ = true;
};

}  // namespace lamina
