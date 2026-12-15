// A client of PS-DTFE / DTFE '--serve' (src/CGAL_triangulation/ps_serve.cc), as python/dtfelib/estimator.py speaks to it:
// the program is started on the snapshot with stdin/stdout as the protocol channel and its log in a file, greets with
// "DTFESRV2" and what it holds, and answers each request of n points with the '.pts_*' arrays. The answers are the
// batch '--sample-points' ones, bit for bit; the velocities are left in the program's units (the caller scales them).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "proc.h"

namespace lamina {

struct QueryServerOptions {
    std::string binary, snapshot, log_path;   // log_path: the program's stderr (truncated at the start)
    std::string lagrangian_input, tessellation_cache, run_mode, mpc_unit;   // '' = left out (mpc_unit as passed)
    bool periodic = true, caustics = false, velocity_gradient = false, progress = false;
    bool flat_mesh = false;                    // '--flat-mesh' (with a tessellation cache): partitions from their flat meshes
    int input_type = 105, verbose = 0, partition = 0;
    std::string padding;                       // '--padding' value ('' = left out)
    std::vector<std::string> options;          // passed through at the end
};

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

private:
    std::runtime_error failure(const std::string& what);
    void read_or_fail(void* buf, size_t n, const char* what);
    void skip(uint64_t bytes);
    Child proc_;
    std::string workdir_;
    int log_fd_ = -1;
    bool closed_ = true;
};

}  // namespace lamina
