#include "query_client.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

#include "util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

constexpr char kHello[] = "DTFESRV2";
constexpr char kReply[] = "DTFEPTS1";
constexpr char kError[] = "DTFEERR1";

// handshake flag bits (ps_serve.cc, protocol version 2)
enum : uint32_t {
    F_PS = 1u << 0, F_PER_STREAM = 1u << 1, F_IDS = 1u << 2, F_DEN_GRAD = 1u << 3, F_VEL_GRAD = 1u << 4,
    F_CAUSTIC = 1u << 5, F_SCALAR = 1u << 8, F_LAGRANGIAN = 1u << 9, F_DIM2 = 1u << 11
};

constexpr uint64_t kChunk = uint64_t(1) << 18;     // points per chunk of a request or a reply array

// Python's repr() of a bytes object
std::string py_bytes_repr(const std::string& b) {
    const bool dq = b.find('\'') != std::string::npos && b.find('"') == std::string::npos;
    const char q = dq ? '"' : '\'';
    std::string out = "b";
    out += q;
    for (unsigned char c : b) {
        if (c == '\\') out += "\\\\";
        else if (c == (unsigned char)q) out += std::string("\\") + char(q);
        else if (c == '\t') out += "\\t";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c < 32 || c >= 127) {
            char h[8];
            std::snprintf(h, sizeof h, "\\x%02x", c);
            out += h;
        } else {
            out += char(c);
        }
    }
    out += q;
    return out;
}

std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (c == '\n' || c == '\r') {
            out.push_back(cur);
            cur.clear();
            if (c == '\r' && i + 1 < s.size() && s[i + 1] == '\n') i++;
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string make_workdir() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string(t && *t ? t : "/tmp");
    while (tmpl.size() > 1 && tmpl.back() == '/') tmpl.pop_back();
    tmpl += "/dtfe-serve-XXXXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back(0);
    if (!mkdtemp(buf.data())) throw std::runtime_error(std::string("cannot make a work folder: ") + std::strerror(errno));
    return buf.data();
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); i++) s += (i ? " " : "") + v[i];
    return s;
}

}  // namespace

QueryServer::QueryServer(const QueryServerOptions& o) {
    workdir_ = make_workdir();
    std::vector<std::string>& cmd = command;
    cmd = {o.binary, o.snapshot, workdir_ + "/serve", "--serve", "--input-format", std::to_string(o.input_type),
           "--verbose", std::to_string(o.verbose)};
    if (!o.run_mode.empty()) cmd.insert(cmd.end(), {"--run-mode", o.run_mode});
    if (o.periodic) cmd.push_back("--periodic");
    if (!o.mpc_unit.empty()) cmd.insert(cmd.end(), {"--mpc-unit", o.mpc_unit});
    if (!o.lagrangian_input.empty()) cmd.insert(cmd.end(), {"--ps-lagrangian-input", o.lagrangian_input});
    if (o.velocity_gradient) cmd.push_back("--pts-vel-grad");
    if (o.caustics) cmd.push_back("--ps-caustics");
    if (!o.tessellation_cache.empty()) cmd.insert(cmd.end(), {"--tessellation-cache", o.tessellation_cache});
    if (o.flat_mesh && !o.tessellation_cache.empty()) cmd.push_back("--flat-mesh");
    if (o.partition > 0) {
        cmd.push_back("--partition");
        for (int a = 0; a < 3; a++) cmd.push_back(std::to_string(o.partition));
    }
    if (o.progress) cmd.push_back("--serve-progress");
    const bool has_padding = std::any_of(o.options.begin(), o.options.end(),
                                         [](const std::string& s) { return s == "--padding" || s == "--padding-mpc"; });
    if (!o.padding.empty() && !has_padding) cmd.insert(cmd.end(), {"--padding", o.padding});
    cmd.insert(cmd.end(), o.options.begin(), o.options.end());

    try {
        if (!o.log_path.empty()) {
            log_fd_ = ::open(o.log_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (log_fd_ < 0)
                throw std::runtime_error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": '" +
                                         o.log_path + "'");
        }
        ChildSpec spec;
        spec.argv = cmd;
        spec.pipe_stdin = spec.pipe_stdout = true;
        spec.stderr_fd = log_fd_;
        spec.stderr_devnull = log_fd_ < 0 && o.verbose <= 0;
        proc_ = Child(spec);
    } catch (...) {
        if (log_fd_ >= 0) ::close(log_fd_);
        log_fd_ = -1;
        std::error_code ec;
        fs::remove_all(workdir_, ec);
        throw;
    }
    closed_ = false;
    try {
        std::string magic(8, '\0');
        size_t got = 0;
        proc_.read_exact(magic.data(), 8, &got);
        magic.resize(got);
        if (magic != kHello) {
            if (magic == "DTFESRV1")
                throw failure("speaks the old serve protocol (version 1); rebuild the binary ('make PS-DTFE' / 'make DTFE')");
            throw failure(magic.empty() ? "failed while building the tessellation"
                                        : "sent an unexpected greeting " + py_bytes_repr(magic));
        }
        uint32_t a[2];
        uint64_t nvert;
        read_or_fail(a, 8, "closed its output unexpectedly");
        read_or_fail(&nvert, 8, "closed its output unexpectedly");
        flags = a[0];
        n_scalar = a[1];
        n_vertices = nvert;
        const int dim = flags & F_DIM2 ? 2 : 3;
        read_or_fail(region, size_t(16 * dim), "closed its output unexpectedly");
        read_or_fail(a, 8, "closed its output unexpectedly");
        n_partitions = a[0];
        resident = a[1];
        const std::string name = fs::path(o.binary).filename().string();
        if (dim != 3) throw std::runtime_error(name + " is a 2D build: a stack needs a 3D one");
        if (!(flags & F_PS)) throw std::runtime_error(name + " is not a PS-DTFE binary");
    } catch (...) {
        close();
        throw;
    }
}

QueryServer::~QueryServer() {
    try {
        close();
    } catch (...) {
    }
}

std::runtime_error QueryServer::failure(const std::string& what) {
    // (a server whose output just ended is usually exiting: give it a moment for its exit code)
    std::optional<int> code = proc_.wait_for(2.0);
    std::string tail;
    if (log_fd_ >= 0) {
        // the log, read back through its descriptor from the start
        std::string text;
        char b[65536];
        off_t off = 0;
        for (;;) {
            const ssize_t k = ::pread(log_fd_, b, sizeof b, off);
            if (k <= 0) break;
            text.append(b, size_t(k));
            off += k;
        }
        const std::vector<std::string> lines = split_lines(text);
        const size_t from = lines.size() > 25 ? lines.size() - 25 : 0;
        for (size_t i = from; i < lines.size(); i++) tail += (i > from ? "\n" : "") + lines[i];
    }
    std::string msg = "DTFE server " + what + " (exit code " + (code ? std::to_string(*code) : "None") +
                      ").\n  command: " + join(command);
    if (!tail.empty()) {
        msg += "\n  last log lines:";
        for (const auto& l : split_lines(tail)) msg += "\n    " + l;
    }
    return std::runtime_error(msg);
}

void QueryServer::read_or_fail(void* buf, size_t n, const char* what) {
    if (!proc_.read_exact(buf, n)) throw failure(what);
}

void QueryServer::skip(uint64_t bytes) {
    std::vector<char> b(size_t(std::min<uint64_t>(bytes, uint64_t(1) << 24)));
    while (bytes) {
        const size_t k = size_t(std::min<uint64_t>(bytes, b.size()));
        read_or_fail(b.data(), k, "closed its output mid-reply");
        bytes -= k;
    }
}

void QueryServer::query(uint64_t n, const std::function<void(uint64_t, uint64_t, double*)>& fill,
                        const std::function<void(ReplyPart, const void*, uint64_t, uint64_t)>& take) {
    if (n == 0) return;
    if (closed_) throw std::runtime_error("the Estimator is closed");
    {
        std::vector<double> xyz(size_t(3 * std::min(n, kChunk)));
        bool ok = proc_.write_all(&n, 8);
        for (uint64_t i0 = 0; ok && i0 < n; i0 += kChunk) {
            const uint64_t c = std::min(kChunk, n - i0);
            fill(i0, c, xyz.data());
            ok = proc_.write_all(xyz.data(), size_t(24 * c));
        }
        if (!ok) throw failure("is not accepting requests");
    }
    std::string magic(8, '\0');
    read_or_fail(magic.data(), 8, "closed its output unexpectedly");
    if (magic == kError) {
        uint64_t len = 0;
        read_or_fail(&len, 8, "closed its output unexpectedly");
        std::string text(size_t(len), '\0');
        read_or_fail(text.data(), size_t(len), "closed its output unexpectedly");
        throw std::runtime_error("DTFE server rejected the request: " + text);
    }
    if (magic != kReply) throw failure("sent a corrupt reply header " + py_bytes_repr(magic));
    uint64_t nr[2];
    read_or_fail(nr, 16, "closed its output unexpectedly");
    if (nr[0] != n) throw failure("answered " + std::to_string(nr[0]) + " points for a request of " + std::to_string(n));
    const uint64_t R = nr[1];
    std::vector<char> buf(size_t(kChunk * 9 * 8));
    auto part = [&](ReplyPart p, int comps, int item) {
        for (uint64_t i0 = 0; i0 < n; i0 += kChunk) {
            const uint64_t c = std::min(kChunk, n - i0);
            read_or_fail(buf.data(), size_t(c * comps * item), "closed its output mid-reply");
            take(p, buf.data(), i0, c);
        }
    };
    part(ReplyPart::Density, 1, 8);
    part(ReplyPart::Velocity, 3, 8);
    part(ReplyPart::Dispersion, 6, 8);
    part(ReplyPart::Streams, 1, 4);
    if (flags & F_CAUSTIC) part(ReplyPart::Caustic, 1, 4);
    if (flags & F_DEN_GRAD) skip(3 * 8 * n);
    if (flags & F_VEL_GRAD) part(ReplyPart::VelocityGradient, 9, 8);
    if (flags & F_PER_STREAM) {
        skip(8 * (n + 1) + 4 * 8 * R);
        if (flags & F_IDS) skip(4 * 8 * R);
        if (flags & F_DEN_GRAD) skip(3 * 8 * R);
    }
    if (flags & F_SCALAR) {
        skip(8 * uint64_t(n_scalar) * n);
        if (flags & F_PER_STREAM) skip(8 * uint64_t(n_scalar) * R);
    }
    if (flags & F_LAGRANGIAN) skip(3 * 8 * R);
}

void QueryServer::close() {
    if (closed_) return;
    closed_ = true;
    if (proc_.running()) {
        const uint64_t zero = 0;
        if (proc_.in_fd() >= 0) proc_.write_all(&zero, 8);
        proc_.close_in();
        // (a server stopped mid-reply is writing to us: closing our end ends that write, so it exits)
        proc_.close_out();
        if (!proc_.wait_for(30.0)) {
            proc_.signal(SIGKILL);
            proc_.wait_for(30.0);
        }
    }
    proc_.close_in();
    proc_.close_out();
    if (log_fd_ >= 0) ::close(log_fd_);
    log_fd_ = -1;
    std::error_code ec;
    fs::remove_all(workdir_, ec);
}

}  // namespace lamina
