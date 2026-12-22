// The first-run setup's facts (setup_wizard.py's functions, config.py's iCloud cache offer): what is built, the build
// commands, the analysis Python, the TNG API key file. No Qt: the app's Setup dialog shows them.
#include "../posix_compat.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>

#include "jobs.h"
#include "jobs_detail.h"
#include "proc.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::jobs {

using namespace detail;
using runlog::py_strip;

namespace {
bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}
}  // namespace

Status binary_status(const std::string& name) {
    const std::string exe = join(places().repo, name);
    const std::string precision = ends_with(name, "-double") ? "double" : "single";
    const int dim = name.find("-2d") != std::string::npos ? 2 : 3;
    if (!is_file(exe)) {
        const std::string why = dim == 2 ? " (optional: the 2D programs, for snapshots in a plane)"
                                : precision == "double" ? " (optional: the double-precision pair)"
                                                        : "";
        return {false, name + ": not built" + why};
    }
    std::string ver;
    // its stdout whatever the exit status, as setup_wizard.py's subprocess.run(...).stdout
    for (int attempt = 0; attempt < 2 && ver.empty(); attempt++)   // (once more when a start gave nothing)
        if (auto out = run_capture({exe, "--version"}, 10.0, true)) ver = py_strip(*out);
    const std::string est = name.rfind("PS-DTFE", 0) == 0 ? "ps" : "dtfe";
    const std::string backend = gpu_backend(est, precision, dim);
    const std::string gpu = backend.empty() ? "CPU only" : "with GPU (" + backend + ")";
    std::string tbb;
    if (est == "ps" && dim == 3)   // the parallel Delaunay insertion needs the tbb library at build time (3D only)
        tbb = tbb_built(precision) ? " \xC2\xB7 parallel triangulation (TBB)"
                                   : " \xC2\xB7 no TBB (sequential triangulation only)";
    return {true, (ver.empty() ? name : ver) + " \xC2\xB7 " + gpu + tbb};
}

Status lamina_status() {
    if (!is_file(join(places().repo, "lamina")))
        return {false, "lamina: not built (the void catalogues, slice stacks, coarse copies and image planes need it)"};
    return {true, "lamina: voids, slice stacks, coarse copies, image planes"};
}

Status python_status() {
    const std::string py = analysis_python();
    // each package imported (a broken install fails here too); the ones that fail are named, not all four
    const auto out = run_capture({py, "-c",
                                  "import importlib\nbad = []\nfor m in ('numpy', 'h5py', 'matplotlib', 'scipy'):\n"
                                  "    try:\n        importlib.import_module(m)\n    except Exception:\n"
                                  "        bad.append(m)\nprint(' '.join(bad))"},
                                 60.0);
    if (!out) return {false, py + ": cannot run it (set PYTHON to a Python 3 with numpy, h5py, matplotlib, scipy)"};
    const auto bad = runlog::py_split(*out);
    if (bad.empty()) return {true, py + ": numpy, h5py, matplotlib, scipy found"};
    std::string names, words;
    for (const auto& b : bad) {
        names += (names.empty() ? "" : ", ") + b;
        words += " " + b;
    }
    return {false, py + ": " + names + " MISSING (pip install" + words + ")"};
}

bool has_packages(const std::string& python) {
    return run_capture({python, "-c",
                        "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in "
                        "('numpy', 'scipy', 'h5py', 'matplotlib')) else 1)"},
                       30.0)
        .has_value();
}

std::string find_analysis_python() {
    if (const char* e = std::getenv("PYTHON"); e && *e) return e;
    // the launcher's rule: the python3 on PATH, then its own interpreter (the GUI venv scripts/install.sh makes),
    // whichever finds the packages first; else the python3 on PATH, so the setup check names what is missing
    const std::string path_py = which("python3");
    const char* venv_env = ::Env::value("LAMINA_GUI_VENV");
    const std::string venv = expanded(venv_env && *venv_env ? std::string(venv_env) : "~/.venvs/dtfe-gui") +
                             "/bin/python3";
    std::vector<std::string> seen;
    for (const std::string& c : {path_py, is_file(venv) ? venv : std::string()}) {
        if (c.empty() || contains(seen, c)) continue;
        seen.push_back(c);
        if (has_packages(c)) return c;
    }
    return path_py;
}

std::vector<std::string> build_command(bool double_pair, int dim) {
    unsigned n = unsigned(usable_threads());   // (a cluster login node or job: its own CPUs)
    std::vector<std::string> cmd = {"make", "DTFE", "PS-DTFE"};
    if (!double_pair && dim == 3) cmd.emplace_back("lamina");
    cmd.push_back("-j" + std::to_string(n ? n : 4));
#ifdef __APPLE__
    if (dim == 3) cmd.emplace_back("METAL=1");   // the GPU code is Metal-only: elsewhere the build is CPU-only
#endif
    if (double_pair) cmd.emplace_back("DOUBLE=1");
    if (dim == 2) cmd.emplace_back("DIM=2");
    return cmd;
}

std::vector<std::string> cache_move_command(const std::string& folder) {
    return {analysis_python(), join(places().repo, "python/analyze.py"), "cache", "--move", py_path(expanded(folder)),
            "--yes"};
}

void save_api_key(const std::string& key_text, const std::string& path) {
    const std::string key = py_strip(key_text);
    if (key.empty()) throw std::invalid_argument("empty key");
    const std::string p = path.empty() ? api_key_file() : path;
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) throw std::runtime_error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": '" + p + "'");
    const std::string line = key + "\n";
    const ssize_t w = ::write(fd, line.data(), line.size());
    const int werr = errno;
    ::close(fd);
    if (w != ssize_t(line.size())) throw std::runtime_error(std::string("[Errno ") + std::to_string(werr) + "] " +
                                                            std::strerror(werr));
    ::chmod(p.c_str(), 0600);
}

bool in_icloud(const std::string& path) {
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(std::filesystem::absolute(expanded(path), ec), ec);
    return p.generic_string().find("Mobile Documents/com~apple~CloudDocs") != std::string::npos;
}

std::string local_cache_dir() {
    const std::string old = legacy_cache_dir();
    return old.empty() ? cache_root() : old;
}

std::optional<std::string> icloud_cache_offer() {
    if (!in_icloud(places().repo) || !in_icloud(analysis_cache_dir())) return std::nullopt;
    return local_cache_dir();
}

}  // namespace lamina::jobs
