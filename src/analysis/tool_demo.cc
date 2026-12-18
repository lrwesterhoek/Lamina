// lamina demo-snapshot: the Custom job's demo data, a Zel'dovich pancake in a Gadget HDF5 snapshot (input type 105),
// written without Python. The particles are tests/generate_ps_test_data.py's for the options the app passes (lattice,
// jitter, crossed sine waves, 2D or 3D): numpy's default_rng (SeedSequence + PCG64) and Generator.uniform are reproduced
// here, so both write the same numbers for one seed. The test script keeps its other cases (swallowtail, margins, ...).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include "cli.h"
#include "h5util.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

void say(const std::string& s) { std::cerr << s << std::endl; }

// numpy.random.SeedSequence(seed).generate_state(4, np.uint64) for a seed below 2^32 and no spawn key
// (numpy/random/bit_generator.pyx: _coerce_to_uint32_array, mix_entropy, generate_state; pool size 4).
std::vector<uint64_t> seed_sequence_state(uint32_t seed) {
    constexpr uint32_t kInitA = 0x43b0d7e5u, kMultA = 0x931e8875u, kInitB = 0x8b51f9ddu, kMultB = 0x58f38dedu;
    constexpr uint32_t kMixL = 0xca01f9ddu, kMixR = 0x4973f715u;
    constexpr int kXShift = 16, kPool = 4;
    uint32_t hash_const = kInitA;
    auto hashmix = [&](uint32_t value) {
        value ^= hash_const;
        hash_const *= kMultA;
        value *= hash_const;
        value ^= value >> kXShift;
        return value;
    };
    auto mix = [](uint32_t x, uint32_t y) {
        uint32_t r = kMixL * x - kMixR * y;
        r ^= r >> kXShift;
        return r;
    };
    const std::vector<uint32_t> entropy = {seed};
    uint32_t pool[kPool];
    for (int i = 0; i < kPool; i++) pool[i] = hashmix(i < int(entropy.size()) ? entropy[i] : 0u);
    for (int src = 0; src < kPool; src++)
        for (int dst = 0; dst < kPool; dst++)
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src]));
    // (the entropy beyond the pool would mix in here: one word never reaches it)
    uint32_t words[8];
    uint32_t hc = kInitB;
    for (int i = 0; i < 8; i++) {
        uint32_t v = pool[i % kPool];
        v ^= hc;
        hc *= kMultB;
        v *= hc;
        v ^= v >> kXShift;
        words[i] = v;
    }
    std::vector<uint64_t> out(4);
    for (int i = 0; i < 4; i++) out[i] = uint64_t(words[2 * i]) | (uint64_t(words[2 * i + 1]) << 32);   // little-endian view
    return out;
}

// numpy's PCG64 (XSL-RR 128/64): pcg64_set_seed(state, seed words 0-1, increment words 2-3), next64 steps then outputs.
class Pcg64 {
public:
    explicit Pcg64(const std::vector<uint64_t>& s) {
        const u128 initstate = (u128(s[0]) << 64) | s[1];
        const u128 initseq = (u128(s[2]) << 64) | s[3];
        state_ = 0;
        inc_ = (initseq << 1) | 1u;
        step();
        state_ += initstate;
        step();
    }
    uint64_t next64() {
        step();
        const uint64_t x = uint64_t(state_ >> 64) ^ uint64_t(state_);
        const unsigned rot = unsigned(state_ >> 122);
        return (x >> rot) | (x << ((64u - rot) & 63u));
    }
    // Generator.uniform(low, high): low + (high - low) * next_double, next_double = (next64 >> 11) * 2^-53
    double uniform(double low, double high) {
        return low + (high - low) * (double(next64() >> 11) * (1.0 / 9007199254740992.0));
    }

private:
    using u128 = unsigned __int128;
    static constexpr u128 kMult = (u128(0x2360ed051fc65da4ull) << 64) | 0x4385df649fccf645ull;
    void step() { state_ = state_ * kMult + inc_; }
    u128 state_ = 0, inc_ = 0;
};

// np.mod for floats (npy_remainder): fmod, moved into the divisor's sign; a zero takes the divisor's sign
double np_mod(double a, double b) {
    double m = std::fmod(a, b);
    if (m != 0.0) {
        if ((b < 0) != (m < 0)) m += b;
    } else {
        m = std::copysign(0.0, b);
    }
    return m;
}

struct Pancake {
    std::vector<double> q, x, v;   // n^dim rows of dim columns
};

// build_pancake(n, box, amplitude_factor, jitter_frac, seed, margin 0, crossed, swallowtail off, dim, modulation 0)
Pancake build_pancake(int64_t n, double box, double amplitude_factor, double jitter_frac, uint32_t seed, bool crossed,
                      int dim) {
    Pcg64 rng(seed_sequence_state(seed));
    const double spacing = box / double(n);
    std::vector<double> c1(n);
    for (int64_t i = 0; i < n; i++) c1[i] = (double(i) + 0.5) * spacing;
    int64_t rows = 1;
    for (int d = 0; d < dim; d++) rows *= n;
    Pancake p;
    p.q.resize(rows * dim);
    for (int64_t r = 0; r < rows; r++) {   // meshgrid(indexing="ij"), raveled: the last axis runs fastest
        int64_t rest = r;
        for (int d = dim - 1; d >= 0; d--) {
            p.q[r * dim + d] = c1[rest % n];
            rest /= n;
        }
    }
    for (double& qi : p.q) qi += rng.uniform(-1.0, 1.0) * jitter_frac * spacing;   // C order, as uniform(size=q.shape)
    for (double& qi : p.q) qi = np_mod(qi, box);
    const double k = 2.0 * std::numbers::pi / box;   // np.pi
    const double amplitude = amplitude_factor / k;
    const int naxes = crossed ? dim : 1;
    p.x.resize(p.q.size());
    p.v.resize(p.q.size());
    for (int64_t r = 0; r < rows; r++)
        for (int d = 0; d < dim; d++) {
            const size_t i = size_t(r * dim + d);
            const double disp = d < naxes ? amplitude * std::sin(k * p.q[i]) : 0.0;
            p.x[i] = np_mod(p.q[i] + disp, box);
            p.v[i] = disp * 100.0;
        }
    return p;
}

std::vector<float> as_float(const std::vector<double>& a) {
    std::vector<float> f(a.size());
    for (size_t i = 0; i < a.size(); i++) f[i] = float(a[i]);
    return f;
}

void attr(hid_t obj, const std::string& name, hid_t type, const void* data, hsize_t n) {
    h5::Id sp(n ? H5Screate_simple(1, &n, nullptr) : H5Screate(H5S_SCALAR));
    h5::Id a(H5Acreate2(obj, name.c_str(), type, sp, H5P_DEFAULT, H5P_DEFAULT));
    if (!sp.ok() || !a.ok() || H5Awrite(a, type, data) < 0)
        throw h5::Error("Unable to write attribute " + name + ": " + h5::error_text());
}

void dataset(hid_t group, const std::string& name, hid_t type, const void* data, hsize_t rows, int cols) {
    std::vector<hsize_t> dims = {rows};
    if (cols > 1) dims.push_back(hsize_t(cols));
    h5::Id d = h5::create_dataset(group, name, type, dims);
    if (H5Dwrite(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0)
        throw h5::Error("Unable to write dataset " + name + ": " + h5::error_text());
}

// write_snapshot: the header attributes and PartType1 datasets with the script's types
void write_snapshot(const std::string& path, const Pancake& p, int dim, double box, double mass) {
    const hsize_t n = hsize_t(p.q.size() / size_t(dim));
    h5::Id f = h5::create_file(path);
    {
        h5::Id h = h5::create_group(f, "Header");
        int32_t npart[6] = {0, int32_t(n), 0, 0, 0, 0};
        uint32_t total[6] = {0, uint32_t(n), 0, 0, 0, 0};
        double table[6] = {0, mass, 0, 0, 0, 0};
        const int32_t files = 1;
        attr(h, "NumPart_ThisFile", H5T_NATIVE_INT32, npart, 6);
        attr(h, "NumPart_Total", H5T_NATIVE_UINT32, total, 6);
        attr(h, "MassTable", H5T_NATIVE_DOUBLE, table, 6);
        attr(h, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files, 0);
        const std::pair<const char*, double> scalars[] = {{"BoxSize", box}, {"Time", 1.0},          {"Redshift", 0.0},
                                                          {"Omega0", 0.3},  {"OmegaLambda", 0.7}, {"HubbleParam", 0.7}};
        for (const auto& [name, v] : scalars) attr(h, name, H5T_NATIVE_DOUBLE, &v, 0);
    }
    {
        h5::Id g = h5::create_group(f, "PartType1");
        dataset(g, "Coordinates", H5T_NATIVE_FLOAT, as_float(p.x).data(), n, dim);
        dataset(g, "Velocities", H5T_NATIVE_FLOAT, as_float(p.v).data(), n, dim);
        std::vector<uint64_t> ids(n);
        for (hsize_t i = 0; i < n; i++) ids[i] = i + 1;
        dataset(g, "ParticleIDs", H5T_NATIVE_UINT64, ids.data(), n, 1);
        dataset(g, "InitialCoordinates", H5T_NATIVE_FLOAT, as_float(p.q).data(), n, dim);
    }
    if (!f.close()) throw h5::Error("Unable to finish " + path + ": " + h5::error_text());
}

}  // namespace

int run_demo_snapshot(int argc, char** argv) {
    std::string out;
    int64_t n = 32;
    double box = 100.0, amplitude = 1.8, jitter = 0.05, mass = 1.0;
    uint32_t seed = 42;
    int dim = 3;
    po::options_description opts(
        "lamina demo-snapshot --out <file.hdf5> [options]\n\n"
        "A synthetic Gadget HDF5 snapshot (input type 105) for a first run: a Zel'dovich pancake that multi-streams once "
        "A*k >= 1, on a jittered lattice. The same particles as tests/generate_ps_test_data.py with the same options.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")("out", po::value(&out), "the snapshot to write")(
        "n", po::value(&n)->default_value(32), "particles per side (n^3, or n^2 with --dim 2)")(
        "box", po::value(&box)->default_value(100.0), "box size in Mpc")(
        "amplitude-factor", po::value(&amplitude)->default_value(1.8), "A*k; above 1 the streams cross")(
        "jitter-frac", po::value(&jitter)->default_value(0.05, "0.05"), "lattice jitter as a fraction of the spacing")(
        "crossed-waves", "displace along every axis (stream counts 1, 3, 9, 27), not only x")(
        "dim", po::value(&dim)->default_value(3), "2 writes a 2D snapshot (two-column datasets)")(
        "mass", po::value(&mass)->default_value(1.0), "particle mass in the MassTable")(
        "seed", po::value(&seed)->default_value(42), "random seed (numpy's default_rng)");
    po::variables_map vm;
    if (!cli_parse("demo-snapshot", argc, argv, opts, po::positional_options_description(), vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty()) return say("lamina demo-snapshot: give --out <file.hdf5> ('lamina demo-snapshot --help')"), 2;
    if (dim != 2 && dim != 3) return say("lamina demo-snapshot: --dim is 2 or 3"), 2;
    if (n < 1 || n > (dim == 3 ? 2048 : 65536)) return say("lamina demo-snapshot: --n out of range"), 2;
    if (!(box > 0)) return say("lamina demo-snapshot: --box must be positive"), 2;
    const bool crossed = vm.count("crossed-waves") > 0;
    const std::string partial = out + ".partial";
    try {
        h5::quiet();
        const Pancake p = build_pancake(n, box, amplitude, jitter, seed, crossed, dim);
        write_snapshot(partial, p, dim, box, mass);
        std::error_code ec;
        std::filesystem::rename(partial, out, ec);
        if (ec) throw std::runtime_error("cannot move " + partial + " to " + out + ": " + ec.message());
        const size_t rows = p.q.size() / size_t(dim);
        const double mean_density = double(rows) * mass / std::pow(box, dim);
        char line[64];
        std::snprintf(line, sizeof line, "%.6g", mean_density);
        std::cout << "Wrote " << out << "\n"
                  << "  particles            : " << rows << " (" << n << "^" << dim << ") of type PartType1\n"
                  << "  box size             : " << py_float_repr(box) << " Mpc (periodic)\n"
                  << "  amplitude factor A*k : " << py_float_repr(amplitude) << " ("
                  << (amplitude > 1 ? "multi-stream" : "single-stream") << ")\n"
                  << "  particle mass        : " << py_float_repr(mass) << "\n"
                  << "  expected mean density: " << line << "  (= N*m/L^" << dim << ")" << std::endl;
    } catch (const std::exception& e) {
        std::remove(partial.c_str());
        say(std::string("lamina demo-snapshot: ") + e.what());
        return 1;
    }
    return 0;
}

}  // namespace lamina
