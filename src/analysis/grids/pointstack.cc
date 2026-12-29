#include "pointstack.h"
#include "../../machine_limits.h"
#include "../base/side_by_side.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include "../../posix_compat.h"
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace lamina {

namespace {

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

uint32_t rol(uint32_t v, int b) { return (v << b) | (v >> (32 - b)); }

}  // namespace

std::string sha1_hex(const void* data, size_t n) {
    uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    std::vector<uint8_t> m(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + n);
    const uint64_t bits = uint64_t(n) * 8;
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    for (int i = 7; i >= 0; i--) m.push_back(uint8_t(bits >> (8 * i)));
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(m[off + 4 * i]) << 24) | (uint32_t(m[off + 4 * i + 1]) << 16) | (uint32_t(m[off + 4 * i + 2]) << 8) |
                   uint32_t(m[off + 4 * i + 3]);
        for (int i = 16; i < 80; i++) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; i++) {
            uint32_t f, k;
            if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
            else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
            else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
            else f = b ^ c ^ d, k = 0xCA62C1D6;
            const uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d, d = c, c = rol(b, 30), b = a, a = t;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
    }
    char out[41];
    for (int i = 0; i < 5; i++) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 40);
}

const std::vector<StackField>& stack_fields() {
    static const std::vector<StackField> t{
        {"density", "density.f32", "<f4", 1, 4, "rho/rho_bar", "the total density over the streams",
         "the exact average of the total density over the cell"},
        {"streams", "streams.u16", "<u2", 1, 2, "", "the stream count (above 65535: exact in its .over file)",
         "the cell's stream count (the '_a' grid's '.a_streams'; above 65535 exact in its .over file)"},
        {"caustic", "caustic.u8", "u1", 1, 1, "", "caustic mask, the bits of '.causticClass' (both parity bits: on a fold)",
         "caustic mask of the cell, the bits of '.causticClass' (both parity bits: a fold crosses it)"},
        {"velocity", "velocity.f32", "<f4", 3, 4, "km/s", "the streams' plain mean peculiar velocity",
         "the cell's exact average velocity, peculiar (the '_a' grid's volume-weighted moment)"},
        {"dispTrace", "dispTrace.f32", "<f4", 1, 4, "km/s", "sigma_3D, the square root of the dispersion tensor's trace",
         "sigma_3D of the cell, the square root of the '_a' dispersion's trace"},
        {"velDiv", "velDiv.f32", "<f4", 1, 4, "km/s/Mpc", "the divergence of the streams' mean velocity gradient",
         "the mean flow's divergence in the cell (exact face sums, '--face-gradient')"},
    };
    return t;
}

const StackField* stack_field(const std::string& name) {
    for (const auto& f : stack_fields())
        if (f.name == name) return &f;
    return nullptr;
}

std::string stack_meaning(const std::string& name, const std::string& method) {
    const StackField* f = stack_field(name);
    if (!f) fail("unknown stack field '" + name + "'");
    return method == "exact" ? f->exact_meaning : f->meaning;
}

int64_t stack_field_bytes(const std::string& name, int64_t slices, int64_t nv, int64_t nu) {
    const StackField* f = stack_field(name);
    return slices * nv * nu * f->comps * f->item;
}

std::array<int, 3> plane_axes(const std::string& axis) {
    const int w = axis == "x" ? 0 : axis == "y" ? 1 : 2;
    return {w, (w + 1) % 3, (w + 2) % 3};
}

std::vector<double> centre_coords(double a0, double a1, int64_t n) {
    std::vector<double> out;
    out.resize(size_t(n));
    const double span = a1 - a0;
    for (int64_t i = 0; i < n; i++) out[size_t(i)] = a0 + ((double(i) + 0.5) * span) / double(n);
    return out;
}

PointStack::PointStack(const std::string& p) : path(p) {
    auto v = read_json_file((fs::path(p) / "stack.json").generic_string());
    if (!v || !v->is_object()) fail((fs::path(p) / "stack.json").generic_string() + " cannot be read");
    side = v->as_object();
    if (!side.contains("format") || !side.at("format").is_string() || json_str(side.at("format")) != kStackFormat)
        fail((fs::path(p) / "stack.json").generic_string() + " is not a " + kStackFormat + " sidecar");
    axis = json_str(side.at("axis"));
    slices = json_int(side.at("slices"));
    nv = json_int(side.at("nv"));
    nu = json_int(side.at("nu"));
    for (const auto& f : side.at("fields").as_array()) fields.push_back(json_str(f));
    method = side.contains("method") ? json_str(side.at("method")) : "point";
    if (const auto* c = side.if_contains("slice_coords"); c && c->is_array())
        for (const auto& x : c->as_array()) coords.push_back(json_num(x));
    if (int64_t(coords.size()) != slices && side.contains("w0") && side.contains("w1"))
        coords = centre_coords(json_num(side.at("w0")), json_num(side.at("w1")), slices);
}

bool PointStack::has(const std::string& name) const {
    const std::string base = name == "speed" ? "velocity" : name;
    return std::find(fields.begin(), fields.end(), base) != fields.end();
}

int64_t PointStack::index_of(double w) const {
    int64_t best = 0;
    for (int64_t k = 1; k < int64_t(coords.size()); k++)
        if (std::abs(coords[size_t(k)] - w) < std::abs(coords[size_t(best)] - w)) best = k;
    return best;
}

std::vector<std::pair<int64_t, uint32_t>> PointStack::overflow() const {
    const fs::path p = fs::path(path) / "streams.u16.over";
    std::error_code ec;
    const auto size = int64_t(fs::file_size(p, ec));
    if (ec) return {};
    const auto mt = static_cast<long long>(fs::last_write_time(p, ec).time_since_epoch().count());
    std::lock_guard<std::mutex> l(overflow_->m);
    if (overflow_->size == size && overflow_->mtime == mt) return overflow_->rec;
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    FILE* f = std::fopen(p.generic_string().c_str(), "rb");
    if (!f) return {};
    const size_t got = std::fread(raw.data(), 1, raw.size(), f);
    std::fclose(f);
    const size_t n = got / 12;
    std::map<int64_t, uint32_t> last;                      // a cell written twice keeps its last record
    for (size_t r = 0; r < n; r++) {
        uint64_t i;
        uint32_t v;
        std::memcpy(&i, raw.data() + 12 * r, 8);
        std::memcpy(&v, raw.data() + 12 * r + 8, 4);
        last[int64_t(i)] = v;
    }
    overflow_->rec.assign(last.begin(), last.end());
    overflow_->size = size, overflow_->mtime = mt;
    return overflow_->rec;
}

std::vector<float> PointStack::read_runs(const std::string& file, const StackField& f,
                                         const std::vector<int64_t>& offsets, int64_t step) const {
    const int64_t per = step / f.item, runs = int64_t(offsets.size());       // values per run
    std::vector<float> out(size_t(per * runs));
    std::vector<uint8_t> raw(f.item == 4 ? 0 : static_cast<size_t>(step * runs));   // (float32 is read straight into 'out')
    const int fd = ::open((fs::path(path) / file).generic_string().c_str(), O_RDONLY);
    if (fd < 0) fail((fs::path(path) / file).generic_string() + " cannot be opened");
    const struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } closes{fd};
    // (a slice is one long run, a cut across the slices thousands of short ones: read side by side, a megabyte at most
    // at a time)
    constexpr int64_t kPiece = int64_t(1) << 20;
    uint8_t* const to = f.item == 4 ? reinterpret_cast<uint8_t*>(out.data()) : raw.data();
    const int64_t pieces = (step + kPiece - 1) / kPiece;
    side_by_side(runs * pieces, 16, [&](int64_t q) {
        const int64_t r = q / pieces, from = q % pieces * kPiece, want = std::min(kPiece, step - from);
        uint8_t* into = to + r * step + from;
        stop_if_cancelled();
        int64_t got = 0;
        while (got < want) {
            const ssize_t k = ::pread(fd, into + got, size_t(want - got), off_t(offsets[size_t(r)] + from + got));
            if (k <= 0) break;
            got += k;
        }
        if (got < want) std::memset(into + got, 0, size_t(want - got));     // a file still growing: zeros
    });
    const int64_t values = per * runs;
    if (f.item == 2) {
#pragma omp parallel for schedule(static) if (values > (1 << 18))
        for (int64_t q = 0; q < values; q++) {
            uint16_t u;
            std::memcpy(&u, raw.data() + 2 * q, 2);
            out[size_t(q)] = float(u);
        }
    } else if (f.item != 4) {
#pragma omp parallel for schedule(static) if (values > (1 << 18))
        for (int64_t q = 0; q < values; q++) out[size_t(q)] = float(raw[size_t(q)]);
    }
    return out;
}

namespace {
const StackField& base_field(const PointStack& st, const std::string& name) {
    const StackField* f = stack_field(name);
    if (!f || std::find(st.fields.begin(), st.fields.end(), name) == st.fields.end()) {
        std::string held;
        for (size_t i = 0; i < st.fields.size(); i++) held += (i ? ", " : "") + st.fields[i];
        fail("the stack has no '" + name + "'; it holds " + held);
    }
    return *f;
}
}  // namespace

std::vector<float> PointStack::slice(const std::string& name, int64_t k) const {
    const StackField& f = base_field(*this, name);
    const int64_t step = nv * nu * f.comps * f.item;
    auto out = read_runs(f.file, f, {k * step}, step);
    if (name == "streams") {
        const auto ov = overflow();
        const int64_t plane = nv * nu;
        auto it = std::lower_bound(ov.begin(), ov.end(), std::make_pair(k * plane, uint32_t(0)));
        for (; it != ov.end() && it->first < (k + 1) * plane; ++it) out[size_t(it->first - k * plane)] = float(it->second);
    }
    return out;
}

std::vector<float> PointStack::row(const std::string& name, int64_t j) const {
    const StackField& f = base_field(*this, name);
    const int64_t step = nu * f.comps * f.item, per = nv * step;
    std::vector<int64_t> offs(static_cast<size_t>(slices));
    for (int64_t k = 0; k < slices; k++) offs[size_t(k)] = k * per + j * step;
    auto out = read_runs(f.file, f, offs, step);
    if (name == "streams") {
        const int64_t plane = nv * nu;
        for (const auto& [idx, v] : overflow())
            if ((idx / nu) % nv == j) out[size_t((idx / plane) * nu + idx % nu)] = float(v);
    }
    return out;
}

std::vector<float> PointStack::column(const std::string& name, int64_t i) const {
    const StackField& f = base_field(*this, name);
    std::vector<float> out;
    if (columns_ready(name)) {
        const int64_t step = slices * nv * f.comps * f.item;
        out = read_runs(f.file + ".cols", f, {i * step}, step);
    } else {                                           // the whole field, a slice at a time: its column i
        out.resize(size_t(slices * nv * f.comps));
        const int64_t step = nv * nu * f.comps * f.item;
        side_by_side(slices, 4, [&](int64_t k) {        // (a few slices in memory at a time)
            const auto s = read_runs(f.file, f, {k * step}, step);
            for (int64_t r = 0; r < nv; r++)
                for (int c = 0; c < f.comps; c++)
                    out[size_t((k * nv + r) * f.comps + c)] = s[size_t((r * nu + i) * f.comps + c)];
        });
    }
    if (name == "streams") {
        const int64_t plane = nv * nu;
        for (const auto& [idx, v] : overflow())
            if (idx % nu == i) out[size_t((idx / plane) * nv + (idx / nu) % nv)] = float(v);
    }
    return out;
}

int64_t PointStack::column_cost(const std::string& name) const {
    const std::string base = name == "speed" ? "velocity" : name;
    return columns_ready(name) ? stack_field_bytes(base, slices, nv, 1) : stack_field_bytes(base, slices, nv, nu);
}

std::vector<uint8_t> PointStack::done() const {
    std::vector<uint8_t> d;
    FILE* f = std::fopen((fs::path(path) / "done.u8").generic_string().c_str(), "rb");
    if (f) {
        std::vector<uint8_t> raw(size_t(slices) + 1);
        const size_t got = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (int64_t(got) >= slices) {
            d.assign(raw.begin(), raw.begin() + slices);
            for (auto& b : d) b = b ? 1 : 0;
            return d;
        }
    }
    return std::vector<uint8_t>(size_t(slices), 0);
}

std::string PointStack::done_key() const {
    const auto d = done();
    return sha1_hex(d.data(), d.size());
}

bool PointStack::columns_ready(const std::string& name) const {
    const std::string base = name == "speed" ? "velocity" : name;
    auto rec = read_json_file((fs::path(path) / "columns.json").generic_string());
    if (!rec || !rec->is_object()) return false;
    const auto* fl = rec->as_object().if_contains("fields");
    if (!fl || !fl->is_object()) return false;
    const auto* ent = fl->as_object().if_contains(base);
    if (!ent || !ent->is_object() || ent->as_object().empty()) return false;
    const auto* dk = ent->as_object().if_contains("done");
    const StackField* f = stack_field(base);
    return dk && dk->is_string() && json_str(*dk) == done_key() && f &&
           fs::is_regular_file(fs::path(path) / (f->file + ".cols"));
}

std::string PointStack::describe() const {
    int64_t n = 0;
    for (auto b : done()) n += b;
    std::string fl;
    for (size_t i = 0; i < fields.size(); i++) fl += (i ? ", " : "") + fields[i];
    return "PointStack(" + fs::path(path).filename().generic_string() + ": " + method + ", " + std::to_string(slices) + " x " +
           std::to_string(nu) + " x " + std::to_string(nv) + ", axis " + axis + ", " + std::to_string(n) + "/" +
           std::to_string(slices) + " slices written, fields " + fl + ")";
}

std::vector<std::pair<std::string, double>> write_columns(const std::string& path, const std::vector<std::string>& want, double memory,
                                            const std::function<void(const std::string&)>& progress, bool force) {
    PointStack st(path);
    std::vector<std::string> names;
    if (want.empty()) names = st.fields;
    else
        for (const auto& f : want)
            if (std::find(st.fields.begin(), st.fields.end(), f) != st.fields.end()) names.push_back(f);
    const auto done0 = st.done();                    // BEFORE reading: a slice written meanwhile is not in it
    const std::string key = sha1_hex(done0.data(), done0.size());
    int64_t written0 = 0;
    for (auto b : done0) written0 += b;
    std::vector<std::pair<std::string, double>> out;
    for (const auto& name : names) {
        if (!force && st.columns_ready(name)) {
            if (progress) progress(name + ": the column copy is current");
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const StackField* f = stack_field(name);
        const int64_t comps = f->comps, item = f->item;
        const int64_t per_slice = st.nv * st.nu * comps * item;
        const int64_t block = std::max<int64_t>(1, std::min<int64_t>(st.slices, int64_t(memory) / std::max<int64_t>(1, 2 * per_slice)));
        const fs::path src = fs::path(path) / f->file;
        const fs::path final = fs::path(path) / (f->file + ".cols");
        const fs::path tmp = fs::path(path) / (f->file + ".cols.tmp");
        const int64_t row = st.slices * st.nv * comps * item;      // one column: all slices of it
        const int in = open(src.generic_string().c_str(), O_RDONLY);
        if (in < 0) fail("cannot open " + src.generic_string());
        const int fo = open(tmp.generic_string().c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fo < 0) {
            close(in);
            fail("cannot write " + tmp.generic_string());
        }
        if (ftruncate(fo, off_t(st.nu * row)) != 0) {
            close(in);
            close(fo);
            fail("cannot size " + tmp.generic_string());
        }
        std::vector<uint8_t> raw, blk;
        const int64_t cell = comps * item;
        for (int64_t k0 = 0; k0 < st.slices; k0 += block) {
            const int64_t k1 = std::min(st.slices, k0 + block), k = k1 - k0;
            raw.assign(size_t(k * per_slice), 0);
            // one sequential read of the block (a file still growing past its end reads as zeros, as the map does)
            int64_t got = 0;
            while (got < k * per_slice) {
                const ssize_t r = pread(in, raw.data() + got, size_t(k * per_slice - got), off_t(k0 * per_slice + got));
                if (r <= 0) break;
                got += r;
            }
            // (k, nv, nu, c) -> (nu, k, nv, c), the slices in threads
            blk.resize(raw.size());
            const int nt = int(std::max<int64_t>(1, std::min<int64_t>({8, int64_t(machine_limits::usable_cpus(int(std::thread::hardware_concurrency()))), k})));
            std::vector<std::thread> pool;
            for (int t = 0; t < nt; t++)
                pool.emplace_back([&, t] {
                    for (int64_t s = t; s < k; s += nt)
                        for (int64_t j = 0; j < st.nv; j++)
                            for (int64_t i = 0; i < st.nu; i++)
                                std::memcpy(&blk[size_t(((i * k + s) * st.nv + j) * cell)],
                                            &raw[size_t(((s * st.nv + j) * st.nu + i) * cell)], size_t(cell));
                });
            for (auto& th : pool) th.join();
            const int64_t at = k0 * st.nv * cell, len = k * st.nv * cell;
            for (int64_t i = 0; i < st.nu; i++) {
                int64_t put = 0;
                while (put < len) {
                    const ssize_t w = pwrite(fo, &blk[size_t(i * len + put)], size_t(len - put), off_t(i * row + at + put));
                    if (w <= 0) {
                        close(in);
                        close(fo);
                        fail("cannot write " + tmp.generic_string());
                    }
                    put += w;
                }
            }
            if (progress) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                char b[64];
                std::snprintf(b, sizeof b, " (%.0f s)", s);
                progress(name + ": slices " + std::to_string(k0) + ".." + std::to_string(k1 - 1) + " of " +
                         std::to_string(st.slices) + b);
            }
        }
        close(in);
        full_flush(fo);
        close(fo);
        put_in_place(tmp.string(), final.string());
        json::object rec;
        if (auto r = read_json_file((fs::path(path) / "columns.json").generic_string()); r && r->is_object()) rec = r->as_object();
        if (!rec.contains("format")) rec["format"] = kColumnsFormat;
        if (!rec.contains("fields") || !rec["fields"].is_object()) rec["fields"] = json::object();
        json::object ent;
        ent["done"] = key;
        ent["written"] = written0;
        ent["made"] = now_text();
        rec["fields"].as_object()[name] = ent;
        write_text((fs::path(path) / "columns.json").generic_string(), py_json_dumps(rec, 1) + "\n");
        out.emplace_back(name, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return out;
}

}  // namespace lamina
