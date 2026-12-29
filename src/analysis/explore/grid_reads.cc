// A grid file as it is on disk now: see grid_reads.h.
#include "grid_reads.h"

#include <filesystem>

#include "../base/side_by_side.h"
#include "../base/util.h"

namespace lamina::explore {

namespace fs = std::filesystem;

namespace grids {

std::optional<CubeKey> cube_key(const std::string& path) {
    const FileStamp st = file_stamp(path);
    if (!st.ok()) return std::nullopt;
    const std::string canon = OneLook::once<std::string>("real|", path, [&] {
        std::error_code ec;
        return fs::weakly_canonical(fs::absolute(path, ec), ec).generic_string();
    });
    return CubeKey{canon, st.mtime_ns, st.size};
}

std::string unread(const std::string& path) { return fs::path(path).filename().generic_string() + " cannot be read"; }
std::string cut_short(const std::string& path) {
    return fs::path(path).filename().generic_string() + " is incomplete: make this grid again";
}
std::string disk_gone(const std::string& path) {
    return "the disk with " + fs::path(path).filename().generic_string() + " stopped answering: is it unplugged?";
}
void as_listed(const std::string& path, int64_t size, int64_t listed) {
    if (size > listed)
        throw std::runtime_error(fs::path(path).filename().generic_string() + " was made again: press Refresh");
}
void as_listed(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    if (const auto key = f ? cube_key(f->path) : std::nullopt) as_listed(f->path, key->size, file_bytes(o, name));
}
void check_size(const std::string& path, const CubeKey& now, int64_t nbytes) {
    as_listed(path, now.size, nbytes);
    if (now.size < nbytes) throw std::runtime_error(cut_short(path));
}

int64_t file_bytes(const OutputSet& o, const FieldFile& f) {
    int64_t cells = 1;
    for (int d = 0; d < o.dim; d++) cells *= o.n;
    return cells * f.ncomp * o.bytes;
}
int64_t file_bytes(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    return f ? file_bytes(o, *f) : 0;
}

void read_parts(const ReadFd& in, const std::vector<FilePart>& parts) {
    constexpr int64_t kPart = int64_t(1) << 20;
    std::vector<FilePart> all;
    for (const FilePart& p : parts)
        for (int64_t b = 0; b < p.bytes; b += kPart) all.push_back({p.at + b, std::min(kPart, p.bytes - b), p.to + b});
    std::sort(all.begin(), all.end(), [](const FilePart& a, const FilePart& b) { return a.at < b.at; });
    side_by_side(int64_t(all.size()), kReaders, [&](int64_t i) { in.read(all[size_t(i)].to, all[size_t(i)].bytes, all[size_t(i)].at); });
}

std::vector<char> read_bytes(const std::string& path, int64_t offset, int64_t count, const std::atomic<int>* wanted) {
    std::vector<char> b(static_cast<size_t>(count));
    ReadFd(path, wanted).read(b.data(), count, offset);
    return b;
}

}  // namespace grids

using namespace grids;

std::optional<std::string> file_identity(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return std::nullopt;
    return key->path + "|" + std::to_string(key->mtime_ns) + "|" + std::to_string(key->size);
}

}  // namespace lamina::explore
