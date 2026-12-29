#include "manifest.h"

#include "../../posix_compat.h"

#include <filesystem>


namespace fs = std::filesystem;

namespace lamina {

namespace {

const char* const kSections[] = {"run", "meanfield", "tng_fields", "coarse", "bricks"};   // the order they are written in

// The folder's lock, held while the manifest is read, changed and written. Where the file system has no locks
// (some network shares), the write goes ahead without one: still whole, by the rename.
struct FolderLock {
    int fd = -1;
    explicit FolderLock(const std::string& dir) {
        fd = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY);
        if (fd >= 0 && ::flock(fd, LOCK_EX) != 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ~FolderLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
    FolderLock(const FolderLock&) = delete;
    FolderLock& operator=(const FolderLock&) = delete;
};

std::string dir_of(const std::string& root) { return fs::path(root).parent_path().generic_string(); }

}  // namespace

std::string manifest_path(const std::string& root) { return root + ".manifest.json"; }

std::string root_of_grid(const std::string& grid_file) {
    const fs::path p(grid_file);
    return (p.parent_path() / p.stem()).generic_string();
}

std::optional<json::object> read_manifest(const std::string& root) {
    const auto v = read_json_file(manifest_path(root));
    if (!v || !v->is_object()) return std::nullopt;
    return v->as_object();
}

std::optional<json::object> manifest_section(const std::string& root, const std::string& key) {
    const auto m = read_manifest(root);
    if (!m) return std::nullopt;
    const json::value* s = m->if_contains(key);
    if (!s || !s->is_object()) return std::nullopt;
    return s->as_object();
}

void update_manifest(const std::string& root, const std::function<void(json::object&)>& edit) {
    FolderLock lock(dir_of(root));
    json::object m = read_manifest(root).value_or(json::object{});
    edit(m);
    bool any = false;
    for (const char* k : kSections) any = any || m.contains(k);
    if (!any) {
        std::error_code ec;
        fs::remove(manifest_path(root), ec);
        return;
    }
    json::object out;   // a fixed order: the header, then the sections as the steps run, then anything else kept
    out["manifest"] = 1;
    out["prefix"] = fs::path(root).filename().generic_string();
    for (const char* k : kSections)
        if (m.contains(k)) out[k] = m.at(k);
    for (const auto& kv : m)
        if (!out.contains(kv.key())) out[kv.key()] = kv.value();
    write_text_atomic(manifest_path(root), py_json_dumps(out, 1) + "\n");
}

void set_manifest_section(const std::string& root, const std::string& key, const std::optional<json::object>& value) {
    update_manifest(root, [&](json::object& m) {
        if (value) m[key] = *value;
        else m.erase(key);
    });
}

}  // namespace lamina
