// The initial conditions that an earlier 'lamina twin' made in the same folder: the next run starts from them. A mark beside
// them (ics/made.json), written once they are whole, holds the settings that decide them; without it, with another setting,
// or once the file has changed, they are made again.
#pragma once
#include <filesystem>
#include <string>

#include <boost/json.hpp>

#include "../base/util.h"

namespace lamina::twin_ics {

namespace json = boost::json;

// as monofonIC writes them; Compact: 'compact_ics' of --code pm; Swift: with SWIFT's masses. A run that takes them as
// monofonIC writes them does not start from one of the others, which hold other digits or fields.
inline constexpr const char *kPlain = "monofonIC", *kCompact = "compact", *kSwift = "swift";
inline const char* form_for(const std::string& code, bool full_snapshots) {
    return code == "swift" ? kSwift : code == "pm" && !full_snapshots ? kCompact : kPlain;
}

// of a twin.json: what decides the initial conditions (the field is the Lambda twin's: no dark energy of its own)
inline json::object decides(const json::object& twin) {
    json::object out;
    for (const char* k : {"box_mpc_h", "seed", "particles", "zstart", "lpt_order", "transfer", "inverted"})
        if (const json::value* v = twin.if_contains(k)) out[k] = *v;
    if (const json::value* c = twin.if_contains("cosmology"); c && c->is_object())
        for (const char* k : {"Omega_m", "Omega_b", "h", "sigma_8", "n_s"})
            if (const json::value* v = c->as_object().if_contains(k)) out[k] = *v;
    return out;
}

inline std::filesystem::path mark_of(const std::filesystem::path& run_folder) { return run_folder / "ics" / "made.json"; }

inline void mark(const std::filesystem::path& run_folder, const json::object& twin, const std::string& form) {
    const json::object m = {{"made_by", "lamina twin"}, {"settings", decides(twin)}, {"form", form},
                            {"stamp", cache_file_stamp((run_folder / "ics" / "ics.hdf5").string())}};
    write_text_atomic(mark_of(run_folder).string(), py_json_dumps(m, 2) + "\n");
}

// the form of those in 'run_folder' when a run with these settings (as its twin.json has them) can start from them; '' it cannot
inline std::string made_earlier(const std::filesystem::path& run_folder, const json::object& twin, const std::string& form) {
    const auto v = read_json_file(mark_of(run_folder).string());
    const json::object* m = v ? v->if_object() : nullptr;
    const json::value *settings = m ? m->if_contains("settings") : nullptr, *had = m ? m->if_contains("form") : nullptr, *stamp = m ? m->if_contains("stamp") : nullptr;
    const std::string ics = (run_folder / "ics" / "ics.hdf5").string();
    std::error_code ec;
    if (!settings || !had || !had->is_string() || !stamp || !std::filesystem::is_regular_file(ics, ec)) return "";
    if (*settings != json::value(decides(twin)) || *stamp != json::string(cache_file_stamp(ics))) return "";
    const std::string there(had->as_string());
    return there == form || there == kPlain ? there : "";
}

}  // namespace lamina::twin_ics
