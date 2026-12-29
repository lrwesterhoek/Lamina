// The folders of the Settings window, one value each for the whole app: every tab and window reads them here. The data
// folder is the jobs' own data_root; the analysis cache folder is jobs::analysis_cache_dir.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QDir>
#include <QSettings>
#include <QString>
#include <boost/json.hpp>

#include "../analysis/jobs/jobs.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/grids/tess_cache.h"

namespace lamina::app {

struct Folders {
    std::string scratch;         // full-resolution grids of a run, on a local disk; '' none
    std::string tessellation;    // kept tessellations; '' in the scratch folder, else beside the data
    std::string figures;         // '' jobs::figures_root()
    bool operator==(const Folders& o) const {
        return scratch == o.scratch && tessellation == o.tessellation && figures == o.figures;
    }
};

namespace detail {
struct FoldersState {
    Folders now;
    std::vector<std::function<void()>> told;
};
inline FoldersState& folders_state() {
    static FoldersState s;
    return s;
}
}  // namespace detail

inline const Folders& folders() { return detail::folders_state().now; }

// where a run keeps a tessellation: the folder set, else the one of the scratch folder; '' beside the data
inline std::string kept_tessellations(const Folders& f = folders()) {
    if (!f.tessellation.empty()) return f.tessellation;
    return f.scratch.empty() ? "" : tessellation_folder(jobs::detail::expanded(f.scratch));
}
inline std::string figures_folder(const Folders& f = folders()) { return f.figures.empty() ? jobs::figures_root() : f.figures; }

// called after a change, for as long as the app runs
inline void on_folders_changed(std::function<void()> f) { detail::folders_state().told.push_back(std::move(f)); }

// settings: where they are kept (null: for this session only)
inline void set_folders(const Folders& f, QSettings* settings) {
    auto& s = detail::folders_state();
    if (settings) {
        settings->setValue("folders/scratch", QString::fromStdString(f.scratch));
        settings->setValue("folders/tessellation", QString::fromStdString(f.tessellation));
        settings->setValue("folders/figures", QString::fromStdString(f.figures));
    }
    if (f == s.now) return;
    s.now = f;
    for (size_t k = 0; k < s.told.size(); k++) s.told[k]();
}

// as kept; a folder never set here comes from the jobs of an older version, which had one each
inline Folders kept_folders(QSettings* settings) {
    Folders out;
    if (!settings) return out;
    auto job = [&](const char* kind, const char* key) -> std::string {
        boost::system::error_code ec;
        const auto v = boost::json::parse(settings->value(kind, "").toString().toStdString(), ec);
        if (ec || !v.is_object()) return "";
        const auto* t = v.as_object().if_contains(key);
        return t && t->is_string() ? std::string(t->as_string()) : "";
    };
    // (the figures folder of a job was always written out: the default ones are not a choice)
    const auto chosen = [](const std::string& folder) {
        return !folder.empty() && jobs::detail::expanded(folder) != jobs::figures_root() &&
               jobs::detail::expanded(folder) != jobs::places().repo + "/python/figures";
    };
    auto get = [&](const char* key, std::vector<const char*> kinds, const char* old) -> std::string {
        if (settings->contains(key)) return settings->value(key).toString().toStdString();
        for (const char* kind : kinds)
            if (const std::string t = job(kind, old); chosen(t)) return t;
        return "";
    };
    out.scratch = get("folders/scratch", {"spec", "pipeline", "custom"}, "scratch_dir");
    out.tessellation = get("folders/tessellation", {"spec", "pipeline", "custom"}, "tess_cache");
    out.figures = get("folders/figures", {"plots", "pipeline"}, "figures_root");
    return out;
}

// where one kind of save or export went last, and the next one starts: the home folder while there is none, or it is gone
class LastFolder {
public:
    LastFolder(QSettings* settings, const char* key) : settings_(settings), key_(key) {}
    QString get() const {
        const QString f = settings_ ? settings_->value(key_).toString() : now_;
        return !f.isEmpty() && QDir(f).exists() ? f : QDir::homePath();
    }
    void set(const QString& folder) {
        now_ = folder;
        if (settings_) settings_->setValue(key_, folder);
    }

private:
    QSettings* settings_;                // (null: for this session only)
    const char* key_;
    QString now_;
};

}  // namespace lamina::app
