// The optional fields the app offers beside the run's own: the mean field's (lamina meanfield --extra, MEAN_FIELD_EXTRA;
// also the Runs tab's Make missing files…), PS-DTFE's stream-averaged derivatives (PS_STREAM_TWINS) and the
// density-weighted velocity (PS_DENSITY_WEIGHTED). Their labels are the field table's.
#pragma once

#include <cstddef>
#include <string>

#include "../analysis/jobs/launcher_text.h"
#include "../field_table.h"

namespace lamina::app {

struct FieldTick {
    const char *option, *tip;
};
inline constexpr FieldTick kMeanFieldExtras[] = {
    {"potential", ""},
    {"qcriterion", "(|Ω|² − |S|²)/2: positive where rotation beats strain"},
    {"helicity", ""},
    {"helmholtz", "The velocity's curl-free and rotational parts"},
    {"tidal", "∂ᵢ∂ⱼ∇⁻²δ; its trace is the density contrast"},
    {"acceleration", ""},
    {"velocity_linear", "−aHf∇∇⁻²δ, in km/s"},
    {"momentum", ""},
    {"density_gradient", ""},
};

// the same options in the same order as the field table's (src/field_table.h: lamina meanfield --extra takes these)
constexpr bool extras_match_table() {
    if (sizeof(kMeanFieldExtras) / sizeof(kMeanFieldExtras[0]) !=
        sizeof(fieldtable::kExtraOptions) / sizeof(fieldtable::kExtraOptions[0]))
        return false;
    for (size_t i = 0; i < sizeof(kMeanFieldExtras) / sizeof(kMeanFieldExtras[0]); ++i)
        if (!fieldtable::same(kMeanFieldExtras[i].option, fieldtable::kExtraOptions[i])) return false;
    return true;
}
static_assert(extras_match_table(), "mean_field_extras.h: the options differ from src/field_table.h kExtraOptions");

using texts::extra_label;

inline constexpr FieldTick kStreamTwins[] = {{"divergence", ""}, {"gradient", ""}, {"shear", ""}, {"vorticity", ""}};

inline constexpr FieldTick kDensityWeighted[] = {
    {"velocity", "Σρv/Σρ over the streams"}, {"divergence", ""}, {"shear", ""}, {"vorticity", ""}};

// a twin's or density-weighted field's label: its field's own (the row says which average)
inline std::string base_label(const std::string& option) { return texts::field_label(option, option); }

}  // namespace lamina::app
