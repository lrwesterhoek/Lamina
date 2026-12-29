// The universe that a box set is made in (lamina box-set), and the redshifts at which two universes have the same growth.
#pragma once
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "../base/expansion.h"
#include "../runs/twin_presets.h"

namespace lamina {

namespace json = boost::json;

// lamina twin's universe (matter and a cosmological constant) unless told otherwise
struct SetModel {
    double omega_m = kTwinOmegaM, sigma_8 = kTwinSigma8;      // (sigma_8 today, as a cosmological constant would have it)
    bool dark_energy = true;
    DarkEnergy de;

    bool operator==(const SetModel& o) const;
    bool usual() const { return *this == SetModel(); }
    double omega_l() const;
    double start() const { return twin_start(omega_m, sigma_8); }      // the redshift its boxes start at
    // where it differs from another one, lamina twin's own unless told: "no dark energy", "w0 = -0.7"; '' nowhere
    std::string words(const SetModel& other) const;
    std::string words() const { return words(SetModel()); }
    std::vector<std::string> twin_options() const;     // of lamina twin
    json::object to_json() const;                      // the keys of twin.json's "cosmology" ({} for the usual universe)
    static SetModel from(const json::object* cosmology);
    // sigma_8 of the linear field at redshift z: two universes with the same one have the same growth
    double growth(double z) const;
    // the redshift at which this universe has the growth 'g'; nullopt: it never has
    std::optional<double> redshift_of_growth(double g) const;
};

}  // namespace lamina
