// The Quijote simulations (Villaescusa-Navarro et al. 2020, ApJS 250, 2; quijote-simulations.readthedocs.io): periodic
// boxes of 1000 Mpc/h with 256^3 to 1024^3 cold dark matter particles that start on a regular grid. What Lamina knows
// of them: the sets and their cosmologies, where a box is on Globus and what to ask it for, and the names a converted
// box gets. Shared by 'lamina quijote' (tool_quijote.cc) and the app's Quijote window (app/quijote_dialog.cc).
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace lamina::quijote {

struct Params {
    double omega_m = 0, omega_b = 0, h = 0, n_s = 0, sigma8 = 0, m_nu = 0, w = -1;   // 0: not known (w: -1)
};
struct Set {
    const char* name;       // its folder under /Snapshots
    int n;                  // cold dark matter particles a side
    const char* runs;
    const char* ics;        // how its initial positions were made, at z = 127
    Params p;               // of every run; for 'varies' only what they share
    bool varies = false;    // a parameter that differs from run to run
    const char* about = "";
};
const std::vector<Set>& sets();
const Set* find_set(const std::string& name);

// The standard sets' snapshot numbers and redshifts (000 .. 004: z = 3, 2, 1, 0.5, 0)
const std::vector<std::pair<int, double>>& snapshots();
// Whether a set keeps those snapshots under those names (not the Big Sobol Sequence and the f_NL hypercubes)
bool standard_snapshots(const std::string& cosmology);

inline constexpr const char* kCollection = "e0eae0aa-5bca-11ea-9683-0e56c063f437";   // Globus, New York ("Rusty")
inline constexpr const char* kDocs = "https://quijote-simulations.readthedocs.io";

struct Download {
    std::vector<std::string> folders;    // on the collection, '/Snapshots/fiducial/0/snapdir_004/'
    std::string url;                     // the realization's folder in Globus' web app
    std::string into;                    // where the realization's folder belongs on this computer
    std::vector<std::string> commands;   // the same with Globus' own command-line program
    double gb = 0;                       // about what it takes (28 bytes a particle; the snapshots 2.5 times smaller)
};
// 'into': the folder that will hold '<cosmology>/<realization>'
Download download(const std::string& cosmology, const std::string& realization, const std::vector<int>& snaps, bool ics,
                  const std::string& into);
std::string download_folder(const std::string& data_root);   // <data root>/Quijote/download

std::string shell_quoted(const std::string& s);              // for a command the user may copy
// a folder of this computer as Globus names it: '/D/x' for Windows' 'D:/x', unchanged elsewhere
std::string globus_path(const std::string& folder);

std::string sim_name(const std::string& cosmology, const std::string& realization);   // Quijote-fiducial-0
// TNG's snapshot number whose redshift is nearest, and that redshift: the numbers Lamina's defaults, figures and labels
// go by (z = 0 is 099 there, Quijote's own 004 is TNG's z = 10)
std::pair<int, double> tng_snapshot(double z);

// The numbers of the first line of a hypercube's Cosmo_params.dat: Omega_m, Omega_b, h, n_s, sigma_8 and, in the
// neutrino and dark energy one, the neutrino masses' sum and w. false when the file does not look like that.
bool read_params(const std::string& file, Params& p);

}  // namespace lamina::quijote
