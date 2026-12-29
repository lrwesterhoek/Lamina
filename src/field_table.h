#ifndef LAMINA_FIELD_TABLE_H
#define LAMINA_FIELD_TABLE_H

/* Every grid file an output holds, in one table: the grids the binaries write in a run, the four mean-field grids and
   the optional extras 'lamina meanfield' writes after it. Its readers:
     - the binaries' output plan ('--list-outputs', input_output.cc), so tests/output_plan_check.sh holds the table to
       the files real runs write;
     - lamina (src/analysis/grids/fieldset.cc): FieldSet's fields, the mean-field grids' files, the coarse copies' rules,
       the velocity units, the disk plan;
     - Python's dtfelib.io, through python/dtfelib/field_table.json, which is 'lamina field-table --json' written out
       (tests/py_field_table_test.py checks the two agree);
     - the app's Explore can take its labels, units and colour hints from the same rows.
   Header-only and free of lamina's code, so the binaries (C++17) and lamina (C++20) both include it. */

namespace fieldtable {

// grid: a run grid FieldSet reads (dtfelib io.FIELDS); aux: a run grid FieldSet leaves out (the particles' scalar,
// the velocity's spread); mean: the four mean-field grids of 'lamina meanfield'; extra: its optional fields (--extra)
enum Group { kGrid, kAux, kMean, kExtra };

struct Row {
    const char *name;       // the field's name (FieldSet, Explore, the drivers); a mean row shares its run field's name
    Group group;
    const char *suffix;     // its file: grid and aux '<prefix>.<a_ or nothing><suffix>'; mean and extra rows the
                            // velocity grid's file with its 'vel' replaced by it ('<prefix>.a_vel' -> '<prefix>.a_phi')
    int ncomp;              // values a cell in 3D (the scalar rows: per scalar, times NO_SCALARS, one in every build
                            // the drivers make)
    int ncomp2d;            // ... in 2D
    bool ps_only;           // only PS-DTFE writes it
    double velocity_exp;    // stored in Gadget u-units: FieldSet's km/s are the values times a^velocity_exp (0.5 first
                            // moments, 1 second moments); -1 when the values carry no u-units
    const char *coarse;     // its 'lamina coarse' copy: "mean", "or" (bitmasks and flags), "mass" (the dispersion over the
                            // block's mass), "gas-mass" (over the mass of its gas), "" none
    bool from_density;      // an extra made from the density grid (its stamp records the density grid too)
    const char *word;       // what asks for it: the binaries' '--field' word (with '_a' for the cell average), the
                            // option 'lamina meanfield --extra' takes; "" when none does
    const char *source;     // what writes it
    const char *unit;       // its units as shown ("" for a dimensionless field or a count)
    const char *label;      // its name as shown
    bool diverging;         // signed about zero: a diverging colour map
    bool log;               // shown on a log scale by default
};

inline constexpr Row kRows[] = {
    // the run's grids, in dtfelib io.FIELDS's order
    {"density", kGrid, "den", 1, 1, false, -1, "mean", false, "density", "both binaries", "", "density ρ/ρ̄", false, true},
    {"velocity", kGrid, "vel", 3, 2, false, 0.5, "mean", false, "velocity", "both binaries", "km/s", "velocity", false, false},
    {"streams", kGrid, "streams", 1, 1, true, -1, "mean", false, "", "PS-DTFE, every grid pass", "", "stream count", false, false},
    {"hidden_streams", kGrid, "hidden_streams", 1, 1, true, -1, "or", false, "", "PS-DTFE, every grid pass", "",
     "hidden streams", false, false},
    {"caustic", kGrid, "caustic", 1, 1, true, -1, "or", false, "", "PS-DTFE --ps-caustics", "", "fold cells",
     false, false},
    {"caustic_class", kGrid, "causticClass", 1, 1, true, -1, "or", false, "", "PS-DTFE --ps-caustics (where strata are found)",
     "", "caustic class", false, false},
    {"tet_touch", kGrid, "tetTouch", 1, 1, true, -1, "mean", false, "", "PS-DTFE --exact", "", "tetrahedra touching", false,
     true},
    {"dispersion", kGrid, "velDisp", 1, 1, true, 1.0, "mass", false, "dispersion", "PS-DTFE", "(km/s)²",
     "velocity dispersion", false, true},
    {"dispersion_tensor", kGrid, "velDispTensor", 6, 3, true, 1.0, "mass", false, "dispersion", "PS-DTFE", "(km/s)²",
     "dispersion tensor", false, false},
    {"divergence", kGrid, "velDiv", 1, 1, false, 0.5, "mean", false, "divergence", "both binaries", "km/s/Mpc",
     "velocity divergence", true, false},
    {"shear", kGrid, "velShear", 5, 2, false, 0.5, "mean", false, "shear", "both binaries", "km/s/Mpc", "shear", true, false},
    {"vorticity", kGrid, "velVort", 3, 1, false, 0.5, "mean", false, "vorticity", "both binaries", "km/s/Mpc", "vorticity",
     true, false},
    {"gradient", kGrid, "velGrad", 9, 4, false, 0.5, "mean", false, "gradient", "both binaries", "km/s/Mpc",
     "velocity gradient", true, false},
    {"divergence_streams", kGrid, "velDivStreams", 1, 1, true, 0.5, "mean", false, "",
     "PS-DTFE face gradient (--ps-stream-twins divergence)", "km/s/Mpc", "velocity divergence (stream average ⟨∇v⟩)", true,
     false},
    {"gradient_streams", kGrid, "velGradStreams", 9, 4, true, 0.5, "mean", false, "",
     "PS-DTFE face gradient (--ps-stream-twins gradient)", "km/s/Mpc", "velocity gradient (stream average ⟨∇v⟩)", true,
     false},
    {"shear_streams", kGrid, "velShearStreams", 5, 2, true, 0.5, "mean", false, "",
     "PS-DTFE face gradient (--ps-stream-twins shear)", "km/s/Mpc", "shear (stream average ⟨∇v⟩)", true, false},
    {"vorticity_streams", kGrid, "velVortStreams", 3, 1, true, 0.5, "mean", false, "",
     "PS-DTFE face gradient (--ps-stream-twins vorticity)", "km/s/Mpc", "vorticity (stream average ⟨∇v⟩)", true, false},
    {"mass_flux_divergence", kGrid, "massFluxDiv", 1, 1, true, 0.5, "mean", false, "",
     "PS-DTFE face gradient (not --ps-no-mass-flux)", "km/s/Mpc", "mass flux divergence", true, false},
    // PS-DTFE's density-weighted velocity and its derivatives (Hahn, Angulo & Abel 2015): the streams weighted by their
    // density, where the velocity rows weigh them equally (the exact CPU deposit; PS_DENSITY_WEIGHTED in the drivers)
    {"velocity_rho", kGrid, "velRho", 3, 2, true, 0.5, "mean", false, "velocityRho", "PS-DTFE (--exact, velocityRho_a)",
     "km/s", "density-weighted velocity", false, false},
    {"divergence_rho", kGrid, "velDivRho", 1, 1, true, 0.5, "mean", false, "divergenceRho",
     "PS-DTFE (--exact, face gradient, divergenceRho_a)", "km/s/Mpc", "density-weighted divergence", true, false},
    {"shear_rho", kGrid, "velShearRho", 5, 2, true, 0.5, "mean", false, "shearRho",
     "PS-DTFE (--exact, face gradient, shearRho_a)", "km/s/Mpc", "density-weighted shear", true, false},
    {"vorticity_rho", kGrid, "velVortRho", 3, 1, true, 0.5, "mean", false, "vorticityRho",
     "PS-DTFE (--exact, face gradient, vorticityRho_a)", "km/s/Mpc", "density-weighted vorticity", true, false},
    // the run's grids outside FieldSet
    {"scalar", kAux, "scalar", 1, 1, false, -1, "mean", false, "scalar", "both binaries (--scalar-dataset)", "",
     "per-particle scalar", false, false},
    {"scalar_gradient", kAux, "scalarGrad", 3, 2, false, -1, "mean", false, "scalarGradient",
     "both binaries (--scalar-dataset)", "", "scalar gradient", false, false},
    {"velocity_std", kAux, "velStd", 1, 1, false, 0.5, "mean", false, "velocityStd", "DTFE (--average-method 2)", "km/s",
     "velocity spread in the cell", false, false},
    // PS-DTFE '--ps-cell-streams': the per-stream maps made from its records at the end of the run, or by 'lamina
    // streams' for an older output (src/cell_stream_maps.h); 3D only
    {"cell_streams", kAux, "cellStreams", 1, 1, true, -1, "", false, "", "PS-DTFE --ps-cell-streams (or lamina streams)",
     "", "streams (pieces)", false, false},
    {"cell_streams_major", kAux, "cellStreamsMajor", 1, 1, true, -1, "", false, "",
     "PS-DTFE --ps-cell-streams (or lamina streams)", "", "streams covering ≥5% of the cell", false, false},
    {"stream1_density", kAux, "stream1Den", 1, 1, true, -1, "", false, "", "PS-DTFE --ps-cell-streams (or lamina streams)",
     "", "heaviest stream's density ρ₁/ρ̄", false, true},
    {"stream2_density", kAux, "stream2Den", 1, 1, true, -1, "", false, "", "PS-DTFE --ps-cell-streams (or lamina streams)",
     "", "second stream's density ρ₂/ρ̄", false, true},
    {"stream1_share", kAux, "stream1Share", 1, 1, true, -1, "", false, "", "PS-DTFE --ps-cell-streams (or lamina streams)",
     "", "heaviest stream's share of the cell's mass", false, false},
    // PS-DTFE '--ps-annihilation' (dtfe/ps_annihilation_run.cc); 3D only
    {"annihilation", kAux, "annihilation", 1, 1, true, -1, "mean", false, "", "PS-DTFE --ps-annihilation", "",
     "annihilation signal ⟨ρ²⟩/ρ̄²", false, true},
    {"annihilation_same", kAux, "annihilationSame", 1, 1, true, -1, "mean", false, "", "PS-DTFE --ps-annihilation", "",
     "annihilation signal within one stream", false, true},
    // 'lamina fold-class' (analysis/tools/tool_foldclass.cc); 3D only
    {"fold_class", kAux, "foldClass", 1, 1, true, -1, "mean", false, "", "lamina fold-class", "",
     "fold class", false, false},
    // 'lamina nexus' (analysis/tools/tool_nexus.cc); 3D only
    {"nexus_class", kAux, "nexusClass", 1, 1, false, -1, "mean", false, "", "lamina nexus", "",
     "NEXUS+ class", false, false},
    // 'lamina tng-fields' (analysis/tools/tool_tngfields.cc): the values of TNG's own snapshot files; 3D only
    {"tng_potential", kAux, "tngPhi", 1, 1, false, -1, "mean", false, "", "lamina tng-fields", "(km/s)²",
     "TNG's potential φ", true, false},
    {"tng_dispersion", kAux, "tngVelDisp", 1, 1, false, -1, "mean", false, "", "lamina tng-fields", "(km/s)²",
     "TNG's velocity dispersion", false, true},
    {"gas_density", kAux, "gasDen", 1, 1, false, -1, "mean", false, "", "lamina tng-fields", "", "gas density ρ/ρ̄",
     false, true},
    {"gas_temperature", kAux, "gasTemp", 1, 1, false, -1, "gas-mass", false, "", "lamina tng-fields", "K", "gas temperature",
     false, true},
    {"gas_metallicity", kAux, "gasMetal", 1, 1, false, -1, "gas-mass", false, "", "lamina tng-fields", "solar",
     "gas metallicity", false, true},
    {"gas_magnetic", kAux, "gasB", 1, 1, false, -1, "mean", false, "", "lamina tng-fields", "µG", "magnetic field", false,
     true},
    // 'lamina meanfield': the mean field ∇⟨v⟩ of the '_a' velocity, after a PS-DTFE run (MEAN_FIELD_GRIDS)
    {"divergence", kMean, "velDivMean", 1, 1, false, 0.5, "mean", false, "", "lamina meanfield", "km/s/Mpc",
     "velocity divergence (mean field ∇⟨v⟩)", true, false},
    {"shear", kMean, "velShearMean", 5, 2, false, 0.5, "mean", false, "", "lamina meanfield", "km/s/Mpc",
     "shear (mean field ∇⟨v⟩)", true, false},
    {"vorticity", kMean, "velVortMean", 3, 1, false, 0.5, "", false, "", "lamina meanfield", "km/s/Mpc",
     "vorticity (mean field ∇⟨v⟩)", true, false},
    {"gradient", kMean, "velGradMean", 9, 4, false, 0.5, "", false, "", "lamina meanfield", "km/s/Mpc",
     "velocity gradient (mean field ∇⟨v⟩)", true, false},
    // 'lamina meanfield --extra' (MEAN_FIELD_EXTRA), in the order it writes them
    {"potential", kExtra, "phi", 1, 1, false, -1, "", true, "potential", "lamina meanfield --extra", "(km/s)²",
     "potential φ", true, false},
    {"tidal", kExtra, "tidal", 6, 3, false, -1, "", true, "tidal", "lamina meanfield --extra", "", "tidal tensor", true,
     false},
    {"acceleration", kExtra, "accel", 3, 2, false, -1, "", true, "acceleration", "lamina meanfield --extra", "(km/s)²/Mpc",
     "acceleration −∇φ", true, false},
    {"velocity_linear", kExtra, "velLin", 3, 2, false, -1, "", true, "velocity_linear", "lamina meanfield --extra", "km/s",
     "linear velocity", true, false},
    // (these two a run with the exact deposit writes itself, as their cell averages: '--field densityGradient_a
    // momentum_a', 3D; then 'lamina meanfield' keeps the run's files)
    {"density_gradient", kExtra, "denGrad", 3, 2, false, -1, "", true, "density_gradient",
     "lamina meanfield --extra, or the run (--exact, densityGradient_a)", "1/Mpc", "density gradient ∇δ", true, false},
    {"momentum", kExtra, "momentum", 3, 2, false, 0.5, "", true, "momentum",
     "lamina meanfield --extra, or the run (--exact, momentum_a)", "km/s", "momentum ρ/ρ̄ v", true, false},
    {"qcriterion", kExtra, "velQ", 1, 1, false, 1.0, "", false, "qcriterion", "lamina meanfield --extra", "(km/s/Mpc)²",
     "Q-criterion", true, false},
    {"helicity", kExtra, "velHelicity", 1, 1, false, 1.0, "", false, "helicity", "lamina meanfield --extra", "(km/s)²/Mpc",
     "helicity v·ω", true, false},
    {"velocity_curl_free", kExtra, "velCurlFree", 3, 2, false, 0.5, "", false, "helmholtz", "lamina meanfield --extra",
     "km/s", "curl-free velocity", true, false},
    {"velocity_rotational", kExtra, "velRot", 3, 2, false, 0.5, "", false, "helmholtz", "lamina meanfield --extra", "km/s",
     "rotational velocity", true, false},
};
inline constexpr int kRowCount = int( sizeof(kRows) / sizeof(kRows[0]) );

// The options 'lamina meanfield --extra' and MEAN_FIELD_EXTRA take, in the order their messages list them (each a row's
// 'word'; 'helmholtz' writes two fields).
inline constexpr const char *kExtraOptions[] = {"potential", "qcriterion", "helicity", "helmholtz", "tidal",
                                                "acceleration", "velocity_linear", "momentum", "density_gradient"};

inline constexpr const char *groupName(Group g)
{
    return g == kGrid ? "grid" : g == kAux ? "aux" : g == kMean ? "mean" : "extra";
}

inline constexpr bool same(const char *a, const char *b)
{
    for (; *a != '\0' and *a == *b; ++a, ++b) {}
    return *a == *b;
}

// the row of a field in a group; nullptr when there is none (usable in a constant expression)
inline constexpr const Row *find(const char *name, Group group)
{
    for (const Row &r : kRows)
        if ( r.group == group and same( r.name, name ) ) return &r;
    return nullptr;
}

// the values a cell of a field's grid holds in a build of 'dim' dimensions (a scalar row: per scalar)
inline constexpr int comps(const char *name, Group group, int dim)
{
    for (const Row &r : kRows)      // (not through 'find': under -fsanitize=undefined g++ takes no address for a constant)
        if ( r.group == group and same( r.name, name ) ) return dim == 2 ? r.ncomp2d : r.ncomp;
    return -1;
}

} // namespace fieldtable

#endif
