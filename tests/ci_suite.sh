#!/usr/bin/env bash
# The Linux CI suite: ONE list shared by .github/workflows/ci.yml and the Dockerfile so the two cannot drift.
# Several stages may be given; the first failing suite stops the run
# (CI_KEEP_GOING=1 reports every failure and goes on). Every exit lists the steps with their wall times.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"
source "${SCRIPT_DIR}/lib.sh"   # PY: the python with numpy and h5py
ARCH="${ARCH_FLAGS:--mtune=generic}"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
# a step's header closes the step before it with its wall seconds; the list is printed at every exit (step_report)
STEP_NAME=""; STEP_T0=$SECONDS; STEP_LOG=(); STEP_FAILED=()
step_close() {
    if [ -n "$STEP_NAME" ]; then STEP_LOG+=( "$(printf '%6d s  %s' $((SECONDS - STEP_T0)) "$STEP_NAME")" ); fi
    STEP_NAME=""
}
step() { step_close; STEP_NAME="$*"; STEP_T0=$SECONDS; echo; echo "==== $*"; }
step_report() {
    step_close
    [ -n "${STEP_LOG[*]-}" ] || return 0      # (the usage text, an unknown stage: no step ran)
    echo; echo "==== the steps' wall times"
    local l
    for l in ${STEP_LOG[@]+"${STEP_LOG[@]}"}; do echo "$l"; done
}
# Windows: the Python suites look for the programs without .exe. Copies, only while the suites run: Lamina would start an old one for
# the program that a later make built (by Python: cp and rm take one name for the other there)
WIN_NAMES=0
win_names() {   # make | drop
    on_windows || return 0
    [ "$1" = make ] || [ "$WIN_NAMES" = 1 ] || return 0
    WIN_NAMES=1
    "$PY" - "$1" <<'PY'
import glob, os, shutil, sys
for f in glob.glob("*DTFE*.exe") + glob.glob("lamina*.exe"):
    to = f[:-4]
    if sys.argv[1] == "drop":
        if to in os.listdir("."):
            os.remove(to)
    elif to not in os.listdir(".") or os.stat(to).st_mtime_ns != os.stat(f).st_mtime_ns:
        shutil.copy2(f, to)
PY
}
trap 'step_report; win_names drop || true' EXIT
if [ "${CI_KEEP_GOING:-0}" = 1 ]; then
    set +e -E
    step_failed() {   # a stage's step once, whatever number of its commands fail
        local rc=$1 name="${STAGE:-}: ${STEP_NAME:-before the first step}" f
        echo "==== FAILED (exit $rc), going on: $name"
        for f in ${STEP_FAILED[@]+"${STEP_FAILED[@]}"}; do [ "$f" = "$name" ] && return 0; done
        STEP_FAILED+=( "$name" )
    }
    trap 'step_failed $?' ERR
fi

# make, and no place in our sources that the compiler warns of, under gcc 13 (GitHub's and the Dockerfile's: another compiler
# warns of other things)
make_counted() {
    local log n
    log="$(mktemp)"
    make "$@" 2>&1 | tee "$log"
    # (a header reached by two ways, src/dtfe/../message.h, counts once)
    n="$(awk '/^(\.\/)?src\/[^ ]+: warning: / { while (sub(/\/[^\/.]+\/\.\.\//, "/")) ; if (!seen[$0]++) n++ } END { print n + 0 }' "$log")"
    rm -f "$log"
    [ "$(g++ -dumpversion 2>/dev/null)" = 13 ] || return 0
    echo "warnings: $n"
    [ "$n" = 0 ] || { echo "FAIL: the compiler warns of places in our sources (above)"; return 1; }
}

stage_build() {
    step "build: the single pair"
    make deps-check
    make DTFE PS-DTFE ARCH_FLAGS="$ARCH" -j"$JOBS"
    step "build: the double pair (DOUBLE=1)"
    make DTFE PS-DTFE DOUBLE=1 ARCH_FLAGS="$ARCH" -j"$JOBS"
    step "build: the 2D pair (DIM=2)"
    make DTFE PS-DTFE DIM=2 ARCH_FLAGS="$ARCH" -j"$JOBS"
    ./DTFE --version; ./PS-DTFE --version; ./DTFE-double --version; ./PS-DTFE-double --version
    ./DTFE-2d --version; ./PS-DTFE-2d --version
    step "build: lamina (voids, slice stacks and the analysis tools)"
    make_counted lamina ARCH_FLAGS="$ARCH" -j"$JOBS"
    # the Qt app (the launcher: job tabs, run panel, Runs, Explore); the core stage's app suites need it
    step "build: lamina-app (the Qt app)"
    make_counted lamina-app ARCH_FLAGS="$ARCH" -j"$JOBS"
}

# the suites that run the programs (also the double pass, but for face_sweep_check, interlacing_check, pm_force_check,
# view_kernels_check, app_parts_check, smooth3d_check, flat_delaunay_check, the suites with stored grids and dtfe_particle_store_test, which read no precision)
run_program_suites() {
    step "standard DTFE regression (stored reference)"; env -u LAMINA_TEST_REFERENCE_DIR "$PY" tests/run_tests.py
    step "standard DTFE Monte-Carlo average (unbiased, split-invariant)"; tests/dtfe_mc_average_check.sh --no-build
    # the face method: its geometry against exact references, then standard DTFE's
    # --face-gradient against the per-tetrahedron gradient
    if [ "${LAMINA_TEST_PRECISION:-single}" != double ]; then   # header-only, compiled here with fixed flags
        step "face sweep geometry (sections, pieces, Gauss on a tessellation)"; tests/face_sweep_check.sh --no-build
    fi
    step "standard DTFE --face-gradient (== the per-tet gradient; threads, deposits, splits)"; tests/dtfe_face_gradient_check.sh --no-build
    # the run-wide fixed-point units: the exact '_a' grids byte-identical at any split
    step "standard DTFE split independence (run-wide units)"; tests/split_bytes_check.sh --no-build
    if [ "${LAMINA_TEST_PRECISION:-single}" != double ]; then
        step "the programs' own tessellation == CGAL's, the sweep's tetrahedra close up"; tests/flat_delaunay_check.sh --no-build
        step "a comparison of grids turns red for a cell's mass in the next cell, a tile left out, a plane twice"; "$PY" tests/compare_grids_test.py
        step "every field and option of standard DTFE == stored grids and a brute force"; "$PY" tests/dtfe_fields_test.py --no-build
        step "every field and option of PS-DTFE == stored grids and a brute force"; "$PY" tests/ps_fields_test.py --no-build
        step "standard DTFE in one sweep == partition by partition"; "$PY" tests/dtfe_sweep_test.py --no-build
        step "standard DTFE's sweep at its limits: few particles, thin boxes, crowds, bad input, a full disk, parts of the box"; "$PY" tests/dtfe_limits_test.py --no-build
        step "NGP, CIC, TSC and PCS == the B-splines written out, all of the mass"; "$PY" tests/mass_schemes_test.py --no-build
        step "standard DTFE's particles on disk (--particle-store) == in memory"; "$PY" tests/dtfe_particle_store_test.py --no-build
        step "PS-DTFE: its own tessellation and shared faces == CGAL, tetrahedron by tetrahedron"; "$PY" tests/ps_flat_partition_test.py
        step "PS-DTFE: the fields at the cell centres (--point-values) == a search at each"; "$PY" tests/ps_point_values_test.py --no-build
        step "PS-DTFE: the exact averages in one sweep == partition by partition"; "$PY" tests/ps_grid_sweep_test.py --no-build
        step "PS-DTFE: values at points and kept tessellations from the sweep == partition by partition"; "$PY" tests/ps_sweep_points_test.py --no-build
        step "PS-DTFE: periodic boxes of every kind in one sweep == a brute force"; "$PY" tests/ps_boxes_test.py --no-build
        step "what keeps a run off the sweep of the box, and a killed sweep"; "$PY" tests/sweep_only_test.py --no-build
    fi
    step "PS-DTFE --face-gradient (the mean flow: conservative, pancake folds, splits, window, dtfelib)"; tests/ps_face_gradient_check.sh --no-build
    # method 2, the redshift cone and the grid's point values: closed forms, other code paths and stored
    # golden values (the user-sampling part needs libDTFE: a SKIP line here, run by the variants stage)
    step "standard DTFE sampling variants (method 2, redshift cone; golden)"; tests/dtfe_sampling_check.sh --no-build
    step "the reading: every layout of a snapshot and its initial positions == HDF5's and the general reader's"; "$PY" tests/reading_test.py --no-build
    step "PS-DTFE smoke test";                  tests/ps_smoke_test.sh --no-build
    step "PS-DTFE regression (analytic pancake)"; "$PY" tests/ps_regression_test.py --no-build
    step "3D crossed waves";                    "$PY" tests/ps_3d_test.py --no-build
    step "single-stream convergence";           "$PY" tests/ps_convergence_test.py --no-build
    step "PS vs standard DTFE (single stream)"; "$PY" tests/ps_standard_cross_check.py --no-build
    step "exact and sampled deposit";           tests/ps_deposit_check.sh --no-build
    step "halo release";                        tests/ps_halo_release_check.sh --no-build
    step "vertex mass";                         tests/ps_vertex_mass_check.sh --no-build
    step "flat tets";                           tests/ps_flat_tets_check.sh --no-build
    step "the exact deposit from the tetrahedra's edges (--ps-map) == cell by cell"; "$PY" tests/ps_map_test.py --no-build
    step "the annihilation signal (--ps-annihilation): slabs of a known density, the density at points"; "$PY" tests/ps_annihilation_test.py --no-build
    step "lattice elements";                    tests/ps_lattice_check.sh --no-build
    step "the smooth sheet (--ps-elements smooth)"; "$PY" tests/ps_smooth_test.py --no-build
    step "cell streams (Delaunay)";             tests/ps_cell_streams_check.sh --no-build
    step "volume weighted";                     tests/ps_volume_weighted_check.sh --no-build
    step "parallel == serial";                  tests/ps_parallel_check.sh --no-build
    step "partition / padding independence";     tests/ps_partition_padding_check.sh --no-build
    step "a split run against the one domain (every output grid)"; tests/ps_split_merge_check.sh --no-build
    step "periodic seam (exact periodic copies)"; tests/ps_periodic_seam_check.sh --no-build
    step "slab-mode deposit == serial";         tests/ps_slab_deposit_check.sh --no-build
    step "exact mass grid (CPU fixed point)";   tests/ps_mass_exact_check.sh --no-build
    step "exact moment grids (fixed point; thread-count independent)"; tests/ps_fixed_moments_check.sh --no-build
    step "caustic stratification";              tests/ps_caustic_class_check.sh --no-build
    step "tessellation cache";                  tests/ps_tessellation_cache_check.sh --no-build
    step "particles on disk (--particle-store) == in memory"; tests/ps_particle_store_check.sh --no-build
    step "PS point evaluation";                 tests/ps_point_eval_check.sh --no-build
    step "PS points in the grids' conventions"; tests/ps_point_conventions_check.sh --no-build
    step "standard point evaluation";           tests/dtfe_point_eval_check.sh --no-build
    step "exact point location + --serve";      tests/point_exact_serve_check.sh --no-build
    step "slice stacks (point and exact)";      tests/pointeval_stack_check.sh --no-build
    step "exact hidden-streams flag";           tests/ps_hidden_streams_check.sh --no-build
    step "window == full run";                  tests/ps_window_check.sh --no-build
    step "non-periodic suite";                  "$PY" tests/ps_nonperiodic_test.py --no-build
    step "batch drivers (the scripts hand over to lamina run)"; tests/run_scripts_check.sh --no-build
    # the drivers' disk check: every file the binaries list ('--list-outputs') against real runs, and
    # 'lamina diskplan' against a run followed by 'lamina meanfield' and 'lamina coarse'
    step "output plans (--list-outputs, lamina diskplan)"; tests/output_plan_check.sh --no-build
    if [ "${LAMINA_TEST_PRECISION:-single}" != double ]; then
        step "coarse and fast-read copies made with the grids == lamina's own"; "$PY" tests/grid_copies_test.py --no-build
    fi
    # dtfelib's mean-field velocity derivatives (a PS grid given standard DTFE's grad<v>), checked against the
    # standard binary's own a_velDiv / a_velGrad and a PS run; single and double pair alike
    step "mean-field velocity derivatives"; MPLBACKEND=Agg "$PY" tests/py_meanfield_test.py
    # the exact momentum and density gradient the runs deposit themselves (momentum_a, densityGradient_a), and lamina run's
    # MEAN_FIELD_EXTRA giving them to the run, lamina meanfield keeping them, Explore listing them
    step "exact momentum and density gradient from the runs"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_exact_extras_test.py
    # PS-DTFE's density-weighted velocity and its divergence, shear, vorticity (Hahn et al. 2015), PS_DENSITY_WEIGHTED
    step "density-weighted velocity and derivatives"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_density_weighted_test.py
    if [ "${LAMINA_TEST_PRECISION:-single}" != double ]; then   # its unit in both precisions; end to end ./DTFE, ./PS-DTFE
        step "interlacing (unit, 2D + 3D)";         tests/interlacing_check.sh
        step "a DMO run's particle-mesh force and its transforms (lamina dmo --code pm) against double-precision FFTW"; tests/pm_force_check.sh
        step "Explore's line filters, line sums and derived fields against the plain formulas"; tests/view_kernels_check.sh
        step "the app's worker thread and an overlay's finds"; tests/app_parts_check.sh
        step "the void tools' smoothing, extrema, Hessian and potential against the plain ways"; tests/smooth3d_check.sh
    fi
    step "composite server split";              tests/serve_split_check.sh --no-build
    step "flat meshes (--flat-mesh): point values bit-identical without reloads"; tests/ps_flat_mesh_check.sh --no-build
    step "ordered merge, crash-safe outputs, progress"; tests/ps_runtime_check.sh --no-build
    step "resume of a killed partitioned run";  tests/ps_resume_check.sh --no-build
    step "resume of a killed partitioned standard run"; tests/dtfe_resume_check.sh --no-build
    step "run modes (gentle / balanced / performance)"; tests/run_mode_check.sh --no-build
    step "the programs' defaults: the removed GPU options, the checkpoint key's lines, the padding, the '_a' average"; tests/defaults_check.sh --no-build
    step "resume with --sample-points";         tests/ps_resume_points_check.sh --no-build
}

# The oldest supported Python (pyproject: >= 3.10) must PARSE every file: a PEP 701 f-string (3.12) is a
# SyntaxError there, and the suites run under a newer interpreter that cannot see it.
old_python_parse() {
    local p
    for p in ${OLD_PYTHON:-} python3.10 python3.11; do
        if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info >= (3, 12))' 2>/dev/null; then
            "$p" - python tests <<'EOF'
import sys, pathlib
bad = n = 0
for root in sys.argv[1:]:
    for f in sorted(pathlib.Path(root).rglob("*.py")):
        if {"tmp", "__pycache__", "cache", "figures"} & set(f.parts):
            continue
        n += 1
        try:
            compile(f.read_bytes(), str(f), "exec", dont_inherit=True)
        except SyntaxError as e:
            print(f"  {f}:{e.lineno}: {e.msg}")
            bad += 1
print(f"  {n} files parsed under Python {sys.version.split()[0]}: " + (f"{bad} FAILED" if bad else "all OK"))
sys.exit(1 if bad else 0)
EOF
            return
        fi
    done
    echo "  no python3.10 / python3.11 on PATH: the oldest-Python parse check skipped"
    [ "${1:-}" != "required" ]          # the oldpy stage: a skip is a failure
}

stage_programs() {
    unset LAMINA_TEST_PRECISION
    step "every .py parses under the oldest supported Python"; old_python_parse
    run_program_suites
    # against the single pair (the double stage does not repeat them): the memory model's predictions against a measured peak,
    # and the out-of-core accumulators bit-identical to in-RAM runs
    step "auto-tune (memory model, budget, splits)"; tests/ps_auto_tune_check.sh --no-build
    # the standard binary's tuner too (its report, the counted padded vertices of the run's own split, the
    # user's thread count, the SUMMARY's memory model line)
    step "standard auto-tune (report, counted split, memory model)"; tests/dtfe_auto_tune_check.sh --no-build
    step "--scratch-dir (out-of-core accumulators)"; tests/ps_scratch_check.sh --no-build
}

# the analysis tools and the app
stage_analysis() {
    unset LAMINA_TEST_PRECISION
    # ps_caustic_class_check.sh leaves the crossed-waves run (pcc_out.*) under the temp root, which the caustic-skeleton
    # test's real-grid half reads (else it is a SKIP, not a pass): made here where the program suites have not run
    [ "${PROGRAMS_RUN:-0}" = 1 ] || { step "caustic stratification (its run, for the next suite)"; tests/ps_caustic_class_check.sh --no-build; }
    step "dtfelib python suite (synthetic tier; the data-backed tier skips without simulation data)"; "$PY" tests/py_dtfelib_test.py
    # the suites' own contract: skips that LAMINA_TEST_REQUIRED=1 turns into failures, which the double
    # stage relies on, and run_tests.py's regression SKIP in a fresh reference folder, which it does not
    step "skip / fail contract of run_tests.py and ps_double_check.sh"; tests/run_tests_check.sh --no-build
    # the void analyses, one suite each (synthetic; the data-backed parts skip without simulation data)
    step "lamina voids: voids made by hand, --python against stored catalogues, the default rules, --json, --status"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_voids_test.py
    step "lamina profiles / environment against SciPy, NumPy and stored numbers"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_analysis_test.py
    step "lamina population == NumPy on the catalogue and the papers' formulas (counts, size function, fixed R)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_population_test.py
    step "lamina convergence == NumPy on the catalogues (block means, matches, stacks, estimators)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_convergence_test.py
    step "lamina fate == plain links and classes in Python (members, pool, cache)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_fate_test.py
    step "lamina basins == a slow Python watershed and links"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_basins_test.py
    step "lamina void-tree == the density raised cell by cell; the noise's share on random points"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_void_tree_test.py
    step "the field scripts' voids and field table from lamina (lamina fields == numpy's transforms and scipy's filters)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_fields_test.py
    step "the field figures' numbers from lamina (lamina fieldstats == numpy's and scipy's pdf, fits, cdf, densities, eigenvalue percentiles, tidal alignment and band; the three scripts draw its tables)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_fieldstats_test.py
    step "the caustic skeleton from lamina (fractions, components, shells and wall distances, the random-sphere null; the script writes its table)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_skeleton_test.py
    step "the point-evaluated maps from lamina (lamina pointmaps == PointPlane's fields, sub-samples, derived and smoothed maps, PointStack's slices, cuts and slab means; plot_pointeval_stack draws them)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_pointmaps_test.py
    step "the figure scripts only draw (python/plot and the dtfelib modules they import load no analysis module, no scipy / h5py)"; "$PY" tests/py_plot_imports_test.py
    step "the field table (src/field_table.h == python/dtfelib/field_table.json, dtfelib.io's tables, Explore's labels and units)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_field_table_test.py
    step "what the analysis commands share stands once (the voids' sample, the statistics, the text and file helpers), one kind of cancel, one wording of a wrong option"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_shared_helpers_test.py
    step "one manifest per output (the mean-field and coarse records, old stamps still read, the run record)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_manifest_test.py
    step "fast-read copies (lamina bricks: the format's bytes, planes across bricks, the record, --keep-free)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_bricks_test.py
    step "the marked correlations from lamina (lamina correlation == a NumPy reference's curves and bands)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_correlation_test.py
    step "the potential's maxima among the voids from lamina (lamina phi-voids == NumPy's match, bands and profile; the match by void radius)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_phivoids_test.py
    step "two grid sets of a snapshot against each other from lamina (lamina compare: every number numpy's, any thread count)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_compare_test.py
    step "the velocity divergence against the contrast from lamina (lamina veldiv == NumPy's slopes, sample and planes)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_veldiv_test.py
    step "the memory of the tools that read whole grids (the bytes a cell each plans with against its peak at two sizes; a grid that does not fit is refused)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_grid_memory_test.py
    step "the power spectrum from lamina (lamina spectrum == NumPy's P(k) and intervals, the papers' linear theory; known spectra; cell window, Halofit, header cosmology)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_spectrum_test.py
    step "the shear's magnitude and triaxiality from lamina (lamina shear == NumPy's on the whole grids)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_shear_test.py
    step "void tracking from lamina (lamina track: merger-tree tracers and particle links of a simulation made by hand, one void sample)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_track_test.py
    step "the void catalogue export from lamina (lamina export: every column of its catalogue, the units, CSV and HDF5)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_export_test.py
    step "halo tracking from lamina (lamina halos == NumPy on trees made by hand: branches, shapes, mergers, environment)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_halos_test.py
    step "the void shapes from lamina (lamina shapes == NumPy's statistics and histograms, SciPy's KDEs and levels, BBKS's pdf; a cigar and a pancake; the three shape scripts draw its tables)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_shapes_test.py
    step "the slice maps from lamina (lamina slices == NumPy on the whole grids: slices, smoothing, mean-flow derivatives, arrows, raw fields, magnitudes and statistics)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_slices_test.py
    step "the Runs browser from lamina (lamina runs: scan, every record field, one log, failure advice; the app's Runs tab and its Voids column)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_runs_test.py
    step "where runs are saved and how Explore lists them (lamina runs list|grids|place: every kind of run beside its box, snapshot numbers, a run's grids == PS-DTFE by hand, a zoom's window; the app's grouped menu and its table of all runs)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_run_layout_test.py
    step "the Running now panel from lamina (lamina runs now: command lines, DTFE processes, progress sidecars, memory strip)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_machine_test.py
    step "the memory and disk space a job needs, said before it runs (--auto-tune-plan == --auto-tune-report from the header, lamina diskplan, the Grids tab beside a running program and an earlier peak, iCloud folders)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_memory_test.py
    step "a DMO run from lamina (lamina dmo: monofonIC and Gadget-4 settings, refusals, the seed check on mock fields)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_dmo_test.py
    step "many boxes as one set (lamina box-set: two and three boxes from a stand-in for monofonIC, the combined tables, --keep, going on, the same boxes in another universe with --pair, plot_box_set.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_box_set_test.py
    step "Quijote boxes (lamina quijote: compressed HDF5 and binary boxes in Quijote's format, the initial grid from the IDs, refusals; PS-DTFE and DTFE on the downloads; to voids; the app's window)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_quijote_test.py
    step "the tree solver's forces against an exact Ewald sum, and those of its GPU kernels run on the CPU"; tests/treepm_force_check.sh
    step "a cluster zoomed (lamina zoom: the clusters, initial conditions, run, stop and continue, PS-DTFE and DTFE on it)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_zoom_test.py
    step "dark energy other than Lambda in lamina dmo --code pm (growth, plane waves, headers, H(z) in the tools)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_dark_energy_test.py
    step "one cosmology for every reader of a snapshot (Gadget-4's /Parameters, SWIFT's /Cosmology, TNG's header, dmo.json: lamina veldiv == Explore's flow lines, cluster preset and caustic skeleton)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_cosmology_test.py
    step "a DMO run and its mirror universe (lamina anti-halos == a k-d tree and NumPy reference: groups, regions, ellipsoids, correlation, void matches, history; plot_anti_halos.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_anti_halos_test.py
    step "the multi-stream volume at points (lamina multistream == every tetrahedron in NumPy: waves, a lattice, a glass, fewer particles, voids; plot_multistream.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_multistream_test.py
    step "void, wall, filament or halo from the folds (lamina fold-class == every pair on a line in NumPy: lattices, a glass, the grid, voids; plot_fold_class.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_fold_class_test.py
    step "node, filament, wall or void over several smoothing scales (lamina nexus == full FFTs, eigenvalues and labels in NumPy and scipy: the map, the thresholds, the shares, the halos; plot_nexus.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_nexus_test.py
    step "TNG's own fields as grids (lamina tng-fields == the nearest gas cell in scipy and ./DTFE --scalar-dataset: gas, potential, dispersion; the columns' places; after a run with TNG_FIELDS)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_tng_fields_test.py
    step "every stream at a point (lamina stream-velocities on a sheet folded once: densities, velocities, starts; plot_stream_velocities.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_stream_velocities_test.py
    step "Lamina in a batch job (cgroup and Slurm limits on CPUs and memory, lamina resources, lamina dmo with srun, the time limit and --continue)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_cluster_test.py
    step "a job's options (each member of each kind of job is saved, read again and kept by the queue)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_job_options_test.py
    step "the Grids job from lamina (lamina job grids: settings, checks, commands, steps, exported script, Advanced rows, slice-stack plans)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_jobs_test.py
    step "the Pipeline job from lamina (lamina job pipeline: settings, checks, commands, adaptive steps, plane staleness, memory-check step)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_pipeline_job_test.py
    step "the Custom job from lamina (lamina job custom: snapshot probes, checks, program call, steps, demo, settings sidecar)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_custom_job_test.py
    step "the Data job from lamina (lamina job data: what is on disk, download and merge steps, checks, byte estimates)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_data_job_test.py
    step "the Plots job from lamina (lamina job plots: figure sets table, settings, checks, steps, script, summary, plane sidecars)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_plot_job_test.py
    step "the Plots tab as the owner uses it (lists of what is on disk, options without an effect, More, the shared rows, older settings, sets without their data)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_plots_tab_test.py
    step "the look of the app (every control of 37 pictures of its tabs and windows measured: one height, rows in line, one column of labels and one of fields, nothing cut off)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_app_look_test.py
    step "critical points from lamina (lamina critical: minima, saddles, maxima of a field, Euler sum, persistence == a plain sweep, thesis rule == lamina fields)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_critical_test.py
    step "the run panel from lamina (lamina job progress; the Qt app's run panel: log, bar, banner, run-log files; the run queue, the demo's settings sidecar; its texts == tests/golden/app)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_jobrun_test.py
    step "the job tabs from lamina-app (lamina job presets; the Qt app's Data, Grids and Plots tabs, the page for a file of one's own, More, the links in the checks, memory check, Dry run, Load settings and Figures tab: jobs, commands, texts and menus == tests/golden; the figures' export)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_tabs_test.py
    step "what an earlier version left on disk (kept tessellations, a run's log, a stopped stack, the app's settings) opens again"; "$PY" tests/old_files_test.py --no-build
    step "the Setup dialog from lamina-app (every page, build and cache-move commands, the demo job, the analysis Python)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_setup_test.py
    step "the newer PS-DTFE methods in the app (curved cells, lattice sites, per-stream values and their maps, flat tetrahedra: job commands and checks, Grids tab rows, a run through the job's call, Explore drawing the maps, the New simulation and Zoom windows, their runs in the run panel and the queue)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_new_methods_app_test.py
    step "the app's quality Smooth (the smooth sheet: job commands and checks, the settings kept, a run through the job's call, the Grids tab's rows)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_smooth_app_test.py
    step "the Explore tab's data side from lamina (lamina explore fields|outputs: the runs with grids, their files, dimension, box, fields, labels)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_data_test.py
    step "the Explore tab's drawing from lamina (lamina explore view: colour tables, log scales, ranges, colours, 2D smoothing, ticks)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_view_test.py
    step "the Explore map's planes from lamina (lamina explore slice: every field, component, axis, mean field from the velocity, fold flag, smoothing, arrows)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_slice_test.py
    step "the Explore map's voids from lamina (lamina explore voids: drawn ellipsoids, the ellipsoid sample, outlines on a slice, picks, extrema, inspector texts)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_voids_test.py
    step "the Explore map's contour lines from lamina (lamina explore view contours: levels, slider, colours, marching squares, clipping)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_contours_test.py
    step "the Explore map's flow lines from lamina (lamina explore flow: the mass-weighted flow grid and seeds, evenly spaced streamlines)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_flow_test.py
    step "the Qt app's Explore tab (lamina-app --explore-steps on made-up runs: map pane, first map and its whole-cube colours, arrow keys, smoothing in Mpc, slabs, comparison across resolutions, readout, arrows, contours, voids, critical points, flow lines, the four views, the figure grid, 2D run, Runs tab's Explore)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_tab_test.py
    step "the Qt app's Save (the options and presets, the Save options dialog, file names, .npy / .csv values, the figure data, figures in every format against stored pictures, full resolution, the figure grid, the voids' CSV)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_save_test.py
    step "the Explore exact zoom (lamina explore zoom with the real DTFE / PS-DTFE: the command and grids, square cells, slabs; the Qt tab's drag, the map's colours, Magnify, the steps over the map, Evaluate, the nested zoom, memory, saving a zoom)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_zoom_test.py
    step "the Explore tessellation server (lamina explore server with the real DTFE / PS-DTFE: the Estimator's command and fields bit for bit, the click readout, the Source and progress lines, failure reasons; the point zoom, 2x2 per pixel, slabs)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_server_test.py
    step "the Explore hi-res slices and slice stacks (lamina explore hires: planes of points and of stacks on every axis and field, the plane list, places and titles; the slab mean, partial blocks, the run's named plane, true cut shape, sampled range, column copy)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_hires_test.py
    step "the Explore nested zoom from lamina (lamina explore nested: snake order, squares on whole cells, regions, the sample, gaps, connecting lines, labels)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_nested_test.py
    step "the Explore 3D view's camera and pictures from lamina (lamina explore view3d: camera, edges, faces, paint order, textures, void outlines and cuts, close-ups)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_view3d_test.py
    step "the app's own filler of crowded lines: the pixels of Qt's painter"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_strokes_test.py
    step "the Explore 3D volume from lamina (lamina explore volume: window averages, transfer, quantising; the ray-march by path length, cells without a value, the GPU = the CPU's march; computed fields)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_volume3d_test.py
    step "the Qt app's 3D view (the volume on the GPU and the CPU alike, Shade, a computed field, planes following the slice, voids' periodic images, close-up, a 2D output, remembered settings)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_3d_test.py
    step "the 3D view's presets (lamina skeleton-mesh on two crossed waves, whose skeleton is known; the voids' surfaces, halos, flow lines and spheres; the GPU = the CPU; the Preset menu)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_presets3d_test.py
    step "more presets of the 3D view (Formation time of walls: each corner's redshift on a wave folded by a known amount; Flow into clusters: R200c, the infall lines and their speed on a known profile, the group catalogue's; the GPU = the CPU; the app)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_presets3d_more_a_test.py
    step "two fields in one Explore map and the flow in each void's own frame (the brightness and the void's motion = numpy's from the grids; the pixels on screen and in a saved picture; the stream counts' flat colours; Density and streams, Expanding and collapsing, Flow out of voids)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_two_fields_test.py
    step "Explore's zoom presets (the walls between voids from lamina void-tree's table, their order, slices and windows; the squares down to the fold at a wall's edge; marks, titles, saved figures, none)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_targets_test.py
    step "the figure grid's presets round a void (Void through time, One void, six fields, on a made-up run whose void moves over the box's edge and is swallowed: each panel's values, place, outline and arrows == numpy, the saved figures, the state)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_grid_places_test.py
    step "the voids' own shapes (lamina explore voids with a table: basins, edges, radii, walls, axes, surroundings and outlines == NumPy's and scipy's)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_void_shapes_test.py
    step "the figure grid's pages about the shapes of voids (One void from three sides, Largest voids, Voids at four smoothings, Smoothed and full density, on voids of known axes: each panel's values == scipy's, places, shapes, scales)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_void_pages_test.py
    step "the figure grid's pages (lamina-app on small runs: the fold and NEXUS+ classes in named colours, Cosmic web definitions with numpy's void shares, Cosmologies at equal growth: the other run found, the difference panels == numpy's, the saved figures)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_pages_test.py
    step "the 3D view's Fate of voids and Voids inside a void (bodies, colours and counts == the lamina basins table recounted in numpy; the voids inside, their walls and ratios == a flood in Python; the Later menu, the state)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_presets3d_more_b_test.py
    step "Explore's preset of a wall in phase space (a known folded wave with the real PS-DTFE: the wall found, every stream along the line == scipy's Delaunay tessellation, the chart, the line dragged, the saved figure)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_phase_test.py
    step "how Explore's presets end (none, another preset, another output, the next session, the output gone: all that a person sets is as it was before the preset)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_preset_ends_test.py
    step "the Explore map's caustic skeleton and tides (the slice's cuts == NumPy's of lamina skeleton-mesh; the bars == NumPy's tidal tensor; the Overlays rows, the two presets, the saved figures)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_explore_marks_test.py
    step "the tables of Explore's presets (lamina explore tables on a Zel'dovich run against NumPy; the Grids tab's preset Voids and folds, its job through lamina run; what grey presets lack, the Missing window)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_voids_and_folds_test.py
    step "the tessellation cache read without the binary (lamina explore tess: server_cost, cached_partition_sets, tessellation_state, globals_recorded, occupancy maps)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_tess_cache_test.py
    step "halos around voids (lamina void-halos == a NumPy reference: shells, bias, census, randoms, mass function; plot_void_halos.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_void_halos_test.py
    step "halo assembly (lamina halo-assembly == a NumPy reference: branches, mergers, nearest voids, tidal web, ranks, stacks; plot_halo_assembly.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_halo_assembly_test.py
    step "halos in phase space (lamina phase-halos == a NumPy reference: stream and collapse classes, profiles, boundary, FoF split; plot_phase_halos.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_phase_halos_test.py
    step "tidal torques (lamina tidal-torque == a NumPy reference on a Zel'dovich universe: Lagrangian patches by ID, tidal tensor, predicted vs initial vs final spin, stacks; plot_tidal_torque.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_tidal_torque_test.py
    step "satellites (lamina satellites == a NumPy reference on designed orbits: hosts, members and nearby halos, infall, pericentres, classes, BK08 merging times, merged satellites, tidal axes, stacks; plot_satellites.py)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_satellites_test.py
    step "the halo commands' options (lamina alone has the defaults: the five scripts and figure_sets.json against --options-json)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_halo_options_test.py
    step "halo tracking additions (lamina halos --env-smooth/--tidal-smooth/--voids/--shape-iterative == a NumPy reference)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_halos_extras_test.py
    step "the batch drivers' plan from lamina (lamina run --dry-run == the bash drivers' recorded DRY_RUN=1 output; the scripts are its wrappers)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_run_test.py
    step "the pipeline from lamina (lamina run pipeline == the bash pipeline's recorded output, dry runs and the resume test)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_pipeline_test.py
    step "the drivers for real (lamina run == the bash drivers' recorded runs: ./DTFE and ./PS-DTFE files, catalogue, driver lines, manifest, supersede, pipeline)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_driver_parity_test.py
    step "void profiles across z + HSW fits";   MPLBACKEND=Agg "$PY" tests/py_profiles_test.py
    step "the void population's figures and tables, the size function at fixed radius"; LAMINA_TEST_REQUIRED=1 MPLBACKEND=Agg "$PY" tests/py_population_test.py
    step "void-in-cloud criteria";              MPLBACKEND=Agg "$PY" tests/py_environment_test.py
    step "void convergence: the figures and tables against grid, mass and estimator"; LAMINA_TEST_REQUIRED=1 MPLBACKEND=Agg "$PY" tests/py_convergence_test.py
    step "python CLIs: each script's options parse, none guessed from an abbreviation; LAMINA_SMOOTH_MPC"; MPLBACKEND=Agg "$PY" tests/py_cli_alias_test.py
    step "the short log and --verbose (the same grids and the same record of the run; the details in the tools' own logs; -h)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_short_log_test.py
    step "command line help (lamina --help names every command, each answers --help; lamina-app --help and --help-tests)"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_lamina_help_test.py
    # what the README and docs/ tell a user to type exists in the code, and the drivers' knobs are documented
    step "docs drift (README and docs/ against the code)"; "$PY" tests/docs_drift_check.py
    step "the app's words (no typed number of time, speed, memory or disk; one name for each thing)"; "$PY" tests/app_words_check.py
    # the python analysis stack end to end on a synthetic two-snapshot set (pins its own temp folders)
    step "python selftest (synthetic pipeline + the core plot scripts)"; MPLBACKEND=Agg "$PY" python/selftest.py
}

# both, for a run on one machine
stage_core() { stage_programs; PROGRAMS_RUN=1; stage_analysis; }

stage_oldpy() {
    step "every .py parses under the oldest supported Python (required)"; old_python_parse required
}

# (it fetches packages from PyPI: no part of core)
stage_wheel() {
    step "dtfelib's wheel in an empty environment ('pip install ./python', not the editable install)"; tests/wheel_check.sh
}

# The suites once more with LAMINA_SWEEP_ONLY=1 (src/sweep_only.h), which ends every run that leaves the sweep of the box: which of
# them still do, by reason. It fails no build. LAMINA_SWEEP_ONLY=0 lets the runs go on: the suites pass, and the list is whole.
# Without those that hold nothing but the partitions, in single precision and three dimensions.
PARTITIONS_ALONE="dtfe_mc_average_check face_sweep_check dtfe_face_gradient_check split_bytes_check dtfe_sampling_check ps_halo_release_check
    ps_flat_tets_check ps_map_test ps_cell_streams_check ps_parallel_check ps_partition_padding_check ps_split_merge_check
    ps_slab_deposit_check ps_mass_exact_check ps_fixed_moments_check ps_tessellation_cache_check dtfe_point_eval_check
    ps_nonperiodic_test ps_resume_check dtfe_resume_check ps_resume_points_check dtfe_auto_tune_check"
stage_strict() {
    local out="${STRICT_OUT:-$(mktemp -d)}" only="${LAMINA_SWEEP_ONLY:-1}" command name rc t0 limit=()
    mkdir -p "$out"; out="$(cd "$out" && pwd)"                               # (a suite may start its runs in a folder of its own)
    if command -v timeout > /dev/null; then limit=( timeout 3000 ); fi       # (a suite may wait for a run that the switch has ended)
    step "the suites with LAMINA_SWEEP_ONLY=$only (each one's log and list: $out)"
    # (the commands of the steps above, in their order)
    awk '/^(run_program_suites|stage_programs|stage_analysis)\(\)/, /^}/' "$SCRIPT_DIR/ci_suite.sh" \
        | sed -n 's/^.*step "[^"]*"; *\(.*tests\/[a-z0-9_]*\.[a-z]*.*\)$/\1/p' | sed 's/; }$//' | awk '!seen[$0]++' > "$out/commands"
    : > "$out/suites"
    while read -r command; do
        name="${command##*tests/}"; name="${name%%.*}"
        case " $(echo $PARTITIONS_ALONE) " in *" $name "*) continue ;; esac
        [ -z "${STRICT_SUITES:-}" ] || case " $STRICT_SUITES " in *" $name "*) ;; *) continue ;; esac
        rm -f "$out/$name.list"
        t0=$SECONDS; rc=0
        # (set for this command alone: another stage may follow)
        PY="$PY" LAMINA_SWEEP_ONLY="$only" LAMINA_SWEEP_ONLY_LIST="$out/$name.list" ${limit[@]+"${limit[@]}"} bash -c "$command" > "$out/$name.log" 2>&1 < /dev/null || rc=$?
        [ -e "$out/$name.list" ] || : > "$out/$name.list"
        printf '%s\t%s\n' "$name" "$rc" >> "$out/suites"
        printf '%6d s  %s  %s: %d run(s) leave the sweep\n' $((SECONDS - t0)) "$([ $rc = 0 ] && echo pass || echo FAIL)" "$name" "$(wc -l < "$out/$name.list")"
    done < "$out/commands"
    "$PY" - "$out" <<'PY'
import collections, re, sys
out = sys.argv[1]
suites = dict(line.split() for line in open(f"{out}/suites"))
why = collections.defaultdict(collections.Counter)
for suite in suites:
    for line in open(f"{out}/{suite}.list", errors="replace"):
        place, reason = line.split("\t")[:2]
        reason = re.sub(r"[0-9][0-9.]*(?= GB)", "N", reason.split(" (", 1)[0] if "memory budget (" in reason else reason)
        why[reason + ("" if place == "DTFE" else f" [{place}()]")][suite] += 1
print("\nRuns that leave the sweep, by reason (the suites that start them, and how many each)")
for reason, by in sorted(why.items(), key=lambda x: (-sum(x[1].values()), x[0])):
    print(f"{sum(by.values()):6d}  {reason}\n          " + ", ".join(f"{s} {n}" for s, n in by.most_common()))
red = [s for s, rc in suites.items() if rc != "0"]
clean = [s for s in red if not any(s in by for by in why.values())]
print(f"\n{len(suites)} suites, {len(suites) - len(red)} pass; {sum(sum(by.values()) for by in why.values())} runs of {len({s for by in why.values() for s in by})} suites leave the sweep")
print("fail: " + (" ".join(red) or "none") + "\nfail without such a run (their logs say why): " + (" ".join(clean) or "none"))
PY
}

# Compile-only checks of the configurations the main job does not build. Run in a fresh checkout:
# the TBB toggle wipes o_ps/ by its stamp, but nothing else here should reuse the pairs' objects.
stage_variants() {
    step "build: PS-DTFE + DTFE without TBB, libdeflate and c-blosc (TBB=0 LIBDEFLATE=0 BLOSC=0)"
    make DTFE PS-DTFE TBB=0 LIBDEFLATE=0 BLOSC=0 ARCH_FLAGS="$ARCH" -j"$JOBS"
    ./DTFE --version; ./PS-DTFE --version
    step "build: the shared library (make library)"
    make library ARCH_FLAGS="$ARCH" -j"$JOBS"
    ls -la libDTFE.* || { echo "no libDTFE built"; exit 1; }
    step "build: demo/examples against libDTFE (the library's documented use)"
    make -C demo/examples ARCH_FLAGS="$ARCH"     # a command-line variable reaches its "make library" too (same stamp)
    ls -la demo/examples/DTFE_particle_density
    # user sampling points reach DTFE only through the library: its suite part needs libDTFE (and numpy + h5py)
    step "user sampling points through libDTFE (tests/dtfe_sampling_check.sh)"
    if "$PY" -c 'import numpy, h5py' 2>/dev/null; then
        tests/dtfe_sampling_check.sh --no-build --require-library
    else
        echo "  SKIP: no python with numpy and h5py here ($PY); the core stage runs the rest of the suite"
    fi
}

# A build that stops at a memory error or undefined behaviour, and on it the checks of the C++ parts, small runs of both engines
# and lamina suites. Like the variants it compiles everything again: a fresh checkout. At -O1 the suites take a few times as
# long as on the main job's build: those of lamina that need more than a minute there stay out.
stage_sanitizers() {
    # exported: the suites that compile a check take them too. No leak check: a program that ends on an error leaves its open
    # file and its buffers to the system.
    export CXX=g++ ARCH_FLAGS="$ARCH" ASAN_OPTIONS=detect_leaks=0
    export EXTRA_FLAGS="-O1 -g1 -Wall -Wno-sign-compare -Wno-stringop-overflow -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
    step "build with the sanitizers"
    make_counted DTFE PS-DTFE -j"$JOBS"      # (lamina's are counted by the build stage, which has -Wall for it)
    make lamina -j"$JOBS"
    local t
    for t in face_sweep flat_delaunay interlacing pm_force view_kernels smooth3d; do
        step "sanitizers: tests/${t}_check.sh"; "tests/${t}_check.sh"
    done
    # (without the GPU's kernels on the CPU: their threads jump from stack to stack, which the address sanitizer cannot follow)
    step "sanitizers: tests/treepm_force_check.sh, the CPU's forces"; tests/treepm_force_check.sh --size 1
    step "sanitizers: PS-DTFE smoke test"; tests/ps_smoke_test.sh --no-build
    step "sanitizers: DTFE integration tests"; env -u LAMINA_TEST_REFERENCE_DIR "$PY" tests/run_tests.py
    step "sanitizers: every input format in both programs"; "$PY" tests/reading_test.py --no-build
    step "sanitizers: tests/py_job_options_test.py"; LAMINA_TEST_REQUIRED=1 "$PY" tests/py_job_options_test.py
    for t in compare veldiv shear spectrum fieldstats critical basins void_tree correlation fields export halos void_halos \
             halo_assembly tidal_torque satellites nexus fold_class stream_velocities shapes phivoids skeleton pointmaps \
             explore_view explore_data explore_nested view3d; do
        step "sanitizers: tests/py_lamina_${t}_test.py"; LAMINA_TEST_REQUIRED=1 "$PY" "tests/py_lamina_${t}_test.py"
    done
}

# after stage_build the pairs EXIST.
stage_double() {
    step "the double pair against the single pair"; LAMINA_TEST_REQUIRED=1 tests/ps_double_check.sh --no-build
    export LAMINA_TEST_PRECISION=double LAMINA_TEST_REQUIRED=1
    run_program_suites
    unset LAMINA_TEST_PRECISION LAMINA_TEST_REQUIRED
}

stage_2d() {
    step "2D phase space (PS-DTFE-2d, DTFE-2d)"; LAMINA_TEST_REQUIRED=1 tests/ps_2d_check.sh --no-build
}


[ "$#" -gt 0 ] || { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}"; exit 2; }
STAGE=""
for s in "$@"; do
    STAGE="$s"
    case "$s" in
        build) stage_build ;;
        core|programs|analysis|double|2d|oldpy|wheel|strict|variants|sanitizers) win_names make; "stage_$s" ;;
        all) STAGE=build; stage_build; win_names make; STAGE=core; stage_core; STAGE=double; stage_double; STAGE=2d; stage_2d ;;
        *) echo "unknown stage '$s' (build core programs analysis double 2d oldpy wheel strict variants sanitizers all)"; exit 2 ;;
    esac
done
if [ -n "${STEP_FAILED[*]-}" ]; then
    echo; echo "==== ci_suite: $* FAILED in:"
    for f in "${STEP_FAILED[@]}"; do echo "     $f"; done
    exit 1
fi
echo; echo "==== ci_suite: $* PASSED"
