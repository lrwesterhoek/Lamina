#!/usr/bin/env bash
# PS-DTFE '--ps-elements quadratic | lattice-linear' (dtfe/ps_lattice_run.cc): the particles' initial lattice as the
# phase-space cells, curved tri-quadratic elements cut into straight sub-tetrahedra, and '--ps-cell-streams'.
# Crossed sine waves (no jitter): x_d = q_d + A sin(k q_d), separable, so the exact cell-averaged density is the product
# of three 1-D ones (computed here from 4M points per axis).
#   L1  the mass is exact: mean rho/rho_bar = 1 (quadratic, lattice-linear, with fold refinement)
#   L2  lattice-linear on m = 1 is the Delaunay run's field up to the cut of the cubes (Kuhn vs Delaunay)
#   L3  quadratic is closer to the exact field than linear, and converges as --ps-subdivide grows; cubic elements
#       (--ps-elements cubic) are closer still on these smooth waves
#   L4  --ps-lattice-ids: shuffled particles without initial positions give the same grid (lattice-linear: the
#       quadratic elements' pairing of the sites may start one site over when the initial positions are off the sites);
#       '--ps-lattice-tiles 2' on tile-numbered IDs, and 'auto', which finds 2^3 tiles there and 1 tile on plain IDs
#   L5  --ps-cell-streams: the streams' densities and volume fractions add up to '.a_den' and '.a_streams';
#       single-stream cells hold one stream; the five per-stream maps hold what the records say, past the cap too
#   L6  the refusals: no periodic box, no cube of particles, IDs not in lattice order (--ps-lattice-ids against the
#       initial positions), '--ps-subdivide' without '--ps-elements', wrong or lone '--ps-lattice-tiles', 'auto'
#       without initial positions, '--partition', '--face-gradient'
#   L7  the zoom's other fields: lattice-linear m = 1 writes the Delaunay run's (--per-tet-gradient) 'gradient_a',
#       divergence, 'dispersion_a' and '--ps-caustics' mask
#   L8  '--grid-window' (wrapping across the box edge in x): the window holds the full run's cells, every field, and
#       its per-stream counts are the full run's
#   L9  the placed lattice kept in '--tessellation-cache' (ps_lattice_cache.h): the next window run reads it instead
#       of the snapshot and writes the same cells; other inputs (shuffled IDs) neither read it nor replace it
#   L10 with '--ps-lattice-ids' the snapshot is read straight onto the lattice (io/lattice_sites.cc): the grids of the
#       particle-list route (LAMINA_LATTICE_DIRECT=0) from compressed, shuffled, float64, tiled and multi-part files, in a
#       window, and from the lattice kept by such a run; two particles with one ID are refused
#   L11 each face cut once (CGAL_triangulation/exact_faces.h) gives the grids of the cut tetrahedron by tetrahedron
#       (LAMINA_TEST_LATTICE_TETS=1): particles thrown about by several spacings (every cell in many folded streams), a
#       lattice at rest with its faces on the cells' planes, one moved a whole spacing in x (planes met by rounding only),
#       sheets pressed flat, into lines and into points (on the cells' planes too), collapsed haloes, every element and cut,
#       odd sides, cells of three lengths, thin slabs, wrapping windows, sub-cubes larger than the scratch, and any choice
#       of fields; the mass is exact
# Usage: tests/ps_lattice_check.sh [--no-build]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
BIN="${PS_BIN}"
precision_require "${BIN}"
TMP="${LAMINA_TEST_TMP}/ps_lattice_check"
rm -rf "${TMP}"; mkdir -p "${TMP}"
echo "============================================================"
echo " PS-DTFE lattice elements check (${BIN})"
echo "============================================================"
build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }
FULL_HELP="$("${BIN}" --full-help 2>/dev/null)" || { echo "FAIL: ${BIN} --full-help exited non-zero"; exit 1; }
grep -q -- '--ps-elements' <<<"${FULL_HELP}" || skip_or_fail "this PS-DTFE has no --ps-elements."
N=24; BOX=100; AMP=1.4; G=32
SNAP="${TMP}/crossed.hdf5"
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${SNAP}" --n ${N} --box ${BOX} --crossed-waves --jitter-frac 0 \
    --amplitude-factor ${AMP} >/dev/null
# the same particles shuffled, without 'InitialCoordinates' (for --ps-lattice-ids)
"${PY}" - "${SNAP}" "${TMP}/shuffled.hdf5" <<'PY'
import sys, h5py, numpy as np
src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src) as f, h5py.File(dst, "w") as g:
    p = np.random.default_rng(7).permutation(f["PartType1/ParticleIDs"].shape[0])
    h = g.create_group("Header")
    for k, v in f["Header"].attrs.items(): h.attrs[k] = v
    for k in ("Coordinates", "Velocities", "ParticleIDs"):
        g.create_dataset("PartType1/" + k, data=f["PartType1/" + k][:][p])
PY
# the same particles shuffled, IDs numbered tile by tile over 2^3 tiles of 12^3 (N-GenIC/2LPTic GlassTileFac 2),
# 'InitialCoordinates' kept so the sites are checked against them
"${PY}" - "${SNAP}" "${TMP}/tiled.hdf5" 2 <<'PY'
import sys, h5py, numpy as np
src, dst, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
with h5py.File(src) as f, h5py.File(dst, "w") as g:
    ids = f["PartType1/ParticleIDs"][:].astype(np.int64); s = ids - ids.min()
    n = round(len(ids) ** (1 / 3)); m = n // T
    i, j, k = s // (n * n), (s // n) % n, s % n
    tiled = (((i // m) * T + j // m) * T + k // m) * m ** 3 + ((i % m) * m + j % m) * m + k % m + ids.min()
    p = np.random.default_rng(11).permutation(len(ids))
    h = g.create_group("Header")
    for a, v in f["Header"].attrs.items(): h.attrs[a] = v
    for a in ("Coordinates", "Velocities", "InitialCoordinates"): g.create_dataset("PartType1/" + a, data=f["PartType1/" + a][:][p])
    g.create_dataset("PartType1/ParticleIDs", data=tiled[p].astype(f["PartType1/ParticleIDs"].dtype))
PY
COMMON=(--periodic --input-format 105 --mpc-unit 1000 --exact --field density_a velocity_a --grid ${G})
run() {   # run TAG INPUT EXTRA...
    local tag=$1 in=$2; shift 2
    "${BIN}" "${in}" "${TMP}/${tag}" "${COMMON[@]}" "$@" > "${TMP}/${tag}.log" 2>&1 \
        || { echo "FAIL: run ${tag} exited non-zero (log ${TMP}/${tag}.log)"; exit 1; }
}
run delaunay "${SNAP}"
run lin1 "${SNAP}" --ps-elements lattice-linear --ps-subdivide 1
run quad1 "${SNAP}" --ps-elements quadratic --ps-subdivide 1
run quad2 "${SNAP}" --ps-elements quadratic --ps-cell-streams 8
run quad4 "${SNAP}" --ps-elements quadratic --ps-subdivide 4
run quad2f "${SNAP}" --ps-elements quadratic --ps-fold-levels 2
run cub2 "${SNAP}" --ps-elements cubic
run ids "${TMP}/shuffled.hdf5" --ps-elements lattice-linear --ps-subdivide 1 --ps-lattice-ids
run tiles "${TMP}/tiled.hdf5" --ps-elements lattice-linear --ps-subdivide 1 --ps-lattice-ids --ps-lattice-tiles 2
run tilesauto "${TMP}/tiled.hdf5" --ps-elements lattice-linear --ps-subdivide 1 --ps-lattice-ids --ps-lattice-tiles auto
run idsauto "${SNAP}" --ps-elements lattice-linear --ps-subdivide 1 --ps-lattice-ids --ps-lattice-tiles auto
# the fields Explore's zoom asks for, and a window (cells x 24..39 wrapping, y 5..14, all z, of the 32^3 grid; Mpc)
ZOOM=(--periodic --input-format 105 --mpc-unit 1000 --exact --grid ${G} --ps-caustics
      --field density_a velocity_a gradient_a divergence_a dispersion_a)
runz() { local tag=$1; shift; "${BIN}" "${SNAP}" "${TMP}/${tag}" "${ZOOM[@]}" "$@" > "${TMP}/${tag}.log" 2>&1 \
    || { echo "FAIL: run ${tag} exited non-zero (log ${TMP}/${tag}.log)"; exit 1; }; }
runz zdel --per-tet-gradient
runz zlin --ps-elements lattice-linear --ps-subdivide 1
runz zq2 --ps-elements quadratic
runz zq2win --ps-elements quadratic --grid-window 0.075 0.125 0.015625 0.046875 0 0.1
run swin "${SNAP}" --ps-elements quadratic --ps-cell-streams 8 --grid-window 0.075 0.125 0.015625 0.046875 0 0.1
# L9: the lattice kept in the cache folder, then read back; another snapshot's lattice beside it
export LAMINA_LATTICE_CACHE_MIN_GB=0     # (PS-DTFE keeps none where less than 16 GB would stay free: a full disk is no failure here)
mkdir -p "${TMP}/lcache"
runz zq2c1 --ps-elements quadratic --grid-window 0.075 0.125 0.015625 0.046875 0 0.1 --tessellation-cache "${TMP}/lcache"
runz zq2c2 --ps-elements quadratic --grid-window 0.075 0.125 0.015625 0.046875 0 0.1 --tessellation-cache "${TMP}/lcache"
run idsc "${TMP}/shuffled.hdf5" --ps-elements lattice-linear --ps-subdivide 1 --ps-lattice-ids --tessellation-cache "${TMP}/lcache"
L9=0
l9() { if eval "$2"; then echo "   OK   L9 $1"; else echo "   FAIL L9 $1"; L9=1; fi; }
l9 "the first run keeps its lattice" "grep -q 'placed lattice kept in' '${TMP}/zq2c1.log' && ! grep -q 'Lattice cached' '${TMP}/zq2c1.log'"
l9 "the second run reads it, not the snapshot" "grep -q 'Lattice cached' '${TMP}/zq2c2.log' && ! grep -q 'Reading' '${TMP}/zq2c2.log'"
l9 "other inputs keep their own" "! grep -q 'Lattice cached' '${TMP}/idsc.log' && [ \$(ls '${TMP}/lcache' | grep -c '^lattice_.*\\.bin\$') -eq 2 ]"
# L10: the same particles in other files, read both ways
"${PY}" - "${TMP}/shuffled.hdf5" "${TMP}" <<'PY'
import sys, h5py, numpy as np
src, tmp = sys.argv[1], sys.argv[2]
f = h5py.File(src)
x, v, i = (f["PartType1/" + k][:] for k in ("Coordinates", "Velocities", "ParticleIDs"))
def write(name, parts=1, dup=False, **kw):
    n = len(i)
    for p in range(parts):
        s = slice(p * n // parts, (p + 1) * n // parts)
        with h5py.File(f"{tmp}/{name}" + (f".{p}.hdf5" if parts > 1 else ".hdf5"), "w") as g:
            h = g.create_group("Header")
            for k, w in f["Header"].attrs.items(): h.attrs[k] = w
            c = np.zeros(6, np.uint32); c[1] = s.stop - s.start
            h.attrs["NumPart_ThisFile"] = c; h.attrs["NumFilesPerSnapshot"] = np.int32(parts)
            ids = i[s].copy()
            if dup: ids[5] = ids[17]
            g.create_dataset("PartType1/Coordinates", data=x[s].astype(kw.get("xt", np.float32)), **kw.get("ds", {}))
            g.create_dataset("PartType1/Velocities", data=v[s].astype(np.float32), **kw.get("ds", {}))
            g.create_dataset("PartType1/ParticleIDs", data=ids.astype(kw.get("it", np.uint32)), **({"compression": "gzip", "shuffle": True, "chunks": (1000,)} if "ds" in kw else {}))
write("packed", ds=dict(compression="gzip", shuffle=True, chunks=(1000, 3)))
write("wide", xt=np.float64, it=np.uint64)
write("parts", parts=3)
write("twice", dup=True)
with h5py.File(f"{tmp}/crossed.hdf5") as c:        # initial conditions of their own: the particles on their sites
    x, i = c["PartType1/InitialCoordinates"][:], c["PartType1/ParticleIDs"][:]
    v = np.zeros_like(x)
write("ics")
with h5py.File(f"{tmp}/tiled.hdf5") as c, h5py.File(f"{tmp}/tiles.hdf5", "w") as g:
    h = g.create_group("Header")
    for k, a in c["Header"].attrs.items(): h.attrs[k] = a
    for k in ("Coordinates", "Velocities", "ParticleIDs"): c.copy("PartType1/" + k, g.require_group("PartType1"))
PY
L10=("--ps-elements" quadratic --ps-lattice-ids)
both() { local tag=$1; shift; run "${tag}_d" "$@"; LAMINA_LATTICE_DIRECT=0 run "${tag}_l" "$@"; }
both r_packed "${TMP}/packed.hdf5" "${L10[@]}"
both r_wide "${TMP}/wide.hdf5" "${L10[@]}"
both r_parts "${TMP}/parts.%i.hdf5" "${L10[@]}"
both r_tiles "${TMP}/tiles.hdf5" "${L10[@]}" --ps-lattice-tiles 2
both r_ics "${TMP}/packed.hdf5" "${L10[@]}" --ps-lagrangian-input "${TMP}/ics.hdf5"
both r_win "${TMP}/packed.hdf5" "${L10[@]}" --grid-window 0.075 0.125 0.015625 0.046875 0 0.1
run r_kept1 "${TMP}/packed.hdf5" "${L10[@]}" --tessellation-cache "${TMP}/lcache"
run r_kept2 "${TMP}/packed.hdf5" "${L10[@]}" --tessellation-cache "${TMP}/lcache"
LAMINA_LATTICE_SLAB_GB=0.0002 run r_slabs "${TMP}/packed.hdf5" "${L10[@]}"
DIRECT=0
# the memory check: the sites of float64 positions take 36 bytes, not 24 (13824 of them); a cached lattice's as it was kept
sites() { sed -n 's/.* at its peak (particles \([^,]*\),.*/\1/p' "${TMP}/$1.log"; }
[ "$(sites r_packed_d)" = 0.000331776 ] && [ "$(sites r_wide_d)" = 0.000497664 ] || { echo "   FAIL L10 the sites' memory"; DIRECT=1; }
for t in packed wide parts tiles ics win; do
    grep -q 'straight onto their lattice sites' "${TMP}/r_${t}_d.log" && ! grep -q 'straight onto their lattice sites' "${TMP}/r_${t}_l.log" \
        || { echo "   FAIL L10 ${t}: the wrong route was taken"; DIRECT=1; }
done
grep -q 'Lattice cached' "${TMP}/r_kept2.log" || { echo "   FAIL L10 the kept lattice was not read"; DIRECT=1; }
# L11: hard lattices, each with both cuts (.f: every face once, .t: tetrahedron by tetrahedron)
"${PY}" - "${SNAP}" "${TMP}" ${BOX} <<'PY'
import sys, h5py, numpy as np
src, tmp = sys.argv[1], sys.argv[2]
def write(name, n, disp, vel, box=float(sys.argv[3])):
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * box / n
    with h5py.File(src) as f, h5py.File(f"{tmp}/{name}.hdf5", "w") as g:
        h = g.create_group("Header")
        for k, v in f["Header"].attrs.items(): h.attrs[k] = v
        h.attrs["BoxSize"] = box
        for a in ("NumPart_ThisFile", "NumPart_Total"):
            v = f["Header"].attrs[a].copy(); v[1] = n ** 3; h.attrs[a] = v
        g["PartType1/Coordinates"] = np.mod(q + disp * box / n, box)
        g["PartType1/InitialCoordinates"] = q
        g["PartType1/Velocities"] = vel.astype(np.float32)
        g["PartType1/ParticleIDs"] = np.arange(n ** 3, dtype=np.int64)
r = np.random.default_rng(5)
for name, n, far in (("rough8", 8, 1.5), ("rough9", 9, 0.7), ("rough3", 3, 0.4)):
    write(name, n, far * r.normal(size=(n ** 3, 3)), 300. * r.normal(size=(n ** 3, 3)))
write("rest", 8, np.zeros((512, 3)), 300. * r.normal(size=(512, 3)))
flat = 0.8 * r.normal(size=(512, 3)); flat[:, 2] = -(np.arange(512) % 8 % 4) + 1e-7 * r.normal(size=512)     # 4 layers in one plane
write("flat", 8, flat, 300. * r.normal(size=(512, 3)))
moved = 0.3 * r.normal(size=(4096, 3)); moved[:, 0] = -1.       # on a grid of 96 a point rounds up onto the cell after its block's last
write("moved", 16, moved, 300. * r.normal(size=(4096, 3)), 1e5)
q = np.stack(np.meshgrid(*[np.arange(8) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)
halo = (1e-5 - 1.) * ((q % 4) - 2.) + 0.7                       # each 4^3 particles drawn together to 1e-5 of their size
write("halo", 8, halo, 300. * r.normal(size=(512, 3)))
halo = -((q % 4) - 2.)                                           # ... to one point, on the planes of a grid of 16
write("plane", 8, halo, 300. * r.normal(size=(512, 3)), 1e5)
line = halo + 1e-4 * r.integers(-1, 2, (512, 3)) * [0., 1., 0.]; line[:, 0] = r.integers(-1, 2, 512)     # ... to lines all but straight
write("thread", 8, line, 300. * r.normal(size=(512, 3)), 1e5)
halo[256:, 1] *= 0.5                                             # ... to one point, or to a line
write("point", 8, halo, 300. * r.normal(size=(512, 3)))
write("steps", 9, 0.5 * r.integers(-4, 5, (729, 3)), 300. * r.normal(size=(729, 3)))     # half spacings: tetrahedra flat to rounding
PY
FACES=0
pair() {   # pair TAG SNAPSHOT EXTRA...: the two cuts of one run, the log telling them apart
    local tag=$1 in="${TMP}/$2.hdf5" c; shift 2
    for c in f t; do
        env $( [ ${c} = t ] && echo LAMINA_TEST_LATTICE_TETS=1 ) "${BIN}" "${in}" "${TMP}/${tag}.${c}" --periodic --input-format 105 \
            --mpc-unit 1000 --exact "$@" > "${TMP}/${tag}.${c}.log" 2>&1 \
            || { echo "FAIL: run ${tag} (${c}) exited non-zero (log ${TMP}/${tag}.${c}.log)"; exit 1; }
    done
    grep -q 'each face cut once' "${TMP}/${tag}.f.log" && ! grep -q 'each face cut once' "${TMP}/${tag}.t.log" \
        || { echo "   FAIL L11 ${tag}: the wrong cut was taken"; FACES=1; }
}
ALL=(--field density_a velocity_a gradient_a divergence_a)
Q=(--ps-elements quadratic); WIN=(--grid-window 0.08 0.13 0.06 0.11 0.09 0.12)
pair f_rough rough8 "${ALL[@]}" "${Q[@]}" --grid 20
pair f_vel rough8 --field density_a velocity_a "${Q[@]}" --grid 20
pair f_den rough8 --field density_a "${Q[@]}" --grid 20
pair f_grad rough8 --field gradient_a "${Q[@]}" --grid 20
pair f_odd rough9 "${ALL[@]}" "${Q[@]}" --grid 13 17 40
pair f_small rough3 "${ALL[@]}" "${Q[@]}" --grid 8
pair f_line rough9 "${ALL[@]}" --ps-elements lattice-linear --ps-subdivide 1 --grid 16
pair f_cub rough9 "${ALL[@]}" --ps-elements cubic --ps-subdivide 3 --grid 16
pair f_rest rest "${ALL[@]}" "${Q[@]}" --grid 16
pair f_flat flat "${ALL[@]}" "${Q[@]}" --grid 16
pair f_moved moved "${ALL[@]}" "${Q[@]}" --grid 96
pair f_halo halo "${ALL[@]}" "${Q[@]}" --grid 24
pair f_point point "${ALL[@]}" "${Q[@]}" --grid 24
pair f_plane plane "${ALL[@]}" "${Q[@]}" --ps-subdivide 5 --grid 16
pair f_thread thread "${ALL[@]}" --ps-elements lattice-linear --ps-subdivide 1 --grid 24
pair f_steps steps "${ALL[@]}" --ps-elements lattice-linear --grid 18 9 18
pair f_fine rough8 "${ALL[@]}" "${Q[@]}" --ps-subdivide 5 --grid 20
pair f_win rough8 "${ALL[@]}" "${Q[@]}" --grid 20 "${WIN[@]}"
pair f_winfine rough8 --field density_a velocity_a "${Q[@]}" --grid 64 "${WIN[@]}"
pair f_winden rough8 --field density_a "${Q[@]}" --grid 20 "${WIN[@]}"
pair f_large rough3 "${ALL[@]}" "${Q[@]}" --ps-subdivide 1 --grid 70
LAMINA_LATTICE_SLAB_GB=0.0002 pair f_slabs rough8 "${ALL[@]}" "${Q[@]}" --grid 20
refused() {   # refused LABEL PATTERN ARGS...
    local label=$1 pat=$2; shift 2
    if "${BIN}" "$@" > "${TMP}/refused.log" 2>&1; then echo "   FAIL L6 ${label}: the run went on"; return 1; fi
    grep -q -- "${pat}" "${TMP}/refused.log" || { echo "   FAIL L6 ${label}: no message '${pat}'"; return 1; }
    echo "   OK   L6 ${label}"
}
L6=0
refused "no periodic box" "needs a periodic box" "${SNAP}" "${TMP}/x" --input-format 105 --mpc-unit 1000 --exact \
    --field density_a --grid 8 --ps-elements quadratic || L6=1
"${PY}" "${SCRIPT_DIR}/generate_ps_test_data.py" --out "${TMP}/odd.hdf5" --n 6 --box ${BOX} --jitter-frac 0 >/dev/null
"${PY}" - "${TMP}/odd.hdf5" <<'PY'
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "a") as f:        # drop one particle: 215 is no cube
    for k in ("Coordinates", "Velocities", "ParticleIDs", "InitialCoordinates"):
        d = f["PartType1/" + k][:-1]; del f["PartType1/" + k]; f.create_dataset("PartType1/" + k, data=d)
    for a in ("NumPart_ThisFile", "NumPart_Total"):
        v = f["Header"].attrs[a].copy(); v[1] -= 1; f["Header"].attrs[a] = v
PY
refused "no cube of particles" "no cube of an integer" "${TMP}/odd.hdf5" "${TMP}/x" "${COMMON[@]}" --ps-elements quadratic || L6=1
"${PY}" - "${SNAP}" "${TMP}/badids.hdf5" <<'PY'
import sys, h5py, numpy as np
with h5py.File(sys.argv[1]) as f, h5py.File(sys.argv[2], "w") as g:     # IDs shuffled against the lattice
    h = g.create_group("Header")
    for k, v in f["Header"].attrs.items(): h.attrs[k] = v
    for k in ("Coordinates", "Velocities", "InitialCoordinates"): g.create_dataset("PartType1/" + k, data=f["PartType1/" + k][:])
    g.create_dataset("PartType1/ParticleIDs", data=np.random.default_rng(3).permutation(f["PartType1/ParticleIDs"][:]))
PY
refused "IDs not in lattice order" "not ordered by ID on the lattice" "${TMP}/badids.hdf5" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-ids || L6=1
refused "--ps-subdivide alone" "go with '--ps-elements" "${SNAP}" "${TMP}/x" "${COMMON[@]}" --ps-subdivide 3 || L6=1
refused "plain IDs read as tiles" "not ordered by ID on the lattice" "${SNAP}" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles 2 || L6=1
refused "tiles not dividing n" "does not divide" "${TMP}/tiled.hdf5" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles 5 || L6=1
"${PY}" - "${TMP}/tiled.hdf5" "${TMP}/tilednoic.hdf5" <<'PY'
import sys, h5py
with h5py.File(sys.argv[1]) as f, h5py.File(sys.argv[2], "w") as g:     # tile-numbered, no initial positions
    h = g.create_group("Header")
    for k, v in f["Header"].attrs.items(): h.attrs[k] = v
    for k in ("Coordinates", "Velocities", "ParticleIDs"): g.create_dataset("PartType1/" + k, data=f["PartType1/" + k][:])
PY
refused "two particles with one ID" "repeat an ID another one has" "${TMP}/twice.hdf5" "${TMP}/x" "${COMMON[@]}" --ps-elements quadratic --ps-lattice-ids || L6=1
refused "--auto-tune-report without --grid" "give '--grid'" "${TMP}/packed.hdf5" "${TMP}/x" --periodic --input-format 105 --mpc-unit 1000 \
    --exact --field density_a "${L10[@]}" --auto-tune-report || L6=1
refused "auto without initial positions" "needs the initial positions" "${TMP}/tilednoic.hdf5" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles auto || L6=1
refused "--ps-lattice-tiles 0" "1 or more tiles per axis" "${TMP}/tiled.hdf5" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles 0 || L6=1
refused "--ps-lattice-tiles alone" "goes with '--ps-lattice-ids'" "${SNAP}" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --ps-lattice-tiles 2 || L6=1
refused "--partition" "works in x slabs of its own" "${SNAP}" "${TMP}/x" "${COMMON[@]}" \
    --ps-elements quadratic --partition 2 || L6=1
refused "--face-gradient" "own velocity gradient" "${SNAP}" "${TMP}/x" "${ZOOM[@]}" --ps-elements quadratic --face-gradient || L6=1
"${PY}" - "${TMP}" ${N} ${BOX} ${AMP} ${G} $(( L6 + L9 + DIRECT + FACES )) <<'PY'
import sys
import numpy as np
tmp, n, box, amp, G, l6 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
ok = l6 == 0
def check(label, cond, detail):
    global ok
    print(f"   {'OK  ' if cond else 'FAIL'} {label}: {detail}")
    ok &= bool(cond)
import os
REAL = np.dtype(os.environ.get("LAMINA_TEST_REAL", "float32"))   # the grids: tests/precision.sh
def grid(tag, sfx="a_den"): return np.fromfile(f"{tmp}/{tag}.{sfx}", REAL).astype(np.float64)
# the exact cell averages: x = q + A sin(k q) per axis (the generator's A = amplitude_factor / k)
k = 2 * np.pi / box; A = amp / k
q = (np.arange(4_000_000) + 0.5) * box / 4_000_000
x = np.mod(q + A * np.sin(k * q), box)
rho1 = np.bincount(np.minimum((x / box * G).astype(int), G - 1), minlength=G) / (4_000_000 / G)
truth = (rho1[:, None, None] * rho1[None, :, None] * rho1[None, None, :]).ravel()
for t in ("lin1", "quad1", "quad2", "quad4", "quad2f", "cub2", "ids"):
    m = grid(t).mean()
    if t in ("lin1", "quad2", "quad2f", "cub2"):
        check(f"L1 mass exact ({t})", abs(m - 1.) < 2e-6, f"mean rho/rho_bar = {m:.9f}")
def err(t): return np.sqrt(np.mean(((grid(t) - truth) / truth) ** 2))
dl = np.sqrt(np.mean(((grid("lin1") - grid("delaunay")) / grid("delaunay")) ** 2))
check("L2 lattice-linear m=1 ~ Delaunay", dl < 0.3 * err("delaunay") + 0.02,
      f"rms rel difference {dl:.4f} (each vs exact: lattice {err('lin1'):.4f}, Delaunay {err('delaunay'):.4f})")
e1, e2, e4, ef = err("quad1"), err("quad2"), err("quad4"), err("quad2f")
check("L3 quadratic beats linear", e2 < 0.75 * err("lin1"), f"rms rel error: linear {err('lin1'):.4f}, quadratic m=2 {e2:.4f}")
d24 = np.sqrt(np.mean(((grid("quad2") - grid("quad4")) / grid("quad4")) ** 2))
d14 = np.sqrt(np.mean(((grid("quad1") - grid("quad4")) / grid("quad4")) ** 2))
check("L3 converges in --ps-subdivide", d24 < 0.5 * d14, f"vs m=4: m=1 {d14:.4f}, m=2 {d24:.4f}; fold levels 2: error {ef:.4f}")
check("L3 cubic beats quadratic on smooth waves", err("cub2") < e2, f"rms rel error m=2: quadratic {e2:.4f}, cubic {err('cub2'):.4f}")
di = np.max(np.abs(grid("ids") - grid("lin1")) / grid("lin1"))
check("L4 --ps-lattice-ids on shuffled particles", di < 1e-5, f"max rel difference {di:.2e}")
dt = np.max(np.abs(grid("tiles") - grid("lin1")) / grid("lin1"))
check("L4 --ps-lattice-tiles on tile-numbered particles", dt < 1e-5, f"max rel difference {dt:.2e}")
da = max(np.max(np.abs(grid(t) - grid("lin1")) / grid("lin1")) for t in ("tilesauto", "idsauto"))
logs = {t: open(f"{tmp}/{t}.log").read() for t in ("tilesauto", "idsauto")}
found = "2^3 tiles" in logs["tilesauto"] and "1^3 tile " in logs["idsauto"]
check("L4 --ps-lattice-tiles auto finds 2^3 tiles and 1 tile", da < 1e-5 and found,
      f"max rel difference {da:.2e}, logged {'right' if found else 'WRONG'} tilings")
ns = np.fromfile(f"{tmp}/quad2.a_stream_n", np.uint32).astype(np.int64)
rec = np.fromfile(f"{tmp}/quad2.a_stream_rec", np.float32).reshape(-1, 5).astype(np.float64)
kept = np.minimum(ns, 8); cell = np.repeat(np.arange(ns.size), kept)
check("L5 records = kept streams", len(rec) == kept.sum(), f"{len(rec)} records, {kept.sum()} kept streams")
sd = np.bincount(cell, rec[:, 0], ns.size); sv = np.bincount(cell, rec[:, 1], ns.size)
den, st = grid("quad2"), grid("quad2", "a_streams")
check("L5 stream densities add up", np.max(np.abs(sd - den) / den) < 1e-5, f"max rel {np.max(np.abs(sd - den) / den):.2e}")
check("L5 volume fractions add up", np.max(np.abs(sv - st)) < 1e-5, f"max abs {np.max(np.abs(sv - st)):.2e}")
single = st < 1. + 1e-4
check("L5 single-stream cells hold one stream", np.all(ns[single] == 1),
      f"{single.sum()} single-stream cells, {np.sum(ns[single] != 1)} with another count; mean streams {ns.mean():.3f}")
# the maps (src/cell_stream_maps.h): the count found; the records heaviest first, past the cap the last one the rest
start = np.concatenate([[0], np.cumsum(kept)])
want = np.zeros((5, ns.size)); want[0] = ns
for c in range(ns.size):
    r = rec[start[c]:start[c + 1]]
    want[1, c] = np.sum(r[:, 1] >= 0.05)
    if len(r):
        want[2, c] = r[0, 0] / r[0, 1] if r[0, 1] > 0 else 0.
        want[4, c] = r[0, 0] / r[:, 0].sum() if r[:, 0].sum() > 0 else 0.
        if len(r) > 1:
            want[3, c] = r[1, 0] / r[1, 1] if r[1, 1] > 0 else 0.
got = np.array([grid("quad2", s) for s in ("a_cellStreams", "a_cellStreamsMajor", "a_stream1Den", "a_stream2Den",
                                            "a_stream1Share")])
err = np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-6))
check("L5 the per-stream maps hold what the records say", err < 1e-5,
      f"max rel {err:.1e}; {np.mean(ns > 8) * 100:.1f}% of cells over the cap of 8")
# L7: lattice-linear m = 1 against the Delaunay run, field by field (rms difference over the field's rms)
zf = ("a_den", "a_vel", "a_velGrad", "a_velDiv", "a_velDispTensor", "caustic")
rel = {f: np.sqrt(np.mean((grid("zlin", f) - grid("zdel", f)) ** 2) / np.mean(grid("zdel", f) ** 2)) for f in zf}
check("L7 gradient, divergence, dispersion and caustics as Delaunay's", max(rel.values()) < 1e-3
      and grid("zdel", "caustic").sum() > 0, ", ".join(f"{f.replace('a_', '')} {v:.1e}" for f, v in rel.items())
      + f"; {int(grid('zdel', 'caustic').sum())} caustic cells")
# L8: the window against the full run's cells
ix = [np.arange(24, 40) % G, np.arange(5, 15), np.arange(G)]
worst = 0.
for f in zf + ("a_streams",):
    full = grid("zq2", f); comps = full.size // G ** 3
    sub = full.reshape(G, G, G, comps)[np.ix_(*ix)].ravel()
    win = grid("zq2win", f)
    worst = max(worst, np.max(np.abs(win - sub)) / max(np.max(np.abs(full)), 1e-30) if win.size == sub.size else 1.)
check("L8 --grid-window holds the full run's cells (wrapping in x)", worst < 1e-5, f"max |difference| / max {worst:.1e}")
sub = ns.reshape(G, G, G)[np.ix_(*ix)].ravel()
nsw = np.fromfile(f"{tmp}/swin.a_stream_n", np.uint32).astype(np.int64)
check("L8 the window's per-stream counts are the full run's", np.array_equal(sub, nsw),
      f"{nsw.size} cells, {int(np.sum(sub != nsw)) if sub.size == nsw.size else 'size differs'} differ")
# L9: the window from the kept lattice against the one placed from the snapshot
worst = 0.
for f in zf + ("a_streams",):
    a, b = grid("zq2win", f), grid("zq2c2", f)
    worst = max(worst, np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30) if a.size == b.size else 1.)
check("L9 the lattice read from the cache gives the same cells", worst < 1e-12, f"max |difference| / max {worst:.1e}")
# L10: straight onto the lattice against the particle list
def far(a, b, rel=True):
    out = 0.
    for f in ("a_den", "a_streams", "a_vel"):
        x, y = grid(a, f), grid(b, f)
        out = max(out, np.max(np.abs(x - y)) / np.max(np.abs(x)) if x.size == y.size else 1.)
    return out
d = {t: far(f"r_{t}_d", f"r_{t}_l") for t in ("packed", "wide", "parts", "tiles", "ics", "win")}
check("L10 read straight onto the lattice = the particle list's grids", max(d.values()) < 1e-6, ", ".join(f"{k} {v:.0e}" for k, v in d.items()))
d = {t: far("r_packed_d", f"r_{t}") for t in ("kept1", "kept2", "slabs")}
check("L10 the lattice kept by such a run, and thin slabs, give the same grids", max(d.values()) < 1e-6, ", ".join(f"{k} {v:.0e}" for k, v in d.items()))
# L11: each face cut once against tetrahedron by tetrahedron: over the largest value of the field, cell by cell
def apart(tag):
    out = {}
    for f in ("a_den", "a_streams", "a_vel", "a_velGrad", "a_velDiv"):
        if os.path.exists(f"{tmp}/{tag}.t.{f}"):
            x, y = grid(f"{tag}.t", f), grid(f"{tag}.f", f)
            out[f] = np.max(np.abs(x - y)) / np.max(np.abs(x)) if x.size == y.size else 1.
            if not np.all(np.isfinite(y)): out[f] = np.inf
    return out
tags = ("rough", "vel", "den", "grad", "odd", "small", "line", "cub", "rest", "flat", "moved", "halo", "point", "plane", "thread", "steps", "fine",
        "win", "winfine", "winden", "large", "slabs")
d = {t: apart(f"f_{t}") for t in tags}
check("L11 each face cut once = tetrahedron by tetrahedron", max(max(v.values()) for v in d.values()) < (1e-6 if REAL.itemsize == 4 else 1e-9),
      ", ".join(f"{t} {max(v.values()):.0e}" for t, v in d.items()))
m = max((abs(grid(f"f_{t}.{c}").mean() - 1.), f"{t}.{c}") for t in tags if t not in ("grad", "win", "winfine", "winden") for c in "ft")
check("L11 the mass is exact in all of them", m[0] < 2e-6, f"mean rho/rho_bar off by {m[0]:.0e} at most ({m[1]})")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "------------------------------------------------------------"
[ ${rc} -eq 0 ] && echo "RESULT: PASS  (lattice elements: mass exact, quadratic beats linear, cell streams consistent, zoom fields and windows, kept lattice, shared faces)" || echo "RESULT: FAIL"
exit ${rc}
