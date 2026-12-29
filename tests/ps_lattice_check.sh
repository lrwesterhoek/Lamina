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
#       quadratic elements' pairing of the sites may start one site over when the initial positions lie more than a quarter
#       of a spacing below the sites);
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
#   L11 each face cut once (CGAL_triangulation/lattice_faces.h) gives the grids of the cut tetrahedron by tetrahedron
#       (LAMINA_TEST_LATTICE_TETS=1): particles thrown about by several spacings (every cell in many folded streams), a
#       lattice at rest with its faces on the cells' planes, one moved a whole spacing in x (planes met by rounding only),
#       sheets pressed flat, into lines and into points (on the cells' planes too), collapsed haloes, every element and cut,
#       odd sides, cells of three lengths, thin slabs, wrapping windows, sub-cubes larger than the scratch, and any choice
#       of fields; the mass is exact; the caustic cells (--ps-caustics) are the same byte for byte
#   L12 'dispersion_a' against the moments of the same tetrahedra cut plane by plane in numpy, no volume or gradient in them:
#       rough lattices, unequal cells, tetrahedra of many cells (these from the clip's second moments, where they are not
#       thin) and some squashed to 1e-6 of a cell (where those lose all digits), one thread; a box that moves as one has none;
#       cells 5000 times finer than the lattice against the exact numbers of a uniform flow
#   L13 particles without a finite velocity: the run says so, and only the cells they reach have none
#   L14 --ps-cell-streams with little memory for the records (LAMINA_LATTICE_SLAB_GB), the particles pressed together in x so
#       that some layers have many more than the plan's mean: the passes that turn out too large are given up and done
#       over, and counts, records, maps and grids are those of one pass
#   L15 windows one cell thick in x, in y or in both, on a grid much finer than the lattice, and passes of one layer: the faces are
#       followed through the wanted columns of cells alone, so in less time than the tetrahedra one by one, with the same grids
#   L16 a run that writes its files as it goes holds a layer of its grids for each thread, and plans them
#   L17 thin windows as those of L15 where the particles lie 1e-12 to 1e-8 spacings from the grid's planes (L11's comparison)
#   L18 a lattice at the cell centres, its initial positions 1e-3 spacings to either side of them: the same quadratic and
#       cubic grids; a kept lattice whose sites were numbered from another cut is not read
#   L19 the tetrahedra one by one (LAMINA_TEST_LATTICE_TETS=1, and the per-stream records): each one's volume in a cell from its
#       faces in projection (CGAL_triangulation/exact_proj.h) is that of L12's pieces, clipped in numpy, and so are the mass and
#       the velocity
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
# the memory check, in GB of 2^30 bytes: the sites of float64 positions take 36 bytes, not 24 (13824 of them); a cached lattice's as it was kept
sites() { sed -n 's/.* at its peak (particles \([^,]*\),.*/\1/p' "${TMP}/$1.log"; }
[ "$(sites r_packed_d)" = 0.00030899 ] && [ "$(sites r_wide_d)" = 0.000463486 ] || { echo "   FAIL L10 the sites' memory"; DIRECT=1; }
for t in packed wide parts tiles ics win; do
    grep -q 'straight onto their lattice sites' "${TMP}/r_${t}_d.log" && ! grep -q 'straight onto their lattice sites' "${TMP}/r_${t}_l.log" \
        || { echo "   FAIL L10 ${t}: the wrong route was taken"; DIRECT=1; }
done
grep -q 'Lattice cached' "${TMP}/r_kept2.log" || { echo "   FAIL L10 the kept lattice was not read"; DIRECT=1; }
# L11: hard lattices, each with both cuts (.f: every face once, .t: tetrahedron by tetrahedron)
"${PY}" - "${SNAP}" "${TMP}" ${BOX} <<'PY'
import sys, h5py, numpy as np
src, tmp = sys.argv[1], sys.argv[2]
def write(name, n, disp, vel, box=float(sys.argv[3]), at=0.5):       # (a site at 'at' spacings from its cell's corner)
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + at) * box / n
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
write("rough4", 4, 0.6 * r.normal(size=(64, 3)), 300. * r.normal(size=(64, 3)), 125., 0.25)      # (0.125 Mpc: a float32 of its own)
write("rough5", 5, 0.4 * r.normal(size=(125, 3)), 300. * r.normal(size=(125, 3)), 125., 0.25)
write("cold", 4, 0.6 * r.normal(size=(64, 3)), np.tile([3000., -2000., 500.], (64, 1)))
write("flow", 4, np.zeros((64, 3)), 100. * np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3), 125.)
q = np.stack(np.meshgrid(*[np.arange(6) + 0.25] * 3, indexing="ij"), -1).reshape(-1, 3); tent = 0.3 * r.normal(size=(216, 3))
at = np.abs((q + tent) % 6 - 3)                                  # 3 layers on one sheet of slanted planes, 1e-6 to 1e-3 off it
tent[:, 2] = 1. - (q[:, 2] - 0.25) % 3 + 0.45 * at[:, 0] - 0.35 * at[:, 1] + 10. ** r.uniform(-6, -3, 216) * r.choice([-1., 1.], 216)
write("squash", 6, tent, 300. * r.normal(size=(216, 3)), 125., 0.25)
q = np.stack(np.meshgrid(*[np.arange(12) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)
write("pressed", 12, 0.8 * r.normal(size=(1728, 3)) - 0.9 * (q - 6.) * [1., 0., 0.], 300. * r.normal(size=(1728, 3)))
write("steps", 9, 0.5 * r.integers(-4, 5, (729, 3)), 300. * r.normal(size=(729, 3)))     # half spacings: tetrahedra flat to rounding
q = np.stack(np.meshgrid(*[np.arange(16.)] * 3, indexing="ij"), -1).reshape(-1, 3); waves = [2 * np.pi * q[:, d] / p for d, p in enumerate((8, 4, 8))]
near = 10. ** r.uniform(-12, -8, q.shape) * r.choice([-1., 1.], q.shape)      # planes of a grid of 128 all but touched, in x and in y
near[:, 2] = 0.35 * np.sin(waves[0]) * np.cos(waves[1]) + 0.3 * np.sin(waves[2])
write("near", 16, near, 300. * r.normal(size=(4096, 3)))
PY
FACES=0
pair() {   # pair TAG SNAPSHOT EXTRA...: the two cuts of one run, the log telling them apart
    local tag=$1 in="${TMP}/$2.hdf5" c TIMEFORMAT=%U; shift 2
    for c in f t; do
        { time env $( [ ${c} = t ] && echo LAMINA_TEST_LATTICE_TETS=1 ) "${BIN}" "${in}" "${TMP}/${tag}.${c}" --periodic --input-format 105 \
            --mpc-unit 1000 --exact "$@" > "${TMP}/${tag}.${c}.log" 2>&1; } 2> "${TMP}/${tag}.${c}.cpu" \
            || { echo "FAIL: run ${tag} (${c}) exited non-zero (log ${TMP}/${tag}.${c}.log)"; exit 1; }
    done
    grep -q 'each face cut once' "${TMP}/${tag}.f.log" && ! grep -q 'each face cut once' "${TMP}/${tag}.t.log" \
        || { echo "   FAIL L11 ${tag}: the wrong cut was taken"; FACES=1; }
}
timed() {  # as pair, three times on one thread (threads that wait for others count as CPU time on a busy machine)
    local k c
    rm -f "${TMP}/$1".[ft].cpus
    for k in 1 2 3; do
        OMP_NUM_THREADS=1 pair "$@"
        for c in f t; do cat "${TMP}/$1.${c}.cpu" >> "${TMP}/$1.${c}.cpus"; done
    done
}
ALL=(--field density_a velocity_a gradient_a divergence_a dispersion_a --ps-caustics)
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
pair f_flatfine flat --field density_a --ps-caustics "${Q[@]}" --grid 60
pair f_moved moved "${ALL[@]}" "${Q[@]}" --grid 96
pair f_halo halo "${ALL[@]}" "${Q[@]}" --grid 24
pair f_halofine halo --field density_a --ps-caustics "${Q[@]}" --grid 90
pair f_wins moved --field density_a dispersion_a --ps-caustics "${Q[@]}" --grid 96 --grid-window 95 110 20 60 30 31.5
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
# L15
timed f_thinx crossed --field density_a velocity_a "${Q[@]}" --grid 1024 --grid-window 0.05371 0.05375 0 0.1 0 0.1
timed f_thiny crossed --field density_a velocity_a "${Q[@]}" --grid 1024 --grid-window 0 0.1 0.09991 0.09993 0 0.1
pair f_thinxy crossed "${ALL[@]}" "${Q[@]}" --grid 1024 --grid-window 0.05371 0.05375 0.0213 0.0214 0 0.1
pair f_thinrough rough8 "${ALL[@]}" "${Q[@]}" --grid 64 --grid-window 0.0501 0.0504 0 0.1 0 0.1
pair f_thinhalo halo "${ALL[@]}" "${Q[@]}" --grid 90 --grid-window 0 0.1 0.0501 0.0504 0 0.1
pair f_thincub rough9 "${ALL[@]}" --ps-elements cubic --grid 50 --grid-window 0.0421 0.0439 0.099 0.101 0 0.1
# L17
NEAR=("${ALL[@]}" --ps-elements lattice-linear --ps-subdivide 1 --grid 128 --grid-window)
pair f_thinnearx near "${NEAR[@]}" 0.046875 0.04765625 0 0.1 0 0.1
pair f_thinneary near "${NEAR[@]}" 0 0.1 0.046875 0.04765625 0 0.1
pair f_thinnearxy near "${NEAR[@]}" 0.046 0.0477 0.0461 0.0469 0 0.1
LAMINA_LATTICE_SLAB_GB=1e-6 timed f_layers crossed --field density_a velocity_a "${Q[@]}" --grid 48
# L16
for t in 1 4; do
    OMP_NUM_THREADS=${t} "${BIN}" "${SNAP}" "${TMP}/x" --periodic --input-format 105 --mpc-unit 1000 --exact --ps-elements lattice-linear \
        --field density_a velocity_a gradient_a --grid 64 2048 2048 \
        --auto-tune-report > "${TMP}/report_${t}.log" 2>&1 || { echo "FAIL: --auto-tune-report"; exit 1; }
done
# L12
MOM=(--field density_a dispersion_a)
pair m_rough4 rough4 "${MOM[@]}" "${Q[@]}" --grid 7 6 9
pair m_rough5 rough5 "${MOM[@]}" "${Q[@]}" --grid 8
pair m_fine rough4 "${MOM[@]}" "${Q[@]}" --ps-subdivide 1 --grid 20 21 19
pair m_squash squash "${MOM[@]}" --ps-elements lattice-linear --ps-subdivide 1 --grid 12
pair m_cold cold "${MOM[@]}" "${Q[@]}" --grid 8
pair m_deep flow "${MOM[@]}" "${Q[@]}" --ps-subdivide 1 --grid 20000 --grid-window 0.0405 0.040524 0.052 0.052018 0.063 0.063012
OMP_NUM_THREADS=1 pair m_one rough4 "${MOM[@]}" "${Q[@]}" --grid 7 6 9
# L19
alone() {  # alone TAG EXTRA...: the density and the velocity of 'rough4', where the tetrahedra go one by one
    local tag=$1; shift
    "${BIN}" "${TMP}/rough4.hdf5" "${TMP}/${tag}" --periodic --input-format 105 --mpc-unit 1000 --exact --field density_a velocity_a "${Q[@]}" "$@" > "${TMP}/${tag}.log" 2>&1 \
        || { echo "FAIL: run ${tag} exited non-zero (log ${TMP}/${tag}.log)"; exit 1; }
}
LAMINA_TEST_LATTICE_TETS=1 alone v_rough4 --grid 7 6 9
LAMINA_TEST_LATTICE_TETS=1 alone v_fine --ps-subdivide 1 --grid 20 21 19
alone v_records --ps-cell-streams 512 --grid 7 6 9
# L13: three particles of the smooth lattice without a velocity, and the same with an ordinary one
"${PY}" - "${SNAP}" "${TMP}" <<'PY'
import sys, h5py, numpy as np
for name, v in (("lost", [np.nan, np.inf, np.nan]), ("found", [0., 0., 0.])):
    with h5py.File(sys.argv[1]) as f, h5py.File(f"{sys.argv[2]}/{name}.hdf5", "w") as g:
        h = g.create_group("Header")
        for k, a in f["Header"].attrs.items(): h.attrs[k] = a
        for k in f["PartType1"]: f.copy("PartType1/" + k, g.require_group("PartType1"))
        u = g["PartType1/Velocities"][:]; u[[100, 5000, 9000], [0, 1, 2]] = v
        g["PartType1/Velocities"][...] = u
PY
for t in lost found; do run n_${t} "${TMP}/${t}.hdf5" --ps-elements quadratic --field density_a velocity_a dispersion_a; done
# L18
"${PY}" - "${TMP}/rough8.hdf5" "${TMP}" <<'PY'
import sys, h5py, shutil
for name, off in (("above", 1e-3), ("below", -1e-3)):
    shutil.copy(sys.argv[1], f"{sys.argv[2]}/{name}.hdf5")
    with h5py.File(f"{sys.argv[2]}/{name}.hdf5", "a") as f: f["PartType1/InitialCoordinates"][...] += off * f["Header"].attrs["BoxSize"] / 8
PY
for t in above below; do for e in quadratic cubic; do run c_${t}_${e} "${TMP}/${t}.hdf5" --ps-elements ${e}; done; done
mkdir -p "${TMP}/lcache2"
KEPT=(--ps-elements quadratic --tessellation-cache "${TMP}/lcache2")
run c_kept1 "${TMP}/below.hdf5" "${KEPT[@]}"
run c_kept2 "${TMP}/below.hdf5" "${KEPT[@]}"
"${PY}" - "${TMP}"/lcache2/lattice_*.bin <<'PY'
import re, sys                                  # the offset of x written one spacing lower
with open(sys.argv[1], "rb") as f: data = f.read()
at = re.search(rb"\nf0=([^,]*)", data)
with open(sys.argv[1], "wb") as f: f.write(data[:at.start(1)] + float.hex(float.fromhex(at[1].decode()) - 1.).encode() + data[at.end(1):])
PY
run c_kept3 "${TMP}/below.hdf5" "${KEPT[@]}"
# L14
ST=(--ps-cell-streams 4 --ps-caustics)
for e in "lattice-linear 1" "quadratic 1"; do
    t=${e%% *}
    run st_${t} "${TMP}/pressed.hdf5" --ps-elements ${t} --ps-subdivide ${e##* } "${ST[@]}"
    for gb in 0.02 0.005 0.00001; do
        LAMINA_LATTICE_SLAB_GB=${gb} run st_${t}_${gb} "${TMP}/pressed.hdf5" --ps-elements ${t} --ps-subdivide ${e##* } "${ST[@]}"
    done
done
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
import os, re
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
    for f in ("a_den", "a_streams", "a_vel", "a_velGrad", "a_velDiv", "a_velDispTensor"):
        if os.path.exists(f"{tmp}/{tag}.t.{f}"):
            x, y = grid(f"{tag}.t", f), grid(f"{tag}.f", f)
            out[f] = np.max(np.abs(x - y)) / np.max(np.abs(x)) if x.size == y.size else 1.
            if not np.all(np.isfinite(y)): out[f] = np.inf
    return out
tags = ("rough", "vel", "den", "grad", "odd", "small", "line", "cub", "rest", "flat", "flatfine", "moved", "wins", "halo", "halofine", "point", "plane", "thread", "steps", "fine",
        "win", "winfine", "winden", "large", "slabs", "layers", "thinx", "thiny", "thinxy", "thinrough", "thinhalo", "thincub", "thinnearx", "thinneary", "thinnearxy")
d = {t: apart(f"f_{t}") for t in tags}
# (all but straight lines: their densities change by some 10%, their gradients by 1e-7, when the lattice moves by 1e-11 of a cell, the
# step that the faces' cut takes off the grid's planes; so no closer than that)
near = {t: 1e-6 if REAL.itemsize == 4 or t == "thread" else 1e-9 for t in tags}
check("L11 each face cut once = tetrahedron by tetrahedron", all(max(v.values()) < near[t] for t, v in d.items()),
      ", ".join(f"{t} {max(v.values()):.0e}" for t, v in d.items()))
m = max((abs(grid(f"f_{t}.{c}").mean() - 1.), f"{t}.{c}") for t in tags if t not in ("grad", "win", "wins", "winfine", "winden") and not t.startswith("thin") for c in "ft")
check("L11 the mass is exact in all of them", m[0] < 2e-6, f"mean rho/rho_bar off by {m[0]:.0e} at most ({m[1]})")
def same(tag): return open(f"{tmp}/f_{tag}.f.caustic", "rb").read() == open(f"{tmp}/f_{tag}.t.caustic", "rb").read()
marked = [t for t in tags if os.path.exists(f"{tmp}/f_{t}.t.caustic")]
share = {t: grid(f"f_{t}.t", "caustic").mean() for t in marked}
check("L11 the same caustic cells, byte for byte", len(marked) > 15 and all(same(t) for t in marked) and share["flatfine"] < 0.9 and share["halofine"] < 0.9,
      ", ".join(f"{t} {'' if same(t) else 'DIFFER '}{100. * v:.0f}%" for t, v in share.items()))
# L12: the elements' sub-tetrahedra, made and cut here: every plane of the grid splits an edge that crosses it, both halves
# kept, each with its share of the mass, until none crosses
import h5py
def tetrahedra(name, m, curved, G):
    with h5py.File(f"{tmp}/{name}.hdf5") as f:
        L, g = float(f["Header"].attrs["BoxSize"]), f["PartType1"]
        q, x, v = (g[k][:].astype(np.float64) for k in ("InitialCoordinates", "Coordinates", "Velocities"))
    n = round(len(q) ** (1 / 3)); h = L / n                 # (the particles are in the order of their sites)
    d = x - q; d -= L * np.round(d / L)
    A = np.concatenate([d, v], 1).reshape(n, n, n, 6)
    first = list(range(0, n, 2 if curved else 1)); size = [2 if curved else 1] * len(first)
    if curved and n % 2: first.pop(); size.pop(); size[-1] = 3
    W = np.zeros((n * m + 1, n))
    for a, l in zip(first, size):
        for k in range(l * m + (a + l == n)):
            for j in range(l + 1): W[a * m + k, (a + j) % n] += np.prod([(k / m - i) / (j - i) for i in range(l + 1) if i != j])
    P = np.einsum("ai,bj,ck,ijkq->abcq", W, W, W, A)
    for d, u in enumerate(np.ix_(*[np.arange(n * m + 1) / m + 0.25] * 3)): P[..., d] = (P[..., d] + u * h) * G[d] / L
    N = n * m
    c = [P[b & 1:N + (b & 1), b >> 1 & 1:N + (b >> 1 & 1), b >> 2:N + (b >> 2)].reshape(-1, 6) for b in range(8)]
    kuhn = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))
    return np.stack([np.stack([c[b] for b in t], 1) for t in kuhn], 1).reshape(-1, 4, 6)
def spread(T, G):
    out = np.zeros((np.prod(G), 14)); mean = T[:, :, 3:].mean((0, 1)); T[:, :, 3:] -= mean
    ia, ib = [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]
    for lot in range(0, len(T), 32):
        S = T[lot:lot + 32]; M = np.ones(len(S))
        for a in range(3):
            kept = []                                   # (what lies below the plane: no later one cuts it)
            for p in range(int(np.floor(S[:, :, a].min())) + 1, int(np.ceil(S[:, :, a].max()))):
                done = []
                while len(M):
                    u = S[:, :, a]; both = (u.min(1) < p) & (u.max(1) > p)
                    done.append((S[~both], M[~both])); S, M = S[both], M[both]
                    r = np.arange(len(M)); i, j = S[:, :, a].argmin(1), S[:, :, a].argmax(1)
                    t = (p - S[r, i, a]) / (S[r, j, a] - S[r, i, a]); mid = S[r, i] + t[:, None] * (S[r, j] - S[r, i]); mid[:, a] = p
                    lo, hi = S.copy(), S.copy(); lo[r, j] = mid; hi[r, i] = mid
                    S, M = np.concatenate([lo, hi]), np.concatenate([M * t, M * (1. - t)])
                S, M = np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done])
                low = S[:, :, a].max(1) <= p; kept.append((S[low], M[low])); S, M = S[~low], M[~low]
            kept.append((S, M)); S, M = np.concatenate([k[0] for k in kept]), np.concatenate([k[1] for k in kept])
        c = np.floor(S[:, :, :3].mean(1)).astype(int) % G; v = S[:, :, 3:]; s = v.sum(1)
        V = np.abs(np.linalg.det(S[:, 1:, :3] - S[:, :1, :3]))[:, None] / 6.
        Q = np.concatenate([M[:, None], M[:, None] * s / 4., M[:, None] * (np.einsum("ncq,ncq->nq", v[:, :, ia], v[:, :, ib]) + s[:, ia] * s[:, ib]) / 20., V, V * (s / 4. + mean)], 1)
        for q in range(14): out[:, q] += np.bincount((c[:, 0] * G[1] + c[:, 1]) * G[2] + c[:, 2], Q[:, q], len(out))
    w = out[:, :1]; mu = out[:, 1:4] / w
    w = w / w.mean()                                      # density, dispersion, and of all streams together: volume, volume and mass times velocity
    return w[:, 0], out[:, 4:10] / out[:, :1] - mu[:, ia] * mu[:, ib], out[:, 10:11], out[:, 11:], w * (mu + mean)
rms, dens, cut = {}, {}, {}
for name, m, curved, G in (("rough4", 2, True, (7, 6, 9)), ("rough5", 2, True, (8, 8, 8)), ("fine", 1, True, (20, 21, 19)), ("squash", 1, False, (12, 12, 12))):
    w, D, *cut[name] = spread(tetrahedra("rough4" if name == "fine" else name, m, curved, G), G)
    size = (D[:, 0] + D[:, 3] + D[:, 5])[:, None]
    for t in ("f", "t"):
        rms[f"{name}.{t}"] = np.max(np.abs(grid(f"m_{name}.{t}", "a_velDispTensor").reshape(-1, 6) - D) / size)
        dens[f"{name}.{t}"] = np.max(np.abs(grid(f"m_{name}.{t}") - w)) / w.max()
    cut[name].append(w[:, None])
check("L12 the dispersion is that of the tetrahedra cut in numpy, cell by cell", max(max(rms.values()), max(dens.values())) < 1e-6,
      ", ".join(f"{k} {v:.0e}" for k, v in rms.items()) + " of the trace; density " + ", ".join(f"{k} {v:.0e}" for k, v in dens.items()))
one = np.max(np.abs(grid("m_one.f", "a_velDispTensor") - grid("m_rough4.f", "a_velDispTensor"))) / np.max(grid("m_one.f", "a_velDispTensor"))
cold = max(np.max(np.abs(grid(f"m_cold.{t}", "a_velDispTensor"))) for t in "ft")
check("L12 the same with one thread, and none in a box that moves as one", one < 1e-6 and cold < 1e-12, f"{one:.0e}; {cold:.0e} (km/s)^2 at 3640 km/s")
# (a lattice at rest whose velocity grows by 100 km/s a spacing: a cell of width w has (100 w)^2 / 12 an axis, and no shear)
deep = {t: np.max(np.abs(grid(f"m_deep.{t}", "a_velDispTensor").reshape(-1, 6) / ((100. * 4 / 20000) ** 2 / 12.) - [1., 0., 0., 1., 0., 1.])) for t in "ft"}
check("L12 and in cells 5000 times finer than the lattice", max(deep.values()) < 1e-5, ", ".join(f"{t} {v:.0e}" for t, v in deep.items()))
# L19: over the largest value of each
n = np.fromfile(f"{tmp}/v_records.a_stream_n", np.uint32); rec = np.fromfile(f"{tmp}/v_records.a_stream_rec", np.float32).reshape(-1, 5).astype(np.float64)
cell = np.repeat(np.arange(n.size), n)
total = lambda a: np.stack([np.bincount(cell, q, n.size) for q in a.T], 1)
alone = {"records": [(total(a), cut["rough4"][q]) for a, q in ((rec[:, 1:2], 0), (rec[:, :1] * rec[:, 2:], 2), (rec[:, :1], 3))]}
for name in ("rough4", "fine"):
    volume = grid(f"v_{name}", "a_streams")[:, None]
    alone[name] = [(volume, cut[name][0]), (volume * grid(f"v_{name}", "a_vel").reshape(-1, 3), cut[name][1]), (grid(f"v_{name}")[:, None], cut[name][3])]
alone = {k: [np.max(np.abs(a - b)) / np.max(np.abs(b)) for a, b in v] for k, v in alone.items()}
check("L19 volume, velocity and density in a cell, each tetrahedron alone: those of the pieces cut in numpy", max(map(max, alone.values())) < 1e-6 and n.max() > 5,
      ", ".join(f"{k} " + " ".join(f"{v:.0e}" for v in a) for k, a in alone.items()) + f"; up to {n.max()} streams")
# L13
bad = np.isnan(grid("n_lost", "a_vel").reshape(-1, 3)).any(1); badD = np.isnan(grid("n_lost", "a_velDispTensor").reshape(-1, 6)).any(1)
far = max(np.max(np.abs(np.nan_to_num(grid("n_lost", f).reshape(bad.size, -1)[~bad] - grid("n_found", f).reshape(bad.size, -1)[~bad], nan=1e30))) / np.nanmax(np.abs(grid("n_found", f)))
          for f in ("a_den", "a_streams", "a_vel", "a_velDispTensor"))
said = "3 particles have no finite velocity" in open(f"{tmp}/n_lost.log").read() and "each face cut once" in open(f"{tmp}/n_found.log").read()
check("L13 particles without a velocity leave only their own cells without one", said and np.array_equal(bad, badD) and 3 <= bad.sum() < 1600 and far < 1e-6
      and np.isfinite(grid("n_lost")).all(), f"{bad.sum()} cells of {bad.size}; the others {far:.0e} from the run where they have one")
# L18
off = [np.max(np.abs(grid(f"c_above_{e}") - grid(f"c_below_{e}"))) / np.max(grid(f"c_above_{e}")) for e in ("quadratic", "cubic")]
check("L18 a lattice at the cell centres is cut into the same elements", max(off) < 1e-5, f"max difference over the peak: quadratic {off[0]:.1e}, cubic {off[1]:.1e}")
read = ["Lattice cached" in open(f"{tmp}/c_kept{i}.log").read() for i in (1, 2, 3)]
check("L18 a kept lattice numbered from another cut is not read", read == [False, True, False] and np.allclose(grid("c_kept3"), grid("c_kept1"), 1e-5), f"read: {read}")
# L14
worst, told, passes, right = 0., [], [], True
for t in ("lattice-linear", "quadratic"):
    one = np.fromfile(f"{tmp}/st_{t}.a_stream_n", np.uint32)
    rec = {gb: np.fromfile(f"{tmp}/st_{t}{gb}.a_stream_rec", np.float32).astype(np.float64) for gb in ("", "_0.02", "_0.005", "_0.00001")}
    for gb in ("_0.02", "_0.005", "_0.00001"):
        log = open(f"{tmp}/st_{t}{gb}.log").read()
        told.append(log.count("more per-stream records than planned")); passes.append(int(re.search(r"(\d+) passes of up to", log).group(1)))
        right &= np.array_equal(one, np.fromfile(f"{tmp}/st_{t}{gb}.a_stream_n", np.uint32)) and rec[gb].size == rec[""].size
        right &= np.array_equal(grid(f"st_{t}", "caustic"), grid(f"st_{t}{gb}", "caustic"))
        if not right: break
        # (streams of all but equal density may change places in a cell: their sums, and the values in order of size)
        cell = np.repeat(np.arange(one.size), np.minimum(one, 4))
        a, b = rec[""].reshape(-1, 5), rec[gb].reshape(-1, 5)
        worst = max(worst, np.max(np.abs(a[:, 0] - b[:, 0]) / a[:, 0]), *(np.max(np.abs(np.bincount(cell, a[:, 0] * a[:, c], one.size) - np.bincount(cell, b[:, 0] * b[:, c], one.size)))
                    / np.max(np.bincount(cell, np.abs(a[:, 0] * a[:, c]), one.size)) for c in range(1, 5)),
                    *(np.max(np.abs(grid(f"st_{t}", f) - grid(f"st_{t}{gb}", f))) / np.max(np.abs(grid(f"st_{t}", f))) for f in ("a_den", "a_streams", "a_vel")))
check("L14 the per-stream records in passes, some of them given up, are those of one pass", right and worst < 1e-4 and sum(told[:3]) > 0 and sum(told[3:]) > 0
      and max(told) < 12 and max(passes) == 32, f"{passes} passes, {told} given up, max difference {worst:.0e}")
# L15
spent = {t: [min(map(float, open(f"{tmp}/f_{t}.{c}.cpus").read().replace(",", ".").split())) for c in "ft"] for t in ("thinx", "thiny", "layers")}
# (passes of one layer: about as long, by the processor; a fault once made them take 2 to 5 times as long)
check("L15 a slice takes less time with shared faces than tetrahedron by tetrahedron, passes of one layer less than twice as long",
      all(a < b * (2 if t == "layers" else 1) for t, (a, b) in spent.items()),
      ", ".join(f"{t} {a:.2f} and {b:.2f} s" for t, (a, b) in spent.items()))
# L16
plan = [{w.split("=")[0]: float(w.split("=")[1]) for w in open(f"{tmp}/report_{t}.log").read().split("AUTO-TUNE-REPORT ")[1].split()} for t in (1, 4)]
want = 3 * 2048 ** 2 * 14 * REAL.itemsize / 2 ** 30
check("L16 the plan counts a layer of the output grids for each thread", abs(plan[1]["fixed_gb"] - plan[0]["fixed_gb"] - want) < 0.02,
      f"{plan[0]['fixed_gb']} GB on 1 thread, {plan[1]['fixed_gb']} on 4: {want:.2f} apart")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "------------------------------------------------------------"
[ ${rc} -eq 0 ] && echo "RESULT: PASS  (lattice elements: mass exact, quadratic beats linear, cell streams consistent, zoom fields and windows, kept lattice, shared faces, caustic cells and dispersion beside them)" || echo "RESULT: FAIL"
exit ${rc}
