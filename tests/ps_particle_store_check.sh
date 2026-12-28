#!/usr/bin/env bash
# PS-DTFE '--particle-store' (src/ps_particle_store.h): the particles on disk, a partition's share loaded at a time, must
# leave every output byte as it is with all of them in memory. And the reader that fills the particle list straight from the
# snapshot (src/io/snapshot_stream.cc) must fill it as the general one does.
#   A straight reader == general reader (one file, several, float32, IDs with gaps, masses, chunked, a length unit), in DTFE too
#   B store == memory on the same snapshots; nothing left in the folder; blocks smaller than the snapshot
#   C written in rounds (a short disk), one partition at a time, with the look-ahead, planned on a sample of the particles
#   D splits that differ per axis, padding past a neighbour, every field, cell streams, sample points, the mass audit,
#     '--scratch-dir', IDs that are all 0
#   E killed and resumed, from the store and from memory, each way round
#   F with a tessellation cache: only the partitions not cached; a window run that starts from the globals record
#   G 'auto': from the memory budget; 'off'; '--auto-tune-report'; a run that fits is the one it was; no room on the disk
#   H where it does not apply: one triangulation, '--interlace', a folder that is none
# Usage: tests/ps_particle_store_check.sh [--no-build]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
BIN="${PS_BIN}"
precision_require "${BIN}"
build_target "${1:-}" PS-DTFE o_ps
[ -x "${BIN}" ] || { echo "FAIL: ${BIN} not built"; exit 1; }

# everything of this suite is a file 'pst_*' in the temporary folder, or in the two folders below (made here, a pair a run)
OUT="${LAMINA_TEST_TMP}/pst"
STORE="$(mktemp -d "${LAMINA_TEST_TMP}/pst-store.XXXXXX")"
CACHE="$(mktemp -d "${LAMINA_TEST_TMP}/pst-cache.XXXXXX")"
tidy() {
    rm -f "${OUT}"_*.* "${CACHE}"/*.tess "${CACHE}"/globals_*.txt "${CACHE}"/*.occ "${OUT}"_*.runlog.checkpoint/* 2> /dev/null || true
    rmdir "${OUT}"_*.runlog.checkpoint 2> /dev/null || true
}
tidy
fails=0
export LAMINA_PARTICLE_STORE_KEEP_GB=0
export LAMINA_STREAM_ROWS=3000          # several blocks a file
export LAMINA_DEPOSIT_THREADS=1         # the double build's sums follow a deposit's thread count

echo "============================================================"
echo " PS-DTFE --particle-store check"
echo "============================================================"
"${PY}" - "${OUT}" <<'EOF'
import h5py, numpy as np, sys
root = sys.argv[1]
n, box = 28, 100.
rng = np.random.default_rng(3)
g = (np.arange(n) + .5) * box / n
q = np.stack([x.ravel() for x in np.meshgrid(g, g, g, indexing='ij')], 1)
q = (q + rng.uniform(-.35, .35, q.shape) * box / n) % box          # a glass-like start
k = 2 * np.pi / box
psi = np.zeros_like(q)
for m in range(12):
    kv = rng.integers(-3, 4, 3)
    if kv.any():
        e = kv / np.sqrt((kv**2).sum())
        psi += .45 / (k * np.sqrt((kv**2).sum())) * e * np.sin(k * (q @ kv) + rng.uniform(0, 6.28))[:, None]
x = (q + psi) % box
v = (100. * psi).astype('f4')
N = len(q)
ids = np.arange(1, N + 1, dtype='u8')
wide = ids * 400000 + 7                                            # gaps, past 32 bits
mass = (.05 * (1. + .2 * rng.standard_normal(N))).astype('f4')
snap = np.lexsort(tuple(np.floor(x[:, d] / box * 6) for d in range(3)))
ic = rng.permutation(N)
def write(name, sel, pos, idd, files=1, vel=None, masses=None, init=None, pack=False, unit=1.):
    for f in range(files):
        s = sel[f * N // files:(f + 1) * N // files]
        with h5py.File(f'{root}_{name}.hdf5' if files == 1 else f'{root}_{name}.{f}.hdf5', 'w') as h:
            H = h.create_group('Header').attrs
            here = np.zeros(6, 'i4'); here[1] = len(s)
            total = np.zeros(6, 'i4'); total[1] = N
            table = np.zeros(6); table[1] = 0. if masses is not None else .05
            H['NumPart_ThisFile'] = here; H['NumPart_Total'] = total; H['MassTable'] = table
            H['NumFilesPerSnapshot'] = files; H['BoxSize'] = box * unit; H['Time'] = 1.; H['Redshift'] = 0.
            H['Omega0'] = .3; H['OmegaLambda'] = .7; H['HubbleParam'] = .7
            G = h.create_group('PartType1')
            def put(what, data):
                kw = dict(chunks=(2500,) + ((1,) if data.ndim == 2 else ()), compression='gzip', shuffle=True) if pack else {}
                G.create_dataset(what, data=data, **kw)
            put('Coordinates', pos[s]); put('ParticleIDs', idd[s])
            if vel is not None: put('Velocities', vel[s])
            if masses is not None: put('Masses', masses[s])
            if init is not None: put('InitialCoordinates', init[s])
write('one', snap, x, ids, vel=v);                              write('one_ic', ic, q, ids)
write('many', snap, x.astype('f4'), wide, 3, v, mass);          write('many_ic', ic, q, wide, 2)
write('init', snap, x, ids, vel=v, init=q, pack=True)
write('noid', snap, x, 0 * ids, vel=v, init=q)
write('kpc', snap, x * 1000., ids, 2, v, unit=1000.);           write('kpc_ic', ic, q * 1000., ids, unit=1000.)
rng.uniform(0., box, (3000, 3)).tofile(f'{root}_points.bin')
EOF

COMMON=(--periodic)
FIELDS=(--field density_a velocity_a)
# the arguments of a snapshot
snapshot() {
    case "$1" in
        one)  echo "${OUT}_one.hdf5|--ps-lagrangian-input|${OUT}_one_ic.hdf5|--mpc-unit|1" ;;
        many) echo "${OUT}_many.%i.hdf5|--ps-lagrangian-input|${OUT}_many_ic.%i.hdf5|--mpc-unit|1" ;;
        init|noid) echo "${OUT}_$1.hdf5|--mpc-unit|1" ;;
        kpc)  echo "${OUT}_kpc.%i.hdf5|--ps-lagrangian-input|${OUT}_kpc_ic.hdf5|--mpc-unit|1000" ;;
    esac
}
# run <output name> <snapshot> <arguments ...>: its log in 'pst_<output>.log', its status in RC
run() {
    local out="${OUT}_$1" args; IFS='|' read -r -a args <<< "$(snapshot "$2")"; shift 2
    # (an option is given once: these three unless the caller's arguments have them)
    case " $* " in *" --ps-lagrangian-padding "*) ;; *) args+=(--ps-lagrangian-padding 3) ;; esac
    case " $* " in *" --max-concurrent "*) ;; *) args+=(--max-concurrent 3) ;; esac
    case " $* " in *" --grid "*) ;; *) args+=(--grid 24) ;; esac
    RC=0
    "${BIN}" "${args[0]}" "${out}" "${args[@]:1}" "${COMMON[@]}" "$@" > "${out}.log" 2>&1 || RC=$?
}
# ran <output name> <text>: the run ended well and its log holds the text
ran() { [ "${RC}" = 0 ] && has "${OUT}_$1.log" "$2"; }
bytes() { local rc=0; same "${OUT}_$1" "${OUT}_$2" || rc=$?; check_rc "${rc}" "$3"; }
said() { local rc=0; ran "$1" "$2" || rc=$?; check_rc "${rc}" "$3"; }
silent() { local rc=0; if [ "${RC}" != 0 ] || has "${OUT}_$1.log" "$2"; then rc=1; fi; check_rc "${rc}" "$3"; }

echo ""
echo "(A) the straight reader fills the list as the general one"
for s in one many init kpc; do
    LAMINA_SNAPSHOT_STREAM=0 run "${s}-general" "${s}" "${FIELDS[@]}" --partition 2 2 2 --particle-store off
    run "${s}-memory" "${s}" "${FIELDS[@]}" --partition 2 2 2 --particle-store off
    bytes "${s}-general" "${s}-memory" "${s}: the same outputs"
done
if [ -x "${DTFE_BIN}" ]; then
    for s in one many init; do
        IFS='|' read -r -a args <<< "$(snapshot "$s")"
        for how in general straight; do
            RC=0
            LAMINA_SNAPSHOT_STREAM="$([ "${how}" = general ] && echo 0 || echo 1)" "${DTFE_BIN}" "${args[0]}" "${OUT}_dtfe-$s-${how}" \
                --mpc-unit 1 "${COMMON[@]}" --grid 24 "${FIELDS[@]}" --max-concurrent 1 > "${OUT}_dtfe-$s-${how}.log" 2>&1 || RC=$?
            check_rc "${RC}" "DTFE, ${s}, the ${how} reader: runs"
        done
        bytes "dtfe-$s-general" "dtfe-$s-straight" "DTFE, ${s}: the same outputs"
    done
fi

echo ""
echo "(B) the particle store against the list in memory"
for s in one many init kpc; do
    run "${s}-store" "${s}" "${FIELDS[@]}" --partition 2 2 2 --particle-store "${STORE}"
    said "${s}-store" "stays on disk, in '" "${s}: the store was used"
    bytes "${s}-memory" "${s}-store" "${s}: the same outputs"
done
# the IC file's positions by ID stay in memory until the partitions are written, or go to a file where the budget has no room for
# them beside the grids
KEPT="the initial positions stay in memory"; FILED="the initial positions in a file of"
said many-store "${KEPT}" "many: the initial positions stay in memory"
silent many-store "${FILED}" "... and go to no file"
silent init-store "${KEPT}" "init: they are read with the snapshot"
for s in one many; do
    LAMINA_MEM_BUDGET_GB=0.0005 run "${s}-filed" "${s}" "${FIELDS[@]}" --partition 2 2 2 --particle-store "${STORE}"
    said "${s}-filed" "${FILED}" "${s}: a small budget sends them to a file"
    bytes "${s}-memory" "${s}-filed" "... the same outputs"
done
check_rc "$([ -z "$(ls -A "${STORE}")" ] && echo 0 || echo 1)" "its files are gone from the folder"

echo ""
echo "(C) a short disk: rounds"
P3=(--partition 3 3 3)
run ref3 many "${FIELDS[@]}" "${P3[@]}" --particle-store off
LAMINA_PARTICLE_STORE_GB=0.0012 run rounds many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}"
check_rc "$([ "$(grep -c 'LAMINA_PARTICLE_STORE_GB allows no more at once' "${OUT}_rounds.log")" -ge 3 ] && echo 0 || echo 1)" "written in at least three rounds"
bytes ref3 rounds "the same outputs, three partitions in flight"
said rounds "${KEPT}" "... the later rounds with the initial positions the first one wrote to a file"
LAMINA_MEM_BUDGET_GB=0.0005 LAMINA_PARTICLE_STORE_GB=0.0012 run rounds-filed many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}"
said rounds-filed "${FILED}" "... with those on file from the start"
bytes ref3 rounds-filed "the same outputs"
LAMINA_PARTICLE_STORE_GB=0.0012 LAMINA_OVERLAP=1 run ahead many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}" --max-concurrent 1
said ahead "look-ahead on" "one partition at a time, the next prepared beside it"
bytes ref3 ahead "the same outputs"
LAMINA_PARTICLE_STORE_GB=0.0012 run completion many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}" --ps-merge completion-order
said completion "LAMINA_PARTICLE_STORE_GB allows no more at once" "'--ps-merge completion-order' runs to its end in rounds"
LAMINA_PARTICLE_STORE_GB=0.0012 LAMINA_PARTICLE_STORE_SAMPLE=500 run sampled many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}"
said sampled " 498 sampled particles in" "the split planned on one particle in 44"
bytes ref3 sampled "the same outputs, in rounds"
LAMINA_PARTICLE_STORE_GB=0.00001 run tiny many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}"
check_rc "$([ "${RC}" != 0 ] && has "${OUT}_tiny.log" "LAMINA_PARTICLE_STORE_GB allows the particle store 1e-05 GB" && echo 0 || echo 1)" "a LAMINA_PARTICLE_STORE_GB that does not hold an eighth of it: refused, and the setting named"
LAMINA_PARTICLE_STORE_KEEP_GB=1000000 run nodisk many "${FIELDS[@]}" "${P3[@]}" --particle-store "${STORE}"
check_rc "$([ "${RC}" != 0 ] && has "${OUT}_nodisk.log" "the particle store needs a folder with at least" && echo 0 || echo 1)" "a disk that does not: refused"

echo ""
echo "(D) other splits and outputs"
both() {   # both <name> <snapshot> <what> <arguments ...>
    local name="$1" s="$2" what="$3"; shift 3
    run "${name}-m" "$s" "$@" --particle-store off
    run "${name}-s" "$s" "$@" --particle-store "${STORE}"
    said "${name}-s" "stays on disk, in '" "${what}: the store was used"
    bytes "${name}-m" "${name}-s" "${what}: the same outputs"
}
both flat one "1 x 4 x 2 partitions" "${FIELDS[@]}" --partition 1 4 2
both wide many "padding wider than a partition" "${FIELDS[@]}" --partition 5 2 5 --ps-lagrangian-padding 8
both fields one "gradient, dispersion, caustics, the unaveraged fields" --partition 2 2 2 --ps-caustics \
     --field density velocity density_a velocity_a gradient_a dispersion_a divergence_a
both streams many "cell streams" "${FIELDS[@]}" --partition 2 2 2 --ps-cell-streams 3
both points one "sample points" "${FIELDS[@]}" --partition 2 2 2 --sample-points "${OUT}_points.bin" --pts-vel-grad
both noid noid "cell streams, the IDs all 0" "${FIELDS[@]}" --partition 2 2 2 --ps-cell-streams 3
LAMINA_SCRATCH_MIN_GB=0.00001 both scratch one "grids under '--scratch-dir'" "${FIELDS[@]}" --partition 2 2 2 --scratch-dir "${STORE}"
bytes one-memory scratch-s "... those of the grids in memory"
LAMINA_MASS_AUDIT=1 run audit-m many "${FIELDS[@]}" --partition 2 2 2 --particle-store off --max-concurrent 1
LAMINA_MASS_AUDIT=1 run audit-s many "${FIELDS[@]}" --partition 2 2 2 --particle-store "${STORE}" --max-concurrent 1
audit() { grep 'PS mass audit: run' "${OUT}_audit-$1.log" || true; }
check_rc "$([ -n "$(audit m)" ] && [ "$(audit m)" = "$(audit s)" ] && echo 0 || echo 1)" "the mass audit's run line is the same"

echo ""
echo "(E) killed and resumed"
written() { sed -n 's/.*of the \([0-9]*\) partitions to compute.*/\1/p' "${OUT}_$1.log" | head -n 1; }
resume() {   # resume <name> <first store> <second store> <what>
    LAMINA_PARTICLE_STORE_GB=0.0012 LAMINA_TEST_EXIT_AFTER_PARTITIONS=9 run "$1" many "${FIELDS[@]}" "${P3[@]}" --particle-store "$2"
    check_rc "$([ "${RC}" != 0 ] && [ -f "${OUT}_$1.runlog.checkpoint/checkpoint" ] && echo 0 || echo 1)" "$4: killed, with a checkpoint"
    LAMINA_PARTICLE_STORE_GB=0.0012 run "$1" many "${FIELDS[@]}" "${P3[@]}" --particle-store "$3" --resume
    check_rc "${RC}" "$4: resumed"
    bytes ref3 "$1" "$4: the outputs of an uninterrupted run"
}
if on_windows; then windows_skip "resume" "the test hook kills by a signal"; else
    resume kill-ss "${STORE}" "${STORE}" "store, store"
    check_rc "$([ -n "$(written kill-ss)" ] && [ "$(written kill-ss)" -lt 27 ] && echo 0 || echo 1)" "... only the partitions left are written ($(written kill-ss) of 27)"
    resume kill-sm "${STORE}" off "store, memory"
    resume kill-ms off "${STORE}" "memory, store"
fi

echo ""
echo "(F) with a tessellation cache"
CA=(--tessellation-cache "${CACHE}")
drop() {   # drop <numbers ...>: those of the cached tessellations, in the order of their names
    local n=0 f k
    for f in "${CACHE}"/*.tess; do n=$((n+1)); for k in "$@"; do if [ "$n" = "$k" ]; then rm -f "$f"; fi; done; done
}
run cache-s one "${FIELDS[@]}" --partition 2 2 2 "${CA[@]}" --particle-store "${STORE}"
bytes one-memory cache-s "a run that fills the cache"
check_rc "$([ "$(ls "${CACHE}"/globals_*.txt | wc -l | tr -d ' ')" = 1 ] && echo 0 || echo 1)" "it leaves the globals record"
cat "${CACHE}"/globals_*.txt > "${OUT}_globals.txt"
rm -f "${CACHE}"/globals_*.txt
run cache-all one "${FIELDS[@]}" --partition 2 2 2 "${CA[@]}" --particle-store "${STORE}"
silent cache-all "partitions to compute" "every partition cached: none is written"
bytes one-memory cache-all "... the same outputs"
drop 2 5 6
run cache-part one "${FIELDS[@]}" --partition 2 2 2 "${CA[@]}" --particle-store "${STORE}"
said cache-part "of the 3 partitions to compute" "three of eight not cached: those are written"
bytes one-memory cache-part "... the same outputs"
rm -f "${CACHE}"/globals_*.txt
run globals-m one "${FIELDS[@]}" --partition 2 2 2 "${CA[@]}" --particle-store off
check_rc "$(cat "${CACHE}"/globals_*.txt | cmp -s - "${OUT}_globals.txt" && echo 0 || echo 1)" "the globals record is the one of a run in memory"
WIN=(--grid-window 12.5 62.5 25 75 0 50 --partition 2 2 2)
run win-m one "${FIELDS[@]}" "${WIN[@]}" --particle-store off
drop 1 3 4
run win-s one "${FIELDS[@]}" "${WIN[@]}" "${CA[@]}" --particle-store "${STORE}"
said win-s "reading the particles after all" "a window run that started from the record needs particles"
said win-s "of the 3 partitions to compute" "... and takes them from the store"
bytes win-m win-s "... the same outputs"
# ... and by itself, where the list does not fit beside what was planned without it
rm -f "${CACHE}"/*.tess
run cache-again one "${FIELDS[@]}" --partition 2 2 2 "${CA[@]}" --particle-store off
drop 1 3 4
LAMINA_RAM_GB=1 LAMINA_MEM_BUDGET_GB=0.004 run win-auto one "${FIELDS[@]}" "${WIN[@]}" "${CA[@]}" --max-concurrent 1
said win-auto "reading the particles after all" "the same with '--particle-store auto' and a small budget"
said win-auto "of the 3 partitions to compute" "... takes the store"
bytes win-m win-auto "... the same outputs"
# ... the box given by hand in the snapshot's kpc: the late read starts from it as given, not from the one in Mpc
KPC=("${FIELDS[@]}" "${WIN[@]}" --box 0 100000 0 100000 0 100000)
run kwin-m kpc "${KPC[@]}" --particle-store off
drop 1 2 3 4 5 6 7 8
run kpc-fill kpc "${FIELDS[@]}" --partition 2 2 2 --box 0 100000 0 100000 0 100000 "${CA[@]}" --particle-store "${STORE}"
for how in "${STORE}" off; do
    drop 1 2 3 4
    run kwin-s kpc "${KPC[@]}" "${CA[@]}" --particle-store "${how}"
    said kwin-s "reading the particles after all" "the same with '--box' and a length unit ($([ "${how}" = off ] && echo memory || echo store))"
    bytes kwin-m kwin-s "... the same outputs"
done

echo ""
echo "(G) chosen by the memory budget"
small() {   # small <budget in GB> <run's arguments ...>: on a simulated 1 GB machine
    local gb="$1"; shift
    LAMINA_RAM_GB=1 LAMINA_AUTO_MINN=1000 LAMINA_MEM_BUDGET_GB="${gb}" run "$@"
}
small 0.0035 auto many "${FIELDS[@]}"
said auto "stays on disk, in '" "a budget the list does not fit: the store"
split="$(sed -n 's/.*partitions \[[^0-9]*\([0-9]*\)[^0-9]*,[^0-9]*\([0-9]*\)[^0-9]*,[^0-9]*\([0-9]*\)[^0-9]*\].*/\1 \2 \3/p' "${OUT}_auto.log" | head -n 1)"
small 0.0035 auto-off many "${FIELDS[@]}" --particle-store off
silent auto-off "particle store" "... not with '--particle-store off'"
# shellcheck disable=SC2086
run auto-ref many "${FIELDS[@]}" --partition ${split:-2 2 2} --particle-store off
bytes auto-ref auto "the same outputs as in memory in its split (${split:-?})"
small 0.9 roomy many "${FIELDS[@]}" --partition 2 2 2
silent roomy "particle store" "a budget that holds it: no store"
small 0.0035 report many "${FIELDS[@]}" --auto-tune-report
small 0.0035 report-off many "${FIELDS[@]}" --auto-tune-report --particle-store off
fixed() { sed -n 's/.*AUTO-TUNE-REPORT.*fixed_gb=\([0-9.]*\).*/\1/p' "${OUT}_$1.log"; }
check_rc "$([ -n "$(fixed report)" ] && [ -n "$(fixed report-off)" ] && echo 0 || echo 1)" "'--auto-tune-report' plans both (fixed: $(fixed report) GB with the store, $(fixed report-off) GB in memory)"
# a run that fits in memory is planned and run as with '--particle-store off', whatever the headers alone would say
plan() { sed -n 's/.*\(AUTO-TUNE-REPORT.*\)/\1/p' "${OUT}_$1.log" | head -n 1; }
# edge <arguments ...>: the smallest budget, in units of 0.00001 GB, at which that plan fits with the list in memory. It
# follows the build and the machine's cores, so the budgets below are parts of it: around <edge> <thousandths ...>, in GB
edge() {
    local lo=0 hi=90000 mid
    while [ $((hi-lo)) -gt 1 ]; do
        mid=$(((lo+hi)/2))
        small "$(printf '0.%05d' "${mid}")" edge many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report --particle-store off "$@"
        case "$(plan edge)" in *over_budget=0*) hi=${mid} ;; *) lo=${mid} ;; esac
    done
    echo "${hi}"
}
around() { local e="$1" t; shift; for t in "$@"; do printf '0.%05d ' $((e*t/1000)); done; }
at="$(edge)"
fit=0; other=0; over=0
for gb in $(around "${at}" 500 700 850 950 990 1000 1020 1050 1150 1300 1600 2500); do
    for w in "" "--grid-window 0 100 0 100 40 60 --tessellation-cache ${CACHE}"; do
        # shellcheck disable=SC2086
        small "$gb" fit-off many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report --particle-store off $w
        # shellcheck disable=SC2086
        small "$gb" fit-auto many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report $w
        case "$(plan fit-off)" in
            *over_budget=0*) fit=$((fit+1)); [ "$(plan fit-off)" = "$(plan fit-auto)" ] || { other=$((other+1)); echo "    ${gb} GB ${w}: $(plan fit-off) / $(plan fit-auto)"; } ;;
            *) over=$((over+1)) ;;
        esac
    done
done
check_rc "$([ "${fit}" -ge 3 ] && [ "${over}" -ge 3 ] && [ "${other}" = 0 ] && echo 0 || echo 1)" "a run that fits in memory keeps its plan (${fit} budgets that hold it, ${over} that do not)"
# ... one with sample points too, whose streams a sample of the particles cannot give
fit=0; other=0
for gb in $(around "$(edge --sample-points "${OUT}_points.bin")" 1000 1005 1010 1020 1030 1040); do
    for how in off auto; do
        LAMINA_PARTICLE_STORE_SAMPLE=500 small "$gb" "fit-${how}" many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report --sample-points "${OUT}_points.bin" --particle-store "${how}"
    done
    case "$(plan fit-off)" in
        *over_budget=0*) fit=$((fit+1)); [ "$(plan fit-off)" = "$(plan fit-auto)" ] || { other=$((other+1)); echo "    ${gb} GB: $(plan fit-off) / $(plan fit-auto)"; } ;;
    esac
done
check_rc "$([ "${fit}" -ge 3 ] && [ "${other}" = 0 ] && echo 0 || echo 1)" "... with sample points too (${fit} budgets that hold it)"
# ... and is not warned of where only the headers' plan is over and no disk has room
near=0; alarm=0
for gb in $(around "${at}" 1000 1010 1020 1050 1100 1200 1300); do
    small "$gb" near-room many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report
    LAMINA_PARTICLE_STORE_KEEP_GB=1000000 small "$gb" near-none many "${FIELDS[@]}" --max-concurrent 1 --auto-tune-report
    has "${OUT}_near-room.log" "not needed, the particles are read into memory" || continue
    near=$((near+1)); ! has "${OUT}_near-none.log" "expect swapping" || alarm=$((alarm+1))
done
check_rc "$([ "${near}" -ge 1 ] && [ "${alarm}" = 0 ] && echo 0 || echo 1)" "... with no word of a disk without room (${near} budgets that only the headers' plan passes)"
# a list of a few percent of the budget: on disk where that alone makes the run fit
small=0; missed=0
for gb in $(around "$(edge --grid 96)" 995 990 985 980 970 960 950); do
    for how in off auto "${STORE}"; do
        small "$gb" "few-$(basename "${how}")" many "${FIELDS[@]}" --grid 96 --max-concurrent 1 --auto-tune-report --particle-store "${how}"
    done
    case "$(plan few-off) $(plan "few-$(basename "${STORE}")")" in
        *over_budget=1*over_budget=0*) small=$((small+1)); case "$(plan few-auto)" in *over_budget=0*) ;; *) missed=$((missed+1)); echo "    ${gb} GB: $(plan few-auto)" ;; esac ;;
    esac
done
check_rc "$([ "${small}" -ge 1 ] && [ "${missed}" = 0 ] && echo 0 || echo 1)" "a small list goes to the disk where the run fits without it (${small} budgets)"
# ... and the report is the run's own plan
small 0.0035 report-run many "${FIELDS[@]}" --auto-tune-report
rsplit="$(plan report-run | sed -n 's/.*partition=\([0-9]*\) .*/\1/p')"
check_rc "$([ -n "${rsplit}" ] && [ "${split}" = "${rsplit} ${rsplit} ${rsplit}" ] && echo 0 || echo 1)" "'--auto-tune-report' names the split the run takes (${rsplit})"
# a split whose partitions the disk does not hold
run coarse-m many "${FIELDS[@]}" --partition 2 1 1 --particle-store off
for gb in 0.0006 0.0009 0.0012; do
    LAMINA_PARTICLE_STORE_GB="${gb}" small 0.0035 coarse many "${FIELDS[@]}" --partition 2 1 1
    bytes coarse-m coarse "two partitions, ${gb} GB of disk: runs, the same outputs"
done
LAMINA_PARTICLE_STORE_KEEP_GB=1000000 small 0.0035 full many "${FIELDS[@]}" --partition 2 2 2
said full "are read into memory after all" "no room on any disk: a warning, and the list in memory"
bytes many-memory full "... the same outputs"
check_rc "$([ "$(grep -c "are read into memory after all" "${OUT}_full.log")" = 1 ] && echo 0 || echo 1)" "... warned of once"
# ... nor under a LAMINA_PARTICLE_STORE_GB that does not hold an eighth of the particles, or not one partition's: the
# warning names the setting, but the folder where that has no room either
for gb in 0.00012 0.0002; do
    LAMINA_PARTICLE_STORE_GB="${gb}" small 0.0035 capped many "${FIELDS[@]}" --partition 2 2 2
    said capped "LAMINA_PARTICLE_STORE_GB allows the particle store ${gb} GB at a time" "a setting of ${gb} GB: a warning that names it, and the list in memory"
    bytes many-memory capped "... the same outputs"
done
LAMINA_PARTICLE_STORE_GB=0.00012 LAMINA_PARTICLE_STORE_KEEP_GB=1000000 small 0.0035 capped many "${FIELDS[@]}" --partition 2 2 2
said capped "the particle store needs a folder with at least" "no room on any disk either: the warning names that"
# a run resumed with less memory: planned in the checkpoint's split
if on_windows; then windows_skip "resume" "the test hook kills by a signal"; else
    # (one thread and one partition at a time: 2 x 2 x 2 on every machine)
    OMP_NUM_THREADS=1 LAMINA_TEST_EXIT_AFTER_PARTITIONS=3 small 0.012 again many "${FIELDS[@]}" --max-concurrent 1
    stored=$(has "${OUT}_again.log" "stays on disk" && echo 1 || echo 0)
    check_rc "$([ "${RC}" != 0 ] && echo "${stored}" || echo 1)" "a run that fits in memory, killed"
    OMP_NUM_THREADS=1 small 0.006 again many "${FIELDS[@]}" --max-concurrent 1 --resume
    said again "stays on disk, in '" "... resumed on a budget that does not hold its split and the list: the store"
fi

echo ""
echo "(H) where it does not apply"
run single-m one "${FIELDS[@]}" --partition 1 1 1 --particle-store off
run single one "${FIELDS[@]}" --partition 1 1 1 --particle-store "${STORE}"
said single "particle store: not used" "one triangulation: read into memory, and said"
bytes single-m single "... the same outputs"
run alone one "${FIELDS[@]}" --particle-store "${STORE}"
said alone "particle store: not used" "... the same when the tuner chooses one"
run interlace one --field density_a --partition 2 2 2 --interlace --particle-store "${STORE}"
said interlace "particle store: not used" "'--interlace'"
run nowhere one "${FIELDS[@]}" --particle-store "${STORE}/none"
check_rc "$([ "${RC}" != 0 ] && has "${OUT}_nowhere.log" "nor an existing directory" && echo 0 || echo 1)" "a folder that does not exist: refused"

[ "${KEEP:-0}" = 1 ] || tidy
rmdir "${STORE}" "${CACHE}" 2> /dev/null || true
echo ""
if [ "${fails}" -eq 0 ]; then
    echo "ps_particle_store_check: ALL PASS"
    exit 0
fi
echo "ps_particle_store_check: ${fails} FAILURE(S)"
exit 1
