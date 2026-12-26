#!/usr/bin/env bash
#
# Download TNG data products for a set of snapshots (redshifts).
#
# Modes:
#   snapshots (default) : raw particle snapshot chunks -> <DATA_DIR>/snapdir_NNN/
#   group catalogs (-c, --groupcats) : FoF/Subfind fof_subhalo_tab chunks -> <DATA_DIR>/groups_NNN/
#                         (needed by the merger-tree tracker for subhalo selection and
#                          particle-based shape/orientation; trees themselves are separate)
#   merger trees   (-t, --trees) : SubLink tree_extended chunks (whole simulation)
#   initial conds  (-i, --ics) : ics.hdf5 -> <DATA_DIR>/ (single file, whole simulation). The TNG
#                         API only serves ICs under the BARYONIC run's name, so for a
#                         '-Dark' simulation the '-Dark' suffix is stripped for the API call
#                         (same ICs). Feed the file to './lamina ics' to produce
#                         the h-free combined_ics.hdf5 that run_ps_dtfe.sh expects.
#   TNG's own fields (-f, --tng-fields) : of the snapshots named, only the columns that './lamina tng-fields' reads,
#                         as chunks -> <DATA_DIR>/snapdir_NNN/columns/
#
# Usage:
#   ./download_snapshots.sh [-k API_KEY] [-c|-t|-i|-f] [-d SIM_DIR] [-s SIMULATION] [snapshot ...]
# Long forms: --api-key, --groupcats, --trees, --ics, --tng-fields, --sim-dir, --sim (the names 'lamina merge' and the
# drivers use).
# LAMINA_DATA_ROOT, the folder that holds the simulations, is required unless -d names the simulation's folder, and so
# is the simulation (-s or LAMINA_SIM); the files land in the simulation's folder under it (config.sh sim_dir) or in -d.
#
# Examples:
#   ./download_snapshots.sh -c -s TNG50-3-Dark            # groupcats for the default ladder
#   ./download_snapshots.sh --groupcats --sim TNG300-3-Dark 99 50   # groupcats, snapshots 99+50 only
#   ./download_snapshots.sh -k 0123456789abcdef 1 2 3     # raw snapshots
#   ./download_snapshots.sh -i -s TNG100-3-Dark           # ICs (served as TNG100-3)
#   ./download_snapshots.sh -f -s TNG100-3 99             # the gas, the potential and the dispersion of snapshot 99
#
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# ---- Defaults (override with flags / positional args) ---------------------
# API key resolution: -k flag > TNG_API_KEY env > ~/.tng_api_key file (outside the repository, so it is never
# committed): echo "<your-key>" > ~/.tng_api_key && chmod 600 ~/.tng_api_key
API_KEY="${TNG_API_KEY:-}"
if [ -z "${API_KEY}" ] && [ -r "${HOME}/.tng_api_key" ]; then
    API_KEY="$(head -n1 "${HOME}/.tng_api_key" | tr -d '[:space:]')"
fi
DATA_DIR=""                       # default: sim_dir <SIMULATION> (config.sh)
MODE="snapshot"                   # 'snapshot', 'groupcat' (-c), 'tree' (-t), 'ics' (-i) or 'column' (-f)

# Snapshot numbers (each corresponds to a redshift) to download; overrides the
# short default list from config.sh with the full redshift ladder.
SNAPSHOTS=(1 2 3 4 5 8 13 17 21 25 33 40 50 67 72 78 84 91 99)

# The key travels in a header: https only. wget reads that header from a file only this user can read, not from its
# arguments, which every program on the machine can list (ps). --config replaces the user's own wgetrc: copied first.
WGET_CONFIG=""
trap '[ -n "${WGET_CONFIG}" ] && rm -f "${WGET_CONFIG}"' EXIT
write_wget_config() {       # -> 1 when the file could not be written
    WGET_CONFIG="$(mktemp "${TMPDIR:-/tmp}/lamina-wget.XXXXXX")" || return 1      # mktemp: mode 600
    {
        cat "${WGETRC:-${HOME}/.wgetrc}" 2>/dev/null && echo ""
        printf 'header = API-Key: %s\n' "${API_KEY}"
    } > "${WGET_CONFIG}"
}

# Every failed fetch is counted and the exit status says so.
errors=0
finish() {
    echo ""
    if [ "${errors}" -gt 0 ]; then
        echo "Download finished with ${errors} error(s): see 'Error downloading' above. Run again to fetch what is missing."
        exit 1
    fi
    echo "Download complete!"
    exit 0
}

# A chunk left half-written by a stopped download is skipped by wget -nc for ever, and a merge of it would miss
# particles: before fetching, drop the files of this product that HDF5 calls truncated or signature-less, or that
# are < 4 KB (the SAME two rules as 'lamina merge' (tool_merge.cc is_incomplete) -- keep them in step), only when nothing wrote
# them in the last minute. A chunk kept although it does not open is an ERROR of this run.
# Needs a python with h5py (PYTHON, as the merge step; else the check is skipped with a note).
prune_incomplete() {        # <dir> <glob>  -> 0, or 1 when a chunk that does not open is still there
    local dir="$1" pat="$2" py="${PYTHON:-python3}"
    [ -d "${dir}" ] || return 0
    if ! "${py}" -c "import h5py" >/dev/null 2>&1; then
        echo "  note: ${py} has no h5py; existing chunks are not checked for completeness"
        return 0
    fi
    HDF5_USE_FILE_LOCKING=FALSE "${py}" - "${dir}" "${pat}" <<'PYEOF'
import sys, time
from pathlib import Path
import h5py
d, pat = Path(sys.argv[1]), sys.argv[2]
kept = False
for p in sorted(d.glob(pat)):
    try:
        with h5py.File(p, "r"):
            pass
        continue
    except OSError as e:
        why = str(e).splitlines()[0]
    try:
        small = p.stat().st_size < 4096
        incomplete = small or any(k in why for k in ("truncated file", "file signature not found", "bad byte number"))
        if not incomplete:
            print(f"  note: {p.name} could not be opened ({why[:90]}); kept -- delete it (or fix its permissions) by hand")
            kept = True
            continue
        if time.time() - p.stat().st_mtime < 60:
            print(f"  note: {p.name} is incomplete but was written less than a minute ago (another download?); kept")
            kept = True
            continue
        p.unlink()
    except OSError as e2:
        print(f"  note: could not remove {p.name} ({e2}); kept")
        kept = True
        continue
    print(f"  Removed incomplete chunk {p.name} (not a readable HDF5 file): it will be downloaded again")
sys.exit(1 if kept else 0)
PYEOF
}

# The chunks this run has just fetched (<dir>'s *.hdf5 not among the names <before>) that were cut off, by the rules of
# prune_incomplete: removed, so that wget -nc fetches them again. One that still grows is another download's.
cut_off() {                 # <dir> <names before>  -> 0 when there was one
    local py="${PYTHON:-python3}"
    "${py}" -c "import h5py" >/dev/null 2>&1 || return 1
    BEFORE="$2" HDF5_USE_FILE_LOCKING=FALSE "${py}" - "$1" <<'PYEOF'
import os, sys, time
from pathlib import Path
import h5py
before, cut = set(os.environ["BEFORE"].splitlines()), {}
for p in sorted(Path(sys.argv[1]).glob("*.hdf5")):
    if p.name in before:
        continue
    try:
        with h5py.File(p, "r"):
            pass
    except OSError as e:
        why, size = str(e), p.stat().st_size if p.exists() else -1
        if size >= 0 and (size < 4096 or any(k in why for k in ("truncated file", "file signature not found", "bad byte number"))):
            cut[p] = size
if cut:
    time.sleep(3)
for p, size in cut.items():
    if p.exists() and p.stat().st_size == size:
        p.unlink()
        print(f"  {p.name} was cut off: removed")
sys.exit(0 if cut else 1)
PYEOF
}
names_in() {                # <dir>: its *.hdf5, a line each
    local f
    for f in "$1"/*.hdf5; do [ -e "$f" ] && printf '%s\n' "${f##*/}"; done
    return 0
}

# After prune_incomplete: a chunk that does not open is still there -> this run cannot complete the product
kept_error() {              # <what>
    echo "  Error downloading $1: an unreadable chunk is still in place (see the note above); wget -nc skips it. Run again in a minute, or remove it."
    errors=$((errors + 1))
}

# A fetch that exits 0 but left no chunk (the listing named no .hdf5 file)
fetched_none() {            # <dir> <glob>
    local f
    for f in "$1"/$2; do [ -e "$f" ] && return 1; done
    return 0
}

# TNG's full snapshots: the mini ones between them lack the potential, the dispersion and the magnetic field
# (src/analysis/tng_columns.cc tng_full_snapshot has the same list)
FULL_SNAPSHOTS="2 3 4 6 8 11 13 17 21 25 33 40 50 59 67 72 78 84 91 99"

# The columns 'lamina tng-fields' reads that this snapshot has, as the server's cutout query. Always the same for one kind
# of run and snapshot: a chunk's name does not say which columns it holds, and wget -nc keeps what is there. The server
# refuses a chunk for a column it does not have.
column_query() {            # <simulation> <snapshot>  -> '' when it has none
    local gas="gas=Coordinates,Masses,Density,InternalEnergy,ElectronAbundance,StarFormationRate,GFM_Metallicity" dm=""
    case " ${FULL_SNAPSHOTS} " in
        *" $2 "*) gas="${gas},MagneticField"; dm="dm=Potential,SubfindVelDisp" ;;
    esac
    case "$1" in
        *-Dark) printf '%s\n' "${dm}" ;;
        *)      printf '%s\n' "${gas}${dm:+&${dm}}" ;;
    esac
}

# Fetch every chunk a product's listing names. The listing links its chunks over plain http://, which a recursive
# '--https-only' crawl skips: read the JSON listing, upgrade each link to https (the key header never travels over
# plain http) and fetch exactly those links. With a column query, only those columns of each chunk.
fetch_listing() {           # <listing URL, no query> <dest dir> [column query]  -> 1 when the listing or a chunk failed
    local listing urls url name
    listing="$(wget --config="${WGET_CONFIG}" -q -O - --https-only "$1?format=json")" || return 1
    urls="$(printf '%s\n' "${listing}" | grep -o '"https\{0,1\}://[^"]*\.hdf5"' | tr -d '"' | sed 's|^http://|https://|')"
    [ -n "${urls}" ] || return 0            # nothing listed: fetched_none names it
    if [ -n "${3:-}" ]; then
        # (wget -nc asks the server before it knows the name: the columns of a chunk that is here would be cut out again)
        urls="$(printf '%s\n' "${urls}" | while IFS= read -r url; do
            name="${url##*/snapshot-}"      # 99.0.hdf5, served as snap_099.0.hdf5
            [ -e "$2/$(printf 'snap_%03d' "${name%%.*}").${name#*.}" ] || printf '%s?%s\n' "${url}" "$3"
        done)"
        [ -n "${urls}" ] || { echo "  every chunk is there already"; return 0; }
    fi
    # the data host sometimes answers a chunk with a 403: try the list up to three times; -nc skips chunks already here.
    # A chunk whose transfer broke off keeps what came: it goes, or -nc would take it for whole.
    local try before rc
    before="$(names_in "$2")"
    for try in 1 2 3; do
        rc=0
        printf '%s\n' "${urls}" | wget --config="${WGET_CONFIG}" -nc -nv --https-only --content-disposition \
            -P "$2" -i - || rc=1
        cut_off "$2" "${before}" && rc=1
        [ "${rc}" -eq 0 ] && return 0
        [ "${try}" -lt 3 ] && echo "  a chunk failed; trying the listing again (attempt $((try + 1)) of 3)"
    done
    return 1
}

usage() {
    echo "Usage: $0 [-k|--api-key KEY] [-c|--groupcats | -t|--trees | -i|--ics | -f|--tng-fields] [-d|--sim-dir SIM_DIR] [-s|--sim SIMULATION] [snapshot ...]"
    echo "  -c, --groupcats  download FoF/Subfind group catalogs instead of raw snapshots"
    echo "  -t, --trees      download the SubLink merger trees (whole simulation; snapshot list ignored)"
    echo "  -i, --ics        download the initial conditions ics.hdf5 (whole simulation; snapshot list"
    echo "      ignored; '-Dark' is stripped for the API call -- ICs are served under the"
    echo "      baryonic run's name only)"
    echo "  -f, --tng-fields download only the columns that './lamina tng-fields' reads, of the snapshots named: the gas,"
    echo "      and TNG's potential and velocity dispersion (a '-Dark' run's merged full snapshots hold these already)"
    echo "  API key: ~/.tng_api_key file (recommended), TNG_API_KEY env, or -k/--api-key (other programs on this"
    echo "      computer can see it there during the download)."
}

# ---- Parse arguments ------------------------------------------------------
own_option() {   # <letter>: this script's own options; -d, -s, -h and the data checks are config.sh driver_options'
    case "$1" in
        k) API_KEY="${OPTARG}" ;;
        c) MODE="groupcat" ;;
        t) MODE="tree" ;;
        i) MODE="ics" ;;
        f) MODE="column" ;;
    esac
}
driver_options "k:ctif" own_option "$@"   # then the data root (unless -d) and the simulation are required
shift $((OPTIND - 1))

if [ "${MODE}" = "column" ] && [ "$#" -eq 0 ]; then
    echo "Error: --tng-fields has no default snapshots (the gas columns are large): name them, e.g. --tng-fields 99." >&2
    exit 2
fi
snapshot_args "$@"              # positional arguments override the default snapshot list (config.sh)

if [ -z "${API_KEY}" ]; then
    echo "Error: an API key is required (-k, TNG_API_KEY, or ~/.tng_api_key)." >&2
    usage
    exit 1
fi
write_wget_config || { echo "Error: could not write wget's settings file in ${TMPDIR:-/tmp}." >&2; exit 1; }
[ -z "${DATA_DIR}" ] && DATA_DIR="$(sim_dir "${SIMULATION}")"

echo "Downloading TNG ${MODE} files..."
echo "Simulation:     ${SIMULATION}"
echo "Data folder:    ${DATA_DIR}"
[ "${MODE}" != "tree" ] && [ "${MODE}" != "ics" ] && echo "Snapshots:      ${SNAPSHOTS[*]}"
echo ""

# Initial conditions: one whole-simulation ics.hdf5, direct file endpoint (no chunk listing).
# The API serves ICs only under the baryonic run's name, so strip a '-Dark' suffix.
if [ "${MODE}" = "ics" ]; then
    # already converted? the raw ics.hdf5 is usually deleted after 'lamina ics'
    if [ -f "${DATA_DIR}/combined_ics.hdf5" ]; then
        echo "Skipping ICs: ${DATA_DIR}/combined_ics.hdf5 already exists (delete it to re-download)."
        echo ""
        echo "Download complete!"
        exit 0
    fi
    ICS_SIM="${SIMULATION%-Dark}"
    [ "${ICS_SIM}" != "${SIMULATION}" ] && echo "ICs are served under '${ICS_SIM}' (shared with the -Dark run)."
    echo "Downloading ics.hdf5 -> ${DATA_DIR} ..."
    mkdir -p "${DATA_DIR}"
    prune_incomplete "${DATA_DIR}" "ics.hdf5" || kept_error "ics.hdf5"
    if wget --config="${WGET_CONFIG}" -nc -nv --https-only --content-disposition \
            -P "${DATA_DIR}" \
            "https://www.tng-project.org/api/${ICS_SIM}/files/ics.hdf5"; then
        echo "  ics.hdf5 downloaded successfully"
        echo "  next: ./lamina ics '${DATA_DIR}/ics.hdf5' '${DATA_DIR}/combined_ics.hdf5'"
    else
        echo "  Error downloading ics.hdf5"
        errors=$((errors + 1))
    fi
    finish
fi

# SubLink merger trees are whole-simulation files (tree_extended.X.hdf5), not per-snapshot.
if [ "${MODE}" = "tree" ]; then
    dest_dir="${DATA_DIR}/Merger Trees"       # where dtfelib.trees.TreeSet looks
    # already merged? 'lamina merge --trees' replaces the chunks
    if [ -f "${dest_dir}/combined_tree_extended.hdf5" ]; then
        echo "Skipping trees: ${dest_dir}/combined_tree_extended.hdf5 already exists (delete it to re-download)."
        echo ""
        echo "Download complete!"
        exit 0
    fi
    echo "Downloading sublink trees -> ${dest_dir} ..."
    mkdir -p "${dest_dir}"
    prune_incomplete "${dest_dir}" "tree_extended.*.hdf5" || kept_error "sublink trees"
    if fetch_listing "https://www.tng-project.org/api/${SIMULATION}/files/sublink/" "${dest_dir}"; then
        if fetched_none "${dest_dir}" "tree_extended.*.hdf5"; then
            echo "  Error downloading sublink trees: no chunk was fetched (the listing named no .hdf5 file)"
            errors=$((errors + 1))
        else
            echo "  sublink trees downloaded successfully"
        fi
    else
        echo "  Error downloading sublink trees"
        errors=$((errors + 1))
    fi
    finish
fi

for i in "${SNAPSHOTS[@]}"; do
    # Format snapshot number with leading zeros (e.g. 1 -> 001)
    n_str=$(printf "%03d" "$i")
    query=""
    if [ "${MODE}" = "groupcat" ]; then
        dest_dir="${DATA_DIR}/groups_${n_str}"      # fof_subhalo_tab_NNN.X.hdf5 chunks
        endpoint="groupcat-${i}"
        # already merged? 'lamina merge --groupcats' replaces the chunks
        if [ -f "${dest_dir}/combined_fof_subhalo_tab_${n_str}.hdf5" ]; then
            echo "Skipping ${endpoint}: ${dest_dir}/combined_fof_subhalo_tab_${n_str}.hdf5 already exists (delete it to re-download)."
            echo ""
            continue
        fi
    elif [ "${MODE}" = "column" ]; then
        dest_dir="${DATA_DIR}/${INPUT_SUBDIR}_${n_str}/columns"      # apart: 'lamina merge' takes the folder above for whole chunks
        endpoint="snapshot-${i}"
        query="$(column_query "${SIMULATION}" "$i")"
        if [ -z "${query}" ]; then
            echo "Skipping ${endpoint}: a mini snapshot of a '-Dark' run has none of TNG's own fields."
            echo ""
            continue
        fi
    else
        dest_dir="${DATA_DIR}/${INPUT_SUBDIR}_${n_str}"
        endpoint="snapshot-${i}"
        # already merged? the raw chunks are usually deleted after 'lamina merge',
        # so wget -nc has nothing to skip on and would re-download the whole snapshot
        if [ -f "${dest_dir}/combined_${n_str}.hdf5" ]; then
            echo "Skipping ${endpoint}: ${dest_dir}/combined_${n_str}.hdf5 already exists (delete it to re-download)."
            echo ""
            continue
        fi
    fi

    echo "Downloading ${endpoint} -> ${dest_dir} ..."
    mkdir -p "${dest_dir}"
    if [ "${MODE}" = "groupcat" ]; then
        chunk_glob="fof_subhalo_tab_${n_str}.*.hdf5"
    else
        chunk_glob="snap_${n_str}.*.hdf5"
    fi
    prune_incomplete "${dest_dir}" "${chunk_glob}" || kept_error "${endpoint}"

    if fetch_listing "https://www.tng-project.org/api/${SIMULATION}/files/${endpoint}/" "${dest_dir}" "${query}"; then
        if fetched_none "${dest_dir}" "${chunk_glob}"; then
            echo "  Error downloading ${endpoint}: no chunk was fetched (the listing named no .hdf5 file)"
            errors=$((errors + 1))
        else
            echo "  ${endpoint} downloaded successfully"
        fi
    else
        echo "  Error downloading ${endpoint}"
        errors=$((errors + 1))
    fi
    echo ""
done

finish
