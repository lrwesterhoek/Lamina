# Shared settings of download_snapshots.sh (sourced): the data root, the simulation, the option loop and the snapshot
# list. Every value can be overridden by environment (LAMINA_DATA_ROOT=/path LAMINA_SIM=TNG50-3-Dark ...) or by flag
# (-s, -d; long forms --sim, --sim-dir). The data root and the simulation have NO default: a run sets LAMINA_DATA_ROOT
# (require_data_root; -d stands in for it) and names the simulation with -s or LAMINA_SIM (require_simulation).
# The batch drivers (run_ps_dtfe.sh, run_dtfe.sh, run_ps_pipeline.sh) hand their arguments to 'lamina run'
# (src/analysis/tools/tool_run.cc), which reads the same variables; so do dtfelib.cli and the Qt app.
# Functions only, besides the two settings: nothing here runs or exits when the file is sourced. Everything holds
# under 'set -u' and runs on bash 3.2 (no associative arrays, no mapfile).

source "$(dirname "${BASH_SOURCE[0]}")/legacy_env.sh"   # DTFE_* settings from before the rename, as LAMINA_*

# Root of the simulation data, the folder that holds the simulations. Two layouts are recognised (see sim_dir):
#   per family  $DATA_ROOT/<family>/<sim>/snapdir_NNN/   e.g. TNG100/TNG100-3-Dark
#   flat        $DATA_ROOT/<sim>/snapdir_NNN/            e.g. TNG100-3-Dark
# A root that does not exist (a data disk not mounted) stops lamina run rather than letting it write elsewhere.
DATA_ROOT="${LAMINA_DATA_ROOT:-}"

# The directory of simulation $1 under DATA_ROOT: an existing <sim> or <family>/<sim> directory wins; else the
# family folder when that exists, else flat. Also dtfelib.cli.sim_dir and lamina run's sim_dir: keep them in step.
sim_dir() {
    local sim="$1" fam="${1%%-*}"
    if [ -d "${DATA_ROOT}/${sim}" ]; then
        echo "${DATA_ROOT}/${sim}"
    elif [ "${fam}" != "${sim}" ] && [ -d "${DATA_ROOT}/${fam}" ]; then
        echo "${DATA_ROOT}/${fam}/${sim}"
    else
        echo "${DATA_ROOT}/${sim}"
    fi
}

# Simulation to process; snapshots live in $(sim_dir $SIMULATION)/snapdir_NNN/. No default: -s or LAMINA_SIM.
SIMULATION="${LAMINA_SIM:-}"

# Stops a script that was not told where the simulations are (after its option parsing, so --help still works).
require_data_root() {
    [ -n "${DATA_ROOT}" ] && return 0
    echo "Error: no data folder: set LAMINA_DATA_ROOT to the folder that holds the simulations (e.g. LAMINA_DATA_ROOT=~/IllustrisTNG)." >&2
    exit 2
}

# Stops a script that was not told which simulation to process (after its option parsing, so --help still works).
require_simulation() {
    [ -n "${SIMULATION}" ] && return 0
    echo "Error: no simulation given: pass -s SIMULATION (or set LAMINA_SIM), e.g. -s TNG100-3-Dark." >&2
    exit 2
}

# The snapshot numbers by default; positional arguments override this list (snapshot_args).
SNAPSHOTS=(99)

# Subdirectory prefix of the snapshot chunks inside the simulation directory.
INPUT_SUBDIR="snapdir"

# driver_options <own option letters> <handler> "$@": download_snapshots.sh's option loop (lamina run's has the same
# shared options). The shared options -d, -s and -h are handled here; an unknown option, or one missing its value,
# prints the usage and exits 1. Each own letter goes to '<handler> <letter>' with its value in OPTARG. Then the data
# root (unless -d) and the simulation are required. The caller drops the options: shift $((OPTIND - 1)).
# The long forms (driver_long_options) are read as their letters.
driver_options() {
    local own="$1" handler="$2" opt
    shift 2
    driver_long_options "d:s:${own}h" "$@"
    set -- ${_drv_args[@]+"${_drv_args[@]}"}
    OPTIND=1
    while getopts "d:s:${own}h" opt; do
        case "${opt}" in
            d) DATA_DIR="${OPTARG}" ;;
            s) SIMULATION="${OPTARG}" ;;
            h) usage; exit 0 ;;
            "?") usage; exit 1 ;;
            *) "${handler}" "${opt}" ;;
        esac
    done
    [ -n "${DATA_DIR:-}" ] || require_data_root   # -d names the simulation's folder itself
    require_simulation
}

# driver_long_options <getopts spec> "$@": _drv_args = the arguments with each long option spelled as its letter,
# token for token (so the caller's 'shift $((OPTIND - 1))' stays right):
#   --sim S -> -s S, --sim-dir D -> -d D, --help -> -h, --groupcats -> -c, --trees -> -t, --ics -> -i,
#   --tng-fields -> -f, --api-key K -> -k K. Only up to the first non-option argument; a letter's value is never
# translated. An unknown long option, or one whose letter the spec lacks, exits 1.
driver_long_options() {
    local spec="$1" t name val letter i c want=0 stop=0
    shift
    _drv_args=()
    for t in "$@"; do
        if [ "${stop}" = "1" ] || [ "${want}" = "1" ]; then _drv_args+=("${t}"); want=0; continue; fi
        case "${t}" in
            --)  _drv_args+=("${t}"); stop=1 ;;
            --*)
                name="${t%%=*}"; val=""
                case "${t}" in *=*) val="${t#*=}" ;; esac
                case "${name}" in
                    --sim) letter=s ;; --sim-dir) letter=d ;; --help) letter=h ;;
                    --groupcats) letter=c ;; --trees) letter=t ;; --ics) letter=i ;; --tng-fields) letter=f ;; --api-key) letter=k ;;
                    *) letter="" ;;
                esac
                case "${spec}" in *"${letter}"*) ;; *) letter="" ;; esac
                if [ -z "${letter}" ]; then
                    echo "Error: unknown option '${name}'." >&2; usage; exit 1
                fi
                case "${spec}" in
                    *"${letter}:"*)
                        if [ "${t}" = "${name}" ]; then _drv_args+=("-${letter}"); want=1
                        elif [ -n "${val}" ]; then _drv_args+=("-${letter}${val}")
                        else echo "Error: option '${name}' needs a value." >&2; usage; exit 1
                        fi ;;
                    *)
                        if [ "${t}" != "${name}" ]; then
                            echo "Error: option '${name}' takes no value." >&2; usage; exit 1
                        fi
                        _drv_args+=("-${letter}") ;;
                esac ;;
            -?*)
                _drv_args+=("${t}")
                for (( i = 1; i < ${#t}; i++ )); do       # a letter that takes a value ends the cluster
                    c="${t:i:1}"
                    case "${spec}" in *"${c}:"*) [ "${i}" = "$(( ${#t} - 1 ))" ] && want=1; break ;; esac
                done ;;
            *)   _drv_args+=("${t}"); stop=1 ;;
        esac
    done
}

# snapshot_args [snapshot ...]: positional arguments, when there are any, replace SNAPSHOTS; every entry is read as a
# decimal number (bash's printf reads a leading zero as OCTAL, so '010' would become 008). A non-number exits 2.
snapshot_args() {
    local _k _s
    if [ "$#" -gt 0 ]; then
        SNAPSHOTS=("$@")
    fi
    for _k in "${!SNAPSHOTS[@]}"; do
        _s="${SNAPSHOTS[$_k]}"
        if ! [[ "${_s}" =~ ^[0-9]+$ ]]; then
            echo "Error: snapshot '${_s}' is not a number." >&2
            exit 2
        fi
        SNAPSHOTS[$_k]=$((10#${_s}))
    done
}
