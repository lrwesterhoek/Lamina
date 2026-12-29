# Sourced by the job scripts of a DMO run: next_job SCRIPT FOLDER [lamina dmo options], called when 'lamina dmo' stopped
# at the time limit (exit 75), submits the job that goes on with the run after this one: the same partition, account,
# nodes, tasks, CPUs, memory and time. LAMINA_DMO_MAX_JOBS (default 10) ends the chain.
next_job() {
    # (LAMINA_TWIN_JOB and LAMINA_TWIN_MAX_JOBS: their names before 2027)
    local n="${LAMINA_DMO_JOB:-${LAMINA_TWIN_JOB:-1}}" job="$SLURM_JOB_ID" limit next opts
    if [ "$n" -ge "${LAMINA_DMO_MAX_JOBS:-${LAMINA_TWIN_MAX_JOBS:-10}}" ]; then
        echo "lamina dmo: stopped at the time limit after $n jobs (LAMINA_DMO_MAX_JOBS): sbatch this script again to go on"
        return 0
    fi
    opts=(--dependency="afterany:$job" --nodes="${SLURM_JOB_NUM_NODES:-1}" --ntasks="${SLURM_NTASKS:-1}")
    [ -n "${SLURM_CPUS_PER_TASK:-}" ] && opts+=(--cpus-per-task="$SLURM_CPUS_PER_TASK")
    [ -n "${SLURM_JOB_PARTITION:-}" ] && opts+=(--partition="$SLURM_JOB_PARTITION")
    [ -n "${SLURM_JOB_ACCOUNT:-}" ] && opts+=(--account="$SLURM_JOB_ACCOUNT")
    [ -n "${SLURM_MEM_PER_NODE:-}" ] && opts+=(--mem="${SLURM_MEM_PER_NODE}M")
    limit="$(squeue -h -j "$job" -o %l 2>/dev/null)"
    [ -n "$limit" ] && [ "$limit" != UNLIMITED ] && opts+=(--time="$limit")
    # (a clean environment for sbatch: this job's SLURM_* values would leak into the next one)
    if next="$(env $(compgen -e | grep -E '^(SLURM|SBATCH)_' | sed 's/^/-u /') LAMINA_DMO_JOB=$((n + 1)) \
               sbatch --parsable "${opts[@]}" "$@")"; then
        echo "lamina dmo: job $((n + 1)) ($next) continues the run after this one"
    else
        echo "lamina dmo: could not submit the next job: sbatch this script again with the same arguments to go on"
    fi
}
