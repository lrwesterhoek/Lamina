#!/usr/bin/env bash
# The programs' defaults: the options of the removed GPU deposit (taken with one line, no effect), the header's padding, the
# checkpoint key's lines, the '_a' average, PS-DTFE's fields without '_a' and where it takes '--mean-density'. Other
# defaults: tests/run_mode_check.sh, ps_2d_check.sh.
# Usage: tests/defaults_check.sh [--no-build]   (--no-build is accepted and ignored: the binaries are used as built)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT" || exit 1
source "${SCRIPT_DIR}/precision.sh"     # LAMINA_TEST_PRECISION=double: the double pair
precision_require "${PS_BIN}" "${DTFE_BIN}"
for b in "${PS_BIN}" "${DTFE_BIN}"; do [ -x "$b" ] || { echo "FAIL: $b is not built"; exit 1; }; done
PS="$(cd "$(dirname "${PS_BIN}")" && pwd)/$(basename "${PS_BIN}")"
STD="$(cd "$(dirname "${DTFE_BIN}")" && pwd)/$(basename "${DTFE_BIN}")"
TMP="${LAMINA_TEST_TMP}/defaults_check"
rm -rf "$TMP"; mkdir -p "$TMP"
TMP="$(cd "$TMP" && pwd -P)"
# what the cases set themselves: the thread count and the checkpoint switches (an export from a login shell would steer every run)
unset OMP_NUM_THREADS OMP_THREAD_LIMIT LAMINA_CHECKPOINT LAMINA_TEST_EXIT_AFTER_PARTITIONS
SNAP="$TMP/waves.hdf5"
"$PY" tests/generate_ps_test_data.py --out "$SNAP" --n 16 --box 100 --crossed-waves --seed 7 >/dev/null \
    || { echo "FAIL data gen"; exit 1; }
# check / check_result, has, same, key_of: tests/lib.sh

# go <out> <binary> <args...>: one run of '<binary> <snapshot> <out> <args...>', stdout and stderr in <out>.log, with the
# NAME=value list RUN_ENV in its environment.
RUN_ENV=()
go() {
    local out="$1" bin="$2"; shift 2
    { env ${RUN_ENV[@]+"${RUN_ENV[@]}"} "$bin" "$SNAP" "$out" "$@" > "$out.log" 2>&1; } 2>/dev/null
}
# pad_of <log>: the value of the header's 'number padding particles' line
pad_of()  { LC_ALL=C sed -n 's/^[[:space:]]*number padding particles: *//p' "$1" | head -n 1; }
# told <log> <times>: the line about the removed GPU deposit is there that often, and the log says no more of a GPU
told() {
    local n g
    n="$(LC_ALL=C grep -axc 'the GPU deposit was removed: this runs on the CPU' "$1")"
    g="$(LC_ALL=C grep -a 'GPU' "$1" | grep -vc -e 'the GPU deposit was removed' -e 'opt --gpu' -e '--gpu')"
    [ "$n" = "$2" ] && [ "$g" = 0 ] && return 0
    echo "    ${1##*/}: the line $n times, $g other lines with 'GPU'"; return 1
}

B0=(--input-format 105 --mpc-unit 1 --periodic --grid 16 --verbose 2)
for b in STD PS; do
    bin="$STD"; [ "$b" = PS ] && bin="$PS"
    for how in exact sampled; do
        echo ">> D: $b, the options of the removed GPU deposit ($how)"
        D=("${B0[@]}" --partition 1 --field density_a velocity_a --$how)
        o="$TMP/D_${b}_$how"
        RUN_ENV=(OMP_NUM_THREADS=1)
        go "$o.ref" "$bin" "${D[@]}"; r0=$?
        go "$o.gpu" "$bin" "${D[@]}" --gpu; r1=$?
        go "$o.share" "$bin" "${D[@]}" --gpu-share 0.4; r2=$?
        go "$o.both" "$bin" "${D[@]}" --gpu --gpu-share auto --no-overlap; r3=$?
        go "$o.zero" "$bin" "${D[@]}" --gpu-share 0 --no-overlap; r4=$?
        RUN_ENV=(OMP_NUM_THREADS=1 LAMINA_GPU=1); go "$o.env" "$bin" "${D[@]}"; r5=$?
        RUN_ENV=()
        [ "$r0$r1$r2$r3" = 0000 ] && told "$o.gpu.log" 1 && told "$o.share.log" 1 && told "$o.both.log" 1 \
            && same "$o.ref" "$o.gpu" && same "$o.ref" "$o.share" && same "$o.ref" "$o.both"
        check "D1 $b $how: '--gpu', '--gpu-share 0.4' and both are taken, with one line and the outputs of the run without them (exit $r0, $r1, $r2, $r3)" $?
        [ "$r4$r5" = 00 ] && told "$o.ref.log" 0 && told "$o.zero.log" 0 && told "$o.env.log" 0 && same "$o.ref" "$o.zero" && same "$o.ref" "$o.env"
        check "D2 $b $how: '--gpu-share 0' and '--no-overlap', which asked for the CPU, say nothing; LAMINA_GPU=1 does nothing (exit $r4, $r5)" $?
    done
    "$bin" --full-help > "$TMP/D3_$b.txt" 2>&1
    ! grep -qiE -e '--gpu|--no-overlap|metal' "$TMP/D3_$b.txt"
    check "D3 $b: the help names none of them" $?
    want=15; [ "$b" = PS ] && want=5
    got="$(pad_of "$TMP/D_${b}_exact.ref.log")"
    [ "$got" = "$want" ]
    check "D4 $b: the header's 'number padding particles: ${got:-none}' ($want, the binary's default)" $?
done
if ! precision_double; then   # (the sweep is the single build's)
    RUN_ENV=(OMP_NUM_THREADS=1); go "$TMP/D5" "$STD" "${B0[@]}" --field density_a velocity_a --exact --gpu; r=$?; RUN_ENV=()
    [ "$r" = 0 ] && grep -aq 'DTFE: the whole box in one sweep' "$TMP/D5.log"   # (the line of the try: so few particles are too few)
    check "D5 STD: '--gpu' does not keep the Exact grids of a whole box from their one sweep (exit $r)" $?
fi

# ---- K: the checkpoint key's lines
KA=("${B0[@]}" --field density_a velocity_a --exact --partition 2 2 2 --max-concurrent 2)
for b in STD PS; do
    bin="$STD"; [ "$b" = PS ] && bin="$PS"
    echo ">> K: $b, the checkpoint key's lines"
    RUN_ENV=(OMP_NUM_THREADS=2);                                     go "$TMP/K_${b}_ref" "$bin" "${KA[@]}"; r0=$?
    RUN_ENV=(OMP_NUM_THREADS=2 LAMINA_TEST_EXIT_AFTER_PARTITIONS=3); go "$TMP/K_$b" "$bin" "${KA[@]}" --gpu; r1=$?
    mv "$TMP/K_$b.log" "$TMP/K_$b.killed.log"
    KEY="$(key_of "$TMP/K_$b")"
    [ -n "$KEY" ] || no_checkpoint_why "$TMP/K_$b.killed.log" "$TMP"
    after="$(awk 'p { print; exit } /^gradient=/ { p = 1 }' <<< "$KEY")"
    [ "$r0" = 0 ] && [ "$r1" = 137 ] && [ "$after" = device=cpu ] && grep -qx 'average=exact' <<< "$KEY" && ! grep -q -e '--gpu' <<< "$KEY"
    check "K1 $b: '--gpu', killed after 3 partitions (exit $r1; the whole run's $r0): the key's line after 'gradient=' is '${after:-none}' (device=cpu); average=exact; no '--gpu'" $?
    RUN_ENV=(OMP_NUM_THREADS=2); go "$TMP/K_$b" "$bin" "${KA[@]}" --resume; r4=$?
    RUN_ENV=()
    [ "$r4" = 0 ] && has "$TMP/K_$b.log" "--resume: " && same "$TMP/K_${b}_ref" "$TMP/K_$b" && [ ! -e "$TMP/K_$b.runlog.checkpoint" ]
    check "K2 $b: the resume without '--gpu' finishes (exit $r4): every output of the uninterrupted run, the checkpoint removed" $?
    # K3: the sampled average's key, selected by the count alone (no '--sampled')
    K3O=("${B0[@]}" --partition 2 2 2 --max-concurrent 2 --subsamples 2)
    if [ "$b" = PS ]; then K3O+=(--ps-lagrangian-padding 8 --ps-merge index-order --field density_a velocity_a dispersion_a)
    else K3O+=(--field density_a velocity_a); fi
    RUN_ENV=(OMP_NUM_THREADS=2 LAMINA_TEST_EXIT_AFTER_PARTITIONS=3); go "$TMP/K3_$b" "$bin" "${K3O[@]}"; r5s=$?
    RUN_ENV=()
    KEY3="$(key_of "$TMP/K3_$b")"
    [ -n "$KEY3" ] || no_checkpoint_why "$TMP/K3_$b.log" "$TMP"
    [ "$r5s" = 137 ] && grep -q '^opt ' <<< "$KEY3" && grep -qx 'average=sampled' <<< "$KEY3"
    check "K3 $b: a sampled run ('--subsamples 2', no flag) killed after 3 partitions (exit $r5s): its key's 'average=' line is 'average=sampled'" $?
done

# ---- A: the '_a' average without a flag, under LAMINA_EXACT_AVERAGE and with a count, and the header line naming it
SNAP_A="$TMP/waves24.hdf5"
"$PY" tests/generate_ps_test_data.py --out "$SNAP_A" --n 24 --box 100 --amplitude-factor 1.8 --jitter-frac 0.02 \
    --seed 7 --crossed-waves >/dev/null || { echo "FAIL data gen (A)"; exit 1; }
# ga <out> <binary> [NAME=value ...] -- <args...>: one run on SNAP_A on two threads, the NAME=value
# list in its environment; stdout and stderr in <out>.log; the exit status is the binary's
ga() {
    local out="$1" bin="$2" e=()
    shift 2
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do e+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    env OMP_NUM_THREADS=2 ${e[@]+"${e[@]}"} "$bin" "$SNAP_A" "$out" "$@" > "$out.log" 2>&1
}
for b in STD PS; do
    bin="$STD"; XL="volume averaging       : EXACT cell-tetrahedron integration of the linear interpolant ("
    SL="volume averaging       : SAMPLED ("; CL="a sampling count or method was given; --exact integrates the cells exactly"
    if [ "$b" = PS ]; then
        bin="$PS"; XL="grid deposit           : EXACT tetrahedron-cell intersection moments ("
        SL="grid deposit           : SAMPLED on nSub^3 sub-points ("; CL="a --subsamples count was given; --exact deposits every tetrahedron exactly"
    fi
    echo ">> A: $b, the '_a' average"
    M=(--input-format 105 --mpc-unit 1 --periodic --grid 24 --partition 1 --field density_a velocity_a)
    o="$TMP/A_$b"
    ga "$o.x" "$bin" -- "${M[@]}" --exact; r1=$?
    ga "$o.s" "$bin" -- "${M[@]}" --sampled; r2=$?
    ga "$o.d" "$bin" -- "${M[@]}"; r3=$?
    [ "$r1$r2$r3" = 000 ] && has "$o.x.log" "${XL}--exact; " && has "$o.s.log" "${SL}--sampled)" \
        && has "$o.d.log" "${XL}--exact, the default; " && same "$o.x" "$o.d" && ! cmp -s "$o.x.a_den" "$o.s.a_den"
    check "A1 $b: no flag runs the exact average ('--exact, the default'), the outputs of '--exact'; '--sampled' samples (exit $r1, $r2, $r3)" $?
    if [ "$b" = PS ]; then   # PS-DTFE's sampled deposit without a count: one point per cell axis
        ga "$o.s1" "$bin" -- "${M[@]}" --sampled --subsamples 1; r1=$?
        [ "$r1" = 0 ] && has "$o.s.log" "avg sub-samples (nSub) : 1 " && same "$o.s" "$o.s1"
        check "A2 $b: '--sampled' without a count deposits on 1 point per cell axis (its header's count), the outputs of '--sampled --subsamples 1' (exit $r1)" $?
        # an exact run without a count keeps the count 3 where an exact pass still reads one (src/user_options.cc
        # kPsExactSliverSubsamples), told by its header's 'grid deposit' line
        ga "$o.x3" "$bin" -- "${M[@]}" --exact --subsamples 3; r1=$?
        XC="; count 3 only for a tetrahedron too thin to clip"
        [ "$r1" = 0 ] && same "$o.d" "$o.x3" && has "$o.d.log" "$XC" && has "$o.x3.log" "$XC"
        check "A3 $b: the exact default without a count keeps the count 3 (its header's count, the outputs of '--exact --subsamples 3'; exit $r1)" $?
    fi
    ga "$o.p0" "$bin" LAMINA_EXACT_AVERAGE=0 -- "${M[@]}"; r1=$?
    ga "$o.fx" "$bin" LAMINA_EXACT_AVERAGE=0 -- "${M[@]}" --exact; r2=$?
    ga "$o.p1" "$bin" LAMINA_EXACT_AVERAGE=1 -- "${M[@]}"; r3=$?
    ga "$o.fs" "$bin" LAMINA_EXACT_AVERAGE=1 -- "${M[@]}" --sampled; r4=$?
    [ "$r1$r3" = 00 ] && has "$o.p0.log" "${SL}--sampled from LAMINA_EXACT_AVERAGE=0)" && same "$o.s" "$o.p0" \
        && has "$o.p1.log" "${XL}--exact from LAMINA_EXACT_AVERAGE=1; " && same "$o.x" "$o.p1"
    check "A4 $b: LAMINA_EXACT_AVERAGE=0 alone samples, =1 alone integrates exactly, each said in the header (exit $r1, $r3)" $?
    [ "$r2$r4" = 00 ] && has "$o.fx.log" "${XL}--exact; " && same "$o.x" "$o.fx" \
        && has "$o.fs.log" "${SL}--sampled)" && same "$o.s" "$o.fs"
    check "A5 $b: a flag beats the pin both ways (LAMINA_EXACT_AVERAGE=0 with --exact, =1 with --sampled; exit $r2, $r4)" $?
    ga "$o.c" "$bin" -- "${M[@]}" --subsamples 2; r1=$?
    ga "$o.cs" "$bin" -- "${M[@]}" --sampled --subsamples 2; r2=$?
    [ "$r1$r2" = 00 ] && has "$o.c.log" "${SL}${CL})" && same "$o.cs" "$o.c"
    check "A6 $b: a '--subsamples' count alone selects the sampled average, said in the header (exit $r1, $r2)" $?
    if [ "$b" = STD ]; then   # an '--average-method' of any value is a sampling request too, 1 (the default method) included
        ga "$o.m1" "$bin" -- "${M[@]}" --average-method 1; r1=$?
        [ "$r1" = 0 ] && has "$o.m1.log" "${SL}${CL})" && same "$o.s" "$o.m1"
        check "A7 $b: '--average-method 1' alone selects the sampled average, the outputs of '--sampled' (exit $r1)" $?
        # a redshift cone grid has no exact form (its '_a' fields are sampled, method 2): '--exact' warns and
        # samples, the default samples without a word; both give the outputs of '--sampled'. The seed is pinned:
        K=(--input-format 105 --mpc-unit 1 --periodic --grid 4 4 6 --redshift-cone 5 40 30 150 0 300
           --cone-origin 50 50 50 --partition 1 --field density_a velocity_a --seed 7)
        KW="'--exact' does not apply to a redshift cone grid"; KS="${SL}a redshift cone grid has no exact form)"
        ga "$o.kx" "$bin" -- "${K[@]}" --exact; r1=$?
        ga "$o.ks" "$bin" -- "${K[@]}" --sampled; r2=$?
        ga "$o.kd" "$bin" -- "${K[@]}"; r3=$?
        [ "$r1$r2$r3" = 000 ] && has "$o.kx.log" "$KW" && ! has "$o.ks.log" "$KW" && ! has "$o.kd.log" "$KW" \
            && has "$o.kx.log" "$KS" && has "$o.kd.log" "$KS" && has "$o.ks.log" "${SL}--sampled)" \
            && same "$o.kx" "$o.ks" && same "$o.kd" "$o.ks"
        check "A8 $b: on a redshift cone grid '--exact' warns and samples, no flag samples silently, both the outputs of '--sampled' (exit $r1, $r2, $r3)" $?
    fi
    ga "$o.xs" "$bin" -- "${M[@]}" --exact --sampled; r1=$?
    [ "$r1" = 1 ] && has "$o.xs.log" "'--exact' and '--sampled' exclude each other" && [ ! -e "$o.xs.a_den" ]
    check "A9 $b: '--exact --sampled' is refused at option parsing, naming both (exit $r1)" $?
done

# ---- N: PS-DTFE's fields without '_a' are the values at the cell centres, those of '--point-values' (the help says so), from the double program
# the deposit with one sample a cell;
# '--mean-density' is refused where the sheet's own mean cancels it, and divides the density where it does not
M=(--input-format 105 --mpc-unit 1 --grid 24 --verbose 3)
ga "$TMP/np" "$PS" -- "${M[@]}" --periodic --field density velocity; r1=$?
ga "$TMP/ns" "$PS" -- "${M[@]}" --periodic --field density_a velocity_a --sampled --subsamples 1; r2=$?
sampled() { [ "$r1$r2" = 00 ] && cmp -s "$TMP/np.den" "$TMP/ns.a_den" && cmp -s "$TMP/np.vel" "$TMP/ns.a_vel"; }
if [ "$LAMINA_TEST_PRECISION" = double ]; then
    sampled
    check "N1 PS: 'density velocity' is 'density_a velocity_a --sampled --subsamples 1' (exit $r1, $r2)" $?
else
    ga "$TMP/nc" "$PS" -- "${M[@]}" --periodic --field density velocity --point-values; r3=$?
    [ "$r1$r2$r3" = 000 ] && cmp -s "$TMP/np.den" "$TMP/nc.den" && cmp -s "$TMP/np.vel" "$TMP/nc.vel" && ! cmp -s "$TMP/np.den" "$TMP/ns.a_den" \
        && has "$TMP/np.log" "plain fields           : at the cell centres"
    check "N1 PS: 'density velocity' is '--point-values', and no sample of the deposit (exit $r1, $r2, $r3)" $?
    ga "$TMP/np" "$PS" -- "${M[@]}" --periodic --field density velocity --partition 1; r1=$?
    sampled && has "$TMP/np.log" "plain fields           : one sample a cell of the deposit, near the average ("
    check "N1 PS: ... which is what a run in partitions gives, and says (exit $r1)" $?
fi
for h in -h --full-help; do   # (their words on one line)
    "$PS" "$h" 2>&1 | tr -s ' \n' ' ' > "$TMP/ps$h.txt"; "$STD" "$h" 2>&1 | tr -s ' \n' ' ' > "$TMP/std$h.txt"
done
grep -q "without _a: at the cell centres" "$TMP/ps-h.txt" && grep -q "without it the value at the cell centre" "$TMP/ps--full-help.txt" \
    && grep -q "without _a: at the cell centres" "$TMP/std-h.txt" && grep -q "without it the value at the cell centre" "$TMP/std--full-help.txt"
check "N1 both programs: both helps say so" $?
for more in "--periodic" "--periodic --ps-vertex-mass --ps-elements quadratic" "--ps-vertex-mass" "--periodic --partition 2 2 2"; do
    read -r -a o <<< "$more"
    ga "$TMP/nm" "$PS" -- "${M[@]}" --field density_a "${o[@]}" --mean-density 2; r1=$?
    [ "$r1" = 1 ] && has "$TMP/nm.log" "'--mean-density' has no effect on the phase-space sheet" && [ ! -e "$TMP/nm.a_den" ]
    check "N2 PS: '--mean-density' with '$more' is refused (exit $r1)" $?
done
for more in "--ps-vertex-mass" "--tsc"; do
    for d in 1 2; do ga "$TMP/nm$d" "$PS" -- "${M[@]}" --periodic --field density_a "$more" --mean-density "$d" || echo "    exit $? (--mean-density $d)"; done
    "$PY" -c "import sys, numpy as np; a, b = (np.fromfile(f + '.a_den', '<f8' if '$LAMINA_TEST_PRECISION' == 'double' else '<f4') for f in sys.argv[1:]); sys.exit(int(abs(a.mean() / b.mean() - 2) > 1e-5))" "$TMP/nm1" "$TMP/nm2"
    check "N3 PS: '--mean-density' with '$more' divides the density" $?
done

echo ""
check_result
