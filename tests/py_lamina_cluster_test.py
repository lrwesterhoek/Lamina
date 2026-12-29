"""Lamina in a batch job (src/machine_limits.h, src/analysis/base/batch_job.h, lamina resources, lamina dmo on Slurm),
with faked cgroup trees, a faked Slurm environment and stand-in srun / squeue / Gadget-4 programs.
  * limits: a cgroup v2 job (memory.max, cpu.max), a cgroup v1 job (memory and cpu,cpuacct controllers), Slurm's
    SLURM_CPUS_ON_NODE / SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU: the CPUs and memory Lamina takes are the smallest;
    OpenMP's thread count follows them unless OMP_NUM_THREADS is set; the free memory is the limit less the use.
  * Slurm: nodes, tasks and the time left (LAMINA_JOB_SECONDS_LEFT, SLURM_JOB_END_TIME, squeue's '%L' formats).
  * lamina dmo in a job: Gadget-4 started with srun and the job's tasks, the memory planned from the job's nodes
    (or --memory-gb), listener ranks in Config.sh above 64 ranks a node on several nodes, TimeLimitCPU set from the
    time left, exit 75 at the time limit, --continue (flag 1, same ranks, settings kept, numbered logs), --launcher.
Usage:  python3 tests/py_lamina_cluster_test.py      (exit 0 = pass; needs ./lamina)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from _harness import REPO, check_ok as check, setup, summary

TMP = Path(setup("lamina_cluster_", paths=("tests",)))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
if not LAMINA.exists():
    print(f"SKIP: {LAMINA} not built")
    sys.exit(0)
if sys.platform == "win32":
    print("SKIP: no Slurm jobs on Windows")
    sys.exit(0)
LINUX = sys.platform.startswith("linux")   # (cgroups, the affinity mask and EBROOT module builds are Linux's)

HW = os.cpu_count() or 1
AFF = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else HW
FREE = next((int(line.split()[1]) * 1024 for line in open("/proc/meminfo") if line.startswith("MemAvailable:")), 0) if LINUX else 0
EMPTY = TMP / "no_cgroups"
EMPTY.mkdir()
(TMP / "no_proc_cgroup").write_text("")
BASE = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_") and k not in ("OMP_NUM_THREADS",
                                                                                         "LAMINA_JOB_SECONDS_LEFT")}
NO_CG = {"LAMINA_CGROUP_ROOT": str(EMPTY), "LAMINA_PROC_SELF_CGROUP": str(TMP / "no_proc_cgroup")}


def run(args, env=None, cwd=None):
    p = subprocess.run([str(LAMINA), *args], capture_output=True, text=True, env={**BASE, **(env or {})}, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


def resources(env):
    rc, out = run(["resources", "--json"], env)
    try:
        return json.loads(out.strip().splitlines()[-1]) if rc == 0 else {"error": out}
    except (ValueError, IndexError):
        return {"error": out}


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


GiB = 1024 ** 3

if LINUX:
    # ---- cgroup v2: a job's cgroup with a memory limit and a 2-CPU quota ----
    v2 = TMP / "cg2"
    job = "/system.slice/slurmstepd.scope/job_5/step_batch/user/task_0"
    write(TMP / "proc_cgroup_v2", f"0::{job}\n")
    write(v2 / "cgroup.controllers", "cpu memory\n")
    write(v2 / "system.slice/slurmstepd.scope/job_5/memory.max", f"{8 * GiB}\n")
    write(v2 / "system.slice/slurmstepd.scope/job_5/memory.current", f"{3 * GiB}\n")
    write(v2 / "system.slice/slurmstepd.scope/job_5/memory.stat", f"anon {1 * GiB}\ninactive_file {1 * GiB}\nactive_file {1 * GiB}\n")
    write(v2 / "system.slice/slurmstepd.scope/job_5/cpu.max", "200000 100000\n")
    write(v2 / (job.lstrip("/") + "/memory.max"), "max\n")
    write(v2 / (job.lstrip("/") + "/cpu.max"), "max 100000\n")
    env2 = {"LAMINA_CGROUP_ROOT": str(v2), "LAMINA_PROC_SELF_CGROUP": str(TMP / "proc_cgroup_v2")}
    r = resources(env2)
    check("cgroup v2: the job's memory.max (8 GiB, two levels up) is the memory", r.get("memory_bytes") == 8 * GiB
          and r.get("cgroup_memory_bytes") == 8 * GiB and r.get("cgroup", "").startswith("v2 "), str(r))
    check("cgroup v2: cpu.max 200000/100000 = 2 CPUs", r.get("cgroup_cpu_quota") == 2 and r.get("cpus") == min(2, AFF)
          and (AFF <= 2 or r.get("cpus_from") == "cgroup"), str(r))
    check("cgroup v2: OpenMP threads follow the quota (OMP_NUM_THREADS unset)", r.get("openmp_threads") == min(2, AFF), str(r))
    r = resources({**env2, "OMP_NUM_THREADS": "3"})
    check("cgroup v2: OMP_NUM_THREADS is kept", r.get("openmp_threads") == 3, str(r))
    r = resources(env2)
    avail = r.get("available_bytes", 0)
    check("cgroup v2: free memory = limit - (current - file cache) = 7 GiB at most", 0 < avail <= 7 * GiB and (FREE < 8 * GiB or avail == 7 * GiB), str(r))

    # ---- cgroup v1: memory and cpu,cpuacct controllers ----
    v1 = TMP / "cg1"
    write(TMP / "proc_cgroup_v1", "12:memory:/slurm/uid_1/job_7/step_0\n5:cpu,cpuacct:/slurm/uid_1/job_7/step_0\n"
                                  "3:cpuset:/slurm/uid_1/job_7/step_0\n")
    write(v1 / "memory/slurm/uid_1/job_7/memory.limit_in_bytes", f"{4 * GiB}\n")
    write(v1 / "memory/slurm/uid_1/job_7/memory.usage_in_bytes", f"{GiB}\n")
    write(v1 / "memory/slurm/uid_1/job_7/memory.stat", "total_inactive_file 0\n")
    write(v1 / "memory/slurm/uid_1/job_7/step_0/memory.limit_in_bytes", "9223372036854771712\n")
    write(v1 / "cpu,cpuacct/slurm/uid_1/job_7/cpu.cfs_quota_us", "300000\n")
    write(v1 / "cpu,cpuacct/slurm/uid_1/job_7/cpu.cfs_period_us", "100000\n")
    write(v1 / "cpu,cpuacct/slurm/uid_1/job_7/step_0/cpu.cfs_quota_us", "-1\n")
    write(v1 / "cpu,cpuacct/slurm/uid_1/job_7/step_0/cpu.cfs_period_us", "100000\n")
    env1 = {"LAMINA_CGROUP_ROOT": str(v1), "LAMINA_PROC_SELF_CGROUP": str(TMP / "proc_cgroup_v1")}
    r = resources(env1)
    check("cgroup v1: memory.limit_in_bytes 4 GiB (the step's 'no limit' skipped)", r.get("memory_bytes") == 4 * GiB
          and r.get("cgroup", "").startswith("v1 "), str(r))
    check("cgroup v1: cfs quota 3 CPUs", r.get("cgroup_cpu_quota") == 3 and r.get("cpus") == min(3, AFF), str(r))
    check("cgroup v1: free memory <= 3 GiB", 0 < r.get("available_bytes", 0) <= 3 * GiB, str(r))
else:
    print("   SKIP  cgroup limits (Linux only)")

# ---- Slurm's own numbers ----
slurm = {**NO_CG, "SLURM_JOB_ID": "42", "SLURM_CPUS_ON_NODE": "1", "SLURM_MEM_PER_NODE": "2048",
         "SLURM_JOB_NUM_NODES": "2", "SLURM_NTASKS": "6", "LAMINA_JOB_SECONDS_LEFT": "36000"}
r = resources(slurm)
check("Slurm: SLURM_CPUS_ON_NODE 1 and SLURM_MEM_PER_NODE 2048 MB", r.get("cpus") == 1 and r.get("slurm_cpus") == 1
      and r.get("memory_bytes") == 2048 * 1024 ** 2 and r.get("openmp_threads") == 1, str(r))
check("Slurm: 2 nodes, 6 tasks, 36000 s left", r.get("slurm_nodes") == 2 and r.get("slurm_tasks") == 6
      and r.get("seconds_left") == 36000, str(r))
r = resources({**NO_CG, "SLURM_JOB_ID": "43", "SLURM_CPUS_ON_NODE": "1", "SLURM_MEM_PER_CPU": "1500"})
check("Slurm: SLURM_MEM_PER_CPU x CPUs", r.get("slurm_memory_bytes") == 1500 * 1024 ** 2, str(r))
r = resources({**NO_CG, "SLURM_CPUS_ON_NODE": "1", "SLURM_MEM_PER_NODE": "10"})
check("no SLURM_JOB_ID: Slurm variables left alone", r.get("slurm_cpus") == 0 and r.get("slurm_memory_bytes") == 0
      and r.get("seconds_left") == -1, str(r))
rc, out = run(["resources"], slurm)
check("lamina resources (text) names the job", rc == 0 and "Slurm job 42: 2 node(s), 6 task(s), 600 min left" in out
      and "from Slurm" in out, out)

# ---- the core programs in a job: threads and the auto-tuner's memory budget ----
PS = REPO / "PS-DTFE"
snap = TMP / "waves.hdf5"
gen = subprocess.run([sys.executable, str(REPO / "tests/generate_ps_test_data.py"), "--out", str(snap), "--n", "16",
                      "--box", "100", "--crossed-waves", "--seed", "7"], capture_output=True, text=True)
if PS.exists() and gen.returncode == 0:
    def ps_run(tag, env):
        p = subprocess.run([str(PS), str(snap), str(TMP / tag), "-g", "16", "--auto-tune-report"], capture_output=True,
                           text=True, env={**BASE, **NO_CG, **env}, cwd=TMP)
        out = p.stdout + p.stderr
        budget = [float(w.split("=")[1]) for l in out.splitlines() if l.startswith("AUTO-TUNE-REPORT")
                  for w in l.split() if w.startswith("budget_gb=")]
        return p.returncode, out, budget[0] if budget else -1.
    rc, out, free_budget = ps_run("ps_free", {})
    rc2, out2, job_budget = ps_run("ps_job", {"SLURM_JOB_ID": "5", "SLURM_CPUS_ON_NODE": "1", "SLURM_MEM_PER_NODE": "1024"})
    line = next((l.strip() for l in out2.splitlines() if "run mode" in l), "")
    check("PS-DTFE in a 1-CPU job: 1 thread, the log names the job's limit",
          rc2 == 0 and "1 of 1 threads" in line and (HW == 1 or f"limited: this job's 1 of {AFF} CPUs" in line), line)
    check("PS-DTFE in a 1 GiB job: the auto-tuner's budget under 1 GB (without the job: "
          f"{free_budget:.2f} GB)", rc == 0 and 0 < job_budget < 1. and job_budget < free_budget, f"{job_budget}")
else:
    print(f"   SKIP  PS-DTFE in a job ({'no ' + str(PS) if not PS.exists() else gen.stderr[-200:]})")

# ---- the time left: SLURM_JOB_END_TIME, squeue ----
bindir = TMP / "bin"
bindir.mkdir()
write(bindir / "squeue", "#!/bin/sh\necho \"$FAKE_SQUEUE_LEFT\"\n")
(bindir / "squeue").chmod(0o755)
for left, want in (("1-02:03:04", 93784), ("2:03:04", 7384), ("45:10", 2710), ("30", 1800), ("3-00", 259200), ("2-03", 183600), ("1-01:30", 91800),
                   ("UNLIMITED", -1), ("INVALID", -1)):
    r = resources({**NO_CG, "SLURM_JOB_ID": "9", "PATH": f"{bindir}:{BASE.get('PATH', '')}", "FAKE_SQUEUE_LEFT": left})
    check(f"squeue %L '{left}' = {want} s", r.get("seconds_left") == want, str(r))
r = resources({**NO_CG, "SLURM_JOB_ID": "9", "SLURM_JOB_END_TIME": str(int(time.time()) + 7200)})
check("SLURM_JOB_END_TIME: about 2 h left", 7100 < r.get("seconds_left", 0) <= 7200, str(r))

# ---- lamina dmo in a Slurm job ----
write(bindir / "srun", "#!/bin/sh\necho \"srun $*\" >> \"$FAKE_LOG\"\n[ \"$1\" = -n ] && shift 2\nexec \"$@\"\n")
write(bindir / "mpiexec", "#!/bin/sh\necho \"mpiexec $*\" >> \"$FAKE_LOG\"\nwhile [ \"$1\" != \"${1#-}\" ]; do shift; "
                          "case \"$1\" in [0-9]*|core) shift;; esac; done\nexec \"$@\"\n")
# Gadget-4's stand-in: records its arguments and TimeLimitCPU; FAKE_G4_STOP=1 stops 'at the time limit' (writes cont)
# FAKE_G4_SHM_FAIL=1 fails as Open MPI does when all its shared-memory names are taken
write(bindir / "Gadget4", "#!/bin/sh\necho \"Gadget4 $*\" >> \"$FAKE_LOG\"\ngrep '^TimeLimitCPU' gadget4/param.txt >> "
                          "\"$FAKE_LOG\"\necho \"shmem=$OMPI_MCA_shmem\" >> \"$FAKE_LOG\"\n"
                          "if [ \"$FAKE_G4_SHM_FAIL\" = 1 ]; then echo 'shmem: posix: file name search - max attempts "
                          "exceeded' >&2; exit 16; fi\n"
                          "mkdir -p output/restartfiles\n[ \"$FAKE_G4_STOP\" = 1 ] && : > output/cont\n"
                          "echo done\n")
for f in ("srun", "mpiexec", "Gadget4"):
    (bindir / f).chmod(0o755)
LOG = TMP / "fake.log"
SHM_PREFIX = f"/lamina_t{os.getpid()}."   # Open MPI's shared-memory names, counted by lamina dmo (test stand-ins)
job_env = {**NO_CG, "PATH": f"{bindir}:{BASE.get('PATH', '')}", "FAKE_LOG": str(LOG), "SLURM_JOB_ID": "77",
           "SLURM_CPUS_ON_NODE": "4", "SLURM_MEM_PER_NODE": "4096", "SLURM_JOB_NUM_NODES": "1",
           "SLURM_NTASKS": "6", "LAMINA_JOB_SECONDS_LEFT": "36000", "LAMINA_OMPI_SHM_PREFIX": SHM_PREFIX}


def dmo(folder, *args, env=None):
    return run(["dmo", str(folder), "--sim", "custom", "--box", "50", "--seed", "1", "--particles", "16",
                "--gadget4", str(bindir / "Gadget4"), *args], {**job_env, **(env or {})})


def fake_log():
    t = LOG.read_text() if LOG.exists() else ""
    LOG.unlink(missing_ok=True)
    return t


tw = TMP / "dmo"
write(tw / "ics/ics.hdf5", "stand-in: --reuse-ics keeps it\n")
rc, out = dmo(tw, "--code", "gadget4", "--reuse-ics", env={"FAKE_G4_STOP": "1"})
fl = fake_log()
check("DMO run in a job: Gadget-4 started with 'srun -n 6' (the job's tasks)", "srun -n 6 " in fl and "Gadget4 " in fl,
      fl + out[-600:])
check("DMO run in a job: TimeLimitCPU = (36000 - 1200) / 0.85 (stops 20 min before the end)", "TimeLimitCPU 40941\n" in fl,
      fl)
check("DMO run in a job: exit 75 when Gadget-4 stopped at the time limit, with the --continue hint",
      rc == 75 and "--continue" in out, out[-400:])
check("DMO run in a job: the ranks recorded for the restart", (tw / "gadget4/ranks").read_text().strip() == "6")
sh = (tw / "run_dmo.sh").read_text()
check("run_dmo.sh: srun -n 6 and how to continue (flag 1)", "srun -n 6 " in sh and "gadget4/param.txt 1\n" in sh, sh)
check("DMO run in a job: memory planned from the job ('of this job's 4 GB')", "of this job's 4 GB" in out, out)
check("Open MPI's shared-memory names free: Gadget-4 with OMPI_MCA_shmem=posix", "shmem=posix\n" in fl, fl)
param_before = (tw / "gadget4/param.txt").read_text()
cfg_before = (tw / "gadget4/Config.sh").read_text()

rc, out = dmo(tw, "--continue", "--pm-factor", "2", env={"LAMINA_JOB_SECONDS_LEFT": "100000"})
fl = fake_log()
check("--continue: Gadget-4 with restart flag 1 and the same 6 ranks, exit 0 when it finishes",
      rc == 0 and "srun -n 6 " in fl and "param.txt 1\n" in fl, fl + out[-600:])
check("--continue: TimeLimitCPU from the new job's time left ((100000 - 2000) / 0.85)", "TimeLimitCPU 115294\n" in fl, fl)
check("--continue: Config.sh kept (no new PMGRID), its own log", (tw / "gadget4/Config.sh").read_text() == cfg_before
      and (tw / "gadget4/run-continue-1.log").exists(), (tw / "gadget4/Config.sh").read_text())
pb = [l for l in param_before.splitlines() if not l.startswith("TimeLimitCPU")]
pa = [l for l in (tw / "gadget4/param.txt").read_text().splitlines() if not l.startswith("TimeLimitCPU")]
check("--continue: param.txt kept but for TimeLimitCPU", pa == pb)
rc, out = dmo(tw, "--continue")
check("--continue again: run-continue-2.log", rc == 0 and (tw / "gadget4/run-continue-2.log").exists(), out[-300:])
fake_log()
rc, out = dmo(tw, "--continue", "--ranks", "8")
check("--continue refuses another rank count", rc == 1 and "same number" in out, out[-300:])
rc, out = dmo(TMP / "fresh", "--code", "gadget4", "--continue")
check("--continue refuses a folder without restart files", rc == 1 and "no restart files" in out, out[-300:])
rc, out = dmo(TMP / "pmc", "--continue", "--code", "pm")
check("--continue is for Gadget-4", rc == 1, out[-300:])

# outside a job: mpirun, TimeLimitCPU 1e9
rc, out = run(["dmo", str(TMP / "local"), "--sim", "custom", "--box", "50", "--seed", "1", "--particles", "16",
               "--code", "gadget4", "--ranks", "3", "--write-only"], {**NO_CG, "PATH": f"{bindir}:{BASE.get('PATH', '')}"})
sh = (TMP / "local/run_dmo.sh").read_text() if rc == 0 else out
check("outside a job: mpirun -np 3, TimeLimitCPU 1e9", "mpirun -np 3 " in sh
      and "TimeLimitCPU 1e9\n" in (TMP / "local/gadget4/param.txt").read_text(), sh)

# several nodes: memory of all nodes, listener ranks above 64 a node
many = {"SLURM_NTASKS": "256", "SLURM_JOB_NUM_NODES": "2", "SLURM_CPUS_ON_NODE": "128"}
rc, out = dmo(TMP / "n2", "--code", "gadget4", "--write-only", env=many)
cfg = (TMP / "n2/gadget4/Config.sh").read_text() if rc == 0 else out
check("2 nodes x 128 ranks: NUMBER_OF_MPI_LISTENERS_PER_NODE=2 (islands of 64)",
      "NUMBER_OF_MPI_LISTENERS_PER_NODE=2\n" in cfg and "256 MPI ranks on 2 nodes" in out, cfg + out[-500:])
check("2 nodes: memory planned from both nodes (8 GB)", "of this job's nodes' 8 GB" in out, out[-500:])
rc, out = dmo(TMP / "n1", "--code", "gadget4", "--write-only", env={**many, "SLURM_NTASKS": "128", "SLURM_JOB_NUM_NODES": "1"})
cfg = (TMP / "n1/gadget4/Config.sh").read_text() if rc == 0 else out
check("1 node x 128 ranks: no listener ranks (one shared-memory island)", rc == 0 and "LISTENERS" not in cfg, cfg)
rc, out = dmo(TMP / "n3", "--code", "gadget4", "--write-only", "--nodes", "3", "--ranks", "390", env={"SLURM_NTASKS": "390"})
cfg = (TMP / "n3/gadget4/Config.sh").read_text() if rc == 0 else out
check("--nodes 3 --ranks 390: 130 a node -> 3 listeners", "NUMBER_OF_MPI_LISTENERS_PER_NODE=3\n" in cfg, cfg + out)
check("more ranks than the job's CPUs: a warning", "Gadget-4 slows down a lot" in out, out[-500:])

# --memory-gb: settings for a big DMO run written on a login node
rc, out = run(["dmo", str(TMP / "big"), "--sim", "TNG300", "--code", "gadget4", "--memory-gb", "500", "--ranks", "128", "--write-only"],
              {**NO_CG})
js = json.loads((TMP / "big/dmo.json").read_text()) if rc == 0 else {}
check("--memory-gb 500: the 624^3 DMO run gets the 2x mesh (PMGRID 1248)", js.get("pm_mesh") == 1248
      and "of the 500 GB" in out, out[-500:])
rc, out = run(["dmo", str(TMP / "small"), "--sim", "TNG300", "--code", "gadget4", "--memory-gb", "40", "--ranks", "8", "--write-only"],
              {**NO_CG})
js = json.loads((TMP / "small/dmo.json").read_text()) if rc == 0 else {}
check("--memory-gb 40: 1x mesh and the 'more than ... memory' warning", js.get("pm_mesh") == 624
      and "WARNING: more than the memory" in out, out[-500:])

# --launcher
rc, out = dmo(TMP / "l1", "--code", "gadget4", "--write-only", "--launcher", "mpiexec --bind-to core")
sh = (TMP / "l1/run_dmo.sh").read_text() if rc == 0 else out
check("--launcher 'mpiexec --bind-to core': '-n 6' added", "mpiexec --bind-to core -n 6 " in sh, sh)
rc, out = dmo(TMP / "l2", "--code", "gadget4", "--write-only", "--launcher", "srun --mpi=pmix -n {ranks} --cpu-bind=cores")
sh = (TMP / "l2/run_dmo.sh").read_text() if rc == 0 else out
check("--launcher with {ranks}", "srun --mpi=pmix -n 6 --cpu-bind=cores " in sh, sh)
write(TMP / "l3/ics/ics.hdf5", "stand-in\n")
rc, out = dmo(TMP / "l3", "--code", "gadget4", "--reuse-ics", "--launcher", "mpiexec --bind-to core")
fl = fake_log()
check("--launcher runs through the given command", rc == 0 and "mpiexec --bind-to core -n 6 " in fl, fl + out[-300:])
rc, out = dmo(TMP / "l4", "--code", "gadget4", "--write-only", env={"PATH": "/usr/bin:/bin"})
sh = (TMP / "l4/run_dmo.sh").read_text() if rc == 0 else out
check("in a job without srun: mpirun", "mpirun -np 6 " in sh, sh)

# Open MPI's 128 shared-memory names taken by stopped runs: mmap instead, a set OMPI_MCA_shmem kept, the failure explained
try:
    import _posixshmem
except ImportError:
    _posixshmem = None
if _posixshmem is None:
    print("SKIP shared-memory name checks: no _posixshmem")
else:
    taken = [f"{SHM_PREFIX}{i:04d}" for i in range(125)]
    try:
        for name in taken:
            os.close(_posixshmem.shm_open(name, os.O_CREAT | os.O_RDWR, 0o600))
        write(TMP / "shm/ics/ics.hdf5", "stand-in\n")
        rc, out = dmo(TMP / "shm", "--code", "gadget4", "--reuse-ics")
        fl = fake_log()
        check("125 of Open MPI's 128 shared-memory names taken: Gadget-4 with OMPI_MCA_shmem=mmap, and why",
              rc == 0 and "shmem=mmap\n" in fl and "only 3 of its 128 shared-memory names free" in out, fl + out[-600:])
        rc, out = dmo(TMP / "shm", "--code", "gadget4", "--reuse-ics", env={"OMPI_MCA_shmem": "sysv"})
        fl = fake_log()
        check("a set OMPI_MCA_shmem is kept", rc == 0 and "shmem=sysv\n" in fl and "names free" not in out, fl + out)
    finally:
        for name in taken:
            try:
                _posixshmem.shm_unlink(name)
            except OSError:
                pass
rc, out = dmo(TMP / "shm", "--code", "gadget4", "--reuse-ics", env={"FAKE_G4_SHM_FAIL": "1"})
fake_log()
check("Open MPI out of shared-memory names: the failure says to restart or use OMPI_MCA_shmem=mmap",
      rc == 1 and "restart it, or run with OMPI_MCA_shmem=mmap" in out, out[-500:])

# ---- the job scripts: scripts/cluster/dmo_gadget4.sbatch resubmits itself at the time limit ----
fake_repo = TMP / "repo"
(fake_repo / "scripts/cluster").mkdir(parents=True)
(fake_repo / "lamina").symlink_to(LAMINA)
for f in ("dmo_gadget4.sbatch", "dmo_pm.sbatch", "next_job.sh"):
    (fake_repo / "scripts/cluster" / f).write_text((REPO / "scripts/cluster" / f).read_text())
write(fake_repo / "scripts/cluster/env.sh", "export LAMINA_CLUSTER_ENV=test\n")   # (no modules here)
write(fake_repo / "scripts/cluster/build.sh", f"#!/bin/sh\necho \"build $*\" >> \"$FAKE_LOG\"\n"
                                               f"ln -sf {bindir / 'Gadget4'} \"$(dirname \"$2\")/Gadget4\"\n")
(fake_repo / "scripts/cluster/build.sh").chmod(0o755)
tools = TMP / "tools"
write(tools / "bin/monofonIC", "#!/bin/sh\nf=$(sed -n 's/^filename = //p' \"$1\")\necho stand-in > \"$f\"\n")
(tools / "bin/monofonIC").chmod(0o755)
write(bindir / "sbatch", "#!/bin/sh\necho \"sbatch $* | job=$LAMINA_DMO_JOB slurm=${SLURM_JOB_ID:-none}\" >> \"$FAKE_LOG\"\n"
                         "echo 78\n")
(bindir / "sbatch").chmod(0o755)
write(bindir / "squeue", "#!/bin/sh\ncase \"$*\" in *%l*) echo 2-00:00:00;; *) echo \"$FAKE_SQUEUE_LEFT\";; esac\n")
sb_env = {**job_env, "LAMINA_REPO": str(fake_repo), "LAMINA_TOOLS": str(tools), "SLURM_JOB_PARTITION": "regular",
          "SLURM_NTASKS": "4", "SLURM_MEM_PER_NODE": "4096", "LAMINA_JOB_SECONDS_LEFT": "",
          "FAKE_SQUEUE_LEFT": "1-23:00:00", "FAKE_G4_STOP": "1"}
sb_dmo = TMP / "sbdmo"
targs = ["--sim", "custom", "--box", "50", "--seed", "1", "--particles", "16"]


def sbatch_job(env):
    p = subprocess.run(["bash", str(fake_repo / "scripts/cluster/dmo_gadget4.sbatch"), str(sb_dmo), *targs],
                       capture_output=True, text=True, env={**BASE, **env}, cwd=TMP)
    return p.returncode, p.stdout + p.stderr


rc, out = sbatch_job(sb_env)
fl = fake_log()
sub = next((l for l in fl.splitlines() if l.startswith("sbatch ")), "")
check("dmo_gadget4.sbatch, job 1: settings, Gadget-4 built for its Config.sh, monofonIC, srun -n 4",
      f"build gadget4 {sb_dmo}/gadget4/Config.sh" in fl and "srun -n 4 " in fl and (sb_dmo / "ics/ics.hdf5").exists(),
      fl + out[-800:])
check("dmo_gadget4.sbatch, job 1: TimeLimitCPU from squeue's time left ((169200 - 3384) / 0.85)",
      "TimeLimitCPU 195078\n" in fl, fl)
check("dmo_gadget4.sbatch: at the time limit (exit 75) the next job is submitted after this one, same partition, "
      "tasks, memory and time limit, a clean Slurm environment",
      rc == 75 and "--dependency=afterany:77" in sub and "--partition=regular" in sub and "--ntasks=4" in sub
      and "--mem=4096M" in sub and "--time=2-00:00:00" in sub and "job=2 slurm=none" in sub
      and f"{sb_dmo} {' '.join(targs)}" in sub and "job 2 (78)" in out, sub + "\n" + out[-600:])
rc, out = sbatch_job({**sb_env, "LAMINA_DMO_JOB": "2", "FAKE_G4_STOP": "0"})
fl = fake_log()
check("dmo_gadget4.sbatch, job 2: --continue (restart flag 1), no new job when Gadget-4 finishes",
      rc == 0 and "param.txt 1\n" in fl and "sbatch " not in fl, fl + out[-600:])
rc, out = sbatch_job({**sb_env, "LAMINA_DMO_JOB": "10"})
fl = fake_log()
check("dmo_gadget4.sbatch: LAMINA_DMO_MAX_JOBS (10) ends the chain", rc == 75 and "sbatch " not in fl
      and "after 10 jobs" in out, out[-400:])
rc, out = sbatch_job({**sb_env, "LAMINA_TWIN_JOB": "3", "LAMINA_TWIN_MAX_JOBS": "3"})
check("... and so do their names before 2027 (LAMINA_TWIN_JOB, LAMINA_TWIN_MAX_JOBS)", rc == 75 and "sbatch " not in fake_log()
      and "after 3 jobs" in out, out[-400:])
try:
    import h5py
    import numpy as np
except ImportError:
    h5py = None
if h5py is not None:
    # (initial conditions on the 16^3 lattice, unperturbed, made beforehand: the script keeps them, --reuse-ics)
    (TMP / "sbpm/ics").mkdir(parents=True)
    with h5py.File(TMP / "sbpm/ics/ics.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs.update({"BoxSize": 50.0, "Time": 1 / 128, "Redshift": 127.0, "NumFilesPerSnapshot": 1,
                        "NumPart_ThisFile": np.array([0, 4096, 0, 0, 0, 0], np.uint64),
                        "NumPart_Total": np.array([0, 4096, 0, 0, 0, 0], np.uint64),
                        "MassTable": np.array([0, 1.0, 0, 0, 0, 0])})
        g = f.create_group("PartType1")
        g["Coordinates"] = (np.stack(np.meshgrid(*[np.arange(16) * 50 / 16] * 3, indexing="ij"), -1)
                            .reshape(-1, 3).astype(np.float32))
        g["Velocities"] = np.zeros((4096, 3), np.float32)
        g["ParticleIDs"] = np.arange(4096, dtype=np.uint32)
    p = subprocess.run(["bash", str(fake_repo / "scripts/cluster/dmo_pm.sbatch"), str(TMP / "sbpm"), *targs,
                        "--pm-steps", "4", "--redshifts", "0"], capture_output=True, text=True,
                       env={**BASE, **sb_env}, cwd=TMP)
    check("dmo_pm.sbatch: a --code pm DMO run to z = 0 (the ICs kept)", p.returncode == 0
          and (TMP / "sbpm/output/snapshot_000.hdf5").exists() and "keeping" in p.stderr, (p.stdout + p.stderr)[-600:])
    # a job too short for the run (one step a job): the next one goes on from the restart file
    (TMP / "sbpm2/ics").mkdir(parents=True)
    (TMP / "sbpm2/ics/ics.hdf5").write_bytes((TMP / "sbpm/ics/ics.hdf5").read_bytes())
    fake_log()
    cmd = ["bash", str(fake_repo / "scripts/cluster/dmo_pm.sbatch"), str(TMP / "sbpm2"), *targs, "--pm-steps", "4",
           "--redshifts", "0"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=TMP,
                       env={**BASE, **sb_env, "LAMINA_JOB_SECONDS_LEFT": "300", "SLURM_CPUS_PER_TASK": "8"})
    sub = next((l for l in fake_log().splitlines() if l.startswith("sbatch ")), "")
    check("dmo_pm.sbatch at the time limit: exit 75, a restart file, the next job with the same CPUs", p.returncode == 75
          and (TMP / "sbpm2/pm/restart.hdf5").exists() and "--dependency=afterany:77" in sub
          and "--cpus-per-task=8" in sub and "job=2 slurm=none" in sub, sub + "\n" + (p.stdout + p.stderr)[-600:])
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=TMP, env={**BASE, **sb_env, "LAMINA_DMO_JOB": "2"})
    check("dmo_pm.sbatch, job 2: goes on after step 1 and finishes, no further job", p.returncode == 0
          and "going on after step 1 of" in p.stderr and (TMP / "sbpm2/output/snapshot_000.hdf5").exists()
          and "sbatch " not in fake_log(), (p.stdout + p.stderr)[-600:])
    if PS.exists():
        (fake_repo / "PS-DTFE").symlink_to(PS)
        (fake_repo / "scripts/cluster/grids.sbatch").write_text((REPO / "scripts/cluster/grids.sbatch").read_text())
        gargs = ["bash", str(fake_repo / "scripts/cluster/grids.sbatch"), str(TMP / "sbpm"), "-g", "16"]
        p = subprocess.run(gargs, capture_output=True, text=True, env={**BASE, **sb_env}, cwd=TMP)
        made = sorted(x.name for x in (TMP / "sbpm/snapdir_099").glob("ps_output.*"))
        check("grids.sbatch: PS-DTFE on each snapshot with dmo.json's curved-cell flags",
              p.returncode == 0 and {"ps_output.a_den", "ps_output.gui.json"} <= set(made)
              and "--ps-elements quadratic" in p.stdout + p.stderr, (p.stdout + p.stderr)[-800:])
        p = subprocess.run(gargs, capture_output=True, text=True, env={**BASE, **sb_env}, cwd=TMP)
        check("grids.sbatch again: snapshots with grids skipped", p.returncode == 0 and "grids there, skipped" in p.stdout,
              p.stdout[-300:])
else:
    print("   SKIP  dmo_pm.sbatch (needs h5py and numpy)")

# ---- the Makefile with a cluster's modules: EBROOT<NAME> prefixes, an MPI-enabled HDF5 ----
import shutil
if shutil.which("make") and LINUX:
    eb = TMP / "eb"
    names = ("GSL", "BOOST", "CGAL", "GMP", "MPFR", "HDF5", "FFTW", "TBB", "LIBDEFLATE", "BLOSC", "OPENMPI")
    for n in names:
        (eb / n / "include").mkdir(parents=True)
        (eb / n / "lib").mkdir()
    (eb / "HDF5/lib64").mkdir()
    write(eb / "HDF5/include/H5pubconf.h", "#define H5_HAVE_PARALLEL 1\n")
    write(eb / "TBB/include/tbb/task_arena.h", "")
    write(eb / "LIBDEFLATE/include/libdeflate.h", "")
    write(eb / "BLOSC/include/blosc.h", "")
    write(eb / "bin/mpicc", "#!/bin/sh\nexit 1\n")   # (no Open MPI wrapper: its module's prefix is used)
    (eb / "bin/mpicc").chmod(0o755)
    menv = {**BASE, "PATH": f"{eb / 'bin'}:{BASE.get('PATH', '')}", **{f"EBROOT{n}": str(eb / n) for n in names}}
    p = subprocess.run(["make", "-n", "-B", "o_lamina/util.o", "o_lamina/h5util.o", "lamina"], cwd=REPO, capture_output=True, text=True,
                       env=menv)
    lines = p.stdout.splitlines()
    comp = next((l for l in lines if "-c src/analysis/base/util.cc" in l), "")
    h5util = next((l for l in lines if "-c src/analysis/base/h5util.cc" in l), "")
    link = next((l for l in lines if l.rstrip().endswith("-o lamina")), "")
    check("make with modules: every library's include folder from EBROOT<NAME>, none from /usr/include/hdf5/serial",
          all(f"-isystem {eb / n}/include" in comp for n in names if n not in ("OPENMPI", "BLOSC"))
          and "hdf5/serial" not in comp, comp[:600] or p.stderr[-400:])
    check("make with modules: c-blosc for the snapshot readers alone, linked from its module",
          f"-DLAMINA_HAVE_BLOSC -isystem {eb / 'BLOSC'}/include" in h5util and "BLOSC" not in comp
          and f"-L{eb / 'BLOSC'}/lib" in link and "-lblosc" in link, h5util[:600] + link[-300:])
    check("make with an MPI HDF5: MPI's headers from its module, its C++ bindings off, -lmpi linked",
          f"-isystem {eb / 'OPENMPI'}/include" in comp and "-DOMPI_SKIP_MPICXX" in comp
          and f"-L{eb / 'OPENMPI'}/lib" in link and " -lhdf5 -lmpi " in link, link[-500:])
    check("make with modules: lib and lib64 folders, no -L/usr/lib",
          f"-L{eb / 'HDF5'}/lib -L{eb / 'HDF5'}/lib64" in link and "-L/usr/lib " not in link + " ", link[-500:])
else:
    print("   SKIP  make with modules (Linux, with make)")

# refusals
for label, args in (("--nodes 0", ("--nodes", "0")), ("--nodes with --code pm", ("--code", "pm", "--nodes", "2")),
                    ("--memory-gb 0", ("--memory-gb", "0"))):
    rc, out = dmo(TMP / "r", "--code", "gadget4", "--write-only", *args)
    check(f"refused: {label}", rc != 0, out[-200:])

sys.exit(summary())
