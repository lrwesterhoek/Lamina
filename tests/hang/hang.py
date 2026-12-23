"""Why a short run of PS-DTFE sometimes does not end on Windows: starts it many times, alone and in pairs, as the app does,
and prints the stacks of one that is still there after 3 s."""
import ctypes, glob, os, subprocess, sys, time
import psutil

CDB = (glob.glob("C:/Program Files*/Windows Kits/10/Debuggers/x64/cdb.exe") or [None])[0]
SYM = "srv*C:\\sym*https://msdl.microsoft.com/download/symbols"
NOWIN = 0x08000000
left = {}
bad = [0]


def stacks(pid, why, most=2):
    left[why] = left.get(why, most) - 1
    if left[why] < 0:
        return
    print(f"---- stacks of {pid} ({why})", flush=True)
    try:
        p = psutil.Process(pid)
        print("threads", p.num_threads(), "status", p.status(), "cpu", p.cpu_times(), "handles", p.num_handles(), flush=True)
    except psutil.Error as e:
        print("psutil:", e)
    if CDB:
        try:
            r = subprocess.run([CDB, "-pv", "-p", str(pid), "-y", SYM, "-c", "lm; ~*kn 40; !locks; q"], capture_output=True, text=True,
                               errors="replace", timeout=120)
            print("\n".join(l for l in r.stdout.splitlines() if l.strip())[-14000:], flush=True)
        except subprocess.TimeoutExpired:
            print("cdb: no answer")
    try:
        r = subprocess.run(["gdb", "-p", str(pid), "-batch", "-ex", "info threads", "-ex", "thread apply all bt 40"], capture_output=True,
                           text=True, errors="replace", timeout=60)
        print((r.stdout + r.stderr)[-9000:], flush=True)
    except (subprocess.TimeoutExpired, OSError) as e:
        print("gdb:", type(e).__name__)


def loop(exe, arg, pair, rounds, label):
    hung = n = 0
    slow = 0.0
    for _ in range(rounds):
        ps = [subprocess.Popen([exe, arg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=NOWIN)
              for _ in range(pair)]
        t = time.time()
        for p in ps:
            n += 1
            try:
                p.wait(max(0.1, 3 - (time.time() - t)))
                slow = max(slow, time.time() - t)
            except subprocess.TimeoutExpired:
                hung += 1
                stacks(p.pid, label)
                p.kill()
            p.wait()
        if hung > 25:
            break
    bad[0] += hung
    print(f"RATE {label} {arg} x{pair}: {hung} of {n} did not end, slowest that did {slow:.2f} s", flush=True)


print("cdb:", CDB, " cpus:", os.cpu_count(), flush=True)
for exe in sys.argv[1:]:
    exe = os.path.abspath(exe)
    name = os.path.basename(exe)
    subprocess.run([exe, "--version"], capture_output=True, timeout=300)       # (the virus scan of the first start)
    for pair, rounds in ((1, 100), (2, 150), (4, 50)):
        loop(exe, "--version", pair, rounds, name)
    loop(exe, "--help", 2, 30, name)
sys.exit(bad[0] > 0)
