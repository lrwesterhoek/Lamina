"""The same through the app's own way (lamina-app --dump-setup, the programs page): a PS-DTFE older than 3 s is looked at."""
import json, os, subprocess, sys, tempfile, threading, time
import psutil
sys.argv = sys.argv[:1]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hang.py")).read().split('print("cdb:"')[0])
d = tempfile.mkdtemp()
req = os.path.join(d, "setup.json")
json.dump({"name": "x", "data_root": "", "pages": [0, 1]}, open(req, "w"))
env = {**os.environ, "LAMINA_REPO": os.getcwd().replace("\\", "/"), "PYTHON": "python", "LAMINA_DEBUG_CAPTURE": "1", "QT_QPA_PLATFORM": "offscreen", "HOME": d}
for i in range(20):
    t = time.time()
    p = subprocess.Popen([os.path.abspath("lamina-app"), "--dump-setup", req], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    out = []
    th = threading.Thread(target=lambda: out.extend(p.stderr))
    th.start()
    seen = set()
    while p.poll() is None:
        time.sleep(0.5)
        try:
            for c in psutil.Process(p.pid).children(recursive=True):
                if "DTFE" in c.name() and time.time() - c.create_time() > 3 and c.pid not in seen:
                    seen.add(c.pid)
                    print("still there:", c.name(), c.pid, "parent", c.ppid(), [x.name() for x in c.children()], flush=True)
                    stacks(c.pid, "app")
        except psutil.Error:
            pass
    th.join()
    bad = [l.strip() for l in out if "timed out" in l]
    print(f"app run {i}: {time.time() - t:.1f} s, {len(bad)} timed out", *bad, sep="\n    ", flush=True)
