"""The app's own filler of crowded lines (src/app/stroke_fill.cc: contours, particle paths) against Qt's painter:
the same pixels for random lines, drawn one by one and as one outline, on one thread and on several.
Usage:  python3 tests/py_lamina_strokes_test.py      (exit 0 = pass; needs ./lamina-app)"""
import json
import os
import site
import subprocess
import tempfile
from pathlib import Path

from _harness import REPO, Skip, check, summary

APP = Path(os.environ.get("LAMINA_APP_BIN") or REPO / "lamina-app")


def t_strokes():
    if not APP.exists():
        raise Skip("no ./lamina-app here")
    with tempfile.TemporaryDirectory(prefix="lamina_strokes_") as home:
        pr = subprocess.run([str(APP), "--stroke-check", "20000"], capture_output=True, text=True, timeout=600,
                            env={**os.environ, "HOME": home, "PYTHONUSERBASE": site.getuserbase(), "QT_QPA_PLATFORM": "offscreen"})
    assert pr.returncode == 0, pr.stderr[-800:]
    out = json.loads(pr.stdout.strip().splitlines()[-1])
    assert out["threads"]["pictures"] == 20000, out
    assert out["threads"]["differ"] == 0, out["threads"]
    assert out["clips"]["pictures"] == 20000 and out["clips"]["differ"] <= 10, out["clips"]      # (the pixels a clip leaves open)
    assert out["part"]["differ"] <= 10 and out["part"]["worst"] <= 8, out["part"]     # (lines cut off outside a window)
    # (0 with Qt 6.10; an outline's coordinates are rounded to 1/64 of a pixel, so another Qt could round one the other way)
    for how in ("each", "together", "dashed"):
        o = out[how]
        assert o["pictures"] > 4000 and o["differ"] <= 10 and o["worst"] <= 8, (how, o)
    return ", ".join(f"{how}: {out[how]['differ']} of {out[how]['pictures']} pictures differ" for how in ("each", "together", "dashed"))


check("random lines: the pixels of Qt's painter", t_strokes)
raise SystemExit(summary())
