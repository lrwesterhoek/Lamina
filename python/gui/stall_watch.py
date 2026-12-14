"""The freeze recorder, on with DTFE_GUI_STALLS=1 (Help > Show Slowdown Log): whenever the window's thread does not
get back to its event loop for longer than a threshold, a watcher thread writes what every Python thread is doing at that
moment to a log, with the last thing the user did before it, and how long the freeze lasted once it ends. It costs a
timer tick every 50 ms and a look at each input event."""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QTimer

THRESHOLD_S = 0.25          # a freeze: the window's thread away from its event loop this long
RESAMPLE_S = 1.0            # a long freeze: the stacks again every second (up to MAX_SAMPLES)
MAX_SAMPLES = 5
_INPUT = {QEvent.MouseButtonPress: "click", QEvent.MouseButtonDblClick: "double-click", QEvent.KeyPress: "key",
          QEvent.Wheel: "scroll"}


def default_log() -> Path:
    base = Path.home() / ("Library/Logs" if sys.platform == "darwin" else ".cache")
    return base / "Lamina-slowdowns.log"


def _describe(obj) -> str:
    """A widget in a few words: its class and its text or name, if any."""
    name = type(obj).__name__
    for attr in ("text", "currentText", "windowTitle", "objectName"):
        try:
            t = getattr(obj, attr)()
        except Exception:
            continue
        if isinstance(t, str) and t.strip():
            return f"{name} '{t.strip()[:40]}'"
    return name


class StallWatch(QObject):
    """Install with start(app); stop() ends it. The log is appended to (a header per session)."""

    def __init__(self, path: Path | None = None, threshold: float = THRESHOLD_S):
        super().__init__()
        self.path = Path(path) if path else default_log()
        self.threshold = float(threshold)
        self._beat = time.monotonic()
        self._last_input = "(nothing yet)"
        self._main_id = threading.main_thread().ident
        self._timer = None
        self._thread = None
        self._stop = threading.Event()
        self._app = None
        self.stalls = 0                 # freezes logged this session
        self.worst = 0.0                # the longest, in seconds

    # ---------------------------------------------------------------- the window's thread
    def start(self, app) -> None:
        if self._thread is not None:
            return
        self._app = app
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(f"\n=== Lamina session {time.strftime('%Y-%m-%d %H:%M:%S')}, pid {os.getpid()}, "
                    f"freezes over {self.threshold * 1000:.0f} ms ===\n")
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        app.installEventFilter(self)
        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, name="stall-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        if self._timer is not None:
            self._timer.stop()
        if self._app is not None:
            self._app.removeEventFilter(self)

    def running(self) -> bool:
        return self._thread is not None

    def _tick(self):
        self._beat = time.monotonic()

    def eventFilter(self, obj, ev):
        kind = _INPUT.get(ev.type())
        if kind is not None and obj is not None and obj.isWidgetType():
            if kind == "key":
                try:
                    kind = f"key {ev.text() or ev.key()}"
                except Exception:
                    pass
            self._last_input = f"{kind} on {_describe(obj)} at {time.strftime('%H:%M:%S')}"
        return False

    # ---------------------------------------------------------------- the watcher thread
    def _stacks(self) -> str:
        """Every Python thread's stack, the window's first."""
        frames = sys._current_frames()
        names = {t.ident: t.name for t in threading.enumerate()}
        order = sorted(frames, key=lambda i: (i != self._main_id, names.get(i, "")))
        out = []
        for ident in order:
            if names.get(ident) == "stall-watch":
                continue
            who = "WINDOW (main thread)" if ident == self._main_id else names.get(ident, f"thread {ident}")
            stack = "".join(traceback.format_stack(frames[ident])[-14:])
            out.append(f"--- {who}\n{stack}")
        return "".join(out)

    def _write(self, text: str) -> None:
        try:
            with open(self.path, "a") as f:
                f.write(text)
        except OSError:
            pass

    def _watch(self):
        in_stall, samples, next_sample, started = False, 0, 0.0, 0.0
        while not self._stop.wait(0.05):
            now = time.monotonic()
            gap = now - self._beat
            if gap > self.threshold:
                if not in_stall:
                    in_stall, samples, started = True, 0, self._beat
                    next_sample = now
                if samples < MAX_SAMPLES and now >= next_sample:
                    samples += 1
                    next_sample = now + RESAMPLE_S
                    self._write(f"\n[{time.strftime('%H:%M:%S')}] window frozen for {gap * 1000:.0f} ms so far "
                                f"(sample {samples}); last input: {self._last_input}\n{self._stacks()}")
            elif in_stall:
                took = self._beat - started
                self.stalls += 1
                self.worst = max(self.worst, took)
                self._write(f"[{time.strftime('%H:%M:%S')}] ... the freeze lasted {took * 1000:.0f} ms\n")
                in_stall = False
