"""RENDER-AHEAD for slice stacks in Explore: while a stack's plane is shown, background threads read and colour its
neighbours along the axis shown -- first in the direction the slices were last stepped, as many on each side as fit
in a quarter of the computer's memory (reach: 72 a side of 4096^2 planes on 64 GB) -- and keep them, so the next
steps (the slider, the spin box, the arrow keys) are drawn at once instead of reading and colouring a 4096^2 plane.
The planes kept are exactly what the slice worker would make for the same request (the same function makes them); a
change of field, colour map, scale, smoothing or contours starts a new window, the old one goes. Only stacks: a
grid's slices come from its cube cache already."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict

import numpy as np

import explore_stack as XS


def _env(name: str, default, kind=float):
    """A setting from the environment (DTFE_STACK_AHEAD, DTFE_STACK_WORKERS, DTFE_STACK_RAM_SHARE), else 'default'."""
    try:
        v = kind(os.environ[name])
        return v if v > 0 else default
    except (KeyError, ValueError):
        return default


# The window is as wide as the memory allows: as many planes on each side of the one shown as fit in the budget
# (a 4096^2 plane: ~117 MB with its colours, so 72 a side in 16 GiB), at most AHEAD a side.
AHEAD = _env("DTFE_STACK_AHEAD", 256, int)  # planes kept ready on each side of the one shown, at most
FIRST = 16                    # ... before the first plane says how large they are
WORKERS = _env("DTFE_STACK_WORKERS", 4, int)     # threads making them (a read, then mostly numpy without the GIL)
BUDGET = 24e9                 # bytes of planes kept
RAM_SHARE = _env("DTFE_STACK_RAM_SHARE", 0.25)   # ... at most this share of the computer's memory
SKIP = ("progress", "output", "index")      # request entries that do not change the picture (index: from stack_index)


def _norm(v):
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, (tuple, list)):
        return tuple(_norm(x) for x in v)
    return repr(v)


def family(req: dict):
    """The request without its place along the axis (the planes of one window share it), or None if it is not a
    stack's plane that can be kept: a stack, no comparison."""
    if not isinstance(req, dict) or not XS.is_stack(req.get("pts")) or req.get("stack_index") is None \
            or req.get("compare") is not None:
        return None
    try:
        done = int(XS.open_stack(req["pts"]).done().sum())     # a stack still being written: its planes change
    except (OSError, ValueError, KeyError):
        return None
    o = req.get("output")
    items = tuple((k, _norm(req[k])) for k in sorted(req) if k not in SKIP and k != "stack_index")
    return (str(getattr(o, "root", o)), done) + items


def _bytes(res: dict) -> int:
    n = 0
    for k in ("rgb", "plane"):
        a = res.get(k)
        n += int(getattr(a, "nbytes", 0))
    return n


class Ahead:
    """The planes kept and the thread that makes them. render(req) -> the slice worker's result dict (raises on a
    plane it cannot make)."""

    def __init__(self, render, ahead: int = AHEAD, budget: float = BUDGET, workers: int = WORKERS):
        self._render = render
        self.ahead = int(ahead)
        self.workers = max(1, int(workers))
        try:
            import grids as G
            budget = min(float(budget), RAM_SHARE * G.machine_ram_bytes())
        except Exception:
            pass
        self.budget = float(budget)
        self._cv = threading.Condition(threading.RLock())     # (re-entrant: _keep inside a held section)
        self._kept: OrderedDict = OrderedDict()   # (family, index) -> (result, bytes)
        self._failed: set = set()                  # (family, index) that could not be made (unwritten slices)
        self._total = 0
        self._target = None                        # (generation, family, index, request, direction)
        self._gen = 0
        self._last = None                          # (family, index) of the last plane asked for
        self._making = set()                       # (family, index) the threads are making now
        self._threads = []
        self._plane_bytes = 0                      # the size of the last plane kept: how many fit (reach)
        self.made = 0                              # planes made ahead (for tests and the curious)
        self.hits = 0                              # planes served from the window

    # ---------------------------------------------------------------- the slice worker's side
    def take(self, req: dict):
        """The kept result for this request (its 'request' set to 'req'), waiting for it if the thread is making it
        right now; None if it is not kept."""
        fam = family(req)
        if fam is None:
            return None
        key = (fam, int(req["stack_index"]))
        with self._cv:
            while key in self._making:
                self._cv.wait(0.05)
            hit = self._kept.get(key)
            if hit is None:
                return None
            self._kept.move_to_end(key)
            self.hits += 1
            return dict(hit[0], request=req)

    def ready(self, req: dict) -> bool:
        """Whether this request's plane is kept (drawn at once: no quick preview needed)."""
        fam = family(req)
        if fam is None:
            return False
        with self._cv:
            return (fam, int(req["stack_index"])) in self._kept

    def make(self, req: dict, render):
        """The slice worker's plane: from the window (waiting for it if a worker is making it), else made with
        render(req) and kept -- marked as being made meanwhile, so that no worker makes it too."""
        fam = family(req)
        if fam is None:
            return render(req)
        key = (fam, int(req["stack_index"]))
        with self._cv:
            while key in self._making:
                self._cv.wait(0.05)
            hit = self._kept.get(key)
            if hit is not None:
                self._kept.move_to_end(key)
                self.hits += 1
                return dict(hit[0], request=req)
            self._making.add(key)
        res = None
        try:
            res = render(req)
            return res
        finally:
            with self._cv:
                if res is not None:
                    self._keep(key, res)
                self._making.discard(key)
                self._cv.notify_all()

    def put(self, req: dict, res: dict) -> None:
        fam = family(req)
        if fam is not None:
            self._keep((fam, int(req["stack_index"])), res)

    def want(self, req: dict) -> None:
        """The plane of 'req' is shown: make its neighbours (the direction from the last plane asked for first)."""
        fam = family(req)
        if fam is None:
            return
        k = int(req["stack_index"])
        with self._cv:
            last = self._last
            if last is not None and last == (fam, k) and self._target is not None and self._target[1] == fam:
                return                                 # (asked again for the plane shown: the window stands)
            d = 0 if last is None or last[0] != fam else (1 if k > last[1] else -1)
            self._last = (fam, k)
            for key in [key for key in self._kept if key[0] != fam]:     # another field, map, scale: a new window
                self._drop(key)
            self._failed = {key for key in self._failed if key[0] == fam}
            self._gen += 1
            self._target = (self._gen, fam, k, dict(req), d)
            self._threads = [t for t in self._threads if t.is_alive()]
            while len(self._threads) < self.workers:
                t = threading.Thread(target=self._run, name=f"stack-ahead-{len(self._threads)}", daemon=True)
                self._threads.append(t)
                t.start()
            self._cv.notify_all()

    def clear(self) -> None:
        with self._cv:
            self._gen += 1
            self._target = self._last = None
            self._kept.clear()
            self._failed.clear()
            self._total = 0
            self._plane_bytes = 0
            self._cv.notify_all()

    # ---------------------------------------------------------------- the window
    def reach(self) -> int:
        """Planes kept on each side of the one shown: as many as fit in the budget with it (so that a plane made
        never pushes out another of the window, to be made again), at most 'ahead'."""
        nb = self._plane_bytes
        if nb <= 0:
            return min(self.ahead, FIRST)
        return max(1, min(self.ahead, (int(self.budget // nb) - 1) // 2))

    def offsets(self, d: int) -> list:
        """The order the neighbours are made in: the stepping direction's first."""
        near = list(range(1, self.reach() + 1))
        if d > 0:
            return near + [-j for j in near]
        if d < 0:
            return [-j for j in near] + near
        return [s * j for j in near for s in (1, -1)]

    def _drop(self, key) -> None:
        hit = self._kept.pop(key, None)
        if hit is not None:
            self._total -= hit[1]

    def _keep(self, key, res: dict) -> None:
        nb = _bytes(res)
        with self._cv:
            self._drop(key)
            self._kept[key] = (res, nb)
            self._total += nb
            self._plane_bytes = nb
            cur = self._last
            while self._total > self.budget and len(self._kept) > 1:  # the farthest from the plane shown goes first
                far = max(self._kept, key=lambda q: (cur is None or q[0] != cur[0],
                                                     abs(q[1] - cur[1]) if cur is not None and q[0] == cur[0] else 0))
                if far == key and cur is not None and abs(key[1] - cur[1]) <= 1:
                    break
                self._drop(far)
            self._cv.notify_all()

    def _in_window(self, key) -> bool:
        """Whether a plane is still wanted: of the window shown now, within reach() of its plane."""
        t = self._target
        return t is not None and key[0] == t[1] and abs(key[1] - t[2]) <= self.reach()

    def _next(self):
        """(the target, the next plane to make) or (target, None): the window's nearest plane neither kept nor being
        made. Called with the lock held."""
        t = self._target
        if t is None:
            return None, None
        gen, fam, k, req, d = t
        try:
            n = XS.cells(req["pts"], req["axis"])
        except (OSError, ValueError, KeyError):
            return t, None
        for off in self.offsets(d):
            j = k + off
            if 0 <= j < n and (fam, j) not in self._kept and (fam, j) not in self._making \
                    and (fam, j) not in self._failed:
                return t, (fam, j)
        return t, None

    def _run(self) -> None:
        """One worker: the window's nearest missing plane, again and again; asleep while the window is full."""
        while True:
            with self._cv:
                while True:
                    t, key = self._next()
                    if key is not None:
                        break
                    self._cv.wait()
                self._making.add(key)
                gen, fam, k, req, d = t
            res = None
            try:
                r = dict(req, stack_index=key[1], progress=None)
                try:
                    r["index"] = XS.grid_index(req["output"], req["pts"], key[1], req["axis"])
                except Exception:
                    pass
                res = self._render(r)
            except Exception:                          # an unwritten slice, a vanished disk: not kept, not again
                with self._cv:
                    self._failed.add(key)
            with self._cv:                             # (one hold: no other worker takes it up in between)
                if res is not None and self._in_window(key):     # (a step meanwhile: kept if still near)
                    self._keep(key, res)
                    self.made += 1
                self._making.discard(key)
                self._cv.notify_all()
