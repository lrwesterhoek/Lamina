"""What lamina answers: commands, settings, planes, numbers as stored answers, tests/golden/answers/<suite>.json. The answers
were taken while the launcher that lamina replaced (in Python) gave the same ones, or the plain sums that stood beside them.

A suite makes one Answers and holds what lamina says against it (answers.hold) in functions of their own (answers.check). The
keys, --write, tests/write_app_golden.sh and the tokens for the machine's folders are _app_golden.py's.

An array of numbers is stored as [shape, checksum of its NaN and infinite places, least, greatest, sum with a weight for each
place]: any other value or order shows, the last digits of another processor do not. packed: a file that would be megabytes,
through xz. A picture is stored as its size and the mean colour of each of 24 x 24 parts (answers.picture). To see what a
commit changed in a packed file:
    git config diff.xz.textconv 'xz -dc'          (once a clone; .gitattributes names the files)"""
import base64
import json
import lzma
import math
from fnmatch import fnmatch
from itertools import islice
from pathlib import Path

from _app_golden import AppGolden
from _harness import REPO

FOLDER = REPO / "tests" / "golden" / "answers"
DIGITS = 12                 # of a stored number
LONG = 24                   # numbers: a longer list is stored as an array's checks
MARK = "array"
NOTES = ("*@*_stamp", "*@made_from", "*@created")      # of a table: the times and sizes of the files it was made from
COMMANDS = "the stored commands are those of Linux and macOS"
# Numbers that hang on the machine's rounding, for hold's and table's loose. R_eff is the cube root of a volume in 32 bits, and maths
# libraries differ in its last place. The shapes under --python's rules come from a Fourier transform in 32 bits, whose rounding is
# another one on each processor: one unit in the last place of the density moves them by 1e-5 to 1e-3.
R_EFF = {"*r_eff*": (1e-6, 1e-9)}
SHAPE = (3e-3, 5e-4)


def shapes(*names):
    """hold's loose for R_eff and the shapes of these names under --python's rules."""
    return {name: SHAPE for name in ("*r_eff*", *names)}


class Answers(AppGolden):
    def __init__(self, suite, tmp, packed=False, subs=(), mask=()):
        self.packed = packed
        super().__init__(suite, tmp, [(Path(tmp).as_posix(), "<TMP>"), *subs], mask, folder=FOLDER, ending=".json.xz" if packed else ".json")

    def check(self, name, fn, windows=None, **kw):
        super().check(name, fn, windows=windows, **kw)

    def hold(self, key, got, tol=1e-9, loose=None):
        """Hold an answer against the stored one: numbers within tol of their size (of an array's largest), the rest exactly. loose:
        {a pattern of names: (tol, absolute limit)} for the entries of a dictionary whose numbers hang on the machine's rounding."""
        got = self.stored(got)
        assert key not in self.got, f"two cases share the key {key!r}"
        self.got[key] = got
        if self.write and key not in self.want:
            return
        assert key in self.want, f"{key!r} is not in {self.path.name} ({self.how()})"
        other = list(islice(differences(self.want[key], got, tol, loose=loose), 4))
        if not other:
            self.got[key] = self.want[key]                    # (the last digits of the machine that wrote it stay)
        assert self.write or not other, f"{key}: other answers ({self.how()}):" + "".join(
            f"\n    {path.removeprefix('.') or 'all of it'}: {short(b)}, stored {short(a)}" for path, a, b in other)

    def table(self, key, path, but=(), loose=None):
        """Hold a file of tables that lamina wrote (HDF5): each array and attribute, those of 32-bit numbers within 1e-6. Left out
        are the notes of files' times and sizes, and the names that match one of but. loose: as hold's."""
        import h5py
        parts = {}

        def add(name, x):
            if isinstance(x, h5py.Dataset):
                parts[name] = x.asstr()[()] if h5py.check_string_dtype(x.dtype) else x[()]
            parts.update({f"{name}@{k}": v for k, v in x.attrs.items()})
        with h5py.File(path, "r") as f:
            add("", f)
            f.visititems(add)
        parts = {k: v for k, v in parts.items() if not any(fnmatch(k, b) for b in (*NOTES, *but))}
        coarse = {k: v for k, v in parts.items() if getattr(v, "dtype", None) == "float32"}
        self.hold(key, {k: v for k, v in parts.items() if k not in coarse}, loose={**R_EFF, **(loose or {})})
        if coarse:
            self.hold(f"{key}, 32-bit numbers", coarse, 1e-6, loose)

    def picture(self, key, path, size=4, mean=1.5, most=16):
        """Hold a picture against the stored one: its width and height within size pixels, the parts' colours (0-255) within mean
        on average and most at the worst: another Qt or DejaVu moves the edges of lines and letters, no part of a figure."""
        got = small_copy(path)
        want = self.want.get(key)
        if want and max(abs(a - b) for a, b in zip(got["size"], want["size"])) <= size:
            off = colours_off(got, want)
            if off.mean() <= mean and off.max() <= most:
                got = want
            else:
                key_says = f"{key}: another picture, its parts' colours {off.mean():.1f} apart on average and {off.max():.0f} at the worst"
                assert self.write, f"{key_says} ({self.how()})"
        self.hold(key, got)

    def stored(self, x):
        if isinstance(x, str):
            return self.norm(x)
        if isinstance(x, dict):
            return {self.norm(str(k)): self.stored(v) for k, v in x.items()}
        if hasattr(x, "tolist"):                              # (numpy's)
            return self.stored(x.tolist()) if x.ndim == 0 or x.size <= LONG else checks(x)
        if isinstance(x, (list, tuple)):
            return checks(x) if len(x) > LONG and all(map(is_number, x)) else [self.stored(v) for v in x]
        if isinstance(x, float):
            return round_off(x)
        return x if x is None or isinstance(x, (bool, int)) else self.norm(str(x))

    def real(self, x):
        """A stored input as this machine has it: its own temporary folder and clone."""
        text = json.dumps(x)
        for token, folder in (("<TMP>", self.tmp), ("<REPO>", REPO)):
            text = text.replace(token, json.dumps(str(folder))[1:-1])
        return json.loads(text)

    def read(self):
        if not self.path.is_file():
            return {}
        return json.loads(lzma.decompress(self.path.read_bytes()) if self.packed else self.path.read_bytes())

    def dump(self, out):
        text = dumps(out) + "\n"
        self.path.write_bytes(lzma.compress(text.encode(), preset=9) if self.packed else text.encode())
        both = [k for k in out if k in self.want]
        changed = [f"{path.removeprefix('.')}: {short(a)} -> {short(b)}"
                   for path, a, b in differences({k: self.want[k] for k in both}, {k: out[k] for k in both}, 1e-9)]
        for line in changed[:200] + [f"{k}: added" for k in out if k not in both] + [f"{k}: gone" for k in self.want if k not in out]:
            print("          " + line)
        print(f"        {len(changed)} of the answers that were there changed")


def small_copy(path):
    """A picture's size and the mean colour of each of its 24 x 24 parts, transparent places white."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    a = np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, "white"), im))[..., :3].astype(float)
    rows, cols = (np.linspace(0, n, 25).astype(int) for n in a.shape[:2])
    parts = [a[r0:r1, c0:c1].mean((0, 1)) for r0, r1 in zip(rows, rows[1:]) for c0, c1 in zip(cols, cols[1:])]
    return {"size": list(im.size), "parts": base64.b64encode(np.round(parts).astype(np.uint8).tobytes()).decode()}


def colours_off(a, b):
    import numpy as np
    a, b = (np.frombuffer(base64.b64decode(x["parts"]), np.uint8).astype(int) for x in (a, b))
    return np.abs(a - b)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) or isinstance(v, str) and v in ("nan", "inf", "-inf")


def round_off(v):
    return str(v) if not math.isfinite(v) else float(f"{v:.{DIGITS}g}")


def checks(a):
    """An array's shape, the checksum of its places without a finite value, its least and greatest value, its weighted sum."""
    import numpy as np
    a = np.asarray(a)
    a = a.astype(float) if a.dtype.kind in "OUS" else a
    v = a.ravel()
    if v.dtype.kind in "iub":
        return [MARK, list(a.shape), 0, int(v.min()), int(v.max()), int((v.astype(np.int64) * (1 + np.arange(v.size) * 7919 % 1009)).sum())]
    v = v.astype(float)
    none = np.isnan(v) * 1 + np.isposinf(v) * 2 + np.isneginf(v) * 3
    v = np.where(none > 0, 0.0, v)
    weight = 1 + np.modf(np.arange(v.size) * 0.6180339887498949)[0]
    return [MARK, list(a.shape), int((none * (1 + np.arange(v.size))).sum()), *map(round_off, map(float, (v.min(), v.max(), (v * weight).sum())))]


def digest(parts):
    """One number for an answer of many small parts: every number of a part over the part's largest, that largest's logarithm and
    the places without a finite value, each with a weight for its place."""
    import numpy as np
    out = []
    for part in parts:
        v = np.asarray(part, dtype=float).ravel()
        none = np.isnan(v) * 1. + np.isposinf(v) * 2 + np.isneginf(v) * 3
        v = np.where(none > 0, 0.0, v)
        big = float(np.abs(v).max(initial=0.0))
        out += [np.float64(v.size), v / (big or 1.0), math.log(big or 1.0), none[none > 0], np.flatnonzero(none).astype(float)]
    v = np.concatenate([np.atleast_1d(x) for x in out]) if out else np.zeros(1)
    return float((v * (1 + np.modf(np.arange(v.size) * 0.6180339887498949)[0])).sum())


def differences(a, b, tol, path="", least=1e-15, loose=None):
    """(path, stored, now) of each place where two stored answers differ: numbers by more than tol of their size and more than least
    (1e-15: a zero that another processor's rounding leaves)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b) and sorted(a) == sorted(b):
            yield path + " (the order of the keys)", list(a), list(b)
        for k in [*a, *(k for k in b if k not in a)]:
            if k in a and k in b:
                rel, low = next((v for name, v in reversed((loose or {}).items()) if fnmatch(k, name)), (tol, least))
                yield from differences(a[k], b[k], rel, f"{path}.{k}", low)
            else:
                yield f"{path}.{k}", a.get(k, "<nothing>"), b.get(k, "<nothing>")
    elif isinstance(a, list) and isinstance(b, list):
        if a[:1] == [MARK] == b[:1] and len(a) == len(b) == 6:
            n, size = math.prod(b[1]), max(abs(v) for v in (*a[3:5], *b[3:5]))
            if a[1:3] != b[1:3] or any(abs(x - y) > max(tol * size, least) * k for x, y, k in zip(a[3:], b[3:], (1, 1, n))):
                yield path, a, b
        elif len(a) != len(b):
            yield path + " (length)", a, b
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from differences(x, y, tol, f"{path}[{i}]", least)
    elif is_number(a) and is_number(b) and not isinstance(a, str) and not isinstance(b, str):
        if not (a == b or math.isclose(a, b, rel_tol=tol, abs_tol=least)):
            yield path, a, b
    elif a != b or isinstance(a, bool) != isinstance(b, bool):
        yield path, a, b


def short(x, n=300):
    text = json.dumps(x, ensure_ascii=False)
    return text if len(text) <= n else text[:n] + "..."


def dumps(x, pad=""):
    """JSON with a line for whatever fits in one."""
    text = json.dumps(x, ensure_ascii=False)
    if not isinstance(x, (dict, list)) or len(text) + len(pad) <= 160:
        return text
    more = pad + " "
    if isinstance(x, dict):
        return "{\n" + ",\n".join(f"{more}{json.dumps(k, ensure_ascii=False)}: {dumps(v, more)}" for k, v in x.items()) + f"\n{pad}}}"
    return "[\n" + ",\n".join(more + dumps(v, more) for v in x) + f"\n{pad}]"
