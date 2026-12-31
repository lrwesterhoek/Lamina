"""The small boxes of particles that the engines' suites hold against stored grids (tests/_grids.py) and against the brute-force references.

Made with nothing but +, -, *, / and the raw numbers of the generator, which give the same bits on every machine: a sine of another
library moves a particle by its last digit, and a grid by more than the tolerance where a sheet is pressed together."""
import zlib

import h5py
import numpy as np

SIDE = 100.0


def wave(x, side=SIDE):
    """A smooth wave of one period in the box, 0 at its edges and middle, 1 and -1 at the quarters: two parabolas."""
    w = x / side - np.rint(x / side)
    return 8 * w - 16 * w * np.abs(w)


def bell(rng, shape):
    """Numbers of a bell curve of width 1 (twelve even ones added up)."""
    total = rng.random(shape)
    for _ in range(11):
        total = total + rng.random(shape)
    return total - 6


def lattice(n, side=SIDE, jitter=0.0, rng=None):
    """n^3 starts, half a spacing off the box's faces, each moved by up to 'jitter' spacings along an axis."""
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * side / n
    return q + (2 * rng.random(q.shape) - 1) * (jitter * side / n) if jitter else q


def folds(q, size=0.27, side=SIDE):
    """The displacement of crossed waves that fold the sheet, in units of the box: a long one along each axis, a short one across."""
    return side * size * (wave(q, side) + 0.35 * wave(2 * q[:, [1, 2, 0]] + side / 8, side))


def nearest(x, centres, side=SIDE):
    """For each point the nearest centre and the way from it, round the box."""
    away = x[:, None, :] - centres[None]
    away = away - side * np.rint(away / side)
    near = np.argmin(away[..., 0] * away[..., 0] + away[..., 1] * away[..., 1] + away[..., 2] * away[..., 2], 1)
    return near, away[np.arange(len(x)), near]


def length2(a):
    return a[:, 0] * a[:, 0] + a[:, 1] * a[:, 1] + a[:, 2] * a[:, 2]


# ---------------------------------------------------------------- PS-DTFE's: starts q, places x, velocities v, masses m, a scalar s
def sheet(name, n=20, size=0.27):
    """'folds': a jittered lattice of n^3 starts moved by crossed waves, up to some 20 streams. 'clumps': the same with balls of it pressed
    into cores smaller than a cell, hot ones, in a cold flow. 'lattice': exact lattice starts, whose tetrahedra are a choice among equals.
    'zoom': a zoom simulation, particles of an eighth of the mass at half the spacing in one part of the box. 'pairs': folds in which
    some particles share their start with another. size: of the waves; with fewer particles than 20^3 a smaller one, or tetrahedra get
    wider than half the box."""
    rng = np.random.Generator(np.random.PCG64([["folds", "clumps", "lattice", "zoom", "pairs"].index(name), n]))
    m = None
    if name == "zoom":
        coarse = n // 5 * 4

        def inside(k):          # (the block of 3/8 of the coarse lattice's cells a side that is finer: the starts of a lattice of k^3 in it)
            c = np.floor(lattice(k) * coarse / SIDE)
            return ((c >= 5 * coarse // 16) & (c < 11 * coarse // 16)).all(1)
        light, heavy = inside(2 * coarse), ~inside(coarse)
        q = np.concatenate([lattice(2 * coarse, jitter=0.25, rng=rng)[light], lattice(coarse, jitter=0.25, rng=rng)[heavy]])
        m = np.concatenate([np.full(light.sum(), 1.0), np.full(heavy.sum(), 8.0)])
    else:
        q = lattice(n, jitter=0.0 if name == "lattice" else 0.3, rng=rng)
    move = folds(q, size)
    x, v = q + move, np.array([250.0, -120.0, 60.0]) + 9.0 * move
    if name == "clumps":
        centres = SIDE * rng.random((9, 3))
        near, a = nearest(q, centres)
        inside = length2(a) < 13.0 ** 2
        x = np.where(inside[:, None], centres[near] + 0.03 * a + 0.05 * bell(rng, q.shape), q + 0.4 * move)
        v = np.array([900.0, -600.0, 300.0]) + 0.2 * move + np.where(inside[:, None], 300 * bell(rng, q.shape), 0.0)
    if name == "pairs":
        e, k = len(q) // 8, len(q) // 80
        q[e:e + k], q[7 * e] = q[3 * e:3 * e + k], q[7 * e - 1]
    s = 3 + wave(x[:, 0]) + 0.5 * wave(2 * x[:, 1])
    return clean(dict(q=q, x=x, v=v, s=s, m=m))


def odd(name, n=16):
    """Boxes that an even split of the box and a few spacings of padding do not do for. 'hole': no start within 0.3 of the box around its
    middle. 'holes': nine holes of 3.4 to 4 spacings at the middle and near corners of the box's eighths. 'heavy': light particles on a lattice in an eighth of the
    box, 56 heavy ones on a lattice around it. 'cluster': all starts in a cube of 0.06 of the box, the places spread over it. 'long':
    particles moved by up to 0.3 of the box at random. 'row': eight pairs that share a start, their places apart. 'plane': all starts at
    one z. 'point': all places in a ball of 1e-4 of the box. 'far': starts three boxes away. 'tiny': masses of 1e-30. 'far apart':
    neighbours along x moved by 0.45 of the box one way and the other"""
    names = ["hole", "holes", "heavy", "cluster", "long", "row", "plane", "point", "far", "tiny", "far apart"]
    rng = np.random.Generator(np.random.PCG64([20 + names.index(name), n]))
    q, m = lattice(n, jitter=0.3, rng=rng), None
    if name == "hole":
        q = q[length2(q - SIDE / 2) > (0.3 * SIDE) ** 2]
    if name == "holes":
        for i, c in enumerate([(50.0, 50.0, 50.0), *(np.array(k) * 50.0 + (3.0, -2.0, 1.0) for k in np.ndindex(2, 2, 2))]):
            away = q - c
            q = q[length2(away - SIDE * np.rint(away / SIDE)) > ((3.4 + 0.2 * (i % 4)) * SIDE / n) ** 2]
    if name == "heavy":
        light, heavy = 25 + lattice(n, jitter=0.2, rng=rng) / 2, lattice(4, jitter=0.1, rng=rng)
        heavy = heavy[(np.abs(heavy - SIDE / 2) > SIDE / 4).any(1)]
        q, m = np.concatenate([light, heavy]), np.concatenate([np.ones(len(light)), np.full(len(heavy), float((n // 2) ** 3))])
    if name == "cluster":
        q = 22 + 0.06 * q
    move = folds(q, 0.08)
    x = q + move
    if name == "cluster":
        x = (q - 22) / 0.06
        x = x + folds(x, 0.08)
    if name == "long":
        x = q + 0.6 * SIDE * (rng.random(q.shape) - 0.5)
    if name == "row":
        q[8:16] = q[24:32]
    if name == "plane":
        q[:, 2] = 50
    if name == "point":
        x = SIDE / 2 + 0.1 + 0.01 * (rng.random(q.shape) - 0.5)
    if name == "tiny":
        m = np.full(len(q), 1e-30)
    if name == "far apart":
        x = q.copy()
        x[:, 0] += np.where(np.floor(q[:, 0] / SIDE * n) % 2, 0.45, -0.45) * SIDE
    box = clean(dict(q=q, x=x, v=np.array([250.0, -120.0, 60.0]) + 9.0 * move, s=np.ones(len(q)), m=m))
    if name == "far":
        box["q"] = box["q"] + np.float32(3 * SIDE)
    return box


def core(n=20):
    """Gentle folds with a ball of 13 on a side of the box's middle pressed into a hot core of 5e-4 around it: next to no volume, and
    needles from there to the particles outside, across which the velocity changes as much as in the core"""
    rng = np.random.Generator(np.random.PCG64([5, n]))
    q = lattice(n, jitter=0.3, rng=rng)
    move = folds(q, 0.05)
    x, v = q + move, 9.0 * move + 30 * bell(rng, q.shape)
    inside = length2(q - SIDE / 2) < 13.0 ** 2
    x = np.where(inside[:, None], SIDE / 2 + 3e-4 * bell(rng, q.shape), x)
    return clean(dict(q=q, x=x, v=v, s=np.ones(len(q)), m=None))


def calm(n=20):
    """Folds with a clump of 9 across around the box's middle that moves at up to some 4000: a corner far from it is a calm single sheet"""
    rng = np.random.Generator(np.random.PCG64([6, n]))
    q = lattice(n, jitter=0.3, rng=rng)
    move = folds(q, 0.06)
    hot = length2(q - SIDE / 2) < 9.0 ** 2
    return clean(dict(q=q, x=q + move, v=9.0 * move + np.where(hot[:, None], 1200 * bell(rng, q.shape), 0.0), s=np.ones(len(q)), m=None))


def walls(n, size, along=0, jitter=0.0):
    """Lattice starts moved along one axis alone, by a wave of 'size' of the box: a sheet folded into flat walls, whose fields change along
    that axis alone where nothing is jittered (_ps_moments_ref.along_x)"""
    q = lattice(n, jitter=jitter, rng=np.random.Generator(np.random.PCG64([9, n])))
    move = np.zeros_like(q)
    move[:, along] = SIDE * size * wave(q[:, along])
    v = np.array([250.0, -120.0, 60.0]) + move[:, [along]] * np.array([9.0, 4.5, -3.0])
    return clean(dict(q=q, x=q + move, v=v, s=np.ones(len(q)), m=None))


# ---------------------------------------------------------------- standard DTFE's: no starts
def points(name, n=None):
    """'poisson': points thrown at random, of unequal mass. 'clumps': three in four of them in dense clumps in an almost empty box.
    'lattice': n^3 on a lattice, whose tetrahedra are a choice among equals. 'slab': a box of three different sides. 'few 8', 'few 20',
    'few 21': that many a side, at random. n: other than some 12000 points."""
    kind, *number = name.split()
    rng = np.random.Generator(np.random.PCG64([100 + ["poisson", "clumps", "lattice", "slab", "few"].index(kind), *map(int, number)]))
    side, m, n = np.full(3, SIDE), None, n or (int(number[0]) ** 3 if number else 24 if kind == "lattice" else 12000)
    if kind == "clumps":
        c, many = SIDE * rng.random((12, 3)), n * 3 // 4
        far = rng.random((many, 1))
        x = np.concatenate([c[(12 * rng.random(many)).astype(int)] + bell(rng, (many, 3)) * 0.02 / (0.004 + far * far), side * rng.random((n - many, 3))])
    elif kind == "lattice":
        x = lattice(n) - SIDE / n / 2
    else:
        if kind == "slab":
            side = np.array([100.0, 60.0, 37.0])
        x = side * rng.random((n, 3))
    if kind == "poisson":
        m = 0.5 + 1.5 * rng.random(n)
    v = np.array([250.0, -120.0, 60.0]) + 100 * wave(x[:, [1, 2, 0]], side[[1, 2, 0]]) + 30 * wave(2 * x, side)
    s = 3 + wave(x[:, 0], side[0]) + 0.5 * wave(2 * x[:, 1], side[1])
    return clean(dict(x=x, v=v, s=s, m=m, side=side))


def clean(box):
    """As the snapshot will have it: 32-bit numbers, the places in the box."""
    side = box.setdefault("side", np.full(3, SIDE)).astype("f4")
    for key in ("q", "x"):
        if key in box:
            box[key] = np.mod(box[key], box["side"]).astype("f4")
            box[key][box[key] >= side] = 0
    box["v"], box["s"] = box["v"].astype("f4"), box["s"].astype("f4")
    box["m"] = np.ones(len(box["x"]), "f4") if box["m"] is None else box["m"].astype("f4")
    return box


def mark(box):
    """A box's checksum: a stored grid is of that box and no other."""
    crc = 0
    for key in sorted(box):
        crc = zlib.crc32(np.ascontiguousarray(box[key]).tobytes(), crc)
    return crc


def write(path, box, **more):
    """A Gadget snapshot of it (lengths in Mpc). Two masses are two types of particles, 1 and 2, as a zoom simulation has them; more kinds
    of mass stand particle by particle. 'more': other attributes of the header."""
    m = box["m"]
    kinds = np.unique(m)
    blocks = [np.flatnonzero(m == w) for w in kinds] if len(kinds) < 3 else [np.arange(len(m))]
    count, table = np.zeros(6, np.int64), np.zeros(6)
    for t, k in enumerate(blocks, 1):
        count[t] = len(k)
        table[t] = m[k[0]] if len(kinds) < 3 else 0
    with h5py.File(path, "w") as f:
        head = f.create_group("Header").attrs
        for key, value in dict(NumPart_ThisFile=count, NumPart_Total=count, NumPart_Total_HighWord=0 * count, MassTable=table, Time=1.0, Redshift=0.0,
                               BoxSize=float(box["side"][0]), NumFilesPerSnapshot=1, Omega0=0.3, OmegaLambda=0.7, HubbleParam=0.7, **more).items():
            head[key] = value
        for t, k in enumerate(blocks, 1):
            g = f.create_group(f"PartType{t}")
            for name, key in (("Coordinates", "x"), ("InitialCoordinates", "q"), ("Velocities", "v"), ("Tracer", "s")):
                if key in box:
                    g[name] = box[key][k]
            g["ParticleIDs"] = (k + 1).astype(np.uint64)
            if len(kinds) > 2:
                g["Masses"] = m[k]
    return path
