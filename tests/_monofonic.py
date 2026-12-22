"""A stand-in for monofonIC, for the suites that run 'lamina twin' and 'lamina box-set' from the seed: it reads the same
settings file and writes the same Gadget HDF5 initial conditions, a Gaussian field of the seed in the Zel'dovich
approximation (P(k) ~ k^-2.4 with a cut, a linear rms of about 2 today; no transfer function, none of TNG's phases)."""
import sys

SCRIPT = '''
import sys, h5py, numpy as np
c = dict([s.strip() for s in l.split("#")[0].split("=", 1)] for l in open(sys.argv[1]) if "=" in l.split("#")[0])
n, L, a = int(c["GridRes"]), float(c["BoxLength"]), 1 / (1 + float(c["zstart"]))
k1 = 2 * np.pi / L * np.fft.fftfreq(n, 1 / n)
k = [k1[:, None, None], k1[None, :, None], k1[None, None, :n // 2 + 1]]
k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
k2[0, 0, 0] = 1
d = np.fft.rfftn(np.random.default_rng(int(c["seed"])).standard_normal((n, n, n)))
d *= k2 ** -0.6 * np.exp(-k2 / (2 * np.pi * n / L / 4) ** 2)        # P(k) ~ k^-2.4, a cut below the particles
d[0, 0, 0] = 0
d *= 2.0 * a * 1.28 / np.fft.irfftn(d, s=(n,) * 3, axes=(0, 1, 2)).std()        # a linear rms of about 2 today
psi = [np.fft.irfftn(1j * q * d / k2, s=(n,) * 3, axes=(0, 1, 2)).ravel() for q in k]
q = np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1).reshape(-1, 3)
with h5py.File(c["filename"], "w") as f:
    h = f.create_group("Header")
    for key, v in (("BoxSize", L), ("Time", a), ("Redshift", 1 / a - 1), ("NumFilesPerSnapshot", 1)): h.attrs[key] = v
    h.attrs["NumPart_ThisFile"] = h.attrs["NumPart_Total"] = np.array([0, n**3, 0, 0, 0, 0], np.uint64)
    h.attrs["MassTable"] = np.array([0, 27.7536627 * 0.3089 * (L / n) ** 3, 0, 0, 0, 0])
    s = np.stack(psi, 1)
    f["PartType1/Coordinates"] = np.mod(q + s, L).astype(np.float32)
    f["PartType1/Velocities"] = (s * 100 * np.sqrt(0.3089) / a).astype(np.float32)      # a E(a) 100 s / sqrt(a), E = Om^.5 a^-1.5
    f["PartType1/ParticleIDs"] = np.arange(n**3, dtype=np.uint32)
'''


def stand_in(path):
    """Writes the program (a Python script) to 'path' and returns it."""
    path.write_text(f"#!{sys.executable}\n" + SCRIPT)
    path.chmod(0o755)
    return path
