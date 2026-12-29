"""A NumPy reference for lamina void-halos (src/analysis/tools/tool_voidhalos.cc), for tests/py_lamina_void_halos_test.py: given
the voids the table lists (catalogue rows, centres, radii), the halos (h-free Mpc and Msun, particle counts) and the density
grid, every count, expectation, stack, band, fit, census, random sphere, mass function and nearest-void match the command
writes, computed independently (brute force, no cell list) with the same arithmetic where rounding decides a bin."""

import numpy as np


def mi(d, box):
    return d - box * np.rint(d / box)


def mass_bins(mass, edges):
    """index of the bin [e_i, e_i+1) (last open) per halo, -1 below the first edge"""
    b = np.searchsorted(np.asarray(edges), mass, side="right") - 1
    b[~(mass >= edges[0])] = -1
    return b


def reference(t, halos, density, *, x_max=3.0, x_bins=30, census=(0.5, 1.0, 2.0), randoms=10, massive=(1e13, 1e14),
              hmf_x=0.5, hmf_per_dex=5, fit_x=None, bias_min_delta=0.1, n_boot=200, seed=0, min_count=5, edges=None,
              mass_edges=None, min_particles=100):
    box = float(t["@box_mpc"])
    fit_x = x_max if fit_x is None else fit_x
    census = np.asarray(census, float)
    pos, mass, npart = halos["pos"], halos["mass"], halos["n"]
    keep = np.flatnonzero(npart >= min_particles)
    if mass_edges is None:
        mp = halos["mp"]
        mass_edges = [f * float(min_particles) * mp for f in (1.0, 10.0, 100.0)]
    mass_edges = np.asarray(mass_edges, float)
    nmb = len(mass_edges)
    NM = nmb + 1
    mb = mass_bins(mass, mass_edges)
    n_box = np.zeros(NM, np.int64)
    for i in keep:
        if mb[i] >= 0:
            n_box[mb[i]] += 1
        n_box[nmb] += 1
    nbar = n_box / (box * box * box)
    centre, R = t["centre_mpc"], t["r_mpc"]
    nv = len(R)
    x_edges = np.array([x_max * j / x_bins for j in range(x_bins + 1)])
    x_mid = 0.5 * (x_edges[:-1] + x_edges[1:])
    out = {"x_edges": x_edges, "x_mid": x_mid, "mass_edges": mass_edges, "box_count": n_box, "nbar_mpc3": nbar}
    counts = np.zeros((nv, x_bins, NM), np.int64)
    expected = np.zeros((nv, x_bins, NM))
    ccounts = np.zeros((nv, len(census), NM), np.int64)
    cexp = np.zeros((nv, len(census), NM))
    max_mass = np.full(nv, np.nan)
    max_x = np.full(nv, np.nan)
    max_id = np.full(nv, -1, np.int64)
    x_q = max(x_max, census[-1])
    for v in range(nv):
        for j in range(x_bins):
            vol = 4.0 / 3.0 * np.pi * R[v] ** 3 * (x_edges[j + 1] ** 3 - x_edges[j] ** 3)
            expected[v, j] = nbar * vol
        for c in range(len(census)):
            cexp[v, c] = nbar * (4.0 / 3.0 * np.pi * (census[c] * R[v]) ** 3)
        d = mi(pos[keep] - centre[v], box)
        dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
        r = x_q * R[v]
        near = dist * dist < r * r
        for q in np.flatnonzero(near):
            i = keep[q]
            x = dist[q] / R[v]
            if x < x_max:
                j = min(x_bins - 1, int(x / x_max * x_bins))
                if mb[i] >= 0:
                    counts[v, j, mb[i]] += 1
                counts[v, j, nmb] += 1
            for c in range(len(census)):
                if x < census[c]:
                    if mb[i] >= 0:
                        ccounts[v, c, mb[i]] += 1
                    ccounts[v, c, nmb] += 1
            if x < census[-1]:
                m = mass[i]
                if np.isnan(max_mass[v]) or m > max_mass[v] or (m == max_mass[v] and x < max_x[v]):
                    max_mass[v], max_x[v], max_id[v] = m, x, halos["id"][i]
    out.update(shell_counts=counts, shell_expected=expected, census_counts=ccounts, census_expected=cexp,
               max_mass_msun=max_mass, max_mass_x=max_x, max_mass_id=max_id)
    # random spheres
    if randoms > 0:
        rng = np.random.default_rng(seed + 1)
        rc = rng.random((nv * randoms, 3)) * box
        rcounts = np.zeros((nv * randoms, len(census), NM), np.int64)
        for q in range(nv * randoms):
            v = q // randoms
            d = mi(pos[keep] - rc[q], box)
            dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
            r = census[-1] * R[v]
            for s in np.flatnonzero(dist * dist < r * r):
                i = keep[s]
                x = dist[s] / R[v]
                for c in range(len(census)):
                    if x < census[c]:
                        if mb[i] >= 0:
                            rcounts[q, c, mb[i]] += 1
                        rcounts[q, c, nmb] += 1
        out["random_counts"] = rcounts.reshape(nv, randoms, len(census), NM)
    # nearest massive halo
    near_m = np.full((nv, len(massive)), np.nan)
    for k, thr in enumerate(massive):
        big = keep[mass[keep] >= thr]
        for v in range(nv):
            if len(big):
                d = mi(pos[big] - centre[v], box)
                near_m[v, k] = np.min(np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])) / R[v]
    out["nearest_massive_x"] = near_m
    # each kept halo's nearest void in units of R, and in units of the mass function's radius (the voids with one)
    RH = np.asarray(t["r_hmf_mpc"], float)
    has_h = np.isfinite(RH)
    hv = np.full(len(keep), -1, np.int64)
    hx = np.full(len(keep), np.nan)
    hxh = np.full(len(keep), np.nan)
    for q, i in enumerate(keep):
        d = mi(pos[i] - centre, box)
        dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
        x = dist / R
        a = int(np.argmin(x))
        hv[q], hx[q] = t["index"][a], x[a]
        if has_h.any():
            hxh[q] = np.min(dist[has_h] / RH[has_h])
    out.update(halo_void=hv, halo_x=hx, halo_x_hmf=hxh, halo_id=halos["id"][keep], halo_n_particles=npart[keep],
               halo_mass_msun=mass[keep], halo_pos_mpc=pos[keep].astype(np.float32))
    # the matter shells, as the command visits the cells of each void's bounding cube
    ng = density.shape[0]
    cell = box / ng
    x_out = max(x_max, census[-1], hmf_x)
    msum = np.zeros((nv, x_bins))
    mcells = np.zeros((nv, x_bins), np.int64)
    inside = np.zeros(density.shape, bool)
    for v in range(nv):
        reach_h = hmf_x * RH[v] if has_h[v] else 0.0
        rcl = max(x_out * R[v], reach_h) / cell
        cg = centre[v] / cell
        lo = np.floor(cg - rcl - 0.5).astype(np.int64)
        hi = np.ceil(cg + rcl).astype(np.int64)
        ax = [np.arange(lo[a], hi[a] + 1) for a in range(3)]
        di = [(ax[a] + 0.5 - cg[a]) * cell for a in range(3)]
        I, J, K = np.meshgrid(*ax, indexing="ij")
        DI, DJ, DK = np.meshgrid(*di, indexing="ij")
        dist = np.sqrt(DI * DI + DJ * DJ + DK * DK)
        x = dist / R[v]
        in_h = dist < hmf_x * RH[v] if has_h[v] else np.zeros(dist.shape, bool)
        sel = (x < x_out) | in_h
        I, J, K, x, in_h = I[sel] % ng, J[sel] % ng, K[sel] % ng, x[sel], in_h[sel]
        sh = x < x_max
        j = np.minimum(x_bins - 1, (x[sh] / x_max * x_bins).astype(np.int64))
        np.add.at(msum[v], j, density[I[sh], J[sh], K[sh]].astype(np.float64))
        np.add.at(mcells[v], j, 1)
        inside[I[in_h], J[in_h], K[in_h]] = True
    out.update(shell_matter_sum=msum, shell_matter_cells=mcells)
    union = float(inside.sum()) * cell ** 3
    out["union_volume_mpc3"] = union
    # the mass function
    mk = mass[keep]
    mp_t = float(t.get("@particle_mass_msun", 0.0))
    pos_m = (mk > 0) & (mk >= (mp_t if mp_t > 0 else 0.0))
    if pos_m.any():
        dd = 1.0 / hmf_per_dex
        a = np.floor(np.log10(mk[pos_m].min()) / dd) * dd
        b = (np.floor(np.log10(mk[pos_m].max()) / dd) + 1) * dd
        nb = max(1, int(round((b - a) / dd)))
        e = np.array([a + q * dd for q in range(nb + 1)])
        hb = np.zeros(nb, np.int64)
        hvd = np.zeros(nb, np.int64)
        for q in range(len(keep)):
            m = mk[q]
            if not pos_m[q]:
                continue
            k = int(np.clip(np.floor((np.log10(m) - a) / dd), 0, nb - 1))
            hb[k] += 1
            if hxh[q] < hmf_x:
                hvd[k] += 1
        out.update(hmf_log10_edges=e, hmf_box_count=hb, hmf_void_count=hvd)
    # the stacks
    edges = np.asarray(t["default_edges"] if edges is None else edges, float)
    nsize = len(edges) - 1
    members = [[v for v in range(nv) if edges[b] <= R[v] < edges[b + 1]] for b in range(nsize)] + [list(range(nv))]
    size_bin = np.full(nv, -1, np.int64)
    for b in range(nsize):
        size_bin[members[b]] = b
    out["size_bin"] = size_bin
    out["size_count"] = np.array([len(m) for m in members], np.int64)

    def stack_of(vs):
        vs = np.asarray(vs)
        num = counts[vs].sum(axis=0).T.astype(float)        # (NM, nx)
        den = expected[vs].sum(axis=0).T
        ms = msum[vs].sum(axis=0)
        mc = mcells[vs].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            halo = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            matter = np.where(mc > 0, ms / np.where(mc > 0, mc, 1), np.nan)
            dh, dm = halo - 1.0, matter - 1.0
            ok = np.isfinite(dh) & np.isfinite(dm)
            bias = np.where(ok & (np.abs(dm) >= bias_min_delta), dh / np.where(dm == 0, 1, dm), np.nan)
            use = ok & (x_mid <= fit_x)
            sxy = np.where(use, dh * dm, 0).sum(axis=1)
            sxx = np.where(use, dm * dm, 0).sum(axis=1)
            fit = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1), np.nan)
        return halo, matter, bias, fit

    nrow = nsize + 1
    st_h = np.full((nrow, NM, x_bins, 3), np.nan)
    st_m = np.full((nrow, x_bins, 3), np.nan)
    st_b = np.full((nrow, NM, x_bins, 3), np.nan)
    st_f = np.full((nrow, NM, 3), np.nan)
    rng = np.random.default_rng(seed)

    def band(v):
        v = v[np.isfinite(v)]
        return (np.nan, np.nan) if len(v) < 2 else tuple(np.percentile(v, [16.0, 84.0]))

    for b in range(nrow):
        mem = members[b]
        if len(mem) < min_count:
            continue
        h0, m0, b0, f0 = stack_of(mem)
        n = len(mem)
        draws = rng.integers(0, n, size=n_boot * n)
        boots = [stack_of([mem[k] for k in draws[q * n:(q + 1) * n]]) for q in range(n_boot)]
        H = np.array([x[0] for x in boots])
        Mt = np.array([x[1] for x in boots])
        B = np.array([x[2] for x in boots])
        F = np.array([x[3] for x in boots])
        for j in range(x_bins):
            st_m[b, j] = (m0[j], *band(Mt[:, j]))
            for m in range(NM):
                st_h[b, m, j] = (h0[m, j], *band(H[:, m, j]))
                st_b[b, m, j] = (b0[m, j], *band(B[:, m, j]))
        for m in range(NM):
            st_f[b, m] = (f0[m], *band(F[:, m]))
    out.update(stack_halo=st_h, stack_matter=st_m, stack_bias=st_b, stack_bias_fit=st_f)
    return out
