import multiprocessing as mp
import os

import numba
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from tqdm import tqdm

try:
    from . import resource_budget
    from .dim_utils import open_worker_memmap, worker_memmap_handle
    from .elongated_somas import SEED_UM, SIGMA_UM, _prepare
except ImportError:
    import resource_budget
    from dim_utils import open_worker_memmap, worker_memmap_handle
    from elongated_somas import SEED_UM, SIGMA_UM, _prepare

STEP_UM = 1.0
NODE_UM = 0.5
REACH_UM = 4.0


def _phys(vec):
    p = vec * np.asarray(SIGMA_UM)
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)


def _models(seedlab, idx, x, iv, hp, vdir):
    out = []
    pts = np.argwhere(seedlab > 0)
    lab = seedlab[tuple(pts.T)]
    o = np.argsort(lab, kind="stable")
    sig = np.asarray(SIGMA_UM)
    for g in np.split(o, np.flatnonzero(np.diff(lab[o])) + 1) if len(o) else []:
        nd = idx[tuple(pts[g].T)].astype(np.int64)
        xk = x[nd]
        c = xk.mean(0)
        if len(nd) >= 3:
            u = np.linalg.svd(xk - c, full_matrices=False)[2][0]
        else:
            d = vdir[nd]
            u = (d * np.sign(d @ d[0])[:, None]).mean(0)
            u /= max(np.linalg.norm(u), 1e-12)
        s = (xk - c) @ u
        if np.ptp(s) < NODE_UM:
            s = np.array([-NODE_UM / 2, NODE_UM / 2])
        h = hp[nd] / (sig[:, None] * sig[None, :])
        w, e = np.linalg.eigh(h)
        k = np.argsort(np.abs(w), 1, kind="stable")
        w = np.take_along_axis(w, k, 1)
        e = np.take_along_axis(e, k[:, None, :], 2)
        ok = (w[:, 1] < 0) & (w[:, 2] < 0)
        w1 = float(np.median(np.sqrt(iv[nd][ok] / -w[ok, 1]))) if ok.any() else np.nan
        w2 = float(np.median(np.sqrt(iv[nd][ok] / -w[ok, 2]))) if ok.any() else np.nan
        a1 = e[ok][:, :, 1] if ok.any() else e[:, :, 1]
        a1 = (a1 * np.sign(a1 @ a1[0])[:, None]).mean(0)
        a1 -= (a1 @ u) * u
        if np.linalg.norm(a1) < 1e-6:
            a1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
        a1 /= np.linalg.norm(a1)
        n = max(2, int(np.ceil(np.ptp(s) / NODE_UM)) + 1)
        ss = np.linspace(s.min(), s.max(), n)
        out.append({"k": int(lab[g[0]]), "nd": nd, "P": c + ss[:, None] * u, "U": np.tile(u, (n, 1)), "A1": np.tile(a1, (n, 1)), "B": np.full(n, float(np.median(np.log(np.maximum(iv[nd], 1e-6))))), "w1": w1, "w2": w2, "grow": [True, True], "members": [int(lab[g[0]])]})
    w1s = [f["w1"] for f in out if np.isfinite(f["w1"])]
    w2s = [f["w2"] for f in out if np.isfinite(f["w2"])]
    for f in out:
        if not np.isfinite(f["w1"]):
            f["w1"] = float(np.median(w1s)) if w1s else SIGMA_UM[1] * 2
            f["w2"] = float(np.median(w2s)) if w2s else SIGMA_UM[1] * 2
    return out


@numba.njit(cache=True)
def _near1(P, U, A1, B, x0, x1, x2, first_end, last_end):
    k = P.shape[0]
    best = np.inf
    bs = 0
    bt = 0.0
    n0 = n1 = n2 = 0.0
    for i in range(k - 1):
        s0 = P[i + 1, 0] - P[i, 0]
        s1 = P[i + 1, 1] - P[i, 1]
        s2 = P[i + 1, 2] - P[i, 2]
        l2 = max(s0 * s0 + s1 * s1 + s2 * s2, 1e-12)
        t = ((x0 - P[i, 0]) * s0 + (x1 - P[i, 1]) * s1 + (x2 - P[i, 2]) * s2) / l2
        t = min(max(t, 0.0), 1.0)
        m0 = P[i, 0] + t * s0
        m1 = P[i, 1] + t * s1
        m2 = P[i, 2] + t * s2
        d = (x0 - m0) ** 2 + (x1 - m1) ** 2 + (x2 - m2) ** 2
        if d < best:
            best = d
            bs = i
            bt = t
            n0, n1, n2 = m0, m1, m2
    ni = bs if bt < 0.5 else bs + 1
    u0, u1, u2 = U[ni, 0], U[ni, 1], U[ni, 2]
    a0, a1, a2 = A1[ni, 0], A1[ni, 1], A1[ni, 2]
    b = B[ni]
    g0, g1, g2 = x0 - n0, x1 - n1, x2 - n2
    e = 0.0
    if first_end and ni == 0:
        o0, o1, o2 = -U[0, 0], -U[0, 1], -U[0, 2]
        if (x0 - P[0, 0]) * o0 + (x1 - P[0, 1]) * o1 + (x2 - P[0, 2]) * o2 > 0:
            g0, g1, g2 = x0 - P[0, 0], x1 - P[0, 1], x2 - P[0, 2]
            e = g0 * o0 + g1 * o1 + g2 * o2
            g0, g1, g2 = g0 - e * o0, g1 - e * o1, g2 - e * o2
            u0, u1, u2 = o0, o1, o2
    if last_end and ni == k - 1:
        o0, o1, o2 = U[k - 1, 0], U[k - 1, 1], U[k - 1, 2]
        if (x0 - P[k - 1, 0]) * o0 + (x1 - P[k - 1, 1]) * o1 + (x2 - P[k - 1, 2]) * o2 > 0:
            g0, g1, g2 = x0 - P[k - 1, 0], x1 - P[k - 1, 1], x2 - P[k - 1, 2]
            e = g0 * o0 + g1 * o1 + g2 * o2
            g0, g1, g2 = g0 - e * o0, g1 - e * o1, g2 - e * o2
            u0, u1, u2 = o0, o1, o2
    c = a0 * u0 + a1 * u1 + a2 * u2
    a0, a1, a2 = a0 - c * u0, a1 - c * u1, a2 - c * u2
    nr = max(np.sqrt(a0 * a0 + a1 * a1 + a2 * a2), 1e-12)
    a0, a1, a2 = a0 / nr, a1 / nr, a2 / nr
    c0, c1, c2 = u1 * a2 - u2 * a1, u2 * a0 - u0 * a2, u0 * a1 - u1 * a0
    return g0, g1, g2, e, u0, u1, u2, b, a0, a1, a2, c0, c1, c2


@numba.njit(cache=True, parallel=True)
def _geom_nb(P, U, A1, B, X, w1, w2, sa, first_end, last_end):
    n = X.shape[0]
    g = np.empty((n, 3))
    e = np.empty(n)
    u = np.empty((n, 3))
    b = np.empty(n)
    v1 = np.empty(n)
    v2 = np.empty(n)
    rho = np.empty(n)
    a1 = np.empty((n, 3))
    a2 = np.empty((n, 3))
    for k in numba.prange(n):
        r = _near1(P, U, A1, B, X[k, 0], X[k, 1], X[k, 2], first_end, last_end)
        g[k, 0], g[k, 1], g[k, 2], e[k] = r[0], r[1], r[2], r[3]
        u[k, 0], u[k, 1], u[k, 2], b[k] = r[4], r[5], r[6], r[7]
        a1[k, 0], a1[k, 1], a1[k, 2] = r[8], r[9], r[10]
        a2[k, 0], a2[k, 1], a2[k, 2] = r[11], r[12], r[13]
        v1[k] = w1 * w1 + (r[3] * sa) ** 2
        v2[k] = w2 * w2 + (r[3] * sa) ** 2
        q1 = r[0] * r[8] + r[1] * r[9] + r[2] * r[10]
        q2 = r[0] * r[11] + r[1] * r[12] + r[2] * r[13]
        rho[k] = q1 * q1 / v1[k] + q2 * q2 / v2[k]
    return g, e, u, b, v1, v2, rho, a1, a2


@numba.njit(cache=True, parallel=True)
def _energy_nb(P, U, A1, B, X, iv, dtv, inm, vdir, tube, gdir, w1, w2, rad, bg, sb, sdt, sa, sg, first_end, last_end):
    n = X.shape[0]
    en = np.empty(n)
    cb = np.empty(n)
    for k in numba.prange(n):
        r = _near1(P, U, A1, B, X[k, 0], X[k, 1], X[k, 2], first_end, last_end)
        v1 = w1 * w1 + (r[3] * sa) ** 2
        v2 = w2 * w2 + (r[3] * sa) ** 2
        q1 = r[0] * r[8] + r[1] * r[9] + r[2] * r[10]
        q2 = r[0] * r[11] + r[1] * r[12] + r[2] * r[13]
        rho = q1 * q1 / v1 + q2 * q2 / v2
        pr = np.exp(-0.5 * rho)
        pred = np.log(bg + max(np.exp(r[7]) - bg, 0.0) * pr)
        val = 0.5 * rho + 0.5 * np.log(v1 * v2) + 0.5 * ((np.log(max(iv[k], 1e-6)) - pred) / sb) ** 2
        if tube[k]:
            c = abs(vdir[k, 0] * r[4] + vdir[k, 1] * r[5] + vdir[k, 2] * r[6])
            a = np.arccos(min(1.0, c)) / sa
            val += 0.5 * a * a
        gn = np.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        if gn > 1e-9:
            c = -(gdir[k, 0] * r[0] + gdir[k, 1] * r[1] + gdir[k, 2] * r[2]) / gn
            a = np.arccos(min(1.0, max(-1.0, c))) / sg
            val += (1.0 - pr) * 0.5 * a * a
        if inm[k]:
            val += 0.5 * ((dtv[k] - max(rad - gn, 0.0)) / sdt) ** 2
        en[k] = val
        cb[k] = np.log(max((iv[k] - bg) / pr + bg, 1e-6))
    return en, cb


def _chain(f, lo, hi):
    hi = len(f["P"]) if hi is None else hi
    if hi - lo < 2:
        lo, hi = max(0, lo - 1), min(len(f["P"]), hi + 1)
    sl = slice(lo, hi)
    return (np.ascontiguousarray(f["P"][sl], np.float64), np.ascontiguousarray(f["U"][sl], np.float64),
            np.ascontiguousarray(f["A1"][sl], np.float64), np.ascontiguousarray(f["B"][sl], np.float64),
            lo == 0, hi == len(f["P"]))


def _geometry(f, x, sa, lo=0, hi=None):
    P, U, A1, B, fe, le = _chain(f, lo, hi)
    return _geom_nb(P, U, A1, B, np.ascontiguousarray(x, np.float64), float(f["w1"]), float(f["w2"]), float(sa), fe, le)


def _energy(f, ids, x, iv, dtv, inm, vdir, tube, gdir, bg, sp_, near=None, reach=0.0):
    sb, sdt, sa, sg, rad = sp_
    lo, hi = 0, len(f["P"])
    if near is not None:
        dn = np.min(np.linalg.norm(f["P"][:, None, :] - near[None], axis=2), 1)
        k = np.flatnonzero(dn <= 2 * reach)
        lo, hi = int(k.min()), int(k.max()) + 1
    P, U, A1, B, fe, le = _chain(f, lo, hi)
    return _energy_nb(P, U, A1, B, np.ascontiguousarray(x[ids], np.float64), iv[ids].astype(np.float64), dtv[ids].astype(np.float64),
                      inm[ids], np.ascontiguousarray(vdir[ids], np.float64), tube[ids], np.ascontiguousarray(gdir[ids], np.float64),
                      float(f["w1"]), float(f["w2"]), float(rad), float(bg), float(sb), float(sdt), float(sa), float(sg), fe, le)


def _vote(seedlab, own, region, t, v, bri, ex, sp, p_label, p_grow, none_pct, one_core, core_lo, core_hi, art_lo, art_hi, imports=()):
    pos = np.argwhere(region)
    x = pos * sp
    idx = -np.ones(region.shape, np.int32)
    idx[region] = np.arange(len(pos), dtype=np.int32)
    iv = np.exp(bri)
    dtv = ex["dt"]
    inm = own[region]
    vdir = _phys(v[:, :, 0])
    gdir = ex["grad"].astype(np.float64)
    gdir /= np.maximum(np.linalg.norm(gdir, axis=1, keepdims=True), 1e-12)
    tube = t > 0
    bg = ex["bg"]
    fibs = _models(seedlab, idx, x, iv, ex["h"], vdir)
    nat = len(fibs)
    for c in imports:
        fibs.append({"k": c["k"], "nd": np.zeros(0, np.int64), "P": c["P"].copy(), "U": c["U"].copy(), "A1": c["A1"].copy(), "B": c["B"].copy(),
                     "w1": c["w1"], "w2": c["w2"], "R": c["R"], "grow": [True, True], "members": list(c["members"])})
    tree = cKDTree(x)
    cnt = np.zeros(len(x), np.int32)
    who = np.full(len(x), -1, np.int64)
    for j, f in enumerate(fibs[:nat]):
        P, u = f["P"], f["U"][0]
        ids = np.unique(np.concatenate(tree.query_ball_point(P, 2 * f["w1"] + NODE_UM))).astype(np.int64)
        if not len(ids):
            continue
        s0 = (x[ids] - P[0]) @ u
        s1 = (x[ids] - P[-1]) @ u
        lat = np.linalg.norm((x[ids] - P[0]) - np.outer(s0, u), axis=1)
        m = ids[(s0 >= 0) & (s1 <= 0) & (lat <= 2 * f["w1"])]
        cnt[m] += 1
        who[m] = j
    cal = np.flatnonzero(cnt == 1)
    rb, rm, ra, rg = [], [], [], []
    for j, f in enumerate(fibs[:nat]):
        f["R"] = float(np.median(dtv[f["nd"]]))
        ids = cal[who[cal] == j]
        if not len(ids):
            continue
        g, e, u, b, v1, v2, rho, _, _ = _geometry(f, x[ids], 0.0)
        rb.append(np.log(np.maximum(iv[ids], 1e-6)) - np.log(bg + np.maximum(np.exp(b) - bg, 0) * np.exp(-0.5 * rho)))
        im = inm[ids]
        rm.append((dtv[ids] - np.maximum(f["R"] - np.linalg.norm(g, axis=1), 0))[im])
        ra.append(np.arccos(np.minimum(1, np.abs(np.einsum("ij,ij->i", vdir[ids], u))))[tube[ids]])
        gl = np.linalg.norm(g, axis=1)
        off = (gl > 1e-9) & (rho >= 2 * np.log(2))
        rg.append(np.arccos(np.clip(-np.einsum("ij,ij->i", gdir[ids][off], g[off]) / gl[off], -1, 1)))
    sb = max(float(np.median(np.abs(np.concatenate(rb)))) / 0.6745, 1e-3) if rb else 0.35
    sdt = max(float(np.median(np.abs(np.concatenate(rm)))) / 0.6745, 1e-3) if rm else 0.25
    sa = max(float(np.median(np.concatenate(ra))) / 0.6745, 1e-3) if ra else 0.45
    sg = max(float(np.median(np.concatenate(rg))) / 0.6745, 1e-3) if rg and len(np.concatenate(rg)) else 0.6
    ent = [None] * len(fibs)
    tot = np.zeros(len(x))

    rshape = np.array(region.shape)

    def score(j, near=None):
        f = fibs[j]
        rr = REACH_UM + 2 * f["w1"] + STEP_UM
        if near is None:
            ids = np.unique(np.concatenate(tree.query_ball_point(f["P"], rr))).astype(np.int64)
        else:
            lo = np.maximum(np.floor((near.min(0) - rr) / sp).astype(np.int64), 0)
            hi = np.minimum(np.ceil((near.max(0) + rr) / sp).astype(np.int64) + 1, rshape)
            sub = idx[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel()
            cand = sub[sub >= 0].astype(np.int64)
            ids = cand[cKDTree(near).query(x[cand], distance_upper_bound=rr * 1.000001)[0] <= rr]
        if not len(ids):
            return
        en, cb = _energy(f, ids, x, iv, dtv, inm, vdir, tube, gdir, bg, (sb, sdt, sa, sg, f["R"]), near, REACH_UM + 2 * f["w1"] + STEP_UM)
        if ent[j] is None:
            ent[j] = (ids, en, cb)
            tot[ids] += np.exp(-en)
            return
        oi, oe, ocb = ent[j]
        k = np.minimum(np.searchsorted(ids, oi), len(ids) - 1)
        keep = ids[k] != oi
        tot[oi[~keep]] -= np.exp(-oe[~keep])
        tot[ids] += np.exp(-en)
        ni = np.r_[oi[keep], ids]
        o = np.argsort(ni, kind="stable")
        ent[j] = (ni[o], np.r_[oe[keep], en][o], np.r_[ocb[keep], cb][o])

    for j in range(len(fibs)):
        score(j)
    best = np.full(len(x), np.inf)
    for j in range(len(fibs)):
        if ent[j] is not None:
            np.minimum.at(best, ent[j][0], ent[j][1])
    ok = np.isfinite(best[cal])
    e0 = float(np.percentile(best[cal][ok], none_pct)) if ok.any() else 10.0
    z0 = np.exp(-e0)
    back = max(1, int(round(SEED_UM / NODE_UM)))
    shape = np.array(region.shape)

    def level(pts):
        v = np.clip(np.round(pts / sp).astype(np.int64), 0, shape - 1)
        k = idx[v[:, 0], v[:, 1], v[:, 2]]
        return np.where(k >= 0, iv[np.maximum(k, 0)], bg)

    def dip(a, b):
        prof = level((a[:, None, :] + np.linspace(0, 1, 15)[None, :, None] * (b - a)[:, None, :]).reshape(-1, 3)).reshape(len(a), 15)
        return prof.min(1) / np.maximum(np.minimum(prof[:, 0], prof[:, -1]), 1e-12)

    face = np.asarray(region.shape) * sp

    def artificial(e):
        near_lo = art_lo & (e < 2 * sp)
        near_hi = art_hi & (e > face - 2 * sp)
        return bool(np.any(near_lo | near_hi))

    def drop(j):
        oi, oe, _ = ent[j]
        tot[oi] -= np.exp(-oe)
        ent[j] = None

    def orient(f, flip):
        if flip:
            return f["P"][::-1], -f["U"][::-1], f["A1"][::-1], f["B"][::-1]
        return f["P"], f["U"], f["A1"], f["B"]

    def ties():
        vs, js, ps = [], [], []
        for j in range(len(fibs)):
            if ent[j] is None:
                continue
            ei, ee, _ = ent[j]
            p = np.exp(-ee) / (tot[ei] + z0)
            m = p >= 0.05
            vs.append(ei[m])
            js.append(np.full(int(m.sum()), j))
            ps.append(p[m])
        if not vs:
            return []
        v, jj, pp = np.concatenate(vs), np.concatenate(js), np.concatenate(ps)
        o = np.lexsort((-pp, v))
        v, jj, pp = v[o], jj[o], pp[o]
        i1 = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
        i2 = np.minimum(i1 + 1, len(v) - 1)
        ok = (i2 > i1) & (v[i2] == v[i1])
        tie = ok & (pp[i1] + pp[i2] >= p_grow) & (pp[i1] < p_grow)
        a, b, tv = np.minimum(jj[i1], jj[i2])[tie], np.maximum(jj[i1], jj[i2])[tie], v[i1][tie]
        if not len(tv):
            return []
        key = a * len(fibs) + b
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        out, used = [], set()
        for q in np.argsort(-cnt, kind="stable"):
            if cnt[q] < 3:
                break
            ja, jb = int(uk[q] // len(fibs)), int(uk[q] % len(fibs))
            if ja in used or jb in used:
                continue
            xt = x[tv[inv == q]]
            fa, fb = fibs[ja], fibs[jb]
            _, _, ua, _, _, _, _, _, _ = _geometry(fa, xt, sa)
            u = ua.mean(0)
            u /= max(np.linalg.norm(u), 1e-12)
            c = xt.mean(0)
            if np.any(c < core_lo) or np.any(c >= core_hi):
                continue
            tt = (xt - c) @ u
            samp = c + np.arange(tt.min(), tt.max() + 1e-9, STEP_UM)[:, None] * u
            ga = _geometry(fa, samp, sa)[0]
            gb = _geometry(fb, samp, sa)[0]
            t0, t1 = tt.min() - STEP_UM, tt.max() + STEP_UM
            ea = fa["P"][0] if np.linalg.norm(fa["P"][0] - c) <= np.linalg.norm(fa["P"][-1] - c) else fa["P"][-1]
            eb = fb["P"][0] if np.linalg.norm(fb["P"][0] - c) <= np.linalg.norm(fb["P"][-1] - c) else fb["P"][-1]
            if not (t0 <= (ea - c) @ u <= t1 and t0 <= (eb - c) @ u <= t1):
                continue
            if artificial(ea) or artificial(eb):
                continue
            if np.median(np.linalg.norm(ga - gb, axis=1)) > fa["w1"] + fb["w1"]:
                continue
            if np.median(dip(samp - ga, samp - gb)) < one_core:
                continue
            ia = int(np.argmin(np.linalg.norm(fa["P"] - c, axis=1)))
            ib = int(np.argmin(np.linalg.norm(fb["P"] - c, axis=1)))
            used.update((ja, jb))
            out.append((ja, ia, jb, ib, int(cnt[q])))
        return out

    def grow():
        rounds = 0
        while rounds < 200:
            rounds += 1
            grown = {}
            for j, f in enumerate(fibs):
                if ent[j] is None:
                    continue
                ei, ee, ecb = ent[j]
                for end in (0, 1):
                    if not f["grow"][end]:
                        continue
                    P = f["P"]
                    ep = P[0] if end == 0 else P[-1]
                    out = -f["U"][0] if end == 0 else f["U"][-1]
                    c = np.asarray(tree.query_ball_point(ep, STEP_UM + 2 * f["w1"]), np.int64)
                    k = np.zeros(0, np.int64)
                    if len(c):
                        d = x[c] - ep
                        s = d @ out
                        lat = np.linalg.norm(d - s[:, None] * out, axis=1)
                        c = c[(s > 0) & (s <= STEP_UM) & (lat <= 2 * f["w1"])]
                    if len(c):
                        k = np.minimum(np.searchsorted(ei, c), len(ei) - 1)
                        hit = ei[k] == c
                        c, k = c[hit], k[hit]
                        p = np.exp(-ee[k]) / (tot[c] + z0)
                        c, k = c[p >= p_grow], k[p >= p_grow]
                    if len(c) < 3:
                        f["grow"][end] = False
                        continue
                    wgt = iv[c]
                    newp = (x[c] * wgt[:, None]).sum(0) / wgt.sum()
                    if np.linalg.norm(newp - ep) < 0.25 * STEP_UM:
                        f["grow"][end] = False
                        continue
                    chain = P if end == 1 else P[::-1]
                    nu = newp - chain[max(0, len(chain) - 1 - back)]
                    nu /= max(np.linalg.norm(nu), 1e-12)
                    if nu @ out < 0.5:
                        f["grow"][end] = False
                        continue
                    a1 = f["A1"][-1] if end == 1 else f["A1"][0]
                    a1 = a1 - (a1 @ nu) * nu
                    a1 /= max(np.linalg.norm(a1), 1e-12)
                    nb = float(np.median(ecb[k]))
                    if end == 1:
                        f["P"] = np.vstack([P, newp])
                        f["U"] = np.vstack([f["U"], nu])
                        f["A1"] = np.vstack([f["A1"], a1])
                        f["B"] = np.r_[f["B"], nb]
                    else:
                        f["P"] = np.vstack([newp, P])
                        f["U"] = np.vstack([-nu, f["U"]])
                        f["A1"] = np.vstack([a1, f["A1"]])
                        f["B"] = np.r_[nb, f["B"]]
                    grown.setdefault(j, []).append(newp)
            if not grown:
                break
            for j, pts in grown.items():
                score(j, np.array(pts))

    joins = []
    grow()
    while True:
        pairs = ties()
        if not pairs:
            break
        for ja, ia, jb, ib, n in pairs:
            fa, fb = fibs[ja], fibs[jb]
            ra = ia >= len(fa["P"]) - 1 - ia
            rb = ib <= len(fb["P"]) - 1 - ib
            pa, ua, aa, ba = orient(fa, not ra)
            pb, ub, ab, bb = orient(fb, not rb)
            ka = ia if ra else len(fa["P"]) - 1 - ia
            kb = ib if rb else len(fb["P"]) - 1 - ib
            pa, ua, aa, ba = pa[:ka + 1], ua[:ka + 1], aa[:ka + 1], ba[:ka + 1]
            pb, ub, ab, bb = pb[kb + 1:], ub[kb + 1:], ab[kb + 1:], bb[kb + 1:]
            if len(pa) + len(pb) < 2:
                pa, ua, aa, ba = orient(fa, not ra)
            joins.append((fa["k"], fb["k"], n))
            fa["P"], fa["U"], fa["A1"], fa["B"] = np.vstack([pa, pb]), np.vstack([ua, ub]), np.vstack([aa, ab]), np.r_[ba, bb]
            fa["w1"], fa["w2"], fa["R"] = (fa["w1"] + fb["w1"]) / 2, (fa["w2"] + fb["w2"]) / 2, (fa["R"] + fb["R"]) / 2
            fa["members"] += fb["members"]
            fa["grow"] = [True, True]
            drop(ja)
            drop(jb)
            score(ja)
        grow()
    win = np.full(len(x), -1, np.int64)
    pw = np.zeros(len(x))
    recs = []
    for j, f in enumerate(fibs):
        if ent[j] is None:
            continue
        ei, ee, _ = ent[j]
        p = np.exp(-ee) / (tot[ei] + z0)
        m = p > pw[ei]
        pw[ei[m]] = p[m]
        win[ei[m]] = f["k"]
        keep = p >= 1.0 / 255
        recs.append((f["k"], ei[keep], np.round(p[keep] * 255).astype(np.uint8)))
    win = np.where(pw >= p_label, win, 0)
    owner = {m: f["k"] for j, f in enumerate(fibs) if ent[j] is not None for m in f["members"]}
    courses = [{"k": f["k"], "members": list(f["members"]), "P": f["P"], "U": f["U"], "A1": f["A1"], "B": f["B"], "w1": f["w1"], "w2": f["w2"], "R": f["R"]}
               for j, f in enumerate(fibs) if ent[j] is not None]
    return pos, idx, win, pw.astype(np.float32), recs, [(owner.get(ka, ka), ka, kb, n) for ka, kb, n in joins], courses


def _one_core(img, seeds, sp, none_pct):
    sig = np.asarray(SIGMA_UM) / sp
    pad = np.ceil(4 * sig).astype(int)
    meds = []
    for k, sl in enumerate(ndimage.find_objects(np.asarray(seeds)), 1):
        if sl is None:
            continue
        lo = np.array([max(0, s.start - p) for s, p in zip(sl, pad)])
        hi = np.array([min(n, s.stop + p) for s, p, n in zip(sl, pad, seeds.shape)])
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        m = np.asarray(seeds[box]) == k
        pts = np.argwhere(m)
        if len(pts) < 3:
            continue
        sm = ndimage.gaussian_filter(np.asarray(img[box], np.float32), sig)
        xk = pts * sp
        c = xk.mean(0)
        u = np.linalg.svd(xk - c, full_matrices=False)[2][0]
        s_ = (xk - c) @ u
        n = int(np.ceil(np.ptp(s_) / NODE_UM)) + 1
        if n < 3:
            continue
        P = c + np.linspace(s_.min(), s_.max(), n)[:, None] * u
        a, b = P[:-2], P[2:]
        seg_pts = (a[:, None, :] + np.linspace(0, 1, 15)[None, :, None] * (b - a)[:, None, :]).reshape(-1, 3)
        v = np.clip(np.round(seg_pts / sp).astype(np.int64), 0, np.array(sm.shape) - 1)
        prof = sm[v[:, 0], v[:, 1], v[:, 2]].reshape(len(a), 15)
        d = prof.min(1) / np.maximum(np.minimum(prof[:, 0], prof[:, -1]), 1e-12)
        meds.append(float(np.median(d)))
    return float(np.percentile(meds, 100.0 - none_pct)) if meds else 0.9


_IMAGES = {}


def _init(handles):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    numba.set_num_threads(1)
    for k, h in handles.items():
        _IMAGES[k] = open_worker_memmap(h)


def _chunk(seg, img, seeds, core, halo, sp, p_label, p_grow, none_pct, one_core, imports=None):
    segh = np.asarray(seg[halo])
    inner = tuple(slice(c.start - h.start, c.stop - h.start) for c, h in zip(core, halo))
    out = []
    for lbl in np.unique(segh[inner]):
        if lbl == 0:
            continue
        m = segh == lbl
        nz = np.argwhere(m)
        box = tuple(slice(h.start + int(lo), h.start + int(hi) + 1) for h, lo, hi in zip(halo, nz.min(0), nz.max(0)))
        own = np.asarray(seg[box]) == lbl
        seedlab = np.where(own, np.asarray(seeds[box]), 0)
        b0 = np.array([b.start for b in box])
        native = set(np.unique(seedlab[seedlab > 0]).tolist())
        size = np.array([b.stop - b.start for b in box]) * sp
        imp = []
        for c in (imports or {}).get(int(lbl), []):
            P = c["P"] - b0 * sp
            if native & set(c["members"]) or not np.any(np.all((P >= 0) & (P < size), 1)):
                continue
            imp.append(dict(c, P=P))
        if not native and not imp:
            continue
        own, region, t, v, bri, ex = _prepare(int(lbl), box, seg, img, sp)
        core_lo = (np.array([c.start for c in core]) - b0) * sp
        core_hi = (np.array([c.stop for c in core]) - b0) * sp
        art_lo = np.array([b.start == h.start and h.start > 0 for b, h in zip(box, halo)])
        art_hi = np.array([b.stop == h.stop and h.stop < n for b, h, n in zip(box, halo, seg.shape)])
        pos, idx, win, pw, recs, joins, courses = _vote(seedlab, own, region, t, v, bri, ex, sp, p_label, p_grow, none_pct, one_core, core_lo, core_hi, art_lo, art_hi, imp)
        del t, v, bri, ex
        g = pos + np.array([b.start for b in box])
        inc = np.all((g >= np.array([c.start for c in core])) & (g < np.array([c.stop for c in core])), 1)
        fl = np.ravel_multi_index(tuple(g.T), seg.shape)
        mk = inc & own[tuple(pos.T)]
        cf = inc & (win > 0)
        rr = [(k, fl[ei[inc[ei]]], val[inc[ei]]) for k, ei, val in recs]
        out.append((int(lbl), fl[mk], win[mk].astype(np.int64), fl[cf], pw[cf], rr, [(int(ka), int(kb), int(n)) for _, ka, kb, n in joins],
                    [dict(c, P=c["P"] + b0 * sp) for c in courses]))
    return out


def _chunk_worker(task):
    return _chunk(_IMAGES["seg"], _IMAGES["img"], _IMAGES["seed"], *task)


def separate_elongated_cells(segmentation_mask, intensity_image, seed_mask, spacing, final, confidence, p_label, p_grow, none_pct):
    sp = np.asarray(spacing, float)
    shape = segmentation_mask.shape
    objs = ndimage.find_objects(np.asarray(segmentation_mask))
    seeded = set()
    joins = []
    recs = {}
    flat_final = final.reshape(-1)
    flat_conf = confidence.reshape(-1) if confidence is not None else None
    if len(shape) == 3 and intensity_image is not None:
        halo = [int(np.ceil((REACH_UM + SEED_UM) / q)) for q in sp]
        chunk = [min(int(c), n) for c, n in zip(resource_budget.pinned("elongated_chunk_shape_3d"), shape)]
        tasks = []
        for z in range(0, shape[0], chunk[0]):
            for y in range(0, shape[1], chunk[1]):
                for x in range(0, shape[2], chunk[2]):
                    core = (slice(z, min(z + chunk[0], shape[0])), slice(y, min(y + chunk[1], shape[1])), slice(x, min(x + chunk[2], shape[2])))
                    hal = tuple(slice(max(0, c.start - h), min(n, c.stop + h)) for c, h, n in zip(core, halo, shape))
                    if not np.any(np.asarray(segmentation_mask[core])) or not np.any(np.asarray(seed_mask[hal])):
                        continue
                    tasks.append((core, hal, sp, p_label, p_grow, none_pct))
        one_core = _one_core(intensity_image, seed_mask, sp, none_pct)
        tasks = [t + (one_core,) for t in tasks]
        budget = resource_budget.open_budget("step 4 elongated separation")
        plan = budget.report(budget.plan_pinned(shape, "elongated_chunk_shape_3d", "elongated_chunk", overlap=max(halo), name="elongated chunk workers"))
        handles = {"seg": worker_memmap_handle(segmentation_mask), "img": worker_memmap_handle(intensity_image), "seed": worker_memmap_handle(seed_mask)}
        workers = max(1, min(int(plan.workers), len(tasks))) if all(handles.values()) and plan.fits else 1
        pool = mp.get_context("spawn").Pool(processes=workers, initializer=_init, initargs=(handles,)) if workers > 1 else None

        def run(batch, desc):
            out = []
            bar = tqdm(total=len(batch), desc=desc, unit="chunk", dynamic_ncols=True)
            try:
                it = pool.imap(_chunk_worker, batch) if pool is not None else None
                for t in batch:
                    resource_budget.check_cancelled()
                    if it is None:
                        res = _chunk(segmentation_mask, intensity_image, seed_mask, *t)
                    else:
                        while True:
                            try:
                                res = it.next(timeout=1.0)
                                break
                            except mp.TimeoutError:
                                resource_budget.check_cancelled()
                    out.append(res)
                    bar.update(1)
                    bar.set_postfix(workers=workers, joins=sum(len(e[6]) for r in out for e in r))
            finally:
                bar.close()
            return out

        try:
            results = run(tasks, "Elongated chunks")
            given = []
            for ci, task in enumerate(tasks):
                lo = np.array([h.start for h in task[1]]) * sp
                hi = np.array([h.stop for h in task[1]]) * sp
                imports, taken = {}, {}
                for cj, res in enumerate(results):
                    if cj == ci:
                        continue
                    for e in res:
                        for c in e[7]:
                            if not np.any(np.all((c["P"] >= lo) & (c["P"] < hi), 1)):
                                continue
                            seen = taken.setdefault(e[0], set())
                            if seen & set(c["members"]):
                                continue
                            seen.update(c["members"])
                            imports.setdefault(e[0], []).append(c)
                if imports:
                    given.append((ci, imports))
            if given:
                for (ci, _), res in zip(given, run([tasks[ci] + (imp,) for ci, imp in given], "Elongated chunks (hand-over)")):
                    results[ci] = res
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        for res in results:
            for lbl, fm, sid, fc, pc, rr, jn, _ in res:
                seeded.add(lbl)
                flat_final[fm] = sid
                if flat_conf is not None:
                    flat_conf[fc] = np.maximum(flat_conf[fc], pc)
                for k, fi, val in rr:
                    recs.setdefault(k, []).append((fi, val))
                joins.extend(jn)
    best = {}
    for ka, kb, n in joins:
        key = (min(ka, kb), max(ka, kb))
        best[key] = max(best.get(key, 0), n)
    joins = [(ka, kb, n) for (ka, kb), n in sorted(best.items())]
    top = int(np.asarray(seed_mask).max()) + 1
    root = np.arange(top)

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for ka, kb, _ in sorted(joins):
        ra, rb = find(ka), find(kb)
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(top)])
    label = np.zeros(top, np.int64)
    nxt = 1
    for lbl, sl in enumerate(objs, 1):
        if sl is None:
            continue
        out = final[sl]
        own = np.asarray(segmentation_mask[sl]) == lbl
        if lbl not in seeded:
            out[own] = nxt
            nxt += 1
            continue
        sid = np.asarray(out)[own].astype(np.int64)
        for r in np.unique(roots[sid[sid > 0]]):
            label[r] = nxt
            nxt += 1
        w = np.where(sid > 0, label[roots[sid]], 0)
        if np.any(w == 0):
            w = np.where(w == 0, nxt, w)
            nxt += 1
        out[own] = w
    grouped = {}
    for k in sorted(recs):
        lab = int(label[roots[k]])
        if lab == 0:
            continue
        grouped.setdefault(lab, []).extend(recs[k])
    out_records = []
    for lab in sorted(grouped):
        fi = np.concatenate([a for a, _ in grouped[lab]])
        val = np.concatenate([b for _, b in grouped[lab]])
        o = np.lexsort((-val.astype(np.int64), fi))
        fi, val = fi[o], val[o]
        keep = np.r_[True, fi[1:] != fi[:-1]]
        fi, val = fi[keep], val[keep]
        g = np.stack(np.unravel_index(fi, shape), 1)
        out_records.append((lab, fi.astype(np.uint32), val, np.r_[g.min(0), g.max(0) + 1].astype(np.int32)))
    merged = [(int(label[roots[ka]]), ka, kb, n) for ka, kb, n in sorted(joins)]
    return out_records, merged