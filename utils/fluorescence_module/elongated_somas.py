import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

SOMA_SHAPES = ("compact", "elongated")
SIGMA_UM = (0.5, 0.25, 0.25)
MAX_TILT = 0.7
SIGNAL = 2.0
SEED_UM = 3.0
STRAIGHT = 0.9
ALONE_UM = 1.5
LATERAL_UM = 0.4
CROWD = 0.1
NOISE_VOX = 10
EDT_CHUNK = 128


def _edt(mask, sp):
    out = np.zeros(mask.shape, np.float32)
    n = mask.shape[2]
    for a in range(0, n, EDT_CHUNK):
        b = min(n, a + EDT_CHUNK)
        m = 16
        while True:
            lo, hi = max(0, a - m), min(n, b + m)
            d = ndimage.distance_transform_edt(mask[:, :, lo:hi], sampling=sp)[:, :, a - lo:b - lo]
            if (lo == 0 and hi == n) or d.max() <= m * sp[2]:
                break
            m *= 2
        out[:, :, a:b] = d
    return out


def _hessian(img, region, sp, inner, cval):
    sig = np.asarray(SIGMA_UM)
    h = np.empty((int(region.sum()), 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            order = [0, 0, 0]
            order[i] += 1
            order[j] += 1
            v = ndimage.gaussian_filter(img, sig / sp, order=order, mode="constant", cval=cval)[inner][region]
            v = v * sig[i] * sig[j] / (sp[i] * sp[j])
            h[:, i, j] = v
            h[:, j, i] = v
    w, v = np.linalg.eigh(h)
    o = np.argsort(np.abs(w), axis=1, kind="stable")
    w = np.take_along_axis(w, o, 1)
    v = np.take_along_axis(v, o[:, None, :], 2)
    t = np.where((w[:, 1] < 0) & (w[:, 2] < 0), np.sqrt(np.abs(w[:, 1] * w[:, 2])), 0).astype(np.float32)
    return t, v, h


def _anchors(t, v, region, sp):
    dense = np.zeros(region.shape, np.float32)
    dense[region] = t
    pts = np.argwhere(region).astype(np.float32)
    d = v[:, :, 0] * np.asarray(SIGMA_UM)
    keep = (t > 0) & (np.abs(d[:, 0]) <= MAX_TILT * np.linalg.norm(d, axis=1))
    for k in (1, 2):
        step = v[:, :, k] * np.asarray(SIGMA_UM) / sp
        for sgn in (-1.0, 1.0):
            keep &= t >= ndimage.map_coordinates(dense, (pts + sgn * step).T, order=1)
    ridge = np.zeros(region.shape, bool)
    ridge[region] = keep
    line = skeletonize(ridge)
    nb = ndimage.convolve(line.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant")
    return ndimage.label(line & (nb < 4), np.ones((3, 3, 3)))[0]


def _seeds(anchors, sp):
    pts = np.argwhere(anchors > 0)
    lab = anchors[tuple(pts.T)]
    x = pts * sp
    tree = cKDTree(x)
    sizes = np.bincount(lab)
    o = np.argsort(lab, kind="stable")
    cuts = np.flatnonzero(np.diff(lab[o])) + 1
    seeds = []
    lines = []
    for idx in np.split(o, cuts):
        if len(idx) < 4:
            continue
        xk = x[idx]
        c = xk.mean(0)
        _, sv, vt = np.linalg.svd(xk - c, full_matrices=False)
        u = vt[0]
        if sv[0] ** 2 < STRAIGHT * np.sum(sv ** 2) or np.ptp((xk - c) @ u) < SEED_UM:
            continue
        lines.append(lab[idx[0]])
        crowded = 0
        for p, nb in zip(xk, tree.query_ball_point(xk, ALONE_UM)):
            nb = np.asarray(nb)
            nb = nb[(lab[nb] != lab[idx[0]]) & (sizes[lab[nb]] >= NOISE_VOX)]
            if len(nb):
                w = x[nb] - p
                if np.any(np.linalg.norm(w - np.outer(w @ u, u), axis=1) > LATERAL_UM):
                    crowded += 1
        if crowded <= CROWD * len(idx):
            seeds.append(lab[idx[0]])
    return np.asarray(seeds, int), np.asarray(lines, int)


def _prepare(lbl, box, segmentation_mask, intensity_image, sp):
    own = np.asarray(segmentation_mask[box]) == lbl
    pad = [int(np.ceil(4 * s / q)) for s, q in zip(SIGMA_UM, sp)]
    big = tuple(slice(max(0, b.start - p), min(m, b.stop + p)) for b, p, m in zip(box, pad, segmentation_mask.shape))
    inner = tuple(slice(b.start - g.start, b.stop - g.start) for b, g in zip(box, big))
    own_b = np.asarray(segmentation_mask[big]) == lbl
    img = np.asarray(intensity_image[big], np.float32)
    img /= max(float(np.percentile(img[own_b], 99.5)), 1e-6)
    sm = ndimage.gaussian_filter(img, np.asarray(SIGMA_UM) / sp)[inner]
    seg = np.asarray(segmentation_mask[box])
    bg = float(np.median(sm[seg == 0]))
    dt = _edt(own_b, sp)
    dtp = dt[inner].copy()
    dt /= max(float(np.percentile(dt[own_b], 99)), 1e-6)
    grow = ndimage.binary_dilation(own, iterations=2) | ((sm >= SIGNAL * bg) & (seg == 0))
    comp = ndimage.label(grow, np.ones((3, 3, 3)))[0]
    region = np.isin(comp, np.unique(comp[own]))
    del grow, comp, own_b, seg
    inside = own[region]
    ti, vi, hi = _hessian(img, region, sp, inner, bg)
    ti /= max(float(np.percentile(ti[inside], 99)), 1e-6)
    tm, vm, _ = _hessian(dt, region, sp, inner, 0.0)
    tm /= max(float(np.percentile(tm[inside], 99)), 1e-6)
    del dt
    use = ti >= tm
    t = np.maximum(ti, tm)
    v = np.where(use[:, None, None], vi, vm)
    del ti, vi, tm, vm, use
    bri = np.log(np.maximum(sm[region], 1e-6)).astype(np.float32)
    grad = np.stack([np.gradient(sm, sp[i], axis=i)[region] if sm.shape[i] > 1 else np.zeros(int(region.sum()), np.float32) for i in range(3)], 1).astype(np.float32)
    return own, region, t, v, bri, {"h": hi, "dt": dtp[region], "bg": bg, "grad": grad}


def _elongated_label_candidates(lbl, sl, segmentation_mask, intensity_image, params):
    box = tuple(sl)
    own = np.asarray(segmentation_mask[box]) == lbl
    coords = (np.argwhere(own) + np.array([s.start for s in box])).astype(np.int32)
    if len(coords) == 0:
        return [], {}
    score = np.zeros(len(coords), np.float32)
    if intensity_image is not None and own.ndim == 3:
        sp = np.asarray(params.spacing, float)
        own, region, t, v, _, _ = _prepare(lbl, box, segmentation_mask, intensity_image, sp)
        anchors = _anchors(t, v, region, sp)
        del v, t
        seeds, lines = _seeds(anchors, sp)
        pts = np.argwhere((anchors > 0) & own)
        lab = anchors[tuple(pts.T)]
        keep = np.isin(lab, lines)
        pts, lab = pts[keep], lab[keep]
        o = np.argsort(lab, kind="stable")
        base = np.array([s.start for s in box])
        out = []
        for g in np.split(o, np.flatnonzero(np.diff(lab[o])) + 1):
            if not len(g):
                continue
            c = (pts[g] + base).astype(np.int32)
            out.append({"coords": c, "vol": len(c), "score": 1.0, "rank_vals": np.full(len(c), 1.0 if lab[g[0]] in seeds else 0.5, np.float32)})
        return out, {}
    return [{"coords": coords, "vol": len(coords), "score": 1.0, "rank_vals": score}], {}