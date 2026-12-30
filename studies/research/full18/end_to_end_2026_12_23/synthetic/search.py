"""Additional blind hypotheses. No numerical score constitutes evidence."""
from fractions import Fraction as Q
from itertools import permutations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from research.full18.window_inverse_2026_12_22 import propose


def centered(p):
    x0, y0 = p[0]
    rows = np.asarray([(x-x0, y-y0) for x, y in p], float)
    mean = rows.mean(axis=0)
    z = propose._z(rows-mean)
    center = tuple(Q(str(float(v)))+b for v, b in zip(mean, p[0]))
    return z, center


def polar_fit(p, e, lower):
    """Single-valued angular ordering around an estimated center."""
    if len(p) < 12:
        return None
    z, center = centered(p)
    path = z[np.argsort(np.angle(z))]
    path = np.roll(path, -int(np.argmax(abs(path-np.roll(path, 1)))))
    if np.max(abs(np.diff(path))) > max(.15*np.max(abs(path)), 4*float(e)):
        return None
    y = path[np.rint(np.linspace(0, len(p)-1, min(400, len(p)))).astype(int)]
    t = np.linspace(0, 1, len(y))
    points = propose._xy(z)
    tree = cKDTree(points)
    for k, seeds in enumerate(propose._tones(y, t, 4, 2), start=1):
        if k < max(2, lower):
            continue
        for _, f, c, _ in seeds:
            err, u, coef, times = propose._warp(y, t, f, c)
            if err > 3*float(e):
                continue
            for order in permutations(range(k)):
                x = propose._layout(u, coef, order)
                _, v, offset = propose._fit(y, times, x, k, float(e))
                if v is None:
                    continue
                b = np.array([offset.real, offset.imag])
                score, v = propose._score(v, b, points, tree, float(e))
                if score < 1.2*float(e):
                    shift = [a+Q(str(float(d))) for a, d in zip(center, b)]
                    w = propose._proof(p, e, v, shift)
                    if w:
                        return dict(w, kind='continuous_v1')


def radial_fit(p, e):
    """Fit spokes via three integer speeds congruent modulo the arm count."""
    if len(p) < 12:
        return None
    z, center = centered(p)
    radius = abs(z).max()
    unit = propose._unit(z[abs(z) > radius/10])
    if len(unit) < 10:
        return None
    for arms in (3, 5, 7, 9):
        concentration = (unit**arms).mean()
        if abs(concentration) > .995:
            break
    else:
        return None
    theta = np.angle(concentration)/(2*np.pi*arms)
    pitch = np.max(np.diff(np.sort(np.r_[0., abs(z)])))
    tol = float(e)
    margin = .94*np.sqrt(max(0., tol**2-(pitch/2)**2))
    # In a frame on the first arm, each half-sector should run from
    # near the tip to near the common hub with small lateral deviation.
    t = np.linspace(0, .5/arms, 220)
    x = np.zeros(18)
    d = (arms-1)//2
    x[:3] = [d+arms, d, d-arms]
    x[9:12] = 1.52
    x[12:14] = np.clip(2.5*radius, 20, 200), 6
    amplitudes = radius*np.array([1/16, 1/2, 5/12])
    x[3:6] = np.clip(amplitudes/.52/(x[12]+np.array([16, 8, 0])), .001, .32)

    def loss(v, sharpen=False):
        x[3:6], x[9:14] = v[:3], v[3:]
        image, _, _, guards, _ = propose.snell._rays(x, t, False)
        lateral = image[:, 1]
        if sharpen:
            lateral = np.maximum(abs(lateral)-margin, 0)
        tip_tol, hub_tol = ((.983*tol, .983*tol) if sharpen else (.68*tol, .95*tol))
        return np.r_[lateral, 8*max(0, abs(image[0, 0]-radius)-tip_tol),
                     8*max(0, np.linalg.norm(image[-1])-hub_tol), guards*100]

    v = np.r_[x[3:6], x[9:14]]
    for sharpen in (False, True):
        v = least_squares(loss, v, args=(sharpen,), max_nfev=100,
                          bounds=([.001]*3+[1.1]*3+[20, .5],
                                  ([.32491 if sharpen else .3249]*3+
                                   [1.55]*3+[200, 15]))).x
    loss(v)
    x[6:9] = theta
    w = propose._proof(p, e, x, center)
    if w:
        return dict(w, kind='continuous_v1')
