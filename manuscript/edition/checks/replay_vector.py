"""Independent vector check for figures 1, 7 and 8. Run python -B from the Wedge root.

The entry normal is axial. At the exit, preserve the tangential component
of optical momentum and reconstruct the positive normal component in air.
Vector products are bilinear to keep the derivative computation analytic.
This is a numerical comparison, not a directed-rounding certificate.
"""
import csv
import json
import os
from pathlib import Path
import sys

for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
from scipy.spatial import cKDTree

root = Path.cwd()
full = root / 'research/full18'
sys.path.insert(0, str(full / 'feasibility_2026_11_18'))
import blind_fit


def dot(u, v):
    return np.sum(u * v, axis=-1, keepdims=True)


def unit(v):
    return v / np.sqrt(dot(v, v))


def normal_momentum(tangential, n):
    return np.sqrt(n**2 - dot(tangential, tangential))


def trace(x, times):
    """Columns use signed slopes, initial phases in turns and launch slopes."""
    x = np.atleast_2d(x)[:, None, :]
    t = np.asarray(times).reshape(1, -1, 1)
    tilt = x[..., 14:16]
    p = x[..., 16:18] + 6 * tilt
    ray = unit(np.concatenate((tilt, np.ones_like(tilt[..., :1])), axis=-1))
    for j in range(3):
        angle = 2 * np.pi * (x[..., j:j+1] * t + x[..., j+6:j+7])
        slope = x[..., j+3:j+4] * np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)
        n = x[..., 9+j:10+j]
        q = ray[..., :2]
        glass = np.concatenate((q, normal_momentum(q, n)), axis=-1) / n
        h = unit(np.concatenate((-slope, np.ones_like(angle)), axis=-1))
        distance = (3 + dot(p, slope)) / (glass[..., 2:3] - dot(slope, glass[..., :2]))
        tangential = n * (glass - dot(glass, h) * h)
        ray = tangential + normal_momentum(tangential, 1) * h
        next_plane = 3 + (x[..., 13:14] if j != 2 else x[..., 12:13])
        air = (next_plane - distance * glass[..., 2:3]) / ray[..., 2:3]
        if not (np.all(air.real > 0) and np.all(distance.real > 0)
                and np.all(ray[..., 2:3].real > 0) and np.all(dot(glass, h).real > 0)):
            raise ArithmeticError('unphysical ray')
        p = p + distance * glass[..., :2] + air * ray[..., :2]
    return p


def slopes(x):
    x = x.copy()
    x[..., 3:6] = np.tan(np.pi / 180 * x[..., 3:6])
    x[..., 6:9] /= 360
    x[..., 14:16] = np.tan(np.pi / 180 * x[..., 14:16])
    return x


def conditioning():
    scale = np.array([1] * 9 + [.01] * 3 + [1] * 6)
    discrepancy = 0
    for m in [17, 200]:
        t = np.arange(m) / 20
        for a in np.logspace(-6, 1, 141):
            setting = np.array([1.3, -1.9, .7, 12, 9, a, 10, -13, 6, 1.475, 1.525, 1.500,
                                125, 8, 1, -1.5, 2, -3])
            chart = slopes(setting + 1e-20j * np.diag(scale))
            jac = trace(chart, t).imag.reshape(18, -1).T * (1000 / np.sqrt(2*m)) / 1e-20
            chart[:, 6:9] *= 2 * np.pi
            other = blind_fit.forward_batch(chart, times=t).imag * (1000 / np.sqrt(2*m)) / 1e-20
            discrepancy = max(discrepancy, np.linalg.norm(other - jac) / np.linalg.norm(other))
            if m == 17 and abs(np.log10(a) - round(np.log10(a))) < 1e-6:
                _, s, vt = np.linalg.svd(jac, full_matrices=False)
                print('angle, c, third index, third phase', a, s[-1], abs(vt[-1, 11]), abs(vt[-1, 8]))
    print('Largest relative Frobenius discrepancy', discrepancy)
    if not discrepancy < 1e-13:
        raise ArithmeticError('derivative comparison')


def markers(data):
    path = full / 'geometric_inverse_2026_12_22/common.json'
    settings = json.loads(path.read_text(encoding='utf-8-sig'))['rows']
    with (data / 'Thorlabs.csv').open(encoding='utf-8-sig', newline='') as stream:
        source = list(csv.DictReader(stream))
    combined = []
    for tag, row in settings.items():
        points = [p for p in source if p['panel'] == tag[:2]]
        src = np.array([[float(p[k]) for k in ['x_mm', 'y_mm']] for p in points])
        reported = np.array([float(p['independent_um']) for p in points])
        x = row['x']
        n = 2**17
        t = np.arange(n) / n
        shift = np.array(row['shift'])

        def curve(u):
            return trace(np.array(x), u)[0] + shift

        grid = curve(t)
        reverse = cKDTree(src)
        ix = np.argsort(reverse.query(grid)[0])[-20:]
        a, b = t[ix] - 1/n, t[ix] + 1/n
        for _ in range(42):
            l, h = (2*a+b)/3, (a+2*b)/3
            left = reverse.query(curve(l))[0] > reverse.query(curve(h))[0]
            a, b = np.where(left, a, l), np.where(left, h, b)
        rev = np.max(reverse.query(curve((a+b)*.5))[0]) * 1000
        ix = cKDTree(grid).query(src)[1]
        a, b = t[ix] - 1/n, t[ix] + 1/n

        def distance(u):
            return np.linalg.norm(curve(u) - src, axis=1) * 1000

        for _ in range(40):
            l, h = (2*a+b)/3, (a+2*b)/3
            left = distance(l) < distance(h)
            a, b = np.where(left, a, l), np.where(left, h, b)
        ds = distance((a+b)/2)
        np.testing.assert_allclose(ds, reported, atol=1e-8, rtol=0)
        combined.extend(ds)
        print(tag, 'RMS, max, reverse max (um)', np.sqrt(np.mean(ds**2)), max(ds), rev)
    print('Pooled count, RMS, median, within 50 um', len(combined),
          np.sqrt(np.mean(np.square(combined))), np.median(combined), sum(d <= 50 for d in combined))


if __name__ == '__main__':
    setting = np.r_[0, 0, 0, .30, -.23, .10, 0, 0, 0, 1.50, 1.52, 1.50,
                    20, 5, np.tan(.03), 0, -2, 0]
    print('Figure 1, intercept (mm)', trace(setting, [0])[0, 0])
    conditioning()
    markers(Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'paper_optics/working/data')

