"""Certified inverse launch direction at fixed mechanical stack and source.

All proof calculations use exact rationals. Only propose() needs NumPy/SciPy.
Lengths and direction cosines are in the convention of full18/REPORT.md.
"""

from fractions import Fraction as Q
from math import isqrt


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def minus(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def scale(k, x):
    return tuple(k * a for a in x)


def sqrt_up(x):
    """Upper rational bound for sqrt(x), excess at most 2**-80."""
    if x < 0:
        raise ValueError("negative radicand")
    den = 1 << 80
    t = x * den**2
    i = isqrt(t.numerator // t.denominator)
    return Q(i if i * i == t else i + 1, den)


def norm_up(x):
    return sqrt_up(dot(x, x))


def layout(stack):
    g, d = Q(stack["gap"]), Q(stack["distance"])
    if g <= 0 or d <= 0 or len(stack["prisms"]) != 3:
        raise ValueError("expected three prisms and positive distances")
    planes, indices = [], [Q(1)]
    for j, prism in enumerate(stack["prisms"]):
        ux, uy, n = map(Q, prism)
        if n <= 1:
            raise ValueError("expected glass index > 1")
        base = 6 + j * (3 + g)
        planes.extend([((0, 0, 1), base), ((-ux, -uy, 1), base + 3)])
        indices.extend([n, Q(1)])
    return planes, indices, 15 + 2 * g + d


def bounds(stack, source, spot, eta, proof):
    """An outer ball for every compatible beam, and a strict nominal-ray test.

    A true componentwise error at most eta is allowed on this spot. Nominal
    means the exact spot center. The first two center entries are transverse.
    """
    planes, indices, screen_z = layout(stack)
    b, y, eta = tuple(map(Q, source)), tuple(map(Q, spot)), Q(eta)
    if len(b) != 2 or len(y) != 2 or eta < 0:
        raise ValueError("expected two planar points and nonnegative error")
    points = [(*b, 0)]
    for (normal, h), xy in zip(planes, proof["hits"], strict=True):
        xy = tuple(map(Q, xy))
        points.append((*xy, h - dot(normal[:2], xy)))
    points.append((*y, screen_z))
    segments = [minus(v, u) for u, v in zip(points[:-1], points[1:])]
    ps = [tuple(map(Q, proof["launch"]))]
    for (normal, _), jump in zip(planes, proof["jumps"], strict=True):
        ps.append(plus(ps[-1], scale(Q(jump), normal)))
    # A common contraction preserves tangential continuity at every interface.
    denom = max([Q(1)] + [norm_up(p) / n for p, n in zip(ps, indices)])
    ps = [scale(1 / denom, p) for p in ps]
    upper = sum(n * norm_up(v) for n, v in zip(indices, segments))
    lower = sum(dot(p, v) for p, v in zip(ps, segments))
    gap = upper - lower
    e0 = sqrt_up(gap / 3)
    # Distance of the hard-error screen square to the last tilted plane.
    m, h = planes[-1]
    axial = abs(dot(m, points[-1]) - h) - eta * sum(map(abs, m[:2]))
    last_length = max(Q(0), axial / norm_up(m))
    delta = sqrt_up(2 * eta**2)
    # Even when the screen square meets the exit plane the first flight is >=6.
    drift = sqrt_up(delta / 3)
    if last_length > 0:
        drift = min(drift, sqrt_up(delta**2 / (24 * last_length)))

    # Locate every minimizing vertex by following the dual directions.
    # A right-hand plane has equation a.x=h, with ||a|| >= 1.
    location = points[0]
    radius = Q(0)
    nominal_strict = True
    prev_normal = (0, 0, 1)
    for p, n, (a, h) in zip(ps, indices, planes + [((0, 0, 1), screen_z)]):
        w = scale(1 / n, p)
        # A strict ray must have positive axial travel and positive normal
        # momentum on both sides of every interface. These latter conditions
        # are checked on its actual direction below.
        a_norm = norm_up(a)
        cross = dot(a, w)
        height = h - dot(a, location)
        length_lo = (height - a_norm * radius) / a_norm
        if cross <= 0 or length_lo <= 0:
            nominal_strict = False
            break
        momentum_err = sqrt_up(2 * n * gap / length_lo)
        if (p[2] <= momentum_err or dot(a, p) <= a_norm * momentum_err
                or dot(prev_normal, p) <= norm_up(prev_normal) * momentum_err):
            nominal_strict = False
            break
        location = plus(location, scale(height / cross, w))
        defect = sqrt_up(2 * upper * gap / n)
        # ||I - w a^T/(a.w)||_2 = ||w|| ||a||/(a.w) for this
        # oblique projection in three dimensions.  ||w|| <= 1.
        radius = (a_norm / cross) * (radius + defect)
        prev_normal = a
    return {"center": ps[0], "radius": e0 + drift, "gap": gap,
            "nominal_strict": nominal_strict, "last_length_lower": last_length}


def perturbed_gap(stack, source, spot, eta, proof, variation):
    """Uniform optical-action gap for this source across a class of stacks.

    variation gives absolute gap, distance, index and Euclidean slope errors
    around stack. Only the mechanical quantities vary in this routine.
    """
    planes, indices, screen_z = layout(stack)
    dg, dd, dn, du = (Q(variation[k]) for k in ("gap", "distance", "index", "slope"))
    eta = Q(eta)
    if min(dg, dd, dn, du, eta) < 0 or min(indices[1::2]) - dn < 1:
        raise ValueError("invalid displacement bounds or lower index")
    b, y = tuple(map(Q, source)), tuple(map(Q, spot))
    p = tuple(map(Q, proof["launch"]))
    ps, ps_err = [p], [Q(0)]
    points = [(*b, 0)]
    z_err, jumps = [Q(0)], tuple(map(Q, proof["jumps"]))
    height_cost = Q(0)
    for j, ((a, h), point, jump) in enumerate(zip(planes, proof["hits"], jumps, strict=True)):
        xy = tuple(map(Q, point))
        tilt_err = du if j % 2 else Q(0)
        points.append((*xy, h - dot(a[:2], xy)))
        height_err = (j // 2) * dg
        z_err.append(height_err + tilt_err * norm_up(xy))
        height_cost += abs(jump) * height_err
        ps.append(plus(ps[-1], scale(jump, a)))
        ps_err.append(ps_err[-1] + abs(jump) * tilt_err)
    points.append((*y, screen_z))
    z_err.append(2 * dg + dd)
    upper, lower, contraction = Q(0), Q(0), Q(1)
    for j, (mom, pm_err, n) in enumerate(zip(ps, ps_err, indices)):
        ni_err = dn if j % 2 else Q(0)
        seg = minus(points[j+1], points[j])
        upper += (n + ni_err) * (norm_up(seg) + z_err[j] + z_err[j+1])
        lower += dot(mom, seg)
        contraction = max(contraction, (norm_up(mom) + pm_err) / (n - ni_err))
    lower -= height_cost + ps_err[-1] * norm_up(y) + abs(ps[-1][2]) * z_err[-1]
    gap = upper - lower / contraction
    # Moving the endpoint changes the primal length by at most ||dy||,
    # and the feasible dual value by at most ||dy|| (terminal index is one).
    return scale(1 / contraction, p), gap + 2 * sqrt_up(2 * eta**2)


def propose(stack, source, spot):
    """Minimize optical length to propose primal vertices and normal jumps."""
    import numpy as np
    from scipy.optimize import minimize, root

    planes, indices, screen_z = layout(stack)
    normals = np.array([m for m, _ in planes], dtype=float)
    heights = np.array([h for _, h in planes], dtype=float)
    indices = np.array(indices, dtype=float)
    start = np.array([*map(float, source), 0.0])
    end = np.array([*map(float, spot), float(screen_z)])
    straight = end - start
    def fallback():
        # Feasible at intersecting planes and zero-length minimizing segments.
        return {"hits": [["0", "0"] for _ in planes], "launch": ["0"] * 3,
                "jumps": ["0"] * len(planes)}
    denominators = normals @ straight
    if np.any(denominators == 0):
        return fallback()
    init = start + ((heights - normals @ start) / denominators)[:, None] * straight
    if np.min(np.linalg.norm(np.diff(np.vstack([start, init, end]), axis=0), axis=1)) < 1e-12:
        return fallback()

    def eval_path(flat, details=False):
        xy = flat.reshape(6, 2)
        z = heights - (normals[:, :2] * xy).sum(axis=1)
        seg = np.diff(np.vstack([start, np.column_stack([xy, z]), end]), axis=0)
        lengths = np.linalg.norm(seg, axis=1)
        mom = indices[:, None] * np.divide(seg, lengths[:, None],
                                           out=np.zeros_like(seg), where=lengths[:, None] > 0)
        jumps = np.diff(mom, axis=0)
        if details:
            return mom[0], jumps[:, 2]
        grad = -jumps[:, :2] + normals[:, :2] * jumps[:, 2, None]
        return indices @ lengths, grad.ravel()

    result = minimize(eval_path, init[:, :2].ravel(), jac=True, method="BFGS",
                      options={"gtol": 2e-13, "maxiter": 600})
    # Near a minimizer the objective rounds to a constant while its tangential
    # momentum residual still has several useful digits.
    refined = root(lambda xy: eval_path(xy)[1], result.x, tol=2e-12)
    vertices = min([result.x, refined.x],
                   key=lambda xy: np.linalg.norm(eval_path(xy)[1]))
    p0, jumps = eval_path(vertices, details=True)
    if not all(np.isfinite(arr).all() for arr in (vertices, p0, jumps)):
        return fallback()
    def snap(x):
        return str(Q(round(float(x) * (1 << 53)), 1 << 53))
    return {"hits": [[snap(v) for v in xy] for xy in vertices.reshape(6, 2)],
            "launch": [snap(v) for v in p0], "jumps": [snap(v) for v in jumps]}
