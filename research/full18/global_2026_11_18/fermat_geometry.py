"""Corner certificates for full source, gap and distance priors.

For fixed (possibly perturbed) face normals and indices, interpolate the
vertices of feasible corner paths multilinearly in (b_x,b_y,g,d). The
interface offsets and endpoints are affine, so interpolated vertices are
feasible for the optical-length minimization. Convexity of each segment norm
bounds the interior primal value by interpolation of the corner values. A
common dual normal-jump sequence has an affine dual value on this box. Thus
the same interpolation bounds each interior primal-dual gap. For a physical
common launch q, q_z>0, every upper bound G gives (p0+G*ez/6).q>=1. The
averaged two-sample cap interpolates. If its squared norm is <1 at all
corners, convexity excludes the whole box including its boundaries.

The rigid-stack dual at each sample has launch p and six normal jumps.
Tilting a plane by at most du changes only the two transverse components
of subsequent momenta. At segment j their error norm is E_j, the sum of
abs(jump)*du over earlier tilted interfaces. One shared divisor D >= 1
enforces every perturbed norm bound, using
sqrt((norm(p_xy)+E_j)^2+p_z^2) / (n_j-dn_j). It depends only on the chosen
dual and optics, so the launch center p/D stays fixed throughout a box.

For a trial path with fixed transverse hits, the true segment has the same
horizontal displacement r_xy and an axial coordinate in [z_minus,z_plus].
Its Fenchel defect is bounded by the larger of the two endpoint values

    (n_j+dn_j)*norm((r_xy,z)) - (p_xy.r_xy+p_z*z-E_j*norm(r_xy))/D.

This uses convexity in z and the transverse support bound on the perturbed
momentum. Summing these upper bounds and adding 2*sqrt(2)*eta for movement
of the final spot gives the corner gap used in the common launch cap.
All acceptance, coverage and replay calculations use rational arithmetic
with outward square roots. Only witness generation needs NumPy.

One native realization has tan(wedge)=(.3,.3,.05), zero initial phases,
and speeds (-1/30,1/15,0) Hz. Each speed can be shifted independently by
any multiple of 2/15 Hz within the original prior: both sampled face slopes
are unchanged at times 0 and 7.5 s. This gives 53*52*53 speed triples.
"""

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

from fermat import Q, dot, layout, minus, norm_up, plus, scale, sqrt_up
from fermat_check import observations, stacks


HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "fermat_geometry.json"
DOMAIN = ((Q(-5), Q(5)), (Q(-5), Q(5)), (Q(2), Q(15)), (Q(50), Q(200)))
OPTICS = {"slope": Q(1, 5000), "index": Q(1, 12500), "gap": 0, "distance": 0}
DEN = 1 << 26


def corner_points(box):
    return product(*box)


def center(box):
    return tuple((a + b) / 2 for a, b in box)


def divide(box, axis):
    low, high = box[axis]
    mid = (low + high) / 2
    return (
        box[:axis] + (span,) + box[axis + 1 :] for span in ((low, mid), (mid, high))
    )


def key(point):
    return ",".join(map(str, point))


def at_geometry(point):
    return [{**stk, "gap": point[2], "distance": point[3]} for stk in stacks()]


def smooth_proposal(stack, source, spot):
    """Newton proposals for the strictly convex log-barrier optical action.

    The seven length epigraph slacks are eliminated analytically. Keeping
    a positive barrier handles an optimum with a zero-length segment.
    The verified inequalities never assume that Newton converged.
    """
    import numpy as np
    from fermat import layout

    planes, indices, screen = layout(stack)
    n = np.array(indices, dtype=float)
    nodes = np.zeros((8, 3, 12))
    base = np.zeros((8, 3))
    base[0] = [*source, 0]
    base[-1] = [*spot, screen]
    for j, (a, h) in enumerate(planes):
        nodes[j + 1, :, 2 * j : 2 * j + 2] = [
            [1, 0],
            [0, 1],
            [-float(a[0]), -float(a[1])],
        ]
        base[j + 1, 2] = h
    M = np.diff(nodes, axis=0)
    c = np.diff(base, axis=0)
    xy = np.tile(np.array(source, dtype=float), 6)
    eye = np.eye(3)
    for mu in (1, 0.1, 0.01, 0.001, 0.0001, 0.00001):
        alpha = mu / n

        def value(x):
            r = M @ x + c
            R = np.sqrt(alpha**2 + (r * r).sum(axis=1))
            return n @ (R - alpha * np.log(alpha + R))

        for _ in range(32):
            r = M @ xy + c
            R = np.sqrt(alpha**2 + (r * r).sum(axis=1))
            t = alpha + R
            p = n[:, None] * r / t[:, None]
            grad = np.einsum("ijk,ij->k", M, p)
            if np.max(np.abs(grad)) < 1e-9:
                break
            H = (n / t)[:, None, None] * (
                eye - (r[:, :, None] * r[:, None, :]) / (t * R)[:, None, None]
            )
            hess = (M.transpose(0, 2, 1) @ H @ M).sum(axis=0)
            step = np.linalg.solve(hess, -grad)
            old = value(xy)
            step_fraction = 1
            for _ in range(28):
                trial = xy + step_fraction * step
                if value(trial) <= old + 1e-4 * step_fraction * (grad @ step) + 1e-14:
                    break
                step_fraction /= 2
            xy = trial
    r = M @ xy + c
    t = alpha + np.sqrt(alpha**2 + (r * r).sum(axis=1))
    p = n[:, None] * r / t[:, None]
    return [round(float(v) * DEN) for v in xy], [
        round(float(v) * DEN) for v in [*p[0], *np.diff(p[:, 2])]
    ]


def make_paths(point, data):
    proposals = [
        smooth_proposal(s, point[:2], y) for s, y in zip(at_geometry(point), data)
    ]
    return tuple(map(list, zip(*proposals, strict=True)))


@lru_cache(32768)
def primal_segments(point, sample, y, hv):
    planes, indices, screen = layout(at_geometry(point)[sample])
    du, dn = Q(OPTICS["slope"]), Q(OPTICS["index"])
    xy = [Q(x, DEN) for x in hv]
    nodes, ze = [(*point[:2], 0)], [Q(0)]
    for j, ((normal, height), um, vm) in enumerate(
        zip(planes, xy[::2], xy[1::2], strict=True)
    ):
        u = (um, vm)
        nodes.append((*u, height - dot(normal[:2], u)))
        err = du if j % 2 else Q(0)
        ze.append(err * norm_up(u))
    nodes.append((*y, screen))
    ze.append(Q(0))
    rows = []
    for j, n in enumerate(indices):
        r = minus(nodes[j + 1], nodes[j])
        nu = n + (dn if j % 2 else 0)
        rz = ze[j] + ze[j + 1]
        zm, zp = r[2] - rz, r[2] + rz
        rows.append(
            (
                r[0],
                r[1],
                norm_up(r[:2]),
                zm,
                zp,
                nu * norm_up((*r[:2], zm)),
                nu * norm_up((*r[:2], zp)),
            )
        )
    return rows


@lru_cache(16384)
def dual_segments(sample, dv):
    planes, indices, _ = layout(stacks()[sample])
    du, dn = Q(OPTICS["slope"]), Q(OPTICS["index"])
    mom = [Q(x, DEN) for x in dv]
    p = tuple(mom[:3])
    ps, pe = [p], [Q(0)]
    for j, ((normal, _), jump) in enumerate(zip(planes, mom[3:], strict=True)):
        ps.append(plus(ps[-1], scale(jump, normal)))
        pe.append(pe[-1] + abs(jump) * (du if j % 2 else 0))
    D = Q(1)
    for j, (pm, er, n) in enumerate(zip(ps, pe, indices)):
        # Normal errors have zero axial component.
        mup = sqrt_up((norm_up(pm[:2]) + er) ** 2 + pm[2] ** 2)
        D = max(D, mup / (n - (dn if j % 2 else 0)))
    return scale(1 / D, p), D, list(zip(ps, pe))


def robust_cap(point, sample, y, hv, dv, eta):
    p, D, dual = dual_segments(sample, tuple(dv))
    segments = primal_segments(tuple(point), sample, tuple(y), tuple(hv))
    loss = Q(0)
    for (rx, ry, rl, zm, zp, um, up), (pm, er) in zip(segments, dual, strict=True):
        loss += (
            max(D * um - pm[2] * zm, D * up - pm[2] * zp)
            - pm[0] * rx
            - pm[1] * ry
            + er * rl
        )
    G = loss / D + 2 * sqrt_up(2 * eta**2)
    return plus(p, (0, 0, G / 6))


def caps_at(point, hits, duals, data, eta):
    caps = [
        robust_cap(point, k, y, hv, dv, eta)
        for k, (y, hv, dv) in enumerate(zip(data, hits, duals, strict=True))
    ]
    avg = scale(Q(1, 2), plus(*caps))
    return dot(avg, avg)


def axis_choice(box):
    # The scores choose an evaluation order only. Every accepted box has
    # a separate exact certificate.
    ds = [float(b - a) for a, b in box]
    d = float(sum(box[3]) / 2)
    weights = [1, 1, 1.3, 65 / (d + 15)]
    return max(range(4), key=lambda j: ds[j] * weights[j])


def volume_fraction(box):
    a = Q(1)
    for (lo, hi), (s, t) in zip(box, DOMAIN):
        a *= (hi - lo) / (t - s)
    return a


def generate(data, eta, depth_limit, verbose):
    paths = lru_cache(None)(lambda pt: make_paths(pt, data))
    hits, duals = {}, {}
    visited = 0

    def visit(box, depth):
        nonlocal visited
        visited += 1
        mid = center(box)
        _, ds = paths(mid)
        corners = list(corner_points(box))
        peak = max(caps_at(c, paths(c)[0], ds, data, eta) for c in corners)
        if verbose and (depth < 3 or visited % 50 == 0):
            print(
                f"cells={visited}, depth={depth}, max norm squared={float(peak):.6f}",
                flush=True,
            )
        if peak < 1:
            for c in corners:
                hits[key(c)] = paths(c)[0]
            duals[key(mid)] = ds
            return "E"
        if depth >= depth_limit:
            return "U"
        axis = axis_choice(box)
        return [axis, *[visit(child, depth + 1) for child in divide(box, axis)]]

    tree = visit(DOMAIN, 0)
    return {
        "scale": DEN,
        "optics": {k: str(v) for k, v in OPTICS.items()},
        "tree": tree,
        "hits": hits,
        "duals": duals,
    }


def replay(receipt, data, eta):
    if receipt["scale"] != DEN or receipt["optics"] != {
        k: str(v) for k, v in OPTICS.items()
    }:
        raise ValueError("witness scale or optical ranges differ")
    excluded, unresolved = 0, 0
    fraction, maximum = Q(0), Q(0)

    def verify(tree, box):
        nonlocal excluded, unresolved, fraction, maximum
        if tree == "U":
            unresolved += 1
            return
        if tree == "E":
            duals = receipt["duals"][key(center(box))]
            peak = max(
                caps_at(c, receipt["hits"][key(c)], duals, data, eta)
                for c in corner_points(box)
            )
            if peak >= 1:
                raise ValueError(f"failed corner certificate at {box}")
            excluded += 1
            maximum = max(maximum, peak)
            fraction += volume_fraction(box)
            return
        if len(tree) != 3 or type(tree[0]) is not int or tree[0] not in range(4):
            raise ValueError("malformed split tree")
        for node, child in zip(tree[1:], divide(box, tree[0]), strict=True):
            verify(node, child)

    verify(receipt["tree"], DOMAIN)
    return {
        "certified_boxes": excluded,
        "unresolved_boxes": unresolved,
        "geometry_coverage": str(fraction),
        "max_squared_norm_upper": str(Q(-(-maximum * 10**9 // 1), 10**9)),
    }


def stress_check(receipt, data, eta):
    """Directly reconstruct perturbed trial paths and duals at the box corners.

    The perturbed feasible dual objective is assembled from its endpoint
    and plane offsets, independently of the per-segment defect expression.
    """
    if not receipt["duals"]:
        return
    dv_pair = next(iter(receipt["duals"].values()))
    for point in corner_points(DOMAIN):
        if key(point) not in receipt["hits"]:
            continue
        for k, (s, y, hv, dv) in enumerate(
            zip(
                at_geometry(point),
                data,
                receipt["hits"][key(point)],
                dv_pair,
                strict=True,
            )
        ):
            du, dn = OPTICS["slope"], OPTICS["index"]
            tilted = [
                (
                    Q(x) + (-1) ** j * 3 * du / 5,
                    Q(v) - 4 * du / 5,
                    Q(n) + (-1) ** j * dn,
                )
                for j, (x, v, n) in enumerate(s["prisms"])
            ]
            planes, indices, screen = layout({**s, "prisms": tilted})
            _, D, _ = dual_segments(k, tuple(dv))
            vals = [Q(a, DEN) / D for a in dv]
            mom = [tuple(vals[:3])]
            xy = [Q(a, DEN) for a in hv]
            obs = (y[0] + eta, y[1] - eta)
            nodes = [(*point[:2], 0)]
            off_cost = Q(0)
            for (normal, h), jx, jy, jump in zip(
                planes, xy[::2], xy[1::2], vals[3:], strict=True
            ):
                nodes.append((jx, jy, h - dot(normal[:2], (jx, jy))))
                mom.append(plus(mom[-1], scale(jump, normal)))
                off_cost += jump * h
            nodes.append((*obs, screen))
            if any(dot(p, p) > n * n for p, n in zip(mom, indices, strict=True)):
                raise ValueError("perturbed dual broke a norm constraint")
            upper = sum(
                n * norm_up(minus(v, u))
                for n, u, v in zip(indices, nodes[:-1], nodes[1:], strict=True)
            )
            lower = dot(mom[-1], nodes[-1]) - dot(mom[0], nodes[0]) - off_cost
            cap = robust_cap(point, k, y, hv, dv, eta)
            if 6 * (cap[2] - mom[0][2]) < upper - lower:
                raise ValueError(
                    "direct perturbed endpoint gap exceeds the corner bound"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--depth", type=int, default=23)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    args = parser.parse_args()
    data, eta = observations()
    r = (
        generate(data, eta, args.depth, args.verbose)
        if args.generate
        else json.loads(args.receipt.read_bytes())
    )
    result = replay(r, data, eta)
    stress_check(r, data, eta)
    if args.generate:
        args.receipt.write_text(
            json.dumps(r, separators=(",", ":")) + "\n", encoding="ascii"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
