"""Independent integer mask connectivity and numerical 3D optical audit.

Run with Python, NumPy and SciPy. Pass --three-px for the three-pixel set.
Only the input archive, manifest and programs are shared with the builder.
The distances below compare two finite sets. They are diagnostic samples,
not bounds for the full continuous trajectory.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "direct_inverse_2026_12_22" / "field_replay" / "coordinates.json.gz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def components(grid, limit2):
    """Sizes for edges of squared length <= limit2 on an integer grid.

    Compress consecutive occupied pixels in a row to a run. Each run is
    connected for limit2 >= 1. Two runs on rows dy apart are linked exactly
    when their integer x-intervals have gap <= floor(sqrt(limit2 - dy²)).
    """
    rows = defaultdict(list)
    for x, y in grid:
        require(type(x) is int and type(y) is int, "expected integer pixels")
        rows[y].append(x)
    require(limit2 >= 1 and rows, "need a nonempty mask and unit adjacency")
    runs, by_row, ends = [], defaultdict(list), defaultdict(list)
    for y, xs in sorted(rows.items()):
        xs = sorted(set(xs))
        start = last = xs[0]
        for x in xs[1:] + [xs[-1] + 2]:
            if x > last + 1:
                by_row[y].append(len(runs))
                ends[y].append(last)
                runs.append((start, last, y))
                start = x
            last = x
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (left, right, y) in enumerate(runs):
        for dy in range(isqrt(limit2) + 1):
            yy = y + dy
            if yy not in by_row:
                continue
            r = isqrt(limit2 - dy*dy)
            row = by_row[yy]
            pos = bisect_left(ends[yy], left-r)
            while pos < len(row) and runs[row[pos]][0] <= right+r:
                j = row[pos]
                if j > i:
                    parent[find(i)] = find(j)
                pos += 1
    sizes = Counter()
    for i, (left, right, _) in enumerate(runs):
        sizes[find(i)] += right-left+1
    require(sum(sizes.values()) == len(grid), "duplicate mask pixels")
    return sorted(sizes.values(), reverse=True)


def trace(angles):
    """Intersect planes and conserve tangential optical momentum in 3D."""
    size = len(angles)
    ray = np.zeros((size, 3))
    ray[:, 2] = 1
    position = np.zeros_like(ray)
    for i in range(3):
        # Flat entrance, glass index 1.55, nominal thickness 3 mm.
        ray[:, :2] /= 1.55
        ray[:, 2] = np.sqrt(1 - (ray[:, :2]**2).sum(axis=1))
        a = angles[:, i]
        normal = np.column_stack((-.32*np.cos(a), -.32*np.sin(a), np.ones(size)))
        incidence = (ray*normal).sum(axis=1)
        require(incidence.min() > 0, "non-forward incidence")
        travel = (3 - (position*normal).sum(axis=1)) / incidence
        require(travel.min() > 0, "nonpositive travel through glass")
        position += travel[:, None]*ray
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        tangent = 1.55*(ray - normal*(ray*normal).sum(axis=1)[:, None])
        radicand = 1 - (tangent**2).sum(axis=1)
        require(radicand.min() > 0, "failed refraction into air")
        ray = tangent + normal*np.sqrt(radicand)[:, None]
        require(ray[:, 2].min() > 0, "backward exit ray")
        # Next entrance 4 mm beyond the nominal exit, final screen 200 mm.
        travel = ((203 if i == 2 else 7) - position[:, 2]) / ray[:, 2]
        require(travel.min() > 0, "nonpositive travel through air")
        position += travel[:, None]*ray
        position[:, 2] = 0
    return position[:, :2]


def sample(program, samples):
    require(program["format"] == "snell-balanced-8mm-v1", "unexpected layout")
    n = program["per_turn"]
    raw = program["z"]
    require(type(n) is int and n > 0 and raw and len(raw) % n == 0, "bad period")
    require(all(len(pair) == 2 and all(type(x) is int and abs(x) <= 10**11 for x in pair)
                for pair in raw), "invalid half-angle control")
    z = np.array(raw, dtype=float) / 1e12
    z = np.column_stack((z, -z.sum(axis=1)))
    h = 2*np.pi/n
    slopes = (np.roll(z, -1, axis=0) - z)/h
    # The positive smoothing kernel averages slopes. |d(2 atan z)/dz| <= 2.
    ripple = 2*np.abs(slopes).max()
    require(ripple <= .2, "speed envelope exceeds 20 percent")
    w = min(3/n, float(F(program["reserve_mm"]))/216)
    require(0 < w < h/2, "overlapping smoothing windows")
    phase = 2*np.arctan([1.745741, -1.55987, 0.])
    dt = (np.arange(samples) - samples//2)*h/samples
    u = np.clip(dt/w, -1., 1.)
    # Twice integrate the kernel 15(1-u²)²/16, zero at the left endpoint.
    hinge = w*(5/32 + u/2 + 15*u**2/32 - 5*u**4/32 + u**6/32) + np.maximum(dt-w, 0)
    points = np.empty((len(z)*samples, 2))
    for first in range(0, len(z), 2048):
        last = min(first+2048, len(z))
        j = np.arange(first, last)
        v = (z[j, None] + slopes[j-1, None]*dt[:, None]
             + (slopes[j] - slopes[j-1])[:, None]*hinge[:, None])
        angles = ((j % n)*h)[:, None, None] + dt[:, None] + phase + 2*np.arctan(v)
        points[first*samples:last*samples] = trace(angles.reshape(-1, 3))
    return points, ripple


def audit(three_px=False, samples=17):
    require(samples >= 3 and samples % 2 == 1, "choose an odd sample count >= 3")
    suffix = "_3px" if three_px else ""
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    inputs = {key: v for key, v in data.items() if "_" not in key}
    require(len(inputs) == 12, "expected twelve original masks")
    with (HERE / ("field_drive"+suffix+".csv")).open(newline="", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    manifest = {r["panel"]: r for r in rows}
    require(len(manifest) == len(rows), "duplicate manifest entry")
    total, checked, worst, peak = 0, set(), 0., 0.
    for key, v in sorted(inputs.items()):
        grid, pitch = v["grid"], F(v["pitch"])
        a, b = map(F, v["origin"])
        r2 = max((a+pitch*x)**2 + (b+pitch*y)**2 for x, y in grid)
        require(r2 == F(v["original_radius_squared"]), key+" radius mismatch")
        # Two tolerance disks meet when their centers are <= 2*t apart.
        c3 = components(grid, 36)
        c5 = components(grid, int(r2/(100*pitch**2)))
        require(len(c5) == 1, key+" disconnected at 5 percent")
        if three_px and len(c3) > 1:
            print(key, "disconnected at 3 px, component sizes", c3, flush=True)
            continue
        require(key in manifest, key+" missing from manifest")
        row = manifest[key]
        require(row["three_px_connected"] == str(len(c3) == 1), key+" connectivity mismatch")
        require(len(grid) == int(row["original_pixels"]), key+" pixel count mismatch")
        buf = gzip.decompress((HERE / ("controls"+suffix) / (key+".json.gz")).read_bytes())
        require(sha256(buf).hexdigest() == row["program_sha256"], key+" hash mismatch")
        program = json.loads(buf)
        require(len(program["z"]) == int(row["knots"]) ==
                int(row["verified_turns"])*program["per_turn"], key+" timing mismatch")
        path, ripple = sample(program, samples)
        points = np.array([float(a), float(b)]) + np.array(grid)*float(pitch)
        forward = cKDTree(points).query(path)[0].max()
        reverse = cKDTree(path).query(points)[0].max()
        dist = max(forward, reverse)
        pixels, percent = dist/float(pitch), 100*dist/np.sqrt(float(r2))
        require(pixels <= 3 if three_px else percent <= 5,
                key+" sampled distance exceeds tolerance, inspect sampling and program")
        print(f"{key}  {len(path)} samples  {pixels:.4f} px  {percent:.4f}% radius  "
              f"speed envelope {100*ripple:.4f}%  3 px components {c3}", flush=True)
        worst = max(worst, pixels if three_px else percent)
        peak = max(peak, ripple)
        total += len(path)
        checked.add(key)
    require(checked == set(manifest), "unexpected manifest entries")
    unit = "px" if three_px else "% radius"
    print(f"{len(checked)} programs, {total} samples, worst sampled error {worst:.4f} {unit}, "
          f"largest speed envelope {100*peak:.4f}%. Use field_drive.py replay for continuous bounds.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--three-px", action="store_true")
    cli.add_argument("--samples", type=int, default=17, help="odd sample count per knot")
    args = cli.parse_args()
    audit(args.three_px, args.samples)
