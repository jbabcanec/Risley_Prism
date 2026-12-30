"""Check the centering and radius assumptions on the actual measured drawings.

This independent arithmetic audit does not trace a ray. The upper error value
and chosen anchor come from the full replay, whose coverage remains required.
"""
import csv
import gzip
import hashlib
import json
from fractions import Fraction as F
from math import isqrt, lcm
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "direct_inverse_2026_12_22" / "field_replay" / "coordinates.json.gz"


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def sqrt_up(q):
    s = 1 << 48
    a = isqrt(q.numerator * s * s // q.denominator)
    b = F(a, s)
    result = b if b*b == q else F(a+1, s)
    require(result >= 0 and q <= result * result, "square root bound")
    return result


def audit(item, row, control):
    pts = item["grid"]
    n = len(pts)
    anchor = int(row["shift_anchor"])
    require(n == int(row["points"]) and n > 0, "point count")
    require(type(control["anchor"]) is int and anchor == control["anchor"]
            and -1 <= anchor < n, "anchor")
    h, ox, oy = map(F, (item["pitch"], *item["origin"]))
    require(h > 0, "positive pitch")
    s = lcm(h.denominator, ox.denominator, oy.denominator)
    require(all(type(x) is int and type(y) is int for x, y in pts), "integer coordinates")
    points = [(int(ox*s) + x*int(h*s), int(oy*s) + y*int(h*s)) for x, y in pts]
    radius2 = F(item["original_radius_squared"])
    require(max(x*x+y*y for x, y in points) == radius2*s*s, "original radius")
    ax, ay = points[anchor] if anchor != -1 else (0, 0)
    sx, sy = map(sum, zip(*points))
    centered = [(n*x-sx, n*y-sy) for x, y in points]
    # An anchor translation before centering gives exactly the same point list.
    require(all(n*(x-ax)-(sx-n*ax) == u and n*(y-ay)-(sy-n*ay) == v
                for (x, y), (u, v) in zip(points, centered)), "centered coordinates")
    require(tuple(map(sum, zip(*centered))) == (0, 0), "centroid")
    denom = n*(n*s)**2
    a = F(sum(x*x for x, y in centered), denom)
    b = F(sum(x*y for x, y in centered), denom)
    c = F(sum(y*y for x, y in centered), denom)
    radial = [x*x+y*y for x, y in centered]
    L = sqrt_up(F(max(radial), (n*s)**2))
    d = sqrt_up(F(min(radial), (n*s)**2))
    R = sqrt_up((a-c)**2+4*b*b)
    upper = sqrt_up(radius2)/20
    require(L*(d+2*upper) < (a+c-R)/2, "spectral lower test")
    lower = F(row["upper_mm"])
    require(0 <= lower and 400*lower**2 <= radius2 <= 400*upper**2, "tolerance order")
    return n, anchor


def main():
    data = json.loads(gzip.decompress(DATA.read_bytes()))
    with (HERE.parent / "fast1.csv").open() as f:
        entries = list(csv.DictReader(f))
    rows = {r["panel"]: r for r in entries}
    require(len(entries) == len(rows) == 12 and set(rows) == {k for k in data if "_" not in k},
            "inventory")
    total = 0
    for tag, row in sorted(rows.items()):
        drive = HERE.parent / "controls" / (tag + ".json.gz")
        raw = gzip.decompress(drive.read_bytes())
        require(hashlib.sha256(raw).hexdigest() == row["drive_sha256"], "drive hash")
        ctrl = json.loads(raw)
        n, a = audit(data[tag], row, ctrl)
        print(tag, n, "anchor", a, "PASS")
        total += n
    require(total == 141897, "point inventory")
    print("PASS", len(rows), "panels,", total, "points")


if __name__ == "__main__":
    main()
