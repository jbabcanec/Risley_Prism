"""Replay an all-source exclusion and two single-spot inverse certificates."""

import argparse
import json
from hashlib import sha256
from itertools import product
from math import ceil, floor, prod
from pathlib import Path

from fermat import Q, bounds, dot, minus, perturbed_gap, plus, propose, scale
from launch_cover import rectangles, shared_point


HERE = Path(__file__).resolve().parent
SCAN = HERE.parent / "continuation_2026_10_13/roundtrip_demo/scan_input.json"
EVIDENCE = HERE / "fermat_witnesses.json"
DIGEST = "fe1a194df574aaa58dee8a1362781b439457f4333984b3f87297a4c5dc28e056"
COUNTS = 2
VARIATION = {"slope": "1/5000", "index": "1/12500", "gap": "1/1250", "distance": "1/1250"}


def observations():
    raw = SCAN.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("scan does not match this receipt")
    record = json.loads(raw)
    data = []
    for k in (0, 150):
        row = record["samples"][k]
        if row["sample"] != k or Q(row["time_exact"]) != Q(k, 20):
            raise ValueError("unexpected sample clock")
        data.append(tuple(Q(row[j]) for j in ("x", "y")))
    return data, Q(record["observation_error_per_coordinate_exact"])


def stacks():
    r, s = Q(3, 10), Q(1, 20)
    normals = [[(r, 0), (r, 0), (s, 0)], [(0, -r), (-r, 0), (s, 0)]]
    return [{"gap": 7, "distance": 100,
             "prisms": [(u, v, n) for (u, v), n in zip(uv, ("1.75", "1.75", "1.45"))]}
            for uv in normals]


def cells():
    centers = [-5 + Q(5 * (2*j + 1), COUNTS) for j in range(COUNTS)]
    return [(x, y) for x in centers for y in centers]


def corners(b):
    h = Q(5, COUNTS)
    return product(*[(x-h, x+h) for x in b])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generate(data):
    def for_source(b):
        return [propose(s, b, y) for s, y in zip(stacks(), data)]
    return {"origin": for_source((0, 0)),
            "duals": [[{j: p[j] for j in ("launch", "jumps")} for p in for_source(b)]
                      for b in cells()],
            "hits": {f"{c[0]},{c[1]}": [p["hits"] for p in for_source(c)]
                     for c in sorted({c for b in cells() for c in corners(b)})}}


def replay(data, eta, evidence):
    radii = []
    for s, y, proof in zip(stacks(), data, evidence["origin"], strict=True):
        cert = bounds(s, (0, 0), y, eta, proof)
        c, h = cert["center"], cert["radius"]
        require(cert["nominal_strict"], "nominal spot requires a strict transmitted ray")
        require(max(map(abs, c[:2])) + h < Q(9,20)*(c[2]-h), "beam outside proved native bound")
        radii.append(60*h/(c[2]-h))  # atan2 Lipschitz on the segment, degrees
    covers = [rectangles(s, (0,0), y, eta, 1, [p])
              for s, y, p in zip(stacks(), data, evidence["origin"], strict=True)]
    require(shared_point(covers) is None, "origin launch projections overlap")
    max_norm_sq = Q(0)
    for b, duals in zip(cells(), evidence["duals"], strict=True):
        for c in corners(b):
            hits = evidence["hits"][f"{c[0]},{c[1]}"]
            caps = []
            for s, y, d, xy in zip(stacks(), data, duals, hits, strict=True):
                p, gap = perturbed_gap(s, c, y, eta, {**d, "hits": xy}, VARIATION)
                caps.append(plus(p, (0, 0, gap/6)))
            avg = scale(Q(1,2), plus(*caps))
            max_norm_sq = max(max_norm_sq, dot(avg, avg))
    require(max_norm_sq < 1, "rational cap certificate does not exclude the class")
    period = Q(2,15)  # additional turns per second giving a full turn at 7.5 s
    counts = [floor((Q(7,2)-n)/period) - ceil((-Q(7,2)-n)/period) + 1
              for n in (Q(1,2), Q(-1), Q(2))]
    return {"source_cells_excluded": COUNTS**2,
            "equivalent_distinct_speed_centers": prod(counts),
            "maximum_squared_cap_norm": float(max_norm_sq),
            "single_spot_native_angle_radius_degrees_upper": [float(x) for x in radii]}


def controls():
    zero = {"launch": ["0", "0", "1"], "jumps": ["1/2", "-1/2"] * 3,
            "hits": [["0", "0"]] * 6}
    flat = {"prisms": [[0, 0, "1.5"]] * 3, "gap": 2, "distance": 50}
    cert = bounds(flat, (0, 0), (0, 0), 0, zero)
    require(cert["radius"] == 0 and cert["nominal_strict"], "exact axial control")
    contact = {**flat, "prisms": [*flat["prisms"][:2], ["1/4", 0, "1.5"]]}
    cert = bounds(contact, (0, 0), (200, 0), 0, zero)
    require(cert["last_length_lower"] == 0 and not cert["nominal_strict"], "exit contact")
    altered = {**zero, "launch": ["1", "0", "1"]}
    cert = bounds(flat, (0, 0), (0, 0), 0, altered)
    err = minus(cert["center"], (0, 0, 1))
    require(dot(err, err) <= cert["radius"]**2, "loose proposal failed to contain true ray")
    left, mid, right = [(x, x, 0, 0) for x in range(3)]
    require(shared_point([[left,mid], [mid,right], [left,right]]) is None,
            "pairwise overlap incorrectly recognized as joint consistency")
    require(shared_point([[(0,1,0,1), (0,1,0,1)], [(1,2,1,2)]]) == (1,1),
            "lost shared closed endpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="regenerate witnesses with SciPy")
    args = parser.parse_args()
    observations_xy, error = observations()
    witnesses = generate(observations_xy) if args.generate else json.loads(EVIDENCE.read_text())
    controls()
    summary = replay(observations_xy, error, witnesses)
    if args.generate:
        EVIDENCE.write_text(json.dumps(witnesses, separators=(",", ":")) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
