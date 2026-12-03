"""All-phase beam-center radius bounds on the three flat and tilted faces.

The result uses the same native chart and length units as timed_trace. Each
face radius is measured in its own plane from the axial vertex. At the
benchmark's 1 mm/unit scale a nominal PS810's clear radius exceeds 10.16 mm;
even its minimum specified diameter yields 10.04 mm. A finite beam requires
additional space around its center.

Run python aperture.py study_results.json to replay the all-phase bound on
each generating scanner and returned witness at the benchmark scale.
"""

import argparse
import json
from math import ceil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "practical_2026_11_18"))
from timed_trace import DyadicContext, NATIVE, exact, exact_prior


def centerline_bound(chart):
    """Return three pairs of rational upper bounds (entry, exit), or None.

    None means the chart is outside the prior or a uniform optical or flight
    guard could not be proved. A large upper bound alone does not prove clipping.
    """
    if set(chart) != set(NATIVE):
        raise ValueError("expected all eighteen native chart coordinates")
    chart = {key: exact(value) for key, value in chart.items()}
    if not exact_prior(chart, 256):
        return None
    ctx = DyadicContext(128)
    slope2 = chart["tx"] ** 2 + chart["ty"] ** 2
    momentum = ctx.interval(slope2 / (1 + slope2)).sqrt().upper
    position2 = sum((chart["b" + axis] + 6 * chart["t" + axis]) ** 2 for axis in ("x", "y"))
    entry = ctx.interval(position2).sqrt().upper
    faces = []

    for stage in (1, 2, 3):
        slope = abs(chart[f"r{stage}"])
        index2 = chart[f"n{stage}"] ** 2
        glass_z2 = index2 - momentum**2
        if glass_z2 <= 0:
            return None
        glass_z = ctx.interval(glass_z2).sqrt().lower
        incoming = glass_z - slope * momentum
        normal2 = 1 + slope**2
        radicand = incoming**2 - normal2 * (index2 - 1)
        if incoming <= 0 or radicand <= 0:
            return None
        outgoing_normal = ctx.interval(radicand).sqrt().lower
        if outgoing_normal <= 0:
            return None
        kick = (index2 - 1) / (incoming + outgoing_normal)
        air_z = glass_z - kick
        if air_z <= 0 or 3 - slope * entry <= 0:
            return None
        flight = (3 + slope * entry) / incoming
        exit_xy = entry + flight * momentum
        gap = chart["d" if stage == 3 else "g"]
        if gap - slope * exit_xy <= 0:
            return None
        # On the tilted face z-z_vertex = u·(x,y), with |u|=slope.
        faces.append((entry, exit_xy * ctx.interval(normal2).sqrt().upper))
        if stage < 3:
            momentum = min(1, momentum + slope * kick)
            entry = exit_xy + (gap + slope * exit_xy) * momentum / air_z
    return tuple(faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    study = json.loads(args.results.read_text(encoding="utf-8-sig"))
    if study["bench_scale"] != "1 model length unit = 1 mm":
        parser.error("the aperture comparison requires the declared 1 mm/unit benchmark scale")
    for name, case in study["cases"].items():
        for kind, chart in (("source", case["reference_chart"]), ("witness", case["decision"]["chart"])):
            faces = centerline_bound(chart)
            maximum_um = ceil(1000 * max(max(pair) for pair in faces)) if faces else None
            print(json.dumps({"case": name, "scanner": kind, "max_face_radius_um_upper": maximum_um,
                              "clear_radius_margin_um_lower": 10040 - maximum_um if faces else None}))


if __name__ == "__main__":
    main()
