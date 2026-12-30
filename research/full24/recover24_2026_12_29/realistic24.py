"""The general-wedge class and the blind test on it. Written before any run of the test.

Class (the ranges of realistic.py of December 1, with two tilted faces per prism):

    speed of each rotor           -3.5 .. 3.5 turns per second
    each face of each prism       tilted by 0 .. 18 degrees, toward any direction
    glass index of each prism     1.45 .. 1.55
    screen distance               50 .. 200 mm
    gap                           2 .. 15 mm
    incident ray                  each tilt -2 .. 2 degrees, each offset -5 .. 5 mm
Given: thickness 3 mm, offset reported 6 mm before the first vertex.

One test: draw all 24 numbers uniformly over these ranges (tilt angle and direction of a face
uniform), keep the draw if the ray passes all six faces at all 200 exposures, trace 200 spots at
20 per second, round to 1 um, add a whole number of micrometres from -5 to 5 to each coordinate.
The search gets the spots, the times and the tolerance of 10 um. A scan counts as solved only if
checker24.check returns YES. Time limit 300 s per scan.

Rules fixed in advance:
  - the seed and the count are arguments; a run is reported whole, misses included;
  - the search is not changed after a run has been looked at, and no scan is retried.

    python -B realistic24.py SEED COUNT [PART PARTS]

PART and PARTS split the scans over several processes: process PART of PARTS takes the scans
whose number leaves remainder PART when divided by PARTS. Every process draws the same sequence
of setups from the seed, so the split does not change any scan. A process that is started again
continues after the scans already in its result file.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys

import numpy as np

import finder24
import model24

HERE = Path(__file__).resolve().parent
NOISE = 5
LIMIT = 300


def draw(rng):
    x = np.zeros(24)
    x[0:3] = rng.uniform(-3.499, 3.499, 3)
    tilt = np.tan(np.deg2rad(rng.uniform(0.0, 17.99, 6)))
    toward = rng.uniform(0.0, 2 * np.pi, 6)
    x[3:15] = np.c_[tilt * np.cos(toward), tilt * np.sin(toward)].ravel()
    x[15:18] = rng.uniform(1.4501, 1.5499, 3)
    x[18], x[19] = rng.uniform(50, 200), rng.uniform(2, 15)
    x[20:22] = np.tan(np.deg2rad(rng.uniform(-1.999, 1.999, 2)))
    x[22:24] = rng.uniform(-5, 5, 2)
    return x


def scans(seed, count):
    rng = np.random.default_rng(seed)
    made = no_light = 0
    while made < count:
        x = draw(rng)
        if not model24.is_physical(x):
            no_light += 1
            continue
        spots = model24.forward(x).reshape(200, 2)
        data = (np.round(spots * 1000) + rng.integers(-NOISE, NOISE + 1, spots.shape)) / 1000
        yield made, x, data, no_light
        made += 1


def difference(found, truth):
    """Largest difference per kind of number between a found setup and the generating one."""
    f, t = np.asarray(found), np.asarray(truth)
    d = abs(f - t)
    return dict(speed=float(d[0:3].max()), entrance_slope=float(d[3:9].max()), exit_slope=float(d[9:15].max()),
                wedge_vector=float(abs((f[9:15] - f[3:9]) - (t[9:15] - t[3:9])).max()),
                glass=float(d[15:18].max()), screen_mm=float(d[18]), gap_mm=float(d[19]),
                incident_slope=float(d[20:22].max()), offset_mm=float(d[22:24].max()))


def main():
    seed, count = int(sys.argv[1]), int(sys.argv[2])
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    out = HERE / f"realistic24_results_{seed}_part{part}of{parts}.json"
    rows = json.loads(out.read_text(encoding="utf-8"))["rows"] if out.exists() else []
    done = {row["index"] for row in rows}
    for index, x, data, no_light in scans(seed, count):
        if index % parts != part or index in done:
            continue
        answer, report = finder24.recover(data, seconds=LIMIT)
        row = dict(index=index, truth=x.tolist(), data_um=np.round(data * 1000).astype(int).tolist(),
                   solved=answer is not None, seconds=report["seconds"], reader=report.get("reader"),
                   tried=[t["speeds"] for t in report["tried"]], no_light_before=no_light)
        if answer is not None:
            row.update(found=answer["x"], max_error_um=1000 * answer["max_error_mm"], difference=difference(answer["x"], x))
        rows.append(row)
        print("scan %3d  %s %4.0f s  %s" % (index, "SOLVED" if row["solved"] else "missed", row["seconds"],
              ("largest error %.2f um" % row["max_error_um"]) if row["solved"] else ""), flush=True)
        out.write_text(json.dumps(dict(seed=seed, count=count, part=part, parts=parts, rows=rows), indent=1), encoding="utf-8")
    print("DONE seed %d part %d of %d: %d of %d solved and exactly checked"
          % (seed, part, parts, sum(r["solved"] for r in rows), len(rows)), flush=True)


if __name__ == "__main__":
    main()
