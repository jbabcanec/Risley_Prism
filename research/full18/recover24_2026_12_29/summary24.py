"""Summary of one run of the blind test for 24 unknowns. Reads the result files, changes nothing.

    python -B summary24.py SEED PARTS

Prints the counts, the search times, the table of differences between accepted fits and the
generating setups, and the pair of setups with the largest difference in screen distance. Every
generating setup of an accepted scan is also put through the exact checker against its own
noisy scan, so that "two setups compatible with one scan" is a checked statement.
"""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

import numpy as np

import checker24
import model24

HERE = Path(__file__).resolve().parent


def tilt_deg(v):
    return float(np.degrees(np.arctan(v)))


def kinds(found, truth):
    f, t = np.asarray(found), np.asarray(truth)
    face = max(np.hypot(f[i] - t[i], f[i + 1] - t[i + 1]) for i in range(3, 15, 2))
    wedge = max(np.hypot((f[9 + 2 * j] - f[3 + 2 * j]) - (t[9 + 2 * j] - t[3 + 2 * j]),
                         (f[10 + 2 * j] - f[4 + 2 * j]) - (t[10 + 2 * j] - t[4 + 2 * j])) for j in range(3))
    return dict(speed=float(np.max(abs(f[0:3] - t[0:3]))), face_deg=tilt_deg(face), wedge_deg=tilt_deg(wedge),
                glass=float(np.max(abs(f[15:18] - t[15:18]))), screen_mm=float(abs(f[18] - t[18])),
                gap_mm=float(abs(f[19] - t[19])), incident_deg=tilt_deg(np.max(abs(f[20:22] - t[20:22]))),
                offset_mm=float(np.max(abs(f[22:24] - t[22:24]))))


def main():
    seed, parts = int(sys.argv[1]), int(sys.argv[2])
    rows = []
    for p in range(parts):
        rows += json.loads((HERE / f"realistic24_results_{seed}_part{p}of{parts}.json").read_text(encoding="utf-8"))["rows"]
    rows.sort(key=lambda r: r["index"])
    assert [r["index"] for r in rows] == list(range(len(rows))), "scans missing"
    solved = [r for r in rows if r["solved"]]
    missed = [r for r in rows if not r["solved"]]
    secs = np.array([r["seconds"] for r in rows])
    print(f"seed {seed}: {len(solved)} of {len(rows)} scans solved and exactly checked")
    print(f"draws discarded because the ray did not pass at all exposures: {rows[-1]['no_light_before']}")
    print(f"missed scans (number, seconds): {[(r['index'], r['seconds']) for r in missed]}")
    print(f"search time over all scans: median {np.median(secs):.1f} s, 90th percentile {np.percentile(secs, 90):.1f} s, largest {secs.max():.1f} s")
    readers = {}
    for r in solved:
        readers[r["reader"]] = readers.get(r["reader"], 0) + 1
    print("accepted speed proposal came from:", dict(sorted(readers.items(), key=lambda kv: -kv[1])))

    table = {k: [] for k in ("bound_um", "speed", "face_deg", "wedge_deg", "glass", "screen_mm", "gap_mm", "incident_deg", "offset_mm")}
    for r in solved:
        d = kinds(r["found"], r["truth"])
        r["kinds"] = d
        table["bound_um"].append(r["max_error_um"])
        for k, v in d.items():
            table[k].append(v)
    print("\ndifferences between accepted fits and generating setups (median, 90th percentile, largest)")
    for k, v in table.items():
        v = np.array(v)
        print(f"   {k:14s} {np.median(v):12.4g} {np.percentile(v, 90):12.4g} {v.max():12.4g}")

    big_face = [r for r in solved if r["kinds"]["face_deg"] > 0.30]
    big_glass = [r for r in solved if r["kinds"]["glass"] > 0.05]
    both = [r for r in big_face if r["kinds"]["glass"] > 0.05]
    union = {r["index"] for r in big_face} | {r["index"] for r in big_glass}
    low = [r for r in solved if r["index"] in union and r["max_error_um"] < 5.5]
    print(f"\nfits off by more than 0.30 deg in a face tilt: {len(big_face)}; by more than 0.05 in an index: {len(big_glass)};"
          f" both: {len(both)}; either: {len(union)}; of those with largest error below 5.5 um: {len(low)}")
    order_swapped = [r["index"] for r in solved if r["kinds"]["speed"] > 0.01]
    print(f"fits whose rates differ from the generating rates by more than 0.01 in beam order: {order_swapped}")

    # generating setups against their own noisy scans, exact check
    worst_truth, unknown = 0.0, []
    for r in solved:
        pairs = [(Q(int(a), 1000), Q(int(b), 1000)) for a, b in r["data_um"]]
        chk = checker24.check(pairs, Q(1, 100), r["truth"])
        if chk["status"] != "YES":
            unknown.append(r["index"])
        else:
            r["truth_error_um"] = 1000 * chk["max_error_mm"]
            worst_truth = max(worst_truth, r["truth_error_um"])
    print(f"\ngenerating setups put through the exact checker against their own scans: {len(solved) - len(unknown)} YES,"
          f" largest error {worst_truth:.3f} um; not confirmed: {unknown}")

    pick = max((r for r in solved if "truth_error_um" in r), key=lambda r: r["kinds"]["screen_mm"])
    a, b = np.array(pick["truth"]), np.array(pick["found"])
    gap = np.max(abs(model24.forward(a) - model24.forward(b))) * 1000
    print(f"\nlargest difference in screen distance: scan {pick['index']}")
    print(f"   generating setup: screen {a[18]:.5f} mm, gap {a[19]:.5f} mm, exact check within {pick['truth_error_um']:.3f} um")
    print(f"   accepted fit:     screen {b[18]:.5f} mm, gap {b[19]:.5f} mm, exact check within {pick['max_error_um']:.3f} um")
    print(f"   half the difference in screen distance: {abs(a[18] - b[18]) / 2:.4f} mm; their predictions differ by at most {gap:.3f} um")
    print(f"   rates generating {np.round(a[0:3], 4).tolist()}  fit {np.round(b[0:3], 4).tolist()}")
    print(f"   indices generating {np.round(a[15:18], 4).tolist()}  fit {np.round(b[15:18], 4).tolist()}")

    out = dict(seed=seed, count=len(rows), solved=len(solved), table={k: list(map(float, v)) for k, v in table.items()},
               flagged=sorted(union), pair=pick["index"],
               rows=[dict(index=r["index"], solved=r["solved"], seconds=r["seconds"], bound_um=r.get("max_error_um"),
                          kinds=r.get("kinds"), truth_error_um=r.get("truth_error_um")) for r in rows])
    (HERE / f"summary24_{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
