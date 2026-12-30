"""Recompute Table 3 and the counts of Sections 5.2, 5.3 and 7.5 from the archive.

Errors are computed here from the stored generator and fit, not read from the
stored difference fields. Conventions of the manuscript: signed generator wedge
angles become magnitudes with 180 degrees added to the azimuth, phase errors
use the shorter circular difference, every row is the largest component error
in beam order.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "archive" / "full18" / "research" / "full18" / "blind_full_prior_2026_12_01"


def errors(row):
    t = np.array(row["truth"], dtype=float)
    f = row["found"]
    speed = np.abs(np.array(f["speeds_turns_per_s"]) - t[0:3]).max()
    wedge_true = np.abs(t[3:6])
    az_true = np.where(t[3:6] < 0, t[6:9] + 180.0, t[6:9]) % 360.0
    wedge = np.abs(np.array(f["wedge_angles_deg"]) - wedge_true).max()
    dphi = (np.array(f["thick_side_at_start_deg"]) - az_true + 180.0) % 360.0 - 180.0
    start = np.abs(dphi).max()
    glass = np.abs(np.array(f["glass"]) - t[9:12]).max()
    screen = abs(f["screen_mm"] - t[12])
    gap = abs(f["gap_mm"] - t[13])
    tilt = np.abs(np.array(f["tilt_deg"]) - t[14:16]).max()
    offset = np.abs(np.array(f["offset_mm"]) - t[16:18]).max()
    per_wedge = np.abs(np.array(f["wedge_angles_deg"]) - wedge_true)
    per_glass = np.abs(np.array(f["glass"]) - t[9:12])
    return dict(speed=speed, wedge=wedge, start=start, glass=glass, screen=screen, gap=gap,
                tilt=tilt, offset=offset, per_wedge=per_wedge, per_glass=per_glass)


def table(stem):
    a = json.loads((STUDY / (stem + ".json")).read_text(encoding="utf8"))
    rows = [r for r in a["rows"] if r["solved"]]
    e = [errors(r) for r in rows]
    out = {}
    for key in ("speed", "wedge", "start", "glass", "screen", "gap", "tilt", "offset"):
        v = np.array([x[key] for x in e])
        out[key] = (np.median(v), np.percentile(v, 90), v.max())
    stored = max(abs(x[k] - r["difference"][j]) for x, r in zip(e, rows)
                 for k, j in (("speed", "speed"), ("wedge", "wedge_deg"), ("start", "start_deg"),
                              ("glass", "glass"), ("screen", "screen_mm"), ("gap", "gap_mm"),
                              ("tilt", "tilt_deg"), ("offset", "offset_mm")))
    return a, rows, e, out, stored


blind, rows, e, out, stored = table("realistic_results_20261210")
print("Blind search: accepted", len(rows), "of", len(blind["rows"]),
      " unsolved indices", [r["index"] for r in blind["rows"] if not r["solved"]])
print("largest disagreement between recomputed and stored differences", stored)
printed = {"speed": (1.28e-6, 1.20e-5, 1.761), "wedge": (0.0436, 0.1422, 0.6049),
           "start": (0.00272, 0.0235, 161.34), "glass": (0.00478, 0.0511, 0.0935),
           "screen": (0.109, 1.497, 32.484), "gap": (0.0539, 0.702, 8.516),
           "tilt": (0.00133, 0.00768, 0.0608), "offset": (0.00370, 0.0240, 0.704)}
print("Table 3, blind columns: recomputed median, P90, max | printed")
for k, v in out.items():
    print(f"  {k:7s} {v[0]:.4g} {v[1]:.4g} {v[2]:.5g}   |  {printed[k]}")

secs = np.array([r["seconds"] for r in blind["rows"]])
print("search seconds over all 200: median", np.median(secs), "P90", np.percentile(secs, 90),
      "max", secs.max())
readers = {}
for r in rows:
    readers[r["reader"]] = readers.get(r["reader"], 0) + 1
print("first accepted triple by reader:", readers)

big_w = np.array([(x["per_wedge"] > 0.30).any() for x in e])
big_n = np.array([(x["per_glass"] > 0.05).any() for x in e])
low = np.array([r["max_error_um"] < 5.5 for r in rows])
print("Section 5.3: wedge > 0.30 deg:", big_w.sum(), " index > 0.05:", big_n.sum(),
      " both:", (big_w & big_n).sum(), " union:", (big_w | big_n).sum(),
      " union with residual < 5.5 um:", ((big_w | big_n) & low).sum())

known, krows, ke, kout, kstored = table("realistic_known_glass_results_20261211")
print("Index-constrained: accepted", len(krows), "of", len(known["rows"]))
kprinted = {"speed": 1.19e-6, "wedge": 0.00535, "start": 0.00211, "glass": 1.00e-7,
            "screen": 0.0688, "gap": 0.0468, "tilt": 0.000820, "offset": 0.00282}
print("Table 3, constrained median: recomputed | printed")
for k, v in kout.items():
    print(f"  {k:7s} {v[0]:.4g}   |  {kprinted[k]}")
ks = np.array([r["seconds"] for r in known["rows"]])
print("constrained search seconds: median", np.median(ks))

# Section 7.5: forty-fold rate rescaling of the 200 blind records
truth_rates = np.array([r["truth"][0:3] for r in blind["rows"]]) * 40
fast = (np.abs(truth_rates) > 100).any(axis=1)
print("Section 7.5: records with a rotor above 100 Hz after x40:", fast.sum(),
      " largest magnitude", np.abs(truth_rates).max())
solved = np.array([r["solved"] for r in blind["rows"]])
fit_rates = np.array([r["found"]["speeds_turns_per_s"] if r["solved"] else [np.nan] * 3
                      for r in blind["rows"]]) * 40
err = np.abs(fit_rates - truth_rates).max(axis=1)
sel = fast & solved
print("  of those, fitted:", sel.sum(), " all three rates within 0.01 Hz:", (err[sel] < 0.01).sum(),
      " worst record", int(np.nanargmax(np.where(sel, err, np.nan))), "error", np.nanmax(err[sel]))
print("  fast records that were not solved:", [int(i) for i in np.flatnonzero(fast & ~solved)])
