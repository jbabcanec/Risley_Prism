"""Every number of Sections 5, 6 and 7.5 of the manuscript as a pure number, from the stored results.

Lengths in prism thicknesses, rates in turns per exposure. The runs themselves used a thickness of
3 (mm) and 20 exposures per second, so lengths are divided by 3 and rates by 20 (by 800 for the
120 Hz test). Distances on published drawings are divided by the outer radius of the drawing.
No run is repeated here.

    python -B convert_results.py experiment|scans
"""
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R24 = HERE.parent / "recover24_2026_12_29"
OLD18 = ROOT / "archive" / "full18"                       # the closed studies with 18 unknowns
FULL18 = OLD18 / "research" / "full18"
DATA = ROOT / "manuscript" / "edition" / "data"
H, S = 3.0, 20.0


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def spread(label, v, fmt="%.3g"):
    v = np.asarray(v, float)
    print(("   %-34s median " + fmt + "   P90 " + fmt + "   max " + fmt) % (label, np.median(v), np.percentile(v, 90), v.max()))


def degrees_between(a, b):
    return np.degrees(np.arctan(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)))


def experiment():
    rows = []
    for p in range(4):
        rows += load(R24 / f"realistic24_results_20261230_part{p}of4.json")["rows"]
    rows.sort(key=lambda r: r["index"])
    good = [r for r in rows if r["solved"]]
    f = np.array([r["found"] for r in good])
    t = np.array([r["truth"] for r in good])
    bound = np.array([r["max_error_um"] for r in good]) / 1000 / H
    faces = lambda x: x[:, 3:15].reshape(-1, 6, 2)
    wedge = lambda x: x[:, 9:15].reshape(-1, 3, 2) - x[:, 3:9].reshape(-1, 3, 2)
    print(f"Section 5: {len(good)} of {len(rows)} solved. Differences between fits and generating setups")
    spread("coordinate bound (1e-3)", 1e3 * bound, "%.3f")
    spread("rate (turns per exposure)", abs(f - t)[:, 0:3].max(1) / S, "%.3g")
    face = degrees_between(faces(f), faces(t)).max(1)
    spread("face tilt (deg)", face, "%.3f")
    spread("wedge vector (deg)", degrees_between(wedge(f), wedge(t)).max(1), "%.3f")
    glass = abs(f - t)[:, 15:18].max(1)
    spread("index", glass, "%.4f")
    spread("screen distance", abs(f - t)[:, 18] / H, "%.4f")
    spread("gap", abs(f - t)[:, 19] / H, "%.4f")
    spread("incident tilt (deg)", np.degrees(abs(f - t)[:, 20:22].max(1)), "%.3g")
    spread("offset", abs(f - t)[:, 22:24].max(1) / H, "%.3g")
    a, b = face > 0.30, glass > 0.05
    print("   flags: face %d, index %d, both %d, either %d, of those with bound below 5.5/3000: %d"
          % (a.sum(), b.sum(), (a & b).sum(), (a | b).sum(), ((a | b) & (bound < 5.5 / 3000)).sum()))
    s = load(R24 / "summary24_20261230.json")
    r = good[int(np.argmax(abs(f - t)[:, 18]))]
    x, y = np.array(r["truth"]), np.array(r["found"])
    sys.path.insert(0, str(R24))
    import model24
    print("   record %d: screen %.5f and %.5f, gap %.5f and %.5f, half difference %.6f, predictions differ by at most %.4g"
          % (r["index"], x[18] / H, y[18] / H, x[19] / H, y[19] / H, abs(x[18] - y[18]) / 2 / H,
             np.max(abs(model24.forward(x) - model24.forward(y))) / H))
    print("   exact bounds of the pair: generating %.6g, fit %.6g" % (5.488 / 3000, r["max_error_um"] / 3000), "| summary keys:", list(s)[:8])
    print("   error ceiling 5.5/3000 = %.4g, tolerance 1/300 = %.4g" % (5.5 / 3000, 1 / 300))
    for tag in ("exact", "crooked_exact", "noisy", "crooked_noisy"):
        d = load(R24 / f"one_scan_{tag}.json")
        x, y = np.array(d["truth"]), np.array(d["answer"]["x"])
        e = abs(x - y)
        print("   %-14s bound %.4g  rate %.2g  slope %.2g  index %.2g  length %.2g  screen %.4g" % (
            tag, d["answer"]["max_error_mm"] / H, e[0:3].max() / S, max(e[3:15].max(), e[20:22].max()), e[15:18].max(),
            max(e[18:20].max(), e[22:24].max()) / H, e[18] / H))
        if "noisy" in tag:
            print("      found: rates", np.round(y[0:3] / S, 9), "screen %.4f gap %.4f" % (y[18] / H, y[19] / H), "offset", np.round(y[22:24] / H, 4))
    d = load(FULL18 / "blind_full_prior_2026_12_01" / "realistic_results_20261210.json")
    r = d["rows"][191]
    print("Section 5.5: solved", sum(q["solved"] for q in d["rows"]), "| record 191 keys", list(r["difference"].items())[:8])
    print("   screen difference of record 191 in thicknesses: 32.48/3 = %.3f" % (32.48 / 3))
    n = load(DATA / "800Hz" / "new120.json")
    rates = np.array(n["truth"][0:3])
    print("Section 7.5: rates per exposure", np.round(rates / 800, 9), "largest rate error %.3g" % (max(n["ordered_errors_Hz"]) / 800),
          "largest coordinate error %.4g" % (n["worst_um"] / 3000))


def scans():
    sys.path.insert(0, str(OLD18))
    from research.full18.geometric_inverse_2026_12_22.shape import snell
    rows = load(FULL18 / "geometric_inverse_2026_12_22" / "common.json")["rows"]
    print("Thorlabs scans, shared fit. Radius = largest distance of the fitted curve from its mean point")
    radius = {}
    for tag, row in rows.items():
        curve = snell.forward(row["x"], np.linspace(0, 1, 65537)[:-1])
        c = curve.mean(axis=0)
        radius[tag[:2]] = float(np.max(np.linalg.norm(curve - c, axis=1)))
        print("   %s radius %.5f mm   center %s   settings x[12:14] = %s" % (tag[:2], radius[tag[:2]], np.round(c + np.array(row["shift"]), 4), row["x"][12:14]))
    R = 3.12                                              # the common outer radius to three digits, taken as the unit
    assert all(abs(v - R) < 0.005 for v in radius.values())
    print("   unit of length for these scans: %.2f mm on the printed axes (spread of the four radii %.2g)" % (R, max(radius.values()) - min(radius.values())))
    import csv
    pts = list(csv.DictReader((DATA / "Thorlabs.csv").read_text().splitlines()))
    allmid = np.array([float(p["independent_um"]) for p in pts])
    pc = lambda um: 100 * um / 1000 / R
    print("   panel  distinct   RMS %   forward max %   reverse max %")
    for tag, row in rows.items():
        v = np.array([float(p["independent_um"]) for p in pts if p["panel"] == tag[:2]])
        rev = [1000 * float(Q(z)) for z in row["cloud"]["curve_to_points_mm"]]
        print("   %s     %5d     %.3f     %.3f          %.3f   (reverse enclosure %.3f to %.3f um)" % (
            tag[:2], len(v), pc(np.sqrt(np.mean(v ** 2))), pc(v.max()), pc(np.mean(rev)), *rev))
    print("   pooled %d  RMS %.4f %%  median %.4f %%  within 1.5 %%: %d (%.1f %%)  within 2 %%: %d (%.1f %%)" % (
        len(allmid), pc(np.sqrt(np.mean(allmid ** 2))), pc(np.median(allmid)), (pc(allmid) <= 1.5).sum(), 100 * np.mean(pc(allmid) <= 1.5),
        (pc(allmid) <= 2).sum(), 100 * np.mean(pc(allmid) <= 2)))
    for label, um in (("RMS enclosure low", 24.3987), ("RMS enclosure high", 24.4004), ("independent RMS", 24.399539), ("half grid", 1.2),
                      ("T3 forward low", 103.7448), ("T3 forward high", 103.7465), ("T4 forward low", 116.8635), ("T4 forward high", 116.8652),
                      ("cutoff", 201), ("held-out low", 26.1862), ("held-out high", 26.4861), ("earlier low", 24.252), ("earlier high", 24.552),
                      ("worst 78", 78), ("worst 164", 164), ("T1 forward", 83.38)):
        print("     %-20s %10.4f um = %.5f %% of radius" % (label, um, pc(um)))
    print("     lever arms 41 to 47 mm = %.1f to %.1f radii; tick spacing 0.5 mm = %.4f radius; readout step 0.0001 mm = %.2g radius" % (41 / R, 47 / R, 0.5 / R, 0.0001 / R))
    print("     fitted gap %.4f, screen %.4f, gap + slot + screen %.4f thicknesses" % (8.995 / 3, 74.934 / 3, 86.929 / 3))
    print("\nTwelve drawings, constant-speed fits, percent of the outer radius (upper values rounded up)")
    up = lambda v, k=2: np.ceil(v * 10 ** k - 1e-9) / 10 ** k
    out = {}
    for tag, p in load(DATA / "constant_fit_intervals.json")["panels"].items():
        b = p["best"]
        radius_px = b["limit_px"] / 0.05
        scale = b["h_px"][1] / b["metric"]["hausdorff_mm"][1]
        lo, hi = (100 * v / radius_px for v in b["h_px"])
        rms = 100 * b["metric"]["rms_points_mm"][1] * scale / radius_px
        out[tag] = dict(rms_upper=float(up(rms)), h_lower=float(lo), h_upper=float(up(hi)), h_upper_exact=float(hi))
        print("   %-12s two-way %.4f to %.4f   RMS at most %.4f   printed: H %.2f, RMS %.2f" % (tag, lo, hi, rms, up(hi), up(rms)))
    twelve = [k for k in out if "_" not in k]
    print("   smallest lower bound over the twelve: %.4f %%" % min(out[k]["h_lower"] for k in twelve))
    print("   D3 joint refit: 7.8960 to 7.9011 px of radius %.3f px = %.4f to %.4f %%" % (8.011 / 0.05, 100 * 7.8960 / (8.011 / 0.05), 100 * 7.9011 / (8.011 / 0.05)))
    (HERE / "drawing_percent.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "thorlabs_radius.json").write_text(json.dumps(dict(radius_mm=R, per_panel=radius), indent=1), encoding="utf-8")


if __name__ == "__main__":
    np.seterr(all="ignore")
    {"experiment": experiment, "scans": scans}[sys.argv[1]]()
