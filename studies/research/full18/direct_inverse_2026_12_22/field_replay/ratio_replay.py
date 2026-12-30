"""Retrospective ratio recovery on the twelve unaltered two-prism masks.

The selector gets only coordinates, with no panel identity or published settings.
The first archived search used width 4 and a sampled maximum. Use width 16
and equal weights for the two directions of sampled mean squared distance.
Validate the selected physical scan separately on the full continuous cycle.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import replay as base
from replay import np, Q, propose, require
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "ratio_replay.json"
SCORES = HERE / "ratio_scores.csv"
SETTINGS = dict(cap=10, width=16, samples=4800, active=2)


def select(points):
    y = np.asarray(sorted(set(points)), dtype=float)
    scale = np.linalg.norm(y, axis=1).max() / 20
    samples = SETTINGS["samples"]
    t = np.arange(samples) * propose.PERIOD / samples
    tree = cKDTree(y)
    pool = []
    for x in propose.candidates(y, SETTINGS["active"], scale,
                                cap=SETTINGS["cap"], width=SETTINGS["width"]):
        curve = propose.snell.forward(x, t)
        dc = tree.query(curve)[0]
        dp = cKDTree(curve).query(y)[0]
        merit = np.sqrt((np.mean(dc**2) + np.mean(dp**2)) / 2)
        trial = x.copy()
        trial[:3] *= propose.PERIOD
        pool.append(dict(turns_then_static=trial.tolist(), sampled_rms=float(merit),
                         sampled_max=float(max(dc.max(), dp.max()))))
    require(pool, "empty proposal set")
    return sorted(pool, key=lambda row: row["sampled_rms"])


def digest(pts, pitch):
    pixels = sorted((str(a), str(b)) for a, b in pts)
    raw = json.dumps([str(pitch), pixels], separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def make_results(search):
    saved = None if search else base.read(RECEIPT)
    if saved is not None:
        require(saved["settings"] == SETTINGS, "settings changed")
    selections = {}
    for tag, pts, pitch in base.source_masks():
        if tag == "D4c":
            continue  # alternate extraction of the same panel
        key = digest(pts, pitch)
        if search:
            pool = select(pts)
        else:
            r = saved["panels"][tag]
            require(r["input_sha256"] == key, "mask or calibration changed")
            pool = r["proposals"]
        selections[tag] = (pts, pitch, key, pool)
        print(tag, "winner", pool[0]["turns_then_static"][:2], flush=True)
    require(len(selections) == 12, "mask count")
    # Published labels first enter the scoring here, after selecting all twelve.
    results = dict(settings=SETTINGS, panels={})
    text = io.StringIO(newline="")
    w = csv.writer(text, lineterminator="\n")
    w.writerow(["panel", "pixels", "predicted", "reported", "ratio_match",
                "sampled_two_way_rms_px", "continuous_H_lo_px", "continuous_H_hi_px",
                "limit_px", "passes_5pct", "passes_3px"])
    for tag, (pts, pitch, key, pool) in selections.items():
        top = pool[0]
        info = base.check_mask(tag, pts, pitch, top["turns_then_static"])
        results["panels"][tag] = dict(input_sha256=key, proposals=pool, verified=info)
        limit = np.sqrt(float(max(a*a + b*b for a,b in pts))) / float(pitch) / 20
        w.writerow([tag, len(pts), info["fitted_ratio"], info["expected_ratio"],
                    info["matches_ratio"], top["sampled_rms"] / float(pitch),
                    *info["h_px"], limit, info["pass_five_percent"], info["pass_three_px"]])
        print(tag, info["fitted_ratio"], info["matches_ratio"], info["h_px"], flush=True)
    archive = json.dumps(results, indent=1, sort_keys=True, allow_nan=False) + "\n"
    return archive.encode(), text.getvalue().encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.save and (not args.search or RECEIPT.exists() or SCORES.exists()):
        p.error("--save requires a fresh search and new outputs")
    record, report = make_results(args.search)
    for path, raw in [(RECEIPT, record), (SCORES, report)]:
        if args.save:
            with path.open("xb") as f:
                f.write(raw)
        else:
            require(path.read_bytes() == raw, "replay mismatch: " + path.name)
    print("Selected models verified on the full continuous cycles.")
