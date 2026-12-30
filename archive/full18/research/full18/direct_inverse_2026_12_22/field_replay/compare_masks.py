"""Re-run the same wider Snell selector whenever the source extraction changes.

Compare the two protocols at the same per-panel pitch and original radius
allowance. All originally sampled and corrected masks stay separate.
"""
import argparse
import csv
import io
import json
import ratio_replay as rr
import axis_check
import profiler_check as pc
from replay import read, Q, fitz, profile, panels, check_mask, require, source_masks

OUT = rr.HERE / "comparison.csv"
EXTRA = rr.HERE / "changed_inputs.json"


def inputs():
    with fitz.open(profile.PAPER) as pdf:
        drawings = pdf[17].get_drawings()
    for tag, pts, pitch in source_masks():
        if tag == "D4c":
            continue
        new = pts
        if tag.startswith("D"):
            new, _ = axis_check.reextract(tag, panels.source(tag)[1])
        if tag.startswith("T"):
            i = int(tag[1])
            markers, segments = pc.path_data(drawings, profile.PANELS[i-1])
            new, _ = pc.connector_filter(i, markers, segments, pts, pitch)
        yield tag, pts, new, pitch


def compare():
    first = read(rr.HERE/"receipts.json")["masks"]
    second = read(rr.RECEIPT)["panels"]
    votes = {r["panel"]:r for r in csv.DictReader((rr.HERE/"phase_vote.csv").open())}
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["panel","published_ratio","first_ratio","wider_ratio","phase_vote_ratio",
                "original_pixels","original_limit_px","wider_H_upper_px","wider_5pct",
                "adjusted_pixels","adjusted_ratio","adjusted_H_lower_px",
                "adjusted_H_upper_px","adjusted_5pct","adjusted_3px"])
    changes = {}
    count = 0
    for tag,pts,new,pitch in inputs():
        row = second[tag]
        require(row["input_sha256"] == rr.digest(pts,pitch), "original mismatch")
        old = row["verified"]
        rated = old
        if new != pts:
            pool = rr.select(new)
            rated = check_mask(tag, new, pitch, pool[0]["turns_then_static"])
            changes[tag] = dict(input_sha256=rr.digest(new,pitch), proposals=pool, verified=rated)
        radius2 = max(a*a+b*b for a,b in pts)
        lo,hi = map(Q, rated["metric"]["hausdorff_mm"])
        ok = 400*hi**2 <= radius2
        require(ok or 400*lo**2 > radius2, "undecided 5 percent")
        require(old["expected_ratio"] == int(votes[tag]["published_ratio"]), "reference mismatch")
        w.writerow([tag,old["expected_ratio"],first[tag]["fitted_ratio"],old["fitted_ratio"],
                    votes[tag]["ratio"],len(pts),float(radius2)**.5/20/float(pitch),
                    old["h_px"][1],old["pass_five_percent"],len(new),rated["fitted_ratio"],
                    *rated["h_px"],ok,rated["pass_three_px"]])
        print(tag,len(pts),len(new),rated["fitted_ratio"],rated["h_px"],ok,flush=True)
        count += 1
    require(count == 12, "incomplete panel set")
    return buf.getvalue().encode(), (json.dumps(changes, indent=1, sort_keys=True,
                                                 allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    if args.save and (OUT.exists() or EXTRA.exists()):
        parser.error("receipts already exist")
    for name, data in zip((OUT, EXTRA), compare()):
        if args.save:
            with name.open("xb") as f:
                f.write(data)
        else:
            require(name.read_bytes()==data, "comparison mismatch")
