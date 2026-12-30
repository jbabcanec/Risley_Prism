"""Same horizontal-axis detector for all four Duma panels.

Use the center of the densest three-row band of neutral ink. Keep the
original pixel pitch, vertical-axis estimate, and original 5% allowance.
The new extraction is reported separately from the original benchmark.
"""
import argparse
import json
from io import BytesIO
from pathlib import Path
import ratio_replay as rr
from replay import np, panels, ROOT, fitz, Image, Q, check_mask, read, require

OUT = Path(__file__).with_suffix(".json")


def reextract(tag, meta):
    with fitz.open(ROOT / "resources/References" / meta["file"]) as doc:
        raw = doc.extract_image(meta["xref"])["image"]
    rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), int)
    neutral = (rgb.max(axis=2) < 125) & (np.ptp(rgb, axis=2) < 65)
    band = np.convolve(neutral.sum(axis=1), [1,1,1], mode="same")
    cy = int(band.argmax())
    cx = meta["origin"][0]
    neutral[cy-1:cy+2, :] = False
    neutral[:, cx-1:cx+2] = False
    pitch = Q(meta["scale"])
    ys, xs = np.nonzero(neutral)
    return [((int(i)-cx)*pitch, (cy-int(j))*pitch) for i,j in zip(xs,ys)], cy


def assess():
    saved = read(rr.RECEIPT)["panels"]
    out = {}
    for tag in ("D1","D2","D3","D4"):
        pts, meta = panels.source(tag)
        new, cy = reextract(tag, meta)
        pitch = Q(meta["scale"])
        row = saved[tag]
        require(rr.digest(pts, pitch) == row["input_sha256"], "original mismatch")
        if new == pts:
            result = row["verified"]
        else:
            x = rr.select(new)[0]["turns_then_static"]
            result = check_mask(tag, new, pitch, x)
        radius_sq = max(a*a+b*b for a,b in pts)
        h = result["metric"]["hausdorff_mm"]
        passed = Q(h[1])**2 * 400 <= radius_sq
        require(passed or Q(h[0])**2 * 400 > radius_sq, "indeterminate score")
        out[tag] = dict(input_sha256=rr.digest(new, pitch), original_y=meta["origin"][1],
                        detected_y=cy, original_count=len(pts), count=len(new),
                        limit_px=float(radius_sq)**0.5/float(pitch)/20,
                        pass_at_original_limit=passed, verified=result)
        print(tag, meta["origin"][1], cy, len(new), result["fitted_ratio"],
              result["h_px"], passed, flush=True)
    return (json.dumps(out, indent=1, sort_keys=True, allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    data = assess()
    if args.save:
        with OUT.open("xb") as f:
            f.write(data)
    else:
        require(OUT.read_bytes()==data, "axis check mismatch")
