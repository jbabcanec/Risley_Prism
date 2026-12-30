"""Geometry-only signed speed ranking on the twelve original two-wedge masks.

Run with python -B phase_vote.py to recompute and compare against phase_vote.csv.
Use --stress for the scale and imbalance sweep. Use --save to create a missing
receipt. The published ratios are read for scoring after the predictions.

After choosing a common angle origin, a two-term paraxial trace can be written
  z(s)/R = exp(i*(p+q)*s/2) (cos(t) + i*b*sin(t)),  t=(q-p)*s/2.
Here p is the positive slow turn count, q the signed fast count and b the
difference in term amplitudes divided by their sum. The radius gives cos(t)^2.
For the acute solution t, set delta=atan2(b*sin(t), cos(t)). The phase
  (q-p)*arg(z) = (p+q)*t + (q-p)*delta
holds up to a constant from rotation and initial phases, and a sign from
the two inverse branches. The cosine below combines the two signs. Adding pi
to t changes the right side by an integer multiple of 2*pi. Taking the
magnitude of the mean removes the unknown common rotation. The score ranks
coherence. It is neither an optical certificate nor a probability.

The original plot center is fixed. The 95th percentile stabilizes the radius
against outlying ink, and clipping keeps all pixels in the vote. These are
retrospective choices on known panels. A preliminary equal-amplitude vote
missed T4. No conclusion on new measurements, uniqueness or Snell geometry
follows from the retrospective counts.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import math
from pathlib import Path

if __package__:
    from .replay import np, rotation, source_masks
else:
    from replay import np, rotation, source_masks


RECEIPT = Path(__file__).with_suffix(".csv")
PAIRS = tuple((p, q) for p in range(1, 10) for q in range(-10, 11)
              if abs(q) > p and math.gcd(p, q) == 1)
DEFAULT = (95, 5)
STRESS = [(u, m) for u in (90, 95, 97.5, 99) for m in (3, 5, 7, 10)]


def rankings(z, specs=(DEFAULT,)):
    """Yield (settings, scale, ranked [(score, exact signed ratio, b), ...])."""
    z = np.asarray(z, dtype=complex)
    if z.ndim != 1 or not np.isfinite(z).all() or not len(z) or (z == 0).any():
        raise ValueError("A nonempty array of finite points off the angular origin is required.")
    r, arg = abs(z), np.angle(z)
    unit = {k: np.exp(1j*k*arg) for k in {q-p for p, q in PAIRS}}
    for pct in sorted({u for u, _ in specs}):
        radius = float(np.percentile(r, pct, method="linear"))
        rho = r/radius
        caps = sorted({m for u, m in specs if u == pct})
        weights = np.arange(-max(caps), max(caps)+1) * .01
        scores = np.empty((len(PAIRS), len(weights)))
        for j, b in enumerate(weights):
            t = np.arccos(np.sqrt(np.clip((rho**2-b**2)/(1-b**2), 0, 1)))
            delta = np.arctan2(b*np.sin(t), np.cos(t))
            for k, (p, q) in enumerate(PAIRS):
                vote = np.cos((p+q)*t + (q-p)*delta)
                scores[k, j] = abs(np.mean(vote*unit[q-p]))
        for cap in caps:
            left = max(caps)-cap
            results = []
            for (p, q), row in zip(PAIRS, scores):
                j = left+int(row[left:left+2*cap+1].argmax())
                results.append((row[j], Fraction(q, p), weights[j]))
            yield (pct, cap), radius, sorted(results, reverse=True)


def predict(stress):
    out = {}
    for panel, points, pitch in source_masks():
        if panel == "D4c":  # second extraction of D4, not a thirteenth panel
            continue
        coords = sorted({(a/pitch, b/pitch) for a, b in points})
        encoded = "".join(f"{x},{y}\n" for x, y in coords).encode("ascii")
        z = np.array([complex(float(x), float(y)) for x, y in coords])
        specs = STRESS if stress else [DEFAULT]
        votes = {key: (R, rows) for key, R, rows in rankings(z, specs)}
        out[panel] = len(z), sha256(encoded).hexdigest(), votes
    if len(out) != 12 or sum(n for n, _, _ in out.values()) != 141897:
        raise ValueError("Unexpected original mask inventory")
    return out


def report(predictions, stress):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["panel", "pixels", "ratio", "runner_up_ratio", "score",
                     "runner_up_score", "margin", "b", "runner_up_b", "radius95_px",
                     "published_ratio", "match", "xy_sha256"])
    for tag, (n, digest, votes) in predictions.items():
        R, rows = votes[DEFAULT]
        first, second = rows[:2]
        a, winner, b = first
        c, other, d = second
        expected = rotation.RATIOS[tag]
        writer.writerow([tag, n, str(winner), str(other), f"{a:.9f}", f"{c:.9f}",
                         f"{a-c:.9f}", f"{b:.2f}", f"{d:.2f}", f"{R:.6f}",
                         expected, winner == expected, digest])
        print(f"{tag} {str(winner):>4} second {str(other):>5} margin {a-c:.6f}")
    for key in STRESS if stress else [DEFAULT]:
        misses = [(tag, str(votes[key][1][0][1])) for tag, (_, _, votes) in predictions.items()
                  if votes[key][1][0][1] != rotation.RATIOS[tag]]
        print(f"percentile {key[0]}  |b| <= {key[1]/100:.2f}  "
              f"{len(predictions)-len(misses)}/{len(predictions)}  misses {misses}")
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = report(predict(args.stress), args.stress)
    if args.save:
        with RECEIPT.open("x", encoding="utf-8", newline="") as stream:
            stream.write(result)
        print("Created", RECEIPT.name)
    elif RECEIPT.read_text(encoding="utf-8") != result:
        raise ValueError("Phase vote did not reproduce the saved receipt")
    else:
        print("PASS  retrospective geometry vote replayed on the twelve original masks")


if __name__ == "__main__":
    main()
