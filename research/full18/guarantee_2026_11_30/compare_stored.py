"""Do the changes of the night of November 30 leave the stored answers of the ordinary solver alone?

evidence_airtight_joint.py runs the ordinary solver again on scans of the earlier runs S, Q, E and
D. This script compares those new answers and counts of linear programs with the stored ones
(evidence_two_results.json, evidence_close_results.json). check_class_rows.py does the same for
every stored NO of runs C, E, M and S.

    python -B compare_stored.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    new = load("evidence_airtight_joint_results.json")
    two, close = load("evidence_two_results.json"), load("evidence_close_results.json")
    total = same = 0
    for tag, old_rows, key in (("J1", two["S"], "status"), ("J2", two["Q"], "status"), ("J3", close["E"], "moved_spot"),
                               ("J4", close["D"], "status")):
        rows = new.get(tag, [])
        lps_key = "moved_spot_lps" if key == "moved_spot" else "lps"
        agree = sum(r["ordinary"] == old_rows[i][key] for i, r in enumerate(rows))
        counts = sum(r["ordinary"] == old_rows[i][key] and r["ordinary_lps"] == old_rows[i].get(lps_key) for i, r in enumerate(rows))
        changed = [(i, old_rows[i][key], r["ordinary"]) for i, r in enumerate(rows) if r["ordinary"] != old_rows[i][key]]
        print("%s: %d scans; ordinary answer as stored in %d; answer and count of linear programs as stored in %d; changed: %s"
              % (tag, len(rows), agree, counts, changed))
        total += len(rows)
        same += agree
    print("ordinary answers as stored: %d of %d" % (same, total))
