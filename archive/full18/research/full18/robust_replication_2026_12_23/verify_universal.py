"""Replay UniversalFit.lean using the pinned Lean 4.33.0 checker.

From this directory, run python -B verify_universal.py.
Optionally append --mathlib-root PATH for a prebuilt Mathlib tree.
Otherwise the shared checker uses the local build or cached packages.
"""

import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "direct_inverse_2026_12_22"))
    import verify_compression as replay

    replay.HERE = here
    replay.TARGETS = {"UniversalFit.lean": {
        "firstFit_some", "firstFit_none", "fit_sound",
        "fit_miss", "fit_replication", "fit_five_percent",
        "fit_label", "fit_label_collision", "fit_cover_exists",
        "fit_scores_exist", "fit_sampled_scores", "fit_uniform_search",
        "fit_scan_distance", "fit_scan_bounded", "fit_scan_uniform",
        "fit_scan_sharp", "fit_chain", "fit_visit",
        "fit_waypoints", "fit_walk_transfer", "fit_connected_replication",
        "fit_graph_necessary", "fit_polygon_trace", "fit_segment",
        "fit_graph_polygon", "fit_graph_iff",
    }}
    if "--mathlib-root" not in sys.argv and not any(s.startswith("--mathlib-root=") for s in sys.argv):
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p/"Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()


if __name__ == "__main__":
    main()
