"""Replay the SVD lemmas using the project's pinned checker."""
from pathlib import Path
import sys


def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "direct_inverse_2026_12_22"))
    import verify_compression as replay

    replay.HERE = here
    replay.TARGETS = {"SingularBounds.lean": {
        "weighted_variance", "rayleigh_lower", "svd_strip_exclusion",
        "dot_upper", "svd_support_exclusion", "weighted_radius_bound", "weighted_radius_attained",
    }}
    if "--mathlib-root" not in sys.argv and not any(s.startswith("--mathlib-root=") for s in sys.argv):
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p/"Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()


if __name__ == "__main__":
    main()
