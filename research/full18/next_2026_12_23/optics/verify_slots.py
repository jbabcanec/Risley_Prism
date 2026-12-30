"""Replay the three-slot proof, including gains, geometry and counts."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / "count_frontier_2026_12_23"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gains"))
sys.path.insert(0, str(HERE.parents[1] / "direct_inverse_2026_12_22"))
import verify_compression as replay
import verify_gains
import verify_optics

TARGETS = {
    **verify_gains.TARGETS, **verify_optics.TARGETS,
    "Launch.lean": {"snell_p_bound", "snell_q_bound"},
    "MinimumCount.lean": {"count_threshold_iff", "count_certificate_iff", "countSearch_terminates"},
    "SingularBounds.lean": {"svd_support_exclusion"},
    "WitnessBridge.lean": {"spectral_minimum_two", "gains_minimum_two"},
    "SnellBridge.lean": {"snell_one_supported", "snell_minimum_two"},
    "SnellSlots.lean": {"snell_inactive", "snell_post", "snell_step_screen"},
    "Train.lean": {"train_one", "train_one_supported", "train_exact", "train_minimum_two"},
    "Registration.lean": {"registered_coverage", "registered_support",
                           "train_registered_lower", "train_registered_exact"},
}


class Sources:
    def __truediv__(self, name):
        if name in {"MinimumCount.lean", "WitnessBridge.lean"}:
            return PREV / "lean" / name
        if name == "SingularBounds.lean":
            return PREV / "rank" / name
        if name in verify_gains.TARGETS or name == "Launch.lean":
            return verify_gains.Sources() / name
        return HERE / name


if __name__ == "__main__":
    replay.HERE, replay.TARGETS = Sources(), TARGETS
    if len(sys.argv) == 1:
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p / "Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()
