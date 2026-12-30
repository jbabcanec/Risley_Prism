"""Replay the one-active Snell screen identities with pinned Lean 4.33.0."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "direct_inverse_2026_12_22"))
import verify_compression as replay

TARGETS = {
    "Optic.lean": set(),
    "SnellMargins.lean": {"snell_incidence_pos", "snell_discriminant",
                          "snell_transverse_change", "snell_transmitted_sq", "snell_margins"},
    "SnellRay.lean": {"snell_scale_pos", "snell_kick", "snell_outgoing", "snell_quadratic",
                      "snell_axial", "snell_depth"},
    "SnellScreen.lean": {"snell_flight", "snell_screen", "snell_parametrized"},
}

if __name__ == "__main__":
    replay.HERE, replay.TARGETS = HERE, TARGETS
    if len(sys.argv) == 1:
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p / "Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()
