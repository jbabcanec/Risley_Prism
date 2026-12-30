"""Replay the periodic gain estimates and the one-slot supporting-line theorem."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OPTICS = HERE.parent / "optics"
RANK = HERE.parents[1] / "count_frontier_2026_12_23" / "rank"

TARGETS = {
    "Optic.lean": set(),
    "SnellMargins.lean": {"snell_margins", "snell_transmitted_sq", "snell_transverse_change"},
    "OvalSupport.lean": {"oval_supported"},
    "OvalBounds.lean": {"rounded_oval_signs", "oval_gains_supported"},
    "GainJet.lean": {"G2.linear", "G2.recip", "G2.sqrtShift", "G2.mul", "G2.add"},
    "GainKick.lean": {"gain_c", "gain_kick_deriv", "gain_kick"},
    "GainField.lean": {"gain_shift", "gain_weight", "gain_b", "gain_diff", "gain_change",
                       "gain_axial", "gain_inv_axial", "gain_secant"},
    "GainBounds.lean": {"gain_g", "gain_j", "gain_g_lower", "snell_gain_support"},
}


class Sources:
    def __truediv__(self, name):
        if name in {"Optic.lean", "SnellMargins.lean"}:
            return OPTICS / name
        if name in {"OvalSupport.lean", "OvalBounds.lean"}:
            return RANK / name
        return HERE / name


def main():
    sys.path.insert(0, str(HERE.parents[1] / "direct_inverse_2026_12_22"))
    import verify_compression as replay
    replay.HERE = Sources()
    replay.TARGETS = TARGETS
    if len(sys.argv) == 1:
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p / "Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()


if __name__ == "__main__":
    main()
