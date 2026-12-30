"""Check the supporting-line theorem with the Wedge Lean 4.33.0 verifier."""
import sys
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "direct_inverse_2026_12_22"))
    import verify_compression as replay

    replay.HERE = here
    replay.TARGETS = {"OvalSupport.lean": {"oval_supported"},
                      "OvalBounds.lean": {"rounded_oval_signs", "oval_gains_supported"}}
    if len(sys.argv) == 1:
        built = Path.home() / "AppData/Local/Temp/WedgeGerms-841aa197d6"
        if any((p/"Mathlib.olean").is_file() for p in replay.libraries(built)):
            sys.argv.extend(["--mathlib-root", str(built)])
    replay.main()
