"""Bind the reported three-prism half cone to the Lean direction test."""
import hashlib
import math
from pathlib import Path
import fitz

HERE = Path(__file__).resolve().parent
PDF = HERE.parents[3] / "resources/References/Ostaszewski 2006 Risley Prism Beam Pointer.pdf"
EXPECTED = "5ffdeb125b79faf189b5c38353507192e2d7f02c624f4e3cb4e20cc8614fa425"


def main():
    if hashlib.sha256(PDF.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("The table must be checked against the original PDF.")
    with fitz.open(PDF) as source:
        page = " ".join(source[8].get_text().split())
    for phrase in ("three-prism assembly", "Summary of performance parameters measured",
                   "Field of regard ±72-deg half cone angle", "silicon"):
        if phrase not in page:
            raise ValueError(f"Missing table or apparatus information: {phrase}")
    print(f"Source SHA256 {EXPECTED}")
    print("Ostaszewski et al., SPIE 6304, 630406 (2006), p. 9, Table 1")
    print("Reported half cone 72 degrees from the axis (not total span).")
    print("December outgoing transverse norm <= 0.6935 by PhaseScan.snell_prior.")
    print(f"Illustrative conversions: asin(0.6935) = {math.degrees(math.asin(0.6935)):.6f} deg,"
          f" sin(72 deg) = {math.sin(math.radians(72)):.8f}.")
    print("Exact exclusion is checked separately by PhaseScan.field_excludes_72 in FieldLimit.lean.")
    print("This is a field-of-regard comparison. No beam coordinates were inferred.")


if __name__ == "__main__":
    main()
