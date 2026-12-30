"""The two interval certificates of Theorem 1 with the thickness and the exposure as the units.

Same reference setup as in audit_2026_12_29, written with its natural numbers: lengths divided by
the thickness, rates in turns per exposure. The code of the two certificates is imported and not
changed. Only the numbers of the setup are replaced.

    python -B certificates.py rank|generic
"""
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_2026_12_29"))

from mpmath import iv                                     # noqa: E402

# rates per exposure, entrance slopes, exit slopes, indices, screen, gap, incident slope, offset
SETUP = ["0.065", "-0.095", "0.035",
         "0.020", "0.035", "-0.030", "0.015", "0.025", "-0.020",
         "0.205", "0.080", "0.110", "-0.120", "0.150", "0.095",
         "1.475", "1.525", "1.500",
         "125/3", "8/3", "0.0175", "-0.0262", "2/3", "-1"]


def number(text):
    """An interval that contains the exact value of a decimal or a fraction."""
    q = Q(text)
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def rank():
    import certify_rank as c

    def variable(i):
        g = [c.ZERO] * c.NP
        g[i] = iv.mpf(1)
        return c.D(number(SETUP[i]), g)

    c.X0 = [t if "/" not in t else str(float(Q(t))) for t in SETUP]      # used only to test that three slopes are not 0
    c.H, c.L0, c.S, c.variable = [1, 1, 1], 2, 1, variable
    c.main()


def generic():
    import certify_generic as c
    v = [number(t) for t in SETUP]
    c.SETUP.update(N=v[0:3], sa=[(v[3], v[4]), (v[5], v[6]), (v[7], v[8])],
                   sb=[(v[9], v[10]), (v[11], v[12]), (v[13], v[14])], n=v[15:18],
                   h=[1, 1, 1], gaps=[v[19], v[19]], d=v[18], s0=(v[20], v[21]), b=(v[22], v[23]), L0=2, s=1)
    planes = c.faces                                      # positions are intervals now: wrap them for complex arithmetic
    c.faces = lambda theta: [(c.C.lift(z), slope, index) for z, slope, index in planes(theta)]
    c.main()


if __name__ == "__main__":
    print("Reference setup in thicknesses and exposures: " + ", ".join(SETUP) + "; thickness 1, reference distance 2")
    {"rank": rank, "generic": generic}[sys.argv[1]]()
