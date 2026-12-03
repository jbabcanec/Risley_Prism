"""Can the proved solver of November 30 be opened to unknown wedge angles and a realistic tilt?

Its mathematics (the ninth-order expansion with a proved bound on the rest) treats the wedge
slopes as variables. Only the class it was run on fixed them to one catalogue wedge. This script
computes, for classes with the wedge angle free up to a limit and the tilt up to 2 degrees, the
proved bound on everything beyond ninth order and the proved sizes of the combination tones.
Glass index is the one of the expansion, 1.51509.

    python -B real_class_constants.py
"""
from fractions import Fraction
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guarantee_2026_11_30"))
import bounds                                            # noqa: E402
import certified                                         # noqa: E402
import joint                                             # noqa: E402


def real_class(max_wedge_deg, min_wedge_deg=1.0, tilt_deg=2.0):
    r_hi = float(np.tan(np.deg2rad(max_wedge_deg)))
    ru = Fraction(int(np.ceil(r_hi * 200)), 200)                       # a little above the largest slope
    t = float(np.tan(np.deg2rad(tilt_deg)))
    rq = Fraction(int(np.ceil(np.sqrt(2) * t * 400)), 400)
    return dict(certified.WIDE, r_lo=float(np.tan(np.deg2rad(min_wedge_deg))), r_hi=r_hi, t_max=t, b_max=5.0,
                radii=dict(ru=ru, rq=rq, cmax=Fraction(20), gmax=Fraction(16), dmax=Fraction(210)))


def main():
    for max_wedge in (4.0, 6.0, 8.0, 10.0):
        cls = real_class(max_wedge)
        start = time.perf_counter()
        try:
            ex = certified.expansion(cls)
            con = certified.class_constants(cls)
            modes = joint.mode_constants(cls)
        except Exception as exc:
            print("wedges up to %4.1f deg: the bound does not exist (%s)" % (max_wedge, repr(exc)[:120]), flush=True)
            continue
        print("wedges 1 to %4.1f deg, tilt 2 deg, glass 1.51509, screen 50 to 200, gap 2 to 15, offset 5 mm:" % max_wedge)
        print("   beyond ninth order: at most %.2f um" % (1000 * ex.tail))
        print("   all combination tones together: at most %.0f um; after the 24 largest are modelled: %.1f um" % (
            1000 * con["rho"], 1000 * modes["rest"]))
        print("   wedge tones between %.2f and %.2f mm   (%.0f s)" % (con["A_lo"], con["A_hi"], time.perf_counter() - start), flush=True)


if __name__ == "__main__":
    main()
