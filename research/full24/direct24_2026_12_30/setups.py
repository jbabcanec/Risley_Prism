"""The three setups used in this folder.

reference and tilted were chosen on December 29 (recover24_2026_12_29/one_scan.py).
edge was written down on December 30 before anything was run on it: every one of the six faces
tilted by 17 degrees (the class allows 18), the two faces of each prism 60 degrees apart in
direction, a far screen, a small gap, three different glasses, speeds without a simple relation.
"""
import numpy as np

import direct24                                          # noqa: F401  sets the path to the December 29 files
from one_scan import CROOKED, X0


def _faces(tilt, directions):
    a = np.deg2rad(directions)
    return np.tan(np.deg2rad(tilt)) * np.c_[np.cos(a), np.sin(a)].ravel()


EDGE = np.r_[2.87, -0.83, 1.71,
             _faces(17.0, [40.0, 200.0, 310.0]), _faces(17.0, [100.0, 140.0, 10.0]),
             1.46, 1.54, 1.49, 185.0, 3.0, -0.030, 0.020, 4.0, -1.0]
SETUPS = {"reference": X0, "tilted": CROOKED, "edge": EDGE}
