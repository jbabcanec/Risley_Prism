"""The reference setups, as exact fractions, in the order of jets.py.

Three prisms: the reference setup of the proof notes. Two prisms: its first two prisms, with the
screen where the first vertex of the third prism was, which is the chain called level 2 in the
certificate of the conditions of general_wedge_proof.md. Rates are in radians per unit of time and
have the ratios of the reference setup. For consecutive exposures they are 2 pi times TURNS.
"""
from fractions import Fraction as Q

TURNS = ["0.065", "-0.095", "0.035"]                      # turns per exposure
RATES = ["1.3", "-1.9", "0.7"]                            # the same ratios
ENTRANCE = ["0.020", "0.035", "-0.030", "0.015", "0.025", "-0.020"]
EXIT = ["0.205", "0.080", "0.110", "-0.120", "0.150", "0.095"]
INDEX = ["1.475", "1.525", "1.500"]
REST = {2: ["8/3", "8/3"], 3: ["125/3", "8/3"]}           # screen distance, gap
BEAM = ["0.0175", "-0.0262", "2/3", "-1"]                 # incident slope, offset


def reference(m, rates=RATES):
    return [Q(t) for t in rates[:m] + ENTRANCE[:2 * m] + EXIT[:2 * m] + INDEX[:m] + REST[m] + BEAM]
