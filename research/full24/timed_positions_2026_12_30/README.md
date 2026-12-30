# Positions at chosen times and at consecutive exposures

December 30, 2026. This folder answers one question: how many exact positions at known times determine a scanner of two or three rotating wedges, when both faces of every wedge are tilted by arbitrary amounts in arbitrary directions?

| | two prisms, 18 unknowns | three prisms, 24 unknowns |
|---|---:|---:|
| positions that suffice at chosen times | 10 | 13 |
| positions that are too few, whatever the times | 9 | 12 |
| positions that suffice at consecutive exposures, less than half a turn per exposure | 17 | 23 |

"Suffice" means for all setups outside a set of measure zero. The statements and the written proof are in [timed_positions.md](timed_positions.md). The entry 23 is the theorem of [general_wedge_proof.md](../audit_2026_12_29/general_wedge_proof.md). The other entries are new here.

## Files and commands

| File | What it does |
|---|---|
| [timed_positions.md](timed_positions.md) | Theorems E and F with proof |
| [jets.py](jets.py) | The spot near one instant as a power series in time, with derivatives in all unknowns |
| [setups.py](setups.py) | The reference setups as exact fractions |
| [find_pair.py](find_pair.py) | Finds two setups that share 9 or 12 positions. Output: four JSON files and four `find_*.log` files |
| [certify.py](certify.py) | Interval arithmetic at 300 bits. Output: eight `certify_*.log` files |
| [special_setups.py](special_setups.py) | Ranks at special setups and the effect of whole extra turns, with 60 digits and without intervals |

```
python -B find_pair.py taylor 2        (also taylor 3, exposures 2, exposures 3)
python -B certify.py taylor 2          (also pair, example and rank, each with 2 or 3)
python -B special_setups.py rank 2     (also rank 3, and alias)
```

Python 3.11, NumPy, mpmath 1.3 and gmpy2. Every command ends in less than 20 seconds on one thread. The random choice in `find_pair.py` has the fixed seed 1.

## Results

All eight certificates pass. The two setups of three prisms in `exposures3.json` give the same positions at the exposures 0 to 11 and differ in the first index (1.4867 and 1.4761) and in the third (1.4877 and 1.5073). At the exposure 12 they differ by 0.0014 thicknesses, and at the exposure 17 by 0.02.

At special setups the derivative of the positions loses rank for a beam along the axis (16 of 18 and 23 of 24) and for a first rotor at rest (12 of 18 and 19 of 24). It keeps full rank for a second or third rotor at rest, for equal rates, for rates in small integer ratios and for identical catalogue wedges.

## Review and corrections

A separate AI review read the note and the two notes it builds on, repeated every certificate and recomputed the ranks, the pairs and the conditions with a ray trace of its own. It found no fatal error. It did find gaps and wrong or loose wording, and each was checked before it was changed:

1. Unequal thicknesses (Section 8, item 4): the earlier text claimed every statement for almost all thicknesses. Theorem E(c) is covered only near equal thicknesses.
2. The proof now says how the computations at one reference distance carry over to every other.
3. The conditions $n_j>1$, $g>0$ and $d>0$ are written out where they are used. The same addition was made in the definition of a setup in [unknown_times.md](../unknown_times_2026_12_30/unknown_times.md).
4. A displaced last exposure at a rational fraction of a frame is always an exception as long as the rates are unrestricted, because whole extra turns are not visible there. The earlier text did not say so.
5. The remark on extra turns needed the slopes at time zero to be turned as well when the exposures do not start at time zero.
6. Equal rates and a second or third rotor at rest were called exceptional without evidence. The computed ranks do not support that, and the text now says so.
7. The last step of the Newton test in `certify.py` was rounded to nearest and is now rounded outward. The four outputs did not change.
8. In [general_wedge_proof.md](../audit_2026_12_29/general_wedge_proof.md) the proof of Lemma 7.3 now says why the loops can be taken around general points.

None of these changes a number in the table above. The proof has not been checked in Lean or by anyone outside the project.

## Limits

Positions and times are exact. The thicknesses are known and equal, and the two gaps are equal. The proof does not provide a method for computing the setup. For consecutive exposures the least number of positions is not known. It lies between 10 and 17 for two prisms and between 13 and 23 for three.
