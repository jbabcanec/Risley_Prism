# How fast can two or three Risley wedges track an entire field?

Across the **entire 13.761252593… mm radius field** of the specified three-wedge instrument, it can follow every allowed target at **0.03071626 mm/s** when the first spot, like every subsequent spot, must be within 0.01 mm per coordinate. Every centered pair in the comparison has a guaranteed speed of **at most 0.00510376 mm/s**. This proves a gain of **at least 6.0183×** across the whole native field, including its rim. On the closed **9.9 mm radius disk**, containing every stock pair's complete native reach, the triple guarantee increases to **0.0409 mm/s** with zero modeled error and the gain is **at least 8.0137×**. The exact optimal speeds on both wide fields remain open. [Native field controller](native_edge.md) · [Interior controller](extension_exact.md) · [Two-wedge obstruction](game.md) · [Comparison replay](envelope.py)

## Matched comparison

The target starts at rest at any chosen point, stays in the field indefinitely, and has Euclidean acceleration at most 1 mm/s². The controller observes its position through the present. On acquisition it may set a compatible initial configuration at rest. Each shaft can turn without an angular stop, at up to 0.4 rad/s and 1 rad/s². All six clear aperture radii are 10.04 mm. The fixed screen is 120 mm past the last exit vertex, the axial gaps are 8 mm, and the glass index is 1.51509. Both instruments use the same centered axial source, screen, three slots, thicknesses and motor limits. The pair has one plane-parallel plate. The speed and acceleration limits are declared benchmark assumptions. The certified optical quantity is the monochromatic center ray with exact calibration, observation and actuation. [Optical specification](optical_theory.md) · [Hardware references](../realistic_yes_2026_11_18/hardware.md)

Each lower endpoint below comes from one causal controller working for **all** admissible paths, including paths that reverse, wind indefinitely or cross the optical axis. Each upper endpoint follows from an obstruction for every possible controller. Bounds are rounded outwards. The pair column allows the designer to choose the wedge powers once for that field. The triple column uses the same fixed three wedges in every row. Motors start at rest throughout. The first two rows show the effect of requiring an exact initial hit at the outer rim. The last two rows satisfy either acquisition convention.

| Closed field radius | Best centered pair, mm/s | Specified triple, mm/s | Proved minimum speed gain |
|---|---:|---:|---:|
| Full native 13.761252593… mm, initial hit within tolerance | 0.00029075 to 0.00510376 | 0.03071626 to 1.58112024 | 6.0183× |
| Same full native disk, first hit exactly on target | 0.00029075 to 0.00510376 | 0.00700 to 0.08188484 | 1.3715× |
| 9.9 mm | 0.00029338 to 0.00510376 | 0.04090 to 1.58112024 | 8.0137× |
| 0.50 mm | 0.00056768 to 0.00510376 | 1.00000, exact attainable maximum | 195.93× |

The stock three wedges each have tangent slope 0.0679. With any one replaced by the plate, the stock pair misses the origin by at least 0.3574 mm even when both motors are stationary. Its three possible annuli end at radii from 8.785 to 9.487 mm. The 9.9 mm disk contains all three annuli. For the comparison we also allow differently powered pairs, outside the single stock part's tolerance. One calibrated pair with slopes 0.08 and approximately 0.08687788 covers the whole 9.9 mm disk and proves its positive lower bound. The pair's upper bound allows arbitrary fixed powers and axial separations satisfying the stated rotational symmetry and continuity. Thus the advantage persists when the designer can eliminate the pair's central blind spot. The three-stock-wedge static field is the disk ending at 13.76125259… mm, about 45.06% farther out than the widest stock pair. [Static field proof](radial_optics.md) · [Pair calibration](tuned_pair.py)

For the full native disk comparison, a second pair with slopes 0.11 and approximately 0.11973448 reaches past 14.30 mm while clearing all six faces. It supplies the positive lower bound on that entire field for either acquisition rule. [Calibrated full-field replay](envelope.py)

## What changes with the third wedge

For two centered rotating wedges, a common rotation turns the entire image through the same angle. Write the spot as a common rotation of a function of the one remaining relative angle. On a repeating small loop about the axis, the target's tolerance tube keeps the spot away from zero. The allowed relative angle also misses at least one setting that sends the spot farther away. The relative angle is then confined to an arc and can contribute only a bounded total change in bearing. One shaft must average a full turn per target lap, however the wedges were calibrated and even if the entire target motion is supplied in advance. A rounded square just outside the coordinate tolerance gives the stated limit while respecting the target acceleration cap. With a circular Euclidean tolerance of radius ε the limit is Ωε when the field and acceleration permit the loop. [Winding proof and hypotheses](game.md)

The third wedge gives a spare choice of angle at a given spot. Near the axis one can park a wedge and steer the other two on a single regular inverse of the exact Snell map. Farther out, rotate all three together to set the bearing and vary their relative angles to set the radius. A controller uses past positions to turn the spare wedge smoothly where these two inverses overlap, while solving for the **current** spot. The interval proof bounds speed, acceleration, transmission and aperture clearance continuously. For the 9.9 mm disk the demanded shaft speed stays below 0.302332 rad/s and its acceleration below 0.999214 rad/s² at the certified target speed. [Control law and derivative bounds](extension_exact.md) · [Interval optical bounds](radial_optics.md)

The dependence on tolerance changes at the outer rim.

- At **zero error**, the guaranteed speed for a centered pair on all three disks is zero. A target can traverse arbitrarily small loops faster in angle than the motor while respecting both its linear speed and acceleration caps. The triple's 0.0409 mm/s guarantee on the 9.9 mm disk holds all the way to zero error. For small positive tolerances the best centered pair's speed is bounded above and below by positive constants times ε on every disk in the table. On the two interior disks the triple-to-best-pair speed ratio consequently grows on the order of 1/ε under these fixed motion limits. [Calibrated lower bound and winding upper bound](game.md)
- On the **whole native disk including the rim**, the triple speed scales as **ε to the power 3/4**, up to fixed positive factors, as ε tends to zero. This proves that the gain over the best centered pair scales as **ε to the power −1/4**. At maximum reach the optical elements align. From rest the shafts can change angle by order time², and the resulting inward beam displacement is only of order time⁴. An accelerating target can leave the rim at order time². Spending part of the tolerance on clearance from this singular rim and steering through the remaining field gives the matching speed exponent. The exponent applies to both acquisition rules. [Matching upper and lower proofs](edge_scaling.md) · [Finite-tolerance rim obstruction](envelope_theory.md)
- On the 0.50 mm disk, a target that starts at rest and stays in the field cannot exceed 1 mm/s under the declared acceleration cap. Projecting its motion onto its current heading gives a required diameter of at least speed²/acceleration, and a rest-to-rest diameter crossing attains equality. The triple tracks this entire class with its first wedge parked. Here it is the third optical wedge that matters. [Central disk construction](optical_theory.md)

At larger radii the triple also encounters a winding limit. In the frame of its first shaft, even the most westerly reachable spot lies less than 3.941 mm west. A target whose entire error tube circles outside that cutoff again forces the shaft to turn once per lap. This gives the 1.58112024 mm/s upper endpoint for this triple. Closing the interval between that obstruction and the exhibited controller is the remaining speed question. Both describe continuous tracking with variable shaft rates. The separate 18-parameter inverse concerns reconstruction from sampled workpieces. [Outer winding proof](game.md) · [Numerical certificate](triple_upper.py)

## General theory and reproduction

A compactness theorem expresses the optimal causal error on a closed admissible instrument model as the supremum of optimal errors on finite branching target histories. Exact one-shaft displacement intervals enforce both motor limits between prescribed angular velocities. This characterizes the value and permits sharper impossibility certificates. Extracting the optimum efficiently for the calibrated Snell bench is still open. A separate equal-kick planar model admits a sharp analytic three-wedge rate under pure speed limits from every acquired configuration. [General tracking value](envelope_theory.md) · [Planar theorem and its scope](planar.md)

Run from the repository root. The comparison command replays the optical enclosures and exact rational motor budgets. The derivative and winding checks do not depend on sampling a library of target paths.

~~~powershell
python -B research/full18/tracking_limits_2026_11_20/envelope.py
python -B research/full18/tracking_limits_2026_11_20/extension_exact.py --replay-optics
python -B research/full18/tracking_limits_2026_11_20/envelope_checks.py
python -B research/full18/tracking_limits_2026_11_20/optical_checks.py
python -B research/full18/tracking_limits_2026_11_20/radial_checks.py
python -B research/full18/tracking_limits_2026_11_20/game_checks.py
python -B research/full18/tracking_limits_2026_11_20/planar_checks.py
python -B research/full18/tracking_limits_2026_11_20/native_edge_checks.py
~~~
