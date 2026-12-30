> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md)

# T5 attack, continued: a shape-free ordering test for the rotor coordinates, its blind families, and what closes them

September 18, 2026. Selected target: T5 (paper/FINISH_LINE.md). Criterion
unchanged. T10 remains deferred. Continuation of
[T5_MONOTONE_SEARCH_VERDICT_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_MONOTONE_SEARCH_VERDICT_2026_09_17.md),
which named the missing piece: a joint, multi-sample test that stays
informative at coarse box widths with wrapped rotor phases.

**T5 remains open. No major target was crossed off.**

This sprint supplies such a test for the six rotor coordinates (speeds and
phases), measures its power and its exact blind spot, and identifies what
the blind spot needs. No archive input, replay or recovery campaign ran; the
only optical evaluations are of the seed-2026 battery scans and random
synthetic parameter vectors.

## 1. The full position is increasing in every tilt

The 09-17 lemma covered the exit direction. The workpiece position adds
lateral terms, and analytically
d x / d m_3 = D_3 t_6' - p_5 (t_6 - t_5) / (1 - m_3 t_5), with D_3 the
remaining propagation distance and p_5 the lateral position at the last exit
face; the negative part needs |p_5| of order d_W / (3 m_3), which the
admissible prior does not reach. Numerically the position is increasing in
each tilt sine at 19,984 uniform admissible prior points and at 292,984
points of which half were pushed to the lateral-heavy corners (largest gap,
smallest workpiece distance, extreme beam offsets and angles, largest
wedges and indices): minimum derivative 15.3, never negative. The ratio of
the full derivative to the direction term d_W dt_6/ds lies in [0.93, 1.45]
(1st to 99th percentile). This is a stated assumption with sampling
evidence, not a proved lemma; the proof obligation is recorded.

## 2. The ordering test (shape-free)

For a rotor box (speeds N_i, phases ay_i) with the wedge signs fixed, the
tilt-sine difference between samples k > j of prism i is
A_i (cos g_k - cos g_j) = -2 A_i sin(mean) sin(half step) on the x axis and
2 A_i cos(mean) sin(half step) on the y axis, with
mean = ay_i + (k + j) w_i / 2 and half step = (k - j) w_i / 2, both affine in
(ay_i, w_i). Their ranges over the box are exact, so the sign of each tilt
difference is certain whenever both factors have certain sign, even when the
absolute phase is wide. If all three tilt differences are certainly
nonnegative, section 1 gives x_k >= x_j - 2 eta (and likewise for y); a
violation excludes the box. Nothing about the shape enters except the wedge
signs. Implementation: risley_lattice/ordering.py.

Soundness: zero violations on all 30 battery truths at rotor widths (0.2 Hz,
36 deg), (0.05, 5), (0.01, 1) and (0.002, 0.2), with about 40, 1,100, 6,600
and 9,200 active constraints per box respectively.

Power on random rotor boxes of case 0 with every shape coordinate at its
full prior (200 boxes per row, scratch order_power.py; the reproducible
script uses the same protocol):

| speed width (Hz) | phase width (deg) | excluded | mean constraints |
|---|---|---|---|
| 1.0 | 36 | 8% | 0 |
| 0.5 | 36 | 32% | 3 |
| 0.25 | 36 | 63% | 14 |
| 0.25 | 18 | 74% | 30 |
| 0.10 | 18 | 90% | 186 |
| 0.05 | 4.5 | 92% | 1,023 |
| 0.02 | 2 | 99.5% | 4,164 |

Cost about 10 ms per box. This is the first coarse-scale joint test in the
project that ignores the shape entirely.

## 3. The blind families

A rotor-only branch-and-bound (six dimensions, wedge signs of case 0 fixed
at (-, -, +), tolerance 0.02 Hz and 2 deg) does not terminate: 100,000 boxes,
31,766 survivors, all with the three speeds in [3.28, 3.5] Hz and the three
phases near 18 deg, far from the truth (-2.25, 0.98, -0.23 Hz). In that
region each prism alone has 14,894 certain pairs, but the three signs never
agree: two rotors in sync with opposite wedge signs always predict opposite
tilt-difference signs, so the box carries zero constraints. Case 1 shows the
same signature. The blind set is structured: rotors in sync with mixed wedge
signs (a 2-D family for three in sync, 4-D families for two in sync and one
free). At its core sits the exact flat-plate compensation ambiguity already
in FAILURE_THEORY.md (two counter-tilted prisms rotating together can
cancel). Away from exact cancellation these families are excluded by the
data only through magnitudes, never through signs.

A second, independent weakness appears on cases whose wedges share a sign
(cases 5 and 7), where no in-sync family is blind: the rotor-only search
still processes 100,000 boxes with exactly half excluded at every level
and reaches no leaf. Instrumenting case 7 shows why: deep undecided boxes
far from the truth (speeds 3.3, 3.1, 2.2 Hz against 2.24, 1.14, -0.19)
carry about 350 certain constraints and violate none. Their prism-1
predicted signs agree with the truth's on only 50% of certain pairs, as
they should, but the constraints that survive selection are strongly
correlated (same k - j, consecutive k), so 180 all-agree pairs carry only
of order ten independent bits, and among the millions of boxes at speed
width 0.05 to 0.1 Hz many satisfy them by chance. The sign test becomes
decisive only near 0.02 Hz and 2 deg (4,000 constraints, 99.5% of random
boxes excluded), so the tree above that resolution is essentially full:
of order 10^7 boxes or more for the six rotor coordinates. The test is
rigorous and shape-free but information-poor at intermediate widths.

## 4. Magnitudes do separate the blind families

A sampling proxy (300 to 400 random shapes in the box, pair differences of
the first samples, the data compared with the sampled range inflated by
30%) shows what a rigorous quantitative pair test could achieve. For the
in-sync families of case 0 with the shape at its full prior:

| rotor width | samples used | pairs | in-sync at 3.29 Hz | at 2.0 Hz | at 1.0 Hz | truth |
|---|---|---|---|---|---|---|
| 0.02 Hz, 2 deg | 60 | 1,770 | 266 / 202 | 274 / 247 | 166 / 138 | 0 / 0 |
| 0.10 Hz, 5 deg | 60 | 1,770 | 111 / 87 | 84 / 65 | 13 / 27 | |
| 0.25 Hz, 9 deg | 40 | 780 | 14 / 11 | 5 / 5 | 0 / 1 | 0 / 0 |
| 0.50 Hz, 9 deg | 30 | 435 | 2 / 1 | 1 / 0 | 0 / 0 | |
| 1.0 Hz, 18 deg | 15 | 105 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

(entries: pairs outside on x / on y.) With coarse shape cells (beam angles
within 3 deg, wedge magnitudes within 3 deg) the fraction outside rises to
30 to 37% of pairs at rotor width 0.02 Hz. So a quantitative pair test with
an enclosure within about 30% of the true range excludes the blind families
once their rotor boxes are at or below about 0.25 Hz and 9 deg, which is a
few hundred boxes for the 2-D family and about 10^4 for each 4-D family.

## 5. What a rigorous quantitative pair test needs, and what exists

The pair difference x_k - x_j equals a sum over prisms of gain times tilt
difference along the tilt segment (mean value theorem; the shape is common
to both samples). The tilt differences are exact (section 2); the gains
G_i = dx/ds_i must be enclosed over the box.

Exact-range Jacobian (risley_lattice/chainjac.py): stage derivatives are
explicit functions of the local angles, whose ranges are exact; the chain
rule propagates interval derivatives. Zero containment violations at box
widths 0.03 to 0.5 of the prior (after fixing a tangent-over-pi/2 bug);
midpoint equals central differences to 2e-7. Tightness is the problem: the
median relative width of the nonlinear columns is 0.17 at 1% width, 0.45 at
3%, 1.1 at 6%, 1.9 at 12%, 8 at 25% and 59 at 50%. For the tilt gains over
shape boxes around four battery truths (rotor width 0.02 Hz, 2 deg) the
enclosure has no finite value at full width, is finite at 4 to 10% of the
samples at half width, has negative lower bounds and ratios of 50 to 10^12
at quarter width, and ratios 4 to 26 at one-eighth width. The certified
Jacobian of fmodel is worse: it refuses every box whose speed width exceeds
about 2e-3 Hz and has relative width 0.3 to 2 where it works.

Gain structure (40,000 prior points): the tilt gain G_i is increasing in
the workpiece distance (100%), in its own index n_i (100%, both tilt signs)
and in the gap (99.9% for prisms 1 and 2; negligible dependence for prism
3), and is not monotone in any angle: beam angle 86/14 conditional on its
sign, own tilt 67/33, other tilts about 60/40, other indices 50/50 with
small effect. Log-derivatives: about 2 per unit index (own), 1.2 per radian
of beam angle, 1.3 per unit own tilt sine, 0.7 per unit other tilt, 0.15 per
unit other index, 0.008 per unit workpiece distance, 0.002 per unit offset.

Consequently the rigorous enclosure of a pair difference over a coarse
shape cell should be assembled as: exact endpoints in the affine
coordinates (the difference is affine in d_W, gap and offset for fixed
nonlinear coordinates); corner evaluation in each prism's own index;
subdivision of the beam angle (about 2 deg pieces) and of the own index
(about 0.1 pieces) with mean-value slack from chainjac on each narrow
sub-box, where its enclosure is tight; mean-value slack for the weak
coordinates. Estimated cost at present: about 100 s per shape cell in
Python (thousands of sub-boxes, one Jacobian call each), which for the
10^4 blind-family boxes of section 4 is days of computation. This is the
first finite, executable plan for the rotor coordinates on the full prior,
and it has not been executed.

## 6. Fixed-gate assessment

Established: a rigorous (modulo the stated tilt-monotonicity assumption),
shape-free, coarse-scale joint test for the rotor coordinates; its exact
blind set; the correlation of its constraints at intermediate widths;
evidence that magnitudes close the blind set; the gain structure that a
rigorous magnitude test can exploit. Not established: termination of the
rotor stage on the full prior (the blind families need the quantitative
test, not built, and even without them the sign test alone leaves a tree
of order 10^7 boxes), and anything about the shape stage beyond the 09-17
verdict (the exact-range Jacobian gives a joint test only below about 6%
width, and the shape stage's top of tree above that scale remains open).
The next lever is a magnitude test whose enclosure is tight at coarse
shape widths; section 5 gives the only route found, and its cost.

T5 and T7 remain open. Counts remain 504 saved recoveries and 15,255
admissible specifications without a saved recovery.

## 7. Evidence

- risley_lattice/monotone.py, risley_lattice/ordering.py, risley_lattice/chainjac.py.
- experiments/t5_rotor_ordering.py: modes tiltmono, gainmono, sound, power,
  rotor_bb, blind, jac; results under experiments/results/t5_rotor_2026_09_18/.
- The 100,000-box and 60,000-box rotor searches of cases 0 and 1 and the
  100,000-box searches of cases 5 and 7 (all-positive wedges) are scratch
  runs whose logs are copied to scratch_logs/ in that directory.
