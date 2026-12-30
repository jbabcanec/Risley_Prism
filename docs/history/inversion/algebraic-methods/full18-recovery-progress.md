> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_RECOVERY_PROGRESS.md)

# Full-18 recovery: four additional archived cases

September 16, 2026. This pass follows the explicit correction that the target is
all eighteen physical parameters or a valid resolution of archived failures.
Graph size and collective wedge bounds are supporting work, not that outcome.
The long population replay remains stopped.

## What was recovered

Every reported recovery meets the original strict criterion

\[
       \max_{j=1,\ldots,18}|\widehat\theta_j-\theta_j|<0.001
\]

in native coordinate units. All eighteen coordinates, including every glass
index and geometry/source coordinate, are unknown during completion. Selection
uses full-record canonical MSE and physical admissibility. Simulation truth is
kept outside the numerical worker and used only to generate observations and
score its saved answer. The development diagnosis for the order repair also
examined truth; its five order proposals and final selection do not use it.

- **320811, selected development case:** maximum error
  `7.370845156451367e-8`; MSE `2.3994710343113236e-25`.
  The first physical-dictionary proposal succeeds.
- **316177, frozen follow-up pilot:** maximum error
  `5.094591415399918e-12`; MSE `4.4727790125916244e-26`.
  The first proposal succeeds.
- **428374, frozen follow-up pilot:** maximum error
  `1.5351453441780905e-10`; MSE `3.7152099939531236e-25`.
  The first proposal succeeds.
- **162450, separate adaptive order repair:** maximum error
  `3.968779083152185e-9`; MSE `5.459981509901538e-24`.
  Its original frozen-pilot failure is retained: error `17.124174056616038`
  at MSE `1.978818156511527e-8`. The subsequent five nonidentity order proposals
  recover it; this repair is not counted as a frozen-pilot success.

All four retained estimates have positive interval physical margins at all
1,600 recorded samples over 80 seconds. Physical validity, numerical recovery,
local uniqueness, and a certified parameter-error bound are different claims.
These are numerical parameter recoveries with independently audited saved
evidence, not full-prior uniqueness certificates.

**Observation provenance:** the archived case IDs and archived estimates were
reused, but the observations were regenerated with the current `case_at/vec2pat`.
The original cloud observation arrays and exact executable revision are not
available. Consequently this is not a bit-for-bit replay of the original cloud
experiment. The numerical workers receive only `x0` and `observations` arrays.

## The mechanism: use the physical frequency pattern

For one weak prism, set its wedge tangent to zero at a proposed background.
Differentiate the complete downstream optical chain in the two Cartesian
directions of that prism's rotating normal. With
`c=(a cos(phi), a sin(phi))`, the first-order trace is

\[
 F-F_0=D_Nc+R,\qquad
 D_N(t)=\begin{pmatrix}
 H_x(t)\cos(2\pi Nt)&-H_x(t)\sin(2\pi Nt)\\
 H_y(t)\sin(2\pi Nt)& H_y(t)\cos(2\pi Nt)
 \end{pmatrix}.
\]

The time-dependent responses Hx and Hy carry modulation by the other prisms.
Thus the missing speed is matched against its coupled sidebands, rather than
being equated with one residual Fourier peak. Projecting off the other
parameters' tangent directions and minimizing over the two coefficients gives
one scalar frequency profile. The native signed wedge and phase restrictions
are retained as two disk sectors in coefficient space.

The implemented initializer uses at most 1,121 signed frequencies and five
bounded scalar refinements. Each proposal then releases all eighteen physical
coordinates in the existing exact-model completion. First-order glass/gain
confounding is not claimed solved by the two coefficients; nonlinear
completion must recover glass as well.

Implementation: [physical_weak_dictionary.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/physical_weak_dictionary.py).
Derivation: [PHYSICAL_WEAK_DICTIONARY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_WEAK_DICTIONARY.md).

### The pilot failure exposes a discrete ordering problem

For case 162450 the dictionary's first proposal found the missing speed near
`0.15`, with projected linear improvement `0.9997704250022992`. Nonlinear
completion nevertheless stalled in the wrong physical prism order. Its weak
glass index reached the lower bound while the full residual stayed nonzero.

Order cannot be repaired by merely relabeling the answer. Even for fixed
coefficients, the affine position transfers `T_i(P)=A_i P+c_i` obey

\[
 T_j(T_i(P))-T_i(T_j(P))
       =(A_j-1)c_i-(A_i-1)c_j.
\]

In the optical model the coefficients also depend on incoming direction, so
changing order additionally changes refraction. Each ordering is a distinct
physical hypothesis. The repair freezes the observation-selected estimate,
permutes its four prism blocks together through all five nonidentity orders,
and completes every seed with all eighteen coordinates free. Full-record MSE
selects order `(1,2,0)`; all five outcomes remain saved. This is not a proof that
every local minimum in every order was exhausted.

## What is actually proved about the new initializer

The new [certification note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_DICTIONARY_CERTIFICATION.md) derives the
following conditional statements. If the projected observation obeys

\[
 r=A_{N_*}c_*+e,\quad c_*\in C_\rho,\quad \|e\|\le\varepsilon,
\]

then a speed cell I is impossible whenever a validated lower bound gives

\[
       \inf_{N\in I,\ c\in C_\rho}\|r-A_Nc\|>\varepsilon.
\]

For a cell with center N0 and half-width h, a computable lower bound is
`max(0,d_lower(N0)-rho L h)`, where

\[
 L=\|P\|\,2\pi\sqrt{\sum_k t_k^2(H_{x,k}^2+H_{y,k}^2)}.
\]

Wrong-frequency signal subspaces separated from the true projected signal by
more than `2 epsilon` cannot win the exact profile minimization. These claims
follow from the triangle inequality and Taylor's theorem; no statistical
noise assumption is used. A finite grid of fitted upper scores is insufficient
to execute the exclusion theorem.

The missing numerical obligations are explicit: a domain containing the true
background; bounded nonlinear, glass, and background error; validated template
and projection arithmetic; and coverage of all frequency cells and physical
orderings. **Those hypotheses have not been established for these four cases.**
The new theorem explains what would turn this working initializer into a
certified frequency decision; it does not certify the present implementation.

## Frozen evidence and archive accounting

The three-case pilot was fixed before new model calls. It uses stable SHA256
ordering among 5,294 eligible, previously unprocessed, physically admissible
records with a finite saved estimate and a saved wedge below 0.01 degrees.
Preexisting physical-domain classification uses simulation truth. True
parameter values and saved parameter errors were not selection criteria.

The frozen policy recovered **2/3**, after which a separate adaptive order
repair recovered the third case. Together with the development case, this
adds four unique numerical recoveries. No general success percentage follows.

A read-only recount corrected stale replay summaries: there were already
**500**, not 499, distinct saved recoveries before this pass (391 earlier
cohort cases, 108 replay successes, and one repaired replay failure). Current
accounting among the original 18,402 failures is therefore:

- 2,643 proved physical exclusions;
- 504 saved numerical recoveries of physically admissible cases;
- 15,255 physically admissible cases without a saved successful recovery.

All 15,759 admissible cases separately have local-injectivity boxes. Those
boxes do not supply missing recoveries. The remaining 15,255 are largely
unprocessed after the campaign was stopped; they are not demonstrated failures
of the current method. Finite-noise ambiguity counts do not resolve their
original noiseless recovery criterion.

Evidence folder: [full18_target_2026_09_16](https://github.com/jbabcanec/Risley_Prism/tree/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16).
Read-only audits:
[archive counts](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/archive_target_audit.json),
[development case](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/320811.audit.json),
[frozen pilot](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/physical_weak_pilot.audit.json),
[separate order repair](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/162450.order-repair.audit.json).

## The full-18 research priority

The immediate method is physical frequency acquisition, explicit physical
ordering, and full nonlinear eighteen-parameter completion. To claim complete
resolution, connect that method to validated error and domain-coverage
arguments rather than reporting a residual threshold as parameter accuracy.

The separate [complete-inversion assessment](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_RECOVERY_TARGET.md) retains
the stronger algebraic route: exact affine elimination with all eighteen
unknowns recovered, a complete root family, and exact real/physical filtering.
Its decisive unresolved quantities are algebraic degree and singular structure
on actual archived observations. No reviewed theorem establishes a practical
universal runtime. Zero-wedge systems also require an ambiguity verdict because
their speed and phase are unobservable; that does not explain the locally
injective archived cases.

These bounded runs recover four cases. They do not establish that all archived
failures have been solved or predicted mathematically.
