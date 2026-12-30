> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_WEAK_DICTIONARY.md)

# A physical sideband initializer for a missing weak prism

September 16, 2026. This is a candidate method for full-18 recovery, implemented
in [physical_weak_dictionary.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/physical_weak_dictionary.py).
It is intended to address a wrong or missing weak-prism frequency in an existing
estimate. A result counts as a recovery only after all eighteen coordinates are
released in the original nonlinear model and the original accuracy test passes.

## Why this differs from the existing recovery routes

`gains.py` changes the wedge/index optimization coordinates, while
`residual_recovery.py` interprets prominent residual Fourier lines as candidate
fundamentals. Neither models the time-dependent downstream response to a weak
prism before searching for its frequency. That response can distribute the weak
signal among mixed harmonics: the strongest residual line need not be the weak
rotation frequency.

The new initializer matches this full physical response. It does not assume
that a weak fundamental appears among the largest Fourier peaks, and it scans
the complete signed speed interval, including magnitudes below 0.1 Hz. It keeps
the saved prism order.

## Exact first-order chart

Set one candidate weak wedge to zero while retaining its position in the optical
chain. Let `a=tan(ax)` and let `phi` be its rotation phase. Introduce Cartesian
phasor coordinates

\[
 \beta_1=a\cos\phi,\qquad \beta_2=a\sin\phi.
\]

At zero wedge the two normal components vanish. The secondary normal component
enters each axis through its square, so its first derivative vanishes there.
Let `H_x(t)` and `H_y(t)` be the final-position derivatives with respect to the
primary normal component on each axis, evaluated at this zero-wedge background.
They include every downstream prism and the actual proposed glass and geometry.

For a candidate angular frequency `omega=2*pi*N`, the linearized observation is

\[
 F-F_0=D_N\beta+O(\|\beta\|^2),
\]

where the two columns at each sample are

\[
 D_N(t)=
 \begin{pmatrix}
 H_x(t)\cos\omega t&-H_x(t)\sin\omega t\\
 H_y(t)\sin\omega t&H_y(t)\cos\omega t
 \end{pmatrix}.
\]

This is the exact derivative of the full reduced model, not a paraxial
approximation of all three prisms. Only the selected weak wedge is linearized.
If `H_x,H_y` contain the strong-prism frequencies, multiplying them by the weak
sinusoid produces the corresponding mixed sidebands automatically.

For a local formula, let `(x,z)` be the incident unit direction, `P` the position
at the flat entry, `B=sqrt(n^2-x^2)`, `C0=B-z`, and `Pe0=P+3*x/B`. At a flat
reference plane through the exit-face base, primary slope perturbation `dm`
produces

\[
 dP_*=-C_0\frac{xP_{e0}}{Bz}\,dm,\qquad
 dq=\frac{C_0}{z^3}\,dm.
\]

Therefore, if the downstream trace is `G(P_*,q;t)`, its response is

\[
 H(t)=C_0\left[-\frac{xP_{e0}}{Bz}\,\partial_P G
                 +\frac1{z^3}\,\partial_q G\right].
\]

The implementation obtains the same derivatives using complex-step evaluation
of the existing smooth model at zero wedge. A strict physical check of that
background precedes the derivatives. A refusal is not a physical exclusion.
The derivative phases 0 and 90 degrees are basis directions only; proposed
physical phases still obey the native phase prior.

## Nuisance projection and bounded search

The initializer first fits the four affine geometry/source coordinates at the
zero-wedge background. It then forms the tangent matrix of the other fourteen
physical coordinates, excluding the selected prism's speed, wedge, phase and
glass. An SVD supplies a numerical nuisance basis `Qn`. For each frequency it
solves the two-coefficient problem

\[
 \min_\beta\|(I-Q_nQ_n^T)(y-F_0-D_N\beta)\|_2^2.
\]

The allowed phasors are two opposite phase sectors inside
`||beta||<=tan(18 degrees)`. The two-dimensional quadratic is solved using its
disk minimizer and bounding rays. This is variable projection of the local
linearized coefficients. The underlying separation principle is classical;
see [Golub and Pereyra's original paper](https://doi.org/10.1137/0710036).
The physical response dictionary and this application are our derivation.

The predeclared limits are at most 1,121 signed grid frequencies and five bounded
one-dimensional frequency refinements, each with at most 24 iterations. The weak
prism is selected solely from the saved estimate: smallest absolute wedge among
those below two degrees. There is no true-parameter argument, new glass grid,
population replay, or nonlinear recovery inside this initializer.

The saved glass and other nonlinear coordinates are background proposals. They
are not calibrations: each returned candidate contains all eighteen coordinates,
and the downstream recovery must release every one of them. Candidate ranking
uses the observation-only projected score; final acceptance must use the full,
unmasked canonical record and physical checks.

## What remains unproved

The expansion has a uniform quadratic remainder only on a specified regular
neighborhood with bounded second derivatives. Those bounds have not been
computed. A wrong strong-prism background or inaccurate glass proposal can
distort the templates. The finite frequency grid and local refinements are not
a complete global search. SVD rank choices and complex-step derivatives here
are numerical proposals, not inverse certificates.

At zero wedge, frequency and phase remain unobservable. Some geometries also
make first-order glass changes indistinguishable from amplitude changes, so
this dictionary does not identify glass by itself. Higher-order information in
the unchanged full model must finish that recovery. Successful archived cases
establish those specific recoveries; they do not establish a universal method
or explain all remaining failures.

## First archived-case result

The separately capped coordinator run recovered all eighteen parameters of
archived failure **320811** after the first dictionary candidate and 58 nonlinear
function evaluations. The maximum native-coordinate error is
`7.370845156451367e-8`, below the original `0.001` requirement. Canonical MSE is
`2.3994710343113236e-25`, and physical checks retain all 1,600 samples. The saved
estimate and observations were supplied to the solver; simulation truth was
held separately for scoring. See the
[result](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/320811.result.json) and
[independent saved-evidence audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/320811.audit.json).

This is a selected development case and a full-18 numerical recovery. Its
observation was regenerated with the current model because the original cloud
observation array and exact executable revision are unavailable. It is not a
global uniqueness certificate, a population success rate, or a measured speed
comparison against the older Fourier initializer.

The code was then frozen before choosing three further cases. Their
[selection manifest](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/physical_weak_pilot_manifest.json)
uses a stable hash after filtering on a finite saved estimate, estimated minimum
wedge below 0.01 degrees, no prior recovery/probe run, and preexisting physical
admissibility. The domain-status evidence uses simulation truth; parameter
values and stored recovery errors are not selection criteria. The selected
cases are 162450, 316177 and 428374.

## Frozen pilot and separate order repair

The frozen three-case pilot recovered **two of three**, each from the first
dictionary proposal followed by all-18 completion:
[316177](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/316177.result.json)
has maximum native error `5.094591415399918e-12`, and
[428374](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/428374.result.json)
has maximum native error `1.5351453441780905e-10`. Both pass the original
`0.001` tolerance and retain all 1,600 samples in physical checks. The
[preserved failure 162450](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/162450.result.json)
finished five candidates at canonical MSE `1.978818156511527e-8` and maximum
native error `17.124174056616038`. Its first frequency proposal was
`0.1499992380539683`, close to the true weak speed `0.15`; this comparison uses
simulation truth for diagnosis, not for candidate generation.

That diagnosis identified a different physical ordering: the fitted weak prism
occupied the first slot, while the simulated weak prism occupied the last.
The separate, adaptive
[order-repair protocol](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/162450.order-repair.manifest.json)
enumerated all five nonidentity permutations of the observation-selected best
estimate in fixed lexical order. Each seed permuted the same four prism blocks
`N`, `ax`, `ay`, and `ng`, then released all eighteen parameters for completion.
The worker received only that estimate and the original pilot observation
array; it selected the lowest full-record canonical MSE among physically valid
candidates. It did not receive the true order or any true parameter value.

The [adaptive result](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/162450.order-repair.result.json)
recovers all eighteen coordinates with maximum native error
`3.968779083152185e-9`, canonical MSE `5.459981509901538e-24`, and all 1,600
physical samples retained. The
[independent saved-evidence audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/full18_target_2026_09_16/162450.order-repair.audit.json)
passed without optical or solver calls. This repairs the frozen pilot's one failure
after development using its truth-side diagnosis; it does not change the
frozen pilot result from two of three. All four archived observations discussed
here were regenerated with the current model, and the repair reused the pilot
array exactly. Original cloud observation arrays and executable provenance
remain unavailable. These are numerical full-18 recoveries against simulation
truth, not deterministic parameter-error or global-uniqueness certificates.

The successful pilot cases started at canonical MSE approximately `0.0673` and
`0.001031`. A small-residual gate such as `MSE<1e-4` would have rejected them.
Any optional integration therefore needs an explicitly bounded proposal budget;
these results do not justify such a residual gate or a population-wide policy.

### Order bookkeeping proposition

A frequency-bearing prism block is the tuple `(N_i,ax_i,ay_i,ng_i)`. Relabeling
its position in the chain is generally a different physical hypothesis, not a
symmetry of the forward map. To see the obstruction already in the position
updates, freeze their effective coefficients at one sample and write
`L_i(P)=A_i P+c_i`. Direct composition gives

\[
 (L_j\circ L_i)(P)-(L_i\circ L_j)(P)
   =(A_j-1)c_i-(A_i-1)c_j.
\]

The two maps commute only when the right-hand side vanishes. In the full prism
chain, their coefficients also depend on the incident direction, which changes
with order. The affine calculation exhibits an order-sensitive term; it does
not assert that every pair or every parameter choice is distinguishable.
The exact transfer relations are given in
[PRISM_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PRISM_ELIMINATION.md).

For three prisms, applying the same permutation to all four three-coordinate
blocks exhausts the six assignments of the current prism blocks to physical
slots. Keeping the identity estimate and trying the other five thus covers this
finite bookkeeping ambiguity without using a true order. It does not exhaust
continuous parameter basins, prove convergence of the subsequent fits, or make
prism sorting a valid equivalence when scoring native-coordinate recovery.
