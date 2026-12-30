> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/LISA_FULL_CLASSIFICATION.md)

# Full failure classification and coincident-speed recovery

## Completed pass over all 18,402 cases

Every archived unresolved case now has a saved, independently auditable record.
No input was dropped; there are 18,402 unique identities and zero runtime errors.
The pass took 527.83 seconds with four local processes and one BLAS thread each.
No cloud campaign was used.

For the reference **hard componentwise position-error allowance eta=1e-5 in
model units**, and **parameter tolerance 1e-3 in each native coordinate**:

- **2,643:** a physical-branch violation is proved at a recorded sample. These
  cases are outside the declared unmasked transmitted-ray model.
- **6,701:** two admissible parameter vectors fit the same entire observation
  within eta, with a coordinate separation exceeding twice the tolerance.
  No estimator can guarantee that accuracy for both compatible alternatives.
- **9,058:** admissible, but this search has not proved failure at that noise
  level and tolerance. Their accuracy status is unresolved.

These three counts sum to 18,402. The original campaign was noiseless. The
second count is a conditional nonzero-noise accuracy limitation, not a proof
that the original solver had to fail. Numerical recovery is recorded separately:
the same configuration can be recoverable without noise and ambiguous with noise.

All **15,759 physically admissible cases** have a verified parameter-pair witness
and a stored noise threshold at which that particular pair makes the native
accuracy target impossible. A threshold above the reference eta explains why
the case remains unresolved there. These thresholds are sufficient to exhibit
ambiguity, not optimal boundaries between possible and impossible recovery.
Their minimum, median and maximum are approximately 1.774e-9, 1.461e-5 and
0.04435 position units. No zero-noise impossibility is established by these pairs.

## Noise and tolerance change the answer

Among the 15,759 admissible cases, the stored witnesses prove native-coordinate
accuracy failure on:

- eta=1e-9: 0 cases.
- eta=1e-7: 200 cases.
- eta=1e-5: 6,701 cases.
- eta=1e-3: 15,365 cases.

Using tolerance **0.001 times each coordinate's allowed range** instead gives
0, 26, 1,498 and 2,090 respectively from the same witnesses. The directions were
proposed for the native-coordinate target; these are not separately optimized
counts for the range-normalized target. Failure to find a witness below a noise
level is not a guarantee of recoverability.

Neither target nor eta is a measured hardware specification. The native criterion
matches the historical campaign and mixes units: speeds, angles, indices and
distances each have their own 0.001 tolerance. Report that explicitly. Application
claims require calibrated position units, a justified hard error budget, and
application-specific tolerances.

## How the proof is produced

For each synthetic case, regenerate its 1,600 ordered observations at 20 Hz over
80 seconds. No samples are masked in the full classification.

1. Check physical margins with outward-rounded interval arithmetic at the known
   simulation parameters. A negative **upper** bound proves a signed physical
   condition is violated. A nonpositive lower bound by itself is inconclusive;
   it does not justify classifying hardware as invalid.
2. Consider the archived fit when its numerical residual makes it promising.
   Also propose a nearby alternative in a weak direction of the physical model.
3. Evaluate both endpoints on all 1,600 samples with interval arithmetic, verify
   both lie in the allowed parameter box, and enclose their errors against the
   actual observation. Reject any endpoint lacking certified physical margins.
4. Round the parameter half-separation downward. If it exceeds the requested
   tolerance and both data errors are <=eta, the triangle inequality proves
   that every estimate fails the tolerance for at least one compatible endpoint.

The weak-direction proposal minimizes a linearized residual with a specified
coordinate displacement. For full-column-rank J, the direction minimizing
`||J d||_2` subject to `d_j=h` is proportional to column j of `(J^T J)^-1`.
The implementation computes a stabilized proposal by SVD in scaled coordinates,
then tests its finite endpoints with the actual interval model. It uses a
10-second-prefix Jacobian to reduce proposal cost; the proof uses the full
80-second record. SVD rank, linearization accuracy, and least-squares optimality
are never presumed as certificate facts. No statistical model enters the proof.

This pass budgets at most two such proposals per admissible case, plus the
screened archived candidate. Every admissible case produced a usable pair within
that budget. Truth was used to propose witnesses and score synthetic recoveries;
it was never supplied as an initializer to the blind recovery solver. The pair
itself can be checked from the saved endpoints and observation independently of
how it was discovered.

The strongest native-coordinate proposal targeted d_W in 9,486 cases. That
reflects this search and its tolerance scaling; it is not a causal diagnosis of
the original solver failure. The initial twelve false-accept examples emphasized
glass/wedge ambiguity and do not describe the whole tail.

### Faster verification without changing the value arithmetic

`fmodel.forward_point` uses the same interval Snell trace as `forward_iv`, with
zero automatic-differentiation seeds. It omits the unused 18-column Jacobian.
Validation across all 30 standard cases on both 10- and 80-second grids found
bitwise-identical value midpoints/radii and matching margin refusals (56 passes,
4 matching refusals). Positive, uncertain and proved-negative margin logic was
also tested explicitly. `certify_pair` now uses this point evaluator.

Rigor remains conditional on the existing reduced per-axis physical model and
`ivx` A-fp/A-libm arithmetic assumptions, the stated sampling times, parameter
box and observation-error interpretation. This does not certify all rotation
phases between samples, a full 3D optical model, or a real sensor without a
justified model-error allowance.

## Better theory: equal speed magnitudes need not destroy local identifiability

**3,048** of the 18,402 failures have exactly equal speed magnitudes. The synthetic
generator clamps speeds with magnitude below 0.15 to +/-0.15, creating a point
mass and exact collisions. These are not merely generic draws lying very close
to one another.

The spectral initializer asks for three rank-extending lattice generators. Three
physical prisms can generate a lattice with only two independent generators.
That condition can defeat the initializer while nonlinear amplitudes still
distinguish the physical parameters.

For cases **29640, 55086, 128325, 313904, 73884 and 357166**, the existing
second-order interval method certifies local injectivity of the full 18-parameter
forward map in nonzero boxes around known truth despite exact speed-magnitude
collisions. The certified contraction factors range from 0.0575 to 0.3684,
all below one. These are local oracle-center theorem checks on the standard
10-second grid, not global uniqueness or successful blind recovery claims.

This supplies counterexamples to interpreting distinct speed magnitudes as a
necessary condition for **local full-model** identifiability. Distinct generators
remain a useful assumption for the earlier spectral extraction argument. They
must not be promoted to a universal hardware restriction.

### A blind initializer that uses this distinction

The optional `solve18_collision` extracts two observed generators, proposes
repeating either with either sign, tries a bounded set of amplitude splits,
and lets the nonlinear physical model resolve the candidates. Prefix fitting
and full-record verification follow the earlier windowed approach. True speeds,
wedge angles and glass indices are not supplied to it.

On the six predeclared collision cases it recovers:

- **29640:** maximum native-coordinate error 7.137e-11.
- **128325:** maximum native-coordinate error 2.570e-12.

Four remain unresolved under this budget. Fresh reruns reproduce both successes.
Both pass unmasked physical checks on all 80 seconds, and conditional local
certificates on the retained first 10 seconds at eta=1e-8 cover truth in their
local boxes. The certificates' limited grid and box are explicit.

Together with the earlier windowed tests, there are now **seven targeted
numerical rescues, five with unmasked physical validity**. There has not been
a full 18k blind solver rerun. The frozen classification file lists the five
recoveries known at its launch; `findings.json` overlays the two new collision
results without rewriting those records. Recovery and finite-noise ambiguity
overlap: cases 274881 and 29640 illustrate both.

```python
from risley_lattice.collision import solve18_collision
x18, mse, route, info = solve18_collision(pattern)  # ordered 20 Hz data
```

The existing default solver is unchanged. This is an experimental fallback,
not a replacement justified by broad regression or held-out testing.

## What to prioritize next

1. Extend the collision-aware formulation to near collisions and low-order
   frequency relations, while keeping physical prism count separate from
   lattice rank. Test on a frozen subset of the 3,048 exact-collision cases.
2. Improve witness proposals specifically for declared application tolerances
   and hard sensor uncertainty; investigate the 9,058 cases unresolved at the
   current reference settings. A larger verified noise threshold is still a
   useful per-instance restriction, not evidence at lower noise.
3. Evaluate a bounded, frozen recovery fallback on the remaining admissible
   cases with explicit timeouts. Preserve unresolved results rather than
   interpreting a solver budget as an impossibility theorem.
4. For paper recovery rates, audit physical admissibility of the successful
   campaign cases too. Filtering only the failed tail cannot establish the
   success rate restricted to physically admissible hardware.

The immediate paper contribution can distinguish the physical domain, finite-noise
accuracy obstructions, local identifiability, and algorithmic reach. These are
four different claims supported by different evidence.

## Saved evidence and reproduction

`experiments/results/lisa_2026_09_10/classification_all/` contains:

- `manifest.json`: frozen input/source hashes, sampling, noise levels and budgets.
- `cases.jsonl`: every case, physical proof status, endpoints, interval bounds,
  per-noise verdicts, source archive identity and known recovery evidence.
- `summary.json`: completed run counters and runtime.
- `audit.json`: exact accounting of all inputs, source/hash verification and
  48 additional full-AD replays (24 admissible cases and 24 proved violations).
- `findings.json`: derived counts, tolerance comparison, collision-theory results
  and the seven targeted recovery records.

The same parent result folder contains `coincident_theory.jsonl`,
`coincident_recovery.jsonl` and `coincident_validation.json`. Failed recovery
attempts remain visible. Full classification output SHA256:
`a64f0f61281d4e0fe95d2d40c63d895a2dfd83c28eebd30b7e14f71790c4bcfe`.

```text
python experiments/point_enclosure_validation.py
python experiments/ambiguity_validation.py
python experiments/classify_lisa_failures.py PATH_TO_UNRESOLVED_CASES.jsonl --output NEW_DIRECTORY --workers 4
python experiments/audit_lisa_classification.py NEW_DIRECTORY --output NEW_AUDIT.json
python experiments/coincident_speed_theory.py --output NEW_THEORY.jsonl
python experiments/coincident_speed_recovery.py --output NEW_RECOVERY.jsonl
python experiments/coincident_speed_validation.py --output NEW_VALIDATION.json
python experiments/summarize_full_classification.py
```

The classifier can resume an interrupted run with `--resume` only when its
manifest still matches. Scripts recognize the local optional `.codex-deps`
directory and pin BLAS threads. The compatible runtime used here is bundled
Python 3.12 with NumPy 2.3.5 and SciPy 1.18.1. No Lean changes or new machine-checked
Lean theorem are claimed; the certificates use the existing validated-numerics
argument.
