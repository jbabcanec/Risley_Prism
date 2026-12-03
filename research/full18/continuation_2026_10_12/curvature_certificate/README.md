# PASS: projected correction on the unchanged full18 box

October 12, 2026. The projected corrector now has a passing computer-assisted
certificate on the original prescribed native **plus/minus 0.001 box in all
18 coordinates**, at the unchanged hard observation allowance **1e-8 per
screen coordinate**. The witness, 200 ideal sample times, and physical prior
are unchanged. No subdivision or smaller box is used.

This is a local result for the coupled full-vector Snell model. The complete
analytical inverse already exists; practical complete global recovery remains
unfinished. This certificate does not find its supplied box from unknown data.

## Verified numerical result

The frozen map is `Phi_h(x)=x+C[F(theta0)+h-F(theta0+x/1000)]`, on the
original normalized cube `[-1,1]^18`, uniformly for `|h|_infinity <= 1e-8`.
The exact witness and proof are in [PROOF.md](PROOF.md).

| Test | Verified bound | Required |
| --- | ---: | ---: |
| Largest self-map coordinate bound | 0.8315742616160843 | at most 1 |
| Weighted contraction factor | 0.15627975285746568 | less than 1 |
| Largest center-defect row sum | 5.355230996855667e-8 | explicitly charged |
| Largest native-coordinate uncertainty | 0.0001326805610370964 | less than 0.001 |
| Smallest scaled exit discriminant | greater than 0.7625 | positive |

The self-map's limiting coordinate is `a1`; the uncertainty's limiting
coordinate is screen distance `d`. Positive weights prove contraction on
the **same original cube**. They do not rescale or shrink its physical domain.
The self-map inequality is checked separately in the original cube.

The saved [passed_certificate.json](passed_certificate.json) contains all
18 row bounds, the complete derivative majorant, exact dyadic norm weights,
componentwise uncertainty bounds, and hashes of every certificate input.
The largest native bound above is a deterministic worst-case bound over the
entire permitted input-error cube, not a statistical confidence interval.

## What made it pass

1. Design the observation projection for both noise and nonlinear curvature.
   A generic pseudoinverse and a center-only optimization were insufficient.
   The final 18-by-400 matrix is frozen in
   [projection_fixed_box.npz](projection_fixed_box.npz), with row provenance
   in [projection_assembly.json](projection_assembly.json).
2. Preserve signed cancellation across samples before taking absolute values.
   Retain the exact interval center derivatives through order four. Bound
   the fifth-derivative remainder over the entire original box with nested
   radial interval jets. Integrating these Hessian bounds gives the map and
   derivative different, sharper remainder factors: `1/20` and `1/4`.
3. Use a weighted norm for contraction while checking the original cube's
   self-map directly. All arithmetic errors and the nonzero center inverse
   defect are included.

For the limiting `a1` self-map row, conservative rounded-up contributions are:

| Contribution | Upper bound |
| --- | ---: |
| Hard input error | 0.071312317 |
| Center inverse defect | 0.000000054 |
| Quadratic Taylor term | 0.432229826 |
| Cubic Taylor term | 0.099404777 |
| Quartic Taylor term | 0.054798315 |
| Full-box fifth-order tail | 0.173828983 |

Finite-difference derivatives and sampled probes were used only to design
candidate matrices. Neither supplies a proof bound. The final verifier uses
outward interval derivatives and the fixed dyadic matrix.

## What is established

For every allowed h, the projected map has a unique fixed point in the
original box and converges to it from every point of that box in exact
arithmetic. Every full-data solution in the box equals the corresponding
projected fixed point. Every system in this box whose full record lies
within 1e-8 of the nominal record obeys the saved native uncertainty bounds.

A projected fixed point need not satisfy all 400 observation equations.
An arbitrary perturbed record can be incompatible. Full compatibility,
discovery of the box, and exclusion of all exterior branches remain separate
obligations. Input slabs centered on a different reported record must include
that record's offset explicitly; see the proof's uncertainty section.

This is a validated-numerics proof under the stated IEEE-754 and mpmath
interval arithmetic contract, not a new Lean formalization.

## Replay

Run from the repository root. NumPy and mpmath are needed for the cached
verifier; source recompilation also uses SymPy. SciPy is used only for
proposal design. Versions from this run are in [environment.json](environment.json).

```powershell
# Independent exact rational replay of the saved final inequalities and hashes.
python research/full18/continuation_2026_10_12/curvature_certificate/replay_inequalities.py

# Recompute the certificate from the saved interval derivative arrays.
python research/full18/continuation_2026_10_12/curvature_certificate/taylor_certificate.py --projection research/full18/continuation_2026_10_12/curvature_certificate/projection_fixed_box.npz --key C --radial-order 3 --output research/full18/continuation_2026_10_12/curvature_certificate/passed_certificate.json
```

Both pass. Independent audit also passed 72 value/derivative containment
checks using a separate high-precision unit-ray formulation, symbolic third
and fourth differentiation rules, and 129,600-entry third and fourth radial
slice comparisons. See [ARITHMETIC_AUDIT.md](ARITHMETIC_AUDIT.md).
The rational replay verifies final inequalities; the optical enclosures
remain a separate part of the computer-assisted proof.

To rebuild derivative caches, run the following, then recompute the
certificate so that its hashes refer to the rebuilt caches:

```powershell
python research/full18/continuation_2026_10_12/curvature_certificate/interval_optics.py
python research/full18/continuation_2026_10_12/curvature_certificate/interval_third.py
python research/full18/continuation_2026_10_12/curvature_certificate/interval_fourth.py
python research/full18/continuation_2026_10_12/curvature_certificate/interval_radial.py --order 3 --output research/full18/continuation_2026_10_12/curvature_certificate/radial3_optics_enclosures.npz
```

The fourth-derivative compilation took 767.47 seconds in this run; checking
the certificate from cached arrays took about five seconds. These are timings
for one prescribed-box proof, not a global recovery benchmark. Once the
projection is fixed, each correction step only needs a forward evaluation
and a fixed matrix-vector product; no repeated algebraic inverse solve is
required. A finite-precision correction implementation would need its own
roundoff allowance.

The earlier failed bounds and proposal diagnostics are retained as research
history. Only `passed_certificate.json` is the final passing result.
All 964 imported scientific files retain their original hashes, as recorded
in [source_preservation_check.json](source_preservation_check.json).
