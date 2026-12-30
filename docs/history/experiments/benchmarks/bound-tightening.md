> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/BOUND_TIGHTENING.md)

# Deterministic lattice bound tightening, 2026-09-07

The frequency-lattice method remains in this checkout. Static etch recovery is
preserved on `research/etch-recovery`, commit `66200d1`, with a separate checkout
at `../Wedge-etch-recovery`. This work changes the certificate and accuracy
reporting, not the default lattice solver or its canonical forward physics.

## Choose the inverse for the noise model

For the box-scaled Jacobian J and componentwise data uncertainty
`|error_i| <= eta`, the linear noise term in parameter j is
`eta * sum_i |C[j,i]|`. A pseudoinverse minimizes the row's L2 norm. The new
proposal instead solves, separately for each parameter,

    minimize ||c||_1 subject to c J = e_j^T.

This removes avoidable worst-case noise amplification. The L1 row sum is
intrinsic for a fixed C; the choice of pseudoinverse was not intrinsic.
`risley_lattice/minimax.py` uses a QR-conditioned linear program through
[SciPy HiGHS](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html).
Its floating solution is only a proposal: the certificate encloses `C J - I`
and the second-order terms for the actual returned C. LP feasibility tolerances
and optimality status are never substituted for an interval inequality.

The existing second-order argument permits any C. All physical branch checks,
outward rounding, and the box-weighted contraction tests remain in force.
The pseudoinverse remains the default; the improvement is explicitly selectable.

## Measured comparison

The paired experiment holds fixed the stored standard-solver estimates from
the seed-2026 battery: 26 solved cases out of 30, 200 samples over 10 seconds.
These are noiseless synthetic observations tested with several assumed hard
noise bounds, not a fresh noisy-recovery campaign. The solver's deglitch mask
is applied: case 30 retains 196 samples; the other 25 retain 200.

At `eta = 1e-7`, both certificate choices close on all 26 cases and all bounds
cover the known truth within their certified boxes. Across the 468 parameter
comparisons, old bound / new bound is:

- Minimum: 1.351; median: 1.723; maximum: 2.690.
- No parameter-bound regressions in this comparison.
- At the historical numerical data floors, the median improvement is 1.688.

At the unchanged historical noise ceilings, fresh minimax certificates close
on all 26 cases. Fresh unseeded pseudoinverse searches close on 17; on those
shared cases the median tightening is 2.196. This is search sensitivity near
the old ceilings, not invalidation of the earlier warm-seeded certificates.
It does not measure a new maximum noise reach. A failed box search is not a
proof that another box or preconditioner cannot certify the instance.

An initial run omitted the mask for case 30 and was refused by a physical
margin check. The corrected case was rerun and merged into the comparison.
There was no change to the other 25 cases' masks or results.

## How close are the bounds to unavoidable ambiguity?

The LP dual proposes one direction for each physical parameter. For cases
1, 20, and 22, `coordinate_witnesses` constructs two endpoints in the model
box, evaluates both with interval arithmetic, and verifies that BOTH fit the
same actual observation within `eta = 1e-7`. It also bounds their data
separation by `2 eta`. All 54 pairs lie inside the corresponding certificate
boxes. Half the parameter separation is a deterministic lower bound on the
worst error any estimate can avoid over those compatible alternatives.

The certified upper bound divided by this constructive lower bound is:

- Case 1: median 1.0083, maximum 1.0088; all 18 coordinates within 0.9%.
- Case 20: median 1.0337, maximum 1.1154.
- Case 22: median 1.0174, maximum 1.0342.

These are three measured cases, not a universal tightness theorem. Eight
bisection steps are used to find each witness; search failure would establish
no impossibility. When `pattern` is omitted, the API only proves ambiguity
for some common admissible observation, not for the supplied dataset.

## Accuracy labels corrected

`hardware_verdict` previously returned SOLVED when the certificate closed,
even if its parameter bounds exceeded the requested tolerance. SOLVED now
requires every certified scaled bound to meet `tol`. A certificate that
misses the tolerance is unresolved (the API retains the legacy INCREASE_T
label), without inventing an observation time that would guarantee success.

Reclassifying the saved pseudoinverse sheets at tolerance `1e-3` of each
parameter's box range gives 16 SOLVED cases at `eta = 1e-5`, previously
mislabelled 24, and 2 at `eta = 1e-4`, previously mislabelled 15. The larger
numbers counted certificate availability. The exposition and slides now
make this distinction. The saved raw historical results remain unchanged;
`hardware_accuracy_audit.json` records the correction.

Fresh minimax affine sheets independently confirm all 26 historical ceilings.
At that same scaled tolerance, the new sheets certify 26 cases at `1e-7`,
17 at `1e-5`, and 2 at `1e-4`. Thus case 3 newly meets the `1e-5` accuracy
target. These sheets are valid uniformly below their fixed ceilings and can
be looser than a certificate recomputed at the particular noise level.
Values above a sheet's confirmed ceiling have no bound interpretation.

## Use and reproduction

```python
from risley_lattice.certify_det2 import certify_det2
from risley_lattice.hardware import formula_sheet2_at
from risley_lattice.spectral import deglitch_mask

mask = deglitch_mask(pattern)
cert = certify_det2(estimate, pattern, eta=1e-7, smask=mask,
                    preconditioner="minimax")
sheet = formula_sheet2_at(estimate, pattern, eta=1e-5, smask=mask,
                          preconditioner="minimax")
```

`eta` must be a defensible bound on each retained observation component, in
the forward model's position units. The certificate applies to compatible
parameters in its stated local box. It does not establish that an unknown
real system lies in that box.

Run from the repository root with NumPy and SciPy available; the scripts pin
BLAS threads and recognize the ignored local `.codex-deps` directory:

```text
python -m experiments.minimax_validation
python experiments/minimax_bounds.py
python experiments/minimax_bounds.py --witness 1 --output minimax_witness_case1.json
python experiments/minimax_bounds.py --witness 20 --output minimax_witness_case20.json
python experiments/minimax_bounds.py --witness 22 --output minimax_witness_case22.json
python experiments/minimax_bounds.py --sheets --output minimax_accuracy_sheets.json
python experiments/minimax_bounds.py --summarize
```

Results are in `experiments/results/minimax_*.json`. `minimax_summary.json`
is reproducibly derived from the detailed runs. Validation covers an analytic
LP example, tolerance-dependent verdicts, and invalid noise inputs. The full
comparison and witness experiments supply the physical interval checks.

## Remaining limits

The new comparison does not change the standard solver's 26/30 recovery
count. Separate earlier separable/hybrid results are recorded in DIARY.md.
It does not remeasure the best certifiable noise ceilings, prove globally
optimal preconditioners, or exclude every disconnected solution outside
the local boxes. The arithmetic guarantees retain the explicit A-fp,
A-libm, and A-blas assumptions in `ivx.py`; no statistical heuristic enters
the guarantee. Lean source was unchanged; this is not a new formal
verification of the Python executable.

The next bound experiments are a paired search for higher confirmed noise
ceilings, wider certified exclusion regions, and coordinate ambiguity pairs
across the remaining solved cases. These remain distinct from solving the
unordered etch inverse problem on its separate branch.
