> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/README.md)

# Machine-checked proofs (Lean 4 + mathlib)

Formal verification of the deterministic-certificate logic against the pinned
toolchain/mathlib in `lean-toolchain` / `lake-manifest.json` (Lean 4.33.0).
Generated proof inputs are not accepted certificates until their recorded
Lean check succeeds. The checked recovery theorems use no `sorry`, custom
axioms, `native_decide`, or floating-point/library arithmetic assumptions.

## September 29: uniform recovery and exact optical arithmetic

**Scope correction:** the concrete P2/P3 recovery instances below are narrow
calibration-box theorems. They do not fulfill the user's broad blind-recovery
objective. That objective starts with the full native parameter ranges,
permits explicit physical/nondegeneracy conditions, and supplies no approximate
true parameter vector. A subsequent broad mathematical P3 theorem is in
`paper/P2_THEORY_2026_09_28/R_broad_three_prism_theorem.md`, on an explicit
guarded, tilt-monotone class. That theorem has not been formalized in Lean.
The local instances below remain separate from its proof and scope.

`Risley/CertifiedRecovery.lean` proves the complete certificate-to-recovery
implication. `Valid.exact_recovery` defines a projected inverse, starts it at
the declared hardware center, and proves its finite-step accuracy for EVERY
truth in that box and EVERY componentwise bounded observation error. The
certificate contains optical expression proofs and finite rational checks;
it does not assume a derivative inequality or a successful numerical fit.

The algorithm starts at the declared center c and repeats
`x <- clip_X(x - C(F(x)-y))`. The fixed matrix C is part of the checked
instance. Certified derivatives prove `|I-C DF(x)| <= B` everywhere in X.
The componentwise error table starts at the hardware radii and checks
`e_next >= B e + rowAbsSum(C)*eta + rounding`; its last row is <=0.001.
Projection keeps every iterate in X. Thus neither convergence from a
guessed basin nor a distribution of measurement errors is assumed.

The supporting checked chain is:

- `UniformRecovery.lean`: projection, deterministic noise/rounding recurrence,
  and finite stopping tables.
- `DerivativeBridge.lean`, `SecondOrderBridge.lean`: convex-box mean-value
  arguments and the cancellation-preserving second-order matrix bound.
- `RationalEnclosure.lean`, `TrigTrace.lean`: exact rational arithmetic,
  positive reciprocals and square roots, a proved pi enclosure, and Taylor
  bounds followed by checked trigonometric angle doubling.
- `OpticalExpr.lean`, `OpticalEnclosure.lean`: symbolic first and second
  derivatives and proof-carrying enclosures, including every branch guard.
- `PrismChain.lean`: the strict mathematical prism transfer in physical order
  at exact times k/20, with 4P+6 parameters. This specifies the mathematical
  model; it does not prove the separate Python program equivalent to it.
- `OpticalRecovery.lean`: connects these actual optical expressions and
  Hessian enclosures to the matrix bound required by the inverse.
- `RationalStep.lean`: checks an actual rational projected update from
  certified optical evaluations at that iterate, including its precision
  allowance; `Run.Valid.recovery` transfers the universal error guarantee.
- `RationalBudget.lean`, `IntegerBudget.lean`: exact finite numerical error
  tables, with integer checking to avoid large rational reductions.

The two exported historical budgets, `P2WideBudget.lean` and
`P2EdgeBudget.lean`, pass kernel checks but explicitly assume the optical
step estimate. They must not be described as closed physical recovery
instances. `GeneratedOpticalTrace.lean` checks one complete optical sample;
`GeneratedOpticalHessian.lean` also checks its generated gradient and upper
triangular Hessian identities and enclosures over the whole Wide box.

The complete `P2SevenRecovery.lean` assembly has now passed Lean, including
every optical value/gradient/Hessian certificate and every rational matrix
inequality. `recovery_from_200` takes a 200-sample record, selects seven
times, and proves error <=0.001 in every native coordinate after 12 steps,
for every truth in the unchanged Wide hardware box and every coordinate
noise <=1e-8. Its only physical hypotheses are hardware membership and
that measurement bound. Its printed axioms are propext, Classical.choice
and Quot.sound. Evidence: `P2Seven_closed.json` and `P2SevenRecovery.log`
under `../experiments/results/lean_2026_09_29/`.

The complete `P2EdgeNineRecovery.lean` assembly has also passed Lean.
It uses the unchanged endpoint box, nine selected times, noise <=1e-9
and 14 steps. Checked endpoint lemmas establish that its signed wedge
intervals reach exactly +18 and -18 degrees. Evidence:
`P2EdgeNine_closed.json` and `P2EdgeNineRecovery.log`, with only the
same three standard axioms. Both regimes are hardware tolerance-box
guarantees, not coverage of the full original fourteen-dimensional prior.

Stronger noise budgets now reuse those same fully checked optical and
matrix bounds. `P2SevenOperational.lean` proves noise <=5e-8 with 14
steps; `P2EdgeNineOperational.lean` proves noise <=5e-8 with 20 steps.
Both retain target 0.001 and the unchanged hardware boxes. Their
`*_closed.json` reports and `*_instance.json` runnable inputs are in the
same evidence directory. The generic exporter derives a new finite table
and imports the original optical proof; it does not rerun the physics or
infer a noise allowance from successful trials.

`P2SevenComputed.lean` has also passed Lean. It checks every optical
evaluation and exact update in a complete rational run; its computed
answer is within 0.001 of every compatible hardware in the Wide box.
The control truth's hardware membership and measurement-noise bound
are separately proved, so `actual_accuracy` is a closed, no-hypothesis
theorem about this run. Evidence: `P2Seven_computed_closed.json`.
The run producer's JSON intentionally retains its generation-time label;
the separate checked report binds that input and all proof sources by hash.

Reproduce proof generation and compilation from the repository root:

```powershell
python experiments/build_poc2_formal_instance.py --emit
python experiments/assemble_poc2_formal_instance.py
python experiments/check_lean_generated.py P2SevenS000A0Box --memory 4096
python experiments/check_poc2_formal_batch.py --workers 2 --memory 6144
python experiments/check_lean_generated.py P2SevenNumbers
python experiments/check_poc2_formal_batch.py --numeric
python experiments/check_closed_optical_recovery.py
```

The separately checked rational execution is reproducible with:

```powershell
python experiments/rational_optical_inverse.py --self-check
python experiments/export_rational_recovery_run.py
python experiments/check_poc2_formal_batch.py --run-proof-list experiments/results/lean_2026_09_29/P2Seven_run_modules.json --workers 2
python experiments/check_lean_generated.py P2SevenComputed --memory 8192
python experiments/check_computed_optical_recovery.py
```

`build_poc2_formal_instance.py` and `assemble_poc2_formal_instance.py`
retain their historical filenames but infer P and the dimension from
the hardware vector. The dimensional refactor reproduced every P2
optical enclosure, matrix, and error-table entry exactly. A new prism
count still requires its own complete checked instance.

The three-prism `P3NativeRecovery.lean` instance has now fully passed Lean.
For every truth in its independently declared 18-coordinate hardware box
and every componentwise observation error <=1e-7, four projected steps
give error <=0.001 in every native coordinate. The final integer error
table has maximum 0.000976530449. It selects nine times from the same
200-sample k/20 record. Its only truth-dependent hypotheses are hardware
membership and the noise bound; every optical and matrix premise is proved.
`native_hardware_box` also proves that the entire box lies in the paper's
native prior. Evidence: `P3Native_closed.json` and `P3NativeRecovery.log`.

`P3NativeComputed.lean` has also passed. It checks all four rational updates,
their optical evaluations, and a noncentral control truth with noise at
the allowed boundary (reserving the reference enclosure's radius).
`computed_recovery` covers every compatible truth; the separately proved
truth/noise compatibility makes `actual_accuracy` a closed theorem.
The numerical maximum actual error is approximately 0.00055367321446.
Evidence: `P3Native_computed_closed.json`. All three-prism theorem audits
show only propext, Classical.choice and Quot.sound.

The independent hardware box and reproduction commands are in
`../experiments/POC3_FORMAL.md`. All eighteen coordinates vary, but speed
and glass-index priors are already narrower than 0.001. This is a calibration
box guarantee, not full-native-prior blind recovery or formalization of J1.
Its third phase is centered at 17 degrees. The earlier `P3Nine*` attempt centered that
phase at 19 degrees, outside the prior. It is retained only as an
out-of-prior control, and its partial verification is not a native-prior
recovery result.

The compiler runner copies sources to `C:/Users/josep/lean/risley`, limits
compiler memory, and records exit status, source hashes and source-copy
equality. Per-module operating-system locks prevent concurrent batches
from writing the same proof outputs. It never builds `.lake` in Dropbox. Generated arithmetic proofs
use `decide +kernel`; generation alone is never reported as verification.

## What is proven (Tier 1 + Tier 2)

`Risley/Certificate.lean` — the certificate logic of
`risley_lattice/certify_det.py` (first order) and
`risley_lattice/certify_det2.py` (second order, the guarantee since
2026-09-06) and the paper's Prop. (validated deterministic
certificate) + Prop. (minimax floors):

| theorem | statement |
|---|---|
| `enclosure_bound` | `x = c − A x`, `‖A‖ < 1` ⟹ `‖x‖ ≤ ‖c‖/(1−‖A‖)` |
| `perturbed_injective` | `‖G y − y‖ ≤ β‖y‖`, `β < 1` ⟹ trivial kernel (the exclusion box) |
| `mulVec_mono` | entrywise-nonnegative `E` ⟹ `E·v` monotone |
| `fixedpoint_invariant` | every downward iterate of `d ↦ ν + E d` dominates the true error — heuristic stopping can never yield a false bound |
| `midpoint_admissible` | images within `2ε` ⟹ midpoint admissible for both |
| `two_point_floor` | any estimator errs ≥ `dist a b / 2` on one of two truths sharing admissible data |
| `minimax_floor` | combined: images within `2ε` ⟹ for every estimator an admissible realization exists with error ≥ `dist a b / 2` |
| `monotone_fixedpoint_invariant` | for a componentwise-monotone (here quadratic) enclosure map `Φ`: `δ ≤ Φ δ` and `δ ≤ d` ⟹ `δ ≤ Φ d` — the invariant of the second-order certificate (`certify_det2.py`) |
| `monotone_iterate_bound` | hence `δ ≤ Φ^[k] d` for every `k`: heuristic stopping of the downward iteration cannot yield a false bound |
| `weighted_contraction_zero` | `|Δ| ≤ K|Δ|`, `K ≥ 0`, `Σ_k K_ik r_k ≤ β r_i` with `β < 1` and `r > 0` ⟹ `Δ = 0` — the exclusion box in the norm adapted to an anisotropic box (the code's `beta_r < 1` test) |

`Risley/PhaseCompensation.lean` — the model algebra previously
"validated by parity testing":

| theorem | statement |
|---|---|
| `phase_compensation` | the compensated direction (δ in speed, −360·δ·t_c deg in orientation) shifts the rotation angle by exactly `2πδ(t−t_c)` — the identity behind the closed-form speed floors |
| `cos_compensated_dev`, `sin_compensated_dev` | pointwise deviation ≤ `2π·δ·(t−t_c)` |
| `refraction_tangent` | `tan(sign(a)·arccos(b/√(a²+b²))) = a/b` for `b > 0` — the exact collapse of core's arccos round trip used by `fmodel.py` |

## Additional algebraic and optical lemmas

`Risley/ProjectiveLift.lean` adds three checked lemmas: finite observations force
positive endpoint scale; a square inequality gives the rational linear scale
bound; finite homogeneous incidence recovers Cartesian line incidence.

`Risley/OpticalMargins.lean` adds three checked lemmas: a transmitted-branch
dot-product inequality; `z^2 <= 2*n*t` for one prism; and the rational corollary
`(50/181)*z^2 <= t` when `n <=181/100`. These were checked separately with
minimal imports on September 16, with zero errors and zero `sorry`. The paper's
mapping from the physical model and its prior to the lemma hypotheses is not
yet formalized. Reports: `lean_projective_check.json` and
`lean_optical_margins_check.json` under `../experiments/results/algebraic_2026_09_16/`.

## Building

`Risley/ExactSimplification.lean` adds three local checked lemmas: the selected
exit root forces strictly positive outgoing vertical direction; multiplying a
threshold difference by a positive denominator preserves its nonnegative sign;
and every half-angle rotor denominator is positive. The September 16 check
completed with exit zero, no diagnostics and no `sorry` or `admit`, in the
external build directory. Both source copies are identical. The report is
`../experiments/results/simplification_2026_09_16/lean_exact_simplification_check.json`.
This checks the explicit algebraic hypotheses, not the complete Python compiler,
the physical-prior mapping, or inverse recovery.

`Risley/PrismElimination.lean` adds three local lemmas for the compressed
two-interface graph: `normal_contrast_identity`, `gain_difference_identity`,
and `gain_positive`. The September 16 external check completed in 10.094 seconds
with exit zero and no diagnostics or `sorry`. This does not formalize the full
graph equivalence, uniform transfer cap, or data-dependent excursion theorem.
The check record is `lean_prism_elimination_check.json` in the same evidence
directory. Paper derivation: `../paper/PRISM_ELIMINATION.md`.

`Risley/AlgebraicLift.lean` adds nine local lemmas for the new full-18 algebraic
formulation: positive half-angle denominator; rotation, initial-normal and rotor
norm identities; Snell norm factorization and unit-direction preservation;
intersection reconstruction and uniqueness under a nonzero denominator; and the
tangent-difference identity. The file was checked on September 16 with
`lake env lean Risley/AlgebraicLift.lean` in the external build directory, with
exit code zero and no `sorry`. This is a check of these local lemmas, not yet a
formal proof of the complete Python graph, its sampling contract, or recovery.
The repository and external copies are kept identical. The check record is
`../experiments/results/algebraic_2026_09_16/lean_check.json`.

The mathlib build cache is multi-GB — do **not** build inside a
Dropbox-synced directory. Copy this folder to e.g. `~/lean/risley`
(or clone the repo outside Dropbox), then:

```
elan default stable      # installs Lean via elan if needed
lake exe cache get       # fetch mathlib binaries (~2 GB)
lake build               # checks all theorems
```

The working build lives at `C:\Users\josep\lean\risley` (kept in sync
with this directory; this copy is the source of record in the repo).

## Remaining scope

- The existing binary64 battery certificates are not retroactively
  verified by the new rational optical proof path. They would each
  need their own checked enclosure evidence and model linkage.
- The full-native-prior P2 structure theorem and global selector in
  the paper are not formalized by the hardware-box recovery theorems.
- Equivalence between the strict formal optical specification and
  every instruction in the separate Python forward implementation.
- The structure theory (lattice support, amplitude law).
