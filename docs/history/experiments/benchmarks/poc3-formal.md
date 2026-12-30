> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/POC3_FORMAL.md)

# Three-prism deterministic recovery: declared hardware regime

Scope correction, 2026-09-29: this document proves a narrow calibration-box
result. It does not fulfill the user's objective of blind recovery over broad
parameter ranges under explicit physical conditions. The nominal centers and
tight radii below are additional prior information that the intended broad
problem does not supply. A subsequent broad mathematical theorem is now in
`../paper/P2_THEORY_2026_09_28/R_broad_three_prism_theorem.md`. It has its own
explicit guarded, monotone hardware class and does not use this local box.
That new theorem is not covered by the Lean checks recorded in this document.

Status: the complete universal recovery theorem and the concrete rational
execution have both passed Lean 4.33.0. Matching evidence is recorded in
`results/lean_2026_09_29/P3Native_closed.json` and
`results/lean_2026_09_29/P3Native_computed_closed.json`.
Both theorem audits report only `propext`, `Classical.choice` and `Quot.sound`.

Measured solve time on this Windows machine (Python 3.11.4): three exact
replays of the previously checked boundary-noise input took 2.8584, 2.8565,
and 2.9494 seconds (median 2.8584 seconds). Each replay exactly reproduced
the saved observations, trajectory, optical enclosures and step-error
records. This measures the four-step rational solver only, excluding
imports, input loading, scan acquisition, and generation/checking of a new
Lean execution certificate. It is a local benchmark on one input, not a
proved worst-case runtime. Evidence: `results/lean_2026_09_29/P3Native_runtime.json`.
The measurement record spans 199/20 = 9.95 model time units.

This extends the same proved projected-inverse algorithm to the ordered
18-coordinate model. It does not establish global recovery on the full
native prior. All eighteen coordinates vary, but the speed and glass-index
priors are already more accurate than the target 0.001.

The independent box is stored as exact rational numbers in
`results/lean_2026_09_29/hardware_p3_native.json`:

| Coordinates | Nominal values | Radius for each coordinate |
|---|---|---|
| Speeds, in physical order | 1.4, -1.7, 2.3 | 0.0000025 |
| Signed wedge angles, degrees | 16, -14, 12 | 0.005 |
| Rotation phases, degrees | 7, -11, 17 | 0.005 |
| Glass indices | 1.46, 1.57, 1.67 | 0.0001 |
| Workpiece distance | 137 | 0.05 |
| Common inter-prism gap | 7 | 0.025 |
| Beam angles, degrees | 2, -3 | 0.0025 |
| Beam positions | 1.2, -2.1 | 0.0025 |

Source distance is 6 and each prism thickness is 3. Measurements are at
exact times k/20. The protocol selects sample indices
`0,17,39,63,88,112,139,167,199` from the 200-sample record, using both axes.
No prism sorting or permutation is applied.

The checked universal theorem has componentwise observation allowance
`eta = 1/10000000` and target `epsilon = 1/1000` in each native
coordinate. It starts at the nominal hardware and takes four projected
steps. Its outward integer error table ends at maximum radius
`976530449 / 10^12 < 0.001`. Every optical enclosure and numerical matrix
inequality has passed the kernel, as have the final theorem
`P3Native.recovery_from_200` and the native-prior containment theorem
`P3Native.native_hardware_box`. Its only truth-dependent hypotheses are
membership in the declared hardware box and the observation-error bound.

The final table has the following componentwise bounds, in each parameter's
native units (angle entries are degrees):

| Coordinate group | Largest final bound in that group |
|---|---:|
| Speeds | 0.000000007220 |
| Signed wedge angles | 0.000126500857 |
| Rotation phases | 0.000015697145 |
| Glass indices | 0.000011897917 |
| Workpiece distance | 0.000976530449 |
| Common gap | 0.000619678929 |
| Beam angles | 0.000015678463 |
| Beam positions | 0.000059969026 |

The proposed matrix is selected numerically, then frozen as exact rational
data. Selection is not evidence of correctness. All acceptance conditions
use rational arithmetic, strict optical branch guards, analytic symbolic
derivatives and second-order bounds on the entire box. The proof preserves
cancellation in the preconditioned Hessian. No statistical confidence
statement is used.

The rational solver was exercised on a noncentral unknown hardware vector
with bounded noise aligned with the inverse workpiece-distance row and
placed at the allowance boundary, reserving the certified reference
enclosure's radius so that the true observation error stays within eta.
It receives observations and the independently declared box, not the true
hardware. Maximum actual parameter error in that control was approximately
`0.0005536732144553943`. The finite control is separate from the universal
theorem. Its proof input is `rational_p3_native_boundary_run.json`.

`P3NativeComputed.computed_recovery` now proves that the actual rational
output is within 0.001 of every hardware in the box compatible with these
observations. `P3NativeComputed.actual_accuracy` has no hypotheses: the
control truth's membership and noise compatibility are separately checked,
along with all four exact updates and their optical evaluation enclosures.
The run JSON retains its generation-time label; the separate closure report
binds that input and the proof sources by hash. This verifies the concrete
execution, not universal termination of the Python certificate producer.

Four numerical forward-program controls compare the formal model's exact
rational point enclosures with `reverse_problem_v2/core.py` through the
canonical 18-vector bridge. The maximum discrepancy was `1.6676e-11`.
This is not a formal proof of equivalence to the separate Python program.

Reproduce from the repository root:

```powershell
python experiments/build_poc2_formal_instance.py --emit --shared-derivatives --split 12000 --hardware experiments/results/lean_2026_09_29/hardware_p3_native.json --prefix P3Native --samples 0,17,39,63,88,112,139,167,199 --noise 1/10000000 --output experiments/results/lean_2026_09_29/p3_native_instance.json
python experiments/assemble_poc2_formal_instance.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json
python experiments/check_lean_generated.py P3NativeNumbers --memory 6144
python experiments/check_poc2_formal_batch.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --numeric --workers 2 --memory 6144
python experiments/check_poc2_formal_batch.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --workers 3 --memory 6144
python experiments/check_closed_optical_recovery.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json
python experiments/rational_optical_inverse.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --self-check --boundary-noise --output experiments/results/lean_2026_09_29/rational_p3_native_boundary_run.json
python experiments/export_rational_recovery_run.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --run experiments/results/lean_2026_09_29/rational_p3_native_boundary_run.json
python experiments/check_poc2_formal_batch.py --run-proof-list experiments/results/lean_2026_09_29/P3Native_run_modules.json --workers 2 --memory 6144
python experiments/check_lean_generated.py P3NativeComputed --memory 8192
python experiments/check_computed_optical_recovery.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --run experiments/results/lean_2026_09_29/rational_p3_native_boundary_run.json
python experiments/check_p3_optical_parity.py
```

For an observed scan, supply a CSV with `x,y` columns and 200 rows in
time order k/20, and replace the synthetic-control command with:

```powershell
python experiments/rational_optical_inverse.py --instance experiments/results/lean_2026_09_29/p3_native_instance.json --csv scan.csv --output scan_run.json
```

The declared hardware membership and observation-error bound must apply
independently to that scan. To obtain a checked computed answer, export
and compile its own run certificates using the same commands with
`--run scan_run.json`; this replaces the concrete-run proof sources for
this instance. The universal instance proof remains the same. Completing
the Python execution alone is not a Lean certificate.

Build artifacts live only in `C:/Users/josep/lean/risley`. The historical
`poc2` script names now accept any ordered 4P+6 hardware vector. The P2
enclosures and budgets were reproduced exactly after this generalization.

The earlier P3Nine attempt used a third phase center of 19 degrees, outside
the paper prior. Its pending checks were stopped and its results retained
only as an out-of-prior control. None of its recovery or parity numbers is
a result for this corrected box. The producer now rejects any box leaving
the native prior by default; the corrected theorem also includes a Lean
proof that every hardware in this entire box satisfies those prior bounds.
