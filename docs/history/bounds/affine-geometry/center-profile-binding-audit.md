> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_PROFILE_BINDING_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of profile accuracy and the optical binding interface

Date: 2026-09-27. Reviewed sources:
`risley_lattice/profile_accuracy_bridge_2026_09_27.py` and
`risley_lattice/center_affine_binding_2026_09_27.py`, with their
`CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md` and
`CENTER_AFFINE_BINDING_2026_09_27.md` notes. The optical compiler's replay
contract and `CENTER_EXTENSION_COMPILER_2026_09_27.md` were also inspected
to check the binding dependency. This audit does not repeat the independent
arithmetic primitive or exact LP backend audits.

Outcome: no remaining correctness defect found. The independent control
passes 78 checks. Its executable work uses only abstract affine rows and a
generic, nonoptical expression DAG. The actual optical enclosure-to-LP
adapter, its verifier and combined profile gate were reviewed at source
level only; none was executed, including with mock optical replay success.
No optical graph was constructed or contracted, and no optical record,
state, expression DAG or forward value was evaluated.

## Error and quantifier accounting

For a coefficient realization C and one shared four-coordinate hardware
vector z in its full box, let

```
f(C,z)=max_i (|beta_i+A_i z-y_i|-a_i)_+,
V(C)=min_z f(C,z).
```

The already audited interval LP supplies a lower bound l for every V(C)
in the coefficient box, and a single hardware vector z* satisfying
`f(C,z*)<=u` for every C. Consequently the reported `u-l` is the actual
certified bracket width, including arithmetic coefficient uncertainty and
unfinished LP optimization. It is not inferred from a solver status or
coefficient diameter alone. The capped exact-coefficient control retains
a positive gap despite having diameter zero.

The midpoint row radius is exactly
`r_beta_i+sum_j(max_Z|z_j|)*r_Aij`. The control independently maximizes one
mixed-sign row's midpoint discrepancy over every coefficient and native
hardware corner and obtains this radius. The native weights are
`(200,15,5,5)`. No rank or nonzero gain is assumed.

If a separately proved same-hardware spatial error is at most Omega in
every row, absolute value, maximum and positive part are all nonexpansive.
Thus the cell bounds are exactly `max(0,l-Omega)` and `u+Omega`, with the
same z* for the upper. The interval LP has already included its coefficient
family: an additional coefficient radius is not charged. Exclusion requires
strict lower greater than the profile threshold; equality retains the cell.
An upper at or below threshold is only an extension-formula fit, not an
existence statement.

For rowwise bounds omega_i, adding `[-omega_i,omega_i]` to beta_i is sound
even if the discrepancy depends on both q and z. For the lower, fix an
arbitrary (q,z) and choose the corresponding coefficient realization in the
expanded box; the LP lower applies to that pair. For the robust upper, fix
the returned z* and use its uniform coefficient guarantee for every q.
There is no requirement that one error realization work for all hardware
vectors simultaneously. A second spatial correction would duplicate the
error already included in the expanded intercept intervals.

The independent fixture retains the full native affine box and has two
abstract residual rows `d-100` and `d-104`, with allowances `(1,0)`.
The exact center profile is `3/2`, attained at `d=205/2`; the other three
hardware coordinates remain free. Row errors `(1/4,1/2)` give optimistic
and robust profile values `9/8` and `15/8`, respectively. The common robust
witness is `d=821/8`. These follow by balancing the two signed row bounds;
every error corner is checked independently at the common witness. Scalar
transport with Omega=1/2 instead gives `[1,2]`, so preserving unequal row
errors improves both bounds without an optical evaluation.

The finite-precision stopping argument in the author note is valid under
its stated convergence and exact simplex hypotheses. First obtain a fixed
rational coefficient box with diameter at most the requested positive
accuracy; then enlarge the solver budgets on that fixed LP until complete.
It is not a finite-time claim for an endlessly changing sequence of capped
LPs. Zero-root convergence still requires structurally nonnegative interval
operands, as explicitly stated in the arithmetic and bridge notes.

## Noise, amplitude and threshold binding

A profile threshold t means residual tolerances `a_i+t`. The checked
compatible model-output cap is therefore

```
max_i (|y_i|+a_i+t) <= R < 165063/3125.
```

This follows directly from the triangle inequality, row by row. Negative
targets must be handled by absolute value; allowances and threshold occur
once each. To apply raw minimax tolerance eta, use zero allowances and
threshold eta. To apply the positive-excess convention, place the
deterministic allowances in a_i and normally set threshold zero. Supplying
eta in both locations changes the requested tolerance and is not an
implicit noise correction.

The generic `compatibility_amplitude_premise` helper is executed only on
abstract affine problems. Checks cover signed targets, unequal allowances,
the exact cap equality, strict upper endpoint `165063/3125=52.82016`, zero
cap, rejected negative/nonfinite values and a larger later threshold that
invalidates a previously sufficient cap. In universal mode no data cap is
claimed. The helper explicitly leaves measurement/storage provenance,
coordinatewise noise validity and the original coordinate frame as caller
obligations. It performs no RMS conversion or physical existence inference.

Source review confirms that `extension_affine_problem` first invokes the
actual optical enclosure verifier with caller-owned graph, inputs, row
selection, data radius and optional precision. Only then does it form the
LP from the verified coefficients, native affine box, actual row IDs,
caller targets and allowances. The amplitude check uses that normalized
problem and the caller's threshold. The verifier reconstructs the entire
returned binding against the caller context.

The added `certify_extension_profile` wrapper repeats that source binding
and then calls the accuracy bridge with the SAME threshold and the actual
LP certificate. This prevents an internal threshold mismatch between the
data-extension premise and exclusion. Its spatial error is zero because
the verified coefficient intervals already cover the entire supplied
nonlinear input box. Its verifier reconstructs both stages with all
caller-owned arguments, including requested gap. These call-chain facts
are checked in the source syntax as well as reviewed mathematically; no
optical numerical entry point is executed by this audit.

For data mode, agreement is required only at a hypothetical compatible
physical point. The checked cap puts each selected row of that point in
the root-margin agreement subset. A strict lower LP bound then contradicts
compatibility. In universal mode the transmitted-point agreement theorem
supplies this implication directly. Source restrictions on the affine
coordinates or extra equations may be dropped by optimizing over the full
native affine box for a lower exclusion; this is an outer relaxation.
They are not thereby certified by an upper witness.

Sparse row selections retain their declared meaning. Excluding their
compatible set also excludes any full-record fit satisfying those rows;
a sparse upper witness does not fit unselected rows. No transformed outer
angle prior is silently turned into native angular membership. The combined
wrapper explicitly keeps physical existence, native angular membership and
physical upper-fit flags false.

## Source replay and controls

Generic DAG extraction freshly replays the supplied actual DAG, input
intervals, settings and named outputs before reading coefficient rows.
Caller beta/column order, targets, allowances, row IDs and affine box are
bound by reconstruction. The audit rejects changed inputs, precision,
mapping, data, native box, scope flags, derived bounds, common witness and
the underlying LP certificate. Unresolved generic arithmetic supplies no
affine problem. Direct whole-box mode charges no extra spatial modulus.

The independent control is
`experiments/center_profile_binding_independent_audit_2026_09_27.py`.
Its source-hashed report is
`experiments/results/universal_attack_2026_09_27/center_profile_binding_independent_audit.json`.
The report binds both reviewed modules, their notes, the compiler, arithmetic
and LP dependencies, this audit note and the control. Optical construction,
evaluation, replay and contractor entry points are patched to raise during
all executable checks. The optical wrapper remains callable but numerically
unexercised, so this audit establishes its reviewed composition logic, not
empirical optical interval widths, runtime, full18 recovery or an inverse
angle guarantee.
