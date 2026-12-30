> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md)

# Verified center coefficients, LP accuracy, and local cell bounds

Date: 2026-09-27. Implementation:
`risley_lattice/profile_accuracy_bridge_2026_09_27.py`.
This note closes the error-accounting interface between a sound coefficient
enclosure and the existing exact affine-fiber backend. It evaluates no optical
record, state, forward map, clipped extension, or optical graph.

## 1. Existing results and the interface being added

September 17 already supplies affine profiling, fourteen-coordinate
subdivision and finite-gap residual gates. The older
`profile_affine_arithmetic.py`, `profile_affine_remainder.py`, and
`profile_affine_compatibility.py` treat a different localized physical
five-coordinate correction, with separately supplied Taylor and arithmetic
remainders and fixed outer hardware/rotors. Their error-budget principle is
not new here. The September 27 physical/data-margin profile notes already
give same-hardware spatial moduli for the full fourteen nonlinear coordinates
and all four affine unknowns. The exact interval-fiber backend and coefficient
policy addendum already establish the weighted coefficient diameter bounds.

The new executable interface replays actual interval LP certificates, binds
generic arithmetic outputs to caller-owned affine rows, and distinguishes
three different uses of coefficient enclosures. It also supplies a rowwise
spatial transport wrapper. No old source, note, report or manifest is changed.

The native affine box remains

```
Z=[50,200] x [2,15] x [-5,5] x [-5,5],
z=(d_W,gap,source_x,source_y).
```

All fourteen nonlinear coordinates remain free. The generic module accepts
other four-coordinate boxes for algebraic controls; the optical compiler is
responsible for binding the full native box, full row set, prior, and exact
extension. A generic verified arithmetic DAG is not automatically optical.

For exact deterministic row allowances a_i>=0, define

```
f(C,z)=max_i (|beta_i+A_i*z-y_i|-a_i)_+,
V(C)=min_(z in Z) f(C,z).
```

A profile threshold t>=0 means the actual row tolerances are a_i+t. To use
raw minimax residual and tolerance eta, set a_i=0,t=eta. To use the
positive-excess profile, set a_i to the deterministic row tolerances and
t=0. Applying the same eta in both places widens the tolerance; the wrapper
therefore returns the effective row tolerances explicitly.

## 2. Exact coefficient error and the arithmetic stopping quantity

For a rational coefficient box B, set M_j=max_Z |z_j| and let r_beta_i and
r_Aij be coefficient interval radii. The exact midpoint row estimate is

```
e_i = r_beta_i + sum_j M_j*r_Aij,
e = max_i e_i,                  D=2e.                  (1)
```

For every C in B and z in Z, the absolute row difference from the midpoint
affine model is at most e_i. These are sound uniform bounds even when the
enclosure has dropped physical coefficient correlations. In the native box
M=(200,15,5,5). No division by gain or rank premise is used.

The existing exact interval LP has optimistic and robust optima

```
L(B)=min_C V(C),
R(B)=min_z max_C f(C,z),
0<=R(B)-L(B)<=D.                                      (2)
```

The diameter proof is in the coefficient-policy addendum: use the same
hardware from an optimistic minimizing pair and the uniform coefficient
difference bound. Equation (2) is not a bound on an unfinished solver's
reported gap.

After independently replaying the actual interval LP, suppose its bounds
are l<=V(C)<=u for every C in B, and its one returned z_star has
f(C,z_star)<=u for every C in B. Define

```
g=u-l.                                                (3)
```

The check `g<=epsilon` is an exact rational accuracy stopping test. It
includes coefficient uncertainty and all remaining LP optimization error.
No estimated condition number, stopping status, expected noise, or D alone
replaces this test. A completed pair of exact LP optimizations gives g<=D;
verified optimistic/robust optimization errors delta_L,delta_U instead give
g<=D+delta_L+delta_U. If those errors are not certified, only the actual
gap (3) may be used. The wrapper does not infer completion from metadata.

For a fixed center, suppose an evaluator returns sound B_p containing its
one exact coefficient matrix, and D(B_p) tends to zero as precision grows.
For any epsilon>0, a finite construction is:

1. Refine arithmetic until the checked rational diameter is at most epsilon.
2. Freeze that coefficient problem and increase LP resource limits until
   its actual verified gap is at most epsilon.

The first step terminates under the stated evaluator convergence property.
At the frozen rational problem, exact Bland simplex terminates after finitely
many pivots with finite rational entries. Therefore increasing pivot and
bit caps eventually permits a complete solve; (2) then proves the stopping
test. This is an existence/termination argument, not an implemented outer
refinement loop or a useful runtime bound. The inner problem should remain
fixed while its resource limits increase: endlessly changing it gives no
such direct finite argument. The same test can stop earlier whenever the
actual certificate is already sufficiently sharp.

A fixed finite expression DAG with continuous arithmetic operations,
structurally nonnegative interval operands at any zero square roots and
denominators bounded away from zero has the
needed point-enclosure convergence when each primitive is outward rounded
with error tending to zero. Square root at zero costs a square-root rate
but does not prevent convergence; max/min are continuous. Explicit `max(0,.)`
or a square primitive can guarantee the needed nonnegative interval operand.
Exact nonnegativity alone is insufficient: the bare expression
`sqrt(sqrt(2)-sqrt(2))` has value zero but a negative interval lower radicand
at every finite precision, so this evaluator correctly remains unresolved.
The root compiler
and arithmetic verifier must discharge the actual domain and primitive
obligations. This note does not infer those hypotheses from a filename.

## 3. Center interval coefficients: charge spatial error once

Let F_ext(q,z) be the chosen affine-in-z extension and c a permitted center.
Suppose B_c soundly encloses its coefficients. Assume the independently
proved same-hardware spatial estimate

```
max_i |F_ext,i(q,z)-F_ext,i(c,z)| <= Omega
for every q in Q and every z in Z.                    (4)
```

Since the interval LP already includes all of B_c, its actual l,u,z_star
give, for every q in Q,

```
max(0,l-Omega) <= V_ext(q) <= u+Omega,
f_ext(q,z_star) <= u+Omega.                           (5)
```

There is no additional coefficient e or alpha in (5). Subtracting e again
would be unnecessary double accounting. The earlier profile-note formula
`L-alpha-Omega` instead concerns an LP on a single rational surrogate;
there alpha was not included inside that LP. Both conventions are sound
when used consistently.

The exclusion gate is strict: `l-Omega>t`. Equality preserves the cell.
The upper gate `u+Omega<=t` supplies the same affine witness for the
extension formula throughout Q. It does not prove that any native physical
q exists in Q. For the data-margin extension, a physical candidate must
also lie in the certified agreement subset, or be checked on the original
physical model. The entire compatible full18 set is retained because that
set is contained in the agreement subset; no arbitrary infeasible center
is called physical.

Using the actual gap g sharpens the stopping algebra:

* If V_ext(c)>=t+gamma and g+Omega<gamma, the cell is excluded by (5).
* If Q contains a compatible point, the returned witness has center residual
  at most t+Omega+g; at another point of Q it is at most t+2Omega+g.

These follow from V_ext(c)<=u and l<=V_ext(c). They restate the prior
finite-gap mechanism with coefficient uncertainty already absorbed into g.
A positive gamma, physical membership, strict feasible neighborhoods and
global confinement are not supplied by this accounting.

## 4. Direct whole-cell coefficient bounds and rowwise transport

If the actual generic DAG is evaluated on the input box Q and gives a
coefficient box B_Q valid for every q in Q, feed B_Q directly to the
interval LP. Its checked l_Q,u_Q and common witness already obey

```
l_Q <= V_ext(q) <= u_Q,
f_ext(q,z_Q) <= u_Q             for every q in Q.      (6)
```

Use spatial_error=0. Adding the global Holder/Lipschitz modulus again is
unnecessary. This direct local bound is computable from a source-verified
coefficient enclosure and can be much sharper than a prior-wide constant.
It need not always be sharper: natural interval dependency may be severe.
Increasing precision alone does not shrink genuine cell variation; nonlinear
subdivision or a stronger correlated enclosure may still be required.

For a fixed finite continuous DAG with globally safe denominators and the
same structural nonnegative-root condition, shrinking
input boxes and vanishing rounding error make the coefficient widths tend
to zero, including at clipped critical roots. Together with exact LP
completion, this gives local profile brackets of vanishing width without
using the huge explicit global modulus as a computational error estimate.
The modulus remains an independent fallback/progress theorem. No optical
cell enclosure is executed here, and this statement creates no positive
physical residual gap or boundary classification algorithm.

A separate intermediate option uses proved rowwise spatial bounds

```
|F_ext,i(q,z)-F_ext,i(c,z)| <= omega_i for all q,z.
```

Expand only beta_i in the center coefficient problem by [-omega_i,omega_i]
and solve that transported interval problem. The errors can depend on q
and z; there need not be one common coefficient realization valid for every
z. The lower certificate holds for every coefficient realization and every
z, so applies to the realization chosen for each (q,z). The robust upper
holds at its fixed returned z, where it covers that realization for every q.
Thus the resulting bounds and witness are valid directly, with no second
Omega or alpha correction. The wrapper records the rowwise error bounds
as caller hypotheses until tied to an actual source/domain proof.

This can strictly improve scalar transport. In an abstract three-row model
on the full native Z, take residuals `d-125`, `d-127`, and `0`. The exact
center profile is 1, attained at d=126, with gap and both sources free.
Let rowwise spatial errors be (0,0,1). Scalar transport subtracts Omega=1
and leaves exclusion lower zero. The transported LP still has exact lower
1 from the first two unchanged rows, and its common upper is 1. At any
threshold less than 1 it excludes the whole declared transported family.
No values in this fixture are assigned to an optical equation.

If both (5) and (6) certify the same source cell and row context, their lower
bounds can be maximized and their upper bounds minimized. For the selected
upper, retain its corresponding complete hardware witness. Source domains,
target rows, allowances and native boxes must agree; an upper witness from
one problem must not be relabeled as the witness from another. This
intersection is a theorem, not a new unchecked merging API.

## 5. Source and replay contract

`problem_from_evaluation` takes the actual generic DAG, actual input map,
evaluation certificate, caller-owned ordered beta/column output names,
targets, allowances, affine box and row IDs. It calls
`center_expression_arithmetic_2026_09_27.verify_evaluation` against that
actual DAG and input map, refuses unresolved arithmetic, and constructs
the actual interval problem. Replay reconstructs the same rows and rejects
a foreign DAG, input map, output mapping, targets or box. Optional expected
bits bind the arithmetic precision as well. The extraction includes the
original arithmetic certificate and explicitly makes no optical-source or
physical-existence claim.

`certify_profile_accuracy` freshly verifies the actual interval LP and
computes (1), (3) and (5) with exact rationals. Its replay takes the original
problem, certificate, spatial error, threshold and requested gap from the
caller. `transport_affine_rows` and `certify_transported_profile` reconstruct
the actual expanded rows and charge no second spatial error. Failed replay
never becomes exclusion. All target/row interpretation, source inclusion,
spatial hypotheses and physical agreement remain visible obligations.

The separate optical extension compiler must reconstruct its intended DAG,
bind all fourteen nonlinear inputs and all four unchanged native affine
coordinates, and identify the exact mathematical extension. The generic
arithmetic adapter cannot prove that by merely hashing an arbitrary DAG.
Likewise deterministic measurement tolerance, representation error in the
stored observations, final native parameter conversion and original physical
verification must not be silently mixed into coefficient rounding.

The control `experiments/profile_accuracy_bridge_control_2026_09_27.py`
uses only abstract affine rows and generic nonoptical arithmetic DAGs.
It checks exact gap accounting, capped unresolved cases, no duplicate
coefficient/noise charge, strict threshold boundaries, rowwise improvement,
and rejected certificate/source/mapping corruptions. This is a callable
arithmetic-to-LP interface, not a completed optical inverse or a new inverse
angle guarantee.
