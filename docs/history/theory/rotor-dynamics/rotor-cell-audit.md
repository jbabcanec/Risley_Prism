> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_CELL_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of continuous rotor cell exclusion

Date: 2026-09-27. Reviewer: independent `global_identifiability` agent.

**Verdict:** the whole-cell exclusion and necessary RHS cut are mathematically
sound under their documented input contract. I found no correctness defect.
These are sufficient exclusion/necessary-cut primitives for a supplied outer
normal problem. They do not constitute exact speed projection, an optical
enclosure construction, or full18 recovery.

Audited source: `risley_lattice/rotor_cell_exclusion.py`, SHA-256
`90c14473fa84fdfdbe54072c5465fa4cb21439c984f27bfa3d48ba827bd2fac9`.
The independent control is
`experiments/rotor_cell_independent_audit_2026_09_27.py`; its machine-readable
report is
`experiments/results/universal_attack_2026_09_27/rotor_cell_independent_audit.json`.
Execution passed **926 exact checks**, with zero optical record evaluations.
The control does not import or call an optical forward model.

## Proof audit

Let the actual constraints be
\[
 n_i(h)\cdot z\le b_i(p),\qquad
 n_i(h)=\operatorname{Rot}(-k_i\omega(h))(c_i,s_i),\qquad
 \|z\|^2\le R^2,\qquad \omega(h)=2\arctan h,
\]
where the row directions and integer sample indices are fixed, the unknown
upstream parameters are shared across all RHS functions, and the supplied
row bounds satisfy \(b_i(p)\le\overline b_i\) throughout the upstream cell.
Take fixed nonnegative rational multipliers \(\lambda_i\), not all zero.
The checker correctly forms
\(c=\sum_i\lambda_i\overline b_i\).

For any reference sample index \(r\), factoring the common rotation gives
\[
 \Big\|\sum_i\lambda_i n_i(h)\Big\|
 =\|v(h)\|,\qquad
 v(h)=\sum_i\lambda_i
 \operatorname{Rot}(-(k_i-r)\omega(h))(c_i,s_i).
\]
Thus the derivative bound depends on **index differences**, not absolute
indices. On a finite interval \([a,b]\), put
\(h_0=(a+b)/2\), \(w=(b-a)/2\), and
\(d=\min_{h\in[a,b]}|h|\). Each component derivative is bounded by
\[
 D=\frac{2}{1+d^2}\sum_i\lambda_i|k_i-r|(|c_i|+|s_i|).
\]
This follows from \(\omega'(h)=2/(1+h^2)\) and the componentwise bound on a
rotated vector. Hence both components of \(v(h)-v(h_0)\) have absolute value
at most \(E=Dw\), and
\[
 \|v(h)\|^2\le
 U=(|v_x(h_0)|+E)^2+(|v_y(h_0)|+E)^2.
\]
The source computes the midpoint rotation exactly in rational arithmetic.
Choosing a supported index minimizing the weighted absolute-distance cost is
valid: a convex piecewise linear absolute-distance sum has a minimum at one
of its knots, including when all coefficients vanish. This choice improves
the bound but is not needed for soundness.

Any feasible point must satisfy
\[
 -R\sqrt U\le -R\|v(h)\|
 \le\sum_i\lambda_i n_i(h)\cdot z
 \le\sum_i\lambda_i b_i(p)\le c.
\]
Consequently \(c<0\) and \(c^2>R^2U\) exclude every speed and upstream
parameter in the supplied cell. The strict inequality is essential: equality
includes disk tangencies. The implementation uses the correct strict test.
Zero normals, zero radius, exact cancellation and zero multipliers are handled
without division by speed, amplitude or a normal determinant.

The same chain proves the necessary cut
\[
 \sum_i\lambda_i b_i(p)\ge -\gamma,
 \qquad \gamma\ge\sqrt{R^2U}.
\]
The dyadic square-root routine rounds outward exactly, including zero and
perfect squares. Its lower bound has the correct sign. Substituting proven
affine RHS functions can preserve shared-parameter cancellation that separate
RHS maxima discard. Supplied placeholder RHS values are intentionally ignored
by `supported_rhs_cut`.

## API and independent controls

- The acceptance function reconstructs the enclosure from original inputs
  and weights. Forged stored norm bounds, RHS values or success flags cannot
  turn a failed certificate into an accepted one. Invalid weights, duplicate
  indices, missing/wrong certificate kinds, floats and Boolean stand-ins are
  rejected. Invalid problem inputs may raise; they never imply exclusion.
- A fixture with two constraints rotating at sample index 199 has a feasible
  disk tangency for every speed in `[-10,10]`. Its exact norm bound is 1 and
  its component error is 0. Equality is retained; reducing the squared radius
  to `999/1000` gives strict exclusion.
- Opposite normals at the same sample index cancel exactly. The contradiction
  is accepted over `[-10,10]` for squared radii 0, 1 and `10**20`.
- Two different-index constraints are inconsistent at the midpoint but have
  an explicit feasible point at the endpoint `h=1`. The full interval remains
  unresolved, including after forged metadata. The much smaller interval
  `[-1/10000,1/10000]` is correctly excluded.
- RHS widening retains a feasible origin; removing required support destroys
  exclusion. For the synthetic shared affine RHS pair
  `b0(p)=p-1/100`, `b1(p)=-p-1/100`, the cut excludes every `p` in `[-1,1]`
  over the small speed interval, although separate RHS maxima lose the result.
- Forty-eight exact synthetic configurations check outward/minimal dyadic
  square roots, invariance under a common sample-index shift of 300 and under
  speed/normal reflection. At seven rational points per configuration, an
  independent sequential rotation implementation agrees with the public rows
  and lies inside the norm enclosure. These finite probes are implementation
  controls; the derivative argument above proves the continuous statement.
- Rectangle construction preserves both sector signs and the inverse-rotation
  convention required to pull coordinate rectangles back to the initial rotor.

## Scope and remaining obligations

1. The interval endpoints, base normal components, disk bound, sector bound
   and RHS bounds must be exact rationals. A rational **outer** disk/sector/
   RHS enclosure is sound for exclusion when its enclosure relation has been
   proved. Substituting an inward approximation to a native algebraic cap is
   not sound. This module neither proves nor silently assumes that relation.
2. The chart covers finite real `h`. A physical speed range crossing a
   half-angle pole needs separate charts/branches and explicit pole handling.
   On the native clock/prior `fs=20`, `|N|<=3.5`,
   `|omega|<=7*pi/20<pi`, so the native interval has no chart pole; enclosing
   its algebraic endpoints still requires a justified outer bound. Physical
   speed priors and sampling aliases remain the caller's responsibility.
3. All genuine upstream solutions must survive the outer normal construction.
   This includes sign/disjunction branches, zero wedges, collisions, physical
   admissibility and continuous glass. Unknown normal directions cannot be
   replaced with fixed midpoint directions unless their variation is enclosed
   separately. The current rectangle construction uses genuinely fixed axis
   directions; its uncertainty is in the RHS.
4. A midpoint dual may fail to continue across a cell even when that cell is
   infeasible. `unresolved` has no feasibility meaning. Retaining all unresolved
   cells and boundaries is necessary. Arbitrary repeated subdivision gives no
   finite termination or exact projection theorem by itself.
5. A stored RHS cut should be reconstructed from original inputs before being
   trusted after persistence or transport. The current constructor is exact,
   but there is no separate public verifier for an arbitrarily edited cut.
   This is a provenance obligation, not a defect in its construction.

The next substantive theorem needed is an **unknown-hardware enclosure and
progress theorem**: derive outward, jointly valid normal/RHS constraints from
the actual 200 observed positions over each upstream parameter cell; show
that their refinement plus these cuts either retains a compatible parameter
box or certifies exclusion with a proved stopping condition. That theorem
must retain all physical branches and quantify enclosure convergence near
degeneracies. The present primitive provides a rigorous piece of that
argument but does not supply it.
