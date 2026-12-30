> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_SNELL_SECANTS_INDEPENDENT_AUDIT_V23_2026_09_27.md)

# Independent audit of the finite Snell secants

The revised `FINITE_SNELL_SECANTS_V23_2026_09_27.md` is mathematically sound
within its stated scope. This review independently derives its angular,
gain and affine-position identities and the baseline-compensated material
derivative. The accompanying control uses free polynomial identities and
different unrelated affine maps and error vectors. It never evaluates an
optical state, physical rotor, record, observation, derivative box or optical
program, and does not rerun the author experiment.

The review uses the final author version with the closed condition
`|q| <= 1/sqrt(2)`. The initially strict spelling was corrected before this
audit was bound. All rounded inequalities have sufficient strict reserve;
no claimed constant changes at a critical half-margin endpoint.

## What was independently checked

**Finite angular identities.** The proof follows from symmetric endpoint
products and differences of squared roots. For example, before imposing
the common root equations, the exact defect in the first angular identity is

\[
\Delta q-Q_a\Delta a-Q_s\Delta s
 =\frac{\bar s}{2\bar B}\Delta(B^2+a^2)
  +\frac{\bar a}{2\bar c}\Delta(c^2+s^2).
\]

Both terms vanish on the declared endpoints: the glass index is shared and
the face vectors have unit length. This also demonstrates why the formula
must not be applied to rows from different hardware candidates while
dropping their material variation. An analogous direct calculation gives

\[
\Delta b-\frac{v_*}{\bar R}\Delta q
          +\frac{v_*}{\bar c}\Delta s
 =\frac{\bar q}{2\bar c}\Delta(c^2+s^2)
  -\frac{\bar s}{2\bar R}\Delta(R^2+q^2).
\]

The stated U and V follow by substitution. No denominator is an increment,
a wedge amplitude, speed separation or source position. Zero increments and
coincident rows therefore survive.

**Endpoint bounds.** Writing \(e\) for the mean-product correction gives

\[
|e|<\frac{1042067}{4800000}<\frac{11}{50},\quad
T_*-\bar R>\frac3{10}-|e|>\frac2{25}.
\]

The lower bound on \(v_*\) is larger than 49/100. Each pair of averaged
unit vectors lies in the unit disk, and Cauchy--Schwarz gives \(v_*\le1\).
Using the actual correction reserve independently recovers the advertised
strict intervals \(29/100<U<5/3\) and \(3/80<V<9/5\). These use only
the two half-qualified endpoints. A straight segment or any intermediate
transmitted state is not assumed. Positivity belongs to the angular
secant; it does not imply positive position coefficients.

**Gain signs and means.** Set \(D=vT\) and \(N=q(b-a)\). Since
\(1-M=N/D\), the exact symmetric quotient rule is

\[
\bar D\,\Delta M=(1-\bar M)\Delta D-\Delta N.
\]

The root differences make both terms multiplying \(\Delta q\) and
\(\Delta b\) negative after the positive \(\bar q\Delta a\) term is
separated. This gives exactly the author's gamma, ma and ms expressions.
Crucially \(\bar D=\overline{vT}\), not \(\bar v\bar T\). The control
checks both a free identity and a distinct generic nonzero-product trap.

**Full position and affine columns.** Applying the product rule to
\(M(P+3a/B)+\ell b/v\) verifies the local triangular recurrence. Independent
matrix multiplication verifies its three-stage adjoint. The same repeated
gap and terminal distance are used on both rows. In the affine-column mean
update, the term \(\Delta M\,\Delta(x+h e_0)/4\) is indispensable. Different
generic three-stage maps, including reversed endpoints, zero increments,
signed coefficients and both source-column choices, confirm the complete
mean and difference formulas. One common four-coordinate vector is used
when evaluating these abstract affine maps; no optical inputs are assigned.

**Original error budgets.** The signed incidence sum is formed on original
rows before an error norm is charged. A distinct cycle has exactly zero
combined error. A separate two-axis generic example attains the sum of
the two original RMS supports. It would be incorrect to give each edge an
independent copy of the record's error allowance.

## The material derivative along the baseline fiber

This part was rederived from the local transfer at the formal flat face,
rather than only differentiating the stated final formula. Let
\(\delta=B-v\), with \(a^2+v^2=1\). Exact rotation and quotient algebra give

\[
b_s=\delta,\qquad (b/v)_s=\delta/v^3,\qquad
M_s=-a\delta/(vB).
\]

Adding the later flat plate derivatives produces the author's formula for
J. In the original source coordinate, the contact includes \(3a/B\).
Keeping the common baseline fixed gives \(dp/dB=3a/B^2\), exactly
cancelling this contact derivative. Hence

\[
\left(\partial_B+\frac{3a}{B^2}\partial_p\right)J
 =A_j-\frac{aQ_j}{B^2},
\qquad
\partial_{n_j}J=\frac{n_j}{B_j}
     \left(A_j-\frac{aQ_j}{B_j^2}\right).
\]

Similarly \(dp/dg=-2a/v\) on this fiber, giving
\(\partial_g Q_j=-(3-j)a/v\) and the positive gap derivative for stages
1 and 2, zero for stage 3. These derivatives keep the other material and
beam coordinates fixed. Simultaneous changes of those coordinates may
still compensate a measured feature; no full Jacobian-rank claim follows.

The contact bound includes the signed source magnitude 5 and every possible
upstream flat plate:

\[
|Q_j|\le5+36(15/32)+9(7/16)(5/6)=805/32.
\]

Together with \(A_j\ge d\), \(d\ge50\), \(B_j>6/5\) and
\(n_j/B_j\ge1\), this yields

\[
\partial_{n_j}J>
\left(1-\frac7{16}\frac{161}{320}\frac{25}{36}\right)d
=\frac{156145}{184320}d>\frac45d.
\]

The lower estimate is valid at native points and along their local
baseline-preserving paths only while the compensated source stays native.
The proof neither supplies a frozen-slice measurement nor turns this formal
derivative into an observed finite-record slope.

## Scope verdict

The new secants retain actual shared glass, beam and geometry information
discarded by independent universal gains. They are identities of the
existing original model, so they do not shrink its exact feasible set by
themselves. Their value would come from a correlated, source-authenticated
enclosure. That compiler and useful optical exclusion remain unproved here.
The author clearly retains both original endpoint obligations, unknown
hardware, rank/zero branches, the original noise budget, and the distinction
between formal hardware discrimination and finite-record identification.
No remaining correctness issue was found.
