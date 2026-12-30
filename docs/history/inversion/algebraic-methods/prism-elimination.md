> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PRISM_ELIMINATION.md)

# Exact prism elimination and shared optical identities

September 16, 2026. This note derives a smaller graph for the declared reduced
per-axis model. All eighteen physical parameters remain unknown. The identities
are exact on the same sampled rotor model and preserve prism order. They do not
establish an efficient inverse algorithm or uniqueness.

The relevant implementation helpers are
[prism_identities.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/prism_identities.py). The independently
implemented full reduced graph is
[reduced_transfer_graph.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/reduced_transfer_graph.py).
The affine composition and its bounds are developed further in
[RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md).

## 1. Notation and prior consequences

Fix one ordered prism, one sample, and one axis. Let `(x,z)` be its incoming
unit air direction and `(u,t)` its outgoing unit air direction, with `z,t>0`.
Let `n` be the glass index. Write the effective exit-face normal using

\[
 V=U,\quad Q=\sqrt{1+W^2}\quad\text{on the x axis},
 \qquad V=W,\quad Q=\sqrt{1+U^2}\quad\text{on the y axis}.
\]

The rotor identity gives

\[
 R^2=Q^2+V^2=1+a^2,\qquad
 (s,c)=(V/R,Q/R),\qquad m=V/Q.
\]

The rational outer prior already used in the global graph implies

\[
 \frac{13}{10}\le n\le\frac{181}{100},\quad
 |V|\le\frac13,\quad 1\le Q\le R\le\frac{17}{16},\quad
 |m|\le\frac13,\quad \frac QR\ge\frac{16}{17}.
\]

These constants include the original stored binary64 glass endpoints. Angular
rational outer bounds enlarge, rather than replace by a smaller set, the native
angular prior. Retaining exact angular endpoint descriptors would give the
original angular box. The sampling contract remains the declared exact grid;
the identities do not erase the distinction from rounded `np.arange` times.

## 2. Eliminate the flat-entry ray and exit square-root auxiliary

Introduce only one scaled glass component

\[
 B=\sqrt{n^2-x^2}>0.
\]

The flat air-to-glass interface sends the incoming ray to `(x/n,B/n)`.
The incoming vertical coordinate `z` does not occur separately in this formula;
its positive value is already fixed by the previous unit-direction constraint.

**Prism direction proposition.** Given an incoming unit forward ray and the
face geometry, the two-interface transmitted forward ray is exactly described
by

\[
 B^2+x^2=n^2,\quad B>0,
\]
\[
 u^2+t^2=1,\quad t>0,
\]
\[
 Q(u-x)=V(B-t),\qquad E:=Qt-Vu>0.
\]

Together with `Q^2=1+secondary^2`, `Q>0`, these have degree at most two.
No glass-direction pair, refractive-index reciprocal, face sine/cosine pair,
or exit `w,v,chi` variables are needed.

**Proof.** The tangential component through the exit interface is conserved:

\[
 T:=Qx+VB=Qu+Vt.
\]

The unit outgoing direction then satisfies

\[
 E^2+T^2=R^2.
\]

Thus `E>0` is precisely `E=sqrt(R^2-T^2)`, and the original positive transmitted
square root is `chi=E/R`. Solving the nonsingular two-by-two system gives

\[
 u=\frac{QT-VE}{R^2},\qquad
 t=\frac{VT+QE}{R^2}.
\]

These are exactly the original exit Snell formulas after the flat entry has
been substituted. Conversely, those formulas satisfy every displayed relation.
`B>0` selects the unique flat-entry root; `E>0` selects the unique exit root;
`t>0` retains the original forward branch. This proves both directions without
dividing by `V` or by a wedge angle.

If `E>=0` is used instead, the equations include the critical-root boundary
`chi=0`. That is a closed outer enlargement of the strict model. A lower bound
on forward direction does not supply a positive TIR margin.

### A branch guard cannot be dropped after squaring

There are forward wrong-root solutions of the equalities. For example, choose

\[
 Q=1,\quad V=\frac14,\quad (u,t)=\left(\frac{40}{41},\frac9{41}\right),
 \quad n=\frac{2197}{1312},\quad
 (x,B)=n\left(\frac5{13},\frac{12}{13}\right).
\]

The glass energy, outgoing unit circle, and tangential equation all hold;
`t>0` and the glass index lies inside its prior. Nevertheless

\[
 Qt-Vu=-\frac1{41}<0.
\]

This is a rational local counterexample to omitting the transmitted-root guard,
not a claimed complete three-prism trace. The exact control checks it without
an optical forward evaluation.

## 3. A uniformly positive deflection gain

Set

\[
 C=B-t,\qquad D=QB-Vx,\qquad E=Qt-Vu.
\]

Then the horizontal deflection has the simple relation

\[
 Q(u-x)=VC,\qquad u-x=mC.
\]

On the prior, `B^2>=69/100`, so `B>=4/5`. Consequently

\[
 D\ge\frac45-\frac13=\frac7{15}>0.
\]

Direct identities give

\[
 D^2-E^2=R^2(n^2-1),\qquad Q(D-E)=R^2 C.
\]

For either the strict branch `E>0` or its closed version `E>=0`, the first
identity and `n>1` imply `D>E`. The second therefore gives `C>0`.
Thus the sign of the horizontal deflection is exactly the sign of `V`.

There is also an elementary factorization:

\[
 n^2-1=C\left[B+t-m(u+x)\right].
\]

The bracket lies in `[2/15,1043/300]`: use `B>=4/5`, `t>=0`,
`|m(u+x)|<=2/3`, `B<=181/100`, and `t<=1`. It follows that

\[
 \frac{207}{1043}\le C\le\frac{181}{100}.
\]

These useful elementary bounds require no small-angle approximation.

### Stronger rational bounds

The normal/tangent identities imply `D<=Rn` and `E<=R`. Therefore

\[
 C=\frac{Q(n^2-1)}{D+E}
 \ge\frac QR(n-1)\ge\frac{24}{85}.
\]

Because `0<=E<D`, `(D-E)^2<=D^2-E^2`. Hence

\[
 C\le\frac QR\sqrt{n^2-1}
 \le\sqrt{\left(\frac{181}{100}\right)^2-1}
 <\frac{151}{100}.
\]

The closed rational box

\[
 \boxed{\frac{24}{85}\le C\le\frac{151}{100}}
\]

is therefore valid throughout the prior's transmitted forward branch and its
`E=0` closure. It does not guarantee that a point is transmitted: `E` must still
be checked separately.

At `V=0`, the tangential relation gives `u=x`, and positivity of `z,t` gives
`t=z`. Speed and phase can remain hidden at zero wedge exactly as before. Glass
index still enters `B` and the flat-plate positional displacement; eliminating
internal ray variables does not eliminate that physical effect.

## 4. A shared invariant across axes and time

For each ordered physical prism define one scalar

\[
 \rho_i=(1+a_i^2)(n_i^2-1).
\]

Every time sample and both axes satisfy

\[
 \boxed{D_{ikr}^2-E_{ikr}^2=\rho_i}.
\]

The same scalar must work everywhere. No distinct-speed assumption, nonzero
wedge assumption, or optical-axis calibration is used.

To keep degree at most two, introduce global auxiliaries

\[
 A_i^{(2)}=a_i^2,\quad \kappa_i=n_i^2-1,\quad
 \rho_i=(1+A_i^{(2)})\kappa_i.
\]

Locally introduce `D=QB-Vx` and `E=Qt-Vu` and impose `D^2-E^2=rho_i`.
All equations are quadratic. Bounds include

\[
 \frac7{15}\le D\le\frac{3077}{1600},\qquad
 0\le E\le\frac{17}{16},
\]

where the upper bounds follow from `D<=Rn`, `E<=R`.

These equations are redundant in the exact direction model. Redundancy can
strengthen a low-order relaxation when shared products or moments otherwise
lose the physical correlation. No claim is made that adding them guarantees
useful bounds or an exact first relaxation.

## 5. Eliminate the tilted-face position

Let `P` be the horizontal position at the flat entry plane; the prism thickness
is `d=3`, and the next flat plane is distance `L` beyond the exit-face base.
Here `L` is the next gap or the final workpiece distance. Use `Pe` for the
tilted-face intersection and `Pn` for the next flat-plane intersection.

The inside-glass slope is `g=x/B`, and the outgoing air slope is `T=u/t`.
The two propagation equations are

\[
 D P_e=Q(BP+dx),\qquad
 Qt P_n=E P_e+QLu.
\]

Their exact elimination is

\[
 tD P_n=E(BP+dx)+LuD.
\]

`tD>0` on the physical prior, so this equation has exactly one `Pn`. Define

\[
 A=\frac{BE}{tD},\quad H=\frac{xE}{tD},\quad T=\frac ut.
\]

Then the entire prism plus following air propagation is

\[
 \boxed{P_n=AP+dH+LT}.
\]

This removes every internal position and height. Signed propagation steps are
still allowed, as in the original mathematical model. No new positive-path-
length assumption has been introduced.

An optional quadratic coefficient lift uses `r=E/D`:

\[
 rD=E,\qquad At=Br,\qquad Ht=xr,\qquad Tt=u,
 \qquad 0\le r<1.
\]

For the strict branch `r>0`; use the closed interval `[0,1]` for an outer
relaxation. The additional quadratic identity `Ax=HB` is also valid. A graph may
instead use a shared denominator `den=tD`; the tradeoff is variable count versus
the strength of available bounds, not physical equivalence.

## 6. Small transfer-coefficient bounds from the positive gain

The transfer gain can be written

\[
 A=\frac{1-mu/t}{1-mx/B}.
\]

The factors `t`, `B`, and `1-mx/B` are positive on the prior, and `A>=0` on the closed branch.
The identity `u-x=mC` gives `mu-mx=m^2 C>=0`.

If `mu>=0`, either `mx<0` and the numerator is at most one while the denominator
is at least one, or `0<=mx<=mu` and `t<B` gives `mu/t>=mx/B`. In both cases
`A<=1`.

If `mu<0`, `mx=mu-m^2C<mu<0`. Put `a=|m|`, `U=|u|`, `X=|x|`. Then
`X-U=aC`, so

\[
 t^2-z^2=X^2-U^2=aC(X+U)\ge2aCU.
\]

Since `C>=207/1043>1/6` and `aU<=1/3`, the right side is at least `a^2 U^2`.
Thus `aU/t<=1`. The numerator of `A` is at most two and its denominator at least
one. This proves the uniform bound `A<=2`.

The same case gives `t>=z` and hence `A<=1+|m|/z`. With the existing incoming
forward bound `z>=delta_previous`, combine the two results:

\[
 0\le A\le\min\left(2,1+\frac1{3\delta_{\mathrm{previous}}}\right),
 \qquad |H|=A|x|/B\le\frac54 A.
\]

In particular the three transfer-gain caps are `11/8,2,2`, since the initial
beam has `z>=8/9`. Their product, the full source-position coefficient, is at
most `11/2`. These bounds avoid inverse powers of the very small final forward
margin. They give no strictly positive uniform lower bound on `A`, because the
exit TIR root can approach zero.

The affine-composition note develops the resulting complete output formula and
coefficient bounds. These are consequences of the original prior, not imposed
hardware restrictions.

## 7. Suggested smaller direction graph and verification scope

Keep the existing eighteen transformed physical coordinates and sampled rotor
recurrences. For each prism, axis, and sample, the minimal direction block adds
`Q,B,u,t`: four variables instead of the old three face variables plus ten
interface direction/root variables. The optional variable `C=B-t` exposes the
positive deflection gain and its useful tight box. Shared-normal variables
`D,E` expose the cross-sample invariant and transfer coefficients.

The reduction needs none of the global refractive-index reciprocals or face
normalizing roots `R`. `R` remains useful in the mathematical proof and can be
reconstructed uniquely when needed. Avoid treating a variable-count reduction
as a runtime guarantee: auxiliary products and the chosen relaxation determine
the actual cost and strength.

The strict graph retains positive roots, forward directions and `E>0`.
The compressed closed graph can use `E>=0` together with the already proved
positive forward bounds and `D>=7/15`; it still contains the original physical
set. A feasible point of that outer graph is not automatically a strict
physical solution or a point within the exact native angular prior.

The exact control in
[prism_identities_check.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/prism_identities_check.json)
checked six free-polynomial identities, two wrong-branch negative controls and
six rational bound controls in 0.907 seconds under a ten-second cap. It used
exact sparse Fraction polynomials and rational arithmetic, with no numerical
forward model or optimizer. The order/inequality proofs above were reviewed
independently but are not newly formalized in Lean by this check. No archived
case was rerun or reclassified.

[PrismElimination.lean](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/PrismElimination.lean) additionally proves
the normal-contrast ideal identity, the gain-difference identity, and the
ordered-algebra implication from a positive normal-component gap to `C>0`.
The one external Lean check completed successfully in 10.094 seconds under a
45-second limit, with no diagnostics or `sorry`. Repository and external source
copies and imports match; the check record is
[lean_prism_elimination_check.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/lean_prism_elimination_check.json).
The prior-to-hypothesis map, physical branch equivalence, numerical code, and
the transfer bound `A<=2` are not formalized by these three local lemmas.
