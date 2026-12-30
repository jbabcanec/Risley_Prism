> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OBSERVABLE_HARDWARE_ROUTE_2026_09_22.md)

# Global hardware coordinates from flat optical observables

This is a coefficient-algebra result, with unknown beam incidence and the
original hardware ranges. It removes five physical variables without a
calibrated hardware center. It does **not** identify flat Taylor coefficients
with a regression on the native 200 samples, and it is not yet a proved
full-prior compatibility solver at record error `1e-5`.

The implementation is `risley_lattice/observable_hardware_route.py`. The
coefficient-only control is `experiments/observable_hardware_route_control.py`;
its exact report is
`experiments/results/observable_hardware_route_2026_09_22/control.json`.
No optical observation was generated, read or fitted.

## 1. The seven remaining variables

Write `A_i=sin(ax_i)`, `t_a=tan(beta_a)`, and let `C_a` be the constant
coefficient of the independent-rotor Taylor expansion of the output on axis
`a`. Let `l_ai` be its three degree-one coefficients. The expansion point is
all three wedge sine arguments zero; these are not Fourier fundamental
amplitudes of a finite moving scan.

Choose only

\[
 (n_1,n_2,n_3,d,g,t_x,t_y)
\]

as free physical coordinates. For each axis put

\[
 H=1+t^2,\qquad k_j=\sqrt{n_j^2+(n_j^2-1)t^2},
\]

\[
 p=C-t\left(6+2g+d+3\sum_{j=1}^3 k_j^{-1}\right).
\]

For prism `i=1,2,3`, define

\[
 E_i=d+(3-i)g,\qquad
 Q_i=C-t\left(E_i+3\sum_{j>i}k_j^{-1}\right),
\]

\[
 G_i=(k_i-1)\left[
 E_i H+3\sum_{j>i}\frac{k_j^2+t^2}{k_j^3}
 -\frac{Q_i t}{k_i}\right].
\]

Then the exact linear coefficients are

\[
 l_{ai}=A_iG_{ai}.
\]

Consequently two observed constants and three x-axis linears determine

\[
 A_i=\frac{l_{xi}}{G_{xi}},\qquad p_x,p_y\text{ as above},
 \qquad \sigma_a=\frac{t_a}{\sqrt{1+t_a^2}}.
\]

This eliminates all three wedge sines and both source positions globally.
It never divides by a wedge, source position, beam angle, or observed linear
coefficient. In particular zero wedges and centered sources are included.
The remaining y-axis linears and all quadratic/cubic coefficients supply
35 equations in seven free coordinates. The five defining equations are
identities of the chart. This is a reduction of the physical coefficient
problem, not an assertion of uniqueness of its remaining solutions.

### Derivation of the gain

At zero wedge every air tangent is `t`, and the tangent inside glass `j` is
`t/k_j`. Varying only wedge `i` by its sine argument `s` gives the outgoing
air-tangent derivative `(k_i-1)H`, while its intersection multiplier has
derivative `-(k_i-1)t/k_i`. The incoming flat position after that glass is
`Q_i`. Every subsequent flat glass contributes a derivative
`3 n_j^2/k_j^3` with respect to air tangent; every air gap contributes its
length. The identity `n_j^2 H=k_j^2+t^2` gives `G_i` above. The zero-wedge
propagation formula gives `C` and hence `p`.

## 2. The division is uniformly safe on the original prior

The native ranges are `n in [1.3,1.8]`, `d in [50,200]`, `g in [2,15]`,
`|p|<=5`, and `|beta|<=25 degrees`. We use rational outer bounds where the
binary native endpoints need an enclosure. Exact interval trigonometry
proves `|t|<7/15`; the control also verifies `sin(18 degrees)<31/100`.

Since `n>=13/10`, `k>=13/10`, and

\[
 \left|\frac{t}{k}\right|^2
 \le\frac{4900}{41406}<\left(\frac{69}{200}\right)^2,
\]

the alternative flat-position identity

\[
 Q_i=p+t\left(6+(i-1)g+3\sum_{j\le i}k_j^{-1}\right)
\]

gives

\[
 |Q_i|\le5+36\frac7{15}+9\frac{69}{200}
 =\frac{4981}{200}<25.
\]

All downstream plate terms in `G_i` are nonnegative. Thus

\[
 G_i\ge\frac3{10}\left(50-\frac{25(7/15)}{13/10}\right)
 =\boxed{\frac{160}{13}}.
\]

The sign of each linear coefficient is exactly the sign of its wedge sine,
and the data give the useful global envelope

\[
 \boxed{|A_i|\le\frac{13}{160}|l_{xi}|}.
\]

No externally imposed tiny wedge scale is needed for this bound. If a
candidate free-coordinate tuple reconstructs a source outside `[-5,5]`, it
must be rejected or contracted before this physical-prior bound is invoked.
The point implementation reports prior flags and never clips a value.

## 3. An interval map over the full prior

`enclose_hardware_from_observable_boxes` accepts rational interval pairs for
the five observables and seven free coordinates. It performs outward dyadic
arithmetic and intersects necessary physical constraints. It uses both
formulas for `Q_i`, the exact source bound, and the proved lower bound on
`G_i` before dividing. It then intersects wedge sines with the rational
outer bound `[-.31,.31]`.

Every original-prior physical system whose five Taylor observables lie in
the supplied intervals remains in the returned twelve-coordinate enclosure.
An empty intersection is therefore an exclusion. A nonempty result is only
a necessary enclosure; no existence claim is made. The interval function
works over the whole original free-coordinate prior, without subdivision or
a supplied local center. Its practical tightness after nonlinear coefficient
constraints has not been established.

The seven exact controls include nonzero beam tangents `+/-5/12` (about
22.62 degrees), original distance/gap/source endpoints, negative wedges,
and one or all zero wedges. Rational glass values make every flat radical
an exact rational square. An independently written formal Snell/position
recurrence confirms both constants, all six linears, and the last-only
linear/quadratic/cubic coefficients. All twelve physical coordinates
round-trip exactly. For each fixture, observable intervals of radius
`1e-5` and the **full** free-coordinate prior enclose the true hardware.
That `1e-5` is a supplied **coefficient** uncertainty, not a proved bound
obtained from an optical record with that noise. An impossible constant
interval `[1000,1001]` is excluded.

## 4. A last-prism unknown-beam reduction

Let `A=A_3`, `k=k_3`, `c=k-1`, `H=1+t^2`, and `Q=C-dt`. The three pure
last-prism coefficients are exactly

\[
 L=Ac(dH-Qt/k),
\]

\[
 B=A^2c\left[dtH(3k-1)/2-Q(H+t^2/k^2)\right],
\]

\[
 M=\frac{A^3c}{2}\left[
 dH\{k^2-k+1+t^2k(5k-3)\}
 -Qt\{H(3k-1)+(2H+1)/k+2t^2/k^3\}\right].
\]

Every upstream physical variable is absorbed into the observable constant
`C`. Two axes therefore give six equations for the five unknowns
`(A,n_3,d,t_x,t_y)`. An algebraic formulation can use `(A,d,k_x,k_y,t_x,t_y)`
and add the common-glass constraint

\[
 \frac{k_x^2+t_x^2}{1+t_x^2}
 =\frac{k_y^2+t_y^2}{1+t_y^2}=n_3^2.
\]

The control additionally traces a generic last Snell interface through
degree three with symbolic `(k,t,d,C)` and verifies all three displayed
coefficients identically. This is separate from the rational full-system
fixtures and does not infer the formulas from sampled parameter values.

At normal beams, hold `C_x,C_y` as observed coordinates. For rows
`(L_x,B_x,M_x,L_y,B_y,M_y)` and columns `(A,n,d,t_x,t_y)`, the minor omitting
`M_x` is exactly

\[
 -\frac12 A^8d^2(C_x-C_y)(C_x+C_y)(n-2)(n-1)^4(3n+1).
\]

The symbolic control factors and verifies this identity. It proves local
rank five at **every** normal hardware point in the original index/distance
range with `A!=0` and `C_x^2!=C_y^2`. It does not provide a uniform beam
neighborhood size, a global unknown-beam inverse, or a noise tolerance.
The symmetric-source degeneracies are real for this selected six-row chart;
the complete mixed-coefficient system retains other information there.

When a single normal-axis source constant is nonzero,

\[
 -\frac{2CM}{LB}=n+\frac1{n-1},
\]

which decreases strictly for `1<n<2`. This is an additional source-assisted
normal chart. It does not replace the separate globally monotone
mixed-cubic normal-index inverse, which also works at centered sources.

## 5. Global beam elimination: five remaining variables

Assume the last wedge is nonzero, so its two linear coefficients are
nonzero by the positive-gain theorem. Write `R=B/L^2`, `w=C/d-t`, and

\[
 f(k,t,w)=\frac{t(1+t^2)(3k-1)/2-w(1+t^2+t^2/k^2)}
 {(k-1)(1+t^2-wt/k)^2},\qquad R=f/d.
\]

At fixed `n,d,C`, the derivative is

\[
 R_t=\frac1d\left(f_t+
 \frac{(k^2-1)t}{k(1+t^2)}f_k-f_w\right).
\]

The control proves, over the **entire** rational rectangle
`1.3<=k<=2`, `|t|<=7/15`, `|w|<=1/2`,

\[
 \boxed{R_t>\frac3{20d}\ge\frac3{4000}},\qquad
 \boxed{-\frac5{d^2}<R_C<0}.
\]

This rectangle contains every original-prior point: `|Q|<25`, `d>=50`
implies `|w|<1/2`; the glass and beam bounds imply `k<2`.

### Exact positivity certificate

After rational simplification the derivative in parentheses has denominator

\[
 D=2k(k-1)(1+t^2)\{k(1+t^2)-tw\}^3>0.
\]

Call its numerator `N`. On `t>=0`, substitute
`k=13/10+(7/10)x`, `t=(7/15)y`, `w=z-1/2`, where `x,y,z in [0,1]`.
All 216 tensor Bernstein coefficients of `N-(3/20)D` are positive;
their exact minimum is

\[
 \frac{4237934976157}{142382812500000}>0.
\]

The same procedure proves `f_w<0` and `f_w>-5`: the minima for the
numerators of `-f_w` and `f_w+5` are respectively
`7475983/4218750` and `36007067/84375000`. The denominators are positive.
The simultaneous symmetry `(t,w)->(-t,-w)` proves the negative-t half.
All polynomial derivatives, rational simplifications, tensor coefficient
conversions, and signs are checked with exact rational arithmetic. There
is no grid sampling or numerical inference of positivity.

Thus, for fixed `n3,d,C`, the observed ratio `B/L^2` has **at most one**
admissible beam tangent. The search interval is

\[
 [-7/15,7/15]\cap[(C-25)/d,(C+25)/d].
\]

It is a single interval. The theorem does not presume that an arbitrary
observed ratio has a root; endpoint comparisons either exclude it or
bracket the root. `isolate_last_beam_tangent` performs this search with
outward dyadic arithmetic. A midpoint comparison whose interval contains
the target uses the proved derivative lower bound to enclose all possible
roots. Existence is marked separately from enclosure when an endpoint
comparison overlaps zero. The exact fixtures isolate every nonzero-last-
wedge beam root to width at most `1e-20`, starting from the full interval.

The result also gives a finite, global observable perturbation bound. For
two admissible pairs `(t,C)` with the same `n,d` and ratios `R,R'`,

\[
 |t-t'|\le\frac{20d}{3}|R-R'|+
 \frac{100}{3d}|C-C'|.
\]

The straight segment between the pairs stays inside the convex strip
`|t|<=7/15`, `|C-dt|<=25`, so the derivative bounds and the integral
mean-value identity prove this inequality without an assumed root-path
continuation or a local neighborhood.

The two beam roots eliminate `t_x,t_y` from the seven-variable chart. The
only free physical coordinates are now `(n1,n2,n3,d,g)`. Inputs are two
constants, three x linears, the last y linear, and the two last quadratics.
The shared last-wedge value remains a compatibility constraint; it must
not be discarded just because each separate beam equation has a root.
`five_coordinate_hardware_enclosure` performs the two validated scalar
inversions, the global hardware reconstruction, and that shared-wedge
necessary check. It retains the other nonlinear coefficient equations as
outstanding constraints. The seven-variable chart still handles a zero
last wedge; the five-variable chart explicitly refuses that degeneracy.

## 6. A further distance monotonicity, with its remaining branch condition

Let `S=M/L^3=g/d^2`, where

\[
 g=\frac{(1+t^2)\{k^2-k+1+t^2k(5k-3)\}
 -wt\{(1+t^2)(3k-1)+(3+2t^2)/k+2t^2/k^3\}}
 {2(k-1)^2(1+t^2-wt/k)^3}.
\]

Use `partial_t` below to include `k'=(k^2-1)t/[k(1+t^2)]` while keeping `w`
fixed, and set

\[
 F=f_t-f_w>0,\qquad G=g_t-g_w,
\]

\[
 K=\{2g+(w+t)g_w\}F-G\{f+(w+t)f_w\}.
\]

At fixed `n,C,R`, implicit differentiation gives

\[
 \left.\frac{dS}{dd}\right|_R=-\frac{K}{d^3F}.
\]

The exact denominator of `K` is
`4k(k-1)^3(1+t^2){k(1+t^2)-tw}^6>0`. On the same full rectangle used above,
all363 Bernstein coefficients of its numerator are positive, with minimum
`21229980147148357/421875000000000`. More strongly, all858 coefficients
of the numerator of `K-2F` are positive, with minimum
`2029720783688122291/50118750000000000`. Sign symmetry supplies the negative
beam half. Therefore

\[
 \boxed{\left.\frac{dS}{dd}\right|_R<-\frac2{d^3}}
\]

on every admissible fixed-ratio beam branch throughout the original prior.

This gives a uniform strict direction for a nested distance solve and a
local inverse slope bound. It has **not yet** proved that the admissible
fixed-R branch is connected as distance varies: the beam and position
constraints can create boundaries in the `(d,t)` domain. The implementation
therefore does not yet expose a globally unique distance readout or reduce
the guaranteed free dimension below five. That additional branch-domain
argument must precede such a claim.

## 7. The exact remaining work

This replaces a twelve-variable physical coefficient inversion with a
globally nonsingular seven-variable feasible-coordinate problem, or five
variables when the last wedge is nonzero, and supplies
an interval outer map over the original hardware prior. To become a useful
native-record compatibility solver it still needs:

1. Valid correlated bounds for `C_a,l_xi` and the nonlinear Taylor
   coefficients from the finite record, accounting for unknown rotors,
   higher-order optical terms, and measurement error. Polynomial regression
   coefficients alone are not these Taylor quantities.
2. A practical deterministic way to find one feasible remaining tuple
   from those bounds. Neither a global branch count nor a useful runtime for
   interval subdivision has been proved.
3. A full physical record residual certificate for the returned tuple.
   Parameter accuracy relative to a generating system and global uniqueness
   remain separate questions; neither is required to return one compatible
   physical explanation.

No broad `1e-5` optical compatibility claim follows yet. The gain bound and
coordinate elimination are global exact results available for that next step.
