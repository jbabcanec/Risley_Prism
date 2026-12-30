> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md)

# Uniform optical margins on the three-prism prior

September 16, 2026. Exact mathematical derivation; no optical-model evaluation
or recovery experiment is used here.

## 1. Correction to the earlier boundedness discussion

For this repository's fixed three-prism prior and its transmitted, forward
per-axis branch, Cartesian positions and propagation lengths **cannot become
unbounded by approaching a grazing intersection**. The prior itself implies
strictly positive forward and intersection-denominator bounds. A uniform
positive margin need not be imposed as an additional hardware assumption.

The earlier claim that Cartesian auxiliaries could be unbounded was a warning
appropriate to a broader class of grazing input domains. It was not established
for this prior and is false here. Projective coordinates remain a useful
numerical scaling, but are not necessary to establish boundedness on this box.

This result concerns the reduced per-axis mathematical model. It holds at every
time at which the selected transmitted, forward branch is admissible, and does
not depend on uniform sampling, speed separation, or the signs of the rotation
speeds. It does not establish admissibility at every time or certify
floating-point forward-model outputs.

## 2. Prior consequences used in the proof

Each prism has a flat air-to-glass entry and a tilted glass-to-air exit. The
glass index satisfies

\[
  13/10\le n\le \nu:=181/100.
\]

These rational bounds contain the actual stored binary64 endpoints in
`model.LO` and `model.HI`. In particular, exact 9/5 must not silently replace
the slightly larger stored upper endpoint.

For either transverse axis, write the exit surface normal data as

\[
 s=V/R,\quad c=Q/R,\quad
 R^2=1+a^2,\quad Q^2=1+W^2,\quad V^2+W^2=a^2.
\]

The original wedge prior implies \(|a|\le1/3\), and hence

\[
 |V|\le1/3,\quad Q\ge1,\quad 1\le R\le17/16,
 \quad c>0,\quad c^2+s^2=1,\quad |m|:=|V/Q|\le1/3.
\]

The beam tangent satisfies \(|b|\le1/2\). Its initial unit vertical component
therefore obeys

\[
 Z_0=(1+b^2)^{-1/2}\ge8/9.
\]

The rational tangent bounds follow, for example, from \(\pi<22/7\),
\(\sin x\le x\), and \(\cos x\ge1-x^2/2>0\) on the relevant positive
intervals; see `PROJECTIVE_LIFT.md`. No unknown physical coordinate is fixed.

## 3. One transmitted prism preserves a quantitative forward margin

Let the incoming air direction be \((x,z)\), with

\[
 x^2+z^2=1,\qquad z>0.
\]

After the flat entry, the glass direction is

\[
 X_g=x/n,\qquad Z_g=\sqrt{1-x^2/n^2},\qquad
 B:=nZ_g=\sqrt{n^2-x^2}.
\]

Thus \(0<B\le n\) and \(B^2=z^2+n^2-1>z^2\), so \(B>z\).
Write the outgoing air direction as \((u,t)\). The closed forward branch has

\[
 u^2+t^2=1,\quad t\ge0,\quad
 c(u-x)=s(B-t),\quad \chi=ct-su\ge0.
\]

The last two identities are the exact tangential Snell equation and its
nonnegative transmitted square-root branch. They remain valid at \(\chi=0\).

**Proposition.** Under these assumptions,

\[
             t\ge\frac{z^2}{2n}>0.
\]

**Proof.** First suppose \(t<B\). The Snell identity and outgoing unit norm give

\[
 (ct-su)(B-t)=c\bigl(Bt+ux-1\bigr).
\]

The left-hand side is nonnegative and \(c>0\), hence
\(1\le Bt+ux\le nt+ux\). Also

\[
 2ux\le u^2+x^2=2-t^2-z^2,
\]

because \((u-x)^2\ge0\). Consequently
\(2nt\ge t^2+z^2\ge z^2\).
If instead \(t\ge B\), then \(t>z\), while \(z\le1<n\). Thus
\(2nt\ge z^2\) again. Division by \(2n>0\) completes the proof.
No sign restriction on \(x,u,s\) was used. □

The same argument actually gives \(2nt\ge t^2+z^2\) in both cases, and hence
the sharper scalar lower bound \(t\ge n-\sqrt{n^2-z^2}\). The rational bound
above is sufficient for the construction below.

The division-free core and its rational-index corollary have been checked in
`formal/Risley/OpticalMargins.lean`, with lemmas
`snell_exit_forward_margin` and `exit_margin_uniform_index`. That formal check
does not replace the paper's mapping of the physical prior to their hypotheses.

### Three-prism consequence

Define exact positive rationals

\[
 \delta_0=8/9,\qquad
 \delta_{i+1}=\frac{50}{181}\delta_i^2,\qquad i=0,1,2.
\]

After exit \(i\), every admissible air direction satisfies \(Z\ge\delta_i\).
Equivalently,

\[
 \delta_i=(50/181)^{2^i-1}(8/9)^{2^i}.
\]

Convenient weaker bounds are

\[
 Z_{\mathrm{air},1}\ge3/14,\qquad
 Z_{\mathrm{air},2}\ge1/80,\qquad
 Z_{\mathrm{air},3}\ge1/23168.
\]

Indeed \(\delta_1=3200/14661\ge3/14\),
\((50/181)(3/14)^2=225/17738\ge1/80\), and
\((50/181)(1/80)^2=1/23168\).
These are conservative positive bounds, not optimal hardware limits.

Unit norm also supplies the useful rational coordinate bound

\[
 |X_{\mathrm{air},i}|\le\sqrt{1-\delta_i^2}
                  \le1-\delta_i^2/2.
\]

## 4. Uniform non-grazing bounds inside each prism

At every flat entry,

\[
 |X_g|\le10/13,\qquad Z_g\ge\sqrt{69}/13>8/13,
 \qquad |t_g|:=|X_g/Z_g|
       \le10/\sqrt{69}<5/4.
\]

Together with \(|m|\le1/3\), this yields three related, but different,
denominator bounds:

\[
 \underbrace{1-mt_g}_{\text{slope-form denominator in fmodel}}
       \ge7/12,
\]

\[
 \underbrace{QZ_g-VX_g}_{\text{unnormalized polynomial denominator}}
       =QZ_g(1-mt_g)\ge14/39,
\]

\[
 \underbrace{cZ_g-sX_g}_{\text{unit-normal denominator}}
       =\frac{QZ_g-VX_g}{R}\ge224/663.
\]

For air propagation to a flat next face, the slope-form denominator is exactly
one and the unit-normal denominator is \(Z_{\mathrm{air},i}\ge\delta_i\).

At each air-to-glass entry, the transmitted square-root value is \(Z_g>8/13\).
No positive lower bound for the tilted-exit \(\chi\) is asserted here. The
forward-margin proof deliberately permits \(\chi=0\); bounded positions do
not by themselves provide uniform derivative bounds near total internal
reflection.

## 5. Explicit finite Cartesian bounds

The first flat entry has height 6 and lateral coordinate
\(P=\mathrm{source}+6b\), so \(|P|\le8\). Let \(P_i\) now denote a
nonnegative rational upper bound for the absolute lateral coordinate at the
flat entry of prism \(i\), starting with \(P_1=8\).

Every prism has axial thickness 3. If its outgoing glass slope is \(t_g\) and
its exit-plane slope is \(m\), exact line intersection gives

\[
 p_{\mathrm{exit}}=\frac{p_{\mathrm{entry}}+3t_g}{1-mt_g}.
\]

Thus define

\[
 E_i:=\frac{12P_i+45}{7}.
\]

Then \(|p_{\mathrm{exit}}|\le E_i\). The next flat surface lies an axial
distance \(g_i\) after that exit's base plane, where the prior gives
\(g_1,g_2\le15\) and \(g_3\le200\). Since the actual tilted exit height is
its base height plus \(mp_{\mathrm{exit}}\),

\[
 p_{\mathrm{next}}=p_{\mathrm{exit}}+
    (X_{\mathrm{air},i}/Z_{\mathrm{air},i})
       (g_i-mp_{\mathrm{exit}}).
\]

The finite rational recursion

\[
 P_{i+1}=E_i+\frac{G_i+E_i/3}{\delta_i},
 \qquad (G_1,G_2,G_3)=(15,15,200)
\]

bounds all following flat points, including the workpiece after prism three.
This argument allows the signed propagation used by the canonical model; it
does not add a positive path-length constraint.

The tilted exit base heights are at most 9, 27, and 45, respectively, so the
corresponding absolute physical heights are bounded by those values plus
\(E_i/3\). Do not infer that an arbitrary tilted intersection has positive
height from the positivity of its base height alone.
The following flat-height intervals are, respectively,
\([11,24]\), \([16,42]\), and \([69,245]\).

If propagation is parameterized by unit ray distance \(\lambda\), finite
bounds follow as well:

\[
 |\lambda_{\mathrm{glass},i}|
       \le\frac{39}{14}(3+P_i/3),\qquad
 |\lambda_{\mathrm{air},i}|
       \le\frac{G_i+E_i/3}{\delta_i}.
\]

Every normalization and reciprocal in the ordinary forward graph is therefore
bounded on this prior, with the exception that differentiating a transmitted
square root still requires care as \(\chi\) approaches zero.

## 6. Consequences for the projective graph and global relaxations

For length scale \(L=256\), any finite point with the proved Cartesian bounds
\(|P|\le P_*\), \(|H|\le H_*\) has projective scale

\[
 s=\frac1{\sqrt{1+(P/L)^2+(H/L)^2}}
   \ge\frac1{1+(P_*/L)^2+(H_*/L)^2}>0.
\]

These are global prior-derived bounds, independent of the observed pattern.
They can be added to a projective relaxation without discarding any admissible
system. Observation-derived endpoint bounds may tighten them further.

There is also a direct exact-graph argument excluding infinite intermediate
points. Suppose the current scale \(S\) is positive and the next scale were
zero. Its plane equation forces \(Qh'=Vp'\). The ray-line equation then gives

\[
 S(Z-XV/Q)p'=0.
\]

The forward/non-grazing bounds above make its coefficient positive. Hence
\(p'=h'=0\), contrary to the next point's unit sphere. Starting from the
strictly positive first-entry scale proves positivity at every interface.
It also rules out the degenerate line/plane incidences previously discussed as
generic projective boundary possibilities.

This conclusion applies even to the current conservative rational angular
outer bounds, because the proof uses only \(|a|\le1/3\), \(|b|\le1/2\), and
the glass-index bounds. Exact feasible points of that closed polynomial graph
therefore cannot have infinite intermediate positions. Its remaining outer
enlargements include the rational angular box and the \(\chi=0\) boundary.
We do not claim every boundary point is a limit of strictly transmitted systems
inside the original prior.

LP and moment relaxations can still contain nonphysical lifted points that do
not satisfy the product identities. Derived forward, denominator, Cartesian,
and projective-scale inequalities are valid additional constraints against
those points. Whether they make a low-order relaxation practically decisive is
a separate computational question.

The theorem establishes boundedness and supplies global valid inequalities.
It does not prove global identifiability, a positive noise threshold, physical
existence for arbitrary observations, or recovery of all eighteen parameters.
Zero-wedge invisibility and other data ambiguities are unaffected.
