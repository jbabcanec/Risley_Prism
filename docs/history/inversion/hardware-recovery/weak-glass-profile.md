> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/WEAK_GLASS_PROFILE_2026_09_22.md)

# Profiling the weak prism's glass in the physical dictionary

September 22, 2026. Constructive initialization proposal; no optical recovery,
archive observation read, or new success-rate claim. Global uniqueness is
deferred by the user's current priority. The identities below are exact at
zero wedge and give the exact first derivative there; the finite-wedge
dictionary remains an approximation.

## What is missing from the current implementation

`risley_lattice/physical_weak_dictionary.py` sets one estimated weak wedge to
zero, fits the four affine geometry coordinates, and matches the downstream
modulation of that prism's two rotating normal components. It holds the weak
glass index at its saved proposal and excludes that glass column from the
nuisance tangent projection. This is sensible for exposing the small signal,
but a glass error is then not removed by that projection.

A zero-wedge prism is a glass plate. Its outgoing air direction is unchanged,
but its lateral translation is `3*x/sqrt(n^2-x^2)`. When its incoming ray varies
with upstream rotation, wrong glass creates a varying baseline error. It can
also alter the weak-prism sideband envelope. The current first-order
dictionary therefore depends on the supplied glass in two separate ways.

If the weak prism is first, its incoming ray is constant. Changing its
zero-wedge glass translation can then be absorbed by changing the two unknown
source positions, provided their bounds permit the adjustment. The existing
affine geometry fit already handles that baseline effect. The envelope can
still change; the baseline argument is strongest at later physical slots with
a varying incoming ray.

This is a concrete implementation gap, not a demonstrated explanation of a
saved failure. The DIARY records successful existing dictionary recoveries
and a failure repaired by changing physical order. No result there establishes
that glass profiling repairs an additional case.

## Exact baseline and template formulas

Work at one time and on one axis. Keep the other prisms and all non-glass
background coordinates fixed. Let the incoming air unit direction be `(x,z)`,
where `z=sqrt(1-x^2)>0`, and let `P` be its coordinate on the weak prism's flat
entry plane. Define

\[
 B=\sqrt{n^2-x^2},\qquad C=B-z,\qquad S=P+3x/B.
\]

`S` is the outgoing ray's coordinate on the nominal exit plane at zero wedge.
Write the remaining optical chain, starting on this plane, as

\[
 Y=K(u)S+H(u).
\]

Here `u` is the outgoing air horizontal unit component, the positive vertical
component is `sqrt(1-u^2)`, and `K,H` include every subsequent gap, prism and
the final workpiece distance. They can vary with sample time. They do not
depend on this weak prism's glass index. A subscript `u` denotes differentiation
with respect to the horizontal unit component, not the direction tangent.

The exact zero-wedge response for every allowed `n` is

\[
 Y_0(n)=K(x)(P+3x/B)+H(x),
 \qquad \partial_nY_0=-3K(x)xn/B^3.
\]

Let `V` be that axis's unnormalized Cartesian face-normal tilt component.
The exact first derivative at zero wedge is

\[
 \boxed{G(n)=\partial_VY|_{V=0}
 =(B-z)\left[(K_u(x)-K(x)x/(Bz))(P+3x/B)+H_u(x)\right].}
\]

There is no other axis's first derivative at this expansion point:
`Q=sqrt(1+secondary^2)` has zero first derivative at zero secondary tilt.

For the last prism, `K=1`, `H(u)=d*u/sqrt(1-u^2)`, and `H_u=d/z^3`.
The formula becomes

\[
 G(n)=(B-z)\left[d/z^3-x(P+3x/B)/(Bz)\right].
\]

At normal incidence `x=0`, this reduces to the familiar `d*(n-1)`.

### Derivation from the exact prism transfer

The compressed transmitted Snell equation is

\[
 Q(u-x)=V(B-t),\quad t=\sqrt{1-u^2},
 \quad D=QB-Vx,\quad E=Qt-Vu.
\]

At zero wedge, `Q=1,Q'=0,u=x,t=z`, giving

\[
 u'=B-z=C,\quad t'=-xC/z,\quad D'=-x,\quad E'=-xB/z.
\]

The outgoing ray's coordinate on the nominal exit plane, including back
projection from the tilted actual exit face, is exactly

\[
 S(V)=\frac{BE}{tD}P+3\frac{Ex}{tD}.
\]

Consequently

\[
 S'(0)=x(1/B-1/z)S=-xCS/(Bz).
\]

Differentiating `K(u)S(V)+H(u)` proves the displayed template formula. This
derivation uses the strict transmitted/forward branch of the existing model.

## Direct use on the native moving samples

For proposed signed frequency `N` and initial phase `phi`, use the same two
phasors as the current dictionary:

\[
 V_x(t)=c\cos(2\pi Nt)-s\sin(2\pi Nt),\qquad
 V_y(t)=c\sin(2\pi Nt)+s\cos(2\pi Nt).
\]

Their amplitude is `tan(ax)` with the native signed-phase sectors. Stack the
two axis formulas into `D(n,N)`. For a fixed background proposal, profile

\[
 \min_{n\in[1.3,1.8],\,N\in[-3.5,3.5]}
 \min_{(c,s)\text{ in native sectors}}
 \|P_n[y-Y_0(n)-D(n,N)(c,s)^T]\|_2^2.
\]

The inner two-coefficient constrained quadratic is already implemented by
`_phasor_fit`. This upgrades the dictionary's physical model; it does not add
independent harmonic coefficients. The outer two-scalar numerical profile is
a proposal mechanism, with no claimed global convergence. A scalar glass
profile at the existing frequency proposals is a cheaper bounded first
implementation; it does not prove those proposals include the desired speed.

The four affine geometry variables may be solved exactly in the existing
bounded least-squares sense for each zero-wedge glass proposal. The template
must then use that fitted background. The same applies to nuisance tangent
projection: if its background changes, recompute it, or explicitly describe
a fixed projector as a local approximation. Optimizing four geometry values
at one glass and reusing them does not implement the full profile above.

`K,H` and their derivatives need not be obtained through a fresh entire chain
at every glass: the formulas make their glass independence explicit. For
fixed geometry, each first-order envelope uses only `B`, `1/B`, `1/B^2`, and
constant terms after expansion. Exact affine coefficient propagation can
retain this advantage when the four geometry coordinates are profiled.

All eighteen physical coordinates must be released after proposing a
candidate, and the original complete observations and physical branch must
be checked. This step requests no frozen rotor measurements and applies to
the actual moving samples.

## Limits which must remain explicit

- If the incoming ray is normal, the baseline has no glass dependence and
  the first-order glass effect can be only a scalar amplitude gain. Profiling
  cannot identify glass from information absent at this order.
- The saved upstream/downstream background can still be wrong. Exact
  profiling of one glass does not make that background correct.
- The weak physical slot can still be wrong. Existing order-repair results
  remain relevant; index permutations are different physical models.
- Finite-wedge Taylor remainder, weak-stage selection and frequency-grid
  completeness remain unresolved in this candidate generator.
- Neither a small profile residual nor a small final MSE is a parameter
  accuracy or uniqueness certificate.

The defensible next step is a bounded algebra/derivative implementation check
and a declared candidate-generator test. There are no new recovery results
in this note.
