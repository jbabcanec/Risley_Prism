> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_GEOMETRY_2026_09_22.md)

# Exact geometry and lever bounds for the angular gain kernel

This is an independent proof and read-only audit of
`risley_lattice/broad_wedge_geometry.py`. It sharpens a derivative enclosure;
it does not by itself complete the large-angle hardware cover or the outer
inverse. No optical observations or sampled forward records are used.

## The transformed native box is an eight-vertex polytope

Let `0 < d0 <= d1`, `g0 <= g1`, and `p0 <= p1`. Set

`r=1/d`, `v=g/d`, `z=p/d`.

The image of the native box is exactly

`1/d1 <= r <= 1/d0`, `g0*r <= v <= g1*r`,
`p0*r <= z <= p1*r`.

These are linear inequalities, so the image is convex. Conversely, any
point obeying them has the native preimage `d=1/r`, `g=v/r`, `p=z/r` in
the declared box. Its vertices are the eight choices

`(r, r*g, r*p)`, with `r in {1/d1,1/d0}`, `g in {g0,g1}`,
and `p in {p0,p1}`.

For an explicit convex representation, first write `r`, `g=v/r`, and
`p=z/r` as convex combinations of their two endpoints. Products of their
three pairs of weights give nonnegative weights summing to one on the
eight displayed vertices. They reproduce `r`, `rg`, and `rp` exactly.
If an interval degenerates, give its duplicate endpoint weights `(1,0)`.
Thus the same proof includes lower-dimensional boxes.

## Why a positive lever permits vertex evaluation

Fix all optical quantities: indices, incident direction, and the three
effective face sines. Let `N(x)` be any affine function of `x=(r,v,z)`;
it need not be positive. Let `L(x)=1+k*v`, where `k` is 0, 1, or 2. With
nonnegative gaps, `L>=1`. If `x=sum lambda_j*x_j` is a convex combination
of the vertices, then

`N(x)/L(x) = sum_j [lambda_j*L(x_j)/L(x)] * [N(x_j)/L(x_j)]`.

The bracketed weights are nonnegative and sum to one. The ratio therefore
lies between its minimum and maximum vertex ratios. This proof requires
positivity of the denominator throughout the polytope; an arbitrary
denominator with a possible zero would not have the property.

In the interval kernel, coefficients of `N` enclose all allowed optical
states. For each fixed optical state the argument above applies first.
Outward interval evaluation at every exact geometry vertex then encloses
its ratio there, so the hull of these eight intervals encloses every
allowed optical and geometry state together. The coefficient intervals
may be correlated. Treating their values independently can widen an
enclosure, but cannot invalidate this inclusion.

## Exact affinity in the optical recursion

Air and glass ray directions, all interface multipliers, and their
direction derivatives depend on indices, incident direction, and face
sines. They do not depend on `d`, `g`, or source position. After division
by `d`, the initial position is `z+6*r*t`; plate thickness is `3*r`; the
two gap lengths are `v`; the final screen propagation length is one.

Each position transfer has the form

`x_next = M*(x+3*r*tg) + length*tout`,

with optical-only `M,tg,tout`. Consequently all positions are affine in
`(1,r,v,z)`. Subtracting the source-free flat reference preserves affinity.
Wedge position derivatives obey the differentiated transfer: optical
coefficients multiply an affine position or an affine previous position
derivative, and the propagation length multiplies an optical-only angle
derivative. No product of two geometry-dependent quantities occurs.

The code propagates the own normalized column
`(n_i^2-1)^(-1) * partial/partial Xi` from its creation. Multiplication by
that optical-only factor preserves affinity. At the final unit-length
screen propagation its affine numerator is exactly

`N_i = V_final^2/(n_i^2-1) * partial(F/d)/partial Xi`.

The read-through checked the same centered-position and angular derivative
recurrences as the independently audited original broad-angle kernel.
Its `Affine` runtime guard also rejects products of two affine objects.

For the arctangent gauge `W=atan(F/d-B0/d)`, put
`E=exit_position/d-B0/d`. The exact denominator is

`D=1+2*U_final*V_final*E+V_final^2*E^2`
` = V_final^2 * [1+(F/d-B0/d)^2]`.

The kernel first encloses `E` by its affine vertex hull, then encloses
`D` with outward interval arithmetic and requires its lower bound to be
positive. **The vertex ratio theorem is applied to `N_i/L_i`, not to
`N_i/(L_i*D)`**: the latter denominator is not affine. Dividing the former
interval by the separately positive `D` interval is a valid further
enclosure. Retaining correlation with `D` would be an optional subsequent
tightening.

Here `L_i=1+(3-i)*g/d` for physical index `i=1,2,3`. The code uses the
equivalent zero-based factor `2-i`. The returned wedge interval encloses

`partial W/partial Xi / [(n_i^2-1)*L_i]`.

The normalized source is `z=p/d`, not native `p`. The propagated source
multiplier `S` equals `partial(F/d)/partial z=partial F/partial p`, so the
returned arctangent source gain `V_final^2*S/D` is `partial W/partial z`.
Allowing `z` to depend on `d` in the domain does not alter this derivative:
the inner map differentiates at fixed outer hardware, including fixed d.

## Shared-axis preconditioner factors

For one fixed physical hardware tuple h, choose positive normalized
window centers `kXi` and `kYi` for the two axes. The actual wedge centers
used by the inner maps must be

`cXi(h)=(n_i^2-1)*L_i(h)*kXi`,
`cYi(h)=(n_i^2-1)*L_i(h)*kYi`.

The normalized ratio radii are unchanged by the common positive factor,
and `cYi(h)/cXi(h)=kYi/kXi` exactly. Both the glass contrast and the lever
cancel. This is a same-hardware statement; it is not valid to cancel
factors from unrelated hardware or mismatched geometry leaves. The two
axes may have different source coordinates, beam directions, and chosen
normalized centers. None of those changes their common glass or lever.

For a native wedge readout or a diameter bound, retain the actual
`(n_i^2-1)*L_i` factor or a valid enclosure of it. It must not be silently
replaced by the interval midpoint. As before, all seven outer hardware
coordinates and all rotor coordinates remain inputs to this inner map.

## Independent controls and audit verdict

`experiments/exact_monotone_geometry_control.py` verifies:

- 288 exact rational barycentric and signed linear-fractional controls;
- the general symbolic barycentric ratio identity;
- three symbolic position and position-derivative transfers remain affine;
- the final normalized angular numerator and shared-axis factor cancellation;
- exact normal, flat derivative extrema over the full distance and gap box,
  compared with the new outward kernel and its unit source gain.

The read-through found no material issue in coefficient propagation,
vertex division, zero-based lever indexing, source normalization, or
separate arctangent denominator enclosure. The report records the kernel
hash actually checked. A full large-angle cover must separately prove all
required physical margins and gain/contraction bounds over its complete
hardware and effective-state subdivision.

## Combined monotone optical enclosure

The separate combined copy `broad_wedge_geometry_monotone.py` uses the same
affine recursion and vertex hulls, with optical intervals supplied by
`monotone_prism_bounds.py`. The only derivative change is replacing
`1/(T+R)` by a sharper enclosure of that same quantity. Independent
read-through of the combined diff and helper: **PASS**. The same broad
geometry flat controls pass for both copies, and the saved report binds
their hashes and the helper hash.

The endpoint proof uses `n>1`, which the surrounding kernel checks.
Writing the internal face sine as `q=a*c+B*s`, its derivatives are
`q_a=T/B`, `q_s=T/c`, and `q_n=n*s/B`. After a whole-box check `T>0`, q's
minimum uses `(a_lo,s_lo)` with `n_hi` for negative `s_lo` and `n_lo`
otherwise; its maximum uses `(a_hi,s_hi)` with `n_hi` for positive
`s_hi` and `n_lo` otherwise. At `s=0` either index endpoint is equivalent.
The resulting q enclosure proves `R=sqrt(1-q^2)>0`. The identity
`T^2=n^2-q^2`, together with `T>0`, permits its square-root intersection.

The transmitted outgoing angle `theta=asin(q)-asin(s)` has derivatives

`theta_a=T/(B*R)`, `theta_s=(T/R-1)/c`,
`theta_n=n*s/(B*R)`.

Since `T^2-R^2=n^2-1>0`, the same two corners extremize theta. Its values
lie in `(-pi,pi)`. Positive cosine at both extrema puts both in
`(-pi/2,pi/2)` and proves the entire rectangle is forward. Sine is then
increasing on that range, so the endpoint sine enclosure is valid.
Alternatively, the helper requires the natural whole-box forward cosine
enclosure to be positive before making the same sine intersection.

Finally, for fixed `x=|q|`, `Delta=sqrt(n^2-x^2)-sqrt(1-x^2)` increases
with n; its x derivative is `x*(1/R-1/T)>=0`. The reciprocal `1/(T+R)`
decreases with n and increases with x. These signs justify the four
corner bounds used for `Delta` and the normalized own derivative.
All intersections are between exact enclosures on the checked branch;
an unresolved physical lower bound causes refusal, not a recovered case.
