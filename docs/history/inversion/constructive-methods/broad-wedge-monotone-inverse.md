> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_MONOTONE_INVERSE_2026_09_22.md)

# Monotone ray envelopes for the wider-wedge derivative kernel

`broad_wedge_monotone_inverse.py` is a separate copy of the audited exact
gain kernel. The earlier `broad_wedge_inverse.py` remains unchanged and
its existing report hashes still pass. The new kernel tightens ray
enclosures before they enter every positional, source and angular
sensitivity recurrence. It performs no optical observation or inverse fit.

The interface is `monotone_wedge_gain_box`, with the same arguments and
units as `direct_wedge_gain_box`, including distance normalization,
optional own-glass normalization, and optional effective-state subboxes.
The unchanged centered-position and final tangent-cancellation formulas
are derived in `BROAD_WEDGE_INVERSE_2026_09_22.md`.

## 1. Exact two-corner bounds for each interface

Use the earlier notation

```
B=sqrt(n^2-a^2), c=sqrt(1-s^2),
q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2).
```

First certify `B,c,T>0` on the complete incoming-air, index and face-sine
rectangle. The exact derivatives are

```
q_a=T/B>0, q_s=T/c>0, q_n=n*s/B.
```

Therefore the minimum uses `a_lo,s_lo`, with `n_hi` if `s_lo<0` and
`n_lo` otherwise. The maximum uses `a_hi,s_hi`, with `n_hi` if `s_hi>0`
and `n_lo` otherwise. Either index endpoint works at `s=0`. Directed
interval evaluation of these two corners gives an enclosure intersected
with the original expression for `q`.

The sharpened `q` interval must establish `R>0` throughout the whole
rectangle. Since `T^2=n^2-q^2` and its sign is already certified, `T` is
also intersected with the positive square root of `n^2-q^2`.

For the outgoing angle `theta=asin(q)-asin(s)`,

```
theta_a=T/(B*R)>0,
theta_s=(T/R-1)/c>0,
theta_n=n*s/(B*R).
```

The second inequality uses `T^2-R^2=n^2-1>0`. The same two corner choices
therefore bound the outgoing angle without first assuming the outgoing
vertical component is positive everywhere.

At a corner evaluate `U=q*c-R*s` and `V=q*s+R*c`. Both corner angles lie
in `(-pi,pi)`. If both corner `V` lower bounds are positive, both angles
lie in `(-pi/2,pi/2)`, so their whole enclosed angular interval lies there.
Sine is increasing on this interval: the two `U` corner enclosures now
bound the outgoing air sine over the entire rectangle. Cosine is bounded
below by the smaller endpoint cosine lower bound. These results are
intersected with the existing stable outgoing sine and vertical formulas.

If endpoint cosine positivity is unresolved, the implementation can use
a positive natural enclosure of `q*s+R*c` over the whole box instead.
Only after one of these complete forward-branch arguments succeeds is
the `U` endpoint enclosure used. Metadata records which route was used.
An unresolved branch check means the box needs further work; it is not a
physical exclusion theorem.

## 2. Exact Delta ranges

The deflection coefficient can be written

```
Delta=sqrt(n^2-q^2)-sqrt(1-q^2).
```

On `n>1`, `|q|<1`, it increases with `n` and with `|q|`. Its minimum
and maximum over an index/q rectangle therefore use
`(n_lo,|q|_min)` and `(n_hi,|q|_max)`. Here `|q|_min=0` if the interval
crosses zero. Intersect this range before propagating `U`, `M`, and all
derivatives.

The own-glass-normalized coefficient `1/(T+R)` decreases with `n` and
increases with `|q|`, so its endpoint choices reverse the index endpoint.
This bounds the normalized derivative at its creation. No broad gain
interval is divided by a broad glass interval afterward.

## 3. Independent audit and controls

`harmonic_physical_init` independently audited the implemented additions:
index choices, `T -> q -> R` proof order, positive forward branch from
angle extrema, the natural-forward fallback, `T^2=n^2-q^2`, both Delta
monotonicities, and minimum aggregation of repeated corner margin labels.
The audit passed. One metadata-only correction distinguishes actual
endpoint proofs from the fallback; the enclosure calculations were sound.

`broad_wedge_monotone_inverse_control.py` proves seven derivative identities
symbolically, checks the exact flat normal gains and own-glass scaling,
and verifies the previous kernel's hashes. On the previously declared
difficult hardware fiber, complete one-cell and eight-cell effective-state
boxes give respectively

```
old q: 1.30415417, .87542146
new q: 1.26243105, .85862331.
```

These values use all effective face sines in `[-7/80,7/80]`, containing
five degrees, full source positions, native beam angle 25 degrees,
`n_i=float(1.8)`, `d=100`, and `g=6`. All new wedge/source windows in the
controls lie inside their previous certified windows. The complete
hardware/beam cover is separate; these controls are not that cover and
do not certify an observed-record candidate.

## 4. The smaller source-only rewrite was assessed separately

`broad_wedge_inverse_source.py` takes an existing derivative-box certificate
and keeps its positional denominator `D` unchanged. With `Sprev` the
product of the first two source multipliers, the final numerator has three
equivalent forms:

```
V^2 * product_j M_j,
V*R*B/T * Sprev,
(V^2-s*q*Delta*V/T) * Sprev.
```

Their interval intersection, divided by the existing `D`, is intersected
again with the old source window. It can never worsen that window. The
optional source-only monotone ray calculation checks whole-box forward
positivity before using outgoing endpoint bounds. It changes no wedge
gain or positional enclosure.

The bounded assessment used the same declared difficult fiber and complete
one-, eight-, and 64-cell state covers. With eight cells the quotient
intersection changes `q` only from `.87542146` to `.87502446`; using
monotone rays only in that source numerator gives `.87340129`. With 64
cells the corresponding values are `.74397087`, `.74389374`, and
`.74322642`. This is valid but too small an improvement to justify
interrupting a running full cover. Feeding monotone directions into the
entire gain recurrence is the new kernel's purpose.

The source assessment is saved in `broad_wedge_inverse_source.json`; the
full endpoint-kernel control is `broad_wedge_monotone_inverse.json`, both
under `experiments/results/constructive_turbo_2026_09_22`. No old proof
module, archive record, or optical observation was changed or evaluated.
