> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_FLAT_SCALE_2026_09_22.md)

# Flat own-angle normalization and the two beam scales

This note checks an optical-only normalization of the derivative columns
used by the geometry-affine angular kernel. It does not itself certify
the entire large-angle hardware cover. All controls are symbolic or
outward scalar interval bounds; no optical records are evaluated.

## Stable identities and the flat value

Let `a0` be the original incident air sine, `V0=sqrt(1-a0^2)`, and
`B_i0=sqrt(n_i^2-a0^2)`. At the current prism let `a` be the incoming air
sine, `s` its effective face sine, `c=sqrt(1-s^2)`,
`B=sqrt(n_i^2-a^2)`, `q=a*c+B*s`, `T=B*c-a*s`, and
`R=sqrt(1-q^2)`. All square roots and physical branches must satisfy the
positive-margin gates already required by the kernel.

The original own outgoing-angle derivative is
`(n_i^2-1)/[(T+R)*c*R]`. Define the fixed-hardware, axis-dependent scale

`K_i=(n_i^2-1)/[(B_i0+V0)*V0]`.

Dividing a derivative column by `K_i` at creation gives the exact own
contribution

`Jown=(B_i0+V0)*V0/[(T+R)*c*R]`.

This divisor depends on index and initial beam direction, but not on
source, geometry, or wedge variables. It therefore preserves the
geometry affinity and all linear derivative-column recurrences.

The stable differences are

`e=q-a0=(a-a0)-a*s^2/(1+c)+B*s`,
`B_i0-T=e*(q+a0)/(B_i0+T)`,
`V0-R=e*(q+a0)/(V0+R)`.

The last two use `T^2=n_i^2-q^2` and `R^2=1-q^2`. No sign of either
difference is assumed. Positive square-root sums justify division.
Consequently

`Jown=[1+(B_i0-T+V0-R)/(T+R)]`
`     *[1+(V0-R)/R]`
`     *[1+s^2/(c*(1+c))]`.

The three factors are exactly `(B_i0+V0)/(T+R)`, `V0/R`, and `1/c`.
The expression is one at the all-zero effective-wedge vector, even when
the beam/index intervals are broad: then the stable differences vanish
before interval evaluation. Setting only the current s to zero does not
force a flat state if an upstream wedge is nonzero. The normalized full
screen gain also retains upstream position/contact and plate terms; this
unit identity concerns the own angular derivative at its creation.

## Physical centers and the surviving X/Y ratio

With `t=tan(beam)` and `k_i=sqrt(n_i^2+(n_i^2-1)*t^2)`,

`B_i0/V0=k_i`, and `K_i=k_i-1`.

Indeed `B_i0^2-V0^2=n_i^2-1`; rationalizing the difference proves the
second identity directly. If a normalized gain window has positive
midpoint `hXi`, the actual X wedge center is

`cXi=KXi*[1+(3-i)*g/d]*hXi`.

The Y center uses its own initial beam direction. At the same physical
hardware, the lever cancels, but generally **KYi/KXi does not cancel**:

`cYi/cXi=(KYi/KXi)*(hYi/hXi)`.

This ratio must enter the Y-source readout and any other conversion from
the X-scaled wedge coordinates. Both axes share the same n_i; bounding
their index factors independently is valid only if the resulting bound
still encloses the same-index ratio, and can be unnecessarily loose.

The exact shared-index derivative is

`partial_n log[(kY-1)/(kX-1)]`
` = n/(n^2-1) * (1/kY-1/kX)`.

K increases with absolute beam angle. To bound the ratio from above over
independent X/Y beam intervals, first choose the largest Y magnitude and
smallest X magnitude. The resulting ratio decreases with n if the Y
magnitude is larger, and increases if it is smaller, so the appropriate
index endpoint gives a sharp rectangular bound. The lower bound follows
by interchanging X and Y and taking the reciprocal.

A simpler uniform cap is enough when per-cell ratio evaluation is not
needed. The native beam range gives `|t|<7/15`, so

`n-1 <= K <= (6/5)*(n-1)` for `n>=13/10`.

For the upper bound, use `k^2<=(274*n^2-49)/225` and the exact identity

`[1+(6/5)*(n-1)]^2-(274*n^2-49)/225`
` = 2*(n-1)*(25*n-29)/225 > 0`.

Both sides before squaring are positive. Thus the same-glass ratio lies
between `5/6` and `6/5`, without subdividing the beam or index intervals.
The monotone endpoint calculation sharpens the upper ratio to `<1.189`
on the same native range. Neither bound depends on source or geometry.

The actual K and lever must also be retained in native wedge readout and
diameter bounds. A fixed-fiber theorem permits centers to depend on the
known input hardware of that fiber; it does not resolve the unknown outer
hardware or justify substituting a true but unavailable beam.

## Controls

`experiments/exact_monotone_flat_scale_control.py` proves the stable
difference and product identities symbolically, checks the common-index
log-ratio derivative and the 6/5 polynomial factorization, and verifies
the native tangent and sharper ratio bound with 160-bit outward dyadic
arithmetic. The saved report is
`experiments/results/constructive_turbo_2026_09_22/exact_monotone_flat_scale.json`.

## New kernel read-through

Read-only audit of `broad_wedge_flat_gain.py`: **PASS**. Its geometry and
source recurrences remain those of the independently audited combined
kernel. The new derivative injection uses `Jown` above, and its output
flags correctly identify `K_i*L_i` as the physical divisor and retain the
initial-beam factor in cross-axis readout.

The additional incoming-glass identity is

`B_i0-T=(a-a0)*(a+a0)/(B_i0+B)+B*s^2/(1+c)+a*s`.

It has the correct sign because `B_i0^2-B^2=a^2-a0^2`. Intersecting it
with the exit-q identity is valid. Write `Q2=q^2-a0^2=V0^2-R^2`. The
code's additive numerator defect is

`Edef=(B_i0-T)*V0+Q2*[1+T/(V0+R)]`
`     +R*(T+R)*s^2/(1+c)`
` = (B_i0+V0)*V0-(T+R)*c*R`.

Thus `1+Edef/[(T+R)*c*R]` is another exact Jown expression. Its optional
quotient denominator

`1-Q2*[1/(B_i0+T)+1/(V0+R)]/(B_i0+V0)`

equals `(T+R)/(B_i0+V0)`; the code uses it only when its interval lower
bound is positive. No new physical branch is presumed by this optional
intersection. Physical K intervals use its monotonicity in n and |a0|.

The control proves these added identities symbolically and checks that
all three own ratios equal the exact interval `[1,1]` on the all-zero
wedge state with full glass/distance/gap/source boxes and the broad beam
sine interval `[-3/7,3/7]`, which contains the native +/-25 degree range.
This is a full parameter-box derivative control, not a sampled record.
The report binds the new kernel and helper hashes. No material issue was
found in the normalization, intersections, or physical-scale metadata.
