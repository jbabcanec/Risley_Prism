# Arithmetic and theorem audit for the unchanged local box

This is an independent in-session implementation and mathematical audit, not
external peer review or proof-assistant verification. It concerns only the
coupled full-vector witness and exact ideal times `k/20`.

The witness order is `(N1,N2,N3,a1,a2,a3,phi1,phi2,phi3,n1,n2,n3,
beta_x,beta_y,b_x,b_y,g,d)`. The exact center is specified by
`native_box_guards_chord_center.py` in the preserved proof checks. Every native
coordinate has the same exact half-width `1/1000`. The hard real-coordinate
observation allowance remains `1/100000000`; this is the September 30 working
benchmark, not a user-specified number of decimal digits.

## Reviewed numerical primitives

`interval_optics.py` uses one outward `nextafter` after each elementary
binary64 operation, including every addition in a reduction. Selection by
minimum/maximum and exact sign changes do not require a further rounding
error allowance. Trigonometric functions and nonbinary input constants are
enclosed by `mpmath.iv` before outward binary64 conversion. The arithmetic
claim assumes the stated IEEE-754 round-to-nearest, gradual-underflow, and
correctly rounded elementary/square-root operations. It is not a proof of
NumPy or mpmath themselves.

The zero shortcuts are legitimate: exact multiplication by zero and addition
of zero preserve an exact zero derivative. This is used to preserve the
geometry Hessian block, whose vanishing follows analytically from the optical
record's affine dependence on `(b_x,b_y,g,d)`. No arbitrary small derivative is
thresholded to zero. The source and beam chart, native angle conversions,
normalization, signed transmission branch, and tilted-plane travel formulas
agree with the preserved Q-scaled circuit. `tan(a)` is algebraically equal to
the saved `sin(a)/sqrt(1-sin(a)^2)` on this angle box.

The value/Jacobian/Hessian product and scalar chain rules were read directly.
`validated_projection.py` forms the signed sample sums before taking absolute
values and charges the actual frozen binary64 matrix's nonzero center defect.
Its reductions are outward loops, not unbounded-error BLAS dot products. A
projection proposed by floating optimization is never itself accepted as a
certificate.

The independent `audit_unit_ray.py` uses scalar `mpmath.iv` second-order AD
at 70 digits with incident unit direction proportional to
`(tan(beta_x),tan(beta_y),1)`. It imports neither the Q-scaled circuit nor its
AD engine. At six source-fixed sample/coordinate pairs, all 72 value, first,
and second derivative enclosures are contained in the saved binary64 center
enclosures. Its JSON records exact dyadic endpoints and source/cache hashes.
The separate implementation and its containment comparison were also read
directly. This is a bounded implementation check, not an exhaustive proof of
the optical compiler.

## Higher derivatives

`interval_third.py` stores raw symmetric third derivatives once per sorted
triple. Multiplicities 1, 3, or 6 reconstruct the full ordered tensor. Product
and composition formulas include all three second/first partitions, including
their multiplicities when indices repeat. Exact symbolic checks verify the
general rules and the reciprocal, square-root, and tangent third derivatives.
The derivative compiler's first completed enclosure had maximum third-entry
width below `7.45e-16`; this width is an arithmetic enclosure diagnostic, not
a recovery accuracy claim.

`interval_fourth.py` uses the analogous sorted-quartet representation. The
fourth product rule has the two unmixed terms, eight third/first terms and six
second/second terms. The composition rule has four third/first and three
second/second partitions under the second scalar derivative, six
second/first/first partitions under the third, and one four-first partition
under the fourth. The same identities are checked symbolically. Raw
derivatives must be distinguished from Taylor coefficients throughout.

The completed fourth enclosure took 767.47 seconds. Its maximum fourth-entry
width was below `6.14e-17`, all five symbolic checks passed, and quartets with
at least two geometry indices were exactly zero. Its value, Jacobian,
Hessian, and third-derivative endpoints are bit-identical to the separately
saved third-derivative compiler's endpoints. The independent center radial
coefficient-2 Hessian in direction `e_N1` was compared with one half of the
packed fourth slice with final indices `(N1,N1)`: all 129,600 paired
enclosures overlap, with maximum midpoint difference below `1.87e-20`.
`audit_fourth_radial_slice.json` records both cache hashes.

The separate radial compiler checks these compact tensors by a different
nesting of differentiation. For example its center coefficient-1 Hessian in
direction `e_N1` encloses the third slice with that final index. The first
cross-check compared all 129,600 slice entries; all paired enclosures overlap,
with midpoint difference at most `6.51e-19`. Agreement is supplemental
implementation evidence; the outward recurrences supply the enclosure claim.
The radial degree-zero value/Jacobian/Hessian endpoints also agree bit for
bit with the base whole-box engine. The radial cubic inverse, square-root,
and trigonometric coefficient recurrences were checked by independent direct
differentiation; symbolic cubic trigonometric checks also passed.

## A tighter integrated theorem

Fix the actual frozen dyadic matrix `C`, let `f(x)=F(theta0+x/1000)`, and use
`Phi_h(x)=x+C[F(theta0)+h-f(x)]` on the **whole original unit cube**. Let `E`
enclose `I-C Df(0)`. There is no center residual at this specified witness.

For a general order `p`, suppose the projected signed center derivatives
`C D^(k+2)f(0)` have full tensor absolute-sum row bounds `G_(k+2)`, for
`k=0,...,p-1`. Suppose `R_p` bounds the absolute-sum rows after projecting an
enclosure of

    (1/p!) D^(p+2)f(theta)[.,.,delta,...,delta]

for every base point in the unchanged cube and every `delta` in that cube.
The radial direction is held constant when differentiating the two remaining
slots. A sound, potentially loose construction projects the absolute raw
remainder with `|C|`; the center derivatives should retain their signed sums.

Integrating along `t*x` gives sufficient row bounds

    contraction: sum_j |E_aj|
        + sum_(k=0)^(p-1) G_(k+2),a / (k+1)!
        + R_p,a / (p+1),

    self-map: eta sum_m |C_am| + sum_j |E_aj|
        + sum_(k=0)^(p-1) G_(k+2),a / (k+2)!
        + R_p,a / ((p+1)(p+2)).

These factors follow from the exact integrals of `t^k` and `(1-t)t^k`.
For `p=2`, the extra factors are `T/2,R/3` for contraction and `T/6,R/12`
for the self-map. For `p=3`, they are `T/2,Q/6,R/4` and
`T/6,Q/24,R/20`. Every scalar division, product, and sum used for a numerical
claim must itself be rounded outward.

Alternatively retain an entrywise nonnegative derivative majorant `K` and
verify `K v <= q v` for a strictly positive vector `v` and `q<1`. This proves
contraction in a weighted infinity norm while the self-map is checked in the
original cube. The weights do not replace its coordinate radii. A delivered
error bound must account for the weights, or use the componentwise resolvent
inequality with `(I-K)^-1`; a weighted scalar bound must not be silently read
as a native maximum-coordinate bound.

## Concrete final certificate

The final `passed_certificate.json`, using the dyadic matrix `C` in
`projection_fixed_box.npz`, passes on the full original box with the original
hard noise allowance. The saved outward bounds are

    maximum self-map row       0.8315742616160843 < 1,
    weighted contraction q     0.15627975285746568 < 1,
    maximum center defect      5.355230996855667e-8,
    maximum native uncertainty 0.0001326805610370964 < 0.001.

The largest self-map row is `a1`; the largest native uncertainty is `d`.
The latter bound follows from a verified componentwise supersolution, not
from interpreting a weighted norm as a native coordinate norm. The final
certificate includes every symmetric fourth derivative, including terms
omitted by preliminary floating design surrogates, and the entire-box fifth
derivative remainder. The original unweighted self-map cube is retained.

`taylor_certificate.py` and `PROOF.md` were read against their implemented
polynomial coefficients, integrated tail factors, and fixed-point deductions.
The output's fixed domain/noise metadata, row bounds, complete input hash
manifest, and native-coordinate conversion were inspected. The independent
exact rational replay treats all saved binary64 values as dyadics and checks
the hash identities, every positive image sum, `K w <= q w`, the exact
`1/100000000` noise allowance, and the uncertainty supersolution. It does not
substitute for the separately audited optical interval compiler.

## Limits and interpretation

The center-only optimized projection improves signed curvature dramatically,
but its off-center differential can still be large. Center diagnostics do not
prove a whole-box certificate. The first third-order integrated attempt also
had a large raw interval remainder; that was a failed sufficient upper bound,
not a proof that every frozen projection or the exact inverse fails.

This passing local projected-family certificate establishes a unique
projected fixed point for every allowed error vector and encloses every
fully compatible physical system in this box. It does not establish full
400-coordinate compatibility of each projected fixed point, global exterior
exclusion, discovery of this box from unknown data, or a practical full-prior
inverse. Increasing internal arithmetic precision changes no observation
allowance. No imported hash-bound scientific source is edited by this work.
