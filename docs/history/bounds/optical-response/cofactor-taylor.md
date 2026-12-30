> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_TAYLOR_2026_09_27.md)

# Correlated Taylor bounds for a selected affine-fiber exclusion

The v8 seven-degree research note already derives a sufficient cofactor
Taylor inequality. The v6 compiler already collects the whole determinant
combination before interval enclosure. This module composes those results
with replayed smooth-expression arithmetic; it does not introduce a new
circuit completeness theorem or an optical recovery guarantee.

For five selected rows of the optical-plus-native-prior band system, let
v_i(q) be their signed four-column cofactors and let

    C(q) = sum_i v_i(q)*b_i(q),  E(q) = sum_i e_i*|v_i(q)|.

Here b_i is the row center and e_i its nonnegative band radius. Compatible
affine hardware implies |C(q)|<=E(q). Original observation rows use radius
eta_i+threshold; appended native-prior bands use their unchanged halfwidths.
All four affine unknowns remain existential over the complete declared box.

The actual source is compiled by the frozen correlated cofactor compiler.
Its source nodes remain an unchanged prefix, even if algebraic collection
cancels their contribution. Full-program value/domain validation therefore
remains mandatory. Derivatives are requested only for C and the five v_i.
The appended absolute-value error expression is not differentiated, so its
harmless zero-cofactor seams cannot invalidate an otherwise smooth C/v jet.
An active nonsmooth source node or an unresolved original domain still
prevents a Taylor certificate. No new root or reciprocal identity is assumed.

For each selected smooth output f, the generic layer encloses its actual
value over the complete input box using its natural interval, an outward
centered quadratic Taylor enclosure and valid first-order corner cuts.
Only their proved intersection is used. The center must lie in the same
box, and every varying source input contributes to the Taylor remainder.
Formal targets and allowances are allowed during compilation, but numerical
use requires their inputs to be exact singletons with nonnegative allowances.
Thus no unbounded observation variation is silently omitted.

Write the final enclosures as C in [Clo,Chi] and v_i in [li,ui]. Define

    Eupper = sum_i e_i*max(|li|,|ui|).

Either strict inequality Clo-Eupper>0 or -Chi-Eupper>0 excludes the entire
nonlinear box. These are necessary-condition exclusions for the same actual
rows, targets, allowances, threshold and affine priors used to compile the
cofactors. No determinant or norm is divided out. Rank-deficient supports
that give zero cofactors remain vacuous. Equality and unresolved arithmetic
retain the box. No additional spatial allowance is charged: the enclosure
already covers that whole box.

Replay rebuilds the cofactor program against caller-owned context and then
recomputes the actual generic Taylor bounds. A saved hash or forged bound
cannot authorize exclusion by itself. This module supplies one selected
regional gate; it is not a complete support search or a new cover controller.
It claims neither physical existence nor original optical source agreement.
Those require a separate model adapter and, for acceptance, the original
physical witness check.

## A concrete enclosure gap addressed by the implementation

Consider the generic scalar family on x in [-1/4,1/4],

    f(x) = sqrt(1+x)+sqrt(1-x)-31/16.

It has f(0)=1/16 and f'(0)=0. Its second derivative is negative, and
|f''(x)|<1 throughout this interval: both square-root denominators have
radicand at least3/4, and (3/4)^3>1/4. Taylor's theorem therefore gives
f(x)>1/32. A natural independent interval enclosure instead has lower
endpoint 2*sqrt(3/4)-31/16<0.

Make the first four affine rows the identity with centers at the native
affine-box midpoint, and the fifth row zero with center f(x) and radius1/64.
Its selected cofactor is C=f and only the fifth cofactor is nonzero. The
natural cofactor bound cannot exclude, while the Taylor bound has strict
surplus greater than1/64. This fixture isolates the lost correlation between
two distinct nonlinear atoms; it is abstract algebra, not an optical record.

No numerical optical expression or observation is evaluated in this phase.
The seven-degree optical domain remains a restricted part of the full prior.
Neither a stronger generic enclosure nor symbolic optical compilation closes
global finite-record localization or the wider-angle inverse problem.
