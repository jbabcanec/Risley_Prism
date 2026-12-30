> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md)

# A concrete progress theorem for the composed optical graph

Date: 2026-09-27. This follows the primary-source assessments in
`GLOBAL_INVERSION_RESEARCH_2026_09_27.md` and
`SPARSE_GLOBAL_RESEARCH_2026_09_27.md`, and the new prior-wide margins.
No optical values, observations, states or inverse iterations were evaluated.

The next useful completeness primitive is a **physical-coordinate enclosure
with a quantified modulus through critical exits**. It can use all current
cone, energy and geometry constraints to tighten cells, while supplying a
fallback proof that shrinking the eighteen shared physical coordinates also
shrinks every output. Splitting all 17,243 lifted coordinates is unnecessary
for that fallback. This does not prove a useful universal runtime or unique
recovery from the fixed record.

## 1. A uniform modulus without a positive later exit-root margin

Let theta denote the eighteen transformed physical coordinates in the
rational outer prior, with 200 samples k=0,...,199. Let theta and theta'
both have transmitted forward branches, including their closed critical
limits. Put rho=||theta-theta'||_infinity<=1. Then the following coarse bound
follows from the new margins:

```
||F(theta)-F(theta')||_infinity <= 120000000000 * rho^(1/4).       (1)
```

This bound is intentionally conservative and numerically impractical as a
standalone stopping radius. Its useful content is the exponent, its uniform
branch coverage, and an explicit route to local recomputation of constants.
It does not assume distinct rotor speeds, a nonzero wedge, a nonsingular
inverse Jacobian, or positive second/third tilted-exit roots.

For the rotor, write its complex initial direction as
`a*(1+i*p)^2/(1+p^2)` and step as `(1+i*h)/(1-i*h)`.
The unit step has derivative magnitude `2/(1+h^2)<=2`. Since |a|<=1/3,

```
|Delta(U_k+i W_k)| <= ((5+2k)/3)*rho < 135*rho.
```

With R=sqrt(1+a^2), Q=sqrt(1+secondary^2), c=Q/R and s=V/R,
this gives `|Delta Q|<=45*rho`, `|Delta c|<46*rho`,
`|Delta s|<136*rho`. The initial normalized beam direction has change
at most rho. Since B=sqrt(n^2-x^2)>=4/5 and n<2,

```
|Delta B| <= 3*rho+2*|Delta x|,
q=c*x+s*B,
|Delta q| <= 2*|Delta x|+320*rho.
```

For r=sqrt(1-q^2), the first prism has r>213/1000, so its root is
Lipschitz with `|Delta r|<5*|Delta q|`. Later exits need only r>=0;
the exact square-root inequality gives
`|Delta r|<=sqrt(2*|Delta q|)`. Using
`u=q*c-r*s`, `t=q*s+r*c`, the following majorants result:

```
stage 1: |Delta u|<=1200*rho,       |Delta t|<=2200*rho,
stage 2: |Delta u|<=3000*sqrt(rho), |Delta t|<=1200*sqrt(rho),
stage 3: |Delta u|<=6600*rho^(1/4), |Delta t|<=2500*rho^(1/4).
```

The root constants use only `74^2>5440` and `113^2>12640`.
Thus two possible critical square roots cost two factors of one half in
the exponent. Claiming a uniform Lipschitz or C2 bound from the new value
margins would be incorrect.

The sharper positive t and D bounds give `t*D>2241/1000000` at every
stage. The exact transfer algebra and the existing caps A<=2,
|Bg|<=12/5 give, uniformly over the three stages,

```
|Delta A| <= 24000000*rho^(1/4),
|Delta Bg| <= 32000000*rho^(1/4),
|Delta T| <= 350000000*rho^(1/4).
```

For example, the A numerator/denominator difference bound is

```
|Delta A| <= [7|Delta t|+|Delta u|+9|Delta x|+824*rho]/(2241/1000000),
```

whose numerator is at most 51924*rho^(1/4). For Bg use the retained
identity `Bg=A*x/B` and `|Delta(x/B)|<=5|Delta x|+5*rho`.
For T use `( |Delta u|+(10000/27)|Delta t| )/(27/10000)`.
The coefficient recursions then give

```
|Delta K| <= 300000000*rho^(1/4),
|Delta H| <= 520000000*rho^(1/4),
|Delta J| <= 2600000000*rho^(1/4).
```

Finally `Y=K*(source+6*beam)+3*H+gap*J+d*T3`, with |source+6*beam|<=8,
gap<=15 and d<=200, proves (1). The proof does not need the separately
improved all-stage A<11/8 bound; using it can tighten these constants.

## 2. Make the enclosure defined even at an infeasible cell center

Simply evaluating a physical forward branch at every center can fail where
that center is not transmitted. A continuous mathematical extension avoids
that hidden premise:

1. Compute each raw tangent q, replace it by its projection onto [-1,1],
   and form r=sqrt(1-q^2) and the rotated unit pair (u,t). Propagate this
   raw u to the next prism; do not propagate a denominator-clamped,
   nonunit pair.
2. Use the raw unit pair to form E, and the raw incoming direction for B,D.
   Only for transfer denominators, project copies of t and D onto their
   proved positive physical intervals; do not alter the raw pair used for
   E or propagation. Retain each raw branch residual separately.
3. Project the computed transfer quantities onto the proved ranges for
   A, Bg, T, and the composed K,H,J. For Bg, use A*x/B. These replacements
   leave every genuine transmitted forward state unchanged.

Clipping is nonexpansive. The clipped quotient obeys, for d,e>=m>0,

```
|clip_[L,U](p/d)-clip_[L,U](q/e)|
 <= (|p-q|+max(|L|,|U|)*|d-e|)/m.
```

This follows by checking the active interval and its constant exterior
pieces; equivalently, integrate its piecewise bounded partial derivatives
on the segment in (numerator,denominator) coordinates. Hence the same
majorants above apply to an extension Fbar defined throughout the rational
outer physical prior. In the Bg
bound use |x/B|<=5/4, explaining the conservative 32 million constant.
The original physical guards remain mandatory. A fit of Fbar at an
untransmitted parameter vector is not a physical solution.

This is a mathematical proposal for a future verified enclosure routine;
no such forward evaluation was executed or added to the current solver.

## 3. Exact quantifiers for the next progress gate

For any observed record Y, deterministic tolerance eta, and any physical
box B contained in the rational outer prior, with center c in that prior
and infinity radius r<=1 around c, (1) implies

```
||Fbar(c)-Y||_infinity > eta + C*r^(1/4)
    => B contains no transmitted eta-compatible physical vector,
C=120000000000.
```

A verified interval around Fbar(c) must put its evaluation error on the
conservative side. This is a sound finite cell-exclusion gate with all
hardware unknown. Its constants can be recalculated on the current cell;
positive local later-exit margins improve the exponent and constants.
Current cone, shared-energy, geometry-minor and rotor certificates should
act before this fallback and can make those local enclosures much sharper.

For a region on which the extended residual is everywhere at least
eta+gamma with gamma>0, boxes centered in that region with radius
`r < (gamma/(2*C))^4` have enough output slack to exclude by the center
gate, provided the evaluation allowance is below gamma/2. Original physical
guard violations require their own verified rejection gates. The method
must retain all surviving cells, including critical or ambiguous branches.

An arbitrary full18 localization claim still needs a quantitative observed
separation statement outside the desired parameter region, or an actual
finite covering certificate excluding that complement. No theorem here
supplies that data-dependent separation, global uniqueness, or a practical
cover size. A compactness argument can give existence of a positive gap
away from a closed compatible set; without a computed gap it is not a
usable runtime or inverse-accuracy bound.

The external contractor/CID and sparse-SOS results remain relevant for
sound composition and exclusion proposals. The ISA C2 enclosure theorem
does not cover critical exits directly. The explicit Holder route fills
that particular progress premise while preserving the critical branches;
it does not import a finite-observation recovery guarantee from the
external literature.

## Source obligations and executed checks

The imported optical bounds are the rational-outer theorem and checked source
equations of `OPTICAL_MARGIN_SHARPENING_2026_09_27.md`, not its separate
native-angle constants. The canonical axiswise rotations and affine output
formula, common physical coordinates, exact rational grid, positive glass
root and retained transmitted branches are essential. Cone, energy and
geometry extensions retain these equations and therefore do not alter the
modulus theorem. A graph with changed optical equations must not reuse it
merely because its variable names match.

`experiments/composed_optical_modulus_algebra_2026_09_27.py` passes 26 pure
algebra/constant checks, including the independent all-stage gain identity
and Bernstein proof. Its report is
`experiments/results/constructive_turbo_2026_09_27/composed_optical_modulus_algebra.json`.
This is an arithmetic check of the mathematical derivation, not an executable
graph enclosure routine or a new source-validation adapter. Existing source
checks remain required when applying the imported margin hypotheses. Neither
the optical map nor the proposed clipped extension was evaluated.
